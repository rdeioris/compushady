//! The seam: from a node and its shapes to shader source. Nothing above this module knows
//! the kernels are WGSL, so another emitter can replace it.

mod conv;
mod functions;
mod gather;
pub(crate) mod map;
mod matrix;
mod pad;
mod pool;
mod reduce;
mod resize;

use crate::onnx::graph::{Activation, Arithmetic, Element, Graph, Node, Op, Pool, Unary, ValueId};
use crate::{Error, Result};

pub(crate) enum Operand {
    Value(ValueId),
    /// Weights: uploaded once into a buffer of this element size.
    Constant {
        data: Vec<f32>,
        stride: u32,
    },
}

pub(crate) struct Kernel {
    pub label: String,
    /// The shader's source, entry point `main`.
    pub source: String,
    /// Read-only storage buffers, at bindings `0..reads.len()`.
    pub reads: Vec<Operand>,
    /// The read-write storage buffer, at binding `reads.len()`.
    pub write: ValueId,
    pub groups: [u32; 3],
}

/// The most values one thread walks. A valid model can ask for any number, and a thread that
/// loops for seconds hangs the GPU until the driver resets the device. A million is a few
/// milliseconds, and far above the lines, planes and layers of the detectors.
const MOST_WALKED: usize = 1 << 20;

/// The most loops an Einsum nests, one for each summed dimension that is not joined to its
/// neighbour. Shader compilers take time that grows steeply with the depth: 20 loops took 14 s.
const MOST_LOOPS: usize = 8;

/// `acc`, the f32 sum of `value` over the loops that `open` and `close` write. Added in parts of
/// 1024: a running sum grows far above its terms and drops their low digits (one part in a
/// hundred of a mean over 1024x1024).
fn sum(open: &str, value: &str, close: &str) -> String {
    format!(
        "    var acc = 0.0;
    var part = 0.0;
    var seen = 0u;
{open}        part += {value};
        seen += 1u;
        if (seen == 1024u) {{ acc += part; part = 0.0; seen = 0u; }}
{close}    acc += part;
"
    )
}

/// A loop of `name` over `count` values, `step` of them a turn: `body` writes the statements of a
/// turn over as many values as it is told, from `name` on. What is left over gets a turn of its
/// own. A thread that waits for one value before it asks for the next is slow: a turn asks for
/// all of its values first.
fn turns(name: &str, count: usize, step: usize, body: impl Fn(usize) -> String) -> String {
    let whole = count - count % step;
    let mut out = String::new();
    if whole > 0 {
        out += &format!(
            "    for (var {name} = 0u; {name} < {whole}u; {name} += {step}u) {{\n{}    }}\n",
            body(step)
        );
    }
    if whole < count {
        out += &format!(
            "    {{\n        let {name} = {whole}u;\n{}    }}\n",
            body(count - whole)
        );
    }
    out
}

/// Constants of these values, which `fits` keeps within the types.
pub(crate) fn constants(unsigned: &[(&str, usize)], signed: &[(&str, usize)]) -> String {
    let mut out = String::new();
    for (name, value) in unsigned {
        out += &format!("const {name}: u32 = {value}u;\n");
    }
    for (name, value) in signed {
        out += &format!("const {name}: i32 = {value};\n");
    }
    out
}

/// `value` as a WGSL literal of type `ty`. It must be finite (`lower` and the shape pass see to
/// it). Written with the digits of a double: the short form of an f32 can lie above f32::MAX
/// (3.4028235e38), which Tint, in the browser, refuses.
pub(crate) fn literal(ty: &str, value: f32) -> String {
    format!("{ty}({:?})", f64::from(value))
}

/// Erf up to 1 is `v` times the first polynomial of `v * v`; from there on it is 1 minus the exp
/// of the second one of `|v|`, which is cut at 4, where the result is 1. Least squares at the
/// Chebyshev points; in f32 the largest difference is 2.3e-7. Lowest power first.
const ERF_NEAR: [f32; 6] = [
    std::f32::consts::FRAC_2_SQRT_PI,
    -0.376_123_5,
    0.112_803_645,
    -0.026_716_385,
    0.004_923_277_5,
    -0.000_565_410_6,
];
const ERF_FAR: [f32; 8] = [
    -0.000_756_968_6,
    -1.125_925_9,
    -0.639_093_34,
    -0.103_318_98,
    0.022_621_986,
    -0.003_436_867_6,
    0.000_317_572_03,
    -0.000_013_309_391,
];

/// Erf as the kernels compute it.
pub(crate) fn erf(v: f32) -> f32 {
    let polynomial = |terms: &[f32], x: f32| terms.iter().rev().fold(0.0, |sum, c| sum * x + c);
    if v.abs() < 1.0 {
        v * polynomial(&ERF_NEAR, v * v)
    } else {
        v.signum() * (1.0 - polynomial(&ERF_FAR, v.abs().min(4.0)).exp())
    }
}

/// Statements applying `act` to `variable`, of WGSL type `ty` (one f32 or a vector of them).
pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
    let v = variable;
    let l = |value: f32| literal(ty, value);
    let mut out = String::new();
    for step in act {
        let hard = |alpha: f32, beta: f32| {
            format!(
                "clamp({v} * {} + {}, {}, {})",
                l(alpha),
                l(beta),
                l(0.0),
                l(1.0)
            )
        };
        // exp(e) - 1 for e at most 0. It cancels near 0: there, the first terms of its series.
        let expm1 = || {
            let series = [6.0, 5.0, 4.0, 3.0, 2.0].iter().fold(l(1.0), |sum, n| {
                format!("({} + e * {} * {sum})", l(1.0), l(1.0 / n))
            });
            format!(
                "select(exp(e) - {}, e * {series}, e > {})",
                l(1.0),
                l(-0.25)
            )
        };
        // exp overflows above 88: past -87 the result is 0 in any case.
        let logistic = format!("({} + exp(-max({v}, {})))", l(1.0), l(-87.0));
        // v / (1 + exp(t)), and 0 where t passes 87: v * exp(-t) is too small there to be seen,
        // while the cut exp would leave much of a large v. A NaN stays one where t is not cut: min and
        // clamp may give a bound for one, and then Swish and GeluTanh can give 0.
        let over_exp = |t: String| {
            format!(
                "    {{ let t = {t}; {v} = select({v} / ({} + exp(min(t, {}))), {}, t > {}); }}\n",
                l(1.0),
                l(87.0),
                l(0.0),
                l(87.0)
            )
        };
        let mut set = |expression: String| out += &format!("    {v} = {expression};\n");
        match *step {
            Unary::Clamp(Activation { min, max }) => {
                if let Some(min) = min {
                    set(format!("max({v}, {})", l(min)));
                }
                if let Some(max) = max {
                    set(format!("min({v}, {})", l(max)));
                }
            }
            Unary::Sigmoid => set(format!("{} / {logistic}", l(1.0))),
            Unary::TimesSigmoid => out += &over_exp(format!("-{v}")),
            Unary::HardSigmoid { alpha, beta } => set(hard(alpha, beta)),
            Unary::TimesHardSigmoid { alpha, beta } => set(format!("{v} * {}", hard(alpha, beta))),
            Unary::LeakyRelu { alpha } => {
                set(format!("select({v}, {v} * {}, {v} < {})", l(alpha), l(0.0)))
            }
            Unary::Elu { alpha } => {
                out += &format!(
                    "    {{ let e = min({v}, {}); {v} = select({v}, {} * {}, {v} < {}); }}\n",
                    l(0.0),
                    l(alpha),
                    expm1(),
                    l(0.0)
                );
            }
            // Where e, which is v / alpha, is above -2^-24 the result rounds to v, and e may be 0. v is
            // bounded before the product, as a compiler may take it that nothing is infinite.
            Unary::Celu { alpha } => {
                let bound = (88.0 * alpha).min(f32::MAX);
                out += &format!(
                    "    {{ let e = clamp({v}, {}, {}) * {}; {v} = select({v}, {} * {}, ({v} < {}) & (e < {})); }}\n",
                    l(-bound),
                    l(0.0),
                    l(alpha.recip()),
                    l(alpha),
                    expm1(),
                    l(0.0),
                    l(-5.960_464_5e-8)
                );
            }
            // Not WGSL's tanh: WARP's passes 1 (1.92 at 20) and Safari's is 1% off at 1e-6. The form
            // with exp cancels near 0: there, the first terms of the series.
            Unary::Tanh => {
                let far = format!(
                    "sign({v}) * ({} / ({} + exp({} * abs({v}))) - {})",
                    l(2.0),
                    l(1.0),
                    l(-2.0),
                    l(1.0)
                );
                let near = format!(
                    "{v} * ({} - s * ({} - s * ({} - s * {})))",
                    l(1.0),
                    l(1.0 / 3.0),
                    l(2.0 / 15.0),
                    l(17.0 / 315.0)
                );
                out += &format!(
                    "    {{ let s = {v} * {v}; {v} = select({far}, {near}, abs({v}) < {}); }}\n",
                    l(0.25)
                );
            }
            Unary::Abs => set(format!("abs({v})")),
            Unary::Sign => set(format!("sign({v})")),
            Unary::Ceil => set(format!("ceil({v})")),
            Unary::Floor => set(format!("floor({v})")),
            Unary::Round => set(format!("round({v})")),
            Unary::Softsign => set(format!("{v} / ({} + abs({v}))", l(1.0))),
            // Of v further from 0 than 88 / |alpha| the result is v or 0, as at that bound.
            Unary::Swish { alpha } => {
                let bound = 88.0 / alpha.abs();
                out += &over_exp(format!(
                    "clamp({v}, {}, {}) * {}",
                    l(-bound),
                    l(bound),
                    l(-alpha)
                ));
            }
            // 1 + tanh(u) is 2 / (1 + exp(-2 * u)), which does not cancel: u is sqrt(2 / pi) times
            // v + 0.044715 * v^3. Past 100 the result is v or 0, and the cube may not fit.
            Unary::GeluTanh => {
                let w = format!("clamp({v}, {}, {})", l(-100.0), l(100.0));
                out += &over_exp(format!(
                    "{w} * ({} + {w} * {w} * {})",
                    l(-1.595_769_2),
                    l(-0.071_354_82)
                ));
            }
            Unary::Threshold { alpha } => {
                set(format!("select({}, {v}, {v} > {})", l(0.0), l(alpha)))
            }
            Unary::Shrink { bias, bound } => set(format!(
                "select(select({}, {v} - {bias}, {v} > {}), {v} + {bias}, {v} < {})",
                l(0.0),
                l(bound),
                l(-bound),
                bias = l(bias)
            )),
            Unary::Function(function) => set(functions::call(function, v, ty)),
            Unary::Sqrt => set(format!("sqrt({v})")),
            Unary::Square => set(format!("{v} * {v}")),
            Unary::Exp => set(format!("exp({v})")),
            Unary::Log => set(format!("log({v})")),
            // exp of v alone overflows above 88. 1 + e drops digits of a small e, all of them past
            // -17: from 4 away from 0, the first terms of the series of log(1 + e).
            Unary::Softplus => {
                let series = format!(
                    "e * ({} - e * ({} - e * ({} - e * {})))",
                    l(1.0),
                    l(0.5),
                    l(1.0 / 3.0),
                    l(0.25)
                );
                out += &format!(
                    "    {{ let e = exp(-abs({v})); {v} = max({v}, {}) + select(log({} + e), {series}, abs({v}) > {}); }}\n",
                    l(0.0),
                    l(1.0),
                    l(4.0)
                );
            }
            Unary::Erf => {
                let polynomial = |terms: &[f32], x: &str| {
                    let mut terms = terms.iter().rev();
                    let last = terms.next().map_or(String::new(), |c| l(*c));
                    terms.fold(last, |sum, c| format!("({sum} * {x} + {})", l(*c)))
                };
                let near = polynomial(&ERF_NEAR, &format!("({v} * {v})"));
                let far = polynomial(&ERF_FAR, &format!("min(abs({v}), {})", l(4.0)));
                set(format!(
                    "select(sign({v}) * ({one} - exp({far})), {v} * {near}, abs({v}) < {one})",
                    one = l(1.0)
                ));
            }
            Unary::Scalar {
                op,
                value,
                reversed,
            } => {
                let sign = match op {
                    Arithmetic::Add => "+",
                    Arithmetic::Sub => "-",
                    Arithmetic::Mul => "*",
                    Arithmetic::Div => "/",
                    Arithmetic::Pow
                    | Arithmetic::Max
                    | Arithmetic::Min
                    | Arithmetic::Mod
                    | Arithmetic::Fmod
                    | Arithmetic::Slope => {
                        unreachable!("the shape pass makes no such step")
                    }
                };
                set(if reversed {
                    format!("{} {sign} {v}", l(value))
                } else {
                    format!("{v} {sign} {}", l(value))
                });
            }
        }
    }
    out
}

/// How WGSL names what the buffer of `value` holds.
pub(crate) fn scalar(graph: &Graph, value: ValueId) -> &'static str {
    match graph.element(value) {
        Some(Element::I32) => "i32",
        Some(Element::F32 | Element::Mask) => "f32",
        None => unreachable!("the shape pass checked what the kernels read"),
    }
}

/// The declarations of the buffers: `reads` as `name: type`, then `write` as an `array<f32>`.
pub(crate) fn storage(reads: &[&str], write: &str) -> String {
    storage_of(reads, write, "f32")
}

/// `storage` with what `write` is an array of.
pub(crate) fn storage_of(reads: &[&str], write: &str, scalar: &str) -> String {
    let mut out = String::new();
    for (binding, read) in reads.iter().enumerate() {
        out += &format!("@group(0) @binding({binding}) var<storage, read> {read};\n");
    }
    out + &format!(
        "@group(0) @binding({}) var<storage, read_write> {write}: array<{scalar}>;\n",
        reads.len()
    )
}

/// The shape of an image, with an H of 1 for `[N, C, W]`.
fn plane(shape: &[usize]) -> [usize; 4] {
    match *shape {
        [n, c, w] => [n, c, 1, w],
        [n, c, h, w] => [n, c, h, w],
        _ => unreachable!("the shape pass checked the rank"),
    }
}

/// What the label of a Conv or a pool says of a batch: nothing of one image.
fn images(batch: usize) -> String {
    match batch {
        1 => String::new(),
        _ => format!(" x{batch}"),
    }
}

/// Checks that the kernels can hold the node's numbers: they count and index in 32 bits, signed
/// where padding makes a position negative.
fn fits(graph: &Graph, node: &Node) -> Result<()> {
    const MAX: usize = i32::MAX as usize;
    const MOST_GROUPS: usize = 65535;
    let too_large = |what: String| {
        Error::Unsupported(format!(
            "ONNX node {:?}: {what}, the kernels count to {MAX}",
            node.name
        ))
    };
    for value in node.inputs.iter().chain(&node.outputs) {
        let shape = graph.shape(*value);
        // The product does not wrap: the shape pass checked it.
        if shape.iter().any(|d| *d > MAX) || shape.iter().product::<usize>() > MAX {
            let name = &graph.values[*value].name;
            return Err(too_large(format!("{name:?} is {shape:?}")));
        }
    }
    let first = graph.shape(node.inputs[0]);
    let block = match &node.op {
        Op::Block { reduction, .. } => format!("a {} block", reduction.name()),
        _ => String::new(),
    };
    let walked = match &node.op {
        Op::Arg { axis, largest, .. } => Some((
            if *largest {
                "an ArgMax line"
            } else {
                "an ArgMin line"
            },
            reduce::line(first, *axis, false).1,
        )),
        Op::Softmax { axis, to_end, log } => Some((
            if *log {
                "a LogSoftmax line"
            } else {
                "a Softmax line"
            },
            reduce::line(first, *axis, *to_end).1,
        )),
        Op::Block { axes, .. } => Some((block.as_str(), axes.iter().map(|a| first[*a]).product())),
        Op::GlobalAveragePool => Some(("a GlobalAveragePool plane", first[2] * first[3])),
        Op::MatMul => first.last().map(|k| ("the inner size of a MatMul", *k)),
        Op::Product { sums, .. } => Some((
            "what an Einsum sums for one value",
            sums.iter().fold(1usize, |n, size| n.saturating_mul(*size)),
        )),
        Op::Gemm { columns, .. } => Some(("the columns of a Gemm", *columns)),
        // Saturating, here and below: the sizes are the file's.
        Op::MaxPool(pool) => Some((
            "a MaxPool kernel",
            pool.kernel[0].saturating_mul(pool.kernel[1]),
        )),
        Op::AveragePool { pool, .. } => Some((
            "an AveragePool kernel",
            pool.kernel[0].saturating_mul(pool.kernel[1]),
        )),
        // The input channels of one group, at every position of the kernel.
        Op::Conv {
            transposed,
            kernel,
            group,
            ..
        } => Some((
            if *transposed {
                "the taps of a ConvTranspose"
            } else {
                "the taps of a Conv"
            },
            (first[1] / group)
                .saturating_mul(kernel[0])
                .saturating_mul(kernel[1]),
        )),
        _ => None,
    };
    if let Some((what, count)) = walked.filter(|(_, count)| *count > MOST_WALKED) {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: {what} of {count} values, one thread walks at most {MOST_WALKED}",
            node.name
        )));
    }
    if let Op::Product { views, sums } = &node.op {
        let loops = matrix::loops(graph.shape(node.outputs[0]).len(), views, sums);
        if loops > MOST_LOOPS {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?}: Einsum sums over {loops} dimensions that cannot be joined, at most {MOST_LOOPS}",
                node.name
            )));
        }
    }
    // A dispatch of a Conv or a pool has a layer of groups for each plane, or for each four output
    // channels of a Conv without groups.
    let layered = |batch: usize, layers: usize| {
        if batch.saturating_mul(layers) <= MOST_GROUPS {
            return Ok(());
        }
        Err(Error::Unsupported(format!(
            "ONNX node {:?}: a batch of {batch} with {layers} layers each, a dispatch has at most {MOST_GROUPS} groups a dimension",
            node.name
        )))
    };
    let (kernel, strides, dilations, pads) = match &node.op {
        // A dispatch has a row of groups for each row of the batch.
        Op::Gemm { rows, .. } => {
            let batch = graph.shape(node.inputs[0])[0];
            if batch > MOST_GROUPS || rows.div_ceil(64) > MOST_GROUPS {
                return Err(Error::Unsupported(format!(
                    "ONNX node {:?}: Gemm of a batch of {batch} to {rows} rows, a dispatch has at most {MOST_GROUPS} groups a dimension",
                    node.name
                )));
            }
            return Ok(());
        }
        // A dispatch has a layer of groups for each plane.
        Op::Sample { .. } => {
            let [n, c, _, _] = first[..] else {
                unreachable!("the shape pass checked the rank")
            };
            let output = graph.shape(node.outputs[0]);
            let groups = [output[3].div_ceil(8), output[2].div_ceil(8), n * c];
            if groups.iter().any(|count| *count > MOST_GROUPS) {
                return Err(Error::Unsupported(format!(
                    "ONNX node {:?}: Resize to {output:?}, a dispatch has at most {MOST_GROUPS} groups a dimension",
                    node.name
                )));
            }
            return Ok(());
        }
        Op::Conv {
            kernel,
            strides,
            dilations,
            pads,
            group,
            out_channels,
            ..
        } => {
            let layers = if *group == 1 {
                out_channels.div_ceil(4)
            } else {
                *out_channels
            };
            layered(first[0], layers)?;
            (kernel, strides, dilations, pads)
        }
        Op::MaxPool(pool) | Op::AveragePool { pool, .. } => {
            let Pool {
                kernel,
                strides,
                pads,
                ..
            } = pool;
            layered(first[0], first[1])?;
            (kernel, strides, &[1; 2], pads)
        }
        _ => return Ok(()),
    };
    // The kernel is within what one thread walks.
    for (what, numbers) in [
        ("strides", &strides[..]),
        ("dilations", dilations),
        ("pads", pads),
    ] {
        if numbers.iter().any(|n| *n > MAX) {
            return Err(too_large(format!("{what} {numbers:?}")));
        }
    }
    // No position a kernel computes is beyond the padded input and one window more; transposed,
    // beyond the padded output, which is where its positions start.
    let from = match node.op {
        Op::Conv {
            transposed: true, ..
        } => &node.outputs,
        _ => &node.inputs,
    };
    let from = plane(graph.shape(from[0]));
    for axis in 0..2 {
        let window = (kernel[axis] - 1).saturating_mul(dilations[axis]);
        let reach = [from[2 + axis], pads[axis], pads[axis + 2], window, 1]
            .into_iter()
            .fold(0usize, usize::saturating_add);
        if reach > MAX {
            return Err(too_large(format!(
                "pads {pads:?} with kernel {kernel:?} and dilations {dilations:?}"
            )));
        }
    }
    Ok(())
}

/// The kernels computing `node`'s output, in order; none for a node that moves no data.
pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
    if matches!(node.op, Op::Identity) {
        return Ok(Vec::new());
    }
    fits(graph, node)?;
    let mut kernels = kernels(graph, node)?;
    if let Op::Conv { act, .. } | Op::Binary { act, .. } | Op::Unary(act) = &node.op {
        let functions = functions::functions(act);
        for kernel in &mut kernels {
            kernel.source.insert_str(0, &functions);
        }
    }
    Ok(kernels)
}

fn kernels(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
    Ok(match &node.op {
        Op::Conv { .. } => vec![conv::conv(graph, node)],
        Op::MaxPool(_) | Op::AveragePool { .. } => vec![pool::pool(graph, node)],
        Op::GlobalAveragePool => vec![pool::global_average(graph, node)],
        Op::Binary { .. } => vec![map::binary(graph, node)],
        Op::Unary(_) => vec![map::unary(graph, node)],
        Op::Where => vec![map::choice(graph, node)],
        Op::Compare(comparison) => vec![map::compare(graph, node, *comparison)],
        Op::Not => vec![map::not(graph, node)],
        Op::View(_) => vec![map::view(graph, node)],
        Op::Convert { .. } => vec![map::convert(graph, node)],
        Op::Pick { axis } => vec![gather::pick(graph, node, *axis)],
        Op::Concat { axis } => {
            let rank = graph.shape(node.outputs[0]).len() as i64;
            let axis = usize::try_from(if *axis < 0 { axis + rank } else { *axis })
                .expect("the shape pass checked the axis");
            map::concat(graph, node, axis)
        }
        Op::Gemm { .. } => vec![matrix::gemm(graph, node)],
        Op::MatMul => vec![matrix::matmul(graph, node)],
        Op::Product { views, sums } => vec![matrix::product(graph, node, views, sums)],
        Op::Softmax { .. } => vec![reduce::softmax(graph, node)],
        Op::Arg { .. } => vec![reduce::arg(graph, node)],
        Op::Block { .. } => vec![reduce::block(graph, node)],
        Op::Sample { .. } => vec![resize::sample(graph, node)],
        Op::Padded { .. } => vec![pad::pad(graph, node)],
        Op::Resize { .. }
        | Op::Pad { .. }
        | Op::Reduce { .. }
        | Op::Reshape { .. }
        | Op::Flatten { .. }
        | Op::Identity
        | Op::BatchNormalization { .. }
        | Op::Shape { .. }
        | Op::Gather { .. }
        | Op::Einsum { .. }
        | Op::Transpose { .. }
        | Op::Slice { .. }
        | Op::Split { .. }
        | Op::Expand
        | Op::Cast { .. }
        | Op::Range
        | Op::ConstantOfShape { .. }
        | Op::EyeLike { .. }
        | Op::If { .. }
        | Op::Squeeze { .. }
        | Op::Unsqueeze { .. } => {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?}: left over after the passes",
                node.name
            )));
        }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::onnx::graph::{Graph, lower};
    use crate::onnx::passes::prepare;
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};

    pub(crate) fn kernels_of(b: &ModelBuilder) -> (Graph, Vec<Kernel>) {
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        prepare(&mut graph, &[]).unwrap();
        let kernels = graph
            .nodes
            .iter()
            .flat_map(|node| emit(&graph, node).unwrap())
            .collect();
        (graph, kernels)
    }

    /// naga parses and validates the kernel: what every backend's compilation starts with.
    pub(crate) fn validate(kernel: &Kernel) {
        let module = naga::front::wgsl::parse_str(&kernel.source).unwrap_or_else(|e| {
            panic!(
                "{}:\n{}\n{}",
                kernel.label,
                e.emit_to_string(&kernel.source),
                kernel.source
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}: {e:?}\n{}", kernel.label, kernel.source));
    }

    #[test]
    fn helpers() {
        assert_eq!(
            constants(&[("OC", 8)], &[("PT", 1)]),
            "const OC: u32 = 8u;\nconst PT: i32 = 1;\n"
        );
        assert_eq!(activation("acc", "f32", &[]), "");
        let relu6 = activation(
            "acc",
            "vec4<f32>",
            &[Unary::Clamp(Activation {
                min: Some(0.0),
                max: Some(6.0),
            })],
        );
        assert_eq!(
            relu6,
            "    acc = max(acc, vec4<f32>(0.0));\n    acc = min(acc, vec4<f32>(6.0));\n"
        );
        let decl = storage(&["x: array<f32>"], "y");
        assert!(
            decl.contains("@group(0) @binding(0) var<storage, read> x: array<f32>;")
                && decl.contains("@group(0) @binding(1) var<storage, read_write> y: array<f32>;")
        );
    }

    #[test]
    fn extreme_bounds_are_literals_wgsl_accepts() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.floats("lo", &[], &[-f32::MAX])
            .floats("hi", &[], &[1e-30]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Clip", &["c", "lo", "hi"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        // Written as doubles: Tint refuses a literal above f32::MAX, such as its short form
        // 3.4028235e38.
        assert!(
            kernel.source.contains("vec4<f32>(-3.4028234663852886e38)"),
            "{}",
            kernel.source
        );
        let negative_zero = activation(
            "acc",
            "f32",
            &[Unary::Clamp(Activation {
                min: Some(-0.0),
                max: Some(f32::MAX),
            })],
        );
        assert_eq!(
            negative_zero,
            "    acc = max(acc, f32(-0.0));\n    acc = min(acc, f32(3.4028234663852886e38));\n"
        );
    }

    #[test]
    fn plain_conv_computes_four_outputs_a_thread() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3, 9, 9]).output("y", &[1, 6, 5, 5]);
        b.floats("w", &[6, 3, 3, 3], &[0.25; 162]).floats(
            "c",
            &[6],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        b.node(
            "Conv",
            &["x", "w", "c"],
            &["r"],
            &[
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 1, 1]),
            ],
        );
        b.node("Relu", &["r"], &["y"], &[]);
        let (graph, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        // 5x5 outputs in 8x8 groups, 6 channels in 2 groups of 4.
        assert_eq!(kernel.groups, [1, 1, 2]);
        assert_eq!(graph.values[kernel.write].name, "y");
        let [
            Operand::Value(x),
            Operand::Constant {
                data: weights,
                stride: 16,
            },
            Operand::Constant {
                data: bias,
                stride: 16,
            },
        ] = &kernel.reads[..]
        else {
            panic!()
        };
        assert_eq!(graph.values[*x].name, "x");
        // [quad][ic][ky][kx] vec4: 2 quads * 3 * 3 * 3 * 4 floats, the last 2 channels zero.
        assert_eq!(weights.len(), 216);
        assert_eq!(&weights[..4], &[0.25; 4]);
        assert_eq!(&weights[108..112], &[0.25, 0.25, 0.0, 0.0]);
        assert_eq!(bias, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0]);
        assert!(kernel.source.contains("max(acc, vec4<f32>(0.0))"));
    }

    /// The kernel of a Conv of `channels` channels to 4 on a 9x9 input.
    fn conv_of(channels: i64, kernel: i64, group: i64, attrs: &[Attr]) -> Kernel {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, channels, 9, 9]).output_of("y", 1, None);
        let dims = [4, channels / group, kernel, kernel];
        b.floats(
            "w",
            &dims,
            &vec![1.0; dims.iter().product::<i64>() as usize],
        );
        let mut all = vec![Attr::Int("group", group)];
        all.extend(attrs.iter().map(|attr| match attr {
            Attr::Ints(name, values) => Attr::Ints(name, values),
            _ => unreachable!(),
        }));
        b.node("Conv", &["x", "w"], &["y"], &all);
        let (_, mut kernels) = kernels_of(&b);
        validate(&kernels[0]);
        kernels.remove(0)
    }

    #[test]
    fn a_small_kernel_reads_all_its_taps_before_it_adds_them() {
        let padded = [Attr::Ints("pads", &[1, 1, 1, 1])];
        for (channels, group) in [(4, 1), (4, 2), (4, 4)] {
            let source = conv_of(channels, 3, group, &padded).source;
            assert!(source.contains("let v8 = select(0.0, x["), "{source}");
            assert!(!source.contains("let v9"), "{source}");
            let last_read = source.rfind("= w[").unwrap();
            let first_sum = source.find("acc +=").unwrap();
            assert!(last_read < first_sum, "{source}");
        }
        // Nothing falls outside: no test for it.
        assert!(!conv_of(4, 3, 1, &[]).source.contains("select"));
        // An even kernel with a stride and a dilation, whose last position ends inside.
        let spread = [
            Attr::Ints("strides", &[2, 2]),
            Attr::Ints("dilations", &[2, 2]),
        ];
        assert!(!conv_of(4, 2, 1, &spread).source.contains("select"));
    }

    #[test]
    fn a_point_conv_reads_four_channels_a_turn() {
        // 6 channels: a turn of 4 and one of 2. 3: no loop.
        let source = conv_of(6, 1, 1, &[]).source;
        assert!(source.contains("ic < 4u; ic += 4u"), "{source}");
        assert!(source.contains("let ic = 4u;"), "{source}");
        assert!(!conv_of(3, 1, 1, &[]).source.contains("for ("));
        assert!(!conv_of(8, 1, 1, &[]).source.contains("let ic ="));
    }

    #[test]
    fn a_gemm_reads_four_columns_a_turn() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 6]).output_of("y", 1, None);
        b.floats("w", &[5, 6], &[1.0; 30]);
        b.node("Gemm", &["x", "w"], &["y"], &[Attr::Int("transB", 1)]);
        let (_, kernels) = kernels_of(&b);
        validate(&kernels[0]);
        let source = &kernels[0].source;
        // 6 columns: a turn of 4 and one of 2.
        assert!(source.contains("i < 4u; i += 4u"), "{source}");
        let (turn, left) = source.split_once("let i = 4u;").unwrap();
        for turn in [turn, left] {
            let first_sum = turn.find("acc +=").unwrap();
            assert!(turn.rfind("= x[").unwrap() < first_sum, "{source}");
            assert!(turn.rfind("= w[").unwrap() < first_sum, "{source}");
        }
    }

    #[test]
    fn the_taps_of_a_large_kernel_stay_in_loops() {
        let pads = [Attr::Ints("pads", &[4, 4, 4, 4])];
        assert!(conv_of(4, 7, 1, &[]).source.contains("let v48"));
        for group in [1, 4] {
            let source = conv_of(4, 9, group, &pads).source;
            assert!(source.contains("ky < KH"), "{source}");
        }
    }

    #[test]
    fn grouped_conv_computes_one_output_a_thread() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4, 6, 6]).output("y", &[1, 4, 6, 6]);
        b.floats("w", &[4, 1, 3, 3], &[1.0; 36]);
        b.node(
            "Conv",
            &["x", "w"],
            &["y"],
            &[Attr::Int("group", 4), Attr::Ints("pads", &[1, 1, 1, 1])],
        );
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(kernel.groups, [1, 1, 4]);
        assert!(
            matches!(&kernel.reads[1], Operand::Constant { data, stride: 4 } if data.len() == 36)
        );
    }

    #[test]
    fn a_transposed_conv_takes_the_steps_after_it_into_its_kernel() {
        for (group, per_group) in [(1, 6), (2, 3)] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4, 5, 6]).output("y", &[1, 6, 10, 12]);
            b.floats(
                "w",
                &[4, per_group, 2, 2],
                &vec![0.25; 16 * per_group as usize],
            );
            b.floats("one", &[6], &[1.0; 6]);
            b.node(
                "ConvTranspose",
                &["x", "w"],
                &["c"],
                &[Attr::Int("group", group), Attr::Ints("strides", &[2, 2])],
            );
            b.node(
                "BatchNormalization",
                &["c", "one", "one", "one", "one"],
                &["n"],
                &[],
            );
            b.node("Sigmoid", &["n"], &["s"], &[]);
            b.node("Mul", &["n", "s"], &["y"], &[]);
            let (graph, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert_eq!(graph.values[kernel.write].name, "y");
            assert!(
                kernel.label.starts_with("ConvTranspose 2x2 4->6"),
                "{}",
                kernel.label
            );
            // Two quads of channels, or one group a channel.
            assert_eq!(kernel.groups, [2, 2, if group == 1 { 2 } else { 6 }]);
        }
    }

    #[test]
    fn pooling() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3, 8, 8]).output("y", &[1, 3, 1, 1]);
        b.node(
            "MaxPool",
            &["x"],
            &["m"],
            &[
                Attr::Ints("kernel_shape", &[3, 3]),
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 1, 1]),
            ],
        );
        b.node(
            "AveragePool",
            &["m"],
            &["a"],
            &[Attr::Ints("kernel_shape", &[2, 2])],
        );
        b.node("GlobalAveragePool", &["a"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        assert_eq!(kernels.len(), 3);
        kernels.iter().for_each(validate);
        assert_eq!(kernels[0].groups, [1, 1, 3]);
        assert!(kernels[0].source.contains("max(acc, v)"));
        assert!(kernels[1].source.contains("acc / max(count, 1.0)"));
        assert_eq!(kernels[2].groups, [1, 1, 1]);
    }

    #[test]
    fn average_pool_counts_the_padding_but_nothing_past_it() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 5, 5]).output("y", &[1, 2, 3, 3]);
        // The last window of each axis starts at 3 and reaches 5, one past the padded input.
        b.node(
            "AveragePool",
            &["x"],
            &["y"],
            &[
                Attr::Ints("kernel_shape", &[3, 3]),
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 0, 0]),
                Attr::Int("ceil_mode", 1),
                Attr::Int("count_include_pad", 1),
            ],
        );
        let (graph, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(graph.shape(kernel.write), [1, 2, 3, 3]);
        assert_eq!(kernel.groups, [1, 1, 2]);
        assert!(
            kernel.source.contains(
                "acc = acc / (f32(min(KH, IH + PB - (i32(id.y) * SH - PT))) * f32(min(KW, IW + PR - (i32(id.x) * SW - PL))));"
            ),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn elementwise_and_concat() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 300, 300])
            .input("z", &[1, 2, 300, 300])
            .output("y", &[1, 4, 300, 300]);
        b.node("Add", &["x", "z"], &["s"], &[]);
        b.node("Relu", &["s"], &["r"], &[]);
        b.floats("lo", &[], &[-1.0]).floats("hi", &[], &[1.0]);
        b.node("Clip", &["z", "lo", "hi"], &["c"], &[]);
        b.node("Concat", &["r", "c"], &["y"], &[Attr::Int("axis", 1)]);
        let (graph, kernels) = kernels_of(&b);
        // Add with its Relu fused, Clip, and one copy per Concat input.
        assert_eq!(kernels.len(), 4);
        kernels.iter().for_each(validate);
        // 180000 values: 1024 groups of 64 a row of 65536, 3 rows.
        assert_eq!(kernels[0].groups, [1024, 3, 1]);
        assert_eq!(kernels[0].reads.len(), 2);
        assert!(kernels[0].source.contains("max(acc, f32(0.0))"));
        assert!(
            kernels[2].source.contains("y[c0] = acc;")
                && kernels[3].source.contains("y[c0 + 180000u] = acc;"),
            "{}",
            kernels[3].source
        );
        assert_eq!(graph.values[kernels[3].write].name, "y");
    }

    #[test]
    fn a_clip_without_bounds_copies_its_input() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 100]).output("y", &[1, 100]);
        b.node("Clip", &["x"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(kernel.groups, [2, 1, 1]);
        assert!(
            kernel.source.contains("var acc = a;\n    y[c0] = acc;"),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn gemm_and_softmax() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        b.floats("w", &[2, 3], &[1.0; 6])
            .floats("c", &[2], &[0.0; 2]);
        b.node("Gemm", &["x", "w", "c"], &["g"], &[Attr::Int("transB", 1)]);
        b.node("Softmax", &["g"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        assert_eq!(kernels.len(), 2);
        kernels.iter().for_each(validate);
        assert_eq!(kernels[0].groups, [1, 1, 1]);
        assert!(
            matches!(&kernels[0].reads[1], Operand::Constant { data, stride: 4 } if data.len() == 6)
        );
    }

    /// The kernels of a node on a 4x4 input `x`, validated, or why there are none.
    fn sized(op: &str, attrs: &[Attr]) -> Result<()> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 1, 1]);
        b.floats("w", &[1, 1, 3, 3], &[1.0; 9]);
        let inputs = if op == "Conv" {
            &["x", "w"][..]
        } else {
            &["x"]
        };
        b.node(op, inputs, &["y"], attrs);
        let mut graph = lower(&parse_model(&b.build())?)?;
        prepare(&mut graph, &[])?;
        for node in &graph.nodes {
            emit(&graph, node)?.iter().for_each(validate);
        }
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn numbers_a_kernel_cannot_hold_are_unsupported() {
        const MAX: i64 = i32::MAX as i64;
        let half = 1i64 << 30;
        // The largest that fit.
        for (op, attrs) in [
            ("Conv", &[Attr::Ints("strides", &[MAX, MAX])][..]),
            (
                "Conv",
                &[
                    Attr::Ints("strides", &[half, 1]),
                    Attr::Ints("pads", &[half, 0, 0, 0]),
                ],
            ),
        ] {
            sized(op, attrs).unwrap();
        }
        for (op, what, attrs) in [
            (
                "Conv",
                "strides",
                &[Attr::Ints("strides", &[MAX + 1, 1])][..],
            ),
            (
                "Conv",
                "pads",
                &[
                    Attr::Ints("strides", &[MAX, 1]),
                    Attr::Ints("pads", &[MAX + 1, 0, 0, 0]),
                ],
            ),
            // Each fits, the padded input does not.
            (
                "Conv",
                "pads",
                &[
                    Attr::Ints("strides", &[1, MAX]),
                    Attr::Ints("pads", &[0, half, 0, half]),
                ],
            ),
            (
                "Conv",
                "dilations",
                &[
                    Attr::Ints("strides", &[MAX, 1]),
                    Attr::Ints("dilations", &[MAX + 1, 1]),
                    Attr::Ints("pads", &[4 * half, 0, 4 * half, 0]),
                ],
            ),
            (
                "MaxPool",
                "strides",
                &[
                    Attr::Ints("kernel_shape", &[2, 2]),
                    Attr::Ints("strides", &[1, MAX + 1]),
                ],
            ),
            (
                "AveragePool",
                "kernel",
                &[
                    Attr::Ints("kernel_shape", &[MAX + 1, 1]),
                    Attr::Ints("strides", &[MAX, 1]),
                    Attr::Ints("pads", &[MAX, 0, MAX, 0]),
                ],
            ),
        ] {
            match sized(op, attrs) {
                Err(Error::Unsupported(message)) => assert!(
                    message.contains(&format!("{op}_y")) && message.contains(what),
                    "{message}"
                ),
                Err(other) => panic!("{op} {what}: {other}"),
                Ok(()) => panic!("{op} {what} was accepted"),
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_transposed_conv_reaches_from_its_output() {
        // 2^30 + 1 rows from 3 with a pad of 2^30: positions from the output pass i32::MAX,
        // from the input they would not.
        let half = 1i64 << 30;
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 3, 1]).output("y", &[1, 1, 1, 1]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.node(
            "ConvTranspose",
            &["x", "w"],
            &["y"],
            &[
                Attr::Ints("strides", &[half, 1]),
                Attr::Ints("pads", &[half, 0, 0, 0]),
            ],
        );
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        prepare(&mut graph, &[]).unwrap();
        assert_eq!(graph.shape(graph.nodes[0].outputs[0])[2], (1 << 30) + 1);
        let Err(Error::Unsupported(message)) = emit(&graph, &graph.nodes[0]) else {
            panic!("accepted")
        };
        assert!(
            message.contains("ConvTranspose_y") && message.contains("pads"),
            "{message}"
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_tensor_of_more_values_than_a_kernel_counts_is_unsupported() {
        for (op, x) in [
            ("Relu", &[1i64, 1 << 31][..]),
            ("Relu", &[1, 1 << 16, 1 << 16]),
            ("GlobalAveragePool", &[1, 1, 1 << 16, 1 << 16]),
            ("Softmax", &[1, 1 << 32]),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", x).output("y", x);
            b.node(op, &["x"], &["y"], &[]);
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            prepare(&mut graph, &[]).unwrap();
            let Err(Error::Unsupported(message)) = emit(&graph, &graph.nodes[0]) else {
                panic!("{op} of {x:?} was accepted")
            };
            assert!(message.contains(&format!("{op}_y")), "{message}");
        }
    }

    #[test]
    fn a_node_that_moves_no_data_takes_any_size() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, i64::from(i32::MAX) + 1])
            .output("y", &[1, 1]);
        b.node("Flatten", &["x"], &["y"], &[]);
        assert!(kernels_of(&b).1.is_empty());
    }

    #[test]
    fn a_broadcast_operand_is_read_through_its_own_strides() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2, 3, 4])
            .input("z", &[2, 1, 1])
            .output("y", &[1, 2, 3, 4]);
        b.node("Mul", &["x", "z"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        // Two channels of 12 values: z changes only with the channel.
        assert!(
            kernel.source.contains("let c0 = i / 12u;"),
            "{}",
            kernel.source
        );
        assert!(
            kernel.source.contains("let a = r0[c0 * 12u + c1];"),
            "{}",
            kernel.source
        );
        assert!(
            kernel.source.contains("let b = r1[c0];"),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn a_scalar_constant_becomes_a_literal() {
        for (inputs, text) in [
            (["x", "two"], "acc = acc / f32(2.0);"),
            (["two", "x"], "acc = f32(2.0) / acc;"),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4])
                .output("y", &[1, 4])
                .floats("two", &[], &[2.0]);
            b.node("Div", &inputs, &["y"], &[]);
            let (_, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert_eq!(kernel.reads.len(), 1);
            assert!(kernel.source.contains(text), "{}", kernel.source);
        }
    }

    #[test]
    fn every_arithmetic_operator_is_valid() {
        for op in ["Add", "Sub", "Mul", "Div", "Pow"] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[2, 3]).input("z", &[3]).output("y", &[2, 3]);
            b.node(op, &["x", "z"], &["y"], &[]);
            let (_, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert!(kernel.label.starts_with(op), "{}", kernel.label);
        }
    }

    #[test]
    fn every_unary_step_is_valid_for_one_value_and_for_four() {
        let steps = [
            Unary::Clamp(Activation {
                min: Some(-1.0),
                max: Some(f32::MAX),
            }),
            Unary::Sigmoid,
            Unary::HardSigmoid {
                alpha: 0.2,
                beta: 0.5,
            },
            Unary::TimesSigmoid,
            Unary::TimesHardSigmoid {
                alpha: 1.0 / 6.0,
                beta: 0.5,
            },
            Unary::LeakyRelu { alpha: 0.01 },
            Unary::Elu { alpha: 1.5 },
            Unary::Tanh,
            Unary::Sqrt,
            Unary::Square,
            Unary::Exp,
            Unary::Log,
            Unary::Erf,
            Unary::Softplus,
            Unary::Scalar {
                op: Arithmetic::Sub,
                value: 1.5,
                reversed: true,
            },
        ];
        for ty in ["f32", "vec4<f32>"] {
            let source = format!(
                "@group(0) @binding(0) var<storage, read_write> y: array<{ty}>;\n@compute @workgroup_size(1)\nfn main() {{\n    var acc = y[0];\n{}    y[0] = acc;\n}}\n",
                activation("acc", ty, &steps)
            );
            validate(&Kernel {
                label: ty.into(),
                source,
                reads: vec![],
                write: 0,
                groups: [1; 3],
            });
        }
    }

    #[test]
    fn a_part_of_no_elements_is_not_copied() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 1])
            .output("y", &[2, 1])
            .floats("none", &[2, 0], &[]);
        let inputs = ["none", "x", "none"];
        b.node("Concat", &inputs, &["y"], &[Attr::Int("axis", 1)]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(kernel.label, "Concat part 1 (Concat_y)");
    }

    #[test]
    fn the_copies_of_a_split_have_labels_of_their_own() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[4]).output("a", &[2]).output("b", &[2]);
        b.node("Split", &["x"], &["a", "b"], &[]);
        let (_, kernels) = kernels_of(&b);
        let labels: Vec<&str> = kernels.iter().map(|k| k.label.as_str()).collect();
        assert_eq!(labels, ["Copy (Split_a part 0)", "Copy (Split_a part 1)"]);
    }

    #[test]
    fn a_slice_backwards_is_a_negative_stride() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[5]).output("y", &[3]);
        b.ints("s", &[1], &[-1])
            .ints("e", &[1], &[i64::MIN])
            .ints("a", &[1], &[0])
            .ints("p", &[1], &[-2]);
        b.node("Slice", &["x", "s", "e", "a", "p"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert!(
            kernel.source.contains("r0[c0 * 4294967294u + 4u]"),
            "{}",
            kernel.source
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn an_expand_to_more_than_a_kernel_counts_is_unsupported() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1])
            .output("y", &[-1])
            .ints("t", &[1], &[1 << 40]);
        b.node("Expand", &["x", "t"], &["y"], &[]);
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        prepare(&mut graph, &[]).unwrap();
        let Err(Error::Unsupported(message)) = emit(&graph, &graph.nodes[0]) else {
            panic!("accepted")
        };
        assert!(message.contains("Expand_y"), "{message}");
    }

    #[test]
    fn a_view_of_one_element_reads_at_its_offset() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[5]).output("y", &[1]);
        b.ints("s", &[1], &[3]).ints("e", &[1], &[4]);
        b.node("Slice", &["x", "s", "e"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert!(
            kernel.source.contains("let a = r0[3u];"),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn matmul_reads_a_row_and_a_column_of_each_matrix() {
        let mut b = ModelBuilder::new(13);
        b.input("a", &[2, 1, 3, 4]).output("y", &[2, 2, 3, 5]);
        b.floats("w", &[2, 4, 5], &[1.0; 40]);
        b.node("MatMul", &["a", "w"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(kernel.groups, [1, 1, 1]);
        assert!(kernel.label.starts_with("MatMul 3x4x5"), "{}", kernel.label);
        for part in [
            "const COUNT: u32 = 60u;",
            "const K: u32 = 4u;",
            "const N: u32 = 5u;",
        ] {
            assert!(kernel.source.contains(part), "{}", kernel.source);
        }
    }

    #[test]
    fn matmul_of_vectors_and_of_many_values() {
        for (a, w, count, groups) in [
            (&[4i64][..], &[2i64, 4, 1][..], 2, [1, 1, 1]),
            (&[1, 2, 4, 3], &[3], 8, [1, 1, 1]),
            (&[3], &[3], 1, [1, 1, 1]),
            (&[1 << 15, 1], &[1, 1 << 6], 1 << 21, [1024, 32, 1]),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("a", a).input("w", w).output("y", &[-1]);
            b.node("MatMul", &["a", "w"], &["y"], &[]);
            let (_, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert_eq!(kernel.groups, groups, "{a:?} x {w:?}");
            let count = format!("const COUNT: u32 = {count}u;");
            assert!(kernel.source.contains(&count), "{}", kernel.source);
        }
    }

    #[test]
    fn softmax_lines_follow_the_opset() {
        for (opset, lines, each, stride, groups) in
            [(13, 36, 16, 36, [1, 1, 1]), (11, 1, 576, 1, [1, 1, 1])]
        {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[1, 16, 4, 9]).output("y", &[1, 16, 4, 9]);
            b.node("Softmax", &["x"], &["y"], &[Attr::Int("axis", 1)]);
            let (_, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert_eq!(kernel.groups, groups);
            for (name, value) in [("LINES", lines), ("C", each), ("STRIDE", stride)] {
                let part = format!("const {name}: u32 = {value}u;");
                assert!(kernel.source.contains(&part), "{part}\n{}", kernel.source);
            }
        }
    }

    #[test]
    fn a_mean_loops_over_the_dimensions_it_reduces() {
        for (axes, keep, each, loops) in [
            (&[1i64, 3][..], 1, 15, 2),
            // Neighbours are one loop.
            (&[2, 3], 0, 20, 1),
            (&[0, 1, 2, 3], 0, 120, 1),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[2, 3, 4, 5]).output("y", &[-1]);
            let attrs = [Attr::Ints("axes", axes), Attr::Int("keepdims", keep)];
            b.node("ReduceMean", &["x"], &["y"], &attrs);
            let (_, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            for op in ["ReduceMax", "ReduceL2"] {
                let mut b = ModelBuilder::new(13);
                b.input("x", &[2, 3, 4, 5]).output("y", &[-1]);
                b.node(op, &["x"], &["y"], &attrs);
                let (_, kernels) = kernels_of(&b);
                assert!(kernels[0].label.starts_with(op));
                validate(&kernels[0]);
            }
            let part = format!("const EACH: u32 = {each}u;");
            assert!(kernel.source.contains(&part), "{}", kernel.source);
            assert_eq!(
                kernel.source.matches("for (").count(),
                loops,
                "{}",
                kernel.source
            );
        }
    }

    #[test]
    fn pads_of_every_kind_are_valid() {
        for mode in ["constant", "edge", "reflect"] {
            // Four dimensions, the first and the last unchanged; and no dimension left.
            for (x, pads) in [
                (&[2i64, 3, 4, 5][..], &[0i64, 1, 0, 0, 0, 0, 2, 0][..]),
                (&[1, 1, 7], &[0, 0, 6, 0, 0, 6]),
            ] {
                let mut b = ModelBuilder::new(13);
                b.input("x", x).output("y", &[-1]);
                b.ints("p", &[pads.len() as i64], pads);
                b.node("Pad", &["x", "p"], &["y"], &[Attr::Str("mode", mode)]);
                let (_, kernels) = kernels_of(&b);
                let [kernel] = &kernels[..] else { panic!() };
                validate(kernel);
            }
        }
    }

    #[test]
    fn a_gemm_of_a_batch_dispatches_its_rows() {
        let gemm = |batch: i64, rows: i64| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[batch, 2]).output("y", &[batch, rows]);
            b.floats("w", &[rows, 2], &vec![1.0; 2 * rows as usize]);
            b.node("Gemm", &["x", "w"], &["y"], &[Attr::Int("transB", 1)]);
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            prepare(&mut graph, &[]).unwrap();
            emit(&graph, &graph.nodes[0])
        };
        let kernels = gemm(3, 70).unwrap();
        validate(&kernels[0]);
        assert_eq!(kernels[0].groups, [2, 3, 1]);
        assert_eq!(gemm(65535, 1).unwrap()[0].groups, [1, 65535, 1]);
        let Err(Error::Unsupported(message)) = gemm(65536, 1) else {
            panic!("accepted")
        };
        assert!(message.contains("Gemm_y"), "{message}");
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_matmul_of_more_values_than_a_kernel_counts_is_unsupported() {
        let mut b = ModelBuilder::new(13);
        b.input("a", &[1 << 16, 1]).input("w", &[1, 1 << 16]);
        b.output("y", &[-1]);
        b.node("MatMul", &["a", "w"], &["y"], &[]);
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        prepare(&mut graph, &[]).unwrap();
        let Err(Error::Unsupported(message)) = emit(&graph, &graph.nodes[0]) else {
            panic!("accepted")
        };
        assert!(message.contains("MatMul_y"), "{message}");
    }

    #[test]
    fn what_one_thread_walks_is_bounded() {
        const MOST: i64 = 1 << 20;
        let emitted = |b: &ModelBuilder| {
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            prepare(&mut graph, &[]).unwrap();
            emit(&graph, &graph.nodes[0]).map(|kernels| kernels.iter().for_each(validate))
        };
        // `over` values past the limit, or none.
        let of = |op: &str, over: i64| {
            let mut b = ModelBuilder::new(13);
            let long = MOST + over;
            // ArgMax and ArgMin give int64.
            b.output_of("y", 0, None);
            match op {
                "Softmax" | "LogSoftmax" => {
                    b.input("x", &[2, long]);
                    b.node(op, &["x"], &["y"], &[])
                }
                "ArgMax" | "ArgMin" => {
                    b.input("x", &[2, long]);
                    b.node(op, &["x"], &["y"], &[Attr::Int("axis", 1)])
                }
                // Two axes, whose sizes together are the block.
                "ReduceMean" => {
                    b.input("x", &[long / 17, 2, 17]);
                    b.node(op, &["x"], &["y"], &[Attr::Ints("axes", &[0, 2])])
                }
                "GlobalAveragePool" => {
                    b.input("x", &[1, 2, 1, long]);
                    b.node(op, &["x"], &["y"], &[])
                }
                "MatMul" => {
                    b.input("x", &[1, long]).input("w", &[long, 1]);
                    b.node(op, &["x", "w"], &["y"], &[])
                }
                // What two letters sum together.
                "Einsum" => {
                    b.input("x", &[long / 17, 17]);
                    b.node(op, &["x"], &["y"], &[Attr::Str("equation", "ij->")])
                }
                _ => {
                    b.input("x", &[1, long]);
                    b.floats("w", &[long, 1], &vec![0.0; long as usize]);
                    b.node(op, &["x", "w"], &["y"], &[])
                }
            };
            b
        };
        // 17 divides 2^20 + 1: the blocks of the Mean and the Einsum are then one past the limit too.
        assert_eq!((MOST + 1) % 17, 0);
        for (op, what) in [
            ("Softmax", "a Softmax line"),
            ("LogSoftmax", "a LogSoftmax line"),
            ("ArgMax", "an ArgMax line"),
            ("ArgMin", "an ArgMin line"),
            ("ReduceMean", "a ReduceMean block"),
            ("GlobalAveragePool", "a GlobalAveragePool plane"),
            ("MatMul", "the inner size of a MatMul"),
            ("Gemm", "the columns of a Gemm"),
            ("Einsum", "what an Einsum sums for one value"),
        ] {
            // These blocks are multiples of 17: the largest under the limit is just short.
            let under = if matches!(op, "ReduceMean" | "Einsum") {
                -16
            } else {
                0
            };
            emitted(&of(op, under)).unwrap();
            match emitted(&of(op, 1)) {
                Err(Error::Unsupported(message)) => assert!(
                    message.contains(&format!("{op}_y"))
                        && message.contains(what)
                        && message.contains("1048576"),
                    "{message}"
                ),
                Err(other) => panic!("{op}: {other}"),
                Ok(()) => panic!("{op} was accepted"),
            }
        }
    }

    #[test]
    fn the_loops_of_an_einsum_are_bounded() {
        let letters = "abcdefghijklmnopqrst";
        let reversed: String = letters.chars().rev().collect();
        // Both inputs of `rank` dimensions of 2, all of them summed.
        let emitted = |rank: usize, second: &str| {
            let equation = format!("{},{second}->", &letters[..rank]);
            let mut b = ModelBuilder::new(13);
            b.input("x", &vec![2; rank])
                .input("z", &vec![2; rank])
                .output("y", &[-1]);
            let equation = [Attr::Str("equation", &equation)];
            b.node("Einsum", &["x", "z"], &["y"], &equation);
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            prepare(&mut graph, &[]).unwrap();
            emit(&graph, &graph.nodes[0])
        };
        // Walked backwards by the other input, no dimension joins its neighbour.
        for rank in [9, 20] {
            match emitted(rank, &reversed[20 - rank..]) {
                Err(Error::Unsupported(message)) => assert!(
                    message.contains("Einsum_y") && message.contains("at most 8"),
                    "{message}"
                ),
                Err(other) => panic!("{rank}: {other}"),
                Ok(_) => panic!("{rank} loops were accepted"),
            }
        }
        for kernel in emitted(8, &reversed[12..]).unwrap() {
            assert_eq!(kernel.source.matches("for (var s").count(), 8);
            validate(&kernel);
        }
        // In the same order they are one.
        for kernel in emitted(20, letters).unwrap() {
            assert_eq!(kernel.source.matches("for (var s").count(), 1);
            validate(&kernel);
        }
    }

    fn resize_kernels(dims: &[i64], sizes: &[i64], mode: &str) -> Result<Vec<Kernel>> {
        let mut b = ModelBuilder::new(13);
        b.input("x", dims).output_of("y", 1, None);
        b.ints("z", &[4], sizes);
        b.node(
            "Resize",
            &["x", "", "", "z"],
            &["y"],
            &[Attr::Str("mode", mode)],
        );
        let mut graph = lower(&parse_model(&b.build())?)?;
        prepare(&mut graph, &[])?;
        emit(&graph, &graph.nodes[0])
    }

    #[test]
    fn resize_reads_its_positions_from_a_table() {
        for mode in ["nearest", "linear"] {
            let kernels = resize_kernels(&[2, 3, 2, 4], &[2, 3, 4, 9], mode).unwrap();
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert_eq!(kernel.groups, [2, 1, 6]);
            assert_eq!(kernel.source.contains("mix("), mode == "linear");
            let [Operand::Value(_), Operand::Constant { data, stride: 4 }] = &kernel.reads[..]
            else {
                panic!()
            };
            // Low, high and weight of the 4 rows, then of the 9 columns.
            assert_eq!(data.len(), 3 * (4 + 9));
        }
        let kernels = resize_kernels(&[1, 1, 2, 2], &[1, 1, 4, 4], "linear").unwrap();
        let Operand::Constant { data, .. } = &kernels[0].reads[1] else {
            panic!()
        };
        let axis = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.25, 0.75, 0.0];
        assert_eq!(data[..], [axis, axis].concat());
    }

    #[test]
    fn a_resize_of_more_than_a_dispatch_holds_is_unsupported() {
        const PLANES: i64 = 65535;
        let of = |n: i64, c: i64, w: i64| {
            resize_kernels(&[n, c, 1, 1], &[n, c, 1, w], "nearest").map(|k| k.len())
        };
        assert_eq!(of(1, PLANES, 2).unwrap(), 1);
        assert_eq!(of(1, 1, PLANES * 8).unwrap(), 1);
        for (n, c, w) in [
            (1, PLANES + 1, 2),
            (2, PLANES / 2 + 1, 2),
            (1, 1, PLANES * 8 + 1),
        ] {
            match of(n, c, w) {
                Err(Error::Unsupported(message)) => assert!(
                    message.contains("Resize_y") && message.contains("groups"),
                    "{message}"
                ),
                Err(other) => panic!("{other}"),
                Ok(_) => panic!("{n} {c} {w} was accepted"),
            }
        }
    }

    #[test]
    fn a_batch_is_more_layers_of_the_dispatch() {
        let emitted = |op: &str, batch: i64, group: i64| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[batch, 6, 1, 1]).output("y", &[-1; 4]);
            b.floats("w", &[6, 6 / group, 1, 1], &vec![1.0; 36 / group as usize]);
            match op {
                "Conv" => b.node(op, &["x", "w"], &["y"], &[Attr::Int("group", group)]),
                _ => b.node(op, &["x"], &["y"], &[Attr::Ints("kernel_shape", &[1, 1])]),
            };
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            prepare(&mut graph, &[]).unwrap();
            emit(&graph, &graph.nodes[0])
        };
        // Four outputs a thread, one, and one.
        for (op, group, layers) in [("Conv", 1, 2), ("Conv", 6, 6), ("MaxPool", 1, 6)] {
            for batch in [1, 3, 65535 / layers] {
                let kernels = emitted(op, batch, group).unwrap();
                validate(&kernels[0]);
                assert_eq!(kernels[0].groups, [1, 1, (batch * layers) as u32]);
                let label = &kernels[0].label;
                assert_eq!(label.contains(&format!(" x{batch} ")), batch > 1, "{label}");
                assert!(!label.contains(" x1 "), "{label}");
                // One image needs no division.
                let divides = kernels[0].source.contains("id.z %");
                assert_eq!(divides, op == "Conv" && batch > 1);
            }
            match emitted(op, 65535 / layers + 1, group) {
                Err(Error::Unsupported(message)) => {
                    assert!(message.contains(&format!("{op}_y")), "{message}")
                }
                Err(other) => panic!("{op}: {other}"),
                Ok(_) => panic!("{op} was accepted"),
            }
        }
    }

    #[test]
    fn the_label_of_a_global_average_says_the_batch() {
        for (batch, label) in [
            (1, "GlobalAveragePool (GlobalAveragePool_y)"),
            (3, "GlobalAveragePool x3 (GlobalAveragePool_y)"),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[batch, 2, 2, 2]).output("y", &[-1; 4]);
            b.node("GlobalAveragePool", &["x"], &["y"], &[]);
            assert_eq!(kernels_of(&b).1[0].label, label);
        }
    }

    #[test]
    fn the_windows_of_pools_and_the_taps_of_convs_are_bounded() {
        let emitted = |b: &ModelBuilder| {
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            prepare(&mut graph, &[]).unwrap();
            emit(&graph, &graph.nodes[0]).map(|kernels| kernels.iter().for_each(validate))
        };
        let pool = |op: &str, [kh, kw]: [i64; 2]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 1, kh, kw]).output("y", &[1, 1, 1, 1]);
            b.node(op, &["x"], &["y"], &[Attr::Ints("kernel_shape", &[kh, kw])]);
            b
        };
        // Two groups: only the input channels of one are walked.
        let conv = |op: &str, per_group: i64, [kh, kw]: [i64; 2]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 2 * per_group, kh, kw]).output("y", &[-1]);
            let dims = match op {
                "Conv" => [2, per_group, kh, kw],
                _ => [2 * per_group, 1, kh, kw],
            };
            let weights = vec![0.0; dims.iter().product::<i64>() as usize];
            b.floats("w", &dims, &weights);
            b.node(op, &["x", "w"], &["y"], &[Attr::Int("group", 2)]);
            b
        };
        // 2^20 values, and 2^20 + 1 = 17 * 61681.
        let at = [1024, 1024];
        let over = [17, 61681];
        let cases = [
            ("MaxPool", pool("MaxPool", at), pool("MaxPool", over)),
            (
                "AveragePool",
                pool("AveragePool", at),
                pool("AveragePool", over),
            ),
            (
                "Conv",
                conv("Conv", 16, [256, 256]),
                conv("Conv", 17, [1, 61681]),
            ),
            (
                "ConvTranspose",
                conv("ConvTranspose", 16, [256, 256]),
                conv("ConvTranspose", 17, [1, 61681]),
            ),
        ];
        for (op, under, over) in cases {
            emitted(&under).unwrap();
            match emitted(&over) {
                Err(Error::Unsupported(message)) => assert!(
                    message.contains(&format!("{op}_y"))
                        && message.contains("1048577")
                        && message.contains("1048576"),
                    "{message}"
                ),
                Err(other) => panic!("{op}: {other}"),
                Ok(()) => panic!("{op} was accepted"),
            }
        }
    }
}
