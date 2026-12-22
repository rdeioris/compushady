//! The seam: from a node and its shapes to shader source. Nothing above this module knows
//! the kernels are WGSL, so another emitter can replace it.

mod conv;
mod elementwise;
mod matrix;
mod pool;

use crate::onnx::graph::{Activation, Graph, Node, Op, Pool, ValueId};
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
    /// The read-write storage buffer, an `array<f32>` at binding `reads.len()`.
    pub write: ValueId,
    pub groups: [u32; 3],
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

/// Statements clamping `variable` (of WGSL type `ty`). The bounds must be finite (`lower` sees
/// to it). They are written with the digits of a double: the short form of an f32 can lie above
/// f32::MAX (3.4028235e38), which Tint, in the browser, refuses.
pub(crate) fn activation(variable: &str, ty: &str, act: &Option<Activation>) -> String {
    let mut out = String::new();
    if let Some(Activation { min, max }) = act {
        if let Some(min) = min {
            out += &format!(
                "    {variable} = max({variable}, {ty}({:?}));\n",
                f64::from(*min)
            );
        }
        if let Some(max) = max {
            out += &format!(
                "    {variable} = min({variable}, {ty}({:?}));\n",
                f64::from(*max)
            );
        }
    }
    out
}

/// The declarations of the buffers: `reads` as `name: type`, then `write` as an `array<f32>`.
pub(crate) fn storage(reads: &[&str], write: &str) -> String {
    let mut out = String::new();
    for (binding, read) in reads.iter().enumerate() {
        out += &format!("@group(0) @binding({binding}) var<storage, read> {read};\n");
    }
    out + &format!(
        "@group(0) @binding({}) var<storage, read_write> {write}: array<f32>;\n",
        reads.len()
    )
}

/// Checks that the kernels can hold the node's numbers: they count and index in 32 bits, signed
/// where padding makes a position negative.
fn fits(graph: &Graph, node: &Node) -> Result<()> {
    const MAX: usize = i32::MAX as usize;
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
    let (kernel, strides, dilations, pads) = match &node.op {
        Op::Conv {
            kernel,
            strides,
            dilations,
            pads,
            ..
        } => (kernel, strides, dilations, pads),
        Op::MaxPool(pool) | Op::AveragePool { pool, .. } => {
            let Pool {
                kernel,
                strides,
                pads,
                ..
            } = pool;
            (kernel, strides, &[1; 2], pads)
        }
        _ => return Ok(()),
    };
    for (what, numbers) in [
        ("kernel", &kernel[..]),
        ("strides", strides),
        ("dilations", dilations),
        ("pads", pads),
    ] {
        if numbers.iter().any(|n| *n > MAX) {
            return Err(too_large(format!("{what} {numbers:?}")));
        }
    }
    // No position a kernel computes is beyond the padded input and one window more.
    let input = graph.shape(node.inputs[0]);
    for axis in 0..2 {
        let window = (kernel[axis] - 1).saturating_mul(dilations[axis]);
        let reach = [input[2 + axis], pads[axis], pads[axis + 2], window, 1]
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
    if matches!(
        node.op,
        Op::Reshape { .. } | Op::Flatten { .. } | Op::Identity
    ) {
        return Ok(Vec::new());
    }
    fits(graph, node)?;
    Ok(match &node.op {
        Op::Conv { .. } => vec![conv::conv(graph, node)],
        Op::MaxPool(_) | Op::AveragePool { .. } => vec![pool::pool(graph, node)],
        Op::GlobalAveragePool => vec![pool::global_average(graph, node)],
        Op::Add { .. } => vec![elementwise::add(graph, node)],
        Op::Clamp(_) => vec![elementwise::clamp(graph, node)],
        Op::Concat { .. } => elementwise::concat(graph, node),
        Op::Gemm { .. } => vec![matrix::gemm(graph, node)],
        Op::Softmax { .. } => vec![matrix::softmax(graph, node)],
        Op::Reshape { .. }
        | Op::Flatten { .. }
        | Op::Identity
        | Op::BatchNormalization { .. }
        | Op::Shape { .. }
        | Op::Gather { .. }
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
        assert_eq!(activation("acc", "f32", &None), "");
        let relu6 = activation(
            "acc",
            "vec4<f32>",
            &Some(Activation {
                min: Some(0.0),
                max: Some(6.0),
            }),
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
            &Some(Activation {
                min: Some(-0.0),
                max: Some(f32::MAX),
            }),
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
        b.node(
            "Clip",
            &["z"],
            &["c"],
            &[Attr::Float("min", -1.0), Attr::Float("max", 1.0)],
        );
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
            kernels[2].source.contains("const OFFSET: u32 = 0u;")
                && kernels[3].source.contains("const OFFSET: u32 = 180000u;")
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
            kernel
                .source
                .contains("var acc = a[i];\n    y[OFFSET + i] = acc;"),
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
}
