//! Nodes whose inputs are all constants, computed on the CPU: shape arithmetic, and the grids
//! detectors add to their outputs.
//!
//! Every number here comes from the file, so nothing indexes or divides without a check.

use crate::onnx::ElementType;
use crate::onnx::graph::{Activation, Arithmetic, Comparison, Data, Function, Node, Op, Unary};
use crate::onnx::kernels::erf;
use crate::onnx::proto;
use crate::onnx::view::View;
use crate::{Error, Result};

fn invalid(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Value(format!("ONNX node {:?}: {what}", node.name))
}

fn unsupported(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("ONNX node {:?}: {what}", node.name))
}

/// The number of elements, `None` when it does not fit.
fn count(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
}

fn length(data: &Data) -> usize {
    match data {
        Data::F32(d) => d.len(),
        Data::I64(d) => d.len(),
        Data::U64(d) => d.len(),
        Data::Bool(d) => d.len(),
    }
}

/// The indices `view` gives, over the coordinates of `shape` in order; `total` is its number of
/// elements. An index before the start becomes one past any end, which `pick` refuses.
fn indices(shape: &[usize], total: usize, view: &View) -> Vec<usize> {
    let mut out = Vec::with_capacity(total);
    let mut at = vec![0usize; shape.len()];
    let mut index = view.offset;
    for _ in 0..total {
        out.push(usize::try_from(index).unwrap_or(usize::MAX));
        for axis in (0..shape.len()).rev() {
            let stride = view.strides[axis];
            at[axis] += 1;
            index = index.wrapping_add(stride);
            if at[axis] < shape[axis] {
                break;
            }
            index = index.wrapping_sub(stride.wrapping_mul(shape[axis] as i64));
            at[axis] = 0;
        }
    }
    out
}

/// The elements at `at`; `None` when one is not there.
fn pick(data: &Data, at: &[usize]) -> Option<Data> {
    fn picked<T: Copy>(data: &[T], at: &[usize]) -> Option<Vec<T>> {
        at.iter().map(|i| data.get(*i).copied()).collect()
    }
    Some(match data {
        Data::F32(d) => Data::F32(picked(d, at)?),
        Data::I64(d) => Data::I64(picked(d, at)?),
        Data::U64(d) => Data::U64(picked(d, at)?),
        Data::Bool(d) => Data::Bool(picked(d, at)?),
    })
}

/// What the kernels do to one value (`kernels::activation`), on the CPU.
fn step(v: f32, step: &Unary) -> f32 {
    let hard = |alpha: f32, beta: f32| (alpha * v + beta).clamp(0.0, 1.0);
    let sigmoid = 1.0 / (1.0 + (-v).exp());
    match *step {
        // Not f32::clamp, which panics when the file's min is above its max.
        Unary::Clamp(Activation { min, max }) => {
            let v = min.map_or(v, |min| v.max(min));
            max.map_or(v, |max| v.min(max))
        }
        Unary::Sigmoid => sigmoid,
        Unary::TimesSigmoid => v * sigmoid,
        Unary::HardSigmoid { alpha, beta } => hard(alpha, beta),
        Unary::TimesHardSigmoid { alpha, beta } => v * hard(alpha, beta),
        Unary::LeakyRelu { alpha } => {
            if v < 0.0 {
                alpha * v
            } else {
                v
            }
        }
        Unary::Elu { alpha } => {
            if v < 0.0 {
                alpha * v.exp_m1()
            } else {
                v
            }
        }
        Unary::Tanh => v.tanh(),
        Unary::Sqrt => v.sqrt(),
        Unary::Square => v * v,
        Unary::Exp => v.exp(),
        Unary::Log => v.ln(),
        Unary::Erf => erf(v),
        Unary::Softplus => v.max(0.0) + (-v.abs()).exp().ln_1p(),
        Unary::Abs => v.abs(),
        Unary::Sign => match v == 0.0 || v.is_nan() {
            true => v,
            false => v.signum(),
        },
        Unary::Ceil => v.ceil(),
        Unary::Floor => v.floor(),
        Unary::Round => v.round_ties_even(),
        Unary::Softsign => v / (1.0 + v.abs()),
        // In f64, where the exp of what is not yet 0 fits.
        Unary::Swish { alpha } => over_exp(v, -f64::from(alpha) * f64::from(v)),
        Unary::GeluTanh => {
            let x = f64::from(v);
            over_exp(v, x * (-1.595_769_2 - 0.071_354_82 * x * x))
        }
        Unary::Celu { alpha } => {
            let u = v * alpha.recip();
            if u < -5.960_464_5e-8 {
                alpha * u.exp_m1()
            } else {
                v
            }
        }
        Unary::Threshold { alpha } => match v > alpha {
            true => v,
            false => 0.0,
        },
        Unary::Shrink { bias, bound } => match v {
            v if v < -bound => v + bias,
            v if v > bound => v - bias,
            _ => 0.0,
        },
        Unary::Function(function) => of(function, f64::from(v)) as f32,
        Unary::Scalar {
            op,
            value,
            reversed: false,
        } => float(op, v, value),
        Unary::Scalar {
            op,
            value,
            reversed: true,
        } => float(op, value, v),
    }
}

/// `v / (1 + exp(t))`
fn over_exp(v: f32, t: f64) -> f32 {
    (f64::from(v) / (1.0 + t.exp())) as f32
}

fn of(function: Function, v: f64) -> f64 {
    match function {
        Function::Sin => v.sin(),
        Function::Cos => v.cos(),
        Function::Tan => v.tan(),
        Function::Asin => v.asin(),
        Function::Acos => v.acos(),
        Function::Atan => v.atan(),
        Function::Sinh => v.sinh(),
        Function::Cosh => v.cosh(),
        Function::Asinh => v.asinh(),
        Function::Acosh => v.acosh(),
        Function::Atanh => v.atanh(),
        Function::Expm1 => v.exp_m1(),
        Function::Log1p => v.ln_1p(),
        Function::Gelu => crate::onnx::cpu::gelu(v, false),
        Function::Mish => v * (v.max(0.0) + (-v.abs()).exp().ln_1p()).tanh(),
    }
}

fn float(op: Arithmetic, a: f32, b: f32) -> f32 {
    match op {
        Arithmetic::Add => a + b,
        Arithmetic::Sub => a - b,
        Arithmetic::Mul => a * b,
        Arithmetic::Div => a / b,
        Arithmetic::Pow => a.powf(b),
        Arithmetic::Max => a.max(b),
        Arithmetic::Min => a.min(b),
        Arithmetic::Fmod => a % b,
        Arithmetic::Slope => match a < 0.0 {
            true => a * b,
            false => a,
        },
        Arithmetic::Mod => match a % b {
            rest if rest != 0.0 && (rest < 0.0) != (b < 0.0) => rest + b,
            rest => rest,
        },
    }
}

fn integer(node: &Node, op: Arithmetic, a: i64, b: i64) -> Result<i64> {
    let result = match op {
        Arithmetic::Add => a.checked_add(b),
        Arithmetic::Sub => a.checked_sub(b),
        Arithmetic::Mul => a.checked_mul(b),
        Arithmetic::Div => a.checked_div(b),
        Arithmetic::Pow => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
        Arithmetic::Slope => match a < 0 {
            true => a.checked_mul(b),
            false => Some(a),
        },
        Arithmetic::Max => Some(a.max(b)),
        Arithmetic::Min => Some(a.min(b)),
        // The one quotient that overflows, of the least integer by -1, leaves a remainder of 0.
        Arithmetic::Fmod => (b != 0).then(|| a.wrapping_rem(b)),
        // The sum is of two numbers of opposite signs.
        Arithmetic::Mod => (b != 0).then(|| match a.wrapping_rem(b) {
            rest if rest != 0 && (rest < 0) != (b < 0) => rest + b,
            rest => rest,
        }),
    };
    result.ok_or_else(|| invalid(node, format!("{op:?} of the integers {a} and {b}")))
}

/// The data of a node after the shape pass resolved it. `shape` is its output's, whose size the
/// caller has bounded. `None` for an operator that is not computed here.
pub(crate) fn evaluate(
    node: &Node,
    shape: &[usize],
    inputs: &[(&[usize], &Data)],
) -> Option<Result<Data>> {
    let taken = match node.op {
        Op::Identity | Op::View(_) | Op::Unary(_) | Op::Not | Op::Cast { .. } => 1,
        Op::Binary { .. } | Op::Compare(_) => 2,
        Op::Where => 3,
        Op::Concat { .. } => inputs.len().max(1),
        _ => return None,
    };
    let inconsistent = || invalid(node, "constants that do not fit their shapes");
    let whole = |(shape, data): &(&[usize], &Data)| count(shape) == Some(length(data));
    Some(match count(shape) {
        Some(total) if inputs.len() == taken && inputs.iter().all(whole) => {
            computed(node, shape, total, inputs).and_then(|data| match length(&data) == total {
                true => Ok(data),
                false => Err(inconsistent()),
            })
        }
        _ => Err(inconsistent()),
    })
}

/// `evaluate` with the number of inputs and their lengths checked; `total` is that of `shape`.
fn computed(
    node: &Node,
    shape: &[usize],
    total: usize,
    inputs: &[(&[usize], &Data)],
) -> Result<Data> {
    let mixed = || unsupported(node, "constants of these types");
    let inconsistent = || invalid(node, "constants that do not fit their shapes");
    let first = inputs[0].1;
    // An input broadcast to the output.
    let spread = |(from, data): (&[usize], &Data)| {
        let missing = shape.len().checked_sub(from.len())?;
        let mut pairs = from.iter().zip(&shape[missing..]);
        if !pairs.all(|(from, to)| *from == 1 || from == to) {
            return None;
        }
        pick(data, &indices(shape, total, &View::broadcast(from, shape)))
    };
    match &node.op {
        Op::Identity => Ok(first.clone()),
        Op::View(view) => {
            if view.strides.len() != shape.len() {
                return Err(inconsistent());
            }
            pick(first, &indices(shape, total, view)).ok_or_else(inconsistent)
        }
        Op::Unary(steps) => match first {
            Data::F32(data) => Ok(Data::F32(
                data.iter().map(|v| steps.iter().fold(*v, step)).collect(),
            )),
            _ => Err(mixed()),
        },
        Op::Binary { op, act } => {
            let a = spread(inputs[0]).ok_or_else(inconsistent)?;
            let b = spread(inputs[1]).ok_or_else(inconsistent)?;
            match (a, b) {
                (Data::F32(a), Data::F32(b)) => Ok(Data::F32(
                    a.iter()
                        .zip(&b)
                        .map(|(a, b)| act.iter().fold(float(*op, *a, *b), step))
                        .collect(),
                )),
                (Data::I64(a), Data::I64(b)) => a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| integer(node, *op, *a, *b))
                    .collect::<Result<_>>()
                    .map(Data::I64),
                _ => Err(mixed()),
            }
        }
        Op::Compare(comparison) => {
            let a = spread(inputs[0]).ok_or_else(inconsistent)?;
            let b = spread(inputs[1]).ok_or_else(inconsistent)?;
            compared(*comparison, &a, &b).ok_or_else(mixed)
        }
        Op::Not => match first {
            Data::Bool(data) => Ok(Data::Bool(data.iter().map(|v| !v).collect())),
            _ => Err(mixed()),
        },
        Op::Where => {
            let Data::Bool(chosen) = spread(inputs[0]).ok_or_else(inconsistent)? else {
                return Err(invalid(node, "a condition that is not boolean"));
            };
            let a = spread(inputs[1]).ok_or_else(inconsistent)?;
            let b = spread(inputs[2]).ok_or_else(inconsistent)?;
            either(&chosen, &a, &b).ok_or_else(mixed)
        }
        Op::Concat { axis } => {
            let rank = shape.len();
            let axis = if *axis < 0 {
                axis.checked_add(rank as i64)
            } else {
                Some(*axis)
            };
            let axis = axis
                .and_then(|a| usize::try_from(a).ok())
                .filter(|a| *a < rank)
                .ok_or_else(inconsistent)?;
            if total == 0 {
                // The sizes around the axis can then be anything, too large to count.
                return pick(first, &[]).ok_or_else(inconsistent);
            }
            joined(shape, axis, total, inputs).ok_or_else(mixed)
        }
        Op::Cast { to } => cast(first, *to)
            .ok_or_else(|| unsupported(node, format!("Cast to {}", ElementType::from_onnx(*to)))),
        _ => unreachable!("evaluate computes no other operator"),
    }
}

/// `None` when the two are of different types, or of one that is not compared so.
fn compared(comparison: Comparison, a: &Data, b: &Data) -> Option<Data> {
    fn each<T: PartialOrd>(comparison: Comparison, a: &[T], b: &[T]) -> Option<Vec<bool>> {
        let holds: fn(&T, &T) -> bool = match comparison {
            Comparison::Equal => |a, b| a == b,
            Comparison::Less => |a, b| a < b,
            Comparison::LessOrEqual => |a, b| a <= b,
            Comparison::Greater => |a, b| a > b,
            Comparison::GreaterOrEqual => |a, b| a >= b,
            Comparison::And | Comparison::Or | Comparison::Xor => return None,
        };
        Some(a.iter().zip(b).map(|(a, b)| holds(a, b)).collect())
    }
    Some(Data::Bool(match (a, b) {
        (Data::F32(a), Data::F32(b)) => each(comparison, a, b)?,
        (Data::I64(a), Data::I64(b)) => each(comparison, a, b)?,
        (Data::U64(a), Data::U64(b)) => each(comparison, a, b)?,
        (Data::Bool(a), Data::Bool(b)) => {
            let holds: fn(bool, bool) -> bool = match comparison {
                Comparison::Equal => |a, b| a == b,
                Comparison::And => |a, b| a && b,
                Comparison::Or => |a, b| a || b,
                Comparison::Xor => |a, b| a != b,
                _ => return None,
            };
            a.iter().zip(b).map(|(a, b)| holds(*a, *b)).collect()
        }
        _ => return None,
    }))
}

/// The elements of `a` where `chosen`, those of `b` elsewhere. `None` when the two are of
/// different types.
fn either(chosen: &[bool], a: &Data, b: &Data) -> Option<Data> {
    fn each<T: Copy>(chosen: &[bool], a: &[T], b: &[T]) -> Vec<T> {
        let pairs = a.iter().zip(b);
        let one = |(chosen, (a, b)): (&bool, (&T, &T))| if *chosen { *a } else { *b };
        chosen.iter().zip(pairs).map(one).collect()
    }
    Some(match (a, b) {
        (Data::F32(a), Data::F32(b)) => Data::F32(each(chosen, a, b)),
        (Data::I64(a), Data::I64(b)) => Data::I64(each(chosen, a, b)),
        (Data::U64(a), Data::U64(b)) => Data::U64(each(chosen, a, b)),
        (Data::Bool(a), Data::Bool(b)) => Data::Bool(each(chosen, a, b)),
        _ => return None,
    })
}

/// `None` when the parts are of different types, or too short. `total` is not 0.
fn joined(
    shape: &[usize],
    axis: usize,
    total: usize,
    inputs: &[(&[usize], &Data)],
) -> Option<Data> {
    // Every part gives a run of values for each position before the axis.
    let runs: usize = shape[..axis].iter().product();
    macro_rules! join {
        ($kind:ident) => {{
            let mut parts = Vec::new();
            for (_, data) in inputs {
                let Data::$kind(data) = data else { return None };
                // One with no elements would cost a step for every run and give nothing.
                if !data.is_empty() {
                    parts.push((data.len() / runs, data));
                }
            }
            let mut out = Vec::with_capacity(total);
            for run in 0..runs {
                for (length, data) in &parts {
                    out.extend_from_slice(data.get(run * length..(run + 1) * length)?);
                }
            }
            Some(Data::$kind(out))
        }};
    }
    match inputs[0].1 {
        Data::F32(_) => join!(F32),
        Data::I64(_) => join!(I64),
        Data::U64(_) => join!(U64),
        Data::Bool(_) => join!(Bool),
    }
}

/// `at` are indices of `axis`, in the order of their own tensor. `None` when one is outside it.
pub(crate) fn gather(shape: &[usize], data: &Data, axis: usize, at: &[usize]) -> Option<Data> {
    let size = *shape.get(axis)?;
    if at.iter().any(|index| *index >= size) {
        return None;
    }
    if at.is_empty() || shape[..axis].contains(&0) || shape[axis + 1..].contains(&0) {
        return pick(data, &[]);
    }
    // No dimension is 0, so these are at most the number of elements.
    let outer = count(&shape[..axis])?;
    let inner = count(&shape[axis + 1..])?;
    let mut picked = Vec::with_capacity(outer * at.len() * inner);
    for before in 0..outer {
        for index in at {
            let first = (before * size + index) * inner;
            picked.extend(first..first + inner);
        }
    }
    pick(data, &picked)
}

/// How many values a Range has; `None` for a delta of 0, numbers that are not finite or not of
/// one type.
pub(crate) fn range_length(start: &Data, limit: &Data, delta: &Data) -> Option<usize> {
    match (start, limit, delta) {
        (Data::I64(s), Data::I64(l), Data::I64(d)) => {
            let [s, l, d] = [s, l, d].map(|v| v.first().copied().map(i128::from));
            let (s, l, d) = (s?, l?, d?);
            if d == 0 {
                return None;
            }
            // Rounded up, for either sign.
            let span = (l - s) * d.signum();
            usize::try_from((span.max(0) + d.abs() - 1) / d.abs()).ok()
        }
        (Data::F32(s), Data::F32(l), Data::F32(d)) => {
            let [s, l, d] = [s, l, d].map(|v| v.first().copied().map(f64::from));
            let length = ((l? - s?) / d?).ceil();
            // A delta of 0 gives an infinity or NaN.
            length.is_finite().then(|| length.max(0.0) as usize)
        }
        _ => None,
    }
}

/// The values of a Range of the `length` that `range_length` gave.
pub(crate) fn range(start: &Data, delta: &Data, length: usize) -> Option<Data> {
    match (start, delta) {
        (Data::I64(s), Data::I64(d)) => {
            let (s, d) = (*s.first()?, *d.first()?);
            // Every value is before the limit, though `i * d` alone may not fit: wrapping is
            // then exact.
            let value = |i: usize| s.wrapping_add((i as i64).wrapping_mul(d));
            Some(Data::I64((0..length).map(value).collect()))
        }
        (Data::F32(s), Data::F32(d)) => {
            let (s, d) = (*s.first()?, *d.first()?);
            Some(Data::F32((0..length).map(|i| s + i as f32 * d).collect()))
        }
        _ => None,
    }
}

/// `length` copies of the first element of `value`.
pub(crate) fn filled(value: &Data, length: usize) -> Option<Data> {
    Some(match value {
        Data::F32(d) => Data::F32(vec![*d.first()?; length]),
        Data::I64(d) => Data::I64(vec![*d.first()?; length]),
        Data::U64(d) => Data::U64(vec![*d.first()?; length]),
        Data::Bool(d) => Data::Bool(vec![*d.first()?; length]),
    })
}

/// The integers of an EyeLike; `length` is `rows * columns`.
pub(crate) fn eye([rows, columns]: [usize; 2], length: usize, offset: i64) -> Data {
    let mut out = vec![0; length];
    // With no columns there is nothing to walk, however many rows.
    for row in 0..rows.min(length) {
        let column = i64::try_from(row).ok().and_then(|r| r.checked_add(offset));
        let column = column.and_then(|c| usize::try_from(c).ok());
        if let Some(column) = column.filter(|c| *c < columns) {
            out[row * columns + column] = 1;
        }
    }
    Data::I64(out)
}

/// `None` for a type constants are not kept in.
pub(crate) fn cast(data: &Data, to: i32) -> Option<Data> {
    let numbers: Data = match data {
        Data::Bool(d) => Data::I64(d.iter().map(|v| i64::from(*v)).collect()),
        other => other.clone(),
    };
    // An int32 keeps the low bits of an integer, and the nearest end of its range of a float.
    let narrow = |v: i64| i64::from(v as i32);
    Some(match (numbers, to) {
        (Data::I64(d), proto::FLOAT) => Data::F32(d.iter().map(|v| *v as f32).collect()),
        (Data::U64(d), proto::FLOAT) => Data::F32(d.iter().map(|v| *v as f32).collect()),
        (data @ Data::F32(_), proto::FLOAT) => data,
        (Data::F32(d), proto::INT64) => Data::I64(d.iter().map(|v| *v as i64).collect()),
        (Data::F32(d), proto::INT32) => Data::I64(d.iter().map(|v| i64::from(*v as i32)).collect()),
        (data @ Data::I64(_), proto::INT64) => data,
        (Data::I64(d), proto::INT32) => Data::I64(d.into_iter().map(narrow).collect()),
        (Data::F32(d), proto::BOOL) => Data::Bool(d.iter().map(|v| *v != 0.0).collect()),
        (Data::I64(d), proto::BOOL) => Data::Bool(d.iter().map(|v| *v != 0).collect()),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{evaluate, filled, gather, range, range_length};
    use crate::Error;
    use crate::onnx::graph::{Arithmetic, Data, Element, Graph, Kinds, Node, Op, lower};
    use crate::onnx::passes::shapes::infer;
    use crate::onnx::proto::{self, parse_model};
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::view::View;

    fn graph(b: &ModelBuilder) -> crate::Result<Graph> {
        let mut graph = lower(&parse_model(&b.build())?)?;
        infer(&mut graph, &[])?;
        Ok(graph)
    }

    /// A model of `x: [1, 4, 3, 5]` with a Relu of it, beside which `build` folds constants.
    fn model(build: impl FnOnce(&mut ModelBuilder)) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4, 3, 5]).output("y", &[1, 4, 3, 5]);
        build(&mut b);
        b.node("Relu", &["x"], &["y"], &[]);
        graph(&b)
    }

    fn folded<'g>(graph: &'g Graph, name: &str) -> (&'g [usize], &'g Data) {
        let value = graph.values.iter().find(|v| v.name == name).unwrap();
        (
            value.shape.as_deref().unwrap(),
            value.data.as_ref().expect("a constant"),
        )
    }

    fn value_error(result: crate::Result<Graph>, part: &str) {
        match result {
            Err(Error::Value(message)) => assert!(message.contains(part), "{message}"),
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted, expected an error about {part}"),
        }
    }

    fn unsupported_error(result: crate::Result<Graph>, part: &str) {
        match result {
            Err(Error::Unsupported(message)) => assert!(message.contains(part), "{message}"),
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted, expected {part} to be unsupported"),
        }
    }

    fn scalar_float(b: &mut ModelBuilder, name: &str, value: f32) {
        b.floats(name, &[], &[value]);
    }

    #[test]
    fn the_functions_of_one_value() {
        let g = model(|b| {
            b.floats("c", &[4], &[-2.0, 0.5, 1.0, 100.0]);
            b.floats("d", &[], &[0.75]).ints("i", &[2], &[-3, 4]);
            b.ints("j", &[], &[1]);
            b.node("Erf", &["c"], &["erf"], &[])
                .node("Softplus", &["c"], &["plus"], &[])
                .node("Reciprocal", &["c"], &["one over"], &[])
                .node("Exp", &["d"], &["e"], &[])
                .node("Log", &["e"], &["log"], &[])
                .node("Max", &["c", "d"], &["max"], &[])
                .node("Min", &["i", "j"], &["min"], &[]);
        })
        .unwrap();
        let near = |name: &str, expected: &[f32]| {
            let (_, Data::F32(found)) = folded(&g, name) else {
                panic!()
            };
            assert_eq!(found.len(), expected.len());
            for (a, e) in found.iter().zip(expected) {
                assert!(
                    (a - e).abs() <= 3e-7 * e.abs().max(1.0),
                    "{name}: {a}, not {e}"
                );
            }
        };
        near("erf", &[-0.995_322_3, 0.520_499_9, 0.842_700_8, 1.0]);
        near("plus", &[0.126_928, 0.974_077, 1.313_261_7, 100.0]);
        near("one over", &[-0.5, 2.0, 1.0, 0.01]);
        near("log", &[0.75]);
        near("max", &[0.75, 0.75, 1.0, 100.0]);
        assert_eq!(folded(&g, "min").1, &Data::I64(vec![-3, 1]));
    }

    #[test]
    fn a_mask_from_a_comparison() {
        let g = model(|b| {
            b.floats("c", &[2, 2], &[1.0, 0.0, 1.0, 1.0]);
            b.floats("zero", &[], &[0.0]).ints("i", &[2], &[7, 8]);
            b.floats("nine", &[], &[9.0]);
            b.ints("j", &[], &[8]).ints("k", &[1], &[-1]);
            b.node("Equal", &["c", "zero"], &["masked"], &[])
                .node("Cast", &["masked"], &["mask"], &[Attr::Int("to", 9)])
                .node("Where", &["mask", "nine", "c"], &["floats"], &[])
                .node("Equal", &["i", "j"], &["same"], &[])
                .node("Where", &["same", "k", "i"], &["integers"], &[])
                .node("Equal", &["same", "mask"], &["booleans"], &[]);
        })
        .unwrap();
        let mask = Data::Bool(vec![false, true, false, false]);
        assert_eq!(folded(&g, "mask"), (&[2, 2][..], &mask));
        let floats = Data::F32(vec![1.0, 9.0, 1.0, 1.0]);
        assert_eq!(folded(&g, "floats").1, &floats);
        assert_eq!(folded(&g, "integers").1, &Data::I64(vec![7, -1]));
        let booleans = Data::Bool(vec![true, true, true, false]);
        assert_eq!(folded(&g, "booleans"), (&[2, 2][..], &booleans));
        // Two types, and a condition that is not one.
        let mixed = |op: &'static str, inputs: &'static [&str]| {
            model(|b| {
                b.floats("f", &[1], &[1.0]).ints("i", &[1], &[1]);
                b.bools("t", &[1], &[true]);
                b.node(op, inputs, &["z"], &[]);
            })
        };
        unsupported_error(mixed("Equal", &["f", "i"]), "Equal_z");
        unsupported_error(mixed("Where", &["t", "f", "i"]), "Where_z");
        value_error(mixed("Where", &["i", "f", "f"]), "not boolean");
        value_error(mixed("Or", &["t", "i"]), "not boolean");
        let g = model(|b| {
            b.ints("i", &[3], &[7, 8, 9]).ints("j", &[], &[8]);
            b.node("Less", &["i", "j"], &["below"], &[])
                .node("GreaterOrEqual", &["i", "j"], &["others"], &[])
                .node("Xor", &["below", "others"], &["all"], &[])
                .node("Not", &["below"], &["inverse"], &[]);
        })
        .unwrap();
        let of = |values: [bool; 3]| Data::Bool(values.to_vec());
        assert_eq!(folded(&g, "below").1, &of([true, false, false]));
        assert_eq!(folded(&g, "others").1, &of([false, true, true]));
        assert_eq!(folded(&g, "all").1, &of([true; 3]));
        assert_eq!(folded(&g, "inverse").1, &of([false, true, true]));
        let g = model(|b| {
            b.floats("n", &[1], &[f32::NAN]);
            b.node("Equal", &["n", "n"], &["e"], &[]);
        })
        .unwrap();
        assert_eq!(folded(&g, "e").1, &Data::Bool(vec![false]));
    }

    #[test]
    fn an_identity_matrix() {
        let of = |attrs: &[Attr]| {
            model(|b| {
                b.ints("s", &[2], &[2, 3]).ints("i", &[1, 2], &[5, 6]);
                b.node("ConstantOfShape", &["s"], &["c"], &[]);
                b.node("EyeLike", &["c"], &["e"], attrs);
                b.node("EyeLike", &["i"], &["own"], &[]);
            })
        };
        let g = of(&[]).unwrap();
        let ones = Data::F32(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert_eq!(folded(&g, "e"), (&[2, 3][..], &ones));
        assert_eq!(folded(&g, "own").1, &Data::I64(vec![1, 0]));
        let g = of(&[Attr::Int("k", 1), Attr::Int("dtype", 7)]).unwrap();
        assert_eq!(folded(&g, "e").1, &Data::I64(vec![0, 1, 0, 0, 0, 1]));
        let g = of(&[Attr::Int("k", -1), Attr::Int("dtype", 9)]).unwrap();
        let below = Data::Bool(vec![false, false, false, true, false, false]);
        assert_eq!(folded(&g, "e").1, &below);
        for far in [i64::MIN, i64::MAX] {
            let g = of(&[Attr::Int("k", far)]).unwrap();
            assert_eq!(folded(&g, "e").1, &Data::F32(vec![0.0; 6]));
        }
        unsupported_error(of(&[Attr::Int("dtype", 11)]), "EyeLike_e");
        // The shape alone is read, so a computed tensor will do; it must be a matrix.
        value_error(
            model(|b| {
                b.node("EyeLike", &["x"], &["e"], &[]);
            }),
            "EyeLike_e",
        );
        let g = model(|b| {
            b.ints("m", &[2], &[20, 3]);
            b.node("Reshape", &["x", "m"], &["r"], &[])
                .node("EyeLike", &["r"], &["e"], &[]);
        })
        .unwrap();
        assert_eq!(folded(&g, "e").0, [20, 3]);
        // No columns: nothing to walk, however many rows.
        let g = model(|b| {
            b.ints("s", &[2], &[i64::MAX, 0]);
            b.node("ConstantOfShape", &["s"], &["c"], &[]);
            b.node("EyeLike", &["c"], &["e"], &[]);
        })
        .unwrap();
        assert_eq!(folded(&g, "e").1, &Data::F32(Vec::new()));
    }

    #[test]
    fn an_anchor_grid() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4, 3, 5])
            .input("z", &[1, 2, 15])
            .output("y", &[1, 2, 15]);
        b.ints("two", &[], &[2]).ints("three", &[], &[3]);
        b.ints("first", &[1], &[0]).ints("second", &[1], &[1]);
        b.ints("flat", &[1], &[-1]);
        b.ints("row", &[2], &[1, -1]).ints("column", &[2], &[-1, 1]);
        scalar_float(&mut b, "zero", 0.0);
        scalar_float(&mut b, "one", 1.0);
        scalar_float(&mut b, "half", 0.5);
        let axis = |a| [Attr::Int("axis", a)];
        let to_float = [Attr::Int("to", i64::from(proto::FLOAT))];
        b.node("Shape", &["x"], &["s"], &[]);
        b.node("Gather", &["s", "two"], &["h"], &axis(0));
        b.node("Gather", &["s", "three"], &["w"], &axis(0));
        for (size, line) in [("w", "sx"), ("h", "sy")] {
            let float = format!("{size}f");
            let range = format!("{line}0");
            b.node("Cast", &[size], &[&float], &to_float);
            b.node("Range", &["zero", &float, "one"], &[&range], &[]);
            b.node("Add", &[&range, "half"], &[line], &[]);
        }
        b.node("Unsqueeze", &["h", "first"], &["h1"], &[]);
        b.node("Unsqueeze", &["w", "first"], &["w1"], &[]);
        b.node("Concat", &["h1", "w1"], &["image"], &axis(0));
        b.node("Reshape", &["sx", "row"], &["across"], &[]);
        b.node("Reshape", &["sy", "column"], &["down"], &[]);
        for (from, to) in [("across", "xs"), ("down", "ys")] {
            let grid = format!("{to}g");
            let flat = format!("{to}f");
            b.node("Expand", &[from, "image"], &[&grid], &[]);
            b.node("Reshape", &[&grid, "flat"], &[&flat], &[]);
            b.node("Unsqueeze", &[&flat, "second"], &[to], &[]);
        }
        b.node("Concat", &["xs", "ys"], &["pairs"], &axis(1));
        b.node(
            "Transpose",
            &["pairs"],
            &["anchors"],
            &[Attr::Ints("perm", &[1, 0])],
        );
        b.node("Add", &["z", "anchors"], &["y"], &[]);
        let g = graph(&b).unwrap();
        #[rustfmt::skip]
        let expected = vec![
            0.5, 1.5, 2.5, 3.5, 4.5, 0.5, 1.5, 2.5, 3.5, 4.5, 0.5, 1.5, 2.5, 3.5, 4.5,
            0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5, 2.5,
        ];
        assert_eq!(folded(&g, "anchors"), (&[2, 15][..], &Data::F32(expected)));
        assert_eq!(g.nodes.len(), 1);
    }

    /// `a op b` for lists of integers.
    fn integers(op: &str, a: &[i64], b: &[i64]) -> crate::Result<Graph> {
        model(|m| {
            m.ints("a", &[a.len() as i64], a)
                .ints("b", &[b.len() as i64], b);
            m.node(op, &["a", "b"], &["c"], &[]);
        })
    }

    #[test]
    fn integers_divide_towards_zero() {
        let g = integers("Div", &[-7, 7], &[2, -2]).unwrap();
        assert_eq!(folded(&g, "c").1, &Data::I64(vec![-3, -3]));
        value_error(integers("Div", &[1], &[0]), "Div_c");
        value_error(integers("Add", &[i64::MAX], &[1]), "Add_c");
        value_error(integers("Pow", &[2], &[-1]), "Pow_c");
    }

    fn ranged(inputs: &[f32], kind: i64) -> crate::Result<Graph> {
        model(|b| {
            for (name, value) in ["s", "l", "d"].iter().zip(inputs) {
                if kind == i64::from(proto::INT64) {
                    b.ints(name, &[], &[*value as i64]);
                } else {
                    b.floats(name, &[], &[*value]);
                }
            }
            b.node("Range", &["s", "l", "d"], &["r"], &[]);
        })
    }

    #[test]
    fn ranges() {
        let int = i64::from(proto::INT64);
        for (inputs, values) in [
            ([0.0, 5.0, 2.0], &[0, 2, 4][..]),
            ([5.0, 0.0, -2.0], &[5, 3, 1]),
            ([0.0, 5.0, -1.0], &[]),
        ] {
            let g = ranged(&inputs, int).unwrap();
            let shape = [values.len()];
            assert_eq!(
                folded(&g, "r"),
                (&shape[..], &Data::I64(values.to_vec())),
                "{inputs:?}"
            );
        }
        let g = ranged(&[0.0, 1.0, 0.25], i64::from(proto::FLOAT)).unwrap();
        assert_eq!(folded(&g, "r").1, &Data::F32(vec![0.0, 0.25, 0.5, 0.75]));
        value_error(ranged(&[0.0, 5.0, 0.0], int), "Range_r");
        value_error(ranged(&[0.0, 5.0, 0.0], i64::from(proto::FLOAT)), "Range_r");
    }

    /// Cast of the constant `c`, of one value, to this element type.
    fn cast(float: Option<f32>, integer: i64, to: i32) -> crate::Result<Graph> {
        model(|b| {
            match float {
                Some(value) => b.floats("c", &[1], &[value]),
                None => b.ints("c", &[1], &[integer]),
            };
            b.node("Cast", &["c"], &["d"], &[Attr::Int("to", i64::from(to))]);
        })
    }

    #[test]
    fn casts() {
        for (value, integer) in [(1.9, 1), (-1.9, -1)] {
            let g = cast(Some(value), 0, proto::INT64).unwrap();
            assert_eq!(folded(&g, "d").1, &Data::I64(vec![integer]));
        }
        let g = cast(None, 3, proto::FLOAT).unwrap();
        assert_eq!(folded(&g, "d").1, &Data::F32(vec![3.0]));
        // 10 is float16.
        unsupported_error(cast(None, 3, 10), "Cast_d");
        unsupported_error(cast(None, 3, 10), "float16");

        let computed = |to: i32| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4])
                .output_of("y", i64::from(to), Some(&[1, 4]));
            b.node("Cast", &["x"], &["y"], &[Attr::Int("to", i64::from(to))]);
            graph(&b)
        };
        let g = computed(proto::FLOAT).unwrap();
        assert!(matches!(g.nodes[0].op, Op::Identity));
        let g = computed(proto::INT64).unwrap();
        assert!(matches!(g.nodes[0].op, Op::Convert { to: Element::I32 }));
        unsupported_error(computed(proto::BOOL), "output \"y\"");
    }

    #[test]
    fn gather_on_an_inner_axis() {
        let gathered = |dims: &[i64], indices: &[i64]| {
            model(|b| {
                b.ints("d", &[2, 3], &[1, 2, 3, 4, 5, 6])
                    .ints("i", dims, indices);
                b.node("Gather", &["d", "i"], &["g"], &[Attr::Int("axis", 1)]);
            })
        };
        let g = gathered(&[1, 2], &[2, 0]).unwrap();
        assert_eq!(
            folded(&g, "g"),
            (&[2, 1, 2][..], &Data::I64(vec![3, 1, 6, 4]))
        );
        let g = gathered(&[], &[-1]).unwrap();
        assert_eq!(folded(&g, "g"), (&[2][..], &Data::I64(vec![3, 6])));
        value_error(gathered(&[1], &[3]), "Gather_g");
    }

    #[test]
    fn constants_of_each_shape() {
        let of = |dims: &[i64], value: Option<(i64, &[u8])>| {
            model(|b| {
                b.ints("s", &[dims.len() as i64], dims);
                let attrs: Vec<Attr> = value
                    .into_iter()
                    .map(|(kind, raw)| Attr::Tensor("value", &[1], kind, raw))
                    .collect();
                b.node("ConstantOfShape", &["s"], &["c"], &attrs);
            })
        };
        let g = of(&[2, 2], None).unwrap();
        assert_eq!(folded(&g, "c"), (&[2, 2][..], &Data::F32(vec![0.0; 4])));
        let seven = 7i64.to_le_bytes();
        let g = of(&[3], Some((i64::from(proto::INT64), &seven))).unwrap();
        assert_eq!(folded(&g, "c").1, &Data::I64(vec![7; 3]));
        value_error(of(&[-1], None), "ConstantOfShape_c");
        value_error(of(&[1], Some((i64::from(proto::INT64), &[0; 16]))), "value");
    }

    #[test]
    fn a_constant_convolution_is_unsupported() {
        for (op, dims) in [
            ("Conv", &[1i64, 1, 3, 3][..]),
            ("MaxPool", &[1, 1, 3, 3]),
            ("GlobalAveragePool", &[1, 1, 3, 3]),
            ("Softmax", &[1, 9]),
            ("Gemm", &[1, 9]),
        ] {
            let result = model(|b| {
                b.floats("c", dims, &[0.0; 9]);
                match op {
                    "Conv" => {
                        b.floats("w", &[1, 1, 3, 3], &[0.0; 9]);
                        b.node(op, &["c", "w"], &["d"], &[])
                    }
                    "Gemm" => {
                        b.floats("w", &[9, 1], &[0.0; 9]);
                        b.node(op, &["c", "w"], &["d"], &[])
                    }
                    "MaxPool" => b.node(op, &["c"], &["d"], &[Attr::Ints("kernel_shape", &[3, 3])]),
                    _ => b.node(op, &["c"], &["d"], &[]),
                };
            });
            match result {
                Err(Error::Unsupported(message)) => assert!(
                    message.contains(&format!("{op}_d")) && message.contains("constant \"c\""),
                    "{message}"
                ),
                Err(other) => panic!("{op}: {other}"),
                Ok(_) => panic!("{op} of a constant was accepted"),
            }
        }
    }

    #[test]
    fn folded_values_are_bounded() {
        // A list of one value doubled `times`: 2^(times + 1) - 2 values in all.
        let doubled = |times: usize| {
            model(|b| {
                b.ints("l0", &[1], &[1]);
                for i in 0..times {
                    let (from, to) = (format!("l{i}"), format!("l{}", i + 1));
                    b.node("Concat", &[&from, &from], &[&to], &[Attr::Int("axis", 0)]);
                }
            })
        };
        assert!(doubled(21).is_ok());
        unsupported_error(doubled(22), "Concat_l22");
        let huge = model(|b| {
            b.ints("s", &[1], &[1 << 40]);
            b.node("ConstantOfShape", &["s"], &["c"], &[]);
        });
        unsupported_error(huge, "ConstantOfShape_c");
    }

    /// A list of `count` integers in `name`, made without that much in the file.
    fn list_of(b: &mut ModelBuilder, name: &str, count: i64) {
        let shape = format!("{name}_shape");
        b.ints(&shape, &[1], &[count]);
        let two = 2i64.to_le_bytes();
        let value = [Attr::Tensor("value", &[1], i64::from(proto::INT64), &two)];
        b.node("ConstantOfShape", &[&shape], &[name], &value);
    }

    #[test]
    fn a_node_that_copies_a_constant_counts_it() {
        for (op, attrs) in [
            ("Identity", &[][..]),
            ("Squeeze", &[]),
            ("Flatten", &[Attr::Int("axis", 0)]),
        ] {
            let result = model(|b| {
                list_of(b, "a", 1 << 21);
                b.node(op, &["a"], &["b"], attrs);
                b.node(op, &["b"], &["c"], attrs);
            });
            unsupported_error(result, &format!("{op}_c"));
        }
    }

    #[test]
    fn a_converted_exponent_counts() {
        let result = model(|b| {
            list_of(b, "e", 3 << 20);
            b.floats("base", &[1], &[1.0]);
            b.node("Pow", &["base", "e"], &["p"], &[]);
        });
        unsupported_error(result, "Pow_p");
    }

    #[test]
    fn a_clip_of_a_min_above_the_max_gives_the_max() {
        let g = model(|b| {
            b.floats("c", &[2], &[0.0, 5.0]);
            scalar_float(b, "low", 3.0);
            scalar_float(b, "high", 2.0);
            b.node("Clip", &["c", "low", "high"], &["d"], &[]);
        })
        .unwrap();
        assert_eq!(folded(&g, "d").1, &Data::F32(vec![2.0, 2.0]));
    }

    #[test]
    fn constants_that_do_not_fit_are_refused_without_a_panic() {
        let node = |op| Node {
            source: 0,
            kinds: Kinds::Any,
            name: "n".into(),
            op,
            inputs: vec![],
            outputs: vec![],
        };
        let two = Data::F32(vec![1.0, 2.0]);
        let ints = Data::I64(vec![1, 2]);
        let binary = || Op::Binary {
            op: Arithmetic::Add,
            act: vec![],
        };
        let outside = View {
            offset: -1,
            strides: vec![5],
        };
        let shape = &[2usize][..];
        for (op, inputs) in [
            (Op::Identity, &[][..]),
            (Op::Identity, &[(&[3usize][..], &two)]),
            (Op::View(outside), &[(shape, &two)]),
            (Op::View(View::of(&[2, 2])), &[(shape, &two)]),
            (binary(), &[(shape, &two)]),
            (binary(), &[(shape, &two), (shape, &ints)]),
            (binary(), &[(shape, &two), (&[1, 2], &two)]),
            (Op::Concat { axis: 7 }, &[(shape, &two)]),
            (Op::Concat { axis: 0 }, &[(shape, &two)]),
            (Op::Concat { axis: 0 }, &[(&[1], &two), (&[1], &ints)]),
            (Op::Unary(vec![]), &[(shape, &ints)]),
            (Op::Cast { to: 99 }, &[(shape, &ints)]),
        ] {
            // Concat of one part into twice its size is short.
            let out: &[usize] = match op {
                Op::Concat { .. } => &[4],
                _ => &[2],
            };
            assert!(matches!(evaluate(&node(op), out, inputs), Some(Err(_))));
        }
        assert_eq!(gather(&[2], &two, 0, &[2]), None);
        assert_eq!(gather(&[2], &two, 1, &[0]), None);
        assert_eq!(gather(&[4], &two, 0, &[3]), None);
        let empty = Data::I64(vec![]);
        assert_eq!(range_length(&empty, &ints, &ints), None);
        assert_eq!(range_length(&two, &ints, &two), None);
        assert_eq!(range(&two, &ints, 2), None);
        assert_eq!(filled(&empty, 2), None);
    }

    #[test]
    fn a_range_across_all_integers() {
        let [low, high, step] = [i64::MIN, i64::MAX, i64::MAX].map(|v| Data::I64(vec![v]));
        assert_eq!(range_length(&low, &high, &step), Some(3));
        assert_eq!(
            range(&low, &step, 3),
            Some(Data::I64(vec![i64::MIN, -1, i64::MAX - 1]))
        );
    }

    #[test]
    fn each_operator_that_makes_values_is_bounded() {
        let gathered = model(|b| {
            b.ints("d", &[3], &[1, 2, 3]);
            // The indices and what they pick are each half of the budget, and a little more.
            list_of(b, "i", (1 << 21) + 1);
            b.node("Gather", &["d", "i"], &["g"], &[]);
        });
        unsupported_error(gathered, "Gather_g");
        let ranged = model(|b| {
            b.ints("s", &[], &[0])
                .ints("l", &[], &[1 << 40])
                .ints("d", &[], &[1]);
            b.node("Range", &["s", "l", "d"], &["r"], &[]);
        });
        unsupported_error(ranged, "Range_r");
        let expanded = model(|b| {
            b.floats("c", &[1], &[1.0]).ints("t", &[1], &[1 << 40]);
            b.node("Expand", &["c", "t"], &["e"], &[]);
        });
        unsupported_error(expanded, "Expand_e");
        let transposed = model(|b| {
            list_of(b, "a", 3 << 20);
            b.node("Transpose", &["a"], &["t"], &[]);
        });
        unsupported_error(transposed, "Transpose_t");
    }

    #[test]
    fn casts_to_int32_and_bool() {
        for (value, integer, to, expected) in [
            (Some(-1.9), 0, proto::INT32, Data::I64(vec![-1])),
            (None, (1 << 32) + 5, proto::INT32, Data::I64(vec![5])),
            (Some(2.5), 0, proto::BOOL, Data::Bool(vec![true])),
            (Some(0.0), 0, proto::BOOL, Data::Bool(vec![false])),
            (None, -3, proto::BOOL, Data::Bool(vec![true])),
            (None, 0, proto::BOOL, Data::Bool(vec![false])),
        ] {
            let g = cast(value, integer, to).unwrap();
            assert_eq!(folded(&g, "d").1, &expected, "{value:?} {integer} {to}");
        }
    }

    #[test]
    fn a_slice_backwards_of_a_constant() {
        let g = model(|b| {
            b.floats("c", &[5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
            b.ints("s", &[1], &[-1])
                .ints("e", &[1], &[i64::MIN])
                .ints("a", &[1], &[0])
                .ints("p", &[1], &[-2]);
            b.node("Slice", &["c", "s", "e", "a", "p"], &["d"], &[]);
        })
        .unwrap();
        assert_eq!(folded(&g, "d"), (&[3][..], &Data::F32(vec![5.0, 3.0, 1.0])));
    }

    #[test]
    fn a_range_with_an_omitted_input_says_it_is_missing() {
        for omitted in 0..3 {
            let result = model(|b| {
                b.ints("n", &[], &[1]);
                let mut inputs = ["n"; 3];
                inputs[omitted] = "";
                b.node("Range", &inputs, &["r"], &[]);
            });
            match result {
                Err(Error::Value(message)) => assert!(
                    message.contains("Range_r") && message.contains("missing"),
                    "{message}"
                ),
                Err(other) => panic!("{other}"),
                Ok(_) => panic!("accepted"),
            }
        }
    }
}
