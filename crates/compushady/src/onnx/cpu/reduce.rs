//! Operators along axes: reductions, the places of the largest and the smallest, running totals.

use std::cmp::Ordering;

use super::{Call, ends, signed, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::graph::axes_are_an_input;
use crate::onnx::value::{Array, Numbers, Value, count};

/// What a reduction makes of floats. That of none is what its sum, product, largest or smallest
/// of nothing gives.
fn of_floats(op: &str, v: impl Iterator<Item = f64> + Clone) -> f64 {
    // Not `sum`: that of nothing is -0.
    let sum = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, |a, b| a + b);
    let extreme = |from: f64, pick: fn(f64, f64) -> f64| {
        v.clone().fold(from, |a, b| match a.is_nan() || b.is_nan() {
            true => f64::NAN,
            false => pick(a, b),
        })
    };
    match op {
        "ReduceSum" => sum(&mut v.clone()),
        "ReduceMean" => sum(&mut v.clone()) / v.count() as f64,
        "ReduceProd" => v.clone().product(),
        "ReduceL1" => sum(&mut v.clone().map(f64::abs)),
        "ReduceL2" => sum(&mut v.clone().map(|v| v * v)).sqrt(),
        "ReduceSumSquare" => sum(&mut v.clone().map(|v| v * v)),
        "ReduceLogSum" => sum(&mut v.clone()).ln(),
        "ReduceLogSumExp" => {
            let most = extreme(f64::NEG_INFINITY, f64::max);
            let most = if most.is_finite() { most } else { 0.0 };
            sum(&mut v.clone().map(|v| (v - most).exp())).ln() + most
        }
        "ReduceMin" => extreme(f64::INFINITY, f64::min),
        _ => extreme(f64::NEG_INFINITY, f64::max),
    }
}

/// [`of_floats`] of integers, whose low bits are right where the whole does not fit.
fn of_integers(op: &str, kind: ElementType, v: impl Iterator<Item = i128> + Clone) -> i128 {
    match op {
        "ReduceSum" => v.sum(),
        "ReduceMean" => v.clone().sum::<i128>() / v.count() as i128,
        "ReduceProd" => v.fold(1, i128::wrapping_mul),
        "ReduceL1" => v.map(i128::abs).sum(),
        "ReduceL2" => v
            .map(|v| (v as f64) * (v as f64))
            .fold(0.0, |sum, v| sum + v)
            .sqrt() as i128,
        // Two of uint64 do not fit.
        "ReduceSumSquare" => v.fold(0, |sum, v| sum.wrapping_add(v.wrapping_mul(v))),
        "ReduceMin" => v.min().unwrap_or(ends(kind).1),
        _ => v.max().unwrap_or(ends(kind).0),
    }
}

/// ReduceSum, ReduceMean, ReduceMax and the like.
pub(super) fn reduce(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let op = call.node.op.as_str();
    // Booleans have a largest and a smallest one from operator set 20 on.
    if matches!(op, "ReduceMax" | "ReduceMin") && call.node.opset >= 20 {
        if array.element_type() == ElementType::String {
            return Err(call.invalid("an input of string"));
        }
    } else {
        call.numeric(&[array])?;
    }
    let rank = array.shape().len();
    // The loader refuses the one of the two that this operator set does not have.
    let given = if axes_are_an_input(op, call.node.opset) {
        call.dimensions(1)?
    } else {
        call.list("axes")?.map(<[i64]>::to_vec)
    };
    let noop = call.flag("noop_with_empty_axes", false)?;
    let keeps = call.flag("keepdims", true)?;
    let axes = match given {
        Some(axes) if !axes.is_empty() => call.axes(&axes, rank)?,
        _ if noop => vec![],
        _ => (0..rank).collect(),
    };
    let sizes = |reduced: bool| -> Vec<usize> {
        (0..rank)
            .map(|a| {
                if axes.contains(&a) == reduced {
                    array.shape()[a]
                } else {
                    1
                }
            })
            .collect()
    };
    // Every result walks the elements it is made of, from a first one.
    let steps = signed(strides(array.shape()));
    let (kept, reduced) = (sizes(false), sizes(true));
    let total = call.elements(&kept)?;
    call.elements(array.shape())?;
    // An empty tensor has nothing to walk, and its strides need not fit.
    let (firsts, others) = if array.len() == 0 {
        (vec![0; total], Vec::new())
    } else {
        (walk(&kept, 0, &steps), walk(&reduced, 0, &steps))
    };
    let shape = match keeps {
        false => (0..rank)
            .filter(|a| !axes.contains(a))
            .map(|a| kept[a])
            .collect(),
        true => kept,
    };
    match call.numbers(array)? {
        Numbers::Floats(v) => {
            let made = firsts.iter().map(|first| {
                let elements = others.iter().map(|other| v[first + other]);
                of_floats(op, elements)
            });
            call.result(array, shape, made.collect())
        }
        Numbers::Integers(_) if matches!(op, "ReduceLogSum" | "ReduceLogSumExp") => {
            Err(call.unsupported(format!("the logarithm of {}", array.element_type())))
        }
        Numbers::Integers(v) => {
            if others.is_empty() && total > 0 && op == "ReduceMean" {
                return Err(call.invalid("a mean of no integers"));
            }
            let made = firsts.iter().map(|first| {
                let elements = others.iter().map(|other| v[first + other]);
                of_integers(op, array.element_type(), elements)
            });
            let made = Numbers::Integers(made.collect());
            Ok(vec![
                Array::of_numbers(array.element_type(), shape, &made)?.into(),
            ])
        }
    }
}

/// Where the elements in a line along an axis are: their number, how far apart they are, and the
/// first one of each line, in the order of the tensor without that axis.
pub(super) struct Lines {
    pub(super) length: usize,
    pub(super) step: usize,
    pub(super) firsts: Vec<usize>,
    /// The shape with one element along the axis.
    pub(super) kept: Vec<usize>,
}

/// The lines of a tensor that has elements, or no lines.
pub(super) fn lines(call: &Call, shape: &[usize], axis: usize) -> Result<Lines> {
    let mut kept = shape.to_vec();
    kept[axis] = 1;
    call.elements(shape)?;
    let steps = strides(shape);
    let firsts = match count(shape) {
        Some(0) => Vec::new(),
        _ => walk(&kept, 0, &signed(steps.clone())),
    };
    Ok(Lines {
        length: shape[axis],
        step: steps[axis],
        firsts,
        kept,
    })
}

/// ArgMax and ArgMin.
pub(super) fn arg(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    let shape = array.shape();
    let axis = call.axis(call.int("axis", 0)?, shape.len())?;
    let keeps = call.flag("keepdims", true)?;
    let last = call.flag("select_last_index", false)?;
    let largest = call.node.op == "ArgMax";
    let lines = lines(call, shape, axis)?;
    let total = call.elements(&lines.kept)?;
    if total > 0 && lines.length == 0 {
        return Err(call.invalid(format!("no elements along axis {axis} of {shape:?}")));
    }
    // The first or the last of the largest: `beats` says whether one is taken after another.
    let place = |beats: &dyn Fn(usize, usize) -> Ordering| -> Vec<i64> {
        let best = |first: &usize| {
            let at = |i: usize| first + i * lines.step;
            let best = (1..lines.length).fold(0, |best, i| match beats(at(i), at(best)) {
                Ordering::Greater => i,
                Ordering::Equal if last => i,
                _ => best,
            });
            best as i64
        };
        lines.firsts.iter().map(best).collect()
    };
    let turned = |order: Ordering| if largest { order } else { order.reverse() };
    let made = match call.numbers(array)? {
        // A NaN is beyond every number, as numpy has it.
        Numbers::Floats(v) => place(&|i, j| match (v[i].is_nan(), v[j].is_nan()) {
            (false, false) => turned(v[i].partial_cmp(&v[j]).expect("no NaN")),
            (i, j) => i.cmp(&j),
        }),
        Numbers::Integers(v) => place(&|i, j| turned(v[i].cmp(&v[j]))),
    };
    let mut kept = lines.kept;
    if !keeps {
        kept.remove(axis);
    }
    Ok(vec![Array::new(&kept, &made)?.into()])
}

/// Replaces each element by what `add` makes of those before it and itself; with `exclusive`, of
/// those before it alone, the first of which is `none`.
fn accumulate<T: Copy>(
    v: &mut [T],
    lines: &Lines,
    (exclusive, reverse): (bool, bool),
    none: T,
    add: impl Fn(T, T) -> T,
) {
    for first in &lines.firsts {
        let mut total = none;
        for i in 0..lines.length {
            let i = if reverse { lines.length - 1 - i } else { i };
            let at = first + i * lines.step;
            let before = total;
            total = add(total, v[at]);
            v[at] = if exclusive { before } else { total };
        }
    }
}

/// ln(exp(a) + exp(b)), also where the exponentials do not fit.
fn log_add(a: f64, b: f64) -> f64 {
    if a == b {
        // Two infinities have no difference.
        return a + std::f64::consts::LN_2;
    }
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    a.max(b) + (a.min(b) - a.max(b)).exp().ln_1p()
}

/// CumSum, CumProd and LogCumSumExp.
pub(super) fn cumulate(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    let op = call.node.op.as_str();
    let axis = match op {
        "LogCumSumExp" => call.int("axis", 0)?,
        _ => match call.dimensions(1)?.as_deref() {
            Some([axis]) => *axis,
            _ => return Err(call.invalid("needs one axis")),
        },
    };
    let shape = array.shape();
    let axis = call.axis(axis, shape.len())?;
    let how = (call.flag("exclusive", false)?, call.flag("reverse", false)?);
    let lines = lines(call, shape, axis)?;
    let made = match (call.numbers(array)?, op) {
        (Numbers::Floats(mut v), _) => {
            match op {
                "CumSum" => accumulate(&mut v, &lines, how, 0.0, |a, b| a + b),
                "CumProd" => accumulate(&mut v, &lines, how, 1.0, |a, b| a * b),
                _ => accumulate(&mut v, &lines, how, f64::NEG_INFINITY, log_add),
            }
            Numbers::Floats(v)
        }
        (Numbers::Integers(mut v), "CumSum") => {
            accumulate(&mut v, &lines, how, 0, i128::wrapping_add);
            Numbers::Integers(v)
        }
        (Numbers::Integers(mut v), "CumProd") => {
            accumulate(&mut v, &lines, how, 1, i128::wrapping_mul);
            Numbers::Integers(v)
        }
        _ => {
            return Err(call.invalid(format!("an input of {}", array.element_type())));
        }
    };
    Ok(vec![
        Array::of_numbers(array.element_type(), shape.to_vec(), &made)?.into(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::cpu::tests::{made, refused, run, run_in, texts, wrong};
    use crate::onnx::testing::Attr;
    use crate::onnx::value::Scalar;

    const HUGE: usize = 1 << (usize::BITS - 2);

    const REDUCTIONS: [&str; 10] = [
        "ReduceSum",
        "ReduceMean",
        "ReduceProd",
        "ReduceMax",
        "ReduceMin",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceSumSquare",
    ];

    fn value<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
        Array::new(shape, elements).unwrap().into()
    }

    fn line<T: Scalar>(elements: &[T]) -> Value {
        value(&[elements.len()], elements)
    }

    fn empty(shape: &[usize]) -> Value {
        value::<f32>(shape, &[])
    }

    fn near(found: &[f64], wanted: &[f64]) {
        let close = |(f, w): (&f64, &f64)| f == w || (f - w).abs() <= 1e-14 * w.abs();
        assert!(
            found.len() == wanted.len() && found.iter().zip(wanted).all(close),
            "{found:?}, not {wanted:?}"
        );
    }

    #[test]
    fn reductions_over_no_elements() {
        let none = [empty(&[2, 0])];
        let last = [Attr::Ints("axes", &[1])];
        assert_eq!(
            made::<f32>(13, "ReduceMax", &none, &last).1,
            [f32::NEG_INFINITY; 2]
        );
        let sum = made::<f32>(13, "ReduceL2", &none, &[]).1;
        assert_eq!(sum[0].to_bits(), 0);
        assert!(made::<f32>(13, "ReduceMean", &none, &[]).1[0].is_nan());
        let ints = [value::<i32>(&[0], &[])];
        assert_eq!(made::<i32>(13, "ReduceMax", &ints, &[]).1, [i32::MIN]);
        let unsigned = [value::<u8>(&[0], &[])];
        assert_eq!(made::<u8>(13, "ReduceMax", &unsigned, &[]).1, [0]);
        wrong(13, "ReduceMean", &ints, &[]);
        // No mean is asked for.
        let ints = [value::<i32>(&[0, 0], &[])];
        let first = [Attr::Ints("axes", &[0])];
        assert_eq!(made::<i32>(13, "ReduceMean", &ints, &first).0, [1, 0]);
    }

    #[test]
    fn reductions_of_empty_tensors_of_huge_sizes() {
        for (shape, kept) in [
            (vec![0, HUGE], vec![0, 1]),
            (vec![3, 0, HUGE], vec![3, 1, 1]),
        ] {
            let inputs = [empty(&shape)];
            let axes: Vec<i64> = (1..shape.len() as i64).collect();
            let axes = [Attr::Ints("axes", &axes)];
            assert_eq!(made::<f32>(13, "ReduceMax", &inputs, &axes).0, kept);
        }
        let first = [Attr::Ints("axes", &[0])];
        let inputs = [empty(&[HUGE, 0])];
        let none = made::<f32>(13, "ReduceMax", &inputs, &first).0;
        assert_eq!(none, [1, 0]);
    }

    #[test]
    fn no_axes_can_mean_no_reduction() {
        let x = value(&[2], &[-3.0f32, 4.0]);
        let noop = [Attr::Int("noop_with_empty_axes", 1)];
        let none = value::<i64>(&[0], &[]);
        for inputs in [vec![x.clone()], vec![x.clone(), none.clone()]] {
            assert_eq!(made::<f32>(18, "ReduceMax", &inputs, &noop).1, [-3.0, 4.0]);
            assert_eq!(made::<f32>(18, "ReduceL2", &inputs, &noop).1, [3.0, 4.0]);
            assert_eq!(made::<f32>(18, "ReduceL2", &inputs, &[]).1, [5.0]);
        }
        // Not an attribute of the older ones.
        wrong(13, "ReduceMax", std::slice::from_ref(&x), &noop);
        // Axes where this operator set does not have them.
        wrong(
            18,
            "ReduceMax",
            std::slice::from_ref(&x),
            &[Attr::Ints("axes", &[0])],
        );
        wrong(13, "ReduceMax", &[x, none], &[]);
    }

    #[test]
    fn reductions_and_types() {
        let bools = [value(&[2], &[false, true])];
        assert_eq!(made::<bool>(20, "ReduceMax", &bools, &[]).1, [true]);
        wrong(18, "ReduceMax", &bools, &[]);
        wrong(20, "ReduceMean", &bools, &[]);
        wrong(20, "ReduceL2", &bools, &[]);
        wrong(20, "ReduceMax", &[texts(&[1])], &[]);
        let nan = [value(&[3], &[1.0f32, f32::NAN, 2.0])];
        assert!(made::<f32>(13, "ReduceMax", &nan, &[]).1[0].is_nan());
        // The sum is larger than the type.
        let large = [value(&[2], &[i64::MAX, i64::MAX])];
        assert_eq!(made::<i64>(13, "ReduceMean", &large, &[]).1, [i64::MAX]);
    }

    #[test]
    fn keepdims_0_drops_the_reduced_dimensions() {
        let x = value(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
        let attributes = [Attr::Ints("axes", &[1]), Attr::Int("keepdims", 0)];
        assert_eq!(
            made::<f32>(13, "ReduceMax", std::slice::from_ref(&x), &attributes),
            (vec![2], vec![2.0, 4.0])
        );
        let all = [Attr::Int("keepdims", 0)];
        assert_eq!(
            made::<f32>(13, "ReduceMax", &[x], &all),
            (vec![], vec![4.0])
        );
    }

    #[test]
    fn flags_are_0_or_1() {
        let x = value(&[2], &[1.0f32, 2.0]);
        let axis = value(&[], &[0i64]);
        for flag in [2, -1] {
            let keep = [Attr::Int("keepdims", flag)];
            wrong(13, "ReduceMax", std::slice::from_ref(&x), &keep);
            wrong(13, "ArgMax", std::slice::from_ref(&x), &keep);
            let noop = [Attr::Int("noop_with_empty_axes", flag)];
            wrong(18, "ReduceMax", std::slice::from_ref(&x), &noop);
            let last = [Attr::Int("select_last_index", flag)];
            wrong(13, "ArgMin", std::slice::from_ref(&x), &last);
            for name in ["exclusive", "reverse"] {
                let inputs = [x.clone(), axis.clone()];
                wrong(14, "CumSum", &inputs, &[Attr::Int(name, flag)]);
            }
        }
    }

    #[test]
    fn axes_are_an_input_or_an_attribute() {
        let x = value(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
        let axes = line(&[1i64]);
        let attribute = [Attr::Ints("axes", &[1])];
        for op in REDUCTIONS {
            let since = if op == "ReduceSum" { 13 } else { 18 };
            let inputs = [x.clone(), axes.clone()];
            let alone = std::slice::from_ref(&x);
            assert_eq!(made::<f32>(since, op, &inputs, &[]).0, [2, 1], "{op}");
            assert_eq!(made::<f32>(since - 1, op, alone, &attribute).0, [2, 1]);
            wrong(since, op, alone, &attribute);
            wrong(since - 1, op, &inputs, &[]);
        }
    }

    #[test]
    fn reductions_of_numbers() {
        let of = |op, x: &[f64]| made::<f64>(13, op, &[line(x)], &[]).1;
        near(&of("ReduceSum", &[1.0, 2.0, -4.0]), &[-1.0]);
        near(&of("ReduceProd", &[2.0, -3.0, 4.0]), &[-24.0]);
        near(&of("ReduceMin", &[1.0, -3.0, 2.0]), &[-3.0]);
        near(&of("ReduceL1", &[-1.0, 2.0, -3.0]), &[6.0]);
        near(&of("ReduceSumSquare", &[-1.0, 2.0, -3.0]), &[14.0]);
        // ln 6, and ln (1 + 3).
        near(&of("ReduceLogSum", &[1.0, 2.0, 3.0]), &[1.791759469228055]);
        let logs = [0.0, 3f64.ln()];
        near(&of("ReduceLogSumExp", &logs), &[1.3862943611198906]);
        let ints = [line(&[-3i32, 4])];
        assert_eq!(made::<i32>(13, "ReduceL1", &ints, &[]).1, [7]);
        assert_eq!(made::<i32>(13, "ReduceMin", &ints, &[]).1, [-3]);
    }

    #[test]
    fn new_reductions_over_no_elements() {
        let of = |op| made::<f32>(13, op, &[empty(&[0])], &[]).1[0];
        for op in ["ReduceSum", "ReduceL1", "ReduceSumSquare"] {
            assert_eq!(of(op).to_bits(), 0, "{op}");
        }
        assert_eq!(of("ReduceProd"), 1.0);
        assert_eq!(of("ReduceMin"), f32::INFINITY);
        assert_eq!(of("ReduceLogSum"), f32::NEG_INFINITY);
        assert_eq!(of("ReduceLogSumExp"), f32::NEG_INFINITY);
        let ints = [value::<i32>(&[0], &[])];
        assert_eq!(made::<i32>(13, "ReduceSum", &ints, &[]).1, [0]);
        assert_eq!(made::<i32>(13, "ReduceProd", &ints, &[]).1, [1]);
        assert_eq!(made::<i32>(13, "ReduceMin", &ints, &[]).1, [i32::MAX]);
        let unsigned = [value::<u64>(&[0], &[])];
        assert_eq!(made::<u64>(13, "ReduceMin", &unsigned, &[]).1, [u64::MAX]);
        let bools = [value::<bool>(&[0], &[])];
        assert_eq!(made::<bool>(20, "ReduceMin", &bools, &[]).1, [true]);
        assert_eq!(made::<bool>(20, "ReduceMax", &bools, &[]).1, [false]);
    }

    #[test]
    fn the_smallest_takes_booleans_and_keeps_a_nan() {
        let bools = [line(&[true, false])];
        assert_eq!(made::<bool>(20, "ReduceMin", &bools, &[]).1, [false]);
        wrong(19, "ReduceMin", &bools, &[]);
        wrong(20, "ReduceSum", &bools, &[]);
        wrong(20, "ReduceMin", &[texts(&[1])], &[]);
        for x in [[f32::NAN, 1.0, 2.0], [1.0, 2.0, f32::NAN]] {
            for op in ["ReduceMin", "ReduceMax"] {
                assert!(made::<f32>(13, op, &[line(&x)], &[]).1[0].is_nan(), "{op}");
            }
        }
    }

    #[test]
    fn integers_wrap_at_the_size_of_their_type() {
        let of = |op, x: &[i8]| made::<i8>(13, op, &[line(x)], &[]).1;
        assert_eq!(of("ReduceSum", &[100, 100]), [-56]);
        assert_eq!(of("ReduceProd", &[16, 16]), [0]);
        assert_eq!(of("ReduceSumSquare", &[12]), [-112]);
        // 2^64 - 1 is -1 modulo 2^64.
        let most = [line(&[u64::MAX, u64::MAX])];
        let of = |op| made::<u64>(13, op, &most, &[]).1;
        assert_eq!(of("ReduceSum"), [u64::MAX - 1]);
        assert_eq!(of("ReduceProd"), [1]);
        assert_eq!(of("ReduceSumSquare"), [2]);
        let inputs = [most[0].clone(), value(&[], &[0i64])];
        assert_eq!(
            made::<u64>(14, "CumSum", &inputs, &[]).1,
            [u64::MAX, u64::MAX - 1]
        );
        assert_eq!(made::<u64>(26, "CumProd", &inputs, &[]).1, [u64::MAX, 1]);
        let inputs = [line(&[100i8, 100]), value(&[], &[0i64])];
        assert_eq!(made::<i8>(14, "CumSum", &inputs, &[]).1, [100, -56]);
        let inputs = [line(&[1i32 << 16, 1 << 16, 3]), value(&[], &[0i64])];
        assert_eq!(made::<i32>(26, "CumProd", &inputs, &[]).1, [1 << 16, 0, 0]);
    }

    #[test]
    fn logarithms_of_integers_are_not_done() {
        let ints = [line(&[1i64, 2])];
        for op in ["ReduceLogSum", "ReduceLogSumExp"] {
            for opset in [13, 18, 28] {
                refused(opset, op, &ints, &[]);
            }
            wrong(20, op, &[line(&[true])], &[]);
        }
    }

    #[test]
    fn log_sum_exp_of_large_numbers_and_of_infinities() {
        let of = |x: &[f64]| made::<f64>(13, "ReduceLogSumExp", &[line(x)], &[]).1;
        // 1000 + ln 2.
        near(&of(&[1000.0, 1000.0]), &[1000.6931471805599]);
        near(&of(&[-1000.0, -1000.0]), &[-999.3068528194401]);
        let (more, less) = (f64::INFINITY, f64::NEG_INFINITY);
        near(&of(&[more, 0.0]), &[more]);
        near(&of(&[more, more]), &[more]);
        near(&of(&[more, less]), &[more]);
        near(&of(&[less, less]), &[less]);
        assert!(of(&[1.0, f64::NAN])[0].is_nan());
    }

    #[test]
    fn the_first_or_the_last_of_the_largest() {
        let x = value(&[2, 3], &[3.0f32, 1.0, 3.0, 0.0, 2.0, 2.0]);
        let of =
            |op, attributes: &[Attr]| made::<i64>(13, op, std::slice::from_ref(&x), attributes);
        // Along axis 0 unless one is given.
        assert_eq!(of("ArgMax", &[]), (vec![1, 3], vec![0, 1, 0]));
        assert_eq!(of("ArgMin", &[]), (vec![1, 3], vec![1, 0, 1]));
        for axis in [1, -1] {
            let along = [Attr::Int("axis", axis)];
            assert_eq!(of("ArgMax", &along), (vec![2, 1], vec![0, 1]));
            assert_eq!(of("ArgMin", &along), (vec![2, 1], vec![1, 0]));
            let last = [Attr::Int("axis", axis), Attr::Int("select_last_index", 1)];
            assert_eq!(of("ArgMax", &last), (vec![2, 1], vec![2, 2]));
        }
        let dropped = [Attr::Int("axis", -2), Attr::Int("keepdims", 0)];
        assert_eq!(of("ArgMax", &dropped), (vec![3], vec![0, 1, 0]));
        wrong(
            13,
            "ArgMax",
            std::slice::from_ref(&x),
            &[Attr::Int("axis", 2)],
        );
        let last = [Attr::Int("select_last_index", 1)];
        wrong(11, "ArgMax", std::slice::from_ref(&x), &last);
    }

    #[test]
    fn places_of_nans_and_of_integers() {
        let of = |op, attributes: &[Attr]| {
            let x = [line(&[1.0f32, f32::NAN, f32::NAN])];
            made::<i64>(13, op, &x, attributes).1
        };
        assert_eq!(of("ArgMax", &[]), [1]);
        assert_eq!(of("ArgMin", &[]), [1]);
        assert_eq!(of("ArgMax", &[Attr::Int("select_last_index", 1)]), [2]);
        let x = [line(&[0u64, u64::MAX])];
        assert_eq!(made::<i64>(13, "ArgMax", &x, &[]).1, [1]);
        assert_eq!(made::<i64>(13, "ArgMin", &x, &[]).1, [0]);
        wrong(13, "ArgMax", &[line(&[true])], &[]);
        wrong(13, "ArgMin", &[texts(&[1])], &[]);
    }

    #[test]
    fn places_along_an_axis_of_no_elements() {
        let along = [Attr::Int("axis", 1)];
        for op in ["ArgMax", "ArgMin"] {
            wrong(13, op, &[empty(&[2, 0])], &along);
            let none = made::<i64>(13, op, &[empty(&[0, 0])], &along);
            assert_eq!(none, (vec![0, 1], vec![]));
        }
    }

    #[test]
    fn running_totals() {
        let x = line(&[1.0f32, 2.0, 3.0, 4.0]);
        let inputs = [x, value(&[], &[0i32])];
        let of = |op, exclusive, reverse| {
            let how = [
                Attr::Int("exclusive", exclusive),
                Attr::Int("reverse", reverse),
            ];
            made::<f32>(14, op, &inputs, &how).1
        };
        assert_eq!(of("CumSum", 0, 0), [1.0, 3.0, 6.0, 10.0]);
        assert_eq!(of("CumSum", 1, 0), [0.0, 1.0, 3.0, 6.0]);
        assert_eq!(of("CumSum", 0, 1), [10.0, 9.0, 7.0, 4.0]);
        assert_eq!(of("CumSum", 1, 1), [9.0, 7.0, 4.0, 0.0]);
        assert_eq!(of("CumProd", 0, 0), [1.0, 2.0, 6.0, 24.0]);
        assert_eq!(of("CumProd", 1, 0), [1.0, 1.0, 2.0, 6.0]);
        assert_eq!(of("CumProd", 0, 1), [24.0, 24.0, 12.0, 4.0]);
        assert_eq!(of("CumProd", 1, 1), [24.0, 12.0, 4.0, 1.0]);
    }

    #[test]
    fn running_totals_take_one_axis() {
        let x = value(&[2, 2], &[1i64, 2, 3, 4]);
        for op in ["CumSum", "CumProd"] {
            wrong(26, op, std::slice::from_ref(&x), &[]);
            for axes in [line::<i64>(&[]), line(&[0i64, 1]), value(&[], &[2i64])] {
                wrong(26, op, &[x.clone(), axes], &[]);
            }
            let bools = [line(&[true]), value(&[], &[0i64])];
            wrong(26, op, &bools, &[]);
        }
        let inputs = [x, line(&[-2i64])];
        assert_eq!(made::<i64>(14, "CumSum", &inputs, &[]).1, [1, 2, 4, 6]);
    }

    #[test]
    fn log_cum_sum_exp() {
        let of = |x: &[f64]| made::<f64>(29, "LogCumSumExp", &[line(x)], &[]).1;
        // ln 1, ln 2 and ln 3.
        near(
            &of(&[0.0, 0.0, 0.0]),
            &[0.0, std::f64::consts::LN_2, 1.0986122886681098],
        );
        near(&of(&[1000.0, 1000.0]), &[1000.0, 1000.6931471805599]);
        let (more, less) = (f64::INFINITY, f64::NEG_INFINITY);
        near(&of(&[more, more]), &[more, more]);
        near(&of(&[less, less, 1.0]), &[less, less, 1.0]);
        near(&of(&[less, more, 0.0]), &[less, more, more]);
        let nan = of(&[0.0, f64::NAN, 0.0]);
        assert!(
            nan[0] == 0.0 && nan[1].is_nan() && nan[2].is_nan(),
            "{nan:?}"
        );
        let x = [value(&[2, 2], &[0.0f64; 4])];
        let along = [Attr::Int("axis", -1)];
        near(
            &made::<f64>(29, "LogCumSumExp", &x, &along).1,
            &[0.0, std::f64::consts::LN_2, 0.0, std::f64::consts::LN_2],
        );
    }

    #[test]
    fn log_cum_sum_exp_has_less_than_cum_sum() {
        let x = [line(&[0.0f32])];
        for name in ["exclusive", "reverse"] {
            for flag in [0, 1] {
                wrong(29, "LogCumSumExp", &x, &[Attr::Int(name, flag)]);
            }
        }
        let inputs = [x[0].clone(), value(&[], &[0i64])];
        wrong(29, "LogCumSumExp", &inputs, &[]);
        wrong(29, "LogCumSumExp", &[line(&[1i32])], &[]);
        wrong(29, "LogCumSumExp", &[line(&[true])], &[]);
    }

    #[test]
    fn log_softmax_keeps_what_is_next_to_1() {
        let of = |x: &[f64]| made::<f64>(13, "LogSoftmax", &[line(x)], &[]).1;
        // -ln (1 + e^-40).
        near(&of(&[0.0, -40.0]), &[-4.248354255291589e-18, -40.0]);
        near(&of(&[-40.0, 0.0]), &[-40.0, -4.248354255291589e-18]);
        // ln 1/4 and ln 3/4.
        near(
            &of(&[0.0, 3f64.ln()]),
            &[-1.3862943611198906, -0.2876820724517809],
        );
        let ln_2 = -std::f64::consts::LN_2;
        near(&of(&[1000.0, 1000.0]), &[ln_2, ln_2]);
        let x = [line(&[0.0f32, -40.0])];
        let small = made::<f32>(13, "LogSoftmax", &x, &[]).1;
        assert_eq!(small, [-4.248354e-18, -40.0]);
    }

    #[test]
    fn log_softmax_of_infinities() {
        let of = |x: &[f64]| made::<f64>(13, "LogSoftmax", &[line(x)], &[]).1;
        let (more, less) = (f64::INFINITY, f64::NEG_INFINITY);
        for x in [[more, 0.0], [0.0, more], [more, more], [less, less]] {
            // As the logarithm of Softmax is.
            assert!(made::<f64>(13, "Softmax", &[line(&x)], &[]).1[0].is_nan());
            assert!(of(&x).iter().all(|v| v.is_nan()), "{x:?}: {:?}", of(&x));
        }
        assert_eq!(of(&[0.0, less]), [0.0, less]);
    }

    #[test]
    fn every_type_is_reduced_and_accumulated() {
        use ElementType::*;
        let types = [
            Float16, BFloat16, Float32, Float64, Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32,
            Uint64,
        ];
        for element_type in types {
            let numbers = |v: &[i32]| match element_type.is_float() {
                true => Numbers::Floats(v.iter().map(|v| f64::from(*v)).collect()),
                false => Numbers::Integers(v.iter().map(|v| i128::from(*v)).collect()),
            };
            let x: Value = Array::of_numbers(element_type, vec![3], &numbers(&[2, 7, 3]))
                .unwrap()
                .into();
            let found = |opset, op, inputs: &[Value]| {
                let made = run(opset, op, inputs, &[]).unwrap();
                assert_eq!(made.element_type(), element_type, "{op} of {element_type}");
                made.numbers().unwrap()
            };
            let sum = found(13, "ReduceSum", std::slice::from_ref(&x));
            assert_eq!(sum, numbers(&[12]), "{element_type}");
            let inputs = [x.clone(), value(&[], &[0i64])];
            let totals = found(14, "CumSum", &inputs);
            assert_eq!(totals, numbers(&[2, 9, 12]), "{element_type}");
            let most = made::<i64>(13, "ArgMax", std::slice::from_ref(&x), &[]);
            assert_eq!(most, (vec![1], vec![1]), "{element_type}");
        }
    }

    #[test]
    fn hardmax_marks_the_first_of_the_largest() {
        let of = |x: &[f32]| made::<f32>(13, "Hardmax", &[line(x)], &[]).1;
        assert_eq!(of(&[3.0, 1.0, 3.0]), [1.0, 0.0, 0.0]);
        assert_eq!(of(&[1.0, f32::NAN, f32::NAN]), [0.0, 1.0, 0.0]);
        assert_eq!(of(&[f32::NEG_INFINITY; 2]), [1.0, 0.0]);
        wrong(13, "Hardmax", &[line(&[1i32])], &[]);
    }

    #[test]
    fn hardmax_joins_the_dimensions_before_operator_set_13() {
        let x = [value(&[1, 2, 2], &[1.0f32, 2.0, 3.0, 4.0])];
        let of = |opset| made::<f32>(opset, "Hardmax", &x, &[]).1;
        assert_eq!(of(11), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(of(13), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn the_new_paths_need_room() {
        let x = value(&[100], &[1.0f32; 100]);
        let axis = value(&[], &[0i64]);
        let alone = std::slice::from_ref(&x);
        let both = [x.clone(), axis];
        for (opset, op, inputs) in [
            (13, "ReduceSum", alone),
            (13, "ArgMax", alone),
            (14, "CumSum", &both[..]),
            (29, "LogCumSumExp", alone),
            (13, "LogSoftmax", alone),
            (13, "Hardmax", alone),
        ] {
            run_in(1 << 20, opset, op, inputs, &[], 1).unwrap();
            match run_in(1000, opset, op, inputs, &[], 1) {
                Err(Error::Unsupported(what)) => assert!(what.contains("memory"), "{what}"),
                other => panic!("{op}: {other:?}"),
            }
        }
        // Huge outputs of nothing.
        let none = [empty(&[HUGE, 0])];
        let last = [Attr::Ints("axes", &[1])];
        assert!(refused(13, "ReduceMin", &none, &last).contains("memory"));
        let last = [Attr::Int("axis", 1)];
        assert!(refused(13, "ArgMax", &none, &last).contains("memory"));
    }

    #[test]
    fn new_operators_of_empty_tensors_of_huge_sizes() {
        let shape = [0, HUGE, HUGE];
        let x = empty(&shape);
        let alone = std::slice::from_ref(&x);
        for axis in 0..3i64 {
            let inputs = [x.clone(), value(&[], &[axis])];
            assert_eq!(made::<f32>(14, "CumSum", &inputs, &[]).0, shape);
            assert_eq!(made::<f32>(26, "CumProd", &inputs, &[]).0, shape);
            let along = [Attr::Int("axis", axis)];
            assert_eq!(made::<f32>(29, "LogCumSumExp", alone, &along).0, shape);
            assert_eq!(made::<f32>(13, "LogSoftmax", alone, &along).0, shape);
            assert_eq!(made::<f32>(13, "Hardmax", alone, &along).0, shape);
        }
        let along = [Attr::Int("axis", 1)];
        assert_eq!(made::<i64>(13, "ArgMax", alone, &along).0, [0, 1, HUGE]);
        let first = [Attr::Int("axis", 0)];
        let none = made::<i64>(13, "ArgMin", &[empty(&[HUGE, 0])], &first);
        assert_eq!(none.0, [1, 0]);
        let first = [Attr::Ints("axes", &[0])];
        for op in REDUCTIONS {
            let none = made::<f32>(13, op, &[empty(&[HUGE, 0])], &[]);
            let some = if op == "ReduceSum" {
                // Its axes are an input from operator set 13 on.
                made::<f32>(12, op, &[empty(&[HUGE, 0])], &first)
            } else {
                made::<f32>(13, op, &[empty(&[HUGE, 0])], &first)
            };
            assert_eq!((none.0, some.0), (vec![1, 1], vec![1, 0]), "{op}");
        }
    }
}
