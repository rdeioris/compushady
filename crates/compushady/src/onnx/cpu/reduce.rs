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
struct Lines {
    length: usize,
    step: usize,
    firsts: Vec<usize>,
    /// The shape with one element along the axis.
    kept: Vec<usize>,
}

/// The lines of a tensor that has elements, or no lines.
fn lines(call: &Call, shape: &[usize], axis: usize) -> Result<Lines> {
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
