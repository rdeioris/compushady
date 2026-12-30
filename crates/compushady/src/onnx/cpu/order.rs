//! Operators that sort: TopK and Unique.

use std::cmp::Ordering;

use super::reduce::lines;
use super::{Call, signed, strides, walk};
use crate::Result;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// The order of floats: a NaN is beyond every number and equal to another, as numpy sorts them.
fn compared(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

pub(super) fn top_k(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    let shape = array.shape();
    let axis = call.axis(call.int("axis", -1)?, shape.len())?;
    let largest = call.flag("largest", true)?;
    // Without it any order is right, this one too.
    call.flag("sorted", true)?;
    // An attribute until operator set 10.
    let given = if call.node.opset < 10 {
        let k = call.attribute("k", AttributeType::Int)?;
        k.ok_or_else(|| call.invalid("no k"))?.int
    } else {
        let k = call.array(1)?;
        // Before the elements are copied.
        if k.len() != 1 {
            return Err(call.invalid(format!("k of {:?}, needs one value", k.shape())));
        }
        call.ints(1)?.expect("it is there")[0]
    };
    let k = usize::try_from(given).ok().filter(|k| *k <= shape[axis]);
    let k =
        k.ok_or_else(|| call.invalid(format!("a k of {given} along axis {axis} of {shape:?}")))?;
    let mut made = shape.to_vec();
    made[axis] = k;
    let total = call.elements(&made)?;
    let lines = lines(call, shape, axis)?;
    // For each line the offsets of its elements, the first ones first.
    let sorted = |order: &dyn Fn(usize, usize) -> Ordering| {
        let mut picked = vec![0; total];
        let step = strides(&made)[axis];
        let firsts = match total {
            0 => Vec::new(),
            _ => walk(&lines.kept, 0, &signed(strides(&made))),
        };
        let mut places = Vec::new();
        for (from, to) in lines.firsts.iter().zip(firsts) {
            let at = |i: usize| from + i * lines.step;
            places.clear();
            places.extend(0..lines.length);
            // Of equal ones the first comes first: the sort is stable.
            places.sort_by(|i, j| order(at(*i), at(*j)));
            for (i, place) in places.iter().take(k).enumerate() {
                picked[to + i * step] = at(*place);
            }
        }
        picked
    };
    let turned = |order: Ordering| if largest { order.reverse() } else { order };
    let picked = match call.numbers(array)? {
        Numbers::Floats(v) => sorted(&|i, j| turned(compared(v[i], v[j]))),
        Numbers::Integers(v) => sorted(&|i, j| turned(v[i].cmp(&v[j]))),
    };
    let places: Vec<i64> = picked
        .iter()
        .map(|at| (at / lines.step % shape[axis]) as i64)
        .collect();
    let places = Array::new(&made, &places)?;
    Ok(vec![
        call.take(array, made, &picked, None)?.into(),
        places.into(),
    ])
}

/// The unique elements, or the unique slices along an axis; then the first place of each, for each
/// place of the input which one it has, and how many times each is there.
pub(super) fn unique(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let sorts = call.flag("sorted", true)?;
    let flat;
    let (array, axis) = match call.attribute("axis", AttributeType::Int)? {
        Some(a) => (array, call.axis(a.int, array.shape().len())?),
        None => {
            flat = array.reshaped(vec![array.len()]);
            (&flat, 0)
        }
    };
    let shape = array.shape();
    call.elements(shape)?;
    let size = shape[axis];
    call.elements(&[size])?;
    // The elements of the first slice, and how far apart the slices are.
    let steps = strides(shape);
    let mut slice = shape.to_vec();
    slice[axis] = 1;
    let others = match count(shape) {
        // Slices of no elements are all the same.
        Some(0) => Vec::new(),
        _ => walk(&slice, 0, &signed(steps.clone())),
    };
    // The places of the slices, sorted, and where in that list each group of the same ones starts.
    // The first place of a group comes first: the sort is stable.
    let sorted = |order: &dyn Fn(usize, usize) -> Ordering| {
        let compare = |i: &usize, j: &usize| {
            let pairs = others.iter();
            let mut orders = pairs.map(|at| order(at + i * steps[axis], at + j * steps[axis]));
            orders.find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
        };
        let mut places: Vec<usize> = (0..size).collect();
        places.sort_by(compare);
        let starts = |i: &usize| *i == 0 || compare(&places[i - 1], &places[*i]).is_ne();
        let starts: Vec<usize> = (0..size).filter(starts).collect();
        (places, starts)
    };
    let (places, starts) = match array.strings() {
        Some(v) => sorted(&|i, j| v[i].cmp(&v[j])),
        None => match call.numbers(array)? {
            Numbers::Floats(v) => sorted(&|i, j| compared(v[i], v[j])),
            Numbers::Integers(v) => sorted(&|i, j| v[i].cmp(&v[j])),
        },
    };
    let group = |i: usize| &places[starts[i]..starts.get(i + 1).copied().unwrap_or(size)];
    // The groups as they come out.
    let mut groups: Vec<usize> = (0..starts.len()).collect();
    if !sorts {
        groups.sort_by_key(|i| group(*i)[0]);
    }
    let mut inverse = vec![0i64; size];
    for (at, i) in groups.iter().enumerate() {
        group(*i)
            .iter()
            .for_each(|place| inverse[*place] = at as i64);
    }
    let mut made = shape.to_vec();
    made[axis] = groups.len();
    let total = call.elements(&made)?;
    let mut offsets = Vec::new();
    if total > 0 {
        let firsts = walk(&made, 0, &{
            let mut steps = signed(steps.clone());
            steps[axis] = 0;
            steps
        });
        let along = strides(&made)[axis];
        let firsts = firsts.into_iter().enumerate();
        offsets = firsts
            .map(|(at, first)| first + group(groups[at / along % groups.len()])[0] * steps[axis])
            .collect();
    }
    let list = |v: &[i64]| Array::new(&[v.len()], v).map(Value::from);
    let firsts: Vec<i64> = groups.iter().map(|i| group(*i)[0] as i64).collect();
    let counts: Vec<i64> = groups.iter().map(|i| group(*i).len() as i64).collect();
    Ok(vec![
        call.take(array, made, &offsets, None)?.into(),
        list(&firsts)?,
        list(&inverse)?,
        list(&counts)?,
    ])
}
