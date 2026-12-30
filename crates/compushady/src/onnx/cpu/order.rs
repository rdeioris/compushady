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
    let k = match call.node.opset < 10 {
        true => call
            .attribute("k", AttributeType::Int)?
            .map(|a| vec![a.int]),
        false => call.dimensions(1)?,
    };
    let k = match k.as_deref() {
        Some([k]) => usize::try_from(*k).ok().filter(|k| *k <= shape[axis]),
        _ => None,
    };
    let k = k.ok_or_else(|| call.invalid(format!("k along axis {axis} of {shape:?}")))?;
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
        for (from, to) in lines.firsts.iter().zip(firsts) {
            let at = |i: usize| from + i * lines.step;
            let mut places: Vec<usize> = (0..lines.length).collect();
            // Of equal ones the first comes first: the sort is stable.
            places.sort_by(|i, j| order(at(*i), at(*j)));
            for (i, place) in places.into_iter().take(k).enumerate() {
                picked[to + i * step] = at(place);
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
    let sorted = |order: &dyn Fn(usize, usize) -> Ordering| {
        let compare = |i: &usize, j: &usize| {
            let pairs = others.iter();
            let mut orders = pairs.map(|at| order(at + i * steps[axis], at + j * steps[axis]));
            orders.find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
        };
        let mut places: Vec<usize> = (0..size).collect();
        places.sort_by(compare);
        // The slices that are the same, each group with its first one first.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for place in places {
            match groups.last_mut() {
                Some(group) if compare(&group[0], &place).is_eq() => group.push(place),
                _ => groups.push(vec![place]),
            }
        }
        groups
    };
    let mut groups = match array.strings() {
        Some(v) => sorted(&|i, j| v[i].cmp(&v[j])),
        None => match call.numbers(array)? {
            Numbers::Floats(v) => sorted(&|i, j| compared(v[i], v[j])),
            Numbers::Integers(v) => sorted(&|i, j| v[i].cmp(&v[j])),
        },
    };
    if !sorts {
        groups.sort_by_key(|group| group[0]);
    }
    let mut inverse = vec![0i64; size];
    for (i, group) in groups.iter().enumerate() {
        group.iter().for_each(|place| inverse[*place] = i as i64);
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
            .map(|(at, first)| first + groups[at / along % groups.len()][0] * steps[axis])
            .collect();
    }
    let list = |v: &[i64]| Array::new(&[v.len()], v).map(Value::from);
    let firsts: Vec<i64> = groups.iter().map(|group| group[0] as i64).collect();
    let counts: Vec<i64> = groups.iter().map(|group| group.len() as i64).collect();
    Ok(vec![
        call.take(array, made, &offsets, None)?.into(),
        list(&firsts)?,
        list(&inverse)?,
        list(&counts)?,
    ])
}
