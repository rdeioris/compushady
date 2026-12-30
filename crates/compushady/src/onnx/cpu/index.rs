//! Operators that take elements, or say where they are, by index. All but the indices themselves
//! can be of any type: elements are copied as they are.

use super::{Call, signed, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value};

/// The places that an input of indices names along an axis of `size` elements.
fn places(call: &Call, index: usize, size: usize) -> Result<Vec<usize>> {
    call.array(index)?;
    let given = call.ints(index)?.unwrap_or_default();
    given.into_iter().map(|at| call.place(at, size)).collect()
}

/// The slices of `array` at these places along an axis, which becomes the dimensions of `made`.
fn along(
    call: &Call,
    array: &Array,
    axis: usize,
    made: &[usize],
    places: &[usize],
) -> Result<Vec<Value>> {
    let (before, rest) = array.shape().split_at(axis);
    let (size, after) = (rest[0], &rest[1..]);
    let shape = [before, made, after].concat();
    let total = call.elements(&shape)?;
    let mut offsets = Vec::with_capacity(total);
    // Without elements, the other sizes can be too large to multiply.
    if total > 0 {
        let (before, after): (usize, usize) = (before.iter().product(), after.iter().product());
        for row in 0..before {
            for at in places {
                let start = (row * size + at) * after;
                offsets.extend(start..start + after);
            }
        }
    }
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn gather(call: &Call) -> Result<Vec<Value>> {
    let (array, indices) = (call.array(0)?, call.array(1)?);
    let axis = call.axis(call.int("axis", 0)?, array.shape().len())?;
    let places = places(call, 1, array.shape()[axis])?;
    along(call, array, axis, indices.shape(), &places)
}

pub(super) fn compress(call: &Call) -> Result<Vec<Value>> {
    let (array, condition) = (call.array(0)?, call.array(1)?);
    if condition.element_type() != ElementType::Bool || condition.shape().len() != 1 {
        return Err(call.invalid(format!(
            "a condition of {} {:?}",
            condition.element_type(),
            condition.shape()
        )));
    }
    let flat;
    let (array, axis) = match call.attribute("axis", AttributeType::Int)? {
        Some(a) => (array, call.axis(a.int, array.shape().len())?),
        None => {
            flat = array.reshaped(vec![array.len()]);
            (&flat, 0)
        }
    };
    call.copies_fit(condition, 1 + size_of::<usize>())?;
    let kept = condition.to_vec::<bool>()?.into_iter().enumerate();
    let places: Vec<usize> = kept.filter(|(_, keep)| *keep).map(|(at, _)| at).collect();
    let size = array.shape()[axis];
    // It may be shorter than the axis; one that is longer has nothing to say there.
    if let Some(at) = places.last().filter(|at| **at >= size) {
        return Err(call.invalid(format!("element {at} of an axis of {size}")));
    }
    along(call, array, axis, &[places.len()], &places)
}

/// The dimensions of a tensor of indices next to those of the data: the same but along the axis,
/// where it can have any size, and not larger elsewhere.
fn beside(call: &Call, data: &[usize], indices: &[usize], axis: usize) -> Result<()> {
    let fits =
        data.len() == indices.len() && (0..data.len()).all(|a| a == axis || indices[a] <= data[a]);
    match fits {
        true => Ok(()),
        false => Err(call.invalid(format!(
            "indices of {indices:?} for data of {data:?} along axis {axis}"
        ))),
    }
}

/// Where in the data each element of a GatherElements or ScatterElements is.
pub(super) fn elements_at(call: &Call, data: &Array, axis: usize) -> Result<Vec<usize>> {
    let indices = call.array(1)?;
    beside(call, data.shape(), indices.shape(), axis)?;
    // First: where there is an index and it is of an element, the data has elements, and its
    // strides fit.
    let places = places(call, 1, data.shape()[axis])?;
    call.elements(indices.shape())?;
    let steps = strides(data.shape());
    let mut others = signed(steps.clone());
    others[axis] = 0;
    let mut offsets = walk(indices.shape(), 0, &others);
    for (offset, place) in offsets.iter_mut().zip(places) {
        *offset += place * steps[axis];
    }
    Ok(offsets)
}

pub(super) fn gather_elements(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let axis = call.axis(call.int("axis", 0)?, array.shape().len())?;
    let offsets = elements_at(call, array, axis)?;
    let shape = call.array(1)?.shape().to_vec();
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

/// Where the slices of the data begin that the tuples of an input of indices name, one after the
/// other, each tuple for the dimensions of `data` from `first` on. Nothing is read of data
/// without elements, and the offsets there mean nothing.
pub(super) fn slices_at(call: &Call, data: &[usize], first: usize, k: usize) -> Result<Vec<usize>> {
    call.array(1)?;
    let given = call.ints(1)?.unwrap_or_default();
    let steps = strides(data);
    let mut starts = Vec::new();
    if k > 0 {
        for tuple in given.chunks(k) {
            let mut start = 0usize;
            for (axis, at) in (first..).zip(tuple) {
                let place = call.place(*at, data[axis])?;
                // Saturates only where there are no elements.
                start = start.saturating_add(place.saturating_mul(steps[axis]));
            }
            starts.push(start);
        }
    }
    Ok(starts)
}

pub(super) fn gather_nd(call: &Call) -> Result<Vec<Value>> {
    let (array, indices) = (call.array(0)?, call.array(1)?);
    let (data, at) = (array.shape(), indices.shape());
    let wrong = || call.invalid(format!("indices of {at:?} for data of {data:?}"));
    let batch = usize::try_from(call.int("batch_dims", 0)?).map_err(|_| wrong())?;
    if batch >= data.len().min(at.len()) || data[..batch] != at[..batch] {
        return Err(wrong());
    }
    let k = *at.last().expect("more than the batch");
    if k == 0 || k > data.len() - batch {
        return Err(wrong());
    }
    let starts = slices_at(call, data, batch, k)?;
    let shape = [&at[..at.len() - 1], &data[batch + k..]].concat();
    let total = call.elements(&shape)?;
    let mut offsets = Vec::with_capacity(total);
    if total > 0 {
        let after: usize = data[batch + k..].iter().product();
        let whole: usize = data[batch..].iter().product();
        // The tuples of a batch are next to each other.
        let each: usize = at[batch..at.len() - 1].iter().product();
        for (i, start) in starts.into_iter().enumerate() {
            let start = i / each * whole + start;
            offsets.extend(start..start + after);
        }
    }
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn non_zero(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let found: Vec<bool> = match array.strings() {
        // As numpy has it.
        Some(strings) => {
            call.copies_fit(array, 1)?;
            strings.iter().map(|s| !s.is_empty()).collect()
        }
        None => match call.numbers(array)? {
            Numbers::Floats(v) => v.iter().map(|v| *v != 0.0).collect(),
            Numbers::Integers(v) => v.iter().map(|v| *v != 0).collect(),
        },
    };
    let shape = array.shape();
    let total = found.iter().filter(|found| **found).count();
    let made = [shape.len(), total];
    call.elements(&made)?;
    let steps = strides(shape);
    let mut places = Vec::with_capacity(shape.len() * total);
    for (size, step) in shape.iter().zip(steps) {
        let all = found.iter().enumerate().filter(|(_, found)| **found);
        places.extend(all.map(|(at, _)| (at / step % size) as i64));
    }
    Ok(vec![Array::new(&made, &places)?.into()])
}

pub(super) fn one_hot(call: &Call) -> Result<Vec<Value>> {
    let (indices, values) = (call.array(0)?, call.array(2)?);
    if values.shape() != [2] {
        return Err(call.invalid(format!("values of {:?}", values.shape())));
    }
    let depth = call.array(1)?;
    call.numeric(&[indices, depth])?;
    if depth.len() != 1 {
        return Err(call.invalid(format!("a depth of {:?}", depth.shape())));
    }
    // An integer as it is: an f64 does not have all of them.
    let depth = match call.numbers(depth)? {
        Numbers::Floats(v) if v[0].is_nan() => return Err(call.invalid("a depth of NaN")),
        Numbers::Floats(v) => v[0] as i128,
        Numbers::Integers(v) => v[0],
    };
    if depth < 0 {
        return Err(call.invalid(format!("a depth of {depth}")));
    }
    let depth = usize::try_from(depth).map_err(|_| call.too_large(depth))?;
    let axis = call.axis(call.int("axis", -1)?, indices.shape().len() + 1)?;
    let (before, after) = indices.shape().split_at(axis);
    let shape = [before, &[depth], after].concat();
    let total = call.elements(&shape)?;
    // The value that is off, but where an index points.
    let mut offsets = vec![0; total];
    if total > 0 {
        let after: usize = after.iter().product();
        // Without a fraction, as a cast to int64 has it.
        let given: Vec<i128> = match call.numbers(indices)? {
            Numbers::Floats(v) => v.into_iter().map(|v| (v as i64).into()).collect(),
            Numbers::Integers(v) => v,
        };
        for (i, at) in given.into_iter().enumerate() {
            let at = if at < 0 { at + depth as i128 } else { at };
            if let Some(at) = usize::try_from(at).ok().filter(|at| *at < depth) {
                offsets[(i / after * depth + at) * after + i % after] = 1;
            }
        }
    }
    Ok(vec![call.take(values, shape, &offsets, None)?.into()])
}
