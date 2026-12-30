//! Operators that move data, and those that make it out of nothing. All but Range take elements of
//! any type, which they copy as they are.

use super::{Call, signed, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::graph::few_dimensions;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value, count};

pub(super) fn identity(call: &Call) -> Result<Vec<Value>> {
    let value = call.inputs.first().copied().flatten();
    Ok(vec![value.ok_or_else(|| call.invalid("no input"))?.clone()])
}

pub(super) fn dropout(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let training = match call.optional(2)? {
        Some(mode) => {
            call.copies_fit(mode, 1)?;
            mode.to_vec::<bool>()? == [true]
        }
        None => false,
    };
    if training && call.single(1)?.unwrap_or(0.5) != 0.0 {
        return Err(call.unsupported("random numbers of a Dropout in training mode"));
    }
    call.elements(array.shape())?;
    let kept = Array::new(array.shape(), &vec![true; array.len()])?;
    // The mask was of the type of the input before operator set 10.
    let kept = if call.node.opset < 10 {
        Array::of_numbers(
            array.element_type(),
            array.shape().to_vec(),
            &kept.numbers()?,
        )?
    } else {
        kept
    };
    Ok(vec![array.clone().into(), kept.into()])
}

pub(super) fn constant(call: &Call) -> Result<Vec<Value>> {
    let [attribute] = call.node.attributes.as_slice() else {
        return Err(call.invalid(format!(
            "{} attributes, needs one",
            call.node.attributes.len()
        )));
    };
    let name = attribute.name.as_str();
    let array = match name {
        "value" => match &call
            .attribute(name, AttributeType::Tensor)?
            .expect("found")
            .tensor
        {
            Some(tensor) => tensor.clone(),
            None => return Err(call.invalid("attribute value has no tensor")),
        },
        "value_float" => {
            call.attribute(name, AttributeType::Float)?;
            Array::new(&[], &[attribute.float])?
        }
        "value_floats" => {
            call.attribute(name, AttributeType::Floats)?;
            Array::new(&[attribute.floats.len()], &attribute.floats)?
        }
        "value_int" => Array::new(&[], &[call.int(name, 0)?])?,
        "value_ints" => {
            let ints = call.list(name)?.unwrap_or_default();
            Array::new(&[ints.len()], ints)?
        }
        "value_string" => Array::from_strings(&[], vec![call.text(name, "")?.to_string()])?,
        other => return Err(call.unsupported(format!("attribute {other}"))),
    };
    Ok(vec![array.into()])
}

/// A list of sizes, none negative.
fn sizes(call: &Call, given: &[i64]) -> Result<Vec<usize>> {
    let sizes = given.iter().map(|d| usize::try_from(*d));
    sizes
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| call.invalid(format!("a shape of {given:?}")))
}

/// A tensor of one element, `total` times.
fn filled(call: &Call, element: &Array, shape: Vec<usize>, total: usize) -> Result<Array> {
    call.take(element, shape, &vec![0; total], None)
}

pub(super) fn constant_of_shape(call: &Call) -> Result<Vec<Value>> {
    let given = call
        .dimensions(0)?
        .ok_or_else(|| call.invalid("no shape"))?;
    let shape = sizes(call, &given)?;
    let total = call.elements(&shape)?;
    let zero = Array::new(&[1], &[0f32])?;
    let attribute = call.attribute("value", AttributeType::Tensor)?;
    let element = attribute.and_then(|a| a.tensor.as_ref()).unwrap_or(&zero);
    if element.len() != 1 {
        return Err(call.invalid(format!("a value of {:?}", element.shape())));
    }
    Ok(vec![filled(call, element, shape, total)?.into()])
}

pub(super) fn shape(call: &Call) -> Result<Vec<Value>> {
    let shape = call.array(0)?.shape();
    let rank = shape.len() as i64;
    let at = |given: i64| {
        (if given < 0 {
            given.saturating_add(rank)
        } else {
            given
        })
        .clamp(0, rank)
    };
    let (start, end) = (at(call.int("start", 0)?), at(call.int("end", rank)?));
    let part = &shape[start as usize..end.max(start) as usize];
    let part: Vec<i64> = part.iter().map(|d| *d as i64).collect();
    Ok(vec![Array::new(&[part.len()], &part)?.into()])
}

pub(super) fn size(call: &Call) -> Result<Vec<Value>> {
    let size = call.array(0)?.len() as i64;
    Ok(vec![Array::new(&[], &[size])?.into()])
}

pub(super) fn range(call: &Call) -> Result<Vec<Value>> {
    let element_type = call.array(0)?.element_type();
    // The type that floats of 16 bits are computed in, since operator set 27.
    let stash = call.attribute("stash_type", AttributeType::Int)?;
    if stash.is_some() && call.node.opset < 27 {
        return Err(call.invalid(format!(
            "operator set {} has no attribute stash_type",
            call.node.opset
        )));
    }
    let stash = stash.map_or(1, |a| a.int);
    // TensorProto's FLOAT and DOUBLE.
    if !matches!(stash, 1 | 11) {
        return Err(call.invalid(format!("stash_type {stash}")));
    }
    let single = stash == 1 && matches!(element_type, ElementType::Float16 | ElementType::BFloat16);
    let mut numbers = Vec::new();
    for index in 0..3 {
        let array = call.array(index)?;
        if array.element_type() != element_type || array.len() != 1 {
            return Err(call.invalid("needs three single values of one type"));
        }
        numbers.push(call.numbers(array)?);
    }
    let made = match numbers.as_slice() {
        [
            Numbers::Floats(first),
            Numbers::Floats(limit),
            Numbers::Floats(step),
        ] => {
            let (first, step) = (first[0], step[0]);
            let total = match single {
                true => f64::from(((limit[0] as f32 - first as f32) / step as f32).ceil()),
                false => ((limit[0] - first) / step).ceil(),
            };
            // A NaN is that of a step of 0 from the limit.
            if total.is_nan() || total >= 1e18 || step == 0.0 {
                return Err(call.invalid(format!("from {first} to {} by {step}", limit[0])));
            }
            let total = call.elements(&[total.max(0.0) as usize])?;
            let at = |i: usize| match single {
                true => f64::from(first as f32 + i as f32 * step as f32),
                false => first + i as f64 * step,
            };
            Numbers::Floats((0..total).map(at).collect())
        }
        [
            Numbers::Integers(first),
            Numbers::Integers(limit),
            Numbers::Integers(step),
        ] => {
            let (first, limit, step) = (first[0], limit[0], step[0]);
            if step == 0 {
                return Err(call.invalid("a step of 0"));
            }
            // Rounded up; all three are of at most 64 bits.
            let total = (limit - first + step - step.signum()) / step;
            let total = usize::try_from(total.max(0)).unwrap_or(usize::MAX);
            let total = call.elements(&[total])?;
            Numbers::Integers((0..total).map(|i| first + i as i128 * step).collect())
        }
        _ => unreachable!("they are of one type"),
    };
    let total = match &made {
        Numbers::Floats(v) => v.len(),
        Numbers::Integers(v) => v.len(),
    };
    Ok(vec![
        Array::of_numbers(element_type, vec![total], &made)?.into(),
    ])
}

pub(super) fn eye_like(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let [rows, columns] = *array.shape() else {
        return Err(call.invalid(format!("an input of {:?}", array.shape())));
    };
    call.elements(array.shape())?;
    let to = match call.attribute("dtype", AttributeType::Int)? {
        Some(a) => ElementType::from_onnx(
            i32::try_from(a.int).map_err(|_| call.invalid(format!("dtype {}", a.int)))?,
        ),
        None => array.element_type(),
    };
    let k = i128::from(call.int("k", 0)?);
    let ones = (0..rows * columns)
        .map(|i| i128::from((i % columns) as i128 - (i / columns) as i128 == k))
        .collect();
    let shape = array.shape().to_vec();
    Ok(vec![
        Array::of_numbers(to, shape, &Numbers::Integers(ones))?.into(),
    ])
}

pub(super) fn reshape(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let given = call
        .dimensions(1)?
        .ok_or_else(|| call.invalid("no shape"))?;
    let wrong = || call.invalid(format!("{:?} to {given:?}", array.shape()));
    let keeps_zeros = call.flag("allowzero", false)?;
    let mut shape = Vec::new();
    let mut open = None;
    for (axis, size) in given.iter().enumerate() {
        shape.push(match *size {
            -1 if open.is_none() => {
                open = Some(axis);
                1
            }
            0 if !keeps_zeros => *array.shape().get(axis).ok_or_else(wrong)?,
            size => usize::try_from(size).map_err(|_| wrong())?,
        });
    }
    if let Some(axis) = open {
        let others = count(&shape).ok_or_else(wrong)?;
        if others == 0 || array.len() % others != 0 {
            return Err(wrong());
        }
        shape[axis] = array.len() / others;
    }
    if count(&shape) != Some(array.len()) {
        return Err(wrong());
    }
    Ok(vec![array.reshaped(shape).into()])
}

pub(super) fn flatten(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let axis = call.int("axis", 1)?;
    // One past the last is an axis too.
    let axis = if axis == rank as i64 {
        rank
    } else {
        call.axis(axis, rank)?
    };
    let (before, after) = array.shape().split_at(axis);
    // The rest of a shape with a 0 can be too large to multiply.
    let size = |part| count(part).filter(|n| *n as u64 <= i64::MAX as u64);
    let sizes = size(before).zip(size(after));
    let (before, after) = sizes.ok_or_else(|| call.invalid("the shape is too large"))?;
    Ok(vec![array.reshaped(vec![before, after]).into()])
}

/// The axes of a Squeeze or Unsqueeze: an attribute until operator set 13.
fn given_axes(call: &Call) -> Result<Option<Vec<i64>>> {
    if call.node.opset < 13 {
        return Ok(call.list("axes")?.map(<[i64]>::to_vec));
    }
    call.dimensions(1)
}

pub(super) fn squeeze(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    let axes = match given_axes(call)? {
        Some(axes) => call.axes(&axes, shape.len())?,
        None => (0..shape.len()).filter(|a| shape[*a] == 1).collect(),
    };
    if axes.iter().any(|a| shape[*a] != 1) {
        return Err(call.invalid(format!("axes {axes:?} of {shape:?}")));
    }
    let left = (0..shape.len())
        .filter(|a| !axes.contains(a))
        .map(|a| shape[a]);
    Ok(vec![array.reshaped(left.collect()).into()])
}

pub(super) fn unsqueeze(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let axes = given_axes(call)?.ok_or_else(|| call.invalid("no axes"))?;
    let rank = array.shape().len() + axes.len();
    few_dimensions(rank, || "the output".into())?;
    let axes = call.axes(&axes, rank)?;
    let mut sizes = array.shape().iter();
    let shape = (0..rank).map(|axis| match axes.contains(&axis) {
        true => 1,
        false => *sizes.next().expect("one for each other axis"),
    });
    Ok(vec![array.reshaped(shape.collect()).into()])
}

pub(super) fn transpose(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let order = match call.list("perm")? {
        Some(order) => call.axes(order, rank)?,
        None => (0..rank).rev().collect(),
    };
    if order.len() != rank {
        return Err(call.invalid(format!("perm {order:?} of {:?}", array.shape())));
    }
    call.elements(array.shape())?;
    let from = signed(strides(array.shape()));
    let shape: Vec<usize> = order.iter().map(|a| array.shape()[*a]).collect();
    let steps: Vec<isize> = order.iter().map(|a| from[*a]).collect();
    let offsets = walk(&shape, 0, &steps);
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn expand(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let given = call
        .dimensions(1)?
        .ok_or_else(|| call.invalid("no shape"))?;
    let shape = call.broadcast(&[array.shape(), &sizes(call, &given)?])?;
    call.elements(&shape)?;
    let offsets = super::spread(array.shape(), &shape);
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

/// The elements of tensors of one type, one tensor after the other, in one dimension.
pub(super) fn joined(arrays: &[&Array]) -> Array {
    let total = arrays.iter().map(|a| a.len()).sum();
    if let Some(strings) = arrays
        .iter()
        .map(|a| a.strings())
        .collect::<Option<Vec<_>>>()
    {
        return Array::from_strings(&[total], strings.concat()).expect("the sizes add up");
    }
    let bytes: Vec<&[u8]> = arrays.iter().filter_map(|a| a.bytes()).collect();
    Array::from_bytes(arrays[0].element_type(), &[total], bytes.concat()).expect("the sizes add up")
}

pub(super) fn concat(call: &Call) -> Result<Vec<Value>> {
    let arrays = call.arrays()?;
    let first = arrays[0];
    let axis = call
        .attribute("axis", AttributeType::Int)?
        .ok_or_else(|| call.invalid("no axis"))?;
    let axis = call.axis(axis.int, first.shape().len())?;
    let mut shape = first.shape().to_vec();
    shape[axis] = 0;
    for array in &arrays {
        let same = array.shape().len() == shape.len()
            && (0..shape.len()).all(|a| a == axis || array.shape()[a] == shape[a]);
        if !same || array.element_type() != first.element_type() {
            let shapes: Vec<_> = arrays.iter().map(|a| a.shape()).collect();
            return Err(call.invalid(format!("inputs of {shapes:?} along axis {axis}")));
        }
        shape[axis] = shape[axis]
            .checked_add(array.shape()[axis])
            .ok_or_else(|| call.invalid("the shape is too large"))?;
    }
    let total = call.elements(&shape)?;
    let mut offsets = Vec::with_capacity(total);
    // Without elements, the other sizes can be too large to multiply.
    if total > 0 {
        let after: usize = shape[axis + 1..].iter().product();
        let before: usize = shape[..axis].iter().product();
        for row in 0..before {
            let mut start = 0;
            for array in &arrays {
                let block = array.shape()[axis] * after;
                offsets.extend(start + row * block..start + (row + 1) * block);
                start += array.len();
            }
        }
    }
    // Joining copies the strings once before they are taken.
    let text = arrays.iter().filter_map(|a| a.strings()).flatten();
    call.strings_fit(text)?;
    Ok(vec![
        call.take(&joined(&arrays), shape, &offsets, None)?.into(),
    ])
}

pub(super) fn split(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let axis = call.axis(call.int("axis", 0)?, array.shape().len())?;
    let size = array.shape()[axis];
    let outputs = call.node.outputs.len();
    let given = match call.node.opset {
        ..13 => call.list("split")?.map(<[i64]>::to_vec),
        _ => call.ints(1)?,
    };
    let num_outputs = call.attribute("num_outputs", AttributeType::Int)?;
    // Since operator set 18 it is one or the other.
    if call.node.opset >= 18 && given.is_some() == num_outputs.is_some() {
        return Err(call.invalid("needs split or num_outputs, not both"));
    }
    let parts = match given {
        Some(given) => sizes(call, &given)?,
        None => {
            // The last part is the smaller one, since operator set 18.
            let parts = num_outputs.map_or(outputs as i64, |a| a.int);
            let parts = usize::try_from(parts).unwrap_or(0);
            if parts != outputs || parts == 0 || (call.node.opset < 18 && size % parts != 0) {
                return Err(call.invalid(format!("{size} into {parts} parts, {outputs} outputs")));
            }
            let part = size.div_ceil(parts);
            (0..parts)
                .map(|i| part.min(size.saturating_sub(i.saturating_mul(part))))
                .collect()
        }
    };
    if parts.len() != outputs
        || parts.iter().try_fold(0usize, |a, b| a.checked_add(*b)) != Some(size)
    {
        return Err(call.invalid(format!("{size} into {parts:?}, {outputs} outputs")));
    }
    call.elements(array.shape())?;
    let steps = strides(array.shape());
    let mut start: usize = 0;
    let made = parts.into_iter().map(|part| {
        let mut shape = array.shape().to_vec();
        shape[axis] = part;
        // Of an empty tensor the product can be anything: nothing is read there.
        let first = start.saturating_mul(steps[axis]) as isize;
        let offsets = walk(&shape, first, &signed(steps.clone()));
        start += part;
        Ok(call.take(array, shape, &offsets, None)?.into())
    });
    made.collect()
}

pub(super) fn slice(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let old = call.node.opset < 10;
    let list = |name, index| match old {
        true => Ok(call.list(name)?.map(<[i64]>::to_vec)),
        false => call.dimensions(index),
    };
    let missing = || call.invalid("no starts or ends");
    let starts = list("starts", 1)?.ok_or_else(missing)?;
    let ends = list("ends", 2)?.ok_or_else(missing)?;
    let axes = match list("axes", 3)? {
        Some(axes) => call.axes(&axes, rank)?,
        None => (0..starts.len()).collect(),
    };
    let steps = if old { None } else { call.dimensions(4)? };
    let steps = steps.unwrap_or_else(|| vec![1; starts.len()]);
    let same = [ends.len(), axes.len(), steps.len()]
        .iter()
        .all(|n| *n == starts.len());
    if !same || starts.len() > rank || steps.contains(&0) {
        return Err(call.invalid(format!(
            "{starts:?} to {ends:?} by {steps:?} on axes {axes:?}"
        )));
    }
    let mut shape = array.shape().to_vec();
    let mut moves = signed(strides(array.shape()));
    let mut first = 0isize;
    for (i, axis) in axes.into_iter().enumerate() {
        let size = shape[axis] as i64;
        let from_end = |v: i64| if v < 0 { v.saturating_add(size) } else { v };
        let (low, high) = if steps[i] > 0 {
            (0, size)
        } else {
            (-1, size - 1)
        };
        // Not a clamp: on an empty axis a negative step has its high below 0.
        let start = from_end(starts[i]).max(0).min(high);
        let end = from_end(ends[i]).clamp(low, high);
        let span = i128::from(end - start) * i128::from(steps[i].signum());
        let step = i128::from(steps[i]).abs();
        let taken = (span.max(0) + step - 1) / step;
        shape[axis] = taken as usize;
        // These saturate only in an empty tensor, where nothing is read.
        if taken > 0 {
            first = first.saturating_add((start as isize).saturating_mul(moves[axis]));
        }
        // A step over the whole axis takes one element: it is never made.
        moves[axis] = if taken > 1 {
            moves[axis].saturating_mul(steps[i] as isize)
        } else {
            0
        };
    }
    call.elements(&shape)?;
    let offsets = walk(&shape, first, &moves);
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn gather(call: &Call) -> Result<Vec<Value>> {
    let (array, indices) = (call.array(0)?, call.array(1)?);
    let axis = call.axis(call.int("axis", 0)?, array.shape().len())?;
    let (before, rest) = array.shape().split_at(axis);
    let (size, after) = (rest[0], &rest[1..]);
    let shape = [before, indices.shape(), after].concat();
    let total = call.elements(&shape)?;
    let mut picked = Vec::new();
    for index in call.ints(1)?.unwrap_or_default() {
        let at = if index < 0 {
            index.saturating_add(size as i64)
        } else {
            index
        };
        let at = usize::try_from(at).ok().filter(|at| *at < size);
        picked.push(at.ok_or_else(|| call.invalid(format!("index {index} of {size}")))?);
    }
    let mut offsets = Vec::with_capacity(total);
    if total > 0 {
        let (before, after): (usize, usize) = (before.iter().product(), after.iter().product());
        for row in 0..before {
            for at in &picked {
                let start = (row * size + at) * after;
                offsets.extend(start..start + after);
            }
        }
    }
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn pad(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let old = call.node.opset < 11;
    let given = if old {
        call.list("pads")?.map(<[i64]>::to_vec)
    } else {
        call.ints(1)?
    };
    let given = given.ok_or_else(|| call.invalid("no pads"))?;
    let axes = match if old { None } else { call.dimensions(3)? } {
        Some(axes) => call.axes(&axes, rank)?,
        None => (0..rank).collect(),
    };
    // Far beyond any size that fits, and small enough to add up.
    if given.len() != 2 * axes.len() || given.iter().any(|p| p.unsigned_abs() > 1 << 48) {
        return Err(call.invalid(format!("pads {given:?} of {} axes", axes.len())));
    }
    let mode = call.text("mode", "constant")?;
    if !matches!(mode, "constant" | "edge" | "reflect" | "wrap") {
        return Err(call.invalid(format!("unknown mode {mode:?}")));
    }
    let mut pads = vec![[0i64; 2]; rank];
    for (i, axis) in axes.iter().enumerate() {
        pads[*axis] = [given[i], given[i + axes.len()]];
    }
    let mut shape = Vec::new();
    for (size, [before, after]) in array.shape().iter().zip(&pads) {
        let padded = i128::from(*before) + i128::from(*after) + *size as i128;
        shape.push(
            usize::try_from(padded)
                .map_err(|_| call.invalid(format!("pads {given:?} of {:?}", array.shape())))?,
        );
    }
    // Without elements, one axis can still be too long to list its places.
    if call.elements(&shape)? == 0 {
        return Ok(vec![call.take(array, shape, &[], None)?.into()]);
    }
    // For each place along an axis, the one it is copied from.
    let mut from: Vec<Vec<Option<usize>>> = Vec::new();
    for ((size, [before, after]), padded) in array.shape().iter().zip(&pads).zip(&shape) {
        // Negative pads first take elements away: the others repeat what is left.
        let cut = (-before).max(0);
        let (size, before) = (*size as i64 - cut - (-after).max(0), *before.max(&0));
        if size <= 0 && *padded > 0 && mode != "constant" {
            return Err(call.invalid(format!("mode {mode} of no elements")));
        }
        let source = |at: usize| {
            let at = at as i64 - before;
            let at = match mode {
                _ if (0..size).contains(&at) => at,
                "constant" => return None,
                "edge" => at.clamp(0, size - 1),
                "wrap" => at.rem_euclid(size),
                // There and back, without the ends twice.
                _ => {
                    let turn = at.rem_euclid((2 * size - 2).max(1));
                    turn.min(2 * size - 2 - turn).max(0)
                }
            };
            Some((cut + at) as usize)
        };
        from.push((0..*padded).map(source).collect());
    }
    // Elements out of none are all the value, and strides of no elements mean nothing.
    let offsets = if array.len() == 0 {
        vec![usize::MAX; count(&shape).expect("there is room for them")]
    } else {
        let steps = strides(array.shape());
        let mut offsets = vec![Some(0usize)];
        for (axis, from) in from.iter().enumerate() {
            let next = offsets.iter().flat_map(|offset| {
                from.iter()
                    .map(|at| Some((*offset)? + (*at)? * steps[axis]))
            });
            offsets = next.collect();
        }
        offsets
            .into_iter()
            .map(|o| o.unwrap_or(usize::MAX))
            .collect()
    };
    let fill = if old {
        let value = Numbers::Floats(vec![call.float("value", 0.0)?]);
        // Strings have no numbers: their value is the empty one.
        match array.strings() {
            Some(_) => None,
            None => Some(Array::of_numbers(array.element_type(), vec![1], &value)?),
        }
    } else {
        let given = call.optional(2)?;
        if let Some(given) = given
            && (given.element_type() != array.element_type() || given.len() != 1)
        {
            return Err(call.invalid(format!(
                "pads with {} {:?}",
                given.element_type(),
                given.shape()
            )));
        }
        given.cloned()
    };
    Ok(vec![
        call.take(array, shape, &offsets, fill.as_ref())?.into(),
    ])
}

#[cfg(test)]
mod tests {
    use crate::onnx::cpu::tests::{run, run_in};
    use crate::onnx::testing::Attr;
    use crate::onnx::{Array, ElementType, Value};

    /// Too large to multiply by another such size.
    const HUGE: usize = 1 << (usize::BITS - 4);

    fn floats(shape: &[usize], values: &[f32]) -> Value {
        Array::new(shape, values).unwrap().into()
    }

    fn ints(values: &[i64]) -> Value {
        Array::new(&[values.len()], values).unwrap().into()
    }

    /// 0, 1, 2 and so on, in this shape.
    fn counting(shape: &[usize]) -> Value {
        let n = shape.iter().product();
        floats(shape, &(0..n).map(|i| i as f32).collect::<Vec<_>>())
    }

    fn empty(shape: &[usize]) -> Value {
        floats(shape, &[])
    }

    fn values(array: &Array) -> Vec<f32> {
        array.to_vec().unwrap()
    }

    fn strings(values: &[&str]) -> Value {
        let values: Vec<String> = values.iter().map(|s| s.to_string()).collect();
        Array::from_strings(&[values.len()], values).unwrap().into()
    }

    fn slice(data: Value, start: i64, end: i64, step: i64) -> Vec<f32> {
        let given = [
            data,
            ints(&[start]),
            ints(&[end]),
            ints(&[-1]),
            ints(&[step]),
        ];
        values(&run(13, "Slice", &given, &[]).unwrap())
    }

    #[test]
    fn inputs_longer_than_the_output_need_room() {
        let refused = |op, inputs: &[Value], outputs| {
            let error = run_in(900, 13, op, inputs, &[], outputs).unwrap_err();
            assert!(error.to_string().contains("memory"), "{op}: {error}");
        };
        let long = ints(&[0; 1000]);
        let none = empty(&[0, 1]);
        // Indices into an axis of a tensor without elements.
        let data = floats(&[1, 0], &[]);
        refused("Gather", &[data, long.clone()], 1);
        // Lists that are only afterwards found to be too long.
        refused("Split", &[counting(&[2]), long.clone()], 2);
        refused("Pad", &[counting(&[2]), long], 1);
        let mode = Array::new(&[1000], &[false; 1000]).unwrap().into();
        refused("Dropout", &[none, floats(&[], &[0.5]), mode], 1);
    }

    #[test]
    fn slice_takes_the_whole_range_of_int64() {
        let x = || counting(&[5]);
        const MIN: i64 = i64::MIN;
        const MAX: i64 = i64::MAX;
        assert_eq!(slice(x(), MIN, MAX, 1), [0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(slice(x(), MAX, MIN, -1), [4.0, 3.0, 2.0, 1.0, 0.0]);
        assert_eq!(slice(x(), 1, MAX, MAX), [1.0]);
        assert_eq!(slice(x(), -1, MIN, MIN), [4.0]);
        assert_eq!(slice(x(), MAX, MAX, 1), [0.0f32; 0]);
        // ONNX clamps the start of a negative step to the first element, unlike numpy.
        assert_eq!(slice(x(), MIN, MIN, -1), [0.0]);
        assert_eq!(slice(x(), -2, MAX, 1), [3.0, 4.0]);
    }

    #[test]
    fn slice_of_nothing() {
        for step in [1, -1, i64::MIN, i64::MAX] {
            assert_eq!(slice(empty(&[0]), 0, 10, step), [0.0f32; 0]);
            assert_eq!(slice(empty(&[2, 0]), i64::MAX, i64::MIN, step), [0.0f32; 0]);
        }
        // Strides that do not fit, in a tensor of no elements.
        let x = empty(&[0, HUGE, HUGE]);
        let given = [x, ints(&[100]), ints(&[200]), ints(&[1])];
        assert_eq!(
            run(13, "Slice", &given, &[]).unwrap().shape(),
            [0, 100, HUGE]
        );
    }

    #[test]
    fn gather_takes_indices_from_the_end() {
        let gather = |index| run(13, "Gather", &[counting(&[3]), ints(&[index])], &[]);
        assert_eq!(values(&gather(-1).unwrap()), [2.0]);
        assert_eq!(values(&gather(-3).unwrap()), [0.0]);
        for index in [3, -4, i64::MIN, i64::MAX] {
            assert!(gather(index).is_err(), "{index}");
        }
    }

    #[test]
    fn every_axis_takes_negatives() {
        let x = || counting(&[2, 3]);
        let last = [Attr::Int("axis", -1)];
        let made = run(13, "Gather", &[x(), ints(&[1])], &last).unwrap();
        assert_eq!(values(&made), [1.0, 4.0]);
        let made = run(13, "Concat", &[x(), x()], &last).unwrap();
        assert_eq!(made.shape(), [2, 6]);
        let made = run(13, "Flatten", &[x()], &last).unwrap();
        assert_eq!(made.shape(), [2, 3]);
        let made = run_in(1 << 20, 13, "Split", &[x()], &last, 3).unwrap();
        assert_eq!(made[2], floats(&[2, 1], &[2.0, 5.0]));
        let made = run(13, "Unsqueeze", &[x(), ints(&[-1])], &[]).unwrap();
        assert_eq!(made.shape(), [2, 3, 1]);
        let made = run(13, "Squeeze", &[made.into(), ints(&[-1])], &[]).unwrap();
        assert_eq!(made.shape(), [2, 3]);
        let perm = [Attr::Ints("perm", &[-1, -2])];
        let made = run(13, "Transpose", &[x()], &perm).unwrap();
        assert_eq!(values(&made), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let made = run(15, "Shape", &[x()], &[Attr::Int("start", -1)]).unwrap();
        assert_eq!(made.to_vec::<i64>().unwrap(), [3]);
        let bounds = [Attr::Int("start", i64::MIN), Attr::Int("end", i64::MAX)];
        let made = run(15, "Shape", &[x()], &bounds).unwrap();
        assert_eq!(made.to_vec::<i64>().unwrap(), [2, 3]);
        let given = [x(), ints(&[0]), ints(&[1]), ints(&[-1])];
        assert_eq!(values(&run(13, "Slice", &given, &[]).unwrap()), [0.0, 3.0]);
        // Pads before and after the last axis alone.
        let given = [x(), ints(&[0, 1]), Value::Nothing, ints(&[-1])];
        assert!(run(18, "Pad", &given[..2], &[]).is_err());
        let given = [x(), ints(&[0, 1]), floats(&[], &[9.0]), ints(&[-1])];
        let made = run(18, "Pad", &given, &[]).unwrap();
        assert_eq!(made.shape(), [2, 4]);
    }

    #[test]
    fn range_counts() {
        let range = |first: i64, limit: i64, step: i64| {
            let one = |v| Value::from(Array::new(&[], &[v]).unwrap());
            run(11, "Range", &[one(first), one(limit), one(step)], &[])
                .map(|a| a.to_vec::<i64>().unwrap())
        };
        assert_eq!(range(1, 8, 3).unwrap(), [1, 4, 7]);
        assert_eq!(range(8, 1, -3).unwrap(), [8, 5, 2]);
        assert_eq!(range(0, -1, 5).unwrap(), [0i64; 0]);
        assert_eq!(range(0, 1, -5).unwrap(), [0i64; 0]);
        assert_eq!(range(i64::MIN, i64::MAX, i64::MAX).unwrap().len(), 3);
        assert!(range(0, 1, 0).is_err());
        assert!(range(i64::MIN, i64::MAX, 1).is_err());
        let range = |first: f32, limit: f32, step: f32| {
            let one = |v| floats(&[], &[v]);
            run(11, "Range", &[one(first), one(limit), one(step)], &[])
        };
        assert_eq!(values(&range(0.0, 1.0, 0.5).unwrap()), [0.0, 0.5]);
        for (first, limit, step) in [
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            (f32::NAN, 1.0, 1.0),
            (0.0, f32::INFINITY, 1.0),
            (0.0, 1e30, 1.0),
        ] {
            assert!(range(first, limit, step).is_err(), "{first} {limit} {step}");
        }
    }

    fn pad(mode: &str, pads: &[i64], size: usize) -> crate::Result<Vec<f32>> {
        let given = [counting(&[size]), ints(pads)];
        run(13, "Pad", &given, &[Attr::Str("mode", mode)]).map(|a| values(&a))
    }

    #[test]
    fn negative_pads_take_away_before_the_others_repeat() {
        assert_eq!(pad("edge", &[-2, 2], 5).unwrap(), [2.0, 3.0, 4.0, 4.0, 4.0]);
        assert_eq!(pad("wrap", &[2, -3], 5).unwrap(), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(pad("reflect", &[-3, 2], 5).unwrap(), [3.0, 4.0, 3.0, 4.0]);
        assert_eq!(pad("constant", &[-4, 1], 5).unwrap(), [4.0, 0.0]);
        assert_eq!(pad("constant", &[-4, -1], 5).unwrap(), [0.0f32; 0]);
        // Nothing is left to repeat.
        assert!(pad("edge", &[-5, 1], 5).is_err());
        assert!(pad("reflect", &[1, 0], 0).is_err());
        assert!(pad("constant", &[-4, -4], 5).is_err());
        for huge in [i64::MIN, i64::MAX, 1 << 48] {
            assert!(pad("constant", &[huge, 0], 5).is_err());
        }
    }

    #[test]
    fn pad_of_empty_tensors() {
        // No elements, but one axis that is huge after padding.
        let x = empty(&[0, 1]);
        let long = 1 << (usize::BITS * 3 / 4);
        let made = run(13, "Pad", &[x, ints(&[0, 0, 0, long])], &[]);
        assert_eq!(made.unwrap().shape(), [0, 1 + long as usize]);
        let x = empty(&[HUGE, HUGE, 0]);
        let made = run(13, "Pad", &[x, ints(&[0; 6])], &[]);
        assert_eq!(made.unwrap().shape(), [HUGE, HUGE, 0]);
        // Elements out of none, with strides that do not fit.
        let big = 1 << (usize::BITS * 5 / 8);
        let x = empty(&[2, 0, big, big]);
        let pads = ints(&[0, 1, 1 - big as i64, 1 - big as i64, 0, 0, 0, 0]);
        let made = run(13, "Pad", &[x, pads], &[]);
        assert_eq!(values(&made.unwrap()), [0.0, 0.0]);
    }

    #[test]
    fn pad_of_strings() {
        let pads = ints(&[1, 0]);
        let made = run(19, "Pad", &[strings(&["a"]), pads.clone()], &[]).unwrap();
        assert_eq!(made.strings().unwrap(), ["", "a"]);
        let given = [strings(&["a"]), pads, strings(&["z"])];
        let made = run(19, "Pad", &given, &[]).unwrap();
        assert_eq!(made.strings().unwrap(), ["z", "a"]);
    }

    #[test]
    fn pad_with_a_value_it_cannot_compute_with() {
        // float8, one byte each: copied as they are.
        let bytes =
            |b: &[u8]| Array::from_bytes(ElementType::Other(17), &[b.len()], b.to_vec()).unwrap();
        let given = [bytes(&[1]).into(), ints(&[0, 1]), bytes(&[2]).into()];
        let made = run(19, "Pad", &given, &[]).unwrap();
        assert_eq!(made, bytes(&[1, 2]));
    }

    #[test]
    fn empty_tensors_of_huge_sizes_move() {
        let x = || empty(&[0, HUGE, HUGE]);
        let made = run(13, "Transpose", &[x()], &[]).unwrap();
        assert_eq!(made.shape(), [HUGE, HUGE, 0]);
        let shape = ints(&[0, HUGE as i64, HUGE as i64]);
        let made = run(13, "Expand", &[x(), shape], &[]).unwrap();
        assert_eq!(made.shape(), [0, HUGE, HUGE]);
        let axis = [Attr::Int("axis", 0)];
        let made = run(13, "Concat", &[x(), x()], &axis).unwrap();
        assert_eq!(made.shape(), [0, HUGE, HUGE]);
        let y = || empty(&[HUGE, HUGE, 0]);
        let made = run(13, "Concat", &[y(), y()], &[Attr::Int("axis", 2)]).unwrap();
        assert_eq!(made.shape(), [HUGE, HUGE, 0]);
        let made = run(13, "Gather", &[y(), ints(&[0])], &axis).unwrap();
        assert_eq!(made.shape(), [1, HUGE, 0]);
        let made = run_in(
            1 << 20,
            13,
            "Split",
            &[empty(&[2, 0, HUGE, HUGE])],
            &axis,
            2,
        );
        assert_eq!(made.unwrap()[1], empty(&[1, 0, HUGE, HUGE]));
        // Too large to multiply, and a product that ONNX cannot say.
        let made = run(13, "Flatten", &[y()], &[Attr::Int("axis", 2)]);
        assert!(made.is_err());
        let z = empty(&[1 << (usize::BITS - 2), 2, 0]);
        let made = run(13, "Flatten", &[z], &[Attr::Int("axis", 2)]);
        assert!(made.is_err());
        // The 0 copies a size: the open one is 0 / HUGE.
        let made = run(13, "Reshape", &[x(), ints(&[-1, 0])], &[]).unwrap();
        assert_eq!(made.shape(), [0, HUGE]);
        // Too large to multiply: nothing to divide by.
        let shape = ints(&[-1, HUGE as i64, HUGE as i64]);
        assert!(run(13, "Reshape", &[x(), shape], &[]).is_err());
    }

    #[test]
    fn concat_of_sizes_beyond_int64_is_an_error() {
        let x = || empty(&[0, isize::MAX as usize]);
        let axis = [Attr::Int("axis", 1)];
        assert!(run(13, "Concat", &[x(), x()], &axis).is_err());
        assert!(run(13, "Concat", &[x(), x(), x()], &axis).is_err());
    }

    #[test]
    fn split_into_no_parts_is_an_error() {
        let attributes = [Attr::Int("num_outputs", 0)];
        assert!(run_in(1 << 20, 18, "Split", &[counting(&[4])], &attributes, 0).is_err());
    }

    #[test]
    fn copies_of_a_string_need_room() {
        let long = "x".repeat(1000);
        let x = || strings(&[&long]);
        let fails = |op: &str, inputs: &[Value], attributes: &[Attr]| {
            // Room for the elements, not for their text.
            let made = run_in(10_000, 19, op, inputs, attributes, 1);
            let message = made.unwrap_err().to_string();
            assert!(
                message.contains("memory this run may take"),
                "{op}: {message}"
            );
        };
        fails("Expand", &[x(), ints(&[100])], &[]);
        fails("Gather", &[x(), ints(&[0; 100])], &[]);
        fails("Concat", &vec![x(); 100], &[Attr::Int("axis", 0)]);
        fails("Pad", &[x(), ints(&[100, 0])], &[Attr::Str("mode", "edge")]);
    }

    #[test]
    fn eye_like_of_a_dtype_beyond_int32() {
        let dtype = [Attr::Int("dtype", (1 << 32) + 1)];
        assert!(run(13, "EyeLike", &[counting(&[2, 2])], &dtype).is_err());
    }

    #[test]
    fn split_takes_sizes_or_a_number_of_outputs() {
        let split = |inputs: &[Value], attributes: &[Attr]| {
            run_in(1 << 20, 18, "Split", inputs, attributes, 2).map(|_| ())
        };
        let x = || counting(&[4]);
        let two = [Attr::Int("num_outputs", 2)];
        assert!(split(&[x(), ints(&[1, 3])], &[]).is_ok());
        assert!(split(&[x()], &two).is_ok());
        assert!(split(&[x(), ints(&[1, 3])], &two).is_err());
        assert!(split(&[x()], &[]).is_err());
    }

    #[test]
    fn range_of_half_floats_computes_in_its_stash_type() {
        // float16: the smallest number below 0, 2 and 1. 2 + 2^-24 is 2 as a float, not as a double.
        let half = |bits: u16| {
            let made = Array::from_bytes(ElementType::Float16, &[], bits.to_le_bytes().to_vec());
            Value::from(made.unwrap())
        };
        let range = |opset, attributes: &[Attr]| {
            let given = [half(0x8001), half(0x4000), half(0x3c00)];
            run(opset, "Range", &given, attributes).map(|a| a.shape()[0])
        };
        assert_eq!(range(27, &[]).unwrap(), 2);
        assert_eq!(range(27, &[Attr::Int("stash_type", 1)]).unwrap(), 2);
        assert_eq!(range(27, &[Attr::Int("stash_type", 11)]).unwrap(), 3);
        for stash in [0, 7, 10, (1 << 32) + 1] {
            assert!(range(27, &[Attr::Int("stash_type", stash)]).is_err());
        }
        assert!(range(26, &[Attr::Int("stash_type", 1)]).is_err());
    }
}
