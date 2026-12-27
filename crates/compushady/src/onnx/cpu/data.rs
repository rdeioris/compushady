//! Operators that move data, and those that make it out of nothing. All but Range take elements of
//! any type, which they copy as they are.

use super::{Call, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value, count};

pub(super) fn identity(call: &Call) -> Result<Vec<Value>> {
    let value = call.inputs.first().copied().flatten();
    Ok(vec![value.ok_or_else(|| call.invalid("no input"))?.clone()])
}

pub(super) fn dropout(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let training = match call.optional(2)? {
        Some(mode) => mode.to_vec::<bool>()? == [true],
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
fn filled(element: &Array, shape: Vec<usize>, total: usize) -> Array {
    element.take(shape, &vec![0; total], None)
}

pub(super) fn constant_of_shape(call: &Call) -> Result<Vec<Value>> {
    let given = call.ints(0)?.ok_or_else(|| call.invalid("no shape"))?;
    let shape = sizes(call, &given)?;
    let total = call.elements(&shape)?;
    let zero = Array::new(&[1], &[0f32])?;
    let attribute = call.attribute("value", AttributeType::Tensor)?;
    let element = attribute.and_then(|a| a.tensor.as_ref()).unwrap_or(&zero);
    if element.len() != 1 {
        return Err(call.invalid(format!("a value of {:?}", element.shape())));
    }
    Ok(vec![filled(element, shape, total).into()])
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

pub(super) fn range(call: &Call) -> Result<Vec<Value>> {
    let element_type = call.array(0)?.element_type();
    let mut numbers = Vec::new();
    for index in 0..3 {
        let array = call.array(index)?;
        if array.element_type() != element_type || array.len() != 1 {
            return Err(call.invalid("needs three single values of one type"));
        }
        numbers.push(array.numbers()?);
    }
    let made = match numbers.as_slice() {
        [
            Numbers::Floats(first),
            Numbers::Floats(limit),
            Numbers::Floats(step),
        ] => {
            let (first, step) = (first[0], step[0]);
            let total = ((limit[0] - first) / step).ceil();
            // A NaN is that of a step of 0 from the limit.
            if total.is_nan() || total >= 1e18 || step == 0.0 {
                return Err(call.invalid(format!("from {first} to {} by {step}", limit[0])));
            }
            let total = call.elements(&[total.max(0.0) as usize])?;
            Numbers::Floats((0..total).map(|i| first + i as f64 * step).collect())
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
        Some(a) => ElementType::from_onnx(a.int as i32),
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
    let given = call.ints(1)?.ok_or_else(|| call.invalid("no shape"))?;
    let wrong = || call.invalid(format!("{:?} to {given:?}", array.shape()));
    let keeps_zeros = call.int("allowzero", 0)? != 0;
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
    let sizes = count(before).zip(count(after));
    let (before, after) = sizes.ok_or_else(|| call.invalid("the shape is too large"))?;
    Ok(vec![array.reshaped(vec![before, after]).into()])
}

/// The axes of a Squeeze or Unsqueeze: an attribute until operator set 13.
fn given_axes(call: &Call) -> Result<Option<Vec<i64>>> {
    if call.node.opset < 13 {
        return Ok(call.list("axes")?.map(<[i64]>::to_vec));
    }
    call.ints(1)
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
    let axes = call.axes(&axes, rank)?;
    let mut sizes = array.shape().iter();
    let shape = (0..rank).map(|axis| match axes.contains(&axis) {
        true => 1,
        false => *sizes.next().expect("one for each other axis"),
    });
    Ok(vec![array.reshaped(shape.collect()).into()])
}

fn signed(strides: Vec<usize>) -> Vec<isize> {
    strides.into_iter().map(|s| s as isize).collect()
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
    Ok(vec![array.take(shape, &offsets, None).into()])
}

pub(super) fn expand(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let given = call.ints(1)?.ok_or_else(|| call.invalid("no shape"))?;
    let shape = call.broadcast(&[array.shape(), &sizes(call, &given)?])?;
    call.elements(&shape)?;
    let offsets = super::spread(array.shape(), &shape);
    Ok(vec![array.take(shape, &offsets, None).into()])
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
        shape[axis] += array.shape()[axis];
    }
    let total = call.elements(&shape)?;
    let after: usize = shape[axis + 1..].iter().product();
    let before: usize = shape[..axis].iter().product();
    let mut offsets = Vec::with_capacity(total);
    for row in 0..before {
        let mut start = 0;
        for array in &arrays {
            let block = array.shape()[axis] * after;
            offsets.extend(start + row * block..start + (row + 1) * block);
            start += array.len();
        }
    }
    Ok(vec![joined(&arrays).take(shape, &offsets, None).into()])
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
    let parts = match given {
        Some(given) => sizes(call, &given)?,
        None => {
            // The last part is the smaller one, since operator set 18.
            let parts = usize::try_from(call.int("num_outputs", outputs as i64)?).unwrap_or(0);
            if parts != outputs || (call.node.opset < 18 && size % outputs.max(1) != 0) {
                return Err(call.invalid(format!("{size} into {parts} parts, {outputs} outputs")));
            }
            let part = size.div_ceil(parts);
            (0..parts)
                .map(|i| part.min(size.saturating_sub(i * part)))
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
    let mut start = 0;
    let made = parts.into_iter().map(|part| {
        let mut shape = array.shape().to_vec();
        shape[axis] = part;
        let offsets = walk(
            &shape,
            (start * steps[axis]) as isize,
            &signed(steps.clone()),
        );
        start += part;
        array.take(shape, &offsets, None).into()
    });
    Ok(made.collect())
}

pub(super) fn slice(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let old = call.node.opset < 10;
    let list = |name, index| match old {
        true => Ok(call.list(name)?.map(<[i64]>::to_vec)),
        false => call.ints(index),
    };
    let missing = || call.invalid("no starts or ends");
    let starts = list("starts", 1)?.ok_or_else(missing)?;
    let ends = list("ends", 2)?.ok_or_else(missing)?;
    let axes = match list("axes", 3)? {
        Some(axes) => call.axes(&axes, rank)?,
        None => (0..starts.len()).collect(),
    };
    let steps = if old { None } else { call.ints(4)? };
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
    let mut first = 0;
    for (i, axis) in axes.into_iter().enumerate() {
        let size = shape[axis] as i64;
        let from_end = |v: i64| if v < 0 { v.saturating_add(size) } else { v };
        let (low, high) = if steps[i] > 0 {
            (0, size)
        } else {
            (-1, size - 1)
        };
        let start = from_end(starts[i]).clamp(low.max(0), high);
        let end = from_end(ends[i]).clamp(low, high);
        let span = i128::from(end - start) * i128::from(steps[i].signum());
        let step = i128::from(steps[i]).abs();
        let taken = (span.max(0) + step - 1) / step;
        shape[axis] = taken as usize;
        if taken > 0 {
            first += start as isize * moves[axis];
        }
        // A step over the whole axis takes one element: it is never made.
        moves[axis] = if taken > 1 {
            moves[axis] * steps[i] as isize
        } else {
            0
        };
    }
    call.elements(&shape)?;
    let offsets = walk(&shape, first, &moves);
    Ok(vec![array.take(shape, &offsets, None).into()])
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
    Ok(vec![array.take(shape, &offsets, None).into()])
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
    let axes = match if old { None } else { call.ints(3)? } {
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
    call.elements(&shape)?;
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
    let steps = strides(array.shape());
    let mut offsets = vec![Some(0usize)];
    for (axis, from) in from.iter().enumerate() {
        let next = offsets.iter().flat_map(|offset| {
            from.iter()
                .map(|at| Some((*offset)? + (*at)? * steps[axis]))
        });
        offsets = next.collect();
    }
    let offsets: Vec<usize> = offsets
        .into_iter()
        .map(|o| o.unwrap_or(usize::MAX))
        .collect();
    let value = match old {
        true => Some(Numbers::Floats(vec![call.float("value", 0.0)?])),
        false => call.optional(2)?.map(Array::numbers).transpose()?,
    };
    let fill = match (&value, if old { None } else { call.optional(2)? }) {
        (_, Some(given)) if given.element_type() != array.element_type() || given.len() != 1 => {
            return Err(call.invalid(format!(
                "pads with {} {:?}",
                given.element_type(),
                given.shape()
            )));
        }
        (_, Some(given)) => Some(given.clone()),
        (Some(value), None) => Some(Array::of_numbers(array.element_type(), vec![1], value)?),
        (None, None) => None,
    };
    Ok(vec![array.take(shape, &offsets, fill.as_ref()).into()])
}
