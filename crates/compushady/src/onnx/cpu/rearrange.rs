//! Operators that put the elements of a tensor in other places, by a rule and not by index. They
//! take elements of any type, which they copy as they are.

use super::{Call, signed, strides, walk};
use crate::Result;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Value, count};

/// The offsets of the elements at every combination of these places, one list for each axis of a
/// tensor of `shape`; `usize::MAX` where one of them is none.
pub(super) fn combined(shape: &[usize], places: &[Vec<Option<usize>>]) -> Vec<usize> {
    let steps = strides(shape);
    let mut offsets = vec![Some(0usize)];
    for (places, step) in places.iter().zip(steps) {
        let next = offsets
            .iter()
            .flat_map(|offset| places.iter().map(|at| Some((*offset)? + (*at)? * step)));
        offsets = next.collect();
    }
    let offsets = offsets.into_iter();
    offsets.map(|o| o.unwrap_or(usize::MAX)).collect()
}

/// The upper or the lower triangle of each matrix.
pub(super) fn trilu(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    let [.., rows, columns] = *shape else {
        return Err(call.invalid(format!("an input of {shape:?}")));
    };
    let upper = call.flag("upper", true)?;
    let k = match call.optional(1)? {
        // Before the elements are copied.
        Some(k) if k.len() != 1 => {
            return Err(call.invalid(format!("k of {:?}, needs one value", k.shape())));
        }
        _ => call.ints(1)?.map_or(0, |k| i128::from(k[0])),
    };
    let total = call.elements(shape)?;
    let kept = |at: usize| {
        let (row, column) = (at / columns % rows, at % columns);
        let diagonal = column as i128 - row as i128;
        match upper {
            true => diagonal >= k,
            false => diagonal <= k,
        }
    };
    let offsets: Vec<usize> = (0..total)
        .map(|at| if kept(at) { at } else { usize::MAX })
        .collect();
    let shape = shape.to_vec();
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn tile(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let repeats = call
        .dimensions(1)?
        .ok_or_else(|| call.invalid("no repeats"))?;
    let wrong = || call.invalid(format!("repeats {repeats:?} of {:?}", array.shape()));
    if repeats.len() != array.shape().len() {
        return Err(wrong());
    }
    let sizes = array.shape().iter().zip(&repeats).map(|(size, times)| {
        let times = usize::try_from(*times).map_err(|_| wrong())?;
        size.checked_mul(times).ok_or_else(wrong)
    });
    let shape = sizes.collect::<Result<Vec<_>>>()?;
    // Without elements, one axis can still be too long to list its places.
    if call.elements(&shape)? == 0 {
        return Ok(vec![call.take(array, shape, &[], None)?.into()]);
    }
    let places: Vec<Vec<_>> = shape
        .iter()
        .zip(array.shape())
        .map(|(tiled, size)| (0..*tiled).map(|at| Some(at % size)).collect())
        .collect();
    let offsets = combined(array.shape(), &places);
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

/// DepthToSpace and SpaceToDepth: a Transpose of the blocks between two reshapes.
pub(super) fn depth_and_space(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let wrong = |block: i64| call.invalid(format!("blocks of {block} of {:?}", array.shape()));
    let block = call
        .attribute("blocksize", AttributeType::Int)?
        .ok_or_else(|| call.invalid("no blocksize"))?
        .int;
    let ([n, c, h, w], Ok(b)) = (
        <[usize; 4]>::try_from(array.shape()).map_err(|_| wrong(block))?,
        usize::try_from(block),
    ) else {
        return Err(wrong(block));
    };
    let squared = b.checked_mul(b).filter(|b| *b > 0);
    let squared = squared.ok_or_else(|| wrong(block))?;
    let columns_first = match call.text("mode", "DCR")? {
        "DCR" => false,
        "CRD" => true,
        other => return Err(call.invalid(format!("unknown mode {other:?}"))),
    };
    let larger = |size: usize, by: usize| size.checked_mul(by).ok_or_else(|| wrong(block));
    let (split, order, shape) = if call.node.op == "DepthToSpace" {
        if c % squared != 0 {
            return Err(wrong(block));
        }
        let c = c / squared;
        let shape = vec![n, c, larger(h, b)?, larger(w, b)?];
        match columns_first {
            false => ([n, b, b, c, h, w], [0, 3, 4, 1, 5, 2], shape),
            true => ([n, c, b, b, h, w], [0, 1, 4, 2, 5, 3], shape),
        }
    } else {
        if h % b != 0 || w % b != 0 {
            return Err(wrong(block));
        }
        let order = match columns_first {
            false => [0, 3, 5, 1, 2, 4],
            true => [0, 1, 3, 5, 2, 4],
        };
        let shape = vec![n, larger(c, squared)?, h / b, w / b];
        ([n, c, h / b, b, w / b, b], order, shape)
    };
    call.elements(&shape)?;
    let from = signed(strides(&split));
    let sizes = order.map(|a| split[a]);
    let offsets = walk(&sizes, 0, &order.map(|a| from[a]));
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn reverse_sequence(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    let (batch, time) = (call.int("batch_axis", 1)?, call.int("time_axis", 0)?);
    if shape.len() < 2 || !matches!((batch, time), (0, 1) | (1, 0)) {
        return Err(call.invalid(format!(
            "batch_axis {batch} and time_axis {time} of {shape:?}"
        )));
    }
    let (batch, time) = (batch as usize, time as usize);
    let lengths = call.array(1)?;
    if lengths.shape() != [shape[batch]] {
        return Err(call.invalid(format!("sequence_lens of {:?}", lengths.shape())));
    }
    let lengths = call.ints(1)?.unwrap_or_default();
    let most = shape[time] as i64;
    if let Some(length) = lengths.iter().find(|l| !(0..=most).contains(*l)) {
        return Err(call.invalid(format!("a sequence of {length} in {most}")));
    }
    let total = call.elements(shape)?;
    let steps = strides(shape);
    let from = |at: usize| {
        let place = |axis: usize| at / steps[axis] % shape[axis];
        let (length, i) = (lengths[place(batch)] as usize, place(time));
        match i < length {
            true => at - i * steps[time] + (length - 1 - i) * steps[time],
            false => at,
        }
    };
    let offsets: Vec<usize> = (0..total).map(from).collect();
    let shape = shape.to_vec();
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn center_crop_pad(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let given = call
        .dimensions(1)?
        .ok_or_else(|| call.invalid("no shape"))?;
    let axes = match call.list("axes")? {
        Some(axes) => call.axes(axes, rank)?,
        None => (0..rank).collect(),
    };
    let wrong = || call.invalid(format!("a shape of {given:?} for axes {axes:?}"));
    if given.len() != axes.len() {
        return Err(wrong());
    }
    let mut shape = array.shape().to_vec();
    for (axis, size) in axes.iter().zip(&given) {
        shape[*axis] = usize::try_from(*size).map_err(|_| wrong())?;
    }
    if call.elements(&shape)? == 0 {
        return Ok(vec![call.take(array, shape, &[], None)?.into()]);
    }
    let sizes = array.shape().iter().zip(&shape);
    let places = sizes.map(|(from, to)| {
        // An odd one is on the right, of what is cut off and of what is added.
        let (cut, before) = (from.saturating_sub(*to) / 2, to.saturating_sub(*from) / 2);
        let place = |at: usize| {
            let at = at.checked_sub(before)?;
            (at < *from).then_some(cut + at)
        };
        (0..*to).map(place).collect()
    });
    let places: Vec<Vec<_>> = places.collect();
    let offsets = match count(array.shape()) {
        // Strides of no elements mean nothing.
        Some(0) => vec![usize::MAX; count(&shape).expect("there is room for them")],
        _ => combined(array.shape(), &places),
    };
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}
