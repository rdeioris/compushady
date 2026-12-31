//! What an Attention adds to its scores, made of its masks: the rest of it is other operators.

use super::super::ElementType;
use super::super::value::{Array, Numbers, Value};
use super::{Call, spread};
use crate::Result;

/// From the shapes of the queries and of all keys, `[batch, heads, length, width]`, a mask, the
/// shape of the past keys and the number of keys that are no padding in each batch, all but the
/// first two optional: what to add to the scores, 1 or 0 for whether a query sees any key at all,
/// and the sum as ONNX defines it, if it is wanted.
///
/// The first has the lowest float for minus infinity, which a shader need not know, and zeros for a
/// query that sees nothing: its scores are then finite, and what comes of them is multiplied by 0.
pub(super) fn bias(call: &Call) -> Result<Vec<Value>> {
    let sizes = |index: usize| -> Result<Option<[usize; 4]>> {
        let Some(shape) = call.dimensions(index)? else {
            return Ok(None);
        };
        let sizes: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let sizes = sizes.try_into();
        sizes
            .map(Some)
            .map_err(|_| call.invalid(format!("a tensor of {shape:?}")))
    };
    let missing = || call.invalid("no shapes");
    let [batch, heads, rows, _] = sizes(0)?.ok_or_else(missing)?;
    let [_, _, columns, _] = sizes(1)?.ok_or_else(missing)?;
    let past = sizes(3)?.map(|shape| shape[2]);
    let lengths = call.ints(4)?;
    if let Some(lengths) = &lengths
        && (lengths.len() != batch
            || lengths
                .iter()
                .any(|n| usize::try_from(*n).is_ok_and(|n| n > columns) || *n < 0))
    {
        return Err(call.invalid(format!("nonpad_kv_seqlen {lengths:?} of {columns} keys")));
    }
    let causal = call.flag("is_causal", false)?;
    let [left, right] = [
        call.int("left_window_size", -1)?,
        call.int("right_window_size", -1)?,
    ];

    let mask = call.optional(2)?;
    // The last dimension may be shorter than the keys: the rest is masked.
    let given = mask.map_or(&[][..], Array::shape);
    if mask.is_some() && given.is_empty() {
        return Err(call.invalid("a mask of no dimensions"));
    }
    let width = given.last().copied().unwrap_or(columns);
    let mut wanted = vec![batch, heads, rows, width];
    if width > columns || given.len() > 4 || call.broadcast(&[given, &wanted])? != wanted {
        return Err(call.invalid(format!(
            "a mask of {given:?} for {:?}",
            [batch, heads, rows, columns]
        )));
    }
    // As few dimensions of more than 1 as the inputs have.
    let own = |axis: usize| match (axis + given.len()).checked_sub(4) {
        Some(at) => given[at],
        None => 1,
    };
    wanted[0] = if lengths.is_some() { batch } else { own(0) };
    wanted[1] = own(1);
    let count = call.elements(&[wanted[0], wanted[1], rows, columns])?;

    let is_bool = mask.is_some_and(|mask| mask.element_type() == ElementType::Bool);
    let numbers: Option<Vec<f64>> = match mask {
        None => None,
        Some(mask) if is_bool => {
            call.copies_fit(mask, 8)?;
            let seen = mask.to_vec::<bool>()?;
            let bias = |seen: bool| if seen { 0.0 } else { f64::NEG_INFINITY };
            Some(seen.into_iter().map(bias).collect())
        }
        Some(mask) => Some(match call.numbers(mask)? {
            Numbers::Floats(floats) => floats,
            Numbers::Integers(integers) => integers.into_iter().map(|v| v as f64).collect(),
        }),
    };
    let places = spread(given, &wanted);
    let mut exact = Vec::with_capacity(count);
    for at in 0..wanted[0] * wanted[1] * rows {
        let (row, b) = ((at % rows) as i64, at / (wanted[1] * rows));
        let length = lengths.as_ref().map(|lengths| lengths[b]);
        // How many keys come before the first query.
        let before = match (past, length) {
            (Some(past), _) => past as i64,
            (None, Some(length)) => length - rows as i64,
            (None, None) => 0,
        };
        let place = before + row;
        for column in 0..columns {
            let j = column as i64;
            let sees = (!causal || j <= place)
                && (left < 0 || j >= place.saturating_sub(left))
                && (right < 0 || j <= place.saturating_add(right))
                && length.is_none_or(|length| j < length)
                && column < width;
            exact.push(match &numbers {
                _ if !sees => f64::NEG_INFINITY,
                Some(numbers) => numbers[places[at * width + column]],
                None => 0.0,
            });
        }
    }
    let kind = match mask.map(Array::element_type) {
        Some(ElementType::Float64) => ElementType::Float64,
        _ => ElementType::Float32,
    };
    let lowest = f64::from(f32::MIN);
    let mut sums = Vec::with_capacity(count);
    let mut seen = Vec::new();
    for line in exact.chunks(columns.max(1)) {
        let blind = line.iter().all(|v| *v == f64::NEG_INFINITY);
        seen.push(if blind { 0.0 } else { 1.0 });
        // Not `max`, which drops a NaN.
        let finite = |v: &f64| if *v < lowest { lowest } else { *v };
        sums.extend(line.iter().map(|v| if blind { 0.0 } else { finite(v) }));
    }
    let shape = vec![wanted[0], wanted[1], rows, columns];
    let lines = vec![wanted[0], wanted[1], rows, 1];
    if columns == 0 {
        seen = vec![0.0; lines.iter().product()];
    }
    let made = [(shape.clone(), sums), (lines, seen), (shape, exact)];
    let made = made.map(|(shape, floats)| Array::of_numbers(kind, shape, &Numbers::Floats(floats)));
    made.into_iter().map(|array| Ok(array?.into())).collect()
}
