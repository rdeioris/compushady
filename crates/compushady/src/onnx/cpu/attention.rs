//! What an Attention adds to its scores, made of its masks: the rest of it is other operators.

use super::super::ElementType;
use super::super::value::{Array, Numbers, Value};
use super::{Call, spread};
use crate::Result;

/// `rewrite::ATTENTION_BIAS`. Its inputs, 2 to 4 of them optional:
///
/// - 0 and 1: the shapes of the queries and of all keys, `[batch, heads, length, width]`;
/// - 2: the mask, of booleans (true is seen) or of floats to add;
/// - 3: the shape of the past keys;
/// - 4: how many keys of each batch are no padding;
/// - 5: anything of the type of the scores.
///
/// It makes what to add to the scores, whether a query sees any key at all, and, if a third output
/// is asked for, the sum as ONNX defines it. The first has no infinity where the scores are
/// float32, as a shader need not know it: see [`finite`].
pub(super) fn bias(call: &Call) -> Result<Vec<Value>> {
    let sizes = |index: usize| -> Result<Option<[usize; 4]>> {
        let Some(shape) = call.dimensions(index)? else {
            return Ok(None);
        };
        let sizes: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let wrong = |_| call.invalid(format!("a tensor of {shape:?}"));
        sizes.try_into().map(Some).map_err(wrong)
    };
    let missing = || call.invalid("no shapes");
    let [batch, heads, rows, _] = sizes(0)?.ok_or_else(missing)?;
    let [_, _, columns, _] = sizes(1)?.ok_or_else(missing)?;
    let past = sizes(3)?.map(|shape| shape[2]);
    let kind = call.array(5)?.element_type();
    let causal = call.flag("is_causal", false)?;
    let left = call.int("left_window_size", -1)?;
    let right = call.int("right_window_size", -1)?;

    let mask = call.optional(2)?;
    let given = mask.map_or(&[][..], Array::shape);
    if mask.is_some() && given.is_empty() {
        return Err(call.invalid("a mask of no dimensions"));
    }
    // It may be shorter than the keys: the rest is hidden.
    let width = given.last().copied().unwrap_or(columns);
    let wanted = [batch, heads, rows, width];
    let fits = given.len() <= 4 && call.broadcast(&[given, &wanted]).is_ok_and(|b| b == wanted);
    if width > columns || !fits {
        let scores = [batch, heads, rows, columns];
        return Err(call.invalid(format!("a mask of {given:?} for {scores:?}")));
    }
    if let Some(lengths) = call.optional(4)?
        && lengths.shape() != [batch]
    {
        let shape = lengths.shape();
        return Err(call.invalid(format!("nonpad_kv_seqlen of {shape:?}, not {batch}")));
    }
    let lengths = call.ints(4)?;
    let known = 0..=width as i64;
    if let Some(length) = lengths.iter().flatten().find(|n| !known.contains(n)) {
        let what = format!("nonpad_kv_seqlen {length} of {columns} keys, {width} in the mask");
        return Err(call.invalid(what));
    }

    // As few dimensions of more than 1 as the inputs have.
    let own = |axis: usize| {
        (axis + given.len())
            .checked_sub(4)
            .map_or(1, |at| given[at])
    };
    let batches = if lengths.is_some() { batch } else { own(0) };
    let shape = vec![batches, own(1), rows, columns];
    let lines = vec![batches, own(1), rows, 1];
    let (count, line_count) = (call.elements(&shape)?, call.elements(&lines)?);
    let outputs = call.node.outputs.len();
    // The numbers and the tensor of each sum, and for a line its place in the mask, its numbers
    // and whether it is seen. The mask is copied up to four times.
    let sums = if outputs > 2 { 2 } else { 1 };
    let bytes = (count as u64).saturating_mul(16 * sums);
    let bytes = bytes.saturating_add((line_count as u64).saturating_mul(16));
    let bytes = bytes.saturating_add((columns as u64).saturating_mul(8));
    let of_mask = mask.map_or(0, |mask| mask.len() as u64).saturating_mul(24);
    call.bytes_fit(bytes.saturating_add(of_mask), &shape)?;

    let numbers = mask.map(|mask| numbers(call, mask, kind)).transpose()?;
    let starts = match given.split_last() {
        Some((_, leading)) => spread(leading, &lines[..3]),
        None => vec![0; line_count],
    };
    let mut line = Vec::with_capacity(columns);
    let mut near = Vec::with_capacity(count);
    let mut exact = Vec::with_capacity(if outputs > 2 { count } else { 0 });
    let mut seen = Vec::with_capacity(line_count);
    for (at, start) in starts.into_iter().enumerate() {
        let row = (at % rows) as i64;
        let length = lengths.as_ref().map(|n| n[at / (lines[1] * rows)]);
        // How many keys come before the first query.
        let before = match (past, length) {
            (Some(past), _) => past as i64,
            (None, Some(length)) => length - rows as i64,
            (None, None) => 0,
        };
        let place = before + row;
        let sees = |column: i64| {
            (!causal || column <= place)
                && (left < 0 || column >= place.saturating_sub(left))
                && (right < 0 || column <= place.saturating_add(right))
                && length.is_none_or(|length| column < length)
        };
        line.clear();
        line.extend((0..columns).map(|column| {
            let own = match &numbers {
                Some(_) if column >= width => f64::NEG_INFINITY,
                Some(numbers) => numbers[start * width + column],
                None => 0.0,
            };
            // Added and not put in its place, as ONNX does: a NaN stays one.
            let hidden = !sees(column as i64);
            own + if hidden { f64::NEG_INFINITY } else { 0.0 }
        }));
        if outputs > 2 {
            exact.extend_from_slice(&line);
        }
        seen.push(line.iter().any(|v| *v != f64::NEG_INFINITY));
        if kind == ElementType::Float32 {
            finite(&mut line);
        }
        near.extend_from_slice(&line);
    }
    let made = |sums: Vec<f64>| Array::of_numbers(kind, shape.clone(), &Numbers::Floats(sums));
    let mut out = vec![made(near)?.into(), Array::new(&lines, &seen)?.into()];
    if outputs > 2 {
        out.push(made(exact)?.into());
    }
    Ok(out)
}

/// What a mask adds, in the precision of the scores.
fn numbers(call: &Call, mask: &Array, kind: ElementType) -> Result<Vec<f64>> {
    let given = mask.element_type();
    if given == ElementType::Bool {
        let bias = |seen: bool| if seen { 0.0 } else { f64::NEG_INFINITY };
        return Ok(mask.to_vec::<bool>()?.into_iter().map(bias).collect());
    }
    if !given.is_float() {
        // Among ONNX's types, but its text has no meaning for one.
        return Err(call.unsupported(format!("a mask of {given}")));
    }
    let numbers = if given == kind {
        mask.numbers()?
    } else {
        Array::of_numbers(kind, mask.shape().to_vec(), &mask.numbers()?)?.numbers()?
    };
    match numbers {
        Numbers::Floats(floats) => Ok(floats),
        Numbers::Integers(_) => Err(call.invalid(format!("scores of {kind}"))),
    }
}

/// Puts other numbers in the place of minus infinity, for the same Softmax: 0 where all are, and
/// else the lowest float. Numbers of a mask that are near to that one, as many models have them,
/// must stay larger: half of it is enough to be all that counts next to it.
fn finite(line: &mut [f64]) {
    let lowest = f64::from(f32::MIN);
    let most = line.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for v in line.iter_mut().filter(|v| !v.is_nan()) {
        *v = match most {
            f64::NEG_INFINITY => 0.0,
            most if most > lowest / 2.0 => v.max(lowest),
            most if *v == most => lowest / 2.0,
            _ => lowest,
        };
    }
}
