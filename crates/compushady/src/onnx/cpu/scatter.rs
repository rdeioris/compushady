//! Operators that write elements into a copy of a tensor, by index.

use super::index::{elements_at, slices_at};
use super::{Call, strides};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// `data` with the updates in the places of `targets`, one for each. Of several for one place the
/// last stays; ONNX has none.
fn replaced(call: &Call, data: &Array, updates: &Array, targets: &[usize]) -> Result<Array> {
    call.elements(data.shape())?;
    let mut offsets: Vec<usize> = (0..data.len()).collect();
    for (i, target) in targets.iter().enumerate() {
        offsets[*target] = data.len() + i;
    }
    let both = [data, updates];
    let strings = both.iter().filter_map(|a| a.strings()).flatten();
    call.strings_fit(strings)?;
    let bytes = both
        .iter()
        .filter_map(|a| a.bytes())
        .map(|b| b.len() as u64);
    call.bytes_fit(bytes.sum(), data.shape())?;
    let joined = super::data::joined(&both);
    call.take(&joined, data.shape().to_vec(), &offsets, None)
}

/// The mean of a group of floats, given its sum and that of 2^-64 of each: ONNX wants the mean
/// also where the sum does not fit.
fn mean(sum: f64, small: f64, parts: f64) -> f64 {
    match sum.is_finite() {
        true => sum / parts,
        false => small / parts * 2f64.powi(64),
    }
}

/// `data` with each update joined to what is in its place, by `reduction`.
fn reduced(
    call: &Call,
    reduction: &str,
    data: &Array,
    updates: &Array,
    targets: &[usize],
) -> Result<Array> {
    let kind = data.element_type();
    if kind == ElementType::String || (kind == ElementType::Bool && reduction == "mean") {
        return Err(call.invalid(format!("reduction {reduction} of {kind}")));
    }
    let averages = reduction == "mean";
    let total = call.elements(data.shape())?;
    // How many are in each place: the data and its updates.
    let mut parts = vec![1u64; if averages { total } else { 0 }];
    if averages {
        targets.iter().for_each(|target| parts[*target] += 1);
    }
    let made = match (call.numbers(data)?, call.numbers(updates)?) {
        (Numbers::Floats(mut v), Numbers::Floats(updates)) => {
            let nan = |a: f64, b: f64, picked: f64| match a.is_nan() || b.is_nan() {
                true => f64::NAN,
                false => picked,
            };
            let scale = 2f64.powi(-64);
            // For the mean, the sums of 2^-64 of each.
            let mut small: Vec<f64> = match averages {
                true => v.iter().map(|v| v * scale).collect(),
                false => Vec::new(),
            };
            for (target, u) in targets.iter().zip(updates) {
                let a = &mut v[*target];
                *a = match reduction {
                    "add" | "mean" => *a + u,
                    "mul" => *a * u,
                    "max" => nan(*a, u, a.max(u)),
                    _ => nan(*a, u, a.min(u)),
                };
                if averages {
                    small[*target] += u * scale;
                }
            }
            for ((v, small), parts) in v.iter_mut().zip(small).zip(parts) {
                *v = mean(*v, small, parts as f64);
            }
            Numbers::Floats(v)
        }
        (Numbers::Integers(mut v), Numbers::Integers(updates)) => {
            for (target, u) in targets.iter().zip(updates) {
                let a = &mut v[*target];
                *a = match reduction {
                    "add" | "mean" => a.wrapping_add(u),
                    "mul" => a.wrapping_mul(u),
                    "max" => (*a).max(u),
                    _ => (*a).min(u),
                };
            }
            for (v, parts) in v.iter_mut().zip(parts) {
                // Rounded down, also below 0.
                *v = v.div_euclid(parts.into());
            }
            Numbers::Integers(v)
        }
        _ => unreachable!("they are of one type"),
    };
    let made = Array::of_numbers(kind, data.shape().to_vec(), &made)?;
    // Only what was updated: a computation does not keep every bit of a NaN.
    let updated = made.take(vec![targets.len()], targets, None);
    replaced(call, data, &updated, targets)
}

/// The reduction of this node. Operator set 18 added max and min, and 29 the mean.
fn reduction<'a>(call: &Call<'a>) -> Result<&'a str> {
    let reduction = call.text("reduction", "none")?;
    let since = match reduction {
        "none" | "add" | "mul" => 16,
        "max" | "min" => 18,
        "mean" => 29,
        other => return Err(call.invalid(format!("unknown reduction {other:?}"))),
    };
    if reduction != "none" && call.node.opset < since {
        return Err(call.invalid(format!("reduction {reduction} is of operator set {since}")));
    }
    Ok(reduction)
}

fn scattered(call: &Call, targets: &[usize]) -> Result<Vec<Value>> {
    let (data, updates) = (call.array(0)?, call.array(2)?);
    if data.element_type() != updates.element_type() {
        return Err(call.invalid(format!(
            "updates of {} for data of {}",
            updates.element_type(),
            data.element_type()
        )));
    }
    let made = match reduction(call)? {
        "none" => replaced(call, data, updates, targets)?,
        reduction => reduced(call, reduction, data, updates, targets)?,
    };
    Ok(vec![made.into()])
}

/// ScatterElements, and Scatter as it was called before operator set 11.
pub(super) fn scatter_elements(call: &Call) -> Result<Vec<Value>> {
    if call.node.op == "Scatter" && call.node.opset >= 11 {
        return Err(call.invalid("Scatter is ScatterElements from operator set 11 on"));
    }
    let (data, updates) = (call.array(0)?, call.array(2)?);
    let axis = call.axis(call.int("axis", 0)?, data.shape().len())?;
    if call.array(1)?.shape() != updates.shape() {
        return Err(call.invalid(format!(
            "indices of {:?} for updates of {:?}",
            call.array(1)?.shape(),
            updates.shape()
        )));
    }
    let targets = elements_at(call, data, axis)?;
    scattered(call, &targets)
}

pub(super) fn scatter_nd(call: &Call) -> Result<Vec<Value>> {
    let (data, indices, updates) = (call.array(0)?, call.array(1)?, call.array(2)?);
    let (shape, at) = (data.shape(), indices.shape());
    let wrong = || {
        call.invalid(format!(
            "indices of {at:?} and updates of {:?} for data of {shape:?}",
            updates.shape()
        ))
    };
    let k = *at.last().ok_or_else(wrong)?;
    if shape.is_empty() || k > shape.len() {
        return Err(wrong());
    }
    if updates.shape() != [&at[..at.len() - 1], &shape[k..]].concat() {
        return Err(wrong());
    }
    let mut starts = slices_at(call, shape, 0, k)?;
    let total = call.elements(updates.shape())?;
    let mut targets = Vec::with_capacity(total);
    if total > 0 {
        let after: usize = shape[k..].iter().product();
        if k == 0 {
            // Each tuple of nothing is the whole tensor.
            starts = vec![0; total / after];
        }
        for start in starts {
            targets.extend(start..start + after);
        }
    }
    scattered(call, &targets)
}

/// Writes a part of a cache, for each batch from its own place on.
pub(super) fn tensor_scatter(call: &Call) -> Result<Vec<Value>> {
    let (data, updates) = (call.array(0)?, call.array(1)?);
    let shape = data.shape();
    let axis = call.axis(call.int("axis", -2)?, shape.len())?;
    if axis == 0 {
        return Err(call.invalid("axis 0 is that of the batches"));
    }
    let circular = match call.text("mode", "linear")? {
        "linear" => false,
        "circular" => true,
        other => return Err(call.invalid(format!("unknown mode {other:?}"))),
    };
    let fits = updates.shape().len() == shape.len()
        && (0..shape.len()).all(|a| match a == axis {
            true => updates.shape()[a] <= shape[a],
            false => updates.shape()[a] == shape[a],
        });
    if !fits || updates.element_type() != data.element_type() {
        return Err(call.invalid(format!(
            "an update of {} {:?} for {} {shape:?}",
            updates.element_type(),
            updates.shape(),
            data.element_type()
        )));
    }
    let (size, part) = (shape[axis], updates.shape()[axis]);
    let starts = match call.optional(2)? {
        Some(starts) if starts.shape() != [shape[0]] => {
            return Err(call.invalid(format!("write_indices of {:?}", starts.shape())));
        }
        _ => call.ints(2)?,
    };
    if let Some(starts) = &starts
        && !circular
        && let Some(at) = starts
            .iter()
            .find(|at| !(0..=(size - part) as i64).contains(*at))
    {
        return Err(call.invalid(format!("{part} elements from {at} on, of {size}")));
    }
    let total = call.elements(updates.shape())?;
    let mut targets = Vec::with_capacity(total);
    if total > 0 {
        let after = strides(shape)[axis];
        let before = count(&shape[..axis]).expect("the data has elements");
        let each = before / shape[0];
        for row in 0..before {
            let start = starts.as_ref().map_or(0, |starts| starts[row / each]);
            // Once around for a start anywhere.
            let start = start.rem_euclid(size as i64) as usize;
            for i in 0..part {
                let at = (row * size + (start + i) % size) * after;
                targets.extend(at..at + after);
            }
        }
    }
    Ok(vec![replaced(call, data, updates, &targets)?.into()])
}
