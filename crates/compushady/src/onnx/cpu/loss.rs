//! What a model is trained with: how far its scores are from the right classes.

use super::super::ElementType;
use super::super::value::{Array, Numbers, Value};
use super::Call;
use crate::Result;

enum Reduction {
    None,
    Sum,
    Mean,
}

/// NegativeLogLikelihoodLoss, and SoftmaxCrossEntropyLoss, which is the same of a LogSoftmax.
pub(super) fn loss(call: &Call) -> Result<Vec<Value>> {
    let scores = call.array(0)?;
    let labels = call.array(1)?;
    let shape = scores.shape();
    let [batch, classes, ref rest @ ..] = *shape else {
        return Err(call.invalid(format!("scores of {shape:?}")));
    };
    let places: Vec<usize> = [&[batch], rest].concat();
    if labels.shape() != places {
        let labels = labels.shape();
        return Err(call.invalid(format!("labels of {labels:?} for scores of {shape:?}")));
    }
    call.same_type(scores, &[call.optional(2)?])?;
    let reduction = match call.text("reduction", "mean")? {
        "none" => Reduction::None,
        "sum" => Reduction::Sum,
        "mean" => Reduction::Mean,
        other => return Err(call.invalid(format!("reduction {other:?}"))),
    };
    let ignored = call.attribute("ignore_index", super::proto::AttributeType::Int)?;
    let ignored = ignored.map(|a| a.int);
    call.elements(shape)?;
    let count = call.elements(&places)?;
    let mut values = call.floats(0)?;
    // How far apart two classes of a place are.
    let after: usize = if count == 0 { 0 } else { rest.iter().product() };
    let is_softmax = call.node.op == "SoftmaxCrossEntropyLoss";
    if is_softmax && !values.is_empty() {
        for block in values.chunks_mut(classes * after) {
            super::matrix::log_softmax(block, after);
        }
    }
    let weights = match call.optional(2)? {
        Some(weights) if weights.shape() != [classes] => {
            let weights = weights.shape();
            return Err(call.invalid(format!("weights of {weights:?} for {classes} classes")));
        }
        Some(_) => Some(call.floats(2)?),
        None => None,
    };
    let labels = call.ints(1)?.expect("read above");
    let mut losses = Vec::with_capacity(count);
    let (mut sum, mut total) = (0.0, 0.0);
    for (at, label) in labels.into_iter().enumerate() {
        if Some(label) == ignored {
            losses.push(0.0);
            continue;
        }
        let class = usize::try_from(label).ok().filter(|class| *class < classes);
        let class = class.ok_or_else(|| call.invalid(format!("class {label} of {classes}")))?;
        let weight = weights.as_ref().map_or(1.0, |w| w[class]);
        let value = values[(at / after * classes + class) * after + at % after];
        let loss = -value * weight;
        losses.push(loss);
        sum += loss;
        total += weight;
    }
    let mut made = match reduction {
        Reduction::None => call.result(scores, places, losses)?,
        Reduction::Sum => call.result(scores, vec![], vec![sum])?,
        Reduction::Mean => call.result(scores, vec![], vec![sum / total])?,
    };
    if is_softmax && call.node.outputs.len() > 1 {
        made.extend(call.result(scores, shape.to_vec(), values)?);
    }
    Ok(made)
}

/// HannWindow, HammingWindow and BlackmanWindow.
pub(super) fn window(call: &Call) -> Result<Vec<Value>> {
    let given = call.array(0)?.element_type();
    if !matches!(given, ElementType::Int32 | ElementType::Int64) {
        return Err(call.invalid(format!("a size of {given}")));
    }
    let size = call.single(0)?.expect("read above");
    // Hamming's is given by attributes since operator set 29.
    let own = call.node.op == "HammingWindow" && call.node.opset >= 29;
    let [a, b, c] = match call.node.op.as_str() {
        "HannWindow" => [0.5, 0.5, 0.0],
        "HammingWindow" if own => [call.float("alpha", 0.54)?, call.float("beta", 0.46)?, 0.0],
        "HammingWindow" => [25.0 / 46.0, 21.0 / 46.0, 0.0],
        _ => [0.42, 0.5, 0.08],
    };
    // A whole number, and none that an f64 rounds has room.
    if size < 0.0 {
        return Err(call.invalid(format!("a window of {size}")));
    }
    let length = call.elements(&[size as usize])?;
    let periodic = call.flag("periodic", true)?;
    let period = if periodic {
        length
    } else {
        length.saturating_sub(1)
    };
    let value = |n: usize| {
        // 0 by 0 for a symmetric window of one element: a NaN, as ONNX's own form of it has.
        let turn = std::f64::consts::TAU * n as f64 / period as f64;
        a - b * turn.cos() + c * (2.0 * turn).cos()
    };
    let to = call.int("output_datatype", 1)?;
    let kind = ElementType::from_onnx(i32::try_from(to).unwrap_or(0));
    if matches!(
        kind,
        ElementType::Bool | ElementType::String | ElementType::Other(_)
    ) {
        return Err(call.invalid(format!("output_datatype {to}")));
    }
    // An integer is cut from a 32-bit float, as in ONNX's own form: in 64 bits the 1 in the middle
    // of a window may be a little less.
    let floats = (0..length).map(value);
    let floats = Numbers::Floats(match kind.is_float() {
        true => floats.collect(),
        false => floats.map(|v| f64::from(v as f32)).collect(),
    });
    Ok(vec![Array::of_numbers(kind, vec![length], &floats)?.into()])
}

/// The places in the input that a GridSample reads for each place of its output.
pub(super) fn affine_grid(call: &Call) -> Result<Vec<Value>> {
    let theta = call.array(0)?;
    let size = call.dimensions(1)?;
    let size = size.ok_or_else(|| call.invalid("no size"))?;
    let sizes: Option<Vec<usize>> = size.iter().map(|d| usize::try_from(*d).ok()).collect();
    let sizes = sizes.filter(|s| matches!(s.len(), 4 | 5));
    let sizes = sizes.ok_or_else(|| call.invalid(format!("a size of {size:?}")))?;
    let (batch, plane) = (sizes[0], &sizes[2..]);
    let rank = plane.len();
    if theta.shape() != [batch, rank, rank + 1] {
        let theta = theta.shape();
        return Err(call.invalid(format!("theta of {theta:?} for a size of {size:?}")));
    }
    let corners = call.flag("align_corners", false)?;
    let shape = [&[batch], plane, &[rank]].concat();
    let count = call.elements(&shape)?;
    let theta_values = call.floats(0)?;
    let mut out = Vec::with_capacity(count);
    if count > 0 {
        let steps = super::strides(plane);
        let place = |at: usize, size: usize| match corners {
            // The start, where there is one place alone: as the depth in ONNX's own form.
            true if size == 1 => -1.0,
            true => 2.0 * at as f64 / (size - 1) as f64 - 1.0,
            false => (2.0 * at as f64 + 1.0) / size as f64 - 1.0,
        };
        for matrix in theta_values.chunks(rank * (rank + 1)) {
            for at in 0..plane.iter().product() {
                // x first, which is the last dimension.
                let from: Vec<f64> = (0..rank)
                    .rev()
                    .map(|axis| place(at / steps[axis] % plane[axis], plane[axis]))
                    .collect();
                for row in matrix.chunks(rank + 1) {
                    let turned: f64 = row.iter().zip(&from).map(|(m, x)| m * x).sum();
                    out.push(turned + row[rank]);
                }
            }
        }
    }
    call.result(theta, shape, out)
}
