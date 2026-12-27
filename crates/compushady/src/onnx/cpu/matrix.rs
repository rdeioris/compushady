//! Products of matrices, sums along axes, and normalisations.

use super::{Call, spread, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// The rows of `a` by the columns of `b`: `[rows, inner]` and `[inner, columns]`, at these places.
fn product(
    a: impl Fn(usize, usize) -> f64,
    b: impl Fn(usize, usize) -> f64,
    [rows, inner, columns]: [usize; 3],
) -> Vec<f64> {
    let mut out = vec![0.0; rows * columns];
    for row in 0..rows {
        for i in 0..inner {
            let factor = a(row, i);
            for column in 0..columns {
                out[row * columns + column] += factor * b(i, column);
            }
        }
    }
    out
}

pub(super) fn gemm(call: &Call) -> Result<Vec<Value>> {
    let (a, b) = (call.array(0)?, call.array(1)?);
    let wrong = || call.invalid(format!("inputs of {:?} and {:?}", a.shape(), b.shape()));
    // Since operator set 29 the first input may have any dimensions before its last one or two.
    let rank = a.shape().len();
    if rank == 0 || (rank != 2 && call.node.opset < 29) {
        return Err(wrong());
    }
    let turn_a = rank > 1 && call.int("transA", 0)? != 0;
    let turn_b = call.int("transB", 0)? != 0;
    let (batch, last) = a.shape().split_at(rank.saturating_sub(2));
    let (a0, a1) = if let [a0, a1] = *last {
        (a0, a1)
    } else {
        (1, last[0])
    };
    let &[b0, b1] = b.shape() else {
        return Err(wrong());
    };
    let (rows, inner) = if turn_a { (a1, a0) } else { (a0, a1) };
    let (other, columns) = if turn_b { (b1, b0) } else { (b0, b1) };
    if inner != other {
        return Err(wrong());
    }
    let mut shape = batch.to_vec();
    if rank > 1 {
        shape.push(rows);
    }
    shape.push(columns);
    let total = call.elements(&shape)?;
    let (alpha, beta) = (call.float("alpha", 1.0)?, call.float("beta", 1.0)?);
    if let Numbers::Integers(_) = a.numbers()? {
        return Err(call.unsupported("integers"));
    }
    let (left, right) = (call.floats(0)?, call.floats(1)?);
    let mut out = Vec::with_capacity(total);
    for block in 0..count(batch).unwrap_or(0) {
        let left = &left[block * a0 * a1..][..a0 * a1];
        out.extend(product(
            |r, i| left[if turn_a { i * a1 + r } else { r * a1 + i }],
            |i, c| right[if turn_b { c * b1 + i } else { i * b1 + c }],
            [rows, inner, columns],
        ));
    }
    out.iter_mut().for_each(|v| *v *= alpha);
    if let Some(bias) = call.optional(2)?.filter(|_| beta != 0.0) {
        if call.broadcast(&[bias.shape(), &shape])? != shape {
            return Err(call.invalid(format!("a bias of {:?} for {shape:?}", bias.shape())));
        }
        let added = call.floats(2)?;
        for (v, at) in out.iter_mut().zip(spread(bias.shape(), &shape)) {
            *v += beta * added[at];
        }
    }
    call.result(a, shape, out)
}

pub(super) fn mat_mul(call: &Call) -> Result<Vec<Value>> {
    let (a, b) = (call.array(0)?, call.array(1)?);
    let wrong = || call.invalid(format!("inputs of {:?} and {:?}", a.shape(), b.shape()));
    // One dimension is a row on the left and a column on the right, and goes away again.
    let (row, column) = (a.shape().len() == 1, b.shape().len() == 1);
    let mut left = a.shape().to_vec();
    let mut right = b.shape().to_vec();
    if row {
        left.insert(0, 1);
    }
    if column {
        right.push(1);
    }
    if left.len() < 2 || right.len() < 2 || a.element_type() != b.element_type() {
        return Err(wrong());
    }
    let (batch_a, last_a) = left.split_at(left.len() - 2);
    let (batch_b, last_b) = right.split_at(right.len() - 2);
    let sizes = [last_a[0], last_a[1], last_b[1]];
    if last_a[1] != last_b[0] {
        return Err(wrong());
    }
    let batch = call.broadcast(&[batch_a, batch_b])?;
    let mut shape = batch.clone();
    if !row {
        shape.push(sizes[0]);
    }
    if !column {
        shape.push(sizes[2]);
    }
    let total = call.elements(&shape)?;
    let places = spread(batch_a, &batch)
        .into_iter()
        .zip(spread(batch_b, &batch));
    match (a.numbers()?, b.numbers()?) {
        (Numbers::Floats(x), Numbers::Floats(y)) => {
            let mut out = Vec::with_capacity(total);
            for (i, j) in places {
                let (x, y) = (&x[i * sizes[0] * sizes[1]..], &y[j * sizes[1] * sizes[2]..]);
                out.extend(product(
                    |r, i| x[r * sizes[1] + i],
                    |i, c| y[i * sizes[2] + c],
                    sizes,
                ));
            }
            call.result(a, shape, out)
        }
        (Numbers::Integers(x), Numbers::Integers(y)) => {
            let mut out = Vec::with_capacity(total);
            for (i, j) in places {
                let (x, y) = (&x[i * sizes[0] * sizes[1]..], &y[j * sizes[1] * sizes[2]..]);
                for at in 0..sizes[0] * sizes[2] {
                    let (r, c) = (at / sizes[2], at % sizes[2]);
                    let terms = (0..sizes[1])
                        .map(|i| x[r * sizes[1] + i].wrapping_mul(y[i * sizes[2] + c]));
                    out.push(terms.fold(0i128, i128::wrapping_add));
                }
            }
            Ok(vec![
                Array::of_numbers(a.element_type(), shape, &Numbers::Integers(out))?.into(),
            ])
        }
        _ => Err(wrong()),
    }
}

pub(super) fn softmax(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    // Until operator set 13 it was over all the dimensions from the axis on.
    let old = call.node.opset < 13;
    let axis = call.axis(call.int("axis", if old { 1 } else { -1 })?, shape.len())?;
    call.elements(shape)?;
    let after = if old {
        1
    } else {
        shape[axis + 1..].iter().product()
    };
    let size = if old {
        shape[axis..].iter().product()
    } else {
        shape[axis]
    };
    let mut values = call.floats(0)?;
    if !values.is_empty() {
        for block in values.chunks_mut(size * after) {
            for lane in 0..after {
                let places = || (lane..block.len()).step_by(after);
                let most = places().map(|i| block[i]).fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = places().map(|i| (block[i] - most).exp()).sum();
                for i in (lane..size * after).step_by(after) {
                    block[i] = (block[i] - most).exp() / total;
                }
            }
        }
    }
    call.result(array, shape.to_vec(), values)
}

/// The largest of no integers: the smallest one of the type.
fn lowest(element_type: ElementType) -> i128 {
    match element_type {
        ElementType::Int8 => i8::MIN.into(),
        ElementType::Int16 => i16::MIN.into(),
        ElementType::Int32 => i32::MIN.into(),
        ElementType::Int64 => i64::MIN.into(),
        // The unsigned ones, and false.
        _ => 0,
    }
}

pub(super) fn reduce(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let given = if call.node.opset < 18 {
        call.list("axes")?.map(<[i64]>::to_vec)
    } else {
        call.ints(1)?
    };
    let axes = match given {
        Some(axes) if !axes.is_empty() => call.axes(&axes, rank)?,
        _ if call.int("noop_with_empty_axes", 0)? != 0 => vec![],
        _ => (0..rank).collect(),
    };
    let sizes = |reduced: bool| -> Vec<usize> {
        (0..rank)
            .map(|a| {
                if axes.contains(&a) == reduced {
                    array.shape()[a]
                } else {
                    1
                }
            })
            .collect()
    };
    // Every result walks the elements it is made of, from a first one.
    let steps: Vec<isize> = strides(array.shape())
        .into_iter()
        .map(|s| s as isize)
        .collect();
    let (kept, reduced) = (sizes(false), sizes(true));
    call.elements(&kept)?;
    call.elements(array.shape())?;
    let (firsts, others) = (walk(&kept, 0, &steps), walk(&reduced, 0, &steps));
    let shape = match call.int("keepdims", 1)? {
        0 => (0..rank)
            .filter(|a| !axes.contains(a))
            .map(|a| kept[a])
            .collect(),
        _ => kept,
    };
    let op = call.node.op.as_str();
    match array.numbers()? {
        Numbers::Floats(v) => {
            let made = firsts.iter().map(|first| {
                let elements = others.iter().map(|other| v[first + other]);
                match op {
                    "ReduceMean" => elements.sum::<f64>() / others.len() as f64,
                    "ReduceL2" => elements.map(|v| v * v).sum::<f64>().sqrt(),
                    _ => elements.fold(f64::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() {
                            f64::NAN
                        } else {
                            a.max(b)
                        }
                    }),
                }
            });
            call.result(array, shape, made.collect())
        }
        Numbers::Integers(v) => {
            if others.is_empty() && op == "ReduceMean" {
                return Err(call.invalid("a mean of no integers"));
            }
            let made = firsts.iter().map(|first| {
                let elements = others.iter().map(|other| v[first + other]);
                match op {
                    "ReduceMean" => elements.sum::<i128>() / others.len() as i128,
                    "ReduceL2" => elements
                        .map(|v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt() as i128,
                    _ => elements.max().unwrap_or(lowest(array.element_type())),
                }
            });
            let made = Numbers::Integers(made.collect());
            Ok(vec![
                Array::of_numbers(array.element_type(), shape, &made)?.into(),
            ])
        }
    }
}

pub(super) fn batch_normalization(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    let channels = shape.get(1).copied().unwrap_or(1);
    let after = count(shape.get(2..).unwrap_or_default()).unwrap_or(0);
    call.elements(shape)?;
    let mut statistics = Vec::new();
    for index in 1..5 {
        let given = call.floats(index)?;
        if given.len() != channels {
            return Err(call.invalid(format!(
                "input {index} has {} values for {channels} channels",
                given.len()
            )));
        }
        statistics.push(given);
    }
    let epsilon = call.float("epsilon", 1e-5)?;
    let mut values = call.floats(0)?;
    let channel_of = |i: usize| i / after % channels;
    let training = call.int("training_mode", 0)? != 0;
    // Before operator set 14 it was training that asked for more outputs.
    if call.node.opset < 14 && call.node.outputs.len() > 1 {
        return Err(call.unsupported(format!("training in operator set {}", call.node.opset)));
    }
    let (mut mean, mut variance) = (statistics[2].clone(), statistics[3].clone());
    let mut running = None;
    if training {
        let each = (values.len() / channels.max(1)) as f64;
        mean = vec![0.0; channels];
        variance = vec![0.0; channels];
        for (i, v) in values.iter().enumerate() {
            mean[channel_of(i)] += v / each;
        }
        for (i, v) in values.iter().enumerate() {
            variance[channel_of(i)] += (v - mean[channel_of(i)]).powi(2) / each;
        }
        let momentum = call.float("momentum", 0.9)?;
        let mixed = |old: &[f64], new: &[f64]| -> Vec<f64> {
            old.iter()
                .zip(new)
                .map(|(o, n)| o * momentum + n * (1.0 - momentum))
                .collect()
        };
        running = Some([
            mixed(&statistics[2], &mean),
            mixed(&statistics[3], &variance),
        ]);
    }
    for (i, v) in values.iter_mut().enumerate() {
        let c = channel_of(i);
        *v = (*v - mean[c]) / (variance[c] + epsilon).sqrt() * statistics[0][c] + statistics[1][c];
    }
    let mut outputs = call.result(array, shape.to_vec(), values)?;
    for (index, running) in running.into_iter().flatten().enumerate() {
        outputs.extend(call.result(call.array(3 + index)?, vec![channels], running)?);
    }
    Ok(outputs)
}
