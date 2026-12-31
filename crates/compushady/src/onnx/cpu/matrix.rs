//! Products of matrices, and normalisations.

use super::{Call, Room, nothing, spread};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// The rows of `a` by the columns of `b`: `[rows, inner]` and `[inner, columns]`, at these places.
fn product(
    a: impl Fn(usize, usize) -> f64,
    b: impl Fn(usize, usize) -> f64,
    [rows, inner, columns]: [usize; 3],
    room: &Room,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0; rows * columns];
    for part in room.rounds(rows, inner.saturating_mul(columns)) {
        for row in part? {
            for i in 0..inner {
                let factor = a(row, i);
                for column in 0..columns {
                    out[row * columns + column] += factor * b(i, column);
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn gemm(call: &Call) -> Result<Vec<Value>> {
    let (a, b) = (call.array(0)?, call.array(1)?);
    let bias = call.optional(2)?;
    let kind = a.element_type();
    for other in [Some(a), Some(b), bias].into_iter().flatten() {
        call.numeric(&[other])?;
        if other.element_type() != kind {
            return Err(call.invalid(format!("inputs of {kind} and {}", other.element_type())));
        }
    }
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
    if matches!(
        kind,
        ElementType::Int32 | ElementType::Int64 | ElementType::Uint32 | ElementType::Uint64
    ) {
        return Err(call.unsupported("integers"));
    }
    if let Some(bias) = bias
        && call.broadcast(&[bias.shape(), &shape])? != shape
    {
        return Err(call.invalid(format!("a bias of {:?} for {shape:?}", bias.shape())));
    }
    let (left, right) = (call.floats(0)?, call.floats(1)?);
    let mut out = Vec::with_capacity(total);
    // A result of no elements can have any number of blocks of nothing.
    let blocks = if total == 0 { Some(0) } else { count(batch) };
    for block in 0..blocks.unwrap_or(0) {
        let left = &left[block * a0 * a1..][..a0 * a1];
        out.extend(product(
            |r, i| left[if turn_a { i * a1 + r } else { r * a1 + i }],
            |i, c| right[if turn_b { c * b1 + i } else { i * b1 + c }],
            [rows, inner, columns],
            call.room,
        )?);
    }
    out.iter_mut().for_each(|v| *v *= alpha);
    if let Some(bias) = bias.filter(|_| beta != 0.0) {
        let added = call.floats(2)?;
        for (v, at) in out.iter_mut().zip(spread(bias.shape(), &shape)) {
            *v += beta * added[at];
        }
    }
    call.result(a, shape, out)
}

pub(super) fn mat_mul(call: &Call) -> Result<Vec<Value>> {
    let (a, b) = (call.array(0)?, call.array(1)?);
    call.numeric(&[a, b])?;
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
    // A result of no elements can have any number of batches and rows: they are not walked.
    if total == 0 {
        return Ok(vec![nothing(a.element_type(), shape)?]);
    }
    let places = spread(batch_a, &batch)
        .into_iter()
        .zip(spread(batch_b, &batch));
    match (call.numbers(a)?, call.numbers(b)?) {
        (Numbers::Floats(x), Numbers::Floats(y)) => {
            let mut out = Vec::with_capacity(total);
            for (i, j) in places {
                let (x, y) = (&x[i * sizes[0] * sizes[1]..], &y[j * sizes[1] * sizes[2]..]);
                out.extend(product(
                    |r, i| x[r * sizes[1] + i],
                    |i, c| y[i * sizes[2] + c],
                    sizes,
                    call.room,
                )?);
            }
            call.result(a, shape, out)
        }
        (Numbers::Integers(x), Numbers::Integers(y)) => {
            let mut out = Vec::with_capacity(total);
            for (i, j) in places {
                let (x, y) = (&x[i * sizes[0] * sizes[1]..], &y[j * sizes[1] * sizes[2]..]);
                for at in 0..sizes[0] * sizes[2] {
                    call.room.work(sizes[1])?;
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

/// LogSoftmax of the lines of a block, whose elements are `after` apart.
pub(super) fn log_softmax(block: &mut [f64], after: usize) {
    for lane in 0..after {
        let places = || (lane..block.len()).step_by(after);
        let most = places().map(|i| block[i]).fold(f64::NEG_INFINITY, f64::max);
        // The largest itself left out: a sum of 1 and what is far less than it is 1.
        let largest = places().find(|i| block[*i] == most);
        let rest = places().filter(|i| Some(*i) != largest);
        let rest: f64 = rest.map(|i| (block[i] - most).exp()).sum();
        // With an infinite largest the sum of Softmax is NaN, and so is the line.
        let sum = if most.is_finite() {
            rest.ln_1p()
        } else {
            f64::NAN
        };
        for i in (lane..block.len()).step_by(after) {
            block[i] = block[i] - most - sum;
        }
    }
}

/// LpNormalization: each line along an axis divided by its norm, one of zeros left as it is.
pub(super) fn lp_normalization(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    let axis = call.axis(call.int("axis", -1)?, shape.len())?;
    let squares = match call.int("p", 2)? {
        1 => false,
        2 => true,
        other => return Err(call.invalid(format!("p {other}, not 1 or 2"))),
    };
    let lines = super::reduce::lines(call, shape, axis)?;
    let mut values = call.floats(0)?;
    for first in lines.firsts {
        let places = || (0..lines.length).map(|i| first + i * lines.step);
        // By the largest first: its square may be too large, or too small, for an f64.
        let most = places().map(|i| values[i].abs()).fold(0.0, f64::max);
        let norm = match squares {
            true if most > 0.0 && most.is_finite() => {
                let sum: f64 = places().map(|i| (values[i] / most).powi(2)).sum();
                sum.sqrt() * most
            }
            true => places().map(|i| values[i] * values[i]).sum::<f64>().sqrt(),
            false => places().map(|i| values[i].abs()).sum(),
        };
        for i in (0..lines.length).map(|i| first + i * lines.step) {
            values[i] = if norm == 0.0 { 0.0 } else { values[i] / norm };
        }
    }
    call.result(array, shape.to_vec(), values)
}

/// LRN: each element divided by a power of the sum of squares in the channels around its own.
pub(super) fn local_response(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let shape = array.shape();
    if shape.len() < 2 {
        return Err(call.invalid(format!("an input of {shape:?}")));
    }
    let given = call.int("size", 0)?;
    let size = usize::try_from(given).ok().filter(|size| *size > 0);
    let size = size.ok_or_else(|| call.invalid(format!("size {given}")))?;
    let (alpha, beta) = (call.float("alpha", 1e-4)?, call.float("beta", 0.75)?);
    let bias = call.float("bias", 1.0)?;
    let lines = super::reduce::lines(call, shape, 1)?;
    let count = call.elements(shape)?;
    let values = call.floats(0)?;
    let mut out = vec![0.0; count];
    let (before, after) = ((size - 1) / 2, size - 1 - (size - 1) / 2);
    for first in lines.firsts {
        for channels in call.room.rounds(lines.length, size.min(lines.length)) {
            for channel in channels? {
                let end = channel.saturating_add(after).min(lines.length - 1);
                let near = channel.saturating_sub(before)..=end;
                let sum: f64 = near.map(|c| values[first + c * lines.step].powi(2)).sum();
                let at = first + channel * lines.step;
                out[at] = values[at] / (bias + alpha / size as f64 * sum).powf(beta);
            }
        }
    }
    call.result(array, shape.to_vec(), out)
}

/// Softmax, LogSoftmax and Hardmax.
pub(super) fn softmax(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    let (op, shape) = (call.node.op.as_str(), array.shape());
    // Until operator set 13 it was over all the dimensions from the axis on.
    let old = call.node.opset < 13;
    let axis = call.axis(call.int("axis", if old { 1 } else { -1 })?, shape.len())?;
    call.elements(shape)?;
    let mut values = call.floats(0)?;
    // The sizes of an empty tensor need not have products that fit.
    if !values.is_empty() {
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
        for block in values.chunks_mut(size * after) {
            if op == "LogSoftmax" {
                log_softmax(block, after);
                continue;
            }
            for lane in 0..after {
                let places = || (lane..size * after).step_by(after);
                if op == "Hardmax" {
                    // The first of the largest; a NaN is larger than any number.
                    let largest = places().fold(lane, |best, i| {
                        match block[i] > block[best] || block[i].is_nan() && !block[best].is_nan() {
                            true => i,
                            false => best,
                        }
                    });
                    places().for_each(|i| block[i] = if i == largest { 1.0 } else { 0.0 });
                    continue;
                }
                let most = places().map(|i| block[i]).fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = places().map(|i| (block[i] - most).exp()).sum();
                places().for_each(|i| block[i] = (block[i] - most).exp() / total);
            }
        }
    }
    call.result(array, shape.to_vec(), values)
}

/// The determinants of the matrices in the last two dimensions, by elimination.
pub(super) fn det(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let [ref batch @ .., rows, columns] = *array.shape() else {
        return Err(call.invalid(format!("an input of {:?}", array.shape())));
    };
    if rows != columns {
        return Err(call.invalid(format!("matrices of {rows} by {columns}")));
    }
    call.numeric(&[array])?;
    let total = call.elements(batch)?;
    let mut v = call.floats(0)?;
    let n = rows;
    let one = |m: &mut [f64]| -> Result<f64> {
        // Also where the elimination would stop before it.
        if m.iter().any(|v| v.is_nan()) {
            return Ok(f64::NAN);
        }
        let mut made = 1.0;
        for i in 0..n {
            // The first of the largest from here down; a NaN, made of infinities, is larger still.
            let size = |row: &usize| m[row * n + i].abs();
            let rows = (i..n).rev();
            let best = rows.max_by(|a, b| size(a).total_cmp(&size(b)));
            let best = best.expect("at least one row");
            if best != i {
                (i..n).for_each(|k| m.swap(i * n + k, best * n + k));
                made = -made;
            }
            let pivot = m[i * n + i];
            // On the way it may leave the range of an f64, as numpy's does.
            made *= pivot;
            if pivot == 0.0 {
                return Ok(made);
            }
            for row in i + 1..n {
                call.room.work(n - i)?;
                let by = m[row * n + i] / pivot;
                (i..n).for_each(|k| m[row * n + k] -= by * m[i * n + k]);
            }
        }
        Ok(made)
    };
    // Without elements there are no matrices, or the determinant of each is 1.
    let made = match v.is_empty() {
        true => vec![1.0; total],
        false => v.chunks_mut(n * n).map(one).collect::<Result<_>>()?,
    };
    call.result(array, batch.to_vec(), made)
}

pub(super) fn batch_normalization(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    let shape = array.shape();
    if shape.is_empty() {
        return Err(call.invalid("a scalar"));
    }
    // Before operator set 9 there could be statistics for each element of a sample.
    if call.node.opset < 9 && !call.flag("spatial", true)? {
        return Err(call.unsupported("spatial = 0"));
    }
    let channels = shape.get(1).copied().unwrap_or(1);
    let after = count(shape.get(2..).unwrap_or_default()).unwrap_or(0);
    call.elements(shape)?;
    // One type for all until operator set 14. Then the running statistics have their own, and
    // from 15 on scale and bias need not have the one of X.
    let kind = |index| call.array(index).map(Array::element_type);
    let (scaled, running) = match call.node.opset {
        ..14 => (kind(0)?, kind(0)?),
        14 => (kind(0)?, kind(3)?),
        _ => (kind(1)?, kind(3)?),
    };
    for (index, wanted) in [(1, scaled), (2, scaled), (3, running), (4, running)] {
        let found = kind(index)?;
        if found != wanted {
            return Err(call.invalid(format!("input {index} is of {found}, needs {wanted}")));
        }
    }
    let mut statistics = Vec::new();
    for index in 1..5 {
        let statistic = call.array(index)?;
        call.numeric(&[statistic])?;
        let found = statistic.shape();
        if found != [channels] {
            return Err(call.invalid(format!(
                "input {index} is {found:?} for {channels} channels"
            )));
        }
        let given = call.floats(index)?;
        statistics.push(given);
    }
    let epsilon = call.float("epsilon", 1e-5)?;
    let mut values = call.floats(0)?;
    let channel_of = |i: usize| i / after % channels;
    // Before operator set 14 it was training that asked for more outputs.
    let more = call.node.outputs.iter().skip(1).any(|o| !o.is_empty());
    let training = match call.node.opset {
        ..14 if more => {
            return Err(call.unsupported(format!("training in operator set {}", call.node.opset)));
        }
        ..14 => false,
        _ => match call.flag("training_mode", false)? {
            false if more => return Err(call.invalid("statistics without training_mode")),
            training => training,
        },
    };
    let (mut mean, mut variance) = (statistics[2].clone(), statistics[3].clone());
    let mut running = None;
    if training {
        // 0 elements give a NaN, as the mean of none does.
        let each = (values.len() / channels.max(1)) as f64;
        mean = vec![0.0; channels];
        variance = vec![0.0; channels];
        for (i, v) in values.iter().enumerate() {
            mean[channel_of(i)] += v;
        }
        mean.iter_mut().for_each(|m| *m /= each);
        for (i, v) in values.iter().enumerate() {
            variance[channel_of(i)] += (v - mean[channel_of(i)]).powi(2);
        }
        variance.iter_mut().for_each(|v| *v /= each);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::cpu::tests::{
        made, needs_room, refused, run, run_in, texts, wrong, wrong_for,
    };
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::value::Scalar;
    use crate::onnx::{Model, Runner, RunnerOptions};

    const HUGE: usize = 1 << (usize::BITS - 2);

    fn value<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
        Array::new(shape, elements).unwrap().into()
    }

    fn empty(shape: &[usize]) -> Value {
        value::<f32>(shape, &[])
    }

    #[test]
    fn gemm_takes_more_dimensions_from_operator_set_29() {
        let a = value(&[2, 1, 2], &[1.0f32, 2.0, 3.0, 4.0]);
        let b = value(&[2, 1], &[1.0f32, 10.0]);
        let inputs = [a, b.clone()];
        assert_eq!(
            made::<f32>(29, "Gemm", &inputs, &[]),
            (vec![2, 1, 1], vec![21.0, 43.0])
        );
        wrong(28, "Gemm", &inputs, &[]);
        let row = [value(&[2], &[1.0f32, 2.0]), b];
        assert_eq!(made::<f32>(29, "Gemm", &row, &[]), (vec![1], vec![21.0]));
        wrong(13, "Gemm", &row, &[]);
    }

    #[test]
    fn a_beta_of_0_leaves_the_bias_out() {
        let one = value(&[1, 1], &[2.0f32]);
        let bias = value(&[1], &[f32::NAN]);
        let inputs = [one.clone(), one.clone(), bias];
        let none = [Attr::Float("beta", 0.0)];
        assert_eq!(made::<f32>(13, "Gemm", &inputs, &none).1, [4.0]);
        assert!(made::<f32>(13, "Gemm", &inputs, &[]).1[0].is_nan());
        // It still has to be one that fits.
        let odd = value(&[2], &[0.0f32, 0.0]);
        wrong(13, "Gemm", &[one.clone(), one, odd], &none);
    }

    #[test]
    fn gemm_refuses_other_types() {
        let float = value(&[1, 1], &[1.0f32]);
        let double = value(&[1, 1], &[1.0f64]);
        let bool = value(&[1, 1], &[true]);
        let int = value(&[1, 1], &[1i64]);
        wrong(13, "Gemm", &[bool.clone(), bool], &[]);
        wrong(13, "Gemm", &[texts(&[1, 1]), texts(&[1, 1])], &[]);
        wrong(13, "Gemm", &[float.clone(), double.clone()], &[]);
        wrong(13, "Gemm", &[float.clone(), float.clone(), double], &[]);
        refused(13, "Gemm", &[int.clone(), int], &[]);
    }

    #[test]
    fn gemm_of_nothing() {
        let inputs = [empty(&[HUGE, 0]), empty(&[0, 0])];
        assert_eq!(made::<f32>(13, "Gemm", &inputs, &[]).0, [HUGE, 0]);
        let inputs = [empty(&[HUGE, 0, 0]), empty(&[0, 0])];
        assert_eq!(made::<f32>(29, "Gemm", &inputs, &[]).0, [HUGE, 0, 0]);
        let inputs = [empty(&[2, 0]), empty(&[0, 2])];
        assert_eq!(made::<f32>(13, "Gemm", &inputs, &[]).1, [0.0; 4]);
    }

    #[test]
    fn mat_mul_drops_the_dimension_it_adds() {
        let v = value(&[2], &[1.0f32, 2.0]);
        let m = value(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
        let both = |a: &Value, b: &Value| made::<f32>(13, "MatMul", &[a.clone(), b.clone()], &[]);
        assert_eq!(both(&v, &v), (vec![], vec![5.0]));
        assert_eq!(both(&v, &m), (vec![2], vec![7.0, 10.0]));
        assert_eq!(both(&m, &v), (vec![2], vec![5.0, 11.0]));
        let scalar = value(&[], &[1.0f32]);
        wrong(13, "MatMul", &[scalar, v], &[]);
    }

    #[test]
    fn mat_mul_broadcasts_batches_and_wraps_integers() {
        let a = value(&[2, 1, 1, 1], &[1i32 << 30, 2]);
        let b = value(&[3, 1, 1], &[3i32, 1, 0]);
        let (shape, product) = made::<i32>(13, "MatMul", &[a.clone(), b], &[]);
        assert_eq!(shape, [2, 3, 1, 1]);
        assert_eq!(product, [-(1 << 30), 1 << 30, 0, 6, 2, 0]);
        wrong(13, "MatMul", &[a, value(&[1, 1], &[1i64])], &[]);
        let bool = value(&[1], &[true]);
        wrong(13, "MatMul", &[bool.clone(), bool], &[]);
        wrong(13, "MatMul", &[texts(&[1]), texts(&[1])], &[]);
    }

    #[test]
    fn mat_mul_of_nothing() {
        let inputs = [empty(&[2, 0]), empty(&[0, 2])];
        assert_eq!(made::<f32>(13, "MatMul", &inputs, &[]).1, [0.0; 4]);
        let ints = value::<i64>(&[0], &[]);
        let inputs = [ints.clone(), ints];
        assert_eq!(made::<i64>(13, "MatMul", &inputs, &[]), (vec![], vec![0]));
        // Batches and rows that hold nothing are not walked.
        let inputs = [empty(&[HUGE, 0, 0]), empty(&[0, 0])];
        assert_eq!(made::<f32>(13, "MatMul", &inputs, &[]).0, [HUGE, 0, 0]);
        let inputs = [empty(&[HUGE, 0]), empty(&[0, 0])];
        assert_eq!(made::<f32>(13, "MatMul", &inputs, &[]).0, [HUGE, 0]);
    }

    #[test]
    fn softmax_joins_the_dimensions_before_operator_set_13() {
        let zeros = value(&[2, 2, 2], &[0.0f32; 8]);
        let of = |opset, attributes: &[Attr]| {
            made::<f32>(opset, "Softmax", std::slice::from_ref(&zeros), attributes).1[0]
        };
        // Axis 1 and all after it before, the last one now.
        assert_eq!(of(11, &[]), 0.25);
        assert_eq!(of(13, &[]), 0.5);
        assert_eq!(of(11, &[Attr::Int("axis", 0)]), 0.125);
        assert_eq!(of(13, &[Attr::Int("axis", 1)]), 0.5);
        wrong(11, "Softmax", &[value(&[1], &[0.0f32])], &[]);
    }

    #[test]
    fn softmax_of_large_and_of_no_numbers() {
        let large = value(&[2], &[1000.0f32, 1000.0]);
        assert_eq!(made::<f32>(13, "Softmax", &[large], &[]).1, [0.5, 0.5]);
        for opset in [11, 13] {
            let inputs = [empty(&[0, HUGE, HUGE])];
            let zero = [Attr::Int("axis", 0)];
            assert_eq!(
                made::<f32>(opset, "Softmax", &inputs, &zero).0,
                [0, HUGE, HUGE]
            );
        }
        wrong(13, "Softmax", &[value(&[1], &[1i32])], &[]);
        wrong(13, "Softmax", &[texts(&[1])], &[]);
    }

    /// The determinants of matrices of these elements.
    fn det(shape: &[usize], elements: &[f64]) -> Vec<f64> {
        let (made, found) = made(11, "Det", &[value(shape, elements)], &[]);
        assert_eq!(made, shape[..shape.len() - 2]);
        found
    }

    #[test]
    fn det_of_each_matrix() {
        assert_eq!(det(&[1, 1], &[-3.0]), [-3.0]);
        assert_eq!(det(&[2, 2], &[2.0, 1.0, 4.0, 5.0]), [6.0]);
        // Triangles: the product of the diagonal.
        let x = [2.0, 7.0, 1.0, 0.0, 3.0, 5.0, 0.0, 0.0, 4.0];
        assert_eq!(det(&[3, 3], &x), [24.0]);
        let two = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 4.0];
        assert_eq!(det(&[2, 2, 2], &two), [1.0, 8.0]);
        assert_eq!(det(&[2, 1, 2, 2], &two), [1.0, 8.0]);
        let halves = value(&[1, 1], &[0.5f32]);
        assert_eq!(made(11, "Det", &[halves], &[]), (vec![], vec![0.5f32]));
    }

    #[test]
    fn det_of_no_elements_is_1() {
        assert_eq!(det(&[0, 0], &[]), [1.0]);
        assert_eq!(det(&[3, 0, 0], &[]), [1.0; 3]);
        // No matrices, however large they are.
        assert_eq!(det(&[0, 2, 2], &[]), [0.0; 0]);
        assert_eq!(det(&[0, HUGE, HUGE], &[]), [0.0; 0]);
    }

    #[test]
    fn det_of_a_singular_matrix_is_0() {
        assert_eq!(det(&[2, 2], &[1.0, 2.0, 2.0, 4.0]), [0.0]);
        assert_eq!(det(&[2, 2], &[0.0, 1.0, 0.0, 2.0]), [0.0]);
        assert_eq!(det(&[3, 3], &[0.0; 9]), [0.0]);
    }

    #[test]
    fn det_changes_its_sign_with_a_swap() {
        assert_eq!(det(&[2, 2], &[0.0, 1.0, 1.0, 0.0]), [-1.0]);
        let once = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(det(&[3, 3], &once), [-1.0]);
        let twice = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        assert_eq!(det(&[3, 3], &twice), [1.0]);
    }

    #[test]
    fn det_of_a_nan_is_a_nan() {
        for n in 1..4 {
            for fill in [0.0, 1.0] {
                for at in 0..n * n {
                    let mut x = vec![fill; n * n];
                    x[at] = f64::NAN;
                    let found = det(&[n, n], &x);
                    assert!(found[0].is_nan(), "{x:?}: {found:?}");
                }
            }
        }
        // Not that of the matrix next to it.
        assert_eq!(det(&[2, 1, 1], &[f64::NAN, 2.0])[1], 2.0);
    }

    #[test]
    fn det_refuses_what_has_none() {
        for shape in [&[][..], &[1], &[2, 3], &[3, 2], &[1, 0]] {
            wrong(
                11,
                "Det",
                &[value(shape, &vec![1f32; shape.iter().product()])],
                &[],
            );
        }
        wrong(11, "Det", &[value(&[1, 1], &[1i32])], &[]);
        wrong(11, "Det", &[value(&[1, 1], &[true])], &[]);
        wrong(11, "Det", &[texts(&[1, 1])], &[]);
    }

    #[test]
    fn det_needs_room() {
        needs_room(7_000, 11, "Det", &[value(&[1, 30, 30], &[1f32; 900])], &[]);
        // The matrices have no elements, the determinants do.
        needs_room(10_000, 11, "Det", &[empty(&[1000, 0, 0])], &[]);
    }

    /// x of two channels, scale, bias, mean and variance.
    fn normalized(x: &[f32]) -> [Value; 5] {
        let two = |v: [f32; 2]| value(&[2], &v);
        [
            value(&[x.len() / 2, 2], x),
            two([1.0, 1.0]),
            two([0.0, 0.0]),
            two([10.0, 20.0]),
            two([4.0, 4.0]),
        ]
    }

    #[test]
    fn batch_normalization_in_training() {
        let inputs = normalized(&[1.0, 2.0, 3.0, 6.0]);
        let attributes = [
            Attr::Int("training_mode", 1),
            Attr::Float("momentum", 0.5),
            Attr::Float("epsilon", 0.0),
        ];
        let made = run_in(1 << 20, 14, "BatchNormalization", &inputs, &attributes, 3).unwrap();
        let of = |i: usize| made[i].array().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(of(0), [-1.0, -1.0, 1.0, 1.0]);
        assert_eq!(of(1), [6.0, 12.0]);
        assert_eq!(of(2), [2.5, 4.0]);
        // The mean of an empty batch is not a number.
        let inputs = normalized(&[]);
        let made = run_in(1 << 20, 14, "BatchNormalization", &inputs, &attributes, 3).unwrap();
        for i in [1, 2] {
            let running = made[i].array().unwrap().to_vec::<f32>().unwrap();
            assert!(running.iter().all(|v| v.is_nan()), "{running:?}");
        }
    }

    #[test]
    fn batch_normalization_outputs() {
        let inputs = normalized(&[12.0, 18.0]);
        let exact = [Attr::Float("epsilon", 0.0)];
        assert_eq!(
            made::<f32>(14, "BatchNormalization", &inputs, &exact).1,
            [1.0, -1.0]
        );
        let many = |opset, attributes: &[Attr]| {
            run_in(1 << 20, opset, "BatchNormalization", &inputs, attributes, 3).unwrap_err()
        };
        assert!(matches!(many(14, &[]), Error::Value(_)));
        assert!(matches!(many(9, &[]), Error::Unsupported(_)));
        wrong(
            14,
            "BatchNormalization",
            &inputs,
            &[Attr::Int("training_mode", 2)],
        );
        // Outputs without a name are not asked for.
        let mut b = ModelBuilder::new(9);
        let names = ["x", "s", "b", "m", "v"];
        for name in names {
            b.input_of(name, 0, None);
        }
        b.output_of("y", 0, None);
        b.node("BatchNormalization", &names, &["y", "", ""], &[]);
        let runner = Runner::new(&Model::load(&b.build()).unwrap(), RunnerOptions::default());
        let named: Vec<(&str, Value)> = names.into_iter().zip(inputs.clone()).collect();
        runner.unwrap().run(&named).unwrap();
    }

    #[test]
    fn batch_normalization_refuses_wrong_inputs() {
        let [x, scale, bias, mean, variance] = normalized(&[1.0, 2.0]);
        let column = value(&[2, 1], &[1.0f32, 1.0]);
        let inputs = [
            x.clone(),
            column,
            bias.clone(),
            mean.clone(),
            variance.clone(),
        ];
        wrong(14, "BatchNormalization", &inputs, &[]);
        let scalar = value(&[], &[1.0f32]);
        let one = value(&[1], &[1.0f32]);
        let inputs = [scalar, one.clone(), one.clone(), one.clone(), one];
        wrong(14, "BatchNormalization", &inputs, &[]);
        let mut inputs = [
            x.clone(),
            texts(&[2]),
            bias.clone(),
            mean.clone(),
            variance.clone(),
        ];
        wrong(14, "BatchNormalization", &inputs, &[]);
        inputs = [x, scale, bias, mean, variance];
        let each = [Attr::Int("spatial", 0)];
        refused(7, "BatchNormalization", &inputs, &each);
    }

    #[test]
    fn flags_are_0_or_1() {
        for flag in [2, -1] {
            let spatial = [Attr::Int("spatial", flag)];
            wrong(7, "BatchNormalization", &normalized(&[1.0, 2.0]), &spatial);
        }
    }

    #[test]
    fn batch_normalization_of_one_dimension() {
        let one = |v: f32| value(&[1], &[v]);
        let x = value(&[2], &[12.0f32, 18.0]);
        let inputs = [x, one(1.0), one(0.0), one(10.0), one(4.0)];
        let exact = [Attr::Float("epsilon", 0.0)];
        assert_eq!(
            made::<f32>(14, "BatchNormalization", &inputs, &exact),
            (vec![2], vec![1.0, 4.0])
        );
    }

    #[test]
    fn batch_normalization_types() {
        let float = || value(&[1], &[1.0f32]);
        let double = || value(&[1], &[1.0f64]);
        let x = || value(&[1, 1], &[1.0f32]);
        // Whether this operator set takes these types for scale, bias, mean and variance.
        let takes = |opset, doubles: [bool; 4]| {
            let [s, b, m, v] = doubles.map(|d| if d { double() } else { float() });
            match run(opset, "BatchNormalization", &[x(), s, b, m, v], &[]) {
                Ok(_) => true,
                Err(Error::Value(_)) => false,
                Err(other) => panic!("{other}"),
            }
        };
        for opset in [9, 14, 15] {
            assert!(takes(opset, [false; 4]));
            assert!(!takes(opset, [true, false, false, false]));
            assert!(!takes(opset, [false, false, true, false]));
        }
        assert!(!takes(9, [false, false, true, true]));
        assert!(takes(14, [false, false, true, true]));
        assert!(!takes(14, [true, true, false, false]));
        assert!(takes(15, [true, true, false, false]));
        assert!(takes(15, [true, true, true, true]));
    }

    #[test]
    fn a_line_divided_by_its_norm() {
        let norm = "LpNormalization";
        let x = value(&[2, 2], &[3.0f32, -4.0, 0.0, -0.0]);
        // A line of zeros stays one, in both operator sets.
        for opset in [7, 21, 22] {
            for (p, line) in [(1, [3.0 / 7.0, -4.0 / 7.0]), (2, [0.6, -0.8])] {
                let p = [Attr::Int("p", p)];
                let found = made::<f32>(opset, norm, std::slice::from_ref(&x), &p).1;
                assert_eq!(found, [line[0], line[1], 0.0, 0.0]);
            }
        }
        let down = [Attr::Int("p", 1), Attr::Int("axis", 0)];
        assert_eq!(
            made::<f32>(22, norm, std::slice::from_ref(&x), &down).1,
            [1.0, -1.0, 0.0, 0.0]
        );
        for p in [0, 3, -1] {
            wrong_for(
                &format!("p {p:?}, not 1 or 2"),
                22,
                norm,
                std::slice::from_ref(&x),
                &[Attr::Int("p", p)],
            );
        }
        wrong_for(
            "axis 2 of 2",
            22,
            norm,
            std::slice::from_ref(&x),
            &[Attr::Int("axis", 2)],
        );
        wrong_for(
            "input 0 is of int64",
            22,
            norm,
            &[value(&[1], &[1i64])],
            &[],
        );
        // Squares that an f64 does not have.
        for far in [1e-200, 1e200] {
            let x = value(&[2], &[3.0 * far, 4.0 * far]);
            let found = made::<f64>(22, norm, &[x], &[]).1;
            assert!((found[0] - 0.6).abs() < 1e-12, "{found:?}");
        }
        assert_eq!(
            made::<f32>(22, norm, &[empty(&[0, HUGE])], &[]).0,
            [0, HUGE]
        );
    }

    #[test]
    fn channels_around_a_place() {
        // The sum of squares alone: 1, 4, 9 and 16.
        let x = value(&[1, 4, 1], &[1.0f32, 2.0, 3.0, 4.0]);
        let sums = |size: i64| {
            let attributes = [
                Attr::Int("size", size),
                Attr::Float("alpha", size as f32),
                Attr::Float("beta", 1.0),
                Attr::Float("bias", 0.0),
            ];
            let found = made::<f64>(
                13,
                "LRN",
                &[value(&[1, 4, 1], &[1.0f64, 2.0, 3.0, 4.0])],
                &attributes,
            )
            .1;
            let sums = found
                .iter()
                .zip(1..)
                .map(|(y, x)| (f64::from(x) / y).round());
            sums.collect::<Vec<_>>()
        };
        assert_eq!(sums(1), [1.0, 4.0, 9.0, 16.0]);
        // An even size has one more channel after than before.
        assert_eq!(sums(2), [5.0, 13.0, 25.0, 16.0]);
        assert_eq!(sums(3), [5.0, 14.0, 29.0, 25.0]);
        assert_eq!(sums(4), [14.0, 30.0, 29.0, 25.0]);
        assert_eq!(sums(i64::MAX), [30.0; 4]);
        for size in [0, -1, i64::MIN] {
            wrong_for(
                &format!("size {size}"),
                13,
                "LRN",
                std::slice::from_ref(&x),
                &[Attr::Int("size", size)],
            );
        }
        wrong_for("size 0", 13, "LRN", &[x], &[]);
        wrong_for(
            "an input of [1]",
            13,
            "LRN",
            &[value(&[1], &[1.0f32])],
            &[Attr::Int("size", 1)],
        );
        let none = [empty(&[HUGE, 0, HUGE])];
        assert_eq!(
            made::<f32>(13, "LRN", &none, &[Attr::Int("size", 1)]).0,
            [HUGE, 0, HUGE]
        );
    }

    #[test]
    fn norms_need_room() {
        let x = [value(&[1, 100], &[1.0f32; 100])];
        needs_room(900, 22, "LpNormalization", &x, &[]);
        needs_room(900, 13, "LRN", &x, &[Attr::Int("size", 1)]);
    }
}
