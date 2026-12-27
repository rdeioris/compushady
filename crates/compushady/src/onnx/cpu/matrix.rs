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
        ));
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
        let none = Numbers::Integers(Vec::new());
        return Ok(vec![
            Array::of_numbers(a.element_type(), shape, &none)?.into(),
        ]);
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
    call.numeric(&[array])?;
    let shape = array.shape();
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
    let op = call.node.op.as_str();
    // Booleans have a largest one from operator set 20 on.
    if op == "ReduceMax" && call.node.opset >= 20 {
        if array.element_type() == ElementType::String {
            return Err(call.invalid("an input of string"));
        }
    } else {
        call.numeric(&[array])?;
    }
    let rank = array.shape().len();
    // Operator set 18 made the axes an input; the loader refuses what the other ones have.
    let given = if call.node.opset < 18 {
        call.list("axes")?.map(<[i64]>::to_vec)
    } else {
        call.dimensions(1)?
    };
    let noop = call.flag("noop_with_empty_axes", false)?;
    let keeps = call.flag("keepdims", true)?;
    let axes = match given {
        Some(axes) if !axes.is_empty() => call.axes(&axes, rank)?,
        _ if noop => vec![],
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
    let total = call.elements(&kept)?;
    call.elements(array.shape())?;
    // An empty tensor has nothing to walk, and its strides need not fit.
    let (firsts, others) = if array.len() == 0 {
        (vec![0; total], Vec::new())
    } else {
        (walk(&kept, 0, &steps), walk(&reduced, 0, &steps))
    };
    let shape = match keeps {
        false => (0..rank)
            .filter(|a| !axes.contains(a))
            .map(|a| kept[a])
            .collect(),
        true => kept,
    };
    match call.numbers(array)? {
        Numbers::Floats(v) => {
            let made = firsts.iter().map(|first| {
                let elements = others.iter().map(|other| v[first + other]);
                match op {
                    "ReduceMean" => elements.sum::<f64>() / others.len() as f64,
                    // Not `sum`: that of nothing is -0.
                    "ReduceL2" => elements.fold(0.0, |sum, v| sum + v * v).sqrt(),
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
            if others.is_empty() && total > 0 && op == "ReduceMean" {
                return Err(call.invalid("a mean of no integers"));
            }
            let made = firsts.iter().map(|first| {
                let elements = others.iter().map(|other| v[first + other]);
                match op {
                    "ReduceMean" => elements.sum::<i128>() / others.len() as i128,
                    "ReduceL2" => elements
                        .map(|v| (v as f64) * (v as f64))
                        .fold(0.0, |sum, v| sum + v)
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
    use crate::onnx::cpu::tests::{run, run_in};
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

    fn texts(shape: &[usize]) -> Value {
        let strings = vec![String::from("a"); shape.iter().product()];
        Array::from_strings(shape, strings).unwrap().into()
    }

    /// The only output of a node, as its shape and elements.
    fn made<T: Scalar>(
        opset: i64,
        op: &str,
        inputs: &[Value],
        attributes: &[Attr],
    ) -> (Vec<usize>, Vec<T>) {
        let array = run(opset, op, inputs, attributes).unwrap();
        (array.shape().to_vec(), array.to_vec().unwrap())
    }

    /// The error of a node that the model or the inputs are to blame for.
    fn wrong(opset: i64, op: &str, inputs: &[Value], attributes: &[Attr]) -> String {
        match run(opset, op, inputs, attributes) {
            Err(Error::Value(what)) => what,
            other => panic!("{op}: {other:?}"),
        }
    }

    /// The error of a node that asks for what we do not do.
    fn refused(opset: i64, op: &str, inputs: &[Value], attributes: &[Attr]) -> String {
        match run(opset, op, inputs, attributes) {
            Err(Error::Unsupported(what)) => what,
            other => panic!("{op}: {other:?}"),
        }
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

    #[test]
    fn reductions_over_no_elements() {
        let none = [empty(&[2, 0])];
        let last = [Attr::Ints("axes", &[1])];
        assert_eq!(
            made::<f32>(13, "ReduceMax", &none, &last).1,
            [f32::NEG_INFINITY; 2]
        );
        let sum = made::<f32>(13, "ReduceL2", &none, &[]).1;
        assert_eq!(sum[0].to_bits(), 0);
        assert!(made::<f32>(13, "ReduceMean", &none, &[]).1[0].is_nan());
        let ints = [value::<i32>(&[0], &[])];
        assert_eq!(made::<i32>(13, "ReduceMax", &ints, &[]).1, [i32::MIN]);
        let unsigned = [value::<u8>(&[0], &[])];
        assert_eq!(made::<u8>(13, "ReduceMax", &unsigned, &[]).1, [0]);
        wrong(13, "ReduceMean", &ints, &[]);
        // No mean is asked for.
        let ints = [value::<i32>(&[0, 0], &[])];
        let first = [Attr::Ints("axes", &[0])];
        assert_eq!(made::<i32>(13, "ReduceMean", &ints, &first).0, [1, 0]);
    }

    #[test]
    fn reductions_of_empty_tensors_of_huge_sizes() {
        for (shape, kept) in [
            (vec![0, HUGE], vec![0, 1]),
            (vec![3, 0, HUGE], vec![3, 1, 1]),
        ] {
            let inputs = [empty(&shape)];
            let axes: Vec<i64> = (1..shape.len() as i64).collect();
            let axes = [Attr::Ints("axes", &axes)];
            assert_eq!(made::<f32>(13, "ReduceMax", &inputs, &axes).0, kept);
        }
        let first = [Attr::Ints("axes", &[0])];
        let inputs = [empty(&[HUGE, 0])];
        let none = made::<f32>(13, "ReduceMax", &inputs, &first).0;
        assert_eq!(none, [1, 0]);
    }

    #[test]
    fn no_axes_can_mean_no_reduction() {
        let x = value(&[2], &[-3.0f32, 4.0]);
        let noop = [Attr::Int("noop_with_empty_axes", 1)];
        let none = value::<i64>(&[0], &[]);
        for inputs in [vec![x.clone()], vec![x.clone(), none.clone()]] {
            assert_eq!(made::<f32>(18, "ReduceMax", &inputs, &noop).1, [-3.0, 4.0]);
            assert_eq!(made::<f32>(18, "ReduceL2", &inputs, &noop).1, [3.0, 4.0]);
            assert_eq!(made::<f32>(18, "ReduceL2", &inputs, &[]).1, [5.0]);
        }
        // Not an attribute of the older ones.
        wrong(13, "ReduceMax", std::slice::from_ref(&x), &noop);
        // Axes where this operator set does not have them.
        wrong(
            18,
            "ReduceMax",
            std::slice::from_ref(&x),
            &[Attr::Ints("axes", &[0])],
        );
        wrong(13, "ReduceMax", &[x, none], &[]);
    }

    #[test]
    fn reductions_and_types() {
        let bools = [value(&[2], &[false, true])];
        assert_eq!(made::<bool>(20, "ReduceMax", &bools, &[]).1, [true]);
        wrong(18, "ReduceMax", &bools, &[]);
        wrong(20, "ReduceMean", &bools, &[]);
        wrong(20, "ReduceL2", &bools, &[]);
        wrong(20, "ReduceMax", &[texts(&[1])], &[]);
        let nan = [value(&[3], &[1.0f32, f32::NAN, 2.0])];
        assert!(made::<f32>(13, "ReduceMax", &nan, &[]).1[0].is_nan());
        // The sum is larger than the type.
        let large = [value(&[2], &[i64::MAX, i64::MAX])];
        assert_eq!(made::<i64>(13, "ReduceMean", &large, &[]).1, [i64::MAX]);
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
        let x = value(&[2], &[1.0f32, 2.0]);
        for flag in [2, -1] {
            let keep = [Attr::Int("keepdims", flag)];
            wrong(13, "ReduceMax", std::slice::from_ref(&x), &keep);
            let noop = [Attr::Int("noop_with_empty_axes", flag)];
            wrong(18, "ReduceMax", std::slice::from_ref(&x), &noop);
            let spatial = [Attr::Int("spatial", flag)];
            wrong(7, "BatchNormalization", &normalized(&[1.0, 2.0]), &spatial);
        }
    }

    #[test]
    fn keepdims_0_drops_the_reduced_dimensions() {
        let x = value(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
        let attributes = [Attr::Ints("axes", &[1]), Attr::Int("keepdims", 0)];
        assert_eq!(
            made::<f32>(13, "ReduceMax", std::slice::from_ref(&x), &attributes),
            (vec![2], vec![2.0, 4.0])
        );
        let all = [Attr::Int("keepdims", 0)];
        assert_eq!(
            made::<f32>(13, "ReduceMax", &[x], &all),
            (vec![], vec![4.0])
        );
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
}
