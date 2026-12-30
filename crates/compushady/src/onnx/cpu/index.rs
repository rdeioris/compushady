//! Operators that take elements, or say where they are, by index. All but the indices themselves
//! can be of any type: elements are copied as they are.

use super::{Call, signed, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value};

/// The places that an input of indices names along an axis of `size` elements.
fn places(call: &Call, index: usize, size: usize) -> Result<Vec<usize>> {
    call.array(index)?;
    let given = call.ints(index)?.unwrap_or_default();
    given.into_iter().map(|at| call.place(at, size)).collect()
}

/// The slices of `array` at these places along an axis, which becomes the dimensions of `made`.
fn along(
    call: &Call,
    array: &Array,
    axis: usize,
    made: &[usize],
    places: &[usize],
) -> Result<Vec<Value>> {
    let (before, rest) = array.shape().split_at(axis);
    let (size, after) = (rest[0], &rest[1..]);
    let shape = [before, made, after].concat();
    let total = call.elements(&shape)?;
    let mut offsets = Vec::with_capacity(total);
    // Without elements, the other sizes can be too large to multiply.
    if total > 0 {
        let (before, after): (usize, usize) = (before.iter().product(), after.iter().product());
        for row in 0..before {
            for at in places {
                let start = (row * size + at) * after;
                offsets.extend(start..start + after);
            }
        }
    }
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn gather(call: &Call) -> Result<Vec<Value>> {
    let (array, indices) = (call.array(0)?, call.array(1)?);
    let axis = call.axis(call.int("axis", 0)?, array.shape().len())?;
    let places = places(call, 1, array.shape()[axis])?;
    along(call, array, axis, indices.shape(), &places)
}

pub(super) fn compress(call: &Call) -> Result<Vec<Value>> {
    let (array, condition) = (call.array(0)?, call.array(1)?);
    if condition.element_type() != ElementType::Bool || condition.shape().len() != 1 {
        return Err(call.invalid(format!(
            "a condition of {} {:?}",
            condition.element_type(),
            condition.shape()
        )));
    }
    let flat;
    let (array, axis) = match call.attribute("axis", AttributeType::Int)? {
        Some(a) => (array, call.axis(a.int, array.shape().len())?),
        None => {
            flat = array.reshaped(vec![array.len()]);
            (&flat, 0)
        }
    };
    call.copies_fit(condition, 1 + size_of::<usize>())?;
    let kept = condition.to_vec::<bool>()?.into_iter().enumerate();
    let places: Vec<usize> = kept.filter(|(_, keep)| *keep).map(|(at, _)| at).collect();
    let size = array.shape()[axis];
    // It may be shorter than the axis; one that is longer has nothing to say there.
    if let Some(at) = places.last().filter(|at| **at >= size) {
        return Err(call.invalid(format!("element {at} of an axis of {size}")));
    }
    along(call, array, axis, &[places.len()], &places)
}

/// The dimensions of a tensor of indices next to those of the data: the same but along the axis,
/// where it can have any size, and not larger elsewhere.
fn beside(call: &Call, data: &[usize], indices: &[usize], axis: usize) -> Result<()> {
    let fits =
        data.len() == indices.len() && (0..data.len()).all(|a| a == axis || indices[a] <= data[a]);
    match fits {
        true => Ok(()),
        false => Err(call.invalid(format!(
            "indices of {indices:?} for data of {data:?} along axis {axis}"
        ))),
    }
}

/// Where in the data each element of a GatherElements or ScatterElements is.
pub(super) fn elements_at(call: &Call, data: &Array, axis: usize) -> Result<Vec<usize>> {
    let indices = call.array(1)?;
    beside(call, data.shape(), indices.shape(), axis)?;
    // First: where there is an index and it is of an element, the data has elements, and its
    // strides fit.
    let places = places(call, 1, data.shape()[axis])?;
    call.elements(indices.shape())?;
    let steps = strides(data.shape());
    let mut others = signed(steps.clone());
    others[axis] = 0;
    let mut offsets = walk(indices.shape(), 0, &others);
    for (offset, place) in offsets.iter_mut().zip(places) {
        *offset += place * steps[axis];
    }
    Ok(offsets)
}

pub(super) fn gather_elements(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let axis = call.axis(call.int("axis", 0)?, array.shape().len())?;
    let offsets = elements_at(call, array, axis)?;
    let shape = call.array(1)?.shape().to_vec();
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

/// Where the slices of the data begin that the tuples of an input of indices name, one after the
/// other, each tuple for the dimensions of `data` from `first` on. Nothing is read of data
/// without elements, and the offsets there mean nothing.
pub(super) fn slices_at(call: &Call, data: &[usize], first: usize, k: usize) -> Result<Vec<usize>> {
    call.array(1)?;
    let given = call.ints(1)?.unwrap_or_default();
    let steps = strides(data);
    let mut starts = Vec::new();
    if k > 0 {
        for tuple in given.chunks(k) {
            let mut start = 0usize;
            for (axis, at) in (first..).zip(tuple) {
                let place = call.place(*at, data[axis])?;
                // Saturates only where there are no elements.
                start = start.saturating_add(place.saturating_mul(steps[axis]));
            }
            starts.push(start);
        }
    }
    Ok(starts)
}

pub(super) fn gather_nd(call: &Call) -> Result<Vec<Value>> {
    let (array, indices) = (call.array(0)?, call.array(1)?);
    let (data, at) = (array.shape(), indices.shape());
    let wrong = || call.invalid(format!("indices of {at:?} for data of {data:?}"));
    let batch = usize::try_from(call.int("batch_dims", 0)?).map_err(|_| wrong())?;
    if batch >= data.len().min(at.len()) || data[..batch] != at[..batch] {
        return Err(wrong());
    }
    let k = *at.last().expect("more than the batch");
    if k == 0 || k > data.len() - batch {
        return Err(wrong());
    }
    let starts = slices_at(call, data, batch, k)?;
    let shape = [&at[..at.len() - 1], &data[batch + k..]].concat();
    let total = call.elements(&shape)?;
    let mut offsets = Vec::with_capacity(total);
    if total > 0 {
        let after: usize = data[batch + k..].iter().product();
        let whole: usize = data[batch..].iter().product();
        // The tuples of a batch are next to each other.
        let each: usize = at[batch..at.len() - 1].iter().product();
        for (i, start) in starts.into_iter().enumerate() {
            let start = i / each * whole + start;
            offsets.extend(start..start + after);
        }
    }
    Ok(vec![call.take(array, shape, &offsets, None)?.into()])
}

pub(super) fn non_zero(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let found: Vec<bool> = match array.strings() {
        // As numpy has it.
        Some(strings) => {
            call.copies_fit(array, 1)?;
            strings.iter().map(|s| !s.is_empty()).collect()
        }
        None => match call.numbers(array)? {
            Numbers::Floats(v) => v.iter().map(|v| *v != 0.0).collect(),
            Numbers::Integers(v) => v.iter().map(|v| *v != 0).collect(),
        },
    };
    let shape = array.shape();
    let total = found.iter().filter(|found| **found).count();
    let made = [shape.len(), total];
    call.elements(&made)?;
    let steps = strides(shape);
    let mut places = Vec::with_capacity(shape.len() * total);
    for (size, step) in shape.iter().zip(steps) {
        let all = found.iter().enumerate().filter(|(_, found)| **found);
        places.extend(all.map(|(at, _)| (at / step % size) as i64));
    }
    Ok(vec![Array::new(&made, &places)?.into()])
}

pub(super) fn one_hot(call: &Call) -> Result<Vec<Value>> {
    let (indices, values) = (call.array(0)?, call.array(2)?);
    if values.shape() != [2] {
        return Err(call.invalid(format!("values of {:?}", values.shape())));
    }
    let depth = call.array(1)?;
    call.numeric(&[indices, depth])?;
    if depth.len() != 1 {
        return Err(call.invalid(format!("a depth of {:?}", depth.shape())));
    }
    // An integer as it is: an f64 does not have all of them.
    let depth = match call.numbers(depth)? {
        Numbers::Floats(v) if v[0].is_nan() => return Err(call.invalid("a depth of NaN")),
        Numbers::Floats(v) => v[0] as i128,
        Numbers::Integers(v) => v[0],
    };
    if depth < 0 {
        return Err(call.invalid(format!("a depth of {depth}")));
    }
    let depth = usize::try_from(depth).map_err(|_| call.too_large(depth))?;
    let axis = call.axis(call.int("axis", -1)?, indices.shape().len() + 1)?;
    let (before, after) = indices.shape().split_at(axis);
    let shape = [before, &[depth], after].concat();
    let total = call.elements(&shape)?;
    // The value that is off, but where an index points.
    let mut offsets = vec![0; total];
    // Without a fraction, as a cast to int64 has it.
    let given: Vec<i128> = match call.numbers(indices)? {
        Numbers::Floats(v) if v.iter().any(|v| v.is_nan()) => {
            return Err(call.invalid("an index of NaN"));
        }
        Numbers::Floats(v) => v.into_iter().map(|v| (v as i64).into()).collect(),
        Numbers::Integers(v) => v,
    };
    if total > 0 {
        let after: usize = after.iter().product();
        // Before operator set 11 those below 0 are out of range.
        let from_the_end = call.node.opset >= 11;
        for (i, at) in given.into_iter().enumerate() {
            let at = match at < 0 && from_the_end {
                true => at + depth as i128,
                false => at,
            };
            if let Some(at) = usize::try_from(at).ok().filter(|at| *at < depth) {
                offsets[(i / after * depth + at) * after + i % after] = 1;
            }
        }
    }
    Ok(vec![call.take(values, shape, &offsets, None)?.into()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::cpu::tests::{
        HUGE, bits, counting, empty, line, made, needs_room, refused, run, strings, value, wrong,
    };
    use crate::onnx::testing::Attr;
    use crate::onnx::value::Scalar;

    fn ints(values: &[i64]) -> Value {
        line(values)
    }

    fn bools(values: &[bool]) -> Value {
        line(values)
    }

    fn values(array: &Array) -> Vec<f32> {
        array.to_vec().unwrap()
    }

    /// float8, one byte each: nothing computes with them.
    fn bytes(values: &[u8]) -> Value {
        bits(ElementType::Other(17), values)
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
    fn gather_along_an_axis() {
        let last = [Attr::Int("axis", -1)];
        let x = counting(&[2, 3]);
        let found = run(13, "Gather", &[x.clone(), ints(&[1])], &last).unwrap();
        assert_eq!(values(&found), [1.0, 4.0]);
        // The dimensions of the indices take the place of the axis.
        let at = value(&[2, 1], &[2i32, 0]);
        let found = made::<f32>(13, "Gather", &[x.clone(), at], &last);
        assert_eq!(found, (vec![2, 2, 1], vec![2.0, 0.0, 5.0, 3.0]));
        let found = made::<f32>(13, "Gather", &[x, value(&[], &[1i64])], &[]);
        assert_eq!(found, (vec![3], vec![3.0, 4.0, 5.0]));
        let given = [empty(&[HUGE, HUGE, 0]), ints(&[0])];
        let found = run(13, "Gather", &given, &[Attr::Int("axis", 0)]).unwrap();
        assert_eq!(found.shape(), [1, HUGE, 0]);
    }

    #[test]
    fn gather_needs_room() {
        // Indices into an axis of a tensor without elements.
        needs_room(900, 13, "Gather", &[empty(&[1, 0]), ints(&[0; 1000])], &[]);
        needs_room(900, 13, "Gather", &[counting(&[1, 1000]), ints(&[0])], &[]);
        // Room for the elements, not for their text.
        let long = strings(&[&"x".repeat(1000)]);
        needs_room(10_000, 13, "Gather", &[long, ints(&[0; 100])], &[]);
    }

    #[test]
    fn an_index_is_checked_where_the_output_is_empty() {
        for at in [2, -3, i64::MIN, i64::MAX] {
            let wanted = format!("index {at} of 2");
            let given = [empty(&[2, 0]), ints(&[at])];
            let message = wrong(13, "Gather", &given, &[]);
            assert!(message.contains(&wanted), "{message}");
            let given = [empty(&[2, 0]), value(&[1, 1], &[at])];
            let message = wrong(13, "GatherND", &given, &[]);
            assert!(message.contains(&wanted), "{message}");
        }
        for at in [1, -2] {
            let given = [empty(&[2, 0]), ints(&[at])];
            assert_eq!(run(13, "Gather", &given, &[]).unwrap().shape(), [1, 0]);
            let given = [empty(&[2, 0]), value(&[1, 1], &[at])];
            assert_eq!(run(13, "GatherND", &given, &[]).unwrap().shape(), [1, 0]);
        }
    }

    #[test]
    fn indices_are_int32_or_int64() {
        for op in ["Gather", "GatherElements", "GatherND"] {
            let x = || counting(&[2]);
            for at in [ints(&[1]), value(&[1], &[1i32])] {
                assert_eq!(values(&run(13, op, &[x(), at], &[]).unwrap()), [1.0]);
            }
            wrong(13, op, &[x(), value(&[1], &[1f32])], &[]);
            wrong(13, op, &[x(), value(&[1], &[1u8])], &[]);
            wrong(13, op, &[x()], &[]);
        }
    }

    #[test]
    fn elements_of_any_type_move() {
        for (data, wanted) in [
            (strings(&["a", "b", "c"]), strings(&["c", "a"])),
            (bytes(&[1, 2, 3]), bytes(&[3, 1])),
        ] {
            for (op, shape) in [
                ("Gather", &[2][..]),
                ("GatherElements", &[2]),
                ("GatherND", &[2, 1]),
            ] {
                let given = [data.clone(), value(shape, &[-1i64, 0])];
                let found = run(13, op, &given, &[]).unwrap();
                assert_eq!(Value::from(found), wanted, "{op}");
            }
        }
        for (data, wanted) in [
            (strings(&["a", "b", "c"]), strings(&["a", "c"])),
            (bytes(&[1, 2, 3]), bytes(&[1, 3])),
        ] {
            let found = run(13, "Compress", &[data, bools(&[true, false, true])], &[]);
            assert_eq!(Value::from(found.unwrap()), wanted);
        }
        // The value that is off comes first.
        for (data, wanted) in [
            (strings(&["off", "on"]), strings(&["off", "on"])),
            (bytes(&[7, 9]), bytes(&[7, 9])),
        ] {
            let given = [value(&[], &[1i64]), value(&[], &[2i64]), data];
            let found = run(13, "OneHot", &given, &[]).unwrap();
            assert_eq!(Value::from(found), wanted);
        }
    }

    #[test]
    fn gather_elements_takes_fewer_indices_than_data() {
        let x = || counting(&[2, 3]);
        let at = value(&[1, 2], &[1i64, -2]);
        let found = made::<f32>(13, "GatherElements", &[x(), at.clone()], &[]);
        assert_eq!(found, (vec![1, 2], vec![3.0, 1.0]));
        let last = [Attr::Int("axis", -1)];
        let found = made::<f32>(13, "GatherElements", &[x(), at], &last);
        assert_eq!(found, (vec![1, 2], vec![1.0, 1.0]));
        // More of them than the axis has.
        let at = value(&[2, 4], &[0i64, 1, 2, -1, -3, -2, -1, 0]);
        let found = made::<f32>(13, "GatherElements", &[x(), at], &last);
        let wanted = vec![0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 3.0];
        assert_eq!(found, (vec![2, 4], wanted));
        for at in [
            // Of another rank.
            ints(&[0]),
            value(&[1, 1, 1], &[0i64]),
            // Larger next to the axis.
            value(&[1, 4], &[0i64; 4]),
        ] {
            let message = wrong(13, "GatherElements", &[x(), at], &[]);
            assert!(message.contains("for data of [2, 3]"), "{message}");
        }
        wrong(
            13,
            "GatherElements",
            &[value(&[], &[1f32]), ints(&[0])],
            &[],
        );
    }

    #[test]
    fn gather_elements_takes_indices_from_the_end() {
        let gather = |at| [counting(&[3]), ints(&[at])];
        let first = run(13, "GatherElements", &gather(-3), &[]).unwrap();
        assert_eq!(values(&first), [0.0]);
        for at in [3, -4, i64::MIN, i64::MAX] {
            let message = wrong(13, "GatherElements", &gather(at), &[]);
            assert!(message.contains(&format!("index {at} of 3")), "{message}");
        }
        wrong(13, "GatherElements", &[empty(&[0]), ints(&[0])], &[]);
    }

    #[test]
    fn gather_elements_of_huge_empty_tensors() {
        let none = |shape: &[usize]| value::<i64>(shape, &[]);
        for (data, at) in [
            ([HUGE, HUGE, 0], [0, HUGE, 0]),
            ([0, HUGE, HUGE], [0, HUGE, HUGE]),
            ([HUGE, 0, HUGE], [HUGE, 0, 1]),
        ] {
            for axis in 0..3 {
                let given = [empty(&data), none(&at)];
                let axis = [Attr::Int("axis", axis)];
                let found = run(13, "GatherElements", &given, &axis).unwrap();
                assert_eq!(found.shape(), at);
            }
        }
    }

    #[test]
    fn gather_nd_takes_elements_or_slices() {
        let x = || counting(&[2, 2, 2]);
        let gather = |at: Value| made::<f32>(13, "GatherND", &[x(), at], &[]);
        let at = value(&[2, 3], &[0i64, 0, 1, -1, -2, -1]);
        assert_eq!(gather(at), (vec![2], vec![1.0, 5.0]));
        let at = value(&[2, 2], &[0i64, 1, 1, 0]);
        assert_eq!(gather(at), (vec![2, 2], vec![2.0, 3.0, 4.0, 5.0]));
        let wanted = (vec![2, 2], vec![4.0, 5.0, 6.0, 7.0]);
        assert_eq!(gather(ints(&[1])), wanted);
        // Tuples of 0 and of 4 numbers.
        wrong(13, "GatherND", &[x(), value::<i64>(&[2, 0], &[])], &[]);
        wrong(13, "GatherND", &[x(), ints(&[0; 4])], &[]);
        wrong(13, "GatherND", &[x(), value(&[], &[0i64])], &[]);
        wrong(13, "GatherND", &[value(&[], &[1f32]), ints(&[0])], &[]);
        for at in [2, -3, i64::MIN, i64::MAX] {
            let message = wrong(13, "GatherND", &[x(), ints(&[0, at])], &[]);
            assert!(message.contains(&format!("index {at} of 2")), "{message}");
        }
    }

    #[test]
    fn gather_nd_in_batches() {
        let batch = |n| [Attr::Int("batch_dims", n)];
        let x = || counting(&[2, 2, 2]);
        let at = || value(&[2, 1], &[1i64, 0]);
        let found = made::<f32>(12, "GatherND", &[x(), at()], &batch(1));
        assert_eq!(found, (vec![2, 2], vec![2.0, 3.0, 4.0, 5.0]));
        // Two tuples in each batch.
        let two = value(&[2, 2, 2], &[0i64, 0, 1, 1, 0, 1, -1, 0]);
        let found = made::<f32>(12, "GatherND", &[x(), two], &batch(1));
        assert_eq!(found, (vec![2, 2], vec![0.0, 3.0, 5.0, 6.0]));
        let each = value(&[2, 2, 1], &[0i64, 1, 1, 0]);
        let found = made::<f32>(12, "GatherND", &[x(), each], &batch(2));
        assert_eq!(found, (vec![2, 2], vec![0.0, 3.0, 5.0, 6.0]));
        // Not less than the rank of the indices, or than that of the data.
        for n in [2, 3, -1, i64::MIN, i64::MAX] {
            wrong(12, "GatherND", &[x(), at()], &batch(n));
        }
        let deep = value(&[2, 1, 1], &[0i64; 2]);
        wrong(12, "GatherND", &[counting(&[2, 1]), deep], &batch(2));
        // Batches of other sizes, and a tuple longer than what is left.
        wrong(12, "GatherND", &[x(), value(&[1, 1], &[0i64])], &batch(1));
        wrong(
            12,
            "GatherND",
            &[x(), value(&[2, 3], &[0i64; 6])],
            &batch(1),
        );
        let message = wrong(11, "GatherND", &[x(), at()], &batch(0));
        assert!(message.contains("no attribute batch_dims"), "{message}");
        assert!(run(11, "GatherND", &[x(), at()], &[]).is_ok());
    }

    #[test]
    fn gather_nd_of_huge_empty_tensors() {
        let at = || value(&[2, 1], &[1i64, 1]);
        let given = [empty(&[2, 0, HUGE, HUGE]), at()];
        let found = run(13, "GatherND", &given, &[]).unwrap();
        assert_eq!(found.shape(), [2, 0, HUGE, HUGE]);
        let none = value::<i64>(&[HUGE, 0, 1], &[]);
        let found = run(13, "GatherND", &[empty(&[0, HUGE, HUGE]), none], &[]).unwrap();
        assert_eq!(found.shape(), [HUGE, 0, HUGE, HUGE]);
    }

    #[test]
    fn compress_flattens_without_an_axis() {
        let x = || counting(&[2, 3]);
        let keep = bools(&[false, true, false, false, true]);
        let found = made::<f32>(13, "Compress", &[x(), keep], &[]);
        assert_eq!(found, (vec![2], vec![1.0, 4.0]));
        let one = [value(&[], &[7f32]), bools(&[true])];
        assert_eq!(made(13, "Compress", &one, &[]), (vec![1], vec![7f32]));
        // A scalar has no axis.
        wrong(13, "Compress", &one, &[Attr::Int("axis", 0)]);
    }

    #[test]
    fn compress_along_an_axis() {
        let last = [Attr::Int("axis", -1)];
        let compress = |keep: &[bool]| {
            let given = [counting(&[2, 3]), bools(keep)];
            made::<f32>(13, "Compress", &given, &last)
        };
        let wanted = (vec![2, 2], vec![0.0, 2.0, 3.0, 5.0]);
        assert_eq!(compress(&[true, false, true]), wanted);
        // A shorter condition drops the rest, and a longer one has nothing to say there.
        assert_eq!(compress(&[false, true]), (vec![2, 1], vec![1.0, 4.0]));
        assert_eq!(compress(&[]), (vec![2, 0], vec![]));
        let long = [false, true, false, false];
        assert_eq!(compress(&long), (vec![2, 1], vec![1.0, 4.0]));
    }

    #[test]
    fn compress_refuses_wrong_conditions() {
        let beyond = bools(&[false, false, true]);
        for data in [counting(&[2]), empty(&[2, 0])] {
            let axis = [Attr::Int("axis", 0)];
            let message = wrong(13, "Compress", &[data, beyond.clone()], &axis);
            assert!(message.contains("element 2 of an axis of 2"), "{message}");
        }
        wrong(13, "Compress", &[counting(&[1, 2]), beyond], &[]);
        for condition in [
            ints(&[1, 0]),
            value(&[2], &[1u8, 0]),
            value(&[], &[true]),
            value(&[1, 2], &[true, false]),
        ] {
            let message = wrong(13, "Compress", &[counting(&[2]), condition], &[]);
            assert!(message.contains("a condition of"), "{message}");
        }
    }

    fn non_zero(x: Value) -> (Vec<usize>, Vec<i64>) {
        made(13, "NonZero", &[x], &[])
    }

    #[test]
    fn non_zero_has_a_line_for_each_dimension() {
        let x = value(&[2, 2], &[1i32, 0, -1, 1]);
        assert_eq!(non_zero(x), (vec![2, 3], vec![0, 1, 1, 0, 0, 1]));
        let x = bools(&[false, true]);
        assert_eq!(non_zero(x), (vec![1, 1], vec![1]));
        assert_eq!(non_zero(value(&[], &[5f32])), (vec![0, 1], vec![]));
        assert_eq!(non_zero(value(&[], &[0f32])), (vec![0, 0], vec![]));
        let none = empty(&[0, HUGE, HUGE]);
        assert_eq!(non_zero(none), (vec![3, 0], vec![]));
    }

    #[test]
    fn non_zero_of_odd_values() {
        let x = value(&[5], &[-0.0f32, f32::NAN, 0.0, f32::INFINITY, 1e-45]);
        assert_eq!(non_zero(x), (vec![1, 3], vec![1, 3, 4]));
        let x = strings(&["", "0", " ", ""]);
        assert_eq!(non_zero(x), (vec![1, 2], vec![1, 2]));
        // What 0 is in a type we do not compute with, we cannot say.
        refused(13, "NonZero", &[bytes(&[0])], &[]);
    }

    /// The lines of indices, 1 where they are on.
    fn one_hot<T: Scalar>(at: Value, depth: T, axis: i64) -> (Vec<usize>, Vec<i64>) {
        let given = [at, value(&[], &[depth]), ints(&[0, 1])];
        made(13, "OneHot", &given, &[Attr::Int("axis", axis)])
    }

    #[test]
    fn one_hot_leaves_lines_off() {
        let at = ints(&[1, -1, -3, 3, -4, i64::MIN, i64::MAX]);
        let mut wanted = vec![0; 21];
        for on in [1, 5, 6] {
            wanted[on] = 1;
        }
        assert_eq!(one_hot(at, 3i64, -1), (vec![7, 3], wanted));
        assert_eq!(one_hot(ints(&[0]), 0i64, -1), (vec![1, 0], vec![]));
    }

    #[test]
    fn one_hot_of_floats_loses_the_fraction() {
        let at = value(&[5], &[1.9f32, -1.9, -0.9, 2.9, 1e30]);
        let wanted = vec![0, 1, 0, 1, 1, 0, 0, 0, 0, 0];
        assert_eq!(one_hot(at, 2.9f32, -1), (vec![5, 2], wanted));
        assert_eq!(one_hot(ints(&[0]), -0.9f64, -1), (vec![1, 0], vec![]));
    }

    #[test]
    fn one_hot_counts_from_the_end_since_operator_set_11() {
        let given = [line(&[-1f32, 0.0, 2.9]), value(&[], &[3i64]), ints(&[0, 1])];
        for (opset, first) in [(9, [0, 0, 0]), (10, [0, 0, 0]), (11, [0, 0, 1])] {
            let wanted = [first, [1, 0, 0], [0, 0, 1]].concat();
            let found = made::<i64>(opset, "OneHot", &given, &[]);
            assert_eq!(found, (vec![3, 3], wanted), "operator set {opset}");
        }
    }

    #[test]
    fn one_hot_puts_the_depth_at_any_axis() {
        let at = || value(&[2, 2], &[0i32, 1, 1, 0]);
        let last = (vec![2, 2, 3], vec![1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]);
        let middle = (vec![2, 3, 2], vec![1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0]);
        let first = (vec![3, 2, 2], vec![1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0]);
        for (axis, wanted) in [first, middle, last].into_iter().enumerate() {
            let axis = axis as i64;
            assert_eq!(one_hot(at(), 3u8, axis), wanted);
            assert_eq!(one_hot(at(), 3u8, axis - 3), wanted);
        }
        for axis in [3, -4, i64::MIN, i64::MAX] {
            let given = [at(), ints(&[3]), ints(&[0, 1])];
            wrong(13, "OneHot", &given, &[Attr::Int("axis", axis)]);
        }
    }

    #[test]
    fn one_hot_refuses_wrong_depths() {
        for depth in [
            ints(&[-1]),
            value(&[], &[i64::MIN]),
            value(&[], &[f32::NAN]),
            value(&[], &[-1f32]),
            value(&[], &[f64::NEG_INFINITY]),
            ints(&[1, 1]),
            ints(&[]),
            bools(&[true]),
            strings(&["1"]),
        ] {
            wrong(13, "OneHot", &[ints(&[0]), depth, ints(&[0, 1])], &[]);
        }
        // No size is so large, not even next to one that is 0.
        for at in [ints(&[0]), ints(&[])] {
            for depth in [
                value(&[], &[1e300]),
                value(&[], &[f64::INFINITY]),
                value(&[], &[u64::MAX]),
            ] {
                let given = [at.clone(), depth, ints(&[0, 1])];
                let message = refused(13, "OneHot", &given, &[]);
                assert!(message.contains("memory this run may take"), "{message}");
            }
        }
        for values in [ints(&[1]), ints(&[0, 1, 2]), value(&[1, 2], &[0i64, 1])] {
            wrong(13, "OneHot", &[ints(&[0]), ints(&[1]), values], &[]);
        }
        wrong(
            13,
            "OneHot",
            &[bools(&[true]), ints(&[1]), ints(&[0, 1])],
            &[],
        );
        wrong(13, "OneHot", &[ints(&[0]), ints(&[1])], &[]);
    }

    #[test]
    fn one_hot_refuses_an_index_of_nan() {
        // Also where there is no class.
        for depth in [0i64, 3] {
            let at = line(&[0f32, f32::NAN]);
            let given = [at, value(&[], &[depth]), ints(&[0, 1])];
            let message = wrong(13, "OneHot", &given, &[]);
            assert!(message.contains("an index of NaN"), "{message}");
        }
    }

    // A size of 32 bits does not have this depth.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn one_hot_takes_every_depth_as_it_is() {
        // The next f64 are 2 apart there.
        let depth = (1i64 << (f64::MANTISSA_DIGITS)) + 1;
        let given = [ints(&[]), value(&[], &[depth]), ints(&[0, 1])];
        let found = run(13, "OneHot", &given, &[]).unwrap();
        assert_eq!(found.shape(), [0, depth as usize]);
    }

    #[test]
    fn copies_and_outputs_need_room() {
        let zeros = |shape: &[usize]| value(shape, &vec![0i64; shape.iter().product()]);
        // Inputs that are longer than the output.
        let given = [empty(&[1, 0]), zeros(&[1000, 1])];
        needs_room(900, 13, "GatherND", &given, &[]);
        let given = [counting(&[1]), bools(&[false; 1000])];
        needs_room(900, 13, "Compress", &given, &[]);
        needs_room(900, 13, "NonZero", &[value(&[1000], &[0f32; 1000])], &[]);
        needs_room(900, 13, "NonZero", &[strings(&[""; 1000])], &[]);
        // Outputs that are longer than the inputs we copy.
        let last = [Attr::Int("axis", 1)];
        let given = [counting(&[1, 1]), zeros(&[1, 1000])];
        needs_room(900, 13, "GatherElements", &given, &last);
        let given = [counting(&[1, 1000]), zeros(&[1, 1])];
        needs_room(900, 13, "GatherND", &given, &[]);
        let given = [counting(&[1, 1000]), bools(&[true])];
        needs_room(900, 13, "Compress", &given, &[Attr::Int("axis", 0)]);
        let ones = value(&[10, 1, 1, 1, 1, 1], &[1f32; 10]);
        needs_room(900, 13, "NonZero", &[ones], &[]);
        let given = [zeros(&[1]), ints(&[1000]), counting(&[2])];
        needs_room(900, 13, "OneHot", &given, &[]);
    }

    #[test]
    fn copies_of_a_string_need_room() {
        let long = || strings(&[&"x".repeat(1000), ""]);
        let zeros = |shape: &[usize]| value(shape, &[0i64; 100]);
        // Room for the elements, not for their text.
        needs_room(10_000, 13, "GatherElements", &[long(), zeros(&[100])], &[]);
        needs_room(10_000, 13, "GatherND", &[long(), zeros(&[100, 1])], &[]);
        needs_room(900, 13, "Compress", &[long(), bools(&[true])], &[]);
        let given = [ints(&[-1]), ints(&[100]), long()];
        needs_room(10_000, 13, "OneHot", &given, &[]);
    }
}
