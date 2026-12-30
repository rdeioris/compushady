//! Operators that sort: TopK and Unique.

use std::cmp::Ordering;

use super::reduce::lines;
use super::{Call, signed, strides, walk};
use crate::Result;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// The order of floats: a NaN is beyond every number and equal to another, as numpy sorts them.
fn compared(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

pub(super) fn top_k(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    let shape = array.shape();
    let axis = call.axis(call.int("axis", -1)?, shape.len())?;
    let largest = call.flag("largest", true)?;
    // Without it any order is right, this one too.
    call.flag("sorted", true)?;
    // An attribute until operator set 10.
    let given = if call.node.opset < 10 {
        let k = call.attribute("k", AttributeType::Int)?;
        k.ok_or_else(|| call.invalid("no k"))?.int
    } else {
        let k = call.array(1)?;
        // Before the elements are copied.
        if k.len() != 1 {
            return Err(call.invalid(format!("k of {:?}, needs one value", k.shape())));
        }
        call.ints(1)?.expect("it is there")[0]
    };
    let k = usize::try_from(given).ok().filter(|k| *k <= shape[axis]);
    let k =
        k.ok_or_else(|| call.invalid(format!("a k of {given} along axis {axis} of {shape:?}")))?;
    let mut made = shape.to_vec();
    made[axis] = k;
    let total = call.elements(&made)?;
    let lines = lines(call, shape, axis)?;
    // For each line the offsets of its elements, the first ones first.
    let sorted = |order: &dyn Fn(usize, usize) -> Ordering| {
        let mut picked = vec![0; total];
        let step = strides(&made)[axis];
        let firsts = match total {
            0 => Vec::new(),
            _ => walk(&lines.kept, 0, &signed(strides(&made))),
        };
        let mut places = Vec::new();
        for (from, to) in lines.firsts.iter().zip(firsts) {
            let at = |i: usize| from + i * lines.step;
            places.clear();
            places.extend(0..lines.length);
            // Of equal ones the first comes first: the sort is stable.
            places.sort_by(|i, j| order(at(*i), at(*j)));
            for (i, place) in places.iter().take(k).enumerate() {
                picked[to + i * step] = at(*place);
            }
        }
        picked
    };
    let turned = |order: Ordering| if largest { order.reverse() } else { order };
    let picked = match call.numbers(array)? {
        Numbers::Floats(v) => sorted(&|i, j| turned(compared(v[i], v[j]))),
        Numbers::Integers(v) => sorted(&|i, j| turned(v[i].cmp(&v[j]))),
    };
    let places: Vec<i64> = picked
        .iter()
        .map(|at| (at / lines.step % shape[axis]) as i64)
        .collect();
    let places = Array::new(&made, &places)?;
    Ok(vec![
        call.take(array, made, &picked, None)?.into(),
        places.into(),
    ])
}

/// The unique elements, or the unique slices along an axis; then the first place of each, for each
/// place of the input which one it has, and how many times each is there.
pub(super) fn unique(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let sorts = call.flag("sorted", true)?;
    let flat;
    let (array, axis) = match call.attribute("axis", AttributeType::Int)? {
        Some(a) => (array, call.axis(a.int, array.shape().len())?),
        None => {
            flat = array.reshaped(vec![array.len()]);
            (&flat, 0)
        }
    };
    let shape = array.shape();
    call.elements(shape)?;
    let size = shape[axis];
    call.elements(&[size])?;
    // The elements of the first slice, and how far apart the slices are.
    let steps = strides(shape);
    let mut slice = shape.to_vec();
    slice[axis] = 1;
    let others = match count(shape) {
        // Slices of no elements are all the same.
        Some(0) => Vec::new(),
        _ => walk(&slice, 0, &signed(steps.clone())),
    };
    // The places of the slices, sorted, and where in that list each group of the same ones starts.
    // The first place of a group comes first: the sort is stable.
    let sorted = |order: &dyn Fn(usize, usize) -> Ordering| {
        let compare = |i: &usize, j: &usize| {
            let pairs = others.iter();
            let mut orders = pairs.map(|at| order(at + i * steps[axis], at + j * steps[axis]));
            orders.find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
        };
        let mut places: Vec<usize> = (0..size).collect();
        places.sort_by(compare);
        let starts = |i: &usize| *i == 0 || compare(&places[i - 1], &places[*i]).is_ne();
        let starts: Vec<usize> = (0..size).filter(starts).collect();
        (places, starts)
    };
    let (places, starts) = match array.strings() {
        Some(v) => sorted(&|i, j| v[i].cmp(&v[j])),
        None => match call.numbers(array)? {
            Numbers::Floats(v) => sorted(&|i, j| compared(v[i], v[j])),
            Numbers::Integers(v) => sorted(&|i, j| v[i].cmp(&v[j])),
        },
    };
    let group = |i: usize| &places[starts[i]..starts.get(i + 1).copied().unwrap_or(size)];
    // The groups as they come out.
    let mut groups: Vec<usize> = (0..starts.len()).collect();
    if !sorts {
        groups.sort_by_key(|i| group(*i)[0]);
    }
    let mut inverse = vec![0i64; size];
    for (at, i) in groups.iter().enumerate() {
        group(*i)
            .iter()
            .for_each(|place| inverse[*place] = at as i64);
    }
    let mut made = shape.to_vec();
    made[axis] = groups.len();
    let total = call.elements(&made)?;
    let mut offsets = Vec::new();
    if total > 0 {
        // Within the first slice, for every group.
        let mut within = signed(steps.clone());
        within[axis] = 0;
        let along = strides(&made)[axis];
        let elements = walk(&made, 0, &within).into_iter().enumerate();
        offsets = elements
            .map(|(at, first)| first + group(groups[at / along % groups.len()])[0] * steps[axis])
            .collect();
    }
    let list = |v: &[i64]| Array::new(&[v.len()], v).map(Value::from);
    let firsts: Vec<i64> = groups.iter().map(|i| group(*i)[0] as i64).collect();
    let counts: Vec<i64> = groups.iter().map(|i| group(*i).len() as i64).collect();
    Ok(vec![
        call.take(array, made, &offsets, None)?.into(),
        list(&firsts)?,
        list(&inverse)?,
        list(&counts)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::ElementType;
    use crate::onnx::cpu::tests::{
        HUGE, bits, counting, empty, line, needs_room, refused, run, run_in, strings, value, wrong,
    };
    use crate::onnx::testing::Attr;

    /// The values and the places of a TopK of the last operator set.
    fn top(x: Value, k: i64, attributes: &[Attr]) -> Result<[Value; 2]> {
        let made = run_in(4 << 30, 24, "TopK", &[x, line(&[k])], attributes, 2)?;
        Ok(made.try_into().expect("two outputs"))
    }

    /// Y, the first places, the group of each place and the counts.
    fn uniques(x: Value, attributes: &[Attr]) -> [Value; 4] {
        let made = run_in(4 << 30, 11, "Unique", &[x], attributes, 4).unwrap();
        made.try_into().expect("four outputs")
    }

    fn found(y: Value, firsts: &[i64], groups: &[i64], counts: &[i64]) -> [Value; 4] {
        [y, line(firsts), line(groups), line(counts)]
    }

    const SMALLEST: Attr = Attr::Int("largest", 0);
    const UNSORTED: Attr = Attr::Int("sorted", 0);

    #[test]
    fn top_k_has_its_k_where_the_operator_set_says() {
        let x = || line(&[1f32, 3., 2.]);
        let k = || Attr::Int("k", 2);
        for opset in [7, 9] {
            let made = run_in(1 << 20, opset, "TopK", &[x()], &[k()], 2).unwrap();
            assert_eq!(made, [line(&[3f32, 2.]), line(&[1i64, 2])]);
            let message = wrong(opset, "TopK", &[x(), line(&[2i64])], &[]);
            assert!(message.contains("takes at most 1"), "{message}");
            let message = wrong(opset, "TopK", &[x()], &[]);
            assert!(message.contains("no k"), "{message}");
        }
        for opset in [10, 11, 24] {
            let given = [x(), line(&[2i64])];
            let made = run_in(1 << 20, opset, "TopK", &given, &[], 2).unwrap();
            assert_eq!(made, [line(&[3f32, 2.]), line(&[1i64, 2])]);
            let message = wrong(opset, "TopK", &given, &[k()]);
            assert!(message.contains("no attribute k"), "{message}");
            wrong(opset, "TopK", &[x()], &[]);
        }
    }

    #[test]
    fn largest_and_sorted_are_of_operator_set_11() {
        let given = [line(&[1f32, 3., 2.]), line(&[1i64])];
        for name in ["largest", "sorted"] {
            for on in [0, 1] {
                run(11, "TopK", &given, &[Attr::Int(name, on)]).unwrap();
                let message = wrong(10, "TopK", &given, &[Attr::Int(name, on)]);
                assert!(message.contains(name), "{message}");
                let old = [Attr::Int("k", 1), Attr::Int(name, on)];
                let message = wrong(9, "TopK", &given[..1], &old);
                assert!(message.contains(name), "{message}");
            }
            wrong(11, "TopK", &given, &[Attr::Int(name, 2)]);
        }
    }

    #[test]
    fn of_equal_elements_the_first_comes_first() {
        let x = || line(&[1f32, 2., 1., 2., 0.]);
        let wanted = [line(&[2f32, 2., 1.]), line(&[1i64, 3, 0])];
        assert_eq!(top(x(), 3, &[]).unwrap(), wanted);
        // Any order is right without sorted: it is the same one.
        assert_eq!(top(x(), 3, &[UNSORTED]).unwrap(), wanted);
        let wanted = [line(&[0f32, 1., 1., 2.]), line(&[4i64, 0, 2, 1])];
        assert_eq!(top(x(), 4, &[SMALLEST]).unwrap(), wanted);
        // The zeros are equal, and keep their signs.
        let wanted = [line(&[0f32, -0., 0.]), line(&[0i64, 1, 2])];
        for attributes in [&[][..], &[SMALLEST]] {
            let zeros = line(&[0f32, -0., 0.]);
            assert_eq!(top(zeros, 3, attributes).unwrap(), wanted);
        }
        // More of them than a sort does by insertion.
        let places: Vec<i64> = (0..500).map(|i| 2 * i).collect();
        let x = [1u8, 0].repeat(500);
        let wanted = [line(&[1u8; 500]), line(&places)];
        assert_eq!(top(line(&x), 500, &[]).unwrap(), wanted);
    }

    #[test]
    fn a_k_is_of_the_axis() {
        for k in [4, -1, 1 << 32, i64::MIN, i64::MAX] {
            let given = [counting(&[4, 3]), line(&[k])];
            let message = wrong(11, "TopK", &given, &[]);
            assert!(message.contains(&format!("k of {k} ")), "{message}");
            wrong(9, "TopK", &given[..1], &[Attr::Int("k", k)]);
        }
        let made = top(counting(&[2, 3]), 0, &[]).unwrap();
        assert_eq!(made, [empty(&[2, 0]), value::<i64>(&[2, 0], &[])]);
        // All of them, and those of an empty tensor.
        let made = top(counting(&[3]), 3, &[]).unwrap();
        assert_eq!(made, [line(&[2f32, 1., 0.]), line(&[2i64, 1, 0])]);
        let axis = [Attr::Int("axis", 1)];
        let made = top(empty(&[HUGE, HUGE, 0]), 7, &axis).unwrap();
        let shape = [HUGE, 7, 0];
        assert_eq!(made, [empty(&shape), value::<i64>(&shape, &[])]);
        let made = top(empty(&[2, 0]), 0, &[]).unwrap();
        assert_eq!(made, [empty(&[2, 0]), value::<i64>(&[2, 0], &[])]);
        assert!(top(empty(&[2, 0]), 1, &[]).is_err());
    }

    #[test]
    fn a_k_is_one_integer() {
        let x = || counting(&[3]);
        for k in [line::<i64>(&[]), line(&[1i64, 1]), line(&vec![1i64; 1000])] {
            let message = wrong(11, "TopK", &[x(), k], &[]);
            assert!(message.contains("needs one value"), "{message}");
            assert!(message.len() < 200, "{message}");
        }
        wrong(11, "TopK", &[x(), line(&[1f32])], &[]);
    }

    #[test]
    fn a_nan_is_the_largest() {
        // Two that differ in their bits, which stay as they are.
        let [quiet, other] = [f32::NAN, f32::from_bits(0xffa0_0001)];
        let x = || line(&[1., other, f32::INFINITY, quiet, f32::NEG_INFINITY]);
        let wanted = [line(&[other, quiet, f32::INFINITY]), line(&[1i64, 3, 2])];
        assert_eq!(top(x(), 3, &[]).unwrap(), wanted);
        let wanted = [
            line(&[f32::NEG_INFINITY, 1., f32::INFINITY, other]),
            line(&[4i64, 0, 2, 1]),
        ];
        assert_eq!(top(x(), 4, &[SMALLEST]).unwrap(), wanted);
    }

    #[test]
    fn integers_that_one_f64_would_hold_are_told_apart() {
        const LARGE: i64 = 1 << 53;
        let x = || line(&[LARGE, LARGE + 1, -LARGE - 1, -LARGE]);
        let wanted = [line(&[LARGE + 1, LARGE]), line(&[1i64, 0])];
        assert_eq!(top(x(), 2, &[]).unwrap(), wanted);
        let wanted = [line(&[-LARGE - 1, -LARGE]), line(&[2i64, 3])];
        assert_eq!(top(x(), 2, &[SMALLEST]).unwrap(), wanted);
        // The largest of uint64 is no negative number.
        let made = top(line(&[1, u64::MAX - 1, u64::MAX]), 2, &[]).unwrap();
        assert_eq!(made, [line(&[u64::MAX, u64::MAX - 1]), line(&[2i64, 1])]);
        let sorted = line(&[-LARGE - 1, -LARGE, LARGE, LARGE + 1]);
        let wanted = found(sorted, &[2, 3, 0, 1], &[2, 3, 0, 1], &[1; 4]);
        assert_eq!(uniques(x(), &[]), wanted);
    }

    #[test]
    fn top_k_goes_along_any_axis() {
        let x = || value(&[2, 3], &[5i32, 1, 3, 4, 2, 6]);
        for axis in [0, -2] {
            let made = top(x(), 1, &[Attr::Int("axis", axis)]).unwrap();
            let shape = [1, 3];
            let wanted = [value(&shape, &[5i32, 2, 6]), value(&shape, &[0i64, 1, 1])];
            assert_eq!(made, wanted);
        }
        let last = [
            value(&[2, 2], &[5i32, 3, 6, 4]),
            value(&[2, 2], &[0i64, 2, 2, 0]),
        ];
        // Without an axis it is the last one.
        for attributes in [&[][..], &[Attr::Int("axis", 1)], &[Attr::Int("axis", -1)]] {
            assert_eq!(top(x(), 2, attributes).unwrap(), last);
        }
        // One with axes on both sides.
        let made = top(counting(&[2, 3, 2]), 2, &[Attr::Int("axis", 1)]).unwrap();
        let wanted = [
            value(&[2, 2, 2], &[4f32, 5., 2., 3., 10., 11., 8., 9.]),
            value(&[2, 2, 2], &[2i64, 2, 1, 1, 2, 2, 1, 1]),
        ];
        assert_eq!(made, wanted);
        for axis in [2, -3, i64::MIN, i64::MAX] {
            assert!(top(x(), 1, &[Attr::Int("axis", axis)]).is_err());
        }
        assert!(top(counting(&[]), 1, &[]).is_err());
    }

    #[test]
    fn top_k_refuses_what_has_no_order() {
        for x in [line(&[true, false]), strings(&["a", "b"])] {
            wrong(11, "TopK", &[x, line(&[1i64])], &[]);
        }
        // complex128.
        let x = bits(ElementType::Other(15), &[0; 32]);
        refused(11, "TopK", &[x.clone(), line(&[1i64])], &[]);
        refused(11, "Unique", &[x], &[]);
    }

    #[test]
    fn unique_flattens_without_an_axis() {
        let x = value(&[2, 3], &[2f32, 1., 1., 3., 4., 3.]);
        let wanted = found(
            line(&[1f32, 2., 3., 4.]),
            &[1, 0, 3, 4],
            &[1, 0, 0, 2, 3, 2],
            &[2, 1, 2, 1],
        );
        assert_eq!(uniques(x, &[]), wanted);
        let wanted = found(line(&[7f32]), &[0], &[0], &[1]);
        assert_eq!(uniques(value(&[], &[7f32]), &[]), wanted);
        let wanted = found(line(&[false, true]), &[1, 0], &[1, 0, 1], &[1, 2]);
        assert_eq!(uniques(line(&[true, false, true]), &[]), wanted);
    }

    #[test]
    fn slices_compare_from_their_first_element_on() {
        // By the last element first, or by a sum, the order is another one.
        let rows = [[1i32, 9], [2, 0], [1, 3], [2, 0], [1, 9]];
        let wanted = |shape: &[usize], y: &[i32]| {
            found(value(shape, y), &[2, 0, 1], &[1, 2, 0, 2, 1], &[1, 2, 2])
        };
        for axis in [0, -2] {
            let made = uniques(value(&[5, 2], &rows.concat()), &[Attr::Int("axis", axis)]);
            assert_eq!(made, wanted(&[3, 2], &[1, 3, 1, 9, 2, 0]));
        }
        let across: Vec<i32> = (0..2).flat_map(|i| rows.map(|row| row[i])).collect();
        for axis in [1, -1] {
            let made = uniques(value(&[2, 5], &across), &[Attr::Int("axis", axis)]);
            assert_eq!(made, wanted(&[2, 3], &[1, 1, 2, 3, 9, 0]));
        }
        // The middle one of three: 0 1 4 5, 2 3 6 7, and the first again.
        let x = value(&[2, 3, 2], &[0i32, 1, 2, 3, 0, 1, 4, 5, 6, 7, 4, 5]);
        let y = value(&[2, 2, 2], &[0i32, 1, 2, 3, 4, 5, 6, 7]);
        let made = uniques(x, &[Attr::Int("axis", 1)]);
        assert_eq!(made, found(y, &[0, 1], &[0, 1, 0], &[2, 1]));
        for axis in [2, -3, i64::MIN, i64::MAX] {
            let axis = [Attr::Int("axis", axis)];
            wrong(11, "Unique", &[counting(&[2, 2])], &axis);
        }
        wrong(11, "Unique", &[counting(&[])], &[Attr::Int("axis", 0)]);
    }

    #[test]
    fn y_has_the_bits_of_the_first_of_equal_ones() {
        for zeros in [[0f32, -0.], [-0., 0.]] {
            let made = uniques(line(&zeros), &[]);
            assert_eq!(made, found(line(&zeros[..1]), &[0], &[0, 0], &[2]));
        }
        // Rows that differ in the sign of their zeros alone.
        let made = uniques(
            value(&[2, 2], &[-0f64, 1., 0., 1.]),
            &[Attr::Int("axis", 0)],
        );
        let wanted = found(value(&[1, 2], &[-0f64, 1.]), &[0], &[0, 0], &[2]);
        assert_eq!(made, wanted);
    }

    #[test]
    fn all_nans_are_one() {
        let [first, other] = [f32::from_bits(0xffa0_0001), f32::NAN];
        let x = line(&[first, 1., other, f32::INFINITY, first]);
        let wanted = found(
            line(&[1., f32::INFINITY, first]),
            &[1, 3, 0],
            &[2, 0, 2, 1, 2],
            &[1, 1, 3],
        );
        assert_eq!(uniques(x, &[]), wanted);
        // float16: two NaNs around a 1.
        let x = bits(ElementType::Float16, &[1, 0x7d, 0, 0x3c, 0, 0xfe]);
        let y = bits(ElementType::Float16, &[0, 0x3c, 1, 0x7d]);
        assert_eq!(uniques(x, &[]), found(y, &[1, 0], &[1, 0, 1], &[1, 2]));
    }

    #[test]
    fn unsorted_keeps_the_order_of_first_places() {
        let x = line(&[3i64, 1, 3, 2, 1, 3]);
        let wanted = found(
            line(&[3i64, 1, 2]),
            &[0, 1, 3],
            &[0, 1, 0, 2, 1, 0],
            &[3, 2, 1],
        );
        assert_eq!(uniques(x, &[UNSORTED]), wanted);
        let x = value(&[2, 3], &[5i64, 4, 5, 0, 1, 0]);
        let y = value(&[2, 2], &[5i64, 4, 0, 1]);
        let made = uniques(x, &[Attr::Int("axis", 1), UNSORTED]);
        assert_eq!(made, found(y, &[0, 1], &[0, 1, 0], &[2, 1]));
        wrong(11, "Unique", &[counting(&[2])], &[Attr::Int("sorted", 2)]);
    }

    #[test]
    fn a_node_may_ask_for_fewer_outputs() {
        let x = [line(&[2f32, 1., 2.])];
        let all = uniques(x[0].clone(), &[]);
        for outputs in 1..4 {
            let made = run_in(1 << 20, 11, "Unique", &x, &[], outputs).unwrap();
            assert_eq!(made, all[..outputs]);
        }
    }

    #[test]
    fn strings_sort_by_their_bytes() {
        let x = strings(&["b", "é", "B", "", "ab", "b", "z"]);
        let wanted = found(
            strings(&["", "B", "ab", "b", "z", "é"]),
            &[3, 2, 4, 0, 6, 1],
            &[3, 5, 1, 0, 2, 3, 4],
            &[1, 1, 1, 2, 1, 1],
        );
        assert_eq!(uniques(x, &[]), wanted);
    }

    #[test]
    fn unique_of_strings_along_an_axis() {
        let table = |shape: &[usize], v: &[&str]| {
            let line = strings(v);
            Value::from(line.array().unwrap().reshaped(shape.to_vec()))
        };
        let x = || table(&[3, 2], &["b", "a", "a", "z", "b", "a"]);
        let axis = Attr::Int("axis", 0);
        let y = table(&[2, 2], &["a", "z", "b", "a"]);
        let wanted = found(y, &[1, 0], &[1, 0, 1], &[1, 2]);
        assert_eq!(uniques(x(), &[axis]), wanted);
        let y = table(&[3, 2], &["a", "b", "z", "a", "a", "b"]);
        let wanted = found(y, &[1, 0], &[1, 0], &[1, 1]);
        assert_eq!(uniques(x(), &[Attr::Int("axis", 1)]), wanted);
    }

    #[test]
    fn unique_of_nothing() {
        for x in [empty(&[0]), empty(&[HUGE, 0, HUGE])] {
            assert_eq!(uniques(x, &[]), found(empty(&[0]), &[], &[], &[]));
        }
        assert_eq!(
            uniques(strings(&[]), &[]),
            found(strings(&[]), &[], &[], &[])
        );
        for sorted in [0, 1] {
            // No slices.
            let attributes = |axis| [Attr::Int("axis", axis), Attr::Int("sorted", sorted)];
            let made = uniques(empty(&[HUGE, 0, HUGE]), &attributes(1));
            assert_eq!(made, found(empty(&[HUGE, 0, HUGE]), &[], &[], &[]));
            // None, of a size that has no room.
            let made = uniques(empty(&[HUGE, 0]), &attributes(1));
            assert_eq!(made, found(empty(&[HUGE, 0]), &[], &[], &[]));
            // Slices of nothing.
            let made = uniques(empty(&[0, 3, HUGE, HUGE]), &attributes(1));
            let y = empty(&[0, 1, HUGE, HUGE]);
            assert_eq!(made, found(y, &[0], &[0, 0, 0], &[3]));
        }
    }

    #[test]
    fn sorting_needs_room() {
        let axis = |axis| [Attr::Int("axis", axis)];
        let k = || line(&[0i64]);
        // The elements are all copied, also for a k of 0.
        needs_room(100 * 15, 11, "TopK", &[counting(&[100]), k()], &[]);
        needs_room(100 * 15, 11, "Unique", &[counting(&[100])], &[]);
        // One slice, of many elements.
        needs_room(100 * 15, 11, "Unique", &[counting(&[1, 100])], &axis(0));
        // No elements, and many places.
        needs_room(100 * 15, 11, "Unique", &[empty(&[0, 100])], &axis(1));
        let made = run_in(1 << 20, 11, "Unique", &[empty(&[0, HUGE])], &axis(1), 4);
        assert!(matches!(made, Err(Error::Unsupported(_))));
        // Few strings, and long ones.
        needs_room(
            5000,
            11,
            "Unique",
            &[strings(&["a".repeat(5000).as_str()])],
            &[],
        );
    }

    #[test]
    fn the_groups_of_unique_have_room() {
        // The room counts what is asked for: how large the lists really are does not show here.
        const TOTAL: usize = 10_000;
        // All in groups of their own, in reverse, and all in one.
        let apart: Vec<i64> = (0..TOTAL as i64).rev().collect();
        for x in [line(&apart), line(&[7i64; TOTAL])] {
            for sorted in [0, 1] {
                let attributes = [Attr::Int("sorted", sorted)];
                let unique = |bytes: usize| {
                    let memory = (TOTAL * bytes) as u64;
                    run_in(
                        memory,
                        11,
                        "Unique",
                        std::slice::from_ref(&x),
                        &attributes,
                        4,
                    )
                };
                unique(100).unwrap();
                let message = unique(15).unwrap_err().to_string();
                assert!(message.contains("this run may take"), "{message}");
            }
        }
    }
}
