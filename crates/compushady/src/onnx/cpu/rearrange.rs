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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::ElementType;
    use crate::onnx::cpu::tests::{
        HUGE, bits, counting, empty, line, made, needs_room, run, strings, value, wrong,
    };
    use crate::onnx::testing::Attr;

    fn shaped(value: Value, shape: &[usize]) -> Value {
        value.array().unwrap().reshaped(shape.to_vec()).into()
    }

    /// `n` elements of types that are not computed with, or lose bits when they are: strings,
    /// bools, signalling NaNs, large integers, float8 and complex128.
    fn odd_types(n: usize) -> [Value; 6] {
        let texts: Vec<String> = (0..n).map(|i| format!("text {i}")).collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let count = |i: usize| i as u8 + 1;
        let nans = (0..n).flat_map(|i| (0x7f800001 + i as u32).to_le_bytes());
        [
            strings(&texts),
            line(&(0..n).map(|i| i % 3 == 0).collect::<Vec<_>>()),
            bits(ElementType::Float32, &nans.collect::<Vec<_>>()),
            line(&(0..n).map(|i| i64::MAX - i as i64).collect::<Vec<_>>()),
            bits(
                ElementType::Other(17),
                &(0..n).map(count).collect::<Vec<_>>(),
            ),
            bits(
                ElementType::Other(15),
                &(0..16 * n).map(count).collect::<Vec<_>>(),
            ),
        ]
    }

    /// The node moves elements of every type as it moves int64 that say where they were. Where it
    /// fills in a 0, the others have a 0 or an empty string.
    fn moves_any_type(opset: i64, op: &str, shape: &[usize], more: &[Value], attributes: &[Attr]) {
        let given = |x: Value| [&[x], more].concat();
        let n = shape.iter().product();
        // From 1 on: a 0 is one that is filled in.
        let from = shaped(line(&(1..=n as i64).collect::<Vec<_>>()), shape);
        let (made, from) = made::<i64>(opset, op, &given(from), attributes);
        let from: Vec<usize> = from.iter().map(|at| (at - 1) as usize).collect();
        for x in odd_types(n) {
            let found = run(opset, op, &given(shaped(x.clone(), shape)), attributes).unwrap();
            let wanted = x.array().unwrap().take(made.clone(), &from, None);
            assert_eq!(found, wanted, "{op}");
        }
    }

    #[test]
    fn combined_takes_every_place_with_every_other() {
        let places = [vec![Some(1), None], vec![Some(2), Some(0)]];
        let none = usize::MAX;
        assert_eq!(combined(&[2, 3], &places), [5, 3, none, none]);
        assert_eq!(combined(&[2, 3], &[vec![Some(1)], vec![]]), [0usize; 0]);
        assert_eq!(combined(&[], &[]), [0]);
    }

    fn trilu(x: Value, k: Option<i64>, upper: i64) -> Vec<f32> {
        let mut given = vec![x];
        given.extend(k.map(|k| value(&[], &[k])));
        made(14, "Trilu", &given, &[Attr::Int("upper", upper)]).1
    }

    #[test]
    fn trilu_keeps_a_triangle_of_each_matrix() {
        let x = || value(&[2, 3], &[1f32, 2., 3., 4., 5., 6.]);
        assert_eq!(trilu(x(), None, 1), [1., 2., 3., 0., 5., 6.]);
        assert_eq!(trilu(x(), None, 0), [1., 0., 0., 4., 5., 0.]);
        assert_eq!(trilu(x(), Some(1), 1), [0., 2., 3., 0., 0., 6.]);
        assert_eq!(trilu(x(), Some(1), 0), [1., 2., 0., 4., 5., 6.]);
        assert_eq!(trilu(x(), Some(-1), 1), [1., 2., 3., 4., 5., 6.]);
        assert_eq!(trilu(x(), Some(-1), 0), [0., 0., 0., 4., 0., 0.]);
        // The upper one if nothing is said.
        let found = made::<f32>(14, "Trilu", &[x()], &[]);
        assert_eq!(found, (vec![2, 3], vec![1., 2., 3., 0., 5., 6.]));
        let two = value(&[2, 2, 1], &[1f32, 2., 3., 4.]);
        assert_eq!(trilu(two, None, 1), [1., 0., 3., 0.]);
        assert_eq!(trilu(empty(&[0, HUGE, HUGE]), None, 1), [0f32; 0]);
        assert_eq!(trilu(empty(&[HUGE, HUGE, 0]), None, 0), [0f32; 0]);
    }

    #[test]
    fn trilu_takes_any_k() {
        let x = || value(&[2, 2], &[1f32, 2., 3., 4.]);
        for (k, upper) in [(i64::MIN, 1), (i64::MAX, 0)] {
            assert_eq!(trilu(x(), Some(k), upper), [1., 2., 3., 4.]);
            assert_eq!(trilu(x(), Some(k), 1 - upper), [0.; 4]);
        }
        let one = [x(), line(&[1i64])];
        assert_eq!(made::<f32>(14, "Trilu", &one, &[]).1, [0., 2., 0., 0.]);
        for k in [line::<i64>(&[]), line(&[0i64; 1000]), line(&[1f32])] {
            let message = wrong(14, "Trilu", &[x(), k], &[]);
            assert!(message.len() < 200, "{message}");
        }
    }

    #[test]
    fn trilu_refuses_what_is_no_matrix() {
        for x in [counting(&[]), counting(&[2])] {
            let message = wrong(14, "Trilu", &[x], &[]);
            assert!(message.contains("an input of"), "{message}");
        }
        wrong(14, "Trilu", &[counting(&[1, 1])], &[Attr::Int("upper", 2)]);
    }

    #[test]
    fn the_empty_triangle_of_strings_has_empty_strings() {
        let x = shaped(strings(&["a", "b", "c", "d"]), &[2, 2]);
        let found = run(14, "Trilu", &[x], &[]).unwrap();
        assert_eq!(found.strings().unwrap(), ["a", "b", "", "d"]);
    }

    #[test]
    fn tile_repeats_each_dimension() {
        let tile =
            |repeats: &[i64]| made::<f32>(13, "Tile", &[counting(&[2, 2]), line(repeats)], &[]);
        assert_eq!(tile(&[1, 1]), (vec![2, 2], vec![0., 1., 2., 3.]));
        let wanted = vec![0., 1., 0., 1., 2., 3., 2., 3.];
        assert_eq!(tile(&[1, 2]), (vec![2, 4], wanted));
        let wanted = vec![0., 1., 2., 3., 0., 1., 2., 3.];
        assert_eq!(tile(&[2, 1]), (vec![4, 2], wanted));
        assert_eq!(tile(&[0, 2]), (vec![0, 4], vec![]));
        assert_eq!(tile(&[2, 0]), (vec![4, 0], vec![]));
        let scalar = [counting(&[]), line::<i64>(&[])];
        assert_eq!(made::<f32>(13, "Tile", &scalar, &[]), (vec![], vec![0.]));
        // One axis is long, and there is nothing in it.
        let given = [empty(&[0, 1]), line(&[1, HUGE as i64])];
        assert_eq!(made::<f32>(13, "Tile", &given, &[]).0, [0, HUGE]);
    }

    #[test]
    fn tile_refuses_wrong_repeats() {
        let x = || counting(&[2, 3]);
        for repeats in [&[][..], &[2], &[1, 1, 1], &[-1, 1], &[1, i64::MIN]] {
            let message = wrong(13, "Tile", &[x(), line(repeats)], &[]);
            assert!(message.contains("repeats"), "{message}");
        }
        wrong(13, "Tile", &[x(), line(&[1f32, 1.])], &[]);
        wrong(13, "Tile", &[x()], &[]);
        // Sizes that do not fit, on their own, together, and next to one of 0.
        for repeats in [[1, i64::MAX], [i64::MAX, 1], [1 << 62, 1 << 62]] {
            assert!(run(13, "Tile", &[x(), line(&repeats)], &[]).is_err());
        }
        let given = [empty(&[0, 3]), line(&[1, i64::MAX])];
        assert!(run(13, "Tile", &given, &[]).is_err());
    }

    fn blocks(op: &str, x: Value, size: i64, mode: &str) -> crate::Result<Value> {
        let attributes = [Attr::Int("blocksize", size), Attr::Str("mode", mode)];
        run(28, op, &[x], &attributes).map(Value::from)
    }

    #[test]
    fn depth_becomes_space() {
        for (mode, wanted) in [
            ("DCR", [0f32, 2., 4., 6., 1., 3., 5., 7.]),
            ("CRD", [0f32, 1., 2., 3., 4., 5., 6., 7.]),
        ] {
            let found = blocks("DepthToSpace", counting(&[1, 8, 1, 1]), 2, mode);
            assert_eq!(found.unwrap(), value(&[1, 2, 2, 2], &wanted), "{mode}");
        }
        // Two columns: the blocks are next to each other.
        let found = blocks("DepthToSpace", counting(&[1, 4, 1, 2]), 2, "DCR");
        let wanted = [0f32, 2., 1., 3., 4., 6., 5., 7.];
        assert_eq!(found.unwrap(), value(&[1, 1, 2, 4], &wanted));
        // Without a mode it is DCR.
        let two = [Attr::Int("blocksize", 2)];
        for opset in [7, 11] {
            let found = made::<f32>(opset, "DepthToSpace", &[counting(&[1, 8, 1, 1])], &two);
            assert_eq!(found.1, [0., 2., 4., 6., 1., 3., 5., 7.]);
        }
    }

    #[test]
    fn space_becomes_depth() {
        for (mode, wanted) in [
            ("DCR", [0f32, 4., 1., 5., 2., 6., 3., 7.]),
            ("CRD", [0f32, 1., 2., 3., 4., 5., 6., 7.]),
        ] {
            let found = blocks("SpaceToDepth", counting(&[1, 2, 2, 2]), 2, mode);
            assert_eq!(found.unwrap(), value(&[1, 8, 1, 1], &wanted), "{mode}");
        }
        let two = [Attr::Int("blocksize", 2)];
        let found = made::<f32>(13, "SpaceToDepth", &[counting(&[1, 2, 2, 2])], &two);
        assert_eq!(found.1, [0., 4., 1., 5., 2., 6., 3., 7.]);
    }

    #[test]
    fn depth_and_space_undo_each_other() {
        for mode in ["DCR", "CRD"] {
            for size in [1, 2, 3] {
                let b = size as usize;
                let deep = counting(&[2, 2 * b * b, 3, 2]);
                let wide = blocks("DepthToSpace", deep.clone(), size, mode).unwrap();
                assert_eq!(wide.array().unwrap().shape(), [2, 2, 3 * b, 2 * b]);
                assert_eq!(blocks("SpaceToDepth", wide, size, mode).unwrap(), deep);
            }
        }
    }

    #[test]
    fn a_mode_is_of_its_operator_set() {
        for (op, since) in [("DepthToSpace", 11), ("SpaceToDepth", 28)] {
            let x = [counting(&[1, 4, 2, 2])];
            let attributes = [Attr::Int("blocksize", 2), Attr::Str("mode", "DCR")];
            run(since, op, &x, &attributes).unwrap();
            let message = wrong(since - 1, op, &x, &attributes);
            assert!(message.contains("no attribute mode"), "{message}");
            let attributes = [Attr::Int("blocksize", 2), Attr::Str("mode", "RCD")];
            let message = wrong(28, op, &x, &attributes);
            assert!(message.contains("unknown mode"), "{message}");
        }
    }

    #[test]
    fn blocks_must_divide() {
        for op in ["DepthToSpace", "SpaceToDepth"] {
            let refused = |x: Value, size: i64| {
                let error = blocks(op, x, size, "DCR").unwrap_err();
                assert!(matches!(error, crate::Error::Value(_)), "{error}");
            };
            // 3 divides neither the depth nor the space, and the largest are not even squared.
            for size in [0, -1, -2, 3, 1 << 31, i64::MIN, i64::MAX] {
                refused(counting(&[1, 4, 4, 4]), size);
            }
            for shape in [&[][..], &[4], &[4, 4, 4], &[1, 4, 4, 4, 1]] {
                refused(counting(shape), 2);
            }
            wrong(28, op, &[counting(&[1, 4, 4, 4])], &[]);
            // Of nothing.
            for size in [0, i64::MAX] {
                refused(empty(&[1, 0, 0, 0]), size);
            }
        }
        // Each side of the space, and a depth that only one side of a block divides.
        assert!(blocks("SpaceToDepth", counting(&[1, 1, 2, 3]), 2, "DCR").is_err());
        assert!(blocks("SpaceToDepth", counting(&[1, 1, 3, 2]), 2, "DCR").is_err());
        assert!(blocks("DepthToSpace", counting(&[1, 2, 2, 2]), 2, "DCR").is_err());
    }

    #[test]
    fn blocks_of_huge_empty_tensors() {
        for mode in ["DCR", "CRD"] {
            let found = blocks("DepthToSpace", empty(&[0, HUGE, HUGE, HUGE]), 2, mode);
            let wanted = [0, HUGE / 4, 2 * HUGE, 2 * HUGE];
            assert_eq!(found.unwrap(), empty(&wanted));
            let found = blocks("SpaceToDepth", empty(&[0, HUGE, HUGE, HUGE]), 2, mode);
            let wanted = [0, 4 * HUGE, HUGE / 2, HUGE / 2];
            assert_eq!(found.unwrap(), empty(&wanted));
            // Blocks larger than what is there.
            let found = blocks("DepthToSpace", empty(&[1, 0, 1, 1]), 1 << 10, mode);
            assert_eq!(found.unwrap(), empty(&[1, 0, 1 << 10, 1 << 10]));
        }
    }

    fn reversed(x: Value, lengths: &[i64], [batch, time]: [i64; 2]) -> crate::Result<Value> {
        let attributes = [Attr::Int("batch_axis", batch), Attr::Int("time_axis", time)];
        run(10, "ReverseSequence", &[x, line(lengths)], &attributes).map(Value::from)
    }

    #[test]
    fn sequences_are_reversed_in_either_order_of_axes() {
        let wanted = value(&[3, 2], &[4f32, 3., 2., 1., 0., 5.]);
        let found = reversed(counting(&[3, 2]), &[3, 2], [1, 0]).unwrap();
        assert_eq!(found, wanted);
        // These are the axes if nothing is said.
        let given = [counting(&[3, 2]), line(&[3i64, 2])];
        let found = run(10, "ReverseSequence", &given, &[]).unwrap();
        assert_eq!(Value::from(found), wanted);
        let found = reversed(counting(&[2, 3]), &[3, 2], [0, 1]).unwrap();
        assert_eq!(found, value(&[2, 3], &[2f32, 1., 0., 4., 3., 5.]));
        // The elements of a step stay together.
        let found = reversed(counting(&[2, 2, 2]), &[1, 2], [0, 1]).unwrap();
        let wanted = value(&[2, 2, 2], &[0f32, 1., 2., 3., 6., 7., 4., 5.]);
        assert_eq!(found, wanted);
        let none = || empty(&[2, 0, HUGE, HUGE]);
        assert_eq!(reversed(none(), &[0, 0], [0, 1]).unwrap(), none());
    }

    #[test]
    fn sequences_of_0_and_1_do_not_change() {
        let x = || counting(&[2, 3]);
        assert_eq!(reversed(x(), &[0, 1], [0, 1]).unwrap(), x());
        assert_eq!(reversed(x(), &[1, 0, 1], [1, 0]).unwrap(), x());
    }

    #[test]
    fn reverse_sequence_refuses_wrong_lengths_and_axes() {
        let refused = |x: Value, lengths: &[i64], axes: [i64; 2]| {
            let error = reversed(x, lengths, axes).unwrap_err();
            assert!(matches!(error, crate::Error::Value(_)), "{error}");
        };
        for length in [4, -1, i64::MIN, i64::MAX] {
            refused(counting(&[2, 3]), &[1, length], [0, 1]);
            refused(empty(&[2, 3, 0]), &[1, length], [0, 1]);
        }
        for axes in [
            [0, 0],
            [1, 1],
            [0, 2],
            [2, 0],
            [-2, 1],
            [i64::MAX, i64::MIN],
        ] {
            refused(counting(&[2, 2, 2]), &[1, 1], axes);
        }
        refused(counting(&[2, 3]), &[1], [0, 1]);
        refused(counting(&[2, 3]), &[1; 3], [0, 1]);
        refused(counting(&[2]), &[1, 1], [0, 1]);
        let lengths = value(&[2, 1], &[1i64, 1]);
        wrong(10, "ReverseSequence", &[counting(&[1, 2]), lengths], &[]);
        let lengths = line(&[1f32, 1.]);
        wrong(10, "ReverseSequence", &[counting(&[1, 2]), lengths], &[]);
    }

    fn centered(x: Value, shape: &[i64], axes: Option<&[i64]>) -> crate::Result<Value> {
        let attributes: Vec<Attr> = axes
            .map(|axes| Attr::Ints("axes", axes))
            .into_iter()
            .collect();
        run(18, "CenterCropPad", &[x, line(shape)], &attributes).map(Value::from)
    }

    #[test]
    fn the_odd_one_is_cut_and_added_at_the_end() {
        let five = || line(&[1f32, 2., 3., 4., 5.]);
        for (size, wanted) in [
            (5, &[1f32, 2., 3., 4., 5.][..]),
            (4, &[1., 2., 3., 4.]),
            (3, &[2., 3., 4.]),
            (2, &[2., 3.]),
            (0, &[]),
            (6, &[1., 2., 3., 4., 5., 0.]),
            (7, &[0., 1., 2., 3., 4., 5., 0.]),
            (8, &[0., 1., 2., 3., 4., 5., 0., 0.]),
        ] {
            assert_eq!(centered(five(), &[size], None).unwrap(), line(wanted));
        }
    }

    #[test]
    fn center_crop_pad_cuts_and_pads_in_one_go() {
        let x = || value(&[1, 3], &[1f32, 2., 3.]);
        let wanted = value(&[3, 1], &[0f32, 2., 0.]);
        assert_eq!(centered(x(), &[3, 1], None).unwrap(), wanted);
        assert_eq!(centered(x(), &[1, 3], Some(&[-1, 0])).unwrap(), wanted);
        // An axis that is not named stays.
        let wanted = value(&[1, 2], &[1f32, 2.]);
        assert_eq!(centered(x(), &[2], Some(&[1])).unwrap(), wanted);
        assert_eq!(centered(x(), &[], Some(&[])).unwrap(), x());
        let scalar = value(&[], &[1f32]);
        assert_eq!(centered(scalar.clone(), &[], None).unwrap(), scalar);
        let text = run(18, "CenterCropPad", &[strings(&["a"]), line(&[2i64])], &[]);
        assert_eq!(text.unwrap().strings().unwrap(), ["a", ""]);
    }

    #[test]
    fn center_crop_pad_of_no_elements_gives_zeros() {
        let zeros = value(&[2, 2], &[0f32; 4]);
        assert_eq!(centered(empty(&[0, 3]), &[2, 2], None).unwrap(), zeros);
        assert_eq!(centered(empty(&[HUGE, 0]), &[2, 2], None).unwrap(), zeros);
        let huge = [HUGE as i64, 0];
        assert_eq!(
            centered(counting(&[1, 1]), &huge, None).unwrap(),
            empty(&[HUGE, 0])
        );
    }

    #[test]
    fn center_crop_pad_refuses_wrong_shapes_and_axes() {
        for (shape, axes) in [
            (&[-1, 1][..], None),
            (&[1, i64::MIN], None),
            (&[1], None),
            (&[1, 1, 1], None),
            (&[1, 1], Some(&[0, 0][..])),
            (&[1, 1], Some(&[0, -2])),
            (&[1], Some(&[2])),
            (&[1], Some(&[-3])),
            (&[1, 1], Some(&[1])),
        ] {
            let error = centered(counting(&[2, 2]), shape, axes).unwrap_err();
            assert!(matches!(error, crate::Error::Value(_)), "{error}");
        }
        wrong(18, "CenterCropPad", &[counting(&[1])], &[]);
        wrong(18, "CenterCropPad", &[counting(&[1]), line(&[1f32])], &[]);
        for shape in [[i64::MAX, 1], [1 << 62, 1 << 62]] {
            assert!(centered(counting(&[2, 2]), &shape, None).is_err());
        }
    }

    #[test]
    fn elements_of_any_type_move() {
        moves_any_type(14, "Trilu", &[2, 3], &[], &[]);
        moves_any_type(13, "Tile", &[2, 3], &[line(&[2i64, 2])], &[]);
        let two = [Attr::Int("blocksize", 2)];
        moves_any_type(13, "DepthToSpace", &[1, 4, 1, 2], &[], &two);
        moves_any_type(13, "SpaceToDepth", &[1, 1, 2, 4], &[], &two);
        let lengths = [line(&[2i64, 1, 0])];
        moves_any_type(10, "ReverseSequence", &[2, 3], &lengths, &[]);
        moves_any_type(18, "CenterCropPad", &[2, 3], &[line(&[4i64, 2])], &[]);
    }

    #[test]
    fn outputs_need_room() {
        // Room for the text of one string, not for more: each has 1000 bytes.
        let texts = |shape: &[usize]| {
            let n = shape.iter().product();
            shaped(strings(&vec!["x".repeat(1000).as_str(); n]), shape)
        };
        let two = [Attr::Int("blocksize", 2)];
        for (op, opset, long, short, more, attributes) in [
            ("Trilu", 14, [1, 1000, 1, 1], [1, 4, 1, 1], None, &[][..]),
            (
                "Tile",
                13,
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                Some(line(&[1i64, 1000, 1, 1])),
                &[],
            ),
            (
                "DepthToSpace",
                13,
                [1, 1000, 1, 1],
                [1, 4, 1, 1],
                None,
                &two,
            ),
            ("SpaceToDepth", 13, [1, 1, 2, 500], [1, 1, 2, 2], None, &two),
            (
                "ReverseSequence",
                10,
                [1000, 1, 1, 1],
                [4, 1, 1, 1],
                Some(line(&[2i64])),
                &[],
            ),
            (
                "CenterCropPad",
                18,
                [1, 1, 1, 1],
                [1, 4, 1, 1],
                Some(line(&[1i64, 1000, 1, 1])),
                &[],
            ),
        ] {
            let given = |x: Value| [x].into_iter().chain(more.clone()).collect::<Vec<_>>();
            needs_room(10_000, opset, op, &given(counting(&long)), attributes);
            if op != "Tile" && op != "CenterCropPad" {
                needs_room(3_000, opset, op, &given(texts(&short)), attributes);
            }
        }
        let given = [strings(&["x".repeat(1000).as_str()]), line(&[10i64])];
        needs_room(5_000, 13, "Tile", &given, &[]);
        let given = [texts(&[10]), line(&[8i64])];
        needs_room(5_000, 18, "CenterCropPad", &given, &[]);
    }
}
