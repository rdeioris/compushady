//! Resize, one axis after the other, in every mode ONNX has.

use super::{Call, Room, signed, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::graph::few_dimensions;
use crate::onnx::proto::AttributeType;
use crate::onnx::value::{Array, Numbers, Value};

/// How one axis is resized.
struct Axis {
    from: usize,
    to: usize,
    scale: f64,
    /// Start and end of the region of `tf_crop_and_resize`.
    region: [f64; 2],
}

/// The elements of an axis before the fraction of one is cut off, computed in f32 as onnxruntime
/// and a Session do: 10 times a scale of 0.7 is 7, and in f64 a little less.
fn scaled(from: usize, part: f64, scale: f64) -> f64 {
    f64::from(from as f32 * part as f32 * scale as f32)
}

struct Modes<'a> {
    mode: &'a str,
    nearest: &'a str,
    coordinates: &'a str,
    antialias: bool,
    exclude_outside: bool,
    cubic: f64,
}

/// The weights of the neighbours of a place `ratio` (over 0, at most 1) after one of them.
fn weights(modes: &Modes, ratio: f64, scale: f64) -> Vec<f64> {
    let shrink = if modes.antialias { scale.min(1.0) } else { 1.0 };
    // Half the width of the filter, in elements of the input.
    let filter = |half: f64, f: &dyn Fn(f64) -> f64| {
        let start = (-half / shrink).floor() as i64 + 1;
        let places = 2 - 2 * start;
        let all: Vec<f64> = (start..start + places)
            .map(|i| f((i as f64 - ratio).abs() * shrink))
            .collect();
        let total: f64 = all.iter().sum();
        all.into_iter().map(|w| w / total).collect()
    };
    match modes.mode {
        "nearest" => {
            let second = match modes.nearest {
                _ if ratio == 1.0 => true,
                "round_prefer_floor" => ratio > 0.5,
                "round_prefer_ceil" => ratio >= 0.5,
                "floor" => false,
                _ => true,
            };
            if second {
                vec![0.0, 1.0]
            } else {
                vec![1.0, 0.0]
            }
        }
        "linear" => filter(1.0, &|x| (1.0 - x).max(0.0)),
        _ => filter(2.0, &|x| {
            let a = modes.cubic;
            match x {
                ..=1.0 => ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
                ..2.0 => ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a,
                _ => 0.0,
            }
        }),
    }
}

/// For a place of the output, those of the input and their weights; none outside of a region.
fn taps(axis: &Axis, at: usize, modes: &Modes) -> Option<Vec<(usize, f64)>> {
    let (from, to, at) = (axis.from as f64, axis.to as f64, at as f64);
    let place = match modes.coordinates {
        "align_corners" => {
            if to == 1.0 {
                0.0
            } else {
                at * (from - 1.0) / (to - 1.0)
            }
        }
        "asymmetric" => at / axis.scale,
        "tf_crop_and_resize" => {
            let [start, end] = axis.region;
            let place = start * (from - 1.0)
                + if to == 1.0 {
                    (end - start) * (from - 1.0) / 2.0
                } else {
                    at * (end - start) * (from - 1.0) / (to - 1.0)
                };
            // A NaN is outside too.
            if !(0.0..=from - 1.0).contains(&place) {
                return None;
            }
            place
        }
        "pytorch_half_pixel" if to == 1.0 => 0.0,
        "tf_half_pixel_for_nn" => (at + 0.5) / axis.scale,
        "half_pixel_symmetric" => {
            // How much of the elements there would be, without the cut, is in the output.
            let adjustment = to / scaled(axis.from, 1.0, axis.scale);
            from / 2.0 * (1.0 - adjustment) + (at + 0.5) / axis.scale - 0.5
        }
        _ => (at + 0.5) / axis.scale - 0.5,
    };
    // On an element, that one is the second of the two in the middle.
    let whole = place.floor() == place;
    let ratio = if whole { 1.0 } else { place - place.floor() };
    let mut weights = weights(modes, ratio, axis.scale);
    let first = place.floor() as i64 - weights.len() as i64 / 2 + i64::from(!whole);
    // A nearest element outside is that of the edge either way.
    if modes.exclude_outside && modes.mode != "nearest" {
        for (i, weight) in weights.iter_mut().enumerate() {
            if !(0..axis.from as i64).contains(&(first + i as i64)) {
                *weight = 0.0;
            }
        }
        let total: f64 = weights.iter().sum();
        weights.iter_mut().for_each(|w| *w /= total);
    }
    let last = axis.from as i64 - 1;
    let places = weights.into_iter().enumerate().filter(|(_, w)| *w != 0.0);
    Some(
        places
            .map(|(i, w)| ((first + i as i64).clamp(0, last) as usize, w))
            .collect(),
    )
}

/// The elements that a Resize to the nearest takes along an axis, whose sizes these are.
pub(crate) fn nearest_places(
    [from, to]: [usize; 2],
    scale: f64,
    nearest: &str,
    coordinates: &str,
) -> Vec<usize> {
    let axis = Axis {
        from,
        to,
        scale,
        region: [0.0, 1.0],
    };
    let modes = Modes {
        mode: "nearest",
        nearest,
        coordinates,
        antialias: false,
        exclude_outside: false,
        cubic: 0.0,
    };
    let places = (0..to).flat_map(|at| taps(&axis, at, &modes));
    places.map(|taps| taps[0].0).collect()
}

/// One pass along an axis of a tensor of `shape`, which becomes `next`: `f` makes each element
/// from the offset of the first one of its line and from its place along the axis, in `each` steps.
fn pass<T>(
    room: &Room,
    [shape, next]: [&[usize]; 2],
    axis: usize,
    each: usize,
    f: impl Fn(usize, usize) -> T,
) -> Result<Vec<T>> {
    let mut firsts = signed(strides(shape));
    firsts[axis] = 0;
    let after: usize = next[axis + 1..].iter().product();
    let firsts = walk(next, 0, &firsts);
    let one = |(at, first)| f(first, at / after % next[axis]);
    // In proportion to the elements, and then faster in one go.
    if each <= 4 {
        return Ok(firsts.into_iter().enumerate().map(one).collect());
    }
    let mut made = Vec::with_capacity(firsts.len());
    for part in room.rounds(firsts.len(), each) {
        made.extend(part?.map(|at| one((at, firsts[at]))));
    }
    Ok(made)
}

/// How many elements of the input [`weights`] gives a weight to.
fn footprint(modes: &Modes, scale: f64) -> u64 {
    let shrink = if modes.antialias { scale.min(1.0) } else { 1.0 };
    let half = match modes.mode {
        "nearest" => return 2,
        "linear" => 1.0,
        _ => 2.0,
    };
    // A float too large for an integer stays at its end.
    (-2.0 * (-half / shrink).floor()) as u64
}

pub(super) fn resize(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let opset = call.node.opset;
    // Upsample is the Resize of operator set 10 under its older name.
    let upsample = call.node.op == "Upsample";
    if upsample && opset >= 10 {
        return Err(call.invalid("Upsample is Resize from operator set 10 on"));
    }
    if !upsample && opset < 10 {
        return Err(call.invalid("Resize is of operator set 10"));
    }
    let old = opset < 11;
    // What a later operator set added.
    for (since, names) in [
        (
            11,
            &[
                "coordinate_transformation_mode",
                "nearest_mode",
                "cubic_coeff_a",
                "exclude_outside",
                "extrapolation_value",
            ][..],
        ),
        (18, &["antialias", "axes", "keep_aspect_ratio_policy"]),
    ] {
        let given = |name: &&&str| call.node.attributes.iter().any(|a| a.name == **name);
        if let Some(name) = names.iter().find(given)
            && opset < since
        {
            return Err(call.invalid(format!("{name} is of operator set {since}")));
        }
    }
    let axes = match call.list("axes")? {
        Some(axes) => call.axes(axes, rank)?,
        None => (0..rank).collect(),
    };
    let modes = Modes {
        mode: call.text("mode", "nearest")?,
        nearest: if old {
            "floor"
        } else {
            call.text("nearest_mode", "round_prefer_floor")?
        },
        coordinates: if old {
            "asymmetric"
        } else {
            call.text("coordinate_transformation_mode", "half_pixel")?
        },
        antialias: call.flag("antialias", false)?,
        exclude_outside: call.flag("exclude_outside", false)?,
        cubic: call.float("cubic_coeff_a", -0.75)?,
    };
    if modes.antialias && modes.mode == "nearest" {
        return Err(call.unsupported("antialias with nearest"));
    }
    let policy = call.text("keep_aspect_ratio_policy", "stretch")?;
    let known = [
        (policy, &["stretch", "not_larger", "not_smaller"][..]),
        // Operator set 10 has no cubic.
        (
            modes.mode,
            &["nearest", "linear", "cubic"][..if old { 2 } else { 3 }],
        ),
        (
            modes.nearest,
            &["round_prefer_floor", "round_prefer_ceil", "floor", "ceil"],
        ),
        (
            modes.coordinates,
            &[
                "half_pixel",
                "half_pixel_symmetric",
                "pytorch_half_pixel",
                "align_corners",
                "asymmetric",
                "tf_crop_and_resize",
                "tf_half_pixel_for_nn",
            ],
        ),
    ];
    if let Some((unknown, _)) = known.iter().find(|(given, all)| !all.contains(given)) {
        return Err(call.invalid(format!("unknown mode {unknown:?}")));
    }
    // Two of them are not of every operator set.
    let of_this_set = match modes.coordinates {
        "tf_half_pixel_for_nn" => (11..13).contains(&opset),
        "half_pixel_symmetric" => opset >= 19,
        _ => true,
    };
    if !of_this_set {
        return Err(call.invalid(format!(
            "{} is not of operator set {opset}",
            modes.coordinates
        )));
    }
    // An empty list is one that is left out.
    let floats = |index: usize| -> Result<Option<Vec<f64>>> {
        match call.optional(index)? {
            Some(array) if array.len() > 0 => Ok(Some(call.floats(index)?)),
            _ => Ok(None),
        }
    };
    let scales = if opset < 9 {
        let given = call.attribute("scales", AttributeType::Floats)?;
        let count = given.map_or(0, |a| a.floats.len());
        few_dimensions(count, || "scales".into())?;
        given.map(|a| a.floats.iter().map(|s| f64::from(*s)).collect())
    } else {
        floats(if old { 1 } else { 2 })?
    };
    let enlarges = |scale: &f64| scale.is_finite() && *scale >= 1.0;
    if upsample && let Some(scale) = scales.iter().flatten().find(|s| !enlarges(s)) {
        return Err(call.invalid(format!(
            "a scale of {scale}, needs a finite one of 1 or more"
        )));
    }
    let sizes = if old {
        None
    } else {
        call.ints(3)?.filter(|s| !s.is_empty())
    };
    let cropped = modes.coordinates == "tf_crop_and_resize";
    let region = if old || !cropped { None } else { floats(1)? };
    let region = region.unwrap_or_else(|| [vec![0.0; axes.len()], vec![1.0; axes.len()]].concat());
    let wrong = |what: &str| {
        call.invalid(format!(
            "{what} for {} axes of {:?}",
            axes.len(),
            array.shape()
        ))
    };
    if region.len() != 2 * axes.len() {
        return Err(wrong("a region"));
    }
    let from = |i: usize| array.shape()[axes[i]];
    // A size made of a float, without its fraction.
    let size = |v: f64| match v.floor() {
        v if v >= 0.0 && v < usize::MAX as f64 => Ok(v as usize),
        v => Err(call.invalid(format!("a size of {v}"))),
    };
    let resized: Vec<(usize, f64)> = match (scales, sizes) {
        (Some(scales), None)
            if scales.len() == axes.len() && scales.iter().all(|s| *s > 0.0 && s.is_finite()) =>
        {
            let to = |i: usize| {
                // Of a region only its part of the input is scaled.
                let part = if cropped {
                    region[axes.len() + i] - region[i]
                } else {
                    1.0
                };
                Ok((size(scaled(from(i), part, scales[i]))?, scales[i]))
            };
            (0..axes.len()).map(to).collect::<Result<_>>()?
        }
        (None, Some(sizes)) if sizes.len() == axes.len() && sizes.iter().all(|s| *s >= 0) => {
            let ratio = |i: usize| sizes[i] as f64 / from(i) as f64;
            let ratios = (0..axes.len()).map(ratio);
            let one = match policy {
                "not_larger" => Some(ratios.fold(f64::INFINITY, f64::min)),
                "not_smaller" => Some(ratios.fold(0.0, f64::max)),
                _ => None,
            };
            let to = |i: usize| match one {
                Some(scale) => Ok((size(scale * from(i) as f64 + 0.5)?, scale)),
                None => usize::try_from(sizes[i])
                    .map(|to| (to, ratio(i)))
                    .map_err(|_| call.unsupported(format!("a size of {}", sizes[i]))),
            };
            (0..axes.len()).map(to).collect::<Result<_>>()?
        }
        _ => return Err(wrong("needs either scales or sizes")),
    };
    let mut made = array.shape().to_vec();
    for (i, &(to, _)) in resized.iter().enumerate() {
        made[axes[i]] = to;
    }
    // The other sizes of an empty result can be huge: nothing is walked.
    if call.elements(&made)? == 0 {
        return Ok(vec![call.take(array, made, &[], None)?.into()]);
    }
    if array.shape().contains(&0) {
        return Err(wrong("no elements"));
    }
    let kind = array.element_type();
    let integers = !kind.is_float();
    // Integers are rounded to the nearest, halves to even, and stop at the ends of their range.
    let rounded = |v: f64| if integers { v.round_ties_even() } else { v };
    let outside = call.float("extrapolation_value", 0.0)?;
    // The nearest element is taken as it is, of any type; the others are sums of numbers.
    let nearest = modes.mode == "nearest";
    let (mut picked, mut values) = (Vec::new(), Vec::new());
    if nearest {
        call.copies_fit(array, size_of::<usize>())?;
        picked = (0..array.len()).collect();
    } else {
        call.numeric(&[array])?;
        values = match call.numbers(array)? {
            Numbers::Floats(v) => v,
            Numbers::Integers(v) => v.into_iter().map(|v| v as f64).collect(),
        };
    }
    let mut shape = array.shape().to_vec();
    for i in (0..axes.len()).rev() {
        let (to, scale) = resized[i];
        let axis = Axis {
            from: from(i),
            to,
            scale,
            region: [region[i], region[axes.len() + i]],
        };
        // A region, and tf_half_pixel_for_nn, move the places also at a scale of 1.
        if to == axis.from
            && scale == 1.0
            && !cropped
            && modes.coordinates != "tf_half_pixel_for_nn"
            && !modes.exclude_outside
        {
            continue;
        }
        let mut next = shape.clone();
        next[axes[i]] = to;
        call.elements(&next)?;
        // The weights of each place of the output.
        let each = footprint(&modes, scale)
            .saturating_mul(16)
            .saturating_add(32);
        call.bytes_fit((to as u64).saturating_mul(each), &next)?;
        let step = strides(&shape)[axes[i]];
        let taps: Vec<_> = (0..to).map(|at| taps(&axis, at, &modes)).collect();
        if nearest {
            picked = pass(
                call.room,
                [&shape, &next],
                axes[i],
                1,
                |first, at| match &taps[at] {
                    Some(taps) => picked[first + taps[0].0 * step],
                    None => usize::MAX,
                },
            )?;
        } else {
            // A region can be larger than the input, and has far more taps then.
            let each = taps.iter().flatten().map(Vec::len).max().unwrap_or(0);
            values = pass(
                call.room,
                [&shape, &next],
                axes[i],
                each,
                |first, at| match &taps[at] {
                    Some(taps) => taps
                        .iter()
                        .map(|(place, weight)| values[first + place * step] * weight)
                        .sum(),
                    None => outside,
                },
            )?;
        }
        shape = next;
    }
    if nearest {
        // Only a region leaves places with no element, and strings have no number for them.
        let fill = if cropped && kind != ElementType::String {
            let value = Numbers::Floats(vec![rounded(outside)]);
            Some(Array::of_numbers(kind, vec![1], &value)?)
        } else {
            None
        };
        return Ok(vec![
            call.take(array, shape, &picked, fill.as_ref())?.into(),
        ]);
    }
    values.iter_mut().for_each(|v| *v = rounded(*v));
    call.result(array, shape, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::cpu::tests::{needs_room, run, run_in, wrong};
    use crate::onnx::testing::Attr;

    fn floats(shape: &[usize], values: &[f32]) -> Value {
        Array::new(shape, values).unwrap().into()
    }

    fn none() -> Value {
        floats(&[0], &[])
    }

    #[test]
    fn resize_is_from_operator_set_10() {
        let x = floats(&[1, 1, 1, 1], &[1.0]);
        let inputs = [x, floats(&[4], &[1.0, 1.0, 2.0, 2.0])];
        for opset in 7..10 {
            let error = run_in(1 << 20, opset, "Resize", &inputs, &[], 1).unwrap_err();
            assert!(matches!(error, crate::Error::Value(_)), "{error}");
            assert!(error.to_string().contains("operator set 10"), "{error}");
        }
        assert!(run_in(1 << 20, 10, "Resize", &inputs, &[], 1).is_ok());
    }

    fn sizes(values: &[i64]) -> Value {
        Array::new(&[values.len()], values).unwrap().into()
    }

    /// The inputs of a Resize of `x` by `scales`.
    fn by(x: &Value, scales: &[f32]) -> [Value; 3] {
        [x.clone(), none(), floats(&[scales.len()], scales)]
    }

    /// The inputs of a Resize of `x` to `to`.
    fn to(x: &Value, to: &[i64]) -> [Value; 4] {
        [x.clone(), none(), none(), sizes(to)]
    }

    /// A vector resized with these modes.
    fn line(values: &[f32], scale: f32, attributes: &[Attr]) -> Vec<f32> {
        line_at(19, values, scale, attributes)
    }

    fn line_at(opset: i64, values: &[f32], scale: f32, attributes: &[Attr]) -> Vec<f32> {
        let x = floats(&[values.len()], values);
        let out = run(opset, "Resize", &by(&x, &[scale]), attributes).unwrap();
        out.to_vec().unwrap()
    }

    fn close(found: &[f32], expected: &[f32]) {
        let near = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-5;
        assert!(
            found.len() == expected.len() && found.iter().zip(expected).all(near),
            "{found:?} instead of {expected:?}"
        );
    }

    /// What the node is refused with.
    fn refused(inputs: &[Value], attributes: &[Attr]) -> String {
        match run_in(1 << 20, 19, "Resize", inputs, attributes, 1) {
            Ok(_) => panic!("Resize of {inputs:?} is not refused"),
            Err(error) => error.to_string(),
        }
    }

    const fn mode(name: &'static str) -> Attr<'static> {
        Attr::Str("mode", name)
    }

    const fn from(name: &'static str) -> Attr<'static> {
        Attr::Str("coordinate_transformation_mode", name)
    }

    #[test]
    fn each_nearest_mode() {
        // With asymmetric the places are 0, 0.25, 0.5, 0.75, 1 and so on.
        let x = [1., 2., 3.];
        for (nearest, expected) in [
            (
                "round_prefer_floor",
                [1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3., 3.],
            ),
            (
                "round_prefer_ceil",
                [1., 1., 2., 2., 2., 2., 3., 3., 3., 3., 3., 3.],
            ),
            ("floor", [1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.]),
            ("ceil", [1., 2., 2., 2., 2., 3., 3., 3., 3., 3., 3., 3.]),
        ] {
            let attributes = [from("asymmetric"), Attr::Str("nearest_mode", nearest)];
            assert_eq!(line(&x, 4.0, &attributes), expected, "{nearest}");
        }
    }

    #[test]
    fn each_coordinate_transformation() {
        let x = [0., 10.];
        for (name, expected) in [
            ("half_pixel", &[0., 2.5, 7.5, 10.][..]),
            ("pytorch_half_pixel", &[0., 2.5, 7.5, 10.]),
            ("align_corners", &[0., 10. / 3., 20. / 3., 10.]),
            ("asymmetric", &[0., 5., 10., 10.]),
            ("half_pixel_symmetric", &[0., 2.5, 7.5, 10.]),
            ("tf_crop_and_resize", &[0., 10. / 3., 20. / 3., 10.]),
        ] {
            close(&line(&x, 2.0, &[mode("linear"), from(name)]), expected);
        }
        let attributes = [mode("linear"), from("tf_half_pixel_for_nn")];
        close(&line_at(12, &x, 2.0, &attributes), &[2.5, 7.5, 10., 10.]);
        // 2.6 elements become 2, around the middle.
        let attributes = [mode("linear"), from("half_pixel_symmetric")];
        close(&line(&x, 1.3, &attributes), &[1.153846, 8.846154]);
        // One element of the output.
        for (name, expected) in [
            ("half_pixel", 15.),
            ("pytorch_half_pixel", 0.),
            ("align_corners", 0.),
        ] {
            let found = line(&[0., 10., 20., 30.], 0.25, &[mode("linear"), from(name)]);
            close(&found, &[expected]);
        }
        // At a scale of 1 its places are still moved.
        let attributes = [mode("linear"), from("tf_half_pixel_for_nn")];
        close(&line_at(11, &x, 1.0, &attributes), &[5., 10.]);
    }

    #[test]
    fn cubic_and_antialias_weigh_more_neighbours() {
        let x = [0., 0., 8., 0.];
        // A quarter from an element, with a of -0.75 its weight is 0.87890625, and that of the
        // one three quarters away 0.26171875.
        let found = line(&x, 2.0, &[mode("cubic")]);
        close(&found[3..5], &[2.09375, 7.03125]);
        let found = line(&x, 0.5, &[mode("linear"), Attr::Int("antialias", 1)]);
        // Weights of 1, 3, 3 and 1 eighth.
        close(&found, &[1., 3.]);
        close(&line(&x, 0.5, &[mode("linear")]), &[0., 4.]);
    }

    #[test]
    fn what_is_outside_can_be_left_out() {
        let x = [0., 8.];
        let attributes = [mode("cubic"), Attr::Int("exclude_outside", 1)];
        let found = line(&x, 2.0, &attributes);
        // At the first place the weights of the two inside: 0.87890625 and 0.26171875.
        close(&found[..1], &[8. * -0.10546875 / (0.87890625 - 0.10546875)]);
        let attributes = [
            from("tf_half_pixel_for_nn"),
            Attr::Int("exclude_outside", 1),
        ];
        assert_eq!(line_at(12, &x, 2.0, &attributes), [0., 8., 8., 8.]);
    }

    #[test]
    fn a_region_is_cut_and_scaled() {
        let x = floats(&[4], &[0., 1., 2., 3.]);
        let region = floats(&[2], &[0.5, 1.5]);
        let attributes = [
            mode("linear"),
            from("tf_crop_and_resize"),
            Attr::Float("extrapolation_value", -1.0),
        ];
        let inputs = [x.clone(), region.clone(), none(), sizes(&[3])];
        let out = run(19, "Resize", &inputs, &attributes).unwrap();
        close(&out.to_vec::<f32>().unwrap(), &[1.5, 3., -1.]);
        // With a scale only the region's part of the input is scaled.
        let half = floats(&[2], &[0.0, 0.5]);
        let inputs = [x.clone(), half, floats(&[1], &[1.0])];
        let out = run(19, "Resize", &inputs, &attributes).unwrap();
        close(&out.to_vec::<f32>().unwrap(), &[0., 1.5]);
        // A NaN is outside, and a region that runs backwards has no size.
        let nan = floats(&[2], &[f32::NAN, 1.0]);
        let out = run(
            19,
            "Resize",
            &[x.clone(), nan, none(), sizes(&[2])],
            &attributes,
        );
        assert_eq!(out.unwrap().to_vec::<f32>().unwrap(), [-1., -1.]);
        let back = floats(&[2], &[1.0, 0.0]);
        refused(&[x.clone(), back, floats(&[1], &[1.0])], &attributes);
        refused(&[x, floats(&[1], &[0.0]), none(), sizes(&[2])], &attributes);
    }

    #[test]
    fn the_aspect_ratio_can_be_kept() {
        let x = floats(&[1, 1, 2, 4], &[0.; 8]);
        for (policy, expected) in [
            ("stretch", [1, 1, 6, 6]),
            ("not_larger", [1, 1, 3, 6]),
            ("not_smaller", [1, 1, 6, 12]),
        ] {
            let attributes = [
                Attr::Str("keep_aspect_ratio_policy", policy),
                Attr::Ints("axes", &[2, -1]),
            ];
            let out = run(19, "Resize", &to(&x, &[6, 6]), &attributes).unwrap();
            assert_eq!(out.shape(), expected, "{policy}");
        }
    }

    #[test]
    fn integers_are_rounded_and_nearest_takes_any_type() {
        let x: Value = Array::new(&[2], &[0u8, 255]).unwrap().into();
        let out = run(19, "Resize", &by(&x, &[2.0]), &[mode("linear")]).unwrap();
        // 63.75 and 191.25.
        assert_eq!(out.to_vec::<u8>().unwrap(), [0, 64, 191, 255]);
        let out = run(19, "Resize", &by(&x, &[2.0]), &[mode("cubic")]).unwrap();
        // It stops at the ends of the type.
        assert_eq!(out.to_vec::<u8>().unwrap(), [0, 58, 197, 255]);
        let big = (1i64 << 60) + 1;
        let x: Value = Array::new(&[1], &[big]).unwrap().into();
        let out = run(19, "Resize", &by(&x, &[2.0]), &[]).unwrap();
        assert_eq!(out.to_vec::<i64>().unwrap(), [big; 2]);
        let words = vec!["a".to_string(), "b".to_string()];
        let x: Value = Array::from_strings(&[2], words).unwrap().into();
        let out = run(19, "Resize", &by(&x, &[2.0]), &[]).unwrap();
        assert_eq!(out.strings().unwrap(), ["a", "a", "b", "b"]);
        refused(&by(&x, &[2.0]), &[mode("linear")]);
        let x: Value = Array::new(&[2], &[false, true]).unwrap().into();
        let out = run(19, "Resize", &by(&x, &[2.0]), &[]).unwrap();
        assert_eq!(out.to_vec::<bool>().unwrap(), [false, false, true, true]);
        refused(&by(&x, &[2.0]), &[mode("cubic")]);
    }

    #[test]
    fn scales_or_sizes_and_not_both() {
        let x = floats(&[2, 2], &[0.; 4]);
        let both = [x.clone(), none(), floats(&[2], &[1., 1.]), sizes(&[2, 2])];
        for inputs in [
            &both[..],
            std::slice::from_ref(&x),
            &by(&x, &[2.0]),
            &by(&x, &[2.0, 0.0]),
            &by(&x, &[2.0, -1.0]),
            &by(&x, &[2.0, f32::NAN]),
            &by(&x, &[2.0, f32::INFINITY]),
            &to(&x, &[2]),
            &to(&x, &[2, -1]),
        ] {
            refused(inputs, &[]);
        }
    }

    #[test]
    fn unknown_modes_and_flags_are_errors() {
        let x = floats(&[2], &[0.; 2]);
        for attribute in [
            mode("area"),
            Attr::Str("nearest_mode", "round"),
            from("corners"),
            Attr::Str("keep_aspect_ratio_policy", "crop"),
            Attr::Int("antialias", 2),
            Attr::Int("exclude_outside", -1),
            Attr::Ints("axes", &[1]),
            Attr::Ints("axes", &[0, 0]),
        ] {
            refused(&by(&x, &[2.0]), &[attribute]);
        }
    }

    #[test]
    fn huge_and_tiny_sizes() {
        const HUGE: usize = 1 << (usize::BITS - 3);
        let x = floats(&[2], &[1., 2.]);
        for inputs in [&by(&x, &[1e30])[..], &to(&x, &[i64::MAX])] {
            refused(inputs, &[mode("linear")]);
        }
        // Nothing is left.
        for inputs in [&by(&x, &[1e-30])[..], &to(&x, &[0])] {
            let attributes = [mode("cubic"), Attr::Int("antialias", 1)];
            let out = run(19, "Resize", inputs, &attributes).unwrap();
            assert_eq!(out.shape(), [0]);
        }
        // Empty, with other sizes that are not walked.
        let empty = floats(&[0, 2], &[]);
        let wide = (1u64 << 40) as f32;
        let out = run(19, "Resize", &by(&empty, &[1.0, wide]), &[]).unwrap();
        assert_eq!(out.shape(), [0, (2u64 << 40) as usize]);
        let out = run(
            19,
            "Resize",
            &to(&empty, &[0, HUGE as i64]),
            &[mode("linear")],
        );
        assert_eq!(out.unwrap().shape(), [0, HUGE]);
        // Nothing to take the new elements from.
        refused(&to(&empty, &[1, 2]), &[]);
        let attributes = [Attr::Str("keep_aspect_ratio_policy", "not_smaller")];
        refused(&to(&empty, &[1, 2]), &attributes);
        // A region so wide that a filter would be as wide.
        let attributes = [
            mode("linear"),
            from("tf_crop_and_resize"),
            Attr::Int("antialias", 1),
        ];
        let inputs = [x, floats(&[2], &[0.0, 1e30]), floats(&[1], &[1e-30])];
        refused(&inputs, &attributes);
    }

    #[test]
    fn sizes_from_scales_are_cut_in_f32() {
        // As onnxruntime, ONNX's shape inference and a Session cut them: in f64 the first is 6.
        for (size, scale, expected) in [(10, 0.7, 7), (20, 0.35, 7), (10, 2.3, 23), (5, 1.4, 7)] {
            let x = floats(&[size], &vec![0.0; size]);
            for attributes in [&[][..], &[mode("linear"), from("half_pixel_symmetric")]] {
                let out = run(19, "Resize", &by(&x, &[scale]), attributes).unwrap();
                assert_eq!(out.shape(), [expected], "{size} times {scale}");
            }
        }
        // The part of a region too: 0.7 of 10.
        let x = floats(&[10], &[0.0; 10]);
        let inputs = [x, floats(&[2], &[0.0, 0.7]), floats(&[1], &[1.0])];
        let out = run(19, "Resize", &inputs, &[from("tf_crop_and_resize")]).unwrap();
        assert_eq!(out.shape(), [7]);
        // The product is 7, so the middle of the 7 is that of the input.
        let x: Vec<f32> = (0..10).map(|v| v as f32).collect();
        let attributes = [mode("linear"), from("half_pixel_symmetric")];
        close(&line(&x, 0.7, &attributes)[3..4], &[4.5]);
    }

    #[test]
    fn what_an_operator_set_does_not_have_is_an_error() {
        let x = floats(&[2], &[1., 2.]);
        let taken = |opset, attribute: Attr| {
            let made = run_in(
                1 << 20,
                opset,
                "Resize",
                &by_opset(&x, opset),
                &[attribute],
                1,
            );
            match made {
                Ok(_) => true,
                Err(crate::Error::Value(_)) => false,
                Err(other) => panic!("{other}"),
            }
        };
        for (name, sets) in [
            ("tf_half_pixel_for_nn", [true, false, false]),
            ("half_pixel_symmetric", [false, false, true]),
            ("tf_crop_and_resize", [true, true, true]),
        ] {
            let found = [12, 13, 19].map(|opset| taken(opset, from(name)));
            assert_eq!(found, sets, "{name}");
        }
        for attribute in [
            || Attr::Int("antialias", 0),
            || Attr::Ints("axes", &[0]),
            || Attr::Str("keep_aspect_ratio_policy", "stretch"),
        ] {
            assert_eq!(
                [17, 18].map(|opset| taken(opset, attribute())),
                [false, true]
            );
        }
        for attribute in [
            || from("asymmetric"),
            || Attr::Str("nearest_mode", "floor"),
            || Attr::Float("cubic_coeff_a", -0.75),
            || Attr::Int("exclude_outside", 0),
            || Attr::Float("extrapolation_value", 0.0),
        ] {
            assert_eq!(
                [10, 11].map(|opset| taken(opset, attribute())),
                [false, true]
            );
        }
    }

    /// The inputs of a Resize by 2 as the operator set takes them.
    fn by_opset(x: &Value, opset: i64) -> Vec<Value> {
        let scales = floats(&[1], &[2.0]);
        match opset {
            10 => vec![x.clone(), scales],
            _ => vec![x.clone(), none(), scales],
        }
    }

    #[test]
    fn antialias_is_not_done_for_nearest() {
        let x = floats(&[4], &[0.; 4]);
        for attributes in [
            &[Attr::Int("antialias", 1)][..],
            &[mode("nearest"), Attr::Int("antialias", 1)],
        ] {
            let found = run_in(1 << 20, 19, "Resize", &by(&x, &[0.5]), attributes, 1);
            assert!(
                matches!(found, Err(crate::Error::Unsupported(_))),
                "{found:?}"
            );
        }
    }

    #[test]
    fn operator_set_10_is_asymmetric_and_floor() {
        let x = floats(&[2], &[1., 2.]);
        let inputs = [x, floats(&[1], &[2.0])];
        let out = run(10, "Resize", &inputs, &[]).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [1., 1., 2., 2.]);
        assert!(run(10, "Resize", &inputs, &[mode("cubic")]).is_err());
        let out = run(10, "Resize", &inputs, &[mode("linear")]).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [1., 1.5, 2., 2.]);
    }

    /// An Upsample as the operator set takes its scales.
    fn upsampled(opset: i64, x: Value, scales: &[f32], mode: &str) -> crate::Result<Array> {
        let (mode, given) = (Attr::Str("mode", mode), Attr::Floats("scales", scales));
        match opset {
            ..9 => run(opset, "Upsample", &[x], &[mode, given]),
            _ => run(
                opset,
                "Upsample",
                &[x, floats(&[scales.len()], scales)],
                &[mode],
            ),
        }
    }

    #[test]
    fn upsample_repeats_or_mixes() {
        for opset in 7..10 {
            let x = || floats(&[1, 2], &[1., 2.]);
            let up = |scales: &[f32], mode| upsampled(opset, x(), scales, mode).unwrap();
            let found = up(&[2.0, 2.0], "nearest");
            assert_eq!(found.shape(), [2, 4]);
            assert_eq!(found.to_vec::<f32>().unwrap(), [1., 1., 2., 2.].repeat(2));
            let found = up(&[1.0, 2.0], "linear").to_vec::<f32>().unwrap();
            assert_eq!(found, [1., 1.5, 2., 2.]);
            // 3.6 elements are 3, at 0, 0.55 and 1.1.
            let found = up(&[1.0, 1.8], "nearest").to_vec::<f32>().unwrap();
            assert_eq!(found, [1., 1., 2.]);
            assert_eq!(up(&[1.0, 1.0], "nearest"), *x().array().unwrap());
            let words = vec!["a".to_string(), "b".to_string()];
            let words = Array::from_strings(&[2], words).unwrap().into();
            let found = upsampled(opset, words, &[2.0], "nearest").unwrap();
            assert_eq!(found.strings().unwrap(), ["a", "a", "b", "b"]);
        }
        // The nearest if nothing is said.
        let scales = [Attr::Floats("scales", &[2.0])];
        let found = run(7, "Upsample", &[floats(&[2], &[1., 2.])], &scales).unwrap();
        assert_eq!(found.to_vec::<f32>().unwrap(), [1., 1., 2., 2.]);
    }

    #[test]
    fn upsample_does_not_make_smaller() {
        for opset in 7..10 {
            for scale in [0.99, 0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for x in [floats(&[1, 2], &[1., 2.]), floats(&[1, 0], &[])] {
                    let error = upsampled(opset, x, &[1.0, scale], "nearest").unwrap_err();
                    assert!(matches!(error, crate::Error::Value(_)), "{error}");
                    let wanted = format!("a scale of {}, needs", f64::from(scale));
                    assert!(error.to_string().contains(&wanted), "{error}");
                }
            }
            for scales in [&[][..], &[2.0], &[1.0; 3]] {
                let x = floats(&[1, 2], &[1., 2.]);
                assert!(upsampled(opset, x, scales, "nearest").is_err());
            }
            for mode in ["cubic", "area"] {
                assert!(upsampled(opset, floats(&[1], &[1.]), &[2.0], mode).is_err());
            }
            let x = floats(&[1], &[1.]);
            assert!(upsampled(opset, x, &[1e30], "nearest").is_err());
        }
    }

    #[test]
    fn upsample_has_its_scales_where_the_operator_set_says() {
        let x = || floats(&[1], &[1.]);
        let scales = [Attr::Floats("scales", &[2.0])];
        for opset in [7, 8] {
            wrong(opset, "Upsample", &[x(), floats(&[1], &[2.0])], &[]);
            wrong(opset, "Upsample", &[x()], &[]);
        }
        let message = wrong(9, "Upsample", &[x()], &scales);
        assert!(message.contains("no attribute scales"), "{message}");
        wrong(9, "Upsample", &[x()], &[]);
        for opset in [10, 13] {
            let message = wrong(opset, "Upsample", &[x(), floats(&[1], &[2.0])], &[]);
            assert!(message.contains("Resize from operator set 10"), "{message}");
        }
        // Those of a later Resize.
        let given = [x(), floats(&[1], &[2.0])];
        wrong(9, "Upsample", &given, &[from("half_pixel")]);
    }

    #[test]
    fn a_wrong_scale_is_named_alone() {
        // Far more of them than a tensor has dimensions.
        let many = vec![0.5; 100_000];
        for opset in 7..10 {
            let error = upsampled(opset, floats(&[1], &[1.]), &many, "nearest").unwrap_err();
            assert!(error.to_string().len() < 200);
        }
    }

    #[test]
    fn upsample_needs_room() {
        let x = floats(&[1], &[1.]);
        for mode in ["nearest", "linear"] {
            let attributes = [Attr::Floats("scales", &[1000.0]), Attr::Str("mode", mode)];
            needs_room(10_000, 7, "Upsample", std::slice::from_ref(&x), &attributes);
        }
        let long = vec!["x".repeat(1000)];
        let given = [
            Array::from_strings(&[1], long).unwrap().into(),
            floats(&[1], &[10.0]),
        ];
        needs_room(5_000, 9, "Upsample", &given, &[]);
    }
}
