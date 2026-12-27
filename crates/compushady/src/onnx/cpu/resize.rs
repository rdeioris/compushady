//! Resize, one axis after the other, in every mode ONNX has.

use super::{Call, strides, walk};
use crate::Result;
use crate::onnx::value::Value;

/// How one axis is resized.
struct Axis {
    from: usize,
    to: usize,
    scale: f64,
    /// Start and end of the region of `tf_crop_and_resize`.
    region: [f64; 2],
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
            if place < 0.0 || place > from - 1.0 {
                return None;
            }
            place
        }
        "pytorch_half_pixel" if to == 1.0 => -0.5,
        "tf_half_pixel_for_nn" => (at + 0.5) / axis.scale,
        "half_pixel_symmetric" => {
            from / 2.0 * (1.0 - to / (axis.scale * from)) + (at + 0.5) / axis.scale - 0.5
        }
        _ => (at + 0.5) / axis.scale - 0.5,
    };
    // On an element, that one is the second of the two in the middle.
    let whole = place.floor() == place;
    let ratio = if whole { 1.0 } else { place - place.floor() };
    let mut weights = weights(modes, ratio, axis.scale);
    let first = place.floor() as i64 - weights.len() as i64 / 2 + i64::from(!whole);
    if modes.exclude_outside {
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

pub(super) fn resize(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let rank = array.shape().len();
    let old = call.node.opset < 11;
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
        antialias: call.int("antialias", 0)? != 0,
        exclude_outside: call.int("exclude_outside", 0)? != 0,
        cubic: call.float("cubic_coeff_a", -0.75)?,
    };
    let known = [
        (modes.mode, &["nearest", "linear", "cubic"][..]),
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
    // An empty list is one that is left out.
    let floats = |index: usize| -> Result<Option<Vec<f64>>> {
        match call.optional(index)? {
            Some(array) if array.len() > 0 => Ok(Some(call.floats(index)?)),
            _ => Ok(None),
        }
    };
    let scales = floats(if old { 1 } else { 2 })?;
    let sizes = if old {
        None
    } else {
        call.ints(3)?.filter(|s| !s.is_empty())
    };
    let region =
        if old { None } else { floats(1)? }.filter(|_| modes.coordinates == "tf_crop_and_resize");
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
    let resized: Vec<(usize, f64)> = match (scales, sizes) {
        (Some(scales), None)
            if scales.len() == axes.len() && scales.iter().all(|s| *s > 0.0 && s.is_finite()) =>
        {
            (0..axes.len())
                .map(|i| ((from(i) as f64 * scales[i]).floor() as usize, scales[i]))
                .collect()
        }
        (None, Some(sizes)) if sizes.len() == axes.len() && sizes.iter().all(|s| *s >= 0) => {
            let ratio = |i: usize| sizes[i] as f64 / from(i) as f64;
            let ratios = (0..axes.len()).map(ratio);
            let one = match call.text("keep_aspect_ratio_policy", "stretch")? {
                "stretch" => None,
                "not_larger" => Some(ratios.fold(f64::INFINITY, f64::min)),
                "not_smaller" => Some(ratios.fold(0.0, f64::max)),
                other => {
                    return Err(call.invalid(format!("unknown keep_aspect_ratio_policy {other:?}")));
                }
            };
            let to = |i: usize| match one {
                Some(scale) => ((scale * from(i) as f64 + 0.5).floor() as usize, scale),
                None => (sizes[i] as usize, ratio(i)),
            };
            (0..axes.len()).map(to).collect()
        }
        _ => return Err(wrong("needs either scales or sizes")),
    };
    let outside = call.float("extrapolation_value", 0.0)?;
    let mut shape = array.shape().to_vec();
    let mut values = call.floats(0)?;
    for i in (0..axes.len()).rev() {
        let (to, scale) = resized[i];
        let axis = Axis {
            from: from(i),
            to,
            scale,
            region: [region[i], region[axes.len() + i]],
        };
        // What a region changes, it does so also at a scale of 1.
        if to == axis.from
            && scale == 1.0
            && modes.coordinates != "tf_crop_and_resize"
            && !modes.exclude_outside
        {
            continue;
        }
        let mut next = shape.clone();
        next[axes[i]] = to;
        let total = call.elements(&next)?;
        if axis.from == 0 && total > 0 {
            return Err(wrong("no elements"));
        }
        let step = strides(&shape)[axes[i]];
        let taps: Vec<_> = (0..to).map(|at| taps(&axis, at, &modes)).collect();
        let mut firsts: Vec<isize> = strides(&shape).into_iter().map(|s| s as isize).collect();
        firsts[axes[i]] = 0;
        let after: usize = next[axes[i] + 1..].iter().product();
        let made = walk(&next, 0, &firsts)
            .into_iter()
            .enumerate()
            .map(|(at, first)| match &taps[at / after % to] {
                Some(taps) => taps
                    .iter()
                    .map(|(place, weight)| values[first + place * step] * weight)
                    .sum(),
                None => outside,
            });
        values = made.collect();
        shape = next;
    }
    call.result(array, shape, values)
}
