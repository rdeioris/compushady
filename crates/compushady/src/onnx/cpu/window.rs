//! Convolutions and pools, of any number of dimensions.

use std::ops::Range;

use super::{Call, Room, WORK, nothing, strides, walk};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// The most a stride, a dilation, a pad or a side of a kernel may be, and the most a kernel may
/// reach over: sums and products of a few of them fit a usize of 32 bits.
const MOST_SIZE: usize = 1 << 24;
const MOST_REACH: u64 = 1 << 30;

#[derive(Clone, Copy, PartialEq)]
enum AutoPad {
    NotSet,
    Valid,
    SameUpper,
    SameLower,
}

/// What slides over the input: the attributes that convolutions and pools share, for each
/// dimension after the batch and the channels.
struct Window {
    kernel: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    /// Before and after. Those of SAME are made by [`Window::steps`].
    pads: Vec<[usize; 2]>,
    auto: AutoPad,
}

/// An attribute of one size for each of `rank` dimensions (or two, for pads), `least` or more.
fn list(call: &Call, name: &str, rank: usize, default: usize, least: usize) -> Result<Vec<usize>> {
    let Some(given) = call.list(name)? else {
        return Ok(vec![default; rank]);
    };
    if given.len() != rank || given.iter().any(|v| *v < least as i64) {
        return Err(call.invalid(format!("{name} {given:?}, needs {rank} of {least} or more")));
    }
    if given.iter().any(|v| *v >= MOST_SIZE as i64) {
        return Err(call.unsupported(format!("{name} {given:?}")));
    }
    Ok(given.iter().map(|v| *v as usize).collect())
}

impl Window {
    /// The reach of the kernel along a dimension, which [`of`](Self::of) has bounded.
    fn reach(&self, axis: usize) -> usize {
        (self.kernel[axis] - 1) * self.dilations[axis] + 1
    }

    fn of(call: &Call, input: &[usize], kernel: Vec<usize>) -> Result<Window> {
        let rank = input.len();
        if kernel.len() != rank || kernel.contains(&0) {
            return Err(call.invalid(format!("a kernel of {kernel:?} over {input:?}")));
        }
        if kernel.iter().any(|k| *k >= MOST_SIZE) {
            return Err(call.unsupported(format!("a kernel of {kernel:?}")));
        }
        let pads = list(call, "pads", 2 * rank, 0, 0)?;
        let auto = match call.text("auto_pad", "NOTSET")? {
            "NOTSET" => AutoPad::NotSet,
            "VALID" => AutoPad::Valid,
            "SAME_UPPER" => AutoPad::SameUpper,
            "SAME_LOWER" => AutoPad::SameLower,
            other => return Err(call.invalid(format!("unknown auto_pad {other:?}"))),
        };
        if auto != AutoPad::NotSet && pads.iter().any(|p| *p != 0) {
            return Err(call.invalid("both pads and auto_pad"));
        }
        let window = Window {
            kernel,
            strides: list(call, "strides", rank, 1, 1)?,
            dilations: list(call, "dilations", rank, 1, 1)?,
            pads: (0..rank).map(|a| [pads[a], pads[rank + a]]).collect(),
            auto,
        };
        let far =
            |a: usize| (window.kernel[a] as u64 - 1) * window.dilations[a] as u64 + 1 > MOST_REACH;
        if (0..rank).any(far) {
            return Err(call.unsupported(format!(
                "a kernel of {:?} with dilations {:?}",
                window.kernel, window.dilations
            )));
        }
        Ok(window)
    }

    /// How many times the window fits, with the pads of SAME made first; `ceil` lets the last one
    /// reach over the end.
    fn steps(&mut self, call: &Call, input: &[usize], ceil: bool) -> Result<Vec<usize>> {
        let mut steps = Vec::new();
        for (axis, &size) in input.iter().enumerate() {
            let (stride, reach) = (self.strides[axis], self.reach(axis));
            if matches!(self.auto, AutoPad::SameUpper | AutoPad::SameLower) {
                // One for each stride, whatever `ceil` says.
                let count = size.div_ceil(stride);
                if count > 0 {
                    let needed = ((count - 1) * stride).saturating_add(reach);
                    let total = needed.saturating_sub(size);
                    self.pads[axis] = halves(total, self.auto == AutoPad::SameUpper);
                }
                steps.push(count);
                continue;
            }
            let [before, after] = self.pads[axis];
            let padded = size
                .checked_add(before + after)
                .ok_or_else(|| call.unsupported(format!("an input of {input:?}")))?;
            // Less than 0 for an input shorter than the kernel, which `ceil` can still give a
            // window.
            let room = padded as i128 - reach as i128;
            let step = stride as i128;
            // VALID is floor, with or without ceil_mode.
            let ceil = ceil && self.auto == AutoPad::NotSet;
            let up = if ceil { step - 1 } else { 0 };
            let mut count = (room + up).div_euclid(step) + 1;
            // The last one must start inside the input or the padding before it.
            if ceil && (count - 1) * step >= (size + before) as i128 {
                count -= 1;
            }
            if count < 1 {
                return Err(call.invalid(format!(
                    "a kernel of {:?} does not fit into {input:?}",
                    self.kernel
                )));
            }
            // At most `padded`.
            steps.push(count as usize);
        }
        Ok(steps)
    }

    /// Calls `f` for each place of the window with the taps that are inside the input, as pairs of
    /// offsets into one channel and into the kernel. The taps in the padding are not walked: a
    /// kernel can be far larger than the input.
    ///
    /// `f` is for some of the `lanes`: all it does for one is `each` steps for each tap. They are
    /// counted here, for many places at once. Where one place would be more than between two looks
    /// at the clock, all places are done for some lanes, and then for the next ones: nothing is
    /// asked for each place or lane. What a lane gives must not depend on the others.
    fn slide(
        &self,
        call: &Call,
        input: &[usize],
        steps: &[usize],
        [lanes, each]: [usize; 2],
        mut f: impl FnMut(usize, &[(usize, usize)], Range<usize>),
    ) -> Result<()> {
        let offsets = strides(input);
        // Saturates only for a kernel that no weights can be of, and then it is not read.
        let taps = strides(&self.kernel);
        let empty = input.contains(&0);
        let most = self.kernel.iter().zip(input);
        let most = most.fold(1u64, |n, (k, size)| n.saturating_mul(*k.min(size) as u64));
        // Two lists of pairs.
        call.bytes_fit(most.saturating_mul(32), input)?;
        let mut place = vec![0; steps.len()];
        let (mut inside, mut next) = (Vec::new(), Vec::new());
        // No place has more taps than this, and each dimension finds at most as many. One over
        // padding alone still goes over its lanes.
        let most = usize::try_from(most).unwrap_or(usize::MAX).max(1);
        let finding = most.saturating_mul(input.len());
        let lane = most.saturating_mul(each).max(1);
        // As many that to find the taps again for each part takes no longer than the lanes.
        let part = (WORK.max(finding) / lane).max(1);
        for from in (0..lanes).step_by(part) {
            let lanes = from..lanes.min(from.saturating_add(part));
            let whole = finding.saturating_add(lane.saturating_mul(lanes.len()));
            for places in call.room.rounds(count(steps).unwrap_or(0), whole) {
                for index in places? {
                    unravel(index, steps, &mut place);
                    inside.clear();
                    if !empty {
                        inside.push((0, 0));
                    }
                    for axis in 0..input.len() {
                        let (at, before) = (place[axis] * self.strides[axis], self.pads[axis][0]);
                        let dilation = self.dilations[axis];
                        let low = before.saturating_sub(at).div_ceil(dilation);
                        let high = before.saturating_add(input[axis]).saturating_sub(at);
                        let high = high.div_ceil(dilation).min(self.kernel[axis]);
                        next.clear();
                        for &(offset, tap) in &inside {
                            next.extend((low..high).map(|k| {
                                let found = at + k * dilation - before;
                                let tap = k.saturating_mul(taps[axis]).saturating_add(tap);
                                (offset + found * offsets[axis], tap)
                            }));
                        }
                        std::mem::swap(&mut inside, &mut next);
                    }
                    f(index, &inside, lanes.clone());
                }
            }
        }
        Ok(())
    }
}

fn halves(total: usize, more_after: bool) -> [usize; 2] {
    let (less, more) = (total / 2, total - total / 2);
    if more_after {
        [less, more]
    } else {
        [more, less]
    }
}

fn unravel(mut index: usize, shape: &[usize], into: &mut [usize]) {
    for axis in (0..shape.len()).rev() {
        into[axis] = index % shape[axis];
        index /= shape[axis];
    }
}

/// The batch, the channels and the rest of a shape.
fn parts<'a>(call: &Call, array: &'a Array) -> Result<(usize, usize, &'a [usize])> {
    match array.shape() {
        [batch, channels, rest @ ..] if !rest.is_empty() => Ok((*batch, *channels, rest)),
        shape => Err(call.invalid(format!("an input of {shape:?}"))),
    }
}

/// The groups, checked to divide both numbers of channels.
fn groups(call: &Call, channels: [usize; 2]) -> Result<usize> {
    let group = usize::try_from(call.int("group", 1)?).unwrap_or(0);
    if group == 0 || channels.iter().any(|c| c % group != 0) {
        return Err(call.invalid(format!("{channels:?} channels in {group} groups")));
    }
    Ok(group)
}

/// Refuses element types that no convolution or average is of.
fn of_floats(call: &Call, array: &Array) -> Result<()> {
    match array.element_type() {
        kind if kind.is_float() => Ok(()),
        other => Err(call.invalid(format!("an input of {other}"))),
    }
}

/// The kernel of the weights, which the attribute may repeat.
fn kernel_of(call: &Call, weights: &[usize]) -> Result<Vec<usize>> {
    let kernel = weights.get(2..).unwrap_or_default().to_vec();
    if let Some(given) = call.list("kernel_shape")? {
        let same =
            given.len() == kernel.len() && given.iter().zip(&kernel).all(|(g, k)| *g == *k as i64);
        if !same {
            return Err(call.invalid(format!("kernel_shape {given:?} of weights {weights:?}")));
        }
    }
    Ok(kernel)
}

/// Checks the types of a convolution's inputs and the shape of its bias.
fn check_inputs(call: &Call, array: &Array, weights: &Array, channels: usize) -> Result<()> {
    of_floats(call, array)?;
    let bias = call.optional(2)?;
    for other in [Some(weights), bias].into_iter().flatten() {
        if other.element_type() != array.element_type() {
            return Err(call.invalid(format!(
                "inputs of {} and {}",
                array.element_type(),
                other.element_type()
            )));
        }
    }
    match bias {
        Some(bias) if bias.shape() != [channels] => Err(call.invalid(format!(
            "a bias of {:?} for {channels} channels",
            bias.shape()
        ))),
        _ => Ok(()),
    }
}

/// The bias, of zeros when there is none; [`check_inputs`] has seen its shape.
fn bias(call: &Call, channels: usize) -> Result<Vec<f64>> {
    match call.optional(2)? {
        None => Ok(vec![0.0; channels]),
        Some(_) => call.floats(2),
    }
}

pub(super) fn conv(call: &Call) -> Result<Vec<Value>> {
    let (array, weights) = (call.array(0)?, call.array(1)?);
    let (batch, channels, rest) = parts(call, array)?;
    let (made, per_group, _) = parts(call, weights)?;
    let group = groups(call, [channels, made])?;
    if per_group.checked_mul(group) != Some(channels) {
        return Err(call.invalid(format!(
            "weights of {:?} for {:?}",
            weights.shape(),
            array.shape()
        )));
    }
    check_inputs(call, array, weights, made)?;
    let mut window = Window::of(call, rest, kernel_of(call, weights.shape())?)?;
    let steps = window.steps(call, rest, false)?;
    let shape = [&[batch, made], steps.as_slice()].concat();
    let total = call.elements(&shape)?;
    // The other sizes of an empty result can be huge: nothing is walked.
    if total == 0 {
        return Ok(vec![nothing(array.element_type(), shape)?]);
    }
    let bias = bias(call, made)?;
    let (x, w) = (call.floats(0)?, call.floats(1)?);
    let size = count(rest).unwrap_or(0);
    let taps = window
        .kernel
        .iter()
        .fold(1usize, |n, k| n.saturating_mul(*k));
    let places = count(&steps).unwrap_or(0);
    let mut out = vec![0.0; total];
    // With weights or an input of nothing only the bias is left, and the other sizes can be huge.
    if x.is_empty() || w.is_empty() {
        for (at, values) in out.chunks_mut(places).enumerate() {
            values.fill(bias[at % made]);
        }
        return call.result(array, shape, out);
    }
    // Of each group.
    let filters = made / group;
    let work = [batch * made, per_group];
    window.slide(call, rest, &steps, work, |place, inside, lanes| {
        for (at, bias) in lanes.map(|at| (at, bias[at % made])) {
            let (n, m) = (at / made, at % made);
            let first = m / filters * per_group;
            let mut sum = bias;
            for c in 0..per_group {
                let x = &x[(n * channels + first + c) * size..][..size];
                let w = &w[(m * per_group + c) * taps..][..taps];
                sum += inside.iter().map(|(i, t)| x[*i] * w[*t]).sum::<f64>();
            }
            out[at * places + place] = sum;
        }
    })?;
    call.result(array, shape, out)
}

/// The sizes `output_shape` asks for, without the batch and the channels, which some files give.
fn output_shape(call: &Call, [batch, made]: [usize; 2], rank: usize) -> Result<Option<Vec<usize>>> {
    let Some(given) = call.list("output_shape")? else {
        return Ok(None);
    };
    let wrong = || call.invalid(format!("output_shape {given:?} for {rank} dimensions"));
    let spatial = match given.len().checked_sub(rank) {
        Some(0) => given,
        Some(2) if given[..2] == [batch as i64, made as i64] => &given[2..],
        _ => return Err(wrong()),
    };
    let sizes = spatial.iter().map(|v| usize::try_from(*v).ok());
    sizes
        .collect::<Option<Vec<_>>>()
        .ok_or_else(wrong)
        .map(Some)
}

pub(super) fn conv_transpose(call: &Call) -> Result<Vec<Value>> {
    let (array, weights) = (call.array(0)?, call.array(1)?);
    let (batch, channels, rest) = parts(call, array)?;
    let (taken, per_group, _) = parts(call, weights)?;
    let group = groups(call, [channels, channels])?;
    if taken != channels {
        return Err(call.invalid(format!(
            "weights of {:?} for {:?}",
            weights.shape(),
            array.shape()
        )));
    }
    let made = per_group
        .checked_mul(group)
        .ok_or_else(|| call.invalid("too many channels"))?;
    check_inputs(call, array, weights, made)?;
    let rank = rest.len();
    let extra = list(call, "output_padding", rank, 0, 0)?;
    // Checks the attributes. The pads of SAME are not those of a Conv, and are made here.
    let window = Window::of(call, rest, kernel_of(call, weights.shape())?)?;
    let wanted = output_shape(call, [batch, made], rank)?;
    let same = matches!(window.auto, AutoPad::SameUpper | AutoPad::SameLower);
    let mut sizes = Vec::new();
    // What is cut before each dimension of the whole result.
    let mut before = Vec::new();
    for axis in 0..rank {
        let (stride, dilation) = (window.strides[axis], window.dilations[axis]);
        if extra[axis] >= stride && extra[axis] >= dilation {
            return Err(call.invalid(format!(
                "output_padding {extra:?} is not less than the strides or the dilations"
            )));
        }
        let steps = rest[axis]
            .checked_sub(1)
            .ok_or_else(|| call.invalid("no elements"))?;
        let whole = steps
            .checked_mul(stride)
            .and_then(|w| w.checked_add(extra[axis] + window.reach(axis)))
            .ok_or_else(|| call.unsupported(format!("an input of {rest:?}")))?;
        let goal = match &wanted {
            Some(wanted) => Some(wanted[axis]),
            None if same => Some(
                rest[axis]
                    .checked_mul(stride)
                    .ok_or_else(|| call.unsupported(format!("an input of {rest:?}")))?,
            ),
            None => None,
        };
        let (cut, size) = match goal {
            Some(goal) => {
                // A goal larger than the whole stays empty at the end, as a transposed
                // Conv of that size would leave it.
                let total = whole.saturating_sub(goal);
                let [start, _] = halves(total, window.auto == AutoPad::SameUpper);
                (start, goal)
            }
            None => {
                let [start, end] = window.pads[axis];
                let size = whole.checked_sub(start + end);
                let size = size.ok_or_else(|| call.invalid(format!("pads {:?}", window.pads)))?;
                (start, size)
            }
        };
        before.push(cut);
        sizes.push(size);
    }
    let shape = [&[batch, made], sizes.as_slice()].concat();
    let total = call.elements(&shape)?;
    if total == 0 {
        return Ok(vec![nothing(array.element_type(), shape)?]);
    }
    let bias = bias(call, made)?;
    let (x, w) = (call.floats(0)?, call.floats(1)?);
    let places = count(&sizes).unwrap_or(0);
    let mut out = vec![0.0; total];
    // With weights or an input of nothing only the bias is left, and a kernel can be huge.
    if !x.is_empty() && !w.is_empty() {
        let taps = count(&window.kernel).unwrap_or(0);
        call.bytes_fit((taps as u64).saturating_mul(16), weights.shape())?;
        // No element of the input reaches more places than there are taps, which are tried for each.
        let whole = (batch * channels)
            .saturating_mul(per_group)
            .saturating_add(1)
            .saturating_mul(taps);
        let spread = Spread {
            window: &window,
            before: &before,
            rest,
            sizes: &sizes,
            batch,
            channels,
            group,
            per_group,
            whole,
        };
        match whole <= WORK {
            true => spread.add::<false>(call.room, &x, &w, &mut out)?,
            false => spread.add::<true>(call.room, &x, &w, &mut out)?,
        }
    }
    for (at, values) in out.chunks_mut(places).enumerate() {
        values.iter_mut().for_each(|v| *v += bias[at % made]);
    }
    call.result(array, shape, out)
}

/// How a ConvTranspose adds what each element of the input gives to the places that it reaches.
struct Spread<'a> {
    window: &'a Window,
    /// What is cut before each dimension.
    before: &'a [usize],
    /// The input and the output, without the batch and the channels.
    rest: &'a [usize],
    sizes: &'a [usize],
    batch: usize,
    channels: usize,
    group: usize,
    per_group: usize,
    /// The most steps for one place of the input.
    whole: usize,
}

impl Spread<'_> {
    /// `LARGE` is for places of more steps than between two looks at the clock, whose lanes are
    /// counted too: to ask for each lane of a small one would take a good part of its time.
    fn add<const LARGE: bool>(
        &self,
        room: &Room,
        x: &[f64],
        w: &[f64],
        out: &mut [f64],
    ) -> Result<()> {
        let (window, rest, sizes, before) = (self.window, self.rest, self.sizes, self.before);
        let (batch, channels, per_group) = (self.batch, self.channels, self.per_group);
        let made = per_group * self.group;
        // Of each group.
        let inputs = channels / self.group;
        let (size, places) = (count(rest).unwrap_or(0), count(sizes).unwrap_or(0));
        let taps = count(&window.kernel).unwrap_or(0);
        let steps = strides(sizes);
        let rank = rest.len();
        let (mut place, mut tap) = (vec![0; rank], vec![0; rank]);
        let mut reached = Vec::new();
        for elements in room.rounds(size, self.whole) {
            for index in elements? {
                unravel(index, rest, &mut place);
                reached.clear();
                'taps: for t in 0..taps {
                    unravel(t, &window.kernel, &mut tap);
                    let mut offset = 0;
                    for axis in 0..rank {
                        let full =
                            place[axis] * window.strides[axis] + tap[axis] * window.dilations[axis];
                        match full.checked_sub(before[axis]) {
                            Some(at) if at < sizes[axis] => offset += at * steps[axis],
                            _ => continue 'taps,
                        }
                    }
                    reached.push((offset, t));
                }
                for (n, c) in (0..batch * channels).map(|at| (at / channels, at % channels)) {
                    if LARGE {
                        room.work(per_group.saturating_mul(reached.len().max(1)))?;
                    }
                    let value = x[(n * channels + c) * size + index];
                    let first = c / inputs * per_group;
                    for m in 0..per_group {
                        let out = &mut out[(n * made + first + m) * places..][..places];
                        let w = &w[(c * per_group + m) * taps..][..taps];
                        reached.iter().for_each(|(o, t)| out[*o] += value * w[*t]);
                    }
                }
            }
        }
        Ok(())
    }
}

/// The window of a pool, its places and the shape of what it makes.
fn pool(call: &Call, array: &Array) -> Result<(Window, Vec<usize>, Vec<usize>)> {
    let (batch, channels, rest) = parts(call, array)?;
    let given = call
        .list("kernel_shape")?
        .ok_or_else(|| call.invalid("no kernel_shape"))?;
    let kernel = given
        .iter()
        .map(|k| usize::try_from((*k).clamp(0, MOST_SIZE as i64)).expect("small"))
        .collect();
    let mut window = Window::of(call, rest, kernel)?;
    let ceil = call.flag("ceil_mode", false)?;
    let steps = window.steps(call, rest, ceil)?;
    let shape = [&[batch, channels], steps.as_slice()].concat();
    call.elements(&shape)?;
    Ok((window, steps, shape))
}

pub(super) fn max_pool(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    if !matches!(array.element_type(), ElementType::Int8 | ElementType::Uint8) {
        of_floats(call, array)?;
    }
    let by_columns = call.flag("storage_order", false)?;
    let (window, steps, shape) = pool(call, array)?;
    if shape.contains(&0) {
        return Ok(vec![
            nothing(array.element_type(), shape.clone())?,
            nothing(ElementType::Int64, shape)?,
        ]);
    }
    let rest = &array.shape()[2..];
    let (size, places) = (count(rest).unwrap_or(0), count(&steps).unwrap_or(0));
    let numbers = call.numbers(array)?;
    // A NaN is the largest, and the first one stays.
    let larger = |a: usize, b: usize| match &numbers {
        Numbers::Floats(v) => v[a] > v[b] || (v[a].is_nan() && !v[b].is_nan()),
        Numbers::Integers(v) => v[a] > v[b],
    };
    let mut picked = vec![0; count(&shape).unwrap_or(0)];
    let mut empty = false;
    let work = [shape[0] * shape[1], 1];
    window.slide(call, rest, &steps, work, |place, inside, lanes| {
        for lane in lanes {
            let mut taps = inside.iter().map(|(i, _)| lane * size + i);
            let Some(first) = taps.next() else {
                empty = true;
                return;
            };
            picked[lane * places + place] =
                taps.fold(first, |best, at| if larger(at, best) { at } else { best });
        }
    })?;
    if empty {
        return Err(call.unsupported("a window over padding alone"));
    }
    // The indices count the columns first when asked to. The picked places and the indices are
    // held together with the order, 8 bytes each.
    let held = (size as u64).saturating_add(2 * picked.len() as u64);
    call.bytes_fit(held.saturating_mul(8), array.shape())?;
    let order: Vec<usize> = match by_columns {
        false => (0..size).collect(),
        true => {
            let mut steps = vec![1isize; rest.len()];
            for axis in 1..rest.len() {
                steps[axis] = steps[axis - 1] * rest[axis - 1] as isize;
            }
            walk(rest, 0, &steps)
        }
    };
    let indices: Vec<i64> = picked
        .iter()
        .map(|at| (at / size * size + order[at % size]) as i64)
        .collect();
    let indices = Array::new(&shape, &indices)?;
    Ok(vec![
        call.take(array, shape, &picked, None)?.into(),
        indices.into(),
    ])
}

pub(super) fn average_pool(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    of_floats(call, array)?;
    // Then those that `ceil_mode` adds after the padding count too.
    let counts_pads = call.flag("count_include_pad", false)?;
    let (window, steps, shape) = pool(call, array)?;
    if shape.contains(&0) {
        return Ok(vec![nothing(array.element_type(), shape)?]);
    }
    let rest = &array.shape()[2..];
    let (size, places) = (count(rest).unwrap_or(0), count(&steps).unwrap_or(0));
    let all: f64 = window.kernel.iter().map(|k| *k as f64).product();
    let x = call.floats(0)?;
    let mut out = vec![0.0; count(&shape).unwrap_or(0)];
    let mut empty = false;
    let work = [shape[0] * shape[1], 1];
    window.slide(call, rest, &steps, work, |place, inside, lanes| {
        empty |= inside.is_empty();
        let taps = if counts_pads {
            all
        } else {
            inside.len() as f64
        };
        for lane in lanes {
            let sum: f64 = inside.iter().map(|(i, _)| x[lane * size + i]).sum();
            out[lane * places + place] = sum / taps;
        }
    })?;
    if empty && !counts_pads {
        return Err(call.unsupported("a window over padding alone"));
    }
    call.result(array, shape, out)
}

pub(super) fn global_average_pool(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    of_floats(call, array)?;
    let (batch, channels, rest) = parts(call, array)?;
    let shape = [&[batch, channels], vec![1; rest.len()].as_slice()].concat();
    if call.elements(&shape)? == 0 {
        return Ok(vec![nothing(array.element_type(), shape)?]);
    }
    let size = count(rest).unwrap_or(0);
    if size == 0 {
        return Err(call.invalid("no elements"));
    }
    let means = call.floats(0)?;
    let means = means
        .chunks(size)
        .map(|v| v.iter().sum::<f64>() / size as f64)
        .collect();
    call.result(array, shape, means)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::cpu::tests::{run, run_in};
    use crate::onnx::testing::Attr;

    fn floats(shape: &[usize], values: &[f32]) -> Value {
        Array::new(shape, values).unwrap().into()
    }

    /// 1, 2, 3 and so on, in `shape`.
    fn counting(shape: &[usize]) -> Value {
        let values: Vec<f32> = (1..=count(shape).unwrap()).map(|v| v as f32).collect();
        floats(shape, &values)
    }

    fn ones(shape: &[usize]) -> Value {
        floats(shape, &vec![1.0; count(shape).unwrap()])
    }

    /// The shape and the elements of the only output.
    fn made(op: &str, inputs: &[Value], attributes: &[Attr]) -> (Vec<usize>, Vec<f32>) {
        let out = run(22, op, inputs, attributes).unwrap();
        (out.shape().to_vec(), out.to_vec().unwrap())
    }

    #[test]
    fn many_places_are_counted_at_once() {
        use crate::onnx::cpu::tests::ASKED;
        use crate::onnx::testing::{Attr, ModelBuilder};
        use crate::onnx::{Model, Runner, RunnerOptions};
        // About 2^22 steps, in small places, in one place of many lanes, and in one of many taps.
        // The last Conv has one place over the input and one over padding, which still goes over
        // the channels.
        for (op, x, w, pads, looks_of) in [
            ("Conv", [1, 1, 1 << 18], [1, 1, 8], [0, 0], 3..=16),
            ("Conv", [1, 1, 8], [1 << 19, 1, 8], [0, 0], 3..=16),
            ("Conv", [1, 1 << 19, 8], [1, 1 << 19, 8], [0, 0], 3..=16),
            ("Conv", [1, 2048, 1], [2048, 2048, 1], [1, 0], 8..=16),
            ("ConvTranspose", [1, 1, 1 << 18], [1, 1, 8], [0, 0], 3..=16),
            ("ConvTranspose", [1 << 19, 1, 1], [1, 1, 8], [0, 0], 3..=16),
        ] {
            let mut b = ModelBuilder::new(22);
            b.input("x", &[-1, -1, -1]).input("w", &[-1, -1, -1]);
            b.node(op, &["x", "w"], &["y"], &[Attr::Ints("pads", &pads)])
                .output("y", &[-1, -1, -1]);
            let options = RunnerOptions::default().time(std::time::Duration::MAX);
            let runner = Runner::new(&Model::load(&b.build()).unwrap(), options).unwrap();
            let before = ASKED.get();
            runner.run(&[("x", ones(&x)), ("w", ones(&w))]).unwrap();
            let looks = ASKED.get() - before;
            // Two are of the start and of the node.
            assert!(looks_of.contains(&looks), "{op} of {x:?} by {w:?}: {looks}");
        }
    }

    /// What the node is refused with.
    fn refused(op: &str, inputs: &[Value], attributes: &[Attr]) -> String {
        match run_in(1 << 20, 22, op, inputs, attributes, 1) {
            Ok(_) => panic!("{op} of {inputs:?} is not refused"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn any_number_of_dimensions_and_any_batch() {
        // One dimension, two batches.
        let x = counting(&[2, 1, 3]);
        let (shape, values) = made("Conv", &[x, ones(&[1, 1, 2])], &[]);
        assert_eq!((shape, values), (vec![2, 1, 2], vec![3., 5., 9., 11.]));
        let x = counting(&[1, 1, 2, 2, 2]);
        let (shape, values) = made("Conv", &[x.clone(), ones(&[1, 1, 2, 2, 2])], &[]);
        assert_eq!((shape, values), (vec![1, 1, 1, 1, 1], vec![36.]));
        let pool = [Attr::Ints("kernel_shape", &[2, 2, 2])];
        assert_eq!(
            made("AveragePool", std::slice::from_ref(&x), &pool).1,
            [4.5]
        );
        assert_eq!(made("MaxPool", std::slice::from_ref(&x), &pool).1, [8.]);
        assert_eq!(made("GlobalAveragePool", &[x], &[]).1, [4.5]);
    }

    #[test]
    fn channels_are_taken_by_group_and_a_bias_added() {
        let x = floats(&[1, 4, 1], &[1., 2., 3., 4.]);
        let inputs = [x, ones(&[2, 2, 1]), floats(&[2], &[100., 200.])];
        let (_, values) = made("Conv", &inputs, &[Attr::Int("group", 2)]);
        assert_eq!(values, [103., 207.]);
    }

    #[test]
    fn what_does_not_fit_together_is_an_error() {
        let x = ones(&[1, 3, 4]);
        for (weights, attribute, what) in [
            (ones(&[2, 1, 1]), Attr::Int("group", 2), "groups"),
            (ones(&[3, 1, 1]), Attr::Int("group", 0), "groups"),
            (ones(&[1, 2, 1]), Attr::Int("group", 1), "weights"),
            (ones(&[1, 3, 5]), Attr::Int("group", 1), "does not fit"),
            (ones(&[1, 3, 1, 1]), Attr::Int("group", 1), "a kernel"),
            (
                ones(&[1, 3, 2]),
                Attr::Ints("kernel_shape", &[3]),
                "kernel_shape",
            ),
            (ones(&[1, 3, 2]), Attr::Ints("strides", &[0]), "strides"),
            (ones(&[1, 3, 2]), Attr::Ints("dilations", &[0]), "dilations"),
            (
                ones(&[1, 3, 2]),
                Attr::Ints("dilations", &[4]),
                "does not fit",
            ),
            (ones(&[1, 3, 2]), Attr::Ints("strides", &[1, 1]), "strides"),
            (ones(&[1, 3, 2]), Attr::Ints("pads", &[-1, 0]), "pads"),
            (ones(&[1, 3, 2]), Attr::Str("auto_pad", "SAME"), "auto_pad"),
        ] {
            let said = refused("Conv", &[x.clone(), weights], &[attribute]);
            assert!(said.contains(what), "{said}");
        }
        let both = [Attr::Str("auto_pad", "VALID"), Attr::Ints("pads", &[1, 0])];
        let said = refused("Conv", &[x.clone(), ones(&[1, 3, 2])], &both);
        assert!(said.contains("auto_pad"), "{said}");
        for attribute in [
            Attr::Ints("pads", &[1 << 40, 0]),
            Attr::Ints("strides", &[i64::MAX]),
        ] {
            let inputs = [x.clone(), ones(&[1, 3, 2])];
            let found = run_in(1 << 20, 22, "Conv", &inputs, &[attribute], 1);
            assert!(
                matches!(found, Err(crate::Error::Unsupported(_))),
                "{found:?}"
            );
        }
    }

    #[test]
    fn types_and_the_bias_are_checked() {
        let x = ones(&[1, 1, 2]);
        let ints: Value = Array::new(&[1, 1, 2], &[1i32, 2]).unwrap().into();
        let doubles: Value = Array::new(&[1, 1, 1], &[1f64]).unwrap().into();
        refused("Conv", &[ints.clone(), ones(&[1, 1, 1])], &[]);
        refused("Conv", &[x.clone(), doubles.clone()], &[]);
        refused("ConvTranspose", &[x.clone(), doubles], &[]);
        refused("Conv", &[x.clone(), ones(&[1, 1, 1]), ones(&[2])], &[]);
        refused("Conv", &[x, ones(&[1, 1, 1]), ones(&[1, 1])], &[]);
        let pool = [Attr::Ints("kernel_shape", &[1])];
        for op in ["AveragePool", "MaxPool", "GlobalAveragePool"] {
            refused(op, std::slice::from_ref(&ints), &pool);
        }
        // MaxPool takes integers of 8 bits too.
        let bytes: Value = Array::new(&[1, 1, 2], &[1u8, 200]).unwrap().into();
        let out = run(22, "MaxPool", &[bytes], &[Attr::Ints("kernel_shape", &[2])]).unwrap();
        assert_eq!(out.to_vec::<u8>().unwrap(), [200]);
    }

    #[test]
    fn same_puts_the_odd_pad_at_one_end() {
        let same = |side, kernel: usize, stride: &'static [i64]| {
            let attributes = [Attr::Str("auto_pad", side), Attr::Ints("strides", stride)];
            made(
                "Conv",
                &[counting(&[1, 1, 3]), ones(&[1, 1, kernel])],
                &attributes,
            )
            .1
        };
        assert_eq!(same("SAME_UPPER", 2, &[1]), [3., 5., 3.]);
        assert_eq!(same("SAME_LOWER", 2, &[1]), [1., 3., 5.]);
        assert_eq!(same("SAME_UPPER", 3, &[2]), [3., 5.]);
        // A kernel shorter than the stride needs none.
        assert_eq!(same("SAME_UPPER", 1, &[2]), [1., 3.]);
        assert_eq!(same("VALID", 2, &[1]), [3., 5.]);
    }

    #[test]
    fn same_of_an_empty_dimension_has_no_places() {
        let x = floats(&[1, 1, 0], &[]);
        for side in ["SAME_UPPER", "SAME_LOWER"] {
            let attributes = [Attr::Str("auto_pad", side)];
            let (shape, _) = made("Conv", &[x.clone(), ones(&[1, 1, 3])], &attributes);
            assert_eq!(shape, [1, 1, 0]);
        }
    }

    #[test]
    fn a_kernel_far_larger_than_the_input_is_not_walked() {
        // All taps but two are in the padding.
        let attributes = [
            Attr::Ints("kernel_shape", &[1 << 20]),
            Attr::Str("auto_pad", "SAME_UPPER"),
        ];
        let (_, values) = made("MaxPool", &[counting(&[1, 1, 2])], &attributes);
        assert_eq!(values, [2., 2.]);
        let (_, values) = made("AveragePool", &[counting(&[1, 1, 2])], &attributes);
        assert_eq!(values, [1.5, 1.5]);
        // 2^40 taps, of which 4 are inside.
        let square = [
            Attr::Ints("kernel_shape", &[1 << 20, 1 << 20]),
            Attr::Str("auto_pad", "SAME_UPPER"),
        ];
        let (_, values) = made("MaxPool", &[counting(&[1, 1, 2, 2])], &square);
        assert_eq!(values, [4.; 4]);
        for kernel in [&[1i64 << 62][..], &[i64::MAX], &[-1], &[0]] {
            let attributes = [
                Attr::Ints("kernel_shape", kernel),
                Attr::Str("auto_pad", "SAME_UPPER"),
            ];
            refused("MaxPool", &[counting(&[1, 1, 2])], &attributes);
        }
        let attributes = [
            Attr::Ints("kernel_shape", &[1 << 20]),
            Attr::Ints("dilations", &[1 << 20]),
            Attr::Str("auto_pad", "SAME_UPPER"),
        ];
        refused("AveragePool", &[counting(&[1, 1, 2])], &attributes);
    }

    #[test]
    fn with_ceil_mode_a_window_starts_before_the_padding_after_it() {
        let pool = |size: usize, pads: &'static [i64], ceil| {
            let attributes = [
                Attr::Ints("kernel_shape", &[2]),
                Attr::Ints("strides", &[2]),
                Attr::Ints("pads", pads),
                Attr::Int("ceil_mode", ceil),
            ];
            made("MaxPool", &[counting(&[1, 1, size])], &attributes).1
        };
        assert_eq!(pool(5, &[0, 0], 0), [2., 4.]);
        assert_eq!(pool(5, &[0, 0], 1), [2., 4., 5.]);
        // The third would start in the padding at the end.
        assert_eq!(pool(4, &[0, 1], 1), [2., 4.]);
        // VALID has no window that reaches over the end.
        let attributes = [
            Attr::Ints("kernel_shape", &[2]),
            Attr::Ints("strides", &[2]),
            Attr::Str("auto_pad", "VALID"),
            Attr::Int("ceil_mode", 1),
        ];
        assert_eq!(
            made("MaxPool", &[counting(&[1, 1, 5])], &attributes).1,
            [2., 4.]
        );
        let attributes = [Attr::Ints("kernel_shape", &[2]), Attr::Int("ceil_mode", 2)];
        refused("MaxPool", &[counting(&[1, 1, 5])], &attributes);
    }

    #[test]
    fn an_average_counts_the_pads_when_asked_to() {
        let pool = |include| {
            let attributes = [
                Attr::Ints("kernel_shape", &[2]),
                Attr::Ints("strides", &[2]),
                Attr::Ints("pads", &[1, 0]),
                Attr::Int("ceil_mode", 1),
                Attr::Int("count_include_pad", include),
            ];
            made("AveragePool", &[counting(&[1, 1, 4])], &attributes).1
        };
        // The last window reaches over the end by one.
        assert_eq!(pool(0), [1., 2.5, 4.]);
        assert_eq!(pool(1), [0.5, 2.5, 2.]);
        let attributes = [
            Attr::Ints("kernel_shape", &[2]),
            Attr::Int("count_include_pad", -1),
        ];
        refused("AveragePool", &[counting(&[1, 1, 4])], &attributes);
    }

    #[test]
    fn a_window_over_padding_alone_has_no_number() {
        let attributes = [
            Attr::Ints("kernel_shape", &[2]),
            Attr::Ints("pads", &[2, 0]),
        ];
        for op in ["MaxPool", "AveragePool"] {
            let said = refused(op, &[counting(&[1, 1, 2])], &attributes);
            assert!(said.contains("padding alone"), "{said}");
        }
        // A Conv is 0 there, and its bias.
        let inputs = [
            floats(&[1, 1, 0], &[]),
            ones(&[1, 1, 2]),
            floats(&[1], &[7.]),
        ];
        let (shape, values) = made("Conv", &inputs, &[Attr::Ints("pads", &[2, 2])]);
        assert_eq!((shape, values), (vec![1, 1, 3], vec![7.; 3]));
    }

    #[test]
    fn indices_count_over_the_whole_tensor() {
        let x = floats(
            &[2, 1, 2, 3],
            &[0., 9., 0., 0., 0., 0., 0., 0., 0., 0., 0., 9.],
        );
        for (order, expected) in [(0, [1i64, 11]), (1, [2, 11])] {
            let attributes = [
                Attr::Ints("kernel_shape", &[2, 3]),
                Attr::Int("storage_order", order),
            ];
            let out = run_in(
                1 << 20,
                22,
                "MaxPool",
                std::slice::from_ref(&x),
                &attributes,
                2,
            );
            let indices = out.unwrap()[1].array().unwrap().to_vec::<i64>().unwrap();
            assert_eq!(indices, expected, "storage_order {order}");
        }
        let attributes = [
            Attr::Ints("kernel_shape", &[1, 1]),
            Attr::Int("storage_order", 2),
        ];
        refused("MaxPool", &[x], &attributes);
    }

    #[test]
    fn a_nan_is_the_largest() {
        let pool = [Attr::Ints("kernel_shape", &[3])];
        for values in [[f32::NAN, 1., 2.], [1., f32::NAN, 2.], [2., 1., f32::NAN]] {
            let out = made("MaxPool", &[floats(&[1, 1, 3], &values)], &pool).1;
            assert!(out[0].is_nan(), "{values:?} {out:?}");
        }
    }

    #[test]
    fn a_transposed_conv_of_a_size_asked_for() {
        let x = floats(&[1, 1, 2], &[1., 2.]);
        let w = floats(&[1, 1, 2], &[1., 10.]);
        let transposed =
            |attributes: &[Attr]| made("ConvTranspose", &[x.clone(), w.clone()], attributes).1;
        let stride = || Attr::Ints("strides", &[2]);
        assert_eq!(transposed(&[stride()]), [1., 10., 2., 20.]);
        // What output_padding adds is past the end of the whole result, or cut by the pads.
        let extra = || Attr::Ints("output_padding", &[1]);
        assert_eq!(transposed(&[stride(), extra()]), [1., 10., 2., 20., 0.]);
        let pads = Attr::Ints("pads", &[1, 1]);
        assert_eq!(transposed(&[stride(), extra(), pads]), [10., 2., 20.]);
        // output_shape: the odd one is cut at the start, at the end for SAME_UPPER.
        let three = || Attr::Ints("output_shape", &[3]);
        assert_eq!(transposed(&[stride(), three()]), [10., 2., 20.]);
        let upper = Attr::Str("auto_pad", "SAME_UPPER");
        assert_eq!(transposed(&[stride(), three(), upper]), [1., 10., 2.]);
        let whole = Attr::Ints("output_shape", &[1, 1, 6]);
        assert_eq!(transposed(&[stride(), whole]), [1., 10., 2., 20., 0., 0.]);
        // SAME is as many for each as the stride, also when that is more than there is.
        for side in ["SAME_UPPER", "SAME_LOWER"] {
            let attributes = [Attr::Ints("strides", &[3]), Attr::Str("auto_pad", side)];
            assert_eq!(transposed(&attributes), [1., 10., 0., 2., 20., 0.]);
        }
    }

    #[test]
    fn a_wrong_output_shape_or_padding_is_an_error() {
        let inputs = [ones(&[1, 1, 2]), ones(&[1, 1, 2])];
        for (attribute, what) in [
            (Attr::Ints("output_shape", &[3, 3]), "output_shape"),
            (Attr::Ints("output_shape", &[]), "output_shape"),
            (Attr::Ints("output_shape", &[2, 1, 3]), "output_shape"),
            (Attr::Ints("output_shape", &[-1]), "output_shape"),
            (Attr::Ints("output_shape", &[i64::MAX]), "memory"),
            (Attr::Ints("output_padding", &[1]), "output_padding"),
            (Attr::Ints("output_padding", &[1, 0]), "output_padding"),
            (Attr::Ints("output_padding", &[-1]), "output_padding"),
            (Attr::Ints("output_padding", &[i64::MAX]), "output_padding"),
            (Attr::Ints("pads", &[2, 2]), "pads"),
        ] {
            let said = refused("ConvTranspose", &inputs, &[attribute]);
            assert!(said.contains(what), "{said}");
        }
    }

    #[test]
    fn empty_tensors_with_huge_sizes_are_not_walked() {
        const HUGE: usize = 1 << (usize::BITS - 3);
        let empty = |shape: &[usize]| floats(shape, &[]);
        let pool = [Attr::Ints("kernel_shape", &[1])];
        let x = empty(&[0, 1, HUGE]);
        assert_eq!(
            made("Conv", &[x.clone(), ones(&[1, 1, 1])], &[]).0,
            [0, 1, HUGE]
        );
        let (shape, _) = made("ConvTranspose", &[x.clone(), ones(&[1, 1, 1])], &[]);
        assert_eq!(shape, [0, 1, HUGE]);
        for op in ["MaxPool", "AveragePool"] {
            assert_eq!(made(op, std::slice::from_ref(&x), &pool).0, [0, 1, HUGE]);
        }
        assert_eq!(made("GlobalAveragePool", &[x], &[]).0, [0, 1, 1]);
        // As many channels made, and none taken.
        let inputs = [empty(&[0, 0, 2]), empty(&[HUGE, 0, 1]), empty(&[0])];
        refused("Conv", &inputs, &[]);
        let inputs = [empty(&[0, 0, 2]), empty(&[HUGE, 0, 1])];
        assert_eq!(made("Conv", &inputs, &[]).0, [0, HUGE, 2]);
        // Weights of nothing can have any kernel: here of 2^40 taps, cut to one element.
        let inputs = [
            empty(&[1, 0, 1, 1]),
            empty(&[0, 1, 1 << 20, 1 << 20]),
            ones(&[1]),
        ];
        const HALF: i64 = 1 << 19;
        let pads = [Attr::Ints("pads", &[HALF, HALF, HALF - 1, HALF - 1])];
        let (shape, values) = made("ConvTranspose", &inputs, &pads);
        assert_eq!((shape, values), (vec![1, 1, 1, 1], vec![1.]));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_conv_of_no_channels_is_its_bias() {
        // The sizes of the input multiply to more than a usize.
        let inputs = [
            floats(&[1, 0, 1 << 42, 1 << 23], &[]),
            floats(&[1, 0, 1, 1], &[]),
            floats(&[1], &[3.]),
        ];
        let strides = [Attr::Ints("strides", &[1 << 23, 1 << 23])];
        let (shape, values) = made("Conv", &inputs, &strides);
        assert_eq!(shape, [1, 1, 1 << 19, 1]);
        assert_eq!(values, vec![3.; 1 << 19]);
    }

    #[test]
    fn with_ceil_mode_an_input_shorter_than_the_kernel_has_one_window() {
        for (size, kernel, stride, average) in [(1, 2, 2, 1.0), (2, 3, 2, 1.5), (2, 4, 3, 1.5)] {
            let kernel = [kernel];
            let stride = [stride];
            let attributes = [
                Attr::Ints("kernel_shape", &kernel),
                Attr::Ints("strides", &stride),
                Attr::Int("ceil_mode", 1),
            ];
            let x = counting(&[1, 1, size]);
            let (_, values) = made("MaxPool", std::slice::from_ref(&x), &attributes);
            assert_eq!(values, [size as f32]);
            let (_, values) = made("AveragePool", &[x], &attributes);
            assert_eq!(values, [average]);
        }
        // Short by a whole stride: there is none.
        let attributes = [
            Attr::Ints("kernel_shape", &[4]),
            Attr::Ints("strides", &[2]),
            Attr::Int("ceil_mode", 1),
        ];
        let said = refused("MaxPool", &[counting(&[1, 1, 2])], &attributes);
        assert!(said.contains("does not fit"), "{said}");
    }

    #[test]
    fn channels_of_a_group_that_overflow_are_an_error() {
        let inputs = [floats(&[1, 0, 1], &[]), floats(&[0, 4, 1], &[])];
        let group = [Attr::Int("group", 1 << 62)];
        refused("Conv", &inputs, &group);
        refused("ConvTranspose", &inputs, &group);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_transposed_conv_larger_than_a_usize_is_an_error() {
        let inputs = [floats(&[0, 1, 1 << 62], &[]), ones(&[1, 1, 1])];
        let said = refused("ConvTranspose", &inputs, &[Attr::Ints("strides", &[8])]);
        assert!(said.contains("an input of"), "{said}");
    }

    #[test]
    fn the_lists_of_a_window_need_room() {
        let said = |memory, op, inputs: &[Value], attributes: &[Attr]| match run_in(
            memory, 22, op, inputs, attributes, 1,
        ) {
            Ok(_) => panic!("{op} fits into {memory} bytes"),
            Err(error) => error.to_string(),
        };
        // The offsets of the taps of a window as large as the input: 32 bytes each, where its
        // numbers take 8.
        let attributes = [Attr::Ints("kernel_shape", &[1000])];
        let found = said(16_000, "MaxPool", &[ones(&[1, 1, 1000])], &attributes);
        assert!(found.contains("memory"), "{found}");
        // The picked places, the indices and the order of the elements: 24 bytes each.
        let attributes = [
            Attr::Ints("kernel_shape", &[1]),
            Attr::Int("storage_order", 1),
        ];
        let found = said(20_000, "MaxPool", &[ones(&[1, 1, 1000])], &attributes);
        assert!(found.contains("memory"), "{found}");
        // The taps of a transposed Conv: 16 bytes each, where the weights take 8.
        let inputs = [ones(&[1, 1, 1]), ones(&[1, 1, 1000])];
        let pads = [Attr::Ints("pads", &[500, 499])];
        let found = said(12_000, "ConvTranspose", &inputs, &pads);
        assert!(found.contains("memory"), "{found}");
    }

    #[test]
    fn a_transposed_conv_of_groups_and_a_dilation() {
        let x = floats(&[1, 2, 2], &[1., 2., 3., 4.]);
        let w = floats(&[2, 1, 2], &[1., 10., 100., 1000.]);
        let attributes = [Attr::Int("group", 2), Attr::Ints("dilations", &[2])];
        let (shape, values) = made("ConvTranspose", &[x, w], &attributes);
        assert_eq!(shape, [1, 2, 4]);
        assert_eq!(values, [1., 2., 10., 20., 300., 400., 3000., 4000.]);
    }

    #[test]
    fn a_huge_output_is_refused_before_it_is_made() {
        let x = ones(&[1, 1, 2]);
        let attributes = [Attr::Ints("pads", &[1 << 23, 1 << 23])];
        let said = refused("Conv", &[x.clone(), ones(&[1, 1, 1])], &attributes);
        assert!(said.contains("memory"), "{said}");
        let attributes = [Attr::Ints("strides", &[1 << 23])];
        let said = refused("ConvTranspose", &[x, ones(&[1, 1, 1])], &attributes);
        assert!(said.contains("memory"), "{said}");
    }
}
