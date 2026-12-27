//! Convolutions and pools, of any number of dimensions.

use super::{Call, strides, walk};
use crate::Result;
use crate::onnx::value::{Array, Numbers, Value, count};

/// What slides over the input: the attributes that convolutions and pools share, for each
/// dimension after the batch and the channels.
struct Window {
    kernel: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    /// Before and after.
    pads: Vec<[usize; 2]>,
}

fn list(call: &Call, name: &str, rank: usize, default: usize, least: usize) -> Result<Vec<usize>> {
    let Some(given) = call.list(name)? else {
        return Ok(vec![default; rank]);
    };
    // Kept small enough that the products of a few of them fit.
    let sizes = given.iter().map(|v| {
        usize::try_from(*v)
            .ok()
            .filter(|v| (least..1 << 24).contains(v))
    });
    match sizes.collect::<Option<Vec<_>>>() {
        Some(sizes) if sizes.len() == rank => Ok(sizes),
        _ => Err(call.invalid(format!("{name} {given:?} for {rank} dimensions"))),
    }
}

impl Window {
    /// The reach of the kernel along a dimension.
    fn reach(&self, axis: usize) -> usize {
        (self.kernel[axis] - 1) * self.dilations[axis] + 1
    }

    fn of(call: &Call, input: &[usize], kernel: Vec<usize>) -> Result<Window> {
        let rank = input.len();
        if kernel.len() != rank || kernel.iter().any(|k| *k == 0 || *k >= 1 << 24) {
            return Err(call.invalid(format!("a kernel of {kernel:?} over {input:?}")));
        }
        let pads = list(call, "pads", 2 * rank, 0, 0)?;
        let mut window = Window {
            kernel,
            strides: list(call, "strides", rank, 1, 1)?,
            dilations: list(call, "dilations", rank, 1, 1)?,
            pads: (0..rank).map(|a| [pads[a], pads[rank + a]]).collect(),
        };
        match call.text("auto_pad", "NOTSET")? {
            "NOTSET" => {}
            "VALID" => window.pads = vec![[0; 2]; rank],
            side @ ("SAME_UPPER" | "SAME_LOWER") => {
                for (axis, size) in input.iter().enumerate() {
                    let stride = window.strides[axis];
                    let steps = size.div_ceil(stride).max(1);
                    let needed = (steps - 1) * stride + window.reach(axis);
                    window.pads[axis] = halves(needed.saturating_sub(*size), side == "SAME_UPPER");
                }
            }
            other => return Err(call.invalid(format!("unknown auto_pad {other:?}"))),
        }
        Ok(window)
    }

    /// How many times the window fits; `ceil` lets the last one reach over the end.
    fn steps(&self, call: &Call, input: &[usize], ceil: bool) -> Result<Vec<usize>> {
        let mut steps = Vec::new();
        for (axis, size) in input.iter().enumerate() {
            let [before, after] = self.pads[axis];
            let room = (size + before + after).checked_sub(self.reach(axis));
            let room = room.ok_or_else(|| {
                call.invalid(format!(
                    "a kernel of {:?} does not fit into {input:?}",
                    self.kernel
                ))
            })?;
            let stride = self.strides[axis];
            let mut count = if ceil {
                room.div_ceil(stride)
            } else {
                room / stride
            } + 1;
            // The last one must start inside the input or the padding before it.
            if ceil && (count - 1) * stride >= size + before {
                count -= 1;
            }
            steps.push(count);
        }
        Ok(steps)
    }

    /// Calls `f` for each place of the window with the taps that are inside the input, as pairs of
    /// offsets into one channel and into the kernel.
    fn slide(&self, input: &[usize], steps: &[usize], mut f: impl FnMut(usize, &[(usize, usize)])) {
        let offsets = strides(input);
        let taps = count(&self.kernel).unwrap_or(0);
        let (mut place, mut tap) = (vec![0; steps.len()], vec![0; steps.len()]);
        let mut inside = Vec::new();
        for index in 0..count(steps).unwrap_or(0) {
            unravel(index, steps, &mut place);
            inside.clear();
            'taps: for t in 0..taps {
                unravel(t, &self.kernel, &mut tap);
                let mut offset = 0;
                for axis in 0..input.len() {
                    let at = place[axis] * self.strides[axis] + tap[axis] * self.dilations[axis];
                    match at.checked_sub(self.pads[axis][0]) {
                        Some(at) if at < input[axis] => offset += at * offsets[axis],
                        _ => continue 'taps,
                    }
                }
                inside.push((offset, t));
            }
            f(index, &inside);
        }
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

/// The kernel of the weights, which the attribute may repeat.
fn kernel_of(call: &Call, weights: &[usize]) -> Result<Vec<usize>> {
    let kernel = weights.get(2..).unwrap_or_default().to_vec();
    match call.list("kernel_shape")? {
        Some(given) if !given.iter().map(|k| *k as usize).eq(kernel.iter().copied()) => {
            Err(call.invalid(format!("kernel_shape {given:?} of weights {weights:?}")))
        }
        _ => Ok(kernel),
    }
}

fn bias(call: &Call, channels: usize) -> Result<Vec<f64>> {
    if call.optional(2)?.is_none() {
        return Ok(vec![0.0; channels]);
    }
    let bias = call.floats(2)?;
    if bias.len() != channels {
        return Err(call.invalid(format!("a bias of {} for {channels} channels", bias.len())));
    }
    Ok(bias)
}

pub(super) fn conv(call: &Call) -> Result<Vec<Value>> {
    let (array, weights) = (call.array(0)?, call.array(1)?);
    let (batch, channels, rest) = parts(call, array)?;
    let (made, per_group, _) = parts(call, weights)?;
    let group = groups(call, [channels, made])?;
    if per_group * group != channels {
        return Err(call.invalid(format!(
            "weights of {:?} for {:?}",
            weights.shape(),
            array.shape()
        )));
    }
    let window = Window::of(call, rest, kernel_of(call, weights.shape())?)?;
    let steps = window.steps(call, rest, false)?;
    let shape = [&[batch, made], steps.as_slice()].concat();
    let total = call.elements(&shape)?;
    let bias = bias(call, made)?;
    let (x, w) = (call.floats(0)?, call.floats(1)?);
    let (size, taps) = (count(rest).unwrap_or(0), count(&window.kernel).unwrap_or(0));
    let places = count(&steps).unwrap_or(0);
    let mut out = vec![0.0; total];
    window.slide(rest, &steps, |place, inside| {
        for (at, bias) in (0..batch * made).map(|at| (at, bias[at % made])) {
            let (n, m) = (at / made, at % made);
            let first = m / (made / group) * per_group;
            let mut sum = bias;
            for c in 0..per_group {
                let x = &x[(n * channels + first + c) * size..][..size];
                let w = &w[(m * per_group + c) * taps..][..taps];
                sum += inside.iter().map(|(i, t)| x[*i] * w[*t]).sum::<f64>();
            }
            out[at * places + place] = sum;
        }
    });
    call.result(array, shape, out)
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
    let rank = rest.len();
    let kernel = kernel_of(call, weights.shape())?;
    let extra = list(call, "output_padding", rank, 0, 0)?;
    // Checks the attributes; the padding it makes for auto_pad is that of a Conv.
    let mut window = Window::of(call, rest, kernel)?;
    let wanted = match call.list("output_shape")? {
        // Some files give the batch and the channels too.
        Some(given) => {
            let given = given
                .get(given.len().saturating_sub(rank)..)
                .unwrap_or_default();
            let sizes = given.iter().map(|v| usize::try_from(*v).ok());
            let sizes = sizes
                .collect::<Option<Vec<_>>>()
                .filter(|s| s.len() == rank);
            Some(sizes.ok_or_else(|| call.invalid("output_shape"))?)
        }
        None => None,
    };
    let auto = call.text("auto_pad", "NOTSET")?;
    let mut sizes = Vec::new();
    for axis in 0..rank {
        let steps = rest[axis]
            .checked_sub(1)
            .ok_or_else(|| call.invalid("no elements"))?;
        let whole = steps * window.strides[axis] + extra[axis] + window.reach(axis);
        let goal = match (&wanted, auto) {
            (Some(wanted), _) => Some(wanted[axis]),
            (None, "SAME_UPPER" | "SAME_LOWER") => Some(rest[axis] * window.strides[axis]),
            _ => None,
        };
        if let Some(goal) = goal {
            // A larger one than there is stays empty at the end.
            window.pads[axis] = halves(whole.saturating_sub(goal), auto == "SAME_UPPER");
            sizes.push(goal);
        } else {
            let [before, after] = window.pads[axis];
            let size = whole.checked_sub(before + after);
            sizes.push(size.ok_or_else(|| call.invalid(format!("pads {:?}", window.pads)))?);
        }
    }
    let shape = [&[batch, made], sizes.as_slice()].concat();
    let total = call.elements(&shape)?;
    let bias = bias(call, made)?;
    let (x, w) = (call.floats(0)?, call.floats(1)?);
    let (size, taps) = (count(rest).unwrap_or(0), count(&window.kernel).unwrap_or(0));
    let places = count(&sizes).unwrap_or(0);
    let mut out = vec![0.0; total];
    // The window over the output, turned around: what a Conv would read there it adds to.
    let within = |axis: usize| [window.pads[axis][0], usize::MAX / 4];
    let turned = Window {
        kernel: window.kernel.clone(),
        strides: window.strides.clone(),
        dilations: window.dilations.clone(),
        pads: (0..rank).map(within).collect(),
    };
    turned.slide(&sizes, rest, |place, inside| {
        for (n, c) in (0..batch * channels).map(|at| (at / channels, at % channels)) {
            let value = x[(n * channels + c) * size + place];
            let first = c / (channels / group) * per_group;
            for m in 0..per_group {
                let out = &mut out[(n * made + first + m) * places..][..places];
                let w = &w[(c * per_group + m) * taps..][..taps];
                inside.iter().for_each(|(o, t)| out[*o] += value * w[*t]);
            }
        }
    });
    if places > 0 {
        for (at, values) in out.chunks_mut(places).enumerate() {
            values.iter_mut().for_each(|v| *v += bias[at % made]);
        }
    }
    call.result(array, shape, out)
}

/// The window of a pool, its places and the shape of what it makes.
fn pool(call: &Call, array: &Array) -> Result<(Window, Vec<usize>, Vec<usize>)> {
    let (batch, channels, rest) = parts(call, array)?;
    let given = call
        .list("kernel_shape")?
        .ok_or_else(|| call.invalid("no kernel_shape"))?;
    let kernel = given
        .iter()
        .map(|k| usize::try_from(*k).unwrap_or(0))
        .collect();
    let window = Window::of(call, rest, kernel)?;
    let steps = window.steps(call, rest, call.int("ceil_mode", 0)? != 0)?;
    let shape = [&[batch, channels], steps.as_slice()].concat();
    call.elements(&shape)?;
    Ok((window, steps, shape))
}

pub(super) fn max_pool(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let (window, steps, shape) = pool(call, array)?;
    let rest = &array.shape()[2..];
    let (size, places) = (count(rest).unwrap_or(0), count(&steps).unwrap_or(0));
    let numbers = array.numbers()?;
    let larger = |a: usize, b: usize| match &numbers {
        Numbers::Floats(v) => v[a] > v[b],
        Numbers::Integers(v) => v[a] > v[b],
    };
    let mut picked = vec![0; count(&shape).unwrap_or(0)];
    let mut empty = false;
    window.slide(rest, &steps, |place, inside| {
        for lane in 0..shape[0] * shape[1] {
            let mut taps = inside.iter().map(|(i, _)| lane * size + i);
            let Some(first) = taps.next() else {
                empty = true;
                return;
            };
            picked[lane * places + place] =
                taps.fold(first, |best, at| if larger(at, best) { at } else { best });
        }
    });
    if empty {
        return Err(call.invalid("a window over padding alone"));
    }
    // The indices count the columns first when asked to.
    let order: Vec<usize> = match call.int("storage_order", 0)? {
        0 => (0..size).collect(),
        _ => {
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
        array.take(shape, &picked, None).into(),
        indices.into(),
    ])
}

pub(super) fn average_pool(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let (window, steps, shape) = pool(call, array)?;
    let rest = &array.shape()[2..];
    let (size, places) = (count(rest).unwrap_or(0), count(&steps).unwrap_or(0));
    // Then those that `ceil_mode` adds after the padding count too.
    let counts_pads = call.int("count_include_pad", 0)? != 0;
    let all = count(&window.kernel).unwrap_or(0);
    let x = call.floats(0)?;
    let mut out = vec![0.0; count(&shape).unwrap_or(0)];
    window.slide(rest, &steps, |place, inside| {
        let taps = if counts_pads { all } else { inside.len() };
        for lane in 0..shape[0] * shape[1] {
            let sum: f64 = inside.iter().map(|(i, _)| x[lane * size + i]).sum();
            out[lane * places + place] = sum / taps as f64;
        }
    });
    call.result(array, shape, out)
}

pub(super) fn global_average_pool(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let (batch, channels, rest) = parts(call, array)?;
    let size = count(rest).unwrap_or(0);
    if size == 0 {
        return Err(call.invalid("no elements"));
    }
    let means = call.floats(0)?;
    let means = means
        .chunks(size)
        .map(|v| v.iter().sum::<f64>() / size as f64)
        .collect();
    let shape = [&[batch, channels], vec![1; rest.len()].as_slice()].concat();
    call.result(array, shape, means)
}
