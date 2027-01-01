//! Fixes the input shapes, then walks the nodes in file order (ONNX files are sorted) giving
//! each output its shape. A node whose inputs are all constants is computed here and dropped.

use std::collections::{HashMap, HashSet};

use crate::onnx::Dim;
use crate::onnx::graph::{
    Activation, Arithmetic, Comparison, Coordinates, Data, Element, Fill, Graph, Interpolation,
    Kinds, Node, Op, Pool, Reduction, Taps, Unary, Value, ValueId, few_dimensions,
};
use crate::onnx::passes::einsum::{Terms, terms};
use crate::onnx::passes::{fold, resize};
use crate::onnx::view::View;
use crate::onnx::{ElementType, proto};
use crate::{Error, Result};

/// `pad` is the padding of both sides together. The kernel must fit in the padded input.
pub(crate) fn conv_output(
    input: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
) -> usize {
    (input + pad).saturating_sub(dilation * (kernel - 1) + 1) / stride + 1
}

/// The size of a ConvTranspose's output along an axis, `None` when there is none or it does
/// not fit. `pads` are taken off the beginning and the end.
fn transposed_output(
    input: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pads: [usize; 2],
    output_padding: usize,
) -> Option<usize> {
    stride
        .checked_mul(input.checked_sub(1)?)?
        .checked_add(dilation.checked_mul(kernel - 1)?)?
        .checked_add(output_padding)?
        .checked_add(1)?
        .checked_sub(pads[0])?
        .checked_sub(pads[1])
        .filter(|size| *size > 0)
}

/// `pads` are those of the beginning and of the end.
pub(crate) fn pool_output(
    input: usize,
    kernel: usize,
    stride: usize,
    pads: [usize; 2],
    ceil: bool,
) -> usize {
    let span = (input + pads[0] + pads[1]).saturating_sub(kernel);
    if !ceil {
        return span / stride + 1;
    }
    let out = span.div_ceil(stride) + 1;
    // As onnxruntime: a last window that would start in the end padding is dropped.
    if (out - 1).saturating_mul(stride) >= input + pads[0] {
        out - 1
    } else {
        out
    }
}

fn invalid(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Value(format!("ONNX node {:?}: {what}", node.name))
}

fn unsupported(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("ONNX node {:?}: {what}", node.name))
}

/// The number of elements, `None` when it does not fit (usize is 32 bits on wasm32).
fn count(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
}

fn product(node: &Node, shape: &[usize]) -> Result<usize> {
    count(shape).ok_or_else(|| invalid(node, format!("{shape:?} is too large")))
}

/// Checks that a window fits in the padded input, so the size formulas cannot wrap.
fn window(
    node: &Node,
    input: usize,
    kernel: usize,
    dilation: usize,
    pads: [usize; 2],
) -> Result<()> {
    let padded = input
        .checked_add(pads[0])
        .and_then(|n| n.checked_add(pads[1]));
    let effective = dilation
        .checked_mul(kernel - 1)
        .and_then(|n| n.checked_add(1));
    match (padded, effective) {
        (Some(padded), Some(effective)) if effective <= padded => Ok(()),
        _ => Err(invalid(
            node,
            format!(
                "a kernel of {kernel} with dilation {dilation} does not fit an input of {input} with pads {pads:?}"
            ),
        )),
    }
}

/// The input of a convolution, with an H of 1 for that of a `line`.
fn convolved(node: &Node, shape: &[usize], line: bool) -> Result<[usize; 4]> {
    if !line {
        return image(node, shape);
    }
    let [n, c, w] = shape[..] else {
        return Err(invalid(node, format!("needs a 3D input, got {shape:?}")));
    };
    image(node, &[n, c, 1, w])
}

fn image(node: &Node, shape: &[usize]) -> Result<[usize; 4]> {
    let [n, c, h, w] = shape[..] else {
        return Err(invalid(node, format!("needs a 4D input, got {shape:?}")));
    };
    Ok([n, c, h, w])
}

/// A negative file integer counts from the end; `None` when it is still outside `0..len`.
fn from_end(value: i64, len: usize) -> Option<usize> {
    let resolved = if value < 0 {
        value.checked_add(i64::try_from(len).ok()?)?
    } else {
        value
    };
    usize::try_from(resolved).ok().filter(|v| *v < len)
}

fn axis(node: &Node, axis: i64, rank: usize) -> Result<usize> {
    from_end(axis, rank)
        .ok_or_else(|| invalid(node, format!("axis {axis} of a rank {rank} tensor")))
}

fn pooled(node: &Node, pool: &Pool, shape: &[usize]) -> Result<Vec<usize>> {
    let [n, c, h, w] = image(node, shape)?;
    let [top, left, bottom, right] = pool.pads;
    let size = |input, dimension: usize, pads: [usize; 2]| -> Result<usize> {
        let (kernel, stride) = (pool.kernel[dimension], pool.strides[dimension]);
        // As onnxruntime: a window made only of padding would have no value to give.
        if pads.iter().any(|pad| *pad >= kernel) {
            return Err(invalid(
                node,
                format!("pads {pads:?} are not smaller than the kernel of {kernel}"),
            ));
        }
        window(node, input, kernel, 1, pads)?;
        Ok(pool_output(input, kernel, stride, pads, pool.ceil))
    };
    Ok(vec![
        n,
        c,
        size(h, 0, [top, bottom])?,
        size(w, 1, [left, right])?,
    ])
}

/// The shape two tensors broadcast to.
fn broadcast(node: &Node, a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let size = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |axis| shape[axis])
    };
    (0..rank)
        .map(|axis| match (size(a, axis), size(b, axis)) {
            (a, b) if a == b => Ok(a),
            (1, other) | (other, 1) => Ok(other),
            _ => Err(invalid(node, format!("{a:?} and {b:?} do not broadcast"))),
        })
        .collect()
}

/// The nodes of the branch an If takes, and the ones that give its outputs their values.
fn taken(graph: &Graph, node: Node) -> Result<Vec<Node>> {
    let condition = match &graph.values[node.inputs[0]].data {
        Some(Data::Bool(data)) if data.len() == 1 => data[0],
        Some(_) => return Err(invalid(&node, "a condition that is not one boolean")),
        None if graph.values[node.inputs[0]].shape.is_none() => {
            return Err(invalid(&node, "the condition has no shape"));
        }
        None => return Err(unsupported(&node, "If of a condition the model computes")),
    };
    let Op::If {
        then_branch,
        else_branch,
    } = node.op
    else {
        unreachable!("only an If has branches")
    };
    let branch = if condition { then_branch } else { else_branch };
    let mut nodes = branch.nodes;
    // An output may be left out, but for the first.
    let outputs = branch.outputs.into_iter().zip(node.outputs);
    nodes.extend(
        outputs
            .filter(|(_, output)| !graph.values[*output].name.is_empty())
            .map(|(value, output)| Node {
                name: node.name.clone(),
                op: Op::Identity,
                inputs: vec![value],
                outputs: vec![output],
                source: node.source,
                kinds: Kinds::Any,
            }),
    );
    Ok(nodes)
}

/// Input `index`, unless the node omits it.
fn given(graph: &Graph, node: &Node, index: usize) -> Option<ValueId> {
    node.inputs
        .get(index)
        .copied()
        .filter(|id| !graph.values[*id].name.is_empty())
}

/// The list of integers of an input that must be known now; `None` when the node omits it.
fn numbers<'g>(
    graph: &'g Graph,
    node: &Node,
    index: usize,
    what: &str,
) -> Result<Option<&'g [i64]>> {
    let Some(id) = given(graph, node, index) else {
        return Ok(None);
    };
    match &graph.values[id].data {
        Some(Data::I64(data)) if graph.shape(id).len() == 1 => Ok(Some(data)),
        Some(Data::I64(_)) => Err(invalid(
            node,
            format!("{what} of {:?}, not one dimension", graph.shape(id)),
        )),
        _ => Err(unsupported(
            node,
            format!("{what} that are not constant integers"),
        )),
    }
}

/// The view and shape of a Slice. The strides of a tensor with no elements can be saturated
/// ones, so the arithmetic on them saturates too.
fn sliced(
    node: &Node,
    input: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Result<(View, Vec<usize>)> {
    let count = starts.len();
    if ends.len() != count
        || axes.is_some_and(|a| a.len() != count)
        || steps.is_some_and(|s| s.len() != count)
    {
        return Err(invalid(
            node,
            "starts, ends, axes and steps of different lengths",
        ));
    }
    let (mut view, mut shape) = (View::of(input), input.to_vec());
    let mut seen = vec![false; input.len()];
    for index in 0..count {
        // Without axes they are the first ones; `axis` refuses those past the rank.
        let a = axis(node, axes.map_or(index as i64, |a| a[index]), input.len())?;
        if std::mem::replace(&mut seen[a], true) {
            return Err(invalid(node, format!("axis {a} twice")));
        }
        let step = steps.map_or(1, |s| s[index]);
        if step == 0 {
            return Err(invalid(node, "a step of 0"));
        }
        let size =
            i64::try_from(input[a]).map_err(|_| invalid(node, "a dimension is too large"))?;
        if size == 0 {
            continue;
        }
        let resolve = |value: i64| {
            if value < 0 {
                value.saturating_add(size)
            } else {
                value
            }
        };
        let (start, end) = (resolve(starts[index]), resolve(ends[index]));
        // Backwards, the end is one before the last one taken: -1 takes the first.
        let (start, span) = if step > 0 {
            let start = start.clamp(0, size);
            (start, end.clamp(0, size) - start)
        } else {
            let start = start.clamp(0, size - 1);
            (start, start - end.clamp(-1, size - 1))
        };
        let taken = span.max(0).unsigned_abs().div_ceil(step.unsigned_abs());
        shape[a] = usize::try_from(taken).map_err(|_| invalid(node, "too large"))?;
        if taken > 0 {
            view.offset = view
                .offset
                .saturating_add(start.saturating_mul(view.strides[a]));
            // With one element the step is not used, and could overflow.
            view.strides[a] = if taken > 1 {
                view.strides[a].saturating_mul(step)
            } else {
                0
            };
        }
    }
    Ok((view, shape))
}

fn permuted(node: &Node, input: &[usize], perm: Option<&[i64]>) -> Result<(View, Vec<usize>)> {
    let rank = input.len();
    let order: Vec<usize> = match perm {
        None => (0..rank).rev().collect(),
        Some(perm) => {
            let mut seen = vec![false; rank];
            let order = perm
                .iter()
                .map(|p| usize::try_from(*p).ok().filter(|p| *p < rank))
                .map(|p| p.filter(|p| !std::mem::replace(&mut seen[*p], true)))
                .collect::<Option<Vec<_>>>();
            order
                .filter(|order| order.len() == rank)
                .ok_or_else(|| invalid(node, format!("perm {perm:?} of {input:?}")))?
        }
    };
    let own = View::of(input);
    let view = View {
        offset: 0,
        strides: order.iter().map(|axis| own.strides[*axis]).collect(),
    };
    Ok((view, order.iter().map(|axis| input[*axis]).collect()))
}

/// Where each part of a Split of `size` begins, and the end of the last one.
fn part_offsets(
    node: &Node,
    size: usize,
    sizes: Option<&[i64]>,
    parts: usize,
    uneven: bool,
) -> Result<Vec<usize>> {
    let Some(sizes) = sizes else {
        if !uneven && !size.is_multiple_of(parts) {
            return Err(invalid(node, format!("{size} in {parts} equal parts")));
        }
        let each = size.div_ceil(parts);
        return Ok((0..=parts)
            .map(|part| part.saturating_mul(each).min(size))
            .collect());
    };
    if sizes.len() != parts {
        return Err(invalid(
            node,
            format!("{} sizes for {parts} outputs", sizes.len()),
        ));
    }
    let wrong = || {
        invalid(
            node,
            format!("parts for {parts} outputs do not add up to {size}"),
        )
    };
    let mut total = 0usize;
    let mut offsets = Vec::with_capacity(parts + 1);
    offsets.push(0);
    for given in sizes {
        let given =
            usize::try_from(*given).map_err(|_| invalid(node, format!("a part of {given}")))?;
        total = total.checked_add(given).ok_or_else(wrong)?;
        offsets.push(total);
    }
    if total != size {
        return Err(wrong());
    }
    Ok(offsets)
}

/// The shape without the dimensions of 1 that `axes` name, or without all of them.
fn squeezed(node: &Node, input: &[usize], axes: Option<&[i64]>) -> Result<Vec<usize>> {
    let mut dropped = vec![false; input.len()];
    match axes {
        None => dropped = input.iter().map(|size| *size == 1).collect(),
        Some(axes) => {
            for given in axes {
                let a = axis(node, *given, input.len())?;
                if std::mem::replace(&mut dropped[a], true) {
                    return Err(invalid(node, format!("axis {a} twice")));
                }
                if input[a] != 1 {
                    return Err(invalid(node, format!("axis {a} of {input:?} is not 1")));
                }
            }
        }
    }
    Ok(input
        .iter()
        .zip(dropped)
        .filter(|(_, dropped)| !dropped)
        .map(|(size, _)| *size)
        .collect())
}

/// The shape with a dimension of 1 at each of `axes`, which count in the output.
fn unsqueezed(node: &Node, input: &[usize], axes: &[i64]) -> Result<Vec<usize>> {
    let rank = input.len() + axes.len();
    let mut added = vec![false; rank];
    for given in axes {
        let a = axis(node, *given, rank)?;
        if std::mem::replace(&mut added[a], true) {
            return Err(invalid(node, format!("axis {a} twice")));
        }
    }
    let mut own = input.iter();
    Ok(added
        .into_iter()
        .map(|added| match added {
            true => 1,
            false => *own.next().expect("as many left as the input has"),
        })
        .collect())
}

/// The shape of a MatMul of `a` by `b`: the batches broadcast, and a vector is a row on the
/// left and a column on the right, with no dimension in the output.
fn matrix_product(node: &Node, a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let bad = || invalid(node, format!("cannot multiply {a:?} by {b:?}"));
    let (batch_a, rows, inner) = match *a {
        [] => return Err(bad()),
        [k] => (&a[..0], None, k),
        [.., m, k] => (&a[..a.len() - 2], Some(m), k),
    };
    let (batch_b, other, columns) = match *b {
        [] => return Err(bad()),
        [k] => (&b[..0], k, None),
        [.., k, n] => (&b[..b.len() - 2], k, Some(n)),
    };
    if inner != other {
        return Err(bad());
    }
    let mut shape = broadcast(node, batch_a, batch_b)?;
    shape.extend(rows);
    shape.extend(columns);
    Ok(shape)
}

/// A reduction as a `Block` over the axes it reduces, or an `Identity` when there are none.
fn reduced(
    node: &Node,
    input: &[usize],
    reduction: Reduction,
    axes: &[i64],
    keep: bool,
    noop: bool,
) -> Result<Outcome> {
    let mut reduced = vec![axes.is_empty() && !noop; input.len()];
    for given in axes {
        let a = axis(node, *given, input.len())?;
        if std::mem::replace(&mut reduced[a], true) {
            return Err(invalid(node, format!("axis {a} twice")));
        }
    }
    let chosen: Vec<usize> = (0..input.len()).filter(|a| reduced[*a]).collect();
    if chosen.is_empty() {
        // Of one value alone some are another function of it, which nobody asks for this way.
        if matches!(
            reduction,
            Reduction::L1 | Reduction::L2 | Reduction::SumOfSquares | Reduction::LogSum
        ) {
            let name = reduction.name();
            return Err(unsupported(node, format!("{name} over no axes")));
        }
        return Ok(reshaped(node, input.to_vec()));
    }
    let shape = input
        .iter()
        .zip(&reduced)
        .filter_map(|(size, reduced)| match (reduced, keep) {
            (false, _) => Some(*size),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect();
    let op = Op::Block {
        reduction,
        axes: chosen,
    };
    Ok(Outcome::Becomes(op, vec![node.inputs[0]], shape))
}

/// Sizes are below this, so that an f32 holds every position of a table.
const MOST_RESIZED: usize = 1 << 24;

/// The scales or sizes of a Resize: input `index`, unless it is omitted or an empty tensor,
/// which is how operator sets 11 and 12 leave one out.
fn resize_input(graph: &Graph, node: &Node, index: usize) -> Option<ValueId> {
    given(graph, node, index).filter(|id| {
        let value = &graph.values[*id];
        !(value.data.is_some() && value.shape.as_deref().is_some_and(|s| s.contains(&0)))
    })
}

/// A Resize as a `Sample` of H and W, or an `Identity` when it reads every position where it is.
fn resized(
    graph: &Graph,
    node: &Node,
    input: &[usize],
    (interpolation, coordinates): (Interpolation, Coordinates),
    axes: Option<&[i64]>,
    left: usize,
) -> Result<Outcome> {
    let data = &graph.values[node.inputs[0]];
    if data.data.is_some() {
        return Err(unsupported(
            node,
            format!("Resize of the constant {:?}", data.name),
        ));
    }
    let [_, _, height, width] = input[..] else {
        return Err(unsupported(
            node,
            format!("Resize of {input:?} (only 4D, N C H W)"),
        ));
    };
    let axes: Vec<usize> = match axes {
        None => (0..input.len()).collect(),
        Some(axes) => axes
            .iter()
            .map(|a| axis(node, *a, input.len()))
            .collect::<Result<_>>()?,
    };
    if let Some(twice) = (1..axes.len()).find(|i| axes[..*i].contains(&axes[*i])) {
        return Err(invalid(node, format!("axis {} twice", axes[twice])));
    }
    let count = |given: usize, what: &str| match given == axes.len() {
        true => Ok(()),
        false => Err(invalid(
            node,
            format!("{given} {what} for {} axes", axes.len()),
        )),
    };
    // The size and the scale of each axis; those not listed keep theirs.
    let mut sizes = input.to_vec();
    let mut scales = [1.0f32; 4];
    match (resize_input(graph, node, 2), resize_input(graph, node, 3)) {
        (Some(_), Some(_)) => return Err(invalid(node, "both scales and sizes")),
        (None, None) => return Err(invalid(node, "neither scales nor sizes")),
        (Some(id), None) => {
            let given = match &graph.values[id].data {
                Some(Data::F32(data)) if graph.shape(id).len() == 1 => data,
                Some(Data::F32(_)) => {
                    return Err(invalid(
                        node,
                        format!("scales of {:?}, not one dimension", graph.shape(id)),
                    ));
                }
                Some(_) => return Err(invalid(node, "scales that are not floats")),
                None => return Err(unsupported(node, "scales that are not constant")),
            };
            count(given.len(), "scales")?;
            for (a, scale) in axes.iter().zip(given) {
                if !(scale.is_finite() && *scale > 0.0) {
                    return Err(invalid(node, format!("a scale of {scale}")));
                }
                // Cut as onnxruntime does, in f32.
                let size = (input[*a] as f32 * scale).floor();
                if !(1.0..MOST_RESIZED as f32).contains(&size) {
                    return Err(invalid(
                        node,
                        format!(
                            "a scale of {scale} gives a size of {size} from {}",
                            input[*a]
                        ),
                    ));
                }
                (sizes[*a], scales[*a]) = (size as usize, *scale);
            }
        }
        (None, Some(_)) => {
            // `numbers` refuses what is not a list of constant integers.
            let given = numbers(graph, node, 3, "sizes")?.unwrap_or_default();
            count(given.len(), "sizes")?;
            for (a, size) in axes.iter().zip(given) {
                sizes[*a] = usize::try_from(*size)
                    .ok()
                    .filter(|size| (1..MOST_RESIZED).contains(size))
                    .ok_or_else(|| invalid(node, format!("a size of {size}")))?;
                scales[*a] = sizes[*a] as f32 / input[*a] as f32;
            }
        }
    }
    for a in 0..2 {
        // By the scale too: one of 1.4 leaves 2 channels 2, and is still not 1.
        if scales[a] != 1.0 || sizes[a] != input[a] {
            return Err(unsupported(
                node,
                format!("Resize of axis {a} (only H and W)"),
            ));
        }
    }
    if height >= MOST_RESIZED || width >= MOST_RESIZED {
        return Err(unsupported(
            node,
            format!("Resize of {input:?}: a side of {MOST_RESIZED} or more"),
        ));
    }
    // The tables are made here, on the CPU.
    bounded(node, sizes[2] + sizes[3], left)?;
    let taps = |a: usize| resize::taps(input[a], sizes[a], scales[a], interpolation, coordinates);
    let (rows, columns) = (taps(2), taps(3));
    let stays = |taps: &Taps| {
        taps.low.iter().enumerate().all(|(i, low)| *low == i)
            && taps.weight.iter().all(|w| *w == 0.0)
    };
    // Equal sizes with a scale other than 1 are resampled: onnxruntime returns the input
    // unchanged there, the ONNX definition reads by the scale, and we follow the definition.
    if sizes == input && stays(&rows) && stays(&columns) {
        return Ok(reshaped(node, sizes));
    }
    let op = Op::Sample {
        rows,
        columns,
        linear: interpolation == Interpolation::Linear,
    };
    Ok(Outcome::Becomes(op, vec![node.inputs[0]], sizes))
}

/// A Pad as a `Padded`, or an `Identity` when it adds nothing.
fn padded(
    graph: &Graph,
    node: &Node,
    input: &[usize],
    mut fill: Fill,
    pads: Option<&[i64]>,
) -> Result<Outcome> {
    let pads = match pads {
        Some(pads) => pads,
        None => numbers(graph, node, 1, "pads")?.ok_or_else(|| invalid(node, "no pads"))?,
    };
    let axes: Vec<usize> = match numbers(graph, node, 3, "axes")? {
        None => (0..input.len()).collect(),
        Some(axes) => axes
            .iter()
            .map(|a| axis(node, *a, input.len()))
            .collect::<Result<_>>()?,
    };
    if axes.len().checked_mul(2) != Some(pads.len()) {
        return Err(invalid(
            node,
            format!("{} pads for {} axes", pads.len(), axes.len()),
        ));
    }
    let (mut begins, mut shape) = (vec![0; input.len()], input.to_vec());
    let mut seen = vec![false; input.len()];
    for (index, a) in axes.iter().enumerate() {
        if std::mem::replace(&mut seen[*a], true) {
            return Err(invalid(node, format!("axis {a} twice")));
        }
        let pad = |value: i64| {
            usize::try_from(value).map_err(|_| unsupported(node, format!("Pad by {value}")))
        };
        let (begin, end) = (pad(pads[index])?, pad(pads[axes.len() + index])?);
        // Further than that it would have to turn round again.
        if fill == Fill::Reflect && begin.max(end) >= input[*a].max(1) {
            return Err(unsupported(
                node,
                format!(
                    "Pad reflecting {} positions of a dimension of {}",
                    begin.max(end),
                    input[*a]
                ),
            ));
        }
        begins[*a] = begin;
        shape[*a] = begin
            .checked_add(end)
            .and_then(|added| added.checked_add(input[*a]))
            .ok_or_else(|| invalid(node, "the output is too large"))?;
    }
    if shape == input {
        return Ok(reshaped(node, shape));
    }
    // Only now: a fill that fills nothing can be anything.
    if let (Fill::Value(value), Some(id)) = (&mut fill, given(graph, node, 2)) {
        *value = match &graph.values[id].data {
            Some(Data::F32(data)) if data.len() == 1 => data[0],
            Some(_) => return Err(invalid(node, "a value to pad with that is not one float")),
            None => {
                return Err(unsupported(node, "Pad with a value the model computes"));
            }
        };
    }
    if let Fill::Value(value) = fill
        && !value.is_finite()
    {
        // WGSL has no literal for it.
        return Err(unsupported(node, format!("Pad with {value}")));
    }
    let op = Op::Padded { fill, begins };
    Ok(Outcome::Becomes(op, vec![node.inputs[0]], shape))
}

/// The positions of `at` as the first of them and the distance between neighbours, when that is
/// the same for all.
fn evenly(at: &[usize]) -> Option<(i64, i64)> {
    let place = |index: usize| at.get(index).map_or(0, |p| *p as i64);
    let (first, step) = (place(0), if at.len() > 1 { place(1) - place(0) } else { 0 });
    let even = at
        .windows(2)
        .all(|pair| pair[1] as i64 - pair[0] as i64 == step);
    even.then_some((first, step))
}

/// The node reads its first input through `view`, or is that input when this changes nothing.
fn viewing(node: &Node, input: &[usize], (view, shape): (View, Vec<usize>)) -> Outcome {
    let op = if view.is_whole(&shape, input) {
        Op::Identity
    } else {
        Op::View(view)
    };
    Outcome::Becomes(op, vec![node.inputs[0]], shape)
}

/// A node that only gives its input another shape.
fn reshaped(node: &Node, shape: Vec<usize>) -> Outcome {
    Outcome::Becomes(Op::Identity, vec![node.inputs[0]], shape)
}

/// A Binary with a constant of one element, as a step on the other operand.
fn with_scalar(graph: &Graph, node: &Node, op: Arithmetic, shape: &[usize]) -> Option<Outcome> {
    let single = |id: ValueId| match &graph.values[id].data {
        Some(Data::F32(data)) if data.len() == 1 && data[0].is_finite() => Some(data[0]),
        _ => None,
    };
    let (value, other, reversed) = match (single(node.inputs[0]), single(node.inputs[1])) {
        (None, Some(value)) => (value, node.inputs[0], false),
        (Some(value), None) => (value, node.inputs[1], true),
        _ => return None,
    };
    // Both constant leaves nothing to step on; a constant of shape [1, 1, 1] can add
    // dimensions.
    if graph.values[other].data.is_some() || graph.shape(other) != shape {
        return None;
    }
    let steps = match op {
        Arithmetic::Pow if reversed => return None,
        Arithmetic::Pow if value == 1.0 => vec![],
        Arithmetic::Pow if value == 2.0 => vec![Unary::Square],
        Arithmetic::Pow if value == 0.5 => vec![Unary::Sqrt],
        Arithmetic::Slope if reversed => return None,
        Arithmetic::Slope => vec![Unary::LeakyRelu { alpha: value }],
        Arithmetic::Pow | Arithmetic::Mod | Arithmetic::Fmod => return None,
        Arithmetic::Max => vec![Unary::Clamp(Activation {
            min: Some(value),
            max: None,
        })],
        Arithmetic::Min => vec![Unary::Clamp(Activation {
            min: None,
            max: Some(value),
        })],
        _ => vec![Unary::Scalar {
            op,
            value,
            reversed,
        }],
    };
    Some(Outcome::Becomes(
        Op::Unary(steps),
        vec![other],
        shape.to_vec(),
    ))
}

/// The constants that the kernels of a node read as floats and that are not: since opset 12 the
/// exponent of a Pow may be an integer, and booleans are the floats 1 and 0 on the GPU. Fails for
/// a condition of a Where, or an input of And, Or or Xor, that is not boolean.
fn read_as_floats(graph: &Graph, node: &Node) -> Result<std::ops::Range<usize>> {
    let data = |id: ValueId| graph.values[id].data.as_ref();
    let is_boolean = |id: ValueId| match data(id) {
        Some(data) => matches!(data, Data::Bool(_)),
        None => graph.values[id].element == Element::Mask,
    };
    let pow = matches!(
        node.op,
        Op::Binary {
            op: Arithmetic::Pow,
            ..
        }
    );
    Ok(match (&node.op, &node.inputs[..]) {
        // Integers to integer powers are computed as integers.
        (_, &[base, _]) if pow && matches!(data(base), None | Some(Data::F32(_))) => 1..2,
        (Op::Where, &[condition, _, _]) if data(condition).is_some() && !is_boolean(condition) => {
            return Err(invalid(node, "a condition that is not boolean"));
        }
        (Op::Compare(comparison), all)
            if comparison.of_booleans() && !all.iter().all(|id| is_boolean(*id)) =>
        {
            return Err(invalid(node, "an input that is not boolean"));
        }
        // Of constants alone, a node is computed on the CPU.
        (_, all) if all.iter().all(|id| data(*id).is_some()) => 0..0,
        (Op::Where | Op::Compare(_) | Op::Concat { .. } | Op::Gather { .. }, all) => 0..all.len(),
        _ => 0..0,
    })
}

/// A constant of `read_as_floats` is given to the node again as floats; the old value is left for
/// its other readers. `converted` has the new value of each old one, so that it is uploaded once.
/// Returns the number of values it made, at most `left`.
fn float_operands(
    graph: &mut Graph,
    node: &mut Node,
    converted: &mut HashMap<ValueId, ValueId>,
    left: usize,
) -> Result<usize> {
    let mut made = 0;
    for index in read_as_floats(graph, node)? {
        let operand = node.inputs[index];
        let old = &graph.values[operand];
        let binary = matches!(node.op, Op::Binary { .. });
        let (count, element) = match &old.data {
            Some(Data::I64(data)) if binary => (data.len(), Element::F32),
            Some(Data::U64(data)) if binary => (data.len(), Element::F32),
            Some(Data::Bool(data)) if !binary => (data.len(), Element::Mask),
            _ => continue,
        };
        // Looked up after the type: another node may have converted it for another use.
        if let Some(&value) = converted.get(&operand) {
            node.inputs[index] = value;
            continue;
        }
        made += bounded(node, count, left - made)?;
        let data = old.data.as_ref();
        let value = Value {
            name: old.name.clone(),
            declared: None,
            shape: old.shape.clone(),
            element,
            data: data.and_then(|data| fold::cast(data, proto::FLOAT)),
            part: old.part,
        };
        converted.insert(operand, graph.values.len());
        node.inputs[index] = graph.values.len();
        graph.values.push(value);
    }
    Ok(made)
}

fn set_inputs(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<()> {
    for (name, _) in given {
        if !graph
            .inputs
            .iter()
            .any(|id| graph.values[*id].name == *name)
        {
            return Err(Error::Value(format!("ONNX model has no input {name:?}")));
        }
    }
    for id in graph.inputs.clone() {
        let value = &mut graph.values[id];
        let shape = match given.iter().find(|(name, _)| *name == value.name) {
            Some((_, shape)) => {
                if shape.contains(&0) {
                    return Err(Error::Value(format!(
                        "ONNX input {:?}: a dimension of zero in {shape:?}",
                        value.name
                    )));
                }
                if let Some(declared) = &value.declared
                    && (shape.len() != declared.len()
                        || shape
                            .iter()
                            .zip(declared)
                            .any(|(s, d)| matches!(d, Dim::Fixed(size) if size != s)))
                {
                    return Err(Error::Value(format!(
                        "ONNX input {:?} is {declared:?}, not {shape:?}",
                        value.name
                    )));
                }
                shape.clone()
            }
            None => {
                let declared = value.declared.as_ref().ok_or_else(|| {
                    Error::Value(format!(
                        "ONNX input {:?}: the file has no shape for it, give its shape (`Options::shape`, `shapes=` in Python, `{{ shapes }}` in JavaScript)",
                        value.name
                    ))
                })?;
                let mut shape = Vec::new();
                for (index, dim) in declared.iter().enumerate() {
                    match dim {
                        Dim::Fixed(size) => shape.push(*size),
                        Dim::Free(free) => {
                            return Err(Error::Value(format!(
                                "ONNX input {:?}: dimension {index} ({free}) is free, give its shape (`Options::shape`, `shapes=` in Python, `{{ shapes }}` in JavaScript)",
                                value.name
                            )));
                        }
                    }
                }
                shape
            }
        };
        few_dimensions(shape.len(), || format!("ONNX input {:?}", value.name))?;
        if count(&shape).is_none() {
            return Err(Error::Value(format!(
                "ONNX input {:?}: {shape:?} is too large",
                value.name
            )));
        }
        value.shape = Some(shape);
    }
    Ok(())
}

/// The shape of the node's output, or the constant it folds to (then with its shape).
enum Outcome {
    Shape(Vec<usize>),
    Constant(Vec<usize>, Data),
    /// The node is this operator on these inputs instead.
    Becomes(Op, Vec<ValueId>, Vec<usize>),
}

/// The most values folding may produce for one model. Detectors need some hundred thousand;
/// without a limit, a node that joins a list to itself doubles it, and a small file fills the
/// memory.
const MOST_FOLDED: usize = 1 << 22;

/// `count` values may still be made on the CPU when `left` of the model's are. Asked before
/// anything of that size is allocated.
fn bounded(node: &Node, count: usize, left: usize) -> Result<usize> {
    if count <= left {
        return Ok(count);
    }
    Err(unsupported(
        node,
        format!("more than {MOST_FOLDED} values computed on the CPU"),
    ))
}

/// `left` is how many values may still be made on the CPU.
fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
    let needed = match node.op {
        Op::Binary { .. }
        | Op::Compare(_)
        | Op::MatMul
        | Op::Gather { .. }
        | Op::Reshape { .. }
        | Op::Expand => 2,
        Op::Slice { given: None } | Op::Range | Op::Where => 3,
        _ => 1,
    };
    // The kernel reads every input of a Binary, broadcast to the output: a third one would have
    // no shape, or one that does not broadcast.
    if matches!(node.op, Op::Binary { .. } | Op::Compare(_)) && node.inputs.len() != 2 {
        return Err(invalid(
            node,
            format!("{} inputs, takes 2", node.inputs.len()),
        ));
    }
    if node.inputs.len() < needed {
        return Err(invalid(
            node,
            format!("{} inputs, needs {needed}", node.inputs.len()),
        ));
    }
    let shape_of = |id: ValueId| -> Result<&[usize]> {
        graph.values[id].shape.as_deref().ok_or_else(|| {
            invalid(
                node,
                format!("input {:?} has no shape", graph.values[id].name),
            )
        })
    };
    let integers = |id: ValueId| match &graph.values[id].data {
        Some(Data::I64(data)) => Some(data),
        _ => None,
    };
    if matches!(node.op, Op::Range) && (0..3).any(|index| given(graph, node, index).is_none()) {
        return Err(invalid(node, "an input of Range is missing"));
    }
    let input = shape_of(node.inputs[0])?;
    if let Op::Binary { op, .. } = node.op {
        check_operands(graph, node, op)?;
    }
    let shape = match &node.op {
        Op::Conv {
            transposed,
            line,
            output_padding,
            kernel,
            strides,
            dilations,
            pads,
            group,
            out_channels,
            weights,
            ..
        } => {
            let [n, c, h, w] = convolved(node, input, *line)?;
            if *group == 0
                || c % group != 0
                || out_channels % group != 0
                || count(&[*out_channels, c / group, kernel[0], kernel[1]]) != Some(weights.len())
            {
                return Err(invalid(
                    node,
                    format!(
                        "weights for {out_channels} outputs and group {group} do not fit {c} input channels"
                    ),
                ));
            }
            let [top, left, bottom, right] = *pads;
            let size = |input, axis: usize, pads: [usize; 2]| -> Result<usize> {
                let (kernel, stride, dilation) = (kernel[axis], strides[axis], dilations[axis]);
                if *transposed {
                    let more = output_padding[axis];
                    return transposed_output(input, kernel, stride, dilation, pads, more)
                        .ok_or_else(|| {
                            invalid(
                                node,
                                format!(
                                    "no output size for an input of {input} with a kernel of {kernel}, stride {stride}, dilation {dilation} and pads {pads:?}"
                                ),
                            )
                        });
                }
                window(node, input, kernel, dilation, pads)?;
                Ok(conv_output(
                    input,
                    kernel,
                    stride,
                    dilation,
                    pads[0] + pads[1],
                ))
            };
            let (h, w) = (size(h, 0, [top, bottom])?, size(w, 1, [left, right])?);
            match line {
                true => vec![n, *out_channels, w],
                false => vec![n, *out_channels, h, w],
            }
        }
        Op::MaxPool(pool) | Op::AveragePool { pool, .. } => pooled(node, pool, input)?,
        Op::GlobalAveragePool => {
            if input.len() == 3 || input.len() > 4 {
                return Err(unsupported(
                    node,
                    format!("only 2D pools, the input is {input:?}"),
                ));
            }
            let [n, c, _, _] = image(node, input)?;
            vec![n, c, 1, 1]
        }
        Op::Gemm { rows, columns, .. } => {
            // Opset 29 gives the other ranks a meaning (the output keeps the leading
            // dimensions); before it they were not valid.
            let [batch, width] = input[..] else {
                return Err(unsupported(
                    node,
                    format!("Gemm of {input:?} (only [N, K])"),
                ));
            };
            if width != *columns {
                return Err(invalid(
                    node,
                    format!("input {input:?} for {columns} columns"),
                ));
            }
            vec![batch, *rows]
        }
        Op::Binary { op, .. } => {
            let other = shape_of(node.inputs[1])?;
            let shape = broadcast(node, input, other)?;
            product(node, &shape)?;
            if *op == Arithmetic::Slope && shape != input {
                return Err(invalid(node, format!("a slope of {other:?} for {input:?}")));
            }
            return Ok(with_scalar(graph, node, *op, &shape).unwrap_or(Outcome::Shape(shape)));
        }
        Op::Compare(_) => broadcast(node, input, shape_of(node.inputs[1])?)?,
        Op::Where => {
            let condition = &graph.values[node.inputs[0]];
            if condition.data.is_none() && condition.element != Element::Mask {
                return Err(invalid(node, "a condition that is not boolean"));
            }
            let either = broadcast(node, shape_of(node.inputs[1])?, shape_of(node.inputs[2])?)?;
            broadcast(node, input, &either)?
        }
        Op::EyeLike { offset, to } => {
            let [rows, columns] = input[..] else {
                return Err(invalid(node, format!("EyeLike of {input:?}, not a matrix")));
            };
            let length = bounded(node, product(node, input)?, left)?;
            let own = match &graph.values[node.inputs[0]].data {
                Some(Data::I64(_)) => proto::INT64,
                Some(Data::U64(_)) => proto::UINT64,
                Some(Data::Bool(_)) => proto::BOOL,
                None => match graph.element(node.inputs[0]) {
                    Some(Element::I32) => proto::INT64,
                    Some(Element::Mask) => proto::BOOL,
                    _ => proto::FLOAT,
                },
                _ => proto::FLOAT,
            };
            let to = to.unwrap_or(own);
            let ones = fold::cast(&fold::eye([rows, columns], length, *offset), to);
            let ones = ones.ok_or_else(|| {
                let kind = ElementType::from_onnx(to);
                unsupported(node, format!("EyeLike of element type {kind}"))
            })?;
            return Ok(Outcome::Constant(input.to_vec(), ones));
        }
        Op::Unary(_) | Op::Not | Op::Identity | Op::BatchNormalization { .. } => input.to_vec(),
        Op::Arg { axis: a, keep, .. } => {
            let a = axis(node, *a, input.len())?;
            let mut shape = input.to_vec();
            match keep {
                true => shape[a] = 1,
                false => drop(shape.remove(a)),
            }
            shape
        }
        Op::Softmax { axis: a, .. } => {
            axis(node, *a, input.len())?;
            input.to_vec()
        }
        Op::Einsum { equation } => {
            let shapes = node
                .inputs
                .iter()
                .map(|id| shape_of(*id))
                .collect::<Result<Vec<_>>>()?;
            let Terms { views, shape, sums } = terms(node, equation, &shapes)?;
            if views.len() == 1 && sums.is_empty() {
                let view = views.into_iter().next().unwrap();
                return Ok(viewing(node, input, (view, shape)));
            }
            if shapes.iter().any(|shape| shape.contains(&0)) {
                return Err(unsupported(node, "Einsum of a tensor with no elements"));
            }
            let op = Op::Product { views, sums };
            return Ok(Outcome::Becomes(op, node.inputs.clone(), shape));
        }
        Op::MatMul => matrix_product(node, input, shape_of(node.inputs[1])?)?,
        Op::Reduce {
            reduction,
            axes,
            keep,
            noop,
        } => {
            let axes = match axes {
                Some(axes) => Some(&axes[..]),
                None => numbers(graph, node, 1, "axes")?,
            };
            let axes = axes.unwrap_or_default();
            return reduced(node, input, *reduction, axes, *keep, *noop);
        }
        Op::Concat { axis: a } => {
            let a = axis(node, *a, input.len())?;
            let mut shape = input.to_vec();
            for id in &node.inputs[1..] {
                let other = shape_of(*id)?;
                if other.len() != shape.len()
                    || (0..shape.len()).any(|i| i != a && other[i] != shape[i])
                {
                    return Err(invalid(
                        node,
                        format!("cannot join {other:?} to {shape:?} on axis {a}"),
                    ));
                }
                shape[a] = shape[a]
                    .checked_add(other[a])
                    .ok_or_else(|| invalid(node, "the output is too large"))?;
            }
            shape
        }
        Op::Flatten { axis: a } => {
            // The rank itself is a valid axis here.
            let split = from_end(*a, input.len())
                .or_else(|| (usize::try_from(*a).ok() == Some(input.len())).then_some(input.len()))
                .ok_or_else(|| invalid(node, format!("axis {a} of {input:?}")))?;
            let shape = vec![
                product(node, &input[..split])?,
                product(node, &input[split..])?,
            ];
            return Ok(Outcome::Becomes(Op::Identity, vec![node.inputs[0]], shape));
        }
        Op::Reshape { allowzero } => {
            let target = numbers(graph, node, 1, "target shapes")?
                .ok_or_else(|| invalid(node, "no target shape"))?;
            if *allowzero && target.contains(&0) {
                return Err(unsupported(node, "allowzero with a 0 in the target shape"));
            }
            let bad = || invalid(node, format!("cannot reshape {input:?} to {target:?}"));
            let total = product(node, input)?;
            let mut shape = Vec::new();
            let mut open = None;
            for (index, dim) in target.iter().enumerate() {
                shape.push(match *dim {
                    0 => *input.get(index).ok_or_else(bad)?,
                    -1 if open.is_none() => {
                        open = Some(index);
                        1
                    }
                    d => usize::try_from(d).ok().filter(|d| *d > 0).ok_or_else(bad)?,
                });
            }
            if let Some(open) = open {
                let known = product(node, &shape)?;
                shape[open] = total.checked_div(known).ok_or_else(bad)?;
            }
            if count(&shape) != Some(total) {
                return Err(bad());
            }
            // The target shape was read; the node only depends on its data input from here on.
            return Ok(Outcome::Becomes(Op::Identity, vec![node.inputs[0]], shape));
        }
        Op::Shape { start, end } => {
            let rank = input.len();
            let clamp =
                |value: i64| from_end(value, rank).unwrap_or(if value < 0 { 0 } else { rank });
            let start = clamp(*start);
            let end = end.map_or(rank, clamp).max(start);
            bounded(node, end - start, left)?;
            let data = input[start..end]
                .iter()
                .map(|d| i64::try_from(*d).map_err(|_| invalid(node, "a dimension is too large")))
                .collect::<Result<_>>()?;
            return Ok(Outcome::Constant(vec![end - start], Data::I64(data)));
        }
        Op::Gather { axis: a } => {
            let a = axis(node, *a, input.len())?;
            let mut shape = input[..a].to_vec();
            shape.extend_from_slice(shape_of(node.inputs[1])?);
            shape.extend_from_slice(&input[a + 1..]);
            let pick = |shape| Outcome::Becomes(Op::Pick { axis: a }, node.inputs.clone(), shape);
            if graph.element(node.inputs[1]) != Some(Element::I32) {
                return Err(invalid(node, "indices that are not int32 or int64"));
            }
            let Some(indices) = integers(node.inputs[1]) else {
                if input[a] == 0 {
                    return Err(invalid(node, "Gather along an axis of size 0"));
                }
                return Ok(pick(shape));
            };
            // The indices are all resolved, also when they pick nothing.
            let data = graph.values[node.inputs[0]].data.as_ref();
            let resolved = product(node, shape_of(node.inputs[1])?)?;
            let picked = product(node, &shape)?;
            bounded(node, data.map_or(resolved, |_| picked.max(resolved)), left)?;
            let at = indices
                .iter()
                .map(|index| {
                    from_end(*index, input[a]).ok_or_else(|| {
                        invalid(node, format!("index {index} of {} values", input[a]))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let Some(data) = data else {
                let Some((first, step)) = evenly(&at) else {
                    return Ok(pick(shape));
                };
                let own = View::of(input);
                let mut strides = own.strides[..a].to_vec();
                let picks = View::of(shape_of(node.inputs[1])?);
                // No product of these passes the size of the input, but for dimensions of 1, whose
                // stride is not used, or when there is no element.
                let stride = own.strides[a].saturating_mul(step);
                strides.extend(picks.strides.iter().map(|s| s.saturating_mul(stride)));
                strides.extend_from_slice(&own.strides[a + 1..]);
                let offset = own.strides[a].saturating_mul(first);
                return Ok(viewing(node, input, (View { offset, strides }, shape)));
            };
            let picked = fold::gather(input, data, a, &at)
                .ok_or_else(|| invalid(node, "constants that do not fit their shapes"))?;
            return Ok(Outcome::Constant(shape, picked));
        }
        Op::Cast { to } => {
            // A constant is converted with the others.
            if graph.values[node.inputs[0]].data.is_none() {
                let element = match *to {
                    proto::BOOL => Some(Element::Mask),
                    to => Element::from_onnx(to),
                };
                let element = element.ok_or_else(|| {
                    let kind = ElementType::from_onnx(*to);
                    unsupported(
                        node,
                        format!("Cast to {kind} of a tensor the model computes"),
                    )
                })?;
                if graph.element(node.inputs[0]) == Some(element) {
                    return Ok(reshaped(node, input.to_vec()));
                }
                let op = Op::Convert { to: element };
                return Ok(Outcome::Becomes(op, vec![node.inputs[0]], input.to_vec()));
            }
            input.to_vec()
        }
        Op::Range => {
            let number = |index: usize| {
                let id = node.inputs[index];
                let Some(data) = &graph.values[id].data else {
                    return Err(unsupported(node, "Range of values the model computes"));
                };
                match shape_of(id)? {
                    [] | [1] => Ok(data),
                    other => Err(invalid(node, format!("a Range bound of {other:?}"))),
                }
            };
            let (start, limit, delta) = (number(0)?, number(1)?, number(2)?);
            let bad = || {
                invalid(
                    node,
                    "a Range of a delta of 0, or of numbers that are not finite or of one type",
                )
            };
            let length = fold::range_length(start, limit, delta).ok_or_else(bad)?;
            bounded(node, length, left)?;
            let data = fold::range(start, delta, length).ok_or_else(bad)?;
            return Ok(Outcome::Constant(vec![length], data));
        }
        Op::ConstantOfShape { value } => {
            let dims =
                numbers(graph, node, 0, "shapes")?.ok_or_else(|| invalid(node, "no shape"))?;
            let shape = dims
                .iter()
                .map(|d| usize::try_from(*d).ok())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid(node, format!("a tensor of {dims:?}")))?;
            let length = bounded(node, product(node, &shape)?, left)?;
            let data = fold::filled(value, length).ok_or_else(|| invalid(node, "no value"))?;
            return Ok(Outcome::Constant(shape, data));
        }
        Op::Transpose { perm } => {
            return Ok(viewing(
                node,
                input,
                permuted(node, input, perm.as_deref())?,
            ));
        }
        Op::Slice { given: attributes } => {
            let needed = |index, what| {
                numbers(graph, node, index, what)?
                    .ok_or_else(|| invalid(node, format!("no {what}")))
            };
            let (starts, ends, axes, steps) = match attributes {
                Some(a) => (&a.starts[..], &a.ends[..], a.axes.as_deref(), None),
                None => (
                    needed(1, "starts")?,
                    needed(2, "ends")?,
                    numbers(graph, node, 3, "axes")?,
                    numbers(graph, node, 4, "steps")?,
                ),
            };
            return Ok(viewing(
                node,
                input,
                sliced(node, input, starts, ends, axes, steps)?,
            ));
        }
        Op::Split {
            axis: a,
            part: index,
            parts,
            sizes,
            uneven,
            offsets,
        } => {
            let a = axis(node, *a, input.len())?;
            // Once for all the parts: there can be very many.
            let offsets = match offsets.get() {
                Some(offsets) => offsets,
                None => {
                    let sizes = match numbers(graph, node, 1, "sizes")? {
                        Some(sizes) => Some(sizes),
                        None => sizes.as_deref(),
                    };
                    let made = part_offsets(node, input[a], sizes, *parts, *uneven)?;
                    offsets.get_or_init(|| made)
                }
            };
            let (begin, end) = (offsets[*index], offsets[*index + 1]);
            let (mut view, mut shape) = (View::of(input), input.to_vec());
            view.offset = (begin as i64).saturating_mul(view.strides[a]);
            shape[a] = end - begin;
            return Ok(viewing(node, input, (view, shape)));
        }
        Op::Expand => {
            let target = numbers(graph, node, 1, "target shapes")?
                .ok_or_else(|| invalid(node, "no target shape"))?;
            let target = target
                .iter()
                .map(|d| usize::try_from(*d).ok())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid(node, format!("cannot expand to {target:?}")))?;
            if target.contains(&0) {
                return Err(unsupported(node, "Expand to a tensor with no elements"));
            }
            let shape = broadcast(node, input, &target)?;
            product(node, &shape)?;
            let view = View::broadcast(input, &shape);
            return Ok(viewing(node, input, (view, shape)));
        }
        Op::Squeeze { axes } => {
            let axes = match axes {
                Some(axes) => Some(&axes[..]),
                None => numbers(graph, node, 1, "axes")?,
            };
            return Ok(reshaped(node, squeezed(node, input, axes)?));
        }
        Op::Unsqueeze { axes } => {
            let axes = match axes {
                Some(axes) => &axes[..],
                None => numbers(graph, node, 1, "axes")?.ok_or_else(|| invalid(node, "no axes"))?,
            };
            return Ok(reshaped(node, unsqueezed(node, input, axes)?));
        }
        Op::Resize {
            interpolation,
            coordinates,
            axes,
        } => {
            let rules = (*interpolation, *coordinates);
            return resized(graph, node, input, rules, axes.as_deref(), left);
        }
        Op::Sample { .. } => unreachable!("only this pass makes samples"),
        Op::Pad { fill, pads } => {
            return padded(graph, node, input, *fill, pads.as_deref());
        }
        Op::Padded { .. } => unreachable!("only this pass makes pads"),
        Op::If { .. } => unreachable!("its branch has taken its place"),
        Op::Block { .. } => unreachable!("only this pass makes blocks"),
        Op::View(_) => unreachable!("only this pass makes views"),
        Op::Product { .. } | Op::Pick { .. } | Op::Convert { .. } => {
            unreachable!("only this pass makes these")
        }
    };
    product(node, &shape)?;
    Ok(Outcome::Shape(shape))
}

/// The inputs are what the file's operator takes. Asked of constants too: they are folded.
fn check_kinds(graph: &Graph, node: &Node) -> Result<()> {
    let wanted = match node.kinds {
        Kinds::Any => return Ok(()),
        kinds => kinds,
    };
    for id in &node.inputs {
        let integers = graph.element(*id) == Some(Element::I32)
            || matches!(graph.values[*id].data, Some(Data::U64(_)));
        let float = graph.element(*id) == Some(Element::F32);
        if !(float || integers && wanted == Kinds::Numbers) {
            let what = match wanted {
                Kinds::Numbers => "inputs that are booleans",
                _ => "inputs that are not floats",
            };
            return Err(invalid(node, what));
        }
    }
    Ok(())
}

/// The two sides of a Binary are of one type, and the types are those the operator takes.
fn check_operands(graph: &Graph, node: &Node, op: Arithmetic) -> Result<()> {
    let sides = [graph.element(node.inputs[0]), graph.element(node.inputs[1])];
    // Of constants alone it is computed on the CPU, which has more types.
    if node
        .inputs
        .iter()
        .all(|id| graph.values[*id].data.is_some())
    {
        return Ok(());
    }
    match (op, sides) {
        (Arithmetic::Pow, sides) if sides != [Some(Element::F32); 2] => {
            Err(unsupported(node, "Pow of integers the model computes"))
        }
        (_, [Some(a), Some(b)]) if a != b => Err(invalid(node, "floats with integers")),
        _ => Ok(()),
    }
}

/// Whether a buffer of 32-bit integers holds these.
fn fits_i32(data: &[i64]) -> bool {
    data.iter().all(|value| i32::try_from(*value).is_ok())
}

/// Only graph inputs and the outputs of nodes get their buffers filled. `fitting` are the integer
/// constants already seen to fit: very many nodes can read one.
fn reads_data(graph: &Graph, node: &Node, fitting: &mut HashSet<ValueId>) -> Result<()> {
    // The session uploads a constant for the kernels that read their operands as they are. A
    // MatMul of two constants would be computed here, which it is not.
    let (floats, integers) = match node.op {
        Op::Binary { .. } | Op::Compare(_) | Op::Where | Op::Concat { .. } | Op::Pick { .. } => {
            (true, true)
        }
        Op::MatMul | Op::Product { .. } => {
            let computed = |id: &ValueId| graph.values[*id].data.is_none();
            (node.inputs.iter().any(computed), false)
        }
        _ => (false, false),
    };
    for id in &node.inputs {
        let value = &graph.values[*id];
        let what = match &value.data {
            None => continue,
            Some(Data::F32(_)) if floats => continue,
            Some(Data::I64(data)) if integers => {
                if fitting.contains(id) || fits_i32(data) {
                    fitting.insert(*id);
                    continue;
                }
                "constant, with integers of more than 32 bits,"
            }
            Some(Data::I64(_) | Data::U64(_) | Data::Bool(_)) if floats => "integer constant",
            Some(_) => "constant",
        };
        return Err(unsupported(
            node,
            format!("the {what} {:?} as data", value.name),
        ));
    }
    Ok(())
}

/// What the output of a node that stays holds. Refuses inputs that its kernel does not read.
fn output_element(graph: &Graph, node: &Node) -> Result<Element> {
    let element = |index: usize| {
        let id = node.inputs[index];
        (graph.element(id)).ok_or_else(|| unsupported(node, "a constant of this type as data"))
    };
    let same = |first: usize| {
        let kind = element(first)?;
        for index in first + 1..node.inputs.len() {
            if element(index)? != kind {
                return Err(invalid(node, "floats with integers"));
            }
        }
        Ok(kind)
    };
    match &node.op {
        Op::Convert { to } => Ok(*to),
        Op::Identity | Op::View(_) | Op::Pick { .. } => element(0),
        Op::Concat { .. } => same(0),
        Op::Binary { .. } => match same(0)? {
            Element::Mask => Err(invalid(node, "arithmetic of booleans")),
            element => Ok(element),
        },
        Op::Where => same(1),
        Op::Compare(comparison) => {
            let ordered = !comparison.of_booleans() && *comparison != Comparison::Equal;
            if same(0)? == Element::Mask && ordered {
                return Err(invalid(node, "booleans have no order"));
            }
            Ok(Element::Mask)
        }
        Op::Not => match element(0)? {
            Element::Mask => Ok(Element::Mask),
            _ => Err(invalid(node, "an input that is not boolean")),
        },
        _ => {
            for (index, id) in node.inputs.iter().enumerate() {
                let kind = match element(index)? {
                    Element::F32 => continue,
                    Element::I32 => "integers",
                    Element::Mask => "booleans",
                };
                let name = &graph.values[*id].name;
                return Err(unsupported(node, format!("the {kind} {name:?} as data")));
            }
            Ok(match node.op {
                Op::Arg { .. } => Element::I32,
                _ => Element::F32,
            })
        }
    }
}

/// `computed` are the outputs that folding wrote: the session uploads those of floats and of
/// integers.
fn check_outputs(graph: &Graph, computed: &HashSet<ValueId>) -> Result<()> {
    // Many outputs can be one value.
    let mut fitting = HashSet::new();
    for (id, declared) in graph.outputs.iter().zip(&graph.declared) {
        let value = &graph.values[*id];
        let uploaded = match &value.data {
            None => true,
            Some(Data::F32(data)) => computed.contains(id) && !data.is_empty(),
            Some(Data::I64(data)) => {
                if fitting.insert(*id) && !fits_i32(data) {
                    return Err(Error::Unsupported(format!(
                        "ONNX output {:?} has integers of more than 32 bits",
                        value.name
                    )));
                }
                computed.contains(id) && !data.is_empty()
            }
            Some(_) => false,
        };
        if !uploaded {
            return Err(Error::Unsupported(format!(
                "ONNX output {:?} is a constant",
                value.name
            )));
        }
        if value.shape.is_none() {
            return Err(Error::Value(format!(
                "ONNX output {:?} is written by no node",
                value.name
            )));
        }
        if declared.is_some() && *declared != graph.element(*id) {
            return Err(Error::Value(format!(
                "ONNX output {:?} is not of the element type the file says",
                value.name
            )));
        }
    }
    Ok(())
}

pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<()> {
    set_inputs(graph, given)?;
    let mut converted = HashMap::new();
    let mut computed = HashSet::new();
    let mut fitting = HashSet::new();
    let mut folded = 0;
    let mut kept = Vec::with_capacity(graph.nodes.len());
    // The next one last: the nodes of a branch take the place of its If.
    let mut waiting = std::mem::take(&mut graph.nodes);
    waiting.reverse();
    while let Some(mut node) = waiting.pop() {
        graph.at.set(Some(node.source));
        if matches!(node.op, Op::If { .. }) {
            waiting.extend(taken(graph, node)?.into_iter().rev());
            continue;
        }
        check_kinds(graph, &node)?;
        folded += float_operands(graph, &mut node, &mut converted, MOST_FOLDED - folded)?;
        let output = node.outputs[0];
        // Asked before the outcome, which replaces the operator.
        let resizes = matches!(node.op, Op::Resize { .. });
        let indices = match (&node.op, &node.inputs[..]) {
            (Op::Gather { .. }, [_, at]) if graph.values[*at].data.is_some() => {
                graph.values[*at].shape.as_deref().and_then(count)
            }
            _ => None,
        };
        let indices = indices.unwrap_or(0);
        let (shape, constant) = match node_outcome(graph, &node, MOST_FOLDED - folded)? {
            Outcome::Constant(shape, data) => (shape, Some(data)),
            Outcome::Becomes(op, inputs, shape) => {
                (node.op, node.inputs) = (op, inputs);
                (shape, None)
            }
            Outcome::Shape(shape) => (shape, None),
        };
        few_dimensions(shape.len(), || format!("ONNX node {:?}", node.name))?;
        let count = product(&node, &shape)?;
        // The tables of H and W, made also for a Resize that turns out to change nothing.
        if resizes {
            folded += shape[2] + shape[3];
        }
        let constant = match constant {
            Some(data) => Some(data),
            None => fold_node(graph, &node, &shape, MOST_FOLDED - folded)?,
        };
        if let Some(data) = constant {
            folded += count.max(indices);
            graph.values[output].shape = Some(shape);
            graph.values[output].data = Some(data);
            computed.insert(output);
            continue;
        }
        folded += indices;
        reads_data(graph, &node, &mut fitting)?;
        let element = output_element(graph, &node)?;
        if shape.contains(&0) {
            return Err(unsupported(&node, "an output with no elements"));
        }
        graph.values[output].shape = Some(shape);
        graph.values[output].element = element;
        kept.push(node);
    }
    graph.nodes = kept;
    graph.at.set(None);
    check_outputs(graph, &computed)
}

/// The output of a node whose inputs are all constants; `None` if it is not such a node, or of
/// an operator that is not computed on the CPU.
fn fold_node(graph: &Graph, node: &Node, shape: &[usize], left: usize) -> Result<Option<Data>> {
    let inputs: Option<Vec<(&[usize], &Data)>> = node
        .inputs
        .iter()
        .map(|id| {
            let value = &graph.values[*id];
            Some((value.shape.as_deref()?, value.data.as_ref()?))
        })
        .collect();
    let Some(inputs) = inputs else {
        return Ok(None);
    };
    bounded(node, product(node, shape)?, left)?;
    fold::evaluate(node, shape, &inputs).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::graph::{Arithmetic, Unary, lower};
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::view::View;

    fn graph(b: &ModelBuilder, given: &[(&str, &[usize])]) -> crate::Result<Graph> {
        let mut graph = lower(&parse_model(&b.build())?)?;
        let given: Vec<(String, Vec<usize>)> = given
            .iter()
            .map(|(n, s)| (n.to_string(), s.to_vec()))
            .collect();
        infer(&mut graph, &given)?;
        Ok(graph)
    }

    /// The node that a graph which lowers is refused at by this pass.
    fn refused_at(b: &ModelBuilder) -> Option<usize> {
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        assert!(infer(&mut graph, &[]).is_err());
        graph.at.get()
    }

    #[test]
    fn a_refused_shape_knows_its_node() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.node("Relu", &["x"], &["a"], &[]);
        b.node("Conv", &["a", "w"], &["y"], &[]);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn a_refused_part_of_a_split_knows_its_node() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2]).output("y", &[2]).output("z", &[0]);
        b.ints("parts", &[2], &[2, 0]);
        b.node("Relu", &["x"], &["a"], &[]);
        b.node("Split", &["a", "parts"], &["y", "z"], &[]);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn a_node_of_a_branch_is_refused_at_its_if() {
        let mut branch = ModelBuilder::new(13);
        branch.output("out", &[1, 1, 2, 2]);
        branch.node("Conv", &["a", "w"], &["out"], &[]);
        let branches = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0])
            .bools("yes", &[], &[true]);
        b.node("Relu", &["x"], &["a"], &[]);
        b.node("If", &["yes"], &["y"], &branches);
        assert_eq!(refused_at(&b), Some(1));
    }

    fn shape_of(graph: &Graph, name: &str) -> Vec<usize> {
        graph
            .values
            .iter()
            .find(|v| v.name == name)
            .unwrap()
            .shape
            .clone()
            .unwrap()
    }

    fn constant<'g>(graph: &'g Graph, name: &str) -> &'g Data {
        let value = graph.values.iter().find(|v| v.name == name).unwrap();
        value.data.as_ref().expect("a constant")
    }

    fn value_error(result: crate::Result<Graph>, part: &str) {
        match result {
            Err(Error::Value(message)) => assert!(message.contains(part), "{message}"),
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted, expected an error about {part}"),
        }
    }

    fn unsupported_error(result: crate::Result<Graph>, part: &str) {
        match result {
            Err(Error::Unsupported(message)) => assert!(message.contains(part), "{message}"),
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted, expected {part} to be unsupported"),
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(conv_output(224, 7, 2, 1, 6), 112);
        assert_eq!(conv_output(5, 3, 1, 2, 0), 1);
        assert_eq!(pool_output(112, 3, 2, [0, 0], false), 55);
        assert_eq!(pool_output(112, 3, 2, [0, 0], true), 56);
        // The third window would start in the end padding.
        assert_eq!(pool_output(4, 2, 2, [0, 1], true), 2);
    }

    #[test]
    fn a_free_dimension_needs_a_shape() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[-1, 4]).output("y", &[-1, 4]);
        b.node("Relu", &["x"], &["y"], &[]);
        let Err(Error::Value(message)) = graph(&b, &[]) else {
            panic!()
        };
        assert!(
            message.contains("\"x\"") && message.contains("dimension 0") && message.contains("N"),
            "{message}"
        );
        assert_eq!(
            shape_of(&graph(&b, &[("x", &[1, 4])]).unwrap(), "y"),
            vec![1, 4]
        );
        assert!(graph(&b, &[("x", &[1, 5])]).is_err());
        assert!(graph(&b, &[("nope", &[1, 4])]).is_err());
    }

    #[test]
    fn an_input_with_no_shape_in_the_file_takes_the_given_one() {
        let mut b = ModelBuilder::new(12);
        b.input_of("x", 1, None).output_of("y", 1, None);
        b.node("Relu", &["x"], &["y"], &[]);
        let g = graph(&b, &[("x", &[1, 4, 2])]).unwrap();
        assert_eq!(shape_of(&g, "y"), vec![1, 4, 2]);
        value_error(graph(&b, &[]), "\"x\"");
        let how =
            "give its shape (`Options::shape`, `shapes=` in Python, `{ shapes }` in JavaScript)";
        value_error(graph(&b, &[]), how);
        value_error(graph(&b, &[("x", &[1, 0])]), "\"x\"");
        // A shape of no dimensions is a scalar, whose rank is known.
        let mut b = ModelBuilder::new(12);
        b.input("x", &[]).output("y", &[]);
        b.node("Relu", &["x"], &["y"], &[]);
        assert_eq!(shape_of(&graph(&b, &[]).unwrap(), "y"), vec![]);
        value_error(graph(&b, &[("x", &[1, 4])]), "\"x\"");
    }

    #[test]
    fn conv_pool_and_global_pool() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3, 224, 224]).output("y", &[1, 8, 1, 1]);
        b.floats("w", &[8, 3, 7, 7], &[0.0; 8 * 3 * 49]);
        b.node(
            "Conv",
            &["x", "w"],
            &["a"],
            &[
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[3, 3, 3, 3]),
            ],
        );
        b.node(
            "MaxPool",
            &["a"],
            &["b"],
            &[
                Attr::Ints("kernel_shape", &[3, 3]),
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 1, 1]),
            ],
        );
        b.node("GlobalAveragePool", &["b"], &["y"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert_eq!(shape_of(&g, "a"), vec![1, 8, 112, 112]);
        assert_eq!(shape_of(&g, "b"), vec![1, 8, 56, 56]);
        assert_eq!(shape_of(&g, "y"), vec![1, 8, 1, 1]);
    }

    #[test]
    fn a_conv_of_one_dimension() {
        let of = |op: &str, x: &[i64], w: &[i64], attrs: &[Attr]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", x).output("y", &[-1]);
            b.floats("w", w, &vec![0.0; w.iter().product::<i64>() as usize]);
            b.node(op, &["x", "w"], &["y"], attrs);
            graph(&b, &[])
        };
        let wide = [
            Attr::Ints("strides", &[2]),
            Attr::Ints("pads", &[1, 2]),
            Attr::Ints("dilations", &[3]),
            Attr::Ints("kernel_shape", &[3]),
        ];
        let g = of("Conv", &[1, 2, 20], &[4, 2, 3], &wide).unwrap();
        assert_eq!(shape_of(&g, "y"), [1, 4, 9]);
        let more = [
            Attr::Ints("strides", &[3]),
            Attr::Ints("output_padding", &[1]),
        ];
        let g = of("ConvTranspose", &[1, 2, 5], &[2, 4, 3], &more).unwrap();
        assert_eq!(shape_of(&g, "y"), [1, 4, 16]);
        value_error(of("Conv", &[1, 2, 5, 5], &[4, 2, 3], &[]), "needs a 3D");
        value_error(of("Conv", &[1, 2, 5], &[4, 2, 3, 3], &[]), "needs a 4D");
        let g = of("Conv", &[3, 2, 5], &[4, 2, 3], &[]).unwrap();
        assert_eq!(shape_of(&g, "y"), [3, 4, 3]);
        for attr in [
            Attr::Ints("strides", &[1, 1]),
            Attr::Ints("dilations", &[1, 1]),
            Attr::Ints("pads", &[1, 1, 1, 1]),
            Attr::Ints("kernel_shape", &[1, 3]),
        ] {
            value_error(of("Conv", &[1, 2, 5], &[4, 2, 3], &[attr]), "Conv_y");
        }
        for padding in [&[0, 0][..], &[1]] {
            let attr = [Attr::Ints("output_padding", padding)];
            let result = of("ConvTranspose", &[1, 2, 5], &[2, 4, 3], &attr);
            value_error(result, "output_padding");
        }
    }

    #[test]
    fn a_global_pool_of_another_rank_is_unsupported() {
        let pooled = |x: &[i64]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", x).output("y", x);
            b.node("GlobalAveragePool", &["x"], &["y"], &[]);
            graph(&b, &[])
        };
        unsupported_error(pooled(&[1, 3, 8]), "only 2D");
        unsupported_error(pooled(&[1, 3, 8, 8, 8]), "only 2D");
        value_error(pooled(&[1, 3]), "GlobalAveragePool_y");
    }

    #[test]
    fn conv_checks_its_channels() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4, 8, 8]).output("y", &[1, 8, 8, 8]);
        b.floats("w", &[8, 3, 1, 1], &[0.0; 24]);
        b.node("Conv", &["x", "w"], &["y"], &[]);
        assert!(matches!(graph(&b, &[]), Err(Error::Value(_))));
    }

    fn conv3x3(attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 3, 3], &[0.0; 9]);
        b.node("Conv", &["x", "w"], &["y"], attrs);
        graph(&b, &[])
    }

    #[test]
    fn a_kernel_larger_than_the_padded_input_is_an_error() {
        // Dilation 2 makes the 3x3 kernel 5 wide, one more than the input.
        value_error(conv3x3(&[Attr::Ints("dilations", &[2, 2])]), "Conv_y");
        assert!(
            conv3x3(&[
                Attr::Ints("dilations", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 0, 0]),
            ])
            .is_ok()
        );
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 1, 1]);
        b.node(
            "MaxPool",
            &["x"],
            &["y"],
            &[Attr::Ints("kernel_shape", &[3, 3])],
        );
        value_error(graph(&b, &[]), "MaxPool_y");
    }

    #[test]
    fn pool_pads_must_be_smaller_than_the_kernel() {
        let pooled = |op: &str, pads: &[i64]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 1, 8, 8]).output("y", &[1, 1, 8, 8]);
            b.node(
                op,
                &["x"],
                &["y"],
                &[
                    Attr::Ints("kernel_shape", &[2, 3]),
                    Attr::Ints("pads", pads),
                ],
            );
            graph(&b, &[])
        };
        assert!(pooled("MaxPool", &[1, 2, 1, 2]).is_ok());
        // Each side against the kernel of its axis: 2 rows, 3 columns.
        for pads in [[2, 0, 0, 0], [0, 3, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3]] {
            value_error(pooled("MaxPool", &pads), "MaxPool_y");
            value_error(pooled("AveragePool", &pads), "AveragePool_y");
        }
    }

    #[test]
    fn sizes_that_overflow_are_errors() {
        let huge = i64::MAX;
        value_error(conv3x3(&[Attr::Ints("dilations", &[huge, 1])]), "Conv_y");
        value_error(
            conv3x3(&[Attr::Ints("pads", &[huge, 0, huge, 0])]),
            "Conv_y",
        );
        // Each side fits, the number of elements does not.
        let pad = 1i64 << 40;
        value_error(
            conv3x3(&[Attr::Ints("pads", &[pad, pad, pad, pad])]),
            "Conv_y",
        );
        let mut b = ModelBuilder::new(12);
        b.input("x", &[-1, -1]).output("y", &[-1, -1]);
        b.node("Relu", &["x"], &["y"], &[]);
        value_error(graph(&b, &[("x", &[usize::MAX, 2])]), "\"x\"");
    }

    /// A ConvTranspose of one channel, kernel `k` by `k`, on `x`.
    fn transposed(x: &[i64], k: i64, attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", x).output("y", &[-1, -1, -1, -1]);
        b.floats("w", &[1, 1, k, k], &vec![0.0; (k * k) as usize]);
        b.node("ConvTranspose", &["x", "w"], &["y"], attrs);
        graph(&b, &[])
    }

    #[test]
    fn a_transposed_conv_grows_its_input() {
        let padded = [
            Attr::Ints("strides", &[2, 2]),
            Attr::Ints("pads", &[1, 1, 1, 1]),
            Attr::Ints("output_padding", &[1, 1]),
        ];
        let g = transposed(&[1, 1, 3, 3], 3, &padded).unwrap();
        assert_eq!(shape_of(&g, "y"), vec![1, 1, 6, 6]);
        let attrs = [
            Attr::Ints("strides", &[2, 3]),
            Attr::Ints("pads", &[1, 0, 1, 2]),
            Attr::Ints("output_padding", &[1, 0]),
        ];
        // 2 * 2 + 1 + 2 + 1 - 2 rows, 3 * 3 + 0 + 2 + 1 - 2 columns.
        let g = transposed(&[1, 1, 3, 4], 3, &attrs).unwrap();
        assert_eq!(shape_of(&g, "y"), vec![1, 1, 6, 10]);
        let dilated = [Attr::Ints("dilations", &[2, 3])];
        let g = transposed(&[1, 1, 3, 3], 3, &dilated).unwrap();
        assert_eq!(shape_of(&g, "y"), vec![1, 1, 7, 9]);
    }

    #[test]
    fn a_transposed_conv_of_no_size_or_too_much_is_an_error() {
        let x = [1, 1, 3, 3];
        // 2 + 3 = 5 rows before the pads.
        assert!(transposed(&x, 3, &[Attr::Ints("pads", &[2, 0, 2, 0])]).is_ok());
        let huge = i64::MAX;
        for attr in [
            Attr::Ints("pads", &[3, 0, 2, 0]),
            Attr::Ints("pads", &[0, 4, 0, 4]),
            Attr::Ints("pads", &[huge, 0, huge, 0]),
            Attr::Ints("strides", &[huge, 1]),
            Attr::Ints("dilations", &[1, huge]),
            Attr::Ints("strides", &[1 << 40, 1 << 40]),
        ] {
            value_error(transposed(&x, 3, &[attr]), "ConvTranspose_y");
        }
        // An input with no rows, which only a constant can be.
        let mut b = ModelBuilder::new(12);
        b.output("y", &[1, 1, 1, 1]);
        b.floats("x", &[1, 1, 0, 3], &[])
            .floats("w", &[1, 1, 3, 3], &[0.0; 9]);
        b.node("ConvTranspose", &["x", "w"], &["y"], &[]);
        value_error(graph(&b, &[]), "ConvTranspose_y");
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 3, 3]).output("y", &[1, 1, 5, 5]);
        b.floats("w", &[1, 1, 3, 3], &[0.0; 9]);
        b.node("ConvTranspose", &["x", "w"], &["y"], &[]);
        value_error(graph(&b, &[]), "ConvTranspose_y");
        // A constant batch of no images.
        let mut b = ModelBuilder::new(12);
        b.output("y", &[0, 1, 5, 5]);
        b.floats("x", &[0, 1, 3, 3], &[])
            .floats("w", &[1, 1, 3, 3], &[0.0; 9]);
        b.node("ConvTranspose", &["x", "w"], &["y"], &[]);
        unsupported_error(graph(&b, &[]), "ConvTranspose_y");
    }

    #[test]
    fn the_reshape_of_mobilenet_folds() {
        // Shape -> Gather(0) -> Unsqueeze -> Concat([n], [-1]) -> Reshape, as MobileNetV2 exports it.
        let mut b = ModelBuilder::new(12);
        b.input("x", &[-1, 8, 1, 1]).output("y", &[-1, 8]);
        b.ints("zero", &[], &[0]).ints("minus", &[1], &[-1]);
        b.node("Shape", &["x"], &["s"], &[]);
        b.node("Gather", &["s", "zero"], &["n"], &[Attr::Int("axis", 0)]);
        b.node("Unsqueeze", &["n"], &["n1"], &[Attr::Ints("axes", &[0])]);
        b.node(
            "Concat",
            &["n1", "minus"],
            &["target"],
            &[Attr::Int("axis", 0)],
        );
        b.node("Reshape", &["x", "target"], &["y"], &[]);
        let g = graph(&b, &[("x", &[1, 8, 1, 1])]).unwrap();
        assert_eq!(shape_of(&g, "y"), vec![1, 8]);
        assert_eq!(g.nodes.len(), 1);
        assert!(matches!(g.nodes[0].op, Op::Identity));
        assert_eq!(g.nodes[0].inputs.len(), 1);
    }

    #[test]
    fn bad_reshape_flatten_and_gather_numbers_are_errors() {
        for target in [&[-1i64, -1][..], &[3, -1], &[-2, 4], &[0, 0, 0]] {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[2, 4]).output("y", &[2, 4]);
            b.ints("t", &[target.len() as i64], target);
            b.node("Reshape", &["x", "t"], &["y"], &[]);
            value_error(graph(&b, &[]), "Reshape_y");
        }
        for axis in [-3, 3, i64::MIN] {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[2, 4]).output("y", &[2, 4]);
            b.node("Flatten", &["x"], &["y"], &[Attr::Int("axis", axis)]);
            value_error(graph(&b, &[]), "Flatten_y");
        }
        for index in [2, -3, i64::MIN, 1 << 32] {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[2, 4]).output("y", &[2, 4]);
            b.ints("i", &[], &[index]);
            b.node("Shape", &["x"], &["s"], &[]);
            b.node("Gather", &["s", "i"], &["g"], &[]);
            b.node("Relu", &["x"], &["y"], &[]);
            value_error(graph(&b, &[]), "Gather_g");
        }
    }

    #[test]
    fn concat_flatten_gemm_add() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 3, 3]).output("y", &[1, 5]);
        b.floats("w", &[5, 36], &[0.0; 180]);
        b.node("Concat", &["x", "x"], &["c"], &[Attr::Int("axis", 1)]);
        b.node("Add", &["c", "c"], &["d"], &[]);
        b.node("Flatten", &["d"], &["f"], &[]);
        b.node("Gemm", &["f", "w"], &["y"], &[Attr::Int("transB", 1)]);
        let g = graph(&b, &[]).unwrap();
        assert_eq!(shape_of(&g, "c"), vec![1, 4, 3, 3]);
        assert_eq!(shape_of(&g, "f"), vec![1, 36]);
        assert_eq!(shape_of(&g, "y"), vec![1, 5]);
    }

    #[test]
    fn gemm_takes_a_matrix_of_one_row() {
        let gemm = |x: &[i64]| {
            let mut b = ModelBuilder::new(29);
            b.input("x", x).output("y", &[1, 2]);
            b.floats("w", &[2, 12], &[0.0; 24]);
            b.node("Gemm", &["x", "w"], &["y"], &[Attr::Int("transB", 1)]);
            graph(&b, &[])
        };
        assert_eq!(shape_of(&gemm(&[1, 12]).unwrap(), "y"), vec![1, 2]);
        value_error(gemm(&[1, 11]), "Gemm_y");
        // Since opset 29 other ranks have a meaning, and an output of their own rank.
        for x in [&[12i64][..], &[1, 1, 12], &[1, 3, 4]] {
            unsupported_error(gemm(x), "Gemm_y");
        }
    }

    #[test]
    fn gemm_takes_a_batch() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[3, 5]).output("y", &[3, 4]);
        b.floats("w", &[4, 5], &[0.0; 20]);
        b.node("Gemm", &["x", "w"], &["y"], &[Attr::Int("transB", 1)]);
        assert_eq!(shape_of(&graph(&b, &[]).unwrap(), "y"), [3, 4]);
    }

    #[test]
    fn arithmetic_broadcasts_its_shapes() {
        let added = |x: &[i64], z: &[i64]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", x).input("z", z).output("y", &[-1]);
            b.node("Add", &["x", "z"], &["y"], &[]);
            graph(&b, &[]).map(|g| shape_of(&g, "y"))
        };
        assert_eq!(
            added(&[1, 2, 3, 3], &[1, 2, 1, 1]).unwrap(),
            vec![1, 2, 3, 3]
        );
        assert_eq!(added(&[3, 1], &[2, 1, 4]).unwrap(), vec![2, 3, 4]);
        assert_eq!(added(&[], &[2]).unwrap(), vec![2]);
        let Err(Error::Value(message)) = added(&[2, 3], &[3, 2]) else {
            panic!()
        };
        assert!(message.contains("Add_y"), "{message}");
    }

    /// `op` of x, of shape [2, 2], and a constant, in this order or reversed: the one node.
    fn with_constant(op: &str, dims: &[i64], data: &[f32], reversed: bool) -> Node {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 2]).output("y", &[-1]);
        b.floats("c", dims, data);
        let inputs = if reversed { ["c", "x"] } else { ["x", "c"] };
        b.node(op, &inputs, &["y"], &[]);
        graph(&b, &[]).unwrap().nodes.pop().unwrap()
    }

    #[test]
    fn a_constant_of_one_element_is_a_step() {
        for reversed in [false, true] {
            let node = with_constant("Sub", &[1, 1], &[3.0], reversed);
            let step = Unary::Scalar {
                op: Arithmetic::Sub,
                value: 3.0,
                reversed,
            };
            assert_eq!(node.inputs.len(), 1);
            assert!(matches!(node.op, Op::Unary(steps) if steps == [step]));
        }
        for (exponent, steps) in [
            (1.0, &[][..]),
            (2.0, &[Unary::Square]),
            (0.5, &[Unary::Sqrt]),
        ] {
            let node = with_constant("Pow", &[], &[exponent], false);
            assert!(matches!(node.op, Op::Unary(found) if found == steps));
        }
    }

    #[test]
    fn other_constants_stay_operands() {
        for (op, dims, data, reversed) in [
            // Several values, a shape that widens x, and values WGSL has no literal for.
            ("Add", &[2i64][..], &[1.0f32, 2.0][..], false),
            ("Add", &[1, 1, 1], &[1.0], false),
            ("Mul", &[], &[f32::INFINITY], false),
            ("Mul", &[], &[f32::NAN], true),
            ("Pow", &[], &[3.0], false),
            ("Pow", &[], &[2.0], true),
        ] {
            let node = with_constant(op, dims, data, reversed);
            assert!(
                matches!(node.op, Op::Binary { .. }) && node.inputs.len() == 2,
                "{op} {dims:?} {data:?} {reversed}"
            );
        }
        // Two constants leave nothing to apply a step to: the sum is computed.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[]);
        b.floats("one", &[], &[1.0]).floats("two", &[], &[2.0]);
        b.node("Add", &["one", "two"], &["y"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert!(g.nodes.is_empty());
        assert_eq!(constant(&g, "y"), &Data::F32(vec![3.0]));
    }

    #[test]
    fn an_integer_exponent_becomes_floats() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2]).output("y", &[2]).output("z", &[2]);
        b.ints("e", &[2], &[2, 3]).ints("two", &[], &[2]);
        b.node("Pow", &["x", "e"], &["y"], &[]);
        b.node("Pow", &["x", "two"], &["z"], &[]);
        let g = graph(&b, &[]).unwrap();
        let exponent = &g.values[g.nodes[0].inputs[1]];
        assert_eq!(exponent.data, Some(Data::F32(vec![2.0, 3.0])));
        assert_eq!(exponent.shape, Some(vec![2]));
        assert!(matches!(&g.nodes[1].op, Op::Unary(steps) if steps[..] == [Unary::Square]));
        // The integers are left as they were, for what else reads them.
        let kept = g.values.iter().find(|v| v.name == "e").unwrap();
        assert_eq!(kept.data, Some(Data::I64(vec![2, 3])));
    }

    #[test]
    fn an_unsigned_exponent_becomes_floats_and_nothing_else_reads_it() {
        let with = |op: &str, data_type: i64, raw: &[u8]| {
            let mut b = ModelBuilder::new(15);
            b.input("x", &[2]).output("y", &[2]);
            b.raw("e", &[2], data_type, raw);
            b.node(op, &["x", "e"], &["y"], &[]);
            graph(&b, &[])
        };
        let words = [3u32, u32::MAX].map(u32::to_le_bytes).concat();
        let longs = [3u64, u64::MAX].map(u64::to_le_bytes).concat();
        for (data_type, raw, last) in [(12, words, 2f32.powi(32)), (13, longs, 2f32.powi(64))] {
            let g = with("Pow", data_type, &raw).unwrap();
            let exponent = &g.values[g.nodes[0].inputs[1]];
            assert_eq!(exponent.data, Some(Data::F32(vec![3.0, last])));
            unsupported_error(with("Add", data_type, &raw), "integer constant");
            unsupported_error(with("Reshape", data_type, &raw), "constant integers");
        }
        // Their arithmetic would wrap.
        for op in ["Sub", "Pow"] {
            let mut b = ModelBuilder::new(15);
            b.output("y", &[]);
            b.raw("a", &[], 13, &1u64.to_le_bytes());
            b.node(op, &["a", "a"], &["y"], &[]);
            unsupported_error(graph(&b, &[]), "constants of these types");
        }
    }

    #[test]
    fn concat_joins_any_axis() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3]).output("y", &[2, 6]);
        b.node("Concat", &["x", "x"], &["y"], &[Attr::Int("axis", -1)]);
        assert_eq!(shape_of(&graph(&b, &[]).unwrap(), "y"), vec![2, 6]);
    }

    #[test]
    fn a_node_that_stays_cannot_read_a_constant() {
        let read = |op: &str, inputs: &[&str]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 1, 1, 1]).output("y", &[1, 1, 1, 1]);
            b.floats("c", &[1, 1, 1, 1], &[1.0])
                .ints("i", &[1, 1, 1, 1], &[1])
                .bools("t", &[1, 1, 1, 1], &[true]);
            b.node(op, inputs, &["y"], &[]);
            graph(&b, &[])
        };
        unsupported_error(read("GlobalAveragePool", &["c"]), "GlobalAveragePool_y");
        unsupported_error(
            read("GlobalAveragePool", &["c"]),
            "the constant \"c\" as data",
        );
        value_error(read("Add", &["x", "i"]), "floats with integers");
        unsupported_error(read("Add", &["x", "t"]), "Add_y");
        unsupported_error(read("Add", &["x", "t"]), "the integer constant");
    }

    #[test]
    fn a_constant_graph_output_is_unsupported() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("c", &[1]);
        b.floats("c", &[1], &[1.0]);
        unsupported_error(graph(&b, &[]), "output \"c\"");
    }

    #[test]
    fn a_computed_output_of_floats_is_uploaded() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[2]);
        b.floats("c", &[1, 2], &[1.0, 2.0]);
        b.node("Squeeze", &["c"], &["y"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert_eq!(constant(&g, "y"), &Data::F32(vec![1.0, 2.0]));
        // One with no elements has no buffer to be read from.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[0]);
        b.floats("c", &[0], &[]);
        b.node("Identity", &["c"], &["y"], &[]);
        unsupported_error(graph(&b, &[]), "output \"y\"");
    }

    #[test]
    fn a_graph_output_nothing_writes_is_an_error() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        value_error(graph(&b, &[]), "output \"y\"");
    }

    #[test]
    fn a_missing_input_is_an_error() {
        for (op, inputs) in [
            ("Add", &["x"][..]),
            ("Add", &[]),
            ("Pow", &["x"]),
            ("Concat", &[]),
            ("Gather", &["x"]),
            ("Reshape", &["x"]),
        ] {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node(op, inputs, &["y"], &[]);
            value_error(graph(&b, &[]), &format!("{op}_y"));
        }
    }

    #[test]
    fn arithmetic_takes_exactly_two_inputs() {
        let refused = |op: &str, inputs: &[&str]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4])
                .input("wide", &[1, 1, 4])
                .output("y", &[1, 4]);
            b.node(op, inputs, &["y"], &[]);
            value_error(graph(&b, &[]), &format!("{op}_y"));
        };
        for op in ["Add", "Sub", "Mul", "Div", "Pow"] {
            // A third input, real (of a higher rank than the output) or omitted.
            refused(op, &["x", "x", "wide"]);
            refused(op, &["x", "x", ""]);
            refused(op, &["x", "x", "nothing"]);
            refused(op, &["", "x"]);
            refused(op, &["x", ""]);
        }
        for op in ["Relu", "Sigmoid", "Tanh"] {
            refused(op, &[""]);
            refused(op, &[]);
        }
    }

    #[test]
    fn a_converted_exponent_is_shared() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2]).output("y", &[2]).output("z", &[2]);
        b.ints("e", &[], &[3]);
        b.node("Pow", &["x", "e"], &["y"], &[]);
        b.node("Pow", &["x", "e"], &["z"], &[]);
        let g = graph(&b, &[]).unwrap();
        let exponent = g.nodes[0].inputs[1];
        assert_eq!(g.values[exponent].data, Some(Data::F32(vec![3.0])));
        assert_eq!(g.nodes[1].inputs[1], exponent);
    }

    /// The shape `Reshape` gives x when its target is `Shape(x, attrs)` followed by `tail`.
    fn reshaped_by_shape(x: &[usize], attrs: &[Attr], tail: &[i64]) -> Vec<usize> {
        let mut b = ModelBuilder::new(15);
        let dims: Vec<i64> = x.iter().map(|d| *d as i64).collect();
        b.input("x", &dims).output("y", &[-1]);
        b.ints("tail", &[tail.len() as i64], tail);
        b.node("Shape", &["x"], &["s"], attrs);
        b.node("Concat", &["s", "tail"], &["t"], &[Attr::Int("axis", 0)]);
        b.node("Reshape", &["x", "t"], &["y"], &[]);
        shape_of(&graph(&b, &[]).unwrap(), "y")
    }

    #[test]
    fn shape_takes_its_start_and_end() {
        let x = [1, 8, 1, 1];
        assert_eq!(
            reshaped_by_shape(&x, &[Attr::Int("end", 1)], &[-1]),
            vec![1, 8]
        );
        let x = [1, 2, 3, 4];
        assert_eq!(
            reshaped_by_shape(&x, &[Attr::Int("start", -2)], &[-1]),
            vec![3, 4, 2]
        );
        // Both are clamped to the rank.
        assert_eq!(
            reshaped_by_shape(
                &x,
                &[Attr::Int("start", i64::MIN), Attr::Int("end", i64::MAX)],
                &[]
            ),
            vec![1, 2, 3, 4]
        );
        // A start past the end leaves nothing.
        assert_eq!(
            reshaped_by_shape(&x, &[Attr::Int("start", 3), Attr::Int("end", 1)], &[-1]),
            vec![24]
        );
    }

    #[test]
    fn unsqueeze_takes_any_rank() {
        let unsqueezed = |from_scalar: bool, axes: &[i64]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.ints("i", if from_scalar { &[] } else { &[1] }, &[0]);
            b.node("Shape", &["x"], &["s"], &[]);
            b.node("Gather", &["s", "i"], &["g"], &[]);
            b.node("Unsqueeze", &["g"], &["u"], &[Attr::Ints("axes", axes)]);
            b.node("Relu", &["x"], &["y"], &[]);
            graph(&b, &[])
        };
        assert!(unsqueezed(true, &[0]).is_ok());
        assert!(unsqueezed(true, &[-1]).is_ok());
        assert_eq!(shape_of(&unsqueezed(true, &[0, 1]).unwrap(), "u"), [1, 1]);
        assert_eq!(shape_of(&unsqueezed(false, &[0]).unwrap(), "u"), [1, 1]);
        value_error(unsqueezed(true, &[1]), "Unsqueeze_u");
        value_error(unsqueezed(true, &[0, 0]), "Unsqueeze_u");
        value_error(unsqueezed(false, &[i64::MIN]), "Unsqueeze_u");
    }

    #[test]
    fn a_zero_with_allowzero_is_unsupported() {
        let reshape = |target: &[i64]| {
            let mut b = ModelBuilder::new(14);
            b.input("x", &[2, 4]).output("y", &[2, 4]);
            b.ints("t", &[target.len() as i64], target);
            b.node("Reshape", &["x", "t"], &["y"], &[Attr::Int("allowzero", 1)]);
            graph(&b, &[])
        };
        unsupported_error(reshape(&[0, 4]), "Reshape_y");
        assert_eq!(shape_of(&reshape(&[4, -1]).unwrap(), "y"), vec![4, 2]);
    }

    /// The view a node on x of this shape resolves to, and its output's shape.
    fn viewed(
        x: &[i64],
        op: &str,
        extra: &[(&str, &[i64])],
        attrs: &[Attr],
    ) -> crate::Result<(View, Vec<usize>)> {
        let mut b = ModelBuilder::new(13);
        b.input("x", x).output("y", &[-1]);
        let mut inputs = vec!["x"];
        for (name, data) in extra {
            b.ints(name, &[data.len() as i64], data);
            inputs.push(name);
        }
        b.node(op, &inputs, &["y"], attrs);
        let g = graph(&b, &[])?;
        let shape = shape_of(&g, "y");
        match &g.nodes[0].op {
            Op::View(view) => Ok((view.clone(), shape)),
            Op::Identity => Ok((View::of(&shape), shape)),
            _ => panic!("{op} was not resolved"),
        }
    }

    fn view(offset: i64, strides: &[i64]) -> View {
        View {
            offset,
            strides: strides.to_vec(),
        }
    }

    fn slice_error(extra: &[(&str, &[i64])]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[5]).output("y", &[-1]);
        let mut inputs = vec!["x"];
        for (name, data) in extra {
            b.ints(name, &[data.len() as i64], data);
            inputs.push(name);
        }
        b.node("Slice", &inputs, &["y"], &[]);
        graph(&b, &[])
    }

    #[test]
    fn slices() {
        // YOLOX: every second row from the second, to an end past the last.
        let (v, shape) = viewed(
            &[1, 3, 4, 6],
            "Slice",
            &[("s", &[1]), ("e", &[i64::MAX]), ("a", &[2]), ("p", &[2])],
            &[],
        )
        .unwrap();
        assert_eq!((v, shape), (view(6, &[72, 24, 12, 1]), vec![1, 3, 2, 6]));
        // Backwards from the last to the first.
        let (v, shape) = viewed(
            &[5],
            "Slice",
            &[("s", &[-1]), ("e", &[i64::MIN]), ("a", &[0]), ("p", &[-2])],
            &[],
        )
        .unwrap();
        assert_eq!((v, shape), (view(4, &[-2]), vec![3]));
        unsupported_error(slice_error(&[("s", &[3]), ("e", &[3])]), "Slice_y");
        value_error(
            slice_error(&[("s", &[0]), ("e", &[1]), ("a", &[0]), ("p", &[0])]),
            "Slice_y",
        );
        value_error(
            slice_error(&[("s", &[0, 0]), ("e", &[1, 1]), ("a", &[0, 0])]),
            "Slice_y",
        );
        value_error(slice_error(&[("s", &[0, 0]), ("e", &[1])]), "Slice_y");
        for axis in [1, -2, i64::MIN, i64::MAX] {
            value_error(
                slice_error(&[("s", &[0]), ("e", &[1]), ("a", &[axis])]),
                "Slice_y",
            );
        }
    }

    #[test]
    fn slices_with_extreme_numbers() {
        let sliced = |start: i64, end: i64, step: i64| {
            viewed(
                &[5],
                "Slice",
                &[("s", &[start]), ("e", &[end]), ("a", &[0]), ("p", &[step])],
                &[],
            )
        };
        let (min, max) = (i64::MIN, i64::MAX);
        assert_eq!(sliced(min, max, 1).unwrap(), (view(0, &[1]), vec![5]));
        assert_eq!(sliced(max, min, -1).unwrap(), (view(4, &[-1]), vec![5]));
        // One element: the step is not used.
        assert_eq!(sliced(0, max, max).unwrap(), (view(0, &[0]), vec![1]));
        assert_eq!(sliced(max, min, min).unwrap(), (view(4, &[0]), vec![1]));
        for (start, end, step) in [(max, max, 1), (min, max, -1), (min, max, min)] {
            let Err(Error::Unsupported(message)) = sliced(start, end, step) else {
                panic!("{start} {end} {step}")
            };
            assert!(message.contains("Slice_y"), "{message}");
        }
    }

    #[test]
    fn a_slice_before_opset_10_takes_attributes() {
        let sliced = |attrs: &[Attr]| {
            let mut b = ModelBuilder::new(9);
            b.input("x", &[5]).output("y", &[-1]);
            b.node("Slice", &["x"], &["y"], attrs);
            graph(&b, &[])
        };
        let g = sliced(&[Attr::Ints("starts", &[1]), Attr::Ints("ends", &[-1])]).unwrap();
        assert_eq!(shape_of(&g, "y"), [3]);
        assert!(matches!(&g.nodes[0].op, Op::View(v) if *v == view(1, &[1])));
        value_error(sliced(&[Attr::Ints("starts", &[1])]), "Slice_y");
        value_error(sliced(&[Attr::Ints("ends", &[1])]), "Slice_y");
    }

    #[test]
    fn transposes() {
        let transposed = |attrs: &[Attr]| viewed(&[2, 3, 4], "Transpose", &[], attrs);
        assert_eq!(
            transposed(&[]).unwrap(),
            (view(0, &[1, 4, 12]), vec![4, 3, 2])
        );
        assert_eq!(
            transposed(&[Attr::Ints("perm", &[0, 2, 1])]).unwrap(),
            (view(0, &[12, 1, 4]), vec![2, 4, 3])
        );
        for perm in [&[0, 0, 1][..], &[0, 1], &[0, 1, 3], &[0, 1, -1]] {
            let Err(Error::Value(message)) = transposed(&[Attr::Ints("perm", perm)]) else {
                panic!("{perm:?}")
            };
            assert!(message.contains("Transpose_y"), "{message}");
        }
    }

    /// A Split of x, of 7 values, into these outputs.
    fn split(
        opset: i64,
        sizes: Option<&[i64]>,
        outputs: &[&str],
        attrs: &[Attr],
    ) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[7]).output("a", &[-1]);
        let mut inputs = vec!["x"];
        if let Some(sizes) = sizes {
            b.ints("s", &[sizes.len() as i64], sizes);
            inputs.push("s");
        }
        b.node("Split", &inputs, outputs, attrs);
        graph(&b, &[])
    }

    #[test]
    fn splits() {
        let parts = |g: &Graph| -> Vec<(usize, i64)> {
            g.nodes
                .iter()
                .map(|n| {
                    let size = g.shape(n.outputs[0])[0];
                    match &n.op {
                        Op::View(v) => (size, v.offset),
                        _ => panic!("not a view"),
                    }
                })
                .collect()
        };
        let abc = ["a", "b", "c"];
        let g = split(11, None, &abc, &[Attr::Ints("split", &[2, 4, 1])]).unwrap();
        assert_eq!(parts(&g), [(2, 0), (4, 2), (1, 6)]);
        let g = split(13, Some(&[3, 4]), &["a", "b"], &[]).unwrap();
        assert_eq!(parts(&g), [(3, 0), (4, 3)]);
        let four = ["a", "b", "c", "d"];
        let g = split(18, None, &four, &[Attr::Int("num_outputs", 4)]).unwrap();
        assert_eq!(parts(&g), [(2, 0), (2, 2), (2, 4), (1, 6)]);
        // An omitted output leaves the numbers of the others as they are.
        let g = split(13, Some(&[3, 4]), &["", "a"], &[]).unwrap();
        assert_eq!(parts(&g), [(4, 3)]);
        value_error(split(13, None, &abc, &[]), "Split_a");
        value_error(split(13, Some(&[3, 3]), &["a", "b"], &[]), "Split_a");
        value_error(split(13, Some(&[8, -1]), &["a", "b"], &[]), "Split_a");
        value_error(split(13, Some(&[7]), &["a", "b"], &[]), "Split_a");
        value_error(
            split(13, Some(&[i64::MAX, i64::MAX, 9]), &abc, &[]),
            "Split_a",
        );
        value_error(
            split(18, None, &abc, &[Attr::Int("num_outputs", 2)]),
            "Split_a",
        );
        value_error(split(13, None, &["a"], &[Attr::Int("axis", 1)]), "Split_a");
        value_error(split(13, None, &[], &[]), "Split");
        value_error(split(13, None, &["", ""], &[]), "Split_");
        unsupported_error(split(13, Some(&[0, 7]), &["a", "b"], &[]), "Split_a");
        // 7 in 8 parts of 1 leaves the last with nothing.
        let eight = ["a", "b", "c", "d", "e", "f", "g", "h"];
        unsupported_error(split(18, None, &eight, &[]), "Split_a");
    }

    #[test]
    fn expands() {
        let expanded = |target: &[i64]| viewed(&[3, 1], "Expand", &[("t", target)], &[]);
        assert_eq!(
            expanded(&[2, 1, 6]).unwrap(),
            (view(0, &[0, 1, 0]), vec![2, 3, 6])
        );
        assert_eq!(expanded(&[3]).unwrap(), (view(0, &[1, 0]), vec![3, 3]));
        for target in [
            &[2, 2][..],
            &[-1, 3, 1],
            &[1 << 62, 3, 4],
            &[i64::MAX, 3, i64::MAX],
        ] {
            let Err(Error::Value(message)) = expanded(target) else {
                panic!("{target:?}")
            };
            assert!(message.contains("Expand_y"), "{message}");
        }
    }

    #[test]
    fn squeezes_and_unsqueezes() {
        let squeezed = |x: &[i64], axes: Option<&[i64]>| {
            let extra: Vec<(&str, &[i64])> = axes.map(|a| ("a", a)).into_iter().collect();
            viewed(x, "Squeeze", &extra, &[]).map(|(_, shape)| shape)
        };
        assert_eq!(squeezed(&[1, 3, 1, 4], None).unwrap(), [3, 4]);
        assert_eq!(squeezed(&[1, 3, 1, 4], Some(&[-2])).unwrap(), [1, 3, 4]);
        for axes in [&[1][..], &[4], &[0, -4], &[i64::MIN]] {
            let Err(Error::Value(message)) = squeezed(&[1, 3, 1, 4], Some(axes)) else {
                panic!("{axes:?}")
            };
            assert!(message.contains("Squeeze_y"), "{message}");
        }
        let unsqueezed = |axes: &[i64]| {
            viewed(&[3, 4, 5], "Unsqueeze", &[("a", axes)], &[]).map(|(_, shape)| shape)
        };
        assert_eq!(unsqueezed(&[2, 4, 5]).unwrap(), [3, 4, 1, 5, 1, 1]);
        assert_eq!(unsqueezed(&[-1, 0]).unwrap(), [1, 3, 4, 5, 1]);
        for axes in [&[0, 0][..], &[0, -5], &[4], &[i64::MAX]] {
            let Err(Error::Value(message)) = unsqueezed(axes) else {
                panic!("{axes:?}")
            };
            assert!(message.contains("Unsqueeze_y"), "{message}");
        }
    }

    #[test]
    fn whole_views_are_identities() {
        let identity = |x: &[i64], op: &str, extra: &[(&str, &[i64])], attrs: &[Attr]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", x).output("y", &[-1]);
            let mut inputs = vec!["x"];
            for (name, data) in extra {
                b.ints(name, &[data.len() as i64], data);
                inputs.push(name);
            }
            b.node(op, &inputs, &["y"], attrs);
            let g = graph(&b, &[]).unwrap();
            assert!(matches!(g.nodes[0].op, Op::Identity), "{op}");
            assert_eq!(g.nodes[0].inputs.len(), 1);
        };
        identity(
            &[2, 3],
            "Slice",
            &[("s", &[0, 0]), ("e", &[2, i64::MAX])],
            &[],
        );
        identity(
            &[2, 1, 3],
            "Transpose",
            &[],
            &[Attr::Ints("perm", &[1, 0, 2])],
        );
        identity(&[2, 3], "Expand", &[("t", &[2, 3])], &[]);
    }

    #[test]
    fn missing_inputs_of_the_view_operators_are_errors() {
        for (op, inputs) in [
            ("Transpose", &[][..]),
            ("Transpose", &[""]),
            ("Slice", &["x"]),
            ("Slice", &["x", "i"]),
            ("Slice", &["x", "", "i"]),
            ("Slice", &["x", "i", ""]),
            ("Slice", &["", "i", "i"]),
            ("Split", &[]),
            ("Split", &[""]),
            ("Expand", &["x"]),
            ("Expand", &["x", ""]),
            ("Expand", &["", "i"]),
            ("Squeeze", &[]),
            ("Squeeze", &[""]),
            ("Unsqueeze", &["x"]),
            ("Unsqueeze", &["x", ""]),
            ("Unsqueeze", &["", "i"]),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4])
                .output("y", &[-1])
                .ints("i", &[1], &[1]);
            b.node(op, inputs, &["y"], &[]);
            value_error(graph(&b, &[]), &format!("{op}_y"));
        }
    }

    #[test]
    fn numbers_that_are_not_constants_are_unsupported() {
        for (op, inputs) in [
            ("Slice", &["x", "z", "z"][..]),
            ("Expand", &["x", "z"]),
            ("Squeeze", &["x", "z"]),
            ("Unsqueeze", &["x", "z"]),
            ("Split", &["x", "z"]),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4]).input("z", &[1]).output("y", &[-1]);
            b.node(op, inputs, &["y"], &[]);
            unsupported_error(graph(&b, &[]), &format!("{op}_y"));
        }
    }

    #[test]
    fn views_of_constants() {
        let build = |op: &str, integers: bool| {
            let mut b = ModelBuilder::new(13);
            let element = if integers { proto::INT64 } else { proto::FLOAT };
            b.input("x", &[1])
                .output_of("y", element.into(), Some(&[-1]));
            if integers {
                b.ints("c", &[1, 3], &[1, 2, 3]);
            } else {
                b.floats("c", &[1, 3], &[1.0, 2.0, 3.0]);
            }
            b.node(op, &["c"], &["y"], &[]);
            graph(&b, &[])
        };
        // Computed here and then uploaded.
        for op in ["Transpose", "Squeeze", "Identity"] {
            assert!(build(op, false).unwrap().nodes.is_empty(), "{op}");
            assert!(build(op, true).unwrap().nodes.is_empty(), "{op}");
        }
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2]).output("y", &[1, 2]);
        b.ints("c", &[1, 3], &[1, 2, 3]);
        b.node("Squeeze", &["c"], &["s"], &[]);
        b.node("Relu", &["x"], &["y"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(shape_of(&g, "s"), [3]);
    }

    #[test]
    fn a_node_cannot_give_no_elements() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 1])
            .output("y", &[2, 0])
            .floats("none", &[0], &[]);
        b.node("Add", &["x", "none"], &["y"], &[]);
        unsupported_error(graph(&b, &[]), "Add_y");
    }

    #[test]
    fn an_expand_to_nothing_is_unsupported() {
        let expanded = |target: &[i64]| viewed(&[3, 1], "Expand", &[("t", target)], &[]);
        for target in [&[0, 3, 1][..], &[0]] {
            let Err(Error::Unsupported(message)) = expanded(target) else {
                panic!("{target:?}")
            };
            assert!(
                message.contains("Expand_y") && message.contains("no elements"),
                "{message}"
            );
        }
        let Err(Error::Value(message)) = expanded(&[0, -1, 1]) else {
            panic!("a negative dimension")
        };
        assert!(message.contains("Expand_y"), "{message}");
    }

    #[test]
    fn lists_of_numbers_are_one_dimensional() {
        let refused = |op: &str, inputs: &[&str], wrong: &str, dims: &[i64]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4]).output("y", &[-1]);
            let count = dims.iter().product::<i64>() as usize;
            for name in ["s", "e", "a", "p"] {
                if inputs.contains(&name) {
                    let dims = if name == wrong { dims } else { &[1] };
                    let count = if name == wrong { count } else { 1 };
                    b.ints(name, dims, &vec![1; count]);
                }
            }
            b.node(op, inputs, &["y"], &[]);
            value_error(graph(&b, &[]), &format!("{op}_y"));
        };
        let slice = ["x", "s", "e", "a", "p"];
        for dims in [&[][..], &[1, 1]] {
            for wrong in ["s", "e", "a", "p"] {
                refused("Slice", &slice, wrong, dims);
            }
            for op in ["Expand", "Reshape", "Squeeze", "Unsqueeze", "Split"] {
                refused(op, &["x", "s"], "s", dims);
            }
            refused("ConstantOfShape", &["s"], "s", dims);
        }
    }

    /// A MatMul of two inputs.
    fn matmul(a: &[i64], b: &[i64]) -> crate::Result<Graph> {
        let mut m = ModelBuilder::new(13);
        m.input("a", a).input("b", b).output("y", &[-1]);
        m.node("MatMul", &["a", "b"], &["y"], &[]);
        graph(&m, &[])
    }

    #[test]
    fn matmul_shapes() {
        for (a, b, y) in [
            (
                &[1i64, 2, 4, 3][..],
                &[1i64, 2, 3, 5][..],
                &[1usize, 2, 4, 5][..],
            ),
            (&[3, 1, 3, 4], &[1, 2, 4, 2], &[3, 2, 3, 2]),
            (&[4], &[2, 4, 1], &[2, 1]),
            (&[1, 2, 4, 3], &[3], &[1, 2, 4]),
            (&[3], &[3], &[]),
        ] {
            let g = matmul(a, b).unwrap();
            assert_eq!(shape_of(&g, "y"), y, "{a:?} x {b:?}");
            assert!(matches!(g.nodes[0].op, Op::MatMul));
        }
        for (a, b) in [
            // Inner sizes that differ, batches that do not broadcast, and rank 0.
            (&[2i64, 3][..], &[4i64, 2][..]),
            (&[3], &[4]),
            (&[2, 2, 3], &[3, 3, 2]),
            (&[], &[3]),
            (&[3], &[]),
        ] {
            value_error(matmul(a, b), "MatMul_y");
        }
    }

    #[test]
    fn a_matmul_takes_one_constant_but_not_two() {
        let of = |a: &str, b: &str| {
            let mut m = ModelBuilder::new(13);
            m.input("x", &[2, 2]).output("y", &[2, 2]);
            m.floats("c", &[2, 2], &[1.0; 4])
                .floats("d", &[2, 2], &[1.0; 4]);
            m.ints("i", &[2, 2], &[1; 4]);
            m.node("MatMul", &[a, b], &["y"], &[]);
            graph(&m, &[])
        };
        for (a, b) in [("x", "c"), ("c", "x")] {
            let g = of(a, b).unwrap();
            assert_eq!(g.nodes.len(), 1, "{a} x {b}");
            assert_eq!(shape_of(&g, "y"), [2, 2]);
        }
        unsupported_error(of("c", "d"), "MatMul_y");
        unsupported_error(of("c", "d"), "the constant \"c\" as data");
        unsupported_error(of("x", "i"), "the integer constant \"i\" as data");
    }

    #[test]
    fn softmax_mean_and_gemm_of_constants_are_refused() {
        for (op, attrs) in [
            ("Softmax", &[][..]),
            ("ReduceMean", &[]),
            ("Gemm", &[Attr::Int("transB", 1)]),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1]).output("y", &[-1]);
            b.floats("c", &[1, 3], &[1.0; 3])
                .floats("w", &[2, 3], &[1.0; 6]);
            let inputs = if op == "Gemm" {
                &["c", "w"][..]
            } else {
                &["c"]
            };
            b.node(op, inputs, &["y"], attrs);
            unsupported_error(graph(&b, &[]), &format!("{op}_y"));
            unsupported_error(graph(&b, &[]), "the constant \"c\" as data");
        }
    }

    #[test]
    fn an_einsum_of_no_elements_is_unsupported() {
        for (equation, inputs) in [("ij,jk->ik", &["a", "b"][..]), ("ij->", &["a"])] {
            let mut m = ModelBuilder::new(13);
            // A constant: a 0 in the shape of an input is a free dimension.
            m.floats("a", &[0, 2], &[])
                .input("b", &[2, 3])
                .output("y", &[-1]);
            m.node("Einsum", inputs, &["y"], &[Attr::Str("equation", equation)]);
            unsupported_error(graph(&m, &[]), "Einsum of a tensor with no elements");
        }
    }

    #[test]
    fn an_einsum_takes_one_constant_but_not_two() {
        let of = |a: &str, b: &str| {
            let mut m = ModelBuilder::new(13);
            m.input("x", &[2, 2]).output("y", &[2, 2]);
            m.floats("c", &[2, 2], &[1.0; 4])
                .floats("d", &[2, 2], &[1.0; 4]);
            let equation = [Attr::Str("equation", "ij,jk->ik")];
            m.node("Einsum", &[a, b], &["y"], &equation);
            graph(&m, &[])
        };
        for (a, b) in [("x", "c"), ("c", "x")] {
            let g = of(a, b).unwrap();
            assert!(matches!(g.nodes[0].op, Op::Product { .. }), "{a} x {b}");
        }
        unsupported_error(of("c", "d"), "Einsum_y");
        unsupported_error(of("c", "d"), "the constant \"c\" as data");
    }

    /// A ReduceMean of `x: [2, 3, 4]`. `list` is the second input, which opset 18 added.
    fn mean(opset: i64, list: Option<&[i64]>, attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[2, 3, 4]).output("y", &[-1]);
        let inputs = match list {
            Some(list) => {
                b.ints("a", &[list.len() as i64], list);
                &["x", "a"][..]
            }
            None => &["x"],
        };
        b.node("ReduceMean", inputs, &["y"], attrs);
        graph(&b, &[])
    }

    fn mean_of(g: &Graph) -> (&[usize], Vec<usize>) {
        let Op::Block {
            reduction: Reduction::Mean,
            axes,
        } = &g.nodes[0].op
        else {
            panic!("not a mean")
        };
        assert_eq!(g.nodes[0].inputs.len(), 1);
        (axes, shape_of(g, "y"))
    }

    #[test]
    fn mean_axes_from_the_attribute_and_from_the_input() {
        let attr = |axes: &'static [i64]| mean(13, None, &[Attr::Ints("axes", axes)]).unwrap();
        let input = |axes: &[i64]| mean(18, Some(axes), &[]).unwrap();
        for g in [attr(&[1]), input(&[1]), attr(&[-2]), input(&[-2])] {
            assert_eq!(mean_of(&g), (&[1][..], vec![2, 1, 4]));
        }
        // Two axes in any order, and no list at all for every one.
        assert_eq!(mean_of(&input(&[-1, 0])), (&[0, 2][..], vec![1, 3, 1]));
        for g in [
            mean(13, None, &[]).unwrap(),
            mean(18, None, &[]).unwrap(),
            input(&[]),
        ] {
            assert_eq!(mean_of(&g), (&[0, 1, 2][..], vec![1, 1, 1]));
        }
        let dropped = mean(18, Some(&[0, 2]), &[Attr::Int("keepdims", 0)]).unwrap();
        assert_eq!(mean_of(&dropped), (&[0, 2][..], vec![3]));
        let scalar = mean(13, None, &[Attr::Int("keepdims", 0)]).unwrap();
        assert_eq!(mean_of(&scalar).1, [0usize; 0]);
        for axes in [&[1, 1][..], &[1, -2], &[3], &[-4]] {
            value_error(mean(18, Some(axes), &[]), "ReduceMean_y");
            value_error(mean(13, None, &[Attr::Ints("axes", axes)]), "ReduceMean_y");
        }
    }

    #[test]
    fn a_mean_over_no_axes_is_an_identity_when_asked() {
        let noop = [Attr::Int("noop_with_empty_axes", 1)];
        for list in [None, Some(&[][..])] {
            let g = mean(18, list, &noop).unwrap();
            assert!(matches!(g.nodes[0].op, Op::Identity), "{list:?}");
            assert_eq!(g.nodes[0].inputs.len(), 1);
            assert_eq!(shape_of(&g, "y"), [2, 3, 4]);
        }
        // With axes it changes nothing.
        let g = mean(18, Some(&[1]), &noop).unwrap();
        assert_eq!(mean_of(&g).0, [1]);
        // Of a constant, that identity is folded like any other.
        let mut b = ModelBuilder::new(18);
        b.input("x", &[1]).output("y", &[2]);
        b.floats("c", &[2], &[1.0, 2.0]);
        b.node("ReduceMean", &["c"], &["y"], &noop);
        let g = graph(&b, &[]).unwrap();
        assert!(g.nodes.is_empty());
        assert_eq!(*constant(&g, "y"), Data::F32(vec![1.0, 2.0]));
    }

    #[test]
    fn a_where_reads_its_constant_condition_as_floats() {
        let of = |inputs: &[&str]| {
            let mut b = ModelBuilder::new(16);
            b.input("x", &[2, 1, 3])
                .output("y", &[-1])
                .output("z", &[-1]);
            b.bools("mask", &[2, 1], &[true, false]);
            b.floats("low", &[], &[f32::NEG_INFINITY]);
            b.ints("i", &[1], &[1]).bools("wide", &[4], &[true; 4]);
            b.node("Where", inputs, &["y"], &[]);
            b.node("Where", &["mask", "x", "x"], &["z"], &[]);
            graph(&b, &[])
        };
        let g = of(&["mask", "low", "x"]).unwrap();
        assert_eq!(shape_of(&g, "y"), [2, 2, 3]);
        let condition = g.nodes[0].inputs[0];
        assert_eq!(
            g.values[condition].data,
            Some(Data::F32(vec![1.0, 0.0])),
            "as floats"
        );
        assert_eq!(g.nodes[1].inputs[0], condition, "converted once");
        value_error(of(&["x", "x", "low"]), "not boolean");
        value_error(of(&["i", "x", "low"]), "not boolean");
        value_error(of(&["mask", "x", "i"]), "Where_y");
        value_error(of(&["wide", "x", "low"]), "broadcast");
    }

    /// Two nodes that read one constant: what the first makes of it does not excuse the second.
    fn read_twice(first: (&str, &[&str]), second: (&str, &[&str])) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(16);
        b.input("x", &[2, 1, 3])
            .output("y", &[-1])
            .output("z", &[-1]);
        b.bools("mask", &[2, 1], &[true, false]);
        b.ints("i", &[1], &[1]).floats("low", &[], &[0.0]);
        b.node(first.0, first.1, &["y"], &[]);
        b.node(second.0, second.1, &["z"], &[]);
        graph(&b, &[])
    }

    #[test]
    fn an_integer_exponent_is_still_not_a_condition() {
        let pow: (&str, &[&str]) = ("Pow", &["x", "i"]);
        let choice: (&str, &[&str]) = ("Where", &["i", "low", "x"]);
        value_error(read_twice(pow, choice), "not boolean");
        value_error(read_twice(choice, pow), "not boolean");
    }

    #[test]
    fn a_boolean_condition_is_still_not_an_exponent() {
        let choice: (&str, &[&str]) = ("Where", &["mask", "low", "x"]);
        let pow: (&str, &[&str]) = ("Pow", &["x", "mask"]);
        let other: (&str, &[&str]) = ("Relu", &["x"]);
        unsupported_error(read_twice(other, pow), "Pow_z");
        unsupported_error(read_twice(choice, pow), "Pow_z");
        unsupported_error(read_twice(pow, choice), "Pow_y");
    }

    #[test]
    fn the_other_reductions_take_the_same_axes() {
        for (op, expected) in [("ReduceMax", Reduction::Max), ("ReduceL2", Reduction::L2)] {
            for opset in [13, 18] {
                let mut b = ModelBuilder::new(opset);
                b.input("x", &[2, 3, 4]).output("y", &[-1]);
                b.ints("a", &[1], &[-2]);
                if opset < 18 {
                    b.node(op, &["x"], &["y"], &[Attr::Ints("axes", &[1])]);
                } else {
                    b.node(op, &["x", "a"], &["y"], &[]);
                }
                let g = graph(&b, &[]).unwrap();
                let Op::Block { reduction, axes } = &g.nodes[0].op else {
                    panic!("{op} {opset}")
                };
                assert_eq!((*reduction, &axes[..]), (expected, &[1][..]));
                assert_eq!(shape_of(&g, "y"), [2, 1, 4]);
            }
        }
        // Over no axes a maximum is the value, the other one is not.
        let none = |op: &str| {
            let mut b = ModelBuilder::new(18);
            b.input("x", &[2]).output("y", &[2]);
            b.node(op, &["x"], &["y"], &[Attr::Int("noop_with_empty_axes", 1)]);
            graph(&b, &[])
        };
        assert!(matches!(
            none("ReduceMax").unwrap().nodes[0].op,
            Op::Identity
        ));
        for op in ["ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSum"] {
            unsupported_error(none(op), &format!("{op} over no axes"));
        }
    }

    #[test]
    fn a_gather_of_evenly_spaced_indices_is_a_view() {
        let of = |axis: i64, dims: &[i64], at: &[i64]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[2, 10, 3]).output("y", &[-1]);
            b.ints("i", dims, at);
            b.node("Gather", &["x", "i"], &["y"], &[Attr::Int("axis", axis)]);
            graph(&b, &[])
        };
        let check = |g: crate::Result<Graph>, shape: &[usize], offset: i64, strides: &[i64]| {
            let g = g.unwrap();
            assert_eq!(shape_of(&g, "y"), shape);
            let Op::View(view) = &g.nodes[0].op else {
                panic!("not a view")
            };
            assert_eq!((view.offset, &view.strides[..]), (offset, strides));
            assert_eq!(g.nodes[0].inputs.len(), 1);
        };
        // One index takes its dimension away; a list of one does not.
        check(of(1, &[], &[-4]), &[2, 3], 18, &[30, 1]);
        check(of(1, &[1], &[6]), &[2, 1, 3], 18, &[30, 0, 1]);
        check(
            of(1, &[2, 2], &[9, 7, 5, 3]),
            &[2, 2, 2, 3],
            27,
            &[30, -12, -6, 1],
        );
        check(of(-1, &[2], &[1, 1]), &[2, 10, 2], 1, &[30, 3, 0]);
        let whole = of(0, &[2], &[0, 1]).unwrap();
        assert!(matches!(whole.nodes[0].op, Op::Identity));
        let uneven = of(1, &[3], &[0, 1, 3]).unwrap();
        assert!(matches!(uneven.nodes[0].op, Op::Pick { axis: 1 }));
        value_error(of(1, &[3], &[0, 1, 10]), "index 10");
        value_error(of(1, &[1], &[10]), "index 10");
        unsupported_error(of(1, &[0], &[]), "no elements");
    }

    #[test]
    fn a_pad_takes_its_numbers_from_attributes_or_inputs() {
        // `x` is [1, 4, 3]; "p" the pads, "v" the value, "a" the axes.
        let of = |opset: i64, inputs: &[&str], pads: &[i64], attrs: &[Attr]| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[1, 4, 3]).output("y", &[-1]);
            b.ints("p", &[pads.len() as i64], pads);
            b.floats("v", &[], &[2.5]).ints("a", &[2], &[-1, 1]);
            b.floats("low", &[], &[f32::NEG_INFINITY])
                .floats("two", &[2], &[0.0; 2]);
            b.node("Pad", inputs, &["y"], attrs);
            graph(&b, &[])
        };
        let check = |g: crate::Result<Graph>, shape: &[usize], fill: Fill, begins: &[usize]| {
            let g = g.unwrap();
            assert_eq!(shape_of(&g, "y"), shape);
            let Op::Padded {
                fill: found,
                begins: at,
            } = &g.nodes[0].op
            else {
                panic!("not padded")
            };
            assert_eq!((*found, &at[..]), (fill, begins));
            assert_eq!(g.nodes[0].inputs.len(), 1);
        };
        let pads = [0i64, 1, 0, 0, 2, 5];
        let old = [Attr::Ints("pads", &pads), Attr::Float("value", 1.5)];
        check(
            of(7, &["x"], &[], &old),
            &[1, 7, 8],
            Fill::Value(1.5),
            &[0, 1, 0],
        );
        check(
            of(13, &["x", "p"], &pads, &[]),
            &[1, 7, 8],
            Fill::Value(0.0),
            &[0, 1, 0],
        );
        check(
            of(13, &["x", "p", "v"], &pads, &[]),
            &[1, 7, 8],
            Fill::Value(2.5),
            &[0, 1, 0],
        );
        let reflect = [Attr::Str("mode", "reflect")];
        let by_axes = of(18, &["x", "p", "", "a"], &[2, 3, 0, 1], &reflect);
        check(by_axes, &[1, 8, 5], Fill::Reflect, &[0, 3, 2]);
        let edge = [Attr::Str("mode", "edge")];
        check(
            of(13, &["x", "p"], &pads, &edge),
            &[1, 7, 8],
            Fill::Edge,
            &[0, 1, 0],
        );
        // What fills nothing is not looked at.
        for inputs in [&["x", "p"][..], &["x", "p", "low"], &["x", "p", "x"]] {
            let none = of(13, inputs, &[0; 6], &[]).unwrap();
            assert!(matches!(none.nodes[0].op, Op::Identity), "{inputs:?}");
        }
        let low = [
            Attr::Ints("pads", &pads),
            Attr::Float("value", f32::NEG_INFINITY),
        ];
        unsupported_error(of(10, &["x"], &[], &low), "Pad with -inf");

        value_error(of(13, &["x", "p"], &[1; 5], &[]), "5 pads for 3 axes");
        value_error(of(13, &["x"], &[], &[]), "no pads");
        value_error(of(7, &["x"], &[], &[]), "no pads");
        unsupported_error(of(13, &["x", "x"], &[], &[]), "pads that are not");
        unsupported_error(of(13, &["x", "p"], &[0, -1, 0, 0, 0, 0], &[]), "Pad by -1");
        unsupported_error(
            of(13, &["x", "p"], &[0, 4, 0, 0, 0, 0], &reflect),
            "Pad reflecting 4",
        );
        unsupported_error(of(13, &["x", "p", "low"], &pads, &[]), "Pad with -inf");
        unsupported_error(
            of(13, &["x", "p", "x"], &pads, &[]),
            "a value the model computes",
        );
        value_error(of(13, &["x", "p", "two"], &pads, &[]), "not one float");
        value_error(of(13, &["x", "p"], &[i64::MAX; 6], &[]), "Pad_y");
        unsupported_error(
            of(19, &["x", "p"], &pads, &[Attr::Str("mode", "wrap")]),
            "mode wrap",
        );
        value_error(
            of(13, &["x", "p"], &pads, &[Attr::Str("mode", "wrap")]),
            "unknown mode",
        );
    }

    /// `If(c)` of `x: [1, 4]`: [4] with a Squeeze whose axis is a constant of the branch, or x.
    fn conditional(condition: &str, change: impl Fn(&mut ModelBuilder)) -> crate::Result<Graph> {
        let mut then_branch = ModelBuilder::new(13);
        then_branch.output("out", &[4]).ints("axis", &[1], &[0]);
        then_branch.node("Relu", &["x"], &["r"], &[]);
        then_branch.node("Squeeze", &["r", "axis"], &["out"], &[]);
        // The same names as the other's: neither sees the other.
        let mut else_branch = ModelBuilder::new(13);
        else_branch.output("out", &[1, 4]);
        else_branch.node("Identity", &["x"], &["out"], &[]);
        change(&mut else_branch);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[-1]);
        b.ints("s", &[1], &[1]).ints("one", &[1], &[1]);
        b.bools("no", &[], &[false]).bools("two", &[2], &[true; 2]);
        b.node("Equal", &["s", "one"], &["yes"], &[]);
        let branches = [
            Attr::Typed(5, &Attr::Graph("then_branch", &then_branch)),
            Attr::Graph("else_branch", &else_branch),
        ];
        b.node("If", &[condition], &["v"], &branches);
        b.node("Tanh", &["v"], &["y"], &[]);
        graph(&b, &[])
    }

    #[test]
    fn an_if_of_a_constant_is_the_branch_it_takes() {
        let g = conditional("yes", |_| {}).unwrap();
        assert_eq!(shape_of(&g, "y"), [4]);
        assert_eq!(g.nodes.len(), 4, "Relu, two that move nothing, Tanh");
        assert!(matches!(g.nodes[0].op, Op::Unary(_)));
        let g = conditional("no", |_| {}).unwrap();
        assert_eq!(shape_of(&g, "y"), [1, 4]);
        assert_eq!(g.nodes.len(), 3);

        unsupported_error(conditional("x", |_| {}), "a condition the model computes");
        value_error(conditional("two", |_| {}), "not one boolean");
        value_error(conditional("one", |_| {}), "not one boolean");
        value_error(conditional("", |_| {}), "no condition");
        value_error(conditional("nothing", |_| {}), "the condition has no shape");
        let more = |b: &mut ModelBuilder| {
            b.output("more", &[1]);
        };
        value_error(
            conditional("yes", more),
            "else_branch has 2 outputs, the node 1",
        );
        let nested = |b: &mut ModelBuilder| {
            b.node("If", &["no"], &["z"], &[]);
        };
        unsupported_error(conditional("yes", nested), "an If inside else_branch");
        // Also one with graphs of its own, which a Runner runs, in the branch that is not taken.
        let whole = |b: &mut ModelBuilder| {
            let mut inner = ModelBuilder::new(13);
            inner.output("deep", &[1, 4]);
            inner.node("Relu", &["x"], &["deep"], &[]);
            let graphs = [
                Attr::Graph("then_branch", &inner),
                Attr::Graph("else_branch", &inner),
            ];
            b.node("If", &["no"], &["z"], &graphs);
        };
        let refused = "ONNX node \"If_v\": an If inside else_branch";
        unsupported_error(conditional("yes", whole), refused);
        let unknown = |b: &mut ModelBuilder| {
            b.node("Det", &["x"], &["z"], &[]);
        };
        unsupported_error(conditional("yes", unknown), "nodes Det_z");
        let twice = |b: &mut ModelBuilder| {
            b.node("Relu", &["x"], &["out"], &[]);
        };
        value_error(conditional("yes", twice), "already an input");
        let shadow = |b: &mut ModelBuilder| {
            b.node("Relu", &["x"], &["one"], &[]);
        };
        value_error(conditional("yes", shadow), "the graph around it");
        // What a branch names is not there after it.
        let mut b = ModelBuilder::new(13);
        let mut branch = ModelBuilder::new(13);
        branch
            .output("out", &[1])
            .node("Relu", &["x"], &["out"], &[]);
        b.input("x", &[1])
            .output("y", &[1])
            .bools("yes", &[], &[true]);
        let both = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        b.node("If", &["yes"], &["v"], &both);
        b.node("Relu", &["out"], &["y"], &[]);
        value_error(graph(&b, &[]), "has no shape");
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1])
            .output("y", &[1])
            .bools("yes", &[], &[true]);
        b.node("If", &["yes"], &["y"], &both[..1]);
        value_error(graph(&b, &[]), "no else_branch");
    }

    #[test]
    fn the_outputs_of_an_if_are_those_of_its_branch_in_order() {
        let mut branch = ModelBuilder::new(13);
        branch.output("p", &[1, 4]).output("q", &[1, 3]);
        branch.node("Relu", &["x"], &["p"], &[]);
        branch.node("Relu", &["z"], &["q"], &[]);
        let branches = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let inputs = |b: &mut ModelBuilder| {
            b.input("x", &[1, 4]).input("z", &[1, 3]);
            b.bools("yes", &[], &[true]);
        };
        let mut b = ModelBuilder::new(13);
        inputs(&mut b);
        b.output("y", &[1, 4]).output("t", &[1, 3]);
        b.node("If", &["yes"], &["v", "w"], &branches);
        b.node("Tanh", &["v"], &["y"], &[]);
        b.node("Tanh", &["w"], &["t"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert_eq!(shape_of(&g, "y"), [1, 4]);
        assert_eq!(shape_of(&g, "t"), [1, 3]);
        assert_eq!(g.nodes.len(), 6);

        let mut b = ModelBuilder::new(13);
        inputs(&mut b);
        b.output("y", &[1, 4]);
        b.node("If", &["yes"], &["v", ""], &branches);
        b.node("Tanh", &["v"], &["y"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert_eq!(shape_of(&g, "y"), [1, 4]);
        assert_eq!(g.nodes.len(), 4, "two Relu, one that moves nothing, Tanh");
    }

    #[test]
    fn a_branch_may_hold_a_constant_node() {
        let mut branch = ModelBuilder::new(13);
        branch.output("out", &[4]);
        branch.constant("axis", &[1], 7, &0i64.to_le_bytes());
        branch.node("Squeeze", &["x", "axis"], &["out"], &[]);
        let branches = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[4]);
        b.bools("yes", &[], &[true]);
        b.node("If", &["yes"], &["v"], &branches);
        b.node("Tanh", &["v"], &["y"], &[]);
        assert_eq!(shape_of(&graph(&b, &[]).unwrap(), "y"), [4]);
    }

    #[test]
    fn softmax_takes_any_axis_and_shape() {
        let softmax = |opset: i64, x: &[i64], attrs: &[Attr]| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", x).output("y", x);
            b.node("Softmax", &["x"], &["y"], attrs);
            graph(&b, &[])
        };
        for opset in [11, 13] {
            for axis in [-4, 0, 1, 3] {
                let g = softmax(opset, &[2, 16, 4, 9], &[Attr::Int("axis", axis)]).unwrap();
                assert_eq!(shape_of(&g, "y"), [2, 16, 4, 9]);
            }
            for axis in [-5, 4] {
                value_error(
                    softmax(opset, &[2, 16, 4, 9], &[Attr::Int("axis", axis)]),
                    "Softmax_y",
                );
            }
        }
        // The default is axis 1 before opset 13, which a vector does not have.
        value_error(softmax(11, &[5], &[]), "Softmax_y");
        softmax(13, &[5], &[]).unwrap();
        // Before opset 13 a LogSoftmax too takes all from axis 1 on as one line.
        let mut b = ModelBuilder::new(11);
        b.input("x", &[2, 3, 4]).output("y", &[2, 3, 4]);
        b.node("LogSoftmax", &["x"], &["y"], &[]);
        let g = graph(&b, &[]).unwrap();
        assert!(matches!(
            g.nodes[0].op,
            Op::Softmax {
                axis: 1,
                to_end: true,
                log: true
            }
        ));
    }

    /// A Resize of x [1, 2, 3, 5] with these inputs after it: "" is an omitted one, "s" the
    /// scales, "z" the sizes, "r" an empty roi.
    fn resized(
        inputs: &[&str],
        scales: &[f32],
        sizes: &[i64],
        attrs: &[Attr],
    ) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(19);
        b.input("x", &[1, 2, 3, 5]).output_of("y", 1, None);
        b.floats("r", &[0], &[]);
        b.floats("s", &[scales.len() as i64], scales);
        b.ints("z", &[sizes.len() as i64], sizes);
        let mut all = vec!["x"];
        all.extend(inputs);
        b.node("Resize", &all, &["y"], attrs);
        graph(&b, &[])
    }

    #[test]
    fn a_resize_takes_its_size_from_scales_or_sizes() {
        let check = |graph: Graph, shape: [usize; 4]| {
            assert_eq!(shape_of(&graph, "y"), shape);
            let [node] = &graph.nodes[..] else { panic!() };
            assert_eq!(node.inputs.len(), 1);
            let Op::Sample { rows, columns, .. } = &node.op else {
                panic!()
            };
            assert_eq!((rows.low.len(), columns.low.len()), (shape[2], shape[3]));
        };
        let twice = [1.0, 1.0, 2.0, 2.0];
        for inputs in [&["r", "s"][..], &["", "s"], &["r", "s", ""]] {
            check(resized(inputs, &twice, &[], &[]).unwrap(), [1, 2, 6, 10]);
        }
        // Cut, not rounded.
        check(
            resized(&["", "s"], &[1.0, 1.0, 1.5, 1.5], &[], &[]).unwrap(),
            [1, 2, 4, 7],
        );
        let sizes = [1, 2, 7, 2];
        for inputs in [&["", "", "z"][..], &["r", "r", "z"]] {
            check(resized(inputs, &[], &sizes, &[]).unwrap(), [1, 2, 7, 2]);
        }
        // An empty tensor of scales or sizes is one not given.
        check(
            resized(&["r", "s", "z"], &twice, &[], &[]).unwrap(),
            [1, 2, 6, 10],
        );
        // With axes, the numbers are for those axes and the others keep their size.
        let axes = [Attr::Ints("axes", &[3, 2])];
        check(
            resized(&["", "s"], &[2.0, 3.0], &[], &axes).unwrap(),
            [1, 2, 9, 10],
        );
        let axes = [Attr::Ints("axes", &[-1])];
        check(
            resized(&["", "", "z"], &[], &[4], &axes).unwrap(),
            [1, 2, 3, 4],
        );
    }

    #[test]
    fn a_resize_that_changes_nothing_is_an_identity() {
        for attr in [
            Attr::Str("mode", "linear"),
            Attr::Str("mode", "nearest"),
            Attr::Str("coordinate_transformation_mode", "align_corners"),
        ] {
            let graph = resized(&["", "s"], &[1.0; 4], &[], &[attr]).unwrap();
            assert!(matches!(graph.nodes[0].op, Op::Identity));
            assert_eq!(graph.nodes[0].inputs.len(), 1);
            assert_eq!(shape_of(&graph, "y"), [1, 2, 3, 5]);
        }
        // The same size, by a scale that is not 1: 3 x 1.1 is cut to 3 and reads elsewhere.
        let attr = Attr::Str("mode", "linear");
        let graph = resized(&["", "s"], &[1.0, 1.0, 1.1, 1.0], &[], &[attr]).unwrap();
        assert_eq!(shape_of(&graph, "y"), [1, 2, 3, 5]);
        assert!(matches!(graph.nodes[0].op, Op::Sample { linear: true, .. }));
    }

    #[test]
    fn a_resize_without_one_clear_size_is_an_error() {
        let twice = [1.0, 1.0, 2.0, 2.0];
        let sizes = [1, 2, 6, 10];
        let bad = |result, what: &str| value_error(result, what);
        bad(
            resized(&["", "s", "z"], &twice, &sizes, &[]),
            "both scales and sizes",
        );
        for inputs in [&[][..], &["r"], &["", "s", "z"]] {
            bad(resized(inputs, &[], &[], &[]), "neither scales nor sizes");
        }
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-30, 1e30] {
            let scales = [1.0, 1.0, scale, 1.0];
            bad(resized(&["", "s"], &scales, &[], &[]), "Resize_y");
        }
        for size in [0, -1, 1 << 24, i64::MAX] {
            bad(resized(&["", "", "z"], &[], &[1, 2, size, 5], &[]), "size");
        }
        bad(
            resized(&["", "s"], &[2.0, 2.0], &[], &[]),
            "2 scales for 4 axes",
        );
        bad(
            resized(&["", "", "z"], &[], &[2], &[]),
            "1 sizes for 4 axes",
        );
        for axes in [&[2, 2][..], &[4, 2], &[-5, 2]] {
            let axes = [Attr::Ints("axes", axes)];
            bad(resized(&["", "s"], &[2.0, 2.0], &[], &axes), "axis");
        }
        // Scales that are integers, sizes that are floats.
        bad(resized(&["", "z"], &[], &sizes, &[]), "not floats");
        unsupported_error(
            resized(&["", "", "s"], &twice, &[], &[]),
            "not constant integers",
        );
    }

    #[test]
    fn what_a_resize_cannot_change_is_unsupported() {
        for (scales, axis) in [([2.0, 1.0, 1.0, 1.0], 0), ([1.0, 0.5, 1.0, 1.0], 1)] {
            unsupported_error(
                resized(&["", "s"], &scales, &[], &[]),
                &format!("axis {axis}"),
            );
        }
        for sizes in [[2, 2, 3, 5], [1, 4, 3, 5]] {
            unsupported_error(resized(&["", "", "z"], &[], &sizes, &[]), "Resize_y");
        }
        // A scale of 1.4 leaves the 2 channels 2: it is still not 1.
        unsupported_error(
            resized(&["", "s"], &[1.0, 1.4, 1.0, 1.0], &[], &[]),
            "axis 1",
        );
        let of = |dims: &[i64]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", dims).output_of("y", 1, None);
            b.floats("s", &[dims.len() as i64], &vec![1.0; dims.len()]);
            b.node("Resize", &["x", "", "s"], &["y"], &[]);
            graph(&b, &[])
        };
        unsupported_error(of(&[1, 3, 4]), "4D");
        unsupported_error(of(&[1, 1, 3, 4, 4]), "4D");
    }

    #[test]
    fn the_scales_of_a_resize_must_be_constants() {
        let of = |x_is_constant: bool| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 1, 2, 2])
                .input("s", &[4])
                .output_of("y", 1, None);
            if x_is_constant {
                b.floats("c", &[1, 1, 2, 2], &[0.0; 4]);
                b.floats("t", &[4], &[1.0, 1.0, 2.0, 2.0]);
                b.node("Resize", &["c", "", "t"], &["y"], &[]);
            } else {
                b.node("Resize", &["x", "", "s"], &["y"], &[]);
            }
            graph(&b, &[])
        };
        unsupported_error(of(false), "scales that are not constant");
        unsupported_error(of(true), "Resize of the constant \"c\"");
    }

    #[test]
    fn a_resize_reads_scales_and_sizes_the_model_computes_beforehand() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2, 3, 5])
            .output_of("y", 1, None)
            .output_of("z", 1, None);
        b.floats("one", &[2], &[1.0, 1.0])
            .floats("two", &[2], &[2.0, 2.0]);
        b.node("Concat", &["one", "two"], &["s"], &[Attr::Int("axis", 0)]);
        b.node("Resize", &["x", "", "s"], &["y"], &[]);
        b.node("Shape", &["y"], &["n"], &[]);
        b.node("Resize", &["x", "", "", "n"], &["z"], &[]);
        let graph = graph(&b, &[]).unwrap();
        assert_eq!(shape_of(&graph, "y"), [1, 2, 6, 10]);
        assert_eq!(shape_of(&graph, "z"), [1, 2, 6, 10]);
    }

    #[test]
    fn the_tables_of_resizes_count_as_values_made_on_the_cpu() {
        // Each node's tables hold 2^18 + 1 positions: the sixteenth passes 2^22.
        let of = |nodes: usize| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 1, 1, 1]);
            b.ints("z", &[4], &[1, 1, 1, 1 << 18]);
            for index in 0..nodes {
                let name = format!("y{index}");
                b.output_of(&name, 1, None);
                b.node("Resize", &["x", "", "", "z"], &[&name], &[]);
            }
            graph(&b, &[])
        };
        assert!(of(15).is_ok());
        unsupported_error(of(16), "computed on the CPU");
    }

    #[test]
    fn a_split_of_very_many_parts_is_not_quadratic() {
        const PARTS: usize = 50000;
        let outputs: Vec<String> = (0..PARTS).map(|i| format!("o{i}")).collect();
        let outputs: Vec<&str> = outputs.iter().map(String::as_str).collect();
        let sizes: Vec<i64> = (0..PARTS as i64).map(|i| 1 + i % 2).collect();
        let total = sizes.iter().sum();
        for opset in [11, 13] {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[total]).output("o0", &[-1]);
            if opset == 11 {
                b.node("Split", &["x"], &outputs, &[Attr::Ints("split", &sizes)]);
            } else {
                b.ints("s", &[PARTS as i64], &sizes);
                b.node("Split", &["x", "s"], &outputs, &[]);
            }
            let start = std::time::Instant::now();
            let g = graph(&b, &[]).unwrap();
            // Well under a second; adding the sizes up for each part takes most of a minute.
            assert!(start.elapsed().as_secs() < 15, "{:?}", start.elapsed());
            let last = g.nodes.last().unwrap();
            assert!(matches!(&last.op, Op::View(v) if v.offset == total - 2));
            assert_eq!(g.shape(last.outputs[0]), [2]);
        }
    }

    #[test]
    fn two_splits_do_not_share_their_parts() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[6]).input("z", &[6]).output("a", &[-1]);
        b.ints("s", &[2], &[1, 5]).ints("t", &[2], &[4, 2]);
        b.node("Split", &["x", "s"], &["a", "b"], &[]);
        b.node("Split", &["z", "t"], &["c", "d"], &[]);
        b.node("Split", &["z"], &["e", "f"], &[]);
        let g = graph(&b, &[]).unwrap();
        let sizes = ["a", "b", "c", "d", "e", "f"].map(|name| shape_of(&g, name)[0]);
        assert_eq!(sizes, [1, 5, 4, 2, 3, 3]);
    }

    #[test]
    fn a_tensor_of_very_many_dimensions_is_unsupported() {
        let refused = |result: crate::Result<Graph>, part: &str| match result {
            Err(Error::Unsupported(message)) => assert!(message.contains(part), "{message}"),
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted, expected an error about {part}"),
        };
        let relu = |rank: usize| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &vec![1; rank]).output("y", &[1]);
            b.node("Relu", &["x"], &["y"], &[]);
            graph(&b, &[])
        };
        assert_eq!(shape_of(&relu(32).unwrap(), "y").len(), 32);
        refused(relu(33), "\"x\": 33 dimensions");

        // Computed from a constant.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        b.ints("shape", &[33], &[1; 33]);
        b.node("Reshape", &["x", "shape"], &["y"], &[]);
        refused(graph(&b, &[]), "\"Reshape_y\": 33 dimensions");

        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        b.floats("c", &[1; 33], &[1.0]);
        b.node("Add", &["x", "c"], &["y"], &[]);
        refused(graph(&b, &[]), "\"c\": 33 dimensions");
    }

    #[test]
    fn parts_with_no_elements_cost_a_concat_nothing() {
        const RUNS: usize = 1 << 20;
        let values: Vec<f32> = (0..RUNS).map(|i| i as f32).collect();
        let concat = |parts: &[&str]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1]).output("z", &[1]);
            b.floats("c", &[RUNS as i64, 1], &values);
            b.floats("e", &[RUNS as i64, 0], &[]);
            b.node("Concat", parts, &["y"], &[Attr::Int("axis", 1)]);
            b.node("Relu", &["x"], &["z"], &[]);
            graph(&b, &[])
        };
        // By the runs times the parts this would be 10^11 steps, and the test would not end.
        let mut parts = vec!["e"; 100_000];
        parts[50_000] = "c";
        let g = concat(&parts).unwrap();
        assert_eq!(shape_of(&g, "y"), [RUNS, 1]);
        assert!(matches!(constant(&g, "y"), Data::F32(data) if *data == values));
        let g = concat(&["e", "e"]).unwrap();
        assert_eq!(shape_of(&g, "y"), [RUNS, 0]);
        assert!(matches!(constant(&g, "y"), Data::F32(data) if data.is_empty()));
    }

    #[test]
    fn the_tables_of_every_resize_are_counted() {
        // Each makes tables of 2^20 + 1 positions, and changes nothing.
        let chain = |length: usize| {
            let mut b = ModelBuilder::new(13);
            b.input("x0", &[1, 1, 1 << 20, 1]).output_of("y", 1, None);
            b.floats("s", &[4], &[1.0; 4]);
            for i in 0..length {
                let next = if i + 1 == length {
                    "y".to_string()
                } else {
                    format!("x{}", i + 1)
                };
                b.node("Resize", &[&format!("x{i}"), "", "s"], &[&next], &[]);
            }
            graph(&b, &[])
        };
        assert!(chain(3).is_ok());
        unsupported_error(chain(4), "values computed on the CPU");
    }

    #[test]
    fn the_indices_of_a_gather_of_nothing_are_counted() {
        const INDICES: usize = 1 << 20;
        let gathers = |count: usize| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1]).output("y", &[1]);
            b.floats("d", &[5, 0], &[]);
            b.ints("i", &[INDICES as i64], &vec![0; INDICES]);
            for node in 0..count {
                let out = format!("g{node}");
                b.node("Gather", &["d", "i"], &[&out], &[Attr::Int("axis", 0)]);
            }
            b.node("Relu", &["x"], &["y"], &[]);
            graph(&b, &[])
        };
        assert_eq!(shape_of(&gathers(4).unwrap(), "g3"), [INDICES, 0]);
        unsupported_error(gathers(5), "values computed on the CPU");
    }

    /// The model of one node on the integer inputs `i` and `j`, the floats `x` and what `more`
    /// adds. The file leaves out the type of its output.
    fn mixed(
        op: &str,
        inputs: &[&str],
        attrs: &[Attr],
        more: impl Fn(&mut ModelBuilder),
    ) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3])
            .input_of("i", 7, Some(&[2, 3]))
            .input_of("j", 6, Some(&[3]))
            .output_of("y", 0, None);
        more(&mut b);
        b.node(op, inputs, &["y"], attrs);
        graph(&b, &[])
    }

    fn element(result: crate::Result<Graph>) -> Element {
        let graph = result.unwrap();
        graph.element(graph.outputs[0]).unwrap()
    }

    #[test]
    fn integers_go_through_the_nodes_that_take_them() {
        let same = |op: &str, inputs: &[&str]| element(mixed(op, inputs, &[], |_| ()));
        for op in ["Add", "Sub", "Mul", "Div", "Max", "Min", "Mod"] {
            assert_eq!(same(op, &["i", "j"]), Element::I32, "{op}");
        }
        assert_eq!(same("Transpose", &["i"]), Element::I32);
        assert_eq!(same("Identity", &["i"]), Element::I32);
        assert_eq!(same("Gather", &["x", "i"]), Element::F32);
        assert_eq!(same("Gather", &["i", "j"]), Element::I32);
        // The shape alone, which is a constant.
        assert_eq!(same("Shape", &["i"]), Element::I32);
        let axis = [Attr::Int("axis", 0)];
        let joined = mixed("Concat", &["i", "i"], &axis, |_| ());
        assert_eq!(element(joined), Element::I32);
        let chosen = mixed("Where", &["mask", "i", "j"], &[], |b| {
            b.bools("mask", &[2, 1], &[true, false]);
        });
        assert_eq!(element(chosen), Element::I32);
        let to = |to: i64, from: &str| mixed("Cast", &[from], &[Attr::Int("to", to)], |_| ());
        assert_eq!(element(to(1, "i")), Element::F32);
        assert_eq!(element(to(7, "x")), Element::I32);
        // Both are 32 bits here.
        assert!(matches!(to(6, "i").unwrap().nodes[0].op, Op::Identity));
        // A session has no output of booleans, but what it computes in between may be.
        unsupported_error(to(10, "i"), "Cast to float16");
        let between = |op: &str, inputs: &[&str]| {
            element(mixed("Cast", &["m"], &[Attr::Int("to", 1)], |b| {
                b.node(op, inputs, &["m"], &[]);
            }))
        };
        for op in ["Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal"] {
            assert_eq!(between(op, &["i", "j"]), Element::F32, "{op}");
        }
    }

    #[test]
    fn integers_where_only_floats_are_taken() {
        let of = |op: &str, inputs: &[&str]| mixed(op, inputs, &[], |_| ());
        for op in ["Relu", "Softmax", "ReduceMean"] {
            unsupported_error(of(op, &["i"]), &format!("{op}_y"));
        }
        unsupported_error(of("MatMul", &["i", "j"]), "the integers \"i\" as data");
        unsupported_error(of("Pow", &["i", "j"]), "Pow of integers");
        unsupported_error(of("Pow", &["x", "j"]), "Pow of integers");
        value_error(of("Add", &["x", "j"]), "floats with integers");
        value_error(of("Add", &["i", "x"]), "floats with integers");
        value_error(
            mixed("Concat", &["x", "i"], &[Attr::Int("axis", 0)], |_| ()),
            "floats with",
        );
        value_error(of("Gather", &["x", "x"]), "indices");
        assert_eq!(element(of("Mod", &["x", "x"])), Element::F32);
        let whole = mixed("Mod", &["x", "x"], &[Attr::Int("fmod", 1)], |_| ());
        assert_eq!(element(whole), Element::F32);
    }

    #[test]
    fn an_einsum_of_integers_only_moves_them() {
        let of = |inputs: &[&str], equation: &str| {
            mixed("Einsum", inputs, &[Attr::Str("equation", equation)], |_| ())
        };
        let turned = of(&["i"], "ab->ba").unwrap();
        assert!(matches!(turned.nodes[0].op, Op::View(_)));
        assert_eq!(element(Ok(turned)), Element::I32);
        unsupported_error(of(&["i", "j"], "ab,b->a"), "the integers \"i\" as data");
        unsupported_error(of(&["i"], "ab->a"), "the integers \"i\" as data");
    }

    #[test]
    fn integer_constants_must_fit_32_bits() {
        let add = |value: i64| {
            mixed("Add", &["i", "c"], &[], |b| {
                b.ints("c", &[1], &[value]);
            })
        };
        assert_eq!(element(add(i64::from(i32::MIN))), Element::I32);
        assert_eq!(element(add(i64::from(i32::MAX))), Element::I32);
        unsupported_error(add(i64::from(i32::MAX) + 1), "more than 32 bits");
        // As an output too. In between, on the CPU, they have all their bits.
        let output = |value: i64| {
            mixed("Div", &["c", "d"], &[], |b| {
                b.ints("c", &[1], &[value]).ints("d", &[1], &[4]);
            })
        };
        assert_eq!(element(output(1 << 32)), Element::I32);
        unsupported_error(
            output(1 << 40),
            "output \"y\" has integers of more than 32 bits",
        );
    }

    #[test]
    fn an_output_has_the_type_the_file_says() {
        let of = |element: i64| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[2, 3]).output_of("y", element, None);
            b.node("Shape", &["x"], &["y"], &[]);
            graph(&b, &[])
        };
        assert_eq!(element(of(7)), Element::I32);
        assert_eq!(element(of(0)), Element::I32);
        value_error(of(1), "element type");
    }

    #[test]
    fn a_gather_of_no_values_by_computed_indices() {
        let mut b = ModelBuilder::new(13);
        b.input_of("i", 7, Some(&[2])).output("y", &[-1]);
        b.floats("none", &[0, 3], &[]);
        b.node("Gather", &["none", "i"], &["y"], &[]);
        value_error(graph(&b, &[]), "Gather along an axis of size 0");
    }

    #[test]
    fn a_mod_of_constants() {
        let of = |fmod: i64| {
            let g = mixed("Mod", &["a", "b"], &[Attr::Int("fmod", fmod)], |b| {
                b.ints("a", &[4], &[7, -7, 7, -7])
                    .ints("b", &[4], &[3, 3, -3, -3]);
            });
            constant(&g.unwrap(), "y").clone()
        };
        assert_eq!(of(0), Data::I64(vec![1, 2, -2, -1]));
        assert_eq!(of(1), Data::I64(vec![1, -1, 1, -1]));
        value_error(
            mixed("Mod", &["i", "i"], &[Attr::Int("fmod", 2)], |_| ()),
            "fmod is 2",
        );
        let by_zero = mixed("Mod", &["a", "b"], &[], |b| {
            b.ints("a", &[1], &[1]).ints("b", &[1], &[0]);
        });
        value_error(by_zero, "Mod_y");
        for fmod in [0, 1] {
            let least = mixed("Mod", &["a", "b"], &[Attr::Int("fmod", fmod)], |b| {
                b.ints("a", &[1], &[i64::MIN]).ints("b", &[1], &[-1]);
            });
            assert_eq!(constant(&least.unwrap(), "y"), &Data::I64(vec![0]));
            let floats = mixed("Mod", &["a", "b"], &[Attr::Int("fmod", fmod)], |b| {
                b.floats("a", &[2], &[1e8, -5.0])
                    .floats("b", &[2], &[3.0, 3.0]);
            });
            let second = if fmod == 0 { 1.0 } else { -2.0 };
            let expected = Data::F32(vec![1.0, second]);
            assert_eq!(constant(&floats.unwrap(), "y"), &expected);
        }
    }
}
