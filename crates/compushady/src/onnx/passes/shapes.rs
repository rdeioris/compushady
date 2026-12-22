//! Fixes the input shapes, then walks the nodes in file order (ONNX files are sorted) giving
//! each output its shape. Integer shape arithmetic is evaluated here and its nodes dropped.

use std::collections::HashMap;

use crate::onnx::Dim;
use crate::onnx::graph::{Arithmetic, Data, Graph, Node, Op, Pool, Unary, Value, ValueId};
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

fn image(node: &Node, shape: &[usize]) -> Result<[usize; 4]> {
    let [n, c, h, w] = shape[..] else {
        return Err(invalid(node, format!("needs a 4D input, got {shape:?}")));
    };
    if n != 1 {
        return Err(unsupported(
            node,
            format!("batch size {n} (only 1 for now)"),
        ));
    }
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
        Arithmetic::Pow => return None,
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

/// Since opset 12 the exponent of a Pow may be an integer. The kernels read floats, so a
/// constant one is given to the node again as floats; the old value is left for its other
/// readers. `converted` has the new value of each old one, so that it is uploaded once.
fn float_exponent(graph: &mut Graph, index: usize, converted: &mut HashMap<ValueId, ValueId>) {
    let node = &graph.nodes[index];
    let &[base, exponent] = &node.inputs[..] else {
        return;
    };
    if !matches!(
        node.op,
        Op::Binary {
            op: Arithmetic::Pow,
            ..
        }
    ) || graph.values[base].data.is_some()
    {
        return;
    }
    if let Some(&value) = converted.get(&exponent) {
        graph.nodes[index].inputs[1] = value;
        return;
    }
    let old = &graph.values[exponent];
    let Some(Data::I64(data)) = &old.data else {
        return;
    };
    let value = Value {
        name: old.name.clone(),
        declared: None,
        shape: old.shape.clone(),
        data: Some(Data::F32(data.iter().map(|v| *v as f32).collect())),
    };
    converted.insert(exponent, graph.values.len());
    graph.nodes[index].inputs[1] = graph.values.len();
    graph.values.push(value);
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
                        "ONNX input {:?}: the file has no shape for it, give its shape in Options",
                        value.name
                    ))
                })?;
                let mut shape = Vec::new();
                for (index, dim) in declared.iter().enumerate() {
                    match dim {
                        Dim::Fixed(size) => shape.push(*size),
                        Dim::Free(free) => {
                            return Err(Error::Value(format!(
                                "ONNX input {:?}: dimension {index} ({free}) is free, give its shape in Options",
                                value.name
                            )));
                        }
                    }
                }
                shape
            }
        };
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

/// The most values a folded list may have. Shapes need a few; without a limit, every node that
/// joins a list to itself doubles it, and a small file fills the memory.
const LONGEST_LIST: usize = 1024;

/// Checks the length of a list before it is built; `None` is one that does not fit a usize.
fn short(node: &Node, length: Option<usize>) -> Result<()> {
    match length {
        Some(length) if length <= LONGEST_LIST => Ok(()),
        _ => Err(unsupported(
            node,
            format!("shape arithmetic on more than {LONGEST_LIST} values"),
        )),
    }
}

/// A 1D tensor of integers: what shape arithmetic produces.
fn list(data: Vec<i64>) -> Outcome {
    Outcome::Constant(vec![data.len()], Data::I64(data))
}

fn node_outcome(graph: &Graph, node: &Node) -> Result<Outcome> {
    let needed = match node.op {
        Op::Binary { .. } | Op::Gather { .. } | Op::Reshape { .. } => 2,
        _ => 1,
    };
    // The kernel reads every input of a Binary, broadcast to the output: a third one would have
    // no shape, or one that does not broadcast.
    if matches!(node.op, Op::Binary { .. }) && node.inputs.len() != 2 {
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
    let input = shape_of(node.inputs[0])?;
    let shape = match &node.op {
        Op::Conv {
            kernel,
            strides,
            dilations,
            pads,
            group,
            out_channels,
            weights,
            ..
        } => {
            let [n, c, h, w] = image(node, input)?;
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
            window(node, h, kernel[0], dilations[0], [top, bottom])?;
            window(node, w, kernel[1], dilations[1], [left, right])?;
            vec![
                n,
                *out_channels,
                conv_output(h, kernel[0], strides[0], dilations[0], top + bottom),
                conv_output(w, kernel[1], strides[1], dilations[1], left + right),
            ]
        }
        Op::MaxPool(pool) | Op::AveragePool { pool, .. } => pooled(node, pool, input)?,
        Op::GlobalAveragePool => {
            let [n, c, _, _] = image(node, input)?;
            vec![n, c, 1, 1]
        }
        Op::Gemm { rows, columns, .. } => {
            // Opset 29 gives the other ranks a meaning (the output keeps the leading
            // dimensions); before it they were not valid.
            let [batch, width] = input[..] else {
                return Err(unsupported(
                    node,
                    format!("Gemm of {input:?} (only [1, K] for now)"),
                ));
            };
            if width != *columns {
                return Err(invalid(
                    node,
                    format!("input {input:?} for {columns} columns"),
                ));
            }
            if batch != 1 {
                return Err(unsupported(
                    node,
                    format!("batch size {batch} (only 1 for now)"),
                ));
            }
            vec![1, *rows]
        }
        Op::Binary { op, .. } => {
            let shape = broadcast(node, input, shape_of(node.inputs[1])?)?;
            product(node, &shape)?;
            return Ok(with_scalar(graph, node, *op, &shape).unwrap_or(Outcome::Shape(shape)));
        }
        Op::Unary(_) | Op::Identity | Op::BatchNormalization { .. } => input.to_vec(),
        Op::Softmax { axis: a } => {
            if input.len() != 2 || input[0] != 1 || axis(node, *a, 2)? != 1 {
                return Err(unsupported(
                    node,
                    format!(
                        "Softmax of {input:?} on axis {a} (only [1, C] on the last axis for now)"
                    ),
                ));
            }
            input.to_vec()
        }
        Op::Concat { axis: a } => {
            let a = axis(node, *a, input.len())?;
            if let Some(parts) = node
                .inputs
                .iter()
                .map(|id| integers(*id))
                .collect::<Option<Vec<_>>>()
            {
                for id in &node.inputs {
                    if shape_of(*id)?.len() != 1 {
                        return Err(unsupported(node, "Concat of integers that are not 1D"));
                    }
                }
                let length = parts
                    .iter()
                    .try_fold(0usize, |n, part| n.checked_add(part.len()));
                short(node, length)?;
                return Ok(list(parts.into_iter().flatten().copied().collect()));
            }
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
            vec![
                product(node, &input[..split])?,
                product(node, &input[split..])?,
            ]
        }
        Op::Reshape { allowzero } => {
            let target = integers(node.inputs[1])
                .ok_or_else(|| unsupported(node, "a target shape that is not a constant"))?;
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
            shape
        }
        Op::Shape { start, end } => {
            let rank = input.len();
            let clamp =
                |value: i64| from_end(value, rank).unwrap_or(if value < 0 { 0 } else { rank });
            let start = clamp(*start);
            let end = end.map_or(rank, clamp).max(start);
            let data = input[start..end]
                .iter()
                .map(|d| i64::try_from(*d).map_err(|_| invalid(node, "a dimension is too large")))
                .collect::<Result<_>>()?;
            return Ok(list(data));
        }
        Op::Gather { axis: a } => {
            let (Some(data), Some(indices)) = (integers(node.inputs[0]), integers(node.inputs[1]))
            else {
                return Err(unsupported(node, "Gather outside of shape arithmetic"));
            };
            let rank = shape_of(node.inputs[1])?.len();
            if *a != 0 || input.len() != 1 || rank > 1 {
                return Err(unsupported(node, "Gather on anything but a 1D shape"));
            }
            short(node, Some(indices.len()))?;
            let mut picked = Vec::new();
            for index in indices {
                let value = from_end(*index, data.len()).ok_or_else(|| {
                    invalid(node, format!("index {index} of {} values", data.len()))
                })?;
                picked.push(data[value]);
            }
            let shape = if rank == 0 {
                vec![]
            } else {
                vec![picked.len()]
            };
            return Ok(Outcome::Constant(shape, Data::I64(picked)));
        }
        Op::Unsqueeze { axes } => {
            // All shape arithmetic needs: a scalar becomes a 1D value of one element.
            let data = integers(node.inputs[0]);
            let (Some(data), true, [0 | -1]) = (data, input.is_empty(), axes.as_slice()) else {
                return Err(unsupported(
                    node,
                    format!("Unsqueeze of {input:?} on axes {axes:?} (only a scalar shape value)"),
                ));
            };
            return Ok(list(data.clone()));
        }
    };
    product(node, &shape)?;
    Ok(Outcome::Shape(shape))
}

/// Only graph inputs and the outputs of nodes get their buffers filled.
fn reads_floats(graph: &Graph, node: &Node) -> Result<()> {
    // The session uploads a float constant for the kernels that read their operands as they are.
    let takes_constants = matches!(node.op, Op::Binary { .. } | Op::Concat { .. });
    for id in &node.inputs {
        let value = &graph.values[*id];
        let what = match value.data {
            None => continue,
            Some(Data::F32(_)) if takes_constants => continue,
            Some(Data::I64(_) | Data::Bool(_)) if takes_constants => "integer constant",
            Some(_) => "constant",
        };
        return Err(unsupported(
            node,
            format!("the {what} {:?} as data", value.name),
        ));
    }
    Ok(())
}

fn check_outputs(graph: &Graph) -> Result<()> {
    for id in &graph.outputs {
        let value = &graph.values[*id];
        if value.data.is_some() {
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
    }
    Ok(())
}

pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<()> {
    set_inputs(graph, given)?;
    let mut folded = Vec::new();
    let mut exponents = HashMap::new();
    for index in 0..graph.nodes.len() {
        float_exponent(graph, index, &mut exponents);
        let outcome = node_outcome(graph, &graph.nodes[index])?;
        // The target shape was read; the node only depends on its data input from here on.
        if matches!(graph.nodes[index].op, Op::Reshape { .. }) {
            graph.nodes[index].inputs.truncate(1);
        }
        let output = graph.nodes[index].outputs[0];
        match outcome {
            Outcome::Shape(shape) => {
                reads_floats(graph, &graph.nodes[index])?;
                graph.values[output].shape = Some(shape);
            }
            Outcome::Becomes(op, inputs, shape) => {
                graph.nodes[index].op = op;
                graph.nodes[index].inputs = inputs;
                reads_floats(graph, &graph.nodes[index])?;
                graph.values[output].shape = Some(shape);
            }
            Outcome::Constant(shape, data) => {
                graph.values[output].shape = Some(shape);
                graph.values[output].data = Some(data);
                folded.push(index);
            }
        }
    }
    for index in folded.into_iter().rev() {
        graph.nodes.remove(index);
    }
    check_outputs(graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::graph::{Arithmetic, Unary, lower};
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn graph(b: &ModelBuilder, given: &[(&str, &[usize])]) -> crate::Result<Graph> {
        let mut graph = lower(&parse_model(&b.build())?)?;
        let given: Vec<(String, Vec<usize>)> = given
            .iter()
            .map(|(n, s)| (n.to_string(), s.to_vec()))
            .collect();
        infer(&mut graph, &given)?;
        Ok(graph)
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
        value_error(graph(&b, &[]), "give its shape in Options");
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
        assert!(matches!(g.nodes[0].op, Op::Reshape { .. }));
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
        for x in [&[12i64][..], &[1, 1, 12], &[1, 3, 4], &[2, 12]] {
            unsupported_error(gemm(x), "Gemm_y");
        }
    }

    /// Relu(x) -> y beside a list `l0` of one value doubled `times` by `Concat(l, l)`.
    fn doubled(times: usize) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.ints("l0", &[1], &[1]);
        for i in 0..times {
            let (from, to) = (format!("l{i}"), format!("l{}", i + 1));
            b.node("Concat", &[&from, &from], &[&to], &[Attr::Int("axis", 0)]);
        }
        b.node("Relu", &["x"], &["y"], &[]);
        graph(&b, &[])
    }

    #[test]
    fn folded_lists_are_bounded() {
        assert!(doubled(10).is_ok());
        // 2048 values. Few enough doublings that a missing check fails the test, not the machine.
        unsupported_error(doubled(11), "Concat_l11");
        let picked = |count: usize| {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.ints("i", &[count as i64], &vec![0; count]);
            b.node("Shape", &["x"], &["s"], &[]);
            b.node("Gather", &["s", "i"], &["g"], &[]);
            b.node("Relu", &["x"], &["y"], &[]);
            graph(&b, &[])
        };
        assert!(picked(1024).is_ok());
        unsupported_error(picked(1025), "Gather_g");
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
        // Two constants leave nothing to apply a step to.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        b.floats("one", &[], &[1.0]).floats("two", &[], &[2.0]);
        b.node("Add", &["one", "two"], &["y"], &[]);
        assert!(matches!(
            graph(&b, &[]).unwrap().nodes[0].op,
            Op::Binary { .. }
        ));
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
        unsupported_error(read("Relu", &["c"]), "Relu_y");
        unsupported_error(read("Relu", &["c"]), "the constant \"c\" as data");
        for name in ["i", "t"] {
            unsupported_error(read("Add", &["x", name]), "Add_y");
            unsupported_error(read("Add", &["x", name]), "the integer constant");
        }
    }

    #[test]
    fn a_constant_graph_output_is_unsupported() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("s", &[2]);
        b.node("Shape", &["x"], &["s"], &[]);
        unsupported_error(graph(&b, &[]), "output \"s\"");
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("c", &[1]);
        b.floats("c", &[1], &[1.0]);
        unsupported_error(graph(&b, &[]), "output \"c\"");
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
    fn unsqueeze_only_makes_a_list_of_a_scalar() {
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
        unsupported_error(unsqueezed(true, &[0, 1]), "Unsqueeze_u");
        unsupported_error(unsqueezed(true, &[1]), "Unsqueeze_u");
        unsupported_error(unsqueezed(false, &[0]), "Unsqueeze_u");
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
}
