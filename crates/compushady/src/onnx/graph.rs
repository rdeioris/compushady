//! Our own form of a model: values and nodes with typed attributes.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::proto::{self, AttributeProto, ModelProto, NodeProto};
use super::{Dim, ElementType};
use crate::{Error, Result};

pub(crate) type ValueId = usize;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    /// Kept apart from the integers, so that no shape arithmetic reads it.
    Bool(Vec<bool>),
}

pub(crate) struct Value {
    pub name: String,
    /// The shape the file gives a graph input, if it does (`None` for every other value).
    pub declared: Option<Vec<Dim>>,
    /// Known for constants at once, for the rest after `passes::shapes`.
    pub shape: Option<Vec<usize>>,
    pub data: Option<Data>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Activation {
    pub min: Option<f32>,
    pub max: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pool {
    pub kernel: [usize; 2],
    pub strides: [usize; 2],
    /// top, left, bottom, right
    pub pads: [usize; 4],
    pub ceil: bool,
}

pub(crate) enum Op {
    Conv {
        kernel: [usize; 2],
        strides: [usize; 2],
        dilations: [usize; 2],
        pads: [usize; 4],
        group: usize,
        out_channels: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
        act: Option<Activation>,
    },
    MaxPool(Pool),
    AveragePool {
        pool: Pool,
        count_include_pad: bool,
    },
    GlobalAveragePool,
    Gemm {
        rows: usize,
        columns: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
    },
    Add {
        act: Option<Activation>,
    },
    Clamp(Activation),
    Concat {
        axis: i64,
    },
    Softmax {
        axis: i64,
    },
    BatchNormalization {
        scale: Vec<f32>,
        bias: Vec<f32>,
        mean: Vec<f32>,
        variance: Vec<f32>,
        epsilon: f32,
    },
    Reshape {
        /// A 0 in the target is then a size of zero, not a copy of the input's.
        allowzero: bool,
    },
    Flatten {
        axis: i64,
    },
    Identity,
    /// The dimensions from `start` to `end`; negative ones count from the last.
    Shape {
        start: i64,
        end: Option<i64>,
    },
    Gather {
        axis: i64,
    },
    Unsqueeze {
        axes: Vec<i64>,
    },
}

pub(crate) struct Node {
    pub name: String,
    pub op: Op,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

pub(crate) struct Graph {
    pub values: Vec<Value>,
    pub nodes: Vec<Node>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

impl Graph {
    pub(crate) fn shape(&self, value: ValueId) -> &[usize] {
        self.values[value]
            .shape
            .as_deref()
            .expect("shapes are inferred before they are read")
    }
}

const SUPPORTED: &[&str] = &[
    "Conv",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "Gemm",
    "Add",
    "Relu",
    "Clip",
    "Concat",
    "Softmax",
    "BatchNormalization",
    "Reshape",
    "Flatten",
    "Dropout",
    "Identity",
    "Shape",
    "Gather",
    "Unsqueeze",
    "Constant",
];

struct Attrs<'a>(&'a [AttributeProto<'a>]);

impl<'a> Attrs<'a> {
    fn find(&self, name: &str) -> Option<&'a AttributeProto<'a>> {
        self.0.iter().find(|a| a.name == name)
    }
    fn int(&self, name: &str, default: i64) -> i64 {
        self.find(name).map_or(default, |a| a.i)
    }
    fn float(&self, name: &str, default: f32) -> f32 {
        self.find(name).map_or(default, |a| a.f)
    }
    fn ints(&self, name: &str) -> Option<&'a [i64]> {
        self.find(name).map(|a| a.ints.as_slice())
    }
}

fn invalid(node: &NodeProto, what: impl std::fmt::Display) -> Error {
    Error::Value(format!(
        "ONNX node {:?} ({}): {what}",
        node.name, node.op_type
    ))
}

/// A kernel, stride or dilation pair: zero would divide by zero or never advance.
fn pair(node: &NodeProto, values: Option<&[i64]>, default: usize) -> Result<[usize; 2]> {
    match values {
        None => Ok([default; 2]),
        Some([a, b]) => Ok([
            positive(node, *a, "a kernel, stride or dilation")?,
            positive(node, *b, "a kernel, stride or dilation")?,
        ]),
        Some(other) => Err(invalid(
            node,
            format!("only 2D kernels, strides and dilations are supported, got {other:?}"),
        )),
    }
}

/// `auto_pad` is written by exporters as `NOTSET` (use `pads`); the others compute padding from the shapes.
fn pads(node: &NodeProto, attrs: &Attrs) -> Result<[usize; 4]> {
    if let Some(auto) = attrs.find("auto_pad").filter(|a| a.s != b"NOTSET") {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: auto_pad {:?}",
            node.name,
            String::from_utf8_lossy(auto.s)
        )));
    }
    match attrs.ints("pads") {
        None => Ok([0; 4]),
        Some(all @ &[t, l, b, r]) => {
            let pad =
                |p: i64| usize::try_from(p).map_err(|_| invalid(node, format!("pads {all:?}")));
            Ok([pad(t)?, pad(l)?, pad(b)?, pad(r)?])
        }
        Some(other) => Err(invalid(node, format!("pads {other:?}"))),
    }
}

fn pool(node: &NodeProto, attrs: &Attrs) -> Result<Pool> {
    if attrs
        .ints("dilations")
        .is_some_and(|d| d.iter().any(|d| *d != 1))
    {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: pooling with dilations",
            node.name
        )));
    }
    let kernel = pair(
        node,
        Some(
            attrs
                .ints("kernel_shape")
                .ok_or_else(|| invalid(node, "no kernel_shape"))?,
        ),
        1,
    )?;
    Ok(Pool {
        kernel,
        strides: pair(node, attrs.ints("strides"), 1)?,
        pads: pads(node, attrs)?,
        ceil: attrs.int("ceil_mode", 0) != 0,
    })
}

/// The values of a graph under construction, by name.
struct Values {
    values: Vec<Value>,
    ids: HashMap<String, ValueId>,
}

impl Values {
    fn id_of(&mut self, name: &str) -> ValueId {
        if let Some(id) = self.ids.get(name) {
            return *id;
        }
        self.values.push(Value {
            name: name.to_string(),
            declared: None,
            shape: None,
            data: None,
        });
        self.ids.insert(name.to_string(), self.values.len() - 1);
        self.values.len() - 1
    }

    fn constant(&mut self, tensor: &proto::TensorProto, name: &str) -> Result<()> {
        if tensor.external {
            return Err(Error::Unsupported(format!(
                "ONNX tensor {name:?}: weights in external data files"
            )));
        }
        // Reading the data checks the dimensions, so they are known to fit when converted below.
        let data = match tensor.data_type {
            proto::FLOAT => Data::F32(tensor.f32s()?),
            proto::BOOL => Data::Bool(tensor.bools()?),
            proto::INT32 | proto::INT64 => Data::I64(tensor.i64s()?),
            other => {
                return Err(Error::Unsupported(format!(
                    "ONNX tensor {name:?}: element type {} (float, int32, int64 and bool are supported)",
                    ElementType::from_onnx(other)
                )));
            }
        };
        let id = self.id_of(name);
        let dims = tensor.dims.iter().map(|d| usize::try_from(*d));
        self.values[id].shape =
            Some(dims.collect::<std::result::Result<_, _>>().map_err(|_| {
                Error::Value(format!(
                    "ONNX tensor {name:?}: dimensions {:?}",
                    tensor.dims
                ))
            })?);
        self.values[id].data = Some(data);
        Ok(())
    }

    /// The shape of weights: a zero dimension holds no data, so the others could be any size.
    fn weight_shape(&self, id: ValueId, node: &NodeProto) -> Result<Vec<usize>> {
        let shape = self.values[id].shape.clone().unwrap_or_default();
        if shape.contains(&0) {
            return Err(invalid(node, format!("weights are {shape:?}")));
        }
        Ok(shape)
    }

    fn floats(&self, id: ValueId, node: &NodeProto, what: &str) -> Result<Vec<f32>> {
        match &self.values[id].data {
            Some(Data::F32(data)) => Ok(data.clone()),
            _ => Err(Error::Unsupported(format!(
                "ONNX node {:?} ({}): {what} that is not a constant",
                node.name, node.op_type
            ))),
        }
    }
}

/// Whether `constant` can hold a tensor of this type.
fn is_readable(data_type: i32) -> bool {
    matches!(
        data_type,
        proto::FLOAT | proto::BOOL | proto::INT32 | proto::INT64
    )
}

fn only_floats(value: &proto::ValueInfoProto, what: &str) -> Error {
    Error::Unsupported(format!(
        "ONNX {what} {:?}: element type {} (only 32-bit float {what}s are supported)",
        value.name,
        ElementType::from_onnx(value.elem_type)
    ))
}

/// A file integer that must be a positive count.
fn positive(node: &NodeProto, value: i64, what: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|v| *v > 0)
        .ok_or_else(|| invalid(node, format!("{what} is {value}")))
}

pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
    let opset = model.opset;
    if opset < 7 {
        return Err(Error::Unsupported(format!(
            "ONNX operator set {opset}: 7 is the oldest supported"
        )));
    }
    let mut unsupported: BTreeMap<(String, i64), Vec<&str>> = BTreeMap::new();
    for node in &model.graph.nodes {
        if !SUPPORTED.contains(&node.op_type) || !proto::is_default(node.domain) {
            let nodes = unsupported.entry(model.operator(node)).or_default();
            nodes.push(node.name);
        }
    }
    if unsupported.contains_key(&("NonMaxSuppression".to_string(), opset)) {
        return Err(Error::Unsupported(
            "ONNX operator NonMaxSuppression: export the model without it and run that step on the CPU".into(),
        ));
    }
    if !unsupported.is_empty() {
        let list: Vec<String> = unsupported
            .iter()
            .map(|((op, opset), nodes)| format!("{op} (opset {opset}; nodes {})", nodes.join(", ")))
            .collect();
        return Err(Error::Unsupported(format!(
            "ONNX operators not supported: {}",
            list.join("; ")
        )));
    }

    let mut table = Values {
        values: Vec::new(),
        ids: HashMap::new(),
    };
    // A constant of a type we do not read only matters if something reads it.
    let read: HashSet<&str> = (model.graph.nodes.iter())
        .flat_map(|n| n.inputs.iter().copied())
        .chain(model.graph.outputs.iter().map(|o| o.name))
        .collect();
    let skipped =
        |tensor: &proto::TensorProto, name| !is_readable(tensor.data_type) && !read.contains(name);
    let mut constants = HashSet::new();
    for tensor in &model.graph.initializers {
        constants.insert(tensor.name);
        if !skipped(tensor, tensor.name) {
            table.constant(tensor, tensor.name)?;
        }
    }
    for node in model.graph.nodes.iter().filter(|n| n.op_type == "Constant") {
        let tensor = Attrs(&node.attributes)
            .find("value")
            .and_then(|a| a.t.as_ref())
            .ok_or_else(|| invalid(node, "only tensor constants are supported"))?;
        let name = node
            .outputs
            .first()
            .ok_or_else(|| invalid(node, "no output"))?;
        if !skipped(tensor, *name) {
            table.constant(tensor, name)?;
        }
    }

    let mut inputs = Vec::new();
    for input in &model.graph.inputs {
        // Files of IR version 3 and older list the initializers among the inputs.
        if constants.contains(input.name) {
            continue;
        }
        if input.elem_type != proto::FLOAT {
            return Err(only_floats(input, "input"));
        }
        let id = table.id_of(input.name);
        table.values[id].declared = super::info(input).shape;
        inputs.push(id);
    }

    for output in &model.graph.outputs {
        // A type the file leaves out contradicts nothing: every output is computed as floats.
        if output.elem_type != proto::FLOAT && output.elem_type != 0 {
            return Err(only_floats(output, "output"));
        }
    }

    let mut nodes = Vec::new();
    for node in model.graph.nodes.iter().filter(|n| n.op_type != "Constant") {
        let attrs = Attrs(&node.attributes);
        let all: Vec<ValueId> = node.inputs.iter().map(|name| table.id_of(name)).collect();
        let outputs: Vec<ValueId> = node
            .outputs
            .iter()
            .filter(|name| !name.is_empty())
            .map(|name| table.id_of(name))
            .collect();
        let Some(first_output) = outputs.first().copied() else {
            return Err(invalid(node, "no output"));
        };
        let values = &table;
        let first = || {
            all.first()
                .copied()
                .map(|id| vec![id])
                .ok_or_else(|| invalid(node, "no input"))
        };
        // An omitted optional input is written as an empty name.
        let optional = |index: usize| {
            all.get(index)
                .copied()
                .filter(|_| !node.inputs[index].is_empty())
        };
        let (op, inputs) = match node.op_type {
            "Conv" => {
                let weights_id = *all.get(1).ok_or_else(|| invalid(node, "no weights"))?;
                let weights = values.floats(weights_id, node, "weights")?;
                let shape = values.weight_shape(weights_id, node)?;
                let [out_channels, _, kh, kw] = shape[..] else {
                    return Err(invalid(
                        node,
                        format!("only 2D convolutions, weights are {shape:?}"),
                    ));
                };
                let bias = match optional(2) {
                    Some(id) => values.floats(id, node, "a bias")?,
                    None => vec![0.0; out_channels],
                };
                if bias.len() != out_channels {
                    return Err(invalid(
                        node,
                        format!("{} bias values for {out_channels} channels", bias.len()),
                    ));
                }
                let op = Op::Conv {
                    kernel: [kh, kw],
                    strides: pair(node, attrs.ints("strides"), 1)?,
                    dilations: pair(node, attrs.ints("dilations"), 1)?,
                    pads: pads(node, &attrs)?,
                    group: positive(node, attrs.int("group", 1), "group")?,
                    out_channels,
                    weights,
                    bias,
                    act: None,
                };
                (op, first()?)
            }
            "MaxPool" => (Op::MaxPool(pool(node, &attrs)?), first()?),
            "AveragePool" => (
                Op::AveragePool {
                    pool: pool(node, &attrs)?,
                    count_include_pad: attrs.int("count_include_pad", 0) != 0,
                },
                first()?,
            ),
            "GlobalAveragePool" => (Op::GlobalAveragePool, first()?),
            "Gemm" => {
                if attrs.int("transA", 0) != 0 {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: Gemm with transA",
                        node.name
                    )));
                }
                let weights_id = *all.get(1).ok_or_else(|| invalid(node, "no weights"))?;
                let given = values.floats(weights_id, node, "weights")?;
                let shape = values.weight_shape(weights_id, node)?;
                let [a, b] = shape[..] else {
                    return Err(invalid(node, format!("weights are {shape:?}")));
                };
                let alpha = attrs.float("alpha", 1.0);
                let transposed = attrs.int("transB", 0) != 0;
                let (rows, columns) = if transposed { (a, b) } else { (b, a) };
                let mut weights = vec![0.0; rows * columns];
                for row in 0..rows {
                    for column in 0..columns {
                        let source = if transposed {
                            row * columns + column
                        } else {
                            column * rows + row
                        };
                        weights[row * columns + column] = given[source] * alpha;
                    }
                }
                let beta = attrs.float("beta", 1.0);
                let bias = match optional(2) {
                    Some(id) => {
                        let given = values.floats(id, node, "a bias")?;
                        match given[..] {
                            [single] => vec![single * beta; rows],
                            _ if given.len() == rows => given.iter().map(|v| v * beta).collect(),
                            _ => {
                                return Err(Error::Unsupported(format!(
                                    "ONNX node {:?}: Gemm with {} bias values for {rows} rows",
                                    node.name,
                                    given.len()
                                )));
                            }
                        }
                    }
                    None => vec![0.0; rows],
                };
                (
                    Op::Gemm {
                        rows,
                        columns,
                        weights,
                        bias,
                    },
                    first()?,
                )
            }
            "Add" => (Op::Add { act: None }, all.clone()),
            "Relu" => (
                Op::Clamp(Activation {
                    min: Some(0.0),
                    max: None,
                }),
                first()?,
            ),
            "Clip" => {
                // `unbounded` is the infinity that limits nothing. It becomes no bound, and what
                // else is not finite is refused: WGSL has no literal for it.
                let bound = |index: usize, attribute: &str, unbounded: f32| {
                    let given = match optional(index) {
                        Some(id) => Some(
                            *values
                                .floats(id, node, "a bound")?
                                .first()
                                .ok_or_else(|| invalid(node, "an empty bound"))?,
                        ),
                        None => attrs.find(attribute).map(|a| a.f),
                    };
                    match given {
                        Some(v) if v == unbounded => Ok(None),
                        Some(v) if !v.is_finite() => {
                            Err(invalid(node, format!("{attribute} is {v}")))
                        }
                        _ => Ok(given),
                    }
                };
                (
                    Op::Clamp(Activation {
                        min: bound(1, "min", f32::NEG_INFINITY)?,
                        max: bound(2, "max", f32::INFINITY)?,
                    }),
                    first()?,
                )
            }
            "Concat" => (
                Op::Concat {
                    axis: attrs.int("axis", 1),
                },
                all.clone(),
            ),
            "Softmax" => (
                Op::Softmax {
                    axis: attrs.int("axis", if opset >= 13 { -1 } else { 1 }),
                },
                first()?,
            ),
            "BatchNormalization" => {
                // Training computes the statistics from the batch; `spatial` 0 (opsets 7 and 8)
                // has one per element of a channel.
                for (name, inference) in [("training_mode", 0), ("spatial", 1)] {
                    let value = attrs.int(name, inference);
                    if value != inference {
                        return Err(Error::Unsupported(format!(
                            "ONNX node {:?}: BatchNormalization with {name} {value}",
                            node.name
                        )));
                    }
                }
                let get = |index: usize, what: &str| {
                    values.floats(
                        *all.get(index)
                            .ok_or_else(|| invalid(node, format!("no {what}")))?,
                        node,
                        what,
                    )
                };
                let op = Op::BatchNormalization {
                    scale: get(1, "scale")?,
                    bias: get(2, "bias")?,
                    mean: get(3, "mean")?,
                    variance: get(4, "variance")?,
                    epsilon: attrs.float("epsilon", 1e-5),
                };
                (op, first()?)
            }
            "Reshape" => (
                Op::Reshape {
                    allowzero: attrs.int("allowzero", 0) != 0,
                },
                all.clone(),
            ),
            "Flatten" => (
                Op::Flatten {
                    axis: attrs.int("axis", 1),
                },
                first()?,
            ),
            "Dropout" => {
                // Since opset 12 an input can turn the training behaviour on.
                if let Some(id) = optional(2)
                    && !matches!(&values.values[id].data, Some(Data::Bool(mode)) if mode[..] == [false])
                {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: Dropout whose training_mode is not a constant false",
                        node.name
                    )));
                }
                (Op::Identity, first()?)
            }
            "Identity" => (Op::Identity, first()?),
            "Shape" => (
                Op::Shape {
                    start: attrs.int("start", 0),
                    end: attrs.find("end").map(|a| a.i),
                },
                first()?,
            ),
            "Gather" => (
                Op::Gather {
                    axis: attrs.int("axis", 0),
                },
                all.clone(),
            ),
            "Unsqueeze" => match attrs.ints("axes") {
                Some(axes) => (
                    Op::Unsqueeze {
                        axes: axes.to_vec(),
                    },
                    first()?,
                ),
                None => {
                    let axes = match all.get(1).and_then(|id| values.values[*id].data.as_ref()) {
                        Some(Data::I64(axes)) => axes.clone(),
                        _ => {
                            return Err(Error::Unsupported(format!(
                                "ONNX node {:?}: Unsqueeze axes that are not a constant",
                                node.name
                            )));
                        }
                    };
                    (Op::Unsqueeze { axes }, first()?)
                }
            },
            other => unreachable!("{other} passed the supported check"),
        };
        // Dropout's second output (the mask) is never read by an inference graph.
        nodes.push(Node {
            name: node.name.to_string(),
            op,
            inputs,
            outputs: vec![first_output],
        });
    }

    let outputs = model
        .graph
        .outputs
        .iter()
        .map(|o| table.id_of(o.name))
        .collect();
    Ok(Graph {
        values: table.values,
        nodes,
        inputs,
        outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn lowered(b: &ModelBuilder) -> crate::Result<Graph> {
        lower(&parse_model(&b.build())?)
    }

    #[test]
    fn conv_takes_its_weights_and_a_zero_bias() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 2, 3, 3], &[0.5; 18]);
        b.node(
            "Conv",
            &["x", "w"],
            &["y"],
            &[
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 0, 1, 0]),
            ],
        );
        let graph = lowered(&b).unwrap();
        let node = &graph.nodes[0];
        assert_eq!(node.inputs.len(), 1);
        assert_eq!(graph.values[node.inputs[0]].name, "x");
        let Op::Conv {
            kernel,
            strides,
            dilations,
            pads,
            group,
            out_channels,
            weights,
            bias,
            act,
        } = &node.op
        else {
            panic!()
        };
        assert_eq!(
            (*kernel, *strides, *dilations, *pads, *group, *out_channels),
            ([3, 3], [2, 2], [1, 1], [1, 0, 1, 0], 1, 1)
        );
        assert_eq!(
            (weights.len(), bias.as_slice(), act.is_none()),
            (18, &[0.0f32][..], true)
        );
    }

    fn conv_with(attr: Attr) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 3, 3], &[0.5; 9]);
        b.node("Conv", &["x", "w"], &["y"], &[attr]);
        lowered(&b)
    }

    #[test]
    fn auto_pad_notset_means_use_pads_and_the_rest_is_unsupported() {
        assert!(conv_with(Attr::Str("auto_pad", "NOTSET")).is_ok());
        let Err(Error::Unsupported(message)) = conv_with(Attr::Str("auto_pad", "SAME_UPPER"))
        else {
            panic!()
        };
        assert!(
            message.contains("Conv_y") && message.contains("SAME_UPPER"),
            "{message}"
        );
    }

    #[test]
    fn a_negative_group_is_an_error_naming_the_node() {
        let Err(Error::Value(message)) = conv_with(Attr::Int("group", -1)) else {
            panic!()
        };
        assert!(message.contains("Conv_y"), "{message}");
    }

    fn conv(weight_dims: &[i64], bias: Option<&[f32]>, attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 2, 2, 2]);
        let count = weight_dims.iter().product::<i64>() as usize;
        b.floats("w", weight_dims, &vec![0.5; count]);
        let third = match bias {
            Some(data) => {
                b.floats("c", &[data.len() as i64], data);
                "c"
            }
            None => "",
        };
        b.node("Conv", &["x", "w", third], &["y"], attrs);
        lowered(&b)
    }

    fn gemm(weight_dims: &[i64], bias: Option<(&[i64], &[f32])>) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        let count = weight_dims.iter().product::<i64>() as usize;
        b.floats("w", weight_dims, &vec![1.0; count]);
        let third = match bias {
            Some((dims, data)) => {
                b.floats("c", dims, data);
                "c"
            }
            None => "",
        };
        b.node(
            "Gemm",
            &["x", "w", third],
            &["y"],
            &[Attr::Float("beta", 3.0)],
        );
        lowered(&b)
    }

    fn gemm_bias(graph: &Graph) -> &[f32] {
        let Op::Gemm { bias, .. } = &graph.nodes[0].op else {
            panic!()
        };
        bias
    }

    #[test]
    fn an_empty_bias_name_means_no_bias() {
        let graph = conv(&[2, 1, 3, 3], None, &[]).unwrap();
        let Op::Conv { bias, .. } = &graph.nodes[0].op else {
            panic!()
        };
        assert_eq!(bias, &[0.0, 0.0]);
        assert_eq!(gemm_bias(&gemm(&[3, 2], None).unwrap()), &[0.0, 0.0]);
    }

    #[test]
    fn a_single_gemm_bias_is_broadcast() {
        for dims in [&[][..], &[1], &[1, 1]] {
            let graph = gemm(&[3, 2], Some((dims, &[2.0]))).unwrap();
            assert_eq!(gemm_bias(&graph), &[6.0, 6.0]);
        }
    }

    #[test]
    fn a_gemm_bias_of_another_length_is_unsupported() {
        let Err(Error::Unsupported(message)) = gemm(&[3, 2], Some((&[3], &[1.0; 3]))) else {
            panic!()
        };
        assert!(message.contains("Gemm_y"), "{message}");
    }

    #[test]
    fn a_conv_bias_of_the_wrong_length_is_an_error() {
        let Err(Error::Value(message)) = conv(&[2, 1, 3, 3], Some(&[1.0]), &[]) else {
            panic!()
        };
        assert!(message.contains("Conv_y"), "{message}");
    }

    #[test]
    fn a_zero_weight_dimension_is_an_error() {
        for dims in [[1i64 << 62, 0, 3, 3], [0, 1, 3, 3], [1, 1, 0, 3]] {
            let Err(Error::Value(message)) = conv(&dims, None, &[]) else {
                panic!("{dims:?}")
            };
            assert!(message.contains("Conv_y"), "{message}");
        }
        for dims in [[0i64, 1 << 62], [1 << 62, 0]] {
            let Err(Error::Value(message)) = gemm(&dims, None) else {
                panic!("{dims:?}")
            };
            assert!(message.contains("Gemm_y"), "{message}");
        }
    }

    #[test]
    fn a_zero_stride_or_dilation_is_an_error() {
        for attr in [
            Attr::Ints("strides", &[0, 1]),
            Attr::Ints("dilations", &[1, 0]),
        ] {
            let Err(Error::Value(message)) = conv(&[2, 1, 3, 3], None, &[attr]) else {
                panic!()
            };
            assert!(message.contains("Conv_y"), "{message}");
        }
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.node(
            "MaxPool",
            &["x"],
            &["y"],
            &[Attr::Ints("kernel_shape", &[0, 2])],
        );
        assert!(matches!(lowered(&b), Err(Error::Value(_))));
    }

    #[test]
    fn clip_bounds_come_from_attributes_or_inputs() {
        let mut old = ModelBuilder::new(7);
        old.input("x", &[1, 4]).output("y", &[1, 4]);
        old.node(
            "Clip",
            &["x"],
            &["y"],
            &[Attr::Float("min", 0.0), Attr::Float("max", 6.0)],
        );
        let Op::Clamp(a) = &lowered(&old).unwrap().nodes[0].op else {
            panic!()
        };
        assert_eq!((a.min, a.max), (Some(0.0), Some(6.0)));

        let mut new = ModelBuilder::new(12);
        new.input("x", &[1, 4]).output("y", &[1, 4]);
        new.floats("lo", &[], &[0.0]).floats("hi", &[1], &[6.0]);
        new.node("Clip", &["x", "lo", "hi"], &["y"], &[]);
        let graph = lowered(&new).unwrap();
        let Op::Clamp(a) = &graph.nodes[0].op else {
            panic!()
        };
        assert_eq!(
            (a.min, a.max, graph.nodes[0].inputs.len()),
            (Some(0.0), Some(6.0), 1)
        );
    }

    /// A Clip with these bounds, given as attributes (opset 7) or as inputs.
    fn clip(min: f32, max: f32, inputs: bool) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(if inputs { 12 } else { 7 });
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        if inputs {
            b.floats("lo", &[], &[min]).floats("hi", &[], &[max]);
            b.node("Clip", &["x", "lo", "hi"], &["y"], &[]);
        } else {
            let attrs = [Attr::Float("min", min), Attr::Float("max", max)];
            b.node("Clip", &["x"], &["y"], &attrs);
        }
        lowered(&b)
    }

    #[test]
    fn an_infinite_clip_bound_is_no_bound() {
        for inputs in [false, true] {
            let graph = clip(f32::NEG_INFINITY, f32::INFINITY, inputs).unwrap();
            let Op::Clamp(a) = &graph.nodes[0].op else {
                panic!()
            };
            assert_eq!((a.min, a.max), (None, None));
        }
    }

    #[test]
    fn a_clip_bound_that_nothing_satisfies_is_an_error() {
        for (min, max) in [
            (f32::NAN, 6.0),
            (0.0, f32::NAN),
            (f32::INFINITY, 6.0),
            (0.0, f32::NEG_INFINITY),
        ] {
            for inputs in [false, true] {
                let Err(Error::Value(message)) = clip(min, max, inputs) else {
                    panic!("{min}..{max} was accepted")
                };
                assert!(message.contains("Clip_y"), "{message}");
            }
        }
    }

    #[test]
    fn gemm_weights_are_rows_by_columns() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        b.floats("w", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .floats("c", &[2], &[10.0, 20.0]);
        b.node(
            "Gemm",
            &["x", "w", "c"],
            &["y"],
            &[Attr::Float("alpha", 2.0)],
        );
        let Op::Gemm {
            rows,
            columns,
            weights,
            bias,
        } = &lowered(&b).unwrap().nodes[0].op
        else {
            panic!()
        };
        // transB is 0: w is [columns][rows], transposed here, times alpha.
        assert_eq!((*rows, *columns), (2, 3));
        assert_eq!(weights, &[2.0, 6.0, 10.0, 4.0, 8.0, 12.0]);
        assert_eq!(bias, &[10.0, 20.0]);
    }

    #[test]
    fn every_unsupported_operator_is_listed() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("Erf", &["x"], &["a"], &[])
            .node("Erf", &["a"], &["b"], &[])
            .node("Einsum", &["b"], &["y"], &[]);
        let Err(Error::Unsupported(message)) = lowered(&b) else {
            panic!()
        };
        assert!(
            message.contains("Erf (opset 12; nodes Erf_a, Erf_b)")
                && message.contains("Einsum (opset 12; nodes Einsum_y)"),
            "{message}"
        );
    }

    #[test]
    fn suppression_says_to_export_without_it() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("NonMaxSuppression", &["x"], &["y"], &[]);
        let Err(Error::Unsupported(message)) = lowered(&b) else {
            panic!()
        };
        assert!(message.contains("export the model without"), "{message}");
    }

    #[test]
    fn model_summary() {
        use crate::onnx::{Dim, ElementType, Model};
        let mut b = ModelBuilder::new(12);
        b.input("x", &[-1, 4])
            .input_of("half", 10, None)
            .input_of("odd", 99, Some(&[]))
            .output_of("y", 7, Some(&[-1, 4]));
        b.floats("w", &[4], &[0.0; 4]);
        b.domain_version("com.microsoft", 3);
        b.node("Relu", &["x"], &["a"], &[])
            .node("Erf", &["a"], &["b"], &[])
            .node("Erf", &["b"], &["c"], &[])
            .node_in("com.microsoft", "Erf", &["c"], &["d"], &[])
            .node_in("nowhere", "Erf", &["d"], &["y"], &[]);
        let model = Model::load(&b.build()).unwrap();
        let of = |values: &[crate::onnx::ValueInfo]| {
            values
                .iter()
                .map(|v| (v.name.clone(), v.element_type, v.shape.clone()))
                .collect::<Vec<_>>()
        };
        let free = Some(vec![Dim::Free("N".into()), Dim::Fixed(4)]);
        assert_eq!(
            of(model.inputs()),
            [
                ("x".to_string(), ElementType::Float32, free.clone()),
                ("half".to_string(), ElementType::Float16, None),
                ("odd".to_string(), ElementType::Other(99), Some(vec![])),
            ]
        );
        assert_eq!(
            of(model.outputs()),
            [("y".to_string(), ElementType::Int64, free)]
        );
        let operators: Vec<(&str, i64, usize)> = model
            .operators()
            .iter()
            .map(|o| (o.name.as_str(), o.opset, o.count))
            .collect();
        assert_eq!(
            operators,
            [
                ("Erf", 12, 2),
                ("Relu", 12, 1),
                ("com.microsoft.Erf", 3, 1),
                ("nowhere.Erf", 0, 1),
            ]
        );
    }

    fn normalized(attr: Attr) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(14);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("one", &[1], &[1.0]);
        b.node(
            "BatchNormalization",
            &["x", "one", "one", "one", "one"],
            &["y"],
            &[attr],
        );
        lowered(&b)
    }

    #[test]
    fn batch_normalization_in_training_or_not_spatial_is_unsupported() {
        for (name, value) in [("training_mode", 1), ("spatial", 0)] {
            let Err(Error::Unsupported(message)) = normalized(Attr::Int(name, value)) else {
                panic!("{name} = {value} was accepted")
            };
            assert!(
                message.contains("BatchNormalization_y") && message.contains(name),
                "{message}"
            );
        }
        for attr in [
            Attr::Int("training_mode", 0),
            Attr::Int("spatial", 1),
            Attr::Float("momentum", 0.5),
        ] {
            assert!(normalized(attr).is_ok());
        }
    }

    /// `mode` is the name of the third input; `training` the constant called "t".
    fn dropout(mode: &str, training: bool) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.floats("ratio", &[], &[0.5]).bools("t", &[], &[training]);
        b.node("Dropout", &["x", "ratio", mode], &["y"], &[]);
        lowered(&b)
    }

    #[test]
    fn dropout_is_the_identity_only_outside_training() {
        for mode in ["t", ""] {
            let graph = dropout(mode, false).unwrap();
            assert!(matches!(graph.nodes[0].op, Op::Identity));
            assert_eq!(graph.nodes[0].inputs.len(), 1);
        }
        // "later" is no constant: what it will hold is not known.
        for mode in ["t", "later"] {
            let Err(Error::Unsupported(message)) = dropout(mode, true) else {
                panic!("training_mode {mode:?} was accepted")
            };
            assert!(message.contains("Dropout_y"), "{message}");
        }
    }

    fn unsupported_error(result: crate::Result<Graph>, parts: &[&str]) {
        match result {
            Err(Error::Unsupported(message)) => {
                assert!(parts.iter().all(|p| message.contains(p)), "{message}")
            }
            Err(other) => panic!("{other}, expected {parts:?} to be unsupported"),
            Ok(_) => panic!("accepted, expected {parts:?} to be unsupported"),
        }
    }

    #[test]
    fn a_constant_of_another_type_is_unsupported_by_name() {
        for (data_type, size, name) in [
            (10, 2, "float16"),
            (11, 8, "double"),
            (3, 1, "int8"),
            (2, 1, "uint8"),
            (16, 2, "bfloat16"),
            (77, 1, "type 77"),
        ] {
            let build = |node: bool| {
                let mut b = ModelBuilder::new(13);
                b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
                let data = vec![0; size];
                if node {
                    b.constant("w", &[1, 1, 1, 1], data_type, &data);
                } else {
                    b.raw("w", &[1, 1, 1, 1], data_type, &data);
                }
                b.node("Conv", &["x", "w"], &["y"], &[]);
                lowered(&b)
            };
            unsupported_error(build(false), &["\"w\"", name]);
            unsupported_error(build(true), &["\"w\"", name]);
        }
    }

    #[test]
    fn a_constant_nothing_reads_may_be_of_any_type() {
        let mut b = ModelBuilder::new(13);
        // Listed among the inputs too, as old files do: it must not become an input.
        b.input("x", &[1, 4])
            .input_of("left", 10, Some(&[1]))
            .output("y", &[1, 4]);
        b.raw("left", &[1], 10, &[0, 0]);
        b.constant("over", &[1], 11, &[0; 8]);
        b.node("Relu", &["x"], &["y"], &[]);
        assert_eq!(lowered(&b).unwrap().inputs.len(), 1);
        // Read as a graph output, it counts as used.
        b.output_of("left", 1, None);
        unsupported_error(lowered(&b), &["\"left\"", "float16"]);
    }

    #[test]
    fn integers_of_both_sizes_are_constants() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[2, 2]);
        b.raw("t", &[2], 6, &[2, 0, 0, 0, 2, 0, 0, 0]);
        b.node("Reshape", &["x", "t"], &["y"], &[]);
        let graph = lowered(&b).unwrap();
        let target = graph.nodes[0].inputs[1];
        assert_eq!(graph.values[target].data, Some(Data::I64(vec![2, 2])));
    }

    #[test]
    fn inputs_and_outputs_that_are_not_floats_are_unsupported() {
        let relu = |input: i64, output: i64| {
            let mut b = ModelBuilder::new(13);
            b.input_of("x", input, Some(&[1, 4]))
                .output_of("y", output, Some(&[1, 4]));
            b.node("Relu", &["x"], &["y"], &[]);
            lowered(&b)
        };
        assert!(relu(1, 1).is_ok());
        unsupported_error(relu(7, 1), &["input \"x\"", "int64"]);
        unsupported_error(relu(10, 10), &["input \"x\"", "float16"]);
        unsupported_error(relu(1, 11), &["output \"y\"", "double"]);
        unsupported_error(relu(1, 9), &["output \"y\"", "bool"]);
    }
}
