//! A stretch of neighbouring nodes that a session may take: which nodes, lowered as a session does,
//! and what they ask for.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use super::cpu::{self, Attribute, Call, Node, Room};
use super::graph::{self, Data, MOST_DIMENSIONS, Op};
use super::islands::Slot;
use super::proto::{AttributeProto, DimProto, GraphProto, ModelProto, NodeProto, TensorProto};
use super::proto::{BOOL, UINT32, UINT64, ValueInfoProto};
use super::runner::{Graph, Scope};
use super::value::{Array, Value, count};
use super::{ElementType, passes, rewrite};
use crate::Error;

/// The most elements of a value computed in a run that is built into an island as a constant.
const MOST_BUILT_IN: usize = 1024;

/// The most elements of a value that an Equal reads as a constant. What it picks may be a shape,
/// which has at most as many sizes as a tensor has dimensions: longer lists are data.
const MOST_COMPARED: usize = MOST_DIMENSIONS;

/// What some nodes read from outside, the values of the file apart: what became of them holds for
/// all that is alike.
pub(crate) struct Key {
    /// Tensors, and whether they are read for more than their shape.
    pub inputs: Vec<(String, ElementType, Vec<usize>, bool)>,
    pub built_in: Vec<(String, Array)>,
}

impl Key {
    pub fn matches(&self, scope: &Scope) -> bool {
        let like = |(name, kind, shape, data): &(String, ElementType, Vec<usize>, bool)| {
            let slot = scope.get(name);
            slot.is_some_and(|slot| slot.is(*kind, shape) && (!data || slot.fits()))
        };
        let same =
            |(name, array): &(String, Array)| scope.get(name).and_then(Slot::on_cpu) == Some(array);
        self.inputs.iter().all(like) && self.built_in.iter().all(same)
    }
}

/// How the value of one run keeps a node out of a stretch: another run may have another one.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Stop {
    /// Integers of more than 32 bits.
    Large,
    /// No elements.
    Empty,
    /// A constant that is not on the CPU.
    OnGpu,
}

impl Stop {
    pub fn holds(self, slot: &Slot) -> bool {
        match self {
            Stop::Large => !slot.fits(),
            Stop::Empty => (slot.tensor()).is_some_and(|(_, shape)| shape.contains(&0)),
            Stop::OnGpu => slot.only_on_gpu(),
        }
    }
}

/// The bytes of an island.
#[derive(Clone, Copy, Default)]
pub(crate) struct Takes {
    /// Of its buffers, without the weights: they are in use to the end of the run, or in a loop
    /// until a pass ends and nothing holds their values.
    pub buffers: u64,
    /// Of the values it makes, as the run counts them.
    pub values: u64,
}

impl Takes {
    pub fn all(self) -> u64 {
        self.buffers.saturating_add(self.values)
    }
}

/// Neighbouring nodes that a session may take.
pub(crate) struct Stretch<'g> {
    pub start: usize,
    pub end: usize,
    /// Read from outside: tensors for the buffers, those built in, and those of the file.
    pub inputs: Vec<(&'g str, ElementType, Vec<usize>)>,
    pub built_in: Vec<(&'g str, Array)>,
    pub fixed: Vec<(&'g str, Array)>,
    /// Those of `inputs` that a node reads for more than their shape.
    pub data: HashSet<&'g str>,
    /// The names in the three.
    pub read: HashSet<&'g str>,
    /// The types of what the nodes make, and whether shapes and constants give it.
    pub made: HashMap<&'g str, (ElementType, bool)>,
    /// A node does more than give a tensor another shape.
    pub works: bool,
    /// Of its nodes.
    opset: Option<i64>,
    /// Why the node at `end` is not one of them.
    pub why: String,
    /// The input that keeps it out in this run.
    pub stop: Option<(&'g str, Stop)>,
}

/// Inputs that a session needs when it is compiled.
fn constant_inputs(op: &str) -> std::ops::Range<usize> {
    match op {
        "Reshape" | "Expand" | "Squeeze" | "Unsqueeze" | "Split" => 1..2,
        op if op.starts_with("Reduce") => 1..2,
        "Dropout" | "Clip" => 1..3,
        "Slice" => 1..5,
        "Pad" | "Resize" => 1..4,
        "Range" => 0..3,
        rewrite::SAME => 0..2,
        "ConstantOfShape" => 0..1,
        _ => 0..0,
    }
}

/// Inputs that must be of the file.
fn weight_inputs(op: &str) -> std::ops::Range<usize> {
    match op {
        "Conv" | "ConvTranspose" | "Gemm" => 1..3,
        "BatchNormalization" => 1..5,
        _ => 0..0,
    }
}

fn attribute<'n>(node: &'n Node, name: &str) -> Option<&'n Attribute> {
    node.attributes.iter().find(|a| a.name == name)
}

/// The type a node gives its outputs, if a session computes the same numbers as the CPU.
/// `inputs` are the types of its inputs, and whether shapes and constants give them.
fn computed(node: &Node, inputs: &[Option<(ElementType, bool)>]) -> Option<ElementType> {
    use ElementType::*;
    let kind = |i: usize| inputs.get(i).copied().flatten().map(|(kind, _)| kind);
    let held = |kind: &ElementType| matches!(kind, Float32 | Int32 | Int64 | Bool);
    let all = |wanted: ElementType| inputs.iter().flatten().all(|(kind, _)| *kind == wanted);
    let set = |name: &str| attribute(node, name).is_some_and(|a| a.int != 0);
    match node.op.as_str() {
        "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Identity" | "Dropout" | "Transpose"
        | "Slice" | "Split" | "Expand" | "Gather" => kind(0).filter(held),
        "Concat" => kind(0).filter(held).filter(|kind| all(*kind)),
        "Where" if kind(0) != Some(Bool) => None,
        "Where" => kind(1).filter(held).filter(|a| kind(2) == Some(*a)),
        // The usual test for NaN, which the compiler of a shader may fold to true.
        "Equal" if kind(0) == Some(Float32) && node.inputs.first() == node.inputs.get(1) => None,
        // Integers of 64 bits too: one that is on the GPU has come there whole.
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" => {
            let numbers =
                kind(0).filter(|kind| held(kind) && (*kind != Bool || node.op == "Equal"));
            numbers.filter(|kind| all(*kind)).map(|_| Bool)
        }
        "And" | "Or" | "Xor" | "Not" => all(Bool).then_some(Bool),
        "Add" | "Sub" | "Mul" | "Max" | "Min" => {
            let numbers = kind(0).filter(|kind| matches!(kind, Float32 | Int32));
            numbers.filter(|kind| all(*kind))
        }
        // Integers: what a division by 0 gives differs.
        "Div" | "Mod" | "Sum" | "Mean" | "PRelu" => all(Float32).then_some(Float32),
        "Pow" | "Clip" | "Resize" | "ReduceMean" | "ReduceMax" | "ReduceMin" | "ReduceSum"
        | "ReduceProd" | "ReduceL1" | "ReduceL2" | "ReduceSumSquare" | "ReduceLogSum"
        | "ReduceLogSumExp" => kind(0).filter(|kind| *kind == Float32),
        "ArgMax" | "ArgMin" => all(Float32).then_some(Int64),
        "Pad" => kind(0).filter(|kind| *kind == Float32),
        // Floats beyond int32, and all of int64, are cut on the GPU.
        "Cast" => {
            let to = attribute(node, "to").map(|a| ElementType::from_onnx(a.int as i32));
            let from = kind(0).filter(held);
            to.filter(|to| match from {
                Some(Bool) => held(to),
                Some(_) => matches!(to, Float32 | Bool),
                None => false,
            })
        }
        "CastLike" | rewrite::FLOATS => all(Float32).then_some(Float32),
        // The two count the last window differently.
        "AveragePool" if set("ceil_mode") && set("count_include_pad") => None,
        "Conv" | "ConvTranspose" | "MaxPool" | "AveragePool" | "GlobalAveragePool" | "Gemm"
        | "Relu" | "Sigmoid" | "HardSigmoid" | "HardSwish" | "LeakyRelu" | "Elu" | "Tanh"
        | "Sqrt" | "Exp" | "Log" | "Erf" | "LogSoftmax" | "Reciprocal" | "Softplus" | "Abs"
        | "Neg" | "Sign" | "Ceil" | "Floor" | "Round" | "Sin" | "Cos" | "Tan" | "Asin" | "Acos"
        | "Atan" | "Sinh" | "Cosh" | "Asinh" | "Acosh" | "Atanh" | "Expm1" | "Log1p" | "Selu"
        | "Celu" | "Gelu" | "Mish" | "Swish" | "Softsign" | "ThresholdedRelu" | "Shrink"
        | "Softmax" | "MatMul" | "Einsum" | "BatchNormalization" => all(Float32).then_some(Float32),
        _ => None,
    }
}

/// The type of the output of a node that a session computes when it is compiled.
fn known(node: &Node, inputs: &[Option<(ElementType, bool)>]) -> Option<ElementType> {
    let kind = |i: usize| inputs.get(i).copied().flatten().map(|(kind, _)| kind);
    let to = |name: &str| attribute(node, name).map(|a| ElementType::from_onnx(a.int as i32));
    let kind = match node.op.as_str() {
        "Shape" => return Some(ElementType::Int64),
        "EyeLike" => return to("dtype").or(kind(0)).filter(built_in),
        // Of the second input only the type counts.
        "CastLike" => {
            let floats = [kind(0), kind(1)] == [Some(ElementType::Float32); 2];
            let from = inputs.first().copied().flatten();
            return from.and_then(|(kind, known)| (known && floats).then_some(kind));
        }
        _ if !inputs.iter().flatten().all(|(_, known)| *known) => return None,
        "ConstantOfShape" => match attribute(node, "value").and_then(|a| a.tensor.as_ref()) {
            Some(value) => Some(value.element_type()),
            None => Some(ElementType::Float32),
        },
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" | "And" | "Or" | "Xor"
        | "Not" => Some(ElementType::Bool),
        "Cast" => to("to"),
        "Sqrt" | rewrite::FLOATS => kind(0).filter(|kind| *kind == ElementType::Float32),
        rewrite::SAME => kind(0),
        "Where" => kind(1),
        "Range" | "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Identity" | "Transpose"
        | "Slice" | "Split" | "Expand" | "Gather" | "Concat" | "Add" | "Sub" | "Mul" | "Div"
        | "Mod" | "Pow" | "Max" | "Min" => kind(0),
        _ => None,
    };
    kind.filter(built_in)
}

/// Whether a session reads constants of this type.
fn built_in(kind: &ElementType) -> bool {
    matches!(
        kind,
        ElementType::Float32 | ElementType::Int32 | ElementType::Int64 | ElementType::Bool
    )
}

impl<'g> Stretch<'g> {
    pub fn new(start: usize) -> Stretch<'g> {
        Stretch {
            start,
            end: start,
            inputs: Vec::new(),
            built_in: Vec::new(),
            fixed: Vec::new(),
            data: HashSet::new(),
            read: HashSet::new(),
            made: HashMap::new(),
            works: false,
            opset: None,
            why: String::new(),
            stop: None,
        }
    }

    /// Adds nodes up to `end`, or to one that cannot be added.
    pub fn grow(&mut self, graph: &'g Graph, scope: &Scope, end: usize) {
        while self.end < end && self.why.is_empty() {
            match self.add(&graph.nodes[self.end], scope) {
                Ok(()) => {
                    self.opset = Some(graph.nodes[self.end].opset);
                    self.end += 1;
                }
                Err(why) => self.why = why.to_string(),
            }
        }
    }

    /// Whether it is worth it also when all that it reads is on the CPU.
    pub fn works(&self) -> bool {
        self.works && self.made.values().any(|(_, known)| !known)
    }

    pub fn key(&self) -> Key {
        let inputs = self.inputs.iter().map(|(name, kind, shape)| {
            let data = self.data.contains(name);
            (name.to_string(), *kind, shape.clone(), data)
        });
        let built_in = self.built_in.iter();
        Key {
            inputs: inputs.collect(),
            built_in: built_in.map(|(n, a)| (n.to_string(), a.clone())).collect(),
        }
    }

    /// Whether all that an Equal reads is on the CPU and short, of at most `MOST_COMPARED`
    /// elements. A session then reads it as constants: what it picks can be a shape further on,
    /// one boolean costs no wait, and the island is not cut.
    fn compares_short(&self, node: &Node, scope: &Scope) -> bool {
        node.inputs
            .iter()
            .all(|name| match self.made.get(name.as_str()) {
                Some((kind, known)) => *known && built_in(kind),
                None => (scope.get(name).and_then(Slot::on_cpu)).is_some_and(|array| {
                    built_in(&array.element_type()) && array.len() <= MOST_COMPARED
                }),
            })
    }

    /// Adds a node, or says why not and leaves all as it was.
    fn add(&mut self, node: &'g Node, scope: &Scope) -> std::result::Result<(), &'static str> {
        match node.op.as_str() {
            "If" => return Err("an If"),
            "Loop" => return Err("a Loop"),
            "Scan" => return Err("a Scan"),
            "SequenceMap" => return Err("a SequenceMap"),
            _ => {}
        }
        if node.op == rewrite::ATTENTION_BIAS {
            return Err("its masks are made on the CPU");
        }
        // A session has one.
        if self.opset.is_some_and(|opset| opset != node.opset) {
            return Err("another operator set than the nodes before it");
        }
        if node.op == "Constant" {
            let value = attribute(node, "value").and_then(|a| a.tensor.as_ref());
            let listed = |kind, name| attribute(node, name).map(|_| kind);
            let kind = (value.map(|v| v.element_type()))
                .or_else(|| listed(ElementType::Float32, "value_float"))
                .or_else(|| listed(ElementType::Float32, "value_floats"))
                .or_else(|| listed(ElementType::Int64, "value_int"))
                .or_else(|| listed(ElementType::Int64, "value_ints"));
            let kind = kind.filter(built_in).ok_or("a constant of this type")?;
            let [name] = &node.outputs[..] else {
                return Err("not one output");
            };
            self.made.insert(name, (kind, true));
            return Ok(());
        }
        if node.outputs.iter().skip(1).any(|name| !name.is_empty()) && node.op != "Split" {
            return Err("more than its first output");
        }
        let constants = match node.op == "Equal" && self.compares_short(node, scope) {
            true => 0..2,
            false => constant_inputs(&node.op),
        };
        let weights = weight_inputs(&node.op);
        let mut kinds = Vec::new();
        let (mut inputs, mut built, mut fixed) = (Vec::new(), Vec::new(), Vec::new());
        for (index, name) in node.inputs.iter().enumerate() {
            let name = name.as_str();
            if name.is_empty() {
                kinds.push(None);
                continue;
            }
            if let Some(made) = self.made.get(name) {
                // Whether weights may be one of these is the session's to say.
                if constants.contains(&index) && !made.1 {
                    return Err("a shape or a bound that is computed on the GPU");
                }
                kinds.push(Some(*made));
                continue;
            }
            let slot = scope.get(name).ok_or("an input that nothing wrote")?;
            let (kind, shape) = slot.tensor().ok_or("an input that is no tensor")?;
            if slot.fixed {
                let array = slot.on_cpu().ok_or("an input that is no tensor")?;
                let odd = matches!(kind.to_onnx(), UINT32 | UINT64 | BOOL);
                if !built_in(&kind) && !odd {
                    return Err("a constant of this type");
                }
                fixed.push((name, array));
                kinds.push(Some((kind, true)));
                continue;
            }
            if weights.contains(&index) {
                return Err("weights that are computed");
            }
            if constants.contains(&index) {
                let Some(array) = slot.on_cpu() else {
                    self.stop = Some((name, Stop::OnGpu));
                    return Err("a shape or a bound that is on the GPU");
                };
                if array.len() > MOST_BUILT_IN || !built_in(&kind) {
                    return Err("a computed input that a session needs as a constant");
                }
                built.push((name, array));
                kinds.push(Some((kind, true)));
                continue;
            }
            if shape.contains(&0) {
                self.stop = Some((name, Stop::Empty));
                return Err("a tensor with no elements");
            }
            inputs.push((name, kind, shape));
            kinds.push(Some((kind, false)));
        }
        let (kind, is_known) = match known(node, &kinds) {
            Some(kind) => (kind, true),
            None => {
                let kind = computed(node, &kinds);
                (kind.ok_or("this operator, or these element types")?, false)
            }
        };
        // One that a loop or an If reads next would have to come back from the GPU in every pass.
        // What a Constant or shapes give is there before the run too.
        let outside = |name: &String| self.made.get(name.as_str()).is_none_or(|(_, known)| *known);
        if kind == ElementType::Bool
            && !is_known
            && node.inputs.iter().all(outside)
            && inputs.iter().all(|(_, _, shape)| count(shape) == Some(1))
            && fixed.iter().all(|(_, array)| array.len() == 1)
        {
            return Err("a single boolean, of values from before");
        }
        if !is_known && inputs.iter().any(|(_, kind, _)| !built_in(kind)) {
            return Err("this operator, or these element types");
        }
        let mut data = inputs.iter().filter(|_| !is_known).map(|(name, ..)| *name);
        let large =
            |name: &&str| !self.data.contains(name) && !scope.get(name).is_some_and(Slot::fits);
        if let Some(name) = data.find(large) {
            self.stop = Some((name, Stop::Large));
            return Err("integers of more than 32 bits");
        }
        // One name can be a shape here and data there: it is then both a constant and a buffer.
        let constant = |name: &str| {
            self.built_in.iter().any(|(n, _)| *n == name) || built.iter().any(|(n, _)| *n == name)
        };
        if inputs.iter().any(|(name, ..)| constant(name))
            || built
                .iter()
                .any(|(name, _)| self.inputs.iter().any(|(n, ..)| n == name))
        {
            return Err("an input that is both data and a shape");
        }
        for (name, kind, shape) in inputs {
            if !is_known {
                self.data.insert(name);
            }
            if self.read.insert(name) {
                self.inputs.push((name, kind, shape));
            }
        }
        for (name, array) in built {
            if self.read.insert(name) {
                self.built_in.push((name, array.clone()));
            }
        }
        for (name, array) in fixed {
            if self.read.insert(name) {
                self.fixed.push((name, array.clone()));
            }
        }
        let outputs = node.outputs.iter().filter(|name| !name.is_empty());
        self.made
            .extend(outputs.map(|name| (name.as_str(), (kind, is_known))));
        self.works |= !is_known
            && !matches!(
                node.op.as_str(),
                "Reshape"
                    | "Flatten"
                    | "Squeeze"
                    | "Unsqueeze"
                    | "Identity"
                    | "Dropout"
                    | "CastLike"
                    | rewrite::FLOATS
            );
        Ok(())
    }
}

fn node_proto(node: &Node) -> Option<NodeProto<'_>> {
    // Only of floats like others, `computed`, or of lists that are looked at in `agrees`.
    let same = matches!(
        node.op.as_str(),
        "CastLike" | rewrite::FLOATS | rewrite::SAME
    );
    // No session knows it before operator set 14, and it is about tensors without elements, which
    // are not for the GPU.
    let late = |a: &Attribute| node.opset < 14 && node.op == "Reshape" && a.name == "allowzero";
    let mut attributes = Vec::new();
    for a in (node.attributes.iter()).filter(|a| !same && !late(a)) {
        attributes.push(AttributeProto {
            name: &a.name,
            kind: a.kind,
            f: a.float,
            i: a.int,
            t: match &a.tensor {
                Some(array) => Some(TensorProto::of("", array)?),
                None => None,
            },
            g: None,
            floats: a.floats.clone(),
            ints: a.ints.clone(),
            s: &a.text,
            reference: "",
        });
    }
    Some(NodeProto {
        inputs: (node.inputs.iter().map(String::as_str))
            .take(if same { 1 } else { usize::MAX })
            .collect(),
        outputs: node.outputs.iter().map(String::as_str).collect(),
        name: node.name.as_str().into(),
        op_type: if same { "Identity" } else { &node.op },
        domain: "",
        overload: "",
        attributes,
    })
}

/// The multiplications of a graph, or the elements it moves, roughly.
pub(crate) fn work(graph: &graph::Graph) -> u64 {
    let product = |sizes: &mut dyn Iterator<Item = usize>| {
        sizes.fold(1u64, |n, size| n.saturating_mul(size as u64))
    };
    let size = |id: usize| product(&mut graph.shape(id).iter().copied());
    let each = |node: &graph::Node| match &node.op {
        Op::Identity => 0,
        Op::Conv {
            weights,
            out_channels,
            transposed,
            ..
        } => {
            let plane = if *transposed {
                size(node.inputs[0])
            } else {
                size(node.outputs[0])
            };
            let channels = match transposed {
                true => graph.shape(node.inputs[0])[1],
                false => *out_channels,
            };
            plane.saturating_mul((weights.len() / channels.max(1)) as u64)
        }
        Op::MaxPool(pool) | Op::AveragePool { pool, .. } => {
            size(node.outputs[0]).saturating_mul(product(&mut pool.kernel.into_iter()))
        }
        Op::Gemm { columns, .. } => size(node.outputs[0]).saturating_mul(*columns as u64),
        Op::MatMul => {
            let inner = graph.shape(node.inputs[0]).last().map_or(1, |d| *d as u64);
            size(node.outputs[0]).saturating_mul(inner)
        }
        Op::Product { sums, .. } => {
            size(node.outputs[0]).saturating_mul(product(&mut sums.iter().copied()))
        }
        Op::Block { axes, .. } => {
            let input = graph.shape(node.inputs[0]);
            size(node.outputs[0]).saturating_mul(product(&mut axes.iter().map(|a| input[*a])))
        }
        _ => (node.inputs.iter().map(|id| size(*id)).max().unwrap_or(0)).max(size(node.outputs[0])),
    };
    graph.nodes.iter().map(each).fold(0, u64::saturating_add)
}

/// Why a session does not take a stretch: the node it refuses, if it says so.
pub(crate) struct Refused {
    pub at: Option<usize>,
    pub why: Error,
}

/// The constant of the graph as an array of the type the model gives it.
fn array_of(value: &graph::Value, kind: ElementType) -> Option<Array> {
    let shape = value.shape.as_deref()?;
    match (value.data.as_ref()?, kind) {
        (Data::F32(data), ElementType::Float32) => Array::new(shape, data),
        (Data::I64(data), ElementType::Int64) => Array::new(shape, data),
        (Data::I64(data), ElementType::Int32) => {
            let data = data.iter().map(|v| i32::try_from(*v));
            Array::new(
                shape,
                &data.collect::<std::result::Result<Vec<_>, _>>().ok()?,
            )
        }
        (Data::Bool(data), ElementType::Bool) => Array::new(shape, data),
        _ => return None,
    }
    .ok()
}

/// The nodes of an island after the passes, to compare with what the CPU makes of them.
struct Lowered<'a> {
    graph: &'a graph::Graph,
    stretch: &'a Stretch<'a>,
    constants: HashMap<&'a str, &'a Array>,
    values: &'a HashMap<&'a str, &'a graph::Value>,
}

impl Lowered<'_> {
    /// A value that shapes and constants give.
    fn array(&self, name: &str) -> Option<Array> {
        if let Some(array) = self.constants.get(name) {
            return Some((*array).clone());
        }
        let (kind, _) = self.stretch.made.get(name).filter(|(_, known)| *known)?;
        array_of(self.values.get(name)?, *kind)
    }

    /// Whether the node, the one at `index`, gives the CPU's numbers where a session has its own
    /// arithmetic: in f32 and in integers of 64 bits, when it is compiled.
    fn agrees(&self, index: usize, node: &Node) -> bool {
        match node.op.as_str() {
            // Of the shape alone.
            "Constant" | "Shape" | "EyeLike" => return true,
            // Between the same types.
            "CastLike" => return true,
            "Resize" => return self.same_places(index, node).unwrap_or(false),
            _ => {}
        }
        let mut outputs = node.outputs.iter().filter(|name| !name.is_empty());
        if !outputs.all(|name| self.stretch.made[name.as_str()].1) {
            // An f32 holds every integer up to here, and so whether an exponent is even.
            let exact = |v: &i64| v.unsigned_abs() <= 1 << 24;
            let exponent = node.inputs.get(1).filter(|_| node.op == "Pow");
            let exponent = exponent.and_then(|name| self.values.get(name.as_str())?.data.as_ref());
            return match exponent {
                Some(Data::I64(data)) => data.iter().all(exact),
                Some(Data::U64(data)) => data.iter().all(|v| *v <= 1 << 24),
                _ => true,
            };
        }
        let given = node.inputs.iter();
        let given: Vec<_> = (given.map(|name| self.array(name).map(Value::from))).collect();
        let room = Room::new(u64::MAX);
        let call = Call {
            node,
            inputs: given.iter().map(Option::as_ref).collect(),
            room: &room,
        };
        let made = cpu::kernel(&node.op).and_then(|kernel| kernel(&call).ok());
        made.is_some_and(|made| {
            let mut pairs = node.outputs.iter().zip(&made);
            pairs.all(|(name, value)| name.is_empty() || self.array(name).as_ref() == value.array())
        })
    }

    /// Whether a Resize to the nearest takes the elements that the CPU does, which computes their
    /// places in f64: next to a half, or to a whole number, an f32 can be on the other side.
    fn same_places(&self, index: usize, node: &Node) -> Option<bool> {
        let resized = self.graph.nodes.iter().find(|n| n.source == index)?;
        let (rows, columns) = match &resized.op {
            Op::Sample { linear: true, .. } => return Some(true),
            Op::Sample { rows, columns, .. } => (Some(&rows.low), Some(&columns.low)),
            _ => (None, None),
        };
        let from = self.graph.shape(resized.inputs[0]);
        let to = self.graph.shape(resized.outputs[0]);
        let list = |index: usize| {
            let array = self.array(node.inputs.get(index)?)?;
            Some(array).filter(|array| array.len() > 0)
        };
        let scales = list(2).and_then(|array| array.to_vec::<f32>().ok());
        let text = |name: &str, default: &'static str| match attribute(node, name) {
            Some(a) => String::from_utf8(a.text.clone()).ok(),
            None => Some(default.to_string()),
        };
        let nearest = text("nearest_mode", "round_prefer_floor")?;
        let coordinates = text("coordinate_transformation_mode", "half_pixel")?;
        let same = |axis: usize, taps: Option<&Vec<usize>>| {
            let place = match attribute(node, "axes") {
                Some(axes) => (axes.ints.iter()).position(|a| a.rem_euclid(4) == axis as i64),
                None => Some(axis),
            };
            let scale = match (&scales, place) {
                (_, None) => 1.0,
                (Some(scales), Some(place)) => f64::from(scales[place]),
                (None, _) => to[axis] as f64 / from[axis] as f64,
            };
            let sizes = [from[axis], to[axis]];
            let places = cpu::nearest_places(sizes, scale, &nearest, &coordinates);
            match taps {
                Some(taps) => places == *taps,
                None => places.into_iter().eq(0..to[axis]),
            }
        };
        Some(same(2, rows) && same(3, columns))
    }
}

/// The nodes of a stretch after the passes.
pub(crate) struct Prepared {
    pub graph: graph::Graph,
    pub storage: Vec<graph::ValueId>,
    pub outputs: Vec<(String, ElementType)>,
    pub known: Vec<(String, Array)>,
}

/// Lowers the nodes of a stretch as a session does, and compares what that computes with the CPU.
pub(crate) fn prepare(graph: &Graph, stretch: &Stretch) -> std::result::Result<Prepared, Refused> {
    let refused = |at: Option<usize>| move |why: Error| Refused { at, why };
    let nodes = &graph.nodes[stretch.start..stretch.end];
    let odd = || Refused {
        at: None,
        why: Error::Unsupported("a tensor of strings".into()),
    };
    // What is read after these nodes.
    let read_later = |name: &&String| {
        !name.is_empty()
            && graph
                .last
                .get(*name)
                .is_none_or(|last| *last >= stretch.end)
    };
    let made = nodes
        .iter()
        .flat_map(|node| &node.outputs)
        .filter(read_later);
    let (mut outputs, mut known) = (Vec::new(), Vec::new());
    for name in made {
        let (kind, is_known) = stretch.made[name.as_str()];
        (if is_known { &mut known } else { &mut outputs }).push((name.clone(), kind));
    }
    let read: HashSet<&str> = (nodes.iter().flat_map(|node| &node.inputs))
        .map(String::as_str)
        .collect();
    let constants = stretch.fixed.iter().chain(&stretch.built_in);
    let constants = constants.filter(|(name, _)| read.contains(name));
    let proto = ModelProto {
        opset: nodes[0].opset,
        domains: HashMap::new(),
        masks: true,
        functions: Vec::new(),
        graph: GraphProto {
            nodes: nodes
                .iter()
                .map(node_proto)
                .collect::<Option<_>>()
                .ok_or_else(odd)?,
            initializers: (constants.map(|(name, array)| TensorProto::of(name, array)))
                .collect::<Option<_>>()
                .ok_or_else(odd)?,
            inputs: (stretch.inputs.iter())
                .filter(|(name, ..)| read.contains(name))
                .map(|(name, kind, shape)| ValueInfoProto {
                    name,
                    elem_type: match kind {
                        ElementType::Float32 => super::proto::FLOAT,
                        ElementType::Bool => BOOL,
                        // For the shape of a tensor any type will do.
                        _ => super::proto::INT32,
                    },
                    dims: Some(shape.iter().map(|d| DimProto::Value(*d as i64)).collect()),
                })
                .collect(),
            outputs: (outputs.iter())
                .map(|(name, _)| ValueInfoProto {
                    name,
                    ..Default::default()
                })
                .collect(),
            sparse: false,
        },
    };
    let at = Cell::new(None);
    let mut lowered = graph::lower_at(&proto, &at).map_err(|why| Refused { at: at.get(), why })?;
    let storage = passes::prepare(&mut lowered, &[]);
    let storage = storage.map_err(refused(lowered.at.get()))?;
    let mut values: HashMap<&str, &graph::Value> = HashMap::new();
    // Not the parts: their names are not the file's.
    for value in lowered.values.iter().filter(|value| !value.part) {
        // The passes give a value they convert the name of the first one.
        values.entry(&value.name).or_insert(value);
    }
    let constants = stretch.fixed.iter().chain(&stretch.built_in);
    let after = Lowered {
        graph: &lowered,
        stretch,
        constants: constants.map(|(name, array)| (*name, array)).collect(),
        values: &values,
    };
    let differs = |(at, node): (usize, &Node)| !after.agrees(at, node);
    if let Some(at) = nodes.iter().enumerate().position(differs) {
        let why = Error::Unsupported("the GPU's numbers would not be the CPU's".into());
        return Err(Refused { at: Some(at), why });
    }
    let mut arrays = Vec::new();
    for (name, kind) in known {
        let value = values.get(name.as_str());
        match value.and_then(|value| array_of(value, kind)) {
            Some(array) => arrays.push((name, array)),
            None => {
                let why = Error::Unsupported(format!("{name:?} is not a constant"));
                return Err(Refused { at: None, why });
            }
        }
    }
    Ok(Prepared {
        graph: lowered,
        storage,
        outputs,
        known: arrays,
    })
}

/// What the buffers of a session and the values it makes will take.
pub(crate) fn takes(
    graph: &graph::Graph,
    storage: &[graph::ValueId],
    stretch: &Stretch,
    outputs: &[(String, ElementType)],
    known: &[(String, Array)],
) -> Takes {
    let elements = |id: usize| count(graph.shape(id)).unwrap_or(usize::MAX) as u64;
    let add = |sum: u64, bytes: u64| sum.saturating_add(bytes);
    let weights: HashSet<&str> = stretch.fixed.iter().map(|(name, _)| *name).collect();
    let of_nodes = graph
        .nodes
        .iter()
        .flat_map(|n| n.inputs.iter().chain(&n.outputs));
    let ids = of_nodes.chain(&graph.inputs).chain(&graph.outputs);
    let roots: HashSet<usize> = ids.map(|id| storage[*id]).collect();
    let roots = roots.into_iter().filter(|id| {
        let value = &graph.values[*id];
        value.data.is_none() || !weights.contains(value.name.as_str())
    });
    // An input is written through a buffer of its size.
    let written = graph.inputs.iter().copied();
    let written = written.filter(|id| stretch.data.contains(graph.values[*id].name.as_str()));
    // And an output is read through one.
    let read = graph.outputs.iter().copied();
    let buffers = roots
        .chain(written)
        .chain(read)
        .map(|id| elements(id).saturating_mul(4));
    let made = graph.outputs.iter().zip(outputs).map(|(id, (_, kind))| {
        let size = super::value::element_size(*kind).unwrap_or(8);
        elements(*id).saturating_mul(size as u64)
    });
    let known = known
        .iter()
        .map(|(_, array)| array.bytes().map_or(0, <[u8]>::len) as u64);
    Takes {
        buffers: buffers.fold(0, add),
        values: made.chain(known).fold(0, add),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::proto;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn work_of(b: &ModelBuilder) -> u64 {
        let file = b.build();
        let mut graph = graph::lower(&proto::parse_model(&file).unwrap()).unwrap();
        passes::prepare(&mut graph, &[]).unwrap();
        work(&graph)
    }

    #[test]
    fn the_work_of_sums_and_products() {
        let one = |input: &[i64], op: &str, attrs: &[Attr]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", input).output("y", &[]);
            b.floats("w", &[4, 6], &[1.0; 24]);
            let inputs = if op == "Gemm" {
                &["x", "w"][..]
            } else {
                &["x"]
            };
            b.node(op, inputs, &["y"], attrs);
            work_of(&b)
        };
        assert_eq!(one(&[2, 4], "Gemm", &[]), 2 * 4 * 6);
        let axes = [Attr::Ints("axes", &[1])];
        assert_eq!(one(&[2, 4, 3], "ReduceMean", &axes), 24);
        let mut b = ModelBuilder::new(13);
        b.input("a", &[8, 16]).input("b", &[16, 32]);
        b.output("y", &[8, 32]);
        let equation = [Attr::Str("equation", "ij,jk->ik")];
        b.node("Einsum", &["a", "b"], &["y"], &equation);
        assert_eq!(work_of(&b), 8 * 16 * 32);
        // Far more than fits: the size is the file's.
        let big = 1i64 << 40;
        let pads = [big - 1; 4];
        let attrs = [
            Attr::Ints("kernel_shape", &[big; 2]),
            Attr::Ints("strides", &[big; 2]),
            Attr::Ints("pads", &pads),
        ];
        assert_eq!(one(&[1, 1, 4, 4], "MaxPool", &attrs), u64::MAX);
    }
}
