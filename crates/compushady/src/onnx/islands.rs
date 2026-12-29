//! Stretches of neighbouring nodes that a `Runner` gives to the GPU, each compiled as a small
//! `Session` for the shapes of one run and kept for the next.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::cpu::{self, Attribute, Call, Node, Room};
use super::graph::{self, Data, Op};
use super::proto::{AttributeProto, DimProto, GraphProto, ModelProto, NodeProto, TensorProto};
use super::proto::{BOOL, UINT32, UINT64, ValueInfoProto};
use super::runner::{Graph, Scope};
use super::value::{Array, Value, count};
use super::{ElementType, Session, passes};
use crate::{Buffer, BufferDesc, CopyRegion, Device, Error, HeapType, Result};

/// The most nodes of a stretch: it is looked for again after every node that is refused.
const MOST_NODES: usize = 1024;
/// The most elements of a value computed in a run that is built into an island as a constant.
const MOST_BUILT_IN: usize = 1024;
/// The compiled islands kept for one first node: one for each set of shapes.
const MOST_KEPT: usize = 4;
/// After this many runs in a row that found no compiled island, there are no more tries.
const MOST_MISSES: u32 = 8;
/// The compiled islands of one set of shapes that wait for a run: more were for as many threads.
const MOST_IDLE: usize = 2;
const NO_ROOM: &str = "more memory than the run may take";

/// A value of a run: in the memory of the CPU, on the GPU, or both. Its clones share the two.
#[derive(Clone)]
pub(crate) struct Slot {
    cpu: Arc<OnceLock<Value>>,
    gpu: Arc<Mutex<Option<Held>>>,
    /// The same in every run: an initializer, or what a Constant gives.
    fixed: bool,
}

/// A tensor in a buffer of an island, which lives as long as something reads it.
#[derive(Clone)]
struct Held {
    buffer: Buffer,
    element_type: ElementType,
    shape: Vec<usize>,
    _island: Arc<Lent>,
}

impl From<Value> for Slot {
    fn from(value: Value) -> Slot {
        Slot {
            cpu: Arc::new(OnceLock::from(value)),
            gpu: Arc::default(),
            fixed: false,
        }
    }
}

impl Slot {
    pub fn fixed(value: Value) -> Slot {
        Slot {
            fixed: true,
            ..Slot::from(value)
        }
    }

    /// The value, which `Gpu::fetch` has brought to the CPU if it was not there.
    pub fn value(&self) -> &Value {
        self.cpu.get().expect("fetched before it is read")
    }

    pub fn bytes(&self) -> u64 {
        match (self.cpu.get(), &*self.gpu.lock().unwrap()) {
            (Some(value), _) => value.bytes(),
            (None, Some(held)) => {
                let size = super::value::element_size(held.element_type).unwrap_or(8);
                count(&held.shape).unwrap_or(0) as u64 * size as u64
            }
            (None, None) => 0,
        }
    }

    /// The type and the shape, of a tensor.
    fn tensor(&self) -> Option<(ElementType, Vec<usize>)> {
        if let Some(value) = self.cpu.get() {
            let array = value.array()?;
            return Some((array.element_type(), array.shape().to_vec()));
        }
        let held = self.gpu.lock().unwrap();
        held.as_ref().map(|h| (h.element_type, h.shape.clone()))
    }

    fn on_cpu(&self) -> Option<&Array> {
        self.cpu.get()?.array()
    }

    /// Whether a buffer of 32-bit integers holds it. One that is on the GPU came from such a buffer.
    fn fits(&self) -> bool {
        let array = self.on_cpu();
        let array = array.filter(|a| a.element_type() == ElementType::Int64);
        let bytes = array.and_then(Array::bytes).unwrap_or_default();
        let mut numbers = bytes.as_chunks::<8>().0.iter();
        numbers.all(|v| i32::try_from(i64::from_le_bytes(*v)).is_ok())
    }
}

/// A compiled island and the buffers its inputs are written through.
struct Compiled {
    session: Session,
    uploads: Vec<Option<Buffer>>,
}

/// What a stretch of nodes became for one set of shapes.
struct Entry {
    /// The nodes that were asked for, and those of them that this is about.
    asked: usize,
    end: usize,
    inputs: Vec<(ElementType, Vec<usize>)>,
    built_in: Vec<Array>,
    what: What,
}

enum What {
    /// These nodes run on the CPU.
    Cpu(String),
    Gpu {
        /// The outputs of the session, and their types in the model.
        outputs: Vec<(String, ElementType)>,
        /// Outputs that shapes and constants gave when it was compiled.
        known: Vec<(String, Array)>,
        takes: Takes,
        /// Those no run uses now.
        idle: Vec<Compiled>,
    },
}

/// The bytes of an island.
#[derive(Clone, Copy, Default)]
struct Takes {
    /// Of its buffers, without the weights: they are kept to the end of the run.
    buffers: u64,
    /// Of the values it makes, as the run counts them.
    values: u64,
}

impl Takes {
    fn all(self) -> u64 {
        self.buffers.saturating_add(self.values)
    }
}

#[derive(Default)]
struct Place {
    /// The last one used is the last.
    entries: Vec<Entry>,
    misses: u32,
}

/// The islands of a `Runner`, by the number of their first node.
pub(crate) struct Islands {
    device: Device,
    least_work: u64,
    places: Mutex<HashMap<usize, Place>>,
    /// How many sessions were compiled.
    pub compiled: AtomicU64,
}

/// An island in use by a run, which gives it back.
struct Lent {
    compiled: Option<Compiled>,
}

/// The islands during one run.
pub(crate) struct Gpu<'a> {
    islands: &'a Islands,
    block: bool,
    /// The bytes of the buffers that this run has in use.
    held: Cell<u64>,
    lent: RefCell<Vec<(usize, Key, Arc<Lent>)>>,
}

type Key = (usize, Vec<(ElementType, Vec<usize>)>, Vec<Array>);

/// What became of the nodes up to `end`.
pub(crate) struct Island<'g> {
    pub end: usize,
    /// What they computed; `None` if they are for the CPU.
    pub made: Option<Vec<(&'g str, Slot)>>,
    /// Why they are for the CPU.
    pub why: String,
}

/// Neighbouring nodes that a session may take.
struct Stretch<'g> {
    end: usize,
    /// Read from outside: tensors for the buffers, those built in, and those of the file.
    inputs: Vec<(&'g str, ElementType, Vec<usize>)>,
    built_in: Vec<(&'g str, Array)>,
    fixed: Vec<(&'g str, Array)>,
    /// Those of `inputs` that a node reads for more than their shape.
    data: HashSet<&'g str>,
    /// The types of what the nodes make, and whether shapes and constants give it.
    made: HashMap<&'g str, (ElementType, bool)>,
    /// A node does more than give a tensor another shape.
    works: bool,
    /// Why the node at `end` is not one of them.
    why: String,
}

/// Inputs that a session needs when it is compiled.
fn constant_inputs(op: &str) -> std::ops::Range<usize> {
    match op {
        "Reshape" | "Expand" | "Squeeze" | "Unsqueeze" | "Split" => 1..2,
        "ReduceMean" | "ReduceMax" | "ReduceL2" => 1..2,
        "Dropout" | "Clip" => 1..3,
        "Slice" => 1..5,
        "Pad" | "Resize" => 1..4,
        "Where" => 0..1,
        "Range" | "Equal" => 0..3,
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
    let held = |kind: &ElementType| matches!(kind, Float32 | Int32 | Int64);
    let all = |wanted: ElementType| inputs.iter().flatten().all(|(kind, _)| *kind == wanted);
    let set = |name: &str| attribute(node, name).is_some_and(|a| a.int != 0);
    match node.op.as_str() {
        "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Identity" | "Dropout" | "Transpose"
        | "Slice" | "Split" | "Expand" | "Gather" => kind(0).filter(held),
        "Concat" => kind(0).filter(held).filter(|kind| all(*kind)),
        "Where" => kind(1).filter(held).filter(|a| kind(2) == Some(*a)),
        "Add" | "Sub" | "Mul" | "Max" | "Min" => {
            let numbers = kind(0).filter(|kind| matches!(kind, Float32 | Int32));
            numbers.filter(|kind| all(*kind))
        }
        // Integers: what a division by 0 gives differs.
        "Div" | "Mod" => all(Float32).then_some(Float32),
        "Pow" | "Clip" | "Resize" | "ReduceMean" | "ReduceMax" | "ReduceL2" => {
            kind(0).filter(|kind| *kind == Float32)
        }
        "Pad" => kind(0).filter(|kind| *kind == Float32),
        // Floats beyond int32, and all of int64, are cut on the GPU.
        "Cast" => (attribute(node, "to"))
            .is_some_and(|to| to.int == i64::from(super::proto::FLOAT))
            .then_some(Float32)
            .filter(|_| kind(0).is_some_and(|kind| held(&kind))),
        // The two count the last window differently.
        "AveragePool" if set("ceil_mode") && set("count_include_pad") => None,
        "Conv" | "ConvTranspose" | "MaxPool" | "AveragePool" | "GlobalAveragePool" | "Gemm"
        | "Relu" | "Sigmoid" | "HardSigmoid" | "HardSwish" | "LeakyRelu" | "Tanh" | "Sqrt"
        | "Exp" | "Log" | "Erf" | "Reciprocal" | "Softplus" | "Softmax" | "MatMul" | "Einsum"
        | "BatchNormalization" => all(Float32).then_some(Float32),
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
        _ if !inputs.iter().flatten().all(|(_, known)| *known) => return None,
        "ConstantOfShape" => match attribute(node, "value").and_then(|a| a.tensor.as_ref()) {
            Some(value) => Some(value.element_type()),
            None => Some(ElementType::Float32),
        },
        "Equal" => Some(ElementType::Bool),
        "Cast" => to("to"),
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
    fn new(graph: &'g Graph, start: usize, scope: &Scope) -> Stretch<'g> {
        let mut stretch = Stretch {
            end: start,
            inputs: Vec::new(),
            built_in: Vec::new(),
            fixed: Vec::new(),
            data: HashSet::new(),
            made: HashMap::new(),
            works: false,
            why: String::new(),
        };
        let mut read = HashSet::new();
        for node in graph.nodes[start..].iter().take(MOST_NODES) {
            if let Err(why) = stretch.add(node, scope, &mut read) {
                stretch.why = why.to_string();
                break;
            }
            stretch.end += 1;
        }
        stretch
    }

    /// Adds a node, or says why not and leaves all as it was.
    fn add(
        &mut self,
        node: &'g Node,
        scope: &Scope,
        read: &mut HashSet<&'g str>,
    ) -> std::result::Result<(), &'static str> {
        if node.op == "If" {
            return Err("an If");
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
        let (constants, weights) = (constant_inputs(&node.op), weight_inputs(&node.op));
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
                let array = slot
                    .on_cpu()
                    .ok_or("a shape or a bound that is on the GPU")?;
                if !built_in(&kind) || array.len() > MOST_BUILT_IN {
                    return Err("a computed input that a session needs as a constant");
                }
                built.push((name, array));
                kinds.push(Some((kind, true)));
                continue;
            }
            if shape.contains(&0) {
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
        if !is_known
            && inputs.iter().any(|(_, kind, _)| {
                !matches!(
                    kind,
                    ElementType::Float32 | ElementType::Int32 | ElementType::Int64
                )
            })
        {
            return Err("this operator, or these element types");
        }
        let mut data = inputs.iter().filter(|_| !is_known).map(|(name, ..)| name);
        if data.any(|name| !self.data.contains(name) && !scope.get(name).is_some_and(Slot::fits)) {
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
            if read.insert(name) {
                self.inputs.push((name, kind, shape));
            }
        }
        for (name, array) in built {
            if read.insert(name) {
                self.built_in.push((name, array.clone()));
            }
        }
        for (name, array) in fixed {
            if read.insert(name) {
                self.fixed.push((name, array.clone()));
            }
        }
        let outputs = node.outputs.iter().filter(|name| !name.is_empty());
        self.made
            .extend(outputs.map(|name| (name.as_str(), (kind, is_known))));
        self.works |= !is_known
            && !matches!(
                node.op.as_str(),
                "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Identity" | "Dropout"
            );
        Ok(())
    }
}

fn node_proto(node: &Node) -> Option<NodeProto<'_>> {
    let mut attributes = Vec::new();
    for a in &node.attributes {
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
        });
    }
    Some(NodeProto {
        inputs: node.inputs.iter().map(String::as_str).collect(),
        outputs: node.outputs.iter().map(String::as_str).collect(),
        name: node.name.as_str().into(),
        op_type: &node.op,
        domain: "",
        attributes,
    })
}

/// The multiplications of a graph, or the elements it moves, roughly.
fn work(graph: &graph::Graph) -> u64 {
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
struct Refused {
    at: Option<usize>,
    why: Error,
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
        let room = Room {
            left: Cell::new(u64::MAX),
        };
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

struct Built {
    outputs: Vec<(String, ElementType)>,
    known: Vec<(String, Array)>,
    takes: Takes,
    /// `None` too when there is nothing to compute, or no room for it.
    compiled: Option<Compiled>,
}

impl Islands {
    pub fn new(device: Device, least_work: u64) -> Islands {
        Islands {
            device,
            least_work,
            places: Mutex::default(),
            compiled: AtomicU64::new(0),
        }
    }

    /// The places, also after a panic of a thread that had them: nothing is left half done there.
    fn places(&self) -> MutexGuard<'_, HashMap<usize, Place>> {
        self.places.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn start(&self, block: bool) -> Gpu<'_> {
        Gpu {
            islands: self,
            block,
            held: Cell::new(0),
            lent: RefCell::default(),
        }
    }

    /// Compiles the nodes from `start` to before `end`, if that takes at most `free` bytes.
    /// `Ok(Err)` is a reason that holds for all of them.
    fn compile(
        &self,
        graph: &Graph,
        start: usize,
        end: usize,
        stretch: &Stretch,
        free: u64,
    ) -> std::result::Result<std::result::Result<Built, String>, Refused> {
        let refused = |at: Option<usize>| move |why: Error| Refused { at, why };
        let nodes = &graph.nodes[start..end];
        let odd = || Refused {
            at: None,
            why: Error::Unsupported("a tensor of strings".into()),
        };
        // What is read after these nodes.
        let read_later = |name: &&String| {
            !name.is_empty() && graph.last.get(*name).is_none_or(|last| *last >= end)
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
        let mut lowered =
            graph::lower_at(&proto, &at).map_err(|why| Refused { at: at.get(), why })?;
        let storage = passes::prepare(&mut lowered, &[]);
        let storage = storage.map_err(refused(lowered.at.get()))?;
        let mut values: HashMap<&str, &graph::Value> = HashMap::new();
        for value in &lowered.values {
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
        let takes = takes(&lowered, &storage, stretch, &outputs, &arrays);
        let mut built = Built {
            outputs,
            known: arrays,
            takes,
            compiled: None,
        };
        if built.outputs.is_empty() {
            return Ok(Ok(built));
        }
        let work = work(&lowered);
        if work < self.least_work {
            return Ok(Err(format!("too little work for the GPU: {work}")));
        }
        if built.takes.all() > free {
            return Ok(Ok(built));
        }
        lowered.at.set(None);
        let session = Session::compile(&self.device, &lowered, &storage);
        let session = match session {
            Ok(session) => session,
            Err(why @ Error::DeviceLost { .. }) => return Err(Refused { at: None, why }),
            Err(why) => {
                return Err(Refused {
                    at: lowered.at.get(),
                    why,
                });
            }
        };
        self.compiled.fetch_add(1, Ordering::Relaxed);
        let uploads = session.inputs().map(|_| None).collect();
        built.compiled = Some(Compiled { session, uploads });
        Ok(Ok(built))
    }
}

/// What the buffers of a session and the values it makes will take.
fn takes(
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
    let buffers = roots
        .chain(written)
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

impl Gpu<'_> {
    /// Runs the nodes from `start` on that the GPU can take together, or says which cannot.
    pub fn island<'g>(
        &self,
        graph: &'g Graph,
        start: usize,
        scope: &Scope,
        room: &Room,
    ) -> Result<Island<'g>> {
        let cpu = |end: usize, why: String| Island {
            end,
            made: None,
            why,
        };
        let stretch = Stretch::new(graph, start, scope);
        if stretch.end == start {
            return Ok(cpu(start + 1, stretch.why));
        }
        let on_gpu = |name: &str| scope.get(name).is_some_and(|slot| slot.cpu.get().is_none());
        let computes = stretch.made.values().any(|(_, known)| !known);
        let moves = stretch.inputs.iter().any(|(name, ..)| on_gpu(name));
        if !moves && !(computes && stretch.works) {
            return Ok(cpu(stretch.end, "nothing to compute on the GPU".into()));
        }
        let free = room.left.get().saturating_sub(self.held.get());
        let place = graph.first + start;
        let shapes: Vec<_> = stretch
            .inputs
            .iter()
            .map(|(_, k, s)| (*k, s.clone()))
            .collect();
        let constants: Vec<_> = stretch.built_in.iter().map(|(_, a)| a.clone()).collect();
        let is =
            |e: &Entry| e.asked == stretch.end && e.inputs == shapes && e.built_in == constants;
        let mut found = None;
        {
            let mut places = self.islands.places();
            let here = places.entry(place).or_default();
            if let Some(at) = here.entries.iter().position(is) {
                here.misses = 0;
                let entry = here.entries.remove(at);
                here.entries.push(entry);
                let entry = here.entries.last_mut().unwrap();
                match &mut entry.what {
                    What::Cpu(why) => return Ok(cpu(entry.end, why.clone())),
                    What::Gpu { takes, .. } if takes.all() > free => {
                        return Ok(cpu(entry.end, NO_ROOM.into()));
                    }
                    What::Gpu {
                        outputs,
                        known,
                        takes,
                        idle,
                    } => {
                        let compiled = idle.pop();
                        if compiled.is_some() || outputs.is_empty() {
                            let built = Built {
                                outputs: outputs.clone(),
                                known: known.clone(),
                                takes: *takes,
                                compiled,
                            };
                            found = Some((entry.end, built));
                        }
                    }
                }
            } else {
                here.misses = here.misses.saturating_add(1);
                if here.misses > MOST_MISSES {
                    return Ok(cpu(stretch.end, "its shapes change with every run".into()));
                }
            }
        }
        let (end, built) = match found {
            Some(found) => found,
            None => {
                let mut end = stretch.end;
                let (end, what) = loop {
                    match self.islands.compile(graph, start, end, &stretch, free) {
                        Ok(Ok(built)) => break (end, Ok(built)),
                        Ok(Err(why)) => break (end, Err(why)),
                        Err(Refused {
                            why: why @ Error::DeviceLost { .. },
                            ..
                        }) => {
                            return Err(why);
                        }
                        Err(refused) => {
                            // Without a node to blame, the first half.
                            let count =
                                refused.at.unwrap_or((end - start) / 2).min(end - start - 1);
                            if count == 0 {
                                break (start + 1, Err(refused.why.to_string()));
                            }
                            end = start + count;
                        }
                    }
                };
                let mut places = self.islands.places();
                let here = places.entry(place).or_default();
                if !here.entries.iter().any(is) {
                    if here.entries.len() == MOST_KEPT {
                        here.entries.remove(0);
                    }
                    here.entries.push(Entry {
                        asked: stretch.end,
                        end,
                        inputs: shapes.clone(),
                        built_in: constants.clone(),
                        what: match &what {
                            Err(why) => What::Cpu(why.clone()),
                            Ok(built) => What::Gpu {
                                outputs: built.outputs.clone(),
                                known: built.known.clone(),
                                takes: built.takes,
                                idle: vec![],
                            },
                        },
                    });
                }
                match what {
                    Err(why) => return Ok(cpu(end, why)),
                    Ok(built) if built.takes.all() > free => return Ok(cpu(end, NO_ROOM.into())),
                    Ok(built) => (end, built),
                }
            }
        };
        // The names, and whether it is a Constant that makes the value.
        let names: HashMap<&str, (&'g str, bool)> = (graph.nodes[start..end].iter())
            .flat_map(|node| node.outputs.iter().map(move |name| (name, node)))
            .map(|(name, node)| (name.as_str(), (name.as_str(), node.op == "Constant")))
            .collect();
        let mut made: Vec<(&'g str, Slot)> = Vec::new();
        for (name, array) in built.known {
            let (name, constant) = names[name.as_str()];
            let slot = if constant { Slot::fixed } else { Slot::from };
            made.push((name, slot(array.into())));
        }
        if let Some(compiled) = built.compiled {
            self.held
                .set(self.held.get().saturating_add(built.takes.buffers));
            let lent = self.run(compiled, scope, &stretch.data)?;
            let session = &lent
                .compiled
                .as_ref()
                .expect("given back at the end")
                .session;
            for (name, element_type) in built.outputs {
                let tensor = session.output(&name)?;
                let held = Held {
                    buffer: tensor.buffer().clone(),
                    element_type,
                    shape: tensor.shape().to_vec(),
                    _island: lent.clone(),
                };
                let slot = Slot {
                    cpu: Arc::default(),
                    gpu: Arc::new(Mutex::new(Some(held))),
                    fixed: false,
                };
                made.push((names[name.as_str()].0, slot));
            }
            let key = (stretch.end, shapes, constants);
            self.lent.borrow_mut().push((place, key, lent));
        }
        Ok(Island {
            end,
            made: Some(made),
            why: String::new(),
        })
    }

    /// Fills the inputs of a session and submits it.
    fn run(
        &self,
        mut compiled: Compiled,
        scope: &Scope,
        data: &HashSet<&str>,
    ) -> Result<Arc<Lent>> {
        let device = &self.islands.device;
        let mut list = device.create_command_list()?;
        let mut written = Vec::new();
        let Compiled { session, uploads } = &mut compiled;
        for ((name, tensor), upload) in session.inputs().zip(uploads) {
            if !data.contains(name) {
                continue;
            }
            let slot = scope.get(name).expect("read by the stretch");
            if let Some(held) = &*slot.gpu.lock().unwrap() {
                list.copy(&held.buffer, tensor.buffer(), &CopyRegion::default())?;
                continue;
            }
            let array = slot.on_cpu().expect("a tensor on one of the two");
            let narrow: Vec<u8>;
            let bytes = match array.element_type() {
                ElementType::Int64 => {
                    let numbers = array.to_vec::<i64>()?;
                    narrow = (numbers.iter())
                        .flat_map(|v| (*v as i32).to_le_bytes())
                        .collect();
                    &narrow
                }
                _ => array.bytes().expect("no strings"),
            };
            let staging = match upload {
                Some(staging) => staging,
                None => upload.insert(device.create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    heap_type: HeapType::Upload,
                    ..Default::default()
                })?),
            };
            staging.upload(bytes, 0)?;
            list.copy(staging, tensor.buffer(), &CopyRegion::default())?;
            written.push((
                slot,
                tensor.buffer().clone(),
                array.element_type(),
                array.shape().to_vec(),
            ));
        }
        session.record(&mut list)?;
        device.submit(list)?;
        let lent = Arc::new(Lent {
            compiled: Some(compiled),
        });
        // Another island that reads them copies them on the GPU.
        for (slot, buffer, element_type, shape) in written {
            *slot.gpu.lock().unwrap() = Some(Held {
                buffer,
                element_type,
                shape,
                _island: lent.clone(),
            });
        }
        Ok(lent)
    }

    /// Brings values to the CPU, those that are not there.
    pub async fn fetch(&self, slots: impl Iterator<Item = &Slot>) -> Result<()> {
        let device = &self.islands.device;
        let mut waiting: Vec<(&Slot, Held, Buffer)> = Vec::new();
        let mut list = None;
        for slot in slots {
            let same = |(other, ..): &(&Slot, Held, Buffer)| Arc::ptr_eq(&other.cpu, &slot.cpu);
            if slot.cpu.get().is_some() || waiting.iter().any(same) {
                continue;
            }
            let held = slot
                .gpu
                .lock()
                .unwrap()
                .clone()
                .expect("a value is somewhere");
            let staging = device.create_buffer(BufferDesc {
                size: held.buffer.size(),
                heap_type: HeapType::Readback,
                ..Default::default()
            })?;
            let list = match &mut list {
                Some(list) => list,
                None => list.insert(device.create_command_list()?),
            };
            list.copy(&held.buffer, &staging, &CopyRegion::default())?;
            waiting.push((slot, held, staging));
        }
        let Some(list) = list else {
            return Ok(());
        };
        let fence = device.submit(list)?;
        if self.block {
            Device::finish(fence)?;
        } else {
            fence.await?;
        }
        for (slot, held, staging) in waiting {
            let bytes = match self.block {
                true => staging.readback(0, 0)?,
                false => staging.readback_async(0, 0).await?,
            };
            let bytes = match held.element_type {
                ElementType::Int64 => (bytes.as_chunks::<4>().0.iter())
                    .flat_map(|v| i64::from(i32::from_le_bytes(*v)).to_le_bytes())
                    .collect(),
                _ => bytes,
            };
            let array = Array::from_bytes(held.element_type, &held.shape, bytes)?;
            slot.cpu.set(array.into()).expect("empty until now");
        }
        Ok(())
    }
}

impl Drop for Gpu<'_> {
    /// Gives the islands back for the next run. By now no value of the run is on the GPU.
    fn drop(&mut self) {
        let mut places = self.islands.places();
        for (place, (asked, inputs, built_in), lent) in self.lent.get_mut().drain(..) {
            let Ok(mut lent) = Arc::try_unwrap(lent) else {
                continue;
            };
            let Some(here) = places.get_mut(&place) else {
                continue;
            };
            let entry = here
                .entries
                .iter_mut()
                .find(|e| e.asked == asked && e.inputs == inputs && e.built_in == built_in);
            if let Some(Entry {
                what: What::Gpu { idle, .. },
                ..
            }) = entry
                && idle.len() < MOST_IDLE
            {
                idle.extend(lent.compiled.take());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::fake;
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::{Model, Runner, RunnerOptions, proto};

    fn graph(b: &ModelBuilder) -> Graph {
        let file = b.build();
        Graph::new(&proto::parse_model(&file).unwrap().graph, 13).unwrap()
    }

    fn floats(shape: &[usize]) -> Slot {
        let data = vec![1.0f32; shape.iter().product()];
        Slot::from(Value::from(Array::new(shape, &data).unwrap()))
    }

    /// `run` with the graph's inputs, each of this shape.
    fn with_scope<T>(graph: &Graph, shape: &[usize], run: impl FnOnce(&Scope) -> T) -> T {
        run(&graph.scope(vec![floats(shape)], None))
    }

    fn free(bytes: u64) -> Room {
        Room {
            left: Cell::new(bytes),
        }
    }

    fn relu() -> ModelBuilder {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Relu", &["x"], &["y"], &[]);
        b
    }

    #[test]
    fn a_stretch_is_at_most_so_long() {
        let mut b = ModelBuilder::new(13);
        let names: Vec<String> = (0..=2 * MOST_NODES).map(|i| format!("v{i}")).collect();
        b.input("v0", &[-1]).output(names.last().unwrap(), &[-1]);
        for pair in names.windows(2) {
            b.node("Relu", &[&pair[0]], &[&pair[1]], &[]);
        }
        let graph = graph(&b);
        with_scope(&graph, &[2], |scope| {
            assert_eq!(Stretch::new(&graph, 0, scope).end, MOST_NODES);
            assert_eq!(Stretch::new(&graph, 1500, scope).end, 1500);
        });
    }

    #[test]
    fn islands_for_two_wait_after_a_run_of_many() {
        let (device, _) = fake(None);
        let graph = graph(&relu());
        let islands = Islands::new(device, 0);
        with_scope(&graph, &[2], |scope| {
            let runs: Vec<Gpu> = (0..4).map(|_| islands.start(true)).collect();
            for gpu in &runs {
                let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
                assert!(island.made.is_some(), "{}", island.why);
            }
            // The input's copy on the GPU is of the last of them.
            drop(scope.get("x").unwrap().gpu.lock().unwrap().take());
        });
        let places = islands.places();
        let What::Gpu { idle, .. } = &places[&0].entries[0].what else {
            panic!("on the CPU")
        };
        assert_eq!(idle.len(), MOST_IDLE);
    }

    #[test]
    fn a_panic_elsewhere_does_not_stop_the_islands() {
        let (device, _) = fake(None);
        let islands = Islands::new(device, 0);
        std::thread::scope(|scope| {
            let thread = scope.spawn(|| {
                let _places = islands.places.lock().unwrap();
                panic!("on purpose, with the lock");
            });
            assert!(thread.join().is_err());
        });
        assert!(islands.places.is_poisoned());
        let graph = graph(&relu());
        with_scope(&graph, &[2], |scope| {
            let gpu = islands.start(true);
            let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
            assert!(island.made.is_some());
        });
    }

    #[test]
    fn a_lost_device_is_an_error_of_the_run() {
        let (device, log) = fake(None);
        let model = Model::load(&relu().build()).unwrap();
        let options = RunnerOptions::default().device(&device).gpu_work(0);
        let runner = Runner::new(&model, options).unwrap();
        log.lock().unwrap().lose_on_submit = true;
        let x = Array::new(&[1], &[1.0f32]).unwrap();
        let error = runner.run(&[("x", x.into())]).unwrap_err();
        assert!(matches!(error, Error::DeviceLost { .. }), "{error}");
    }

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
