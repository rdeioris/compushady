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
const NOTHING: &str = "nothing to compute on the GPU";
const NEW_SHAPES: &str = "its shapes change with every run";

/// A value of a run: in the memory of the CPU, on the GPU, or both. Its clones share them.
#[derive(Clone)]
pub(crate) struct Slot {
    cpu: Arc<OnceLock<Value>>,
    gpu: Arc<Mutex<Option<Held>>>,
    /// What `fits` has found.
    fits: Arc<OnceLock<bool>>,
    /// The same in every run: an initializer, or what a Constant gives. An island has it built in,
    /// and does not look at it again.
    fixed: bool,
}

/// A tensor in a buffer of an island, which lives as long as something reads it.
#[derive(Clone)]
struct Held {
    buffer: Buffer,
    element_type: ElementType,
    shape: Vec<usize>,
    /// Where the CPU reads it, of what an island has made: the rest is on the CPU too.
    readback: Option<Buffer>,
    _island: Arc<Lent>,
}

impl From<Value> for Slot {
    fn from(value: Value) -> Slot {
        Slot {
            cpu: Arc::new(OnceLock::from(value)),
            gpu: Arc::default(),
            fits: Arc::default(),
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

    /// The value as an If gives it: the other branch gives another one.
    pub fn of_this_run(self) -> Slot {
        if !self.fixed {
            return self;
        }
        // Not with the place on the GPU, which would outlive the run.
        Slot {
            gpu: Arc::default(),
            fixed: false,
            ..self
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

    /// Whether it is a tensor of this type and shape.
    fn is(&self, kind: ElementType, shape: &[usize]) -> bool {
        if let Some(value) = self.cpu.get() {
            let array = value.array();
            return array.is_some_and(|a| a.element_type() == kind && a.shape() == shape);
        }
        let held = self.gpu.lock().unwrap();
        (held.as_ref()).is_some_and(|h| h.element_type == kind && h.shape == shape)
    }

    fn on_cpu(&self) -> Option<&Array> {
        self.cpu.get()?.array()
    }

    pub fn only_on_gpu(&self) -> bool {
        self.cpu.get().is_none()
    }

    /// Whether a buffer of 32-bit integers holds it. One that is on the GPU came from such a buffer.
    fn fits(&self) -> bool {
        *self.fits.get_or_init(|| {
            let array = self.on_cpu();
            let array = array.filter(|a| a.element_type() == ElementType::Int64);
            let bytes = array.and_then(Array::bytes).unwrap_or_default();
            let mut numbers = bytes.as_chunks::<8>().0.iter();
            numbers.all(|v| i32::try_from(i64::from_le_bytes(*v)).is_ok())
        })
    }
}

/// A compiled island and the buffers it is written and read through, made by its first run.
struct Compiled {
    session: Session,
    uploads: Vec<Upload>,
    /// For each output of the session.
    readbacks: Vec<Option<Buffer>>,
}

/// For an input of a session.
struct Upload {
    /// It is read for more than its shape.
    data: bool,
    buffer: Option<Buffer>,
}

/// What some nodes read from outside, the values of the file apart: what became of them holds for
/// all that is alike.
struct Key {
    /// Tensors, and whether they are read for more than their shape.
    inputs: Vec<(String, ElementType, Vec<usize>, bool)>,
    built_in: Vec<(String, Array)>,
}

impl Key {
    fn matches(&self, scope: &Scope) -> bool {
        let like = |(name, kind, shape, data): &(String, ElementType, Vec<usize>, bool)| {
            let slot = scope.get(name);
            slot.is_some_and(|slot| slot.is(*kind, shape) && (!data || slot.fits()))
        };
        let same =
            |(name, array): &(String, Array)| scope.get(name).and_then(Slot::on_cpu) == Some(array);
        self.inputs.iter().all(like) && self.built_in.iter().all(same)
    }
}

/// What the nodes from a place to before `end` became for one set of shapes.
struct Entry {
    id: u64,
    end: usize,
    key: Key,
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
        /// Worth it also when all that it reads is on the CPU.
        works: bool,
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
    misses: Misses,
    /// Why no session takes the first node itself, by what it reads.
    refused: Vec<(Key, String)>,
    refusals: Misses,
}

/// Runs in a row that found nothing kept. Those that were under way when one was counted are not
/// counted too: they could not have found what it left.
#[derive(Default)]
struct Misses {
    count: u32,
    until: u64,
}

impl Misses {
    fn add(&mut self, islands: &Islands, run: u64) {
        if run > self.until {
            self.count = self.count.saturating_add(1);
            self.until = islands.runs.load(Ordering::Relaxed);
        }
    }

    fn too_many(&self) -> bool {
        self.count >= MOST_MISSES
    }
}

impl Place {
    fn refuse(&mut self, key: Key, why: String) {
        if self.refused.len() == MOST_KEPT {
            self.refused.remove(0);
        }
        self.refused.push((key, why));
    }
}

/// The islands of a `Runner`, by the number of their first node.
pub(crate) struct Islands {
    device: Device,
    least_work: u64,
    places: Mutex<HashMap<usize, Place>>,
    /// How many runs have started, and how many entries there were.
    runs: AtomicU64,
    entries: AtomicU64,
    /// How many sessions were compiled.
    pub compiled: AtomicU64,
    /// How many nodes were looked at to find them.
    pub walked: AtomicU64,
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
    lent: RefCell<Vec<Loan>>,
    /// The number of the run.
    run: u64,
    /// Nodes that a session has refused in this run, before the run came to them, and why.
    refused: RefCell<HashMap<usize, String>>,
    /// The CPU has begun to read what is on the GPU, and not ended.
    reading: Cell<bool>,
}

/// A place and the number of its entry, whose island it is.
type Loan = (usize, u64, Arc<Lent>);

/// The nodes before this one stay on the CPU, and why.
type Stay = (usize, String);

/// An island to run: the number of its entry, and the nodes up to `end`.
struct Found {
    id: u64,
    end: usize,
    built: Built,
}

/// What earlier runs have found about a place.
enum Kept {
    Nothing,
    Ready(Found),
    /// An entry, whose islands are all in use, and its end.
    Busy(u64, usize),
    Cpu(Stay),
    /// Too many runs in a row had other shapes.
    Changing,
}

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
    start: usize,
    end: usize,
    /// Read from outside: tensors for the buffers, those built in, and those of the file.
    inputs: Vec<(&'g str, ElementType, Vec<usize>)>,
    built_in: Vec<(&'g str, Array)>,
    fixed: Vec<(&'g str, Array)>,
    /// Those of `inputs` that a node reads for more than their shape.
    data: HashSet<&'g str>,
    /// The names in the three.
    read: HashSet<&'g str>,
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
    fn new(start: usize) -> Stretch<'g> {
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
            why: String::new(),
        }
    }

    /// Adds nodes up to `end`, or to one that cannot be added.
    fn grow(&mut self, graph: &'g Graph, scope: &Scope, end: usize) {
        while self.end < end && self.why.is_empty() {
            match self.add(&graph.nodes[self.end], scope) {
                Ok(()) => self.end += 1,
                Err(why) => self.why = why.to_string(),
            }
        }
    }

    /// Whether it is worth it also when all that it reads is on the CPU.
    fn works(&self) -> bool {
        self.works && self.made.values().any(|(_, known)| !known)
    }

    fn key(&self) -> Key {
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

    /// Whether the node, `at` places after the first, reads what an earlier one gives as a
    /// constant: on its own it reads a tensor, and a session may take it.
    fn reads_known(&self, graph: &Graph, at: usize) -> bool {
        let nodes = &graph.nodes[self.start..self.start + at];
        let constant = |name: &str| {
            let made = |n: &Node| n.op == "Constant" && n.outputs.iter().any(|o| o == name);
            nodes.iter().any(made)
        };
        let mut names = graph.nodes[self.start + at].inputs.iter();
        names.any(|name| {
            let made = self.made.get(name.as_str());
            made.is_some_and(|(_, known)| *known) && !constant(name)
        })
    }

    /// Adds a node, or says why not and leaves all as it was.
    fn add(&mut self, node: &'g Node, scope: &Scope) -> std::result::Result<(), &'static str> {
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

/// The nodes of a stretch after the passes.
struct Prepared {
    graph: graph::Graph,
    storage: Vec<graph::ValueId>,
    outputs: Vec<(String, ElementType)>,
    known: Vec<(String, Array)>,
}

/// Lowers the nodes of a stretch as a session does, and compares what that computes with the CPU.
fn prepare(graph: &Graph, stretch: &Stretch) -> std::result::Result<Prepared, Refused> {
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
    let mut lowered = graph::lower_at(&proto, &at).map_err(|why| Refused { at: at.get(), why })?;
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
    Ok(Prepared {
        graph: lowered,
        storage,
        outputs,
        known: arrays,
    })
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
            runs: AtomicU64::new(0),
            entries: AtomicU64::new(0),
            compiled: AtomicU64::new(0),
            walked: AtomicU64::new(0),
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
            run: self.runs.fetch_add(1, Ordering::Relaxed) + 1,
            refused: RefCell::default(),
            reading: Cell::new(false),
        }
    }

    /// Compiles a stretch, if that takes at most `free` bytes. `Ok(Err)` is a reason that holds
    /// for all of it.
    fn compile(
        &self,
        graph: &Graph,
        stretch: &Stretch,
        free: u64,
    ) -> std::result::Result<std::result::Result<Built, String>, Refused> {
        let Prepared {
            graph: lowered,
            storage,
            outputs,
            known,
        } = prepare(graph, stretch)?;
        let takes = takes(&lowered, &storage, stretch, &outputs, &known);
        let mut built = Built {
            outputs,
            known,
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
        let data = |name: &str| stretch.data.contains(name);
        let uploads = session.inputs().map(|(name, _)| Upload {
            data: data(name),
            buffer: None,
        });
        built.compiled = Some(Compiled {
            uploads: uploads.collect(),
            readbacks: session.outputs().map(|_| None).collect(),
            session,
        });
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

impl Gpu<'_> {
    /// Runs the nodes from `start` on that the GPU can take together, or says which cannot.
    pub fn island<'g>(
        &self,
        graph: &'g Graph,
        start: usize,
        scope: &Scope,
        room: &Room,
    ) -> Result<Island<'g>> {
        let cpu = |(end, why): Stay| Island {
            end,
            made: None,
            why,
        };
        let free = room.left.get().saturating_sub(self.held.get());
        let place = graph.first + start;
        let refused = self.refused.borrow_mut().remove(&place);
        let found = if let Some(why) = refused {
            Err(self.refuse(graph, start, scope, why))
        } else {
            match self.look_up(place, start, scope, free) {
                Kept::Ready(found) => Ok(found),
                Kept::Cpu(stay) => Err(stay),
                Kept::Changing => {
                    let mut stretch = Stretch::new(start);
                    self.grow(&mut stretch, graph, scope, start + MOST_NODES);
                    Err(match stretch.end == start {
                        true => (start + 1, stretch.why),
                        false => (stretch.end, NEW_SHAPES.into()),
                    })
                }
                Kept::Busy(id, end) => self.search(graph, start, scope, free, Some((id, end)))?,
                Kept::Nothing => self.search(graph, start, scope, free, None)?,
            }
        };
        let Found { id, end, built } = match found {
            Ok(found) => found,
            Err(stay) => return Ok(cpu(stay)),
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
            let lent = match self.run(compiled, scope) {
                Ok(lent) => lent,
                Err(why @ Error::DeviceLost { .. }) => return Err(why),
                Err(why) => return Ok(cpu((end, why.to_string()))),
            };
            let held = self.held.get().saturating_add(built.takes.buffers);
            self.held.set(held);
            let compiled = lent.compiled.as_ref().expect("given back at the end");
            let outputs = compiled.session.outputs().zip(&compiled.readbacks);
            for ((name, tensor), readback) in outputs {
                let (_, element_type) = (built.outputs.iter())
                    .find(|(n, _)| n == name)
                    .expect("asked for");
                let held = Held {
                    buffer: tensor.buffer().clone(),
                    element_type: *element_type,
                    shape: tensor.shape().to_vec(),
                    readback: readback.clone(),
                    _island: lent.clone(),
                };
                let slot = Slot {
                    cpu: Arc::default(),
                    gpu: Arc::new(Mutex::new(Some(held))),
                    fits: Arc::default(),
                    fixed: false,
                };
                made.push((names[name].0, slot));
            }
            self.lent.borrow_mut().push((place, id, lent.clone()));
        }
        Ok(Island {
            end,
            made: Some(made),
            why: String::new(),
        })
    }

    fn grow<'g>(&self, stretch: &mut Stretch<'g>, graph: &'g Graph, scope: &Scope, end: usize) {
        let before = stretch.end;
        stretch.grow(graph, scope, end.min(graph.nodes.len()));
        let walked = stretch.end - before + usize::from(!stretch.why.is_empty());
        (self.islands.walked).fetch_add(walked as u64, Ordering::Relaxed);
    }

    /// Remembers that no session takes the node at `start` with what it reads now.
    fn refuse(&self, graph: &Graph, start: usize, scope: &Scope, why: String) -> Stay {
        let mut alone = Stretch::new(start);
        self.grow(&mut alone, graph, scope, start + 1);
        if alone.end == start {
            return (start + 1, alone.why);
        }
        let mut places = self.islands.places();
        let here = places.entry(graph.first + start).or_default();
        if !here.refused.iter().any(|(key, _)| key.matches(scope)) {
            here.refuse(alone.key(), why.clone());
            here.refusals.add(self.islands, self.run);
        }
        (start + 1, why)
    }

    /// What earlier runs have found about the nodes from a place on. It reads no more than what
    /// those nodes do: a run costs in proportion to the model.
    fn look_up(&self, place: usize, start: usize, scope: &Scope, free: u64) -> Kept {
        let mut places = self.islands.places();
        let Some(here) = places.get_mut(&place) else {
            return Kept::Nothing;
        };
        if let Some((_, why)) = here.refused.iter().find(|(key, _)| key.matches(scope)) {
            here.refusals.count = 0;
            return Kept::Cpu((start + 1, why.clone()));
        }
        let Some(at) = here.entries.iter().rposition(|e| e.key.matches(scope)) else {
            return if here.refusals.too_many() {
                Kept::Cpu((start + 1, NEW_SHAPES.into()))
            } else if here.misses.too_many() {
                Kept::Changing
            } else {
                Kept::Nothing
            };
        };
        here.misses.count = 0;
        here.entries[at..].rotate_left(1);
        let entry = here.entries.last_mut().unwrap();
        let (id, end) = (entry.id, entry.end);
        let mut inputs = entry.key.inputs.iter().map(|(name, ..)| name.as_str());
        match &mut entry.what {
            What::Cpu(why) => Kept::Cpu((end, why.clone())),
            What::Gpu { works, .. } if !*works && !inputs.any(|n| scope.only_on_gpu(n)) => {
                Kept::Cpu((end, NOTHING.into()))
            }
            What::Gpu { takes, .. } if takes.all() > free => Kept::Cpu((end, NO_ROOM.into())),
            What::Gpu {
                outputs,
                known,
                takes,
                idle,
                ..
            } => {
                let compiled = idle.pop();
                if compiled.is_none() && !outputs.is_empty() {
                    return Kept::Busy(id, end);
                }
                let built = Built {
                    outputs: outputs.clone(),
                    known: known.clone(),
                    takes: *takes,
                    compiled,
                };
                Kept::Ready(Found { id, end, built })
            }
        }
    }

    /// Finds how many of the nodes from `start` on a session takes, and compiles them. `kept` is
    /// an entry that says so already, and its end.
    fn search(
        &self,
        graph: &Graph,
        start: usize,
        scope: &Scope,
        free: u64,
        mut kept: Option<(u64, usize)>,
    ) -> Result<std::result::Result<Found, Stay>> {
        let mut stretch = Stretch::new(start);
        let most = graph.nodes.len().min(start + MOST_NODES);
        let mut end = kept.map_or(most, |(_, end)| end);
        // A node that is refused is mostly near: a part four times as long each time is tried
        // before the whole is compiled.
        let mut part = if kept.is_some() { end - start } else { 1 };
        // A session has refused what came after, and has to say yes to the rest.
        let mut shorter = false;
        let (worth, what) = loop {
            self.grow(&mut stretch, graph, scope, end.min(start + part));
            if stretch.end == start {
                return Ok(Err((start + 1, stretch.why)));
            }
            let whole = stretch.end == end || !stretch.why.is_empty();
            let mut inputs = stretch.inputs.iter().map(|(name, ..)| *name);
            let worth = stretch.works() || inputs.any(|name| scope.only_on_gpu(name));
            if whole && !worth && !shorter {
                return Ok(Err((stretch.end, NOTHING.into())));
            }
            let refused = if whole {
                let free = if worth { free } else { 0 };
                match self.islands.compile(graph, &stretch, free) {
                    Ok(what) => break (worth, what),
                    Err(refused) => refused,
                }
            } else {
                part *= 4;
                match worth.then(|| prepare(graph, &stretch)) {
                    Some(Err(refused)) if refused.at.is_some() => refused,
                    _ => continue,
                }
            };
            match refused.why {
                Error::DeviceLost { .. } => return Err(refused.why),
                // There may be memory for it in the next run.
                Error::Buffer(why) | Error::Heap(why) => return Ok(Err((stretch.end, why))),
                _ => {}
            }
            let why = refused.why.to_string();
            let nodes = stretch.end - start;
            // Without a node to blame, the first half.
            let count = refused.at.unwrap_or(nodes / 2).min(nodes - 1);
            if count == 0 {
                return Ok(Err(self.refuse(graph, start, scope, why)));
            }
            if refused.at == Some(count) && !stretch.reads_known(graph, count) {
                let place = graph.first + start + count;
                self.refused.borrow_mut().insert(place, why);
            }
            (end, part, shorter, kept) = (start + count, count, true, None);
            stretch = Stretch::new(start);
        };
        let id = match kept {
            Some((id, _)) => id,
            None => self.keep(graph.first + start, &stretch, scope, &what),
        };
        let end = stretch.end;
        Ok(match what {
            Err(why) => Err((end, why)),
            Ok(_) if !worth => Err((end, NOTHING.into())),
            Ok(built) if built.takes.all() > free => Err((end, NO_ROOM.into())),
            Ok(built) => Ok(Found { id, end, built }),
        })
    }

    /// Keeps what became of a stretch for later runs. Returns the number of the entry.
    fn keep(
        &self,
        place: usize,
        stretch: &Stretch,
        scope: &Scope,
        what: &std::result::Result<Built, String>,
    ) -> u64 {
        let mut places = self.islands.places();
        let here = places.entry(place).or_default();
        // Another run may have been sooner.
        let same = |e: &&Entry| e.end == stretch.end && e.key.matches(scope);
        if let Some(entry) = here.entries.iter().find(same) {
            return entry.id;
        }
        here.misses.add(self.islands, self.run);
        if here.entries.len() == MOST_KEPT {
            here.entries.remove(0);
        }
        let id = self.islands.entries.fetch_add(1, Ordering::Relaxed);
        here.entries.push(Entry {
            id,
            end: stretch.end,
            key: stretch.key(),
            what: match what {
                Err(why) => What::Cpu(why.clone()),
                Ok(built) => What::Gpu {
                    outputs: built.outputs.clone(),
                    known: built.known.clone(),
                    takes: built.takes,
                    works: stretch.works(),
                    idle: vec![],
                },
            },
        });
        id
    }

    /// Fills the inputs of a session and submits it. All that can fail comes before that, also the
    /// buffers its outputs are read through: the CPU can still take over then.
    fn run(&self, mut compiled: Compiled, scope: &Scope) -> Result<Arc<Lent>> {
        let device = &self.islands.device;
        let mut list = device.create_command_list()?;
        let mut written = Vec::new();
        let Compiled {
            session,
            uploads,
            readbacks,
        } = &mut compiled;
        for ((_, tensor), readback) in session.outputs().zip(readbacks) {
            if readback.is_none() {
                *readback = Some(device.create_buffer(BufferDesc {
                    size: tensor.buffer().size(),
                    heap_type: HeapType::Readback,
                    ..Default::default()
                })?);
            }
        }
        for ((name, tensor), upload) in session.inputs().zip(uploads) {
            if !upload.data {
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
            let staging = match &mut upload.buffer {
                Some(staging) => staging,
                none => none.insert(device.create_buffer(BufferDesc {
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
                readback: None,
                _island: lent.clone(),
            });
        }
        Ok(lent)
    }

    /// Brings values to the CPU, those that are not there.
    pub async fn fetch(&self, slots: impl Iterator<Item = &Slot>) -> Result<()> {
        let device = &self.islands.device;
        let mut waiting: Vec<(&Slot, Held)> = Vec::new();
        let mut list = None;
        for slot in slots {
            let same = |(other, _): &(&Slot, Held)| Arc::ptr_eq(&other.cpu, &slot.cpu);
            if slot.cpu.get().is_some() || waiting.iter().any(same) {
                continue;
            }
            let held = slot
                .gpu
                .lock()
                .unwrap()
                .clone()
                .expect("a value is somewhere");
            let list = match &mut list {
                Some(list) => list,
                None => list.insert(device.create_command_list()?),
            };
            let readback = held.readback.as_ref().expect("made by an island");
            list.copy(&held.buffer, readback, &CopyRegion::default())?;
            waiting.push((slot, held));
        }
        let Some(list) = list else {
            return Ok(());
        };
        self.reading.set(true);
        let fence = device.submit(list)?;
        if self.block {
            Device::finish(fence)?;
        } else {
            fence.await?;
        }
        for (slot, held) in waiting {
            let staging = held.readback.as_ref().expect("as above");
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
        self.reading.set(false);
        Ok(())
    }
}

impl Drop for Gpu<'_> {
    /// Gives the islands back for the next run. By now no value of the run is on the GPU.
    fn drop(&mut self) {
        let mut places = self.islands.places();
        for (place, id, lent) in self.lent.get_mut().drain(..) {
            let Ok(mut lent) = Arc::try_unwrap(lent) else {
                continue;
            };
            let entries = places.get_mut(&place).map(|here| &mut here.entries);
            let entry = entries.and_then(|entries| entries.iter_mut().find(|e| e.id == id));
            if let Some(Entry {
                what: What::Gpu { idle, .. },
                ..
            }) = entry
                && idle.len() < MOST_IDLE
                && let Some(mut compiled) = lent.compiled.take()
            {
                // A buffer that a browser still maps, for a run that was dropped, is lost.
                if self.reading.get() {
                    compiled.readbacks.iter_mut().for_each(|b| *b = None);
                }
                idle.push(compiled);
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
        let (device, _) = fake(None);
        let islands = Islands::new(device, u64::MAX);
        let mut b = ModelBuilder::new(13);
        let names: Vec<String> = (0..=2 * MOST_NODES).map(|i| format!("v{i}")).collect();
        b.input("v0", &[-1]).output(names.last().unwrap(), &[-1]);
        for pair in names.windows(2) {
            b.node("Relu", &[&pair[0]], &[&pair[1]], &[]);
        }
        let graph = graph(&b);
        with_scope(&graph, &[2], |scope| {
            let gpu = islands.start(true);
            let end = |start| {
                gpu.island(&graph, start, scope, &free(1 << 20))
                    .unwrap()
                    .end
            };
            assert_eq!(end(0), MOST_NODES);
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

    /// The model on the fake device.
    fn runner(b: &ModelBuilder, device: &Device) -> Runner {
        let options = RunnerOptions::default().device(device).gpu_work(0);
        Runner::new(&Model::load(&b.build()).unwrap(), options).unwrap()
    }

    fn ones(length: usize) -> [(&'static str, Value); 1] {
        [(
            "x",
            Array::new(&[length], &vec![1.0f32; length]).unwrap().into(),
        )]
    }

    /// Runs without memory of this kind, and then one with it: no failure is kept.
    fn without_memory(heap: HeapType) {
        let (device, log) = fake(None);
        let runner = runner(&relu(), &device);
        for run in 0..=10 {
            let fails = run < 10;
            log.lock().unwrap().fail_buffers = Some(heap).filter(|_| fails);
            let x = ones(2);
            let made = runner.run(&x);
            let made = made.unwrap_or_else(|e| panic!("run {run}: {e}"));
            let node = &runner.report()[0];
            if fails {
                assert_eq!(node.place, crate::onnx::Place::Cpu);
                assert!(node.why.contains("out of memory"), "{}", node.why);
                assert_eq!(made[0].1, x[0].1);
            } else {
                assert_eq!(node.place, crate::onnx::Place::Gpu, "{}", node.why);
            }
        }
    }

    #[test]
    fn no_memory_to_write_through() {
        without_memory(HeapType::Upload);
    }

    #[test]
    fn no_memory_to_read_through() {
        without_memory(HeapType::Readback);
    }

    #[test]
    fn no_memory_on_the_gpu() {
        without_memory(HeapType::Default);
    }

    #[test]
    fn an_island_that_fails_gives_its_room_back() {
        for heap in [HeapType::Upload, HeapType::Readback] {
            let (device, log) = fake(None);
            let graph = graph(&relu());
            let islands = Islands::new(device, 0);
            log.lock().unwrap().fail_buffers = Some(heap);
            with_scope(&graph, &[2], |scope| {
                let gpu = islands.start(true);
                let room = free(1 << 20);
                let island = gpu.island(&graph, 0, scope, &room).unwrap();
                assert!(island.made.is_none());
                assert_eq!((gpu.held.get(), room.left.get()), (0, 1 << 20));
                assert!(gpu.lent.borrow().is_empty());
            });
        }
    }

    /// In a browser the buffer stays mapped then, and the next run could not copy to it.
    #[test]
    fn a_read_that_is_dropped_loses_its_buffer() {
        for pending in [false, true] {
            let (device, log) = fake(None);
            let runner = runner(&relu(), &device);
            log.lock().unwrap().pending = pending;
            let x = ones(2);
            {
                let run = std::pin::pin!(runner.run_async(&x));
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                assert_eq!(run.poll(&mut context).is_pending(), pending);
            }
            let places = runner.islands().unwrap().places();
            let What::Gpu { idle, .. } = &places[&0].entries[0].what else {
                panic!("on the CPU")
            };
            assert_eq!(idle.len(), 1);
            assert_eq!(idle[0].readbacks[0].is_none(), pending);
        }
    }

    /// Nodes that a stretch takes and a session does not, each before `after`, if there is one.
    fn refused(count: usize, after: Option<&str>) -> ModelBuilder {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        let mut last = String::from("x");
        for i in 0..count {
            let (a, c) = (format!("a{i}"), format!("c{i}"));
            b.node("Max", &[&last, "x", "x"], &[&a], &[]);
            last = a;
            if let Some(op) = after {
                b.node(op, &[&last], &[&c], &[]);
                last = c;
            }
        }
        b.node("Relu", &[&last], &["y"], &[]);
        b
    }

    #[test]
    fn a_run_looks_at_each_node_few_times() {
        let (device, _) = fake(None);
        for (b, nodes) in [(refused(300, None), 301), (refused(100, Some("Relu")), 201)] {
            let runner = runner(&b, &device);
            let walked = || {
                let islands = runner.islands().unwrap();
                islands.walked.swap(0, Ordering::Relaxed)
            };
            runner.run(&ones(2)).unwrap();
            let first = walked();
            runner.run(&ones(2)).unwrap();
            let later = walked();
            assert!(later <= nodes, "{later} in a later run of {nodes} nodes");
            assert!(
                first <= 10 * nodes,
                "{first} in the first run of {nodes} nodes"
            );
        }
    }

    #[test]
    fn runs_that_start_together_are_one_miss() {
        let (device, _) = fake(None);
        let graph = graph(&relu());
        let islands = Islands::new(device, 0);
        let runs: Vec<Gpu> = (0..12).map(|_| islands.start(true)).collect();
        let made = |gpu: &Gpu, length: usize| {
            with_scope(&graph, &[length], |scope| {
                let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
                island.made.is_some()
            })
        };
        for (length, gpu) in runs.iter().enumerate() {
            assert!(made(gpu, length + 1), "of length {}", length + 1);
        }
        drop(runs);
        assert!(made(&islands.start(true), 100));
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
