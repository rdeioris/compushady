//! A model run node by node, with shapes that are known only then: on the CPU, and on a GPU the
//! stretches of nodes that `islands` finds.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::pin::Pin;
use std::sync::Mutex;
use std::time::Duration;

use super::control::{self, Around};
use super::cpu::{self, Attribute, Call, Node, Room};
use super::islands::{Gpu, Islands, NOTHING, Slot};
use super::proto::{self, AttributeProto, FunctionId, FunctionProto, GraphProto, NodeProto};
use super::value::{Array, Value};
use super::{Dim, ElementType, Model, ValueInfo, graph, rewrite};
use crate::{Device, Error, Result};

const GPU_WORK: u64 = 1 << 18;
const PASSES: u64 = 1 << 24;

/// Where a node ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Place {
    Cpu,
    Gpu,
    /// It is in the branch of an If that was not taken or in the body of a loop that made no pass,
    /// or no run has succeeded yet.
    Nowhere,
}

/// What became of a node in the last run that succeeded: [`Runner::report`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NodeReport {
    pub name: String,
    pub operator: String,
    pub place: Place,
    /// Why it was not on the GPU.
    pub why: String,
}

/// How to run a model.
#[derive(Clone)]
pub struct RunnerOptions {
    memory: u64,
    device: Option<Device>,
    gpu_work: u64,
    passes: u64,
    time: Option<Duration>,
}

impl Default for RunnerOptions {
    fn default() -> Self {
        let memory = if usize::BITS == 32 {
            512 << 20
        } else {
            4 << 30
        };
        RunnerOptions {
            memory,
            device: None,
            gpu_work: GPU_WORK,
            passes: PASSES,
            time: None,
        }
    }
}

impl RunnerOptions {
    /// The most bytes the values of one run may take together, those of the inputs and the weights
    /// not counted: a model that asks for more is an [`Error::Unsupported`]. A value that shares
    /// its elements with another, as that of an Identity or a Reshape does, counts too. Each value
    /// of a sequence counts with its own size too, some 100 bytes. A sequence that is an output
    /// more than once is copied, and the copies count, without the elements. The spare room of
    /// lists, and what an allocator adds, may come on top. The working copies of a node, of up to
    /// 16 bytes an element (of strings, their length and 24 bytes), are each checked against what
    /// is left, but come on top: the process can take more than this.
    ///
    /// With a [`device`](Self::device) nodes go there only while their buffers fit in what the values
    /// and the buffers in use leave, and else run on the CPU. Buffers are in use to the end of the
    /// run, or in a loop until a pass ends and nothing needs their values any more. The values made
    /// after them do not count them: values and buffers in use can take up to about twice this
    /// together. Besides, these are not counted, and a device needs memory for them too:
    ///
    /// - the weights on the GPU;
    /// - what it takes to compile, which copies the weights and computes what depends on shapes and
    ///   constants alone;
    /// - what stays compiled for later passes and runs, until the `Runner` is dropped: for each
    ///   place in the model where nodes went to the GPU, the last four sets of shapes, and of each
    ///   set up to three copies, or as many as one run had in use at once if that is more. Every
    ///   copy has its own buffers and weights.
    ///
    /// The device is not asked how much memory it has: give less than the default for a small one.
    /// The values on the CPU need to fit too, or the run fails.
    ///
    /// 4 GiB unless given, 512 MiB where `usize` has 32 bits.
    pub fn memory(mut self, bytes: u64) -> Self {
        self.memory = bytes;
        self
    }

    /// Runs on this device what a [`Session`](super::Session) could, and the rest on the CPU.
    /// [The module](super#a-model-of-any-shape) says when that is worth it, and which results may
    /// differ.
    ///
    /// Nodes that the device has no memory for run on the CPU, but not in a browser: see
    /// [`Runner::run_async`]. A device that is lost is an error of the run: the CPU does
    /// not take over.
    pub fn device(mut self, device: &Device) -> Self {
        self.device = Some(device.clone());
        self
    }

    /// The least work, in multiplications or copied elements, for which neighbouring nodes go to
    /// the GPU together: less is done sooner on the CPU. 262144 unless given; 0 sends all that can
    /// go.
    pub fn gpu_work(mut self, operations: u64) -> Self {
        self.gpu_work = operations;
        self
    }

    /// The most passes that all Loop, Scan and SequenceMap of one run make together: a model that
    /// asks for more, as one that never ends does, is an [`Error::Unsupported`]. In the Scan of
    /// operator set 8, a part of the batch without a pass counts as one. 16777216 unless given.
    pub fn passes(mut self, most: u64) -> Self {
        self.passes = most;
        self
    }

    /// The most time a run may take, or it is an [`Error::Unsupported`]. The CPU looks at it before
    /// each node and each pass of a loop, and during the operators whose work is not in proportion
    /// to their data. The others, and what a device computes or compiles, are waited for to their
    /// end, and count: a run that has to compile takes longer than those after it. The `Runner` can
    /// run again after such an error.
    ///
    /// Nothing looks at the time after the last node: a run that is late only there still gives its
    /// result. In a browser the clock is that of the system, which can be set during a run.
    ///
    /// No limit unless given: with [`passes`](Self::passes) alone, a file can still ask for hours.
    pub fn time(mut self, most: Duration) -> Self {
        self.time = Some(most);
        self
    }
}

/// The nodes of a model, or of a graph that a node of one runs.
pub(crate) struct Graph {
    pub nodes: Vec<Node>,
    /// The number of its first node among those of the model and of its branches.
    pub first: usize,
    /// The names and operators of the nodes of the file, and the place of the first in the report.
    reported: Vec<(String, String)>,
    first_reported: usize,
    /// It is a branch inside of a function: its nodes are parts of the call too.
    in_call: bool,
    /// The last node that reads each value; not of those that live to the end.
    pub last: HashMap<String, usize>,
    constants: HashMap<String, Slot>,
    pub inputs: Vec<String>,
    /// The names in `inputs`.
    input_names: HashSet<String>,
    pub outputs: Vec<String>,
    /// What the file says of the outputs.
    pub declared: Vec<(ElementType, Option<Vec<Dim>>)>,
    /// Of a branch: the values of the graphs around it that it reads, or a branch inside of it,
    /// each once.
    outside: Vec<String>,
    /// For each node, the values of this graph that nothing reads after it.
    done: Vec<Vec<String>>,
}

/// Runs a model with inputs of any type and of any shape the model takes. Unlike a
/// [`Session`](super::Session) it needs no device, and shapes may depend on what is computed.
///
/// The CPU's part is written to be right, not fast: one thread, and loops as simple as the operators
/// allow. With [`RunnerOptions::device`] the GPU does what it can.
///
/// Several threads can run it at once. On a device each then compiles for itself what another one is
/// using.
///
/// ```
/// # use compushady::onnx::{Array, Model, Runner, RunnerOptions};
/// # fn main() -> compushady::Result<()> {
/// # let mut b = compushady::onnx::testing::ModelBuilder::new(13);
/// # b.input("x", &[-1, 2]).output("y", &[-1, 2]);
/// # b.node("Relu", &["x"], &["y"], &[]);
/// # let bytes = b.build();
/// let runner = Runner::new(&Model::load(&bytes)?, RunnerOptions::default())?;
/// let x = Array::new(&[1, 2], &[-1.0f32, 2.0])?;
/// let outputs = runner.run(&[("x", x.into())])?;
/// assert_eq!(outputs[0].1.array().unwrap().to_vec::<f32>()?, [0.0, 2.0]);
/// # Ok(())
/// # }
/// ```
pub struct Runner {
    graph: Graph,
    inputs: Vec<ValueInfo>,
    options: RunnerOptions,
    islands: Option<Islands>,
    report: Mutex<Vec<NodeReport>>,
}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Runner>();
    shared::<Value>();
    shared::<Array>();
};

/// The values of a graph and, for that of a branch, of those around it.
pub(crate) struct Scope<'a> {
    values: HashMap<&'a str, Slot>,
    constants: &'a HashMap<String, Slot>,
    outer: Option<&'a Scope<'a>>,
}

impl Scope<'_> {
    pub(crate) fn get(&self, name: &str) -> Option<&Slot> {
        let here = self.values.get(name).or_else(|| self.constants.get(name));
        here.or_else(|| self.outer?.get(name))
    }

    #[cfg(test)]
    pub(crate) fn set(&mut self, name: &'static str, slot: Slot) {
        self.values.insert(name, slot);
    }

    pub(crate) fn only_on_gpu(&self, name: &str) -> bool {
        self.get(name).is_some_and(Slot::only_on_gpu)
    }
}

/// The names of this graph and of those around it that a node reads, also inside of its branches.
fn reads(node: &Node) -> impl Iterator<Item = &str> {
    let graphs = node.attributes.iter().filter_map(|a| a.graph.as_ref());
    let inside = graphs.flat_map(|graph| &graph.outside);
    node.inputs.iter().chain(inside).map(String::as_str)
}

/// The error with the node it is of before it, unless one is named already: that of a branch is
/// closer to what is wrong than its If.
pub(crate) fn at_node(error: Error, name: &str, op: &str) -> Error {
    reworded(error, |what| match what.starts_with("ONNX node ") {
        true => what.to_string(),
        false => format!("ONNX node {name:?} ({op}): {what}"),
    })
}

/// The error with the node of the file before it, also when a part of that has found it. In a
/// function that is the node of its body, as that of a branch: closer than the call.
fn blame(error: Error, node: &Node) -> Error {
    if node.file_op == node.op {
        return at_node(error, &node.name, &node.op);
    }
    let own = format!("ONNX node {:?} ({}): ", node.name, node.op);
    let error = reworded(error, |what| {
        of_part(&node.op, what.strip_prefix(&own).unwrap_or(what))
    });
    at_node(error, &node.name, &node.file_op)
}

fn reworded(error: Error, with: impl Fn(&str) -> String) -> Error {
    match error {
        Error::Value(what) => Error::Value(with(&what)),
        Error::Unsupported(what) => Error::Unsupported(with(&what)),
        other => other,
    }
}

/// What is said of a part of a node of the file, for one that knows only the file. Our own
/// operators are in no documentation.
fn of_part(op: &str, what: &str) -> String {
    match op.starts_with(rewrite::OWN) {
        true => what.to_string(),
        false => format!("its {op}: {what}"),
    }
}

/// Refuses a value with a tensor of too many dimensions.
fn few_in(value: &Value, what: &str) -> Result<()> {
    match value {
        Value::Array(array) => graph::few_dimensions(array.shape().len(), || what.to_string()),
        Value::Sequence(values) => values.iter().try_for_each(|v| few_in(v, what)),
        Value::Nothing => Ok(()),
    }
}

/// The tensor of an attribute.
fn attribute_tensor(name: &str, tensor: &proto::TensorProto) -> Result<Array> {
    let array = tensor.array()?;
    graph::few_dimensions(array.shape().len(), || format!("attribute {name}"))?;
    Ok(array)
}

/// The most nodes that the calls of a model's functions may become, the most names of values in
/// those, and the most bytes that are copied for them: a small file can call for any number. All
/// that is done later goes over the nodes, the names or the attributes, whose bytes are counted, a
/// fixed number of times; `Graph::reads_outside` counts what each graph does again.
const MOST_CALLED: usize = 1 << 18;
const MOST_NAMED: usize = 1 << 20;
const MOST_COPIED: usize = if usize::BITS == 32 {
    256 << 20
} else {
    1 << 30
};
/// The most functions that call one another.
const MOST_NESTED: usize = 64;

/// A function of the model, and the place of each of its inputs.
struct Function<'a> {
    proto: &'a FunctionProto<'a>,
    inputs: HashMap<&'a str, usize>,
}

/// What the graphs of a model are read with.
struct Reading<'a> {
    functions: HashMap<FunctionId<'a>, Function<'a>>,
    /// How many names were given.
    names: Cell<usize>,
    /// The nodes that calls have become, the names in them, and the bytes copied for them.
    called: Cell<usize>,
    named: Cell<usize>,
    copied: Cell<usize>,
}

impl<'a> Reading<'a> {
    fn new(functions: &'a [FunctionProto<'a>]) -> Result<Reading<'a>> {
        let mut by_id = HashMap::new();
        for proto in functions {
            let inputs = proto.inputs.iter().enumerate();
            let inputs = inputs.map(|(at, name)| (*name, at)).collect();
            let function = Function { proto, inputs };
            if by_id.insert(proto.id(), function).is_some() {
                let what = format!("ONNX model has two functions {:?}", proto.name);
                return Err(Error::Value(what));
            }
        }
        Ok(Reading {
            functions: by_id,
            names: Cell::new(0),
            called: Cell::new(0),
            named: Cell::new(0),
            copied: Cell::new(0),
        })
    }

    fn function<'n>(&'n self, node: &NodeProto<'n>) -> Option<&'n Function<'n>> {
        self.functions.get(&node.calls())
    }

    /// Counts what a call becomes, before it is made.
    fn spend(&self, nodes: usize, names: usize, bytes: usize) -> Result<()> {
        self.called.set(self.called.get().saturating_add(nodes));
        self.named.set(self.named.get().saturating_add(names));
        self.copied.set(self.copied.get().saturating_add(bytes));
        let what = if self.called.get() > MOST_CALLED {
            format!("functions that become too many nodes, more than {MOST_CALLED}")
        } else if self.named.get() > MOST_NAMED {
            format!("functions or graphs with too many names, more than {MOST_NAMED}")
        } else if self.copied.get() > MOST_COPIED {
            format!("functions or graphs with too many bytes, more than {MOST_COPIED}")
        } else {
            return Ok(());
        };
        Err(Error::Unsupported(what))
    }
}

/// The call of a function that nodes are read for: names are its own, but for those of its inputs.
struct Frame<'f> {
    inputs: &'f HashMap<&'f str, usize>,
    /// The names of the first inputs in the graph of the call. The others are left out.
    given: Vec<String>,
    prefix: String,
    attributes: HashMap<&'f str, Attribute>,
    depth: usize,
}

/// Reads nodes of a file, each as those that do it, up to the calls of functions.
#[derive(Clone, Copy)]
struct Nodes<'a, 'f> {
    reading: &'f Reading<'a>,
    frame: Option<&'f Frame<'f>>,
    opset: i64,
    part_of: usize,
    /// How many graphs that are attributes of nodes they are in.
    depth: usize,
}

/// The bytes of an attribute of the file, without a graph.
fn literal_bytes(a: &AttributeProto) -> usize {
    let tensor = a.t.as_ref().map_or(0, |t| t.stored());
    attribute_bytes(a.name, &a.floats, &a.ints, a.s).saturating_add(tensor)
}

/// The bytes of an attribute without its tensor.
fn attribute_bytes(name: &str, floats: &[f32], ints: &[i64], text: &[u8]) -> usize {
    size_of::<Attribute>() + name.len() + size_of_val(floats) + size_of_val(ints) + text.len()
}

/// The bytes of the names in a list. A letter counts as 8: names are looked up as well as copied,
/// and that takes longer.
fn name_bytes(names: &[impl AsRef<str>]) -> usize {
    let bytes = |name: &_| size_of::<String>() + 8 * AsRef::<str>::as_ref(name).len();
    names.iter().map(bytes).sum()
}

/// `add`, `call`, `parts`, `graphs`, `Graph::branch` and `Graph::read` call one another as deep as
/// the file nests: what they need besides is in functions of its own, or a small stack would not
/// hold it.
impl Nodes<'_, '_> {
    /// Counts what is made in a function. The rest is in the file as often as it is made.
    fn spend(&self, nodes: usize, names: usize, bytes: usize) -> Result<()> {
        match self.frame {
            Some(_) => self.reading.spend(nodes, names, bytes),
            None => Ok(()),
        }
    }

    /// The name in the model of a value that is read.
    fn renamed(&self, name: &str) -> Result<String> {
        let Some(frame) = self.frame.filter(|_| !name.is_empty()) else {
            return Ok(name.to_string());
        };
        match frame.inputs.get(name) {
            Some(at) => {
                let given = frame.given.get(*at).cloned().unwrap_or_default();
                self.spend(0, 0, name_bytes(&[&given]))?;
                Ok(given)
            }
            None => Ok(format!("{}{name}", frame.prefix)),
        }
    }

    /// The name in the model of a value that is written.
    fn written(&self, name: &str) -> Result<String> {
        // It would be written into the value of the caller.
        if !name.is_empty() && self.frame.is_some_and(|f| f.inputs.contains_key(name)) {
            let what = format!("writes {name:?}, which is an input of its function");
            return Err(Error::Value(what));
        }
        self.renamed(name)
    }

    fn add(&self, from: &NodeProto, into: &mut Vec<Node>) -> Result<()> {
        let made = match self.reading.function(from) {
            Some(function) => self.call(from, function, into),
            None => self.parts(from, into),
        };
        made.map_err(|e| at_node(e, &from.name, from.op_type))
    }

    /// The nodes that do what a node of an operator does.
    fn parts(&self, from: &NodeProto, into: &mut Vec<Node>) -> Result<()> {
        let graphs = self.graphs(from)?;
        self.parts_with(from, graphs, into)
    }

    /// The graphs of the attributes of a node, with the places of those.
    fn graphs(&self, of: &NodeProto) -> Result<HashMap<usize, Graph>> {
        let mut graphs = HashMap::new();
        let inside = Nodes {
            depth: self.depth + 1,
            ..*self
        };
        for (at, a) in of.attributes.iter().enumerate() {
            if let Some(graph) = &a.g {
                // Functions in one another can nest more than the file does.
                if self.depth == proto::MOST_GRAPHS {
                    return Err(proto::too_many_graphs());
                }
                graphs.insert(at, Graph::branch(graph, &inside)?);
            }
        }
        Ok(graphs)
    }

    fn parts_with(
        &self,
        from: &NodeProto,
        graphs: HashMap<usize, Graph>,
        into: &mut Vec<Node>,
    ) -> Result<()> {
        let nodes = rewrite::rewritten(self.read(from, graphs)?, &self.reading.names)?;
        let each = size_of::<Node>() + from.name.len() + 2 * from.op_type.len();
        self.spend(nodes.len(), 0, nodes.len().saturating_mul(each))?;
        // `read` has counted those of the node itself. Many parts can have a long one again.
        for part in nodes.iter().filter(|_| nodes.len() > 1) {
            let bytes = name_bytes(&part.inputs) + name_bytes(&part.outputs);
            self.spend(0, part.inputs.len() + part.outputs.len(), bytes)?;
        }
        into.extend(nodes);
        Ok(())
    }

    fn read(&self, node: &NodeProto, mut graphs: HashMap<usize, Graph>) -> Result<Node> {
        graph::check_form(node, self.opset)?;
        let bytes = name_bytes(&node.inputs) + name_bytes(&node.outputs);
        self.spend(0, node.inputs.len() + node.outputs.len(), bytes)?;
        let mut attributes = Vec::new();
        for (at, a) in node.attributes.iter().enumerate() {
            let graph = graphs.remove(&at);
            if let Some(attribute) = self.attribute(a)? {
                attributes.push(Attribute { graph, ..attribute });
            }
        }
        Ok(Node {
            name: node.name.to_string(),
            op: node.op_type.to_string(),
            opset: self.opset,
            inputs: (node.inputs.iter().map(|n| self.renamed(n))).collect::<Result<_>>()?,
            outputs: (node.outputs.iter().map(|n| self.written(n))).collect::<Result<_>>()?,
            attributes,
            part_of: self.part_of,
            file_op: node.op_type.to_string(),
        })
    }

    /// An attribute of a node, but for its graph. `None` for one that refers to one of the call
    /// which the call leaves out.
    fn attribute(&self, a: &AttributeProto) -> Result<Option<Attribute>> {
        if a.reference.is_empty() {
            self.spend(0, 0, literal_bytes(a))?;
            return literal(a).map(Some);
        }
        let refers =
            |why: &str| format!("attribute {} is {:?} of a call: {why}", a.name, a.reference);
        let Some(frame) = self.frame else {
            return Err(Error::Value(refers("the node is in no function")));
        };
        // Also if there is none: the call can leave out any number of them.
        let looked_up = name_bytes(&[a.reference]);
        self.spend(0, 0, attribute_bytes(a.name, &[], &[], &[]) + looked_up)?;
        let Some(given) = frame.attributes.get(a.reference) else {
            return Ok(None);
        };
        if given.kind == proto::AttributeType::Graph as i32 {
            return Err(Error::Unsupported(refers("a graph")));
        }
        let bytes = attribute_bytes("", &given.floats, &given.ints, &given.text);
        self.spend(0, 0, bytes)?;
        Ok(Some(Attribute {
            name: a.name.to_string(),
            kind: given.kind,
            float: given.float,
            int: given.int,
            floats: given.floats.clone(),
            ints: given.ints.clone(),
            text: given.text.clone(),
            tensor: given.tensor.clone(),
            graph: None,
        }))
    }

    /// The nodes of a function with the names and attributes of a call.
    fn call(&self, from: &NodeProto, function: &Function, into: &mut Vec<Node>) -> Result<()> {
        let frame = self.frame_of(from, function)?;
        let inside = Nodes {
            frame: Some(&frame),
            opset: function.proto.opset.unwrap_or(self.opset),
            ..*self
        };
        for node in &function.proto.nodes {
            inside.add(node, into)?;
        }
        self.give(from, function.proto, &inside, into)
    }

    fn frame_of<'f>(&self, from: &'f NodeProto, function: &'f Function) -> Result<Frame<'f>> {
        let of = function.proto;
        if from.inputs.len() > of.inputs.len() || from.outputs.len() > of.outputs.len() {
            return Err(Error::Value(format!(
                "{} inputs and {} outputs of a function of {} and {}",
                from.inputs.len(),
                from.outputs.len(),
                of.inputs.len(),
                of.outputs.len()
            )));
        }
        let depth = self.frame.map_or(0, |frame| frame.depth) + 1;
        if depth > MOST_NESTED {
            let what = format!("functions that call one another more than {MOST_NESTED} deep");
            return Err(Error::Unsupported(what));
        }
        check_opset(of.opset.unwrap_or(self.opset))?;
        // Also of a call that is not in a function itself: many can be of one large function.
        let id = name_bytes(&[from.domain, from.op_type, from.overload]);
        let bytes = name_bytes(&from.inputs) + from.name.len() + id;
        // `give` goes over all outputs, and counts the nodes that it makes for those with a name.
        let names = from.inputs.len() + from.outputs.len();
        self.reading.spend(1, names, size_of::<Frame>() + bytes)?;
        let mut attributes = HashMap::new();
        for a in &from.attributes {
            if let Some(given) = self.attribute(a)? {
                attributes.entry(a.name).or_insert(given);
            }
        }
        for default in &of.defaults {
            if !default.reference.is_empty() {
                let what = format!("the default of {:?} is of a call", default.name);
                return Err(Error::Value(what));
            }
            if let Entry::Vacant(left_out) = attributes.entry(default.name) {
                self.reading.spend(0, 0, literal_bytes(default))?;
                left_out.insert(literal(default)?);
            }
        }
        let given = from.inputs.iter().map(|name| self.renamed(name));
        Ok(Frame {
            inputs: &function.inputs,
            given: given.collect::<Result<_>>()?,
            prefix: rewrite::own_name(&self.reading.names) + ".",
            attributes,
            depth,
        })
    }

    /// Gives the outputs of a function the names that a call has for them. An output can be an
    /// input, or the same as another one.
    fn give(
        &self,
        from: &NodeProto,
        of: &FunctionProto,
        inside: &Nodes,
        into: &mut Vec<Node>,
    ) -> Result<()> {
        for (inner, outer) in of.outputs.iter().zip(&from.outputs) {
            if outer.is_empty() {
                continue;
            }
            let names = name_bytes(&[*inner, *outer, from.op_type]) + from.name.len();
            self.reading.spend(1, 2, size_of::<Node>() + names)?;
            into.push(Node {
                name: from.name.to_string(),
                op: "Identity".into(),
                opset: inside.opset,
                inputs: vec![inside.renamed(inner)?],
                outputs: vec![self.written(outer)?],
                attributes: Vec::new(),
                part_of: self.part_of,
                file_op: from.op_type.to_string(),
            });
        }
        Ok(())
    }
}

/// An attribute with what the file gives it, but for a graph: of that only the type.
fn literal(a: &AttributeProto) -> Result<Attribute> {
    let tensor = a.t.as_ref().map(|t| attribute_tensor(a.name, t));
    Ok(Attribute {
        name: a.name.to_string(),
        kind: match a.g {
            Some(_) => proto::AttributeType::Graph as i32,
            None => a.kind,
        },
        float: a.f,
        int: a.i,
        floats: a.floats.clone(),
        ints: a.ints.clone(),
        text: a.s.to_vec(),
        tensor: tensor.transpose()?,
        graph: None,
    })
}

fn check_opset(opset: i64) -> Result<()> {
    if (graph::OLDEST_OPSET..=graph::NEWEST_OPSET).contains(&opset) {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "ONNX operator set {opset}: {} to {} are supported",
        graph::OLDEST_OPSET,
        graph::NEWEST_OPSET
    )))
}

/// Refuses the names of the values that we make: one could be read in the place of another.
fn no_names_of_ours<'n>(names: impl IntoIterator<Item = &'n str>) -> Result<()> {
    match (names.into_iter()).find(|name| name.starts_with(rewrite::INSIDE)) {
        None => Ok(()),
        Some(name) => Err(Error::Value(format!(
            "ONNX model: a value has the name {name:?}, which is not for files"
        ))),
    }
}

fn names_of<'n>(nodes: &'n [NodeProto]) -> impl Iterator<Item = &'n str> {
    let names = nodes.iter().flat_map(|n| n.inputs.iter().chain(&n.outputs));
    names.copied()
}

impl Graph {
    #[cfg(test)]
    pub(crate) fn new(from: &GraphProto, opset: i64) -> Result<Graph> {
        let around = Nodes {
            reading: &Reading::new(&[])?,
            frame: None,
            opset,
            part_of: 0,
            depth: 0,
        };
        Graph::read(from, &around)
    }

    /// A branch: `around` reads the node that it is of.
    fn branch(from: &GraphProto, around: &Nodes) -> Result<Graph> {
        let mut graph = Graph::read(from, around)?;
        graph.outside = graph.reads_outside(around)?;
        Ok(graph)
    }

    /// `around` is for the nodes of the graph, or reads the node that it is a branch of.
    fn read(from: &GraphProto, around: &Nodes) -> Result<Graph> {
        let mut graph = Graph::without_nodes(from, around)?;
        for (at, node) in from.nodes.iter().enumerate() {
            // Those in a function are parts of the call.
            let part_of = if graph.in_call { around.part_of } else { at };
            Nodes { part_of, ..*around }.add(node, &mut graph.nodes)?;
        }
        graph.find_last_reads()?;
        Ok(graph)
    }

    fn without_nodes(from: &GraphProto, around: &Nodes) -> Result<Graph> {
        if from.sparse {
            return Err(Error::Unsupported("ONNX sparse initializers".into()));
        }
        let names = (from.initializers.iter().map(|t| t.name))
            .chain(from.inputs.iter().chain(&from.outputs).map(|v| v.name));
        no_names_of_ours(names_of(&from.nodes).chain(names))?;
        let mut constants = HashMap::new();
        for tensor in &from.initializers {
            let slot = size_of::<Slot>() + name_bytes(&[tensor.name]);
            around.spend(0, 1, tensor.stored().saturating_add(slot))?;
            let array = Value::from(tensor.array()?);
            few_in(&array, &format!("ONNX initializer {:?}", tensor.name))?;
            let slot = Slot::fixed(array);
            if (constants.insert(around.written(tensor.name)?, slot)).is_some() {
                return Err(Error::Value(format!(
                    "ONNX model has two initializers named {:?}",
                    tensor.name
                )));
            }
        }
        // Files of IR version 3 and older list the initializers among the inputs.
        let mut inputs = Vec::new();
        for input in &from.inputs {
            around.spend(0, 1, name_bytes(&[input.name]))?;
            let name = around.written(input.name)?;
            if !constants.contains_key(&name) {
                inputs.push(name);
            }
        }
        let in_call = around.frame.is_some();
        let reported = from.nodes.iter().filter(|_| !in_call);
        let reported = reported.map(|n| (n.name.to_string(), n.op_type.to_string()));
        let mut outputs = Vec::new();
        let mut declared = Vec::new();
        for output in &from.outputs {
            around.spend(0, 1, name_bytes(&[output.name]))?;
            let sizes = output.dims.iter().flatten().map(|d| match d {
                proto::DimProto::Param(name) => name_bytes(&[name]),
                _ => size_of::<Dim>(),
            });
            around.spend(0, 0, sizes.sum())?;
            let info = super::info(output);
            declared.push((info.element_type, info.shape));
            outputs.push(around.renamed(output.name)?);
        }
        Ok(Graph {
            first: 0,
            first_reported: 0,
            in_call,
            reported: reported.collect(),
            last: HashMap::new(),
            nodes: Vec::new(),
            constants,
            input_names: inputs.iter().cloned().collect(),
            inputs,
            outputs,
            declared,
            outside: Vec::new(),
            done: Vec::new(),
        })
    }

    /// The names for `outside`. The graphs around this one take them from there, and do not go
    /// through its nodes again.
    fn reads_outside(&self, around: &Nodes) -> Result<Vec<String>> {
        // Those of the graphs inside were counted when they were read, if in a function. If not,
        // the first copy is as long as the file, but there is one more for each graph around.
        if around.frame.is_none() {
            let attributes = self.nodes.iter().flat_map(|node| &node.attributes);
            for graph in attributes.filter_map(|a| a.graph.as_ref()) {
                let bytes = name_bytes(&graph.outside);
                around.reading.spend(0, graph.outside.len(), bytes)?;
            }
        }
        // Those that are found here, and those that were outside when they were read: what is
        // written after that is another value.
        let own = self.constants.keys().chain(&self.inputs);
        let mut known: HashSet<&str> = own.map(String::as_str).collect();
        let mut outside = Vec::new();
        for node in &self.nodes {
            outside.extend(reads(node).filter(|name| !name.is_empty() && known.insert(name)));
            known.extend(node.outputs.iter().map(String::as_str));
        }
        let outputs = self.outputs.iter().map(String::as_str);
        outside.extend(outputs.filter(|name| known.insert(name)));
        // In a function the first copy counts too: calls make any number of them.
        around.spend(0, outside.len(), name_bytes(&outside))?;
        Ok(outside.into_iter().map(str::to_string).collect())
    }

    /// Sets `last` and `done`. An error if a value is written twice.
    fn find_last_reads(&mut self) -> Result<()> {
        let mut written: HashSet<&str> = self.constants.keys().map(String::as_str).collect();
        let made = self
            .nodes
            .iter()
            .flat_map(|n| &n.outputs)
            .filter(|name| !name.is_empty());
        for name in self.inputs.iter().chain(made) {
            if !written.insert(name) {
                let what = rewrite::told(&format!("ONNX model writes {name:?} twice"));
                return Err(Error::Value(what));
            }
        }
        let mut later: HashSet<&str> = self.outputs.iter().map(String::as_str).collect();
        let mut done: Vec<Vec<String>> = Vec::new();
        for node in self.nodes.iter().rev() {
            let names = reads(node).chain(node.outputs.iter().map(String::as_str));
            // Not those of a graph around this one: it frees them itself.
            let last = names.filter(|name| written.contains(name) && later.insert(name));
            done.push(last.map(str::to_string).collect());
        }
        done.reverse();
        let last = done.iter().enumerate();
        let last = last.flat_map(|(at, names)| names.iter().map(move |name| (name.clone(), at)));
        self.last = last.collect();
        self.done = done;
        Ok(())
    }

    /// Numbers the nodes from `next` on, those of a branch after its If. `around` is the
    /// `first_reported` of the graph around this one.
    fn number(&mut self, next: &mut usize, next_reported: &mut usize, around: usize) {
        self.first = *next;
        self.first_reported = if self.in_call { around } else { *next_reported };
        *next += self.nodes.len();
        *next_reported += self.reported.len();
        for node in &mut self.nodes {
            let graphs = node.attributes.iter_mut().filter_map(|a| a.graph.as_mut());
            graphs.for_each(|graph| graph.number(next, next_reported, self.first_reported));
        }
    }

    fn report(&self, into: &mut Vec<NodeReport>) {
        into.extend(self.reported.iter().map(|(name, operator)| NodeReport {
            name: name.clone(),
            operator: operator.clone(),
            place: Place::Nowhere,
            why: String::new(),
        }));
        for node in &self.nodes {
            let graphs = node.attributes.iter().filter_map(|a| a.graph.as_ref());
            graphs.for_each(|graph| graph.report(into));
        }
    }

    /// The values at the start of a run.
    pub(crate) fn scope<'a>(
        &'a self,
        inputs: Vec<Slot>,
        outer: Option<&'a Scope<'a>>,
    ) -> Scope<'a> {
        Scope {
            values: self.inputs.iter().map(String::as_str).zip(inputs).collect(),
            constants: &self.constants,
            outer,
        }
    }

    /// [`run`](Self::run), made apart: before it is on the heap it takes a lot of the stack, which
    /// has to hold the runs of all the branches in one another.
    pub(crate) fn run_inside<'a>(
        &'a self,
        inputs: Vec<Slot>,
        around: Around<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Slot>>> + 'a>> {
        let Around {
            scope,
            room,
            gpu,
            report,
        } = around;
        Box::pin(self.run(inputs, Some(scope), room, gpu, report))
    }

    async fn run(
        &self,
        inputs: Vec<Slot>,
        outer: Option<&Scope<'_>>,
        room: &Room,
        gpu: Option<&Gpu<'_>>,
        report: &RefCell<Vec<NodeReport>>,
    ) -> Result<Vec<Slot>> {
        // This is on the stack as often as graphs are in one another, so it holds as little as it
        // can: all that does not wait for another graph is in functions of its own.
        let mut going = Box::new(Going {
            graph: self,
            scope: self.scope(inputs, outer),
            index: 0,
            held_back: 0,
            why: String::from("no device was given"),
            room,
            gpu,
            report,
        });
        while let Some(node) = Box::pin(going.until_graph()).await? {
            let made = {
                let slots = read(&going.scope, node)?;
                control::run(node, &slots, going.around()).await
            };
            going.keep(node, made)?;
        }
        going.outputs()
    }
}

/// A graph that runs.
struct Going<'a> {
    graph: &'a Graph,
    scope: Scope<'a>,
    /// The next node.
    index: usize,
    /// The nodes before this one stay on the CPU, and why.
    held_back: usize,
    why: String,
    room: &'a Room,
    gpu: Option<&'a Gpu<'a>>,
    report: &'a RefCell<Vec<NodeReport>>,
}

impl<'a> Going<'a> {
    fn around(&self) -> Around<'_> {
        Around {
            scope: &self.scope,
            room: self.room,
            gpu: self.gpu,
            report: self.report,
        }
    }

    /// Runs the nodes up to the next one that has graphs of its own, which it gives.
    async fn until_graph(&mut self) -> Result<Option<&'a Node>> {
        while self.index < self.graph.nodes.len() {
            let node = &self.graph.nodes[self.index];
            self.room.in_time().map_err(|error| blame(error, node))?;
            if self.on_gpu()? {
                continue;
            }
            let Some(kernel) = cpu::kernel(&node.op) else {
                return Ok(Some(node));
            };
            let slots = read(&self.scope, node)?;
            if let Some(gpu) = self.gpu {
                gpu.fetch(slots.iter().flatten().copied()).await?;
            }
            let made = compute(node, kernel, &slots, self.room);
            self.keep(node, made)?;
        }
        Ok(None)
    }

    /// Whether the GPU has run the next nodes.
    fn on_gpu(&mut self) -> Result<bool> {
        let Some(gpu) = self.gpu.filter(|_| self.index >= self.held_back) else {
            return Ok(false);
        };
        let island = gpu.island(self.graph, self.index, &self.scope, self.room)?;
        let Some(made) = island.made else {
            (self.held_back, self.why) = (island.end, island.why);
            return Ok(false);
        };
        for (name, slot) in made {
            // There is room: `island` has looked.
            self.room.take(slot.bytes(), name)?;
            self.scope.values.insert(name, slot);
        }
        while self.index < island.end {
            self.tell(Place::Gpu, "");
            self.free();
            self.index += 1;
        }
        Ok(true)
    }

    /// Puts what the next node has made beside the other values, and goes on to the one after it.
    fn keep(&mut self, node: &'a Node, made: Result<Vec<Slot>>) -> Result<()> {
        let at = |error| blame(error, node);
        let made = made.map_err(at)?;
        self.tell(Place::Cpu, &self.why);
        let wanted = node.outputs.iter().rposition(|name| !name.is_empty());
        let wanted = wanted.map_or(0, |i| i + 1);
        if made.len() < wanted {
            let what = format!("{wanted} outputs, computes {}", made.len());
            return Err(at(Error::Unsupported(what)));
        }
        let named = node.outputs.iter().zip(made);
        for (name, slot) in named.filter(|(name, _)| !name.is_empty()) {
            self.room.take(slot.bytes(), name).map_err(at)?;
            self.scope.values.insert(name, slot);
        }
        self.free();
        self.index += 1;
        Ok(())
    }

    /// Writes down where the next node ran.
    fn tell(&self, place: Place, why: &str) {
        let node = &self.graph.nodes[self.index];
        let told = &mut self.report.borrow_mut()[self.graph.first_reported + node.part_of];
        // The first part on the CPU speaks for all of them. That there was nothing to compute in
        // those before, which only made shapes, is no reason if a later one has another.
        let better = place == Place::Cpu && told.why.ends_with(NOTHING) && why != NOTHING;
        if told.place != Place::Cpu || better {
            // Without a device the reason is not the part's.
            let whole = node.op == told.operator || why.is_empty() || self.gpu.is_none();
            told.why = match whole {
                true => rewrite::told(why),
                false => of_part(&node.op, &rewrite::told(why)),
            };
            told.place = place;
        }
    }

    /// Drops the values that the next node is the last to read.
    fn free(&mut self) {
        for name in &self.graph.done[self.index] {
            // The inputs were not counted.
            if let Some(value) = self.scope.values.remove(name.as_str())
                && !self.graph.input_names.contains(name)
            {
                self.room.give(value.bytes());
            }
        }
    }

    fn outputs(self) -> Result<Vec<Slot>> {
        // Those of the model are given as values: where a name is there again, as a copy.
        let copied = self.scope.outer.is_none();
        let (mut seen, mut copies) = (HashSet::new(), self.room.holding());
        let mut slots = Vec::new();
        for name in &self.graph.outputs {
            let slot = self.scope.get(name).cloned().ok_or_else(|| {
                Error::Value(format!("ONNX output {name:?} is written by nothing"))
            })?;
            if copied && !seen.insert(name) {
                copies.take(slot.bytes_of_copy(), name)?;
            }
            slots.push(slot);
        }
        Ok(slots)
    }
}

/// What the graph still holds goes with it, also when a node fails. The one around it counts its
/// outputs again.
impl Drop for Going<'_> {
    fn drop(&mut self) {
        for (name, value) in &self.scope.values {
            // The inputs were not counted.
            if !self.graph.input_names.contains(*name) {
                self.room.give(value.bytes());
            }
        }
    }
}

/// The values of a node's inputs.
fn read<'s>(scope: &'s Scope, node: &Node) -> Result<Vec<Option<&'s Slot>>> {
    let find = |name: &String| match name.as_str() {
        "" => Ok(None),
        name => scope.get(name).map(Some).ok_or_else(|| {
            Error::Value(format!(
                "ONNX node {:?} reads {name:?}, which nothing wrote",
                node.name
            ))
        }),
    };
    node.inputs.iter().map(find).collect()
}

/// Computes a node on the CPU, where all its inputs are.
fn compute(
    node: &Node,
    kernel: cpu::Kernel,
    slots: &[Option<&Slot>],
    room: &Room,
) -> Result<Vec<Slot>> {
    let inputs = slots.iter().map(|slot| slot.map(Slot::value)).collect();
    let made = kernel(&Call { node, inputs, room })?;
    let fixed = node.op == "Constant";
    let slot = if fixed { Slot::fixed } else { Slot::from };
    Ok(made.into_iter().map(slot).collect())
}

impl Runner {
    /// Reads the model's nodes and weights. Fails with the list of the operators that are not
    /// supported.
    pub fn new(model: &Model, options: RunnerOptions) -> Result<Runner> {
        let parsed = proto::parse_model(&model.bytes)?;
        let opset = parsed.opset;
        check_opset(opset)?;
        let reading = Reading::new(&parsed.functions)?;
        // Before anything else of the nodes is looked at: this error says the most.
        let mut missing: BTreeMap<(String, i64), Vec<&str>> = BTreeMap::new();
        // The nodes of the graph, of the functions that are called and of all their branches, with
        // their operator set.
        let mut lists = vec![(&parsed.graph.nodes, opset)];
        let mut called = Vec::new();
        let mut seen = HashSet::new();
        let mut next = 0;
        while let Some(&(nodes, opset)) = lists.get(next) {
            next += 1;
            for node in nodes {
                let default = proto::is_default(node.domain);
                let ours = default && node.op_type.starts_with(rewrite::OWN);
                if let Some(function) = reading.function(node).filter(|_| !ours) {
                    let proto = function.proto;
                    if seen.insert(proto.id()) {
                        called.push(function);
                        lists.push((&proto.nodes, proto.opset.unwrap_or(opset)));
                    }
                    continue;
                }
                let known = control::knows(node.op_type)
                    || rewrite::knows(node.op_type)
                    || cpu::kernel(node.op_type).is_some();
                // Only functions have overloads.
                if !known || ours || !default || !node.overload.is_empty() {
                    let (op, mut version) = parsed.operator(node);
                    if default {
                        version = opset;
                    }
                    missing.entry((op, version)).or_default().push(&node.name);
                }
                let graphs = node.attributes.iter().filter_map(|a| a.g.as_deref());
                lists.extend(graphs.map(|graph| (&graph.nodes, opset)));
            }
        }
        if !missing.is_empty() {
            return Err(graph::not_supported(&missing));
        }
        for Function { proto, inputs } in called {
            let names = proto.inputs.iter().chain(&proto.outputs).copied();
            no_names_of_ours(names_of(&proto.nodes).chain(names))?;
            if inputs.len() < proto.inputs.len() {
                let what = format!("ONNX function {:?} has two inputs of one name", proto.name);
                return Err(Error::Value(what));
            }
            // Each call goes over the defaults: those it does not use are then as many as the
            // attributes it gives.
            let mut names = HashSet::new();
            let defaults = proto.defaults.iter().map(|a| a.name);
            let mut all = proto.attributes.iter().copied().chain(defaults);
            if let Some(name) = all.find(|name| !names.insert(*name)) {
                let what = format!("ONNX function {:?} has two attributes {name:?}", proto.name);
                return Err(Error::Value(what));
            }
        }
        let file = Nodes {
            reading: &reading,
            frame: None,
            opset,
            part_of: 0,
            depth: 0,
        };
        let mut graph = Graph::read(&parsed.graph, &file)?;
        graph.number(&mut 0, &mut 0, 0);
        let mut report = Vec::new();
        graph.report(&mut report);
        let device = options.device.clone();
        Ok(Runner {
            islands: device.map(|device| Islands::new(device, options.gpu_work)),
            report: Mutex::new(report),
            graph,
            inputs: model.inputs().to_vec(),
            options,
        })
    }

    /// Runs the model once. `inputs` are by name, in any order; the outputs come with their names,
    /// in the model's order. A run that takes more than [`RunnerOptions::memory`] is an
    /// [`Error::Unsupported`]. With a device, a run of new shapes also compiles.
    ///
    /// Not in a browser, which cannot block: [`run_async`](Self::run_async) is there.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(&self, inputs: &[(&str, Value)]) -> Result<Vec<(String, Value)>> {
        let run = std::pin::pin!(self.walk(inputs, true));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        match run.poll(&mut context) {
            std::task::Poll::Ready(outputs) => outputs,
            std::task::Poll::Pending => unreachable!("a run that blocks never waits"),
        }
    }

    /// [`run`](Self::run) as a future, which waits for the GPU without blocking the thread. The
    /// CPU's part and the compiling do block it. The future is not `Send`: await it on the thread
    /// that made it. Outside of a browser it can also block for a moment, until the GPU has finished
    /// earlier work with the same buffers, whether the run before it succeeded or not.
    ///
    /// A browser tells of missing GPU memory only after the work was given to it. The run is then
    /// not done again on the CPU: it fails, or its numbers are wrong and
    /// [`Device::debug_messages`] has the error. Make a new `Runner` after that, with less
    /// [`RunnerOptions::memory`] or without a device.
    pub async fn run_async(&self, inputs: &[(&str, Value)]) -> Result<Vec<(String, Value)>> {
        self.walk(inputs, false).await
    }

    /// Where each node ran in the last run that succeeded, in the file's order; those of the
    /// branches of an If and of the body of a loop come after the nodes around it.
    pub fn report(&self) -> Vec<NodeReport> {
        self.report.lock().unwrap().clone()
    }

    /// Compiles all islands again, for errors that only a browser tells of, after a run: buffers
    /// that were made without memory stay invalid.
    #[doc(hidden)]
    pub fn forget(&self) {
        if let Some(islands) = &self.islands {
            islands.forget();
        }
    }

    /// How many islands were compiled so far.
    #[doc(hidden)]
    pub fn compiled(&self) -> u64 {
        let compiled = self.islands.as_ref().map(|islands| &islands.compiled);
        compiled.map_or(0, |count| count.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Another limit of time for the runs after this, for tests.
    #[doc(hidden)]
    pub fn set_time(&mut self, most: Option<Duration>) {
        self.options.time = most;
    }

    #[cfg(test)]
    pub(crate) fn islands(&self) -> Option<&Islands> {
        self.islands.as_ref()
    }

    async fn walk(&self, inputs: &[(&str, Value)], block: bool) -> Result<Vec<(String, Value)>> {
        // By name, `None` for one given more than once.
        let mut given = HashMap::new();
        for (name, value) in inputs {
            if !self.graph.input_names.contains(*name) {
                return Err(Error::Value(format!("ONNX model has no input {name:?}")));
            }
            let again = |found: &mut Option<&Value>| *found = None;
            given.entry(*name).and_modify(again).or_insert(Some(value));
        }
        let mut values = Vec::new();
        for info in &self.inputs {
            let Some(&Some(value)) = given.get(info.name.as_str()) else {
                return Err(Error::Value(format!(
                    "ONNX input {:?} must be given once",
                    info.name
                )));
            };
            few_in(value, &format!("ONNX input {:?}", info.name))?;
            check(info, value)?;
            values.push(Slot::from(value.clone()));
        }
        let options = &self.options;
        let room = Room::limited(options.memory, options.passes, options.time);
        let mut report = Vec::new();
        self.graph.report(&mut report);
        let report = RefCell::new(report);
        let gpu = self.islands.as_ref().map(|islands| islands.start(block));
        let gpu = gpu.as_ref();
        let outputs = self.graph.run(values, None, &room, gpu, &report).await;
        let outputs = outputs.map_err(|e| reworded(e, rewrite::told))?;
        if let Some(gpu) = gpu {
            gpu.fetch(outputs.iter()).await?;
        }
        *self.report.lock().unwrap() = report.into_inner();
        // The last one of a name is no copy, and `Going::outputs` has looked at the room for others.
        let values = outputs.into_iter().map(Slot::into_value);
        Ok(self.graph.outputs.iter().cloned().zip(values).collect())
    }
}

/// Refuses an input of another type or shape than the model says.
fn check(info: &ValueInfo, value: &Value) -> Result<()> {
    // The file gives a type or a shape to tensors alone.
    let tensor = info.element_type != ElementType::Other(0) || info.shape.is_some();
    let takes = || {
        format!(
            "ONNX input {:?} takes {} {:?}",
            info.name, info.element_type, info.shape
        )
    };
    let Value::Array(array) = value else {
        return match tensor {
            true => Err(Error::Value(format!(
                "{}, not another kind of value",
                takes()
            ))),
            false => Ok(()),
        };
    };
    let fits = |shape: &Vec<Dim>| {
        shape.len() == array.shape().len()
            && shape.iter().zip(array.shape()).all(|(d, size)| match d {
                Dim::Fixed(d) => d == size,
                Dim::Free(_) => true,
            })
    };
    let same_type = [array.element_type(), ElementType::Other(0)].contains(&info.element_type);
    if same_type && info.shape.as_ref().is_none_or(fits) {
        return Ok(());
    }
    Err(Error::Value(format!(
        "{}, not {} {:?}",
        takes(),
        array.element_type(),
        array.shape()
    )))
}

#[cfg(test)]
mod data_tests {
    use super::*;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn run(b: &ModelBuilder, memory: u64) -> Result<Vec<(String, Value)>> {
        let x = Array::new(&[1000], &[1.0f32; 1000])?;
        let options = RunnerOptions::default().memory(memory);
        Runner::new(&Model::load(&b.build())?, options)?.run(&[("x", x.into())])
    }

    /// An If over `yes`, whose branches both are an Identity of `from`.
    fn pick(b: &mut ModelBuilder, from: &str, to: &str) {
        pick_of(b, "yes", from, to);
    }

    fn pick_of(b: &mut ModelBuilder, condition: &str, from: &str, to: &str) {
        let inner = format!("inner_{to}");
        let mut branch = ModelBuilder::new(13);
        branch.output(&inner, &[-1]);
        branch.node("Identity", &[from], &[&inner], &[]);
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        b.node("If", &[condition], &[to], &graphs);
    }

    #[test]
    fn a_value_is_free_after_its_last_reader() {
        // x is the caller's: not counted. Each value of the chain takes 4000 bytes.
        let chain = |outputs: &[&str]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[-1]);
            for name in outputs {
                b.output(name, &[-1]);
            }
            b.node("Identity", &["x"], &["a"], &[]);
            b.node("Identity", &["a"], &["b"], &[]);
            b.node("Identity", &["b"], &["c"], &[]);
            b.node("Identity", &["c"], &["d"], &[]);
            b
        };
        // Two at a time.
        assert!(run(&chain(&["d"]), 8000).is_ok());
        assert!(run(&chain(&["d"]), 7999).is_err());
        // An output lives to the end.
        assert!(run(&chain(&["a", "d"]), 12000).is_ok());
        assert!(run(&chain(&["a", "d"]), 11999).is_err());
    }

    #[test]
    fn the_values_of_a_branch_are_counted_once() {
        let mut b = ModelBuilder::new(13);
        b.bools("yes", &[], &[true]);
        b.input("x", &[-1]).output("v20", &[-1]);
        let names: Vec<String> = (0..=20).map(|i| format!("v{i}")).collect();
        b.node("Identity", &["x"], &["v0"], &[]);
        for pair in names.windows(2) {
            pick(&mut b, &pair[0], &pair[1]);
        }
        // The one that is read, the one in the branch and the one the If makes of it.
        assert!(run(&b, 12_000).is_ok());
    }

    #[test]
    fn an_if_has_as_many_outputs_as_its_branches() {
        let mut branch = ModelBuilder::new(13);
        branch.output("one", &[-1]).output("two", &[-1]);
        branch.node("Identity", &["x"], &["one"], &[]);
        branch.node("Identity", &["x"], &["two"], &[]);
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut b = ModelBuilder::new(13);
        b.bools("yes", &[], &[true]);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("If", &["yes"], &["y"], &graphs);
        assert!(run(&b, 1 << 20).is_err());
    }

    #[test]
    fn weights_of_floats_of_6_bits_are_unsupported() {
        // FLOAT6E2M3 and FLOAT6E3M2: four in three bytes, in an initializer or a Constant.
        for data_type in [27, 28] {
            let mut weight = ModelBuilder::new(27);
            weight.raw("w", &[4], data_type, &[0; 3]);
            let mut constant = ModelBuilder::new(27);
            constant.constant("w", &[4], data_type, &[0; 3]);
            for mut b in [weight, constant] {
                b.input("x", &[-1]).output("w", &[4]);
                let (unsupported, what) = failure(&b);
                assert!(unsupported, "{what}");
            }
        }
    }

    #[test]
    fn packed_weights_are_unsupported() {
        // Two of each in one byte: int4, uint4, float4e2m1, int2, uint2.
        for data_type in [21, 22, 23, 25, 26] {
            let mut b = ModelBuilder::new(21);
            b.raw("w", &[2], data_type, &[0x21]);
            b.input("x", &[-1]).output("w", &[2]);
            let error = run(&b, 1 << 20).unwrap_err();
            assert!(matches!(error, Error::Unsupported(_)), "{error}");
        }
    }

    /// The kind and the text of the error of building and running `b`.
    fn failure(b: &ModelBuilder) -> (bool, String) {
        match run(b, 3_000_000).map(|_| ()).unwrap_err() {
            Error::Unsupported(what) => (true, what),
            Error::Value(what) => (false, what),
            other => panic!("{other:?}"),
        }
    }

    fn refused_rank(b: &ModelBuilder, node: &str) {
        let (unsupported, what) = failure(b);
        assert!(unsupported && what.contains("dimensions"), "{what}");
        assert!(what.contains(node), "{node}: {what}");
    }

    #[test]
    fn a_rank_from_the_data_is_bounded() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]);
        b.ints("length", &[1], &[100_000]).ints("one", &[1], &[1]);
        b.floats("y", &[1], &[1.0]);
        b.node("ConstantOfShape", &["length"], &["zeros"], &[]);
        b.node("Shape", &["zeros"], &["long"], &[]);
        b.node("Expand", &["one", "long"], &["ones"], &[]);
        for i in 0..300 {
            let name = format!("r{i}");
            b.output(&name, &[-1]);
            b.node("Reshape", &["y", "ones"], &[&name], &[]);
        }
        refused_rank(&b, "Reshape_r0");
    }

    #[test]
    fn no_operator_makes_more_dimensions() {
        let node = |op: &str, inputs: &[&str]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[-1]).output("y", &[-1]);
            b.ints("ones", &[33], &[1; 33]);
            b.ints("axes", &[32], &(0..32).collect::<Vec<i64>>());
            b.raw("deep", &[1; 17], 7, &0i64.to_le_bytes());
            b.node(op, inputs, &["y"], &[]);
            b
        };
        refused_rank(&node("Expand", &["x", "ones"]), "Expand_y");
        refused_rank(&node("ConstantOfShape", &["ones"]), "ConstantOfShape_y");
        refused_rank(&node("Unsqueeze", &["x", "axes"]), "Unsqueeze_y");
        refused_rank(&node("Unsqueeze", &["x", "ones"]), "Unsqueeze_y");
        refused_rank(&node("Squeeze", &["x", "ones"]), "Squeeze_y");
        refused_rank(&node("Reshape", &["x", "ones"]), "Reshape_y");
        // 17 dimensions of indices in each.
        let mut b = node("Gather", &["x", "deep"]);
        b.output("z", &[-1]);
        b.node("Gather", &["y", "deep"], &["z"], &[]);
        refused_rank(&b, "Gather_z");
    }

    #[test]
    fn what_comes_in_has_at_most_as_many_dimensions() {
        let one = 1.0f32.to_le_bytes();
        let identity = || {
            let mut b = ModelBuilder::new(13);
            b.input_of("x", 0, None).output("y", &[-1]);
            b.node("Identity", &["x"], &["y"], &[]);
            b
        };
        let mut b = identity();
        b.raw("w", &[1; 33], 1, &one);
        refused_rank(&b, "\"w\"");
        let mut b = identity();
        b.constant("c", &[1; 33], 1, &one);
        refused_rank(&b, "Constant_c");
        // The inputs of a run, also those inside of a sequence.
        let deep = Value::from(Array::new(&[1; 33], &[1.0f32]).unwrap());
        let runner = Runner::new(
            &Model::load(&identity().build()).unwrap(),
            RunnerOptions::default(),
        )
        .unwrap();
        for x in [deep.clone(), Value::Sequence(vec![deep])] {
            let error = runner.run(&[("x", x)]).unwrap_err();
            assert!(matches!(error, Error::Unsupported(_)), "{error}");
            assert!(error.to_string().contains("\"x\""), "{error}");
        }
    }

    /// One node named in the error, and once.
    fn names(b: &ModelBuilder, unsupported: bool, node: &str) {
        let (kind, what) = failure(b);
        assert_eq!(kind, unsupported, "{what}");
        assert!(what.starts_with(&format!("ONNX node {node}")), "{what}");
        assert_eq!(what.matches("ONNX node").count(), 1, "{what}");
    }

    #[test]
    fn errors_name_the_node() {
        let graph = || {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[-1]).output("y", &[-1]);
            b
        };
        let mut b = graph();
        b.floats("square", &[1, 1], &[1.0]);
        b.node("EyeLike", &["square"], &["y"], &[Attr::Int("dtype", 17)]);
        names(&b, true, "\"EyeLike_y\" (EyeLike)");

        let mut b = graph();
        b.raw("one", &[], 17, &[1]);
        b.node("Range", &["one", "one", "one"], &["y"], &[]);
        names(&b, true, "\"Range_y\" (Range)");

        let mut b = graph();
        b.floats("half", &[], &[0.5]);
        pick_of(&mut b, "half", "x", "y");
        names(&b, false, "\"If_y\" (If)");

        let mut b = graph();
        b.floats("half", &[], &[0.5]);
        b.node("Dropout", &["x", "half", "half"], &["y"], &[]);
        names(&b, false, "\"Dropout_y\" (Dropout)");

        let mut b = graph();
        b.constant("y", &[2], 22, &[0x21]);
        names(&b, true, "\"Constant_y\" (Constant)");

        // Out of a branch, the node inside of it.
        let mut branch = ModelBuilder::new(13);
        branch.output("inside", &[-1]);
        branch.node("EyeLike", &["x"], &["inside"], &[]);
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut b = graph();
        b.bools("yes", &[], &[true]);
        b.node("If", &["yes"], &["y"], &graphs);
        names(&b, false, "\"EyeLike_inside\" (EyeLike)");
    }

    #[test]
    fn sparse_initializers_are_unsupported() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.sparse_initializer();
        b.node("Identity", &["x"], &["y"], &[]);
        let (unsupported, what) = failure(&b);
        assert!(unsupported && what.contains("sparse"), "{what}");

        // Those of a branch too.
        let mut branch = ModelBuilder::new(13);
        branch.output("inside", &[-1]);
        branch.sparse_initializer();
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.bools("yes", &[], &[true]);
        b.node("If", &["yes"], &["y"], &graphs);
        let (unsupported, what) = failure(&b);
        assert!(unsupported && what.contains("sparse"), "{what}");
    }

    #[test]
    fn a_tensor_input_takes_a_tensor() {
        let tensor = Value::from(Array::new(&[1], &[1.0f32]).unwrap());
        let values = [Value::Nothing, Value::Sequence(vec![tensor])];
        // Declared with a type and a shape, or with a type alone.
        for dims in [Some(&[1][..]), None] {
            let mut b = ModelBuilder::new(13);
            b.input_of("x", 1, dims).output("y", &[-1]);
            b.node("Identity", &["x"], &["y"], &[]);
            let model = Model::load(&b.build()).unwrap();
            let runner = Runner::new(&model, RunnerOptions::default()).unwrap();
            for x in &values {
                let error = runner.run(&[("x", x.clone())]).unwrap_err();
                assert!(error.to_string().contains("takes float"), "{error}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn runner(b: &ModelBuilder) -> Result<Runner> {
        Runner::new(&Model::load(&b.build())?, RunnerOptions::default())
    }

    fn floats(values: &[f32]) -> Value {
        Array::new(&[values.len()], values).unwrap().into()
    }

    fn message<T>(result: Result<T>) -> String {
        result.map(|_| ()).unwrap_err().to_string()
    }

    #[test]
    fn every_missing_operator_is_named() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("z", &[-1]);
        b.node("NoSuch", &["x"], &["y"], &[]);
        b.node_in("elsewhere", "Relu", &["y"], &["z"], &[]);
        let message = message(runner(&b));
        assert!(
            message.contains("NoSuch (opset 13; nodes NoSuch_y)"),
            "{message}"
        );
        assert!(message.contains("elsewhere.Relu"), "{message}");
    }

    #[test]
    fn inputs_are_checked() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2]).output("y", &[2]);
        b.node("Relu", &["x"], &["y"], &[]);
        let runner = runner(&b).unwrap();
        assert!(message(runner.run(&[])).contains("must be given once"));
        let x = floats(&[1.0, 2.0]);
        assert!(message(runner.run(&[("x", x.clone()), ("x", x.clone())])).contains("once"));
        assert!(message(runner.run(&[("x", x), ("z", floats(&[]))])).contains("no input \"z\""));
        assert!(message(runner.run(&[("x", floats(&[1.0; 3]))])).contains("not float [3]"));
        let ints = Array::new(&[2], &[1i64, 2]).unwrap();
        assert!(message(runner.run(&[("x", ints.into())])).contains("not int64 [2]"));
    }

    #[test]
    fn shapes_may_change_from_run_to_run() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Add", &["x", "x"], &["y"], &[]);
        let runner = runner(&b).unwrap();
        for values in [&[1.0f32, 2.0][..], &[3.0], &[]] {
            let y = runner.run(&[("x", floats(values))]).unwrap();
            let doubled: Vec<f32> = values.iter().map(|v| v * 2.0).collect();
            assert_eq!(y, [("y".to_string(), floats(&doubled))]);
        }
    }

    #[test]
    fn a_branch_sees_the_values_around_it() {
        let branch = |op| {
            let mut b = ModelBuilder::new(13);
            b.output("inside", &[-1]);
            // `twice` is read nowhere else: it must live until here.
            b.node(op, &["twice", "x"], &["inside"], &[]);
            b
        };
        let (then, other) = (branch("Add"), branch("Sub"));
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Add", &["x", "x"], &["twice"], &[]);
        b.node("Constant", &[], &["one"], &[Attr::Ints("value_ints", &[1])]);
        b.node("Equal", &["one", "one"], &["yes"], &[]);
        let graphs = [
            Attr::Graph("then_branch", &then),
            Attr::Graph("else_branch", &other),
        ];
        b.node("If", &["yes"], &["y"], &graphs);
        let y = runner(&b)
            .unwrap()
            .run(&[("x", floats(&[1.0, 2.0]))])
            .unwrap();
        assert_eq!(y[0].1, floats(&[3.0, 6.0]));
    }

    #[test]
    fn memory_is_bounded() {
        let mut b = ModelBuilder::new(13);
        b.ints("shape", &[2], &[1 << 20, 1 << 20]);
        b.input("x", &[1]).output("y", &[-1, -1]);
        b.node("Expand", &["x", "shape"], &["y"], &[]);
        assert!(message(runner(&b).unwrap().run(&[("x", floats(&[1.0]))])).contains("memory"));
        // What is not read any more does not count: forty values of 4 KB each, in 100 KB.
        let mut b = ModelBuilder::new(13);
        b.input("v0", &[-1]).output("v40", &[-1]);
        let names: Vec<String> = (0..=40).map(|i| format!("v{i}")).collect();
        for pair in names.windows(2) {
            b.node("Relu", &[&pair[0]], &[&pair[1]], &[]);
        }
        let model = Model::load(&b.build()).unwrap();
        let input = [("v0", floats(&[1.0; 1000]))];
        let run = |bytes| Runner::new(&model, RunnerOptions::default().memory(bytes))?.run(&input);
        assert!(run(100_000).is_ok());
        assert!(message(run(10_000)).contains("memory"));
    }

    #[test]
    fn many_inputs() {
        const COUNT: usize = 20_000;
        let names: Vec<String> = (0..COUNT).map(|i| format!("i{i}")).collect();
        let made: Vec<String> = (0..COUNT).map(|i| format!("o{i}")).collect();
        let mut b = ModelBuilder::new(13);
        for (from, to) in names.iter().zip(&made) {
            b.input(from, &[1]).output(to, &[1]);
            b.node("Identity", &[from], &[to], &[]);
        }
        let runner = runner(&b).unwrap();
        let one = floats(&[1.0]);
        let mut inputs: Vec<(&str, Value)> =
            names.iter().map(|n| (n.as_str(), one.clone())).collect();
        let start = std::time::Instant::now();
        assert_eq!(runner.run(&inputs).unwrap().len(), COUNT);
        println!("{COUNT} inputs ran in {:?}", start.elapsed());
        inputs.push(("i7", one.clone()));
        assert!(message(runner.run(&inputs)).contains("\"i7\" must be given once"));
        // An unknown one is said first.
        inputs.push(("z", one));
        assert!(message(runner.run(&inputs)).contains("no input \"z\""));
        inputs.truncate(COUNT - 1);
        let missing = format!("\"i{}\" must be given once", COUNT - 1);
        assert!(message(runner.run(&inputs)).contains(&missing));
    }

    #[test]
    fn a_value_written_twice_or_never_is_an_error() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Relu", &["x"], &["y"], &[]);
        b.node("Exp", &["x"], &["y"], &[]);
        assert!(message(runner(&b)).contains("twice"));
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Add", &["x", "lost"], &["y"], &[]);
        assert!(message(runner(&b).unwrap().run(&[("x", floats(&[1.0]))])).contains("\"lost\""));
    }

    /// A value, and the two sides of an If over `yes`.
    fn with_an_if() -> ModelBuilder {
        let branch = |op, name| {
            let mut b = ModelBuilder::new(13);
            b.output(name, &[-1]);
            b.node(op, &["twice"], &[name], &[]);
            b
        };
        let (then, other) = (branch("Exp", "e"), branch("Tanh", "t"));
        let mut b = ModelBuilder::new(13);
        b.input_of("yes", 9, Some(&[]));
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Add", &["x", "x"], &["twice"], &[]);
        let graphs = [
            Attr::Graph("then_branch", &then),
            Attr::Graph("else_branch", &other),
        ];
        b.node("If", &["yes"], &["y"], &graphs);
        b
    }

    fn given(yes: bool) -> [(&'static str, Value); 2] {
        let yes = Array::new(&[], &[yes]).unwrap();
        [("yes", yes.into()), ("x", floats(&[1.0, 2.0]))]
    }

    #[test]
    fn a_report_says_where_each_node_ran() {
        let runner = runner(&with_an_if()).unwrap();
        let places = |runner: &Runner| -> Vec<(String, Place)> {
            let nodes = runner.report().into_iter();
            nodes.map(|node| (node.operator, node.place)).collect()
        };
        let named = |places: [Place; 4]| -> Vec<(String, Place)> {
            let names = ["Add", "If", "Exp", "Tanh"].map(String::from);
            names.into_iter().zip(places).collect()
        };
        assert_eq!(places(&runner), named([Place::Nowhere; 4]));
        let (cpu, nowhere) = (Place::Cpu, Place::Nowhere);
        runner.run(&given(true)).unwrap();
        assert_eq!(places(&runner), named([cpu, cpu, cpu, nowhere]));
        runner.run(&given(false)).unwrap();
        assert_eq!(places(&runner), named([cpu, cpu, nowhere, cpu]));
        for node in runner.report().iter().filter(|n| n.place == cpu) {
            assert_eq!(node.why, "no device was given", "{node:?}");
        }
        assert_eq!(runner.compiled(), 0);
    }

    #[test]
    fn a_run_as_a_future_gives_the_same() {
        let runner = runner(&with_an_if()).unwrap();
        let inputs = given(true);
        let run = std::pin::pin!(runner.run_async(&inputs));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let std::task::Poll::Ready(made) = run.poll(&mut context) else {
            panic!("it waits for nothing")
        };
        assert_eq!(made.unwrap(), runner.run(&inputs).unwrap());
    }

    #[test]
    fn the_room_comes_back() {
        let mut b = ModelBuilder::new(13);
        let to = |kind| [Attr::Int("to", kind)];
        b.input("x", &[-1]);
        for name in ["a", "c", "d", "s", "same"] {
            b.output_of(name, 0, None);
        }
        b.node("Exp", &["x"], &["a"], &[]);
        b.node("Cast", &["x"], &["c"], &to(6));
        b.node("Cast", &["c"], &["f"], &to(1));
        b.node("Add", &["f", "a"], &["d"], &[]);
        b.node("Shape", &["d"], &["s"], &[]);
        b.node("Identity", &["a"], &["same"], &[]);
        let model = Model::load(&b.build()).unwrap();
        let (device, _) = crate::fake::fake(None);
        for device in [None, Some(&device)] {
            let options = RunnerOptions::default().gpu_work(0);
            let options = match device {
                Some(device) => options.device(device),
                None => options,
            };
            let runner = Runner::new(&model, options).unwrap();
            for _ in 0..3 {
                let room = Room::new(1 << 20);
                let report = RefCell::new(runner.report());
                let gpu = runner.islands.as_ref().map(|islands| islands.start(true));
                let x = vec![Slot::from(floats(&[1.0; 100]))];
                let run = runner.graph.run(x, None, &room, gpu.as_ref(), &report);
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                let made = std::pin::pin!(run).poll(&mut context);
                assert!(matches!(made, std::task::Poll::Ready(Ok(_))));
                assert_eq!(room.left.get(), 1 << 20);
                let on_gpu = report.borrow().iter().any(|n| n.place == Place::Gpu);
                assert_eq!(on_gpu, device.is_some());
            }
        }
    }

    /// Whether a run on this much memory succeeds, and how much is left after it.
    fn left_of(runner: &Runner, inputs: Vec<Slot>, bytes: u64) -> (bool, u64) {
        left_in(runner, inputs, Room::new(bytes))
    }

    fn left_in(runner: &Runner, inputs: Vec<Slot>, room: Room) -> (bool, u64) {
        let report = RefCell::new(runner.report());
        let gpu = runner.islands.as_ref().map(|islands| islands.start(true));
        let run = runner.graph.run(inputs, None, &room, gpu.as_ref(), &report);
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let std::task::Poll::Ready(made) = std::pin::pin!(run).poll(&mut context) else {
            panic!("a run that blocks never waits")
        };
        (made.is_ok(), room.left.get())
    }

    #[test]
    fn the_room_of_inner_graphs_comes_back() {
        // Each graph holds a value of its own while the one inside of it runs.
        let graph = |held: &str, to: &str, inside: Option<[&ModelBuilder; 2]>| {
            let mut b = ModelBuilder::new(13);
            b.output(to, &[-1]);
            b.node("Exp", &["x"], &[held], &[]);
            let made = format!("made_{to}");
            match inside {
                Some([then, other]) => {
                    let graphs = [
                        Attr::Graph("then_branch", then),
                        Attr::Graph("else_branch", other),
                    ];
                    b.node("If", &["yes"], &[&made], &graphs);
                }
                None => {
                    b.node("Tanh", &["x"], &[&made], &[]);
                }
            }
            b.node("Add", &[held, &made], &[to], &[]);
            b
        };
        let good = graph("h3", "l3", None);
        // This one fails while all the others hold something: 100 and 3 do not broadcast.
        let mut bad = ModelBuilder::new(13);
        bad.output("m3", &[-1]).floats("three", &[3], &[0.0; 3]);
        bad.node("Exp", &["x"], &["h"], &[]);
        bad.node("Add", &["h", "three"], &["sum"], &[]);
        bad.node("Add", &["h", "sum"], &["m3"], &[]);
        let second = graph("h2", "l2", Some([&good, &bad]));
        let mut b = graph("h1", "l1", Some([&second, &second]));
        b.input("x", &[-1]).input_of("yes", 9, Some(&[]));
        let model = Model::load(&b.build()).unwrap();
        let (device, _) = crate::fake::fake(None);
        for device in [None, Some(&device)] {
            let options = RunnerOptions::default().gpu_work(0);
            let options = match device {
                Some(device) => options.device(device),
                None => options,
            };
            let runner = Runner::new(&model, options).unwrap();
            let given = |yes: bool| {
                let yes = Value::from(Array::new(&[], &[yes]).unwrap());
                vec![Slot::from(floats(&[1.0; 100])), Slot::from(yes)]
            };
            for _ in 0..3 {
                assert_eq!(left_of(&runner, given(true), 1 << 20), (true, 1 << 20));
                assert_eq!(left_of(&runner, given(false), 1 << 20), (false, 1 << 20));
            }
            // Too little, first in the model and then further and further in: a value has 400 bytes.
            for bytes in [399, 799, 1199, 1599] {
                assert_eq!(left_of(&runner, given(true), bytes), (false, bytes));
            }
        }
    }

    /// Nodes of a body: `next` and `out` of the state `s`, one of 100 floats, and of `e`, another.
    /// The third pass fails if `picks` has two elements. The passes are counted in `c`.
    fn passing(b: &mut ModelBuilder) {
        // Of doubles, which only the CPU takes: a GPU does not refuse a wrong index.
        b.node("Gather", &["picks", "c"], &["picked"], &[]);
        b.node("Cast", &["picked"], &["pick"], &[Attr::Int("to", 1)]);
        b.node("Add", &["c", "one"], &["counted"], &[]);
        b.node("Exp", &["e"], &["held"], &[]);
        b.node("Add", &["s", "held"], &["sum"], &[]);
        b.node("Mul", &["sum", "pick"], &["next"], &[]);
        b.node("Tanh", &["next"], &["out"], &[]);
    }

    /// Models of one input `x` of 5 x 100 floats, with a node of 5 passes whose values are of 400
    /// bytes, and an Exp before and after it.
    fn models_of_passes() -> Vec<(&'static str, ModelBuilder)> {
        let around = |opset: i64, inner: &dyn Fn(&mut ModelBuilder)| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[5, 100]).input_of("picks", 11, None);
            b.ints("one", &[], &[1]).ints("zero", &[], &[0]);
            b.ints("n", &[], &[5]).floats("first", &[100], &[0.0; 100]);
            b.node("Exp", &["x"], &["w"], &[]);
            inner(&mut b);
            b.output_of("y", 1, None).output_of("all", 1, None);
            b
        };
        let mut looped = ModelBuilder::new(21);
        looped.input_of("c", 7, Some(&[])).input_of("on", 9, None);
        looped.input("s", &[100]).output_of("on", 9, None);
        looped.output("next", &[100]).output("out", &[100]);
        looped.node("Gather", &["w", "c"], &["e"], &[]);
        passing(&mut looped);
        let by_loop = around(21, &|b| {
            let body = [Attr::Graph("body", &looped)];
            b.node("Loop", &["n", "", "first"], &["last", "all"], &body);
            b.node("Exp", &["last"], &["y"], &[]);
        });
        let scanned = |opset: i64| {
            let mut inner = ModelBuilder::new(opset);
            inner.input_of("c", 7, Some(&[])).input("s", &[100]);
            inner.input("e", &[100]).output_of("counted", 7, Some(&[]));
            inner.output("next", &[100]).output("out", &[100]);
            passing(&mut inner);
            inner
        };
        let inner = scanned(21);
        let by_scan = around(21, &|b| {
            let attributes = [
                Attr::Graph("body", &inner),
                Attr::Int("num_scan_inputs", 1),
                Attr::Ints("scan_output_axes", &[1]),
            ];
            let outputs = ["count", "last", "all"];
            b.node("Scan", &["zero", "first", "w"], &outputs, &attributes);
            b.node("Exp", &["last"], &["y"], &[]);
        });
        // Two parts, of 3 passes and of 2.
        let inner = scanned(8);
        let by_batch = around(8, &|b| {
            b.ints("lengths", &[2], &[3, 2])
                .ints("zeros", &[2], &[0; 2]);
            b.floats("firsts", &[2, 100], &[0.0; 200]);
            b.node("Unsqueeze", &["w"], &["w1"], &[Attr::Ints("axes", &[0])]);
            b.node("Concat", &["w1", "w1"], &["w2"], &[Attr::Int("axis", 0)]);
            let attributes = [Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
            let inputs = ["lengths", "zeros", "firsts", "w2"];
            b.node("Scan", &inputs, &["count", "last", "all"], &attributes);
            b.node("Exp", &["last"], &["y"], &[]);
        });
        vec![("Loop", by_loop), ("Scan", by_scan), ("Scan 8", by_batch)]
    }

    #[test]
    fn the_room_comes_back_wherever_a_loop_fails() {
        let (device, _) = crate::fake::fake(None);
        for (name, b) in models_of_passes() {
            let model = Model::load(&b.build()).unwrap();
            for on_device in [false, true] {
                let options = RunnerOptions::default().gpu_work(0);
                let options = match on_device {
                    true => options.device(&device),
                    false => options,
                };
                let runner = Runner::new(&model, options).unwrap();
                let given = |picks: usize| {
                    let x = Array::new(&[5, 100], &[1.0f32; 500]).unwrap();
                    let picks = Array::new(&[picks], &vec![1.0f64; picks]).unwrap();
                    vec![Slot::from(Value::from(x)), Slot::from(Value::from(picks))]
                };
                let whole = 1 << 20;
                assert_eq!(left_of(&runner, given(5), whole), (true, whole), "{name}");
                // The third pass fails.
                assert_eq!(left_of(&runner, given(2), whole), (false, whole), "{name}");
                // Each pass is one too many.
                for passes in 0..=5 {
                    let room = Room::limited(whole, passes, None);
                    let left = left_in(&runner, given(5), room);
                    assert_eq!(left, (passes == 5, whole), "{name}: {passes} passes");
                }
                // The room ends in every place where something is taken.
                let mut ran = [0, 0];
                for bytes in (0..60_000).step_by(396) {
                    let (runs, left) = left_of(&runner, given(5), bytes);
                    assert_eq!(left, bytes, "{name}");
                    ran[usize::from(runs)] += 1;
                }
                assert!(ran.iter().all(|n| *n > 20), "{name}: {ran:?}");
            }
        }
    }

    #[test]
    fn many_empty_tensors_of_a_sequence_take_room() {
        let mut inner = ModelBuilder::new(21);
        inner.input("a", &[-1]);
        let names: Vec<String> = (0..100).map(|i| format!("y{i}")).collect();
        for name in &names {
            inner
                .node("Identity", &["a"], &[name], &[])
                .output(name, &[-1]);
        }
        let mut b = ModelBuilder::new(21);
        b.input_of("s", 0, None);
        for name in &names {
            b.output_of(name, 0, None);
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        b.node(
            "SequenceMap",
            &["s"],
            &names,
            &[Attr::Graph("body", &inner)],
        );
        let model = Model::load(&b.build()).unwrap();
        let runner = Runner::new(&model, RunnerOptions::default()).unwrap();
        let given = || vec![Slot::from(Value::Sequence(vec![floats(&[]); 1000]))];
        // 100 sequences of 1000 values, each of its own size, that of a shape of one dimension and
        // that of the header of its elements.
        let whole = 100 * 1000 * (size_of::<Value>() + size_of::<usize>() + 64) as u64;
        assert_eq!(left_of(&runner, given(), 0), (false, 0));
        assert_eq!(left_of(&runner, given(), whole - 1), (false, whole - 1));
        assert_eq!(left_of(&runner, given(), whole), (true, whole));
    }

    #[test]
    fn copies_of_a_sequence_in_the_outputs_take_room() {
        let mut inner = ModelBuilder::new(21);
        inner.input("a", &[-1]).output("y", &[-1]);
        inner.node("Identity", &["a"], &["y"], &[]);
        let given = Value::Sequence(vec![floats(&[]); 100]);
        // The sequence given and one that is computed, each so many times.
        let run = |times: [usize; 2], memory: u64| {
            let mut b = ModelBuilder::new(21);
            b.input_of("s", 0, None);
            b.node(
                "SequenceMap",
                &["s"],
                &["t"],
                &[Attr::Graph("body", &inner)],
            );
            for (name, times) in ["s", "t"].iter().zip(times) {
                (0..times).for_each(|_| drop(b.output_of(name, 0, None)));
            }
            let model = Model::load(&b.build()).unwrap();
            let runner = Runner::new(&model, RunnerOptions::default().memory(memory)).unwrap();
            let made = runner.run(&[("s", given.clone())])?;
            assert_eq!(made.len(), times[0] + times[1]);
            assert!(made.iter().all(|(_, value)| *value == given));
            Ok(())
        };
        // Once each they are no copies: the least memory is that of the values.
        let least = given.bytes();
        run([1, 1], least).unwrap();
        assert!(message(run([1, 1], least - 1)).contains("memory"));
        // A copy shares the elements, but has a list of its own.
        let copy = 100 * (size_of::<Value>() + size_of::<usize>()) as u64;
        for (times, name) in [([50, 1], "\"s\""), ([1, 50], "\"t\"")] {
            run(times, least + 49 * copy).unwrap();
            let refused = message(run(times, least + 49 * copy - 1));
            assert!(
                refused.contains("memory") && refused.contains(name),
                "{refused}"
            );
        }
    }

    #[test]
    fn the_room_comes_back_from_a_sequence_map() {
        let mut inner = ModelBuilder::new(21);
        inner
            .input("a", &[-1])
            .output("y", &[-1])
            .output("z", &[-1]);
        inner.node("Exp", &["a"], &["y"], &[]);
        // Fails for another size than 100.
        inner.node("Add", &["y", "hundred"], &["z"], &[]);
        let mut b = ModelBuilder::new(21);
        b.input_of("s", 0, None)
            .floats("hundred", &[100], &[0.0; 100]);
        b.output_of("ys", 0, None).output_of("zs", 0, None);
        let body = [Attr::Graph("body", &inner)];
        b.node("SequenceMap", &["s"], &["ys", "zs"], &body);
        let model = Model::load(&b.build()).unwrap();
        let runner = Runner::new(&model, RunnerOptions::default()).unwrap();
        let given = |sizes: &[usize]| {
            let all = sizes.iter().map(|size| floats(&vec![1.0; *size]));
            vec![Slot::from(Value::Sequence(all.collect()))]
        };
        let whole = 1 << 20;
        assert_eq!(left_of(&runner, given(&[100; 5]), whole), (true, whole));
        let failing = left_of(&runner, given(&[100, 100, 99]), whole);
        assert_eq!(failing, (false, whole));
        let mut ran = [0, 0];
        for bytes in (0..12_000).step_by(196) {
            let (runs, left) = left_of(&runner, given(&[100; 5]), bytes);
            assert_eq!(left, bytes);
            ran[usize::from(runs)] += 1;
        }
        assert!(ran.iter().all(|n| *n > 5), "{ran:?}");
    }
}
