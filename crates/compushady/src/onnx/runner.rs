//! A model run node by node, with shapes that are known only then: on the CPU, and on a GPU the
//! stretches of nodes that `islands` finds.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;

use super::cpu::{self, Attribute, Call, Node, Room};
use super::islands::{Gpu, Islands, NOTHING, Slot};
use super::proto::{self, AttributeProto, FunctionProto, GraphProto, NodeProto};
use super::value::{Array, Value};
use super::{Dim, ElementType, Model, ValueInfo, graph, rewrite};
use crate::{Device, Error, Result};

const GPU_WORK: u64 = 1 << 18;

/// Where a node ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Place {
    Cpu,
    Gpu,
    /// It is in the branch of an If that was not taken, or no run has succeeded yet.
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
        }
    }
}

impl RunnerOptions {
    /// The most bytes the values of one run may take together, those of the inputs and the weights
    /// not counted: a model that asks for more is an [`Error::Unsupported`]. A value that shares its
    /// elements with another, as that of an Identity or a Reshape does, counts too. The working
    /// copies of a node, of up to 16 bytes an element (of strings, their length and 24 bytes), are
    /// each checked against what is left, but come on top: the process can take more than this.
    ///
    /// With a [`device`](Self::device) nodes go there only while their buffers fit in what the values
    /// and the buffers before them leave, and else run on the CPU. The values made after them do not
    /// count those buffers, which stay to the end of the run: a run can hold up to about twice this
    /// in all. Besides, these are not counted:
    ///
    /// - the weights on the GPU;
    /// - what it takes to compile, which copies the weights and computes what depends on shapes and
    ///   constants alone;
    /// - what stays compiled between the runs: for each place in the model where nodes went to the
    ///   GPU, up to two copies of the last four sets of shapes, with their weights.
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
}

/// The nodes of a model, or of a branch of an If.
pub(crate) struct Graph {
    pub nodes: Vec<Node>,
    /// The number of its first node among those of the model and of its branches.
    pub first: usize,
    /// The names and operators of the nodes of the file, and the place of the first in the report.
    reported: Vec<(String, String)>,
    first_reported: usize,
    /// The last node that reads each value; not of those that live to the end.
    pub last: HashMap<String, usize>,
    constants: HashMap<String, Slot>,
    inputs: Vec<String>,
    /// The names in `inputs`.
    input_names: HashSet<String>,
    outputs: Vec<String>,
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

/// The names a node reads, also inside of its branches.
fn reads(node: &Node) -> Vec<&str> {
    let mut names: Vec<&str> = node.inputs.iter().map(String::as_str).collect();
    for graph in node.attributes.iter().filter_map(|a| a.graph.as_ref()) {
        names.extend(graph.nodes.iter().flat_map(reads));
        names.extend(graph.outputs.iter().map(String::as_str));
    }
    names
}

/// The error with the node it is of before it, unless one is named already: that of a branch is
/// closer to what is wrong than its If.
fn at_node(error: Error, name: &str, op: &str) -> Error {
    let named = |what: String| match what.starts_with("ONNX node ") {
        true => what,
        false => format!("ONNX node {name:?} ({op}): {what}"),
    };
    match error {
        Error::Value(what) => Error::Value(named(what)),
        Error::Unsupported(what) => Error::Unsupported(named(what)),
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

/// The most nodes that the calls of a model's functions may become, and the bytes of the tensors in
/// them: a small file can call for any number.
const MOST_CALLED: usize = 1 << 20;
const MOST_COPIED: usize = 1 << (usize::BITS / 4 + 14);
/// The most functions that call one another.
const MOST_NESTED: usize = 64;

/// What the graphs of a model are read with.
pub(crate) struct Reading<'a> {
    functions: HashMap<(&'a str, &'a str, &'a str), &'a FunctionProto<'a>>,
    names: Cell<usize>,
    called: Cell<usize>,
    copied: Cell<usize>,
}

impl<'a> Reading<'a> {
    pub(crate) fn new(functions: &'a [FunctionProto<'a>]) -> Reading<'a> {
        let named = |f: &'a FunctionProto<'a>| ((domain(f.domain), f.name, f.overload), f);
        Reading {
            functions: functions.iter().map(named).collect(),
            names: Cell::new(0),
            called: Cell::new(0),
            copied: Cell::new(0),
        }
    }

    fn function(&self, node: &NodeProto) -> Option<&'a FunctionProto<'a>> {
        let key = (domain(node.domain), node.op_type, node.overload);
        self.functions.get(&key).copied()
    }
}

/// ONNX's own domain by one of its names.
fn domain(name: &str) -> &str {
    if proto::is_default(name) { "" } else { name }
}

/// The call of a function that nodes are read for: names are its own, but for those of its inputs.
struct Frame<'f> {
    inputs: HashMap<&'f str, String>,
    prefix: String,
    attributes: Vec<Attribute>,
    depth: usize,
}

fn renamed(frame: Option<&Frame>, name: &str) -> String {
    match frame {
        Some(frame) if !name.is_empty() => match frame.inputs.get(name) {
            Some(given) => given.clone(),
            None => format!("{}{name}", frame.prefix),
        },
        _ => name.to_string(),
    }
}

/// Reads nodes of a file, each as those that do it, up to the calls of functions.
struct Nodes<'a, 'f> {
    reading: &'f Reading<'a>,
    frame: Option<&'f Frame<'f>>,
    opset: i64,
    part_of: usize,
}

impl Nodes<'_, '_> {
    fn add(&self, from: &NodeProto, into: &mut Vec<Node>) -> Result<()> {
        let made = match self.reading.function(from) {
            Some(function) => self.call(from, function, into),
            None => (self.read(from))
                .and_then(|node| rewrite::rewritten(node, &self.reading.names))
                .map(|nodes| into.extend(nodes)),
        };
        made.map_err(|e| at_node(e, &from.name, from.op_type))
    }

    fn attributes(&self, of: &[AttributeProto]) -> Result<Vec<Attribute>> {
        let mut attributes = Vec::new();
        for a in of {
            if !a.reference.is_empty() {
                let given = self.frame.and_then(|frame| {
                    (frame.attributes.iter()).find(|given| given.name == a.reference)
                });
                // One that the call leaves out is left out here.
                if let Some(given) = given {
                    if given.graph.is_some() {
                        let what =
                            format!("a graph as the attribute {} of a function", a.reference);
                        return Err(Error::Unsupported(what));
                    }
                    attributes.push(Attribute {
                        name: a.name.to_string(),
                        kind: given.kind,
                        float: given.float,
                        int: given.int,
                        floats: given.floats.clone(),
                        ints: given.ints.clone(),
                        text: given.text.clone(),
                        tensor: given.tensor.clone(),
                        graph: None,
                    });
                }
                continue;
            }
            let tensor = (a.t.as_ref())
                .map(|t| attribute_tensor(a.name, t))
                .transpose()?;
            if let (Some(_), Some(tensor)) = (self.frame, &tensor) {
                let bytes = Value::from(tensor.clone()).bytes() as usize;
                spend(&self.reading.copied, bytes, MOST_COPIED)?;
            }
            let graph = |g| Graph::read(g, self.opset, self.reading, self.frame);
            attributes.push(Attribute {
                name: a.name.to_string(),
                kind: a.kind,
                float: a.f,
                int: a.i,
                floats: a.floats.clone(),
                ints: a.ints.clone(),
                text: a.s.to_vec(),
                tensor,
                graph: a.g.as_deref().map(graph).transpose()?,
            });
        }
        Ok(attributes)
    }

    fn read(&self, node: &NodeProto) -> Result<Node> {
        graph::check_form(node, self.opset)?;
        let named = |names: &[&str]| names.iter().map(|n| renamed(self.frame, n)).collect();
        Ok(Node {
            name: node.name.to_string(),
            op: node.op_type.to_string(),
            opset: self.opset,
            inputs: named(&node.inputs),
            outputs: named(&node.outputs),
            attributes: self.attributes(&node.attributes)?,
            part_of: self.part_of,
        })
    }

    /// The nodes of a function with the names and attributes of a call.
    fn call(&self, from: &NodeProto, of: &FunctionProto, into: &mut Vec<Node>) -> Result<()> {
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
        let opset = of.opset.unwrap_or(self.opset);
        check_opset(opset)?;
        let mut attributes = self.attributes(&from.attributes)?;
        for default in self.attributes(&of.defaults)? {
            if attributes.iter().all(|a| a.name != default.name) {
                attributes.push(default);
            }
        }
        let given = |at: usize| from.inputs.get(at).map(|name| renamed(self.frame, name));
        let inputs = of.inputs.iter().enumerate();
        let frame = Frame {
            inputs: inputs
                .map(|(at, name)| (*name, given(at).unwrap_or_default()))
                .collect(),
            prefix: rewrite::own_name(&self.reading.names) + ".",
            attributes,
            depth,
        };
        let nodes = Nodes {
            frame: Some(&frame),
            opset,
            ..*self
        };
        for node in &of.nodes {
            spend(&self.reading.called, 1, MOST_CALLED)?;
            nodes.add(node, into)?;
        }
        // An output can be an input, or the same as another one.
        for (inner, outer) in of.outputs.iter().zip(&from.outputs) {
            if !outer.is_empty() {
                into.push(Node {
                    name: from.name.to_string(),
                    op: "Identity".into(),
                    opset,
                    inputs: vec![renamed(Some(&frame), inner)],
                    outputs: vec![renamed(self.frame, outer)],
                    attributes: Vec::new(),
                    part_of: self.part_of,
                });
            }
        }
        Ok(())
    }
}

fn spend(spent: &Cell<usize>, more: usize, most: usize) -> Result<()> {
    spent.set(spent.get().saturating_add(more));
    match spent.get() > most {
        true => Err(Error::Unsupported(
            "functions that become too many nodes".into(),
        )),
        false => Ok(()),
    }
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

impl Graph {
    #[cfg(test)]
    pub(crate) fn new(from: &GraphProto, opset: i64) -> Result<Graph> {
        Graph::read(from, opset, &Reading::new(&[]), None)
    }

    fn read(
        from: &GraphProto,
        opset: i64,
        reading: &Reading,
        frame: Option<&Frame>,
    ) -> Result<Graph> {
        let name_of = |name: &str| renamed(frame, name);
        if from.sparse {
            return Err(Error::Unsupported("ONNX sparse initializers".into()));
        }
        // One of these could be read in the place of another.
        let of_nodes = from
            .nodes
            .iter()
            .flat_map(|n| n.inputs.iter().chain(&n.outputs));
        let mut names = (of_nodes.copied())
            .chain(from.initializers.iter().map(|t| t.name))
            .chain(from.inputs.iter().chain(&from.outputs).map(|v| v.name));
        if let Some(name) = names.find(|n| n.starts_with(rewrite::INSIDE)) {
            let what = format!("ONNX model: a value has the name {name:?}, which is not for files");
            return Err(Error::Value(what));
        }
        let mut constants = HashMap::new();
        for tensor in &from.initializers {
            let array = Value::from(tensor.array()?);
            few_in(&array, &format!("ONNX initializer {:?}", tensor.name))?;
            let slot = Slot::fixed(array);
            if constants.insert(name_of(tensor.name), slot).is_some() {
                return Err(Error::Value(format!(
                    "ONNX model has two initializers named {:?}",
                    tensor.name
                )));
            }
        }
        // Files of IR version 3 and older list the initializers among the inputs.
        let inputs = from
            .inputs
            .iter()
            .map(|i| name_of(i.name))
            .filter(|name| !constants.contains_key(name));
        let inputs: Vec<String> = inputs.collect();
        let mut nodes = Vec::new();
        let mut reported = Vec::new();
        for (at, node) in from.nodes.iter().enumerate() {
            let read = Nodes {
                reading,
                frame,
                opset,
                part_of: at,
            };
            read.add(node, &mut nodes)?;
            reported.push((node.name.to_string(), node.op_type.to_string()));
        }
        let outputs: Vec<String> = from.outputs.iter().map(|o| name_of(o.name)).collect();

        let mut written: HashSet<&str> = constants.keys().map(String::as_str).collect();
        let made = nodes
            .iter()
            .flat_map(|n| &n.outputs)
            .filter(|name| !name.is_empty());
        for name in inputs.iter().chain(made) {
            if !written.insert(name) {
                return Err(Error::Value(format!("ONNX model writes {name:?} twice")));
            }
        }
        let mut later: HashSet<&str> = outputs.iter().map(String::as_str).collect();
        let mut done: Vec<Vec<String>> = Vec::new();
        for node in nodes.iter().rev() {
            let names = reads(node)
                .into_iter()
                .chain(node.outputs.iter().map(String::as_str));
            // Not those of a graph around this one: it frees them itself.
            let last = names.filter(|name| written.contains(name) && later.insert(name));
            done.push(last.map(str::to_string).collect());
        }
        done.reverse();
        let last = done.iter().enumerate();
        let last = last.flat_map(|(at, names)| names.iter().map(move |name| (name.clone(), at)));
        Ok(Graph {
            first: 0,
            first_reported: 0,
            reported,
            last: last.collect(),
            nodes,
            constants,
            input_names: inputs.iter().cloned().collect(),
            inputs,
            outputs,
            done,
        })
    }

    /// Numbers the nodes from `next` on, those of a branch after its If.
    fn number(&mut self, next: &mut usize, next_reported: &mut usize) {
        (self.first, self.first_reported) = (*next, *next_reported);
        *next += self.nodes.len();
        *next_reported += self.reported.len();
        for node in &mut self.nodes {
            let graphs = node.attributes.iter_mut().filter_map(|a| a.graph.as_mut());
            graphs.for_each(|graph| graph.number(next, next_reported));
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

    /// The error with the node of the file before it, also when a part of that has found it.
    fn blame(&self, error: Error, node: &Node) -> Error {
        let op = &self.reported[node.part_of].1;
        if *op == node.op {
            return at_node(error, &node.name, op);
        }
        let own = format!("ONNX node {:?} ({}): ", node.name, node.op);
        let part = |what: String| of_part(&node.op, what.strip_prefix(&own).unwrap_or(&what));
        let error = match error {
            Error::Value(what) => Error::Value(part(what)),
            Error::Unsupported(what) => Error::Unsupported(part(what)),
            other => other,
        };
        at_node(error, &node.name, op)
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

    async fn run(
        &self,
        inputs: Vec<Slot>,
        outer: Option<&Scope<'_>>,
        room: &Room,
        gpu: Option<&Gpu<'_>>,
        report: &RefCell<Vec<NodeReport>>,
    ) -> Result<Vec<Slot>> {
        let mut scope = self.scope(inputs, outer);
        let tell = |index: usize, place: Place, why: &str| {
            let node = &self.nodes[index];
            let told = &mut report.borrow_mut()[self.first_reported + node.part_of];
            // The first part on the CPU speaks for all of them. That there was nothing to compute
            // before the masks of an Attention is no reason, but the masks are.
            let masks = node.op == rewrite::ATTENTION_BIAS && told.why.ends_with(NOTHING);
            if told.place != Place::Cpu || masks {
                // Without a device the reason is not the part's.
                let whole = node.op == told.operator || why.is_empty() || gpu.is_none();
                told.why = match whole {
                    true => why.to_string(),
                    false => of_part(&node.op, why),
                };
                told.place = place;
            }
        };
        let free = |scope: &mut Scope, index: usize| {
            for name in &self.done[index] {
                // The inputs were not counted.
                if let Some(value) = scope.values.remove(name.as_str())
                    && !self.input_names.contains(name)
                {
                    room.left.set(room.left.get() + value.bytes());
                }
            }
        };
        // The nodes before this one stay on the CPU, and why.
        let (mut held_back, mut why) = (0, String::from("no device was given"));
        let mut index = 0;
        while index < self.nodes.len() {
            if let Some(gpu) = gpu.filter(|_| index >= held_back) {
                let island = gpu.island(self, index, &scope, room)?;
                if let Some(made) = island.made {
                    for (name, slot) in made {
                        // There is room: `island` has looked.
                        take(room, slot.bytes(), name)?;
                        scope.values.insert(name, slot);
                    }
                    for at in index..island.end {
                        tell(at, Place::Gpu, "");
                        free(&mut scope, at);
                    }
                    index = island.end;
                    continue;
                }
                (held_back, why) = (island.end, island.why);
            }
            let node = &self.nodes[index];
            let find = |name: &str| {
                scope.get(name).ok_or_else(|| {
                    Error::Value(format!(
                        "ONNX node {:?} reads {name:?}, which nothing wrote",
                        node.name
                    ))
                })
            };
            let mut slots = Vec::new();
            for name in &node.inputs {
                slots.push(match name.as_str() {
                    "" => None,
                    name => Some(find(name)?),
                });
            }
            if let Some(gpu) = gpu {
                gpu.fetch(slots.iter().flatten().copied()).await?;
            }
            let inputs = slots.iter().map(|slot| slot.map(Slot::value)).collect();
            let call = Call { node, inputs, room };
            let at = |error| self.blame(error, node);
            let made = match cpu::kernel(&node.op) {
                Some(kernel) => {
                    let fixed = node.op == "Constant";
                    let slot = if fixed { Slot::fixed } else { Slot::from };
                    kernel(&call).map(|made| made.into_iter().map(slot).collect())
                }
                None => match branch(&call) {
                    Ok(taken) => {
                        let made = Box::pin(taken.run(vec![], Some(&scope), room, gpu, report));
                        let made = made.await;
                        made.map(|made| made.into_iter().map(Slot::of_this_run).collect())
                    }
                    Err(error) => Err(error),
                },
            };
            let made: Vec<Slot> = made.map_err(at)?;
            tell(index, Place::Cpu, &why);
            let wanted = node
                .outputs
                .iter()
                .rposition(|name| !name.is_empty())
                .map_or(0, |i| i + 1);
            if made.len() < wanted {
                return Err(call.unsupported(format!("{wanted} outputs, computes {}", made.len())));
            }
            let named = node.outputs.iter().zip(made);
            for (name, slot) in named.filter(|(name, _)| !name.is_empty()) {
                take(room, slot.bytes(), name).map_err(at)?;
                scope.values.insert(name, slot);
            }
            free(&mut scope, index);
            index += 1;
        }
        let output = |name: &String| {
            let found = scope.get(name).cloned();
            found.ok_or_else(|| Error::Value(format!("ONNX output {name:?} is written by nothing")))
        };
        let outputs = self.outputs.iter().map(output).collect();
        // What the graph still holds goes with it. A branch's caller counts its outputs again.
        for (name, value) in &scope.values {
            if !self.input_names.contains(*name) {
                room.left.set(room.left.get() + value.bytes());
            }
        }
        outputs
    }
}

fn take(room: &Room, bytes: u64, name: &str) -> Result<()> {
    let left = room.left.get().checked_sub(bytes).ok_or_else(|| {
        let what = match name.starts_with(rewrite::INSIDE) {
            true => "a value inside of it".to_string(),
            false => format!("ONNX value {name:?}"),
        };
        Error::Unsupported(format!("{what}: the run takes more memory than it may"))
    })?;
    room.left.set(left);
    Ok(())
}

/// The branch an If takes.
fn branch<'a>(call: &Call<'a>) -> Result<&'a Graph> {
    let condition = call.array(0)?;
    call.copies_fit(condition, 1)?;
    let condition = condition.to_vec::<bool>()?;
    let [condition] = condition[..] else {
        return Err(call.invalid(format!("a condition of {} values", condition.len())));
    };
    let name = if condition {
        "then_branch"
    } else {
        "else_branch"
    };
    let taken = call
        .attribute(name, proto::AttributeType::Graph)?
        .and_then(|a| a.graph.as_ref());
    let taken = taken.ok_or_else(|| call.invalid(format!("no {name}")))?;
    if taken.outputs.len() != call.node.outputs.len() {
        return Err(call.invalid(format!(
            "{} outputs, and {name} has {}",
            call.node.outputs.len(),
            taken.outputs.len()
        )));
    }
    Ok(taken)
}

impl Runner {
    /// Reads the model's nodes and weights. Fails with the list of the operators that are not
    /// supported.
    pub fn new(model: &Model, options: RunnerOptions) -> Result<Runner> {
        let parsed = proto::parse_model(&model.bytes)?;
        let opset = parsed.opset;
        check_opset(opset)?;
        let reading = Reading::new(&parsed.functions);
        // Before anything else of the nodes is looked at: this error says the most.
        let mut missing: BTreeMap<(String, i64), Vec<&str>> = BTreeMap::new();
        let mut lists = vec![&parsed.graph.nodes];
        let mut called: HashSet<*const FunctionProto> = HashSet::new();
        while let Some(nodes) = lists.pop() {
            for node in nodes {
                if let Some(function) = reading.function(node) {
                    if called.insert(function) {
                        lists.push(&function.nodes);
                    }
                    continue;
                }
                let known = node.op_type == "If"
                    || rewrite::knows(node.op_type)
                    || cpu::kernel(node.op_type).is_some()
                        && !node.op_type.starts_with(rewrite::OWN);
                if !known || !proto::is_default(node.domain) {
                    missing
                        .entry(parsed.operator(node))
                        .or_default()
                        .push(&node.name);
                }
                let graphs = node.attributes.iter().filter_map(|a| a.g.as_deref());
                lists.extend(graphs.map(|graph| &graph.nodes));
            }
        }
        if !missing.is_empty() {
            return Err(graph::not_supported(&missing));
        }
        // The parser reads one level of graphs: an If in a branch would have none.
        let nodes = parsed.functions.iter().flat_map(|f| &f.nodes);
        for node in (parsed.graph.nodes.iter().chain(nodes)).filter(|n| n.op_type == "If") {
            for attribute in &node.attributes {
                let inner = attribute.g.as_ref().map_or(&[][..], |g| &g.nodes);
                if inner.iter().any(|n| n.op_type == "If") {
                    let what = format!("an If inside {}", attribute.name);
                    return Err(at_node(Error::Unsupported(what), &node.name, node.op_type));
                }
            }
        }
        let mut graph = Graph::read(&parsed.graph, opset, &reading, None)?;
        graph.number(&mut 0, &mut 0);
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
    /// that made it.
    ///
    /// A browser tells of missing GPU memory only after the work was given to it. The run is then
    /// not done again on the CPU: it fails, or its numbers are wrong and
    /// [`Device::debug_messages`] has the error. Make a new `Runner` after that, with less
    /// [`RunnerOptions::memory`] or without a device.
    pub async fn run_async(&self, inputs: &[(&str, Value)]) -> Result<Vec<(String, Value)>> {
        self.walk(inputs, false).await
    }

    /// Where each node ran in the last run that succeeded, in the file's order; those of the
    /// branches of an If come after the nodes around it.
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
        let room = Room {
            left: Cell::new(self.options.memory),
        };
        let mut report = Vec::new();
        self.graph.report(&mut report);
        let report = RefCell::new(report);
        let gpu = self.islands.as_ref().map(|islands| islands.start(block));
        let gpu = gpu.as_ref();
        let outputs = self.graph.run(values, None, &room, gpu, &report).await?;
        if let Some(gpu) = gpu {
            gpu.fetch(outputs.iter()).await?;
        }
        *self.report.lock().unwrap() = report.into_inner();
        let values = outputs.iter().map(|slot| slot.value().clone());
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
    fn an_if_inside_of_an_if_is_refused_before_it_runs() {
        let mut innermost = ModelBuilder::new(13);
        innermost.output("deep", &[-1]);
        innermost.node("Identity", &["x"], &["deep"], &[]);
        let branches = |branch| {
            [
                Attr::Graph("then_branch", branch),
                Attr::Graph("else_branch", branch),
            ]
        };
        let mut inner = ModelBuilder::new(13);
        inner.output("inside", &[-1]);
        inner.node("If", &["yes"], &["inside"], &branches(&innermost));
        let mut b = ModelBuilder::new(13);
        b.bools("yes", &[], &[true]);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("If", &["yes"], &["y"], &branches(&inner));
        let error = runner(&b).map(|_| ()).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
        let message = error.to_string();
        assert!(
            message.contains("\"If_y\" (If): an If inside then_branch"),
            "{message}"
        );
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
                let room = Room {
                    left: Cell::new(1 << 20),
                };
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
}
