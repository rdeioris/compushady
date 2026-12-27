//! A model run node by node on the CPU, with shapes that are known only then.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::cpu::{self, Attribute, Call, Node, Room};
use super::proto::{self, GraphProto, NodeProto};
use super::value::{Array, Value};
use super::{Dim, ElementType, Model, ValueInfo, graph};
use crate::{Error, Result};

/// How to run a model.
#[derive(Clone)]
pub struct RunnerOptions {
    memory: u64,
}

impl Default for RunnerOptions {
    fn default() -> Self {
        let memory = if usize::BITS == 32 {
            512 << 20
        } else {
            4 << 30
        };
        RunnerOptions { memory }
    }
}

impl RunnerOptions {
    /// The most bytes the values of one run may take together, those of the inputs and the weights
    /// not counted: a model that asks for more is an [`Error::Unsupported`]. A value that shares its
    /// elements with another, as that of an Identity or a Reshape does, counts too. The working
    /// copies of a node, of up to 16 bytes an element (of strings, their length and 24 bytes), are
    /// each checked against what is left, but come on top: the process can take more than this.
    /// 4 GiB unless given, 512 MiB where `usize` has 32 bits.
    pub fn memory(mut self, bytes: u64) -> Self {
        self.memory = bytes;
        self
    }
}

/// The nodes of a model, or of a branch of an If.
pub(crate) struct Graph {
    nodes: Vec<Node>,
    constants: HashMap<String, Value>,
    inputs: Vec<String>,
    /// The names in `inputs`.
    input_names: HashSet<String>,
    outputs: Vec<String>,
    /// For each node, the values of this graph that nothing reads after it.
    done: Vec<Vec<String>>,
}

/// Runs a model on the CPU, with inputs of any type and of any shape the model takes. Unlike a
/// [`Session`](super::Session) it needs no device, and shapes may depend on what is computed.
///
/// It is written to be right, not fast: one thread, and loops as simple as the operators allow.
/// Several threads can run it at once.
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
}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Runner>();
    shared::<Value>();
    shared::<Array>();
};

/// The values of a graph and, for that of a branch, of those around it.
struct Scope<'a> {
    values: HashMap<&'a str, Value>,
    constants: &'a HashMap<String, Value>,
    outer: Option<&'a Scope<'a>>,
}

impl Scope<'_> {
    fn get(&self, name: &str) -> Option<&Value> {
        let here = self.values.get(name).or_else(|| self.constants.get(name));
        here.or_else(|| self.outer?.get(name))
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

fn node(from: &NodeProto, opset: i64) -> Result<Node> {
    read_node(from, opset).map_err(|e| at_node(e, &from.name, from.op_type))
}

fn read_node(node: &NodeProto, opset: i64) -> Result<Node> {
    graph::check_form(node, opset)?;
    let mut attributes = Vec::new();
    for a in &node.attributes {
        attributes.push(Attribute {
            name: a.name.to_string(),
            kind: a.kind,
            float: a.f,
            int: a.i,
            floats: a.floats.clone(),
            ints: a.ints.clone(),
            text: a.s.to_vec(),
            tensor: (a.t.as_ref())
                .map(|t| attribute_tensor(a.name, t))
                .transpose()?,
            graph: a.g.as_deref().map(|g| Graph::new(g, opset)).transpose()?,
        });
    }
    Ok(Node {
        name: node.name.to_string(),
        op: node.op_type.to_string(),
        opset,
        inputs: node.inputs.iter().map(|n| n.to_string()).collect(),
        outputs: node.outputs.iter().map(|n| n.to_string()).collect(),
        attributes,
    })
}

impl Graph {
    fn new(from: &GraphProto, opset: i64) -> Result<Graph> {
        if from.sparse {
            return Err(Error::Unsupported("ONNX sparse initializers".into()));
        }
        let mut constants = HashMap::new();
        for tensor in &from.initializers {
            let array = Value::from(tensor.array()?);
            few_in(&array, &format!("ONNX initializer {:?}", tensor.name))?;
            if constants.insert(tensor.name.to_string(), array).is_some() {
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
            .map(|i| i.name)
            .filter(|name| !constants.contains_key(*name));
        let inputs: Vec<String> = inputs.map(str::to_string).collect();
        let nodes = from
            .nodes
            .iter()
            .map(|n| node(n, opset))
            .collect::<Result<Vec<_>>>()?;
        let outputs: Vec<String> = from.outputs.iter().map(|o| o.name.to_string()).collect();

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
        let mut done = Vec::new();
        for node in nodes.iter().rev() {
            let names = reads(node)
                .into_iter()
                .chain(node.outputs.iter().map(String::as_str));
            // Not those of a graph around this one: it frees them itself.
            let last = names.filter(|name| written.contains(name) && later.insert(name));
            done.push(last.map(str::to_string).collect());
        }
        done.reverse();
        Ok(Graph {
            nodes,
            constants,
            input_names: inputs.iter().cloned().collect(),
            inputs,
            outputs,
            done,
        })
    }

    fn run(&self, inputs: Vec<Value>, outer: Option<&Scope>, room: &Room) -> Result<Vec<Value>> {
        let mut scope = Scope {
            values: self.inputs.iter().map(String::as_str).zip(inputs).collect(),
            constants: &self.constants,
            outer,
        };
        for (node, done) in self.nodes.iter().zip(&self.done) {
            let mut inputs = Vec::new();
            for name in &node.inputs {
                inputs.push(match name.as_str() {
                    "" => None,
                    name => Some(scope.get(name).ok_or_else(|| {
                        Error::Value(format!(
                            "ONNX node {:?} reads {name:?}, which nothing wrote",
                            node.name
                        ))
                    })?),
                });
            }
            let call = Call { node, inputs, room };
            let at = |error| at_node(error, &node.name, &node.op);
            let made = match cpu::kernel(&node.op) {
                Some(kernel) => kernel(&call),
                None => branch(&call, &scope),
            }
            .map_err(at)?;
            let wanted = node
                .outputs
                .iter()
                .rposition(|name| !name.is_empty())
                .map_or(0, |i| i + 1);
            if made.len() < wanted {
                return Err(call.unsupported(format!("{wanted} outputs, computes {}", made.len())));
            }
            for (name, value) in node
                .outputs
                .iter()
                .zip(made)
                .filter(|(name, _)| !name.is_empty())
            {
                let bytes = value.bytes();
                let left = room.left.get().checked_sub(bytes).ok_or_else(|| {
                    at(Error::Unsupported(format!(
                        "ONNX value {name:?}: the run takes more memory than it may"
                    )))
                })?;
                room.left.set(left);
                scope.values.insert(name, value);
            }
            for name in done {
                // The inputs were not counted.
                if let Some(value) = scope.values.remove(name.as_str())
                    && !self.input_names.contains(name)
                {
                    room.left.set(room.left.get() + value.bytes());
                }
            }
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

/// An If: the outputs of the branch it takes.
fn branch(call: &Call, scope: &Scope) -> Result<Vec<Value>> {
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
    taken.run(vec![], Some(scope), call.room)
}

impl Runner {
    /// Reads the model's nodes and weights. Fails with the list of the operators that are not
    /// supported.
    pub fn new(model: &Model, options: RunnerOptions) -> Result<Runner> {
        let parsed = proto::parse_model(&model.bytes)?;
        let opset = parsed.opset;
        if !(graph::OLDEST_OPSET..=graph::NEWEST_OPSET).contains(&opset) {
            return Err(Error::Unsupported(format!(
                "ONNX operator set {opset}: {} to {} are supported",
                graph::OLDEST_OPSET,
                graph::NEWEST_OPSET
            )));
        }
        // Before anything else of the nodes is looked at: this error says the most.
        let mut missing: BTreeMap<(String, i64), Vec<&str>> = BTreeMap::new();
        let mut graphs = vec![&parsed.graph];
        while let Some(graph) = graphs.pop() {
            for node in &graph.nodes {
                let known = node.op_type == "If" || cpu::kernel(node.op_type).is_some();
                if !known || !proto::is_default(node.domain) {
                    missing
                        .entry(parsed.operator(node))
                        .or_default()
                        .push(&node.name);
                }
                graphs.extend(node.attributes.iter().filter_map(|a| a.g.as_deref()));
            }
        }
        if !missing.is_empty() {
            return Err(graph::not_supported(&missing));
        }
        // The parser reads one level of graphs: an If in a branch would have none.
        for node in parsed.graph.nodes.iter().filter(|n| n.op_type == "If") {
            for attribute in &node.attributes {
                let inner = attribute.g.as_ref().map_or(&[][..], |g| &g.nodes);
                if inner.iter().any(|n| n.op_type == "If") {
                    let what = format!("an If inside {}", attribute.name);
                    return Err(at_node(Error::Unsupported(what), &node.name, node.op_type));
                }
            }
        }
        Ok(Runner {
            graph: Graph::new(&parsed.graph, opset)?,
            inputs: model.inputs().to_vec(),
            options,
        })
    }

    /// Runs the model once. `inputs` are by name, in any order; the outputs come with their names,
    /// in the model's order. A run that takes more than [`RunnerOptions::memory`] is an
    /// [`Error::Unsupported`].
    pub fn run(&self, inputs: &[(&str, Value)]) -> Result<Vec<(String, Value)>> {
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
            values.push(value.clone());
        }
        let room = Room {
            left: Cell::new(self.options.memory),
        };
        let outputs = self.graph.run(values, None, &room)?;
        Ok(self.graph.outputs.iter().cloned().zip(outputs).collect())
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
        b.node("Hardmax", &["x"], &["y"], &[]);
        b.node_in("elsewhere", "Relu", &["y"], &["z"], &[]);
        let message = message(runner(&b));
        assert!(
            message.contains("Hardmax (opset 13; nodes Hardmax_y)"),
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
}
