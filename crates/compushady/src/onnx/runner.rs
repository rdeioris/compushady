//! A model run node by node on the CPU, with shapes that are known only then.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::cpu::{self, Attribute, Call, Node, Room};
use super::proto::{self, GraphProto, NodeProto};
use super::value::{Array, Value};
use super::{Dim, ElementType, Model, ValueInfo, graph};
use crate::{Error, Result};

/// How to run a model.
#[derive(Debug, Clone)]
pub struct RunnerOptions {
    memory: u64,
}

impl Default for RunnerOptions {
    fn default() -> Self {
        RunnerOptions { memory: 4 << 30 }
    }
}

impl RunnerOptions {
    /// The most bytes the values of one run may take together, those of the inputs and the weights
    /// not counted: a model that asks for more is an error. 4 GiB unless given.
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
    outputs: Vec<String>,
    /// For each node, the values of this graph that nothing reads after it.
    done: Vec<Vec<String>>,
}

/// Runs a model on the CPU, with inputs of any type and of any shape the model takes. Unlike a
/// [`Session`](super::Session) it needs no device, and shapes may depend on what is computed.
///
/// It is written to be right, not fast: one thread, and loops as simple as the operators allow.
pub struct Runner {
    graph: Graph,
    inputs: Vec<ValueInfo>,
    options: RunnerOptions,
}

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

fn node(node: &NodeProto, opset: i64) -> Result<Node> {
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
            tensor: a.t.as_ref().map(proto::TensorProto::array).transpose()?,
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
        let mut constants = HashMap::new();
        for tensor in &from.initializers {
            if constants
                .insert(tensor.name.to_string(), tensor.array()?.into())
                .is_some()
            {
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
            let made = match cpu::kernel(&node.op) {
                Some(kernel) => kernel(&call)?,
                None => branch(&call, &scope)?,
            };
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
                    Error::Unsupported(format!(
                        "ONNX value {name:?}: the run takes more memory than it may"
                    ))
                })?;
                room.left.set(left);
                scope.values.insert(name, value);
            }
            for name in done {
                // The inputs were not counted.
                if let Some(value) = scope.values.remove(name.as_str())
                    && !self.inputs.contains(name)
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
            if !self.inputs.iter().any(|input| input == name) {
                room.left.set(room.left.get() + value.bytes());
            }
        }
        outputs
    }
}

/// An If: the outputs of the branch it takes.
fn branch(call: &Call, scope: &Scope) -> Result<Vec<Value>> {
    let condition = call.array(0)?.to_vec::<bool>()?;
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
    // Of a graph inside of another one we do not read those.
    let taken =
        taken.ok_or_else(|| call.unsupported(format!("no {name}, or an If inside of an If")))?;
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
            let list: Vec<String> = missing
                .iter()
                .map(|((op, opset), nodes)| {
                    format!("{op} (opset {opset}; nodes {})", nodes.join(", "))
                })
                .collect();
            return Err(Error::Unsupported(format!(
                "ONNX operators not supported: {}",
                list.join("; ")
            )));
        }
        Ok(Runner {
            graph: Graph::new(&parsed.graph, opset)?,
            inputs: model.inputs().to_vec(),
            options,
        })
    }

    /// Runs the model once. `inputs` are by name, in any order; the outputs come with their names,
    /// in the model's order.
    pub fn run(&self, inputs: &[(&str, Value)]) -> Result<Vec<(String, Value)>> {
        if let Some((name, _)) = inputs
            .iter()
            .find(|(name, _)| self.inputs.iter().all(|i| i.name != *name))
        {
            return Err(Error::Value(format!("ONNX model has no input {name:?}")));
        }
        let mut values = Vec::new();
        for info in &self.inputs {
            let mut given = inputs.iter().filter(|(name, _)| *name == info.name);
            let (Some((_, value)), None) = (given.next(), given.next()) else {
                return Err(Error::Value(format!(
                    "ONNX input {:?} must be given once",
                    info.name
                )));
            };
            if let Value::Array(array) = value {
                check(info, array)?;
            }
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
fn check(info: &ValueInfo, array: &Array) -> Result<()> {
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
        "ONNX input {:?} takes {} {:?}, not {} {:?}",
        info.name,
        info.element_type,
        info.shape,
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
        let inner = format!("inner_{to}");
        let mut branch = ModelBuilder::new(13);
        branch.output(&inner, &[-1]);
        branch.node("Identity", &[from], &[&inner], &[]);
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        b.node("If", &["yes"], &[to], &graphs);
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
}
