//! The operators that run graphs of their own: If.
//!
//! What waits for a graph is on the stack as often as graphs are in one another, so it holds as
//! little as it can: the rest is in functions of its own.

use std::cell::RefCell;
use std::pin::Pin;

use super::cpu::{Call, Node, Room};
use super::islands::{Gpu, Slot};
use super::proto::AttributeType;
use super::runner::{Graph, NodeReport, Scope};
use super::value::Array;
use crate::Result;

pub(crate) fn knows(op: &str) -> bool {
    op == "If"
}

/// What a graph runs in: the values around it and what the whole run shares.
#[derive(Clone, Copy)]
pub(crate) struct Around<'a> {
    pub scope: &'a Scope<'a>,
    pub room: &'a Room,
    pub gpu: Option<&'a Gpu<'a>>,
    pub report: &'a RefCell<Vec<NodeReport>>,
}

type Made<'a> = Pin<Box<dyn Future<Output = Result<Vec<Slot>>> + 'a>>;

/// Runs a node that `knows` takes.
pub(crate) fn run<'a>(
    node: &'a Node,
    slots: &'a [Option<&'a Slot>],
    around: Around<'a>,
) -> Made<'a> {
    Box::pin(async move {
        let graph = Box::pin(begin(node, slots, around)).await?;
        let made = graph.run_inside(vec![], around).await?;
        // The other branch gives other values.
        Ok(made.into_iter().map(Slot::of_this_run).collect())
    })
}

/// The graph that the node runs.
async fn begin<'a>(
    node: &'a Node,
    slots: &'a [Option<&'a Slot>],
    around: Around<'a>,
) -> Result<&'a Graph> {
    if let Some(gpu) = around.gpu {
        gpu.fetch(slots.iter().flatten().copied()).await?;
    }
    let inputs = slots.iter().map(|slot| slot.map(Slot::value)).collect();
    branch(&Call {
        node,
        inputs,
        room: around.room,
    })
}

fn graph<'g>(call: &Call<'g>, name: &str) -> Result<&'g Graph> {
    let graph = call.attribute(name, AttributeType::Graph)?;
    let graph = graph.and_then(|a| a.graph.as_ref());
    graph.ok_or_else(|| call.invalid(format!("no {name}")))
}

/// The branch that an If takes.
fn branch<'g>(call: &Call<'g>) -> Result<&'g Graph> {
    let name = match truth(call, call.array(0)?)? {
        true => "then_branch",
        false => "else_branch",
    };
    let taken = graph(call, name)?;
    // Nothing fills them, and a value further out may have the name of one.
    if !taken.inputs.is_empty() {
        return Err(call.invalid(format!("{name} has inputs")));
    }
    let wanted = call.node.outputs.len();
    match taken.outputs.len() == wanted {
        true => Ok(taken),
        false => Err(call.invalid(format!(
            "{wanted} outputs, and {name} has {}",
            taken.outputs.len()
        ))),
    }
}

/// The only element of a tensor of booleans.
fn truth(call: &Call, array: &Array) -> Result<bool> {
    if array.len() != 1 {
        return Err(call.invalid(format!("a condition of {} values", array.len())));
    }
    Ok(array.to_vec::<bool>()?[0])
}
