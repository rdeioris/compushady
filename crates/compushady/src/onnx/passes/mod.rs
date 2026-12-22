//! What happens to a graph between the file and the kernels.

pub(crate) mod fold;
pub(crate) mod fuse;
pub(crate) mod resize;
pub(crate) mod shapes;

use crate::Result;
use crate::onnx::graph::{Graph, Op, ValueId};

/// Runs the passes. Returns, for every value, the value whose buffer it uses: itself, or the
/// input of the Identity nodes it comes through (they move no data; after the shape pass, those
/// of Reshape, Flatten and whatever else changes no element are Identity).
pub(crate) fn prepare(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<Vec<ValueId>> {
    shapes::infer(graph, given)?;
    fuse::fuse(graph)?;
    let mut storage: Vec<ValueId> = (0..graph.values.len()).collect();
    for node in &graph.nodes {
        if matches!(node.op, Op::Identity) {
            storage[node.outputs[0]] = storage[node.inputs[0]];
        }
    }
    Ok(storage)
}
