//! What happens to a graph between the file and the kernels.

pub(crate) mod einsum;
pub(crate) mod fold;
pub(crate) mod fuse;
pub(crate) mod memory;
pub(crate) mod resize;
pub(crate) mod shapes;

use crate::onnx::graph::{Graph, Op, ValueId};
use crate::{Error, Result};

/// The most dispatches of one model. Each has a pipeline, which takes far more memory than the
/// few bytes of a file that ask for one.
pub(crate) const MOST_KERNELS: usize = 1 << 12;

/// Runs the passes. Returns, for every value, the value whose buffer it uses: itself, the
/// input of the Identity nodes it comes through (they move no data; after the shape pass, those
/// of Reshape, Flatten and whatever else changes no element are Identity), or a value at least as
/// large that is never needed at the same time.
pub(crate) fn prepare(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<Vec<ValueId>> {
    shapes::infer(graph, given)?;
    fuse::fuse(graph)?;
    // At least what `kernels::emit` makes: it has none for a part of a Concat with no elements.
    let kernels: usize = (graph.nodes.iter())
        .map(|node| match node.op {
            Op::Identity => 0,
            Op::Concat { .. } => node.inputs.len(),
            _ => 1,
        })
        .sum();
    if kernels > MOST_KERNELS {
        return Err(Error::Unsupported(format!(
            "ONNX model of {kernels} dispatches, at most {MOST_KERNELS} are supported"
        )));
    }
    let mut storage: Vec<ValueId> = (0..graph.values.len()).collect();
    for node in &graph.nodes {
        if matches!(node.op, Op::Identity) {
            storage[node.outputs[0]] = storage[node.inputs[0]];
        }
    }
    memory::share(graph, &mut storage);
    Ok(storage)
}
