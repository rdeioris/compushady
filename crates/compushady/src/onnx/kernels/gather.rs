//! Gather by indices that are read on the GPU: one thread per value of the output.

use super::map::{ROW, address, coordinates, groups};
use super::{Kernel, Operand, constants, scalar, storage_of};
use crate::onnx::graph::{Graph, Node};
use crate::onnx::view::{View, collapse};

/// Slices of input 0 along `axis`. A negative index counts from the end. One that is out of range,
/// which is an error in ONNX and only known here, takes the first slice or the last.
pub(crate) fn pick(graph: &Graph, node: &Node, axis: usize) -> Kernel {
    let (input, at) = (graph.shape(node.inputs[0]), graph.shape(node.inputs[1]));
    let output = graph.shape(node.outputs[0]);
    let own = View::of(input);
    // The coordinates of the output are those of the input, with those of the indices in the
    // place of the axis.
    let after = input.len() - axis - 1;
    let strides = [
        &own.strides[..axis],
        &vec![0; at.len()],
        &own.strides[axis + 1..],
    ]
    .concat();
    let slice = View { offset: 0, strides };
    let strides = [vec![0; axis], View::of(at).strides, vec![0; after]].concat();
    let index = View { offset: 0, strides };
    let mut views = [slice, index];
    let dims = collapse(output, &mut views);
    let count: usize = output.iter().product();
    let element = scalar(graph, node.outputs[0]);
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= N) {{ return; }}
{coordinates}    let given = at[{index}];
    let place = clamp(select(given, given + SIZE, given < 0), 0, SIZE - 1);
    y[i] = x[{slice} + u32(place) * STRIDE];
}}
",
        header = constants(
            &[
                ("N", count),
                ("ROW", ROW),
                ("STRIDE", own.strides[axis] as usize)
            ],
            &[("SIZE", input[axis])],
        ),
        decl = storage_of(
            &[&format!("x: array<{element}>"), "at: array<i32>"],
            "y",
            element
        ),
        coordinates = coordinates(&dims),
        index = address(&views[1]),
        slice = address(&views[0]),
    );
    Kernel {
        label: format!("Gather ({})", node.name),
        source,
        reads: node.inputs.iter().map(|id| Operand::Value(*id)).collect(),
        write: node.outputs[0],
        groups: groups(count),
    }
}
