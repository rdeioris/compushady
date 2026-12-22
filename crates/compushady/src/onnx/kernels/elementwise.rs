//! One value per thread over a whole tensor: Add, Clamp, and the copies of a Concat.

use super::{Kernel, Operand, activation, constants, storage};
use crate::onnx::graph::{Activation, Graph, Node, Op, ValueId};

/// Values a row of the dispatch: one dimension holds at most 65535 groups.
const ROW: usize = 65536;

/// `expression` gives the value at index `i`; it is written at `offset + i`.
#[allow(clippy::too_many_arguments)]
fn each(
    label: String,
    reads: &[ValueId],
    names: &[&str],
    expression: &str,
    act: &Option<Activation>,
    count: usize,
    offset: usize,
    write: ValueId,
) -> Kernel {
    let declared: Vec<String> = names
        .iter()
        .map(|name| format!("{name}: array<f32>"))
        .collect();
    let declared: Vec<&str> = declared.iter().map(String::as_str).collect();
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= N) {{ return; }}
    var acc = {expression};
{act}    y[OFFSET + i] = acc;
}}
",
        header = constants(&[("N", count), ("ROW", ROW), ("OFFSET", offset)], &[]),
        decl = storage(&declared, "y"),
        act = activation("acc", "f32", act),
    );
    Kernel {
        label,
        source,
        reads: reads.iter().map(|id| Operand::Value(*id)).collect(),
        write,
        groups: [
            count.div_ceil(64).min(ROW / 64) as u32,
            count.div_ceil(ROW) as u32,
            1,
        ],
    }
}

fn count(graph: &Graph, value: ValueId) -> usize {
    graph.shape(value).iter().product()
}

pub(crate) fn add(graph: &Graph, node: &Node) -> Kernel {
    let Op::Add { act } = &node.op else {
        unreachable!()
    };
    each(
        format!("Add ({})", node.name),
        &node.inputs,
        &["a", "b"],
        "a[i] + b[i]",
        act,
        count(graph, node.outputs[0]),
        0,
        node.outputs[0],
    )
}

pub(crate) fn clamp(graph: &Graph, node: &Node) -> Kernel {
    let Op::Clamp(act) = &node.op else {
        unreachable!()
    };
    each(
        format!("Clamp ({})", node.name),
        &node.inputs,
        &["a"],
        "a[i]",
        &Some(*act),
        count(graph, node.outputs[0]),
        0,
        node.outputs[0],
    )
}

/// The shape pass only lets through a Concat whose inputs lie one after the other in the
/// output: one copy each.
pub(crate) fn concat(graph: &Graph, node: &Node) -> Vec<Kernel> {
    let mut offset = 0;
    let mut kernels = Vec::new();
    for input in &node.inputs {
        let values = count(graph, *input);
        kernels.push(each(
            format!("Concat copy at {offset} ({})", node.name),
            &[*input],
            &["a"],
            "a[i]",
            &None,
            values,
            offset,
            node.outputs[0],
        ));
        offset += values;
    }
    kernels
}
