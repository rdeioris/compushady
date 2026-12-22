//! Gemm (a fully connected layer) and Softmax over a `[1, C]` tensor.

use super::{Kernel, Operand, constants, storage};
use crate::onnx::graph::{Graph, Node, Op};

pub(crate) fn gemm(_graph: &Graph, node: &Node) -> Kernel {
    let Op::Gemm {
        rows,
        columns,
        weights,
        bias,
    } = &node.op
    else {
        unreachable!()
    };
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= ROWS) {{ return; }}
    var acc = b[id.x];
    for (var i = 0u; i < COLUMNS; i++) {{ acc += x[i] * w[id.x * COLUMNS + i]; }}
    y[id.x] = acc;
}}
",
        header = constants(&[("ROWS", *rows), ("COLUMNS", *columns)], &[]),
        decl = storage(&["x: array<f32>", "w: array<f32>", "b: array<f32>"], "y"),
    );
    let reads = vec![
        Operand::Value(node.inputs[0]),
        Operand::Constant {
            data: weights.clone(),
            stride: 4,
        },
        Operand::Constant {
            data: bias.clone(),
            stride: 4,
        },
    ];
    Kernel {
        label: format!("Gemm {columns}->{rows} ({})", node.name),
        source,
        reads,
        write: node.outputs[0],
        groups: [rows.div_ceil(64) as u32, 1, 1],
    }
}

/// Every thread finds the maximum and the sum again: C is the number of classes, and one
/// pass keeps this a single kernel.
pub(crate) fn softmax(graph: &Graph, node: &Node) -> Kernel {
    let classes = graph.shape(node.inputs[0])[1];
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= C) {{ return; }}
    var top = x[0];
    for (var i = 1u; i < C; i++) {{ top = max(top, x[i]); }}
    var sum = 0.0;
    for (var i = 0u; i < C; i++) {{ sum += exp(x[i] - top); }}
    y[id.x] = exp(x[id.x] - top) / sum;
}}
",
        header = constants(&[("C", classes)], &[]),
        decl = storage(&["x: array<f32>"], "y"),
    );
    Kernel {
        label: format!("Softmax ({})", node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: [classes.div_ceil(64) as u32, 1, 1],
    }
}
