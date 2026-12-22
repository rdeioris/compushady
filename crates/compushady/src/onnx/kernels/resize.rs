//! Resize: one output value per thread, which reads where the tables say.

use super::{Kernel, Operand, constants, storage};
use crate::onnx::graph::{Graph, Node, Op};

pub(crate) fn sample(graph: &Graph, node: &Node) -> Kernel {
    let Op::Sample {
        rows,
        columns,
        linear,
    } = &node.op
    else {
        unreachable!()
    };
    let [n, c, ih, iw] = graph.shape(node.inputs[0])[..] else {
        unreachable!("the shape pass checked the rank")
    };
    let (oh, ow) = (rows.low.len(), columns.low.len());
    let value = if *linear {
        "let ky = t[2u * OH + id.y];
    let kx = t[COLUMNS + 2u * OW + id.x];
    let y1 = u32(t[OH + id.y]);
    let x1 = u32(t[COLUMNS + OW + id.x]);
    let top = mix(x[plane + y0 * IW + x0], x[plane + y0 * IW + x1], kx);
    let bottom = mix(x[plane + y1 * IW + x0], x[plane + y1 * IW + x1], kx);
    let v = mix(top, bottom, ky);"
    } else {
        "let v = x[plane + y0 * IW + x0];"
    };
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= OW || id.y >= OH) {{ return; }}
    let plane = id.z * IH * IW;
    let y0 = u32(t[id.y]);
    let x0 = u32(t[COLUMNS + id.x]);
    {value}
    y[(id.z * OH + id.y) * OW + id.x] = v;
}}
",
        header = constants(
            &[
                ("IH", ih),
                ("IW", iw),
                ("OH", oh),
                ("OW", ow),
                ("COLUMNS", 3 * oh)
            ],
            &[],
        ),
        decl = storage(&["x: array<f32>", "t: array<f32>"], "y"),
    );
    // Low, high and weight of the rows, then of the columns.
    let mut table = Vec::with_capacity(3 * (oh + ow));
    for taps in [rows, columns] {
        table.extend(taps.low.iter().map(|v| *v as f32));
        table.extend(taps.high.iter().map(|v| *v as f32));
        table.extend(&taps.weight);
    }
    Kernel {
        label: format!("Resize {ih}x{iw} to {oh}x{ow} ({})", node.name),
        source,
        reads: vec![
            Operand::Value(node.inputs[0]),
            Operand::Constant {
                data: table,
                stride: 4,
            },
        ],
        write: node.outputs[0],
        groups: [ow.div_ceil(8) as u32, oh.div_ceil(8) as u32, (n * c) as u32],
    }
}
