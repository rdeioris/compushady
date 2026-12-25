//! Pad: one thread per value of the output, which works out where in the input it comes from.

use super::map::{ROW, coordinates, groups};
use super::{Kernel, Operand, constants, literal, storage};
use crate::onnx::graph::{Fill, Graph, Node, Op};
use crate::onnx::view::View;

pub(crate) fn pad(graph: &Graph, node: &Node) -> Kernel {
    let Op::Padded { fill, begins } = &node.op else {
        unreachable!()
    };
    let input = graph.shape(node.inputs[0]);
    let output = graph.shape(node.outputs[0]);
    let own = View::of(input);
    let count: usize = output.iter().product();
    // A dimension of 1 in the output is not padded, and its coordinate is 0.
    let axes: Vec<usize> = (0..output.len()).filter(|a| output[*a] != 1).collect();
    let dims: Vec<usize> = axes.iter().map(|a| output[*a]).collect();
    let (mut places, mut terms, mut inside) = (String::new(), Vec::new(), Vec::new());
    for (index, a) in axes.iter().enumerate() {
        let stride = own.strides[*a];
        if input[*a] == output[*a] {
            terms.push(format!("c{index} * {stride}u"));
            continue;
        }
        let from = format!("i32(c{index}) - {}", begins[*a]);
        let last = input[*a] - 1;
        let place = match fill {
            Fill::Value(_) => {
                inside.push(format!("p{index} >= 0 && p{index} <= {last}"));
                from
            }
            Fill::Edge => format!("clamp({from}, 0, {last})"),
            // Mirrored at the first value and at the last, neither of which is repeated. A pad is
            // shorter than the dimension, so once at each end is enough.
            Fill::Reflect => format!("{last} - abs(abs({from}) - {last})"),
        };
        places += &format!("    let p{index} = {place};\n");
        terms.push(format!("u32(p{index}) * {stride}u"));
    }
    let at = match terms.is_empty() {
        true => "0u".to_string(),
        false => terms.join(" + "),
    };
    let value = match fill {
        // The index is only used where it is inside: elsewhere the first value is read.
        Fill::Value(value) if !inside.is_empty() => format!(
            "    let inside = {};\n    y[i] = select({}, x[select(0u, {at}, inside)], inside);\n",
            inside.join(" && "),
            literal("f32", *value)
        ),
        _ => format!("    y[i] = x[{at}];\n"),
    };
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= N) {{ return; }}
{coordinates}{places}{value}}}
",
        header = constants(&[("N", count), ("ROW", ROW)], &[]),
        decl = storage(&["x: array<f32>"], "y"),
        coordinates = coordinates(&dims),
    );
    Kernel {
        label: format!("Pad ({})", node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: groups(count),
    }
}
