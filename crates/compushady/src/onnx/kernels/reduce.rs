//! Kernels that read a line or a block of the input for what they write: Softmax, and the
//! reductions ReduceMean, ReduceMax and ReduceL2.

use super::map::{ROW, address, coordinates, groups};
use super::{Kernel, Operand, constants, storage, sum};
use crate::onnx::graph::{Graph, Node, Op, Reduction};
use crate::onnx::view::{View, collapse};

/// The axis of a Softmax from the front, the number of values in each of its lines, and the
/// distance between neighbours in one; lines start at every value before that distance.
pub(crate) fn line(shape: &[usize], axis: i64, to_end: bool) -> (usize, usize, usize) {
    let rank = shape.len() as i64;
    let axis = if axis < 0 { axis + rank } else { axis } as usize;
    if to_end {
        (axis, shape[axis..].iter().product(), 1)
    } else {
        (axis, shape[axis], shape[axis + 1..].iter().product())
    }
}

/// One thread per line. It writes the whole line, so nothing is read twice: with one thread per
/// value, as many times as the line is long.
pub(crate) fn softmax(graph: &Graph, node: &Node) -> Kernel {
    let Op::Softmax { axis, to_end } = node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.inputs[0]);
    let count: usize = shape.iter().product();
    let (_, line, stride) = line(shape, axis, to_end);
    let lines = count / line;
    let total = sum(
        "    for (var k = 0u; k < C; k++) {\n",
        "exp(x[first + k * STRIDE] - top)",
        "    }\n",
    );
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= LINES) {{ return; }}
    let first = (i / STRIDE) * STRIDE * C + i % STRIDE;
    var top = x[first];
    for (var k = 1u; k < C; k++) {{ top = max(top, x[first + k * STRIDE]); }}
{total}    for (var k = 0u; k < C; k++) {{
        y[first + k * STRIDE] = exp(x[first + k * STRIDE] - top) / acc;
    }}
}}
",
        header = constants(
            &[
                ("LINES", lines),
                ("ROW", ROW),
                ("C", line),
                ("STRIDE", stride)
            ],
            &[]
        ),
        decl = storage(&["x: array<f32>"], "y"),
    );
    Kernel {
        label: format!("Softmax of {line} ({})", node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: groups(lines),
    }
}

/// One thread per output value, which reads every value of its block.
pub(crate) fn block(graph: &Graph, node: &Node) -> Kernel {
    let Op::Block { reduction, axes } = &node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.inputs[0]);
    let own = View::of(shape);
    let choose = |reduced: bool| {
        let chosen: Vec<usize> = (0..shape.len())
            .filter(|a| axes.contains(a) == reduced)
            .collect();
        let dims: Vec<usize> = chosen.iter().map(|a| shape[*a]).collect();
        let mut views = [View {
            offset: 0,
            strides: chosen.iter().map(|a| own.strides[*a]).collect(),
        }];
        let dims = collapse(&dims, &mut views);
        (dims, views[0].clone())
    };
    let ((kept, start), (reduced, walk)) = (choose(false), choose(true));
    let count: usize = kept.iter().product();
    let each: usize = reduced.iter().product();
    // One loop per dimension left of those reduced.
    let (mut open, mut at) = (String::new(), "first".to_string());
    for (axis, (size, stride)) in reduced.iter().zip(&walk.strides).enumerate() {
        open += &format!("    for (var k{axis} = 0u; k{axis} < {size}u; k{axis}++) {{\n");
        at += &format!(" + k{axis} * {stride}u");
    }
    let close = "    }\n".repeat(reduced.len());
    let value = format!("x[{at}]");
    let (total, result) = match reduction {
        Reduction::Mean => (sum(&open, &value, &close), "acc / f32(EACH)"),
        Reduction::L2 => (
            sum(&open, &format!("{value} * {value}"), &close),
            "sqrt(acc)",
        ),
        Reduction::Max => (
            format!("    var acc = x[first];\n{open}        acc = max(acc, {value});\n{close}"),
            "acc",
        ),
    };
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= COUNT) {{ return; }}
{coordinates}    let first = {first};
{total}    y[i] = {result};
}}
",
        header = constants(&[("COUNT", count), ("ROW", ROW), ("EACH", each)], &[]),
        decl = storage(&["x: array<f32>"], "y"),
        coordinates = coordinates(&kept),
        first = address(&start),
    );
    Kernel {
        label: format!("{} of {each} ({})", reduction.name(), node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: groups(count),
    }
}
