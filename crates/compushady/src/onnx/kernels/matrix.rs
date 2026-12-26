//! Gemm (a fully connected layer), MatMul and Einsum.

use super::map::{ROW, address, coordinates, groups};
use super::{Kernel, Operand, constants, storage, sum, turns};
use crate::onnx::graph::{Graph, Node, Op};
use crate::onnx::view::{View, collapse};

/// One output value per thread; `id.y` is the row of the batch.
pub(crate) fn gemm(graph: &Graph, node: &Node) -> Kernel {
    let Op::Gemm {
        rows,
        columns,
        weights,
        bias,
    } = &node.op
    else {
        unreachable!()
    };
    // `fits` keeps it within the groups of a dimension.
    let batch = graph.shape(node.inputs[0])[0];
    let sums = turns("i", *columns, 4, |count| {
        let (mut reads, mut sums) = (String::new(), String::new());
        for at in 0..count {
            reads += &format!("        let v{at} = x[id.y * COLUMNS + i + {at}u];\n");
            reads += &format!("        let w{at} = w[id.x * COLUMNS + i + {at}u];\n");
            sums += &format!("        acc += v{at} * w{at};\n");
        }
        reads + &sums
    });
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= ROWS) {{ return; }}
    var acc = b[id.x];
{sums}    y[id.y * ROWS + id.x] = acc;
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
        groups: [rows.div_ceil(64) as u32, batch as u32, 1],
    }
}

/// One output value per thread: a row of `a` by a column of `b`, for every matrix of the batch.
pub(crate) fn matmul(graph: &Graph, node: &Node) -> Kernel {
    let (a, b) = (graph.shape(node.inputs[0]), graph.shape(node.inputs[1]));
    // A vector is a row on the left and a column on the right; the output has no such dimension.
    let a = if let [k] = *a { vec![1, k] } else { a.to_vec() };
    let b = if let [k] = *b { vec![k, 1] } else { b.to_vec() };
    let (batch_a, [m, k]) = a.split_last_chunk::<2>().unwrap();
    let (batch_b, [_, n]) = b.split_last_chunk::<2>().unwrap();
    // The batches broadcast to what the output's shape begins with.
    let rank = batch_a.len().max(batch_b.len());
    let mut dims = graph.shape(node.outputs[0])[..rank].to_vec();
    let view = |batch: &[usize], matrix: usize, last: [i64; 2]| {
        let mut view = View::broadcast(batch, &dims);
        view.strides.iter_mut().for_each(|s| *s *= matrix as i64);
        view.strides.extend(last);
        view
    };
    let mut views = [
        view(batch_a, m * k, [*k as i64, 0]),
        view(batch_b, k * n, [0, 1]),
    ];
    dims.extend([*m, *n]);
    let count: usize = dims.iter().product();
    let dims = collapse(&dims, &mut views);
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= COUNT) {{ return; }}
{coordinates}    let row = {row};
    let column = {column};
    var acc = 0.0;
    for (var k = 0u; k < K; k++) {{ acc += a[row + k] * b[column + k * N]; }}
    y[i] = acc;
}}
",
        header = constants(&[("COUNT", count), ("ROW", ROW), ("K", *k), ("N", *n)], &[]),
        decl = storage(&["a: array<f32>", "b: array<f32>"], "y"),
        coordinates = coordinates(&dims),
        row = address(&views[0]),
        column = address(&views[1]),
    );
    Kernel {
        label: format!("MatMul {m}x{k}x{n} ({})", node.name),
        source,
        reads: node.inputs.iter().map(|id| Operand::Value(*id)).collect(),
        write: node.outputs[0],
        groups: groups(count),
    }
}

/// What the views of an Einsum keep of the dimensions `from..from + dims.len()`, joined where
/// every input walks neighbours as one: the dimensions left and the views over them.
fn part(dims: &[usize], views: &[View], from: usize) -> (Vec<usize>, Vec<View>) {
    let mut part: Vec<View> = (views.iter())
        .map(|view| View {
            offset: 0,
            strides: view.strides[from..from + dims.len()].to_vec(),
        })
        .collect();
    (collapse(dims, &mut part), part)
}

/// The loops the kernel of an Einsum nests for one value; `output` is the rank of its output.
pub(crate) fn loops(output: usize, views: &[View], sums: &[usize]) -> usize {
    part(sums, views, output).0.len()
}

/// An Einsum: one output value per thread, the sum over `sums` of the product of the inputs.
pub(crate) fn product(graph: &Graph, node: &Node, views: &[View], sums: &[usize]) -> Kernel {
    let shape = graph.shape(node.outputs[0]);
    // Each view is over the output's dimensions, which the thread is at, and then the sums, which
    // it walks.
    let (dims, places) = part(shape, views, 0);
    let (sums, walks) = part(sums, views, shape.len());
    let count: usize = shape.iter().product();
    let names = ["a", "b"];
    let (mut begins, mut factors) = (String::new(), Vec::new());
    for ((name, place), walk) in names.iter().zip(&places).zip(&walks) {
        begins += &format!("    let {name}_begin = {};\n", address(place));
        let mut at = format!("{name}_begin");
        for (axis, stride) in walk.strides.iter().enumerate().filter(|(_, s)| **s != 0) {
            at += &format!(" + s{axis} * {stride}u");
        }
        factors.push(format!("{name}[{at}]"));
    }
    let loops: String = (sums.iter().enumerate())
        .map(|(axis, size)| {
            format!("    for (var s{axis} = 0u; s{axis} < {size}u; s{axis}++) {{\n")
        })
        .collect();
    let close = "    }\n".repeat(sums.len());
    let total = sum(&loops, &factors.join(" * "), &close);
    let decl: Vec<String> = names[..views.len()]
        .iter()
        .map(|n| format!("{n}: array<f32>"))
        .collect();
    let decl: Vec<&str> = decl.iter().map(String::as_str).collect();
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= N) {{ return; }}
{coordinates}{begins}{total}    y[i] = acc;
}}
",
        header = constants(&[("N", count), ("ROW", ROW)], &[]),
        decl = storage(&decl, "y"),
        coordinates = coordinates(&dims),
    );
    Kernel {
        label: format!("Einsum ({})", node.name),
        source,
        reads: node.inputs.iter().map(|id| Operand::Value(*id)).collect(),
        write: node.outputs[0],
        groups: groups(count),
    }
}
