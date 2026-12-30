//! MaxPool, AveragePool and GlobalAveragePool: one output value per thread.

use super::{Kernel, Operand, constants, images, storage, sum};
use crate::onnx::graph::{Graph, Node, Op};

pub(crate) fn pool(graph: &Graph, node: &Node) -> Kernel {
    // The loops over the taps of a window that are in the input, each giving a value `v`.
    let open = "    for (var ky = 0; ky < KH; ky++) {
        let iy = i32(id.y) * SH - PT + ky;
        if (iy < 0 || iy >= IH) { continue; }
        for (var kx = 0; kx < KW; kx++) {
            let ix = i32(id.x) * SW - PL + kx;
            if (ix < 0 || ix >= IW) { continue; }
            let v = x[(c * u32(IH) + u32(iy)) * u32(IW) + u32(ix)];
";
    let close = "        }\n    }\n";
    let (pool, name, body) = match &node.op {
        Op::MaxPool(pool) => (
            pool,
            "MaxPool",
            format!("    var acc = -3.4028234e38;\n{open}            acc = max(acc, v);\n{close}"),
        ),
        Op::AveragePool {
            pool,
            count_include_pad,
        } => {
            // With the padding counted, the divisor is the taps inside the padded input: less
            // than the kernel where ceil mode lets the last window hang past its end. Padding
            // is smaller than the kernel, so no window starts too early. Multiplied as floats: the
            // product of two sizes can be over i32::MAX.
            let divisor = if *count_include_pad {
                "(f32(min(KH, IH + PB - (i32(id.y) * SH - PT))) * f32(min(KW, IW + PR - (i32(id.x) * SW - PL))))"
            } else {
                "max(count, 1.0)"
            };
            let open = format!("{open}            count += 1.0;\n");
            let total = sum(&open, "v", close);
            (
                pool,
                "AveragePool",
                format!("    var count = 0.0;\n{total}    acc = acc / {divisor};\n"),
            )
        }
        _ => unreachable!(),
    };
    let input = graph.shape(node.inputs[0]);
    let output = graph.shape(node.outputs[0]);
    // The channels of every image of the batch, one after the other.
    let planes = input[0] * input[1];
    let (ih, iw, oh, ow) = (input[2], input[3], output[2], output[3]);
    let header = constants(
        &[("OH", oh), ("OW", ow)],
        &[
            ("IH", ih),
            ("IW", iw),
            ("KH", pool.kernel[0]),
            ("KW", pool.kernel[1]),
            ("SH", pool.strides[0]),
            ("SW", pool.strides[1]),
            ("PT", pool.pads[0]),
            ("PL", pool.pads[1]),
            ("PB", pool.pads[2]),
            ("PR", pool.pads[3]),
        ],
    );
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= OW || id.y >= OH) {{ return; }}
    let c = id.z;
{body}    y[(c * OH + id.y) * OW + id.x] = acc;
}}
",
        decl = storage(&["x: array<f32>"], "y"),
    );
    Kernel {
        label: format!(
            "{name} {}x{}{} @{oh}x{ow} ({})",
            pool.kernel[0],
            pool.kernel[1],
            images(input[0]),
            node.name
        ),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: [ow.div_ceil(8) as u32, oh.div_ceil(8) as u32, planes as u32],
    }
}

pub(crate) fn global_average(graph: &Graph, node: &Node) -> Kernel {
    let input = graph.shape(node.inputs[0]);
    let (planes, plane) = (input[0] * input[1], input[2] * input[3]);
    let total = sum(
        "    for (var i = 0u; i < PLANE; i++) {\n",
        "x[id.x * PLANE + i]",
        "    }\n",
    );
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= C) {{ return; }}
{total}    y[id.x] = acc / f32(PLANE);
}}
",
        header = constants(&[("C", planes), ("PLANE", plane)], &[]),
        decl = storage(&["x: array<f32>"], "y"),
    );
    Kernel {
        label: format!("GlobalAveragePool{} ({})", images(input[0]), node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: [planes.div_ceil(64) as u32, 1, 1],
    }
}
