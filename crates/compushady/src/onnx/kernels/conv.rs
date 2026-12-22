//! Convolution. Without groups, a thread computes four output channels at once: the input is
//! read once for the four (ResNet-50 went from 17 ms to 10 ms in the spike). With groups
//! (depthwise included), one output value per thread. ConvTranspose uses the same two shaders:
//! only the input value a tap meets differs.

use super::{Kernel, Operand, activation, constants, storage};
use crate::onnx::graph::{Graph, Node, Op};

pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
    let Op::Conv {
        transposed,
        kernel,
        strides,
        dilations,
        pads,
        group,
        out_channels,
        weights,
        bias,
        act,
        ..
    } = &node.op
    else {
        unreachable!()
    };
    let input = graph.shape(node.inputs[0]);
    let output = graph.shape(node.outputs[0]);
    let (channels, ih, iw, oh, ow) = (input[1], input[2], input[3], output[2], output[3]);
    let per_group = channels / group;
    let header = constants(
        &[
            ("OC", *out_channels),
            ("ICG", per_group),
            ("OCG", out_channels / group),
            ("OH", oh),
            ("OW", ow),
        ],
        &[
            ("IH", ih),
            ("IW", iw),
            ("KH", kernel[0]),
            ("KW", kernel[1]),
            ("SH", strides[0]),
            ("SW", strides[1]),
            ("DH", dilations[0]),
            ("DW", dilations[1]),
            ("PT", pads[0]),
            ("PL", pads[1]),
        ],
    );
    let groups_xy = [ow.div_ceil(8) as u32, oh.div_ceil(8) as u32];
    // Which input value a tap meets, as the lines of the two loops over the taps. Transposed, an
    // output position meets one only where the input, spread by the stride, has a value. Not
    // transposed, the part that no tap changes (`y0`, `x0`) stays outside the loops.
    let tap = |i: &str, o: &str, k: &str, [stride, dilation, pad, size]: [&str; 4]| {
        if *transposed {
            format!(
                "let t{i} = i32(id.{o}) + {pad} - {k} * {dilation};
            if (t{i} < 0 || t{i} % {stride} != 0) {{ continue; }}
            let {i} = t{i} / {stride};
            if ({i} >= {size}) {{ continue; }}"
            )
        } else {
            format!(
                "let {i} = {o}0 + {k} * {dilation};
            if ({i} < 0 || {i} >= {size}) {{ continue; }}"
            )
        }
    };
    let row = tap("iy", "y", "ky", ["SH", "DH", "PT", "IH"]);
    let column = tap("ix", "x", "kx", ["SW", "DW", "PL", "IW"]);
    let origin = if *transposed {
        ""
    } else {
        "    let y0 = i32(id.y) * SH - PT;\n    let x0 = i32(id.x) * SW - PL;\n"
    };
    let name = if *transposed { "ConvTranspose" } else { "Conv" };
    let label = format!(
        "{name} {}x{} {channels}->{out_channels} g{group} @{oh}x{ow} ({})",
        kernel[0], kernel[1], node.name
    );

    if *group == 1 {
        let quads = out_channels.div_ceil(4);
        let taps = per_group * kernel[0] * kernel[1];
        // [quad][ic][ky][kx] of vec4: component c of a tap belongs to output channel quad * 4 + c.
        let mut packed = vec![0.0f32; quads * taps * 4];
        for output in 0..*out_channels {
            for tap in 0..taps {
                packed[((output / 4) * taps + tap) * 4 + output % 4] = weights[output * taps + tap];
            }
        }
        let mut bias4 = bias.clone();
        bias4.resize(quads * 4, 0.0);
        let source = format!(
            "{header}{decl}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= OW || id.y >= OH) {{ return; }}
    let quad = id.z;
    var acc = b[quad];
{origin}    for (var ic = 0u; ic < ICG; ic++) {{
        for (var ky = 0; ky < KH; ky++) {{
            {row}
            for (var kx = 0; kx < KW; kx++) {{
                {column}
                acc += x[(ic * u32(IH) + u32(iy)) * u32(IW) + u32(ix)] * w[((quad * ICG + ic) * u32(KH) + u32(ky)) * u32(KW) + u32(kx)];
            }}
        }}
    }}
{act}    let plane = OH * OW;
    let o = quad * 4u * plane + id.y * OW + id.x;
    y[o] = acc.x;
    if (quad * 4u + 1u < OC) {{ y[o + plane] = acc.y; }}
    if (quad * 4u + 2u < OC) {{ y[o + 2u * plane] = acc.z; }}
    if (quad * 4u + 3u < OC) {{ y[o + 3u * plane] = acc.w; }}
}}
",
            decl = storage(&["x: array<f32>", "w: array<vec4<f32>>", "b: array<vec4<f32>>"], "y"),
            act = activation("acc", "vec4<f32>", act),
        );
        let reads = vec![
            Operand::Value(node.inputs[0]),
            Operand::Constant {
                data: packed,
                stride: 16,
            },
            Operand::Constant {
                data: bias4,
                stride: 16,
            },
        ];
        return Kernel {
            label,
            source,
            reads,
            write: node.outputs[0],
            groups: [groups_xy[0], groups_xy[1], quads as u32],
        };
    }

    let source = format!(
        "{header}{decl}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= OW || id.y >= OH) {{ return; }}
    let oc = id.z;
    let first = (oc / OCG) * ICG;
    var acc = b[oc];
{origin}    for (var ic = 0u; ic < ICG; ic++) {{
        for (var ky = 0; ky < KH; ky++) {{
            {row}
            for (var kx = 0; kx < KW; kx++) {{
                {column}
                acc += x[((first + ic) * u32(IH) + u32(iy)) * u32(IW) + u32(ix)] * w[((oc * ICG + ic) * u32(KH) + u32(ky)) * u32(KW) + u32(kx)];
            }}
        }}
    }}
{act}    y[(oc * OH + id.y) * OW + id.x] = acc;
}}
",
        decl = storage(&["x: array<f32>", "w: array<f32>", "b: array<f32>"], "y"),
        act = activation("acc", "f32", act),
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
        label,
        source,
        reads,
        write: node.outputs[0],
        groups: [groups_xy[0], groups_xy[1], *out_channels as u32],
    }
}
