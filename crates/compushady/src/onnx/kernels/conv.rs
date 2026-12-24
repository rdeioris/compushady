//! Convolution. Without groups, a thread computes four output channels at once: the input is
//! read once for the four (ResNet-50 went from 17 ms to 10 ms in the spike). With groups
//! (depthwise included), one output value per thread. ConvTranspose uses the same two shaders:
//! only the input value a tap meets differs. The taps of a small kernel are written out, so that a
//! thread asks for all their values before it waits for the first (on an RX 6650 XT, 4.0 ms of
//! ResNet-50's 3x3 convolutions became 1.3).

use super::{Kernel, Operand, activation, constants, storage, turns};
use crate::onnx::graph::{Graph, Node, Op};

/// The most taps of a kernel that are written out: those of 7x7.
const MOST_WRITTEN: usize = 49;

/// `acc`, plus the taps of a convolution over `count` input channels, all written out. `x` is read
/// from channel `first` on; `row` is the index of the first of the weights, a run of them for each
/// channel. `guarded` when a tap can fall outside the input.
fn written(kernel: [usize; 2], count: usize, [first, row]: [&str; 2], guarded: bool) -> String {
    let taps: Vec<(usize, usize)> = (0..kernel[0])
        .flat_map(|ky| (0..kernel[1]).map(move |kx| (ky, kx)))
        .collect();
    let mut out = String::new();
    // Where each tap is in a channel: the same for all of them.
    for (tap, (ky, kx)) in taps.iter().enumerate() {
        out += &format!("    let iy{tap} = y0 + {ky} * DH;\n    let ix{tap} = x0 + {kx} * DW;\n");
        let place = format!("u32(iy{tap} * IW + ix{tap})");
        out += &if guarded {
            format!(
                "    let in{tap} = iy{tap} >= 0 && iy{tap} < IH && ix{tap} >= 0 && ix{tap} < IW;
    let p{tap} = select(0u, {place}, in{tap});\n"
            )
        } else {
            format!("    let p{tap} = {place};\n")
        };
    }
    // Four channels a turn where a channel is one value.
    let step = if taps.len() == 1 { 4 } else { 1 };
    out + &turns("ic", count, step, |channels| {
        let (mut reads, mut sums) = (String::new(), String::new());
        for channel in 0..channels {
            for tap in 0..taps.len() {
                let at = channel * taps.len() + tap;
                let value = format!("x[({first} + ic + {channel}u) * PLANE + p{tap}]");
                reads += &if guarded {
                    format!("        let v{at} = select(0.0, {value}, in{tap});\n")
                } else {
                    format!("        let v{at} = {value};\n")
                };
                reads += &format!("        let w{at} = w[({row} + ic) * TAPS + {at}u];\n");
                sums += &format!("        acc += v{at} * w{at};\n");
            }
        }
        reads + &sums
    })
}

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
            ("PLANE", ih * iw),
            ("TAPS", kernel[0] * kernel[1]),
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
    // A transposed kernel skips most of its taps, a large one would make a long shader.
    let is_written = !transposed && kernel[0] * kernel[1] <= MOST_WRITTEN;
    // Whether the last position of an axis reaches past the input.
    let past = |axis: usize, size: usize, count: usize| {
        let window = (kernel[axis] - 1).saturating_mul(dilations[axis]);
        let last = count.saturating_sub(1).saturating_mul(strides[axis]);
        last.saturating_add(window) >= size
    };
    let guarded = pads.iter().any(|pad| *pad != 0) || past(0, ih, oh) || past(1, iw, ow);
    // The sum over the taps: `x` from channel `first` on, by the weights from the run `row` on.
    let sums = |first: &str, row_of: &str| {
        if is_written {
            return written(*kernel, per_group, [first, row_of], guarded);
        }
        format!(
            "    for (var ic = 0u; ic < ICG; ic++) {{
        for (var ky = 0; ky < KH; ky++) {{
            {row}
            for (var kx = 0; kx < KW; kx++) {{
                {column}
                acc += x[(({first} + ic) * u32(IH) + u32(iy)) * u32(IW) + u32(ix)] * w[(({row_of} + ic) * u32(KH) + u32(ky)) * u32(KW) + u32(kx)];
            }}
        }}
    }}
"
        )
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
{origin}{sums}{act}    let plane = OH * OW;
    let o = quad * 4u * plane + id.y * OW + id.x;
    y[o] = acc.x;
    if (quad * 4u + 1u < OC) {{ y[o + plane] = acc.y; }}
    if (quad * 4u + 2u < OC) {{ y[o + 2u * plane] = acc.z; }}
    if (quad * 4u + 3u < OC) {{ y[o + 3u * plane] = acc.w; }}
}}
",
            decl = storage(
                &[
                    "x: array<f32>",
                    "w: array<vec4<f32>>",
                    "b: array<vec4<f32>>"
                ],
                "y"
            ),
            sums = sums("0u", "quad * ICG"),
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
{origin}{sums}{act}    y[(oc * OH + id.y) * OW + id.x] = acc;
}}
",
        decl = storage(&["x: array<f32>", "w: array<f32>", "b: array<f32>"], "y"),
        sums = sums("first", "oc * ICG"),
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
