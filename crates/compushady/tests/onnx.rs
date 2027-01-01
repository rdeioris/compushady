//! compushady::onnx on a device, with models built here and results computed by hand
//! (spec docs/superpowers/specs/2026-12-22-onnx-design.md, "Tests").
//!
//! On D3D12 WARP run them with `--test-threads=1`: in parallel about half the runs crashed
//! inside WARP's own shader compiler (d3d10warp.dll) while two threads compiled at once. That
//! the fault is WARP's is likely, not proven.
mod debug_common;

use compushady::onnx::testing::{Attr, ModelBuilder};
use compushady::onnx::{ElementType, Model, Options, Session};
use compushady::*;
use debug_common::*;

fn upload(device: &Device, target: &Buffer, values: &[f32]) {
    upload_bytes(device, target, &bytes(values));
}

fn upload_bytes(device: &Device, target: &Buffer, data: &[u8]) {
    let staging = device
        .create_buffer(BufferDesc {
            size: data.len() as u64,
            heap_type: HeapType::Upload,
            ..Default::default()
        })
        .unwrap();
    staging.upload(data, 0).unwrap();
    staging.copy_to(target, &CopyRegion::default()).unwrap();
}

fn floats(device: &Device, buffer: &Buffer) -> Vec<f32> {
    words_of(device, buffer)
        .into_iter()
        .map(f32::from_le_bytes)
        .collect()
}

/// Runs `model` on every test device with `input` (values of its only input); gives the
/// values of output `output` to `check`.
fn run(
    b: &ModelBuilder,
    options: fn() -> Options,
    input: &[f32],
    output: &str,
    check: impl Fn(&[f32], &[usize]),
) {
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, options()).unwrap();
        let (_, tensor) = session.inputs().next().unwrap();
        upload(&device, tensor.buffer(), input);
        session.run().unwrap();
        let out = session.output(output).unwrap();
        let count: usize = out.shape().iter().product();
        check(&floats(&device, out.buffer())[..count], out.shape());
        clean(&device);
    }
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-4 * e.abs().max(1.0),
            "value {index}: {a} instead of {e}\n{actual:?}\n{expected:?}"
        );
    }
}

/// What a Conv node's attributes say; `pads` are top, left, bottom, right.
#[derive(Clone, Copy)]
struct Window {
    kernel: [usize; 2],
    strides: [usize; 2],
    dilations: [usize; 2],
    pads: [usize; 4],
}

/// A kernel of `size` by `size` with a stride of `stride` and `pad` on every side.
fn square(size: usize, stride: usize, pad: usize) -> Window {
    Window {
        kernel: [size; 2],
        strides: [stride; 2],
        dilations: [1; 2],
        pads: [pad; 4],
    }
}

/// The convolution as the definition gives it, for the kernels to be compared with.
fn reference_conv(
    x: &[f32],
    [c, h, w]: [usize; 3],
    weights: &[f32],
    bias: &[f32],
    window: Window,
    group: usize,
) -> (Vec<f32>, [usize; 3]) {
    let Window {
        kernel: [kh, kw],
        strides: [sh, sw],
        dilations: [dh, dw],
        pads: [top, left, bottom, right],
    } = window;
    let out_channels = bias.len();
    let (per_group, out_per_group) = (c / group, out_channels / group);
    let (oh, ow) = (
        (h + top + bottom - dh * (kh - 1) - 1) / sh + 1,
        (w + left + right - dw * (kw - 1) - 1) / sw + 1,
    );
    let mut y = vec![0.0; out_channels * oh * ow];
    for oc in 0..out_channels {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = bias[oc];
                for ic in 0..per_group {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let (iy, ix) = (
                                (oy * sh + ky * dh) as isize - top as isize,
                                (ox * sw + kx * dw) as isize - left as isize,
                            );
                            if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                                continue;
                            }
                            let channel = (oc / out_per_group) * per_group + ic;
                            acc += x[(channel * h + iy as usize) * w + ix as usize]
                                * weights[((oc * per_group + ic) * kh + ky) * kw + kx];
                        }
                    }
                }
                y[(oc * oh + oy) * ow + ox] = acc;
            }
        }
    }
    (y, [out_channels, oh, ow])
}

/// Values of both signs, each different from those around it; they repeat after 101.
fn ramp(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * scale)
        .collect()
}

#[test]
fn conv_with_stride_padding_and_relu() {
    // 6 output channels: the second group of four is half empty.
    let (x, w, c) = (
        ramp(3 * 9 * 9, 0.02),
        ramp(6 * 3 * 3 * 3, 0.01),
        ramp(6, 0.1),
    );
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 3, 9, 9]).output("y", &[1, 6, 5, 5]);
    b.floats("w", &[6, 3, 3, 3], &w).floats("c", &[6], &c);
    b.node(
        "Conv",
        &["x", "w", "c"],
        &["r"],
        &[
            Attr::Ints("strides", &[2, 2]),
            Attr::Ints("pads", &[1, 1, 1, 1]),
        ],
    );
    b.node("Relu", &["r"], &["y"], &[]);
    let (expected, shape) = reference_conv(&x, [3, 9, 9], &w, &c, square(3, 2, 1), 1);
    let expected: Vec<f32> = expected.into_iter().map(|v| v.max(0.0)).collect();
    run(&b, Options::default, &x, "y", |actual, out_shape| {
        assert_eq!(out_shape, [1, shape[0], shape[1], shape[2]]);
        close(actual, &expected);
    });
}

#[test]
fn depthwise_and_grouped_conv() {
    for (group, out_channels) in [(4, 4), (2, 6)] {
        let per_group = 4 / group;
        let (x, w, c) = (
            ramp(4 * 6 * 6, 0.02),
            ramp(out_channels * per_group * 9, 0.01),
            ramp(out_channels, 0.1),
        );
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4, 6, 6])
            .output("y", &[1, out_channels as i64, 6, 6]);
        b.floats("w", &[out_channels as i64, per_group as i64, 3, 3], &w)
            .floats("c", &[out_channels as i64], &c);
        b.node(
            "Conv",
            &["x", "w", "c"],
            &["y"],
            &[
                Attr::Int("group", group as i64),
                Attr::Ints("pads", &[1, 1, 1, 1]),
            ],
        );
        let (expected, _) = reference_conv(&x, [4, 6, 6], &w, &c, square(3, 1, 1), group);
        run(&b, Options::default, &x, "y", |actual, _| {
            close(actual, &expected)
        });
    }
}

#[test]
fn convolutions_of_one_dimension() {
    // Plain, strided over more than one group of 64 threads, depthwise, with a kernel too
    // long to write out, and dilated with pads that differ.
    for (channels, out, group, size, stride, dilation, pads, length) in [
        (3, 6, 1, 3, 1, 1, [1, 1], 40),
        (2, 5, 1, 3, 2, 1, [1, 1], 200),
        (4, 4, 4, 3, 1, 1, [1, 1], 70),
        (1, 6, 1, 80, 16, 1, [0, 0], 400),
        (3, 4, 1, 3, 1, 2, [2, 0], 40),
    ] {
        let x = ramp(channels * length, 0.02);
        let w = ramp(out * channels / group * size, 0.01);
        let c = ramp(out, 0.1);
        let window = Window {
            kernel: [1, size],
            strides: [1, stride],
            dilations: [1, dilation],
            pads: [0, pads[0], 0, pads[1]],
        };
        let (y, [_, _, width]) = reference_conv(&x, [channels, 1, length], &w, &c, window, group);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, channels as i64, length as i64])
            .output("y", &[1, out as i64, width as i64]);
        b.floats(
            "w",
            &[out as i64, (channels / group) as i64, size as i64],
            &w,
        )
        .floats("c", &[out as i64], &c);
        let attrs = [
            Attr::Int("group", group as i64),
            Attr::Ints("strides", &[stride as i64]),
            Attr::Ints("dilations", &[dilation as i64]),
            Attr::Ints("pads", &pads.map(|p| p as i64)),
        ];
        b.node("Conv", &["x", "w", "c"], &["y"], &attrs);
        run(&b, Options::default, &x, "y", |actual, shape| {
            assert_eq!(shape, [1, out, width]);
            close(actual, &y);
        });
    }
    // Each value of x adds the weights from twice its place on.
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 1, 3]).output("y", &[1, 1, 7]);
    b.floats("w", &[1, 1, 3], &[1.0, 10.0, 100.0]);
    b.node(
        "ConvTranspose",
        &["x", "w"],
        &["y"],
        &[Attr::Ints("strides", &[2])],
    );
    let y = [1.0, 10.0, 102.0, 20.0, 203.0, 30.0, 300.0];
    run(&b, Options::default, &[1.0, 2.0, 3.0], "y", |actual, _| {
        close(actual, &y)
    });
    // In two groups, with pads that differ, output padding and a bias.
    let x = ramp(4 * 70, 0.02);
    let w = ramp(4 * 3 * 3, 0.01);
    let c = ramp(6, 0.1);
    let window = Window {
        kernel: [1, 3],
        strides: [1, 2],
        dilations: [1; 2],
        pads: [0, 2, 0, 1],
    };
    // 69 steps of 2, the kernel of 3 and 1 of output padding, less the pads.
    let width = 69 * 2 + 3 + 1 - 3;
    let mut y = reference_transposed(&x, [4, 1, 70], &w, 6, window, 2, [1, width]);
    add_bias(&mut y, &c);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 4, 70]).output("y", &[1, 6, width as i64]);
    b.floats("w", &[4, 3, 3], &w).floats("c", &[6], &c);
    let attrs = [
        Attr::Int("group", 2),
        Attr::Ints("strides", &[2]),
        Attr::Ints("pads", &[2, 1]),
        Attr::Ints("output_padding", &[1]),
    ];
    b.node("ConvTranspose", &["x", "w", "c"], &["y"], &attrs);
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [1, 6, width]);
        close(actual, &y);
    });
}

#[test]
fn conv_batch_normalization_clip() {
    let (x, w) = (ramp(2 * 4 * 4, 0.05), ramp(2 * 2, 0.3));
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 2, 4, 4]).output("y", &[1, 2, 4, 4]);
    b.floats("w", &[2, 2, 1, 1], &w);
    b.floats("scale", &[2], &[2.0, 0.5])
        .floats("beta", &[2], &[0.1, -0.2])
        .floats("mean", &[2], &[0.3, -0.4])
        .floats("var", &[2], &[4.0, 0.25]);
    b.floats("lo", &[], &[0.0]).floats("hi", &[], &[6.0]);
    b.node("Conv", &["x", "w"], &["c"], &[]);
    b.node(
        "BatchNormalization",
        &["c", "scale", "beta", "mean", "var"],
        &["n"],
        &[Attr::Float("epsilon", 0.0)],
    );
    b.node("Clip", &["n", "lo", "hi"], &["y"], &[]);
    let (conv, _) = reference_conv(&x, [2, 4, 4], &w, &[0.0, 0.0], square(1, 1, 0), 1);
    let (scale, beta, mean, var) = (
        [2.0f32, 0.5],
        [0.1f32, -0.2],
        [0.3f32, -0.4],
        [4.0f32, 0.25],
    );
    let expected: Vec<f32> = conv
        .iter()
        .enumerate()
        .map(|(i, v)| {
            ((v - mean[i / 16]) * scale[i / 16] / var[i / 16].sqrt() + beta[i / 16]).clamp(0.0, 6.0)
        })
        .collect();
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });
}

#[test]
fn pools() {
    let x = ramp(2 * 5 * 5, 0.1);
    let at = |c: usize, y: isize, x_: isize| {
        (y >= 0 && x_ >= 0 && y < 5 && x_ < 5).then(|| x[(c * 5 + y as usize) * 5 + x_ as usize])
    };
    let window = |c: usize, oy: usize, ox: usize| -> Vec<f32> {
        (0..3)
            .flat_map(|ky| (0..3).map(move |kx| (ky, kx)))
            .filter_map(|(ky, kx)| at(c, (oy * 2 + ky) as isize - 1, (ox * 2 + kx) as isize - 1))
            .collect()
    };
    let positions: Vec<(usize, usize, usize)> = (0..2)
        .flat_map(|c| (0..3).flat_map(move |oy| (0..3).map(move |ox| (c, oy, ox))))
        .collect();
    let attrs = [
        Attr::Ints("kernel_shape", &[3, 3]),
        Attr::Ints("strides", &[2, 2]),
        Attr::Ints("pads", &[1, 1, 1, 1]),
    ];

    let mut max = ModelBuilder::new(12);
    max.input("x", &[1, 2, 5, 5])
        .output("y", &[1, 2, 3, 3])
        .node("MaxPool", &["x"], &["y"], &attrs);
    let expected: Vec<f32> = positions
        .iter()
        .map(|(c, oy, ox)| window(*c, *oy, *ox).into_iter().fold(f32::MIN, f32::max))
        .collect();
    run(&max, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [1, 2, 3, 3]);
        close(actual, &expected);
    });

    // count_include_pad is 0 by default: the mean of the values inside the image.
    let mut average = ModelBuilder::new(12);
    average
        .input("x", &[1, 2, 5, 5])
        .output("y", &[1, 2, 3, 3])
        .node("AveragePool", &["x"], &["y"], &attrs);
    let expected: Vec<f32> = positions
        .iter()
        .map(|(c, oy, ox)| window(*c, *oy, *ox))
        .map(|v| v.iter().sum::<f32>() / v.len() as f32)
        .collect();
    run(&average, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });

    let mut global = ModelBuilder::new(12);
    global
        .input("x", &[1, 2, 5, 5])
        .output("y", &[1, 2, 1, 1])
        .node("GlobalAveragePool", &["x"], &["y"], &[]);
    let expected: Vec<f32> = x
        .chunks(25)
        .map(|plane| plane.iter().sum::<f32>() / 25.0)
        .collect();
    run(&global, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });
}

#[test]
fn add_concat_over_many_rows() {
    // 2 * 200 * 200 = 80000 values: more than one row of 65536 in the elementwise dispatch.
    let x = ramp(80000, 0.001);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 2, 200, 200])
        .output("y", &[1, 4, 200, 200]);
    b.node("Add", &["x", "x"], &["s"], &[]);
    b.node("Relu", &["s"], &["r"], &[]);
    b.node("Concat", &["r", "x"], &["y"], &[Attr::Int("axis", 1)]);
    let expected: Vec<f32> = x
        .iter()
        .map(|v| (v * 2.0).max(0.0))
        .chain(x.iter().copied())
        .collect();
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [1, 4, 200, 200]);
        close(actual, &expected);
    });
}

#[test]
fn flatten_gemm_softmax_with_a_free_batch() {
    let (x, w, c) = (ramp(12, 0.05), ramp(3 * 12, 0.02), ramp(3, 0.1));
    let mut b = ModelBuilder::new(13);
    b.input("x", &[-1, 3, 2, 2])
        .output("y", &[-1, 3])
        .output("g", &[-1, 3]);
    b.floats("w", &[3, 12], &w).floats("c", &[3], &c);
    b.node("Flatten", &["x"], &["f"], &[]);
    b.node("Gemm", &["f", "w", "c"], &["g"], &[Attr::Int("transB", 1)]);
    b.node("Softmax", &["g"], &["y"], &[]);
    let logits: Vec<f32> = (0..3)
        .map(|row| c[row] + (0..12).map(|i| x[i] * w[row * 12 + i]).sum::<f32>())
        .collect();
    let sum: f32 = logits.iter().map(|v| v.exp()).sum();
    let expected: Vec<f32> = logits.iter().map(|v| v.exp() / sum).collect();
    run(
        &b,
        || Options::default().shape("x", [1, 3, 2, 2]),
        &x,
        "y",
        |actual, shape| {
            assert_eq!(shape, [1, 3]);
            close(actual, &expected);
        },
    );
    // The Gemm's own result: a softmax hides an error common to all of its inputs.
    run(
        &b,
        || Options::default().shape("x", [1, 3, 2, 2]),
        &x,
        "g",
        |actual, shape| {
            assert_eq!(shape, [1, 3]);
            close(actual, &logits);
        },
    );

    // Without the shape, the error names the input.
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let Err(Error::Value(message)) = Session::new(&device, &model, Options::default()) else {
            panic!()
        };
        assert!(message.contains("\"x\""), "{message}");
    }
}

#[test]
fn records_into_the_callers_list_and_runs_again() {
    let x = ramp(8, 0.5);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 8]).output("y", &[1, 8]);
    b.node("Relu", &["x"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        assert_eq!(session.kernel_labels().len(), 1);
        let input = session.input("x").unwrap();
        assert!(session.input("nope").is_err());
        upload(&device, input.buffer(), &x);
        let mut list = device.create_command_list().unwrap();
        session.record(&mut list).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let expected: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
        close(
            &floats(&device, session.output("y").unwrap().buffer())[..8],
            &expected,
        );

        // The same session with new input.
        let negated: Vec<f32> = x.iter().map(|v| -v).collect();
        upload(&device, input.buffer(), &negated);
        session.run().unwrap();
        let expected: Vec<f32> = negated.iter().map(|v| v.max(0.0)).collect();
        close(
            &floats(&device, session.output("y").unwrap().buffer())[..8],
            &expected,
        );
        clean(&device);
    }
}

#[test]
fn conv_with_a_different_number_on_every_side_and_axis() {
    // 7 output channels (the last group of four holds three) of 19x19: several groups each way.
    let window = Window {
        kernel: [3, 2],
        strides: [1, 2],
        dilations: [2, 1],
        pads: [2, 0, 1, 3],
    };
    let (x, w, c) = (
        ramp(3 * 20 * 35, 0.02),
        ramp(7 * 3 * 3 * 2, 0.01),
        ramp(7, 0.1),
    );
    let (expected, shape) = reference_conv(&x, [3, 20, 35], &w, &c, window, 1);
    assert_eq!(shape, [7, 19, 19]);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 3, 20, 35]).output("y", &[1, 7, 19, 19]);
    b.floats("w", &[7, 3, 3, 2], &w).floats("c", &[7], &c);
    b.node(
        "Conv",
        &["x", "w", "c"],
        &["y"],
        &[
            Attr::Ints("strides", &[1, 2]),
            Attr::Ints("dilations", &[2, 1]),
            Attr::Ints("pads", &[2, 0, 1, 3]),
        ],
    );
    run(&b, Options::default, &x, "y", |actual, out_shape| {
        assert_eq!(out_shape, [1, 7, 19, 19]);
        close(actual, &expected);
    });
}

#[test]
fn grouped_conv_over_several_dispatch_groups() {
    // 3 groups of 2 input and 3 output channels, 17 rows and 11 columns.
    let (x, w, c) = (ramp(6 * 17 * 11, 0.02), ramp(9 * 2 * 9, 0.01), ramp(9, 0.1));
    let (expected, shape) = reference_conv(&x, [6, 17, 11], &w, &c, square(3, 1, 1), 3);
    assert_eq!(shape, [9, 17, 11]);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 6, 17, 11]).output("y", &[1, 9, 17, 11]);
    b.floats("w", &[9, 2, 3, 3], &w).floats("c", &[9], &c);
    b.node(
        "Conv",
        &["x", "w", "c"],
        &["y"],
        &[Attr::Int("group", 3), Attr::Ints("pads", &[1, 1, 1, 1])],
    );
    run(&b, Options::default, &x, "y", |actual, out_shape| {
        assert_eq!(out_shape, [1, 9, 17, 11]);
        close(actual, &expected);
    });
}

#[test]
fn average_pool_with_ceil_mode_and_uneven_pads() {
    // Kernel 3x4, strides 2x3, pads 2 above, 3 left, 1 below and right. On 17x29 the last window
    // of each axis ends one past the padded input.
    let (h, w, top, left, bottom, right) = (17, 29, 2, 3, 1, 1);
    let (oh, ow) = (10, 11);
    assert_eq!(
        ((oh - 1) * 2 + 3, (ow - 1) * 3 + 4),
        (h + top + bottom + 1, w + left + right + 1)
    );
    let x = ramp(2 * h * w, 0.1);
    for include in [0, 1] {
        let mut expected = Vec::new();
        for c in 0..2 {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (mut sum, mut count) = (0.0f32, 0);
                    // Positions in the padded input.
                    for py in oy * 2..oy * 2 + 3 {
                        for px in ox * 3..ox * 3 + 4 {
                            let inside = py >= top && px >= left && py < top + h && px < left + w;
                            if inside {
                                sum += x[(c * h + py - top) * w + px - left];
                            }
                            if inside
                                || (include == 1 && py < top + h + bottom && px < left + w + right)
                            {
                                count += 1;
                            }
                        }
                    }
                    expected.push(sum / count as f32);
                }
            }
        }
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 17, 29]).output("y", &[1, 2, 10, 11]);
        let attrs = [
            Attr::Ints("kernel_shape", &[3, 4]),
            Attr::Ints("strides", &[2, 3]),
            Attr::Ints("pads", &[2, 3, 1, 1]),
            Attr::Int("ceil_mode", 1),
            Attr::Int("count_include_pad", include),
        ];
        b.node("AveragePool", &["x"], &["y"], &attrs);
        run(&b, Options::default, &x, "y", |actual, shape| {
            assert_eq!(shape, [1, 2, 10, 11]);
            close(actual, &expected);
        });
    }
}

#[test]
fn concat_of_different_channel_counts() {
    let parts = [
        ("a", 3, ramp(3 * 9 * 13, 0.01)),
        ("b", 1, ramp(9 * 13, 0.03)),
        ("c", 5, ramp(5 * 9 * 13, -0.02)),
    ];
    let mut b = ModelBuilder::new(12);
    for (name, channels, _) in &parts {
        b.input(name, &[1, *channels, 9, 13]);
    }
    b.output("y", &[1, 9, 9, 13]);
    b.node("Concat", &["a", "b", "c"], &["y"], &[Attr::Int("axis", 1)]);
    let expected: Vec<f32> = parts
        .iter()
        .flat_map(|(_, _, values)| values.iter().copied())
        .collect();
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for (name, _, values) in &parts {
            upload(&device, session.input(name).unwrap().buffer(), values);
        }
        session.run().unwrap();
        let out = session.output("y").unwrap();
        assert_eq!(out.shape(), [1, 9, 9, 13]);
        close(&floats(&device, out.buffer())[..expected.len()], &expected);
        clean(&device);
    }
}

#[test]
fn a_model_that_only_reshapes_has_no_kernels() {
    let x = ramp(12, 0.5);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 3, 2, 2]).output("y", &[1, 12]);
    b.node("Flatten", &["x"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        assert!(session.kernel_labels().is_empty());
        upload(&device, session.input("x").unwrap().buffer(), &x);
        session.run().unwrap();
        let out = session.output("y").unwrap();
        assert_eq!(out.shape(), [1, 12]);
        close(&floats(&device, out.buffer())[..12], &x);
        clean(&device);
    }
}

/// `run` for a model with several inputs, given by name.
fn run_with(
    b: &ModelBuilder,
    inputs: &[(&str, &[f32])],
    output: &str,
    check: impl Fn(&[f32], &[usize]),
) {
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for (name, values) in inputs {
            upload(&device, session.input(name).unwrap().buffer(), values);
        }
        session.run().unwrap();
        let out = session.output(output).unwrap();
        let count: usize = out.shape().iter().product();
        check(&floats(&device, out.buffer())[..count], out.shape());
        clean(&device);
    }
}

type Unary = fn(f32) -> f32;
type Binary = fn(f32, f32) -> f32;

#[test]
fn arithmetic_broadcasts_both_ways() {
    let (x, z) = (ramp(6, 0.1), ramp(8, 0.07));
    let ops: [(&str, Binary); 4] = [
        ("Add", |a, b| a + b),
        ("Sub", |a, b| a - b),
        ("Mul", |a, b| a * b),
        ("Div", |a, b| a / b),
    ];
    for (op, f) in ops {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3, 1])
            .input("z", &[2, 1, 4])
            .output("y", &[2, 3, 4]);
        b.node(op, &["x", "z"], &["y"], &[]);
        let expected: Vec<f32> = (0..24)
            .map(|i| f(x[i / 12 * 3 + i / 4 % 3], z[i / 12 * 4 + i % 4]))
            .collect();
        run_with(&b, &[("x", &x), ("z", &z)], "y", |actual, shape| {
            assert_eq!(shape, [2, 3, 4]);
            close(actual, &expected);
        });
    }
}

#[test]
fn powers_of_negative_numbers() {
    let x = [-2.0, -2.0, -2.0, 0.0, 3.0, 0.0, -2.0];
    let e = [3.0, 2.0, 0.0, 2.0, -1.0, 0.0, -3.0];
    let mut b = ModelBuilder::new(15);
    b.input("x", &[7]).input("e", &[7]).output("y", &[7]);
    b.node("Pow", &["x", "e"], &["y"], &[]);
    run_with(&b, &[("x", &x), ("e", &e)], "y", |actual, _| {
        close(actual, &[-8.0, 4.0, 1.0, 0.0, 1.0 / 3.0, 1.0, -0.125])
    });
    // An integer exponent in a constant: converted to floats and uploaded.
    let mut b = ModelBuilder::new(15);
    b.input("x", &[7])
        .output("y", &[7])
        .ints("three", &[], &[3]);
    b.node("Pow", &["x", "three"], &["y"], &[]);
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &[-8.0, -8.0, -8.0, 0.0, 27.0, 0.0, -8.0])
    });
}

#[test]
fn roots_exponentials_and_the_powers_that_are_steps() {
    let x = [0.01, 0.5, 1.0, 2.0, 9.0];
    let check = |op: &str, constant: Option<f32>, f: Unary| {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[5]).output("y", &[5]);
        match constant {
            Some(value) => {
                b.floats("c", &[], &[value]);
                b.node(op, &["x", "c"], &["y"], &[]);
            }
            None => {
                b.node(op, &["x"], &["y"], &[]);
            }
        }
        let expected: Vec<f32> = x.iter().map(|v| f(*v)).collect();
        run(&b, Options::default, &x, "y", |actual, _| {
            close(actual, &expected)
        });
    };
    check("Sqrt", None, f32::sqrt);
    check("Exp", None, f32::exp);
    check("Pow", Some(0.5), f32::sqrt);
    check("Pow", Some(1.0), |v| v);
}

#[test]
fn erf_log_reciprocal_and_softplus() {
    // Erf changes its polynomial at 1 and is 1 from 4 on. Values from Python's math.erf.
    let x = [-30.0, -1.5, -1.0, -0.3, -0.001, 0.0, 0.9999, 2.5, 5.0];
    let erf = [
        -1.0,
        -0.966_105_1,
        -0.842_700_8,
        -0.328_626_76,
        -0.001_128_378_8,
        0.0,
        0.842_659_3,
        0.999_593,
        1.0,
    ];
    let mut b = ModelBuilder::new(13);
    b.input("x", &[9]).output("y", &[9]);
    b.node("Erf", &["x"], &["y"], &[]);
    run(&b, Options::default, &x, "y", |actual, _| {
        for (a, e) in actual.iter().zip(&erf) {
            assert!((a - e).abs() <= 1e-6, "{a} instead of {e}");
        }
    });
    let ops: [(&str, &[f32], Unary); 3] = [
        ("Log", &[1e-10, 0.5, 1.0, 3.0, 1e6], f32::ln),
        ("Reciprocal", &[-4.0, 0.5, 1e4], |v| 1.0 / v),
        ("Softplus", &[-100.0, -2.0, 0.0, 3.0, 1000.0], |v| {
            v.max(0.0) + (-v.abs()).exp().ln_1p()
        }),
    ];
    // Far below 0 the values are small, and their digits count: Tanh(Softplus(x)) reads them.
    let far = [-3.9f32, -4.1, -10.0, -20.0, -50.0];
    let mut b = ModelBuilder::new(13);
    b.input("x", &[5]).output("y", &[5]);
    b.node("Softplus", &["x"], &["y"], &[]);
    run(&b, Options::default, &far, "y", |actual, _| {
        for (a, v) in actual.iter().zip(&far) {
            let e = v.exp().ln_1p();
            assert!((a - e).abs() <= 2e-5 * e, "{a} instead of {e} at {v}");
        }
    });
    for (op, x, f) in ops {
        let mut b = ModelBuilder::new(13);
        let size = [x.len() as i64];
        b.input("x", &size).output("y", &size);
        b.node(op, &["x"], &["y"], &[]);
        let expected: Vec<f32> = x.iter().map(|v| f(*v)).collect();
        run(&b, Options::default, x, "y", |actual, _| {
            close(actual, &expected)
        });
    }
}

#[test]
fn the_larger_and_the_smaller_of_two() {
    // In the second half, which `row` is broadcast over, each side is the larger somewhere.
    let x = [1.0, -2.0, 3.0, -4.0, 5.0, 3.5];
    let row = [x[0], x[1], x[2]];
    for (op, f) in [("Max", f32::max as fn(f32, f32) -> f32), ("Min", f32::min)] {
        // Both computed and broadcast, and a constant that becomes a bound.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3])
            .output("y", &[2, 3])
            .output("z", &[2, 3]);
        b.ints("from", &[1], &[0]).ints("to", &[1], &[1]);
        b.floats("half", &[], &[0.5]);
        b.node("Slice", &["x", "from", "to"], &["row"], &[]);
        b.node(op, &["row", "x"], &["y"], &[]);
        b.node(op, &["half", "x"], &["z"], &[]);
        let y: Vec<f32> = (0..6).map(|i| f(row[i % 3], x[i])).collect();
        let z: Vec<f32> = x.iter().map(|v| f(*v, 0.5)).collect();
        run(&b, Options::default, &x, "y", |actual, _| close(actual, &y));
        run(&b, Options::default, &x, "z", |actual, _| close(actual, &z));
    }
}

#[test]
fn attention_hides_what_a_mask_says() {
    // The mask of a causal attention: scores above the diagonal are -infinity before a Softmax.
    let x = ramp(2 * 4 * 4, 0.05);
    let mut b = ModelBuilder::new(16);
    b.input("x", &[2, 4, 4])
        .output("y", &[2, 4, 4])
        .output("z", &[2, 4, 4]);
    let hidden: Vec<bool> = (0..16).map(|i| i % 4 > i / 4).collect();
    b.bools("hidden", &[1, 4, 4], &hidden);
    b.floats("low", &[], &[f32::NEG_INFINITY]);
    b.floats("row", &[4], &[1.0, 2.0, 3.0, 4.0]);
    b.node("Where", &["hidden", "low", "x"], &["scores"], &[]);
    b.node("Softmax", &["scores"], &["y"], &[Attr::Int("axis", -1)]);
    b.node("Where", &["hidden", "x", "row"], &["z"], &[]);
    let mut y = vec![0.0; 32];
    for (line, (from, to)) in x.chunks(4).zip(y.chunks_mut(4)).enumerate() {
        let shown = line % 4 + 1;
        let total: f32 = from[..shown].iter().map(|v| v.exp()).sum();
        for i in 0..shown {
            to[i] = from[i].exp() / total;
        }
    }
    let z: Vec<f32> = (0..32)
        .map(|i| {
            if hidden[i % 16] {
                x[i]
            } else {
                (i % 4 + 1) as f32
            }
        })
        .collect();
    run(&b, Options::default, &x, "y", |actual, _| close(actual, &y));
    run(&b, Options::default, &x, "z", |actual, _| close(actual, &z));
}

#[test]
fn activations_far_from_zero() {
    let x = [-1000.0, -20.0, -5.0, -0.4, 0.0, 0.6, 5.0, 90.0, 1000.0];
    let ops: [(&str, Unary); 6] = [
        ("Sigmoid", |v| 1.0 / (1.0 + (-v).exp())),
        ("Tanh", f32::tanh),
        ("HardSigmoid", |v| (0.2 * v + 0.5).clamp(0.0, 1.0)),
        ("HardSwish", |v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0)),
        ("LeakyRelu", |v| if v < 0.0 { 0.01 * v } else { v }),
        ("Elu", |v| if v < 0.0 { v.exp_m1() } else { v }),
    ];
    for (op, f) in ops {
        let mut b = ModelBuilder::new(14);
        b.input("x", &[9]).output("y", &[9]);
        b.node(op, &["x"], &["y"], &[]);
        let expected: Vec<f32> = x.iter().map(|v| f(*v)).collect();
        run(&b, Options::default, &x, "y", |actual, _| {
            assert!(actual.iter().all(|v| v.is_finite()), "{op}: {actual:?}");
            close(actual, &expected)
        });
    }
}

#[test]
fn tanh_keeps_its_digits_near_zero() {
    // Around 0.25 the kernel goes from one form to the other. Browsers' own tanh loses 1e-6.
    let x = [
        -0.5, -0.26, -0.25, -0.24, -0.1, -1e-3, -4.5e-5, -1e-6, 0.0, 1e-6, 4.5e-5, 0.01, 0.2, 0.251,
    ];
    let mut b = ModelBuilder::new(14);
    b.input("x", &[14]).output("y", &[14]);
    b.node("Tanh", &["x"], &["y"], &[]);
    run(&b, Options::default, &x, "y", |actual, _| {
        for (x, y) in x.iter().zip(actual) {
            let expected = x.tanh();
            assert!(
                (y - expected).abs() <= 2e-6 * expected.abs(),
                "tanh({x}) is {y} instead of {expected}"
            );
        }
    });
}

#[test]
fn elu_keeps_its_digits_near_zero() {
    // Around -0.25 the kernel goes from one form to the other.
    let x = [
        -3.0, -0.5, -0.26, -0.25, -0.24, -0.1, -1e-3, -4.5e-5, -1e-6, 0.0, 1e-6, 0.2, 7.0,
    ];
    for alpha in [1.0, 0.3] {
        let mut b = ModelBuilder::new(17);
        b.input("x", &[13]).output("y", &[13]);
        b.node("Elu", &["x"], &["y"], &[Attr::Float("alpha", alpha)]);
        run(&b, Options::default, &x, "y", |actual, _| {
            for (x, y) in x.iter().zip(actual) {
                let expected = if *x < 0.0 { alpha * x.exp_m1() } else { *x };
                assert!(
                    (y - expected).abs() <= 2e-6 * expected.abs(),
                    "elu({x}) is {y} instead of {expected}"
                );
            }
        });
    }
}

#[test]
fn constants_are_read_as_operands() {
    let x = ramp(12, 0.1);
    let c = ramp(3, 0.3);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 2, 3]).output("y", &[2, 3, 3]);
    b.floats("c", &[3], &c)
        .floats("row", &[2, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    b.node("Mul", &["x", "c"], &["m"], &[]);
    // Two readers of one constant, and a Concat on an inner axis.
    b.node("Sub", &["row", "c"], &["r"], &[]);
    b.node("Concat", &["m", "r"], &["y"], &[Attr::Int("axis", 1)]);
    let mut expected = Vec::new();
    for n in 0..2 {
        expected.extend((0..6).map(|i| x[n * 6 + i] * c[i % 3]));
        expected.extend((0..3).map(|i| (n * 3 + i + 1) as f32 - c[i]));
    }
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [2, 3, 3]);
        close(actual, &expected);
    });
}

#[test]
fn a_scalar_constant_on_either_side() {
    let x = [-4.0, -1.0, 0.5, 2.0, 9.0];
    let cases: [(&str, bool, Unary); 4] = [
        ("Sub", false, |v| v - 2.0),
        ("Sub", true, |v| 2.0 - v),
        ("Div", true, |v| 2.0 / v),
        ("Pow", false, |v| v * v),
    ];
    for (op, reversed, f) in cases {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[5])
            .output("y", &[5])
            .floats("two", &[], &[2.0]);
        let inputs = if reversed { ["two", "x"] } else { ["x", "two"] };
        b.node(op, &inputs, &["y"], &[]);
        let expected: Vec<f32> = x.iter().map(|v| f(*v)).collect();
        run(&b, Options::default, &x, "y", |actual, _| {
            close(actual, &expected)
        });
    }
    // A literal zero as divisor still compiles. What it gives is not checked: WGSL and the
    // drivers below do not promise an infinity.
    let mut b = ModelBuilder::new(13);
    b.input("x", &[5])
        .output("y", &[5])
        .floats("zero", &[], &[0.0]);
    b.node("Div", &["x", "zero"], &["y"], &[]);
    run(&b, Options::default, &x, "y", |_, _| {});
}

#[test]
fn steps_after_a_conv_run_in_its_kernel() {
    let x = ramp(25, 0.1);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 1, 5, 5]).output("y", &[1, 6, 5, 5]);
    b.floats("w", &[6, 1, 1, 1], &[1.0, -1.0, 0.5, 2.0, -0.5, 4.0])
        .floats("one", &[], &[1.0]);
    b.node("Conv", &["x", "w"], &["c"], &[]);
    b.node("Sub", &["one", "c"], &["s"], &[]);
    b.node("Tanh", &["s"], &["t"], &[]);
    b.node("LeakyRelu", &["t"], &["l"], &[Attr::Float("alpha", 0.5)]);
    b.node("Sigmoid", &["l"], &["y"], &[]);
    let expected: Vec<f32> = [1.0, -1.0, 0.5, 2.0, -0.5, 4.0]
        .iter()
        .flat_map(|w| {
            x.iter().map(move |v| {
                let t = (1.0 - w * v).tanh();
                let l = if t < 0.0 { 0.5 * t } else { t };
                1.0 / (1.0 + (-l).exp())
            })
        })
        .collect();
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });
}

/// The values of a [2, 3, 4, 5] input at the coordinates `at` gives for each output's.
fn picked(x: &[f32], shape: [usize; 4], at: impl Fn([usize; 4]) -> [usize; 4]) -> Vec<f32> {
    let [n, c, h, w] = shape;
    (0..n * c * h * w)
        .map(|i| {
            let [a, b, c_, d] = at([i / (c * h * w), i / (h * w) % c, i / w % h, i % w]);
            x[((a * 3 + b) * 4 + c_) * 5 + d]
        })
        .collect()
}

#[test]
fn transpose_slice_split_expand() {
    let x = ramp(2 * 3 * 4 * 5, 0.1);
    let check = |b: &ModelBuilder, shape: [usize; 4], expected: Vec<f32>| {
        run(b, Options::default, &x, "y", |actual, out_shape| {
            assert_eq!(out_shape, shape);
            close(actual, &expected);
        });
    };
    let model = || {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3, 4, 5]).output("y", &[-1, -1, -1, -1]);
        b
    };

    let mut b = model();
    b.node(
        "Transpose",
        &["x"],
        &["y"],
        &[Attr::Ints("perm", &[2, 0, 3, 1])],
    );
    let shape = [4, 2, 5, 3];
    check(&b, shape, picked(&x, shape, |[a, b, c, d]| [b, d, a, c]));

    let mut b = model();
    b.ints("s", &[2], &[-1, 0])
        .ints("e", &[2], &[i64::MIN, i64::MAX])
        .ints("a", &[2], &[1, 3])
        .ints("p", &[2], &[-1, 2]);
    b.node("Slice", &["x", "s", "e", "a", "p"], &["y"], &[]);
    let shape = [2, 3, 4, 3];
    check(
        &b,
        shape,
        picked(&x, shape, |[a, b, c, d]| [a, 2 - b, c, 2 * d]),
    );

    let mut b = model();
    b.ints("sizes", &[2], &[1, 2]);
    b.node(
        "Split",
        &["x", "sizes"],
        &["first", "y"],
        &[Attr::Int("axis", 1)],
    );
    let shape = [2, 2, 4, 5];
    check(
        &b,
        shape,
        picked(&x, shape, |[a, b, c, d]| [a, b + 1, c, d]),
    );

    let z = ramp(3, 0.3);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[3, 1])
        .output("y", &[2, 3, 4])
        .ints("t", &[3], &[2, 3, 4]);
    b.node("Expand", &["x", "t"], &["y"], &[]);
    let expected: Vec<f32> = (0..24).map(|i| z[i / 4 % 3]).collect();
    run(&b, Options::default, &z, "y", |actual, shape| {
        assert_eq!(shape, [2, 3, 4]);
        close(actual, &expected);
    });
}

#[test]
fn gather_of_a_computed_tensor() {
    let x = ramp(2 * 5 * 3, 0.1);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 5, 3])
        .output("y", &[2, 3])
        .output("z", &[2, 2, 3]);
    b.ints("i", &[], &[-2]).ints("j", &[2], &[4, 1]);
    b.node("Gather", &["x", "i"], &["y"], &[Attr::Int("axis", 1)]);
    b.node("Gather", &["x", "j"], &["z"], &[Attr::Int("axis", 1)]);
    let rows = |rows: &[usize]| -> Vec<f32> {
        (0..2)
            .flat_map(|n| rows.iter().map(move |r| (n * 5 + r) * 3))
            .flat_map(|first| x[first..first + 3].to_vec())
            .collect()
    };
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &rows(&[3]))
    });
    run(&b, Options::default, &x, "z", |actual, _| {
        close(actual, &rows(&[4, 1]))
    });
}

#[test]
fn an_if_runs_the_branch_it_takes() {
    let x = ramp(6, 0.1);
    let added: Vec<f32> = (0..6).map(|i| x[i] + [10.0, 20.0, 30.0][i % 3]).collect();
    // Each value twice less the one after it.
    let convolved = [0, 1, 3, 4].map(|i| 2.0 * x[i] - x[i + 1]);
    for (taken, shape, computed) in [
        (true, [1, 2, 3], &added[..]),
        (false, [1, 2, 2], &convolved[..]),
    ] {
        let mut then_branch = ModelBuilder::new(13);
        then_branch
            .output("computed", &[1, 2, 3])
            .output("passed", &[1, 2, 3]);
        then_branch.floats("k", &[3], &[10.0, 20.0, 30.0]);
        then_branch.node("Add", &["x", "k"], &["computed"], &[]);
        then_branch.node("Identity", &["x"], &["passed"], &[]);
        let mut else_branch = ModelBuilder::new(13);
        else_branch
            .output("computed", &[1, 2, 2])
            .output("passed", &[1, 2, 3]);
        // One for each of the two channels, in a group of its own.
        else_branch.floats("w", &[2, 1, 2], &[2.0, -1.0, 2.0, -1.0]);
        let group = [Attr::Int("group", 2)];
        else_branch.node("Conv", &["x", "w"], &["computed"], &group);
        else_branch.node("Identity", &["x"], &["passed"], &[]);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2, 3])
            .output("y", &shape.map(|d| d as i64))
            .output("z", &[1, 2, 3]);
        b.bools("c", &[], &[taken]);
        let branches = [
            Attr::Graph("then_branch", &then_branch),
            Attr::Graph("else_branch", &else_branch),
        ];
        b.node("If", &["c"], &["y", "z"], &branches);
        run(&b, Options::default, &x, "y", |actual, found| {
            assert_eq!(found, shape);
            close(actual, computed);
        });
        run(&b, Options::default, &x, "z", |actual, found| {
            assert_eq!(found, [1, 2, 3]);
            close(actual, &x);
        });
    }
}

/// The operator of this name would be run in its place.
#[test]
fn a_session_refuses_functions() {
    let mut body = ModelBuilder::new(17);
    body.node("Sub", &["a", "a"], &["b"], &[]);
    let calls = |name: &str, domain: &str| {
        let mut b = ModelBuilder::new(17);
        b.function("", name, &["a"], &["b"], &[], &body);
        b.input("x", &[1, 2]).output("y", &[1, 2]);
        b.node_in(domain, "Relu", &["x"], &["y"], &[]);
        b
    };
    let mut branch = ModelBuilder::new(17);
    branch.node("Relu", &["x"], &["t"], &[]);
    branch.output("t", &[1, 2]);
    let mut inside = ModelBuilder::new(17);
    inside.function("ai.onnx", "Relu", &["a"], &["b"], &[], &body);
    inside.bools("yes", &[], &[true]);
    inside.input("x", &[1, 2]).output("y", &[1, 2]);
    let graphs = [
        Attr::Graph("then_branch", &branch),
        Attr::Graph("else_branch", &branch),
    ];
    inside.node("If", &["yes"], &["y"], &graphs);
    let refused = [
        (calls("Relu", ""), "\"Relu_y\""),
        (calls("Relu", "ai.onnx"), "\"Relu_y\""),
        (inside, "\"Relu_t\""),
    ];
    for device in devices() {
        for (b, node) in &refused {
            let model = Model::load(&b.build()).unwrap();
            let error = Session::new(&device, &model, Options::default()).err();
            let error = error.expect("the model has its own Relu");
            assert!(matches!(error, Error::Unsupported(_)), "{error}");
            let what = error.to_string();
            assert!(what.contains(node) && what.contains("(Relu)"), "{what}");
            assert!(what.contains("function of the model"), "{what}");
        }
        clean(&device);
    }
    // Only functions have overloads: this is not the operator.
    let mut b = ModelBuilder::new(17);
    b.input("x", &[1, 2]).output("y", &[1, 2]);
    b.call("", "Relu", "b", &["x"], &["y"]);
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let error = Session::new(&device, &model, Options::default()).err();
        let what = error.expect("no function has the overload").to_string();
        let wanted = "not supported: Relu:b (opset 17; nodes Relu_y)";
        assert!(what.contains(wanted), "{what}");
    }
    // One that no node calls changes nothing.
    let unused = calls("Other", "");
    run(&unused, Options::default, &[-1.0, 2.0], "y", |y, _| {
        assert_eq!(y, [0.0, 2.0]);
    });
}

#[test]
fn pads_of_every_mode() {
    let x = ramp(2 * 3 * 4, 0.1);
    for mode in ["constant", "edge", "reflect"] {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3, 4]).output("y", &[2, 6, 9]);
        b.ints("p", &[6], &[0, 2, 3, 0, 1, 2])
            .floats("v", &[], &[-7.5]);
        let inputs = if mode == "constant" {
            &["x", "p", "v"][..]
        } else {
            &["x", "p"]
        };
        b.node("Pad", inputs, &["y"], &[Attr::Str("mode", mode)]);
        // The row and column of x that each of the output's reads; constant reads those of
        // edge inside x.
        let (rows, columns): ([usize; 6], [usize; 9]) = match mode {
            "reflect" => ([2, 1, 0, 1, 2, 1], [3, 2, 1, 0, 1, 2, 3, 2, 1]),
            _ => ([0, 0, 0, 1, 2, 2], [0, 0, 0, 0, 1, 2, 3, 3, 3]),
        };
        let y: Vec<f32> = (0..2 * 6 * 9)
            .map(|i| {
                let (c, h, w) = (i / 54, i / 9 % 6, i % 9);
                let inside = (2..5).contains(&h) && (3..7).contains(&w);
                if mode == "constant" && !inside {
                    -7.5
                } else {
                    x[(c * 3 + rows[h]) * 4 + columns[w]]
                }
            })
            .collect();
        run(&b, Options::default, &x, "y", |actual, shape| {
            assert_eq!(shape, [2, 6, 9]);
            close(actual, &y);
        });
    }
}

#[test]
fn concat_on_the_last_axis() {
    let parts = [
        ("a", 1, ramp(6, 0.1)),
        ("b", 4, ramp(24, 0.03)),
        ("c", 2, ramp(12, -0.2)),
    ];
    let mut b = ModelBuilder::new(13);
    for (name, size, _) in &parts {
        b.input(name, &[2, 3, *size]);
    }
    b.output("y", &[2, 3, 7]);
    b.node("Concat", &["a", "b", "c"], &["y"], &[Attr::Int("axis", -1)]);
    let mut expected = Vec::new();
    for row in 0..6 {
        for (_, size, values) in &parts {
            let size = *size as usize;
            expected.extend_from_slice(&values[row * size..(row + 1) * size]);
        }
    }
    let inputs: Vec<(&str, &[f32])> = parts.iter().map(|(n, _, v)| (*n, &v[..])).collect();
    run_with(&b, &inputs, "y", |actual, shape| {
        assert_eq!(shape, [2, 3, 7]);
        close(actual, &expected);
    });
}

#[test]
fn concat_with_parts_of_no_elements() {
    let x = ramp(6, 0.1);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 3]).output("y", &[2, 4]);
    b.floats("none", &[2, 0], &[])
        .floats("c", &[2, 1], &[7.0, 8.0]);
    let inputs = ["none", "x", "none", "c"];
    b.node("Concat", &inputs, &["y"], &[Attr::Int("axis", 1)]);
    let expected = [x[0], x[1], x[2], 7.0, x[3], x[4], x[5], 8.0];
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [2, 4]);
        close(actual, &expected);
    });
}

#[test]
fn views_and_identities_of_constants() {
    // The input only makes the model one: `y` and `s` are computed from the constant when the
    // model is built, each into a buffer of its own.
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1]).output("y", &[3, 2]).output("s", &[2, 3]);
    b.floats("c", &[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    b.node("Squeeze", &["c"], &["s"], &[]);
    b.node("Transpose", &["s"], &["y"], &[]);
    run(&b, Options::default, &[0.0], "y", |actual, shape| {
        assert_eq!(shape, [3, 2]);
        close(actual, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    });
    run(&b, Options::default, &[0.0], "s", |actual, shape| {
        assert_eq!(shape, [2, 3]);
        close(actual, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    });
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[test]
fn silu_after_a_conv() {
    let (x, w, c) = (
        ramp(3 * 7 * 7, 0.02),
        ramp(6 * 3 * 3 * 3, 0.01),
        ramp(6, 0.1),
    );
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 3, 7, 7]).output("y", &[1, 6, 7, 7]);
    b.floats("w", &[6, 3, 3, 3], &w).floats("c", &[6], &c);
    b.node(
        "Conv",
        &["x", "w", "c"],
        &["r"],
        &[Attr::Ints("pads", &[1, 1, 1, 1])],
    );
    b.node("Sigmoid", &["r"], &["s"], &[]);
    b.node("Mul", &["r", "s"], &["y"], &[]);
    let (expected, _) = reference_conv(&x, [3, 7, 7], &w, &c, square(3, 1, 1), 1);
    let expected: Vec<f32> = expected.into_iter().map(silu).collect();
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        assert_eq!(session.kernel_labels().len(), 1);
    }
}

#[test]
fn products_with_sigmoids_that_are_and_are_not_silu() {
    let x = [-6.0, -0.5, 0.75, 3.0];
    let k = [2.0, -1.0, 0.25, -3.0];
    let two_rows = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 4])
        .floats("k", &[1, 4], &k)
        .floats("z", &[2, 4], &two_rows);
    for (name, rows) in [
        ("plain", 1),
        ("s", 1),
        ("shared", 1),
        ("squared", 1),
        ("constant", 1),
        ("other", 2),
        ("hard", 1),
    ] {
        b.output(name, &[rows, 4]);
    }
    b.node("Sigmoid", &["x"], &["p"], &[]);
    b.node("Mul", &["p", "x"], &["plain"], &[]);
    b.node("Sigmoid", &["x"], &["s"], &[]);
    b.node("Mul", &["x", "s"], &["shared"], &[]);
    b.node("Sigmoid", &["x"], &["q"], &[]);
    b.node("Mul", &["q", "q"], &["squared"], &[]);
    // x * sigmoid(x) of a constant, then added to the input so that it is read on the device.
    b.node("Sigmoid", &["k"], &["ks"], &[]);
    b.node("Mul", &["k", "ks"], &["kk"], &[]);
    b.node("Add", &["kk", "x"], &["constant"], &[]);
    // The other operand is not what the sigmoid read, and broadcasts it.
    b.node("Sigmoid", &["x"], &["o"], &[]);
    b.node("Mul", &["z", "o"], &["other"], &[]);
    // HardSwish written out.
    b.node(
        "HardSigmoid",
        &["x"],
        &["h"],
        &[Attr::Float("alpha", 1.0 / 6.0)],
    );
    b.node("Mul", &["x", "h"], &["hard"], &[]);
    let of_x = |f: &dyn Fn(usize) -> f32| (0..4).map(f).collect::<Vec<f32>>();
    let cases = [
        ("plain", of_x(&|i| silu(x[i]))),
        ("s", of_x(&|i| sigmoid(x[i]))),
        ("shared", of_x(&|i| silu(x[i]))),
        ("squared", of_x(&|i| sigmoid(x[i]) * sigmoid(x[i]))),
        ("constant", of_x(&|i| silu(k[i]) + x[i])),
        (
            "other",
            (0..8).map(|i| two_rows[i] * sigmoid(x[i % 4])).collect(),
        ),
        ("hard", of_x(&|i| x[i] * (x[i] / 6.0 + 0.5).clamp(0.0, 1.0))),
    ];
    for (output, expected) in cases {
        run(&b, Options::default, &x, output, |actual, _| {
            close(actual, &expected)
        });
    }
}

#[test]
fn a_product_with_the_sigmoid_of_another_input_is_not_silu() {
    let (x, z) = ([-6.0f32, -0.5, 0.75, 3.0], [2.0f32, -1.0, 0.25, -3.0]);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 4])
        .input("z", &[1, 4])
        .output("y", &[1, 4]);
    b.node("Sigmoid", &["z"], &["s"], &[]);
    b.node("Mul", &["x", "s"], &["y"], &[]);
    let expected: Vec<f32> = (0..4).map(|i| x[i] / (1.0 + (-z[i]).exp())).collect();
    run_with(&b, &[("x", &x), ("z", &z)], "y", |actual, _| {
        close(actual, &expected)
    });
}

#[test]
fn a_conv_output_read_by_a_silu_and_by_the_caller() {
    let x = ramp(16, 0.1);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 1, 4, 4])
        .output("c", &[1, 1, 4, 4])
        .output("y", &[1, 1, 4, 4]);
    b.floats("w", &[1, 1, 1, 1], &[2.0]);
    b.node("Conv", &["x", "w"], &["c"], &[]);
    b.node("Sigmoid", &["c"], &["s"], &[]);
    b.node("Mul", &["c", "s"], &["y"], &[]);
    let conv: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
    run(&b, Options::default, &x, "c", |actual, _| {
        close(actual, &conv)
    });
    let expected: Vec<f32> = conv.iter().map(|v| silu(*v)).collect();
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });
}

/// The definition: every input value adds the kernel, scaled, to the output.
fn reference_transposed(
    x: &[f32],
    [c, h, w]: [usize; 3],
    weights: &[f32],
    out_channels: usize,
    window: Window,
    group: usize,
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    let Window {
        kernel: [kh, kw],
        strides: [sh, sw],
        dilations: [dh, dw],
        pads: [top, left, ..],
    } = window;
    let (per_group, out_per_group) = (c / group, out_channels / group);
    let mut y = vec![0.0; out_channels * oh * ow];
    for ic in 0..c {
        for oc in 0..out_per_group {
            for (iy, ix, ky, kx) in (0..h * w * kh * kw)
                .map(|i| (i / (w * kh * kw), i / (kh * kw) % w, i / kw % kh, i % kw))
            {
                let (oy, ox) = (
                    (iy * sh + ky * dh).wrapping_sub(top),
                    (ix * sw + kx * dw).wrapping_sub(left),
                );
                if oy < oh && ox < ow {
                    let channel = ic / per_group * out_per_group + oc;
                    y[(channel * oh + oy) * ow + ox] += x[(ic * h + iy) * w + ix]
                        * weights[((ic * out_per_group + oc) * kh + ky) * kw + kx];
                }
            }
        }
    }
    y
}

fn add_bias(y: &mut [f32], bias: &[f32]) {
    let plane = y.len() / bias.len();
    for (channel, values) in y.chunks_mut(plane).enumerate() {
        values.iter_mut().for_each(|v| *v += bias[channel]);
    }
}

#[test]
fn transposed_convolutions() {
    // (window, output padding, output channels, group, rows and columns of the output)
    let cases = [
        (
            Window {
                kernel: [2, 2],
                strides: [2, 2],
                dilations: [1, 1],
                pads: [0; 4],
            },
            [0, 0],
            6,
            1,
            [18, 22],
        ),
        (
            Window {
                kernel: [3, 4],
                strides: [2, 3],
                dilations: [2, 1],
                pads: [1, 0, 2, 1],
            },
            [1, 2],
            6,
            1,
            [19, 35],
        ),
        (
            Window {
                kernel: [3, 2],
                strides: [1, 2],
                dilations: [1, 2],
                pads: [0, 1, 1, 0],
            },
            [0, 1],
            6,
            2,
            [10, 23],
        ),
    ];
    for (window, output_padding, out_channels, group, size) in cases {
        let [kh, kw] = window.kernel;
        let in_channels = if group == 1 { 8 } else { 4 };
        let x = ramp(in_channels * 9 * 11, 0.02);
        let w = ramp(in_channels * out_channels / group * kh * kw, 0.01);
        let c = ramp(out_channels, 0.1);
        let weight_dims = [in_channels, out_channels / group, kh, kw].map(|d| d as i64);
        let ints = |numbers: &[usize]| numbers.iter().map(|n| *n as i64).collect::<Vec<_>>();
        let (strides, dilations, pads, padding) = (
            ints(&window.strides),
            ints(&window.dilations),
            ints(&window.pads),
            ints(&output_padding),
        );
        let out_dims = [1, out_channels, size[0], size[1]];
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, in_channels as i64, 9, 11])
            .output("y", &out_dims.map(|d| d as i64));
        b.floats("w", &weight_dims, &w)
            .floats("c", &[out_channels as i64], &c);
        b.node(
            "ConvTranspose",
            &["x", "w", "c"],
            &["y"],
            &[
                Attr::Int("group", group as i64),
                Attr::Ints("strides", &strides),
                Attr::Ints("dilations", &dilations),
                Attr::Ints("pads", &pads),
                Attr::Ints("output_padding", &padding),
            ],
        );
        let shape = [in_channels, 9, 11];
        let mut expected = reference_transposed(&x, shape, &w, out_channels, window, group, size);
        add_bias(&mut expected, &c);
        run(&b, Options::default, &x, "y", |actual, out_shape| {
            assert_eq!(out_shape, out_dims);
            close(actual, &expected);
        });
    }
}

#[test]
fn output_that_no_input_reaches_is_the_bias() {
    // A kernel of 2 and a stride of 3 end two rows and one column before the output does.
    let (x, w) = (ramp(5 * 3 * 4, 0.02), ramp(5 * 2 * 2 * 2, 0.01));
    let c = [1.5, -2.5];
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 5, 3, 4]).output("y", &[1, 2, 10, 12]);
    b.floats("w", &[5, 2, 2, 2], &w).floats("c", &[2], &c);
    b.node(
        "ConvTranspose",
        &["x", "w", "c"],
        &["y"],
        &[
            Attr::Ints("strides", &[3, 3]),
            Attr::Ints("output_padding", &[2, 1]),
        ],
    );
    let window = Window {
        kernel: [2, 2],
        strides: [3, 3],
        dilations: [1, 1],
        pads: [0; 4],
    };
    let mut expected = reference_transposed(&x, [5, 3, 4], &w, 2, window, 1, [10, 12]);
    add_bias(&mut expected, &c);
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &expected);
        for (channel, plane) in actual.chunks(120).enumerate() {
            for (at, value) in plane.iter().enumerate() {
                if at / 12 >= 8 || at % 12 == 11 {
                    assert_eq!(*value, c[channel], "value {at} of channel {channel}");
                }
            }
        }
    });
}

#[test]
fn batch_normalization_and_silu_after_a_transposed_conv() {
    // More output channels than inputs, and other numbers for each; then with two groups.
    for (group, in_channels) in [(1, 3), (2, 4)] {
        let (x, w) = (
            ramp(in_channels * 4 * 5, 0.02),
            ramp(in_channels * 6 / group * 2 * 2, 0.01),
        );
        let c = ramp(6, 0.1);
        let scale = [0.5, 1.0, 1.5, 2.0, -0.5, -1.0];
        let beta = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        let mean = [-0.3, 0.2, -0.1, 0.4, -0.5, 0.6];
        let variance = [0.25, 0.5, 1.0, 2.0, 4.0, 0.75];
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, in_channels as i64, 4, 5])
            .output("y", &[1, 6, 8, 10]);
        b.floats("w", &[in_channels as i64, 6 / group as i64, 2, 2], &w)
            .floats("c", &[6], &c);
        for (name, values) in [
            ("scale", scale),
            ("beta", beta),
            ("mean", mean),
            ("variance", variance),
        ] {
            b.floats(name, &[6], &values);
        }
        b.node(
            "ConvTranspose",
            &["x", "w", "c"],
            &["t"],
            &[
                Attr::Int("group", group as i64),
                Attr::Ints("strides", &[2, 2]),
            ],
        );
        b.node(
            "BatchNormalization",
            &["t", "scale", "beta", "mean", "variance"],
            &["n"],
            &[],
        );
        b.node("Sigmoid", &["n"], &["s"], &[]);
        b.node("Mul", &["n", "s"], &["y"], &[]);
        let window = Window {
            kernel: [2, 2],
            strides: [2, 2],
            dilations: [1, 1],
            pads: [0; 4],
        };
        let mut expected =
            reference_transposed(&x, [in_channels, 4, 5], &w, 6, window, group, [8, 10]);
        add_bias(&mut expected, &c);
        for (at, v) in expected.iter_mut().enumerate() {
            let k = at / 80;
            *v = silu((*v - mean[k]) * scale[k] / (variance[k] + 1e-5).sqrt() + beta[k]);
        }
        run(&b, Options::default, &x, "y", |actual, _| {
            close(actual, &expected)
        });
    }
}

/// The product of an `[m, k]` matrix and a `[k, n]` one.
fn reference_matmul(a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) -> Vec<f32> {
    (0..m * n)
        .map(|at| (0..k).map(|i| a[at / n * k + i] * b[i * n + at % n]).sum())
        .collect()
}

#[test]
fn matmul_of_a_batch() {
    let (x, z) = (ramp(2 * 3 * 4, 0.02), ramp(2 * 4 * 5, 0.03));
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 1, 3, 4])
        .input("z", &[2, 4, 5])
        .output("y", &[2, 2, 3, 5]);
    b.node("MatMul", &["x", "z"], &["y"], &[]);
    // The batch of the left one's 1 is that of the right one.
    let mut expected = Vec::new();
    for a in x.chunks(12) {
        for c in z.chunks(20) {
            expected.extend(reference_matmul(a, c, [3, 4, 5]));
        }
    }
    run_with(&b, &[("x", &x), ("z", &z)], "y", |actual, shape| {
        assert_eq!(shape, [2, 2, 3, 5]);
        close(actual, &expected);
    });
}

#[test]
fn matmul_by_a_constant() {
    let x = ramp(2 * 3 * 4, 0.02);
    let (right, left) = (ramp(4 * 5, 0.03), ramp(3, 0.04));
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 3, 4])
        .output("y", &[2, 3, 5])
        .output("v", &[2, 4]);
    b.floats("w", &[4, 5], &right).floats("u", &[3], &left);
    b.node("MatMul", &["x", "w"], &["y"], &[]);
    // A vector on the left is a row, and the output has no dimension for it.
    b.node("MatMul", &["u", "x"], &["v"], &[]);
    let of = |f: &dyn Fn(&[f32]) -> Vec<f32>| x.chunks(12).flat_map(f).collect::<Vec<_>>();
    let expected = of(&|a| reference_matmul(a, &right, [3, 4, 5]));
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [2, 3, 5]);
        close(actual, &expected);
    });
    let expected = of(&|a| reference_matmul(&left, a, [1, 3, 4]));
    run(&b, Options::default, &x, "v", |actual, shape| {
        assert_eq!(shape, [2, 4]);
        close(actual, &expected);
    });
}

/// The softmax of each line: the values from `first`, `stride` apart, `count` of them.
fn reference_softmax(x: &[f32], count: usize, stride: usize) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    for block in (0..x.len()).step_by(count * stride) {
        for first in block..block + stride {
            let line = (0..count).map(|k| first + k * stride);
            let top = line.clone().fold(f32::MIN, |top, at| top.max(x[at]));
            let sum: f32 = line.clone().map(|at| (x[at] - top).exp()).sum();
            line.for_each(|at| y[at] = (x[at] - top).exp() / sum);
        }
    }
    y
}

#[test]
fn softmax_on_an_inner_axis() {
    // 280 lines, five groups. Values from -300 to 300: exp of most of them is no float.
    let wide = ramp(2 * 16 * 4 * 35, 6.0);
    // And values close enough to each other that every one of a line counts.
    for x in [wide, ramp(2 * 16 * 4 * 35, 0.05)] {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 16, 4, 35]).output("y", &[2, 16, 4, 35]);
        b.node("Softmax", &["x"], &["y"], &[Attr::Int("axis", 1)]);
        // Two blocks of 140 lines, whose values are 140 apart.
        let expected = reference_softmax(&x, 16, 140);
        run(&b, Options::default, &x, "y", |actual, _| {
            close(actual, &expected)
        });
    }
}

#[test]
fn softmax_before_opset_13() {
    let x = ramp(2 * 3 * 4, 0.05);
    let mut b = ModelBuilder::new(11);
    b.input("x", &[2, 3, 4]).output("y", &[2, 3, 4]);
    b.node("Softmax", &["x"], &["y"], &[]);
    // Axis 1, and all after it: two lines of 12.
    let expected = reference_softmax(&x, 12, 1);
    run(&b, Options::default, &x, "y", |actual, _| {
        close(actual, &expected)
    });
}

#[test]
fn mean_over_two_separate_axes() {
    let x = ramp(2 * 3 * 4 * 5, 0.1);
    let mut expected = vec![0.0; 2 * 4];
    for (at, v) in x.iter().enumerate() {
        expected[at / 60 * 4 + at / 5 % 4] += v / 15.0;
    }
    let mut attribute = ModelBuilder::new(13);
    attribute
        .input("x", &[2, 3, 4, 5])
        .output("y", &[2, 1, 4, 1]);
    attribute.node("ReduceMean", &["x"], &["y"], &[Attr::Ints("axes", &[1, 3])]);
    let mut input = ModelBuilder::new(18);
    input.input("x", &[2, 3, 4, 5]).output("y", &[2, 4]);
    input.ints("a", &[2], &[-1, 1]);
    input.node(
        "ReduceMean",
        &["x", "a"],
        &["y"],
        &[Attr::Int("keepdims", 0)],
    );
    for (b, dims) in [(attribute, &[2, 1, 4, 1][..]), (input, &[2, 4])] {
        run(&b, Options::default, &x, "y", |actual, shape| {
            assert_eq!(shape, dims);
            close(actual, &expected);
        });
    }
}

#[test]
fn the_largest_value_and_the_length() {
    // All below zero: a maximum that starts from 0 would stay there.
    let x: Vec<f32> = ramp(2 * 3 * 4 * 5, 0.1).iter().map(|v| v - 7.0).collect();
    type Fold = fn(f32, f32) -> f32;
    let ops: [(&str, f32, Fold, Unary); 2] = [
        ("ReduceMax", f32::MIN, f32::max, |v| v),
        ("ReduceL2", 0.0, |sum, v| sum + v * v, f32::sqrt),
    ];
    for (op, start, fold, finish) in ops {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3, 4, 5])
            .output("y", &[2, 4])
            .output("z", &[]);
        let dropped = Attr::Int("keepdims", 0);
        b.node(op, &["x"], &["y"], &[Attr::Ints("axes", &[1, 3]), dropped]);
        b.node(op, &["x"], &["z"], &[Attr::Int("keepdims", 0)]);
        let mut y = vec![start; 8];
        for (at, v) in x.iter().enumerate() {
            let to = &mut y[at / 60 * 4 + at / 5 % 4];
            *to = fold(*to, *v);
        }
        let y: Vec<f32> = y.into_iter().map(finish).collect();
        let z = [finish(x.iter().fold(start, |a, v| fold(a, *v)))];
        run(&b, Options::default, &x, "y", |actual, _| close(actual, &y));
        run(&b, Options::default, &x, "z", |actual, shape| {
            assert_eq!(shape, [0usize; 0]);
            close(actual, &z);
        });
    }
}

#[test]
fn gemm_of_a_batch() {
    let (x, w, c) = (ramp(3 * 5, 0.05), ramp(70 * 5, 0.02), ramp(70, 0.1));
    let mut b = ModelBuilder::new(13);
    b.input("x", &[3, 5]).output("y", &[3, 70]);
    b.floats("w", &[70, 5], &w).floats("c", &[1, 70], &c);
    b.node("Gemm", &["x", "w", "c"], &["y"], &[Attr::Int("transB", 1)]);
    let expected: Vec<f32> = (0..3 * 70)
        .map(|at| {
            let (row, column) = (at / 70, at % 70);
            c[column]
                + (0..5)
                    .map(|i| x[row * 5 + i] * w[column * 5 + i])
                    .sum::<f32>()
        })
        .collect();
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [3, 70]);
        close(actual, &expected);
    });
}

#[test]
fn matmul_with_a_vector_on_either_side() {
    let (x, right, left) = (ramp(2 * 3 * 4, 0.02), ramp(4, 0.03), ramp(3, 0.04));
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 3, 4])
        .input("r", &[4])
        .input("l", &[3])
        .output("y", &[2, 3])
        .output("v", &[2, 4]);
    b.node("MatMul", &["x", "r"], &["y"], &[]);
    b.node("MatMul", &["l", "x"], &["v"], &[]);
    let of = |f: &dyn Fn(&[f32]) -> Vec<f32>| x.chunks(12).flat_map(f).collect::<Vec<_>>();
    let inputs: [(&str, &[f32]); 3] = [("x", &x), ("r", &right), ("l", &left)];
    let expected = of(&|a| reference_matmul(a, &right, [3, 4, 1]));
    run_with(&b, &inputs, "y", |actual, shape| {
        assert_eq!(shape, [2, 3]);
        close(actual, &expected);
    });
    let expected = of(&|a| reference_matmul(&left, a, [1, 3, 4]));
    run_with(&b, &inputs, "v", |actual, shape| {
        assert_eq!(shape, [2, 4]);
        close(actual, &expected);
    });
}

#[test]
fn matmul_over_several_rows_of_the_dispatch() {
    // 80000 values, more than the 65536 of one row; each operand has its own two matrices.
    let (x, z) = (ramp(2 * 200 * 3, 0.02), ramp(2 * 3 * 200, 0.03));
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 200, 3])
        .input("z", &[2, 3, 200])
        .output("y", &[2, 200, 200]);
    b.node("MatMul", &["x", "z"], &["y"], &[]);
    let expected: Vec<f32> = x
        .chunks(600)
        .zip(z.chunks(600))
        .flat_map(|(a, c)| reference_matmul(a, c, [200, 3, 200]))
        .collect();
    run_with(&b, &[("x", &x), ("z", &z)], "y", |actual, shape| {
        assert_eq!(shape, [2, 200, 200]);
        close(actual, &expected);
    });
}

/// A running f32 sum of this many 0.1 is off by one part in a hundred.
const PLANE: usize = 1024 * 1024;

#[test]
fn a_global_average_of_a_large_plane_keeps_its_precision() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 1, 1024, 1024]).output("y", &[1, 1, 1, 1]);
    b.node("GlobalAveragePool", &["x"], &["y"], &[]);
    run(&b, Options::default, &vec![0.1; PLANE], "y", |actual, _| {
        close(actual, &[0.1])
    });
}

#[test]
fn a_mean_of_a_large_plane_keeps_its_precision() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 1, 1024, 1024]).output("y", &[1, 1, 1, 1]);
    b.node("ReduceMean", &["x"], &["y"], &[Attr::Ints("axes", &[2, 3])]);
    run(&b, Options::default, &vec![0.1; PLANE], "y", |actual, _| {
        close(actual, &[0.1])
    });
}

#[test]
fn a_softmax_of_a_long_line_keeps_its_precision() {
    // One value of weight 1 and 299999 of weight 0.1 or so.
    const LINE: usize = 300_000;
    let small = 0.1f32.ln();
    let mut x = vec![small; LINE];
    x[0] = 0.0;
    let weight = f64::from(small).exp();
    let top = 1.0 / (1.0 + (LINE - 1) as f64 * weight);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, LINE as i64])
        .output("y", &[1, LINE as i64]);
    b.node("Softmax", &["x"], &["y"], &[]);
    // Compared times the length, where the values are about 10 and 1: `close` is absolute below 1.
    let mut expected = vec![(top * weight * LINE as f64) as f32; LINE];
    expected[0] = (top * LINE as f64) as f32;
    run(&b, Options::default, &x, "y", |actual, _| {
        let scaled: Vec<f32> = actual.iter().map(|v| v * LINE as f32).collect();
        close(&scaled, &expected);
    });
}

#[test]
fn resize_nearest_doubles() {
    let x = ramp(3 * 5 * 7, 0.02);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 3, 5, 7]).output("y", &[1, 3, 10, 14]);
    b.floats("r", &[0], &[])
        .floats("s", &[4], &[1.0, 1.0, 2.0, 2.0]);
    b.node(
        "Resize",
        &["x", "r", "s"],
        &["y"],
        &[
            Attr::Str("coordinate_transformation_mode", "asymmetric"),
            Attr::Str("nearest_mode", "floor"),
        ],
    );
    let expected: Vec<f32> = (0..3 * 10 * 14)
        .map(|at| {
            let (c, row, column) = (at / 140, at / 14 % 10, at % 14);
            x[(c * 5 + row / 2) * 7 + column / 2]
        })
        .collect();
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [1, 3, 10, 14]);
        close(actual, &expected);
    });
}

#[test]
fn resize_linear() {
    let x = ramp(2 * 4 * 5, 0.05);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 2, 4, 5]).output("y", &[1, 2, 7, 9]);
    b.ints("z", &[4], &[1, 2, 7, 9]);
    b.node(
        "Resize",
        &["x", "", "", "z"],
        &["y"],
        &[Attr::Str("mode", "linear")],
    );
    // Where a position of the output is in the input: the one before it and how far it is to
    // the next, with half pixels and the edges repeated.
    let at = |position: usize, input: usize, output: usize| {
        let scale = output as f32 / input as f32;
        let at = ((position as f32 + 0.5) / scale - 0.5).clamp(0.0, (input - 1) as f32);
        (at as usize, (at as usize + 1).min(input - 1), at.fract())
    };
    let expected: Vec<f32> = (0..2 * 7 * 9)
        .map(|index| {
            let (c, row, column) = (index / 63, index / 9 % 7, index % 9);
            let ((y0, y1, ky), (x0, x1, kx)) = (at(row, 4, 7), at(column, 5, 9));
            let value = |y: usize, x_: usize| x[(c * 4 + y) * 5 + x_];
            let line = |y| value(y, x0) * (1.0 - kx) + value(y, x1) * kx;
            line(y0) * (1.0 - ky) + line(y1) * ky
        })
        .collect();
    run(&b, Options::default, &x, "y", |actual, shape| {
        assert_eq!(shape, [1, 2, 7, 9]);
        close(actual, &expected);
    });
}

#[test]
fn an_average_pool_of_a_large_window_keeps_its_precision() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 1, 1024, 1024]).output("y", &[1, 1, 1, 1]);
    b.node(
        "AveragePool",
        &["x"],
        &["y"],
        &[Attr::Ints("kernel_shape", &[1024, 1024])],
    );
    run(&b, Options::default, &vec![0.1; PLANE], "y", |actual, _| {
        close(actual, &[0.1])
    });
}

#[test]
fn tensors_that_share_buffers_do_not_mix() {
    // Every step is the Sigmoid of the one before less the one two steps back, so that values of
    // different lives take turns in the buffers. Two runs: the second starts with what the first
    // left.
    const STEPS: usize = 12;
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 2, 5, 7]).output("y", &[1, 2, 5, 7]);
    let name = |step: usize| match step {
        0 => "x".to_string(),
        STEPS => "y".to_string(),
        _ => format!("v{step}"),
    };
    for step in 1..=STEPS {
        let (one, two) = (name(step - 1), name(step.saturating_sub(2)));
        b.node("Sigmoid", &[&one], &[&format!("s{step}")], &[]);
        b.node("Sub", &[&format!("s{step}"), &two], &[&name(step)], &[]);
    }
    let expected = |x: &[f32]| {
        let mut values = vec![x.to_vec()];
        for step in 1..=STEPS {
            let two = &values[step.saturating_sub(2)];
            let next = values[step - 1].iter().zip(two);
            values.push(
                next.map(|(v, two)| 1.0 / (1.0 + (-v).exp()) - two)
                    .collect(),
            );
        }
        values.pop().unwrap()
    };
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for scale in [0.1, -0.3] {
            let x = ramp(70, scale);
            upload(&device, session.input("x").unwrap().buffer(), &x);
            session.run().unwrap();
            let y = floats(&device, session.output("y").unwrap().buffer());
            close(&y[..70], &expected(&x));
        }
        clean(&device);
    }
}

#[test]
fn values_of_different_sizes_do_not_mix_in_shared_buffers() {
    // Every step halves the Sigmoid of the value before, restores its size and subtracts the
    // value two steps back, so that large and small values take turns in the buffers. The second
    // run is submitted while the first may still be running.
    const STEPS: usize = 6;
    let weights = ramp(2 * 2 * 4, 0.02);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 2, 8, 8]).output("y", &[1, 2, 8, 8]);
    b.floats("w", &[2, 2, 2, 2], &weights);
    let name = |step: usize| match step {
        0 => "x".to_string(),
        STEPS => "y".to_string(),
        _ => format!("v{step}"),
    };
    let halve = [
        Attr::Ints("kernel_shape", &[2, 2]),
        Attr::Ints("strides", &[2, 2]),
    ];
    let double = [Attr::Ints("strides", &[2, 2])];
    for step in 1..=STEPS {
        let (one, two) = (name(step - 1), name(step.saturating_sub(2)));
        let [s, p, u] = ["s", "p", "u"].map(|kind| format!("{kind}{step}"));
        b.node("Sigmoid", &[&one], &[&s], &[]);
        b.node("AveragePool", &[&s], &[&p], &halve);
        b.node("ConvTranspose", &[&p, "w"], &[&u], &double);
        b.node("Sub", &[&u, &two], &[&name(step)], &[]);
    }
    let expected = |x: &[f32]| {
        let mut values = vec![x.to_vec()];
        for step in 1..=STEPS {
            let s: Vec<f32> = (values[step - 1].iter())
                .map(|v| 1.0 / (1.0 + (-v).exp()))
                .collect();
            // The average pool, as a convolution of each channel by quarters.
            let window = square(2, 2, 0);
            let (p, _) = reference_conv(&s, [2, 8, 8], &[0.25; 8], &[0.0; 2], window, 2);
            let u = reference_transposed(&p, [2, 4, 4], &weights, 2, window, 1, [8, 8]);
            let two = &values[step.saturating_sub(2)];
            values.push(u.iter().zip(two).map(|(u, two)| u - two).collect());
        }
        values.pop().unwrap()
    };
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for scale in [0.02, -0.03] {
            let x = ramp(128, scale);
            upload(&device, session.input("x").unwrap().buffer(), &x);
            let first = session.run_submit().unwrap();
            let second = session.run_submit().unwrap();
            second.wait().unwrap();
            first.wait().unwrap();
            let y = floats(&device, session.output("y").unwrap().buffer());
            close(&y[..128], &expected(&x));
        }
        clean(&device);
    }
}

#[test]
fn convs_over_every_number_of_channels_left_over() {
    // A 1x1 Conv and a Gemm read four values a turn: 1 to 9 channels leave 0 to 3 of them over.
    for channels in 1..=9usize {
        let x = ramp(channels * 5 * 6, 0.02);
        let weights = ramp(5 * channels, 0.01);
        let bias = ramp(5, 0.1);
        let mut b = ModelBuilder::new(12);
        let dims = [5, channels as i64, 1, 1];
        b.input("x", &[1, channels as i64, 5, 6])
            .output("y", &[1, 5, 5, 6]);
        b.floats("w", &dims, &weights).floats("c", &[5], &bias);
        b.node("Conv", &["x", "w", "c"], &["y"], &[]);
        let window = square(1, 1, 0);
        let (expected, _) = reference_conv(&x, [channels, 5, 6], &weights, &bias, window, 1);
        run(&b, Options::default, &x, "y", |y, _| close(y, &expected));

        let x = ramp(channels, 0.02);
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, channels as i64]).output("y", &[1, 5]);
        b.floats("w", &dims[..2], &weights).floats("c", &[5], &bias);
        b.node("Gemm", &["x", "w", "c"], &["y"], &[Attr::Int("transB", 1)]);
        let expected: Vec<f32> = (weights.chunks(channels).zip(&bias))
            .map(|(row, bias)| row.iter().zip(&x).fold(*bias, |sum, (w, x)| sum + w * x))
            .collect();
        run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
    }
}

#[test]
fn a_point_conv_with_pads() {
    // The bounds check and four channels a turn together; 6 channels leave 2 over.
    let window = Window {
        kernel: [1; 2],
        strides: [1; 2],
        dilations: [1; 2],
        pads: [1, 2, 3, 0],
    };
    let x = ramp(6 * 5 * 6, 0.02);
    let weights = ramp(5 * 6, 0.01);
    let bias = ramp(5, 0.1);
    let mut b = ModelBuilder::new(12);
    b.input("x", &[1, 6, 5, 6]).output("y", &[1, 5, 9, 8]);
    b.floats("w", &[5, 6, 1, 1], &weights)
        .floats("c", &[5], &bias);
    let pads = [Attr::Ints("pads", &[1, 2, 3, 0])];
    b.node("Conv", &["x", "w", "c"], &["y"], &pads);
    let (expected, _) = reference_conv(&x, [6, 5, 6], &weights, &bias, window, 1);
    run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
}

#[test]
fn a_kernel_too_large_to_write_out() {
    let pad9 = square(9, 1, 4);
    let x = ramp(4 * 10 * 11, 0.02);
    for group in [1usize, 4] {
        let per_group = 4 / group;
        let weights = ramp(4 * per_group * 81, 0.01);
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4, 10, 11]).output("y", &[1, 4, 10, 11]);
        b.floats("w", &[4, per_group as i64, 9, 9], &weights);
        let attrs = [
            Attr::Int("group", group as i64),
            Attr::Ints("pads", &[4, 4, 4, 4]),
        ];
        b.node("Conv", &["x", "w"], &["y"], &attrs);
        let (expected, _) = reference_conv(&x, [4, 10, 11], &weights, &[0.0; 4], pad9, group);
        run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
    }
}

/// The values of an input or an output, in the type its tensor says.
#[derive(Debug, Clone, PartialEq)]
enum Values {
    F(Vec<f32>),
    I(Vec<i32>),
}
use Values::{F, I};

/// Runs a model whose inputs are of either type, and compares the outputs: integers exactly.
#[track_caller]
fn run_typed(b: &ModelBuilder, inputs: &[(&str, Values)], outputs: &[(&str, &[usize], Values)]) {
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for (name, values) in inputs {
            let tensor = session.input(name).unwrap();
            let (data, element) = match values {
                F(values) => (bytes(values), ElementType::Float32),
                I(values) => (
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ElementType::Int32,
                ),
            };
            assert_eq!(tensor.element_type(), element, "{name}");
            upload_bytes(&device, tensor.buffer(), &data);
        }
        session.run().unwrap();
        for (name, shape, expected) in outputs {
            let tensor = session.output(name).unwrap();
            assert_eq!(tensor.shape(), *shape, "{name}");
            let mut words = words_of(&device, tensor.buffer());
            words.truncate(shape.iter().product());
            match expected {
                F(expected) => {
                    assert_eq!(tensor.element_type(), ElementType::Float32, "{name}");
                    let actual: Vec<f32> = words.into_iter().map(f32::from_le_bytes).collect();
                    close(&actual, expected);
                }
                I(expected) => {
                    assert_eq!(tensor.element_type(), ElementType::Int32, "{name}");
                    let actual: Vec<i32> = words.into_iter().map(i32::from_le_bytes).collect();
                    assert_eq!(&actual, expected, "{name}");
                }
            }
        }
        clean(&device);
    }
}

type Integers = fn(i32, i32) -> i32;

#[test]
fn arithmetic_of_integers() {
    let x = vec![7, -7, 7, -7, i32::MAX, 0];
    let ops: [(&str, Integers); 6] = [
        ("Add", i32::wrapping_add),
        ("Sub", i32::wrapping_sub),
        ("Mul", i32::wrapping_mul),
        ("Div", |a, b| a / b),
        ("Max", i32::max),
        ("Min", i32::min),
    ];
    for (op, f) in ops {
        let mut b = ModelBuilder::new(13);
        b.input_of("x", 7, Some(&[3, 2]))
            .input_of("z", 7, Some(&[2]))
            .output_of("y", 7, None)
            .output_of("c", 7, None);
        b.ints("three", &[], &[3]);
        b.node(op, &["x", "z"], &["y"], &[]);
        b.node(op, &["three", "z"], &["c"], &[]);
        let y = (0..6).map(|i| f(x[i], [2, -3][i % 2])).collect();
        let c = vec![f(3, 2), f(3, -3)];
        run_typed(
            &b,
            &[("x", I(x.clone())), ("z", I(vec![2, -3]))],
            &[("y", &[3, 2], I(y)), ("c", &[2], I(c))],
        );
    }
}

#[test]
fn views_joins_and_choices_of_integers() {
    let mut b = ModelBuilder::new(13);
    b.input_of("x", 6, Some(&[2, 3]));
    for name in ["turned", "joined", "chosen", "same"] {
        b.output_of(name, 6, None);
    }
    b.output_of("shape", 7, None);
    // Not a float: as one, its bits are a signalling NaN, which a copy of floats could change.
    let odd = 0x7f80_0001;
    b.raw(
        "c",
        &[1, 3],
        6,
        &[10i32, 20, odd].map(i32::to_le_bytes).concat(),
    );
    b.bools("mask", &[3], &[true, false, false]);
    b.node("Transpose", &["x"], &["turned"], &[]);
    b.node("Concat", &["x", "c"], &["joined"], &[Attr::Int("axis", 0)]);
    b.node("Where", &["mask", "x", "c"], &["chosen"], &[]);
    b.node("Identity", &["x"], &["same"], &[]);
    b.node("Shape", &["x"], &["shape"], &[]);
    run_typed(
        &b,
        &[("x", I(vec![1, 2, odd, -4, 5, 6]))],
        &[
            ("turned", &[3, 2], I(vec![1, -4, 2, 5, odd, 6])),
            ("joined", &[3, 3], I(vec![1, 2, odd, -4, 5, 6, 10, 20, odd])),
            ("chosen", &[2, 3], I(vec![1, 20, odd, -4, 20, odd])),
            ("same", &[2, 3], I(vec![1, 2, odd, -4, 5, 6])),
            ("shape", &[2], I(vec![2, 3])),
        ],
    );
}

#[test]
fn casts_between_floats_and_integers() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[7])
        .input_of("i", 7, Some(&[3]))
        .output_of("down", 7, None)
        .output("up", &[3])
        .output("steps", &[3]);
    b.floats("half", &[], &[0.5]);
    b.node("Cast", &["x"], &["down"], &[Attr::Int("to", 7)]);
    b.node("Cast", &["i"], &["up"], &[Attr::Int("to", 1)]);
    b.node("Mul", &["up", "half"], &["steps"], &[]);
    run_typed(
        &b,
        &[
            ("x", F(vec![1.9, -1.9, 0.0, -0.5, 1e6, 3e9, -3e9])),
            ("i", I(vec![3, -5, 1 << 24])),
        ],
        &[
            (
                "down",
                &[7],
                I(vec![1, -1, 0, 0, 1_000_000, 2_147_483_520, i32::MIN]),
            ),
            ("up", &[3], F(vec![3.0, -5.0, 16_777_216.0])),
            ("steps", &[3], F(vec![1.5, -2.5, 8_388_608.0])),
        ],
    );
}

#[test]
fn remainders_of_every_sign() {
    // The last three: divisors of zero give the dividend back, and the one quotient that overflows.
    let x = vec![7, -7, 7, -7, 6, 65536, 7, -7, i32::MIN];
    let z = vec![3, 3, -3, -3, -3, 65536, 0, 0, -1];
    let mut b = ModelBuilder::new(13);
    b.input_of("x", 7, Some(&[9]))
        .input_of("z", 7, Some(&[9]))
        .input("f", &[4])
        .output_of("floor", 7, None)
        .output_of("trunc", 7, None)
        .output("float", &[4])
        .output("round", &[4]);
    b.floats("g", &[4], &[3.0, 3.0, -3.0, -2.5]);
    b.node("Mod", &["x", "z"], &["floor"], &[]);
    b.node("Mod", &["x", "z"], &["trunc"], &[Attr::Int("fmod", 1)]);
    b.node("Mod", &["f", "g"], &["float"], &[Attr::Int("fmod", 1)]);
    b.node("Mod", &["f", "g"], &["round"], &[]);
    run_typed(
        &b,
        &[
            ("x", I(x)),
            ("z", I(z)),
            ("f", F(vec![7.5, -7.5, 7.5, -6.0])),
        ],
        &[
            ("floor", &[9], I(vec![1, 2, -2, -1, 0, 0, 7, -7, 0])),
            ("trunc", &[9], I(vec![1, -1, 1, -1, 0, 0, 7, -7, 0])),
            ("float", &[4], F(vec![1.5, -1.5, 1.5, -1.0])),
            ("round", &[4], F(vec![1.5, 1.5, -1.5, -1.0])),
        ],
    );
}

/// Against Rust's `%`, which is exact. No subnormal numbers: a GPU may flush them.
#[test]
fn remainders_of_floats_are_exact() {
    let inf = f32::INFINITY;
    let pairs: [(f32, f32); 21] = [
        (5.0, 0.1),
        (-5.0, 0.1),
        (5.0, -0.1),
        (-5.0, -0.1),
        (1e8, 3.0),
        (3e38, 1e-3),
        (-3e38, 7e-3),
        (1e30, 3e-30),
        (49.0, 49.0),
        (-49.0, 49.0),
        (123.0, 41.0),
        (1000.0, 7.0),
        (16777215.0, 10.0),
        (1.0, 3.0),
        (3.0, 1.0),
        (0.0, 3.0),
        (-0.0, -3.0),
        (7.0, inf),
        (-7.0, inf),
        (7.0, -inf),
        (-7.0, -inf),
    ];
    let mut b = ModelBuilder::new(13);
    b.input("a", &[21])
        .input("b", &[21])
        .output("trunc", &[21])
        .output("floor", &[21]);
    b.node("Mod", &["a", "b"], &["trunc"], &[Attr::Int("fmod", 1)]);
    b.node("Mod", &["a", "b"], &["floor"], &[]);
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        let (x, y): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        upload(&device, session.input("a").unwrap().buffer(), &x);
        upload(&device, session.input("b").unwrap().buffer(), &y);
        session.run().unwrap();
        for (name, floor) in [("trunc", false), ("floor", true)] {
            let actual = floats(&device, session.output(name).unwrap().buffer());
            for (&(a, b), actual) in pairs.iter().zip(actual) {
                let mut expected = a % b;
                if floor && expected != 0.0 && (expected < 0.0) != (b < 0.0) {
                    expected += b;
                }
                assert_eq!(actual, expected, "{name} of {a} and {b}");
            }
        }
        clean(&device);
    }
}

#[test]
fn gather_by_indices_of_the_caller() {
    let x = ramp(2 * 5 * 3, 0.1);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[2, 5, 3])
        .input_of("i", 7, Some(&[2, 2]))
        .input_of("s", 7, Some(&[]))
        .output("inner", &[2, 2, 2, 3])
        .output("last", &[2, 5, 2, 2])
        .output("table", &[2, 2, 2])
        .output("uneven", &[2, 3, 3])
        .output_of("whole", 7, None)
        .output("one", &[2, 3]);
    b.floats("t", &[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    b.ints("j", &[3], &[4, 0, -4])
        .ints("n", &[3], &[10, 20, 30]);
    b.node("Gather", &["x", "i"], &["inner"], &[Attr::Int("axis", 1)]);
    b.node("Gather", &["x", "i"], &["last"], &[Attr::Int("axis", -1)]);
    b.node("Gather", &["t", "i"], &["table"], &[]);
    b.node("Gather", &["x", "j"], &["uneven"], &[Attr::Int("axis", 1)]);
    b.node("Gather", &["n", "i"], &["whole"], &[]);
    b.node("Gather", &["x", "s"], &["one"], &[Attr::Int("axis", 1)]);
    let i = [2, 0, -1, 1i32];
    // Where an index of an axis of `size` is.
    let at = |k: usize, size: i32| i[k].rem_euclid(size) as usize;
    let inner = (0..2 * 4 * 3).map(|o| x[(o / 12 * 5 + at(o / 3 % 4, 5)) * 3 + o % 3]);
    let last = (0..10 * 4).map(|o| x[o / 4 * 3 + at(o % 4, 3)]);
    let table = (0..4 * 2).map(|o| (at(o / 2, 4) * 2 + o % 2) as f32);
    let uneven = (0..2 * 3 * 3).map(|o| x[(o / 9 * 5 + [4, 0, 1][o / 3 % 3]) * 3 + o % 3]);
    let whole = (0..4).map(|o| [10, 20, 30][at(o, 3)]);
    // Of the scalar index -2, the row 3 of 5.
    let one = (0..2 * 3).map(|o| x[(o / 3 * 5 + 3) * 3 + o % 3]);
    run_typed(
        &b,
        &[
            ("x", F(x.clone())),
            ("i", I(i.to_vec())),
            ("s", I(vec![-2])),
        ],
        &[
            ("inner", &[2, 2, 2, 3], F(inner.collect())),
            ("last", &[2, 5, 2, 2], F(last.collect())),
            ("table", &[2, 2, 2], F(table.collect())),
            ("uneven", &[2, 3, 3], F(uneven.collect())),
            ("whole", &[2, 2], I(whole.collect())),
            ("one", &[2, 3], F(one.collect())),
        ],
    );
}

#[test]
fn an_index_out_of_range_reads_the_nearest_slice() {
    let mut b = ModelBuilder::new(13);
    b.input_of("i", 7, Some(&[6])).output("y", &[6]);
    b.floats("t", &[3], &[1.0, 2.0, 3.0]);
    b.node("Gather", &["t", "i"], &["y"], &[]);
    run_typed(
        &b,
        &[("i", I(vec![3, -4, i32::MAX, i32::MIN, 2, -3]))],
        &[("y", &[6], F(vec![3.0, 1.0, 3.0, 1.0, 3.0, 1.0]))],
    );
}

#[test]
fn a_counter_that_picks_a_row_and_goes_round() {
    // The state of a model that runs step by step: a table is read at the step, which is then
    // increased and wraps.
    let mut b = ModelBuilder::new(13);
    b.input_of("step", 7, Some(&[1]))
        .output("y", &[1, 2])
        .output_of("next", 7, Some(&[1]));
    b.floats("t", &[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    b.ints("one", &[], &[1]).ints("four", &[], &[4]);
    b.node("Gather", &["t", "step"], &["y"], &[]);
    b.node("Add", &["step", "one"], &["more"], &[]);
    b.node("Mod", &["more", "four"], &["next"], &[]);
    for step in 0..4 {
        let row = vec![step as f32 * 2.0, step as f32 * 2.0 + 1.0];
        run_typed(
            &b,
            &[("step", I(vec![step]))],
            &[
                ("y", &[1, 2], F(row)),
                ("next", &[1], I(vec![(step + 1) % 4])),
            ],
        );
    }
}

/// An Einsum as its definition has it: `letters` with their sizes, those of the output first; the
/// value of each input at a point.
fn reference_einsum(sizes: &[usize], kept: usize, value: impl Fn(&[usize]) -> f32) -> Vec<f32> {
    let count = |sizes: &[usize]| sizes.iter().product::<usize>();
    let mut out = vec![0.0; count(&sizes[..kept])];
    let inner = count(&sizes[kept..]);
    for point in 0..count(sizes) {
        let (mut at, mut rest) = (vec![0; sizes.len()], point);
        for axis in (0..sizes.len()).rev() {
            at[axis] = rest % sizes[axis];
            rest /= sizes[axis];
        }
        out[point / inner] += value(&at);
    }
    out
}

#[test]
fn einsum_of_attention() {
    let (n, t, s, h, d) = (2, 3, 4, 2, 5);
    let (q, k) = (ramp(n * t * h * d, 0.02), ramp(n * s * h * d, 0.03));
    let weights = ramp(n * h * t * s, 0.01);
    let shape = |sizes: [usize; 4]| sizes.map(|size| size as i64);
    let mut b = ModelBuilder::new(13);
    b.input("q", &shape([n, t, h, d]))
        .input("k", &shape([n, s, h, d]))
        .input("w", &shape([n, h, t, s]))
        .output("scores", &shape([n, h, t, s]))
        .output("mixed", &shape([n, t, h, d]));
    let equation = |text| [Attr::Str("equation", text)];
    b.node(
        "Einsum",
        &["q", "k"],
        &["scores"],
        &equation("bthd,bshd->bhts"),
    );
    b.node(
        "Einsum",
        &["w", "k"],
        &["mixed"],
        &equation("bhts, bshd -> bthd"),
    );
    let scores = reference_einsum(&[n, h, t, s, d], 4, |at| {
        let [b, i, y, x, c] = *at else { panic!() };
        q[((b * t + y) * h + i) * d + c] * k[((b * s + x) * h + i) * d + c]
    });
    let mixed = reference_einsum(&[n, t, h, d, s], 4, |at| {
        let [b, y, i, c, x] = *at else { panic!() };
        weights[((b * h + i) * t + y) * s + x] * k[((b * s + x) * h + i) * d + c]
    });
    run_typed(
        &b,
        &[
            ("q", F(q.clone())),
            ("k", F(k.clone())),
            ("w", F(weights.clone())),
        ],
        &[
            ("scores", &[n, h, t, s], F(scores)),
            ("mixed", &[n, t, h, d], F(mixed)),
        ],
    );
}

/// A running sum of this many values grows far above them and drops their low digits.
#[test]
fn einsum_of_very_many_values() {
    let x: Vec<f32> = (0..1024 * 1024u64)
        .map(|i| 0.10 + 0.06 * (i * 7919 % 1000) as f32 / 1000.0)
        .collect();
    let exact: f64 = x.iter().map(|v| f64::from(*v)).sum();
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1024, 1024]).output("y", &[-1]);
    b.node("Einsum", &["x"], &["y"], &[Attr::Str("equation", "ij->")]);
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        upload_bytes(&device, session.input("x").unwrap().buffer(), &bytes(&x));
        session.run().unwrap();
        let words = words_of(&device, session.output("y").unwrap().buffer());
        let sum = f64::from(f32::from_le_bytes(words[0]));
        assert!((sum - exact).abs() <= 1e-5 * exact, "{sum} for {exact}");
        clean(&device);
    }
}

#[test]
fn einsum_of_one_input_and_of_a_constant() {
    let x = ramp(3 * 3, 0.1);
    let mut b = ModelBuilder::new(13);
    b.input("x", &[3, 3]);
    for name in ["turned", "diagonal", "trace", "total", "outer"] {
        b.output(name, &[-1]);
    }
    // Dimensions of ... that broadcast: [5, 1] and [4].
    let (e, f) = (ramp(5 * 2 * 3, 0.01), ramp(4 * 3, 0.07));
    b.input("e", &[5, 1, 2, 3])
        .input("f", &[4, 3])
        .output("batched", &[-1]);
    b.floats("c", &[2], &[2.0, -1.0]);
    let equation = |text| [Attr::Str("equation", text)];
    b.node("Einsum", &["x"], &["turned"], &equation("ij->ji"));
    b.node("Einsum", &["x"], &["diagonal"], &equation("ii->i"));
    b.node("Einsum", &["x"], &["trace"], &equation("ii"));
    b.node("Einsum", &["x"], &["total"], &equation("ij->"));
    b.node("Einsum", &["c", "x"], &["outer"], &equation("k,ij->ki"));
    b.node(
        "Einsum",
        &["e", "f"],
        &["batched"],
        &equation("...ij,...j->...i"),
    );
    let batched = (0..5 * 4 * 2).map(|o| {
        let (b, r, i) = (o / 8, o / 2 % 4, o % 2);
        (0..3)
            .map(|j| e[(b * 2 + i) * 3 + j] * f[r * 3 + j])
            .sum::<f32>()
    });
    let row = |i: usize| x[i * 3..i * 3 + 3].iter().sum::<f32>();
    let outer = (0..6).map(|o| [2.0, -1.0][o / 3] * row(o % 3));
    let turned = (0..9).map(|o| x[o % 3 * 3 + o / 3]);
    let trace = x[0] + x[4] + x[8];
    run_typed(
        &b,
        &[
            ("x", F(x.clone())),
            ("e", F(e.clone())),
            ("f", F(f.clone())),
        ],
        &[
            ("turned", &[3, 3], F(turned.collect())),
            ("diagonal", &[3], F(vec![x[0], x[4], x[8]])),
            ("trace", &[], F(vec![trace])),
            ("total", &[], F(vec![x.iter().sum()])),
            ("outer", &[2, 3], F(outer.collect())),
            ("batched", &[5, 4, 2], F(batched.collect())),
        ],
    );
}

/// An operator, the shape of an image, that of its weights if it has any, and its attributes.
type OfImages<'a> = (&'a str, &'a [i64], &'a [i64], Vec<Attr<'a>>);

/// Every image of a batch gives what it gives alone.
#[test]
fn convolutions_and_pools_of_a_batch() {
    const BATCH: usize = 3;
    let pads = || Attr::Ints("pads", &[1, 1, 1, 1]);
    let strides = || Attr::Ints("strides", &[2, 2]);
    let kernel = || Attr::Ints("kernel_shape", &[3, 3]);
    let group = |n| Attr::Int("group", n);
    // The outputs of a Conv are computed four at a time: 6 and 5 leave some over. A
    // BatchNormalization here follows a Conv of these weights, and is folded into it.
    let cases: [OfImages; 18] = [
        ("Conv", &[4, 9, 7], &[6, 4, 3, 3], vec![pads(), strides()]),
        ("Conv", &[4, 9, 7], &[5, 4, 1, 1], vec![]),
        ("Conv", &[4, 9, 9], &[8, 4, 8, 8], vec![]),
        ("Conv", &[4, 9, 7], &[4, 1, 3, 3], vec![pads(), group(4)]),
        ("Conv", &[4, 9, 7], &[6, 2, 3, 3], vec![group(2)]),
        ("Conv", &[4, 9, 9], &[6, 2, 8, 8], vec![group(2)]),
        ("Conv", &[4, 90], &[6, 4, 3], vec![]),
        ("Conv", &[4, 90], &[4, 1, 3], vec![group(4)]),
        (
            "Conv",
            &[4, 90],
            &[6, 2, 3],
            vec![group(2), Attr::Ints("pads", &[2, 0])],
        ),
        ("ConvTranspose", &[4, 5, 6], &[4, 6, 3, 3], vec![strides()]),
        ("ConvTranspose", &[4, 5, 6], &[4, 3, 3, 3], vec![group(2)]),
        ("ConvTranspose", &[4, 40], &[4, 5, 3], vec![]),
        (
            "ConvTranspose",
            &[4, 40],
            &[4, 3, 3],
            vec![group(2), Attr::Ints("pads", &[0, 2])],
        ),
        (
            "BatchNormalization",
            &[4, 9, 7],
            &[6, 4, 3, 3],
            vec![pads()],
        ),
        (
            "MaxPool",
            &[5, 9, 7],
            &[],
            vec![kernel(), pads(), strides()],
        ),
        ("AveragePool", &[5, 9, 7], &[], vec![kernel(), pads()]),
        // The last window of each axis hangs past the padded input.
        (
            "AveragePool",
            &[5, 8, 6],
            &[],
            vec![
                kernel(),
                pads(),
                strides(),
                Attr::Int("ceil_mode", 1),
                Attr::Int("count_include_pad", 1),
            ],
        ),
        ("GlobalAveragePool", &[70, 4, 3], &[], vec![]),
    ];
    for (op, image, weights, attrs) in cases {
        let normalized = op == "BatchNormalization";
        let first = if normalized { "Conv" } else { op };
        let groups = attrs.iter().find_map(|attr| match attr {
            Attr::Int("group", n) => Some(*n),
            _ => None,
        });
        let model = |batch: usize| {
            let shape = [&[batch as i64], image].concat();
            let free = vec![-1; shape.len()];
            let mut b = ModelBuilder::new(13);
            b.input("x", &shape).output("y", &free);
            let mut inputs = vec!["x"];
            if !weights.is_empty() {
                let count = weights.iter().product::<i64>() as usize;
                b.floats("w", weights, &ramp(count, 0.01));
                // The output channels: the second size of a ConvTranspose's weights is a group's.
                let made = match first {
                    "Conv" => weights[0],
                    _ => weights[1] * groups.unwrap_or(1),
                };
                b.floats("c", &[made], &ramp(made as usize, 0.1));
                inputs.extend(["w", "c"]);
            }
            let made = if normalized { "n" } else { "r" };
            b.node(first, &inputs, &[made], &attrs);
            if normalized {
                let channels = weights[0];
                let values = |from: f32| {
                    ramp(channels as usize, 0.01)
                        .iter()
                        .map(|v| v + from)
                        .collect::<Vec<_>>()
                };
                for (name, from) in [("scale", 1.0), ("shift", 0.0), ("mean", 0.0), ("var", 2.0)] {
                    b.floats(name, &[channels], &values(from));
                }
                let inputs = ["n", "scale", "shift", "mean", "var"];
                b.node(op, &inputs, &["r"], &[]);
            }
            b.node("Relu", &["r"], &["y"], &[]);
            Model::load(&b.build()).unwrap()
        };
        let size = image.iter().product::<i64>() as usize;
        let x = ramp(BATCH * size, 0.02);
        for device in devices() {
            let given = |batch: usize, x: &[f32]| {
                let session = Session::new(&device, &model(batch), Options::default()).unwrap();
                if normalized {
                    assert_eq!(session.kernel_labels().len(), 1, "not folded");
                }
                upload(&device, session.input("x").unwrap().buffer(), x);
                session.run().unwrap();
                let y = session.output("y").unwrap();
                let count = y.shape().iter().product();
                assert_eq!(y.shape()[0], batch, "{op}");
                let mut values = floats(&device, y.buffer());
                values.truncate(count);
                values
            };
            let alone: Vec<f32> = x.chunks(size).flat_map(|x| given(1, x)).collect();
            assert!(alone.iter().any(|v| *v != 0.0), "{op}");
            println!("{op} {image:?} {weights:?}");
            close(&given(BATCH, &x), &alone);
            clean(&device);
        }
    }
}

/// Every function at many numbers of every size, against the same one in f64: alone, and after a
/// Conv, whose kernel computes four values at once.
#[test]
fn functions_keep_their_digits() {
    let around = |middle: f32, by: f32| (-200..=200).map(move |i| middle + by * i as f32 / 200.0);
    let wide: Vec<f32> = (-30..=6)
        .flat_map(|e| [1.0, 1.3, 1.7].map(|m| m * 2f32.powi(e)))
        .flat_map(|v| [v, -v])
        .chain(around(0.0, 9.0))
        .collect();
    let angles: Vec<f32> = (wide.iter().copied())
        .chain((1..60).flat_map(|i| {
            let turn = i as f32 * std::f32::consts::FRAC_PI_2;
            [turn, -turn, turn.next_up(), turn.next_down()]
        }))
        .chain([1e4, 1e5, 16367173.0, 3e7, 1e10, -1e20, 3e38])
        .collect();
    let unit: Vec<f32> = (wide.iter().copied())
        .filter(|v| v.abs() < 1.0)
        .chain(around(0.0, 1.0))
        .collect();
    let above = |from: f32| -> Vec<f32> {
        let more = [from + 1e-6, 1e4, 9999.0, 1e10, 3e38];
        (wide.iter().copied().filter(|v| *v > from))
            .chain(more)
            .collect()
    };
    let big: Vec<f32> = wide
        .iter()
        .copied()
        .chain([88.9, -88.9, 89.3, 1e10, -1e30])
        .collect();
    let gelu = |x: f64| x * 0.5 * libm_erfc(-x / std::f64::consts::SQRT_2);
    let softplus = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let huge: Vec<f32> = (big.iter().copied())
        .chain([-100.0, -1e33, -1e38, 1e38, 3e38])
        .collect();
    let swish = |alpha: f32| move |x: f64| x / (1.0 + (-f64::from(alpha) * x).exp());
    let (silu, steep, mirrored) = (swish(1.0), swish(2.5), swish(-0.7));
    let by_tanh = |x: f64| {
        let u = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
        // 1 + tanh(u), which cancels below 0.
        x / (1.0 + (-2.0 * u).exp())
    };
    let elu = |x: f64, alpha: f64| if x < 0.0 { alpha * x.exp_m1() } else { x };
    let selu = |x: f64| f64::from(1.050_701f32) * elu(x, f64::from(1.673_263_2f32));
    let celu = |alpha: f32| move |x: f64| f64::from(alpha) * elu(x / f64::from(alpha), 1.0);
    let (celu_1, celu_2) = (celu(1.0), celu(2.5));
    let softsign = |x: f64| x / (1.0 + x.abs());
    let alpha = |value| vec![Attr::Float("alpha", value)];
    let with: [(&str, Vec<Attr>, F); 8] = [
        ("Swish", vec![], &silu),
        ("Swish", alpha(2.5), &steep),
        ("Swish", alpha(-0.7), &mirrored),
        ("Gelu", vec![Attr::Str("approximate", "tanh")], &by_tanh),
        ("Selu", vec![], &selu),
        ("Celu", vec![], &celu_1),
        ("Celu", alpha(2.5), &celu_2),
        ("Softsign", vec![], &softsign),
    ];
    type F<'a> = &'a dyn Fn(f64) -> f64;
    let cases: [(&str, &[f32], F); 15] = [
        ("Sin", &angles, &f64::sin),
        ("Cos", &angles, &f64::cos),
        ("Tan", &angles, &f64::tan),
        ("Asin", &unit, &f64::asin),
        ("Acos", &unit, &f64::acos),
        ("Atan", &big, &f64::atan),
        ("Sinh", &wide, &f64::sinh),
        ("Cosh", &wide, &f64::cosh),
        ("Asinh", &big, &f64::asinh),
        ("Acosh", &above(1.0), &f64::acosh),
        ("Atanh", &unit, &f64::atanh),
        ("Expm1", &wide, &f64::exp_m1),
        ("Log1p", &above(-0.999), &f64::ln_1p),
        ("Gelu", &wide, &gelu),
        ("Mish", &wide, &|x| x * softplus(x).tanh()),
    ];
    // Softsign divides by a number as large as its input, and Metal by way of the reciprocal,
    // which is subnormal, so 0, beyond 8.5e37.
    let divided: Vec<f32> = (huge.iter().copied())
        .filter(|v| v.abs() <= 1e37)
        .chain([-1e37, 1e37])
        .collect();
    let cases: Vec<(&str, Vec<Attr>, &[f32], F)> = (cases.into_iter())
        .map(|(op, x, f)| (op, vec![], x, f))
        .chain(with.into_iter().map(|(op, a, f)| {
            let x = if op == "Softsign" { &divided } else { &huge };
            (op, a, &x[..], f)
        }))
        .collect();
    for device in devices() {
        for (op, attributes, x, f) in &cases {
            let count = x.len() as i64;
            for conv in [false, true] {
                let mut b = ModelBuilder::new(22);
                b.input("x", &[1, 1, 1, count]);
                let from = if conv {
                    b.floats("w", &[4, 1, 1, 1], &[1.0; 4]);
                    b.node("Conv", &["x", "w"], &["c"], &[]);
                    b.output("y", &[1, 4, 1, count]);
                    "c"
                } else {
                    b.output("y", &[1, 1, 1, count]);
                    "x"
                };
                b.node(op, &[from], &["y"], attributes);
                let model = Model::load(&b.build()).unwrap();
                let session = Session::new(&device, &model, Options::default()).unwrap();
                upload(&device, session.input("x").unwrap().buffer(), x);
                session.run().unwrap();
                let y = floats(&device, session.output("y").unwrap().buffer());
                let mut worst = (0.0, 0.0, 0.0, 0.0);
                for (i, y) in y
                    .iter()
                    .enumerate()
                    .take(x.len() * if conv { 4 } else { 1 })
                {
                    let x = x[i % x.len()];
                    let wanted = f(f64::from(x));
                    if wanted.abs() > f64::from(f32::MAX) {
                        continue;
                    }
                    let off = (f64::from(*y) - wanted).abs();
                    // Near 88 the exp of a GPU is itself 2.8e-6 off.
                    let allowed = 5e-6 * wanted.abs() + 1e-7;
                    if !(off / allowed <= worst.0) {
                        worst = (off / allowed, x, *y as f64, wanted);
                    }
                }
                println!("{op} conv {conv}: {worst:?}");
                assert!(worst.0 <= 1.0, "{op}: {worst:?} on {}", device.info().name);
            }
        }
        clean(&device);
    }
}

/// What is computed when the session is built is what the GPU would have made.
#[test]
fn functions_of_constants_are_those_of_the_gpu() {
    let x: Vec<f32> = (-9..=9).map(|i| i as f32 * 0.31).collect();
    let mut cases: Vec<(&str, Vec<Attr>)> = [
        "Abs",
        "Neg",
        "Sign",
        "Ceil",
        "Floor",
        "Round",
        "Sin",
        "Cos",
        "Tan",
        "Atan",
        "Sinh",
        "Cosh",
        "Asinh",
        "Expm1",
        "Selu",
        "Celu",
        "Gelu",
        "Mish",
        "Swish",
        "Softsign",
        "ThresholdedRelu",
        "Shrink",
        "HardSigmoid",
        "Asin",
        "Acos",
        "Atanh",
        "Log1p",
        "Acosh",
    ]
    .map(|op| (op, Vec::new()))
    .into();
    let f = Attr::Float;
    cases.push(("Gelu", vec![Attr::Str("approximate", "tanh")]));
    cases.push(("Selu", vec![f("alpha", 0.5), f("gamma", -2.0)]));
    cases.push(("Celu", vec![f("alpha", 2.5)]));
    cases.push(("Swish", vec![f("alpha", -0.7)]));
    cases.push(("ThresholdedRelu", vec![f("alpha", -0.5)]));
    cases.push(("Shrink", vec![f("bias", 0.3), f("lambd", 1.0)]));
    cases.push(("HardSigmoid", vec![f("alpha", -0.7), f("beta", 0.3)]));
    for device in devices() {
        for (op, attributes) in &cases {
            let op = *op;
            let mut x: Vec<f32> = match op {
                "Asin" | "Acos" | "Atanh" | "Log1p" => x.iter().map(|v| v / 2.9).collect(),
                "Acosh" => x.iter().map(|v| v.abs() + 1.0).collect(),
                _ => x.clone(),
            };
            // Halves, the bounds of Shrink and ThresholdedRelu, and a large number.
            // Softsign divides by a number as large: Metal's reciprocal of 1e38 is 0.
            let large = if op == "Softsign" { -1e37 } else { -1e38 };
            let more = [0.5, -0.5, 1.5, -1.5, 2.5, 1.0, large];
            x.extend(more.into_iter().filter(|v: &f32| match op {
                "Asin" | "Acos" => v.abs() <= 1.0,
                "Atanh" => v.abs() < 1.0,
                "Log1p" => *v > -1.0,
                "Acosh" => *v >= 1.0,
                _ => true,
            }));
            let count = x.len() as i64;
            let mut b = ModelBuilder::new(24);
            b.input("x", &[count])
                .floats("c", &[count], &x)
                .floats("zero", &[], &[0.0]);
            b.output("y", &[count]).output("z", &[count]);
            b.node(op, &["x"], &["y"], attributes);
            // Of a constant; then the two that a session uploads beside what it computes.
            b.node(op, &["c"], &["k"], attributes);
            b.node("Mul", &["x", "zero"], &["none"], &[])
                .node("Add", &["none", "k"], &["z"], &[]);
            let model = Model::load(&b.build()).unwrap();
            let session = Session::new(&device, &model, Options::default()).unwrap();
            upload(&device, session.input("x").unwrap().buffer(), &x);
            session.run().unwrap();
            let [y, z] =
                ["y", "z"].map(|name| floats(&device, session.output(name).unwrap().buffer()));
            for ((y, z), x) in y.iter().zip(&z).zip(&x) {
                // Equal when both are infinite.
                assert!(
                    y == z || (y - z).abs() <= 5e-6 * z.abs() + 1e-7,
                    "{op} of {x}: {y}, as a constant {z}"
                );
            }
        }
        clean(&device);
    }
}

/// Numbers at the ends of f32, alone and in a vector after a Conv.
#[test]
fn celu_and_the_logistic_ones_at_the_ends() {
    // The operator, its attributes, x, what it gives, and how far off it may be.
    let celu = |alpha, x: f32, wanted: f32, off| {
        ("Celu", vec![Attr::Float("alpha", alpha)], x, wanted, off)
    };
    let mut rows = vec![
        celu(1e37, 0.05, 0.05, 0.0),
        celu(1e37, -0.05, -0.05, 0.0),
        celu(1e-30, 1e10, 1e10, 0.0),
        celu(1e-30, 3.0, 3.0, 0.0),
        celu(1e-30, -3.0, -1e-30, 1e-35),
        celu(3.0, -1e-40, -1e-40, 1e-39),
        celu(8e37, -8e37, -5.0569645e37, 5e32),
        celu(1.0, -1e38, -1.0, 1e-6),
    ];
    // Below 0 by so much that they are 0.
    for x in [-1e38f32, -1e33, -100.0] {
        // With an alpha of 1 it is the step of `x * Sigmoid(x)`.
        rows.push(("Swish", vec![], x, 0.0, 1e-40));
        rows.push(("Swish", vec![Attr::Float("alpha", 2.5)], x, 0.0, 1e-40));
        rows.push((
            "Gelu",
            vec![Attr::Str("approximate", "tanh")],
            x,
            0.0,
            1e-40,
        ));
    }
    // The smallest alpha that the GPU takes: x is large where alpha * x is near the cut.
    let faint = |x, wanted, off| ("Swish", vec![Attr::Float("alpha", 1e-30)], x, wanted, off);
    rows.push(faint(-5e31, -9.643_75e9, 1e6));
    rows.push(faint(-1e33, 0.0, 1e-40));
    rows.push(faint(1e38, 1e38, 0.0));
    for device in devices() {
        let mut wrong = Vec::new();
        for (op, attributes, x, wanted, off) in &rows {
            for conv in [false, true] {
                let mut b = ModelBuilder::new(22);
                b.input("x", &[1, 1, 1, 1]);
                let (from, channels) = if conv {
                    b.floats("w", &[4, 1, 1, 1], &[1.0; 4]);
                    b.node("Conv", &["x", "w"], &["c"], &[]);
                    ("c", 4)
                } else {
                    ("x", 1)
                };
                b.output("y", &[1, channels, 1, 1]);
                b.node(op, &[from], &["y"], attributes);
                let model = Model::load(&b.build()).unwrap();
                let session = Session::new(&device, &model, Options::default()).unwrap();
                upload(&device, session.input("x").unwrap().buffer(), &[*x]);
                session.run().unwrap();
                let y = floats(&device, session.output("y").unwrap().buffer());
                let far = |y: &f32| !((y - wanted).abs() <= *off);
                if y.iter().take(channels as usize).any(far) {
                    wrong.push(format!(
                        "{op} of {x}, conv {conv}: {:?}, right {wanted}",
                        y[0]
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?} on {}", device.info().name);
        clean(&device);
    }
}

/// The complement of erf by its continued fraction, or its series near 0.
fn libm_erfc(x: f64) -> f64 {
    if x.abs() < 2.0 {
        let (mut term, mut sum) = (x, x);
        for n in 1..60 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        return 1.0 - sum * std::f64::consts::FRAC_2_SQRT_PI;
    }
    if x < 0.0 {
        return 2.0 - libm_erfc(-x);
    }
    let fraction = (1..80).rev().fold(x, |rest, n| x + n as f64 / 2.0 / rest);
    (-x * x).exp() / fraction / std::f64::consts::PI.sqrt()
}

/// A session computes integers in 32 bits, and a PRelu of them with the rest.
#[test]
fn a_prelu_of_computed_integers() {
    let mut b = ModelBuilder::new(16);
    b.input_of("x", 6, Some(&[4])).input_of("s", 6, Some(&[4]));
    b.output_of("y", 6, Some(&[4]));
    b.node("PRelu", &["x", "s"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    let words = |v: [i32; 4]| v.map(i32::to_le_bytes).concat();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for (name, values) in [("x", [-3, 0, 5, -7]), ("s", [2, 9, 9, -1])] {
            let buffer = session.input(name).unwrap().buffer();
            upload_bytes(&device, buffer, &words(values));
        }
        session.run().unwrap();
        let output = session.output("y").unwrap();
        assert_eq!(output.element_type(), ElementType::Int32);
        let found = words_of(&device, output.buffer());
        assert_eq!(found.concat(), words([-6, 0, 5, 7]));
        clean(&device);
    }
}
