# compushady::onnx texture helpers (build step 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a texture (a render target, a camera image, a decoded video picture) feeds an ONNX model, and a model's output becomes a texture, in one command list and without going through the CPU.

**Architecture:** one new file, `onnx/image.rs`, with two types. `TextureToTensor` and `TensorToTexture` each own one compute pipeline whose WGSL is generated for the sizes, the format and the options given; the caller records them around `Session::record`. The resize reads four texels with `textureLoad` and mixes them itself, so it needs no sampler, works on formats a device cannot filter and gives the same values on every GPU.

**Tech Stack:** Rust (edition and MSRV of the compushady crate), naga, WGSL. No new crate dependencies.

**Spec:** `docs/superpowers/specs/2026-12-22-onnx-design.md`, "Texture helpers" and its build step 3. The earlier plans are `2026-12-22-onnx-core.md` and `2026-12-22-onnx-detection.md`.

## Global Constraints

- A module, not a crate: everything under `crates/compushady/src/onnx/`, feature `onnx = ["naga"]`. No new dependencies.
- Shaders are WGSL through `shaders::wgsl_with(.., "main", WgslOptions { loop_bounding: false })`. No HLSL.
- Tensors are 32-bit floats in default-heap Buffers with `stride: 4`, NCHW: `(c * H + y) * W + x`.
- WGSL bindings: what is read first (`@binding(0..)`), what is written last.
- WGSL literals must be finite and written with the digits of a double (`kernels::literal` does it).
- Errors use `crate::Error`: `Value` for arguments that make no sense, `Unsupported` for what the module or the device does not do.
- Unit tests open no device; every shader goes through `kernels::tests::validate`.
- GPU tests never run on the Windows PC's RTX 3070, and no unfiltered `cargo test` runs there. Locally only WARP: `COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, with `-- --test-threads=1`. Real GPUs: `roberto@192.168.173.111`, in `/var/tmp/roberto-compushady-onnx`, under `flock ~/refcheck/.measure.lock`, killing nobody's processes and never rebooting; and the Mac `roberta@192.168.173.5`, `~/compushady-work/onnx`.
- The drives of the Windows PC are nearly full: check for 10 GB free on `CARGO_TARGET_DIR`'s before building.
- Work on a branch `onnx-textures` in a worktree. Commits: short human subjects starting with `onnx:`, no `Co-Authored-By` or Claude lines.
- Format only the files of this plan, each through standard input as the commit steps do. Not `cargo fmt`, and not `rustfmt` on the test file: the rest of the crate and `tests/debug_common/mod.rs` are not formatted with it and would change.
- Comments say why, not what.

## Decisions

The code below was built and run before this plan was written: on WARP (D3D12), the RX 6650 XT and the GTX 1070 Ti (Vulkan) and the Mac.

| Question | Decision | Why |
|---|---|---|
| Which resize | bilinear, four texels, half-pixel centres, clamped edges | it is OpenCV's `INTER_LINEAR`, what YOLO's own preprocessing uses; a mip view helps where aliasing matters |
| Letterbox | centred or at the top left, any filling | Ultralytics' models want the first, YOLOX the second |
| Boxes back to the picture | `placement()` and `to_texture(x, y)` | otherwise every caller works the letterbox out again |
| sRGB textures | encoded again after the load | models are trained on the bytes of image files; blending must happen on those too |
| Decoded video | NV12 and P010 read through their planes; the nearest chroma sample | it is the design's first example ("a decoded video frame"); nearest is what fast converters do |
| Colour matrix | an option, BT.709 by default | `VideoInfo` has the range but not the matrix |
| Input channels | 3 only | every vision model of the design has 3; grey input is an `Unsupported` that says so |
| Many textures | `set_texture` for the same size and format | decoders and swap chains cycle through a few |
| sRGB targets | refused; a UNORM view of a `mutable_format` texture works | WGSL has no sRGB storage format |
| Rounding in the tests | 0.61 of a step for UNORM targets | Direct3D allows 0.6, and the GTX 1070 Ti gives 192 for 192.525 |

## File Structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/onnx/image.rs` (new) | both helpers, their options and their shaders |
| `crates/compushady/src/onnx/mod.rs` | exports them, documents them |
| `crates/compushady/src/onnx/kernels/mod.rs` | `literal` becomes `pub(crate)` |
| `crates/compushady/tests/onnx_image.rs` (new) | device tests against the same sums on the CPU |
| `crates/compushady/Cargo.toml` | the test's entry |
| `crates/compushady/README.md`, the spec | docs |

---

### Task 1: TextureToTensor

**Files:**
- Create: `crates/compushady/src/onnx/image.rs`
- Create: `crates/compushady/tests/onnx_image.rs`
- Modify: `crates/compushady/src/onnx/mod.rs` (the `mod` and `pub use` lines)
- Modify: `crates/compushady/src/onnx/kernels/mod.rs:70` (`literal`)
- Modify: `crates/compushady/Cargo.toml` (after the `onnx_conformance` test)

**Interfaces:**
- Consumes: `Tensor::{buffer, shape}`, `Session::{new, input, output, record}`, `kernels::constants(&[(&str, usize)], &[(&str, usize)]) -> String`, `kernels::literal(ty: &str, value: f32) -> String`, `kernels::tests::validate(&Kernel)`, `Device::same`, `Format::{is_planar, plane_count, is_srgb, name}`, `Resource::view`.
- Produces, public: `Fit`, `ChannelOrder`, `YuvMatrix`, `TextureToTensorDesc`, `Placement`, `TextureToTensor::{new(&Texture, &Tensor, TextureToTensorDesc) -> Result<Self>, set_texture(&self, &Texture) -> Result<()>, placement(&self) -> Placement, to_texture(&self, f32, f32) -> (f32, f32), record(&self, &mut CommandList) -> Result<()>}`.
- Produces for Task 2, in `image.rs`: `GROUP`, `unsupported(String) -> Error`, `image_shape(&Tensor) -> Result<[u32; 3]>` (C, H, W), `name(Format)`, `picture(&Texture, &Device) -> Result<TextureDesc>`, `same_kind(new, old)`, `finite(&str, &[f32])`, `groups(&Tensor, w, h) -> Result<[u32; 2]>`, `compute(String, &Tensor, srv, uav) -> Result<Compute>`; in the tests: `relu`, `floats`, `write`, `texture`, `noise`, `submit`, `close`, `value`, `unsupported`.

- [ ] **Step 1: Write the failing device tests**

Add to `crates/compushady/Cargo.toml` after the `onnx_conformance` test:

```toml
[[test]]
name = "onnx_image"
required-features = ["onnx"]
```

Create `crates/compushady/tests/onnx_image.rs`:

````rust
//! The texture helpers of compushady::onnx on a device, against the same sums done on the CPU
//! (spec docs/superpowers/specs/2026-12-22-onnx-design.md, "Texture helpers").
//!
//! On D3D12 WARP run them with `--test-threads=1`, as tests/onnx.rs.
mod debug_common;

use compushady::onnx::testing::ModelBuilder;
use compushady::onnx::{
    ChannelOrder, Fit, Model, Options, Session, TextureToTensor, TextureToTensorDesc, YuvMatrix,
};
use compushady::*;
use debug_common::*;

/// A session whose output is its input, `[1, c, h, w]` and positive: tensors to test with.
fn relu(device: &Device, [c, h, w]: [usize; 3]) -> Session {
    let dims = [1, c as i64, h as i64, w as i64];
    let mut b = ModelBuilder::new(13);
    b.input("x", &dims).output("y", &dims);
    b.node("Relu", &["x"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    Session::new(device, &model, Options::default()).unwrap()
}

fn floats(device: &Device, buffer: &Buffer) -> Vec<f32> {
    words_of(device, buffer)
        .into_iter()
        .map(f32::from_le_bytes)
        .collect()
}

fn write(device: &Device, texture: &Texture, plane: Plane, data: &[u8]) {
    let l = texture.plane_layout(0, plane).unwrap();
    let staging = device
        .create_buffer(BufferDesc {
            size: l.size,
            heap_type: HeapType::Upload,
            ..Default::default()
        })
        .unwrap();
    staging
        .upload2d(
            data,
            l.row_pitch,
            l.blocks_wide,
            l.blocks_high,
            l.block_size,
        )
        .unwrap();
    staging
        .copy_to(
            texture,
            &CopyRegion {
                dst_plane: plane,
                ..Default::default()
            },
        )
        .unwrap();
}

fn texture(device: &Device, w: u32, h: u32, format: Format, data: &[u8]) -> Texture {
    let t = device
        .create_texture(TextureDesc::d2(w, h, format))
        .unwrap();
    write(device, &t, Plane::All, data);
    t
}

/// `w` by `h` texels of four bytes, each different from those around it.
fn noise(w: u32, h: u32) -> Vec<u8> {
    (0..w * h * 4).map(|i| (i * 73 % 251) as u8).collect()
}

fn submit(device: &Device, record: impl FnOnce(&mut CommandList) -> Result<()>) {
    let mut list = device.create_command_list().unwrap();
    record(&mut list).unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

/// Runs the pass from `texture` into a new input of `[3, h, w]`.
fn convert(
    device: &Device,
    texture: &Texture,
    [w, h]: [usize; 2],
    desc: TextureToTensorDesc,
) -> (Vec<f32>, TextureToTensor) {
    let session = relu(device, [3, h, w]);
    let pass = TextureToTensor::new(texture, session.input("x").unwrap(), desc).unwrap();
    submit(device, |list| pass.record(list));
    let out = floats(device, session.input("x").unwrap().buffer())[..3 * w * h].to_vec();
    (out, pass)
}

/// The bilinear resize as its definition gives it: `texel(x, y)` is a colour of a picture of
/// `sw` by `sh`, the result is `dw` by `dh`, one plane a channel.
fn resized(
    texel: impl Fn(usize, usize) -> [f64; 3],
    [sw, sh]: [usize; 2],
    [dw, dh]: [usize; 2],
) -> Vec<f64> {
    let taps = |at: usize, size: usize, to: usize| {
        let position = ((at as f64 + 0.5) * size as f64 / to as f64 - 0.5).max(0.0);
        let low = position as usize;
        (low, (low + 1).min(size - 1), position - low as f64)
    };
    let mut out = vec![0.0; 3 * dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let ((x0, x1, kx), (y0, y1, ky)) = (taps(x, sw, dw), taps(y, sh, dh));
            for c in 0..3 {
                let row = |y: usize| texel(x0, y)[c] * (1.0 - kx) + texel(x1, y)[c] * kx;
                out[(c * dh + y) * dw + x] = row(y0) * (1.0 - ky) + row(y1) * ky;
            }
        }
    }
    out
}

fn close(actual: &[f32], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(*a) - e).abs() <= tolerance,
            "{what}: value {index}: {a} instead of {e}"
        );
    }
}

#[test]
fn stretch_with_mean_std_and_order() {
    let (w, h) = (13, 7);
    let data = noise(w, h);
    let texel =
        |x: usize, y: usize| [0, 1, 2].map(|c| f64::from(data[(y * 13 + x) * 4 + c]) / 255.0);
    let (mean, std) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    for device in devices() {
        let t = texture(&device, w, h, Format::R8G8B8A8_UNORM, &data);
        // Smaller, larger, the same size, and one way each.
        for size in [[5, 3], [32, 20], [13, 7], [4, 19], [1, 1]] {
            let (out, pass) = convert(
                &device,
                &t,
                size,
                TextureToTensorDesc {
                    mean,
                    std,
                    ..Default::default()
                },
            );
            let plane = size[0] * size[1];
            let mut expected = resized(texel, [13, 7], size);
            for (i, v) in expected.iter_mut().enumerate() {
                *v = (*v - f64::from(mean[i / plane])) / f64::from(std[i / plane]);
            }
            close(
                &out,
                &expected,
                1e-4,
                &format!("{:?} {size:?}", device.backend()),
            );
            assert_eq!(
                (pass.placement().width, pass.placement().height),
                (size[0] as u32, size[1] as u32)
            );

            let (out, _) = convert(
                &device,
                &t,
                size,
                TextureToTensorDesc {
                    order: ChannelOrder::Bgr,
                    ..Default::default()
                },
            );
            let expected = resized(
                |x, y| {
                    let [r, g, b] = texel(x, y);
                    [b, g, r]
                },
                [13, 7],
                size,
            );
            close(
                &out,
                &expected,
                1e-5,
                &format!("{:?} {size:?} BGR", device.backend()),
            );
        }
        clean(&device);
    }
}

#[test]
fn letterbox() {
    let data = noise(16, 8);
    let texel =
        |x: usize, y: usize| [0, 1, 2].map(|c| f64::from(data[(y * 16 + x) * 4 + c]) / 255.0);
    let pad = 114.0 / 255.0;
    for device in devices() {
        let t = texture(&device, 16, 8, Format::R8G8B8A8_UNORM, &data);
        for (centered, top) in [(true, 5), (false, 0)] {
            let fit = Fit::Letterbox { pad, centered };
            let (out, pass) = convert(
                &device,
                &t,
                [20, 20],
                TextureToTensorDesc {
                    fit,
                    ..Default::default()
                },
            );
            let p = pass.placement();
            assert_eq!((p.x, p.y, p.width, p.height), (0, top, 20, 10));
            let picture = resized(texel, [16, 8], [20, 10]);
            let mut expected = vec![f64::from(pad); 3 * 400];
            for (i, v) in picture.iter().enumerate() {
                let (c, y, x) = (i / 200, i % 200 / 20, i % 20);
                expected[(c * 20 + y + top as usize) * 20 + x] = *v;
            }
            close(
                &out,
                &expected,
                1e-5,
                &format!("{:?} centered {centered}", device.backend()),
            );
            // The corners of the picture are the corners of the texture.
            assert_eq!(pass.to_texture(0.0, top as f32), (0.0, 0.0));
            assert_eq!(pass.to_texture(20.0, top as f32 + 10.0), (16.0, 8.0));
        }
        clean(&device);
    }
}

#[test]
fn srgb_and_float_textures() {
    let data = noise(6, 6);
    let stored =
        |x: usize, y: usize| [0, 1, 2].map(|c| f64::from(data[(y * 6 + x) * 4 + c]) / 255.0);
    let half: Vec<f32> = (0..6 * 6 * 4).map(|i| i as f32 * 0.25 - 7.0).collect();
    for device in devices() {
        // The values of the file, not the linear ones the hardware makes of them.
        let t = texture(&device, 6, 6, Format::R8G8B8A8_UNORM_SRGB, &data);
        let (out, _) = convert(&device, &t, [9, 4], TextureToTensorDesc::default());
        close(
            &out,
            &resized(stored, [6, 6], [9, 4]),
            2e-3,
            &format!("{:?} sRGB", device.backend()),
        );
        // Bytes in another order are still red, green and blue.
        let t = texture(&device, 6, 6, Format::B8G8R8A8_UNORM, &data);
        let (out, _) = convert(&device, &t, [9, 4], TextureToTensorDesc::default());
        let expected = resized(
            |x, y| {
                let [b, g, r] = stored(x, y);
                [r, g, b]
            },
            [6, 6],
            [9, 4],
        );
        close(
            &out,
            &expected,
            1e-5,
            &format!("{:?} BGRA8", device.backend()),
        );
        // Outside 0..1, in a format no device must filter.
        let t = texture(&device, 6, 6, Format::R32G32B32A32_FLOAT, &bytes(&half));
        let (out, _) = convert(&device, &t, [9, 4], TextureToTensorDesc::default());
        let expected = resized(
            |x, y| [0, 1, 2].map(|c| f64::from(half[(y * 6 + x) * 4 + c])),
            [6, 6],
            [9, 4],
        );
        close(
            &out,
            &expected,
            1e-3,
            &format!("{:?} float", device.backend()),
        );
        clean(&device);
    }
}

/// The codes of a colour, the inverse of what the pass does: Y, Cb, Cr.
fn codes(rgb: [f64; 3], (kr, kb): (f64, f64), full: bool, bits: u32) -> [u16; 3] {
    let step = f64::from(1u32 << (bits - 8));
    let most = f64::from((1u32 << bits) - 1);
    let [r, g, b] = rgb;
    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
    let (black, luma, chroma) = if full {
        (0.0, most, most)
    } else {
        (16.0 * step, 219.0 * step, 224.0 * step)
    };
    let c = |v: f64| (128.0 * step + chroma * v).round().clamp(0.0, most) as u16;
    [
        (black + luma * y).round() as u16,
        c((b - y) / (2.0 * (1.0 - kb))),
        c((r - y) / (2.0 * (1.0 - kr))),
    ]
}

#[test]
fn video_pictures() {
    let colours = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.2, 0.5, 0.7],
    ];
    // One colour for each block of 2x2 pixels, one row of blocks.
    let (w, h) = (2 * colours.len(), 2);
    for device in devices() {
        for (format, bits) in [(Format::NV12, 8), (Format::P010, 10)] {
            let caps = device.format_caps(format);
            if !caps.sampled || !caps.copy {
                println!("skipped: {:?} has no {format:?}", device.backend());
                continue;
            }
            for (matrix, k) in [
                (YuvMatrix::Bt601, (0.299, 0.114)),
                (YuvMatrix::Bt709, (0.2126, 0.0722)),
                (YuvMatrix::Bt2020, (0.2627, 0.0593)),
            ] {
                for full in [false, true] {
                    let pixels: Vec<[u16; 3]> =
                        colours.iter().map(|c| codes(*c, k, full, bits)).collect();
                    let luma: Vec<u16> = (0..w * h).map(|i| pixels[i % w / 2][0]).collect();
                    let chroma: Vec<u16> = pixels.iter().flat_map(|p| [p[1], p[2]]).collect();
                    let pack = |v: &[u16]| {
                        if bits == 8 {
                            v.iter().map(|v| *v as u8).collect()
                        } else {
                            bytes(&v.iter().map(|v| v << 6).collect::<Vec<_>>())
                        }
                    };
                    let t = device
                        .create_texture(TextureDesc::d2(w as u32, h as u32, format))
                        .unwrap();
                    write(&device, &t, Plane::Y, &pack(&luma));
                    write(&device, &t, Plane::Uv, &pack(&chroma));
                    let desc = TextureToTensorDesc {
                        yuv_matrix: matrix,
                        yuv_full_range: full,
                        ..Default::default()
                    };
                    let (out, _) = convert(&device, &t, [w, h], desc);
                    let expected: Vec<f64> = (0..3 * w * h)
                        .map(|i| colours[i % w / 2][i / (w * h)])
                        .collect();
                    // The codes are rounded: about one of them, twice for the chroma.
                    close(
                        &out,
                        &expected,
                        2.5 / f64::from((1u32 << bits) - 1),
                        &format!("{:?} {format:?} {matrix:?} full {full}", device.backend()),
                    );
                }
            }
        }
        clean(&device);
    }
}

#[test]
fn another_texture() {
    for device in devices() {
        let (a, b) = (noise(8, 8), vec![51; 256]);
        let (first, second) = (
            texture(&device, 8, 8, Format::R8G8B8A8_UNORM, &a),
            texture(&device, 8, 8, Format::R8G8B8A8_UNORM, &b),
        );
        let session = relu(&device, [3, 8, 8]);
        let input = session.input("x").unwrap();
        let pass = TextureToTensor::new(&first, input, TextureToTensorDesc::default()).unwrap();
        pass.set_texture(&second).unwrap();
        submit(&device, |list| pass.record(list));
        close(
            &floats(&device, input.buffer())[..192],
            &[0.2; 192],
            1e-5,
            "the second texture",
        );
        let other = texture(&device, 8, 4, Format::R8G8B8A8_UNORM, &a[..128]);
        assert!(matches!(pass.set_texture(&other), Err(Error::Value(m)) if m.contains("8x8")));
        clean(&device);
    }
}

fn value<T>(r: Result<T>, part: &str) {
    assert!(
        matches!(&r, Err(Error::Value(m)) if m.contains(part)),
        "{part}: {:?}",
        r.err()
    );
}

fn unsupported<T>(r: Result<T>, part: &str) {
    assert!(
        matches!(&r, Err(Error::Unsupported(m)) if m.contains(part)),
        "{part}: {:?}",
        r.err()
    );
}

#[test]
fn refused_textures_to_tensors() {
    for device in devices() {
        let make = |desc: TextureDesc| device.create_texture(desc).unwrap();
        let rgba = make(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM));
        let (three, two, one) = (
            relu(&device, [3, 8, 8]),
            relu(&device, [2, 8, 8]),
            relu(&device, [1, 8, 8]),
        );
        let x = |s: &Session| {
            TextureToTensor::new(&rgba, s.input("x").unwrap(), TextureToTensorDesc::default())
        };
        unsupported(x(&two), "3 channels");
        unsupported(x(&one), "3 channels");
        let input = three.input("x").unwrap();
        let from = |t: &Texture, desc| TextureToTensor::new(t, input, desc);
        let d = TextureToTensorDesc::default();
        value(from(input.buffer(), d), "a buffer");
        let elsewhere = Device::best(device.backend()).unwrap();
        let foreign = elsewhere
            .create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM))
            .unwrap();
        value(from(&foreign, d), "different devices");
        value(
            from(&make(TextureDesc::d2(8, 8, Format::R32_UINT)), d),
            "R32_UINT",
        );
        value(
            from(
                &make(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM).with_slices(2)),
                d,
            ),
            "one slice",
        );
        value(
            from(
                &rgba,
                TextureToTensorDesc {
                    std: [1.0, 0.0, 1.0],
                    ..d
                },
            ),
            "std",
        );
        value(
            from(
                &rgba,
                TextureToTensorDesc {
                    mean: [f32::NAN; 3],
                    ..d
                },
            ),
            "mean",
        );
        value(
            from(
                &rgba,
                TextureToTensorDesc {
                    fit: Fit::Letterbox {
                        pad: f32::INFINITY,
                        centered: true,
                    },
                    ..d
                },
            ),
            "pad",
        );
        clean(&device);
    }
}
````

- [ ] **Step 2: Run them to see them fail**

Run:

```bash
export CARGO_TARGET_DIR=E:/claude-onnx-target CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
export COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1
cargo test -p compushady --features onnx --test onnx_image -- --test-threads=1
```

Expected: does not compile, `unresolved imports ... ChannelOrder, Fit, TextureToTensor`.

- [ ] **Step 3: Write the helper with its unit tests**

In `crates/compushady/src/onnx/kernels/mod.rs` make `literal` visible to it:

```rust
pub(crate) fn literal(ty: &str, value: f32) -> String {
```

In `crates/compushady/src/onnx/mod.rs` add `mod image;` between `mod graph;` and `mod kernels;`, and before `pub use session::...`:

```rust
pub use image::{ChannelOrder, Fit, Placement, TextureToTensor, TextureToTensorDesc, YuvMatrix};
```

Create `crates/compushady/src/onnx/image.rs`:

````rust
//! Textures in and out of a model: one compute pass before it and one after it, recorded
//! between the application's own.

use super::Tensor;
use super::kernels::{constants, literal};
use crate::{
    CommandList, Compute, ComputeDesc, Device, Error, Format, Plane, Result, Texture, TextureDesc,
    TextureDimension, ViewDesc, shaders,
};

/// Threads in a group, across and down.
const GROUP: u32 = 8;

/// How a texture fills an input of another size. Every resize is bilinear with four texels, as
/// OpenCV's `INTER_LINEAR` is and most detectors were trained with: no filter widens when the
/// picture gets smaller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fit {
    /// The whole input, whatever becomes of the picture's proportions.
    Stretch,
    /// As large as the proportions allow, the rest filled with `pad` (a value as the texture
    /// gives it, before `mean` and `std`: YOLO models take 114/255). `centered` splits the
    /// filling between both sides, as Ultralytics' YOLO models want; otherwise the picture
    /// starts at the top left, as YOLOX wants.
    Letterbox { pad: f32, centered: bool },
}

/// The order of a tensor's colour channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelOrder {
    #[default]
    Rgb,
    Bgr,
}

/// How a video's luma and chroma were made from its colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YuvMatrix {
    /// Standard definition video, and most webcams.
    Bt601,
    /// High definition video.
    #[default]
    Bt709,
    /// Ultra high definition and HDR video.
    Bt2020,
}

/// Options of a [`TextureToTensor`]. The default stretches, keeps the values as they are and
/// orders the channels red, green, blue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureToTensorDesc {
    pub fit: Fit,
    pub order: ChannelOrder,
    /// What the input holds is `(value - mean) / std`, with the values of the texture as a
    /// shader reads them (0 to 1 for the UNORM formats). A model that wants 0 to 255 has a
    /// `std` of 1/255. Both are in the order of the tensor's channels.
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// For NV12 and P010 textures.
    pub yuv_matrix: YuvMatrix,
    /// For NV12 and P010 textures: [`VideoInfo::full_range`](crate::VideoInfo::full_range).
    pub yuv_full_range: bool,
}

impl Default for TextureToTensorDesc {
    fn default() -> Self {
        Self {
            fit: Fit::Stretch,
            order: ChannelOrder::Rgb,
            mean: [0.0; 3],
            std: [1.0; 3],
            yuv_matrix: YuvMatrix::Bt709,
            yuv_full_range: false,
        }
    }
}

/// The part of an input the picture covers, in its pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Placement {
    fn new(fit: Fit, [sw, sh]: [u32; 2], [dw, dh]: [u32; 2]) -> Placement {
        let Fit::Letterbox { centered, .. } = fit else {
            return Placement {
                x: 0,
                y: 0,
                width: dw,
                height: dh,
            };
        };
        let scale = (f64::from(dw) / f64::from(sw)).min(f64::from(dh) / f64::from(sh));
        let sized = |size: u32, most: u32| {
            ((f64::from(size) * scale).round_ties_even() as u32).clamp(1, most)
        };
        let (width, height) = (sized(sw, dw), sized(sh, dh));
        let start = |free: u32| if centered { free / 2 } else { 0 };
        Placement {
            x: start(dw - width),
            y: start(dh - height),
            width,
            height,
        }
    }
}

fn unsupported(what: String) -> Error {
    Error::Unsupported(what)
}

/// Channels, height and width of an image tensor.
fn image_shape(tensor: &Tensor) -> Result<[u32; 3]> {
    let wrong = || {
        Error::Value(format!(
            "an image tensor is [1, C, H, W] or [C, H, W], this one is {:?}",
            tensor.shape()
        ))
    };
    let (c, h, w) = match *tensor.shape() {
        [1, c, h, w] | [c, h, w] => (c, h, w),
        _ => return Err(wrong()),
    };
    let size = |v: usize| u32::try_from(v).ok().filter(|v| *v > 0).ok_or_else(wrong);
    Ok([size(c)?, size(h)?, size(w)?])
}

fn name(format: Format) -> &'static str {
    format.name().unwrap_or("?")
}

/// The description of a texture a pass on `device` can take: 2D, one slice, one sample.
fn picture(texture: &Texture, device: &Device) -> Result<TextureDesc> {
    if !texture.device().same(device) {
        return Err(Error::Value(
            "the texture and the tensor are of different devices".into(),
        ));
    }
    let desc = texture
        .info()
        .texture
        .ok_or_else(|| Error::Value("a buffer where a texture is needed".into()))?;
    if desc.dimension != TextureDimension::D2 || desc.samples > 1 || desc.subsampled {
        return Err(Error::Value(
            "a model's picture is a 2D texture of one sample".into(),
        ));
    }
    if desc.slices > 1 {
        return Err(Error::Value(
            "a model's picture is one slice: give a view of it (ViewDesc::with_slices)".into(),
        ));
    }
    Ok(desc)
}

/// The views of `texture` the shader reads: itself, or its luma and chroma.
fn planes(texture: &Texture, format: Format) -> Result<Vec<Texture>> {
    if !format.is_planar() {
        return Ok(vec![texture.clone()]);
    }
    [Plane::Y, Plane::Uv]
        .into_iter()
        .map(|plane| texture.view(&ViewDesc::new().with_plane(plane)))
        .collect()
}

fn same_kind(new: &TextureDesc, old: &TextureDesc) -> Result<()> {
    if (new.width, new.height, new.format) != (old.width, old.height, old.format) {
        return Err(Error::Value(format!(
            "this pass was made for {}x{} {} textures, not {}x{} {}",
            old.width,
            old.height,
            name(old.format),
            new.width,
            new.height,
            name(new.format)
        )));
    }
    Ok(())
}

fn finite(what: &str, values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    Err(Error::Value(format!(
        "{what} {values:?}: finite numbers only"
    )))
}

fn groups(tensor: &Tensor, width: u32, height: u32) -> Result<[u32; 2]> {
    let groups = [width.div_ceil(GROUP), height.div_ceil(GROUP)];
    let most = tensor
        .buffer()
        .device()
        .limits()
        .max_compute_workgroups_per_dimension;
    if groups.iter().any(|g| *g > most) {
        return Err(unsupported(format!(
            "an image tensor of {width}x{height}: this device dispatches at most {most} groups of {GROUP}"
        )));
    }
    Ok(groups)
}

fn compute(source: String, tensor: &Tensor, srv: &[&Texture], uav: &[&Texture]) -> Result<Compute> {
    let shader = shaders::wgsl_with(
        source,
        "main",
        shaders::WgslOptions {
            loop_bounding: false,
        },
    );
    tensor.buffer().device().create_compute(
        &shader,
        ComputeDesc {
            srv,
            uav,
            ..Default::default()
        },
    )
}

/// WGSL that turns linear values into sRGB ones.
const ENCODE: &str = "
fn encode(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}
";

/// The bindings of the picture and `texel`, its colour at a position.
fn texel(format: Format, desc: &TextureToTensorDesc) -> String {
    if !format.is_planar() {
        let (function, encoded) = if format.is_srgb() {
            (ENCODE, "encode(c)")
        } else {
            ("", "c")
        };
        return format!(
            "@group(0) @binding(0) var picture: texture_2d<f32>;
{function}
fn texel(x: u32, y: u32) -> vec3<f32> {{
    let c = textureLoad(picture, vec2<u32>(x, y), 0).rgb;
    return {encoded};
}}
"
        );
    }
    let (kr, kb) = match desc.yuv_matrix {
        YuvMatrix::Bt601 => (0.299, 0.114),
        YuvMatrix::Bt709 => (0.2126, 0.0722),
        YuvMatrix::Bt2020 => (0.2627, 0.0593),
    };
    // Codes of 8 bits, or of 10 in the high bits of 16. `most` is the largest code and `read`
    // what a shader reads for it.
    let (most, read, step) = match format {
        Format::P010 => (1023.0, 1023.0 * 64.0 / 65535.0, 4.0),
        _ => (255.0, 1.0, 1.0),
    };
    let (black, luma, chroma) = if desc.yuv_full_range {
        (0.0, most, most)
    } else {
        (16.0 * step, 219.0 * step, 224.0 * step)
    };
    let scalar = |v: f64| literal("f32", v as f32);
    let kg = 1.0 - kr - kb;
    format!(
        "@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var chroma: texture_2d<f32>;
fn texel(x: u32, y: u32) -> vec3<f32> {{
    let l = (textureLoad(luma, vec2<u32>(x, y), 0).r - {black}) * {luma};
    let c = (textureLoad(chroma, vec2<u32>(x / 2u, y / 2u), 0).rg - {middle}) * {chroma};
    let rgb = vec3<f32>(l + {rv} * c.y, l - {gu} * c.x - {gv} * c.y, l + {bu} * c.x);
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}}
",
        black = scalar(black * read / most),
        luma = scalar(most / (read * luma)),
        middle = scalar(128.0 * step * read / most),
        chroma = scalar(most / (read * chroma)),
        rv = scalar(2.0 * (1.0 - kr)),
        gu = scalar(2.0 * kb * (1.0 - kb) / kg),
        gv = scalar(2.0 * kr * (1.0 - kr) / kg),
        bu = scalar(2.0 * (1.0 - kb)),
    )
}

/// The shader of a [`TextureToTensor`]: one thread per pixel of the tensor.
fn to_tensor(
    format: Format,
    [sw, sh]: [u32; 2],
    [dw, dh]: [u32; 2],
    place: Placement,
    desc: &TextureToTensorDesc,
) -> String {
    let pad = match desc.fit {
        Fit::Letterbox { pad, .. } => pad,
        Fit::Stretch => 0.0,
    };
    let vector = |v: [f32; 3]| {
        format!(
            "vec3<f32>({}, {}, {})",
            literal("f32", v[0]),
            literal("f32", v[1]),
            literal("f32", v[2])
        )
    };
    let header = constants(
        &[
            ("SW", sw),
            ("SH", sh),
            ("DW", dw),
            ("DH", dh),
            ("PX", place.x),
            ("PY", place.y),
            ("PW", place.width),
            ("PH", place.height),
        ]
        .map(|(name, value)| (name, value as usize)),
        &[],
    );
    format!(
        "{header}{texel}@group(0) @binding({binding}) var<storage, read_write> y: array<f32>;
struct Taps {{ low: u32, high: u32, weight: f32 }}
// The two texels around the middle of pixel `at` of `to`, of a picture of `size`. In whole
// numbers: the weight is right however large the picture is.
fn taps(at: u32, size: u32, to: u32) -> Taps {{
    let position = max((2u * at + 1u) * size, to) - to;
    let low = position / (2u * to);
    return Taps(low, min(low + 1u, size - 1u), f32(position % (2u * to)) / f32(2u * to));
}}
@compute @workgroup_size({GROUP}, {GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= DW || id.y >= DH) {{ return; }}
    var c = {pad};
    // Left of or above the picture these wrap to more than its size.
    let x = id.x - PX;
    let row = id.y - PY;
    if (x < PW && row < PH) {{
        let h = taps(x, SW, PW);
        let v = taps(row, SH, PH);
        c = mix(
            mix(texel(h.low, v.low), texel(h.high, v.low), h.weight),
            mix(texel(h.low, v.high), texel(h.high, v.high), h.weight),
            v.weight);
    }}
    let t = (c.{order} - {mean}) / {std};
    let at = id.y * DW + id.x;
    y[at] = t.x;
    y[DW * DH + at] = t.y;
    y[2u * DW * DH + at] = t.z;
}}
",
        texel = texel(format, desc),
        binding = format.plane_count(),
        pad = vector([pad; 3]),
        order = match desc.order {
            ChannelOrder::Rgb => "rgb",
            ChannelOrder::Bgr => "bgr",
        },
        mean = vector(desc.mean),
        std = vector(desc.std),
    )
}

/// Writes a texture into a model's input: resized, normalised, one plane a channel.
///
/// The input is `[1, 3, H, W]` or `[3, H, W]`. The texture is a 2D one of any format a shader
/// reads as floats, or a decoded video picture (NV12, P010), of one slice and one sample; its
/// alpha is not read. The values are those stored: an sRGB format's are not made linear, as no
/// model wants them so. A view of a smaller mip is a texture too: for a picture several times
/// larger than the input it avoids the aliasing of a bilinear resize.
pub struct TextureToTensor {
    compute: Compute,
    groups: [u32; 2],
    placement: Placement,
    texture: TextureDesc,
    device: Device,
}

impl TextureToTensor {
    /// The pass from `texture` to `tensor`, an input of a session on the same device.
    pub fn new(texture: &Texture, tensor: &Tensor, desc: TextureToTensorDesc) -> Result<Self> {
        let picture = picture(texture, tensor.buffer().device())?;
        let format = picture.format;
        if format.is_depth() || format.is_integer() {
            return Err(Error::Value(format!(
                "{} textures are not read as colours",
                name(format)
            )));
        }
        if !tensor.buffer().device().format_caps(format).sampled {
            return Err(unsupported(format!(
                "reading {} textures on this device",
                name(format)
            )));
        }
        let [3, height, width] = image_shape(tensor)? else {
            return Err(unsupported(format!(
                "a texture into a tensor of {:?}: 3 channels only",
                tensor.shape()
            )));
        };
        finite("mean", &desc.mean)?;
        finite("std", &desc.std)?;
        if desc.std.contains(&0.0) {
            return Err(Error::Value(format!(
                "std {:?}: a value divided by 0",
                desc.std
            )));
        }
        if let Fit::Letterbox { pad, .. } = desc.fit {
            finite("pad", &[pad])?;
        }
        // The shader counts texels times twice the pixels in 32 bits.
        if [(picture.width, width), (picture.height, height)]
            .iter()
            .any(|(s, d)| u64::from(*s) * u64::from(*d) * 2 > u64::from(u32::MAX))
        {
            return Err(unsupported(format!(
                "a {}x{} texture into a tensor of {width}x{height}",
                picture.width, picture.height
            )));
        }
        let groups = groups(tensor, width, height)?;
        let placement = Placement::new(desc.fit, [picture.width, picture.height], [width, height]);
        let source = to_tensor(
            format,
            [picture.width, picture.height],
            [width, height],
            placement,
            &desc,
        );
        let planes = planes(texture, format)?;
        let compute = compute(
            source,
            tensor,
            &planes.iter().collect::<Vec<_>>(),
            &[tensor.buffer()],
        )?;
        Ok(Self {
            compute,
            groups,
            placement,
            texture: picture,
            device: tensor.buffer().device().clone(),
        })
    }

    /// Reads another texture of the same size and format from the next [`record`](Self::record)
    /// on: the next picture of a video decoder, say.
    pub fn set_texture(&self, texture: &Texture) -> Result<()> {
        same_kind(&picture(texture, &self.device)?, &self.texture)?;
        for (slot, plane) in planes(texture, self.texture.format)?.iter().enumerate() {
            self.compute.bind_srv(slot as u32, plane)?;
        }
        Ok(())
    }

    /// Where the picture is in the input: all of it, but for the filling of a letterbox.
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// The point of the texture, in its pixels, that is at `(x, y)` in the input: what the
    /// corners of a detector's boxes need. Points of the filling are outside the texture.
    pub fn to_texture(&self, x: f32, y: f32) -> (f32, f32) {
        let p = self.placement;
        (
            (x - p.x as f32) * self.texture.width as f32 / p.width as f32,
            (y - p.y as f32) * self.texture.height as f32 / p.height as f32,
        )
    }

    /// Appends the pass to `list`, before [`Session::record`](super::Session::record).
    pub fn record(&self, list: &mut CommandList) -> Result<()> {
        let [x, y] = self.groups;
        list.dispatch(&self.compute, x, y, 1, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::kernels::{Kernel, tests::validate};

    /// Checks the shader alone, as the kernels' tests do.
    fn valid(source: String) -> String {
        let kernel = Kernel {
            label: "image".into(),
            source,
            reads: vec![],
            write: 0,
            groups: [1; 3],
        };
        validate(&kernel);
        kernel.source
    }

    fn placed(centered: bool, from: [u32; 2], to: [u32; 2]) -> [u32; 4] {
        let p = Placement::new(Fit::Letterbox { pad: 0.0, centered }, from, to);
        [p.x, p.y, p.width, p.height]
    }

    #[test]
    fn placements() {
        let p = Placement::new(Fit::Stretch, [1920, 1080], [640, 640]);
        assert_eq!([p.x, p.y, p.width, p.height], [0, 0, 640, 640]);
        assert_eq!(placed(true, [1920, 1080], [640, 640]), [0, 140, 640, 360]);
        assert_eq!(placed(false, [1920, 1080], [640, 640]), [0, 0, 640, 360]);
        assert_eq!(placed(true, [1080, 1920], [640, 640]), [140, 0, 360, 640]);
        assert_eq!(placed(true, [640, 640], [640, 640]), [0, 0, 640, 640]);
        // Smaller pictures grow; an odd filling has its extra line at the end.
        assert_eq!(placed(true, [2, 1], [9, 9]), [0, 2, 9, 4]);
        // Never nothing, however thin the picture is.
        assert_eq!(placed(true, [10000, 1], [32, 32]), [0, 15, 32, 1]);
    }

    #[test]
    fn shaders_of_textures_into_tensors() {
        let fits = [
            Fit::Stretch,
            Fit::Letterbox {
                pad: 0.447,
                centered: true,
            },
        ];
        for format in [
            Format::R8G8B8A8_UNORM,
            Format::R8G8B8A8_UNORM_SRGB,
            Format::R16G16B16A16_FLOAT,
            Format::NV12,
            Format::P010,
        ] {
            for fit in fits {
                for order in [ChannelOrder::Rgb, ChannelOrder::Bgr] {
                    let desc = TextureToTensorDesc {
                        fit,
                        order,
                        mean: [0.485, 0.456, f32::MAX],
                        std: [1e-7, -1.0, 0.225],
                        yuv_full_range: order == ChannelOrder::Bgr,
                        ..Default::default()
                    };
                    let place = Placement::new(fit, [1920, 1080], [640, 640]);
                    let source = valid(to_tensor(format, [1920, 1080], [640, 640], place, &desc));
                    assert_eq!(source.contains("encode(c)"), format.is_srgb());
                    assert_eq!(source.contains("chroma"), format.is_planar());
                }
            }
        }
    }
}
````

- [ ] **Step 4: Run the unit and device tests**

Run (same environment as Step 2):

```bash
cargo test -p compushady --features onnx --lib onnx::
cargo test -p compushady --features onnx --test onnx_image -- --test-threads=1 --nocapture
```

Expected: the unit tests pass, `placements` and `shaders_of_textures_into_tensors` among them; `6 passed` for the device tests, with no `skipped:` line (WARP has NV12 and P010).

- [ ] **Step 5: Commit**

```bash
for f in src/onnx/mod.rs src/onnx/image.rs tests/onnx_image.rs; do
  rustfmt --edition 2024 < crates/compushady/$f > formatted.rs && cat formatted.rs > crates/compushady/$f
done; rm formatted.rs
git status --short   # only the files of this task
git add crates/compushady
git commit -m "onnx: a texture into a model's input"
```

---

### Task 2: TensorToTexture

**Files:**
- Modify: `crates/compushady/src/onnx/image.rs`
- Modify: `crates/compushady/src/onnx/mod.rs` (the `pub use image` lines)
- Test: `crates/compushady/tests/onnx_image.rs`

**Interfaces:**
- Consumes: what Task 1 lists under "Produces for Task 2".
- Produces, public: `TensorToTextureDesc { order: ChannelOrder, scale: [f32; 4], offset: [f32; 4] }`, `TensorToTexture::{new(&Tensor, &Texture, TensorToTextureDesc) -> Result<Self>, set_texture(&self, &Texture) -> Result<()>, record(&self, &mut CommandList) -> Result<()>}`.

- [ ] **Step 1: Write the failing tests**

In `crates/compushady/tests/onnx_image.rs` replace the `use compushady::onnx::{...};` block that has `ChannelOrder` with:

````rust
use compushady::onnx::{
    ChannelOrder, Fit, Model, Options, Session, TensorToTexture, TensorToTextureDesc,
    TextureToTensor, TextureToTensorDesc, YuvMatrix,
};
````

Add these helpers after `relu`:

````rust
fn fill(device: &Device, target: &Buffer, values: &[f32]) {
    gpu_buffer(device, &bytes(values), 4)
        .copy_to(target, &CopyRegion::default())
        .unwrap();
}

fn read(device: &Device, texture: &Texture) -> Vec<u8> {
    let l = texture.plane_layout(0, Plane::All).unwrap();
    let back = device
        .create_buffer(BufferDesc {
            size: l.size,
            heap_type: HeapType::Readback,
            ..Default::default()
        })
        .unwrap();
    texture.copy_to(&back, &CopyRegion::default()).unwrap();
    back.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size)
        .unwrap()
}
````

Add these tests at the end of the file:

````rust
#[test]
fn tensors_to_textures() {
    let (w, h) = (11usize, 9usize);
    for device in devices() {
        for (format, channels) in [
            (Format::R8_UNORM, 1),
            (Format::R32_FLOAT, 1),
            (Format::R8G8B8A8_UNORM, 1),
            (Format::R8G8B8A8_UNORM, 3),
            (Format::R8G8B8A8_UNORM, 4),
            (Format::B8G8R8A8_UNORM, 3),
            (Format::R32G32B32A32_FLOAT, 4),
        ] {
            if !device.format_caps(format).storage {
                println!("skipped: {:?} cannot write {format:?}", device.backend());
                continue;
            }
            for order in [ChannelOrder::Rgb, ChannelOrder::Bgr] {
                let session = relu(&device, [channels, h, w]);
                let tensor = session.input("x").unwrap();
                let values: Vec<f32> = (0..channels * h * w)
                    .map(|i| (i * 37 % 101) as f32 - 20.0)
                    .collect();
                fill(&device, tensor.buffer(), &values);
                let desc = TensorToTextureDesc {
                    order,
                    scale: [0.02, 0.01, 0.015, 0.005],
                    offset: [0.0, 0.1, 0.2, 0.3],
                };
                let t = device
                    .create_texture(TextureDesc::d2(w as u32, h as u32, format))
                    .unwrap();
                let pass = TensorToTexture::new(tensor, &t, desc).unwrap();
                submit(&device, |list| pass.record(list));
                let value =
                    |c: usize, i: usize| values[c * w * h + i] * desc.scale[c] + desc.offset[c];
                let mut expected = Vec::new();
                for i in 0..w * h {
                    let mut p = match channels {
                        1 => [value(0, i), value(0, i), value(0, i), 1.0],
                        3 => [value(0, i), value(1, i), value(2, i), 1.0],
                        _ => [value(0, i), value(1, i), value(2, i), value(3, i)],
                    };
                    if channels > 1 && order == ChannelOrder::Bgr {
                        p.swap(0, 2);
                    }
                    if format == Format::B8G8R8A8_UNORM {
                        p.swap(0, 2);
                    }
                    let one = matches!(format, Format::R8_UNORM | Format::R32_FLOAT);
                    expected.extend(p[..if one { 1 } else { 4 }].iter().map(|v| f64::from(*v)));
                }
                let data = read(&device, &t);
                let what = format!("{:?} {format:?} of {channels} {order:?}", device.backend());
                if matches!(format, Format::R32_FLOAT | Format::R32G32B32A32_FLOAT) {
                    let out: Vec<f32> = data
                        .chunks(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    close(&out, &expected, 1e-5, &what);
                } else {
                    let out: Vec<f32> = data.iter().map(|v| f32::from(*v)).collect();
                    let expected: Vec<f64> =
                        expected.iter().map(|v| v.clamp(0.0, 1.0) * 255.0).collect();
                    close(&out, &expected, 0.61, &what);
                }
            }
        }
        clean(&device);
    }
}

/// A texture through a model into a texture in one command list, the target an sRGB texture
/// written through its UNORM view.
#[test]
fn texture_to_model_to_texture() {
    let data: Vec<u8> = noise(16, 16)
        .chunks(4)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    for device in devices() {
        let source = texture(&device, 16, 16, Format::R8G8B8A8_UNORM_SRGB, &data);
        let session = relu(&device, [3, 16, 16]);
        let before = TextureToTensor::new(
            &source,
            session.input("x").unwrap(),
            TextureToTensorDesc::default(),
        )
        .unwrap();
        let target = device
            .create_texture(
                TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM_SRGB).with_mutable_format(true),
            )
            .unwrap();
        let view = target
            .view(&ViewDesc::new().with_format(Format::R8G8B8A8_UNORM))
            .unwrap();
        let after = TensorToTexture::new(
            session.output("y").unwrap(),
            &view,
            TensorToTextureDesc::default(),
        )
        .unwrap();
        submit(&device, |list| {
            before.record(list)?;
            session.record(list)?;
            after.record(list)
        });
        let out: Vec<f32> = read(&device, &target)
            .iter()
            .map(|v| f32::from(*v))
            .collect();
        let expected: Vec<f64> = data.iter().map(|v| f64::from(*v)).collect();
        close(&out, &expected, 1.0, &format!("{:?}", device.backend()));
        clean(&device);
    }
}

#[test]
fn refused_tensors_to_textures() {
    for device in devices() {
        let make = |desc: TextureDesc| device.create_texture(desc).unwrap();
        let rgba = make(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM));
        let (three, two) = (relu(&device, [3, 8, 8]), relu(&device, [2, 8, 8]));
        let to =
            |s: &Session, t: &Texture, desc| TensorToTexture::new(s.input("x").unwrap(), t, desc);
        let d = TensorToTextureDesc::default();
        unsupported(to(&two, &rgba, d), "1, 3 or 4");
        value(
            to(
                &three,
                &make(TextureDesc::d2(8, 4, Format::R8G8B8A8_UNORM)),
                d,
            ),
            "8x4",
        );
        unsupported(
            to(
                &three,
                &make(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM_SRGB)),
                d,
            ),
            "SRGB",
        );
        if device.format_caps(Format::R32_FLOAT).storage {
            value(
                to(&three, &make(TextureDesc::d2(8, 8, Format::R32_FLOAT)), d),
                "R32_FLOAT",
            );
        }
        value(
            to(
                &three,
                &rgba,
                TensorToTextureDesc {
                    scale: [f32::NAN; 4],
                    ..d
                },
            ),
            "scale",
        );
        value(
            to(
                &three,
                &make(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM).with_no_storage(true)),
                d,
            ),
            "storage",
        );
        clean(&device);
    }
}
````

- [ ] **Step 2: Run them to see them fail**

Run:

```bash
export CARGO_TARGET_DIR=E:/claude-onnx-target CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
export COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1
cargo test -p compushady --features onnx --test onnx_image -- --test-threads=1
```

Expected: does not compile, `unresolved imports ... TensorToTexture, TensorToTextureDesc`.

- [ ] **Step 3: Write the helper**

In `crates/compushady/src/onnx/mod.rs` the export becomes:

```rust
pub use image::{
    ChannelOrder, Fit, Placement, TensorToTexture, TensorToTextureDesc, TextureToTensor,
    TextureToTensorDesc, YuvMatrix,
};
```

In `crates/compushady/src/onnx/image.rs`, before `#[cfg(test)]`:

````rust
/// Options of a [`TensorToTexture`]. The default copies the values and takes the channels as
/// red, green, blue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorToTextureDesc {
    pub order: ChannelOrder,
    /// What the texture gets is `value * scale + offset`, in the order of the tensor's channels;
    /// the last ones are not read for a tensor of fewer than 4. A UNORM format then clamps to 0
    /// to 1.
    pub scale: [f32; 4],
    pub offset: [f32; 4],
}

impl Default for TensorToTextureDesc {
    fn default() -> Self {
        Self {
            order: ChannelOrder::Rgb,
            scale: [1.0; 4],
            offset: [0.0; 4],
        }
    }
}

/// WGSL's name of a format a tensor is written to, and how many channels it has.
fn storage_format(format: Format) -> Option<(&'static str, u32)> {
    Some(match format {
        Format::R8_UNORM => ("r8unorm", 1),
        Format::R16_FLOAT => ("r16float", 1),
        Format::R32_FLOAT => ("r32float", 1),
        Format::R8G8B8A8_UNORM => ("rgba8unorm", 4),
        Format::B8G8R8A8_UNORM => ("bgra8unorm", 4),
        Format::R10G10B10A2_UNORM => ("rgb10a2unorm", 4),
        Format::R16G16B16A16_FLOAT => ("rgba16float", 4),
        Format::R32G32B32A32_FLOAT => ("rgba32float", 4),
        _ => return None,
    })
}

/// The shader of a [`TensorToTexture`]: one thread per pixel.
fn to_texture(format: &str, channels: u32, [w, h]: [u32; 2], desc: &TensorToTextureDesc) -> String {
    let value = |channel: usize| {
        format!(
            "x[{channel}u * W * H + at] * {} + {}",
            literal("f32", desc.scale[channel]),
            literal("f32", desc.offset[channel])
        )
    };
    let (red, blue) = match desc.order {
        ChannelOrder::Rgb => (0, 2),
        ChannelOrder::Bgr => (2, 0),
    };
    let colour = match channels {
        1 => format!("vec4<f32>(vec3<f32>({}), 1.0)", value(0)),
        3 => format!(
            "vec4<f32>({}, {}, {}, 1.0)",
            value(red),
            value(1),
            value(blue)
        ),
        _ => format!(
            "vec4<f32>({}, {}, {}, {})",
            value(red),
            value(1),
            value(blue),
            value(3)
        ),
    };
    format!(
        "{header}@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var picture: texture_storage_2d<{format}, write>;
@compute @workgroup_size({GROUP}, {GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= W || id.y >= H) {{ return; }}
    let at = id.y * W + id.x;
    textureStore(picture, id.xy, {colour});
}}
",
        header = constants(&[("W", w as usize), ("H", h as usize)], &[]),
    )
}

/// Writes a model's output into a texture of the same size.
///
/// The output is `[1, C, H, W]` or `[C, H, W]` with 1, 3 or 4 channels: grey, colours, colours
/// and alpha. Without an alpha channel the texture's is 1. The texture is a 2D one of one slice
/// and one sample that shaders can write ([`FormatCaps::storage`](crate::FormatCaps::storage)):
/// `R8_UNORM`, `R16_FLOAT` and `R32_FLOAT` take one channel; `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`,
/// `R10G10B10A2_UNORM`, `R16G16B16A16_FLOAT` and `R32G32B32A32_FLOAT` take any. For an sRGB
/// texture give a UNORM view of it (made with
/// [`TextureDesc::mutable_format`](crate::TextureDesc::mutable_format)).
pub struct TensorToTexture {
    compute: Compute,
    groups: [u32; 2],
    texture: TextureDesc,
    device: Device,
}

impl TensorToTexture {
    /// The pass from `tensor`, an output of a session, to `texture`, on the same device.
    pub fn new(tensor: &Tensor, texture: &Texture, desc: TensorToTextureDesc) -> Result<Self> {
        let picture = picture(texture, tensor.buffer().device())?;
        let format = picture.format;
        let Some((wgsl, takes)) = storage_format(format) else {
            return Err(unsupported(format!(
                "a tensor into a {} texture",
                name(format)
            )));
        };
        if !tensor.buffer().device().format_caps(format).storage {
            return Err(unsupported(format!(
                "writing {} textures on this device",
                name(format)
            )));
        }
        let [channels, height, width] = image_shape(tensor)?;
        if ![1, 3, 4].contains(&channels) {
            return Err(unsupported(format!(
                "a tensor of {:?} into a texture: 1, 3 or 4 channels only",
                tensor.shape()
            )));
        }
        if channels > takes {
            return Err(Error::Value(format!(
                "a tensor of {channels} channels into a {} texture",
                name(format)
            )));
        }
        if (picture.width, picture.height) != (width, height) {
            return Err(Error::Value(format!(
                "a tensor of {width}x{height} into a texture of {}x{}",
                picture.width, picture.height
            )));
        }
        finite("scale", &desc.scale)?;
        finite("offset", &desc.offset)?;
        let groups = groups(tensor, width, height)?;
        let source = to_texture(wgsl, channels, [width, height], &desc);
        let compute = compute(source, tensor, &[tensor.buffer()], &[texture])?;
        Ok(Self {
            compute,
            groups,
            texture: picture,
            device: tensor.buffer().device().clone(),
        })
    }

    /// Writes another texture of the same size and format from the next [`record`](Self::record)
    /// on.
    pub fn set_texture(&self, texture: &Texture) -> Result<()> {
        same_kind(&picture(texture, &self.device)?, &self.texture)?;
        self.compute.bind_uav(0, texture)
    }

    /// Appends the pass to `list`, after [`Session::record`](super::Session::record).
    pub fn record(&self, list: &mut CommandList) -> Result<()> {
        let [x, y] = self.groups;
        list.dispatch(&self.compute, x, y, 1, &[])
    }
}
````

And at the end of its `mod tests`:

````rust
    #[test]
    fn shaders_of_tensors_into_textures() {
        for format in [
            Format::R8_UNORM,
            Format::R16_FLOAT,
            Format::R32_FLOAT,
            Format::R8G8B8A8_UNORM,
            Format::B8G8R8A8_UNORM,
            Format::R10G10B10A2_UNORM,
            Format::R16G16B16A16_FLOAT,
            Format::R32G32B32A32_FLOAT,
        ] {
            let (name, _) = storage_format(format).unwrap();
            for channels in [1, 3, 4] {
                valid(to_texture(
                    name,
                    channels,
                    [640, 480],
                    &TensorToTextureDesc {
                        offset: [-0.5; 4],
                        ..Default::default()
                    },
                ));
            }
        }
        assert_eq!(storage_format(Format::R8G8B8A8_UNORM_SRGB), None);
    }
````

- [ ] **Step 4: Run the unit and device tests**

Run (same environment as Step 2):

```bash
cargo test -p compushady --features onnx --lib onnx::
cargo test -p compushady --features onnx --test onnx_image -- --test-threads=1 --nocapture
```

Expected: all pass, `9 passed` for the device tests, no `skipped:` line.

- [ ] **Step 5: Commit**

```bash
for f in src/onnx/mod.rs src/onnx/image.rs tests/onnx_image.rs; do
  rustfmt --edition 2024 < crates/compushady/$f > formatted.rs && cat formatted.rs > crates/compushady/$f
done; rm formatted.rs
git add crates/compushady
git commit -m "onnx: a model's output into a texture"
```

---

### Task 3: Docs, and every machine

**Files:**
- Modify: `crates/compushady/src/onnx/mod.rs` (module docs)
- Modify: `crates/compushady/README.md` ("ONNX models" section)
- Modify: `docs/superpowers/specs/2026-12-22-onnx-design.md` (status, "Texture helpers")

**Interfaces:**
- Consumes: the public names of Tasks 1 and 2.
- Produces: nothing later tasks use.

- [ ] **Step 1: Module docs**

In `crates/compushady/src/onnx/mod.rs`, before the line `//! # Limits`:

````rust
//! # Textures
//!
//! [`TextureToTensor`] writes a texture into a model's input: resized (stretched or letterboxed),
//! normalised, in RGB or BGR order. It reads the formats of colours and the NV12 and P010 pictures
//! of a video decoder. [`TensorToTexture`] writes an output of 1, 3 or 4 channels into a texture.
//! Each is one compute pass, so a frame goes through a model in one command list:
//!
//! ```no_run
//! # use compushady::*;
//! # use compushady::onnx::*;
//! # fn frame(device: &Device, session: &Session, camera: &Texture, screen: &Texture) -> Result<()> {
//! let fit = Fit::Letterbox { pad: 114.0 / 255.0, centered: true };
//! let before = TextureToTensor::new(camera, session.input("images")?, TextureToTensorDesc { fit, ..Default::default() })?;
//! let after = TensorToTexture::new(session.output("masks")?, screen, TensorToTextureDesc::default())?;
//! let mut list = device.create_command_list()?;
//! before.record(&mut list)?;
//! session.record(&mut list)?;
//! after.record(&mut list)?;
//! device.submit(list)?.wait()?;
//! // A box corner at (x, y) of the input is at this pixel of the camera's picture:
//! let corner = before.to_texture(320.0, 200.0);
//! # Ok(())
//! # }
//! ```
//!
````

- [ ] **Step 2: README**

In `crates/compushady/README.md`, before `### Timings` of the ONNX section:

````markdown
### Textures in and out

`TextureToTensor` writes a texture into a model's input and `TensorToTexture` writes an output into a
texture. Each is one compute pass, recorded before or after the model, so a render target or a decoded
video picture goes through a model without leaving the GPU:

```rust,no_run
# #[cfg(feature = "onnx")]
# fn frame(device: &compushady::Device, session: &compushady::onnx::Session, camera: &compushady::Texture, screen: &compushady::Texture) -> compushady::Result<()> {
use compushady::onnx::{Fit, TensorToTexture, TensorToTextureDesc, TextureToTensor, TextureToTensorDesc};

// Made once.
let fit = Fit::Letterbox { pad: 114.0 / 255.0, centered: true };
let before = TextureToTensor::new(camera, session.input("images")?, TextureToTensorDesc { fit, ..Default::default() })?;
let after = TensorToTexture::new(session.output("masks")?, screen, TensorToTextureDesc::default())?;

// Every frame.
let mut list = device.create_command_list()?;
before.record(&mut list)?;
session.record(&mut list)?;
after.record(&mut list)?;
device.submit(list)?.wait()?;
# Ok(())
# }
# fn main() {}
```

- The input is `[1, 3, H, W]`. The picture is resized with four texels a pixel, as OpenCV's
  `INTER_LINEAR`: stretched, or letterboxed with the filling around it (Ultralytics' YOLO models) or
  after it (YOLOX). `to_texture` takes a point of the input, a box's corner say, back to the picture.
- `mean`, `std` and `order` (RGB or BGR) are the model's. The values of a UNORM texture are 0 to 1: a
  model that wants 0 to 255 has a `std` of 1/255. An sRGB texture gives the values stored in it, not
  linear ones.
- NV12 and P010 textures, what the video decoder gives, are converted to RGB: `yuv_full_range` is
  `VideoInfo::full_range`, `yuv_matrix` is BT.709 unless set to BT.601 or BT.2020.
- `set_texture` makes a pass read or write another texture of the same size and format from the next
  `record` on.
- `TensorToTexture` takes 1, 3 or 4 channels and a texture of the tensor's size that shaders can write
  (`FormatCaps::storage`); `scale` and `offset` apply to each channel. An sRGB texture takes a UNORM
  view of it, made with `mutable_format`.

````

- [ ] **Step 3: Spec**

In `docs/superpowers/specs/2026-12-22-onnx-design.md` the status says "steps 1, 2 and 3 of the build order are implemented, the other steps are not", and the two items of the texture helpers become:

````markdown
- `onnx::TextureToTensor`: a `Texture2D` into an input tensor, with resize (stretch or letterbox),
  mean and standard deviation per channel, and channel order (RGB or BGR). NV12 and P010 pictures of
  the video decoder are converted to RGB; sRGB textures give their stored values. It tells where the
  picture is in the input, to take a detector's boxes back to it.
- `onnx::TensorToTexture`: a 1-, 3- or 4-channel tensor into a `Texture2D`, with scale and offset.
````

- [ ] **Step 4: Check the docs**

Run (WARP environment as before):

```bash
cargo test -p compushady --features onnx --doc
cargo doc -p compushady --features onnx --no-deps 2>&1 | grep -A6 'onnx.image\|onnx.mod'
```

Expected: the doc tests pass, README's among them; no output from the second.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady docs/superpowers/specs/2026-12-22-onnx-design.md
git commit -m "onnx: the texture helpers in the docs"
```

- [ ] **Step 6: The real GPUs**

Copy the branch to both machines and run the ONNX device tests, both machines at the same time:

```bash
git archive HEAD | ssh roberto@192.168.173.111 'rm -rf /var/tmp/roberto-compushady-onnx/src13 && mkdir /var/tmp/roberto-compushady-onnx/src13 && tar -x -C /var/tmp/roberto-compushady-onnx/src13'
git archive HEAD | ssh roberta@192.168.173.5 'rm -rf ~/compushady-work/onnx/src13 && mkdir ~/compushady-work/onnx/src13 && tar -x -C ~/compushady-work/onnx/src13'
ssh roberto@192.168.173.111 'R=/var/tmp/roberto-compushady-onnx; sed "s#/src2#/src13#" $R/remote.sh > $R/src13/remote.sh; bash $R/src13/remote.sh onnx_image onnx' > linux.log 2>&1 &
ssh roberta@192.168.173.5 '. ~/.cargo/env; cd ~/compushady-work/onnx/src13; CARGO_TARGET_DIR=~/compushady-work/onnx/target cargo test --release -p compushady --features onnx --test onnx_image --test onnx -- --test-threads=1 --nocapture' > mac.log 2>&1 &
wait; cat linux.log; grep -E 'test result|panicked|FAILED|skipped' mac.log
```

Expected: `9 passed` for `onnx_image` on the RX 6650 XT, the GTX 1070 Ti and the Mac, and the `onnx` tests as before; `exit 0` for both Linux GPUs. A `skipped:` line names a format the device does not have: report it. `src13` is this work's own copy: remove it from both machines at the end.

- [ ] **Step 7: Without the feature, and for the browser**

```bash
cargo check -p compushady
cargo clippy -p compushady --features onnx --tests 2>&1 | grep -A8 'onnx.image\|onnx_image'
cargo check -p compushady --target wasm32-unknown-unknown --no-default-features --features webgpu,onnx
```

Expected: both checks succeed, no output from clippy. Running in a browser is step 5 of the build order.
