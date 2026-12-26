//! The texture helpers of compushady::onnx on a device, against the same sums done on the CPU
//! (spec docs/superpowers/specs/2026-12-22-onnx-design.md, "Texture helpers").
//!
//! On D3D12 WARP run them with `--test-threads=1`, as tests/onnx.rs.
mod debug_common;

use compushady::onnx::testing::ModelBuilder;
use compushady::onnx::{
    ChannelOrder, Fit, Model, Options, Session, TensorToTexture, TensorToTextureDesc,
    TextureToTensor, TextureToTensorDesc, YuvMatrix,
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

fn fill(device: &Device, target: &Buffer, values: &[f32]) {
    gpu_buffer(device, &bytes(values), 4)
        .copy_to(target, &CopyRegion::default())
        .unwrap();
}

fn read(device: &Device, texture: &Texture) -> Vec<u8> {
    read_at(device, texture, 0, 0)
}

fn read_at(device: &Device, texture: &Texture, mip: u32, slice: u32) -> Vec<u8> {
    let l = texture.plane_layout(mip, Plane::All).unwrap();
    let back = device
        .create_buffer(BufferDesc {
            size: l.size,
            heap_type: HeapType::Readback,
            ..Default::default()
        })
        .unwrap();
    let region = CopyRegion {
        src_mip: mip,
        src_slice: slice,
        ..Default::default()
    };
    texture.copy_to(&back, &region).unwrap();
    back.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size)
        .unwrap()
}

fn floats(device: &Device, buffer: &Buffer) -> Vec<f32> {
    words_of(device, buffer)
        .into_iter()
        .map(f32::from_le_bytes)
        .collect()
}

fn write(device: &Device, texture: &Texture, plane: Plane, data: &[u8]) {
    let region = CopyRegion {
        dst_plane: plane,
        ..Default::default()
    };
    write_at(device, texture, &region, data);
}

/// Fills the mip, slice and plane that `region` names.
fn write_at(device: &Device, texture: &Texture, region: &CopyRegion, data: &[u8]) {
    let l = texture
        .plane_layout(region.dst_mip, region.dst_plane)
        .unwrap();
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
    staging.copy_to(texture, region).unwrap();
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
            assert_eq!(pass.texture_point(0.0, top as f32), (0.0, 0.0));
            assert_eq!(pass.texture_point(20.0, top as f32 + 10.0), (16.0, 8.0));
        }
        // A portrait picture: the filling is at its sides.
        let t = texture(&device, 8, 16, Format::R8G8B8A8_UNORM, &data);
        let (out, pass) = convert(
            &device,
            &t,
            [20, 20],
            TextureToTensorDesc {
                fit: Fit::Letterbox {
                    pad,
                    centered: true,
                },
                ..Default::default()
            },
        );
        let p = pass.placement();
        assert_eq!((p.x, p.y, p.width, p.height), (5, 0, 10, 20));
        let texel =
            |x: usize, y: usize| [0, 1, 2].map(|c| f64::from(data[(y * 8 + x) * 4 + c]) / 255.0);
        let mut expected = vec![f64::from(pad); 3 * 400];
        for (i, v) in resized(texel, [8, 16], [10, 20]).iter().enumerate() {
            let (c, y, x) = (i / 200, i % 200 / 10, i % 10);
            expected[(c * 20 + y) * 20 + x + 5] = *v;
        }
        close(
            &out,
            &expected,
            1e-5,
            &format!("{:?} portrait", device.backend()),
        );
        assert_eq!(pass.texture_point(5.0, 0.0), (0.0, 0.0));
        assert_eq!(pass.texture_point(15.0, 20.0), (8.0, 16.0));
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

#[test]
fn one_and_two_channel_textures() {
    let data = noise(6, 6);
    for device in devices() {
        let stored = |i: usize| f64::from(data[i]) / 255.0;
        // Grey: its one channel is all three.
        let t = texture(&device, 6, 6, Format::R8_UNORM, &data[..36]);
        let (out, _) = convert(&device, &t, [9, 4], TextureToTensorDesc::default());
        close(
            &out,
            &resized(|x, y| [stored(y * 6 + x); 3], [6, 6], [9, 4]),
            1e-5,
            &format!("{:?} R8", device.backend()),
        );
        // Two channels are no grey: there is no blue.
        let t = texture(&device, 6, 6, Format::R8G8_UNORM, &data[..72]);
        let (out, _) = convert(&device, &t, [9, 4], TextureToTensorDesc::default());
        let two = |x: usize, y: usize| {
            let i = (y * 6 + x) * 2;
            [stored(i), stored(i + 1), 0.0]
        };
        close(
            &out,
            &resized(two, [6, 6], [9, 4]),
            1e-5,
            &format!("{:?} RG8", device.backend()),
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
    // One colour for each block of 2x2 pixels, two rows of blocks: the second has the colours in
    // another order, so that no block is as the one above it.
    let (w, h) = (2 * colours.len(), 4);
    let blocks: Vec<[f64; 3]> = (0..2 * colours.len())
        .map(|i| colours[(i + i / colours.len() * 2) % colours.len()])
        .collect();
    let block = |pixel: usize| pixel / w / 2 * colours.len() + pixel % w / 2;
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
                        blocks.iter().map(|c| codes(*c, k, full, bits)).collect();
                    let luma: Vec<u16> = (0..w * h).map(|i| pixels[block(i)][0]).collect();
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
                        .map(|i| blocks[block(i % (w * h))][i / (w * h)])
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
        // A video picture is two textures to bind: both change.
        let caps = device.format_caps(Format::NV12);
        if caps.sampled && caps.copy {
            let video = |rgb: [f64; 3]| {
                let [y, u, v] = codes(rgb, (0.2126, 0.0722), false, 8).map(|v| v as u8);
                let t = device
                    .create_texture(TextureDesc::d2(8, 8, Format::NV12))
                    .unwrap();
                write(&device, &t, Plane::Y, &[y; 64]);
                write(&device, &t, Plane::Uv, &[u, v].repeat(16));
                t
            };
            let (first, second) = ([1.0, 0.0, 0.0], [0.2, 0.5, 0.7]);
            let pass =
                TextureToTensor::new(&video(first), input, TextureToTensorDesc::default()).unwrap();
            pass.set_texture(&video(second)).unwrap();
            submit(&device, |list| pass.record(list));
            let expected: Vec<f64> = (0..192).map(|i| second[i / 64]).collect();
            close(
                &floats(&device, input.buffer())[..192],
                &expected,
                2.5 / 255.0,
                "the second video picture",
            );
        } else {
            println!("skipped: {:?} has no NV12", device.backend());
        }
        clean(&device);
    }
}

#[test]
fn another_target() {
    for device in devices() {
        let session = relu(&device, [3, 8, 8]);
        let tensor = session.input("x").unwrap();
        fill(&device, tensor.buffer(), &[0.2; 192]);
        let make = |h| {
            device
                .create_texture(TextureDesc::d2(8, h, Format::R8G8B8A8_UNORM))
                .unwrap()
        };
        let (a, b) = (make(8), make(8));
        for t in [&a, &b] {
            write(&device, t, Plane::All, &[0; 256]);
        }
        let pass = TensorToTexture::new(tensor, &a, TensorToTextureDesc::default()).unwrap();
        // What is recorded keeps the texture it was recorded with.
        submit(&device, |list| {
            pass.record(list)?;
            pass.set_texture(&b)?;
            pass.record(list)
        });
        let expected = [51, 51, 51, 255].repeat(64);
        assert_eq!(read(&device, &a), expected, "{:?} first", device.backend());
        assert_eq!(read(&device, &b), expected, "{:?} second", device.backend());
        value(pass.set_texture(&make(4)), "8x8");
        clean(&device);
    }
}

/// A mip read, and a mip of a slice written, each through a view of it.
#[test]
fn views_of_mips_and_slices() {
    let desc = TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(2);
    let small = noise(8, 8);
    for device in devices() {
        let backend = device.backend();
        let source = device.create_texture(desc).unwrap();
        write(&device, &source, Plane::All, &[255; 16 * 16 * 4]);
        let region = CopyRegion {
            dst_mip: 1,
            ..Default::default()
        };
        write_at(&device, &source, &region, &small);
        let mip = source.view(&ViewDesc::new().with_mips(1..2)).unwrap();
        let (out, pass) = convert(&device, &mip, [5, 11], TextureToTensorDesc::default());
        let texel =
            |x: usize, y: usize| [0, 1, 2].map(|c| f64::from(small[(y * 8 + x) * 4 + c]) / 255.0);
        close(
            &out,
            &resized(texel, [8, 8], [5, 11]),
            1e-5,
            &format!("{backend:?} mip 1"),
        );
        // In the pixels of the mip, not of the texture.
        assert_eq!(pass.texture_point(5.0, 11.0), (8.0, 8.0));

        let target = device.create_texture(desc.with_slices(2)).unwrap();
        let parts = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let before = |mip: u32, slice: u32| {
            vec![(10 + 20 * slice + mip) as u8; if mip == 0 { 16 * 16 * 4 } else { 8 * 8 * 4 }]
        };
        for (mip, slice) in parts {
            let region = CopyRegion {
                dst_mip: mip,
                dst_slice: slice,
                ..Default::default()
            };
            write_at(&device, &target, &region, &before(mip, slice));
        }
        let session = relu(&device, [1, 8, 8]);
        let tensor = session.input("x").unwrap();
        fill(&device, tensor.buffer(), &[0.6; 64]);
        let view = target
            .view(&ViewDesc::new().with_mips(1..2).with_slices(1..2))
            .unwrap();
        let pass = TensorToTexture::new(tensor, &view, TensorToTextureDesc::default()).unwrap();
        submit(&device, |list| pass.record(list));
        for (mip, slice) in parts {
            let expected = if (mip, slice) == (1, 1) {
                [153, 153, 153, 255].repeat(64)
            } else {
                before(mip, slice)
            };
            assert_eq!(
                read_at(&device, &target, mip, slice),
                expected,
                "{backend:?} mip {mip} slice {slice}"
            );
        }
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

/// One slice, but as an array: what a shader's `texture_2d` cannot be bound to.
fn array_view(device: &Device) -> Texture {
    device
        .create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM).with_slices(2))
        .unwrap()
        .view(&ViewDesc::new().with_slices(1..2).with_array(true))
        .unwrap()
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
        for format in [Format::R32_UINT, Format::D32_FLOAT] {
            unsupported(
                from(&make(TextureDesc::d2(8, 8, format)), d),
                format.name().unwrap(),
            );
        }
        value(from(&array_view(&device), d), "with_array");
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

/// The same shape of floats is taken: it is the type that is refused.
#[test]
fn refused_integer_images() {
    for device in devices() {
        let rgba = device
            .create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM))
            .unwrap();
        // 1 is float, 6 is int32.
        for element in [1, 6] {
            let dims = [1, 3, 8, 8];
            let mut b = ModelBuilder::new(13);
            b.input_of("x", element, Some(&dims))
                .output_of("y", element, Some(&dims));
            b.node("Identity", &["x"], &["y"], &[]);
            let model = Model::load(&b.build()).unwrap();
            let session = Session::new(&device, &model, Options::default()).unwrap();
            let tensor = session.input("x").unwrap();
            let from = TextureToTensor::new(&rgba, tensor, TextureToTensorDesc::default());
            let to = TensorToTexture::new(tensor, &rgba, TensorToTextureDesc::default());
            if element == 1 {
                assert!(
                    from.is_ok() && to.is_ok(),
                    "{:?} {:?}",
                    from.err(),
                    to.err()
                );
            } else {
                value(from, "of floats, this one is of int32");
                value(to, "of floats, this one is of int32");
            }
        }
        clean(&device);
    }
}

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
        value(to(&three, &array_view(&device), d), "with_array");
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
