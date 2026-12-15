//! Block compression on the GPU (`Device::compress_texture`): each format decoded by the device
//! and compared with what went in. WGSL only, so the file also runs where there is no DXC.

use compushady::*;

mod debug_common;

/// Mip `0` of the bound texture, texel for texel.
const DECODE: &str = r#"
@group(0) @binding(1024) var t: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn ps(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(t, vec2<i32>(at.xy), 0);
}
"#;

const SIZE: u32 = 64;

/// Smooth, with every channel going its own way.
fn picture() -> Vec<u8> {
    (0..SIZE * SIZE)
        .flat_map(|i| {
            let (x, y) = ((i % SIZE) as f32 / SIZE as f32, (i / SIZE) as f32 / SIZE as f32);
            let wave = ((x * 9.0).sin() * (y * 7.0).cos() * 0.5 + 0.5) * 255.0;
            [x * 255.0, y * 200.0 + 30.0, wave, 255.0 - (x + y) * 100.0].map(|v| v as u8)
        })
        .collect()
}

/// A ramp every channel follows: what one pair of endpoints a block holds well, at any size.
fn ramp() -> Vec<u8> {
    (0..SIZE * SIZE)
        .flat_map(|i| {
            let v = ((i % SIZE) + (i / SIZE)) as f32 / (2 * SIZE) as f32;
            [v * 255.0, v * 128.0 + 60.0, 255.0 - v * 255.0, v * 200.0 + 55.0].map(|v| v as u8)
        })
        .collect()
}

fn texture(device: &Device, format: Format, mips: u32, bytes: &[u8]) -> Texture {
    let t = device.create_texture(TextureDesc { mips, ..TextureDesc::d2(SIZE, SIZE, format) }).unwrap();
    let up = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(bytes, t.row_pitch(), SIZE, SIZE, 4).unwrap();
    up.copy_to(&t, &CopyRegion::default()).unwrap();
    t
}

/// What sampling mip `mip` of `t` gives, as bytes of `format`.
fn decoded(device: &Device, t: &Texture, mip: u32, format: Format) -> Vec<u8> {
    let size = SIZE >> mip;
    let view = t.view(&ViewDesc { mips: mip..mip + 1, ..ViewDesc::new() }).unwrap();
    let (vs, ps) = (shaders::wgsl(DECODE, "vs"), shaders::wgsl(DECODE, "ps"));
    let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[format], srv: &[&view], cull: CullMode::None, ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
    let out = device.create_texture(TextureDesc::d2(size, size, format)).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&out, Load::Clear([0.0; 4]), true)], depth: None }).unwrap();
    list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
    let rb = device.create_buffer(BufferDesc { size: out.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(out.row_pitch(), size, size, 4).unwrap()
}

/// Peak signal to noise ratio over `channels` and the largest difference of a byte.
fn compare(a: &[u8], b: &[u8], channels: &[usize]) -> (f64, u8) {
    let (mut sum, mut worst, mut n) = (0.0, 0u8, 0.0);
    for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in channels {
            let d = p[*c].abs_diff(q[*c]);
            worst = worst.max(d);
            sum += (d as f64) * (d as f64);
            n += 1.0;
        }
    }
    (if sum == 0.0 { 99.0 } else { 10.0 * (255.0 * 255.0 * n / sum).log10() }, worst)
}

/// (format, the uncompressed twin, channels it keeps, least PSNR of the picture, most a flat
/// colour may be off by).
const FORMATS: [(Format, Format, &[usize], f64, u8); 10] = [
    (Format::BC1_UNORM, Format::R8G8B8A8_UNORM, &[0, 1, 2], 28.0, 5),
    (Format::BC1_UNORM_SRGB, Format::R8G8B8A8_UNORM_SRGB, &[0, 1, 2], 28.0, 5),
    (Format::BC3_UNORM, Format::R8G8B8A8_UNORM, &[0, 1, 2, 3], 28.0, 5),
    (Format::BC3_UNORM_SRGB, Format::R8G8B8A8_UNORM_SRGB, &[0, 1, 2, 3], 28.0, 5),
    (Format::BC4_UNORM, Format::R8G8B8A8_UNORM, &[0], 40.0, 1),
    (Format::BC5_UNORM, Format::R8G8B8A8_UNORM, &[0, 1], 40.0, 1),
    (Format::BC7_UNORM, Format::R8G8B8A8_UNORM, &[0, 1, 2, 3], 30.0, 1),
    (Format::BC7_UNORM_SRGB, Format::R8G8B8A8_UNORM_SRGB, &[0, 1, 2, 3], 30.0, 1),
    (Format::ASTC_4X4_UNORM, Format::R8G8B8A8_UNORM, &[0, 1, 2, 3], 28.0, 1),
    (Format::ASTC_4X4_UNORM_SRGB, Format::R8G8B8A8_UNORM_SRGB, &[0, 1, 2, 3], 28.0, 1),
];

#[test]
fn compressed_textures_decode_to_their_sources() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let (picture, flat) = (picture(), [200u8, 100, 50, 150].repeat((SIZE * SIZE) as usize));
        for (format, plain, channels, least, off) in FORMATS {
            let name = format.name().unwrap();
            let src = texture(&device, plain, 1, &picture);
            if !device.format_caps(format).sampled {
                assert!(matches!(device.compress_texture(&src, format), Err(Error::Unsupported(_))), "{backend:?} {name}");
                continue;
            }
            let compressed = device.compress_texture(&src, format).unwrap_or_else(|e| panic!("{backend:?} {name}: {e}"));
            assert_eq!(compressed.info().texture.unwrap().format, format);
            let (psnr, worst) = compare(&decoded(&device, &compressed, 0, plain), &picture, channels);
            let flat_src = texture(&device, plain, 1, &flat);
            let flat_out = decoded(&device, &device.compress_texture(&flat_src, format).unwrap(), 0, plain);
            let (_, flat_worst) = compare(&flat_out, &flat, channels);
            println!("{backend:?} {name}: {psnr:.1} dB (worst byte off by {worst}), flat colour off by {flat_worst}");
            assert!(psnr >= least, "{backend:?} {name}: {psnr:.1} dB");
            assert!(flat_worst <= off, "{backend:?} {name}: a flat colour came back off by {flat_worst} ({:?})", &flat_out[..4]);
        }
        debug_common::clean(&device);
    }
}

#[test]
fn every_mip_is_compressed() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let Some(format) = [Format::BC7_UNORM, Format::ASTC_4X4_UNORM].into_iter().find(|f| device.format_caps(*f).sampled) else { continue };
        let src = texture(&device, Format::R8G8B8A8_UNORM, 4, &ramp());
        src.generate_mips().unwrap();
        let compressed = device.compress_texture(&src, format).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(compressed.info().texture.unwrap().mips, 4);
        for mip in 0..4 {
            let (psnr, _) = compare(&decoded(&device, &compressed, mip, Format::R8G8B8A8_UNORM), &decoded(&device, &src, mip, Format::R8G8B8A8_UNORM), &[0, 1, 2, 3]);
            println!("{backend:?} mip {mip}: {psnr:.1} dB");
            assert!(psnr >= 38.0, "{backend:?} mip {mip}: {psnr:.1} dB");
        }
        debug_common::clean(&device);
    }
}

#[test]
fn compress_mistakes() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let src = texture(&device, Format::R8G8B8A8_UNORM, 1, &picture());
        assert!(matches!(device.compress_texture(&src, Format::R8G8B8A8_UNORM), Err(Error::Value(_))), "{backend:?}: not a block format");
        assert!(matches!(device.compress_texture(&src, Format::BC6H_UF16), Err(Error::Value(_))), "{backend:?}: no BC6H encoder");
        let depth = device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::D32_FLOAT)).unwrap();
        assert!(matches!(device.compress_texture(&depth, Format::BC4_UNORM), Err(Error::Value(_))), "{backend:?}: depth");
        let view = src.view(&ViewDesc::new()).unwrap();
        assert!(matches!(device.compress_texture(&view, Format::BC1_UNORM), Err(Error::Value(_))), "{backend:?}: a view");
    }
}
