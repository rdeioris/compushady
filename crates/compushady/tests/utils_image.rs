mod debug_common;

use compushady::utils::image::*;
use compushady::*;
use debug_common::devices;
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("cs-utils-{}-{name}", std::process::id()))
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 37 % 251) as u8).collect()
}

fn upload(device: &Device, t: &Texture, data: &[u8]) {
    let l = t.plane_layout(0, Plane::All).unwrap();
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
    up.copy_to(t, &CopyRegion::default()).unwrap();
}

const FORMATS: &[Format] = &[
    Format::R8_UNORM, Format::R8G8_UNORM, Format::R8G8B8A8_UNORM, Format::R8G8B8A8_UNORM_SRGB, Format::B8G8R8A8_UNORM,
    Format::R16_UNORM, Format::R16G16B16A16_UNORM, Format::R16_FLOAT, Format::R16G16B16A16_FLOAT,
    Format::R32_FLOAT, Format::R32G32B32A32_FLOAT, Format::R32_UINT, Format::R32G32B32A32_UINT,
];

#[test]
fn textures_save_as_tiff_and_load_back() {
    for device in devices() {
        for &format in FORMATS {
            // 33 texels: rows are padded to the backend's alignment.
            let t = device.create_texture(TextureDesc::d2(33, 5, format)).unwrap();
            let bpp = format.pixel_size().unwrap() as usize;
            let data = pattern(33 * 5 * bpp);
            upload(&device, &t, &data);
            let path = tmp(&format!("{}.tiff", format.name().unwrap()));
            save_texture(&path, &t, None).unwrap();
            let (desc, pixels) = load_image(&path).unwrap();
            let (channels, sample, swizzle) = image_layout(format).unwrap();
            assert_eq!(desc, ImageDesc::new(33, 5, channels, sample), "{:?} {}", device.backend(), format.name().unwrap());
            let mut expected = data.clone();
            if swizzle {
                for p in expected.chunks_exact_mut(4) { p.swap(0, 2); }
            }
            assert_eq!(pixels, expected, "{:?} {}", device.backend(), format.name().unwrap());

            let back = load_texture(&device, &path, Some(format)).unwrap();
            let rb = tmp(&format!("{}-back.bin", format.name().unwrap()));
            save_binary(&rb, &back).unwrap();
            assert_eq!(std::fs::read(&rb).unwrap(), data, "{:?} {} load_texture", device.backend(), format.name().unwrap());
            std::fs::remove_file(&path).unwrap();
            std::fs::remove_file(&rb).unwrap();
        }
    }
}

#[test]
fn rgb_png_loads_with_opaque_alpha() {
    let path = tmp("rgb.png");
    save_image(&path, &[10, 20, 30, 40, 50, 60], &ImageDesc::new(2, 1, 3, Sample::U8), None).unwrap();
    for device in devices() {
        let t = load_texture(&device, &path, None).unwrap();
        assert_eq!(t.info().texture.unwrap().format, Format::R8G8B8A8_UNORM);
        let out = tmp("rgb-back.bin");
        save_binary(&out, &t).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), vec![10, 20, 30, 255, 40, 50, 60, 255], "{:?}", device.backend());
        std::fs::remove_file(&out).unwrap();
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn buffer_images_and_binaries() {
    for device in devices() {
        let data = pattern(1024);
        let up = device.create_buffer(BufferDesc { size: 1024, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&data, 0).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 1024, ..Default::default() }).unwrap();
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();

        // 5 x f32 channels, 4 x 3 pixels (240 bytes) at offset 256.
        let desc = ImageDesc::new(4, 3, 5, Sample::F32);
        let path = tmp("buffer.tiff");
        save_buffer_image(&path, &gpu, 256, &desc, None).unwrap();
        assert_eq!(load_image(&path).unwrap(), (desc, data[256..496].to_vec()), "{:?}", device.backend());
        // A host-visible buffer is read directly.
        save_buffer_image(&path, &up, 256, &desc, None).unwrap();
        assert_eq!(load_image(&path).unwrap().1, data[256..496].to_vec());

        let bin = tmp("buffer.bin");
        save_binary(&bin, &gpu).unwrap();
        assert_eq!(std::fs::read(&bin).unwrap(), data);
        assert!(matches!(save_buffer_image(&path, &gpu, 900, &desc, None), Err(Error::Value(_))));
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&bin).unwrap();
    }
}

#[test]
fn refusals() {
    for device in devices() {
        let snorm = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_SNORM)).unwrap();
        assert!(matches!(save_texture(tmp("snorm.png"), &snorm, None), Err(Error::Value(_))));
        let float = device.create_texture(TextureDesc::d2(4, 4, Format::R32_FLOAT)).unwrap();
        assert!(matches!(save_texture(tmp("float.png"), &float, None), Err(Error::Value(_))));
        let path = tmp("snorm.bin");
        save_binary(&path, &snorm).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 64);
        std::fs::remove_file(&path).unwrap();
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn half(v: f32) -> u16 {
    // the fixture values are small multiples of 1/4: exact in half floats
    let bits = v.to_bits();
    if v == 0.0 {
        return 0;
    }
    ((((bits >> 23) & 0xFF) as i32 - 127 + 15) as u16) << 10 | ((bits >> 13) & 0x3FF) as u16
}

/// The fixtures' 6x4 image: channel c of (x, y) is (x + 2y) / 4 + c.
fn fixture_value(x: usize, y: usize, c: usize) -> f32 {
    (x + 2 * y) as f32 * 0.25 + c as f32
}

/// Files written by OpenCV 4.13 (tests/fixtures/images, made with cv2.imwrite).
#[test]
fn exr_files_from_another_writer() {
    let cases: [(&str, &[u8], u32, Sample); 4] = [
        ("zip half rgba", include_bytes!("fixtures/images/cv_zip_half_rgba.exr"), 4, Sample::F16),
        ("rle float y", include_bytes!("fixtures/images/cv_rle_float_y.exr"), 1, Sample::F32),
        ("none float rgb", include_bytes!("fixtures/images/cv_none_float_rgb.exr"), 3, Sample::F32),
        ("zips half rgb", include_bytes!("fixtures/images/cv_zips_half_rgb.exr"), 3, Sample::F16),
    ];
    for (name, file, channels, sample) in cases {
        let (desc, pixels) = decode_image(file).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(desc, ImageDesc::new(6, 4, channels, sample), "{name}");
        let mut expected = Vec::new();
        for y in 0..4 {
            for x in 0..6 {
                for c in 0..channels as usize {
                    let v = fixture_value(x, y, c);
                    if sample == Sample::F16 {
                        expected.extend_from_slice(&half(v).to_le_bytes());
                    } else {
                        expected.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        assert_eq!(pixels, expected, "{name}");
    }
    match decode_image(include_bytes!("fixtures/images/cv_piz_half_rgb.exr")) {
        Err(Error::Value(m)) => assert!(m.contains("PIZ"), "{m}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn hdr_files_from_another_writer() {
    // 9 wide: run-length coded scanlines
    let (desc, pixels) = decode_image(include_bytes!("fixtures/images/cv_rle.hdr")).unwrap();
    assert_eq!(desc, ImageDesc::new(9, 3, 3, Sample::F32));
    for (i, p) in floats(&pixels).chunks(3).enumerate() {
        let (x, y) = (i % 9, i / 9);
        let expected = [(x + 1) as f32 * 0.5, 0.25 * (y + 1) as f32, 8.0];
        for c in 0..3 {
            assert!((p[c] - expected[c]).abs() <= 8.0 / 128.0, "({x}, {y}): {p:?} {expected:?}");
        }
    }
    // 6 wide: flat pixels
    let (desc, pixels) = decode_image(include_bytes!("fixtures/images/cv_flat.hdr")).unwrap();
    assert_eq!(desc, ImageDesc::new(6, 4, 3, Sample::F32));
    for (i, p) in floats(&pixels).chunks(3).enumerate() {
        for c in 0..3 {
            let expected = fixture_value(i % 6, i / 6, c);
            assert!((p[c] - expected).abs() <= 4.0 / 128.0, "pixel {i}: {p:?}");
        }
    }
}

/// With COMPUSHADY_TEST_KEEP_IMAGES=<dir>, the files this test writes are kept there, to be
/// opened with other programs.
fn kept(name: &str) -> (PathBuf, bool) {
    match std::env::var_os("COMPUSHADY_TEST_KEEP_IMAGES") {
        Some(dir) => (PathBuf::from(dir).join(name), true),
        None => (tmp(name), false),
    }
}

#[test]
fn exr_and_hdr_files_written_here() {
    let rgba = ImageDesc::new(6, 4, 4, Sample::F16);
    let mut halves = Vec::new();
    let mut rgb = Vec::new();
    for y in 0..4 {
        for x in 0..6 {
            for c in 0..4 {
                halves.extend_from_slice(&half(fixture_value(x, y, c)).to_le_bytes());
                if c < 3 {
                    rgb.extend_from_slice(&fixture_value(x, y, c).to_le_bytes());
                }
            }
        }
    }
    let rgb_desc = ImageDesc::new(6, 4, 3, Sample::F32);
    for (name, data, desc, enc) in [
        ("cs_zip_half_rgba.exr", &halves, rgba, None),
        ("cs_rle_half_rgba.exr", &halves, rgba, Some(Encoding::Exr { compression: ExrCompression::Rle })),
        ("cs_none_float_rgb.exr", &rgb, rgb_desc, Some(Encoding::Exr { compression: ExrCompression::None })),
        ("cs_zips_float_rgb.exr", &rgb, rgb_desc, Some(Encoding::Exr { compression: ExrCompression::Zips })),
    ] {
        let (path, keep) = kept(name);
        save_image(&path, data, &desc, enc).unwrap();
        assert_eq!(load_image(&path).unwrap(), (desc, data.clone()), "{name}");
        if !keep {
            std::fs::remove_file(&path).unwrap();
        }
    }
    let (path, keep) = kept("cs_rgb.hdr");
    save_image(&path, &rgb, &rgb_desc, None).unwrap();
    let (desc, back) = load_image(&path).unwrap();
    assert_eq!(desc, rgb_desc);
    for (a, b) in floats(&back).iter().zip(floats(&rgb)) {
        assert!((a - b).abs() <= 4.0 / 128.0, "{a} {b}");
    }
    if !keep {
        std::fs::remove_file(&path).unwrap();
    }
    assert!(matches!(save_image(tmp("x.dds"), &rgb, &rgb_desc, None), Err(Error::Value(m)) if m.contains("save_texture")));
}

#[test]
fn float_textures_save_as_exr_and_hdr() {
    for device in devices() {
        for format in [Format::R16G16B16A16_FLOAT, Format::R32G32B32A32_FLOAT, Format::R32_FLOAT, Format::R32G32B32A32_UINT] {
            let t = device.create_texture(TextureDesc::d2(33, 5, format)).unwrap();
            let (channels, sample, _) = image_layout(format).unwrap();
            // finite, positive floats (for the HDR case below), any bits for integers
            let mut data = Vec::new();
            for i in 0..33 * 5 * channels {
                let v = (i % 61) as f32 * 0.125;
                match sample {
                    Sample::F16 => data.extend_from_slice(&half(v).to_le_bytes()),
                    Sample::F32 => data.extend_from_slice(&v.to_le_bytes()),
                    _ => data.extend_from_slice(&i.wrapping_mul(2654435761).to_le_bytes()),
                }
            }
            upload(&device, &t, &data);
            let what = format!("{:?} {}", device.backend(), format.name().unwrap());
            let path = tmp(&format!("{}.exr", format.name().unwrap()));
            save_texture(&path, &t, None).unwrap();
            assert_eq!(load_image(&path).unwrap(), (ImageDesc::new(33, 5, channels, sample), data.clone()), "{what}");
            let back = load_texture(&device, &path, Some(format)).unwrap();
            let rb = tmp(&format!("{}-exr-back.bin", format.name().unwrap()));
            save_binary(&rb, &back).unwrap();
            assert_eq!(std::fs::read(&rb).unwrap(), data, "{what} load_texture");
            std::fs::remove_file(&path).unwrap();
            std::fs::remove_file(&rb).unwrap();

            // Radiance HDR: three float channels, alpha dropped
            let path = tmp(&format!("{}.hdr", format.name().unwrap()));
            if !(channels == 4 && sample.is_float()) {
                assert!(matches!(save_texture(&path, &t, None), Err(Error::Value(_))), "{what}");
                assert!(!path.exists());
                continue;
            }
            save_texture(&path, &t, None).unwrap();
            let (desc, pixels) = load_image(&path).unwrap();
            assert_eq!(desc, ImageDesc::new(33, 5, 3, Sample::F32), "{what}");
            for (i, p) in floats(&pixels).chunks(3).enumerate() {
                for c in 0..3 {
                    let expected = ((i * 4 + c) % 61) as f32 * 0.125;
                    assert!((p[c] - expected).abs() <= 7.5 / 128.0, "{what} pixel {i}: {p:?}");
                }
            }
            // loads as a four-channel float texture with opaque alpha
            let back = load_texture(&device, &path, None).unwrap();
            assert_eq!(back.info().texture.unwrap().format, Format::R32G32B32A32_FLOAT, "{what}");
            std::fs::remove_file(&path).unwrap();
        }
    }
}
