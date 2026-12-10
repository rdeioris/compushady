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

fn filled(desc: TextureFileDesc) -> TextureFile {
    let mut file = TextureFile::new(desc).unwrap();
    for mip in 0..desc.mips {
        for layer in 0..desc.layers {
            for (i, b) in file.subresource_mut(mip, layer).iter_mut().enumerate() {
                *b = (i * 7 + mip as usize * 31 + layer as usize * 101 + 1) as u8;
            }
        }
    }
    file
}

/// Files written by Pillow from an 8x4 image whose (x, y) is
/// (x*30+y, x+y*60, x*y*9, 255-x*20), each modulo 256.
#[test]
fn dds_files_from_another_writer() {
    let fixture = |name: &str| std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images").join(name)).unwrap();
    let pixel = |x: u32, y: u32| [(x * 30 + y) as u8, (x + y * 60) as u8, (x * y * 9) as u8, (255 - x * 20) as u8];
    // legacy masks: B, G, R, A in memory
    let file = decode_texture_file(&fixture("pil_rgba.dds")).unwrap();
    assert_eq!(*file.desc(), TextureFileDesc::d2(8, 4, Format::B8G8R8A8_UNORM));
    for (i, p) in file.subresource(0, 0).chunks_exact(4).enumerate() {
        let [r, g, b, a] = pixel(i as u32 % 8, i as u32 / 8);
        assert_eq!(p, [b, g, r, a], "pixel {i}");
    }
    // and as an image it is RGBA again
    let (desc, pixels) = decode_image(&fixture("pil_rgba.dds")).unwrap();
    assert_eq!((desc.width, desc.height, desc.channels), (8, 4, 4));
    assert_eq!(pixels[4..8], pixel(1, 0));
    let file = decode_texture_file(&fixture("pil_l.dds")).unwrap();
    assert_eq!(*file.desc(), TextureFileDesc::d2(8, 4, Format::R8_UNORM));
    assert_eq!(file.subresource(0, 0)[..4], [0, 10, 19, 29]);
    // block-compressed: the blocks are the file's, two 4x4 blocks
    for (name, format, block) in [("pil_dxt1.dds", Format::BC1_UNORM, 8), ("pil_dxt5.dds", Format::BC3_UNORM, 16), ("pil_bc3_dx10.dds", Format::BC3_UNORM, 16)] {
        let bytes = fixture(name);
        let file = decode_texture_file(&bytes).unwrap();
        assert_eq!(*file.desc(), TextureFileDesc::d2(8, 4, format), "{name}");
        assert_eq!(file.subresource(0, 0), &bytes[bytes.len() - 2 * block..], "{name}");
        for cut in [bytes.len() / 4, bytes.len() / 2, bytes.len() - 1] {
            assert!(matches!(decode_texture_file(&bytes[..cut]), Err(Error::Value(_))), "{name} cut at {cut}");
        }
    }
    assert!(matches!(decode_texture_file(&fixture("pil_rgb24.dds")), Err(Error::Value(m)) if m.contains("24-bit")));
}

#[test]
fn first_image_of_a_texture_file() {
    let mut file = TextureFile::new(TextureFileDesc { mips: 2, layers: 2, ..TextureFileDesc::d2(2, 2, Format::B8G8R8A8_UNORM) }).unwrap();
    file.subresource_mut(0, 0).copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    for enc in [TextureEncoding::Dds, TextureEncoding::Ktx2] {
        let mut bytes = Vec::new();
        encode_texture_file(&mut bytes, &file, enc).unwrap();
        let (desc, pixels) = decode_image(&bytes).unwrap();
        assert_eq!((desc.width, desc.height, desc.channels, desc.sample), (2, 2, 4, Sample::U8));
        assert_eq!(pixels, [3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 16]);
        assert_eq!(decode_texture_file(&bytes).unwrap(), file);
    }
    let bc = TextureFile::new(TextureFileDesc::d2(4, 4, Format::BC1_UNORM)).unwrap();
    let mut bytes = Vec::new();
    encode_texture_file(&mut bytes, &bc, TextureEncoding::Dds).unwrap();
    assert!(matches!(decode_image(&bytes), Err(Error::Value(m)) if m.contains("load_texture_file")));
    // no file is left behind by a refused save
    let path = tmp("etc.dds");
    let etc = TextureFile::new(TextureFileDesc::d2(4, 4, Format::ETC2_R8G8B8_UNORM)).unwrap();
    assert!(matches!(save_texture_file(&path, &etc, None), Err(Error::Value(_))));
    assert!(!path.exists());
    assert!(matches!(save_texture_file(tmp("x.bin"), &bc, None), Err(Error::Value(m)) if m.contains(".ktx2")));
    assert!(matches!(load_texture_file(tmp("missing.dds")), Err(Error::Io(_))));
}

#[test]
fn whole_textures_save_as_dds_and_ktx2() {
    let d2 = TextureFileDesc::d2;
    let shapes = [
        TextureFileDesc { mips: 4, layers: 3, ..d2(20, 12, Format::R8G8B8A8_UNORM) },
        TextureFileDesc { mips: 2, layers: 6, cube: true, ..d2(8, 8, Format::R16G16B16A16_FLOAT) },
        TextureFileDesc { dimension: TextureDimension::D3, depth: 5, mips: 3, ..d2(6, 4, Format::R8_UNORM) },
        // one mip: WebGPU has no mipmapped 1D textures
        TextureFileDesc { dimension: TextureDimension::D1, ..d2(7, 1, Format::R32_FLOAT) },
        TextureFileDesc { mips: 4, layers: 2, ..d2(12, 8, Format::BC1_UNORM) },
        TextureFileDesc { mips: 2, ..d2(8, 8, Format::BC7_UNORM_SRGB) },
    ];
    for device in devices() {
        for (i, desc) in shapes.into_iter().enumerate() {
            let file = filled(desc);
            let texture = match load_texture_from(&device, &file, None) {
                Ok(t) => t,
                // a device without the BC formats
                Err(e) if desc.format.is_compressed() => {
                    eprintln!("{:?}: skipping {}: {e}", device.backend(), desc.format.name().unwrap());
                    continue;
                }
                Err(e) => panic!("{:?} {desc:?}: {e}", device.backend()),
            };
            let info = texture.info().texture.unwrap();
            assert_eq!((info.dimension, info.format, info.width, info.height, info.depth, info.slices, info.mips), (desc.dimension, desc.format, desc.width, desc.height, desc.depth, desc.layers, desc.mips));
            for (ext, enc) in [("dds", TextureEncoding::Dds), ("ktx2", TextureEncoding::Ktx2)] {
                // by extension, then through a second texture with the encoding given
                let (path, keep) = kept(&format!("texture{i}.{ext}"));
                if desc.cube {
                    save_texture_as(&path, &texture, enc, true).unwrap();
                } else {
                    save_texture(&path, &texture, None).unwrap();
                }
                assert_eq!(load_texture_file(&path).unwrap(), file, "{:?} {desc:?} {ext}", device.backend());
                let again = load_texture(&device, &path, None).unwrap();
                let other = tmp(&format!("again{i}.bin"));
                save_texture_as(&other, &again, enc, desc.cube).unwrap();
                assert_eq!(load_texture_file(&other).unwrap(), file, "{:?} {desc:?} {ext}", device.backend());
                std::fs::remove_file(&other).unwrap();
                if !keep {
                    std::fs::remove_file(&path).unwrap();
                }
            }
        }
        // the format asked for: the file's, or its sRGB twin
        let path = tmp("twin.dds");
        save_texture_file(&path, &filled(d2(4, 4, Format::R8G8B8A8_UNORM)), None).unwrap();
        let srgb = load_texture(&device, &path, Some(Format::R8G8B8A8_UNORM_SRGB)).unwrap();
        assert_eq!(srgb.info().texture.unwrap().format, Format::R8G8B8A8_UNORM_SRGB);
        assert!(matches!(load_texture(&device, &path, Some(Format::R8_UNORM)), Err(Error::Value(_))));
        std::fs::remove_file(&path).unwrap();
        // images still want a 2D texture; a cube wants 6 square slices
        let volume = device.create_texture(TextureDesc::d3(4, 4, 2, Format::R8_UNORM)).unwrap();
        assert!(matches!(save_texture(tmp("volume.png"), &volume, None), Err(Error::Value(_))));
        assert!(matches!(save_texture_as(tmp("volume.ktx2"), &volume, TextureEncoding::Ktx2, true), Err(Error::Value(_))));
        let buffer = device.create_buffer(BufferDesc { size: 16, ..Default::default() }).unwrap();
        assert!(matches!(save_texture_as(tmp("buffer.dds"), &buffer, TextureEncoding::Dds, false), Err(Error::Value(_))));
    }
}
