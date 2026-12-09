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
