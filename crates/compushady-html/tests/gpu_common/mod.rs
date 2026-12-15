//! Shared by the GPU tests. They only run with COMPUSHADY_HTML_GPU=1 (never on the Windows
//! development machine: its GPU is in use). COMPUSHADY_TEST_BACKEND picks one backend,
//! COMPUSHADY_TEST_DEBUG=1 turns on validation (checked by `clean`).
#![allow(dead_code)]

use compushady::{
    BackendKind, BackendOptions, BufferDesc, CopyRegion, Device, Format, HeapType, Texture,
    TextureDesc,
};

pub fn devices() -> Vec<Device> {
    if std::env::var("COMPUSHADY_HTML_GPU").as_deref() != Ok("1") {
        eprintln!("GPU tests skipped: set COMPUSHADY_HTML_GPU=1 to run them");
        return Vec::new();
    }
    let only = std::env::var("COMPUSHADY_TEST_BACKEND")
        .ok()
        .and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() == Ok("1");
    let devices: Vec<Device> = BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| {
            if debug {
                let options = BackendOptions {
                    debug: true,
                    ..Default::default()
                };
                Device::pick_best(Device::discover_with(b, options).ok()?).ok()
            } else {
                Device::best(b).ok()
            }
        })
        .filter(|d| {
            let usable = d.capabilities().rasterizer && d.capabilities().push_constants;
            if !usable {
                eprintln!(
                    "GPU tests: {:?} skipped (no rasterizer or no push constants)",
                    d.backend()
                );
            }
            usable
        })
        .collect();
    assert!(
        !devices.is_empty(),
        "COMPUSHADY_HTML_GPU=1 but no usable device"
    );
    for device in &devices {
        eprintln!("GPU tests: running on {:?}", device.backend());
    }
    devices
}

/// Prints what the validation layers reported (debug devices only) and fails on errors.
pub fn clean(device: &Device) {
    let messages = device.debug_messages();
    for m in &messages {
        eprintln!("{:?} validation: {m}", device.backend());
    }
    let errors: Vec<&String> = messages
        .iter()
        .filter(|m| m.contains("VUID-") || m.contains("SYNC-HAZARD") || m.contains("ERROR"))
        .collect();
    assert!(
        errors.is_empty(),
        "{:?} validation reports:\n{errors:#?}",
        device.backend()
    );
}

pub fn target(device: &Device, width: u32, height: u32) -> Texture {
    device
        .create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))
        .unwrap()
}

/// The texture as tight RGBA8 rows, top to bottom.
pub fn read(device: &Device, texture: &Texture) -> Vec<u8> {
    let readback = device
        .create_buffer(BufferDesc {
            size: texture.size(),
            heap_type: HeapType::Readback,
            ..Default::default()
        })
        .unwrap();
    texture.copy_to(&readback, &CopyRegion::default()).unwrap();
    readback
        .readback2d(
            texture.row_pitch(),
            texture.info().width(),
            texture.info().height(),
            4,
        )
        .unwrap()
}

pub fn pixel(data: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

pub fn near(a: [u8; 4], b: [u8; 4], tolerance: u8) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= tolerance)
}
