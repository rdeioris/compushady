//! Shared by the GPU tests. They run with one of two switches: COMPUSHADY_HTML_GPU=1 (the
//! GPUs; never on the Windows development machine: its GPU is in use), or
//! COMPUSHADY_HTML_WARP=1 (D3D12's software adapter alone, which leaves the GPU alone).
//! COMPUSHADY_TEST_BACKEND picks one backend for the first, COMPUSHADY_TEST_DEBUG=1 turns on
//! validation (checked by `clean`) for both.
#![allow(dead_code)]

use compushady::{
    AdapterSelector, BackendKind, BackendOptions, BufferDesc, CopyRegion, Device, Format, HeapType,
    Texture, TextureDesc,
};

/// D3D12's software adapter (WARP). The adapters are asked for one by one from the last.
/// No GPU is touched only as long as the software adapter is listed last and passes the
/// backend's feature level probe; otherwise the search goes on to the adapter before it, which
/// is probed, not opened. `None` when that one is a GPU.
fn software(debug: bool) -> Option<Device> {
    for index in (0..16).rev() {
        let options = BackendOptions {
            debug,
            adapter: Some(AdapterSelector::Index(index)),
            ..Default::default()
        };
        let devices = Device::discover_with(BackendKind::D3D12, options).ok()?;
        if let Some(device) = devices.into_iter().next() {
            return (!device.info().is_hardware).then_some(device);
        }
    }
    None
}

pub fn devices() -> Vec<Device> {
    if std::env::var("COMPUSHADY_HTML_WARP").as_deref() == Ok("1") {
        let debug = std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() == Ok("1");
        let device = software(debug).expect("COMPUSHADY_HTML_WARP=1 but no D3D12 software adapter");
        eprintln!("GPU tests: running on D3D12, {}", device.info().name);
        return vec![device];
    }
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
        .filter(|m| {
            m.contains("VUID-")
                || m.contains("SYNC-HAZARD")
                || m.contains("ERROR")
                || m.contains("CORRUPTION")
        })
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

/// A render target of another format, or `None` (and a line printed) when the device cannot
/// render to it with blending.
pub fn target_format(device: &Device, width: u32, height: u32, format: Format) -> Option<Texture> {
    let caps = device.format_caps(format);
    if !(caps.render && caps.blend) {
        eprintln!(
            "{:?}: {format:?} skipped (render {}, blend {})",
            device.backend(),
            caps.render,
            caps.blend
        );
        return None;
    }
    Some(
        device
            .create_texture(TextureDesc::d2(width, height, format))
            .unwrap(),
    )
}

/// The texture as tight RGBA8 rows, top to bottom.
pub fn read(device: &Device, texture: &Texture) -> Vec<u8> {
    read_bytes(device, texture, 4)
}

/// The texture as tight rows of `bytes_per_pixel`, top to bottom.
pub fn read_bytes(device: &Device, texture: &Texture, bytes_per_pixel: u32) -> Vec<u8> {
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
            bytes_per_pixel,
        )
        .unwrap()
}

/// An IEEE half float, little endian, as f32.
pub fn half(bytes: [u8; 2]) -> f32 {
    let bits = u16::from_le_bytes(bytes) as u32;
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = (bits & 0x3ff) as f32;
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

pub fn pixel(data: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

pub fn near(a: [u8; 4], b: [u8; 4], tolerance: u8) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= tolerance)
}
