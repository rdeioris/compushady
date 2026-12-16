//! Swapchain colour spaces and present modes, on real windows: `cargo test -p compushady --features utils-window
//! --test swapchain`. Not a libtest binary (`harness = false`): the event loop wants the main
//! thread. `COMPUSHADY_TEST_BACKEND` restricts the backends; without a display the run says so
//! and passes. `COMPUSHADY_TEST_KMS=1` (Linux console, the display must be free) first runs the
//! same checks straight on the display through DRM/KMS.

mod debug_common;

use compushady::utils::window::{App, WindowDesc};
use compushady::*;

const FRAMES: usize = 30;

/// ST 2084 (PQ) code of a luminance in nits.
fn pq(nits: f32) -> f32 {
    let y = (nits / 10000.0).clamp(0.0, 1.0);
    let (m1, m2, c1, c2, c3) = (0.1593017578125f32, 78.84375f32, 0.8359375f32, 18.8515625f32, 18.6875f32);
    let p = y.powf(m1);
    ((c1 + c2 * p) / (1.0 + c3 * p)).powf(m2)
}

fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    let (sign, exp, mant) = ((bits >> 16) & 0x8000, ((bits >> 23) & 0xFF) as i32 - 127 + 15, bits & 0x7F_FFFF);
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        (sign | 0x7C00) as u16
    } else {
        (sign | (exp as u32) << 10 | mant >> 13) as u16
    }
}

/// One texel of `format`: SDR white, or with `bright` 1000 nits in `space`.
fn texel(format: Format, space: ColorSpace, bright: bool) -> Vec<u8> {
    match (format, space) {
        (Format::R16G16B16A16_FLOAT, ColorSpace::Hdr10Pq) => {
            let v = half(pq(if bright { 1000.0 } else { 100.0 }));
            [v, v, v, half(1.0)].iter().flat_map(|h| h.to_le_bytes()).collect()
        }
        (Format::R16G16B16A16_FLOAT, _) => {
            // scRGB: 1.0 is 80 nits
            let v = half(if bright { 12.5 } else { 1.0 });
            [v, v, v, half(1.0)].iter().flat_map(|h| h.to_le_bytes()).collect()
        }
        (Format::R10G10B10A2_UNORM, _) => {
            let v = if space == ColorSpace::Hdr10Pq { (pq(if bright { 1000.0 } else { 100.0 }) * 1023.0) as u32 } else { 1023 };
            (v | v << 10 | v << 20 | 3 << 30).to_le_bytes().to_vec()
        }
        _ => vec![0xFF; format.pixel_size().unwrap() as usize],
    }
}

/// A 64x64 texture: SDR white with a bright square in the middle.
fn picture(device: &Device, format: Format, space: ColorSpace) -> Texture {
    let texture = device.create_texture(TextureDesc::d2(64, 64, format)).unwrap();
    let (white, bright) = (texel(format, space, false), texel(format, space, true));
    let data: Vec<u8> = (0..64 * 64).flat_map(|i| if (16..48).contains(&(i % 64)) && (16..48).contains(&(i / 64)) { bright.clone() } else { white.clone() }).collect();
    let l = texture.plane_layout(0, Plane::All).unwrap();
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(&data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
    up.copy_to(&texture, &CopyRegion::default()).unwrap();
    texture
}

fn desc(format: Format, color_space: Option<ColorSpace>) -> WindowDesc {
    WindowDesc { title: format!("{} {color_space:?}", format.name().unwrap()), width: 256, height: 256, format, color_space, ..Default::default() }
}

fn run(app: &mut App, device: &Device) {
    let backend = device.backend();
    // 3. no colour space: SDR, whatever the display
    let id = app.create_window(device, &desc(Format::B8G8R8A8_UNORM, None)).unwrap();
    let window = app.window(id).unwrap();
    let swapchain = window.swapchain().unwrap();
    assert_eq!(swapchain.color_space(), ColorSpace::Srgb, "{backend:?}");
    // 5. the display's description never fails
    let info = swapchain.display_info();
    println!("{backend:?}: display {info:?}");
    if backend == BackendKind::Vulkan && cfg!(not(windows)) {
        // nothing tells Vulkan the display's mode there: it is the swapchain's
        assert!(!info.hdr);
    }
    // an SDR swapchain takes no metadata
    assert!(matches!(swapchain.set_hdr_metadata(&HdrMetadata::default()), Err(Error::Unsupported(_))));
    // 1. what the surface lists
    let pairs = window.surface_formats().unwrap();
    println!("{backend:?}: surface formats {pairs:?}");
    assert!(pairs.iter().any(|(_, space)| *space == ColorSpace::Srgb), "{backend:?}: no sRGB pair in {pairs:?}");
    app.window_mut(id).unwrap().close();
    app.poll().unwrap();

    for &(format, space) in &pairs {
        if format.pixel_size().is_none() || device.create_texture(TextureDesc::d2(4, 4, format)).is_err() {
            continue;
        }
        let id = app.create_window(device, &desc(format, Some(space))).unwrap_or_else(|e| panic!("{backend:?} {format:?} {space:?}: {e}"));
        let texture = picture(device, format, space);
        let swapchain = app.window(id).unwrap().swapchain().unwrap();
        assert_eq!((swapchain.format(), swapchain.color_space()), (format, space), "{backend:?}");
        if space != ColorSpace::Srgb {
            // 4. HDR: metadata is taken, and nothing is converted
            // Vulkan and wgpu list what the driver takes, HDR mode or not; the others ask the display
            let hdr = swapchain.display_info().hdr;
            assert!(hdr || matches!(backend, BackendKind::Vulkan | BackendKind::Wgpu), "{backend:?} lists {space:?} on a display that is not HDR");
            if !hdr {
                println!("{backend:?}: {space:?} is listed although the display is not in HDR mode");
            }
            match swapchain.set_hdr_metadata(&HdrMetadata { max_mastering_luminance: 1000.0, max_content_light_level: 1000.0, ..Default::default() }) {
                Ok(()) => assert_ne!(backend, BackendKind::Wgpu),
                // Vulkan without VK_EXT_hdr_metadata, and wgpu (it sends none)
                Err(Error::Unsupported(why)) => println!("{backend:?}: no HDR metadata: {why}"),
                Err(e) => panic!("{backend:?} {space:?}: {e}"),
            }
            let sdr = picture(device, Format::B8G8R8A8_UNORM, ColorSpace::Srgb);
            assert!(matches!(swapchain.present(&sdr, 0, 0), Err(Error::Value(_))), "{backend:?} {space:?} converted an SDR texture");
        }
        for _ in 0..FRAMES {
            if !app.poll().unwrap() {
                return;
            }
            let Some(window) = app.window(id) else { break };
            window.present(&texture, 96, 96).unwrap_or_else(|e| panic!("{backend:?} {format:?} {space:?}: {e}"));
        }
        if let Some(window) = app.window_mut(id) {
            window.close();
        }
        app.poll().unwrap();
        println!("{backend:?}: {} {space:?} ok", format.name().unwrap());
    }
    if !pairs.iter().any(|(_, space)| *space != ColorSpace::Srgb) {
        println!("{backend:?}: HDR skipped (the display lists no HDR colour space)");
    }

    // 2. a pair the surface does not list
    for (format, space) in [(Format::R16G16B16A16_FLOAT, ColorSpace::ScRgbLinear), (Format::R10G10B10A2_UNORM, ColorSpace::Hdr10Pq), (Format::B8G8R8A8_UNORM, ColorSpace::Hdr10Pq)] {
        if pairs.contains(&(format, space)) {
            continue;
        }
        match app.create_window(device, &desc(format, Some(space))) {
            Err(Error::Unsupported(why)) => assert!(why.contains(format.name().unwrap()), "{why}"),
            Err(e) => panic!("{backend:?} {format:?} {space:?}: {e}"),
            Ok(_) => panic!("{backend:?} made an unlisted {format:?} {space:?} swapchain"),
        }
    }

    // 3. the D3D12 legacy: R10G10B10A2 alone is HDR10 where the display takes it, SDR elsewhere
    if backend == BackendKind::D3D12 {
        let id = app.create_window(device, &desc(Format::R10G10B10A2_UNORM, None)).unwrap();
        let space = app.window(id).unwrap().swapchain().unwrap().color_space();
        println!("{backend:?}: R10G10B10A2_UNORM alone is {space:?}");
        assert_ne!(space, ColorSpace::ScRgbLinear);
        if pairs.contains(&(Format::R10G10B10A2_UNORM, ColorSpace::Hdr10Pq)) {
            assert_eq!(space, ColorSpace::Hdr10Pq);
        }
        app.window_mut(id).unwrap().close();
        app.poll().unwrap();
    }
}

/// Straight on the display: every listed pair presents, HDR10 only where the display's EDID
/// declares it.
#[cfg(all(target_os = "linux", feature = "kms"))]
fn kms() {
    use compushady::raw_window_handle::{DrmDisplayHandle, DrmWindowHandle, RawDisplayHandle, RawWindowHandle};
    if std::env::var("COMPUSHADY_TEST_KMS").is_ok_and(|v| v == "1") {
        let Some(device) = BackendKind::for_tests().contains(&BackendKind::Vulkan).then(|| Device::best(BackendKind::Vulkan).ok()).flatten() else {
            return println!("kms: skipped, no vulkan device");
        };
        let (display, window) = (RawDisplayHandle::Drm(DrmDisplayHandle::new(-1)), RawWindowHandle::Drm(DrmWindowHandle::new(0)));
        let pairs = unsafe { device.surface_formats(display, window) }.unwrap();
        println!("kms: surface formats {pairs:?}");
        assert!(pairs.contains(&(Format::B8G8R8A8_UNORM, ColorSpace::Srgb)) && pairs.contains(&(Format::R8G8B8A8_UNORM, ColorSpace::Srgb)));
        let hdr10 = (Format::R10G10B10A2_UNORM, ColorSpace::Hdr10Pq);
        for &(format, space) in &pairs {
            let desc = SwapchainDesc { format, color_space: Some(space), ..Default::default() };
            let swapchain = unsafe { device.create_swapchain(display, window, desc) }.unwrap_or_else(|e| panic!("kms {format:?} {space:?}: {e}"));
            assert_eq!((swapchain.format(), swapchain.color_space()), (format, space));
            // nothing is shown yet: the display is as it was
            assert!(!swapchain.display_info().hdr);
            let texture = picture(&device, format, space);
            if space.is_hdr() {
                swapchain.set_hdr_metadata(&HdrMetadata { max_mastering_luminance: 1000.0, max_content_light_level: 1000.0, ..Default::default() }).unwrap();
                let sdr = picture(&device, Format::B8G8R8A8_UNORM, ColorSpace::Srgb);
                assert!(matches!(swapchain.present(&sdr, 0, 0), Err(Error::Value(_))), "kms {space:?} converted an SDR texture");
            } else {
                assert!(matches!(swapchain.set_hdr_metadata(&HdrMetadata::default()), Err(Error::Unsupported(_))));
            }
            for frame in 0..FRAMES {
                swapchain.present(&texture, 96, 96).unwrap_or_else(|e| panic!("kms {format:?} {space:?}: {e}"));
                if frame == FRAMES / 2 && space.is_hdr() {
                    // while frames are shown too
                    swapchain.set_hdr_metadata(&HdrMetadata { max_content_light_level: 600.0, ..Default::default() }).unwrap();
                }
            }
            let info = swapchain.display_info();
            println!("kms: {} {space:?} ok, display {info:?}", format.name().unwrap());
            assert_eq!(info.hdr, space.is_hdr());
        }
        if !pairs.contains(&hdr10) {
            println!("kms: HDR skipped (the display does not declare HDR10)");
            let desc = SwapchainDesc { format: hdr10.0, color_space: Some(hdr10.1), ..Default::default() };
            match unsafe { device.create_swapchain(display, window, desc) } {
                Err(Error::Unsupported(why)) => assert!(why.contains("R10G10B10A2_UNORM"), "{why}"),
                Err(e) => panic!("kms HDR10: {e}"),
                Ok(_) => panic!("kms made an unlisted HDR10 swapchain"),
            }
        }
        // scRGB is never scanned out
        let desc = SwapchainDesc { format: Format::R16G16B16A16_FLOAT, color_space: Some(ColorSpace::ScRgbLinear), ..Default::default() };
        assert!(matches!(unsafe { device.create_swapchain(display, window, desc) }, Err(Error::Unsupported(_))));
        println!("kms: ok");
    }
}

#[cfg(not(all(target_os = "linux", feature = "kms")))]
fn kms() {}

/// Presents per second of a window in `mode`, over `frames` frames after a warm-up.
fn rate(app: &mut App, device: &Device, mode: PresentMode, frames: usize) -> Option<f64> {
    let backend = device.backend();
    let window = WindowDesc { title: format!("{backend:?} {}", mode.name()), width: 256, height: 256, present_mode: mode, ..Default::default() };
    let id = app.create_window(device, &window).unwrap_or_else(|e| panic!("{backend:?} {mode:?}: {e}"));
    assert_eq!(app.window(id).unwrap().swapchain().unwrap().present_mode(), mode, "{backend:?}");
    let texture = picture(device, Format::B8G8R8A8_UNORM, ColorSpace::Srgb);
    let mut start = std::time::Instant::now();
    for frame in 0..frames + 10 {
        if !app.poll().unwrap() {
            return None;
        }
        if frame == 10 {
            start = std::time::Instant::now();
        }
        app.window(id)?.present(&texture, 96, 96).unwrap_or_else(|e| panic!("{backend:?} {mode:?}: {e}"));
    }
    let rate = frames as f64 / start.elapsed().as_secs_f64();
    app.window_mut(id)?.close();
    app.poll().unwrap();
    Some(rate)
}

/// Present modes: vsync everywhere, the others where listed and an error where not. With
/// `COMPUSHADY_TEST_PRESENT_RATES=1` the modes that do not wait must outrun vsync (a display
/// and a GPU are needed for that to be true: not a software rasteriser, not a hidden session).
fn present_modes(app: &mut App, device: &Device) {
    let backend = device.backend();
    let id = app.create_window(device, &WindowDesc { width: 256, height: 256, ..Default::default() }).unwrap();
    let window = app.window(id).unwrap();
    assert_eq!(window.swapchain().unwrap().present_mode(), PresentMode::Vsync, "{backend:?}: the default");
    let modes = window.surface_present_modes().unwrap();
    println!("{backend:?}: present modes {modes:?}");
    assert!(modes.contains(&PresentMode::Vsync), "{backend:?}: no vsync in {modes:?}");
    app.window_mut(id).unwrap().close();
    app.poll().unwrap();

    let strict = std::env::var("COMPUSHADY_TEST_PRESENT_RATES").is_ok_and(|v| v == "1");
    let Some(vsync) = rate(app, device, PresentMode::Vsync, 60) else { return };
    println!("{backend:?}: vsync {vsync:.0} presents per second");
    for mode in [PresentMode::Immediate, PresentMode::Mailbox] {
        if !modes.contains(&mode) {
            // never replaced by another mode
            match app.create_window(device, &WindowDesc { width: 256, height: 256, present_mode: mode, ..Default::default() }) {
                Err(Error::Unsupported(why)) => assert!(why.contains(mode.name()), "{why}"),
                Err(e) => panic!("{backend:?} {mode:?}: {e}"),
                Ok(_) => panic!("{backend:?} made an unlisted {mode:?} swapchain"),
            }
            println!("{backend:?}: {} is not listed, and refused", mode.name());
            continue;
        }
        let Some(free) = rate(app, device, mode, 600) else { return };
        println!("{backend:?}: {} {free:.0} presents per second ({:.1} times vsync)", mode.name(), free / vsync);
        if strict {
            assert!(free > vsync * 1.5, "{backend:?}: {} presents at {free:.0} per second, vsync at {vsync:.0}", mode.name());
        }
    }
}

fn main() {
    kms();
    let mut app = match App::new() {
        Ok(app) => app,
        Err(e) => {
            println!("swapchain: skipped, no display ({e})");
            return;
        }
    };
    for device in debug_common::devices() {
        run(&mut app, &device);
        present_modes(&mut app, &device);
    }
    println!("swapchain: ok");
}
