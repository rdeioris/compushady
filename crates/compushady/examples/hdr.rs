//! An HDR test card in a window: an SDR grey ramp, patches of known luminance (80 to 4000 nits),
//! colour bars at 1000 nits and a pulsing highlight. On an SDR swapchain everything above SDR
//! white clips, so the patches from 200 nits up all look the same; on an HDR one they step up in
//! brightness until the display's peak.
//!
//! `--space scrgb|hdr10|srgb` picks the colour space: without it the first HDR one the window's
//! display lists is used, scRGB before HDR10, and sRGB when it lists none (on Windows: switch HDR
//! on in the display settings). `--frames N` exits after N frames; `--backend vulkan|d3d12|metal`.
//! Escape closes the window.
//!
//! The shader works in nits and encodes them for the colour space itself: compushady does no
//! tone mapping.

use std::time::Instant;

use compushady::utils::window::{App, Key, WindowDesc};
use compushady::*;

const SHADER: &str = include_str!("../../../examples/hdr.hlsl");

/// The window format, the SPIR-V image format and the shader's mode of a colour space.
fn setup(space: ColorSpace) -> (Format, &'static str, u32) {
    match space {
        ColorSpace::Srgb => (Format::R8G8B8A8_UNORM, "rgba8", 0),
        ColorSpace::ScRgbLinear => (Format::R16G16B16A16_FLOAT, "rgba16f", 1),
        ColorSpace::Hdr10Pq => (Format::R10G10B10A2_UNORM, "rgb10_a2", 2),
    }
}

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

fn main() -> Result<()> {
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let mut app = App::new()?;

    // A first window, to ask what its display takes.
    let probe = app.create_window(&device, &WindowDesc { format: Format::R8G8B8A8_UNORM, visible: false, ..Default::default() })?;
    let pairs = app.window(probe).unwrap().surface_formats()?;
    let listed: Vec<_> = pairs.iter().map(|(f, s)| format!("{} {}", f.name().unwrap_or("?"), s.name())).collect();
    println!("the display takes: {}", listed.join(", "));
    app.window_mut(probe).unwrap().close();

    let space = match arg("--space") {
        Some(name) => ColorSpace::from_name(&name).ok_or_else(|| Error::Value("--space is scrgb, hdr10 or srgb".into()))?,
        None => [ColorSpace::ScRgbLinear, ColorSpace::Hdr10Pq].into_iter().find(|s| pairs.contains(&(setup(*s).0, *s))).unwrap_or(ColorSpace::Srgb),
    };
    let (format, image_format, mode) = setup(space);
    // Exactly this pair, or Error::Unsupported: nothing is replaced with something close.
    let id = app.create_window(
        &device,
        &WindowDesc { title: format!("compushady HDR ({})", space.name()), width: 960, height: 540, format, color_space: Some(space), ..Default::default() },
    )?;

    let swapchain = app.window(id).unwrap().swapchain().expect("a new window has a swapchain");
    let info = swapchain.display_info();
    println!("swapchain: {} {}", swapchain.format().name().unwrap_or("?"), swapchain.color_space().name());
    println!("display: {info:?}");
    let sdr_white = info.sdr_white.unwrap_or(80.0);
    let peak = info.max_luminance.unwrap_or(1000.0);

    let shader = shaders::hlsl(SHADER.replace("IMAGE_FORMAT", image_format), "main", "cs_6_0");
    let max_frames: Option<u64> = arg("--frames").map(|n| n.parse().expect("--frames N"));
    let start = Instant::now();
    let mut target: Option<(Texture, Compute)> = None;
    let mut frames = 0u64;

    app.run(move |app| {
        let Some(w) = app.window(id).filter(|w| w.is_open()) else { return Ok(()) };
        if w.input().focused() && w.input().key_pressed(Key::ESCAPE) {
            app.window_mut(id).unwrap().close();
            return Ok(());
        }
        let (width, height) = w.size();
        let Some(swapchain) = w.swapchain().filter(|_| width != 0 && height != 0) else { return Ok(()) };
        if target.as_ref().is_none_or(|(t, _)| (t.info().width(), t.info().height()) != (width, height)) {
            let t = device.create_texture(TextureDesc::d2(width, height, format))?;
            let c = device.create_compute(&shader, ComputeDesc { uav: &[&t], push_size: 16, ..Default::default() })?;
            target = Some((t, c));
            if space.is_hdr() {
                // The swapchain was rebuilt with the window: describe the content again.
                let metadata = HdrMetadata { max_mastering_luminance: peak, max_content_light_level: peak.min(4000.0), max_frame_average_light_level: 400.0, ..Default::default() };
                match swapchain.set_hdr_metadata(&metadata) {
                    Err(Error::Unsupported(e)) => println!("no HDR metadata: {e}"),
                    other => other?,
                }
            }
        }
        let (t, c) = target.as_ref().unwrap();
        let mut params = Vec::with_capacity(16);
        params.extend(start.elapsed().as_secs_f32().to_le_bytes());
        params.extend(mode.to_le_bytes());
        params.extend(sdr_white.to_le_bytes());
        params.extend(peak.to_le_bytes());
        c.dispatch(width.div_ceil(8), height.div_ceil(8), 1, &params)?;
        w.present(t, 0, 0)?;
        frames += 1;
        if max_frames.is_some_and(|m| frames >= m) {
            println!("{frames} frames");
            app.exit();
        }
        Ok(())
    })
}
