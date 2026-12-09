//! Minimal Android app: an animated Mandelbrot computed every frame by an HLSL compute shader
//! (compiled to SPIR-V at build time, see build.rs) and presented with a compushady swapchain.

#[cfg(all(target_os = "android", not(feature = "utils")))]
mod app {
    use std::ptr::NonNull;
    use std::time::{Duration, Instant};

    use android_activity::{AndroidApp, MainEvent, PollEvent};
    use compushady::raw_window_handle::{AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle};
    use compushady::*;

    static SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mandelbrot.spv"));

    /// Everything that lives as long as the window does.
    struct Surface {
        swapchain: Swapchain,
        target: Texture,
        compute: Compute,
    }

    fn create_surface(device: &Device, shader: &ShaderBlob, app: &AndroidApp) -> Result<Option<Surface>> {
        let Some(window) = app.native_window() else { return Ok(None) };
        let display = RawDisplayHandle::Android(AndroidDisplayHandle::new());
        let handle = RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(NonNull::new(window.ptr().as_ptr().cast()).unwrap()));
        let desc = SwapchainDesc { format: Format::R8G8B8A8_UNORM, num_buffers: 3, ..Default::default() };
        // SAFETY: the window is valid until TerminateWindow, when the Surface is dropped.
        let swapchain = unsafe { device.create_swapchain(display, handle, desc)? };
        let target = device.create_texture(TextureDesc::d2(swapchain.width(), swapchain.height(), Format::R8G8B8A8_UNORM))?;
        let compute = device.create_compute(shader, ComputeDesc { uav: &[&target], push_size: 16, ..Default::default() })?;
        log::info!("surface {}x{}", swapchain.width(), swapchain.height());
        Ok(Some(Surface { swapchain, target, compute }))
    }

    fn render(device: &Device, shader: &ShaderBlob, surface: &mut Surface, time: f32) -> Result<()> {
        // Rotation changes the swapchain size: follow it.
        let (w, h) = (surface.swapchain.width(), surface.swapchain.height());
        if (w, h) != (surface.target.info().width(), surface.target.info().height()) {
            log::info!("resized to {w}x{h}: recreating the target texture and the compute pipeline");
            surface.target = device.create_texture(TextureDesc::d2(w, h, Format::R8G8B8A8_UNORM))?;
            surface.compute = device.create_compute(shader, ComputeDesc { uav: &[&surface.target], push_size: 16, ..Default::default() })?;
        }
        let aspect = w as f32 / h as f32;
        let params: Vec<u8> = [time, aspect, -0.743_643_9, 0.131_825_9].iter().flat_map(|f| f.to_le_bytes()).collect();
        surface.compute.dispatch(w.div_ceil(8), h.div_ceil(8), 1, &params)?;
        surface.swapchain.present(&surface.target, 0, 0)
    }

    pub fn main(app: AndroidApp) {
        android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("mandelbrot"));
        let device = Device::best(BackendKind::Vulkan).expect("no Vulkan device");
        log::info!("compushady on {} ({})", device.info().name, device.backend().name());
        let shader = ShaderBlob::spirv(SHADER.to_vec());

        let mut surface: Option<Surface> = None;
        let mut frames = 0u32;
        let mut last_report = Instant::now();
        let start = Instant::now();
        let mut quit = false;
        while !quit {
            let (mut created, mut destroyed) = (false, false);
            let timeout = if surface.is_some() { Some(Duration::ZERO) } else { None };
            app.poll_events(timeout, |event| match event {
                PollEvent::Main(MainEvent::InitWindow { .. }) => created = true,
                PollEvent::Main(MainEvent::TerminateWindow { .. }) => destroyed = true,
                PollEvent::Main(MainEvent::Destroy) => quit = true,
                _ => {}
            });
            if destroyed {
                surface = None;
            }
            if created {
                match create_surface(&device, &shader, &app) {
                    Ok(s) => surface = s,
                    Err(e) => log::error!("unable to create the swapchain: {e}"),
                }
            }
            if let Some(s) = surface.as_mut() {
                if let Err(e) = render(&device, &shader, s, start.elapsed().as_secs_f32()) {
                    log::error!("frame failed: {e}");
                    surface = None;
                }
                frames += 1;
                if last_report.elapsed() >= Duration::from_secs(5) {
                    log::info!("{:.1} fps", frames as f32 / last_report.elapsed().as_secs_f32());
                    frames = 0;
                    last_report = Instant::now();
                }
            }
        }
    }
}

#[cfg(all(target_os = "android", feature = "utils"))]
mod utils_main;

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: android_activity::AndroidApp) {
    #[cfg(feature = "utils")]
    utils_main::main(app);
    #[cfg(not(feature = "utils"))]
    app::main(app);
}
