//! Animated Mandelbrot in a window: an HLSL compute shader writes a texture every frame and a
//! compushady swapchain presents it. Same shader as the Android example.
//!
//!     cargo run -p compushady --example mandelbrot -- [--backend d3d12|vulkan|wgpu] [--frames N]
//!     cargo run -p compushady --example mandelbrot -- --kms [--frames N]   (Linux console, no X11/Wayland)
//!
//! Needs DXC (`python scripts/fetch_dxc.py`, or COMPUSHADY_DXC_PATH).

use std::time::Instant;

use compushady::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use compushady::*;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const SHADER: &str = include_str!("../../../examples/android-mandelbrot/src/mandelbrot.hlsl");

struct Surface {
    window: Window,
    swapchain: Swapchain,
    target: Texture,
    compute: Compute,
}

struct App {
    device: Device,
    shader: Shader,
    surface: Option<Surface>,
    start: Instant,
    frames: u64,
    max_frames: Option<u64>,
    report: Instant,
    report_frames: u64,
}

impl App {
    fn pipeline(&self, width: u32, height: u32) -> Result<(Texture, Compute)> {
        let target = self.device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
        let compute = self.device.create_compute(&self.shader, ComputeDesc { uav: &[&target], push_size: 16, ..Default::default() })?;
        Ok((target, compute))
    }

    fn render(&mut self) -> Result<()> {
        let (w, h) = {
            let s = self.surface.as_ref().unwrap();
            (s.swapchain.width(), s.swapchain.height())
        };
        let s = self.surface.as_ref().unwrap();
        if (w, h) != (s.target.info().width(), s.target.info().height()) {
            let (target, compute) = self.pipeline(w, h)?;
            let s = self.surface.as_mut().unwrap();
            s.target = target;
            s.compute = compute;
        }
        let s = self.surface.as_ref().unwrap();
        let time = self.start.elapsed().as_secs_f32();
        let params: Vec<u8> = [time, w as f32 / h as f32, -0.743_643_9, 0.131_825_9].iter().flat_map(|f| f.to_le_bytes()).collect();
        s.compute.dispatch(w.div_ceil(8), h.div_ceil(8), 1, &params)?;
        s.swapchain.present(&s.target, 0, 0)
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.surface.is_some() {
            return;
        }
        let title = format!("compushady mandelbrot ({} - {})", self.device.backend().name(), self.device.info().name);
        let window = event_loop
            .create_window(Window::default_attributes().with_title(title).with_inner_size(winit::dpi::LogicalSize::new(1024, 640)))
            .expect("window");
        let size = window.inner_size();
        let desc = SwapchainDesc { format: Format::R8G8B8A8_UNORM, num_buffers: 3, width: size.width, height: size.height, color_space: None, present_mode: Default::default(), frame_latency: None };
        // SAFETY: the window outlives the swapchain (both live in `Surface`, swapchain dropped first).
        let swapchain = unsafe {
            self.device.create_swapchain(window.display_handle().unwrap().as_raw(), window.window_handle().unwrap().as_raw(), desc)
        }
        .expect("swapchain");
        let (target, compute) = self.pipeline(swapchain.width(), swapchain.height()).expect("pipeline");
        self.surface = Some(Surface { swapchain, target, compute, window });
        event_loop.set_control_flow(ControlFlow::Poll);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.render() {
                    eprintln!("frame failed: {e}");
                    event_loop.exit();
                    return;
                }
                self.frames += 1;
                self.report_frames += 1;
                if self.report.elapsed().as_secs_f32() >= 2.0 {
                    println!("{:.1} fps", self.report_frames as f32 / self.report.elapsed().as_secs_f32());
                    self.report = Instant::now();
                    self.report_frames = 0;
                }
                if self.max_frames.is_some_and(|m| self.frames >= m) {
                    println!("rendered {} frames", self.frames);
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(s) = &self.surface {
            s.window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let shader = shaders::hlsl(SHADER, "main", "cs_6_0");
    if args.iter().any(|a| a == "--kms") {
        return run_kms(&device, &shader, arg("--frames").and_then(|f| f.parse().ok()).unwrap_or(600));
    }
    let mut app = App {
        device,
        shader,
        surface: None,
        start: Instant::now(),
        frames: 0,
        max_frames: arg("--frames").and_then(|f| f.parse().ok()),
        report: Instant::now(),
        report_frames: 0,
    };
    EventLoop::new().expect("event loop").run_app(&mut app).expect("run");
    // Drop GPU objects before the window.
    if let Some(s) = app.surface.take() {
        drop(s.compute);
        drop(s.target);
        drop(s.swapchain);
    }
    Ok(())
}

/// Present straight to the display through DRM/KMS: no window system at all.
fn run_kms(device: &Device, shader: &Shader, frames: u64) -> Result<()> {
    use compushady::raw_window_handle::{DrmDisplayHandle, DrmWindowHandle, RawDisplayHandle, RawWindowHandle};
    // fd -1: the first DRM card with a connected output; plane 0: the CRTC's primary plane.
    let display = RawDisplayHandle::Drm(DrmDisplayHandle::new(-1));
    let window = RawWindowHandle::Drm(DrmWindowHandle::new(0));
    let desc = SwapchainDesc { format: Format::R8G8B8A8_UNORM, num_buffers: 3, width: 0, height: 0, color_space: None, present_mode: Default::default(), frame_latency: None };
    let swapchain = unsafe { device.create_swapchain(display, window, desc)? };
    let (w, h) = (swapchain.width(), swapchain.height());
    println!("KMS {w}x{h}");
    let target = device.create_texture(TextureDesc::d2(w, h, Format::R8G8B8A8_UNORM))?;
    let compute = device.create_compute(shader, ComputeDesc { uav: &[&target], push_size: 16, ..Default::default() })?;
    let start = Instant::now();
    let mut report = Instant::now();
    let mut count = 0u32;
    let (mut dispatching, mut presenting) = (0f32, 0f32);
    for _ in 0..frames {
        let time = start.elapsed().as_secs_f32();
        let params: Vec<u8> = [time, w as f32 / h as f32, -0.743_643_9, 0.131_825_9].iter().flat_map(|f| f.to_le_bytes()).collect();
        let t = Instant::now();
        compute.dispatch(w.div_ceil(8), h.div_ceil(8), 1, &params)?;
        dispatching += t.elapsed().as_secs_f32();
        let t = Instant::now();
        swapchain.present(&target, 0, 0)?;
        presenting += t.elapsed().as_secs_f32();
        count += 1;
        if report.elapsed().as_secs_f32() >= 2.0 {
            println!(
                "{:.1} fps (dispatch {:.1} ms, present {:.1} ms per frame)",
                count as f32 / report.elapsed().as_secs_f32(),
                dispatching * 1000.0 / count as f32,
                presenting * 1000.0 / count as f32
            );
            report = Instant::now();
            count = 0;
            dispatching = 0.0;
            presenting = 0.0;
        }
    }
    println!("rendered {frames} frames");
    Ok(())
}
