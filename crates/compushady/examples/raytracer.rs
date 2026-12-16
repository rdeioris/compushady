//! "Mandelbulb Observatory": a real-time path tracer in one HLSL compute shader
//! (examples/raytracer.hlsl), presented with a compushady swapchain.
//!
//! The camera glides between viewpoints; at each one it holds and time freezes, so the path
//! tracer accumulates samples until the image converges, then the world moves on.
//!
//!     cargo run --release -p compushady --example raytracer -- [--backend d3d12|vulkan] [--seconds N] [--size WxH] [--headless SECONDS [--out frame.ppm]]

use std::time::Instant;

use compushady::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use compushady::*;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const SHADER: &str = include_str!("raytracer.hlsl");

/// Viewpoints: (azimuth, height, distance, aperture).
const SHOTS: [(f32, f32, f32, f32); 5] = [(0.4, 1.6, 5.6, 0.035), (1.9, 0.55, 4.2, 0.06), (3.3, 2.9, 6.4, 0.02), (4.6, 1.0, 3.6, 0.08), (5.7, 1.9, 5.0, 0.04)];
const MOVE_SECONDS: f32 = 5.0;
const HOLD_SECONDS: f32 = 5.0;

fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Camera and scene clock at wall time `t`: (position, aperture, scene time, holding).
fn choreography(t: f32) -> ([f32; 3], f32, f32, bool) {
    let cycle = MOVE_SECONDS + HOLD_SECONDS;
    let shot = (t / cycle) as usize;
    let local = t - shot as f32 * cycle;
    let (from, to) = (SHOTS[shot % SHOTS.len()], SHOTS[(shot + 1) % SHOTS.len()]);
    // The scene clock only runs while the camera moves (time freezes during holds).
    let scene_time = shot as f32 * MOVE_SECONDS + local.min(MOVE_SECONDS);
    let (k, holding) = if local < MOVE_SECONDS { (smooth(local / MOVE_SECONDS), false) } else { (1.0, true) };
    let mut to_az = to.0;
    if to_az < from.0 {
        to_az += std::f32::consts::TAU;
    }
    let lerp = |a: f32, b: f32| a + (b - a) * k;
    let (az, height, dist, aperture) = (lerp(from.0, to_az), lerp(from.1, to.1), lerp(from.2, to.2), lerp(from.3, to.3));
    ([dist * az.cos(), height, dist * az.sin()], aperture, scene_time, holding)
}

struct Surface {
    window: Window,
    swapchain: Swapchain,
    accum: Texture,
    output: Texture,
    compute: Compute,
}

struct App {
    device: Device,
    shader: Shader,
    size: (u32, u32),
    surface: Option<Surface>,
    start: Instant,
    seconds: Option<f32>,
    accumulated: u32,
    frames: u32,
    report: Instant,
}

impl App {
    fn targets(&self, w: u32, h: u32) -> Result<(Texture, Texture, Compute)> {
        let accum = self.device.create_texture(TextureDesc::d2(w, h, Format::R32G32B32A32_FLOAT))?;
        let output = self.device.create_texture(TextureDesc::d2(w, h, Format::R8G8B8A8_UNORM))?;
        let compute = self.device.create_compute(&self.shader, ComputeDesc { uav: &[&accum, &output], push_size: 48, ..Default::default() })?;
        Ok((accum, output, compute))
    }

    fn render(&mut self) -> Result<()> {
        let (w, h) = {
            let s = self.surface.as_ref().unwrap();
            (s.swapchain.width(), s.swapchain.height())
        };
        if (w, h) != (self.surface.as_ref().unwrap().output.info().width(), self.surface.as_ref().unwrap().output.info().height()) {
            let (accum, output, compute) = self.targets(w, h)?;
            let s = self.surface.as_mut().unwrap();
            (s.accum, s.output, s.compute) = (accum, output, compute);
            self.accumulated = 0;
        }
        let t = self.start.elapsed().as_secs_f32();
        let s = self.surface.take().unwrap();
        let result = self.frame(&s.compute, t, w, h).and_then(|_| s.swapchain.present(&s.output, 0, 0));
        self.surface = Some(s);
        result
    }

    /// One frame at wall time `t`: camera for `t`, then the path tracer dispatch.
    fn frame(&mut self, compute: &Compute, t: f32, w: u32, h: u32) -> Result<()> {
        let (cam, aperture, scene_time, holding) = choreography(t);
        // Moving: a short exponential average (motion trails, little noise). Holding: true
        // progressive accumulation, 1/n weights.
        let blend = if holding {
            self.accumulated += 1;
            1.0 / self.accumulated as f32
        } else {
            self.accumulated = 0;
            0.35
        };
        let mut push = Vec::with_capacity(48);
        push.extend_from_slice(&scene_time.to_le_bytes());
        push.extend_from_slice(&(self.accumulated.max(1) + (t * 1000.0) as u32).to_le_bytes());
        push.extend_from_slice(&w.to_le_bytes());
        push.extend_from_slice(&h.to_le_bytes());
        for v in [cam[0], cam[1], cam[2], blend, 0.0, 1.3, 0.0, aperture] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        compute.dispatch(w.div_ceil(8), h.div_ceil(8), 1, &push)
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.surface.is_some() {
            return;
        }
        let title = format!("Mandelbulb Observatory - compushady {} on {}", self.device.backend().name(), self.device.info().name);
        let window = event_loop
            .create_window(Window::default_attributes().with_title(title).with_inner_size(winit::dpi::PhysicalSize::new(self.size.0, self.size.1)))
            .expect("window");
        let size = window.inner_size();
        let desc = SwapchainDesc { format: Format::R8G8B8A8_UNORM, num_buffers: 3, width: size.width, height: size.height, color_space: None, present_mode: Default::default(), frame_latency: None };
        let swapchain =
            unsafe { self.device.create_swapchain(window.display_handle().unwrap().as_raw(), window.window_handle().unwrap().as_raw(), desc) }.expect("swapchain");
        let (accum, output, compute) = self.targets(swapchain.width(), swapchain.height()).expect("targets");
        self.surface = Some(Surface { window, swapchain, accum, output, compute });
        self.start = Instant::now();
        self.report = Instant::now();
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
                if self.report.elapsed().as_secs_f32() >= 2.0 {
                    let (_, _, _, holding) = choreography(self.start.elapsed().as_secs_f32());
                    println!(
                        "{:.1} fps{}",
                        self.frames as f32 / self.report.elapsed().as_secs_f32(),
                        if holding { format!(", converging: {} samples/pixel", self.accumulated) } else { String::new() }
                    );
                    self.frames = 0;
                    self.report = Instant::now();
                }
                if self.seconds.is_some_and(|s| self.start.elapsed().as_secs_f32() >= s) {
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

/// Off-screen run (no window system, no vsync): the choreography on a simulated 60 Hz clock
/// for `seconds`, as fast as the GPU goes; the last frame can be saved as a binary PPM.
fn run_headless(app: &mut App, seconds: f32, out: Option<String>) -> Result<()> {
    let (w, h) = app.size;
    let (accum, output, compute) = app.targets(w, h)?;
    let frames = (seconds * 60.0) as u32;
    let start = Instant::now();
    for frame in 0..frames {
        let t = frame as f32 / 60.0;
        app.frame(&compute, t, w, h)?;
    }
    let elapsed = start.elapsed().as_secs_f32();
    println!("headless {w}x{h}: {frames} frames in {elapsed:.2} s = {:.1} fps (GPU bound, no vsync)", frames as f32 / elapsed);
    if let Some(path) = out {
        let rb = app.device.create_buffer(BufferDesc { size: output.size(), heap_type: HeapType::Readback, ..Default::default() })?;
        output.copy_to(&rb, &CopyRegion::default())?;
        let rgba = rb.readback2d(output.row_pitch(), w, h, 4)?;
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        for px in rgba.chunks_exact(4) {
            ppm.extend_from_slice(&px[..3]);
        }
        std::fs::write(&path, ppm).map_err(|e| Error::Value(e.to_string()))?;
        println!("saved {path}");
    }
    drop(accum);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let size = arg("--size")
        .and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))))
        .unwrap_or((1280, 720));
    let device = Device::best(backend)?;
    println!("Mandelbulb Observatory: {} on {}", backend.name(), device.info().name);
    let shader = shaders::hlsl(SHADER, "main", "cs_6_0");
    let mut app = App {
        device,
        shader,
        size,
        surface: None,
        start: Instant::now(),
        seconds: arg("--seconds").and_then(|s| s.parse().ok()),
        accumulated: 0,
        frames: 0,
        report: Instant::now(),
    };
    if let Some(seconds) = arg("--headless").and_then(|s| s.parse().ok()) {
        return run_headless(&mut app, seconds, arg("--out"));
    }
    EventLoop::new().expect("event loop").run_app(&mut app).expect("run");
    if let Some(s) = app.surface.take() {
        drop(s.compute);
        drop(s.swapchain);
    }
    Ok(())
}
