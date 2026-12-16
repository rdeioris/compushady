//! "Mandelbulb Observatory", hardware ray tracing edition: the same path tracer as the
//! `raytracer` example, but every ray is a DXR 1.1 inline ray query (`RayQuery`) against a TLAS
//! rebuilt each frame: the orbits and the fractal's rotation are instance transforms. The floor
//! is triangles, resolved by the RT cores; spheres and the Mandelbulb are procedural AABBs
//! intersected by the shader (examples/raytracer_rtx.hlsl).
//!
//!     cargo run --release -p compushady --example raytracer_rtx -- [--seconds N] [--size WxH] [--headless SECONDS [--out frame.ppm]]

use std::time::Instant;

use compushady::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use compushady::*;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const SHADER: &str = include_str!("raytracer_rtx.hlsl");

/// Viewpoints: (azimuth, height, distance, aperture). Same choreography as `raytracer`.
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

/// A buffer in GPU memory filled through an upload buffer.
fn gpu_buffer(device: &Device, data: &[u8]) -> Result<Buffer> {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() })?;
    staging.upload(data, 0)?;
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() })?;
    staging.copy_to(&buffer, &CopyRegion::default())?;
    Ok(buffer)
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Triangles of a flat ring on y = 0 (inner radius 0: a disc).
fn ring(inner: f32, outer: f32, segments: usize) -> Vec<f32> {
    let at = |r: f32, i: usize| {
        let a = i as f32 / segments as f32 * std::f32::consts::TAU;
        [r * a.cos(), 0.0, r * a.sin()]
    };
    let mut v = Vec::new();
    for i in 0..segments {
        let (o0, o1) = (at(outer, i), at(outer, i + 1));
        let corners: Vec<[f32; 3]> = if inner == 0.0 {
            vec![[0.0; 3], o0, o1]
        } else {
            let (i0, i1) = (at(inner, i), at(inner, i + 1));
            vec![i0, o0, o1, i0, o1, i1]
        };
        for c in corners {
            v.extend_from_slice(&c);
        }
    }
    v
}

const ID_DISC: u32 = 0;
const ID_PLAIN: u32 = 1;
const ID_FIRST_SPHERE: u32 = 2;
const ID_FIRST_FIREFLY: u32 = 5;
const ID_BULB: u32 = 11;
const SPHERE_RADIUS: [f32; 3] = [0.55, 0.45, 0.5];
const BULB_CENTER: [f32; 3] = [0.0, 1.35, 0.0];
const BULB_SCALE: f32 = 1.05;
/// Ray masks: solid geometry, and the fireflies (lights that cast no shadow).
const MASK_SOLID: u8 = 1;
const MASK_LIGHTS: u8 = 2;

/// The acceleration structures: four BLASes built once, a TLAS rebuilt each frame.
struct Scene {
    disc: Blas,
    plain: Blas,
    sphere: Blas,
    bulb: Blas,
    tlas: Tlas,
    _buffers: Vec<Buffer>,
}

impl Scene {
    fn new(device: &Device) -> Result<Self> {
        let disc_vertices = ring(0.0, 6.0, 96);
        let plain_vertices = ring(6.0, 400.0, 96);
        let disc_buffer = gpu_buffer(device, &floats(&disc_vertices))?;
        let plain_buffer = gpu_buffer(device, &floats(&plain_vertices))?;
        let sphere_box = gpu_buffer(device, &floats(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]))?;
        let bulb_box = gpu_buffer(device, &floats(&[-1.25, -1.25, -1.25, 1.25, 1.25, 1.25]))?;
        let triangles = |b, v: &[f32]| BlasGeometry::Triangles { vertices: b, vertex_offset: 0, vertex_stride: 12, vertex_count: (v.len() / 3) as u32, indices: None, index_offset: 0, index_count: 0 };
        let boxes = |b| BlasGeometry::Aabbs { aabbs: b, offset: 0, stride: 24, count: 1 };
        Ok(Self {
            disc: device.create_blas(&[triangles(&disc_buffer, &disc_vertices)])?,
            plain: device.create_blas(&[triangles(&plain_buffer, &plain_vertices)])?,
            sphere: device.create_blas(&[boxes(&sphere_box)])?,
            bulb: device.create_blas(&[boxes(&bulb_box)])?,
            tlas: device.create_tlas(16)?,
            _buffers: vec![disc_buffer, plain_buffer, sphere_box, bulb_box],
        })
    }

    /// Place every instance for scene time `t` (the motion of the compute version).
    fn animate(&self, t: f32) -> Result<()> {
        let placed = |x: f32, y: f32, z: f32, s: f32| [[s, 0.0, 0.0, x], [0.0, s, 0.0, y], [0.0, 0.0, s, z]];
        let instance = |blas, transform, id, mask| TlasInstance { mask, ..TlasInstance::new(blas, transform, id) };
        let mut instances = vec![
            instance(&self.disc, TlasInstance::IDENTITY, ID_DISC, MASK_SOLID),
            instance(&self.plain, TlasInstance::IDENTITY, ID_PLAIN, MASK_SOLID),
        ];
        for i in 0..3 {
            let f = i as f32;
            let a = t * (0.23 + 0.05 * f) + f * 2.0944;
            let r = 2.35 + 0.35 * (f * 1.7).sin();
            let (x, y, z) = (r * a.cos(), 0.55 + 0.25 * (t * 0.5 + f).sin(), r * a.sin());
            instances.push(instance(&self.sphere, placed(x, y, z, SPHERE_RADIUS[i]), ID_FIRST_SPHERE + i as u32, MASK_SOLID));
        }
        for i in 0..6 {
            let f = i as f32;
            let a = -t * (0.6 + 0.07 * f) + f * 1.047;
            let r = 1.55 + 0.2 * (t * 0.9 + f * 2.3).sin();
            let (x, y, z) = (BULB_CENTER[0] + r * a.cos(), BULB_CENTER[1] + 0.9 * (t * 0.7 + f * 1.3).sin(), BULB_CENTER[2] + r * a.sin());
            instances.push(instance(&self.sphere, placed(x, y, z, 0.06), ID_FIRST_FIREFLY + i as u32, MASK_LIGHTS));
        }
        // The fractal turns slowly: object-to-world = translate * scale * rotation about y.
        let (s, c) = (t * 0.07).sin_cos();
        let k = BULB_SCALE;
        let bulb = [[k * c, 0.0, -k * s, BULB_CENTER[0]], [0.0, k, 0.0, BULB_CENTER[1]], [k * s, 0.0, k * c, BULB_CENTER[2]]];
        instances.push(instance(&self.bulb, bulb, ID_BULB, MASK_SOLID));
        self.tlas.build(&instances)
    }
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
    scene: Scene,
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
        let compute = self.device.create_compute(
            &self.shader,
            ComputeDesc { srv: &[self.scene.tlas.resource()], uav: &[&accum, &output], push_size: 48, ..Default::default() },
        )?;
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

    /// One frame at wall time `t`: camera/scene for `t`, then the path tracer dispatch.
    fn frame(&mut self, compute: &Compute, t: f32, w: u32, h: u32) -> Result<()> {
        let (cam, aperture, scene_time, holding) = choreography(t);
        // Time is frozen while holding: the TLAS only changes while the camera moves.
        if !holding || self.accumulated == 0 {
            self.scene.animate(scene_time)?;
        }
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
        let title = format!("Mandelbulb Observatory RTX - compushady {} on {}", self.device.backend().name(), self.device.info().name);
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
    println!("Mandelbulb Observatory RTX: {} on {}", backend.name(), device.info().name);
    if !device.capabilities().raytracing {
        return Err(Error::Unsupported(format!("hardware ray tracing on {} ({})", device.info().name, backend.name())));
    }
    // RayQuery needs shader model 6.5.
    let shader = shaders::hlsl(SHADER, "main", "cs_6_5");
    let scene = Scene::new(&device)?;
    let mut app = App {
        device,
        scene,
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
