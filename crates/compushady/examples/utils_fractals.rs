//! Four windows from one App, each with its own animated fractal: a Mandelbrot zoom, a Julia
//! set whose constant circles, a Burning Ship zoom and a rotating Newton fractal. Left-click a
//! window to give it a random palette; Escape closes the focused window, and the program ends
//! when all four are closed. `--frames N` exits after N frames; `--backend vulkan|d3d12|metal`;
//! `--run` drives it with `App::run`, which keeps animating while a window is dragged or resized.

use std::time::Instant;

use compushady::utils::window::{App, EventKind, Key, MouseButton, WindowDesc, WindowId};
use compushady::*;

const SHADER: &str = include_str!("../../../examples/fractals.hlsl");

const NAMES: [&str; 4] = ["Mandelbrot", "Julia", "Burning Ship", "Newton"];

/// A tiny xorshift generator: enough for palettes.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

struct Palette {
    frequency: f32,
    phase: [f32; 3],
    offset: f32,
}

impl Palette {
    fn classic() -> Self {
        Self { frequency: 1.0, phase: [0.0, 0.33, 0.67], offset: 0.0 }
    }

    fn random(rng: &mut Rng) -> Self {
        Self { frequency: 0.5 + rng.next() * 1.5, phase: [rng.next(), rng.next(), rng.next()], offset: rng.next() }
    }
}

struct View {
    id: WindowId,
    kind: u32,
    palette: Palette,
    target: Option<(Texture, Compute)>,
}

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

struct Demo {
    device: Device,
    shader: Shader,
    views: Vec<View>,
    rng: Rng,
    start: Instant,
    frames: u64,
    max_frames: Option<u64>,
    report: Instant,
    report_frames: u64,
}

fn frame(app: &mut App, d: &mut Demo) -> Result<()> {
    for e in app.events() {
        if e.kind == EventKind::MOUSE_BUTTON
            && e.pressed()
            && e.button() == Some(MouseButton::LEFT)
            && let Some(v) = d.views.iter_mut().find(|v| v.id == e.window)
        {
            v.palette = Palette::random(&mut d.rng);
            println!("{}: new palette", NAMES[v.kind as usize]);
        }
    }
    let escaped: Vec<_> = app.windows().filter(|w| w.input().focused() && w.input().key_pressed(Key::ESCAPE)).map(|w| w.id()).collect();
    for id in escaped {
        app.window_mut(id).unwrap().close();
    }
    let time = d.start.elapsed().as_secs_f32();
    for v in &mut d.views {
        let Some(w) = app.window(v.id).filter(|w| w.is_open()) else { continue };
        let (width, height) = w.size();
        if width == 0 || height == 0 || w.swapchain().is_none() {
            continue;
        }
        if v.target.as_ref().is_none_or(|(t, _)| (t.info().width(), t.info().height()) != (width, height)) {
            let t = d.device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
            let c = d.device.create_compute(&d.shader, ComputeDesc { uav: &[&t], push_size: 32, ..Default::default() })?;
            v.target = Some((t, c));
        }
        let (t, c) = v.target.as_ref().unwrap();
        let p = &v.palette;
        let mut params = Vec::with_capacity(32);
        for f in [time, width as f32 / height as f32] {
            params.extend(f.to_le_bytes());
        }
        params.extend(v.kind.to_le_bytes());
        for f in [p.frequency, p.phase[0], p.phase[1], p.phase[2], p.offset] {
            params.extend(f.to_le_bytes());
        }
        c.dispatch(width.div_ceil(8), height.div_ceil(8), 1, &params)?;
        w.present(t, 0, 0)?;
    }
    d.frames += 1;
    d.report_frames += 1;
    if d.report.elapsed().as_secs_f32() >= 1.0 {
        println!("{:.1} fps", d.report_frames as f32 / d.report.elapsed().as_secs_f32());
        d.report = Instant::now();
        d.report_frames = 0;
    }
    if d.max_frames.is_some_and(|m| d.frames >= m) {
        println!("{} frames", d.frames);
        app.exit();
    }
    Ok(())
}

fn main() -> Result<()> {
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let mut app = App::new()?;
    let mut views = Vec::new();
    for (kind, name) in NAMES.iter().enumerate() {
        let desc = WindowDesc { title: format!("{name} (click: new colours)"), width: 560, height: 400, format: Format::R8G8B8A8_UNORM, ..Default::default() };
        views.push(View { id: app.create_window(&device, &desc)?, kind: kind as u32, palette: Palette::classic(), target: None });
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
    let mut d = Demo {
        shader: shaders::hlsl(SHADER, "main", "cs_6_0"),
        device,
        views,
        rng: Rng(seed),
        start: Instant::now(),
        frames: 0,
        max_frames: arg("--frames").map(|n| n.parse().expect("--frames N")),
        report: Instant::now(),
        report_frames: 0,
    };
    if std::env::args().any(|a| a == "--run") {
        return app.run(move |app| frame(app, &mut d));
    }
    while app.poll()? {
        frame(&mut app, &mut d)?;
    }
    Ok(())
}
