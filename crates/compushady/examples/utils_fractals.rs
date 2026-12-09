//! Four windows from one App, each with its own animated fractal: a Mandelbrot zoom, a Julia
//! set whose constant circles, a Burning Ship zoom and a rotating Newton fractal. Left-click a
//! window to give it a random palette; Escape closes the focused window, and the program ends
//! when all four are closed. `--frames N` exits after N frames; `--backend vulkan|d3d12|metal`.

use std::time::Instant;

use compushady::utils::window::{App, EventKind, Key, MouseButton, WindowDesc, WindowId};
use compushady::*;

const SHADER: &str = r#"
struct Params
{
    float time;
    float aspect;
    uint kind;
    float frequency;
    float3 phase;
    float offset;
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
[[vk::image_format("rgba8")]] RWTexture2D<float4> target : register(u0);

float3 palette(float t)
{
    return 0.5 + 0.5 * cos(6.28318 * (params.phase + t * params.frequency));
}

float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 cdiv(float2 a, float2 b) { return cmul(a, float2(b.x, -b.y)) / dot(b, b); }

// Escape-time fractals: 0 Mandelbrot, 1 Julia, 2 Burning Ship. Returns the smooth count or -1.
float escape(float2 z, float2 c, uint kind)
{
    const uint max_iterations = 256;
    uint i = 0;
    for (; i < max_iterations && dot(z, z) < 256.0; i++)
    {
        if (kind == 2)
            z = abs(z);
        z = cmul(z, z) + c;
    }
    if (i == max_iterations)
        return -1;
    return i + 1 - log2(log2(dot(z, z)) * 0.5);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;
    float2 uv = (float2(tid.xy) / float2(width, height) - 0.5) * 2.0;
    uv.x *= params.aspect;
    float t = params.time;
    float3 color = float3(0, 0, 0);

    if (params.kind == 3)
    {
        // Newton's method on z^3 - 1, rotating; colour by root and iteration count.
        float a = t * 0.2;
        float2 z = mul(float2x2(cos(a), -sin(a), sin(a), cos(a)), uv * (1.2 + 0.4 * sin(t * 0.3)));
        uint i = 0;
        for (; i < 64; i++)
        {
            float2 z2 = cmul(z, z);
            float2 step = cdiv(cmul(z2, z) - float2(1, 0), 3.0 * z2);
            z -= step;
            if (dot(step, step) < 1e-8)
                break;
        }
        float root = atan2(z.y, z.x) / 6.28318 + 0.5;
        color = palette(root + params.offset) * (1.0 - i / 64.0 * 0.9);
    }
    else
    {
        float n;
        if (params.kind == 0)
        {
            float zoom = exp(-3.5 * (1.0 - cos(t * 0.25)));
            n = escape(float2(0, 0), float2(-0.743644, 0.131826) + uv * 1.5 * zoom, 0);
        }
        else if (params.kind == 1)
        {
            float2 c = 0.7885 * float2(cos(t * 0.3), sin(t * 0.3));
            n = escape(uv * 1.3, c, 1);
        }
        else
        {
            float zoom = exp(-3.0 * (1.0 - cos(t * 0.2)));
            n = escape(float2(0, 0), float2(-1.7625, -0.028) + float2(uv.x, -uv.y) * 1.2 * zoom, 2);
        }
        if (n >= 0)
            color = palette(n / 48.0 + t * 0.05 + params.offset);
    }
    target[tid.xy] = float4(color, 1);
}
"#;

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

fn main() -> Result<()> {
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let max_frames: Option<u64> = arg("--frames").map(|n| n.parse().expect("--frames N"));
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let shader = shaders::hlsl(SHADER, "main", "cs_6_0");
    let mut app = App::new()?;
    let mut views = Vec::new();
    for (kind, name) in NAMES.iter().enumerate() {
        let desc = WindowDesc { title: format!("{name} (click: new colours)"), width: 560, height: 400, format: Format::R8G8B8A8_UNORM, ..Default::default() };
        views.push(View { id: app.create_window(&device, &desc)?, kind: kind as u32, palette: Palette::classic(), target: None });
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
    let mut rng = Rng(seed);
    let start = Instant::now();
    let mut frames = 0u64;
    while app.poll()? {
        for e in app.events() {
            if e.kind == EventKind::MOUSE_BUTTON && e.pressed() && e.button() == Some(MouseButton::LEFT) {
                if let Some(v) = views.iter_mut().find(|v| v.id == e.window) {
                    v.palette = Palette::random(&mut rng);
                    println!("{}: new palette", NAMES[v.kind as usize]);
                }
            }
        }
        let escaped: Vec<_> = app.windows().filter(|w| w.input().focused() && w.input().key_pressed(Key::ESCAPE)).map(|w| w.id()).collect();
        for id in escaped {
            app.window_mut(id).unwrap().close();
        }
        let time = start.elapsed().as_secs_f32();
        for v in &mut views {
            let Some(w) = app.window(v.id).filter(|w| w.is_open()) else { continue };
            let (width, height) = w.size();
            if width == 0 || height == 0 || w.swapchain().is_none() {
                continue;
            }
            if v.target.as_ref().is_none_or(|(t, _)| (t.info().width(), t.info().height()) != (width, height)) {
                let t = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
                let c = device.create_compute(&shader, ComputeDesc { uav: &[&t], push_size: 32, ..Default::default() })?;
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
        frames += 1;
        if max_frames.is_some_and(|m| frames >= m) {
            println!("{frames} frames");
            app.exit();
        }
    }
    Ok(())
}
