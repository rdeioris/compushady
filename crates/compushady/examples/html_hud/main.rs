//! A HUD in HTML and CSS over a moving scene, in a window.
//!
//! The scene (a horizon) is drawn into a texture every frame and the HUD is drawn over it in
//! the same command list. The HUD's values change 30 times a second whatever the display's
//! rate: the frames in between only record the same draws again. Click the warning line to
//! acknowledge it. Escape closes the window.
//!
//! `cargo run --release -p compushady --features html,utils-window --example html_hud --
//! [--backend vulkan|d3d12|metal|wgpu] [--frames N]` (`--frames` exits after N frames).

mod hud;

use std::collections::VecDeque;
use std::error::Error;
use std::time::{Duration, Instant};

use compushady::html::{Code, DrawDesc, HtmlDesc, HtmlEvent, HtmlView, Key as HtmlKey, Modifiers, NamedKey, PointerButton};
use compushady::utils::window::{App, Event, EventKind, Key, MouseButton, WindowDesc};
use compushady::*;
use hud::Hud;

const FORMAT: Format = Format::B8G8R8A8_UNORM;

/// The HUD page is laid out for this many CSS pixels across.
const PAGE_WIDTH: f32 = 1920.0;

/// At most this many frames on the GPU: `HtmlView::draw` asks for three repaints or fewer.
const IN_FLIGHT: usize = 2;

const HORIZON: &str = r#"
struct Push { size: vec2<f32>, pitch: f32, roll: f32 }
var<immediate> push: Push;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i >> 1u) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn ps(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = (at.xy - push.size * 0.5) / push.size.y;
    let up = p.x * sin(push.roll) - p.y * cos(push.roll) + push.pitch;
    let sky = mix(vec3<f32>(0.55, 0.70, 0.85), vec3<f32>(0.10, 0.25, 0.50), clamp(up * 2.0, 0.0, 1.0));
    let ground = mix(vec3<f32>(0.35, 0.38, 0.25), vec3<f32>(0.12, 0.16, 0.10), clamp(-up * 2.0, 0.0, 1.0));
    return vec4<f32>(select(ground, sky, up > 0.0), 1.0);
}
"#;

/// The keys a page uses that are not typed text.
fn named(key: Key) -> Option<(NamedKey, Code)> {
    Some(match key {
        Key::TAB => (NamedKey::Tab, Code::Tab),
        Key::ENTER => (NamedKey::Enter, Code::Enter),
        Key::BACKSPACE => (NamedKey::Backspace, Code::Backspace),
        Key::DELETE => (NamedKey::Delete, Code::Delete),
        Key::LEFT => (NamedKey::ArrowLeft, Code::ArrowLeft),
        Key::RIGHT => (NamedKey::ArrowRight, Code::ArrowRight),
        Key::UP => (NamedKey::ArrowUp, Code::ArrowUp),
        Key::DOWN => (NamedKey::ArrowDown, Code::ArrowDown),
        _ => return None,
    })
}

/// Hands a window event to the page. The page covers the window, so positions are the same.
fn forward(view: &mut HtmlView, e: &Event, mouse: (f32, f32)) {
    match e.kind {
        EventKind::MOUSE_MOVE => view.pointer_move(e.x, e.y),
        EventKind::MOUSE_BUTTON => {
            let button = match e.button() {
                Some(MouseButton::LEFT) => PointerButton::Main,
                Some(MouseButton::RIGHT) => PointerButton::Secondary,
                _ => return,
            };
            if e.pressed() {
                view.pointer_down(e.x, e.y, button);
            } else {
                view.pointer_up(e.x, e.y, button);
            }
        }
        EventKind::WHEEL => view.wheel(mouse.0, mouse.1, e.x, e.y),
        EventKind::KEY => {
            if let Some((key, code)) = e.key().and_then(named) {
                // No modifiers are forwarded: Shift+Tab arrives as Tab.
                view.key(HtmlKey::Named(key), code, e.pressed(), Modifiers::empty());
            }
        }
        EventKind::TEXT => {
            if let Some(c) = e.text().filter(|c| !c.is_control()) {
                view.text_input(&c.to_string());
            }
        }
        _ => {}
    }
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let backend = hud::backend(&args)?;
    let max_frames = hud::frames(&args, u64::MAX)?;
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let mut app = App::new()?;
    let id = app.create_window(&device, &WindowDesc { title: "compushady HTML HUD".into(), width: 1280, height: 720, format: FORMAT, ..Default::default() })?;

    let horizon = device.create_rasterizer(
        &shaders::wgsl(HORIZON, "vs"),
        &shaders::wgsl(HORIZON, "ps"),
        RasterizerDesc { rtv_formats: &[FORMAT], push_size: 16, cull: CullMode::None, ..Default::default() },
    )?;
    let mut view = HtmlView::new(&device, HtmlDesc { width: 1280, height: 720, scale: 1280.0 / PAGE_WIDTH, ..Default::default() })?;
    let hud = Hud::load(&mut view)?;
    let warning = view.query("#warn")?.expect("the HUD page has this node");
    let mut acknowledged = false;

    let start = Instant::now();
    let mut target: Option<Texture> = None;
    let mut pending: VecDeque<Fence> = VecDeque::new();
    let (mut frames, mut shown) = (0u64, u64::MAX);
    while app.poll()? {
        let events: Vec<Event> = app.events().iter().filter(|e| e.window == id).copied().collect();
        let Some(window) = app.window(id).filter(|w| w.is_open()) else { break };
        if window.input().key_pressed(Key::ESCAPE) {
            break;
        }
        let (width, height) = window.size();
        if width == 0 || height == 0 || window.swapchain().is_none() {
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        if target.as_ref().is_none_or(|t| (t.info().width(), t.info().height()) != (width, height)) {
            target = Some(device.create_texture(TextureDesc::d2(width, height, FORMAT))?);
            view.resize(width, height, width as f32 / PAGE_WIDTH);
        }
        let target = target.as_ref().expect("made above");

        // Input and values first, then `update`, then `draw`.
        let mouse = window.input().mouse_position().unwrap_or_default();
        for e in &events {
            forward(&mut view, e, mouse);
        }
        for event in view.poll_events() {
            match event {
                HtmlEvent::Click { id: Some(id), .. } if id == "warn" => acknowledged = !acknowledged,
                HtmlEvent::Cursor(icon) => {
                    window.set_cursor_visible(icon.is_some());
                    window.set_cursor(icon.unwrap_or_default());
                }
                _ => {}
            }
        }
        let now = start.elapsed();
        let tick = now.as_millis() as u64 * 30 / 1000;
        if tick != shown {
            shown = tick;
            hud.set(&mut view, Hud::VALUES, tick)?;
            // Replaces the text that `Hud::set` gave #warn.
            view.set_text(warning, if acknowledged { "ACKNOWLEDGED" } else { "CLICK TO ACKNOWLEDGE" })?;
        }
        view.update(now);

        while pending.len() >= IN_FLIGHT {
            pending.pop_front().expect("not empty").wait()?;
        }
        let mut list = device.create_command_list()?;
        let t = now.as_secs_f32();
        let push: Vec<u8> = [width as f32, height as f32, (t * 0.5).sin() * 0.15, (t * 0.3).sin() * 0.4].iter().flat_map(|f| f.to_le_bytes()).collect();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(target, Load::Clear([0.0, 0.0, 0.0, 1.0]), true)], depth: None })?;
        list.draw(&horizon, 3, 1, 0, 0, &push)?;
        list.end_render()?;
        view.draw(&mut list, target, DrawDesc::default())?;
        pending.push_back(device.submit(list)?);
        window.present(target, 0, 0)?;

        frames += 1;
        if frames >= max_frames {
            break;
        }
    }
    println!("{frames} frames in {:.1} s", start.elapsed().as_secs_f32());
    Ok(())
}
