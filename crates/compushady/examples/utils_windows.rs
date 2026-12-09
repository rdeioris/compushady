//! Two windows from one App. The left one turns brighter with the mouse position; the right
//! one turns red while Space is held and locks the cursor with F (mouselook deltas are
//! printed). Escape closes the focused window; the program ends when both are closed.
//! `--frames N` exits after N frames (unattended runs); `--backend vulkan|d3d12|metal`.

use compushady::utils::window::{App, CursorGrab, EventKind, Key, WindowDesc, WindowId};
use compushady::*;

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

/// A B8G8R8A8 texture filled with one colour.
fn solid(device: &Device, width: u32, height: u32, rgb: [u8; 3]) -> Result<Texture> {
    let texture = device.create_texture(TextureDesc::d2(width.max(1), height.max(1), Format::B8G8R8A8_UNORM))?;
    let l = texture.plane_layout(0, Plane::All)?;
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() })?;
    let texel = [rgb[2], rgb[1], rgb[0], 255];
    let data: Vec<u8> = texel.iter().copied().cycle().take((l.blocks_wide * l.blocks_high * 4) as usize).collect();
    up.upload2d(&data, l.row_pitch, l.blocks_wide, l.blocks_high, 4)?;
    up.copy_to(&texture, &CopyRegion::default())?;
    Ok(texture)
}

fn frame(app: &mut App, device: &Device, ids: (WindowId, WindowId), locked: &mut bool, frames: &mut u64, max_frames: Option<u64>) -> Result<()> {
    for e in app.events() {
        if e.kind != EventKind::MOUSE_MOVE && e.kind != EventKind::MOUSE_DELTA {
            println!("{:?} window {} code {} flags {} ({}, {})", e.kind, e.window.0, e.code, e.flags, e.x, e.y);
        }
    }
    let focused: Vec<_> = app.windows().filter(|w| w.input().focused() && w.input().key_pressed(Key::ESCAPE)).map(|w| w.id()).collect();
    for id in focused {
        app.window_mut(id).unwrap().close();
    }
    if let Some(w) = app.window(ids.0).filter(|w| w.is_open()) {
        let (width, height) = w.size();
        let x = w.input().mouse_position().map_or(0.0, |p| p.0 / width.max(1) as f32);
        w.present(&solid(device, width, height, [0, (x * 255.0) as u8, 64])?, 0, 0)?;
    }
    if let Some(w) = app.window(ids.1).filter(|w| w.is_open()) {
        if w.input().key_pressed(Key::F) {
            *locked = !*locked;
            w.set_cursor_grab(if *locked { CursorGrab::Locked } else { CursorGrab::None })?;
            w.set_cursor_visible(!*locked);
        }
        if *locked && w.input().mouse_delta() != (0.0, 0.0) {
            println!("mouselook {:?}", w.input().mouse_delta());
        }
        let (width, height) = w.size();
        let red = if w.input().key_down(Key::SPACE) { 255 } else { 32 };
        w.present(&solid(device, width, height, [red, 32, 32])?, 0, 0)?;
    }
    *frames += 1;
    if max_frames.is_some_and(|m| *frames >= m) {
        app.exit();
        println!("{frames} frames");
    }
    Ok(())
}

fn main() -> Result<()> {
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let max_frames: Option<u64> = arg("--frames").map(|n| n.parse().expect("--frames N"));
    let device = Device::best(backend)?;
    let mut app = App::new()?;
    let left = app.create_window(&device, &WindowDesc { title: "left: move the mouse".into(), width: 480, height: 320, ..Default::default() })?;
    let right = app.create_window(&device, &WindowDesc { title: "right: Space, F to lock the cursor".into(), width: 480, height: 320, ..Default::default() })?;
    if std::env::args().any(|a| a == "--run") {
        let (mut locked, mut frames) = (false, 0u64);
        let device2 = device.clone();
        app.run(move |app| frame(app, &device2, (left, right), &mut locked, &mut frames, max_frames))?;
        return Ok(());
    }
    let (mut locked, mut frames) = (false, 0u64);
    while app.poll()? {
        frame(&mut app, &device, (left, right), &mut locked, &mut frames, max_frames)?;
    }
    Ok(())
}
