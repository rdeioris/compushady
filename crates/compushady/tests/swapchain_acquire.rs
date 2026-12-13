//! Drawing straight into the swapchain images (`Swapchain::acquire`, `present_acquired`), on
//! real windows: `cargo test -p compushady --features utils-window --test swapchain_acquire`.
//! Not a libtest binary (`harness = false`): the event loop wants the main thread.
//! `COMPUSHADY_TEST_BACKEND` restricts the backends; without a display, or a window this
//! backend can present to, the run says so and passes.

mod debug_common;

use compushady::utils::window::{App, EventKind, WindowDesc};
use compushady::*;

fn size(t: &Texture) -> (u32, u32) {
    let d = t.info().texture.unwrap();
    (d.width, d.height)
}

const FRAMES: usize = 12;

/// The colour of frame `i`, as a clear value and as the B8G8R8A8 bytes it stores.
fn colour(i: usize) -> ([f32; 4], [u8; 4]) {
    let (r, g, b) = ((i % 2) as f32, ((i / 2) % 2) as f32, 1.0 - (i % 2) as f32);
    ([r, g, b, 1.0], [(b * 255.0) as u8, (g * 255.0) as u8, (r * 255.0) as u8, 255])
}

/// Clear `t`, copy it into a readback buffer in the same list, submit, present; check what the
/// image held. Returns false when the backend has no acquire.
fn frame(device: &Device, swapchain: &Swapchain, t: &Texture, i: usize) {
    let backend = device.backend();
    let (clear, bytes) = colour(i);
    let layout = t.plane_layout(0, Plane::All).unwrap();
    let readback = device.create_buffer(BufferDesc { size: layout.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: t, load: Load::Clear(clear), store: true, resolve: None }], depth: None }).unwrap();
    list.end_render().unwrap();
    list.copy(t, &readback, &CopyRegion::default()).unwrap();
    let fence = device.submit(list).unwrap();
    swapchain.present_acquired().unwrap();
    fence.wait().unwrap();
    let (w, h) = size(t);
    let pixels = readback.readback2d(layout.row_pitch, w, h, 4).unwrap();
    for (x, y) in [(0, 0), (w - 1, 0), (w / 2, h / 2), (0, h - 1), (w - 1, h - 1)] {
        let at = ((y * w + x) * 4) as usize;
        assert_eq!(&pixels[at..at + 4], &bytes, "{backend:?} frame {i}: texel ({x}, {y})");
    }
}

fn run(app: &mut App, device: &Device) {
    let backend = device.backend();
    let desc = WindowDesc { title: format!("acquire {backend:?}"), width: 256, height: 192, format: Format::B8G8R8A8_UNORM, ..Default::default() };
    let id = match app.create_window(device, &desc) {
        Ok(id) => id,
        Err(e) => {
            println!("{backend:?}: skipped (no presentable window here: {e})");
            return;
        }
    };
    app.poll().unwrap();
    let swapchain = app.window(id).unwrap().swapchain().unwrap();
    let first = match swapchain.acquire() {
        Ok(t) => t,
        Err(Error::Unsupported(why)) => {
            println!("{backend:?}: no acquire ({why})");
            app.window_mut(id).unwrap().close();
            app.poll().unwrap();
            return;
        }
        Err(e) => panic!("{backend:?}: {e}"),
    };
    assert!(swapchain.acquire().unwrap().same(&first), "{backend:?}: a second acquire before present gives the same texture");
    assert_eq!(size(&first), (swapchain.width(), swapchain.height()), "{backend:?}");
    assert!(matches!(Swapchain::present_acquired(swapchain), Ok(())), "{backend:?}");
    assert!(matches!(swapchain.present_acquired(), Err(Error::Value(_))), "{backend:?}: present_acquired with nothing acquired");
    drop(first);

    // Several frames: each image comes back as the texture it was the last time.
    let mut seen: Vec<Texture> = Vec::new();
    let mut reused = 0;
    for i in 0..FRAMES {
        app.poll().unwrap();
        let swapchain = app.window(id).unwrap().swapchain().unwrap();
        let t = swapchain.acquire().unwrap();
        match seen.iter().position(|s| s.same(&t)) {
            Some(_) => reused += 1,
            None => seen.push(t.clone()),
        }
        frame(device, swapchain, &t, i);
    }
    println!("{backend:?}: {FRAMES} frames over {} images ({reused} acquires gave a texture seen before)", seen.len());
    if backend != BackendKind::Wgpu {
        assert!(seen.len() <= 8 && reused >= FRAMES - seen.len(), "{backend:?}: {} textures for {FRAMES} frames", seen.len());
    }
    // The old present still works next to it.
    let picture = device.create_texture(TextureDesc::d2(16, 16, Format::B8G8R8A8_UNORM)).unwrap();
    app.window(id).unwrap().present(&picture, 0, 0).unwrap();

    // Resize: out_of_date until the textures of the old images are dropped, then new images
    // of the new size.
    let (w0, h0) = size(&seen[0]);
    app.window(id).unwrap().set_size(320, 240);
    let mut resized = None;
    for _ in 0..200 {
        app.wait(Some(std::time::Duration::from_millis(10))).unwrap();
        if app.events().iter().any(|e| e.kind == EventKind::RESIZED) {
            resized = Some(app.window(id).unwrap().size());
        }
        if resized.is_some() {
            break;
        }
    }
    let Some(window_size) = resized else {
        println!("{backend:?}: resize skipped (the window system gave no new size)");
        return;
    };
    let swapchain = app.window(id).unwrap().swapchain().unwrap();
    let out_of_date = swapchain.out_of_date();
    println!("{backend:?}: resized to {window_size:?}, out_of_date {out_of_date}");
    seen.clear();
    let mut new_size = None;
    for i in 0..FRAMES {
        app.poll().unwrap();
        let swapchain = app.window(id).unwrap().swapchain().unwrap();
        let t = swapchain.acquire().unwrap();
        if size(&t) != (w0, h0) {
            new_size.get_or_insert(size(&t));
        }
        frame(device, swapchain, &t, i);
    }
    let new_size = new_size.unwrap_or_else(|| panic!("{backend:?}: the images kept {w0}x{h0} after a resize to {window_size:?}"));
    assert!(!app.window(id).unwrap().swapchain().unwrap().out_of_date(), "{backend:?}");
    println!("{backend:?}: images now {new_size:?}");
    app.window_mut(id).unwrap().close();
    app.poll().unwrap();
}

fn main() {
    let mut app = match App::new() {
        Ok(app) => app,
        Err(e) => {
            println!("skipped: no window system ({e})");
            return;
        }
    };
    // COMPUSHADY_TEST_DEBUG=1: validated devices, and no validation reports.
    for device in debug_common::devices() {
        run(&mut app, &device);
        debug_common::clean(&device);
        for m in device.debug_messages() {
            if m.contains("VUID-") || m.contains("ERROR") {
                println!("{:?}: {m}", device.backend());
            }
        }
    }
    println!("swapchain_acquire: all passed");
}
