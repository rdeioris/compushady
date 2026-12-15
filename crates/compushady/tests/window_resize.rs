//! Resizing a `utils::window` window from code (`Window::set_size`, no input): a RESIZED event
//! comes, the window reports the new size and the swapchain follows it, and presents keep
//! working without validation reports. `cargo test -p compushady --features utils-window --test
//! window_resize`. Not a libtest binary (`harness = false`): the event loop wants the main thread.
//! `COMPUSHADY_TEST_BACKEND` restricts the backends; without a display, or a window this backend
//! can present to, the run says so and passes. On Windows and macOS the window system must grant
//! the sizes asked for; elsewhere (tiling window managers) a size it refuses is a skip.

mod debug_common;

use std::time::{Duration, Instant};

use compushady::utils::window::{App, EventKind, WindowDesc, WindowId};
use compushady::*;

/// The window systems that give a floating window the size asked for.
const GRANTS: bool = cfg!(any(windows, target_os = "macos"));

/// Present `picture` for `frames` frames.
fn present(app: &mut App, id: WindowId, picture: &Texture, frames: usize) {
    for _ in 0..frames {
        app.poll().unwrap();
        app.window(id).unwrap().present(picture, 0, 0).unwrap();
    }
}

/// Ask for `size`; wait (up to 3 s) for RESIZED events until the window has it. The size the
/// window ended with, or None without any RESIZED.
fn resize(app: &mut App, id: WindowId, size: (u32, u32)) -> Option<(u32, u32)> {
    app.window(id).unwrap().set_size(size.0, size.1);
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut resized = false;
    while Instant::now() < deadline {
        app.wait(Some(Duration::from_millis(10))).unwrap();
        resized |= app.events().iter().any(|e| e.kind == EventKind::RESIZED && e.window == id);
        if resized && app.window(id).unwrap().size() == size {
            break;
        }
    }
    resized.then(|| app.window(id).unwrap().size())
}

fn run(app: &mut App, device: &Device) {
    let backend = device.backend();
    let desc = WindowDesc { title: format!("resize {backend:?}"), width: 256, height: 192, format: Format::B8G8R8A8_UNORM, ..Default::default() };
    let id = match app.create_window(device, &desc) {
        Ok(id) => id,
        Err(e) => {
            println!("{backend:?}: skipped (no presentable window here: {e})");
            return;
        }
    };
    let picture = device.create_texture(TextureDesc::d2(64, 64, Format::B8G8R8A8_UNORM)).unwrap();
    present(app, id, &picture, 3);
    let swapchain_size = |app: &App| {
        let s = app.window(id).unwrap().swapchain().unwrap();
        (s.width(), s.height())
    };
    let first = app.window(id).unwrap().size();
    assert_eq!(swapchain_size(app), first, "{backend:?}: the swapchain at creation");
    for size in [(320, 240), (200, 150), (288, 320)] {
        let Some(got) = resize(app, id, size) else {
            assert!(!GRANTS, "{backend:?}: no RESIZED after set_size{size:?}");
            println!("{backend:?}: resize skipped (the window system gave no new size)");
            break;
        };
        if GRANTS {
            assert_eq!(got, size, "{backend:?}: the window after set_size{size:?}");
        }
        present(app, id, &picture, 4);
        let window = app.window(id).unwrap();
        assert_eq!(window.size(), got, "{backend:?}: the window changed size again after set_size{size:?}");
        assert_eq!(swapchain_size(app), got, "{backend:?}: the swapchain after set_size{size:?}");
        assert!(!window.swapchain().unwrap().out_of_date(), "{backend:?}: out of date after presents at {got:?}");
        println!("{backend:?}: set_size{size:?} -> window and swapchain {got:?}");
    }
    app.window_mut(id).unwrap().close();
    app.poll().unwrap();
}

/// Inside `run`'s callbacks, where the window system's own Resized also arrives (macOS queues
/// it): one RESIZED per `set_size`, and the swapchain follows. In a process of its own (this
/// binary with `--run-loop`): winit on macOS can't run its loop after `pump_events`.
fn run_loop(app: App, device: Device) {
    use std::cell::RefCell;
    use std::rc::Rc;
    let backend = device.backend();
    let checked = device.clone();
    // (RESIZED events, the window and swapchain sizes at the end)
    let seen = Rc::new(RefCell::new((0usize, (0, 0), (0, 0))));
    let out = seen.clone();
    let picture = device.create_texture(TextureDesc::d2(64, 64, Format::B8G8R8A8_UNORM)).unwrap();
    let mut id = None;
    let mut asked: Option<Instant> = None;
    let mut frames = 0u32;
    let result = app.run(move |app| {
        let id = match id {
            Some(id) => id,
            None => {
                let desc = WindowDesc { title: format!("resize in run {backend:?}"), width: 256, height: 192, format: Format::B8G8R8A8_UNORM, ..Default::default() };
                *id.insert(app.create_window(&device, &desc)?)
            }
        };
        frames += 1;
        let mut s = out.borrow_mut();
        s.0 += app.events().iter().filter(|e| e.kind == EventKind::RESIZED && e.window == id).count();
        let window = app.window(id).unwrap();
        window.present(&picture, 0, 0)?;
        if frames == 5 {
            s.0 = 0;
            window.set_size(320, 240);
            asked = Some(Instant::now());
        }
        if asked.is_some_and(|t| t.elapsed() > Duration::from_secs(1)) {
            let sc = window.swapchain().unwrap();
            *s = (s.0, window.size(), (sc.width(), sc.height()));
            app.exit();
        }
        Ok(())
    });
    if let Err(e) = result {
        println!("{backend:?}: run skipped ({e})");
        return;
    }
    let (resized, window, swapchain) = *seen.borrow();
    if GRANTS {
        assert_eq!((resized, window), (1, (320, 240)), "{backend:?}: RESIZED events and the window size in run");
    }
    assert_eq!(swapchain, window, "{backend:?}: the swapchain in run");
    debug_common::clean(&checked);
    println!("{backend:?}: in run, set_size(320, 240) -> {resized} RESIZED, window and swapchain {window:?}");
}

fn main() {
    let app = match App::new() {
        Ok(app) => app,
        Err(e) => {
            println!("skipped: no window system ({e})");
            return;
        }
    };
    // COMPUSHADY_TEST_DEBUG=1: validated devices, and no validation reports.
    let devices = debug_common::devices();
    if std::env::args().any(|a| a == "--run-loop") {
        if let Some(device) = devices.into_iter().next() {
            run_loop(app, device);
        }
        return;
    }
    let mut app = app;
    for device in &devices {
        run(&mut app, device);
        debug_common::clean(device);
    }
    drop(app);
    let status = std::process::Command::new(std::env::current_exe().unwrap()).arg("--run-loop").status().unwrap();
    assert!(status.success(), "the run phase: {status}");
    println!("window_resize: all passed");
}
