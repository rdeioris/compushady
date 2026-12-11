//! `compushady::utils::window` without a visible window: `cargo test -p compushady --features
//! utils-window --test window_utils`. Not a libtest binary (`harness = false`): the event loop
//! wants the main thread (macOS). Without a display (Linux with neither X11 nor Wayland) the run
//! says so and passes.

use compushady::utils::window::{App, CursorIcon, EventKind, Theme, WindowDesc};
use compushady::{BackendKind, Device, Error};
use std::time::{Duration, Instant};

/// Another thread wakes a `wait` that has no timeout.
fn waker(app: &mut App) {
    // Drain whatever the window system queued at start.
    while app.wait(Some(Duration::from_millis(50))).unwrap() && !app.events().is_empty() {}
    let waker = app.waker();
    let other = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        assert!(waker.wake());
        assert!(waker.clone().wake(), "a clone wakes too");
    });
    let start = Instant::now();
    let mut woke = false;
    while start.elapsed() < Duration::from_secs(10) {
        assert!(app.wait(None).unwrap());
        let wakes = app.events().iter().filter(|e| e.kind == EventKind::WAKE).count();
        assert!(wakes <= 1, "one WAKE per frame");
        if wakes == 1 {
            woke = true;
            break;
        }
    }
    other.join().unwrap();
    let elapsed = start.elapsed();
    assert!(woke, "wait(None) returned with a WAKE event");
    assert!(elapsed >= Duration::from_millis(150) && elapsed < Duration::from_secs(5), "woken after {elapsed:?}");
    // A wake before the loop runs is kept for the next frame.
    assert!(app.waker().wake());
    assert!(app.wait(Some(Duration::from_secs(5))).unwrap());
    let mut seen = app.events().iter().any(|e| e.kind == EventKind::WAKE);
    while !seen && app.poll().unwrap() {
        seen = app.events().iter().any(|e| e.kind == EventKind::WAKE);
        if start.elapsed() > Duration::from_secs(15) {
            break;
        }
    }
    assert!(seen);
    println!("waker: ok (woken after {elapsed:?})");
}

/// Cursor shapes, icons and themes on a hidden window of the first backend's best device.
fn window_features(app: &mut App) {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let Some(device) = BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).find_map(|b| Device::best(b).ok()) else {
        println!("window features: skipped (no device)");
        return;
    };
    let id = app.create_window(&device, &WindowDesc { title: "hidden".into(), width: 64, height: 64, visible: false, theme: Some(Theme::Dark), ..Default::default() });
    // Headless displays (Xvfb without DRI3, a headless compositor) have no presentable surface.
    let id = match id {
        Ok(id) => id,
        Err(e @ (Error::Unsupported(_) | Error::Backend(_))) => {
            println!("window features: skipped (no presentable window here: {e})");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let w = app.window(id).unwrap();
    for name in ["default", "pointer", "text", "move", "crosshair", "wait", "progress", "not-allowed", "grab", "ew-resize", "ns-resize", "nesw-resize", "nwse-resize", "n-resize", "se-resize", "help"] {
        let icon: CursorIcon = name.parse().unwrap();
        assert_eq!(icon.name(), name);
        w.set_cursor(icon);
    }
    let rgba: Vec<u8> = (0..32 * 32).flat_map(|i| [(i % 32 * 8) as u8, (i / 32 * 8) as u8, 128, 255]).collect();
    w.set_icon(Some((&rgba, 32, 32))).unwrap();
    assert!(w.set_icon(Some((&rgba, 32, 31))).is_err(), "the size must match the pixels");
    w.set_icon(None).unwrap();
    let dark = w.theme();
    w.set_theme(Some(Theme::Light));
    let light = w.theme();
    w.set_theme(None);
    println!("window features: ok (system theme {:?})", w.theme());
    assert_eq!((dark, light), (Some(Theme::Dark), Some(Theme::Light)));
    #[cfg(windows)]
    {
        // What DWM has for the title bar.
        use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
        #[link(name = "dwmapi")]
        unsafe extern "system" {
            fn DwmGetWindowAttribute(hwnd: isize, attribute: u32, value: *mut std::ffi::c_void, size: u32) -> i32;
        }
        let RawWindowHandle::Win32(h) = w.window_handle().unwrap().as_raw() else { unreachable!() };
        let dwm = |theme| {
            w.set_theme(theme);
            let mut dark = -1i32;
            assert!(unsafe { DwmGetWindowAttribute(h.hwnd.get(), 20, &mut dark as *mut i32 as *mut _, 4) } >= 0);
            dark
        };
        assert_eq!((dwm(Some(Theme::Dark)), dwm(Some(Theme::Light))), (1, 0));
    }
    app.window_mut(id).unwrap().close();
    app.poll().unwrap();
}

/// A text round trip through the system clipboard, which is the user's: only with
/// `COMPUSHADY_TEST_CLIPBOARD=1`, and the text it held is put back.
fn clipboard(app: &mut App) {
    if std::env::var("COMPUSHADY_TEST_CLIPBOARD").as_deref() != Ok("1") {
        println!("clipboard: skipped (COMPUSHADY_TEST_CLIPBOARD=1 runs it)");
        return;
    }
    // Wayland compositors without a data-control protocol (weston) give no clipboard to a
    // client without focus: arboard reports it unsupported.
    let before = match app.clipboard_text() {
        Ok(b) => b,
        Err(compushady::Error::Unsupported(e)) => {
            println!("clipboard: skipped ({e})");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let text = format!("compushady clipboard \u{e8}\u{1f600} {}", std::process::id());
    app.set_clipboard_text(&text).unwrap();
    assert_eq!(app.clipboard_text().unwrap().as_deref(), Some(text.as_str()));
    if let Some(b) = before {
        app.set_clipboard_text(&b).unwrap();
    }
    println!("clipboard: ok");
}

fn main() {
    let mut app = match App::new() {
        Ok(app) => app,
        Err(e) => {
            println!("skipped: no window system ({e})");
            return;
        }
    };
    let waker_handle = app.waker();
    waker(&mut app);
    window_features(&mut app);
    clipboard(&mut app);
    drop(app);
    assert!(!waker_handle.wake(), "no loop to wake once the App is gone");
    println!("window_utils: all passed");
}
