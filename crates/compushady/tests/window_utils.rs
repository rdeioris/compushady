//! `compushady::utils::window` without a visible window: `cargo test -p compushady --features
//! utils-window --test window_utils`. Not a libtest binary (`harness = false`): the event loop
//! wants the main thread (macOS). Without a display (Linux with neither X11 nor Wayland) the run
//! says so and passes.

use compushady::utils::window::{App, EventKind};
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
    drop(app);
    assert!(!waker_handle.wake(), "no loop to wake once the App is gone");
    println!("window_utils: all passed");
}
