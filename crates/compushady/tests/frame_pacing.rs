//! Frame pacing (`SwapchainDesc::frame_latency`, `Swapchain::wait_frame`) on real windows:
//! `cargo test -p compushady --features utils-window --test frame_pacing`. Not a libtest binary
//! (`harness = false`): the event loop wants the main thread. `COMPUSHADY_TEST_BACKEND`
//! restricts the backends; without a display the run says so and passes.

mod debug_common;

use compushady::utils::window::{App, WindowDesc};
use compushady::*;
use std::time::{Duration, Instant};

const FRAMES: u32 = 40;
const SECOND: Duration = Duration::from_secs(1);

fn desc(title: &str, frame_latency: Option<u32>) -> WindowDesc {
    WindowDesc { title: title.into(), width: 256, height: 192, frame_latency, ..Default::default() }
}

fn run(app: &mut App, device: &Device) {
    let backend = device.backend();
    // Without a latency there is nothing to wait for.
    let plain = match app.create_window(device, &desc("no pacing", None)) {
        Ok(id) => id,
        Err(e) => {
            println!("{backend:?}: skipped (no presentable window here: {e})");
            return;
        }
    };
    let waited = app.window(plain).unwrap().swapchain().unwrap().wait_frame(SECOND);
    assert!(matches!(waited, Err(Error::Value(_))), "{backend:?}: {waited:?}");
    // Presented once: NVIDIA's Vulkan driver (621.47; wgpu picks Vulkan) presents through a D3D12
    // queue of its own, and releases it in use when the swapchain never presented, which the
    // D3D12 debug layer ends the process for when the device goes.
    let picture = device.create_texture(TextureDesc::d2(64, 64, Format::B8G8R8A8_UNORM)).unwrap();
    app.window(plain).unwrap().present(&picture, 0, 0).unwrap();
    app.window_mut(plain).unwrap().close();
    app.poll().unwrap();

    for n in [0, 17] {
        let made = app.create_window(device, &desc("bad latency", Some(n)));
        assert!(matches!(made, Err(Error::Value(_))), "{backend:?}: latency {n}");
    }
    if !device.capabilities().frame_pacing {
        let made = app.create_window(device, &desc("unsupported", Some(1)));
        assert!(matches!(made, Err(Error::Unsupported(_))), "{backend:?}");
        println!("{backend:?}: no frame pacing");
        return;
    }

    for latency in [1, 2] {
        let id = app.create_window(device, &desc(&format!("latency {latency} {backend:?}"), Some(latency))).unwrap();
        app.poll().unwrap();
        let mut late = Vec::new();
        let start = Instant::now();
        for i in 0..FRAMES {
            app.poll().unwrap();
            if i == FRAMES / 2 {
                // Pacing goes on over a rebuild of the images.
                app.window(id).unwrap().set_size(320, 240);
            }
            let swapchain = app.window(id).unwrap().swapchain().unwrap();
            if !swapchain.wait_frame(SECOND).unwrap() {
                late.push(i);
            } else {
                // The turn is ours until the present: no second wait.
                let again = Instant::now();
                assert!(swapchain.wait_frame(SECOND).unwrap());
                assert!(again.elapsed() < Duration::from_millis(5), "{backend:?}: {:?}", again.elapsed());
            }
            swapchain.present(&picture, 0, 0).unwrap();
        }
        let took = start.elapsed();
        println!("{backend:?}: latency {latency}: {FRAMES} frames in {took:?}, waits timed out: {late:?}");
        assert!(late.len() < FRAMES as usize / 4, "{backend:?}: latency {latency}: waits timed out: {late:?} of {FRAMES}");
        app.window_mut(id).unwrap().close();
        app.poll().unwrap();
    }
}

fn main() {
    let mut app = match App::new() {
        Ok(app) => app,
        Err(e) => {
            println!("skipped: no window system ({e})");
            return;
        }
    };
    for device in debug_common::devices() {
        run(&mut app, &device);
        debug_common::clean(&device);
    }
    println!("frame_pacing: all passed");
}
