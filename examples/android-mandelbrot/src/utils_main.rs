//! The Mandelbrot app on compushady::utils: App::run drives the loop, the window and its
//! swapchain come and go with the activity (Suspended/Resumed).

use compushady::utils::window::{App, WindowDesc, WindowId};
use compushady::*;

static SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mandelbrot.spv"));

pub fn main(android: winit::platform::android::activity::AndroidApp) {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("mandelbrot"));
    let device = Device::best(BackendKind::Vulkan).expect("no Vulkan device");
    let shader = ShaderBlob::spirv(SHADER.to_vec());
    let app = App::new_android(android).expect("event loop");
    let start = std::time::Instant::now();
    let mut window: Option<WindowId> = None;
    let mut target: Option<(Texture, Compute)> = None;
    let result = app.run(move |app| {
        let id = match window {
            Some(id) => id,
            None => *window.insert(app.create_window(&device, &WindowDesc { format: Format::R8G8B8A8_UNORM, ..Default::default() })?),
        };
        let Some(w) = app.window(id) else { return Ok(()) };
        let (width, height) = w.size();
        if width == 0 || height == 0 || w.swapchain().is_none() {
            return Ok(());
        }
        if target.as_ref().is_none_or(|(t, _)| (t.info().width(), t.info().height()) != (width, height)) {
            let t = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
            let c = device.create_compute(&shader, ComputeDesc { uav: &[&t], push_size: 16, ..Default::default() })?;
            target = Some((t, c));
        }
        let (t, c) = target.as_ref().unwrap();
        let params: Vec<u8> = [start.elapsed().as_secs_f32(), width as f32 / height as f32, -0.743_643_9, 0.131_825_9].iter().flat_map(|f| f.to_le_bytes()).collect();
        c.dispatch(width.div_ceil(8), height.div_ceil(8), 1, &params)?;
        w.present(t, 0, 0)
    });
    if let Err(e) = result {
        log::error!("{e}");
    }
}
