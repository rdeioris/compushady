//! A bare window cleared and presented at each vsync, to measure what presenting costs the GPU:
//!
//!   present_cost copy      clear a texture, then `Swapchain::present` copies it into the image
//!   present_cost acquire   clear the image itself (`Swapchain::acquire`, `present_acquired`)
//!   present_cost bare      acquire and present the image, no command list at all
//!
//! `COMPUSHADY_BACKEND` picks the backend (d3d12 by default on Windows). Runs until closed.

use compushady::utils::window::{App, WindowDesc};
use compushady::*;

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "acquire".into());
    let kind = std::env::var("COMPUSHADY_BACKEND").ok().and_then(|b| BackendKind::from_name(&b)).unwrap_or(BackendKind::available()[0]);
    let device = Device::best(kind).expect("no device");
    let mut app = App::new().expect("no window system");
    let desc = WindowDesc { title: format!("present_cost {mode} {kind:?}"), width: 1800, height: 1085, format: Format::B8G8R8A8_UNORM, ..Default::default() };
    let id = app.create_window(&device, &desc).expect("window");
    let mut texture: Option<Texture> = None;
    let mut frame = 0u64;
    while app.poll().unwrap() {
        let Some(window) = app.window(id) else { break };
        if !window.is_open() {
            break;
        }
        let swapchain = window.swapchain().unwrap();
        let shade = (frame % 120) as f32 / 120.0;
        let colour = Load::Clear([0.1, shade, 0.3, 1.0]);
        let mut list = device.create_command_list().unwrap();
        if mode == "copy" {
            let (w, h) = window.size();
            if texture.as_ref().is_none_or(|t| t.info().texture.is_some_and(|d| (d.width, d.height) != (w.max(1), h.max(1)))) {
                texture = Some(device.create_texture(TextureDesc::d2(w.max(1), h.max(1), Format::B8G8R8A8_UNORM)).unwrap());
            }
            let t = texture.as_ref().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: t, load: colour, store: true, resolve: None }], depth: None }).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap();
            window.present(t, 0, 0).unwrap();
        } else if mode == "bare" {
            drop(list);
            swapchain.acquire().unwrap();
            swapchain.present_acquired().unwrap();
        } else {
            if swapchain.out_of_date() {
                texture = None;
            }
            let t = swapchain.acquire().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: colour, store: true, resolve: None }], depth: None }).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap();
            swapchain.present_acquired().unwrap();
        }
        frame += 1;
    }
}
