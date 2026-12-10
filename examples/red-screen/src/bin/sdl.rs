//! `red_screen` with SDL3: a window filled with red, presented by a compushady swapchain.
//! No shaders: red pixels are uploaded to a staging buffer and copied into a texture.
//!
//!     cargo run -p compushady-red-screen --bin sdl -- [--backend d3d12|vulkan|metal|wgpu] [--frames N [--resize WxH]]

use compushady::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use compushady::*;
use sdl3::event::{Event, WindowEvent};

const FORMAT: Format = Format::R8G8B8A8_UNORM;

/// A texture of the given size filled with opaque red.
fn red_texture(device: &Device, width: u32, height: u32) -> Result<Texture> {
    let target = device.create_texture(TextureDesc::d2(width, height, FORMAT))?;
    let staging = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Upload, ..Default::default() })?;
    let pixels = [255u8, 0, 0, 255].repeat((width * height) as usize);
    staging.upload2d(&pixels, target.row_pitch(), width, height, 4)?;
    staging.copy_to(&target, &CopyRegion::default())?;
    Ok(target)
}

/// A swapchain for the window at its current size in pixels, and its red texture.
fn frame(device: &Device, window: &sdl3::video::Window) -> Result<(Swapchain, Texture)> {
    let (width, height) = window.size_in_pixels();
    let desc = SwapchainDesc { format: FORMAT, num_buffers: 3, width, height, ..Default::default() };
    // SAFETY: the swapchain is dropped before the window (see `main`).
    let swapchain = unsafe {
        device.create_swapchain(window.display_handle().unwrap().as_raw(), window.window_handle().unwrap().as_raw(), desc)?
    };
    let target = red_texture(device, swapchain.width(), swapchain.height())?;
    Ok((swapchain, target))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let max_frames: Option<u64> = arg("--frames").and_then(|f| f.parse().ok());
    let resize_to: Option<(u32, u32)> = arg("--resize").and_then(|s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });

    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);

    let sdl = sdl3::init().expect("sdl");
    let video = sdl.video().expect("sdl video");
    let title = format!("compushady red screen, SDL ({})", backend.name());
    // high_pixel_density: real pixels on Retina/HiDPI screens, as the swapchain needs.
    let mut window = video.window(&title, 800, 600).resizable().high_pixel_density().build().expect("window");
    let mut events = sdl.event_pump().expect("sdl events");

    let (mut swapchain, mut target) = frame(&device, &window)?;
    let mut resized = false;
    let mut frames = 0u64;
    'running: loop {
        for event in events.poll_iter() {
            match event {
                Event::Quit { .. } => break 'running,
                Event::Window { win_event: WindowEvent::PixelSizeChanged(..), .. } => resized = true,
                _ => {}
            }
        }
        // Rebuild the swapchain for a new size (not minimized): not every platform resizes it.
        let (w, h) = window.size_in_pixels();
        if resized && w > 0 && h > 0 {
            drop(swapchain); // the old one must be gone before a new one is made for the window
            (swapchain, target) = frame(&device, &window)?;
            resized = false;
        }
        swapchain.present(&target, 0, 0)?;

        frames += 1;
        if let (Some(max), Some((w, h))) = (max_frames, resize_to) {
            if frames == max / 2 {
                window.set_size(w, h).expect("resize");
            }
        }
        if max_frames == Some(frames) {
            println!("presented {frames} frames at {}x{}", swapchain.width(), swapchain.height());
            break;
        }
    }
    // GPU objects before the window.
    drop(target);
    drop(swapchain);
    Ok(())
}
