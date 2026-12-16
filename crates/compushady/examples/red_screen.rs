//! The smallest windowed compushady program: a winit window filled with red, on Windows
//! (D3D12, Vulkan, wgpu), Linux (X11 or Wayland: Vulkan, wgpu) and macOS (Metal, Vulkan, wgpu).
//!
//! No shaders (so no DXC needed): red pixels are uploaded to a staging buffer, copied into a
//! texture, and the swapchain presents the texture every frame.
//!
//!     cargo run -p compushady --example red_screen -- [--backend d3d12|vulkan|metal|wgpu] [--frames N [--resize WxH]]

use compushady::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use compushady::*;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const FORMAT: Format = Format::R8G8B8A8_UNORM;

/// A texture of the given size filled with opaque red.
fn red_texture(device: &Device, width: u32, height: u32) -> Result<Texture> {
    let target = device.create_texture(TextureDesc::d2(width, height, FORMAT))?;
    let staging = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Upload, ..Default::default() })?;
    let pixels = [255u8, 0, 0, 255].repeat((width * height) as usize);
    // upload2d lays the tightly packed rows out with the texture's row pitch.
    staging.upload2d(&pixels, target.row_pitch(), width, height, 4)?;
    staging.copy_to(&target, &CopyRegion::default())?;
    Ok(target)
}

/// The swapchain and the texture it presents, both sized like the window.
struct Frame {
    swapchain: Swapchain,
    target: Texture,
}

impl Frame {
    fn new(device: &Device, window: &Window) -> Result<Frame> {
        // Physical pixels: on HiDPI screens (Retina, scaled Windows/Wayland) this is the real size.
        let size = window.inner_size();
        let desc = SwapchainDesc { format: FORMAT, num_buffers: 3, width: size.width, height: size.height, color_space: None, present_mode: Default::default(), frame_latency: None };
        // SAFETY: `App` drops every Frame before the window (see `resize` and `main`).
        let swapchain = unsafe {
            device.create_swapchain(window.display_handle().unwrap().as_raw(), window.window_handle().unwrap().as_raw(), desc)?
        };
        let target = red_texture(device, swapchain.width(), swapchain.height())?;
        Ok(Frame { swapchain, target })
    }
}

struct App {
    device: Device,
    window: Option<Window>,
    frame: Option<Frame>,
    /// Set by `Resized`: the swapchain is rebuilt before the next frame. Not every platform
    /// tells the swapchain about a new size (Wayland surfaces have none, a CAMetalLayer keeps
    /// its drawable size), so recreating it is the portable way to follow the window.
    resized: bool,
    frames: u64,
    max_frames: Option<u64>,
    /// `--resize WxH`: resize the window halfway through `--frames` (tests the resize path).
    resize_to: Option<(u32, u32)>,
}

impl App {
    fn resize(&mut self) -> Result<()> {
        let window = self.window.as_ref().unwrap();
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(()); // minimized: keep the old swapchain until there is something to show
        }
        // The old swapchain must be gone before a new one is made for the same window.
        self.frame = None;
        self.frame = Some(Frame::new(&self.device, window)?);
        self.resized = false;
        Ok(())
    }

    fn redraw(&mut self) -> Result<()> {
        if self.resized {
            self.resize()?;
        }
        let frame = self.frame.as_ref().unwrap();
        frame.swapchain.present(&frame.target, 0, 0)
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let title = format!("compushady red screen ({})", self.device.backend().name());
        let window = event_loop.create_window(Window::default_attributes().with_title(title)).expect("window");
        self.frame = Some(Frame::new(&self.device, &window).expect("swapchain"));
        self.window = Some(window);
        if self.max_frames.is_some() {
            event_loop.set_control_flow(ControlFlow::Poll); // keep presenting until --frames
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => {
                self.resized = true;
                self.window.as_ref().unwrap().request_redraw();
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.redraw() {
                    eprintln!("frame failed: {e}");
                    event_loop.exit();
                    return;
                }
                self.frames += 1;
                if let (Some(max), Some((w, h))) = (self.max_frames, self.resize_to) {
                    if self.frames == max / 2 {
                        // Some platforms (Wayland) apply the size at once and return it, with no `Resized` event.
                        if self.window.as_ref().unwrap().request_inner_size(winit::dpi::LogicalSize::new(w, h)).is_some() {
                            self.resized = true;
                        }
                    }
                }
                if self.max_frames == Some(self.frames) {
                    let frame = self.frame.as_ref().unwrap();
                    println!("presented {} frames at {}x{}", self.frames, frame.swapchain.width(), frame.swapchain.height());
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.max_frames.is_some() {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let mut app = App {
        device,
        window: None,
        frame: None,
        resized: false,
        frames: 0,
        max_frames: arg("--frames").and_then(|f| f.parse().ok()),
        resize_to: arg("--resize").and_then(|s| {
            let (w, h) = s.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        }),
    };
    EventLoop::new().expect("event loop").run_app(&mut app).expect("run");
    // GPU objects before the window.
    app.frame = None;
    app.window = None;
    Ok(())
}
