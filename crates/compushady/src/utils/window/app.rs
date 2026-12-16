//! The event loop (winit), windows and their swapchains.

use super::event::{Event, EventKind, TouchPhase, WindowId};
use super::input::Input;
use super::keys::{self, Key};
use crate::{ColorSpace, Device, Error, Format, PresentMode, Result, Swapchain, SwapchainDesc, Texture};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopBuilder, EventLoopProxy};
use winit::keyboard::PhysicalKey;
use winit::raw_window_handle::{DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle};
pub use winit::window::{CursorIcon, Theme};

/// Options of a window and its swapchain.
#[derive(Debug, Clone)]
pub struct WindowDesc {
    pub title: String,
    /// Physical pixels.
    pub width: u32,
    pub height: u32,
    pub resizable: bool,
    pub visible: bool,
    pub format: Format,
    /// The swapchain's colour space, as `SwapchainDesc::color_space`: `None` is SDR.
    pub color_space: Option<ColorSpace>,
    /// The swapchain's present mode, as `SwapchainDesc::present_mode`.
    pub present_mode: PresentMode,
    /// Frame pacing, as `SwapchainDesc::frame_latency` (`Swapchain::wait_frame`).
    pub frame_latency: Option<u32>,
    pub num_buffers: u32,
    /// Close the window when the user asks (title bar, Alt+F4). When false, CLOSE_REQUESTED
    /// is still reported and the caller decides.
    pub close_on_request: bool,
    /// Light or dark window decorations (title bar), as `Window::set_theme`: `None` follows the
    /// system.
    pub theme: Option<Theme>,
}

impl Default for WindowDesc {
    fn default() -> Self {
        Self { title: "compushady".into(), width: 1024, height: 768, resizable: true, visible: true, format: Format::B8G8R8A8_UNORM, color_space: None, present_mode: PresentMode::Vsync, frame_latency: None, num_buffers: 3, close_on_request: true, theme: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorGrab {
    /// The cursor moves freely.
    None,
    /// The cursor cannot leave the window.
    Confined,
    /// The cursor does not move (use `Input::mouse_delta`).
    Locked,
}

/// A window, its swapchain and its input.
pub struct Window {
    // Declared before `window`: the swapchain is dropped before the native window.
    swapchain: Option<Swapchain>,
    window: winit::window::Window,
    id: WindowId,
    device: Device,
    desc: WindowDesc,
    size: (u32, u32),
    scale: f64,
    open: bool,
    input: Input,
    /// The theme last asked for (winit doesn't report it back on Windows).
    theme: std::cell::Cell<Option<Theme>>,
    /// A size `set_size` got at once (Wayland applies it without a resize event): reported as
    /// RESIZED at the next frame's start.
    granted: std::cell::Cell<Option<(u32, u32)>>,
    /// The size a granted RESIZED reported: the window system's own Resized of that size, if
    /// one follows (macOS inside `run`), is not reported again.
    echo: Option<(u32, u32)>,
}

/// The apps theme of the Windows settings (Personalization > Colors).
#[cfg(windows)]
fn system_theme() -> Theme {
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(key: isize, subkey: *const u16, value: *const u16, flags: u32, kind: *mut u32, data: *mut std::ffi::c_void, size: *mut u32) -> i32;
    }
    const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as i32 as isize;
    const RRF_RT_REG_DWORD: u32 = 0x10;
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (key, name) = (wide(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"), wide("AppsUseLightTheme"));
    let (mut light, mut size) = (1u32, 4u32);
    // SAFETY: the strings are NUL terminated, the data a DWORD of `size` bytes.
    let r = unsafe { RegGetValueW(HKEY_CURRENT_USER, key.as_ptr(), name.as_ptr(), RRF_RT_REG_DWORD, std::ptr::null_mut(), &mut light as *mut u32 as *mut _, &mut size) };
    if r == 0 && light == 0 { Theme::Dark } else { Theme::Light }
}

fn handle_err(e: HandleError) -> Error {
    Error::Backend(format!("window handle: {e}"))
}

impl Window {
    fn new(id: WindowId, window: winit::window::Window, device: Device, desc: WindowDesc) -> Result<Window> {
        let s = window.inner_size();
        let mut w = Window { swapchain: None, scale: window.scale_factor(), window, id, device, desc, size: (s.width, s.height), open: true, input: Input::default(), theme: std::cell::Cell::new(None), granted: std::cell::Cell::new(None), echo: None };
        w.rebuild_swapchain()?;
        Ok(w)
    }

    fn rebuild_swapchain(&mut self) -> Result<()> {
        self.swapchain = None;
        let display = self.window.display_handle().map_err(handle_err)?.as_raw();
        let handle = self.window.window_handle().map_err(handle_err)?.as_raw();
        let desc = SwapchainDesc { format: self.desc.format, num_buffers: self.desc.num_buffers, width: self.size.0, height: self.size.1, color_space: self.desc.color_space, present_mode: self.desc.present_mode, frame_latency: self.desc.frame_latency };
        // SAFETY: the swapchain is dropped before the native window: it is declared first, and
        // `suspended` drops it while the native window still exists.
        self.swapchain = Some(unsafe { self.device.create_swapchain(display, handle, desc)? });
        Ok(())
    }

    /// The id of this window.
    pub fn id(&self) -> WindowId {
        self.id
    }
    /// Physical pixels.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
    /// Ask for a client area of `width` x `height` physical pixels: a RESIZED event follows
    /// once the window system took it (it may give another size, or none, as tiling window
    /// managers and phones do).
    pub fn set_size(&self, width: u32, height: u32) {
        let granted = self.window.request_inner_size(winit::dpi::PhysicalSize::new(width, height));
        // AppKit resizes at once, and winit drops its Resized when set_size runs outside the
        // event loop's callbacks (App::poll, App::wait): the size the window has now is granted.
        #[cfg(target_os = "macos")]
        let granted = granted.or_else(|| Some(self.window.inner_size()));
        if let Some(s) = granted {
            self.granted.set(Some((s.width, s.height)));
        }
    }
    /// Physical pixels per logical pixel.
    pub fn scale_factor(&self) -> f64 {
        self.scale
    }
    /// False once closed.
    pub fn is_open(&self) -> bool {
        self.open
    }
    /// The window and its swapchain go away at the next poll/wait/frame.
    pub fn close(&mut self) {
        self.open = false;
    }
    /// Set the title bar text.
    pub fn set_title(&self, title: &str) {
        self.window.set_title(title);
    }
    /// Borderless fullscreen on the window's monitor.
    pub fn set_fullscreen(&self, on: bool) {
        self.window.set_fullscreen(on.then_some(winit::window::Fullscreen::Borderless(None)));
    }
    /// Show or hide the cursor over the window.
    pub fn set_cursor_visible(&self, on: bool) {
        self.window.set_cursor_visible(on);
    }
    /// The cursor's shape over the window (winit's `CursorIcon`: `Default`, `Pointer` (hand),
    /// `Text`, `Move`, `Crosshair`, `Wait`, `NotAllowed`, the `*Resize` directions...). Its CSS
    /// name parses into it (`"pointer".parse::<CursorIcon>()`). Where the platform lacks a shape
    /// it shows its nearest one.
    pub fn set_cursor(&self, icon: CursorIcon) {
        self.window.set_cursor(icon);
    }
    /// The window's icon (title bar, task bar) from `width` x `height` RGBA8 pixels, row by row;
    /// `None` restores the default. Windows and X11; ignored on Wayland (the desktop file names
    /// the icon) and macOS (the application bundle has it).
    pub fn set_icon(&self, icon: Option<(&[u8], u32, u32)>) -> Result<()> {
        let icon = match icon {
            Some((rgba, width, height)) => {
                if width == 0 || height == 0 || rgba.len() as u64 != width as u64 * height as u64 * 4 {
                    return Err(Error::Value(format!("an icon of {width}x{height} RGBA8 pixels is {} bytes, not {}", width as u64 * height as u64 * 4, rgba.len())));
                }
                Some(winit::window::Icon::from_rgba(rgba.to_vec(), width, height).map_err(|e| Error::Value(format!("icon: {e}")))?)
            }
            None => None,
        };
        self.window.set_window_icon(icon);
        Ok(())
    }
    /// Light or dark decorations; `None` follows the system. Windows: the title bar through
    /// `DwmSetWindowAttribute(DWMWA_USE_IMMERSIVE_DARK_MODE)` (Windows 10 20H1 and later; build
    /// 18985 and earlier use the older attribute 19). X11: the `_GTK_THEME_VARIANT` hint;
    /// Wayland: winit's own decorations; macOS: the window's appearance.
    pub fn set_theme(&self, theme: Option<Theme>) {
        self.theme.set(theme);
        self.window.set_theme(theme);
        #[cfg(windows)]
        self.dark_title_bar(theme.unwrap_or_else(system_theme));
    }
    /// The theme the window has now: the one asked for, else the system's (`None` where the
    /// platform can't say).
    pub fn theme(&self) -> Option<Theme> {
        #[cfg(windows)]
        return Some(self.theme.get().unwrap_or_else(system_theme));
        #[cfg(not(windows))]
        self.theme.get().or_else(|| self.window.theme())
    }
    #[cfg(windows)]
    fn dark_title_bar(&self, theme: Theme) {
        use winit::raw_window_handle::RawWindowHandle;
        #[link(name = "dwmapi")]
        unsafe extern "system" {
            fn DwmSetWindowAttribute(hwnd: isize, attribute: u32, value: *const std::ffi::c_void, size: u32) -> i32;
        }
        let Ok(RawWindowHandle::Win32(h)) = self.window.window_handle().map(|h| h.as_raw()) else { return };
        let dark: i32 = (theme == Theme::Dark) as i32;
        // DWMWA_USE_IMMERSIVE_DARK_MODE: 20, or 19 before Windows 10 20H1.
        for attribute in [20, 19] {
            // SAFETY: the handle is the live window's; the value is a BOOL.
            if unsafe { DwmSetWindowAttribute(h.hwnd.get(), attribute, &dark as *const i32 as *const _, 4) } >= 0 {
                break;
            }
        }
    }
    /// Locked falls back to Confined where the platform cannot lock, and vice versa.
    pub fn set_cursor_grab(&self, grab: CursorGrab) -> Result<()> {
        use winit::window::CursorGrabMode as M;
        let (first, second) = match grab {
            CursorGrab::None => (M::None, M::None),
            CursorGrab::Confined => (M::Confined, M::Locked),
            CursorGrab::Locked => (M::Locked, M::Confined),
        };
        self.window.set_cursor_grab(first).or_else(|_| self.window.set_cursor_grab(second)).map_err(|e| Error::Unsupported(format!("cursor grab: {e}")))
    }
    /// The input of the current frame.
    pub fn input(&self) -> &Input {
        &self.input
    }
    /// `None` while an Android app is suspended.
    pub fn swapchain(&self) -> Option<&Swapchain> {
        self.swapchain.as_ref()
    }
    /// The (format, colour space) pairs `WindowDesc` can ask for on this window's display now
    /// (`Device::surface_formats`).
    pub fn surface_formats(&self) -> Result<Vec<(Format, ColorSpace)>> {
        let display = self.window.display_handle().map_err(handle_err)?.as_raw();
        let handle = self.window.window_handle().map_err(handle_err)?.as_raw();
        // SAFETY: the handles are those of the live window.
        unsafe { self.device.surface_formats(display, handle) }
    }
    /// The present modes `WindowDesc` can ask for on this window (`Device::surface_present_modes`).
    pub fn surface_present_modes(&self) -> Result<Vec<PresentMode>> {
        let display = self.window.display_handle().map_err(handle_err)?.as_raw();
        let handle = self.window.window_handle().map_err(handle_err)?.as_raw();
        // SAFETY: the handles are those of the live window.
        unsafe { self.device.surface_present_modes(display, handle) }
    }
    /// Present `texture` at `(x, y)`; does nothing while minimised, suspended or closed.
    pub fn present(&self, texture: &Texture, x: u32, y: u32) -> Result<()> {
        match &self.swapchain {
            Some(s) if self.open && self.size.0 > 0 && self.size.1 > 0 => s.present(texture, x, y),
            _ => Ok(()),
        }
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        self.window.window_handle()
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        self.window.display_handle()
    }
}

/// Everything the event loop callbacks touch.
pub(super) struct State {
    pub(super) windows: Vec<Window>,
    pub(super) events: Vec<Event>,
    pending: Vec<(WindowId, Device, WindowDesc)>,
    pub(super) failed: Vec<(WindowId, Error)>,
    next_id: u64,
    pub(super) exit: bool,
    created_any: bool,
    focused: Option<WindowId>,
    suspended: bool,
    /// Set by `run`'s Runner for exactly the duration of one call of the frame closure: it is
    /// the `&ActiveEventLoop` winit passed to `about_to_wait`, which stays borrowed (alive) for
    /// that whole call. `create_window` dereferences it only while it is `Some`.
    pub(super) active: Option<*const ActiveEventLoop>,
    wait: bool,
    /// Events were gathered by `create_window` since the last frame began: keep them.
    carry: bool,
    /// How many events the last `step` handed out; later ones came from `create_window`.
    delivered: usize,
}

impl State {
    fn new() -> Self {
        // Suspended until the first `resumed`: winit wants windows created from there on.
        Self { windows: Vec::new(), events: Vec::new(), pending: Vec::new(), failed: Vec::new(), next_id: 0, exit: false, created_any: false, focused: None, suspended: true, active: None, wait: false, carry: false, delivered: 0 }
    }

    pub(super) fn begin_frame(&mut self) {
        self.windows.retain(|w| w.open);
        if self.focused.is_some_and(|f| !self.windows.iter().any(|w| w.id == f)) {
            self.focused = None;
        }
        if self.carry {
            // Events (and input edges) that arrived while a window was being created were
            // never handed out: keep them for this frame.
            self.events.drain(..self.delivered.min(self.events.len()));
            self.carry = false;
        } else {
            self.events.clear();
            for w in &mut self.windows {
                w.input.begin_frame();
            }
        }
        self.delivered = 0;
        let granted: Vec<(WindowId, (u32, u32))> = self.windows.iter().filter_map(|w| w.granted.take().map(|s| (w.id, s))).collect();
        for (id, (width, height)) in granted {
            let Some(w) = self.windows.iter_mut().find(|w| w.id == id) else { continue };
            if w.size == (width, height) {
                // Already the window's size (its Resized came first): nothing to report.
                continue;
            }
            w.size = (width, height);
            w.echo = Some((width, height));
            if let Some(sc) = &w.swapchain {
                sc.set_size(width, height);
            }
            self.emit(Event::new(EventKind::RESIZED, id).at(width as f32, height as f32));
        }
    }

    /// False once exit() was called, or once windows were created and none is open.
    pub(super) fn running(&self) -> bool {
        !self.exit && (!self.created_any || self.windows.iter().any(|w| w.open))
    }

    fn emit(&mut self, e: Event) {
        if let Some(w) = self.windows.iter_mut().find(|w| w.id == e.window) {
            w.input.apply(&e);
        }
        self.events.push(e);
    }

    pub(super) fn create_pending(&mut self, el: &ActiveEventLoop) {
        if self.suspended {
            return;
        }
        for (id, device, desc) in std::mem::take(&mut self.pending) {
            let attrs = winit::window::Window::default_attributes()
                .with_title(desc.title.clone())
                .with_inner_size(PhysicalSize::new(desc.width, desc.height))
                .with_resizable(desc.resizable)
                .with_visible(desc.visible)
                .with_theme(desc.theme);
            let theme = desc.theme;
            let window = el.create_window(attrs).map_err(|e| Error::Backend(format!("window: {e}"))).and_then(|w| Window::new(id, w, device, desc));
            match window {
                Ok(w) => {
                    if theme.is_some() {
                        w.set_theme(theme);
                    }
                    self.windows.push(w);
                    self.created_any = true;
                }
                Err(e) => self.failed.push((id, e)),
            }
        }
    }

    pub(super) fn take_failure(&mut self, id: WindowId) -> Result<()> {
        match self.failed.iter().position(|f| f.0 == id) {
            Some(i) => Err(self.failed.remove(i).1),
            None => Ok(()),
        }
    }
}

fn scancode(key: &PhysicalKey) -> u32 {
    #[cfg(not(target_os = "android"))]
    {
        use winit::platform::scancode::PhysicalKeyExtScancode;
        key.to_scancode().unwrap_or(0)
    }
    #[cfg(target_os = "android")]
    {
        let _ = key;
        0
    }
}

impl ApplicationHandler for State {
    fn new_events(&mut self, el: &ActiveEventLoop, _cause: StartCause) {
        el.set_control_flow(if self.wait { ControlFlow::Wait } else { ControlFlow::Poll });
    }

    fn resumed(&mut self, el: &ActiveEventLoop) {
        let was_suspended = self.suspended;
        self.suspended = false;
        for w in self.windows.iter_mut().filter(|w| w.open && w.swapchain.is_none()) {
            if let Err(e) = w.rebuild_swapchain() {
                self.failed.push((w.id, e));
            }
        }
        self.create_pending(el);
        if was_suspended {
            self.emit(Event::new(EventKind::RESUMED, WindowId(0)));
        }
    }

    fn suspended(&mut self, _el: &ActiveEventLoop) {
        self.suspended = true;
        for w in &mut self.windows {
            w.swapchain = None;
        }
        self.emit(Event::new(EventKind::SUSPENDED, WindowId(0)));
    }

    fn window_event(&mut self, _el: &ActiveEventLoop, wid: winit::window::WindowId, event: WindowEvent) {
        let Some(i) = self.windows.iter().position(|w| w.window.id() == wid) else { return };
        let id = self.windows[i].id;
        let ev = |kind| Event::new(kind, id);
        match event {
            WindowEvent::Resized(s) => {
                if self.windows[i].echo.take() == Some((s.width, s.height)) && self.windows[i].size == (s.width, s.height) {
                    // The size begin_frame reported as granted.
                    return;
                }
                self.windows[i].size = (s.width, s.height);
                if let Some(sc) = &self.windows[i].swapchain {
                    sc.set_size(s.width, s.height);
                }
                self.emit(ev(EventKind::RESIZED).at(s.width as f32, s.height as f32));
            }
            WindowEvent::CloseRequested => {
                self.emit(ev(EventKind::CLOSE_REQUESTED));
                if self.windows[i].desc.close_on_request {
                    self.windows[i].open = false;
                }
            }
            WindowEvent::Focused(gained) => {
                if gained {
                    self.focused = Some(id);
                } else if self.focused == Some(id) {
                    self.focused = None;
                }
                self.emit(ev(EventKind::FOCUSED).flags(gained as u32));
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let key = match event.physical_key {
                    PhysicalKey::Code(c) => keys::from_winit(c),
                    PhysicalKey::Unidentified(_) => Key::UNKNOWN,
                };
                let pressed = event.state == ElementState::Pressed;
                self.emit(ev(EventKind::KEY).flags(pressed as u32 | (event.repeat as u32) << 1).code(key.0, scancode(&event.physical_key)));
                if pressed {
                    if let Some(text) = &event.text {
                        for ch in text.chars().filter(|c| !c.is_control()) {
                            self.emit(ev(EventKind::TEXT).code(ch as u32, 0));
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => self.emit(ev(EventKind::MOUSE_MOVE).at(position.x as f32, position.y as f32)),
            WindowEvent::CursorLeft { .. } => self.emit(ev(EventKind::MOUSE_LEFT)),
            WindowEvent::MouseInput { state, button, .. } => {
                let (x, y) = self.windows[i].input.mouse_position().unwrap_or((0.0, 0.0));
                self.emit(ev(EventKind::MOUSE_BUTTON).flags((state == ElementState::Pressed) as u32).code(keys::button_from_winit(button).0, 0).at(x, y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x * 20.0, y * 20.0),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32, p.y as f32),
                };
                self.emit(ev(EventKind::WHEEL).at(x, y));
            }
            WindowEvent::Touch(t) => {
                use winit::event::TouchPhase as P;
                let phase = match t.phase {
                    P::Started => TouchPhase::STARTED,
                    P::Moved => TouchPhase::MOVED,
                    P::Ended => TouchPhase::ENDED,
                    P::Cancelled => TouchPhase::CANCELLED,
                };
                self.emit(ev(EventKind::TOUCH).code(t.id as u32, phase.0).at(t.location.x as f32, t.location.y as f32));
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.windows[i].scale = scale_factor;
                self.emit(ev(EventKind::SCALE_FACTOR).at(scale_factor as f32, 0.0));
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _device: DeviceId, event: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta }, Some(id)) = (event, self.focused) {
            self.emit(Event::new(EventKind::MOUSE_DELTA, id).at(delta.0 as f32, delta.1 as f32));
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        self.create_pending(el);
    }

    fn user_event(&mut self, _el: &ActiveEventLoop, _event: ()) {
        // A `Waker`: one WAKE per frame, however many wakes came.
        if !self.events.iter().any(|e| e.kind == EventKind::WAKE) {
            self.emit(Event::new(EventKind::WAKE, WindowId(0)));
        }
    }
}

/// Wakes an [`App`]'s loop from any thread ([`App::waker`]): a blocked [`App::wait`] returns,
/// [`App::run`] runs a frame, and either reports a [`EventKind::WAKE`] event (window 0).
/// Cloneable, `Send` and `Sync`.
#[derive(Clone)]
pub struct Waker(Arc<Mutex<EventLoopProxy<()>>>);

impl Waker {
    /// Wake the loop. False once the App is gone (its event loop closed).
    pub fn wake(&self) -> bool {
        let sent = self.0.lock().unwrap_or_else(|e| e.into_inner()).send_event(()).is_ok();
        // winit's macOS proxy signals a run loop source, which a loop blocked in
        // `nextEventMatchingMask` only notices at its next event (seen: 32 s): an
        // application-defined event ends that wait now.
        #[cfg(target_os = "macos")]
        if sent {
            post_wake_event();
        }
        sent
    }
}

/// Post an empty `NSEventTypeApplicationDefined` event to the application (any thread).
#[cfg(target_os = "macos")]
fn post_wake_event() {
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    use objc2::{Encode, Encoding, msg_send};
    #[repr(C)]
    struct Point(f64, f64);
    unsafe impl Encode for Point {
        const ENCODING: Encoding = Encoding::Struct("CGPoint", &[f64::ENCODING, f64::ENCODING]);
    }
    objc2::rc::autoreleasepool(|_| unsafe {
        let (Some(app_class), Some(event_class)) = (AnyClass::get(c"NSApplication"), AnyClass::get(c"NSEvent")) else { return };
        let app: *mut AnyObject = msg_send![app_class, sharedApplication];
        const APPLICATION_DEFINED: usize = 15;
        let event: *mut AnyObject = msg_send![
            event_class,
            otherEventWithType: APPLICATION_DEFINED,
            location: Point(0.0, 0.0),
            modifierFlags: 0usize,
            timestamp: 0.0f64,
            windowNumber: 0isize,
            context: std::ptr::null_mut::<AnyObject>(),
            subtype: 0i16,
            data1: 0isize,
            data2: 0isize
        ];
        if !app.is_null() && !event.is_null() {
            let _: () = msg_send![app, postEvent: event, atStart: Bool::NO];
        }
    });
}

impl std::fmt::Debug for Waker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Waker")
    }
}

/// The event loop and every window. One per process (a winit rule); `!Send`.
pub struct App {
    // Declared first: windows and swapchains drop before the event loop and display.
    pub(super) state: State,
    event_loop: Option<EventLoop<()>>,
    waker: Waker,
    /// Opened on first use; kept, so text set here stays served (X11) while the App lives.
    #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
    clipboard: Option<arboard::Clipboard>,
}

impl App {
    /// Desktop (Windows, macOS, Linux X11/Wayland). On macOS only on the main thread.
    #[cfg(not(target_os = "android"))]
    pub fn new() -> Result<App> {
        #[cfg(target_os = "macos")]
        if objc2::MainThreadMarker::new().is_none() {
            return Err(Error::Unsupported("on macOS the App must be created on the main thread".into()));
        }
        let mut builder = EventLoop::builder();
        #[cfg(windows)]
        {
            use winit::platform::windows::EventLoopBuilderExtWindows;
            builder.with_any_thread(true);
        }
        #[cfg(all(unix, not(target_vendor = "apple")))]
        {
            use winit::platform::x11::EventLoopBuilderExtX11;
            builder.with_any_thread(true);
        }
        Self::build(&mut builder)
    }

    pub(super) fn build(builder: &mut EventLoopBuilder<()>) -> Result<App> {
        let event_loop = builder.build().map_err(|e| match e {
            winit::error::EventLoopError::RecreationAttempt => Error::Unsupported("only one App per process (winit allows one event loop)".into()),
            e => Error::Backend(format!("event loop: {e}")),
        })?;
        let waker = Waker(Arc::new(Mutex::new(event_loop.create_proxy())));
        Ok(App {
            state: State::new(),
            event_loop: Some(event_loop),
            waker,
            #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
            clipboard: None,
        })
    }

    /// Android: the `AndroidApp` the android-activity entry point receives.
    #[cfg(target_os = "android")]
    pub fn new_android(app: winit::platform::android::activity::AndroidApp) -> Result<App> {
        use winit::platform::android::EventLoopBuilderExtAndroid;
        let mut builder = EventLoop::builder();
        builder.with_android_app(app);
        Self::build(&mut builder)
    }

    /// Every platform. Calls `frame` once per frame, after the frame's events are collected
    /// (polling continuously; while suspended, Android, the loop blocks between events and
    /// `frame` is called once per wake-up), until `exit` is called or the windows that were created are all
    /// closed; then returns (where winit never returns, neither does this).
    ///
    /// Frames keep coming while the system holds the loop in a window's modal move or resize
    /// (Windows, dragging the title bar or a border; macOS, live resize), unlike `poll` and
    /// `wait`, which only return when it ends.
    pub fn run(mut self, frame: impl FnMut(&mut App) -> Result<()> + 'static) -> Result<()> {
        let event_loop = self.event_loop.take().ok_or_else(|| Error::Value("the App is already running".into()))?;
        // Drops what an earlier poll/wait already handed out; events gathered by create_window
        // calls since stay visible to the first frame.
        self.state.begin_frame();
        let mut runner = Runner { app: self, frame: Box::new(frame), result: Ok(()), last_frame: Instant::now() };
        event_loop.run_app(&mut runner).map_err(|e| Error::Backend(format!("event loop: {e}")))?;
        runner.result
    }

    /// Create a window and its swapchain on `device`. With poll/wait it returns once the
    /// window exists; inside `run`'s frame it is created at once (on Android, at the next
    /// resume when suspended).
    pub fn create_window(&mut self, device: &Device, desc: &WindowDesc) -> Result<WindowId> {
        if desc.width == 0 || desc.height == 0 || desc.num_buffers == 0 {
            return Err(Error::Value("window width, height and num_buffers must be non zero".into()));
        }
        self.state.next_id += 1;
        let id = WindowId(self.state.next_id);
        self.state.pending.push((id, device.clone(), desc.clone()));
        if let Some(el) = self.state.active {
            // SAFETY: `active` is set by the Runner only around the frame closure, inside
            // `about_to_wait`, whose `&ActiveEventLoop` outlives that call; it is reset to None
            // right after, and this runs on the event loop thread (App is !Send), within the closure.
            self.state.create_pending(unsafe { &*el });
            self.state.take_failure(id)?;
            return Ok(id);
        }
        self.pump_until_created(id)
    }

    #[cfg(not(target_os = "android"))]
    fn pump_until_created(&mut self, id: WindowId) -> Result<WindowId> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            self.state.carry = true;
            self.pump(Some(Duration::from_millis(1)))?;
            self.state.take_failure(id)?;
            if self.state.windows.iter().any(|w| w.id == id) {
                return Ok(id);
            }
            if self.state.exit {
                self.state.pending.retain(|p| p.0 != id);
                return Err(Error::Value("the App exited before the window was created".into()));
            }
            if Instant::now() > deadline {
                self.state.pending.retain(|p| p.0 != id);
                return Err(Error::Backend("the window system did not create the window within 10 s".into()));
            }
        }
    }

    /// On Android the window is created when `run` resumes.
    #[cfg(target_os = "android")]
    fn pump_until_created(&mut self, id: WindowId) -> Result<WindowId> {
        Ok(id)
    }

    #[cfg(not(target_os = "android"))]
    fn pump(&mut self, timeout: Option<Duration>) -> Result<()> {
        use winit::platform::pump_events::{EventLoopExtPumpEvents, PumpStatus};
        let event_loop = self.event_loop.as_mut().ok_or_else(|| Error::Value("the App is running (run)".into()))?;
        if let PumpStatus::Exit(_) = event_loop.pump_app_events(timeout, &mut self.state) {
            self.state.exit = true;
        }
        Ok(())
    }

    #[cfg(not(target_os = "android"))]
    fn step(&mut self, timeout: Option<Duration>, wait: bool) -> Result<bool> {
        self.state.begin_frame();
        self.state.wait = wait;
        let pumped = self.pump(timeout);
        self.state.wait = false;
        pumped?;
        self.state.delivered = self.state.events.len();
        if let Some((_, e)) = self.state.failed.pop() {
            return Err(e);
        }
        Ok(self.state.running())
    }

    /// Desktop. Start a frame: forget the previous frame's events and edges, then handle
    /// everything pending without blocking. False once the App is done (see `exit`).
    #[cfg(not(target_os = "android"))]
    pub fn poll(&mut self) -> Result<bool> {
        self.step(Some(Duration::ZERO), false)
    }

    /// As `poll`, but sleeps until an event arrives or `timeout` passes.
    #[cfg(not(target_os = "android"))]
    pub fn wait(&mut self, timeout: Option<Duration>) -> Result<bool> {
        self.step(timeout, true)
    }

    /// A handle another thread can wake this loop with (instead of `wait` polling on a
    /// timeout): [`Waker::wake`] makes a blocked `wait` return and reports [`EventKind::WAKE`].
    pub fn waker(&self) -> Waker {
        self.waker.clone()
    }

    #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
    fn clipboard(&mut self) -> Result<&mut arboard::Clipboard> {
        if self.clipboard.is_none() {
            self.clipboard = Some(arboard::Clipboard::new().map_err(|e| Error::Unsupported(format!("clipboard: {e}")))?);
        }
        Ok(self.clipboard.as_mut().unwrap())
    }

    /// The system clipboard's text: `None` when it holds no text (empty, or an image).
    /// Windows, macOS, Linux X11 and Wayland (through the compositor's data-control protocol
    /// where it has one, otherwise through Xwayland). Not on Android and iOS.
    #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
    pub fn clipboard_text(&mut self) -> Result<Option<String>> {
        match self.clipboard()?.get_text() {
            Ok(t) => Ok(Some(t)),
            Err(arboard::Error::ContentNotAvailable) => Ok(None),
            Err(e) => Err(Error::Backend(format!("clipboard: {e}"))),
        }
    }

    /// Put `text` on the system clipboard. On X11 the App serves it until another program
    /// takes the clipboard (when the App goes, a clipboard manager keeps it where one runs).
    #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
    pub fn set_clipboard_text(&mut self, text: &str) -> Result<()> {
        self.clipboard()?.set_text(text).map_err(|e| Error::Backend(format!("clipboard: {e}")))
    }

    /// Every event of the current frame, every window, in arrival order.
    pub fn events(&self) -> &[Event] {
        &self.state.events
    }
    /// End the loop: the next poll/wait returns false, `run` returns.
    pub fn exit(&mut self) {
        self.state.exit = true;
    }
    pub fn window(&self, id: WindowId) -> Option<&Window> {
        self.state.windows.iter().find(|w| w.id == id)
    }
    pub fn window_mut(&mut self, id: WindowId) -> Option<&mut Window> {
        self.state.windows.iter_mut().find(|w| w.id == id)
    }
    /// Open windows, in creation order.
    pub fn windows(&self) -> impl Iterator<Item = &Window> {
        self.state.windows.iter().filter(|w| w.open)
    }
}

struct Runner {
    app: App,
    frame: Box<dyn FnMut(&mut App) -> Result<()>>,
    result: Result<()>,
    /// When the last frame ended.
    last_frame: Instant,
}

/// A redraw this long after the last frame ended means the loop stopped reaching
/// `about_to_wait`: a modal move or resize is running, and the frame is drawn from the redraw.
const STALLED: Duration = Duration::from_millis(2);

impl Runner {
    /// Poll while running; block between events while suspended (nothing to render to).
    fn set_flow(&self, el: &ActiveEventLoop) {
        el.set_control_flow(if self.app.state.suspended { ControlFlow::Wait } else { ControlFlow::Poll });
    }

    /// One frame: the callback, then errors, exit and the next frame's start.
    fn frame(&mut self, el: &ActiveEventLoop) {
        // `el` is borrowed for this whole call, so the pointer is valid until reset below.
        self.app.state.active = Some(el as *const ActiveEventLoop);
        let r = (self.frame)(&mut self.app);
        self.app.state.active = None;
        self.last_frame = Instant::now();
        let r = r.and_then(|_| match self.app.state.failed.pop() {
            Some((_, e)) => Err(e),
            None => Ok(()),
        });
        if let Err(e) = r {
            self.result = Err(e);
            el.exit();
            return;
        }
        if !self.app.state.running() {
            el.exit();
            return;
        }
        // Everything the frame saw is forgotten; windows created inside it raised no events
        // (winit delivers them later), so nothing unseen is dropped.
        self.app.state.begin_frame();
    }

    /// Keep a redraw pending on every window: a modal loop only delivers redraws, so one must be
    /// waiting when it starts, and each one asks for the next.
    fn request_redraws(&self) {
        for w in self.app.state.windows.iter().filter(|w| w.open) {
            w.window.request_redraw();
        }
    }
}

impl ApplicationHandler for Runner {
    fn new_events(&mut self, el: &ActiveEventLoop, cause: StartCause) {
        self.app.state.new_events(el, cause);
        self.set_flow(el);
    }
    fn resumed(&mut self, el: &ActiveEventLoop) {
        self.app.state.resumed(el);
        self.set_flow(el);
    }
    fn suspended(&mut self, el: &ActiveEventLoop) {
        self.app.state.suspended(el);
        self.set_flow(el);
    }
    fn window_event(&mut self, el: &ActiveEventLoop, id: winit::window::WindowId, event: WindowEvent) {
        let redraw = matches!(event, WindowEvent::RedrawRequested);
        self.app.state.window_event(el, id, event);
        if !redraw || el.exiting() || self.app.state.suspended {
            return;
        }
        // In the normal loop a redraw comes right after a frame (about_to_wait) and is only
        // re-armed; a late one means the system is running a modal loop: draw from here.
        if self.last_frame.elapsed() >= STALLED {
            self.app.state.about_to_wait(el);
            self.frame(el);
        }
        if !el.exiting() {
            if let Some(w) = self.app.state.windows.iter().find(|w| w.open && w.window.id() == id) {
                w.window.request_redraw();
            }
        }
    }
    fn device_event(&mut self, el: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        self.app.state.device_event(el, id, event);
    }
    fn user_event(&mut self, el: &ActiveEventLoop, event: ()) {
        self.app.state.user_event(el, event);
    }
    fn exiting(&mut self, _el: &ActiveEventLoop) {
        // `run_app` consumes the loop, which then drops before the runner: release the windows
        // and their swapchains while it is still alive.
        self.app.state.windows.clear();
    }
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        // After `el.exit()` winit still runs the current iteration to its end: no further frame.
        if el.exiting() {
            return;
        }
        self.app.state.about_to_wait(el);
        self.frame(el);
        if !el.exiting() && !self.app.state.suspended {
            self.request_redraws();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(code: u32) -> Event {
        Event::new(EventKind::KEY, WindowId(0)).code(code, 0)
    }

    #[test]
    fn wakers_cross_threads() {
        fn send_sync<T: Send + Sync + Clone>() {}
        send_sync::<Waker>();
    }

    #[test]
    fn carried_events_survive_the_next_frame() {
        let mut s = State::new();
        s.events.extend([ev(1), ev(2)]);
        s.delivered = 2;
        s.events.push(ev(3)); // arrived while a window was being created
        s.carry = true;
        s.begin_frame();
        assert_eq!(s.events.iter().map(|e| e.code).collect::<Vec<_>>(), [3]);
        assert!(!s.carry);
        s.begin_frame();
        assert!(s.events.is_empty());
    }

    #[test]
    fn carry_before_the_first_frame_keeps_everything() {
        let mut s = State::new();
        s.events.extend([ev(1), ev(2)]);
        s.carry = true;
        s.begin_frame();
        assert_eq!(s.events.len(), 2);
    }
}
