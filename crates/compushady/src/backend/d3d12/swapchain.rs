//! DXGI flip-model swapchain (port of the legacy `d3d12_Swapchain`): `present` copies a texture
//! into the current back buffer and presents it; `acquire` gives the back buffer itself, which
//! `present_acquired` presents. The swapchain follows the window's client size.

use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use raw_window_handle::RawWindowHandle;
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, RECT, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::WaitForSingleObjectEx;
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows::core::Interface;

use super::resource::{D3d12Resource, transition, weak};
use super::{Logical, dxgi_format, hr};
use crate::backend::{AcquiredImage, ResourceImpl, SwapchainImpl, dxgi_display, unlisted_mode, unlisted_pair};
use crate::types::{ColorSpace, DisplayInfo, HdrMetadata, PresentMode, SwapchainDesc};
use crate::{Error, Format, Result};

struct State {
    backbuffers: Vec<ID3D12Resource>,
    width: u32,
    height: u32,
    /// The textures `acquire` gave for the buffers, while someone holds them: ResizeBuffers
    /// needs every reference to the buffers released.
    textures: Vec<Weak<D3d12Resource>>,
    /// Counts the rebuilds of the buffers.
    generation: u64,
}

pub struct D3d12Swapchain {
    logical: Arc<Logical>,
    swapchain: IDXGISwapChain3,
    hwnd: HWND,
    format: DXGI_FORMAT,
    /// The format asked for (the buffers of an `_SRGB` one are UNORM).
    wanted: Format,
    color_space: ColorSpace,
    present_mode: PresentMode,
    /// The frame latency waitable object (`SwapchainDesc::frame_latency`): a semaphore the
    /// display releases once per frame it shows.
    pacing: Option<(HANDLE, Mutex<Turns>)>,
    state: Mutex<State>,
}

/// Who took the turns the waitable object gives.
#[derive(Default)]
struct Turns {
    /// The next frame has its turn: `wait_frame` returned true since the last present.
    taken: bool,
    /// `wait_frame` returned false since the last present.
    timed_out: bool,
    /// Frames presented without a turn: that many to take before one is the next frame's.
    owed: u32,
}

impl Turns {
    /// The next frame's turn, `take` waiting for one at most the time it is given.
    fn wait(&mut self, timeout: Duration, mut take: impl FnMut(Duration) -> Result<bool>) -> Result<bool> {
        let start = Instant::now();
        while !self.taken {
            if !take(timeout.saturating_sub(start.elapsed()))? {
                self.timed_out = true;
                return Ok(false);
            }
            match self.owed {
                0 => self.taken = true,
                _ => self.owed -= 1,
            }
        }
        Ok(true)
    }

    /// Before a frame is presented (after it, a turn could be the one it gives back itself).
    fn present(&mut self, mut take: impl FnMut(Duration) -> Result<bool>) -> Result<()> {
        let late = std::mem::take(&mut self.timed_out);
        if !std::mem::take(&mut self.taken) && !take(Duration::ZERO)? {
            // A wait in vain: the turn was lost (a rebuild of the buffers can), and this frame
            // brings it back.
            self.owed = if late { 0 } else { self.owed + 1 };
        }
        Ok(())
    }
}

/// Wait for a turn of `handle`.
fn take_turn(handle: HANDLE, timeout: Duration) -> Result<bool> {
    // INFINITE is u32::MAX: the longest finite wait is one less. Rounded up to a millisecond.
    let ms = timeout.as_nanos().div_ceil(1_000_000).min(u32::MAX as u128 - 1) as u32;
    match unsafe { WaitForSingleObjectEx(handle, ms, false) } {
        WAIT_OBJECT_0 => Ok(true),
        WAIT_TIMEOUT => Ok(false),
        _ => Err(hr("unable to wait for the Swapchain")(windows::core::Error::from_thread())),
    }
}

/// The flags of the swapchain, at creation and at each resize (they must be the same).
fn flags(desc_mode: PresentMode, paced: bool) -> DXGI_SWAP_CHAIN_FLAG {
    let mut flags = 0;
    if desc_mode == PresentMode::Immediate {
        flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
    }
    if paced {
        flags |= DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
    }
    DXGI_SWAP_CHAIN_FLAG(flags)
}

unsafe impl Send for D3d12Swapchain {}
unsafe impl Sync for D3d12Swapchain {}

/// Flip-model swapchains only take these formats; sRGB variants use their UNORM buffer
/// (copies between the two are allowed since they share the typeless family).
fn buffer_format(f: Format) -> Option<DXGI_FORMAT> {
    Some(match f {
        Format::B8G8R8A8_UNORM | Format::B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        Format::R8G8B8A8_UNORM | Format::R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R10G10B10A2_UNORM => DXGI_FORMAT_R10G10B10A2_UNORM,
        Format::R16G16B16A16_FLOAT => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// Formats CopyTextureRegion accepts as a pair (same typeless family).
fn copy_compatible(a: DXGI_FORMAT, b: DXGI_FORMAT) -> bool {
    let family = |f: DXGI_FORMAT| match f {
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 1,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_UINT | DXGI_FORMAT_R8G8B8A8_SNORM | DXGI_FORMAT_R8G8B8A8_SINT => 2,
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_UINT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_UNORM | DXGI_FORMAT_R16G16B16A16_UINT | DXGI_FORMAT_R16G16B16A16_SNORM | DXGI_FORMAT_R16G16B16A16_SINT => 4,
        other => 100 + other.0,
    };
    family(a) == family(b)
}

fn client_size(hwnd: HWND) -> Option<(u32, u32)> {
    let mut rect = RECT::default();
    unsafe { GetClientRect(hwnd, &mut rect) }.ok()?;
    Some(((rect.right - rect.left).max(1) as u32, (rect.bottom - rect.top).max(1) as u32))
}

fn dxgi_color_space(space: ColorSpace) -> DXGI_COLOR_SPACE_TYPE {
    match space {
        ColorSpace::Srgb => DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
        ColorSpace::ScRgbLinear => DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
        ColorSpace::Hdr10Pq => DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
    }
}

fn win32(window: RawWindowHandle) -> Result<HWND> {
    match window {
        RawWindowHandle::Win32(handle) => Ok(HWND(handle.hwnd.get() as *mut _)),
        _ => Err(Error::Unsupported("the d3d12 backend presents only to Win32 windows".into())),
    }
}

/// The SDR formats always; the HDR pairs while the window's display is in HDR mode.
pub fn surface_formats(window: RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
    let hwnd = win32(window)?;
    let mut pairs: Vec<(Format, ColorSpace)> =
        [Format::B8G8R8A8_UNORM, Format::B8G8R8A8_UNORM_SRGB, Format::R8G8B8A8_UNORM, Format::R8G8B8A8_UNORM_SRGB, Format::R10G10B10A2_UNORM].into_iter().map(|f| (f, ColorSpace::Srgb)).collect();
    if dxgi_display::display_info(hwnd.0 as isize).hdr {
        pairs.push((Format::R16G16B16A16_FLOAT, ColorSpace::ScRgbLinear));
        pairs.push((Format::R10G10B10A2_UNORM, ColorSpace::Hdr10Pq));
    }
    Ok(pairs)
}

/// DXGI lets a windowed flip-model swapchain tear (Windows 10 1607 and later, where the
/// hardware can).
fn tearing(factory: &IDXGIFactory2) -> bool {
    let mut allowed = windows::core::BOOL::default();
    factory
        .cast::<IDXGIFactory5>()
        .and_then(|f| unsafe { f.CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &mut allowed as *mut _ as *mut _, size_of::<windows::core::BOOL>() as u32) })
        .is_ok()
        && allowed.as_bool()
}

fn factory() -> Result<IDXGIFactory2> {
    unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.map_err(hr("unable to create IDXGIFactory2"))
}

/// A flip-model swapchain presented with sync interval 0 never waits and the compositor shows
/// the newest frame at each refresh (mailbox); with the tearing flag, where DXGI has it, the
/// frame is shown at once (immediate).
pub fn surface_present_modes(window: RawWindowHandle) -> Result<Vec<PresentMode>> {
    win32(window)?;
    let mut modes = vec![PresentMode::Vsync];
    if tearing(&factory()?) {
        modes.push(PresentMode::Immediate);
    }
    modes.push(PresentMode::Mailbox);
    Ok(modes)
}

impl D3d12Swapchain {
    pub fn new(logical: Arc<Logical>, window: RawWindowHandle, desc: &SwapchainDesc) -> Result<Self> {
        let hwnd = win32(window)?;
        if let Some(space) = desc.color_space {
            if !surface_formats(window)?.contains(&(desc.format, space)) {
                return Err(unlisted_pair(desc.format, space));
            }
        }
        dxgi_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let format = buffer_format(desc.format)
            .ok_or_else(|| Error::Value(format!("{:?} cannot be used for a D3D12 swapchain", desc.format.name().unwrap_or("format"))))?;
        let factory = factory()?;
        if desc.present_mode == PresentMode::Immediate && !tearing(&factory) {
            return Err(unlisted_mode(desc.present_mode));
        }
        let (width, height) = if desc.width > 0 && desc.height > 0 { (desc.width, desc.height) } else { client_size(hwnd).unwrap_or((1, 1)) };
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: format,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            // Shader input too: an acquired buffer can be read by shaders (and copied, as any).
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT | DXGI_USAGE_SHADER_INPUT,
            BufferCount: desc.num_buffers.clamp(2, 16),
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: flags(desc.present_mode, desc.frame_latency.is_some()).0 as u32,
        };
        let swapchain: IDXGISwapChain1 =
            unsafe { factory.CreateSwapChainForHwnd(&logical.main().queue, hwnd, &sc_desc, None, None) }.map_err(hr("unable to create Swapchain"))?;
        let swapchain: IDXGISwapChain3 = swapchain.cast().map_err(hr("IDXGISwapChain3 not available"))?;
        let presents = |space: ColorSpace| unsafe { swapchain.CheckColorSpaceSupport(dxgi_color_space(space)) }.is_ok_and(|flags| flags & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32 != 0);
        let color_space = match desc.color_space {
            Some(space) if presents(space) => space,
            Some(space) => return Err(unlisted_pair(desc.format, space)),
            // As the legacy backend did, but asking first: HDR10 for 10-bit buffers, and what
            // Windows takes float buffers for.
            None if format == DXGI_FORMAT_R10G10B10A2_UNORM && presents(ColorSpace::Hdr10Pq) => ColorSpace::Hdr10Pq,
            None if format == DXGI_FORMAT_R16G16B16A16_FLOAT && presents(ColorSpace::ScRgbLinear) => ColorSpace::ScRgbLinear,
            None => ColorSpace::Srgb,
        };
        if color_space.is_hdr() {
            unsafe { swapchain.SetColorSpace1(dxgi_color_space(color_space)) }.map_err(hr("unable to set ColorSpace on Swapchain"))?;
        }
        let pacing = match desc.frame_latency {
            Some(n) => {
                unsafe { swapchain.SetMaximumFrameLatency(n) }.map_err(hr("unable to set the Swapchain's frame latency"))?;
                let handle = unsafe { swapchain.GetFrameLatencyWaitableObject() };
                if handle.is_invalid() {
                    return Err(Error::Backend("the Swapchain has no frame latency waitable object".into()));
                }
                Some((handle, Mutex::default()))
            }
            None => None,
        };
        let sc = Self { logical, swapchain, hwnd, format, wanted: desc.format, color_space, present_mode: desc.present_mode, pacing, state: Mutex::new(State { backbuffers: Vec::new(), width, height, textures: Vec::new(), generation: 0 }) };
        {
            let mut state = sc.state.lock().unwrap();
            sc.fetch_buffers(&mut state)?;
        }
        Ok(sc)
    }

    fn fetch_buffers(&self, state: &mut State) -> Result<()> {
        let desc = unsafe { self.swapchain.GetDesc1() }.map_err(hr("unable to get Swapchain description"))?;
        state.backbuffers = (0..desc.BufferCount)
            .map(|i| unsafe { self.swapchain.GetBuffer::<ID3D12Resource>(i) })
            .collect::<windows::core::Result<_>>()
            .map_err(hr("unable to get Swapchain buffer"))?;
        state.width = desc.Width;
        state.height = desc.Height;
        Ok(())
    }

    /// Follow the window's client area (the Vulkan swapchain does the same), once no texture of
    /// `acquire` holds a buffer (until then the buffers keep their size, stretched).
    fn resize_if_needed(&self, state: &mut State) -> Result<()> {
        let Some((w, h)) = client_size(self.hwnd) else { return Ok(()) };
        if (w, h) == (state.width, state.height) {
            return Ok(());
        }
        self.logical.flush()?;
        if state.textures.iter().any(|t| t.strong_count() > 0) {
            return Ok(());
        }
        state.textures.clear();
        state.generation += 1;
        state.backbuffers.clear();
        let flags = flags(self.present_mode, self.pacing.is_some());
        unsafe { self.swapchain.ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, flags) }.map_err(hr("unable to resize Swapchain"))?;
        self.fetch_buffers(state)
    }
}

impl SwapchainImpl for D3d12Swapchain {
    fn format(&self) -> Format {
        self.wanted
    }

    fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    fn present_mode(&self) -> PresentMode {
        self.present_mode
    }

    fn display_info(&self) -> DisplayInfo {
        dxgi_display::display_info(self.hwnd.0 as isize)
    }

    fn set_hdr_metadata(&self, m: &HdrMetadata) -> Result<()> {
        let swapchain: IDXGISwapChain4 = self.swapchain.cast().map_err(hr("IDXGISwapChain4 not available"))?;
        // chromaticities in 1/50000, mastering luminances in 1/10000 nit, light levels in nits
        let xy = |v: [f32; 2]| [(v[0] * 50000.0) as u16, (v[1] * 50000.0) as u16];
        let metadata = DXGI_HDR_METADATA_HDR10 {
            RedPrimary: xy(m.red),
            GreenPrimary: xy(m.green),
            BluePrimary: xy(m.blue),
            WhitePoint: xy(m.white),
            MaxMasteringLuminance: (m.max_mastering_luminance * 10000.0) as u32,
            MinMasteringLuminance: (m.min_mastering_luminance * 10000.0) as u32,
            MaxContentLightLevel: m.max_content_light_level as u16,
            MaxFrameAverageLightLevel: m.max_frame_average_light_level as u16,
        };
        let bytes = unsafe { std::slice::from_raw_parts(&metadata as *const _ as *const u8, size_of::<DXGI_HDR_METADATA_HDR10>()) };
        unsafe { swapchain.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, Some(bytes)) }.map_err(hr("unable to set the HDR metadata of the Swapchain"))
    }

    fn size(&self) -> (u32, u32) {
        let mut state = self.state.lock().unwrap();
        let _ = self.resize_if_needed(&mut state);
        (state.width, state.height)
    }

    fn wait_frame(&self, timeout: Duration) -> Result<bool> {
        let Some((handle, turns)) = &self.pacing else {
            return Err(Error::Value("the swapchain was created without SwapchainDesc::frame_latency".into()));
        };
        turns.lock().unwrap().wait(timeout, |t| take_turn(*handle, t))
    }

    fn out_of_date(&self) -> bool {
        let state = self.state.lock().unwrap();
        client_size(self.hwnd).is_some_and(|size| size != (state.width, state.height))
    }

    fn acquire(&self) -> Result<AcquiredImage> {
        let mut state = self.state.lock().unwrap();
        self.resize_if_needed(&mut state)?;
        let index = unsafe { self.swapchain.GetCurrentBackBufferIndex() } as usize;
        let desc = crate::TextureDesc::d2(state.width, state.height, self.wanted);
        if state.textures.len() < state.backbuffers.len() {
            let n = state.backbuffers.len();
            state.textures.resize(n, Weak::new());
        }
        let image = match state.textures[index].upgrade() {
            Some(t) => t,
            None => {
                let t = Arc::new(D3d12Resource::wrap_backbuffer(self.logical.clone(), state.backbuffers[index].clone(), &desc)?);
                state.textures[index] = Arc::downgrade(&t);
                t
            }
        };
        Ok(AcquiredImage { index: index as u32, generation: state.generation, image, desc })
    }

    fn present_acquired(&self) -> Result<()> {
        // The lists that drew the buffer left it in COMMON, which is PRESENT; Present follows
        // the queue's earlier work.
        let _state = self.state.lock().unwrap();
        self.present_now()
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = texture.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Texture object".into()))?;
        let Some(t) = src.info().texture else { return Err(Error::Value("Expected a Texture object".into())) };
        if !copy_compatible(src.format, self.format) {
            return Err(Error::Value(format!(
                "texture format {} cannot be copied to the swapchain ({}); D3D12 has no format conversion on present",
                t.format.name().unwrap_or("?"),
                match self.format {
                    DXGI_FORMAT_B8G8R8A8_UNORM => "B8G8R8A8_UNORM",
                    DXGI_FORMAT_R8G8B8A8_UNORM => "R8G8B8A8_UNORM",
                    DXGI_FORMAT_R10G10B10A2_UNORM => "R10G10B10A2_UNORM",
                    _ => "R16G16B16A16_FLOAT",
                }
            )));
        }
        let mut state = self.state.lock().unwrap();
        self.resize_if_needed(&mut state)?;
        let index = unsafe { self.swapchain.GetCurrentBackBufferIndex() } as usize;
        let backbuffer = state.backbuffers[index].clone();
        let x = x.min(state.width - 1);
        let y = y.min(state.height - 1);
        let width = t.width.min(state.width - x);
        let height = t.height.min(state.height - y);
        self.logical.submit(|list| unsafe {
            let mut before = vec![transition(&backbuffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)];
            let mut after = vec![transition(&backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)];
            if src.explicit_states {
                before.push(transition(&src.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE));
                after.push(transition(&src.resource, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON));
            }
            list.ResourceBarrier(&before);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: weak(&backbuffer),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: weak(&src.resource),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let region = D3D12_BOX { left: 0, top: 0, front: 0, right: width, bottom: height, back: 1 };
            list.CopyTextureRegion(&to, x, y, 0, &from, Some(&region));
            list.ResourceBarrier(&after);
            Ok(())
        })?;
        self.present_now()
    }
}

impl D3d12Swapchain {
    fn present_now(&self) -> Result<()> {
        let (interval, flags) = match self.present_mode {
            PresentMode::Vsync => (1, DXGI_PRESENT(0)),
            PresentMode::Immediate => (0, DXGI_PRESENT_ALLOW_TEARING),
            PresentMode::Mailbox => (0, DXGI_PRESENT(0)),
        };
        if let Some((handle, turns)) = &self.pacing {
            turns.lock().unwrap().present(|t| take_turn(*handle, t))?;
        }
        unsafe { self.swapchain.Present(interval, flags) }.ok().map_err(|e| self.logical.or_lost(hr("unable to Present() Swapchain")(e)))?;
        #[cfg(test)]
        std::thread::sleep(tests::AFTER_PRESENT.get());
        Ok(())
    }
}

impl Drop for D3d12Swapchain {
    fn drop(&mut self) {
        let _ = self.logical.flush();
        if let Some((handle, _)) = &self.pacing {
            unsafe {
                let _ = CloseHandle(*handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use windows::Win32::UI::WindowsAndMessaging::*;
    use windows::core::w;

    thread_local! {
        /// How long the thread loses the CPU after a present.
        pub static AFTER_PRESENT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    }

    /// A turn that gets lost costs one wait, not every one after it, however late the thread runs
    /// after its presents; and frames presented without a wait leave no turns behind.
    #[test]
    fn turns_are_neither_lost_nor_piled_up() {
        let Ok(device) = crate::Device::best(crate::BackendKind::D3D12) else { return };
        let Ok(hwnd) = (unsafe { CreateWindowExW(WS_EX_NOACTIVATE, w!("STATIC"), None, WS_POPUP | WS_VISIBLE, 0, 0, 64, 64, None, None, None, None) }) else { return };
        let window = RawWindowHandle::Win32(raw_window_handle::Win32WindowHandle::new(std::num::NonZeroIsize::new(hwnd.0 as isize).unwrap()));
        let display = raw_window_handle::RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new());
        let picture = device.create_texture(crate::TextureDesc::d2(64, 64, Format::B8G8R8A8_UNORM)).unwrap();
        for (present_mode, latency, slow) in [(PresentMode::Vsync, 1, 0), (PresentMode::Vsync, 1, 40), (PresentMode::Vsync, 2, 0), (PresentMode::Mailbox, 1, 40), (PresentMode::Mailbox, 2, 0)] {
            let what = format!("{present_mode:?}, latency {latency}, {slow} ms after each present");
            let sc = unsafe { device.create_swapchain(display, window, SwapchainDesc { frame_latency: Some(latency), present_mode, ..Default::default() }) }.unwrap();
            // SAFETY: what the D3D12 backend makes.
            let inner = unsafe { &*(Arc::as_ptr(&sc.inner) as *const D3d12Swapchain) };
            let turns = |ms| (0..16).take_while(|_| unsafe { WaitForSingleObjectEx(inner.pacing.as_ref().unwrap().0, ms, false) } == WAIT_OBJECT_0).count() as u32;
            for _ in 0..20 {
                sc.present(&picture, 0, 0).unwrap();
            }
            assert!(sc.wait_frame(Duration::from_secs(1)).unwrap(), "{what}");
            std::thread::sleep(Duration::from_millis(200));
            let left = turns(0);
            println!("{what}: {left} turns after 20 unpaced frames and one paced");
            assert!(left < latency, "{what}: {left} turns");
            sc.present(&picture, 0, 0).unwrap();
            turns(200);
            // Now there is none, and no frame on its way to give one back.
            AFTER_PRESENT.set(Duration::from_millis(slow));
            let late = (0..10)
                .filter(|_| {
                    let turn = sc.wait_frame(Duration::from_millis(500)).unwrap();
                    sc.present(&picture, 0, 0).unwrap();
                    !turn
                })
                .count();
            AFTER_PRESENT.set(Duration::ZERO);
            println!("{what}: {late} late");
            assert!(late <= latency as usize + 1, "{what}: {late} of 10 waits timed out");
        }
        unsafe { DestroyWindow(hwnd) }.unwrap();
    }
}
