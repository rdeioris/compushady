//! DXGI flip-model swapchain (port of the legacy `d3d12_Swapchain`): `present` copies a texture
//! into the current back buffer and presents it. The swapchain follows the window's client size.

use std::sync::{Arc, Mutex};

use raw_window_handle::RawWindowHandle;
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows::core::Interface;

use super::resource::{D3d12Resource, transition, weak};
use super::{Logical, dxgi_format, hr};
use crate::backend::{ResourceImpl, SwapchainImpl};
use crate::types::SwapchainDesc;
use crate::{Error, Format, Result};

struct State {
    backbuffers: Vec<ID3D12Resource>,
    width: u32,
    height: u32,
}

pub struct D3d12Swapchain {
    logical: Arc<Logical>,
    swapchain: IDXGISwapChain3,
    hwnd: HWND,
    format: DXGI_FORMAT,
    state: Mutex<State>,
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

impl D3d12Swapchain {
    pub fn new(logical: Arc<Logical>, window: RawWindowHandle, desc: &SwapchainDesc) -> Result<Self> {
        let RawWindowHandle::Win32(handle) = window else {
            return Err(Error::Unsupported("the d3d12 backend presents only to Win32 windows".into()));
        };
        let hwnd = HWND(handle.hwnd.get() as *mut _);
        dxgi_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let format = buffer_format(desc.format)
            .ok_or_else(|| Error::Value(format!("{:?} cannot be used for a D3D12 swapchain", desc.format.name().unwrap_or("format"))))?;
        let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.map_err(hr("unable to create IDXGIFactory2"))?;
        let (width, height) = if desc.width > 0 && desc.height > 0 { (desc.width, desc.height) } else { client_size(hwnd).unwrap_or((1, 1)) };
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: format,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: desc.num_buffers.clamp(2, 16),
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: 0,
        };
        let swapchain: IDXGISwapChain1 =
            unsafe { factory.CreateSwapChainForHwnd(&logical.main().queue, hwnd, &sc_desc, None, None) }.map_err(hr("unable to create Swapchain"))?;
        let swapchain: IDXGISwapChain3 = swapchain.cast().map_err(hr("IDXGISwapChain3 not available"))?;
        if format == DXGI_FORMAT_R10G10B10A2_UNORM {
            // HDR10, as the legacy backend did.
            unsafe { swapchain.SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) }.map_err(hr("unable to set ColorSpace on Swapchain"))?;
        }
        let sc = Self { logical, swapchain, hwnd, format, state: Mutex::new(State { backbuffers: Vec::new(), width, height }) };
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

    /// Follow the window's client area (the Vulkan swapchain does the same).
    fn resize_if_needed(&self, state: &mut State) -> Result<()> {
        let Some((w, h)) = client_size(self.hwnd) else { return Ok(()) };
        if (w, h) == (state.width, state.height) {
            return Ok(());
        }
        self.logical.flush()?;
        state.backbuffers.clear();
        unsafe { self.swapchain.ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(0)) }.map_err(hr("unable to resize Swapchain"))?;
        self.fetch_buffers(state)
    }
}

impl SwapchainImpl for D3d12Swapchain {
    fn size(&self) -> (u32, u32) {
        let mut state = self.state.lock().unwrap();
        let _ = self.resize_if_needed(&mut state);
        (state.width, state.height)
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
        unsafe { self.swapchain.Present(1, DXGI_PRESENT(0)) }.ok().map_err(|e| self.logical.or_lost(hr("unable to Present() Swapchain")(e)))
    }
}

impl Drop for D3d12Swapchain {
    fn drop(&mut self) {
        let _ = self.logical.flush();
    }
}
