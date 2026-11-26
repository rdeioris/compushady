//! Direct3D 12 backend (windows-rs). Port of the legacy `d3d12.cpp`: one direct queue per
//! device, every operation recorded, submitted and waited for; resources live in COMMON and rely
//! on implicit state promotion/decay between submissions.

mod compute;
mod resource;
mod swapchain;

use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, DeviceImpl, HeapImpl, ResourceImpl, SamplerImpl};
use crate::types::*;
use crate::{Error, Format, Result};

pub(crate) fn hr(prefix: &str) -> impl FnOnce(windows::core::Error) -> Error + '_ {
    move |e| Error::Backend(format!("{prefix}: {e}"))
}

/// compushady formats use DXGI numbering, except R16_UNORM (historically 55).
pub(crate) fn dxgi_format(f: Format) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    f.pixel_size()?;
    let v = if f == Format::R16_UNORM { 56 } else { f.0 as i32 };
    Some(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(v))
}

static DEBUG: OnceLock<bool> = OnceLock::new();

pub fn discover(options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    let debug = *DEBUG.get_or_init(|| {
        if options.debug {
            let mut d: Option<ID3D12Debug> = None;
            if unsafe { D3D12GetDebugInterface(&mut d) }.is_ok() {
                if let Some(d) = d {
                    unsafe { d.EnableDebugLayer() };
                    return true;
                }
            }
        }
        false
    });
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.map_err(hr("unable to create DXGI factory"))?;
    let mut devices: Vec<Arc<dyn DeviceImpl>> = Vec::new();
    let mut i = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(i) } {
        i += 1;
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { continue };
        // Skip adapters that cannot do D3D12 at all.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, std::ptr::null_mut::<Option<ID3D12Device>>()) }.is_err() {
            continue;
        }
        let name_len = desc.Description.iter().position(|c| *c == 0).unwrap_or(desc.Description.len());
        let is_hardware = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0;
        let info = DeviceInfo {
            name: String::from_utf16_lossy(&desc.Description[..name_len]),
            dedicated_video_memory: desc.DedicatedVideoMemory as u64,
            dedicated_system_memory: desc.DedicatedSystemMemory as u64,
            shared_system_memory: desc.SharedSystemMemory as u64,
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            is_hardware,
            is_discrete: is_hardware && desc.DedicatedVideoMemory > 0,
        };
        devices.push(Arc::new(D3d12Device { adapter, info, debug, logical: OnceLock::new() }));
    }
    Ok(devices)
}

pub(crate) struct Logical {
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    event: HANDLE,
    state: Mutex<Submission>,
    pub info_queue: Option<ID3D12InfoQueue>,
    pub cbv_srv_uav_increment: u32,
    pub sampler_increment: u32,
    pub dispatch_signature: ID3D12CommandSignature,
    pub tiled_resources: bool,
    pub bindless: bool,
}

// COM objects are free threaded in D3D12; submissions are serialized by `state`.
unsafe impl Send for Logical {}
unsafe impl Sync for Logical {}

struct Submission {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence_value: u64,
}

impl Logical {
    /// Record with `f`, execute and wait for completion.
    pub fn submit(&self, f: impl FnOnce(&ID3D12GraphicsCommandList) -> Result<()>) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        unsafe {
            s.allocator.Reset().map_err(hr("unable to reset Command Allocator"))?;
            s.list.Reset(&s.allocator, None).map_err(hr("unable to reset Command List"))?;
        }
        let recorded = f(&s.list);
        unsafe { s.list.Close() }.map_err(hr("unable to close Command List"))?;
        recorded?;
        unsafe { self.queue.ExecuteCommandLists(&[Some(s.list.cast().unwrap())]) };
        s.fence_value += 1;
        self.wait_for(s.fence_value)
    }

    /// Signal the fence after the work already queued and wait for it.
    pub fn flush(&self) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        s.fence_value += 1;
        self.wait_for(s.fence_value)
    }

    fn wait_for(&self, value: u64) -> Result<()> {
        unsafe {
            self.queue.Signal(&self.fence, value).map_err(hr("unable to signal Fence"))?;
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, self.event).map_err(hr("unable to wait for Fence"))?;
                WaitForSingleObject(self.event, INFINITE);
            }
        }
        if let Some(reason) = unsafe { self.device.GetDeviceRemovedReason() }.err() {
            return Err(Error::Backend(format!("D3D12 device removed: {reason}")));
        }
        Ok(())
    }
}

impl Drop for Logical {
    fn drop(&mut self) {
        let _ = self.flush();
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

pub struct D3d12Device {
    adapter: IDXGIAdapter1,
    info: DeviceInfo,
    debug: bool,
    logical: OnceLock<std::result::Result<Arc<Logical>, String>>,
}

unsafe impl Send for D3d12Device {}
unsafe impl Sync for D3d12Device {}

impl D3d12Device {
    pub(crate) fn logical(&self) -> Result<Arc<Logical>> {
        self.logical.get_or_init(|| unsafe { self.create_logical() }.map(Arc::new)).clone().map_err(Error::Backend)
    }

    unsafe fn create_logical(&self) -> std::result::Result<Logical, String> {
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&self.adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(|e| format!("Unable to create ID3D12Device: {e}"))?;
            let device = device.ok_or("Unable to create ID3D12Device")?;
            // DIRECT, so swapchains can present from the same queue.
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| format!("Unable to create Command Queue: {e}"))?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("Unable to create Fence: {e}"))?;
            let event = CreateEventW(None, false, false, None).map_err(|e| e.to_string())?;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| format!("Unable to create Command Allocator: {e}"))?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .map_err(|e| format!("Unable to create Command List: {e}"))?;
            list.Close().map_err(|e| e.to_string())?;

            let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
            let signature_desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: std::mem::size_of::<D3D12_DISPATCH_ARGUMENTS>() as u32,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut dispatch_signature: Option<ID3D12CommandSignature> = None;
            device.CreateCommandSignature(&signature_desc, None, &mut dispatch_signature).map_err(|e| format!("Unable to create Command Signature: {e}"))?;

            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            let _ = device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut options as *mut _ as *mut _,
                std::mem::size_of_val(&options) as u32,
            );
            let mut shader_model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            let sm66 = device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut shader_model as *mut _ as *mut _, std::mem::size_of_val(&shader_model) as u32)
                .is_ok()
                && shader_model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            let info_queue = if self.debug { device.cast::<ID3D12InfoQueue>().ok() } else { None };
            Ok(Logical {
                cbv_srv_uav_increment: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                sampler_increment: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
                tiled_resources: options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_1.0,
                bindless: sm66 && options.ResourceBindingTier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0,
                dispatch_signature: dispatch_signature.ok_or("Unable to create Command Signature")?,
                info_queue,
                device,
                queue,
                fence,
                event,
                state: Mutex::new(Submission { allocator, list, fence_value: 0 }),
            })
        }
    }
}

impl DeviceImpl for D3d12Device {
    fn backend(&self) -> BackendKind {
        BackendKind::D3D12
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        let l = self.logical().ok();
        Capabilities {
            heaps: true,
            sparse: l.as_ref().is_some_and(|l| l.tiled_resources),
            bindless: l.as_ref().is_some_and(|l| l.bindless),
            push_constants: true,
            typed_buffers: true,
            texture1d: true,
            swapchain: true,
        }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Dxil
    }
    fn create_heap(&self, heap_type: HeapType, size: u64) -> Result<Arc<dyn HeapImpl>> {
        Ok(Arc::new(resource::D3d12Heap::new(self.logical()?, heap_type, size)?))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::new_buffer(self.logical()?, desc, heap)?))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::new_texture(self.logical()?, desc, heap)?))
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        Ok(Arc::new(compute::D3d12Sampler::new(desc)))
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Ok(Arc::new(compute::D3d12Compute::new(self.logical()?, shader, desc)?))
    }
    unsafe fn create_swapchain(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Arc<dyn super::SwapchainImpl>> {
        Ok(Arc::new(swapchain::D3d12Swapchain::new(self.logical()?, window, desc)?))
    }

    fn debug_messages(&self) -> Vec<String> {
        let Ok(l) = self.logical() else { return Vec::new() };
        let Some(q) = l.info_queue.as_ref() else { return Vec::new() };
        let mut out = Vec::new();
        unsafe {
            for i in 0..q.GetNumStoredMessages() {
                let mut len = 0usize;
                if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let msg = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                if q.GetMessage(i, Some(msg), &mut len).is_ok() {
                    let m = &*msg;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push(String::from_utf8_lossy(text).into_owned());
                }
            }
            q.ClearStoredMessages();
        }
        out
    }
}
