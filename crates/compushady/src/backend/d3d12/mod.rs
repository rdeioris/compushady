//! Direct3D 12 backend (windows-rs). Port of the legacy `d3d12.cpp`: a DIRECT (main), a
//! COMPUTE and a COPY queue per device (spec 2026-12-02-async-queues §6.1); GPU work is recorded
//! in command lists (`command_list.rs`) whose resource states come from the core tracker.

mod agility;
mod command_list;
mod compute;
mod heap;
mod raytracing;
mod resource;
mod swapchain;
mod timeline;
mod video;
mod video_decode;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Media::MediaFoundation::ID3D12VideoDevice3;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::System::Threading::CreateEventW;
use windows::core::{IUnknown, Interface};

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, CrossQueue, DeviceImpl, HeapImpl, QueueIndex, RasterizerDescImpl, RasterizerImpl, ResourceImpl, SamplerImpl, Wait};
use crate::stamps::{MAIN, Stamp};
use crate::types::*;
use crate::{Error, Format, Plane, QueueLock, Result};

/// A failed call: the loss when its HRESULT says the device is removed, a backend error
/// otherwise (so creations and submits detect a removal, spec §6.1).
pub(crate) fn hr(prefix: &str) -> impl FnOnce(windows::core::Error) -> Error + '_ {
    move |e| match e.code().0 as u32 {
        0x887A0005 | 0x887A0006 | 0x887A0007 | 0x887A0020 => Error::DeviceLost { reason: removed_reason(&e), report: None },
        _ => Error::Backend(format!("{prefix}: {e}")),
    }
}

/// `ID3D12Object::SetName`: what PIX, RenderDoc, the debug layer and DRED show.
pub(crate) fn set_name(object: &impl Interface, label: &str) {
    if let Ok(o) = object.cast::<ID3D12Object>() {
        let _ = unsafe { o.SetName(&windows::core::HSTRING::from(label)) };
    }
}

/// The name `SetName` stored (WKPDID_D3DDebugObjectNameW).
pub(crate) fn get_name(object: &impl Interface) -> Option<String> {
    let o = object.cast::<ID3D12Object>().ok()?;
    let mut size = 0u32;
    unsafe { o.GetPrivateData(&windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW, &mut size, None) }.ok()?;
    let mut buf = vec![0u16; size as usize / 2];
    unsafe { o.GetPrivateData(&windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW, &mut size, Some(buf.as_mut_ptr() as *mut _)) }.ok()?;
    let end = buf.iter().position(|c| *c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..end]))
}

/// The DXGI name of a removed reason.
pub(crate) fn removed_reason(e: &windows::core::Error) -> String {
    let name = match e.code().0 as u32 {
        0x887A0005 => "DXGI_ERROR_DEVICE_REMOVED",
        0x887A0006 => "DXGI_ERROR_DEVICE_HUNG",
        0x887A0007 => "DXGI_ERROR_DEVICE_RESET",
        0x887A0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
        0x887A0001 => "DXGI_ERROR_INVALID_CALL",
        _ => return format!("{e}"),
    };
    name.to_string()
}

/// The reason of a loss a failed call reported as `call`: a call on a removed device fails with
/// DXGI_ERROR_DEVICE_REMOVED whatever removed it, and `GetDeviceRemovedReason` (`device`) knows
/// which it was (a hang, a reset, a driver error).
fn specific_reason(call: String, device: Option<String>) -> String {
    match device {
        Some(device) if call == "DXGI_ERROR_DEVICE_REMOVED" => device,
        _ => call,
    }
}

/// compushady formats use DXGI numbering, except R16_UNORM (historically 55) and D16_UNORM
/// (0x1200). ETC2/EAC and ASTC have no DXGI format.
pub(crate) fn dxgi_format(f: Format) -> Option<DXGI_FORMAT> {
    let v = match f {
        Format::R16_UNORM => 56,
        Format::D16_UNORM => 55,
        f if f.pixel_size().is_some() || f.is_bc() || f.is_planar() => f.0 as i32,
        _ => return None, // ETC2/EAC, ASTC, unknown
    };
    Some(DXGI_FORMAT(v))
}

/// The typeless resource format of a mutable or depth texture (None: the format itself). Depth
/// textures live in their typeless family (D16: R16_TYPELESS, D24S8: R24G8_TYPELESS, D32:
/// R32_TYPELESS, D32S8: R32G8X24_TYPELESS), so the depth-stencil view uses the D format and
/// shaders read the planes through `plane_srv_format`.
pub(crate) fn typeless(f: Format, mutable: bool) -> Option<DXGI_FORMAT> {
    let v = match f {
        Format::D16_UNORM => 53,
        Format::D32_FLOAT => 39,
        Format::D24_UNORM_S8_UINT => 44,
        Format::D32_FLOAT_S8X24_UINT => 19,
        _ if !mutable => return None,
        f => match f.view_family() {
            28 => 27,
            87 => 90,
            41 => 39,
            71 => 70,
            74 => 73,
            77 => 76,
            98 => 97,
            _ => return None,
        },
    };
    Some(DXGI_FORMAT(v))
}

/// The SRV format of a plane view: R16_UNORM, R32_FLOAT, R24_UNORM_X8_TYPELESS and
/// X24_TYPELESS_G8_UINT, R32_FLOAT_X8X24_TYPELESS and X32_TYPELESS_G8X24_UINT for depth.
pub(crate) fn plane_srv_format(f: Format, plane: Plane) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match (f, plane) {
        (Format::D16_UNORM, _) => 56,
        (Format::D32_FLOAT, _) => 41,
        (Format::D24_UNORM_S8_UINT, Plane::Depth) => 46,
        (Format::D24_UNORM_S8_UINT, Plane::Stencil) => 47,
        (Format::D32_FLOAT_S8X24_UINT, Plane::Depth) => 21,
        (Format::D32_FLOAT_S8X24_UINT, Plane::Stencil) => 22,
        (Format::NV12, Plane::Y) => 61,  // R8_UNORM
        (Format::NV12, Plane::Uv) => 49, // R8G8_UNORM
        (Format::P010, Plane::Y) => 56,  // R16_UNORM
        (Format::P010, Plane::Uv) => 35, // R16G16_UNORM
        _ => return None,
    }))
}

/// The DSV format of a depth texture.
pub(crate) fn dsv_format(f: Format) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match f {
        Format::D16_UNORM => 55,
        Format::D32_FLOAT => 40,
        Format::D24_UNORM_S8_UINT => 45,
        Format::D32_FLOAT_S8X24_UINT => 20,
        _ => return None,
    }))
}

static DEBUG: OnceLock<bool> = OnceLock::new();

/// A device of another copy of the crate (spec 2026-12-08-native-adopt §3.1).
///
/// # Safety
/// `native` comes from `Device::export_native` of a live D3D12 device.
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    let lock = QueueLock::foreign(native.queue_lock)?;
    // Cloning a borrowed interface AddRefs it: the adopter holds references of its own (D13),
    // released when its last object goes.
    let borrow = |h: u64| -> Result<IUnknown> {
        let raw = h as usize as *mut std::ffi::c_void;
        unsafe { IUnknown::from_raw_borrowed(&raw) }.cloned().ok_or_else(|| Error::Value("the native D3D12 device has null handles".into()))
    };
    let device: ID3D12Device = borrow(native.handles[0])?.cast().map_err(hr("the native device is not an ID3D12Device"))?;
    let queue = |i: usize| -> Result<ID3D12CommandQueue> { borrow(native.handles[i])?.cast().map_err(hr("the native queue is not an ID3D12CommandQueue")) };
    let queues = [queue(1)?, queue(2)?, queue(3)?];
    for (q, want) in queues.iter().zip([D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY]) {
        if unsafe { q.GetDesc() }.Type != want {
            return Err(Error::Value("the native D3D12 queues are not DIRECT, COMPUTE and COPY".into()));
        }
    }
    let luid = unsafe { device.GetAdapterLuid() };
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.map_err(hr("unable to create DXGI factory"))?;
    let adapter: IDXGIAdapter1 = unsafe { factory.EnumAdapterByLuid(luid) }.map_err(hr("unable to find the native device's adapter"))?;
    let info = adapter_info(&adapter).ok_or_else(|| Error::Backend("unable to describe the native device's adapter".into()))?;
    // No debug layer messages or DRED of its own (D8): they belong to the exporter.
    let d = D3d12Device { adapter, info, debug: false, breadcrumbs: false, pipeline_cache: false, adopted: true, logical: OnceLock::new() };
    let logical = {
        let _driver = crate::backend::driver_lock();
        let mut own = Vec::with_capacity(3);
        for q in queues {
            own.push(Queue::with_queue(&device, q).map_err(Error::Backend)?);
        }
        let own: [Queue; 3] = own.try_into().ok().unwrap();
        unsafe { d.assemble(device, own, lock) }.map_err(Error::Backend)?
    };
    let _ = d.logical.set(Ok(Arc::new(logical)));
    Ok(Arc::new(d))
}

/// What `discover` reports of `adapter`.
fn adapter_info(adapter: &IDXGIAdapter1) -> Option<DeviceInfo> {
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    let name_len = desc.Description.iter().position(|c| *c == 0).unwrap_or(desc.Description.len());
    let is_hardware = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0;
    Some(DeviceInfo {
        name: String::from_utf16_lossy(&desc.Description[..name_len]),
        dedicated_video_memory: desc.DedicatedVideoMemory as u64,
        dedicated_system_memory: desc.DedicatedSystemMemory as u64,
        shared_system_memory: desc.SharedSystemMemory as u64,
        vendor_id: desc.VendorId,
        device_id: desc.DeviceId,
        is_hardware,
        is_discrete: is_hardware && desc.DedicatedVideoMemory > 0,
        luid: Some(luid_bytes(desc.AdapterLuid)),
    })
}

/// The bytes of a `LUID`, as `DeviceInfo::luid` (and Vulkan's `deviceLUID`) hold them.
pub(crate) fn luid_bytes(luid: windows::Win32::Foundation::LUID) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
    b[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
    b
}

/// A device the process keeps ([`keep_device`]).
struct Kept {
    device: ID3D12Device,
    /// Asked for when the device was made: NVIDIA's driver (610) refuses it once a later
    /// D3D12CreateDevice shared the device.
    video: Option<ID3D12VideoDevice3>,
}

// D3D12 devices are free-threaded.
unsafe impl Send for Kept {}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// Keep `device` until the process ends, or the device is removed. D3D12 has one device per
/// adapter and process, which every D3D12CreateDevice shares, and NVIDIA's driver
/// (621.47) deadlocks in its last release while another thread compiles a pipeline: the one
/// creating it, or one of D3D12's own background threads, which no lock of ours can stop. So
/// that release never comes while the device works. Under the driver lock.
pub(crate) fn keep_device(device: &ID3D12Device) {
    forget_removed();
    // The same device, not the same adapter: with the Agility SDK (agility.rs) an adapter has
    // one device on its runtime and another on Windows', and each is kept.
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if !kept.iter().any(|k| k.device.as_raw() == device.as_raw()) {
        kept.push(Kept { device: device.clone(), video: device.cast().ok() });
    }
}

/// Let go of the removed devices, so that the device that replaces one is kept in its place
/// (Microsoft also asks for every reference to be gone before a new one is made; Windows 11
/// 26300 gives one all the same). Under the driver lock.
pub(crate) fn forget_removed() {
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let (removed, working): (Vec<_>, Vec<_>) = std::mem::take(&mut *kept).into_iter().partition(|k| unsafe { k.device.GetDeviceRemovedReason() }.is_err());
    *kept = working;
    drop(kept);
    drop(removed);
}

/// The video interface of `device`: its own, or the one kept since it was made.
pub(crate) fn video_device(device: &ID3D12Device) -> windows::core::Result<ID3D12VideoDevice3> {
    device.cast().or_else(|e| {
        let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        // One device per adapter, unless it was removed (and then nothing works on it).
        let luid = luid_bytes(unsafe { device.GetAdapterLuid() });
        kept.iter().find(|k| luid_bytes(unsafe { k.device.GetAdapterLuid() }) == luid).and_then(|k| k.video.clone()).ok_or(e)
    })
}

pub fn discover(options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    forget_removed();
    // COMPUSHADY_D3D12_SDK set and unusable is an error, not Windows' runtime in its place.
    agility::sdk().map_err(Error::Backend)?;
    let debug = *DEBUG.get_or_init(|| {
        if options.debug {
            if let Some(d) = agility::debug_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
                unsafe { d.EnableDebugLayer() };
                // GPU-based validation checks resource states as shaders use them, at a
                // large cost: only on request.
                if std::env::var("COMPUSHADY_SYNC_VALIDATION").is_ok_and(|v| v == "1")
                    && let Ok(d1) = d.cast::<ID3D12Debug1>()
                {
                    unsafe { d1.SetEnableGPUBasedValidation(true) };
                }
                return true;
            }
        }
        false
    });
    if options.breadcrumbs {
        // Process-wide, for devices created from now on (Q19): logical devices are created on
        // first use, after this.
        if let Some(s) = agility::debug_interface::<ID3D12DeviceRemovedExtendedDataSettings1>(&CLSID_D3D12DeviceRemovedExtendedData) {
            unsafe {
                s.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                s.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                s.SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
    }
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.map_err(hr("unable to create DXGI factory"))?;
    let mut devices: Vec<Arc<dyn DeviceImpl>> = Vec::new();
    // One adapter only: looked up, the others neither probed nor opened.
    let only: Option<IDXGIAdapter1> = match options.adapter {
        // WARP alone (tests on a machine whose GPU must stay untouched; CI without a GPU).
        None if std::env::var("COMPUSHADY_D3D12_WARP").is_ok_and(|v| v == "1") => {
            let factory4: IDXGIFactory4 = factory.cast().map_err(hr("unable to look WARP up (IDXGIFactory4)"))?;
            Some(unsafe { factory4.EnumWarpAdapter::<IDXGIAdapter1>() }.map_err(hr("no WARP adapter"))?)
        }
        None => None,
        Some(super::AdapterSelector::Index(i)) => match unsafe { factory.EnumAdapters1(i) } {
            Ok(a) => Some(a),
            Err(_) => return Ok(devices),
        },
        Some(super::AdapterSelector::Luid(l)) => {
            let luid = windows::Win32::Foundation::LUID { LowPart: u32::from_le_bytes([l[0], l[1], l[2], l[3]]), HighPart: i32::from_le_bytes([l[4], l[5], l[6], l[7]]) };
            let factory4: IDXGIFactory4 = factory.cast().map_err(hr("unable to look adapters up by LUID (IDXGIFactory4)"))?;
            match unsafe { factory4.EnumAdapterByLuid::<IDXGIAdapter1>(luid) } {
                Ok(a) => Some(a),
                Err(_) => return Ok(devices),
            }
        }
    };
    let mut i = 0;
    while let Some(adapter) = match &only {
        Some(a) => (i == 0).then(|| a.clone()),
        None => unsafe { factory.EnumAdapters1(i) }.ok(),
    } {
        i += 1;
        let Some(info) = adapter_info(&adapter) else { continue };
        // Skip adapters that cannot do D3D12 at all.
        if unsafe { agility::create_device(&adapter, None) }.is_err() {
            continue;
        }
        devices.push(Arc::new(D3d12Device { adapter, info, debug, breadcrumbs: options.breadcrumbs, pipeline_cache: options.pipeline_cache, adopted: false, logical: OnceLock::new() }));
    }
    Ok(devices)
}

/// The physical index of the COMPUTE queue.
pub(crate) const COMPUTE: QueueIndex = 1;
/// The physical index of the COPY queue.
pub(crate) const COPY: QueueIndex = 2;

/// The type of a queue's lists: it decides the resource states their barriers may name (spec
/// 2026-12-02-async-queues §6.1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ListType {
    Direct,
    Compute,
    Copy,
}

impl ListType {
    fn of(t: D3D12_COMMAND_LIST_TYPE) -> Self {
        match t {
            D3D12_COMMAND_LIST_TYPE_COMPUTE => ListType::Compute,
            D3D12_COMMAND_LIST_TYPE_COPY => ListType::Copy,
            _ => ListType::Direct,
        }
    }

    /// Its bit in `OPTIONS3.WriteBufferImmediateSupportFlags`.
    pub(crate) fn support_flag(self) -> D3D12_COMMAND_LIST_SUPPORT_FLAGS {
        match self {
            ListType::Direct => D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT,
            ListType::Compute => D3D12_COMMAND_LIST_SUPPORT_FLAG_COMPUTE,
            ListType::Copy => D3D12_COMMAND_LIST_SUPPORT_FLAG_COPY,
        }
    }
}

/// An extra queue as the core sees it (spec 2026-12-02-async-queues §4.1).
struct D3d12Queue {
    index: QueueIndex,
}

impl super::QueueImpl for D3d12Queue {
    fn index(&self) -> QueueIndex {
        self.index
    }
    /// D3D12 decays every resource a COPY queue's `ExecuteCommandLists` touched to COMMON.
    fn decays_to_common(&self) -> bool {
        self.index == COPY
    }
}

pub(crate) struct Logical {
    pub device: ID3D12Device,
    /// The physical queues, by index (spec 2026-12-02-async-queues §4.1): DIRECT (`MAIN`),
    /// COMPUTE (`COMPUTE`) and COPY (`COPY`).
    queues: Vec<Queue>,
    /// `OPTIONS3.WriteBufferImmediateSupportFlags`: the list types a resolve of unwritten
    /// timestamp slots may run on (spec 2026-12-02-async-queues §3.2 note 3).
    pub write_buffer_immediate: D3D12_COMMAND_LIST_SUPPORT_FLAGS,
    /// `OPTIONS3.CopyQueueTimestampQueriesSupported`: copy lists write timestamps (into a set's
    /// COPY_QUEUE_TIMESTAMP heap, spec 2026-12-02-async-queues §5).
    pub copy_timestamps: bool,
    event: HANDLE,
    /// Objects whose owners went away while the GPU could still use them (on any queue),
    /// freed once every queue passed their stamp.
    garbage: Mutex<Vec<(Stamp, IUnknown)>>,
    pub info_queue: Option<ID3D12InfoQueue>,
    pub cbv_srv_uav_increment: u32,
    pub sampler_increment: u32,
    pub dispatch_signature: ID3D12CommandSignature,
    /// Indirect draw and mesh dispatch command signatures, by argument type and stride.
    pub draw_signatures: Mutex<std::collections::HashMap<(i32, u32), ID3D12CommandSignature>>,
    /// Mesh shader tier 1 and shader model 6.5.
    pub mesh_shader: bool,
    /// Variable rate shading (OPTIONS6): tier 1 shades draws at a rate, tier 2 adds images.
    pub shading_rates: Option<crate::ShadingRateLimits>,
    /// View instancing (OPTIONS3, any tier; pipeline state streams need ID3D12Device2).
    pub view_instancing: bool,
    /// `DepthBoundsTestSupported`, with the pipeline state streams that carry it.
    pub depth_bounds: bool,
    /// A conservative rasterization tier.
    pub conservative_raster: bool,
    pub tiled_resources: bool,
    pub bindless: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS::ResourceBindingTier` (1, 2 or 3).
    pub binding_tier: i32,
    /// `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::MaxGPUVirtualAddressBitsPerResource`
    /// (31 when the query fails).
    pub resource_address_bits: u32,
    /// DXR tier 1.1 (inline ray queries).
    pub raytracing: bool,
    /// DXR 1.2 opacity micromaps (ray tracing tier 1.2).
    pub opacity_micromap: bool,
    /// A software adapter (WARP).
    pub software: bool,
    /// The BLAS of unused TLAS instances on a software adapter (`raytracing::unused_instance`),
    /// built the first time one is needed.
    pub(crate) unused_blas: Mutex<Option<ID3D12Resource>>,
    /// Shader Model 6.9 and a device that reorders (`Capabilities::shader_execution_reordering`).
    pub shader_execution_reordering: bool,
    /// Shader Model 6.9 with its `dx::HitObject` (`Capabilities::hit_objects`; off with
    /// `COMPUSHADY_NO_HIT_OBJECTS=1`, tests).
    pub hit_objects: bool,
    /// Whether the runtime takes the flags that let pre-Shader Model 6.9 ray queries honour
    /// micromaps, for pipeline states and for state objects (`with_ray_query_omm_flag`):
    /// 0 untried, 1 yes, 2 no.
    ray_query_omm_flags: [std::sync::atomic::AtomicU8; 2],
    /// OPTIONS13 UnrestrictedBufferTextureCopyPitchSupported: buffer-texture copies may start at
    /// any offset (the core's texel and depth rules still apply), not only multiples of 512.
    pub unrestricted_copy_offsets: bool,
    /// Shader model 6.2 and OPTIONS4 Native16BitShaderOpsSupported (`enable_16bit_types`).
    pub shader_16bit: bool,
    /// OPTIONS1 Int64ShaderOps: 64-bit integers in shaders (DXIL flagged INT64_OPS).
    pub int64_ops: bool,
    /// Shader model 6.6, Int64ShaderOps and OPTIONS11 AtomicInt64OnDescriptorHeapResourceSupported:
    /// every UAV is bound through descriptor tables (spec 2026-12-02-int64-atomics §5.1).
    pub int64_atomics: bool,
    /// `int64_atomics` and OPTIONS9 AtomicInt64OnGroupSharedSupported.
    pub int64_atomics_shared: bool,
    /// A command list was labelled: recycled lists get their name cleared (programs that never
    /// label pay nothing).
    pub(crate) names_used: AtomicBool,
    /// Held around every call of a queue (`ExecuteCommandLists`, `Signal`, `Wait`,
    /// `UpdateTileMappings`), shared with the copies that adopted this device or that it was
    /// adopted from (spec 2026-12-08-native-adopt §4.1). Taken before a queue's `state`.
    pub(crate) queue_lock: QueueLock,
    /// `BackendOptions::pipeline_cache`.
    pipeline_library: Option<PipelineLibrary>,
    /// Last: the device is released under the driver lock (see `Drop`).
    _driver_release: super::DriverRelease,
}

/// `BackendOptions::pipeline_cache`: the device's `ID3D12PipelineLibrary`, serialized to `path`
/// when the device is dropped.
struct PipelineLibrary {
    /// Loads and stores take turns (D3D12 asks for it when two threads load one name).
    library: Mutex<ID3D12PipelineLibrary1>,
    path: std::path::PathBuf,
    /// A pipeline was stored since the file was read.
    changed: AtomicBool,
    /// The file's bytes: the library reads its pipelines from this memory for as long as it
    /// lives (it is declared, and so dropped, before them).
    _data: Vec<u8>,
}

impl PipelineLibrary {
    /// The library for `adapter` and its driver, from the file kept for them when D3D12 takes
    /// it. `None` while the shader cache is off, or where the system has no pipeline libraries.
    unsafe fn open(adapter: &IDXGIAdapter1, device: &ID3D12Device, info_queue: Option<&ID3D12InfoQueue>) -> Option<Self> {
        use crate::shaders::cache;
        let desc = unsafe { adapter.GetDesc1() }.ok()?;
        // The version of the user mode driver.
        let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0);
        let description: Vec<u8> = desc.Description.iter().flat_map(|c| c.to_le_bytes()).collect();
        let path = cache::pipeline_file("d3d12", |k| {
            k.bytes(&description).u32(desc.VendorId).u32(desc.DeviceId).u32(desc.SubSysId).u32(desc.Revision).bytes(&driver.to_le_bytes());
        })?;
        let device1: ID3D12Device1 = device.cast().ok()?;
        // A name the library does not have yet, and a file it refuses, are the normal course
        // here, not something a debug device should report.
        if let Some(queue) = info_queue {
            let mut ids = [
                D3D12_MESSAGE_ID_LOADPIPELINE_NAMENOTFOUND,
                D3D12_MESSAGE_ID_LOADPIPELINE_INVALIDDESC,
                D3D12_MESSAGE_ID_STOREPIPELINE_DUPLICATENAME,
                D3D12_MESSAGE_ID_CREATEPIPELINELIBRARY_INVALIDLIBRARYBLOB,
                D3D12_MESSAGE_ID_CREATEPIPELINELIBRARY_DRIVERVERSIONMISMATCH,
                D3D12_MESSAGE_ID_CREATEPIPELINELIBRARY_ADAPTERVERSIONMISMATCH,
            ];
            let filter = D3D12_INFO_QUEUE_FILTER { DenyList: D3D12_INFO_QUEUE_FILTER_DESC { NumIDs: ids.len() as u32, pIDList: ids.as_mut_ptr(), ..Default::default() }, ..Default::default() };
            let _ = unsafe { queue.AddStorageFilterEntries(&filter) };
        }
        let data = cache::read_file(&path).unwrap_or_default();
        // A file of another adapter or driver build, or a damaged one: start empty.
        let loaded = (!data.is_empty()).then(|| unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&data) });
        let (library, data) = match loaded {
            Some(Ok(library)) => (library, data),
            _ => (unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&[]) }.ok()?, Vec::new()),
        };
        Some(Self { library: Mutex::new(library), path, changed: AtomicBool::new(false), _data: data })
    }

    /// Write the library to its file, when a pipeline was added to it. Whether it was written.
    fn save(&self) -> bool {
        if !self.changed.swap(false, Ordering::Relaxed) {
            return false;
        }
        let library = self.library.lock().unwrap_or_else(|e| e.into_inner());
        let size = unsafe { library.GetSerializedSize() };
        let mut data = vec![0u8; size];
        unsafe { library.Serialize(&mut data) }.is_ok() && crate::shaders::cache::write_file(&self.path, &data)
    }
}

/// Pipeline states and state objects (`Logical::with_ray_query_omm_flag`).
#[derive(Clone, Copy)]
pub(crate) enum OmmFlagFor {
    PipelineState = 0,
    StateObject = 1,
}

impl Logical {
    /// Create a pipeline with (`create(true)`) the flag that lets its pre-Shader Model 6.9 ray
    /// queries honour opacity micromaps, on devices with them. The spec leaves traversal of a
    /// micromap by a ray query without it undefined; runtimes older than the flag refuse it
    /// (E_INVALIDARG; the 10.0.26100 inbox runtime does) and honour micromaps without it. The
    /// first try is quiet (a debug device stores no message for it) and its answer is kept.
    /// The pipeline state `create` makes, or the one the pipeline library
    /// (`BackendOptions::pipeline_cache`) holds under the name `key` describes, which `load`
    /// asks it for with the same description. A new one is stored in the library. `key` must
    /// take in everything the description holds; should two descriptions share a name all
    /// the same, D3D12 refuses the load and the store, and the pipeline is just not cached.
    pub(crate) fn pipeline_state(
        &self,
        key: impl FnOnce(&mut crate::shaders::cache::Key),
        load: impl FnOnce(&ID3D12PipelineLibrary1, windows::core::PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
        create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
    ) -> windows::core::Result<ID3D12PipelineState> {
        let Some(cache) = &self.pipeline_library else { return create() };
        let name: Vec<u16> = crate::shaders::cache::name(key).encode_utf16().chain([0]).collect();
        let name = windows::core::PCWSTR(name.as_ptr());
        if let Ok(state) = load(&cache.library.lock().unwrap_or_else(|e| e.into_inner()), name) {
            return Ok(state);
        }
        let state = create()?;
        if unsafe { cache.library.lock().unwrap_or_else(|e| e.into_inner()).StorePipeline(name, &state) }.is_ok() {
            cache.changed.store(true, Ordering::Relaxed);
        }
        Ok(state)
    }

    pub(crate) fn with_ray_query_omm_flag<T>(&self, which: OmmFlagFor, mut create: impl FnMut(bool) -> windows::core::Result<T>) -> windows::core::Result<T> {
        use std::sync::atomic::Ordering::Relaxed;
        let known = &self.ray_query_omm_flags[which as usize];
        if !self.opacity_micromap {
            return create(false);
        }
        match known.load(Relaxed) {
            1 => return create(true),
            2 => return create(false),
            _ => {}
        }
        let mut severities = [D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_WARNING, D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE];
        let deny_all = D3D12_INFO_QUEUE_FILTER {
            DenyList: D3D12_INFO_QUEUE_FILTER_DESC { NumSeverities: severities.len() as u32, pSeverityList: severities.as_mut_ptr(), ..Default::default() },
            ..Default::default()
        };
        let quiet = self.info_queue.as_ref().filter(|q| unsafe { q.PushStorageFilter(&deny_all) }.is_ok());
        let flagged = create(true);
        if let Some(q) = quiet {
            unsafe { q.PopStorageFilter() };
        }
        if flagged.is_ok() {
            known.store(1, Relaxed);
            return flagged;
        }
        let plain = create(false);
        if plain.is_ok() {
            known.store(2, Relaxed);
        }
        plain
    }
}

// COM objects are free threaded in D3D12; submissions are serialized by `state`.
unsafe impl Send for Logical {}
unsafe impl Sync for Logical {}

/// A command allocator and the command list recording into it.
pub(crate) type ListPair = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// One physical queue with its fence and what is tied to its timeline: the command
/// allocators and lists, and the scratch and patch chunk pools (spec 2026-12-02-async-queues
/// §4.4). Values in them are this queue's fence values: they never need a cross-queue check.
pub(crate) struct Queue {
    pub queue: ID3D12CommandQueue,
    /// The type of its lists.
    list_type: D3D12_COMMAND_LIST_TYPE,
    pub kind: ListType,
    fence: ID3D12Fence,
    state: Mutex<Submission>,
    /// Free acceleration structure scratch chunks, with the fence value of their last list.
    scratch_pool: Mutex<crate::scratch::Pool<ID3D12Resource, u64>>,
    /// Free dispatch_rays_indirect patch chunks, with the fence value of their last list.
    patch_pool: Mutex<crate::scratch::Pool<ID3D12Resource, u64>>,
}

impl Queue {
    fn new(device: &ID3D12Device, list_type: D3D12_COMMAND_LIST_TYPE) -> std::result::Result<Self, String> {
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() }) }
            .map_err(|e| format!("Unable to create Command Queue: {e}"))?;
        Self::with_queue(device, queue)
    }

    /// `queue` (this copy's or the exporter's) with a fence, allocator and list of this copy.
    fn with_queue(device: &ID3D12Device, queue: ID3D12CommandQueue) -> std::result::Result<Self, String> {
        let list_type = unsafe { queue.GetDesc() }.Type;
        unsafe {
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("Unable to create Fence: {e}"))?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type).map_err(|e| format!("Unable to create Command Allocator: {e}"))?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, list_type, &allocator, None).map_err(|e| format!("Unable to create Command List: {e}"))?;
            list.Close().map_err(|e| e.to_string())?;
            Ok(Self {
                queue,
                list_type,
                kind: ListType::of(list_type),
                fence,
                state: Mutex::new(Submission {
                    free: vec![(allocator, list)],
                    pending: Vec::new(),
                    fence_value: 0,
                    warmed: std::collections::HashSet::new(),
                    warm_target: None,
                }),
                scratch_pool: Mutex::new(crate::scratch::Pool::new()),
                patch_pool: Mutex::new(crate::scratch::Pool::new()),
            })
        }
    }

    fn completed_value(&self) -> u64 {
        unsafe { self.fence.GetCompletedValue() }
    }

    fn value_done(&self, value: u64) -> bool {
        self.completed_value() >= value
    }
}

/// A queue's command allocators/lists: free ones and those in flight (with the fence value that
/// frees them).
struct Submission {
    free: Vec<ListPair>,
    pending: Vec<(u64, ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    fence_value: u64,
    /// The pairs (by command list address) that `warm` has recorded a build into. Pairs are
    /// never destroyed before the device, so an address is never reused for another pair.
    warmed: std::collections::HashSet<usize>,
    /// The destination and scratch buffers of the warm-up builds, created at the first one. The
    /// warm-up recordings are never executed, so the GPU never touches them.
    warm_target: Option<(ID3D12Resource, ID3D12Resource)>,
}

impl Logical {
    /// The command signature of indirect draws `stride` bytes apart (created once).
    pub(crate) fn draw_signature(&self, stride: u32) -> Result<ID3D12CommandSignature> {
        self.indirect_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, stride)
    }

    /// The command signature of indexed indirect draws `stride` bytes apart (created once).
    pub(crate) fn draw_indexed_signature(&self, stride: u32) -> Result<ID3D12CommandSignature> {
        self.indirect_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, stride)
    }

    /// The command signature of indirect mesh dispatches `stride` bytes apart (created once).
    pub(crate) fn dispatch_mesh_signature(&self, stride: u32) -> Result<ID3D12CommandSignature> {
        self.indirect_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, stride)
    }

    /// The command signature of indirect ray dispatches: one DISPATCH_RAYS argument, 104 bytes
    /// (created once, kept with the others; it changes no root arguments).
    pub(crate) fn dispatch_rays_signature(&self) -> Result<ID3D12CommandSignature> {
        self.indirect_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, compute::RAYS_DESC_BYTES as u32)
    }

    fn indirect_signature(&self, kind: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32) -> Result<ID3D12CommandSignature> {
        let mut signatures = self.draw_signatures.lock().unwrap();
        if let Some(s) = signatures.get(&(kind.0, stride)) {
            return Ok(s.clone());
        }
        let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: kind, ..Default::default() };
        let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: &argument, NodeMask: 0 };
        let mut signature: Option<ID3D12CommandSignature> = None;
        unsafe { self.device.CreateCommandSignature(&desc, None, &mut signature) }.map_err(hr("Unable to create Command Signature"))?;
        let signature = signature.ok_or_else(|| Error::Backend("Unable to create Command Signature".into()))?;
        signatures.insert((kind.0, stride), signature.clone());
        Ok(signature)
    }

    /// Physical queue `q`.
    pub(crate) fn queue(&self, q: QueueIndex) -> &Queue {
        &self.queues[q]
    }

    /// The type of physical queue `q`'s lists.
    pub(crate) fn list_type(&self, q: QueueIndex) -> ListType {
        self.queues.get(q).map_or(ListType::Direct, |q| q.kind)
    }

    /// The main (DIRECT) queue: swapchains present from it, tile mappings and one-shot internal
    /// work run on it.
    pub(crate) fn main(&self) -> &Queue {
        &self.queues[MAIN]
    }

    /// Record with `f`, execute on the main queue and wait for completion.
    pub fn submit(&self, f: impl FnOnce(&ID3D12GraphicsCommandList) -> Result<()>) -> Result<()> {
        let value = self.submit_async(f)?;
        self.wait_for(MAIN, value)
    }

    /// A free allocator and list of queue `q`, reset and open for recording (recycling
    /// completed ones).
    fn acquire(&self, q: &Queue, s: &mut Submission) -> Result<ListPair> {
        let completed = q.completed_value();
        let (done, still): (Vec<_>, Vec<_>) = s.pending.drain(..).partition(|(v, _, _)| *v <= completed);
        s.pending = still;
        s.free.extend(done.into_iter().map(|(_, a, l)| (a, l)));
        self.sweep_garbage();
        let (allocator, list) = match s.free.pop() {
            Some(pair) => {
                // A labelled list may have used the pair: its name would mislabel this one.
                if self.names_used.load(Ordering::Relaxed) {
                    set_name(&pair.1, "");
                }
                pair
            }
            None => unsafe {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(q.list_type).map_err(hr("Unable to create Command Allocator"))?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, q.list_type, &allocator, None).map_err(hr("Unable to create Command List"))?;
                list.Close().map_err(hr("unable to close Command List"))?;
                (allocator, list)
            },
        };
        // Every pair of a ray tracing device, whether or not it will record a build: a reusable
        // list keeps its pairs, so one created before the device's first acceleration structure
        // would otherwise stay cold. Pairs are created only while the pool grows. Per queue: the
        // DIRECT and COMPUTE queues' pairs (both build acceleration structures), never COPY ones,
        // which can't record a build.
        if self.raytracing && q.list_type != D3D12_COMMAND_LIST_TYPE_COPY && s.warmed.insert(list.as_raw() as usize) {
            // Best effort: a failure here leaves the pair as it was (the reset below reports it).
            let _ = self.warm(s, &allocator, &list);
        }
        let reset = unsafe { allocator.Reset().and_then(|_| list.Reset(&allocator, None)) };
        if let Err(e) = reset {
            s.free.push((allocator, list));
            return Err(hr("unable to reset Command List")(e));
        }
        Ok((allocator, list))
    }

    /// Record a TLAS build of zero instances into a pair that is not in use, and close it (the
    /// caller resets it). On the RTX 3070 (driver 610.88) a build recorded into an allocator and
    /// list that never recorded one costs about 60 µs more GPU time at every execution of that
    /// recording; once a pair has recorded a build and been reset, its builds run at full speed.
    /// Without this, a recorded list's second native copy, which records into a new pair, ran
    /// its builds about 5× slower than the first (spec 2026-12-03-gpu-tlas-transforms, Errata).
    fn warm(&self, s: &mut Submission, allocator: &ID3D12CommandAllocator, list: &ID3D12GraphicsCommandList) -> Result<()> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        };
        if s.warm_target.is_none() {
            let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            unsafe { raytracing::device5(self)?.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild) };
            let dst = raytracing::buffer(
                self,
                prebuild.ResultDataMaxSizeInBytes,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )?;
            let scratch = raytracing::buffer(self, prebuild.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
            s.warm_target = Some((dst, scratch));
        }
        let (dst, scratch) = s.warm_target.as_ref().unwrap();
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: unsafe { dst.GetGPUVirtualAddress() },
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
        };
        let list4: ID3D12GraphicsCommandList4 = list.cast().map_err(|_| Error::Unsupported("ray tracing (ID3D12GraphicsCommandList4)".into()))?;
        unsafe {
            allocator.Reset().map_err(hr("unable to reset Command Allocator"))?;
            list.Reset(allocator, None).map_err(hr("unable to reset Command List"))?;
            list4.BuildRaytracingAccelerationStructure(&build, None);
            list.Close().map_err(hr("unable to close Command List"))?;
        }
        Ok(())
    }

    /// An open command list of queue `q` for a `CommandList` (handed back with
    /// `submit_segments` or `release_list`).
    pub fn begin_list(&self, q: QueueIndex) -> Result<ListPair> {
        let q = self.queue(q);
        let mut s = q.state.lock().unwrap();
        self.acquire(q, &mut s)
    }

    /// A list of queue `q` dropped unsubmitted: nothing ran, so it can be reused at once.
    pub fn release_list(&self, q: QueueIndex, (allocator, list): ListPair) {
        let _ = unsafe { list.Close() };
        self.queue(q).state.lock().unwrap().free.push((allocator, list));
    }

    /// The pair of a recorded list's native copy, which queue `q` may use until fence `value`
    /// (0: never executed): it is closed, and reset only once `value` is reached.
    pub fn release_after(&self, q: QueueIndex, (allocator, list): ListPair, value: u64) {
        self.queue(q).state.lock().unwrap().pending.push((value, allocator, list));
    }

    /// Close and execute the `segments` of a command list in order, each in an
    /// ExecuteCommandLists of its own after a list holding its `prefix` barriers when there are
    /// some (resource states carry over from a prefix into its segment; buffers and
    /// simultaneous-access textures decay to COMMON between segments). Returns the fence value
    /// signaled when done. Once the lists are executed, `executed` is that value even when the
    /// signal fails: what they use stays busy until a later signal passes it. The prefix lists
    /// are named after the list's `label`. On queue `q`, whose fence the value is of, after the
    /// GPU `waits` for other queues' values.
    pub fn submit_segments(&self, q: QueueIndex, segments: Vec<(Vec<D3D12_RESOURCE_BARRIER>, ListPair)>, label: Option<&str>, waits: &[Wait], executed: &mut u64) -> Result<u64> {
        let q = self.queue(q);
        let _q = self.queue_lock.hold();
        let mut s = q.state.lock().unwrap();
        let mut closed = Ok(());
        for (_, (_, list)) in &segments {
            closed = closed.and(unsafe { list.Close() });
        }
        if let Err(e) = closed {
            s.free.extend(segments.into_iter().map(|(_, pair)| pair));
            return Err(hr("unable to close Command List")(e));
        }
        let (prefixes, pairs): (Vec<_>, Vec<ListPair>) = segments.into_iter().unzip();
        let lists = prefixes.into_iter().zip(pairs.iter().map(|(_, l)| l.clone())).collect();
        let submitted = self.execute(q, &mut s, lists, label, waits, executed);
        if *executed == 0 {
            s.free.extend(pairs);
        } else {
            let value = *executed;
            s.pending.extend(pairs.into_iter().map(|(a, l)| (value, a, l)));
        }
        submitted
    }

    /// `submit_segments` for the closed lists of a recorded list's native copy (spec
    /// 2026-12-02-reusable-command-lists §5.2): they stay with their owner, which must not
    /// execute them again before the returned value is reached; only the prefix lists come from
    /// the pool (of queue `q`, which executes them).
    pub fn execute_kept(&self, q: QueueIndex, segments: Vec<(Vec<D3D12_RESOURCE_BARRIER>, ID3D12GraphicsCommandList)>, label: Option<&str>, waits: &[Wait], executed: &mut u64) -> Result<u64> {
        let q = self.queue(q);
        let _q = self.queue_lock.hold();
        let mut s = q.state.lock().unwrap();
        self.execute(q, &mut s, segments, label, waits, executed)
    }

    /// Record and close the prefixes of closed `segments`, then make `q` wait on the GPU for
    /// `waits` (`ID3D12CommandQueue::Wait`, spec 2026-12-02-async-queues §6.1), execute each
    /// prefix and segment and signal once (see `submit_segments`). The prefix pairs go back to
    /// the pool: `pending` once executed, `free` if nothing was. The caller holds the queue
    /// lock, taken before `s`.
    fn execute(&self, q: &Queue, s: &mut Submission, segments: Vec<(Vec<D3D12_RESOURCE_BARRIER>, ID3D12GraphicsCommandList)>, label: Option<&str>, waits: &[Wait], executed: &mut u64) -> Result<u64> {
        debug_assert!(self.queue_lock.held(), "queue_lock.held()");
        // Record and close every prefix before executing anything: an error executes nothing.
        let mut used = Vec::with_capacity(segments.len());
        let mut batches: Vec<Vec<Option<ID3D12CommandList>>> = Vec::with_capacity(segments.len());
        let mut failed = None;
        for (prefix, list) in segments {
            let mut batch = Vec::with_capacity(2);
            if failed.is_none() && !prefix.is_empty() {
                match self.acquire(q, s) {
                    Ok((pa, pl)) => {
                        if let Some(label) = label {
                            set_name(&pl, &format!("{label} (barriers)"));
                        }
                        unsafe { pl.ResourceBarrier(&prefix) };
                        match unsafe { pl.Close() } {
                            Ok(()) => batch.push(pl.cast::<ID3D12CommandList>().ok()),
                            Err(e) => failed = Some(hr("unable to close Command List")(e)),
                        }
                        used.push((pa, pl));
                    }
                    Err(e) => failed = Some(e),
                }
            }
            batch.push(list.cast::<ID3D12CommandList>().ok());
            batches.push(batch);
        }
        if failed.is_none() {
            for &(on, value) in waits {
                let Some(other) = self.queues.get(on) else { continue };
                if let Err(e) = unsafe { q.queue.Wait(&other.fence, value) } {
                    failed = Some(self.or_lost(hr("unable to wait for another queue's Fence")(e)));
                    break;
                }
            }
        }
        if let Some(e) = failed {
            s.free.extend(used);
            return Err(e);
        }
        for batch in &batches {
            unsafe { q.queue.ExecuteCommandLists(batch) };
        }
        s.fence_value += 1;
        let value = s.fence_value;
        *executed = value;
        let signaled = unsafe { q.queue.Signal(&q.fence, value) }.map_err(|e| self.or_lost(hr("unable to signal Fence")(e)));
        s.pending.extend(used.into_iter().map(|(a, l)| (value, a, l)));
        signaled.map(|_| value)
    }

    /// Free `items` once every queue passed `stamp` (their owner is gone, the GPU may not be).
    pub fn defer(&self, stamp: Stamp, items: impl IntoIterator<Item = IUnknown>) {
        if self.stamp_done(&stamp) {
            return;
        }
        self.garbage.lock().unwrap().extend(items.into_iter().map(|i| (stamp, i)));
    }

    /// Free the garbage every queue is done with.
    fn sweep_garbage(&self) {
        let mut garbage = self.garbage.lock().unwrap();
        if !garbage.is_empty() {
            let completed: Stamp = std::array::from_fn(|q| self.completed(q));
            garbage.retain(|(stamp, _)| !crate::stamps::stamp_done(stamp, |q| completed[q]));
        }
    }

    /// Record with `f` and execute on the main queue without waiting; returns the fence value
    /// signaled when done.
    pub fn submit_async(&self, f: impl FnOnce(&ID3D12GraphicsCommandList) -> Result<()>) -> Result<u64> {
        let q = self.main();
        let _q = self.queue_lock.hold();
        let mut s = q.state.lock().unwrap();
        let (allocator, list) = self.acquire(q, &mut s)?;
        let recorded = f(&list);
        let closed = unsafe { list.Close() }.map_err(hr("unable to close Command List"));
        if let Err(e) = recorded.and(closed) {
            s.free.push((allocator, list));
            return Err(e);
        }
        unsafe { q.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]) };
        s.fence_value += 1;
        let value = s.fence_value;
        unsafe { q.queue.Signal(&q.fence, value) }.map_err(|e| self.or_lost(hr("unable to signal Fence")(e)))?;
        s.pending.push((value, allocator, list));
        Ok(value)
    }

    /// Run a queue operation (tile mappings) on the main queue in submission order and signal
    /// the fence after it; returns the fence value that completes with it.
    pub fn queue_op(&self, f: impl FnOnce(&ID3D12CommandQueue)) -> Result<u64> {
        let q = self.main();
        let _q = self.queue_lock.hold();
        let mut s = q.state.lock().unwrap();
        f(&q.queue);
        s.fence_value += 1;
        unsafe { q.queue.Signal(&q.fence, s.fence_value) }.map_err(|e| self.or_lost(hr("unable to signal Fence")(e)))?;
        Ok(s.fence_value)
    }

    /// Signal queue `q`'s fence after the work already queued on it; returns the value.
    pub(crate) fn signal(&self, q: QueueIndex) -> Result<u64> {
        let queue = self.queue(q);
        let _q = self.queue_lock.hold();
        let mut s = queue.state.lock().unwrap();
        s.fence_value += 1;
        unsafe { queue.queue.Signal(&queue.fence, s.fence_value) }.map_err(|e| self.or_lost(hr("unable to signal Fence")(e)))?;
        Ok(s.fence_value)
    }

    /// Signal the main queue's fence after the work already queued and wait for it.
    pub fn flush(&self) -> Result<()> {
        let value = self.signal(MAIN)?;
        self.wait_for(MAIN, value)
    }

    /// Wait for the work already queued on every queue (spec 2026-12-02-async-queues §4.4:
    /// what destructors wait for, as an object last used on any queue may go with its fence).
    pub fn flush_all(&self) -> Result<()> {
        // Every queue signalled first: the queues drain together.
        let values = (0..self.queues.len()).map(|q| self.signal(q)).collect::<Result<Vec<u64>>>()?;
        for (q, value) in values.into_iter().enumerate() {
            self.wait_for(q, value)?;
        }
        Ok(())
    }

    /// Queue `q`'s completed fence value.
    pub fn completed(&self, q: QueueIndex) -> u64 {
        self.queues.get(q).map_or(0, |q| q.completed_value())
    }

    pub fn value_done(&self, q: QueueIndex, value: u64) -> bool {
        self.queue(q).value_done(value)
    }

    /// Whether every queue passed `stamp`.
    pub fn stamp_done(&self, stamp: &Stamp) -> bool {
        crate::stamps::stamp_done(stamp, |q| self.completed(q))
    }

    /// A scratch chunk of `size` bytes for a list of queue `q`: a free one whose list is done,
    /// else a new buffer.
    pub(crate) fn take_scratch(&self, q: QueueIndex, size: u64) -> Result<ID3D12Resource> {
        let q = self.queue(q);
        let pooled = q.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, |&v| q.value_done(v));
        match pooled {
            Some(c) => Ok(c),
            None => raytracing::buffer(self, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
        }
    }

    /// The chunks of a list of queue `q`, free once its fence value `value` is reached (0: never
    /// submitted).
    pub(crate) fn give_back_scratch(&self, q: QueueIndex, chunks: Vec<(u64, ID3D12Resource)>, value: u64) {
        let q = self.queue(q);
        let dropped = q.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, value, |&v| q.value_done(v));
        drop(dropped);
    }

    /// Release the free scratch chunks whose lists are done: their bytes.
    pub(crate) fn trim_scratch(&self) -> u64 {
        self.queues.iter().map(|q| q.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).trim(|&v| q.value_done(v)).1).sum()
    }

    /// A patch chunk of `size` bytes for a list of queue `q`: a free one whose list is done, else
    /// a new Default buffer in COMMON, labelled for captures and DRED.
    pub(crate) fn take_patch(&self, q: QueueIndex, size: u64) -> Result<ID3D12Resource> {
        let q = self.queue(q);
        let pooled = q.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, |&v| q.value_done(v));
        if let Some(c) = pooled {
            return Ok(c);
        }
        let chunk = raytracing::buffer(self, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)?;
        set_name(&chunk, crate::scratch::PATCH_LABEL);
        Ok(chunk)
    }

    /// A list's patch chunks (of queue `q`), free once its fence value `value` is reached (0:
    /// never submitted).
    pub(crate) fn give_back_patches(&self, q: QueueIndex, chunks: Vec<(u64, ID3D12Resource)>, value: u64) {
        let q = self.queue(q);
        drop(q.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, value, |&v| q.value_done(v)));
    }

    /// Block until queue `q`'s fence reaches `value` (a null event makes D3D12 wait, from any
    /// thread).
    pub fn wait_for(&self, q: QueueIndex, value: u64) -> Result<()> {
        let fence = &self.queue(q).fence;
        unsafe {
            if fence.GetCompletedValue() < value {
                fence.SetEventOnCompletion(value, HANDLE::default()).map_err(|e| self.or_lost(hr("unable to wait for Fence")(e)))?;
            }
        }
        if let Some(e) = unsafe { self.device.GetDeviceRemovedReason() }.err() {
            return Err(Error::DeviceLost { reason: removed_reason(&e), report: None });
        }
        Ok(())
    }

    /// `Some(reason)` once the device is removed.
    pub(crate) fn removed(&self) -> Option<String> {
        unsafe { self.device.GetDeviceRemovedReason() }.err().map(|e| removed_reason(&e))
    }

    /// `e`, or the loss when the device is removed.
    pub(crate) fn or_lost(&self, e: Error) -> Error {
        match self.removed() {
            Some(reason) => Error::DeviceLost { reason, report: None },
            None => e,
        }
    }
}

/// A set's timestamp query heaps (spec 2026-12-02-async-queues §5): TIMESTAMP for direct and
/// compute lists, and COPY_QUEUE_TIMESTAMP, made when a copy list first writes the set.
pub(crate) struct D3d12Timestamps {
    pub(crate) heap: ID3D12QueryHeap,
    copy: Mutex<Option<ID3D12QueryHeap>>,
    /// What `set_label` stored, for a copy heap made later (locked after `copy`).
    label: Mutex<Option<String>>,
    count: u32,
}

impl D3d12Timestamps {
    /// The COPY_QUEUE_TIMESTAMP heap, created on first use.
    pub(crate) fn copy_heap(&self, device: &ID3D12Device) -> Result<ID3D12QueryHeap> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = copy.as_ref() {
            return Ok(h.clone());
        }
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, Count: self.count, NodeMask: 0 }, &mut heap) }
            .map_err(hr("Unable to create a copy queue timestamp query heap"))?;
        let heap = heap.ok_or_else(|| Error::Backend("Unable to create a copy queue timestamp query heap".into()))?;
        if let Some(label) = self.label.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
            set_name(&heap, label);
        }
        *copy = Some(heap.clone());
        Ok(heap)
    }

    /// The COPY_QUEUE_TIMESTAMP heap, if a copy list wrote the set.
    pub(crate) fn copy_heap_made(&self) -> Option<ID3D12QueryHeap> {
        self.copy.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// An occlusion or pipeline statistics query heap.
pub(crate) struct D3d12Queries {
    pub(crate) heap: ID3D12QueryHeap,
    pub(crate) kind: crate::QueryKind,
}

impl D3d12Queries {
    pub(crate) fn query_type(&self) -> D3D12_QUERY_TYPE {
        match self.kind {
            crate::QueryKind::Occlusion => D3D12_QUERY_TYPE_OCCLUSION,
            crate::QueryKind::PipelineStatistics => D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
        }
    }
}

unsafe impl Send for D3d12Queries {}
unsafe impl Sync for D3d12Queries {}

impl super::QueriesImpl for D3d12Queries {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn set_label(&self, label: &str) {
        set_name(&self.heap, label);
    }
}

unsafe impl Send for D3d12Timestamps {}
unsafe impl Sync for D3d12Timestamps {}

impl super::TimestampsImpl for D3d12Timestamps {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn set_label(&self, label: &str) {
        let copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        *self.label.lock().unwrap_or_else(|e| e.into_inner()) = Some(label.to_string());
        set_name(&self.heap, label);
        if let Some(copy) = copy.as_ref() {
            set_name(copy, label);
        }
    }
    fn debug_native_label(&self) -> Option<String> {
        get_name(&self.heap)
    }
}

/// Completion of an asynchronous D3D12 submission (a fence value of a queue).
pub(crate) struct D3d12Fence {
    pub logical: Arc<Logical>,
    pub queue: QueueIndex,
    pub value: u64,
    /// Objects the work uses (TLAS instance buffers, BLAS scratch): freed once it completes.
    pub keep: Vec<IUnknown>,
}

// COM objects are free threaded in D3D12 (the kept ones are only released).
unsafe impl Send for D3d12Fence {}
unsafe impl Sync for D3d12Fence {}

impl Drop for D3d12Fence {
    fn drop(&mut self) {
        if !self.keep.is_empty() {
            self.logical.defer(crate::stamps::single(self.queue, self.value), std::mem::take(&mut self.keep));
        }
    }
}

impl super::FenceImpl for D3d12Fence {
    fn is_done(&self) -> bool {
        self.logical.value_done(self.queue, self.value)
    }
    fn wait(&self) -> Result<()> {
        self.logical.wait_for(self.queue, self.value)
    }
    fn point(&self) -> Option<(QueueIndex, u64)> {
        Some((self.queue, self.value))
    }
}

impl Drop for Logical {
    fn drop(&mut self) {
        let _ = self.flush_all();
        if let Some(library) = &self.pipeline_library {
            library.save();
        }
        // The COM objects (any of which may hold the last device reference) are released
        // after this, with the driver lock held until `_driver_release`.
        super::driver_lock_for_fields();
        forget_removed();
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

pub struct D3d12Device {
    adapter: IDXGIAdapter1,
    info: DeviceInfo,
    debug: bool,
    /// `BackendOptions::breadcrumbs`: DRED is on.
    breadcrumbs: bool,
    /// `BackendOptions::pipeline_cache`: the logical device keeps a pipeline library on disk.
    pipeline_cache: bool,
    /// Another copy's device (`adopt`).
    adopted: bool,
    logical: OnceLock<std::result::Result<Arc<Logical>, String>>,
}

unsafe impl Send for D3d12Device {}
unsafe impl Sync for D3d12Device {}

impl D3d12Device {
    pub(crate) fn logical(&self) -> Result<Arc<Logical>> {
        self.logical.get_or_init(|| unsafe { self.create_logical() }.map(Arc::new)).clone().map_err(Error::Backend)
    }

    unsafe fn create_logical(&self) -> std::result::Result<Logical, String> {
        let _driver = crate::backend::driver_lock();
        unsafe {
            forget_removed();
            let mut device: Option<ID3D12Device> = None;
            agility::create_device(&self.adapter, Some(&mut device)).map_err(|e| format!("Unable to create ID3D12Device: {e}"))?;
            let device = device.ok_or("Unable to create ID3D12Device")?;
            keep_device(&device);
            // DIRECT, so swapchains can present from the same queue; then the extra queues at
            // their physical indices (`COMPUTE`, `COPY`).
            let main = Queue::new(&device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let compute = Queue::new(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let copy = Queue::new(&device, D3D12_COMMAND_LIST_TYPE_COPY)?;
            self.assemble(device, [main, compute, copy], QueueLock::new())
        }
    }

    /// The logical device over `device` and its DIRECT, COMPUTE and COPY `queues`, this copy's
    /// own or another copy's (`adopt`, with that copy's `lock`).
    unsafe fn assemble(&self, device: ID3D12Device, queues: [Queue; 3], lock: QueueLock) -> std::result::Result<Logical, String> {
        unsafe {
            let event = CreateEventW(None, false, false, None).map_err(|e| e.to_string())?;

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
            let sm_ok = device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut shader_model as *mut _ as *mut _, std::mem::size_of_val(&shader_model) as u32)
                .is_ok();
            let sm66 = sm_ok && shader_model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            // Shader Model 6.9 (newer than these headers): asked apart, since a runtime that
            // does not know 6.9 refuses the question instead of answering lower.
            let mut shader_model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(0x69) };
            let sm69 = sm66
                && device
                    .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut shader_model as *mut _ as *mut _, std::mem::size_of_val(&shader_model) as u32)
                    .is_ok()
                && shader_model.HighestShaderModel.0 >= 0x69;
            let mut options7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mesh_shader = sm_ok
                && shader_model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_5.0
                && device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &mut options7 as *mut _ as *mut _, std::mem::size_of_val(&options7) as u32)
                    .is_ok()
                && options7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0
                && device.cast::<ID3D12Device2>().is_ok();
            let mut options6 = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
            let shading_rates = (device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS6, &mut options6 as *mut _ as *mut _, std::mem::size_of_val(&options6) as u32).is_ok()
                && options6.VariableShadingRateTier.0 >= D3D12_VARIABLE_SHADING_RATE_TIER_1.0)
                .then(|| {
                    use crate::ShadingRate as R;
                    let mut rates = vec![R::R1x1, R::R1x2, R::R2x1, R::R2x2];
                    if options6.AdditionalShadingRatesSupported.as_bool() {
                        rates.extend([R::R2x4, R::R4x2, R::R4x4]);
                    }
                    let image = options6.VariableShadingRateTier.0 >= D3D12_VARIABLE_SHADING_RATE_TIER_2.0 && options6.ShadingRateImageTileSize > 0;
                    // Multisampled: a coarse pixel holds 16 samples at most (the D3D12 VRS spec's
                    // table of rates by sample count).
                    let at = |samples: u32| rates.iter().filter(|r| r.size().0 * r.size().1 * samples <= 16).fold(0, |bits, r| bits | 1 << r.index());
                    crate::ShadingRateLimits {
                        rates: at(1),
                        image,
                        image_tile_size: if image { options6.ShadingRateImageTileSize } else { 0 },
                        multisampled_rates: [at(2), at(4), at(8)],
                    }
                });
            let mut options5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            let raytracing = device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &mut options5 as *mut _ as *mut _, std::mem::size_of_val(&options5) as u32)
                .is_ok()
                && options5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
            // The driver's first ray tracing call on a device, made here under the driver lock
            // both callers hold: NVIDIA sets up state shared with its Vulkan driver in it, and
            // deadlocks against a `vkCreateDevice` on another thread (each driver holds its
            // lock and waits for the other's). Later calls do not (driver 610.88, RTX 3070).
            if raytracing {
                if let Ok(device5) = device.cast::<ID3D12Device5>() {
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
                        NumDescs: 0,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
                    };
                    let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild);
                }
            }
            // D3D12_RAYTRACING_TIER_1_2 (DXR 1.2: opacity micromaps), newer than these headers.
            let opacity_micromap = raytracing && options5.RaytracingTier.0 >= 12;
            // Shader Execution Reordering: Shader Model 6.9, and a device whose
            // `dx::MaybeReorderThread` reorders (D3D12_FEATURE_D3D12_OPTIONS22, newer than
            // these headers; elsewhere the call is valid and does nothing).
            #[repr(C)]
            #[derive(Default)]
            struct Options22 {
                shader_execution_reordering_actually_reorders: windows::core::BOOL,
                create_byte_offset_views_supported: windows::core::BOOL,
                max_1d_dispatch_size: u32,
                max_1d_dispatch_mesh_size: u32,
            }
            let mut options22 = Options22::default();
            // Tier 1.2 has hit objects whether they reorder or not.
            let sm69_reorder = raytracing && sm69 && options5.RaytracingTier.0 >= 12;
            let hit_objects = sm69_reorder && !crate::shaders::hit_object::turned_off();
            let shader_execution_reordering = sm69_reorder
                && device.CheckFeatureSupport(D3D12_FEATURE(65), &mut options22 as *mut _ as *mut _, std::mem::size_of_val(&options22) as u32).is_ok()
                && options22.shader_execution_reordering_actually_reorders.as_bool();
            let mut options13 = D3D12_FEATURE_DATA_D3D12_OPTIONS13::default();
            let unrestricted_copy_offsets = device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &mut options13 as *mut _ as *mut _, std::mem::size_of_val(&options13) as u32)
                .is_ok()
                && options13.UnrestrictedBufferTextureCopyPitchSupported.as_bool();
            let mut options4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            let shader_16bit = sm_ok
                && shader_model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_2.0
                && device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &mut options4 as *mut _ as *mut _, std::mem::size_of_val(&options4) as u32)
                    .is_ok()
                && options4.Native16BitShaderOpsSupported.as_bool();
            let mut options1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            let int64_ops = device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &mut options1 as *mut _ as *mut _, std::mem::size_of_val(&options1) as u32)
                .is_ok()
                && options1.Int64ShaderOps.as_bool();
            let mut options11 = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
            let int64_atomics = sm66
                && int64_ops
                && device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS11, &mut options11 as *mut _ as *mut _, std::mem::size_of_val(&options11) as u32)
                    .is_ok()
                && options11.AtomicInt64OnDescriptorHeapResourceSupported.as_bool();
            let mut options9 = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
            let int64_atomics_shared = int64_atomics
                && device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &mut options9 as *mut _ as *mut _, std::mem::size_of_val(&options9) as u32)
                    .is_ok()
                && options9.AtomicInt64OnGroupSharedSupported.as_bool();
            let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
            let resource_address_bits = match device.CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &mut va as *mut _ as *mut _, std::mem::size_of_val(&va) as u32) {
                Ok(()) if va.MaxGPUVirtualAddressBitsPerResource >= 31 => va.MaxGPUVirtualAddressBitsPerResource.min(63),
                _ => 31,
            };
            let mut options3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
            let (write_buffer_immediate, copy_timestamps) = if device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &mut options3 as *mut _ as *mut _, std::mem::size_of_val(&options3) as u32)
                .is_ok()
            {
                (options3.WriteBufferImmediateSupportFlags, options3.CopyQueueTimestampQueriesSupported.as_bool())
            } else {
                options3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
                (D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT, false)
            };
            // An adopted debug device (the cast fails on others) uses the exporter's queue only to
            // keep its own probes quiet (`with_ray_query_omm_flag`): the exporter reports.
            let info_queue = if self.debug || self.adopted { device.cast::<ID3D12InfoQueue>().ok() } else { None };
            // Not on another copy's device: that copy keeps the file.
            let pipeline_library = if self.pipeline_cache && !self.adopted { PipelineLibrary::open(&self.adapter, &device, info_queue.as_ref()) } else { None };
            Ok(Logical {
                pipeline_library,
                cbv_srv_uav_increment: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                sampler_increment: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
                tiled_resources: options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_1.0,
                raytracing,
                opacity_micromap,
                software: !self.info.is_hardware,
                unused_blas: Mutex::default(),
                shader_execution_reordering,
                hit_objects,
                ray_query_omm_flags: Default::default(),
                bindless: sm66 && options.ResourceBindingTier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0,
                binding_tier: options.ResourceBindingTier.0,
                resource_address_bits,
                dispatch_signature: dispatch_signature.ok_or("Unable to create Command Signature")?,
                draw_signatures: Mutex::default(),
                mesh_shader,
                shading_rates,
                view_instancing: options3.ViewInstancingTier.0 > D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED.0 && device.cast::<ID3D12Device2>().is_ok(),
                conservative_raster: options.ConservativeRasterizationTier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED,
                depth_bounds: {
                    let mut options2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
                    device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &mut options2 as *mut _ as *mut _, std::mem::size_of_val(&options2) as u32).is_ok()
                        && options2.DepthBoundsTestSupported.as_bool()
                        && device.cast::<ID3D12Device2>().is_ok()
                },
                unrestricted_copy_offsets,
                shader_16bit,
                int64_ops,
                int64_atomics,
                int64_atomics_shared,
                info_queue,
                device,
                queues: queues.into(),
                queue_lock: lock,
                write_buffer_immediate,
                copy_timestamps,
                event,
                garbage: Mutex::default(),
                names_used: AtomicBool::new(false),
                _driver_release: super::DriverRelease,
            })
        }
    }
}

impl DeviceImpl for D3d12Device {
    fn save_pipeline_cache(&self) -> bool {
        matches!(self.logical.get(), Some(Ok(l)) if l.pipeline_library.as_ref().is_some_and(PipelineLibrary::save))
    }
    fn backend(&self) -> BackendKind {
        BackendKind::D3D12
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        let l = self.logical().ok();
        Capabilities {
            compute: true,
            heaps: true,
            sparse: l.as_ref().is_some_and(|l| l.tiled_resources),
            bindless: l.as_ref().is_some_and(|l| l.bindless),
            push_constants: true,
            typed_buffers: true,
            texture1d: true,
            swapchain: true,
            raytracing: l.as_ref().is_some_and(|l| l.raytracing),
            raytracing_pipeline: l.as_ref().is_some_and(|l| l.raytracing),
            opacity_micromap: l.as_ref().is_some_and(|l| l.opacity_micromap),
            cluster_acceleration: false,
            // Shader Model 6.9: the Agility SDK (`COMPUSHADY_D3D12_SDK`, see agility.rs).
            shader_execution_reordering: l.as_ref().is_some_and(|l| l.shader_execution_reordering),
            hit_objects: l.as_ref().is_some_and(|l| l.hit_objects),
            rasterizer: true,
            mesh_shader: l.as_ref().is_some_and(|l| l.mesh_shader),
            // Every D3D12 device blends with a second pixel shader output (on target 0).
            dual_source_blending: true,
            shader_16bit: l.as_ref().is_some_and(|l| l.shader_16bit),
            timestamps: l.is_some(),
            reusable_lists: true,
            int64_atomics: l.as_ref().is_some_and(|l| l.int64_atomics),
            int64_atomics_shared: l.as_ref().is_some_and(|l| l.int64_atomics_shared),
            int64_atomics_min_max: l.as_ref().is_some_and(|l| l.int64_atomics),
            // Every D3D12 device has COMPUTE and COPY queues; the driver decides how much they
            // overlap (spec 2026-12-02-async-queues §3.3, §6.1). Copy lists write timestamps
            // into a second, COPY_QUEUE_TIMESTAMP heap of each set (§5).
            async_compute: l.is_some(),
            copy_queue: l.is_some(),
            copy_timestamps: l.as_ref().is_some_and(|l| l.copy_timestamps),
            // Root CBVs (`D3d12Compute::build`).
            dynamic_constant_buffers: l.is_some(),
            // TLAS SRVs in a shader-visible heap are standard; heaps need bindless.
            heap_acceleration_structures: l.as_ref().is_some_and(|l| l.raytracing && l.bindless),
            // Committed resources in SHARED heaps and CreateSharedHandle: every D3D12 device.
            shared_memory: l.is_some(),
            shared_fences: l.is_some(),
            draw_indirect_count: self.draw_indirect_count(),
            vertex_buffers: true,
            shading_rate: l.as_ref().is_some_and(|l| l.shading_rates.is_some()),
            shading_rate_image: l.as_ref().is_some_and(|l| l.shading_rates.is_some_and(|s| s.image)),
            max_views: if l.as_ref().is_some_and(|l| l.view_instancing) { D3D12_MAX_VIEW_INSTANCE_COUNT } else { 0 },
            depth_clamp: true,
            conservative_rasterization: l.as_ref().is_some_and(|l| l.conservative_raster),
            depth_bounds: l.as_ref().is_some_and(|l| l.depth_bounds),
            occlusion_queries: true,
            pipeline_statistics: true,
            tessellation: true,
            density_map: false,
            frame_pacing: true,
            cross_device_buffers: false,
        }
    }
    fn int64_ops(&self) -> bool {
        self.logical().is_ok_and(|l| l.int64_ops)
    }
    fn limits(&self) -> crate::Limits {
        // The D3D12 hardware constants of the device's resource binding tier. Tier 1 devices cap
        // the SRVs of a stage at 128, the UAVs at 64 and the samplers at 16; tier 2 lifts the SRVs
        // and the samplers (2048, the heap's size); tier 3 lifts the UAVs. The "unlimited" counts
        // are bounded by the 1,000,000 descriptors of a shader visible heap.
        let tier = self.logical().map_or(1, |l| l.binding_tier);
        crate::Limits {
            max_texture_2d: D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION,
            max_texture_array_layers: D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION,
            // MaxGPUVirtualAddressBitsPerResource; views are limited apart (see MAX_VIEW_BYTES).
            max_buffer_size: self.logical().map_or(1 << 31, |l| 1u64 << l.resource_address_bits),
            max_structured_buffer_range: MAX_VIEW_BYTES,
            max_texel_buffer_elements: MAX_TEXELS,
            max_constant_buffer_range: MAX_CBV_BYTES,
            max_color_targets: D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT,
            max_color_target_bytes_per_sample: 64,
            max_compute_workgroup_size_x: D3D12_CS_THREAD_GROUP_MAX_X,
            max_compute_workgroups_per_dimension: D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION,
            max_srv_per_stage: if tier >= 2 { 1_000_000 } else { 128 },
            max_uav_per_stage: if tier >= 3 { 1_000_000 } else { 64 },
            max_samplers_per_stage: if tier >= 2 { 2048 } else { 16 },
            // Views start at a whole element (FirstElement); raw views at 16 bytes.
            min_buffer_view_offset_alignment: 16,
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
    fn export_native(&self) -> Result<crate::NativeDevice> {
        let l = self.logical()?;
        let mut handles = [0u64; 8];
        handles[0] = l.device.as_raw() as usize as u64;
        for (i, q) in l.queues.iter().enumerate() {
            handles[1 + i] = q.queue.as_raw() as usize as u64;
        }
        Ok(crate::NativeDevice { version: crate::NATIVE_VERSION, backend: crate::NATIVE_BACKEND_D3D12, handles, features: 0, queue_lock: l.queue_lock.native() })
    }
    unsafe fn adopt_buffer(&self, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::adopt_buffer(self.logical()?, native, desc)?))
    }
    unsafe fn adopt_texture(&self, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::adopt_texture(self.logical()?, native, desc)?))
    }
    unsafe fn adopt_accel(&self, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { raytracing::D3d12AccelerationStructure::adopt(self.logical()?, native, tlas)? }))
    }
    unsafe fn import_buffer(&self, shared: &crate::SharedMemory, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::import_buffer(self.logical()?, shared, desc)?))
    }
    unsafe fn import_texture(&self, shared: &crate::SharedMemory, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::import_texture(self.logical()?, shared, desc)?))
    }
    fn create_shared_fence(&self, initial: u64) -> Result<Arc<dyn super::TimelineImpl>> {
        Ok(Arc::new(timeline::D3d12Timeline::create(self.logical()?, initial)?))
    }
    unsafe fn import_fence(&self, shared: &crate::SharedFence) -> Result<Arc<dyn super::TimelineImpl>> {
        Ok(Arc::new(unsafe { timeline::D3d12Timeline::import(self.logical()?, shared)? }))
    }
    fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn super::TimelineImpl, value: u64) -> Result<()> {
        self.logical()?.queue_wait_fence(q, fence, value)
    }
    fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn super::TimelineImpl, value: u64) -> Result<()> {
        self.logical()?.queue_signal_fence(q, fence, value)
    }
    /// The queue lock, until the result drops: a recorded body and its settle tail go to the
    /// queue back to back (ruling R3). Each submit inside takes the queue's own mutex after it,
    /// the order of every submit (`submit_segments`).
    fn hold_queue(&self, q: QueueIndex) -> Option<Box<dyn super::QueueHold + '_>> {
        let Some(Ok(l)) = self.logical.get() else { return None };
        l.queues.get(q)?;
        Some(Box::new(l.queue_lock.hold()))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        self.logical().map_or_else(|_| FormatCaps::default(), |logical| resource::format_caps(&logical, format))
    }
    fn sample_counts(&self, format: Format) -> u32 {
        self.logical().map_or(0, |logical| resource::sample_counts(&logical, format))
    }
    fn can_resolve(&self, format: Format) -> bool {
        self.logical().is_ok_and(|logical| resource::can_resolve(&logical, format))
    }
    fn buffer_copy_offset_alignment(&self) -> u64 {
        // CopyTextureRegion's placed footprints start at multiples of 512, unless the device has
        // unrestricted buffer-texture copies (OPTIONS13). Row pitches stay 256-aligned either way.
        if self.logical().is_ok_and(|l| l.unrestricted_copy_offsets) { 1 } else { D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64 }
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        Ok(Arc::new(compute::D3d12Sampler::new(desc)))
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Ok(Arc::new(compute::D3d12Compute::new(self.logical()?, shader, desc)?))
    }
    fn create_rasterizer(&self, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Ok(Arc::new(compute::D3d12Compute::new_graphics(self.logical()?, compute::GraphicsStages::Vertex(vs), ps, desc)?))
    }
    fn create_tessellation_rasterizer(&self, vs: &ShaderBlob, hull: &ShaderBlob, domain: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Ok(Arc::new(compute::D3d12Compute::new_graphics(self.logical()?, compute::GraphicsStages::Tessellated(vs, hull, domain), ps, desc)?))
    }
    /// ExecuteIndirect always takes a count buffer.
    fn draw_indirect_count(&self) -> bool {
        true
    }
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages) {
        // Copied into the list's patch slot (spec 2026-12-02 §4.1, §5).
        (crate::tracker::Access::CopySrc, crate::tracker::Stages::TRANSFER)
    }
    fn shading_rate_limits(&self) -> Option<crate::ShadingRateLimits> {
        self.logical().ok().and_then(|l| l.shading_rates)
    }
    fn create_shading_rate_image(&self, width: u32, height: u32) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::D3d12Resource::new_shading_rate_image(self.logical()?, width, height)?))
    }
    fn mesh_shader_limits(&self) -> Option<crate::MeshShaderLimits> {
        // Fixed by the D3D12 mesh shader spec.
        self.logical().ok().filter(|l| l.mesh_shader).map(|_| crate::MeshShaderLimits {
            max_threads_per_group: 128,
            max_output_vertices: 256,
            max_output_primitives: 256,
            max_payload_size: 16384,
            max_groups_per_dimension: [65535; 3],
            max_groups_total: 1 << 22,
            indirect_count: true,
        })
    }
    fn create_mesh_rasterizer(
        &self,
        amplification: Option<&ShaderBlob>,
        ms: &ShaderBlob,
        ps: &ShaderBlob,
        desc: &RasterizerDescImpl<'_>,
    ) -> Result<Arc<dyn RasterizerImpl>> {
        let logical = self.logical()?;
        if !logical.mesh_shader {
            return Err(Error::Unsupported("mesh shaders on this D3D12 device".into()));
        }
        Ok(Arc::new(compute::D3d12Compute::new_graphics(logical, compute::GraphicsStages::Mesh(amplification, ms), ps, desc)?))
    }
    fn create_descriptor_heap(&self, resources: u32, samplers: u32) -> Result<Arc<dyn super::DescriptorHeapImpl>> {
        Ok(Arc::new(heap::D3d12DescriptorHeap::new(self.logical()?, resources, samplers)?))
    }
    fn create_raytracer(&self, library: &ShaderBlob, desc: &super::RayTracerDescImpl<'_>) -> Result<Arc<dyn super::RayTracerImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (DXR) on this device".into()));
        }
        Ok(Arc::new(compute::D3d12Compute::new_raytracing(logical, library, desc)?))
    }
    fn create_blas(&self, desc: &crate::BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (DXR tier 1.1) on this device".into()));
        }
        Ok(Arc::new(raytracing::D3d12AccelerationStructure::new_blas(logical, desc)?))
    }
    fn create_micromap(&self, usage: &[crate::MicromapUsage]) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        if !logical.opacity_micromap {
            return Err(Error::Unsupported("opacity micromaps (DXR tier 1.2) on this device".into()));
        }
        Ok(Arc::new(raytracing::D3d12AccelerationStructure::new_micromap(logical, usage)?))
    }
    fn create_blas_with_micromaps(&self, desc: &crate::BlasDesc<'_>, micromaps: &[Option<super::BlasMicromapImpl<'_>>]) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        if !logical.opacity_micromap {
            return Err(Error::Unsupported("opacity micromaps (DXR tier 1.2) on this device".into()));
        }
        Ok(Arc::new(raytracing::D3d12AccelerationStructure::new_blas_with_micromaps(logical, desc, micromaps)?))
    }
    fn compact_blases(&self, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        raytracing::D3d12AccelerationStructure::compact(&self.logical()?, blases)
    }
    fn trim_scratch(&self) -> Result<u64> {
        Ok(self.logical()?.trim_scratch())
    }
    fn create_tlas(&self, desc: &crate::TlasDesc) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (DXR tier 1.1) on this device".into()));
        }
        Ok(Arc::new(raytracing::D3d12AccelerationStructure::new_tlas(logical, desc)?))
    }
    fn create_tlas_instances(&self, max: u32) -> Result<Arc<dyn super::TlasInstancesImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (DXR tier 1.1) on this device".into()));
        }
        Ok(Arc::new(raytracing::D3d12TlasInstances::new(logical, max)?))
    }
    unsafe fn create_swapchain(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Arc<dyn super::SwapchainImpl>> {
        Ok(Arc::new(swapchain::D3d12Swapchain::new(self.logical()?, window, desc)?))
    }
    unsafe fn surface_formats(&self, _display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, crate::ColorSpace)>> {
        swapchain::surface_formats(window)
    }
    unsafe fn surface_present_modes(&self, _display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<crate::PresentMode>> {
        swapchain::surface_present_modes(window)
    }

    fn create_command_list(&self, desc: &super::CommandListImplDesc) -> Result<Box<dyn super::CommandListImpl>> {
        let queue = match desc.kind {
            crate::QueueKind::Main => MAIN,
            crate::QueueKind::Compute => COMPUTE,
            crate::QueueKind::Copy => COPY,
        };
        Ok(Box::new(command_list::D3d12CommandList::new(self.logical()?, queue)?))
    }

    /// Every D3D12 device has the three queues: answered without creating the device, or
    /// `Device::discover` would create one on every adapter (and `Device::best` destroy all
    /// but one, which can hang in the driver on a GPU listed twice).
    fn queue(&self, kind: crate::QueueKind) -> Option<Arc<dyn super::QueueImpl>> {
        match kind {
            crate::QueueKind::Main => None,
            crate::QueueKind::Compute => Some(Arc::new(D3d12Queue { index: COMPUTE })),
            crate::QueueKind::Copy => Some(Arc::new(D3d12Queue { index: COPY })),
        }
    }

    fn set_queue_label(&self, queue: QueueIndex, label: &str) {
        if let Some(q) = self.logical().ok().as_ref().and_then(|l| l.queues.get(queue)) {
            set_name(&q.queue, label);
        }
    }

    fn debug_queue_label(&self, queue: QueueIndex) -> Option<String> {
        get_name(&self.logical().ok()?.queues.get(queue)?.queue)
    }

    #[allow(private_interfaces)]
    fn cross_queue(
        &self,
        list: Option<&dyn std::any::Any>,
        resource: &dyn ResourceImpl,
        _sub: crate::tracker::Sub,
        before: crate::tracker::State,
        from: QueueIndex,
        after: crate::tracker::State,
        to: QueueIndex,
    ) -> CrossQueue {
        match self.logical() {
            Ok(l) => command_list::cross_queue(list, resource, before, l.list_type(from), after, l.list_type(to)),
            Err(_) => CrossQueue::Same,
        }
    }

    fn create_video_encoder(&self, desc: &crate::VideoEncoderDesc) -> Result<Arc<dyn super::VideoEncoderImpl>> {
        Ok(Arc::new(video::D3d12VideoEncoder::new(self.logical()?, desc)?))
    }
    fn create_video_decoder(&self, desc: &crate::VideoDecoderDesc) -> Result<Arc<dyn super::VideoDecoderImpl>> {
        Ok(Arc::new(video_decode::D3d12VideoDecoder::new(self.logical()?, desc)?))
    }

    fn create_timestamps(&self, count: u32) -> Result<Arc<dyn super::TimestampsImpl>> {
        let l = self.logical()?;
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { l.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap) }.map_err(hr("Unable to create a timestamp query heap"))?;
        Ok(Arc::new(D3d12Timestamps { heap: heap.ok_or_else(|| Error::Backend("Unable to create a timestamp query heap".into()))?, copy: Mutex::default(), label: Mutex::default(), count }))
    }

    fn create_queries(&self, kind: crate::QueryKind, count: u32) -> Result<Arc<dyn super::QueriesImpl>> {
        let l = self.logical()?;
        let ty = match kind {
            crate::QueryKind::Occlusion => D3D12_QUERY_HEAP_TYPE_OCCLUSION,
            crate::QueryKind::PipelineStatistics => D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { l.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: ty, Count: count, NodeMask: 0 }, &mut heap) }.map_err(hr("Unable to create a query heap"))?;
        Ok(Arc::new(D3d12Queries { heap: heap.ok_or_else(|| Error::Backend("Unable to create a query heap".into()))?, kind }))
    }

    fn timestamp_period_ns(&self) -> f64 {
        self.queue_timestamp_period_ns(MAIN)
    }

    /// Each queue's own frequency (`GetTimestampFrequency`); the COPY queue's only where copy
    /// lists write timestamps.
    fn queue_timestamp_period_ns(&self, queue: QueueIndex) -> f64 {
        let Ok(l) = self.logical() else { return 0.0 };
        if queue == COPY && !l.copy_timestamps {
            return 0.0;
        }
        l.queues.get(queue).and_then(|q| unsafe { q.queue.GetTimestampFrequency() }.ok()).filter(|f| *f > 0).map_or(0.0, |f| 1e9 / f as f64)
    }

    fn lost_reason(&self) -> Option<String> {
        self.logical.get().and_then(|l| l.as_ref().ok()).and_then(|l| l.removed())
    }

    fn specific_lost_reason(&self, reason: String) -> String {
        specific_reason(reason, self.lost_reason())
    }

    fn completed(&self, queue: QueueIndex) -> u64 {
        self.logical.get().and_then(|l| l.as_ref().ok()).map_or(0, |l| l.completed(queue))
    }

    fn lost_info(&self) -> super::LostInfo {
        match self.logical.get().and_then(|l| l.as_ref().ok()) {
            Some(l) if self.breadcrumbs => dred_info(&l.device),
            _ => super::LostInfo::default(),
        }
    }

    fn breadcrumb_kind(&self) -> &'static str {
        if self.breadcrumbs { "dred" } else { "none" }
    }

    fn debug_messages(&self) -> Vec<String> {
        let Ok(l) = self.logical() else { return Vec::new() };
        let Some(q) = l.info_queue.as_ref().filter(|_| self.debug) else { return Vec::new() };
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
                    if m.ID == D3D12_MESSAGE_ID_CREATEDEVICE_DEBUG_LAYER_STARTUP_OPTIONS {
                        // "GPU-based validation is enabled": a notice, not a finding.
                        continue;
                    }
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    // As the debug layer prints them ("D3D12 ERROR: ..."), so they can be told apart.
                    let severity = match m.Severity {
                        D3D12_MESSAGE_SEVERITY_CORRUPTION => "CORRUPTION",
                        D3D12_MESSAGE_SEVERITY_ERROR => "ERROR",
                        D3D12_MESSAGE_SEVERITY_WARNING => "WARNING",
                        D3D12_MESSAGE_SEVERITY_INFO => "INFO",
                        _ => "MESSAGE",
                    };
                    out.push(format!("D3D12 {severity}: {} [id {}]", String::from_utf8_lossy(text), m.ID.0));
                }
            }
            q.ClearStoredMessages();
        }
        out
    }
}

/// A wide string DRED hands out ("" for null).
fn wide_str(p: windows::core::PCWSTR) -> String {
    if p.is_null() { String::new() } else { unsafe { p.to_string() }.unwrap_or_default() }
}

/// DRED's view of a removed device: the operations of the list it was executing, replayed into
/// groups, and the page fault with the resources around it. Before a removal (the test hook)
/// DRED has no output, and this is empty.
fn dred_info(device: &ID3D12Device) -> super::LostInfo {
    let Ok(dred) = device.cast::<ID3D12DeviceRemovedExtendedData2>() else {
        return super::LostInfo { details: "DRED is not available on this device".into(), ..Default::default() };
    };
    let mut info = super::LostInfo::default();
    if let Ok(out) = unsafe { dred.GetAutoBreadcrumbsOutput1() } {
        let mut nodes = Vec::new();
        let mut node = out.pHeadAutoBreadcrumbNode;
        while !node.is_null() {
            // SAFETY: DRED's output lives as long as the device.
            nodes.push(unsafe { &*node });
            node = unsafe { (*node).pNext };
        }
        let last_of = |n: &D3D12_AUTO_BREADCRUMB_NODE1| if n.pLastBreadcrumbValue.is_null() { 0 } else { (unsafe { *n.pLastBreadcrumbValue }) as usize };
        let shape: Vec<(usize, usize)> = nodes.iter().map(|n| (last_of(n), n.BreadcrumbCount as usize)).collect();
        if let Some(i) = pick_dred_node(&shape) {
            let n = nodes[i];
            let (last, count) = shape[i];
            let ops = if n.pCommandHistory.is_null() { &[][..] } else { unsafe { std::slice::from_raw_parts(n.pCommandHistory, count) } };
            let contexts: std::collections::HashMap<u32, String> = if n.pBreadcrumbContexts.is_null() {
                Default::default()
            } else {
                unsafe { std::slice::from_raw_parts(n.pBreadcrumbContexts, n.BreadcrumbContextsCount as usize) }.iter().map(|c| (c.BreadcrumbIndex, wide_str(c.pContextString))).collect()
            };
            let (stack, completed) = dred_groups(ops, last, &contexts);
            let list = wide_str(n.pCommandListDebugNameW);
            let window = dred_window(ops.len(), last);
            let mut history = Vec::with_capacity(window.len() + 2);
            if window.start > 0 {
                history.push(format!("       ({} earlier operations)", window.start));
            }
            for i in window.clone() {
                let mark = if i < last { "  done" } else if i == last { "->    " } else { "      " };
                let context = contexts.get(&(i as u32)).map(|c| format!(" '{c}'")).unwrap_or_default();
                history.push(format!("{mark} {}{context}", dred_op_name(ops[i])));
            }
            if window.end < ops.len() {
                history.push(format!("       ({} later operations)", ops.len() - window.end));
            }
            info.details = format!("DRED: list '{list}' completed {last} of {count} operations ({} lists in the output):\n{}", nodes.len(), history.join("\n"));
            info.groups = Some((list, stack, completed));
        }
    }
    let mut fault = D3D12_DRED_PAGE_FAULT_OUTPUT2::default();
    if unsafe { dred.GetPageFaultAllocationOutput2(&mut fault) }.is_ok() && fault.PageFaultVA != 0 {
        info.fault_address = Some(fault.PageFaultVA);
        for head in [fault.pHeadExistingAllocationNode, fault.pHeadRecentFreedAllocationNode] {
            let mut a = head;
            while !a.is_null() {
                let node = unsafe { &*a };
                let name = wide_str(node.ObjectNameW);
                if !name.is_empty() {
                    info.fault_resources.push(name);
                }
                a = node.pNext;
            }
        }
    }
    info
}

/// The name of a DRED operation, for the history in `details` (the number for the rarer ones).
fn dred_op_name(op: D3D12_AUTO_BREADCRUMB_OP) -> String {
    let name = match op {
        D3D12_AUTO_BREADCRUMB_OP_SETMARKER => "SetMarker",
        D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT => "BeginEvent",
        D3D12_AUTO_BREADCRUMB_OP_ENDEVENT => "EndEvent",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED => "DrawInstanced",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED => "DrawIndexedInstanced",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT => "ExecuteIndirect",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCH => "Dispatch",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS => "DispatchRays",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH => "DispatchMesh",
        D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION => "CopyBufferRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION => "CopyTextureRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE => "CopyResource",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE => "ResolveSubresource",
        D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW => "ClearRenderTargetView",
        D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW => "ClearUnorderedAccessView",
        D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW => "ClearDepthStencilView",
        D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER => "ResourceBarrier",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA => "ResolveQueryData",
        D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE => "BuildRaytracingAccelerationStructure",
        _ => return format!("op {}", op.0),
    };
    name.to_string()
}

/// Operations shown in `details` on each side of the first one not completed.
const DRED_CONTEXT_OPS: usize = 16;

/// Bytes a buffer SRV or UAV can show. D3D12 documents no limit, but HLSL addresses
/// `ByteAddressBuffer` with 32-bit byte offsets and `GetDimensions` returns 32-bit sizes, and on
/// an RTX 3070 a view of 2^32 bytes or more silently drops the accesses past 4 GiB (a renderer
/// lost them with a 4,140 MiB `StructuredBuffer`) while one of 2^32 - 4 bytes works.
pub(crate) const MAX_VIEW_BYTES: u64 = u32::MAX as u64;
/// Texels of a typed buffer view: `D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP` (2^27), the
/// count every D3D12 device supports (the runtime does not check it).
pub(crate) const MAX_TEXELS: u32 = 1 << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
/// Bytes of a CBV: `D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT` vectors of 16 bytes (64 KiB).
pub(crate) const MAX_CBV_BYTES: u32 = D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT * 16;

/// The operations of a `len`-long history shown in `details`: up to `DRED_CONTEXT_OPS` before
/// the first one not completed (`last`), it, and up to `DRED_CONTEXT_OPS` after it.
pub(crate) fn dred_window(len: usize, last: usize) -> std::ops::Range<usize> {
    let last = last.min(len);
    last.saturating_sub(DRED_CONTEXT_OPS)..(last + DRED_CONTEXT_OPS + 1).min(len)
}

/// The node DRED was executing (review M-14): the first one part way through
/// (`0 < last < count`), else the first not finished. `nodes` holds `(last, count)` in list order.
pub(crate) fn pick_dred_node(nodes: &[(usize, usize)]) -> Option<usize> {
    nodes.iter().position(|&(last, count)| 0 < last && last < count).or_else(|| nodes.iter().position(|&(last, count)| last < count))
}

/// Replay the first `last` operations: the open event stack and the last completed event or
/// marker (Q11).
pub(crate) fn dred_groups(ops: &[D3D12_AUTO_BREADCRUMB_OP], last: usize, contexts: &std::collections::HashMap<u32, String>) -> (Vec<String>, Option<String>) {
    let (mut stack, mut completed) = (Vec::<String>::new(), None);
    for (i, op) in ops[..last.min(ops.len())].iter().enumerate() {
        let text = contexts.get(&(i as u32)).cloned().unwrap_or_default();
        if *op == D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT {
            stack.push(text);
        } else if *op == D3D12_AUTO_BREADCRUMB_OP_ENDEVENT {
            completed = stack.pop();
        } else if *op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER {
            completed = Some(text);
        }
    }
    (stack, completed)
}

#[cfg(test)]
mod queue_lock_tests {
    /// Every queue call holds the queue lock (spec 2026-12-08-native-adopt §4.1): the function
    /// that makes it takes it, asserts its caller did, or makes it in `queue_op`, which takes it.
    #[test]
    fn every_queue_call_holds_the_lock() {
        let calls = [".ExecuteCommandLists(", ".Signal(", ".Wait(", ".UpdateTileMappings("];
        for (name, src) in [
            ("mod.rs", include_str!("mod.rs")),
            ("resource.rs", include_str!("resource.rs")),
            ("command_list.rs", include_str!("command_list.rs")),
            ("video.rs", include_str!("video.rs")),
            ("video_decode.rs", include_str!("video_decode.rs")),
            ("swapchain.rs", include_str!("swapchain.rs")),
        ] {
            let lines: Vec<&str> = src.lines().collect();
            for (i, l) in lines.iter().enumerate() {
                if l.trim_start().starts_with("//") || l.contains('"') || !l.contains("queue.") || !calls.iter().any(|c| l.contains(c)) {
                    continue;
                }
                let start = lines[..i].iter().rposition(|p| p.contains("fn ")).unwrap_or(0);
                assert!(lines[start..i].iter().any(|p| p.contains("queue_lock.hold()") || p.contains("queue_lock.held()") || p.contains(".queue_op(|")), "{name}:{} calls a queue without the queue lock", i + 1);
            }
        }
    }
}

#[cfg(test)]
mod dred_tests {
    use super::*;

    #[test]
    fn a_removed_call_takes_the_devices_reason() {
        let removed = || "DXGI_ERROR_DEVICE_REMOVED".to_string();
        assert_eq!(specific_reason(removed(), Some("DXGI_ERROR_DEVICE_HUNG".into())), "DXGI_ERROR_DEVICE_HUNG");
        assert_eq!(specific_reason(removed(), Some(removed())), removed());
        // The device does not say (not removed, or not open): the call's reason stays.
        assert_eq!(specific_reason(removed(), None), removed());
        // A call that already names the cause, and the test hook's text, are kept.
        assert_eq!(specific_reason("DXGI_ERROR_DEVICE_RESET".into(), Some("DXGI_ERROR_DEVICE_HUNG".into())), "DXGI_ERROR_DEVICE_RESET");
        assert_eq!(specific_reason("test hook".into(), None), "test hook");
    }

    #[test]
    fn the_partly_done_node_is_picked() {
        // A finished list, the hung one (3 of 9 done), one queued behind it.
        assert_eq!(pick_dred_node(&[(5, 5), (3, 9), (0, 4)]), Some(1));
        assert_eq!(pick_dred_node(&[(5, 5), (0, 4), (0, 2)]), Some(1));
        assert_eq!(pick_dred_node(&[(5, 5)]), None);
    }

    #[test]
    fn details_show_a_window_around_the_failure() {
        assert_eq!(dred_window(9, 3), 0..9);
        assert_eq!(dred_window(5000, 2000), 1984..2017);
        assert_eq!(dred_window(5000, 4995), 4979..5000);
        assert_eq!(dred_window(40, 99), 24..40);
    }

    #[test]
    fn the_replay_gives_open_groups_and_the_last_completed() {
        let (b, e, m, d) = (D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT, D3D12_AUTO_BREADCRUMB_OP_ENDEVENT, D3D12_AUTO_BREADCRUMB_OP_SETMARKER, D3D12_AUTO_BREADCRUMB_OP_DISPATCH);
        let ops = [b, b, m, d, e, b, d, e, e];
        let contexts: std::collections::HashMap<u32, String> = [(0, "frame"), (1, "shadows"), (2, "cascade 0 done"), (5, "lighting")].into_iter().map(|(i, s)| (i, s.to_string())).collect();
        assert_eq!(dred_groups(&ops, 3, &contexts), (vec!["frame".to_string(), "shadows".to_string()], Some("cascade 0 done".to_string())));
        assert_eq!(dred_groups(&ops, 6, &contexts), (vec!["frame".to_string(), "lighting".to_string()], Some("shadows".to_string())));
        // A `last` past the history replays all of it.
        assert_eq!(dred_groups(&ops, 99, &contexts), (Vec::new(), Some("frame".to_string())));
    }
}
