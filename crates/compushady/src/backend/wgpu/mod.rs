//! wgpu backend: runs everywhere wgpu does (Vulkan/D3D12/Metal/GL natively, WebGPU in browsers).
//!
//! It consumes SPIR-V that follows compushady's binding model and remaps it with naga to one
//! bind group per class (0: CBV, 1: SRV, 2: UAV, 3: samplers). WebGPU limits apply: no heaps,
//! no sparse resources, no typed (texel) buffers, 256-byte aligned texture row pitch.
//!
//! In browsers (wasm32) nothing may block: devices come from [`request`], readbacks go through
//! `read_async`, fences complete from WebGPU callbacks, and the core's "synchronous" dispatch/copy
//! calls only queue work (the queue runs it in order before any later readback).

mod command_list;
mod packed_vectors;
mod texel_buffers;

use std::mem::MaybeUninit;
use std::any::Any;
use std::borrow::Cow;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};

use wgpu::naga;

use super::{
    BackendKind, BackendOptions, BoxFuture, ComputeDescImpl, ComputeImpl, DeviceImpl, FenceImpl, HeapImpl, RasterizerDescImpl, RasterizerImpl, ResourceImpl,
    AcquiredImage, ResourceInfo, SamplerImpl, SwapchainImpl,
};
use crate::copy::ResolvedCopy;
use crate::raster_state::{BlendComponent, BlendFactor, BlendOp, BlendState, CompareOp, CullMode, Topology};
use crate::types::*;
use crate::{Error, Format, Result};

#[cfg(not(target_arch = "wasm32"))]
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    pollster::block_on(f)
}

/// Browsers cannot block: waits are skipped (the queue keeps the order) or refused.
const WEB: bool = cfg!(target_arch = "wasm32");

static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
/// The flags `INSTANCE` was made with (its FXC twin takes the same).
static FLAGS: OnceLock<wgpu::InstanceFlags> = OnceLock::new();

/// Validation only with `BackendOptions::debug` (or the `WGPU_*` variables), as on the other
/// backends; not wgpu's default, which turns it on in every debug build. On DX12 validation
/// enables the D3D12 debug layer, and enabling it removes every D3D12 device the process
/// already has: in one process with the D3D12 backend, a wgpu instance made after a D3D12
/// device left that device suspended (DXGI_ERROR_DEVICE_REMOVED on its next call).
fn instance_flags(debug: bool) -> wgpu::InstanceFlags {
    let mut flags = wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL;
    if debug {
        flags |= wgpu::InstanceFlags::VALIDATION | wgpu::InstanceFlags::DEBUG;
    }
    flags.with_env()
}

fn instance(options: BackendOptions) -> &'static wgpu::Instance {
    INSTANCE.get_or_init(|| {
        let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends;
        desc.flags = *FLAGS.get_or_init(|| instance_flags(options.debug));
        #[cfg(not(target_arch = "wasm32"))]
        if std::env::var_os("WGPU_DX12_COMPILER").is_none() {
            // wgpu's `Auto` fails device creation when no DXC is on the search path: use the
            // DXC compushady itself uses when it can be located, FXC otherwise.
            desc.backend_options.dx12.shader_compiler = match dxc_path() {
                Some(dxc_path) => wgpu::Dx12Compiler::DynamicDxc { dxc_path },
                None => wgpu::Dx12Compiler::Fxc,
            };
        }
        wgpu::Instance::new(desc)
    })
}

/// The same D3D12 adapter seen through an instance that compiles with FXC.
#[cfg(not(target_arch = "wasm32"))]
fn fxc_twin(adapter: &wgpu::Adapter) -> Option<wgpu::Adapter> {
    static FXC: OnceLock<wgpu::Instance> = OnceLock::new();
    let info = adapter.get_info();
    if info.backend != wgpu::Backend::Dx12 {
        return None;
    }
    let instance = FXC.get_or_init(|| {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = wgpu::Backends::DX12;
        desc.flags = *FLAGS.get_or_init(|| instance_flags(false));
        desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
        wgpu::Instance::new(desc)
    });
    block_on(instance.enumerate_adapters(wgpu::Backends::DX12)).into_iter().find(|a| a.get_info() == info)
}

#[cfg(not(target_arch = "wasm32"))]
fn dxc_path() -> Option<String> {
    // The DXC compushady compiles HLSL with, wherever it was found (the one downloaded at
    // build time too). FXC is a poor second: it reads only the first component of a vector
    // in the immediates (`push.values.y` is `push.values.x`).
    #[cfg(all(windows, feature = "dxc"))]
    if let Some(path) = crate::shaders::dxc::path() {
        return Some(path.to_string_lossy().into_owned());
    }
    let name = "dxcompiler.dll";
    let mut candidates = Vec::new();
    for var in ["COMPUSHADY_DXC_PATH", "COMPUSHADY_LIB_DIR"] {
        if let Some(p) = std::env::var_os(var).map(std::path::PathBuf::from) {
            candidates.push(if p.is_dir() { p.join(name) } else { p });
        }
    }
    candidates.into_iter().find(|p| p.is_file()).map(|p| p.to_string_lossy().into_owned())
}

/// wgpu crashes when adapters are enumerated or devices created from several threads at once
/// (DX12 + DXC loading, seen as intermittent access violations in parallel tests): both are
/// serialized. Using devices concurrently is fine.

pub fn discover(options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = options;
        Err(Error::Unsupported("enumerating devices in a browser: use Device::request_async".into()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _setup = crate::backend::driver_lock();
        #[cfg(all(windows, feature = "d3d12"))]
        crate::backend::d3d12::forget_removed();
        let mut adapters = block_on(instance(options).enumerate_adapters(wgpu::Backends::all()));
        // Each DX12 adapter made a device, which would go with it.
        #[cfg(all(windows, feature = "d3d12"))]
        for a in &adapters {
            // SAFETY: only the DXGI adapter is used, while wgpu's lives.
            if let Some(a) = unsafe { a.as_hal::<wgpu::hal::api::Dx12>() }
                && let Ok(adapter) = windows::core::Interface::cast(&**a.raw_adapter())
            {
                crate::backend::d3d12::keep_adapter_device(&adapter);
            }
        }
        // wgpu has no lookup: every adapter is enumerated, the one asked for kept.
        match options.adapter {
            None => {}
            Some(crate::AdapterSelector::Index(i)) => adapters = adapters.into_iter().nth(i as usize).into_iter().collect(),
            Some(crate::AdapterSelector::Luid(l)) => adapters.retain(|a| adapter_luid(a) == Some(l)),
        }
        Ok(adapters.into_iter().map(|a| Arc::new(WgpuDevice::new(a)) as Arc<dyn DeviceImpl>).collect())
    }
}

/// Open the high performance adapter without blocking (the only way in browsers).
pub async fn request(options: BackendOptions) -> Result<Arc<dyn DeviceImpl>> {
    let adapter = instance(options)
        .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await
        .map_err(|e| Error::Backend(format!("no WebGPU/wgpu adapter available: {e}")))?;
    let device = WgpuDevice::new(adapter);
    let gpu = open(&device.adapter).await.map_err(Error::Backend)?;
    let _ = device.gpu.set(Ok(gpu));
    Ok(Arc::new(device))
}

/// Create the wgpu device and queue of `adapter`.
async fn open(adapter: &wgpu::Adapter) -> std::result::Result<Arc<Gpu>, String> {
    let wanted = wgpu::Features::IMMEDIATES
        | wgpu::Features::BGRA8UNORM_STORAGE
        | wgpu::Features::FLOAT32_FILTERABLE
        | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        | wgpu::Features::SHADER_F16
        | wgpu::Features::SHADER_INT64
        | wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS
        | wgpu::Features::INDIRECT_FIRST_INSTANCE
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::POLYGON_MODE_LINE
        | wgpu::Features::DUAL_SOURCE_BLENDING
        | wgpu::Features::TEXTURE_COMPRESSION_BC
        | wgpu::Features::TEXTURE_COMPRESSION_ETC2
        | wgpu::Features::TEXTURE_COMPRESSION_ASTC
        | wgpu::Features::TEXTURE_COMPRESSION_ASTC_HDR
        | wgpu::Features::RG11B10UFLOAT_RENDERABLE
        | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
        | wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER
        | wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        | wgpu::Features::MULTIVIEW
        | wgpu::Features::DEPTH_CLIP_CONTROL
        | wgpu::Features::CONSERVATIVE_RASTERIZATION;
    let desc = wgpu::DeviceDescriptor {
        label: Some("compushady"),
        required_features: adapter.features() & wanted,
        required_limits: adapter.limits(),
        ..Default::default()
    };
    let (device, queue) = adapter.request_device(&desc).await.map_err(|e| format!("unable to create wgpu device: {e}"))?;
    let gpu = Arc::new(Gpu { device, queue, adapter: adapter.clone(), errors: Mutex::new(Vec::new()), last_poll: AtomicU64::new(0), lost: Mutex::new(None), _driver_release: crate::backend::DriverRelease });
    let weak = Arc::downgrade(&gpu);
    gpu.device.on_uncaptured_error(Arc::new(move |e| {
        if let Some(g) = weak.upgrade() {
            g.errors.lock().unwrap().push(e.to_string());
        }
    }));
    // Otherwise a lost device only shows up as failing waits.
    let weak = Arc::downgrade(&gpu);
    gpu.device.set_device_lost_callback(move |reason, message| {
        if let Some(g) = weak.upgrade() {
            g.errors.lock().unwrap().push(format!("device lost ({reason:?}): {message}"));
            // `Destroyed` is the device being dropped or destroyed, not a loss (review M-21).
            if reason != wgpu::DeviceLostReason::Destroyed {
                g.lost.lock().unwrap().get_or_insert_with(|| format!("{reason:?}: {message}"));
            }
        }
    });
    Ok(gpu)
}

pub(crate) struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::Adapter,
    pub errors: Mutex<Vec<String>>,
    /// When `poll_due` last allowed a non-blocking poll, in nanoseconds since `POLL_EPOCH`.
    last_poll: AtomicU64,
    /// Set by the device-lost callback.
    pub lost: Mutex<Option<String>>,
    /// Releases the driver lock `Drop` takes, after the other fields.
    _driver_release: crate::backend::DriverRelease,
}

/// wgpu's device, queue and adapter are released with the driver lock held, as the Vulkan and
/// D3D12 backends release theirs: on Linux they are a Vulkan device and instance, and NVIDIA's
/// driver (595.112.07) deadlocks in vkDestroyDevice when another thread destroys a device too
/// (the parallel tests of tests/raytracing.rs hung that way).
impl Drop for Gpu {
    fn drop(&mut self) {
        crate::backend::driver_lock_for_fields();
    }
}

/// The origin of `Gpu::last_poll`.
static POLL_EPOCH: OnceLock<std::time::Instant> = OnceLock::new();

impl Gpu {
    /// At most one non-blocking poll per 5 us across the device's fences: `Fence::wait` asks
    /// `is_done` in a loop, and every poll takes wgpu's device locks (and runs its maintenance),
    /// which other threads recording and submitting need too. Natively only.
    fn poll_due(&self) -> bool {
        const EVERY_NS: u64 = 5_000;
        let now = POLL_EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + EVERY_NS;
        let last = self.last_poll.load(Ordering::Relaxed);
        // Another thread may have stored a later time since `now` was read.
        now.saturating_sub(last) >= EVERY_NS && self.last_poll.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    }

    fn wait(&self) -> Result<()> {
        if WEB {
            return Ok(());
        }
        let r = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        self.check_lost()?;
        r.map(|_| ()).map_err(|e| Error::Backend(format!("wgpu poll failed: {e}")))
    }

    /// `Err(DeviceLost)` once the device-lost callback ran.
    fn check_lost(&self) -> Result<()> {
        match self.lost.lock().unwrap().clone() {
            Some(reason) => Err(Error::DeviceLost { reason, report: None }),
            None => Ok(()),
        }
    }

    /// Wait until the map whose callback sends to `rx` completes: it needs `after` (the last
    /// submission using the buffer) done, or nothing when `None`. Natively only.
    fn wait_map(&self, after: Option<wgpu::SubmissionIndex>, rx: &std::sync::mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>) -> Result<()> {
        let poll = match after {
            Some(index) => wgpu::PollType::Wait { submission_index: Some(index), timeout: None },
            None => wgpu::PollType::Poll,
        };
        self.device.poll(poll).map_err(|e| Error::Backend(format!("wgpu poll failed: {e}")))?;
        let r = match rx.try_recv() {
            Ok(r) => r,
            // Not delivered by that poll: wait for the device.
            Err(_) => {
                self.wait()?;
                rx.recv().map_err(|_| Error::Backend("map callback dropped".into()))?
            }
        };
        r.map_err(|e| Error::Backend(format!("unable to map buffer: {e}")))
    }

    /// The features of `format` as wgpu validates them: the adapter's own when the device has
    /// TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES (or is downlevel), WebGPU's guaranteed ones
    /// otherwise.
    fn format_features(&self, format: wgpu::TextureFormat) -> wgpu::TextureFormatFeatures {
        let specific = self.device.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            || !self.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
        if specific { self.adapter.get_texture_format_features(format) } else { format.guaranteed_format_features(self.device.features()) }
    }

    /// `DeviceImpl::sample_counts`: the counts among 2, 4 and 8 wgpu takes for `format` (4 only
    /// without the adapter's own format features, as in browsers).
    fn sample_counts(&self, format: Format) -> u32 {
        let Some(f) = wgpu_format(format) else { return 0 };
        self.format_features(f).flags.supported_sample_counts().into_iter().filter(|n| [2, 4, 8].contains(n)).fold(0, |mask, n| mask | n)
    }

    /// `DeviceImpl::can_resolve`: the format is a resolve target of a render pass.
    fn can_resolve(&self, format: Format) -> bool {
        wgpu_format(format).is_some_and(|f| self.format_features(f).flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE))
    }

    /// Spec §5.2: wgpu's format features, if the device enabled the format's feature.
    fn format_caps(&self, format: Format) -> FormatCaps {
        // NV12 and D24_UNORM_S8_UINT have no wgpu format.
        let Some(f) = wgpu_format(format) else { return FormatCaps::default() };
        if !self.device.features().contains(f.required_features()) {
            return FormatCaps::default();
        }
        let ff = self.format_features(f);
        let u = ff.allowed_usages;
        let depth = format.is_depth();
        FormatCaps {
            sampled: u.contains(wgpu::TextureUsages::TEXTURE_BINDING),
            filterable: ff.flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE) && !depth,
            storage: u.contains(wgpu::TextureUsages::STORAGE_BINDING) && !depth,
            storage_read_write: ff.flags.contains(wgpu::TextureFormatFeatureFlags::STORAGE_READ_WRITE) && !depth,
            render: u.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) && !depth,
            blend: ff.flags.contains(wgpu::TextureFormatFeatureFlags::BLENDABLE),
            depth: u.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) && depth,
            copy: u.contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST),
        }
    }

    /// Run `f` inside an error scope; validation errors become `Err`.
    fn checked<R>(&self, f: impl FnOnce() -> R) -> Result<R> {
        // Error scopes resolve asynchronously in browsers: errors arrive through
        // `on_uncaptured_error` (debug_messages) instead.
        #[cfg(target_arch = "wasm32")]
        {
            Ok(f())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let r = f();
            match block_on(scope.pop()) {
                Some(e) => Err(Error::Value(e.to_string())),
                None => Ok(r),
            }
        }
    }

    /// `checked`, also catching internal errors (a backend shader compiler refusing naga's
    /// output) as `Backend`: otherwise an invalid pipeline only shows up when a list using it is
    /// submitted.
    fn checked_internal<R>(&self, f: impl FnOnce() -> R) -> Result<R> {
        #[cfg(target_arch = "wasm32")]
        {
            Ok(f())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
            let r = self.checked(f);
            match block_on(scope.pop()) {
                // Valid by WebGPU's rules, refused by the backend underneath.
                Some(e) => Err(Error::Backend(e.to_string())),
                None => r,
            }
        }
    }

    /// Submit the work recorded in `encoder` without waiting (recording errors surface here).
    fn submit(gpu: &Arc<Gpu>, encoder: wgpu::CommandEncoder) -> Result<Arc<dyn FenceImpl>> {
        let index = gpu.checked(|| gpu.queue.submit([encoder.finish()]));
        gpu.check_lost()?;
        let index = index?;
        let state = Arc::new(Mutex::new(Signal::default()));
        let signal = state.clone();
        gpu.queue.on_submitted_work_done(move || signal.lock().unwrap().complete(Ok(())));
        Ok(Arc::new(WgpuFence { gpu: gpu.clone(), index, state }))
    }
}

/// A completion flag with the tasks waiting for it.
struct Signal<T> {
    result: Option<T>,
    wakers: Vec<Waker>,
}

impl<T> Default for Signal<T> {
    fn default() -> Self {
        Self { result: None, wakers: Vec::new() }
    }
}

impl<T> Signal<T> {
    fn complete(&mut self, result: T) {
        self.result = Some(result);
        for w in self.wakers.drain(..) {
            w.wake();
        }
    }
    fn register(&mut self, waker: &Waker) {
        if self.result.is_some() {
            waker.wake_by_ref();
        } else if !self.wakers.iter().any(|w| w.will_wake(waker)) {
            self.wakers.push(waker.clone());
        }
    }
}

/// Completion of a wgpu submission.
struct WgpuFence {
    gpu: Arc<Gpu>,
    index: wgpu::SubmissionIndex,
    state: Arc<Mutex<Signal<Result<()>>>>,
}

impl FenceImpl for WgpuFence {
    fn is_done(&self) -> bool {
        if !WEB && self.state.lock().unwrap().result.is_none() && self.gpu.poll_due() {
            // Natively callbacks run from poll: give them a chance without blocking.
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        }
        self.state.lock().unwrap().result.is_some()
    }
    fn register_waker(&self, waker: &Waker) -> bool {
        // Natively nobody would poll the device for the callback: use the waiter thread.
        if WEB {
            self.state.lock().unwrap().register(waker);
        }
        WEB
    }
    fn wait(&self) -> Result<()> {
        if WEB {
            return if self.is_done() {
                Ok(())
            } else {
                Err(Error::Unsupported("blocking on GPU work in a browser: await the fence instead".into()))
            };
        }
        let r = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(self.index.clone()), timeout: None });
        self.gpu.check_lost()?;
        r.map(|_| ()).map_err(|e| Error::Backend(format!("wgpu poll failed: {e}")))
    }
}

pub struct WgpuDevice {
    adapter: wgpu::Adapter,
    info: DeviceInfo,
    gpu: OnceLock<std::result::Result<Arc<Gpu>, String>>,
    /// Releases the driver lock `Drop` takes, after the other fields (as `Gpu`).
    _driver_release: crate::backend::DriverRelease,
}

impl Drop for WgpuDevice {
    fn drop(&mut self) {
        crate::backend::driver_lock_for_fields();
    }
}

impl WgpuDevice {
    /// The features the device has: those it was created with, which after a DX12 device fell
    /// back to FXC are the FXC adapter's (no shader model 6 features), not this adapter's. The
    /// device is opened to answer; if it can't be, the adapter's.
    fn features(&self) -> wgpu::Features {
        self.gpu().map(|g| g.device.features()).unwrap_or_else(|_| self.adapter.features())
    }

    /// `max_multiview_view_count` (the device is created with the adapter's limits).
    fn max_views(&self) -> u32 {
        self.gpu().map(|g| g.device.limits().max_multiview_view_count).unwrap_or_else(|_| self.adapter.limits().max_multiview_view_count)
    }

    fn new(adapter: wgpu::Adapter) -> Self {
        let a = adapter.get_info();
        let is_discrete = a.device_type == wgpu::DeviceType::DiscreteGpu;
        let info = DeviceInfo {
            // Browsers hide the adapter name (privacy): fall back to what they do report.
            name: format!(
                "{} ({:?})",
                [&a.name, &a.driver, &a.driver_info].into_iter().find(|s| !s.is_empty()).map_or("WebGPU adapter", |s| s.as_str()),
                a.backend
            ),
            vendor_id: a.vendor,
            device_id: a.device,
            is_hardware: a.device_type != wgpu::DeviceType::Cpu,
            is_discrete,
            luid: adapter_luid(&adapter),
            ..Default::default()
        };
        Self { adapter, info, gpu: OnceLock::new(), _driver_release: crate::backend::DriverRelease }
    }

    fn gpu(&self) -> Result<Arc<Gpu>> {
        self.gpu
            .get_or_init(|| {
                #[cfg(target_arch = "wasm32")]
                return Err("devices of browsers come from Device::request_async".to_string());
                #[cfg(not(target_arch = "wasm32"))]
                let _setup = crate::backend::driver_lock();
                #[cfg(not(target_arch = "wasm32"))]
                block_on(open(&self.adapter)).or_else(|e| match fxc_twin(&self.adapter) {
                    // D3D12 device creation fails with an unusable DXC: retry with FXC.
                    Some(twin) => block_on(open(&twin)),
                    None => Err(e),
                })
            })
            .clone()
            .map_err(Error::Backend)
    }
}

/// The LUID of the D3D12 or Vulkan adapter under `adapter` (`DeviceInfo::luid`); `None` on the
/// other backends.
#[allow(unused_variables, unreachable_code)]
fn adapter_luid(adapter: &wgpu::Adapter) -> Option<[u8; 8]> {
    #[cfg(all(windows, feature = "d3d12"))]
    // SAFETY: only the adapter's description is read.
    if let Some(a) = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() } {
        let desc = unsafe { a.raw_adapter().GetDesc1() }.ok()?;
        return Some(crate::backend::d3d12::luid_bytes(desc.AdapterLuid));
    }
    #[cfg(all(feature = "vulkan", any(windows, target_os = "linux", target_os = "android")))]
    // SAFETY: only the physical device's properties are read.
    if let Some(a) = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() } {
        let i = a.shared_instance().raw_instance();
        let physical = a.raw_physical_device();
        let api = unsafe { i.get_physical_device_properties(physical) }.api_version;
        return unsafe { crate::backend::vulkan::device_luid(i, physical, api) };
    }
    None
}

pub fn wgpu_format(f: Format) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as T;
    Some(match f {
        Format::R32G32B32A32_FLOAT => T::Rgba32Float,
        Format::R32G32B32A32_UINT => T::Rgba32Uint,
        Format::R32G32B32A32_SINT => T::Rgba32Sint,
        Format::R16G16B16A16_FLOAT => T::Rgba16Float,
        Format::R16G16B16A16_UNORM => T::Rgba16Unorm,
        Format::R16G16B16A16_UINT => T::Rgba16Uint,
        Format::R16G16B16A16_SNORM => T::Rgba16Snorm,
        Format::R16G16B16A16_SINT => T::Rgba16Sint,
        Format::R32G32_FLOAT => T::Rg32Float,
        Format::R32G32_UINT => T::Rg32Uint,
        Format::R32G32_SINT => T::Rg32Sint,
        Format::R10G10B10A2_UNORM => T::Rgb10a2Unorm,
        Format::R10G10B10A2_UINT => T::Rgb10a2Uint,
        Format::R8G8B8A8_UNORM => T::Rgba8Unorm,
        Format::R8G8B8A8_UNORM_SRGB => T::Rgba8UnormSrgb,
        Format::R8G8B8A8_UINT => T::Rgba8Uint,
        Format::R8G8B8A8_SNORM => T::Rgba8Snorm,
        Format::R8G8B8A8_SINT => T::Rgba8Sint,
        Format::R16G16_FLOAT => T::Rg16Float,
        Format::R16G16_UNORM => T::Rg16Unorm,
        Format::R16G16_UINT => T::Rg16Uint,
        Format::R16G16_SNORM => T::Rg16Snorm,
        Format::R16G16_SINT => T::Rg16Sint,
        Format::D32_FLOAT => T::Depth32Float,
        Format::D16_UNORM => T::Depth16Unorm,
        Format::R32_FLOAT => T::R32Float,
        Format::R32_UINT => T::R32Uint,
        Format::R32_SINT => T::R32Sint,
        Format::R8G8_UNORM => T::Rg8Unorm,
        Format::R8G8_UINT => T::Rg8Uint,
        Format::R8G8_SNORM => T::Rg8Snorm,
        Format::R8G8_SINT => T::Rg8Sint,
        Format::R16_FLOAT => T::R16Float,
        Format::R16_UNORM => T::R16Unorm,
        Format::R16_UINT => T::R16Uint,
        Format::R16_SNORM => T::R16Snorm,
        Format::R16_SINT => T::R16Sint,
        Format::R8_UNORM => T::R8Unorm,
        Format::R8_UINT => T::R8Uint,
        Format::R8_SNORM => T::R8Snorm,
        Format::R8_SINT => T::R8Sint,
        Format::B8G8R8A8_UNORM => T::Bgra8Unorm,
        Format::B8G8R8A8_UNORM_SRGB => T::Bgra8UnormSrgb,
        Format::BC1_UNORM => T::Bc1RgbaUnorm,
        Format::BC1_UNORM_SRGB => T::Bc1RgbaUnormSrgb,
        Format::BC2_UNORM => T::Bc2RgbaUnorm,
        Format::BC2_UNORM_SRGB => T::Bc2RgbaUnormSrgb,
        Format::BC3_UNORM => T::Bc3RgbaUnorm,
        Format::BC3_UNORM_SRGB => T::Bc3RgbaUnormSrgb,
        Format::BC4_UNORM => T::Bc4RUnorm,
        Format::BC4_SNORM => T::Bc4RSnorm,
        Format::BC5_UNORM => T::Bc5RgUnorm,
        Format::BC5_SNORM => T::Bc5RgSnorm,
        Format::BC6H_UF16 => T::Bc6hRgbUfloat,
        Format::BC6H_SF16 => T::Bc6hRgbFloat,
        Format::BC7_UNORM => T::Bc7RgbaUnorm,
        Format::BC7_UNORM_SRGB => T::Bc7RgbaUnormSrgb,
        Format::ETC2_R8G8B8_UNORM => T::Etc2Rgb8Unorm,
        Format::ETC2_R8G8B8_UNORM_SRGB => T::Etc2Rgb8UnormSrgb,
        Format::ETC2_R8G8B8A1_UNORM => T::Etc2Rgb8A1Unorm,
        Format::ETC2_R8G8B8A1_UNORM_SRGB => T::Etc2Rgb8A1UnormSrgb,
        Format::ETC2_R8G8B8A8_UNORM => T::Etc2Rgba8Unorm,
        Format::ETC2_R8G8B8A8_UNORM_SRGB => T::Etc2Rgba8UnormSrgb,
        Format::EAC_R11_UNORM => T::EacR11Unorm,
        Format::EAC_R11_SNORM => T::EacR11Snorm,
        Format::EAC_R11G11_UNORM => T::EacRg11Unorm,
        Format::EAC_R11G11_SNORM => T::EacRg11Snorm,
        // ASTC_{W}X{H}_UNORM = 0x1100 + 4·i, _UNORM_SRGB at +1, _HDR at +2
        f if (0x1100..=0x1136).contains(&f.0) && f.0 % 4 != 3 => {
            let channel = [wgpu::AstcChannel::Unorm, wgpu::AstcChannel::UnormSrgb, wgpu::AstcChannel::Hdr][f.0 as usize % 4];
            T::Astc { block: ASTC_BLOCKS[(f.0 as usize - 0x1100) / 4], channel }
        }
        Format::R9G9B9E5_SHAREDEXP => T::Rgb9e5Ufloat,
        Format::R11G11B10_FLOAT => T::Rg11b10Ufloat,
        Format::D32_FLOAT_S8X24_UINT => T::Depth32FloatStencil8,
        // D24_UNORM_S8_UINT (Depth24Plus is not byte-addressable for copies), NV12 and P010: none.
        _ => return None,
    })
}

/// The 14 ASTC block sizes in compushady's order.
const ASTC_BLOCKS: [wgpu::AstcBlock; 14] = {
    use wgpu::AstcBlock as B;
    [B::B4x4, B::B5x4, B::B5x5, B::B6x5, B::B6x6, B::B8x5, B::B8x6, B::B8x8, B::B10x5, B::B10x6, B::B10x8, B::B10x10, B::B12x10, B::B12x12]
};

fn storage_format(f: naga::StorageFormat) -> Option<wgpu::TextureFormat> {
    use naga::StorageFormat as S;
    use wgpu::TextureFormat as T;
    Some(match f {
        S::R8Unorm => T::R8Unorm,
        S::R8Snorm => T::R8Snorm,
        S::R8Uint => T::R8Uint,
        S::R8Sint => T::R8Sint,
        S::R16Uint => T::R16Uint,
        S::R16Sint => T::R16Sint,
        S::R16Float => T::R16Float,
        S::Rg8Unorm => T::Rg8Unorm,
        S::Rg8Snorm => T::Rg8Snorm,
        S::Rg8Uint => T::Rg8Uint,
        S::Rg8Sint => T::Rg8Sint,
        S::R32Uint => T::R32Uint,
        S::R32Sint => T::R32Sint,
        S::R32Float => T::R32Float,
        S::Rg16Uint => T::Rg16Uint,
        S::Rg16Sint => T::Rg16Sint,
        S::Rg16Float => T::Rg16Float,
        S::Rgba8Unorm => T::Rgba8Unorm,
        S::Rgba8Snorm => T::Rgba8Snorm,
        S::Rgba8Uint => T::Rgba8Uint,
        S::Rgba8Sint => T::Rgba8Sint,
        S::Bgra8Unorm => T::Bgra8Unorm,
        S::Rgb10a2Uint => T::Rgb10a2Uint,
        S::Rgb10a2Unorm => T::Rgb10a2Unorm,
        S::Rg11b10Ufloat => T::Rg11b10Ufloat,
        S::Rg32Uint => T::Rg32Uint,
        S::Rg32Sint => T::Rg32Sint,
        S::Rg32Float => T::Rg32Float,
        S::Rgba16Uint => T::Rgba16Uint,
        S::Rgba16Sint => T::Rgba16Sint,
        S::Rgba16Float => T::Rgba16Float,
        S::Rgba32Uint => T::Rgba32Uint,
        S::Rgba32Sint => T::Rgba32Sint,
        S::Rgba32Float => T::Rgba32Float,
        S::R16Unorm => T::R16Unorm,
        S::R16Snorm => T::R16Snorm,
        S::Rg16Unorm => T::Rg16Unorm,
        S::Rg16Snorm => T::Rg16Snorm,
        S::Rgba16Unorm => T::Rgba16Unorm,
        S::Rgba16Snorm => T::Rgba16Snorm,
        _ => return None,
    })
}

const ROW_ALIGN: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

/// How the CPU writes an Upload buffer (wgpu cannot map a buffer that shaders bind).
enum Upload {
    /// Browsers: a CPU copy, written with `queue.write_buffer` (in 4-byte aligned spans, its
    /// bytes around an unaligned write) and read by synchronous readbacks.
    Shadow(Mutex<Vec<u8>>),
    /// Natively: a mappable buffer of the same size, made on the first write, that keeps what
    /// the CPU wrote. A write maps the range, fills it and copies it over (its own bytes around
    /// an unaligned write). Reusing it spares the fresh staging memory wgpu allocates, and the
    /// system zeroes, for every `queue.write_buffer`.
    /// The buffer, and the submission of its last copy (what the next map waits for).
    Staging(Mutex<Option<(wgpu::Buffer, Option<wgpu::SubmissionIndex>)>>),
}

enum Kind {
    /// `upload`: set on Upload buffers.
    Buffer { buffer: wgpu::Buffer, alloc: u64, upload: Option<Upload> },
    /// `view` sees every mip level (SRVs); `single` only the first one (storage bindings and
    /// render targets need single-level views).
    Texture { texture: wgpu::Texture, view: wgpu::TextureView, single: wgpu::TextureView, format: wgpu::TextureFormat },
}

pub struct WgpuResource {
    gpu: Arc<Gpu>,
    kind: Kind,
    info: ResourceInfo,
    /// Set on mip views: the level they show and the texture they view (kept alive).
    view_of: Option<(crate::view::ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Set on buffer views: the range they show and the buffer they view (kept alive).
    /// `Kind::Buffer` shares the buffer's `wgpu::Buffer` (no upload: views are never mapped)
    /// and `info` is the view's (`buffer_view_info`).
    buffer_view: Option<(crate::view::ResolvedBufferView, Arc<dyn ResourceImpl>)>,
}

impl WgpuResource {
    fn new_buffer(gpu: Arc<Gpu>, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on wgpu".into()));
        }
        let alloc = desc.size.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let usage = match desc.heap_type {
            HeapType::Readback => wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            _ => {
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::INDEX
            }
        };
        let buffer = gpu
            .checked(|| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: alloc, usage, mapped_at_creation: false }))
            .map_err(|e| Error::Buffer(e.to_string()))?;
        let upload = (desc.heap_type == HeapType::Upload).then(|| if WEB { Upload::Shadow(Mutex::new(vec![0u8; alloc as usize])) } else { Upload::Staging(Mutex::new(None)) });
        Ok(Self {
            gpu,
            kind: Kind::Buffer { buffer, alloc, upload },
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: alloc, row_pitch: 0, heap_type: desc.heap_type },
            view_of: None,
            buffer_view: None,
        })
    }

    /// Read `out.len()` bytes at `offset` of a buffer the CPU cannot map (an Upload buffer,
    /// natively): through a copy to a mappable buffer.
    fn read_back(&self, buffer: &wgpu::Buffer, alloc: u64, offset: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let a = offset & !3;
        let b = (offset + out.len() as u64).next_multiple_of(4).min(alloc).max(a + 4);
        let gpu = &self.gpu;
        let staging = gpu.checked(|| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: b - a, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
        })?;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, a, &staging, 0, b - a);
        let copy = gpu.checked(|| gpu.queue.submit([encoder.finish()]))?;
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        gpu.wait_map(Some(copy), &rx)?;
        let view = staging.get_mapped_range(..).map_err(|e| Error::Backend(format!("{e:?}")))?;
        let s = (offset - a) as usize;
        fill(out, &view[s..s + out.len()]);
        Ok(())
    }

    fn new_texture(gpu: Arc<Gpu>, desc: &TextureDesc) -> Result<Self> {
        let err = |m: String| match desc.dimension {
            TextureDimension::D1 => Error::Texture1D(m),
            TextureDimension::D2 => Error::Texture2D(m),
            TextureDimension::D3 => Error::Texture3D(m),
        };
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on wgpu".into()));
        }
        if desc.dimension == TextureDimension::D1 && desc.slices > 1 {
            return Err(Error::Unsupported("Texture1D arrays on wgpu/WebGPU".into()));
        }
        let format = wgpu_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        // wgpu wants whole blocks at mip 0 (browsers would make an invalid texture).
        let (bw, bh) = desc.format.block_extent();
        if desc.format.is_compressed() && (desc.width % bw != 0 || desc.height % bh != 0) {
            return Err(Error::Unsupported(format!("{} textures of {}x{} on wgpu: the size must be a multiple of the {bw}x{bh} block", format_name(desc.format), desc.width, desc.height)));
        }
        let allowed = gpu.format_features(format).allowed_usages;
        let mut usage = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
        // Some adapters report storage support for depth formats, but a D3D12 resource cannot be
        // both a UAV and a depth target (the device is lost): depth textures are never storage.
        if allowed.contains(wgpu::TextureUsages::STORAGE_BINDING) && !format.is_depth_stencil_format() {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        // Render and depth targets of a Rasterizer (2D only).
        if desc.dimension == TextureDimension::D2 && allowed.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
            usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        if desc.samples > 1 {
            // A target and an SRV (`texture_multisampled_2d`): WebGPU has no copies or storage
            // for multisampled textures.
            usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        }
        let (dimension, view_dimension, layers) = match desc.dimension {
            TextureDimension::D1 => (wgpu::TextureDimension::D1, wgpu::TextureViewDimension::D1, 1),
            TextureDimension::D2 => (
                wgpu::TextureDimension::D2,
                if desc.slices > 1 { wgpu::TextureViewDimension::D2Array } else { wgpu::TextureViewDimension::D2 },
                desc.slices,
            ),
            TextureDimension::D3 => (wgpu::TextureDimension::D3, wgpu::TextureViewDimension::D3, desc.depth),
        };
        // A mutable_format texture's views may use its sRGB twin (spec §4.2).
        let twin = if format.is_srgb() { format.remove_srgb_suffix() } else { format.add_srgb_suffix() };
        let twins = [twin];
        let view_formats: &[wgpu::TextureFormat] = if desc.mutable_format && twin != format { &twins } else { &[] };
        let texture = gpu
            .checked(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: desc.width, height: desc.height, depth_or_array_layers: layers },
                    mip_level_count: desc.mips.max(1),
                    sample_count: desc.samples.max(1),
                    dimension,
                    format,
                    usage,
                    view_formats,
                })
            })
            .map_err(|e| err(e.to_string()))?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(view_dimension), ..Default::default() });
        let single = if desc.mips > 1 {
            texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(view_dimension), mip_level_count: Some(1), ..Default::default() })
        } else {
            view.clone()
        };
        let (row_pitch, size) = match desc.format.pixel_size() {
            Some(pixel) if crate::layout::is_legacy(desc.format) => {
                let row_pitch = (desc.width * pixel).next_multiple_of(ROW_ALIGN);
                let size = match desc.dimension {
                    TextureDimension::D1 => row_pitch as u64,
                    TextureDimension::D2 => row_pitch as u64 * desc.height as u64,
                    TextureDimension::D3 => row_pitch as u64 * desc.height as u64 * desc.depth as u64,
                };
                (row_pitch, size)
            }
            // The size rule (Global Constraints): mip 0, plane 0, one slice.
            _ => crate::layout::mip0_layout(desc, ROW_ALIGN),
        };
        Ok(Self {
            gpu,
            kind: Kind::Texture { texture, view, single, format },
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default },
            view_of: None,
            buffer_view: None,
        })
    }

    fn texel_copy(&self, slice: u32, mip: u32, plane: crate::Plane) -> wgpu::TexelCopyTextureInfo<'_> {
        let Kind::Texture { texture, .. } = &self.kind else { unreachable!() };
        let z = if self.info.texture.is_some_and(|t| t.dimension == TextureDimension::D2) { slice } else { 0 };
        wgpu::TexelCopyTextureInfo { texture, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: aspect(plane) }
    }

    fn extent(&self, mip: u32) -> wgpu::Extent3d {
        let t = self.info.texture.unwrap();
        let [width, height, depth] = t.mip_extent(mip);
        wgpu::Extent3d { width, height, depth_or_array_layers: if t.dimension == TextureDimension::D3 { depth } else { 1 } }
    }

    /// The buffer layout and copy size of a buffer copy of mip `mip` and `plane` (one slice, a
    /// plane `resolve_copy` resolved): rows of blocks, and the size in texels rounded up to whole
    /// blocks (wgpu wants the physical size at the edges of a block-compressed mip).
    fn block_copy(&self, mip: u32, plane: crate::Plane, offset: u64) -> Result<(wgpu::TexelCopyBufferLayout, wgpu::Extent3d)> {
        let t = self.info.texture.unwrap();
        let l = crate::layout::plane_layout(&t, mip, plane, ROW_ALIGN)?;
        let (bw, bh) = t.format.resolve_plane(plane)?.1.format.block_extent();
        let size = wgpu::Extent3d { width: l.width.next_multiple_of(bw), height: l.height.next_multiple_of(bh), depth_or_array_layers: self.extent(mip).depth_or_array_layers };
        Ok((wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(l.row_pitch), rows_per_image: Some(l.blocks_high) }, size))
    }

    /// The range of its `wgpu::Buffer` a buffer binds: a buffer view's (its size rounded up to
    /// whole words, as storage bindings need: the view offset is 256-aligned and the buffer's
    /// allocation whole words), the whole allocation otherwise.
    fn binding_range(&self) -> (u64, u64) {
        let alloc = match &self.kind {
            Kind::Buffer { alloc, .. } => *alloc,
            Kind::Texture { .. } => 0,
        };
        match &self.buffer_view {
            Some((v, _)) => (v.offset, v.size.next_multiple_of(4).min(alloc - v.offset)),
            None => (0, alloc),
        }
    }

    /// The buffer of a buffer resource.
    pub(crate) fn buffer(&self) -> Option<&wgpu::Buffer> {
        match &self.kind {
            Kind::Buffer { buffer, .. } => Some(buffer),
            Kind::Texture { .. } => None,
        }
    }

    /// Record a validated copy to `dst` on `enc`.
    fn record_copy(&self, enc: &mut wgpu::CommandEncoder, dst: &WgpuResource, copy: &ResolvedCopy) -> Result<()> {
        match (*copy, &self.kind, &dst.kind) {
            (ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset }, Kind::Buffer { buffer: s, alloc: sa, .. }, Kind::Buffer { buffer: t, alloc: ta, .. }) => {
                // WebGPU copies 4-byte multiples; round up when both allocations allow it.
                let mut size = size;
                if size % 4 != 0 && src_offset + size.next_multiple_of(4) <= *sa && dst_offset + size.next_multiple_of(4) <= *ta {
                    size = size.next_multiple_of(4);
                }
                enc.copy_buffer_to_buffer(s, src_offset, t, dst_offset, size);
            }
            (ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane }, Kind::Buffer { buffer, .. }, Kind::Texture { .. }) => {
                let (layout, size) = dst.block_copy(dst_mip, dst_plane, src_offset)?;
                enc.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer, layout }, dst.texel_copy(dst_slice, dst_mip, dst_plane), size);
            }
            (ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane }, Kind::Texture { .. }, Kind::Buffer { buffer, .. }) => {
                let (layout, size) = self.block_copy(src_mip, src_plane, dst_offset)?;
                enc.copy_texture_to_buffer(self.texel_copy(src_slice, src_mip, src_plane), wgpu::TexelCopyBufferInfo { buffer, layout }, size);
            }
            (
                ResolvedCopy::TextureToTexture { src, dst: to, extent, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane },
                Kind::Texture { texture: s, .. },
                Kind::Texture { texture: t, .. },
            ) => {
                // WebGPU copies every aspect of a depth-stencil texture between textures.
                debug_assert!(!matches!(src_plane, crate::Plane::Depth | crate::Plane::Stencil) && !matches!(dst_plane, crate::Plane::Depth | crate::Plane::Stencil), "check_plane_copy refuses these");
                let is2d = |r: &WgpuResource| r.info.texture.is_some_and(|t| t.dimension == TextureDimension::D2);
                let from = wgpu::TexelCopyTextureInfo {
                    texture: s,
                    mip_level: src_mip,
                    origin: wgpu::Origin3d { x: src[0], y: src[1], z: if is2d(self) { src_slice } else { src[2] } },
                    aspect: aspect(src_plane),
                };
                let into = wgpu::TexelCopyTextureInfo {
                    texture: t,
                    mip_level: dst_mip,
                    origin: wgpu::Origin3d { x: to[0], y: to[1], z: if is2d(dst) { dst_slice } else { to[2] } },
                    aspect: aspect(dst_plane),
                };
                // The core keeps the region block-aligned or ending at the edge of both mips;
                // wgpu wants that edge at the physical size (rounded up to the block), within
                // each mip's physical size.
                let (bw, bh) = self.info.texture.unwrap().format.block_extent();
                let physical = |r: &WgpuResource, mip: u32, at: [u32; 3]| {
                    let e = r.extent(mip);
                    (e.width.next_multiple_of(bw) - at[0], e.height.next_multiple_of(bh) - at[1])
                };
                let ((sw, sh), (dw, dh)) = (physical(self, src_mip, src), physical(dst, dst_mip, to));
                let (width, height) = (extent[0].next_multiple_of(bw).min(sw).min(dw), extent[1].next_multiple_of(bh).min(sh).min(dh));
                let size = wgpu::Extent3d { width, height, depth_or_array_layers: extent[2] };
                // The formats the planes copy as (Stencil8, R8Unorm...).
                let plane_format = |t: &wgpu::Texture, plane| t.format().aspect_specific_format(aspect(plane)).unwrap_or(t.format());
                let (sf, df) = (plane_format(s, src_plane), plane_format(t, dst_plane));
                if sf.remove_srgb_suffix() == df.remove_srgb_suffix() {
                    enc.copy_texture_to_texture(from, into, size);
                } else {
                    // D3D12/Vulkan copy between formats of the same texel size (R8G8B8A8_UINT to
                    // _UNORM, R32_FLOAT to R32_UINT...), WebGPU only between equal formats: go
                    // through a buffer (same bytes), in rows of blocks.
                    let block = sf.block_copy_size(None).unwrap_or(4);
                    let (row, rows) = ((width / bw * block).next_multiple_of(ROW_ALIGN), height / bh);
                    let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("compushady texture copy"),
                        size: (row * rows * extent[2]).max(4) as u64,
                        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(rows) };
                    enc.copy_texture_to_buffer(from, wgpu::TexelCopyBufferInfo { buffer: &staging, layout }, size);
                    enc.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer: &staging, layout }, into, size);
                }
            }
            _ => unreachable!("resolve_copy guarantees matching kinds"),
        }
        Ok(())
    }
}

impl ResourceImpl for WgpuResource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn map(&self) -> Result<*mut u8> {
        Err(Error::Unsupported("mapped buffers on wgpu".into()))
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }

    fn row_alignment(&self) -> u32 {
        ROW_ALIGN
    }

    fn is_view(&self) -> bool {
        self.view_of.is_some() || self.buffer_view.is_some()
    }

    fn can_be_target(&self) -> bool {
        matches!(&self.kind, Kind::Texture { texture, .. } if texture.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT))
    }

    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view_of.as_ref().map(|(v, texture)| (texture, v))
    }

    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let (Some(t), Kind::Texture { texture, format: base, .. }) = (self.info.texture, &self.kind) else {
            return Err(Error::Value("views are views of textures".into()));
        };
        let aspect = aspect(v.plane);
        let format = if v.plane != crate::Plane::All {
            base.aspect_specific_format(aspect).ok_or_else(|| Error::Unsupported(format!("{:?} views of {} on wgpu", v.plane, format_name(t.format))))?
        } else if v.format == t.format {
            *base
        } else {
            // A texture's view_formats hold its sRGB twin only (new_texture).
            let twin = if base.is_srgb() { base.remove_srgb_suffix() } else { base.add_srgb_suffix() };
            match wgpu_format(v.format) {
                Some(f) if f == twin && twin != *base => f,
                _ => return Err(Error::Unsupported(format!("wgpu views can only switch to the sRGB twin ({:?} asked)", v.format))),
            }
        };
        let dimension = match (t.dimension, v.array) {
            _ if v.cube && v.array => wgpu::TextureViewDimension::CubeArray,
            _ if v.cube => wgpu::TextureViewDimension::Cube,
            (TextureDimension::D1, _) => wgpu::TextureViewDimension::D1,
            (TextureDimension::D2, true) => wgpu::TextureViewDimension::D2Array,
            (TextureDimension::D2, false) => wgpu::TextureViewDimension::D2,
            (TextureDimension::D3, _) => wgpu::TextureViewDimension::D3,
        };
        // What the view's format allows of the texture's usage (an sRGB twin is never storage).
        let usage = texture.usage() & self.gpu.format_features(format).allowed_usages;
        let desc = |mips: u32| wgpu::TextureViewDescriptor {
            label: None,
            format: Some(format),
            dimension: Some(dimension),
            usage: Some(usage),
            aspect,
            base_mip_level: v.mips.start,
            mip_level_count: Some(mips),
            base_array_layer: v.slices.start,
            array_layer_count: Some(v.slices.len() as u32),
        };
        let view = self.gpu.checked(|| texture.create_view(&desc(v.mips.len() as u32)))?;
        // Storage bindings and render targets see the first level only.
        let single = if v.mips.len() > 1 { self.gpu.checked(|| texture.create_view(&desc(1)))? } else { view.clone() };
        Ok(Arc::new(WgpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Texture { texture: texture.clone(), view, single, format },
            info: crate::view::view_info(&self.info, v, ROW_ALIGN),
            view_of: Some((v.clone(), this.clone())),
            buffer_view: None,
        }))
    }

    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        let (Kind::Buffer { buffer, alloc, .. }, None) = (&self.kind, &self.buffer_view) else {
            return Err(Error::Value("buffer views are views of buffers".into()));
        };
        Ok(Arc::new(WgpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Buffer { buffer: buffer.clone(), alloc: *alloc, upload: None },
            info: crate::view::buffer_view_info(&self.info, v),
            view_of: None,
            buffer_view: Some((*v, this.clone())),
        }))
    }

    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        self.buffer_view.as_ref().map(|(v, buffer)| (buffer, v))
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let Kind::Buffer { buffer, alloc, upload: Some(upload) } = &self.kind else {
            return Err(Error::Unsupported("writing to HEAP_READBACK buffers on wgpu".into()));
        };
        if data.is_empty() {
            return Ok(());
        }
        let gpu = &self.gpu;
        let start = offset as usize;
        let end = start + data.len();
        // Copies and queue.write_buffer need 4-byte aligned ranges: the enclosing aligned span.
        let a = start & !3;
        let b = end.next_multiple_of(4).min(*alloc as usize);
        match upload {
            Upload::Shadow(shadow) => {
                let mut shadow = shadow.lock().unwrap();
                shadow[start..end].copy_from_slice(data);
                gpu.checked(|| gpu.queue.write_buffer(buffer, a as u64, &shadow[a..b]))?;
                gpu.queue.submit([]);
                gpu.wait()
            }
            Upload::Staging(staging) => {
                let mut slot = staging.lock().unwrap();
                if slot.is_none() {
                    let buffer = gpu.checked(|| {
                        gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: None,
                            size: *alloc,
                            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                            mapped_at_creation: false,
                        })
                    })?;
                    *slot = Some((buffer, None));
                }
                let Some((staging, last_copy)) = slot.as_mut() else { unreachable!("set above") };
                // Mapped ranges start at a multiple of MAP_ALIGNMENT.
                let m = start & !(wgpu::MAP_ALIGNMENT as usize - 1);
                let (tx, rx) = std::sync::mpsc::channel();
                staging.map_async(wgpu::MapMode::Write, m as u64..b as u64, move |r| {
                    let _ = tx.send(r);
                });
                // The map completes once the last copy out of the staging buffer is done (the
                // first write has nothing to wait for).
                gpu.wait_map(last_copy.clone(), &rx)?;
                {
                    let mut view = staging.get_mapped_range_mut(m as u64..b as u64).map_err(|e| Error::Backend(format!("{e:?}")))?;
                    view.slice(start - m..end - m).copy_from_slice(data);
                }
                staging.unmap();
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(staging, a as u64, buffer, a as u64, (b - a) as u64);
                // The queue runs the copy before any later submission: no need to wait for it.
                *last_copy = Some(gpu.checked(|| gpu.queue.submit([encoder.finish()]))?);
                Ok(())
            }
        }
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.read_uninit(offset, crate::backend::as_uninit(out))
    }

    fn read_uninit(&self, offset: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        match &self.kind {
            Kind::Buffer { .. } if WEB && self.info.heap_type == HeapType::Readback => {
                Err(Error::Unsupported("synchronous readback in a browser: use readback_async".into()))
            }
            Kind::Buffer { upload: Some(Upload::Shadow(shadow)), .. } => {
                let shadow = shadow.lock().unwrap();
                fill(out, &shadow[offset as usize..offset as usize + out.len()]);
                Ok(())
            }
            Kind::Buffer { buffer, alloc, upload: Some(Upload::Staging(_)) } => self.read_back(buffer, *alloc, offset, out),
            Kind::Buffer { buffer, alloc, upload: None } => {
                let a = offset & !(wgpu::MAP_ALIGNMENT - 1);
                let b = (offset + out.len() as u64).next_multiple_of(4).min(*alloc).max(a + 4);
                let (tx, rx) = std::sync::mpsc::channel();
                buffer.map_async(wgpu::MapMode::Read, a..b, move |r| {
                    let _ = tx.send(r);
                });
                self.gpu.wait()?;
                rx.recv()
                    .map_err(|_| Error::Backend("map callback dropped".into()))?
                    .map_err(|e| Error::Backend(format!("unable to map buffer: {e}")))?;
                {
                    let view = buffer.get_mapped_range(a..b).map_err(|e| Error::Backend(format!("{e:?}")))?;
                    let s = (offset - a) as usize;
                    fill(out, &view[s..s + out.len()]);
                }
                buffer.unmap();
                Ok(())
            }
            Kind::Texture { .. } => Err(Error::Value("textures are not CPU visible".into())),
        }
    }

    fn read_async(&self, offset: u64, len: usize) -> BoxFuture<Result<Vec<u8>>> {
        match &self.kind {
            // Natively the blocking map is as good (and needs no device polling).
            Kind::Buffer { buffer, alloc, upload: None } if WEB => {
                let a = offset & !(wgpu::MAP_ALIGNMENT - 1);
                let b = (offset + len as u64).next_multiple_of(4).min(*alloc).max(a + 4);
                let state = Arc::new(Mutex::new(Signal::default()));
                let signal = state.clone();
                buffer.map_async(wgpu::MapMode::Read, a..b, move |r| signal.lock().unwrap().complete(r));
                Box::pin(MapRead { state, buffer: buffer.clone(), range: (a, b), start: (offset - a) as usize, len })
            }
            _ => super::read_now(self, offset, len),
        }
    }
}

/// A pending `map_async` read (browsers).
struct MapRead {
    state: Arc<Mutex<Signal<std::result::Result<(), wgpu::BufferAsyncError>>>>,
    buffer: wgpu::Buffer,
    range: (u64, u64),
    start: usize,
    len: usize,
}

impl Future for MapRead {
    type Output = Result<Vec<u8>>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<Vec<u8>>> {
        let mut state = self.state.lock().unwrap();
        match state.result.take() {
            None => {
                state.register(cx.waker());
                Poll::Pending
            }
            Some(Err(e)) => Poll::Ready(Err(Error::Backend(format!("unable to map buffer: {e}")))),
            Some(Ok(())) => {
                drop(state);
                let out = {
                    let view = match self.buffer.get_mapped_range(self.range.0..self.range.1) {
                        Ok(v) => v,
                        Err(e) => return Poll::Ready(Err(Error::Backend(format!("{e:?}")))),
                    };
                    view[self.start..self.start + self.len].to_vec()
                };
                self.buffer.unmap();
                Poll::Ready(Ok(out))
            }
        }
    }
}

/// A timestamp query set with the buffer its runs resolve into.
pub(crate) struct WgpuTimestamps {
    pub(crate) set: wgpu::QuerySet,
    /// `resolve_query_set` needs a QUERY_RESOLVE buffer at a 256-byte-aligned offset: runs resolve
    /// here at offset 0, then copy to the destination (Q16).
    pub(crate) resolve: wgpu::Buffer,
}

impl super::TimestampsImpl for WgpuTimestamps {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct WgpuSampler {
    sampler: wgpu::Sampler,
    filtering: bool,
}

impl SamplerImpl for WgpuSampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Map compushady's SPIR-V binding (set 0, base + index) to (group, binding).
fn split_binding(binding: u32) -> (BindingClass, u32) {
    match binding {
        b if b >= 3072 => (BindingClass::Sampler, b - 3072),
        b if b >= 2048 => (BindingClass::Uav, b - 2048),
        b if b >= 1024 => (BindingClass::Srv, b - 1024),
        b => (BindingClass::Cbv, b),
    }
}

fn group_of(class: BindingClass) -> usize {
    match class {
        BindingClass::Cbv => 0,
        BindingClass::Srv => 1,
        BindingClass::Uav => 2,
        BindingClass::Sampler => 3,
    }
}

struct Slot {
    class: BindingClass,
    index: u32,
    ty: wgpu::BindingType,
    visibility: wgpu::ShaderStages,
}

fn reflect(module: &naga::Module, var: &naga::GlobalVariable, class: BindingClass, resource: Option<&WgpuResource>, sampler_filtering: bool) -> Result<wgpu::BindingType> {
    use naga::{AddressSpace, ImageClass, ImageDimension, ScalarKind, StorageAccess, TypeInner};
    let view_dim = |dim: ImageDimension, arrayed: bool| match (dim, arrayed) {
        (ImageDimension::D1, _) => wgpu::TextureViewDimension::D1,
        (ImageDimension::D2, false) => wgpu::TextureViewDimension::D2,
        (ImageDimension::D2, true) => wgpu::TextureViewDimension::D2Array,
        (ImageDimension::D3, _) => wgpu::TextureViewDimension::D3,
        (ImageDimension::Cube, false) => wgpu::TextureViewDimension::Cube,
        (ImageDimension::Cube, true) => wgpu::TextureViewDimension::CubeArray,
    };
    Ok(match (var.space, &module.types[var.ty].inner) {
        (AddressSpace::Uniform, _) => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        (AddressSpace::Storage { access }, _) => wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: !access.contains(StorageAccess::STORE) },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        (_, TypeInner::Sampler { comparison: true }) => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        (_, TypeInner::Sampler { .. }) => {
            wgpu::BindingType::Sampler(if sampler_filtering { wgpu::SamplerBindingType::Filtering } else { wgpu::SamplerBindingType::NonFiltering })
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Storage { format, access } }) => {
            let format = storage_format(*format).ok_or_else(|| Error::Unsupported(format!("storage format {format:?} on wgpu")))?;
            let access = match (access.contains(StorageAccess::LOAD), access.contains(StorageAccess::STORE)) {
                (true, true) => wgpu::StorageTextureAccess::ReadWrite,
                (true, false) => wgpu::StorageTextureAccess::ReadOnly,
                _ => wgpu::StorageTextureAccess::WriteOnly,
            };
            wgpu::BindingType::StorageTexture { access, format, view_dimension: view_dim(*dim, *arrayed) }
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Sampled { kind, multi } }) => {
            // Depth views (Depth32Float, the depth plane of D32S8) bind as unfilterable floats.
            let filterable = resource
                .and_then(|r| match &r.kind {
                    Kind::Texture { format, .. } => Some(
                        !format.is_depth_stencil_format() && r.gpu.format_features(*format).flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE),
                    ),
                    _ => None,
                })
                .unwrap_or(true)
                // WebGPU: multisampled textures are loaded, never filtered.
                && !*multi;
            let sample_type = match kind {
                ScalarKind::Sint => wgpu::TextureSampleType::Sint,
                ScalarKind::Uint => wgpu::TextureSampleType::Uint,
                _ => wgpu::TextureSampleType::Float { filterable },
            };
            wgpu::BindingType::Texture { sample_type, view_dimension: view_dim(*dim, *arrayed), multisampled: *multi }
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Depth { multi } }) => {
            wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: view_dim(*dim, *arrayed), multisampled: *multi }
        }
        _ => return Err(Error::Unsupported(format!("resource type of {:?} ({class:?}) on wgpu", var.name))),
    })
}

/// naga cannot read storage images declared with an Unknown format (what DXC emits with
/// `-fspv-use-unknown-image-format`): give them a placeholder of the right scalar kind
/// (Rgba32f/ui/i); `adopt_storage_format` then retypes them after the bound texture.
fn known_image_formats(code: &[u8]) -> Vec<u8> {
    let mut words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return code.to_vec();
    }
    // OpTypeInt (21): id -> signed; OpTypeFloat (22): id
    let mut ints = std::collections::HashMap::new();
    let mut floats = std::collections::HashSet::new();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if len == 0 || offset + len > words.len() {
            return code.to_vec();
        }
        match op {
            21 if len >= 4 => {
                ints.insert(words[offset + 1], words[offset + 3] != 0);
            }
            22 if len >= 3 => {
                floats.insert(words[offset + 1]);
            }
            // OpTypeImage: result, sampled type, dim, depth, arrayed, ms, sampled, format
            25 if len >= 9 && words[offset + 7] == 2 && words[offset + 8] == 0 => {
                let sampled_type = words[offset + 2];
                words[offset + 8] = match ints.get(&sampled_type) {
                    Some(true) => 21,  // Rgba32i
                    Some(false) => 30, // Rgba32ui
                    None if floats.contains(&sampled_type) => 1, // Rgba32f
                    None => 0,
                };
            }
            _ => {}
        }
        offset += len;
    }
    // naga splits the coordinates of arrayed images with a vector type of the coordinate's
    // scalar kind it expects to exist, but only creates the float one: declare the 2 and 3
    // component vectors of every 32-bit int (integer coordinates), naga dedups them.
    let mut arrayed = false;
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        arrayed |= op == 25 && len >= 9 && words[offset + 5] != 0;
        offset += len;
    }
    let mut bound = words[3];
    // Drop OpCapability StorageImageReadWithoutFormat (55) / WriteWithoutFormat (56): no longer used.
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if !(op == 17 && len == 2 && matches!(words[offset + 1], 55 | 56)) {
            out.extend_from_slice(&words[offset..offset + len]);
        }
        // OpTypeInt 32
        if arrayed && op == 21 && len >= 4 && words[offset + 2] == 32 {
            for size in [2, 3] {
                out.extend_from_slice(&[(4 << 16) | 23, bound, words[offset + 1], size]);
                bound += 1;
            }
        }
        offset += len;
    }
    out[3] = bound;
    out.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn naga_storage_format(f: wgpu::TextureFormat) -> Option<naga::StorageFormat> {
    use naga::StorageFormat as S;
    use wgpu::TextureFormat as T;
    Some(match f {
        T::R8Unorm => S::R8Unorm,
        T::R8Snorm => S::R8Snorm,
        T::R8Uint => S::R8Uint,
        T::R8Sint => S::R8Sint,
        T::R16Uint => S::R16Uint,
        T::R16Sint => S::R16Sint,
        T::R16Float => S::R16Float,
        T::R16Unorm => S::R16Unorm,
        T::R16Snorm => S::R16Snorm,
        T::Rg8Unorm => S::Rg8Unorm,
        T::Rg8Snorm => S::Rg8Snorm,
        T::Rg8Uint => S::Rg8Uint,
        T::Rg8Sint => S::Rg8Sint,
        T::R32Uint => S::R32Uint,
        T::R32Sint => S::R32Sint,
        T::R32Float => S::R32Float,
        T::Rg16Uint => S::Rg16Uint,
        T::Rg16Sint => S::Rg16Sint,
        T::Rg16Float => S::Rg16Float,
        T::Rg16Unorm => S::Rg16Unorm,
        T::Rg16Snorm => S::Rg16Snorm,
        T::Rgba8Unorm => S::Rgba8Unorm,
        T::Rgba8Snorm => S::Rgba8Snorm,
        T::Rgba8Uint => S::Rgba8Uint,
        T::Rgba8Sint => S::Rgba8Sint,
        T::Bgra8Unorm => S::Bgra8Unorm,
        T::Rgb10a2Uint => S::Rgb10a2Uint,
        T::Rgb10a2Unorm => S::Rgb10a2Unorm,
        T::Rg32Uint => S::Rg32Uint,
        T::Rg32Sint => S::Rg32Sint,
        T::Rg32Float => S::Rg32Float,
        T::Rgba16Uint => S::Rgba16Uint,
        T::Rgba16Sint => S::Rgba16Sint,
        T::Rgba16Float => S::Rgba16Float,
        T::Rgba16Unorm => S::Rgba16Unorm,
        T::Rgba16Snorm => S::Rgba16Snorm,
        T::Rgba32Uint => S::Rgba32Uint,
        T::Rgba32Sint => S::Rgba32Sint,
        T::Rgba32Float => S::Rgba32Float,
        _ => return None,
    })
}

/// HLSL `RWTexture2D<float4>` compiles to SPIR-V with an unknown image format, which naga turns
/// into a guess. D3D12/Vulkan accept any compatible format, WebGPU wants an exact match: retype
/// the storage image after the texture actually bound (same scalar kind only).
fn adopt_storage_format(module: &mut naga::Module, handle: naga::Handle<naga::GlobalVariable>, resource: &WgpuResource) {
    let Kind::Texture { format, .. } = &resource.kind else { return };
    let Some(wanted) = naga_storage_format(*format) else { return };
    let ty = module.global_variables[handle].ty;
    let naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format: current, access } } = module.types[ty].inner else { return };
    let kind = |f: naga::StorageFormat| {
        let name = format!("{f:?}");
        if name.ends_with("Uint") { 1 } else if name.ends_with("Sint") { 2 } else { 0 }
    };
    if current == wanted || kind(current) != kind(wanted) {
        return;
    }
    let mut new_ty = module.types[ty].clone();
    new_ty.inner = naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format: wanted, access } };
    let span = module.types.get_span(ty);
    let new_handle = module.types.insert(new_ty, span);
    module.global_variables.get_mut(handle).ty = new_handle;
}

/// DXC declares every `RWTexture` as read-write, but WebGPU only allows read-write storage for a
/// few formats (not `Bgra8Unorm`, for example, which most formats support write-only): retype a
/// storage image the module never loads from as write-only.
fn narrow_storage_access(module: &mut naga::Module, handle: naga::Handle<naga::GlobalVariable>) {
    use naga::StorageAccess;
    let ty = module.global_variables[handle].ty;
    let naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format, access } } = module.types[ty].inner else { return };
    if !access.contains(StorageAccess::LOAD | StorageAccess::STORE) {
        return;
    }
    let functions = module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function));
    for function in functions {
        for (_, expression) in function.expressions.iter() {
            if let naga::Expression::ImageLoad { image, .. } = expression {
                match function.expressions[*image] {
                    naga::Expression::GlobalVariable(h) if h != handle => {}
                    // loaded here, or through a function argument (could be any image)
                    _ => return,
                }
            }
        }
    }
    let mut new_ty = module.types[ty].clone();
    new_ty.inner = naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format, access: StorageAccess::STORE } };
    let span = module.types.get_span(ty);
    let new_handle = module.types.insert(new_ty, span);
    module.global_variables.get_mut(handle).ty = new_handle;
}

/// Dual-source outputs from SPIR-V: only the second output carries `Index = 1`, which naga reads
/// as `@blend_src(1)`, while WGSL also wants `@blend_src(0)` on the first (location 0): add it.
fn pair_blend_src(module: &mut naga::Module) {
    let fixed: Vec<_> = module
        .types
        .iter()
        .filter_map(|(handle, ty)| {
            let naga::TypeInner::Struct { members, .. } = &ty.inner else { return None };
            let has = |src: Option<u32>| members.iter().any(|m| matches!(m.binding, Some(naga::Binding::Location { location: 0, blend_src, .. }) if blend_src == src));
            if !has(Some(1)) || !has(None) {
                return None;
            }
            let mut ty = ty.clone();
            if let naga::TypeInner::Struct { members, .. } = &mut ty.inner {
                for m in members {
                    if let Some(naga::Binding::Location { location: 0, blend_src: src @ None, .. }) = &mut m.binding {
                        *src = Some(0);
                    }
                }
            }
            Some((handle, ty))
        })
        .collect();
    for (handle, ty) in fixed {
        module.types.replace(handle, ty);
    }
}

/// Parse a SPIR-V or WGSL blob into a naga module (typed buffers are rewritten after the
/// formats of the buffers in `desc`).
/// naga's HLSL writes 64-bit integer literals with the suffixes `uL` and `L`, which DXC reads
/// as 32-bit: a literal beyond 32 bits silently loses its high word. compushady's own HLSL is
/// fixed (`naga_compile::to_hlsl`), but wgpu over DX12 writes its own, so such modules are refused
/// there.
/// wgpu over Vulkan loses the device (NVIDIA 621.47, wgpu 30.0.2) when a fragment shader of a
/// multiview pipeline reads the view index itself: refused, as the vertex shader can pass it on.
fn refuse_fragment_view_index(gpu: &Gpu, module: &naga::Module, entry_point: Option<&str>, views: u32) -> Result<()> {
    if views <= 1 || gpu.adapter.get_info().backend != wgpu::Backend::Vulkan {
        return Ok(());
    }
    let is_view = |b: &Option<naga::Binding>| matches!(b, Some(naga::Binding::BuiltIn(naga::BuiltIn::ViewIndex)));
    let reads = module.entry_points.iter().filter(|e| e.stage == naga::ShaderStage::Fragment && entry_point.is_none_or(|n| n == e.name)).any(|e| {
        e.function.arguments.iter().any(|a| {
            is_view(&a.binding) || matches!(&module.types[a.ty].inner, naga::TypeInner::Struct { members, .. } if members.iter().any(|m| is_view(&m.binding)))
        })
    });
    if reads {
        return Err(Error::Unsupported("the view index read by a fragment shader on wgpu over Vulkan: pass it from the vertex shader (a flat interpolated output)".into()));
    }
    Ok(())
}

fn refuse_wide_literals(gpu: &Gpu, module: &naga::Module) -> Result<()> {
    if gpu.adapter.get_info().backend != wgpu::Backend::Dx12 {
        return Ok(());
    }
    let wide = |e: &naga::Expression| match *e {
        naga::Expression::Literal(naga::Literal::U64(v)) if v > u32::MAX as u64 => Some(v.to_string()),
        naga::Expression::Literal(naga::Literal::I64(v)) if i32::try_from(v).is_err() => Some(v.to_string()),
        _ => None,
    };
    let functions = module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function));
    let mut expressions = module.global_expressions.iter().chain(functions.flat_map(|f| f.expressions.iter()));
    match expressions.find_map(|(_, e)| wide(e)) {
        Some(value) => Err(Error::Unsupported(format!(
            "the 64-bit literal {value} on wgpu over DX12 (wgpu's HLSL would truncate it to 32 bits); use the d3d12 backend, or compute the value at run time"
        ))),
        None => Ok(()),
    }
}

/// `parse_module`, with the immediates as wgpu's HLSL can read them (`shaders::immediates`).
fn module_for(gpu: &Gpu, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<naga::Module> {
    let mut module = parse_module(shader, desc)?;
    if gpu.adapter.get_info().backend == wgpu::Backend::Dx12 {
        crate::shaders::immediates::rewrite(&mut module, false);
    }
    Ok(module)
}

fn parse_module(shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<naga::Module> {
    // (checked first: naga cannot read the descriptor heap SPIR-V of bindless shaders)
    if desc.bindless > 0 {
        return Err(Error::Unsupported("bindless pipelines on wgpu".into()));
    }
    match shader.binary_type {
        // compushady's SPIR-V follows D3D's y-up clip space (the Vulkan backend flips the
        // viewport), which is already WebGPU's: naga must not flip positions.
        ShaderBinaryType::Spirv => {
            let format_of = |binding: u32| {
                let (class, index) = split_binding(binding);
                let list = match class {
                    BindingClass::Srv => &desc.srv,
                    BindingClass::Uav => &desc.uav,
                    _ => return None,
                };
                list.get(index as usize).and_then(|r| r.as_ref()).and_then(|r| as_wgpu(r.as_ref()).ok()).and_then(|r| r.info.buffer).and_then(|b| b.format)
            };
            let code = packed_vectors::rewrite(&texel_buffers::rewrite(&shader.code, format_of)?);
            std::panic::catch_unwind(|| {
                let options = naga::front::spv::Options { adjust_coordinate_space: false, ..Default::default() };
                naga::front::spv::parse_u8_slice(&known_image_formats(&code), &options)
            })
            .map_err(|_| Error::Unsupported("SPIR-V construct not understood by naga (wgpu backend)".into()))?
            .map_err(|e| Error::Value(format!("unable to parse SPIR-V for wgpu: {e}")))
        }
        ShaderBinaryType::Wgsl => {
            let text = std::str::from_utf8(&shader.code).map_err(|_| Error::Value("WGSL must be UTF-8".into()))?;
            naga::front::wgsl::parse_str(text).map_err(|e| Error::Value(e.emit_to_string(text)))
        }
        other => Err(Error::Value(format!("the wgpu backend expects SPIR-V or WGSL shaders, got {other:?}"))),
    }
}

fn as_wgpu(r: &dyn ResourceImpl) -> Result<&WgpuResource> {
    r.as_any().downcast_ref::<WgpuResource>().ok_or_else(|| Error::Value("Expected a wgpu Resource object".into()))
}

/// A frozen set of bindings of a pipeline: its bind groups (immutable in wgpu), or the error
/// building them gave (a missing resource), returned when a command recorded with it.
pub(crate) struct WgpuBindingVersion(Result<Vec<wgpu::BindGroup>>);

/// The bind groups of a pipeline (one per class) and the resources bound to them.
struct Bindings {
    gpu: Arc<Gpu>,
    layouts: Vec<wgpu::BindGroupLayout>,
    slots: Vec<Vec<Slot>>,
    resources: Mutex<[Vec<Option<Arc<dyn ResourceImpl>>>; 3]>,
    /// By slot, holes as `None`.
    samplers: Vec<Option<Arc<dyn SamplerImpl>>>,
    /// The current version; `bind` drops it (never changes it), the next snapshot builds a new one.
    current: Mutex<Option<Arc<WgpuBindingVersion>>>,
    push_size: u32,
    /// The window of each dynamic constant buffer (`ComputeDescImpl::dynamic_cbv`).
    dynamic_cbv: Vec<u32>,
    /// The dynamic CBV slots the layout has (group 0), by binding number: the order
    /// `set_bind_group` takes dynamic offsets in. A dynamic slot no stage reads has none.
    dynamic_slots: Vec<u32>,
}

impl Bindings {
    /// Push constants (immediates) to set: D3D12/Vulkan accept partial push constants, WebGPU
    /// wants every byte the pipeline uses set, so they are padded with zeros to `push_size`.
    fn immediates(&self, push: &[u8]) -> Option<Vec<u8>> {
        (self.push_size > 0).then(|| {
            let mut data = push.to_vec();
            data.resize(self.push_size as usize, 0);
            data
        })
    }

    /// The dynamic offsets of group 0 for an operation's `offsets` (one per dynamic slot of the
    /// pipeline), into `buf`.
    fn dynamic_offsets<'b>(&self, offsets: &[u32], buf: &'b mut [u32; crate::MAX_DYNAMIC_CBV]) -> &'b [u32] {
        for (o, slot) in buf.iter_mut().zip(&self.dynamic_slots) {
            *o = offsets.get(*slot as usize).copied().unwrap_or(0);
        }
        &buf[..self.dynamic_slots.len()]
    }

    /// Remap the bindings of `modules` (one per stage) to compushady's bind groups and create
    /// the pipeline layout. A binding used by several stages is visible to all of them.
    fn new(gpu: Arc<Gpu>, modules: &mut [(&mut naga::Module, wgpu::ShaderStages)], desc: &ComputeDescImpl<'_>) -> Result<(Self, wgpu::PipelineLayout)> {
        if desc.bindless > 0 {
            return Err(Error::Unsupported("bindless pipelines on wgpu".into()));
        }
        let checked = |r: &Option<Arc<dyn ResourceImpl>>| -> Result<Option<Arc<dyn ResourceImpl>>> {
            if let Some(r) = r {
                as_wgpu(r.as_ref())?;
            }
            Ok(r.clone())
        };
        let resources: [Vec<Option<Arc<dyn ResourceImpl>>>; 3] = [
            desc.cbv.iter().map(checked).collect::<Result<_>>()?,
            desc.srv.iter().map(checked).collect::<Result<_>>()?,
            desc.uav.iter().map(checked).collect::<Result<_>>()?,
        ];
        let sampler_filtering = desc.samplers.iter().flatten().any(|s| s.as_any().downcast_ref::<WgpuSampler>().is_some_and(|s| s.filtering));

        let mut slots: Vec<Vec<Slot>> = (0..4).map(|_| Vec::new()).collect();
        for (module, stage) in modules.iter_mut() {
            // Only what an entry point uses needs a slot: an unoptimized compile also declares
            // resources it never reads (holes, as on the other backends). Everything when the
            // module does not validate (pipeline creation reports why). wgpu validates the
            // module again itself: its analysis is not shared.
            let used = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(module).ok().map(|info| {
                let handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
                handles.into_iter().filter(|h| (0..module.entry_points.len()).any(|e| !info.get_entry_point(e)[*h].is_empty())).collect::<Vec<_>>()
            });
            let handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
            for h in handles {
                let Some(binding) = module.global_variables[h].binding.clone() else { continue };
                let (class, index) = split_binding(binding.binding);
                // Unused: remapped like the others, left out of the layout.
                if used.as_ref().is_some_and(|u| !u.contains(&h)) {
                    module.global_variables.get_mut(h).binding = Some(naga::ResourceBinding { group: group_of(class) as u32, binding: index });
                    continue;
                }
                let resource = match class {
                    BindingClass::Sampler => None,
                    c => resources[group_of(c)].get(index as usize).and_then(|r| r.as_ref()).and_then(|r| r.as_any().downcast_ref::<WgpuResource>()),
                };
                if let Some(r) = resource {
                    adopt_storage_format(module, h, r);
                }
                narrow_storage_access(module, h);
                let mut ty = reflect(module, &module.global_variables[h], class, resource, sampler_filtering)?;
                // Dynamic CBVs: the window is the binding size, moved per operation.
                if let (BindingClass::Cbv, Some(&window)) = (class, desc.dynamic_cbv.get(index as usize)) {
                    let wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, .. } = ty else {
                        return Err(Error::Value(format!("dynamic constant buffer {index} is not a constant buffer in the shader")));
                    };
                    ty = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(window as u64) };
                }
                module.global_variables.get_mut(h).binding = Some(naga::ResourceBinding { group: group_of(class) as u32, binding: index });
                let group = &mut slots[group_of(class)];
                match group.iter_mut().find(|s| s.index == index) {
                    Some(slot) => {
                        slot.visibility |= *stage;
                        // A buffer written by any stage is read-write for all of them.
                        if let (
                            wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: a }, .. },
                            wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: b }, .. },
                        ) = (&mut slot.ty, ty)
                        {
                            *a &= b;
                        }
                    }
                    None => group.push(Slot { class, index, ty, visibility: *stage }),
                }
            }
        }

        let mut dynamic_slots: Vec<u32> = slots[group_of(BindingClass::Cbv)].iter().map(|s| s.index).filter(|i| (*i as usize) < desc.dynamic_cbv.len()).collect();
        dynamic_slots.sort_unstable();
        let max_dynamic = gpu.device.limits().max_dynamic_uniform_buffers_per_pipeline_layout;
        if dynamic_slots.len() as u32 > max_dynamic {
            return Err(Error::Unsupported(format!("{} dynamic constant buffers on this wgpu device (at most {max_dynamic})", dynamic_slots.len())));
        }
        let (layouts, layout) = gpu.checked(|| {
            let layouts: Vec<wgpu::BindGroupLayout> = slots
                .iter()
                .map(|s| {
                    let entries: Vec<_> =
                        s.iter().map(|slot| wgpu::BindGroupLayoutEntry { binding: slot.index, visibility: slot.visibility, ty: slot.ty, count: None }).collect();
                    gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
                })
                .collect();
            let refs: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(Some).collect();
            let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &refs, immediate_size: desc.push_size });
            (layouts, layout)
        })?;
        let bindings = Self { gpu, layouts, slots, resources: Mutex::new(resources), samplers: desc.samplers.to_vec(), current: Mutex::new(None),
            push_size: desc.push_size,
            dynamic_cbv: desc.dynamic_cbv.to_vec(),
            dynamic_slots,
        };
        Ok((bindings, layout))
    }

    /// The bind groups of the current bindings, built once per version.
    fn snapshot(&self) -> Arc<WgpuBindingVersion> {
        let mut current = self.current.lock().unwrap();
        if let Some(v) = current.as_ref() {
            return v.clone();
        }
        let version = Arc::new(WgpuBindingVersion(self.bind_groups()));
        // Errors are not kept: each command recorded with them reports them.
        if version.0.is_ok() {
            *current = Some(version.clone());
        }
        version
    }

    fn bind_groups(&self) -> Result<Vec<wgpu::BindGroup>> {
        let resources = self.resources.lock().unwrap();
        let mut groups = Vec::new();
        for (g, slots) in self.slots.iter().enumerate() {
            let mut entries = Vec::new();
            for slot in slots {
                let resource = match slot.class {
                    BindingClass::Sampler => {
                        let s = self
                            .samplers
                            .get(slot.index as usize)
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| Error::Value(format!("shader expects sampler {} but it was not supplied", slot.index)))?;
                        let s = s.as_any().downcast_ref::<WgpuSampler>().unwrap();
                        wgpu::BindingResource::Sampler(&s.sampler)
                    }
                    class => {
                        let r = resources[group_of(class)]
                            .get(slot.index as usize)
                            .and_then(|r| r.as_ref())
                            .ok_or_else(|| Error::Value(format!("shader expects {class:?} {} but it was not supplied", slot.index)))?;
                        let r = r.as_any().downcast_ref::<WgpuResource>().unwrap();
                        match &r.kind {
                            // A buffer view's range, or the whole buffer. At most the binding size
                            // limits: CBVs show their first bytes (a uniform struct cannot address
                            // more), and the core refused the storage views whose whole elements
                            // do not fit. A dynamic CBV shows its window, moved by the
                            // operation's offset (`set_bind_group`).
                            Kind::Buffer { buffer, .. } => {
                                let (offset, size) = r.binding_range();
                                let size = match self.dynamic_cbv.get(slot.index as usize) {
                                    Some(&window) if class == BindingClass::Cbv => window as u64,
                                    _ => {
                                        let limits = self.gpu.device.limits();
                                        size.min(if class == BindingClass::Cbv { limits.max_uniform_buffer_binding_size } else { limits.max_storage_buffer_binding_size } & !3)
                                    }
                                };
                                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset, size: wgpu::BufferSize::new(size) })
                            }
                            // storage bindings need a single mip level; SRVs see the whole chain
                            Kind::Texture { single, .. } if class == BindingClass::Uav => wgpu::BindingResource::TextureView(single),
                            Kind::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
                        }
                    }
                };
                entries.push(wgpu::BindGroupEntry { binding: slot.index, resource });
            }
            let group = self.gpu.checked(|| self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.layouts[g], entries: &entries }))?;
            groups.push(group);
        }
        Ok(groups)
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        if class == BindingClass::Sampler {
            return Err(Error::Value("samplers cannot be rebound".into()));
        }
        as_wgpu(resource.as_ref())?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[group_of(class)];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        // `snapshot` locks current then resources: release resources first. The core serializes
        // bind and snapshot of one pipeline. Recorded versions keep their own groups.
        drop(resources);
        *self.current.lock().unwrap() = None;
        Ok(())
    }
}

pub struct WgpuCompute {
    bindings: Bindings,
    pipeline: wgpu::ComputePipeline,
}

impl WgpuCompute {
    fn new(gpu: Arc<Gpu>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        let mut module = module_for(&gpu, shader, desc)?;
        refuse_wide_literals(&gpu, &module)?;
        let (bindings, layout) = Bindings::new(gpu.clone(), &mut [(&mut module, wgpu::ShaderStages::COMPUTE)], desc)?;
        let pipeline = gpu.checked_internal(|| {
            let sm = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Naga(Cow::Owned(module)) });
            gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &sm,
                entry_point: shader.entry_point.as_deref(),
                compilation_options: Default::default(),
                cache: None,
            })
        })?;
        Ok(Self { bindings, pipeline })
    }

    /// Set the pipeline, the recorded bind groups (with the operation's dynamic `offsets`) and
    /// `push` on `pass`, then run `f` on it.
    pub(crate) fn record(&self, pass: &mut wgpu::ComputePass<'_>, groups: &[wgpu::BindGroup], offsets: &[u32], push: &[u8], f: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        pass.set_pipeline(&self.pipeline);
        let mut buf = [0; crate::MAX_DYNAMIC_CBV];
        let dynamic = self.bindings.dynamic_offsets(offsets, &mut buf);
        for (i, g) in groups.iter().enumerate() {
            pass.set_bind_group(i as u32, g, if i == group_of(BindingClass::Cbv) { dynamic } else { &[] });
        }
        if let Some(data) = self.bindings.immediates(push) {
            pass.set_immediates(0, &data);
        }
        f(pass);
    }
}

impl ComputeImpl for WgpuCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.bindings.snapshot()
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bindings.bind(class, index, resource)
    }
}

/// A render pipeline without vertex buffers, with the raster state of `desc.state` (clockwise
/// front unless `ccw`) and, optionally, baked targets for draws outside a render pass (viewport
/// = target size). WebGPU clip space is y-up like D3D12, so no flip is needed.
pub struct WgpuRasterizer {
    bindings: Bindings,
    /// For strip topologies, the variant whose strip index format is U32 (non-indexed draws
    /// ignore it).
    pipeline: wgpu::RenderPipeline,
    /// Strip topologies only: the same pipeline for U16 indices. WebGPU bakes the index format
    /// of indexed strip draws into the pipeline (and restarts strips at the format's maximum
    /// index), while compushady takes it from the index buffer.
    strip16: Option<wgpu::RenderPipeline>,
    /// One attachment view per array layer of each target (draws render to layer 0, clears
    /// cover them all).
    rtv: Vec<Vec<wgpu::TextureView>>,
    dsv: Option<Vec<wgpu::TextureView>>,
}

impl WgpuRasterizer {
    fn new(gpu: Arc<Gpu>, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        if desc.wireframe && !gpu.device.features().contains(wgpu::Features::POLYGON_MODE_LINE) {
            return Err(Error::Unsupported("wireframe rasterization on this wgpu adapter (no POLYGON_MODE_LINE)".into()));
        }
        // Every slice of a 2D texture (or array) at the mip it shows, as attachment views.
        let target = |r: &Arc<dyn ResourceImpl>, depth: bool| -> Result<(Vec<wgpu::TextureView>, wgpu::TextureFormat)> {
            let r = as_wgpu(r.as_ref())?;
            let Kind::Texture { texture, format, .. } = &r.kind else { return Err(Error::Value("render and depth targets must be textures".into())) };
            if r.info.texture.map(|t| t.dimension) != Some(TextureDimension::D2) {
                return Err(Error::Value("render and depth targets must be 2D textures".into()));
            }
            if format.is_depth_stencil_format() != depth || !texture.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
                return Err(Error::Value(format!("{format:?} cannot be a {} target", if depth { "depth" } else { "render" })));
            }
            let layers = r.info.texture.map_or(1, |t| t.slices.max(1));
            let views = (0..layers)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        format: Some(*format),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
                        base_mip_level: r.view_of.as_ref().map_or(0, |(v, _)| v.mips.start),
                        mip_level_count: Some(1),
                        base_array_layer: r.view_of.as_ref().map_or(0, |(v, _)| v.slices.start) + layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            Ok((views, *format))
        };
        let rtv: Vec<_> = desc.rtv.iter().map(|r| target(r, false)).collect::<Result<_>>()?;
        let dsv = desc.dsv.map(|r| target(r, true)).transpose()?;

        let state = desc.state;
        let colors = state.rtv_formats.iter().zip(&state.blend).map(|(f, b)| color_target(&gpu, *f, b)).collect::<Result<Vec<_>>>()?;
        let depth_stencil = match state.dsv_format {
            Some(f) => {
                let format = wgpu_format(f).filter(|w| w.is_depth_stencil_format()).ok_or_else(|| Error::Value(format!("{} cannot be a depth target", format_name(f))))?;
                let d = &state.depth;
                // WebGPU biases triangles only. Refused here too, so browsers (where pipeline
                // errors are not caught) refuse it the same way. A clamp alone does nothing.
                let biased = d.bias.constant != 0 || d.bias.slope != 0.0;
                if biased && !matches!(state.topology, Topology::TriangleList | Topology::TriangleStrip) {
                    return Err(Error::Value(format!("depth bias on {:?}: WebGPU allows it on triangle topologies only", state.topology)));
                }
                let bias = if biased { wgpu::DepthBiasState { constant: d.bias.constant, slope_scale: d.bias.slope, clamp: d.bias.clamp } } else { wgpu::DepthBiasState::default() };
                Some(wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(d.write),
                    depth_compare: Some(compare_function(d.compare)),
                    stencil: Default::default(),
                    bias,
                })
            }
            None => None,
        };
        let topology = match state.topology {
            Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
            Topology::LineList => wgpu::PrimitiveTopology::LineList,
            Topology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
            Topology::PointList => wgpu::PrimitiveTopology::PointList,
        };
        let primitive = |strip_index_format| wgpu::PrimitiveState {
            topology,
            strip_index_format,
            front_face: if desc.ccw { wgpu::FrontFace::Ccw } else { wgpu::FrontFace::Cw },
            cull_mode: match state.cull {
                CullMode::None => None,
                CullMode::Front => Some(wgpu::Face::Front),
                CullMode::Back => Some(wgpu::Face::Back),
            },
            unclipped_depth: state.depth_clamp,
            polygon_mode: if desc.wireframe { wgpu::PolygonMode::Line } else { wgpu::PolygonMode::Fill },
            conservative: state.conservative,
        };

        let mut vm = module_for(&gpu, vs, &desc.bindings)?;
        let mut pm = module_for(&gpu, ps, &desc.bindings)?;
        refuse_wide_literals(&gpu, &vm)?;
        refuse_wide_literals(&gpu, &pm)?;
        refuse_fragment_view_index(&gpu, &pm, ps.entry_point.as_deref(), state.views)?;
        pair_blend_src(&mut pm);
        let (bindings, layout) =
            Bindings::new(gpu.clone(), &mut [(&mut vm, wgpu::ShaderStages::VERTEX), (&mut pm, wgpu::ShaderStages::FRAGMENT)], &desc.bindings)?;
        let (pipeline, strip16) = gpu.checked_internal(|| {
            let module = |m: naga::Module| gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Naga(Cow::Owned(m)) });
            let (vsm, psm) = (module(vm), module(pm));
            let create = |strip_index_format| {
                gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: None,
                    layout: Some(&layout),
                    vertex: wgpu::VertexState { module: &vsm, entry_point: vs.entry_point.as_deref(), compilation_options: Default::default(), buffers: &[] },
                    primitive: primitive(strip_index_format),
                    depth_stencil: depth_stencil.clone(),
                    multisample: wgpu::MultisampleState { count: state.samples.max(1), alpha_to_coverage_enabled: state.alpha_to_coverage, ..Default::default() },
                    fragment: Some(wgpu::FragmentState {
                        module: &psm,
                        entry_point: ps.entry_point.as_deref(),
                        compilation_options: Default::default(),
                        targets: &colors,
                    }),
                    // View `i` goes to layer `i` of the pass's array targets.
                    multiview_mask: if state.views > 1 { std::num::NonZeroU32::new((1 << state.views) - 1) } else { None },
                    cache: None,
                })
            };
            if topology.is_strip() {
                (create(Some(wgpu::IndexFormat::Uint32)), Some(create(Some(wgpu::IndexFormat::Uint16))))
            } else {
                (create(None), None)
            }
        })?;
        Ok(Self { bindings, pipeline, strip16, rtv: rtv.into_iter().map(|t| t.0).collect(), dsv: dsv.map(|t| t.0) })
    }

    /// A render pass loading the targets (layer 0), drawing with `draw` after binding the
    /// pipeline, the recorded bind groups and `push`.
    fn record_draw(&self, enc: &mut wgpu::CommandEncoder, groups: &[wgpu::BindGroup], offsets: &[u32], push: &[u8], draw: impl FnOnce(&mut wgpu::RenderPass<'_>)) {
        let load = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
        let attachments: Vec<_> =
            self.rtv.iter().map(|layers| Some(wgpu::RenderPassColorAttachment { view: &layers[0], depth_slice: None, resolve_target: None, ops: load })).collect();
        let depth = self.dsv.as_ref().map(|layers| wgpu::RenderPassDepthStencilAttachment {
            view: &layers[0],
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
            stencil_ops: has_stencil(&layers[0]).then_some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: depth, ..Default::default() });
        self.prepare(&mut pass, groups, offsets, push, None);
        draw(&mut pass);
    }

    /// Bind the pipeline (with strip topologies, the variant for the index format of the pass),
    /// the recorded bind groups (with the draw's dynamic `offsets`) and `push` on `pass`, before
    /// a draw.
    pub(crate) fn prepare(&self, pass: &mut wgpu::RenderPass<'_>, groups: &[wgpu::BindGroup], offsets: &[u32], push: &[u8], index: Option<wgpu::IndexFormat>) {
        let pipeline = match (&self.strip16, index) {
            (Some(p), Some(wgpu::IndexFormat::Uint16)) => p,
            _ => &self.pipeline,
        };
        pass.set_pipeline(pipeline);
        let mut buf = [0; crate::MAX_DYNAMIC_CBV];
        let dynamic = self.bindings.dynamic_offsets(offsets, &mut buf);
        for (i, g) in groups.iter().enumerate() {
            pass.set_bind_group(i as u32, g, if i == group_of(BindingClass::Cbv) { dynamic } else { &[] });
        }
        if let Some(data) = self.bindings.immediates(push) {
            pass.set_immediates(0, &data);
        }
    }

    /// Clear the targets to `color` and the depth target to `depth`, at the mip they show, over
    /// every array layer: one clearing render pass per layer.
    fn record_clear(&self, enc: &mut wgpu::CommandEncoder, color: [f32; 4], depth: f32) {
        let color = wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color { r: color[0] as f64, g: color[1] as f64, b: color[2] as f64, a: color[3] as f64 }),
            store: wgpu::StoreOp::Store,
        };
        let layers = self.rtv.iter().chain(&self.dsv).map(Vec::len).max().unwrap_or(0);
        for layer in 0..layers {
            let attachments: Vec<_> = self
                .rtv
                .iter()
                .map(|views| views.get(layer).map(|view| wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: color }))
                .collect();
            let depth = self.dsv.as_ref().and_then(|views| views.get(layer)).map(|view| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(depth), store: wgpu::StoreOp::Store }),
                // A baked clear sets the stencil to 0, as on the other backends.
                stencil_ops: has_stencil(view).then_some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }),
            });
            enc.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: depth, ..Default::default() });
        }
    }
}

/// True for an attachment view with a stencil aspect: its pass needs stencil ops.
pub(crate) fn has_stencil(view: &wgpu::TextureView) -> bool {
    view.texture().format().has_stencil_aspect()
}

/// The wgpu aspect of a plane (one `resolve_copy` or `resolve_view` resolved: `Plane::All` for
/// single-plane formats and for the depth of D32_FLOAT).
fn aspect(plane: crate::Plane) -> wgpu::TextureAspect {
    match plane {
        crate::Plane::All => wgpu::TextureAspect::All,
        crate::Plane::Depth => wgpu::TextureAspect::DepthOnly,
        crate::Plane::Stencil => wgpu::TextureAspect::StencilOnly,
        crate::Plane::Y => wgpu::TextureAspect::Plane0,
        crate::Plane::Uv => wgpu::TextureAspect::Plane1,
    }
}

/// A format's compushady name, for messages.
fn format_name(f: Format) -> String {
    f.name().map_or_else(|| format!("{f:?}"), str::to_string)
}

/// The state of one colour target. Formats the device cannot render to or blend (by its format
/// features, as wgpu validates them) are refused with `Value`, as on the other backends; Min/Max
/// with factors other than One (which WebGPU forbids) with `Unsupported`.
fn color_target(gpu: &Gpu, f: Format, state: &BlendState) -> Result<Option<wgpu::ColorTargetState>> {
    let refuse = |what: &str| Error::Value(format!("{} {what}", format_name(f)));
    let format = wgpu_format(f).filter(|w| !w.is_depth_stencil_format()).ok_or_else(|| refuse("cannot be a render target"))?;
    let features = gpu.format_features(format);
    if !features.allowed_usages.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        return Err(refuse("cannot be a render target"));
    }
    let blend = if state.is_disabled() {
        None
    } else if !features.flags.contains(wgpu::TextureFormatFeatureFlags::BLENDABLE) {
        return Err(refuse("render targets cannot blend"));
    } else {
        Some(wgpu::BlendState { color: blend_component(&state.color)?, alpha: blend_component(&state.alpha)? })
    };
    // compushady's channel bits are WebGPU's (R = 1, G = 2, B = 4, A = 8).
    Ok(Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::from_bits_truncate(state.write_mask.0 as u32) }))
}

fn blend_component(c: &BlendComponent) -> Result<wgpu::BlendComponent> {
    let factor = |f| match f {
        BlendFactor::Zero => wgpu::BlendFactor::Zero,
        BlendFactor::One => wgpu::BlendFactor::One,
        BlendFactor::Src => wgpu::BlendFactor::Src,
        BlendFactor::OneMinusSrc => wgpu::BlendFactor::OneMinusSrc,
        BlendFactor::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        BlendFactor::Dst => wgpu::BlendFactor::Dst,
        BlendFactor::OneMinusDst => wgpu::BlendFactor::OneMinusDst,
        BlendFactor::DstAlpha => wgpu::BlendFactor::DstAlpha,
        BlendFactor::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        BlendFactor::SrcAlphaSaturated => wgpu::BlendFactor::SrcAlphaSaturated,
        BlendFactor::Constant => wgpu::BlendFactor::Constant,
        BlendFactor::OneMinusConstant => wgpu::BlendFactor::OneMinusConstant,
        BlendFactor::Src1 => wgpu::BlendFactor::Src1,
        BlendFactor::OneMinusSrc1 => wgpu::BlendFactor::OneMinusSrc1,
        BlendFactor::Src1Alpha => wgpu::BlendFactor::Src1Alpha,
        BlendFactor::OneMinusSrc1Alpha => wgpu::BlendFactor::OneMinusSrc1Alpha,
    };
    let operation = match c.op {
        BlendOp::Add => wgpu::BlendOperation::Add,
        BlendOp::Subtract => wgpu::BlendOperation::Subtract,
        BlendOp::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        BlendOp::Min => wgpu::BlendOperation::Min,
        BlendOp::Max => wgpu::BlendOperation::Max,
    };
    if matches!(c.op, BlendOp::Min | BlendOp::Max) && (c.src != BlendFactor::One || c.dst != BlendFactor::One) {
        return Err(Error::Unsupported("Min/Max blending with factors other than One on wgpu".into()));
    }
    Ok(wgpu::BlendComponent { src_factor: factor(c.src), dst_factor: factor(c.dst), operation })
}

fn compare_function(c: CompareOp) -> wgpu::CompareFunction {
    match c {
        CompareOp::Never => wgpu::CompareFunction::Never,
        CompareOp::Less => wgpu::CompareFunction::Less,
        CompareOp::Equal => wgpu::CompareFunction::Equal,
        CompareOp::LessEqual => wgpu::CompareFunction::LessEqual,
        CompareOp::Greater => wgpu::CompareFunction::Greater,
        CompareOp::NotEqual => wgpu::CompareFunction::NotEqual,
        CompareOp::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        CompareOp::Always => wgpu::CompareFunction::Always,
    }
}

impl RasterizerImpl for WgpuRasterizer {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.bindings.snapshot()
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bindings.bind(class, index, resource)
    }
}

impl DeviceImpl for WgpuDevice {
    /// WebGPU's copy rules for depth and stencil (its "depth-stencil formats" table, wgpu-core's
    /// validate_texture_copy_src/dst_format): a texture-to-texture copy takes every aspect of a
    /// depth-stencil texture; the stencil aspect copies to and from buffers; the depth of
    /// Depth32Float (D32_FLOAT, and the depth plane of D32S8) only into a buffer; Depth24Plus
    /// (the depth of D24S8) not at all.
    fn check_plane_copy(&self, format: crate::Format, plane: crate::Plane, into_texture: bool, texture_to_texture: bool) -> Result<()> {
        use crate::{Format as F, Plane as P};
        let name = format_name(format);
        match plane {
            P::Depth | P::Stencil if texture_to_texture => Err(Error::Unsupported(format!("texture-to-texture copies of the {plane:?} plane of {name} on wgpu: copy through a buffer"))),
            P::Depth if format == F::D24_UNORM_S8_UINT => Err(Error::Unsupported(format!("copies of the depth plane of {name} on wgpu (Depth24Plus is not copyable)"))),
            P::Depth if into_texture && format == F::D32_FLOAT_S8X24_UINT => Err(Error::Unsupported(format!("buffer copies into the depth plane of {name} on wgpu (WebGPU only reads Depth32Float into buffers)"))),
            // D32_FLOAT's depth resolves to Plane::All.
            P::All if into_texture && !texture_to_texture && format == F::D32_FLOAT => Err(Error::Unsupported(format!("buffer copies into {name} on wgpu (WebGPU only reads Depth32Float into buffers)"))),
            _ => Ok(()),
        }
    }
    fn backend(&self) -> BackendKind {
        BackendKind::Wgpu
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        let features = self.features();
        Capabilities {
            push_constants: features.contains(wgpu::Features::IMMEDIATES),
            texture1d: true,
            rasterizer: true,
            mesh_shader: false,
            dual_source_blending: features.contains(wgpu::Features::DUAL_SOURCE_BLENDING),
            // Requested at device creation whenever the adapter has it (`wanted`).
            shader_16bit: features.contains(wgpu::Features::SHADER_F16),
            // Both are requested at device creation (`wanted`); browsers lack the second (Q16).
            timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            reusable_lists: true,
            // Requested whenever the adapter has it (`wanted`). wgpu-hal sets it only on devices
            // with group-shared 64-bit atomics too, so it gives both. Over DX12 it needs DXC; over
            // Metal and in browsers it is never there.
            int64_atomics: features.contains(wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS),
            int64_atomics_shared: features.contains(wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS),
            // (wgpu's SHADER_INT64_ATOMIC_MIN_MAX alone, over Metal, is not used.)
            int64_atomics_min_max: features.contains(wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS),
            // Uniform bindings with dynamic offsets (`set_bind_group`).
            dynamic_constant_buffers: true,
            // No descriptor heaps or bindless pipelines on wgpu.
            heap_acceleration_structures: false,
            shared_memory: false,
            shared_fences: false,
            draw_indirect_count: self.draw_indirect_count(),
            vertex_buffers: false,
            // Both requested whenever the adapter has them (`wanted`).
            max_views: if features.contains(wgpu::Features::MULTIVIEW) { self.max_views() } else { 0 },
            depth_clamp: features.contains(wgpu::Features::DEPTH_CLIP_CONTROL),
            conservative_rasterization: features.contains(wgpu::Features::CONSERVATIVE_RASTERIZATION),
            ..Default::default()
        }
    }
    /// `MULTI_DRAW_INDIRECT_COUNT`, requested whenever the adapter has it (`wanted`): native
    /// Vulkan and DX12.
    fn draw_indirect_count(&self) -> bool {
        self.features().contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    }
    fn limits(&self) -> crate::Limits {
        // The limits the device is created with: those of the adapter (`required_limits`). The
        // per-stage slots are WebGPU's: an SRV is a sampled texture or a read-only storage
        // buffer, a UAV a storage texture or buffer.
        let l = self.gpu().map(|g| g.device.limits()).unwrap_or_else(|_| self.adapter.limits());
        crate::Limits {
            max_texture_2d: l.max_texture_dimension_2d,
            max_texture_array_layers: l.max_texture_array_layers,
            max_buffer_size: l.max_buffer_size,
            // HLSL's views take 32-bit byte offsets and sizes (as on every backend).
            max_structured_buffer_range: l.max_storage_buffer_binding_size.min(u32::MAX as u64),
            // Typed buffers are storage buffers of words here: a texel is at least a byte, and
            // the byte limit applies too.
            max_texel_buffer_elements: l.max_storage_buffer_binding_size.min(u32::MAX as u64) as u32,
            max_constant_buffer_range: l.max_uniform_buffer_binding_size.min(u32::MAX as u64) as u32,
            max_color_targets: l.max_color_attachments,
            max_color_target_bytes_per_sample: l.max_color_attachment_bytes_per_sample,
            max_compute_workgroup_size_x: l.max_compute_workgroup_size_x,
            max_compute_workgroups_per_dimension: l.max_compute_workgroups_per_dimension,
            max_srv_per_stage: l.max_sampled_textures_per_shader_stage.min(l.max_storage_buffers_per_shader_stage),
            max_uav_per_stage: l.max_storage_textures_per_shader_stage.min(l.max_storage_buffers_per_shader_stage),
            max_samplers_per_stage: l.max_samplers_per_shader_stage,
            // WebGPU's storage and uniform binding offsets.
            min_buffer_view_offset_alignment: 256,
        }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Spirv
    }
    fn create_heap(&self, _heap_type: HeapType, _size: u64) -> Result<Arc<dyn HeapImpl>> {
        Err(Error::Unsupported("heaps on wgpu".into()))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on wgpu".into()));
        }
        Ok(Arc::new(WgpuResource::new_buffer(self.gpu()?, desc)?))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on wgpu".into()));
        }
        Ok(Arc::new(WgpuResource::new_texture(self.gpu()?, desc)?))
    }
    /// A device whose GPU cannot be opened reports nothing (the core does not cache it).
    fn format_caps(&self, format: Format) -> FormatCaps {
        self.gpu().map_or_else(|_| FormatCaps::default(), |gpu| gpu.format_caps(format))
    }
    fn sample_counts(&self, format: Format) -> u32 {
        self.gpu().map_or(0, |gpu| gpu.sample_counts(format))
    }
    fn can_resolve(&self, format: Format) -> bool {
        self.gpu().is_ok_and(|gpu| gpu.can_resolve(format))
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        let gpu = self.gpu()?;
        let address = |m| match m {
            AddressMode::Wrap => wgpu::AddressMode::Repeat,
            AddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
            AddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
            AddressMode::Border => wgpu::AddressMode::ClampToBorder,
        };
        let border = [desc.address_mode_u, desc.address_mode_v, desc.address_mode_w].contains(&AddressMode::Border);
        if border && !gpu.device.features().contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER) {
            return Err(Error::Unsupported("border colours on this wgpu adapter (no ADDRESS_MODE_CLAMP_TO_BORDER)".into()));
        }
        let filter = |f| match f {
            Filter::Point => wgpu::FilterMode::Nearest,
            Filter::Linear => wgpu::FilterMode::Linear,
        };
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: address(desc.address_mode_u),
            address_mode_v: address(desc.address_mode_v),
            address_mode_w: address(desc.address_mode_w),
            mag_filter: filter(desc.filter_mag),
            min_filter: filter(desc.filter_min),
            mipmap_filter: if desc.filter_mip == Filter::Linear { wgpu::MipmapFilterMode::Linear } else { wgpu::MipmapFilterMode::Nearest },
            // WebGPU's WebIDL refuses non-finite clamps: 32 is above any real mip count
            lod_min_clamp: desc.lod_min.min(32.0),
            lod_max_clamp: desc.lod_max.min(32.0),
            compare: desc.compare.map(compare_function),
            // the core checked that anisotropy comes with three Linear filters, as wgpu requires
            anisotropy_clamp: desc.anisotropy.clamp(1, 16) as u16,
            border_color: border.then_some(match desc.border {
                BorderColor::TransparentBlack => wgpu::SamplerBorderColor::TransparentBlack,
                BorderColor::OpaqueBlack => wgpu::SamplerBorderColor::OpaqueBlack,
                BorderColor::OpaqueWhite => wgpu::SamplerBorderColor::OpaqueWhite,
            }),
            ..Default::default()
        });
        // Comparison samplers bind as Comparison (by reflection) and never make the pipeline's
        // other sampler slots Filtering; a Linear mip filter is filtering too.
        let linear = [desc.filter_min, desc.filter_mag, desc.filter_mip].contains(&Filter::Linear);
        Ok(Arc::new(WgpuSampler { sampler, filtering: desc.compare.is_none() && linear }))
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Ok(Arc::new(WgpuCompute::new(self.gpu()?, shader, desc)?))
    }
    fn create_rasterizer(&self, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Ok(Arc::new(WgpuRasterizer::new(self.gpu()?, vs, ps, desc)?))
    }
    fn debug_messages(&self) -> Vec<String> {
        self.gpu().map(|g| std::mem::take(&mut *g.errors.lock().unwrap())).unwrap_or_default()
    }
    fn timestamp_period_ns(&self) -> f64 {
        if !self.capabilities().timestamps {
            return 0.0;
        }
        self.gpu().map_or(0.0, |g| g.queue.get_timestamp_period() as f64)
    }
    fn create_timestamps(&self, count: u32) -> Result<Arc<dyn super::TimestampsImpl>> {
        let gpu = self.gpu()?;
        let set = gpu.checked(|| gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count }))?;
        let resolve = gpu.checked(|| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8 * count as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
        })?;
        Ok(Arc::new(WgpuTimestamps { set, resolve }))
    }
    fn lost_reason(&self) -> Option<String> {
        self.gpu.get()?.as_ref().ok()?.lost.lock().unwrap().clone()
    }
    fn create_command_list(&self, _desc: &super::CommandListImplDesc) -> Result<Box<dyn super::CommandListImpl>> {
        Ok(Box::new(command_list::WgpuCommandList::new(self.gpu()?)))
    }

    unsafe fn create_swapchain(
        &self,
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Arc<dyn SwapchainImpl>> {
        Ok(Arc::new(WgpuSwapchain::new(self.gpu()?, display, window, desc)?))
    }

    unsafe fn surface_formats(&self, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
        let gpu = self.gpu()?;
        let surface = unsafe {
            instance(BackendOptions::default())
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(display), raw_window_handle: window })
        }
        .map_err(|e| Error::Backend(format!("unable to create wgpu surface: {e}")))?;
        Ok(pairs(&surface.get_capabilities(&gpu.adapter)))
    }

    unsafe fn surface_present_modes(&self, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<crate::PresentMode>> {
        let gpu = self.gpu()?;
        let surface = unsafe {
            instance(BackendOptions::default())
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(display), raw_window_handle: window })
        }
        .map_err(|e| Error::Backend(format!("unable to create wgpu surface: {e}")))?;
        Ok(present_modes(&surface.get_capabilities(&gpu.adapter).present_modes))
    }
}

/// The pairs of a surface that compushady has a name for: any format in sRGB, scRGB in half
/// floats, HDR10 in 10 bits. wgpu lists the HDR ones whether or not the display is in an HDR
/// mode (as Vulkan drivers do); browsers have neither (their extended range is sRGB-encoded,
/// which is none of compushady's colour spaces).
fn pairs(caps: &wgpu::SurfaceCapabilities) -> Vec<(Format, ColorSpace)> {
    use wgpu::{SurfaceColorSpaces as S, TextureFormat as T};
    let mut out = Vec::new();
    for entry in &caps.format_capabilities {
        let spaces = [
            (S::SRGB, ColorSpace::Srgb, true),
            (S::EXTENDED_SRGB_LINEAR, ColorSpace::ScRgbLinear, entry.format == T::Rgba16Float),
            (S::BT2100_PQ, ColorSpace::Hdr10Pq, entry.format == T::Rgb10a2Unorm),
        ];
        for (_, space, _) in spaces.into_iter().filter(|(flag, _, fits)| *fits && entry.color_spaces.contains(*flag)) {
            for format in formats_of(entry.format) {
                if !out.contains(&(format, space)) {
                    out.push((format, space));
                }
            }
        }
    }
    out
}

fn wgpu_color_space(space: ColorSpace) -> wgpu::SurfaceColorSpace {
    match space {
        ColorSpace::Srgb => wgpu::SurfaceColorSpace::Srgb,
        ColorSpace::ScRgbLinear => wgpu::SurfaceColorSpace::ExtendedSrgbLinear,
        ColorSpace::Hdr10Pq => wgpu::SurfaceColorSpace::Bt2100Pq,
    }
}

fn wgpu_present_mode(mode: crate::PresentMode) -> wgpu::PresentMode {
    match mode {
        crate::PresentMode::Vsync => wgpu::PresentMode::Fifo,
        crate::PresentMode::Immediate => wgpu::PresentMode::Immediate,
        crate::PresentMode::Mailbox => wgpu::PresentMode::Mailbox,
    }
}

/// The compushady modes among those a surface lists (Fifo is always there).
fn present_modes(listed: &[wgpu::PresentMode]) -> Vec<crate::PresentMode> {
    crate::PresentMode::ALL.into_iter().filter(|m| *m == crate::PresentMode::Vsync || listed.contains(&wgpu_present_mode(*m))).collect()
}

/// The compushady formats of a wgpu format.
fn formats_of(format: wgpu::TextureFormat) -> impl Iterator<Item = Format> {
    Format::ALL.iter().copied().filter(move |f| wgpu_format(*f) == Some(format))
}

/// A wgpu surface (any native window, or a browser canvas). `present` copies the texture when
/// the formats match and blits (converting) otherwise.
pub struct WgpuSwapchain {
    gpu: Arc<Gpu>,
    window: raw_window_handle::RawWindowHandle,
    surface: wgpu::Surface<'static>,
    format: Format,
    space: ColorSpace,
    present_mode: crate::PresentMode,
    config: Mutex<wgpu::SurfaceConfiguration>,
    /// The window's size by `set_size`, where the window is not asked (`window_size`).
    told: Mutex<Option<(u32, u32)>>,
    blit: Mutex<Option<Blit>>,
    /// The surface texture `acquire` gave, until `present_acquired`.
    frame: Mutex<Option<wgpu::SurfaceTexture>>,
    /// The size of the last acquired texture, and a count of its changes.
    generation: Mutex<((u32, u32), u64)>,
}

// SAFETY: the window handle is only read (GetClientRect); the caller of `create_swapchain`
// guarantees it outlives the swapchain.
unsafe impl Send for WgpuSwapchain {}
unsafe impl Sync for WgpuSwapchain {}

struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
}

/// Current size of a native window, where the window system can be asked directly (Win32);
/// elsewhere the swapchain keeps the size given at creation, then those of `set_size`.
fn window_size(window: &raw_window_handle::RawWindowHandle) -> Option<(u32, u32)> {
    match window {
        #[cfg(all(windows, feature = "d3d12"))]
        raw_window_handle::RawWindowHandle::Win32(h) => {
            use windows::Win32::Foundation::{HWND, RECT};
            let mut rect = RECT::default();
            unsafe { windows::Win32::UI::WindowsAndMessaging::GetClientRect(HWND(h.hwnd.get() as *mut _), &mut rect) }.ok()?;
            Some(((rect.right - rect.left).max(1) as u32, (rect.bottom - rect.top).max(1) as u32))
        }
        _ => None,
    }
}

const BLIT_WGSL: &str = r"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> offset: vec4<i32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy) - offset.xy;
    let size = vec2<i32>(textureDimensions(src));
    if (any(p < vec2<i32>(0)) || any(p >= size)) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return textureLoad(src, p, 0);
}
";

impl WgpuSwapchain {
    /// The window's size as far as it is known, `None` before any `set_size` where the window
    /// is not asked.
    fn window_size(&self) -> Option<(u32, u32)> {
        window_size(&self.window).or_else(|| *self.told.lock().unwrap())
    }

    fn new(gpu: Arc<Gpu>, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle, desc: &SwapchainDesc) -> Result<Self> {
        let (width, height) = match (desc.width, desc.height, window_size(&window)) {
            (0, _, Some(size)) | (_, 0, Some(size)) => size,
            (0, _, None) | (_, 0, None) => return Err(Error::Value("the wgpu backend needs the swapchain width and height for this window".into())),
            (w, h, _) => (w, h),
        };
        let surface = unsafe {
            instance(BackendOptions::default())
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(display), raw_window_handle: window })
        }
        .map_err(|e| Error::Backend(format!("unable to create wgpu surface: {e}")))?;
        let caps = surface.get_capabilities(&gpu.adapter);
        let mut config = surface
            .get_default_config(&gpu.adapter, width, height)
            .ok_or_else(|| Error::Backend("the surface is not supported by this adapter".into()))?;
        let wanted = wgpu_format(desc.format);
        let listed = pairs(&caps);
        let has = |space| listed.contains(&(desc.format, space));
        let space = match (wanted, desc.color_space) {
            // Exactly the pair asked for.
            (Some(f), Some(space)) if has(space) => {
                config.format = f;
                space
            }
            (_, Some(space)) => return Err(super::unlisted_pair(desc.format, space)),
            (Some(f), None) if has(ColorSpace::Srgb) => {
                config.format = f;
                ColorSpace::Srgb
            }
            // Half floats where they have no sRGB entry (D3D12 under wgpu) are scRGB, as on
            // the D3D12 backend.
            (Some(f), None) if has(ColorSpace::ScRgbLinear) => {
                config.format = f;
                ColorSpace::ScRgbLinear
            }
            // Prefer a plain 8 bit format (conversion happens in `present`).
            (_, None) => {
                let plain = caps.formats.iter().copied().find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm));
                config.format = plain.unwrap_or(config.format);
                ColorSpace::Srgb
            }
        };
        // Named, so that wgpu never chooses scRGB by itself; a fallback format it could only
        // show in another colour space keeps wgpu's own choice.
        if caps.color_spaces(config.format).contains(wgpu_color_space(space).to_color_spaces().unwrap()) {
            config.color_space = wgpu_color_space(space);
        }
        // Copies both ways and shader reads where the surface allows them: `acquire` gives the
        // surface texture itself.
        for usage in [wgpu::TextureUsages::COPY_DST, wgpu::TextureUsages::COPY_SRC, wgpu::TextureUsages::TEXTURE_BINDING] {
            if caps.usages.contains(usage) {
                config.usage |= usage;
            }
        }
        if !present_modes(&caps.present_modes).contains(&desc.present_mode) {
            return Err(super::unlisted_mode(desc.present_mode));
        }
        config.present_mode = wgpu_present_mode(desc.present_mode);
        config.desired_maximum_frame_latency = desc.num_buffers.saturating_sub(1).max(1);
        surface.configure(&gpu.device, &config);
        let format = if wanted == Some(config.format) { desc.format } else { formats_of(config.format).next().unwrap_or(desc.format) };
        Ok(Self { gpu, window, surface, format, space, present_mode: desc.present_mode, config: Mutex::new(config), told: Mutex::new(None), blit: Mutex::new(None), frame: Mutex::new(None), generation: Mutex::new(((0, 0), 0)) })
    }

    fn blit(&self, format: wgpu::TextureFormat) -> Blit {
        let device = &self.gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compushady present"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("compushady present"), source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("compushady present"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Blit { pipeline, layout, params }
    }
}

impl SwapchainImpl for WgpuSwapchain {
    fn format(&self) -> Format {
        self.format
    }

    fn color_space(&self) -> ColorSpace {
        self.space
    }

    /// What wgpu knows of the display: nits on Windows, the headroom on macOS, nothing
    /// elsewhere (`hdr` is then the swapchain's colour space, as on Vulkan). Browsers only say
    /// that a display could show HDR, which is not what `hdr` means: the default there.
    fn display_info(&self) -> DisplayInfo {
        if cfg!(target_arch = "wasm32") {
            return DisplayInfo::default();
        }
        let info = self.surface.display_hdr_info(&self.gpu.adapter);
        let nits = info.luminance.unwrap_or_default();
        DisplayInfo {
            hdr: info.coarse.and_then(|c| c.high_dynamic_range).unwrap_or(self.space.is_hdr()),
            max_luminance: nits.max_nits,
            max_full_frame_luminance: nits.max_full_frame_nits,
            min_luminance: nits.min_nits,
            sdr_white: nits.sdr_white_nits,
            edr_headroom: info.headroom.and_then(|h| h.current),
        }
    }

    fn set_hdr_metadata(&self, _metadata: &HdrMetadata) -> Result<()> {
        Err(Error::Unsupported("HDR metadata on the wgpu backend (wgpu sends none to the display)".into()))
    }

    fn present_mode(&self) -> crate::PresentMode {
        self.present_mode
    }

    fn size(&self) -> (u32, u32) {
        let mut c = self.config.lock().unwrap();
        // Follow window resizes, as the native swapchains do: not with an acquired texture
        // still to present, which wgpu refuses.
        if let Some((w, h)) = self.window_size() {
            if (w, h) != (c.width, c.height) && self.frame.lock().unwrap().is_none() {
                c.width = w;
                c.height = h;
                self.surface.configure(&self.gpu.device, &c);
            }
        }
        (c.width, c.height)
    }

    fn out_of_date(&self) -> bool {
        let c = self.config.lock().unwrap();
        self.window_size().is_some_and(|size| size != (c.width, c.height))
    }

    fn set_size(&self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            *self.told.lock().unwrap() = Some((width, height));
        }
    }

    /// The surface texture, a new texture object each frame (wgpu names no image).
    fn acquire(&self) -> Result<AcquiredImage> {
        SwapchainImpl::size(self);
        let config = self.config.lock().unwrap().clone();
        let frame = loop {
            match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => break Some(f),
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => self.surface.configure(&self.gpu.device, &config),
                // As `present`, which skips the frame: a stand-in texture that
                // `present_acquired` does not show.
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => break None,
                other => return Err(Error::Backend(format!("unable to acquire the next swapchain image: {other:?}"))),
            }
        };
        let texture = match &frame {
            Some(f) => f.texture.clone(),
            None => self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("compushady skipped swapchain frame"),
                size: wgpu::Extent3d { width: config.width.max(1), height: config.height.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: config.format,
                usage: config.usage,
                view_formats: &[],
            }),
        };
        let size = (texture.width(), texture.height());
        let generation = {
            let mut g = self.generation.lock().unwrap();
            if g.0 != size {
                *g = (size, g.1 + 1);
            }
            g.1
        };
        let desc = crate::TextureDesc::d2(size.0, size.1, self.format);
        let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), ..Default::default() });
        let row_pitch = (size.0 * desc.format.pixel_size().unwrap_or(4)).next_multiple_of(ROW_ALIGN);
        let bytes = row_pitch as u64 * size.1 as u64;
        let image = Arc::new(WgpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Texture { texture, view: view.clone(), single: view, format: config.format },
            info: ResourceInfo { texture: Some(desc), buffer: None, size: bytes, heap_size: bytes, row_pitch, heap_type: HeapType::Default },
            view_of: None,
            buffer_view: None,
        });
        *self.frame.lock().unwrap() = frame;
        Ok(AcquiredImage { index: 0, generation, image, desc })
    }

    fn present_acquired(&self) -> Result<()> {
        // None: the window was occluded at `acquire`, nothing to show (the core
        // refuses a present_acquired with nothing acquired).
        if let Some(frame) = self.frame.lock().unwrap().take() {
            // After the queue's submissions.
            self.gpu.queue.present(frame);
        }
        Ok(())
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = texture.as_any().downcast_ref::<WgpuResource>().ok_or_else(|| Error::Value("Expected a wgpu Texture object".into()))?;
        let Kind::Texture { texture: src_texture, format: src_format, .. } = &src.kind else {
            return Err(Error::Value("Expected a Texture2D object".into()));
        };
        SwapchainImpl::size(self);
        let config = self.config.lock().unwrap().clone();
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.gpu.device, &config);
                return Ok(());
            }
            other => return Err(Error::Backend(format!("unable to acquire the next swapchain image: {other:?}"))),
        };
        let t = src.info.texture.unwrap();
        let copy = *src_format == config.format && config.usage.contains(wgpu::TextureUsages::COPY_DST);
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        if copy {
            let width = t.width.min(config.width.saturating_sub(x));
            let height = t.height.min(config.height.saturating_sub(y));
            if width > 0 && height > 0 {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo { texture: src_texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyTextureInfo { texture: &frame.texture, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                );
            }
        } else {
            let mut blit = self.blit.lock().unwrap();
            let blit = blit.get_or_insert_with(|| self.blit(config.format));
            let offset: [i32; 4] = [x as i32, y as i32, 0, 0];
            let bytes: Vec<u8> = offset.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.gpu.queue.write_buffer(&blit.params, 0, &bytes);
            // Slice 0 of arrays, as a plain 2D view.
            let view = src_texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let group = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &blit.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: blit.params.as_entire_binding() },
                ],
            });
            let target = frame.texture.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("compushady present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&blit.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.gpu.checked(|| self.gpu.queue.submit([encoder.finish()]))?;
        self.gpu.queue.present(frame);
        Ok(())
    }
}

/// Copy `src` into `out` (same length), which may be uninitialised.
fn fill(out: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(out.len(), src.len());
    // SAFETY: both are `out.len()` bytes and cannot overlap (`out` is exclusively borrowed).
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr().cast(), src.len()) };
}
