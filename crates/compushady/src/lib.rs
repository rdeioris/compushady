//! # compushady
//!
//! Run GPU compute shaders with a tiny API on Vulkan, D3D12, Metal and WebGPU.
//!
//! ```no_run
//! use compushady::*;
//! let device = Device::best(BackendKind::platform_default())?;
//! let staging = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Upload, ..Default::default() })?;
//! let readback = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() })?;
//! staging.upload(b"hello!!!", 0)?;
//! staging.copy_to(&readback, &CopyRegion::default())?;
//! assert_eq!(readback.readback(0, 0)?, b"hello!!!");
//! # Ok::<(), compushady::Error>(())
//! ```

/// Compiles the README's examples with the doctests (`cargo test --doc`).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod backend;
mod bindings;
mod clusters;
mod command_list;
mod copy;
mod cross_device;
mod error;
#[cfg(test)]
mod fake;
mod accel;
mod fence;
mod heap;
mod layout;
mod lost;
mod micromap;
mod compress;
mod mips;
mod native;
mod oplog;
mod queries;
mod queue;
mod groups;
#[cfg(any(test, all(windows, feature = "d3d12")))]
mod h264;
#[allow(dead_code)] // each backend reads a part of it
mod av1_decode;
#[allow(dead_code)]
mod h264_decode;
#[allow(dead_code)]
mod h265_decode;
#[allow(dead_code)]
mod video_stream;
pub mod format;
mod raster_state;
mod rasterizer;
mod raytracer;
mod registers;
mod recorded;
mod render_pass;
mod scratch;
mod shared;
mod shared_timeline;
mod stamps;
pub mod shaders;
#[cfg(all(any(feature = "utils-window", feature = "utils-image", feature = "utils-video", feature = "utils-gamepad", feature = "utils-hid"), not(target_arch = "wasm32")))]
pub mod utils;
#[cfg(all(feature = "html", not(target_arch = "wasm32")))]
pub mod html;
#[cfg(feature = "onnx")]
pub mod onnx;
mod timestamps;
mod tracker;
mod types;
mod view;

use std::sync::{Arc, Mutex, Weak};

pub use accel::{AccelFlags, Blas, BlasDesc, BlasGeometry, BuildMode, BuildPreference, GeometryDesc, GeometryFlags, InstanceFlags, Tlas, TlasDesc, TlasInstance, TlasInstances, VertexFormat};
pub use backend::{AdapterSelector, BackendKind, BackendOptions, ResourceInfo, TileInfo};
use bindings::{BindingTable, Bindings};
pub use clusters::{Cluster, ClusterIndexFormat, ClusterInput, ClusterLimits, ClusterRefs, Clusters, ClustersDesc};
pub use command_list::CommandList;
use tracker::DeviceState;
use backend::{ComputeImpl, DeviceImpl, HeapImpl, ResourceImpl, SamplerImpl, SwapchainImpl};
pub use raw_window_handle;
pub use copy::{ResolvedCopy, resolve_copy, size_by_pitch};
pub use error::{Error, Result};
pub use fence::{Fence, GpuFuture};
pub use heap::{DescriptorHeap, DescriptorHeapDesc};
pub use layout::SubresourceLayout;
pub use lost::{DeviceLostReport, LostCandidate};
pub use native::{
    NATIVE_BACKEND_D3D12, NATIVE_BACKEND_METAL, NATIVE_BACKEND_VULKAN, NATIVE_STATE_COMMON, NATIVE_STATE_DENSITY_MAP, NATIVE_STATE_DEPTH_WRITE, NATIVE_STATE_RENDER_TARGET, NATIVE_VERSION, NATIVE_VULKAN_DYNAMIC_RENDERING, NATIVE_VULKAN_FRAGMENT_DENSITY_MAP, NATIVE_VULKAN_FRAGMENT_DENSITY_MAP_PLAIN_TARGETS, NATIVE_VULKAN_PRESENT_WAIT, NATIVE_VULKAN_MULTIVIEW,
    NATIVE_VULKAN_TIMELINE_SEMAPHORE, NativeDevice, NativeLock, NativeResource,
};
#[cfg_attr(not(any(feature = "vulkan", test)), allow(unused_imports))]
pub(crate) use native::QueueLock;
pub use micromap::{
    BlasMicromap, MICROMAP_BUILD_ALIGNMENT, MICROMAP_FULLY_OPAQUE, MICROMAP_FULLY_TRANSPARENT, MICROMAP_FULLY_UNKNOWN_OPAQUE, MICROMAP_FULLY_UNKNOWN_TRANSPARENT, MICROMAP_TRIANGLE_SIZE, Micromap, MicromapFormat, MicromapUsage, micro_triangle,
};
pub use format::{Format, Plane, PlaneInfo};
pub use rasterizer::{DISPATCH_MESH_ARGS_SIZE, DRAW_INDIRECT_ARGS_SIZE, DispatchMeshIndirect, DrawIndirect, Rasterizer, RasterizerDesc, Shading};
pub use raster_state::{BlendComponent, BlendFactor, BlendOp, BlendState, ColorWrites, CompareOp, CullMode, DepthBias, DepthState, Topology};
pub use raytracer::{DISPATCH_RAYS_ARGS_SIZE, HitGroup, RayTracer, RayTracerDesc};
pub use queries::{PipelineStatistics, Queries, QueryKind};
pub use queue::Queue;
pub use shared::{
    SHARED_FENCE_D3D12_FENCE, SHARED_FENCE_METAL_EVENT, SHARED_FENCE_OPAQUE_FD, SHARED_HANDLE_IOSURFACE, SHARED_FENCE_OPAQUE_WIN32, SHARED_FENCE_VERSION, SHARED_HANDLE_D3D11_TEXTURE, SHARED_HANDLE_D3D12_RESOURCE, SHARED_HANDLE_OPAQUE_FD,
    SHARED_HANDLE_OPAQUE_WIN32, SHARED_VERSION, SharedFence, SharedMemory,
};
pub use shared_timeline::SharedTimeline;
pub use recorded::RecordedList;
pub use render_pass::{AttributeFormat, ColorTarget, DRAW_INDEXED_INDIRECT_ARGS_SIZE, DepthTarget, IndexFormat, Load, Rect, RenderPassDesc, VertexAttribute, VertexBufferLayout, Viewport};
pub use shaders::{Diagnostic, Severity, Shader, ShaderSource};
pub use timestamps::TimestampQueries;
pub use types::*;
pub use view::{BufferViewDesc, ViewDesc};

/// A GPU.
#[derive(Clone)]
pub struct Device {
    inner: Arc<dyn DeviceImpl>,
    /// What the submitted command lists left each resource in (automatic barriers). Locked
    /// across a submission, which orders submissions with their state updates.
    state: Arc<Mutex<DeviceState>>,
    /// How long waiting for its fences took recently, per physical queue.
    waits: Arc<fence::QueueWaits>,
    /// `format_caps` answers, asked of the backend once per format.
    caps: Arc<Mutex<std::collections::HashMap<Format, FormatCaps>>>,
    /// `limits`, asked of the backend once (every buffer binding checks them).
    limits: Arc<std::sync::OnceLock<Limits>>,
    /// The sticky lost state, shared with its fences and objects.
    pub(crate) lost: Arc<lost::Lost>,
    /// The queues the backend created (spec 2026-12-02-async-queues §4.1).
    pub(crate) queues: Arc<queue::Queues>,
    /// Emptied command Vecs of ended render passes, for the next passes (their capacity).
    pub(crate) spare_commands: Arc<Mutex<Vec<Vec<render_pass::PassCommand>>>>,
}

/// A [`Device`] that does not keep it alive.
struct WeakDevice {
    inner: std::sync::Weak<dyn DeviceImpl>,
    state: std::sync::Weak<Mutex<DeviceState>>,
    waits: std::sync::Weak<fence::QueueWaits>,
    caps: std::sync::Weak<Mutex<std::collections::HashMap<Format, FormatCaps>>>,
    limits: std::sync::Weak<std::sync::OnceLock<Limits>>,
    lost: std::sync::Weak<lost::Lost>,
    queues: std::sync::Weak<queue::Queues>,
    spare_commands: std::sync::Weak<Mutex<Vec<Vec<render_pass::PassCommand>>>>,
}

impl WeakDevice {
    /// The device, while any handle of it is alive.
    fn upgrade(&self) -> Option<Device> {
        Some(Device {
            inner: self.inner.upgrade()?,
            state: self.state.upgrade()?,
            waits: self.waits.upgrade()?,
            caps: self.caps.upgrade()?,
            limits: self.limits.upgrade()?,
            lost: self.lost.upgrade()?,
            queues: self.queues.upgrade()?,
            spare_commands: self.spare_commands.upgrade()?,
        })
    }
}

/// The devices [`Device::adopt_native`] made, by native device: (backend, handles, features,
/// queue lock).
#[allow(clippy::type_complexity)]
static ADOPTED: Mutex<Vec<((u32, [u64; 8], u64, usize), WeakDevice)>> = Mutex::new(Vec::new());

/// `COMPUSHADY_BREADCRUMBS=1` turns breadcrumbs on whatever the options say.
pub(crate) fn breadcrumbs_from_env() -> bool {
    std::env::var("COMPUSHADY_BREADCRUMBS").is_ok_and(|v| v == "1")
}

/// The tracker key of a resource: the address of its backend object.
pub(crate) fn resource_key(r: &Arc<dyn ResourceImpl>) -> usize {
    Arc::as_ptr(r) as *const () as usize
}

/// The tracker key of what `r` shows: its texture for a texture view, its buffer for a buffer
/// view, itself otherwise.
pub(crate) fn tracked_key(r: &Arc<dyn ResourceImpl>) -> usize {
    tracked_parent(r).map_or_else(|| resource_key(r), resource_key)
}

/// The texture of a texture view, the buffer of a buffer view; `None` for a whole resource.
pub(crate) fn tracked_parent(r: &Arc<dyn ResourceImpl>) -> Option<&Arc<dyn ResourceImpl>> {
    r.view_of().map(|(p, _)| p).or_else(|| r.buffer_view_of().map(|(p, _)| p))
}

/// Refuse a buffer view where an operation takes a whole buffer (with offsets of its own).
pub(crate) fn not_a_buffer_view(r: &Resource, what: &str) -> Result<()> {
    if r.inner.buffer_view_of().is_some() {
        return Err(Error::Value(format!("{what}: a buffer view cannot be used here: give its buffer (and an offset)")));
    }
    Ok(())
}

/// Refuse what acceleration structures and micromaps are not built from: buffer views, and
/// cross-device buffers (their Vulkan buffers lack the usage, which drivers may refuse for
/// system memory).
pub(crate) fn not_a_build_input(r: &Resource, what: &str) -> Result<()> {
    not_a_buffer_view(r, what)?;
    if r.inner.host_memory() {
        return Err(Error::Unsupported(format!("{what}: a cross-device buffer cannot be a build input: copy it to a buffer of this device")));
    }
    Ok(())
}

/// The version and state checks of a resource to adopt.
fn check_native_resource(native: &NativeResource, texture: bool) -> Result<()> {
    if native.version != NATIVE_VERSION {
        return Err(Error::Unsupported(format!("native resource version {} (this copy has version {NATIVE_VERSION})", native.version)));
    }
    match native.state {
        NATIVE_STATE_COMMON => Ok(()),
        NATIVE_STATE_RENDER_TARGET | NATIVE_STATE_DEPTH_WRITE | NATIVE_STATE_DENSITY_MAP if texture => Ok(()),
        NATIVE_STATE_RENDER_TARGET | NATIVE_STATE_DEPTH_WRITE | NATIVE_STATE_DENSITY_MAP => Err(Error::Value("a buffer is adopted in NATIVE_STATE_COMMON only".into())),
        other => Err(Error::Value(format!("native resource state {other} is not defined"))),
    }
}

/// Forgets the tracked state of a resource when its backend object is freed, so that a later
/// allocation at the same address does not inherit it. Shared by the clones of a handle.
///
/// The `Weak` is what makes this race free: it pins the object's allocation (the `ArcInner`)
/// until the guard's fields drop, which is after `drop` below has run `forget`. So no new
/// resource can get this address between the free and the forget. Do not replace it with the
/// bare key.
struct TrackGuard {
    key: usize,
    resource: Weak<dyn ResourceImpl>,
    state: Weak<Mutex<DeviceState>>,
}

impl Drop for TrackGuard {
    fn drop(&mut self) {
        // Pipelines, fences or lists may still hold the object: then its state stays (a new
        // resource at the same address resets it at creation instead).
        if self.resource.strong_count() == 0
            && let Some(state) = self.state.upgrade()
        {
            state.lock().unwrap_or_else(|e| e.into_inner()).forget(self.key);
        }
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").field("backend", &self.backend()).field("info", self.info()).finish()
    }
}

impl Device {
    /// All devices exposed by a backend.
    pub fn discover(kind: BackendKind) -> Result<Vec<Device>> {
        Self::discover_with(kind, BackendOptions::default())
    }

    pub fn discover_with(kind: BackendKind, mut options: BackendOptions) -> Result<Vec<Device>> {
        options.breadcrumbs |= breadcrumbs_from_env();
        options.video |= std::env::var("COMPUSHADY_VIDEO").is_ok_and(|v| v == "1");
        options.pipeline_cache |= std::env::var("COMPUSHADY_PIPELINE_CACHE").is_ok_and(|v| v == "1");
        Ok(backend::discover(kind, options)?.into_iter().map(|d| Device::wrap(d, options.breadcrumbs)).collect())
    }

    /// This device without keeping it alive ([`WeakDevice::upgrade`] gives it back).
    fn downgrade(&self) -> WeakDevice {
        WeakDevice {
            inner: Arc::downgrade(&self.inner),
            state: Arc::downgrade(&self.state),
            waits: Arc::downgrade(&self.waits),
            caps: Arc::downgrade(&self.caps),
            limits: Arc::downgrade(&self.limits),
            lost: Arc::downgrade(&self.lost),
            queues: Arc::downgrade(&self.queues),
            spare_commands: Arc::downgrade(&self.spare_commands),
        }
    }

    fn wrap(inner: Arc<dyn DeviceImpl>, breadcrumbs: bool) -> Device {
        let lost = lost::Lost::new(&inner, breadcrumbs);
        let queues = Arc::new(queue::Queues::new(&inner));
        Device { inner, state: Arc::new(Mutex::new(DeviceState::new())), waits: Arc::default(), caps: Arc::default(), limits: Arc::default(), lost, queues, spare_commands: Arc::default() }
    }

    /// The device was lost (spec §6.1): every later fallible call on it or its objects returns
    /// [`Error::DeviceLost`]. Recovery means a new `Device`.
    pub fn is_lost(&self) -> bool {
        self.lost.is_lost()
    }

    /// Write the driver's pipeline cache ([`BackendOptions::pipeline_cache`]) to its file now,
    /// if pipelines were added since it was read or last written. Dropping the device does the
    /// same; this is for a program that never drops it, or that the system ends without notice
    /// (an Android app). Callable from any thread, while others create pipelines. Returns
    /// whether a file was written: `false` with the option off, on a lost device, and on a
    /// backend with no such cache.
    pub fn save_pipeline_cache(&self) -> bool {
        !self.is_lost() && self.inner.save_pipeline_cache()
    }

    /// `Err(DeviceLost)` once the device is lost.
    pub(crate) fn alive(&self) -> Result<()> {
        self.lost.check()
    }

    /// Mark the device lost with `reason`, as a backend would (tests).
    #[doc(hidden)]
    pub fn debug_lose(&self, reason: &str) {
        let _ = self.lost.mark(reason.to_string());
    }

    /// Ask the backend whether the device is lost, as the next fallible call would, and make
    /// the loss sticky: `Err(DeviceLost)` once it is (bindings that saw a backend message of a
    /// loss: the WASM crate).
    #[doc(hidden)]
    pub fn poll_lost(&self) -> Result<()> {
        self.lost.poll()
    }

    /// Which breadcrumbs this device records (tests): "none" without breadcrumbs. On Vulkan,
    /// `COMPUSHADY_VULKAN_NV_CHECKPOINTS=1` prefers VK_NV_device_diagnostic_checkpoints over
    /// VK_AMD_buffer_marker where the driver has both (tests only, not a supported option).
    #[doc(hidden)]
    pub fn debug_breadcrumb_kind(&self) -> &'static str {
        if self.lost.breadcrumbs { self.inner.breadcrumb_kind() } else { "none" }
    }

    /// The report a loss would carry now, without losing the device (tests; `None` without
    /// breadcrumbs). Meaningful with VK_AMD_buffer_marker only (the plan's Q20): elsewhere the
    /// breadcrumbs are read only after a loss, so this gives the fence-state fallback.
    #[doc(hidden)]
    pub fn debug_breadcrumb_report(&self) -> Option<DeviceLostReport> {
        self.lost.current_report()
    }

    /// A backend call's result through the lost state: a loss it reports becomes sticky
    /// (creations, review M-5).
    pub(crate) fn observe<T>(&self, r: Result<T>) -> Result<T> {
        self.lost.observe(r)
    }

    /// Free what dropped fences left for work that has completed since, as the next submission
    /// does (the WASM crate, when work completes). Not to be called with the device state locked.
    #[doc(hidden)]
    pub fn free_finished(&self) {
        self.waits.parked.sweep();
    }

    /// What this device can do with `format` (spec §5): all false for unknown formats.
    pub fn format_caps(&self, format: Format) -> FormatCaps {
        if format.name().is_none() {
            return FormatCaps::default();
        }
        // Not held across the backend query: a miss on one thread does not stall the others
        // (two threads may both query a format once).
        if let Some(caps) = self.caps.lock().unwrap_or_else(|e| e.into_inner()).get(&format) {
            return *caps;
        }
        let caps = self.inner.format_caps(format);
        // Empty caps are not cached: a backend that could not query the device (Vulkan before
        // its logical device opens) reports nothing, and a later query may succeed.
        if caps == FormatCaps::default() {
            return caps;
        }
        *self.caps.lock().unwrap_or_else(|e| e.into_inner()).entry(format).or_insert(caps)
    }

    /// The browser's `GPUDevice` behind a WebGPU device; `None` on the others.
    #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
    pub fn webgpu_device(&self) -> Option<wasm_bindgen::JsValue> {
        self.inner.js_device()
    }

    /// A `GPUTexture` of [`Device::webgpu_device`] that someone else owns (an `XRGPUSubImage`'s,
    /// an engine's): never destroyed here. A 2D texture or array of one sample; what is done
    /// with it needs its `usage`. `Unsupported` on the other backends.
    #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
    pub fn adopt_webgpu_texture(&self, texture: &wasm_bindgen::JsValue) -> Result<Texture> {
        self.alive()?;
        let inner = self.observe(self.inner.adopt_js_texture(texture))?;
        Ok(self.adopted(inner))
    }

    /// Both handles are the same device (public for the WASM crate).
    #[doc(hidden)]
    pub fn same(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }

    /// A new resource: drop any state left at its address, and forget it once it is freed.
    ///
    /// Only called by [`new_resource`](Self::new_resource) and
    /// [`create_blas_with`](Self::create_blas_with), which take the backend object straight
    /// from its creation: tracking resets the state, so it must come before any command list
    /// uses the object (lists such as `init_texture` and `build_blas` take the core handle these
    /// return, never the bare object), or the state that list committed would be wiped.
    fn track(&self, inner: &Arc<dyn ResourceImpl>) -> Arc<TrackGuard> {
        let key = resource_key(inner);
        self.state.lock().unwrap_or_else(|e| e.into_inner()).forget(key);
        Arc::new(TrackGuard { key, resource: Arc::downgrade(inner), state: Arc::downgrade(&self.state) })
    }

    /// The core handle of a backend object just created: tracked first (see [`track`](Self::track)).
    fn new_resource(&self, inner: Arc<dyn ResourceImpl>, heap: Option<&Heap>) -> Resource {
        let tracked = Some(self.track(&inner));
        Resource { inner, _heap: heap.cloned(), device: self.clone(), _tracked: tracked, label: Arc::default() }
    }

    /// Open the best device of a backend without blocking: the only way to get a device in a
    /// browser (WebGPU adapters and devices are requested asynchronously).
    pub async fn request_async(kind: BackendKind) -> Result<Device> {
        Self::request_async_with(kind, BackendOptions::default()).await
    }

    pub async fn request_async_with(kind: BackendKind, mut options: BackendOptions) -> Result<Device> {
        options.breadcrumbs |= breadcrumbs_from_env();
        options.video |= std::env::var("COMPUSHADY_VIDEO").is_ok_and(|v| v == "1");
        options.pipeline_cache |= std::env::var("COMPUSHADY_PIPELINE_CACHE").is_ok_and(|v| v == "1");
        #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
        if kind == BackendKind::WebGpu {
            return Ok(Device::wrap(backend::webgpu::request(options).await?, options.breadcrumbs));
        }
        #[cfg(all(feature = "webgl2", target_arch = "wasm32"))]
        if kind == BackendKind::WebGl2 {
            return Ok(Device::wrap(backend::webgl2::request(options).await?, options.breadcrumbs));
        }
        Self::pick_best(Self::discover_with(kind, options)?)
    }

    /// The device of one adapter of `kind`, by LUID ([`DeviceInfo::luid`]), creating nothing on
    /// the other adapters: what [`Device::discover`] followed by a search costs on every adapter
    /// (a D3D12 probe each, which takes hundreds of milliseconds in a browser's process), this
    /// pays on one. `Error::Value` when no adapter has the LUID.
    pub fn open(kind: BackendKind, luid: [u8; 8]) -> Result<Device> {
        Self::open_with(kind, AdapterSelector::Luid(luid), BackendOptions::default())
    }

    /// As [`Device::open`], with `options` and an [`AdapterSelector`] (a LUID or an index).
    pub fn open_with(kind: BackendKind, adapter: AdapterSelector, options: BackendOptions) -> Result<Device> {
        let devices = Self::discover_with(kind, BackendOptions { adapter: Some(adapter), ..options })?;
        devices.into_iter().next().ok_or_else(|| Error::Value(format!("no {} adapter {adapter:?}", kind.name())))
    }

    /// The device compushady picks by default: hardware first, then discrete, then most video memory
    /// in whole GiB, then the first listed (see [`Device::pick_best`]).
    pub fn best(kind: BackendKind) -> Result<Device> {
        Self::pick_best(Self::discover(kind)?)
    }

    /// The best device that has every feature set in `required`, in the order of
    /// [`Device::best`]; `Error::Unsupported` naming what is missing when none has them all.
    ///
    /// ```no_run
    /// # use compushady::*;
    /// let required = Capabilities { raytracing: true, opacity_micromap: true, ..Default::default() };
    /// let device = Device::best_with(BackendKind::platform_default(), &required)?;
    /// # Ok::<(), Error>(())
    /// ```
    pub fn best_with(kind: BackendKind, required: &Capabilities) -> Result<Device> {
        Self::pick_best_with(Self::discover(kind)?, required)
    }

    /// The best of `devices`, as [`Device::best`] orders them.
    pub fn pick_best(devices: Vec<Device>) -> Result<Device> {
        Self::ranked(devices).into_iter().next().ok_or_else(|| Error::Backend("no GPU device found".into()))
    }

    /// The best of `devices` with the features of `required` (see [`Device::best_with`]).
    pub fn pick_best_with(devices: Vec<Device>, required: &Capabilities) -> Result<Device> {
        let mut lacking = Vec::new();
        // Asking for the capabilities may open the device: best first, and no further than needed.
        for d in Self::ranked(devices) {
            let missing = d.capabilities().missing(required);
            if missing.is_empty() {
                return Ok(d);
            }
            lacking.push(format!("{} lacks {}", d.info().name, missing.join(", ")));
        }
        if lacking.is_empty() {
            return Err(Error::Backend("no GPU device found".into()));
        }
        Err(Error::Unsupported(format!("no device has the required features: {}", lacking.join("; "))))
    }

    /// `devices`, the best first.
    fn ranked(mut devices: Vec<Device>) -> Vec<Device> {
        // Whole GiB: drivers count the memory of equal cards a little differently (NVIDIA's
        // Vulkan heaps include the CPU-visible window twice).
        // Of equals, the first listed: DXGI lists the adapter driving the displays first, and
        // can list the same GPU again with no display (a virtual display driver's), where every
        // present to a window costs a copy to the other adapter.
        devices.sort_by_key(|d| {
            let i = d.info();
            std::cmp::Reverse((i.is_hardware, i.is_discrete, i.dedicated_video_memory.saturating_add(1 << 29) >> 30))
        });
        devices
    }

    pub fn backend(&self) -> BackendKind {
        self.inner.backend()
    }
    pub fn info(&self) -> &DeviceInfo {
        self.inner.info()
    }
    pub fn capabilities(&self) -> Capabilities {
        let mut caps = self.inner.capabilities();
        // An aliased copy queue writes timestamps as the main queue does (spec
        // 2026-12-02-async-queues §3.3).
        if self.queues.aliased(QueueKind::Copy) {
            caps.copy_timestamps = caps.timestamps;
        }
        caps
    }
    /// Sizes and counts of the device ([`Limits`]).
    pub fn limits(&self) -> Limits {
        *self.limits.get_or_init(|| self.inner.limits())
    }
    pub fn shader_binary_type(&self) -> ShaderBinaryType {
        self.inner.shader_binary_type()
    }
    /// The blob of `shader` for this device. A shader built with 16-bit types, or using 64-bit
    /// atomics, is refused on a device without them (`shaders::check_features`).
    pub(crate) fn pipeline_blob(&self, shader: &(impl ShaderSource + ?Sized)) -> Result<Arc<ShaderBlob>> {
        let blob = shader.blob_for(self.shader_binary_type())?;
        crate::shaders::check_features(&blob, &self.capabilities(), self.inner.int64_ops(), &self.info().name)?;
        Ok(blob)
    }
    pub fn debug_messages(&self) -> Vec<String> {
        self.inner.debug_messages()
    }
    /// How render passes are recorded (tests): Vulkan "dynamic-rendering" or "render-pass",
    /// "native" elsewhere.
    #[doc(hidden)]
    pub fn debug_render_path(&self) -> &'static str {
        self.inner.render_path()
    }
    /// A new device on the same adapter that records render passes as
    /// `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1` makes it (tests: Vulkan only).
    #[doc(hidden)]
    pub fn debug_render_pass_fallback(&self) -> Option<Device> {
        self.inner.render_pass_fallback().map(|d| Device::wrap(d, self.lost.breadcrumbs))
    }
    /// Framebuffers in the render pass cache (tests: Vulkan only, 0 elsewhere).
    #[doc(hidden)]
    pub fn debug_framebuffer_count(&self) -> usize {
        self.inner.framebuffer_count()
    }
    /// A Vulkan portability implementation such as MoltenVK (tests: false elsewhere).
    #[doc(hidden)]
    pub fn debug_portability(&self) -> bool {
        self.inner.portability()
    }
    /// Vulkan synchronization validation is on for this device (tests: debug devices with the
    /// validation layer and VK_EXT_validation_features; false elsewhere).
    #[doc(hidden)]
    pub fn debug_sync_validation(&self) -> bool {
        self.inner.sync_validation()
    }
    /// Write `buffer` on the main and the compute queue with nothing between the two
    /// submissions, and wait for both (tests, Vulkan with a separate compute queue only): a
    /// cross-queue hazard for synchronization validation. The core doesn't see the writes.
    #[doc(hidden)]
    pub fn debug_cross_queue_hazard(&self, buffer: &Resource) -> Result<()> {
        self.alive()?;
        if !Arc::ptr_eq(&buffer.device.inner, &self.inner) {
            return Err(Error::Value("the buffer belongs to another device".into()));
        }
        self.inner.debug_cross_queue_hazard(buffer.inner.as_ref())
    }

    pub fn create_heap(&self, heap_type: HeapType, size: u64) -> Result<Heap> {
        self.alive()?;
        if size == 0 {
            return Err(Error::Heap("zero size heap".into()));
        }
        Ok(Heap { inner: self.observe(self.inner.create_heap(heap_type, size))? })
    }

    pub fn create_buffer(&self, desc: BufferDesc) -> Result<Buffer> {
        self.create_buffer_placed(desc, None)
    }

    /// Create a buffer placed in `heap` at `offset` (or self-allocated with `None`).
    pub fn create_buffer_placed(&self, desc: BufferDesc, heap: Option<(&Heap, u64)>) -> Result<Buffer> {
        self.alive()?;
        self.check_buffer_desc(&desc)?;
        if let Some((h, _)) = heap {
            if h.heap_type() != desc.heap_type {
                return Err(Error::Buffer("Unsupported heap type".into()));
            }
        }
        if desc.shared {
            self.check_shared(desc.sparse, heap.is_some())?;
        }
        Ok(self.new_resource(self.observe(self.inner.create_buffer(&desc, heap.map(|(h, o)| (&h.inner, o))))?, heap.map(|(h, _)| h)))
    }

    pub fn create_texture(&self, desc: TextureDesc) -> Result<Texture> {
        self.create_texture_placed(desc, None)
    }

    /// What a `shared` description needs beyond its own fields.
    fn check_shared(&self, sparse: bool, placed: bool) -> Result<()> {
        if !self.capabilities().shared_memory {
            return Err(Error::Unsupported(format!("shared resources on this device ({} backend)", self.backend().name())));
        }
        if sparse {
            return Err(Error::Unsupported("shared sparse resources".into()));
        }
        if placed {
            return Err(Error::Unsupported("shared resources placed in a heap (they own their allocation)".into()));
        }
        Ok(())
    }

    /// The size and format checks of a new buffer (also of an adopted one).
    fn check_buffer_desc(&self, desc: &BufferDesc) -> Result<()> {
        if desc.size == 0 {
            return Err(Error::Buffer("zero size buffer".into()));
        }
        if desc.shared && desc.heap_type != HeapType::Default {
            return Err(Error::Unsupported("shared Upload or Readback buffers (only HeapType::Default memory is shared)".into()));
        }
        if let Some(format) = desc.format {
            // typed buffers keep the formats of earlier releases (not RGB9E5, RG11B10 or any new one)
            if format.pixel_size().is_none() || format.has_stencil() || !crate::backend::legacy_caps(format).sampled {
                return Err(Error::Buffer("invalid pixel format".into()));
            }
        }
        Ok(())
    }

    pub fn create_texture_placed(&self, desc: TextureDesc, heap: Option<(&Heap, u64)>) -> Result<Texture> {
        self.alive()?;
        self.check_texture_desc(&desc)?;
        if let Some((h, _)) = heap {
            if h.heap_type() != HeapType::Default {
                let msg = "Unsupported heap type".to_string();
                return Err(match desc.dimension {
                    TextureDimension::D1 => Error::Texture1D(msg),
                    TextureDimension::D2 => Error::Texture2D(msg),
                    TextureDimension::D3 => Error::Texture3D(msg),
                });
            }
        }
        if desc.shared {
            self.check_shared(desc.sparse, heap.is_some())?;
        }
        if desc.transient && heap.is_some() {
            return Err(Error::Unsupported("transient textures placed in a heap".into()));
        }
        if (desc.samples > 1 || desc.subsampled) && heap.is_some() {
            return Err(Error::Unsupported("multisampled and subsampled textures placed in a heap".into()));
        }
        let texture = self.new_resource(self.observe(self.inner.create_texture(&desc, heap.map(|(h, o)| (&h.inner, o))))?, heap.map(|(h, _)| h));
        if self.inner.needs_texture_init() {
            let mut list = self.create_command_list()?;
            list.init_texture(&texture)?;
            Device::finish(self.submit(list)?)?;
        }
        Ok(texture)
    }

    /// The size, mip and format checks of a new texture (also of an adopted one).
    fn check_texture_desc(&self, desc: &TextureDesc) -> Result<()> {
        if desc.width == 0 {
            return Err(Error::Value("invalid width".into()));
        }
        if desc.height == 0 {
            return Err(Error::Value("invalid height".into()));
        }
        if desc.depth == 0 {
            return Err(Error::Value("invalid depth".into()));
        }
        if desc.slices == 0 {
            return Err(Error::Value("invalid number of slices".into()));
        }
        if desc.mips == 0 || desc.mips > desc.max_mips() {
            return Err(Error::Value(format!("invalid number of mips {} (1 to {} for this size)", desc.mips, desc.max_mips())));
        }
        if desc.sparse && desc.mips > 1 {
            return Err(Error::Unsupported("sparse textures with mipmaps".into()));
        }
        if desc.format.name().is_none() {
            return Err(Error::Value("invalid pixel format".into()));
        }
        layout::check_texture(desc)?;
        if desc.subsampled {
            if !self.capabilities().density_map {
                return Err(Error::Unsupported(format!("subsampled textures on this {} device (Capabilities::density_map)", self.backend().name())));
            }
            if desc.dimension != TextureDimension::D2 || desc.mips != 1 || desc.samples > 1 || desc.sparse || desc.shared || desc.format.is_planar() || desc.format.is_compressed() {
                return Err(Error::Value("a subsampled texture is a 2D texture of one mip and one sample, not sparse, shared, planar or compressed".into()));
            }
        }
        if desc.shared && desc.format.is_planar() {
            return Err(Error::Unsupported("shared planar textures".into()));
        }
        if self.format_caps(desc.format) == FormatCaps::default() {
            return Err(Error::Unsupported(format!("format {} is not supported by this device", desc.format.name().unwrap_or("?"))));
        }
        if desc.transient {
            let caps = self.format_caps(desc.format);
            if desc.dimension != TextureDimension::D2 || !(caps.render || caps.depth) || desc.sparse || desc.shared || desc.mutable_format || desc.subsampled || desc.format.is_planar() || desc.format.has_stencil() {
                // Stencil is always stored (`DepthTarget::stencil`); a subsampled texture is read
                // as an SRV.
                return Err(Error::Unsupported(format!(
                    "a transient {} texture: only a plain 2D render or depth target without stencil can be transient",
                    desc.format.name().unwrap_or("?")
                )));
            }
        }
        self.check_samples(desc)
    }

    /// What a multisampled description needs: a count that exists, a plain 2D target, and a
    /// count the device has for the format.
    fn check_samples(&self, desc: &TextureDesc) -> Result<()> {
        if !SAMPLE_COUNTS.contains(&desc.samples) {
            return Err(Error::Value(format!("invalid number of samples {} (1, 2, 4 or 8)", desc.samples)));
        }
        if desc.samples == 1 {
            return Ok(());
        }
        let name = desc.format.name().unwrap_or("?");
        if desc.dimension != TextureDimension::D2 {
            return Err(Error::Value("multisampled textures are 2D textures".into()));
        }
        if desc.mips != 1 {
            return Err(Error::Value(format!("a multisampled texture has one mip ({} given): resolve it into a texture with mips", desc.mips)));
        }
        // Several slices: the targets of a multisampled multiview pass, one slice a view.
        if desc.slices > 1 && !matches!(self.backend(), BackendKind::D3D12 | BackendKind::Vulkan) {
            return Err(Error::Unsupported(format!("multisampled textures of several slices on {}", self.backend().name())));
        }
        if desc.sparse || desc.shared || desc.mutable_format {
            return Err(Error::Unsupported("sparse, shared or mutable_format multisampled textures".into()));
        }
        let caps = self.format_caps(desc.format);
        if !(caps.render || caps.depth) {
            return Err(Error::Unsupported(format!("multisampled {name} textures: the format is neither a render target nor a depth target on this device")));
        }
        let counts = self.sample_counts(desc.format);
        if !counts.contains(&desc.samples) {
            return Err(Error::Unsupported(format!("{} samples of {name} on this device (sample_counts: {counts:?})", desc.samples)));
        }
        Ok(())
    }

    /// A render pass can resolve a multisampled integer colour target (`*_UINT`, `*_SINT`):
    /// its [`ColorTarget::resolve`] then takes each pixel's sample zero, the value of the one
    /// fragment that covered that sample. A resolve outside a pass
    /// ([`Resource::resolve_to`], [`CommandList::resolve`]) still refuses integer formats.
    /// Vulkan with dynamic rendering; false elsewhere.
    pub fn resolves_integer_in_pass(&self) -> bool {
        self.inner.resolves_integer_in_pass()
    }

    /// A render pass can resolve its multisampled depth target ([`DepthTarget::resolve`]): each
    /// pixel takes its sample zero's depth. Vulkan with dynamic rendering (Vulkan 1.2's
    /// `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`); false elsewhere.
    pub fn resolves_depth_in_pass(&self) -> bool {
        self.inner.resolves_depth_in_pass()
    }

    /// Transient textures ([`TextureDesc::transient`]) get no memory of their own on this
    /// device ([`Resource::memoryless`]): a Vulkan device with a `LAZILY_ALLOCATED` memory type
    /// (tilers: Mali, Adreno, PowerVR, Apple through MoltenVK), Metal on Apple GPUs. False on
    /// desktop GPUs, D3D12 and WebGPU, where a transient texture is an ordinary one.
    pub fn memoryless_targets(&self) -> bool {
        self.inner.memoryless_targets()
    }

    /// The device puts a pixel's samples at the standard locations: of 4, sample zero at
    /// (0.375, 0.125) in the pixel, x right and y down (Vulkan's `standardSampleLocations`, the
    /// D3D12 and Metal patterns). A resolve to sample zero then reads the depth there.
    pub fn standard_sample_locations(&self) -> bool {
        self.inner.standard_sample_locations()
    }

    /// The sample counts a 2D texture of `format` can have on this device
    /// ([`TextureDesc::samples`]), in ascending order: always 1 for a format the device has,
    /// then those of 2, 4 and 8 the device renders into. Empty for a format the device lacks.
    pub fn sample_counts(&self, format: Format) -> Vec<u32> {
        let caps = self.format_caps(format);
        if caps == FormatCaps::default() {
            return Vec::new();
        }
        let mask = if (caps.render || caps.depth) && !format.is_planar() && format.block_extent() == (1, 1) { self.inner.sample_counts(format) } else { 0 };
        SAMPLE_COUNTS.into_iter().filter(|n| *n == 1 || mask & n != 0).collect()
    }

    /// This device for another copy of compushady in the process ([`Device::adopt_native`]).
    /// This device must outlive every device adopted from it. `Unsupported` on WebGPU.
    pub fn export_native(&self) -> Result<NativeDevice> {
        self.alive()?;
        self.inner.export_native()
    }

    /// The device `native` exported by another copy (spec 2026-12-08-native-adopt §3.1). The
    /// two copies share its queues under `native.queue_lock`.
    ///
    /// Or a Vulkan device someone else created (an OpenXR runtime under XR_KHR_vulkan_enable2,
    /// or the application with the extensions XR_KHR_vulkan_enable asks for), in a struct filled
    /// by hand: `handles` as [`NativeDevice`] lists them (one queue is enough: the others
    /// `u64::MAX`), `features` 0 or any of `NATIVE_VULKAN_*`, and `queue_lock` the owner's, or
    /// zero for one made here, which [`Device::export_native`] of the result then gives: the
    /// owner holds it around its own queue calls, and around what OpenXR makes with the queue
    /// (`xrBeginFrame`, `xrEndFrame`, `xrAcquireSwapchainImage`, `xrReleaseSwapchainImage`). The
    /// result uses what the device was declared with and nothing else, and destroys neither the
    /// device nor the instance: drop it, and everything made from it, before they go.
    ///
    /// Dropping it and everything made from it blocks, at the last object's drop, until the waits
    /// between it and other devices ([`Queue::wait`]) are over, so give any CPU signal they depend
    /// on first.
    ///
    /// # Safety
    /// `native` comes from [`Device::export_native`] (any copy) and its device is alive. Or it
    /// names a live Vulkan 1.1 (or later) instance and device, the main queue of a family with
    /// graphics and compute, the device created with every core feature
    /// (`VkPhysicalDeviceFeatures`) its physical device has and with what `features` declares.
    pub unsafe fn adopt_native(native: &NativeDevice) -> Result<Device> {
        if native.version != NATIVE_VERSION {
            return Err(Error::Unsupported(format!("native device version {} (this copy has version {NATIVE_VERSION})", native.version)));
        }
        // One Device per native device: adopting a device that is already adopted, and still
        // alive, gives the same Device (the same tracker, queues and lost state), so its
        // objects mix in one command list whichever adoption made them.
        let key = (native.backend, native.handles, native.features, native.queue_lock.ctx as usize);
        let mut adopted = ADOPTED.lock().unwrap_or_else(|e| e.into_inner());
        adopted.retain(|(_, d)| d.upgrade().is_some());
        if let Some(device) = adopted.iter().find(|(k, _)| *k == key).and_then(|(_, d)| d.upgrade()) {
            return Ok(device);
        }
        let device = Device::wrap(unsafe { crate::backend::adopt(native)? }, false);
        adopted.push((key, device.downgrade()));
        Ok(device)
    }

    /// A buffer exported by the other copy sharing this device (spec §3.2), resting in COMMON.
    ///
    /// # Safety
    /// `native` comes from [`Resource::export_native`] of a buffer of this device, of `desc`,
    /// alive as long as the result.
    pub unsafe fn adopt_buffer(&self, native: &NativeResource, desc: BufferDesc) -> Result<Buffer> {
        self.alive()?;
        check_native_resource(native, false)?;
        self.check_buffer_desc(&desc)?;
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse buffer".into()));
        }
        let inner = self.observe(unsafe { self.inner.adopt_buffer(native, &desc) })?;
        Ok(self.adopted(inner))
    }

    /// As [`Device::adopt_buffer`], for a texture of `desc`.
    ///
    /// `native.state` says where the texture is now, and every submission that uses it leaves
    /// it there. [`NATIVE_STATE_COMMON`] for a texture of another copy of compushady. A texture
    /// someone else made (handles filled by hand) may instead be a render target:
    /// [`NATIVE_STATE_RENDER_TARGET`], or [`NATIVE_STATE_DEPTH_WRITE`] for a depth format. That
    /// is an image of an OpenXR swapchain between acquire and release, which a render pass then
    /// draws to with no copy and no extra transition. On main queue lists, and such a texture
    /// is not exported again.
    ///
    /// On Vulkan the two states are the layouts COLOR_ATTACHMENT_OPTIMAL and
    /// DEPTH_STENCIL_ATTACHMENT_OPTIMAL (the latter for `D32_FLOAT` only: `Unsupported` for a
    /// depth format with stencil), and `handles[1]`, the `VkDeviceMemory`, may be 0: the image
    /// and its memory stay the owner's. The image must have been created with the usage of
    /// everything done with it here (a render target that is also copied from needs
    /// TRANSFER_SRC), which is not checked.
    ///
    /// # Safety
    /// As [`Device::adopt_buffer`]; in a render target state, the texture is in that state.
    pub unsafe fn adopt_texture(&self, native: &NativeResource, desc: TextureDesc) -> Result<Texture> {
        self.alive()?;
        check_native_resource(native, true)?;
        self.check_texture_desc(&desc)?;
        if desc.sparse || desc.samples > 1 {
            return Err(Error::Unsupported("adopting a sparse or multisampled texture".into()));
        }
        if native.state == NATIVE_STATE_DENSITY_MAP {
            return Err(Error::Value("NATIVE_STATE_DENSITY_MAP is for Device::adopt_density_map".into()));
        }
        if desc.subsampled && native.state != NATIVE_STATE_RENDER_TARGET && native.state != NATIVE_STATE_DEPTH_WRITE {
            return Err(Error::Value("a subsampled texture is adopted as a render target (NATIVE_STATE_RENDER_TARGET or NATIVE_STATE_DEPTH_WRITE)".into()));
        }
        let rest = match native.state {
            NATIVE_STATE_RENDER_TARGET | NATIVE_STATE_DEPTH_WRITE => {
                let depth = native.state == NATIVE_STATE_DEPTH_WRITE;
                if depth != desc.format.is_depth() {
                    return Err(Error::Value("NATIVE_STATE_DEPTH_WRITE is for depth formats, NATIVE_STATE_RENDER_TARGET for the others".into()));
                }
                Some(if depth { tracker::Access::DepthTarget } else { tracker::Access::ColorTarget })
            }
            _ => None,
        };
        // No init: the exporter initialised it.
        let inner = self.observe(unsafe { self.inner.adopt_texture(native, &desc) })?;
        let texture = self.adopted(inner);
        if let Some(access) = rest {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).rest_as(tracked_key(&texture.inner), access);
        }
        Ok(texture)
    }

    /// A density map someone else made and owns, of `width` x `height` texels: the image an
    /// OpenXR runtime hands out for a swapchain it foveates (`XR_FB_foveation_vulkan`:
    /// `XrSwapchainImageFoveationVulkanFB`), which says where the eye will not see the
    /// difference. Passes take it with
    /// [`CommandList::set_density_map`](crate::CommandList::set_density_map) like a map of
    /// [`create_density_map`](Self::create_density_map), and the pipelines drawn with it have
    /// [`RasterizerDesc::density_map`]. It is never written, copied or bound here: the owner
    /// fills it, and it must hold its densities whenever a pass that uses it is recorded.
    ///
    /// `native` is filled by hand: `handles[0]` the `VkImage` (`R8G8_UNORM`, created with
    /// FRAGMENT_DENSITY_MAP usage), `handles[1]` 0, and `state`
    /// [`NATIVE_STATE_DENSITY_MAP`]: the image is in FRAGMENT_DENSITY_MAP_OPTIMAL_EXT and
    /// stays there. The targets of such a swapchain are usually subsampled: adopt them with
    /// [`TextureDesc::subsampled`]. Vulkan devices with
    /// [`Capabilities::density_map`](crate::Capabilities::density_map) only.
    ///
    /// # Safety
    /// `native` names a live image as described, of this device, that outlives the result and
    /// every submission that uses it.
    pub unsafe fn adopt_density_map(&self, native: &NativeResource, width: u32, height: u32) -> Result<Texture> {
        unsafe { self.adopt_density_map_array(native, width, height, 1) }
    }

    /// As [`adopt_density_map`](Self::adopt_density_map), for an image of `slices` layers: the
    /// map of a multiview pass over that many views, what a runtime hands out for a swapchain
    /// of two-layer (stereo) images.
    ///
    /// # Safety
    /// As [`adopt_density_map`](Self::adopt_density_map); the image has `slices` layers.
    pub unsafe fn adopt_density_map_array(&self, native: &NativeResource, width: u32, height: u32, slices: u32) -> Result<Texture> {
        self.alive()?;
        check_native_resource(native, true)?;
        if self.density_map_limits().is_none() {
            return Err(Error::Unsupported(format!("fragment density maps on this {} device", self.backend().name())));
        }
        if native.state != NATIVE_STATE_DENSITY_MAP {
            return Err(Error::Value("a density map is adopted in NATIVE_STATE_DENSITY_MAP".into()));
        }
        rasterizer::check_density_map(width, height, slices)?;
        let inner = self.observe(unsafe { self.inner.adopt_density_map(native, width, height, slices) })?;
        let map = self.adopted(inner);
        // Where the tracker keeps it: no barrier ever moves it.
        self.state.lock().unwrap_or_else(|e| e.into_inner()).rest_as(tracked_key(&map.inner), tracker::Access::ShadingRate);
        Ok(map)
    }

    /// A buffer of `desc` over the memory another device or API exported
    /// ([`Resource::export_shared`]): a new buffer of this device, sharing the bytes. `desc` is
    /// the exporter's (size, stride, format; `shared` is implied). Vulkan imports Vulkan and
    /// D3D12 handles, D3D12 imports D3D12 handles. The handle stays the caller's, except a file
    /// descriptor, which the import takes over when it succeeds.
    ///
    /// Each side tracks its own work only: before one side reads what the other wrote, the
    /// writer's submissions must be done ([`Device::wait_idle`], or the blocking calls).
    ///
    /// # Safety
    /// `shared` is an open handle of memory of at least `shared.size` bytes holding a buffer of
    /// `desc`, exported on the same physical device.
    pub unsafe fn import_buffer(&self, shared: &SharedMemory, desc: BufferDesc) -> Result<Buffer> {
        self.alive()?;
        shared::check_shared(shared)?;
        let desc = BufferDesc { shared: true, ..desc };
        self.check_buffer_desc(&desc)?;
        self.check_shared(desc.sparse, false)?;
        if shared.dimension != 0 {
            return Err(Error::Value("the shared memory holds a texture, not a buffer".into()));
        }
        let inner = self.observe(unsafe { self.inner.import_buffer(shared, &desc) })?;
        Ok(self.new_resource(inner, None))
    }

    /// As [`Device::import_buffer`], for a texture of `desc` (the exporter's dimension, size,
    /// slices, mips, format and `mutable_format`). It rests in COMMON (Vulkan: GENERAL) between
    /// submissions, as the exporter's does.
    ///
    /// Depth textures too, from compushady (D3D12 or Vulkan) or from D3D11 (an NT handle of a
    /// texture made with `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, [`SHARED_HANDLE_D3D11_TEXTURE`]):
    /// they are depth targets, and shaders read their depth (and stencil) through plane views.
    /// On D3D12 the resource must be in the format's typeless family (`R24G8_TYPELESS` for
    /// `D24_UNORM_S8_UINT`...) to be read by shaders; a typed one is a depth target only.
    ///
    /// # Safety
    /// As [`Device::import_buffer`]; the exporter's texture is at rest (it is, once exported).
    pub unsafe fn import_texture(&self, shared: &SharedMemory, desc: TextureDesc) -> Result<Texture> {
        self.alive()?;
        shared::check_shared(shared)?;
        let desc = desc.with_shared(true);
        self.check_texture_desc(&desc)?;
        // Metal exports nothing but imports IOSurfaces: the backend decides.
        if shared.handle_type != SHARED_HANDLE_IOSURFACE {
            self.check_shared(desc.sparse, false)?;
        }
        if shared.dimension == 0 {
            return Err(Error::Value("the shared memory holds a buffer, not a texture".into()));
        }
        let inner = self.observe(unsafe { self.inner.import_texture(shared, &desc) })?;
        let texture = self.new_resource(inner, None);
        if self.inner.needs_texture_init() {
            // The backend acquires the exporter's contents instead of discarding them.
            let mut list = self.create_command_list()?;
            list.init_texture(&texture)?;
            Device::finish(self.submit(list)?)?;
        }
        texture.settle_to_rest()?;
        Ok(texture)
    }

    /// The core handle of an adopted resource: tracked, and resting from the start.
    fn adopted(&self, inner: Arc<dyn ResourceImpl>) -> Resource {
        let r = self.new_resource(inner, None);
        self.state.lock().unwrap_or_else(|e| e.into_inner()).rest(tracked_key(&r.inner));
        r
    }

    pub fn create_sampler(&self, desc: SamplerDesc) -> Result<Sampler> {
        self.alive()?;
        desc.validate()?;
        if desc.subsampled && !self.capabilities().density_map {
            return Err(Error::Unsupported(format!("subsampled samplers on this {} device (Capabilities::density_map)", self.backend().name())));
        }
        Ok(Sampler { inner: self.observe(self.inner.create_sampler(&desc))? })
    }

    /// A compute pipeline. `shader` is a [`Shader`] (compiled for this device, cached) or a
    /// precompiled [`ShaderBlob`].
    pub fn create_compute(&self, shader: &impl ShaderSource, desc: ComputeDesc<'_>) -> Result<Compute> {
        self.alive()?;
        heap::check_heap_pipeline(desc.heap, desc.cbv.len() + desc.uav.len() + desc.samplers.len() + desc.named.len() + desc.named_samplers.len(), desc.srv, desc.bindless, desc.dynamic_cbv.len())?;
        heap::check_bindless_slots(desc.bindless, desc.srv)?;
        let lists = binding_lists(|| shader.reflection(), || shader.declared_reflection(), desc.cbv, desc.srv, desc.uav, desc.samplers, desc.named, desc.named_samplers)?;
        check_dynamic_cbv(self, desc.dynamic_cbv, &lists.cbv, &[shader as &dyn ShaderSource], desc.bindless > 0)?;
        let blob = self.pipeline_blob(shader)?;
        if desc.push_size % 4 != 0 {
            return Err(Error::Value(format!("Invalid push size ({}) must be a multiple of 4", desc.push_size)));
        }
        if desc.bindless > 0 {
            for (name, n) in [("CBVs", lists.cbv.len()), ("SRVs", lists.srv.len()), ("UAVs", lists.uav.len())] {
                if n > desc.bindless as usize {
                    return Err(Error::Value(format!(
                        "Invalid number of initial {name} ({n}) for bindless Compute Pipeline (max: {})",
                        desc.bindless
                    )));
                }
            }
        }
        lists.check_reads(self, &[shader as &dyn ShaderSource], desc.bindless > 0 || desc.heap.is_some(), true)?;
        let (cbv, srv, uav, samplers) = lists.backend_lists();
        let registers = self.stage_registers(&[shader as &dyn ShaderSource], std::slice::from_ref(&blob), &lists, desc.push_size, desc.bindless, desc.heap.is_some())?;
        let (mut b_cbv, mut b_srv, mut b_uav, mut b_samplers) = (cbv.clone(), srv.clone(), uav.clone(), samplers.clone());
        if self.backend() == BackendKind::Metal && desc.bindless == 0 && desc.heap.is_none() {
            if let Some(numbered) = shader.msl_numbered() {
                let ignored = lists.reflection.as_ref().map_or(&[][..], |n| &n.ignored[..]);
                metal_lists(self, &numbered, ignored, desc.named, desc.named_samplers, [&mut b_cbv, &mut b_srv, &mut b_uav], &mut b_samplers)?;
            }
        }
        let inner = self.observe(self.inner.create_compute(
            &blob,
            &backend::ComputeDescImpl {
                cbv: &b_cbv,
                srv: &b_srv,
                uav: &b_uav,
                samplers: &b_samplers,
                registers: registers.as_deref(),
                push_size: desc.push_size,
                bindless: desc.bindless,
                heap: desc.heap.map(|h| &h.inner),
                dynamic_cbv: desc.dynamic_cbv,
            },
        ))?;
        let bindings = BindingTable::new(&cbv, &srv, &uav);
        Ok(Compute {
            inner,
            push_size: desc.push_size,
            bindless: desc.bindless,
            bindings: Bindings::new(bindings),
            _samplers: samplers.into_iter().flatten().collect(),
            reflection: lists.reflection,
            heap: desc.heap.cloned(),
            dynamic_cbv: desc.dynamic_cbv.to_vec(),
            device: self.clone(),
        })
    }

    /// D3D12: the slot each DXIL register of each stage reads (see `registers`), for pipelines
    /// binding by slot (not bindless, no descriptor heap). Where it cannot be known, holes are
    /// refused: slot `n` at register `n` would be wrong after one.
    pub(crate) fn stage_registers(&self, stages: &[&dyn ShaderSource], blobs: &[Arc<ShaderBlob>], lists: &BindingLists<'_>, push_size: u32, bindless: u32, heap: bool) -> Result<Option<Vec<backend::StageRegisters>>> {
        if self.shader_binary_type() != ShaderBinaryType::Dxil || bindless > 0 || heap {
            return Ok(None);
        }
        let bound = |l: &[Option<&Resource>]| l.iter().map(Option::is_some).collect::<Vec<_>>();
        let samplers: Vec<bool> = lists.samplers.iter().map(Option::is_some).collect();
        match registers::stage_registers(stages, blobs, [&bound(&lists.cbv), &bound(&lists.srv), &bound(&lists.uav), &samplers], push_size)? {
            registers::Registers::SlotIsRegister => Ok(None),
            registers::Registers::PerStage(r) => Ok(Some(r)),
            registers::Registers::Unknown(why) => {
                lists.refuse_holes(why)?;
                Ok(None)
            }
        }
    }
}

impl Device {
    /// Create a swapchain presenting to a window.
    ///
    /// # Safety
    /// `display` and `window` must be valid handles that outlive the swapchain.
    pub unsafe fn create_swapchain(
        &self,
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: SwapchainDesc,
    ) -> Result<Swapchain> {
        self.alive()?;
        if desc.format.pixel_size().is_none() {
            return Err(Error::Value("invalid pixel format".into()));
        }
        if let Some(n) = desc.frame_latency {
            if !(1..=16).contains(&n) {
                return Err(Error::Value(format!("a frame latency of {n}: 1 to 16 frames")));
            }
            if !self.capabilities().frame_pacing {
                return Err(Error::Unsupported(format!("frame pacing on this {} device (Capabilities::frame_pacing)", self.backend().name())));
            }
        }
        Ok(Swapchain { inner: self.observe(unsafe { self.inner.create_swapchain(display, window, &desc) })?, device: self.clone(), images: Mutex::default() })
    }

    /// The (format, colour space) pairs a swapchain on this window can be created with now:
    /// what `SwapchainDesc::color_space` `Some` accepts. The HDR pairs come and go with the
    /// display's HDR mode.
    ///
    /// # Safety
    /// `display` and `window` must be valid handles.
    pub unsafe fn surface_formats(&self, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
        self.alive()?;
        self.observe(unsafe { self.inner.surface_formats(display, window) })
    }

    /// The present modes a swapchain on this window can be created with: what
    /// `SwapchainDesc::present_mode` accepts. `PresentMode::Vsync` is always among them.
    ///
    /// # Safety
    /// `display` and `window` must be valid handles.
    pub unsafe fn surface_present_modes(&self, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<PresentMode>> {
        self.alive()?;
        self.observe(unsafe { self.inner.surface_present_modes(display, window) })
    }
}

/// Presents textures to a window.
pub struct Swapchain {
    inner: Arc<dyn SwapchainImpl>,
    device: Device,
    images: Mutex<BackBuffers>,
}

/// The textures of the swapchain images ([`Swapchain::acquire`]).
#[derive(Default)]
struct BackBuffers {
    generation: u64,
    textures: Vec<Option<Texture>>,
    /// The image acquired and not presented yet.
    acquired: Option<Texture>,
}

impl Swapchain {
    pub fn width(&self) -> u32 {
        self.inner.size().0
    }
    pub fn height(&self) -> u32 {
        self.inner.size().1
    }
    /// The format of the swapchain images: the one asked for, or the one chosen in its place
    /// when no colour space was given and the surface lacks it.
    pub fn format(&self) -> Format {
        self.inner.format()
    }
    /// The colour space the display reads the images in.
    pub fn color_space(&self) -> ColorSpace {
        self.inner.color_space()
    }
    /// The present mode the swapchain was created with.
    pub fn present_mode(&self) -> PresentMode {
        self.inner.present_mode()
    }
    /// The display the window is on now (it changes when the window moves, and when HDR is
    /// switched on or off).
    pub fn display_info(&self) -> DisplayInfo {
        self.inner.display_info()
    }
    /// Describe the content to the display. `Error::Unsupported` on a swapchain that is not in
    /// an HDR colour space, and where the system has no such call.
    pub fn set_hdr_metadata(&self, metadata: &HdrMetadata) -> Result<()> {
        if !self.color_space().is_hdr() {
            return Err(Error::Unsupported("HDR metadata on a swapchain that is not in an HDR colour space".into()));
        }
        let m = metadata;
        let xy = [m.red, m.green, m.blue, m.white];
        let nits = [m.max_mastering_luminance, m.min_mastering_luminance, m.max_content_light_level, m.max_frame_average_light_level];
        if xy.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) || nits.iter().any(|v| !(0.0..=65535.0).contains(v)) || m.min_mastering_luminance > m.max_mastering_luminance {
            return Err(Error::Value(format!("invalid HDR metadata {m:?}: chromaticities are 0 to 1, luminances 0 to 65535 nits")));
        }
        self.device.lost.observe(self.inner.set_hdr_metadata(metadata))
    }
    /// The swapchain image to draw the next frame into, for [`Swapchain::present_acquired`]:
    /// a 2D texture of the swapchain's size and format that command lists of the main queue
    /// render to, copy to and from, and (where the backend allows) read in shaders. No copy
    /// and no submission of its own: the lists that use it return it, at their end, to the
    /// state the display reads (D3D12 PRESENT, Vulkan PRESENT_SRC_KHR).
    ///
    /// Each image is one `Texture` while the images last ([`Resource::same`] with the one of
    /// the image's last acquire, so bindings and pipelines made for it can be kept, keyed by
    /// it), except on WebGPU, which gives a new texture each frame. Calling it again before
    /// presenting gives the same texture.
    ///
    /// When the window is resized, [`Swapchain::out_of_date`] turns true: drop the textures
    /// of the old images (and what was made for them) and acquire again. The images are
    /// rebuilt at the window's size once nothing holds the old ones; until then they keep
    /// their size (the system stretches them). Their textures must not be used once a newer
    /// acquire gave textures of another size. The contents of an acquired image are undefined
    /// (clear or overwrite all of it). Vulkan: devices with timeline semaphores. KMS
    /// swapchains: `Unsupported` (use `present`).
    pub fn acquire(&self) -> Result<Texture> {
        self.device.alive()?;
        let mut images = self.images.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = &images.acquired {
            return Ok(t.clone());
        }
        if self.inner.out_of_date() {
            // The backend rebuilds the images only once nothing holds them: the submitted
            // lists done, the core's own textures dropped.
            images.textures.clear();
            self.device.wait_idle()?;
        }
        let a = self.device.observe(self.inner.acquire())?;
        if a.generation != images.generation {
            images.textures.clear();
            images.generation = a.generation;
        }
        let index = a.index as usize;
        if images.textures.len() <= index {
            images.textures.resize(index + 1, None);
        }
        let texture = match &images.textures[index] {
            Some(t) if Arc::ptr_eq(&t.inner, &a.image) => t.clone(),
            _ => {
                let t = self.device.new_resource(a.image, None);
                // Main queue lists only, returned at their end to COMMON, which is where the
                // display reads it (the Vulkan image's layout there is PRESENT_SRC_KHR).
                self.device.state.lock().unwrap_or_else(|e| e.into_inner()).rest_as(tracked_key(&t.inner), tracker::Access::Common);
                images.textures[index] = Some(t.clone());
                t
            }
        };
        images.acquired = Some(texture.clone());
        Ok(texture)
    }

    /// Present the image [`Swapchain::acquire`] gave, once the work submitted so far is done.
    /// Submit the lists that draw it first. `Error::Value` when no image is acquired.
    pub fn present_acquired(&self) -> Result<()> {
        self.device.alive()?;
        let mut images = self.images.lock().unwrap_or_else(|e| e.into_inner());
        if images.acquired.is_none() {
            return Err(Error::Value("Swapchain::present_acquired without an acquired image (call acquire first)".into()));
        }
        let presented = self.device.observe(self.inner.present_acquired());
        images.acquired = None;
        presented
    }

    /// Wait until the swapchain wants the next frame: until fewer than
    /// [`SwapchainDesc::frame_latency`] presented frames are still on their way to the display.
    /// Call it once a frame, before reading the input and recording. `false` when `timeout`
    /// passed first (a minimized or covered window may show nothing for long: go on, or try
    /// again). Once it returned `true` it does so at once until the next present.
    /// `Error::Value` for a swapchain without a frame latency.
    pub fn wait_frame(&self, timeout: std::time::Duration) -> Result<bool> {
        self.device.alive()?;
        self.device.observe(self.inner.wait_frame(timeout))
    }

    /// The images no longer have the window's size: drop their textures and acquire again
    /// (see [`Swapchain::acquire`]).
    pub fn out_of_date(&self) -> bool {
        self.inner.out_of_date()
    }

    /// Tell the swapchain its window now has `width` x `height` pixels. Needed where the surface
    /// has no size of its own and takes the swapchain's (Vulkan on Wayland, Metal): the images are rebuilt
    /// at this size ([`Swapchain::out_of_date`] turns true). Elsewhere the images follow the
    /// window by themselves and this does nothing. `utils::window` windows call it on resize.
    pub fn set_size(&self, width: u32, height: u32) {
        self.inner.set_size(width, height)
    }

    /// Copy `texture` to the next image at `(x, y)` (clipped) and present it. With an HDR
    /// colour space the texture must have the swapchain's format: nothing is converted, since
    /// that would read SDR values as HDR ones.
    pub fn present(&self, texture: &Resource, x: u32, y: u32) -> Result<()> {
        if texture.info().texture.is_none_or(|t| t.dimension != TextureDimension::D2) {
            return Err(Error::Value("Expected a Texture2D object".into()));
        }
        if texture.info().texture.is_some_and(|t| t.subsampled) {
            return Err(Error::Value("a subsampled texture cannot be presented: draw it into an ordinary one through a subsampled sampler".into()));
        }
        if texture.samples() > 1 {
            return Err(Error::Value("a multisampled texture cannot be presented: resolve it first (resolve_to) and present the resolved texture".into()));
        }
        let (format, space) = (self.inner.format(), self.inner.color_space());
        if space.is_hdr() && texture.info().texture.is_some_and(|t| t.format != format) {
            return Err(Error::Value(format!(
                "a {} swapchain presents {} textures only, not {}",
                space.name(),
                format.name().unwrap_or("?"),
                texture.info().texture.and_then(|t| t.format.name()).unwrap_or("?")
            )));
        }
        // The present path (swapchain or KMS) reads the texture with a submission of its own,
        // whatever state the lists left it in: a list with only a full barrier settles it (and,
        // on D3D12, returns it to COMMON). The states it settles from are read, and the texture
        // recorded as a new one, under the lock the submit holds: no other submission comes
        // between, and the device state is right whether the present succeeds or not.
        let key = tracked_key(&texture.inner);
        let mut list = self.device.create_command_list()?;
        list.full_barrier()?;
        self.device.submit_with(
            list,
            |state, list| {
                for (sub, from) in state.states_of(key) {
                    let holder = state.holder_of(key, sub);
                    list.settle(texture, sub, from, holder)?;
                }
                Ok(())
            },
            |state, value| {
                if state.is_resting(key) {
                    // Shared with another copy (spec 2026-12-08-native-adopt, review M-6): the
                    // Vulkan present moves the texture out of GENERAL and back, a write, so
                    // later uses on other queues wait for it as for a settle.
                    let subs: Vec<tracker::Sub> = state.states_of(key).into_iter().map(|(sub, _)| sub).collect();
                    let count = subs.len() as u32;
                    state.commit_rest(key, &subs, count, stamps::MAIN, value);
                    // The settle left it in COMMON, even one that rests as a render target
                    // (the next submission that uses it returns it there).
                    state.set_common(key);
                } else {
                    state.set_common(key);
                    // The present reads the texture on the main queue, after this list.
                    state.record_read(key, stamps::MAIN, value);
                }
            },
        )?;
        self.device.lost.observe(self.inner.present(texture.inner.as_ref(), x, y))
    }
}

impl Device {
    /// Create a hardware video encoder: Vulkan Video on the Vulkan backend (open the device with
    /// `BackendOptions::video`), D3D12 Video Encode on the D3D12 backend (Windows 11), the
    /// VideoToolbox hardware encoder on the Metal backend. Pictures are NV12 textures of
    /// `desc.width` × `desc.height` (even sizes); the smallest and largest sizes are the
    /// device's (160x64 on NVIDIA).
    pub fn create_video_encoder(&self, desc: VideoEncoderDesc) -> Result<VideoEncoder> {
        self.alive()?;
        if desc.width == 0 || desc.height == 0 || desc.width % 2 != 0 || desc.height % 2 != 0 {
            return Err(Error::Value("video encoder size must be even and non zero".into()));
        }
        if desc.fps == 0 || desc.bitrate == 0 || desc.gop == 0 {
            return Err(Error::Value("video encoder fps, bitrate and gop must be non zero".into()));
        }
        if desc.codec != VideoCodec::H264 {
            return Err(Error::Unsupported(format!("{:?} encoding (H.264 only)", desc.codec)));
        }
        let inner = self.observe(self.inner.create_video_encoder(&desc))?;
        Ok(VideoEncoder { inner, device: self.clone(), desc, frames: std::sync::Mutex::new((0, false)) })
    }
}

/// Encodes NV12 textures into a video bitstream.
pub struct VideoEncoder {
    inner: Arc<dyn backend::VideoEncoderImpl>,
    device: Device,
    desc: VideoEncoderDesc,
    /// Frames encoded since the last IDR frame, and whether the next one must be an IDR frame.
    frames: std::sync::Mutex<(u32, bool)>,
}

impl VideoEncoder {
    pub fn desc(&self) -> &VideoEncoderDesc {
        &self.desc
    }

    /// Make the next frame an IDR (key) frame, for a viewer joining.
    pub fn request_idr(&self) {
        self.frames.lock().unwrap().1 = true;
    }

    /// Encode `picture`, an NV12 texture of the encoder's size, after the work submitted so far
    /// that writes it; returns the frame's bitstream (H.264: an Annex B access unit, SPS and PPS
    /// before each IDR frame). One frame at a time: calls from several threads take turns.
    pub fn encode(&self, picture: &Resource) -> Result<Vec<u8>> {
        let ok = picture.info().texture.is_some_and(|t| {
            t.dimension == TextureDimension::D2 && t.format == Format::NV12 && t.width == self.desc.width && t.height == self.desc.height
        });
        if !ok {
            return Err(Error::Value(format!("Expected an NV12 Texture2D of {}x{}", self.desc.width, self.desc.height)));
        }
        let mut frames = self.frames.lock().unwrap();
        // As Swapchain::present: the encoder reads the texture with submissions of its own.
        let key = tracked_key(&picture.inner);
        let mut list = self.device.create_command_list()?;
        list.full_barrier()?;
        self.device.submit_with(
            list,
            |state, list| {
                for (sub, from) in state.states_of(key) {
                    let holder = state.holder_of(key, sub);
                    list.settle(picture, sub, from, holder)?;
                }
                Ok(())
            },
            |state, value| {
                state.set_common(key);
                state.record_read(key, stamps::MAIN, value);
            },
        )?;
        let idr = frames.1 || frames.0 % self.desc.gop == 0;
        let out = self.device.lost.observe(self.inner.encode(picture.inner.as_ref(), idr))?;
        frames.0 = if idr { 1 } else { frames.0 + 1 };
        frames.1 = false;
        Ok(out)
    }
}

impl VideoCodec {
    /// What the headers in `data` say of the stream: the size and the references to create a
    /// decoder for. `data` is a part of the stream holding them, such as its first access unit
    /// (H.264 and H.265: an Annex B stream with an SPS; AV1: units with a sequence header).
    pub fn info(self, data: &[u8]) -> Result<VideoInfo> {
        video_stream::stream_info(self, data)
    }

    /// The access units of a whole stream, each of which [`VideoDecoder::decode`] takes (H.264
    /// and H.265: an Annex B stream; AV1: its low overhead format, as in .obu files, whose
    /// temporal units these are).
    pub fn access_units(self, stream: &[u8]) -> Vec<&[u8]> {
        video_stream::access_units(self, stream)
    }
}

impl Device {
    /// Create a hardware video decoder: Vulkan Video on the Vulkan backend (open the device with
    /// `BackendOptions::video`), D3D12 Video Decode on the D3D12 backend, the VideoToolbox
    /// hardware decoder on the Metal backend. [`VideoCodec::info`] gives a stream's size,
    /// number of references and bits.
    pub fn create_video_decoder(&self, mut desc: VideoDecoderDesc) -> Result<VideoDecoder> {
        self.alive()?;
        if desc.width == 0 || desc.height == 0 || desc.width % 2 != 0 || desc.height % 2 != 0 {
            return Err(Error::Value("video decoder size must be even and non zero".into()));
        }
        if !(1..=h264_decode::MAX_REFERENCES as u32).contains(&desc.max_references) {
            return Err(Error::Value("a video decoder keeps from 1 to 16 references".into()));
        }
        if desc.bits != 8 && desc.bits != 10 {
            return Err(Error::Value("a video decoder's samples have 8 or 10 bits".into()));
        }
        if desc.bits == 10 && desc.codec == VideoCodec::H264 {
            return Err(Error::Unsupported("H.264 decoding of 10 bits a sample".into()));
        }
        // What the codec has at most.
        desc.max_references = match desc.codec {
            VideoCodec::H264 => desc.max_references,
            VideoCodec::H265 => desc.max_references.min(h265_decode::MAX_REFERENCES as u32),
            VideoCodec::Av1 => av1_decode::MAX_REFERENCES as u32,
        };
        let inner = self.observe(self.inner.create_video_decoder(&desc))?;
        Ok(VideoDecoder { inner, device: self.clone(), desc, stream: std::sync::Mutex::new(video_stream::Stream::new(desc.codec)) })
    }
}

/// Decodes a video bitstream into NV12 textures, or P010 ones for 10 bits a sample.
pub struct VideoDecoder {
    inner: Arc<dyn backend::VideoDecoderImpl>,
    device: Device,
    desc: VideoDecoderDesc,
    stream: std::sync::Mutex<video_stream::Stream>,
}

impl VideoDecoder {
    pub fn desc(&self) -> &VideoDecoderDesc {
        &self.desc
    }

    /// Decode one access unit (as [`VideoEncoder::encode`] returns it, [`VideoCodec::access_units`]
    /// splits it, or a container holds it: H.264 and H.265 in Annex B, with start codes; AV1 a
    /// temporal unit) into `picture`, a texture of the decoder's size and format
    /// ([`VideoDecoderDesc::format`]), after the work submitted so far that uses it; the picture is there on return.
    /// Access units go in their stream's order from a key frame on, and pictures come in the
    /// order they are decoded, which [`VideoPicture::order`] turns into the one they are shown
    /// in. One picture at a time: calls from several threads take turns.
    ///
    /// After an error the picture counts as never given: the next one may miss a reference, so
    /// go on from a key frame. A stream that changes its size or bits needs another decoder.
    pub fn decode(&self, access_unit: &[u8], picture: &Resource) -> Result<VideoPicture> {
        let format = self.desc.format();
        let ok = picture.info().texture.is_some_and(|t| {
            t.dimension == TextureDimension::D2 && t.format == format && t.width == self.desc.width && t.height == self.desc.height
        });
        if !ok {
            return Err(Error::Value(format!("Expected a {} Texture2D of {}x{}", format.name().unwrap_or("?"), self.desc.width, self.desc.height)));
        }
        let mut stream = self.stream.lock().unwrap();
        let unit = stream.unit(access_unit)?;
        let info = unit.info;
        if (info.width, info.height) != (self.desc.width, self.desc.height) {
            return Err(Error::Value(format!("the video is {}x{} and its decoder {}x{}", info.width, info.height, self.desc.width, self.desc.height)));
        }
        if info.bits != self.desc.bits {
            return Err(Error::Value(format!("the video has {} bits a sample and its decoder {}", info.bits, self.desc.bits)));
        }
        if info.max_references > self.desc.max_references {
            return Err(Error::Value(format!("the video uses {} references and its decoder keeps {}", info.max_references, self.desc.max_references)));
        }
        // As VideoEncoder::encode: the decoder writes the texture with submissions of its own.
        let key = tracked_key(&picture.inner);
        let mut list = self.device.create_command_list()?;
        list.full_barrier()?;
        self.device.submit_with(
            list,
            |state, list| {
                for (sub, from) in state.states_of(key) {
                    let holder = state.holder_of(key, sub);
                    list.settle(picture, sub, from, holder)?;
                }
                Ok(())
            },
            |state, value| {
                state.set_common(key);
                state.record_write(key, stamps::MAIN, value);
            },
        )?;
        self.device.lost.observe(self.inner.decode(&stream, &unit, picture.inner.as_ref()))?;
        let out = VideoPicture { order: unit.order, key: unit.key };
        stream.decoded(unit);
        Ok(out)
    }
}

/// A block of memory resources can be placed into.
#[derive(Clone)]
pub struct Heap {
    inner: Arc<dyn HeapImpl>,
}

/// A tile of a sparse resource to map to heap memory ([`Resource::bind_tiles`]).
#[derive(Clone, Copy)]
pub struct TileMapping<'a> {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    /// Array slice (textures).
    pub slice: u32,
    /// Heap and byte offset (a multiple of the tile size: 64 KB for textures and on D3D12, the
    /// driver's sparse alignment for Vulkan buffers, see [`Resource::tiles`]); `None` unmaps it.
    pub heap: Option<(&'a Heap, u64)>,
}

impl<'a> TileMapping<'a> {
    /// Back tile (x, y, z) with the heap memory at `offset`.
    pub fn map(x: u32, y: u32, z: u32, heap: &'a Heap, offset: u64) -> Self {
        Self { x, y, z, slice: 0, heap: Some((heap, offset)) }
    }
    /// Unmap tile (x, y, z).
    pub fn unmap(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z, slice: 0, heap: None }
    }
    /// The same tile in array slice `slice`.
    pub fn slice(mut self, slice: u32) -> Self {
        self.slice = slice;
        self
    }
}

impl Heap {
    pub fn heap_type(&self) -> HeapType {
        self.inner.heap_type()
    }
    pub fn size(&self) -> u64 {
        self.inner.size()
    }
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }
}

/// A buffer or a texture.
#[derive(Clone)]
pub struct Resource {
    inner: Arc<dyn ResourceImpl>,
    _heap: Option<Heap>,
    device: Device,
    /// Declared after `inner`, so the guard sees whether this was the last handle on the object.
    _tracked: Option<Arc<TrackGuard>>,
    /// What `set_label` stored, shared by clones (a view has its own).
    label: Arc<Mutex<Option<String>>>,
}

/// The memory of a mapped buffer ([`Resource::map`]). Keeps the buffer alive.
pub struct Mapped {
    resource: Resource,
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

// The pointer is to memory the resource owns; the unsafe accessors carry the aliasing rules.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    /// Bytes mapped: the buffer's size.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The mapped buffer.
    pub fn resource(&self) -> &Resource {
        &self.resource
    }
    /// # Safety
    /// Nothing the GPU is running writes these bytes while the slice is alive.
    pub unsafe fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    /// # Safety
    /// Nothing the GPU is running reads or writes these bytes while the slice is alive, and
    /// no other `Mapped` of the buffer is used meanwhile.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

/// Buffers and textures share one type; these aliases document intent.
pub type Buffer = Resource;
pub type Texture = Resource;

impl Resource {
    /// The same object: `other` is this handle or a clone of it (not merely of the same
    /// memory, as a view is).
    pub fn same(&self, other: &Resource) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The device the resource lives on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn info(&self) -> &ResourceInfo {
        self.inner.info()
    }

    /// This resource for the other copy sharing its device ([`Device::adopt_buffer`],
    /// [`Device::adopt_texture`]). From now on every submission that uses it leaves it in COMMON.
    /// Not for views, sparse resources, acceleration structures or cross-device buffers
    /// ([`Device::create_cross_device_buffer`]), which are `Error::Unsupported`.
    pub fn export_native(&self) -> Result<NativeResource> {
        self.device.alive()?;
        let info = self.info();
        let sparse = info.buffer.is_some_and(|b| b.sparse) || info.texture.is_some_and(|t| t.sparse);
        if self.inner.is_view() || self.inner.is_acceleration_structure() || sparse {
            return Err(Error::Unsupported("exporting a view, sparse resource or acceleration structure".into()));
        }
        // The other copy could not tell it from a buffer of the device's own (`not_a_build_input`).
        if self.inner.host_memory() {
            return Err(Error::Unsupported("exporting a cross-device buffer to another copy".into()));
        }
        if self.samples() > 1 || info.texture.is_some_and(|t| t.subsampled) {
            return Err(Error::Unsupported("exporting a multisampled or subsampled texture".into()));
        }
        if self.device.state.lock().unwrap_or_else(|e| e.into_inner()).rest_target(tracked_key(&self.inner)).is_some() {
            return Err(Error::Unsupported("exporting a swapchain image or a texture adopted as a render target".into()));
        }
        let native = self.inner.export_native()?;
        self.settle_to_rest()?;
        Ok(native)
    }

    /// The memory of a resource created `shared` ([`BufferDesc::shared`],
    /// [`TextureDesc::shared`]) as an OS handle with what an importer needs: CUDA
    /// (`cudaImportExternalMemory`), another Vulkan or D3D12 device, or another compushady
    /// device ([`Device::import_buffer`], [`Device::import_texture`]). Every call returns a new
    /// handle, the caller's to close ([`SharedMemory::close`]).
    ///
    /// A texture rests in COMMON (Vulkan: GENERAL) between submissions from now on. Nothing
    /// tells the importer when this device's work is done: before it reads, wait for the
    /// submissions that write the resource (the blocking calls do; else [`Fence::wait`] or
    /// [`Device::wait_idle`]), and have the importer finish its own writes before using the
    /// resource here.
    pub fn export_shared(&self) -> Result<SharedMemory> {
        self.device.alive()?;
        let info = self.info();
        let shared = info.buffer.is_some_and(|b| b.shared) || info.texture.is_some_and(|t| t.shared);
        if self.inner.is_view() {
            return Err(Error::Unsupported("exporting the memory of a view (export the resource itself)".into()));
        }
        if !shared {
            return Err(Error::Value("the resource was not created shared".into()));
        }
        let mut memory = self.device.observe(self.inner.export_shared())?;
        memory.version = SHARED_VERSION;
        memory.resource_size = info.size;
        if let Some(t) = info.texture {
            memory.dimension = match t.dimension {
                TextureDimension::D1 => 1,
                TextureDimension::D2 => 2,
                TextureDimension::D3 => 3,
            };
            memory.format = t.format.0;
            (memory.width, memory.height, memory.depth) = (t.width, t.height, t.depth);
            (memory.slices, memory.mips, memory.mutable_format) = (t.slices, t.mips.max(1), t.mutable_format as u32);
            if let Err(e) = self.settle_to_rest() {
                let _ = unsafe { memory.close() };
                return Err(e);
            }
        }
        Ok(memory)
    }

    /// Settle the resource from wherever the lists left it and rest it there: every later
    /// submission that uses it leaves it in COMMON (Vulkan: GENERAL).
    fn settle_to_rest(&self) -> Result<()> {
        // As the present path: settle it from wherever the lists left it, under the lock the
        // submit holds, then rest. The settle is a write on the main queue (a layout transition
        // on Vulkan): later uses on other queues wait for it.
        let key = tracked_key(&self.inner);
        let mut list = self.device.create_command_list()?;
        list.full_barrier()?;
        let fence = self.device.submit_with(
            list,
            |state, list| {
                for (sub, from) in state.states_of(key) {
                    let holder = state.holder_of(key, sub);
                    list.settle(self, sub, from, holder)?;
                }
                Ok(())
            },
            |state, value| {
                let subs: Vec<tracker::Sub> = state.states_of(key).into_iter().map(|(sub, _)| sub).collect();
                // `states_of` lists every subresource once the state is split.
                let count = subs.len() as u32;
                state.commit_rest(key, &subs, count, stamps::MAIN, value);
                state.rest(key);
            },
        )?;
        Device::finish(fence)?;
        Ok(())
    }

    pub fn size(&self) -> u64 {
        self.info().size
    }
    pub fn heap_size(&self) -> u64 {
        self.info().heap_size
    }
    pub fn row_pitch(&self) -> u32 {
        self.info().row_pitch
    }

    fn check_host_visible(&self) -> Result<()> {
        if self.inner.is_view() {
            return Err(Error::Value("views cannot be mapped: upload to or read the resource itself (with an offset)".into()));
        }
        if self.info().heap_type == HeapType::Default && !self.inner.host_memory() {
            return Err(Error::Value("resource is not CPU visible (use HEAP_UPLOAD or HEAP_READBACK)".into()));
        }
        Ok(())
    }

    /// Copy `data` into an upload buffer at `offset`.
    ///
    /// On WebGPU, a write at a range not aligned to 4 bytes also writes
    /// back the up to 3 bytes around it in the same 4-byte words, as the CPU last wrote them: if
    /// the GPU wrote those bytes since, they are overwritten.
    pub fn upload(&self, data: &[u8], offset: u64) -> Result<()> {
        self.device.alive()?;
        self.check_host_visible()?;
        if offset + data.len() as u64 > self.size() {
            return Err(Error::Value(format!(
                "supplied buffer is bigger than resource size: (offset {offset}) {} (expected no more than {})",
                data.len(),
                self.size()
            )));
        }
        self.device.observe(self.inner.write(offset, data))
    }

    /// Write whole words into a default-heap buffer through the browser's queue
    /// (`queue.writeBuffer`, `bufferSubData`): ordered with the submits, with no staging copy.
    /// WebGPU and WebGL2 only.
    #[cfg(all(any(feature = "webgpu-wgsl", feature = "webgl2"), target_arch = "wasm32"))]
    pub fn queue_write(&self, data: &[u8], offset: u64) -> Result<()> {
        self.device.alive()?;
        if self.inner.is_view() || offset + data.len() as u64 > self.size() {
            return Err(Error::Value("a queue write past the buffer, or to a view of one".into()));
        }
        self.device.observe(self.inner.write(offset, data))
    }

    /// Copy an `ImageBitmap` over the first mip and slice of a 2D colour texture, from its top
    /// left texel, by the browser's queue (`copyExternalImageToTexture`, `texSubImage2D`): no
    /// pixels pass through the CPU's side of the page. Straight alpha, sRGB values as they are.
    /// WebGPU and WebGL2 only.
    #[cfg(all(any(feature = "webgpu-wgsl", feature = "webgl2"), target_arch = "wasm32"))]
    pub fn copy_image_bitmap(&self, bitmap: &wasm_bindgen::JsValue) -> Result<()> {
        self.device.alive()?;
        let desc = self.inner.info().texture.ok_or_else(|| Error::Value("copy_image_bitmap writes a texture".into()))?;
        let side = |name: &str| js_sys::Reflect::get(bitmap, &name.into()).ok().and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
        let (width, height) = (side("width"), side("height"));
        if width == 0 || height == 0 {
            return Err(Error::Value("not an ImageBitmap, or a closed one".into()));
        }
        if self.inner.is_view() || desc.dimension != TextureDimension::D2 || desc.samples > 1 || desc.format.is_depth() || width > desc.width || height > desc.height {
            return Err(Error::Value(format!("a {width}x{height} bitmap needs a 2D colour texture at least that large, with one sample, and not a view")));
        }
        self.device.observe(self.inner.copy_image_bitmap(bitmap, width, height))
    }

    /// Upload tightly packed rows into a buffer laid out with `pitch` bytes per row. For a
    /// block-compressed texture, `width`/`height` are in blocks and `bytes_per_pixel` is the
    /// block size (see [`plane_layout`](Self::plane_layout)).
    pub fn upload2d(&self, data: &[u8], pitch: u32, width: u32, height: u32, bytes_per_pixel: u32) -> Result<()> {
        self.device.alive()?;
        self.check_host_visible()?;
        for (dst, range) in copy::layout_2d(data, pitch, width, height, bytes_per_pixel, self.size()) {
            let end = (dst + range.len() as u64).min(self.size());
            if dst >= end {
                break;
            }
            self.device.observe(self.inner.write(dst, &data[range.start..range.start + (end - dst) as usize]))?;
        }
        Ok(())
    }

    /// Upload `data` split in `stride` sized elements, appending `filler` after each one.
    pub fn upload_chunked(&self, data: &[u8], stride: u32, filler: &[u8]) -> Result<()> {
        self.device.alive()?;
        self.check_host_visible()?;
        if stride == 0 {
            return Err(Error::Value("invalid stride".into()));
        }
        let elements = data.len() / stride as usize;
        let total = data.len() + elements * filler.len();
        if total as u64 > self.size() {
            return Err(Error::Value(format!(
                "supplied buffer is bigger than resource size: {total} (expected no more than {})",
                self.size()
            )));
        }
        let mut out = Vec::with_capacity(total);
        for chunk in data.chunks_exact(stride as usize) {
            out.extend_from_slice(chunk);
            out.extend_from_slice(filler);
        }
        self.device.observe(self.inner.write(0, &out))
    }

    /// Read `size` bytes at `offset` (`size == 0` reads up to the end).
    pub fn readback(&self, size: u64, offset: u64) -> Result<Vec<u8>> {
        self.device.alive()?;
        self.check_host_visible()?;
        let size = if size == 0 { self.size().saturating_sub(offset) } else { size };
        if offset + size > self.size() {
            return Err(Error::Value(format!(
                "requested buffer out of bounds: (offset {offset}) {size} (expected no more than {})",
                self.size()
            )));
        }
        if size == 0 {
            // nothing left at the end of the buffer: backends need not take empty ranges
            return Ok(Vec::new());
        }
        let data = self.device.observe(crate::backend::read_vec(self.inner.as_ref(), offset, size as usize))?;
        self.device.lost.poll()?;
        Ok(data)
    }

    /// `readback` as a future: it never blocks the calling thread, so it also works in browsers.
    /// As with `readback`, wait for the work that writes the buffer first (await its
    /// [`Fence`]): only the browser backends wait for it by themselves.
    pub fn readback_async(&self, size: u64, offset: u64) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send + 'static {
        let lost = self.device.lost.clone();
        let pending = self.device.alive().and_then(|_| self.check_host_visible()).and_then(|_| {
            let size = if size == 0 { self.size().saturating_sub(offset) } else { size };
            if offset + size > self.size() {
                return Err(Error::Value(format!(
                    "requested buffer out of bounds: (offset {offset}) {size} (expected no more than {})",
                    self.size()
                )));
            }
            Ok(self.inner.read_async(offset, size as usize))
        });
        async move {
            let data = lost.observe(pending?.await)?;
            lost.poll()?;
            Ok(data)
        }
    }

    /// Read into `out` (up to its length or the end of the resource).
    pub fn readback_into(&self, out: &mut [u8], offset: u64) -> Result<()> {
        self.device.alive()?;
        self.check_host_visible()?;
        if offset > self.size() {
            return Err(Error::Value(format!(
                "requested buffer out of bounds: {offset} (expected no more than {})",
                self.size()
            )));
        }
        let n = (out.len() as u64).min(self.size() - offset) as usize;
        if n == 0 {
            return Ok(());
        }
        self.device.observe(self.inner.read(offset, &mut out[..n]))?;
        self.device.lost.poll()
    }

    /// The CPU address of a host-visible buffer's memory: no copy in either direction. Upload,
    /// Readback and cross-device buffers only (not views, textures or sparse buffers; not on
    /// WebGPU). Every call returns the same address and the mapping lasts as long as the buffer,
    /// which the returned [`Mapped`] keeps alive. Readback memory shows what finished work wrote:
    /// wait for the work first, as with `readback`. Do not write Readback memory (D3D12 forbids
    /// it).
    pub fn map(&self) -> Result<Mapped> {
        self.device.alive()?;
        self.check_host_visible()?;
        if !self.info().is_buffer() {
            return Err(Error::Value("textures cannot be mapped".into()));
        }
        let ptr = self.device.observe(self.inner.map())?;
        let ptr = std::ptr::NonNull::new(ptr).ok_or_else(|| Error::Backend("the backend mapped the buffer at a null address".into()))?;
        Ok(Mapped { resource: self.clone(), ptr, len: self.size() as usize })
    }

    /// Read rows laid out with `pitch` bytes into a tightly packed vector. For a
    /// block-compressed texture, `width`/`height` are in blocks and `bytes_per_pixel` is the
    /// block size (see [`plane_layout`](Self::plane_layout)).
    pub fn readback2d(&self, pitch: u32, width: u32, height: u32, bytes_per_pixel: u32) -> Result<Vec<u8>> {
        self.device.alive()?;
        self.check_host_visible()?;
        if size_by_pitch(pitch as u64, width as u64, height as u64, 1, bytes_per_pixel as u64) > self.size() {
            return Err(Error::Value(format!(
                "requested buffer out of bounds: {} (expected no more than {})",
                pitch as u64 * height as u64,
                self.size()
            )));
        }
        let row = (width * bytes_per_pixel) as usize;
        let len = row * height as usize;
        let mut out = Vec::with_capacity(len);
        let spare = &mut out.spare_capacity_mut()[..len];
        for y in 0..height as usize {
            self.device.observe(self.inner.read_uninit(pitch as u64 * y as u64, &mut spare[y * row..(y + 1) * row]))?;
        }
        // SAFETY: the rows cover all `len` bytes and read_uninit wrote each of them.
        unsafe { out.set_len(len) };
        self.device.lost.poll()?;
        Ok(out)
    }

    /// GPU copy to another resource (buffer↔buffer, buffer↔texture, texture↔texture).
    pub fn copy_to(&self, dst: &Resource, region: &CopyRegion) -> Result<()> {
        Device::finish(self.device.one_shot(|l| l.copy(self, dst, region))?)
    }

    /// Validate a copy to `dst` (one-shot and command list copies).
    pub(crate) fn check_copy(&self, dst: &Resource, region: &CopyRegion) -> Result<ResolvedCopy> {
        if self.inner.is_acceleration_structure() || dst.inner.is_acceleration_structure() {
            return Err(Error::Value("acceleration structures cannot be copied".into()));
        }
        if self.inner.is_view() || dst.inner.is_view() {
            return Err(Error::Value("views cannot be copied: copy the texture with src_mip/src_slice/src_plane, or the buffer with offsets".into()));
        }
        if [self, dst].iter().any(|r| r.inner.is_density_map() && r.device.state.lock().unwrap_or_else(|e| e.into_inner()).rest_target(tracked_key(&r.inner)).is_some()) {
            return Err(Error::Value("an adopted density map is its owner's to write and read".into()));
        }
        if [self, dst].iter().any(|r| r.info().texture.is_some_and(|t| t.subsampled)) {
            return Err(Error::Value("a subsampled texture cannot be copied, uploaded or read back: draw into it, and read it as an SRV through a subsampled sampler".into()));
        }
        if self.is_transient() || dst.is_transient() {
            return Err(Error::Value("a transient texture cannot be copied: it lives in a render pass only (TextureDesc::transient)".into()));
        }
        if self.samples() > 1 {
            return Err(Error::Value(format!(
                "a multisampled texture ({} samples) cannot be copied or read back: resolve it first (resolve_to) and copy the resolved texture",
                self.samples()
            )));
        }
        if dst.samples() > 1 {
            return Err(Error::Value(format!("a multisampled texture ({} samples) cannot be uploaded or copied to: draw into it", dst.samples())));
        }
        let resolved = resolve_copy(self.info(), self.inner.row_alignment(), dst.info(), dst.inner.row_alignment(), region)?;
        let placement = self.device.inner.buffer_copy_offset_alignment();
        if let ResolvedCopy::BufferToTexture { src_offset: offset, .. } | ResolvedCopy::TextureToBuffer { dst_offset: offset, .. } = resolved {
            if offset % placement != 0 {
                return Err(Error::Unsupported(format!("{:?} places buffer-texture copies at multiples of {placement} bytes ({offset} given)", self.device.backend())));
            }
        }
        match resolved {
            ResolvedCopy::BufferToTexture { dst_plane, .. } => self.device.inner.check_plane_copy(dst.info().texture.unwrap().format, dst_plane, true, false)?,
            ResolvedCopy::TextureToBuffer { src_plane, .. } => self.device.inner.check_plane_copy(self.info().texture.unwrap().format, src_plane, false, false)?,
            ResolvedCopy::TextureToTexture { src_plane, dst_plane, .. } => {
                self.device.inner.check_plane_copy(self.info().texture.unwrap().format, src_plane, false, true)?;
                self.device.inner.check_plane_copy(dst.info().texture.unwrap().format, dst_plane, true, true)?;
            }
            ResolvedCopy::BufferToBuffer { .. } => {}
        }
        Ok(resolved)
    }

    /// Queue a GPU copy without waiting: the returned [`Fence`] completes when it is done
    /// (and keeps both resources alive until then).
    pub fn copy_to_submit(&self, dst: &Resource, region: &CopyRegion) -> Result<Fence> {
        self.device.one_shot(|l| l.copy(self, dst, region))
    }

    /// `copy_to` as a future (works with any async runtime).
    pub fn copy_to_async(&self, dst: &Resource, region: &CopyRegion) -> GpuFuture {
        GpuFuture::from_result(self.copy_to_submit(dst, region))
    }

    /// Resolve this multisampled colour texture into `dst`, an ordinary texture of the same
    /// format and size: each pixel becomes the average of its samples. Then wait.
    ///
    /// `dst` has one sample, one mip and the source's slices (each resolved into the slice of
    /// the same index) and can be a render target (it has the
    /// source's format, so it can). Integer and depth formats have no average and are refused:
    /// read their samples in a shader instead (`Texture2DMS`).
    pub fn resolve_to(&self, dst: &Resource) -> Result<()> {
        Device::finish(self.resolve_to_submit(dst)?)
    }

    /// Queue a resolve without waiting: the returned [`Fence`] completes when it is done.
    pub fn resolve_to_submit(&self, dst: &Resource) -> Result<Fence> {
        self.device.one_shot(|l| l.resolve(self, dst))
    }

    /// `resolve_to` as a future.
    pub fn resolve_to_async(&self, dst: &Resource) -> GpuFuture {
        GpuFuture::from_result(self.resolve_to_submit(dst))
    }

    /// Validate a resolve into `dst` (one-shot and command list resolves).
    pub(crate) fn check_resolve(&self, dst: &Resource) -> Result<()> {
        self.check_resolve_of(dst, false)
    }

    /// A depth target's resolve into `dst` (`DepthTarget::resolve`): a multisampled depth
    /// texture into a one-sample one of its format, size and slices, neither a view.
    pub(crate) fn check_depth_resolve(&self, dst: &Resource) -> Result<()> {
        let (Some(s), Some(d)) = (self.info().texture, dst.info().texture) else {
            return Err(Error::Value("a depth resolve takes a multisampled depth texture and a destination texture".into()));
        };
        if dst.is_transient() {
            return Err(Error::Value("a resolve destination is kept: it cannot be transient".into()));
        }
        if self.inner.is_view() || dst.inner.is_view() {
            return Err(Error::Value("views cannot be resolved: resolve the textures themselves".into()));
        }
        if s.samples <= 1 || d.samples != 1 {
            return Err(Error::Value(format!("a depth resolve goes from a multisampled texture into one of 1 sample ({} into {})", s.samples, d.samples)));
        }
        if s.format != d.format || !s.format.is_depth() {
            return Err(Error::Value("a depth resolve keeps the depth format".into()));
        }
        if d.dimension != TextureDimension::D2 || d.mips != 1 || d.slices != s.slices || (s.width, s.height) != (d.width, d.height) {
            return Err(Error::Value("the destination of a depth resolve is a 2D texture of the source's size and slices, one mip".into()));
        }
        Ok(())
    }

    /// `check_resolve`; with `integer_in_pass`, an integer format is accepted (a pass's resolve
    /// of an integer target takes sample zero).
    pub(crate) fn check_resolve_of(&self, dst: &Resource, integer_in_pass: bool) -> Result<()> {
        let (Some(s), Some(d)) = (self.info().texture, dst.info().texture) else {
            return Err(Error::Value("resolve takes a multisampled texture and a destination texture".into()));
        };
        if dst.is_transient() {
            return Err(Error::Value("a resolve destination is kept: it cannot be transient".into()));
        }
        if self.inner.is_view() || dst.inner.is_view() {
            return Err(Error::Value("views cannot be resolved: resolve the textures themselves".into()));
        }
        if s.samples <= 1 {
            return Err(Error::Value("the source of a resolve is a multisampled texture (this one has 1 sample: copy it with copy_to)".into()));
        }
        if d.samples != 1 {
            return Err(Error::Value(format!("the destination of a resolve has 1 sample ({} given)", d.samples)));
        }
        let name = |f: Format| f.name().unwrap_or("?");
        if s.format != d.format {
            return Err(Error::Value(format!("a resolve keeps the format: {} into {}", name(s.format), name(d.format))));
        }
        // Every slice into the slice of the same index (a multiview pass's targets).
        if d.dimension != TextureDimension::D2 || d.mips != 1 || d.slices != s.slices {
            return Err(Error::Value(format!("the destination of a resolve is a 2D texture with one mip and the source's slices ({} given, {} needed)", d.slices, s.slices)));
        }
        if (s.width, s.height) != (d.width, d.height) {
            return Err(Error::Value(format!("a resolve keeps the size: {}x{} into {}x{}", s.width, s.height, d.width, d.height)));
        }
        if s.format.is_depth() {
            return Err(Error::Unsupported(format!("resolving {} (depth resolve): read the samples in a shader (Texture2DMS)", name(s.format))));
        }
        if s.format.is_integer() && !integer_in_pass {
            return Err(Error::Unsupported(format!(
                "resolving {}: integer formats have no average; a render pass resolves one to sample zero where Device::resolves_integer_in_pass, otherwise read the samples in a shader (Texture2DMS)",
                name(s.format)
            )));
        }
        if !dst.inner.can_be_target() || !self.device.inner.can_resolve(s.format) {
            return Err(Error::Unsupported(format!("resolving {} on this device ({} backend)", name(s.format), self.device.backend().name())));
        }
        Ok(())
    }

    /// Whether this texture got no memory of its own: a transient texture
    /// ([`TextureDesc::transient`]) the device keeps in tile memory only (Vulkan
    /// `LAZILY_ALLOCATED` memory, Metal `MTLStorageModeMemoryless`). False elsewhere, and on
    /// devices without such memory (desktop GPUs, D3D12, WebGPU).
    pub fn memoryless(&self) -> bool {
        self.inner.memoryless()
    }

    /// A transient texture ([`TextureDesc::transient`]), or a view of one.
    pub(crate) fn is_transient(&self) -> bool {
        let parent = self.inner.view_of().map(|(p, _)| p.info()).unwrap_or(self.info());
        parent.texture.is_some_and(|t| t.transient)
    }

    /// Samples per pixel of a texture (1 for buffers and ordinary textures).
    pub fn samples(&self) -> u32 {
        self.info().samples()
    }

    pub fn tiles(&self) -> TileInfo {
        self.inner.tiles()
    }

    /// Mip levels of a texture (1 for buffers).
    pub fn mips(&self) -> u32 {
        self.info().mips()
    }

    /// Row pitch of mip level `mip` when copied to a buffer.
    pub fn mip_row_pitch(&self, mip: u32) -> u32 {
        self.info().mip_row_pitch(mip, self.inner.row_alignment())
    }

    /// Bytes of mip level `mip` (of one slice) when copied to a buffer.
    pub fn mip_size(&self, mip: u32) -> u64 {
        self.info().mip_size(mip, self.inner.row_alignment())
    }

    /// The layout of mip `mip` of `plane` in a buffer (spec §3.4): what `upload2d`,
    /// `readback2d` and copies of a block-compressed or multi-plane texture work in. For
    /// compressed formats `width`/`height` passed to `upload2d`/`readback2d` are
    /// `blocks_wide`/`blocks_high` and `bytes_per_pixel` is `block_size`.
    pub fn plane_layout(&self, mip: u32, plane: Plane) -> Result<SubresourceLayout> {
        self.device.alive()?;
        let t = self.info().texture.ok_or_else(|| Error::Value("plane layouts are of textures".into()))?;
        let mut l = layout::plane_layout(&t, mip, plane, self.inner.row_alignment())?;
        if mip == 0 && layout::is_legacy(t.format) {
            // the backend's mip 0 layout (WebGPU pads the size)
            l.row_pitch = self.info().row_pitch;
            l.size = self.info().size;
        }
        Ok(l)
    }

    /// A view of this texture (spec §4): a range of mips and slices, a format of its view
    /// family (with `mutable_format`), one plane. Views bind as SRV, UAV or render target;
    /// they cannot be copied, and a view of a view is an error.
    pub fn view(&self, desc: &ViewDesc) -> Result<Texture> {
        self.device.alive()?;
        let t = self.info().texture.ok_or_else(|| Error::Value("view takes views of textures: take views of buffers with buffer_view".into()))?;
        if self.inner.is_view() {
            return Err(Error::Value("a view of a view: take views from the texture".into()));
        }
        if t.samples > 1 {
            return Err(Error::Value("a multisampled texture has no views (one mip, one slice): bind or draw into the texture itself, or resolve it first (resolve_to)".into()));
        }
        let v = view::resolve_view(&t, desc)?;
        // A view is tracked through its texture (`view_of`): no guard of its own.
        Ok(Resource { inner: self.device.observe(self.inner.view(&self.inner, &v))?, _heap: self._heap.clone(), device: self.device.clone(), _tracked: None, label: Arc::default() })
    }

    /// A range view of this buffer (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md
    /// §5): a CBV, SRV or UAV of `desc.size` bytes at `desc.offset`, with its own stride or
    /// format, bound like a buffer in slots, by name and in a [`DescriptorHeap`]. It keeps the buffer alive, is tracked as the
    /// whole buffer, and cannot be copied, mapped, used as indirect arguments, an index buffer
    /// or acceleration-structure input (give the buffer and an offset there). A view of a view,
    /// of a texture or of an acceleration structure is `Error::Value`; see [`BufferViewDesc`]
    /// for the alignment rules. `Error::Unsupported` on backends without them.
    pub fn buffer_view(&self, desc: &BufferViewDesc) -> Result<Buffer> {
        self.device.alive()?;
        if self.inner.is_acceleration_structure() {
            return Err(Error::Value("acceleration structures have no buffer views".into()));
        }
        if self.inner.is_view() {
            return Err(Error::Value("a view of a view: take views from the buffer".into()));
        }
        if !self.info().is_buffer() {
            return Err(Error::Value("buffer_view takes views of buffers: take views of textures with view".into()));
        }
        let v = view::resolve_buffer_view(&self.device.limits(), self.info(), desc)?;
        // Tracked through its buffer (`buffer_view_of`): no guard of its own.
        Ok(Resource { inner: self.device.observe(self.inner.buffer_view(&self.inner, &v))?, _heap: self._heap.clone(), device: self.device.clone(), _tracked: None, label: Arc::default() })
    }

    /// A view of mip level `mip` (every slice): `view(&ViewDesc::new().with_mips(mip..mip + 1))`
    /// (e.g. to generate a mip chain with a compute shader: read level `m - 1`, write level
    /// `m`). Views cannot be copied: copy the texture itself with `src_mip`/`dst_mip`.
    pub fn mip_view(&self, mip: u32) -> Result<Texture> {
        if self.info().texture.is_some() && mip >= self.mips() {
            return Err(Error::Value(format!("invalid mip level {mip} (the texture has {})", self.mips())));
        }
        self.view(&ViewDesc::new().with_mips(mip..mip + 1))
    }

    /// Map (or unmap) many tiles of a sparse resource in one queue operation and wait. GPU
    /// work submitted after it sees the new mappings.
    pub fn bind_tiles(&self, tiles: &[TileMapping<'_>]) -> Result<()> {
        self.bind_tiles_submit(tiles)?.wait()
    }

    /// Queue a [`bind_tiles`](Self::bind_tiles) without waiting: work submitted afterwards is
    /// ordered after it, the CPU is not blocked (stream tiles while rendering).
    pub fn bind_tiles_submit(&self, tiles: &[TileMapping<'_>]) -> Result<Fence> {
        self.device.alive()?;
        if self.inner.is_view() {
            return Err(Error::Value("bind tiles of the texture, not of a view".into()));
        }
        let mappings: Vec<backend::TileMappingImpl<'_>> = tiles
            .iter()
            .map(|t| backend::TileMappingImpl { x: t.x, y: t.y, z: t.z, slice: t.slice, heap: t.heap.map(|(h, o)| (&h.inner, o)) })
            .collect();
        // Under the device state lock: the bind is a write on the main queue that later uses on
        // every queue wait for (spec 2026-12-02-async-queues §4.2 "Sparse binds").
        let mut state = self.device.state.lock().unwrap_or_else(|e| e.into_inner());
        let fence = self.device.observe(self.inner.bind_tiles_submit(&mappings))?;
        match fence.point() {
            Some((queue, value)) => state.record_write(tracked_key(&self.inner), queue, value),
            None => state.mark_dirty(tracked_key(&self.inner)),
        }
        drop(state);
        let mut keep: Vec<Arc<dyn std::any::Any + Send + Sync>> = vec![Arc::new(self.inner.clone())];
        keep.extend(tiles.iter().filter_map(|t| t.heap).map(|(h, _)| Arc::new(h.inner.clone()) as Arc<dyn std::any::Any + Send + Sync>));
        Ok(Fence::new(fence, stamps::MAIN, keep, &self.device.waits, &self.device.lost))
    }

    /// `bind_tiles` as a future.
    pub fn bind_tiles_async(&self, tiles: &[TileMapping<'_>]) -> GpuFuture {
        GpuFuture::from_result(self.bind_tiles_submit(tiles))
    }

    /// Map (or unmap with `None`) a tile of a sparse resource to heap memory.
    pub fn bind_tile(&self, x: u32, y: u32, z: u32, heap: Option<(&Heap, u64)>, slice: u32) -> Result<()> {
        self.device.alive()?;
        self.device.observe(self.inner.bind_tile(x, y, z, heap.map(|(h, o)| (&h.inner, o)), slice))?;
        self.mark_dirty();
        Ok(())
    }

    /// Something the tracker cannot see changed the resource (a tile mapping): its next use in
    /// a command list waits for everything before it (spec §3.1).
    fn mark_dirty(&self) {
        self.device.state.lock().unwrap_or_else(|e| e.into_inner()).mark_dirty(tracked_key(&self.inner));
    }

    pub fn backend_impl(&self) -> &Arc<dyn ResourceImpl> {
        &self.inner
    }

    /// Name the resource for capture tools, validation messages and device-lost reports (spec §4).
    pub fn set_label(&self, label: &str) {
        // The native call runs under the lock: clones naming the resource at once leave the
        // stored and the native name the same (review M-8).
        let mut stored = self.label.lock().unwrap_or_else(|e| e.into_inner());
        *stored = Some(label.to_string());
        self.inner.set_label(label);
    }

    /// What [`set_label`](Self::set_label) stored, on every backend.
    pub fn label(&self) -> Option<String> {
        self.label.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The backend's own record of the name: D3D12 private data, Metal `label` (tests; `None`
    /// where the API has no query).
    #[doc(hidden)]
    pub fn debug_native_label(&self) -> Option<String> {
        self.inner.debug_native_label()
    }
}

#[derive(Clone)]
pub struct Sampler {
    inner: Arc<dyn SamplerImpl>,
}

impl Sampler {
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }
}

/// Resources and options of a compute pipeline.
///
/// Every resource the shader reads (its reflection: what its entry point uses) must be bound,
/// by name or by slot, or creation is refused naming each one. By slot this is checked where
/// the reflection is known: [`Shader`]s and SPIR-V blobs; on D3D12 from the DXIL of HLSL
/// sources. Precompiled MSL and DXIL blobs carry no reflection and are not checked. Bindless
/// and descriptor heap pipelines are not checked.
#[derive(Default, Clone, Copy)]
pub struct ComputeDesc<'a> {
    /// Read every resource and sampler from this heap (`ResourceDescriptorHeap[i]`,
    /// `SamplerDescriptorHeap[i]`, Shader Model 6.6) instead of slots: the slot lists, `named`
    /// and `bindless` stay empty, but `srv` may hold TLASes (read at `t<slot>`), for devices
    /// whose heaps cannot hold them (`Capabilities::heap_acceleration_structures` false, RADV).
    /// Push constants are at `b0`.
    pub heap: Option<&'a DescriptorHeap>,
    pub cbv: &'a [&'a Resource],
    pub srv: &'a [&'a Resource],
    pub uav: &'a [&'a Resource],
    pub samplers: &'a [&'a Sampler],
    pub push_size: u32,
    pub bindless: u32,
    /// Resources by name (`register` or variable names in the shader), instead of `cbv`/`srv`/`uav`.
    /// Every resource the shader reads must be named; a slot left empty by one the compiler
    /// dropped (declared but unused) needs nothing.
    pub named: &'a [(&'a str, &'a Resource)],
    /// Samplers by name, instead of `samplers`.
    pub named_samplers: &'a [(&'a str, &'a Sampler)],
    /// Dynamic constant buffers (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md
    /// §4): CBV slots `0..dynamic_cbv.len()` take a byte offset per operation
    /// ([`CommandList::set_dynamic_offsets`]), and `dynamic_cbv[i]` is the size in bytes of the
    /// window slot `i` shows at its offset. At most [`MAX_DYNAMIC_CBV`]; each size a non-zero
    /// multiple of 16, at most `Limits::max_constant_buffer_range`. The slots must be bound
    /// when the pipeline is created, to buffers of at least the window. Not on descriptor heap
    /// pipelines (`Error::Unsupported`); needs `Capabilities::dynamic_constant_buffers`.
    pub dynamic_cbv: &'a [u32],
}

/// Refuse a `dynamic_cbv` the device or the pipeline cannot have (see [`ComputeDesc::dynamic_cbv`]).
/// `cbv` is the pipeline's CBV list, `stages` its shaders: where every stage has a reflection
/// (not bindless), each dynamic slot must be a constant buffer a stage declares.
pub(crate) fn check_dynamic_cbv(device: &Device, dynamic: &[u32], cbv: &[Option<&Resource>], stages: &[&dyn ShaderSource], bindless: bool) -> Result<()> {
    if dynamic.is_empty() {
        return Ok(());
    }
    if !device.capabilities().dynamic_constant_buffers {
        return Err(Error::Unsupported(format!("dynamic constant buffers on the {} backend", device.backend().name())));
    }
    if dynamic.len() > MAX_DYNAMIC_CBV {
        return Err(Error::Value(format!("{} dynamic constant buffers: at most {MAX_DYNAMIC_CBV}", dynamic.len())));
    }
    let max = device.limits().max_constant_buffer_range;
    for (i, &size) in dynamic.iter().enumerate() {
        if size == 0 || size % 16 != 0 || size > max {
            return Err(Error::Value(format!("dynamic constant buffer b{i}: a window of {size} bytes (a non-zero multiple of 16, at most max_constant_buffer_range, {max})")));
        }
        let Some(Some(r)) = cbv.get(i) else {
            return Err(Error::Value(format!("dynamic constant buffer b{i} is not bound: bind a buffer of at least {size} bytes when creating the pipeline")));
        };
        if !r.info().is_buffer() || r.inner.is_acceleration_structure() {
            return Err(Error::Value(format!("dynamic constant buffer b{i} must be a buffer")));
        }
        if r.size() < size as u64 {
            return Err(Error::Value(format!("dynamic constant buffer b{i}: the buffer bound ({} bytes) is smaller than its window ({size} bytes)", r.size())));
        }
    }
    if bindless {
        return Ok(());
    }
    // Where it is known (every stage has a reflection), each dynamic slot is a CBV of a stage.
    let mut slots = Vec::new();
    for stage in stages {
        let Ok(reflection) = stage.declared_slots() else { return Ok(()) };
        slots.extend(reflection.bindings.iter().filter(|b| b.class == BindingClass::Cbv).map(|b| b.slot));
    }
    if let Some(i) = (0..dynamic.len() as u32).find(|i| !slots.contains(i)) {
        return Err(Error::Value(format!("dynamic constant buffer b{i}: the shader declares no constant buffer there")));
    }
    Ok(())
}

/// The slot lists of a pipeline: given by slot, or resolved from names against the shader
/// (where `None` is a hole: a slot no resource of the shader has, left by one the compiler
/// dropped).
pub(crate) struct BindingLists<'a> {
    pub cbv: Vec<Option<&'a Resource>>,
    pub srv: Vec<Option<&'a Resource>>,
    pub uav: Vec<Option<&'a Resource>>,
    pub samplers: Vec<Option<&'a Sampler>>,
    /// Set when bindings were given by name (rebinding by name needs it).
    pub reflection: Option<Arc<Names>>,
}

/// What a pipeline created with named bindings knows of its names.
pub(crate) struct Names {
    /// The resources the stages use, by name.
    pub used: Arc<shaders::Reflection>,
    /// Names given for resources the shader declares but its entry points do not use: accepted
    /// and ignored (rebinding them too), as they were before the stages' use was reflected.
    pub ignored: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn binding_lists<'a>(
    reflection: impl FnOnce() -> Result<Arc<shaders::Reflection>>,
    declared: impl FnOnce() -> Result<Arc<shaders::Reflection>>,
    cbv: &'a [&'a Resource],
    srv: &'a [&'a Resource],
    uav: &'a [&'a Resource],
    samplers: &'a [&'a Sampler],
    named: &'a [(&'a str, &'a Resource)],
    named_samplers: &'a [(&'a str, &'a Sampler)],
) -> Result<BindingLists<'a>> {
    let lists = if named.is_empty() && named_samplers.is_empty() {
        let some = |l: &'a [&'a Resource]| l.iter().map(|r| Some(*r)).collect();
        BindingLists { cbv: some(cbv), srv: some(srv), uav: some(uav), samplers: samplers.iter().map(|s| Some(*s)).collect(), reflection: None }
    } else {
        named_lists(reflection, declared, cbv, srv, uav, samplers, named, named_samplers)?
    };
    for r in lists.cbv.iter().flatten() {
        view::check_bindable(BindingClass::Cbv, r)?;
    }
    for r in lists.srv.iter().flatten() {
        view::check_bindable(BindingClass::Srv, r)?;
    }
    for r in lists.uav.iter().flatten() {
        view::check_bindable(BindingClass::Uav, r)?;
    }
    Ok(lists)
}

#[allow(clippy::too_many_arguments)]
fn named_lists<'a>(
    reflection: impl FnOnce() -> Result<Arc<shaders::Reflection>>,
    declared: impl FnOnce() -> Result<Arc<shaders::Reflection>>,
    cbv: &'a [&'a Resource],
    srv: &'a [&'a Resource],
    uav: &'a [&'a Resource],
    samplers: &'a [&'a Sampler],
    named: &'a [(&'a str, &'a Resource)],
    named_samplers: &'a [(&'a str, &'a Sampler)],
) -> Result<BindingLists<'a>> {
    if !(cbv.is_empty() && srv.is_empty() && uav.is_empty() && samplers.is_empty()) {
        return Err(Error::Value("give resources either by name (named, named_samplers) or by slot (cbv, srv, uav, samplers), not both".into()));
    }
    let reflection = reflection()?;
    // A name the stages do not use but the shader declares is ignored; one it does not
    // declare is refused by `resolve_slots`.
    let unused = |name: &str| reflection.get(name).is_none();
    let mut ignored = Vec::new();
    if named.iter().map(|(n, _)| *n).chain(named_samplers.iter().map(|(n, _)| *n)).any(unused) {
        let declared = declared()?;
        ignored = named.iter().map(|(n, _)| *n).chain(named_samplers.iter().map(|(n, _)| *n)).filter(|n| unused(n) && declared.get(n).is_some()).map(str::to_string).collect();
    }
    let keep = |n: &str| !ignored.iter().any(|i| i == n);
    let named: Vec<(&str, &'a Resource)> = named.iter().filter(|(n, _)| keep(n)).copied().collect();
    let named_samplers: Vec<(&str, &'a Sampler)> = named_samplers.iter().filter(|(n, _)| keep(n)).copied().collect();
    let r = reflection.resolve_slots(&named, &named_samplers)?;
    Ok(BindingLists { cbv: r.cbv, srv: r.srv, uav: r.uav, samplers: r.samplers, reflection: Some(Arc::new(Names { used: reflection, ignored })) })
}

impl BindingLists<'_> {
    /// Every resource a stage reads must be bound, wherever its slot is, or the pipeline is
    /// refused naming each one with the stages reading it. Not for bindless or descriptor heap
    /// pipelines (`unchecked`). By name, the stages' reflections are at hand. By slot, D3D12
    /// checks from the DXIL of each stage (`registers`); elsewhere a stage is checked when it
    /// has a reflection (any `Shader` source, SPIR-V blobs) and `by_slot` allows it.
    pub(crate) fn check_reads(&self, device: &Device, stages: &[&dyn ShaderSource], unchecked: bool, by_slot: bool) -> Result<()> {
        let named = self.reflection.is_some();
        if unchecked || (!named && (!by_slot || device.shader_binary_type() == ShaderBinaryType::Dxil)) {
            return Ok(());
        }
        let bound = |class: BindingClass, slot: u32| {
            let slot = slot as usize;
            match class {
                BindingClass::Cbv => self.cbv.get(slot).is_some_and(Option::is_some),
                BindingClass::Srv => self.srv.get(slot).is_some_and(Option::is_some),
                BindingClass::Uav => self.uav.get(slot).is_some_and(Option::is_some),
                BindingClass::Sampler => self.samplers.get(slot).is_some_and(Option::is_some),
            }
        };
        // Each unbound resource once, with the stages reading it.
        let mut missing: Vec<(shaders::ShaderBinding, Vec<usize>)> = Vec::new();
        for (i, stage) in stages.iter().enumerate() {
            // By slot a stage without a reflection (MSL or DXIL blobs) is not known: the
            // backend reports what it finds. By name, the reflection was made already.
            let reflection = match if named { stage.reflection() } else { stage.used_slots() } {
                Ok(r) => r,
                Err(_) if !named => continue,
                Err(e) => return Err(e),
            };
            for b in reflection.bindings.iter().filter(|b| !bound(b.class, b.slot)) {
                match missing.iter_mut().find(|(m, _)| *m == *b) {
                    Some((_, stages)) => stages.push(i),
                    None => missing.push((b.clone(), vec![i])),
                }
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let items: Vec<String> = missing.iter().map(|(b, stages)| shaders::unbound_item(b, stages)).collect();
        Err(shaders::unbound_error(&items))
    }

    /// Refuse the holes (`why` D3D12 cannot place them), naming each slot.
    pub(crate) fn refuse_holes(&self, why: &str) -> Result<()> {
        let holes = |letter: char, bound: Vec<bool>| bound.into_iter().enumerate().filter(|(_, b)| !b).map(move |(s, _)| format!("{letter}{s}"));
        let bound = |l: &[Option<&Resource>]| l.iter().map(Option::is_some).collect::<Vec<_>>();
        let holes: Vec<String> = holes('b', bound(&self.cbv))
            .chain(holes('t', bound(&self.srv)))
            .chain(holes('u', bound(&self.uav)))
            .chain(holes('s', self.samplers.iter().map(Option::is_some).collect()))
            .collect();
        if holes.is_empty() {
            return Ok(());
        }
        Err(Error::Value(format!(
            "holes at {}: no resource of the shader is there (the compiler dropped an unused one); on D3D12 such a hole is refused here because {why}, so the registers of the shader cannot be matched to its slots",
            holes.join(", ")
        )))
    }

    /// The lists as the backends take them, holes kept.
    #[allow(clippy::type_complexity)]
    pub(crate) fn backend_lists(&self) -> (Vec<Option<Arc<dyn ResourceImpl>>>, Vec<Option<Arc<dyn ResourceImpl>>>, Vec<Option<Arc<dyn ResourceImpl>>>, Vec<Option<Arc<dyn SamplerImpl>>>) {
        let list = |l: &[Option<&Resource>]| l.iter().map(|r| r.map(|r| r.inner.clone())).collect();
        (list(&self.cbv), list(&self.srv), list(&self.uav), self.samplers.iter().map(|s| s.map(|s| s.inner.clone())).collect())
    }
}

/// Metal compute: the MSL numbers its buffers, textures and samplers, each kind on its own, in
/// order over every resource the SPIR-V it was made from declares (`numbered`), and puts the
/// push constants after the last buffer; the backend numbers what it is given. So give it
/// exactly the numbered slots. A slot bound that the MSL does not number (its resource was
/// dropped) is left out, and rebinding it does nothing there. A numbered slot left empty (a
/// resource declared and not used) takes the resource named for it and ignored, or else a small
/// placeholder of its kind: the shader never reads it, it only keeps the indices after it, the
/// push constants' too, where the MSL has them.
///
/// Not covered (Metal does not take them anyway): resources in a space other than 0, which
/// SPIRV-Cross numbers too but `numbered` leaves out, and resource arrays outside bindless
/// pipelines, which take one index per element but a single slot here.
#[allow(clippy::type_complexity)]
fn metal_lists(
    device: &Device,
    numbered: &[shaders::MslSlot],
    ignored: &[String],
    named: &[(&str, &Resource)],
    named_samplers: &[(&str, &Sampler)],
    resources: [&mut Vec<Option<Arc<dyn ResourceImpl>>>; 3],
    samplers: &mut Vec<Option<Arc<dyn SamplerImpl>>>,
) -> Result<()> {
    let ignored_named = |name: &str| ignored.iter().any(|n| n == name);
    let (mut buffer, mut texture): (Option<Arc<dyn ResourceImpl>>, Option<Arc<dyn ResourceImpl>>) = (None, None);
    for (class, list) in [BindingClass::Cbv, BindingClass::Srv, BindingClass::Uav].into_iter().zip(resources) {
        let n: Vec<&shaders::MslSlot> = numbered.iter().filter(|s| s.binding.class == class).collect();
        for (i, r) in list.iter_mut().enumerate() {
            if !n.iter().any(|s| s.binding.slot as usize == i) {
                *r = None;
            }
        }
        for s in n {
            let slot = s.binding.slot as usize;
            if list.get(slot).is_some_and(Option::is_some) {
                continue;
            }
            // The named resource only when Metal takes it as the same kind (a buffer or a
            // texture), else it would take another kind's index and shift the ones after it.
            let kind_of = |r: &Resource| if r.info().is_buffer() { shaders::MslKind::Buffer } else { shaders::MslKind::Texture };
            let fill = match named.iter().find(|(name, r)| ignored_named(name) && *name == s.binding.name && kind_of(r) == s.kind) {
                Some((_, r)) => r.inner.clone(),
                None if s.kind == shaders::MslKind::Texture => {
                    if texture.is_none() {
                        texture = Some(device.create_texture(TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM))?.inner.clone());
                    }
                    texture.clone().unwrap()
                }
                None => {
                    if buffer.is_none() {
                        buffer = Some(device.create_buffer(BufferDesc { size: 256, ..Default::default() })?.inner.clone());
                    }
                    buffer.clone().unwrap()
                }
            };
            if list.len() <= slot {
                list.resize(slot + 1, None);
            }
            list[slot] = Some(fill);
        }
    }
    let n: Vec<&shaders::MslSlot> = numbered.iter().filter(|s| s.binding.class == BindingClass::Sampler).collect();
    for (i, s) in samplers.iter_mut().enumerate() {
        if !n.iter().any(|b| b.binding.slot as usize == i) {
            *s = None;
        }
    }
    let mut placeholder: Option<Arc<dyn SamplerImpl>> = None;
    for s in n {
        let slot = s.binding.slot as usize;
        if samplers.get(slot).is_some_and(Option::is_some) {
            continue;
        }
        let fill = match named_samplers.iter().find(|(name, _)| ignored_named(name) && *name == s.binding.name) {
            Some((_, sampler)) => sampler.inner.clone(),
            None => {
                if placeholder.is_none() {
                    placeholder = Some(device.create_sampler(SamplerDesc::default())?.inner.clone());
                }
                placeholder.clone().unwrap()
            }
        };
        if samplers.len() <= slot {
            samplers.resize(slot + 1, None);
        }
        samplers[slot] = Some(fill);
    }
    Ok(())
}

/// Rebind by name: the slot of `name` from the reflection the pipeline was created with,
/// `None` for a name it was given and ignores (the stages do not use that resource).
pub(crate) fn named_slot(names: &Option<Arc<Names>>, name: &str) -> Result<Option<(BindingClass, u32)>> {
    let names = names.as_ref().ok_or_else(|| Error::Value("rebinding by name needs a pipeline created with named bindings".into()))?;
    if names.ignored.iter().any(|n| n == name) {
        return Ok(None);
    }
    let (class, slot) = names.used.slot(name, None)?;
    if class == BindingClass::Sampler {
        return Err(Error::Value(format!("'{name}' is a sampler: samplers cannot be rebound")));
    }
    Ok(Some((class, slot)))
}

/// The checks every indirect dispatch makes on its argument buffer (spec
/// 2026-12-02-dispatch-rays-indirect-design §6 rules 5, 6, 8 and 9): `size` bytes at `offset` of
/// a buffer that is not a Readback one, with `offset` a multiple of 4. All are `Error::Value`
/// before the list's tracker moves.
pub(crate) fn check_indirect_args(args: &Resource, offset: u64, size: u64, what: &str) -> Result<()> {
    let info = args.info();
    if !info.is_buffer() {
        return Err(Error::Value(format!("{what}: the arguments must be in a Buffer")));
    }
    not_a_buffer_view(args, what)?;
    // D3D12 keeps Readback buffers in COPY_DEST: neither indirect arguments nor a copy source.
    if info.heap_type == HeapType::Readback {
        return Err(Error::Value(format!("{what}: the arguments cannot be in a Readback buffer: use a Default or Upload one")));
    }
    if offset % 4 != 0 {
        return Err(Error::Value(format!("{what}: offset {offset} is not a multiple of 4")));
    }
    match offset.checked_add(size) {
        Some(end) if end <= args.size() => Ok(()),
        _ => Err(Error::Value(format!("{what}: {size} bytes at offset {offset} do not fit in the {} bytes of the buffer", args.size()))),
    }
}

/// A compute pipeline with its bound resources.
pub struct Compute {
    inner: Arc<dyn ComputeImpl>,
    push_size: u32,
    /// Bindless slots per class (0: classic binding).
    bindless: u32,
    bindings: Bindings,
    _samplers: Vec<Arc<dyn SamplerImpl>>,
    reflection: Option<Arc<Names>>,
    /// The descriptor heap the pipeline reads from (kept alive, told about submitted work).
    heap: Option<DescriptorHeap>,
    /// The window sizes of its dynamic constant buffers (`ComputeDesc::dynamic_cbv`).
    dynamic_cbv: Vec<u32>,
    device: Device,
}

impl Compute {
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size || push.len() % 4 != 0 {
            return Err(Error::Value(format!(
                "Invalid push buffer size ({}): must be a multiple of 4 and no more than {}",
                push.len(),
                self.push_size
            )));
        }
        Ok(())
    }

    /// Run the shader on an `x * y * z` grid of thread groups and wait for completion.
    pub fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        Device::finish(self.device.one_shot(|l| l.dispatch(self, x, y, z, push))?)
    }

    fn check_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.check_push(push)?;
        check_indirect_args(args, offset, 12, "dispatch_indirect")
    }

    /// The bindings as they are now: frozen in the backend, and as seen by the tracker.
    fn snapshot(&self) -> bindings::Snapshot {
        self.bindings.snapshot(|| self.inner.snapshot())
    }

    /// Like `dispatch` but the group counts are read (3 x u32) from `args` at `offset`: a
    /// Default or Upload buffer, `offset` a multiple of 4 (others are `Error::Value`).
    pub fn dispatch_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        Device::finish(self.device.one_shot(|l| l.dispatch_indirect(self, args, offset, push))?)
    }

    /// Queue a dispatch without waiting: the returned [`Fence`] completes when the GPU is done.
    pub fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch(self, x, y, z, push))
    }

    /// `dispatch` as a future (works with any async runtime).
    pub fn dispatch_async(&self, x: u32, y: u32, z: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_submit(x, y, z, push))
    }

    /// Queue an indirect dispatch without waiting; `args` and `offset` as for `dispatch_indirect`.
    pub fn dispatch_indirect_submit(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch_indirect(self, args, offset, push))
    }

    /// `dispatch_indirect` as a future (same argument rules).
    pub fn dispatch_indirect_async(&self, args: &Resource, offset: u64, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_indirect_submit(args, offset, push))
    }

    pub fn bind_cbv(&self, index: u32, r: &Resource) -> Result<()> {
        self.bind(BindingClass::Cbv, index, r)
    }
    pub fn bind_srv(&self, index: u32, r: &Resource) -> Result<()> {
        self.bind(BindingClass::Srv, index, r)
    }
    pub fn bind_uav(&self, index: u32, r: &Resource) -> Result<()> {
        self.bind(BindingClass::Uav, index, r)
    }

    /// Rebind the resource called `name` (pipelines created with named bindings).
    pub fn bind_named(&self, name: &str, r: &Resource) -> Result<()> {
        let Some((class, slot)) = named_slot(&self.reflection, name)? else { return Ok(()) };
        self.bind(class, slot, r)
    }

    fn bind(&self, class: BindingClass, index: u32, r: &Resource) -> Result<()> {
        self.device.alive()?;
        crate::view::check_bindable(class, r)?;
        // A heap pipeline's slots are its TLAS SRVs (`ComputeDesc::heap`).
        if self.heap.is_some() && !(class == BindingClass::Srv && r.inner.is_acceleration_structure()) {
            return Err(Error::Value("a pipeline using a DescriptorHeap has no slots to bind but TLAS SRVs: put the resource in the heap".into()));
        }
        self.bindings.bind(class, index, &r.inner, || self.inner.bind(class, index, &r.inner))
    }
}
