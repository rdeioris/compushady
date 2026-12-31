//! The interface every GPU backend implements.
//!
//! Backends deal only with GPU work; argument validation that is identical everywhere
//! (copy bounds, 2D upload layouts, descriptor counts) lives in the core crate.

use std::any::Any;
use std::future::Future;
use std::mem::MaybeUninit;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Waker;

use crate::types::*;
use crate::{Format, Plane, Result, copy::ResolvedCopy};

pub use crate::render_pass::{IndexFormat, Load, Rect, Viewport};

#[cfg(all(feature = "d3d12", windows))]
pub mod d3d12;
#[cfg(all(feature = "d3d12", windows))]
pub(crate) mod dxgi_display;
#[cfg(any(test, all(feature = "vulkan", target_os = "linux")))]
#[cfg_attr(not(all(feature = "vulkan", target_os = "linux")), allow(dead_code))]
mod edid;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub mod vulkan;
#[cfg(all(any(feature = "webgpu", feature = "webgl2"), target_arch = "wasm32"))]
pub(crate) mod web_shaders;
#[cfg(all(feature = "webgl2", target_arch = "wasm32"))]
pub mod webgl2;
#[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
pub mod webgpu;

/// The bind group of a class, where compushady lays a WebGPU pipeline out itself.
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
pub(crate) fn group_of(class: BindingClass) -> usize {
    match class {
        BindingClass::Cbv => 0,
        BindingClass::Srv => 1,
        BindingClass::Uav => 2,
        BindingClass::Sampler => 3,
    }
}

/// Caps for the formats of earlier releases, as every backend handled them before step 3:
/// a backend that does not query the device yet returns this. New formats get nothing.
pub fn legacy_caps(format: Format) -> FormatCaps {
    if !crate::layout::is_legacy(format) || matches!(format, Format::R9G9B9E5_SHAREDEXP | Format::R11G11B10_FLOAT) {
        return FormatCaps::default();
    }
    let int = format.name().is_some_and(|n| n.ends_with("_UINT") || n.ends_with("_SINT"));
    let depth = format.is_depth();
    FormatCaps { sampled: true, filterable: !int, storage: !depth, storage_read_write: !depth, render: !depth, blend: !depth && !int, depth, copy: true }
}

/// Identifies a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Vulkan,
    D3D12,
    Metal,
    /// The browser's WebGPU (wasm32 only).
    WebGpu,
    /// The browser's WebGL2 (wasm32 only): rasterizer, no compute.
    WebGl2,
}

impl BackendKind {
    pub fn name(self) -> &'static str {
        match self {
            BackendKind::Vulkan => "vulkan",
            BackendKind::D3D12 => "d3d12",
            BackendKind::Metal => "metal",
            BackendKind::WebGpu => "webgpu",
            BackendKind::WebGl2 => "webgl2",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "vulkan" => Some(Self::Vulkan),
            "d3d12" => Some(Self::D3D12),
            "metal" => Some(Self::Metal),
            "webgpu" => Some(Self::WebGpu),
            "webgl2" => Some(Self::WebGl2),
            _ => None,
        }
    }

    /// Backends compiled into this build.
    pub fn available() -> Vec<BackendKind> {
        #[allow(unused_mut)]
        let mut v = Vec::new();
        #[cfg(all(feature = "d3d12", windows))]
        v.push(BackendKind::D3D12);
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        v.push(BackendKind::Metal);
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        v.push(BackendKind::Vulkan);
        #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
        v.push(BackendKind::WebGpu);
        #[cfg(all(feature = "webgl2", target_arch = "wasm32"))]
        v.push(BackendKind::WebGl2);
        v
    }

    /// The available backends the tests may open: only `COMPUSHADY_TEST_BACKEND`'s when it names
    /// one (so a test run can keep away from a GPU, for instance with
    /// `COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`).
    #[doc(hidden)]
    pub fn for_tests() -> Vec<BackendKind> {
        let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| Self::from_name(&b));
        Self::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).collect()
    }

    /// The platform's preferred backend among the available ones.
    pub fn platform_default() -> BackendKind {
        let available = Self::available();
        let preferred: &[BackendKind] = if cfg!(target_arch = "wasm32") {
            &[BackendKind::WebGpu, BackendKind::WebGl2]
        } else if cfg!(target_os = "windows") {
            &[BackendKind::D3D12, BackendKind::Vulkan]
        } else if cfg!(target_vendor = "apple") {
            &[BackendKind::Metal, BackendKind::Vulkan]
        } else {
            &[BackendKind::Vulkan]
        };
        preferred.iter().copied().find(|b| available.contains(b)).unwrap_or(available[0])
    }
}

/// A device's physical queue (spec 2026-12-02-async-queues §4.1): 0 is the main queue, and
/// each extra queue that exists gets its own index. Fence values and lifetime stamps are per
/// physical queue.
pub type QueueIndex = usize;

/// A GPU wait a submission makes before it runs: for value `.1` of physical queue `.0`'s
/// timeline (spec 2026-12-02-async-queues §4.2). The core never passes one of the submission's
/// own queue, nor one already known complete.
pub type Wait = (QueueIndex, u64);

/// One of a device's extra queues, as the backend created it (spec 2026-12-02-async-queues
/// §4.1, §4.3). A kind without one aliases the main queue.
pub trait QueueImpl: Send + Sync {
    /// The queue's physical index: an extra queue that exists has its own, or shares another
    /// extra queue's (Vulkan copy on the compute queue). Never 0 (that is main's).
    fn index(&self) -> QueueIndex;
    /// Every resource a list on this queue touches is in COMMON once the list completes (D3D12
    /// COPY queues): the core then records `State::COMMON` for them at commit.
    fn decays_to_common(&self) -> bool {
        false
    }
}

/// What a first use on another queue needs, besides the waits of its accesses (spec
/// 2026-12-02-async-queues §4.3, `DeviceImpl::cross_queue`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CrossQueue {
    /// Nothing more: a read waits for the last write only.
    Same,
    /// The use waits like a write: for the last write and every reader on other queues.
    Differs,
    /// The receiving queue's lists cannot take the resource from its state: the core first
    /// submits a transition list on the main queue (`CommandListImpl::settle` of the
    /// subresources), which the use then waits for.
    Transition,
}

/// One adapter to open, instead of every one ([`BackendOptions::adapter`], [`crate::Device::open`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterSelector {
    /// The adapter of this LUID ([`crate::DeviceInfo::luid`]): DXGI's `AdapterLuid`, Vulkan's
    /// `deviceLUID`, Metal's `registryID` (little-endian).
    Luid([u8; 8]),
    /// The adapter at this position of the API's own enumeration (`EnumAdapters1`,
    /// `vkEnumeratePhysicalDevices`, `MTLCopyAllDevices`): `discover`'s order
    /// where every adapter qualifies.
    Index(u32),
}

/// Global backend switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct BackendOptions {
    /// Enable validation layers / debug messages.
    pub debug: bool,
    /// Record breadcrumbs for device-lost reports (spec §6). Off by default;
    /// `COMPUSHADY_BREADCRUMBS=1` also enables it. On D3D12 it turns DRED on for the process,
    /// for devices whose logical device opens afterwards. D3D12 devices are singletons per
    /// adapter: while another device on the same adapter is alive in the process, a new one is
    /// that device, without DRED.
    pub breadcrumbs: bool,
    /// Open the hardware video queues with the device, for
    /// [`crate::Device::create_video_encoder`] and [`crate::Device::create_video_decoder`]
    /// (Vulkan only: D3D12 makes a queue with each encoder and decoder). Off by default; `COMPUSHADY_VIDEO=1`
    /// also enables it. Off because the NVIDIA driver (595) can deadlock when several devices
    /// with a video encode queue work at once in one process.
    pub video: bool,
    /// Keep what the driver compiles for each pipeline on disk between runs: a
    /// `VkPipelineCache` on Vulkan, an `ID3D12PipelineLibrary` on D3D12 (compute and graphics
    /// pipelines; ray tracing pipelines are state objects, which it cannot hold). Metal and
    /// WebGPU devices ignore it. The file is read when the device opens and written when it is
    /// dropped, or by [`crate::Device::save_pipeline_cache`], in `pipelines/` of the shader
    /// cache's directory ([`crate::shaders::cache`]): nothing is kept while that cache is off. One file per adapter, device and driver
    /// version; a file the driver does not take is ignored and replaced. Off by default;
    /// `COMPUSHADY_PIPELINE_CACHE=1` also enables it.
    pub pipeline_cache: bool,
    /// Open this adapter only (`None`: every adapter). The others are not touched: D3D12 looks
    /// the adapter up (`EnumAdapterByLuid`) without probing the rest, Vulkan picks the physical
    /// device before anything else is asked of it, Metal matches the `registryID`. WebGPU has one adapter and ignores it.
    pub adapter: Option<AdapterSelector>,
}

pub trait DeviceImpl: Send + Sync {
    /// The browser's `GPUDevice` (WebGPU only).
    #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
    fn js_device(&self) -> Option<wasm_bindgen::JsValue> {
        None
    }
    /// A `GPUTexture` of `js_device` that stays its owner's (WebGPU only).
    #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
    fn adopt_js_texture(&self, _texture: &wasm_bindgen::JsValue) -> crate::Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported("adopting a GPUTexture on this backend".into()))
    }
    fn backend(&self) -> BackendKind;
    fn info(&self) -> &DeviceInfo;
    fn capabilities(&self) -> Capabilities;
    /// D3D12 `Int64ShaderOps`: DXIL flagged INT64_OPS is refused without it. Other backends
    /// take no DXIL.
    fn int64_ops(&self) -> bool {
        false
    }
    fn limits(&self) -> crate::Limits;
    fn shader_binary_type(&self) -> ShaderBinaryType;
    /// The API orders the uses of a resource itself, on its one queue: lists are submitted with
    /// no fix-ups, none being worked out.
    fn tracks_hazards(&self) -> bool {
        false
    }
    /// What the device can do with `format` (spec §5).
    fn format_caps(&self, format: Format) -> FormatCaps;
    /// The sample counts above 1 a 2D target of `format` can have, as a mask of the counts
    /// themselves (2 | 4 | 8). Asked only for formats that are render or depth targets.
    fn sample_counts(&self, _format: Format) -> u32 {
        0
    }
    /// A multisampled texture of `format` (a colour format, not an integer one) resolves into
    /// an ordinary one (`Op::Resolve`).
    fn can_resolve(&self, _format: Format) -> bool {
        false
    }
    /// A pass resolves its colour targets' samples itself (`ColorTargetImpl::resolve`).
    /// Otherwise the core stores those targets and records `Op::Resolve` after the pass.
    fn resolves_in_pass(&self) -> bool {
        false
    }
    /// A pass resolves an integer colour target by taking each pixel's sample zero
    /// (`ColorTargetImpl::resolve` on a `*_UINT`/`*_SINT` target).
    fn resolves_integer_in_pass(&self) -> bool {
        false
    }
    /// A pass resolves its depth target to each pixel's sample zero (`DepthTargetImpl::resolve`).
    fn resolves_depth_in_pass(&self) -> bool {
        false
    }
    /// Transient textures (`TextureDesc::transient`) get no memory of their own
    /// (`ResourceImpl::memoryless`).
    fn memoryless_targets(&self) -> bool {
        false
    }
    /// The device places its samples at the standard locations (Vulkan's
    /// `standardSampleLocations`; D3D12's and Metal's standard patterns).
    fn standard_sample_locations(&self) -> bool {
        false
    }
    fn create_heap(&self, heap_type: HeapType, size: u64) -> Result<Arc<dyn HeapImpl>>;
    /// Refuse a plane copy the backend cannot do (WebGPU: the depth plane of D32S8 into a
    /// texture; Metal: a depth or stencil plane between textures). `into_texture`: the plane is
    /// the copy's destination. `texture_to_texture`: both sides of the copy are textures.
    fn check_plane_copy(&self, _format: Format, _plane: Plane, _into_texture: bool, _texture_to_texture: bool) -> Result<()> {
        Ok(())
    }
    /// Buffer offsets of buffer-texture copies must be multiples of this (D3D12's footprint
    /// placement: 512). The core refuses the rest as unsupported.
    fn buffer_copy_offset_alignment(&self) -> u64 {
        1
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>>;
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>>;
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>>;
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>>;
    fn create_rasterizer(&self, _vs: &ShaderBlob, _ps: &ShaderBlob, _desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Err(crate::Error::Unsupported(format!("graphics pipelines (Rasterizer) on the {} backend", self.backend().name())))
    }
    /// Mesh pipeline limits, `None` without mesh shaders.
    fn mesh_shader_limits(&self) -> Option<crate::MeshShaderLimits> {
        None
    }
    /// What fragment density maps can do, `None` without them.
    fn density_map_limits(&self) -> Option<crate::DensityMapLimits> {
        None
    }
    /// A density map of `width` x `height` texels (the core checked the capability): an
    /// `R8G8_UNORM` 2D texture a pass takes as `RenderPassImpl::density_map`.
    fn create_density_map(&self, _width: u32, _height: u32, _slices: u32) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("fragment density maps on the {} backend", self.backend().name())))
    }
    /// What variable rate shading can do, `None` without it.
    fn shading_rate_limits(&self) -> Option<crate::ShadingRateLimits> {
        None
    }
    /// A shading rate image of `width` x `height` tiles (the core checked
    /// `ShadingRateLimits::image` and the size): an `R8_UINT` 2D texture the backend can bind
    /// as a pass's `RenderPassImpl::shading_rate`, written like any other texture.
    fn create_shading_rate_image(&self, _width: u32, _height: u32) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("shading rate images on the {} backend", self.backend().name())))
    }
    /// A graphics pipeline from an optional amplification (task) shader, a mesh shader and a pixel shader.
    fn create_mesh_rasterizer(
        &self,
        _amplification: Option<&ShaderBlob>,
        _ms: &ShaderBlob,
        _ps: &ShaderBlob,
        _desc: &RasterizerDescImpl<'_>,
    ) -> Result<Arc<dyn RasterizerImpl>> {
        Err(crate::Error::Unsupported(format!("mesh shaders on the {} backend", self.backend().name())))
    }
    /// A tessellation pipeline (the core checked the capability; `desc.state` has the control
    /// points of a patch).
    fn create_tessellation_rasterizer(&self, _vs: &ShaderBlob, _hull: &ShaderBlob, _domain: &ShaderBlob, _ps: &ShaderBlob, _desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Err(crate::Error::Unsupported(format!("tessellation on the {} backend", self.backend().name())))
    }
    fn debug_messages(&self) -> Vec<String> {
        Vec::new()
    }
    fn create_descriptor_heap(&self, _resources: u32, _samplers: u32) -> Result<Arc<dyn DescriptorHeapImpl>> {
        Err(crate::Error::Unsupported(format!("descriptor heaps on the {} backend", self.backend().name())))
    }
    fn create_raytracer(&self, _library: &ShaderBlob, _desc: &RayTracerDescImpl<'_>) -> Result<Arc<dyn RayTracerImpl>> {
        Err(crate::Error::Unsupported(format!("ray tracing pipelines on the {} backend", self.backend().name())))
    }
    fn create_blas(&self, _desc: &crate::BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("ray tracing on the {} backend", self.backend().name())))
    }
    /// Compacted copies of `blases` (built with `AccelFlags::compact`, on an idle device), done
    /// when it returns.
    fn compact_blases(&self, _blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        Err(crate::Error::Unsupported(format!("ray tracing on the {} backend", self.backend().name())))
    }
    /// Release the build scratch no running list uses: its bytes.
    fn trim_scratch(&self) -> Result<u64> {
        Ok(0)
    }
    /// Write the driver's pipeline cache (`BackendOptions::pipeline_cache`) to its file now,
    /// where it holds more than the file does. Whether it wrote one.
    fn save_pipeline_cache(&self) -> bool {
        false
    }
    /// An unbuilt opacity micromap with room for `usage` (`Op::BuildMicromap` builds it).
    fn create_micromap(&self, _usage: &[crate::MicromapUsage]) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("opacity micromaps on the {} backend", self.backend().name())))
    }
    /// `create_blas` with one optional micromap per geometry (triangles only, checked), linked
    /// by every build of the BLAS. The core keeps the micromaps and index buffers alive.
    fn create_blas_with_micromaps(&self, _desc: &crate::BlasDesc<'_>, _micromaps: &[Option<BlasMicromapImpl<'_>>]) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("opacity micromaps on the {} backend", self.backend().name())))
    }
    fn cluster_limits(&self) -> Option<crate::ClusterLimits> {
        None
    }
    /// Cluster slots (checked), none built, with the address of slot 0 and the bytes of one.
    fn create_clusters(&self, _desc: &crate::ClustersDesc) -> Result<(Arc<dyn ResourceImpl>, u64, u64)> {
        Err(crate::Error::Unsupported(format!("cluster acceleration structures on the {} backend", self.backend().name())))
    }
    /// An unbuilt BLAS of at most `max` clusters of the set `clusters`, which it keeps alive.
    fn create_cluster_blas(&self, _clusters: &Arc<dyn ResourceImpl>, _max: u32) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("cluster acceleration structures on the {} backend", self.backend().name())))
    }
    fn create_tlas(&self, _desc: &crate::TlasDesc) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("ray tracing on the {} backend", self.backend().name())))
    }
    /// Room for `max` TLAS instances in the native layout, read by `Op::BuildTlasFrom` when the
    /// GPU runs the build (Metal encodes the build when it is recorded: `encodes_at_record`).
    fn create_tlas_instances(&self, _max: u32) -> Result<Arc<dyn TlasInstancesImpl>> {
        Err(crate::Error::Unsupported(format!("ray tracing on the {} backend", self.backend().name())))
    }
    /// # Safety
    /// The handles must be valid and outlive the swapchain.
    unsafe fn create_swapchain(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        _window: raw_window_handle::RawWindowHandle,
        _desc: &SwapchainDesc,
    ) -> Result<Arc<dyn SwapchainImpl>> {
        Err(crate::Error::Unsupported(format!("swapchains on the {} backend", self.backend().name())))
    }
    /// The (format, colour space) pairs a swapchain on this window can be asked for.
    ///
    /// # Safety
    /// The handles must be valid.
    unsafe fn surface_formats(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
        Err(crate::Error::Unsupported(format!("swapchains on the {} backend", self.backend().name())))
    }
    /// The present modes a swapchain on this window can be asked for (`Vsync` among them).
    ///
    /// # Safety
    /// The handles must be valid.
    unsafe fn surface_present_modes(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<PresentMode>> {
        Err(crate::Error::Unsupported(format!("swapchains on the {} backend", self.backend().name())))
    }
    /// A hardware video encoder (the core checks the size).
    fn create_video_encoder(&self, desc: &crate::VideoEncoderDesc) -> Result<Arc<dyn VideoEncoderImpl>> {
        let _ = desc;
        Err(crate::Error::Unsupported(format!("video encoding on the {} backend", self.backend().name())))
    }
    /// A hardware video decoder (the core checks the size and the number of references).
    fn create_video_decoder(&self, desc: &crate::VideoDecoderDesc) -> Result<Arc<dyn VideoDecoderImpl>> {
        let _ = desc;
        Err(crate::Error::Unsupported(format!("video decoding on the {} backend", self.backend().name())))
    }
    /// Hold physical queue `q` until the result drops: the submits of a recorded list's body
    /// and its settle tail run inside it (spec 2026-12-08-native-adopt, ruling R3), so the
    /// other copy cannot submit between them. Only those two submits, on `q`, may run inside:
    /// no other queue's submission (the transition list goes before), and no device-lost
    /// report (`Lost::observe` runs after). `None`: nothing to hold (WebGPU).
    fn hold_queue(&self, q: QueueIndex) -> Option<Box<dyn QueueHold + '_>> {
        let _ = q;
        None
    }
    /// This device as another copy of the crate adopts it (spec §3.1).
    fn export_native(&self) -> Result<crate::NativeDevice> {
        Err(crate::Error::Unsupported(format!("native device export on the {} backend", self.backend().name())))
    }
    /// A buffer of the device this one was adopted from, or that adopted this one.
    /// Safety: `native` names a live buffer of this VkDevice/ID3D12Device/MTLDevice of `desc`.
    unsafe fn adopt_buffer(&self, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (native, desc);
        Err(crate::Error::Unsupported(format!("native buffer adoption on the {} backend", self.backend().name())))
    }
    /// As `adopt_buffer`, for a texture of `desc`, resting in COMMON/GENERAL.
    unsafe fn adopt_texture(&self, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (native, desc);
        Err(crate::Error::Unsupported(format!("native texture adoption on the {} backend", self.backend().name())))
    }
    /// A density map someone else owns (`Device::adopt_density_map`; the core checked the
    /// capability and the state). Safety: `native` names a live image of this device.
    unsafe fn adopt_density_map(&self, native: &crate::NativeResource, width: u32, height: u32, slices: u32) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (native, width, height, slices);
        Err(crate::Error::Unsupported(format!("fragment density maps on the {} backend", self.backend().name())))
    }
    /// A BLAS (`tlas: None`) or a TLAS of room for `tlas` instances of the device this one was
    /// adopted from, or that adopted this one: traced and referenced, never built here.
    /// Safety: `native` names a live acceleration structure of this device.
    unsafe fn adopt_accel(&self, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (native, tlas);
        Err(crate::Error::Unsupported(format!("native acceleration structure adoption on the {} backend", self.backend().name())))
    }
    /// A buffer over memory exported with `ResourceImpl::export_shared` (any device or API).
    /// Safety: `shared` is an open handle of memory holding a buffer of `desc`.
    unsafe fn import_buffer(&self, shared: &crate::SharedMemory, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (shared, desc);
        Err(crate::Error::Unsupported(format!("shared memory import on the {} backend", self.backend().name())))
    }
    /// As `import_buffer`, for a texture of `desc`. Where `needs_texture_init`, the core records
    /// `Op::InitTexture` on it next, which must keep the contents.
    unsafe fn import_texture(&self, shared: &crate::SharedMemory, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (shared, desc);
        Err(crate::Error::Unsupported(format!("shared memory import on the {} backend", self.backend().name())))
    }
    /// The bytes and alignment of the system memory a cross-device buffer of `desc` needs here
    /// (the core checked `Capabilities::cross_device_buffers`).
    fn host_buffer_layout(&self, desc: &BufferDesc) -> Result<(u64, u64)> {
        let _ = desc;
        Err(crate::Error::Unsupported(format!("cross-device buffers on the {} backend", self.backend().name())))
    }
    /// A buffer of `desc` over `block`, which satisfies `host_buffer_layout` and which the
    /// resource keeps alive.
    fn create_host_buffer(&self, block: &Arc<crate::cross_device::HostBlock>, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (block, desc);
        Err(crate::Error::Unsupported(format!("cross-device buffers on the {} backend", self.backend().name())))
    }
    /// A timeline fence of this device that can be exported (`TimelineImpl::export_shared`),
    /// at `initial`.
    fn create_shared_fence(&self, initial: u64) -> Result<Arc<dyn TimelineImpl>> {
        let _ = initial;
        Err(crate::Error::Unsupported(format!("shared fences on the {} backend", self.backend().name())))
    }
    /// A timeline fence over the one `shared` names (another device or API). The core checked
    /// the version.
    /// Safety: `shared` is an open handle of a fence of this physical device.
    unsafe fn import_fence(&self, shared: &crate::SharedFence) -> Result<Arc<dyn TimelineImpl>> {
        let _ = shared;
        Err(crate::Error::Unsupported(format!("shared fences on the {} backend", self.backend().name())))
    }
    /// Make the later work of queue `q` wait on the GPU until `fence` (of this device) reaches
    /// `value`.
    fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let _ = (q, fence, value);
        Err(crate::Error::Unsupported(format!("shared fences on the {} backend", self.backend().name())))
    }
    /// Set `fence` (of this device) to `value` on the GPU once the work submitted so far to
    /// queue `q` is done.
    fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let _ = (q, fence, value);
        Err(crate::Error::Unsupported(format!("shared fences on the {} backend", self.backend().name())))
    }
    /// Make the later work of queue `q` wait on the GPU for `fence`, of another device and maybe
    /// another backend. Never blocks; a lost source device releases the queue.
    fn queue_wait_foreign(&self, q: QueueIndex, fence: &dyn FenceImpl) -> Result<()> {
        let _ = (q, fence);
        Err(crate::Error::Unsupported(format!("waiting for another device's fence on the {} backend", self.backend().name())))
    }
    /// A command list recording work to submit as one unit (`desc.reusable`: from
    /// `Device::create_reusable_command_list`, so `CommandListImpl::finish` may follow).
    fn create_command_list(&self, desc: &CommandListImplDesc) -> Result<Box<dyn CommandListImpl>>;
    /// `count` timestamp slots (the core checks `count > 0` and `Capabilities::timestamps`).
    fn create_timestamps(&self, _count: u32) -> Result<Arc<dyn TimestampsImpl>> {
        Err(crate::Error::Unsupported(format!("timestamps on the {} backend", self.backend().name())))
    }
    /// `count` queries of `kind` (the core checks `count > 0` and the capability).
    fn create_queries(&self, kind: crate::QueryKind, _count: u32) -> Result<Arc<dyn QueriesImpl>> {
        Err(crate::Error::Unsupported(format!("{kind:?} queries on the {} backend", self.backend().name())))
    }
    /// `resolve_timestamps` writes its destination only after the list's work (Metal): the core
    /// refuses the destination later in the same list.
    fn resolves_at_submit(&self) -> bool {
        false
    }
    /// Nanoseconds per timestamp tick (0 without timestamps).
    fn timestamp_period_ns(&self) -> f64 {
        0.0
    }
    /// Nanoseconds per tick of timestamps written on physical queue `queue` (spec
    /// 2026-12-02-async-queues §5); 0.0 where its lists cannot write timestamps. The core asks
    /// it only for an extra queue that exists.
    fn queue_timestamp_period_ns(&self, _queue: QueueIndex) -> f64 {
        self.timestamp_period_ns()
    }
    /// New textures need GPU work (an `Op::InitTexture` in a command list) before first use.
    fn needs_texture_init(&self) -> bool {
        false
    }
    /// Indirect draws can take their draw count from a GPU buffer (`DrawIndirect::count`).
    fn draw_indirect_count(&self) -> bool {
        false
    }
    /// How the backend reads `dispatch_rays_indirect`'s argument buffer, for the tracker (spec
    /// 2026-12-02 §5): fetched as indirect arguments (Vulkan, the default), copied (D3D12), or
    /// read by a shader (Metal).
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages) {
        (crate::tracker::Access::Indirect, crate::tracker::Stages::INDIRECT)
    }
    /// How render passes are recorded (tests): Vulkan "dynamic-rendering" or "render-pass",
    /// "native" elsewhere.
    fn render_path(&self) -> &'static str {
        "native"
    }
    /// The same adapter as a new device that records render passes with render pass objects and
    /// framebuffers (tests: Vulkan only).
    fn render_pass_fallback(&self) -> Option<Arc<dyn DeviceImpl>> {
        None
    }
    /// Framebuffers in the render pass cache (tests: Vulkan only).
    fn framebuffer_count(&self) -> usize {
        0
    }
    /// A Vulkan portability implementation (VK_KHR_portability_subset, as MoltenVK) (tests;
    /// false elsewhere).
    fn portability(&self) -> bool {
        false
    }
    /// Vulkan synchronization validation is on (debug devices; tests: false elsewhere).
    fn sync_validation(&self) -> bool {
        false
    }
    /// Fill 4 bytes of buffer `r` on the main and on the compute queue, submitted with nothing
    /// ordering them, and wait for both (tests, Vulkan with a separate compute queue only): a
    /// cross-queue hazard for synchronization validation.
    fn debug_cross_queue_hazard(&self, _r: &dyn ResourceImpl) -> Result<()> {
        Err(crate::Error::Unsupported(format!("debug_cross_queue_hazard on the {} backend", self.backend().name())))
    }
    /// Why the device is lost, if a cheap query can tell (readbacks ask it): D3D12's removed
    /// reason, a failing Vulkan timeline query, WebGPU's lost promise.
    fn lost_reason(&self) -> Option<String> {
        None
    }
    /// The reason to keep for a loss a failed call reported as `reason`: the device's own where
    /// the call's says less (D3D12). Called at the first detection of a loss, while it is being
    /// set: it must not call into the core.
    fn specific_lost_reason(&self, reason: String) -> String {
        reason
    }
    /// Read the backend's breadcrumbs and fault information (called at the first detection of a
    /// loss, with breadcrumbs on, and by `Device::debug_breadcrumb_report`). It runs while the
    /// loss is being set: it must not call into the core.
    fn lost_info(&self) -> LostInfo {
        LostInfo::default()
    }
    /// Which breadcrumbs the device records: "dred", "amd-buffer-marker", "nv-checkpoints",
    /// "metal-encoder-status" or "none" (tests).
    fn breadcrumb_kind(&self) -> &'static str {
        "none"
    }
    /// The fence value physical queue `queue` has completed (spec 2026-12-02-async-queues
    /// §4.1), for "known complete". Backends without fence values (WebGPU) return 0: their
    /// fences have no `point`.
    fn completed(&self, _queue: QueueIndex) -> u64 {
        0
    }
    /// The extra queue of `kind` (never asked for `QueueKind::Main`). `None`, the default: the
    /// kind aliases the main queue (physical index 0), whose lists and fences it uses.
    fn queue(&self, _kind: crate::QueueKind) -> Option<Arc<dyn QueueImpl>> {
        None
    }
    /// Name physical queue `queue` in the backend (no-op where the API has no setter).
    fn set_queue_label(&self, _queue: QueueIndex, _label: &str) {}
    /// The name the backend stored for physical queue `queue`, where the API can read it back
    /// (tests; `None` elsewhere).
    fn debug_queue_label(&self, _queue: QueueIndex) -> Option<String> {
        None
    }
    /// A first use of `sub` of `resource` on physical queue `to` by `list` (the receiving list,
    /// as `Any`: `CommandListImpl::as_any` of a one-shot list, `RecordedImpl::as_any` of a
    /// recorded list's body; it says which explicit transitions it records), after
    /// the device state `before` that a list on queue `from` left (spec 2026-12-02-async-queues
    /// §4.3). The core asks it when `from` is another queue, and for a read when another queue
    /// read the resource since the last write and is not known to be done.
    #[allow(clippy::too_many_arguments, private_interfaces)]
    fn cross_queue(
        &self,
        _list: Option<&dyn Any>,
        _resource: &dyn ResourceImpl,
        _sub: crate::tracker::Sub,
        _before: crate::tracker::State,
        _from: QueueIndex,
        _after: crate::tracker::State,
        _to: QueueIndex,
    ) -> CrossQueue {
        CrossQueue::Same
    }
}

/// What a backend can tell about a loss, with breadcrumbs (spec §6.2).
#[derive(Debug, Default, Clone)]
pub struct LostInfo {
    /// The id ([`CommandListImpl::set_list_id`]) of the list the backend knows failed (Metal's
    /// failed command buffer, Vulkan's earliest submitted list short of its AMD end marker).
    pub list: Option<u64>,
    /// Per physical queue, the id of the earliest list the backend knows did not finish
    /// (Vulkan's AMD end markers): each queue's candidate (spec 2026-12-02-async-queues §7).
    pub unfinished: Vec<u64>,
    /// The backend read the groups itself (D3D12 DRED): list label, open groups, last completed.
    pub groups: Option<(String, Vec<String>, Option<String>)>,
    /// Group event numbers the GPU reached: the stack is read at the one belonging to the
    /// faulting list (Vulkan markers, Metal's faulted encoder).
    pub open_at: Vec<u32>,
    /// Group event numbers known completed (the same as `open_at` on Vulkan).
    pub completed_at: Vec<u32>,
    /// A faulting GPU virtual address.
    pub fault_address: Option<u64>,
    /// Names of resources at or near `fault_address`.
    pub fault_resources: Vec<String>,
    /// Backend-specific text for `DeviceLostReport::details`.
    pub details: String,
}

/// A frozen set of bindings of one pipeline (a descriptor set / table / argument list version).
pub type RecordedBindings = Arc<dyn Any + Send + Sync>;

/// One command of a command list; borrows everything it refers to.
///
/// `offsets` of the pipeline operations: the byte offset of each dynamic constant buffer of the
/// pipeline (`ComputeDescImpl::dynamic_cbv`), one per dynamic slot, for this operation only;
/// empty for a pipeline without them. Backends without `Capabilities::dynamic_constant_buffers`
/// never get any.
pub enum Op<'a> {
    Dispatch { pipeline: &'a Arc<dyn ComputeImpl>, bindings: &'a RecordedBindings, offsets: &'a [u32], groups: [u32; 3], push: &'a [u8] },
    DispatchIndirect { pipeline: &'a Arc<dyn ComputeImpl>, bindings: &'a RecordedBindings, offsets: &'a [u32], args: &'a dyn ResourceImpl, offset: u64, push: &'a [u8] },
    DispatchRays { pipeline: &'a Arc<dyn RayTracerImpl>, bindings: &'a RecordedBindings, offsets: &'a [u32], size: [u32; 3], push: &'a [u8] },
    /// `DispatchRays` with width, height and depth read (3 x u32) from `args` at `offset` when the
    /// GPU runs it (spec 2026-12-02-dispatch-rays-indirect-design §4).
    DispatchRaysIndirect { pipeline: &'a Arc<dyn RayTracerImpl>, bindings: &'a RecordedBindings, offsets: &'a [u32], args: &'a dyn ResourceImpl, offset: u64, push: &'a [u8] },
    Draw { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, offsets: &'a [u32], vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &'a [u8] },
    DrawIndirect {
        pipeline: &'a Arc<dyn RasterizerImpl>,
        bindings: &'a RecordedBindings,
        offsets: &'a [u32],
        args: &'a dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&'a dyn ResourceImpl, u64)>,
        push: &'a [u8],
    },
    DispatchMesh { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, offsets: &'a [u32], groups: [u32; 3], push: &'a [u8] },
    DispatchMeshIndirect {
        pipeline: &'a Arc<dyn RasterizerImpl>,
        bindings: &'a RecordedBindings,
        offsets: &'a [u32],
        args: &'a dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&'a dyn ResourceImpl, u64)>,
        push: &'a [u8],
    },
    Clear { pipeline: &'a Arc<dyn RasterizerImpl>, color: [f32; 4], depth: f32 },
    Copy { src: &'a dyn ResourceImpl, dst: &'a dyn ResourceImpl, copy: &'a ResolvedCopy },
    /// Resolve multisampled colour texture `src` into `dst`: same format and size, one sample,
    /// one mip, one slice, a format `DeviceImpl::can_resolve` accepts (validated by the core).
    /// Main lists only. The tracker has `src` as a copy source and `dst` as a copy destination.
    Resolve { src: &'a dyn ResourceImpl, dst: &'a dyn ResourceImpl },
    /// `mode` Update refits in place: the structure is the source and the destination.
    BuildTlas { tlas: &'a dyn ResourceImpl, instances: &'a [TlasInstanceImpl<'a>], mode: crate::BuildMode },
    /// A build of all of `instances`' room (the unused entries are inactive) from its native
    /// buffer, as it is when the GPU runs the build. The core keeps `instances` alive, holds the
    /// BLASes they reference and hands them to the TLAS (`ResourceImpl::hold_blases`) at submit.
    BuildTlasFrom { tlas: &'a dyn ResourceImpl, instances: &'a dyn TlasInstancesImpl, mode: crate::BuildMode },
    /// When the GPU runs it, copy `count` row-major 3x4 transforms (48 bytes each, tightly
    /// packed) from `src` at `offset` into instances `first..first + count` of `instances`,
    /// leaving the rest of each instance as it is (spec 2026-12-03-gpu-tlas-transforms §5). The
    /// core checked the range, fences it when the backend reads instances at execution, and
    /// keeps `instances` alive.
    WriteTlasTransforms { instances: &'a dyn TlasInstancesImpl, src: &'a dyn ResourceImpl, offset: u64, first: u32, count: u32 },
    BuildBlas { blas: &'a dyn ResourceImpl, geometry: &'a [BlasGeometryImpl<'a>], mode: crate::BuildMode },
    /// Build `micromap` from its usage's triangle records (8 bytes each) at `triangles` +
    /// `triangles_offset` and the opacity data they point into at `data` + `data_offset` (both
    /// offsets multiples of 256, checked). The backend orders it after all earlier work and all
    /// later work after it.
    BuildMicromap { micromap: &'a dyn ResourceImpl, data: &'a dyn ResourceImpl, data_offset: u64, triangles: &'a dyn ResourceImpl, triangles_offset: u64 },
    /// Build `list` into slots `first..` of `clusters` (ranges and limits checked).
    BuildClusters { clusters: &'a dyn ResourceImpl, first: u32, input: ClusterInputImpl<'a>, list: &'a [crate::Cluster] },
    /// Build `blas` (`DeviceImpl::create_cluster_blas`) from `refs`.
    BuildClusterBlas { blas: &'a dyn ResourceImpl, refs: ClusterRefsImpl<'a> },
    InitTexture { texture: &'a dyn ResourceImpl },
    /// Opens a pass: the backend sets the viewport and scissor to the whole target, the blend
    /// constant to [0; 4] and the shading rate to 1x1 (or to the pass's image). Until `EndRender`, Draw/DrawIndirect/DispatchMesh*/DrawIndexed*
    /// draw into this pass (not into the pipeline's baked targets, and with no pass of their own).
    /// The core emits every barrier of the pass before it: none is recorded until `EndRender`.
    BeginRender { pass: &'a RenderPassImpl<'a> },
    EndRender,
    SetViewport(Viewport),
    SetScissor(Rect),
    SetBlendConstant([f32; 4]),
    /// Before `BeginRender`: query `index` will be begun in the pass (Vulkan resets it here,
    /// which it cannot do inside a pass).
    ResetQuery { queries: &'a dyn QueriesImpl, index: u32 },
    /// Inside a pass: start and stop counting into query `index` (the core checked the index,
    /// and that one query of a kind is open at a time). In a pass of several views the query
    /// takes `views` indices from `index`, all reset before the pass, whose results add up to
    /// the count: where the API writes the first one only, `EndQuery` leaves 0 in the others.
    BeginQuery { queries: &'a dyn QueriesImpl, index: u32 },
    EndQuery { queries: &'a dyn QueriesImpl, index: u32, views: u32 },
    /// Outside a pass: the results of `count` written queries from `first` into `dst` at
    /// `offset`, `QueryKind::result_size` bytes each.
    ResolveQueries { queries: &'a dyn QueriesImpl, first: u32, count: u32, dst: &'a dyn ResourceImpl, offset: u64 },
    /// The range of the depth bounds test of the following draws (the core checked the
    /// capability and that 0 <= min <= max <= 1); every pass opens at 0..=1.
    SetDepthBounds(f32, f32),
    /// The shading rate of the following draws of this pass (the core checked that the device
    /// supports the rate, and that the pass has no shading rate image).
    SetShadingRate(crate::ShadingRate),
    /// The index buffer of the following indexed draws of this pass.
    SetIndexBuffer { buffer: &'a dyn ResourceImpl, offset: u64, format: IndexFormat },
    /// Only on backends with `Capabilities::vertex_buffers`.
    SetVertexBuffer { slot: u32, buffer: &'a dyn ResourceImpl, offset: u64 },
    DrawIndexed {
        pipeline: &'a Arc<dyn RasterizerImpl>,
        bindings: &'a RecordedBindings,
        offsets: &'a [u32],
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
        push: &'a [u8],
    },
    DrawIndexedIndirect {
        pipeline: &'a Arc<dyn RasterizerImpl>,
        bindings: &'a RecordedBindings,
        offsets: &'a [u32],
        args: &'a dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&'a dyn ResourceImpl, u64)>,
        push: &'a [u8],
    },
}

/// A colour target of a render pass: the texture or mip view drawn into.
pub struct ColorTargetImpl<'a> {
    pub view: &'a Arc<dyn ResourceImpl>,
    pub load: Load<[f32; 4]>,
    pub store: bool,
    /// Resolve the samples into this texture as the pass ends (only on a backend whose
    /// `resolves_in_pass` is true; the core validated it as a resolve destination).
    pub resolve: Option<&'a Arc<dyn ResourceImpl>>,
}

/// The depth target of a render pass.
pub struct DepthTargetImpl<'a> {
    pub view: &'a Arc<dyn ResourceImpl>,
    pub load: Load<f32>,
    pub store: bool,
    /// The stencil plane's load (always stored); `DontCare` for depth-only formats.
    pub stencil: Load<u8>,
    /// Resolve the depth's sample zero into this texture as the pass ends (only on a backend
    /// whose `resolves_depth_in_pass` is true; the core validated it).
    pub resolve: Option<&'a Arc<dyn ResourceImpl>>,
}

/// A render pass as `Op::BeginRender` opens it (validated by the core: same-size 2D targets,
/// at most 8 colour targets, a depth format for `depth`).
pub struct RenderPassImpl<'a> {
    pub color: &'a [ColorTargetImpl<'a>],
    pub depth: Option<DepthTargetImpl<'a>>,
    pub width: u32,
    pub height: u32,
    /// Samples per pixel of every target (1: no multisampling).
    pub samples: u32,
    /// The views of the pass (above 1: multiview): every target is a 2D array, or a view of
    /// that many slices of one, and view `i` of a draw goes to slice `i`. The core sends at
    /// most `Capabilities::max_views`.
    pub views: u32,
    /// The shading rate image of the whole pass (from `DeviceImpl::create_shading_rate_image`,
    /// of the size of the pass's targets in tiles): each draw is shaded at its tile's rate.
    /// The core sends none to a backend without `Capabilities::shading_rate_image`.
    pub shading_rate: Option<&'a Arc<dyn ResourceImpl>>,
    /// The density map of the whole pass (from `DeviceImpl::create_density_map`): every
    /// pipeline drawn in it has `RasterState::density_map`. None to a backend without
    /// `Capabilities::density_map`.
    pub density_map: Option<&'a Arc<dyn ResourceImpl>>,
    /// A draw of the pass reaches resources the tracker cannot see (a heap or bindless slots):
    /// the core put a full barrier before the pass and treats everything as unknown after it.
    /// Backends that split their work around such operations split around the whole pass
    /// (D3D12). Metal needs no split: a pass's encoder always waits for the device fence when it
    /// opens (its draws are not known yet) and updates it at the end if anything in the pass
    /// touched an untracked resource, which orders the pass against every other encoder already;
    /// its bindless draws count as touching untracked resources only while this is true.
    /// False when every heap or bindless draw of the pass has a declaration
    /// (`CommandList::heap_accesses`): the core tracks the pass like any other.
    pub untracked: bool,
}

/// Barriers resolved to backend objects. `after` is the state the tracker records from now on:
/// the new use itself, or, after reads, the merge of the earlier reads and the new one.
///
/// Every backend applies each barrier as its model needs it:
/// - a hazard (`hazard()`) is a memory and execution dependency everywhere;
/// - a widening (`widens()`) makes a pending write of this list visible to a new read: stage
///   based backends (Vulkan) depend from `before.stages` to the new stages, state based ones
///   (D3D12) transition to the merged state; Metal may ignore it;
/// - anything else is a state change only: state based backends transition when the mapped
///   states differ, stage based ones need nothing.
// The tracker types stay crate-private: every backend lives in this crate, and making them
// public would only grow the public API for implementors that cannot exist outside it.
#[allow(private_interfaces)]
pub struct BarrierImpl<'a> {
    pub resource: &'a dyn ResourceImpl,
    pub sub: crate::tracker::Sub,
    pub before: crate::tracker::State,
    pub after: crate::tracker::State,
    /// The physical queue whose list left `before` (spec 2026-12-02-async-queues §4.3): the
    /// list's own queue for its in-list barriers, the device state's holder for fix-ups.
    pub holder: QueueIndex,
}

impl BarrierImpl<'_> {
    /// The second use must wait for the first (memory and execution dependency); `false` for a
    /// transition only.
    pub fn hazard(&self) -> bool {
        crate::tracker::hazard(self.before, self.after)
    }
    /// A read in new stages, or with another access, while a write of this list is visible
    /// only to the earlier reads (see `tracker::widens`).
    pub fn widens(&self) -> bool {
        crate::tracker::widens(self.before, self.after)
    }
}

pub trait CommandListImpl: Send {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()>;
    fn full_barrier(&mut self) -> Result<()>;
    fn record(&mut self, op: Op<'_>) -> Result<()>;
    /// The list needs no barriers (`barriers` and `full_barrier` do nothing), so a render pass
    /// may begin before the core knows what it uses: the pass's operations are recorded as they
    /// are made, `BeginRender` first, where other backends get them all at `end_render`, after
    /// the pass's barriers. Only for a backend without queries, shading rates and density maps,
    /// whose state comes before the pass.
    fn direct_passes(&self) -> bool {
        false
    }
    /// Prepend `fixups` (and a full barrier if `full`), end the list with the host-visibility
    /// barrier, submit after the GPU `waits` (other queues' values: none while every kind
    /// aliases the main queue).
    fn submit(self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool, waits: &[Wait]) -> Result<Arc<dyn FenceImpl>>;
    /// Close a reusable list (created with `CommandListImplDesc::reusable`) into a body that
    /// `RecordedImpl::submit` executes again at every submission. `None` (the default): the
    /// backend's lists run only once, so the core replays the list's operation log at every
    /// submission, and this list, never submitted, is dropped. Dropping an unsubmitted list
    /// gives back what it took from device pools (Metal: its scratch and timestamp samples).
    fn finish(self: Box<Self>) -> Result<Option<Box<dyn RecordedImpl>>> {
        Ok(None)
    }
    /// `finish` wants a second native copy of the list (D3D12, which cannot execute a list
    /// again while it runs: spec 2026-12-02-reusable-command-lists §5.2). The core then
    /// records the operation log again into a list of the same device and calls
    /// `finish_with_second` instead of `finish`.
    fn wants_second_copy(&self) -> bool {
        false
    }
    /// `finish`, with `second`: the same operations recorded again into another list of this
    /// backend (see `wants_second_copy`).
    fn finish_with_second(self: Box<Self>, _second: Box<dyn CommandListImpl>) -> Result<Option<Box<dyn RecordedImpl>>> {
        self.finish()
    }
    /// The next `record` of a pipeline operation on a heap or bindless pipeline has a
    /// declaration of what it reaches through the heap (`CommandList::heap_accesses`): the core
    /// tracks it (no full barriers around it), so a backend that splits its work around untracked
    /// operations (D3D12) does not split there. Called before every pipeline operation's
    /// barriers and `record`, with `false` for undeclared ones. The default ignores it.
    fn set_declared(&mut self, _declared: bool) {}
    /// The list as `Any`, where a backend needs its concrete type back (D3D12's second copy).
    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        None
    }
    /// The list as `Any`, read only (D3D12's `cross_queue` asks the receiving list which
    /// explicit transitions it records).
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
    /// Barriers emitted so far (tests only; Metal counts encoder boundaries; backends that emit none return 0).
    fn debug_barrier_count(&self) -> usize {
        0
    }
    /// Acceleration structure build calls recorded so far (tests only; Vulkan merges builds into one call, others return 0).
    fn debug_build_calls(&self) -> usize {
        0
    }
    /// Scratch bytes the list holds (tests only; 0 without acceleration structure builds).
    fn debug_scratch_bytes(&self) -> u64 {
        0
    }
    /// Return `sub` of `resource`, which a list on physical queue `holder` left in `from`, to
    /// the state of a new resource before a submission the tracker does not see (the present
    /// path) or another queue's list that cannot take it from `from` (the transition list,
    /// spec 2026-12-02-async-queues §4.3). Only state based backends whose states persist
    /// across submissions need it (D3D12: COMMON; `from` maps by `holder`'s list type).
    #[allow(private_interfaces)]
    fn settle(&mut self, _resource: &dyn ResourceImpl, _sub: crate::tracker::Sub, _from: crate::tracker::State, _holder: QueueIndex) -> Result<()> {
        Ok(())
    }
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&mut self, _label: &str) {}
    /// The core's id of this list, for `LostInfo::list` (Metal keeps it; others ignore it).
    fn set_list_id(&mut self, _id: u64) {}
    /// The name the backend's current list has, where the API can read it back (tests; `None`
    /// elsewhere).
    fn debug_native_label(&self) -> Option<String> {
        None
    }
    /// Record a deliberate validation error on `r` (tests; Vulkan only): the list is never
    /// submitted afterwards.
    fn debug_validation_error(&mut self, _r: &dyn ResourceImpl) -> Result<()> {
        Err(crate::Error::Unsupported("debug_validation_error on this backend".into()))
    }
    /// Record two writes to `r` with no barrier between them (tests; Vulkan only): a
    /// write-after-write hazard for synchronization validation. The list is never submitted
    /// afterwards.
    fn debug_sync_hazard(&mut self, _r: &dyn ResourceImpl) -> Result<()> {
        Err(crate::Error::Unsupported("debug_sync_hazard on this backend".into()))
    }
    /// Open or close a debug group, or insert a marker (no-op where the API has none). The
    /// core checks the nesting; `seq` is the event's device-wide number.
    fn debug_group(&mut self, _cmd: GroupCmd<'_>) -> Result<()> {
        Ok(())
    }
    /// Checks before `write_timestamp` that record nothing (Metal: room in its sample pool): an
    /// error leaves the list usable.
    fn prepare_timestamp(&mut self) -> Result<()> {
        Ok(())
    }
    /// Write a timestamp into slot `index` of `q` (outside a render pass; the core checks the
    /// index).
    fn write_timestamp(&mut self, _q: &dyn TimestampsImpl, _index: u32) -> Result<()> {
        Err(crate::Error::Unsupported("timestamps on this backend".into()))
    }
    /// Checks before `resolve_timestamps` of `runs` that record nothing (D3D12: a resolve of
    /// unwritten slots needs WriteBufferImmediate on the list's type): an error leaves the list
    /// usable.
    fn check_resolve(&self, _runs: &[TimestampRun]) -> Result<()> {
        Ok(())
    }
    /// Write each run's slots of `q` into buffer `dst` at the run's offset, 8 bytes per slot:
    /// the resolved ticks for written runs, zeros for the others (Q2). `dst` is in the copy
    /// destination state (on a D3D12 copy list: COMMON, promoted implicitly); the core checked
    /// the range and the buffer.
    fn resolve_timestamps(&mut self, _q: &dyn TimestampsImpl, _runs: &[TimestampRun], _dst: &dyn ResourceImpl) -> Result<()> {
        Err(crate::Error::Unsupported("timestamps on this backend".into()))
    }
    /// Metal encoders opened so far (tests); 0 elsewhere.
    fn debug_encoder_count(&self) -> usize {
        0
    }
    /// D3D12 segments (ExecuteCommandLists) holding work so far (tests); 0 elsewhere.
    fn debug_segment_count(&self) -> usize {
        0
    }
    /// The group event numbers recorded at each Metal encoder's open and close so far (tests,
    /// with breadcrumbs); empty elsewhere.
    fn debug_encoder_numbers(&self) -> Vec<(u32, u32)> {
        Vec::new()
    }
}

/// How the core wants a command list created.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandListImplDesc {
    /// The list may be closed by `CommandListImpl::finish` and submitted many times.
    pub reusable: bool,
    /// The queue kind the list is for (spec 2026-12-02-async-queues §3). A kind the backend
    /// aliases to the main queue (`DeviceImpl::queue` is `None`) gets a main list.
    pub kind: crate::QueueKind,
}

/// A finished reusable list's native body (spec 2026-12-02-reusable-command-lists §5): it
/// stays recorded, and keeps what it uses, until it is dropped.
pub trait RecordedImpl: Send + Sync {
    /// Whether the body can execute now. `false` makes the core replay the list's operation
    /// log for this submission.
    fn ready(&self) -> bool {
        true
    }
    /// Block until `ready` is true (D3D12: the older native copy's last execution completes).
    /// The core calls it without the device state lock (spec 2026-12-02-async-queues §4.9),
    /// after `ready` turned false under it, then tries again.
    fn wait_ready(&self) -> Result<()> {
        Ok(())
    }
    /// The body as `Any`, read only (D3D12's `cross_queue` asks it which explicit transitions
    /// it records).
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
    /// Execute the body again behind a fresh prefix built from `fixups` (and a full barrier
    /// when `full`), and re-ticket what the body holds with the new fence value. Called under
    /// the device state lock, after `ready` returned true under the same lock, possibly while
    /// earlier submissions of the body are in flight, after the GPU `waits` (see
    /// `CommandListImpl::submit`). It never waits for the GPU (spec 2026-12-02-async-queues §4.9).
    fn submit(&self, fixups: &[BarrierImpl<'_>], full: bool, waits: &[Wait]) -> Result<Arc<dyn FenceImpl>>;
}

/// A backend's occlusion or pipeline statistics queries.
pub trait QueriesImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

/// A backend's timestamp slots.
pub trait TimestampsImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
    /// The name the backend stored, where the API can read it back (tests; `None` elsewhere).
    fn debug_native_label(&self) -> Option<String> {
        None
    }
}

/// Slots of one resolve that are all written or all not, and where they go in the destination
/// buffer (8 bytes per slot from `offset`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimestampRun {
    pub slots: std::ops::Range<u32>,
    pub written: bool,
    pub offset: u64,
    /// Written last by a copy list (D3D12: in the set's COPY_QUEUE_TIMESTAMP heap), as seen
    /// when the resolve was recorded.
    pub copy: bool,
}

/// A debug group event for the backend (names already cut to 64 bytes).
pub enum GroupCmd<'a> {
    Push { name: &'a str, seq: u32 },
    Pop { seq: u32 },
    Marker { name: &'a str, seq: u32 },
}

/// Geometry of a bottom level acceleration structure build (buffers in GPU memory). Formats and
/// flags are the BLAS's: each backend keeps its `GeometryDesc`s from creation.
pub enum BlasGeometryImpl<'a> {
    /// `vertex_count` positions every `vertex_stride` bytes, with an optional index buffer of
    /// `index_count` entries from `index_offset` bytes.
    Triangles { vertices: &'a dyn ResourceImpl, vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<&'a dyn ResourceImpl>, index_offset: u64, index_count: u32 },
    /// `count` axis aligned boxes (6 x f32: min xyz, max xyz) for procedural primitives.
    Aabbs { aabbs: &'a dyn ResourceImpl, offset: u64, stride: u32, count: u32 },
}

/// The micromap of one BLAS geometry (`DeviceImpl::create_blas_with_micromaps`).
pub struct BlasMicromapImpl<'a> {
    pub micromap: &'a Arc<dyn ResourceImpl>,
    /// The micromap's usage: the BLAS is sized for (and its builds declare) that many
    /// triangles per subdivision level and format.
    pub usage: &'a [crate::MicromapUsage],
    pub indices: &'a dyn ResourceImpl,
    pub index_offset: u64,
    pub index_format: crate::IndexFormat,
    pub base_triangle: u32,
}

/// [`crate::ClusterInput`], checked.
pub struct ClusterInputImpl<'a> {
    pub vertices: &'a dyn ResourceImpl,
    pub vertex_offset: u64,
    pub vertex_stride: u32,
    pub indices: &'a dyn ResourceImpl,
    pub index_offset: u64,
    pub index_format: crate::ClusterIndexFormat,
}

/// [`crate::ClusterRefs`], checked.
pub enum ClusterRefsImpl<'a> {
    Slots(&'a [u32]),
    Addresses { buffer: &'a dyn ResourceImpl, offset: u64, count: u32 },
}

/// One instance of a TLAS build.
pub struct TlasInstanceImpl<'a> {
    pub blas: &'a Arc<dyn ResourceImpl>,
    /// Row-major 3x4 object-to-world transform.
    pub transform: [[f32; 4]; 3],
    /// `InstanceID()` in shaders (24 bits).
    pub id: u32,
    pub mask: u8,
    /// Hit group offset of the instance in a ray tracing pipeline's shader binding table.
    pub hit_group: u32,
    pub flags: crate::InstanceFlags,
}

/// TLAS instances in the backend's native layout (`DeviceImpl::create_tlas_instances`).
pub trait TlasInstancesImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Store `instances` (at most the room; the core checked) first, and make the rest of the
    /// room inactive. The core calls it only while no submitted build reads the instances.
    fn write(&self, instances: &[TlasInstanceImpl<'_>]) -> Result<()>;
    /// Store `instances` at `first..first + instances.len()` (inside the room; the core checked)
    /// and leave the other entries as they are. Same calling rule as `write`.
    fn write_range(&self, first: u32, instances: &[TlasInstanceImpl<'_>]) -> Result<()>;
    /// Set the transforms (row-major 3x4) of the entries at `items`' indices, in order, and
    /// leave the rest of each entry as it is. The core checked that they are written ones. Same
    /// calling rule as `write`.
    fn write_transforms(&self, items: &[(u32, [[f32; 4]; 3])]) -> Result<()>;
    /// The backend encodes builds from these instances when they are recorded (Metal), so the
    /// core pins the instances' generation and touches their BLASes then. `false`: builds read
    /// the instances when the GPU runs them (D3D12, Vulkan).
    fn encodes_at_record(&self) -> bool {
        false
    }
    /// `write_tlas_transforms` is a compute pass that reads its source and writes the instances
    /// as a shader does (Vulkan), rather than copies.
    fn writes_by_dispatch(&self) -> bool {
        false
    }
}

pub trait SwapchainImpl: Send + Sync {
    /// Current size of the swapchain images.
    fn size(&self) -> (u32, u32);
    /// Copy (or convert) `texture` at `(x, y)` of the next image and present it. The core has
    /// checked that the texture has the swapchain's format when the colour space is an HDR one.
    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()>;
    /// The format of the swapchain images.
    fn format(&self) -> Format;
    fn color_space(&self) -> ColorSpace;
    /// The mode the swapchain was created with.
    fn present_mode(&self) -> PresentMode {
        PresentMode::Vsync
    }
    fn display_info(&self) -> DisplayInfo {
        DisplayInfo::default()
    }
    /// The core has checked the values.
    fn set_hdr_metadata(&self, _metadata: &HdrMetadata) -> Result<()> {
        Err(crate::Error::Unsupported("HDR metadata on this swapchain".into()))
    }
    /// Wait for the display to catch up (`Swapchain::wait_frame`): only a swapchain created
    /// with a `frame_latency` can.
    fn wait_frame(&self, _timeout: std::time::Duration) -> Result<bool> {
        Err(crate::Error::Value("the swapchain was created without SwapchainDesc::frame_latency".into()))
    }
    /// The images no longer match the window (resized): the core lets go of the textures it
    /// holds for them before the next `acquire`, which rebuilds them once nothing else holds
    /// them either.
    fn out_of_date(&self) -> bool {
        false
    }
    /// The window's size changed to `width` x `height`: where the surface reports no size of
    /// its own (Vulkan on Wayland, Metal), the images take this one. Elsewhere the images follow the
    /// window by themselves.
    fn set_size(&self, _width: u32, _height: u32) {}
    /// The image to draw the next frame into, in the state `present_acquired` leaves images in
    /// (D3D12 PRESENT, Vulkan PRESENT_SRC_KHR; the first acquire of an image puts it there).
    /// The same `Arc` while the image lives and anyone holds it; a new `generation` when the
    /// images were rebuilt.
    fn acquire(&self) -> Result<AcquiredImage> {
        Err(crate::Error::Unsupported("drawing into the swapchain images on this backend (use Swapchain::present)".into()))
    }
    /// Present the acquired image once the work submitted so far is done.
    fn present_acquired(&self) -> Result<()> {
        Err(crate::Error::Unsupported("drawing into the swapchain images on this backend (use Swapchain::present)".into()))
    }
}

/// What `SwapchainImpl::acquire` returns.
pub struct AcquiredImage {
    pub index: u32,
    /// Changes each time the images are rebuilt.
    pub generation: u64,
    pub image: Arc<dyn ResourceImpl>,
    /// The texture the image is (format: the swapchain's).
    pub desc: crate::TextureDesc,
}

/// The error of a `SwapchainDesc` asking for a pair the surface does not list.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn unlisted_pair(format: Format, space: ColorSpace) -> crate::Error {
    crate::Error::Unsupported(format!("the surface has no {} swapchain in the {} colour space (see Device::surface_formats)", format.name().unwrap_or("such"), space.name()))
}

/// The error of a `SwapchainDesc` asking for a present mode the surface does not list.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn unlisted_mode(mode: PresentMode) -> crate::Error {
    crate::Error::Unsupported(format!("the surface has no {} present mode (see Device::surface_present_modes)", mode.name()))
}

pub trait VideoEncoderImpl: Send + Sync {
    /// Encode `picture` (an NV12 texture of the encoder's size, already settled by the core:
    /// nothing in flight writes it), as an IDR frame when `idr`; returns the frame's bitstream
    /// (H.264: Annex B, with the SPS and PPS before IDR frames).
    fn encode(&self, picture: &dyn ResourceImpl, idr: bool) -> Result<Vec<u8>>;
}

pub trait VideoDecoderImpl: Send + Sync {
    /// Decode the pictures of `unit`, the next of `stream`, and copy the part shown of the one it
    /// shows into `target` (a texture of the decoder's size and format, settled by the core) on the
    /// main queue; done on return. The pictures stay in their slots (0 to `max_references`) for
    /// the next ones. The core checked the size shown and the number of references.
    fn decode(&self, stream: &crate::video_stream::Stream, unit: &crate::video_stream::Unit, target: &dyn ResourceImpl) -> Result<()>;
}

/// What a resource is, as seen by the core (bounds checks, Python properties).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceInfo {
    /// `None` for buffers.
    pub texture: Option<TextureDesc>,
    pub buffer: Option<BufferDesc>,
    /// Logical size in bytes (as exposed by `.size`).
    pub size: u64,
    /// Bytes actually allocated (`.heap_size`).
    pub heap_size: u64,
    pub row_pitch: u32,
    pub heap_type: HeapType,
}

impl ResourceInfo {
    pub fn is_buffer(&self) -> bool {
        self.buffer.is_some()
    }
    pub fn width(&self) -> u32 {
        self.texture.map_or(0, |t| t.width)
    }
    pub fn height(&self) -> u32 {
        self.texture.map_or(0, |t| t.height)
    }
    pub fn depth(&self) -> u32 {
        self.texture.map_or(0, |t| t.depth)
    }
    pub fn slices(&self) -> u32 {
        self.texture.map_or(1, |t| t.slices)
    }
    /// Samples per pixel (1 for buffers and ordinary textures).
    pub fn samples(&self) -> u32 {
        self.texture.map_or(1, |t| t.samples.max(1))
    }
    /// Mip levels (1 for buffers).
    pub fn mips(&self) -> u32 {
        self.texture.map_or(1, |t| t.mips.max(1))
    }
    /// Row pitch of mip level `mip` (plane 0) in a buffer (for copies), rows of blocks aligned
    /// to `align` bytes ([`ResourceImpl::row_alignment`]).
    pub fn mip_row_pitch(&self, mip: u32, align: u32) -> u32 {
        let Some(t) = self.texture else { return self.row_pitch };
        if mip == 0 && crate::layout::is_legacy(t.format) {
            return self.row_pitch;
        }
        crate::layout::plane_layout(&t, mip, crate::layout::plane0(t.format), align).map_or(0, |l| l.row_pitch)
    }
    /// Bytes of mip level `mip` (plane 0) of one slice in a buffer (for copies).
    pub fn mip_size(&self, mip: u32, align: u32) -> u64 {
        let Some(t) = self.texture else { return self.size };
        if mip == 0 && crate::layout::is_legacy(t.format) {
            return self.size;
        }
        crate::layout::plane_layout(&t, mip, crate::layout::plane0(t.format), align).map_or(0, |l| l.size)
    }
    /// Planes of a texture (1 for buffers and single-plane formats).
    pub fn planes(&self) -> u32 {
        self.texture.map_or(1, |t| t.format.plane_count())
    }
    /// Subresources (mips · slices · planes): the tracker's per-subresource index range.
    pub fn subresources(&self) -> u32 {
        self.mips() * self.slices() * self.planes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TileInfo {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tiles_z: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tile_depth: u32,
}

/// An initialised byte slice seen as possibly uninitialised (for `read` calling `read_uninit`).
pub fn as_uninit(out: &mut [u8]) -> &mut [MaybeUninit<u8>] {
    // SAFETY: same layout; writes through the result keep every byte initialised.
    unsafe { &mut *(out as *mut [u8] as *mut [MaybeUninit<u8>]) }
}

/// A boxed future returned by backends.
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// `read` run immediately, as a future.
pub fn read_now<R: ResourceImpl + ?Sized>(resource: &R, offset: u64, len: usize) -> BoxFuture<Result<Vec<u8>>> {
    Box::pin(std::future::ready(read_vec(resource, offset, len)))
}

/// `len` bytes at `offset` in a new Vec, without zero-filling it first.
pub fn read_vec<R: ResourceImpl + ?Sized>(resource: &R, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(len);
    resource.read_uninit(offset, &mut out.spare_capacity_mut()[..len])?;
    // SAFETY: read_uninit wrote all `len` bytes.
    unsafe { out.set_len(len) };
    Ok(out)
}

pub trait ResourceImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn info(&self) -> &ResourceInfo;
    /// `bitmap` (an open `ImageBitmap` of `width` x `height`, checked to fit) over mip 0 of
    /// slice 0 of this 2D colour texture.
    #[cfg(all(any(feature = "webgpu-wgsl", feature = "webgl2"), target_arch = "wasm32"))]
    fn copy_image_bitmap(&self, _bitmap: &wasm_bindgen::JsValue, _width: u32, _height: u32) -> crate::Result<()> {
        Err(crate::Error::Unsupported("ImageBitmap copies on this backend".into()))
    }
    /// This resource's native handles (spec §3.2). The core refuses views, sparse resources,
    /// acceleration structures and cross-device buffers before calling it.
    fn export_native(&self) -> Result<crate::NativeResource> {
        Err(crate::Error::Unsupported("native resource export on this backend".into()))
    }
    /// Write `data` at `offset` of a CPU visible (upload) resource. Bounds already checked.
    /// The memory of a resource created `shared` (the core checked it was): the handle, its
    /// type, the allocation's size, offset, `dedicated` and `memory_type`. The core fills in
    /// the rest.
    fn export_shared(&self) -> Result<crate::SharedMemory> {
        Err(crate::Error::Unsupported("shared memory export on this backend".into()))
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()>;
    /// The CPU address of this host-visible buffer's memory, valid until the resource is
    /// dropped (`Resource::map`). The core refuses views, textures and Default-heap
    /// buffers, except cross-device ones (`host_memory`).
    fn map(&self) -> Result<*mut u8> {
        Err(crate::Error::Unsupported("mapped buffers on this backend".into()))
    }
    /// A cross-device buffer: Default heap, but in system memory the CPU reaches too.
    fn host_memory(&self) -> bool {
        false
    }
    /// Read `out.len()` bytes at `offset` of a CPU visible (readback) resource. Bounds already checked.
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()>;
    /// `read` into memory that may be uninitialised; every byte of `out` is written on success.
    /// The default zero-fills `out` first. Backends that copy from mapped memory override it,
    /// which saves clearing a large output that the copy overwrites anyway.
    fn read_uninit(&self, offset: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        out.fill(MaybeUninit::new(0));
        // SAFETY: every byte of `out` is initialised now.
        self.read(offset, unsafe { &mut *(out as *mut [MaybeUninit<u8>] as *mut [u8]) })
    }
    /// Read `len` bytes at `offset` without blocking the calling thread (required in browsers).
    /// The default reads synchronously.
    fn read_async(&self, offset: u64, len: usize) -> BoxFuture<Result<Vec<u8>>> {
        read_now(self, offset, len)
    }
    /// A view (`this` is this resource, to keep it alive) to bind as an SRV, UAV or render
    /// target. Every backend with textures overrides it.
    fn view(&self, _this: &Arc<dyn ResourceImpl>, _v: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported("views on this backend".into()))
    }
    /// Alignment of texture rows in buffers (copies): 256 on D3D12 and WebGPU, 1 elsewhere.
    fn row_alignment(&self) -> u32 {
        1
    }
    /// Scratch bytes a build (or update) of this acceleration structure needs (0: not one).
    fn scratch_size(&self, _mode: crate::BuildMode) -> u64 {
        0
    }
    /// A range view of this buffer (`this` is this buffer, to keep it alive) to bind as a CBV,
    /// SRV or UAV, in slots and in descriptor heaps (spec 2026-11-28-bindless-gaps §5). The core
    /// validated `v` (range, alignments, view limits). Its `info` is `view::buffer_view_info`:
    /// a buffer of the view's size, stride and format. The default refuses: `Error::Unsupported`.
    fn buffer_view(&self, _this: &Arc<dyn ResourceImpl>, _v: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported("buffer views on this backend".into()))
    }
    /// True for views ([`view`](Self::view), [`buffer_view`](Self::buffer_view)): they cannot
    /// be copied, mapped or tiled.
    fn is_view(&self) -> bool {
        false
    }
    /// `(parent, view)` for a texture view; `None` for a whole resource or a buffer view.
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        None
    }
    /// `(buffer, view)` for a buffer view; `None` otherwise. The tracker tracks a buffer view as
    /// its whole buffer.
    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        None
    }
    fn tiles(&self) -> TileInfo {
        TileInfo::default()
    }
    fn bind_tile(&self, _x: u32, _y: u32, _z: u32, _heap: Option<(&Arc<dyn HeapImpl>, u64)>, _slice: u32) -> Result<()> {
        Err(crate::Error::Unsupported("sparse resources".into()))
    }
    /// Map (or unmap) many tiles in one queue operation, ordered after the work already
    /// submitted and before the work submitted later. The default maps them one at a time.
    fn bind_tiles_submit(&self, tiles: &[TileMappingImpl<'_>]) -> Result<Arc<dyn FenceImpl>> {
        for t in tiles {
            self.bind_tile(t.x, t.y, t.z, t.heap, t.slice)?;
        }
        Ok(Arc::new(SignaledFence))
    }
    fn is_acceleration_structure(&self) -> bool {
        false
    }
    /// What rays that meet this BLAS read besides it: the set of a cluster BLAS.
    fn traced_with(&self) -> Option<&Arc<dyn ResourceImpl>> {
        None
    }
    /// A TLAS references `blases` from now on (a submitted `Op::BuildTlasFrom`, in submission
    /// order): it keeps them alive until it is built again. Ignored by other resources.
    fn hold_blases(&self, _blases: crate::tracker::TlasBlases) {}
    /// Made by `DeviceImpl::create_shading_rate_image`.
    fn is_shading_rate_image(&self) -> bool {
        false
    }
    /// Made by `DeviceImpl::create_density_map`.
    fn is_density_map(&self) -> bool {
        false
    }
    /// A texture created as a colour or depth attachment (render pass target). The core asks
    /// the texture itself, never a mip view.
    fn can_be_target(&self) -> bool {
        false
    }
    /// A transient texture (`TextureDesc::transient`) the device keeps in tile memory only:
    /// Vulkan `LAZILY_ALLOCATED` memory, Metal `MTLStorageModeMemoryless`.
    fn memoryless(&self) -> bool {
        false
    }
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
    /// The name the backend stored, where the API can read it back (tests; `None` elsewhere).
    fn debug_native_label(&self) -> Option<String> {
        None
    }
}

pub trait HeapImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn heap_type(&self) -> HeapType;
    fn size(&self) -> u64;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

pub trait SamplerImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

/// Where one stage of a D3D12 pipeline reads compushady's slots. DXIL numbers the registers of
/// each stage over the resources that stage reads only, in declaration order, while
/// compushady's slots (and SPIR-V's bindings) count every declared resource.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageRegisters {
    /// `(class, register, slot)`: DXIL register `register` of `class` reads slot `slot`.
    pub slots: Vec<(BindingClass, u32, u32)>,
    /// The CBV register the stage reads the push constants at, when it reads them.
    pub push: Option<u32>,
}

/// The resources and samplers of a pipeline by slot. `None` is a hole: a slot no resource of
/// the shader has (the compiler dropped an unused one), which the shader never reads.
pub struct ComputeDescImpl<'a> {
    pub cbv: &'a [Option<Arc<dyn ResourceImpl>>],
    pub srv: &'a [Option<Arc<dyn ResourceImpl>>],
    pub uav: &'a [Option<Arc<dyn ResourceImpl>>],
    pub samplers: &'a [Option<Arc<dyn SamplerImpl>>],
    /// D3D12, HLSL shaders: per stage (in the order the backend gets them), the slot each DXIL
    /// register reads. `None`: register `n` reads slot `n` and the push constants are at
    /// `b<number of CBVs>`.
    pub registers: Option<&'a [StageRegisters]>,
    pub push_size: u32,
    /// Number of bindless slots per class (0 = classic binding).
    pub bindless: u32,
    /// An application descriptor heap: the pipeline reads every resource and sampler from it
    /// (`ResourceDescriptorHeap` / `SamplerDescriptorHeap`); the lists above are then empty,
    /// but `srv` may hold TLASes (acceleration structures only: D3D12 root SRVs, Vulkan set 1).
    pub heap: Option<&'a Arc<dyn DescriptorHeapImpl>>,
    /// Dynamic constant buffers: CBV slots `0..dynamic_cbv.len()` are read at a byte offset
    /// given per operation (the `offsets` of the pipeline `Op`s), and `dynamic_cbv[i]` is the
    /// size in bytes of the window slot `i` shows there. Empty unless the backend reports
    /// `Capabilities::dynamic_constant_buffers`; never with `heap`. The core checked the sizes
    /// (non-zero multiples of 16, at most `max_constant_buffer_range`), that the slots are
    /// bound to buffers at least that big, and every offset (a multiple of 256, the window
    /// within the bound buffer).
    pub dynamic_cbv: &'a [u32],
}

/// A device-level descriptor heap (see `compushady::DescriptorHeap`): one index space of
/// resource descriptors and one of samplers, shared by the pipelines created with it.
pub trait DescriptorHeapImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Write the view of `resource` as `class` (CBV, SRV or UAV) at resource index `index`.
    fn write(&self, index: u32, class: BindingClass, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Write `sampler` at sampler index `index`.
    fn write_sampler(&self, index: u32, sampler: &Arc<dyn SamplerImpl>) -> Result<()>;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

pub struct RayTracerDescImpl<'a> {
    pub raygen: &'a str,
    pub miss: &'a [&'a str],
    pub hit_groups: &'a [crate::HitGroup<'a>],
    pub callable: &'a [&'a str],
    /// After `callable`: entry points of other libraries (Vulkan only, checked by the core).
    pub callable_libraries: &'a [(Arc<ShaderBlob>, &'a str)],
    pub max_payload_size: u32,
    pub max_attribute_size: u32,
    pub max_recursion: u32,
    pub bindings: ComputeDescImpl<'a>,
}

pub trait RayTracerImpl: Any + Send + Sync {
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

pub trait ComputeImpl: Any + Send + Sync {
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

/// Targets and state of a graphics pipeline (validated by the core: same-size 2D textures,
/// at most 8 render targets, a depth format for `dsv`).
/// Metal argument table slots of graphics stages (vertex and pixel shaders). Unlike compute
/// shaders (sequential indices, the legacy layout) they are fixed per class, so that both stages
/// agree whatever each one declares: buffers `b#` at `#`, `t#` at 8 + `#`, `u#` at 18 + `#`;
/// textures `t#` at `#`, `u#` at 64 + `#`; samplers `s#` at `#`; push constants at buffer 29.
/// Metal buffer index of the `ResourceDescriptorHeap` argument buffer (compute and graphics).
pub const MSL_RESOURCE_HEAP_BUFFER: u32 = 30;
/// Metal buffer index of the push constants of compute shaders that read the resource heap (as
/// `msl_graphics::PUSH_CONSTANTS`).
pub const MSL_HEAP_PUSH_CONSTANTS: u32 = 29;
/// Metal buffer index of the buffer sizes SPIRV-Cross reads for `GetDimensions` of raw and
/// structured buffers (`spvBufferSizeConstants`, its `buffer_size_buffer_index`; compute and
/// graphics): one u32 per buffer index below it, the size in bytes of the buffer (or buffer
/// view) bound there. Compute shaders reading it take at most this many buffers (push
/// constants included).
pub const MSL_BUFFER_SIZES: u32 = 28;
/// Metal buffer indices of a stage (`[[buffer(0)]]` to `[[buffer(30)]]`): what compute shaders
/// with sequential indices (not reading `ResourceDescriptorHeap`) take, push constants included.
pub const MSL_MAX_BUFFERS: u32 = 31;
/// Metal buffer index of the emulated RayTracer's dispatch constants (`b1023`,
/// `shaders::rt_emulation`) in shaders that read the resource heap: the last CBV index
/// (`msl_graphics`), so those ray tracers take CBVs `b0`..`b6`.
pub const MSL_HEAP_RT_DISPATCH: u32 = msl_graphics::BUFFER_BASE[0] + msl_graphics::BUFFER_COUNT[0] - 1;

pub mod msl_graphics {
    /// First buffer index of CBVs, SRVs and UAVs.
    pub const BUFFER_BASE: [u32; 3] = [0, 8, 18];
    /// How many buffers of each class fit.
    pub const BUFFER_COUNT: [u32; 3] = [8, 10, 10];
    /// First texture index of SRVs and UAVs (index 0 unused: CBVs are buffers).
    pub const TEXTURE_BASE: [u32; 3] = [0, 0, 64];
    pub const TEXTURE_COUNT: [u32; 3] = [0, 64, 64];
    pub const SAMPLER_COUNT: u32 = 16;
    pub const PUSH_CONSTANTS: u32 = 29;
}

pub struct RasterizerDescImpl<'a> {
    pub rtv: &'a [Arc<dyn ResourceImpl>],
    pub dsv: Option<&'a Arc<dyn ResourceImpl>>,
    pub bindings: ComputeDescImpl<'a>,
    pub wireframe: bool,
    pub ccw: bool,
    /// Resolved formats and raster state.
    pub(crate) state: &'a crate::raster_state::RasterState,
    /// WebGPU: both stages as WGSL with the application's layout, instead of blobs.
    #[allow(dead_code)]
    pub(crate) laid_out: Option<(&'a crate::shaders::LaidOutWgsl, &'a crate::shaders::LaidOutWgsl)>,
}

pub trait RasterizerImpl: Any + Send + Sync {
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Name the object in the backend (no-op where the API has no setter).
    fn set_label(&self, _label: &str) {}
}

/// A 64-bit timeline fence shared with other devices and APIs (`ID3D12Fence` created shared, a
/// Vulkan timeline semaphore with an exportable handle type).
pub trait TimelineImpl: Send + Sync {
    /// The value the fence has reached.
    fn completed(&self) -> Result<u64>;
    /// Set the value from the CPU.
    fn signal(&self, value: u64) -> Result<()>;
    /// Block until the value reaches `value`, at most `timeout_ns` (`u64::MAX`: no limit).
    /// `false` on timeout.
    fn wait(&self, value: u64, timeout_ns: u64) -> Result<bool>;
    /// A new OS handle of the fence.
    fn export_shared(&self) -> Result<crate::SharedFence>;
    fn as_any(&self) -> &dyn Any;
}

/// Completion of queued GPU work. Backends keep whatever the work needs alive until it is done.
pub trait FenceImpl: Send + Sync {
    /// Non blocking: has the work completed?
    fn is_done(&self) -> bool;
    /// Block until the work has completed (errors if the device was lost).
    fn wait(&self) -> Result<()>;
    /// Wake `waker` on completion, if the backend can (returns `false` otherwise and futures
    /// fall back to a thread blocking in `wait`). Wakes immediately when already done.
    fn register_waker(&self, _waker: &Waker) -> bool {
        false
    }
    /// The physical queue and fence value this fence waits for (spec 2026-12-02-async-queues
    /// §4.1); `None` for work already complete and for backends without fence values (WebGPU).
    fn point(&self) -> Option<(QueueIndex, u64)> {
        None
    }
    /// The backend's own type, for its `DeviceImpl::queue_wait_foreign`.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
}

/// One tile of a sparse resource and the heap memory (heap, byte offset) to back it, or `None`
/// to unmap it.
pub struct TileMappingImpl<'a> {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub slice: u32,
    pub heap: Option<(&'a Arc<dyn HeapImpl>, u64)>,
}

thread_local! {
    /// What `release_after_lock` holds on this thread while an `AfterLock` is alive.
    static AFTER_LOCK: std::cell::RefCell<Option<Vec<Box<dyn Any>>>> = const { std::cell::RefCell::new(None) };
}

/// Drop `x` once the core's device state lock is released (spec 2026-12-02-async-queues §4.9:
/// nothing under the lock waits for the GPU). Backends hand over objects their submit releases
/// whose `Drop` may wait for the GPU, as a TLAS's previous BLASes. Without an `AfterLock` on
/// this thread, `x` drops at once.
// Only the native backends release objects in their submit.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn release_after_lock<T: 'static>(x: T) {
    let unheld = AFTER_LOCK.with(|bin| match bin.borrow_mut().as_mut() {
        Some(held) => {
            held.push(Box::new(x));
            None
        }
        None => Some(x),
    });
    drop(unheld);
}

/// Collects this thread's `release_after_lock` objects from its creation (under the device
/// state lock) until it is dropped (after the lock), and drops them then. A nested one leaves
/// them to the outer one.
pub(crate) struct AfterLock {
    outer: bool,
}

impl AfterLock {
    pub(crate) fn begin() -> Self {
        let outer = AFTER_LOCK.with(|bin| {
            let mut bin = bin.borrow_mut();
            let outer = bin.is_none();
            if outer {
                *bin = Some(Vec::new());
            }
            outer
        });
        Self { outer }
    }
}

impl Drop for AfterLock {
    fn drop(&mut self) {
        if self.outer {
            // Taken out first: a `Drop` among them may release more (dropped at once then).
            let held = AFTER_LOCK.with(|bin| bin.borrow_mut().take());
            drop(held);
        }
    }
}

/// A fence for work that already completed.
pub struct SignaledFence;

impl FenceImpl for SignaledFence {
    fn is_done(&self) -> bool {
        true
    }
    fn wait(&self) -> Result<()> {
        Ok(())
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Enumerate the devices of a backend.
static DRIVER: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    static DRIVER_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Held while talking to drivers in ways they do not tolerate from several threads at once
/// (NVIDIA's Vulkan driver crashes in vkGetPhysicalDeviceProperties2 & co. called
/// concurrently): device discovery, logical device creation and destruction. NVIDIA
/// also deadlocks creating a Vulkan device while another thread destroys a D3D12 device (their
/// drivers share locks taken in opposite orders), and while another thread makes a D3D12 device's
/// first ray tracing call (made at device creation for that reason). Reentrant per thread.
pub(crate) struct DriverGuard(Option<std::sync::MutexGuard<'static, ()>>);

impl Drop for DriverGuard {
    fn drop(&mut self) {
        if self.0.is_some() {
            DRIVER_HELD.with(|h| h.set(false));
        }
    }
}

thread_local! {
    static DRIVER_STASH: std::cell::RefCell<Vec<DriverGuard>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Take the driver lock in a `Drop::drop` and keep it while the struct's fields are dropped:
/// the struct's last field must be a [`DriverRelease`], which releases it.
#[cfg_attr(not(all(feature = "d3d12", windows)), allow(dead_code))]
pub(crate) fn driver_lock_for_fields() {
    let guard = driver_lock();
    DRIVER_STASH.with(|s| s.borrow_mut().push(guard));
}

/// Last field of a struct whose `Drop` calls [`driver_lock_for_fields`].
#[cfg_attr(not(all(feature = "d3d12", windows)), allow(dead_code))]
#[derive(Default)]
pub(crate) struct DriverRelease;

impl Drop for DriverRelease {
    fn drop(&mut self) {
        DRIVER_STASH.with(|s| drop(s.borrow_mut().pop()));
    }
}

pub(crate) fn driver_lock() -> DriverGuard {
    if DRIVER_HELD.with(|h| h.get()) {
        return DriverGuard(None);
    }
    let guard = DRIVER.lock().unwrap_or_else(|e| e.into_inner());
    DRIVER_HELD.with(|h| h.set(true));
    DriverGuard(Some(guard))
}

/// What `DeviceImpl::hold_queue` returns: the queue stays held until it drops.
pub trait QueueHold {}
impl<T> QueueHold for T {}

/// A device of `native`, on the backend it names (spec §3.1). The version is checked by the core.
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    match native.backend {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        crate::NATIVE_BACKEND_VULKAN => unsafe { vulkan::adopt(native) },
        #[cfg(all(feature = "d3d12", windows))]
        crate::NATIVE_BACKEND_D3D12 => unsafe { d3d12::adopt(native) },
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        crate::NATIVE_BACKEND_METAL => unsafe { metal::adopt(native) },
        #[cfg(test)]
        crate::fake::NATIVE_BACKEND_FAKE => unsafe { crate::fake::adopt(native) },
        b => Err(crate::Error::Unsupported(format!("native devices of backend {b} (not built into this copy)"))),
    }
}

pub fn discover(kind: BackendKind, options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    // Device enumeration is serialized: NVIDIA's Vulkan driver (with the validation layer) can
    // crash in vkGetPhysicalDeviceProperties2 when two threads enumerate the same instance at
    // once. It runs once per program: no cost.
    let _serialized = driver_lock();
    let _ = options;
    match kind {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        BackendKind::Vulkan => vulkan::discover(options),
        #[cfg(all(feature = "d3d12", windows))]
        BackendKind::D3D12 => d3d12::discover(options),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        BackendKind::Metal => metal::discover(options),
        #[cfg(all(feature = "webgpu-wgsl", target_arch = "wasm32"))]
        BackendKind::WebGpu => self::webgpu::discover(options),
        #[cfg(all(feature = "webgl2", target_arch = "wasm32"))]
        BackendKind::WebGl2 => self::webgl2::discover(options),
        other => Err(crate::Error::UnknownBackend(format!("{} (not compiled in this build)", other.name()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counted(Arc<AtomicUsize>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn released_objects_drop_after_the_lock() {
        let dropped = Arc::new(AtomicUsize::new(0));
        // Outside a submission: at once.
        release_after_lock(Counted(dropped.clone()));
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        let outer = AfterLock::begin();
        release_after_lock(Counted(dropped.clone()));
        // A nested one leaves them to the outer one.
        let inner = AfterLock::begin();
        release_after_lock(vec![Counted(dropped.clone()), Counted(dropped.clone())]);
        drop(inner);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        drop(outer);
        assert_eq!(dropped.load(Ordering::Relaxed), 4);
        // The bin is gone with the outer one.
        release_after_lock(Counted(dropped.clone()));
        assert_eq!(dropped.load(Ordering::Relaxed), 5);
    }
}

/// The thread a browser backend's device was made on: its JS objects are no other thread's.
#[cfg(all(target_arch = "wasm32", any(feature = "webgpu", feature = "webgpu-wgsl", feature = "webgl2")))]
pub(crate) struct WebThread(usize);

#[cfg(all(target_arch = "wasm32", any(feature = "webgpu", feature = "webgpu-wgsl", feature = "webgl2")))]
impl WebThread {
    pub(crate) fn current() -> Self {
        thread_local!(static HERE: u8 = const { 0 });
        // A live thread's own address of it, which no other live thread has.
        WebThread(HERE.with(|h| h as *const u8 as usize))
    }
    pub(crate) fn check(&self) -> crate::Result<()> {
        if self.0 == Self::current().0 {
            return Ok(());
        }
        Err(crate::Error::Value("a browser device used off the thread that made it".into()))
    }
}
