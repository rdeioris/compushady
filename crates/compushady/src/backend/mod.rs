//! The interface every GPU backend implements.
//!
//! Backends deal only with GPU work; argument validation that is identical everywhere
//! (copy bounds, 2D upload layouts, descriptor counts) lives in the core crate.

use std::any::Any;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Waker;

use crate::types::*;
use crate::{Result, copy::ResolvedCopy};

#[cfg(all(feature = "d3d12", windows))]
pub mod d3d12;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub mod vulkan;
#[cfg(feature = "wgpu")]
pub mod wgpu;

/// Identifies a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Vulkan,
    D3D12,
    Metal,
    Wgpu,
}

impl BackendKind {
    pub fn name(self) -> &'static str {
        match self {
            BackendKind::Vulkan => "vulkan",
            BackendKind::D3D12 => "d3d12",
            BackendKind::Metal => "metal",
            BackendKind::Wgpu => "wgpu",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "vulkan" => Some(Self::Vulkan),
            "d3d12" => Some(Self::D3D12),
            "metal" => Some(Self::Metal),
            "wgpu" | "webgpu" => Some(Self::Wgpu),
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
        #[cfg(feature = "wgpu")]
        v.push(BackendKind::Wgpu);
        v
    }

    /// The platform's preferred backend among the available ones.
    pub fn platform_default() -> BackendKind {
        let available = Self::available();
        let preferred: &[BackendKind] = if cfg!(target_arch = "wasm32") {
            &[BackendKind::Wgpu]
        } else if cfg!(target_os = "windows") {
            &[BackendKind::D3D12, BackendKind::Vulkan, BackendKind::Wgpu]
        } else if cfg!(target_vendor = "apple") {
            &[BackendKind::Metal, BackendKind::Vulkan, BackendKind::Wgpu]
        } else {
            &[BackendKind::Vulkan, BackendKind::Wgpu]
        };
        preferred.iter().copied().find(|b| available.contains(b)).unwrap_or(available[0])
    }
}

/// Global backend switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct BackendOptions {
    /// Enable validation layers / debug messages.
    pub debug: bool,
}

pub trait DeviceImpl: Send + Sync {
    fn backend(&self) -> BackendKind;
    fn info(&self) -> &DeviceInfo;
    fn capabilities(&self) -> Capabilities;
    fn shader_binary_type(&self) -> ShaderBinaryType;
    fn create_heap(&self, heap_type: HeapType, size: u64) -> Result<Arc<dyn HeapImpl>>;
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
    fn debug_messages(&self) -> Vec<String> {
        Vec::new()
    }
    fn create_descriptor_heap(&self, _resources: u32, _samplers: u32) -> Result<Arc<dyn DescriptorHeapImpl>> {
        Err(crate::Error::Unsupported(format!("descriptor heaps on the {} backend", self.backend().name())))
    }
    fn create_raytracer(&self, _library: &ShaderBlob, _desc: &RayTracerDescImpl<'_>) -> Result<Arc<dyn RayTracerImpl>> {
        Err(crate::Error::Unsupported(format!("ray tracing pipelines on the {} backend", self.backend().name())))
    }
    fn create_blas(&self, _geometry: &[BlasGeometryImpl<'_>]) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported(format!("ray tracing on the {} backend", self.backend().name())))
    }
    fn create_tlas(&self, _max_instances: u32) -> Result<Arc<dyn ResourceImpl>> {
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
    /// A command list recording work to submit as one unit.
    fn create_command_list(&self) -> Result<Box<dyn CommandListImpl>> {
        Err(crate::Error::Unsupported(format!("command lists on the {} backend", self.backend().name())))
    }
    /// New textures need GPU work (an `Op::InitTexture` in a command list) before first use.
    fn needs_texture_init(&self) -> bool {
        false
    }
}

/// A frozen set of bindings of one pipeline (a descriptor set / table / argument list version).
pub type RecordedBindings = Arc<dyn Any + Send + Sync>;

/// One command of a command list; borrows everything it refers to.
pub enum Op<'a> {
    Dispatch { pipeline: &'a Arc<dyn ComputeImpl>, bindings: &'a RecordedBindings, groups: [u32; 3], push: &'a [u8] },
    DispatchIndirect { pipeline: &'a Arc<dyn ComputeImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, push: &'a [u8] },
    DispatchRays { pipeline: &'a Arc<dyn RayTracerImpl>, bindings: &'a RecordedBindings, size: [u32; 3], push: &'a [u8] },
    Draw { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &'a [u8] },
    DrawIndirect {
        pipeline: &'a Arc<dyn RasterizerImpl>,
        bindings: &'a RecordedBindings,
        args: &'a dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&'a dyn ResourceImpl, u64)>,
        push: &'a [u8],
    },
    DispatchMesh { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, groups: [u32; 3], push: &'a [u8] },
    DispatchMeshIndirect {
        pipeline: &'a Arc<dyn RasterizerImpl>,
        bindings: &'a RecordedBindings,
        args: &'a dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&'a dyn ResourceImpl, u64)>,
        push: &'a [u8],
    },
    Clear { pipeline: &'a Arc<dyn RasterizerImpl>, color: [f32; 4], depth: f32 },
    Copy { src: &'a dyn ResourceImpl, dst: &'a dyn ResourceImpl, copy: &'a ResolvedCopy },
    BuildTlas { tlas: &'a dyn ResourceImpl, instances: &'a [TlasInstanceImpl<'a>] },
    BuildBlas { blas: &'a dyn ResourceImpl, geometry: &'a [BlasGeometryImpl<'a>] },
    InitTexture { texture: &'a dyn ResourceImpl },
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
    /// Prepend `fixups` (and a full barrier if `full`), end the list with the host-visibility barrier, submit.
    fn submit(self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool) -> Result<Arc<dyn FenceImpl>>;
    /// Barriers emitted so far (tests only; backends that emit none return 0).
    fn debug_barrier_count(&self) -> usize {
        0
    }
    /// Return `sub` of `resource`, which the submitted lists left in `from`, to the state of a
    /// new resource before a submission the tracker does not see (the present path). Only state
    /// based backends whose states persist across submissions need it (D3D12: COMMON).
    #[allow(private_interfaces)]
    fn settle(&mut self, _resource: &dyn ResourceImpl, _sub: crate::tracker::Sub, _from: crate::tracker::State) -> Result<()> {
        Ok(())
    }
}

/// Geometry of a bottom level acceleration structure (buffers in GPU memory).
pub enum BlasGeometryImpl<'a> {
    /// `vertex_count` positions (3 x f32 at the start of each `vertex_stride` element), with an
    /// optional u32 index buffer of `index_count` entries.
    Triangles { vertices: &'a dyn ResourceImpl, vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<&'a dyn ResourceImpl>, index_count: u32 },
    /// `count` axis aligned boxes (6 x f32: min xyz, max xyz) for procedural primitives.
    Aabbs { aabbs: &'a dyn ResourceImpl, offset: u64, stride: u32, count: u32 },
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
    /// Treat every geometry as opaque.
    pub opaque: bool,
}

pub trait SwapchainImpl: Send + Sync {
    /// Current size of the swapchain images.
    fn size(&self) -> (u32, u32);
    /// Copy (or convert) `texture` at `(x, y)` of the next image and present it.
    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()>;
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
    /// Mip levels (1 for buffers).
    pub fn mips(&self) -> u32 {
        self.texture.map_or(1, |t| t.mips.max(1))
    }
    /// Row pitch of mip level `mip` in a buffer (for copies), rows aligned to `align` bytes
    /// ([`ResourceImpl::row_alignment`]).
    pub fn mip_row_pitch(&self, mip: u32, align: u32) -> u32 {
        let Some(t) = self.texture else { return self.row_pitch };
        if mip == 0 {
            return self.row_pitch;
        }
        (t.mip_extent(mip)[0] * t.format.pixel_size().unwrap_or(4)).next_multiple_of(align.max(1))
    }
    /// Bytes of mip level `mip` of one slice in a buffer (for copies).
    pub fn mip_size(&self, mip: u32, align: u32) -> u64 {
        let Some(t) = self.texture else { return self.size };
        if mip == 0 {
            return self.size;
        }
        let [w, h, d] = t.mip_extent(mip);
        crate::copy::size_by_pitch(self.mip_row_pitch(mip, align) as u64, w as u64, h as u64, d as u64, t.format.pixel_size().unwrap_or(4) as u64)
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

/// A boxed future returned by backends.
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// `read` run immediately, as a future.
pub fn read_now<R: ResourceImpl + ?Sized>(resource: &R, offset: u64, len: usize) -> BoxFuture<Result<Vec<u8>>> {
    let mut out = vec![0u8; len];
    let r = resource.read(offset, &mut out).map(|_| out);
    Box::pin(std::future::ready(r))
}

pub trait ResourceImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn info(&self) -> &ResourceInfo;
    /// Write `data` at `offset` of a CPU visible (upload) resource. Bounds already checked.
    fn write(&self, offset: u64, data: &[u8]) -> Result<()>;
    /// Read `out.len()` bytes at `offset` of a CPU visible (readback) resource. Bounds already checked.
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()>;
    /// Read `len` bytes at `offset` without blocking the calling thread (required in browsers).
    /// The default reads synchronously.
    fn read_async(&self, offset: u64, len: usize) -> BoxFuture<Result<Vec<u8>>> {
        read_now(self, offset, len)
    }
    /// Run a validated copy.
    fn copy_to(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<()>;
    /// A texture view of one mip level (`this` is this resource, to keep it alive), to bind
    /// as an SRV, UAV or render target. Its info describes that level.
    fn mip_view(&self, _this: &Arc<dyn ResourceImpl>, _mip: u32) -> Result<Arc<dyn ResourceImpl>> {
        Err(crate::Error::Unsupported("mip views on this backend".into()))
    }
    /// Alignment of texture rows in buffers (copies): 256 on D3D12 and wgpu, 1 elsewhere.
    fn row_alignment(&self) -> u32 {
        1
    }
    /// True for views ([`mip_view`](Self::mip_view)): they cannot be copied or tiled.
    fn is_view(&self) -> bool {
        false
    }
    /// `(parent, mip)` for a mip view; `None` for a whole resource.
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, u32)> {
        None
    }
    /// Queue a validated copy without waiting for it. The default runs it synchronously.
    fn copy_to_submit(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<Arc<dyn FenceImpl>> {
        self.copy_to(dst, copy)?;
        Ok(Arc::new(SignaledFence))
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
    /// Rebuild a TLAS from `instances` (TLAS resources only).
    fn build_tlas(&self, _instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        Err(crate::Error::Value("not a TLAS".into()))
    }
}

pub trait HeapImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn heap_type(&self) -> HeapType;
    fn size(&self) -> u64;
}

pub trait SamplerImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
}

pub struct ComputeDescImpl<'a> {
    pub cbv: &'a [Arc<dyn ResourceImpl>],
    pub srv: &'a [Arc<dyn ResourceImpl>],
    pub uav: &'a [Arc<dyn ResourceImpl>],
    pub samplers: &'a [Arc<dyn SamplerImpl>],
    pub push_size: u32,
    /// Number of bindless slots per class (0 = classic binding).
    pub bindless: u32,
    /// An application descriptor heap: the pipeline reads every resource and sampler from it
    /// (`ResourceDescriptorHeap` / `SamplerDescriptorHeap`); the lists above are then empty.
    pub heap: Option<&'a Arc<dyn DescriptorHeapImpl>>,
}

/// A device-level descriptor heap (see `compushady::DescriptorHeap`): one index space of
/// resource descriptors and one of samplers, shared by the pipelines created with it.
pub trait DescriptorHeapImpl: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Write the view of `resource` as `class` (CBV, SRV or UAV) at resource index `index`.
    fn write(&self, index: u32, class: BindingClass, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Write `sampler` at sampler index `index`.
    fn write_sampler(&self, index: u32, sampler: &Arc<dyn SamplerImpl>) -> Result<()>;
}

pub struct RayTracerDescImpl<'a> {
    pub raygen: &'a str,
    pub miss: &'a [&'a str],
    pub hit_groups: &'a [crate::HitGroup<'a>],
    pub callable: &'a [&'a str],
    pub max_payload_size: u32,
    pub max_attribute_size: u32,
    pub max_recursion: u32,
    pub bindings: ComputeDescImpl<'a>,
}

pub trait RayTracerImpl: Any + Send + Sync {
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
    /// Legacy one-shot path (backends without command lists).
    fn dispatch_rays_submit(&self, _x: u32, _y: u32, _z: u32, _push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        Err(crate::Error::Unsupported("one-shot dispatch_rays outside a command list".into()))
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
}

pub trait ComputeImpl: Any + Send + Sync {
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
    /// Legacy one-shot path (backends without command lists), as the two below.
    fn dispatch(&self, _x: u32, _y: u32, _z: u32, _push: &[u8]) -> Result<()> {
        Err(crate::Error::Unsupported("one-shot dispatch outside a command list".into()))
    }
    fn dispatch_indirect(&self, _args: &dyn ResourceImpl, _offset: u64, _push: &[u8]) -> Result<()> {
        Err(crate::Error::Unsupported("one-shot dispatch outside a command list".into()))
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Queue a dispatch without waiting for it. The default runs it synchronously.
    fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        self.dispatch(x, y, z, push)?;
        Ok(Arc::new(SignaledFence))
    }
    /// Queue an indirect dispatch without waiting for it. The default runs it synchronously.
    fn dispatch_indirect_submit(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        self.dispatch_indirect(args, offset, push)?;
        Ok(Arc::new(SignaledFence))
    }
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
}

pub trait RasterizerImpl: Any + Send + Sync {
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
    /// Queue a draw of a triangle list (no vertex buffers: vertex shaders use SV_VertexID).
    /// Legacy one-shot path (backends without command lists), as every `*_submit` below.
    fn draw_submit(&self, _vertex_count: u32, _instance_count: u32, _first_vertex: u32, _first_instance: u32, _push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        Err(crate::Error::Unsupported("one-shot draw outside a command list".into()))
    }
    /// Queue a clear of the render targets to `color` and of the depth target to `depth`.
    fn clear_submit(&self, _color: [f32; 4], _depth: f32) -> Result<Arc<dyn FenceImpl>> {
        Err(crate::Error::Unsupported("one-shot clear outside a command list".into()))
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()>;
    /// Queue `draw_count` draws whose arguments (4 x u32: vertex count, instance count, first
    /// vertex, first instance) are read from `args` at `offset`, every `stride` bytes; with
    /// `count`, the number of draws is the u32 there (no more than `draw_count`).
    fn draw_indirect_submit(
        &self,
        _args: &dyn ResourceImpl,
        _offset: u64,
        _draw_count: u32,
        _stride: u32,
        _count: Option<(&dyn ResourceImpl, u64)>,
        _push: &[u8],
    ) -> Result<Arc<dyn FenceImpl>> {
        Err(crate::Error::Unsupported("indirect draws on this backend".into()))
    }
    /// Queue an `x * y * z` grid of amplification (or, without one, mesh) thread groups.
    fn dispatch_mesh_submit(&self, _x: u32, _y: u32, _z: u32, _push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        Err(crate::Error::Unsupported("mesh shaders on this backend".into()))
    }
    /// Queue `draw_count` mesh dispatches whose arguments (3 x u32: x, y, z) are read from `args`
    /// at `offset`, every `stride` bytes; with `count`, the number is the u32 there.
    fn dispatch_mesh_indirect_submit(
        &self,
        _args: &dyn ResourceImpl,
        _offset: u64,
        _draw_count: u32,
        _stride: u32,
        _count: Option<(&dyn ResourceImpl, u64)>,
        _push: &[u8],
    ) -> Result<Arc<dyn FenceImpl>> {
        Err(crate::Error::Unsupported("indirect mesh dispatches on this backend".into()))
    }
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

/// A fence for work that already completed.
pub struct SignaledFence;

impl FenceImpl for SignaledFence {
    fn is_done(&self) -> bool {
        true
    }
    fn wait(&self) -> Result<()> {
        Ok(())
    }
}

/// Enumerate the devices of a backend.
static DRIVER: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    static DRIVER_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Held while talking to drivers in ways they do not tolerate from several threads at once
/// (NVIDIA's Vulkan driver crashes in vkGetPhysicalDeviceProperties2 & co. called
/// concurrently): device discovery, logical device creation and destruction, wgpu setup. NVIDIA
/// also deadlocks creating a Vulkan device while another thread destroys a D3D12 device (their
/// drivers share locks taken in opposite orders). Reentrant per thread.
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

pub fn discover(kind: BackendKind, options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    // Device enumeration is serialized: NVIDIA's Vulkan driver (with the validation layer) can
    // crash in vkGetPhysicalDeviceProperties2 when two threads enumerate the same instance at
    // once (seen through wgpu's adapter enumeration). It runs once per program: no cost.
    let _serialized = driver_lock();
    let _ = options;
    match kind {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        BackendKind::Vulkan => vulkan::discover(options),
        #[cfg(all(feature = "d3d12", windows))]
        BackendKind::D3D12 => d3d12::discover(options),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        BackendKind::Metal => metal::discover(options),
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu => self::wgpu::discover(options),
        other => Err(crate::Error::UnknownBackend(format!("{} (not compiled in this build)", other.name()))),
    }
}
