//! Graphics pipelines: a vertex (or mesh) shader and a pixel shader drawing into render targets
//! (the `rasterizer2` API of the legacy module).
//!
//! There is no vertex input layout: vertex shaders fetch what they need from SRVs by
//! `SV_VertexID` / `SV_InstanceID` (or generate it), as compute shaders do.
//!
//! # Targets
//!
//! A pipeline bakes its targets ([`RasterizerDesc::rtv`], [`RasterizerDesc::dsv`]) or only
//! names their formats ([`RasterizerDesc::rtv_formats`], [`RasterizerDesc::dsv_format`]); given
//! both, they must agree. Inside a [`CommandList`](crate::CommandList) render pass
//! ([`begin_render`](crate::CommandList::begin_render)) every draw goes to the pass's targets,
//! whose formats must equal the pipeline's, in order: one pipeline draws into any number of
//! targets. Outside a pass (one-shot calls such as [`Rasterizer::draw`], and list draws outside a
//! pass) a draw runs in a pass of its own on the baked targets, loading and storing them; a
//! formats-only pipeline has none, so that is an `Error::Value`. Targets have one size and one
//! sample count ([`RasterizerDesc::samples`], see [Multisampling](#multisampling)); a pass
//! takes 2D textures and mip views only, and 1D, 3D and sparse textures are never targets. A
//! pipeline may bake 2D arrays: its one-shot draws (indexed or not) go to their slice 0.
//!
//! # Multisampling
//!
//! A texture created with [`TextureDesc::samples`](crate::TextureDesc::samples) above 1 (among
//! [`Device::sample_counts`](crate::Device::sample_counts)) is a multisampled render or depth
//! target. A pipeline draws into targets of its own sample count only: a mismatch is an
//! `Error::Value`, at creation for baked targets and at the draw inside a render pass. Every
//! target of a pass has the same count. [`Resource::resolve_to`](crate::Resource::resolve_to)
//! and [`CommandList::resolve`](crate::CommandList::resolve) average the samples of a colour
//! texture into an ordinary texture of the same format and size; depth and integer formats do
//! not resolve. A multisampled texture binds as an SRV (`Texture2DMS<T>`, read with
//! `Load(pixel, sample)`), not as a UAV, and cannot be copied, read back, viewed or presented:
//! resolve it first. A pixel shader that reads `SV_SampleIndex` (or an input declared `sample`)
//! runs once per sample; otherwise it runs once per pixel and coverage decides which samples
//! it writes. Sample positions are each API's standard pattern.
//!
//! # Raster state
//!
//! The defaults are the state of earlier versions: no blending and every channel written
//! ([`BlendState`]), depth test `Less` with writes when there is a depth target and no bias
//! ([`DepthState`]), back faces culled with clockwise triangles in front (`ccw` flips that),
//! triangle lists ([`Topology`]). Inside a pass the viewport and scissor start as the whole
//! target and the blend constant as `[0; 4]`.
//!
//! Some checks go beyond the APIs' own, so that a backend limit fails early and the same way on
//! every backend (all `Error::Value` unless noted):
//! - mesh pipelines draw what the mesh shader outputs: their topology must be `TriangleList`;
//! - WebGPU allows `Min` and `Max` blending with `One` factors only (`Error::Unsupported`);
//! - WebGPU refuses depth bias on line and point topologies (it biases triangles only). The
//!   other backends accept it, and whether lines and points move follows each API (Vulkan biases
//!   polygons only). A clamp without a bias is accepted everywhere and does nothing;
//! - a scissor outside the pass's targets, on every backend;
//! - an index buffer offset that is not a multiple of the index size.
//!
//! # Vertex and instance IDs
//!
//! `SV_VertexID` and `SV_InstanceID` follow each API: on D3D12 they do not include a draw's first
//! vertex/instance, on Vulkan, Metal and WebGPU they do. Indexed draws follow the same rule for
//! the base vertex: on D3D12 `SV_VertexID` is the index read from the index buffer, elsewhere
//! that index plus `base_vertex`. Shaders that rely on them should draw from vertex and
//! instance 0 with a zero base vertex (or pass the offsets themselves, in push constants).
//!
//! # Other backend differences
//!
//! - In an indexed strip, index 0xFFFF (U16) or 0xFFFFFFFF (U32) restarts the strip on WebGPU and
//!   Metal, but not on Vulkan or D3D12: keep those values out of strips.
//! - Vulkan and Metal need a vertex shader that writes the point size (`[[vk::builtin("PointSize")]]`)
//!   for `PointList`. On WebGPU points are always one pixel (it fixes the point size).
//! - WebGPU bakes the strip index format into a pipeline: each strip pipeline builds a U16 and a
//!   U32 variant.
//! - WebGPU refuses a viewport wider or taller than the adapter's `max_texture_dimension_2d`
//!   (often 8192 or 16384), at submit rather than at `set_viewport`; D3D12 and Vulkan accept it.
//! - Metal: a U16 index buffer read from an offset that is not a multiple of 4 (an odd
//!   `first_index`, say) may be misaligned on Intel and AMD Macs (only Apple GPUs were tested).
//! - Metal: blending 32-bit float targets needs an Apple7 GPU or later, or a Mac2 one (Intel and
//!   AMD Macs).
//! - Mesh pipelines take raster state from Rust only: the C and Python `rasterizer2` creates
//!   vertex pipelines, and their mesh pipelines keep the defaults.

use std::sync::Arc;

use crate::bindings::{BindingTable, Bindings, Snapshot};
use crate::backend::{self, RasterizerImpl, SamplerImpl};
use crate::fence::{Fence, GpuFuture};
use crate::shaders::ShaderSource;
use crate::raster_state::RasterState;
use crate::{BindingClass, BlendState, Buffer, ColorTarget, DepthTarget, IndexFormat, Load, RenderPassDesc, CullMode, DepthState, Device, Error, Format, Resource, Result, Sampler, ShadingRate, ShadingRateLimits, Texture, Topology};

/// Targets, resources and state of a [`Rasterizer`].
///
/// Every resource the shader reads (its reflection: what its entry point uses) must be bound,
/// by name or by slot, or creation is refused naming each one. By slot this is checked where
/// the reflection is known: [`Shader`](crate::Shader)s and SPIR-V blobs; on D3D12 from the DXIL of HLSL
/// sources. Precompiled MSL and DXIL blobs carry no reflection and are not checked. Bindless
/// and descriptor heap pipelines are not checked.
#[derive(Default, Clone, Copy)]
pub struct RasterizerDesc<'a> {
    /// Read every resource and sampler from this heap instead of slots (see `ComputeDesc::heap`).
    pub heap: Option<&'a crate::DescriptorHeap>,
    /// Render targets (`SV_Target0..`), 2D textures of the same size (up to 8).
    pub rtv: &'a [&'a Texture],
    /// Optional depth target (a `D32_FLOAT` texture), tested and written as `depth` says.
    pub dsv: Option<&'a Texture>,
    pub cbv: &'a [&'a Resource],
    pub srv: &'a [&'a Resource],
    pub uav: &'a [&'a Resource],
    pub samplers: &'a [&'a Sampler],
    /// Resources by name (`register` or variable names in the shader), instead of `cbv`/`srv`/`uav`.
    /// Every resource the shader reads must be named; a slot left empty by one the compiler
    /// dropped (declared but unused) needs nothing.
    pub named: &'a [(&'a str, &'a Resource)],
    /// Samplers by name, instead of `samplers`.
    pub named_samplers: &'a [(&'a str, &'a Sampler)],
    pub push_size: u32,
    /// Bindless slots per class (0: classic binding). Shaders index `ResourceDescriptorHeap`
    /// (SM 6.6): CBV `i` is element `i`, SRV `i` is `bindless + i`, UAV `i` is
    /// `2 * bindless + i`; `cbv`/`srv`/`uav` fill the first slots, `bind_*` the others.
    /// D3D12 and Vulkan only.
    pub bindless: u32,
    /// Draw triangle edges only.
    pub wireframe: bool,
    /// Counter-clockwise triangles are front facing.
    pub ccw: bool,
    /// Formats of the colour targets; empty = the formats of `rtv`. A pipeline with formats
    /// and no `rtv` draws only inside [`CommandList`](crate::CommandList) render passes.
    pub rtv_formats: &'a [Format],
    /// Format of the depth target; `None` = the format of `dsv` (or no depth).
    pub dsv_format: Option<Format>,
    /// Per colour target; empty = no blending, all channels written.
    pub blend: &'a [BlendState],
    /// Default: `Less`, write on when there is a depth target, no bias.
    pub depth: DepthState,
    /// Default: `Back`.
    pub cull: CullMode,
    /// Default: `TriangleList`.
    pub topology: Topology,
    /// Dynamic constant buffers: the window size of CBV slots `0..dynamic_cbv.len()`, which
    /// take an offset per draw (see [`ComputeDesc::dynamic_cbv`](crate::ComputeDesc::dynamic_cbv)).
    pub dynamic_cbv: &'a [u32],
    /// Samples per pixel of the targets the pipeline draws into: 1, 2, 4 or 8. 0 (the default)
    /// takes the count of `rtv`/`dsv`, or 1 for a pipeline with formats only; given both, they
    /// must agree. A pipeline draws only into targets of its sample count, baked or of a render
    /// pass. A pixel shader that reads `SV_SampleIndex` runs once per sample.
    pub samples: u32,
    /// The views each draw renders to (multiview): 2 up to
    /// [`Capabilities::max_views`](crate::Capabilities::max_views), for a render pass whose
    /// targets are 2D arrays of that many slices. View `i` goes to slice `i`, and the shaders
    /// read it as `SV_ViewID` (HLSL 6.1; WGSL `@builtin(view_index)`). 0 and 1: one view. Not
    /// with baked targets (`rtv`/`dsv`) or mesh shaders.
    pub views: u32,
    /// The alpha the pixel shader writes to target 0 becomes a coverage mask over the samples
    /// of a multisampled target: cut-out edges (foliage, grilles) get the pass's antialiasing
    /// with no blending and no sorting. No effect on targets of one sample.
    pub alpha_to_coverage: bool,
    /// Fragments nearer than the near plane or farther than the far plane are drawn, at depth 0
    /// or 1, instead of clipped (shadow maps: casters behind the light's near plane still cast).
    /// Only with [`Capabilities::depth_clamp`](crate::Capabilities::depth_clamp).
    pub depth_clamp: bool,
    /// Conservative rasterization: every pixel a triangle touches is drawn, not only those whose
    /// centre (or a sample) it covers, so nothing thin or small is missed: voxelization, GPU
    /// culling, binning, lightmap baking. Attributes, depth among them, may come from outside
    /// the triangle at the added pixels. Triangles only (no `wireframe`, no line or point
    /// topology), and only with
    /// [`Capabilities::conservative_rasterization`](crate::Capabilities::conservative_rasterization).
    pub conservative: bool,
    /// The depth bounds test: a fragment is dropped when the depth already in the depth target
    /// at its pixel (not the fragment's own) is outside the range of
    /// [`CommandList::set_depth_bounds`](crate::CommandList::set_depth_bounds), which is the
    /// whole `0..=1` when a pass opens. Light volumes skip the pixels they cannot reach. Needs a
    /// depth target and [`Capabilities::depth_bounds`](crate::Capabilities::depth_bounds).
    pub depth_bounds: bool,
    /// The pipeline draws in render passes with a density map
    /// ([`CommandList::set_density_map`](crate::CommandList::set_density_map)), and only in
    /// those. Needs [`Capabilities::density_map`](crate::Capabilities::density_map).
    pub density_map: bool,
    /// The vertex buffers the vertex shader's `@location` inputs read, by slot (empty: none, the
    /// shader reads its vertices itself). Only with
    /// [`Capabilities::vertex_buffers`](crate::Capabilities::vertex_buffers) (`Error::Unsupported`
    /// without) and not with mesh shaders. Every location the shader reads must be among the
    /// attributes. Such a pipeline draws in a render pass, with every slot bound by
    /// [`CommandList::set_vertex_buffer`](crate::CommandList::set_vertex_buffer).
    pub vertex_buffers: &'a [crate::VertexBufferLayout<'a>],
}

/// Size of the arguments of one indirect draw: 4 x u32 (vertex count, instance count, first
/// vertex, first instance), the layout of `D3D12_DRAW_ARGUMENTS`, `VkDrawIndirectCommand`,
/// `MTLDrawPrimitivesIndirectArguments` and WebGPU's `drawIndirect`.
///
/// # Indirect argument layouts
///
/// compushady's layouts are little-endian 32-bit words, the same on every backend; an offset or
/// stride is a multiple of 4 and a stride at least the size:
///
/// | Call | Size | Words |
/// |---|---|---|
/// | `dispatch_indirect` | 12 | groups x, y, z |
/// | `draw_indirect` | 16 | vertex count, instance count, first vertex, first instance |
/// | `draw_indexed_indirect` | 20 | index count, instance count, first index, base vertex (i32), first instance |
/// | `dispatch_mesh_indirect` | 12 | groups x, y, z |
/// | `dispatch_rays_indirect` | 12 | width, height, depth |
/// | a count ([`DrawIndirect::count`]) | 4 | number of draws |
///
/// The native structures differ in places and the backends hide it: D3D12 reads them through a
/// command signature per kind and stride, Vulkan's `VkDrawIndexedIndirectCommand` and Metal's
/// `MTLDrawIndexedPrimitivesIndirectArguments` have these words under other names, and
/// `dispatch_rays_indirect` is patched into each API's own (much larger) structure. What the
/// shader sees still follows each API: `SV_VertexID` and `SV_InstanceID` include the first
/// vertex, base vertex and first instance on Vulkan, Metal and WebGPU, not on D3D12.
pub const DRAW_INDIRECT_ARGS_SIZE: u32 = 16;

/// Draws whose arguments live in a GPU buffer (written by a compute shader, typically).
#[derive(Clone, Copy)]
pub struct DrawIndirect<'a> {
    /// Buffer of draw arguments ([`DRAW_INDIRECT_ARGS_SIZE`] bytes each).
    pub args: &'a Resource,
    /// Byte offset of the first draw (multiple of 4).
    pub offset: u64,
    /// Number of draws (the maximum when `count` is set).
    pub draw_count: u32,
    /// Bytes from one draw's arguments to the next (multiple of 4): at least 16, and at least
    /// [`DRAW_INDEXED_INDIRECT_ARGS_SIZE`](crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE) (20) for
    /// [`CommandList::draw_indexed_indirect`](crate::CommandList::draw_indexed_indirect), so
    /// indexed draws spell it out with [`multi`](Self::multi).
    pub stride: u32,
    /// A u32 in a buffer (and its byte offset) holding the number of draws, so the GPU can
    /// decide it too: the smaller of it and `draw_count` is drawn. Only with
    /// [`Capabilities::draw_indirect_count`](crate::Capabilities::draw_indirect_count)
    /// (`Error::Unsupported` without); WebGPU also wants the default stride then.
    pub count: Option<(&'a Resource, u64)>,
}

impl<'a> DrawIndirect<'a> {
    /// One draw whose arguments are at `offset` in `args`.
    pub fn new(args: &'a Resource, offset: u64) -> Self {
        Self { args, offset, draw_count: 1, stride: DRAW_INDIRECT_ARGS_SIZE, count: None }
    }

    /// `draw_count` draws, `stride` bytes apart.
    pub fn multi(args: &'a Resource, offset: u64, draw_count: u32, stride: u32) -> Self {
        Self { args, offset, draw_count, stride, count: None }
    }

    /// One indexed draw whose arguments
    /// ([`DRAW_INDEXED_INDIRECT_ARGS_SIZE`](crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE) bytes) are at
    /// `offset` in `args`.
    pub fn indexed(args: &'a Resource, offset: u64) -> Self {
        Self { args, offset, draw_count: 1, stride: crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE, count: None }
    }

    /// Take the number of draws from the u32 at `offset` in `count` (at most `draw_count` are
    /// drawn). Needs [`Capabilities::draw_indirect_count`](crate::Capabilities::draw_indirect_count).
    pub fn with_count(self, count: &'a Resource, offset: u64) -> Self {
        Self { count: Some((count, offset)), ..self }
    }
}

fn validate_indirect(args: &Resource, offset: u64, draw_count: u32, stride: u32, count: Option<(&Resource, u64)>, size: u32) -> Result<()> {
    if !args.info().is_buffer() {
        return Err(Error::Value("indirect arguments must be in a Buffer".into()));
    }
    crate::not_a_buffer_view(args, "indirect arguments")?;
    if offset % 4 != 0 || stride < size || stride % 4 != 0 {
        return Err(Error::Value(format!("invalid indirect offset ({offset}) or stride ({stride}): multiples of 4, stride at least {size}")));
    }
    if draw_count > 0 {
        let end = (stride as u64 * (draw_count as u64 - 1)).checked_add(size as u64).and_then(|n| n.checked_add(offset));
        let Some(end) = end else {
            return Err(Error::Value(format!("{draw_count} indirect draws from offset {offset} overflow the buffer range")));
        };
        if end > args.size() {
            return Err(Error::Value(format!("{draw_count} indirect draws from offset {offset} need {end} bytes, the buffer has {}", args.size())));
        }
    }
    if let Some((count, offset)) = count {
        crate::not_a_buffer_view(count, "an indirect count")?;
        if !count.info().is_buffer() || offset % 4 != 0 || offset.checked_add(4).is_none_or(|end| end > count.size()) {
            return Err(Error::Value("invalid draw count buffer or offset".into()));
        }
    }
    Ok(())
}

/// Size of the arguments of one indirect mesh dispatch: 3 x u32 (thread group counts x, y, z),
/// the layout of `D3D12_DISPATCH_MESH_ARGUMENTS`, `VkDrawMeshTasksIndirectCommandEXT` and
/// `MTLDispatchThreadgroupsIndirectArguments` (and of `Compute::dispatch_indirect`).
pub const DISPATCH_MESH_ARGS_SIZE: u32 = 12;

/// Mesh dispatches whose thread group counts live in a GPU buffer.
#[derive(Clone, Copy)]
pub struct DispatchMeshIndirect<'a> {
    /// Buffer of arguments ([`DISPATCH_MESH_ARGS_SIZE`] bytes each).
    pub args: &'a Resource,
    /// Byte offset of the first dispatch (multiple of 4).
    pub offset: u64,
    /// Number of dispatches (the maximum when `count` is set).
    pub draw_count: u32,
    /// Bytes from one dispatch's arguments to the next (at least 12, multiple of 4).
    pub stride: u32,
    /// A u32 in a buffer (and its byte offset) holding the number of dispatches. D3D12 and Vulkan
    /// only ([`MeshShaderLimits::indirect_count`](crate::MeshShaderLimits::indirect_count)).
    pub count: Option<(&'a Resource, u64)>,
}

impl<'a> DispatchMeshIndirect<'a> {
    /// One dispatch whose arguments are at `offset` in `args`.
    pub fn new(args: &'a Resource, offset: u64) -> Self {
        Self { args, offset, draw_count: 1, stride: DISPATCH_MESH_ARGS_SIZE, count: None }
    }

    /// `draw_count` dispatches, `stride` bytes apart.
    pub fn multi(args: &'a Resource, offset: u64, draw_count: u32, stride: u32) -> Self {
        Self { args, offset, draw_count, stride, count: None }
    }
}

/// What decides the shading rate of [`Rasterizer::draw_shaded`]: one rate for the draw, or a
/// shading rate image with a rate per tile of the targets.
#[derive(Clone, Copy)]
pub enum Shading<'a> {
    /// [`Capabilities::shading_rate`](crate::Capabilities::shading_rate).
    Rate(ShadingRate),
    /// An image from [`Device::create_shading_rate_image`]
    /// ([`Capabilities::shading_rate_image`](crate::Capabilities::shading_rate_image)).
    Image(&'a Texture),
}

/// A graphics pipeline with its targets and bound resources.
pub struct Rasterizer {
    pub(crate) inner: Arc<dyn RasterizerImpl>,
    push_size: u32,
    /// Bindless slots per class (0: classic binding).
    pub(crate) bindless: u32,
    pub(crate) bindings: Bindings,
    /// Resolved target formats and raster state.
    pub(crate) state: Arc<RasterState>,
    /// Render targets (kept alive, tracked by command lists); empty for a formats-only pipeline.
    pub(crate) targets: Vec<Texture>,
    pub(crate) depth_target: Option<Texture>,
    pub(crate) _samplers: Vec<Arc<dyn SamplerImpl>>,
    reflection: Option<Arc<crate::Names>>,
    /// Mesh pipelines: the device's limits.
    mesh: Option<crate::MeshShaderLimits>,
    pub(crate) heap: Option<crate::DescriptorHeap>,
    /// The window sizes of its dynamic constant buffers (`RasterizerDesc::dynamic_cbv`).
    pub(crate) dynamic_cbv: Vec<u32>,
    pub(crate) device: Device,
}

impl Device {
    /// A graphics pipeline from a vertex and a pixel shader ([`Shader`](crate::Shader)s, compiled
    /// for this device, or precompiled blobs).
    pub fn create_rasterizer(&self, vs: &impl ShaderSource, ps: &impl ShaderSource, desc: RasterizerDesc<'_>) -> Result<Rasterizer> {
        self.alive()?;
        if !self.capabilities().rasterizer {
            return Err(Error::Unsupported(format!("graphics pipelines (Rasterizer) on the {} backend", self.backend().name())));
        }
        self.build_rasterizer(&[vs, ps], desc, false, 0, |blobs, d| self.inner.create_rasterizer(&blobs[0], &blobs[1], d))
    }

    /// A tessellation pipeline: a vertex shader that outputs control points, a hull
    /// (tessellation control) shader, a domain (tessellation evaluation) shader and a pixel
    /// shader (HLSL `vs_6_x`, `hs_6_x`, `ds_6_x`, `ps_6_x`). Every draw's vertices are patches of
    /// `control_points` vertices each (1 to 32, the hull shader's input count); what the
    /// tessellator makes of a patch (triangles, lines, their winding) is the hull shader's
    /// to say, and [`RasterizerDesc::topology`] must stay `TriangleList`. Targets, bindings
    /// and state are those of [`create_rasterizer`](Self::create_rasterizer), and so are the
    /// draws. Not with multiview. D3D12 and Vulkan only
    /// ([`Capabilities::tessellation`](crate::Capabilities::tessellation)).
    pub fn create_tessellation_rasterizer(
        &self,
        vs: &dyn ShaderSource,
        hull: &dyn ShaderSource,
        domain: &dyn ShaderSource,
        ps: &dyn ShaderSource,
        control_points: u32,
        desc: RasterizerDesc<'_>,
    ) -> Result<Rasterizer> {
        self.alive()?;
        if !self.capabilities().tessellation {
            return Err(Error::Unsupported(format!("tessellation on the {} backend (or this device)", self.backend().name())));
        }
        if !(1..=32).contains(&control_points) {
            return Err(Error::Value(format!("{control_points} control points a patch: 1 to 32")));
        }
        if desc.topology != crate::Topology::TriangleList {
            return Err(Error::Value("tessellation pipelines draw patches: topology must be TriangleList (the hull shader says what the tessellator outputs)".into()));
        }
        if desc.views > 1 {
            return Err(Error::Unsupported("tessellation with multiview".into()));
        }
        self.build_rasterizer(&[vs, hull, domain, ps], desc, false, control_points, |blobs, d| self.inner.create_tessellation_rasterizer(&blobs[0], &blobs[1], &blobs[2], &blobs[3], d))
    }

    /// A mesh pipeline: an optional amplification (task) shader, a mesh shader and a pixel shader
    /// (HLSL `as_6_5`, `ms_6_5`, `ps_6_x`; `as_6_6`/`ms_6_6` for bindless). Targets, bindings and
    /// state are those of [`create_rasterizer`](Self::create_rasterizer); draw with
    /// [`Rasterizer::dispatch_mesh`]. D3D12, Vulkan (`VK_EXT_mesh_shader`) and Metal 3 only
    /// ([`Capabilities::mesh_shader`](crate::Capabilities::mesh_shader)).
    pub fn create_mesh_rasterizer(
        &self,
        amplification: Option<&dyn ShaderSource>,
        ms: &dyn ShaderSource,
        ps: &dyn ShaderSource,
        desc: RasterizerDesc<'_>,
    ) -> Result<Rasterizer> {
        self.alive()?;
        if !self.capabilities().mesh_shader {
            return Err(Error::Unsupported(format!("mesh shaders on the {} backend (or this device)", self.backend().name())));
        }
        let mut stages: Vec<&dyn ShaderSource> = amplification.into_iter().collect();
        stages.push(ms);
        stages.push(ps);
        let has_amplification = amplification.is_some();
        self.build_rasterizer(&stages, desc, true, 0, |blobs, d| {
            if has_amplification {
                self.inner.create_mesh_rasterizer(Some(&blobs[0]), &blobs[1], &blobs[2], d)
            } else {
                self.inner.create_mesh_rasterizer(None, &blobs[0], &blobs[1], d)
            }
        })
    }

    /// Mesh pipeline limits, `None` without mesh shaders.
    pub fn mesh_shader_limits(&self) -> Option<crate::MeshShaderLimits> {
        self.inner.mesh_shader_limits()
    }

    /// What variable rate shading can do on this device: the rates, and whether shading rate
    /// images are supported and the size of their tiles. `None` without
    /// [`Capabilities::shading_rate`](crate::Capabilities::shading_rate) (Metal, WebGPU, and D3D12
    /// or Vulkan devices without the feature).
    ///
    /// # Variable rate shading
    ///
    /// A draw shaded at `R2x2` runs its pixel shader once per 2x2 block of pixels and gives the
    /// block one colour; depth and coverage stay per pixel. There are two ways to say the rate:
    ///
    /// - per draw: [`CommandList::set_shading_rate`](crate::CommandList::set_shading_rate) in a
    ///   render pass, or [`Rasterizer::draw_shaded`] with [`Shading::Rate`] for a one-shot draw;
    /// - per tile of the targets, with a shading rate image
    ///   ([`Device::create_shading_rate_image`]):
    ///   [`CommandList::set_shading_rate_image`](crate::CommandList::set_shading_rate_image) for a
    ///   whole pass, or [`Shading::Image`] for a one-shot draw.
    ///
    /// A pass uses one or the other: with an image, the image's rate replaces the draw's (D3D12
    /// `OVERRIDE`, Vulkan `REPLACE`, the one combiner besides "ignore the image" that every
    /// device with images has). Rates a shader sets per primitive (`SV_ShadingRate`) are ignored.
    /// Drivers may shade finer than asked where they must: a pixel shader that writes depth or
    /// reads the sample mask, say, is shaded at `R1x1` on some devices.
    pub fn shading_rate_limits(&self) -> Option<ShadingRateLimits> {
        self.inner.shading_rate_limits()
    }

    /// What fragment density maps can do on this device, `None` without
    /// [`Capabilities::density_map`](crate::Capabilities::density_map).
    ///
    /// # Foveated rendering with density maps
    ///
    /// A density map is a small texture laid over the targets of a render pass: each texel
    /// says at what fraction of the resolution its region is shaded (red across, green down;
    /// 255 is every pixel, 64 a quarter of them). Tile-based GPUs then render the region's
    /// tiles smaller and stretch them, which saves the pixel shader's work and the tile's
    /// memory: the fixed foveated rendering of standalone headsets, whose lenses blur the
    /// edges of each eye anyway.
    ///
    /// - make a map with [`create_density_map`](Self::create_density_map) and write it
    ///   ([`upload_densities`](Self::upload_densities), or any copy into it);
    /// - create the pipelines of the pass with [`RasterizerDesc::density_map`];
    /// - give the map to the pass:
    ///   [`CommandList::set_density_map`](crate::CommandList::set_density_map).
    ///
    /// The device reads the map when the pass is recorded: its contents must be there by then
    /// (written and waited for), and a map is not written again while lists that use it wait
    /// to be submitted. Densities are a hint: a device rounds them to what it can do.
    pub fn density_map_limits(&self) -> Option<crate::DensityMapLimits> {
        self.inner.density_map_limits()
    }

    /// A density map of `width` x `height` texels: a 2D texture of
    /// [`DENSITY_MAP_FORMAT`](crate::DENSITY_MAP_FORMAT) (`R8G8_UNORM`) that render passes take
    /// as their density map. For targets of a given size it has between
    /// [`DensityMapLimits::min_size`](crate::DensityMapLimits::min_size) and
    /// [`max_size`](crate::DensityMapLimits::max_size) texels. It starts undefined.
    pub fn create_density_map(&self, width: u32, height: u32) -> Result<Texture> {
        self.create_density_map_array(width, height, 1)
    }

    /// A density map with one layer per view of a multiview pass
    /// ([`RasterizerDesc::views`]): each eye of a headset has its own fovea, since the centre
    /// of its lens is not the centre of its image. A map of one layer serves every view alike.
    /// [`upload_densities`](Self::upload_densities) takes the layers one after the other.
    pub fn create_density_map_array(&self, width: u32, height: u32, slices: u32) -> Result<Texture> {
        self.alive()?;
        if self.density_map_limits().is_none() {
            return Err(Error::Unsupported(format!("fragment density maps on this {} device", self.backend().name())));
        }
        check_density_map(width, height, slices)?;
        let texture = self.new_resource(self.observe(self.inner.create_density_map(width, height, slices))?, None);
        if self.inner.needs_texture_init() {
            let mut list = self.create_command_list()?;
            list.init_texture(&texture)?;
            Device::finish(self.submit(list)?)?;
        }
        Ok(texture)
    }

    /// Write `densities` into a density map and wait: one `[across, down]` pair per texel, row
    /// by row from the top left, each from just above 0 (coarsest) to 1 (every pixel).
    pub fn upload_densities(&self, map: &Texture, densities: &[[f32; 2]]) -> Result<()> {
        self.alive()?;
        if !map.backend_impl().is_density_map() {
            return Err(Error::Value("not a density map: create it with Device::create_density_map".into()));
        }
        let (width, height, slices) = (map.info().width(), map.info().height(), map.info().texture.map_or(1, |t| t.slices));
        let layer = width as usize * height as usize;
        if densities.len() != layer * slices as usize {
            return Err(Error::Value(format!("{} densities for a density map of {width} x {height} texels and {slices} layer(s)", densities.len())));
        }
        // Zero is no density at all: the coarsest a byte can say is 1/255.
        let byte = |d: f32| ((d.clamp(0.0, 1.0) * 255.0).round() as u8).max(1);
        let bytes: Vec<u8> = densities.iter().flat_map(|d| [byte(d[0]), byte(d[1])]).collect();
        let staging = self.create_buffer(crate::BufferDesc { size: map.size(), heap_type: crate::HeapType::Upload, ..Default::default() })?;
        for (slice, bytes) in (0..slices).zip(bytes.chunks_exact(2 * layer)) {
            staging.upload2d(bytes, map.row_pitch(), width, height, 2)?;
            staging.copy_to(map, &crate::CopyRegion { dst_slice: slice, ..Default::default() })?;
        }
        Ok(())
    }

    /// `Error::Unsupported` unless draws can be shaded at `rate`.
    pub(crate) fn check_shading_rate(&self, rate: ShadingRate) -> Result<()> {
        let Some(limits) = self.shading_rate_limits() else {
            return Err(Error::Unsupported(format!("variable rate shading on this {} device", self.backend().name())));
        };
        if !limits.supports(rate) {
            return Err(Error::Unsupported(format!("shading rate {rate:?} on this {} device", self.backend().name())));
        }
        Ok(())
    }

    /// A shading rate image for render targets of `target_width` x `target_height` pixels: an
    /// `R8_UINT` 2D texture ([`SHADING_RATE_IMAGE_FORMAT`](crate::SHADING_RATE_IMAGE_FORMAT)) of
    /// one byte per [`ShadingRateLimits::image_tile_size`] square tile
    /// ([`ShadingRateLimits::image_size`]), each byte a [`ShadingRate::image_value`]. It starts
    /// undefined: write every byte (upload, copy, or a compute shader's UAV) before drawing with
    /// it, and only rates the device supports. `Error::Unsupported` without
    /// [`Capabilities::shading_rate_image`](crate::Capabilities::shading_rate_image).
    pub fn create_shading_rate_image(&self, target_width: u32, target_height: u32) -> Result<Texture> {
        self.alive()?;
        let Some(limits) = self.shading_rate_limits().filter(|l| l.image) else {
            return Err(Error::Unsupported(format!("shading rate images on this {} device", self.backend().name())));
        };
        if target_width == 0 || target_height == 0 {
            return Err(Error::Value("a shading rate image needs targets of at least 1 x 1".into()));
        }
        let (width, height) = limits.image_size(target_width, target_height).expect("images are supported");
        let texture = self.new_resource(self.observe(self.inner.create_shading_rate_image(width, height))?, None);
        if self.inner.needs_texture_init() {
            let mut list = self.create_command_list()?;
            list.init_texture(&texture)?;
            Device::finish(self.submit(list)?)?;
        }
        Ok(texture)
    }

    /// Write `rates` into a shading rate image: one per tile, row by row from the top left
    /// (`width * height` of the image), each as its [`ShadingRate::image_value`]. A convenience
    /// over an upload buffer and a copy; a compute shader can write the same bytes through a UAV.
    /// A rate the device lacks is `Error::Unsupported`.
    pub fn upload_shading_rates(&self, image: &Texture, rates: &[ShadingRate]) -> Result<()> {
        self.alive()?;
        if !image.backend_impl().is_shading_rate_image() {
            return Err(Error::Value("not a shading rate image: create it with Device::create_shading_rate_image".into()));
        }
        let (width, height) = (image.info().width(), image.info().height());
        if rates.len() as u64 != width as u64 * height as u64 {
            return Err(Error::Value(format!("{} rates for a shading rate image of {width} x {height} tiles", rates.len())));
        }
        for rate in rates {
            self.check_shading_rate(*rate)?;
        }
        let bytes: Vec<u8> = rates.iter().map(|r| r.image_value()).collect();
        let staging = self.create_buffer(crate::BufferDesc { size: image.size(), heap_type: crate::HeapType::Upload, ..Default::default() })?;
        staging.upload2d(&bytes, image.row_pitch(), width, height, 1)?;
        staging.copy_to(image, &crate::CopyRegion::default())
    }

    fn build_rasterizer(
        &self,
        stages: &[&dyn ShaderSource],
        desc: RasterizerDesc<'_>,
        mesh: bool,
        patch_control_points: u32,
        create: impl FnOnce(&[Arc<crate::ShaderBlob>], &backend::RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>>,
    ) -> Result<Rasterizer> {
        if desc.bindless > 0 {
            if !self.capabilities().bindless || !matches!(self.backend(), crate::BackendKind::D3D12 | crate::BackendKind::Vulkan | crate::BackendKind::Metal) {
                return Err(Error::Unsupported(format!("bindless graphics pipelines on the {} backend", self.backend().name())));
            }
            for (name, n) in [("CBVs", desc.cbv.len()), ("SRVs", desc.srv.len()), ("UAVs", desc.uav.len())] {
                if n > desc.bindless as usize {
                    return Err(Error::Value(format!("{n} initial {name} for a bindless Rasterizer of {} slots", desc.bindless)));
                }
            }
        }
        if desc.push_size % 4 != 0 {
            return Err(Error::Value(format!("Invalid push size ({}) must be a multiple of 4", desc.push_size)));
        }
        if !desc.vertex_buffers.is_empty() {
            if !self.capabilities().vertex_buffers {
                return Err(Error::Unsupported(format!("vertex buffers on the {} backend (Capabilities::vertex_buffers)", self.backend().name())));
            }
            if !desc.rtv.is_empty() || desc.dsv.is_some() {
                return Err(Error::Value("a Rasterizer with vertex buffers draws in a render pass: give formats, not baked targets".into()));
            }
        }
        let size = |t: &Texture| (t.info().width(), t.info().height());
        let mut targets: Vec<&Texture> = desc.rtv.to_vec();
        targets.extend(desc.dsv);
        for t in &targets {
            let Some(info) = t.info().texture else {
                return Err(Error::Value("render and depth targets must be textures".into()));
            };
            // As in a render pass: 2D only (baked arrays stay allowed). Some backends could draw
            // into 1D textures or 3D slices, others cannot.
            if info.dimension != crate::TextureDimension::D2 {
                return Err(Error::Value("render and depth targets must be 2D textures (not 1D or 3D)".into()));
            }
            // As in a render pass (`CommandList::begin_render`): refused here, before any list.
            let texture = t.backend_impl().view_of().map_or(t.backend_impl(), |(parent, _)| parent);
            if !texture.can_be_target() {
                return Err(Error::Value("this texture cannot be a render or depth target (sparse, 3D, or a format without attachment support)".into()));
            }
            // Baked targets are loaded and stored at every draw.
            if t.is_transient() {
                return Err(Error::Value("a transient texture cannot be a baked target: draw into it in a render pass (TextureDesc::transient)".into()));
            }
        }
        if targets.iter().any(|t| size(t) != size(targets[0])) {
            return Err(Error::Value("render and depth targets must have the same size".into()));
        }
        let target_colors: Vec<Format> = desc.rtv.iter().filter_map(|t| t.info().texture.map(|x| x.format)).collect();
        let target_depth = desc.dsv.and_then(|t| t.info().texture.map(|x| x.format));
        let mut state = crate::raster_state::resolve(&desc, (&target_colors, target_depth), self.capabilities().dual_source_blending, mesh)?;
        let target_samples: Vec<u32> = targets.iter().map(|t| t.info().samples()).collect();
        state.samples = crate::raster_state::resolve_samples(desc.samples, &target_samples)?;
        if state.samples > 1 {
            // Formats only: the device must have the count for each of them (targets were created with it).
            for f in state.rtv_formats.iter().chain(&state.dsv_format) {
                if !self.sample_counts(*f).contains(&state.samples) {
                    return Err(Error::Unsupported(format!("{} samples of {} on this device", state.samples, f.name().unwrap_or("?"))));
                }
            }
        }
        state.views = desc.views.max(1);
        state.patch_control_points = patch_control_points;
        if desc.depth_bounds {
            if !self.capabilities().depth_bounds {
                return Err(Error::Unsupported(format!("the depth bounds test on this {} device", self.backend().name())));
            }
            if state.dsv_format.is_none() {
                return Err(Error::Value("the depth bounds test needs a depth target".into()));
            }
        }
        if desc.density_map {
            if !self.capabilities().density_map {
                return Err(Error::Unsupported(format!("fragment density maps on this {} device", self.backend().name())));
            }
            if !targets.is_empty() {
                return Err(Error::Value("a density map pipeline draws in a render pass: give formats, not baked targets".into()));
            }
        }
        if desc.conservative {
            if !self.capabilities().conservative_rasterization {
                return Err(Error::Unsupported(format!("conservative rasterization on this {} device", self.backend().name())));
            }
            if desc.wireframe || !matches!(desc.topology, crate::Topology::TriangleList | crate::Topology::TriangleStrip) {
                return Err(Error::Value("conservative rasterization draws filled triangles: no wireframe, lines or points".into()));
            }
        }
        if desc.depth_clamp && !self.capabilities().depth_clamp {
            return Err(Error::Unsupported(format!("depth clamp on this {} device", self.backend().name())));
        }
        if state.views > 1 {
            let max = self.capabilities().max_views;
            if state.views > max {
                return Err(Error::Unsupported(format!("{} views a draw on this device (Capabilities::max_views is {max})", state.views)));
            }
            if !targets.is_empty() || mesh {
                return Err(Error::Unsupported("views with baked targets (draw in a render pass) or mesh shaders".into()));
            }
        }
        let state = Arc::new(state);
        crate::heap::check_heap_pipeline(desc.heap, desc.cbv.len() + desc.uav.len() + desc.samplers.len() + desc.named.len() + desc.named_samplers.len(), desc.srv, desc.bindless, desc.dynamic_cbv.len())?;
        crate::heap::check_bindless_slots(desc.bindless, desc.srv)?;
        // Names are looked up in every stage.
        let lists = crate::binding_lists(
            || {
                let mut merged = (*stages[0].reflection()?).clone();
                for s in &stages[1..] {
                    merged = merged.merge(&*s.reflection()?)?;
                }
                Ok(Arc::new(merged))
            },
            // Only asked whether a stage declares a name: every stage's, side by side.
            || {
                let mut all = crate::shaders::Reflection::default();
                for s in stages {
                    all.bindings.extend(s.declared_reflection()?.bindings.iter().cloned());
                }
                Ok(Arc::new(all))
            },
            desc.cbv,
            desc.srv,
            desc.uav,
            desc.samplers,
            desc.named,
            desc.named_samplers,
        )?;
        crate::check_dynamic_cbv(self, desc.dynamic_cbv, &lists.cbv, stages, desc.bindless > 0)?;
        let laid_out = match *stages {
            [vs, ps] if matches!(self.backend(), crate::BackendKind::WebGpu | crate::BackendKind::WebGl2) && !mesh => vs.laid_out().zip(ps.laid_out()),
            _ => None,
        };
        // The browser takes a laid out pipeline's WGSL itself: no blobs.
        let blobs = match laid_out {
            Some(_) => vec![Arc::new(crate::ShaderBlob { binary_type: crate::ShaderBinaryType::Wgsl, code: Vec::new(), entry_point: None, workgroup_size: [0; 3] }); 2],
            None => stages.iter().map(|s| self.pipeline_blob(*s)).collect::<Result<Vec<_>>>()?,
        };
        let color_targets: Vec<Texture> = desc.rtv.iter().map(|t| (*t).clone()).collect();
        let depth_target = desc.dsv.cloned();
        let rtv: Vec<_> = desc.rtv.iter().map(|r| r.backend_impl().clone()).collect();
        let dsv = desc.dsv.map(|r| r.backend_impl().clone());
        lists.check_reads(self, stages, desc.bindless > 0 || desc.heap.is_some(), true)?;
        let (cbv, srv, uav, samplers) = lists.backend_lists();
        let registers = self.stage_registers(stages, &blobs, &lists, desc.push_size, desc.bindless, desc.heap.is_some())?;
        let inner = self.observe(create(
            &blobs,
            &backend::RasterizerDescImpl {
                rtv: &rtv,
                dsv: dsv.as_ref(),
                bindings: backend::ComputeDescImpl {
                    cbv: &cbv,
                    srv: &srv,
                    uav: &uav,
                    samplers: &samplers,
                    registers: registers.as_deref(),
                    push_size: desc.push_size,
                    bindless: desc.bindless,
                    heap: desc.heap.map(|h| &h.inner),
                    dynamic_cbv: desc.dynamic_cbv,
                },
                wireframe: desc.wireframe,
                ccw: desc.ccw,
                state: &state,
                laid_out,
            },
        ))?;
        let bindings = BindingTable::new(&cbv, &srv, &uav);
        Ok(Rasterizer {
            inner,
            push_size: desc.push_size,
            bindless: desc.bindless,
            bindings: Bindings::new(bindings),
            state,
            targets: color_targets,
            depth_target,
            _samplers: samplers.into_iter().flatten().collect(),
            reflection: lists.reflection,
            mesh: mesh.then(|| self.inner.mesh_shader_limits()).flatten(),
            heap: desc.heap.cloned(),
            dynamic_cbv: desc.dynamic_cbv.to_vec(),
            device: self.clone(),
        })
    }
}

impl Rasterizer {
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    /// The bindings as they are now: frozen in the backend, and as seen by the tracker.
    pub(crate) fn snapshot(&self) -> Snapshot {
        self.bindings.snapshot(|| self.inner.snapshot())
    }

    pub(crate) fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size || push.len() % 4 != 0 {
            return Err(Error::Value(format!("Invalid push buffer size ({}): must be a multiple of 4 and no more than {}", push.len(), self.push_size)));
        }
        Ok(())
    }

    pub(crate) fn check_vertex(&self) -> Result<()> {
        if self.mesh.is_some() {
            return Err(Error::Value("this Rasterizer has a mesh shader: draw with dispatch_mesh".into()));
        }
        Ok(())
    }

    fn mesh_limits(&self) -> Result<&crate::MeshShaderLimits> {
        self.mesh.as_ref().ok_or_else(|| Error::Value("this Rasterizer has a vertex shader: draw with draw".into()))
    }

    /// Created by [`Device::create_mesh_rasterizer`].
    pub fn is_mesh(&self) -> bool {
        self.mesh.is_some()
    }

    /// Run an `x * y * z` grid of amplification thread groups (or of mesh thread groups, without
    /// an amplification shader) and wait (in browsers: queue only).
    pub fn dispatch_mesh(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        Device::finish(self.dispatch_mesh_submit(x, y, z, push)?)
    }

    /// Validate a mesh dispatch (one-shot and command list).
    pub(crate) fn check_mesh(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        let limits = self.mesh_limits()?;
        self.check_push(push)?;
        let d = limits.max_groups_per_dimension;
        if x > d[0] || y > d[1] || z > d[2] || x as u64 * y as u64 * z as u64 > limits.max_groups_total as u64 {
            return Err(Error::Value(format!(
                "mesh dispatch of {x} x {y} x {z} thread groups: at most {} x {} x {} and {} in total",
                d[0], d[1], d[2], limits.max_groups_total
            )));
        }
        Ok(())
    }

    /// Validate indirect mesh dispatches (one-shot and command list).
    pub(crate) fn check_mesh_indirect(&self, indirect: &DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        let limits = self.mesh_limits()?;
        self.check_push(push)?;
        validate_indirect(indirect.args, indirect.offset, indirect.draw_count, indirect.stride, indirect.count, DISPATCH_MESH_ARGS_SIZE)?;
        if indirect.count.is_some() && !limits.indirect_count {
            return Err(Error::Unsupported("indirect mesh dispatch counts on this device".into()));
        }
        Ok(())
    }

    /// Validate indirect draws of `size`-byte arguments (`DRAW_INDIRECT_ARGS_SIZE`, or
    /// `DRAW_INDEXED_INDIRECT_ARGS_SIZE` for indexed draws).
    pub(crate) fn check_draw_indirect(&self, indirect: &DrawIndirect<'_>, push: &[u8], size: u32) -> Result<()> {
        self.check_vertex()?;
        self.check_push(push)?;
        validate_indirect(indirect.args, indirect.offset, indirect.draw_count, indirect.stride, indirect.count, size)?;
        if indirect.count.is_some() && !self.device.inner.draw_indirect_count() {
            return Err(Error::Unsupported(format!("indirect draw counts on this {} device", self.device.backend().name())));
        }
        Ok(())
    }

    /// Whether the pipeline has no baked targets (only formats): it draws only inside a render pass.
    pub(crate) fn formats_only(&self) -> bool {
        self.targets.is_empty() && self.depth_target.is_none()
    }

    /// Queue a mesh dispatch without waiting.
    pub fn dispatch_mesh_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch_mesh(self, x, y, z, push))
    }

    /// `dispatch_mesh` as a future.
    pub fn dispatch_mesh_async(&self, x: u32, y: u32, z: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_mesh_submit(x, y, z, push))
    }

    /// Mesh dispatches with thread group counts from a GPU buffer, then wait (in browsers: queue only).
    pub fn dispatch_mesh_indirect(&self, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        Device::finish(self.dispatch_mesh_indirect_submit(indirect, push)?)
    }

    /// Queue indirect mesh dispatches without waiting.
    pub fn dispatch_mesh_indirect_submit(&self, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch_mesh_indirect(self, indirect, push))
    }

    /// `dispatch_mesh_indirect` as a future.
    pub fn dispatch_mesh_indirect_async(&self, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_mesh_indirect_submit(indirect, push))
    }

    /// Draw `vertex_count` vertices (a triangle list) `instance_count` times and wait (in browsers:
    /// queue only).
    pub fn draw(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        Device::finish(self.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push)?)
    }

    /// Queue a draw without waiting.
    pub fn draw_submit(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.draw(self, vertex_count, instance_count, first_vertex, first_instance, push))
    }

    /// `draw` as a future.
    pub fn draw_async(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push))
    }

    /// One indexed draw into the baked targets, keeping their contents (a one-operation
    /// [`CommandList`](crate::CommandList): a render pass that loads and stores) and wait (in
    /// browsers: queue only). Baked array targets take the draw in slice 0, as in [`draw`](Self::draw).
    /// A pipeline with target formats only has no targets of its own: draw it inside a render pass.
    pub fn draw_indexed(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()> {
        Device::finish(self.draw_indexed_submit(index_buffer, index_offset, format, indices, instances, first_index, base_vertex, first_instance, push)?)
    }

    /// [`draw`](Self::draw) at a shading rate, or with a shading rate image over the baked
    /// targets (see [`Device::shading_rate_limits`]), and wait (in browsers: queue only). The
    /// other kinds of draw take a rate in a [`CommandList`](crate::CommandList) render pass.
    pub fn draw_shaded(&self, shading: Shading<'_>, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        Device::finish(self.draw_shaded_submit(shading, vertex_count, instance_count, first_vertex, first_instance, push)?)
    }

    /// Queue a `draw_shaded` without waiting.
    pub fn draw_shaded_submit(&self, shading: Shading<'_>, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<Fence> {
        if self.formats_only() {
            return Err(Error::Value("this Rasterizer has target formats only: draw it inside a render pass (begin_render)".into()));
        }
        self.baked_one_shot(|l| {
            match shading {
                Shading::Rate(rate) => l.set_shading_rate(rate)?,
                Shading::Image(image) => l.set_shading_rate_image(image)?,
            }
            l.draw(self, vertex_count, instance_count, first_vertex, first_instance, push)
        })
    }

    /// `draw_shaded` as a future.
    pub fn draw_shaded_async(&self, shading: Shading<'_>, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_shaded_submit(shading, vertex_count, instance_count, first_vertex, first_instance, push))
    }

    /// Queue an indexed draw without waiting.
    pub fn draw_indexed_submit(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<Fence> {
        self.indexed_one_shot(index_buffer, index_offset, format, |l| l.draw_indexed(self, indices, instances, first_index, base_vertex, first_instance, push))
    }

    /// A one-operation list: `draw` in a pass over the baked targets (loaded and stored) with
    /// the index buffer set.
    fn indexed_one_shot(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, draw: impl FnOnce(&mut crate::CommandList) -> Result<()>) -> Result<Fence> {
        self.baked_one_shot(|l| {
            l.set_index_buffer(index_buffer, index_offset, format)?;
            draw(l)
        })
    }

    /// A one-operation list: `record` in a pass over the baked targets (loaded and stored).
    fn baked_one_shot(&self, record: impl FnOnce(&mut crate::CommandList) -> Result<()>) -> Result<Fence> {
        let color: Vec<ColorTarget<'_>> = self.targets.iter().map(|t| ColorTarget { view: t, load: Load::Load, store: true, resolve: None }).collect();
        // A baked depth-stencil target keeps its stencil as well.
        let depth = self.depth_target.as_ref().map(|t| {
            let stencil = if t.info().texture.is_some_and(|d| d.format.has_stencil()) { Load::Load } else { Load::DontCare };
            DepthTarget { view: t, load: Load::Load, store: true, stencil, resolve: None }
        });
        self.device.one_shot(|l| {
            l.begin_render_baked(&RenderPassDesc { color: &color, depth })?;
            record(l)?;
            l.end_render()
        })
    }

    /// `draw_indexed` as a future.
    pub fn draw_indexed_async(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_indexed_submit(index_buffer, index_offset, format, indices, instances, first_index, base_vertex, first_instance, push))
    }

    /// Indexed draws with arguments from a GPU buffer
    /// ([`DRAW_INDEXED_INDIRECT_ARGS_SIZE`](crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE) bytes each:
    /// build `indirect` with [`DrawIndirect::indexed`] or [`DrawIndirect::multi`] and a stride of
    /// at least 20) into the baked targets, as [`draw_indexed`](Self::draw_indexed) does, and wait
    /// (in browsers: queue only).
    pub fn draw_indexed_indirect(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        Device::finish(self.draw_indexed_indirect_submit(index_buffer, index_offset, format, indirect, push)?)
    }

    /// Queue indexed indirect draws without waiting.
    pub fn draw_indexed_indirect_submit(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<Fence> {
        self.indexed_one_shot(index_buffer, index_offset, format, |l| l.draw_indexed_indirect(self, indirect, push))
    }

    /// `draw_indexed_indirect` as a future.
    pub fn draw_indexed_indirect_async(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indirect: DrawIndirect<'_>, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_indexed_indirect_submit(index_buffer, index_offset, format, indirect, push))
    }

    /// Draw with arguments from a GPU buffer and wait (in browsers: queue only).
    pub fn draw_indirect(&self, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        Device::finish(self.draw_indirect_submit(indirect, push)?)
    }

    /// Queue an indirect draw without waiting.
    pub fn draw_indirect_submit(&self, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.draw_indirect(self, indirect, push))
    }

    /// `draw_indirect` as a future.
    pub fn draw_indirect_async(&self, indirect: DrawIndirect<'_>, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_indirect_submit(indirect, push))
    }

    /// Clear the render targets to `color` and the depth target to 1.0, then wait.
    pub fn clear(&self, color: [f32; 4]) -> Result<()> {
        Device::finish(self.clear_submit(color)?)
    }

    /// Queue a clear without waiting.
    pub fn clear_submit(&self, color: [f32; 4]) -> Result<Fence> {
        self.device.one_shot(|l| l.clear(self, color))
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
        let Some((class, slot)) = crate::named_slot(&self.reflection, name)? else { return Ok(()) };
        self.bind(class, slot, r)
    }

    fn bind(&self, class: BindingClass, index: u32, r: &Resource) -> Result<()> {
        self.device.alive()?;
        crate::view::check_bindable(class, r)?;
        // A heap pipeline's slots are its TLAS SRVs (`ComputeDesc::heap`).
        if self.heap.is_some() && !(class == BindingClass::Srv && r.inner.is_acceleration_structure()) {
            return Err(Error::Value("a pipeline using a DescriptorHeap has no slots to bind but TLAS SRVs: put the resource in the heap".into()));
        }
        self.bindings.bind(class, index, r.backend_impl(), || self.inner.bind(class, index, r.backend_impl()))
    }
}

/// The size of a density map: at least a texel, and a layer for each view of a multiview pass.
pub(crate) fn check_density_map(width: u32, height: u32, slices: u32) -> Result<()> {
    if width == 0 || height == 0 || slices == 0 {
        return Err(Error::Value("a density map has at least 1 x 1 texels and one layer".into()));
    }
    Ok(())
}
