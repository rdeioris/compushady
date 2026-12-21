//! Graphics pipelines (Rasterizer) on Metal: a render pipeline with the raster state of the
//! descriptor (blend, formats, topology class), drawing from a vertex shader or from object and
//! mesh shaders, resources bound to every stage at the fixed slots of
//! [`msl_graphics`](crate::backend::msl_graphics). Depth-stencil state comes from the device's
//! cache; primitive type, cull mode and depth bias are set on the encoder at every draw.

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use super::{Gpu, mtl_format};
use super::bindless::{HeapTable, check_support, uses_heap};
use super::command_list::Residency;
use super::timestamps::Attachment;
use super::compute::{BoundSlots, MetalBindingVersion, MetalSampler, Slots};
use super::raytracing::MetalAccel;
use super::resource::{MetalResource, is_untracked};
use crate::backend::msl_graphics as slots;
use crate::backend::{MSL_BUFFER_SIZES, MSL_RESOURCE_HEAP_BUFFER, RasterizerDescImpl, RasterizerImpl, ResourceImpl, SamplerImpl};
use crate::render_pass::VertexSlot;
use crate::types::*;
use crate::{AttributeFormat, BlendFactor, BlendOp, CompareOp, CullMode, DepthBias, Error, Format, IndexFormat, Result, Topology};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

pub struct MetalRasterizer {
    gpu: Arc<Gpu>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// From the device cache (`Gpu::depth_state`).
    depth_stencil: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    primitive: MTLPrimitiveType,
    cull: MTLCullMode,
    bias: DepthBias,
    rtv: Vec<Texture>,
    dsv: Option<Texture>,
    resources: Mutex<BoundSlots>,
    /// By slot, holes as `None`.
    samplers: Vec<Option<Arc<dyn SamplerImpl>>>,
    push_size: u32,
    wireframe: bool,
    depth_clamp: bool,
    ccw: bool,
    /// The buffer index of each vertex buffer slot.
    vertex: Vec<usize>,
    /// Mesh pipelines: threads per object (if any) and per mesh threadgroup.
    mesh: Option<(Option<MTLSize>, MTLSize)>,
    /// Bindless slots per class (0 = classic binding).
    bindless: u32,
    /// A stage reads `ResourceDescriptorHeap` (see `bindless`).
    heap: bool,
    /// A stage reads buffer sizes (`GetDimensions`), bound at `MSL_BUFFER_SIZES` for every stage.
    sizes: bool,
    /// Dynamic constant buffers: CBV slots `0..dynamic` are bound at the operation's offsets.
    dynamic: usize,
    /// A target is placed in a heap (untracked by Metal).
    targets_untracked: bool,
    /// The views of a draw (above 1: multiview, each primitive amplified into that many
    /// slices of the pass's targets).
    views: u32,
}

/// The geometry stages of a graphics pipeline.
#[derive(Clone, Copy)]
pub enum GraphicsStages<'a> {
    Vertex(&'a ShaderBlob),
    /// Optional object (amplification) shader and mesh shader.
    Mesh(Option<&'a ShaderBlob>, &'a ShaderBlob),
}

/// The threadgroup size Metal needs at draw time (from the shader's numthreads).
fn threads(blob: &ShaderBlob, stage: &str) -> Result<MTLSize> {
    let [x, y, z] = blob.workgroup_size;
    if x == 0 || y == 0 || z == 0 {
        return Err(Error::Value(format!("the {stage} shader blob has no threadgroup size (workgroup_size)")));
    }
    Ok(MTLSize { width: x as usize, height: y as usize, depth: z as usize })
}

unsafe impl Send for MetalRasterizer {}
unsafe impl Sync for MetalRasterizer {}

fn blend_factor(f: BlendFactor) -> MTLBlendFactor {
    match f {
        BlendFactor::Zero => MTLBlendFactor::Zero,
        BlendFactor::One => MTLBlendFactor::One,
        BlendFactor::Src => MTLBlendFactor::SourceColor,
        BlendFactor::OneMinusSrc => MTLBlendFactor::OneMinusSourceColor,
        BlendFactor::SrcAlpha => MTLBlendFactor::SourceAlpha,
        BlendFactor::OneMinusSrcAlpha => MTLBlendFactor::OneMinusSourceAlpha,
        BlendFactor::Dst => MTLBlendFactor::DestinationColor,
        BlendFactor::OneMinusDst => MTLBlendFactor::OneMinusDestinationColor,
        BlendFactor::DstAlpha => MTLBlendFactor::DestinationAlpha,
        BlendFactor::OneMinusDstAlpha => MTLBlendFactor::OneMinusDestinationAlpha,
        BlendFactor::SrcAlphaSaturated => MTLBlendFactor::SourceAlphaSaturated,
        BlendFactor::Constant => MTLBlendFactor::BlendColor,
        BlendFactor::OneMinusConstant => MTLBlendFactor::OneMinusBlendColor,
        BlendFactor::Src1 => MTLBlendFactor::Source1Color,
        BlendFactor::OneMinusSrc1 => MTLBlendFactor::OneMinusSource1Color,
        BlendFactor::Src1Alpha => MTLBlendFactor::Source1Alpha,
        BlendFactor::OneMinusSrc1Alpha => MTLBlendFactor::OneMinusSource1Alpha,
    }
}

fn blend_op(op: BlendOp) -> MTLBlendOperation {
    match op {
        BlendOp::Add => MTLBlendOperation::Add,
        BlendOp::Subtract => MTLBlendOperation::Subtract,
        BlendOp::ReverseSubtract => MTLBlendOperation::ReverseSubtract,
        BlendOp::Min => MTLBlendOperation::Min,
        BlendOp::Max => MTLBlendOperation::Max,
    }
}

/// The primitive type of the draws and the pipeline's topology class.
fn topology(t: Topology) -> (MTLPrimitiveType, MTLPrimitiveTopologyClass) {
    match t {
        Topology::TriangleList => (MTLPrimitiveType::Triangle, MTLPrimitiveTopologyClass::Triangle),
        Topology::TriangleStrip => (MTLPrimitiveType::TriangleStrip, MTLPrimitiveTopologyClass::Triangle),
        Topology::LineList => (MTLPrimitiveType::Line, MTLPrimitiveTopologyClass::Line),
        Topology::LineStrip => (MTLPrimitiveType::LineStrip, MTLPrimitiveTopologyClass::Line),
        Topology::PointList => (MTLPrimitiveType::Point, MTLPrimitiveTopologyClass::Point),
    }
}

fn cull_mode(c: CullMode) -> MTLCullMode {
    match c {
        CullMode::None => MTLCullMode::None,
        CullMode::Front => MTLCullMode::Front,
        CullMode::Back => MTLCullMode::Back,
    }
}

pub(crate) fn index_type(f: IndexFormat) -> MTLIndexType {
    match f {
        IndexFormat::U16 => MTLIndexType::UInt16,
        IndexFormat::U32 => MTLIndexType::UInt32,
    }
}

fn format_name(f: Format) -> String {
    f.name().map_or_else(|| format!("{f:?}"), str::to_string)
}

/// Set the colour attachments (formats, blending, write masks) of a pipeline descriptor and
/// return its depth format. Metal has no format query: the integer formats are the ones that
/// cannot blend (and every Metal colour format can be a render target).
fn set_targets(colors: &MTLRenderPipelineColorAttachmentDescriptorArray, state: &crate::raster_state::RasterState) -> Result<Option<MTLPixelFormat>> {
    for (i, (f, b)) in state.rtv_formats.iter().zip(&state.blend).enumerate() {
        let name = format_name(*f);
        let format = mtl_format(*f).filter(|_| !f.is_depth()).ok_or_else(|| Error::Value(format!("{name} cannot be a render target")))?;
        let a = unsafe { colors.objectAtIndexedSubscript(i) };
        a.setPixelFormat(format);
        if !b.is_disabled() {
            if name.ends_with("UINT") || name.ends_with("SINT") {
                return Err(Error::Value(format!("{name} render targets cannot blend")));
            }
            a.setBlendingEnabled(true);
            a.setSourceRGBBlendFactor(blend_factor(b.color.src));
            a.setDestinationRGBBlendFactor(blend_factor(b.color.dst));
            a.setRgbBlendOperation(blend_op(b.color.op));
            a.setSourceAlphaBlendFactor(blend_factor(b.alpha.src));
            a.setDestinationAlphaBlendFactor(blend_factor(b.alpha.dst));
            a.setAlphaBlendOperation(blend_op(b.alpha.op));
        }
        // compushady's R, G, B, A bits are 1, 2, 4, 8; Metal's are 8, 4, 2, 1.
        let m = b.write_mask.0 as usize;
        a.setWriteMask(MTLColorWriteMask((m & 1) << 3 | (m & 2) << 1 | (m & 4) >> 1 | (m & 8) >> 3));
    }
    state.dsv_format.map(|f| mtl_format(f).filter(|_| f.is_depth()).ok_or_else(|| Error::Value(format!("{} cannot be a depth target", format_name(f))))).transpose()
}

fn function(gpu: &Gpu, blob: &ShaderBlob, stage: &str) -> Result<Retained<ProtocolObject<dyn MTLFunction>>> {
    if blob.binary_type != ShaderBinaryType::Msl {
        return Err(Error::Value(format!("the metal backend expects MSL shaders, got {:?}", blob.binary_type)));
    }
    let source = std::str::from_utf8(&blob.code).map_err(|_| Error::Value("MSL source must be UTF-8".into()))?;
    super::check_int64_min_max(gpu, source)?;
    let library = gpu
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(source), None)
        .map_err(|e| crate::shaders::msl_error(format!("unable to compile the {stage} shader MSL: {}", e.localizedDescription())))?;
    let entry = blob.entry_point.clone().unwrap_or_else(|| "main0".into());
    library.newFunctionWithName(&NSString::from_str(&entry)).ok_or_else(|| Error::Value(format!("{stage} shader function '{entry}' not found")))
}

fn texture_of(r: &Arc<dyn ResourceImpl>, what: &str) -> Result<Texture> {
    r.as_any()
        .downcast_ref::<MetalResource>()
        .and_then(|r| r.texture.clone())
        .ok_or_else(|| Error::Value(format!("{what} must be a metal Texture2D")))
}

fn msl_uses_heap(blob: &ShaderBlob) -> bool {
    std::str::from_utf8(&blob.code).is_ok_and(uses_heap)
}

fn msl_uses_sizes(blob: &ShaderBlob) -> bool {
    std::str::from_utf8(&blob.code).is_ok_and(super::bindless::uses_buffer_sizes)
}

/// Check a resource fits its fixed slot (bindless: its heap slot; the fixed slots it fits are
/// also bound for classic registers). A TLAS takes an SRV buffer slot, outside mesh pipelines.
fn check_slot(class: usize, index: usize, r: &Arc<dyn ResourceImpl>, bindless: u32, mesh: bool) -> Result<()> {
    if bindless > 0 {
        r.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        if index as u32 >= bindless {
            return Err(Error::Value(format!("invalid bindless index {index} (max {})", bindless - 1)));
        }
        return Ok(());
    }
    let max = if let Some(a) = r.as_any().downcast_ref::<MetalAccel>() {
        if class != 1 || !a.is_tlas() {
            return Err(Error::Value("only a TLAS can be bound to a pipeline, as an SRV".into()));
        }
        if mesh {
            return Err(Error::Unsupported("acceleration structures in mesh pipelines on Metal".into()));
        }
        slots::BUFFER_COUNT[class]
    } else {
        let m = r.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        if m.texture.is_some() { slots::TEXTURE_COUNT[class] } else { slots::BUFFER_COUNT[class] }
    };
    if index as u32 >= max {
        let class = ["CBV", "SRV", "UAV"][class];
        return Err(Error::Value(format!("Invalid {class} index {index}: Metal graphics pipelines take at most {max} of them")));
    }
    Ok(())
}

/// The buffer indices the functions of the MSL `source` name (`[[buffer(n)]]`).
fn used_buffers(source: &str) -> u32 {
    let index = |s: &str| s[..s.find(')')?].trim().parse::<u32>().ok().filter(|i| *i < 31);
    source.split("buffer(").skip(1).filter_map(index).fold(0, |used, i| used | 1 << i)
}

/// The buffer index each vertex buffer slot takes. Metal has 31 indices per stage, all of them
/// given to a class by [`msl_graphics`](crate::backend::msl_graphics): vertex buffers take, from
/// the last, those the vertex shader does not read, and are bound after the resources.
fn vertex_indices(slots: usize, vs: &ShaderBlob) -> Result<Vec<usize>> {
    let used = std::str::from_utf8(&vs.code).map_or(0, used_buffers);
    let free: Vec<usize> = (0..31).rev().filter(|i| used & (1 << i) == 0).take(slots).collect();
    if free.len() < slots {
        return Err(Error::Unsupported(format!("{slots} vertex buffers on Metal with a vertex shader that leaves {} of the 31 buffer indices free", free.len())));
    }
    Ok(free)
}

fn attribute_format(f: AttributeFormat) -> MTLVertexFormat {
    use AttributeFormat as F;
    match f {
        F::Float32 => MTLVertexFormat::Float,
        F::Float32x2 => MTLVertexFormat::Float2,
        F::Float32x3 => MTLVertexFormat::Float3,
        F::Float32x4 => MTLVertexFormat::Float4,
        F::Float16x2 => MTLVertexFormat::Half2,
        F::Float16x4 => MTLVertexFormat::Half4,
        F::Snorm16x2 => MTLVertexFormat::Short2Normalized,
        F::Snorm16x4 => MTLVertexFormat::Short4Normalized,
        F::Unorm16x2 => MTLVertexFormat::UShort2Normalized,
        F::Unorm16x4 => MTLVertexFormat::UShort4Normalized,
        F::Snorm8x4 => MTLVertexFormat::Char4Normalized,
        F::Unorm8x4 => MTLVertexFormat::UChar4Normalized,
        F::Uint8x4 => MTLVertexFormat::UChar4,
        F::Uint32 => MTLVertexFormat::UInt,
        F::Uint32x2 => MTLVertexFormat::UInt2,
        F::Uint32x3 => MTLVertexFormat::UInt3,
        F::Uint32x4 => MTLVertexFormat::UInt4,
        F::Sint32 => MTLVertexFormat::Int,
        F::Sint32x2 => MTLVertexFormat::Int2,
        F::Sint32x3 => MTLVertexFormat::Int3,
        F::Sint32x4 => MTLVertexFormat::Int4,
    }
}

/// The vertex fetch of `slots`, whose buffers are bound at `indices`.
fn vertex_descriptor(slots: &[VertexSlot], indices: &[usize]) -> Result<Retained<MTLVertexDescriptor>> {
    let d = MTLVertexDescriptor::vertexDescriptor();
    for (s, index) in slots.iter().zip(indices) {
        let Some(end) = s.attributes.iter().map(|a| a.offset + a.format.size()).max() else { continue };
        for a in &s.attributes {
            if a.location > 30 {
                return Err(Error::Unsupported(format!("vertex attribute location {} on Metal (at most 30)", a.location)));
            }
            unsafe {
                let m = d.attributes().objectAtIndexedSubscript(a.location as usize);
                m.setFormat(attribute_format(a.format));
                m.setOffset(a.offset as usize);
                m.setBufferIndex(*index);
            }
        }
        unsafe {
            let l = d.layouts().objectAtIndexedSubscript(*index);
            // Stride 0: every vertex (or instance) reads the same bytes.
            if s.stride == 0 {
                l.setStride(end as usize);
                l.setStepFunction(MTLVertexStepFunction::Constant);
                l.setStepRate(0);
            } else {
                l.setStride(s.stride as usize);
                l.setStepFunction(if s.per_instance { MTLVertexStepFunction::PerInstance } else { MTLVertexStepFunction::PerVertex });
            }
        }
    }
    Ok(d)
}

impl MetalRasterizer {
    pub fn new(gpu: Arc<Gpu>, geometry: GraphicsStages<'_>, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let rtv = desc.rtv.iter().map(|r| texture_of(r, "render targets")).collect::<Result<Vec<_>>>()?;
        let targets_untracked = desc.rtv.iter().chain(desc.dsv).any(|r| is_untracked(r.as_ref()));
        let dsv = desc.dsv.map(|r| texture_of(r, "the depth target")).transpose()?;
        let b = &desc.bindings;
        let lists = [b.cbv, b.srv, b.uav];
        let mesh = matches!(geometry, GraphicsStages::Mesh(..));
        for (class, list) in lists.iter().enumerate() {
            for (i, r) in list.iter().enumerate() {
                let Some(r) = r else { continue };
                check_slot(class, i, r, b.bindless, mesh)?;
            }
        }
        let heap = msl_uses_heap(ps)
            || match geometry {
                GraphicsStages::Vertex(vs) => msl_uses_heap(vs),
                GraphicsStages::Mesh(a, ms) => a.is_some_and(msl_uses_heap) || msl_uses_heap(ms),
            };
        if heap && b.bindless == 0 {
            return Err(Error::Value("shaders using ResourceDescriptorHeap need a bindless pipeline".into()));
        }
        if heap {
            check_support(&gpu)?;
        }
        let sizes = msl_uses_sizes(ps)
            || match geometry {
                GraphicsStages::Vertex(vs) => msl_uses_sizes(vs),
                GraphicsStages::Mesh(a, ms) => a.is_some_and(msl_uses_sizes) || msl_uses_sizes(ms),
            };

        if b.samplers.len() as u32 > slots::SAMPLER_COUNT {
            return Err(Error::Value(format!("Metal graphics pipelines take at most {} samplers", slots::SAMPLER_COUNT)));
        }
        for s in b.samplers.iter().flatten() {
            s.as_any().downcast_ref::<MetalSampler>().ok_or_else(|| Error::Value("Expected a metal Sampler object".into()))?;
        }

        let state = desc.state;
        let vertex = match geometry {
            GraphicsStages::Vertex(vs) => vertex_indices(state.vertex.len(), vs)?,
            GraphicsStages::Mesh(..) => Vec::new(),
        };
        let ff = function(&gpu, ps, "pixel")?;
        let (pipeline, mesh) = match geometry {
            GraphicsStages::Vertex(vs) => {
                let pd = MTLRenderPipelineDescriptor::new();
                let vf = function(&gpu, vs, "vertex")?;
                pd.setVertexFunction(Some(&vf));
                if !vertex.is_empty() {
                    pd.setVertexDescriptor(Some(&*vertex_descriptor(&state.vertex, &vertex)?));
                }
                pd.setFragmentFunction(Some(&ff));
                if let Some(d) = set_targets(&pd.colorAttachments(), state)? {
                    pd.setDepthAttachmentPixelFormat(d);
                    if super::has_stencil(d) {
                        pd.setStencilAttachmentPixelFormat(d);
                    }
                }
                unsafe { pd.setInputPrimitiveTopology(topology(state.topology).1) };
                pd.setRasterSampleCount(state.samples.max(1) as usize);
                pd.setAlphaToCoverageEnabled(state.alpha_to_coverage);
                if state.views > 1 {
                    // Multiview: the draws amplify each primitive once per view (`prepare`).
                    unsafe { pd.setMaxVertexAmplificationCount(state.views as usize) };
                }
                let pipeline = gpu
                    .device
                    .newRenderPipelineStateWithDescriptor_error(&pd)
                    .map_err(|e| Error::Value(format!("unable to create the Metal render pipeline: {}", e.localizedDescription())))?;
                (pipeline, None)
            }
            GraphicsStages::Mesh(amplification, ms) => {
                let pd = MTLMeshRenderPipelineDescriptor::new();
                let object_threads = amplification.map(|a| threads(a, "amplification")).transpose()?;
                let mesh_threads = threads(ms, "mesh")?;
                let mf = function(&gpu, ms, "mesh")?;
                unsafe {
                    if let Some(a) = amplification {
                        let of = function(&gpu, a, "amplification")?;
                        pd.setObjectFunction(Some(&of));
                        // The payload size is not reflected: the largest Metal allows.
                        pd.setPayloadMemoryLength(16384);
                    }
                    pd.setMeshFunction(Some(&mf));
                    pd.setFragmentFunction(Some(&ff));
                }
                unsafe { pd.setRasterSampleCount(state.samples.max(1) as usize) };
                pd.setAlphaToCoverageEnabled(state.alpha_to_coverage);
                // Mesh pipelines are TriangleList (the core checks it): no topology class.
                if let Some(d) = set_targets(&pd.colorAttachments(), state)? {
                    pd.setDepthAttachmentPixelFormat(d);
                    if super::has_stencil(d) {
                        pd.setStencilAttachmentPixelFormat(d);
                    }
                }
                let pipeline = gpu
                    .device
                    .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&pd, MTLPipelineOption::None, None)
                    .map_err(|e| Error::Value(format!("unable to create the Metal mesh render pipeline: {}", e.localizedDescription())))?;
                (pipeline, Some((object_threads, mesh_threads)))
            }
        };
        let depth_stencil = match state.dsv_format {
            Some(_) => gpu.depth_state(state.depth.compare, state.depth.write)?,
            None => gpu.depth_state(CompareOp::Always, false)?,
        };
        // Holes stay unset (fixed slots per class: nothing reads them).
        let slots = |list: &[Option<Arc<dyn ResourceImpl>>]| -> Vec<Option<Arc<dyn ResourceImpl>>> {
            let mut v: Vec<_> = list.to_vec();
            if v.len() < b.bindless as usize {
                v.resize(b.bindless as usize, None);
            }
            v
        };
        let resources = [slots(b.cbv), slots(b.srv), slots(b.uav)];
        Ok(Self {
            gpu,
            pipeline,
            depth_stencil,
            primitive: topology(state.topology).0,
            cull: cull_mode(state.cull),
            bias: state.depth.bias,
            rtv,
            dsv,
            resources: Mutex::new(BoundSlots::new(resources)),
            samplers: b.samplers.to_vec(),
            push_size: b.push_size,
            wireframe: desc.wireframe,
            depth_clamp: state.depth_clamp,
            ccw: desc.ccw,
            mesh,
            bindless: b.bindless,
            heap,
            sizes,
            dynamic: b.dynamic_cbv.len(),
            targets_untracked,
            views: state.views.max(1),
            vertex,
        })
    }

    /// Pipeline, depth and rasterizer state of a draw, then the resources.
    fn prepare(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, resources: &Slots, push: &[u8], offsets: &[u32], residency: &mut Residency<'_>) {
        enc.setRenderPipelineState(&self.pipeline);
        enc.setDepthStencilState(Some(&self.depth_stencil));
        enc.setCullMode(self.cull);
        enc.setFrontFacingWinding(if self.ccw { MTLWinding::CounterClockwise } else { MTLWinding::Clockwise });
        enc.setTriangleFillMode(if self.wireframe { MTLTriangleFillMode::Lines } else { MTLTriangleFillMode::Fill });
        enc.setDepthClipMode(if self.depth_clamp { MTLDepthClipMode::Clamp } else { MTLDepthClipMode::Clip });
        // A clamp matters only with a bias (as on Vulkan, where bias is otherwise disabled).
        let b = self.bias;
        let clamp = if b.constant != 0 || b.slope != 0.0 { b.clamp } else { 0.0 };
        enc.setDepthBias_slopeScale_clamp(b.constant as f32, b.slope, clamp);
        if self.views > 1 {
            // Multiview: view `i` of every primitive goes to slice `i` of the pass's targets (the
            // vertex function leaves the slice at 0) and reads `i` as its `[[amplification_id]]`.
            // Every pipeline of such a pass has the pass's views (the core checks it), and the
            // others never amplify, so nothing has to set the count back.
            let mappings: Vec<MTLVertexAmplificationViewMapping> = (0..self.views).map(|i| MTLVertexAmplificationViewMapping { viewportArrayIndexOffset: 0, renderTargetArrayIndexOffset: i }).collect();
            unsafe { enc.setVertexAmplificationCount_viewMappings(mappings.len(), mappings.as_ptr()) };
        }
        self.bind_all(enc, resources, push, offsets, residency);
    }

    fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size {
            return Err(Error::Value(format!("Invalid push constant size: {}, expected max {}", push.len(), self.push_size)));
        }
        Ok(())
    }

    fn mesh_threads(&self) -> Result<(MTLSize, MTLSize)> {
        let (object, mesh) = self.mesh.ok_or_else(|| Error::Value("not a mesh pipeline".into()))?;
        // Without an object shader its threadgroup size is ignored.
        Ok((object.unwrap_or(MTLSize { width: 1, height: 1, depth: 1 }), mesh))
    }

    /// The pipeline reaches resources through bindless slots (or the heap).
    pub(crate) fn is_bindless(&self) -> bool {
        self.bindless > 0
    }

    /// A render or depth target is placed in a heap (untracked by Metal).
    pub(crate) fn targets_untracked(&self) -> bool {
        self.targets_untracked
    }

    /// The render stages of this pipeline (for fence waits and updates).
    fn stages(&self) -> MTLRenderStages {
        if self.mesh.is_some() { MTLRenderStages::Object | MTLRenderStages::Mesh | MTLRenderStages::Fragment } else { MTLRenderStages::Vertex | MTLRenderStages::Fragment }
    }

    /// Check a draw and gather what it needs, before anything is encoded.
    fn plan<'a>(&self, resources: &'a MetalBindingVersion, op: RenderOp<'_>, push: &[u8], offsets: &'a [u32], index: Option<&IndexBinding>) -> Result<Planned<'a>> {
        self.check_push(push)?;
        let mesh_threads = match op {
            RenderOp::Mesh { .. } | RenderOp::MeshIndirect { .. } => Some(self.mesh_threads()?),
            _ => None,
        };
        let indirect = match op {
            RenderOp::DrawIndirect { args, count, .. } | RenderOp::MeshIndirect { args, count, .. } | RenderOp::DrawIndexedIndirect { args, count, .. } => {
                if count {
                    let what = match op {
                        RenderOp::MeshIndirect { .. } => "indirect mesh dispatch counts",
                        RenderOp::DrawIndexedIndirect { .. } => "indexed indirect draw counts",
                        _ => "indirect draw counts",
                    };
                    return Err(Error::Unsupported(format!("{what} on Metal")));
                }
                let r = args.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
                Some(r.buffer.clone().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))?)
            }
            _ => None,
        };
        if matches!(op, RenderOp::DrawIndexed { .. } | RenderOp::DrawIndexedIndirect { .. }) && index.is_none() {
            return Err(Error::Value("indexed draws need an index buffer (set_index_buffer in the pass)".into()));
        }
        let heap = if self.heap { Some(HeapTable::new(&self.gpu, self.bindless, &resources.slots)?) } else { None };
        Ok(Planned { resources: &resources.slots, offsets, indirect, mesh_threads, heap })
    }

    /// Encode a planned draw on `enc` (the encoder of a render pass, or of a pass of its own).
    fn encode_draw(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        residency: &mut Residency<'_>,
        planned: Planned<'_>,
        op: RenderOp<'_>,
        push: &[u8],
        index: Option<&IndexBinding>,
        vertex: &VertexBindings,
    ) {
        if let Some(table) = planned.heap {
            self.bind_heap(enc, table, residency);
        }
        self.prepare(enc, planned.resources, push, planned.offsets, residency);
        // After the resources: one bound at an index the vertex shader does not read may have it.
        for (at, b) in self.vertex.iter().zip(vertex) {
            if let Some(b) = b {
                unsafe { enc.setVertexBuffer_offset_atIndex(Some(&b.buffer), b.offset, *at) };
            }
        }
        let primitive = self.primitive;
        match op {
            RenderOp::Clear { .. } => {}
            RenderOp::Draw { vertices, instances, first_vertex, first_instance } => {
                if vertices > 0 && instances > 0 {
                    unsafe { enc.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(primitive, first_vertex as usize, vertices as usize, instances as usize, first_instance as usize) };
                }
            }
            RenderOp::DrawIndirect { offset, draw_count, stride, .. } => {
                let buffer = planned.indirect.as_ref().unwrap();
                // MTLDrawPrimitivesIndirectArguments has the same layout as D3D12/Vulkan draws.
                for i in 0..draw_count as u64 {
                    unsafe { enc.drawPrimitives_indirectBuffer_indirectBufferOffset(primitive, buffer, (offset + i * stride as u64) as usize) };
                }
            }
            RenderOp::DrawIndexed { indices, instances, first_index, base_vertex, first_instance } => {
                let ib = index.unwrap();
                if indices > 0 && instances > 0 {
                    unsafe {
                        enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            primitive,
                            indices as usize,
                            ib.format,
                            &ib.buffer,
                            ib.offset + first_index as usize * ib.size,
                            instances as usize,
                            base_vertex as isize,
                            first_instance as usize,
                        )
                    };
                }
            }
            RenderOp::DrawIndexedIndirect { offset, draw_count, stride, .. } => {
                let ib = index.unwrap();
                let buffer = planned.indirect.as_ref().unwrap();
                // MTLDrawIndexedPrimitivesIndirectArguments: the D3D12/Vulkan layout (first index
                // relative to the index buffer offset).
                for i in 0..draw_count as u64 {
                    unsafe {
                        enc.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                            primitive,
                            ib.format,
                            &ib.buffer,
                            ib.offset,
                            buffer,
                            (offset + i * stride as u64) as usize,
                        )
                    };
                }
            }
            RenderOp::Mesh { groups: [x, y, z] } => {
                let (object, mesh) = planned.mesh_threads.unwrap();
                if x > 0 && y > 0 && z > 0 {
                    let groups = MTLSize { width: x as usize, height: y as usize, depth: z as usize };
                    enc.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(groups, object, mesh);
                }
            }
            RenderOp::MeshIndirect { offset, draw_count, stride, .. } => {
                let (object, mesh) = planned.mesh_threads.unwrap();
                let buffer = planned.indirect.as_ref().unwrap();
                // MTLDispatchThreadgroupsIndirectArguments: 3 x u32, the D3D12/Vulkan layout.
                for i in 0..draw_count as u64 {
                    unsafe {
                        enc.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                            buffer,
                            (offset + i * stride as u64) as usize,
                            object,
                            mesh,
                        )
                    };
                }
            }
        }
    }

    /// Encode a draw in an open render pass (`enc`: its targets, viewport, scissor and blend
    /// constant), with the pass's index buffer for indexed draws.
    pub(crate) fn encode_in_pass(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        op: RenderOp<'_>,
        push: &[u8],
        offsets: &[u32],
        index: Option<&IndexBinding>,
        vertex: &VertexBindings,
    ) -> Result<()> {
        if matches!(op, RenderOp::Clear { .. }) {
            return Err(Error::Value("a clear is not a draw of a render pass".into()));
        }
        let planned = self.plan(resources, op, push, offsets, index)?;
        self.encode_draw(enc, residency, planned, op, push, index, vertex);
        Ok(())
    }

    /// Encode `op` in a render pass of its own on `cb`, over the pipeline's targets (a clear
    /// clears them, other operations keep their contents). With `fence`, the pass waits for it
    /// before its first stage and updates it after its last. `label` names the encoder; it
    /// takes the timestamp `samples` of the list.
    pub(crate) fn encode_pass(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        residency: &mut Residency<'_>,
        resources: Option<&MetalBindingVersion>,
        op: RenderOp<'_>,
        push: &[u8],
        offsets: &[u32],
        fence: Option<&ProtocolObject<dyn MTLFence>>,
        label: Option<&str>,
        samples: Option<&Attachment>,
    ) -> Result<()> {
        // Everything that can fail runs before the encoder exists.
        if self.rtv.is_empty() && self.dsv.is_none() {
            return Err(Error::Value("a pipeline with target formats only draws in render passes".into()));
        }
        let clear = match op {
            RenderOp::Clear { color, depth } => Some((color, depth)),
            _ => None,
        };
        let planned = match (resources, clear) {
            (_, Some(_)) => None,
            (Some(r), None) => Some(self.plan(r, op, push, offsets, None)?),
            (None, None) => return Err(Error::Value("a draw needs the pipeline's bindings".into())),
        };

        let rpd = MTLRenderPassDescriptor::new();
        for (i, t) in self.rtv.iter().enumerate() {
            let a = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(i) };
            a.setTexture(Some(t));
            a.setStoreAction(MTLStoreAction::Store);
            match clear {
                Some((c, _)) => {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearColor(MTLClearColor { red: c[0] as f64, green: c[1] as f64, blue: c[2] as f64, alpha: c[3] as f64 });
                }
                None => a.setLoadAction(MTLLoadAction::Load),
            }
        }
        if let Some(d) = &self.dsv {
            let a = rpd.depthAttachment();
            a.setTexture(Some(d));
            a.setStoreAction(MTLStoreAction::Store);
            match clear {
                Some((_, depth)) => {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearDepth(depth as f64);
                }
                None => a.setLoadAction(MTLLoadAction::Load),
            }
            // The stencil plane is kept by draws (the stencil test is off) and cleared to 0 by the
            // baked clear, as on D3D12 and Vulkan.
            if super::has_stencil(d.pixelFormat()) {
                let s = rpd.stencilAttachment();
                s.setTexture(Some(d));
                s.setStoreAction(MTLStoreAction::Store);
                match clear {
                    Some(_) => {
                        s.setLoadAction(MTLLoadAction::Clear);
                        s.setClearStencil(0);
                    }
                    None => s.setLoadAction(MTLLoadAction::Load),
                }
            }
        }
        if clear.is_some() {
            // A clear covers every array layer of the targets (draws render to layer 0).
            let layers = self.rtv.iter().chain(&self.dsv).filter(|t| t.textureType() == MTLTextureType::Type2DArray).map(|t| t.arrayLength()).max();
            if let Some(layers) = layers {
                rpd.setRenderTargetArrayLength(layers);
            }
        }
        if let Some(a) = samples {
            super::command_list::sample_render(&rpd, a);
        }
        let enc = cb.renderCommandEncoderWithDescriptor(&rpd).ok_or_else(|| Error::Backend("unable to create a Metal render encoder".into()))?;
        enc.setLabel(label.map(NSString::from_str).as_deref());
        if let Some(f) = fence {
            enc.waitForFence_beforeStages(f, self.stages());
        }
        // The encoder's defaults are the whole target and a zero blend constant.
        if let Some(planned) = planned {
            self.encode_draw(&enc, residency, planned, op, push, None, &VertexBindings::default());
        }
        if let Some(f) = fence {
            enc.updateFence_afterStages(f, MTLRenderStages::Fragment);
        }
        enc.endEncoding();
        Ok(())
    }

    /// The `ResourceDescriptorHeap` table, for every stage.
    fn bind_heap(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, table: HeapTable, residency: &mut Residency<'_>) {
        let index = MSL_RESOURCE_HEAP_BUFFER as usize;
        let stages = unsafe {
            if self.mesh.is_some() {
                enc.setObjectBuffer_offset_atIndex(Some(&table.buffer), 0, index);
                enc.setMeshBuffer_offset_atIndex(Some(&table.buffer), 0, index);
                MTLRenderStages::Object | MTLRenderStages::Mesh | MTLRenderStages::Fragment
            } else {
                enc.setVertexBuffer_offset_atIndex(Some(&table.buffer), 0, index);
                MTLRenderStages::Vertex | MTLRenderStages::Fragment
            }
        };
        unsafe { enc.setFragmentBuffer_offset_atIndex(Some(&table.buffer), 0, index) };
        for r in &table.used {
            enc.useResource_usage_stages(r, MTLResourceUsage::Read | MTLResourceUsage::Write, stages);
        }
        let blases = table.blases(residency);
        for r in &blases {
            enc.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
        }
        residency.keep.extend(table.used);
        residency.keep.extend(blases);
    }

    fn bind_all(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, resources: &Slots, push: &[u8], offsets: &[u32], residency: &mut Residency<'_>) {
        let mesh = self.mesh.is_some();
        // The size in bytes of the buffer at each fixed index (a view's own), for `GetDimensions`.
        let mut sizes = [0u32; MSL_BUFFER_SIZES as usize];
        for (class, list) in resources.iter().enumerate() {
            for (i, slot) in list.iter().enumerate() {
                let Some(r) = slot else { continue };
                if let Some(a) = r.as_any().downcast_ref::<MetalAccel>() {
                    // A TLAS SRV (never bindless, never mesh: check_slot) takes a buffer slot.
                    a.bind_render(enc, (slots::BUFFER_BASE[class] as usize) + i, residency);
                    continue;
                }
                let r = r.as_any().downcast_ref::<MetalResource>().unwrap();
                // Bindless slots past the fixed ones are only reachable through the heap.
                let fixed = if r.texture.is_some() { slots::TEXTURE_COUNT[class] } else { slots::BUFFER_COUNT[class] };
                if i as u32 >= fixed {
                    continue;
                }
                unsafe {
                    if let Some(t) = &r.texture {
                        let index = (slots::TEXTURE_BASE[class] as usize) + i;
                        if mesh {
                            enc.setObjectTexture_atIndex(Some(t), index);
                            enc.setMeshTexture_atIndex(Some(t), index);
                        } else {
                            enc.setVertexTexture_atIndex(Some(t), index);
                        }
                        enc.setFragmentTexture_atIndex(Some(t), index);
                    } else if let Some(b) = &r.buffer {
                        let index = (slots::BUFFER_BASE[class] as usize) + i;
                        let dynamic = if class == 0 && i < self.dynamic { offsets.get(i).copied().unwrap_or(0) as u64 } else { 0 };
                        let offset = (r.buffer_offset() + dynamic) as usize;
                        if mesh {
                            enc.setObjectBuffer_offset_atIndex(Some(b), offset, index);
                            enc.setMeshBuffer_offset_atIndex(Some(b), offset, index);
                        } else {
                            enc.setVertexBuffer_offset_atIndex(Some(b), offset, index);
                        }
                        enc.setFragmentBuffer_offset_atIndex(Some(b), offset, index);
                        if let Some(s) = sizes.get_mut(index) {
                            *s = r.info().size.min(u32::MAX as u64) as u32;
                        }
                    }
                }
            }
        }
        for (i, s) in self.samplers.iter().enumerate() {
            let Some(s) = s else { continue };
            let s = s.as_any().downcast_ref::<MetalSampler>().unwrap();
            unsafe {
                if mesh {
                    enc.setObjectSamplerState_atIndex(Some(&s.sampler), i);
                    enc.setMeshSamplerState_atIndex(Some(&s.sampler), i);
                } else {
                    enc.setVertexSamplerState_atIndex(Some(&s.sampler), i);
                }
                enc.setFragmentSamplerState_atIndex(Some(&s.sampler), i);
            }
        }
        if self.sizes {
            // SPIRV-Cross indexes the table by buffer index (`spvBufferSizeConstants[n]`).
            let ptr = NonNull::new(sizes.as_ptr() as *mut _).unwrap();
            let (len, index) = (std::mem::size_of_val(&sizes), MSL_BUFFER_SIZES as usize);
            unsafe {
                if mesh {
                    enc.setObjectBytes_length_atIndex(ptr, len, index);
                    enc.setMeshBytes_length_atIndex(ptr, len, index);
                } else {
                    enc.setVertexBytes_length_atIndex(ptr, len, index);
                }
                enc.setFragmentBytes_length_atIndex(ptr, len, index);
            }
        }
        if !push.is_empty() {
            let ptr = NonNull::new(push.as_ptr() as *mut _).unwrap();
            unsafe {
                if mesh {
                    enc.setObjectBytes_length_atIndex(ptr, push.len(), slots::PUSH_CONSTANTS as usize);
                    enc.setMeshBytes_length_atIndex(ptr, push.len(), slots::PUSH_CONSTANTS as usize);
                } else {
                    enc.setVertexBytes_length_atIndex(ptr, push.len(), slots::PUSH_CONSTANTS as usize);
                }
                enc.setFragmentBytes_length_atIndex(ptr, push.len(), slots::PUSH_CONSTANTS as usize);
            }
        }
    }
}

/// What a draw needs besides the encoder, checked before anything is encoded.
struct Planned<'a> {
    resources: &'a Slots,
    /// The operation's dynamic constant buffer offsets.
    offsets: &'a [u32],
    indirect: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    mesh_threads: Option<(MTLSize, MTLSize)>,
    heap: Option<HeapTable>,
}

/// The index buffer of a render pass (`Op::SetIndexBuffer`): Metal has no bind call, every
/// indexed draw names it.
pub(crate) struct IndexBinding {
    pub buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Bytes.
    pub offset: usize,
    pub format: MTLIndexType,
    /// Bytes per index.
    pub size: usize,
    /// Placed in a heap (untracked by Metal).
    pub untracked: bool,
}

/// A vertex buffer of a render pass (`Op::SetVertexBuffer`): the pipeline that draws says at
/// which index.
#[derive(Clone)]
pub(crate) struct VertexBinding {
    pub buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Bytes.
    pub offset: usize,
    /// Placed in a heap (untracked by Metal).
    pub untracked: bool,
}

/// By slot.
pub(crate) type VertexBindings = [Option<VertexBinding>; crate::raster_state::MAX_VERTEX_BUFFERS];

/// A graphics operation: in a render pass, or in a render pass of its own (not the indexed draws).
#[derive(Clone, Copy)]
pub(crate) enum RenderOp<'a> {
    Draw { vertices: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    /// `count`: a count buffer was given (unsupported on Metal).
    DrawIndirect { args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: bool },
    DrawIndexed { indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32 },
    DrawIndexedIndirect { args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: bool },
    Mesh { groups: [u32; 3] },
    MeshIndirect { args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: bool },
    Clear { color: [f32; 4], depth: f32 },
}

impl RasterizerImpl for MetalRasterizer {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.resources.lock().unwrap().snapshot()
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        let class = match class {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => return Err(Error::Value("samplers cannot be rebound".into())),
        };
        check_slot(class, index as usize, resource, self.bindless, self.mesh.is_some())?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources.slots_mut()[class];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        Ok(())
    }
}
