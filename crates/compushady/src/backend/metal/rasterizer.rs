//! Graphics pipelines (Rasterizer) on Metal: a render pipeline drawing triangle lists into the
//! render targets (from a vertex shader, or from object and mesh shaders), resources bound to
//! every stage at the fixed slots of [`msl_graphics`](crate::backend::msl_graphics).

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use super::Gpu;
use super::bindless::{HeapTable, check_support, uses_heap};
use super::command_list::Residency;
use super::compute::{MetalBindingVersion, MetalSampler, Slots};
use super::resource::{MetalResource, is_untracked};
use crate::backend::msl_graphics as slots;
use crate::backend::{MSL_RESOURCE_HEAP_BUFFER, RasterizerDescImpl, RasterizerImpl, ResourceImpl, SamplerImpl};
use crate::types::*;
use crate::{Error, Result};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

pub struct MetalRasterizer {
    gpu: Arc<Gpu>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    rtv: Vec<Texture>,
    dsv: Option<Texture>,
    resources: Mutex<Slots>,
    samplers: Vec<Arc<dyn SamplerImpl>>,
    push_size: u32,
    wireframe: bool,
    ccw: bool,
    /// Mesh pipelines: threads per object (if any) and per mesh threadgroup.
    mesh: Option<(Option<MTLSize>, MTLSize)>,
    /// Bindless slots per class (0 = classic binding).
    bindless: u32,
    /// A stage reads `ResourceDescriptorHeap` (see `bindless`).
    heap: bool,
    /// A target is placed in a heap (untracked by Metal).
    targets_untracked: bool,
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

fn function(gpu: &Gpu, blob: &ShaderBlob, stage: &str) -> Result<Retained<ProtocolObject<dyn MTLFunction>>> {
    if blob.binary_type != ShaderBinaryType::Msl {
        return Err(Error::Value(format!("the metal backend expects MSL shaders, got {:?}", blob.binary_type)));
    }
    let source = std::str::from_utf8(&blob.code).map_err(|_| Error::Value("MSL source must be UTF-8".into()))?;
    let library = gpu
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(source), None)
        .map_err(|e| Error::Value(format!("unable to compile the {stage} shader MSL: {}", e.localizedDescription())))?;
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

/// Check a resource fits its fixed slot (bindless: its heap slot; the fixed slots it fits are
/// also bound for classic registers).
fn check_slot(class: usize, index: usize, r: &Arc<dyn ResourceImpl>, bindless: u32) -> Result<()> {
    if bindless > 0 {
        r.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        if index as u32 >= bindless {
            return Err(Error::Value(format!("invalid bindless index {index} (max {})", bindless - 1)));
        }
        return Ok(());
    }
    let m = r
        .as_any()
        .downcast_ref::<MetalResource>()
        .ok_or_else(|| Error::Value("Expected a metal Resource object (acceleration structures cannot be bound to a Rasterizer on Metal)".into()))?;
    let max = if m.texture.is_some() { slots::TEXTURE_COUNT[class] } else { slots::BUFFER_COUNT[class] };
    if index as u32 >= max {
        let class = ["CBV", "SRV", "UAV"][class];
        return Err(Error::Value(format!("Invalid {class} index {index}: Metal graphics pipelines take at most {max} of them")));
    }
    Ok(())
}

impl MetalRasterizer {
    pub fn new(gpu: Arc<Gpu>, geometry: GraphicsStages<'_>, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let rtv = desc.rtv.iter().map(|r| texture_of(r, "render targets")).collect::<Result<Vec<_>>>()?;
        let targets_untracked = desc.rtv.iter().chain(desc.dsv).any(|r| is_untracked(r.as_ref()));
        let dsv = desc.dsv.map(|r| texture_of(r, "the depth target")).transpose()?;
        let b = &desc.bindings;
        let lists = [b.cbv, b.srv, b.uav];
        for (class, list) in lists.iter().enumerate() {
            for (i, r) in list.iter().enumerate() {
                check_slot(class, i, r, b.bindless)?;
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

        if b.samplers.len() as u32 > slots::SAMPLER_COUNT {
            return Err(Error::Value(format!("Metal graphics pipelines take at most {} samplers", slots::SAMPLER_COUNT)));
        }
        for s in b.samplers {
            s.as_any().downcast_ref::<MetalSampler>().ok_or_else(|| Error::Value("Expected a metal Sampler object".into()))?;
        }

        let ff = function(&gpu, ps, "pixel")?;
        let (pipeline, mesh) = match geometry {
            GraphicsStages::Vertex(vs) => {
                let pd = MTLRenderPipelineDescriptor::new();
                let vf = function(&gpu, vs, "vertex")?;
                pd.setVertexFunction(Some(&vf));
                pd.setFragmentFunction(Some(&ff));
                for (i, t) in rtv.iter().enumerate() {
                    unsafe { pd.colorAttachments().objectAtIndexedSubscript(i) }.setPixelFormat(t.pixelFormat());
                }
                if let Some(d) = &dsv {
                    pd.setDepthAttachmentPixelFormat(d.pixelFormat());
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
                for (i, t) in rtv.iter().enumerate() {
                    unsafe { pd.colorAttachments().objectAtIndexedSubscript(i) }.setPixelFormat(t.pixelFormat());
                }
                if let Some(d) = &dsv {
                    pd.setDepthAttachmentPixelFormat(d.pixelFormat());
                }
                let pipeline = gpu
                    .device
                    .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&pd, MTLPipelineOption::None, None)
                    .map_err(|e| Error::Value(format!("unable to create the Metal mesh render pipeline: {}", e.localizedDescription())))?;
                (pipeline, Some((object_threads, mesh_threads)))
            }
        };
        let dd = MTLDepthStencilDescriptor::new();
        if dsv.is_some() {
            dd.setDepthCompareFunction(MTLCompareFunction::Less);
            dd.setDepthWriteEnabled(true);
        }
        let depth_state = gpu.device.newDepthStencilStateWithDescriptor(&dd).ok_or_else(|| Error::Backend("unable to create the Metal depth state".into()))?;
        let slots = |list: &[Arc<dyn ResourceImpl>]| -> Vec<Option<Arc<dyn ResourceImpl>>> {
            let mut v: Vec<_> = list.iter().cloned().map(Some).collect();
            if v.len() < b.bindless as usize {
                v.resize(b.bindless as usize, None);
            }
            v
        };
        let resources = [slots(b.cbv), slots(b.srv), slots(b.uav)];
        Ok(Self {
            gpu,
            pipeline,
            depth_state,
            rtv,
            dsv,
            resources: Mutex::new(resources),
            samplers: b.samplers.to_vec(),
            push_size: b.push_size,
            wireframe: desc.wireframe,
            ccw: desc.ccw,
            mesh,
            bindless: b.bindless,
            heap,
            targets_untracked,
        })
    }

    /// Pipeline, depth and rasterizer state of a pass, then the resources.
    fn prepare(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, resources: &Slots, push: &[u8]) {
        enc.setRenderPipelineState(&self.pipeline);
        enc.setDepthStencilState(Some(&self.depth_state));
        enc.setCullMode(MTLCullMode::Back);
        enc.setFrontFacingWinding(if self.ccw { MTLWinding::CounterClockwise } else { MTLWinding::Clockwise });
        enc.setTriangleFillMode(if self.wireframe { MTLTriangleFillMode::Lines } else { MTLTriangleFillMode::Fill });
        self.bind_all(enc, resources, push);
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

    /// Encode `op` in a render pass of its own on `cb`, over the pipeline's targets (a clear
    /// clears them, other operations keep their contents). With `fence`, the pass waits for it
    /// before its first stage and updates it after its last.
    pub(crate) fn encode_pass(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        residency: &mut Residency<'_>,
        resources: Option<&MetalBindingVersion>,
        op: RenderOp<'_>,
        push: &[u8],
        fence: Option<&ProtocolObject<dyn MTLFence>>,
    ) -> Result<()> {
        // Everything that can fail runs before the encoder exists.
        let clear = match op {
            RenderOp::Clear { color, depth } => Some((color, depth)),
            _ => None,
        };
        let empty: Slots = Default::default();
        let resources = match (resources, clear) {
            (Some(r), _) => &r.slots,
            (None, Some(_)) => &empty,
            (None, None) => return Err(Error::Value("a draw needs the pipeline's bindings".into())),
        };
        self.check_push(push)?;
        let mesh_threads = match op {
            RenderOp::Mesh { .. } | RenderOp::MeshIndirect { .. } => Some(self.mesh_threads()?),
            _ => None,
        };
        let indirect = match op {
            RenderOp::DrawIndirect { args, count, .. } | RenderOp::MeshIndirect { args, count, .. } => {
                if count {
                    let what = if mesh_threads.is_some() { "indirect mesh dispatch counts" } else { "indirect draw counts" };
                    return Err(Error::Unsupported(format!("{what} on Metal")));
                }
                let r = args.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
                Some(r.buffer.clone().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))?)
            }
            _ => None,
        };
        let heap = if self.heap && clear.is_none() { Some(HeapTable::new(&self.gpu, self.bindless, resources)?) } else { None };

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
        }
        if clear.is_some() {
            // A clear covers every array layer of the targets (draws render to layer 0).
            let layers = self.rtv.iter().chain(&self.dsv).filter(|t| t.textureType() == MTLTextureType::Type2DArray).map(|t| t.arrayLength()).max();
            if let Some(layers) = layers {
                rpd.setRenderTargetArrayLength(layers);
            }
        }
        let enc = cb.renderCommandEncoderWithDescriptor(&rpd).ok_or_else(|| Error::Backend("unable to create a Metal render encoder".into()))?;
        if let Some(f) = fence {
            enc.waitForFence_beforeStages(f, self.stages());
        }
        if let Some(table) = heap {
            self.bind_heap(&enc, table, residency);
        }
        match op {
            RenderOp::Clear { .. } => {}
            RenderOp::Draw { vertices, instances, first_vertex, first_instance } => {
                self.prepare(&enc, resources, push);
                if vertices > 0 && instances > 0 {
                    unsafe {
                        enc.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            MTLPrimitiveType::Triangle,
                            first_vertex as usize,
                            vertices as usize,
                            instances as usize,
                            first_instance as usize,
                        )
                    };
                }
            }
            RenderOp::DrawIndirect { offset, draw_count, stride, .. } => {
                self.prepare(&enc, resources, push);
                let buffer = indirect.as_ref().unwrap();
                // MTLDrawPrimitivesIndirectArguments has the same layout as D3D12/Vulkan draws.
                for i in 0..draw_count as u64 {
                    unsafe { enc.drawPrimitives_indirectBuffer_indirectBufferOffset(MTLPrimitiveType::Triangle, buffer, (offset + i * stride as u64) as usize) };
                }
            }
            RenderOp::Mesh { groups: [x, y, z] } => {
                self.prepare(&enc, resources, push);
                let (object, mesh) = mesh_threads.unwrap();
                if x > 0 && y > 0 && z > 0 {
                    let groups = MTLSize { width: x as usize, height: y as usize, depth: z as usize };
                    enc.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(groups, object, mesh);
                }
            }
            RenderOp::MeshIndirect { offset, draw_count, stride, .. } => {
                self.prepare(&enc, resources, push);
                let (object, mesh) = mesh_threads.unwrap();
                let buffer = indirect.as_ref().unwrap();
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
        residency.keep.extend(table.used);
    }

    fn bind_all(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, resources: &Slots, push: &[u8]) {
        let mesh = self.mesh.is_some();
        for (class, list) in resources.iter().enumerate() {
            for (i, slot) in list.iter().enumerate() {
                let Some(r) = slot else { continue };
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
                        if mesh {
                            enc.setObjectBuffer_offset_atIndex(Some(b), 0, index);
                            enc.setMeshBuffer_offset_atIndex(Some(b), 0, index);
                        } else {
                            enc.setVertexBuffer_offset_atIndex(Some(b), 0, index);
                        }
                        enc.setFragmentBuffer_offset_atIndex(Some(b), 0, index);
                    }
                }
            }
        }
        for (i, s) in self.samplers.iter().enumerate() {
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

/// A graphics operation recorded in a render pass of its own.
#[derive(Clone, Copy)]
pub(crate) enum RenderOp<'a> {
    Draw { vertices: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    /// `count`: a count buffer was given (unsupported on Metal).
    DrawIndirect { args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: bool },
    Mesh { groups: [u32; 3] },
    MeshIndirect { args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: bool },
    Clear { color: [f32; 4], depth: f32 },
}

impl RasterizerImpl for MetalRasterizer {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        Arc::new(MetalBindingVersion { slots: self.resources.lock().unwrap().clone() })
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        let class = match class {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => return Err(Error::Value("samplers cannot be rebound".into())),
        };
        check_slot(class, index as usize, resource, self.bindless)?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[class];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        Ok(())
    }
}
