//! Graphics pipelines (Rasterizer) on Metal: a render pipeline drawing triangle lists into the
//! render targets, resources bound to both stages at the fixed slots of
//! [`msl_graphics`](crate::backend::msl_graphics).

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use super::Gpu;
use super::compute::MetalSampler;
use super::resource::MetalResource;
use crate::backend::msl_graphics as slots;
use crate::backend::{FenceImpl, RasterizerDescImpl, RasterizerImpl, ResourceImpl, SamplerImpl};
use crate::types::*;
use crate::{Error, Result};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

pub struct MetalRasterizer {
    gpu: Arc<Gpu>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    rtv: Vec<Texture>,
    dsv: Option<Texture>,
    resources: Mutex<[Vec<Option<Arc<dyn ResourceImpl>>>; 3]>,
    samplers: Vec<Arc<dyn SamplerImpl>>,
    push_size: u32,
    wireframe: bool,
    ccw: bool,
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

/// Check a resource fits its fixed slot.
fn check_slot(class: usize, index: usize, r: &Arc<dyn ResourceImpl>) -> Result<()> {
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
    pub fn new(gpu: Arc<Gpu>, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let rtv = desc.rtv.iter().map(|r| texture_of(r, "render targets")).collect::<Result<Vec<_>>>()?;
        let dsv = desc.dsv.map(|r| texture_of(r, "the depth target")).transpose()?;
        let b = &desc.bindings;
        let lists = [b.cbv, b.srv, b.uav];
        for (class, list) in lists.iter().enumerate() {
            for (i, r) in list.iter().enumerate() {
                check_slot(class, i, r)?;
            }
        }
        if b.samplers.len() as u32 > slots::SAMPLER_COUNT {
            return Err(Error::Value(format!("Metal graphics pipelines take at most {} samplers", slots::SAMPLER_COUNT)));
        }
        for s in b.samplers {
            s.as_any().downcast_ref::<MetalSampler>().ok_or_else(|| Error::Value("Expected a metal Sampler object".into()))?;
        }

        let pd = MTLRenderPipelineDescriptor::new();
        let (vf, ff) = (function(&gpu, vs, "vertex")?, function(&gpu, ps, "pixel")?);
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
        let dd = MTLDepthStencilDescriptor::new();
        if dsv.is_some() {
            dd.setDepthCompareFunction(MTLCompareFunction::Less);
            dd.setDepthWriteEnabled(true);
        }
        let depth_state = gpu.device.newDepthStencilStateWithDescriptor(&dd).ok_or_else(|| Error::Backend("unable to create the Metal depth state".into()))?;
        let resources = [b.cbv.iter().cloned().map(Some).collect(), b.srv.iter().cloned().map(Some).collect(), b.uav.iter().cloned().map(Some).collect()];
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
        })
    }

    /// A render pass over the targets: `clear` clears them, otherwise their contents are kept.
    fn pass(&self, clear: Option<([f32; 4], f32)>, f: impl FnOnce(&ProtocolObject<dyn MTLRenderCommandEncoder>)) -> Result<Arc<dyn FenceImpl>> {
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
        let fence = self.gpu.submit_async(|cb| {
            let enc = cb.renderCommandEncoderWithDescriptor(&rpd).ok_or_else(|| Error::Backend("unable to create a Metal render encoder".into()))?;
            f(&enc);
            enc.endEncoding();
            Ok(())
        })?;
        Ok(Arc::new(fence))
    }

    fn bind_all(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, push: &[u8]) {
        let resources = self.resources.lock().unwrap();
        for (class, list) in resources.iter().enumerate() {
            for (i, slot) in list.iter().enumerate() {
                let Some(r) = slot else { continue };
                let r = r.as_any().downcast_ref::<MetalResource>().unwrap();
                unsafe {
                    if let Some(t) = &r.texture {
                        let index = (slots::TEXTURE_BASE[class] as usize) + i;
                        enc.setVertexTexture_atIndex(Some(t), index);
                        enc.setFragmentTexture_atIndex(Some(t), index);
                    } else if let Some(b) = &r.buffer {
                        let index = (slots::BUFFER_BASE[class] as usize) + i;
                        enc.setVertexBuffer_offset_atIndex(Some(b), 0, index);
                        enc.setFragmentBuffer_offset_atIndex(Some(b), 0, index);
                    }
                }
            }
        }
        for (i, s) in self.samplers.iter().enumerate() {
            let s = s.as_any().downcast_ref::<MetalSampler>().unwrap();
            unsafe {
                enc.setVertexSamplerState_atIndex(Some(&s.sampler), i);
                enc.setFragmentSamplerState_atIndex(Some(&s.sampler), i);
            }
        }
        if !push.is_empty() {
            let ptr = NonNull::new(push.as_ptr() as *mut _).unwrap();
            unsafe {
                enc.setVertexBytes_length_atIndex(ptr, push.len(), slots::PUSH_CONSTANTS as usize);
                enc.setFragmentBytes_length_atIndex(ptr, push.len(), slots::PUSH_CONSTANTS as usize);
            }
        }
    }
}

impl RasterizerImpl for MetalRasterizer {
    fn draw_submit(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        if push.len() as u32 > self.push_size {
            return Err(Error::Value(format!("Invalid push constant size: {}, expected max {}", push.len(), self.push_size)));
        }
        self.pass(None, |enc| {
            enc.setRenderPipelineState(&self.pipeline);
            enc.setDepthStencilState(Some(&self.depth_state));
            enc.setCullMode(MTLCullMode::Back);
            enc.setFrontFacingWinding(if self.ccw { MTLWinding::CounterClockwise } else { MTLWinding::Clockwise });
            enc.setTriangleFillMode(if self.wireframe { MTLTriangleFillMode::Lines } else { MTLTriangleFillMode::Fill });
            self.bind_all(enc, push);
            if vertex_count > 0 && instance_count > 0 {
                unsafe {
                    enc.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::Triangle,
                        first_vertex as usize,
                        vertex_count as usize,
                        instance_count as usize,
                        first_instance as usize,
                    )
                };
            }
        })
    }

    fn draw_indirect_submit(
        &self,
        args: &dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&dyn ResourceImpl, u64)>,
        push: &[u8],
    ) -> Result<Arc<dyn FenceImpl>> {
        if push.len() as u32 > self.push_size {
            return Err(Error::Value(format!("Invalid push constant size: {}, expected max {}", push.len(), self.push_size)));
        }
        if count.is_some() {
            return Err(Error::Unsupported("indirect draw counts on Metal".into()));
        }
        let r = args.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        let buffer = r.buffer.clone().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))?;
        self.pass(None, |enc| {
            enc.setRenderPipelineState(&self.pipeline);
            enc.setDepthStencilState(Some(&self.depth_state));
            enc.setCullMode(MTLCullMode::Back);
            enc.setFrontFacingWinding(if self.ccw { MTLWinding::CounterClockwise } else { MTLWinding::Clockwise });
            enc.setTriangleFillMode(if self.wireframe { MTLTriangleFillMode::Lines } else { MTLTriangleFillMode::Fill });
            self.bind_all(enc, push);
            // MTLDrawPrimitivesIndirectArguments has the same layout as D3D12/Vulkan draws.
            for i in 0..draw_count as u64 {
                unsafe { enc.drawPrimitives_indirectBuffer_indirectBufferOffset(MTLPrimitiveType::Triangle, &buffer, (offset + i * stride as u64) as usize) };
            }
        })
    }

    fn clear_submit(&self, color: [f32; 4], depth: f32) -> Result<Arc<dyn FenceImpl>> {
        self.pass(Some((color, depth)), |_| {})
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        let class = match class {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => return Err(Error::Value("samplers cannot be rebound".into())),
        };
        check_slot(class, index as usize, resource)?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[class];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        Ok(())
    }
}
