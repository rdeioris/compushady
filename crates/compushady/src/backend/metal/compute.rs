use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use super::Gpu;
use super::bindless::{HeapTable, check_support, uses_heap};
use super::raytracing::MetalAccel;
use super::resource::MetalResource;
use crate::backend::{MSL_HEAP_PUSH_CONSTANTS, MSL_RESOURCE_HEAP_BUFFER, ComputeDescImpl, ComputeImpl, FenceImpl, ResourceImpl, SamplerImpl};
use crate::types::*;
use crate::{Error, Result};

pub struct MetalSampler {
    pub(crate) sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

unsafe impl Send for MetalSampler {}
unsafe impl Sync for MetalSampler {}

impl MetalSampler {
    pub fn new(gpu: &Gpu, desc: &SamplerDesc) -> Result<Self> {
        let address = |m| match m {
            AddressMode::Wrap => MTLSamplerAddressMode::Repeat,
            AddressMode::Mirror => MTLSamplerAddressMode::MirrorRepeat,
            AddressMode::Clamp => MTLSamplerAddressMode::ClampToEdge,
        };
        let filter = |f| match f {
            Filter::Point => MTLSamplerMinMagFilter::Nearest,
            Filter::Linear => MTLSamplerMinMagFilter::Linear,
        };
        let d = MTLSamplerDescriptor::new();
        d.setNormalizedCoordinates(true);
        d.setSAddressMode(address(desc.address_mode_u));
        d.setTAddressMode(address(desc.address_mode_v));
        d.setRAddressMode(address(desc.address_mode_w));
        d.setMinFilter(filter(desc.filter_min));
        d.setMagFilter(filter(desc.filter_mag));
        // Mipmapped textures: nearest level, as D3D12 (MIP_POINT) and Vulkan (NEAREST) samplers.
        d.setMipFilter(MTLSamplerMipFilter::Nearest);
        let sampler = gpu.device.newSamplerStateWithDescriptor(&d).ok_or_else(|| Error::Sampler("unable to create metal Sampler".into()))?;
        Ok(Self { sampler })
    }
}

impl SamplerImpl for MetalSampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Argument table sizes for bindless slots: the last two buffers are the push constants and the
/// heap (`MSL_HEAP_PUSH_CONSTANTS`, `MSL_RESOURCE_HEAP_BUFFER`).
const MAX_BUFFERS: usize = MSL_HEAP_PUSH_CONSTANTS as usize;
const MAX_TEXTURES: usize = 128;

type Slots = [Vec<Option<Arc<dyn ResourceImpl>>>; 3];

pub struct MetalCompute {
    gpu: Arc<Gpu>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    threads: MTLSize,
    resources: Mutex<Slots>,
    samplers: Vec<Arc<dyn SamplerImpl>>,
    push_size: u32,
    bindless: u32,
    /// The shader reads `ResourceDescriptorHeap` (see `bindless`).
    heap: bool,
}

unsafe impl Send for MetalCompute {}
unsafe impl Sync for MetalCompute {}

fn as_metal(r: &Arc<dyn ResourceImpl>) -> Result<Arc<dyn ResourceImpl>> {
    if r.as_any().downcast_ref::<MetalResource>().is_none() && r.as_any().downcast_ref::<MetalAccel>().is_none() {
        return Err(Error::Value("Expected a metal Resource object".into()));
    }
    Ok(r.clone())
}

impl MetalCompute {
    pub fn new(gpu: Arc<Gpu>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        if shader.binary_type != ShaderBinaryType::Msl {
            return Err(Error::Value(format!("the metal backend expects MSL shaders, got {:?}", shader.binary_type)));
        }
        let [x, y, z] = shader.workgroup_size;
        if x * y * z == 0 {
            return Err(Error::Value("MSL shaders need their threadgroup size (numthreads)".into()));
        }
        let source = std::str::from_utf8(&shader.code).map_err(|_| Error::Value("MSL source must be UTF-8".into()))?;
        let heap = uses_heap(source);
        if heap && desc.bindless == 0 {
            return Err(Error::Value("shaders using ResourceDescriptorHeap need a bindless pipeline".into()));
        }
        if heap {
            check_support(&gpu)?;
        }
        let library = gpu
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| Error::Value(format!("unable to compile MSL: {}", e.localizedDescription())))?;
        let entry = shader.entry_point.clone().unwrap_or_else(|| "main0".into());
        let function = library
            .newFunctionWithName(&NSString::from_str(&entry))
            .ok_or_else(|| Error::Value(format!("MSL function '{entry}' not found")))?;
        let pipeline = gpu
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::Value(format!("unable to create metal ComputePipelineState: {}", e.localizedDescription())))?;
        let bindless = desc.bindless;
        let slots = |list: &[Arc<dyn ResourceImpl>]| -> Result<Vec<Option<Arc<dyn ResourceImpl>>>> {
            let mut v: Vec<_> = list.iter().map(|r| as_metal(r).map(Some)).collect::<Result<_>>()?;
            if bindless as usize > v.len() {
                v.resize(bindless as usize, None);
            }
            Ok(v)
        };
        let resources = [slots(desc.cbv)?, slots(desc.srv)?, slots(desc.uav)?];
        for s in desc.samplers {
            s.as_any().downcast_ref::<MetalSampler>().ok_or_else(|| Error::Value("Expected a metal Sampler object".into()))?;
        }
        Ok(Self {
            gpu,
            pipeline,
            threads: MTLSize { width: x as usize, height: y as usize, depth: z as usize },
            resources: Mutex::new(resources),
            samplers: desc.samplers.to_vec(),
            push_size: desc.push_size,
            bindless,
            heap,
        })
    }

    fn encode(&self, push: &[u8], f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>)) -> Result<Arc<dyn FenceImpl>> {
        self.encode_with(push, None, f)
    }

    /// `constants`: a constant buffer set inline right after the CBVs (the emulated
    /// RayTracer's dispatch size).
    fn encode_with(&self, push: &[u8], constants: Option<[u32; 4]>, f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>)) -> Result<Arc<dyn FenceImpl>> {
        if push.len() as u32 > self.push_size {
            return Err(Error::Value(format!("Invalid push constant size: {}, expected max {}", push.len(), self.push_size)));
        }
        let resources = self.resources.lock().unwrap().clone();
        let fence = self.gpu.submit_async(|cb| {
            let enc = cb.computeCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal compute encoder".into()))?;
            enc.setComputePipelineState(&self.pipeline);
            if self.heap {
                let table = HeapTable::new(&self.gpu, self.bindless, &resources)?;
                unsafe { enc.setBuffer_offset_atIndex(Some(&table.buffer), 0, MSL_RESOURCE_HEAP_BUFFER as usize) };
                for r in &table.used {
                    enc.useResource_usage(r, MTLResourceUsage::Read | MTLResourceUsage::Write);
                }
                table.keep_alive(cb);
            }
            let (mut buffer_index, mut texture_index) = (0usize, 0usize);
            for (class, list) in resources.iter().enumerate() {
                if class == 1 {
                    if let Some(c) = &constants {
                        unsafe { enc.setBytes_length_atIndex(NonNull::new(c.as_ptr() as *mut _).unwrap(), 16, buffer_index) };
                        buffer_index += 1;
                    }
                }
                for (i, slot) in list.iter().enumerate() {
                    let Some(r) = slot else { continue };
                    if let Some(a) = r.as_any().downcast_ref::<MetalAccel>() {
                        // Acceleration structures take a buffer slot.
                        let index = if self.bindless > 0 { i } else { buffer_index };
                        buffer_index += 1;
                        if index < MAX_BUFFERS {
                            a.bind(&enc, index);
                        }
                        continue;
                    }
                    let r = r.as_any().downcast_ref::<MetalResource>().unwrap();
                    unsafe {
                        if let Some(t) = &r.texture {
                            let index = if self.bindless > 0 { i } else { texture_index };
                            texture_index += 1;
                            // Bindless slots past the argument table are only reachable
                            // through the heap.
                            if index < MAX_TEXTURES {
                                enc.setTexture_atIndex(Some(t), index);
                            }
                        } else if let Some(b) = &r.buffer {
                            let index = if self.bindless > 0 { i } else { buffer_index };
                            buffer_index += 1;
                            if index < MAX_BUFFERS {
                                enc.setBuffer_offset_atIndex(Some(b), 0, index);
                            }
                        }
                    }
                }
            }
            for (i, s) in self.samplers.iter().enumerate() {
                let s = s.as_any().downcast_ref::<MetalSampler>().unwrap();
                unsafe { enc.setSamplerState_atIndex(Some(&s.sampler), i) };
            }
            if !push.is_empty() {
                // Push constants follow the last buffer (as the generated MSL expects), at a
                // fixed index in heap shaders.
                let index = if self.heap { MSL_HEAP_PUSH_CONSTANTS as usize } else { buffer_index };
                unsafe { enc.setBytes_length_atIndex(NonNull::new(push.as_ptr() as *mut _).unwrap(), push.len(), index) };
            }
            f(&enc);
            enc.endEncoding();
            Ok(())
        })?;
        Ok(Arc::new(fence))
    }
}

impl ComputeImpl for MetalCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        std::sync::Arc::new(())
    }
    fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.dispatch_submit(x, y, z, push)?.wait()
    }

    fn dispatch_indirect(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()> {
        self.dispatch_indirect_submit(args, offset, push)?.wait()
    }

    fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        self.encode(push, |enc| enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: x as usize, height: y as usize, depth: z as usize }, self.threads))
    }

    fn dispatch_indirect_submit(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        let r = args.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        let buffer = r.buffer.clone().ok_or_else(|| Error::Value("Expected a Buffer object".into()))?;
        self.encode(push, |enc| unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&buffer, offset as usize, self.threads)
        })
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        let slot = match class {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => return Err(Error::Value("samplers cannot be rebound".into())),
        };
        let r = as_metal(resource)?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[slot];
        if index as usize >= list.len() {
            return Err(Error::Value(format!("Invalid bind index {index} (max: {})", list.len() as i64 - 1)));
        }
        list[index as usize] = Some(r);
        Ok(())
    }
}

/// A ray tracing pipeline emulated by a compute shader (see `shaders::rt_emulation`).
pub struct MetalRayTracer {
    compute: MetalCompute,
}

impl MetalRayTracer {
    pub fn new(gpu: Arc<Gpu>, library: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        Ok(Self { compute: MetalCompute::new(gpu, library, desc)? })
    }
}

impl crate::backend::RayTracerImpl for MetalRayTracer {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        std::sync::Arc::new(())
    }
    fn dispatch_rays_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        let t = self.compute.threads;
        let groups = MTLSize { width: (x as usize).div_ceil(t.width), height: (y as usize).div_ceil(t.height), depth: (z as usize).div_ceil(t.depth) };
        self.compute.encode_with(push, Some([x, y, z, 0]), |enc| enc.dispatchThreadgroups_threadsPerThreadgroup(groups, t))
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.compute.bind(class, index, resource)
    }
}
