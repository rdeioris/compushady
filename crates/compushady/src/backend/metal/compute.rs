use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use super::Gpu;
use super::bindless::{HeapTable, check_support, uses_heap};
use super::command_list::Residency;
use super::raytracing::MetalAccel;
use super::resource::MetalResource;
use crate::backend::{MSL_BUFFER_SIZES, MSL_HEAP_PUSH_CONSTANTS, MSL_MAX_BUFFERS, MSL_HEAP_RT_DISPATCH, MSL_RESOURCE_HEAP_BUFFER, ComputeDescImpl, ComputeImpl, ResourceImpl, SamplerImpl, msl_graphics as slots};
use crate::types::*;
use crate::{Error, Result};

pub struct MetalSampler {
    pub(crate) sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

unsafe impl Send for MetalSampler {}
unsafe impl Sync for MetalSampler {}

impl MetalSampler {
    /// Every field of `desc` (spec §6). Anisotropy is clamped to Metal's 1..=16, as Vulkan clamps
    /// it to the device maximum.
    pub fn new(gpu: &Gpu, desc: &SamplerDesc) -> Result<Self> {
        let address = |m| match m {
            AddressMode::Wrap => MTLSamplerAddressMode::Repeat,
            AddressMode::Mirror => MTLSamplerAddressMode::MirrorRepeat,
            AddressMode::Clamp => MTLSamplerAddressMode::ClampToEdge,
            AddressMode::Border => MTLSamplerAddressMode::ClampToBorderColor,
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
        d.setMipFilter(if desc.filter_mip == Filter::Linear { MTLSamplerMipFilter::Linear } else { MTLSamplerMipFilter::Nearest });
        d.setMaxAnisotropy(desc.anisotropy.clamp(1, 16) as usize);
        if let Some(op) = desc.compare {
            d.setCompareFunction(super::compare_function(op));
        }
        d.setLodMinClamp(desc.lod_min);
        d.setLodMaxClamp(desc.lod_max);
        d.setBorderColor(match desc.border {
            BorderColor::TransparentBlack => MTLSamplerBorderColor::TransparentBlack,
            BorderColor::OpaqueBlack => MTLSamplerBorderColor::OpaqueBlack,
            BorderColor::OpaqueWhite => MTLSamplerBorderColor::OpaqueWhite,
        });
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
/// heap (`MSL_HEAP_PUSH_CONSTANTS`, `MSL_RESOURCE_HEAP_BUFFER`), and the buffer sizes
/// (`MSL_BUFFER_SIZES`) take the one before them when the shader reads them.
const MAX_BUFFERS: usize = MSL_HEAP_PUSH_CONSTANTS as usize;
const MAX_TEXTURES: usize = 128;

pub(crate) type Slots = [Vec<Option<Arc<dyn ResourceImpl>>>; 3];

/// A pipeline's slots and the version last recorded from them: commands recorded between two
/// binds share one version instead of a copy each.
pub(crate) struct BoundSlots {
    slots: Slots,
    version: Option<Arc<MetalBindingVersion>>,
}

impl BoundSlots {
    pub fn new(slots: Slots) -> Self {
        Self { slots, version: None }
    }

    /// The version of the slots as they are now.
    pub fn snapshot(&mut self) -> Arc<MetalBindingVersion> {
        let slots = &self.slots;
        self.version.get_or_insert_with(|| Arc::new(MetalBindingVersion { slots: slots.clone() })).clone()
    }

    /// The slots, to change: later snapshots take a new version.
    pub fn slots_mut(&mut self) -> &mut Slots {
        self.version = None;
        &mut self.slots
    }
}

pub struct MetalCompute {
    gpu: Arc<Gpu>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    threads: MTLSize,
    resources: Mutex<BoundSlots>,
    /// By slot, holes as `None`.
    samplers: Vec<Option<Arc<dyn SamplerImpl>>>,
    push_size: u32,
    bindless: u32,
    /// The shader reads `ResourceDescriptorHeap` (see `bindless`).
    heap: bool,
    /// The shader reads buffer sizes (`GetDimensions`: SPIRV-Cross's `spvBufferSizeConstants`),
    /// bound at `MSL_BUFFER_SIZES`.
    sizes: bool,
    /// Dynamic constant buffers: CBV slots `0..dynamic` are bound at the operation's offsets.
    dynamic: usize,
}

unsafe impl Send for MetalCompute {}
unsafe impl Sync for MetalCompute {}

fn as_metal(r: &Arc<dyn ResourceImpl>) -> Result<Arc<dyn ResourceImpl>> {
    if r.as_any().downcast_ref::<MetalResource>().is_none() && r.as_any().downcast_ref::<MetalAccel>().is_none() {
        return Err(Error::Value("Expected a metal Resource object".into()));
    }
    Ok(r.clone())
}

/// The emulated RayTracer's dispatch size (`cs_rt_dimensions`, `b1023`): 16 inline bytes, or 16
/// bytes of a buffer the GPU wrote (dispatch_rays_indirect's patch slot) at an offset.
pub(crate) enum RayConstants<'a> {
    Inline([u32; 4]),
    Buffer(&'a ProtocolObject<dyn MTLBuffer>, usize),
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
        let sizes = super::bindless::uses_buffer_sizes(source);
        if heap && desc.bindless == 0 {
            return Err(Error::Value("shaders using ResourceDescriptorHeap need a bindless pipeline".into()));
        }
        if heap {
            check_support(&gpu)?;
        }
        super::check_int64_min_max(&gpu, source)?;
        let library = gpu
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| crate::shaders::msl_error(format!("unable to compile MSL: {}", e.localizedDescription())))?;
        let entry = shader.entry_point.clone().unwrap_or_else(|| "main0".into());
        let function = library
            .newFunctionWithName(&NSString::from_str(&entry))
            .ok_or_else(|| Error::Value(format!("MSL function '{entry}' not found")))?;
        let pipeline = gpu
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::Value(format!("unable to create metal ComputePipelineState: {}", e.localizedDescription())))?;
        let bindless = desc.bindless;
        // Holes stay unset: the MSL counts only the resources the shader has.
        let slots = |list: &[Option<Arc<dyn ResourceImpl>>]| -> Result<Vec<Option<Arc<dyn ResourceImpl>>>> {
            let mut v: Vec<_> = list.iter().map(|r| r.as_ref().map(as_metal).transpose()).collect::<Result<_>>()?;
            if bindless as usize > v.len() {
                v.resize(bindless as usize, None);
            }
            Ok(v)
        };
        let resources = [slots(desc.cbv)?, slots(desc.srv)?, slots(desc.uav)?];
        for s in desc.samplers.iter().flatten() {
            s.as_any().downcast_ref::<MetalSampler>().ok_or_else(|| Error::Value("Expected a metal Sampler object".into()))?;
        }
        Ok(Self {
            gpu,
            pipeline,
            threads: MTLSize { width: x as usize, height: y as usize, depth: z as usize },
            resources: Mutex::new(BoundSlots::new(resources)),
            samplers: desc.samplers.to_vec(),
            push_size: desc.push_size,
            bindless,
            heap,
            sizes,
            dynamic: desc.dynamic_cbv.len(),
        })
    }

    /// The pipeline reaches resources through bindless slots (or the heap).
    pub(crate) fn is_bindless(&self) -> bool {
        self.bindless > 0
    }

    /// Set the pipeline, `resources`, the samplers and the push constants on `enc`, then
    /// encode the work with `f`. `constants`: a constant buffer set inline right after the
    /// CBVs (the emulated RayTracer's dispatch size). `offsets`: the operation's dynamic
    /// constant buffer offsets (missing ones are 0), added to the view offsets of CBV slots
    /// `0..dynamic`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_into(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        constants: Option<RayConstants<'_>>,
        push: &[u8],
        offsets: &[u32],
        f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    ) -> Result<()> {
        if push.len() as u32 > self.push_size {
            return Err(Error::Value(format!("Invalid push constant size: {}, expected max {}", push.len(), self.push_size)));
        }
        let resources = &resources.slots;
        enc.setComputePipelineState(&self.pipeline);
        if self.heap {
            let table = HeapTable::new(&self.gpu, self.bindless, resources)?;
            unsafe { enc.setBuffer_offset_atIndex(Some(&table.buffer), 0, MSL_RESOURCE_HEAP_BUFFER as usize) };
            for r in &table.used {
                enc.useResource_usage(r, MTLResourceUsage::Read | MTLResourceUsage::Write);
            }
            let blases = table.blases(residency);
            for r in &blases {
                enc.useResource_usage(r, MTLResourceUsage::Read);
            }
            residency.keep.extend(table.used);
            residency.keep.extend(blases);
        }
        let (mut buffer_index, mut texture_index) = (0usize, 0usize);
        // With buffer sizes, their table takes the index after the buffers. Classic pipelines
        // number their buffers from 0 over every index (the shader compiler refuses more);
        // bindless ones keep the last two for the push constants and the heap.
        let max_buffers = if self.sizes {
            MSL_BUFFER_SIZES as usize
        } else if self.bindless == 0 {
            MSL_MAX_BUFFERS as usize
        } else {
            MAX_BUFFERS
        };
        // The size in bytes of the buffer at each index (a view's own), for `GetDimensions`.
        let mut sizes = [0u32; MSL_BUFFER_SIZES as usize];
        for (class, list) in resources.iter().enumerate() {
            if class == 1 {
                if let Some(c) = &constants {
                    // Heap shaders read them at a fixed index (the last CBV's).
                    let at = if self.heap { MSL_HEAP_RT_DISPATCH as usize } else { buffer_index };
                    match c {
                        RayConstants::Inline(v) => unsafe { enc.setBytes_length_atIndex(NonNull::new(v.as_ptr() as *mut _).unwrap(), 16, at) },
                        // `b` is `&&ProtocolObject<..>` here (matched through `&constants`): deref once.
                        RayConstants::Buffer(b, offset) => unsafe { enc.setBuffer_offset_atIndex(Some(*b), *offset, at) },
                    }
                    buffer_index += 1;
                }
            }
            for (i, slot) in list.iter().enumerate() {
                let Some(r) = slot else { continue };
                // Where slot `i` goes: heap shaders take the fixed slots of graphics shaders
                // (`msl_graphics`), other bindless pipelines index `i`, classic ones count the
                // buffers and textures they have. Bindless slots past the argument table are
                // only reachable through the heap.
                let mut buffer_at = || {
                    let index = if self.heap {
                        (i < slots::BUFFER_COUNT[class] as usize).then(|| slots::BUFFER_BASE[class] as usize + i)
                    } else if self.bindless > 0 {
                        Some(i)
                    } else {
                        buffer_index += 1;
                        Some(buffer_index - 1)
                    };
                    index.filter(|i| *i < max_buffers)
                };
                if let Some(a) = r.as_any().downcast_ref::<MetalAccel>() {
                    // Acceleration structures take a buffer slot.
                    if let Some(index) = buffer_at() {
                        a.bind(enc, index, residency);
                    }
                    continue;
                }
                let r = r.as_any().downcast_ref::<MetalResource>().unwrap();
                unsafe {
                    if let Some(t) = &r.texture {
                        let index = if self.heap {
                            (i < slots::TEXTURE_COUNT[class] as usize).then(|| slots::TEXTURE_BASE[class] as usize + i)
                        } else if self.bindless > 0 {
                            Some(i)
                        } else {
                            texture_index += 1;
                            Some(texture_index - 1)
                        };
                        if let Some(index) = index.filter(|i| *i < MAX_TEXTURES) {
                            enc.setTexture_atIndex(Some(t), index);
                        }
                    } else if let Some(b) = &r.buffer {
                        if let Some(index) = buffer_at() {
                            let dynamic = if class == 0 && i < self.dynamic { offsets.get(i).copied().unwrap_or(0) as u64 } else { 0 };
                            enc.setBuffer_offset_atIndex(Some(b), (r.buffer_offset() + dynamic) as usize, index);
                            if let Some(s) = sizes.get_mut(index) {
                                *s = r.info().size.min(u32::MAX as u64) as u32;
                            }
                        }
                    }
                }
            }
        }
        if self.sizes {
            // SPIRV-Cross indexes the table by buffer index (`spvBufferSizeConstants[n]`).
            unsafe { enc.setBytes_length_atIndex(NonNull::new(sizes.as_ptr() as *mut _).unwrap(), std::mem::size_of_val(&sizes), MSL_BUFFER_SIZES as usize) };
        }
        // Sequential, as the MSL numbers the samplers the shader has (by slot in heap shaders,
        // as graphics shaders).
        let samplers = self.samplers.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|s| (i, s)));
        for (n, (i, s)) in samplers.enumerate() {
            let s = s.as_any().downcast_ref::<MetalSampler>().unwrap();
            unsafe { enc.setSamplerState_atIndex(Some(&s.sampler), if self.heap { i } else { n }) };
        }
        if !push.is_empty() {
            // Push constants follow the last buffer (as the generated MSL expects), at a
            // fixed index in heap shaders.
            let index = if self.heap { MSL_HEAP_PUSH_CONSTANTS as usize } else { buffer_index };
            unsafe { enc.setBytes_length_atIndex(NonNull::new(push.as_ptr() as *mut _).unwrap(), push.len(), index) };
        }
        f(enc);
        Ok(())
    }

    /// Encode a dispatch of `groups` thread groups.
    pub(crate) fn encode_dispatch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        groups: [u32; 3],
        push: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        let [x, y, z] = groups;
        self.encode_into(enc, residency, resources, None, push, offsets, |enc| {
            enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: x as usize, height: y as usize, depth: z as usize }, self.threads)
        })
    }

    /// Encode a dispatch whose group counts are read from `args` at `offset`.
    pub(crate) fn encode_dispatch_indirect(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        args: &dyn ResourceImpl,
        offset: u64,
        push: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        let r = args.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        let buffer = r.buffer.clone().ok_or_else(|| Error::Value("Expected a Buffer object".into()))?;
        self.encode_into(enc, residency, resources, None, push, offsets, |enc| unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&buffer, offset as usize, self.threads)
        })
    }
}

/// A frozen copy of a pipeline's bindings (CBVs, SRVs, UAVs), recorded in command lists:
/// `bind` changes the pipeline's own table, never a version already taken.
pub(crate) struct MetalBindingVersion {
    pub slots: Slots,
}

impl MetalBindingVersion {
    /// Whether a bound resource is placed in a heap (untracked by Metal): `(touched, written)`.
    pub(crate) fn untracked(&self) -> (bool, bool) {
        let mut out = (false, false);
        for (class, list) in self.slots.iter().enumerate() {
            for r in list.iter().flatten() {
                if super::resource::is_untracked(r.as_ref()) {
                    out.0 = true;
                    out.1 |= class == 2;
                }
            }
        }
        out
    }
}

impl ComputeImpl for MetalCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.resources.lock().unwrap().snapshot()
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
        let list = &mut resources.slots_mut()[slot];
        if index as usize >= list.len() {
            return Err(Error::Value(format!("Invalid bind index {index} (max: {})", list.len() as i64 - 1)));
        }
        // A slot the MSL does not number (the core left it out, see `Device::metal_lists`): no
        // index to bind (the core refuses real holes before this).
        if self.bindless == 0 && list[index as usize].is_none() {
            return Ok(());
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

impl MetalRayTracer {
    pub(crate) fn compute(&self) -> &MetalCompute {
        &self.compute
    }

    /// Encode `size` rays: a dispatch covering them, with the size as inline constants.
    pub(crate) fn encode_rays(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        size: [u32; 3],
        push: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        let [x, y, z] = size;
        let t = self.compute.threads;
        let groups = MTLSize { width: (x as usize).div_ceil(t.width), height: (y as usize).div_ceil(t.height), depth: (z as usize).div_ceil(t.depth) };
        self.compute.encode_into(enc, residency, resources, Some(RayConstants::Inline([x, y, z, 0])), push, offsets, |enc| enc.dispatchThreadgroups_threadsPerThreadgroup(groups, t))
    }

    /// Encode rays whose size is read from `args` at `offset` (spec 2026-12-02 §4.3): the patch
    /// kernel writes the constants and the threadgroup counts into the 256-byte slot at
    /// `slot_offset`, then the emulated kernel runs with both from the slot. One encoder: compute
    /// encoders dispatch serially, and Metal tracks the slot (a tracked buffer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rays_indirect(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        args: &ProtocolObject<dyn MTLBuffer>,
        offset: u64,
        slot: &ProtocolObject<dyn MTLBuffer>,
        slot_offset: usize,
        push: &[u8],
        offsets: &[u32],
    ) -> Result<()> {
        let t = self.compute.threads;
        let patch = self.compute.gpu.rays_patch([t.width, t.height, t.depth])?;
        enc.setComputePipelineState(&patch);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(args), offset as usize, 0);
            enc.setBuffer_offset_atIndex(Some(slot), slot_offset, 1);
        }
        let one = MTLSize { width: 1, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        self.compute.encode_into(enc, residency, resources, Some(RayConstants::Buffer(slot, slot_offset)), push, offsets, |enc| unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(slot, slot_offset + 16, t)
        })
    }
}

impl crate::backend::RayTracerImpl for MetalRayTracer {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.compute.snapshot()
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.compute.bind(class, index, resource)
    }
}
