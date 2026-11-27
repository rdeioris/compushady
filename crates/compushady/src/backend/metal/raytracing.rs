//! Metal acceleration structures: BLAS (triangles, bounding boxes) and TLAS (instances).
//!
//! Instances use user IDs: the low 24 bits are `InstanceID()`, the high 8 bits the instance's hit
//! group offset (read by the emulated `RayTracer`; the MSL generated for inline ray queries masks
//! them away). Bound as SRVs they take a `[[buffer(n)]]` slot, and every BLAS of a bound TLAS is
//! made resident with `useResource`.

use std::any::Any;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::*;

use super::Gpu;
use super::resource::MetalResource;
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl};
use crate::copy::ResolvedCopy;
use crate::types::*;
use crate::{Error, Result};

type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

pub struct MetalAccel {
    gpu: Arc<Gpu>,
    accel: Mutex<Accel>,
    /// Size at creation (a TLAS may grow on rebuilds).
    info: ResourceInfo,
    tlas: Option<Mutex<TlasState>>,
    /// Input buffers of a BLAS (Metal reads them only while building, kept for parity).
    _inputs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

struct TlasState {
    instances: Retained<ProtocolObject<dyn MTLBuffer>>,
    max_instances: u32,
    /// BLASes of the last build: kept alive, and made resident when the TLAS is bound.
    blases: Vec<Arc<dyn ResourceImpl>>,
    resident: Vec<Accel>,
}

unsafe impl Send for MetalAccel {}
unsafe impl Sync for MetalAccel {}

fn info(size: u64) -> ResourceInfo {
    ResourceInfo { texture: None, buffer: None, size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default }
}

fn buffer_of(r: &dyn ResourceImpl, what: &str) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
    r.as_any()
        .downcast_ref::<MetalResource>()
        .and_then(|r| r.buffer.clone())
        .ok_or_else(|| Error::Value(format!("{what} must be a metal Buffer")))
}

/// Allocate an acceleration structure for `desc` (or reuse `current` when big enough) and build it.
fn build(gpu: &Gpu, desc: &MTLAccelerationStructureDescriptor, current: Option<&Accel>) -> Result<Accel> {
    let sizes = gpu.device.accelerationStructureSizesWithDescriptor(desc);
    let accel = match current {
        Some(a) if a.size() >= sizes.accelerationStructureSize => a.clone(),
        _ => gpu
            .device
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize.max(1))
            .ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure".into()))?,
    };
    let scratch = gpu
        .device
        .newBufferWithLength_options(sizes.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or_else(|| Error::Backend("unable to create the acceleration structure scratch buffer".into()))?;
    gpu.submit(|cb| {
        let enc = cb.accelerationStructureCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()))?;
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, desc, &scratch, 0);
        enc.endEncoding();
        Ok(())
    })?;
    Ok(accel)
}

impl MetalAccel {
    pub fn new_blas(gpu: Arc<Gpu>, geometry: &[BlasGeometryImpl<'_>]) -> Result<Self> {
        let mut descs: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = Vec::new();
        let mut inputs = Vec::new();
        for g in geometry {
            match *g {
                BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_count } => {
                    let v = buffer_of(vertices, "BLAS vertices")?;
                    let d = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                    d.setVertexBuffer(Some(&v));
                    unsafe { d.setVertexBufferOffset(vertex_offset as usize) };
                    d.setVertexStride(vertex_stride as usize);
                    d.setVertexFormat(MTLAttributeFormat::Float3);
                    match indices {
                        Some(i) => {
                            let i = buffer_of(i, "BLAS indices")?;
                            d.setIndexBuffer(Some(&i));
                            d.setIndexType(MTLIndexType::UInt32);
                            d.setTriangleCount(index_count as usize / 3);
                            inputs.push(i);
                        }
                        None => d.setTriangleCount(vertex_count as usize / 3),
                    }
                    // As on D3D12/Vulkan: triangles are opaque (no any hit).
                    d.setOpaque(true);
                    inputs.push(v);
                    descs.push(Retained::into_super(d));
                }
                BlasGeometryImpl::Aabbs { aabbs, offset, stride, count } => {
                    let b = buffer_of(aabbs, "BLAS AABBs")?;
                    let d = MTLAccelerationStructureBoundingBoxGeometryDescriptor::descriptor();
                    d.setBoundingBoxBuffer(Some(&b));
                    unsafe {
                        d.setBoundingBoxBufferOffset(offset as usize);
                        d.setBoundingBoxStride(stride as usize);
                    }
                    d.setBoundingBoxCount(count as usize);
                    d.setOpaque(false);
                    inputs.push(b);
                    descs.push(Retained::into_super(d));
                }
            }
        }
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&descs)));
        let accel = build(&gpu, &desc, None)?;
        let size = accel.size() as u64;
        Ok(Self { gpu, accel: Mutex::new(accel), info: info(size), tlas: None, _inputs: inputs })
    }

    pub fn new_tlas(gpu: Arc<Gpu>, max_instances: u32) -> Result<Self> {
        let stride = std::mem::size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>();
        let instances = gpu
            .device
            .newBufferWithLength_options(stride * max_instances.max(1) as usize, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the TLAS instance buffer".into()))?;
        let tlas = Self {
            gpu: gpu.clone(),
            accel: Mutex::new(
                gpu.device.newAccelerationStructureWithSize(256).ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure".into()))?,
            ),
            info: info(256),
            tlas: Some(Mutex::new(TlasState { instances, max_instances, blases: Vec::new(), resident: Vec::new() })),
            _inputs: Vec::new(),
        };
        // An empty but valid TLAS until the first build.
        tlas.build_tlas(&[])?;
        Ok(tlas)
    }

    /// Bind at `index` of a compute encoder (with the BLASes it references made resident).
    pub(crate) fn bind(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, index: usize) {
        let accel = self.accel.lock().unwrap();
        unsafe { enc.setAccelerationStructure_atBufferIndex(Some(&accel), index) };
        if let Some(t) = &self.tlas {
            for blas in &t.lock().unwrap().resident {
                enc.useResource_usage(ProtocolObject::from_ref(&**blas), MTLResourceUsage::Read);
            }
        }
    }
}

impl ResourceImpl for MetalAccel {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        Err(Error::Value("acceleration structures are not CPU visible".into()))
    }
    fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
        Err(Error::Value("acceleration structures are not CPU visible".into()))
    }
    fn copy_to(&self, _dst: &dyn ResourceImpl, _copy: &ResolvedCopy) -> Result<()> {
        Err(Error::Value("acceleration structures cannot be copied".into()))
    }
    fn is_acceleration_structure(&self) -> bool {
        true
    }

    fn build_tlas(&self, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        let Some(state) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let mut state = state.lock().unwrap();
        if instances.len() as u32 > state.max_instances {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), state.max_instances)));
        }
        let mut blases: Vec<Arc<dyn ResourceImpl>> = Vec::new();
        let mut list: Vec<Accel> = Vec::new();
        let ptr = state.instances.contents().as_ptr() as *mut MTLAccelerationStructureUserIDInstanceDescriptor;
        for (i, inst) in instances.iter().enumerate() {
            let blas = inst
                .blas
                .as_any()
                .downcast_ref::<MetalAccel>()
                .filter(|b| b.tlas.is_none())
                .ok_or_else(|| Error::Value("TLAS instances need a metal BLAS".into()))?;
            if inst.hit_group > 0xff {
                return Err(Error::Unsupported(format!("hit group offset {} on Metal (at most 255)", inst.hit_group)));
            }
            let index = match blases.iter().position(|b| Arc::ptr_eq(b, inst.blas)) {
                Some(i) => i,
                None => {
                    blases.push(inst.blas.clone());
                    list.push(blas.accel.lock().unwrap().clone());
                    blases.len() - 1
                }
            };
            let m = inst.transform;
            let column = |j: usize| MTLPackedFloat3 { x: m[0][j], y: m[1][j], z: m[2][j] };
            let desc = MTLAccelerationStructureUserIDInstanceDescriptor {
                transformationMatrix: MTLPackedFloat4x3 { columns: [column(0), column(1), column(2), column(3)] },
                options: if inst.opaque { MTLAccelerationStructureInstanceOptions::Opaque } else { MTLAccelerationStructureInstanceOptions::None },
                mask: inst.mask as u32,
                intersectionFunctionTableOffset: 0,
                accelerationStructureIndex: index as u32,
                userID: (inst.id & 0x00ff_ffff) | (inst.hit_group << 24),
            };
            unsafe { ptr.add(i).write(desc) };
        }
        let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        desc.setInstanceDescriptorBuffer(Some(&state.instances));
        unsafe {
            desc.setInstanceDescriptorBufferOffset(0);
            desc.setInstanceDescriptorStride(std::mem::size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>());
        }
        desc.setInstanceCount(instances.len());
        desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&list)));
        desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
        let mut accel = self.accel.lock().unwrap();
        *accel = build(&self.gpu, &desc, Some(&accel))?;
        state.blases = blases;
        state.resident = list;
        Ok(())
    }
}
