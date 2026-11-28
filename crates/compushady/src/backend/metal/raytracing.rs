//! Metal acceleration structures: BLAS (triangles, bounding boxes) and TLAS (instances).
//!
//! Instances use user IDs: the low 24 bits are `InstanceID()`, the high 8 bits the instance's hit
//! group offset (read by the emulated `RayTracer`; the MSL generated for inline ray queries masks
//! them away). Bound as SRVs they take a `[[buffer(n)]]` slot, and every BLAS of a bound TLAS is
//! made resident with `useResource`.
//!
//! Builds are recorded in command lists. A BLAS is allocated at creation and built by the list
//! `Device::create_blas` submits; a TLAS is allocated for its maximum instance count and every
//! build writes its instances to a buffer of its own. The BLASes a TLAS references (kept alive
//! and made resident when it is bound) change when the list holding the build is submitted, in
//! submission order; work recorded later in the same list already sees them.

use std::any::Any;
use std::sync::{Arc, Mutex};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::*;

use super::Gpu;
use super::command_list::Residency;
use super::resource::MetalResource;
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl};
use crate::copy::ResolvedCopy;
use crate::types::*;
use crate::{Error, Result};

pub(crate) type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

pub struct MetalAccel {
    gpu: Arc<Gpu>,
    accel: Accel,
    info: ResourceInfo,
    tlas: Option<Arc<Mutex<TlasState>>>,
}

struct TlasState {
    max_instances: u32,
    /// Build scratch, shared by the builds of this TLAS (they are ordered by the tracker).
    scratch: Buffer,
    /// BLASes of the last submitted build: kept alive, and made resident when the TLAS is bound.
    blases: Vec<Arc<dyn ResourceImpl>>,
    resident: Vec<Accel>,
}

/// The BLASes of a TLAS build recorded in a command list, handed to the TLAS at submit.
pub(crate) struct PendingTlas {
    state: Arc<Mutex<TlasState>>,
    blases: Vec<Arc<dyn ResourceImpl>>,
    resident: Vec<Accel>,
}

impl PendingTlas {
    /// The list holding the build was submitted.
    pub(crate) fn apply(self) {
        let mut state = self.state.lock().unwrap();
        state.blases = self.blases;
        state.resident = self.resident;
    }
}

unsafe impl Send for MetalAccel {}
unsafe impl Sync for MetalAccel {}
unsafe impl Send for TlasState {}
unsafe impl Send for PendingTlas {}

fn info(size: u64) -> ResourceInfo {
    ResourceInfo { texture: None, buffer: None, size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default }
}

fn buffer_of(r: &dyn ResourceImpl, what: &str) -> Result<Buffer> {
    r.as_any()
        .downcast_ref::<MetalResource>()
        .and_then(|r| r.buffer.clone())
        .ok_or_else(|| Error::Value(format!("{what} must be a metal Buffer")))
}

fn new_accel(gpu: &Gpu, size: usize) -> Result<Accel> {
    gpu.device.newAccelerationStructureWithSize(size.max(1)).ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure".into()))
}

fn new_scratch(gpu: &Gpu, size: usize) -> Result<Buffer> {
    gpu.device
        .newBufferWithLength_options(size.max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or_else(|| Error::Backend("unable to create the acceleration structure scratch buffer".into()))
}

/// The descriptor of a BLAS over `geometry`.
fn blas_descriptor(geometry: &[BlasGeometryImpl<'_>]) -> Result<Retained<MTLPrimitiveAccelerationStructureDescriptor>> {
    let mut descs: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = Vec::new();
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
                    }
                    None => d.setTriangleCount(vertex_count as usize / 3),
                }
                // As on D3D12/Vulkan: triangles are opaque (no any hit).
                d.setOpaque(true);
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
                descs.push(Retained::into_super(d));
            }
        }
    }
    let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&descs)));
    Ok(desc)
}

/// A TLAS descriptor over `count` instances in `instances`, referencing `blases`.
fn tlas_descriptor(instances: &Buffer, count: usize, blases: &[Accel]) -> Retained<MTLInstanceAccelerationStructureDescriptor> {
    let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
    desc.setInstanceDescriptorBuffer(Some(instances));
    unsafe {
        desc.setInstanceDescriptorBufferOffset(0);
        desc.setInstanceDescriptorStride(std::mem::size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>());
    }
    desc.setInstanceCount(count);
    desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(blases)));
    desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
    desc
}

impl MetalAccel {
    /// A BLAS for `geometry`, not built yet: a command list builds it (`record_build_blas`).
    pub fn new_blas(gpu: Arc<Gpu>, geometry: &[BlasGeometryImpl<'_>]) -> Result<Self> {
        let desc = blas_descriptor(geometry)?;
        let sizes = gpu.device.accelerationStructureSizesWithDescriptor(&desc);
        let accel = new_accel(&gpu, sizes.accelerationStructureSize)?;
        let size = accel.size() as u64;
        Ok(Self { gpu, accel, info: info(size), tlas: None })
    }

    /// A TLAS with room for `max_instances`, built empty (valid to bind before its first build).
    pub fn new_tlas(gpu: Arc<Gpu>, max_instances: u32) -> Result<Self> {
        // Build sizes depend on the instance count only; Metal wants an instance buffer anyway.
        let stride = std::mem::size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>();
        let instances = gpu
            .device
            .newBufferWithLength_options(stride, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the TLAS instance buffer".into()))?;
        let sizing = tlas_descriptor(&instances, max_instances.max(1) as usize, &[]);
        let sizes = gpu.device.accelerationStructureSizesWithDescriptor(&sizing);
        let accel = new_accel(&gpu, sizes.accelerationStructureSize)?;
        let scratch = new_scratch(&gpu, sizes.buildScratchBufferSize)?;
        let size = accel.size() as u64;
        let empty = tlas_descriptor(&instances, 0, &[]);
        // Creation-time work outside command lists: the TLAS is new, nothing else uses it yet.
        gpu.submit(|cb| {
            let enc = cb.accelerationStructureCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()))?;
            enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &empty, &scratch, 0);
            enc.endEncoding();
            Ok(())
        })?;
        let state = TlasState { max_instances, scratch, blases: Vec::new(), resident: Vec::new() };
        Ok(Self { gpu, accel, info: info(size), tlas: Some(Arc::new(Mutex::new(state))) })
    }

    /// Record the build of this BLAS from `geometry` (its scratch buffer goes to `residency`).
    pub(crate) fn record_build_blas(
        &self,
        enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
        geometry: &[BlasGeometryImpl<'_>],
        residency: &mut Residency<'_>,
    ) -> Result<()> {
        if self.tlas.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        let desc = blas_descriptor(geometry)?;
        let sizes = self.gpu.device.accelerationStructureSizesWithDescriptor(&desc);
        if sizes.accelerationStructureSize > self.accel.size() {
            return Err(Error::Value("the BLAS geometry changed since its creation".into()));
        }
        let scratch = new_scratch(&self.gpu, sizes.buildScratchBufferSize)?;
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&self.accel, &desc, &scratch, 0);
        let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*scratch);
        residency.keep.push(r.retain());
        Ok(())
    }

    /// Record a rebuild of this TLAS from `instances`: the instances go to a buffer of this
    /// build (kept in `residency`), and the BLASes to hand to the TLAS at submit are returned.
    pub(crate) fn record_build_tlas(
        &self,
        enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
        instances: &[TlasInstanceImpl<'_>],
        residency: &mut Residency<'_>,
    ) -> Result<PendingTlas> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let state = shared.lock().unwrap();
        if instances.len() as u32 > state.max_instances {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), state.max_instances)));
        }
        let mut blases: Vec<Arc<dyn ResourceImpl>> = Vec::new();
        let mut list: Vec<Accel> = Vec::new();
        let mut descs = Vec::with_capacity(instances.len());
        for inst in instances {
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
                    list.push(blas.accel.clone());
                    blases.len() - 1
                }
            };
            let m = inst.transform;
            let column = |j: usize| MTLPackedFloat3 { x: m[0][j], y: m[1][j], z: m[2][j] };
            descs.push(MTLAccelerationStructureUserIDInstanceDescriptor {
                transformationMatrix: MTLPackedFloat4x3 { columns: [column(0), column(1), column(2), column(3)] },
                options: if inst.opaque { MTLAccelerationStructureInstanceOptions::Opaque } else { MTLAccelerationStructureInstanceOptions::None },
                mask: inst.mask as u32,
                intersectionFunctionTableOffset: 0,
                accelerationStructureIndex: index as u32,
                userID: (inst.id & 0x00ff_ffff) | (inst.hit_group << 24),
            });
        }
        let stride = std::mem::size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>();
        let upload = self
            .gpu
            .device
            .newBufferWithLength_options(stride * descs.len().max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the TLAS instance buffer".into()))?;
        let ptr = upload.contents().as_ptr() as *mut MTLAccelerationStructureUserIDInstanceDescriptor;
        unsafe { std::ptr::copy_nonoverlapping(descs.as_ptr(), ptr, descs.len()) };
        let desc = tlas_descriptor(&upload, descs.len(), &list);
        let sizes = self.gpu.device.accelerationStructureSizesWithDescriptor(&desc);
        if sizes.accelerationStructureSize > self.accel.size() || sizes.buildScratchBufferSize > state.scratch.length() {
            return Err(Error::Backend("the Metal TLAS is smaller than this build needs".into()));
        }
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&self.accel, &desc, &state.scratch, 0);
        let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*upload);
        residency.keep.push(r.retain());
        Ok(PendingTlas { state: shared.clone(), blases, resident: list })
    }

    /// Bind at `index` of a compute encoder, with the BLASes it references made resident: those
    /// of the last build recorded earlier in this list, or else of the last submitted one.
    pub(crate) fn bind(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, index: usize, residency: &mut Residency<'_>) {
        unsafe { enc.setAccelerationStructure_atBufferIndex(Some(&self.accel), index) };
        let Some(shared) = &self.tlas else { return };
        let resident = match residency.pending.iter().rev().find(|p| Arc::ptr_eq(&p.state, shared)) {
            Some(p) => p.resident.clone(),
            None => shared.lock().unwrap().resident.clone(),
        };
        for blas in &resident {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**blas);
            enc.useResource_usage(r, MTLResourceUsage::Read);
            // useResource does not retain: kept until the work completes.
            residency.keep.push(r.retain());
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
}
