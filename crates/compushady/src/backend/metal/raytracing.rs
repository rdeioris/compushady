//! Metal acceleration structures: BLAS (triangles, bounding boxes) and TLAS (instances).
//!
//! Instances use user IDs: the low 24 bits are `InstanceID()`, the high 8 bits the instance's hit
//! group offset (read by the emulated `RayTracer`; the MSL generated for inline ray queries masks
//! them away). Bound as SRVs they take a `[[buffer(n)]]` slot, and every BLAS of a bound TLAS is
//! made resident with `useResource`.
//!
//! Builds are recorded in command lists. A BLAS is allocated at creation, sized for its
//! description, and built by `build_blas`; a TLAS is allocated for its maximum instance count
//! and every `build_tlas` writes its instances to a buffer of its own, while `build_tlas_from`
//! builds from the persistent descriptor buffer of a `MetalTlasInstances`. Scratch memory is a
//! region the list gives each build (`crate::scratch`). The BLASes a TLAS references (kept alive
//! and made resident when it is bound) change when the list holding the build is submitted, in
//! submission order; work recorded later in the same list already sees them.
//!
//! Another copy of the crate that adopts a TLAS must make those BLASes resident too: an exported
//! TLAS comes with their list (`BlasList`), which every submitted build brings up to date.

use std::any::Any;
use std::sync::{Arc, Mutex};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSArray, NSMutableArray, NSString};
use objc2_metal::*;

use super::Gpu;
use super::command_list::Residency;
use super::resource::MetalResource;
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl, TlasInstancesImpl};
use crate::types::*;
use crate::{AccelFlags, BlasDesc, BuildMode, BuildPreference, Error, GeometryDesc, IndexFormat, InstanceFlags, Result, TlasDesc, VertexFormat};

pub(crate) type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
pub(super) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

pub struct MetalAccel {
    gpu: Arc<Gpu>,
    accel: Accel,
    info: ResourceInfo,
    tlas: Option<Arc<Mutex<TlasState>>>,
    /// Scratch bytes of a build and of a refit.
    scratch: [u64; 2],
    /// The BLAS's geometry descriptions (empty for a TLAS): builds take formats and flags from them.
    descs: Vec<GeometryDesc>,
    flags: AccelFlags,
}

struct TlasState {
    max_instances: u32,
    /// BLASes of the last submitted build: kept alive, and made resident when the TLAS is bound.
    blases: Vec<Arc<dyn ResourceImpl>>,
    resident: Vec<Accel>,
    /// `resident` for the copies that adopted this TLAS, once exported; or for an adopted TLAS,
    /// its exporter's (`resident` is then unused).
    list: Option<BlasList>,
    adopted: bool,
}

/// The BLASes of an exported TLAS, shared by the copies of the crate that use it: an
/// `NSMutableArray` (its pointer is the second handle), read and written only under its
/// Objective-C lock (`objc_sync_enter`), which belongs to the object and so to every copy.
struct BlasList(Retained<NSMutableArray<ProtocolObject<dyn MTLAccelerationStructure>>>);

impl BlasList {
    fn new(blases: &[Accel]) -> Self {
        Self(NSMutableArray::from_retained_slice(blases))
    }

    fn locked<T>(&self, f: impl FnOnce(&NSMutableArray<ProtocolObject<dyn MTLAccelerationStructure>>) -> T) -> T {
        struct Unlock(*mut AnyObject);
        impl Drop for Unlock {
            fn drop(&mut self) {
                unsafe { objc2::ffi::objc_sync_exit(self.0) };
            }
        }
        let object = Retained::as_ptr(&self.0) as *mut AnyObject;
        // SAFETY: a live object; the lock is released on this thread when `_unlock` drops.
        unsafe { objc2::ffi::objc_sync_enter(object) };
        let _unlock = Unlock(object);
        f(&self.0)
    }

    fn set(&self, blases: &[Accel]) {
        let blases = NSArray::from_retained_slice(blases);
        self.locked(|list| list.setArray(&blases));
    }

    fn get(&self) -> Vec<Accel> {
        self.locked(|list| list.to_vec())
    }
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
        if let Some(list) = &state.list {
            list.set(&state.resident);
        }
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

pub(super) fn new_scratch(gpu: &Gpu, size: usize) -> Result<Buffer> {
    gpu.device
        .newBufferWithLength_options(size.max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or_else(|| Error::Backend("unable to create the acceleration structure scratch buffer".into()))
}

fn usage(flags: AccelFlags) -> MTLAccelerationStructureUsage {
    let mut out = MTLAccelerationStructureUsage::None;
    if flags.allow_update {
        out |= MTLAccelerationStructureUsage::Refit;
    }
    if flags.prefer == BuildPreference::FastBuild {
        out |= MTLAccelerationStructureUsage::PreferFastBuild;
    }
    out
}

pub(crate) fn instance_options(f: InstanceFlags) -> MTLAccelerationStructureInstanceOptions {
    let mut out = MTLAccelerationStructureInstanceOptions::None;
    if f.no_cull {
        out |= MTLAccelerationStructureInstanceOptions::DisableTriangleCulling;
    }
    if f.front_ccw {
        out |= MTLAccelerationStructureInstanceOptions::TriangleFrontFacingWindingCounterClockwise;
    }
    if f.force_opaque {
        out |= MTLAccelerationStructureInstanceOptions::Opaque;
    }
    if f.force_non_opaque {
        out |= MTLAccelerationStructureInstanceOptions::NonOpaque;
    }
    out
}

/// A primitive descriptor from the BLAS's descriptions. Sizing passes `None` (maximum counts, no
/// buffers: Metal needs them only at build time); a build passes its inputs.
fn blas_descriptor(descs: &[GeometryDesc], flags: AccelFlags, geometry: Option<&[BlasGeometryImpl<'_>]>) -> Result<Retained<MTLPrimitiveAccelerationStructureDescriptor>> {
    let mut out: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = Vec::new();
    for (k, desc) in descs.iter().enumerate() {
        match (*desc, geometry.map(|g| &g[k])) {
            (GeometryDesc::Triangles { vertex_format, max_vertices, index_format, max_indices, flags: gf }, g) => {
                let d = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                d.setVertexFormat(match vertex_format {
                    VertexFormat::F32x3 => MTLAttributeFormat::Float3,
                    VertexFormat::F16x4 => MTLAttributeFormat::Half4,
                    VertexFormat::Snorm16x4 => MTLAttributeFormat::Short4Normalized,
                });
                if let Some(f) = index_format {
                    d.setIndexType(if f == IndexFormat::U16 { MTLIndexType::UInt16 } else { MTLIndexType::UInt32 });
                }
                match g {
                    Some(&BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }) => {
                        let v = buffer_of(vertices, "BLAS vertices")?;
                        d.setVertexBuffer(Some(&v));
                        unsafe { d.setVertexBufferOffset(vertex_offset as usize) };
                        d.setVertexStride(vertex_stride as usize);
                        match indices {
                            Some(i) => {
                                let i = buffer_of(i, "BLAS indices")?;
                                d.setIndexBuffer(Some(&i));
                                unsafe { d.setIndexBufferOffset(index_offset as usize) };
                                d.setTriangleCount(index_count as usize / 3);
                            }
                            None => d.setTriangleCount(vertex_count as usize / 3),
                        }
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => d.setTriangleCount(if index_format.is_some() { max_indices } else { max_vertices } as usize / 3),
                }
                d.setOpaque(gf.opaque);
                d.setAllowDuplicateIntersectionFunctionInvocation(!gf.no_duplicate_any_hit);
                out.push(Retained::into_super(d));
            }
            (GeometryDesc::Aabbs { max_count, flags: gf }, g) => {
                let d = MTLAccelerationStructureBoundingBoxGeometryDescriptor::descriptor();
                match g {
                    Some(&BlasGeometryImpl::Aabbs { aabbs, offset, stride, count }) => {
                        let b = buffer_of(aabbs, "BLAS AABBs")?;
                        d.setBoundingBoxBuffer(Some(&b));
                        unsafe {
                            d.setBoundingBoxBufferOffset(offset as usize);
                            d.setBoundingBoxStride(stride as usize);
                        }
                        d.setBoundingBoxCount(count as usize);
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => {
                        unsafe { d.setBoundingBoxStride(24) };
                        d.setBoundingBoxCount(max_count as usize);
                    }
                }
                d.setOpaque(gf.opaque);
                d.setAllowDuplicateIntersectionFunctionInvocation(!gf.no_duplicate_any_hit);
                out.push(Retained::into_super(d));
            }
        }
    }
    let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&out)));
    desc.setUsage(usage(flags));
    Ok(desc)
}

/// A TLAS descriptor over `count` instances in `instances`, referencing `blases`.
fn tlas_descriptor(instances: &Buffer, count: usize, blases: &[Accel], flags: AccelFlags) -> Retained<MTLInstanceAccelerationStructureDescriptor> {
    let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
    desc.setInstanceDescriptorBuffer(Some(instances));
    unsafe {
        desc.setInstanceDescriptorBufferOffset(0);
        desc.setInstanceDescriptorStride(DESCRIPTOR_BYTES);
    }
    desc.setInstanceCount(count);
    desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(blases)));
    desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);
    desc.setUsage(usage(flags));
    desc
}

/// The size of a UserID instance descriptor: 68 bytes, 4-byte aligned (spec
/// 2026-12-03-gpu-tlas-transforms §5.4). The stride of the descriptor buffers and of
/// `cs_tlas_transforms`.
pub(super) const DESCRIPTOR_BYTES: usize = std::mem::size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>();

/// A row-major 3x4 transform as Metal's column-major matrix.
fn column_major(m: &[[f32; 4]; 3]) -> MTLPackedFloat4x3 {
    let column = |j: usize| MTLPackedFloat3 { x: m[0][j], y: m[1][j], z: m[2][j] };
    MTLPackedFloat4x3 { columns: [column(0), column(1), column(2), column(3)] }
}

/// `instances` as UserID descriptors (column-major transforms). Each instance's BLAS is looked up
/// in `blases` (appended to it and to `accels` when new): its place there is the descriptor's
/// `accelerationStructureIndex`. `Error::Value` for a BLAS of another backend, `Unsupported` for a
/// hit group offset over 255 (it shares the user ID with the instance id).
fn descriptors(
    instances: &[TlasInstanceImpl<'_>],
    blases: &mut Vec<Arc<dyn ResourceImpl>>,
    accels: &mut Vec<Accel>,
) -> Result<Vec<MTLAccelerationStructureUserIDInstanceDescriptor>> {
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
                accels.push(blas.accel.clone());
                blases.len() - 1
            }
        };
        descs.push(MTLAccelerationStructureUserIDInstanceDescriptor {
            transformationMatrix: column_major(&inst.transform),
            options: instance_options(inst.flags),
            mask: inst.mask as u32,
            intersectionFunctionTableOffset: 0,
            accelerationStructureIndex: index as u32,
            userID: (inst.id & 0x00ff_ffff) | (inst.hit_group << 24),
        });
    }
    Ok(descs)
}

/// Native TLAS instances (spec 2026-12-03-gpu-tlas-transforms §5.4): a persistent shared buffer
/// of `max` UserID descriptors, written by the CPU (`write`, `write_range`) and by
/// `cs_tlas_transforms` (`write_tlas_transforms`), and the table of the BLASes their
/// `accelerationStructureIndex` refers to. Builds from them are encoded when they are recorded,
/// with the written count and the table as they are then (the core pins the generation), and
/// read the descriptors when the GPU runs them, so they see the transforms written on the GPU
/// before them. The buffer is tracked: Metal orders the encoders that write and read it.
pub struct MetalTlasInstances {
    buffer: Buffer,
    table: Mutex<InstanceTable>,
}

/// What the CPU wrote last, besides the descriptors.
#[derive(Default)]
struct InstanceTable {
    /// The written count: builds read descriptors `0..count`.
    count: usize,
    blases: Vec<Arc<dyn ResourceImpl>>,
    accels: Vec<Accel>,
}

unsafe impl Send for MetalTlasInstances {}
unsafe impl Sync for MetalTlasInstances {}
unsafe impl Send for InstanceTable {}

impl MetalTlasInstances {
    pub fn new(gpu: &Gpu, max: u32) -> Result<Self> {
        let buffer = gpu
            .device
            .newBufferWithLength_options(DESCRIPTOR_BYTES * max.max(1) as usize, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the TLAS instances buffer".into()))?;
        debug_assert_eq!(buffer.hazardTrackingMode(), MTLHazardTrackingMode::Tracked);
        Ok(Self { buffer, table: Mutex::new(InstanceTable::default()) })
    }

    /// The descriptor buffer (`cs_tlas_transforms` writes it).
    pub(super) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Copy `descs` to descriptors `first..` (inside the buffer: the core checked the range).
    fn store(&self, first: usize, descs: &[MTLAccelerationStructureUserIDInstanceDescriptor]) {
        // The core calls `write` only while no submitted list reads or writes the buffer.
        let base = self.buffer.contents().as_ptr() as *mut MTLAccelerationStructureUserIDInstanceDescriptor;
        unsafe { std::ptr::copy_nonoverlapping(descs.as_ptr(), base.add(first), descs.len()) };
    }
}

impl TlasInstancesImpl for MetalTlasInstances {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn write(&self, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        let mut table = InstanceTable::default();
        let descs = descriptors(instances, &mut table.blases, &mut table.accels)?;
        self.store(0, &descs);
        table.count = descs.len();
        *self.table.lock().unwrap_or_else(|e| e.into_inner()) = table;
        Ok(())
    }
    fn write_range(&self, first: u32, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        // The table only grows here: the instances outside the range keep their indexes.
        let (mut blases, mut accels) = (table.blases.clone(), table.accels.clone());
        let descs = descriptors(instances, &mut blases, &mut accels)?;
        self.store(first as usize, &descs);
        table.blases = blases;
        table.accels = accels;
        table.count = table.count.max(first as usize + descs.len());
        Ok(())
    }
    fn write_transforms(&self, items: &[(u32, [[f32; 4]; 3])]) -> Result<()> {
        // (As `store`: no submitted list reads or writes the buffer.)
        let base = self.buffer.contents().as_ptr() as *mut MTLAccelerationStructureUserIDInstanceDescriptor;
        for &(i, m) in items {
            let matrix = column_major(&m);
            unsafe { std::ptr::write_unaligned(std::ptr::addr_of_mut!((*base.add(i as usize)).transformationMatrix), matrix) };
        }
        Ok(())
    }
    fn encodes_at_record(&self) -> bool {
        true
    }
}

impl MetalAccel {
    /// A BLAS sized for `desc`, not built yet: a command list builds it (`record_build_blas`).
    pub fn new_blas(gpu: Arc<Gpu>, desc: &BlasDesc<'_>) -> Result<Self> {
        let sizing = blas_descriptor(desc.geometry, desc.flags, None)?;
        let sizes = gpu.device.accelerationStructureSizesWithDescriptor(&sizing);
        let accel = new_accel(&gpu, sizes.accelerationStructureSize)?;
        let size = accel.size() as u64;
        let scratch = [sizes.buildScratchBufferSize as u64, sizes.refitScratchBufferSize as u64];
        Ok(Self { gpu, accel, info: info(size), tlas: None, scratch, descs: desc.geometry.to_vec(), flags: desc.flags })
    }

    /// Copies of `blases` in their compacted sizes (`DeviceImpl::compact_blases`).
    pub fn compact(gpu: &Arc<Gpu>, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        let sources = blases
            .iter()
            .map(|b| b.as_any().downcast_ref::<Self>().ok_or_else(|| Error::Value("expected a metal BLAS".into())))
            .collect::<Result<Vec<_>>>()?;
        let encoder = |cb: &ProtocolObject<dyn MTLCommandBuffer>| cb.accelerationStructureCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()));
        let sizes = gpu
            .device
            .newBufferWithLength_options(4 * sources.len().max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the compacted sizes' buffer".into()))?;
        gpu.submit(|cb| {
            let enc = encoder(cb)?;
            for (k, s) in sources.iter().enumerate() {
                enc.writeCompactedAccelerationStructureSize_toBuffer_offset(&s.accel, &sizes, 4 * k);
            }
            enc.endEncoding();
            Ok(())
        })?;
        let mut copies = Vec::with_capacity(sources.len());
        for (k, s) in sources.iter().enumerate() {
            let size = unsafe { sizes.contents().cast::<u32>().add(k).read() } as usize;
            let accel = new_accel(gpu, if size == 0 { s.accel.size() } else { size })?;
            let size = accel.size() as u64;
            copies.push(Self { gpu: gpu.clone(), accel, info: info(size), tlas: None, scratch: [0, 0], descs: s.descs.clone(), flags: s.flags });
        }
        gpu.submit(|cb| {
            let enc = encoder(cb)?;
            for (s, c) in sources.iter().zip(&copies) {
                enc.copyAndCompactAccelerationStructure_toAccelerationStructure(&s.accel, &c.accel);
            }
            enc.endEncoding();
            Ok(())
        })?;
        Ok(copies.into_iter().map(|c| Arc::new(c) as Arc<dyn ResourceImpl>).collect())
    }

    /// A TLAS with room for `desc.max_instances`, built empty (valid to bind before its first build).
    pub fn new_tlas(gpu: Arc<Gpu>, desc: &TlasDesc) -> Result<Self> {
        let max_instances = desc.max_instances;
        // Build sizes depend on the instance count only; Metal wants an instance buffer anyway.
        let instances = gpu
            .device
            .newBufferWithLength_options(DESCRIPTOR_BYTES, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the TLAS instance buffer".into()))?;
        let sizing = tlas_descriptor(&instances, max_instances.max(1) as usize, &[], desc.flags);
        let sizes = gpu.device.accelerationStructureSizesWithDescriptor(&sizing);
        let accel = new_accel(&gpu, sizes.accelerationStructureSize)?;
        let scratch = new_scratch(&gpu, sizes.buildScratchBufferSize)?;
        let size = accel.size() as u64;
        let empty = tlas_descriptor(&instances, 0, &[], desc.flags);
        // Creation-time work outside command lists: the TLAS is new, nothing else uses it yet.
        // The scratch of this build is its own, released once the build is done.
        gpu.submit(|cb| {
            let enc = cb.accelerationStructureCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()))?;
            enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &empty, &scratch, 0);
            enc.endEncoding();
            Ok(())
        })?;
        drop(scratch);
        let state = TlasState { max_instances, blases: Vec::new(), resident: Vec::new(), list: None, adopted: false };
        let scratch = [sizes.buildScratchBufferSize as u64, sizes.refitScratchBufferSize as u64];
        Ok(Self { gpu, accel, info: info(size), tlas: Some(Arc::new(Mutex::new(state))), scratch, descs: Vec::new(), flags: desc.flags })
    }

    /// A BLAS (`tlas: None`) or a TLAS of room for `tlas` instances exported by another copy of
    /// the crate (`export_native`: its `MTLAccelerationStructure`, then a TLAS's `BlasList`),
    /// both retained here. Only traced and referenced from TLASes here: the core refuses its
    /// builds.
    ///
    /// # Safety
    /// `native` comes from `export_native` of a live structure of this `MTLDevice`.
    pub unsafe fn adopt(gpu: Arc<Gpu>, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Self> {
        let accel: Accel = unsafe { Retained::retain(native.handles[0] as usize as *mut _) }
            .ok_or_else(|| Error::Value("the native acceleration structure has a null MTLAccelerationStructure".into()))?;
        let tlas = match tlas {
            Some(max_instances) => {
                let list = unsafe { Retained::retain(native.handles[1] as usize as *mut _) }
                    .ok_or_else(|| Error::Value("the native acceleration structure is not a TLAS (it has no list of BLASes)".into()))?;
                Some(Arc::new(Mutex::new(TlasState { max_instances, blases: Vec::new(), resident: Vec::new(), list: Some(BlasList(list)), adopted: true })))
            }
            None if native.handles[1] != 0 => return Err(Error::Value("the native acceleration structure is a TLAS, not a BLAS".into())),
            None => None,
        };
        let size = accel.size() as u64;
        Ok(Self { gpu, accel, info: info(size), tlas, scratch: [0, 0], descs: Vec::new(), flags: AccelFlags::default() })
    }

    /// Record the build (or in-place refit) of this BLAS from `geometry`, with its scratch
    /// memory at `offset` of `scratch` (`scratch_size(mode)` bytes).
    pub(crate) fn record_build_blas(&self, enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>, geometry: &[BlasGeometryImpl<'_>], scratch: &Buffer, offset: usize, mode: BuildMode) -> Result<()> {
        if self.tlas.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        let desc = blas_descriptor(&self.descs, self.flags, Some(geometry))?;
        self.check_sizes(&desc, mode, "BLAS")?;
        self.encode(enc, &desc, scratch, offset, mode);
        Ok(())
    }

    /// The structure and the scratch region (`scratch_size(mode)` bytes: the build scratch, or
    /// the refit scratch of an update) hold what `desc` needs.
    fn check_sizes(&self, desc: &MTLAccelerationStructureDescriptor, mode: BuildMode, what: &str) -> Result<()> {
        let sizes = self.gpu.device.accelerationStructureSizesWithDescriptor(desc);
        let scratch = match mode {
            BuildMode::Build => sizes.buildScratchBufferSize,
            BuildMode::Update => sizes.refitScratchBufferSize,
        };
        if sizes.accelerationStructureSize > self.accel.size() || scratch as u64 > self.scratch_size(mode) {
            let work = match mode {
                BuildMode::Build => "build",
                BuildMode::Update => "refit",
            };
            return Err(Error::Backend(format!("the Metal {what} is smaller than this {work} needs")));
        }
        Ok(())
    }

    /// A build of `desc`, or a refit in place (no destination: the source is updated).
    fn encode(&self, enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>, desc: &MTLAccelerationStructureDescriptor, scratch: &Buffer, offset: usize, mode: BuildMode) {
        match mode {
            BuildMode::Build => enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&self.accel, desc, scratch, offset),
            BuildMode::Update => unsafe { enc.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(&self.accel, desc, None, Some(scratch), offset) },
        }
    }

    /// Record a rebuild (or in-place refit) of this TLAS from `instances`, with its scratch
    /// memory at `offset` of `scratch` (`scratch_size(mode)` bytes): the instances go to a
    /// buffer of this build (kept in `residency`), and the BLASes to hand to the TLAS at submit
    /// are returned.
    pub(crate) fn record_build_tlas(
        &self,
        enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
        instances: &[TlasInstanceImpl<'_>],
        residency: &mut Residency<'_>,
        scratch: &Buffer,
        offset: usize,
        mode: BuildMode,
    ) -> Result<PendingTlas> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let state = shared.lock().unwrap();
        if instances.len() as u32 > state.max_instances {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), state.max_instances)));
        }
        drop(state);
        let mut blases: Vec<Arc<dyn ResourceImpl>> = Vec::new();
        let mut list: Vec<Accel> = Vec::new();
        let descs = descriptors(instances, &mut blases, &mut list)?;
        let upload = self
            .gpu
            .device
            .newBufferWithLength_options(DESCRIPTOR_BYTES * descs.len().max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend("unable to create the TLAS instance buffer".into()))?;
        let ptr = upload.contents().as_ptr() as *mut MTLAccelerationStructureUserIDInstanceDescriptor;
        unsafe { std::ptr::copy_nonoverlapping(descs.as_ptr(), ptr, descs.len()) };
        let desc = tlas_descriptor(&upload, descs.len(), &list, self.flags);
        self.check_sizes(&desc, mode, "TLAS")?;
        self.encode(enc, &desc, scratch, offset, mode);
        let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*upload);
        residency.keep.push(r.retain());
        Ok(PendingTlas { state: shared.clone(), blases, resident: list })
    }

    /// Record a rebuild (or in-place refit) of this TLAS from the descriptor buffer of
    /// `instances`, with the count and BLAS table written so far (the core refuses a submit
    /// after another CPU write), and its scratch memory at `offset` of `scratch`. The build
    /// reads the descriptors when the GPU runs it, after the transform writes recorded or
    /// submitted before it. The BLASes to hand to the TLAS at submit are returned.
    pub(crate) fn record_build_tlas_from(
        &self,
        enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
        instances: &MetalTlasInstances,
        residency: &mut Residency<'_>,
        scratch: &Buffer,
        offset: usize,
        mode: BuildMode,
    ) -> Result<PendingTlas> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let table = instances.table.lock().unwrap_or_else(|e| e.into_inner());
        let desc = tlas_descriptor(&instances.buffer, table.count, &table.accels, self.flags);
        self.check_sizes(&desc, mode, "TLAS")?;
        self.encode(enc, &desc, scratch, offset, mode);
        let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*instances.buffer);
        residency.keep.push(r.retain());
        Ok(PendingTlas { state: shared.clone(), blases: table.blases.clone(), resident: table.accels.clone() })
    }

    pub(super) fn is_tlas(&self) -> bool {
        self.tlas.is_some()
    }

    /// The BLASes this TLAS references for work recorded now: those of the last build recorded
    /// earlier in this list, or else of the last submitted one (none for a BLAS).
    pub(super) fn resident(&self, residency: &Residency<'_>) -> Vec<Accel> {
        let Some(shared) = &self.tlas else { return Vec::new() };
        match residency.pending.iter().rev().find(|p| Arc::ptr_eq(&p.state, shared)) {
            Some(p) => p.resident.clone(),
            None => {
                let state = shared.lock().unwrap();
                match &state.list {
                    Some(list) if state.adopted => list.get(),
                    _ => state.resident.clone(),
                }
            }
        }
    }

    /// The acceleration structure, for an argument buffer entry (`bindless::HeapTable`).
    pub(super) fn accel(&self) -> &Accel {
        &self.accel
    }

    /// Bind at `index` of a compute encoder, with the BLASes it references made resident.
    pub(crate) fn bind(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, index: usize, residency: &mut Residency<'_>) {
        unsafe { enc.setAccelerationStructure_atBufferIndex(Some(&self.accel), index) };
        for blas in &self.resident(residency) {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**blas);
            enc.useResource_usage(r, MTLResourceUsage::Read);
            // useResource does not retain: kept until the work completes.
            residency.keep.push(r.retain());
        }
    }

    /// Bind this TLAS at `index` of the vertex and fragment stages of a render encoder, with the
    /// BLASes it references made resident for those stages (their references are only in the
    /// TLAS). The rasterizer only takes TLASes (`check_slot`).
    pub(super) fn bind_render(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, index: usize, residency: &mut Residency<'_>) {
        unsafe {
            enc.setVertexAccelerationStructure_atBufferIndex(Some(&self.accel), index);
            enc.setFragmentAccelerationStructure_atBufferIndex(Some(&self.accel), index);
        }
        for blas in &self.resident(residency) {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**blas);
            enc.useResource_usage_stages(r, MTLResourceUsage::Read, MTLRenderStages::Vertex | MTLRenderStages::Fragment);
            residency.keep.push(r.retain());
        }
    }
}

impl ResourceImpl for MetalAccel {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn set_label(&self, label: &str) {
        self.accel.setLabel(Some(&NSString::from_str(label)));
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
    fn is_acceleration_structure(&self) -> bool {
        true
    }
    /// The structure, and for a TLAS the list of the BLASes its adopters make resident (kept up
    /// to date from here on).
    fn export_native(&self) -> Result<crate::NativeResource> {
        let list = self.tlas.as_ref().map_or(0, |shared| {
            let mut state = shared.lock().unwrap();
            let state = &mut *state;
            let list = state.list.get_or_insert_with(|| BlasList::new(&state.resident));
            Retained::as_ptr(&list.0) as usize as u64
        });
        let accel = Retained::as_ptr(&self.accel) as *const () as usize as u64;
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [accel, list], offset: 0, state: crate::NATIVE_STATE_COMMON })
    }
    fn scratch_size(&self, mode: BuildMode) -> u64 {
        self.scratch[(mode == BuildMode::Update) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::super::command_list::Residency;
    use super::MetalAccel;
    use crate::*;

    /// The BLASes work recorded now makes resident for `tlas`, as addresses.
    fn resident(tlas: &Tlas) -> Vec<usize> {
        let accel = tlas.resource().inner.as_any().downcast_ref::<MetalAccel>().unwrap();
        accel.resident(&Residency { pending: &[], keep: &mut Vec::new() }).iter().map(|a| objc2::rc::Retained::as_ptr(a) as *const () as usize).collect()
    }

    /// An adopted TLAS makes resident the BLASes of its exporter's last submitted build (tracing
    /// it may work by luck when they are not: they can be resident for other reasons).
    #[test]
    fn adopted_tlas_follows_its_blases() {
        let Some(exporter) = Device::discover(BackendKind::Metal).ok().and_then(|d| d.into_iter().next()).filter(|d| d.capabilities().raytracing) else {
            println!("skipped: no Metal device with ray tracing");
            return;
        };
        let vertices = exporter.create_buffer(BufferDesc { size: 36, ..Default::default() }).unwrap();
        let blas = || exporter.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let (a, b, c) = (blas(), blas(), blas());
        let native = |b: &Blas| b.export_native().unwrap().handles[0] as usize;
        let place = |b| TlasInstance::new(b, TlasInstance::IDENTITY, 0);
        let tlas = exporter.create_tlas(2).unwrap();
        tlas.build(&[place(&a)]).unwrap();
        let exported = tlas.export_native().unwrap();
        assert_eq!(tlas.export_native().unwrap(), exported, "one list, however often it is exported");
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let adopted = unsafe { adopter.adopt_tlas(&exported, 2) }.unwrap();
        assert_eq!(resident(&adopted), [native(&a)]);
        tlas.build(&[place(&b), place(&c)]).unwrap();
        assert_eq!(resident(&adopted), [native(&b), native(&c)]);
        // Recorded builds count once submitted; an adopted TLAS exports the same list.
        let mut list = exporter.create_command_list().unwrap();
        list.build_tlas(&tlas, &[place(&c)], BuildMode::Build).unwrap();
        assert_eq!(resident(&adopted), [native(&b), native(&c)]);
        exporter.submit(list).unwrap().wait().unwrap();
        assert_eq!(resident(&adopted), [native(&c)]);
        assert_eq!(adopted.export_native().unwrap(), exported);
        // A BLAS is not adopted as a TLAS, nor the other way round.
        assert!(matches!(unsafe { adopter.adopt_tlas(&a.export_native().unwrap(), 2) }, Err(Error::Value(_))));
        assert!(matches!(unsafe { adopter.adopt_blas(&exported) }, Err(Error::Value(_))));
    }
}
