//! Vulkan acceleration structures for inline ray tracing (`VK_KHR_ray_query`), mirroring the
//! D3D12 backend: a BLAS is built from GPU buffers by every `build_blas`, a TLAS is rebuilt from
//! scratch by every `build_tlas` (in a command list, from an instance buffer the list owns).
//! Scratch memory is a region the list gives each build (`crate::scratch`); the list records
//! consecutive builds in one `vkCmdBuildAccelerationStructuresKHR` (`record_builds`).

use std::any::Any;
use std::sync::{Arc, Mutex};

use ash::vk;

use super::resource::VulkanResource;
use super::{Logical, vkerr};
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl, TlasInstancesImpl};
use crate::types::{BufferDesc, HeapType};
use crate::{AccelFlags, BlasDesc, BuildMode, BuildPreference, Error, GeometryDesc, GeometryFlags, IndexFormat, InstanceFlags, Result, TlasDesc, VertexFormat};

/// A raw buffer with device-local or host-visible memory and a device address.
pub(crate) struct RawBuffer {
    logical: Arc<Logical>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub address: u64,
    pub mapped: *mut u8,
}

// The mapping is only written while the GPU does not use the buffer.
unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    pub fn new(logical: &Arc<Logical>, size: u64, usage: vk::BufferUsageFlags, host_visible: bool) -> Result<Self> {
        let d = &logical.device;
        // Shared across the queue families in use (spec 2026-12-02-async-queues §6.2).
        let info = super::sharing(vk::BufferCreateInfo::default(), logical.concurrent()).size(size.max(256)).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let buffer = unsafe { d.create_buffer(&info, None) }.map_err(vkerr)?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let index = logical.memory_type(req.memory_type_bits, if host_visible { HeapType::Upload } else { HeapType::Default })?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index).push_next(&mut flags), None) }
            .map_err(|e| {
                unsafe { d.destroy_buffer(buffer, None) };
                Error::Backend(format!("unable to allocate acceleration structure memory: {e}"))
            })?;
        unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(vkerr)?;
        let address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let mapped = if host_visible { unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(vkerr)? as *mut u8 } else { std::ptr::null_mut() };
        Ok(Self { logical: logical.clone(), buffer, memory, address, mapped })
    }

    /// Give up the buffer without destroying it (see `Logical::retire`).
    pub fn into_raw(self) -> RawHandles {
        let me = std::mem::ManuallyDrop::new(self);
        // Release the Arc<Logical> the buffer held.
        drop(unsafe { std::ptr::read(&me.logical) });
        RawHandles { buffer: me.buffer, memory: me.memory, mapped: !me.mapped.is_null() }
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        let d = &self.logical.device;
        unsafe {
            if !self.mapped.is_null() {
                d.unmap_memory(self.memory);
            }
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

/// The handles of a [`RawBuffer`] destroyed once the GPU is done with it.
pub(crate) struct RawHandles {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: bool,
}

impl RawHandles {
    pub unsafe fn destroy(self, d: &ash::Device) {
        unsafe {
            if self.mapped {
                d.unmap_memory(self.memory);
            }
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

fn as_buffer<'a>(r: &'a dyn ResourceImpl, what: &str) -> Result<&'a VulkanResource> {
    let b = r.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value(format!("{what}: expected a vulkan Buffer")))?;
    b.buffer().ok_or_else(|| Error::Value(format!("{what}: expected a Buffer")))?;
    Ok(b)
}

/// A pooled scratch chunk: handles only (the pool lives in `Logical`; a `RawBuffer` would hold
/// an `Arc<Logical>` and keep it alive), destroyed by `Logical`.
pub(crate) struct ScratchChunk {
    pub handles: RawHandles,
    pub address: u64,
}

impl ScratchChunk {
    pub fn new(logical: &Arc<Logical>, size: u64) -> Result<Self> {
        let align = logical.scratch_alignment.max(1);
        let raw = RawBuffer::new(logical, size + align, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let address = raw.address.next_multiple_of(align);
        Ok(Self { handles: raw.into_raw(), address })
    }
}

/// A build waiting for the list to record it, with the inputs its info points to.
pub(crate) struct PreparedBuild {
    pub ty: vk::AccelerationStructureTypeKHR,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub mode: vk::BuildAccelerationStructureModeKHR,
    pub src: vk::AccelerationStructureKHR,
    pub dst: vk::AccelerationStructureKHR,
    pub scratch: u64,
    pub geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    pub ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
}

/// Record `builds` in one call (no barrier between them: distinct structures and scratch).
pub(crate) fn record_builds(logical: &Logical, cmd: vk::CommandBuffer, builds: &mut Vec<PreparedBuild>) -> Result<()> {
    if builds.is_empty() {
        return Ok(());
    }
    let accel = logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
    let infos: Vec<_> = builds
        .iter()
        .map(|b| {
            vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(b.ty)
                .flags(b.flags)
                .mode(b.mode)
                .src_acceleration_structure(b.src)
                .dst_acceleration_structure(b.dst)
                .geometries(&b.geometries)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: b.scratch })
        })
        .collect();
    let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = builds.iter().map(|b| b.ranges.as_slice()).collect();
    unsafe { accel.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
    builds.clear();
    Ok(())
}

/// The geometry of a BLAS build, its build ranges and its primitive counts.
type BlasInputs = (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<vk::AccelerationStructureBuildRangeInfoKHR>, Vec<u32>);

fn vertex_format(f: VertexFormat) -> vk::Format {
    match f {
        VertexFormat::F32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::F16x4 => vk::Format::R16G16B16A16_SFLOAT,
        VertexFormat::Snorm16x4 => vk::Format::R16G16B16A16_SNORM,
    }
}

fn geometry_flags(f: GeometryFlags) -> vk::GeometryFlagsKHR {
    let mut out = vk::GeometryFlagsKHR::empty();
    if f.opaque {
        out |= vk::GeometryFlagsKHR::OPAQUE;
    }
    if f.no_duplicate_any_hit {
        out |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
    }
    out
}

pub(crate) fn build_flags(flags: AccelFlags) -> vk::BuildAccelerationStructureFlagsKHR {
    let mut out = match flags.prefer {
        BuildPreference::FastTrace => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
        BuildPreference::FastBuild => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD,
    };
    if flags.allow_update {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    }
    out
}

pub(crate) fn instance_flags(f: InstanceFlags) -> vk::GeometryInstanceFlagsKHR {
    let mut out = vk::GeometryInstanceFlagsKHR::empty();
    if f.no_cull {
        out |= vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
    }
    // Q3: the same bit as D3D12's TRIANGLE_FRONT_COUNTERCLOCKWISE; test 4 checks they agree.
    if f.front_ccw {
        out |= vk::GeometryInstanceFlagsKHR::TRIANGLE_FLIP_FACING;
    }
    if f.force_opaque {
        out |= vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE;
    }
    if f.force_non_opaque {
        out |= vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE;
    }
    out
}

/// Geometries, ranges and primitive counts from the BLAS's descriptions. Sizing passes `None`:
/// maximum counts and null addresses, which `vkGetAccelerationStructureBuildSizesKHR` ignores.
/// A build passes its inputs.
fn blas_inputs(descs: &[GeometryDesc], geometry: Option<&[BlasGeometryImpl<'_>]>) -> Result<BlasInputs> {
    let mut geometries = Vec::with_capacity(descs.len());
    let mut ranges = Vec::with_capacity(descs.len());
    let mut counts = Vec::with_capacity(descs.len());
    for (k, d) in descs.iter().enumerate() {
        match (*d, geometry.map(|g| &g[k])) {
            (GeometryDesc::Triangles { vertex_format: vf, max_vertices, index_format, max_indices, flags }, g) => {
                let mut triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default().vertex_format(vertex_format(vf)).index_type(match index_format {
                    Some(IndexFormat::U32) => vk::IndexType::UINT32,
                    Some(IndexFormat::U16) => vk::IndexType::UINT16,
                    None => vk::IndexType::NONE_KHR,
                });
                let (vertices, primitives, primitive_offset) = match g {
                    Some(&BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }) => {
                        let v = as_buffer(vertices, "BLAS vertices")?;
                        triangles = triangles.vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: v.device_address()? + vertex_offset }).vertex_stride(vertex_stride as u64);
                        match indices {
                            Some(i) => {
                                let i = as_buffer(i, "BLAS indices")?;
                                triangles = triangles.index_data(vk::DeviceOrHostAddressConstKHR { device_address: i.device_address()? });
                                // primitiveOffset carries the index offset (spec §4.2); firstVertex stays 0.
                                let offset = u32::try_from(index_offset).map_err(|_| Error::Value(format!("BLAS index offset {index_offset}: Vulkan takes at most {} bytes", u32::MAX)))?;
                                (vertex_count, index_count / 3, offset)
                            }
                            None => (vertex_count, vertex_count / 3, 0),
                        }
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (max_vertices, if index_format.is_some() { max_indices / 3 } else { max_vertices / 3 }, 0),
                };
                triangles = triangles.max_vertex(vertices.saturating_sub(1));
                geometries.push(
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                        .flags(geometry_flags(flags)),
                );
                ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitives).primitive_offset(primitive_offset));
                counts.push(primitives);
            }
            (GeometryDesc::Aabbs { max_count, flags }, g) => {
                let (data, count) = match g {
                    Some(&BlasGeometryImpl::Aabbs { aabbs, offset, stride, count }) => {
                        let b = as_buffer(aabbs, "BLAS AABBs")?;
                        (vk::AccelerationStructureGeometryAabbsDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: b.device_address()? + offset }).stride(stride as u64), count)
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (vk::AccelerationStructureGeometryAabbsDataKHR::default().stride(24), max_count),
                };
                geometries.push(
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::AABBS)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: data })
                        .flags(geometry_flags(flags)),
                );
                ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count));
                counts.push(count);
            }
        }
    }
    Ok((geometries, ranges, counts))
}

pub struct VulkanAccelerationStructure {
    logical: Arc<Logical>,
    pub(crate) handle: vk::AccelerationStructureKHR,
    pub(crate) address: u64,
    _storage: RawBuffer,
    info: ResourceInfo,
    tlas: Option<Arc<Mutex<TlasState>>>,
    /// Scratch bytes of a build and of an update.
    scratch: [u64; 2],
    /// The BLAS's geometry descriptions (empty for a TLAS): builds take formats and flags from them.
    descs: Vec<GeometryDesc>,
    flags: AccelFlags,
}

struct TlasState {
    max: u32,
    /// BLASes of the last submitted build, kept alive while the TLAS references them.
    blases: Vec<Arc<dyn ResourceImpl>>,
}

/// The BLASes of a recorded TLAS build: they become the TLAS's set when the list is submitted
/// (in submission order), and are dropped with a list that never is. A recorded list applies a
/// clone at every submission.
#[derive(Clone)]
pub(crate) struct PendingBlases {
    state: Arc<Mutex<TlasState>>,
    blases: Vec<Arc<dyn ResourceImpl>>,
}

impl PendingBlases {
    /// The list holding the build was submitted. The BLASes the TLAS referenced before drop
    /// after the core's device state lock (their `Drop` waits for the GPU).
    pub(crate) fn apply(self) {
        let old = std::mem::replace(&mut self.state.lock().unwrap().blases, self.blases);
        crate::backend::release_after_lock(old);
    }
}

unsafe impl Send for VulkanAccelerationStructure {}
unsafe impl Sync for VulkanAccelerationStructure {}

impl VulkanAccelerationStructure {
    fn create(logical: &Arc<Logical>, ty: vk::AccelerationStructureTypeKHR, size: u64) -> Result<(vk::AccelerationStructureKHR, u64, RawBuffer)> {
        let accel = logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let storage = RawBuffer::new(logical, size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default().buffer(storage.buffer).size(size).ty(ty);
        let handle = unsafe { accel.create_acceleration_structure(&info, None) }.map_err(vkerr)?;
        let address = unsafe { accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle)) };
        Ok((handle, address, storage))
    }

    /// A BLAS sized for `desc`, not built yet: a command list builds it (`prepare_build_blas`).
    pub fn new_blas(logical: Arc<Logical>, desc: &BlasDesc<'_>) -> Result<Self> {
        let accel = logical.accel.clone().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let (geometries, _, counts) = blas_inputs(desc.geometry, None)?;
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(build_flags(desc.flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build, &counts, &mut sizes) };
        if sizes.acceleration_structure_size == 0 {
            return Err(Error::Value("invalid BLAS geometry".into()));
        }
        let (handle, address, storage) = Self::create(&logical, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, sizes.acceleration_structure_size)?;
        Ok(Self {
            logical,
            handle,
            address,
            _storage: storage,
            info: info(sizes.acceleration_structure_size),
            tlas: None,
            scratch: [sizes.build_scratch_size, sizes.update_scratch_size],
            descs: desc.geometry.to_vec(),
            flags: desc.flags,
        })
    }

    /// The build (or in-place update) of this BLAS from `geometry` (checked against its
    /// descriptions), with its scratch memory at device address `scratch`, for the list to
    /// record.
    pub fn prepare_build_blas(&self, geometry: &[BlasGeometryImpl<'_>], scratch: u64, mode: BuildMode) -> Result<PreparedBuild> {
        if self.tlas.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        self.logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let (geometries, ranges, _) = blas_inputs(&self.descs, Some(geometry))?;
        let update = mode == BuildMode::Update;
        Ok(PreparedBuild {
            ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            flags: build_flags(self.flags),
            mode: if update { vk::BuildAccelerationStructureModeKHR::UPDATE } else { vk::BuildAccelerationStructureModeKHR::BUILD },
            // In place: the source is the destination.
            src: if update { self.handle } else { vk::AccelerationStructureKHR::null() },
            dst: self.handle,
            scratch,
            geometries,
            ranges,
        })
    }

    pub fn new_tlas(logical: Arc<Logical>, desc: &TlasDesc) -> Result<Self> {
        let accel = logical.accel.clone().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let max = desc.max_instances;
        // Build sizes do not depend on where the instances are.
        let geometry = [instances_geometry(0)];
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(build_flags(desc.flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build, &[max], &mut sizes) };
        let (handle, address, storage) = Self::create(&logical, vk::AccelerationStructureTypeKHR::TOP_LEVEL, sizes.acceleration_structure_size)?;
        Ok(Self {
            logical,
            handle,
            address,
            _storage: storage,
            info: info(sizes.acceleration_structure_size),
            tlas: Some(Arc::new(Mutex::new(TlasState { max, blases: Vec::new() }))),
            scratch: [sizes.build_scratch_size, sizes.update_scratch_size],
            descs: Vec::new(),
            flags: desc.flags,
        })
    }

    /// A rebuild (or in-place update) of this TLAS from `instances`, with its scratch memory at
    /// device address `scratch`, for the list to record. Also returns the instance buffer, to
    /// keep until the work completes, and the BLASes to hand to the TLAS at submit.
    pub fn prepare_build_tlas(&self, instances: &[TlasInstanceImpl<'_>], scratch: u64, mode: BuildMode) -> Result<(PreparedBuild, RawBuffer, PendingBlases)> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        self.logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let state = shared.lock().unwrap();
        if instances.len() as u32 > state.max {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), state.max)));
        }
        let instance_size = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
        let mut blases = Vec::with_capacity(instances.len());
        let mut descs = Vec::with_capacity(instances.len());
        for inst in instances {
            descs.push(instance_desc(inst)?);
            blases.push(inst.blas.clone());
        }
        let upload = RawBuffer::new(&self.logical, instance_size * descs.len().max(1) as u64, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, true)?;
        for (i, desc) in descs.into_iter().enumerate() {
            unsafe { std::ptr::write_unaligned((upload.mapped as *mut vk::AccelerationStructureInstanceKHR).add(i), desc) };
        }
        // Host writes to the instance buffer (coherent memory) are visible at submission.
        let update = mode == BuildMode::Update;
        let build = PreparedBuild {
            ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            flags: build_flags(self.flags),
            mode: if update { vk::BuildAccelerationStructureModeKHR::UPDATE } else { vk::BuildAccelerationStructureModeKHR::BUILD },
            // In place: the source is the destination.
            src: if update { self.handle } else { vk::AccelerationStructureKHR::null() },
            dst: self.handle,
            scratch,
            geometries: vec![instances_geometry(upload.address)],
            ranges: vec![vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances.len() as u32)],
        };
        Ok((build, upload, PendingBlases { state: shared.clone(), blases }))
    }

    /// A rebuild (or in-place update) of this TLAS from all of `instances`' room, read when the
    /// GPU runs the build, for the list to record; the core hands the TLAS its BLASes at submit.
    pub fn prepare_build_tlas_from(&self, instances: &VulkanTlasInstances, scratch: u64, mode: BuildMode) -> Result<PreparedBuild> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        self.logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let max = shared.lock().unwrap().max;
        if instances.max > max {
            return Err(Error::Value(format!("instances with room for {}, the TLAS holds at most {max}", instances.max)));
        }
        let update = mode == BuildMode::Update;
        Ok(PreparedBuild {
            ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            flags: build_flags(self.flags),
            mode: if update { vk::BuildAccelerationStructureModeKHR::UPDATE } else { vk::BuildAccelerationStructureModeKHR::BUILD },
            // In place: the source is the destination.
            src: if update { self.handle } else { vk::AccelerationStructureKHR::null() },
            dst: self.handle,
            scratch,
            geometries: vec![instances_geometry(instances.buffer.address)],
            ranges: vec![vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances.max)],
        })
    }
}

/// The native instance of `inst`.
fn instance_desc(inst: &TlasInstanceImpl<'_>) -> Result<vk::AccelerationStructureInstanceKHR> {
    let blas = inst
        .blas
        .as_any()
        .downcast_ref::<VulkanAccelerationStructure>()
        .filter(|b| b.tlas.is_none())
        .ok_or_else(|| Error::Value("TLAS instances must reference vulkan BLASes".into()))?;
    let mut matrix = [0f32; 12];
    for r in 0..3 {
        matrix[r * 4..r * 4 + 4].copy_from_slice(&inst.transform[r]);
    }
    let flags = instance_flags(inst.flags);
    Ok(vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix },
        instance_custom_index_and_mask: vk::Packed24_8::new(inst.id & 0x00ff_ffff, inst.mask),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(inst.hit_group & 0x00ff_ffff, flags.as_raw() as u8),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas.address },
    })
}

/// TLAS instances read when the GPU runs a build (spec 2026-12-02-reusable-command-lists §3.2):
/// `max` instances in a host-visible buffer, mapped for the object's life (host writes before a
/// submission are visible to it). Unused instances are inactive: a null BLAS reference and
/// mask 0.
pub struct VulkanTlasInstances {
    logical: Arc<Logical>,
    buffer: RawBuffer,
    max: u32,
}

impl VulkanTlasInstances {
    /// The instance buffer, the destination of `write_tlas_transforms`' copies.
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer.buffer
    }

    pub fn new(logical: Arc<Logical>, max: u32) -> Result<Self> {
        let size = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64 * max as u64;
        // TRANSFER_DST: `write_tlas_transforms` copies transforms into it on the GPU.
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = RawBuffer::new(&logical, size, usage, true)?;
        let out = Self { logical, buffer, max };
        out.write(&[])?;
        Ok(out)
    }
}

impl TlasInstancesImpl for VulkanTlasInstances {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn write(&self, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        if instances.len() > self.max as usize {
            return Err(Error::Value(format!("{} instances, room for {}", instances.len(), self.max)));
        }
        let descs = instances.iter().map(instance_desc).collect::<Result<Vec<_>>>()?;
        let inactive = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix: [0.0; 12] },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: 0 },
        };
        let out = self.buffer.mapped as *mut vk::AccelerationStructureInstanceKHR;
        for i in 0..self.max as usize {
            let desc = descs.get(i).copied().unwrap_or(inactive);
            unsafe { std::ptr::write_unaligned(out.add(i), desc) };
        }
        Ok(())
    }
    fn write_range(&self, first: u32, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        if first as u64 + instances.len() as u64 > self.max as u64 {
            return Err(Error::Value(format!("instances {first}..{}, room for {}", first as u64 + instances.len() as u64, self.max)));
        }
        let descs = instances.iter().map(instance_desc).collect::<Result<Vec<_>>>()?;
        let out = self.buffer.mapped as *mut vk::AccelerationStructureInstanceKHR;
        for (i, desc) in descs.into_iter().enumerate() {
            unsafe { std::ptr::write_unaligned(out.add(first as usize + i), desc) };
        }
        Ok(())
    }
}

impl Drop for VulkanTlasInstances {
    fn drop(&mut self) {
        // As the acceleration structures: nothing may still read the instances.
        self.logical.wait_idle_all();
    }
}

fn instances_geometry(address: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(vk::AccelerationStructureGeometryDataKHR {
        instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: address }),
    })
}

fn info(size: u64) -> ResourceInfo {
    ResourceInfo { texture: None, buffer: None::<BufferDesc>, size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default }
}

impl ResourceImpl for VulkanAccelerationStructure {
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
    fn is_acceleration_structure(&self) -> bool {
        true
    }
    fn scratch_size(&self, mode: BuildMode) -> u64 {
        self.scratch[(mode == BuildMode::Update) as usize]
    }
    fn hold_blases(&self, blases: Vec<Arc<dyn ResourceImpl>>) {
        if let Some(t) = &self.tlas {
            let old = std::mem::replace(&mut t.lock().unwrap().blases, blases);
            crate::backend::release_after_lock(old);
        }
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.handle, label);
        self.logical.name(self._storage.buffer, label);
    }
}

impl Drop for VulkanAccelerationStructure {
    fn drop(&mut self) {
        // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
        self.logical.wait_idle_all();
        if let Some(accel) = &self.logical.accel {
            unsafe { accel.destroy_acceleration_structure(self.handle, None) };
        }
    }
}
