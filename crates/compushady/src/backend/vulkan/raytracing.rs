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
use crate::backend::BlasMicromapImpl;
use crate::{AccelFlags, BlasDesc, MicromapFormat, MicromapUsage, BuildMode, BuildPreference, Error, GeometryDesc, GeometryFlags, IndexFormat, InstanceFlags, Result, TlasDesc, VertexFormat};

/// Where a [`RawBuffer`]'s memory comes from.
pub(crate) enum BufferMemory {
    /// A range of a `Logical::buffer_blocks` block.
    Block(super::suballoc::Allocation),
    /// A range of a `Logical::compact_blocks` block.
    ToCompact(super::suballoc::Allocation),
    /// Memory of its own: the driver requires a dedicated allocation for the buffer.
    Dedicated(vk::DeviceMemory),
}

/// A raw buffer with device-local or host-visible memory and a device address. Its memory is a
/// range of a large block (`Logical::buffer_blocks`): a scene has a BLAS per model, and drivers
/// cap the number of allocations (4096 on NVIDIA's Windows driver).
pub(crate) struct RawBuffer {
    logical: Arc<Logical>,
    pub buffer: vk::Buffer,
    memory: BufferMemory,
    pub address: u64,
    pub mapped: *mut u8,
}

// The mapping is only written while the GPU does not use the buffer.
unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

/// Memory for `buffer` (of requirements `req`) of type `index`: a range of a block, or its own
/// when `dedicated`. Returns the memory, its offset and the mapping of that offset (null when
/// not host-visible).
fn place(logical: &Logical, buffer: vk::Buffer, req: vk::MemoryRequirements, index: u32, dedicated: bool, host_visible: bool, to_compact: bool) -> std::result::Result<(BufferMemory, vk::DeviceMemory, u64, *mut u8), vk::Result> {
    let d = &logical.device;
    let new_memory = |size: u64, dedicated: Option<vk::Buffer>, map: bool| -> std::result::Result<super::BlockMemory, vk::Result> {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(dedicated.unwrap_or_default());
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(index).push_next(&mut flags);
        if dedicated.is_some() {
            info = info.push_next(&mut dedicated_info);
        }
        let memory = logical.allocate_memory(&info)?;
        let mapped = if map {
            match unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                Ok(p) => p as usize,
                Err(e) => {
                    unsafe { logical.free_memory(memory) };
                    return Err(e);
                }
            }
        } else {
            0
        };
        Ok(super::BlockMemory { memory, mapped })
    };
    let ptr = |b: &super::BlockMemory, offset: u64| if !host_visible { std::ptr::null_mut() } else { (b.mapped + offset as usize) as *mut u8 };
    if dedicated {
        let b = new_memory(req.size, Some(buffer), host_visible)?;
        return Ok((BufferMemory::Dedicated(b.memory), b.memory, 0, ptr(&b, 0)));
    }
    // 256: the alignment of acceleration structure offsets and micromap inputs, whatever the
    // buffer asks.
    let align = req.alignment.max(256).next_power_of_two();
    let block_size = logical.block_size(index);
    let blocks = if to_compact { &logical.compact_blocks } else { &logical.buffer_blocks };
    // Blocks are shared by memory type: where one type serves both kinds of buffers (llvmpipe,
    // unified memory), a block made for a GPU-only buffer holds host-visible ones later.
    let map = logical.mem_props.memory_types[index as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
    let (a, b) = blocks.lock().unwrap_or_else(|e| e.into_inner()).alloc(index, req.size, align, block_size, |size| new_memory(size, None, map))?;
    let memory = if to_compact { BufferMemory::ToCompact(a) } else { BufferMemory::Block(a) };
    Ok((memory, b.memory, a.offset, ptr(&b, a.offset)))
}

impl RawBuffer {
    pub fn new(logical: &Arc<Logical>, size: u64, usage: vk::BufferUsageFlags, host_visible: bool) -> Result<Self> {
        Self::placed(logical, size, usage, host_visible, false)
    }

    /// `new`, in `Logical::compact_blocks` when `to_compact`.
    fn placed(logical: &Arc<Logical>, size: u64, usage: vk::BufferUsageFlags, host_visible: bool, to_compact: bool) -> Result<Self> {
        let d = &logical.device;
        // Shared across the queue families in use (spec 2026-12-02-async-queues §6.2).
        let info = super::sharing(vk::BufferCreateInfo::default(), logical.concurrent()).size(size.max(256)).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let buffer = unsafe { d.create_buffer(&info, None) }.map_err(vkerr)?;
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        unsafe { d.get_buffer_memory_requirements2(&vk::BufferMemoryRequirementsInfo2::default().buffer(buffer), &mut req2) };
        let req = req2.memory_requirements;
        let dedicated = dedicated.requires_dedicated_allocation != 0;
        // Every type in turn: host-visible VRAM is a small heap other processes fill too, and
        // system memory follows it (`Logical::memory_types`).
        let types = logical.memory_types(req.memory_type_bits, if host_visible { HeapType::Upload } else { HeapType::Default });
        let mut placed = Err(Error::Backend("no compatible vulkan memory type".into()));
        for index in types {
            placed = place(logical, buffer, req, index, dedicated, host_visible, to_compact).map_err(|e| {
                let live = logical.live_allocations();
                Error::Backend(format!("unable to allocate acceleration structure memory ({} bytes, {live} of {} allocations in use): {e}", req.size, logical.max_allocations))
            });
            if placed.is_ok() {
                break;
            }
        }
        let (memory, device_memory, offset, mapped) = placed.inspect_err(|_| unsafe { d.destroy_buffer(buffer, None) })?;
        let mut out = Self { logical: logical.clone(), buffer, memory, address: 0, mapped };
        // Dropping `out` on failure destroys the buffer and gives the memory back.
        unsafe { d.bind_buffer_memory(buffer, device_memory, offset) }.map_err(vkerr)?;
        out.address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(out)
    }

    /// Give up the buffer without destroying it (see `Logical::retire`).
    pub fn into_raw(self) -> RawHandles {
        let me = std::mem::ManuallyDrop::new(self);
        // Release the Arc<Logical> the buffer held.
        drop(unsafe { std::ptr::read(&me.logical) });
        RawHandles { buffer: me.buffer, memory: unsafe { std::ptr::read(&me.memory) } }
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        unsafe { self.logical.device.destroy_buffer(self.buffer, None) };
        release(&self.logical, &self.memory);
    }
}

/// Give a buffer's memory back (its buffer destroyed).
fn release(logical: &Logical, memory: &BufferMemory) {
    match memory {
        BufferMemory::Block(a) => logical.free_block_range(&logical.buffer_blocks, a),
        BufferMemory::ToCompact(a) => logical.free_block_range(&logical.compact_blocks, a),
        BufferMemory::Dedicated(m) => unsafe { logical.free_memory(*m) },
    }
}

/// The handles of a [`RawBuffer`] destroyed once the GPU is done with it.
pub(crate) struct RawHandles {
    buffer: vk::Buffer,
    memory: BufferMemory,
}

impl RawHandles {
    pub unsafe fn destroy(self, logical: &Logical) {
        unsafe { logical.device.destroy_buffer(self.buffer, None) };
        release(logical, &self.memory);
    }
}

pub(crate) fn as_buffer<'a>(r: &'a dyn ResourceImpl, what: &str) -> Result<&'a VulkanResource> {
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
    /// The micromap links the triangle geometries point to (`link_micromaps`).
    pub _micromaps: Vec<Box<vk::AccelerationStructureTrianglesOpacityMicromapEXT<'static>>>,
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

pub(crate) fn vertex_format(f: VertexFormat) -> vk::Format {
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
    if flags.compact {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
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
    /// The buffer the structure lives in; `None` for one adopted from another copy of the
    /// crate, whose handle and storage that copy owns.
    _storage: Option<RawBuffer>,
    /// The storage buffer's handle (also of an adopted structure): what `export_native` gives.
    storage_buffer: vk::Buffer,
    info: ResourceInfo,
    tlas: Option<Arc<Mutex<TlasState>>>,
    /// Scratch bytes of a build and of an update.
    scratch: [u64; 2],
    /// The BLAS's geometry descriptions (empty for a TLAS): builds take formats and flags from them.
    descs: Vec<GeometryDesc>,
    flags: AccelFlags,
    /// The opacity micromap of each geometry (empty: none).
    micromaps: Vec<Option<MicromapBinding>>,
}

/// A BLAS geometry's micromap: what its builds link (`link_micromaps`).
#[derive(Clone)]
struct MicromapBinding {
    micromap: vk::MicromapEXT,
    /// The micromap object, alive as long as the BLAS that references it.
    _keep: Arc<dyn ResourceImpl>,
    usage: Vec<vk::MicromapUsageEXT>,
    /// Device address of the first index.
    indices: u64,
    index_type: vk::IndexType,
    index_stride: u64,
    base_triangle: u32,
}

/// Link the micromaps of `bindings` to their triangle geometries (null indices for sizing). The returned structures are what the geometries point to: keep them until the
/// build is recorded. The usage counts point into `bindings`.
fn link_micromaps(geometries: &mut [vk::AccelerationStructureGeometryKHR<'static>], bindings: &[Option<MicromapBinding>], sizing: bool) -> Vec<Box<vk::AccelerationStructureTrianglesOpacityMicromapEXT<'static>>> {
    let mut out = Vec::new();
    for (g, b) in geometries.iter_mut().zip(bindings) {
        let Some(b) = b else { continue };
        let mut link = Box::new(vk::AccelerationStructureTrianglesOpacityMicromapEXT::default());
        link.index_type = b.index_type;
        // Sizing ignores the index buffer's address but not the micromap: a BLAS sized without
        // it is too small for the build that links it (VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-10126).
        link.index_buffer = vk::DeviceOrHostAddressConstKHR { device_address: if sizing { 0 } else { b.indices } };
        link.index_stride = b.index_stride;
        link.base_triangle = b.base_triangle;
        link.usage_counts_count = b.usage.len() as u32;
        link.p_usage_counts = b.usage.as_ptr();
        link.micromap = b.micromap;
        g.geometry.triangles.p_next = &*link as *const vk::AccelerationStructureTrianglesOpacityMicromapEXT<'static> as *const std::ffi::c_void;
        out.push(link);
    }
    out
}

/// The native usage counts of `usage`, checked against the device's subdivision levels.
fn micromap_usage(logical: &Logical, usage: &[MicromapUsage]) -> Result<Vec<vk::MicromapUsageEXT>> {
    let (_, max2, max4) = logical.micromap.as_ref().ok_or_else(|| Error::Unsupported("opacity micromaps on this vulkan device".into()))?;
    usage
        .iter()
        .map(|u| {
            let max = match u.format {
                MicromapFormat::TwoState => *max2,
                MicromapFormat::FourState => *max4,
            };
            if u.subdivision_level > max {
                return Err(Error::Value(format!("micromap subdivision level {}: the device goes up to {max} for {:?}", u.subdivision_level, u.format)));
            }
            Ok(vk::MicromapUsageEXT { count: u.count, subdivision_level: u.subdivision_level, format: u.format.raw() as u32 })
        })
        .collect()
}

/// An opacity micromap (VK_EXT_opacity_micromap) and the build scratch of its usage.
pub struct VulkanMicromap {
    logical: Arc<Logical>,
    handle: vk::MicromapEXT,
    _storage: RawBuffer,
    info: ResourceInfo,
    usage: Vec<vk::MicromapUsageEXT>,
    scratch: u64,
}

unsafe impl Send for VulkanMicromap {}
unsafe impl Sync for VulkanMicromap {}

impl VulkanMicromap {
    fn build_info<'a>(usage: &'a [vk::MicromapUsageEXT]) -> vk::MicromapBuildInfoEXT<'a> {
        vk::MicromapBuildInfoEXT::default()
            .ty(vk::MicromapTypeEXT::OPACITY_MICROMAP)
            .flags(vk::BuildMicromapFlagsEXT::PREFER_FAST_TRACE)
            .mode(vk::BuildMicromapModeEXT::BUILD)
            .usage_counts(usage)
    }

    pub fn new(logical: Arc<Logical>, usage: &[MicromapUsage]) -> Result<Self> {
        let usage = micromap_usage(&logical, usage)?;
        let mm = &logical.micromap.as_ref().unwrap().0;
        let build = Self::build_info(&usage);
        let mut sizes = vk::MicromapBuildSizesInfoEXT::default();
        unsafe { (mm.fp().get_micromap_build_sizes_ext)(logical.device.handle(), vk::AccelerationStructureBuildTypeKHR::DEVICE, &build, &mut sizes) };
        if sizes.micromap_size == 0 {
            return Err(Error::Value("invalid micromap usage".into()));
        }
        let storage = RawBuffer::new(&logical, sizes.micromap_size, vk::BufferUsageFlags::MICROMAP_STORAGE_EXT, false)?;
        let create = vk::MicromapCreateInfoEXT::default().buffer(storage.buffer).size(sizes.micromap_size).ty(vk::MicromapTypeEXT::OPACITY_MICROMAP);
        let mut handle = vk::MicromapEXT::null();
        unsafe { (mm.fp().create_micromap_ext)(logical.device.handle(), &create, std::ptr::null(), &mut handle) }.result().map_err(vkerr)?;
        Ok(Self { logical, handle, _storage: storage, info: info(sizes.micromap_size), usage, scratch: sizes.build_scratch_size })
    }

    /// Record the build from the data and triangle records at device addresses `data` and
    /// `triangles` (multiples of 256, checked), with scratch memory at `scratch`.
    pub fn record_build(&self, cmd: vk::CommandBuffer, data: u64, triangles: u64, scratch: u64) -> Result<()> {
        if data % crate::MICROMAP_BUILD_ALIGNMENT != 0 || triangles % crate::MICROMAP_BUILD_ALIGNMENT != 0 {
            return Err(Error::Value(format!("micromap data and triangle addresses must be multiples of {}", crate::MICROMAP_BUILD_ALIGNMENT)));
        }
        let mm = &self.logical.micromap.as_ref().ok_or_else(|| Error::Unsupported("opacity micromaps on this vulkan device".into()))?.0;
        let info = Self::build_info(&self.usage)
            .dst_micromap(self.handle)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: data })
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch })
            .triangle_array(vk::DeviceOrHostAddressConstKHR { device_address: triangles })
            .triangle_array_stride(crate::MICROMAP_TRIANGLE_SIZE);
        unsafe { (mm.fp().cmd_build_micromaps_ext)(cmd, 1, &info) };
        Ok(())
    }
}

impl ResourceImpl for VulkanMicromap {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        Err(Error::Value("micromaps are not CPU visible".into()))
    }
    fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
        Err(Error::Value("micromaps are not CPU visible".into()))
    }
    fn is_acceleration_structure(&self) -> bool {
        true
    }
    fn scratch_size(&self, _mode: BuildMode) -> u64 {
        self.scratch
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.handle, label);
        self.logical.name(self._storage.buffer, label);
    }
}

impl Drop for VulkanMicromap {
    fn drop(&mut self) {
        self.logical.wait_idle_all();
        if let Some((mm, _, _)) = &self.logical.micromap {
            unsafe { (mm.fp().destroy_micromap_ext)(self.logical.device.handle(), self.handle, std::ptr::null()) };
        }
    }
}

struct TlasState {
    max: u32,
    /// BLASes of the last submitted build, kept alive while the TLAS references them (a list
    /// of them, or the tracker's set: `hold_blases`).
    blases: Arc<dyn std::any::Any + Send + Sync>,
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
        let old = std::mem::replace(&mut self.state.lock().unwrap().blases, Arc::new(self.blases));
        crate::backend::release_after_lock(old);
    }
}

unsafe impl Send for VulkanAccelerationStructure {}
unsafe impl Sync for VulkanAccelerationStructure {}

impl VulkanAccelerationStructure {
    fn create(logical: &Arc<Logical>, ty: vk::AccelerationStructureTypeKHR, size: u64, to_compact: bool) -> Result<(vk::AccelerationStructureKHR, u64, RawBuffer)> {
        let accel = logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let storage = RawBuffer::placed(logical, size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false, to_compact)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default().buffer(storage.buffer).size(size).ty(ty);
        let handle = unsafe { accel.create_acceleration_structure(&info, None) }.map_err(vkerr)?;
        let address = unsafe { accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle)) };
        Ok((handle, address, storage))
    }

    /// A BLAS (`tlas: None`) or a TLAS of room for `tlas` instances exported by another copy of
    /// the crate (`export_native`: the `VkAccelerationStructureKHR`, then its storage
    /// `VkBuffer`). Only traced and referenced from TLASes here: the core refuses its builds.
    ///
    /// # Safety
    /// `native` names a live structure of this `VkDevice`, outliving the result.
    pub unsafe fn adopt(logical: Arc<Logical>, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Self> {
        use vk::Handle;
        let accel = logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let handle = vk::AccelerationStructureKHR::from_raw(native.handles[0]);
        let storage_buffer = vk::Buffer::from_raw(native.handles[1]);
        if handle == vk::AccelerationStructureKHR::null() || storage_buffer == vk::Buffer::null() {
            return Err(Error::Value("the native acceleration structure has a null VkAccelerationStructureKHR or VkBuffer".into()));
        }
        let address = unsafe { accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle)) };
        let size = unsafe { logical.device.get_buffer_memory_requirements(storage_buffer) }.size;
        Ok(Self {
            logical,
            handle,
            address,
            _storage: None,
            storage_buffer,
            info: info(size),
            tlas: tlas.map(|max| Arc::new(Mutex::new(TlasState { max, blases: Arc::new(()) }))),
            scratch: [0, 0],
            descs: Vec::new(),
            flags: AccelFlags::default(),
            micromaps: Vec::new(),
        })
    }

    /// A BLAS sized for `desc`, not built yet: a command list builds it (`prepare_build_blas`).
    pub fn new_blas(logical: Arc<Logical>, desc: &BlasDesc<'_>) -> Result<Self> {
        Self::new_blas_linked(logical, desc, Vec::new())
    }

    /// A BLAS whose builds link a micromap to some of its triangle geometries.
    pub fn new_blas_with_micromaps(logical: Arc<Logical>, desc: &BlasDesc<'_>, micromaps: &[Option<BlasMicromapImpl<'_>>]) -> Result<Self> {
        let mut bindings = Vec::with_capacity(micromaps.len());
        for m in micromaps {
            let Some(m) = m else {
                bindings.push(None);
                continue;
            };
            let micromap = m.micromap.as_any().downcast_ref::<VulkanMicromap>().ok_or_else(|| Error::Value("expected a vulkan Micromap".into()))?;
            let (index_type, index_stride) = match m.index_format {
                IndexFormat::U16 => (vk::IndexType::UINT16, 2),
                IndexFormat::U32 => (vk::IndexType::UINT32, 4),
            };
            bindings.push(Some(MicromapBinding {
                micromap: micromap.handle,
                _keep: m.micromap.clone(),
                usage: micromap_usage(&logical, m.usage)?,
                indices: as_buffer(m.indices, "micromap indices")?.device_address()? + m.index_offset,
                index_type,
                index_stride,
                base_triangle: m.base_triangle,
            }));
        }
        Self::new_blas_linked(logical, desc, bindings)
    }

    fn new_blas_linked(logical: Arc<Logical>, desc: &BlasDesc<'_>, micromaps: Vec<Option<MicromapBinding>>) -> Result<Self> {
        let accel = logical.accel.clone().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let (mut geometries, _, counts) = blas_inputs(desc.geometry, None)?;
        let _links = link_micromaps(&mut geometries, &micromaps, true);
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
        let (handle, address, storage) = Self::create(&logical, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, sizes.acceleration_structure_size, desc.flags.compact)?;
        Ok(Self {
            logical,
            handle,
            address,
            storage_buffer: storage.buffer,
            _storage: Some(storage),
            info: info(sizes.acceleration_structure_size),
            tlas: None,
            scratch: [sizes.build_scratch_size, sizes.update_scratch_size],
            descs: desc.geometry.to_vec(),
            flags: desc.flags,
            micromaps,
        })
    }

    /// Copies of `blases` in their compacted sizes (`DeviceImpl::compact_blases`).
    pub fn compact(logical: &Arc<Logical>, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        let accel = logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let sources = blases
            .iter()
            .map(|b| b.as_any().downcast_ref::<Self>().ok_or_else(|| Error::Value("expected a vulkan BLAS".into())))
            .collect::<Result<Vec<_>>>()?;
        let handles: Vec<_> = sources.iter().map(|s| s.handle).collect();
        let barrier = |d: &ash::Device, cmd, to: vk::PipelineStageFlags| {
            let memory = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR)];
            unsafe { d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR, to, vk::DependencyFlags::empty(), &memory, &[], &[]) };
        };
        let ty = vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        let create = vk::QueryPoolCreateInfo::default().query_type(ty).query_count(handles.len() as u32);
        let pool = unsafe { logical.device.create_query_pool(&create, None) }.map_err(vkerr)?;
        let mut sizes = vec![0u64; handles.len()];
        let queried = logical
            .submit(|d, cmd| {
                barrier(d, cmd, vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR);
                unsafe {
                    d.cmd_reset_query_pool(cmd, pool, 0, handles.len() as u32);
                    accel.cmd_write_acceleration_structures_properties(cmd, &handles, ty, pool, 0);
                }
            })
            .and_then(|_| unsafe { logical.device.get_query_pool_results(pool, 0, &mut sizes, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(vkerr));
        unsafe { logical.device.destroy_query_pool(pool, None) };
        queried?;
        let mut copies = Vec::with_capacity(sources.len());
        for (s, &size) in sources.iter().zip(&sizes) {
            // (A driver that has no size to give: the original's.)
            let size = if size == 0 { s.info.size } else { size };
            let (handle, address, storage) = Self::create(logical, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, size, false)?;
            copies.push(Self {
                logical: logical.clone(),
                handle,
                address,
                storage_buffer: storage.buffer,
                _storage: Some(storage),
                info: info(size),
                tlas: None,
                scratch: [0, 0],
                descs: s.descs.clone(),
                flags: s.flags,
                micromaps: s.micromaps.clone(),
            });
        }
        logical.submit(|d, cmd| {
            for (s, c) in sources.iter().zip(&copies) {
                let copy = vk::CopyAccelerationStructureInfoKHR::default().src(s.handle).dst(c.handle).mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
                unsafe { accel.cmd_copy_acceleration_structure(cmd, &copy) };
            }
            barrier(d, cmd, vk::PipelineStageFlags::ALL_COMMANDS);
        })?;
        Ok(copies.into_iter().map(|c| Arc::new(c) as Arc<dyn ResourceImpl>).collect())
    }

    /// The build (or in-place update) of this BLAS from `geometry` (checked against its
    /// descriptions), with its scratch memory at device address `scratch`, for the list to
    /// record.
    pub fn prepare_build_blas(&self, geometry: &[BlasGeometryImpl<'_>], scratch: u64, mode: BuildMode) -> Result<PreparedBuild> {
        if self.tlas.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        self.logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let (mut geometries, ranges, _) = blas_inputs(&self.descs, Some(geometry))?;
        let micromaps = link_micromaps(&mut geometries, &self.micromaps, false);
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
            _micromaps: micromaps,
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
        let (handle, address, storage) = Self::create(&logical, vk::AccelerationStructureTypeKHR::TOP_LEVEL, sizes.acceleration_structure_size, false)?;
        Ok(Self {
            logical,
            handle,
            address,
            storage_buffer: storage.buffer,
            _storage: Some(storage),
            info: info(sizes.acceleration_structure_size),
            tlas: Some(Arc::new(Mutex::new(TlasState { max, blases: Arc::new(()) }))),
            scratch: [sizes.build_scratch_size, sizes.update_scratch_size],
            descs: Vec::new(),
            flags: desc.flags,
            micromaps: Vec::new(),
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
            _micromaps: Vec::new(),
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
            _micromaps: Vec::new(),
        })
    }
}

/// The native instance of `inst`.
fn instance_desc(inst: &TlasInstanceImpl<'_>) -> Result<vk::AccelerationStructureInstanceKHR> {
    let blas = inst.blas.as_any();
    let address = match blas.downcast_ref::<VulkanAccelerationStructure>() {
        Some(b) if b.tlas.is_none() => Some(b.address),
        _ => blas.downcast_ref::<super::clusters::VulkanClusterBlas>().map(|b| b.address),
    }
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
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: address },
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
    /// The first instance's address, where `write_tlas_transforms`' pass writes.
    pub(crate) fn address(&self) -> u64 {
        self.buffer.address
    }

    pub fn new(logical: Arc<Logical>, max: u32) -> Result<Self> {
        let size = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64 * max as u64;
        // STORAGE_BUFFER: `write_tlas_transforms` writes transforms into it on the GPU.
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::STORAGE_BUFFER;
        let buffer = RawBuffer::new(&logical, size, usage, true)?;
        let out = Self { logical, buffer, max };
        out.write(&[])?;
        Ok(out)
    }
}

impl TlasInstancesImpl for VulkanTlasInstances {
    fn writes_by_dispatch(&self) -> bool {
        true
    }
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
    fn write_transforms(&self, items: &[(u32, [[f32; 4]; 3])]) -> Result<()> {
        let out = self.buffer.mapped as *mut vk::AccelerationStructureInstanceKHR;
        for &(i, transform) in items {
            // The transform is the first 48 bytes of each instance, row-major.
            unsafe { std::ptr::write_unaligned(out.add(i as usize) as *mut [[f32; 4]; 3], transform) };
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

pub(crate) fn info(size: u64) -> ResourceInfo {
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
    fn hold_blases(&self, blases: crate::tracker::TlasBlases) {
        if let Some(t) = &self.tlas {
            let old = std::mem::replace(&mut t.lock().unwrap().blases, Arc::new(blases));
            crate::backend::release_after_lock(old);
        }
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.handle, label);
        self.logical.name(self.storage_buffer, label);
    }
    fn export_native(&self) -> Result<crate::NativeResource> {
        use vk::Handle;
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [self.handle.as_raw(), self.storage_buffer.as_raw()], offset: 0, state: crate::NATIVE_STATE_COMMON })
    }
}

impl Drop for VulkanAccelerationStructure {
    fn drop(&mut self) {
        if self._storage.is_none() {
            // Adopted: the exporting copy owns the structure.
            return;
        }
        // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
        self.logical.wait_idle_all();
        if let Some(accel) = &self.logical.accel {
            unsafe { accel.destroy_acceleration_structure(self.handle, None) };
        }
    }
}
