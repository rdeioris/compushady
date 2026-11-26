//! Vulkan acceleration structures for inline ray tracing (`VK_KHR_ray_query`), mirroring the
//! D3D12 backend: a BLAS is built once from GPU buffers, a TLAS owns a host-visible instance
//! buffer and scratch memory and is rebuilt from scratch by every `build_tlas`.

use std::any::Any;
use std::sync::{Arc, Mutex};

use ash::vk;

use super::resource::VulkanResource;
use super::{Logical, vkerr};
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl};
use crate::copy::ResolvedCopy;
use crate::types::{BufferDesc, HeapType};
use crate::{Error, Result};

/// A raw buffer with device-local or host-visible memory and a device address.
pub(crate) struct RawBuffer {
    logical: Arc<Logical>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub address: u64,
    pub mapped: *mut u8,
}

impl RawBuffer {
    pub fn new(logical: &Arc<Logical>, size: u64, usage: vk::BufferUsageFlags, host_visible: bool) -> Result<Self> {
        let d = &logical.device;
        let info = vk::BufferCreateInfo::default()
            .size(size.max(256))
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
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

fn as_buffer<'a>(r: &'a dyn ResourceImpl, what: &str) -> Result<&'a VulkanResource> {
    let b = r.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value(format!("{what}: expected a vulkan Buffer")))?;
    b.buffer().ok_or_else(|| Error::Value(format!("{what}: expected a Buffer")))?;
    Ok(b)
}

fn address_of(logical: &Logical, r: &VulkanResource) -> Result<u64> {
    let buffer = r.buffer().unwrap();
    let address = unsafe { logical.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    if address == 0 {
        return Err(Error::Value("the buffer has no device address".into()));
    }
    Ok(address)
}

/// Scratch memory aligned as the device requires.
fn scratch(logical: &Arc<Logical>, size: u64) -> Result<(RawBuffer, u64)> {
    let align = logical.scratch_alignment.max(1);
    let raw = RawBuffer::new(logical, size + align, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
    let aligned = raw.address.next_multiple_of(align);
    Ok((raw, aligned))
}

/// Make the build visible to later builds and to shaders.
unsafe fn build_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::SHADER_READ);
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        )
    };
}

pub struct VulkanAccelerationStructure {
    logical: Arc<Logical>,
    pub(crate) handle: vk::AccelerationStructureKHR,
    pub(crate) address: u64,
    _storage: RawBuffer,
    info: ResourceInfo,
    tlas: Option<Mutex<TlasState>>,
    /// Input buffers of a BLAS, kept alive.
    _inputs: Vec<Arc<dyn ResourceImpl>>,
}

struct TlasState {
    instances: RawBuffer,
    scratch: RawBuffer,
    scratch_address: u64,
    max: u32,
    /// BLASes of the last build, kept alive while the TLAS references them.
    blases: Vec<Arc<dyn ResourceImpl>>,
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

    /// `inputs` keeps the geometry buffers alive (the BLAS reads them during its build only,
    /// but holding them costs nothing and mirrors the D3D12 backend).
    pub fn new_blas(logical: Arc<Logical>, geometry: &[BlasGeometryImpl<'_>]) -> Result<Self> {
        let accel = logical.accel.clone().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let mut geometries = Vec::with_capacity(geometry.len());
        let mut ranges = Vec::with_capacity(geometry.len());
        let mut counts = Vec::with_capacity(geometry.len());
        for g in geometry {
            match *g {
                BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_count } => {
                    let v = as_buffer(vertices, "BLAS vertices")?;
                    let mut triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vk::Format::R32G32B32_SFLOAT)
                        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(&logical, v)? + vertex_offset })
                        .vertex_stride(vertex_stride as u64)
                        .max_vertex(vertex_count.saturating_sub(1))
                        .index_type(vk::IndexType::NONE_KHR);
                    let primitives = match indices {
                        Some(i) => {
                            let i = as_buffer(i, "BLAS indices")?;
                            triangles = triangles.index_type(vk::IndexType::UINT32).index_data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(&logical, i)? });
                            index_count / 3
                        }
                        None => vertex_count / 3,
                    };
                    geometries.push(
                        vk::AccelerationStructureGeometryKHR::default()
                            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                            .flags(vk::GeometryFlagsKHR::OPAQUE),
                    );
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitives));
                    counts.push(primitives);
                }
                BlasGeometryImpl::Aabbs { aabbs, offset, stride, count } => {
                    let b = as_buffer(aabbs, "BLAS AABBs")?;
                    let data = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                        .data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(&logical, b)? + offset })
                        .stride(stride as u64);
                    geometries.push(
                        vk::AccelerationStructureGeometryKHR::default()
                            .geometry_type(vk::GeometryTypeKHR::AABBS)
                            .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: data }),
                    );
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count));
                    counts.push(count);
                }
            }
        }
        let mut build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build, &counts, &mut sizes) };
        if sizes.acceleration_structure_size == 0 {
            return Err(Error::Value("invalid BLAS geometry".into()));
        }
        let (handle, address, storage) = Self::create(&logical, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, sizes.acceleration_structure_size)?;
        let (_scratch, scratch_address) = scratch(&logical, sizes.build_scratch_size)?;
        build = build.dst_acceleration_structure(handle).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_address });
        logical.submit(|d, cmd| unsafe {
            accel.cmd_build_acceleration_structures(cmd, &[build], &[&ranges]);
            build_barrier(d, cmd);
        })?;
        Ok(Self {
            logical,
            handle,
            address,
            _storage: storage,
            info: info(sizes.acceleration_structure_size),
            tlas: None,
            _inputs: Vec::new(),
        })
    }

    pub fn new_tlas(logical: Arc<Logical>, max: u32) -> Result<Self> {
        let accel = logical.accel.clone().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
        let instance_size = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
        let instances = RawBuffer::new(&logical, instance_size * max as u64, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, true)?;
        let geometry = [instances_geometry(instances.address)];
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build, &[max], &mut sizes) };
        let (handle, address, storage) = Self::create(&logical, vk::AccelerationStructureTypeKHR::TOP_LEVEL, sizes.acceleration_structure_size)?;
        let (scratch, scratch_address) = scratch(&logical, sizes.build_scratch_size)?;
        Ok(Self {
            logical,
            handle,
            address,
            _storage: storage,
            info: info(sizes.acceleration_structure_size),
            tlas: Some(Mutex::new(TlasState { instances, scratch, scratch_address, max, blases: Vec::new() })),
            _inputs: Vec::new(),
        })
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
    fn copy_to(&self, _dst: &dyn ResourceImpl, _copy: &ResolvedCopy) -> Result<()> {
        Err(Error::Value("acceleration structures cannot be copied".into()))
    }
    fn is_acceleration_structure(&self) -> bool {
        true
    }

    fn build_tlas(&self, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        let Some(state) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let accel = self.logical.accel.as_ref().unwrap();
        let mut state = state.lock().unwrap();
        if instances.len() as u32 > state.max {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), state.max)));
        }
        let mut blases = Vec::with_capacity(instances.len());
        for (i, inst) in instances.iter().enumerate() {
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
            let flags = if inst.opaque { vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE } else { vk::GeometryInstanceFlagsKHR::empty() };
            let desc = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix },
                instance_custom_index_and_mask: vk::Packed24_8::new(inst.id & 0x00ff_ffff, inst.mask),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(inst.hit_group & 0x00ff_ffff, flags.as_raw() as u8),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas.address },
            };
            unsafe { std::ptr::write_unaligned((state.instances.mapped as *mut vk::AccelerationStructureInstanceKHR).add(i), desc) };
            blases.push(inst.blas.clone());
        }
        let geometry = [instances_geometry(state.instances.address)];
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometry)
            .dst_acceleration_structure(self.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: state.scratch_address });
        let ranges = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances.len() as u32)];
        // Host writes to the instance buffer (coherent memory) are visible at submission.
        self.logical.submit(|d, cmd| unsafe {
            accel.cmd_build_acceleration_structures(cmd, &[build], &[&ranges]);
            build_barrier(d, cmd);
        })?;
        let _ = &state.scratch;
        state.blases = blases;
        Ok(())
    }
}

impl Drop for VulkanAccelerationStructure {
    fn drop(&mut self) {
        self.logical.wait_idle();
        if let Some(accel) = &self.logical.accel {
            unsafe { accel.destroy_acceleration_structure(self.handle, None) };
        }
    }
}
