//! VK_NV_cluster_acceleration_structure, which ash 0.38 predates: its structures, its two
//! functions, and the cluster sets and cluster BLASes made of them.
//!
//! Every build has explicit destinations: a set's slots are as large as its largest cluster, so
//! the core and shaders know where each cluster is before it is built.
use std::any::Any;
use std::ffi::{CStr, c_void};
use std::sync::Arc;

use ash::vk;

use super::Logical;
use super::raytracing::{RawBuffer, as_buffer, build_flags, info, vertex_format};
use crate::backend::{ClusterInputImpl, ClusterRefsImpl, ResourceImpl, ResourceInfo};
use crate::{AccelFlags, BuildMode, Cluster, ClusterIndexFormat, ClusterLimits, ClustersDesc, Error, Result};

pub(crate) const NAME: &CStr = c"VK_NV_cluster_acceleration_structure";
const FEATURES: vk::StructureType = vk::StructureType::from_raw(1000569000);
const PROPERTIES: vk::StructureType = vk::StructureType::from_raw(1000569001);
const BOTTOM_LEVEL_INPUT: vk::StructureType = vk::StructureType::from_raw(1000569002);
const TRIANGLE_CLUSTER_INPUT: vk::StructureType = vk::StructureType::from_raw(1000569003);
const INPUT_INFO: vk::StructureType = vk::StructureType::from_raw(1000569005);
const COMMANDS_INFO: vk::StructureType = vk::StructureType::from_raw(1000569006);
const PIPELINE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(1000569007);

const OP_BUILD_BOTTOM_LEVEL: i32 = 1;
const OP_BUILD_TRIANGLE_CLUSTER: i32 = 2;
const MODE_IMPLICIT: i32 = 0;
const MODE_EXPLICIT: i32 = 1;

/// VkPhysicalDeviceClusterAccelerationStructureFeaturesNV, and (the same fields)
/// VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV.
#[repr(C)]
pub(crate) struct Switch {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    on: vk::Bool32,
}

unsafe impl vk::TaggedStructure for Switch {
    const STRUCTURE_TYPE: vk::StructureType = FEATURES;
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Switch {}

impl Switch {
    pub fn features(on: bool) -> Self {
        Self { s_type: FEATURES, p_next: std::ptr::null_mut(), on: on as u32 }
    }

    /// For a ray tracing pipeline that may meet cluster BLASes.
    pub fn pipeline() -> Self {
        Self { s_type: PIPELINE_CREATE_INFO, p_next: std::ptr::null_mut(), on: vk::TRUE }
    }

    pub fn is_on(&self) -> bool {
        self.on != 0
    }
}

/// VkPhysicalDeviceClusterAccelerationStructurePropertiesNV.
#[repr(C)]
struct Properties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    max_vertices: u32,
    max_triangles: u32,
    scratch_alignment: u32,
    cluster_alignment: u32,
    _template_alignment: u32,
    bottom_level_alignment: u32,
    _template_bounds_alignment: u32,
    max_geometry_index: u32,
}

unsafe impl vk::TaggedStructure for Properties {
    const STRUCTURE_TYPE: vk::StructureType = PROPERTIES;
}
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for Properties {}

#[repr(C)]
struct BottomLevelInput {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    max_total_clusters: u32,
    max_clusters: u32,
}

#[repr(C)]
struct TriangleClusterInput {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    vertex_format: vk::Format,
    max_geometry_index: u32,
    max_unique_geometries: u32,
    max_triangles: u32,
    max_vertices: u32,
    max_total_triangles: u32,
    max_total_vertices: u32,
    min_truncate_bits: u32,
}

#[repr(C)]
struct InputInfo {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    max_count: u32,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    op_type: i32,
    op_mode: i32,
    /// A union of pointers to the operation's input.
    input: *const c_void,
}

#[repr(C)]
struct CommandsInfo {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    input: InputInfo,
    dst_implicit: u64,
    scratch: u64,
    dst_addresses: vk::StridedDeviceAddressRegionKHR,
    dst_sizes: vk::StridedDeviceAddressRegionKHR,
    src_infos: vk::StridedDeviceAddressRegionKHR,
    src_count: u64,
    address_resolution: u32,
}

/// VkClusterAccelerationStructureBuildTriangleClusterInfoNV, its bit fields packed by hand.
#[repr(C)]
struct TriangleClusterInfo {
    id: u32,
    flags: u32,
    /// Triangles (9 bits), vertices (9), truncated position bits (6), index type (4), opacity
    /// micromap index type (4).
    counts: u32,
    /// Geometry index (24 bits), reserved (5), geometry flags (3).
    geometry: u32,
    index_stride: u16,
    vertex_stride: u16,
    geometry_stride: u16,
    micromap_stride: u16,
    indices: u64,
    vertices: u64,
    geometries: u64,
    micromaps: u64,
    micromap_indices: u64,
}

#[repr(C)]
struct BottomLevelInfo {
    count: u32,
    stride: u32,
    references: u64,
}

const _: () = assert!(size_of::<TriangleClusterInfo>() == 64 && size_of::<BottomLevelInfo>() == 16);

type GetSizes = unsafe extern "system" fn(vk::Device, *const InputInfo, *mut vk::AccelerationStructureBuildSizesInfoKHR<'_>);
type CmdBuild = unsafe extern "system" fn(vk::CommandBuffer, *const CommandsInfo);

/// The extension on a device.
pub(crate) struct ClusterApi {
    get_sizes: GetSizes,
    cmd_build: CmdBuild,
    limits: ClusterLimits,
    scratch_alignment: u64,
    cluster_alignment: u64,
    bottom_level_alignment: u64,
}

impl ClusterApi {
    /// # Safety
    /// `device` was created on `physical` with the extension and its feature enabled.
    pub unsafe fn load(instance: &ash::Instance, physical: vk::PhysicalDevice, device: &ash::Device) -> Option<Self> {
        let mut p: Properties = unsafe { std::mem::zeroed() };
        p.s_type = PROPERTIES;
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        let load = |name: &CStr| unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) };
        let get_sizes = load(c"vkGetClusterAccelerationStructureBuildSizesNV")?;
        let cmd_build = load(c"vkCmdBuildClusterAccelerationStructureIndirectNV")?;
        Some(Self {
            get_sizes: unsafe { std::mem::transmute::<unsafe extern "system" fn(), GetSizes>(get_sizes) },
            cmd_build: unsafe { std::mem::transmute::<unsafe extern "system" fn(), CmdBuild>(cmd_build) },
            limits: ClusterLimits { max_vertices: p.max_vertices, max_triangles: p.max_triangles, max_geometry: p.max_geometry_index },
            scratch_alignment: p.scratch_alignment.max(1) as u64,
            cluster_alignment: p.cluster_alignment.max(1) as u64,
            bottom_level_alignment: p.bottom_level_alignment.max(1) as u64,
        })
    }

    pub fn limits(&self) -> ClusterLimits {
        self.limits
    }
}

fn api(logical: &Logical) -> Result<&ClusterApi> {
    logical.clusters.as_ref().ok_or_else(|| Error::Unsupported("cluster acceleration structures on this vulkan device".into()))
}

/// What is built: the input structure of the operation, with its maxima.
enum Kind {
    Triangles(TriangleClusterInput),
    BottomLevel(BottomLevelInput),
}

impl Kind {
    fn triangles(desc: &ClustersDesc, count: u32) -> Self {
        Kind::Triangles(TriangleClusterInput {
            s_type: TRIANGLE_CLUSTER_INPUT,
            p_next: std::ptr::null_mut(),
            vertex_format: vertex_format(desc.vertex_format),
            max_geometry_index: desc.max_geometry,
            max_unique_geometries: 1,
            max_triangles: desc.max_triangles,
            max_vertices: desc.max_vertices,
            max_total_triangles: desc.max_triangles.saturating_mul(count),
            max_total_vertices: desc.max_vertices.saturating_mul(count),
            min_truncate_bits: 0,
        })
    }

    fn bottom_level(max: u32) -> Self {
        Kind::BottomLevel(BottomLevelInput { s_type: BOTTOM_LEVEL_INPUT, p_next: std::ptr::null_mut(), max_total_clusters: max, max_clusters: max })
    }

    /// The returned structure points into `self`.
    fn info(&self, count: u32, flags: vk::BuildAccelerationStructureFlagsKHR, op_mode: i32) -> InputInfo {
        let (op_type, input) = match self {
            Kind::Triangles(t) => (OP_BUILD_TRIANGLE_CLUSTER, t as *const _ as *const c_void),
            Kind::BottomLevel(b) => (OP_BUILD_BOTTOM_LEVEL, b as *const _ as *const c_void),
        };
        InputInfo { s_type: INPUT_INFO, p_next: std::ptr::null_mut(), max_count: count, flags, op_type, op_mode, input }
    }

    /// The structure and scratch bytes of `count` builds.
    fn sizes(&self, logical: &Logical, count: u32, flags: vk::BuildAccelerationStructureFlagsKHR, op_mode: i32) -> Result<(u64, u64)> {
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { (api(logical)?.get_sizes)(logical.device.handle(), &self.info(count, flags, op_mode), &mut sizes) };
        Ok((sizes.acceleration_structure_size, sizes.build_scratch_size))
    }
}

/// A buffer for `size` bytes of acceleration structures, and the aligned address they start at.
fn storage(logical: &Arc<Logical>, size: u64, alignment: u64) -> Result<(RawBuffer, u64)> {
    let raw = RawBuffer::new(logical, size + alignment, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false)?;
    let address = raw.address.next_multiple_of(alignment);
    Ok((raw, address))
}

/// The slots of a [`crate::Clusters`].
pub struct VulkanClusters {
    logical: Arc<Logical>,
    storage: RawBuffer,
    pub(crate) address: u64,
    pub(crate) slot_size: u64,
    desc: ClustersDesc,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    info: ResourceInfo,
}

/// A BLAS of clusters. It has no `VkAccelerationStructureKHR`: TLAS instances reference its
/// address.
pub struct VulkanClusterBlas {
    logical: Arc<Logical>,
    storage: RawBuffer,
    pub(crate) address: u64,
    max: u32,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    scratch: u64,
    info: ResourceInfo,
    /// The set its clusters are in: rays read both.
    clusters: Arc<dyn ResourceImpl>,
}

/// A build ready to be recorded.
pub(crate) struct ClusterBuild {
    kind: Kind,
    count: u32,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    /// Bytes of scratch to give `record`, the room to align them included.
    pub scratch_size: u64,
    /// What the GPU reads: the build infos, the destinations and the count, at the addresses
    /// below. Kept until the build has run.
    pub arguments: RawBuffer,
    infos: vk::StridedDeviceAddressRegionKHR,
    destinations: vk::StridedDeviceAddressRegionKHR,
    count_address: u64,
}

impl ClusterBuild {
    /// One build per destination, `info(i, address of tail)` its info. `tail` follows the rest
    /// in the arguments.
    fn new<T>(logical: &Arc<Logical>, kind: Kind, flags: vk::BuildAccelerationStructureFlagsKHR, destinations: &[u64], tail: &[u64], info: impl Fn(usize, u64) -> T) -> Result<Self> {
        const ALIGN: u64 = 64;
        let count = destinations.len();
        let (_, scratch) = kind.sizes(logical, count as u32, flags, MODE_EXPLICIT)?;
        let destinations_at = (count * size_of::<T>()) as u64;
        let count_at = destinations_at + count as u64 * 8;
        let tail_at = count_at + 8;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let arguments = RawBuffer::new(logical, tail_at + tail.len() as u64 * 8 + ALIGN, usage, true)?;
        let base = arguments.address.next_multiple_of(ALIGN);
        // Host visible: mapped for the buffer's life, and everything below fits in it.
        unsafe {
            let p = arguments.mapped.add((base - arguments.address) as usize);
            for (i, destination) in destinations.iter().enumerate() {
                p.cast::<T>().add(i).write_unaligned(info(i, base + tail_at));
                p.add(destinations_at as usize).cast::<u64>().add(i).write_unaligned(*destination);
            }
            p.add(count_at as usize).cast::<u64>().write_unaligned(count as u64);
            std::ptr::copy_nonoverlapping(tail.as_ptr().cast::<u8>(), p.add(tail_at as usize), tail.len() * 8);
        }
        let region = |offset: u64, stride: u64| vk::StridedDeviceAddressRegionKHR { device_address: base + offset, stride, size: stride * count as u64 };
        Ok(Self {
            kind,
            count: count as u32,
            flags,
            scratch_size: scratch + api(logical)?.scratch_alignment,
            infos: region(0, size_of::<T>() as u64),
            destinations: region(destinations_at, 8),
            count_address: base + count_at,
            arguments,
        })
    }

    /// Record the build, with `scratch_size` bytes of scratch at `scratch`.
    pub fn record(&self, logical: &Logical, cmd: vk::CommandBuffer, scratch: u64) -> Result<()> {
        let api = api(logical)?;
        let info = CommandsInfo {
            s_type: COMMANDS_INFO,
            p_next: std::ptr::null_mut(),
            input: self.kind.info(self.count, self.flags, MODE_EXPLICIT),
            dst_implicit: 0,
            scratch: scratch.next_multiple_of(api.scratch_alignment),
            dst_addresses: self.destinations,
            dst_sizes: vk::StridedDeviceAddressRegionKHR::default(),
            src_infos: self.infos,
            src_count: self.count_address,
            address_resolution: 0,
        };
        unsafe { (api.cmd_build)(cmd, &info) };
        Ok(())
    }
}

impl VulkanClusters {
    pub fn new(logical: Arc<Logical>, desc: &ClustersDesc) -> Result<Self> {
        let flags = build_flags(AccelFlags { prefer: desc.prefer, ..Default::default() });
        let alignment = api(&logical)?.cluster_alignment;
        // The room one implicit destination needs is the most a cluster of these maxima takes.
        let (size, _) = Kind::triangles(desc, 1).sizes(&logical, 1, flags, MODE_IMPLICIT)?;
        if size == 0 {
            return Err(Error::Backend("the driver gives no size for these clusters".into()));
        }
        let slot_size = size.next_multiple_of(alignment);
        let total = slot_size * desc.count as u64;
        let (storage, address) = storage(&logical, total, alignment)?;
        Ok(Self { logical, storage, address, slot_size, desc: *desc, flags, info: info(total) })
    }

    /// The build of `clusters` into slots `first..` (checked by the core).
    pub(crate) fn prepare(&self, first: u32, input: &ClusterInputImpl<'_>, clusters: &[Cluster]) -> Result<ClusterBuild> {
        let vertices = as_buffer(input.vertices, "cluster vertices")?.device_address()? + input.vertex_offset;
        let indices = as_buffer(input.indices, "cluster indices")?.device_address()? + input.index_offset;
        let width = input.index_format.size();
        // VkClusterAccelerationStructureIndexFormatFlagBitsNV
        let index_type = match input.index_format {
            ClusterIndexFormat::U8 => 1u32,
            ClusterIndexFormat::U16 => 2,
            ClusterIndexFormat::U32 => 4,
        };
        let destinations: Vec<u64> = (0..clusters.len() as u64).map(|i| self.address + (first as u64 + i) * self.slot_size).collect();
        ClusterBuild::new(&self.logical, Kind::triangles(&self.desc, clusters.len() as u32), self.flags, &destinations, &[], |i, _| {
            let c = &clusters[i];
            let flags = (c.flags.no_duplicate_any_hit as u32) << 1 | (c.flags.opaque as u32) << 2;
            TriangleClusterInfo {
                id: c.id,
                flags: 0,
                counts: c.triangle_count | c.vertex_count << 9 | index_type << 24,
                geometry: c.geometry | flags << 29,
                index_stride: width as u16,
                vertex_stride: input.vertex_stride as u16,
                geometry_stride: 0,
                micromap_stride: 0,
                indices: indices + c.first_index as u64 * width as u64,
                vertices: vertices + c.first_vertex as u64 * input.vertex_stride as u64,
                geometries: 0,
                micromaps: 0,
                micromap_indices: 0,
            }
        })
    }
}

impl VulkanClusterBlas {
    pub fn new(logical: Arc<Logical>, clusters: &Arc<dyn ResourceImpl>, max: u32) -> Result<Self> {
        let flags = clusters.as_any().downcast_ref::<VulkanClusters>().ok_or_else(|| Error::Value("expected vulkan Clusters".into()))?.flags;
        let alignment = api(&logical)?.bottom_level_alignment;
        let (size, scratch) = Kind::bottom_level(max).sizes(&logical, 1, flags, MODE_IMPLICIT)?;
        if size == 0 {
            return Err(Error::Backend("the driver gives no size for this cluster BLAS".into()));
        }
        let (storage, address) = storage(&logical, size, alignment)?;
        Ok(Self { logical, storage, address, max, flags, scratch, info: info(size), clusters: clusters.clone() })
    }

    /// The build of this BLAS from `refs` (at most its room, checked by the core).
    pub(crate) fn prepare(&self, refs: &ClusterRefsImpl<'_>) -> Result<ClusterBuild> {
        let kind = Kind::bottom_level(self.max);
        match *refs {
            ClusterRefsImpl::Slots(slots) => {
                let set = self.clusters.as_any().downcast_ref::<VulkanClusters>().ok_or_else(|| Error::Value("expected vulkan Clusters".into()))?;
                let references: Vec<u64> = slots.iter().map(|s| set.address + *s as u64 * set.slot_size).collect();
                ClusterBuild::new(&self.logical, kind, self.flags, &[self.address], &references, |_, tail| BottomLevelInfo { count: slots.len() as u32, stride: 8, references: tail })
            }
            ClusterRefsImpl::Addresses { buffer, offset, count } => {
                let references = as_buffer(buffer, "cluster addresses")?.device_address()? + offset;
                ClusterBuild::new(&self.logical, kind, self.flags, &[self.address], &[], |_, _| BottomLevelInfo { count, stride: 8, references })
            }
        }
    }
}

impl ResourceImpl for VulkanClusters {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        Err(Error::Value("clusters are not CPU visible".into()))
    }
    fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
        Err(Error::Value("clusters are not CPU visible".into()))
    }
    fn is_acceleration_structure(&self) -> bool {
        true
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.storage.buffer, label);
    }
}

impl Drop for VulkanClusters {
    fn drop(&mut self) {
        self.logical.wait_idle_all();
    }
}

impl ResourceImpl for VulkanClusterBlas {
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
    fn scratch_size(&self, _mode: BuildMode) -> u64 {
        self.scratch
    }
    fn traced_with(&self) -> Option<&Arc<dyn ResourceImpl>> {
        Some(&self.clusters)
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.storage.buffer, label);
    }
}

impl Drop for VulkanClusterBlas {
    fn drop(&mut self) {
        self.logical.wait_idle_all();
    }
}
