//! DXR acceleration structures for inline ray tracing (`RayQuery`, DXR 1.1).
//!
//! Both are built by command lists: a BLAS from GPU buffers by every `build_blas`, a TLAS from
//! scratch by every `build_tlas` (its instance descriptors in an upload buffer of that build).
//! Scratch memory is a region the list gives each build (`crate::scratch`). Both live in buffers
//! in the RAYTRACING_ACCELERATION_STRUCTURE state; a TLAS is bound as an SRV through its GPU
//! address.

use std::any::Any;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::resource::D3d12Resource;
use super::{Logical, hr, set_name};
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl, TlasInstancesImpl};
use crate::types::{BufferDesc, HeapType};
use crate::{AccelFlags, BlasDesc, BuildMode, BuildPreference, Error, GeometryDesc, GeometryFlags, IndexFormat, InstanceFlags, Result, TlasDesc, VertexFormat};

pub(crate) fn buffer(logical: &Logical, size: u64, heap: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(256).next_multiple_of(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe { logical.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }
        .map_err(hr("Unable to create acceleration structure buffer"))?;
    Ok(resource.unwrap())
}

/// A buffer of `size` bytes in a custom heap of system memory the CPU writes through a
/// write-combined mapping (`WRITE_COMBINE`, `L0`), created in COMMON: the memory of an upload
/// heap without its fixed GENERIC_READ state, so the GPU can copy into it too (spec
/// 2026-12-03-gpu-tlas-transforms §5.2).
pub(crate) fn custom_buffer(logical: &Logical, size: u64) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(256).next_multiple_of(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe { logical.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource) }
        .map_err(hr("Unable to create the TLAS instance buffer"))?;
    Ok(resource.unwrap())
}

pub(crate) fn device5(logical: &Logical) -> Result<ID3D12Device5> {
    logical.device.cast::<ID3D12Device5>().map_err(|_| Error::Unsupported("ray tracing (ID3D12Device5)".into()))
}

fn as_buffer<'a>(r: &'a dyn ResourceImpl, what: &str) -> Result<&'a D3d12Resource> {
    let b = r.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value(format!("{what}: expected a d3d12 Buffer")))?;
    if !b.info().is_buffer() {
        return Err(Error::Value(format!("{what}: expected a Buffer")));
    }
    Ok(b)
}

fn vertex_format(f: VertexFormat) -> DXGI_FORMAT {
    match f {
        VertexFormat::F32x3 => DXGI_FORMAT_R32G32B32_FLOAT,
        VertexFormat::F16x4 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        VertexFormat::Snorm16x4 => DXGI_FORMAT_R16G16B16A16_SNORM,
    }
}

fn index_format(f: Option<IndexFormat>) -> DXGI_FORMAT {
    match f {
        Some(IndexFormat::U32) => DXGI_FORMAT_R32_UINT,
        Some(IndexFormat::U16) => DXGI_FORMAT_R16_UINT,
        None => DXGI_FORMAT_UNKNOWN,
    }
}

fn geometry_flags(f: GeometryFlags) -> D3D12_RAYTRACING_GEOMETRY_FLAGS {
    let mut out = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    if f.opaque {
        out |= D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    }
    if f.no_duplicate_any_hit {
        out |= D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION;
    }
    out
}

pub(crate) fn build_flags(flags: AccelFlags) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let mut out = match flags.prefer {
        BuildPreference::FastTrace => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        BuildPreference::FastBuild => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
    };
    if flags.allow_update {
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    }
    out
}

/// The 8 instance flag bits of a `D3D12_RAYTRACING_INSTANCE_DESC`.
pub(crate) fn instance_flags(f: InstanceFlags) -> u32 {
    let mut out = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
    if f.no_cull {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
    }
    if f.front_ccw {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE;
    }
    if f.force_opaque {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
    }
    if f.force_non_opaque {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE;
    }
    out.0 as u32
}

/// Geometry descriptors from the BLAS's descriptions. Sizing passes `None`: maximum counts and
/// null addresses, which `GetRaytracingAccelerationStructurePrebuildInfo` allows. A build passes
/// its inputs (already checked against the descriptions by the core).
fn geometry_descs(descs: &[GeometryDesc], geometry: Option<&[BlasGeometryImpl<'_>]>) -> Result<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>> {
    let mut out = Vec::with_capacity(descs.len());
    for (k, d) in descs.iter().enumerate() {
        out.push(match (*d, geometry.map(|g| &g[k])) {
            (GeometryDesc::Triangles { vertex_format: vf, max_vertices, index_format: inf, max_indices, flags }, g) => {
                let (vertex_address, stride, vertex_count, index_address, index_count) = match g {
                    Some(&BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }) => {
                        let v = as_buffer(vertices, "BLAS vertices")?;
                        let index_address = match indices {
                            Some(i) => {
                                let i = as_buffer(i, "BLAS indices")?;
                                (unsafe { i.resource.GetGPUVirtualAddress() }) + index_offset
                            }
                            None => 0,
                        };
                        (unsafe { v.resource.GetGPUVirtualAddress() } + vertex_offset, vertex_stride as u64, vertex_count, index_address, if indices.is_some() { index_count } else { 0 })
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (0, 0, max_vertices, 0, if inf.is_some() { max_indices } else { 0 }),
                };
                D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: geometry_flags(flags),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: 0,
                            IndexFormat: index_format(inf),
                            VertexFormat: vertex_format(vf),
                            IndexCount: index_count,
                            VertexCount: vertex_count,
                            IndexBuffer: index_address,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertex_address, StrideInBytes: stride },
                        },
                    },
                }
            }
            (GeometryDesc::Aabbs { max_count, flags }, g) => {
                let (address, stride, count) = match g {
                    Some(&BlasGeometryImpl::Aabbs { aabbs, offset, stride, count }) => {
                        let b = as_buffer(aabbs, "BLAS AABBs")?;
                        (unsafe { b.resource.GetGPUVirtualAddress() } + offset, stride as u64, count as u64)
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (0, 24, max_count as u64),
                };
                D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                    Flags: geometry_flags(flags),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC { AABBCount: count, AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: address, StrideInBytes: stride } },
                    },
                }
            }
        });
    }
    Ok(out)
}

fn blas_inputs(descs: &[D3D12_RAYTRACING_GEOMETRY_DESC], flags: AccelFlags) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: build_flags(flags),
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: descs.as_ptr() },
    }
}

fn list4(list: &ID3D12GraphicsCommandList) -> Result<ID3D12GraphicsCommandList4> {
    list.cast().map_err(|_| Error::Unsupported("ray tracing (ID3D12GraphicsCommandList4)".into()))
}

pub struct D3d12AccelerationStructure {
    logical: Arc<Logical>,
    pub(crate) result: ID3D12Resource,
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
    /// BLASes of the last build submitted, kept alive while the TLAS references them.
    blases: Vec<Arc<dyn ResourceImpl>>,
}

/// The BLASes of a recorded TLAS build, handed to the TLAS when its list is submitted.
#[derive(Clone)]
pub(crate) struct PendingBlases {
    state: Arc<Mutex<TlasState>>,
    blases: Vec<Arc<dyn ResourceImpl>>,
}

impl PendingBlases {
    /// The list holding the build was submitted: the TLAS references these BLASes from now on
    /// (`Device::submit` holds the device state lock, so this runs in submission order). The
    /// BLASes it referenced before drop after the lock (their `Drop` waits for the GPU).
    pub(crate) fn apply(self) {
        let old = std::mem::replace(&mut self.state.lock().unwrap().blases, self.blases);
        crate::backend::release_after_lock(old);
    }
}

unsafe impl Send for PendingBlases {}

unsafe impl Send for D3d12AccelerationStructure {}
unsafe impl Sync for D3d12AccelerationStructure {}

impl D3d12AccelerationStructure {
    pub fn gpu_address(&self) -> u64 {
        unsafe { self.result.GetGPUVirtualAddress() }
    }

    /// A BLAS sized for `desc`, not built yet: a command list builds it (`record_build_blas`).
    pub fn new_blas(logical: Arc<Logical>, desc: &BlasDesc<'_>) -> Result<Self> {
        let dev5 = device5(&logical)?;
        let descs = geometry_descs(desc.geometry, None)?;
        let inputs = blas_inputs(&descs, desc.flags);
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { dev5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild) };
        if prebuild.ResultDataMaxSizeInBytes == 0 {
            return Err(Error::Value("invalid BLAS geometry".into()));
        }
        let result = buffer(
            &logical,
            prebuild.ResultDataMaxSizeInBytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let size = prebuild.ResultDataMaxSizeInBytes;
        Ok(Self { logical, result, info: info(size), tlas: None, scratch: [prebuild.ScratchDataSizeInBytes, prebuild.UpdateScratchDataSizeInBytes], descs: desc.geometry.to_vec(), flags: desc.flags })
    }

    /// Record the build (or in-place update) of this BLAS from `geometry`, with its scratch
    /// memory at GPU address `scratch`.
    pub(crate) fn record_build_blas(&self, list: &ID3D12GraphicsCommandList, geometry: &[BlasGeometryImpl<'_>], scratch: u64, mode: BuildMode) -> Result<()> {
        if self.tlas.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        let descs = geometry_descs(&self.descs, Some(geometry))?;
        let update = mode == BuildMode::Update;
        let mut inputs = blas_inputs(&descs, self.flags);
        if update {
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: self.gpu_address(),
            Inputs: inputs,
            // In place: the source is the destination.
            SourceAccelerationStructureData: if update { self.gpu_address() } else { 0 },
            ScratchAccelerationStructureData: scratch,
        };
        unsafe { list4(list)?.BuildRaytracingAccelerationStructure(&build, None) };
        Ok(())
    }

    pub fn new_tlas(logical: Arc<Logical>, desc: &TlasDesc) -> Result<Self> {
        let dev5 = device5(&logical)?;
        let max = desc.max_instances;
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: build_flags(desc.flags),
            NumDescs: max,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        };
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { dev5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild) };
        let result = buffer(
            &logical,
            prebuild.ResultDataMaxSizeInBytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let size = prebuild.ResultDataMaxSizeInBytes;
        Ok(Self {
            logical,
            result,
            info: info(size),
            tlas: Some(Arc::new(Mutex::new(TlasState { max, blases: Vec::new() }))),
            scratch: [prebuild.ScratchDataSizeInBytes, prebuild.UpdateScratchDataSizeInBytes],
            descs: Vec::new(),
            flags: desc.flags,
        })
    }

    /// Record a rebuild (or in-place update) of this TLAS from `instances`, whose descriptors go
    /// to a new upload buffer (returned: it must live until the work completes), with the
    /// BLASes to hand over at submit. Its scratch memory is at GPU address `scratch`.
    pub(crate) fn record_build_tlas(&self, list: &ID3D12GraphicsCommandList, instances: &[TlasInstanceImpl<'_>], scratch: u64, mode: BuildMode) -> Result<(ID3D12Resource, PendingBlases)> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let state = shared.lock().unwrap();
        if instances.len() as u32 > state.max {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), state.max)));
        }
        let instance_size = std::mem::size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64;
        let upload = buffer(&self.logical, instance_size * instances.len().max(1) as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut mapped = std::ptr::null_mut();
        unsafe { upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)) }.map_err(hr("Unable to map the instance buffer"))?;
        let mut blases = Vec::with_capacity(instances.len());
        for (i, inst) in instances.iter().enumerate() {
            let desc = match instance_desc(inst) {
                Ok(d) => d,
                Err(e) => {
                    unsafe { upload.Unmap(0, None) };
                    return Err(e);
                }
            };
            unsafe { std::ptr::write_unaligned((mapped as *mut D3D12_RAYTRACING_INSTANCE_DESC).add(i), desc) };
            blases.push(inst.blas.clone());
        }
        unsafe { upload.Unmap(0, None) };
        self.record_tlas(list, unsafe { upload.GetGPUVirtualAddress() }, instances.len() as u32, scratch, mode)?;
        Ok((upload, PendingBlases { state: shared.clone(), blases }))
    }

    /// Record a rebuild (or in-place update) of this TLAS from all of `instances`' room, read
    /// when the GPU runs the build; the core hands the TLAS its BLASes at submit.
    pub(crate) fn record_build_tlas_from(&self, list: &ID3D12GraphicsCommandList, instances: &D3d12TlasInstances, scratch: u64, mode: BuildMode) -> Result<()> {
        let Some(shared) = &self.tlas else { return Err(Error::Value("not a TLAS".into())) };
        let max = shared.lock().unwrap().max;
        if instances.max > max {
            return Err(Error::Value(format!("instances with room for {}, the TLAS holds at most {max}", instances.max)));
        }
        self.record_tlas(list, unsafe { instances.buffer.GetGPUVirtualAddress() }, instances.max, scratch, mode)
    }

    /// Record the build (or update) of this TLAS from `count` descriptors at GPU address `descs`.
    fn record_tlas(&self, list: &ID3D12GraphicsCommandList, descs: u64, count: u32, scratch: u64, mode: BuildMode) -> Result<()> {
        let update = mode == BuildMode::Update;
        let mut flags = build_flags(self.flags);
        if update {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: self.gpu_address(),
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: count,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs },
            },
            // In place: the source is the destination.
            SourceAccelerationStructureData: if update { self.gpu_address() } else { 0 },
            ScratchAccelerationStructureData: scratch,
        };
        unsafe { list4(list)?.BuildRaytracingAccelerationStructure(&build, None) };
        Ok(())
    }
}

/// The native descriptor of `inst`.
fn instance_desc(inst: &TlasInstanceImpl<'_>) -> Result<D3D12_RAYTRACING_INSTANCE_DESC> {
    let Some(blas) = inst.blas.as_any().downcast_ref::<D3d12AccelerationStructure>().filter(|b| b.tlas.is_none()) else {
        return Err(Error::Value("TLAS instances must reference d3d12 BLASes".into()));
    };
    let mut transform = [0f32; 12];
    for r in 0..3 {
        transform[r * 4..r * 4 + 4].copy_from_slice(&inst.transform[r]);
    }
    Ok(D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: transform,
        _bitfield1: (inst.id & 0x00ff_ffff) | ((inst.mask as u32) << 24),
        _bitfield2: (inst.hit_group & 0x00ff_ffff) | (instance_flags(inst.flags) << 24),
        AccelerationStructure: blas.gpu_address(),
    })
}

/// TLAS instances read when the GPU runs a build (spec 2026-12-02-reusable-command-lists §3.2):
/// `max` descriptors in a custom heap buffer (`custom_buffer`), mapped for the object's life,
/// which transform writes copy into (spec 2026-12-03-gpu-tlas-transforms §5.2). Unused
/// descriptors are inactive: a null BLAS address and mask 0, which DXR skips.
///
/// The buffer is in COMMON at the start of every ExecuteCommandLists (buffers decay): each
/// command list segment tracks its state itself (`D3d12CommandList::instance_states`).
pub struct D3d12TlasInstances {
    logical: Arc<Logical>,
    pub(crate) buffer: ID3D12Resource,
    mapped: *mut D3D12_RAYTRACING_INSTANCE_DESC,
    max: u32,
}

// The mapping is written only while no submitted build reads it (the core checks).
unsafe impl Send for D3d12TlasInstances {}
unsafe impl Sync for D3d12TlasInstances {}

impl D3d12TlasInstances {
    pub fn new(logical: Arc<Logical>, max: u32) -> Result<Self> {
        let size = std::mem::size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64 * max as u64;
        let buffer = custom_buffer(&logical, size)?;
        let mut mapped = std::ptr::null_mut();
        unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)) }.map_err(hr("Unable to map the instance buffer"))?;
        let out = Self { logical, buffer, mapped: mapped as *mut D3D12_RAYTRACING_INSTANCE_DESC, max };
        out.write(&[])?;
        Ok(out)
    }
}

impl TlasInstancesImpl for D3d12TlasInstances {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn write(&self, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        if instances.len() > self.max as usize {
            return Err(Error::Value(format!("{} instances, room for {}", instances.len(), self.max)));
        }
        let descs = instances.iter().map(instance_desc).collect::<Result<Vec<_>>>()?;
        for i in 0..self.max as usize {
            let desc = descs.get(i).copied().unwrap_or_default();
            unsafe { std::ptr::write_unaligned(self.mapped.add(i), desc) };
        }
        Ok(())
    }
    fn write_range(&self, first: u32, instances: &[TlasInstanceImpl<'_>]) -> Result<()> {
        if first as u64 + instances.len() as u64 > self.max as u64 {
            return Err(Error::Value(format!("instances {first}..{}, room for {}", first as u64 + instances.len() as u64, self.max)));
        }
        let descs = instances.iter().map(instance_desc).collect::<Result<Vec<_>>>()?;
        for (i, desc) in descs.into_iter().enumerate() {
            unsafe { std::ptr::write_unaligned(self.mapped.add(first as usize + i), desc) };
        }
        Ok(())
    }
}

impl Drop for D3d12TlasInstances {
    fn drop(&mut self) {
        // As the acceleration structures: nothing may still read the descriptors.
        let _ = self.logical.flush_all();
    }
}

fn info(size: u64) -> ResourceInfo {
    ResourceInfo { texture: None, buffer: None::<BufferDesc>, size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default }
}

impl ResourceImpl for D3d12AccelerationStructure {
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
        set_name(&self.result, label);
    }
}

impl Drop for D3d12AccelerationStructure {
    fn drop(&mut self) {
        // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
        let _ = self.logical.flush_all();
    }
}
