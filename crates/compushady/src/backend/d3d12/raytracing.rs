//! DXR acceleration structures for inline ray tracing (`RayQuery`, DXR 1.1).
//!
//! Both are built by command lists: a BLAS once from GPU buffers (with scratch memory of the
//! build), a TLAS from scratch by every `build_tlas` (its instance descriptors in an upload
//! buffer of that build, its scratch memory its own). Both live in buffers in the
//! RAYTRACING_ACCELERATION_STRUCTURE state; a TLAS is bound as an SRV through its GPU address.

use std::any::Any;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::resource::D3d12Resource;
use super::{Logical, hr};
use crate::backend::{BlasGeometryImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl};
use crate::copy::ResolvedCopy;
use crate::types::{BufferDesc, HeapType};
use crate::{Error, Result};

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

/// The geometry descriptions of a BLAS, and the buffers they read.
fn geometry_descs(geometry: &[BlasGeometryImpl<'_>]) -> Result<(Vec<D3D12_RAYTRACING_GEOMETRY_DESC>, Vec<ID3D12Resource>)> {
    let mut inputs = Vec::new();
    let mut descs = Vec::with_capacity(geometry.len());
    for g in geometry {
        descs.push(match *g {
            BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_count } => {
                let v = as_buffer(vertices, "BLAS vertices")?;
                inputs.push(v.resource.clone());
                let (index_format, index_address) = match indices {
                    Some(i) => {
                        let i = as_buffer(i, "BLAS indices")?;
                        inputs.push(i.resource.clone());
                        (DXGI_FORMAT_R32_UINT, unsafe { i.resource.GetGPUVirtualAddress() })
                    }
                    None => (DXGI_FORMAT_UNKNOWN, 0),
                };
                D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: 0,
                            IndexFormat: index_format,
                            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                            IndexCount: if indices.is_some() { index_count } else { 0 },
                            VertexCount: vertex_count,
                            IndexBuffer: index_address,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: unsafe { v.resource.GetGPUVirtualAddress() } + vertex_offset,
                                StrideInBytes: vertex_stride as u64,
                            },
                        },
                    },
                }
            }
            BlasGeometryImpl::Aabbs { aabbs, offset, stride, count } => {
                let b = as_buffer(aabbs, "BLAS AABBs")?;
                inputs.push(b.resource.clone());
                D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                            AABBCount: count as u64,
                            AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: unsafe { b.resource.GetGPUVirtualAddress() } + offset, StrideInBytes: stride as u64 },
                        },
                    },
                }
            }
        });
    }
    Ok((descs, inputs))
}

fn blas_inputs(descs: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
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
    /// Scratch bytes a build of this BLAS needs.
    scratch_size: u64,
    /// Geometry buffers (BLAS) kept alive while referenced.
    _inputs: Vec<ID3D12Resource>,
}

struct TlasState {
    scratch: ID3D12Resource,
    max: u32,
    /// BLASes of the last build submitted, kept alive while the TLAS references them.
    blases: Vec<Arc<dyn ResourceImpl>>,
}

/// The BLASes of a recorded TLAS build, handed to the TLAS when its list is submitted.
pub(crate) struct PendingBlases {
    state: Arc<Mutex<TlasState>>,
    blases: Vec<Arc<dyn ResourceImpl>>,
}

impl PendingBlases {
    /// The list holding the build was submitted: the TLAS references these BLASes from now on
    /// (`Device::submit` holds the device state lock, so this runs in submission order).
    pub(crate) fn apply(self) {
        self.state.lock().unwrap().blases = self.blases;
    }
}

unsafe impl Send for PendingBlases {}

unsafe impl Send for D3d12AccelerationStructure {}
unsafe impl Sync for D3d12AccelerationStructure {}

impl D3d12AccelerationStructure {
    pub fn gpu_address(&self) -> u64 {
        unsafe { self.result.GetGPUVirtualAddress() }
    }

    /// A BLAS for `geometry`, not built yet: a command list builds it (`record_build_blas`).
    pub fn new_blas(logical: Arc<Logical>, geometry: &[BlasGeometryImpl<'_>]) -> Result<Self> {
        let dev5 = device5(&logical)?;
        let (descs, inputs_kept) = geometry_descs(geometry)?;
        let inputs = blas_inputs(&descs);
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
        Ok(Self { logical, result, info: info(size), tlas: None, scratch_size: prebuild.ScratchDataSizeInBytes, _inputs: inputs_kept })
    }

    /// Record the build of this BLAS from `geometry`; returns the scratch buffer, which must
    /// live until the work completes.
    pub(crate) fn record_build_blas(&self, list: &ID3D12GraphicsCommandList, geometry: &[BlasGeometryImpl<'_>]) -> Result<ID3D12Resource> {
        if self.tlas.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        let (descs, _) = geometry_descs(geometry)?;
        let scratch = buffer(&self.logical, self.scratch_size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: self.gpu_address(),
            Inputs: blas_inputs(&descs),
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
        };
        unsafe { list4(list)?.BuildRaytracingAccelerationStructure(&build, None) };
        Ok(scratch)
    }

    pub fn new_tlas(logical: Arc<Logical>, max: u32) -> Result<Self> {
        let dev5 = device5(&logical)?;
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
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
        let scratch = buffer(&logical, prebuild.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        let size = prebuild.ResultDataMaxSizeInBytes;
        Ok(Self {
            logical,
            result,
            info: info(size),
            tlas: Some(Arc::new(Mutex::new(TlasState { scratch, max, blases: Vec::new() }))),
            scratch_size: 0,
            _inputs: Vec::new(),
        })
    }

    /// Record a rebuild of this TLAS from `instances`, whose descriptors go to a new upload
    /// buffer (returned: it must live until the work completes), with the BLASes to hand over
    /// at submit.
    pub(crate) fn record_build_tlas(&self, list: &ID3D12GraphicsCommandList, instances: &[TlasInstanceImpl<'_>]) -> Result<(ID3D12Resource, PendingBlases)> {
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
            let Some(blas) = inst.blas.as_any().downcast_ref::<D3d12AccelerationStructure>().filter(|b| b.tlas.is_none()) else {
                unsafe { upload.Unmap(0, None) };
                return Err(Error::Value("TLAS instances must reference d3d12 BLASes".into()));
            };
            let mut transform = [0f32; 12];
            for r in 0..3 {
                transform[r * 4..r * 4 + 4].copy_from_slice(&inst.transform[r]);
            }
            let desc = D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: transform,
                _bitfield1: (inst.id & 0x00ff_ffff) | ((inst.mask as u32) << 24),
                _bitfield2: (inst.hit_group & 0x00ff_ffff) | if inst.opaque { (D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE.0 as u32) << 24 } else { 0 },
                AccelerationStructure: blas.gpu_address(),
            };
            unsafe { std::ptr::write_unaligned((mapped as *mut D3D12_RAYTRACING_INSTANCE_DESC).add(i), desc) };
            blases.push(inst.blas.clone());
        }
        unsafe { upload.Unmap(0, None) };
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: self.gpu_address(),
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: instances.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: unsafe { upload.GetGPUVirtualAddress() } },
            },
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: unsafe { state.scratch.GetGPUVirtualAddress() },
        };
        unsafe { list4(list)?.BuildRaytracingAccelerationStructure(&build, None) };
        Ok((upload, PendingBlases { state: shared.clone(), blases }))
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
    fn copy_to(&self, _dst: &dyn ResourceImpl, _copy: &ResolvedCopy) -> Result<()> {
        Err(Error::Value("acceleration structures cannot be copied".into()))
    }
    fn is_acceleration_structure(&self) -> bool {
        true
    }
}

impl Drop for D3d12AccelerationStructure {
    fn drop(&mut self) {
        let _ = self.logical.flush();
    }
}
