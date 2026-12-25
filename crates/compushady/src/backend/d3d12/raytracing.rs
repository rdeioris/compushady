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

use super::resource::{D3d12Resource, transition};
use super::command_list::uav_barrier;
use super::{Logical, hr, set_name};
use crate::backend::{BlasGeometryImpl, BlasMicromapImpl, ResourceImpl, ResourceInfo, TlasInstanceImpl, TlasInstancesImpl};
use crate::types::{BufferDesc, HeapType};
use crate::{AccelFlags, BlasDesc, BuildMode, BuildPreference, Error, GeometryDesc, GeometryFlags, IndexFormat, InstanceFlags, MicromapUsage, Result, TlasDesc, VertexFormat};

// DXR 1.2 opacity micromaps, newer than the `windows` crate's headers (DirectX Raytracing
// functional spec, "Opacity micromaps").
const ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE(2);
const GEOMETRY_TYPE_OMM_TRIANGLES: D3D12_RAYTRACING_GEOMETRY_TYPE = D3D12_RAYTRACING_GEOMETRY_TYPE(2);
/// D3D12_RAYTRACING_OPACITY_MICROMAP_OC1_MAX_SUBDIVISION_LEVEL
const OMM_MAX_SUBDIVISION_LEVEL: u32 = 12;
/// D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS: TraceRay honours micromaps.
pub(crate) const PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS: D3D12_RAYTRACING_PIPELINE_FLAGS = D3D12_RAYTRACING_PIPELINE_FLAGS(0x400);
/// D3D12_STATE_OBJECT_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS: ray queries
/// of a state object honour micromaps (from Shader Model 6.9 the RayQuery template says so).
pub(crate) const STATE_OBJECT_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS: D3D12_STATE_OBJECT_FLAGS = D3D12_STATE_OBJECT_FLAGS(0x800);
/// D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS: the same for
/// a pipeline state.
pub(crate) const PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS: D3D12_PIPELINE_STATE_FLAGS = D3D12_PIPELINE_STATE_FLAGS(0x80);

/// D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY
#[repr(C)]
#[derive(Clone, Copy)]
struct OmmHistogramEntry {
    count: u32,
    subdivision_level: u32,
    format: u32,
}

/// D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC. Its triangle records
/// (D3D12_RAYTRACING_OPACITY_MICROMAP_DESC: u32 byte offset, u16 subdivision level, u16
/// format) and special indices are VK_EXT_opacity_micromap's, and so is the micro-triangle order.
#[repr(C)]
struct OmmArrayDesc {
    num_histogram_entries: u32,
    histogram: *const OmmHistogramEntry,
    input_buffer: u64,
    per_omm_descs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE,
}

/// D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC
#[repr(C)]
struct OmmLinkageDesc {
    index_buffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE,
    index_format: DXGI_FORMAT,
    base_location: u32,
    array: u64,
}

/// D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC: a member of the geometry descriptor's union.
#[repr(C)]
struct OmmTrianglesDesc {
    triangles: *const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    linkage: *const OmmLinkageDesc,
}

const _: () = assert!(std::mem::size_of::<OmmTrianglesDesc>() <= std::mem::size_of::<D3D12_RAYTRACING_GEOMETRY_DESC_0>());

/// A BLAS geometry's micromap: what its builds (and its sizing) link.
#[derive(Clone)]
struct MicromapBinding {
    /// The micromap, alive as long as the BLAS that references it.
    _keep: Arc<dyn ResourceImpl>,
    array: u64,
    /// GPU address of the first index.
    indices: u64,
    index_format: DXGI_FORMAT,
    index_stride: u64,
    base_triangle: u32,
}

/// What linked geometry descriptors point to: keep it until the call that reads them returns.
/// Boxed: the descriptors point into them while the vectors grow.
#[allow(clippy::vec_box)]
struct Linked {
    _triangles: Vec<Box<D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC>>,
    _linkage: Vec<Box<OmmLinkageDesc>>,
}

/// Turn the triangle geometries of `bindings` into OMM triangle geometries. Sizing links the
/// real micromap and indices too: the BLAS must be sized for the micromap it is built with.
fn link_micromaps(descs: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], bindings: &[Option<MicromapBinding>]) -> Linked {
    let mut out = Linked { _triangles: Vec::new(), _linkage: Vec::new() };
    for (d, b) in descs.iter_mut().zip(bindings) {
        let Some(b) = b else { continue };
        debug_assert!(d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES);
        let triangles = Box::new(unsafe { d.Anonymous.Triangles });
        let linkage = Box::new(OmmLinkageDesc {
            index_buffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: b.indices, StrideInBytes: b.index_stride },
            index_format: b.index_format,
            base_location: b.base_triangle,
            array: b.array,
        });
        d.Type = GEOMETRY_TYPE_OMM_TRIANGLES;
        let omm = OmmTrianglesDesc { triangles: &*triangles, linkage: &*linkage };
        unsafe { std::ptr::write(&mut d.Anonymous as *mut D3D12_RAYTRACING_GEOMETRY_DESC_0 as *mut OmmTrianglesDesc, omm) };
        out._triangles.push(triangles);
        out._linkage.push(linkage);
    }
    out
}

/// The histogram of `usage`, checked against the deepest subdivision level.
fn micromap_histogram(usage: &[MicromapUsage]) -> Result<Vec<OmmHistogramEntry>> {
    usage
        .iter()
        .filter(|u| u.count > 0)
        .map(|u| {
            if u.subdivision_level > OMM_MAX_SUBDIVISION_LEVEL {
                return Err(Error::Value(format!("micromap subdivision level {}: D3D12 goes up to {OMM_MAX_SUBDIVISION_LEVEL}", u.subdivision_level)));
            }
            Ok(OmmHistogramEntry { count: u.count, subdivision_level: u.subdivision_level, format: u.format.raw() as u32 })
        })
        .collect()
}

fn micromap_inputs(desc: &OmmArrayDesc) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        // pOpacityMicromapArrayDesc
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: desc as *const OmmArrayDesc as *const D3D12_RAYTRACING_GEOMETRY_DESC },
    }
}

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
    if flags.compact {
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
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
    /// The opacity micromap of each geometry of a BLAS (empty: none).
    micromaps: Vec<Option<MicromapBinding>>,
    /// An opacity micromap array (not a BLAS or TLAS): its histogram.
    micromap: Option<Vec<OmmHistogramEntry>>,
}

struct TlasState {
    max: u32,
    /// BLASes of the last build submitted, kept alive while the TLAS references them (a list
    /// of them, or the tracker's set: `hold_blases`).
    blases: Arc<dyn std::any::Any + Send + Sync>,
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
        let old = std::mem::replace(&mut self.state.lock().unwrap().blases, Arc::new(self.blases));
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

    /// A BLAS (`tlas: None`) or a TLAS of room for `tlas` instances exported by another copy of
    /// the crate (`export_native`: its `ID3D12Resource`, referenced here). Only traced and
    /// referenced from TLASes here: the core refuses its builds.
    ///
    /// # Safety
    /// `native` names a live acceleration structure buffer of this `ID3D12Device`.
    pub unsafe fn adopt(logical: Arc<Logical>, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Self> {
        let raw = native.handles[0] as usize as *mut std::ffi::c_void;
        let result = unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned().ok_or_else(|| Error::Value("the native acceleration structure has a null ID3D12Resource".into()))?;
        let size = unsafe { result.GetDesc() }.Width;
        Ok(Self {
            logical,
            result,
            info: info(size),
            tlas: tlas.map(|max| Arc::new(Mutex::new(TlasState { max, blases: Arc::new(()) }))),
            scratch: [0, 0],
            descs: Vec::new(),
            flags: AccelFlags::default(),
            micromaps: Vec::new(),
            micromap: None,
        })
    }

    /// A BLAS sized for `desc`, not built yet: a command list builds it (`record_build_blas`).
    pub fn new_blas(logical: Arc<Logical>, desc: &BlasDesc<'_>) -> Result<Self> {
        Self::new_blas_linked(logical, desc, Vec::new())
    }

    /// `new_blas` with one optional micromap per geometry, linked by every build.
    pub fn new_blas_with_micromaps(logical: Arc<Logical>, desc: &BlasDesc<'_>, micromaps: &[Option<BlasMicromapImpl<'_>>]) -> Result<Self> {
        let mut bindings = Vec::with_capacity(micromaps.len());
        for m in micromaps {
            let Some(m) = m else {
                bindings.push(None);
                continue;
            };
            let Some(array) = m.micromap.as_any().downcast_ref::<D3d12AccelerationStructure>().filter(|a| a.micromap.is_some()) else {
                return Err(Error::Value("expected a d3d12 Micromap".into()));
            };
            let indices = as_buffer(m.indices, "micromap indices")?;
            let (index_format, index_stride) = match m.index_format {
                IndexFormat::U16 => (DXGI_FORMAT_R16_UINT, 2),
                IndexFormat::U32 => (DXGI_FORMAT_R32_UINT, 4),
            };
            bindings.push(Some(MicromapBinding {
                _keep: m.micromap.clone(),
                array: array.gpu_address(),
                indices: unsafe { indices.resource.GetGPUVirtualAddress() } + m.index_offset,
                index_format,
                index_stride,
                base_triangle: m.base_triangle,
            }));
        }
        Self::new_blas_linked(logical, desc, bindings)
    }

    fn new_blas_linked(logical: Arc<Logical>, desc: &BlasDesc<'_>, micromaps: Vec<Option<MicromapBinding>>) -> Result<Self> {
        let dev5 = device5(&logical)?;
        let mut descs = geometry_descs(desc.geometry, None)?;
        let _linked = link_micromaps(&mut descs, &micromaps);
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
        Ok(Self {
            logical,
            result,
            info: info(size),
            tlas: None,
            scratch: [prebuild.ScratchDataSizeInBytes, prebuild.UpdateScratchDataSizeInBytes],
            descs: desc.geometry.to_vec(),
            flags: desc.flags,
            micromaps,
            micromap: None,
        })
    }

    /// Copies of `blases` in their compacted sizes (`DeviceImpl::compact_blases`).
    pub fn compact(logical: &Arc<Logical>, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        let sources = blases
            .iter()
            .map(|b| b.as_any().downcast_ref::<Self>().ok_or_else(|| Error::Value("expected a d3d12 BLAS".into())))
            .collect::<Result<Vec<_>>>()?;
        let addresses: Vec<u64> = sources.iter().map(|s| s.gpu_address()).collect();
        let bytes = 8 * addresses.len() as u64;
        let sizes = buffer(logical, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        let readback = buffer(logical, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
        logical.submit(|list| {
            let info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: unsafe { sizes.GetGPUVirtualAddress() },
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            unsafe {
                list.ResourceBarrier(&[uav_barrier(None), transition(&sizes, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list4(list)?.EmitRaytracingAccelerationStructurePostbuildInfo(&info, &addresses);
                list.ResourceBarrier(&[transition(&sizes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&readback, 0, &sizes, 0, bytes);
            }
            Ok(())
        })?;
        let mut compacted = vec![0u64; addresses.len()];
        unsafe {
            let mut mapped = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped)).map_err(hr("unable to map the compacted sizes"))?;
            std::ptr::copy_nonoverlapping(mapped as *const u64, compacted.as_mut_ptr(), addresses.len());
            readback.Unmap(0, None);
        }
        let mut copies = Vec::with_capacity(sources.len());
        for (s, &size) in sources.iter().zip(&compacted) {
            // (A driver that has no size to give: the original's.)
            let size = if size == 0 { s.info.size } else { size };
            copies.push(Self {
                logical: logical.clone(),
                result: buffer(logical, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?,
                info: info(size),
                tlas: None,
                scratch: [0, 0],
                descs: s.descs.clone(),
                flags: s.flags,
                micromaps: s.micromaps.clone(),
                micromap: None,
            });
        }
        logical.submit(|list| {
            let list4 = list4(list)?;
            for (&s, c) in addresses.iter().zip(&copies) {
                unsafe { list4.CopyRaytracingAccelerationStructure(c.gpu_address(), s, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT) };
            }
            unsafe { list.ResourceBarrier(&[uav_barrier(None)]) };
            Ok(())
        })?;
        Ok(copies.into_iter().map(|c| Arc::new(c) as Arc<dyn ResourceImpl>).collect())
    }

    /// An opacity micromap array with room for `usage`, not built yet (`record_build_micromap`).
    pub fn new_micromap(logical: Arc<Logical>, usage: &[MicromapUsage]) -> Result<Self> {
        let dev5 = device5(&logical)?;
        let histogram = micromap_histogram(usage)?;
        // Sizing reads no GPU memory but refuses null inputs: aligned placeholders.
        let placeholder = crate::MICROMAP_BUILD_ALIGNMENT;
        let desc = OmmArrayDesc {
            num_histogram_entries: histogram.len() as u32,
            histogram: histogram.as_ptr(),
            input_buffer: placeholder,
            per_omm_descs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: placeholder, StrideInBytes: crate::MICROMAP_TRIANGLE_SIZE },
        };
        let inputs = micromap_inputs(&desc);
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { dev5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild) };
        if prebuild.ResultDataMaxSizeInBytes == 0 {
            return Err(Error::Value("invalid micromap usage".into()));
        }
        let size = prebuild.ResultDataMaxSizeInBytes;
        let result = buffer(&logical, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        Ok(Self {
            logical,
            result,
            info: info(size),
            tlas: None,
            scratch: [prebuild.ScratchDataSizeInBytes, 0],
            descs: Vec::new(),
            flags: AccelFlags::default(),
            micromaps: Vec::new(),
            micromap: Some(histogram),
        })
    }

    /// Record the build of this micromap from the opacity data and triangle records at GPU
    /// addresses `data` and `triangles`, with its scratch memory at `scratch`.
    pub(crate) fn record_build_micromap(&self, list: &ID3D12GraphicsCommandList, data: u64, triangles: u64, scratch: u64) -> Result<()> {
        let Some(histogram) = &self.micromap else { return Err(Error::Value("not a micromap".into())) };
        if !data.is_multiple_of(crate::MICROMAP_BUILD_ALIGNMENT) || !triangles.is_multiple_of(crate::MICROMAP_BUILD_ALIGNMENT) {
            return Err(Error::Value(format!("micromap data and triangle addresses must be multiples of {}", crate::MICROMAP_BUILD_ALIGNMENT)));
        }
        let desc = OmmArrayDesc {
            num_histogram_entries: histogram.len() as u32,
            histogram: histogram.as_ptr(),
            input_buffer: data,
            per_omm_descs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: triangles, StrideInBytes: crate::MICROMAP_TRIANGLE_SIZE },
        };
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: self.gpu_address(),
            Inputs: micromap_inputs(&desc),
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch,
        };
        unsafe { list4(list)?.BuildRaytracingAccelerationStructure(&build, None) };
        Ok(())
    }

    /// Record the build (or in-place update) of this BLAS from `geometry`, with its scratch
    /// memory at GPU address `scratch`.
    pub(crate) fn record_build_blas(&self, list: &ID3D12GraphicsCommandList, geometry: &[BlasGeometryImpl<'_>], scratch: u64, mode: BuildMode) -> Result<()> {
        if self.tlas.is_some() || self.micromap.is_some() {
            return Err(Error::Value("not a BLAS".into()));
        }
        let mut descs = geometry_descs(&self.descs, Some(geometry))?;
        let _linked = link_micromaps(&mut descs, &self.micromaps);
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
            tlas: Some(Arc::new(Mutex::new(TlasState { max, blases: Arc::new(()) }))),
            scratch: [prebuild.ScratchDataSizeInBytes, prebuild.UpdateScratchDataSizeInBytes],
            descs: Vec::new(),
            flags: desc.flags,
            micromaps: Vec::new(),
            micromap: None,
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
    let Some(blas) = inst.blas.as_any().downcast_ref::<D3d12AccelerationStructure>().filter(|b| b.tlas.is_none() && b.micromap.is_none()) else {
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

/// The descriptor of an unused TLAS instance. A null BLAS address makes one inactive (DXR spec,
/// "Inactive primitives and instances"), but WARP reads through it and the process dies (Windows
/// 10.0.26100.10248's d3d10warp.dll): a software adapter gets a BLAS of one empty box, with mask 0.
/// The device keeps that BLAS, since a TLAS built from the instances may outlive them.
fn unused_instance(logical: &Arc<Logical>) -> Result<D3D12_RAYTRACING_INSTANCE_DESC> {
    if !logical.software {
        return Ok(D3D12_RAYTRACING_INSTANCE_DESC::default());
    }
    let mut kept = logical.unused_blas.lock().unwrap();
    let blas = match &*kept {
        Some(blas) => blas.clone(),
        None => {
            let geometry = [GeometryDesc::Aabbs { max_count: 1, flags: GeometryFlags::default() }];
            let blas = D3d12AccelerationStructure::new_blas(logical.clone(), &BlasDesc { geometry: &geometry, flags: AccelFlags::default() })?;
            // Zeroed, as every committed resource: one box of no size at the origin.
            let aabbs = buffer(logical, 24, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let scratch = buffer(logical, blas.scratch[0], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
            let mut descs = geometry_descs(&geometry, None)?;
            descs[0].Anonymous.AABBs.AABBs.StartAddress = unsafe { aabbs.GetGPUVirtualAddress() };
            let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas.gpu_address(),
                Inputs: blas_inputs(&descs, AccelFlags::default()),
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
            };
            logical.submit(|list| {
                unsafe {
                    list4(list)?.BuildRaytracingAccelerationStructure(&build, None);
                    list.ResourceBarrier(&[uav_barrier(None)]);
                }
                Ok(())
            })?;
            kept.insert(blas.result.clone()).clone()
        }
    };
    Ok(D3D12_RAYTRACING_INSTANCE_DESC { AccelerationStructure: unsafe { blas.GetGPUVirtualAddress() }, ..Default::default() })
}

/// TLAS instances read when the GPU runs a build (spec 2026-12-02-reusable-command-lists §3.2):
/// `max` descriptors in a custom heap buffer (`custom_buffer`), mapped for the object's life,
/// which transform writes copy into (spec 2026-12-03-gpu-tlas-transforms §5.2). Unused
/// descriptors are inactive: a null BLAS address and mask 0, which DXR skips (on a software
/// adapter `unused_instance`'s BLAS and mask 0, which no ray enters).
///
/// The buffer is in COMMON at the start of every ExecuteCommandLists (buffers decay): each
/// command list segment tracks its state itself (`D3d12CommandList::instance_states`).
pub struct D3d12TlasInstances {
    logical: Arc<Logical>,
    pub(crate) buffer: ID3D12Resource,
    mapped: *mut D3D12_RAYTRACING_INSTANCE_DESC,
    max: u32,
    /// What unused descriptors hold.
    unused: D3D12_RAYTRACING_INSTANCE_DESC,
}

// The mapping is written only while no submitted build reads it (the core checks).
unsafe impl Send for D3d12TlasInstances {}
unsafe impl Sync for D3d12TlasInstances {}

impl D3d12TlasInstances {
    pub fn new(logical: Arc<Logical>, max: u32) -> Result<Self> {
        let size = std::mem::size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64 * max as u64;
        let unused = unused_instance(&logical)?;
        let buffer = custom_buffer(&logical, size)?;
        let mut mapped = std::ptr::null_mut();
        unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)) }.map_err(hr("Unable to map the instance buffer"))?;
        let out = Self { logical, buffer, mapped: mapped as *mut D3D12_RAYTRACING_INSTANCE_DESC, max, unused };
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
            let desc = descs.get(i).copied().unwrap_or(self.unused);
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
    fn write_transforms(&self, items: &[(u32, [[f32; 4]; 3])]) -> Result<()> {
        for &(i, transform) in items {
            // `Transform` is the first 48 bytes of each descriptor, row-major.
            unsafe { std::ptr::write_unaligned(self.mapped.add(i as usize) as *mut [[f32; 4]; 3], transform) };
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
    fn hold_blases(&self, blases: crate::tracker::TlasBlases) {
        if let Some(t) = &self.tlas {
            let old = std::mem::replace(&mut t.lock().unwrap().blases, Arc::new(blases));
            crate::backend::release_after_lock(old);
        }
    }
    fn set_label(&self, label: &str) {
        set_name(&self.result, label);
    }
    fn export_native(&self) -> Result<crate::NativeResource> {
        if self.micromap.is_some() {
            return Err(Error::Unsupported("exporting an opacity micromap".into()));
        }
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [self.result.as_raw() as usize as u64, 0], offset: 0, state: crate::NATIVE_STATE_COMMON })
    }
}

impl Drop for D3d12AccelerationStructure {
    fn drop(&mut self) {
        // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
        let _ = self.logical.flush_all();
    }
}
