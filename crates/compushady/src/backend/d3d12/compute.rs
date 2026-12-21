use std::any::Any;
use std::mem::ManuallyDrop;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use windows::Win32::Foundation::RECT;
use windows::core::{IUnknown, Interface};
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D_PRIMITIVE_TOPOLOGY_LINESTRIP, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::raytracing::D3d12AccelerationStructure;
use super::resource::D3d12Resource;
use super::{Logical, hr, set_name};
use crate::backend::{ComputeDescImpl, ComputeImpl, QueueIndex, RasterizerDescImpl, RasterizerImpl, RayTracerDescImpl, RayTracerImpl, ResourceImpl, SamplerImpl};
use crate::raster_state::MAX_VERTEX_BUFFERS;
use crate::stamps::{QUEUES, Stamp, Stamps};
use crate::types::*;
use crate::{BlendFactor, BlendOp, BlendState, CompareOp, CullMode, Error, IndexFormat, Result, Topology};

/// Kind of a resource binding as declared by the shader (DXIL `PSV0` part).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Declared {
    Typed,
    Raw,
    Structured,
    Other,
}

/// Read the resource bindings of a DXIL container from its PSV0 (pipeline state validation)
/// part: `(class, register) -> kind`, for space 0. Unknown layouts yield an empty list.
fn dxil_bindings(code: &[u8]) -> Vec<(BindingClass, u32, u32, Declared)> {
    let u32_at = |o: usize| code.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut out = Vec::new();
    if code.get(0..4) != Some(b"DXBC") {
        return out;
    }
    let Some(parts) = u32_at(28) else { return out };
    for i in 0..parts as usize {
        let Some(offset) = u32_at(32 + i * 4).map(|o| o as usize) else { return out };
        if code.get(offset..offset + 4) != Some(b"PSV0") {
            continue;
        }
        let data = offset + 8;
        let Some(info_size) = u32_at(data) else { return out };
        let mut cursor = data + 4 + info_size as usize;
        let Some(count) = u32_at(cursor) else { return out };
        cursor += 4;
        if count == 0 {
            return out;
        }
        let Some(entry_size) = u32_at(cursor).map(|v| v as usize) else { return out };
        cursor += 4;
        for _ in 0..count {
            let (Some(kind), Some(space), Some(lower), Some(upper)) = (u32_at(cursor), u32_at(cursor + 4), u32_at(cursor + 8), u32_at(cursor + 12)) else {
                return out;
            };
            cursor += entry_size;
            if space != 0 {
                continue;
            }
            let (class, declared) = match kind {
                1 => (BindingClass::Sampler, Declared::Other),
                2 => (BindingClass::Cbv, Declared::Other),
                3 => (BindingClass::Srv, Declared::Typed),
                4 => (BindingClass::Srv, Declared::Raw),
                5 => (BindingClass::Srv, Declared::Structured),
                6 => (BindingClass::Uav, Declared::Typed),
                7 => (BindingClass::Uav, Declared::Raw),
                8 | 9 => (BindingClass::Uav, Declared::Structured),
                _ => continue,
            };
            out.push((class, lower, upper, declared));
        }
        return out;
    }
    out
}

/// The vertex inputs a DXIL container declares, from its input signature (the ISG1 part):
/// `(semantic, semantic index, location)`, system values left out. The location is the one the
/// SPIR-V of the same shader has. naga names an input `LOC<location>` and SPIRV-Cross
/// `TEXCOORD<location>`; the inputs of other HLSL count from 0 in their order, as in DXC's SPIR-V.
/// `None`: no readable signature.
fn vertex_inputs(code: &[u8]) -> Option<Vec<(String, u32, u32)>> {
    let u32_at = |o: usize| Some(u32::from_le_bytes(code.get(o..o.checked_add(4)?)?.try_into().unwrap()));
    if code.get(0..4)? != b"DXBC" {
        return None;
    }
    let part = (0..u32_at(28)? as usize).find_map(|i| u32_at(32 + i * 4).map(|o| o as usize).filter(|o| code.get(*o..*o + 4) == Some(b"ISG1")))?;
    let data = part + 8;
    let (count, first) = (u32_at(data)? as usize, u32_at(data + 4)? as usize);
    // Per element: stream, name (an offset), semantic index, system value, type, register, masks.
    let mut inputs = Vec::new();
    for i in 0..count {
        let e = data + first + i * 32;
        let name = code.get(data + u32_at(e + 4)? as usize..)?;
        let name = String::from_utf8(name[..name.iter().position(|b| *b == 0)?].to_vec()).ok()?;
        if u32_at(e + 12)? == 0 {
            inputs.push((u32_at(e + 20)?, name, u32_at(e + 8)?));
        }
    }
    inputs.sort_by_key(|i| i.0);
    let indexed = ["LOC", "TEXCOORD"].iter().any(|n| inputs.iter().all(|i| i.1 == *n));
    Some(inputs.into_iter().enumerate().map(|(i, (_, name, index))| (name, index, if indexed { index } else { i as u32 })).collect())
}

fn attribute_format(f: crate::AttributeFormat) -> DXGI_FORMAT {
    use crate::AttributeFormat as F;
    use windows::Win32::Graphics::Dxgi::Common::*;
    match f {
        F::Float32 => DXGI_FORMAT_R32_FLOAT,
        F::Float32x2 => DXGI_FORMAT_R32G32_FLOAT,
        F::Float32x3 => DXGI_FORMAT_R32G32B32_FLOAT,
        F::Float32x4 => DXGI_FORMAT_R32G32B32A32_FLOAT,
        F::Float16x2 => DXGI_FORMAT_R16G16_FLOAT,
        F::Float16x4 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        F::Snorm16x2 => DXGI_FORMAT_R16G16_SNORM,
        F::Snorm16x4 => DXGI_FORMAT_R16G16B16A16_SNORM,
        F::Unorm16x2 => DXGI_FORMAT_R16G16_UNORM,
        F::Unorm16x4 => DXGI_FORMAT_R16G16B16A16_UNORM,
        F::Snorm8x4 => DXGI_FORMAT_R8G8B8A8_SNORM,
        F::Unorm8x4 => DXGI_FORMAT_R8G8B8A8_UNORM,
        F::Uint8x4 => DXGI_FORMAT_R8G8B8A8_UINT,
        F::Uint32 => DXGI_FORMAT_R32_UINT,
        F::Uint32x2 => DXGI_FORMAT_R32G32_UINT,
        F::Uint32x3 => DXGI_FORMAT_R32G32B32_UINT,
        F::Uint32x4 => DXGI_FORMAT_R32G32B32A32_UINT,
        F::Sint32 => DXGI_FORMAT_R32_SINT,
        F::Sint32x2 => DXGI_FORMAT_R32G32_SINT,
        F::Sint32x3 => DXGI_FORMAT_R32G32B32_SINT,
        F::Sint32x4 => DXGI_FORMAT_R32G32B32A32_SINT,
    }
}

/// The input layout of `slots` for the vertex shader `vs`, with the names its elements point at.
fn input_layout(slots: &[crate::render_pass::VertexSlot], vs: &ShaderBlob) -> Result<(Vec<D3D12_INPUT_ELEMENT_DESC>, Vec<std::ffi::CString>)> {
    let (mut elements, mut names) = (Vec::new(), Vec::new());
    if slots.is_empty() {
        return Ok((elements, names));
    }
    let inputs = vertex_inputs(&vs.code).ok_or_else(|| Error::Value("the vertex shader has no input signature to match its vertex buffers with".into()))?;
    for (name, index, location) in inputs {
        let found = slots.iter().enumerate().find_map(|(slot, s)| s.attributes.iter().find(|a| a.location == location).map(|a| (slot, s, a)));
        let Some((slot, s, a)) = found else {
            return Err(Error::Value(format!("the vertex shader reads location {location} ({name}{index}), which no vertex buffer has")));
        };
        let name = std::ffi::CString::new(name).map_err(|_| Error::Value("invalid semantic name".into()))?;
        elements.push(D3D12_INPUT_ELEMENT_DESC {
            // The heap storage of `name`, which stays put when it moves into `names`.
            SemanticName: windows::core::PCSTR(name.as_ptr() as *const u8),
            SemanticIndex: index,
            Format: attribute_format(a.format),
            InputSlot: slot as u32,
            AlignedByteOffset: a.offset,
            InputSlotClass: if s.per_instance { D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA } else { D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA },
            InstanceDataStepRate: s.per_instance as u32,
        });
        names.push(name);
    }
    Ok((elements, names))
}

pub struct D3d12Sampler {
    pub(crate) desc: D3D12_SAMPLER_DESC,
}

impl D3d12Sampler {
    pub fn new(desc: &SamplerDesc) -> Self {
        let address = |m| match m {
            AddressMode::Wrap => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressMode::Mirror => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
            AddressMode::Clamp => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressMode::Border => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        };
        let reduction = if desc.compare.is_some() { D3D12_FILTER_REDUCTION_TYPE_COMPARISON } else { D3D12_FILTER_REDUCTION_TYPE_STANDARD };
        let filter = if desc.anisotropy > 1 {
            if desc.compare.is_some() { D3D12_FILTER_COMPARISON_ANISOTROPIC } else { D3D12_FILTER_ANISOTROPIC }
        } else {
            // D3D12_ENCODE_BASIC_FILTER(min, mag, mip, reduction); Point = 0 and Linear = 1 are
            // D3D12's filter types.
            D3D12_FILTER((desc.filter_min as i32) << 4 | (desc.filter_mag as i32) << 2 | (desc.filter_mip as i32) | reduction.0 << 7)
        };
        let border = match desc.border {
            BorderColor::TransparentBlack => [0.0; 4],
            BorderColor::OpaqueBlack => [0.0, 0.0, 0.0, 1.0],
            BorderColor::OpaqueWhite => [1.0; 4],
        };
        Self {
            desc: D3D12_SAMPLER_DESC {
                Filter: filter,
                AddressU: address(desc.address_mode_u),
                AddressV: address(desc.address_mode_v),
                AddressW: address(desc.address_mode_w),
                MipLODBias: 0.0,
                MaxAnisotropy: desc.anisotropy.clamp(1, 16),
                ComparisonFunc: desc.compare.map_or(D3D12_COMPARISON_FUNC_NEVER, compare_op),
                BorderColor: border,
                MinLOD: desc.lod_min,
                MaxLOD: desc.lod_max,
            },
        }
    }
}

impl SamplerImpl for D3d12Sampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct D3d12Compute {
    logical: Arc<Logical>,
    root_signature: ID3D12RootSignature,
    pipeline: Pipeline,
    /// CPU-only copy of the resource descriptors, kept in sync on every bind: new binding
    /// versions copy from it (shader-visible heaps cannot be a copy source).
    staging: Option<ID3D12DescriptorHeap>,
    /// The binding version later commands use (spec §4.2).
    bindings: Mutex<Arc<D3d12BindingVersion>>,
    /// The shader-visible heaps holding the resource tables of the binding versions, newest
    /// last (see `TablePage`). Bindless pipelines keep none: each version owns its page.
    pages: Mutex<Vec<Arc<TablePage>>>,
    /// Shader-visible heaps created for resource tables, and pages released (counters for
    /// tests).
    table_heaps: AtomicU64,
    pages_released: AtomicU64,
    /// Every queue's completed fence value at the last look for idle pages: one look per
    /// change of any of them.
    swept: Mutex<Stamp>,
    /// What each root parameter is.
    params: Vec<Param>,
    push_size: u32,
    /// For each push constants parameter, in order: where its shaders read the words of the
    /// packed block (`PushMap`), when that is not where the block has them.
    push_maps: Vec<Option<PushMap>>,
    bindless: u32,
    /// Slots per class (bindless: `bindless` each; otherwise the counts).
    counts: [u32; 3],
    /// What each descriptor of the resource table holds: the class of its register and the
    /// slot it shows (`None`: a null descriptor, for a register no slot fills).
    positions: Vec<(BindingClass, Option<u32>)>,
    /// The buffer view kind the stage declares at each descriptor of the resource table.
    declared: Vec<Option<Declared>>,
    /// Render and depth targets of a graphics pipeline (Rasterizer).
    graphics: Option<Graphics>,
}

/// A shader-visible CBV/SRV/UAV heap holding `slots` resource tables of one pipeline, one per
/// binding version. Creating a shader-visible heap costs about 0.5 ms and releasing one about
/// 0.2 ms, so a `bind` while a list holds the current version takes a free table here instead
/// of a heap of its own.
struct TablePage {
    logical: Arc<Logical>,
    heap: Option<ID3D12DescriptorHeap>,
    slots: u32,
    /// Descriptors per table.
    total: u32,
    state: Mutex<PageState>,
    /// Fence values (per queue) of the last submitted work using any of its tables.
    last_use: Stamps,
}

struct PageState {
    /// Tables never handed out: `next..slots`.
    next: u32,
    /// Tables given back, with the fence values after which the GPU no longer reads them
    /// (roughly in fence order; never submitted, all 0, at the front).
    free: VecDeque<(u32, Stamp)>,
    /// Looks for idle pages (one per change of the completed fence values) that found it idle
    /// in a row.
    idle_sweeps: u32,
}

/// Looks in a row a page other than the newest must be found idle in to be released: a page
/// a list only sometimes needs is kept, not recreated on every list that does.
const IDLE_SWEEPS: u32 = 8;

impl TablePage {
    fn new(logical: &Arc<Logical>, total: u32, slots: u32) -> Result<Self> {
        let heap = resource_heap(logical, total * slots, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?;
        Ok(Self { logical: logical.clone(), heap: Some(heap), slots, total, state: Mutex::new(PageState { next: 0, free: VecDeque::new(), idle_sweeps: 0 }), last_use: Stamps::default() })
    }

    /// A table no command list holds and the GPU no longer reads, if any.
    fn take(&self) -> Option<u32> {
        let mut state = self.state.lock().unwrap();
        if state.next < self.slots {
            state.next += 1;
            state.idle_sweeps = 0;
            return Some(state.next - 1);
        }
        // A busy table at the front does not hide done ones right behind it. Each queue's
        // completed value is read once, and only for the queues the stamps use.
        let mut completed = [None; QUEUES];
        let i = state.free.iter().take(8).position(|(_, stamp)| {
            crate::stamps::stamp_done(stamp, |q| *completed[q].get_or_insert_with(|| self.logical.completed(q)))
        })?;
        state.idle_sweeps = 0;
        state.free.remove(i).map(|(slot, _)| slot)
    }

    /// Every table is free and the GPU no longer reads any of them.
    #[cfg(test)]
    fn idle(&self) -> bool {
        let state = self.state.lock().unwrap();
        self.idle_in(&state)
    }

    fn idle_in(&self, state: &PageState) -> bool {
        state.next == self.slots && state.free.len() == self.slots as usize && self.last_use.done(|q| self.logical.completed(q))
    }

    /// One look for idle pages: whether this page has now been idle, and untouched, for
    /// `IDLE_SWEEPS` looks in a row.
    fn sweep(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        if self.idle_in(&state) {
            state.idle_sweeps += 1;
        } else {
            state.idle_sweeps = 0;
        }
        state.idle_sweeps >= IDLE_SWEEPS
    }

    /// Give `slot` back: the GPU reads it until fence values `stamp` (all 0: never submitted).
    fn give_back(&self, slot: u32, stamp: Stamp) {
        for (q, &value) in stamp.iter().enumerate() {
            self.last_use.stamp(q, value);
        }
        let mut state = self.state.lock().unwrap();
        if stamp == [0; QUEUES] {
            state.free.push_front((slot, stamp));
        } else {
            state.free.push_back((slot, stamp));
        }
    }

    fn heap(&self) -> &ID3D12DescriptorHeap {
        self.heap.as_ref().unwrap()
    }

    /// Byte offset of table `slot` from the start of the heap.
    fn offset(&self, slot: u32) -> usize {
        slot as usize * self.total as usize * self.logical.cbv_srv_uav_increment as usize
    }
}

impl Drop for TablePage {
    fn drop(&mut self) {
        // The GPU may still read the tables (a fence dropped unwaited): free the heap after it.
        let heap = self.heap.take().into_iter().filter_map(|h| h.cast::<IUnknown>().ok());
        self.logical.defer(self.last_use.get_mut(), heap);
    }
}

/// One version of a pipeline's bindings (spec §4.2): its resource table and sampler heap,
/// frozen once a command list recorded them. A `bind` while a list holds the version, or while
/// submitted work uses it, makes a new one.
pub(crate) struct D3d12BindingVersion {
    logical: Arc<Logical>,
    /// The heap of the resource table (a `TablePage`'s, or an application DescriptorHeap's).
    resources: Option<ID3D12DescriptorHeap>,
    /// The page and slot of the resource table (none on an application DescriptorHeap).
    table: Option<(Arc<TablePage>, u32)>,
    /// Byte offset of the resource table in `resources`.
    offset: usize,
    samplers: Option<ID3D12DescriptorHeap>,
    /// The heaps of an application DescriptorHeap (shaders index them directly: no tables).
    global: bool,
    /// The GPU address each dynamic constant buffer slot shows at offset 0 (its root CBV's,
    /// before the operation's offset): the bound buffer's, plus a buffer view's offset.
    root_cbvs: Vec<AtomicU64>,
    /// The GPU address of the TLAS each SRV slot shows (heap pipelines: their root SRVs).
    root_srvs: Vec<AtomicU64>,
    /// Fence values (per queue) of the last submitted work using the heaps.
    last_use: Stamps,
    /// `GetGPUDescriptorHandleForHeapStart` of `resources` (plus `offset`) and of `samplers`,
    /// taken once rather than on every operation recorded with the version.
    starts: [Option<u64>; 2],
}

/// A version's `starts`.
fn heap_starts(resources: &Option<ID3D12DescriptorHeap>, offset: usize, samplers: &Option<ID3D12DescriptorHeap>) -> [Option<u64>; 2] {
    unsafe {
        [
            resources.as_ref().map(|h| h.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64),
            samplers.as_ref().map(|h| h.GetGPUDescriptorHandleForHeapStart().ptr),
        ]
    }
}

unsafe impl Send for D3d12BindingVersion {}
unsafe impl Sync for D3d12BindingVersion {}

impl D3d12BindingVersion {
    /// Work submitted on queue `queue` reading the heaps completes at its fence value `value`.
    pub fn used_until(&self, queue: QueueIndex, value: u64) {
        self.last_use.stamp(queue, value);
    }

    fn busy(&self) -> bool {
        !self.last_use.done(|q| self.logical.completed(q))
    }
}

impl Drop for D3d12BindingVersion {
    fn drop(&mut self) {
        // The GPU may still read the heaps (a fence dropped unwaited): free them after it.
        let last_use = self.last_use.get_mut();
        if let Some((page, slot)) = self.table.take() {
            page.give_back(slot, last_use);
        }
        let heaps = [self.resources.take(), self.samplers.take()].into_iter().flatten().filter_map(|h| h.cast::<IUnknown>().ok());
        self.logical.defer(last_use, heaps);
    }
}

/// What a command list has set (raw interface pointers, 0: nothing known), so that operations
/// reusing a pipeline and binding version do not set them again.
#[derive(Default)]
pub(crate) struct Bound {
    /// The pipeline state or ray tracing state object.
    pipeline: usize,
    /// The resource and sampler descriptor heaps.
    heaps: [usize; 2],
    /// The compute and graphics root signatures.
    root: [usize; 2],
    /// The GPU addresses of the compute and graphics descriptor tables.
    tables: [Option<[u64; 2]>; 2],
    /// The primitive topology set (0, `D3D_PRIMITIVE_TOPOLOGY_UNDEFINED`: none yet).
    topology: i32,
    /// The vertex buffers of the pass by slot: address and bytes. A view of one has the stride
    /// of the pipeline that reads it, so the draws set the views.
    vertex: [(u64, u32); MAX_VERTEX_BUFFERS],
    /// How many views are set, with which strides (`None`: set them again).
    strides: Option<(usize, [u32; MAX_VERTEX_BUFFERS])>,
}

impl Bound {
    pub(crate) fn set_vertex_buffer(&mut self, slot: u32, address: u64, bytes: u32) {
        self.vertex[slot as usize] = (address, bytes);
        self.strides = None;
    }

    /// A pass starts and ends with no vertex buffers.
    pub(crate) fn clear_vertex_buffers(&mut self) {
        self.vertex = Default::default();
        self.strides = None;
    }
}

enum Pipeline {
    State(ID3D12PipelineState),
    /// A ray tracing state object and its shader table (upload heap): the ray generation
    /// record, the miss records and the hit group records, at these offsets, and at `template`
    /// a `D3D12_DISPATCH_RAYS_DESC` of these tables with sizes 0 (dispatch_rays_indirect).
    RayTracing { state: ID3D12StateObject, table: ID3D12Resource, miss: (u64, u64), hit: (u64, u64), callable: (u64, u64), template: u64 },
}

/// Shader table layout: records of one shader identifier, tables aligned to 64 bytes.
const RECORD: u64 = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES as u64;
const TABLE_ALIGNMENT: u64 = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT as u64;

/// `D3D12_DISPATCH_RAYS_DESC`: its size, the bytes of its four table ranges (width, height and
/// depth follow), and the region of the shader-table resource holding a template of it.
pub(crate) const RAYS_DESC_BYTES: u64 = 104;
pub(crate) const RAYS_TABLES_BYTES: u64 = 88;
const RAYS_TEMPLATE_BYTES: u64 = 128;
const _: () = assert!(std::mem::size_of::<D3D12_DISPATCH_RAYS_DESC>() as u64 == RAYS_DESC_BYTES);
const _: () = assert!(std::mem::offset_of!(D3D12_DISPATCH_RAYS_DESC, Width) as u64 == RAYS_TABLES_BYTES);

/// The `DispatchRays` arguments of a shader table at GPU address `base` (ray generation record at
/// 0, then the `(offset, size)` of the miss, hit group and callable tables) for a `size` grid.
fn rays_desc(base: u64, miss: (u64, u64), hit: (u64, u64), callable: (u64, u64), [x, y, z]: [u32; 3]) -> D3D12_DISPATCH_RAYS_DESC {
    let range = |(offset, size): (u64, u64)| D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
        StartAddress: if size > 0 { base + offset } else { 0 },
        SizeInBytes: size,
        StrideInBytes: RECORD,
    };
    D3D12_DISPATCH_RAYS_DESC {
        RayGenerationShaderRecord: D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: base, SizeInBytes: RECORD },
        MissShaderTable: range(miss),
        HitGroupTable: range(hit),
        CallableShaderTable: range(callable),
        Width: x,
        Height: y,
        Depth: z,
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The (unmangled) names of the functions of a DXIL library, from its runtime data (the RDAT
/// part: a string buffer, part 1, and a function table, part 4, whose records begin with the
/// mangled and unmangled names' offsets in the buffer). `None` when the container has no such
/// table or does not parse.
fn dxil_library_functions(code: &[u8]) -> Option<Vec<String>> {
    let u32_at = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    if code.get(..4)? != b"DXBC" {
        return None;
    }
    // The container: parts at the offsets after the header, each a fourcc, a size and its data.
    let rdat = (0..u32_at(28)?).find_map(|i| {
        let part = u32_at(32 + 4 * i)?;
        (code.get(part..part + 4)? == b"RDAT").then_some(part + 8)
    })?;
    // RDAT: version, part count, part offsets; each part a type, a size and its data.
    let mut parts = [None; 5];
    for i in 0..u32_at(rdat + 4)? {
        let part = rdat + u32_at(rdat + 8 + 4 * i)?;
        let (kind, size) = (u32_at(part)?, u32_at(part + 4)?);
        if let Some(slot) = parts.get_mut(kind) {
            *slot = Some((part + 8, size));
        }
    }
    let ((strings, strings_size), (table, _)) = (parts[1]?, parts[4]?);
    let string = |offset: usize| {
        let bytes = code.get(strings + offset..strings + strings_size)?;
        let end = bytes.iter().position(|&b| b == 0)?;
        String::from_utf8(bytes[..end].to_vec()).ok()
    };
    let (count, stride) = (u32_at(table)?, u32_at(table + 4)?);
    if stride < 8 {
        return None;
    }
    (0..count).map(|i| string(u32_at(table + 8 + i * stride + 4)?)).collect()
}

struct Graphics {
    rtv_heap: Option<ID3D12DescriptorHeap>,
    dsv_heap: Option<ID3D12DescriptorHeap>,
    rtv: Vec<ID3D12Resource>,
    /// Kept alive with the views of it.
    _dsv: Option<ID3D12Resource>,
    /// The depth target has a stencil plane: baked clears clear it to 0.
    stencil: bool,
    width: u32,
    height: u32,
    /// What `IASetPrimitiveTopology` sets before each draw.
    topology: D3D_PRIMITIVE_TOPOLOGY,
    /// The vertex buffer slots: how many, and the stride of each.
    strides: (usize, [u32; MAX_VERTEX_BUFFERS]),
}

/// The D3D12 blend factor of `f` in the colour equation, or in the alpha equation (`alpha`),
/// where D3D12 refuses `*_COLOR` factors: they become their alpha twins there, which is what
/// Vulkan, Metal and WebGPU read from a colour factor in the alpha equation.
fn blend_factor(f: BlendFactor, alpha: bool) -> D3D12_BLEND {
    match f {
        BlendFactor::Zero => D3D12_BLEND_ZERO,
        BlendFactor::One => D3D12_BLEND_ONE,
        BlendFactor::Src if alpha => D3D12_BLEND_SRC_ALPHA,
        BlendFactor::Src => D3D12_BLEND_SRC_COLOR,
        BlendFactor::OneMinusSrc if alpha => D3D12_BLEND_INV_SRC_ALPHA,
        BlendFactor::OneMinusSrc => D3D12_BLEND_INV_SRC_COLOR,
        BlendFactor::SrcAlpha => D3D12_BLEND_SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => D3D12_BLEND_INV_SRC_ALPHA,
        BlendFactor::Dst if alpha => D3D12_BLEND_DEST_ALPHA,
        BlendFactor::Dst => D3D12_BLEND_DEST_COLOR,
        BlendFactor::OneMinusDst if alpha => D3D12_BLEND_INV_DEST_ALPHA,
        BlendFactor::OneMinusDst => D3D12_BLEND_INV_DEST_COLOR,
        BlendFactor::DstAlpha => D3D12_BLEND_DEST_ALPHA,
        BlendFactor::OneMinusDstAlpha => D3D12_BLEND_INV_DEST_ALPHA,
        BlendFactor::SrcAlphaSaturated => D3D12_BLEND_SRC_ALPHA_SAT,
        BlendFactor::Constant => D3D12_BLEND_BLEND_FACTOR,
        BlendFactor::OneMinusConstant => D3D12_BLEND_INV_BLEND_FACTOR,
        BlendFactor::Src1 if alpha => D3D12_BLEND_SRC1_ALPHA,
        BlendFactor::Src1 => D3D12_BLEND_SRC1_COLOR,
        BlendFactor::OneMinusSrc1 if alpha => D3D12_BLEND_INV_SRC1_ALPHA,
        BlendFactor::OneMinusSrc1 => D3D12_BLEND_INV_SRC1_COLOR,
        BlendFactor::Src1Alpha => D3D12_BLEND_SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha => D3D12_BLEND_INV_SRC1_ALPHA,
    }
}

fn blend_op(op: BlendOp) -> D3D12_BLEND_OP {
    match op {
        BlendOp::Add => D3D12_BLEND_OP_ADD,
        BlendOp::Subtract => D3D12_BLEND_OP_SUBTRACT,
        BlendOp::ReverseSubtract => D3D12_BLEND_OP_REV_SUBTRACT,
        BlendOp::Min => D3D12_BLEND_OP_MIN,
        BlendOp::Max => D3D12_BLEND_OP_MAX,
    }
}

fn compare_op(op: CompareOp) -> D3D12_COMPARISON_FUNC {
    match op {
        CompareOp::Never => D3D12_COMPARISON_FUNC_NEVER,
        CompareOp::Less => D3D12_COMPARISON_FUNC_LESS,
        CompareOp::Equal => D3D12_COMPARISON_FUNC_EQUAL,
        CompareOp::LessEqual => D3D12_COMPARISON_FUNC_LESS_EQUAL,
        CompareOp::Greater => D3D12_COMPARISON_FUNC_GREATER,
        CompareOp::NotEqual => D3D12_COMPARISON_FUNC_NOT_EQUAL,
        CompareOp::GreaterEqual => D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        CompareOp::Always => D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn cull_mode(c: CullMode) -> D3D12_CULL_MODE {
    match c {
        CullMode::None => D3D12_CULL_MODE_NONE,
        CullMode::Front => D3D12_CULL_MODE_FRONT,
        CullMode::Back => D3D12_CULL_MODE_BACK,
    }
}

/// The PSO's topology type and what `IASetPrimitiveTopology` sets.
fn topology(t: Topology) -> (D3D12_PRIMITIVE_TOPOLOGY_TYPE, D3D_PRIMITIVE_TOPOLOGY) {
    match t {
        Topology::TriangleList => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        Topology::TriangleStrip => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        Topology::LineList => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D_PRIMITIVE_TOPOLOGY_LINELIST),
        Topology::LineStrip => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D_PRIMITIVE_TOPOLOGY_LINESTRIP),
        Topology::PointList => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
    }
}

pub(crate) fn index_format(f: IndexFormat) -> DXGI_FORMAT {
    match f {
        IndexFormat::U16 => DXGI_FORMAT_R16_UINT,
        IndexFormat::U32 => DXGI_FORMAT_R32_UINT,
    }
}

impl Graphics {
    fn rtv_handles(&self, logical: &Logical) -> Vec<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let Some(heap) = &self.rtv_heap else { return Vec::new() };
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let inc = unsafe { logical.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize;
        (0..self.rtv.len()).map(|i| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * inc }).collect()
    }

    fn dsv_handle(&self) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.dsv_heap.as_ref().map(|h| unsafe { h.GetCPUDescriptorHandleForHeapStart() })
    }
}

unsafe impl Send for D3d12Compute {}
unsafe impl Sync for D3d12Compute {}

fn as_d3d12(r: &Arc<dyn ResourceImpl>) -> Result<&D3d12Resource> {
    r.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Resource object".into()))
}

/// `count` registers from `base`, at descriptor `offset` of the table (`None`: right after the
/// previous range).
fn range(kind: D3D12_DESCRIPTOR_RANGE_TYPE, base: u32, count: u32, flags: D3D12_DESCRIPTOR_RANGE_FLAGS, offset: Option<u32>) -> D3D12_DESCRIPTOR_RANGE1 {
    D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: base,
        RegisterSpace: 0,
        Flags: flags,
        OffsetInDescriptorsFromTableStart: offset.unwrap_or(D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND),
    }
}

/// A root CBV at `b<register>` (dynamic constant buffers: its address is set per operation).
/// Volatile: other operations of the list may write the buffer while it is set.
fn root_cbv(register: u32, visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: register, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE } },
        ShaderVisibility: visibility,
    }
}

/// A root SRV at `t<register>`: a TLAS a heap pipeline reads from a slot. Its address is set on
/// every operation, as the root CBVs'.
fn root_srv(register: u32, visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: register, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } },
        ShaderVisibility: visibility,
    }
}

/// The DWORDs of a root signature of `params` (at most `MAX_ROOT_DWORDS`): a table costs one,
/// root constants one per value, a root descriptor two.
fn root_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            _ => 2,
        })
        .sum()
}

/// D3D12's root signature size, in DWORDs.
const MAX_ROOT_DWORDS: u32 = 64;

fn table(ranges: &[D3D12_DESCRIPTOR_RANGE1]) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: ranges.len() as u32, pDescriptorRanges: ranges.as_ptr() },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// What a root parameter of a pipeline is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Param {
    /// A descriptor table starting at this descriptor of the resource table.
    Resources(u32),
    /// A descriptor table starting at this sampler of the sampler heap.
    Samplers(u32),
    /// The push constants.
    Push,
    /// A root CBV showing dynamic constant buffer slot `n` (`ComputeDescImpl::dynamic_cbv`).
    RootCbv(u32),
    /// A root SRV showing the TLAS of SRV slot `n` (heap pipelines, `t<n>`).
    RootSrv(u32),
}

/// What a set of stages (`visibility`) reads, by register: one table of resources, one of
/// samplers and the push constants.
struct Segment {
    visibility: D3D12_SHADER_VISIBILITY,
    /// Per class (CBV, SRV, UAV), by register: the slot there (`None`: a register no slot
    /// fills, which the stage does not read).
    resources: [Vec<Option<u32>>; 3],
    samplers: Vec<Option<u32>>,
    /// The register of the push constants.
    push: Option<u32>,
    /// The shader (of the pipeline's) that declares the view kinds; `None`: any of them.
    shader: Option<usize>,
}

/// The segments of a pipeline of `stages` shaders with `visibility`. Without `registers`, one
/// segment for every stage: register `n` is slot `n`, push constants at `b<number of CBVs>`
/// (bindless: `b<bindless>`). With them, one segment per stage, or a single one when every
/// stage reads the same registers.
fn segments(stages: usize, visibility: &[D3D12_SHADER_VISIBILITY], desc: &ComputeDescImpl<'_>, counts: [u32; 3]) -> Result<Vec<Segment>> {
    let push = |register: u32| (desc.push_size > 0).then_some(register);
    let Some(registers) = desc.registers.filter(|_| desc.bindless == 0 && desc.heap.is_none()) else {
        return Ok(vec![Segment {
            visibility: D3D12_SHADER_VISIBILITY_ALL,
            resources: counts.map(|n| (0..n).map(Some).collect()),
            samplers: (0..desc.samplers.len() as u32).map(Some).collect(),
            push: push(counts[0]),
            shader: None,
        }]);
    };
    if registers.len() != stages || visibility.len() != stages {
        return Err(Error::Value(format!("registers for {} stages given for a pipeline of {stages}", registers.len())));
    }
    let by_register = |class: BindingClass, r: &crate::backend::StageRegisters| {
        let mut v: Vec<Option<u32>> = Vec::new();
        for &(c, register, slot) in &r.slots {
            if c == class {
                if v.len() <= register as usize {
                    v.resize(register as usize + 1, None);
                }
                v[register as usize] = Some(slot);
            }
        }
        v
    };
    let mut out: Vec<Segment> = registers
        .iter()
        .zip(visibility)
        .enumerate()
        .map(|(i, (r, v))| Segment {
            visibility: *v,
            resources: [BindingClass::Cbv, BindingClass::Srv, BindingClass::Uav].map(|c| by_register(c, r)),
            samplers: by_register(BindingClass::Sampler, r),
            push: r.push.and_then(push),
            shader: Some(i),
        })
        .collect();
    let same = |a: &Segment, b: &Segment| a.resources == b.resources && a.samplers == b.samplers && a.push == b.push;
    if out.iter().all(|s| same(s, &out[0])) {
        out.truncate(1);
        out[0].visibility = D3D12_SHADER_VISIBILITY_ALL;
        out[0].shader = None;
    }
    Ok(out)
}

/// The root constants parameters of `segments`: one visible to every stage when every stage
/// reading the push constants reads them at the same register and no other stage has a CBV
/// there (root constants cost a DWORD each of the 64 a root signature has), else one per stage.
fn push_constants(segments: &[Segment]) -> Vec<(u32, D3D12_SHADER_VISIBILITY)> {
    let reads: Vec<(u32, D3D12_SHADER_VISIBILITY)> = segments.iter().filter_map(|s| s.push.map(|r| (r, s.visibility))).collect();
    let Some(&(register, _)) = reads.first() else { return reads };
    let shared = reads.iter().all(|(r, _)| *r == register) && segments.iter().all(|s| s.push.is_some() || s.resources[0].len() <= register as usize);
    if reads.len() > 1 && shared { vec![(register, D3D12_SHADER_VISIBILITY_ALL)] } else { reads }
}

/// HLSL lays a constant buffer out by its own rules (every array element, matrix column and
/// nested struct starts a 16-byte row, and no vector crosses one), while the SPIR-V backends
/// read the push constants packed (`-fvk-use-scalar-layout`). So that the same bytes mean
/// the same on D3D12, the root constants are filled word by word from the packed block:
/// `pairs` is `(word of the block, root constant)` and `words` the root constants there are.
#[derive(Debug, Clone, PartialEq)]
struct PushMap {
    pairs: Vec<(u32, u32)>,
    words: u32,
}

impl PushMap {
    /// The root constants for the packed block `push` (zeros where it gives nothing).
    fn place(&self, push: &[u8]) -> Vec<u32> {
        let mut out = vec![0u32; self.words as usize];
        for &(from, to) in &self.pairs {
            if let Some(bytes) = push.get(from as usize * 4..from as usize * 4 + 4) {
                out[to as usize] = u32::from_le_bytes(bytes.try_into().unwrap());
            }
        }
        out
    }
}

/// The map for the shaders `codes` reading the push constants at `b<register>`: `None` when
/// they read every word where the packed block has it (or nothing can be said: libraries,
/// no DXC to reflect with). Shaders that place one root constant differently are refused.
fn push_map(codes: &[&[u8]], register: u32, push_size: u32) -> Result<Option<PushMap>> {
    let mut placed: std::collections::BTreeMap<u32, u32> = Default::default();
    for code in codes {
        #[cfg(feature = "dxc")]
        let words = crate::shaders::dxc::dxil_cbuffer(code, register).ok().flatten().and_then(|block| block.push_words());
        #[cfg(not(feature = "dxc"))]
        let words: Option<Vec<(u32, u32)>> = { let _ = (code, register); None };
        for (from, to) in words.into_iter().flatten().filter(|(from, _)| *from < push_size.div_ceil(4)) {
            if placed.insert(to, from).is_some_and(|other| other != from) {
                return Err(Error::Unsupported("the stages of the pipeline declare push constants with different layouts".into()));
            }
        }
    }
    if placed.iter().all(|(to, from)| to == from) {
        return Ok(None);
    }
    let words = placed.keys().next_back().map_or(0, |last| last + 1).max(push_size.div_ceil(4));
    Ok(Some(PushMap { pairs: placed.into_iter().map(|(to, from)| (from, to)).collect(), words }))
}

/// Root constants of `size` bytes at `b<register>`.
fn root_constants(register: u32, size: u32, visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: register, RegisterSpace: 0, Num32BitValues: size.div_ceil(4) } },
        ShaderVisibility: visibility,
    }
}

/// A null descriptor of `class` at `handle`: for registers nothing is bound to (the shader
/// does not read them).
fn null_view(logical: &Logical, class: BindingClass, handle: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let d = &logical.device;
    unsafe {
        match class {
            BindingClass::Cbv => d.CreateConstantBufferView(Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: 0, SizeInBytes: 0 }), handle),
            BindingClass::Srv => d.CreateShaderResourceView(
                None,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
                }),
                handle,
            ),
            BindingClass::Uav => d.CreateUnorderedAccessView(
                None,
                None,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
                }),
                handle,
            ),
            BindingClass::Sampler => {}
        }
    }
}

/// The geometry stages of a graphics pipeline.
#[derive(Clone, Copy)]
pub enum GraphicsStages<'a> {
    Vertex(&'a ShaderBlob),
    /// Optional amplification shader and mesh shader.
    Mesh(Option<&'a ShaderBlob>, &'a ShaderBlob),
    /// Vertex, hull and domain shaders.
    Tessellated(&'a ShaderBlob, &'a ShaderBlob, &'a ShaderBlob),
}

/// A pipeline state stream: subobjects (type, then the value at its natural alignment), each
/// starting at a pointer aligned offset (the layout of `CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT`).
#[derive(Default)]
struct PipelineStream(Vec<u8>);

impl PipelineStream {
    fn pad(&mut self, align: usize) {
        while self.0.len() % align != 0 {
            self.0.push(0);
        }
    }

    fn push<T: Copy>(&mut self, ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, value: &T) {
        self.pad(std::mem::size_of::<usize>());
        self.0.extend_from_slice(&ty.0.to_ne_bytes());
        self.pad(std::mem::align_of::<T>());
        // SAFETY: plain old data D3D12 structs (and a raw interface pointer).
        self.0.extend_from_slice(unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) });
        self.pad(std::mem::size_of::<usize>());
    }

    /// The stream in pointer aligned storage.
    fn words(&self) -> Vec<u64> {
        let mut words = vec![0u64; self.0.len().div_ceil(8)];
        // SAFETY: `words` holds at least `self.0.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(self.0.as_ptr(), words.as_mut_ptr() as *mut u8, self.0.len()) };
        words
    }
}

impl D3d12Compute {
    pub fn new(logical: Arc<Logical>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        let flags_logical = logical.clone();
        Self::build(logical, &[shader], &[D3D12_SHADER_VISIBILITY_ALL], desc, None, |d, root_signature, root_bytes| {
            // Ray queries honour the opacity micromaps of the BLASes they meet (as on Vulkan).
            let pipeline = flags_logical.with_ray_query_omm_flag(super::OmmFlagFor::PipelineState, |omm| {
                let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: unsafe { std::mem::transmute_copy(root_signature) },
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.code.as_ptr() as *const _, BytecodeLength: shader.code.len() },
                    NodeMask: 0,
                    CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
                    Flags: if omm { super::raytracing::PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS } else { D3D12_PIPELINE_STATE_FLAG_NONE },
                };
                let pipeline = flags_logical.pipeline_state(
                    |k| {
                        k.str("compute").bytes(root_bytes).bytes(&shader.code).u32(pso_desc.Flags.0 as u32);
                    },
                    |library, name| unsafe { library.LoadComputePipeline::<_, ID3D12PipelineState>(name, &pso_desc) },
                    || unsafe { d.CreateComputePipelineState::<ID3D12PipelineState>(&pso_desc) },
                );
                let _: ManuallyDrop<Option<ID3D12RootSignature>> = pso_desc.pRootSignature;
                pipeline
            });
            pipeline.map(Pipeline::State).map_err(|e| Error::Value(format!("Unable to create Compute Pipeline State: {e}")))
        })
    }

    /// A graphics pipeline: VS (or optional AS + MS) and PS, no vertex input, with the raster
    /// state of `desc.state`. Baked targets (`desc.rtv`/`desc.dsv`) are optional: a pipeline
    /// with formats only draws in render passes.
    pub fn new_graphics(logical: Arc<Logical>, stages: GraphicsStages<'_>, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let state = desc.state;
        let rtv: Vec<&D3d12Resource> = desc.rtv.iter().map(as_d3d12).collect::<Result<_>>()?;
        let dsv: Option<&D3d12Resource> = desc.dsv.map(as_d3d12).transpose()?;
        let d = &logical.device;
        let name = |f: crate::Format| f.name().map_or_else(|| format!("{f:?}"), str::to_string);
        let dxgi = |f: crate::Format| super::dxgi_format(f).ok_or_else(|| Error::Value(format!("{} cannot be a render target", name(f))));
        let rtv_formats: Vec<DXGI_FORMAT> = state.rtv_formats.iter().map(|f| dxgi(*f)).collect::<Result<_>>()?;
        let default_blend = BlendState::default();
        for (i, (f, format)) in state.rtv_formats.iter().zip(&rtv_formats).enumerate() {
            let f = name(*f);
            let support = super::resource::format_support1(&logical, *format);
            if support & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 == 0 {
                return Err(Error::Value(format!("{f} cannot be a render target")));
            }
            if !state.blend.get(i).unwrap_or(&default_blend).is_disabled() && support & D3D12_FORMAT_SUPPORT1_BLENDABLE.0 == 0 {
                return Err(Error::Value(format!("{f} render targets cannot blend")));
            }
        }
        // Depth textures are typeless; their targets use the DSV format of their depth format.
        let dsv_format = match state.dsv_format {
            Some(f) => super::dsv_format(f).ok_or_else(|| Error::Value(format!("{} cannot be a depth target", name(f))))?,
            None => DXGI_FORMAT_UNKNOWN,
        };
        let has_depth = state.dsv_format.is_some();
        let (width, height) = rtv.first().copied().or(dsv).and_then(|t| t.info().texture).map_or((0, 0), |t| (t.width, t.height));
        let rtv_heap = if rtv.is_empty() {
            None
        } else {
            let heap: ID3D12DescriptorHeap = unsafe {
                d.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: rtv.len() as u32, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 })
            }
            .map_err(hr("Unable to create Heap Descriptor for RTV"))?;
            Some(heap)
        };
        let dsv_heap = if dsv.is_none() {
            None
        } else {
            let heap: ID3D12DescriptorHeap = unsafe {
                d.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 })
            }
            .map_err(hr("Unable to create Heap Descriptor for DSV"))?;
            Some(heap)
        };
        let (topology_type, ia_topology) = match state.patch_control_points {
            0 => topology(state.topology),
            // D3D_PRIMITIVE_TOPOLOGY_n_CONTROL_POINT_PATCHLIST is 32 + n.
            n => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH, D3D_PRIMITIVE_TOPOLOGY(32 + n as i32)),
        };
        let graphics = Graphics {
            rtv_heap,
            dsv_heap,
            rtv: rtv.iter().map(|r| r.resource.clone()).collect(),
            _dsv: dsv.map(|r| r.resource.clone()),
            stencil: state.dsv_format.is_some_and(|f| f.has_stencil()),
            width,
            height,
            topology: ia_topology,
            strides: (state.vertex.len(), std::array::from_fn(|i| state.vertex.get(i).map_or(0, |s| s.stride))),
        };
        // Baked targets: the view's first mip over all of its slices (a whole array texture is
        // cleared on every slice), in the view's format.
        for (r, handle) in rtv.iter().zip(graphics.rtv_handles(&logical)) {
            if r.texture_format().is_some_and(|f| f.is_depth()) {
                return Err(Error::Value("depth textures cannot be render targets".into()));
            }
            let view = r.texture_rtv_desc(false).ok_or_else(|| Error::Value("render targets are textures".into()))?;
            unsafe { d.CreateRenderTargetView(&r.resource, Some(&view), handle) };
        }
        if let (Some(r), Some(handle)) = (dsv, graphics.dsv_handle()) {
            let view = r.texture_dsv_desc(false).ok_or_else(|| Error::Value("depth targets are depth textures".into()))?;
            unsafe { d.CreateDepthStencilView(&r.resource, Some(&view), handle) };
        }
        let wireframe = desc.wireframe;
        let ccw = desc.ccw;
        let shaders: Vec<&ShaderBlob> = match stages {
            GraphicsStages::Vertex(vs) => vec![vs, ps],
            GraphicsStages::Tessellated(vs, hull, domain) => vec![vs, hull, domain, ps],
            GraphicsStages::Mesh(amplification, ms) => amplification.into_iter().chain([ms, ps]).collect(),
        };
        let visibility: Vec<D3D12_SHADER_VISIBILITY> = match stages {
            GraphicsStages::Vertex(_) => vec![D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL],
            GraphicsStages::Tessellated(..) => vec![D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_HULL, D3D12_SHADER_VISIBILITY_DOMAIN, D3D12_SHADER_VISIBILITY_PIXEL],
            GraphicsStages::Mesh(amplification, _) => {
                amplification.map(|_| D3D12_SHADER_VISIBILITY_AMPLIFICATION).into_iter().chain([D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL]).collect()
            }
        };
        let mut blend = D3D12_BLEND_DESC { AlphaToCoverageEnable: state.alpha_to_coverage.into(), IndependentBlendEnable: true.into(), RenderTarget: [Self::blend_target(&default_blend); 8] };
        for (target, b) in blend.RenderTarget.iter_mut().zip(&state.blend) {
            *target = Self::blend_target(b);
        }
        let bias = state.depth.bias;
        let rasterizer = D3D12_RASTERIZER_DESC {
            FillMode: if wireframe { D3D12_FILL_MODE_WIREFRAME } else { D3D12_FILL_MODE_SOLID },
            CullMode: cull_mode(state.cull),
            FrontCounterClockwise: ccw.into(),
            DepthBias: bias.constant,
            DepthBiasClamp: bias.clamp,
            SlopeScaledDepthBias: bias.slope,
            DepthClipEnable: (!state.depth_clamp).into(),
            MultisampleEnable: (state.samples > 1).into(),
            AntialiasedLineEnable: false.into(),
            ForcedSampleCount: 0,
            ConservativeRaster: if state.conservative { D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON } else { D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF },
        };
        let stencil_op = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        let depth_stencil = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: has_depth.into(),
            DepthWriteMask: if has_depth && state.depth.write { D3D12_DEPTH_WRITE_MASK_ALL } else { D3D12_DEPTH_WRITE_MASK_ZERO },
            DepthFunc: compare_op(state.depth.compare),
            StencilEnable: false.into(),
            StencilReadMask: 0xff,
            StencilWriteMask: 0xff,
            FrontFace: stencil_op,
            BackFace: stencil_op,
        };
        // The depth bounds test exists only in the second depth-stencil description, which only
        // pipeline state streams take.
        let depth_bounds = state.depth_bounds;
        let depth_stencil1 = D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: depth_stencil.DepthEnable,
            DepthWriteMask: depth_stencil.DepthWriteMask,
            DepthFunc: depth_stencil.DepthFunc,
            StencilEnable: depth_stencil.StencilEnable,
            StencilReadMask: depth_stencil.StencilReadMask,
            StencilWriteMask: depth_stencil.StencilWriteMask,
            FrontFace: depth_stencil.FrontFace,
            BackFace: depth_stencil.BackFace,
            DepthBoundsTestEnable: depth_bounds.into(),
        };
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[..rtv_formats.len()].copy_from_slice(&rtv_formats);
        let target_count = rtv_formats.len() as u32;
        let samples = state.samples.max(1);
        let views = state.views;
        // What the pipeline library names a graphics pipeline by, besides its shaders and root
        // signature: everything the state structs above were made from.
        let state_name = format!("{state:?} {:?} {} {}", rtv_formats.iter().map(|f| f.0).collect::<Vec<_>>(), dsv_format.0, topology_type.0);
        let library_logical = logical.clone();
        let vertex = &state.vertex;
        Self::build(logical.clone(), &shaders, &visibility, &desc.bindings, Some(graphics), move |d, root_signature, root_bytes| {
            let bytecode = |b: &ShaderBlob| D3D12_SHADER_BYTECODE { pShaderBytecode: b.code.as_ptr() as *const _, BytecodeLength: b.code.len() };
            let tessellation = match stages {
                GraphicsStages::Tessellated(_, hull, domain) => Some((hull, domain)),
                _ => None,
            };
            let vs = match stages {
                GraphicsStages::Vertex(vs) | GraphicsStages::Tessellated(vs, ..) => vs,
                GraphicsStages::Mesh(amplification, ms) => {
                    // Mesh pipelines exist only as pipeline state streams (ID3D12Device2). The
                    // core keeps them on TriangleList (the mesh shader decides what it emits).
                    let device2: ID3D12Device2 = d.cast().map_err(|_| Error::Unsupported("mesh shaders (ID3D12Device2)".into()))?;
                    let mut stream = PipelineStream::default();
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &root_signature.as_raw());
                    if let Some(a) = amplification {
                        stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, &bytecode(a));
                    }
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &bytecode(ms));
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &bytecode(ps));
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend);
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &rasterizer);
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, &depth_stencil1);
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &D3D12_RT_FORMAT_ARRAY { RTFormats: formats, NumRenderTargets: target_count });
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &dsv_format);
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, &DXGI_SAMPLE_DESC { Count: samples, Quality: 0 });
                    let words = stream.words();
                    let stream_desc =
                        D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: stream.0.len(), pPipelineStateSubobjectStream: words.as_ptr() as *mut _ };
                    let pipeline = library_logical.pipeline_state(
                        |k| {
                            k.str("mesh").bytes(root_bytes).bytes(amplification.map_or(&[][..], |a| &a.code)).bytes(&ms.code).bytes(&ps.code).str(&state_name);
                        },
                        |library, name| unsafe { library.LoadPipeline::<_, ID3D12PipelineState>(name, &stream_desc) },
                        || unsafe { device2.CreatePipelineState::<ID3D12PipelineState>(&stream_desc) },
                    );
                    return pipeline.map(Pipeline::State).map_err(|e| Error::Value(format!("Unable to create Mesh Pipeline State: {e}")));
                }
            };
            // The names live as long as the elements that point at them.
            let (elements, _names) = input_layout(vertex, vs)?;
            let input_layout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: if elements.is_empty() { std::ptr::null() } else { elements.as_ptr() }, NumElements: elements.len() as u32 };
            if views > 1 || depth_bounds {
                // View instancing exists only in pipeline state streams: view `i` goes to slice
                // `i` of the targets, through the one viewport.
                let device2: ID3D12Device2 = d.cast().map_err(|_| Error::Unsupported("view instancing (ID3D12Device2)".into()))?;
                let locations: Vec<D3D12_VIEW_INSTANCE_LOCATION> = (0..views).map(|i| D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 0, RenderTargetArrayIndex: i }).collect();
                let mut stream = PipelineStream::default();
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &root_signature.as_raw());
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &bytecode(vs));
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &input_layout);
                if let Some((hull, domain)) = tessellation {
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &bytecode(hull));
                    stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, &bytecode(domain));
                }
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &bytecode(ps));
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend);
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &rasterizer);
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, &depth_stencil1);
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &topology_type);
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &D3D12_RT_FORMAT_ARRAY { RTFormats: formats, NumRenderTargets: target_count });
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &dsv_format);
                stream.push(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, &DXGI_SAMPLE_DESC { Count: samples, Quality: 0 });
                if views > 1 {
                    stream.push(
                        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
                        &D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: views, pViewInstanceLocations: locations.as_ptr(), Flags: D3D12_VIEW_INSTANCING_FLAG_NONE },
                    );
                }
                let words = stream.words();
                let stream_desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: stream.0.len(), pPipelineStateSubobjectStream: words.as_ptr() as *mut _ };
                let pipeline = library_logical.pipeline_state(
                    |k| {
                        k.str("views").bytes(root_bytes).bytes(&vs.code).bytes(tessellation.map_or(&[][..], |(h, _)| &h.code)).bytes(tessellation.map_or(&[][..], |(_, d)| &d.code)).bytes(&ps.code).str(&state_name);
                    },
                    |library, name| unsafe { library.LoadPipeline::<_, ID3D12PipelineState>(name, &stream_desc) },
                    || unsafe { device2.CreatePipelineState::<ID3D12PipelineState>(&stream_desc) },
                );
                return pipeline.map(Pipeline::State).map_err(|e| Error::Value(format!("Unable to create Multiview Pipeline State: {e}")));
            }
            let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(root_signature) },
                VS: bytecode(vs),
                HS: tessellation.map(|(hull, _)| bytecode(hull)).unwrap_or_default(),
                DS: tessellation.map(|(_, domain)| bytecode(domain)).unwrap_or_default(),
                PS: bytecode(ps),
                InputLayout: input_layout,
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: rasterizer,
                DepthStencilState: depth_stencil,
                PrimitiveTopologyType: topology_type,
                NumRenderTargets: target_count,
                RTVFormats: formats,
                DSVFormat: dsv_format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
                ..Default::default()
            };
            let pipeline = library_logical.pipeline_state(
                |k| {
                    k.str("graphics").bytes(root_bytes).bytes(&vs.code).bytes(tessellation.map_or(&[][..], |(h, _)| &h.code)).bytes(tessellation.map_or(&[][..], |(_, d)| &d.code)).bytes(&ps.code).str(&state_name);
                },
                |library, name| unsafe { library.LoadGraphicsPipeline::<_, ID3D12PipelineState>(name, &pso_desc) },
                || unsafe { d.CreateGraphicsPipelineState::<ID3D12PipelineState>(&pso_desc) },
            );
            let _: ManuallyDrop<Option<ID3D12RootSignature>> = pso_desc.pRootSignature;
            pipeline.map(Pipeline::State).map_err(|e| Error::Value(format!("Unable to create Graphics Pipeline State: {e}")))
        })
    }

    fn blend_target(b: &BlendState) -> D3D12_RENDER_TARGET_BLEND_DESC {
        D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: (!b.is_disabled()).into(),
            LogicOpEnable: false.into(),
            SrcBlend: blend_factor(b.color.src, false),
            DestBlend: blend_factor(b.color.dst, false),
            BlendOp: blend_op(b.color.op),
            SrcBlendAlpha: blend_factor(b.alpha.src, true),
            DestBlendAlpha: blend_factor(b.alpha.dst, true),
            BlendOpAlpha: blend_op(b.alpha.op),
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: b.write_mask.0,
        }
    }

    /// A ray tracing pipeline (DXR state object) from a DXIL library.
    pub fn new_raytracing(logical: Arc<Logical>, library: &ShaderBlob, desc: &RayTracerDescImpl<'_>) -> Result<Self> {
        // Names the library does not export are refused here: the debug layer reports asking the
        // state object for them, and that report reaches every Device of the adapter (D3D12 has
        // one device per adapter in a process).
        if let Some(exports) = dxil_library_functions(&library.code) {
            let groups = desc.hit_groups.iter().flat_map(|g| [g.closest_hit, g.any_hit, g.intersection]).flatten();
            let wanted = std::iter::once(desc.raygen).chain(desc.miss.iter().copied()).chain(desc.callable.iter().copied()).chain(groups);
            for name in wanted {
                if !exports.iter().any(|e| e == name) {
                    return Err(Error::Value(format!("shader '{name}' not found in the library")));
                }
            }
        }
        let device5 = super::raytracing::device5(&logical)?;
        let omm = logical.opacity_micromap;
        let table_logical = logical.clone();
        Self::build(logical, &[library], &[D3D12_SHADER_VISIBILITY_ALL], &desc.bindings, None, move |_, root_signature, _| {
            let names: Vec<String> = (0..desc.hit_groups.len()).map(|i| format!("compushady_hit_group_{i}")).collect();
            let wide_names: Vec<Vec<u16>> = names.iter().map(|n| wide(n)).collect();
            let imports: Vec<[Option<Vec<u16>>; 3]> =
                desc.hit_groups.iter().map(|g| [g.closest_hit.map(wide), g.any_hit.map(wide), g.intersection.map(wide)]).collect();
            let pcwstr = |w: &Option<Vec<u16>>| w.as_ref().map_or(windows::core::PCWSTR::null(), |w| windows::core::PCWSTR(w.as_ptr()));
            let hit_descs: Vec<D3D12_HIT_GROUP_DESC> = imports
                .iter()
                .zip(&wide_names)
                .map(|(i, name)| D3D12_HIT_GROUP_DESC {
                    HitGroupExport: windows::core::PCWSTR(name.as_ptr()),
                    Type: if i[2].is_some() { D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE } else { D3D12_HIT_GROUP_TYPE_TRIANGLES },
                    ClosestHitShaderImport: pcwstr(&i[0]),
                    AnyHitShaderImport: pcwstr(&i[1]),
                    IntersectionShaderImport: pcwstr(&i[2]),
                })
                .collect();
            let dxil = D3D12_DXIL_LIBRARY_DESC {
                DXILLibrary: D3D12_SHADER_BYTECODE { pShaderBytecode: library.code.as_ptr() as *const _, BytecodeLength: library.code.len() },
                NumExports: 0,
                pExports: std::ptr::null_mut(),
            };
            let global = D3D12_GLOBAL_ROOT_SIGNATURE { pGlobalRootSignature: unsafe { std::mem::transmute_copy(root_signature) } };
            let shader_config = D3D12_RAYTRACING_SHADER_CONFIG { MaxPayloadSizeInBytes: desc.max_payload_size, MaxAttributeSizeInBytes: desc.max_attribute_size };
            // Traversal honours the opacity micromaps of the BLASes it meets, as on Vulkan: TraceRay
            // by the pipeline flag, ray queries by the state object's (`with_ray_query_omm_flag`).
            let pipeline_config = D3D12_RAYTRACING_PIPELINE_CONFIG1 {
                MaxTraceRecursionDepth: desc.max_recursion,
                Flags: if omm { super::raytracing::PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS } else { D3D12_RAYTRACING_PIPELINE_FLAGS(0) },
            };
            let object_config = D3D12_STATE_OBJECT_CONFIG { Flags: super::raytracing::STATE_OBJECT_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS };
            let sub = |t, p: *const std::ffi::c_void| D3D12_STATE_SUBOBJECT { Type: t, pDesc: p };
            let state = table_logical.with_ray_query_omm_flag(super::OmmFlagFor::StateObject, |query_flag| {
                let mut subobjects = vec![
                    sub(D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &dxil as *const _ as *const _),
                    sub(D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global as *const _ as *const _),
                    sub(D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader_config as *const _ as *const _),
                ];
                if omm {
                    subobjects.push(sub(D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1, &pipeline_config as *const _ as *const _));
                } else {
                    // Without micromaps, the original subobject (CONFIG1 begins with its one field).
                    subobjects.push(sub(D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipeline_config as *const _ as *const _));
                }
                if query_flag {
                    subobjects.push(sub(D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &object_config as *const _ as *const _));
                }
                subobjects.extend(hit_descs.iter().map(|h| sub(D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, h as *const _ as *const _)));
                let state_desc = D3D12_STATE_OBJECT_DESC {
                    Type: D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
                    NumSubobjects: subobjects.len() as u32,
                    pSubobjects: subobjects.as_ptr(),
                };
                unsafe { device5.CreateStateObject::<ID3D12StateObject>(&state_desc) }
            });
            let _: ManuallyDrop<Option<ID3D12RootSignature>> = global.pGlobalRootSignature;
            let state = state.map_err(|e| Error::Value(format!("Unable to create Ray Tracing State Object: {e}")))?;

            // Shader table: raygen | miss... | hit groups...
            let properties: ID3D12StateObjectProperties = state.cast().map_err(|e| Error::Backend(format!("ID3D12StateObjectProperties: {e}")))?;
            let identifier = |name: &str| -> Result<*const u8> {
                let w = wide(name);
                let id = unsafe { properties.GetShaderIdentifier(windows::core::PCWSTR(w.as_ptr())) };
                if id.is_null() {
                    return Err(Error::Value(format!("shader '{name}' not found in the library")));
                }
                Ok(id as *const u8)
            };
            let miss_offset = TABLE_ALIGNMENT;
            let miss_size = RECORD * desc.miss.len() as u64;
            let hit_offset = (miss_offset + miss_size).next_multiple_of(TABLE_ALIGNMENT);
            let hit_size = RECORD * desc.hit_groups.len() as u64;
            let callable_offset = (hit_offset + hit_size).next_multiple_of(TABLE_ALIGNMENT);
            let callable_size = RECORD * desc.callable.len() as u64;
            let mut records: Vec<(u64, *const u8)> = vec![(0, identifier(desc.raygen)?)];
            for (i, m) in desc.miss.iter().enumerate() {
                records.push((miss_offset + RECORD * i as u64, identifier(m)?));
            }
            for (i, n) in names.iter().enumerate() {
                records.push((hit_offset + RECORD * i as u64, identifier(n)?));
            }
            for (i, c) in desc.callable.iter().enumerate() {
                records.push((callable_offset + RECORD * i as u64, identifier(c)?));
            }
            // After the tables, the dispatch_rays_indirect template (spec 2026-12-02 §4.1): fixed
            // for the table's lifetime, so each indirect dispatch copies its first 88 bytes.
            let template = (callable_offset + callable_size).next_multiple_of(TABLE_ALIGNMENT);
            let table = super::raytracing::buffer(&table_logical, template + RAYS_TEMPLATE_BYTES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let desc = rays_desc(unsafe { table.GetGPUVirtualAddress() }, (miss_offset, miss_size), (hit_offset, hit_size), (callable_offset, callable_size), [0, 0, 0]);
            unsafe {
                let mut mapped = std::ptr::null_mut();
                table.Map(0, None, Some(&mut mapped)).map_err(hr("Unable to map the shader table"))?;
                for (offset, id) in records {
                    std::ptr::copy_nonoverlapping(id, (mapped as *mut u8).add(offset as usize), RECORD as usize);
                }
                std::ptr::copy_nonoverlapping(&desc as *const D3D12_DISPATCH_RAYS_DESC as *const u8, (mapped as *mut u8).add(template as usize), RAYS_DESC_BYTES as usize);
                table.Unmap(0, None);
            }
            Ok(Pipeline::RayTracing { state, table, miss: (miss_offset, miss_size), hit: (hit_offset, hit_size), callable: (callable_offset, callable_size), template })
        })
    }

    fn build(
        logical: Arc<Logical>,
        shaders: &[&ShaderBlob],
        visibility: &[D3D12_SHADER_VISIBILITY],
        desc: &ComputeDescImpl<'_>,
        graphics: Option<Graphics>,
        pipeline: impl FnOnce(&ID3D12Device, &ID3D12RootSignature, &[u8]) -> Result<Pipeline>,
    ) -> Result<Self> {
        for shader in shaders {
            if shader.binary_type != ShaderBinaryType::Dxil && shader.binary_type != ShaderBinaryType::Dxbc {
                return Err(Error::Value(format!("the d3d12 backend expects DXIL/DXBC shaders, got {:?}", shader.binary_type)));
            }
        }
        let global_heaps = match desc.heap {
            Some(h) => {
                let h = h.as_any().downcast_ref::<super::heap::D3d12DescriptorHeap>().ok_or_else(|| Error::Value("Expected a d3d12 DescriptorHeap".into()))?;
                Some([h.resources.clone(), h.samplers.clone()])
            }
            None => None,
        };
        if desc.bindless > 0 && !logical.bindless {
            return Err(Error::Value("Bindless Compute pipeline is not supported".into()));
        }
        let cbv: Vec<Option<&D3d12Resource>> = desc.cbv.iter().map(|r| r.as_ref().map(as_d3d12).transpose()).collect::<Result<_>>()?;
        for r in desc.srv.iter().flatten() {
            if r.as_any().downcast_ref::<D3d12AccelerationStructure>().is_none() {
                as_d3d12(r)?;
            }
        }
        let uav: Vec<Option<&D3d12Resource>> = desc.uav.iter().map(|r| r.as_ref().map(as_d3d12).transpose()).collect::<Result<_>>()?;
        for r in cbv.iter().flatten() {
            if !r.is_buffer() {
                return Err(Error::Value("CBVs must be Buffers".into()));
            }
        }
        let samplers: Vec<Option<&D3d12Sampler>> = desc
            .samplers
            .iter()
            .map(|s| s.as_ref().map(|s| s.as_any().downcast_ref::<D3d12Sampler>().ok_or_else(|| Error::Value("Expected a d3d12 Sampler object".into()))).transpose())
            .collect::<Result<_>>()?;

        // A heap pipeline has no resource table: its SRV slots (TLASes only, the core checked)
        // are root SRVs.
        let counts = if desc.bindless > 0 {
            [desc.bindless; 3]
        } else if global_heaps.is_some() {
            [0; 3]
        } else {
            [cbv.len() as u32, desc.srv.len() as u32, uav.len() as u32]
        };
        let root_srv_slots: Vec<u32> = if global_heaps.is_some() { desc.srv.iter().enumerate().filter(|(_, r)| r.is_some()).map(|(i, _)| i as u32).collect() } else { Vec::new() };
        let segments = segments(shaders.len(), visibility, desc, counts)?;
        let volatile = if desc.bindless > 0 { D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE } else { D3D12_DESCRIPTOR_RANGE_FLAG_NONE };
        let shader_bindings: Vec<_> = shaders.iter().map(|s| dxil_bindings(&s.code)).collect();
        // Dynamic constant buffers (CBV slots `0..dynamic`) are root CBVs, set per operation
        // with the operation's offsets (spec 2026-11-28-bindless-gaps §4.2). Their descriptors
        // stay in the resource table, where no range shows them: a bindless shader still finds
        // every slot at its index (reading it at offset 0).
        let dynamic = desc.dynamic_cbv.len() as u32;
        if dynamic > 0 && global_heaps.is_some() {
            return Err(Error::Unsupported("dynamic constant buffers on heap pipelines".into()));
        }
        // The descriptor tables of every segment, laid out one after the other in one resource
        // table and one sampler heap, and the root parameters reading them.
        let mut positions: Vec<(BindingClass, Option<u32>)> = Vec::new();
        let mut declared = Vec::new();
        let mut sampler_positions: Vec<Option<u32>> = Vec::new();
        let mut tables: Vec<(Vec<D3D12_DESCRIPTOR_RANGE1>, D3D12_SHADER_VISIBILITY, Param)> = Vec::new();
        // (register, visibility, dynamic slot) of each root CBV.
        let mut root_cbvs: Vec<(u32, D3D12_SHADER_VISIBILITY, u32)> = Vec::new();
        for segment in &segments {
            let first = positions.len() as u32;
            let mut ranges = Vec::new();
            for (c, (class, kind)) in [(BindingClass::Cbv, D3D12_DESCRIPTOR_RANGE_TYPE_CBV), (BindingClass::Srv, D3D12_DESCRIPTOR_RANGE_TYPE_SRV), (BindingClass::Uav, D3D12_DESCRIPTOR_RANGE_TYPE_UAV)]
                .into_iter()
                .enumerate()
            {
                let registers = &segment.resources[c];
                // The push constants' register (a CBV register too) has no descriptor: the
                // root constants hold it.
                let skip = if class == BindingClass::Cbv { segment.push } else { None };
                let rooted = |register: u32| class == BindingClass::Cbv && registers[register as usize].is_some_and(|slot| slot < dynamic);
                // One range per run of registers with a descriptor and no root CBV.
                let mut run: Option<(u32, u32)> = None;
                let close = |run: &mut Option<(u32, u32)>, ranges: &mut Vec<D3D12_DESCRIPTOR_RANGE1>, end: u32| {
                    if let Some((start, offset)) = run.take() {
                        ranges.push(range(kind, start, end - start, volatile, Some(offset)));
                    }
                };
                for register in 0..registers.len() as u32 {
                    if Some(register) == skip {
                        close(&mut run, &mut ranges, register);
                        continue;
                    }
                    let position = positions.len() as u32;
                    positions.push((class, registers[register as usize]));
                    // The view kind the stage declares at that register (bindless: none).
                    let kinds = segment.shader.map_or(&shader_bindings[..], |i| &shader_bindings[i..=i]);
                    declared.push((desc.bindless == 0).then(|| kinds.iter().flatten().find(|(c, lo, hi, _)| *c == class && register >= *lo && register <= *hi).map(|d| d.3)).flatten());
                    if rooted(register) {
                        close(&mut run, &mut ranges, register);
                        root_cbvs.push((register, segment.visibility, registers[register as usize].unwrap()));
                    } else if run.is_none() {
                        run = Some((register, position - first));
                    }
                }
                close(&mut run, &mut ranges, registers.len() as u32);
            }
            if !ranges.is_empty() {
                tables.push((ranges, segment.visibility, Param::Resources(first)));
            }
            if !segment.samplers.is_empty() {
                let first = sampler_positions.len() as u32;
                sampler_positions.extend(&segment.samplers);
                tables.push((vec![range(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 0, segment.samplers.len() as u32, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, None)], segment.visibility, Param::Samplers(first)));
            }
        }
        let mut params = Vec::new();
        let mut param_kinds = Vec::new();
        for (ranges, visibility, kind) in &tables {
            params.push(D3D12_ROOT_PARAMETER1 { ShaderVisibility: *visibility, ..table(ranges) });
            param_kinds.push(*kind);
        }
        let mut push_maps = Vec::new();
        for (register, visibility) in push_constants(&segments) {
            // The shaders that see the parameter: all of them, or the one of its stage.
            let codes: Vec<&[u8]> = segments
                .iter()
                .filter(|s| s.push == Some(register) && (visibility == D3D12_SHADER_VISIBILITY_ALL || s.visibility == visibility))
                .flat_map(|s| match s.shader {
                    Some(i) => vec![shaders[i].code.as_slice()],
                    None => shaders.iter().map(|b| b.code.as_slice()).collect(),
                })
                .collect();
            let map = push_map(&codes, register, desc.push_size)?;
            params.push(root_constants(register, map.as_ref().map_or(desc.push_size, |m| m.words * 4), visibility));
            param_kinds.push(Param::Push);
            push_maps.push(map);
        }
        for &(register, visibility, slot) in &root_cbvs {
            params.push(root_cbv(register, visibility));
            param_kinds.push(Param::RootCbv(slot));
        }
        for &slot in &root_srv_slots {
            params.push(root_srv(slot, D3D12_SHADER_VISIBILITY_ALL));
            param_kinds.push(Param::RootSrv(slot));
        }
        let dwords = root_dwords(&params);
        if dwords > MAX_ROOT_DWORDS {
            return Err(Error::Unsupported(format!(
                "root signature too large: {dwords} DWORDs (at most {MAX_ROOT_DWORDS}; tables cost 1, push constants 1 per 4 bytes per stage that reads them, dynamic constant buffers 2 each)"
            )));
        }
        let heap_flags = if global_heaps.is_some() {
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
        } else if desc.bindless > 0 {
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        } else {
            D3D12_ROOT_SIGNATURE_FLAG_NONE
        };
        let input_flags = if graphics.as_ref().is_some_and(|g| g.strides.0 > 0) { D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT } else { D3D12_ROOT_SIGNATURE_FLAG_NONE };
        let root_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: heap_flags | input_flags,
                },
            },
        };
        let d = &logical.device;
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        unsafe { D3D12SerializeVersionedRootSignature(&root_desc, &mut blob, Some(&mut error)) }.map_err(|e| {
            let detail = error
                .map(|b| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())).into_owned() })
                .unwrap_or_default();
            Error::Backend(format!("Unable to serialize Versioned Root Signature: {e} {detail}"))
        })?;
        let blob = blob.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) };
        let root_signature: ID3D12RootSignature = unsafe { d.CreateRootSignature(0, bytes) }.map_err(hr("Unable to create Root Signature"))?;

        let total = positions.len() as u32;
        let staging = if total > 0 { Some(resource_heap(&logical, total, D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?) } else { None };
        // On an application DescriptorHeap the first version uses that heap: a page only once
        // a bind needs one.
        let first_page = if total > 0 && global_heaps.is_none() { Some(Arc::new(TablePage::new(&logical, total, 1)?)) } else { None };
        let samplers_heap: Option<ID3D12DescriptorHeap> = if !sampler_positions.is_empty() {
            let heap: ID3D12DescriptorHeap = unsafe {
                d.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: sampler_positions.len() as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .map_err(hr("Unable to create Sampler Descriptor Heap"))?;
            let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
            // A register no sampler fills (nothing reads it) gets a default sampler.
            let fallback = D3d12Sampler::new(&crate::SamplerDesc::default());
            for (i, slot) in sampler_positions.iter().enumerate() {
                let s = slot.and_then(|s| samplers.get(s as usize).copied().flatten()).unwrap_or(&fallback);
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + i * logical.sampler_increment as usize };
                unsafe { d.CreateSampler(&s.desc, handle) };
            }
            Some(heap)
        } else {
            None
        };

        // With the serialized root signature: what names the pipeline in the pipeline library.
        let pipeline = pipeline(d, &root_signature, bytes)?;

        let version = match global_heaps {
            Some([resources, samplers]) => {
                let (resources, samplers) = (Some(resources), Some(samplers));
                D3d12BindingVersion {
                    logical: logical.clone(),
                    starts: heap_starts(&resources, 0, &samplers),
                    resources,
                    table: None,
                    offset: 0,
                    samplers,
                    global: true,
                    root_cbvs: Vec::new(),
                    root_srvs: (0..desc.srv.len()).map(|_| AtomicU64::new(0)).collect(),
                    last_use: Stamps::default(),
                }
            }
            None => {
                let table = first_page.as_ref().map(|page| (page.clone(), page.take().unwrap()));
                let resources = table.as_ref().map(|(page, _)| page.heap().clone());
                let offset = table.as_ref().map_or(0, |(page, slot)| page.offset(*slot));
                D3d12BindingVersion {
                    logical: logical.clone(),
                    starts: heap_starts(&resources, offset, &samplers_heap),
                    resources,
                    offset,
                    table,
                    samplers: samplers_heap,
                    global: false,
                    root_cbvs: (0..dynamic).map(|_| AtomicU64::new(0)).collect(),
                    root_srvs: Vec::new(),
                    last_use: Stamps::default(),
                }
            }
        };
        let compute = Self {
            logical: logical.clone(),
            root_signature,
            pipeline,
            staging,
            bindings: Mutex::new(Arc::new(version)),
            table_heaps: AtomicU64::new(first_page.is_some() as u64),
            pages_released: AtomicU64::new(0),
            swept: Mutex::new([0; QUEUES]),
            pages: Mutex::new(first_page.into_iter().filter(|_| desc.bindless == 0).collect()),
            params: param_kinds,
            push_size: desc.push_size,
            push_maps,
            bindless: desc.bindless,
            counts,
            positions,
            declared,
            graphics,
        };
        // Null descriptors first: registers no slot fills, and holes.
        for (i, (class, _)) in compute.positions.iter().enumerate() {
            compute.write_slot(i as u32, |handle| {
                null_view(&compute.logical, *class, handle);
                Ok(())
            })?;
        }
        for (i, r) in cbv.iter().enumerate() {
            if let Some(r) = r {
                compute.write_view(BindingClass::Cbv, i as u32, r)?;
            }
        }
        for (i, r) in desc.srv.iter().enumerate() {
            if let Some(r) = r {
                compute.write_any(BindingClass::Srv, i as u32, r)?;
            }
        }
        for (i, r) in uav.iter().enumerate() {
            if let Some(r) = r {
                compute.write_view(BindingClass::Uav, i as u32, r)?;
            }
        }
        Ok(compute)
    }

    /// The current binding version, ready to be written: when a command list holds it or
    /// submitted work still uses it, a copy of it becomes the current one (copy on write).
    fn writable(&self) -> Result<MutexGuard<'_, Arc<D3d12BindingVersion>>> {
        let mut current = self.bindings.lock().unwrap();
        let held = Arc::strong_count(&current) > 1;
        // `strong_count` is a relaxed load: order it before reading `last_use`, which the last
        // holder stamped before letting go of its `Arc`.
        std::sync::atomic::fence(Ordering::Acquire);
        if (held || current.busy()) && current.global {
            // A heap pipeline's version: the application's heaps, and the root SRVs' addresses.
            if current.root_srvs.is_empty() {
                return Err(Error::Value("this pipeline has no bindings to change".into()));
            }
            *current = Arc::new(D3d12BindingVersion {
                logical: self.logical.clone(),
                starts: current.starts,
                resources: current.resources.clone(),
                table: None,
                offset: 0,
                samplers: current.samplers.clone(),
                global: true,
                root_cbvs: Vec::new(),
                root_srvs: current.root_srvs.iter().map(|a| AtomicU64::new(a.load(Ordering::Relaxed))).collect(),
                last_use: Stamps::default(),
            });
        } else if held || current.busy() {
            let Some(staging) = &self.staging else { return Err(Error::Value("this pipeline has no bindings to change".into())) };
            let total = self.positions.len() as u32;
            let (page, slot) = self.free_table(total)?;
            let offset = page.offset(slot);
            let heap = page.heap().clone();
            unsafe {
                self.logical.device.CopyDescriptorsSimple(
                    total,
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + offset },
                    staging.GetCPUDescriptorHandleForHeapStart(),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                )
            };
            let resources = Some(heap);
            *current = Arc::new(D3d12BindingVersion {
                logical: self.logical.clone(),
                starts: heap_starts(&resources, offset, &current.samplers),
                resources,
                table: Some((page, slot)),
                offset,
                samplers: current.samplers.clone(),
                global: false,
                root_cbvs: current.root_cbvs.iter().map(|a| AtomicU64::new(a.load(Ordering::Relaxed))).collect(),
                root_srvs: Vec::new(),
                last_use: Stamps::default(),
            });
        }
        Ok(current)
    }

    /// A resource table for a new binding version: a free one of a page, or the first of a new
    /// page twice as large as the last (at most 4096 descriptors, or one table). Pages but the
    /// newest are released once idle for `IDLE_SWEEPS` completed fence values in a row, so
    /// memory goes back down after a burst of rebinds, while pages every list needs stay.
    ///
    /// Bindless pipelines may index the heap directly from its start: each version gets a page
    /// of one table of its own, released with it.
    fn free_table(&self, total: u32) -> Result<(Arc<TablePage>, u32)> {
        if self.bindless > 0 {
            let page = Arc::new(TablePage::new(&self.logical, total, 1)?);
            self.table_heaps.fetch_add(1, Ordering::Relaxed);
            let slot = page.take().unwrap();
            return Ok((page, slot));
        }
        let mut pages = self.pages.lock().unwrap();
        let completed: Stamp = std::array::from_fn(|q| self.logical.completed(q));
        if pages.len() > 1 && std::mem::replace(&mut *self.swept.lock().unwrap(), completed) != completed {
            let newest = pages.len() - 1;
            let mut i = 0;
            let before = pages.len();
            pages.retain(|page| {
                i += 1;
                i - 1 == newest || !page.sweep()
            });
            self.pages_released.fetch_add((before - pages.len()) as u64, Ordering::Relaxed);
        }
        for page in pages.iter().rev() {
            if let Some(slot) = page.take() {
                return Ok((page.clone(), slot));
            }
        }
        let slots = pages.last().map_or(1, |p| p.slots * 2).max(2).min((4096 / total).max(1));
        let page = Arc::new(TablePage::new(&self.logical, total, slots)?);
        self.table_heaps.fetch_add(1, Ordering::Relaxed);
        let slot = page.take().unwrap();
        pages.push(page.clone());
        Ok((page, slot))
    }

    /// Write the descriptor at `slot` of the resource heap with `create` (into the staging heap,
    /// then copied into the current version).
    fn write_slot(&self, slot: u32, create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<()>) -> Result<()> {
        let current = self.writable()?;
        let (Some(staging), Some(heap)) = (&self.staging, &current.resources) else {
            return Err(Error::Value("this pipeline has no bindings to change".into()));
        };
        let offset = (slot * self.logical.cbv_srv_uav_increment) as usize;
        let src = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { staging.GetCPUDescriptorHandleForHeapStart() }.ptr + offset };
        create(src)?;
        let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr + current.offset + offset };
        unsafe { self.logical.device.CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        Ok(())
    }

    /// A view of any resource: acceleration structures (TLAS, SRV only) or buffers/textures.
    fn write_any(&self, class: BindingClass, index: u32, r: &Arc<dyn ResourceImpl>) -> Result<()> {
        let Some(accel) = r.as_any().downcast_ref::<D3d12AccelerationStructure>() else {
            return self.write_view(class, index, as_d3d12(r)?);
        };
        if class != BindingClass::Srv {
            return Err(Error::Value("acceleration structures can only be bound as SRVs".into()));
        }
        // A heap pipeline: the slot's root SRV.
        if self.params.contains(&Param::RootSrv(index)) {
            let current = self.writable()?;
            if let Some(address) = current.root_srvs.get(index as usize) {
                address.store(accel.gpu_address(), Ordering::Relaxed);
            }
            return Ok(());
        }
        for position in self.positions_of(class, index)? {
            self.write_slot(position, |handle| {
                create_accel_view(&self.logical, accel, handle);
                Ok(())
            })?;
        }
        Ok(())
    }

    fn write_view(&self, class: BindingClass, index: u32, r: &D3d12Resource) -> Result<()> {
        for position in self.positions_of(class, index)? {
            let declared = self.declared[position as usize];
            self.write_slot(position, |handle| create_view(&self.logical, class, r, declared, handle))?;
        }
        // A dynamic constant buffer a stage reads: its root CBV's address too.
        if class == BindingClass::Cbv && self.params.contains(&Param::RootCbv(index)) {
            let current = self.writable()?;
            if let Some(address) = current.root_cbvs.get(index as usize) {
                address.store(unsafe { r.resource.GetGPUVirtualAddress() } + r.buffer_offset(), Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// The descriptors of the resource table showing slot `index` of `class`: none when no
    /// stage reads it, several when stages read it at different registers.
    fn positions_of(&self, class: BindingClass, index: u32) -> Result<Vec<u32>> {
        let count = match class {
            BindingClass::Cbv => self.counts[0],
            BindingClass::Srv => self.counts[1],
            BindingClass::Uav => self.counts[2],
            BindingClass::Sampler => return Err(Error::Value("samplers cannot be rebound".into())),
        };
        if index >= count {
            return Err(Error::Value(format!("Invalid bind index {index} (max: {})", count as i64 - 1)));
        }
        Ok(self.positions.iter().enumerate().filter(|(_, (c, s))| *c == class && *s == Some(index)).map(|(i, _)| i as u32).collect())
    }

    /// Recorded with `version`, this pipeline reaches resources the tracker cannot see: an
    /// application heap, or bindless slots.
    pub(crate) fn reaches_untracked(&self, version: &D3d12BindingVersion) -> bool {
        self.bindless > 0 || version.global
    }

    /// The current binding version (what a command list records).
    fn snapshot_bindings(&self) -> crate::backend::RecordedBindings {
        self.bindings.lock().unwrap().clone()
    }

    /// Record the state, bindings (`version`) and push constants of this pipeline into `list`,
    /// then the work itself with `f`, skipping the state and bindings `bound` says the list
    /// already has. Resource states are the command list's business.
    ///
    /// A graphics pipeline sets its baked targets, a viewport and scissor of their size and its
    /// topology, except `in_pass`, where the pass set the targets and the dynamic state: only
    /// the topology then.
    pub(crate) fn record_into(
        &self,
        list: &ID3D12GraphicsCommandList,
        version: &D3d12BindingVersion,
        bound: &mut Bound,
        push: &[u8],
        offsets: &[u32],
        in_pass: bool,
        f: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Result<()> {
        if push.len() as u32 > self.push_size.next_multiple_of(4) {
            return Err(Error::Value(format!("Invalid push constant size: {}, expected max {}", push.len(), self.push_size)));
        }
        unsafe {
            let raw = match &self.pipeline {
                Pipeline::State(p) => p.as_raw(),
                Pipeline::RayTracing { state, .. } => state.as_raw(),
            } as usize;
            if bound.pipeline != raw {
                match &self.pipeline {
                    Pipeline::State(p) => list.SetPipelineState(p),
                    Pipeline::RayTracing { state, .. } => {
                        let list4: ID3D12GraphicsCommandList4 = list.cast().map_err(|_| Error::Unsupported("ray tracing (ID3D12GraphicsCommandList4)".into()))?;
                        list4.SetPipelineState1(state);
                    }
                }
                bound.pipeline = raw;
            }
            let heap_raw = |h: &Option<ID3D12DescriptorHeap>| h.as_ref().map_or(0, |h| h.as_raw() as usize);
            let heaps_key = [heap_raw(&version.resources), heap_raw(&version.samplers)];
            let has_heaps = heaps_key != [0, 0];
            let heaps = || [&version.resources, &version.samplers].into_iter().flatten();
            if has_heaps && bound.heaps != heaps_key {
                let list_heaps: Vec<Option<ID3D12DescriptorHeap>> = heaps().map(|h| Some(h.clone())).collect();
                list.SetDescriptorHeaps(&list_heaps);
                bound.heaps = heaps_key;
                // Descriptor tables do not survive a heap change: set both kinds again.
                bound.tables = [None, None];
            }
            // The tables are set again unless the root signature still holds them (same root
            // signature, tables into the same heaps). Pipelines on an application
            // DescriptorHeap index it directly: no tables.
            let kind = self.graphics.is_some() as usize;
            let root = self.root_signature.as_raw() as usize;
            let new_root = bound.root[kind] != root;
            if new_root {
                bound.root[kind] = root;
                bound.tables[kind] = None;
            }
            // Versions of one pipeline share heaps: the tables are told apart by their address.
            let addresses = version.starts;
            let tables_key = (has_heaps && !version.global).then(|| addresses.map(|a| a.unwrap_or(0)));
            let set_tables = tables_key.is_some() && bound.tables[kind] != tables_key;
            if set_tables {
                bound.tables[kind] = tables_key;
            }
            let increments = [self.logical.cbv_srv_uav_increment as u64, self.logical.sampler_increment as u64];
            let tables = || {
                self.params.iter().enumerate().filter_map(move |(i, p)| {
                    let (heap, first) = match *p {
                        Param::Resources(first) => (0, first),
                        Param::Samplers(first) => (1, first),
                        Param::Push | Param::RootCbv(_) | Param::RootSrv(_) => return None,
                    };
                    addresses[heap].map(|base| (i as u32, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base + first as u64 * increments[heap] }))
                })
            };
            // Each parameter with its words: the block as given, or placed for HLSL.
            // None at all with no constants: no allocation on the common draw.
            let placed: Vec<Option<Vec<u32>>> =
                if push.is_empty() { Vec::new() } else { self.push_maps.iter().map(|m| m.as_ref().map(|m| m.place(push))).collect() };
            let push_params = || {
                self.params.iter().enumerate().filter(|(_, p)| **p == Param::Push).zip(&placed).map(|((i, _), words)| match words {
                    Some(words) => (i as u32, words.len() as u32, words.as_ptr() as *const std::ffi::c_void),
                    None => (i as u32, (push.len() / 4) as u32, push.as_ptr() as *const std::ffi::c_void),
                })
            };
            // Dynamic constant buffers: the slot's address plus the operation's offset (the core
            // gives one per dynamic slot), set on every operation.
            let root_cbvs = || {
                self.params.iter().enumerate().filter_map(|(i, p)| match *p {
                    Param::RootCbv(slot) => {
                        let base = version.root_cbvs.get(slot as usize).map_or(0, |a| a.load(Ordering::Relaxed));
                        Some((i as u32, base + offsets.get(slot as usize).copied().unwrap_or(0) as u64))
                    }
                    _ => None,
                })
            };
            // Heap pipelines' TLAS slots, set on every operation too.
            let root_srvs = || {
                self.params.iter().enumerate().filter_map(|(i, p)| match *p {
                    Param::RootSrv(slot) => Some((i as u32, version.root_srvs.get(slot as usize).map_or(0, |a| a.load(Ordering::Relaxed)))),
                    _ => None,
                })
            };
            if let Some(g) = &self.graphics {
                if new_root {
                    list.SetGraphicsRootSignature(&self.root_signature);
                }
                if set_tables {
                    for (param, table) in tables() {
                        list.SetGraphicsRootDescriptorTable(param, table);
                    }
                }
                if !push.is_empty() {
                    for (param, count, words) in push_params() {
                        list.SetGraphicsRoot32BitConstants(param, count, words, 0);
                    }
                }
                for (param, address) in root_cbvs() {
                    list.SetGraphicsRootConstantBufferView(param, address);
                }
                for (param, address) in root_srvs() {
                    list.SetGraphicsRootShaderResourceView(param, address);
                }
                if !in_pass {
                    let rtvs = g.rtv_handles(&self.logical);
                    let dsv = g.dsv_handle();
                    list.OMSetRenderTargets(rtvs.len() as u32, if rtvs.is_empty() { None } else { Some(rtvs.as_ptr()) }, false, dsv.as_ref().map(|h| h as *const _));
                    list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: g.width as f32, Height: g.height as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
                    list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: g.width as i32, bottom: g.height as i32 }]);
                    // Out of a pass the blend constant is 0, as at the start of a pass.
                    list.OMSetBlendFactor(Some(&[0.0; 4]));
                }
                if bound.topology != g.topology.0 {
                    list.IASetPrimitiveTopology(g.topology);
                    bound.topology = g.topology.0;
                }
                let (slots, strides) = g.strides;
                if slots > 0 && bound.strides != Some(g.strides) {
                    let views: [D3D12_VERTEX_BUFFER_VIEW; MAX_VERTEX_BUFFERS] =
                        std::array::from_fn(|i| D3D12_VERTEX_BUFFER_VIEW { BufferLocation: bound.vertex[i].0, SizeInBytes: bound.vertex[i].1, StrideInBytes: strides[i] });
                    list.IASetVertexBuffers(0, Some(&views[..slots]));
                    bound.strides = Some(g.strides);
                }
            } else {
                if new_root {
                    list.SetComputeRootSignature(&self.root_signature);
                }
                if set_tables {
                    for (param, table) in tables() {
                        list.SetComputeRootDescriptorTable(param, table);
                    }
                }
                if !push.is_empty() {
                    for (param, count, words) in push_params() {
                        list.SetComputeRoot32BitConstants(param, count, words, 0);
                    }
                }
                for (param, address) in root_cbvs() {
                    list.SetComputeRootConstantBufferView(param, address);
                }
                for (param, address) in root_srvs() {
                    list.SetComputeRootShaderResourceView(param, address);
                }
            }
        }
        f(list);
        Ok(())
    }

    /// Clear the render targets to `color` and the depth target to `depth` (and its stencil to
    /// 0). Each view covers its mip over every array layer (as the one-shot clear always did).
    pub(crate) fn record_clear(&self, list: &ID3D12GraphicsCommandList, color: [f32; 4], depth: f32) -> Result<()> {
        let g = self.graphics.as_ref().ok_or_else(|| Error::Value("clear needs a Rasterizer".into()))?;
        unsafe {
            for h in g.rtv_handles(&self.logical) {
                list.ClearRenderTargetView(h, &color, None);
            }
            if let Some(h) = g.dsv_handle() {
                let flags = if g.stencil { D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL } else { D3D12_CLEAR_FLAG_DEPTH };
                list.ClearDepthStencilView(h, flags, depth, 0, None);
            }
        }
        Ok(())
    }

    /// The `DispatchRays` arguments of a ray tracing pipeline for an `size` grid.
    pub(crate) fn dispatch_rays_desc(&self, size: [u32; 3]) -> Result<D3D12_DISPATCH_RAYS_DESC> {
        let Pipeline::RayTracing { table, miss, hit, callable, .. } = &self.pipeline else {
            return Err(Error::Value("dispatch_rays needs a RayTracer".into()));
        };
        Ok(rays_desc(unsafe { table.GetGPUVirtualAddress() }, *miss, *hit, *callable, size))
    }

    /// The shader table and the offset of its `D3D12_DISPATCH_RAYS_DESC` template.
    pub(crate) fn rays_template(&self) -> Result<(ID3D12Resource, u64)> {
        let Pipeline::RayTracing { table, template, .. } = &self.pipeline else {
            return Err(Error::Value("dispatch_rays_indirect needs a RayTracer".into()));
        };
        Ok((table.clone(), *template))
    }
}

/// A CBV/SRV/UAV descriptor heap of `count` descriptors.
fn resource_heap(logical: &Logical, count: u32, flags: D3D12_DESCRIPTOR_HEAP_FLAGS) -> Result<ID3D12DescriptorHeap> {
    unsafe { logical.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: count, Flags: flags, NodeMask: 0 }) }
        .map_err(hr("Unable to create Descriptor Heap"))
}

/// Create the view of `r` as `class` at `handle` (any CBV/SRV/UAV descriptor heap). `declared`
/// is the buffer view kind the shader declares, when known (otherwise guessed from the buffer).
pub(crate) fn create_view(logical: &Logical, class: BindingClass, r: &D3d12Resource, declared: Option<Declared>, handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<()> {
        let d = &logical.device;
        let size = r.info().size;
        let buffer = r.info().buffer;
        unsafe {
            match class {
                BindingClass::Cbv => {
                    if buffer.is_none() {
                        return Err(Error::Value("Expected a Buffer object".into()));
                    }
                    // A cbuffer addresses at most 4096 vectors: a bigger buffer shows its first
                    // 64 KiB (a bigger SizeInBytes is invalid, and past 4 GiB the u32 wrapped).
                    // A buffer view starts at its offset (a multiple of 256, checked by the core).
                    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                        BufferLocation: r.resource.GetGPUVirtualAddress() + r.buffer_offset(),
                        SizeInBytes: size.next_multiple_of(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT as u64).min(super::MAX_CBV_BYTES as u64) as u32,
                    };
                    d.CreateConstantBufferView(Some(&desc), handle);
                }
                BindingClass::Srv => match buffer {
                    Some(b) => {
                        let (format, first, elements, stride, flags) = buffer_view(r, &b, size, declared)?;
                        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: elements, StructureByteStride: stride, Flags: D3D12_BUFFER_SRV_FLAGS(flags) },
                            },
                        };
                        d.CreateShaderResourceView(&r.resource, Some(&desc), handle);
                    }
                    None => {
                        // Mips, slices and plane of the view (or the whole texture); depth reads
                        // through its depth-plane format.
                        let view = r.texture_srv_desc().ok_or_else(|| Error::Value("this texture binds one plane at a time: bind a plane view".into()))?;
                        d.CreateShaderResourceView(&r.resource, Some(&view), handle)
                    }
                },
                BindingClass::Uav => match buffer {
                    Some(b) => {
                        let (format, first, elements, stride, flags) = buffer_view(r, &b, size, declared)?;
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV {
                                    FirstElement: first,
                                    NumElements: elements,
                                    StructureByteStride: stride,
                                    CounterOffsetInBytes: 0,
                                    Flags: D3D12_BUFFER_UAV_FLAGS(flags),
                                },
                            },
                        };
                        d.CreateUnorderedAccessView(&r.resource, None, Some(&desc), handle);
                    }
                    None if r.texture_format().is_some_and(|f| f.is_depth()) => {
                        return Err(Error::Value("depth textures cannot be UAVs".into()));
                    }
                    None => {
                        let view = r.texture_uav_desc().ok_or_else(|| Error::Value("this texture binds one plane at a time: bind a plane view".into()))?;
                        d.CreateUnorderedAccessView(&r.resource, None, Some(&view), handle)
                    }
                },
                BindingClass::Sampler => unreachable!(),
            }
        }
        Ok(())
}

/// Create the SRV of an acceleration structure at `handle`.
pub(crate) fn create_accel_view(logical: &Logical, accel: &D3d12AccelerationStructure, handle: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: accel.gpu_address() },
        },
    };
    unsafe { logical.device.CreateShaderResourceView(None, Some(&desc), handle) };
}

/// (format, first element, elements, stride, flags) of a buffer view: the kind the shader
/// declares when known (from PSV0), otherwise guessed from the buffer (structured if it has a
/// stride, typed if it has a format, raw otherwise). A view past `MAX_VIEW_BYTES` or
/// `MAX_TEXELS` is refused: the driver drops or wraps its accesses past them without any error
/// (the core checked the kinds the buffer can have; the shader's may differ). `size` and `b`
/// are a buffer view's own (`info`), whose first element is at its offset (a multiple of 16
/// and of its stride or texel size: `resolve_buffer_view`).
fn buffer_view(r: &D3d12Resource, b: &BufferDesc, size: u64, declared: Option<Declared>) -> Result<(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, u64, u32, u32, i32)> {
    use crate::view::BufferViewKind;
    let kind = match declared {
        Some(Declared::Raw) => BufferViewKind::Raw,
        Some(Declared::Structured) if b.stride > 0 => BufferViewKind::Structured(b.stride),
        _ if b.stride > 0 => BufferViewKind::Structured(b.stride),
        _ => b.format.map_or(BufferViewKind::Raw, BufferViewKind::Typed),
    };
    crate::view::check_buffer_view_with(super::MAX_VIEW_BYTES, super::MAX_TEXELS, size, kind)?;
    let offset = r.buffer_offset();
    // The check keeps every count below 2^32.
    Ok(match kind {
        BufferViewKind::Structured(stride) => (DXGI_FORMAT_UNKNOWN, offset / stride as u64, (size / stride as u64) as u32, stride, 0),
        BufferViewKind::Typed(f) => {
            let texel = f.pixel_size().unwrap() as u64;
            (r.format, offset / texel, (size / texel) as u32, 0, 0)
        }
        // RAW flags have the same value for SRV and UAV.
        BufferViewKind::Raw => (DXGI_FORMAT_R32_TYPELESS, offset / 4, (size / 4) as u32, 0, D3D12_BUFFER_SRV_FLAG_RAW.0),
    })
}

impl D3d12Compute {
    /// Name the root signature and the pipeline objects (the state, or the state object and
    /// its shader table).
    fn name_all(&self, label: &str) {
        set_name(&self.root_signature, label);
        match &self.pipeline {
            Pipeline::State(s) => set_name(s, label),
            Pipeline::RayTracing { state, table, .. } => {
                set_name(state, label);
                set_name(table, label);
            }
        }
    }
}

impl ComputeImpl for D3d12Compute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.snapshot_bindings()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.write_any(class, index, resource)
    }
    fn set_label(&self, label: &str) {
        self.name_all(label)
    }
}

impl RayTracerImpl for D3d12Compute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.snapshot_bindings()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.write_any(class, index, resource)
    }
    fn set_label(&self, label: &str) {
        self.name_all(label)
    }
}

impl RasterizerImpl for D3d12Compute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.snapshot_bindings()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.write_any(class, index, resource)
    }
    fn set_label(&self, label: &str) {
        self.name_all(label)
    }
}

// Keep the descriptor heap alive only through `self`; nothing else to release explicitly.
impl Drop for D3d12Compute {
    fn drop(&mut self) {
        // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
        let _ = self.logical.flush_all();
    }
}

#[allow(dead_code)]
fn _assert_send(_: Mutex<()>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    const INCREMENT: &str = "RWStructuredBuffer<uint> buf : register(u0);\n[numthreads(64, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }";

    /// The functions of a DXIL library by their HLSL names, and nothing from other containers.
    #[test]
    fn library_functions_from_runtime_data() {
        if !shaders::dxc::available() {
            return;
        }
        let library = "struct P { float v; };\n[shader(\"raygeneration\")] void gen() {}\n[shader(\"miss\")] void away(inout P p) { p.v = 1; }";
        let blob = shaders::compile_hlsl(library, "", "lib_6_3", ShaderBinaryType::Dxil).unwrap();
        let mut functions = dxil_library_functions(&blob.code).unwrap();
        functions.sort();
        assert_eq!(functions, ["away", "gen"]);
        let compute = shaders::compile_hlsl(INCREMENT, "main", "cs_6_0", ShaderBinaryType::Dxil).unwrap();
        assert!(dxil_library_functions(&compute.code).is_none_or(|f| f.iter().all(|n| n == "main")));
        assert!(dxil_library_functions(b"DXBC").is_none());
    }

    fn d3d12(compute: &Compute) -> &D3d12Compute {
        let inner: &dyn Any = &*compute.inner;
        inner.downcast_ref::<D3d12Compute>().unwrap()
    }

    fn zeroed(device: &Device) -> Buffer {
        let b = device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap();
        let zero = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        zero.upload(&[0; 256], 0).unwrap();
        zero.copy_to(&b, &CopyRegion::default()).unwrap();
        b
    }

    fn values(device: &Device, b: &Buffer) -> Vec<u32> {
        let rb = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        b.copy_to(&rb, &CopyRegion::default()).unwrap();
        rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// The current version's table.
    fn current(p: &D3d12Compute) -> (usize, u32) {
        let v = p.bindings.lock().unwrap();
        let (page, slot) = v.table.as_ref().unwrap();
        (Arc::as_ptr(page) as usize, *slot)
    }

    /// Rebinding while a list holds the current version takes tables from a few shared pages,
    /// not a shader-visible heap per bind, and reuses them once the GPU is done; a burst's pages
    /// are released once idle. Every dispatch still sees the bindings it was recorded with.
    #[test]
    fn rebinds_share_table_pages() {
        let Ok(device) = Device::best(BackendKind::D3D12) else { return };
        let bufs = [zeroed(&device), zeroed(&device), zeroed(&device)];
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&bufs[0]], ..Default::default() }).unwrap();
        let p = d3d12(&inc);
        let heaps = || p.table_heaps.load(Ordering::Relaxed);
        let record = |n: usize| {
            let mut list = device.create_command_list().unwrap();
            for i in 0..n {
                inc.bind_uav(0, &bufs[i % 3]).unwrap();
                list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
            }
            list
        };
        // A burst: pages of 1, 2, 4, .., 256 tables.
        device.submit(record(300)).unwrap().wait().unwrap();
        let burst = heaps();
        assert!(burst <= 10, "{burst} heaps for 300 rebinds");
        assert!(p.pages.lock().unwrap().len() > 1);
        // Idle after the burst: lists of two rebinds release every page but the newest, once
        // they have been idle for `IDLE_SWEEPS` completed fence values.
        for _ in 0..IDLE_SWEEPS + 1 {
            device.submit(record(2)).unwrap().wait().unwrap();
        }
        assert_eq!(p.pages.lock().unwrap().len(), 1, "idle pages are released");
        drop(record(300));
        device.submit(record(300)).unwrap().wait().unwrap();
        let settled = heaps();
        assert!(settled <= burst + 1, "{settled} heaps");
        device.submit(record(300)).unwrap().wait().unwrap();
        assert_eq!(heaps(), settled, "tables are reused once free");
        let small = (IDLE_SWEEPS + 1) as u32;
        for (b, extra) in bufs.iter().zip([small, small, 0]) {
            assert_eq!(values(&device, b), vec![300 + extra; 64]);
        }
    }

    /// A pipeline whose lists need more tables than one page holds (32 descriptors a table,
    /// 128 tables a page) keeps its pages across lists: after the first list, no heap is
    /// created, and only pages no list needs are released.
    #[test]
    fn several_pages_per_list_stay() {
        let Ok(device) = Device::best(BackendKind::D3D12) else { return };
        let bufs = [zeroed(&device), zeroed(&device), zeroed(&device)];
        let shader = "RWStructuredBuffer<uint> bufs[32] : register(u0);\n[numthreads(64, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) { bufs[0][id.x] += 1; }";
        let others: Vec<Buffer> = (1..32).map(|_| zeroed(&device)).collect();
        let uav: Vec<&Buffer> = std::iter::once(&bufs[0]).chain(&others).collect();
        let inc = device.create_compute(&shaders::hlsl(shader, "main", "cs_6_0"), ComputeDesc { uav: &uav, ..Default::default() }).unwrap();
        let p = d3d12(&inc);
        assert_eq!(p.counts.iter().sum::<u32>(), 32);
        let record = || {
            let mut list = device.create_command_list().unwrap();
            for i in 0..300 {
                inc.bind_uav(0, &bufs[i % 3]).unwrap();
                list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
            }
            list
        };
        device.submit(record()).unwrap().wait().unwrap();
        let created = p.table_heaps.load(Ordering::Relaxed);
        let lists = 3 * IDLE_SWEEPS as usize;
        let mut kept = Vec::new();
        for i in 0..lists {
            if i % 4 == 3 {
                drop(record());
            } else {
                device.submit(record()).unwrap().wait().unwrap();
            }
            kept.push((p.pages.lock().unwrap().len(), p.pages_released.load(Ordering::Relaxed)));
        }
        assert_eq!(p.table_heaps.load(Ordering::Relaxed), created, "heaps created after the first list");
        // The small pages of the first list's growth go once; the pages a list needs stay.
        let settled = kept[2 * IDLE_SWEEPS as usize];
        assert!(kept[2 * IDLE_SWEEPS as usize..].iter().all(|k| *k == settled), "{kept:?}");
        assert!(settled.0 * 128 >= 300, "{kept:?}");
        let submitted = 1 + (0..lists).filter(|i| i % 4 != 3).count() as u32;
        for b in &bufs {
            assert_eq!(values(&device, b), vec![100 * submitted; 64]);
        }
    }

    /// A table submitted work still reads is not reused (the core holds the list's versions
    /// until its fence completes; the page's own fence check is tested directly).
    #[test]
    fn busy_tables_are_not_reused() {
        let Ok(device) = Device::best(BackendKind::D3D12) else { return };
        let (a, b) = (zeroed(&device), zeroed(&device));
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&a], ..Default::default() }).unwrap();
        let p = d3d12(&inc);
        let mut first = device.create_command_list().unwrap();
        // Long enough (serialized by UAV barriers) to still run during the rebinds.
        for _ in 0..5000 {
            first.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        }
        let used = current(p);
        let fence = device.submit(first).unwrap();
        // Several rebinds, each held by the next list, while the first may still run.
        let mut second = device.create_command_list().unwrap();
        for i in 0..8 {
            inc.bind_uav(0, if i % 2 == 0 { &b } else { &a }).unwrap();
            // Read after the bind: the fence may complete during it, and then T is free.
            let took = current(p) == used;
            assert!(!took || fence.is_done(), "rebind {i} took the table of work in flight");
            second.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        }
        let fence2 = device.submit(second).unwrap();
        fence.wait().unwrap();
        fence2.wait().unwrap();
        assert_eq!(values(&device, &a), vec![5004; 64]);
        assert_eq!(values(&device, &b), vec![4; 64]);

        // The core holds a list's versions until its fence completes, so the page's own fence
        // check is a second line: a table stamped with a pending value stays out, even
        // behind done ones it is not taken, and a done one behind it is.
        let page = TablePage::new(&p.logical, 1, 2).unwrap();
        let (x, y) = (page.take().unwrap(), page.take().unwrap());
        let pending = crate::stamps::single(crate::stamps::MAIN, p.logical.completed(crate::stamps::MAIN) + 1000);
        page.state.lock().unwrap().free.extend([(x, pending), (y, pending)]);
        assert_eq!(page.take(), None, "a table in flight was reused");
        page.state.lock().unwrap().free[1].1 = [0; QUEUES];
        assert_eq!(page.take(), Some(y), "a free table behind a busy one");
        assert!(!page.idle());
    }

    #[test]
    fn empty_tables_have_no_address_and_the_size_follows_the_tables() {
        let d = rays_desc(0x10000, (64, 32), (128, 0), (192, 64), [13, 7, 2]);
        assert_eq!(d.RayGenerationShaderRecord.StartAddress, 0x10000);
        assert_eq!(d.RayGenerationShaderRecord.SizeInBytes, RECORD);
        assert_eq!([d.MissShaderTable.StrideInBytes, d.HitGroupTable.StrideInBytes, d.CallableShaderTable.StrideInBytes], [RECORD; 3]);
        assert_eq!((d.MissShaderTable.StartAddress, d.MissShaderTable.SizeInBytes), (0x10000 + 64, 32));
        assert_eq!((d.HitGroupTable.StartAddress, d.HitGroupTable.SizeInBytes), (0, 0));
        assert_eq!(d.CallableShaderTable.StartAddress, 0x10000 + 192);
        let bytes = unsafe { std::slice::from_raw_parts(&d as *const D3D12_DISPATCH_RAYS_DESC as *const u8, RAYS_DESC_BYTES as usize) };
        assert_eq!(&bytes[RAYS_TABLES_BYTES as usize..][..12], [13u32, 7, 2].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().as_slice());
    }
    #[test]
    fn root_signature_budget_counts_parameters() {
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, 1, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, None)];
        // Push constants per stage (128 bytes each) and a root CBV.
        let params = [table(&ranges), root_constants(1, 128, D3D12_SHADER_VISIBILITY_VERTEX), root_constants(2, 128, D3D12_SHADER_VISIBILITY_PIXEL), root_cbv(0, D3D12_SHADER_VISIBILITY_ALL)];
        assert_eq!(root_dwords(&params), 1 + 32 + 32 + 2);
    }

    /// Dynamic constant buffers are root CBVs; their descriptors keep their table positions, out
    /// of every range.
    #[test]
    fn dynamic_constant_buffers_are_root_cbvs() {
        let Ok(device) = Device::best(BackendKind::D3D12) else { return };
        const TWO: &str = "cbuffer A : register(b0) { uint a; };
cbuffer B : register(b1) { uint b; };
RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)]
void main() { o[0] = a + b; }";
        let cb = device.create_buffer(BufferDesc { size: 512, ..Default::default() }).unwrap();
        let out = zeroed(&device);
        let c = device.create_compute(&shaders::hlsl(TWO, "main", "cs_6_0"), ComputeDesc { cbv: &[&cb, &cb], uav: &[&out], dynamic_cbv: &[16], ..Default::default() }).unwrap();
        let p = d3d12(&c);
        assert_eq!(p.params, [Param::Resources(0), Param::RootCbv(0)]);
        assert_eq!(p.positions.len(), 3, "b0 keeps its descriptor");
        let address = unsafe { as_d3d12(cb.backend_impl()).unwrap().resource.GetGPUVirtualAddress() };
        assert_eq!(p.bindings.lock().unwrap().root_cbvs[0].load(Ordering::Relaxed), address);
    }
}
