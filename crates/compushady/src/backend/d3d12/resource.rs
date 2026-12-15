use std::any::Any;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::{Logical, dsv_format, dxgi_format, get_name, hr, plane_srv_format, set_name, typeless};
use crate::backend::{FenceImpl, HeapImpl, ResourceImpl, ResourceInfo, TileInfo, TileMappingImpl};
use crate::copy::ResolvedCopy;
use crate::view::{ResolvedBufferView, ResolvedView, ViewDesc};
use crate::types::*;
use crate::{Error, Format, Plane, Result};
use windows::core::Interface;

fn heap_properties(heap_type: HeapType) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: match heap_type {
            HeapType::Default => D3D12_HEAP_TYPE_DEFAULT,
            HeapType::Upload => D3D12_HEAP_TYPE_UPLOAD,
            HeapType::Readback => D3D12_HEAP_TYPE_READBACK,
        },
        ..Default::default()
    }
}

pub struct D3d12Heap {
    pub(crate) heap: ID3D12Heap,
    heap_type: HeapType,
    size: u64,
    logical: Arc<Logical>,
}

unsafe impl Send for D3d12Heap {}
unsafe impl Sync for D3d12Heap {}

impl D3d12Heap {
    pub fn new(logical: Arc<Logical>, heap_type: HeapType, size: u64) -> Result<Self> {
        let align = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size.next_multiple_of(align),
            Properties: heap_properties(heap_type),
            Alignment: align,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { logical.device.CreateHeap(&desc, &mut heap) }.map_err(|e| Error::Heap(format!("Unable to create ID3D12Heap: {e}")))?;
        Ok(Self { heap: heap.unwrap(), heap_type, size: desc.SizeInBytes, logical })
    }
}

impl HeapImpl for D3d12Heap {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn heap_type(&self) -> HeapType {
        self.heap_type
    }
    fn size(&self) -> u64 {
        self.size
    }
    fn set_label(&self, label: &str) {
        set_name(&self.heap, label);
    }
}

/// `D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(1, 4, 4, 5)`: G into R, then 0, 0, 1 (stencil
/// SRVs hold stencil in `.g`; every backend reads it in `.r`).
const STENCIL_TO_R: u32 = 6945;

pub struct D3d12Resource {
    pub(crate) logical: Arc<Logical>,
    pub(crate) resource: ID3D12Resource,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    info: ResourceInfo,
    tiles: TileInfo,
    /// Textures without simultaneous access (sparse, depth, planar) do not decay to COMMON
    /// after a submission: their state persists from one command list to the next.
    pub(crate) explicit_states: bool,
    /// Created with ALLOW_UNORDERED_ACCESS (UAV barriers apply to it).
    pub(crate) uav: bool,
    /// Heaps this resource is (partially) placed in, kept alive.
    heaps: Mutex<Vec<Arc<dyn HeapImpl>>>,
    /// Set on views: what they show (and the texture they view, kept alive).
    pub(crate) view: Option<(ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Set on buffer views: the range they show (and the buffer, kept alive). `info` is the
    /// view's (`buffer_view_info`) and `resource` the buffer's.
    pub(crate) buffer_view: Option<(ResolvedBufferView, Arc<dyn ResourceImpl>)>,
    /// The address `ResourceImpl::map` mapped the buffer at, kept mapped until release.
    persistent: std::sync::OnceLock<usize>,
    /// A shading rate image (`DeviceImpl::create_shading_rate_image`).
    pub(crate) shading_rate: bool,
}

unsafe impl Send for D3d12Resource {}
unsafe impl Sync for D3d12Resource {}

/// Borrow a COM pointer into a descriptor struct field without touching its refcount.
pub(crate) fn weak(r: &ID3D12Resource) -> ManuallyDrop<Option<ID3D12Resource>> {
    unsafe { std::mem::transmute_copy(r) }
}

/// The `D3D12_FORMAT_SUPPORT1` bits of `format` (0 if the device does not know it).
pub(crate) fn format_support1(logical: &Logical, format: DXGI_FORMAT) -> i32 {
    format_support(logical, format).0
}

/// The `D3D12_FORMAT_SUPPORT1` and `D3D12_FORMAT_SUPPORT2` bits of `format` (0 if the device
/// does not know it).
pub(crate) fn format_support(logical: &Logical, format: DXGI_FORMAT) -> (i32, i32) {
    let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    let ok = unsafe { logical.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut data as *mut _ as *mut _, std::mem::size_of_val(&data) as u32) };
    if ok.is_ok() { (data.Support1.0, data.Support2.0) } else { (0, 0) }
}

/// Spec §5.2 from Support1/Support2. Depth-stencil formats sample through their depth-plane
/// SRV format; NV12 reports what both of its plane views can do (spec §5.1).
pub(crate) fn format_caps(logical: &Logical, format: Format) -> FormatCaps {
    let Some(dxgi) = dxgi_format(format) else { return FormatCaps::default() };
    let (s1, s2) = format_support(logical, dxgi);
    if s1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 == 0 {
        return FormatCaps::default();
    }
    if format.is_planar() {
        let (y, uv) = (single_caps(logical, Format::R8_UNORM), single_caps(logical, Format::R8G8_UNORM));
        let sampled = y.sampled && uv.sampled;
        // UAVs of the planes need the resource to allow them, which NV12's own support gates.
        let storage = y.storage && uv.storage && s1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0;
        return FormatCaps {
            sampled,
            filterable: sampled && y.filterable && uv.filterable,
            storage,
            storage_read_write: storage && y.storage_read_write && uv.storage_read_write,
            copy: sampled,
            ..Default::default()
        };
    }
    let has1 = |s: i32, bit: D3D12_FORMAT_SUPPORT1| s & bit.0 != 0;
    let has2 = |bit: D3D12_FORMAT_SUPPORT2| s2 & bit.0 != 0;
    let read = plane_srv_format(format, Plane::Depth).filter(|_| format.is_depth()).map_or(s1, |f| format_support(logical, f).0);
    let storage = has1(s1, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) && has2(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) && !format.is_depth();
    FormatCaps {
        sampled: has1(read, D3D12_FORMAT_SUPPORT1_SHADER_LOAD),
        filterable: has1(read, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE),
        storage,
        storage_read_write: storage && has2(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD),
        render: has1(s1, D3D12_FORMAT_SUPPORT1_RENDER_TARGET),
        blend: has1(s1, D3D12_FORMAT_SUPPORT1_BLENDABLE),
        depth: has1(s1, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL),
        copy: true,
    }
}

/// `DeviceImpl::sample_counts`: the counts among 2, 4 and 8 with a quality level for `format`
/// (the DSV format of a depth format).
pub(crate) fn sample_counts(logical: &Logical, format: Format) -> u32 {
    let Some(dxgi) = super::dsv_format(format).or_else(|| dxgi_format(format)) else { return 0 };
    [2u32, 4, 8]
        .into_iter()
        .filter(|n| {
            let mut data = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS { Format: dxgi, SampleCount: *n, ..Default::default() };
            let ok = unsafe { logical.device.CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &mut data as *mut _ as *mut _, std::mem::size_of_val(&data) as u32) };
            ok.is_ok() && data.NumQualityLevels > 0
        })
        .fold(0, |mask, n| mask | n)
}

/// `DeviceImpl::can_resolve`: `ResolveSubresource` takes the format.
pub(crate) fn can_resolve(logical: &Logical, format: Format) -> bool {
    dxgi_format(format).is_some_and(|f| format_support1(logical, f) & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE.0 != 0)
}

/// The caps of a single-plane format (the plane views of NV12).
fn single_caps(logical: &Logical, format: Format) -> FormatCaps {
    format_caps(logical, format)
}

/// D3D12 planar formats: NV12 and the depth-stencil formats (a plane per aspect). The D3D12
/// runtime's GetCopyableFootprints gives their planes 512-byte rows, as it aligns plane offsets
/// to 512; copies use the core's 256-byte rows, which the placed-footprint rules allow.
fn d3d12_planar(f: Format) -> bool {
    f.is_planar() || f.has_stencil()
}

/// Transition `resource` (all subresources) between two states.
pub(crate) fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: weak(resource),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn heap_of(heap: &Arc<dyn HeapImpl>) -> Result<&D3d12Heap> {
    heap.as_any().downcast_ref::<D3d12Heap>().ok_or_else(|| Error::Value("Expected a d3d12 Heap object".into()))
}

enum Placement<'a> {
    Committed(HeapType),
    /// Committed in a heap of its own that `CreateSharedHandle` can share (Default memory).
    Shared,
    Placed(&'a D3d12Heap, u64),
    Reserved,
}

unsafe fn create(logical: &Logical, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, placement: Placement<'_>) -> windows::core::Result<ID3D12Resource> {
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        match placement {
            Placement::Committed(t) => logical.device.CreateCommittedResource(&heap_properties(t), D3D12_HEAP_FLAG_NONE, desc, state, None, &mut resource)?,
            Placement::Shared => logical.device.CreateCommittedResource(&heap_properties(HeapType::Default), D3D12_HEAP_FLAG_SHARED, desc, state, None, &mut resource)?,
            Placement::Placed(h, offset) => logical.device.CreatePlacedResource(&h.heap, offset, desc, state, None, &mut resource)?,
            Placement::Reserved => logical.device.CreateReservedResource(desc, state, None, &mut resource)?,
        }
    }
    Ok(resource.unwrap())
}

fn tiling(logical: &Logical, resource: &ID3D12Resource) -> TileInfo {
    let mut shape = D3D12_TILE_SHAPE::default();
    let mut tiling = D3D12_SUBRESOURCE_TILING::default();
    let mut count = 1u32;
    unsafe { logical.device.GetResourceTiling(resource, None, None, Some(&mut shape), Some(&mut count), 0, &mut tiling) };
    TileInfo {
        tiles_x: tiling.WidthInTiles,
        tiles_y: tiling.HeightInTiles as u32,
        tiles_z: tiling.DepthInTiles as u32,
        tile_width: shape.WidthInTexels,
        tile_height: shape.HeightInTexels,
        tile_depth: shape.DepthInTexels,
    }
}

/// Mip 0's copy footprint of a texture of `desc` created as `rdesc`, and the core's row pitch
/// and size of it.
fn texture_layout(logical: &Logical, desc: &TextureDesc, rdesc: &D3D12_RESOURCE_DESC) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64) {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    unsafe { logical.device.GetCopyableFootprints(rdesc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total)) };
    // The size rule (Global Constraints): new formats take the layout of mip 0, plane 0,
    // one slice, not the footprint total, which differs for one-row mips.
    if crate::layout::is_legacy(desc.format) {
        (footprint, footprint.Footprint.RowPitch, total)
    } else {
        let (row_pitch, size) = crate::layout::mip0_layout(desc, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        // Planar footprints (NV12, depth-stencil) come with 512-byte rows; copies use the core's 256.
        debug_assert!(footprint.Footprint.RowPitch == row_pitch || d3d12_planar(desc.format), "{:?}: mip 0 row pitch {} (the core's {row_pitch})", desc.format, footprint.Footprint.RowPitch);
        (footprint, row_pitch, size)
    }
}

/// An `ID3D12Resource` named by a native handle, with a reference of this copy's own (D13).
fn adopted_resource(native: &crate::NativeResource) -> Result<ID3D12Resource> {
    let raw = native.handles[0] as usize as *mut std::ffi::c_void;
    let unknown = unsafe { windows::core::IUnknown::from_raw_borrowed(&raw) }.cloned().ok_or_else(|| Error::Value("the native resource has a null ID3D12Resource".into()))?;
    unknown.cast().map_err(|e| Error::Value(format!("the native resource is not an ID3D12Resource: {e}")))
}

/// The committed resource behind a handle from `ID3D12Device::CreateSharedHandle`.
fn open_shared(logical: &Logical, shared: &crate::SharedMemory) -> Result<ID3D12Resource> {
    // A D3D11 texture's NT handle opens as an ID3D12Resource too.
    if shared.handle_type != crate::SHARED_HANDLE_D3D12_RESOURCE && shared.handle_type != crate::SHARED_HANDLE_D3D11_TEXTURE {
        return Err(Error::Unsupported(format!("importing shared memory of handle type {:#x} on D3D12 (only D3D12 resources and D3D11 textures)", shared.handle_type)));
    }
    let handle = windows::Win32::Foundation::HANDLE(shared.handle as usize as *mut std::ffi::c_void);
    let mut resource: Option<ID3D12Resource> = None;
    unsafe { logical.device.OpenSharedHandle(handle, &mut resource) }.map_err(|e| logical.or_lost(Error::Value(format!("unable to open the shared handle as an ID3D12Resource: {e}"))))?;
    resource.ok_or_else(|| Error::Value("the shared handle opened as no ID3D12Resource".into()))
}

impl D3d12Resource {
    /// A buffer of another copy sharing this device (spec 2026-12-08-native-adopt §3.2).
    pub fn adopt_buffer(logical: Arc<Logical>, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse D3D12 buffer".into()));
        }
        Self::wrap_buffer(logical, adopted_resource(native)?, desc)
    }

    /// A buffer over the committed resource a shared handle names (`Device::import_buffer`).
    pub fn import_buffer(logical: Arc<Logical>, shared: &crate::SharedMemory, desc: &BufferDesc) -> Result<Self> {
        let resource = open_shared(&logical, shared)?;
        Self::wrap_buffer(logical, resource, desc)
    }

    /// As `import_buffer`, for a texture, resting in COMMON.
    pub fn import_texture(logical: Arc<Logical>, shared: &crate::SharedMemory, desc: &TextureDesc) -> Result<Self> {
        let resource = open_shared(&logical, shared)?;
        Self::wrap_texture(logical, resource, desc, false)
    }

    /// The buffer of `desc` that `resource` (another copy's, or an opened shared handle) is.
    fn wrap_buffer(logical: Arc<Logical>, resource: ID3D12Resource, desc: &BufferDesc) -> Result<Self> {
        let format = match desc.format {
            Some(f) => dxgi_format(f).ok_or_else(|| Error::Value("invalid pixel format".into()))?,
            None => DXGI_FORMAT_UNKNOWN,
        };
        let rdesc = unsafe { resource.GetDesc() };
        if rdesc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || rdesc.Width < desc.size {
            return Err(Error::Value(format!("the native resource is not a buffer of at least {} bytes", desc.size)));
        }
        let mut props = D3D12_HEAP_PROPERTIES::default();
        unsafe { resource.GetHeapProperties(Some(&mut props), None) }.map_err(|e| Error::Value(format!("the native buffer is not a committed resource: {e}")))?;
        let heap_type = match props.Type {
            D3D12_HEAP_TYPE_UPLOAD => HeapType::Upload,
            D3D12_HEAP_TYPE_READBACK => HeapType::Readback,
            _ => HeapType::Default,
        };
        if heap_type != desc.heap_type {
            return Err(Error::Value(format!("the native buffer is in a {heap_type:?} heap, not {:?}", desc.heap_type)));
        }
        let alloc = unsafe { logical.device.GetResourceAllocationInfo(0, &[rdesc]) };
        Ok(Self {
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: alloc.SizeInBytes, row_pitch: 0, heap_type },
            tiles: TileInfo::default(),
            explicit_states: false,
            uav: rdesc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            format,
            resource,
            logical,
            heaps: Mutex::new(Vec::new()),
            view: None,
            buffer_view: None,
            persistent: std::sync::OnceLock::new(),
            shading_rate: false,
        })
    }

    /// A texture of another copy sharing this device, resting in COMMON.
    pub fn adopt_texture(logical: Arc<Logical>, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse D3D12 texture".into()));
        }
        Self::wrap_texture(logical, adopted_resource(native)?, desc, false)
    }

    /// A swapchain buffer as a texture of `desc` (its format the swapchain's: an `_SRGB` one
    /// views the UNORM buffer as sRGB, which DXGI allows for flip-model buffers).
    pub(crate) fn wrap_backbuffer(logical: Arc<Logical>, resource: ID3D12Resource, desc: &TextureDesc) -> Result<Self> {
        Self::wrap_texture(logical, resource, desc, true)
    }

    /// The texture of `desc` that `resource` is (`typed`: of a typed format, which is not
    /// checked against `desc`).
    fn wrap_texture(logical: Arc<Logical>, resource: ID3D12Resource, desc: &TextureDesc, typed: bool) -> Result<Self> {
        let typed_format = dxgi_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let rdesc = unsafe { resource.GetDesc() };
        let (dimension, depth_or_array) = match desc.dimension {
            TextureDimension::D1 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, desc.slices),
            TextureDimension::D2 => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, desc.slices),
            TextureDimension::D3 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, desc.depth),
        };
        if rdesc.Dimension != dimension
            || rdesc.Width != desc.width as u64
            || rdesc.Height != desc.height
            || rdesc.DepthOrArraySize as u32 != depth_or_array
            || rdesc.MipLevels as u32 != desc.mips.max(1)
        {
            return Err(Error::Value("the native resource is not a texture of the given dimension, size, slices and mips".into()));
        }
        // A depth texture of someone else (an OpenXR depth swapchain) may be typed: a depth
        // target then, which no shader reads.
        let typed_depth = desc.format.is_depth() && rdesc.Format == typed_format;
        if !typed && rdesc.Format != typeless(desc.format, desc.mutable_format).unwrap_or(typed_format) && !typed_depth {
            return Err(Error::Value(format!("the native texture's DXGI format {} is not that of {:?} (mutable_format {})", rdesc.Format.0, desc.format, desc.mutable_format)));
        }
        let format = if desc.format.is_depth() { plane_srv_format(desc.format, Plane::Depth).unwrap_or(typed_format) } else { typed_format };
        let (footprint, row_pitch, size) = texture_layout(&logical, desc, &rdesc);
        let alloc = unsafe { logical.device.GetResourceAllocationInfo(0, &[rdesc]) };
        Ok(Self {
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: alloc.SizeInBytes, row_pitch, heap_type: HeapType::Default },
            footprint,
            tiles: TileInfo::default(),
            // As `new_texture` decided it: only textures without simultaneous access keep states.
            explicit_states: !rdesc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS),
            uav: rdesc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            format,
            resource,
            logical,
            heaps: Mutex::new(Vec::new()),
            view: None,
            buffer_view: None,
            persistent: std::sync::OnceLock::new(),
            shading_rate: false,
        })
    }

    pub fn new_buffer(logical: Arc<Logical>, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        let format = match desc.format {
            Some(f) => dxgi_format(f).ok_or_else(|| Error::Value("invalid pixel format".into()))?,
            None => DXGI_FORMAT_UNKNOWN,
        };
        if desc.sparse && !logical.tiled_resources {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let state = match desc.heap_type {
            HeapType::Default => D3D12_RESOURCE_STATE_COMMON,
            HeapType::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
            HeapType::Readback => D3D12_RESOURCE_STATE_COPY_DEST,
        };
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: desc.size.next_multiple_of(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT as u64),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: if desc.sparse { D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE } else { D3D12_TEXTURE_LAYOUT_ROW_MAJOR },
            Flags: if desc.heap_type == HeapType::Default { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            Alignment: 0,
        };
        let rdesc = if desc.sparse { D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..rdesc } } else { rdesc };
        let alloc = unsafe { logical.device.GetResourceAllocationInfo(0, &[rdesc]) };
        let mut heaps = Vec::new();
        let placement = if desc.sparse {
            Placement::Reserved
        } else if let Some((h, offset)) = heap {
            let dh = heap_of(h)?;
            if !Arc::ptr_eq(&dh.logical, &logical) {
                return Err(Error::Buffer("Cannot use heap from a different device".into()));
            }
            if dh.heap_type != desc.heap_type {
                return Err(Error::Buffer("Unsupported heap type".into()));
            }
            if offset + alloc.SizeInBytes > dh.size {
                return Err(Error::Buffer(format!(
                    "supplied heap is not big enough for the resource size: (offset {offset}) {} (required {})",
                    dh.size, alloc.SizeInBytes
                )));
            }
            heaps.push(h.clone());
            Placement::Placed(dh, offset)
        } else if desc.shared {
            Placement::Shared
        } else {
            Placement::Committed(desc.heap_type)
        };
        let resource = unsafe { create(&logical, &rdesc, state, placement) }.map_err(|e| logical.or_lost(Error::Buffer(format!("Unable to create ID3D12Resource: {e}"))))?;
        let tiles = if desc.sparse { tiling(&logical, &resource) } else { TileInfo::default() };
        Ok(Self {
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: alloc.SizeInBytes, row_pitch: 0, heap_type: desc.heap_type },
            tiles,
            explicit_states: false,
            uav: desc.heap_type == HeapType::Default,
            format,
            resource,
            logical,
            heaps: Mutex::new(heaps),
            view: None,
            buffer_view: None,
            persistent: std::sync::OnceLock::new(),
            shading_rate: false,
        })
    }

    pub fn new_texture(logical: Arc<Logical>, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        Self::new_texture_as(logical, desc, heap, false)
    }

    /// A shading rate image of `width` x `height` tiles: an R8_UINT texture with explicit
    /// states (a shading rate image cannot be simultaneous-access) that shaders write as a UAV.
    pub fn new_shading_rate_image(logical: Arc<Logical>, width: u32, height: u32) -> Result<Self> {
        let mut image = Self::new_texture_as(logical, &TextureDesc::d2(width, height, crate::SHADING_RATE_IMAGE_FORMAT), None, true)?;
        image.shading_rate = true;
        Ok(image)
    }

    /// `new_texture`; `shading_rate`: for `new_shading_rate_image`.
    fn new_texture_as(logical: Arc<Logical>, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>, shading_rate: bool) -> Result<Self> {
        let err: fn(String) -> Error = match desc.dimension {
            TextureDimension::D1 => Error::Texture1D,
            TextureDimension::D2 => Error::Texture2D,
            TextureDimension::D3 => Error::Texture3D,
        };
        let typed = dxgi_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        if desc.sparse && !logical.tiled_resources {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let (dimension, depth_or_array) = match desc.dimension {
            TextureDimension::D1 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, desc.slices),
            TextureDimension::D2 => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, desc.slices),
            TextureDimension::D3 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, desc.depth),
        };
        let depth = desc.format.is_depth();
        // Depth and mutable textures are typeless, so they can be depth targets and SRVs (depth
        // read through its depth-plane format), or viewed in every format of their family. The
        // views of the texture itself use `format`.
        let resource_format = typeless(desc.format, desc.mutable_format).unwrap_or(typed);
        let format = if depth { plane_srv_format(desc.format, Plane::Depth).unwrap_or(typed) } else { typed };
        // UAV and render target flags from the caps of the format, or of any family member a
        // view may use with `mutable_format`.
        let caps: Vec<FormatCaps> = Format::ALL
            .iter()
            .filter(|f| **f == desc.format || (desc.mutable_format && f.view_family() == desc.format.view_family()))
            .map(|f| format_caps(&logical, *f))
            .collect();
        // D3D12 forbids simultaneous access on depth-stencil and planar resources (and sparse
        // textures keep explicit states): their state persists across lists. Block-compressed
        // textures keep simultaneous access, so bindless heaps can hold them.
        // Multisampled textures are targets only: no UAVs and no simultaneous access (D3D12
        // refuses both), so they keep explicit states too.
        let multisampled = desc.samples > 1;
        let explicit_states = desc.sparse || depth || desc.format.is_planar() || multisampled || shading_rate;
        let mut flags = if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else { D3D12_RESOURCE_FLAG_NONE };
        if caps.iter().any(|c| c.storage) && !multisampled {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
        if multisampled && !depth {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        }
        if !explicit_states {
            // Lets COMMON textures be implicitly promoted to UNORDERED_ACCESS (and back).
            flags |= D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
            if desc.dimension != TextureDimension::D3 && caps.iter().any(|c| c.render) {
                flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
            }
        }
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Alignment: 0,
            Width: desc.width as u64,
            Height: desc.height,
            DepthOrArraySize: depth_or_array as u16,
            MipLevels: desc.mips.max(1) as u16,
            Format: resource_format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: desc.samples.max(1), Quality: 0 },
            Layout: if desc.sparse { D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE } else { D3D12_TEXTURE_LAYOUT_UNKNOWN },
            Flags: flags,
        };
        // The layout (size, row pitch) is that of one sample: what a resolved copy of it takes.
        let (footprint, row_pitch, size) = texture_layout(&logical, desc, &D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..rdesc });
        let alloc = unsafe { logical.device.GetResourceAllocationInfo(0, &[rdesc]) };
        if alloc.SizeInBytes == u64::MAX {
            return Err(err("invalid texture description (format/size not supported)".into()));
        }
        let mut heaps = Vec::new();
        let placement = if desc.sparse {
            Placement::Reserved
        } else if let Some((h, offset)) = heap {
            let dh = heap_of(h)?;
            if !Arc::ptr_eq(&dh.logical, &logical) {
                return Err(err("Cannot use heap from a different device".into()));
            }
            if dh.heap_type != HeapType::Default {
                return Err(err("Unsupported heap type".into()));
            }
            if offset + alloc.SizeInBytes > dh.size {
                return Err(err(format!(
                    "supplied heap is not big enough for the resource size: (offset {offset}) {} (required {})",
                    dh.size, alloc.SizeInBytes
                )));
            }
            heaps.push(h.clone());
            Placement::Placed(dh, offset)
        } else if desc.shared {
            Placement::Shared
        } else {
            Placement::Committed(HeapType::Default)
        };
        let resource = unsafe { create(&logical, &rdesc, D3D12_RESOURCE_STATE_COMMON, placement) }.map_err(|e| logical.or_lost(err(format!("Unable to create ID3D12Resource: {e}"))))?;
        let tiles = if desc.sparse { tiling(&logical, &resource) } else { TileInfo::default() };
        Ok(Self {
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: alloc.SizeInBytes, row_pitch, heap_type: HeapType::Default },
            footprint,
            tiles,
            explicit_states,
            uav: flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            format,
            resource,
            logical,
            heaps: Mutex::new(heaps),
            view: None,
            buffer_view: None,
            persistent: std::sync::OnceLock::new(),
            shading_rate: false,
        })
    }

    pub(crate) fn is_buffer(&self) -> bool {
        self.info.buffer.is_some()
    }

    /// Where the descriptors of this buffer start in its `ID3D12Resource`: a buffer view's
    /// offset, 0 otherwise.
    pub(crate) fn buffer_offset(&self) -> u64 {
        self.buffer_view.as_ref().map_or(0, |(v, _)| v.offset)
    }

    /// Copy layout of subresource `sub` (D3D12's index, see `subresource`).
    fn subresource_footprint(&self, sub: u32) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        let desc = unsafe { self.resource.GetDesc() };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        unsafe { self.logical.device.GetCopyableFootprints(&desc, sub, 1, 0, Some(&mut footprint), None, None, None) };
        footprint
    }

    /// The core's layout of `mip` of `plane` (the copy footprints follow it).
    fn copy_layout(&self, mip: u32, plane: Plane) -> Option<crate::layout::SubresourceLayout> {
        crate::layout::plane_layout(&self.info.texture?, mip, plane, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT).ok()
    }

    /// D3D12's subresource index of `mip`, `slice` and plane slice `plane` of this texture.
    pub(crate) fn subresource(&self, mip: u32, slice: u32, plane: u32) -> u32 {
        crate::tracker::subresource(mip, slice, plane, self.info.mips(), self.info.slices())
    }

    /// The plane slice of `plane` (0 for single-plane formats).
    fn plane_index(&self, plane: Plane) -> u32 {
        self.info.texture.and_then(|t| t.format.resolve_plane(plane).ok()).map_or(0, |(i, _)| i)
    }

    /// The texture this resource shows: the viewed texture's desc for a view.
    fn texture_desc(&self) -> Option<TextureDesc> {
        match &self.view {
            Some((_, parent)) => parent.info().texture,
            None => self.info.texture,
        }
    }

    /// The format of the texture (of the viewed texture for a view): what depth rules read.
    pub(crate) fn texture_format(&self) -> Option<Format> {
        self.texture_desc().map(|t| t.format)
    }

    /// What a descriptor of this resource shows: the view, or the whole texture
    /// (`ViewDesc::new()`). `None` for buffers and for a whole NV12 texture.
    fn resolved(&self) -> Option<(TextureDesc, ResolvedView)> {
        let t = self.texture_desc()?;
        match &self.view {
            Some((v, _)) => Some((t, v.clone())),
            None => crate::view::resolve_view(&t, &ViewDesc::new()).ok().map(|v| (t, v)),
        }
    }

    /// SRV and UAV dimensions: an array view, or a view of one later slice (D3D12's non-array
    /// descriptors show slice 0 only).
    fn shader_array(t: &TextureDesc, v: &ResolvedView) -> bool {
        t.dimension != TextureDimension::D3 && (v.array || v.slices.start > 0)
    }

    /// SRV of a texture (or view): its mips, slices and plane, in `format`. Stencil-plane views
    /// read stencil in `.r` (G into R, then 0, 0, 1).
    pub(crate) fn texture_srv_desc(&self) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
        let (t, v) = self.resolved()?;
        let (mip, levels, first, size, plane) = (v.mips.start, v.mips.len() as u32, v.slices.start, v.slices.len() as u32, v.plane_index);
        let mapping = if v.plane == Plane::Stencil { STENCIL_TO_R } else { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: self.format, Shader4ComponentMapping: mapping, ..Default::default() };
        if t.samples > 1 {
            // `Texture2DMS`, or `Texture2DMSArray` of the view's slices: one mip.
            if Self::shader_array(&t, &v) {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: first, ArraySize: size };
            } else {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
            }
            return Some(desc);
        }
        if v.cube {
            // `TextureCube` (the first cube of the texture, `view` checked) or `TextureCubeArray`
            if v.array {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                desc.Anonymous.TextureCubeArray =
                    D3D12_TEXCUBE_ARRAY_SRV { MostDetailedMip: mip, MipLevels: levels, First2DArrayFace: first, NumCubes: size / 6, ResourceMinLODClamp: 0.0 };
            } else {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MostDetailedMip: mip, MipLevels: levels, ResourceMinLODClamp: 0.0 };
            }
            return Some(desc);
        }
        match (t.dimension, Self::shader_array(&t, &v)) {
            (TextureDimension::D1, false) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV { MostDetailedMip: mip, MipLevels: levels, ResourceMinLODClamp: 0.0 };
            }
            (TextureDimension::D1, true) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MostDetailedMip: mip, MipLevels: levels, FirstArraySlice: first, ArraySize: size, ResourceMinLODClamp: 0.0 };
            }
            (TextureDimension::D2, false) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: levels, PlaneSlice: plane, ResourceMinLODClamp: 0.0 };
            }
            (TextureDimension::D2, true) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray =
                    D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: mip, MipLevels: levels, FirstArraySlice: first, ArraySize: size, PlaneSlice: plane, ResourceMinLODClamp: 0.0 };
            }
            (TextureDimension::D3, _) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV { MostDetailedMip: mip, MipLevels: levels, ResourceMinLODClamp: 0.0 };
            }
        }
        Some(desc)
    }

    /// UAV of a texture (or view): its first mip, its slices and plane, in `format`.
    pub(crate) fn texture_uav_desc(&self) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
        let (t, v) = self.resolved()?;
        let (mip, first, size, plane) = (v.mips.start, v.slices.start, v.slices.len() as u32, v.plane_index);
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: self.format, ..Default::default() };
        match (t.dimension, Self::shader_array(&t, &v)) {
            (TextureDimension::D1, false) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_UAV { MipSlice: mip };
            }
            (TextureDimension::D1, true) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: first, ArraySize: size };
            }
            (TextureDimension::D2, false) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_UAV { MipSlice: mip, PlaneSlice: plane };
            }
            (TextureDimension::D2, true) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: first, ArraySize: size, PlaneSlice: plane };
            }
            (TextureDimension::D3, _) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: mip, FirstWSlice: 0, WSize: t.mip_extent(mip)[2] };
            }
        }
        Some(desc)
    }

    /// (mip, first slice, slice count) of a target view: the view's first mip and its slices,
    /// or only its first slice (`one_slice`: a pass draws into one).
    fn target_range(v: &ResolvedView, one_slice: bool) -> (u32, u32, u32) {
        (v.mips.start, v.slices.start, if one_slice { 1 } else { v.slices.len() as u32 })
    }

    /// RTV of a texture (or view) in `format`: its first mip, and its slices or only the first.
    pub(crate) fn texture_rtv_desc(&self, one_slice: bool) -> Option<D3D12_RENDER_TARGET_VIEW_DESC> {
        let (t, v) = self.resolved()?;
        let (mip, first, size) = Self::target_range(&v, one_slice);
        let mut desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: self.format, ..Default::default() };
        if t.samples > 1 {
            if t.slices > 1 {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV { FirstArraySlice: first, ArraySize: size };
            } else {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
            }
            return Some(desc);
        }
        match (t.dimension, t.slices > 1) {
            (TextureDimension::D1, false) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
            }
            (TextureDimension::D1, true) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: first, ArraySize: size };
            }
            (TextureDimension::D2, false) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
            }
            (TextureDimension::D2, true) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: first, ArraySize: size, PlaneSlice: 0 };
            }
            (TextureDimension::D3, _) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
            }
        }
        Some(desc)
    }

    /// DSV of a depth texture (or view) in `dsv_format`: its first mip, and its slices or only
    /// the first.
    pub(crate) fn texture_dsv_desc(&self, one_slice: bool) -> Option<D3D12_DEPTH_STENCIL_VIEW_DESC> {
        let (t, v) = self.resolved()?;
        let (mip, first, size) = Self::target_range(&v, one_slice);
        let mut desc = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: dsv_format(t.format)?, Flags: D3D12_DSV_FLAG_NONE, ..Default::default() };
        if t.samples > 1 {
            if t.slices > 1 {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV { FirstArraySlice: first, ArraySize: size };
            } else {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS;
            }
            return Some(desc);
        }
        match (t.dimension, t.slices > 1) {
            (TextureDimension::D1, false) => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_DSV { MipSlice: mip };
            }
            (TextureDimension::D1, true) => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: first, ArraySize: size };
            }
            (_, false) => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: mip };
            }
            (_, true) => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: first, ArraySize: size };
            }
        }
        Some(desc)
    }

    fn with_map<R>(&self, read: Option<(u64, u64)>, f: impl FnOnce(*mut u8) -> R) -> Result<R> {
        let mut ptr = std::ptr::null_mut();
        let range = read.map(|(begin, end)| D3D12_RANGE { Begin: begin as usize, End: end as usize });
        unsafe {
            self.resource
                .Map(0, Some(range.as_ref().map_or(&D3D12_RANGE::default() as *const _, |r| r as *const _)), Some(&mut ptr))
                .map_err(hr("Unable to Map ID3D12Resource"))?;
        }
        let r = f(ptr as *mut u8);
        unsafe { self.resource.Unmap(0, None) };
        Ok(r)
    }
}

impl ResourceImpl for D3d12Resource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        if self.info.heap_type == HeapType::Readback {
            return Err(Error::Value("cannot upload to a HEAP_READBACK resource".into()));
        }
        self.with_map(None, |p| unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset as usize), data.len()) })
    }
    fn map(&self) -> Result<*mut u8> {
        if self.info.buffer.is_some_and(|b| b.sparse) {
            return Err(Error::Unsupported("mapped sparse buffers".into()));
        }
        if let Some(p) = self.persistent.get() {
            return Ok(*p as *mut u8);
        }
        // Mapped once and left mapped (allowed for Upload and Readback heaps); releasing the
        // resource unmaps it. A null read range: the whole resource may be read.
        let mut ptr = std::ptr::null_mut();
        unsafe { self.resource.Map(0, None, Some(&mut ptr)) }.map_err(hr("Unable to Map ID3D12Resource"))?;
        Ok(*self.persistent.get_or_init(|| ptr as usize) as *mut u8)
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.read_uninit(offset, crate::backend::as_uninit(out))
    }
    fn read_uninit(&self, offset: u64, out: &mut [std::mem::MaybeUninit<u8>]) -> Result<()> {
        self.with_map(Some((offset, offset + out.len() as u64)), |p| unsafe {
            std::ptr::copy_nonoverlapping(p.add(offset as usize), out.as_mut_ptr().cast(), out.len())
        })
    }

    fn tiles(&self) -> TileInfo {
        self.tiles
    }

    fn row_alignment(&self) -> u32 {
        D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
    }

    fn is_view(&self) -> bool {
        self.view.is_some() || self.buffer_view.is_some()
    }

    fn export_shared(&self) -> Result<crate::SharedMemory> {
        // GENERIC_ALL: the importer reads and writes.
        let handle = unsafe { self.logical.device.CreateSharedHandle(&self.resource, None, 0x1000_0000, windows::core::PCWSTR::null()) }
            .map_err(|e| self.logical.or_lost(Error::Backend(format!("unable to create a shared handle of the ID3D12Resource: {e}"))))?;
        Ok(crate::SharedMemory {
            handle_type: crate::SHARED_HANDLE_D3D12_RESOURCE,
            handle: handle.0 as usize as u64,
            size: self.info.heap_size,
            offset: 0,
            dedicated: 1,
            memory_type: u32::MAX,
            ..Default::default()
        })
    }

    fn export_native(&self) -> Result<crate::NativeResource> {
        let sparse = self.info.buffer.is_some_and(|b| b.sparse) || self.info.texture.is_some_and(|t| t.sparse);
        if sparse || self.is_view() || !self.heaps.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            return Err(Error::Unsupported("exporting a view, or a heap-placed or sparse D3D12 resource".into()));
        }
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [self.resource.as_raw() as usize as u64, 0], offset: 0, state: crate::NATIVE_STATE_COMMON })
    }

    fn is_shading_rate_image(&self) -> bool {
        self.shading_rate
    }

    fn can_be_target(&self) -> bool {
        let flags = unsafe { self.resource.GetDesc() }.Flags;
        self.info.texture.is_some() && (flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0)) != 0
    }

    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view.as_ref().map(|(v, texture)| (texture, v))
    }

    fn set_label(&self, label: &str) {
        // A view shares its texture's ID3D12Resource: naming it would rename the texture.
        if !self.is_view() {
            set_name(&self.resource, label);
        }
    }

    fn debug_native_label(&self) -> Option<String> {
        // A view has no object of its own (see `set_label`).
        if self.is_view() {
            return None;
        }
        get_name(&self.resource)
    }

    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let t = self.info.texture.ok_or_else(|| Error::Value("views are views of textures".into()))?;
        if v.cube && !v.array && v.slices.start > 0 {
            // D3D12's TEXTURECUBE descriptors show the texture's first cube only.
            return Err(Error::Unsupported("a D3D12 TextureCube view of a later cube: view it as a cube array of one cube (with_array(true), TextureCubeArray)".into()));
        }
        let info = crate::view::view_info(&self.info, v, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let footprint = self.subresource_footprint(self.subresource(v.mips.start, v.slices.start, v.plane_index));
        // The format its descriptors use: the plane's SRV format for plane (and depth) views.
        let format = if v.plane != Plane::All || t.format.is_depth() {
            plane_srv_format(t.format, if v.plane == Plane::All { Plane::Depth } else { v.plane })
        } else {
            dxgi_format(v.format)
        };
        let format = format.ok_or_else(|| Error::Value(format!("{:?} has no D3D12 view format", v.format)))?;
        Ok(Arc::new(D3d12Resource {
            logical: self.logical.clone(),
            resource: self.resource.clone(),
            format,
            footprint,
            info,
            tiles: TileInfo::default(),
            explicit_states: self.explicit_states,
            uav: self.uav,
            heaps: Mutex::new(Vec::new()),
            view: Some((v.clone(), this.clone())),
            buffer_view: None,
            persistent: std::sync::OnceLock::new(),
            shading_rate: false,
        }))
    }

    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, v: &ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        if !self.is_buffer() || self.buffer_view.is_some() {
            return Err(Error::Value("buffer views are views of buffers".into()));
        }
        // The descriptors of a typed view read its own format.
        let format = match v.format {
            Some(f) => dxgi_format(f).ok_or_else(|| Error::Value(format!("{f:?} has no D3D12 format")))?,
            None => DXGI_FORMAT_UNKNOWN,
        };
        Ok(Arc::new(D3d12Resource {
            logical: self.logical.clone(),
            resource: self.resource.clone(),
            format,
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
            info: crate::view::buffer_view_info(&self.info, v),
            tiles: TileInfo::default(),
            explicit_states: false,
            uav: self.uav,
            heaps: Mutex::new(Vec::new()),
            view: None,
            buffer_view: Some((*v, this.clone())),
            persistent: std::sync::OnceLock::new(),
            shading_rate: false,
        }))
    }

    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &ResolvedBufferView)> {
        self.buffer_view.as_ref().map(|(v, buffer)| (buffer, v))
    }

    fn bind_tile(&self, x: u32, y: u32, z: u32, heap: Option<(&Arc<dyn HeapImpl>, u64)>, slice: u32) -> Result<()> {
        self.bind_tile_impl(x, y, z, heap, slice)
    }

    fn bind_tiles_submit(&self, tiles: &[TileMappingImpl<'_>]) -> Result<Arc<dyn FenceImpl>> {
        let t = self.tiles;
        if t.tiles_x == 0 {
            return Err(Error::Value("Not a sparsed Resource".into()));
        }
        // One UpdateTileMappings per heap (and one for the unmapped tiles), in a single queue
        // operation: (heap, coordinates, offsets in 64KB tiles).
        let mut groups: Vec<(Option<ID3D12Heap>, Vec<D3D12_TILED_RESOURCE_COORDINATE>, Vec<u32>)> = Vec::new();
        for m in tiles {
            if m.x >= t.tiles_x || m.y >= t.tiles_y || m.z >= t.tiles_z || m.slice >= self.info.slices() {
                return Err(Error::Value(format!(
                    "Tile ({}, {}, {}) slice {} is out of bounds (tiles_x: {}, tiles_y: {}, tiles_z: {})",
                    m.x, m.y, m.z, m.slice, t.tiles_x, t.tiles_y, t.tiles_z
                )));
            }
            let (heap, offset) = match m.heap {
                Some((h, offset)) => {
                    let dh = heap_of(h)?;
                    if offset >= dh.size || offset % D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64 != 0 {
                        return Err(Error::Value(format!("Invalid heap offset ({offset}) (heap size {}, tiles of 64KB)", dh.size)));
                    }
                    self.heaps.lock().unwrap().push(h.clone());
                    (Some(dh.heap.clone()), (offset / D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64) as u32)
                }
                None => (None, 0),
            };
            let coordinate = D3D12_TILED_RESOURCE_COORDINATE { X: m.x, Y: m.y, Z: m.z, Subresource: m.slice };
            match groups.iter_mut().find(|g| g.0 == heap) {
                Some(g) => {
                    g.1.push(coordinate);
                    g.2.push(offset);
                }
                None => groups.push((heap, vec![coordinate], vec![offset])),
            }
        }
        let value = self.logical.queue_op(|queue| unsafe {
            for (heap, coordinates, offsets) in &groups {
                let n = coordinates.len();
                let sizes = vec![D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() }; n];
                let flags = vec![if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL }; n];
                let counts = vec![1u32; n];
                queue.UpdateTileMappings(
                    &self.resource,
                    n as u32,
                    Some(coordinates.as_ptr()),
                    Some(sizes.as_ptr()),
                    heap.as_ref(),
                    n as u32,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        })?;
        Ok(Arc::new(super::D3d12Fence { logical: self.logical.clone(), queue: crate::stamps::MAIN, value, keep: Vec::new() }))
    }
}

impl D3d12Resource {
    /// The copy location and placed footprint of `mip`, `slice` and `plane` of this texture.
    /// GetCopyableFootprints is block- and plane-aware: rows of blocks, texels rounded to the
    /// block, the plane's own size and format (D24S8: 4 bytes per depth texel, 1 per stencil).
    fn copy_subresource(&self, mip: u32, slice: u32, plane: Plane) -> (u32, D3D12_SUBRESOURCE_FOOTPRINT) {
        let sub = self.subresource(mip, slice, self.plane_index(plane));
        let mut footprint = if sub == 0 { self.footprint.Footprint } else { self.subresource_footprint(sub).Footprint };
        let layout = self.copy_layout(mip, plane).expect("copies of textures");
        let pitch = layout.row_pitch;
        // Planar footprints (NV12, depth-stencil) come with 512-byte rows; the buffer holds the
        // core's layout (rows of 256), which fit in them.
        if self.info.texture.is_some_and(|t| d3d12_planar(t.format)) {
            debug_assert!(footprint.RowPitch >= pitch, "the core's layout of mip {mip}, {plane:?}: row pitch {pitch} (D3D12's {} is smaller)", footprint.RowPitch);
            debug_assert!(
                footprint.Width == layout.width && footprint.Height == layout.height,
                "the core's layout of mip {mip}, {plane:?}: {}x{} ({}x{} given)",
                layout.width,
                layout.height,
                footprint.Width,
                footprint.Height
            );
        } else {
            debug_assert!(footprint.RowPitch == pitch, "the core's layout of mip {mip}, {plane:?}: row pitch {pitch} ({} given)", footprint.RowPitch);
        }
        footprint.RowPitch = pitch;
        (sub, footprint)
    }

    /// Record a validated copy to `dst` (both in the copy states already). The core never
    /// passes `Plane::All` for a multi-plane texture.
    pub(crate) unsafe fn record_copy(&self, list: &ID3D12GraphicsCommandList, dst: &D3d12Resource, copy: ResolvedCopy) {
        let index = |resource: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
            pResource: weak(resource),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        };
        let placed = |resource: &ID3D12Resource, offset: u64, footprint: D3D12_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
            pResource: weak(resource),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, Footprint: footprint } },
        };
        unsafe {
            match copy {
                ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } => {
                    list.CopyBufferRegion(&dst.resource, dst_offset, &self.resource, src_offset, size);
                }
                ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane } => {
                    let (sub, footprint) = dst.copy_subresource(dst_mip, dst_slice, dst_plane);
                    list.CopyTextureRegion(&index(&dst.resource, sub), 0, 0, 0, &placed(&self.resource, src_offset, footprint), None);
                }
                ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane } => {
                    let (sub, footprint) = self.copy_subresource(src_mip, src_slice, src_plane);
                    list.CopyTextureRegion(&placed(&dst.resource, dst_offset, footprint), 0, 0, 0, &index(&self.resource, sub), None);
                }
                ResolvedCopy::TextureToTexture { src, dst: at, extent, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane } => {
                    let from = index(&self.resource, self.subresource(src_mip, src_slice, self.plane_index(src_plane)));
                    let to = index(&dst.resource, dst.subresource(dst_mip, dst_slice, dst.plane_index(dst_plane)));
                    // The box is in texels of the plane. The core keeps it block-aligned or
                    // ending at the mip edge; D3D12 wants the edge of a block-compressed mip at
                    // its physical size, rounded up to the block.
                    let (bw, bh) = self.info.texture.map_or((1, 1), |t| t.format.resolve_plane(src_plane).map_or(t.format, |(_, p)| p.format).block_extent());
                    let b = D3D12_BOX {
                        left: src[0],
                        top: src[1],
                        front: src[2],
                        right: (src[0] + extent[0]).next_multiple_of(bw),
                        bottom: (src[1] + extent[1]).next_multiple_of(bh),
                        back: src[2] + extent[2],
                    };
                    // Depth-stencil copies take no source box: the core keeps them to whole subresources.
                    let depth = self.info.texture.is_some_and(|t| t.format.is_depth() || t.format.has_stencil());
                    list.CopyTextureRegion(&to, at[0], at[1], at[2], &from, if depth { None } else { Some(&b) });
                }
            }
        }
    }

    fn bind_tile_impl(&self, x: u32, y: u32, z: u32, heap: Option<(&Arc<dyn HeapImpl>, u64)>, slice: u32) -> Result<()> {
        let t = self.tiles;
        if t.tiles_x == 0 {
            return Err(Error::Value("Not a sparsed Resource".into()));
        }
        if x >= t.tiles_x || y >= t.tiles_y || z >= t.tiles_z {
            return Err(Error::Value(format!(
                "Tile ({x}, {y}, {z}) is out of bounds (tiles_x: {}, tiles_y: {}, tiles_z: {})",
                t.tiles_x, t.tiles_y, t.tiles_z
            )));
        }
        let mut heap_ref = None;
        let mut offset_in_tiles = 0u32;
        if let Some((h, offset)) = heap {
            let dh = heap_of(h)?;
            if offset >= dh.size {
                return Err(Error::Value(format!("Invalid heap offset ({offset}) (heap size {})", dh.size)));
            }
            // UpdateTileMappings counts heap offsets in 64KB tiles.
            offset_in_tiles = (offset / D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64) as u32;
            heap_ref = Some(&dh.heap);
            self.heaps.lock().unwrap().push(h.clone());
        }
        let coordinate = D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: y, Z: z, Subresource: slice };
        let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
        let flags = if heap_ref.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
        let counts = 1u32;
        unsafe {
            let _q = self.logical.queue_lock.hold();
            self.logical.main().queue.UpdateTileMappings(
                &self.resource,
                1,
                Some(&coordinate),
                Some(&size),
                heap_ref,
                1,
                Some(&flags),
                Some(&offset_in_tiles),
                Some(&counts),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        // The mapping runs on the main queue, and work on any queue may use the tile (spec
        // 2026-12-02-async-queues §4.4).
        self.logical.flush_all()
    }
}
