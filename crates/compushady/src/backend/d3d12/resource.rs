use std::any::Any;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::{Logical, dxgi_format, hr};
use crate::backend::{FenceImpl, HeapImpl, ResourceImpl, ResourceInfo, TileInfo, TileMappingImpl};
use crate::copy::ResolvedCopy;
use crate::types::*;
use crate::{Error, Result};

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
}

pub struct D3d12Resource {
    pub(crate) logical: Arc<Logical>,
    pub(crate) resource: ID3D12Resource,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    info: ResourceInfo,
    tiles: TileInfo,
    /// Textures without simultaneous access (sparse, depth) do not decay to COMMON after a
    /// submission: they get explicit COMMON <-> X transitions around every use.
    pub(crate) explicit_states: bool,
    /// Heaps this resource is (partially) placed in, kept alive.
    heaps: Mutex<Vec<Arc<dyn HeapImpl>>>,
    /// Set on mip views: the level they show (and the texture they view, kept alive).
    pub(crate) mip: Option<(u32, Arc<dyn ResourceImpl>)>,
}

unsafe impl Send for D3d12Resource {}
unsafe impl Sync for D3d12Resource {}

/// Borrow a COM pointer into a descriptor struct field without touching its refcount.
pub(crate) fn weak(r: &ID3D12Resource) -> ManuallyDrop<Option<ID3D12Resource>> {
    unsafe { std::mem::transmute_copy(r) }
}

/// Whether `format` can be a render target on this device.
fn supports_render_target(logical: &Logical, format: DXGI_FORMAT) -> bool {
    let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    let ok = unsafe { logical.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut data as *mut _ as *mut _, std::mem::size_of_val(&data) as u32) };
    ok.is_ok() && (data.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0) != 0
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
    Placed(&'a D3d12Heap, u64),
    Reserved,
}

unsafe fn create(logical: &Logical, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, placement: Placement<'_>) -> windows::core::Result<ID3D12Resource> {
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        match placement {
            Placement::Committed(t) => logical.device.CreateCommittedResource(&heap_properties(t), D3D12_HEAP_FLAG_NONE, desc, state, None, &mut resource)?,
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

impl D3d12Resource {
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
        } else {
            Placement::Committed(desc.heap_type)
        };
        let resource = unsafe { create(&logical, &rdesc, state, placement) }.map_err(|e| Error::Buffer(format!("Unable to create ID3D12Resource: {e}")))?;
        let tiles = if desc.sparse { tiling(&logical, &resource) } else { TileInfo::default() };
        Ok(Self {
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: alloc.SizeInBytes, row_pitch: 0, heap_type: desc.heap_type },
            tiles,
            explicit_states: false,
            format,
            resource,
            logical,
            heaps: Mutex::new(heaps),
            mip: None,
        })
    }

    pub fn new_texture(logical: Arc<Logical>, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        let err: fn(String) -> Error = match desc.dimension {
            TextureDimension::D1 => Error::Texture1D,
            TextureDimension::D2 => Error::Texture2D,
            TextureDimension::D3 => Error::Texture3D,
        };
        let format = dxgi_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        if desc.sparse && !logical.tiled_resources {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let (dimension, depth_or_array) = match desc.dimension {
            TextureDimension::D1 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, desc.slices),
            TextureDimension::D2 => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, desc.slices),
            TextureDimension::D3 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, desc.depth),
        };
        let depth = desc.format.is_depth();
        // Depth textures are typeless (R32), so they can be both depth targets and SRVs
        // (viewed as R32_FLOAT); they cannot be UAVs nor simultaneous-access.
        let (format, resource_format) = if depth { (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS) } else { (format, format) };
        let mut flags = if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
        if !desc.sparse && !depth {
            // Lets COMMON textures be implicitly promoted to UNORDERED_ACCESS (and back).
            flags |= D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
            if desc.dimension != TextureDimension::D3 && supports_render_target(&logical, format) {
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
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: if desc.sparse { D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE } else { D3D12_TEXTURE_LAYOUT_UNKNOWN },
            Flags: flags,
        };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        unsafe { logical.device.GetCopyableFootprints(&rdesc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total)) };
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
        } else {
            Placement::Committed(HeapType::Default)
        };
        let resource = unsafe { create(&logical, &rdesc, D3D12_RESOURCE_STATE_COMMON, placement) }.map_err(|e| err(format!("Unable to create ID3D12Resource: {e}")))?;
        let tiles = if desc.sparse { tiling(&logical, &resource) } else { TileInfo::default() };
        Ok(Self {
            info: ResourceInfo {
                texture: Some(*desc),
                buffer: None,
                size: total,
                heap_size: alloc.SizeInBytes,
                row_pitch: footprint.Footprint.RowPitch,
                heap_type: HeapType::Default,
            },
            footprint,
            tiles,
            explicit_states: desc.sparse || desc.format.is_depth(),
            format,
            resource,
            logical,
            heaps: Mutex::new(heaps),
            mip: None,
        })
    }

    pub(crate) fn is_buffer(&self) -> bool {
        self.info.buffer.is_some()
    }

    /// Copy layout of subresource `sub` (mip + slice * mips).
    fn subresource_footprint(&self, sub: u32) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        let desc = unsafe { self.resource.GetDesc() };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        unsafe { self.logical.device.GetCopyableFootprints(&desc, sub, 1, 0, Some(&mut footprint), None, None, None) };
        footprint
    }

    fn subresource(&self, slice: u32, mip: u32) -> u32 {
        mip + slice * self.info.mips()
    }

    /// (most detailed mip, mip count) a shader view of this resource shows.
    fn view_mips(&self) -> (u32, u32) {
        match &self.mip {
            Some((m, _)) => (*m, 1),
            None => (0, self.info.mips()),
        }
    }

    /// SRV of a texture: `None` lets D3D12 view the whole resource (all mips and slices).
    pub(crate) fn texture_srv_desc(&self) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
        let t = self.info.texture?;
        if self.mip.is_none() {
            return None;
        }
        let (most_detailed, levels) = self.view_mips();
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: self.format, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
        match (t.dimension, t.slices > 1) {
            (TextureDimension::D1, false) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV { MostDetailedMip: most_detailed, MipLevels: levels, ..Default::default() };
            }
            (TextureDimension::D1, true) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MostDetailedMip: most_detailed, MipLevels: levels, ArraySize: t.slices, ..Default::default() };
            }
            (TextureDimension::D2, false) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: most_detailed, MipLevels: levels, ..Default::default() };
            }
            (TextureDimension::D2, true) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: most_detailed, MipLevels: levels, ArraySize: t.slices, ..Default::default() };
            }
            (TextureDimension::D3, _) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV { MostDetailedMip: most_detailed, MipLevels: levels, ..Default::default() };
            }
        }
        Some(desc)
    }

    /// UAV of a texture: `None` lets D3D12 view mip 0 of the whole resource.
    pub(crate) fn texture_uav_desc(&self) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
        let t = self.info.texture?;
        let (mip, _) = self.view_mips();
        if self.mip.is_none() {
            return None;
        }
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: self.format, ..Default::default() };
        match (t.dimension, t.slices > 1) {
            (TextureDimension::D1, false) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_UAV { MipSlice: mip };
            }
            (TextureDimension::D1, true) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: 0, ArraySize: t.slices };
            }
            (TextureDimension::D2, false) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_UAV { MipSlice: mip, PlaneSlice: 0 };
            }
            (TextureDimension::D2, true) => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: 0, ArraySize: t.slices, PlaneSlice: 0 };
            }
            (TextureDimension::D3, _) => {
                let depth = t.mip_extent(mip)[2];
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: mip, FirstWSlice: 0, WSize: depth };
            }
        }
        Some(desc)
    }

    /// RTV of a 2D texture: `None` lets D3D12 view mip 0 of the whole resource.
    pub(crate) fn texture_rtv_desc(&self) -> Option<D3D12_RENDER_TARGET_VIEW_DESC> {
        let t = self.info.texture?;
        let (mip, _) = self.view_mips();
        if self.mip.is_none() {
            return None;
        }
        let mut desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: self.format, ..Default::default() };
        if t.slices > 1 {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: 0, ArraySize: t.slices, PlaneSlice: 0 };
        } else {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            desc.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
        }
        Some(desc)
    }

    fn map<R>(&self, read: Option<(u64, u64)>, f: impl FnOnce(*mut u8) -> R) -> Result<R> {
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
        self.map(None, |p| unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset as usize), data.len()) })
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.map(Some((offset, offset + out.len() as u64)), |p| unsafe {
            std::ptr::copy_nonoverlapping(p.add(offset as usize), out.as_mut_ptr(), out.len())
        })
    }

    fn copy_to(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<()> {
        self.copy_to_submit(dst, copy)?.wait()
    }

    fn copy_to_submit(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<Arc<dyn crate::backend::FenceImpl>> {
        let dst = dst.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Resource object".into()))?;
        let copy = *copy;
        let mut before = Vec::new();
        let mut after = Vec::new();
        let same = self.resource == dst.resource;
        if self.explicit_states {
            let state = if same { D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_COPY_DEST } else { D3D12_RESOURCE_STATE_COPY_SOURCE };
            before.push(transition(&self.resource, D3D12_RESOURCE_STATE_COMMON, state));
            after.push(transition(&self.resource, state, D3D12_RESOURCE_STATE_COMMON));
        }
        if dst.explicit_states && !same {
            before.push(transition(&dst.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST));
            after.push(transition(&dst.resource, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON));
        }
        let value = self.logical.submit_async(|list| unsafe {
            if !before.is_empty() {
                list.ResourceBarrier(&before);
            }
            self.record_copy(list, dst, copy);
            if !after.is_empty() {
                list.ResourceBarrier(&after);
            }
            Ok(())
        })?;
        Ok(Arc::new(super::D3d12Fence { logical: self.logical.clone(), value }))
    }

    fn tiles(&self) -> TileInfo {
        self.tiles
    }

    fn row_alignment(&self) -> u32 {
        D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
    }

    fn is_view(&self) -> bool {
        self.mip.is_some()
    }

    fn mip_view(&self, this: &Arc<dyn ResourceImpl>, mip: u32) -> Result<Arc<dyn ResourceImpl>> {
        let t = self.info.texture.ok_or_else(|| Error::Value("mip views are views of textures".into()))?;
        let [width, height, depth] = t.mip_extent(mip);
        let footprint = self.subresource_footprint(self.subresource(0, mip));
        Ok(Arc::new(D3d12Resource {
            logical: self.logical.clone(),
            resource: self.resource.clone(),
            format: self.format,
            footprint,
            info: ResourceInfo {
                texture: Some(TextureDesc { width, height, depth, mips: 1, ..t }),
                buffer: None,
                size: self.info.mip_size(mip, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                heap_size: 0,
                row_pitch: footprint.Footprint.RowPitch,
                heap_type: HeapType::Default,
            },
            tiles: TileInfo::default(),
            explicit_states: self.explicit_states,
            heaps: Mutex::new(Vec::new()),
            mip: Some((mip, this.clone())),
        }))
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
        Ok(Arc::new(super::D3d12Fence { logical: self.logical.clone(), value }))
    }
}

impl D3d12Resource {
    unsafe fn record_copy(&self, list: &ID3D12GraphicsCommandList, dst: &D3d12Resource, copy: ResolvedCopy) {
        unsafe {
            match copy {
                ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } => {
                    list.CopyBufferRegion(&dst.resource, dst_offset, &self.resource, src_offset, size);
                }
                ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip } => {
                    let sub = dst.subresource(dst_slice, dst_mip);
                    let footprint = if sub == dst_slice && dst_mip == 0 { dst.footprint.Footprint } else { dst.subresource_footprint(sub).Footprint };
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(&self.resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: src_offset, Footprint: footprint } },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(&dst.resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &src, None);
                }
                ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip } => {
                    let sub = self.subresource(src_slice, src_mip);
                    let footprint = if src_mip == 0 { self.footprint.Footprint } else { self.subresource_footprint(sub).Footprint };
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(&self.resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(&dst.resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: dst_offset, Footprint: footprint } },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &src, None);
                }
                ResolvedCopy::TextureToTexture { src, dst: at, extent, src_slice, dst_slice, src_mip, dst_mip } => {
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(&self.resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: self.subresource(src_slice, src_mip) },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(&dst.resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: dst.subresource(dst_slice, dst_mip) },
                    };
                    let b = D3D12_BOX {
                        left: src[0],
                        top: src[1],
                        front: src[2],
                        right: src[0] + extent[0],
                        bottom: src[1] + extent[1],
                        back: src[2] + extent[2],
                    };
                    list.CopyTextureRegion(&to, at[0], at[1], at[2], &from, Some(&b));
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
            self.logical.queue.UpdateTileMappings(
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
        self.logical.flush()
    }
}
