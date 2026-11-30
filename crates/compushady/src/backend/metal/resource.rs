use std::any::Any;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::{Gpu, mtl_format, storage_options};
use crate::backend::{HeapImpl, ResourceImpl, ResourceInfo};
use crate::copy::ResolvedCopy;
use crate::types::*;
use crate::{Error, Result};

pub struct MetalHeap {
    pub(crate) gpu: Arc<Gpu>,
    pub(crate) heap: Retained<ProtocolObject<dyn MTLHeap>>,
    heap_type: HeapType,
    size: u64,
}

unsafe impl Send for MetalHeap {}
unsafe impl Sync for MetalHeap {}

impl MetalHeap {
    pub fn new(gpu: Arc<Gpu>, heap_type: HeapType, size: u64) -> Result<Self> {
        let desc = MTLHeapDescriptor::new();
        desc.setType(MTLHeapType::Placement);
        desc.setResourceOptions(storage_options(heap_type));
        desc.setSize(size as usize);
        let heap = gpu.device.newHeapWithDescriptor(&desc).ok_or_else(|| Error::Heap("unable to create metal Heap".into()))?;
        let size = heap.size() as u64;
        Ok(Self { gpu, heap, heap_type, size })
    }
}

impl HeapImpl for MetalHeap {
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

pub struct MetalResource {
    pub(crate) gpu: Arc<Gpu>,
    pub(crate) buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// A texture, or the texture-buffer view of a typed buffer.
    pub(crate) texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    info: ResourceInfo,
    _heap: Option<Arc<dyn HeapImpl>>,
    /// Set on mip views: the level they show and the texture they view (kept alive).
    view_of: Option<(crate::view::ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Placed in a heap: Metal does not track its hazards (see `is_untracked`).
    untracked: bool,
}

unsafe impl Send for MetalResource {}
unsafe impl Sync for MetalResource {}

fn heap_of(heap: &Arc<dyn HeapImpl>) -> Result<&MetalHeap> {
    heap.as_any().downcast_ref::<MetalHeap>().ok_or_else(|| Error::Value("Expected a metal Heap object".into()))
}

fn size3(w: u32, h: u32, d: u32) -> MTLSize {
    MTLSize { width: w as usize, height: h as usize, depth: d as usize }
}

fn origin(o: [u32; 3]) -> MTLOrigin {
    MTLOrigin { x: o[0] as usize, y: o[1] as usize, z: o[2] as usize }
}

/// The buffer side of a copy of mip `mip` (one slice, single-plane formats) in blocks:
/// `(bytes per row of blocks, bytes per image, size in texels)`. Metal reads the bytes per
/// image only for 3D textures (0 otherwise) and accepts the edge blocks of a tail mip.
fn block_copy(t: &TextureDesc, mip: u32) -> Result<(usize, usize, MTLSize)> {
    let l = crate::layout::plane_layout(t, mip, crate::Plane::All, 1)?;
    let [_, _, depth] = t.mip_extent(mip);
    let image = if t.dimension == TextureDimension::D3 { l.row_pitch as usize * l.blocks_high as usize } else { 0 };
    Ok((l.row_pitch as usize, image, size3(l.width, l.height, depth)))
}

impl MetalResource {
    pub fn new_buffer(gpu: Arc<Gpu>, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let options = storage_options(desc.heap_type);
        let heap_size = gpu.device.heapBufferSizeAndAlignWithLength_options(desc.size as usize, options).size as u64;
        let (buffer, heap_keep) = match heap {
            Some((h, offset)) => {
                let mh = heap_of(h)?;
                if !Arc::ptr_eq(&mh.gpu, &gpu) {
                    return Err(Error::Buffer("Cannot use heap from a different device".into()));
                }
                if mh.heap_type != desc.heap_type {
                    return Err(Error::Buffer("incompatible heap type for Buffer".into()));
                }
                if offset + heap_size > mh.size {
                    return Err(Error::Buffer(format!(
                        "supplied heap is not big enough for the resource size: (offset {offset}) {} (required {heap_size})",
                        mh.size
                    )));
                }
                let b = unsafe { mh.heap.newBufferWithLength_options_offset(desc.size as usize, options, offset as usize) };
                (b, Some(h.clone()))
            }
            None => (gpu.device.newBufferWithLength_options(desc.size as usize, options), None),
        };
        let buffer = buffer.ok_or_else(|| Error::Buffer("unable to create metal Buffer".into()))?;
        let texture = match desc.format {
            Some(f) => {
                // texture buffers keep the formats they had before step 3 (the core allows only
                // formats with a pixel size)
                let (Some(pixel), Some(format)) = (f.pixel_size().filter(|_| crate::backend::legacy_caps(f).sampled), mtl_format(f)) else {
                    return Err(Error::Buffer("invalid pixel format".into()));
                };
                let pixel = pixel as usize;
                let width = desc.size as usize / pixel;
                let tdesc = unsafe {
                    MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                        format,
                        width,
                        options,
                        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
                    )
                };
                let align = gpu.device.minimumLinearTextureAlignmentForPixelFormat(format).max(1);
                let bytes_per_row = (width * pixel).next_multiple_of(align);
                let t = buffer.newTextureWithDescriptor_offset_bytesPerRow(&tdesc, 0, bytes_per_row)
                    .ok_or_else(|| Error::Buffer("unable to create the texture view of a typed Buffer".into()))?;
                Some(t)
            }
            None => None,
        };
        Ok(Self {
            gpu,
            buffer: Some(buffer),
            texture,
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size, row_pitch: 0, heap_type: desc.heap_type },
            untracked: heap_keep.is_some(),
            _heap: heap_keep,
            view_of: None,
        })
    }

    pub fn new_texture(gpu: Arc<Gpu>, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        let err: fn(String) -> Error = match desc.dimension {
            TextureDimension::D1 => Error::Texture1D,
            TextureDimension::D2 => Error::Texture2D,
            TextureDimension::D3 => Error::Texture3D,
        };
        if desc.sparse {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let format = mtl_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let tdesc = MTLTextureDescriptor::new();
        let texture_type = match (desc.dimension, desc.slices > 1) {
            (TextureDimension::D1, false) => MTLTextureType::Type1D,
            (TextureDimension::D1, true) => MTLTextureType::Type1DArray,
            (TextureDimension::D2, false) => MTLTextureType::Type2D,
            (TextureDimension::D2, true) => MTLTextureType::Type2DArray,
            (TextureDimension::D3, _) => MTLTextureType::Type3D,
        };
        tdesc.setTextureType(texture_type);
        tdesc.setPixelFormat(format);
        unsafe {
            tdesc.setWidth(desc.width as usize);
            tdesc.setHeight(desc.height as usize);
            tdesc.setDepth(desc.depth as usize);
            tdesc.setArrayLength(desc.slices as usize);
            tdesc.setMipmapLevelCount(desc.mips.max(1) as usize);
        }
        tdesc.setStorageMode(MTLStorageMode::Private);
        // Usage by the format's caps: every legacy colour texture can be written and be a
        // Rasterizer render target, as before.
        let caps = super::format_caps(&gpu.device, desc.format);
        let mut usage = MTLTextureUsage::ShaderRead;
        if caps.storage {
            usage |= MTLTextureUsage::ShaderWrite;
        }
        if caps.render || caps.depth {
            usage |= MTLTextureUsage::RenderTarget;
        }
        // Views in another format of the family, and the plane views of depth-stencil formats
        // (which change the pixel format).
        if desc.mutable_format || desc.format.has_stencil() {
            usage |= MTLTextureUsage::PixelFormatView;
        }
        tdesc.setUsage(usage);
        let heap_size = gpu.device.heapTextureSizeAndAlignWithDescriptor(&tdesc).size as u64;
        let (texture, heap_keep) = match heap {
            Some((h, offset)) => {
                let mh = heap_of(h)?;
                if !Arc::ptr_eq(&mh.gpu, &gpu) {
                    return Err(err("Cannot use heap from a different device".into()));
                }
                if mh.heap_type != HeapType::Default {
                    return Err(err("Unsupported heap type".into()));
                }
                if offset + heap_size > mh.size {
                    return Err(err(format!(
                        "supplied heap is not big enough for the resource size: (offset {offset}) {} (required {heap_size})",
                        mh.size
                    )));
                }
                (unsafe { mh.heap.newTextureWithDescriptor_offset(&tdesc, offset as usize) }, Some(h.clone()))
            }
            None => (gpu.device.newTextureWithDescriptor(&tdesc), None),
        };
        let texture = texture.ok_or_else(|| err("unable to create metal Texture".into()))?;
        let (row_pitch, size) = match desc.format.pixel_size() {
            Some(pixel) if crate::layout::is_legacy(desc.format) => {
                let row_pitch = desc.width * pixel;
                let size = match desc.dimension {
                    TextureDimension::D1 => row_pitch as u64,
                    TextureDimension::D2 => row_pitch as u64 * desc.height as u64,
                    TextureDimension::D3 => row_pitch as u64 * desc.height as u64 * desc.depth as u64,
                };
                (row_pitch, size)
            }
            // Mip 0 of plane 0, one slice (Global Constraints, the size rule).
            _ => crate::layout::mip0_layout(desc, 1),
        };
        Ok(Self {
            gpu,
            buffer: None,
            texture: Some(texture),
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size, row_pitch, heap_type: HeapType::Default },
            untracked: heap_keep.is_some(),
            _heap: heap_keep,
            view_of: None,
        })
    }

    /// Placed in a heap (or a view of such a texture): heaps use untracked hazard mode, so
    /// command lists order its uses with memory barriers and fences themselves.
    pub(crate) fn is_untracked(&self) -> bool {
        self.untracked
    }

    /// Encode a validated copy from this resource to `dst`.
    pub(crate) fn record_copy(&self, blit: &ProtocolObject<dyn MTLBlitCommandEncoder>, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<()> {
        let dst = dst.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        let missing = || Error::Value("copy between resources of the wrong kind".into());
        unsafe {
            match *copy {
                ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } => {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        self.buffer.as_ref().ok_or_else(missing)?,
                        src_offset as usize,
                        dst.buffer.as_ref().ok_or_else(missing)?,
                        dst_offset as usize,
                        size as usize,
                    );
                }
                ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane } => {
                    if dst_plane != crate::Plane::All {
                        return Err(Error::Unsupported("plane copies on this backend".into()));
                    }
                    let (pitch, image, size) = block_copy(&dst.info.texture.ok_or_else(missing)?, dst_mip)?;
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        self.buffer.as_ref().ok_or_else(missing)?,
                        src_offset as usize,
                        pitch,
                        image,
                        size,
                        dst.texture.as_ref().ok_or_else(missing)?,
                        dst_slice as usize,
                        dst_mip as usize,
                        origin([0, 0, 0]),
                        MTLBlitOption::None,
                    );
                }
                ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane } => {
                    if src_plane != crate::Plane::All {
                        return Err(Error::Unsupported("plane copies on this backend".into()));
                    }
                    let (pitch, image, size) = block_copy(&self.info.texture.ok_or_else(missing)?, src_mip)?;
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        self.texture.as_ref().ok_or_else(missing)?,
                        src_slice as usize,
                        src_mip as usize,
                        origin([0, 0, 0]),
                        size,
                        dst.buffer.as_ref().ok_or_else(missing)?,
                        dst_offset as usize,
                        pitch,
                        image,
                        MTLBlitOption::None,
                    );
                }
                ResolvedCopy::TextureToTexture { src, dst: at, extent, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane } => {
                    if src_plane != crate::Plane::All || dst_plane != crate::Plane::All {
                        return Err(Error::Unsupported("plane copies on this backend".into()));
                    }
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        self.texture.as_ref().ok_or_else(missing)?,
                        src_slice as usize,
                        src_mip as usize,
                        origin(src),
                        size3(extent[0], extent[1], extent[2]),
                        dst.texture.as_ref().ok_or_else(missing)?,
                        dst_slice as usize,
                        dst_mip as usize,
                        origin(at),
                    );
                }
            }
        }
        Ok(())
    }

    fn contents(&self) -> Result<*mut u8> {
        let b = self.buffer.as_ref().ok_or_else(|| Error::Value("textures are not CPU visible".into()))?;
        Ok(b.contents().as_ptr() as *mut u8)
    }
}

impl ResourceImpl for MetalResource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let p = self.contents()?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset as usize), data.len()) };
        Ok(())
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.read_uninit(offset, crate::backend::as_uninit(out))
    }
    fn read_uninit(&self, offset: u64, out: &mut [std::mem::MaybeUninit<u8>]) -> Result<()> {
        let p = self.contents()?;
        unsafe { std::ptr::copy_nonoverlapping(p.add(offset as usize), out.as_mut_ptr().cast(), out.len()) };
        Ok(())
    }

    fn can_be_target(&self) -> bool {
        self.info.texture.is_some() && self.texture.as_ref().is_some_and(|t| t.usage().contains(MTLTextureUsage::RenderTarget))
    }

    fn is_view(&self) -> bool {
        self.view_of.is_some()
    }

    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view_of.as_ref().map(|(v, texture)| (texture, v))
    }

    fn mip_view(&self, this: &Arc<dyn ResourceImpl>, mip: u32) -> Result<Arc<dyn ResourceImpl>> {
        let (Some(t), Some(texture)) = (self.info.texture, self.texture.as_ref()) else {
            return Err(Error::Value("mip views are views of textures".into()));
        };
        let view = unsafe {
            texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                texture.pixelFormat(),
                texture.textureType(),
                objc2_foundation::NSRange::new(mip as usize, 1),
                objc2_foundation::NSRange::new(0, texture.arrayLength()),
            )
        }
        .ok_or_else(|| Error::Backend("unable to create a Metal texture view".into()))?;
        let [width, height, depth] = t.mip_extent(mip);
        Ok(Arc::new(MetalResource {
            gpu: self.gpu.clone(),
            buffer: None,
            texture: Some(view),
            info: ResourceInfo {
                texture: Some(TextureDesc { width, height, depth, mips: 1, ..t }),
                buffer: None,
                size: self.info.mip_size(mip, 1),
                heap_size: 0,
                row_pitch: self.info.mip_row_pitch(mip, 1),
                heap_type: HeapType::Default,
            },
            _heap: None,
            view_of: Some((crate::view::ResolvedView::mip(&t, mip), this.clone())),
            untracked: self.untracked,
        }))
    }
}

/// A resource Metal does not track hazards of (placed in a heap).
pub(crate) fn is_untracked(r: &dyn ResourceImpl) -> bool {
    r.as_any().downcast_ref::<MetalResource>().is_some_and(MetalResource::is_untracked)
}
