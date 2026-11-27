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
                let pixel = f.pixel_size().unwrap() as usize;
                let format = mtl_format(f).ok_or_else(|| Error::Buffer("invalid pixel format".into()))?;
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
            _heap: heap_keep,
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
            tdesc.setMipmapLevelCount(1);
        }
        tdesc.setStorageMode(MTLStorageMode::Private);
        // Every color texture can be a Rasterizer render target.
        let mut usage = MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget;
        if desc.format.is_depth() {
            usage = MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget;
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
        let row_pitch = desc.width * desc.format.pixel_size().unwrap();
        let size = match desc.dimension {
            TextureDimension::D1 => row_pitch as u64,
            TextureDimension::D2 => row_pitch as u64 * desc.height as u64,
            TextureDimension::D3 => row_pitch as u64 * desc.height as u64 * desc.depth as u64,
        };
        Ok(Self {
            gpu,
            buffer: None,
            texture: Some(texture),
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size, row_pitch, heap_type: HeapType::Default },
            _heap: heap_keep,
        })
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
        let p = self.contents()?;
        unsafe { std::ptr::copy_nonoverlapping(p.add(offset as usize), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    fn copy_to(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<()> {
        self.copy_to_submit(dst, copy)?.wait()
    }

    fn copy_to_submit(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<Arc<dyn crate::backend::FenceImpl>> {
        let dst = dst.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))?;
        let copy = *copy;
        let fence = self.gpu.submit_async(|cb| {
            let blit = cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
            unsafe {
                match copy {
                    ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } => {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            self.buffer.as_ref().unwrap(),
                            src_offset as usize,
                            dst.buffer.as_ref().unwrap(),
                            dst_offset as usize,
                            size as usize,
                        );
                    }
                    ResolvedCopy::BufferToTexture { src_offset, dst_slice } => {
                        let t = dst.info.texture.unwrap();
                        let depth = if t.dimension == TextureDimension::D3 { t.depth } else { 1 };
                        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            self.buffer.as_ref().unwrap(),
                            src_offset as usize,
                            dst.info.row_pitch as usize,
                            dst.info.row_pitch as usize * t.height as usize,
                            size3(t.width, t.height, depth),
                            dst.texture.as_ref().unwrap(),
                            dst_slice as usize,
                            0,
                            origin([0, 0, 0]),
                        );
                    }
                    ResolvedCopy::TextureToBuffer { dst_offset, src_slice } => {
                        let t = self.info.texture.unwrap();
                        let depth = if t.dimension == TextureDimension::D3 { t.depth } else { 1 };
                        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                            self.texture.as_ref().unwrap(),
                            src_slice as usize,
                            0,
                            origin([0, 0, 0]),
                            size3(t.width, t.height, depth),
                            dst.buffer.as_ref().unwrap(),
                            dst_offset as usize,
                            self.info.row_pitch as usize,
                            self.info.row_pitch as usize * t.height as usize,
                        );
                    }
                    ResolvedCopy::TextureToTexture { src, dst: at, extent, src_slice, dst_slice } => {
                        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            self.texture.as_ref().unwrap(),
                            src_slice as usize,
                            0,
                            origin(src),
                            size3(extent[0], extent[1], extent[2]),
                            dst.texture.as_ref().unwrap(),
                            dst_slice as usize,
                            0,
                            origin(at),
                        );
                    }
                }
            }
            blit.endEncoding();
            Ok(())
        })?;
        Ok(Arc::new(fence))
    }
}
