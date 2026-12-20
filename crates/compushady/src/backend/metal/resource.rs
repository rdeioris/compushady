use std::any::Any;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use super::{Gpu, mtl_format, storage_options};
use crate::backend::{HeapImpl, ResourceImpl, ResourceInfo};
use crate::copy::ResolvedCopy;
use crate::types::*;
use crate::{Error, Format, Plane, Result};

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
    fn set_label(&self, label: &str) {
        self.heap.setLabel(Some(&NSString::from_str(label)));
    }
}

pub struct MetalResource {
    pub(crate) gpu: Arc<Gpu>,
    pub(crate) buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// A texture, or the texture-buffer view of a typed buffer.
    pub(crate) texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// The chroma plane of an NV12 or P010 texture (`texture` holds the Y plane).
    uv: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    info: ResourceInfo,
    _heap: Option<Arc<dyn HeapImpl>>,
    /// Set on views: what they show and the texture they view (kept alive).
    view_of: Option<(crate::view::ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Set on buffer views: the range they show and the buffer they view (kept alive). `buffer`
    /// is the parent's `MTLBuffer` (bound at the view's offset), `texture` the texture buffer of
    /// a typed view's own range, and `info` the view's (`buffer_view_info`).
    buffer_view: Option<(crate::view::ResolvedBufferView, Arc<dyn ResourceImpl>)>,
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

/// The buffer side of a copy of mip `mip` of `plane` (one slice) in blocks:
/// `(bytes per row of blocks, bytes per image, size in texels)`. Metal reads the bytes per
/// image only for 3D textures (0 otherwise) and accepts the edge blocks of a tail mip.
fn block_copy(t: &TextureDesc, mip: u32, plane: Plane) -> Result<(usize, usize, MTLSize)> {
    let l = crate::layout::plane_layout(t, mip, plane, 1)?;
    let [_, _, depth] = t.mip_extent(mip);
    let image = if t.dimension == TextureDimension::D3 { l.row_pitch as usize * l.blocks_high as usize } else { 0 };
    Ok((l.row_pitch as usize, image, size3(l.width, l.height, depth)))
}

/// The blit option of a copy of `plane` (a resolved plane: `All` for single-plane formats).
fn blit_option(plane: Plane) -> MTLBlitOption {
    match plane {
        Plane::Depth => MTLBlitOption::DepthFromDepthStencil,
        Plane::Stencil => MTLBlitOption::StencilFromDepthStencil,
        _ => MTLBlitOption::None,
    }
}

/// Texels of a texture buffer (the typed view of a typed buffer): 2^28. Metal has no query for
/// it; its descriptor validation aborts the process on a wider one ("MTLTextureDescriptor has
/// width (268435457) greater than the maximum allowed size of 268435456", M2 Pro, macOS 26).
pub(crate) const MAX_TEXTURE_BUFFER_WIDTH: usize = 1 << 28;

/// The core's row pitch and size of a texture of `desc`.
fn texture_size(desc: &TextureDesc) -> (u32, u64) {
    match desc.format.pixel_size() {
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
    }
}

/// The Metal object a native handle names, retained by this copy (D13).
unsafe fn retain<T: objc2::Message>(handle: u64, what: &str) -> Result<Retained<T>> {
    unsafe { Retained::retain(handle as usize as *mut T) }.ok_or_else(|| Error::Value(format!("the native resource has a null {what}")))
}

impl MetalResource {
    /// A buffer of another copy sharing this device (spec 2026-12-08-native-adopt §3.2).
    ///
    /// # Safety
    /// `native.handles[0]` is a live `MTLBuffer` of this device.
    pub unsafe fn adopt_buffer(gpu: Arc<Gpu>, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse Metal buffer".into()));
        }
        let buffer: Retained<ProtocolObject<dyn MTLBuffer>> = unsafe { retain(native.handles[0], "MTLBuffer")? };
        if (buffer.length() as u64) < desc.size {
            return Err(Error::Value(format!("the native buffer has {} bytes, fewer than {}", buffer.length(), desc.size)));
        }
        let private = buffer.storageMode() == MTLStorageMode::Private;
        if private != (desc.heap_type == HeapType::Default) {
            return Err(Error::Value(format!("the native buffer's storage mode does not match {:?}", desc.heap_type)));
        }
        if buffer.hazardTrackingMode() == MTLHazardTrackingMode::Untracked {
            return Err(Error::Unsupported("adopting an untracked (heap-placed) Metal buffer".into()));
        }
        let options = storage_options(desc.heap_type);
        let texture = match desc.format {
            Some(f) if f.pixel_size().is_some_and(|p| desc.size / p as u64 > MAX_TEXTURE_BUFFER_WIDTH as u64) => None,
            Some(f) => Some(texture_buffer(&gpu, &buffer, f, 0, desc.size as usize, options)?),
            None => None,
        };
        let heap_size = MTLAllocation::allocatedSize(&*buffer) as u64;
        Ok(Self {
            gpu,
            buffer: Some(buffer),
            texture,
            uv: None,
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size, row_pitch: 0, heap_type: desc.heap_type },
            untracked: false,
            _heap: None,
            view_of: None,
            buffer_view: None,
        })
    }

    /// A texture of another copy sharing this device; NV12 and P010 come with their chroma texture.
    ///
    /// # Safety
    /// `native.handles` are a live `MTLTexture` of this device (and its chroma `MTLTexture`).
    pub unsafe fn adopt_texture(gpu: Arc<Gpu>, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse Metal texture".into()));
        }
        let planar = desc.format.is_planar();
        let format = if planar { super::mtl_plane_format(desc.format, Plane::Y) } else { mtl_format(desc.format) };
        let format = format.ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let texture: Retained<ProtocolObject<dyn MTLTexture>> = unsafe { retain(native.handles[0], "MTLTexture")? };
        let uv: Option<Retained<ProtocolObject<dyn MTLTexture>>> = if planar { Some(unsafe { retain(native.handles[1], "chroma MTLTexture")? }) } else { None };
        let (layers, depth) = match desc.dimension {
            TextureDimension::D3 => (1, desc.depth),
            _ => (desc.slices, 1),
        };
        if texture.width() != desc.width as usize
            || texture.height() != desc.height as usize
            || texture.depth() != depth as usize
            || texture.arrayLength() != layers as usize
            || texture.mipmapLevelCount() != desc.mips.max(1) as usize
            || texture.pixelFormat() != format
        {
            return Err(Error::Value("the native texture is not of the given size, slices, mips and format".into()));
        }
        if texture.hazardTrackingMode() == MTLHazardTrackingMode::Untracked {
            return Err(Error::Unsupported("adopting an untracked (heap-placed) Metal texture".into()));
        }
        let heap_size = MTLAllocation::allocatedSize(&*texture) as u64 + uv.as_ref().map_or(0, |t| MTLAllocation::allocatedSize(&**t) as u64);
        let (row_pitch, size) = texture_size(desc);
        Ok(Self {
            gpu,
            buffer: None,
            texture: Some(texture),
            uv,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size, row_pitch, heap_type: HeapType::Default },
            untracked: false,
            _heap: None,
            view_of: None,
            buffer_view: None,
        })
    }

    /// A 2D texture over an `IOSurfaceRef` (`SHARED_HANDLE_IOSURFACE`): one mip, one slice, a
    /// format with a single plane that is not depth.
    ///
    /// # Safety
    /// `shared.handle` is a live `IOSurfaceRef`.
    pub unsafe fn import_iosurface(gpu: Arc<Gpu>, shared: &crate::SharedMemory, desc: &TextureDesc) -> Result<Self> {
        if shared.handle_type != crate::SHARED_HANDLE_IOSURFACE {
            return Err(Error::Unsupported(format!("importing shared memory of handle type {:#x} on Metal (only IOSurfaces)", shared.handle_type)));
        }
        if desc.dimension != TextureDimension::D2 || desc.slices != 1 || desc.mips > 1 || desc.samples > 1 || desc.format.is_depth() || desc.format.is_planar() {
            return Err(Error::Unsupported("an IOSurface holds a 2D texture of one mip, one slice and one sample, not depth or planar".into()));
        }
        let format = mtl_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let surface = shared.handle as usize as *const objc2_io_surface::IOSurfaceRef;
        let surface = unsafe { surface.as_ref() }.ok_or_else(|| Error::Value("a null IOSurfaceRef".into()))?;
        if surface.width() != desc.width as usize || surface.height() != desc.height as usize {
            return Err(Error::Value(format!("the IOSurface is {}x{}, not {}x{}", surface.width(), surface.height(), desc.width, desc.height)));
        }
        let tdesc = MTLTextureDescriptor::new();
        tdesc.setTextureType(MTLTextureType::Type2D);
        tdesc.setPixelFormat(format);
        unsafe {
            tdesc.setWidth(desc.width as usize);
            tdesc.setHeight(desc.height as usize);
        }
        // IOSurface memory is the CPU's too: shared on unified memory, managed elsewhere.
        tdesc.setStorageMode(if gpu.device.hasUnifiedMemory() { MTLStorageMode::Shared } else { MTLStorageMode::Managed });
        let caps = super::format_caps(&gpu.device, desc.format);
        let mut usage = MTLTextureUsage::ShaderRead;
        if caps.storage {
            usage |= MTLTextureUsage::ShaderWrite;
        }
        if caps.render {
            usage |= MTLTextureUsage::RenderTarget;
        }
        if desc.mutable_format {
            usage |= MTLTextureUsage::PixelFormatView;
        }
        tdesc.setUsage(usage);
        let texture = gpu.device.newTextureWithDescriptor_iosurface_plane(&tdesc, surface, 0).ok_or_else(|| Error::Value("Metal made no texture of the IOSurface (format or size)".into()))?;
        let heap_size = surface.alloc_size() as u64;
        let (row_pitch, size) = texture_size(desc);
        Ok(Self {
            gpu,
            buffer: None,
            texture: Some(texture),
            uv: None,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size, row_pitch, heap_type: HeapType::Default },
            untracked: false,
            _heap: None,
            view_of: None,
            buffer_view: None,
        })
    }

    /// A drawable's texture as a texture of `desc` (`Swapchain::acquire`).
    pub(crate) fn wrap_drawable(gpu: Arc<Gpu>, texture: Retained<ProtocolObject<dyn MTLTexture>>, desc: &TextureDesc) -> Self {
        let (row_pitch, size) = texture_size(desc);
        Self {
            gpu,
            buffer: None,
            texture: Some(texture),
            uv: None,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default },
            untracked: false,
            _heap: None,
            view_of: None,
            buffer_view: None,
        }
    }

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
            // Past the texture buffer width the buffer has no typed view: it can still be copied
            // or bound as a CBV, and the core refuses its SRVs and UAVs.
            Some(f) if f.pixel_size().is_some_and(|p| desc.size / p as u64 > MAX_TEXTURE_BUFFER_WIDTH as u64) => None,
            Some(f) => Some(texture_buffer(&gpu, &buffer, f, 0, desc.size as usize, options)?),
            None => None,
        };
        Ok(Self {
            gpu,
            buffer: Some(buffer),
            texture,
            uv: None,
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size, row_pitch: 0, heap_type: desc.heap_type },
            untracked: heap_keep.is_some(),
            _heap: heap_keep,
            view_of: None,
            buffer_view: None,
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
        // NV12 and P010 are two textures: Y at w×h and UV at w/2×h/2.
        let planar = desc.format.is_planar();
        let format = if planar { super::mtl_plane_format(desc.format, Plane::Y) } else { mtl_format(desc.format) };
        let format = format.ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let multisampled = desc.samples > 1;
        // A transient target (`TextureDesc::transient`, which the core keeps out of heaps) lives
        // in tile memory alone where the GPU is an Apple one.
        let memoryless = desc.transient && super::supports_memoryless(&gpu.device);
        let texture_type = match (desc.dimension, desc.slices > 1) {
            (TextureDimension::D1, false) => MTLTextureType::Type1D,
            (TextureDimension::D1, true) => MTLTextureType::Type1DArray,
            // The core only lets plain 2D textures be multisampled.
            (TextureDimension::D2, false) if multisampled => MTLTextureType::Type2DMultisample,
            (TextureDimension::D2, false) => MTLTextureType::Type2D,
            (TextureDimension::D2, true) => MTLTextureType::Type2DArray,
            (TextureDimension::D3, _) => MTLTextureType::Type3D,
        };
        let descriptor = |format: MTLPixelFormat, width: u32, height: u32| {
            let tdesc = MTLTextureDescriptor::new();
            tdesc.setTextureType(texture_type);
            tdesc.setPixelFormat(format);
            unsafe {
                if multisampled {
                    tdesc.setSampleCount(desc.samples as usize);
                }
                tdesc.setWidth(width as usize);
                tdesc.setHeight(height as usize);
                tdesc.setDepth(desc.depth as usize);
                tdesc.setArrayLength(desc.slices as usize);
                tdesc.setMipmapLevelCount(desc.mips.max(1) as usize);
            }
            tdesc.setStorageMode(if memoryless { MTLStorageMode::Memoryless } else { MTLStorageMode::Private });
            tdesc
        };
        let tdesc = descriptor(format, desc.width, desc.height);
        // Usage by the format's caps: every legacy colour texture can be written and be a
        // Rasterizer render target, as before.
        let caps = super::format_caps(&gpu.device, desc.format);
        let mut usage = MTLTextureUsage::ShaderRead;
        // A multisampled texture is drawn into, read sample by sample and resolved: never written.
        if caps.storage && !multisampled {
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
        // A transient texture is only ever a target (the core refuses the rest).
        if desc.transient {
            usage = MTLTextureUsage::RenderTarget;
        }
        tdesc.setUsage(usage);
        let uv_desc = super::mtl_plane_format(desc.format, Plane::Uv).map(|format| {
            let d = descriptor(format, desc.width / 2, desc.height / 2);
            d.setUsage(usage);
            d
        });
        // A memoryless texture takes no memory (and has no heap size to ask for).
        let y_size = if memoryless { 0 } else { gpu.device.heapTextureSizeAndAlignWithDescriptor(&tdesc).size as u64 };
        // In a heap, the UV texture follows the Y texture at its own alignment.
        let uv_layout = uv_desc.as_ref().map(|d| gpu.device.heapTextureSizeAndAlignWithDescriptor(d));
        let heap_size = match uv_layout {
            Some(l) => y_size.next_multiple_of(l.align.max(1) as u64) + l.size as u64,
            None => y_size,
        };
        let (texture, uv, heap_keep) = match heap {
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
                let texture = unsafe { mh.heap.newTextureWithDescriptor_offset(&tdesc, offset as usize) };
                let uv = match (&uv_desc, uv_layout) {
                    (Some(d), Some(l)) => {
                        let at = (offset + y_size).next_multiple_of(l.align.max(1) as u64);
                        if at + l.size as u64 > mh.size {
                            return Err(err(format!("supplied heap is not big enough for the resource size: (offset {offset}) {} (required {})", mh.size, at + l.size as u64 - offset)));
                        }
                        Some(unsafe { mh.heap.newTextureWithDescriptor_offset(d, at as usize) })
                    }
                    _ => None,
                };
                (texture, uv, Some(h.clone()))
            }
            None => (gpu.device.newTextureWithDescriptor(&tdesc), uv_desc.as_ref().map(|d| gpu.device.newTextureWithDescriptor(d)), None),
        };
        let texture = texture.ok_or_else(|| err("unable to create metal Texture".into()))?;
        let uv = match uv {
            Some(uv) => Some(uv.ok_or_else(|| err("unable to create metal Texture".into()))?),
            None => None,
        };
        let (row_pitch, size) = texture_size(desc);
        Ok(Self {
            gpu,
            buffer: None,
            texture: Some(texture),
            uv,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size, row_pitch, heap_type: HeapType::Default },
            untracked: heap_keep.is_some(),
            _heap: heap_keep,
            view_of: None,
            buffer_view: None,
        })
    }

    /// Where this buffer's bindings start in its `MTLBuffer`: a buffer view's offset, 0
    /// otherwise.
    pub(crate) fn buffer_offset(&self) -> u64 {
        self.buffer_view.as_ref().map_or(0, |(v, _)| v.offset)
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
                    let (pitch, image, size) = block_copy(&dst.info.texture.ok_or_else(missing)?, dst_mip, dst_plane)?;
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        self.buffer.as_ref().ok_or_else(missing)?,
                        src_offset as usize,
                        pitch,
                        image,
                        size,
                        dst.plane_texture(dst_plane).ok_or_else(missing)?,
                        dst_slice as usize,
                        dst_mip as usize,
                        origin([0, 0, 0]),
                        blit_option(dst_plane),
                    );
                }
                ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane } => {
                    let (pitch, image, size) = block_copy(&self.info.texture.ok_or_else(missing)?, src_mip, src_plane)?;
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                        self.plane_texture(src_plane).ok_or_else(missing)?,
                        src_slice as usize,
                        src_mip as usize,
                        origin([0, 0, 0]),
                        size,
                        dst.buffer.as_ref().ok_or_else(missing)?,
                        dst_offset as usize,
                        pitch,
                        image,
                        blit_option(src_plane),
                    );
                }
                ResolvedCopy::TextureToTexture { src, dst: at, extent, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane } => {
                    debug_assert!(blit_option(src_plane) == MTLBlitOption::None && blit_option(dst_plane) == MTLBlitOption::None, "check_plane_copy refuses depth-stencil planes between textures");
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        self.plane_texture(src_plane).ok_or_else(missing)?,
                        src_slice as usize,
                        src_mip as usize,
                        origin(src),
                        size3(extent[0], extent[1], extent[2]),
                        dst.plane_texture(dst_plane).ok_or_else(missing)?,
                        dst_slice as usize,
                        dst_mip as usize,
                        origin(at),
                    );
                }
            }
        }
        Ok(())
    }

    /// The texture holding `plane`: the UV texture of NV12 and P010, the texture otherwise.
    pub(crate) fn plane_texture(&self, plane: Plane) -> Option<&Retained<ProtocolObject<dyn MTLTexture>>> {
        if plane == Plane::Uv { self.uv.as_ref() } else { self.texture.as_ref() }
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
    fn set_label(&self, label: &str) {
        // Views are textures of their own (newTextureView): naming one leaves its texture alone.
        let label = NSString::from_str(label);
        // A buffer view shares its buffer's MTLBuffer: naming it would rename the buffer.
        if let Some(b) = self.buffer.as_ref().filter(|_| self.buffer_view.is_none()) {
            b.setLabel(Some(&label));
        }
        for t in [&self.texture, &self.uv].into_iter().flatten() {
            t.setLabel(Some(&label));
        }
    }
    fn debug_native_label(&self) -> Option<String> {
        if self.buffer_view.is_some() {
            return self.texture.as_ref().and_then(|t| t.label()).map(|s| s.to_string());
        }
        self.buffer.as_ref().and_then(|b| b.label()).or_else(|| self.texture.as_ref().and_then(|t| t.label())).map(|s| s.to_string())
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let p = self.contents()?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset as usize), data.len()) };
        Ok(())
    }
    fn map(&self) -> Result<*mut u8> {
        self.contents()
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

    fn memoryless(&self) -> bool {
        self.view_of.is_none() && self.texture.as_ref().is_some_and(|t| t.storageMode() == MTLStorageMode::Memoryless)
    }

    fn is_view(&self) -> bool {
        self.view_of.is_some() || self.buffer_view.is_some()
    }

    fn export_native(&self) -> Result<crate::NativeResource> {
        // Heap-placed resources are ordered by this copy's fences, which the other one lacks (D14).
        if self.untracked || self.is_view() {
            return Err(Error::Unsupported("exporting a view or a heap-placed Metal resource".into()));
        }
        let first = match (&self.buffer, &self.texture) {
            (Some(b), _) => Retained::as_ptr(b) as usize as u64,
            (None, Some(t)) => Retained::as_ptr(t) as usize as u64,
            _ => return Err(Error::Unsupported("exporting this Metal resource".into())),
        };
        let uv = self.uv.as_ref().map_or(0, |t| Retained::as_ptr(t) as usize as u64);
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [first, uv], offset: 0, state: crate::NATIVE_STATE_COMMON })
    }

    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view_of.as_ref().map(|(v, texture)| (texture, v))
    }

    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let t = self.info.texture.ok_or_else(|| Error::Value("views are views of textures".into()))?;
        // An NV12 or P010 plane is its own texture.
        let source = self.plane_texture(v.plane).ok_or_else(|| Error::Value("views are views of textures".into()))?;
        let format = super::mtl_plane_format(t.format, v.plane).or_else(|| mtl_format(v.format)).ok_or_else(|| Error::Value("invalid view format".into()))?;
        let texture_type = match (t.dimension, v.array) {
            _ if v.cube && v.array => MTLTextureType::TypeCubeArray,
            _ if v.cube => MTLTextureType::TypeCube,
            (TextureDimension::D1, false) => MTLTextureType::Type1D,
            (TextureDimension::D1, true) => MTLTextureType::Type1DArray,
            (TextureDimension::D2, false) => MTLTextureType::Type2D,
            (TextureDimension::D2, true) => MTLTextureType::Type2DArray,
            (TextureDimension::D3, _) => MTLTextureType::Type3D,
        };
        let levels = objc2_foundation::NSRange::new(v.mips.start as usize, v.mips.len());
        let slices = objc2_foundation::NSRange::new(v.slices.start as usize, v.slices.len());
        let view = unsafe { source.newTextureViewWithPixelFormat_textureType_levels_slices(format, texture_type, levels, slices) }
            .ok_or_else(|| Error::Backend("unable to create a Metal texture view".into()))?;
        Ok(Arc::new(MetalResource {
            gpu: self.gpu.clone(),
            buffer: None,
            texture: Some(view),
            uv: None,
            info: crate::view::view_info(&self.info, v, 1),
            _heap: None,
            view_of: Some((v.clone(), this.clone())),
            buffer_view: None,
            untracked: self.untracked,
        }))
    }

    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        let (Some(buffer), None) = (&self.buffer, &self.buffer_view) else { return Err(Error::Value("buffer views are views of buffers".into())) };
        // A typed view reads its own range as a texture buffer (none past the texture buffer
        // width, as for buffers: the core refuses its SRVs and UAVs).
        let texture = match v.format {
            Some(f) if f.pixel_size().is_some_and(|p| v.size / p as u64 > MAX_TEXTURE_BUFFER_WIDTH as u64) => None,
            Some(f) => Some(texture_buffer(&self.gpu, buffer, f, v.offset as usize, v.size as usize, storage_options(self.info.heap_type))?),
            None => None,
        };
        Ok(Arc::new(MetalResource {
            gpu: self.gpu.clone(),
            buffer: Some(buffer.clone()),
            texture,
            uv: None,
            info: crate::view::buffer_view_info(&self.info, v),
            _heap: None,
            view_of: None,
            buffer_view: Some((*v, this.clone())),
            untracked: self.untracked,
        }))
    }

    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        self.buffer_view.as_ref().map(|(v, buffer)| (buffer, v))
    }
}

/// The texture buffer reading `size` bytes of `buffer` at `offset` as texels of `f` (the typed
/// view of a typed buffer, or of a typed buffer view). Metal wants the offset aligned to the
/// format's linear texture alignment (at most 256 bytes on Apple GPUs, which
/// `min_buffer_view_offset_alignment` covers).
fn texture_buffer(
    gpu: &Gpu,
    buffer: &ProtocolObject<dyn MTLBuffer>,
    f: Format,
    offset: usize,
    size: usize,
    options: MTLResourceOptions,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    // texture buffers keep the formats they had before step 3 (the core allows only formats
    // with a pixel size)
    let (Some(pixel), Some(format)) = (f.pixel_size().filter(|_| crate::backend::legacy_caps(f).sampled), mtl_format(f)) else {
        return Err(Error::Buffer("invalid pixel format".into()));
    };
    let pixel = pixel as usize;
    let width = size / pixel;
    let tdesc = unsafe {
        MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(format, width, options, MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite)
    };
    let align = gpu.device.minimumLinearTextureAlignmentForPixelFormat(format).max(1);
    if offset % align != 0 {
        return Err(Error::Value(format!("a typed view of {} starts at a multiple of {align} bytes on this Metal device (offset {offset} given)", f.name().unwrap_or("?"))));
    }
    let bytes_per_row = (width * pixel).next_multiple_of(align);
    buffer.newTextureWithDescriptor_offset_bytesPerRow(&tdesc, offset, bytes_per_row).ok_or_else(|| Error::Buffer("unable to create the texture view of a typed Buffer".into()))
}

/// A resource Metal does not track hazards of (placed in a heap).
pub(crate) fn is_untracked(r: &dyn ResourceImpl) -> bool {
    r.as_any().downcast_ref::<MetalResource>().is_some_and(MetalResource::is_untracked)
}
