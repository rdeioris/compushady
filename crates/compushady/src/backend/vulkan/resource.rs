use std::any::Any;
use std::sync::{Arc, Mutex};

use ash::vk;

use super::format::{vk_family, vk_format};
use super::{Logical, vkerr};
use crate::backend::{HeapImpl, ResourceImpl, ResourceInfo, TileInfo};
use crate::copy::ResolvedCopy;
use crate::cross_device::HostBlock;
use crate::types::*;
use crate::{Error, Result};

/// The CPU mapping of a memory object, made on first use and kept until the memory is freed
/// (which unmaps it): mapping on every upload or readback made the driver map, and the CPU
/// fault in, the whole range again each time. Upload and Readback memory is HOST_COHERENT
/// (see `Logical::memory_type`), so writes and reads need no flush or invalidate.
///
/// One per memory object: resources placed in a heap share the heap's (a memory object can
/// be mapped only once).
pub(crate) struct Mapping {
    memory: vk::DeviceMemory,
    /// The address of the whole memory object; 0 until mapped.
    ptr: Mutex<usize>,
    /// The system memory this memory object imports (cross-device buffers).
    host: Option<Arc<HostBlock>>,
}

impl Mapping {
    fn new(memory: vk::DeviceMemory) -> Arc<Self> {
        Arc::new(Self { memory, ptr: Mutex::new(0), host: None })
    }

    /// Memory imported from `block`: its address is the CPU's (imported host memory is not
    /// mapped), and it outlives the memory object, which its owner frees before dropping this.
    fn imported(memory: vk::DeviceMemory, block: &Arc<HostBlock>) -> Arc<Self> {
        Arc::new(Self { memory, ptr: Mutex::new(block.ptr() as usize), host: Some(block.clone()) })
    }

    fn ptr(&self, d: &ash::Device) -> Result<*mut u8> {
        let mut ptr = self.ptr.lock().unwrap();
        if *ptr == 0 {
            let mapped = unsafe { d.map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(|e| Error::Backend(format!("Unable to Map VkDeviceMemory: {e}")))?;
            *ptr = mapped as usize;
        }
        Ok(*ptr as *mut u8)
    }
}

pub struct VulkanHeap {
    pub(crate) logical: Arc<Logical>,
    pub(crate) memory: vk::DeviceMemory,
    mapping: Arc<Mapping>,
    pub(crate) heap_type: HeapType,
    /// Size as requested (and reported).
    pub(crate) size: u64,
    /// Bytes actually allocated (driver padding included); placement is checked against this.
    pub(crate) allocated: u64,
}

/// Memory of ray tracing devices is device-addressable (buffers feed acceleration structures).
fn address_flags<'a>(logical: &Logical, info: vk::MemoryAllocateInfo<'a>, flags: &'a mut vk::MemoryAllocateFlagsInfo<'a>) -> vk::MemoryAllocateInfo<'a> {
    if logical.raytracing { info.push_next(flags) } else { info }
}

/// Allocate `size` bytes for `heap_type`, trying each suitable memory type in turn when one
/// is out of memory (a full BAR heap falls back to system memory). Returns the memory and its
/// type index.
fn allocate(logical: &Logical, bits: u32, heap_type: HeapType, size: u64) -> std::result::Result<(vk::DeviceMemory, u32), String> {
    let mut types = logical.memory_types(bits, heap_type);
    // An upload that would fill most of a small BAR heap (256 MiB without resizable BAR) goes to
    // system memory: the kernel can't keep it in VRAM, and moving it in and out at each
    // submission evicts the driver's own host-visible VRAM (RADV: a 10 ms dispatch on another
    // queue took 45 ms beside a 256 MB copy).
    if types.len() > 1 {
        let props = &logical.mem_props;
        types.retain(|&i| {
            let t = props.memory_types[i as usize];
            !t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)
                || size <= props.memory_heaps[t.heap_index as usize].size / 4 * 3
        });
    }
    let mut last = String::from("no compatible vulkan memory type");
    for index in types {
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = address_flags(logical, vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(index), &mut flags_info);
        match logical.allocate_memory(&info) {
            Ok(memory) => return Ok((memory, index)),
            Err(e @ (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY)) => last = e.to_string(),
            Err(e) => return Err(e.to_string()),
        }
    }
    Err(last)
}

/// The device extension shared memory handles come from, and the type compushady exports.
#[cfg(windows)]
pub(crate) const SHARED_EXTENSION: &std::ffi::CStr = ash::khr::external_memory_win32::NAME;
#[cfg(not(windows))]
pub(crate) const SHARED_EXTENSION: &std::ffi::CStr = ash::khr::external_memory_fd::NAME;
#[cfg(windows)]
const EXPORT_TYPE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
#[cfg(not(windows))]
const EXPORT_TYPE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

/// The buffer or image a dedicated allocation is for.
#[derive(Clone, Copy)]
enum Dedicated {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

/// The Vulkan handle type of memory to import here.
fn import_type(shared: &crate::SharedMemory) -> Result<vk::ExternalMemoryHandleTypeFlags> {
    let known: &[u32] = if cfg!(windows) { &[crate::SHARED_HANDLE_OPAQUE_WIN32, crate::SHARED_HANDLE_D3D12_RESOURCE, crate::SHARED_HANDLE_D3D11_TEXTURE] } else { &[crate::SHARED_HANDLE_OPAQUE_FD] };
    if !known.contains(&shared.handle_type) {
        return Err(Error::Unsupported(format!("importing shared memory of handle type {:#x} on Vulkan on this platform", shared.handle_type)));
    }
    Ok(vk::ExternalMemoryHandleTypeFlags::from_raw(shared.handle_type))
}

/// Allocate the dedicated, exportable memory of a `shared` resource, or import `import` for it.
/// Returns the memory, its type index and its size.
fn allocate_external(
    logical: &Logical,
    req: vk::MemoryRequirements,
    handle_type: vk::ExternalMemoryHandleTypeFlags,
    dedicated: Dedicated,
    import: Option<&crate::SharedMemory>,
) -> std::result::Result<(vk::DeviceMemory, u32, u64), String> {
    let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut dedicated_info = match dedicated {
        Dedicated::Buffer(b) => vk::MemoryDedicatedAllocateInfo::default().buffer(b),
        Dedicated::Image(i) => vk::MemoryDedicatedAllocateInfo::default().image(i),
    };
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
    #[cfg(windows)]
    let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default().handle_type(handle_type).handle(import.map_or(0, |s| s.handle) as usize as vk::HANDLE);
    #[cfg(not(windows))]
    let mut import_info = vk::ImportMemoryFdInfoKHR::default().handle_type(handle_type).fd(import.map_or(-1, |s| s.handle as i32));
    let fallback = logical.memory_types(req.memory_type_bits, HeapType::Default).first().copied().ok_or("no compatible vulkan memory type")?;
    let (size, index) = match import {
        // The exporter's size and type for Vulkan memory; D3D12 resources ignore the size and
        // take any type the resource allows.
        Some(s) => (if handle_type == vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE { req.size } else { s.size }, if s.memory_type == u32::MAX { fallback } else { s.memory_type }),
        None => (req.size, fallback),
    };
    if import.is_some_and(|s| handle_type != vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE && s.offset + req.size > s.size) {
        return Err(format!("the shared memory ({} bytes) is smaller than the resource needs ({} at offset {})", size, req.size, import.map_or(0, |s| s.offset)));
    }
    let mut info = address_flags(logical, vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(index), &mut flags_info);
    match import {
        Some(s) => {
            info = info.push_next(&mut import_info);
            if s.dedicated != 0 {
                info = info.push_next(&mut dedicated_info);
            }
        }
        None => info = info.push_next(&mut export).push_next(&mut dedicated_info),
    }
    let memory = logical.allocate_memory(&info).map_err(|e| e.to_string())?;
    Ok((memory, index, size))
}

/// The usage of a buffer of `desc`. `host`: over imported system memory, which is no
/// acceleration structure or micromap build input (a driver may refuse that usage for it); it
/// keeps its device address, by which indirect ray dispatches read their arguments.
fn buffer_usage(logical: &Logical, desc: &BufferDesc, host: bool) -> vk::BufferUsageFlags {
    use vk::BufferUsageFlags as U;
    let mut usage = U::TRANSFER_DST
        | U::TRANSFER_SRC
        | U::UNIFORM_BUFFER
        | U::STORAGE_BUFFER
        | U::UNIFORM_TEXEL_BUFFER
        | U::STORAGE_TEXEL_BUFFER
        | U::INDIRECT_BUFFER
        | U::INDEX_BUFFER
        | U::VERTEX_BUFFER;
    if logical.raytracing && !desc.sparse {
        usage |= U::SHADER_DEVICE_ADDRESS;
        if !host {
            usage |= U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
    }
    if logical.micromap.is_some() && !desc.sparse && !host {
        usage |= U::MICROMAP_BUILD_INPUT_READ_ONLY_EXT;
    }
    usage
}

/// Refuse buffers of `usage` the driver cannot `needed` (export or import) through `handle_type`.
fn check_external_buffer(logical: &Logical, usage: vk::BufferUsageFlags, handle_type: vk::ExternalMemoryHandleTypeFlags, needed: vk::ExternalMemoryFeatureFlags) -> Result<()> {
    let query = vk::PhysicalDeviceExternalBufferInfo::default().usage(usage).handle_type(handle_type);
    let mut props = vk::ExternalBufferProperties::default();
    unsafe { logical.instance.instance.get_physical_device_external_buffer_properties(logical.physical, &query, &mut props) };
    if !props.external_memory_properties.external_memory_features.contains(needed) {
        return Err(Error::Unsupported(format!("{needed:?} buffers of handle type {handle_type:?} on this Vulkan device")));
    }
    Ok(())
}

impl VulkanHeap {
    pub fn new(logical: Arc<Logical>, heap_type: HeapType, size: u64) -> Result<Self> {
        // Some drivers need more memory than a buffer's size (v3dv: +256 bytes): allocate what a
        // buffer spanning the whole heap requires, so a heap of N bytes holds an N-byte buffer.
        let probe = super::sharing(
            vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER),
            logical.concurrent(),
        );
        let allocated = match unsafe { logical.device.create_buffer(&probe, None) } {
            Ok(buffer) => {
                let req = unsafe { logical.device.get_buffer_memory_requirements(buffer) };
                unsafe { logical.device.destroy_buffer(buffer, None) };
                req.size.max(size)
            }
            Err(_) => size,
        };
        let (memory, _) = allocate(&logical, u32::MAX, heap_type, allocated).map_err(|e| Error::Heap(format!("unable to create vulkan Heap memory: {e}")))?;
        Ok(Self { logical, memory, mapping: Mapping::new(memory), heap_type, size, allocated })
    }
}

impl Drop for VulkanHeap {
    fn drop(&mut self) {
        unsafe { self.logical.free_memory(self.memory) };
    }
}

impl HeapImpl for VulkanHeap {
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
        self.logical.name(self.memory, label);
    }
}

pub(crate) enum Kind {
    Buffer { buffer: vk::Buffer, view: vk::BufferView },
    Image { image: vk::Image, view: vk::ImageView, extent: vk::Extent3D, format: vk::Format },
}

pub struct VulkanResource {
    pub(crate) logical: Arc<Logical>,
    pub(crate) kind: Kind,
    /// Memory owned by this resource (null when placed in a heap or sparse).
    owned_memory: vk::DeviceMemory,
    memory: vk::DeviceMemory,
    /// The CPU mapping of `memory` (its heap's for placed resources).
    mapping: Option<Arc<Mapping>>,
    offset: u64,
    info: ResourceInfo,
    tiles: TileInfo,
    _heap: Option<Arc<dyn HeapImpl>>,
    /// Set on mip views: the level they show and the texture they view (kept alive; its
    /// image and memory are not destroyed with the view).
    view_of: Option<(crate::view::ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Set on buffer views: the range they show and the buffer they view (kept alive; its
    /// `vk::Buffer`, in `Kind::Buffer`, is not destroyed with the view). `info` is the view's
    /// (`buffer_view_info`), and `Kind::Buffer`'s `view` its own texel view (typed views).
    buffer_view: Option<(crate::view::ResolvedBufferView, Arc<dyn ResourceImpl>)>,
    /// Mip level 0 alone, for textures with mipmaps: storage images and framebuffer
    /// attachments need single-level views (null otherwise: `view` is single-level).
    level0: vk::ImageView,
    /// The image's usage when it was created with EXTENDED_USAGE (mutable_format, NV12): each
    /// view then declares what its own format allows (`view_usage`). `None` otherwise.
    extended_usage: Option<vk::ImageUsageFlags>,
    /// The buffer's device address, fetched on first use (`device_address`).
    address: std::sync::OnceLock<u64>,
    /// The buffer or image of another copy of the crate (spec 2026-12-08-native-adopt, D13):
    /// this copy destroys only the views it made, never the buffer, image or memory.
    pub adopted: bool,
    /// Set on an image someone else owns and expects back as an attachment after every
    /// submission (`NATIVE_STATE_RENDER_TARGET`: COLOR_ATTACHMENT_OPTIMAL, `NATIVE_STATE_DEPTH_WRITE`:
    /// DEPTH_STENCIL_ATTACHMENT_OPTIMAL), and on its views: the layout it has while the tracker
    /// has it as a target (`layout_in`). Every other image is in GENERAL whatever its state.
    rest_layout: Option<vk::ImageLayout>,
    /// A swapchain image (and its views): in PRESENT_SRC_KHR where the tracker has it in
    /// COMMON, the state it rests in between submissions (`Swapchain::acquire`).
    present_rest: bool,
    /// The memory type index of a `shared` resource's allocation (`u32::MAX` otherwise).
    memory_type: u32,
    /// Windows: the driver's handle of a `shared` resource's memory, fetched once and closed
    /// with the resource. Every export duplicates it: drivers differ on whether each
    /// `vkGetMemoryWin32HandleKHR` returns a handle of its own (NVIDIA returns the same one).
    #[cfg_attr(not(windows), allow(dead_code))]
    shared_handle: std::sync::OnceLock<u64>,
    /// Made over memory another device or API exported (`Device::import_buffer`): an image
    /// acquires its contents instead of starting UNDEFINED, and nothing is exported again.
    imported: bool,
    /// A shading rate image (`DeviceImpl::create_shading_rate_image`).
    shading_rate: bool,
    /// A density map (`DeviceImpl::create_density_map`).
    density_map: bool,
}

fn heap_of(heap: &Arc<dyn HeapImpl>) -> Result<&VulkanHeap> {
    heap.as_any().downcast_ref::<VulkanHeap>().ok_or_else(|| Error::Value("Expected a vulkan Heap object".into()))
}

/// The attachment usage of a new texture: depth target for depth formats, colour target for
/// non-sparse 1D/2D textures of formats that support it.
fn attachment_usage(desc: &TextureDesc, features: vk::FormatFeatureFlags) -> vk::ImageUsageFlags {
    if desc.format.is_depth() {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
    } else if !desc.sparse && desc.dimension != TextureDimension::D3 && features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    } else {
        vk::ImageUsageFlags::empty()
    }
}

fn texture_error(dim: TextureDimension, msg: String) -> Error {
    match dim {
        TextureDimension::D1 => Error::Texture1D(msg),
        TextureDimension::D2 => Error::Texture2D(msg),
        TextureDimension::D3 => Error::Texture3D(msg),
    }
}

/// The row pitch and size a texture of `desc` reports.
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

/// The usage and create flags of the image of a texture of `desc`. Both copies sharing a
/// device compute the same from the same `desc` and device features: an adopter's views
/// declare what the exporter's image has.
fn texture_usage(logical: &Logical, desc: &TextureDesc) -> Result<(vk::ImageUsageFlags, vk::ImageCreateFlags)> {
    let format = vk_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
    let features = logical.format_features(format);
    // The usage the format's optimal-tiling features allow (depth textures: depth targets
    // and SRVs, no storage).
    let usage_of = |f: vk::FormatFeatureFlags| {
        let mut usage = vk::ImageUsageFlags::empty();
        if f.contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST) {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        }
        if f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) && !desc.format.is_depth() {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        usage
    };
    let mut flags = vk::ImageCreateFlags::empty();
    if desc.format.is_planar() && !logical.view_reinterpretation {
        return Err(Error::Unsupported(format!("{} textures on this device (no imageViewFormatReinterpretation for plane views)", desc.format.name().unwrap_or("?"))));
    }
    let mut usage = if desc.format.is_planar() {
        // Sampled, written and copied through its plane views.
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if super::format::plane_formats(desc.format).iter().all(|f| logical.format_features(*f).contains(vk::FormatFeatureFlags::STORAGE_IMAGE)) {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        usage
    } else if desc.mutable_format {
        // Views may use any format of the family, with what that format allows.
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        vk_family(desc.format).into_iter().fold(vk::ImageUsageFlags::empty(), |u, f| u | usage_of(logical.format_features(f)))
    } else {
        usage_of(features)
    };
    usage |= attachment_usage(desc, features);
    if desc.transient {
        // A target alone, which a tiler need never back with memory (`TextureDesc::transient`).
        let target = attachment_usage(desc, features);
        if target.is_empty() || desc.sparse || desc.shared || desc.mutable_format || desc.subsampled || desc.format.is_planar() {
            return Err(Error::Unsupported(format!("a transient {} texture (a plain render or depth target only)", desc.format.name().unwrap_or("?"))));
        }
        return Ok((target | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT, vk::ImageCreateFlags::empty()));
    }
    if desc.samples > 1 || desc.no_storage {
        // A target, an SRV and a resolve or clear: never storage (Mali keeps such an image
        // AFBC-compressed).
        usage &= !vk::ImageUsageFlags::STORAGE;
    }
    if desc.sparse {
        flags |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::SPARSE_ALIASED;
    }
    if cube_compatible(desc) {
        // Cube views (ViewDesc::cube) need it at creation; it costs nothing otherwise.
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if desc.subsampled {
        // A target and an SRV, nothing else (no copies of a subsampled image).
        usage &= vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        flags |= vk::ImageCreateFlags::SUBSAMPLED_EXT;
    }
    Ok((usage, flags))
}

/// The images `texture_usage` creates CUBE_COMPATIBLE: square 2D textures of at least 6 slices,
/// single-sampled, not sparse.
fn cube_compatible(desc: &TextureDesc) -> bool {
    desc.dimension == TextureDimension::D2 && desc.width == desc.height && desc.slices >= 6 && desc.samples <= 1 && !desc.sparse && !desc.subsampled
}

/// `DeviceImpl::sample_counts`: the counts among 2, 4 and 8 an image of `format` created as
/// `new_texture` creates a multisampled one can have.
pub(crate) fn sample_counts(logical: &Logical, format: crate::Format) -> u32 {
    let desc = TextureDesc::d2(1, 1, format).with_samples(2);
    let (Some(vk), Ok((usage, flags))) = (vk_format(format), texture_usage(logical, &desc)) else { return 0 };
    let props = unsafe { logical.instance.instance.get_physical_device_image_format_properties(logical.physical, vk, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, flags) };
    props.map_or(0, |p| p.sample_counts.as_raw() & (2 | 4 | 8))
}

/// The views `new_texture` makes of `image` (also those of an adopted texture): the default
/// view (NV12 and P010: plane 0 alone; depth-stencil: DEPTH | STENCIL), mip 0 alone for textures
/// with mipmaps (null otherwise), and the image's usage when it has EXTENDED_USAGE.
fn texture_views(logical: &Logical, image: vk::Image, desc: &TextureDesc, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Result<(vk::ImageView, vk::ImageView, Option<vk::ImageUsageFlags>)> {
    let d = &logical.device;
    let format = vk_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
    let err = |m: String| texture_error(desc.dimension, m);
    let view_type = match desc.dimension {
        TextureDimension::D1 => if desc.slices > 1 { vk::ImageViewType::TYPE_1D_ARRAY } else { vk::ImageViewType::TYPE_1D },
        TextureDimension::D2 => if desc.slices > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D },
        TextureDimension::D3 => vk::ImageViewType::TYPE_3D,
    };
    // Planar: the default view is plane 0 (never bound: the core refuses binding
    // the whole texture). Depth-stencil: the image's own format with DEPTH | STENCIL.
    let (view_format, view_range) = if desc.format.is_planar() {
        (super::format::plane_formats(desc.format)[0], range(format, 0, desc.slices).aspect_mask(plane_aspect(format, crate::Plane::Y)))
    } else {
        (format, range(format, 0, desc.slices).level_count(desc.mips.max(1)))
    };
    // An EXTENDED_USAGE image's usage is its family's: each view declares what its own format allows.
    let extended = flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE);
    let mut view_usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage(logical, view_format, usage));
    let mut view_info = vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(view_format).subresource_range(view_range);
    if extended {
        view_info = view_info.push_next(&mut view_usage_info);
    }
    let view = unsafe { d.create_image_view(&view_info, None) }.map_err(|e| err(format!("unable to create vulkan Image View: {e}")))?;
    let mut level0 = vk::ImageView::null();
    if desc.mips > 1 {
        let mut level0_usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage(logical, format, usage));
        let mut level0_info = vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(format).subresource_range(range(format, 0, desc.slices));
        if extended {
            level0_info = level0_info.push_next(&mut level0_usage_info);
        }
        level0 = match unsafe { d.create_image_view(&level0_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe { d.destroy_image_view(view, None) };
                return Err(err(format!("unable to create vulkan Image View: {e}")));
            }
        };
    }
    Ok((view, level0, extended.then_some(usage)))
}

impl VulkanResource {
    /// The image was created CUBE_COMPATIBLE (`texture_usage`); adopted images may not be.
    fn cube_compatible(&self) -> bool {
        !self.adopted && self.info.texture.is_some_and(|t| cube_compatible(&t))
    }

    /// The `range` of a buffer descriptor of type `t`: the whole buffer, or the first
    /// `maxUniformBufferRange` bytes of a CBV (a uniform block cannot address more) and the
    /// first `maxStorageBufferRange` bytes of a storage buffer (the core refused the views whose
    /// whole elements do not fit; past the limit the driver wraps or drops accesses).
    pub(crate) fn descriptor_range(&self, t: vk::DescriptorType) -> u64 {
        // A buffer view's own size (`info`).
        let size = self.info.size;
        match t {
            vk::DescriptorType::UNIFORM_BUFFER => size.min(self.logical.max_uniform_buffer_range),
            vk::DescriptorType::STORAGE_BUFFER => size.min(self.logical.max_storage_buffer_range),
            _ => size,
        }
    }

    pub fn new_buffer(logical: Arc<Logical>, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        Self::build_buffer(logical, desc, heap, None, None)
    }

    /// A new buffer; with `import`, over that memory instead of memory of its own (the core
    /// checked the description and that the device shares memory). With `host`, over that system
    /// memory, which satisfies `host_layout`.
    pub(crate) fn build_buffer(
        logical: Arc<Logical>,
        desc: &BufferDesc,
        heap: Option<(&Arc<dyn HeapImpl>, u64)>,
        import: Option<&crate::SharedMemory>,
        host: Option<&Arc<HostBlock>>,
    ) -> Result<Self> {
        let d = &logical.device;
        let external = match (import, host) {
            (Some(s), _) => Some(import_type(s)?),
            (None, Some(_)) => Some(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT),
            (None, None) => desc.shared.then_some(EXPORT_TYPE),
        };
        let mut external_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(external.unwrap_or_default());
        let sparse_supported = logical.features.sparse_binding != 0 && logical.queue_sparse;
        if desc.sparse && !sparse_supported {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let format = match desc.format {
            Some(f) => Some(vk_format(f).ok_or_else(|| Error::Buffer("invalid pixel format".into()))?),
            None => None,
        };
        // Shared across the queue families in use (spec 2026-12-02-async-queues §6.2).
        let mut info = super::sharing(vk::BufferCreateInfo::default(), logical.concurrent()).size(desc.size).usage(buffer_usage(&logical, desc, host.is_some()));
        if desc.sparse {
            info = info.flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY | vk::BufferCreateFlags::SPARSE_ALIASED);
        }
        if let Some(handle_type) = external {
            let needed = if import.is_some() || host.is_some() { vk::ExternalMemoryFeatureFlags::IMPORTABLE } else { vk::ExternalMemoryFeatureFlags::EXPORTABLE };
            check_external_buffer(&logical, info.usage, handle_type, needed)?;
            info = info.push_next(&mut external_info);
        }
        let buffer = unsafe { d.create_buffer(&info, None) }.map_err(|e| Error::Buffer(format!("unable to create vulkan Buffer: {e}")))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let mut res = Self {
            logical: logical.clone(),
            kind: Kind::Buffer { buffer, view: vk::BufferView::null() },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info: ResourceInfo {
                texture: None,
                buffer: Some(*desc),
                size: desc.size,
                heap_size: req.size,
                row_pitch: 0,
                heap_type: desc.heap_type,
            },
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: None,
            level0: vk::ImageView::null(),
            extended_usage: None,
            address: std::sync::OnceLock::new(),
            adopted: false,
            rest_layout: None,
            present_rest: false,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: import.is_some(),
            shading_rate: false, density_map: false,
        };
        if desc.sparse {
            res.tiles = TileInfo {
                tile_width: req.alignment as u32,
                tile_height: 1,
                tile_depth: 1,
                tiles_x: req.size.div_ceil(req.alignment) as u32,
                tiles_y: 1,
                tiles_z: 1,
            };
        } else {
            match (external, host) {
                (_, Some(block)) => res.attach_host(req, block)?,
                (Some(handle_type), None) => res.attach_external(req, handle_type, Dedicated::Buffer(buffer), import, Error::Buffer)?,
                (None, None) => res.attach_memory(req, desc.heap_type, heap, Error::Buffer)?,
            }
            unsafe { d.bind_buffer_memory(buffer, res.memory, res.offset) }
                .map_err(|e| Error::Buffer(format!("unable to bind vulkan Buffer memory: {e}")))?;
        }
        // A typed buffer past maxTexelBufferElements gets no view (VUID-VkBufferViewCreateInfo-range-04059):
        // it can still be copied or bound as a CBV, and the core refuses its SRVs and UAVs.
        let texels = desc.format.and_then(|f| f.pixel_size()).map_or(0, |p| desc.size / p as u64);
        if let Some(format) = format.filter(|_| texels <= logical.max_texel_buffer_elements) {
            let view = unsafe {
                d.create_buffer_view(&vk::BufferViewCreateInfo::default().buffer(buffer).format(format).range(vk::WHOLE_SIZE), None)
            }
            .map_err(|e| Error::Buffer(format!("unable to create vulkan Buffer View: {e}")))?;
            res.kind = Kind::Buffer { buffer, view };
        }
        Ok(res)
    }

    /// What `DeviceImpl::host_buffer_layout` returns: a driver may need more than the buffer's size.
    pub(crate) fn host_layout(logical: &Logical, desc: &BufferDesc) -> Result<(u64, u64)> {
        let (handle_type, usage) = (vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, buffer_usage(logical, desc, true));
        check_external_buffer(logical, usage, handle_type, vk::ExternalMemoryFeatureFlags::IMPORTABLE)?;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let info = super::sharing(vk::BufferCreateInfo::default(), logical.concurrent()).size(desc.size).usage(usage).push_next(&mut external);
        let buffer = unsafe { logical.device.create_buffer(&info, None) }.map_err(|e| Error::Buffer(format!("unable to create vulkan Buffer: {e}")))?;
        let size = unsafe { logical.device.get_buffer_memory_requirements(buffer) }.size;
        unsafe { logical.device.destroy_buffer(buffer, None) };
        Ok((size, logical.host_import_alignment))
    }

    /// Import `block` as this buffer's memory.
    fn attach_host(&mut self, req: vk::MemoryRequirements, block: &Arc<HostBlock>) -> Result<()> {
        use vk::ExternalMemoryHandleTypeFlags as T;
        let l = self.logical.clone();
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        // ash 0.38 has no wrapper for this one: the raw function.
        let host = ash::ext::external_memory_host::Device::new(&l.instance.instance, &l.device);
        unsafe { (host.fp().get_memory_host_pointer_properties_ext)(host.device(), T::HOST_ALLOCATION_EXT, block.ptr().cast(), &mut props) }
            .result()
            .map_err(|e| Error::Buffer(format!("the driver imports no system memory: {e}")))?;
        // Coherent, cached where there is such a type: Readback's choice.
        let bits = req.memory_type_bits & props.memory_type_bits;
        let index = *l.memory_types(bits, HeapType::Readback).first().ok_or_else(|| Error::Buffer("no coherent vulkan memory type for imported system memory".into()))?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(T::HOST_ALLOCATION_EXT).host_pointer(block.ptr().cast());
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = address_flags(&l, vk::MemoryAllocateInfo::default().allocation_size(block.size()).memory_type_index(index), &mut flags).push_next(&mut import);
        let memory = l.allocate_memory(&info).map_err(|e| Error::Buffer(format!("unable to import system memory: {e}")))?;
        self.owned_memory = memory;
        self.memory = memory;
        self.mapping = Some(Mapping::imported(memory, block));
        Ok(())
    }

    fn attach_memory(
        &mut self,
        req: vk::MemoryRequirements,
        heap_type: HeapType,
        heap: Option<(&Arc<dyn HeapImpl>, u64)>,
        err: fn(String) -> Error,
    ) -> Result<()> {
        if let Some((heap_arc, offset)) = heap {
            let h = heap_of(heap_arc)?;
            if !Arc::ptr_eq(&h.logical, &self.logical) {
                return Err(err("Cannot use heap from a different device".into()));
            }
            if h.heap_type != heap_type {
                return Err(err("Unsupported heap type".into()));
            }
            if offset + req.size > h.allocated {
                return Err(err(format!(
                    "supplied heap is not big enough for the resource size: (offset {offset}) {} (required {})",
                    h.size, req.size
                )));
            }
            self.memory = h.memory;
            self.mapping = Some(h.mapping.clone());
            self.offset = offset;
            self._heap = Some(heap_arc.clone());
        } else {
            let (memory, _) = allocate(&self.logical, req.memory_type_bits, heap_type, req.size).map_err(|e| err(format!("unable to allocate vulkan memory: {e}")))?;
            self.owned_memory = memory;
            self.memory = memory;
            self.mapping = Some(Mapping::new(memory));
            self.offset = 0;
        }
        Ok(())
    }

    /// Memory for a transient texture (`TextureDesc::transient`): of a `LAZILY_ALLOCATED` type
    /// where the device has one the image allows (a tiler's, which commits pages only if the
    /// image is ever written out), else of the Default heap's.
    fn attach_lazy(&mut self, req: vk::MemoryRequirements, err: fn(String) -> Error) -> Result<()> {
        let props = &self.logical.mem_props;
        let lazy = (0..props.memory_type_count).find(|&i| {
            req.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
        });
        let Some(index) = lazy else {
            return self.attach_memory(req, HeapType::Default, None, err);
        };
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index);
        let memory = self.logical.allocate_memory(&info).map_err(|e| err(format!("unable to allocate lazily allocated vulkan memory: {e}")))?;
        self.owned_memory = memory;
        self.memory = memory;
        self.mapping = Some(Mapping::new(memory));
        self.offset = 0;
        self.memory_type = index;
        Ok(())
    }

    /// Dedicated memory for a `shared` resource, or the memory of `import`.
    fn attach_external(
        &mut self,
        req: vk::MemoryRequirements,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
        dedicated: Dedicated,
        import: Option<&crate::SharedMemory>,
        err: fn(String) -> Error,
    ) -> Result<()> {
        let what = if import.is_some() { "import the shared memory" } else { "allocate shared vulkan memory" };
        let (memory, index, size) = allocate_external(&self.logical, req, handle_type, dedicated, import).map_err(|e| err(format!("unable to {what}: {e}")))?;
        self.owned_memory = memory;
        self.memory = memory;
        self.mapping = Some(Mapping::new(memory));
        self.offset = import.map_or(0, |s| s.offset);
        self.memory_type = index;
        self.info.heap_size = size;
        Ok(())
    }

    pub fn new_texture(logical: Arc<Logical>, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Self> {
        Self::build_texture(logical, desc, heap, None, vk::ImageUsageFlags::empty())
    }

    /// A shading rate image of `width` x `height` tiles: an R8_UINT image that is also a
    /// fragment shading rate attachment.
    pub fn new_shading_rate_image(logical: Arc<Logical>, width: u32, height: u32) -> Result<Self> {
        let desc = TextureDesc::d2(width, height, crate::SHADING_RATE_IMAGE_FORMAT);
        let mut image = Self::build_texture(logical, &desc, None, None, vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR)?;
        image.shading_rate = true;
        Ok(image)
    }

    /// A density map of `width` x `height` texels, `slices` layers: an R8G8_UNORM image that is
    /// also a fragment density map attachment.
    pub fn new_density_map(logical: Arc<Logical>, width: u32, height: u32, slices: u32) -> Result<Self> {
        let desc = TextureDesc::d2(width, height, crate::DENSITY_MAP_FORMAT).with_slices(slices);
        let mut image = Self::build_texture(logical, &desc, None, None, vk::ImageUsageFlags::FRAGMENT_DENSITY_MAP_EXT)?;
        image.density_map = true;
        Ok(image)
    }

    /// As `build_buffer`, for a texture.
    pub(crate) fn build_texture(logical: Arc<Logical>, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>, import: Option<&crate::SharedMemory>, extra_usage: vk::ImageUsageFlags) -> Result<Self> {
        let d = &logical.device;
        let external = match import {
            Some(s) => Some(import_type(s)?),
            None => desc.shared.then_some(EXPORT_TYPE),
        };
        let mut external_info = vk::ExternalMemoryImageCreateInfo::default().handle_types(external.unwrap_or_default());
        let format = vk_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let sparse_supported = logical.features.sparse_binding != 0 && logical.queue_sparse;
        if desc.sparse && !sparse_supported {
            return Err(Error::Value("sparse resources are not supported".into()));
        }
        let image_type = match desc.dimension {
            TextureDimension::D1 => vk::ImageType::TYPE_1D,
            TextureDimension::D2 => vk::ImageType::TYPE_2D,
            TextureDimension::D3 => vk::ImageType::TYPE_3D,
        };
        let extent = vk::Extent3D { width: desc.width, height: desc.height, depth: desc.depth };
        let (usage, flags) = texture_usage(&logical, desc)?;
        let usage = usage | extra_usage;
        // A format (or a usage of it) the device lacks is refused here, not by the validation layers.
        let samples = vk::SampleCountFlags::from_raw(desc.samples.max(1));
        let supported = !usage.is_empty()
            && unsafe { logical.instance.instance.get_physical_device_image_format_properties(logical.physical, format, image_type, vk::ImageTiling::OPTIMAL, usage, flags) }
                .is_ok_and(|p| p.sample_counts.contains(samples));
        if !supported {
            return Err(Error::Unsupported(format!("{} textures ({image_type:?}, {usage:?}) on this device", desc.format.name().unwrap_or("?"))));
        }
        if let Some(handle_type) = external {
            let mut external_query = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle_type);
            let query = vk::PhysicalDeviceImageFormatInfo2::default().format(format).ty(image_type).tiling(vk::ImageTiling::OPTIMAL).usage(usage).flags(flags).push_next(&mut external_query);
            let mut external_props = vk::ExternalImageFormatProperties::default();
            let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
            let known = unsafe { logical.instance.instance.get_physical_device_image_format_properties2(logical.physical, &query, &mut props) }.is_ok();
            let needed = if import.is_some() { vk::ExternalMemoryFeatureFlags::IMPORTABLE } else { vk::ExternalMemoryFeatureFlags::EXPORTABLE };
            if !known || !external_props.external_memory_properties.external_memory_features.contains(needed) {
                return Err(Error::Unsupported(format!("{needed:?} {} textures of handle type {handle_type:?} on this Vulkan device", desc.format.name().unwrap_or("?"))));
            }
        }
        // Shared across the queue families in use (spec 2026-12-02-async-queues §6.2).
        let mut info = super::sharing(vk::ImageCreateInfo::default(), logical.concurrent())
            .image_type(image_type)
            .format(format)
            .extent(extent)
            .mip_levels(desc.mips.max(1))
            .array_layers(desc.slices)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .flags(flags);
        if external.is_some() {
            info = info.push_next(&mut external_info);
        }
        let err = |m: String| texture_error(desc.dimension, m);
        let image = unsafe { d.create_image(&info, None) }.map_err(|e| err(format!("unable to create vulkan Image: {e}")))?;
        let req = unsafe { d.get_image_memory_requirements(image) };
        let (row_pitch, size) = texture_size(desc);
        let mut res = Self {
            logical: logical.clone(),
            kind: Kind::Image { image, view: vk::ImageView::null(), extent, format },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: req.size, row_pitch, heap_type: HeapType::Default },
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: None,
            level0: vk::ImageView::null(),
            extended_usage: None,
            address: std::sync::OnceLock::new(),
            adopted: false,
            rest_layout: None,
            present_rest: false,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: import.is_some(),
            shading_rate: false, density_map: false,
        };
        if desc.sparse {
            let reqs = unsafe { d.get_image_sparse_memory_requirements(image) };
            if let Some(r) = reqs.iter().find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR)) {
                let g = r.format_properties.image_granularity;
                res.tiles = TileInfo {
                    tile_width: g.width,
                    tile_height: g.height,
                    tile_depth: g.depth,
                    tiles_x: desc.width.div_ceil(g.width),
                    tiles_y: desc.height.div_ceil(g.height),
                    tiles_z: desc.depth.div_ceil(g.depth),
                };
            }
        } else {
            let e: fn(String) -> Error = match desc.dimension {
                TextureDimension::D1 => Error::Texture1D,
                TextureDimension::D2 => Error::Texture2D,
                TextureDimension::D3 => Error::Texture3D,
            };
            match external {
                Some(handle_type) => res.attach_external(req, handle_type, Dedicated::Image(image), import, e)?,
                // MoltenVK resolves an integer target to sample zero outside the pass, reading
                // the samples from memory: a lazily allocated (memoryless) one has none.
                None if desc.transient && heap.is_none() && !(res.logical.portability && desc.format.is_integer()) => res.attach_lazy(req, e)?,
                None => res.attach_memory(req, HeapType::Default, heap, e)?,
            }
            unsafe { d.bind_image_memory(image, res.memory, res.offset) }.map_err(|e| err(format!("unable to bind vulkan Image memory: {e}")))?;
        }
        let (view, level0, extended_usage) = texture_views(&logical, image, desc, usage, flags)?;
        res.kind = Kind::Image { image, view, extent, format };
        res.level0 = level0;
        res.extended_usage = extended_usage;
        // The image is still UNDEFINED: the core records `record_init` before any use.
        Ok(res)
    }

    /// A buffer of another copy of the crate (spec 2026-12-08-native-adopt §3.2): its
    /// `VkBuffer` bound at `native.offset` in its `VkDeviceMemory`, described by `desc`. Only
    /// Default buffers (D12: the exporter owns the mapping of host-visible memory).
    ///
    /// # Safety
    /// `native` names a live buffer of `desc` on this `VkDevice`, outliving the result.
    pub unsafe fn adopt_buffer(logical: Arc<Logical>, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse Vulkan buffer".into()));
        }
        if desc.heap_type != HeapType::Default {
            return Err(Error::Unsupported("adopting an Upload or Readback buffer on Vulkan (its memory is mapped by the exporter)".into()));
        }
        use vk::Handle;
        let buffer = vk::Buffer::from_raw(native.handles[0]);
        let memory = vk::DeviceMemory::from_raw(native.handles[1]);
        if buffer == vk::Buffer::null() || memory == vk::DeviceMemory::null() {
            return Err(Error::Value("the native buffer has a null VkBuffer or VkDeviceMemory".into()));
        }
        let d = &logical.device;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let mut res = Self {
            logical: logical.clone(),
            kind: Kind::Buffer { buffer, view: vk::BufferView::null() },
            owned_memory: vk::DeviceMemory::null(),
            memory,
            mapping: None,
            offset: native.offset,
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: req.size, row_pitch: 0, heap_type: desc.heap_type },
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: None,
            level0: vk::ImageView::null(),
            extended_usage: None,
            address: std::sync::OnceLock::new(),
            adopted: true,
            rest_layout: None,
            present_rest: false,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: false,
            shading_rate: false, density_map: false,
        };
        // As `new_buffer`: a typed buffer gets its texel view (none past maxTexelBufferElements).
        let format = match desc.format {
            Some(f) => Some(vk_format(f).ok_or_else(|| Error::Buffer("invalid pixel format".into()))?),
            None => None,
        };
        let texels = desc.format.and_then(|f| f.pixel_size()).map_or(0, |p| desc.size / p as u64);
        if let Some(format) = format.filter(|_| texels <= logical.max_texel_buffer_elements) {
            let view = unsafe { d.create_buffer_view(&vk::BufferViewCreateInfo::default().buffer(buffer).format(format).range(vk::WHOLE_SIZE), None) }
                .map_err(|e| Error::Buffer(format!("unable to create vulkan Buffer View: {e}")))?;
            res.kind = Kind::Buffer { buffer, view };
        }
        Ok(res)
    }

    /// A texture of another copy of the crate: its `VkImage`, in GENERAL (it rests there, D10),
    /// with views of this copy's own made as `new_texture` makes them, from the same usage.
    ///
    /// Or, with `native.state` a render target state, an image someone else owns (an OpenXR
    /// swapchain image), in COLOR_ATTACHMENT_OPTIMAL or DEPTH_STENCIL_ATTACHMENT_OPTIMAL: it is
    /// in that layout whenever the tracker has it as a target and in GENERAL otherwise
    /// (`layout_in`), so the core's barriers to and from its resting state are its layout
    /// transitions. Its memory is the owner's business: `handles[1]` may be null.
    ///
    /// # Safety
    /// `native` names a live image of `desc` on this `VkDevice`, outliving the result, in the
    /// layout of `native.state`.
    pub unsafe fn adopt_texture(logical: Arc<Logical>, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Self> {
        use vk::Handle;
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse Vulkan texture".into()));
        }
        let format = vk_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let image = vk::Image::from_raw(native.handles[0]);
        let memory = vk::DeviceMemory::from_raw(native.handles[1]);
        let rest_layout = match native.state {
            crate::NATIVE_STATE_RENDER_TARGET => Some(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            // One layout for both aspects, while the tracker follows the depth and stencil
            // planes one by one: only formats of one plane.
            crate::NATIVE_STATE_DEPTH_WRITE if desc.format.has_stencil() => {
                return Err(Error::Unsupported("adopting a depth texture with stencil as a depth target on Vulkan (D32_FLOAT only)".into()));
            }
            crate::NATIVE_STATE_DEPTH_WRITE => Some(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            _ => None,
        };
        if image == vk::Image::null() {
            return Err(Error::Value("the native texture has a null VkImage".into()));
        }
        // Another copy's image comes with its memory (it is exported again with it).
        if memory == vk::DeviceMemory::null() && rest_layout.is_none() {
            return Err(Error::Value("the native texture has a null VkDeviceMemory (only a render target is adopted without its memory)".into()));
        }
        let (usage, flags) = texture_usage(&logical, desc)?;
        let req = unsafe { logical.device.get_image_memory_requirements(image) };
        let (row_pitch, size) = texture_size(desc);
        let (view, level0, extended_usage) = texture_views(&logical, image, desc, usage, flags)?;
        let extent = vk::Extent3D { width: desc.width, height: desc.height, depth: desc.depth };
        Ok(Self {
            logical,
            kind: Kind::Image { image, view, extent, format },
            owned_memory: vk::DeviceMemory::null(),
            memory,
            mapping: None,
            offset: native.offset,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: req.size, row_pitch, heap_type: HeapType::Default },
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: None,
            level0,
            extended_usage,
            address: std::sync::OnceLock::new(),
            adopted: true,
            rest_layout,
            present_rest: false,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: false,
            shading_rate: false, density_map: false,
        })
    }

    /// A density map of someone else's (`Device::adopt_density_map`): only ever the density
    /// map attachment of a pass, in the layout it rests in.
    ///
    /// # Safety
    /// `native` names a live R8G8_UNORM image of `width` x `height` on this `VkDevice`, with
    /// FRAGMENT_DENSITY_MAP usage, in FRAGMENT_DENSITY_MAP_OPTIMAL_EXT, outliving the result.
    pub unsafe fn adopt_density_map(logical: Arc<Logical>, native: &crate::NativeResource, width: u32, height: u32, slices: u32) -> Result<Self> {
        use vk::Handle;
        let desc = TextureDesc::d2(width, height, crate::DENSITY_MAP_FORMAT).with_slices(slices);
        let image = vk::Image::from_raw(native.handles[0]);
        if image == vk::Image::null() {
            return Err(Error::Value("the native density map has a null VkImage".into()));
        }
        let req = unsafe { logical.device.get_image_memory_requirements(image) };
        let (row_pitch, size) = texture_size(&desc);
        let (view, level0, extended_usage) = texture_views(&logical, image, &desc, vk::ImageUsageFlags::FRAGMENT_DENSITY_MAP_EXT, vk::ImageCreateFlags::empty())?;
        let extent = vk::Extent3D { width, height, depth: 1 };
        Ok(Self {
            logical,
            kind: Kind::Image { image, view, extent, format: vk::Format::R8G8_UNORM },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info: ResourceInfo { texture: Some(desc), buffer: None, size, heap_size: req.size, row_pitch, heap_type: HeapType::Default },
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: None,
            level0,
            extended_usage,
            address: std::sync::OnceLock::new(),
            adopted: true,
            rest_layout: Some(vk::ImageLayout::FRAGMENT_DENSITY_MAP_OPTIMAL_EXT),
            present_rest: false,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: false,
            shading_rate: false,
            density_map: true,
        })
    }

    /// The layout the image is in while the tracker has it in `access`: GENERAL, except a
    /// target of someone else's (`rest_layout`) while it is a target, and a swapchain image
    /// while it rests (`present_rest`).
    pub(crate) fn layout_in(&self, access: crate::tracker::Access) -> vk::ImageLayout {
        use crate::tracker::Access;
        match (self.rest_layout, access) {
            (_, Access::Common) if self.present_rest => vk::ImageLayout::PRESENT_SRC_KHR,
            (Some(layout), Access::ColorTarget | Access::DepthTarget) => layout,
            (Some(layout), Access::ShadingRate) if self.density_map => layout,
            _ => vk::ImageLayout::GENERAL,
        }
    }

    /// Swapchain image `image` as a texture of `desc`. Neither the image nor memory is this
    /// object's; it rests in PRESENT_SRC_KHR.
    pub(crate) fn wrap_swapchain_image(logical: Arc<Logical>, image: vk::Image, desc: &TextureDesc) -> Result<Self> {
        let format = vk_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let (usage, flags) = texture_usage(&logical, desc)?;
        let (row_pitch, size) = texture_size(desc);
        let (view, level0, extended_usage) = texture_views(&logical, image, desc, usage, flags)?;
        let extent = vk::Extent3D { width: desc.width, height: desc.height, depth: 1 };
        Ok(Self {
            logical,
            kind: Kind::Image { image, view, extent, format },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default },
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: None,
            level0,
            extended_usage,
            address: std::sync::OnceLock::new(),
            adopted: true,
            rest_layout: None,
            present_rest: true,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: false,
            shading_rate: false, density_map: false,
        })
    }

    /// The layout the image is in as an attachment of a pass (`layout_in` a target access).
    pub(crate) fn target_layout(&self) -> vk::ImageLayout {
        self.rest_layout.unwrap_or(vk::ImageLayout::GENERAL)
    }

    /// Move a new image to GENERAL, the layout images live in between operations (as in the
    /// legacy backend).
    pub(crate) fn record_init(&self, d: &ash::Device, cmd: vk::CommandBuffer) -> Result<()> {
        let (Kind::Image { image, format, .. }, Some(t)) = (&self.kind, self.info.texture) else {
            return Err(Error::Value("only textures are initialized".into()));
        };
        // An imported image keeps what its exporter wrote: acquired from the external owner in
        // GENERAL, where shared images rest (UNDEFINED would let the driver discard it). To one
        // family where the image is EXCLUSIVE: the main queue's, which runs the init list.
        let (old, src, dst) = if self.imported {
            let dst = if self.logical.concurrent().len() > 1 { vk::QUEUE_FAMILY_IGNORED } else { self.logical.queues[0].family };
            (vk::ImageLayout::GENERAL, vk::QUEUE_FAMILY_EXTERNAL, dst)
        } else {
            // No ownership transfer: images used on several queue families are CONCURRENT.
            (vk::ImageLayout::UNDEFINED, vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
        };
        let barrier = vk::ImageMemoryBarrier::default()
            .src_queue_family_index(src)
            .dst_queue_family_index(dst)
            .image(*image)
            .old_layout(old)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .subresource_range(range(*format, 0, t.slices).level_count(t.mips.max(1)));
        unsafe {
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[barrier])
        };
        Ok(())
    }

    /// The image and format of a texture (`None` for buffers).
    pub(crate) fn image(&self) -> Option<(vk::Image, vk::Format)> {
        match self.kind {
            Kind::Image { image, format, .. } => Some((image, format)),
            Kind::Buffer { .. } => None,
        }
    }

    /// Record a validated resolve of this multisampled colour texture into `dst` (`Op::Resolve`):
    /// both in GENERAL around it, as for copies.
    pub(crate) fn record_resolve(&self, d: &ash::Device, cmd: vk::CommandBuffer, dst: &dyn ResourceImpl) -> Result<()> {
        let dst = dst.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))?;
        let (Kind::Image { image: s, format: sf, extent, .. }, Kind::Image { image: t, format: tf, .. }) = (&self.kind, &dst.kind) else {
            return Err(Error::Value("resolve takes textures".into()));
        };
        // Every slice into the slice of the same index (a multiview pass's targets).
        let slices = self.info.slices().max(1);
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(slices);
        let region = vk::ImageResolve::default().src_subresource(layers).dst_subresource(layers).extent(*extent);
        unsafe {
            for slice in 0..slices {
                transition(d, cmd, *s, *sf, slice, 0, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                transition(d, cmd, *t, *tf, slice, 0, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            }
            d.cmd_resolve_image(cmd, *s, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, *t, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            for slice in 0..slices {
                transition(d, cmd, *s, *sf, slice, 0, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                transition(d, cmd, *t, *tf, slice, 0, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
            }
        }
        Ok(())
    }

    /// Record a validated copy to `dst`.
    pub(crate) fn record_copy(&self, d: &ash::Device, cmd: vk::CommandBuffer, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<()> {
        let dst = dst
            .as_any()
            .downcast_ref::<VulkanResource>()
            .ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))?;
        unsafe {
            match (*copy, &self.kind, &dst.kind) {
                (ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset }, Kind::Buffer { buffer: s, .. }, Kind::Buffer { buffer: t, .. }) => {
                    d.cmd_copy_buffer(cmd, *s, *t, &[vk::BufferCopy { src_offset, dst_offset, size }]);
                }
                (ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane }, Kind::Buffer { buffer, .. }, Kind::Image { image, format, .. }) => {
                    let region = buffer_image_copy(&dst.info.texture.unwrap(), dst_mip, dst_plane, src_offset, layers(*format, dst_slice, dst_mip, dst_plane))?;
                    transition(d, cmd, *image, *format, dst_slice, dst_mip, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                    d.cmd_copy_buffer_to_image(cmd, *buffer, *image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                    transition(d, cmd, *image, *format, dst_slice, dst_mip, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
                }
                (ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane }, Kind::Image { image, format, .. }, Kind::Buffer { buffer, .. }) => {
                    let region = buffer_image_copy(&self.info.texture.unwrap(), src_mip, src_plane, dst_offset, layers(*format, src_slice, src_mip, src_plane))?;
                    transition(d, cmd, *image, *format, src_slice, src_mip, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    d.cmd_copy_image_to_buffer(cmd, *image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, *buffer, &[region]);
                    transition(d, cmd, *image, *format, src_slice, src_mip, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                }
                (
                    ResolvedCopy::TextureToTexture { src, dst: to, extent, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane },
                    Kind::Image { image: s, format: sf, .. },
                    Kind::Image { image: t, format: tf, .. },
                ) => {
                    let same = s == t && src_slice == dst_slice && src_mip == dst_mip;
                    transition(d, cmd, *s, *sf, src_slice, src_mip, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    if !same {
                        transition(d, cmd, *t, *tf, dst_slice, dst_mip, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                    }
                    let dst_layout = if same { vk::ImageLayout::TRANSFER_SRC_OPTIMAL } else { vk::ImageLayout::TRANSFER_DST_OPTIMAL };
                    let region = vk::ImageCopy::default()
                        .src_subresource(layers(*sf, src_slice, src_mip, src_plane))
                        .src_offset(vk::Offset3D { x: src[0] as i32, y: src[1] as i32, z: src[2] as i32 })
                        .dst_subresource(layers(*tf, dst_slice, dst_mip, dst_plane))
                        .dst_offset(vk::Offset3D { x: to[0] as i32, y: to[1] as i32, z: to[2] as i32 })
                        .extent(vk::Extent3D { width: extent[0], height: extent[1], depth: extent[2] });
                    d.cmd_copy_image(cmd, *s, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, *t, dst_layout, &[region]);
                    transition(d, cmd, *s, *sf, src_slice, src_mip, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                    if !same {
                        transition(d, cmd, *t, *tf, dst_slice, dst_mip, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
                    }
                }
                _ => return Err(Error::Value("mismatched copy kinds".into())),
            }
        }
        Ok(())
    }

    /// What a baked target clears and fences, with the image's full aspect: the view's first mip
    /// and its slices (mip 0 and every layer of a texture).
    pub(crate) fn target_range(&self) -> vk::ImageSubresourceRange {
        let format = self.image().map_or(vk::Format::UNDEFINED, |(_, f)| f);
        match &self.view_of {
            Some((v, _)) => range(format, v.slices.start, v.slices.len() as u32).base_mip_level(v.mips.start),
            None => range(format, 0, vk::REMAINING_ARRAY_LAYERS),
        }
    }

    /// The view for storage images and render targets: single-level (mip 0 of a texture
    /// with mipmaps).
    pub(crate) fn single_level_view(&self) -> vk::ImageView {
        match self.kind {
            Kind::Image { view, .. } if self.level0 == vk::ImageView::null() => view,
            _ => self.level0,
        }
    }

    /// The view a render pass attaches and its format: one mip level and slice (a view's, mip 0
    /// of a texture), in the view's own format (an sRGB view of a UNORM texture attaches as
    /// sRGB, as the pipeline's `rtv_formats` and the render-pass cache key expect). A baked
    /// array target of a one-shot draw attaches its array view: the pass renders one layer,
    /// slice 0.
    pub(crate) fn attachment_view(&self) -> Result<(vk::ImageView, vk::Format)> {
        match (&self.kind, self.info.texture) {
            (Kind::Image { .. }, Some(t)) => Ok((self.single_level_view(), vk_format(t.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?)),
            _ => Err(Error::Value("render and depth targets must be textures".into())),
        }
    }

    /// The buffer's device address (fetched once). Non-sparse buffers of a ray tracing device
    /// have SHADER_DEVICE_ADDRESS, and their memory DEVICE_ADDRESS (spec 2026-12-02 §4.2).
    pub(crate) fn device_address(&self) -> Result<u64> {
        if let Some(a) = self.address.get() {
            return Ok(*a);
        }
        let buffer = self.buffer().ok_or_else(|| Error::Value("expected a vulkan Buffer".into()))?;
        let a = unsafe { self.logical.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if a == 0 {
            return Err(Error::Value("the buffer has no device address".into()));
        }
        Ok(*self.address.get_or_init(|| a))
    }

    /// Where the descriptors of this buffer start in its `vk::Buffer`: a buffer view's offset, 0
    /// otherwise.
    pub(crate) fn buffer_offset(&self) -> u64 {
        self.buffer_view.as_ref().map_or(0, |(v, _)| v.offset)
    }

    pub(crate) fn buffer(&self) -> Option<vk::Buffer> {
        match self.kind {
            Kind::Buffer { buffer, .. } => Some(buffer),
            _ => None,
        }
    }

    /// The CPU address of the resource's memory.
    fn mapped_ptr(&self) -> Result<*mut u8> {
        let Some(mapping) = &self.mapping else {
            return Err(Error::Value("resource has no memory bound".into()));
        };
        Ok(unsafe { mapping.ptr(&self.logical.device)?.add(self.offset as usize) })
    }
}

pub(crate) fn color_range(base_layer: u32, layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(base_layer)
        .layer_count(layers)
}

/// The full aspect of the images of `format`: DEPTH for depth formats, DEPTH | STENCIL for
/// depth-stencil ones, COLOR for the rest (multi-planar NV12 included: barriers name the whole
/// non-disjoint image, VUID-VkImageMemoryBarrier-image-01671).
pub(crate) fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

pub(crate) fn range(format: vk::Format, base_layer: u32, layers: u32) -> vk::ImageSubresourceRange {
    color_range(base_layer, layers).aspect_mask(aspect(format))
}

/// The region of a buffer↔image copy of mip `mip` of one plane of a texture, in whole blocks:
/// the buffer's rows are `row_pitch / block_size` blocks wide and `blocks_high` blocks high
/// (in texels, as Vulkan counts them), the image extent is the plane's mip (a partial block at
/// the edge; NV12's UV plane is already halved). For 1×1 formats this is today's tightly packed
/// `row_pitch / pixel_size`. D24S8's depth plane is 4 bytes per texel, as Vulkan defines it.
fn buffer_image_copy(t: &TextureDesc, mip: u32, plane: crate::Plane, offset: u64, subresource: vk::ImageSubresourceLayers) -> Result<vk::BufferImageCopy> {
    let l = crate::layout::plane_layout(t, mip, plane, 1)?;
    let (bw, bh) = t.format.resolve_plane(plane)?.1.format.block_extent();
    let [_, _, depth] = t.mip_extent(mip);
    Ok(vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(l.row_pitch / l.block_size * bw)
        .buffer_image_height(l.blocks_high * bh)
        .image_subresource(subresource)
        .image_extent(vk::Extent3D { width: l.width, height: l.height, depth }))
}

/// The usage a view in `view_format` of an image with `image_usage` may declare (its
/// `VkImageViewUsageCreateInfo` when the image has EXTENDED_USAGE): the shader and attachment
/// usages the view format's features support, the transfer usages as the image has them
/// (VUID-VkImageViewCreateInfo-usage-02274..02277).
pub(crate) fn view_usage(logical: &Logical, view_format: vk::Format, image_usage: vk::ImageUsageFlags) -> vk::ImageUsageFlags {
    let f = logical.format_features(view_format);
    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    for (feature, u) in [
        (vk::FormatFeatureFlags::SAMPLED_IMAGE, vk::ImageUsageFlags::SAMPLED),
        (vk::FormatFeatureFlags::STORAGE_IMAGE, vk::ImageUsageFlags::STORAGE),
        (vk::FormatFeatureFlags::COLOR_ATTACHMENT, vk::ImageUsageFlags::COLOR_ATTACHMENT),
        (vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
    ] {
        if f.contains(feature) {
            usage |= u;
        }
    }
    usage & image_usage
}

/// The aspect of one plane of an image of `format`: for copy regions and view creation only.
/// Barriers always use `aspect(format)` (Global Constraints).
pub(crate) fn plane_aspect(format: vk::Format, plane: crate::Plane) -> vk::ImageAspectFlags {
    match plane {
        crate::Plane::All => aspect(format),
        crate::Plane::Depth => vk::ImageAspectFlags::DEPTH,
        crate::Plane::Stencil => vk::ImageAspectFlags::STENCIL,
        crate::Plane::Y => vk::ImageAspectFlags::PLANE_0,
        crate::Plane::Uv => vk::ImageAspectFlags::PLANE_1,
    }
}

/// One plane of one subresource, for a copy region (a region names one plane).
fn layers(format: vk::Format, slice: u32, mip: u32, plane: crate::Plane) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default().aspect_mask(plane_aspect(format, plane)).mip_level(mip).base_array_layer(slice).layer_count(1)
}

#[allow(clippy::too_many_arguments)]
fn transition(d: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, format: vk::Format, slice: u32, mip: u32, from: vk::ImageLayout, to: vk::ImageLayout) {
    let barrier = vk::ImageMemoryBarrier::default()
        // No ownership transfer: images used on several queue families are CONCURRENT.
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .old_layout(from)
        .new_layout(to)
        .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .subresource_range(range(format, slice, 1).base_mip_level(mip));
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        )
    };
}

impl Drop for VulkanResource {
    fn drop(&mut self) {
        let d = &self.logical.device;
        unsafe {
            // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
            self.logical.wait_idle_all();
            match self.kind {
                Kind::Buffer { buffer, view } => {
                    if view != vk::BufferView::null() {
                        d.destroy_buffer_view(view, None);
                    }
                    // A buffer view shares its buffer's.
                    if self.buffer_view.is_none() && !self.adopted {
                        d.destroy_buffer(buffer, None);
                    }
                }
                Kind::Image { image, view, .. } => {
                    // Framebuffers that attach a view go first (devices without dynamic rendering).
                    if view != vk::ImageView::null() {
                        self.logical.forget_view(view);
                        d.destroy_image_view(view, None);
                    }
                    if self.level0 != vk::ImageView::null() {
                        self.logical.forget_view(self.level0);
                        d.destroy_image_view(self.level0, None);
                    }
                    if self.view_of.is_none() && !self.adopted {
                        d.destroy_image(image, None);
                    }
                }
            }
            if self.owned_memory != vk::DeviceMemory::null() {
                self.logical.free_memory(self.owned_memory);
            }
            #[cfg(windows)]
            if let Some(h) = self.shared_handle.get() {
                let _ = crate::shared::close_handle(EXPORT_TYPE.as_raw(), *h);
            }
        }
    }
}

impl ResourceImpl for VulkanResource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn set_label(&self, label: &str) {
        let l = &self.logical;
        match self.kind {
            Kind::Buffer { buffer, view } => {
                // A buffer view shares its buffer's: naming it would rename the buffer.
                if self.buffer_view.is_none() && !self.adopted {
                    l.name(buffer, label);
                }
                l.name(view, label);
            }
            Kind::Image { image, view, .. } => {
                // A view shares its texture's image: naming it would rename the texture.
                if self.view_of.is_none() && !self.adopted {
                    l.name(image, label);
                }
                l.name(view, label);
                l.name(self.level0, label);
            }
        }
        l.name(self.owned_memory, label);
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let ptr = self.mapped_ptr()?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset as usize), data.len()) };
        Ok(())
    }
    fn host_memory(&self) -> bool {
        self.mapping.as_ref().is_some_and(|m| m.host.is_some())
    }
    fn map(&self) -> Result<*mut u8> {
        if self.info.buffer.is_some_and(|b| b.sparse) {
            return Err(Error::Unsupported("mapped sparse buffers".into()));
        }
        self.mapped_ptr()
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.read_uninit(offset, crate::backend::as_uninit(out))
    }
    fn read_uninit(&self, offset: u64, out: &mut [std::mem::MaybeUninit<u8>]) -> Result<()> {
        let ptr = self.mapped_ptr()?;
        unsafe { std::ptr::copy_nonoverlapping(ptr.add(offset as usize), out.as_mut_ptr().cast(), out.len()) };
        Ok(())
    }

    fn tiles(&self) -> TileInfo {
        self.tiles
    }

    fn export_native(&self) -> Result<crate::NativeResource> {
        let sparse = self.info.buffer.is_some_and(|b| b.sparse) || self.info.texture.is_some_and(|t| t.sparse);
        if self._heap.is_some() || sparse || self.is_view() {
            return Err(Error::Unsupported("exporting a view, or a heap-placed or sparse Vulkan resource".into()));
        }
        use vk::Handle;
        let handle = match &self.kind {
            Kind::Buffer { buffer, .. } => buffer.as_raw(),
            Kind::Image { image, .. } => image.as_raw(),
        };
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [handle, self.memory.as_raw()], offset: self.offset, state: crate::NATIVE_STATE_COMMON })
    }

    fn export_shared(&self) -> Result<crate::SharedMemory> {
        if self.imported || self.memory_type == u32::MAX {
            return Err(Error::Unsupported("exporting imported memory again (export it from the device that created it)".into()));
        }
        let l = &self.logical;
        #[cfg(windows)]
        let handle = {
            let own = match self.shared_handle.get() {
                Some(h) => *h,
                None => {
                    let info = vk::MemoryGetWin32HandleInfoKHR::default().memory(self.memory).handle_type(EXPORT_TYPE);
                    let h = unsafe { ash::khr::external_memory_win32::Device::new(&l.instance.instance, &l.device).get_memory_win32_handle(&info) }.map_err(vkerr)? as usize as u64;
                    // Two first exports at once: both fetched one, the same or not; keep one.
                    *self.shared_handle.get_or_init(|| h)
                }
            };
            crate::shared::duplicate_handle(own)?
        };
        #[cfg(not(windows))]
        let handle = {
            let info = vk::MemoryGetFdInfoKHR::default().memory(self.memory).handle_type(EXPORT_TYPE);
            unsafe { ash::khr::external_memory_fd::Device::new(&l.instance.instance, &l.device).get_memory_fd(&info) }.map_err(vkerr)? as u64
        };
        Ok(crate::SharedMemory {
            handle_type: EXPORT_TYPE.as_raw(),
            handle,
            size: self.info.heap_size,
            offset: self.offset,
            dedicated: 1,
            memory_type: self.memory_type,
            ..Default::default()
        })
    }

    fn is_view(&self) -> bool {
        self.view_of.is_some() || self.buffer_view.is_some()
    }

    fn is_shading_rate_image(&self) -> bool {
        self.shading_rate
    }

    fn is_density_map(&self) -> bool {
        self.density_map
    }

    fn can_be_target(&self) -> bool {
        match (self.info.texture, &self.kind) {
            (Some(t), Kind::Image { format, .. }) => !attachment_usage(&t, self.logical.format_features(*format)).is_empty(),
            _ => false,
        }
    }

    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view_of.as_ref().map(|(v, texture)| (texture, v))
    }

    fn memoryless(&self) -> bool {
        let props = &self.logical.mem_props;
        self.info.texture.is_some_and(|t| t.transient)
            && self.memory_type < props.memory_type_count
            && props.memory_types[self.memory_type as usize].property_flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
    }

    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let (Kind::Image { image, format, .. }, Some(t)) = (&self.kind, self.info.texture) else { return Err(Error::Value("views are views of textures".into())) };
        let (image, format) = (*image, *format);
        // Depth and stencil plane views keep the image's format; the aspect picks the plane.
        let view_format = if t.format.is_depth() {
            format
        } else {
            vk_format(v.format).ok_or_else(|| Error::Value("invalid view format".into()))?
        };
        if v.cube && !self.cube_compatible() {
            return Err(Error::Unsupported("a cube view of a Vulkan image not created CUBE_COMPATIBLE (adopted, sparse or multisampled)".into()));
        }
        let view_type = match (t.dimension, v.array) {
            _ if v.cube && v.array => vk::ImageViewType::CUBE_ARRAY,
            _ if v.cube => vk::ImageViewType::CUBE,
            (TextureDimension::D1, false) => vk::ImageViewType::TYPE_1D,
            (TextureDimension::D1, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (TextureDimension::D2, false) => vk::ImageViewType::TYPE_2D,
            (TextureDimension::D2, true) => vk::ImageViewType::TYPE_2D_ARRAY,
            (TextureDimension::D3, _) => vk::ImageViewType::TYPE_3D,
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(plane_aspect(format, v.plane))
            .base_mip_level(v.mips.start)
            .level_count(v.mips.len() as u32)
            .base_array_layer(v.slices.start)
            .layer_count(v.slices.len() as u32);
        // A view of an EXTENDED_USAGE image declares what its own format allows (an sRGB view
        // never inherits STORAGE, VUID-VkImageViewCreateInfo-usage-02275).
        let mut usage_info = vk::ImageViewUsageCreateInfo::default();
        let mut info = vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(view_format).subresource_range(range);
        if let Some(usage) = self.extended_usage {
            usage_info = usage_info.usage(view_usage(&self.logical, view_format, usage));
            info = info.push_next(&mut usage_info);
        }
        let view = unsafe { self.logical.device.create_image_view(&info, None) }.map_err(|e| Error::Backend(format!("unable to create vulkan Image View: {e}")))?;
        // The view keeps the parent image's format in `Kind::Image` (barriers and copies); its
        // own format is in its `vk::ImageView` and in `info`.
        let info = crate::view::view_info(&self.info, v, 1);
        let extent = vk::Extent3D { width: info.width(), height: info.height(), depth: info.depth() };
        Ok(Arc::new(VulkanResource {
            logical: self.logical.clone(),
            kind: Kind::Image { image, view, extent, format },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info,
            tiles: TileInfo::default(),
            _heap: None,
            view_of: Some((v.clone(), this.clone())),
            buffer_view: None,
            level0: vk::ImageView::null(),
            extended_usage: self.extended_usage,
            address: std::sync::OnceLock::new(),
            adopted: false,
            rest_layout: self.rest_layout,
            present_rest: self.present_rest,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: false,
            shading_rate: false, density_map: false,
        }))
    }

    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        let (Kind::Buffer { buffer, .. }, None) = (&self.kind, &self.buffer_view) else { return Err(Error::Value("buffer views are views of buffers".into())) };
        let info = crate::view::buffer_view_info(&self.info, v);
        // A typed view gets a texel view of its own range (none past maxTexelBufferElements, as
        // for buffers: the core refuses its SRVs and UAVs).
        let mut view = vk::BufferView::null();
        if let Some(f) = v.format {
            let format = vk_format(f).ok_or_else(|| Error::Value(format!("{f:?} has no vulkan format")))?;
            let texels = f.pixel_size().map_or(0, |p| v.size / p as u64);
            if texels <= self.logical.max_texel_buffer_elements {
                let create = vk::BufferViewCreateInfo::default().buffer(*buffer).format(format).offset(v.offset).range(v.size);
                view = unsafe { self.logical.device.create_buffer_view(&create, None) }.map_err(|e| Error::Buffer(format!("unable to create vulkan Buffer View: {e}")))?;
            }
        }
        Ok(Arc::new(VulkanResource {
            logical: self.logical.clone(),
            kind: Kind::Buffer { buffer: *buffer, view },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info,
            tiles: TileInfo::default(),
            _heap: None,
            view_of: None,
            buffer_view: Some((*v, this.clone())),
            level0: vk::ImageView::null(),
            extended_usage: None,
            address: std::sync::OnceLock::new(),
            adopted: false,
            rest_layout: None,
            present_rest: false,
            memory_type: u32::MAX,
            shared_handle: std::sync::OnceLock::new(),
            imported: false,
            shading_rate: false, density_map: false,
        }))
    }

    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        self.buffer_view.as_ref().map(|(v, buffer)| (buffer, v))
    }

    fn bind_tiles_submit(&self, tiles: &[crate::backend::TileMappingImpl<'_>]) -> Result<Arc<dyn crate::backend::FenceImpl>> {
        let t = self.tiles;
        if t.tiles_x == 0 {
            return Err(Error::Value("resource is not sparse".into()));
        }
        let mut memory_binds = Vec::new();
        let mut image_binds = Vec::new();
        for m in tiles {
            if m.x >= t.tiles_x || m.y >= t.tiles_y || m.z >= t.tiles_z || m.slice >= self.info.slices() {
                return Err(Error::Value(format!("invalid tile ({}, {}, {}) slice {}", m.x, m.y, m.z, m.slice)));
            }
            let (memory, memory_offset) = match m.heap {
                Some((h, offset)) => {
                    let h = heap_of(h)?;
                    if h.heap_type != HeapType::Default && self.info.texture.is_some() {
                        return Err(Error::Value("Unsupported heap type".into()));
                    }
                    if offset >= h.size {
                        return Err(Error::Value(format!("Invalid heap offset ({offset}) (heap size {})", h.size)));
                    }
                    (h.memory, offset)
                }
                None => (vk::DeviceMemory::null(), 0),
            };
            match self.kind {
                Kind::Buffer { .. } => {
                    let tile = t.tile_width as u64;
                    memory_binds.push(vk::SparseMemoryBind::default().resource_offset(m.x as u64 * tile).size(tile).memory(memory).memory_offset(memory_offset));
                }
                Kind::Image { .. } => image_binds.push(
                    vk::SparseImageMemoryBind::default()
                        .subresource(vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: m.slice })
                        .offset(vk::Offset3D { x: (m.x * t.tile_width) as i32, y: (m.y * t.tile_height) as i32, z: (m.z * t.tile_depth) as i32 })
                        .extent(vk::Extent3D { width: t.tile_width, height: t.tile_height, depth: t.tile_depth })
                        .memory(memory)
                        .memory_offset(memory_offset),
                ),
            }
        }
        let value = match self.kind {
            Kind::Buffer { buffer, .. } => {
                let infos = [vk::SparseBufferMemoryBindInfo::default().buffer(buffer).binds(&memory_binds)];
                self.logical.bind_sparse_async(if memory_binds.is_empty() { &[] } else { &infos }, &[])?
            }
            Kind::Image { image, .. } => {
                let infos = [vk::SparseImageMemoryBindInfo::default().image(image).binds(&image_binds)];
                self.logical.bind_sparse_async(&[], if image_binds.is_empty() { &[] } else { &infos })?
            }
        };
        Ok(Arc::new(super::VulkanFence { logical: self.logical.clone(), queue: crate::stamps::MAIN, value, keep: Vec::new(), marker: None }))
    }

    fn bind_tile(&self, x: u32, y: u32, z: u32, heap: Option<(&Arc<dyn HeapImpl>, u64)>, slice: u32) -> Result<()> {
        let t = self.tiles;
        if t.tiles_x == 0 {
            return Err(Error::Value("resource is not sparse".into()));
        }
        if x >= t.tiles_x || y >= t.tiles_y || z >= t.tiles_z || slice >= self.info.slices() {
            return Err(Error::Value(format!("invalid tile ({x}, {y}, {z}) slice {slice}")));
        }
        let (memory, memory_offset) = match heap {
            Some((h, offset)) => {
                let h = heap_of(h)?;
                if h.heap_type != HeapType::Default && self.info.texture.is_some() {
                    return Err(Error::Value("Unsupported heap type".into()));
                }
                (h.memory, offset)
            }
            None => (vk::DeviceMemory::null(), 0),
        };
        let d = &self.logical.device;
        let main = self.logical.main();
        let fence = main.fence;
        let _cmd = main.cmd.lock().unwrap();
        unsafe {
            match self.kind {
                Kind::Buffer { buffer, .. } => {
                    let tile = t.tile_width as u64;
                    let binds = [vk::SparseMemoryBind::default().resource_offset(x as u64 * tile).size(tile).memory(memory).memory_offset(memory_offset)];
                    let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(buffer).binds(&binds)];
                    let info = [vk::BindSparseInfo::default().buffer_binds(&buffer_binds)];
                    let bound = {
                        let _q = self.logical.queue_lock_for(main.queue);
                        d.queue_bind_sparse(main.queue, &info, fence)
                    };
                    bound.map_err(vkerr)?;
                }
                Kind::Image { image, .. } => {
                    let binds = [vk::SparseImageMemoryBind::default()
                        .subresource(vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: slice })
                        .offset(vk::Offset3D { x: (x * t.tile_width) as i32, y: (y * t.tile_height) as i32, z: (z * t.tile_depth) as i32 })
                        .extent(vk::Extent3D { width: t.tile_width, height: t.tile_height, depth: t.tile_depth })
                        .memory(memory)
                        .memory_offset(memory_offset)];
                    let image_binds = [vk::SparseImageMemoryBindInfo::default().image(image).binds(&binds)];
                    let info = [vk::BindSparseInfo::default().image_binds(&image_binds)];
                    let bound = {
                        let _q = self.logical.queue_lock_for(main.queue);
                        d.queue_bind_sparse(main.queue, &info, fence)
                    };
                    bound.map_err(vkerr)?;
                }
            }
            d.wait_for_fences(&[fence], true, u64::MAX).map_err(vkerr)?;
            d.reset_fences(&[fence]).map_err(vkerr)?;
        }
        Ok(())
    }
}
