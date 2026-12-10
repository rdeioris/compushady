//! Present straight to a display through DRM/KMS, without X11 or Wayland.
//!
//! The display's scanout buffers are allocated with GBM on the display's DRM device, imported
//! into the Vulkan device as DMA-BUFs (`VK_EXT_image_drm_format_modifier`), and flipped with
//! KMS page flips. This works where the display controller and the GPU are different DRM
//! devices (Raspberry Pi 5: vc4 + v3d, most ARM boards), where `VK_KHR_display` cannot pair
//! them. `present` copies the texture into a free buffer, waits for the GPU, then queues the
//! flip (the first frame sets the mode); dropping the swapchain restores the previous mode.
//!
//! Select it with `RawDisplayHandle::Drm` (fd of the display card, or -1 for the first card
//! with a connected output) and `RawWindowHandle::Drm` (plane, 0 = the CRTC's primary plane).
//! `COMPUSHADY_KMS_CONNECTOR` picks a connector by id. `COMPUSHADY_KMS_SHOT=<file.ppm>` saves
//! what the display scans out when the swapchain is dropped (testing aid).

use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use ash::vk;
use drm::buffer::{DrmFourcc, DrmModifier, Handle as BufferHandle, PlanarBuffer};
use drm::Device as _;
use drm::control::{self, Device as _, FbCmd2Flags, ModeTypeFlags, PageFlipFlags, connector, crtc, framebuffer};

use super::resource::{Kind, VulkanResource, color_range};
use super::{Instance, Logical, vkerr};
use crate::backend::{ResourceImpl, SwapchainImpl};
use crate::types::SwapchainDesc;
use crate::{Error, Format, Result};

const FLIP_TIMEOUT_MS: i32 = 1000;

mod gbm {
    //! The few GBM calls needed, loaded from `libgbm.so.1` at run time.
    use std::ffi::c_void;
    use std::sync::Arc;

    pub const USE_SCANOUT: u32 = 1 << 0;
    pub const USE_RENDERING: u32 = 1 << 2;
    pub const USE_LINEAR: u32 = 1 << 4;
    pub const MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;
    pub const MOD_LINEAR: u64 = 0;

    pub struct Api {
        _lib: libloading::Library,
        pub create_device: unsafe extern "C" fn(i32) -> *mut c_void,
        pub destroy_device: unsafe extern "C" fn(*mut c_void),
        pub is_format_supported: unsafe extern "C" fn(*mut c_void, u32, u32) -> i32,
        pub bo_create: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32) -> *mut c_void,
        pub bo_destroy: unsafe extern "C" fn(*mut c_void),
        pub bo_get_fd: unsafe extern "C" fn(*mut c_void) -> i32,
        pub bo_get_modifier: unsafe extern "C" fn(*mut c_void) -> u64,
        pub bo_get_plane_count: unsafe extern "C" fn(*mut c_void) -> i32,
        pub bo_get_stride_for_plane: unsafe extern "C" fn(*mut c_void, i32) -> u32,
        pub bo_get_offset: unsafe extern "C" fn(*mut c_void, i32) -> u32,
        /// `union gbm_bo_handle`: 8 bytes, the 32-bit GEM handle in the low half.
        pub bo_get_handle_for_plane: unsafe extern "C" fn(*mut c_void, i32) -> u64,
    }

    impl Api {
        pub fn load() -> Result<Arc<Api>, String> {
            let lib = unsafe { libloading::Library::new("libgbm.so.1") }.map_err(|e| format!("GBM is not installed (libgbm.so.1: {e})"))?;
            unsafe {
                macro_rules! sym {
                    ($name:literal) => {
                        *lib.get(concat!($name, "\0").as_bytes()).map_err(|e| format!("libgbm.so.1 has no {}: {e}", $name))?
                    };
                }
                Ok(Arc::new(Api {
                    create_device: sym!("gbm_create_device"),
                    destroy_device: sym!("gbm_device_destroy"),
                    is_format_supported: sym!("gbm_device_is_format_supported"),
                    bo_create: sym!("gbm_bo_create"),
                    bo_destroy: sym!("gbm_bo_destroy"),
                    bo_get_fd: sym!("gbm_bo_get_fd"),
                    bo_get_modifier: sym!("gbm_bo_get_modifier"),
                    bo_get_plane_count: sym!("gbm_bo_get_plane_count"),
                    bo_get_stride_for_plane: sym!("gbm_bo_get_stride_for_plane"),
                    bo_get_offset: sym!("gbm_bo_get_offset"),
                    bo_get_handle_for_plane: sym!("gbm_bo_get_handle_for_plane"),
                    _lib: lib,
                }))
            }
        }
    }

    /// A GBM device; the DRM fd outlives it.
    pub struct Device {
        pub api: Arc<Api>,
        pub raw: *mut c_void,
    }

    impl Drop for Device {
        fn drop(&mut self) {
            unsafe { (self.api.destroy_device)(self.raw) }
        }
    }

    pub struct Bo {
        pub api: Arc<Api>,
        pub raw: *mut c_void,
    }

    impl Drop for Bo {
        fn drop(&mut self) {
            unsafe { (self.api.bo_destroy)(self.raw) }
        }
    }
}

struct Card(OwnedFd);

impl AsFd for Card {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}
impl drm::Device for Card {}
impl control::Device for Card {}

struct Planar {
    handle: BufferHandle,
    size: (u32, u32),
    format: DrmFourcc,
    modifier: Option<DrmModifier>,
    stride: u32,
    offset: u32,
}

impl PlanarBuffer for Planar {
    fn size(&self) -> (u32, u32) {
        self.size
    }
    fn format(&self) -> DrmFourcc {
        self.format
    }
    fn modifier(&self) -> Option<DrmModifier> {
        self.modifier
    }
    fn pitches(&self) -> [u32; 4] {
        [self.stride, 0, 0, 0]
    }
    fn handles(&self) -> [Option<BufferHandle>; 4] {
        [Some(self.handle), None, None, None]
    }
    fn offsets(&self) -> [u32; 4] {
        [self.offset, 0, 0, 0]
    }
}

/// One scanout buffer: GBM memory on the display, imported as a Vulkan image, and its framebuffer.
struct Buffer {
    bo: gbm::Bo,
    fb: framebuffer::Handle,
    image: vk::Image,
    memory: vk::DeviceMemory,
    stride: u32,
    offset: u32,
}

struct FlipState {
    set: bool,
    front: Option<usize>,
    pending: Option<usize>,
    /// Buffers whose layout has left UNDEFINED.
    initialized: Vec<bool>,
}

pub struct KmsSwapchain {
    logical: Arc<Logical>,
    _instance: Arc<Instance>,
    buffers: Vec<Buffer>,
    gbm: Option<gbm::Device>,
    card: Card,
    connector: connector::Handle,
    crtc: crtc::Handle,
    mode: control::Mode,
    saved: crtc::Info,
    vk_format: vk::Format,
    state: Mutex<FlipState>,
}

unsafe impl Send for KmsSwapchain {}
unsafe impl Sync for KmsSwapchain {}

/// Scanout formats compushady draws into: (DRM fourcc, Vulkan format of the same byte order).
const FORMATS: [(DrmFourcc, vk::Format); 2] = [(DrmFourcc::Xbgr8888, vk::Format::R8G8B8A8_UNORM), (DrmFourcc::Xrgb8888, vk::Format::B8G8R8A8_UNORM)];

fn os(e: std::io::Error, what: &str) -> Error {
    match e.raw_os_error() {
        Some(libc::EACCES) | Some(libc::EPERM) => Error::Backend(format!(
            "cannot {what}: {e} -- not the display's DRM master: another program (a compositor, a display manager, another KMS app) drives it"
        )),
        _ => Error::Backend(format!("cannot {what}: {e}")),
    }
}

/// The first `/dev/dri/card*` with a connected output.
fn open_first_card() -> Result<(Card, String)> {
    let mut cards: Vec<std::path::PathBuf> = std::fs::read_dir("/dev/dri")
        .map_err(|e| Error::Backend(format!("no DRM devices (/dev/dri: {e})")))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("card")).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())))
        .collect();
    cards.sort();
    let mut refusals = Vec::new();
    for path in cards {
        let shown = path.display().to_string();
        let file = match std::fs::OpenOptions::new().read(true).write(true).open(&path) {
            Ok(f) => f,
            Err(e) => {
                refusals.push(format!("{shown}: {e}"));
                continue;
            }
        };
        let card = Card(file.into());
        match card.resource_handles() {
            Ok(r) if r.connectors().iter().any(|&c| card.get_connector(c, false).is_ok_and(|i| i.state() == connector::State::Connected)) => {
                return Ok((card, shown));
            }
            Ok(_) => refusals.push(format!("{shown}: no connected output")),
            Err(e) => refusals.push(format!("{shown}: {e}")),
        }
    }
    Err(Error::Backend(format!("no display to present to ({})", if refusals.is_empty() { "no /dev/dri/card*".into() } else { refusals.join("; ") })))
}

fn is_primary(card: &Card, plane: control::plane::Handle) -> bool {
    let Ok(props) = card.get_properties(plane) else { return false };
    props.iter().any(|(&id, &value)| value == 1 && card.get_property(id).is_ok_and(|p| p.name().to_bytes() == b"type"))
}

/// The scanout formats the CRTC's primary plane takes, preferring the byte order of `wanted`.
fn scanout_format(card: &Card, crtc: crtc::Handle, wanted: Format) -> Result<(DrmFourcc, vk::Format)> {
    let _ = card.set_client_capability(drm::ClientCapability::UniversalPlanes, true);
    let resources = card.resource_handles().map_err(|e| os(e, "read the display resources"))?;
    let listed: Option<Vec<u32>> = card.plane_handles().ok().and_then(|planes| {
        planes.into_iter().find_map(|p| {
            let info = card.get_plane(p).ok()?;
            (resources.filter_crtcs(info.possible_crtcs()).contains(&crtc) && is_primary(card, p)).then(|| info.formats().to_vec())
        })
    });
    let mut order = FORMATS.to_vec();
    if matches!(wanted, Format::B8G8R8A8_UNORM | Format::B8G8R8A8_UNORM_SRGB) {
        order.reverse();
    }
    order
        .into_iter()
        .find(|(f, _)| listed.as_ref().is_none_or(|l| l.contains(&(*f as u32))))
        .ok_or_else(|| Error::Unsupported("the display scans out neither XBGR8888 nor XRGB8888".into()))
}

/// Connector (env `COMPUSHADY_KMS_CONNECTOR` or the first connected), its CRTC and mode
/// (`desc` size when given, else the preferred one).
fn choose(card: &Card, desc: &SwapchainDesc) -> Result<(connector::Handle, crtc::Handle, control::Mode, String)> {
    let resources = card.resource_handles().map_err(|e| os(e, "read the display resources"))?;
    let wanted: u32 = std::env::var("COMPUSHADY_KMS_CONNECTOR").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let name = |i: &connector::Info| format!("{}-{}", i.interface().as_str(), i.interface_id());
    let info = resources
        .connectors()
        .iter()
        .filter(|&&c| wanted == 0 || u32::from(c) == wanted)
        .filter_map(|&c| card.get_connector(c, false).ok())
        .find(|i| i.state() == connector::State::Connected && !i.modes().is_empty())
        .ok_or_else(|| Error::Backend("no connected display output".into()))?;
    let modes = info.modes();
    let preferred = |m: &&control::Mode| m.mode_type().contains(ModeTypeFlags::PREFERRED);
    let mode = if desc.width > 0 && desc.height > 0 {
        let fits: Vec<&control::Mode> = modes.iter().filter(|m| (u32::from(m.size().0), u32::from(m.size().1)) == (desc.width, desc.height)).collect();
        fits.iter().copied().find(preferred).or_else(|| fits.iter().copied().max_by_key(|m| m.vrefresh()))
    } else {
        modes.iter().find(preferred).or_else(|| modes.first())
    }
    .copied()
    .ok_or_else(|| Error::Value(format!("{} has no {}x{} mode", name(&info), desc.width, desc.height)))?;
    let current = info.current_encoder().and_then(|e| card.get_encoder(e).ok()).and_then(|e| e.crtc());
    let crtc = current
        .or_else(|| info.encoders().iter().filter_map(|&e| card.get_encoder(e).ok()).find_map(|e| resources.filter_crtcs(e.possible_crtcs()).first().copied()))
        .ok_or_else(|| Error::Backend(format!("{} has no CRTC to drive it", name(&info))))?;
    Ok((info.handle(), crtc, mode, name(&info)))
}

impl KmsSwapchain {
    pub unsafe fn new(instance: Arc<Instance>, physical: vk::PhysicalDevice, logical: Arc<Logical>, fd: i32, desc: &SwapchainDesc) -> Result<Self> {
        if !logical.dmabuf_import {
            return Err(Error::Unsupported(
                "presenting to KMS needs VK_EXT_image_drm_format_modifier, VK_EXT_external_memory_dma_buf and VK_KHR_external_memory_fd".into(),
            ));
        }
        if let Some(space) = desc.color_space.filter(|s| s.is_hdr()) {
            return Err(crate::backend::unlisted_pair(desc.format, space));
        }
        let (card, path) = if fd >= 0 {
            let owned = unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned().map_err(|e| Error::Value(format!("the DRM fd {fd} cannot be duplicated: {e}")))?;
            (Card(owned), format!("fd {fd}"))
        } else {
            open_first_card()?
        };
        let (connector, crtc, mode, name) = choose(&card, desc)?;
        let saved = card.get_crtc(crtc).map_err(|e| os(e, "read the CRTC"))?;
        let (fourcc, vk_format) = scanout_format(&card, crtc, desc.format)?;
        let modifiers = card.get_driver_capability(drm::DriverCapability::AddFB2Modifiers).is_ok_and(|v| v != 0);
        let (w, h) = mode.size();
        let size = (u32::from(w), u32::from(h));
        log::info!("compushady KMS: {name} {}x{}@{} on {path} ({fourcc:?})", size.0, size.1, mode.vrefresh());

        let api = gbm::Api::load().map_err(Error::Backend)?;
        let raw = unsafe { (api.create_device)(card.as_fd().as_raw_fd()) };
        if raw.is_null() {
            return Err(Error::Backend(format!("gbm_create_device failed on {path}")));
        }
        let gbm = gbm::Device { api: api.clone(), raw };
        let usage = gbm::USE_SCANOUT | gbm::USE_RENDERING;
        if unsafe { (api.is_format_supported)(gbm.raw, fourcc as u32, usage) } == 0 {
            return Err(Error::Unsupported(format!("GBM cannot allocate {fourcc:?} scanout buffers on {path}")));
        }

        let mut sc = Self {
            logical,
            _instance: instance.clone(),
            buffers: Vec::new(),
            gbm: None,
            card,
            connector,
            crtc,
            mode,
            saved,
            vk_format,
            state: Mutex::new(FlipState { set: false, front: None, pending: None, initialized: Vec::new() }),
        };
        let count = desc.num_buffers.clamp(2, 4);
        for _ in 0..count {
            let buffer = unsafe { sc.make_buffer(&instance, physical, &gbm, size, fourcc, modifiers) }?;
            sc.buffers.push(buffer);
        }
        sc.state.get_mut().unwrap().initialized = vec![false; sc.buffers.len()];
        sc.gbm = Some(gbm);
        Ok(sc)
    }

    unsafe fn make_buffer(&self, instance: &Instance, physical: vk::PhysicalDevice, gbm: &gbm::Device, size: (u32, u32), fourcc: DrmFourcc, modifiers: bool) -> Result<Buffer> {
        let api = &gbm.api;
        let usage = gbm::USE_SCANOUT | gbm::USE_RENDERING;
        let create = |usage| {
            let raw = unsafe { (api.bo_create)(gbm.raw, size.0, size.1, fourcc as u32, usage) };
            if raw.is_null() {
                Err(Error::Backend(format!("gbm_bo_create refused a {}x{} scanout buffer: {}", size.0, size.1, std::io::Error::last_os_error())))
            } else {
                Ok(gbm::Bo { api: api.clone(), raw })
            }
        };
        let mut bo = create(usage)?;
        let mut modifier = unsafe { (api.bo_get_modifier)(bo.raw) };
        // Vulkan cannot import implicit layouts; a display without modifiers reads linear.
        if modifier == gbm::MOD_INVALID || (!modifiers && modifier != gbm::MOD_LINEAR) {
            bo = create(usage | gbm::USE_LINEAR)?;
            modifier = gbm::MOD_LINEAR;
        }
        if unsafe { (api.bo_get_plane_count)(bo.raw) } != 1 {
            return Err(Error::Unsupported(format!("GBM made a multi-planar scanout buffer (modifier {modifier:#x})")));
        }
        let stride = unsafe { (api.bo_get_stride_for_plane)(bo.raw, 0) };
        let offset = unsafe { (api.bo_get_offset)(bo.raw, 0) };
        let handle = std::num::NonZeroU32::new(unsafe { (api.bo_get_handle_for_plane)(bo.raw, 0) } as u32)
            .map(BufferHandle::from)
            .ok_or_else(|| Error::Backend("GBM gave a buffer no handle".into()))?;
        let planar = Planar { handle, size, format: fourcc, modifier: modifiers.then_some(DrmModifier::from(modifier)), stride, offset };
        let flags = if modifiers { FbCmd2Flags::MODIFIERS } else { FbCmd2Flags::empty() };
        let fb = self.card.add_planar_framebuffer(&planar, flags).map_err(|e| os(e, "add a framebuffer"))?;

        // Import into the Vulkan device.
        let fd = unsafe { (api.bo_get_fd)(bo.raw) };
        if fd < 0 {
            return Err(Error::Backend(format!("gbm_bo_get_fd failed: {}", std::io::Error::last_os_error())));
        }
        let dmabuf = unsafe { OwnedFd::from_raw_fd(fd) };
        let d = &self.logical.device;
        let layouts = [vk::SubresourceLayout { offset: offset as u64, size: 0, row_pitch: stride as u64, array_pitch: 0, depth_pitch: 0 }];
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default().drm_format_modifier(modifier).plane_layouts(&layouts);
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(self.vk_format)
            .extent(vk::Extent3D { width: size.0, height: size.1, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external)
            .push_next(&mut explicit);
        let image = unsafe { d.create_image(&info, None) }.map_err(|e| Error::Backend(format!("the GPU cannot import the display buffer (modifier {modifier:#x}): {e}")))?;
        let requirements = unsafe { d.get_image_memory_requirements(image) };
        let fds = ash::khr::external_memory_fd::Device::new(&instance.instance, d);
        let mut fd_props = vk::MemoryFdPropertiesKHR::default();
        unsafe { fds.get_memory_fd_properties(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, dmabuf.as_raw_fd(), &mut fd_props) }.map_err(vkerr)?;
        let bits = requirements.memory_type_bits & fd_props.memory_type_bits;
        let props = unsafe { instance.instance.get_physical_device_memory_properties(physical) };
        let index = (0..props.memory_type_count).find(|i| bits & (1 << i) != 0).ok_or_else(|| {
            unsafe { d.destroy_image(image, None) };
            Error::Backend("no memory type can import the display buffer".into())
        })?;
        // Ownership of the fd passes to Vulkan on success.
        let raw_fd = dmabuf.as_raw_fd();
        let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT).fd(raw_fd);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let allocate = vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index).push_next(&mut import).push_next(&mut dedicated);
        let memory = match unsafe { d.allocate_memory(&allocate, None) } {
            Ok(m) => {
                std::mem::forget(dmabuf);
                m
            }
            Err(e) => {
                unsafe { d.destroy_image(image, None) };
                return Err(Error::Backend(format!("importing the display buffer: {e}")));
            }
        };
        unsafe { d.bind_image_memory(image, memory, 0) }.map_err(vkerr)?;
        Ok(Buffer { bo, fb, image, memory, stride, offset })
    }

    fn wait_flip(&self) -> Result<()> {
        loop {
            let mut pfd = libc::pollfd { fd: self.card.as_fd().as_raw_fd(), events: libc::POLLIN, revents: 0 };
            let ready = unsafe { libc::poll(&mut pfd, 1, FLIP_TIMEOUT_MS) };
            if ready < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(Error::Backend(format!("waiting for the page flip: {e}")));
            }
            if ready == 0 {
                return Err(Error::Backend(format!("the display did not flip within {FLIP_TIMEOUT_MS} ms")));
            }
            for event in self.card.receive_events().map_err(|e| os(e, "read display events"))? {
                if matches!(event, control::Event::PageFlip(f) if f.crtc == self.crtc) {
                    return Ok(());
                }
            }
        }
    }

    /// Save what the display scans out (the front buffer) as a binary PPM.
    fn save_shot(&self, path: &str, front: usize) -> std::io::Result<()> {
        let b = &self.buffers[front];
        let (w, h) = self.mode.size();
        let (w, h) = (w as usize, h as usize);
        let fd = unsafe { (b.bo.api.bo_get_fd)(b.bo.raw) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let len = b.offset as usize + b.stride as usize * h;
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd.as_raw_fd(), 0) };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
        let bgr = self.vk_format == vk::Format::B8G8R8A8_UNORM;
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for y in 0..h {
            let row = &bytes[b.offset as usize + y * b.stride as usize..][..w * 4];
            for px in row.chunks_exact(4) {
                if bgr {
                    out.extend_from_slice(&[px[2], px[1], px[0]]);
                } else {
                    out.extend_from_slice(&px[..3]);
                }
            }
        }
        unsafe { libc::munmap(ptr as *mut c_void, len) };
        std::fs::write(path, out)
    }
}

fn barrier(image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        // No ownership transfer: images used on several queue families are CONCURRENT.
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .old_layout(from)
        .new_layout(to)
        .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .subresource_range(color_range(0, 1))
}

impl SwapchainImpl for KmsSwapchain {
    fn format(&self) -> Format {
        if self.vk_format == vk::Format::B8G8R8A8_UNORM { Format::B8G8R8A8_UNORM } else { Format::R8G8B8A8_UNORM }
    }

    fn color_space(&self) -> crate::ColorSpace {
        crate::ColorSpace::Srgb
    }

    fn size(&self) -> (u32, u32) {
        let (w, h) = self.mode.size();
        (u32::from(w), u32::from(h))
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = texture.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Texture object".into()))?;
        let Kind::Image { image: src_image, extent: src_extent, format: src_format, .. } = src.kind else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let mut state = self.state.lock().unwrap();
        let slot = (0..self.buffers.len()).find(|&i| Some(i) != state.front && Some(i) != state.pending).unwrap_or(0);
        let dst = self.buffers[slot].image;
        let (w, h) = self.size();
        let x = x.min(w - 1);
        let y = y.min(h - 1);
        let width = src_extent.width.min(w - x);
        let height = src_extent.height.min(h - y);
        let from = if state.initialized[slot] { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED };
        let first = !state.initialized[slot];
        state.initialized[slot] = true;
        let same_format = src_format == self.vk_format;
        self.logical.submit(|d, cmd| unsafe {
            let pre = [
                barrier(dst, from, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                barrier(src_image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            ];
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &pre);
            if first {
                d.cmd_clear_color_image(cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[color_range(0, 1)]);
            }
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            if same_format {
                let region = vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .dst_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
                    .extent(vk::Extent3D { width, height, depth: 1 });
                d.cmd_copy_image(cmd, src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            } else {
                let region = vk::ImageBlit::default()
                    .src_subresource(layers)
                    .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }])
                    .dst_subresource(layers)
                    .dst_offsets([vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, vk::Offset3D { x: (x + width) as i32, y: (y + height) as i32, z: 1 }]);
                d.cmd_blit_image(cmd, src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::NEAREST);
            }
            let post = [
                barrier(dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL),
                barrier(src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL),
            ];
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &post);
        })?;
        // The GPU is done with the buffer (submit waits): hand it to the display.
        if let Some(previous) = state.pending.take() {
            self.wait_flip()?;
            state.front = Some(previous);
        }
        let fb = self.buffers[slot].fb;
        if !state.set {
            self.card.set_crtc(self.crtc, Some(fb), (0, 0), &[self.connector], Some(self.mode)).map_err(|e| os(e, "set the display mode"))?;
            state.set = true;
            state.front = Some(slot);
        } else {
            self.card.page_flip(self.crtc, fb, PageFlipFlags::EVENT, None).map_err(|e| os(e, "flip the display buffer"))?;
            state.pending = Some(slot);
        }
        Ok(())
    }
}

impl Drop for KmsSwapchain {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap();
        if state.pending.is_some() {
            let _ = self.wait_flip();
            let state = self.state.get_mut().unwrap();
            state.front = state.pending.take();
        }
        if let (Ok(path), Some(front)) = (std::env::var("COMPUSHADY_KMS_SHOT"), self.state.get_mut().unwrap().front) {
            match self.save_shot(&path, front) {
                Ok(()) => log::info!("compushady KMS: saved the displayed frame to {path}"),
                Err(e) => log::warn!("compushady KMS: unable to save {path}: {e}"),
            }
        }
        if self.state.get_mut().unwrap().set {
            let mode = self.saved.mode();
            let connectors: &[connector::Handle] = if mode.is_some() { &[self.connector] } else { &[] };
            if let Err(e) = self.card.set_crtc(self.crtc, self.saved.framebuffer(), self.saved.position(), connectors, mode) {
                log::warn!("compushady KMS: the previous display configuration could not be restored: {e}");
            }
        }
        let d = &self.logical.device;
        self.logical.wait_idle();
        for b in std::mem::take(&mut self.buffers) {
            let _ = self.card.destroy_framebuffer(b.fb);
            unsafe {
                d.destroy_image(b.image, None);
                d.free_memory(b.memory, None);
            }
            drop(b.bo);
        }
        self.gbm = None;
    }
}
