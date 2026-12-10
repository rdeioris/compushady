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
//!
//! HDR10 (`ColorSpace::Hdr10Pq` with `R10G10B10A2_UNORM`) is offered when the display's EDID
//! declares the PQ transfer function, the connector has the `HDR_OUTPUT_METADATA` and
//! `Colorspace` properties and the primary plane scans out XBGR2101010 or XRGB2101010. The
//! first present then sets the two properties (an atomic commit, the rest stays on the legacy
//! calls) before the mode; dropping the swapchain puts back what they held. A program that is
//! killed leaves the display in HDR mode, like it leaves its mode. `COMPUSHADY_KMS_HDR10=1`
//! takes the display's word for granted where its EDID is lost on the way (switches,
//! receivers); the kernel may still refuse.

use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use ash::vk;
use drm::buffer::{DrmFourcc, DrmModifier, Handle as BufferHandle, PlanarBuffer};
use drm::Device as _;
use drm::control::{self, AtomicCommitFlags, Device as _, FbCmd2Flags, ModeTypeFlags, PageFlipFlags, atomic::AtomicModeReq, connector, crtc, framebuffer, property};

use super::resource::{Kind, VulkanResource, color_range};
use super::{Instance, Logical, vkerr};
use crate::backend::edid::{self, EdidHdr};
use crate::backend::{ResourceImpl, SwapchainImpl, unlisted_pair};
use crate::types::{ColorSpace, DisplayInfo, HdrMetadata, SwapchainDesc};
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
    sink: Sink,
    /// `Some` on an HDR10 swapchain.
    hdr: Option<Mutex<HdrState>>,
    state: Mutex<FlipState>,
}

/// What the connector says of its display, and the properties HDR output is set through.
#[derive(Default)]
struct Sink {
    edid: Option<EdidHdr>,
    /// `HDR_OUTPUT_METADATA` and the blob it holds now.
    metadata: Option<(property::Handle, u64)>,
    /// `Colorspace`, its value now and the value of `BT2020_RGB`.
    colorspace: Option<(property::Handle, u64, u64)>,
}

impl Sink {
    fn read(card: &Card, connector: connector::Handle) -> Sink {
        let mut sink = Sink::default();
        let Ok(props) = card.get_properties(connector) else { return sink };
        for (&id, &value) in props.iter() {
            let Ok(info) = card.get_property(id) else { continue };
            match info.name().to_bytes() {
                b"EDID" if value != 0 => sink.edid = card.get_property_blob(value).ok().and_then(|blob| edid::parse(&blob)),
                b"HDR_OUTPUT_METADATA" => sink.metadata = Some((id, value)),
                b"Colorspace" => {
                    if let property::ValueType::Enum(values) = info.value_type() {
                        let bt2020 = values.values().1.iter().find(|v| v.name().to_bytes() == b"BT2020_RGB");
                        sink.colorspace = bt2020.map(|v| (id, value, v.value()));
                    }
                }
                _ => {}
            }
        }
        sink
    }

    /// The display takes PQ (or `COMPUSHADY_KMS_HDR10=1` says so) and the connector can
    /// announce it.
    fn hdr10(&self) -> bool {
        let pq = self.edid.is_some_and(|e| e.pq) || std::env::var("COMPUSHADY_KMS_HDR10").is_ok_and(|v| v == "1");
        pq && self.metadata.is_some() && self.colorspace.is_some()
    }
}

struct HdrState {
    metadata: HdrMetadata,
    /// The blob compushady made for `HDR_OUTPUT_METADATA`; 0 until the display is in HDR mode.
    blob: u64,
}

/// `struct hdr_output_metadata` of the kernel: the HDMI static metadata infoframe (CTA-861-G).
#[repr(C)]
struct HdrOutputMetadata {
    metadata_type: u32,
    eotf: u8,
    infoframe_type: u8,
    /// x, y of red, green and blue, in units of 0.00002.
    primaries: [[u16; 2]; 3],
    white: [u16; 2],
    /// In nits.
    max_mastering_luminance: u16,
    /// In units of 0.0001 nits.
    min_mastering_luminance: u16,
    max_cll: u16,
    max_fall: u16,
}

const EOTF_ST2084: u8 = 2;

impl HdrOutputMetadata {
    fn new(m: &HdrMetadata) -> Self {
        let xy = |v: [f32; 2]| [(v[0] * 50000.0).round() as u16, (v[1] * 50000.0).round() as u16];
        let nits = |v: f32| v.round().clamp(0.0, 65535.0) as u16;
        Self {
            metadata_type: 0,
            eotf: EOTF_ST2084,
            infoframe_type: 0,
            primaries: [xy(m.red), xy(m.green), xy(m.blue)],
            white: xy(m.white),
            max_mastering_luminance: nits(m.max_mastering_luminance),
            min_mastering_luminance: nits(m.min_mastering_luminance * 10000.0),
            max_cll: nits(m.max_content_light_level),
            max_fall: nits(m.max_frame_average_light_level),
        }
    }
}

unsafe impl Send for KmsSwapchain {}
unsafe impl Sync for KmsSwapchain {}

/// Scanout formats compushady draws into: (DRM fourcc, Vulkan format of the same byte order).
const FORMATS: [(DrmFourcc, vk::Format); 2] = [(DrmFourcc::Xbgr8888, vk::Format::R8G8B8A8_UNORM), (DrmFourcc::Xrgb8888, vk::Format::B8G8R8A8_UNORM)];
/// The same for HDR10. `R10G10B10A2_UNORM` is the first; `present` blits into the second.
const FORMATS_10: [(DrmFourcc, vk::Format); 2] =
    [(DrmFourcc::Xbgr2101010, vk::Format::A2B10G10R10_UNORM_PACK32), (DrmFourcc::Xrgb2101010, vk::Format::A2R10G10B10_UNORM_PACK32)];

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

/// The formats the CRTC's primary plane lists; `None` when the display does not say.
fn plane_formats(card: &Card, crtc: crtc::Handle) -> Result<Option<Vec<u32>>> {
    let _ = card.set_client_capability(drm::ClientCapability::UniversalPlanes, true);
    let resources = card.resource_handles().map_err(|e| os(e, "read the display resources"))?;
    Ok(card.plane_handles().ok().and_then(|planes| {
        planes.into_iter().find_map(|p| {
            let info = card.get_plane(p).ok()?;
            (resources.filter_crtcs(info.possible_crtcs()).contains(&crtc) && is_primary(card, p)).then(|| info.formats().to_vec())
        })
    }))
}

/// The 10-bit scanout format of an HDR10 swapchain: one the primary plane lists.
fn scanout_format_10(card: &Card, crtc: crtc::Handle) -> Result<Option<(DrmFourcc, vk::Format)>> {
    let listed = plane_formats(card, crtc)?.unwrap_or_default();
    Ok(FORMATS_10.into_iter().find(|(f, _)| listed.contains(&(*f as u32))))
}

/// The scanout formats the CRTC's primary plane takes, preferring the byte order of `wanted`.
fn scanout_format(card: &Card, crtc: crtc::Handle, wanted: Format) -> Result<(DrmFourcc, vk::Format)> {
    let listed = plane_formats(card, crtc)?;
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

/// The card of a `DrmDisplayHandle`: a duplicate of its fd, or the first card with a display.
fn open(fd: i32) -> Result<(Card, String)> {
    if fd >= 0 {
        let owned = unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned().map_err(|e| Error::Value(format!("the DRM fd {fd} cannot be duplicated: {e}")))?;
        Ok((Card(owned), format!("fd {fd}")))
    } else {
        open_first_card()
    }
}

/// The pairs a display takes: 8 bits in sRGB always, HDR10 when the display declares it.
pub fn surface_formats(fd: i32) -> Vec<(Format, ColorSpace)> {
    let mut out = vec![(Format::B8G8R8A8_UNORM, ColorSpace::Srgb), (Format::R8G8B8A8_UNORM, ColorSpace::Srgb)];
    let hdr10 = || -> Result<bool> {
        let (card, _) = open(fd)?;
        let (connector, crtc, ..) = choose(&card, &SwapchainDesc::default())?;
        Ok(Sink::read(&card, connector).hdr10() && scanout_format_10(&card, crtc)?.is_some())
    };
    match hdr10() {
        Ok(true) => out.push((Format::R10G10B10A2_UNORM, ColorSpace::Hdr10Pq)),
        Ok(false) => {}
        // creating the swapchain says why
        Err(e) => log::debug!("compushady KMS: the display was not read: {e}"),
    }
    out
}

impl KmsSwapchain {
    pub unsafe fn new(instance: Arc<Instance>, physical: vk::PhysicalDevice, logical: Arc<Logical>, fd: i32, desc: &SwapchainDesc) -> Result<Self> {
        if !logical.dmabuf_import {
            return Err(Error::Unsupported(
                "presenting to KMS needs VK_EXT_image_drm_format_modifier, VK_EXT_external_memory_dma_buf and VK_KHR_external_memory_fd".into(),
            ));
        }
        let hdr = match desc.color_space {
            Some(ColorSpace::Hdr10Pq) if desc.format == Format::R10G10B10A2_UNORM => true,
            Some(space) if space.is_hdr() => return Err(unlisted_pair(desc.format, space)),
            _ => false,
        };
        // Page flips happen at the vertical blank.
        if desc.present_mode != crate::PresentMode::Vsync {
            return Err(crate::backend::unlisted_mode(desc.present_mode));
        }
        let (card, path) = open(fd)?;
        let (connector, crtc, mode, name) = choose(&card, desc)?;
        let saved = card.get_crtc(crtc).map_err(|e| os(e, "read the CRTC"))?;
        let sink = Sink::read(&card, connector);
        let (fourcc, vk_format) = if hdr {
            let format = scanout_format_10(&card, crtc)?.filter(|_| sink.hdr10()).ok_or_else(|| unlisted_pair(desc.format, ColorSpace::Hdr10Pq))?;
            // The two connector properties are set together, which the legacy calls cannot do.
            card.set_client_capability(drm::ClientCapability::Atomic, true)
                .map_err(|e| Error::Unsupported(format!("HDR10 on {name}: the display driver has no atomic mode setting ({e})")))?;
            format
        } else {
            scanout_format(&card, crtc, desc.format)?
        };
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
            sink,
            hdr: hdr.then(|| Mutex::new(HdrState { metadata: HdrMetadata::default(), blob: 0 })),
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

    /// Put the connector in HDR10 mode with the metadata of `hdr` (the display may blank for
    /// a moment: most drivers set the mode again).
    fn set_hdr(&self, hdr: &mut HdrState) -> Result<()> {
        let (Some((metadata, _)), Some((colorspace, _, bt2020))) = (self.sink.metadata, self.sink.colorspace) else {
            return Err(Error::Unsupported("HDR metadata on this display".into()));
        };
        let blob = match self.card.create_property_blob(&HdrOutputMetadata::new(&hdr.metadata)).map_err(|e| os(e, "store the HDR metadata"))? {
            property::Value::Blob(id) => id,
            _ => unreachable!(),
        };
        let mut request = AtomicModeReq::new();
        request.add_property(self.connector, metadata, property::Value::Blob(blob));
        request.add_raw_property(self.connector.into(), colorspace, bt2020);
        if let Err(e) = self.card.atomic_commit(AtomicCommitFlags::ALLOW_MODESET, request) {
            let _ = self.card.destroy_property_blob(blob);
            return Err(os(e, "switch the display to HDR10"));
        }
        // The connector holds the new blob: the old one can go.
        if hdr.blob != 0 {
            let _ = self.card.destroy_property_blob(hdr.blob);
        }
        hdr.blob = blob;
        Ok(())
    }

    /// Give the connector back the colour space and metadata it had.
    fn restore_hdr(&self, hdr: &mut HdrState) {
        if hdr.blob == 0 {
            return;
        }
        if let (Some((metadata, was)), Some((colorspace, space, _))) = (self.sink.metadata, self.sink.colorspace) {
            let mut request = AtomicModeReq::new();
            request.add_property(self.connector, metadata, property::Value::Blob(was));
            request.add_raw_property(self.connector.into(), colorspace, space);
            if let Err(e) = self.card.atomic_commit(AtomicCommitFlags::ALLOW_MODESET, request) {
                log::warn!("compushady KMS: the display could not be taken out of HDR10: {e}");
            }
        }
        let _ = self.card.destroy_property_blob(hdr.blob);
        hdr.blob = 0;
    }

    /// Save what the display scans out (the front buffer) as a binary PPM (16-bit samples up
    /// to 1023 for a 10-bit buffer: the PQ codes as they are).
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
        let bgr = matches!(self.vk_format, vk::Format::B8G8R8A8_UNORM | vk::Format::A2R10G10B10_UNORM_PACK32);
        let deep = self.format() == Format::R10G10B10A2_UNORM;
        let mut out = format!("P6\n{w} {h}\n{}\n", if deep { 1023 } else { 255 }).into_bytes();
        for y in 0..h {
            let row = &bytes[b.offset as usize + y * b.stride as usize..][..w * 4];
            for px in row.chunks_exact(4) {
                if deep {
                    let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    let (low, mid, high) = ((v & 0x3FF) as u16, (v >> 10 & 0x3FF) as u16, (v >> 20 & 0x3FF) as u16);
                    for sample in if bgr { [high, mid, low] } else { [low, mid, high] } {
                        out.extend_from_slice(&sample.to_be_bytes());
                    }
                } else if bgr {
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
        match self.vk_format {
            vk::Format::B8G8R8A8_UNORM => Format::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM => Format::R8G8B8A8_UNORM,
            // either order of the 10-bit channels: compushady names one
            _ => Format::R10G10B10A2_UNORM,
        }
    }

    fn color_space(&self) -> ColorSpace {
        if self.hdr.is_some() { ColorSpace::Hdr10Pq } else { ColorSpace::Srgb }
    }

    /// The luminances of the display's EDID; `hdr` once this swapchain has put it in HDR10.
    fn display_info(&self) -> DisplayInfo {
        let hdr = self.hdr.as_ref().is_some_and(|h| h.lock().unwrap().blob != 0);
        self.sink.edid.unwrap_or_default().display_info(hdr)
    }

    /// Kept for the first present when nothing is shown yet, else sent at once.
    fn set_hdr_metadata(&self, metadata: &HdrMetadata) -> Result<()> {
        let Some(hdr) = &self.hdr else {
            return Err(Error::Unsupported("HDR metadata on a swapchain that is not in an HDR colour space".into()));
        };
        let mut state = self.state.lock().unwrap();
        let mut hdr = hdr.lock().unwrap();
        hdr.metadata = *metadata;
        if !state.set {
            return Ok(());
        }
        // No commit while a flip is on its way.
        if let Some(previous) = state.pending.take() {
            self.wait_flip()?;
            state.front = Some(previous);
        }
        self.set_hdr(&mut hdr)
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
            if let Some(hdr) = &self.hdr {
                self.set_hdr(&mut hdr.lock().unwrap())?;
            }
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
        if let Some(hdr) = self.hdr.take() {
            self.restore_hdr(&mut hdr.into_inner().unwrap());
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
