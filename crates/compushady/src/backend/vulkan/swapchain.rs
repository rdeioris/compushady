//! Vulkan swapchain (port of the legacy `vulkan_Swapchain`): `present` copies a texture into
//! the next image (or blits it when the surface format differs) and presents it; `acquire`
//! gives the next image itself, which `present_acquired` presents.

use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::format::vk_format;
use super::resource::{Kind, VulkanResource, color_range};
use super::{Instance, Logical, lost_or, vkerr};
use crate::backend::{AcquiredImage, ResourceImpl, SwapchainImpl, unlisted_mode, unlisted_pair};
use crate::types::{ColorSpace, DisplayInfo, HdrMetadata, PresentMode, SwapchainDesc};
use crate::{Error, Format, Result};

fn vk_color_space(space: ColorSpace) -> vk::ColorSpaceKHR {
    match space {
        ColorSpace::Srgb => vk::ColorSpaceKHR::SRGB_NONLINEAR,
        ColorSpace::ScRgbLinear => vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
        ColorSpace::Hdr10Pq => vk::ColorSpaceKHR::HDR10_ST2084_EXT,
    }
}

fn vk_present_mode(mode: PresentMode) -> vk::PresentModeKHR {
    match mode {
        PresentMode::Vsync => vk::PresentModeKHR::FIFO,
        PresentMode::Immediate => vk::PresentModeKHR::IMMEDIATE,
        PresentMode::Mailbox => vk::PresentModeKHR::MAILBOX,
    }
}

/// The compushady modes among those a surface lists (FIFO is always there).
fn modes(listed: &[vk::PresentModeKHR]) -> Vec<PresentMode> {
    PresentMode::ALL.into_iter().filter(|m| *m == PresentMode::Vsync || listed.contains(&vk_present_mode(*m))).collect()
}

/// The compushady formats of a Vulkan format (an UNORM one and its sRGB twin differ in Vulkan,
/// so this is one format, or none).
fn formats_of(format: vk::Format) -> impl Iterator<Item = Format> {
    Format::ALL.iter().copied().filter(move |f| vk_format(*f) == Some(format))
}

/// The pairs of a surface that compushady has a name for: any format in sRGB, scRGB in half
/// floats, HDR10 in 10 bits.
fn pairs(formats: &[vk::SurfaceFormatKHR]) -> Vec<(Format, ColorSpace)> {
    let mut out = Vec::new();
    for entry in formats {
        let space = match entry.color_space {
            vk::ColorSpaceKHR::SRGB_NONLINEAR => ColorSpace::Srgb,
            vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT if entry.format == vk::Format::R16G16B16A16_SFLOAT => ColorSpace::ScRgbLinear,
            vk::ColorSpaceKHR::HDR10_ST2084_EXT if entry.format == vk::Format::A2B10G10R10_UNORM_PACK32 => ColorSpace::Hdr10Pq,
            _ => continue,
        };
        for format in formats_of(entry.format) {
            if !out.contains(&(format, space)) {
                out.push((format, space));
            }
        }
    }
    out
}

/// What a window's surface lists, through a surface of its own (a window may have several;
/// only a second swapchain is refused).
pub unsafe fn surface_formats(instance: &Instance, physical: vk::PhysicalDevice, logical: &Logical, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
    if !logical.swapchain {
        return Err(Error::Unsupported("swapchains (VK_KHR_swapchain or surface extensions missing)".into()));
    }
    let surface = unsafe { ash_window::create_surface(&instance.entry, &instance.instance, display, with_hinstance(window), None) }
        .map_err(|e| Error::Backend(format!("unable to create vulkan surface: {e}")))?;
    let loader = ash::khr::surface::Instance::new(&instance.entry, &instance.instance);
    let formats = unsafe { loader.get_physical_device_surface_formats(physical, surface) };
    unsafe { loader.destroy_surface(surface, None) };
    Ok(pairs(&formats.map_err(vkerr)?))
}

/// The present modes a window's surface lists, through a surface of its own.
pub unsafe fn surface_present_modes(instance: &Instance, physical: vk::PhysicalDevice, logical: &Logical, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Vec<PresentMode>> {
    if !logical.swapchain {
        return Err(Error::Unsupported("swapchains (VK_KHR_swapchain or surface extensions missing)".into()));
    }
    let surface = unsafe { ash_window::create_surface(&instance.entry, &instance.instance, display, with_hinstance(window), None) }
        .map_err(|e| Error::Backend(format!("unable to create vulkan surface: {e}")))?;
    let loader = ash::khr::surface::Instance::new(&instance.entry, &instance.instance);
    let listed = unsafe { loader.get_physical_device_surface_present_modes(physical, surface) };
    unsafe { loader.destroy_surface(surface, None) };
    Ok(modes(&listed.map_err(vkerr)?))
}

/// VK_KHR_win32_surface needs the window's HINSTANCE; callers that only have an HWND (the
/// legacy Python API) get it filled from the window itself. Window classes registered with a
/// NULL hInstance (pyglet's) belong to the process module: NVIDIA fails the surface without it.
#[cfg(windows)]
fn with_hinstance(window: RawWindowHandle) -> RawWindowHandle {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetWindowLongPtrW(hwnd: isize, index: i32) -> isize;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }
    const GWLP_HINSTANCE: i32 = -6;
    match window {
        RawWindowHandle::Win32(mut h) if h.hinstance.is_none() => {
            h.hinstance = std::num::NonZeroIsize::new(unsafe { GetWindowLongPtrW(h.hwnd.get(), GWLP_HINSTANCE) })
                .or_else(|| std::num::NonZeroIsize::new(unsafe { GetModuleHandleW(std::ptr::null()) }));
            RawWindowHandle::Win32(h)
        }
        other => other,
    }
}

#[cfg(not(windows))]
fn with_hinstance(window: RawWindowHandle) -> RawWindowHandle {
    window
}

struct State {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    /// Images already transitioned out of UNDEFINED.
    initialized: Vec<bool>,
    extent: vk::Extent2D,
    /// The size asked for (the description's, then `set_size`'s): the images' size where the
    /// surface takes the swapchain's (Wayland), which reports no size of its own.
    requested: vk::Extent2D,
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    /// The textures `acquire` gave for the images, while someone holds them.
    textures: Vec<Weak<VulkanResource>>,
    /// Counts the rebuilds of the images.
    generation: u64,
    /// The semaphore each image's present waits for (`present_acquired`): reused when the
    /// image comes back, by which time that present has waited.
    rendered: Vec<vk::Semaphore>,
    /// Swapchains replaced while textures of their images were still held, with those
    /// textures and their `rendered` semaphores: destroyed once nothing holds the textures.
    retired: Vec<(vk::SwapchainKHR, Vec<Weak<VulkanResource>>, Vec<vk::Semaphore>)>,
    /// The semaphores `acquire` hands to vkAcquireNextImageKHR, each with the main queue's
    /// timeline value of the batch that waits for it (free again once it is reached).
    acquire_ring: Vec<(vk::Semaphore, u64)>,
    next_acquire: usize,
    /// The image `acquire` gave, until `present_acquired`.
    acquired: Option<u32>,
    /// A present or acquire said the images no longer fit the surface.
    stale: bool,
    /// The id of the last present to this swapchain object (they start at 1), on devices with
    /// `present_wait`.
    presented: u64,
}

/// Semaphores of the acquire ring: more than the images that can be acquired at once.
const ACQUIRE_RING: usize = 8;

pub struct VulkanSwapchain {
    instance: Arc<Instance>,
    logical: Arc<Logical>,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    surface_loader: ash::khr::surface::Instance,
    loader: ash::khr::swapchain::Device,
    wanted: vk::Format,
    desc: SwapchainDesc,
    /// The window, to ask Windows about its monitor.
    #[cfg_attr(not(all(windows, feature = "d3d12")), allow(dead_code))]
    window: RawWindowHandle,
    /// VK_EXT_hdr_metadata, enabled on the device whenever it has it.
    hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    acquired: vk::Semaphore,
    rendered: vk::Semaphore,
    state: Mutex<State>,
}

// Raw Vulkan handles are plain integers; access is serialized by the mutexes.
unsafe impl Send for VulkanSwapchain {}
unsafe impl Sync for VulkanSwapchain {}

impl VulkanSwapchain {
    pub unsafe fn new(
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        logical: Arc<Logical>,
        display: RawDisplayHandle,
        window: RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Self> {
        if !logical.swapchain {
            return Err(Error::Unsupported("swapchains (VK_KHR_swapchain or surface extensions missing)".into()));
        }
        let wanted = vk_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let window = with_hinstance(window);
        let surface = unsafe { ash_window::create_surface(&instance.entry, &instance.instance, display, window, None) }
            .map_err(|e| Error::Backend(format!("unable to create vulkan surface: {e}")))?;
        let surface_loader = ash::khr::surface::Instance::new(&instance.entry, &instance.instance);
        let supported = unsafe { surface_loader.get_physical_device_surface_support(physical, logical.main().family, surface) }.unwrap_or(false);
        if !supported {
            unsafe { surface_loader.destroy_surface(surface, None) };
            return Err(Error::Unsupported("the compute queue cannot present to this surface".into()));
        }
        let loader = ash::khr::swapchain::Device::new(&instance.instance, &logical.device);
        let has_metadata = unsafe { instance.instance.enumerate_device_extension_properties(physical) }
            .is_ok_and(|all| all.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::hdr_metadata::NAME)));
        let hdr_metadata = has_metadata.then(|| ash::ext::hdr_metadata::Device::new(&instance.instance, &logical.device));
        let d = &logical.device;
        let acquired = unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vkerr)?;
        let rendered = unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vkerr)?;
        let sc = Self {
            instance,
            logical,
            physical,
            surface,
            surface_loader,
            loader,
            wanted,
            desc: *desc,
            window,
            hdr_metadata,
            acquired,
            rendered,
            state: Mutex::new(State {
                swapchain: vk::SwapchainKHR::null(),
                images: Vec::new(),
                initialized: Vec::new(),
                extent: vk::Extent2D::default(),
                requested: vk::Extent2D { width: desc.width.max(1), height: desc.height.max(1) },
                format: wanted,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                textures: Vec::new(),
                generation: 0,
                rendered: Vec::new(),
                retired: Vec::new(),
                acquire_ring: Vec::new(),
                next_acquire: 0,
                acquired: None,
                stale: false,
                presented: 0,
            }),
        };
        // Drop destroys what was made so far when the first build fails.
        let built = unsafe { sc.recreate(&mut sc.state.lock().unwrap()) };
        built?;
        Ok(sc)
    }

    /// (Re)build the swapchain for the current surface size (rotation, resize).
    unsafe fn recreate(&self, state: &mut State) -> Result<()> {
        log::debug!("compushady: (re)creating vulkan swapchain");
        let sl = &self.surface_loader;
        let caps = unsafe { sl.get_physical_device_surface_capabilities(self.physical, self.surface) }.map_err(vkerr)?;
        let formats = unsafe { sl.get_physical_device_surface_formats(self.physical, self.surface) }.map_err(vkerr)?;
        let format = match self.desc.color_space {
            // Exactly the pair asked for, among those compushady names.
            Some(space) => {
                let listed = pairs(&formats).contains(&(self.desc.format, space));
                formats
                    .iter()
                    .find(|f| listed && f.format == self.wanted && f.color_space == vk_color_space(space))
                    .copied()
                    .ok_or_else(|| unlisted_pair(self.desc.format, space))?
            }
            // SDR: the wanted format, never one of its HDR entries.
            None => {
                let sdr = || formats.iter().filter(|f| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR);
                sdr()
                    .find(|f| f.format == self.wanted)
                    .or_else(|| {
                        // Same size class, so present can blit (RGBA8 surfaces on Android, BGRA8 elsewhere).
                        sdr().find(|f| matches!(f.format, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM))
                    })
                    .or_else(|| sdr().next())
                    .or_else(|| formats.first())
                    .copied()
                    .ok_or_else(|| Error::Backend("surface exposes no formats".into()))?
            }
        };
        if self.desc.present_mode != PresentMode::Vsync {
            let listed = unsafe { sl.get_physical_device_surface_present_modes(self.physical, self.surface) }.map_err(vkerr)?;
            if !listed.contains(&vk_present_mode(self.desc.present_mode)) {
                return Err(unlisted_mode(self.desc.present_mode));
            }
        }
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            state.requested
        };
        let mut count = self.desc.num_buffers.max(caps.min_image_count);
        if caps.max_image_count > 0 {
            count = count.min(caps.max_image_count);
        }
        let transform = if caps.supported_transforms.contains(vk::SurfaceTransformFlagsKHR::IDENTITY) {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| caps.supported_composite_alpha.contains(*a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(self.image_usage(&caps, format.format))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(alpha)
            .present_mode(vk_present_mode(self.desc.present_mode))
            .clipped(true)
            .old_swapchain(state.swapchain);
        let swapchain = unsafe { self.loader.create_swapchain(&info, None) }.map_err(|e| Error::Backend(format!("unable to create Swapchain: {e}")))?;
        if state.swapchain != vk::SwapchainKHR::null() {
            self.logical.wait_idle();
            let textures = std::mem::take(&mut state.textures);
            let rendered = std::mem::take(&mut state.rendered);
            // Textures of the old images still held: the images stay until they go.
            state.retired.push((state.swapchain, textures, rendered));
            self.reap(state);
        }
        state.images = unsafe { self.loader.get_swapchain_images(swapchain) }.map_err(vkerr)?;
        state.initialized = vec![false; state.images.len()];
        state.textures = vec![Weak::new(); state.images.len()];
        state.rendered = Vec::with_capacity(state.images.len());
        for _ in 0..state.images.len() {
            state.rendered.push(unsafe { self.logical.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vkerr)?);
        }
        state.generation += 1;
        state.acquired = None;
        state.stale = false;
        state.presented = 0;
        state.swapchain = swapchain;
        state.extent = extent;
        state.format = format.format;
        state.color_space = format.color_space;
        Ok(())
    }
}

impl VulkanSwapchain {
    /// Present image `index` after `waits`, with the next present id on devices that can
    /// wait for it. (The callers hold the queue's lock over their submission and this: it nests.)
    unsafe fn queue_present(&self, state: &mut State, queue: vk::Queue, waits: &[vk::Semaphore], index: u32) -> ash::prelude::VkResult<bool> {
        let (swapchains, indices, ids) = ([state.swapchain], [index], [state.presented + 1]);
        let mut id = vk::PresentIdKHR::default().present_ids(&ids);
        let mut present = vk::PresentInfoKHR::default().wait_semaphores(waits).swapchains(&swapchains).image_indices(&indices);
        if self.logical.present_wait.is_some() {
            present = present.push_next(&mut id);
        }
        let _q = self.logical.queue_lock_for(queue);
        let presented = unsafe { self.loader.queue_present(queue, &present) };
        if presented.is_ok() {
            state.presented += 1;
        }
        presented
    }

    /// The wanted format when the surface has it (it may be one of several names of the
    /// Vulkan format), else the name of what was chosen in its place.
    fn format_name(&self, state: &State) -> Format {
        if state.format == self.wanted { self.desc.format } else { formats_of(state.format).next().unwrap_or(self.desc.format) }
    }

    /// The usage of the images: render target and copies both ways always, sampled where the
    /// surface and the format allow it. Never storage: Mali (and other tilers) would make
    /// them uncompressed, for the drawing and for the compositor that reads them; `acquire`
    /// describes them as `no_storage`.
    fn image_usage(&self, caps: &vk::SurfaceCapabilitiesKHR, format: vk::Format) -> vk::ImageUsageFlags {
        let features = unsafe { self.instance.instance.get_physical_device_format_properties(self.physical, format) }.optimal_tiling_features;
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        for (u, f) in [
            (vk::ImageUsageFlags::TRANSFER_SRC, vk::FormatFeatureFlags::TRANSFER_SRC),
            (vk::ImageUsageFlags::SAMPLED, vk::FormatFeatureFlags::SAMPLED_IMAGE),
        ] {
            if caps.supported_usage_flags.contains(u) && features.contains(f) {
                usage |= u;
            }
        }
        usage
    }

    /// Destroy the retired swapchains whose textures are all gone (the queue is idle since they
    /// were retired: `recreate` waited).
    fn reap(&self, state: &mut State) {
        let d = &self.logical.device;
        state.retired.retain(|(swapchain, textures, rendered)| {
            if textures.iter().any(|t| t.strong_count() > 0) {
                return true;
            }
            unsafe {
                self.loader.destroy_swapchain(*swapchain, None);
                for s in rendered {
                    d.destroy_semaphore(*s, None);
                }
            }
            false
        });
    }

    /// The images no longer fit the surface (a present or acquire said so, or the surface has
    /// another size now).
    fn stale(&self, state: &State) -> bool {
        state.stale
            || unsafe { self.surface_loader.get_physical_device_surface_capabilities(self.physical, self.surface) }
                .is_ok_and(|caps| {
                    let size = if caps.current_extent.width != u32::MAX { caps.current_extent } else { state.requested };
                    size != state.extent
                })
    }

    /// Submit to the main queue a batch that waits for `acquired` (binary) and signals the
    /// queue's timeline, which the next submission then waits for (a semaphore wait orders its
    /// own batch only). With `init`, the batch moves that new image from UNDEFINED to
    /// PRESENT_SRC_KHR, where acquired images rest, and is waited for. Returns its value.
    fn wait_acquired(&self, acquired: vk::Semaphore, init: Option<vk::Image>) -> Result<u64> {
        let d = &self.logical.device;
        let main = self.logical.main();
        let timeline = main.timeline.ok_or_else(|| Error::Unsupported("drawing into swapchain images without timeline semaphores".into()))?;
        let cmd = main.cmd.lock().unwrap();
        let mut inflight = main.inflight.lock().unwrap();
        let next = inflight.value + 1;
        let mut waits = vec![acquired];
        let mut wait_values = vec![0];
        if let Some(v) = inflight.sparse_wait {
            waits.push(timeline);
            wait_values.push(v);
        }
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let mut cmds = Vec::new();
        if let Some(image) = init {
            unsafe {
                d.reset_command_buffer(*cmd, vk::CommandBufferResetFlags::empty()).map_err(vkerr)?;
                d.begin_command_buffer(*cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr)?;
                let b = barrier(image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::PRESENT_SRC_KHR);
                d.cmd_pipeline_barrier(*cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
                d.end_command_buffer(*cmd).map_err(vkerr)?;
            }
            cmds.push(*cmd);
        }
        let signals = [timeline];
        let signal_values = [next];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
        let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&signals).push_next(&mut values)];
        let fence = if init.is_some() { main.fence } else { vk::Fence::null() };
        {
            let _q = self.logical.queue_lock_for(main.queue);
            unsafe { d.queue_submit(main.queue, &submit, fence) }.map_err(lost_or("unable to wait for a swapchain image"))?;
        }
        inflight.value = next;
        inflight.sparse_wait = Some(next);
        if init.is_some() {
            unsafe {
                d.wait_for_fences(&[main.fence], true, u64::MAX).map_err(vkerr)?;
                d.reset_fences(&[main.fence]).map_err(vkerr)?;
            }
        }
        Ok(next)
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        // NVIDIA (621.47, Windows): when a vsync swapchain goes before its last present was
        // waited for, the first present of the next immediate or mailbox one may never return
        // (idle queues don't help: presents are not queue work). Not for long: a window that
        // shows nothing may never finish it.
        if let Some(wait) = &self.logical.present_wait {
            let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
            if state.presented > 0 && state.swapchain != vk::SwapchainKHR::null() {
                let _ = unsafe { wait.wait_for_present(state.swapchain, state.presented, 200_000_000) };
            }
        }
        let d = &self.logical.device;
        let mut state = self.state.lock().unwrap();
        unsafe {
            self.logical.wait_idle();
            self.loader.destroy_swapchain(state.swapchain, None);
            for (swapchain, _, rendered) in state.retired.drain(..) {
                self.loader.destroy_swapchain(swapchain, None);
                for s in rendered {
                    d.destroy_semaphore(s, None);
                }
            }
            let state = &mut *state;
            for s in state.rendered.drain(..).chain(state.acquire_ring.drain(..).map(|(s, _)| s)) {
                d.destroy_semaphore(s, None);
            }
            d.destroy_semaphore(self.acquired, None);
            d.destroy_semaphore(self.rendered, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
        let _ = &self.instance;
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

impl SwapchainImpl for VulkanSwapchain {
    fn format(&self) -> Format {
        let state = self.state.lock().unwrap();
        self.format_name(&state)
    }

    fn color_space(&self) -> ColorSpace {
        match self.state.lock().unwrap().color_space {
            vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT => ColorSpace::ScRgbLinear,
            vk::ColorSpaceKHR::HDR10_ST2084_EXT => ColorSpace::Hdr10Pq,
            _ => ColorSpace::Srgb,
        }
    }

    fn present_mode(&self) -> PresentMode {
        self.desc.present_mode
    }

    fn display_info(&self) -> DisplayInfo {
        #[cfg(all(windows, feature = "d3d12"))]
        if let RawWindowHandle::Win32(h) = self.window {
            return crate::backend::dxgi_display::display_info(h.hwnd.get());
        }
        // No window system call says whether the display is in an HDR mode: the swapchain's
        // colour space stands for it.
        let hdr = self.color_space().is_hdr();
        // Linux: the luminances of the display's EDID, when there is one display only.
        #[cfg(target_os = "linux")]
        if let Some(edid) = crate::backend::edid::sole_display() {
            return edid.display_info(hdr);
        }
        DisplayInfo { hdr, ..Default::default() }
    }

    fn set_hdr_metadata(&self, m: &HdrMetadata) -> Result<()> {
        let Some(ext) = &self.hdr_metadata else {
            return Err(Error::Unsupported("HDR metadata (VK_EXT_hdr_metadata) on this device".into()));
        };
        let xy = |v: [f32; 2]| vk::XYColorEXT { x: v[0], y: v[1] };
        let metadata = vk::HdrMetadataEXT::default()
            .display_primary_red(xy(m.red))
            .display_primary_green(xy(m.green))
            .display_primary_blue(xy(m.blue))
            .white_point(xy(m.white))
            .max_luminance(m.max_mastering_luminance)
            .min_luminance(m.min_mastering_luminance)
            .max_content_light_level(m.max_content_light_level)
            .max_frame_average_light_level(m.max_frame_average_light_level);
        let state = self.state.lock().unwrap();
        unsafe { ext.set_hdr_metadata(&[state.swapchain], &[metadata]) };
        Ok(())
    }

    fn size(&self) -> (u32, u32) {
        let s = self.state.lock().unwrap();
        (s.extent.width, s.extent.height)
    }

    fn wait_frame(&self, timeout: std::time::Duration) -> Result<bool> {
        let (Some(latency), Some(wait)) = (self.desc.frame_latency, &self.logical.present_wait) else {
            return Err(Error::Value("the swapchain was created without SwapchainDesc::frame_latency".into()));
        };
        // Held for the wait: the swapchain must not be rebuilt under it.
        let state = self.state.lock().unwrap();
        // The frame whose showing leaves fewer than `latency` behind it. Nothing to wait for
        // in the first frames, nor after a rebuild.
        let Some(id) = (state.presented + 1).checked_sub(latency as u64).filter(|id| *id > 0) else { return Ok(true) };
        let ns = timeout.as_nanos().min(u64::MAX as u128) as u64;
        match unsafe { wait.wait_for_present(state.swapchain, id, ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            // The images no longer fit: the next acquire or present rebuilds them.
            Err(vk::Result::SUBOPTIMAL_KHR | vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
            Err(e) => Err(lost_or("unable to wait for the Swapchain")(e)),
        }
    }

    fn out_of_date(&self) -> bool {
        let state = self.state.lock().unwrap();
        self.stale(&state)
    }

    fn set_size(&self, width: u32, height: u32) {
        self.state.lock().unwrap().requested = vk::Extent2D { width: width.max(1), height: height.max(1) };
    }

    fn acquire(&self) -> Result<AcquiredImage> {
        let main = self.logical.main();
        let timeline = main.timeline.ok_or_else(|| Error::Unsupported("drawing into swapchain images without timeline semaphores (use Swapchain::present)".into()))?;
        let d = &self.logical.device;
        let mut state = self.state.lock().unwrap();
        self.reap(&mut state);
        if self.stale(&state) {
            unsafe { self.recreate(&mut state)? };
        }
        if state.acquire_ring.is_empty() {
            for _ in 0..ACQUIRE_RING {
                let s = unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vkerr)?;
                state.acquire_ring.push((s, 0));
            }
        }
        // A semaphore whose earlier wait is done (vkAcquireNextImageKHR wants none pending).
        let slot = state.next_acquire;
        state.next_acquire = (slot + 1) % ACQUIRE_RING;
        let (semaphore, waited) = state.acquire_ring[slot];
        if waited > 0 {
            let semaphores = [timeline];
            let values = [waited];
            unsafe { d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values), u64::MAX) }.map_err(lost_or("unable to wait for the queue"))?;
        }
        let index = loop {
            match unsafe { self.loader.acquire_next_image(state.swapchain, u64::MAX, semaphore, vk::Fence::null()) } {
                Ok((index, suboptimal)) => {
                    // Still a usable image: the next acquire rebuilds when the size changed.
                    state.stale |= suboptimal && self.stale(&state);
                    break index as usize;
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => unsafe { self.recreate(&mut state)? },
                Err(e) => return Err(lost_or("unable to acquire next image from Swapchain")(e)),
            }
        };
        let init = (!state.initialized[index]).then_some(state.images[index]);
        let value = self.wait_acquired(semaphore, init)?;
        state.acquire_ring[slot].1 = value;
        state.initialized[index] = true;
        let format = self.format_name(&state);
        let desc = crate::TextureDesc::d2(state.extent.width, state.extent.height, format).with_no_storage(true);
        let image = match state.textures[index].upgrade() {
            Some(t) => t,
            None => {
                let t = Arc::new(VulkanResource::wrap_swapchain_image(self.logical.clone(), state.images[index], &desc)?);
                state.textures[index] = Arc::downgrade(&t);
                t
            }
        };
        state.acquired = Some(index as u32);
        Ok(AcquiredImage { index: index as u32, generation: state.generation, image, desc })
    }

    fn present_acquired(&self) -> Result<()> {
        let d = &self.logical.device;
        let main = self.logical.main();
        let timeline = main.timeline.ok_or_else(|| Error::Unsupported("drawing into swapchain images without timeline semaphores".into()))?;
        let mut state = self.state.lock().unwrap();
        let index = state.acquired.take().ok_or_else(|| Error::Value("no swapchain image is acquired".into()))?;
        let rendered = [state.rendered[index as usize]];
        let presented = {
            // An empty batch signals the image's semaphore once the queue's earlier work is
            // done (a signal's first scope is every earlier submission of the queue), after a
            // pending wait (the acquire's, when nothing drew the image) that it leaves to the
            // next list.
            let _cmd = main.cmd.lock().unwrap();
            let inflight = main.inflight.lock().unwrap();
            let (waits, wait_values) = match inflight.sparse_wait {
                Some(v) => (vec![timeline], vec![v]),
                None => (vec![], vec![]),
            };
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let signal_values = [0];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
            let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&rendered).push_next(&mut values)];
            let _q = self.logical.queue_lock_for(main.queue);
            unsafe { d.queue_submit(main.queue, &submit, vk::Fence::null()) }.map_err(lost_or("unable to submit to Queue"))?;
            unsafe { self.queue_present(&mut state, main.queue, &rendered, index) }
        };
        match presented {
            Ok(suboptimal) => {
                state.stale |= suboptimal && self.stale(&state);
                Ok(())
            }
            // The next acquire rebuilds the images.
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                state.stale = true;
                Ok(())
            }
            Err(e) => Err(lost_or("unable to present Swapchain")(e)),
        }
    }

    /// Copy (or blit) `texture` into the next image and present it. With timeline semaphores
    /// nothing is waited for: the copy is a main queue submission of its own on the queue's
    /// timeline (its command buffer recycled once the timeline passes it), which waits for the
    /// image's acquire and signals the image's `rendered` semaphore for the present. The
    /// texture outlives the copy: a resource waits for the queues before it is destroyed, and
    /// the copy's last barrier orders later work on the queue after its read. Without timeline
    /// semaphores the copy is waited for.
    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = texture.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Texture object".into()))?;
        let Kind::Image { image: src_image, extent: src_extent, format: src_format, .. } = src.kind else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let mut state = self.state.lock().unwrap();
        let d = &self.logical.device;
        if self.stale(&state) {
            unsafe { self.recreate(&mut state)? };
        }
        let main = self.logical.main();
        // An acquire semaphore whose earlier wait is done (asynchronous path).
        let slot = main.timeline.map(|timeline| -> Result<usize> {
            if state.acquire_ring.is_empty() {
                for _ in 0..ACQUIRE_RING {
                    let s = unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vkerr)?;
                    state.acquire_ring.push((s, 0));
                }
            }
            let slot = state.next_acquire;
            state.next_acquire = (slot + 1) % ACQUIRE_RING;
            let waited = state.acquire_ring[slot].1;
            if waited > 0 {
                let semaphores = [timeline];
                let values = [waited];
                unsafe { d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values), u64::MAX) }.map_err(lost_or("unable to wait for the queue"))?;
            }
            Ok(slot)
        });
        let slot = slot.transpose()?;
        let acquire_semaphore = slot.map_or(self.acquired, |s| state.acquire_ring[s].0);
        let index = loop {
            match unsafe { self.loader.acquire_next_image(state.swapchain, u64::MAX, acquire_semaphore, vk::Fence::null()) } {
                Ok((index, _suboptimal)) => break index,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => unsafe { self.recreate(&mut state)? },
                Err(e) => return Err(lost_or("unable to acquire next image from Swapchain")(e)),
            }
        };
        let dst = state.images[index as usize];
        let first_use = !state.initialized[index as usize];
        state.initialized[index as usize] = true;
        let extent = state.extent;
        let x = x.min(extent.width.saturating_sub(1));
        let y = y.min(extent.height.saturating_sub(1));
        let width = src_extent.width.min(extent.width - x);
        let height = src_extent.height.min(extent.height - y);
        let same_format = src_format == state.format;
        let record = |cmd: vk::CommandBuffer| -> Result<()> {
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr)?;
                super::full_barrier(d, cmd);
                let from = if first_use { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::PRESENT_SRC_KHR };
                let pre = [
                    barrier(dst, from, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                    barrier(src_image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                ];
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &pre);
                if first_use {
                    d.cmd_clear_color_image(cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[color_range(0, 1)]);
                    // The copy writes after the clear.
                    let cleared = [barrier(dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL)];
                    d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &cleared);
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
                        .dst_offsets([
                            vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
                            vk::Offset3D { x: (x + width) as i32, y: (y + height) as i32, z: 1 },
                        ]);
                    d.cmd_blit_image(cmd, src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::NEAREST);
                }
                let post = [
                    barrier(dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR),
                    barrier(src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL),
                ];
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &post);
                d.end_command_buffer(cmd).map_err(vkerr)
            }
        };

        let presented = match (main.timeline, slot) {
            (Some(timeline), Some(slot)) => {
                let rendered = state.rendered[index as usize];
                // The main queue's mutex guards its pool and the queue.
                let _pool = main.cmd.lock().unwrap();
                let completed = unsafe { d.get_semaphore_counter_value(timeline) }.map_err(vkerr)?;
                let mut inflight = main.inflight.lock().unwrap();
                let (done, still): (Vec<_>, Vec<_>) = inflight.pending.drain(..).partition(|(v, _)| *v <= completed);
                inflight.pending = still;
                inflight.free.extend(done.into_iter().map(|(_, c)| c));
                let cmd = match inflight.free.pop() {
                    Some(c) => {
                        unsafe { d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty()) }.map_err(vkerr)?;
                        c
                    }
                    None => unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(main.pool).command_buffer_count(1)) }.map_err(vkerr)?[0],
                };
                if let Err(e) = record(cmd) {
                    inflight.free.push(cmd);
                    return Err(e);
                }
                let value = inflight.value + 1;
                let mut waits = vec![acquire_semaphore];
                let mut wait_values = vec![0];
                if let Some(v) = inflight.sparse_wait {
                    waits.push(timeline);
                    wait_values.push(v);
                }
                let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
                let signals = [timeline, rendered];
                let signal_values = [value, 0];
                let cmds = [cmd];
                let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
                let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&signals).push_next(&mut values)];
                let _q = self.logical.queue_lock_for(main.queue);
                let submitted = unsafe { d.queue_submit(main.queue, &submit, vk::Fence::null()) };
                // Presented right after its copy, under the same lock.
                let presented = submitted.map(|()| unsafe { self.queue_present(&mut state, main.queue, &[rendered], index) });
                drop(_q);
                let presented = match presented {
                    Ok(p) => p,
                    Err(e) => {
                        inflight.free.push(cmd);
                        return Err(lost_or("unable to copy image to Swapchain")(e));
                    }
                };
                inflight.value = value;
                inflight.sparse_wait = None;
                inflight.pending.push((value, cmd));
                state.acquire_ring[slot].1 = value;
                presented
            }
            _ => {
                // The main queue's mutex: swapchains present from it.
                let cmd = main.cmd.lock().unwrap();
                unsafe { d.reset_command_buffer(*cmd, vk::CommandBufferResetFlags::empty()) }.map_err(vkerr)?;
                record(*cmd)?;
                let waits = [self.acquired];
                let stages = [vk::PipelineStageFlags::TRANSFER];
                let cmds = [*cmd];
                let signals = [self.rendered];
                let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&signals)];
                let submitted = {
                    let _q = self.logical.queue_lock_for(main.queue);
                    unsafe { d.queue_submit(main.queue, &submit, main.fence) }
                };
                submitted.map_err(lost_or("unable to copy image to Swapchain"))?;
                let presented = {
                    let _q = self.logical.queue_lock_for(main.queue);
                    unsafe { self.queue_present(&mut state, main.queue, &signals, index) }
                };
                unsafe {
                    d.wait_for_fences(&[main.fence], true, u64::MAX).map_err(vkerr)?;
                    d.reset_fences(&[main.fence]).map_err(vkerr)?;
                }
                // `cmd` already guards the queue: `Logical::wait_idle` would lock it again (deadlock).
                {
                    let _q = self.logical.queue_lock_for(main.queue);
                    unsafe { self.logical.queue_idle(main.queue) };
                }
                presented
            }
        };
        match presented {
            // SUBOPTIMAL is only a hint: Android reports it on every present when the
            // compositor rotates for us (identity pre-transform on a rotated display).
            // Rebuild only when the surface size really changed.
            Ok(suboptimal) => {
                if suboptimal {
                    let caps = unsafe { self.surface_loader.get_physical_device_surface_capabilities(self.physical, self.surface) }.map_err(vkerr)?;
                    if caps.current_extent.width != u32::MAX && caps.current_extent != state.extent {
                        unsafe { self.recreate(&mut state)? };
                    }
                }
                Ok(())
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => unsafe { self.recreate(&mut state) },
            Err(e) => Err(lost_or("unable to present Swapchain")(e)),
        }
    }
}
