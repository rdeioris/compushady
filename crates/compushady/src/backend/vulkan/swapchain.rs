//! Vulkan swapchain (port of the legacy `vulkan_Swapchain`): `present` copies a texture into
//! the next image (or blits it when the surface format differs) and presents it.

use std::sync::{Arc, Mutex};

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::format::vk_format;
use super::resource::{Kind, VulkanResource, color_range};
use super::{Instance, Logical, lost_or, vkerr};
use crate::backend::{ResourceImpl, SwapchainImpl};
use crate::types::SwapchainDesc;
use crate::{Error, Result};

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
    format: vk::Format,
}

pub struct VulkanSwapchain {
    instance: Arc<Instance>,
    logical: Arc<Logical>,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    surface_loader: ash::khr::surface::Instance,
    loader: ash::khr::swapchain::Device,
    wanted: vk::Format,
    desc: SwapchainDesc,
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
            acquired,
            rendered,
            state: Mutex::new(State {
                swapchain: vk::SwapchainKHR::null(),
                images: Vec::new(),
                initialized: Vec::new(),
                extent: vk::Extent2D::default(),
                format: wanted,
            }),
        };
        {
            let mut state = sc.state.lock().unwrap();
            unsafe { sc.recreate(&mut state)? };
        }
        Ok(sc)
    }

    /// (Re)build the swapchain for the current surface size (rotation, resize).
    unsafe fn recreate(&self, state: &mut State) -> Result<()> {
        log::debug!("compushady: (re)creating vulkan swapchain");
        let sl = &self.surface_loader;
        let caps = unsafe { sl.get_physical_device_surface_capabilities(self.physical, self.surface) }.map_err(vkerr)?;
        let formats = unsafe { sl.get_physical_device_surface_formats(self.physical, self.surface) }.map_err(vkerr)?;
        let format = formats
            .iter()
            .find(|f| f.format == self.wanted)
            .or_else(|| {
                // Same size class, so present can blit (RGBA8 surfaces on Android, BGRA8 elsewhere).
                formats.iter().find(|f| matches!(f.format, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM))
            })
            .or_else(|| formats.first())
            .copied()
            .ok_or_else(|| Error::Backend("surface exposes no formats".into()))?;
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D { width: self.desc.width.max(1), height: self.desc.height.max(1) }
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
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(alpha)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true)
            .old_swapchain(state.swapchain);
        let swapchain = unsafe { self.loader.create_swapchain(&info, None) }.map_err(|e| Error::Backend(format!("unable to create Swapchain: {e}")))?;
        if state.swapchain != vk::SwapchainKHR::null() {
            unsafe {
                self.logical.wait_idle();
                self.loader.destroy_swapchain(state.swapchain, None);
            }
        }
        state.images = unsafe { self.loader.get_swapchain_images(swapchain) }.map_err(vkerr)?;
        state.initialized = vec![false; state.images.len()];
        state.swapchain = swapchain;
        state.extent = extent;
        state.format = format.format;
        Ok(())
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        let d = &self.logical.device;
        let state = self.state.lock().unwrap();
        unsafe {
            self.logical.wait_idle();
            self.loader.destroy_swapchain(state.swapchain, None);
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
    fn size(&self) -> (u32, u32) {
        let s = self.state.lock().unwrap();
        (s.extent.width, s.extent.height)
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = texture.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Texture object".into()))?;
        let Kind::Image { image: src_image, extent: src_extent, format: src_format, .. } = src.kind else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let mut state = self.state.lock().unwrap();
        let d = &self.logical.device;
        let index = loop {
            match unsafe { self.loader.acquire_next_image(state.swapchain, u64::MAX, self.acquired, vk::Fence::null()) } {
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

        // The main queue's mutex: swapchains present from it.
        let cmd = self.logical.main().cmd.lock().unwrap();
        unsafe {
            d.reset_command_buffer(*cmd, vk::CommandBufferResetFlags::empty()).map_err(vkerr)?;
            d.begin_command_buffer(*cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr)?;
            super::full_barrier(d, *cmd);
            let from = if first_use { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::PRESENT_SRC_KHR };
            let pre = [
                barrier(dst, from, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                barrier(src_image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            ];
            d.cmd_pipeline_barrier(*cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &pre);
            if first_use {
                d.cmd_clear_color_image(*cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[color_range(0, 1)]);
            }
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            if same_format {
                let region = vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .dst_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
                    .extent(vk::Extent3D { width, height, depth: 1 });
                d.cmd_copy_image(*cmd, src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            } else {
                let region = vk::ImageBlit::default()
                    .src_subresource(layers)
                    .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }])
                    .dst_subresource(layers)
                    .dst_offsets([
                        vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
                        vk::Offset3D { x: (x + width) as i32, y: (y + height) as i32, z: 1 },
                    ]);
                d.cmd_blit_image(*cmd, src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::NEAREST);
            }
            let post = [
                barrier(dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR),
                barrier(src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL),
            ];
            d.cmd_pipeline_barrier(*cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &post);
            d.end_command_buffer(*cmd).map_err(vkerr)?;

            let waits = [self.acquired];
            let stages = [vk::PipelineStageFlags::TRANSFER];
            let cmds = [*cmd];
            let signals = [self.rendered];
            let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&signals)];
            let submitted = {
                let _q = self.logical.queue_lock.hold();
                d.queue_submit(self.logical.main().queue, &submit, self.logical.main().fence)
            };
            submitted.map_err(lost_or("unable to copy image to Swapchain"))?;

            let swapchains = [state.swapchain];
            let indices = [index];
            let present = vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&swapchains).image_indices(&indices);
            let presented = {
                let _q = self.logical.queue_lock.hold();
                self.loader.queue_present(self.logical.main().queue, &present)
            };
            d.wait_for_fences(&[self.logical.main().fence], true, u64::MAX).map_err(vkerr)?;
            d.reset_fences(&[self.logical.main().fence]).map_err(vkerr)?;
            // `cmd` already guards the queue: `Logical::wait_idle` would lock it again (deadlock).
            {
                let _q = self.logical.queue_lock.hold();
                let _ = d.queue_wait_idle(self.logical.main().queue);
            }
            drop(cmd);
            match presented {
                // SUBOPTIMAL is only a hint: Android reports it on every present when the
                // compositor rotates for us (identity pre-transform on a rotated display).
                // Rebuild only when the surface size really changed.
                Ok(suboptimal) => {
                    if suboptimal {
                        let caps = self.surface_loader.get_physical_device_surface_capabilities(self.physical, self.surface).map_err(vkerr)?;
                        if caps.current_extent.width != u32::MAX && caps.current_extent != state.extent {
                            self.recreate(&mut state)?;
                        }
                    }
                    Ok(())
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.recreate(&mut state),
                Err(e) => Err(lost_or("unable to present Swapchain")(e)),
            }
        }
    }
}
