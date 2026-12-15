//! Adopting an image someone else owns and wants back as an attachment (an OpenXR swapchain
//! image under XR_KHR_vulkan_enable2): a `VkImage` made here with `ash`, outside compushady, in
//! COLOR_ATTACHMENT_OPTIMAL or DEPTH_STENCIL_ATTACHMENT_OPTIMAL, adopted without its memory.
//!
//! The owner's side of the contract is checked the way a runtime would trip on it: after every
//! submission a command buffer of the owner's names the layout it expects as the old layout of
//! a barrier, which the validation layer checks against the layout the image really has
//! (`COMPUSHADY_TEST_DEBUG=1`).
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

mod debug_common;
use ash::vk;
use ash::vk::Handle;
use compushady::*;
use debug_common::*;

const SIZE: u32 = 16;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const COLOR: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
const DEPTH: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

fn vulkan() -> Option<Device> {
    devices().into_iter().find(|d| d.backend() == BackendKind::Vulkan)
}

/// The owner of the foreign images: the `VkDevice` behind a compushady device, driven with
/// `ash` and a command pool of its own, under the device's queue lock.
struct Owner {
    instance: ash::Instance,
    device: ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    pool: vk::CommandPool,
    lock: NativeLock,
}

impl Owner {
    fn of(device: &Device) -> Owner {
        let native = device.export_native().unwrap();
        assert_eq!(native.backend, NATIVE_BACKEND_VULKAN);
        unsafe {
            let gipa: vk::PFN_vkGetInstanceProcAddr = std::mem::transmute(native.handles[3] as usize);
            let entry = ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa });
            let instance = ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(native.handles[0]));
            let vk_device = ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(native.handles[2]));
            let (family, index) = (native.handles[4] as u32, (native.handles[4] >> 32) as u32);
            let queue = vk_device.get_device_queue(family, index);
            let pool = vk_device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).unwrap();
            Owner { instance, device: vk_device, physical: vk::PhysicalDevice::from_raw(native.handles[1]), queue, pool, lock: native.queue_lock }
        }
    }

    /// Run `record` in a command buffer of the owner's, to the end.
    fn run(&self, record: impl FnOnce(vk::CommandBuffer)) {
        let d = &self.device;
        unsafe {
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            record(cmd);
            d.end_command_buffer(cmd).unwrap();
            let cmds = [cmd];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            (self.lock.lock.unwrap())(self.lock.ctx);
            let submitted = d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence);
            (self.lock.unlock.unwrap())(self.lock.ctx);
            submitted.unwrap();
            d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &cmds);
        }
    }

    fn barrier(&self, cmd: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, from: vk::ImageLayout, to: vk::ImageLayout) {
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(from)
            .new_layout(to)
            .src_access_mask(if from == vk::ImageLayout::UNDEFINED { vk::AccessFlags::empty() } else { all })
            .dst_access_mask(all)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range);
        let stages = vk::PipelineStageFlags::ALL_COMMANDS;
        unsafe { self.device.cmd_pipeline_barrier(cmd, stages, stages, vk::DependencyFlags::empty(), &[], &[], &[barrier]) };
    }

    /// A `SIZE` x `SIZE` image of `layers` layers with memory of its own, left in `layout`.
    fn image(&self, format: vk::Format, usage: vk::ImageUsageFlags, layers: u32, layout: vk::ImageLayout) -> (vk::Image, vk::DeviceMemory) {
        let d = &self.device;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        unsafe {
            let image = d.create_image(&info, None).unwrap();
            let req = d.get_image_memory_requirements(image);
            let props = self.instance.get_physical_device_memory_properties(self.physical);
            let ty = (0..props.memory_type_count)
                .find(|i| req.memory_type_bits & (1 << i) != 0 && props.memory_types[*i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .unwrap();
            let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
            d.bind_image_memory(image, memory, 0).unwrap();
            self.run(|cmd| self.barrier(cmd, image, aspect_of(format), vk::ImageLayout::UNDEFINED, layout));
            (image, memory)
        }
    }

    /// What the owner does with its image between two submissions of compushady's: it takes it
    /// in `layout` (the validation layer reports any other).
    fn expect(&self, image: vk::Image, format: vk::Format, layout: vk::ImageLayout) {
        self.run(|cmd| self.barrier(cmd, image, aspect_of(format), layout, layout));
    }

    fn destroy(&self, (image, memory): (vk::Image, vk::DeviceMemory)) {
        unsafe {
            self.device.destroy_image(image, None);
            self.device.free_memory(memory, None);
        }
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        unsafe { self.device.destroy_command_pool(self.pool, None) };
    }
}

fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// What an OpenXR colour swapchain image has (XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT, SAMPLED,
/// TRANSFER_SRC and TRANSFER_DST).
fn colour_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
}

fn depth_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
}

/// The image alone, as a runtime hands it over: no memory.
fn native(image: vk::Image, state: u32) -> NativeResource {
    NativeResource { version: NATIVE_VERSION, handles: [image.as_raw(), 0], offset: 0, state }
}

/// The centre pixel of slice `slice`.
fn centre(device: &Device, t: &Texture, slice: u32) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_slice: slice, ..Default::default() }).unwrap();
    let all = rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap();
    all[((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize..][..4].try_into().unwrap()
}

fn clear(device: &Device, target: &Texture, colour: [f32; 4]) {
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: target, load: Load::Clear(colour), store: true, resolve: None }], depth: None }).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

/// No layout report at all, whatever its id (their ids changed between layer versions), on top
/// of what `clean` refuses.
fn clean_layouts(device: &Device) {
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| m.to_lowercase().contains("layout") && !old_layer_false(m)).collect();
    assert!(reports.is_empty(), "layout reports:\n{reports:#?}");
    clean(device);
}

const WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0, 0.5, 1.0);
}
@fragment
fn copy(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return textureLoad(source, vec2<i32>(pos.xy), 0); }
@fragment
fn blue() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 0.0, 1.0, 1.0); }

struct Eye { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) view: u32 }
@vertex
fn vs_eyes(@builtin(vertex_index) id: u32, @builtin(view_index) view: u32) -> Eye {
    let p = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return Eye(vec4<f32>(p, 0.25 + 0.5 * f32(view), 1.0), view);
}
@fragment
fn eyes(in: Eye) -> @location(0) vec4<f32> { return vec4<f32>(1.0 - f32(in.view), 0.0, f32(in.view), 1.0); }
"#;

/// Frame after frame into an image that rests in COLOR_ATTACHMENT_OPTIMAL: passes that load and
/// clear it, draws, copies and a pass that samples it (which take it to GENERAL inside their
/// list), one-shot and recorded. After each submission the owner finds it where it left it.
#[test]
fn a_render_target_is_drawn_to_where_it_rests() {
    let Some(device) = vulkan() else { return };
    println!("render path: {}", device.debug_render_path());
    drawn_to_where_it_rests(device);
}

/// The same on render pass and framebuffer objects (devices without VK_KHR_dynamic_rendering),
/// whose attachment descriptions carry the layouts.
#[test]
fn a_render_target_rests_without_dynamic_rendering() {
    let Some(device) = vulkan().and_then(|d| d.debug_render_pass_fallback()) else { return };
    assert_eq!(device.debug_render_path(), "render-pass");
    drawn_to_where_it_rests(device);
}

fn drawn_to_where_it_rests(device: Device) {
    let owner = Owner::of(&device);
    let foreign = owner.image(vk::Format::R8G8B8A8_UNORM, colour_usage(), 1, COLOR);
    let rests = || owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
    let desc = TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM);
    let t = unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_RENDER_TARGET), desc) }.unwrap();
    // Passes only: no transition at all.
    clear(&device, &t, RED);
    rests();
    clear(&device, &t, GREEN);
    rests();
    // A copy from it is its own submission: out of the attachment layout and back.
    assert_eq!(centre(&device, &t, 0), [0, 255, 0, 255]);
    rests();
    clear(&device, &t, RED);
    assert_eq!(centre(&device, &t, 0), [255, 0, 0, 255]);
    rests();
    // An upload into it (a copy destination), then a draw over it that loads what is there.
    let up = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload(&[255u8, 255, 0, 255].repeat((SIZE * SIZE) as usize), 0).unwrap();
    up.copy_to(&t, &CopyRegion::default()).unwrap();
    rests();
    assert_eq!(centre(&device, &t, 0), [255, 255, 0, 255]);
    // One list: drawn to, sampled into another target, then drawn to again.
    let other = device.create_texture(desc).unwrap();
    let (vs, copy, blue) = (shaders::wgsl(WGSL, "vs"), shaders::wgsl(WGSL, "copy"), shaders::wgsl(WGSL, "blue"));
    let formats = RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], cull: CullMode::None, ..Default::default() };
    let sample = device.create_rasterizer(&vs, &copy, RasterizerDesc { srv: &[&t], ..formats }).unwrap();
    let fill = device.create_rasterizer(&vs, &blue, formats).unwrap();
    for _ in 0..2 {
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::Clear(GREEN), store: true, resolve: None }], depth: None }).unwrap();
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &other, load: Load::DontCare, store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&sample, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::Load, store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&fill, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        rests();
        assert_eq!(centre(&device, &other, 0), [0, 255, 0, 255]);
        assert_eq!(centre(&device, &t, 0), [0, 0, 255, 255]);
        rests();
    }
    // A list that ends sampling it: the list's own tail returns it.
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &other, load: Load::DontCare, store: true, resolve: None }], depth: None }).unwrap();
    list.draw(&sample, 3, 1, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
    rests();
    // Recorded lists: one that leaves it as a target, one whose settle tail returns it after
    // the body's copy.
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let mut list = device.create_reusable_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::Clear(RED), store: true, resolve: None }], depth: None }).unwrap();
    list.draw(&fill, 3, 1, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
    let drawn = list.finish().unwrap();
    let mut list = device.create_reusable_command_list().unwrap();
    list.copy(&t, &rb, &CopyRegion::default()).unwrap();
    let copied = list.finish().unwrap();
    for _ in 0..2 {
        device.submit_recorded(&drawn).unwrap().wait().unwrap();
        rests();
        device.submit_recorded(&copied).unwrap().wait().unwrap();
        rests();
        assert_eq!(&rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap()[..4], &[0, 0, 255, 255]);
        clear(&device, &t, GREEN);
        rests();
    }
    assert!(matches!(t.export_native(), Err(Error::Unsupported(_))));
    // The owner's image outlives the texture, with its layout: compushady frees neither.
    drop((sample, t));
    device.wait_idle().unwrap();
    rests();
    owner.destroy(foreign);
    clean_layouts(&device);
}

/// The baked targets of a `Rasterizer` (the one-shot API): its clear and its draw.
#[test]
fn baked_targets_rest_too() {
    let Some(device) = vulkan() else { return };
    baked_targets(device);
}

#[test]
fn baked_targets_rest_without_dynamic_rendering() {
    let Some(device) = vulkan().and_then(|d| d.debug_render_pass_fallback()) else { return };
    baked_targets(device);
}

fn baked_targets(device: Device) {
    let owner = Owner::of(&device);
    let foreign = owner.image(vk::Format::R8G8B8A8_UNORM, colour_usage(), 1, COLOR);
    let foreign_depth = owner.image(vk::Format::D32_SFLOAT, depth_usage(), 1, DEPTH);
    let rests = || {
        owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
        owner.expect(foreign_depth.0, vk::Format::D32_SFLOAT, DEPTH);
    };
    let t = unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_RENDER_TARGET), TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM)) }.unwrap();
    let depth = unsafe { device.adopt_texture(&native(foreign_depth.0, NATIVE_STATE_DEPTH_WRITE), TextureDesc::d2(SIZE, SIZE, Format::D32_FLOAT)) }.unwrap();
    let (vs, blue) = (shaders::wgsl(WGSL, "vs"), shaders::wgsl(WGSL, "blue"));
    let baked = device.create_rasterizer(&vs, &blue, RasterizerDesc { rtv: &[&t], dsv: Some(&depth), cull: CullMode::None, ..Default::default() }).unwrap();
    for _ in 0..2 {
        let mut list = device.create_command_list().unwrap();
        list.clear(&baked, RED).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        rests();
        assert_eq!(centre(&device, &t, 0), [255, 0, 0, 255]);
        let mut list = device.create_command_list().unwrap();
        list.clear(&baked, GREEN).unwrap();
        list.draw(&baked, 3, 1, 0, 0, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        rests();
        assert_eq!(centre(&device, &t, 0), [0, 0, 255, 255]);
    }
    drop((baked, t, depth));
    owner.destroy(foreign);
    owner.destroy(foreign_depth);
    clean_layouts(&device);
}

#[test]
fn a_depth_target_rests_in_its_attachment_layout() {
    let Some(device) = vulkan() else { return };
    let owner = Owner::of(&device);
    let foreign = owner.image(vk::Format::D32_SFLOAT, depth_usage(), 1, DEPTH);
    let rests = || owner.expect(foreign.0, vk::Format::D32_SFLOAT, DEPTH);
    let colour = device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM)).unwrap();
    let desc = TextureDesc::d2(SIZE, SIZE, Format::D32_FLOAT);
    let depth = unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_DEPTH_WRITE), desc) }.unwrap();
    let (vs, blue) = (shaders::wgsl(WGSL, "vs"), shaders::wgsl(WGSL, "blue"));
    let fill = device.create_rasterizer(&vs, &blue, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], dsv_format: Some(Format::D32_FLOAT), cull: CullMode::None, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size: depth.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    for _ in 0..2 {
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget { view: &colour, load: Load::Clear(RED), store: true, resolve: None }],
            depth: Some(DepthTarget { view: &depth, load: Load::Clear(1.0), store: true, stencil: Load::DontCare, resolve: None }),
        })
        .unwrap();
        list.draw(&fill, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        rests();
        // The depth the draw wrote, read with a copy.
        depth.copy_to(&rb, &CopyRegion::default()).unwrap();
        rests();
        let first: [u8; 4] = rb.readback(4, 0).unwrap().try_into().unwrap();
        assert_eq!(f32::from_le_bytes(first), 0.5);
    }
    drop(depth);
    owner.destroy(foreign);
    clean_layouts(&device);
}

/// Both eyes in one image of two layers, as an OpenXR swapchain of `arraySize` 2: one multiview
/// draw into the colour and depth arrays where they rest.
#[test]
fn two_layers_are_drawn_with_multiview() {
    let Some(device) = vulkan() else { return };
    if device.capabilities().max_views < 2 {
        return;
    }
    let owner = Owner::of(&device);
    let foreign = owner.image(vk::Format::R8G8B8A8_UNORM, colour_usage(), 2, COLOR);
    let foreign_depth = owner.image(vk::Format::D32_SFLOAT, depth_usage(), 2, DEPTH);
    let rests = || {
        owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
        owner.expect(foreign_depth.0, vk::Format::D32_SFLOAT, DEPTH);
    };
    let colour = unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_RENDER_TARGET), TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM).with_slices(2)) }.unwrap();
    let depth = unsafe { device.adopt_texture(&native(foreign_depth.0, NATIVE_STATE_DEPTH_WRITE), TextureDesc::d2(SIZE, SIZE, Format::D32_FLOAT).with_slices(2)) }.unwrap();
    let (vs, ps) = (shaders::wgsl(WGSL, "vs_eyes"), shaders::wgsl(WGSL, "eyes"));
    let both = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], dsv_format: Some(Format::D32_FLOAT), cull: CullMode::None, views: 2, ..Default::default() }).unwrap();
    let mut list = device.create_reusable_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &colour, load: Load::Clear(GREEN), store: true, resolve: None }], depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), true)) }).unwrap();
    list.draw(&both, 3, 1, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
    let recorded = list.finish().unwrap();
    for frame in 0..4 {
        if frame % 2 == 0 {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &colour, load: Load::Clear(GREEN), store: true, resolve: None }], depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), true)) }).unwrap();
            list.draw(&both, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
        } else {
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
        }
        rests();
        // One slice copied: the other stays an attachment inside that list, both rest after it.
        assert_eq!(centre(&device, &colour, 1), [0, 0, 255, 255], "frame {frame}: view 1");
        rests();
        assert_eq!(centre(&device, &colour, 0), [255, 0, 0, 255], "frame {frame}: view 0");
        rests();
        // A pass on one layer alone (a view of it), then the next frame on both again.
        let left = colour.view(&ViewDesc { slices: 0..1, ..ViewDesc::new() }).unwrap();
        clear(&device, &left, GREEN);
        rests();
        assert_eq!(centre(&device, &colour, 0), [0, 255, 0, 255], "frame {frame}: the layer's own pass");
        assert_eq!(centre(&device, &colour, 1), [0, 0, 255, 255], "frame {frame}: the other layer");
    }
    drop((both, recorded, colour, depth));
    owner.destroy(foreign);
    owner.destroy(foreign_depth);
    clean_layouts(&device);
}

/// The density map of someone else, as an OpenXR runtime hands out the one of a foveated
/// swapchain (XrSwapchainImageFoveationVulkanFB): filled by its owner, in
/// FRAGMENT_DENSITY_MAP_OPTIMAL_EXT before and after every pass that takes it.
#[test]
fn a_density_map_of_someone_else_thins_a_pass() {
    const TARGET: u32 = 512;
    const FDM: vk::ImageLayout = vk::ImageLayout::FRAGMENT_DENSITY_MAP_OPTIMAL_EXT;
    let Some(device) = vulkan() else { return };
    let Some(limits) = device.density_map_limits() else {
        let nothing = native(vk::Image::from_raw(1), NATIVE_STATE_DENSITY_MAP);
        assert!(matches!(unsafe { device.adopt_density_map(&nothing, 8, 8) }, Err(Error::Unsupported(_))));
        return;
    };
    let owner = Owner::of(&device);
    let (min, max) = (limits.min_size(TARGET, TARGET), limits.max_size(TARGET, TARGET));
    let (w, h) = (16.clamp(min.0, max.0), 16.clamp(min.1, max.1));
    println!("{limits:?}: a {w} x {h} map, {}", device.debug_render_path());
    // The runtime's map: every texel at `density`.
    let map_of = |density: f32| {
        let d = &owner.device;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8_UNORM)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::FRAGMENT_DENSITY_MAP_EXT | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        unsafe {
            let image = d.create_image(&info, None).unwrap();
            let req = d.get_image_memory_requirements(image);
            let props = owner.instance.get_physical_device_memory_properties(owner.physical);
            let ty = (0..props.memory_type_count)
                .find(|i| req.memory_type_bits & (1 << i) != 0 && props.memory_types[*i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .unwrap();
            let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
            d.bind_image_memory(image, memory, 0).unwrap();
            let colour = vk::ImageAspectFlags::COLOR;
            owner.run(|cmd| {
                owner.barrier(cmd, image, colour, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                let range = vk::ImageSubresourceRange::default().aspect_mask(colour).level_count(1).layer_count(1);
                d.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [density, density, 0.0, 0.0] }, &[range]);
                owner.barrier(cmd, image, colour, vk::ImageLayout::TRANSFER_DST_OPTIMAL, FDM);
            });
            (image, memory)
        }
    };
    let (vs, ps) = (shaders::wgsl(WGSL, "vs"), shaders::wgsl(WGSL, "blue"));
    let format = Format::R8G8B8A8_UNORM;
    let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[format], density_map: true, cull: CullMode::None, ..Default::default() }).unwrap();
    let target = device.create_texture(TextureDesc::d2(TARGET, TARGET, format).with_subsampled(!limits.plain_targets)).unwrap();
    let statistics = device.capabilities().pipeline_statistics.then(|| device.create_queries(QueryKind::PipelineStatistics, 1).unwrap());
    let readback = device.create_buffer(BufferDesc { size: PipelineStatistics::SIZE, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let mut counts = Vec::new();
    for density in [1.0, 0.25] {
        let foreign = map_of(density);
        let map = unsafe { device.adopt_density_map(&native(foreign.0, NATIVE_STATE_DENSITY_MAP), w, h) }.unwrap();
        // Two frames with the same map: it is where it was after the first.
        for _ in 0..2 {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear(RED), store: true, resolve: None }], depth: None }).unwrap();
            list.set_density_map(&map).unwrap();
            if let Some(q) = &statistics {
                list.begin_query(q, 0).unwrap();
            }
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            if let Some(q) = &statistics {
                list.end_query(q, 0).unwrap();
            }
            list.end_render().unwrap();
            if let Some(q) = &statistics {
                list.resolve_queries(q, 0..1, &readback, 0).unwrap();
            }
            device.submit(list).unwrap().wait().unwrap();
            owner.expect(foreign.0, vk::Format::R8G8_UNORM, FDM);
        }
        if limits.plain_targets {
            let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            target.copy_to(&rb, &CopyRegion::default()).unwrap();
            let all = rb.readback2d(target.row_pitch(), TARGET, TARGET, 4).unwrap();
            assert!(all.chunks_exact(4).all(|p| p == [0, 0, 255, 255]), "density {density}: the triangle covers the target");
        }
        counts.push(statistics.as_ref().map(|_| PipelineStatistics::from_bytes(&readback.readback(0, 0).unwrap()).unwrap().pixel_invocations));
        // The owner's to write and read.
        assert!(matches!(device.upload_densities(&map, &vec![[1.0, 1.0]; (w * h) as usize]), Err(Error::Value(_))));
        let rb = device.create_buffer(BufferDesc { size: map.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        assert!(matches!(map.copy_to(&rb, &CopyRegion::default()), Err(Error::Value(_))));
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.copy(&map, &rb, &CopyRegion::default()), Err(Error::Value(_))));
        drop(list);
        // Each state has its own call.
        assert!(matches!(unsafe { device.adopt_density_map(&native(foreign.0, NATIVE_STATE_COMMON), w, h) }, Err(Error::Value(_))));
        assert!(matches!(unsafe { device.adopt_density_map(&native(vk::Image::null(), NATIVE_STATE_DENSITY_MAP), w, h) }, Err(Error::Value(_))));
        assert!(matches!(unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_DENSITY_MAP), TextureDesc::d2(w, h, DENSITY_MAP_FORMAT)) }, Err(Error::Value(_))));
        drop(map);
        device.wait_idle().unwrap();
        owner.destroy(foreign);
    }
    println!("pixel shader invocations at full and at quarter density: {counts:?}");
    if let [Some(full), Some(coarse)] = counts[..] {
        assert!(coarse < full, "{counts:?}");
    }
    clean_layouts(&device);
    clean(&device);
}

#[test]
fn the_state_must_fit_the_image() {
    let Some(device) = vulkan() else { return };
    let owner = Owner::of(&device);
    let foreign = owner.image(vk::Format::R8G8B8A8_UNORM, colour_usage(), 1, COLOR);
    let desc = TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM);
    assert!(matches!(unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_DEPTH_WRITE), desc) }, Err(Error::Value(_))));
    assert!(matches!(unsafe { device.adopt_texture(&native(vk::Image::null(), NATIVE_STATE_RENDER_TARGET), desc) }, Err(Error::Value(_))));
    // Without its memory only as someone else's render target: a COMMON texture is another
    // copy's, exported with its memory.
    assert!(matches!(unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_COMMON), desc) }, Err(Error::Value(_))));
    // Depth and stencil would share one layout while their states are tracked apart.
    let stencil = TextureDesc::d2(SIZE, SIZE, Format::D24_UNORM_S8_UINT);
    assert!(matches!(unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_DEPTH_WRITE), stencil) }, Err(Error::Unsupported(_))));
    // With its memory too, as an owner that has it may give it.
    let with_memory = NativeResource { version: NATIVE_VERSION, handles: [foreign.0.as_raw(), foreign.1.as_raw()], offset: 0, state: NATIVE_STATE_RENDER_TARGET };
    let t = unsafe { device.adopt_texture(&with_memory, desc) }.unwrap();
    clear(&device, &t, RED);
    owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
    drop(t);
    owner.destroy(foreign);
    clean_layouts(&device);
}

/// A Vulkan instance and device made here with `ash`, as an OpenXR runtime makes them under
/// XR_KHR_vulkan_enable2 (`xrCreateVulkanInstanceKHR`, `xrCreateVulkanDeviceKHR`): compushady
/// gets them in a `NativeDevice` filled by hand. With the validation layer and a messenger of
/// its own under `COMPUSHADY_TEST_DEBUG=1` (an adopted device reports nothing itself).
struct Runtime {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    device: ash::Device,
    native: NativeDevice,
    reports: *mut std::sync::Mutex<Vec<String>>,
}

unsafe extern "system" fn report(severity: vk::DebugUtilsMessageSeverityFlagsEXT, _: vk::DebugUtilsMessageTypeFlagsEXT, data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, user: *mut std::ffi::c_void) -> vk::Bool32 {
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        let message = unsafe { (*data).message_as_c_str() }.map_or_else(String::new, |m| m.to_string_lossy().into_owned());
        unsafe { &*(user as *const std::sync::Mutex<Vec<String>>) }.lock().unwrap().push(message);
    }
    vk::FALSE
}

impl Runtime {
    /// `xr`: with what a stereo renderer wants (timeline semaphores, dynamic rendering,
    /// multiview), declared in `features`; else a device with nothing optional, `features` 0.
    fn new(xr: bool) -> Option<Runtime> {
        let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
        unsafe {
            let entry = ash::Entry::load().ok()?;
            let layers = entry.enumerate_instance_layer_properties().ok()?;
            let validation = c"VK_LAYER_KHRONOS_validation";
            let debug = debug && layers.iter().any(|l| l.layer_name_as_c_str() == Ok(validation));
            let (layer_names, extension_names) = if debug { (vec![validation.as_ptr()], vec![ash::ext::debug_utils::NAME.as_ptr()]) } else { (vec![], vec![]) };
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layer_names).enabled_extension_names(&extension_names), None).ok()?;
            let reports = Box::into_raw(Box::new(std::sync::Mutex::new(Vec::new())));
            let debug = debug.then(|| {
                let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                    .pfn_user_callback(Some(report))
                    .user_data(reports.cast());
                let messenger = loader.create_debug_utils_messenger(&info, None).unwrap();
                (loader, messenger)
            });
            // The first discrete GPU, else the first device; its first family with graphics
            // and compute.
            let physicals = instance.enumerate_physical_devices().unwrap();
            let discrete = |p: &&vk::PhysicalDevice| instance.get_physical_device_properties(**p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let physical = *physicals.iter().find(discrete).or(physicals.first())?;
            let families = instance.get_physical_device_queue_family_properties(physical);
            let family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))? as u32;
            let api = instance.get_physical_device_properties(physical).api_version;
            let available = instance.enumerate_device_extension_properties(physical).unwrap();
            let xr = xr && vk::api_version_minor(api) >= 2 && available.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::dynamic_rendering::NAME));
            let core = instance.get_physical_device_features(physical);
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
            let mut rendering = vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
            let mut multiview = vk::PhysicalDeviceMultiviewFeatures::default().multiview(true);
            let extensions = if xr { vec![ash::khr::dynamic_rendering::NAME.as_ptr()] } else { vec![] };
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).enabled_features(&core);
            if xr {
                info = info.push_next(&mut timeline).push_next(&mut rendering).push_next(&mut multiview);
            }
            let device = instance.create_device(physical, &info, None).unwrap();
            let native = NativeDevice {
                version: NATIVE_VERSION,
                backend: NATIVE_BACKEND_VULKAN,
                handles: [instance.handle().as_raw(), physical.as_raw(), device.handle().as_raw(), entry.static_fn().get_instance_proc_addr as usize as u64, family as u64, u64::MAX, u64::MAX, u64::MAX],
                features: if xr { NATIVE_VULKAN_TIMELINE_SEMAPHORE | NATIVE_VULKAN_DYNAMIC_RENDERING | NATIVE_VULKAN_MULTIVIEW } else { 0 },
                // The runtime has no lock: compushady makes one.
                queue_lock: NativeLock { ctx: std::ptr::null(), lock: None, unlock: None },
            };
            Some(Runtime { _entry: entry, instance, debug, device, native, reports })
        }
    }

    /// Destroy the device and the instance (everything compushady made of them is gone), then
    /// fail on what the validation layer reported, leaks at `vkDestroyDevice` included.
    fn end(self) {
        unsafe {
            self.device.destroy_device(None);
            if let Some((loader, messenger)) = &self.debug {
                loader.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
            let reports = Box::from_raw(self.reports).into_inner().unwrap();
            assert!(reports.is_empty(), "validation reports:\n{reports:#?}");
        }
    }
}

/// A frame on a device of someone else's: a pass into a texture of compushady's own, a compute
/// dispatch, and passes into an image the owner made, where it rests.
fn a_frame_on(device: &Device) {
    let owner = Owner::of(device);
    let desc = TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM);
    let own = device.create_texture(desc).unwrap();
    clear(device, &own, RED);
    assert_eq!(centre(device, &own, 0), [255, 0, 0, 255]);
    let foreign = owner.image(vk::Format::R8G8B8A8_UNORM, colour_usage(), 1, COLOR);
    let eye = unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_RENDER_TARGET), desc) }.unwrap();
    let (vs, copy) = (shaders::wgsl(WGSL, "vs"), shaders::wgsl(WGSL, "copy"));
    let sample = device.create_rasterizer(&vs, &copy, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], srv: &[&own], cull: CullMode::None, ..Default::default() }).unwrap();
    for colour in [GREEN, RED] {
        clear(device, &own, colour);
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &eye, load: Load::DontCare, store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&sample, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
        assert_eq!(centre(device, &eye, 0), colour.map(|c| (c * 255.0) as u8));
        owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
    }
    let out = device.create_buffer(BufferDesc { size: 64, stride: 4, ..Default::default() }).unwrap();
    let fill = shaders::wgsl("@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] = id.x * 3u; }", "main");
    let compute = device.create_compute(&fill, ComputeDesc { uav: &[&out], ..Default::default() }).unwrap();
    compute.dispatch(16, 1, 1, &[]).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    assert_eq!(rb.readback(4, 60).unwrap(), 45u32.to_le_bytes());
    drop((sample, compute, eye));
    device.wait_idle().unwrap();
    owner.destroy(foreign);
}

/// A device with nothing optional, `features` 0: render pass objects, synchronous submissions.
#[test]
fn a_plain_device_of_someone_else_is_adopted() {
    let Some(runtime) = Runtime::new(false) else { return };
    let device = unsafe { Device::adopt_native(&runtime.native) }.unwrap();
    assert_eq!((device.backend(), device.debug_render_path(), device.capabilities().max_views), (BackendKind::Vulkan, "render-pass", 0));
    // The lock compushady made is the one it exports, for the owner's own queue calls.
    assert!(device.export_native().unwrap().queue_lock.lock.is_some());
    a_frame_on(&device);
    drop(device);
    runtime.end();
}

/// A device with what a stereo renderer wants, declared with the public feature bits: both eyes
/// in one multiview draw into the owner's two-layer image.
#[test]
fn a_stereo_device_of_someone_else_is_adopted() {
    let Some(runtime) = Runtime::new(true) else { return };
    if runtime.native.features == 0 {
        return runtime.end();
    }
    let device = unsafe { Device::adopt_native(&runtime.native) }.unwrap();
    assert_eq!(device.debug_render_path(), "dynamic-rendering");
    assert!(device.capabilities().max_views >= 2);
    a_frame_on(&device);
    let owner = Owner::of(&device);
    let foreign = owner.image(vk::Format::R8G8B8A8_UNORM, colour_usage(), 2, COLOR);
    let eyes = unsafe { device.adopt_texture(&native(foreign.0, NATIVE_STATE_RENDER_TARGET), TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM).with_slices(2)) }.unwrap();
    let (vs, ps) = (shaders::wgsl(WGSL, "vs_eyes"), shaders::wgsl(WGSL, "eyes"));
    let both = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], cull: CullMode::None, views: 2, ..Default::default() }).unwrap();
    for _ in 0..2 {
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &eyes, load: Load::Clear(GREEN), store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&both, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        // Not waited for: the fence, then the owner's next use of the queue under the lock.
        let fence = device.submit(list).unwrap();
        owner.expect(foreign.0, vk::Format::R8G8B8A8_UNORM, COLOR);
        fence.wait().unwrap();
        assert_eq!(centre(&device, &eyes, 0), [255, 0, 0, 255]);
        assert_eq!(centre(&device, &eyes, 1), [0, 0, 255, 255]);
    }
    drop((both, eyes));
    device.wait_idle().unwrap();
    owner.destroy(foreign);
    drop((owner, device));
    runtime.end();
}

/// A struct filled by hand is still checked.
#[test]
fn a_native_device_must_be_whole() {
    let Some(runtime) = Runtime::new(false) else { return };
    let mut native = runtime.native;
    native.handles[2] = 0;
    assert!(matches!(unsafe { Device::adopt_native(&native) }, Err(Error::Value(_))));
    let mut native = runtime.native;
    native.handles[4] = u64::MAX;
    assert!(matches!(unsafe { Device::adopt_native(&native) }, Err(Error::Value(_))));
    // Half a lock is no lock.
    unsafe extern "C" fn nothing(_: *const std::ffi::c_void) {}
    let mut native = runtime.native;
    native.queue_lock.lock = Some(nothing);
    assert!(matches!(unsafe { Device::adopt_native(&native) }, Err(Error::Value(_))));
    runtime.end();
}
