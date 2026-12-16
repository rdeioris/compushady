//! Render passes on Vulkan: raster state as `vk::` values, and opening and closing a pass.
//! Devices with VK_KHR_dynamic_rendering open passes on views; the others use render pass and
//! framebuffer objects from caches on [`Logical`] (`begin_fallback`).
//!
//! Every pass sets the dynamic state the pipelines declare (viewport, scissor, blend constant)
//! to its defaults when it opens. The viewport is flipped (negative height), so clip space is
//! y-up as on the other backends.

use ash::vk;

use super::{Logical, vkerr};
use crate::{BlendFactor, BlendOp, ColorWrites, CompareOp, CullMode, IndexFormat, Load, Result, Topology, Viewport};

/// One attachment of a pass: view, format, load and store ops, the clear value, and the layout
/// its image is in as a target (GENERAL, but for a target someone else owns:
/// `VulkanResource::target_layout`).
pub(crate) type Attachment = (vk::ImageView, vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::ClearValue, vk::ImageLayout);

/// The targets of a pass, all `width` x `height`.
pub(crate) struct PassTargets {
    pub color: Vec<Attachment>,
    /// Where each colour target's samples are resolved as the pass ends (view, layout, and
    /// whether the format is an integer one: sample zero, not the average); may be shorter
    /// than `color` (the rest are not resolved).
    pub resolve: Vec<Option<(vk::ImageView, vk::ImageLayout, bool)>>,
    pub depth: Option<Attachment>,
    /// Where the depth target's sample zero is resolved as the pass ends (view, layout):
    /// dynamic rendering only.
    pub depth_resolve: Option<(vk::ImageView, vk::ImageLayout)>,
    /// The stencil plane's load op when the depth target's format has one (always stored; the
    /// depth attachment's clear value carries the stencil clear).
    pub stencil: Option<vk::AttachmentLoadOp>,
    pub width: u32,
    pub height: u32,
    /// Samples per pixel of every target.
    pub samples: u32,
    /// The views of the pass (above 1: multiview over the first layers of the attachments).
    pub views: u32,
    /// The shading rate image's view and the side of its tiles (dynamic rendering only).
    pub shading_rate: Option<(vk::ImageView, u32)>,
    /// The density map's view and layout (GENERAL, or where someone else's rests).
    pub density: Option<(vk::ImageView, vk::ImageLayout)>,
}

/// Open a pass on `t` and reset the dynamic state.
pub(crate) fn begin(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets) -> Result<()> {
    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: t.width, height: t.height } };
    match &logical.dynamic_rendering {
        Some(dr) => {
            let attachment = |(view, _, load, store, clear, layout): &Attachment| {
                vk::RenderingAttachmentInfo::default().image_view(*view).image_layout(*layout).load_op(*load).store_op(*store).clear_value(*clear)
            };
            let colors: Vec<vk::RenderingAttachmentInfo> = t
                .color
                .iter()
                .enumerate()
                .map(|(i, c)| match t.resolve.get(i).copied().flatten() {
                    Some((view, layout, integer)) => {
                        // Integer formats have no average: dynamic rendering takes sample zero.
                        let mode = if integer { vk::ResolveModeFlags::SAMPLE_ZERO } else { vk::ResolveModeFlags::AVERAGE };
                        attachment(c).resolve_mode(mode).resolve_image_view(view).resolve_image_layout(layout)
                    }
                    None => attachment(c),
                })
                .collect();
            let depth = t.depth.as_ref().map(|d| match t.depth_resolve {
                Some((view, layout)) => attachment(d).resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO).resolve_image_view(view).resolve_image_layout(layout),
                None => attachment(d),
            });
            // The same view, in the same layout, with the stencil's own load op.
            let stencil = t.depth.as_ref().zip(t.stencil).map(|(d, load)| attachment(d).load_op(load).store_op(vk::AttachmentStoreOp::STORE));
            let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
            if t.views > 1 {
                info = info.view_mask((1 << t.views) - 1);
            }
            if let Some(depth) = depth.as_ref() {
                info = info.depth_attachment(depth);
            }
            if let Some(stencil) = stencil.as_ref() {
                info = info.stencil_attachment(stencil);
            }
            let mut rate = t.shading_rate.map(|(view, tile)| {
                vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .shading_rate_attachment_texel_size(vk::Extent2D { width: tile, height: tile })
            });
            if let Some(rate) = rate.as_mut() {
                info = info.push_next(rate);
            }
            let mut density = t.density.map(|(view, layout)| vk::RenderingFragmentDensityMapAttachmentInfoEXT::default().image_view(view).image_layout(layout));
            if let Some(density) = density.as_mut() {
                info = info.push_next(density);
            }
            unsafe { dr.cmd_begin_rendering(cmd, &info) };
        }
        None if t.shading_rate.is_some() => return Err(crate::Error::Unsupported("shading rate images without VK_KHR_dynamic_rendering".into())),
        None => begin_fallback(logical, cmd, t, area)?,
    }
    set_defaults(&logical.device, cmd, t.width, t.height);
    if logical.features.depth_bounds != 0 {
        unsafe { logical.device.cmd_set_depth_bounds(cmd, 0.0, 1.0) };
    }
    // Every graphics pipeline has the rate as dynamic state: 1x1, or the image's rate.
    set_shading_rate(logical, cmd, crate::ShadingRate::R1x1, t.shading_rate.is_some());
    Ok(())
}

/// A pass's attachments as a render pass sees them: format, load and store op of each colour
/// target, then of the depth target, then its stencil load and store ops (`DONT_CARE` for
/// depth-only formats). Each with the layout it is in from start to end.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct RenderPassKey {
    pub color: Vec<(vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::ImageLayout)>,
    pub depth: Option<(vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::ImageLayout)>,
    /// Samples per pixel of every attachment.
    pub samples: u32,
    /// The layout of each colour target's resolve attachment (one sample, the target's
    /// format), attached after the depth target in the order of the colour targets.
    pub resolve: Vec<Option<vk::ImageLayout>>,
    /// A density map (R8G8_UNORM, in this layout) is attached last.
    pub density: Option<vk::ImageLayout>,
    /// The views of the subpass (above 1: multiview over the attachments' first layers).
    pub views: u32,
}

/// A framebuffer: its render pass, the views it attaches (colour targets, then depth) and size.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct FramebufferKey {
    pub render_pass: vk::RenderPass,
    pub views: Vec<vk::ImageView>,
    pub width: u32,
    pub height: u32,
}

impl Logical {
    /// The render pass of `key` (cached): one subpass, every attachment in its layout (GENERAL,
    /// but for a target someone else owns) from start to end, no subpass dependencies (the
    /// tracker's barriers come before the pass).
    pub(crate) fn render_pass_for(&self, key: &RenderPassKey) -> Result<vk::RenderPass> {
        let mut cache = self.render_passes.lock().unwrap();
        if let Some(p) = cache.get(key) {
            return Ok(*p);
        }
        let attachment = |format, load, store, stencil_load, stencil_store, layout| {
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::from_raw(key.samples.max(1)))
                .load_op(load)
                .store_op(store)
                .stencil_load_op(stencil_load)
                .stencil_store_op(stencil_store)
                .initial_layout(layout)
                .final_layout(layout)
        };
        let (dont_load, dont_store) = (vk::AttachmentLoadOp::DONT_CARE, vk::AttachmentStoreOp::DONT_CARE);
        let resolves = key.color.iter().zip(&key.resolve).filter_map(|(c, r)| {
            r.map(|layout| attachment(c.0, dont_load, vk::AttachmentStoreOp::STORE, dont_load, dont_store, layout).samples(vk::SampleCountFlags::TYPE_1))
        });
        // Loaded, never stored (what the extension asks of its attachment).
        let density = key.density.map(|layout| attachment(vk::Format::R8G8_UNORM, vk::AttachmentLoadOp::LOAD, dont_store, dont_load, dont_store, layout).samples(vk::SampleCountFlags::TYPE_1));
        let attachments: Vec<vk::AttachmentDescription> = key
            .color
            .iter()
            .map(|&(f, l, s, layout)| attachment(f, l, s, dont_load, dont_store, layout))
            .chain(key.depth.iter().map(|&(f, l, s, sl, ss, layout)| attachment(f, l, s, sl, ss, layout)))
            .chain(resolves)
            .chain(density)
            .collect();
        let color_refs: Vec<vk::AttachmentReference> = key.color.iter().enumerate().map(|(i, c)| vk::AttachmentReference { attachment: i as u32, layout: c.3 }).collect();
        let depth_ref = vk::AttachmentReference { attachment: key.color.len() as u32, layout: key.depth.map_or(vk::ImageLayout::GENERAL, |d| d.5) };
        let mut next = (key.color.len() + usize::from(key.depth.is_some())) as u32;
        let resolve_refs: Vec<vk::AttachmentReference> = key
            .resolve
            .iter()
            .map(|r| match r {
                Some(layout) => {
                    next += 1;
                    vk::AttachmentReference { attachment: next - 1, layout: *layout }
                }
                None => vk::AttachmentReference { attachment: vk::ATTACHMENT_UNUSED, layout: vk::ImageLayout::UNDEFINED },
            })
            .collect();
        let mut subpass = vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&color_refs);
        if key.resolve.iter().any(Option::is_some) {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        if key.depth.is_some() {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        let subpasses = [subpass];
        let mut info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        let mut density_info = vk::RenderPassFragmentDensityMapCreateInfoEXT::default()
            .fragment_density_map_attachment(vk::AttachmentReference { attachment: attachments.len() as u32 - 1, layout: key.density.unwrap_or(vk::ImageLayout::GENERAL) });
        if key.density.is_some() {
            info = info.push_next(&mut density_info);
        }
        // The views may be rendered together: they are the eyes of a headset or the like.
        let view_masks = [(1u32 << key.views.max(1)) - 1];
        let mut multiview_info = vk::RenderPassMultiviewCreateInfo::default().view_masks(&view_masks).correlation_masks(&view_masks);
        if key.views > 1 {
            info = info.push_next(&mut multiview_info);
        }
        let p = unsafe { self.device.create_render_pass(&info, None) }.map_err(vkerr)?;
        cache.insert(key.clone(), p);
        Ok(p)
    }

    /// For pipeline creation: a render pass of these formats that loads and stores (render
    /// passes that differ only in load and store ops are compatible, so the pipeline draws in
    /// every pass on these formats).
    pub(crate) fn compatible_render_pass(&self, colors: &[vk::Format], depth: Option<vk::Format>, samples: u32, density: bool, views: u32) -> Result<vk::RenderPass> {
        // Layouts are no part of compatibility.
        let general = vk::ImageLayout::GENERAL;
        let ops = |f: vk::Format| (f, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE, general);
        let depth = depth.map(|f| {
            let (sl, ss) = if has_stencil(f) { (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE) } else { (vk::AttachmentLoadOp::DONT_CARE, vk::AttachmentStoreOp::DONT_CARE) };
            (f, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE, sl, ss, general)
        });
        // A one-subpass render pass is compatible with one that adds resolve attachments.
        self.render_pass_for(&RenderPassKey { color: colors.iter().copied().map(ops).collect(), depth, samples, resolve: Vec::new(), density: density.then_some(general), views })
    }

    /// The framebuffer of `key` (cached), one layer (the views of a multiview pass are not
    /// framebuffer layers: its view mask picks the attachments').
    pub(crate) fn framebuffer_for(&self, key: &FramebufferKey) -> Result<vk::Framebuffer> {
        let mut cache = self.framebuffers.lock().unwrap();
        if let Some(f) = cache.get(key) {
            return Ok(*f);
        }
        let info = vk::FramebufferCreateInfo::default().render_pass(key.render_pass).attachments(&key.views).width(key.width).height(key.height).layers(1);
        let f = unsafe { self.device.create_framebuffer(&info, None) }.map_err(vkerr)?;
        cache.insert(key.clone(), f);
        Ok(f)
    }

    /// Destroy every cached framebuffer that attaches `view`, which is about to be destroyed.
    /// Views are destroyed only once no submitted work uses them (lists keep their targets
    /// alive until their fence), so neither are these framebuffers in use.
    pub(crate) fn forget_view(&self, view: vk::ImageView) {
        self.framebuffers.lock().unwrap().retain(|key, f| {
            let keep = !key.views.contains(&view);
            if !keep {
                unsafe { self.device.destroy_framebuffer(*f, None) };
            }
            keep
        });
    }
}

/// Open a pass without dynamic rendering: a cached render pass of the targets' formats and
/// ops, and a cached framebuffer of their views.
pub(crate) fn begin_fallback(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets, area: vk::Rect2D) -> Result<()> {
    let key = RenderPassKey {
        color: t.color.iter().map(|(_, f, l, s, _, layout)| (*f, *l, *s, *layout)).collect(),
        depth: t.depth.map(|(_, f, l, s, _, layout)| match t.stencil {
            Some(sl) => (f, l, s, sl, vk::AttachmentStoreOp::STORE, layout),
            None => (f, l, s, vk::AttachmentLoadOp::DONT_CARE, vk::AttachmentStoreOp::DONT_CARE, layout),
        }),
        samples: t.samples,
        resolve: t.resolve.iter().map(|r| r.map(|(_, layout, _)| layout)).collect(),
        density: t.density.map(|d| d.1),
        views: t.views.max(1),
    };
    let render_pass = logical.render_pass_for(&key)?;
    if t.depth_resolve.is_some() {
        return Err(crate::Error::Unsupported("a depth target's resolve without VK_KHR_dynamic_rendering".into()));
    }
    if t.resolve.iter().flatten().any(|r| r.2) {
        return Err(crate::Error::Unsupported("an integer target's resolve without VK_KHR_dynamic_rendering".into()));
    }
    let views: Vec<vk::ImageView> = t.color.iter().map(|c| c.0).chain(t.depth.map(|d| d.0)).chain(t.resolve.iter().flatten().map(|r| r.0)).chain(t.density.map(|d| d.0)).collect();
    let framebuffer = logical.framebuffer_for(&FramebufferKey { render_pass, views, width: t.width, height: t.height })?;
    let clears: Vec<vk::ClearValue> = t.color.iter().map(|c| c.4).chain(t.depth.map(|d| d.4)).collect();
    let info = vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffer).render_area(area).clear_values(&clears);
    unsafe { logical.device.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE) };
    Ok(())
}

/// Close the pass `begin` opened.
pub(crate) fn end(logical: &Logical, cmd: vk::CommandBuffer) {
    match &logical.dynamic_rendering {
        Some(dr) => unsafe { dr.cmd_end_rendering(cmd) },
        None => unsafe { logical.device.cmd_end_render_pass(cmd) },
    }
}

/// The default dynamic state of a `width` x `height` pass: the whole target as viewport and
/// scissor, a zero blend constant.
pub(crate) fn set_defaults(d: &ash::Device, cmd: vk::CommandBuffer, width: u32, height: u32) {
    set_viewport(d, cmd, &Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 });
    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } };
    unsafe {
        d.cmd_set_scissor(cmd, 0, &[area]);
        d.cmd_set_blend_constants(cmd, &[0.0; 4]);
    }
}

/// The rate of the following draws: `rate`, or with `image` the rate of the pass's shading
/// rate attachment (REPLACE; without an attachment its rate counts as 1x1, so KEEP). Rates set
/// per primitive by a shader are never used. Nothing on a device without variable rate shading.
pub(crate) fn set_shading_rate(logical: &Logical, cmd: vk::CommandBuffer, rate: crate::ShadingRate, image: bool) {
    if let Some((loader, _)) = &logical.shading_rate {
        let (width, height) = rate.size();
        let keep = vk::FragmentShadingRateCombinerOpKHR::KEEP;
        let ops = [keep, if image { vk::FragmentShadingRateCombinerOpKHR::REPLACE } else { keep }];
        unsafe { (loader.fp().cmd_set_fragment_shading_rate_khr)(cmd, &vk::Extent2D { width, height }, &ops) };
    }
}

/// Flipped (negative height), so clip space matches the other backends.
pub(crate) fn set_viewport(d: &ash::Device, cmd: vk::CommandBuffer, v: &Viewport) {
    let vp = vk::Viewport { x: v.x, y: v.y + v.height, width: v.width, height: -v.height, min_depth: v.min_depth, max_depth: v.max_depth };
    unsafe { d.cmd_set_viewport(cmd, 0, &[vp]) };
}

pub(crate) fn blend_factor(f: BlendFactor) -> vk::BlendFactor {
    match f {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::Src => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrc => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::Dst => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDst => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcAlphaSaturated => vk::BlendFactor::SRC_ALPHA_SATURATE,
        BlendFactor::Constant => vk::BlendFactor::CONSTANT_COLOR,
        BlendFactor::OneMinusConstant => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::Src1 => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::OneMinusSrc1 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        BlendFactor::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
    }
}

pub(crate) fn blend_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

/// The bits are the same: R = 1, G = 2, B = 4, A = 8.
pub(crate) fn color_writes(m: ColorWrites) -> vk::ColorComponentFlags {
    vk::ColorComponentFlags::from_raw(m.0 as u32)
}

pub(crate) fn compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

pub(crate) fn cull_mode(c: CullMode) -> vk::CullModeFlags {
    match c {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

pub(crate) fn topology(t: Topology) -> vk::PrimitiveTopology {
    match t {
        Topology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
        Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
    }
}

/// A colour clear value for a target of `format`. Integer formats take the value converted
/// (saturating, as D3D12 converts): Vulkan reads the union as `uint32`/`int32` for them, where
/// a float's bits would land.
pub(crate) fn clear_color(format: vk::Format, c: [f32; 4]) -> vk::ClearColorValue {
    match format {
        vk::Format::R8_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32 => vk::ClearColorValue { uint32: c.map(|v| v as u32) },
        vk::Format::R8_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R32G32B32A32_SINT => vk::ClearColorValue { int32: c.map(|v| v as i32) },
        _ => vk::ClearColorValue { float32: c },
    }
}

/// Load op and clear value of a colour target of `format`.
pub(crate) fn color_load(l: Load<[f32; 4]>, format: vk::Format) -> (vk::AttachmentLoadOp, vk::ClearValue) {
    match l {
        Load::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
        Load::Clear(c) => (vk::AttachmentLoadOp::CLEAR, vk::ClearValue { color: clear_color(format, c) }),
        Load::DontCare => (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default()),
    }
}

/// Whether a depth format has a stencil plane.
pub(crate) fn has_stencil(format: vk::Format) -> bool {
    super::resource::aspect(format).contains(vk::ImageAspectFlags::STENCIL)
}

fn load_op<T>(l: &Load<T>) -> vk::AttachmentLoadOp {
    match l {
        Load::Load => vk::AttachmentLoadOp::LOAD,
        Load::Clear(_) => vk::AttachmentLoadOp::CLEAR,
        Load::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

/// Load ops of a depth target of `format` and of its stencil plane (`None` for depth-only
/// formats, whose stencil load the core has checked is `DontCare`), and the clear value both
/// read: one `ClearDepthStencilValue`.
pub(crate) fn depth_load(l: Load<f32>, stencil: Load<u8>, format: vk::Format) -> (vk::AttachmentLoadOp, Option<vk::AttachmentLoadOp>, vk::ClearValue) {
    let depth = if let Load::Clear(d) = l { d } else { 0.0 };
    let s = if let Load::Clear(s) = stencil { s as u32 } else { 0 };
    let clear = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil: s } };
    (load_op(&l), has_stencil(format).then(|| load_op(&stencil)), clear)
}

pub(crate) fn store_op(store: bool) -> vk::AttachmentStoreOp {
    if store { vk::AttachmentStoreOp::STORE } else { vk::AttachmentStoreOp::DONT_CARE }
}

pub(crate) fn index_type(f: IndexFormat) -> vk::IndexType {
    match f {
        IndexFormat::U16 => vk::IndexType::UINT16,
        IndexFormat::U32 => vk::IndexType::UINT32,
    }
}
