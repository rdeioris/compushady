//! Render passes on Vulkan: raster state as `vk::` values, and opening and closing a pass
//! (VK_KHR_dynamic_rendering; devices without it get the render pass path in a later change).
//!
//! Every pass sets the dynamic state the pipelines declare (viewport, scissor, blend constant)
//! to its defaults when it opens. The viewport is flipped (negative height), so clip space is
//! y-up as on the other backends.

use ash::vk;

use super::Logical;
use crate::{BlendFactor, BlendOp, ColorWrites, CompareOp, CullMode, Error, IndexFormat, Load, Result, Topology, Viewport};

/// One attachment of a pass: view, format, load and store ops, and the clear value.
pub(crate) type Attachment = (vk::ImageView, vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::ClearValue);

/// The targets of a pass, all `width` x `height`.
pub(crate) struct PassTargets {
    pub color: Vec<Attachment>,
    pub depth: Option<Attachment>,
    pub width: u32,
    pub height: u32,
}

/// Open a pass on `t` and reset the dynamic state.
pub(crate) fn begin(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets) -> Result<()> {
    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: t.width, height: t.height } };
    match &logical.dynamic_rendering {
        Some(dr) => {
            let attachment = |(view, _, load, store, clear): &Attachment| {
                vk::RenderingAttachmentInfo::default().image_view(*view).image_layout(vk::ImageLayout::GENERAL).load_op(*load).store_op(*store).clear_value(*clear)
            };
            let colors: Vec<vk::RenderingAttachmentInfo> = t.color.iter().map(attachment).collect();
            let depth = t.depth.as_ref().map(attachment);
            let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
            if let Some(depth) = depth.as_ref() {
                info = info.depth_attachment(depth);
            }
            unsafe { dr.cmd_begin_rendering(cmd, &info) };
        }
        None => begin_fallback(logical, cmd, t, area)?,
    }
    set_defaults(&logical.device, cmd, t.width, t.height);
    Ok(())
}

/// Passes without dynamic rendering (a cache of render passes and framebuffers) come next.
fn begin_fallback(_logical: &Logical, _cmd: vk::CommandBuffer, _t: &PassTargets, _area: vk::Rect2D) -> Result<()> {
    Err(Error::Unsupported("render passes on vulkan devices without VK_KHR_dynamic_rendering (yet)".into()))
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

/// Load op and clear value of a colour target.
pub(crate) fn color_load(l: Load<[f32; 4]>) -> (vk::AttachmentLoadOp, vk::ClearValue) {
    match l {
        Load::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
        Load::Clear(c) => (vk::AttachmentLoadOp::CLEAR, vk::ClearValue { color: vk::ClearColorValue { float32: c } }),
        Load::DontCare => (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default()),
    }
}

/// Load op and clear value of a depth target.
pub(crate) fn depth_load(l: Load<f32>) -> (vk::AttachmentLoadOp, vk::ClearValue) {
    match l {
        Load::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
        Load::Clear(depth) => (vk::AttachmentLoadOp::CLEAR, vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 } }),
        Load::DontCare => (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default()),
    }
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
