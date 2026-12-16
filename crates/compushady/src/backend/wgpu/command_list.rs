//! Command lists on wgpu: one `CommandEncoder` per list, each operation a render pass or a copy
//! on it, each run of consecutive dispatches one compute pass, and each compushady render pass
//! (`BeginRender` to `EndRender`) one wgpu render pass (spec §6). No barriers: wgpu tracks
//! hazards itself, within the encoder, between the dispatches of a compute pass (each is a usage
//! scope of its own) and across submissions.
//!
//! One compute pass per run matters: wgpu-core encodes every pass as its own hal command buffers
//! (the pass and a pre-pass for its barriers) when the encoder finishes, so a pass per dispatch
//! makes a long list slower than one-shot calls.

use std::any::Any;
use std::sync::Arc;

use super::{Gpu, Kind, WgpuBindingVersion, WgpuCompute, WgpuRasterizer, as_wgpu};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, GroupCmd, Op, RecordedBindings, RenderPassImpl, ResourceImpl};
use crate::render_pass::{IndexFormat, Load};
use crate::{Error, Result};

pub(crate) struct WgpuCommandList {
    gpu: Arc<Gpu>,
    /// The open render pass (`BeginRender` to `EndRender`). It locks `encoder` until dropped,
    /// and is declared before it so an unsubmitted list drops it first.
    render: Option<wgpu::RenderPass<'static>>,
    /// The index format of the open render pass's index buffer.
    index_format: Option<wgpu::IndexFormat>,
    /// The compute pass of the current run of dispatches. It locks `encoder` until dropped, and
    /// is declared before it so an unsubmitted list drops it first.
    pass: Option<wgpu::ComputePass<'static>>,
    encoder: wgpu::CommandEncoder,
}

impl WgpuCommandList {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("compushady command list") });
        Self { gpu, render: None, index_format: None, pass: None, encoder }
    }

    /// The open compute pass, begun if the last operation was not a dispatch. Refused while a
    /// render pass is open (the core refuses dispatches in a pass first).
    fn pass(&mut self) -> Result<&mut wgpu::ComputePass<'static>> {
        if self.render.is_some() {
            return Err(Error::Value("this operation cannot run inside a render pass".into()));
        }
        let encoder = &mut self.encoder;
        Ok(self.pass.get_or_insert_with(|| encoder.begin_compute_pass(&Default::default()).forget_lifetime()))
    }

    /// The encoder for a render pass or a copy: the compute pass (if any) ends first. Refused
    /// while a render pass is open (the core refuses such operations in a pass first).
    fn encoder(&mut self) -> Result<&mut wgpu::CommandEncoder> {
        if self.render.is_some() {
            return Err(Error::Value("this operation cannot run inside a render pass".into()));
        }
        self.pass = None;
        Ok(&mut self.encoder)
    }

    /// The open render pass.
    fn render(&mut self) -> Result<&mut wgpu::RenderPass<'static>> {
        self.render.as_mut().ok_or_else(|| Error::Value("no open render pass".into()))
    }

    /// Open a wgpu render pass over the pass's targets, with the whole-target viewport and
    /// scissor and a zero blend constant.
    fn begin_render(&mut self, pass: &RenderPassImpl<'_>) -> Result<()> {
        if self.render.is_some() {
            return Err(Error::Value("a render pass is already open".into()));
        }
        // A texture's first level, or a mip view's level, as a one-level view; the view's first
        // slice of an array target (one-shot draws only: the core refuses arrays in a user's pass).
        // The render pass keeps its views alive itself.
        let views = pass.views;
        let view = |r: &Arc<dyn ResourceImpl>| -> Result<wgpu::TextureView> {
            let w = as_wgpu(r.as_ref())?;
            match &w.kind {
                // Multiview: every slice, one per view.
                Kind::Texture { texture, format, .. } if views > 1 => Ok(texture.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(*format),
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
                    base_mip_level: w.view_of.as_ref().map_or(0, |(v, _)| v.mips.start),
                    mip_level_count: Some(1),
                    base_array_layer: w.view_of.as_ref().map_or(0, |(v, _)| v.slices.start),
                    array_layer_count: Some(views),
                    ..Default::default()
                })),
                Kind::Texture { texture, format, .. } if w.info.slices() > 1 => Ok(texture.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(*format),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
                    base_mip_level: w.view_of.as_ref().map_or(0, |(v, _)| v.mips.start),
                    mip_level_count: Some(1),
                    base_array_layer: w.view_of.as_ref().map_or(0, |(v, _)| v.slices.start),
                    array_layer_count: Some(1),
                    ..Default::default()
                })),
                Kind::Texture { single, .. } => Ok(single.clone()),
                _ => Err(Error::Value("render and depth targets must be textures".into())),
            }
        };
        let colors: Vec<wgpu::TextureView> = pass.color.iter().map(|c| view(c.view)).collect::<Result<_>>()?;
        let depth = pass.depth.as_ref().map(|d| view(d.view)).transpose()?;
        let store = |s| if s { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
        let attachments: Vec<_> = pass
            .color
            .iter()
            .zip(&colors)
            .map(|(c, view)| {
                // DontCare clears to zero (spec §5).
                let load = match c.load {
                    Load::Load => wgpu::LoadOp::Load,
                    Load::Clear([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color { r: r as f64, g: g as f64, b: b as f64, a: a as f64 }),
                    Load::DontCare => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                };
                Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: store(c.store) } })
            })
            .collect();
        let depth_attachment = pass.depth.as_ref().zip(depth.as_ref()).map(|(d, view)| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: match d.load {
                    Load::Load => wgpu::LoadOp::Load,
                    Load::Clear(v) => wgpu::LoadOp::Clear(v),
                    Load::DontCare => wgpu::LoadOp::Clear(0.0),
                },
                store: store(d.store),
            }),
            // DontCare clears to zero: wgpu has no don't-care. Depth-only formats have no ops.
            stencil_ops: super::has_stencil(view).then(|| wgpu::Operations {
                load: match d.stencil {
                    Load::Load => wgpu::LoadOp::Load,
                    Load::Clear(v) => wgpu::LoadOp::Clear(v as u32),
                    Load::DontCare => wgpu::LoadOp::Clear(0),
                },
                store: wgpu::StoreOp::Store,
            }),
        });
        let enc = self.encoder()?;
        let mut render = enc
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &attachments,
                depth_stencil_attachment: depth_attachment,
                multiview_mask: if views > 1 { std::num::NonZeroU32::new((1 << views) - 1) } else { None },
                ..Default::default()
            })
            .forget_lifetime();
        render.set_viewport(0.0, 0.0, pass.width as f32, pass.height as f32, 0.0, 1.0);
        render.set_scissor_rect(0, 0, pass.width, pass.height);
        render.set_blend_constant(wgpu::Color::TRANSPARENT);
        self.render = Some(render);
        self.index_format = None;
        Ok(())
    }
}

/// The bind groups a command was recorded with (or the error building them gave).
fn version(bindings: &RecordedBindings) -> Result<&[wgpu::BindGroup]> {
    let v = bindings.downcast_ref::<WgpuBindingVersion>().ok_or_else(|| Error::Value("Expected wgpu bindings".into()))?;
    v.0.as_deref().map_err(Clone::clone)
}

fn compute(p: &dyn Any) -> Result<&WgpuCompute> {
    p.downcast_ref::<WgpuCompute>().ok_or_else(|| Error::Value("Expected a wgpu Compute pipeline".into()))
}

fn rasterizer(p: &dyn Any) -> Result<&WgpuRasterizer> {
    p.downcast_ref::<WgpuRasterizer>().ok_or_else(|| Error::Value("Expected a wgpu Rasterizer".into()))
}

/// The buffer and offset of a GPU draw count. wgpu's counted multi-draws read tightly packed
/// arguments: another stride is `Unsupported`.
fn packed_count<'a>(count: Option<(&'a dyn ResourceImpl, u64)>, stride: u32, packed: u32) -> Result<Option<(&'a wgpu::Buffer, u64)>> {
    let Some((c, o)) = count else { return Ok(None) };
    if stride != packed {
        return Err(Error::Unsupported(format!("indirect draw counts with a stride of {stride} on wgpu (its counted draws read arguments {packed} bytes apart)")));
    }
    Ok(Some((indirect(c)?, o)))
}

/// The buffer of an indirect argument resource.
fn indirect(r: &dyn ResourceImpl) -> Result<&wgpu::Buffer> {
    as_wgpu(r)?.buffer().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))
}

fn timestamps(q: &dyn crate::backend::TimestampsImpl) -> Result<&super::WgpuTimestamps> {
    q.as_any().downcast_ref::<super::WgpuTimestamps>().ok_or_else(|| Error::Value("Expected wgpu timestamps".into()))
}

impl CommandListImpl for WgpuCommandList {
    fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
        let t = timestamps(q)?;
        self.encoder()?.write_timestamp(&t.set, index);
        Ok(())
    }

    fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[crate::backend::TimestampRun], dst: &dyn ResourceImpl) -> Result<()> {
        let t = timestamps(q)?;
        let dst = as_wgpu(dst)?.buffer().ok_or_else(|| Error::Value("resolve_timestamps writes into a Buffer".into()))?.clone();
        let enc = self.encoder()?;
        for run in runs {
            let size = 8 * (run.slots.end - run.slots.start) as u64;
            if run.written {
                enc.resolve_query_set(&t.set, run.slots.clone(), &t.resolve, 0);
                enc.copy_buffer_to_buffer(&t.resolve, 0, &dst, run.offset, size);
            } else {
                enc.clear_buffer(&dst, run.offset, Some(size));
            }
        }
        Ok(())
    }

    fn debug_group(&mut self, cmd: GroupCmd<'_>) -> Result<()> {
        // In a render pass, on the pass; a marker on the open compute pass; else on the encoder
        // (ending the compute pass: a group cannot span a pass edge).
        if let Some(r) = self.render.as_mut() {
            match cmd {
                GroupCmd::Push { name, .. } => r.push_debug_group(name),
                GroupCmd::Pop { .. } => r.pop_debug_group(),
                GroupCmd::Marker { name, .. } => r.insert_debug_marker(name),
            }
            return Ok(());
        }
        if let (GroupCmd::Marker { name, .. }, Some(p)) = (&cmd, self.pass.as_mut()) {
            p.insert_debug_marker(name);
            return Ok(());
        }
        let enc = self.encoder()?;
        match cmd {
            GroupCmd::Push { name, .. } => enc.push_debug_group(name),
            GroupCmd::Pop { .. } => enc.pop_debug_group(),
            GroupCmd::Marker { name, .. } => enc.insert_debug_marker(name),
        }
        Ok(())
    }

    fn barriers(&mut self, _barriers: &[BarrierImpl<'_>]) -> Result<()> {
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        match op {
            Op::Dispatch { pipeline, bindings, groups: [x, y, z], push, offsets } => {
                let (c, groups) = (compute(pipeline.as_ref() as &dyn Any)?, version(bindings)?);
                c.record(self.pass()?, groups, offsets, push, |p| p.dispatch_workgroups(x, y, z));
            }
            Op::DispatchIndirect { pipeline, bindings, args, offset, push, offsets } => {
                let (c, groups, buffer) = (compute(pipeline.as_ref() as &dyn Any)?, version(bindings)?, indirect(args)?);
                c.record(self.pass()?, groups, offsets, push, |p| p.dispatch_workgroups_indirect(buffer, offset));
            }
            Op::Draw { pipeline, bindings, vertices, instances, first_vertex, first_instance, push, offsets } => {
                let (r, groups) = (rasterizer(pipeline.as_ref() as &dyn Any)?, version(bindings)?);
                let draw = |p: &mut wgpu::RenderPass<'_>| p.draw(first_vertex..first_vertex + vertices, first_instance..first_instance + instances);
                match self.render.as_mut() {
                    // In a pass: into the pass's targets.
                    Some(pass) => {
                        r.prepare(pass, groups, offsets, push, None);
                        draw(pass);
                    }
                    // Outside: a render pass of its own over the pipeline's baked targets.
                    None => r.record_draw(self.encoder()?, groups, offsets, push, draw),
                }
            }
            Op::DrawIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let count = packed_count(count, stride, crate::DRAW_INDIRECT_ARGS_SIZE)?;
                let (r, groups, buffer) = (rasterizer(pipeline.as_ref() as &dyn Any)?, version(bindings)?, indirect(args)?);
                let draw = |p: &mut wgpu::RenderPass<'_>| match count {
                    // The core checked `Capabilities::draw_indirect_count` (MULTI_DRAW_INDIRECT_COUNT).
                    Some((c, o)) => p.multi_draw_indirect_count(buffer, offset, c, o, draw_count),
                    None if stride == crate::DRAW_INDIRECT_ARGS_SIZE && draw_count > 1 => p.multi_draw_indirect(buffer, offset, draw_count),
                    // One drawIndirect per draw: wgpu's multi-draw reads packed arguments only
                    // (and WebGPU has none).
                    None => {
                        for i in 0..draw_count as u64 {
                            p.draw_indirect(buffer, offset + i * stride as u64);
                        }
                    }
                };
                match self.render.as_mut() {
                    Some(pass) => {
                        r.prepare(pass, groups, offsets, push, None);
                        draw(pass);
                    }
                    None => r.record_draw(self.encoder()?, groups, offsets, push, draw),
                }
            }
            Op::DrawIndexed { pipeline, bindings, indices, instances, first_index, base_vertex, first_instance, push, offsets } => {
                let (r, groups) = (rasterizer(pipeline.as_ref() as &dyn Any)?, version(bindings)?);
                let index = self.index_format;
                let pass = self.render()?;
                r.prepare(pass, groups, offsets, push, index);
                pass.draw_indexed(first_index..first_index + indices, base_vertex, first_instance..first_instance + instances);
            }
            Op::DrawIndexedIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let count = packed_count(count, stride, crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE)?;
                let (r, groups, buffer) = (rasterizer(pipeline.as_ref() as &dyn Any)?, version(bindings)?, indirect(args)?);
                let index = self.index_format;
                let pass = self.render()?;
                r.prepare(pass, groups, offsets, push, index);
                match count {
                    Some((c, o)) => pass.multi_draw_indexed_indirect_count(buffer, offset, c, o, draw_count),
                    None if stride == crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE && draw_count > 1 => pass.multi_draw_indexed_indirect(buffer, offset, draw_count),
                    // One drawIndexedIndirect per draw (see DrawIndirect).
                    None => {
                        for i in 0..draw_count as u64 {
                            pass.draw_indexed_indirect(buffer, offset + i * stride as u64);
                        }
                    }
                }
            }
            Op::BeginRender { pass } => self.begin_render(pass)?,
            Op::EndRender => {
                // Dropping the pass ends it.
                if self.render.take().is_none() {
                    return Err(Error::Value("end_render without a render pass".into()));
                }
                self.index_format = None;
            }
            // wgpu's viewport origin is top-left, like compushady's: no flip.
            Op::SetViewport(v) => self.render()?.set_viewport(v.x, v.y, v.width, v.height, v.min_depth, v.max_depth),
            Op::SetScissor(s) => self.render()?.set_scissor_rect(s.x, s.y, s.width, s.height),
            // The core refuses it: no wgpu device has `Capabilities::shading_rate`.
            Op::SetShadingRate(_) => return Err(Error::Unsupported("variable rate shading on the wgpu backend".into())),
            Op::SetVertexBuffer { .. } => return Err(Error::Unsupported("vertex buffers on the wgpu backend".into())),
            Op::SetDepthBounds(..) => return Err(Error::Unsupported("the depth bounds test on the wgpu backend".into())),
            Op::ResetQuery { .. } | Op::BeginQuery { .. } | Op::EndQuery { .. } | Op::ResolveQueries { .. } => return Err(Error::Unsupported("queries on the wgpu backend".into())),
            Op::SetBlendConstant([r, g, b, a]) => self.render()?.set_blend_constant(wgpu::Color { r: r as f64, g: g as f64, b: b as f64, a: a as f64 }),
            Op::SetIndexBuffer { buffer, offset, format } => {
                let b = as_wgpu(buffer)?.buffer().ok_or_else(|| Error::Value("index buffers must be Buffers".into()))?;
                let format = match format {
                    IndexFormat::U16 => wgpu::IndexFormat::Uint16,
                    IndexFormat::U32 => wgpu::IndexFormat::Uint32,
                };
                self.render()?.set_index_buffer(b.slice(offset..), format);
                self.index_format = Some(format);
            }
            Op::Clear { pipeline, color, depth } => rasterizer(pipeline.as_ref() as &dyn Any)?.record_clear(self.encoder()?, color, depth),
            Op::Copy { src, dst, copy } => as_wgpu(src)?.record_copy(self.encoder()?, as_wgpu(dst)?, copy)?,
            // WebGPU resolves at the end of a render pass: one that loads and stores the
            // multisampled texture, draws nothing, and has `dst` as its resolve target.
            Op::Resolve { src, dst } => {
                let (Kind::Texture { single: from, .. }, Kind::Texture { single: to, .. }) = (&as_wgpu(src)?.kind, &as_wgpu(dst)?.kind) else {
                    return Err(Error::Value("resolve takes textures".into()));
                };
                let attachment = wgpu::RenderPassColorAttachment {
                    view: from,
                    depth_slice: None,
                    resolve_target: Some(to),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                };
                drop(self.encoder()?.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(attachment)], ..Default::default() }));
            }
            Op::DispatchMesh { .. } | Op::DispatchMeshIndirect { .. } => return Err(Error::Unsupported("mesh shaders on wgpu".into())),
            Op::DispatchRays { .. } | Op::DispatchRaysIndirect { .. } | Op::BuildTlas { .. } | Op::BuildTlasFrom { .. } | Op::WriteTlasTransforms { .. } | Op::BuildBlas { .. } | Op::BuildMicromap { .. } | Op::BuildClusters { .. } | Op::BuildClusterBlas { .. } => {
                return Err(Error::Unsupported("ray tracing on wgpu".into()));
            }
            // Never issued: wgpu zero-fills new textures itself (`needs_texture_init` is false).
            Op::InitTexture { .. } => return Err(Error::Unsupported("texture initialisation in a wgpu command list".into())),
        }
        Ok(())
    }

    fn submit(self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool, _waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        // Fix-ups and full barriers need nothing: wgpu orders submissions and their accesses.
        let Self { gpu, render, pass, encoder, .. } = *self;
        drop(render);
        drop(pass);
        Gpu::submit(&gpu, encoder)
    }
}
