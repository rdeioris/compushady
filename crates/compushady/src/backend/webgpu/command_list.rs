//! Command lists on WebGPU: one GPUCommandEncoder per list, each run of consecutive dispatches
//! one compute pass, each compushady render pass (`BeginRender` to `EndRender`) one WebGPU render
//! pass, copies on the encoder between them. No barriers: WebGPU tracks hazards itself.

use std::any::Any;
use std::sync::Arc;

use wasm_bindgen::JsValue;

use super::js::{self, array, obj};
use super::{Gpu, Kind, WebGpuBindingVersion, WebGpuCompute, WebGpuRasterizer, as_web, color, has_stencil, js_err, texture_view, v};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, GroupCmd, Op, RecordedBindings, RasterizerImpl, RenderPassImpl, ResourceImpl};
use crate::render_pass::{IndexFormat, Load};
use crate::{Error, Result};

pub(crate) struct WebGpuCommandList {
    gpu: Arc<Gpu>,
    encoder: js::GpuCommandEncoder,
    /// The compute pass of the current run of dispatches.
    pass: Option<js::GpuComputePassEncoder>,
    /// The open render pass (`BeginRender` to `EndRender`).
    render: Option<js::GpuRenderPassEncoder>,
    /// The index format of the open render pass's index buffer.
    index_format: Option<&'static str>,
    /// The pipeline (with its strip index format) and bindings the open render pass last drew
    /// with, kept alive so their addresses stay theirs: a draw sets only what changed.
    last: Option<(Arc<dyn RasterizerImpl>, Option<&'static str>)>,
    last_bindings: Option<RecordedBindings>,
}

single_threaded!(WebGpuCommandList);

impl WebGpuCommandList {
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let encoder = gpu.device.create_command_encoder(&obj(&[("label", v("compushady command list"))])).map_err(js_err)?;
        Ok(Self { gpu, encoder, pass: None, render: None, index_format: None, last: None, last_bindings: None })
    }

    /// The open compute pass, begun if the last operation was not a dispatch.
    fn pass(&mut self) -> Result<&js::GpuComputePassEncoder> {
        if self.render.is_some() {
            return Err(Error::Value("this operation cannot run inside a render pass".into()));
        }
        if self.pass.is_none() {
            self.pass = Some(self.encoder.begin_compute_pass(&obj(&[])).map_err(js_err)?);
        }
        Ok(self.pass.as_ref().unwrap())
    }

    /// The encoder for a render pass or a copy: the compute pass (if any) ends first.
    fn encoder(&mut self) -> Result<&js::GpuCommandEncoder> {
        if self.render.is_some() {
            return Err(Error::Value("this operation cannot run inside a render pass".into()));
        }
        if let Some(pass) = self.pass.take() {
            pass.end();
        }
        Ok(&self.encoder)
    }

    fn render(&self) -> Result<&js::GpuRenderPassEncoder> {
        self.render.as_ref().ok_or_else(|| Error::Value("no open render pass".into()))
    }

    fn begin_render(&mut self, pass: &RenderPassImpl<'_>) -> Result<()> {
        if self.render.is_some() {
            return Err(Error::Value("a render pass is already open".into()));
        }
        // A texture's first level, or a mip view's level (its first slice), as a one-level view.
        let view = |r: &Arc<dyn ResourceImpl>| -> Result<(JsValue, &'static str)> {
            let w = as_web(r.as_ref())?;
            match &w.kind {
                Kind::Texture { texture, format, .. } if w.info.slices() > 1 || w.view_of.is_some() => Ok((
                    texture_view(
                        texture,
                        &[
                            ("format", v(*format)),
                            ("dimension", v("2d")),
                            ("baseMipLevel", v(w.view_of.as_ref().map_or(0, |(v, _)| v.mips.start))),
                            ("mipLevelCount", v(1)),
                            ("baseArrayLayer", v(w.view_of.as_ref().map_or(0, |(v, _)| v.slices.start))),
                            ("arrayLayerCount", v(1)),
                        ],
                    )?
                    .into(),
                    *format,
                )),
                Kind::Texture { single, format, .. } => Ok((single.into(), *format)),
                _ => Err(Error::Value("render and depth targets must be textures".into())),
            }
        };
        let store = |s: bool| v(if s { "store" } else { "discard" });
        let colors = js_sys::Array::new();
        for c in pass.color {
            let (view, _) = view(c.view)?;
            // DontCare clears to zero.
            let (load, clear) = match c.load {
                Load::Load => ("load", JsValue::UNDEFINED),
                Load::Clear(rgba) => ("clear", color(rgba).into()),
                Load::DontCare => ("clear", color([0.0; 4]).into()),
            };
            colors.push(&obj(&[("view", view), ("loadOp", v(load)), ("clearValue", clear), ("storeOp", store(c.store))]));
        }
        let depth = match &pass.depth {
            Some(d) => {
                let (view, format) = view(d.view)?;
                let (load, clear) = match d.load {
                    Load::Load => ("load", JsValue::UNDEFINED),
                    Load::Clear(z) => ("clear", v(z)),
                    Load::DontCare => ("clear", v(0.0)),
                };
                let mut entries = vec![("view", view), ("depthLoadOp", v(load)), ("depthClearValue", clear), ("depthStoreOp", store(d.store))];
                if has_stencil(format) {
                    let (load, clear) = match d.stencil {
                        Load::Load => ("load", JsValue::UNDEFINED),
                        Load::Clear(s) => ("clear", v(s as u32)),
                        Load::DontCare => ("clear", v(0)),
                    };
                    entries.extend([("stencilLoadOp", v(load)), ("stencilClearValue", clear), ("stencilStoreOp", v("store"))]);
                }
                obj(&entries).into()
            }
            None => JsValue::UNDEFINED,
        };
        let render = self.encoder()?.begin_render_pass(&obj(&[("colorAttachments", colors.into()), ("depthStencilAttachment", depth)])).map_err(js_err)?;
        render.set_viewport(0.0, 0.0, pass.width as f32, pass.height as f32, 0.0, 1.0);
        render.set_scissor_rect(0, 0, pass.width, pass.height);
        render.set_blend_constant(&color([0.0; 4]));
        self.render = Some(render);
        self.index_format = None;
        self.last = None;
        self.last_bindings = None;
        Ok(())
    }

    /// Bind what `pipeline` and `bindings` change on the open pass.
    fn bind(&mut self, pipeline: &Arc<dyn RasterizerImpl>, r: &WebGpuRasterizer, bindings: &RecordedBindings, offsets: &[u32], index: Option<&'static str>) -> Result<()> {
        let same = self.last.as_ref().is_some_and(|(p, i)| Arc::ptr_eq(p, pipeline) && *i == index);
        if same && offsets.is_empty() && self.last_bindings.as_ref().is_some_and(|b| Arc::ptr_eq(b, bindings)) {
            return Ok(());
        }
        r.prepare(self.render()?, version(bindings)?, offsets, index, same);
        self.last = Some((pipeline.clone(), index));
        self.last_bindings = Some(bindings.clone());
        Ok(())
    }

    /// A draw: in the open render pass, or in a render pass of its own over the pipeline's
    /// baked targets.
    fn draw(&mut self, r: &WebGpuRasterizer, groups: &[js::GpuBindGroup], offsets: &[u32], draw: impl FnOnce(&js::GpuRenderPassEncoder)) -> Result<()> {
        match &self.render {
            Some(pass) => {
                self.last = None;
                self.last_bindings = None;
                r.prepare(pass, groups, offsets, None, false);
                draw(pass);
            }
            None => {
                let enc = self.encoder()?;
                if let Some(pass) = r.baked_pass(enc, 0, None)? {
                    r.prepare(&pass, groups, offsets, None, false);
                    draw(&pass);
                    pass.end();
                }
            }
        }
        Ok(())
    }
}

/// The bind groups a command was recorded with (or the error building them gave).
fn version(bindings: &RecordedBindings) -> Result<&[js::GpuBindGroup]> {
    let v = bindings.downcast_ref::<WebGpuBindingVersion>().ok_or_else(|| Error::Value("Expected WebGPU bindings".into()))?;
    v.0.as_deref().map_err(Clone::clone)
}

fn compute(p: &dyn Any) -> Result<&WebGpuCompute> {
    p.downcast_ref::<WebGpuCompute>().ok_or_else(|| Error::Value("Expected a WebGPU Compute pipeline".into()))
}

fn rasterizer(p: &dyn Any) -> Result<&WebGpuRasterizer> {
    p.downcast_ref::<WebGpuRasterizer>().ok_or_else(|| Error::Value("Expected a WebGPU Rasterizer".into()))
}

fn indirect(r: &dyn ResourceImpl) -> Result<&js::GpuBuffer> {
    as_web(r)?.buffer().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))
}

fn no_count<T>(count: Option<T>) -> Result<()> {
    match count {
        Some(_) => Err(Error::Unsupported("indirect draw counts on WebGPU".into())),
        None => Ok(()),
    }
}

impl CommandListImpl for WebGpuCommandList {
    fn debug_group(&mut self, cmd: GroupCmd<'_>) -> Result<()> {
        if let Some(r) = &self.render {
            match cmd {
                GroupCmd::Push { name, .. } => r.push_debug_group(name),
                GroupCmd::Pop { .. } => r.pop_debug_group(),
                GroupCmd::Marker { name, .. } => r.insert_debug_marker(name),
            }
            return Ok(());
        }
        if let (GroupCmd::Marker { name, .. }, Some(p)) = (&cmd, &self.pass) {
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
            Op::Dispatch { pipeline, bindings, groups: [x, y, z], push: _, offsets } => {
                let (c, groups) = (compute(pipeline.as_ref() as &dyn Any)?, version(bindings)?);
                let pass = self.pass()?;
                c.prepare(pass, groups, offsets);
                pass.dispatch_workgroups(x, y, z);
            }
            Op::DispatchIndirect { pipeline, bindings, args, offset, push: _, offsets } => {
                let (c, groups, buffer) = (compute(pipeline.as_ref() as &dyn Any)?, version(bindings)?, indirect(args)?);
                let pass = self.pass()?;
                c.prepare(pass, groups, offsets);
                pass.dispatch_workgroups_indirect(buffer, offset as f64);
            }
            Op::Draw { pipeline, bindings, vertices, instances, first_vertex, first_instance, push: _, offsets } => {
                let (r, groups) = (rasterizer(pipeline.as_ref() as &dyn Any)?, version(bindings)?);
                if self.render.is_some() {
                    self.bind(pipeline, r, bindings, offsets, None)?;
                    self.render()?.draw(vertices, instances, first_vertex, first_instance);
                    return Ok(());
                }
                self.draw(r, groups, offsets, |p| p.draw(vertices, instances, first_vertex, first_instance))?;
            }
            Op::DrawIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push: _, offsets } => {
                no_count(count)?;
                let (r, groups, buffer) = (rasterizer(pipeline.as_ref() as &dyn Any)?, version(bindings)?, indirect(args)?);
                self.draw(r, groups, offsets, |p| {
                    for i in 0..draw_count as u64 {
                        p.draw_indirect(buffer, (offset + i * stride as u64) as f64);
                    }
                })?;
            }
            Op::DrawIndexed { pipeline, bindings, indices, instances, first_index, base_vertex, first_instance, push: _, offsets } => {
                self.bind(pipeline, rasterizer(pipeline.as_ref() as &dyn Any)?, bindings, offsets, self.index_format)?;
                let pass = self.render()?;
                pass.draw_indexed(indices, instances, first_index, base_vertex, first_instance);
            }
            Op::DrawIndexedIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push: _, offsets } => {
                no_count(count)?;
                self.bind(pipeline, rasterizer(pipeline.as_ref() as &dyn Any)?, bindings, offsets, self.index_format)?;
                let buffer = indirect(args)?;
                let pass = self.render()?;
                for i in 0..draw_count as u64 {
                    pass.draw_indexed_indirect(buffer, (offset + i * stride as u64) as f64);
                }
            }
            Op::BeginRender { pass } => self.begin_render(pass)?,
            Op::EndRender => {
                let render = self.render.take().ok_or_else(|| Error::Value("end_render without a render pass".into()))?;
                render.end();
                self.index_format = None;
            }
            Op::SetViewport(vp) => self.render()?.set_viewport(vp.x, vp.y, vp.width, vp.height, vp.min_depth, vp.max_depth),
            Op::SetScissor(s) => self.render()?.set_scissor_rect(s.x, s.y, s.width, s.height),
            Op::SetBlendConstant(rgba) => self.render()?.set_blend_constant(&color(rgba)),
            Op::SetIndexBuffer { buffer, offset, format } => {
                let b = as_web(buffer)?.buffer().ok_or_else(|| Error::Value("index buffers must be Buffers".into()))?;
                let format = match format {
                    IndexFormat::U16 => "uint16",
                    IndexFormat::U32 => "uint32",
                };
                self.render()?.set_index_buffer(b, format, offset as f64);
                self.index_format = Some(format);
            }
            Op::Clear { pipeline, color, depth } => {
                let r = rasterizer(pipeline.as_ref() as &dyn Any)?;
                r.record_clear(self.encoder()?, color, depth)?;
            }
            Op::Copy { src, dst, copy } => {
                let (src, dst) = (as_web(src)?, as_web(dst)?);
                src.record_copy(self.encoder()?, dst, copy)?;
            }
            // WebGPU resolves at the end of a render pass: one that loads and stores the
            // multisampled texture, draws nothing, and has `dst` as its resolve target.
            Op::Resolve { src, dst } => {
                let (Kind::Texture { single: from, .. }, Kind::Texture { single: to, .. }) = (&as_web(src)?.kind, &as_web(dst)?.kind) else {
                    return Err(Error::Value("resolve takes textures".into()));
                };
                let attachment = obj(&[("view", from.into()), ("resolveTarget", to.into()), ("loadOp", v("load")), ("storeOp", v("store"))]);
                self.encoder()?.begin_render_pass(&obj(&[("colorAttachments", array([attachment]).into())])).map_err(js_err)?.end();
            }
            Op::SetShadingRate(_) => return Err(Error::Unsupported("variable rate shading on WebGPU".into())),
            Op::SetVertexBuffer { slot, buffer, offset } => {
                let b = as_web(buffer)?.buffer().ok_or_else(|| Error::Value("vertex buffers must be Buffers".into()))?;
                self.render()?.set_vertex_buffer(slot, b, offset as f64);
            }
            Op::SetDepthBounds(..) => return Err(Error::Unsupported("the depth bounds test on WebGPU".into())),
            Op::ResetQuery { .. } | Op::BeginQuery { .. } | Op::EndQuery { .. } | Op::ResolveQueries { .. } => return Err(Error::Unsupported("queries on the webgpu backend".into())),
            Op::DispatchMesh { .. } | Op::DispatchMeshIndirect { .. } => return Err(Error::Unsupported("mesh shaders on WebGPU".into())),
            Op::DispatchRays { .. } | Op::DispatchRaysIndirect { .. } | Op::BuildTlas { .. } | Op::BuildTlasFrom { .. } | Op::WriteTlasTransforms { .. } | Op::BuildBlas { .. } | Op::BuildMicromap { .. } | Op::BuildClusters { .. } | Op::BuildClusterBlas { .. } => {
                return Err(Error::Unsupported("ray tracing on WebGPU".into()));
            }
            // Never issued: WebGPU zero-fills new textures itself.
            Op::InitTexture { .. } => return Err(Error::Unsupported("texture initialisation in a WebGPU command list".into())),
        }
        Ok(())
    }

    fn submit(mut self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool, _waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        if let Some(render) = self.render.take() {
            render.end();
        }
        if let Some(pass) = self.pass.take() {
            pass.end();
        }
        Gpu::submit(&self.gpu, &self.encoder)
    }
}
