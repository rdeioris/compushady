//! Command lists on WebGPU: one GPUCommandEncoder per list, each run of consecutive dispatches
//! one compute pass, each compushady render pass (`BeginRender` to `EndRender`) one WebGPU render
//! pass, copies on the encoder between them. No barriers: WebGPU tracks hazards itself.

use std::any::Any;
use std::sync::Arc;

use wasm_bindgen::JsValue;

use super::js::{self, array, obj};
use super::{Gpu, Group, Kind, WebGpuBindingVersion, WebGpuCompute, WebGpuRasterizer, as_web, color, has_stencil, js_err, texture_view, v};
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
    index_format: Option<js::GpuIndexFormat>,
    /// The pipeline (with its strip index format) and bindings the open render pass last drew
    /// with, kept alive so their addresses stay theirs: a draw sets only what changed.
    last: Option<(Arc<dyn RasterizerImpl>, Option<js::GpuIndexFormat>)>,
    last_bindings: Option<RecordedBindings>,
    /// The bind groups set on the open render pass: they stay set from pipeline to pipeline.
    set: [Option<Arc<Group>>; 8],
}

single_threaded!(WebGpuCommandList);

impl WebGpuCommandList {
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let encoder = gpu.device.create_command_encoder().map_err(js_err)?;
        Ok(Self { gpu, encoder, pass: None, render: None, index_format: None, last: None, last_bindings: None, set: Default::default() })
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
        let desc = js::PASS.with(|n| -> Result<js_sys::Object> {
            let store = |s: bool| if s { &n.store } else { &n.discard };
            let colors = js_sys::Array::new();
            for c in pass.color {
                let (target, _) = view(c.view)?;
                let a = js_sys::Object::new();
                js::set(&a, &n.view, &target);
                match c.load {
                    Load::Load => js::set(&a, &n.load_op, &n.load),
                    // DontCare clears to zero, WebGPU's default colour.
                    Load::DontCare => js::set(&a, &n.load_op, &n.clear),
                    Load::Clear(rgba) => {
                        js::set(&a, &n.load_op, &n.clear);
                        if rgba != [0.0; 4] {
                            js::set(&a, &n.clear_value, &n.color(rgba));
                        }
                    }
                }
                js::set(&a, &n.store_op, store(c.store));
                if let Some(r) = c.resolve {
                    js::set(&a, &n.resolve_target, &view(r)?.0);
                }
                colors.push(&a);
            }
            let desc = js_sys::Object::new();
            js::set(&desc, &n.color_attachments, &colors);
            if let Some(d) = &pass.depth {
                let (view, format) = view(d.view)?;
                let a = js_sys::Object::new();
                js::set(&a, &n.view, &view);
                let clear = match d.load {
                    Load::Load => None,
                    Load::Clear(z) => Some(z),
                    Load::DontCare => Some(0.0),
                };
                js::set(&a, &n.depth_load_op, if clear.is_some() { &n.clear } else { &n.load });
                if let Some(z) = clear {
                    js::set(&a, &n.depth_clear_value, &v(z));
                }
                js::set(&a, &n.depth_store_op, store(d.store));
                if has_stencil(format) {
                    let (load, clear) = match d.stencil {
                        Load::Load => ("load", JsValue::UNDEFINED),
                        Load::Clear(s) => ("clear", v(s as u32)),
                        Load::DontCare => ("clear", v(0)),
                    };
                    for (k, x) in [("stencilLoadOp", v(load)), ("stencilClearValue", clear), ("stencilStoreOp", v("store"))] {
                        if !x.is_undefined() {
                            js::set(&a, &v(k), &x);
                        }
                    }
                }
                js::set(&desc, &n.depth_stencil_attachment, &a);
            }
            Ok(desc)
        })?;
        // The whole target, depth 0 to 1 and a zero blend constant are what a pass begins with.
        let render = self.encoder()?.begin_render_pass(&desc).map_err(js_err)?;
        self.render = Some(render);
        self.index_format = None;
        self.last = None;
        self.last_bindings = None;
        self.set = Default::default();
        Ok(())
    }

    /// Bind what `pipeline` and `bindings` change on the open pass.
    fn bind(&mut self, pipeline: &Arc<dyn RasterizerImpl>, r: &WebGpuRasterizer, bindings: &RecordedBindings, offsets: &[u32], index: Option<js::GpuIndexFormat>) -> Result<()> {
        let same = self.last.as_ref().is_some_and(|(p, i)| Arc::ptr_eq(p, pipeline) && *i == index);
        if same && offsets.is_empty() && self.last_bindings.as_ref().is_some_and(|b| Arc::ptr_eq(b, bindings)) {
            return Ok(());
        }
        let pass = self.render.as_ref().ok_or_else(|| Error::Value("no open render pass".into()))?;
        r.prepare(pass, version(bindings)?, offsets, index, same, &mut self.set);
        self.last = Some((pipeline.clone(), index));
        self.last_bindings = Some(bindings.clone());
        Ok(())
    }

    /// A draw: in the open render pass, or in a render pass of its own over the pipeline's
    /// baked targets.
    fn draw(&mut self, r: &WebGpuRasterizer, groups: &[Arc<Group>], offsets: &[u32], draw: impl FnOnce(&js::GpuRenderPassEncoder)) -> Result<()> {
        match &self.render {
            Some(pass) => {
                self.last = None;
                self.last_bindings = None;
                r.prepare(pass, groups, offsets, None, false, &mut self.set);
                draw(pass);
            }
            None => {
                let enc = self.encoder()?;
                if let Some(pass) = r.baked_pass(enc, 0, None)? {
                    r.prepare(&pass, groups, offsets, None, false, &mut Default::default());
                    draw(&pass);
                    pass.end();
                }
            }
        }
        Ok(())
    }
}

/// The bind groups a command was recorded with (or the error building them gave).
fn version(bindings: &RecordedBindings) -> Result<&[Arc<Group>]> {
    let v = bindings.downcast_ref::<WebGpuBindingVersion>().ok_or_else(|| Error::Value("Expected WebGPU bindings".into()))?;
    v.0.as_deref().map_err(Clone::clone)
}

fn compute(p: &dyn Any) -> Result<&WebGpuCompute> {
    p.downcast_ref::<WebGpuCompute>().ok_or_else(|| Error::Value("Expected a WebGPU Compute pipeline".into()))
}

fn rasterizer(p: &dyn Any) -> Result<&WebGpuRasterizer> {
    p.downcast_ref::<WebGpuRasterizer>().ok_or_else(|| Error::Value("Expected a WebGPU Rasterizer".into()))
}

fn timestamps(q: &dyn crate::backend::TimestampsImpl) -> Result<&super::WebGpuTimestamps> {
    q.as_any().downcast_ref().ok_or_else(|| Error::Value("Expected WebGPU timestamps".into()))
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

    /// The browser places the barriers.
    fn direct_passes(&self) -> bool {
        true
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
                    IndexFormat::U16 => js::GpuIndexFormat::Uint16,
                    IndexFormat::U32 => js::GpuIndexFormat::Uint32,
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

    /// A stamp at the start of an empty compute pass: WebGPU times only the ends of passes.
    fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
        let set: JsValue = timestamps(q)?.set.clone().into();
        let writes: JsValue = obj(&[("querySet", set), ("beginningOfPassWriteIndex", v(index))]).into();
        self.encoder()?.begin_compute_pass(&obj(&[("timestampWrites", writes)])).map_err(js_err)?.end();
        Ok(())
    }

    fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[crate::backend::TimestampRun], dst: &dyn ResourceImpl) -> Result<()> {
        let (q, dst) = (timestamps(q)?, indirect(dst)?);
        let encoder = self.encoder()?;
        for run in runs {
            let count = run.slots.end - run.slots.start;
            let (offset, size) = (run.offset as f64, count as f64 * 8.0);
            if run.written {
                encoder.resolve_query_set(&q.set, run.slots.start, count, &q.resolved, 0.0).map_err(js_err)?;
                encoder.copy_buffer_to_buffer(&q.resolved, 0.0, dst, offset, size).map_err(js_err)?;
            } else {
                encoder.clear_buffer(dst, offset, size).map_err(js_err)?;
            }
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
