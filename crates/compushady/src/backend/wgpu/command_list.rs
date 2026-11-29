//! Command lists on wgpu: one `CommandEncoder` per list, each operation a render pass or a copy
//! on it, and each run of consecutive dispatches one compute pass (spec §6). No barriers: wgpu
//! tracks hazards itself, within the encoder, between the dispatches of a compute pass (each is
//! a usage scope of its own) and across submissions.
//!
//! One compute pass per run matters: wgpu-core encodes every pass as its own hal command buffers
//! (the pass and a pre-pass for its barriers) when the encoder finishes, so a pass per dispatch
//! makes a long list slower than one-shot calls.

use std::any::Any;
use std::sync::Arc;

use super::{Gpu, WgpuBindingVersion, WgpuCompute, WgpuRasterizer, as_wgpu};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, Op, RecordedBindings};
use crate::{Error, Result};

pub(crate) struct WgpuCommandList {
    gpu: Arc<Gpu>,
    /// The compute pass of the current run of dispatches. It locks `encoder` until dropped, and
    /// is declared before it so an unsubmitted list drops it first.
    pass: Option<wgpu::ComputePass<'static>>,
    encoder: wgpu::CommandEncoder,
}

impl WgpuCommandList {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("compushady command list") });
        Self { gpu, pass: None, encoder }
    }

    /// The open compute pass, begun if the last operation was not a dispatch.
    fn pass(&mut self) -> &mut wgpu::ComputePass<'static> {
        let encoder = &mut self.encoder;
        self.pass.get_or_insert_with(|| encoder.begin_compute_pass(&Default::default()).forget_lifetime())
    }

    /// The encoder for a render pass or a copy: the compute pass (if any) ends first.
    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.pass = None;
        &mut self.encoder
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

/// The buffer of an indirect argument resource.
fn indirect(r: &dyn crate::backend::ResourceImpl) -> Result<&wgpu::Buffer> {
    as_wgpu(r)?.buffer().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))
}

impl CommandListImpl for WgpuCommandList {
    fn barriers(&mut self, _barriers: &[BarrierImpl<'_>]) -> Result<()> {
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        match op {
            Op::Dispatch { pipeline, bindings, groups: [x, y, z], push } => {
                let (c, groups) = (compute(pipeline.as_ref() as &dyn Any)?, version(bindings)?);
                c.record(self.pass(), groups, push, |p| p.dispatch_workgroups(x, y, z));
            }
            Op::DispatchIndirect { pipeline, bindings, args, offset, push } => {
                let (c, groups, buffer) = (compute(pipeline.as_ref() as &dyn Any)?, version(bindings)?, indirect(args)?);
                c.record(self.pass(), groups, push, |p| p.dispatch_workgroups_indirect(buffer, offset));
            }
            Op::Draw { pipeline, bindings, vertices, instances, first_vertex, first_instance, push } => {
                let enc = self.encoder();
                rasterizer(pipeline.as_ref() as &dyn Any)?.record_draw(enc, version(bindings)?, push, |p| {
                    p.draw(first_vertex..first_vertex + vertices, first_instance..first_instance + instances)
                });
            }
            Op::DrawIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push } => {
                if count.is_some() {
                    return Err(Error::Unsupported("indirect draw counts on wgpu/WebGPU".into()));
                }
                let buffer = indirect(args)?;
                let enc = self.encoder();
                // One drawIndirect per draw: WebGPU has no multi-draw.
                rasterizer(pipeline.as_ref() as &dyn Any)?.record_draw(enc, version(bindings)?, push, |p| {
                    for i in 0..draw_count as u64 {
                        p.draw_indirect(buffer, offset + i * stride as u64);
                    }
                });
            }
            Op::Clear { pipeline, color, depth } => rasterizer(pipeline.as_ref() as &dyn Any)?.record_clear(self.encoder(), color, depth),
            Op::Copy { src, dst, copy } => as_wgpu(src)?.record_copy(self.encoder(), as_wgpu(dst)?, copy),
            Op::DispatchMesh { .. } | Op::DispatchMeshIndirect { .. } => return Err(Error::Unsupported("mesh shaders on wgpu".into())),
            Op::DispatchRays { .. } | Op::BuildTlas { .. } | Op::BuildBlas { .. } => return Err(Error::Unsupported("ray tracing on wgpu".into())),
            // Never issued: wgpu zero-fills new textures itself (`needs_texture_init` is false).
            Op::InitTexture { .. } => return Err(Error::Unsupported("texture initialisation in a wgpu command list".into())),
            _ => return Err(Error::Unsupported("render passes on the wgpu backend".into())),
        }
        Ok(())
    }

    fn submit(self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool) -> Result<Arc<dyn FenceImpl>> {
        // Fix-ups and full barriers need nothing: wgpu orders submissions and their accesses.
        let Self { gpu, pass, encoder } = *self;
        drop(pass);
        Gpu::submit(&gpu, encoder)
    }
}
