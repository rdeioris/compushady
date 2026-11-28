//! Command lists on wgpu: one `CommandEncoder` per list, each operation a compute pass, a render
//! pass or a copy on it (spec §6). No barriers: wgpu tracks hazards itself, within the encoder and
//! across submissions.

use std::any::Any;
use std::sync::Arc;

use super::{Gpu, WgpuBindingVersion, WgpuCompute, WgpuRasterizer, as_wgpu};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, Op, RecordedBindings};
use crate::{Error, Result};

pub(crate) struct WgpuCommandList {
    gpu: Arc<Gpu>,
    encoder: wgpu::CommandEncoder,
}

impl WgpuCommandList {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("compushady command list") });
        Self { gpu, encoder }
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
        let enc = &mut self.encoder;
        match op {
            Op::Dispatch { pipeline, bindings, groups: [x, y, z], push } => {
                compute(pipeline.as_ref() as &dyn Any)?.record(enc, version(bindings)?, push, |p| p.dispatch_workgroups(x, y, z));
            }
            Op::DispatchIndirect { pipeline, bindings, args, offset, push } => {
                let buffer = indirect(args)?;
                compute(pipeline.as_ref() as &dyn Any)?.record(enc, version(bindings)?, push, |p| p.dispatch_workgroups_indirect(buffer, offset));
            }
            Op::Draw { pipeline, bindings, vertices, instances, first_vertex, first_instance, push } => {
                rasterizer(pipeline.as_ref() as &dyn Any)?.record_draw(enc, version(bindings)?, push, |p| {
                    p.draw(first_vertex..first_vertex + vertices, first_instance..first_instance + instances)
                });
            }
            Op::DrawIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push } => {
                if count.is_some() {
                    return Err(Error::Unsupported("indirect draw counts on wgpu/WebGPU".into()));
                }
                let buffer = indirect(args)?;
                // One drawIndirect per draw: WebGPU has no multi-draw.
                rasterizer(pipeline.as_ref() as &dyn Any)?.record_draw(enc, version(bindings)?, push, |p| {
                    for i in 0..draw_count as u64 {
                        p.draw_indirect(buffer, offset + i * stride as u64);
                    }
                });
            }
            Op::Clear { pipeline, color, depth } => rasterizer(pipeline.as_ref() as &dyn Any)?.record_clear(enc, color, depth),
            Op::Copy { src, dst, copy } => as_wgpu(src)?.record_copy(enc, as_wgpu(dst)?, copy),
            Op::DispatchMesh { .. } | Op::DispatchMeshIndirect { .. } => return Err(Error::Unsupported("mesh shaders on wgpu".into())),
            Op::DispatchRays { .. } | Op::BuildTlas { .. } | Op::BuildBlas { .. } => return Err(Error::Unsupported("ray tracing on wgpu".into())),
            // Never issued: wgpu zero-fills new textures itself (`needs_texture_init` is false).
            Op::InitTexture { .. } => return Err(Error::Unsupported("texture initialisation in a wgpu command list".into())),
        }
        Ok(())
    }

    fn submit(self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool) -> Result<Arc<dyn FenceImpl>> {
        // Fix-ups and full barriers need nothing: wgpu orders submissions and their accesses.
        let Self { gpu, encoder } = *self;
        Gpu::submit(&gpu, encoder)
    }
}
