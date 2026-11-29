//! Command lists on Metal (spec §6): one `MTLCommandBuffer` per list, committed at submit, with
//! one encoder per run of consecutive compute (or blit, or acceleration structure) operations and
//! a render encoder of its own for every graphics operation (its targets are baked into the
//! pipeline's render pass).
//!
//! Hazards:
//! - Resources created by the device use Metal's tracked hazard mode: Metal orders their uses
//!   between encoders and command buffers itself, and compute encoders dispatch serially. Only a
//!   hazard inside a blit or acceleration structure encoder needs a new encoder.
//! - Resources placed in a heap are untracked. Every encoder that touches one waits for the
//!   device's fence (`Gpu::fence`) when it opens and updates it when it ends, so it runs after
//!   every earlier encoder that touched one, in this list or in a list submitted before. That
//!   covers the hazards between encoders and between lists (the submit-time fix-ups add nothing).
//!   Inside a compute encoder a hazard on such a resource is a `memoryBarrierWithScope`. Operations
//!   on bindless pipelines may reach any resource: they count as touching untracked ones.

use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::compute::{MetalBindingVersion, MetalCompute, MetalRayTracer};
use super::rasterizer::{MetalRasterizer, RenderOp};
use super::raytracing::{MetalAccel, PendingTlas};
use super::resource::{MetalResource, is_untracked};
use super::{Gpu, MetalFence};
use crate::backend::{BarrierImpl, BlasGeometryImpl, CommandListImpl, FenceImpl, Op, RecordedBindings, ResourceImpl};
use crate::{Error, Result};

/// What encoding needs besides the encoder: the TLAS builds recorded so far in the list (a TLAS
/// bound later in the list makes their BLASes resident), and the objects to keep alive until
/// the command buffer completes (made resident with `useResource`, which does not retain them,
/// or owned by one build).
pub(crate) struct Residency<'a> {
    pub pending: &'a [PendingTlas],
    pub keep: &'a mut Vec<Retained<ProtocolObject<dyn MTLResource>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Compute,
    Blit,
    Accel,
}

enum Encoder {
    Compute(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>),
    Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
    Accel(Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>),
}

/// The encoder operations are appended to.
struct Open {
    encoder: Encoder,
    /// It waited for the device fence when it opened.
    waited: bool,
    /// An operation in it touches an untracked resource: it updates the fence when it ends.
    touched: bool,
}

impl Open {
    fn kind(&self) -> Kind {
        match self.encoder {
            Encoder::Compute(_) => Kind::Compute,
            Encoder::Blit(_) => Kind::Blit,
            Encoder::Accel(_) => Kind::Accel,
        }
    }

    fn end(self, fence: &ProtocolObject<dyn MTLFence>) {
        match &self.encoder {
            Encoder::Compute(e) => {
                if self.touched {
                    e.updateFence(fence);
                }
                e.endEncoding();
            }
            Encoder::Blit(e) => {
                if self.touched {
                    e.updateFence(fence);
                }
                e.endEncoding();
            }
            Encoder::Accel(e) => {
                if self.touched {
                    e.updateFence(fence);
                }
                e.endEncoding();
            }
        }
    }
}

pub(crate) struct MetalCommandList {
    gpu: Arc<Gpu>,
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    open: Option<Open>,
    /// The next operation follows a hazard (any resource): blit and acceleration structure
    /// encoders do not order their commands, it needs a new one.
    hazard: bool,
    /// The next operation follows a hazard on an untracked resource: a memory barrier when it
    /// continues the open compute encoder.
    untracked_hazard: bool,
    /// The untracked resources of those hazards (addresses), for the checks a memory barrier
    /// does not cover.
    untracked_hazards: Vec<usize>,
    /// The next operation must start a new encoder (the fence orders it after the open one).
    split: bool,
    keep: Vec<Retained<ProtocolObject<dyn MTLResource>>>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingTlas>,
    barriers_emitted: usize,
}

// The command buffer and encoders are used by one thread at a time (CommandList is not Sync).
unsafe impl Send for MetalCommandList {}

impl MetalCommandList {
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        // Command buffers run in commit order, not creation order: created here, committed at submit.
        let cb = gpu.queue.commandBuffer().ok_or_else(|| Error::Backend("unable to create a Metal command buffer".into()))?;
        Ok(Self { gpu, cb, open: None, hazard: false, untracked_hazard: false, untracked_hazards: Vec::new(), split: false, keep: Vec::new(), tlas_builds: Vec::new(), barriers_emitted: 0 })
    }

    /// End the open encoder (updating the fence if it touched untracked resources).
    fn close(&mut self) {
        if let Some(open) = self.open.take() {
            open.end(&self.gpu.fence);
        }
    }

    /// Open an encoder of `kind`, waiting for the fence first when it will touch untracked resources.
    fn begin(&mut self, kind: Kind, touches: bool) -> Result<()> {
        let fence = &*self.gpu.fence;
        let encoder = match kind {
            Kind::Compute => {
                let e = self.cb.computeCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal compute encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Encoder::Compute(e)
            }
            Kind::Blit => {
                let e = self.cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Encoder::Blit(e)
            }
            Kind::Accel => {
                let e = self.cb.accelerationStructureCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Encoder::Accel(e)
            }
        };
        self.open = Some(Open { encoder, waited: touches, touched: false });
        Ok(())
    }

    /// The encoder for an operation of `kind`: the open one when it can take it,
    /// a new one otherwise.
    fn encoder_for(&mut self, kind: Kind, touches: bool) -> Result<()> {
        let reuse = self.open.as_ref().is_some_and(|o| {
            o.kind() == kind
                // Blit and acceleration structure commands of one encoder are not ordered.
                && !(self.hazard && kind != Kind::Compute)
                // Untracked resources are touched only after the fence wait.
                && (!touches || o.waited)
                && !self.split
        });
        if reuse {
            if self.untracked_hazard {
                // Compute: tracked resources are ordered by Metal (serial dispatch), untracked
                // ones need the barrier.
                if let Some(Open { encoder: Encoder::Compute(e), .. }) = &self.open {
                    e.memoryBarrierWithScope(MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
                    self.barriers_emitted += 1;
                }
            }
            return Ok(());
        }
        if self.open.is_some() && (self.hazard || self.split) {
            self.barriers_emitted += 1;
        }
        self.close();
        self.begin(kind, touches)
    }
}

impl Drop for MetalCommandList {
    fn drop(&mut self) {
        // Dropped unsubmitted (or poisoned): end the encoder, the command buffer is never committed.
        self.close();
    }
}

fn version(bindings: &RecordedBindings) -> Result<&MetalBindingVersion> {
    bindings.downcast_ref::<MetalBindingVersion>().ok_or_else(|| Error::Value("Expected metal bindings".into()))
}

fn compute(p: &dyn Any) -> Result<&MetalCompute> {
    p.downcast_ref::<MetalCompute>().ok_or_else(|| Error::Value("Expected a metal Compute pipeline".into()))
}

fn rasterizer(p: &dyn Any) -> Result<&MetalRasterizer> {
    p.downcast_ref::<MetalRasterizer>().ok_or_else(|| Error::Value("Expected a metal Rasterizer".into()))
}

fn resource(r: &dyn ResourceImpl) -> Result<&MetalResource> {
    r.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Resource object".into()))
}

fn accel(r: &dyn ResourceImpl) -> Result<&MetalAccel> {
    r.as_any().downcast_ref::<MetalAccel>().ok_or_else(|| Error::Value("Expected a metal acceleration structure".into()))
}

/// The identity of a resource (the tracker resolves views to their resource, as `args` is).
fn address(r: &dyn ResourceImpl) -> usize {
    r as *const dyn ResourceImpl as *const () as usize
}

/// Whether a graphics operation touches untracked resources: targets, bindings, indirect buffers.
fn render_touches(r: &MetalRasterizer, bindings: Option<&MetalBindingVersion>, buffers: &[Option<&dyn ResourceImpl>]) -> bool {
    r.targets_untracked() || r.is_bindless() || bindings.is_some_and(|b| b.untracked().0) || buffers.iter().flatten().any(|b| is_untracked(*b))
}

impl CommandListImpl for MetalCommandList {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
        for b in barriers {
            // Widenings need nothing for tracked resources; for untracked ones they make a
            // write of this list visible, as a hazard does.
            let untracked = is_untracked(b.resource) && (b.hazard() || b.widens());
            self.hazard |= b.hazard() || untracked;
            self.untracked_hazard |= untracked;
            if untracked {
                self.untracked_hazards.push(address(b.resource));
            }
        }
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        // The next operation starts a new encoder: Metal orders tracked resources between
        // encoders, and the fence covers untracked ones when it touches them.
        self.close();
        self.barriers_emitted += 1;
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        let result = self.record_op(op);
        self.hazard = false;
        self.untracked_hazard = false;
        self.untracked_hazards.clear();
        self.split = false;
        result
    }

    fn submit(mut self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool) -> Result<Arc<dyn FenceImpl>> {
        // Tracked resources need no fix-ups, and every encoder touching an untracked one waits
        // for the fence the previous lists updated.
        self.close();
        let keep = std::mem::take(&mut self.keep);
        if !keep.is_empty() {
            let block = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let _ = &keep;
            });
            unsafe { self.cb.addCompletedHandler(RcBlock::as_ptr(&block)) };
        }
        {
            let _guard = self.gpu.lock.lock().unwrap();
            self.cb.commit();
        }
        // `Device::submit` holds the core's device state lock across this call (not only the
        // commit above), so hand-offs happen in submission order: the TLASes now reference
        // these BLASes, in recording order.
        for b in self.tlas_builds.drain(..) {
            b.apply();
        }
        Ok(Arc::new(MetalFence { cb: self.cb.clone() }))
    }

    fn debug_barrier_count(&self) -> usize {
        self.barriers_emitted
    }
}

impl MetalCommandList {
    fn record_op(&mut self, op: Op<'_>) -> Result<()> {
        match op {
            Op::Dispatch { pipeline: p, bindings, groups, push } => {
                let c = compute(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                self.compute_op(c.is_bindless() || v.untracked().0, |enc, residency| c.encode_dispatch(enc, residency, v, groups, push))
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push } => {
                let c = compute(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let touches = c.is_bindless() || v.untracked().0 || is_untracked(args);
                // Memory barriers order shader accesses, not the fetch of indirect arguments:
                // arguments written earlier in the open encoder need a new one.
                self.split |= self.untracked_hazards.contains(&address(args));
                self.compute_op(touches, |enc, residency| c.encode_dispatch_indirect(enc, residency, v, args, offset, push))
            }
            Op::DispatchRays { pipeline: p, bindings, size, push } => {
                // The RayTracer is emulated by a compute pipeline (see `shaders::rt_emulation`).
                let rt = (p.as_ref() as &dyn Any).downcast_ref::<MetalRayTracer>().ok_or_else(|| Error::Value("Expected a metal RayTracer".into()))?;
                let v = version(bindings)?;
                self.compute_op(rt.compute().is_bindless() || v.untracked().0, |enc, residency| rt.encode_rays(enc, residency, v, size, push))
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                self.render_op(r, Some(v), &[], RenderOp::Draw { vertices, instances, first_vertex, first_instance }, push)
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let op = RenderOp::DrawIndirect { args, offset, draw_count, stride, count: count.is_some() };
                self.render_op(r, Some(v), &[Some(args), count.map(|c| c.0)], op, push)
            }
            Op::DispatchMesh { pipeline: p, bindings, groups, push } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                self.render_op(r, Some(v), &[], RenderOp::Mesh { groups }, push)
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let op = RenderOp::MeshIndirect { args, offset, draw_count, stride, count: count.is_some() };
                self.render_op(r, Some(v), &[Some(args), count.map(|c| c.0)], op, push)
            }
            Op::Clear { pipeline: p, color, depth } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                self.render_op(r, None, &[], RenderOp::Clear { color, depth }, &[])
            }
            Op::Copy { src, dst, copy } => {
                let s = resource(src)?;
                let touches = is_untracked(src) || is_untracked(dst);
                self.encoder_for(Kind::Blit, touches)?;
                let open = self.open.as_mut().unwrap();
                open.touched |= touches;
                let Encoder::Blit(e) = &open.encoder else { unreachable!() };
                s.record_copy(e, dst, copy)
            }
            Op::BuildTlas { tlas, instances } => {
                let a = accel(tlas)?;
                // BLASes and the TLAS are device objects (tracked); the instances are a buffer of this build.
                self.encoder_for(Kind::Accel, false)?;
                let Some(Open { encoder: Encoder::Accel(e), .. }) = &self.open else { unreachable!() };
                let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
                let pending = a.record_build_tlas(e, instances, &mut residency)?;
                self.tlas_builds.push(pending);
                Ok(())
            }
            Op::BuildBlas { blas, geometry } => {
                let a = accel(blas)?;
                let touches = geometry.iter().any(|g| match *g {
                    BlasGeometryImpl::Triangles { vertices, indices, .. } => is_untracked(vertices) || indices.is_some_and(is_untracked),
                    BlasGeometryImpl::Aabbs { aabbs, .. } => is_untracked(aabbs),
                });
                self.encoder_for(Kind::Accel, touches)?;
                let open = self.open.as_mut().unwrap();
                open.touched |= touches;
                let Encoder::Accel(e) = &open.encoder else { unreachable!() };
                let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
                a.record_build_blas(e, geometry, &mut residency)
            }
            Op::InitTexture { .. } => Err(Error::Unsupported("texture initialisation on Metal (textures need none)".into())),
            _ => Err(Error::Unsupported("render passes on the metal backend".into())),
        }
    }

    /// A compute operation on the open compute encoder (or a new one).
    fn compute_op(
        &mut self,
        touches: bool,
        f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>, &mut Residency<'_>) -> Result<()>,
    ) -> Result<()> {
        self.encoder_for(Kind::Compute, touches)?;
        let Some(open) = self.open.as_mut() else { unreachable!() };
        open.touched |= touches;
        let Encoder::Compute(e) = &open.encoder else { unreachable!() };
        let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
        f(e, &mut residency)
    }

    /// A graphics operation in a render pass (and encoder) of its own.
    fn render_op(&mut self, r: &MetalRasterizer, bindings: Option<&MetalBindingVersion>, buffers: &[Option<&dyn ResourceImpl>], op: RenderOp<'_>, push: &[u8]) -> Result<()> {
        let touches = render_touches(r, bindings, buffers);
        if self.open.is_some() && self.hazard {
            self.barriers_emitted += 1;
        }
        self.close();
        let fence = if touches { Some(&*self.gpu.fence) } else { None };
        let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
        r.encode_pass(&self.cb, &mut residency, bindings, op, push, fence)
    }
}
