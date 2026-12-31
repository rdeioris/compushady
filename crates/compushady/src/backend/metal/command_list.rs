//! Command lists on Metal (spec §6): one `MTLCommandBuffer` per list, committed at submit, with
//! one encoder per run of consecutive compute (or blit, or acceleration structure) operations,
//! one render encoder per render pass (`BeginRender` to `EndRender`), and a render encoder of its
//! own for every graphics operation outside a pass (over the pipeline's baked targets).
//!
//! Hazards:
//! - Resources created by the device use Metal's tracked hazard mode: Metal orders their uses
//!   between encoders and command buffers itself, and compute encoders dispatch serially. Only a
//!   hazard inside a blit or acceleration structure encoder needs a new encoder.
//! - Resources placed in a heap are untracked. Every encoder that touches one waits for its
//!   queue's fence (`Queue::fence`) when it opens and updates it when it ends, so it runs after
//!   every earlier encoder that touched one, in this list or in a list submitted before on the
//!   queue. That covers the hazards between encoders and between lists of one queue (the
//!   submit-time fix-ups add nothing).
//!   Inside a compute encoder a hazard on such a resource is a `memoryBarrierWithScope`. Operations
//!   on bindless pipelines may reach any resource: they count as touching untracked ones, unless
//!   they have a declaration (`CommandList::heap_accesses`, `CommandListImpl::set_declared`):
//!   the core then tracks the declared resources like slot bindings, and the operation touches
//!   untracked resources only if a slot holds one. Residency stays complete either way: every
//!   bindless slot's resource is made resident with `useResource` (plan 2026-12-04-bindless-gaps
//!   Q4: Metal has no descriptor heaps, and declarations never shrink residency).
//! - A render pass's encoder always waits for the fence when it opens (its draws are not known
//!   yet) and updates it when the pass ends if a target, an index buffer or a draw of the pass
//!   touched an untracked resource (a bindless draw counts unless the pass is tracked,
//!   `RenderPassImpl::untracked` false: every bindless draw of it was declared). Hazards inside
//!   a pass are refused by the core.
//!
//! Timestamps (spec §3.3, Q5) are samples at encoder boundaries: a timestamp takes the end of the
//! encoder before it (every encoder after the list's first timestamp carries a speculative end
//! sample), or the start of the next one when no encoder came before it since the last
//! timestamp. Two timestamps with nothing between share one blit encoder that only carries them.
//! Metal overlaps encoders that share no resource, so from the list's first timestamp on its
//! encoders are chained on the device fence (each updates it and waits for it): a timestamp
//! follows the work recorded before it. Resolves run in a trailing command buffer (see
//! `timestamps`); a list without timestamps has one command buffer and no chain.
//!
//! Queues (spec 2026-12-02-async-queues §6.3): fences and Metal's hazard tracking do not order
//! queues, so a list waits for the other queues' events (`Queue::event`) that the core asks
//! for. A wait in a command buffer holds only the commands after it, and the list's encoders are
//! recorded before its submit knows its waits: so a list's first command buffer starts with a
//! wait for its own gate (`Gate`), which the submit opens from the CPU when there is nothing to
//! wait for, else from a command buffer on `Gpu::sync` that waits for the other queues first.
//! The list's last command buffer then signals the list's number on its queue's event. The
//! value covers every earlier list of the queue, as a fence does, because a queue's command
//! buffers complete, and signal, in commit order: the completed handlers and `push_recent` rely
//! on it too. Making each list wait for the previous number before signalling its own made a
//! stream of small lists about 5 times slower on an M2 Pro (Task 6 report), so it is not done.

use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use block2::RcBlock;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;

use super::compute::{MetalBindingVersion, MetalCompute, MetalRayTracer};
use super::rasterizer::{IndexBinding, MetalRasterizer, RenderOp, VertexBinding, VertexBindings, index_type};
use super::raytracing::{Buffer, MetalAccel, MetalTlasInstances, PendingTlas};
use super::resource::{MetalResource, is_untracked};
use super::timestamps::{self, Attachment, ListSamples, MetalTimestamps, Planned, Sample};
use super::{Committed, Gate, Gpu, MetalFence, Place, command_buffer_error, keep_failure, no_seqs};
use crate::backend::{BarrierImpl, QueueIndex, BlasGeometryImpl, CommandListImpl, FenceImpl, GroupCmd, Op, RecordedBindings, RenderPassImpl, ResourceImpl, TimestampRun, TimestampsImpl};
use crate::render_pass::Load;
use crate::scratch::{ListScratch, PatchSlots};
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
    Render,
}

enum Encoder {
    Compute(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>),
    Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
    Accel(Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>),
    /// The encoder of the open render pass.
    Render(Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>),
}

/// The encoder operations are appended to.
struct Open {
    encoder: Encoder,
    /// It waited for the device fence when it opened.
    waited: bool,
    /// An operation in it touches an untracked resource: it updates the fence when it ends.
    touched: bool,
    /// Its speculative end sample (buffer index, sample), once the list has seen a timestamp.
    end_sample: Option<(usize, u32)>,
    /// A tile function resolved an integer target (`MetalCommandList::resolve_sample_zero`).
    tiled: bool,
}

impl Open {
    fn kind(&self) -> Kind {
        match self.encoder {
            Encoder::Compute(_) => Kind::Compute,
            Encoder::Blit(_) => Kind::Blit,
            Encoder::Accel(_) => Kind::Accel,
            Encoder::Render(_) => Kind::Render,
        }
    }

    /// The command encoder protocol of the encoder.
    fn encoder(&self) -> &ProtocolObject<dyn MTLCommandEncoder> {
        match &self.encoder {
            Encoder::Compute(e) => ProtocolObject::from_ref(&**e),
            Encoder::Blit(e) => ProtocolObject::from_ref(&**e),
            Encoder::Accel(e) => ProtocolObject::from_ref(&**e),
            Encoder::Render(e) => ProtocolObject::from_ref(&**e),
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
            Encoder::Render(e) => {
                if self.touched {
                    // A pass that resolved an integer target in a tile function wrote it there.
                    let stages = if self.tiled { MTLRenderStages::Fragment | MTLRenderStages::Tile } else { MTLRenderStages::Fragment };
                    e.updateFence_afterStages(fence, stages);
                }
                e.endEncoding();
            }
        }
    }
}

pub(crate) struct MetalCommandList {
    gpu: Arc<Gpu>,
    /// The physical queue the list runs on (`QueueKind as usize`).
    queue: QueueIndex,
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// The places of `cb` and `trailing` among the queue's unsubmitted command buffers.
    _places: (Place, Option<Place>),
    /// The gate `cb` waits for before its first encoder (until submit or drop).
    gate: Option<Gate>,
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
    /// The next pipeline operation has a declaration (`set_declared`): a bindless pipeline
    /// does not count as touching untracked resources.
    declared: bool,
    /// The open pass is untracked (`RenderPassImpl::untracked`): some bindless draw of it has
    /// no declaration.
    pass_untracked: bool,
    keep: Vec<Retained<ProtocolObject<dyn MTLResource>>>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingTlas>,
    /// Scratch memory of the list's acceleration structure builds.
    accel_scratch: ListScratch<Buffer>,
    /// dispatch_rays_indirect's 256-byte patch slots (spec 2026-12-02 §4.3).
    patches: PatchSlots<Buffer>,
    barriers_emitted: usize,
    /// Between `BeginRender` and `EndRender`: draws go to the pass's encoder.
    in_pass: bool,
    /// The open pass's integer colour targets resolved to sample zero by a tile function as
    /// it ends (Metal resolves no integer format itself): see `resolve_sample_zero`.
    tile_resolves: Vec<TileResolve>,
    /// The open pass's colour formats, which a tile pipeline names.
    pass_formats: Vec<MTLPixelFormat>,
    /// The index buffer of the open pass.
    index: Option<IndexBinding>,
    /// The vertex buffers of the open pass.
    vertex: VertexBindings,
    /// The occlusion queries of the pass (`Op::ResetQuery` before it opens): where each one's
    /// result goes when the pass ends. Query `i` of the list counts at `8 * i` of `visibility`.
    queries: Vec<(Buffer, u32)>,
    /// The open pass's visibility result buffer.
    visibility: Option<Buffer>,
    /// The open debug groups, outermost first: encoders are labelled with the innermost.
    groups: Vec<String>,
    /// The timestamp samples of the list.
    samples: ListSamples,
    /// Encoders opened so far (`debug_encoder_count`).
    encoders: usize,
    /// The end sample of the last encoder closed, while no encoder opened after it (review I-5).
    last_end: Option<(usize, u32)>,
    /// The trailing command buffer and the event it waits for, made at the list's first
    /// timestamp or resolve: `commandBuffer` can block on a full queue, which must not happen in
    /// `submit` under the core's device lock.
    trailing: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, Retained<ProtocolObject<dyn MTLSharedEvent>>)>,
    /// The core's id of the list (`set_list_id`): a failure names it (review I-3).
    list_id: u64,
    /// The number of the last group event recorded (`debug_group`).
    last_seq: u32,
    /// The last group event number at each encoder's open and close, in encoder order: one entry
    /// per `note_encoder`, so they line up with the encoder statuses of a failure (review I-4).
    seqs: Vec<(u32, u32)>,
}

// The command buffer and encoders are used by one thread at a time (CommandList is not Sync).
unsafe impl Send for MetalCommandList {}

impl MetalCommandList {
    pub fn new(gpu: Arc<Gpu>, queue: QueueIndex) -> Result<Self> {
        // Command buffers run in commit order, not creation order: created here, committed at submit.
        // With breadcrumbs, a failure tells each encoder's execution status.
        let place = gpu.queues[queue].take_place()?;
        let q = &gpu.queues[queue].queue;
        let cb = new_command_buffer(|| {
            if gpu.breadcrumbs {
                let d = MTLCommandBufferDescriptor::new();
                d.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
                q.commandBufferWithDescriptor(&d)
            } else {
                q.commandBuffer()
            }
        })?;
        // Before any encoder: the waits for other queues, once the submit knows them.
        let gate = gpu.take_gate()?;
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate.0), gate.1);
        Ok(Self {
            gpu,
            queue,
            cb,
            _places: (place, None),
            gate: Some(gate),
            open: None,
            hazard: false,
            untracked_hazard: false,
            untracked_hazards: Vec::new(),
            split: false,
            declared: false,
            pass_untracked: false,
            keep: Vec::new(),
            tlas_builds: Vec::new(),
            accel_scratch: ListScratch::new(crate::scratch::cap(), 256),
            patches: PatchSlots::new(256),
            barriers_emitted: 0,
            in_pass: false,
            tile_resolves: Vec::new(),
            pass_formats: Vec::new(),
            index: None,
            vertex: Default::default(),
            queries: Vec::new(),
            visibility: None,
            groups: Vec::new(),
            samples: ListSamples::default(),
            encoders: 0,
            last_end: None,
            trailing: None,
            list_id: 0,
            last_seq: 0,
            seqs: Vec::new(),
        })
    }

    /// Make the trailing command buffer (see `trailing`), once.
    fn ensure_trailing(&mut self) -> Result<()> {
        if self.trailing.is_none() {
            let place = self.gpu.queues[self.queue].take_place()?;
            let event = self.gpu.device.newSharedEvent().ok_or_else(|| Error::Backend("unable to create a Metal shared event".into()))?;
            let cb = new_command_buffer(|| self.gpu.queues[self.queue].queue.commandBuffer())?;
            self.trailing = Some((cb, event));
            self._places.1 = Some(place);
        }
        Ok(())
    }

    /// An encoder was just opened (compute, blit, accel, render, flush or carrier).
    fn note_encoder(&mut self) {
        self.encoders += 1;
        self.last_end = None;
        // Only a failure's report reads them (breadcrumbs).
        if self.gpu.breadcrumbs {
            self.seqs.push((self.last_seq, self.last_seq));
        }
    }

    /// End the open encoder (updating the fence if it touched untracked resources), keeping its
    /// end sample for a timestamp that follows (review I-5).
    fn close(&mut self) {
        if let Some(open) = self.open.take() {
            self.last_end = open.end_sample;
            open.end(&self.gpu.queues[self.queue].fence);
            if let Some(s) = self.seqs.last_mut() {
                s.1 = self.last_seq;
            }
        }
    }

    /// Open an encoder of `kind`, waiting for the fence first when it will touch untracked
    /// resources, with the samples the list's timestamps need.
    fn begin(&mut self, kind: Kind, touches: bool) -> Result<()> {
        if kind == Kind::Render {
            return Err(Error::Backend("render encoders open with a render pass".into()));
        }
        let fence = &*self.gpu.queues[self.queue].fence;
        let planned = self.samples.plan(&self.gpu);
        // After a timestamp, encoders are chained on the fence (module docs).
        let chained = self.samples.seen;
        let touches = touches || chained;
        // A pass descriptor sampling at the encoder's start and end, or the plain encoder (in a
        // pool: see `new_encoder`).
        macro_rules! open {
            ($descriptor:ty, $with:ident, $plain:expr) => {
                match &planned {
                    Some(Planned { attachment: a, .. }) => {
                        let d = <$descriptor>::new();
                        let s = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
                        s.setSampleBuffer(Some(&a.buffer));
                        unsafe {
                            s.setStartOfEncoderSampleIndex(a.start);
                            s.setEndOfEncoderSampleIndex(a.end);
                        }
                        self.cb.$with(&d)
                    }
                    None => $plain,
                }
            };
        }
        let encoder = objc2::rc::autoreleasepool(|_| match kind {
            Kind::Compute => {
                let e = open!(MTLComputePassDescriptor, computeCommandEncoderWithDescriptor, self.cb.computeCommandEncoder())
                    .ok_or_else(|| Error::Backend("unable to create a Metal compute encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Ok(Encoder::Compute(e))
            }
            Kind::Blit => {
                let e = open!(MTLBlitPassDescriptor, blitCommandEncoderWithDescriptor, self.cb.blitCommandEncoder()).ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Ok(Encoder::Blit(e))
            }
            Kind::Accel => {
                // The descriptor variant returns the encoder itself.
                let e = open!(MTLAccelerationStructurePassDescriptor, accelerationStructureCommandEncoderWithDescriptor, {
                    self.cb.accelerationStructureCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()))?
                });
                if touches {
                    e.waitForFence(fence);
                }
                Ok(Encoder::Accel(e))
            }
            Kind::Render => unreachable!(),
        })?;
        self.note_encoder();
        if let Some(p) = &planned {
            self.samples.opened(p);
        }
        let open = Open { encoder, waited: touches, touched: chained, end_sample: planned.and_then(|p| p.end), tiled: false };
        open.encoder().setLabel(self.encoder_label().as_deref());
        self.open = Some(open);
        Ok(())
    }

    /// A blit encoder that only carries samples: the pending timestamp at its start, and its end
    /// sample, returned. Apple GPUs sample no empty blit encoder: it fills 4 scratch bytes.
    fn carrier(&mut self) -> Result<Option<Sample>> {
        self.begin(Kind::Blit, false)?;
        let mut open = self.open.take().expect("begin opened an encoder");
        let Encoder::Blit(e) = &open.encoder else { unreachable!() };
        e.fillBuffer_range_value(&self.gpu.scratch, NSRange::new(0, 4), 0);
        let end = open.end_sample.take();
        open.end(&self.gpu.queues[self.queue].fence);
        Ok(end)
    }

    /// The label of a new encoder: the innermost open debug group.
    fn encoder_label(&self) -> Option<Retained<NSString>> {
        self.groups.last().map(|g| NSString::from_str(g))
    }

    /// The encoder of the open pass, when one is open.
    fn pass_encoder_open(&self) -> Option<&ProtocolObject<dyn MTLCommandEncoder>> {
        self.open.as_ref().filter(|o| self.in_pass && o.kind() == Kind::Render).map(Open::encoder)
    }

    /// The encoder for an operation of `kind`: the open one when it can take it,
    /// a new one otherwise.
    fn encoder_for(&mut self, kind: Kind, touches: bool) -> Result<()> {
        // Compute, blit and acceleration structure work would end the pass's encoder (the core
        // refuses it in a pass first).
        if self.in_pass {
            return Err(Error::Value("this operation cannot run inside a render pass".into()));
        }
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

/// An encoder from `make`, whose autoreleased reference is released before returning, for the same
/// reason as `new_command_buffer`'s: an encoder holds its command buffer. Without API validation
/// the encoder comes back with no autoreleased reference; with it (`MTL_DEBUG_LAYER=1`) it has
/// one, and a thread that dropped 512 recorded lists waited forever for its next command buffer.
pub(crate) fn new_encoder<T: Message>(what: &str, make: impl FnOnce() -> Option<Retained<T>>) -> Result<Retained<T>> {
    objc2::rc::autoreleasepool(|_| make()).ok_or_else(|| Error::Backend(format!("unable to create a Metal {what} encoder")))
}

/// A command buffer from `make`, whose autoreleased reference is released before returning: a
/// list dropped uncommitted (a reusable list after `finish`, a poisoned one) then frees its
/// command buffers, and their places in the queue, when it drops. Otherwise they lived as long
/// as the caller's autorelease pool, often the thread, and `commandBuffer` blocked once the
/// queue's 64 places were taken.
fn new_command_buffer(make: impl FnOnce() -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
    objc2::rc::autoreleasepool(|_| make()).ok_or_else(|| Error::Backend("unable to create a Metal command buffer".into()))
}

impl Drop for MetalCommandList {
    fn drop(&mut self) {
        // Dropped unsubmitted (or poisoned): end the encoder, the command buffer is never committed
        // and the scratch goes back to the device (a submitted list gave it back in `submit`).
        self.close();
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        self.gpu.give_back_scratch(chunks, None);
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(256)).into_chunks();
        self.gpu.give_back_patches(patches, None);
        // Never committed: its timestamp samples go back at once (a submitted list's go back
        // when its last command buffer completes).
        let samples = self.samples.take_chunks();
        if !samples.is_empty() {
            self.gpu.sample_pool.lock().unwrap().give_back(samples);
        }
        // Never committed: nothing waits for the gate.
        if let Some(gate) = self.gate.take() {
            self.gpu.give_back_gate(gate);
        }
    }
}

/// Visibility result offsets go up to 65528 on every family.
const MAX_PASS_QUERIES: usize = 8192;

/// Occlusion queries: 8 bytes a query, written by a copy after the pass that counted.
pub(crate) struct MetalQueries {
    pub results: Buffer,
}

// SAFETY: Metal buffers are used from any thread.
unsafe impl Send for MetalQueries {}
unsafe impl Sync for MetalQueries {}

impl crate::backend::QueriesImpl for MetalQueries {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn set_label(&self, label: &str) {
        self.results.setLabel(Some(&NSString::from_str(label)));
    }
}

fn queries_of(q: &dyn crate::backend::QueriesImpl) -> Result<&MetalQueries> {
    q.as_any().downcast_ref::<MetalQueries>().ok_or_else(|| Error::Value("Expected metal queries".into()))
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

/// Register a completed handler on `cb`: a failure marks the device lost (also when nobody
/// waits, review M-6), keeping its report first (with breadcrumbs: the encoders of `seqs`, the
/// list `list_id`, `trailing` for the list's trailing command buffer), then `then` runs. A
/// `Weak`, so the handler keeps no device alive.
///
/// `signal`: the event this command buffer signals and the value (set at commit). A failed
/// command buffer may not run its signal: the handler sets it, so that the lists waiting for it
/// (the queue's next list, other queues) still run, on a lost device.
fn on_completed(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    gpu: &Arc<Gpu>,
    seqs: Arc<Vec<(u32, u32)>>,
    list_id: u64,
    trailing: bool,
    signal: Option<(Retained<ProtocolObject<dyn MTLSharedEvent>>, Arc<AtomicU64>)>,
    then: impl Fn() + 'static,
) {
    let gpu = Arc::downgrade(gpu);
    let block = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        let cb = unsafe { cb.as_ref() };
        if cb.status() == MTLCommandBufferStatus::Error {
            if let (Some(g), Some(e)) = (gpu.upgrade(), cb.error()) {
                // The reports before the loss: whoever sees the loss finds them. Every failed
                // command buffer first (one committed earlier may have faulted, its handler still
                // to run), then this one.
                g.sweep_failures();
                keep_failure(&g, &e, &seqs, list_id, trailing);
                g.lost.lock().unwrap().get_or_insert_with(|| command_buffer_error(&e));
            }
            // A later list of the queue may have signalled a higher value already: only raised.
            if let Some((event, value)) = &signal {
                let value = value.load(Ordering::Acquire);
                if event.signaledValue() < value {
                    event.setSignaledValue(value);
                }
            }
        }
        then();
    });
    unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&block)) };
}

fn timestamps_of(q: &dyn TimestampsImpl) -> Result<&MetalTimestamps> {
    q.as_any().downcast_ref::<MetalTimestamps>().ok_or_else(|| Error::Value("Expected metal timestamps".into()))
}

/// A render pass descriptor samples at the start of its vertex stage and the end of its
/// fragment stage (a pass without draws samples both: task 6 spike).
pub(crate) fn sample_render(rpd: &MTLRenderPassDescriptor, a: &Attachment) {
    let s = unsafe { rpd.sampleBufferAttachments().objectAtIndexedSubscript(0) };
    s.setSampleBuffer(Some(&a.buffer));
    unsafe {
        s.setStartOfVertexSampleIndex(a.start);
        s.setEndOfVertexSampleIndex(timestamps::DONT_SAMPLE);
        s.setStartOfFragmentSampleIndex(timestamps::DONT_SAMPLE);
        s.setEndOfFragmentSampleIndex(a.end);
    }
}

fn accel(r: &dyn ResourceImpl) -> Result<&MetalAccel> {
    r.as_any().downcast_ref::<MetalAccel>().ok_or_else(|| Error::Value("Expected a metal acceleration structure".into()))
}

/// The identity of a resource (the tracker resolves views to their resource, as `args` is).
fn native_instances(i: &dyn crate::backend::TlasInstancesImpl) -> Result<&MetalTlasInstances> {
    i.as_any().downcast_ref::<MetalTlasInstances>().ok_or_else(|| Error::Value("Expected metal TLAS instances".into()))
}

fn address(r: &dyn ResourceImpl) -> usize {
    r as *const dyn ResourceImpl as *const () as usize
}

/// Whether a graphics operation touches untracked resources: targets, bindings, indirect buffers,
/// and anything for an undeclared bindless one.
fn render_touches(r: &MetalRasterizer, declared: bool, bindings: Option<&MetalBindingVersion>, buffers: &[Option<&dyn ResourceImpl>]) -> bool {
    r.targets_untracked() || (r.is_bindless() && !declared) || bindings.is_some_and(|b| b.untracked().0) || buffers.iter().flatten().any(|b| is_untracked(*b))
}

impl CommandListImpl for MetalCommandList {
    fn set_label(&mut self, label: &str) {
        self.cb.setLabel(Some(&NSString::from_str(label)));
    }

    fn debug_group(&mut self, cmd: GroupCmd<'_>) -> Result<()> {
        // Q6: inside a pass, groups go to the pass's encoder; outside, to the command buffer,
        // after the open encoder ends (an encoder cannot span a command buffer group's edge).
        let seq = match cmd {
            GroupCmd::Push { name, seq } => {
                let s = NSString::from_str(name);
                match self.pass_encoder_open() {
                    Some(e) => e.pushDebugGroup(&s),
                    None => {
                        self.close();
                        self.cb.pushDebugGroup(&s);
                    }
                }
                self.groups.push(name.to_string());
                seq
            }
            GroupCmd::Pop { seq } => {
                match self.pass_encoder_open() {
                    Some(e) => e.popDebugGroup(),
                    None => {
                        self.close();
                        self.cb.popDebugGroup();
                    }
                }
                self.groups.pop();
                seq
            }
            GroupCmd::Marker { name, seq } => {
                let s = NSString::from_str(name);
                match &self.open {
                    Some(open) => open.encoder().insertDebugSignpost(&s),
                    None => {
                        self.cb.pushDebugGroup(&s);
                        self.cb.popDebugGroup();
                    }
                }
                seq
            }
        };
        // After the open encoder ended (outside a pass): the event belongs to the encoders that
        // follow, or to the open one (a marker, a group inside a pass). A command buffer group
        // with no encoder open is no encoder: Metal does not list it, so it has no entry.
        self.last_seq = seq;
        Ok(())
    }

    fn set_list_id(&mut self, id: u64) {
        self.list_id = id;
    }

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

    fn set_declared(&mut self, declared: bool) {
        self.declared = declared;
    }

    fn full_barrier(&mut self) -> Result<()> {
        // The next operation starts a new encoder: Metal orders tracked resources between
        // encoders, and the fence covers untracked ones when it touches them. (The core never
        // puts one inside a pass; it would end the pass's encoder.)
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
        self.declared = false;
        result
    }

    fn submit(mut self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool, waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        // A failure nobody waited on (the completed handler recorded it): the device is lost.
        if let Some(reason) = self.gpu.lost.lock().unwrap().clone() {
            return Err(Error::DeviceLost { reason, report: None });
        }
        // Tracked resources need no fix-ups, and every encoder touching an untracked one waits
        // for the fence the previous lists updated.
        self.close();
        // A timestamp at the end of the list: its encoder.
        if self.samples.pending_start.is_some() {
            self.carrier()?;
        }
        // Samples or resolves: a trailing command buffer resolves them once the list's own has
        // completed (its completed handler signals the event the trailing one waits for).
        let trailing = if self.samples.needs_trailing() {
            // Made before the device lock was taken (`ensure_trailing`).
            let (cb, event) = self.trailing.take().ok_or_else(|| Error::Backend("a Metal list with timestamps has no trailing command buffer".into()))?;
            cb.setLabel(self.cb.label().as_deref());
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
            self.samples.encode_trailing(&cb, &self.gpu.queues[self.queue].fence)?;
            Some((cb, event))
        } else {
            None
        };
        // The waits for other queues (spec 2026-12-02-async-queues §6.3): a command buffer on
        // `sync` waits for each, then opens the gate. Made before anything is taken from the list,
        // so a failure leaves it to `Drop`.
        let mut events = waits.iter().map(|&(q, value)| Ok((self.gpu.queues.get(q).ok_or_else(|| Error::Backend(format!("no Metal queue {q}")))?.event.clone(), value))).collect::<Result<Vec<_>>>()?;
        // And the shared fences this queue waits for (`Queue::wait_shared`).
        events.extend(self.gpu.external_waits(self.queue));
        let head = if events.is_empty() { None } else { Some(new_command_buffer(|| self.gpu.sync.commandBuffer())?) };
        let gate = self.gate.take().ok_or_else(|| Error::Backend("a Metal list submitted twice".into()))?;
        match &head {
            None => {
                gate.0.setSignaledValue(gate.1);
                self.gpu.give_back_gate(gate);
            }
            Some(head) => {
                for (event, value) in &events {
                    head.encodeWaitForEvent_value(ProtocolObject::from_ref(&**event), *value);
                }
                head.encodeSignalEvent_value(ProtocolObject::from_ref(&*gate.0), gate.1);
                // Back once signalled; a failed wait opens the gate (the device is lost).
                let pool = Arc::downgrade(&self.gpu);
                let block = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    let cb = unsafe { cb.as_ref() };
                    if cb.status() == MTLCommandBufferStatus::Error && gate.0.signaledValue() < gate.1 {
                        gate.0.setSignaledValue(gate.1);
                    }
                    if let Some(g) = pool.upgrade() {
                        g.give_back_gate(gate.clone());
                    }
                });
                unsafe { head.addCompletedHandler(RcBlock::as_ptr(&block)) };
            }
        }
        // Kept until the last command buffer completes; then the samples go back to the pool.
        let keep = std::mem::take(&mut self.keep);
        let samples = std::sync::Mutex::new(self.samples.take_chunks());
        let pool = Arc::downgrade(&self.gpu);
        // The list's number, taken at its commit: its last command buffer signals it.
        let number = Arc::new(AtomicU64::new(0));
        let signal = Some((self.gpu.queues[self.queue].event.clone(), number.clone()));
        let release = move || {
            let _ = &keep;
            let samples = std::mem::take(&mut *samples.lock().unwrap());
            if let Some(g) = pool.upgrade()
                && !samples.is_empty()
            {
                g.sample_pool.lock().unwrap().give_back(samples);
            }
        };
        // The numbers of the list's encoders, for a failure's report (the trailing command
        // buffer's encoders carry none).
        // Without breadcrumbs nothing reads them: no allocation per list.
        let seqs = if self.gpu.breadcrumbs { Arc::new(std::mem::take(&mut self.seqs)) } else { no_seqs() };
        let list_id = self.list_id;
        match &trailing {
            Some((cb, event)) => {
                let event = event.clone();
                on_completed(&self.cb, &self.gpu, seqs.clone(), list_id, false, None, move || event.setSignaledValue(1));
                on_completed(cb, &self.gpu, no_seqs(), list_id, true, signal, release);
            }
            None => on_completed(&self.cb, &self.gpu, seqs.clone(), list_id, false, signal, release),
        }
        // A failure sweeps them (breadcrumbs only), in commit order.
        if self.gpu.breadcrumbs {
            let main = Committed { cb: self.cb.clone(), seqs: seqs.clone(), list_id, trailing: false };
            let after = trailing.as_ref().map(|(cb, _)| Committed { cb: cb.clone(), seqs: no_seqs(), list_id, trailing: true });
            self.gpu.note_committed(self.queue, std::iter::once(main).chain(after));
        }
        let value = {
            let queue = &self.gpu.queues[self.queue];
            let _q = self.gpu.queue_lock.hold();
            let _guard = queue.lock.lock().unwrap();
            let value = queue.submitted.fetch_add(1, Ordering::Relaxed) + 1;
            number.store(value, Ordering::Release);
            // No encoder is open: after the list's work (module docs).
            let last = trailing.as_ref().map_or(&self.cb, |(cb, _)| cb);
            last.encodeSignalEvent_value(ProtocolObject::from_ref(&*queue.event), value);
            if let Some(head) = &head {
                head.commit();
            }
            self.cb.commit();
            if let Some((cb, _)) = &trailing {
                cb.commit();
            }
            value
        };
        // A commit does not fail part-way: the scratch is free once this command buffer completes.
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        self.gpu.give_back_scratch(chunks, Some(self.cb.clone()));
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(256)).into_chunks();
        self.gpu.give_back_patches(patches, Some(self.cb.clone()));
        // `Device::submit` holds the core's device state lock across this call (not only the
        // commit above), so hand-offs happen in submission order: the TLASes now reference
        // these BLASes, in recording order.
        for b in self.tlas_builds.drain(..) {
            b.apply();
        }
        // The list is done when its trailing command buffer is; its own reports its loss.
        let gpu = self.gpu.clone();
        Ok(Arc::new(match trailing {
            Some((cb, _)) => MetalFence { cb, first: Some(self.cb.clone()), seqs, list_id, queue: self.queue, value, gpu },
            None => MetalFence { cb: self.cb.clone(), first: None, seqs, list_id, queue: self.queue, value, gpu },
        }))
    }

    fn debug_barrier_count(&self) -> usize {
        self.barriers_emitted
    }

    fn debug_scratch_bytes(&self) -> u64 {
        self.accel_scratch.held()
    }

    fn prepare_timestamp(&mut self) -> Result<()> {
        // The samples this timestamp may need (a pending start and its encoder's end, or a
        // carrier), taken now so that an exhausted pool refuses it before anything is recorded.
        self.samples.reserve(&self.gpu, 2)?;
        self.ensure_trailing()
    }

    fn write_timestamp(&mut self, q: &dyn TimestampsImpl, index: u32) -> Result<()> {
        let store = timestamps_of(q)?.store.clone();
        self.samples.seen = true;
        // A timestamp ends the current encoder (spec §3.3): the open encoder's speculative end
        // sample, or the last closed encoder's, whatever closed it (review I-5). The open one
        // joins the fence chain, so the next encoder runs after it.
        if let Some(open) = self.open.as_mut() {
            open.touched = true;
        }
        self.close();
        if let Some(end) = self.last_end.take() {
            self.samples.map(store, index, end);
            return Ok(());
        }
        if self.samples.pending_start.is_some() {
            // Two timestamps with nothing between: one blit encoder carries both.
            let end = self.carrier()?.ok_or_else(|| Error::Backend("the timestamp encoder has no end sample".into()))?;
            self.samples.map(store, index, end);
            return Ok(());
        }
        self.samples.pending_start = Some((store, index));
        Ok(())
    }

    fn resolve_timestamps(&mut self, q: &dyn TimestampsImpl, runs: &[TimestampRun], dst: &dyn ResourceImpl) -> Result<()> {
        let store = timestamps_of(q)?.store.clone();
        let dst_buf = resource(dst)?.buffer.clone().ok_or_else(|| Error::Value("resolve_timestamps writes into a Buffer".into()))?;
        // A pending start sample needs its encoder before the resolve can name it.
        if self.samples.pending_start.is_some() {
            self.close();
            self.carrier()?;
        }
        // Encoded in the trailing command buffer (see `timestamps`).
        self.ensure_trailing()?;
        self.samples.defer(store, runs, dst_buf, is_untracked(dst));
        Ok(())
    }

    fn debug_encoder_count(&self) -> usize {
        self.encoders
    }

    fn debug_encoder_numbers(&self) -> Vec<(u32, u32)> {
        self.seqs.clone()
    }
}

impl MetalCommandList {
    fn record_op(&mut self, op: Op<'_>) -> Result<()> {
        match op {
            Op::Dispatch { pipeline: p, bindings, groups, push, offsets } => {
                let c = compute(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let touches = self.undeclared(c.is_bindless()) || v.untracked().0;
                self.compute_op(touches, |enc, residency| c.encode_dispatch(enc, residency, v, groups, push, offsets))
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push, offsets } => {
                let c = compute(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let touches = self.undeclared(c.is_bindless()) || v.untracked().0 || is_untracked(args);
                // Memory barriers order shader accesses, not the fetch of indirect arguments:
                // arguments written earlier in the open encoder need a new one.
                self.split |= self.untracked_hazards.contains(&address(args));
                self.compute_op(touches, |enc, residency| c.encode_dispatch_indirect(enc, residency, v, args, offset, push, offsets))
            }
            Op::DispatchRays { pipeline: p, bindings, size, push, offsets } => {
                // The RayTracer is emulated by a compute pipeline (see `shaders::rt_emulation`).
                let rt = (p.as_ref() as &dyn Any).downcast_ref::<MetalRayTracer>().ok_or_else(|| Error::Value("Expected a metal RayTracer".into()))?;
                let v = version(bindings)?;
                let touches = self.undeclared(rt.compute().is_bindless()) || v.untracked().0;
                self.compute_op(touches, |enc, residency| rt.encode_rays(enc, residency, v, size, push, offsets))
            }
            Op::DispatchRaysIndirect { pipeline: p, bindings, args, offset, push, offsets } => {
                let rt = (p.as_ref() as &dyn Any).downcast_ref::<MetalRayTracer>().ok_or_else(|| Error::Value("Expected a metal RayTracer".into()))?;
                let v = version(bindings)?;
                let args_buffer = resource(args)?.buffer.clone().ok_or_else(|| Error::Value("indirect arguments must be in a Buffer".into()))?;
                let gpu = self.gpu.clone();
                let (_, slot, slot_offset) = self.patches.next(|n| gpu.take_patch(n))?;
                let slot = slot.clone();
                // The patch kernel reads the arguments as a shader: an untracked (heap) buffer
                // written earlier in the encoder is ordered by the memory barrier the tracker's
                // barrier brings, so no split is needed (spec 2026-12-02 §4.3).
                let touches = self.undeclared(rt.compute().is_bindless()) || v.untracked().0 || is_untracked(args);
                self.compute_op(touches, |enc, residency| rt.encode_rays_indirect(enc, residency, v, &args_buffer, offset, &slot, slot_offset as usize, push, offsets))
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push, offsets } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                self.draw_op(r, v, &[], RenderOp::Draw { vertices, instances, first_vertex, first_instance }, push, offsets)
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let op = RenderOp::DrawIndirect { args, offset, draw_count, stride, count: count.is_some() };
                self.draw_op(r, v, &[Some(args), count.map(|c| c.0)], op, push, offsets)
            }
            Op::DispatchMesh { pipeline: p, bindings, groups, push, offsets } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                self.draw_op(r, v, &[], RenderOp::Mesh { groups }, push, offsets)
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let op = RenderOp::MeshIndirect { args, offset, draw_count, stride, count: count.is_some() };
                self.draw_op(r, v, &[Some(args), count.map(|c| c.0)], op, push, offsets)
            }
            Op::DrawIndexed { pipeline: p, bindings, indices, instances, first_index, base_vertex, first_instance, push, offsets } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                self.pass_draw(r, v, &[], RenderOp::DrawIndexed { indices, instances, first_index, base_vertex, first_instance }, push, offsets)
            }
            Op::DrawIndexedIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                let v = version(bindings)?;
                let op = RenderOp::DrawIndexedIndirect { args, offset, draw_count, stride, count: count.is_some() };
                self.pass_draw(r, v, &[Some(args), count.map(|c| c.0)], op, push, offsets)
            }
            Op::BeginRender { pass } => self.begin_render(pass),
            Op::EndRender => {
                if !self.in_pass {
                    return Err(Error::Value("end_render without a render pass".into()));
                }
                self.resolve_sample_zero()?;
                // Ends the pass's encoder (updating the fence if the pass touched untracked resources).
                self.close();
                self.in_pass = false;
                self.index = None;
                self.vertex = Default::default();
                self.store_queries()
            }
            Op::SetViewport(v) => {
                let enc = self.pass_encoder()?;
                enc.setViewport(MTLViewport { originX: v.x as f64, originY: v.y as f64, width: v.width as f64, height: v.height as f64, znear: v.min_depth as f64, zfar: v.max_depth as f64 });
                Ok(())
            }
            Op::SetScissor(r) => {
                let enc = self.pass_encoder()?;
                enc.setScissorRect(MTLScissorRect { x: r.x as usize, y: r.y as usize, width: r.width as usize, height: r.height as usize });
                Ok(())
            }
            // The core refuses it first (`Capabilities::shading_rate` is false).
            Op::SetShadingRate(_) => Err(Error::Unsupported("Metal has no shading rates".into())),
            Op::SetDepthBounds(..) => Err(Error::Unsupported("Metal has no depth bounds test".into())),
            Op::ResetQuery { queries, index } => {
                if self.queries.len() == MAX_PASS_QUERIES {
                    return Err(Error::Unsupported(format!("more than {MAX_PASS_QUERIES} queries in a render pass on Metal")));
                }
                self.queries.push((queries_of(queries)?.results.clone(), index));
                Ok(())
            }
            Op::BeginQuery { queries, index } => {
                let results = &queries_of(queries)?.results;
                let slot = self.queries.iter().position(|(b, i)| *i == index && Retained::as_ptr(b) == Retained::as_ptr(results)).ok_or_else(|| Error::Value("the query is not of this render pass".into()))?;
                self.pass_encoder()?.setVisibilityResultMode_offset(MTLVisibilityResultMode::Counting, 8 * slot);
                Ok(())
            }
            Op::EndQuery { queries, index, views } => {
                let results = &queries_of(queries)?.results;
                // The query counted every view: nothing for the others.
                for i in index + 1..index + views {
                    let slot = self.queries.iter().position(|(b, j)| *j == i && Retained::as_ptr(b) == Retained::as_ptr(results)).ok_or_else(|| Error::Value("the query is not of this render pass".into()))?;
                    self.pass_encoder()?.setVisibilityResultMode_offset(MTLVisibilityResultMode::Counting, 8 * slot);
                }
                self.pass_encoder()?.setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, 0);
                Ok(())
            }
            Op::ResolveQueries { queries, first, count, dst, offset } => {
                let results = queries_of(queries)?.results.clone();
                let to = resource(dst)?.buffer.clone().ok_or_else(|| Error::Value("resolve_queries writes into a Buffer".into()))?;
                // After the copy that stored the results, maybe in the open blit encoder.
                self.split = true;
                let touches = is_untracked(dst);
                self.encoder_for(Kind::Blit, touches)?;
                let open = self.open.as_mut().unwrap();
                open.touched |= touches;
                let Encoder::Blit(e) = &open.encoder else { unreachable!() };
                unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&results, 8 * first as usize, &to, offset as usize, 8 * count as usize) };
                Ok(())
            }
            Op::SetBlendConstant([r, g, b, a]) => {
                self.pass_encoder()?.setBlendColorRed_green_blue_alpha(r, g, b, a);
                Ok(())
            }
            Op::SetIndexBuffer { buffer, offset, format } => {
                self.pass_encoder()?;
                let r = resource(buffer)?;
                let b = r.buffer.clone().ok_or_else(|| Error::Value("Expected a Buffer object".into()))?;
                self.index = Some(IndexBinding { buffer: b, offset: offset as usize, format: index_type(format), size: format.size() as usize, untracked: r.is_untracked() });
                Ok(())
            }
            Op::SetVertexBuffer { slot, buffer, offset } => {
                self.pass_encoder()?;
                let r = resource(buffer)?;
                let b = r.buffer.clone().ok_or_else(|| Error::Value("Expected a Buffer object".into()))?;
                self.vertex[slot as usize] = Some(VertexBinding { buffer: b, offset: offset as usize, untracked: r.is_untracked() });
                Ok(())
            }
            Op::Clear { pipeline: p, color, depth } => {
                let r = rasterizer(p.as_ref() as &dyn Any)?;
                self.render_op(r, None, &[], RenderOp::Clear { color, depth }, &[], &[])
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
            // A render pass with no draw: it loads the samples, keeps them and resolves them into
            // `dst` when it ends.
            Op::Resolve { src, dst } => {
                let s = resource(src)?.texture.clone().ok_or_else(|| Error::Value("resolve reads a texture".into()))?;
                let d = resource(dst)?.texture.clone().ok_or_else(|| Error::Value("resolve writes a texture".into()))?;
                let touches = is_untracked(src) || is_untracked(dst) || self.samples.seen;
                let rpd = MTLRenderPassDescriptor::new();
                let a = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
                a.setTexture(Some(&s));
                a.setResolveTexture(Some(&d));
                a.setLoadAction(MTLLoadAction::Load);
                a.setStoreAction(MTLStoreAction::StoreAndMultisampleResolve);
                if self.open.is_some() && self.hazard {
                    self.barriers_emitted += 1;
                }
                self.close();
                let planned = self.samples.plan(&self.gpu);
                if let Some(p) = &planned {
                    sample_render(&rpd, &p.attachment);
                }
                let enc = new_encoder("render", || self.cb.renderCommandEncoderWithDescriptor(&rpd))?;
                self.note_encoder();
                if let Some(p) = &planned {
                    self.samples.opened(p);
                }
                if touches {
                    enc.waitForFence_beforeStages(&self.gpu.queues[self.queue].fence, MTLRenderStages::Vertex | MTLRenderStages::Fragment);
                    enc.updateFence_afterStages(&self.gpu.queues[self.queue].fence, MTLRenderStages::Fragment);
                }
                enc.setLabel(self.encoder_label().as_deref());
                enc.endEncoding();
                self.last_end = planned.and_then(|p| p.end);
                Ok(())
            }
            Op::BuildTlas { tlas, instances, mode } => {
                let a = accel(tlas)?;
                let (chunk, offset) = self.scratch_region(a.scratch_size(mode))?;
                // BLASes and the TLAS are device objects (tracked); the instances are a buffer of this build.
                self.encoder_for(Kind::Accel, false)?;
                let Some(Open { encoder: Encoder::Accel(e), .. }) = &self.open else { unreachable!() };
                let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
                let pending = a.record_build_tlas(e, instances, &mut residency, &chunk, offset, mode)?;
                self.tlas_builds.push(pending);
                Ok(())
            }
            Op::BuildTlasFrom { tlas, instances, mode } => {
                let a = accel(tlas)?;
                let n = native_instances(instances)?;
                let (chunk, offset) = self.scratch_region(a.scratch_size(mode))?;
                // BLASes, the TLAS and the descriptor buffer are tracked (see `WriteTlasTransforms`).
                self.encoder_for(Kind::Accel, false)?;
                let Some(Open { encoder: Encoder::Accel(e), .. }) = &self.open else { unreachable!() };
                let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
                let pending = a.record_build_tlas_from(e, n, &mut residency, &chunk, offset, mode)?;
                self.tlas_builds.push(pending);
                Ok(())
            }
            Op::BuildClusters { .. } | Op::BuildClusterBlas { .. } => return Err(Error::Unsupported("cluster acceleration structures on this backend".into())),
            Op::BuildMicromap { .. } => return Err(Error::Unsupported("opacity micromaps on this backend".into())),
            Op::WriteTlasTransforms { instances, src, offset, first, count } => {
                let n = native_instances(instances)?;
                let src_buffer = resource(src)?.buffer.clone().ok_or_else(|| Error::Value("the source of write_tlas_transforms must be a Buffer".into()))?;
                let kernel = self.gpu.tlas_transforms()?;
                // Ordering holds by construction (spec 2026-12-03-gpu-tlas-transforms §5.4): the
                // descriptor buffer is an ordinary tracked buffer, so Metal orders this compute
                // encoder after the acceleration structure encoders that read it before (in this
                // command buffer and earlier ones) and before those that read it after. A placed
                // (untracked) `src` is handled as compute dispatches handle one: the encoder
                // waits for the device fence, or gets a memory barrier when it is reused. The M2
                // Pro runs a command buffer's encoders one after the other, so neither the tests
                // nor Metal's validation can show a mistake here: keep it right by construction.
                let touches = is_untracked(src);
                self.compute_op(touches, |enc, residency| {
                    enc.setComputePipelineState(&kernel);
                    let params = [first, count];
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&src_buffer), offset as usize, 0);
                        enc.setBuffer_offset_atIndex(Some(n.buffer()), 0, 1);
                        enc.setBytes_length_atIndex(std::ptr::NonNull::from(&params).cast(), std::mem::size_of_val(&params), 2);
                    }
                    let groups = MTLSize { width: count.div_ceil(64) as usize, height: 1, depth: 1 };
                    enc.dispatchThreadgroups_threadsPerThreadgroup(groups, MTLSize { width: 64, height: 1, depth: 1 });
                    let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**n.buffer());
                    residency.keep.push(r.retain());
                    Ok(())
                })
            }
            Op::BuildBlas { blas, geometry, mode } => {
                let a = accel(blas)?;
                let touches = geometry.iter().any(|g| match *g {
                    BlasGeometryImpl::Triangles { vertices, indices, .. } => is_untracked(vertices) || indices.is_some_and(is_untracked),
                    BlasGeometryImpl::Aabbs { aabbs, .. } => is_untracked(aabbs),
                });
                let (chunk, offset) = self.scratch_region(a.scratch_size(mode))?;
                self.encoder_for(Kind::Accel, touches)?;
                let open = self.open.as_mut().unwrap();
                open.touched |= touches;
                let Encoder::Accel(e) = &open.encoder else { unreachable!() };
                a.record_build_blas(e, geometry, &chunk, offset, mode)
            }
            Op::InitTexture { .. } => Err(Error::Unsupported("texture initialisation on Metal (textures need none)".into())),
        }
    }

    /// A scratch region for a build of `size` bytes: its chunk and offset. A region used earlier
    /// in the list (past the scratch cap) needs the builds before it finished: a new encoder
    /// (Metal orders the tracked chunk's uses between encoders).
    fn scratch_region(&mut self, size: u64) -> Result<(Buffer, usize)> {
        let gpu = self.gpu.clone();
        let (chunk, offset, barrier) = self.accel_scratch.region(size, |n| gpu.take_scratch(n))?;
        let (chunk, offset) = (chunk.clone(), offset as usize);
        self.split |= barrier;
        Ok((chunk, offset))
    }

    /// The encoder of the open render pass.
    fn pass_encoder(&self) -> Result<&ProtocolObject<dyn MTLRenderCommandEncoder>> {
        match &self.open {
            Some(Open { encoder: Encoder::Render(e), .. }) if self.in_pass => Ok(e),
            _ => Err(Error::Value("no open render pass".into())),
        }
    }

    /// Open a render pass (`Op::BeginRender`): one render encoder over its targets, with the
    /// viewport and scissor of the whole target and a zero blend constant.
    ///
    /// Metal needs no split around untracked operations (D3D12 segments): the pass's encoder
    /// always waits for the device fence and updates it when a draw touched an untracked resource
    /// (F8), which orders heap-placed and bindless work against the encoders around the pass.
    /// `pass.untracked` false (every bindless draw declared) lets its bindless draws count as
    /// tracked.
    fn begin_render(&mut self, pass: &RenderPassImpl<'_>) -> Result<()> {
        if self.in_pass {
            return Err(Error::Value("a render pass is already open".into()));
        }
        // Everything that can fail runs before the encoder exists.
        let rpd = MTLRenderPassDescriptor::new();
        let mut touches = false;
        let mut tile_resolves = Vec::new();
        let formats: Vec<MTLPixelFormat> =
            pass.color.iter().map(|c| resource(c.view.as_ref()).ok().and_then(|r| r.texture.as_ref()).map_or(MTLPixelFormat::Invalid, |t| t.pixelFormat())).collect();
        for (i, c) in pass.color.iter().enumerate() {
            let r = resource(c.view.as_ref())?;
            // A mip view is a texture view of its one level.
            let t = r.texture.as_ref().ok_or_else(|| Error::Value("render targets must be textures".into()))?;
            touches |= r.is_untracked();
            let a = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(i) };
            a.setTexture(Some(t));
            match c.load {
                Load::Load => a.setLoadAction(MTLLoadAction::Load),
                Load::Clear(c) => {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearColor(MTLClearColor { red: c[0] as f64, green: c[1] as f64, blue: c[2] as f64, alpha: c[3] as f64 });
                }
                Load::DontCare => a.setLoadAction(MTLLoadAction::DontCare),
            }
            let integer = c.view.info().texture.is_some_and(|t| t.format.is_integer());
            match c.resolve {
                // An integer target: Metal averages no integer format, so a tile function
                // copies each pixel's sample zero out of tile memory as the pass ends.
                Some(dst) if integer => {
                    let d = resource(dst.as_ref())?;
                    let dt = d.texture.clone().ok_or_else(|| Error::Value("a resolve target must be a texture".into()))?;
                    if !dt.usage().contains(MTLTextureUsage::ShaderWrite) {
                        return Err(Error::Unsupported("resolving an integer target into a texture shaders cannot write".into()));
                    }
                    touches |= d.is_untracked();
                    let format = c.view.info().texture.map(|t| t.format).expect("checked above");
                    tile_resolves.push(TileResolve { index: i, dst: dt, format, samples: t.sampleCount() });
                    a.setStoreAction(if c.store { MTLStoreAction::Store } else { MTLStoreAction::DontCare });
                }
                // Resolved as the pass ends: on Apple's GPUs the samples are averaged in tile
                // memory, and never written out unless the pass keeps them.
                Some(dst) => {
                    let d = resource(dst.as_ref())?;
                    let dt = d.texture.as_ref().ok_or_else(|| Error::Value("a resolve target must be a texture".into()))?;
                    touches |= d.is_untracked();
                    a.setResolveTexture(Some(dt));
                    a.setStoreAction(if c.store { MTLStoreAction::StoreAndMultisampleResolve } else { MTLStoreAction::MultisampleResolve });
                }
                None => a.setStoreAction(if c.store { MTLStoreAction::Store } else { MTLStoreAction::DontCare }),
            }
        }
        if let Some(d) = &pass.depth {
            let r = resource(d.view.as_ref())?;
            let t = r.texture.as_ref().ok_or_else(|| Error::Value("the depth target must be a texture".into()))?;
            touches |= r.is_untracked();
            let a = rpd.depthAttachment();
            a.setTexture(Some(t));
            match d.load {
                Load::Load => a.setLoadAction(MTLLoadAction::Load),
                Load::Clear(depth) => {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearDepth(depth as f64);
                }
                Load::DontCare => a.setLoadAction(MTLLoadAction::DontCare),
            }
            match d.resolve {
                // Each pixel's sample zero, as the pass ends (`resolves_depth_in_pass`).
                Some(dst) => {
                    let r = resource(dst.as_ref())?;
                    let rt = r.texture.as_ref().ok_or_else(|| Error::Value("a depth resolve target must be a texture".into()))?;
                    touches |= r.is_untracked();
                    a.setResolveTexture(Some(rt));
                    a.setDepthResolveFilter(MTLMultisampleDepthResolveFilter::Sample0);
                    a.setStoreAction(if d.store { MTLStoreAction::StoreAndMultisampleResolve } else { MTLStoreAction::MultisampleResolve });
                }
                None => a.setStoreAction(if d.store { MTLStoreAction::Store } else { MTLStoreAction::DontCare }),
            }
            // A depth-stencil target (or a depth view of one, which keeps its format) always has a
            // stencil attachment on the same texture, as its pipelines declare one; it is stored.
            if super::has_stencil(t.pixelFormat()) {
                let s = rpd.stencilAttachment();
                s.setTexture(Some(t));
                match d.stencil {
                    Load::Load => s.setLoadAction(MTLLoadAction::Load),
                    Load::Clear(v) => {
                        s.setLoadAction(MTLLoadAction::Clear);
                        s.setClearStencil(v as u32);
                    }
                    Load::DontCare => s.setLoadAction(MTLLoadAction::DontCare),
                }
                s.setStoreAction(MTLStoreAction::Store);
            }
        }
        if pass.views > 1 {
            // Multiview: a layered pass over the slices of its targets (2D arrays, or views of
            // that many slices), which the draws reach by vertex amplification.
            rpd.setRenderTargetArrayLength(pass.views as usize);
        }
        self.visibility = None;
        if !self.queries.is_empty() {
            let size = 8 * self.queries.len();
            let buffer = self.gpu.device.newBufferWithLength_options(size, MTLResourceOptions::StorageModePrivate).ok_or_else(|| Error::Backend("unable to create a Metal visibility result buffer".into()))?;
            rpd.setVisibilityResultBuffer(Some(&buffer));
            self.visibility = Some(buffer);
        }
        if self.open.is_some() && self.hazard {
            self.barriers_emitted += 1;
        }
        self.close();
        let planned = self.samples.plan(&self.gpu);
        if let Some(p) = &planned {
            sample_render(&rpd, &p.attachment);
        }
        // After a timestamp, the pass is chained on the fence (module docs).
        let touches = touches || self.samples.seen;
        let enc = new_encoder("render", || self.cb.renderCommandEncoderWithDescriptor(&rpd))?;
        self.note_encoder();
        if let Some(p) = &planned {
            self.samples.opened(p);
        }
        // The pass's draws are not known yet: wait for the fence in case one touches an untracked
        // resource (cheap when it is already updated).
        let mut stages = MTLRenderStages::Vertex | MTLRenderStages::Fragment;
        if self.gpu.device.supportsFamily(MTLGPUFamily::Metal3) {
            stages |= MTLRenderStages::Object | MTLRenderStages::Mesh;
        }
        enc.waitForFence_beforeStages(&self.gpu.queues[self.queue].fence, stages);
        enc.setLabel(self.encoder_label().as_deref());
        let (w, h) = (pass.width, pass.height);
        enc.setViewport(MTLViewport { originX: 0.0, originY: 0.0, width: w as f64, height: h as f64, znear: 0.0, zfar: 1.0 });
        enc.setScissorRect(MTLScissorRect { x: 0, y: 0, width: w as usize, height: h as usize });
        enc.setBlendColorRed_green_blue_alpha(0.0, 0.0, 0.0, 0.0);
        let tiled = !tile_resolves.is_empty();
        self.open = Some(Open { encoder: Encoder::Render(enc), waited: true, touched: touches, end_sample: planned.and_then(|p| p.end), tiled });
        self.in_pass = true;
        self.tile_resolves = tile_resolves;
        self.pass_formats = formats;
        self.pass_untracked = pass.untracked;
        self.index = None;
        self.vertex = Default::default();
        Ok(())
    }

    /// Copy the results of the pass that just ended to their queries: a pass has one
    /// visibility buffer, its queries may be of several objects.
    fn store_queries(&mut self) -> Result<()> {
        let queries = std::mem::take(&mut self.queries);
        let Some(counted) = self.visibility.take() else { return Ok(()) };
        self.encoder_for(Kind::Blit, false)?;
        let Some(Open { encoder: Encoder::Blit(e), .. }) = &self.open else { unreachable!() };
        for (i, (results, index)) in queries.iter().enumerate() {
            unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&counted, 8 * i, results, 8 * *index as usize, 8) };
        }
        Ok(())
    }

    /// The open pass's integer resolves (`tile_resolves`): for each, a tile function over every
    /// tile writes each pixel's sample zero into the destination. The samples never leave tile
    /// memory, as an averaged resolve's do not.
    fn resolve_sample_zero(&mut self) -> Result<()> {
        let resolves = std::mem::take(&mut self.tile_resolves);
        if resolves.is_empty() {
            return Ok(());
        }
        let formats = std::mem::take(&mut self.pass_formats);
        let Some(Open { encoder: Encoder::Render(enc), .. }) = self.open.as_ref() else {
            return Err(Error::Value("end_render without a render pass".into()));
        };
        let tile = MTLSize { width: enc.tileWidth(), height: enc.tileHeight(), depth: 1 };
        for r in &resolves {
            let pipeline = self.gpu.sample_zero_pipeline(r.index, r.format, &formats, r.samples)?;
            enc.setRenderPipelineState(&pipeline);
            unsafe { enc.setTileTexture_atIndex(Some(&r.dst), 0) };
            enc.dispatchThreadsPerTile(tile);
        }
        Ok(())
    }

    /// A draw: in the open pass, or in a render pass of its own over the pipeline's targets.
    fn draw_op(&mut self, r: &MetalRasterizer, bindings: &MetalBindingVersion, buffers: &[Option<&dyn ResourceImpl>], op: RenderOp<'_>, push: &[u8], offsets: &[u32]) -> Result<()> {
        if self.in_pass {
            self.pass_draw(r, bindings, buffers, op, push, offsets)
        } else {
            self.render_op(r, Some(bindings), buffers, op, push, offsets)
        }
    }

    /// Whether an operation on a pipeline that is `bindless` counts as touching untracked
    /// resources for that alone: without a declaration (`set_declared`).
    fn undeclared(&self, bindless: bool) -> bool {
        bindless && !self.declared
    }

    /// A draw in the open pass, on its encoder.
    fn pass_draw(&mut self, r: &MetalRasterizer, bindings: &MetalBindingVersion, buffers: &[Option<&dyn ResourceImpl>], op: RenderOp<'_>, push: &[u8], offsets: &[u32]) -> Result<()> {
        let indexed = matches!(op, RenderOp::DrawIndexed { .. } | RenderOp::DrawIndexedIndirect { .. });
        // The pipeline's baked targets are not drawn into: the pass's were counted at BeginRender.
        // In a tracked pass every bindless draw was declared.
        let touches = (r.is_bindless() && self.pass_untracked)
            || bindings.untracked().0
            || buffers.iter().flatten().any(|b| is_untracked(*b))
            || (indexed && self.index.as_ref().is_some_and(|i| i.untracked))
            || self.vertex.iter().flatten().any(|v| v.untracked);
        let index = if indexed { self.index.as_ref() } else { None };
        let Some(Open { encoder: Encoder::Render(enc), touched, .. }) = self.open.as_mut().filter(|_| self.in_pass) else {
            return Err(Error::Value("draws of a render pass need the pass open".into()));
        };
        let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
        r.encode_in_pass(enc, &mut residency, bindings, op, push, offsets, index, &self.vertex)?;
        *touched |= touches;
        Ok(())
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
    fn render_op(&mut self, r: &MetalRasterizer, bindings: Option<&MetalBindingVersion>, buffers: &[Option<&dyn ResourceImpl>], op: RenderOp<'_>, push: &[u8], offsets: &[u32]) -> Result<()> {
        if self.in_pass {
            return Err(Error::Value("this operation cannot run inside a render pass".into()));
        }
        let touches = render_touches(r, self.declared, bindings, buffers);
        if self.open.is_some() && self.hazard {
            self.barriers_emitted += 1;
        }
        self.close();
        let planned = self.samples.plan(&self.gpu);
        // After a timestamp, the pass is chained on the fence (module docs).
        let fence = if touches || self.samples.seen { Some(&*self.gpu.queues[self.queue].fence) } else { None };
        let mut residency = Residency { pending: &self.tlas_builds, keep: &mut self.keep };
        r.encode_pass(&self.cb, &mut residency, bindings, op, push, offsets, fence, self.groups.last().map(String::as_str), planned.as_ref().map(|p| &p.attachment))?;
        // The pass exists: count it, and let it carry the pending timestamp (review m-5). Its
        // number entry closes where it opened: no group event comes inside it.
        self.note_encoder();
        if let Some(p) = &planned {
            self.samples.opened(p);
        }
        // `encode_pass` ended its encoder: a timestamp that follows takes its end.
        self.last_end = planned.and_then(|p| p.end);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::*;

    const BINDLESS: &str = r#"
static const uint SLOTS = 2;
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> src = ResourceDescriptorHeap[2 * SLOTS + 0];
    RWStructuredBuffer<uint> dst = ResourceDescriptorHeap[2 * SLOTS + 1];
    dst[id.x] = src[id.x] + 1;
}
"#;

    const CLASSIC: &str = r#"
RWStructuredBuffer<uint> b : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b[id.x] = id.x; }
"#;

    /// Plan 2026-12-04-bindless-gaps 9.1: a declared bindless dispatch does not count as
    /// touching untracked resources, so it continues the compute encoder of a classic dispatch
    /// (which did not wait for the fence); an undeclared one is fenced (a new encoder).
    #[test]
    fn metal_declared_bindless_not_untracked() {
        if !shaders::dxc::available() {
            println!("skipped: DXC not available");
            return;
        }
        let Some(device) = Device::discover(BackendKind::Metal).ok().and_then(|d| d.into_iter().next()) else {
            println!("skipped: no Metal device");
            return;
        };
        let buffer = |words: u32| device.create_buffer(BufferDesc { size: words as u64 * 4, stride: 4, ..Default::default() }).unwrap();
        let (a, b, other) = (buffer(16), buffer(16), buffer(16));
        let classic = device.create_compute(&shaders::hlsl(CLASSIC, "main", "cs_6_0"), ComputeDesc { uav: &[&other], ..Default::default() }).unwrap();
        let bindless = device.create_compute(&shaders::hlsl(BINDLESS, "main", "cs_6_6"), ComputeDesc { uav: &[&a, &b], bindless: 2, ..Default::default() }).unwrap();
        for declared in [true, false] {
            let mut list = device.create_command_list().unwrap();
            list.dispatch(&classic, 1, 1, 1, &[]).unwrap();
            if declared {
                list.heap_accesses(&[]).unwrap();
            }
            list.dispatch(&bindless, 1, 1, 1, &[]).unwrap();
            assert_eq!(list.debug_encoder_count(), if declared { 1 } else { 2 }, "declared: {declared}");
            device.submit(list).unwrap().wait().unwrap();
        }
    }
}

/// An integer colour target the open pass resolves to sample zero in a tile function.
struct TileResolve {
    index: usize,
    dst: Retained<ProtocolObject<dyn MTLTexture>>,
    format: crate::Format,
    samples: usize,
}
