//! Command lists: many operations recorded and submitted as one unit, with the barriers between
//! them worked out from what each operation binds (spec
//! docs/superpowers/specs/2026-11-28-command-lists-design.md, §3 to §6).

use std::any::Any;
use std::sync::{Arc, MutexGuard};

use crate::accel::{AccelList, Built};
use crate::backend::{BarrierImpl, ClusterInputImpl, ClusterRefsImpl, ColorTargetImpl, CommandListImpl, CommandListImplDesc, ComputeImpl, CrossQueue, DepthTargetImpl, FenceImpl, GroupCmd, Op, QueueIndex, RayTracerImpl, RecordedBindings, RecordedImpl, RenderPassImpl, ResourceImpl, SamplerImpl, Wait};
use crate::bindings::{BindingTable, Bindings, Snapshot};
use crate::copy::ResolvedCopy;
use crate::fence::{Fence, GpuFuture};
use crate::groups::{GroupEvent, GroupLog, stored_name};
use crate::oplog::{LoggedOp, LoggedPass, PipeRef, RasterRef};
use crate::recorded::RecordedList;
use crate::render_pass::{DynamicOffsets, OpenPass, PassCommand, overlaps};
use crate::stamps::MAIN;
use crate::timestamps::Slot;
use crate::tracker::{Access, Barrier, DeviceState, KeyMap, KeySet, ListTracker, QueueOracle, ResourceKey, Stages, State, Sub, Transition, Use, subresource, view_subs};
use crate::{
    BackendKind, BindingClass, Blas, BlasGeometry, Buffer, BuildMode, Cluster, ClusterInput, ClusterRefs, Clusters, Compute, CopyRegion, DescriptorHeap, Device, DispatchMeshIndirect, DrawIndirect, Error, Format, HeapAccess, HeapType, IndexFormat, Load, Plane, QueueKind, Rasterizer,
    RayTracer, Rect, RenderPassDesc, Resource, Result, ShadingRate, Texture, TextureDimension, Tlas, TlasInstance, TlasInstances, Viewport, resource_key,
};

pub(crate) type Keep = Arc<dyn Any + Send + Sync>;

fn keep<T: ?Sized + Send + Sync + 'static>(a: Arc<T>) -> Keep {
    Arc::new(a)
}

/// GPU work recorded to be submitted at once with [`Device::submit`]. compushady inserts a
/// barrier only where two operations conflict, from what each one binds.
///
/// Each command uses the resources its pipeline is bound to when it is recorded (a later
/// `bind_*` only affects later commands). The list keeps everything it uses alive; dropping
/// it unsubmitted runs nothing.
///
/// # Render passes
///
/// [`begin_render`](Self::begin_render) and [`end_render`](Self::end_render) bracket a render
/// pass (spec docs/superpowers/specs/2026-11-28-render-passes-design.md, §3.2 and §4):
/// 1. Inside a pass only `draw*`, `dispatch_mesh*`, `set_viewport`, `set_scissor`,
///    `set_blend_constant` and `set_index_buffer` are allowed. Anything else (`dispatch`,
///    `dispatch_rays`, `dispatch_rays_indirect`, `copy`, `build_tlas`, `clear`, `barrier`, a nested `begin_render`) is an
///    `Error::Value`, and so is submitting a list with an open pass.
/// 2. A pass has up to 8 colour targets and an optional depth target (a depth format), all 2D
///    textures or views of one mip and one slice, of one size.
/// 3. Draws inside a pass go to its targets: the pipeline's target formats must equal the
///    pass's, in order.
/// 4. Draws outside a pass run in a pass of their own on the pipeline's baked targets, loading
///    and storing them; a pipeline with target formats only cannot draw there.
/// 5. Dynamic state lasts until the pass ends: viewport and scissor start as the whole target,
///    the blend constant as `[0; 4]`, and there is no index buffer until `set_index_buffer`.
/// 6. Indices are read from the index buffer's offset plus `first_index` indices, checked against
///    the buffer's size for direct draws; indirect indexed draws read
///    [`DRAW_INDEXED_INDIRECT_ARGS_SIZE`](crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE) bytes each.
///
/// Barriers: Vulkan and D3D12 allow none inside a pass, so the list gathers the uses of every
/// draw of the pass and puts all their barriers before it; the pass reaches the backend at
/// `end_render`. A draw that would need a barrier against an earlier draw of the same pass (a
/// UAV written by one and read by the next) is refused with `Error::Value`. Consecutive writes
/// to the pass's targets are ordered by the hardware and need nothing. A pass with a draw on a
/// descriptor heap or bindless slots is fenced as a whole: a full barrier before it, everything
/// unknown after it, unless every such draw has a declaration (see below).
///
/// # Heap and bindless operations
///
/// The tracker cannot see what a pipeline reaches through a descriptor heap or bindless slots.
/// Such an operation gets a full barrier before it and leaves every resource unknown after it
/// (and a list with one waits for every other queue), unless it has a declaration
/// ([`heap_accesses`](Self::heap_accesses) for the next one, [`set_heap_accesses`](Self::set_heap_accesses)
/// for all of them until [`clear_heap_accesses`](Self::clear_heap_accesses)): then its declared
/// resources, with its slot bindings, are tracked like any other operation's, and it gets only
/// the barriers they need, without splitting the list (D3D12) or waiting for every other queue.
/// The declaration is a promise: a resource the operation reaches through the heap without
/// declaring it is the caller's responsibility, and debug validation does not catch the race
/// (Vulkan synchronization validation does not track accesses through partially bound or
/// update-after-bind descriptors, and D3D12 GPU-based validation reported nothing for a
/// missing declaration either). Declarations of draws inside a render pass take effect at the pass's
/// start, with its other barriers.
pub struct CommandList {
    device: Device,
    /// The device's number for this list (from 1), for device-lost reports.
    id: u64,
    /// The queue kind the list is for, and its physical queue.
    kind: QueueKind,
    queue: QueueIndex,
    inner: Box<dyn CommandListImpl>,
    tracker: ListTracker,
    /// Every resource (the texture, for mip views) the list touched, by tracker key.
    resources: KeyMap<ResourceKey, Arc<dyn ResourceImpl>>,
    /// Descriptor heaps of the recorded pipelines: told about the submission.
    heaps: Vec<DescriptorHeap>,
    /// Pipelines, binding versions, views and samplers, kept alive until the work completes.
    keep: Vec<Keep>,
    /// The addresses of what `keep` holds: each object is kept once, however many operations use
    /// it. Kept objects stay alive, so an address cannot come back as another object.
    kept: KeySet<usize>,
    /// A backend call failed while recording: the backend list and the tracker may disagree,
    /// so nothing more can be recorded or submitted.
    poisoned: bool,
    /// The pipeline and the binding version `hold` kept last (by address, 0 for none): an
    /// operation repeating either keeps nothing new for it. Both stay in `keep`, so an address
    /// cannot be reused by another object while the list lives.
    last_pipeline: usize,
    last_bindings: usize,
    /// The last pipeline bindings snapshot taken: reused while the pipeline's stamp holds.
    snap: Option<SnapCache>,
    /// Scratch vectors, cleared and refilled by every operation: its uses, its barriers, and
    /// the barriers resolved for the backend (kept empty between operations, see `recycle`).
    uses: Vec<Use>,
    barriers: Vec<Barrier>,
    resolved: Vec<BarrierImpl<'static>>,
    /// The render pass between `begin_render` and `end_render`.
    pass: Option<OpenPass>,
    /// The acceleration structure builds recorded, and their submit-time checks.
    accel: AccelList,
    /// What `set_label` stored ("" without one).
    label: String,
    /// The open debug groups and their nesting rules.
    groups: GroupLog,
    /// The timestamp slots each `TimestampQueries` was written in this list.
    timestamps: Vec<ListTimestamps>,
    /// Resolve destinations the backend writes only after the list's work (Metal,
    /// `DeviceImpl::resolves_at_submit`): refused later in the list.
    resolved_late: KeySet<ResourceKey>,
    /// From `Device::create_reusable_command_list`: `finish` may close it for reuse.
    reusable: bool,
    /// A reusable list's operation log (spec 2026-12-02-reusable-command-lists §5.1): every
    /// successful recording call, to record the list again. Empty for one-shot lists.
    log: Vec<LoggedOp>,
    /// What the next operation on a heap or bindless pipeline reaches through the heap
    /// (`heap_accesses`): `Some(empty)` is a declaration too (nothing beyond its slots).
    declared_once: Option<Vec<(Resource, HeapAccess)>>,
    /// What every operation on a heap or bindless pipeline reaches through the heap, until
    /// replaced or cleared (`set_heap_accesses`).
    declared_sticky: Option<Vec<(Resource, HeapAccess)>>,
    /// The operation `run` records next has a declaration (for `CommandListImpl::set_declared`).
    op_declared: bool,
    /// The dynamic constant-buffer offsets of the following operations (`set_dynamic_offsets`).
    dynamic_offsets: DynamicOffsets,
    /// A one-shot call's list (`Device::one_shot`): with no offsets set, a pipeline's dynamic
    /// constant buffers are read at offset 0 (spec §4.2 "One-shot calls").
    zero_offsets: bool,
}

/// What a submission of a list needs once its recording is over: the device-state dependent
/// part of `submit` runs on it, once for a one-shot list and at every submission of a
/// recorded one.
pub(crate) struct SubmitParts {
    /// The physical queue the list runs on, and the list's kind.
    queue: QueueIndex,
    kind: QueueKind,
    tracker: ListTracker,
    resources: KeyMap<ResourceKey, Arc<dyn ResourceImpl>>,
    heaps: Vec<DescriptorHeap>,
    accel: AccelList,
    timestamps: Vec<ListTimestamps>,
}

impl SubmitParts {
    /// The physical queue the list runs on.
    pub(crate) fn queue(&self) -> QueueIndex {
        self.queue
    }

    /// The list's kind.
    pub(crate) fn kind(&self) -> QueueKind {
        self.kind
    }

    /// The list builds or updates an acceleration structure.
    pub(crate) fn has_builds(&self) -> bool {
        self.accel.has_builds()
    }
}

/// The slots one `TimestampQueries` was written in this list (committed at submit, Q2), with
/// the tag each write leaves.
struct ListTimestamps {
    written: Arc<crate::timestamps::Written>,
    local: Vec<Slot>,
}

/// `BeginRender` of `pass`.
fn begin_pass(inner: &mut dyn CommandListImpl, pass: &OpenPass) -> Result<()> {
    let color: Vec<ColorTargetImpl<'_>> = pass.color.iter().map(|(view, load, store, resolve)| ColorTargetImpl { view, load: *load, store: *store, resolve: resolve.as_ref() }).collect();
    let depth = pass.depth.as_ref().map(|(view, load, store, stencil, resolve)| DepthTargetImpl { view, load: *load, store: *store, stencil: *stencil, resolve: resolve.as_ref() });
    let rp = RenderPassImpl { color: &color, depth, width: pass.size.0, height: pass.size.1, samples: pass.samples, views: pass.views, shading_rate: pass.shading_rate_image.as_ref(), density_map: pass.density_map.as_ref(), untracked: pass.untracked };
    inner.record(Op::BeginRender { pass: &rp })
}

/// A pipeline's bindings as the list last recorded them: the backend's frozen bindings and the
/// uses they make, worked out once (the binding table is not kept, so a later bind of the
/// pipeline changes its table in place, as it did before the cache).
struct SnapCache {
    stamp: u64,
    stages: Stages,
    recorded: RecordedBindings,
    uses: Vec<Use>,
    /// The TLASes the uses read, with the BLASes seen (spec 2026-12-02-async-queues §4.5).
    tlases: Vec<(ResourceKey, Option<crate::tracker::TlasBlases>)>,
}

/// A resting resource a submission settled: its key, the subresources settled and its number
/// of subresources (what `DeviceState::commit_rest` takes).
pub(crate) type Rested = (ResourceKey, Vec<Sub>, u32);

/// A recorded list's settle tail, recorded and waiting for its submit (spec
/// 2026-12-08-native-adopt D11).
pub(crate) struct RestTail {
    list: Box<dyn CommandListImpl>,
    settled: Vec<Rested>,
}

/// What recording or submitting a poisoned list returns.
const POISONED: &str = "command list is unusable after an earlier backend error";

const _: () = {
    const fn send<T: Send>() {}
    send::<CommandList>();
};

impl Device {
    /// A new, empty command list.
    pub fn create_command_list(&self) -> Result<CommandList> {
        self.new_command_list(false)
    }

    /// A new, empty main command list, reusable (`CommandList::finish`) or not.
    pub(crate) fn new_command_list(&self, reusable: bool) -> Result<CommandList> {
        self.new_command_list_as(reusable, None, QueueKind::Main)
    }

    /// `new_command_list` with the id `id` (a replay of a recorded list keeps the list's id), or a
    /// new one, for a queue of `kind`.
    pub(crate) fn new_command_list_as(&self, reusable: bool, id: Option<u64>, kind: QueueKind) -> Result<CommandList> {
        self.alive()?;
        let mut inner = self.observe(self.inner.create_command_list(&CommandListImplDesc { reusable, kind }))?;
        let id = id.unwrap_or_else(|| self.lost.next_list_id());
        inner.set_list_id(id);
        let queue = self.queue_index(kind);
        Ok(CommandList {
            device: self.clone(),
            id,
            kind,
            queue,
            inner,
            tracker: ListTracker::on(queue),
            resources: KeyMap::default(),
            heaps: Vec::new(),
            keep: Vec::new(),
            kept: KeySet::default(),
            poisoned: false,
            last_pipeline: 0,
            last_bindings: 0,
            snap: None,
            uses: Vec::new(),
            barriers: Vec::new(),
            resolved: Vec::new(),
            pass: None,
            accel: AccelList::default(),
            label: String::new(),
            groups: GroupLog::new(self.lost.breadcrumbs),
            timestamps: Vec::new(),
            resolved_late: KeySet::default(),
            reusable,
            log: Vec::new(),
            declared_once: None,
            declared_sticky: None,
            op_declared: false,
            dynamic_offsets: DynamicOffsets::default(),
            zero_offsets: false,
        })
    }

    /// Submit `list` to the queue of its kind ([`CommandList::kind`]): the returned [`Fence`]
    /// completes when its work is done (and keeps what it uses alive until then). Each queue
    /// runs its lists in submission order; the core makes a list wait on the GPU for other
    /// queues' work on the resources it uses (spec 2026-12-02-async-queues §4.2).
    pub fn submit(&self, list: CommandList) -> Result<Fence> {
        self.submit_with(list, |_, _| Ok(()), |_, _| {})
    }

    /// `submit`, with `prepare` recording into the list and `finish` updating the device state
    /// under the device state lock (before the submit and after its commit, with the
    /// submission's fence value): what `prepare` reads from the state is still true when the
    /// list runs.
    pub(crate) fn submit_with(&self, list: CommandList, prepare: impl FnOnce(&DeviceState, &mut CommandList) -> Result<()>, finish: impl FnOnce(&mut DeviceState, u64)) -> Result<Fence> {
        self.submit_list(list, prepare, finish, None)
    }

    /// Submit `list`, a replay of a recorded list (spec §5.1): the device-lost table records it
    /// with the recorded list's `events` (the list has the recorded list's id), and the fence
    /// keeps `recorded` too.
    pub(crate) fn submit_replay(&self, list: CommandList, events: Arc<[(u32, GroupEvent)]>, recorded: Keep) -> Result<Fence> {
        self.submit_list(list, |_, _| Ok(()), |_, _| {}, Some((events, recorded)))
    }

    fn submit_list(
        &self,
        mut list: CommandList,
        prepare: impl FnOnce(&DeviceState, &mut CommandList) -> Result<()>,
        finish: impl FnOnce(&mut DeviceState, u64),
        replay: Option<(Arc<[(u32, GroupEvent)]>, Keep)>,
    ) -> Result<Fence> {
        if !list.device.same(self) {
            return Err(Error::Value("the command list was created by another device".into()));
        }
        self.alive()?;
        list.usable()?;
        if list.pass.is_some() {
            return Err(Error::Value("submit of a command list with an open render pass: call end_render first".into()));
        }
        list.groups.check_closed("submit")?;
        // Held across the backend submit: submissions and state updates happen in one order.
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        prepare(&state, &mut list)?;
        // Resources shared with another copy end the submission in COMMON (spec
        // 2026-12-08-native-adopt §4.2).
        let rested = list.rest(&state)?;
        let rest_queue = list.queue;
        let finish = move |state: &mut DeviceState, value: u64| {
            finish(state, value);
            for (key, subs, count) in rested {
                state.commit_rest(key, &subs, count, rest_queue, value);
            }
        };
        let CommandList { id, kind, queue, inner, tracker, resources, heaps, keep: mut kept, accel, timestamps, groups, label, .. } = list;
        let parts = SubmitParts { queue, kind, tracker, resources, heaps, accel, timestamps };
        let (shared, recorded) = replay.unzip();
        let (fence, read) = self.submit_parts(
            state,
            &parts,
            Some(inner),
            None,
            finish,
            |inner, fixups, full, waits| inner.expect("a one-shot list").submit(fixups, full, waits),
            |fence, submission| match shared {
                // A replay is registered as a submission of its recorded list, with its events: the
                // earliest-unfinished rule groups them (spec §6).
                Some(events) => self.lost.record(queue, kind, id, submission, label, events, fence),
                None => self.lost.record(queue, kind, id, submission, label, groups.into_events(), fence),
            },
        )?;
        let SubmitParts { resources, heaps, .. } = parts;
        kept.extend(resources.into_values().map(keep));
        kept.extend(heaps.into_iter().map(|h| Arc::new(h) as Keep));
        kept.extend(recorded);
        kept.extend(read);
        Ok(Fence::new(fence, queue, kept, &self.waits, &self.lost))
    }

    /// The part of a submission that depends on the device state, under its lock `state`
    /// (released on return), for the list `list` (the backend list of a one-shot list, `None`
    /// for a recorded list, whose body is `body`) on the physical queue `parts.queue`: the submit-time
    /// acceleration structure checks, the fix-ups from the device state to the list's entry
    /// states and the GPU waits on other queues (after a transition list on the main queue when
    /// the backend asks for one, spec 2026-12-02-async-queues §4.3), `backend` (with the list,
    /// the resolved fix-ups, whether a full barrier goes first, and the waits), then the state,
    /// build and timestamp commits, `finish` (with the fence value), `record` (with the fence
    /// and the submission's number, for device-lost reports), and the descriptor heaps'
    /// tracking (under the lock, review M-3: a later submission's fence never comes before an
    /// earlier one's). Returns the backend's fence, and what the fence must keep of the TLAS
    /// instances the list's builds read (their BLASes). What the backend and the hand-offs
    /// release (a TLAS's previous BLASes, whose `Drop` may wait for the GPU) drops after the
    /// lock (spec 2026-12-02-async-queues §4.9).
    #[allow(clippy::type_complexity)]
    pub(crate) fn submit_parts(
        &self,
        state: MutexGuard<'_, DeviceState>,
        parts: &SubmitParts,
        list: Option<Box<dyn CommandListImpl>>,
        body: Option<&dyn RecordedImpl>,
        finish: impl FnOnce(&mut DeviceState, u64),
        backend: impl FnOnce(Option<Box<dyn CommandListImpl>>, &[BarrierImpl<'_>], bool, &[Wait]) -> Result<Arc<dyn FenceImpl>>,
        record: impl FnOnce(&Arc<dyn FenceImpl>, u64),
    ) -> Result<(Arc<dyn FenceImpl>, Option<Keep>)> {
        let released = crate::backend::AfterLock::begin();
        let (fence, read, state) = self.submit_parts_locked(state, parts, list, body, finish, backend, record)?;
        drop(state);
        drop(released);
        Ok((fence, read))
    }

    /// `submit_parts` that gives the lock back on success, for more work under it (a recorded
    /// list's settle tail, spec 2026-12-08-native-adopt D11). The caller holds an
    /// [`AfterLock`](crate::backend::AfterLock) until after it releases the lock.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn submit_parts_locked<'s>(
        &self,
        mut state: MutexGuard<'s, DeviceState>,
        parts: &SubmitParts,
        list: Option<Box<dyn CommandListImpl>>,
        body: Option<&dyn RecordedImpl>,
        finish: impl FnOnce(&mut DeviceState, u64),
        backend: impl FnOnce(Option<Box<dyn CommandListImpl>>, &[BarrierImpl<'_>], bool, &[Wait]) -> Result<Arc<dyn FenceImpl>>,
        record: impl FnOnce(&Arc<dyn FenceImpl>, u64),
    ) -> Result<(Arc<dyn FenceImpl>, Option<Keep>, MutexGuard<'s, DeviceState>)> {
        let queue = parts.queue;
        // Locks the TLAS instances the list reads until the backend has the fence.
        let accel = parts.accel.check_submit()?;
        // BLASes read through a TLAS another submission rebuilt since recording (spec §4.5).
        let (mut extra, mut extra_resources) = parts.accel.stale_reads(&state)?;
        // BLASes builds from instances read at execution reference now, but were not recorded
        // as reading (spec 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not fenced"): an
        // extra read at the list's start, or a full barrier first where the list uses them
        // otherwise (its barriers for them were recorded without that read).
        let mut unseen_full = false;
        for (key, blas) in &accel.unseen {
            if state.is_settled(*key) {
                continue;
            }
            if parts.tracker.uses(*key) {
                unseen_full = true;
            } else if let Some(e) = extra.iter_mut().find(|e| e.0 == *key) {
                e.3.stages = e.3.stages.union(crate::accel::UNSEEN_BLAS_STAGES);
            } else {
                extra.push((*key, Sub::Whole, 1, State::new(Access::AccelRead, crate::accel::UNSEEN_BLAS_STAGES)));
                extra_resources.insert(*key, blas.clone());
            }
        }
        let fix = if self.inner.tracks_hazards() {
            crate::tracker::Fixups { barriers: Vec::new(), full: false, waits: Vec::new(), transitions: Vec::new() }
        } else {
            let receiver = list.as_deref().and_then(|l| l.as_any()).or_else(|| body.and_then(|b| b.as_any()));
            let mut oracle = Oracle { device: self, list: receiver, resources: &parts.resources, extra: &extra_resources, queue, done: [None; crate::stamps::QUEUES] };
            let fix = state.fixups_on(&parts.tracker, queue, &extra, &mut oracle, true);
            if fix.transitions.is_empty() {
                fix
            } else {
                self.transition_list(&mut state, &fix.transitions, &mut oracle)?;
                state.fixups_on(&parts.tracker, queue, &extra, &mut oracle, false)
            }
        };
        let resolved = resolve_with(&parts.resources, &extra_resources, &fix.barriers)?;
        // The TLAS instances' last user on another queue (one wait per queue, the latest value).
        let mut waits = fix.waits.clone();
        for (q, v) in accel.instance_waits(queue) {
            match waits.iter_mut().find(|w| w.0 == q) {
                Some(w) => w.1 = w.1.max(v),
                None => waits.push((q, v)),
            }
        }
        let full = fix.full || unseen_full;
        // Only a failure goes through the lost state: a fence the backend returned keeps what its
        // work uses, and a later wait reports a loss.
        let fence = match backend(list, &resolved, full, &waits) {
            Ok(fence) => fence,
            Err(e) => {
                drop(state);
                return self.lost.observe(Err(e));
            }
        };
        let value = fence.point().map_or_else(|| state.next_value(queue), |(_, v)| v);
        state.commit_on(&parts.tracker, full, queue, value, self.queues.decays(queue), &extra);
        state.clear_stored(queue);
        state.last_fence[queue] = Some(fence.clone());
        parts.accel.commit(&accel);
        let replaced = parts.accel.commit_blases(&mut state, &accel.held_blases());
        state.froze(parts.accel.frozen_written(), &fence);
        let read = accel.submitted(&fence);
        let read = if replaced.is_empty() { read } else { Some(Arc::new((read, replaced)) as Keep) };
        for t in &parts.timestamps {
            let mut w = t.written.slots.lock().unwrap_or_else(|e| e.into_inner());
            for (slot, local) in w.iter_mut().zip(&t.local) {
                if *local != Slot::Unwritten {
                    *slot = *local;
                }
            }
        }
        finish(&mut state, value);
        // Under the state lock (then the table's, the order `observe` takes them): the
        // in-flight table is in submission order, also with several submitting threads.
        record(&fence, self.lost.next_submission());
        for h in &parts.heaps {
            h.track(queue, &fence);
        }
        Ok((fence, read, state))
    }

    /// The settle tail of a recorded list (spec 2026-12-08-native-adopt D11), recorded under
    /// the device state lock before its body is submitted (the body's final states are fixed at
    /// recording): a list on the body's queue that returns every resting resource the body used
    /// to COMMON, from the body's final state. `None` when the body used none. Only its submit
    /// ([`submit_rest_tail`](Self::submit_rest_tail)) is left for after the body.
    pub(crate) fn prepare_rest_tail(&self, state: &DeviceState, parts: &SubmitParts) -> Result<Option<RestTail>> {
        if !state.any_resting(parts.tracker.keys()) {
            return Ok(None);
        }
        let keys: Vec<ResourceKey> = parts.tracker.used_keys().into_iter().filter(|k| state.is_resting(*k)).collect();
        let mut list = self.observe(self.inner.create_command_list(&CommandListImplDesc { reusable: false, kind: parts.kind }))?;
        let mut settled = Vec::with_capacity(keys.len());
        for key in keys {
            let r = parts.resources.get(&key).ok_or_else(|| Error::Backend("settle tail: a resource the list does not hold".into()))?;
            let states = parts.tracker.last_states(key);
            let rest = state.rest_target(key);
            if rest.is_some() && parts.queue != crate::stamps::MAIN {
                return Err(Error::Unsupported("a swapchain image, or a texture adopted as a render target, is used by main queue lists only".into()));
            }
            for (sub, from) in &states {
                self.observe(settle_to(list.as_mut(), r.as_ref(), *sub, *from, rest, parts.queue))?;
            }
            settled.push((key, states.into_iter().map(|(sub, _)| sub).collect(), parts.tracker.sub_count(key)));
        }
        Ok(Some(RestTail { list, settled }))
    }

    /// Submit the settle tail `tail` right after its recorded list's body, under the same
    /// device state lock: queue order puts it after the body, and a full barrier first orders
    /// its settles after the body's work. A failure is not observed here: the caller still
    /// holds the queue (`DeviceImpl::hold_queue`), and observes it once released.
    pub(crate) fn submit_rest_tail(&self, state: &mut DeviceState, parts: &SubmitParts, tail: RestTail) -> Result<Arc<dyn FenceImpl>> {
        let fence = tail.list.submit(&[], true, &[])?;
        let value = fence.point().map_or_else(|| state.next_value(parts.queue), |(_, v)| v);
        for (key, subs, count) in &tail.settled {
            state.commit_rest(*key, subs, *count, parts.queue, value);
        }
        state.last_fence[parts.queue] = Some(fence.clone());
        Ok(fence)
    }

    /// Submit a transition list on the main queue (spec 2026-12-02-async-queues §4.3): it
    /// moves `items` to the state of a new resource (`CommandListImpl::settle`), after waiting
    /// for their last writer and readers on other queues, under the device state lock.
    fn transition_list(&self, state: &mut DeviceState, items: &[Transition], oracle: &mut Oracle<'_>) -> Result<()> {
        let mut list = self.observe(self.inner.create_command_list(&CommandListImplDesc { reusable: false, kind: QueueKind::Main }))?;
        for (key, sub, from, holder, _) in items {
            let r = oracle.resource(*key).ok_or_else(|| Error::Backend("transition list: a resource the list does not hold".into()))?;
            self.observe(list.settle(r.as_ref(), *sub, *from, *holder))?;
        }
        let waits = state.transition_waits(items, oracle);
        let fence = self.observe(list.submit(&[], false, &waits))?;
        let value = fence.point().map_or_else(|| state.next_value(MAIN), |(_, v)| v);
        state.commit_transition(items, value);
        state.last_fence[MAIN] = Some(fence);
        self.queues.transition_lists.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// `submit` as a future.
    pub fn submit_async(&self, list: CommandList) -> GpuFuture {
        GpuFuture::from_result(self.submit(list))
    }

    /// A one-shot call: `record` one operation in a new list and submit it.
    pub(crate) fn one_shot(&self, record: impl FnOnce(&mut CommandList) -> Result<()>) -> Result<Fence> {
        let mut list = self.create_command_list()?;
        list.zero_offsets = true;
        record(&mut list)?;
        self.submit(list)
    }

    /// Wait for a synchronous one-shot call. Browsers cannot block: there the work is only queued
    /// (the queue runs it in order before any later readback).
    pub(crate) fn finish(fence: Fence) -> Result<()> {
        if cfg!(target_arch = "wasm32") { Ok(()) } else { fence.wait() }
    }
}

/// The backend command of a group event.
fn group_cmd(seq: u32, e: &GroupEvent) -> GroupCmd<'_> {
    match e {
        GroupEvent::Push(name) => GroupCmd::Push { name, seq },
        GroupEvent::Pop => GroupCmd::Pop { seq },
        GroupEvent::Marker(name) => GroupCmd::Marker { name, seq },
    }
}

/// Return `sub` of a resting `resource` from `from`, where a list on `queue` left it, to where
/// it rests: COMMON (`CommandListImpl::settle`), or the render target state `rest` names, a
/// barrier as any other (none when the list left it there).
fn settle_to(list: &mut dyn CommandListImpl, resource: &dyn ResourceImpl, sub: Sub, from: State, rest: Option<Access>, queue: QueueIndex) -> Result<()> {
    match rest {
        None => list.settle(resource, sub, from, queue),
        Some(access) if from.access == access => Ok(()),
        Some(access) => list.barriers(&[BarrierImpl { resource, sub, before: from, after: State::new(access, Stages::GRAPHICS), holder: queue }]),
    }
}

/// The barriers resolved to the resources the list holds (or `extra`: BLASes the fix-ups added).
fn resolve_with<'a>(resources: &'a KeyMap<ResourceKey, Arc<dyn ResourceImpl>>, extra: &'a KeyMap<ResourceKey, Arc<dyn ResourceImpl>>, barriers: &[Barrier]) -> Result<Vec<BarrierImpl<'a>>> {
    let mut out = Vec::new();
    for b in barriers {
        let r = resources.get(&b.key).or_else(|| extra.get(&b.key)).ok_or_else(|| Error::Backend("command list: a barrier on a resource the list does not hold".into()))?;
        out.push(BarrierImpl { resource: r.as_ref(), sub: b.sub, before: b.before, after: b.after, holder: b.holder });
    }
    Ok(out)
}

/// `resolve`, appending to `out`.
fn resolve_into<'a>(resources: &'a KeyMap<ResourceKey, Arc<dyn ResourceImpl>>, barriers: &[Barrier], out: &mut Vec<BarrierImpl<'a>>) -> Result<()> {
    for b in barriers {
        let r = resources.get(&b.key).ok_or_else(|| Error::Backend("command list: a barrier on a resource the list does not hold".into()))?;
        out.push(BarrierImpl { resource: r.as_ref(), sub: b.sub, before: b.before, after: b.after, holder: b.holder });
    }
    Ok(())
}

/// What the fix-ups ask the backend at submit: each queue's completed value (asked once), and
/// `DeviceImpl::cross_queue` for the receiving list.
struct Oracle<'a> {
    device: &'a Device,
    /// The receiving list as `Any` (`DeviceImpl::cross_queue`).
    list: Option<&'a dyn std::any::Any>,
    resources: &'a KeyMap<ResourceKey, Arc<dyn ResourceImpl>>,
    extra: &'a KeyMap<ResourceKey, Arc<dyn ResourceImpl>>,
    queue: QueueIndex,
    done: [Option<u64>; crate::stamps::QUEUES],
}

impl Oracle<'_> {
    fn resource(&self, key: ResourceKey) -> Option<&Arc<dyn ResourceImpl>> {
        self.resources.get(&key).or_else(|| self.extra.get(&key))
    }
}

impl QueueOracle for Oracle<'_> {
    fn completed(&mut self, queue: QueueIndex) -> u64 {
        *self.done[queue].get_or_insert_with(|| self.device.inner.completed(queue))
    }
    fn cross_queue(&mut self, key: ResourceKey, sub: Sub, before: State, from: QueueIndex, after: State) -> CrossQueue {
        match self.resource(key) {
            Some(r) => self.device.inner.cross_queue(self.list, r.as_ref(), sub, before, from, after, self.queue),
            None => CrossQueue::Same,
        }
    }
}

/// An empty vector for barriers resolved against other borrows, usually keeping the allocation
/// of `v` (the standard library collects in place when the element layout is the same).
fn recycle<'a, 'b>(mut v: Vec<BarrierImpl<'a>>) -> Vec<BarrierImpl<'b>> {
    v.clear();
    v.into_iter().map(|_| unreachable!("the vector is empty")).collect()
}

/// Add a use of subresource `sub` of `key` (`count`: its subresource count) to `uses`.
fn add_use(uses: &mut Vec<Use>, key: ResourceKey, sub: Sub, count: u32, access: Access, stages: Stages) {
    if let Some(u) = uses.iter_mut().find(|u| u.key == key && u.sub == sub) {
        // One resource in two places of one operation: the writing access wins, and reads
        // keep every kind (each must see the resource).
        if access.writes() && !u.state.access.writes() {
            u.state.access = access;
        } else if !access.writes() && !u.state.access.writes() {
            u.state.access = u.state.access.merge_reads(access);
        }
        u.state.stages = u.state.stages.union(stages);
    } else {
        uses.push(Use { key, sub, subs: count, state: State::new(access, stages) });
    }
}

/// A declaration's resources, owned (held by the list).
fn owned_accesses(uses: &[(&Resource, HeapAccess)]) -> Vec<(Resource, HeapAccess)> {
    uses.iter().map(|(r, a)| ((*r).clone(), *a)).collect()
}

/// The subresource a copy touches on `r` (spec §7): `Sub::Whole` for buffers and for textures
/// with a single subresource, else the one at `(mip, slice, plane)`.
fn copy_sub(r: &Arc<dyn ResourceImpl>, mip: u32, slice: u32, plane: Plane) -> Result<Sub> {
    let info = r.info();
    let Some(t) = info.texture else { return Ok(Sub::Whole) };
    if info.subresources() == 1 {
        return Ok(Sub::Whole);
    }
    let (plane_index, _) = t.format.resolve_plane(plane)?;
    Ok(Sub::Sub(subresource(mip, slice, plane_index, info.mips(), info.slices())))
}

impl CommandList {
    /// Name the list (capture tools, DRED, device-lost reports).
    pub fn set_label(&mut self, label: &str) {
        self.label = label.to_string();
        self.inner.set_label(label);
    }

    /// The queue kind the list was created for ([`Device::create_command_list_for`]).
    pub fn kind(&self) -> QueueKind {
        self.kind
    }

    /// The list's label ("" without one).
    #[doc(hidden)]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The name the backend's list has (tests: D3D12 private data; `None` elsewhere).
    #[doc(hidden)]
    pub fn debug_native_label(&self) -> Option<String> {
        self.inner.debug_native_label()
    }

    /// Record a deliberate validation error on `r` (tests, Vulkan only): the list cannot be
    /// submitted afterwards.
    #[doc(hidden)]
    pub fn debug_validation_error(&mut self, r: &Resource) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        self.inner.debug_validation_error(r.inner.as_ref())?;
        self.poisoned = true;
        Ok(())
    }

    /// Record two writes to `r` with no barrier between them (tests, Vulkan only): a
    /// synchronization hazard for the validation layer. The list cannot be submitted
    /// afterwards.
    #[doc(hidden)]
    pub fn debug_sync_hazard(&mut self, r: &Resource) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        self.inner.debug_sync_hazard(r.inner.as_ref())?;
        self.poisoned = true;
        Ok(())
    }

    /// Open a debug group (capture tools, validation messages, device-lost reports). Groups
    /// nest and a list must close every group it opens; inside a render pass, a group opened
    /// there must close there. On a lost device or an unusable list, nothing is recorded (the
    /// next fallible call reports it).
    pub fn push_group(&mut self, name: &str) {
        if self.usable().is_err() {
            return;
        }
        let seq = self.device.lost.next_seq();
        self.push_group_with(seq, name);
        if self.reusable {
            self.log.push(LoggedOp::PushGroup { seq, name: name.to_string() });
        }
    }

    /// `push_group` with the event number `seq` (a replay keeps the recorded numbers).
    pub(crate) fn push_group_with(&mut self, seq: u32, name: &str) {
        if self.usable().is_err() {
            return;
        }
        // Reports keep `MAX_GROUP_NAME` bytes; capture tools get the whole name (spec §5).
        self.groups.push(seq, stored_name(name));
        self.group_cmd(seq, GroupEvent::Push(name.to_string()));
    }

    /// Close the innermost debug group.
    pub fn pop_group(&mut self) -> Result<()> {
        self.usable()?;
        let lost = &self.device.lost;
        let seq = self.groups.pop(|| lost.next_seq())?;
        self.group_cmd(seq, GroupEvent::Pop);
        if self.reusable {
            self.log.push(LoggedOp::PopGroup { seq });
        }
        Ok(())
    }

    /// `pop_group` with the event number `seq`.
    pub(crate) fn pop_group_with(&mut self, seq: u32) -> Result<()> {
        self.usable()?;
        self.groups.pop(|| seq)?;
        self.group_cmd(seq, GroupEvent::Pop);
        Ok(())
    }

    /// A point marker (same rules as `push_group` on a lost device or an unusable list).
    pub fn marker(&mut self, name: &str) {
        if self.usable().is_err() {
            return;
        }
        let seq = self.device.lost.next_seq();
        self.marker_with(seq, name);
        if self.reusable {
            self.log.push(LoggedOp::Marker { seq, name: name.to_string() });
        }
    }

    /// `marker` with the event number `seq`.
    pub(crate) fn marker_with(&mut self, seq: u32, name: &str) {
        if self.usable().is_err() {
            return;
        }
        self.groups.marker(seq, name);
        self.group_cmd(seq, GroupEvent::Marker(name.to_string()));
    }

    /// Log `op` when `result` is a success and the list is reusable (a refused call records
    /// nothing, and logs nothing).
    fn logged(&mut self, result: Result<()>, op: impl FnOnce() -> LoggedOp) -> Result<()> {
        if result.is_ok() && self.reusable {
            self.log.push(op());
        }
        result
    }

    /// Record a pipeline operation with `record`, giving it where the pipeline's bindings
    /// snapshot comes from: `take`, the bindings now, whose stamp is `stamp`. A one-shot list
    /// leaves the snapshot to its cache; a reusable list takes it now and returns it for its log.
    fn snapped(&mut self, stamp: u64, take: &dyn Fn() -> Snapshot, record: impl FnOnce(&mut Self, u64, &dyn Fn() -> Snapshot) -> Result<()>) -> Result<Option<Snapshot>> {
        if !self.reusable {
            record(self, stamp, take)?;
            return Ok(None);
        }
        let snap = take();
        record(self, snap.stamp, &|| snap.clone())?;
        Ok(Some(snap))
    }

    /// Log the entry `op` makes of a snapshot `snapped` returned.
    fn log_snapped(&mut self, snap: Option<Snapshot>, op: impl FnOnce(Snapshot) -> LoggedOp) {
        if let Some(s) = snap {
            self.log.push(op(s));
        }
    }

    /// To the open pass's commands, or to the backend now (a failure poisons the list).
    fn group_cmd(&mut self, seq: u32, event: GroupEvent) {
        if let Some(pass) = self.pass.as_mut().filter(|p| !p.direct) {
            pass.commands.push(PassCommand::Group { seq, event });
            return;
        }
        if let Err(e) = self.inner.debug_group(group_cmd(seq, &event)) {
            self.poisoned = true;
            // The next fallible call reports the error; a loss becomes sticky now.
            let _ = self.device.observe::<()>(Err(e));
        }
    }

    /// A checked command of the open pass: to its commands, or to the backend now where the pass
    /// is `direct` (a failure poisons the list).
    fn pass_command(&mut self, c: PassCommand) -> Result<()> {
        let pass = self.pass.as_mut().expect("a pass is open");
        if !pass.direct {
            pass.commands.push(c);
            return Ok(());
        }
        let result = self.inner.record(c.op(pass));
        self.recorded(result)
    }

    /// What the backend said of an operation: a failure poisons the list, and a loss becomes
    /// sticky.
    fn recorded(&mut self, result: Result<()>) -> Result<()> {
        match result {
            Ok(()) => Ok(()),
            Err(e) => {
                self.poisoned = true;
                self.device.observe(Err(e))
            }
        }
    }

    /// The uses scratch vector, empty (give it back with `self.uses = uses`).
    fn take_uses(&mut self) -> Vec<Use> {
        let mut uses = std::mem::take(&mut self.uses);
        uses.clear();
        uses
    }

    /// Fails once a backend error poisoned the list.
    fn usable(&self) -> Result<()> {
        self.device.lost.check()?;
        if self.poisoned {
            return Err(Error::Backend(POISONED.into()));
        }
        Ok(())
    }

    /// Fails inside a render pass (spec §3.2 rule 1).
    fn not_in_pass(&self, what: &str) -> Result<()> {
        if self.pass.is_some() {
            return Err(Error::Value(format!("{what} inside a render pass: end the pass first")));
        }
        Ok(())
    }

    /// Refuse what lists of this kind cannot record (spec 2026-12-02-async-queues §3.2), before
    /// anything moves: the list stays usable.
    fn kind_allows(&self, what: &str, compute: bool, copy: bool) -> Result<()> {
        let ok = match self.kind {
            QueueKind::Main => true,
            QueueKind::Compute => compute,
            QueueKind::Copy => copy,
        };
        if !ok {
            return Err(Error::Value(format!("{what} on a {} command list: record it on a list for a queue that can run it", self.kind.name())));
        }
        Ok(())
    }

    /// Timestamps on this list (copy lists: with `Capabilities::copy_timestamps`; compute lists:
    /// where the compute queue can write them, `Queue::timestamp_period_ns` not 0).
    fn timestamps_allowed(&self, what: &str) -> Result<()> {
        if self.kind == QueueKind::Copy && !self.device.capabilities().copy_timestamps {
            return Err(Error::Value(format!("{what} on a copy command list of a device without Capabilities::copy_timestamps")));
        }
        if self.kind == QueueKind::Compute && self.device.queue(QueueKind::Compute).timestamp_period_ns() == 0.0 && self.device.capabilities().timestamps {
            return Err(Error::Value(format!("{what} on a compute command list: this device's compute queue cannot write timestamps")));
        }
        Ok(())
    }

    /// The open render pass, for what only a pass allows.
    fn open_pass(&mut self, what: &str) -> Result<&mut OpenPass> {
        self.pass.as_mut().ok_or_else(|| Error::Value(format!("{what} outside a render pass: call begin_render first")))
    }

    fn check_device(&self, device: &Device) -> Result<()> {
        if !self.device.same(device) {
            return Err(Error::Value("an object of another device in a command list".into()));
        }
        Ok(())
    }

    /// Add the uses of `r` to `uses`: a texture view adds one per subresource it shows, under
    /// its texture's key (`Sub::Whole` when it shows them all); a buffer view one of its whole
    /// buffer (ranges are not tracked apart).
    fn touch(&mut self, uses: &mut Vec<Use>, r: &Arc<dyn ResourceImpl>, access: Access, stages: Stages) {
        if let Some((parent, _)) = r.buffer_view_of() {
            if self.kept.insert(Arc::as_ptr(r) as *const () as usize) {
                self.keep.push(keep(r.clone()));
            }
            add_use(uses, resource_key(parent), Sub::Whole, parent.info().subresources(), access, stages);
            self.resources.entry(resource_key(parent)).or_insert_with(|| parent.clone());
            return;
        }
        let target = match r.view_of() {
            Some((parent, v)) => {
                // The view itself is what the backend binds: keep it too.
                if self.kept.insert(Arc::as_ptr(r) as *const () as usize) {
                    self.keep.push(keep(r.clone()));
                }
                let (key, count) = (resource_key(parent), parent.info().subresources());
                for sub in view_subs(v, parent.info()) {
                    add_use(uses, key, sub, count, access, stages);
                }
                parent.clone()
            }
            None => {
                add_use(uses, resource_key(r), Sub::Whole, r.info().subresources(), access, stages);
                r.clone()
            }
        };
        self.resources.entry(resource_key(&target)).or_insert(target);
    }

    /// An index or vertex buffer (no view) set in the open pass: its use added to the pass's.
    fn pass_buffer(&mut self, r: &Arc<dyn ResourceImpl>, access: Access) -> Result<()> {
        let u = Use { key: resource_key(r), sub: Sub::Whole, subs: r.info().subresources(), state: State::new(access, Stages::INDEX) };
        self.not_resolved_late(std::slice::from_ref(&u))?;
        self.resources.entry(u.key).or_insert_with(|| r.clone());
        self.pass.as_mut().unwrap().add_buffer_use(u)
    }

    /// The uses of a pipeline's bound resources (spec §5). A bound TLAS also reads the BLASes
    /// of its last build (spec 2026-12-02-async-queues §4.5), which `tlases` lists.
    fn binding_uses(&mut self, uses: &mut Vec<Use>, tlases: &mut Vec<(ResourceKey, Option<crate::tracker::TlasBlases>)>, table: &BindingTable, stages: Stages) {
        for (class, _, r) in table.iter() {
            let access = match class {
                BindingClass::Cbv => Access::Constant,
                BindingClass::Srv if r.is_acceleration_structure() => {
                    let key = resource_key(r);
                    let (local, blases) = self.tlas_blases(key);
                    if !local {
                        self.accel.note_read(key, blases.clone(), stages, self.tracker.ops());
                    }
                    self.blas_uses(uses, blases.as_ref(), stages);
                    tlases.push((key, blases));
                    Access::AccelRead
                }
                BindingClass::Srv => Access::ShaderRead,
                BindingClass::Uav => Access::Storage,
                BindingClass::Sampler => continue,
            };
            self.touch(uses, r, access, stages);
        }
    }

    /// `AccelRead` uses in `stages` of the BLASes a TLAS use reads, once per operation.
    fn blas_uses(&mut self, uses: &mut Vec<Use>, blases: Option<&crate::tracker::TlasBlases>, stages: Stages) {
        let Some(blases) = blases else { return };
        let mut state = self.device.state.lock().unwrap_or_else(|e| e.into_inner());
        state.promote_frozen();
        for (key, blas) in blases.iter() {
            // A frozen BLAS whose build is done: nothing to order, and the TLAS keeps it alive.
            if state.is_settled(*key) {
                continue;
            }
            // BLASes of one build are unique: pushed directly (a TLAS of thousands of
            // instances would make `add_use`'s search quadratic). A BLAS bound or read twice in
            // one operation merges as two reads.
            uses.push(Use { key: *key, sub: Sub::Whole, subs: 1, state: State::new(Access::AccelRead, stages) });
            self.resources.entry(*key).or_insert_with(|| blas.clone());
        }
    }

    /// The declared uses (`heap_accesses`, `set_heap_accesses`: their union) of the next
    /// operation, in `stages`, added to `uses`, when its pipeline reaches resources the tracker
    /// cannot see (`untracked`). Returns whether the operation has a declaration: then it is
    /// tracked like any other (no full barriers, nothing unknown after it), and `declared`
    /// consumes the one-shot one once it is recorded. Operations on other pipelines ignore
    /// declarations and leave them for the next heap or bindless one.
    ///
    /// `Read` is a shader read (a TLAS: an acceleration-structure read, with the BLASes of its
    /// last build, as a TLAS in a slot), `Write` and `ReadWrite` a storage access. A view declares
    /// its own subresources only (`touch`), and a resource also bound in a slot gets the merged
    /// access (`add_use`).
    fn declared_uses(&mut self, uses: &mut Vec<Use>, untracked: bool, stages: Stages) -> bool {
        if !untracked || (self.declared_once.is_none() && self.declared_sticky.is_none()) {
            return false;
        }
        // Taken out while `touch` borrows the list, then put back.
        let (once, sticky) = (self.declared_once.take(), self.declared_sticky.take());
        for (r, access) in once.iter().chain(sticky.iter()).flatten() {
            let r = &r.inner;
            let access = match access {
                HeapAccess::Read if r.is_acceleration_structure() => {
                    let key = resource_key(r);
                    let (local, blases) = self.tlas_blases(key);
                    if !local {
                        self.accel.note_read(key, blases.clone(), stages, self.tracker.ops());
                    }
                    self.blas_uses(uses, blases.as_ref(), stages);
                    Access::AccelRead
                }
                HeapAccess::Read => Access::ShaderRead,
                HeapAccess::Write | HeapAccess::ReadWrite => Access::Storage,
            };
            self.touch(uses, r, access, stages);
        }
        (self.declared_once, self.declared_sticky) = (once, sticky);
        self.op_declared = true;
        true
    }

    /// After an operation `declared_uses` found a declaration for (`declared`) was recorded:
    /// the one-shot declaration is used up.
    fn declared(&mut self, declared: bool) {
        if declared {
            self.declared_once = None;
        }
    }

    fn target_uses(&mut self, uses: &mut Vec<Use>, r: RasterRef<'_>) {
        for t in r.targets {
            self.touch(uses, t.backend_impl(), Access::ColorTarget, Stages::GRAPHICS);
        }
        if let Some(d) = r.depth_target {
            self.touch(uses, d.backend_impl(), Access::DepthTarget, Stages::GRAPHICS);
        }
    }

    fn resource_use(&mut self, uses: &mut Vec<Use>, r: &Resource, access: Access, stages: Stages) -> Result<()> {
        self.check_device(&r.device)?;
        self.touch(uses, &r.inner, access, stages);
        Ok(())
    }

    /// A pipeline's bindings as they are now, with their uses (in `stages`) added to `uses`
    /// (empty so far). The last snapshot is used again while `stamp` (the pipeline's stamp now)
    /// is the one it was taken at, so no bind came in between: its resources are already
    /// registered with the list.
    fn bindings_of(&mut self, stamp: u64, stages: Stages, take: &dyn Fn() -> Snapshot, uses: &mut Vec<Use>) -> RecordedBindings {
        let hit = match &self.snap {
            Some(s) if s.stamp == stamp && s.stages == stages => Some(s.tlases.clone()),
            _ => None,
        };
        if let Some(tlases) = hit
            && self.tlases_unchanged(&tlases, stages)
            && let Some(s) = &self.snap
        {
            uses.extend_from_slice(&s.uses);
            return s.recorded.clone();
        }
        let snap = take();
        let (mut cached, mut tlases) = self.snap.take().map(|s| (s.uses, s.tlases)).unwrap_or_default();
        cached.clear();
        tlases.clear();
        self.binding_uses(&mut cached, &mut tlases, &snap.table, stages);
        uses.extend_from_slice(&cached);
        self.snap = Some(SnapCache { stamp: snap.stamp, stages, recorded: snap.recorded.clone(), uses: cached, tlases });
        snap.recorded
    }

    /// The BLASes a use of TLAS `key` reads now: those of its last build in this list (`.0`
    /// true), else of its submitted build (spec 2026-12-02-async-queues §4.5).
    fn tlas_blases(&self, key: ResourceKey) -> (bool, Option<crate::tracker::TlasBlases>) {
        let state = &self.device.state;
        self.accel.tlas_blases(key, || state.lock().unwrap_or_else(|e| e.into_inner()).tlas_blases.get(&key).cloned())
    }

    /// The BLASes of the TLASes in `tlases` are still those a use reads now (the cache's uses
    /// hold them); each submitted build read is noted again for the submit-time check.
    fn tlases_unchanged(&mut self, tlases: &[(ResourceKey, Option<crate::tracker::TlasBlases>)], stages: Stages) -> bool {
        let mut reads = Vec::new();
        for (key, seen) in tlases {
            let (local, now) = self.tlas_blases(*key);
            let same = match (seen, &now) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            if !same {
                return false;
            }
            if !local {
                reads.push((*key, now));
            }
        }
        let ops = self.tracker.ops();
        for (key, seen) in reads {
            self.accel.note_read(key, seen, stages, ops);
        }
        true
    }

    /// Keep a recorded pipeline alive and remember its heap.
    fn hold<T: ?Sized + Send + Sync + 'static>(&mut self, pipeline: &Arc<T>, bindings: Option<RecordedBindings>, samplers: &[Arc<dyn SamplerImpl>], heap: Option<&DescriptorHeap>) {
        // An operation repeating the last pipeline (its samplers are the pipeline's) or the last
        // binding version needs nothing more kept for it; others are kept once (`kept`).
        let p = Arc::as_ptr(pipeline) as *const () as usize;
        if p != self.last_pipeline {
            self.last_pipeline = p;
            if self.kept.insert(p) {
                self.keep.push(keep(pipeline.clone()));
                self.keep.extend(samplers.iter().map(|s| keep(s.clone())));
            }
        }
        if let Some(b) = bindings {
            let v = Arc::as_ptr(&b) as *const () as usize;
            if v != self.last_bindings {
                self.last_bindings = v;
                if self.kept.insert(v) {
                    self.keep.push(b);
                }
            }
        }
        if let Some(h) = heap
            && !self.heaps.iter().any(|known| Arc::ptr_eq(&known.inner, &h.inner))
        {
            self.heaps.push(h.clone());
        }
    }

    /// Record `op` after the barriers `uses` need. `fenced`: the pipeline reaches resources
    /// the tracker cannot see (a heap or bindless slots) and the operation has no declaration
    /// (`heap_accesses`), so full barriers go around it.
    ///
    /// The tracker moves on before the backend calls, so any error from here on poisons the
    /// list (validation errors happen before and leave it usable).
    fn run(&mut self, uses: &[Use], fenced: bool, op: Op<'_>) -> Result<()> {
        self.run_with(uses, fenced, |inner| inner.record(op))
    }

    /// A validation error when `uses` reach a resolve destination that is written only after
    /// the list's work (`resolved_late`).
    fn not_resolved_late(&self, uses: &[Use]) -> Result<()> {
        // Empty on every backend but Metal: no hashing then.
        if !self.resolved_late.is_empty() && uses.iter().any(|u| self.resolved_late.contains(&u.key)) {
            return Err(Error::Value("this backend writes a resolve_timestamps destination when the list completes: it cannot be used later in the same list".into()));
        }
        Ok(())
    }

    /// `run` with a backend call in place of an operation.
    fn run_with(&mut self, uses: &[Use], fenced: bool, call: impl FnOnce(&mut dyn CommandListImpl) -> Result<()>) -> Result<()> {
        let declared = std::mem::take(&mut self.op_declared);
        self.not_resolved_late(uses)?;
        self.inner.set_declared(declared);
        let result = self.barriers_before(uses, fenced).and_then(|_| call(self.inner.as_mut()));
        match result {
            Ok(()) => {
                if fenced {
                    self.tracker.mark_unknown_after();
                }
                Ok(())
            }
            Err(e) => {
                self.poisoned = true;
                // A loss the backend reports while recording becomes sticky.
                self.device.observe(Err(e))
            }
        }
    }

    /// The tracker records `uses` as one operation, and the backend gets the barriers it needs
    /// (full barriers around a `fenced` one, see `run`).
    fn barriers_before(&mut self, uses: &[Use], fenced: bool) -> Result<()> {
        let mut full = false;
        if fenced {
            // The tracker's own count: before its first operation, `full_barrier` sets
            // leading_full and the submit fix-ups emit the barrier.
            let first = self.tracker.ops() == 0;
            self.tracker.full_barrier();
            if !first {
                self.inner.full_barrier()?;
                full = true;
            }
        }
        let mut barriers = std::mem::take(&mut self.barriers);
        barriers.clear();
        if self.tracker.record_into(uses, &mut barriers) && !full {
            self.inner.full_barrier()?;
        }
        let mut resolved = recycle(std::mem::take(&mut self.resolved));
        resolve_into(&self.resources, &barriers, &mut resolved)?;
        if !resolved.is_empty() {
            self.inner.barriers(&resolved)?;
        }
        self.resolved = recycle(resolved);
        self.barriers = barriers;
        Ok(())
    }

    /// This list's record of the slots of `q`, created (and `q` kept alive) on first use.
    fn list_timestamps(&mut self, q: &crate::TimestampQueries) -> &mut ListTimestamps {
        let i = match self.timestamps.iter().position(|t| Arc::ptr_eq(&t.written, &q.written)) {
            Some(i) => i,
            None => {
                self.timestamps.push(ListTimestamps { written: q.written.clone(), local: vec![Slot::Unwritten; q.count() as usize] });
                if self.kept.insert(Arc::as_ptr(&q.inner) as *const () as usize) {
                    self.keep.push(keep(q.inner.clone()));
                }
                self.timestamps.len() - 1
            }
        };
        &mut self.timestamps[i]
    }

    /// Metal encoders opened so far (tests); 0 elsewhere.
    #[doc(hidden)]
    pub fn debug_encoder_count(&self) -> usize {
        self.inner.debug_encoder_count()
    }

    /// D3D12 segments (each its own ExecuteCommandLists, around undeclared heap and bindless
    /// operations) holding work so far (tests); 0 elsewhere.
    #[doc(hidden)]
    pub fn debug_segment_count(&self) -> usize {
        self.inner.debug_segment_count()
    }

    /// The last group event number at each Metal encoder's open and close so far, one entry per
    /// encoder (tests); empty elsewhere.
    #[doc(hidden)]
    pub fn debug_encoder_numbers(&self) -> Vec<(u32, u32)> {
        self.inner.debug_encoder_numbers()
    }

    /// Record a timestamp in slot `index`: when the work recorded before it has finished (and
    /// the work after it may start). Not inside a render pass. compushady adds no barrier for
    /// it; use them in pairs around passes (spec §3.1 "Precision"). On Metal, a list's first
    /// timestamp follows only the encoder open when it is written, so write it before the work
    /// you measure. On Metal it is an `Error::Value` (the list stays usable) when the device's
    /// timestamp sample pool is exhausted.
    pub fn write_timestamp(&mut self, queries: &crate::TimestampQueries, index: u32) -> Result<()> {
        let result = self.write_timestamp_now(queries, index);
        self.logged(result, || LoggedOp::WriteTimestamp { queries: queries.clone(), index })
    }

    fn write_timestamp_now(&mut self, queries: &crate::TimestampQueries, index: u32) -> Result<()> {
        self.usable()?;
        self.not_in_pass("write_timestamp")?;
        self.timestamps_allowed("write_timestamp")?;
        self.check_device(&queries.device)?;
        if index >= queries.count() {
            return Err(Error::Value(format!("timestamp slot {index} is outside the {} slots", queries.count())));
        }
        // Validation in the backend: it records nothing, so an error leaves the list usable.
        self.inner.prepare_timestamp()?;
        self.list_timestamps(queries);
        if let Err(e) = self.inner.write_timestamp(queries.inner.as_ref(), index) {
            self.poisoned = true;
            return self.device.observe(Err(e));
        }
        self.list_timestamps(queries).local[index as usize] = Slot::by(self.kind);
        // A write of the slot: later uses on other queues wait for it (spec 2026-12-02-async-queues §5).
        self.tracker.slot_use(queries.written.key(), queries.count(), index..index + 1, true);
        Ok(())
    }

    /// Write slots `range` as consecutive little-endian u64 ticks into `buffer` at `offset` (a
    /// multiple of 8). A slot counts as written only when an earlier operation of this list wrote
    /// it, or a list that wrote it was submitted before this call was recorded; any other slot
    /// resolves to 0, including one written by a list submitted after this call. `buffer` is a
    /// Default or Readback buffer: the GPU cannot write Upload buffers on every backend (Q21).
    /// Later operations reading `buffer` get a barrier, as after a copy into it. On Metal the
    /// ticks are written when the list completes (its fence): there, any later use of `buffer`
    /// in the same list is an `Error::Value`. Uses the list cannot see are not refused: a
    /// resource aliasing `buffer` in a heap, or `buffer` reached through a descriptor heap or
    /// bindless slots, reads its old contents there.
    ///
    /// Slots written on another queue are waited for. A copy list resolves only slots copy lists
    /// wrote last (and unwritten ones), and main and compute lists only slots main or compute
    /// lists wrote last: anything else is an `Error::Value` that leaves the list usable, on every
    /// backend (D3D12 resolves each query heap type only on its own list types).
    pub fn resolve_timestamps(&mut self, queries: &crate::TimestampQueries, range: std::ops::Range<u32>, buffer: &Buffer, offset: u64) -> Result<()> {
        let result = self.resolve_timestamps_now(queries, range.clone(), buffer, offset);
        self.logged(result, || LoggedOp::ResolveTimestamps { queries: queries.clone(), range, buffer: buffer.clone(), offset })
    }

    /// `resolve_timestamps`: the written runs are decided now, from the slots written so far
    /// (at every replay of a recorded list, spec §4.1).
    fn resolve_timestamps_now(&mut self, queries: &crate::TimestampQueries, range: std::ops::Range<u32>, buffer: &Buffer, offset: u64) -> Result<()> {
        self.usable()?;
        self.not_in_pass("resolve_timestamps")?;
        self.timestamps_allowed("resolve_timestamps")?;
        self.check_device(&queries.device)?;
        self.check_device(&buffer.device)?;
        if !buffer.info().is_buffer() || buffer.inner.is_view() || buffer.inner.is_acceleration_structure() {
            return Err(Error::Value("resolve_timestamps writes into a Buffer".into()));
        }
        if buffer.info().heap_type == HeapType::Upload {
            return Err(Error::Value("resolve_timestamps cannot write an Upload buffer: use a Default or Readback one".into()));
        }
        crate::timestamps::check_range(queries.count(), &range, offset, buffer.size())?;
        let committed = queries.written.slots.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let local = self.list_timestamps(queries).local.clone();
        let runs = crate::timestamps::placed_runs(range, offset, |i| if local[i as usize] != Slot::Unwritten { local[i as usize] } else { committed[i as usize] });
        // A D3D12 query heap resolves only on its own list types (ERROR 733): one rule on every
        // backend (spec 2026-12-02-async-queues §5, §12).
        let copy = self.kind == QueueKind::Copy;
        if runs.iter().any(|r| r.written && r.copy != copy) {
            let (them, here) = if copy { ("main or compute", "a copy") } else { ("copy", "a main or compute") };
            return Err(Error::Value(format!("resolve_timestamps of slots last written by {them} lists on {here} command list: resolve them on a list of the kind that wrote them")));
        }
        self.inner.check_resolve(&runs)?;
        let mut uses = self.take_uses();
        self.resource_use(&mut uses, buffer, Access::CopyDst, Stages::TRANSFER)?;
        let q = queries.inner.clone();
        self.run_with(&uses, false, |inner| inner.resolve_timestamps(q.as_ref(), &runs, buffer.inner.as_ref()))?;
        self.uses = uses;
        // Reads of the written slots (the others resolve to 0 without reading them).
        for run in runs.iter().filter(|r| r.written) {
            self.tracker.slot_use(queries.written.key(), queries.count(), run.slots.clone(), false);
        }
        if self.device.inner.resolves_at_submit() {
            self.resolved_late.insert(resource_key(&buffer.inner));
        }
        Ok(())
    }

    /// Declare what the next operation on a heap or bindless pipeline reaches through the heap
    /// or its bindless slots (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md
    /// §3.1): it is then tracked instead of fenced (see [`CommandList`], "Heap and bindless
    /// operations"). Resources bound in ordinary slots need no declaration. An empty list is a
    /// declaration too: the operation reaches nothing beyond its slots. With a
    /// [`set_heap_accesses`](Self::set_heap_accesses) declaration too, the operation uses the
    /// union. Operations on other pipelines leave the declaration for the next heap or bindless
    /// one. Inside a render pass it applies to the next draw, and takes effect at the pass's
    /// start.
    ///
    /// `Error::Value` for a resource of another device, or an acceleration structure declared
    /// `Write` or `ReadWrite` (builds write them).
    pub fn heap_accesses(&mut self, uses: &[(&Resource, HeapAccess)]) -> Result<()> {
        let result = self.declaration(uses).map(|d| self.declared_once = Some(d));
        self.logged(result, || LoggedOp::HeapAccesses(owned_accesses(uses)))
    }

    /// Declare what every following operation on a heap or bindless pipeline reaches through
    /// the heap, until replaced or [`clear_heap_accesses`](Self::clear_heap_accesses) (see
    /// [`heap_accesses`](Self::heap_accesses), which an operation adds to this one).
    pub fn set_heap_accesses(&mut self, uses: &[(&Resource, HeapAccess)]) -> Result<()> {
        let result = self.declaration(uses).map(|d| self.declared_sticky = Some(d));
        self.logged(result, || LoggedOp::SetHeapAccesses(owned_accesses(uses)))
    }

    /// Drop the [`set_heap_accesses`](Self::set_heap_accesses) declaration: later heap and
    /// bindless operations are fenced again (unless they have a
    /// [`heap_accesses`](Self::heap_accesses) one, which this leaves alone).
    pub fn clear_heap_accesses(&mut self) {
        self.declared_sticky = None;
        if self.reusable {
            self.log.push(LoggedOp::ClearHeapAccesses);
        }
    }

    /// A declaration's resources, checked, held by the list until it is used or replaced.
    fn declaration(&self, uses: &[(&Resource, HeapAccess)]) -> Result<Vec<(Resource, HeapAccess)>> {
        self.usable()?;
        for (r, access) in uses {
            self.check_device(&r.device)?;
            if r.inner.is_acceleration_structure() && *access != HeapAccess::Read {
                return Err(Error::Value(format!("an acceleration structure declared {access:?}: heap operations only read them (builds write them)")));
            }
        }
        Ok(owned_accesses(uses))
    }

    /// The byte offsets of the dynamic constant buffers (`dynamic_cbv` of the pipeline
    /// descriptions) for the following operations, one per dynamic slot, until the next call
    /// (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §4). Each is a multiple
    /// of [`DYNAMIC_OFFSET_ALIGNMENT`](crate::DYNAMIC_OFFSET_ALIGNMENT) (256), at most
    /// [`MAX_DYNAMIC_CBV`](crate::MAX_DYNAMIC_CBV) of them (`Error::Value` otherwise).
    ///
    /// An operation on a pipeline with `n` dynamic constant buffers needs exactly `n` offsets
    /// set, each leaving the slot's window inside the buffer bound there (`Error::Value`
    /// otherwise); pipelines without them ignore the offsets. Inside a render pass each draw
    /// keeps the offsets set when it is recorded. One-shot calls (`Compute::dispatch`, ...) use
    /// offset 0 for every dynamic slot.
    pub fn set_dynamic_offsets(&mut self, offsets: &[u32]) -> Result<()> {
        let result = self.dynamic_offsets_checked(offsets).map(|o| self.dynamic_offsets = o);
        self.logged(result, || LoggedOp::SetDynamicOffsets(offsets.to_vec()))
    }

    fn dynamic_offsets_checked(&self, offsets: &[u32]) -> Result<DynamicOffsets> {
        self.usable()?;
        if offsets.len() > crate::MAX_DYNAMIC_CBV {
            return Err(Error::Value(format!("{} dynamic offsets: at most {}", offsets.len(), crate::MAX_DYNAMIC_CBV)));
        }
        if let Some(o) = offsets.iter().find(|o| *o % crate::DYNAMIC_OFFSET_ALIGNMENT != 0) {
            return Err(Error::Value(format!("dynamic offset {o} is not a multiple of {}", crate::DYNAMIC_OFFSET_ALIGNMENT)));
        }
        Ok(DynamicOffsets::new(offsets))
    }

    /// The offsets an operation on a pipeline whose dynamic constant buffers have windows
    /// `dynamic` reads them at: those set, or zeros in a one-shot call that set none. Refuses
    /// (`Error::Value`, before anything moves) a count that is not the pipeline's.
    fn op_offsets(&self, dynamic: &[u32]) -> Result<DynamicOffsets> {
        if dynamic.is_empty() {
            return Ok(DynamicOffsets::default());
        }
        let set = self.dynamic_offsets.as_slice();
        if set.is_empty() && self.zero_offsets {
            return Ok(DynamicOffsets::new(&[0; crate::MAX_DYNAMIC_CBV][..dynamic.len()]));
        }
        if set.len() != dynamic.len() {
            return Err(Error::Value(format!("dynamic offsets: expected {}, {} set (set_dynamic_offsets)", dynamic.len(), set.len())));
        }
        Ok(self.dynamic_offsets)
    }

    /// `op_offsets`, and each offset leaves its slot's window (`dynamic[i]` bytes) inside the
    /// buffer bound at the slot now (`bindings`, the pipeline's).
    fn check_offsets(&self, dynamic: &[u32], bindings: &Bindings) -> Result<()> {
        let offsets = self.op_offsets(dynamic)?;
        for (i, (&offset, &window)) in offsets.as_slice().iter().zip(dynamic).enumerate() {
            if let Some(r) = bindings.get(BindingClass::Cbv, i as u32) {
                let size = r.info().size;
                if offset as u64 + window as u64 > size {
                    return Err(Error::Value(format!("dynamic offset {offset} of b{i}: its {window}-byte window ends past the {size} bytes of the buffer bound there")));
                }
            }
        }
        Ok(())
    }

    /// Run `c` on an `x * y * z` grid of thread groups.
    pub fn dispatch(&mut self, c: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("dispatch")?;
        self.kind_allows("dispatch", true, false)?;
        self.check_device(&c.device)?;
        c.check_push(push)?;
        self.check_offsets(&c.dynamic_cbv, &c.bindings)?;
        let snap = self.snapped(c.bindings.stamp(), &|| c.snapshot(), |l, stamp, take| l.dispatch_with(c.pipe_ref(), stamp, take, [x, y, z], push))?;
        self.log_snapped(snap, |s| LoggedOp::dispatch(c, s, [x, y, z], push));
        Ok(())
    }

    /// `dispatch` after its validation, with the bindings snapshot from `take` (see `snapped`).
    pub(crate) fn dispatch_with(&mut self, c: PipeRef<'_, dyn ComputeImpl>, stamp: u64, take: &dyn Fn() -> Snapshot, groups: [u32; 3], push: &[u8]) -> Result<()> {
        let offsets = self.op_offsets(c.dynamic_cbv)?;
        let mut uses = self.take_uses();
        let bindings = self.bindings_of(stamp, Stages::COMPUTE, take, &mut uses);
        let declared = self.declared_uses(&mut uses, c.untracked(), Stages::COMPUTE);
        self.run(&uses, c.untracked() && !declared, Op::Dispatch { pipeline: c.inner, bindings: &bindings, offsets: offsets.as_slice(), groups, push })?;
        self.declared(declared);
        self.hold(c.inner, Some(bindings), c.samplers, c.heap);
        self.uses = uses;
        Ok(())
    }

    /// Like `dispatch` but the group counts are read (3 x u32) from `args` at `offset`: a
    /// Default or Upload buffer, `offset` a multiple of 4 (others are `Error::Value`).
    pub fn dispatch_indirect(&mut self, c: &Compute, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("dispatch_indirect")?;
        self.kind_allows("dispatch_indirect", true, false)?;
        self.check_device(&c.device)?;
        c.check_indirect(args, offset, push)?;
        self.check_offsets(&c.dynamic_cbv, &c.bindings)?;
        let snap = self.snapped(c.bindings.stamp(), &|| c.snapshot(), |l, stamp, take| l.dispatch_indirect_with(c.pipe_ref(), stamp, take, args, offset, push))?;
        self.log_snapped(snap, |s| LoggedOp::dispatch_indirect(c, s, args, offset, push));
        Ok(())
    }

    pub(crate) fn dispatch_indirect_with(&mut self, c: PipeRef<'_, dyn ComputeImpl>, stamp: u64, take: &dyn Fn() -> Snapshot, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        let offsets = self.op_offsets(c.dynamic_cbv)?;
        let mut uses = self.take_uses();
        let bindings = self.bindings_of(stamp, Stages::COMPUTE, take, &mut uses);
        self.resource_use(&mut uses, args, Access::Indirect, Stages::INDIRECT)?;
        let declared = self.declared_uses(&mut uses, c.untracked(), Stages::COMPUTE);
        self.run(&uses, c.untracked() && !declared, Op::DispatchIndirect { pipeline: c.inner, bindings: &bindings, offsets: offsets.as_slice(), args: args.inner.as_ref(), offset, push })?;
        self.declared(declared);
        self.hold(c.inner, Some(bindings), c.samplers, c.heap);
        self.uses = uses;
        Ok(())
    }

    /// Launch `x * y * z` rays.
    pub fn dispatch_rays(&mut self, rt: &RayTracer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("dispatch_rays")?;
        self.kind_allows("dispatch_rays", true, false)?;
        self.check_device(&rt.device)?;
        // Feature checks before the tracker moves: a backend refusal would poison the list.
        if !self.device.capabilities().raytracing_pipeline {
            return Err(Error::Unsupported("ray tracing pipelines on this device".into()));
        }
        rt.check_push(push)?;
        self.check_offsets(&rt.dynamic_cbv, &rt.bindings)?;
        let snap = self.snapped(rt.bindings.stamp(), &|| rt.snapshot(), |l, stamp, take| l.dispatch_rays_with(rt.pipe_ref(), stamp, take, [x, y, z], push))?;
        self.log_snapped(snap, |s| LoggedOp::dispatch_rays(rt, s, [x, y, z], push));
        Ok(())
    }

    pub(crate) fn dispatch_rays_with(&mut self, rt: PipeRef<'_, dyn RayTracerImpl>, stamp: u64, take: &dyn Fn() -> Snapshot, size: [u32; 3], push: &[u8]) -> Result<()> {
        let offsets = self.op_offsets(rt.dynamic_cbv)?;
        let mut uses = self.take_uses();
        let bindings = self.bindings_of(stamp, Stages::RAY_TRACING, take, &mut uses);
        let declared = self.declared_uses(&mut uses, rt.untracked(), Stages::RAY_TRACING);
        self.run(&uses, rt.untracked() && !declared, Op::DispatchRays { pipeline: rt.inner, bindings: &bindings, offsets: offsets.as_slice(), size, push })?;
        self.declared(declared);
        self.hold(rt.inner, Some(bindings), rt.samplers, rt.heap);
        self.uses = uses;
        Ok(())
    }

    /// Like `dispatch_rays`, but width, height and depth are read (3 x u32,
    /// [`DISPATCH_RAYS_ARGS_SIZE`](crate::DISPATCH_RAYS_ARGS_SIZE) bytes) from `args` at
    /// `offset` when the GPU runs the dispatch. `args` is a Default or Upload buffer, not sparse,
    /// and `offset` a multiple of 4. A GPU write of `args` earlier in the list is ordered before
    /// the dispatch. Sizes are not checked against the device's limits (see
    /// [`RayTracer::dispatch_rays_indirect`]).
    pub fn dispatch_rays_indirect(&mut self, rt: &RayTracer, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("dispatch_rays_indirect")?;
        self.kind_allows("dispatch_rays_indirect", true, false)?;
        self.check_device(&rt.device)?;
        self.check_device(&args.device)?;
        // Feature checks before the tracker moves: a backend refusal would poison the list.
        if !self.device.capabilities().raytracing_pipeline {
            return Err(Error::Unsupported("ray tracing pipelines on this device".into()));
        }
        rt.check_indirect(args, offset, push)?;
        self.check_offsets(&rt.dynamic_cbv, &rt.bindings)?;
        let snap = self.snapped(rt.bindings.stamp(), &|| rt.snapshot(), |l, stamp, take| l.dispatch_rays_indirect_with(rt.pipe_ref(), stamp, take, args, offset, push))?;
        self.log_snapped(snap, |s| LoggedOp::dispatch_rays_indirect(rt, s, args, offset, push));
        Ok(())
    }

    pub(crate) fn dispatch_rays_indirect_with(&mut self, rt: PipeRef<'_, dyn RayTracerImpl>, stamp: u64, take: &dyn Fn() -> Snapshot, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        let offsets = self.op_offsets(rt.dynamic_cbv)?;
        let mut uses = self.take_uses();
        let bindings = self.bindings_of(stamp, Stages::RAY_TRACING, take, &mut uses);
        let (access, stages) = self.device.inner.rays_indirect_args_access();
        self.resource_use(&mut uses, args, access, stages)?;
        let declared = self.declared_uses(&mut uses, rt.untracked(), Stages::RAY_TRACING);
        self.run(&uses, rt.untracked() && !declared, Op::DispatchRaysIndirect { pipeline: rt.inner, bindings: &bindings, offsets: offsets.as_slice(), args: args.inner.as_ref(), offset, push })?;
        self.declared(declared);
        self.hold(rt.inner, Some(bindings), rt.samplers, rt.heap);
        self.uses = uses;
        Ok(())
    }

    /// The uses of a draw-like operation outside a pass: bindings and baked targets.
    fn draw_uses(&mut self, r: RasterRef<'_>, stamp: u64, take: &dyn Fn() -> Snapshot) -> (RecordedBindings, Vec<Use>) {
        let mut uses = self.take_uses();
        let bindings = self.bindings_of(stamp, Stages::GRAPHICS, take, &mut uses);
        self.target_uses(&mut uses, r);
        (bindings, uses)
    }

    /// Indirect argument (and count) buffers.
    fn indirect_uses(&mut self, uses: &mut Vec<Use>, args: &Resource, count: Option<(&Resource, u64)>) -> Result<()> {
        self.resource_use(uses, args, Access::Indirect, Stages::INDIRECT)?;
        if let Some((c, _)) = count {
            self.resource_use(uses, c, Access::Indirect, Stages::INDIRECT)?;
        }
        Ok(())
    }

    /// Rule 4: outside a pass, a pipeline draws into its baked targets.
    fn check_baked(&self, r: RasterRef<'_>) -> Result<()> {
        if self.pass.is_none() && r.formats_only() {
            return Err(Error::Value("this Rasterizer has target formats only: draw it inside a render pass (begin_render)".into()));
        }
        Ok(())
    }

    /// Buffer a draw-like command in the open pass (spec §3.2 rule 3, §4): the pipeline's formats
    /// must be the pass's, and its uses (bindings and `indirect` buffers, not its baked targets:
    /// the pass's replace them) must not need a barrier against the earlier ones of the pass.
    fn pass_draw(
        &mut self,
        r: RasterRef<'_>,
        stamp: u64,
        take: &dyn Fn() -> Snapshot,
        indirect: Option<(&Resource, Option<(&Resource, u64)>)>,
        command: impl FnOnce(u32, u32, DynamicOffsets) -> PassCommand,
    ) -> Result<()> {
        let pass = self.pass.as_ref().ok_or_else(|| Error::Value("no render pass is open".into()))?;
        let drawn_as = (Arc::as_ptr(r.pipe.inner) as *const () as usize, stamp);
        // The last draw's pipeline and bindings again: all of what follows would find what it
        // found then, and only the buffers set since, checked as they were set, are new.
        if indirect.is_none() && pass.repeats == Some(drawn_as) {
            let (pipeline, binding) = pass.last_interned();
            return self.pass_command(command(pipeline, binding, DynamicOffsets::default()));
        }
        let offsets = self.op_offsets(r.pipe.dynamic_cbv)?;
        if r.state.rtv_formats != pass.formats.0 || r.state.dsv_format != pass.formats.1 {
            return Err(Error::Value(format!(
                "the pipeline's targets ({:?}, {:?}) do not match the render pass ({:?}, {:?})",
                r.state.rtv_formats, r.state.dsv_format, pass.formats.0, pass.formats.1
            )));
        }
        if r.state.samples != pass.samples {
            return Err(Error::Value(format!(
                "the pipeline draws {} sample(s) per pixel, the targets of the render pass have {}: create the pipeline with samples: {}",
                r.state.samples, pass.samples, pass.samples
            )));
        }
        if r.state.views != pass.views {
            return Err(Error::Value(format!(
                "the pipeline draws to {} view(s), the targets of the render pass have {}: create the pipeline with views: {}",
                r.state.views, pass.views, pass.views
            )));
        }
        if r.state.density_map != pass.density_map.is_some() {
            return Err(Error::Value(
                if r.state.density_map { "the pipeline draws in passes with a density map: set_density_map comes before the draws" } else { "the render pass has a density map: create the pipeline with density_map: true" }
                    .into(),
            ));
        }
        let mut uses = self.take_uses();
        // These register their resources before `add_uses` decides: a refused draw leaves map
        // entries (and kept mip views) behind, which `resolve` simply never looks up.
        let bindings = self.bindings_of(stamp, Stages::GRAPHICS, take, &mut uses);
        if let Some((args, count)) = indirect {
            self.indirect_uses(&mut uses, args, count)?;
        }
        // Declared uses join the pass's: their barriers go before the pass, with the others.
        let declared = self.declared_uses(&mut uses, r.pipe.untracked(), Stages::GRAPHICS);
        self.op_declared = false;
        self.not_resolved_late(&uses)?;
        let pass = self.pass.as_mut().unwrap();
        pass.add_uses(&uses)?;
        pass.untracked |= r.pipe.untracked() && !declared;
        pass.declared |= declared;
        let (pipeline, binding) = (pass.intern_pipeline(r.pipe.inner), pass.intern_bindings(&bindings));
        pass.drawn = true;
        let plain = r.pipe.dynamic_cbv.is_empty() && !r.pipe.untracked() && !uses.iter().any(|u| u.state.access.writes());
        pass.repeats = (plain && self.snap.as_ref().is_some_and(|s| s.tlases.is_empty())).then_some(drawn_as);
        self.declared(declared);
        self.hold(r.pipe.inner, Some(bindings), r.pipe.samplers, r.pipe.heap);
        self.uses = uses;
        self.pass_command(command(pipeline, binding, offsets))
    }

    /// Draw `vertices` vertices `instances` times: into the targets of the open render pass, or
    /// outside one, in a pass of its own on the pipeline's targets. On D3D12
    /// `SV_VertexID`/`SV_InstanceID` do not include `first_vertex`/`first_instance` (see
    /// [`Rasterizer`]).
    pub fn draw(&mut self, r: &Rasterizer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.kind_allows("draw", false, false)?;
        self.check_device(&r.device)?;
        r.check_vertex()?;
        r.check_push(push)?;
        self.check_vertex_buffers(r, Some((vertices, first_vertex)), Some((instances, first_instance)))?;
        self.check_offsets(&r.dynamic_cbv, &r.bindings)?;
        let snap = self.snapped(r.bindings.stamp(), &|| r.snapshot(), |l, stamp, take| l.draw_with(r.raster_ref(), stamp, take, vertices, instances, first_vertex, first_instance, push))?;
        self.log_snapped(snap, |s| LoggedOp::draw(r, s, vertices, instances, first_vertex, first_instance, push));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_with(&mut self, r: RasterRef<'_>, stamp: u64, take: &dyn Fn() -> Snapshot, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        if self.pass.is_some() {
            return self.pass_draw(r, stamp, take, None, |pipeline, bindings, offsets| PassCommand::Draw { pipeline, bindings, offsets, vertices, instances, first_vertex, first_instance, push: push.to_vec() });
        }
        self.check_baked(r)?;
        let offsets = self.op_offsets(r.pipe.dynamic_cbv)?;
        let (bindings, mut uses) = self.draw_uses(r, stamp, take);
        let declared = self.declared_uses(&mut uses, r.pipe.untracked(), Stages::GRAPHICS);
        self.run(&uses, r.pipe.untracked() && !declared, Op::Draw { pipeline: r.pipe.inner, bindings: &bindings, offsets: offsets.as_slice(), vertices, instances, first_vertex, first_instance, push })?;
        self.declared(declared);
        self.hold(r.pipe.inner, Some(bindings), r.pipe.samplers, r.pipe.heap);
        self.uses = uses;
        Ok(())
    }

    /// Draw with arguments from a GPU buffer (in the open render pass, or in a pass of its own).
    /// On D3D12 `SV_VertexID`/`SV_InstanceID` do not include the first vertex/instance of the
    /// arguments (see [`Rasterizer`]).
    pub fn draw_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.kind_allows("draw_indirect", false, false)?;
        self.check_device(&r.device)?;
        r.check_draw_indirect(&indirect, push, crate::DRAW_INDIRECT_ARGS_SIZE)?;
        self.check_vertex_buffers(r, None, None)?;
        self.check_offsets(&r.dynamic_cbv, &r.bindings)?;
        let snap = self.snapped(r.bindings.stamp(), &|| r.snapshot(), |l, stamp, take| l.draw_indirect_with(r.raster_ref(), stamp, take, indirect, push))?;
        self.log_snapped(snap, |s| LoggedOp::draw_indirect(r, s, &indirect, push));
        Ok(())
    }

    pub(crate) fn draw_indirect_with(&mut self, r: RasterRef<'_>, stamp: u64, take: &dyn Fn() -> Snapshot, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        if self.pass.is_some() {
            return self.pass_draw(r, stamp, take, Some((indirect.args, indirect.count)), |pipeline, bindings, offsets| PassCommand::DrawIndirect {
                pipeline,
                bindings,
                offsets,
                args: indirect.args.inner.clone(),
                offset: indirect.offset,
                draw_count: indirect.draw_count,
                stride: indirect.stride,
                count: indirect.count.map(|(c, o)| (c.inner.clone(), o)),
                push: push.to_vec(),
            });
        }
        self.check_baked(r)?;
        let offsets = self.op_offsets(r.pipe.dynamic_cbv)?;
        let (bindings, mut uses) = self.draw_uses(r, stamp, take);
        self.indirect_uses(&mut uses, indirect.args, indirect.count)?;
        let declared = self.declared_uses(&mut uses, r.pipe.untracked(), Stages::GRAPHICS);
        self.run(
            &uses,
            r.pipe.untracked() && !declared,
            Op::DrawIndirect {
                pipeline: r.pipe.inner,
                bindings: &bindings,
                offsets: offsets.as_slice(),
                args: indirect.args.inner.as_ref(),
                offset: indirect.offset,
                draw_count: indirect.draw_count,
                stride: indirect.stride,
                count: indirect.count.map(|(c, o)| (c.inner.as_ref(), o)),
                push,
            },
        )?;
        self.declared(declared);
        self.hold(r.pipe.inner, Some(bindings), r.pipe.samplers, r.pipe.heap);
        self.uses = uses;
        Ok(())
    }

    /// Run an `x * y * z` grid of amplification (or mesh) thread groups (in the open render
    /// pass, or in a pass of its own).
    pub fn dispatch_mesh(&mut self, r: &Rasterizer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.kind_allows("dispatch_mesh", false, false)?;
        self.check_device(&r.device)?;
        r.check_mesh(x, y, z, push)?;
        self.check_offsets(&r.dynamic_cbv, &r.bindings)?;
        let snap = self.snapped(r.bindings.stamp(), &|| r.snapshot(), |l, stamp, take| l.dispatch_mesh_with(r.raster_ref(), stamp, take, [x, y, z], push))?;
        self.log_snapped(snap, |s| LoggedOp::dispatch_mesh(r, s, [x, y, z], push));
        Ok(())
    }

    pub(crate) fn dispatch_mesh_with(&mut self, r: RasterRef<'_>, stamp: u64, take: &dyn Fn() -> Snapshot, groups: [u32; 3], push: &[u8]) -> Result<()> {
        if self.pass.is_some() {
            return self.pass_draw(r, stamp, take, None, |pipeline, bindings, offsets| PassCommand::DispatchMesh { pipeline, bindings, offsets, groups, push: push.to_vec() });
        }
        self.check_baked(r)?;
        let offsets = self.op_offsets(r.pipe.dynamic_cbv)?;
        let (bindings, mut uses) = self.draw_uses(r, stamp, take);
        let declared = self.declared_uses(&mut uses, r.pipe.untracked(), Stages::GRAPHICS);
        self.run(&uses, r.pipe.untracked() && !declared, Op::DispatchMesh { pipeline: r.pipe.inner, bindings: &bindings, offsets: offsets.as_slice(), groups, push })?;
        self.declared(declared);
        self.hold(r.pipe.inner, Some(bindings), r.pipe.samplers, r.pipe.heap);
        self.uses = uses;
        Ok(())
    }

    /// Mesh dispatches with thread group counts from a GPU buffer (in the open render pass, or
    /// in a pass of its own).
    pub fn dispatch_mesh_indirect(&mut self, r: &Rasterizer, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.kind_allows("dispatch_mesh_indirect", false, false)?;
        self.check_device(&r.device)?;
        r.check_mesh_indirect(&indirect, push)?;
        self.check_offsets(&r.dynamic_cbv, &r.bindings)?;
        let snap = self.snapped(r.bindings.stamp(), &|| r.snapshot(), |l, stamp, take| l.dispatch_mesh_indirect_with(r.raster_ref(), stamp, take, indirect, push))?;
        self.log_snapped(snap, |s| LoggedOp::dispatch_mesh_indirect(r, s, &indirect, push));
        Ok(())
    }

    pub(crate) fn dispatch_mesh_indirect_with(&mut self, r: RasterRef<'_>, stamp: u64, take: &dyn Fn() -> Snapshot, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        if self.pass.is_some() {
            return self.pass_draw(r, stamp, take, Some((indirect.args, indirect.count)), |pipeline, bindings, offsets| PassCommand::DispatchMeshIndirect {
                pipeline,
                bindings,
                offsets,
                args: indirect.args.inner.clone(),
                offset: indirect.offset,
                draw_count: indirect.draw_count,
                stride: indirect.stride,
                count: indirect.count.map(|(c, o)| (c.inner.clone(), o)),
                push: push.to_vec(),
            });
        }
        self.check_baked(r)?;
        let offsets = self.op_offsets(r.pipe.dynamic_cbv)?;
        let (bindings, mut uses) = self.draw_uses(r, stamp, take);
        self.indirect_uses(&mut uses, indirect.args, indirect.count)?;
        let declared = self.declared_uses(&mut uses, r.pipe.untracked(), Stages::GRAPHICS);
        self.run(
            &uses,
            r.pipe.untracked() && !declared,
            Op::DispatchMeshIndirect {
                pipeline: r.pipe.inner,
                bindings: &bindings,
                offsets: offsets.as_slice(),
                args: indirect.args.inner.as_ref(),
                offset: indirect.offset,
                draw_count: indirect.draw_count,
                stride: indirect.stride,
                count: indirect.count.map(|(c, o)| (c.inner.as_ref(), o)),
                push,
            },
        )?;
        self.declared(declared);
        self.hold(r.pipe.inner, Some(bindings), r.pipe.samplers, r.pipe.heap);
        self.uses = uses;
        Ok(())
    }

    /// The tracker key and subresources of a texture or view.
    fn tracked(r: &Arc<dyn ResourceImpl>) -> (ResourceKey, Vec<Sub>) {
        match r.view_of() {
            Some((parent, v)) => (resource_key(parent), view_subs(v, parent.info())),
            None => (resource_key(r), vec![Sub::Whole]),
        }
    }

    /// Rule 2: a target is a 2D texture (no array), or a view of one mip and one slice of a 2D
    /// texture, of the pass's size, with a depth format exactly when it is the depth target. A
    /// depth target view is `Plane::All` (spec §4.1). `arrays` lets a whole 2D array, or a view of
    /// one mip of the whole array, through (the one-shot `Rasterizer::draw_indexed` on baked
    /// targets: slice 0, like `Rasterizer::draw`).
    fn check_target(&self, t: &Texture, depth: bool, arrays: bool, size: &mut Option<(u32, u32)>, samples: &mut Option<u32>, views: &mut Option<u32>) -> Result<Format> {
        self.check_device(&t.device)?;
        let (texture, view) = match t.backend_impl().view_of() {
            Some((parent, v)) => (parent, Some(v)),
            None => (t.backend_impl(), None),
        };
        let tex = texture.info().texture.ok_or_else(|| Error::Value("render pass targets must be textures".into()))?;
        if tex.dimension != TextureDimension::D2 {
            return Err(Error::Value("render pass targets must be 2D textures or views of them".into()));
        }
        // Several slices: one view of a multiview pass each (baked targets draw into the first).
        let slices = view.map_or(tex.slices, |v| v.slices.len() as u32).max(1);
        match view {
            Some(v) if v.mips.len() != 1 => {
                return Err(Error::Value(format!("a render pass target view shows one mip ({} given)", v.mips.len())));
            }
            Some(v) if v.plane != Plane::All => return Err(Error::Value("a plane view cannot be a render pass target".into())),
            Some(v) if v.cube => return Err(Error::Value("a cube view cannot be a render pass target: draw into a 2D array view of its slices".into())),
            _ => {}
        }
        let target_views = if arrays { 1 } else { slices };
        if *views.get_or_insert(target_views) != target_views {
            return Err(Error::Value(format!("render pass targets must have the same number of slices, one per view ({} and {} given)", views.unwrap_or(1), target_views)));
        }
        let format = view.map_or(tex.format, |v| v.format);
        if format.is_depth() != depth {
            return Err(Error::Value(if depth {
                format!("the depth target needs a depth format ({format:?} given)")
            } else {
                format!("{format:?} is a depth format: use it as the depth target")
            }));
        }
        if !texture.can_be_target() {
            return Err(Error::Value(format!("this {format:?} texture cannot be a render pass target (sparse, or a format without attachment support)")));
        }
        // A view's info describes its first mip.
        let s = (t.info().width(), t.info().height());
        if *size.get_or_insert(s) != s {
            return Err(Error::Value("render pass targets must have the same size".into()));
        }
        if *samples.get_or_insert(tex.samples) != tex.samples {
            return Err(Error::Value(format!("render pass targets must have the same sample count ({} and {} given)", samples.unwrap_or(1), tex.samples)));
        }
        Ok(format)
    }

    /// Open a render pass on `desc`'s targets (spec §3.2). Until [`end_render`](Self::end_render)
    /// the list accepts only draws, mesh dispatches and the pass's dynamic state; viewport and
    /// scissor start as the whole target, the blend constant as `[0; 4]`. The pass reaches the
    /// GPU at `end_render`, after the barriers of all its draws: a draw that would need a
    /// barrier against an earlier one of the pass (a UAV written by one and read by the next,
    /// say) is refused.
    pub fn begin_render(&mut self, desc: &RenderPassDesc<'_>) -> Result<()> {
        let result = self.begin_render_on(desc, false);
        self.logged(result, || LoggedOp::BeginRender { pass: LoggedPass::of(desc), arrays: false })
    }

    /// `begin_render` on a pipeline's baked targets, which may be 2D arrays: the pass draws
    /// into their slice 0, as the baked `Rasterizer::draw` does.
    pub(crate) fn begin_render_baked(&mut self, desc: &RenderPassDesc<'_>) -> Result<()> {
        let result = self.begin_render_on(desc, true);
        self.logged(result, || LoggedOp::BeginRender { pass: LoggedPass::of(desc), arrays: true })
    }

    pub(crate) fn begin_render_on(&mut self, desc: &RenderPassDesc<'_>, arrays: bool) -> Result<()> {
        self.usable()?;
        self.not_in_pass("begin_render")?;
        self.kind_allows("begin_render", false, false)?;
        // Before anything reaches the backend: a refusal there would poison the list.
        if !self.device.capabilities().rasterizer {
            return Err(Error::Unsupported(format!("render passes on the {} backend", self.device.backend().name())));
        }
        if desc.color.len() > 8 {
            return Err(Error::Value(format!("at most 8 colour targets ({} given)", desc.color.len())));
        }
        if desc.color.is_empty() && desc.depth.is_none() {
            return Err(Error::Value("a render pass needs a colour or a depth target (a Rasterizer with target formats only has none of its own: it draws inside a pass on yours)".into()));
        }
        let mut size = None;
        let mut samples = None;
        let mut pass_views = None;
        let mut colors = Vec::with_capacity(desc.color.len());
        for c in desc.color {
            colors.push(self.check_target(c.view, false, arrays, &mut size, &mut samples, &mut pass_views)?);
        }
        let depth = match &desc.depth {
            Some(d) => {
                if let Load::Clear(value) = d.load {
                    if !(0.0..=1.0).contains(&value) {
                        return Err(Error::Value(format!("depth clear value {value} is outside [0, 1]")));
                    }
                }
                let format = self.check_target(d.view, true, arrays, &mut size, &mut samples, &mut pass_views)?;
                if d.stencil != Load::DontCare && !format.has_stencil() {
                    return Err(Error::Value(format!("a stencil load needs a depth-stencil format ({format:?} has no stencil)")));
                }
                Some(format)
            }
            None => None,
        };
        // A transient target lives in the pass only: nothing to load, nothing kept.
        let transient = desc.color.iter().map(|c| (c.view, matches!(c.load, crate::Load::Load), c.store)).chain(desc.depth.map(|d| (d.view, matches!(d.load, crate::Load::Load), d.store)));
        for (view, loads, stores) in transient {
            if view.is_transient() && (loads || stores) {
                return Err(Error::Value("a transient target is never loaded or stored: Load::Clear or Load::DontCare, store false (TextureDesc::transient)".into()));
            }
        }
        let pass_views = pass_views.unwrap_or(1);
        if pass_views > 1 {
            let max = self.device.capabilities().max_views;
            if pass_views > max {
                return Err(Error::Unsupported(format!("render pass targets of {pass_views} slices (one view each; Capabilities::max_views is {max}): use a view of one slice")));
            }
        }
        for c in desc.color {
            if let Some(r) = c.resolve {
                self.check_device(&r.device)?;
                c.view.check_resolve_of(r, self.device.inner.resolves_integer_in_pass())?;
            }
        }
        if let Some((d, r)) = desc.depth.and_then(|d| d.resolve.map(|r| (d, r))) {
            self.check_device(&r.device)?;
            if !self.device.inner.resolves_depth_in_pass() {
                return Err(Error::Unsupported("a depth target's resolve on this device (Device::resolves_depth_in_pass)".into()));
            }
            d.view.check_depth_resolve(r)?;
        }
        let in_pass = self.device.inner.resolves_in_pass();
        let resolves = desc.color.iter().filter_map(|c| c.resolve).chain(desc.depth.and_then(|d| d.resolve));
        let views: Vec<(ResourceKey, Vec<Sub>)> = desc.color.iter().map(|c| c.view).chain(desc.depth.map(|d| d.view)).chain(resolves).map(|t| Self::tracked(t.backend_impl())).collect();
        for (i, a) in views.iter().enumerate() {
            if views[..i].iter().any(|b| a.0 == b.0 && a.1.iter().any(|x| b.1.iter().any(|y| overlaps(*x, *y)))) {
                return Err(Error::Value("a texture is a target of this render pass twice".into()));
            }
        }
        let mut target_uses = Vec::new();
        for c in desc.color {
            self.touch(&mut target_uses, c.view.backend_impl(), Access::ColorTarget, Stages::GRAPHICS);
            // Written as the pass ends, as a target is.
            if let Some(r) = c.resolve.filter(|_| in_pass) {
                self.touch(&mut target_uses, r.backend_impl(), Access::ColorTarget, Stages::GRAPHICS);
            }
        }
        if let Some(d) = &desc.depth {
            self.touch(&mut target_uses, d.view.backend_impl(), Access::DepthTarget, Stages::GRAPHICS);
            if let Some(r) = d.resolve {
                self.touch(&mut target_uses, r.backend_impl(), Access::DepthTarget, Stages::GRAPHICS);
            }
        }
        self.pass = Some(OpenPass::new(
            desc.color
                .iter()
                .map(|c| match c.resolve {
                    Some(r) if in_pass => (c.view.backend_impl().clone(), c.load, c.store, Some(r.backend_impl().clone())),
                    // Resolved after the pass: the samples are kept until then.
                    Some(_) => (c.view.backend_impl().clone(), c.load, true, None),
                    None => (c.view.backend_impl().clone(), c.load, c.store, None),
                })
                .collect(),
            desc.depth.map(|d| (d.view.backend_impl().clone(), d.load, d.store, d.stencil, d.resolve.map(|r| r.backend_impl().clone()))),
            (colors, depth),
            size.unwrap_or((0, 0)),
            target_uses,
        ));
        if let Some(pass) = self.pass.as_mut() {
            if !in_pass {
                pass.resolves_after = desc.color.iter().filter_map(|c| c.resolve.map(|r| (c.view.clone(), r.clone()))).collect();
            }
            pass.samples = samples.unwrap_or(1);
            pass.views = pass_views;
            pass.direct = self.inner.direct_passes();
            // A pass of many draws: its command Vec is megabytes, which the system allocator
            // would map and unmap at every pass.
            if !pass.direct && let Some(spare) = self.device.spare_commands.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                pass.commands = spare;
            }
        }
        self.groups.enter_pass();
        if let Some(pass) = self.pass.as_ref().filter(|p| p.direct) {
            let result = begin_pass(self.inner.as_mut(), pass);
            return self.recorded(result);
        }
        Ok(())
    }

    /// End the open render pass: its barriers, then the pass and every command recorded in it
    /// (`CommandListImpl::direct_passes`: they are recorded already).
    pub fn end_render(&mut self) -> Result<()> {
        let result = self.end_render_now();
        self.logged(result, || LoggedOp::EndRender)
    }

    fn end_render_now(&mut self) -> Result<()> {
        self.usable()?;
        if self.pass.is_none() {
            return Err(Error::Value("end_render without begin_render".into()));
        }
        if self.pass.as_ref().is_some_and(|p| !p.queries_open.is_empty()) {
            return Err(Error::Value("end_render with a query open: end_query first".into()));
        }
        // On an open group the pass stays open: the caller can still pop it.
        self.groups.leave_pass()?;
        let mut pass = self.pass.take().expect("checked above");
        // The tracker moves on before the backend calls: any error from here on poisons the list.
        let flushed = self.flush_pass(&pass);
        pass.commands.clear();
        let mut spare = self.device.spare_commands.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < 4 {
            spare.push(std::mem::take(&mut pass.commands));
        }
        drop(spare);
        if let Err(e) = flushed {
            self.poisoned = true;
            return self.device.observe(Err(e));
        }
        for (src, dst) in std::mem::take(&mut pass.resolves_after) {
            if let Err(e) = self.resolve_now(&src, &dst) {
                self.poisoned = true;
                return self.device.observe(Err(e));
            }
        }
        Ok(())
    }

    /// `run` for a whole pass: one operation for the tracker (the merged uses of every command),
    /// fenced if any draw reaches resources the tracker cannot see without a declaration.
    fn flush_pass(&mut self, pass: &OpenPass) -> Result<()> {
        self.inner.set_declared(pass.declared && !pass.untracked);
        self.barriers_before(pass.uses(), pass.untracked)?;
        for c in &pass.commands {
            if let PassCommand::BeginQuery { queries, index } = c {
                for view in 0..pass.views.max(1) {
                    self.inner.record(Op::ResetQuery { queries: &**queries, index: *index + view })?;
                }
            }
        }
        if !pass.direct {
            begin_pass(self.inner.as_mut(), pass)?;
        }
        for c in &pass.commands {
            match c {
                PassCommand::Group { seq, event } => self.inner.debug_group(group_cmd(*seq, event))?,
                c => self.inner.record(c.op(pass))?,
            }
        }
        self.inner.record(Op::EndRender)?;
        if pass.untracked {
            self.tracker.mark_unknown_after();
        }
        Ok(())
    }

    /// Set the viewport of the open render pass (until it ends or the next `set_viewport`).
    pub fn set_viewport(&mut self, v: Viewport) -> Result<()> {
        let result = self.set_viewport_now(v);
        self.logged(result, || LoggedOp::SetViewport(v))
    }

    fn set_viewport_now(&mut self, v: Viewport) -> Result<()> {
        self.usable()?;
        self.open_pass("set_viewport")?;
        // D3D12_VIEWPORT_BOUNDS_MIN/MAX; Vulkan's viewportBoundsRange is at least as wide.
        let bounded = |f: f32| f.is_finite() && (-32768.0..=32767.0).contains(&f);
        let inside = v.width.is_finite() && v.height.is_finite() && [v.x, v.y, v.x + v.width, v.y + v.height].into_iter().all(bounded);
        if !inside || !(v.width > 0.0 && v.height > 0.0) || !(0.0 <= v.min_depth && v.min_depth <= v.max_depth && v.max_depth <= 1.0) {
            return Err(Error::Value(format!("invalid viewport {v:?}: positive size, corners within [-32768, 32767], 0 <= min_depth <= max_depth <= 1")));
        }
        self.pass_command(PassCommand::SetViewport(v))
    }

    /// Set the scissor rectangle of the open render pass (inside its targets).
    pub fn set_scissor(&mut self, r: Rect) -> Result<()> {
        let result = self.set_scissor_now(r);
        self.logged(result, || LoggedOp::SetScissor(r))
    }

    fn set_scissor_now(&mut self, r: Rect) -> Result<()> {
        self.usable()?;
        let pass = self.open_pass("set_scissor")?;
        if r.x as u64 + r.width as u64 > pass.size.0 as u64 || r.y as u64 + r.height as u64 > pass.size.1 as u64 {
            return Err(Error::Value(format!("scissor {r:?} is outside the {} x {} targets", pass.size.0, pass.size.1)));
        }
        self.pass_command(PassCommand::SetScissor(r))
    }

    /// Set the blend constant (`BlendFactor::Constant`) of the open render pass.
    pub fn set_blend_constant(&mut self, c: [f32; 4]) -> Result<()> {
        self.usable()?;
        self.open_pass("set_blend_constant")?;
        self.pass_command(PassCommand::SetBlendConstant(c))?;
        if self.reusable {
            self.log.push(LoggedOp::SetBlendConstant(c));
        }
        Ok(())
    }

    /// This list's record of the queries of `q`, created (and `q` kept alive) on first use.
    fn list_queries(&mut self, q: &crate::Queries) -> &mut ListTimestamps {
        let i = match self.timestamps.iter().position(|t| Arc::ptr_eq(&t.written, &q.written)) {
            Some(i) => i,
            None => {
                self.timestamps.push(ListTimestamps { written: q.written.clone(), local: vec![Slot::Unwritten; q.count() as usize] });
                if self.kept.insert(Arc::as_ptr(&q.inner) as *const () as usize) {
                    self.keep.push(keep(q.inner.clone()));
                }
                self.timestamps.len() - 1
            }
        };
        &mut self.timestamps[i]
    }

    /// Count the following draws of the open render pass into query `index` of `queries`,
    /// until [`end_query`](Self::end_query). One query of a kind is open at a time, and a
    /// query is begun once in a pass.
    ///
    /// In a multiview pass of `n` views the query takes `n` indices, `index..index + n`: their
    /// results add up to the count over every view. How the count is spread over them is the
    /// device's choice (Vulkan may give each view its own, D3D12 and Metal count in the first),
    /// so resolve them all and add them.
    pub fn begin_query(&mut self, queries: &crate::Queries, index: u32) -> Result<()> {
        let result = self.begin_query_now(queries, index);
        self.logged(result, || LoggedOp::BeginQuery { queries: queries.clone(), index })
    }

    fn begin_query_now(&mut self, queries: &crate::Queries, index: u32) -> Result<()> {
        self.usable()?;
        self.check_device(&queries.device)?;
        if index >= queries.count() {
            return Err(Error::Value(format!("query {index} is outside the {} queries", queries.count())));
        }
        let (key, kind) = (queries.written.key(), queries.kind());
        let pass = self.open_pass("begin_query")?;
        let views = pass.views.max(1);
        if views > queries.count() - index {
            return Err(Error::Value(format!("query {index} in a pass of {views} views takes as many queries, past the {} there are", queries.count())));
        }
        if pass.queries_open.iter().any(|(_, _, k)| *k == kind) {
            return Err(Error::Value(format!("a {kind:?} query is already open: one at a time")));
        }
        if let Some(i) = (index..index + views).find(|i| pass.queries_begun.contains(&(key, *i))) {
            return Err(Error::Value(format!("query {i} was already begun in this render pass")));
        }
        pass.queries_open.push((key, index, kind));
        pass.queries_begun.extend((index..index + views).map(|i| (key, i)));
        pass.commands.push(PassCommand::BeginQuery { queries: queries.inner.clone(), index });
        self.list_queries(queries);
        Ok(())
    }

    /// Stop counting into query `index` of `queries` (open in this render pass). In a multiview
    /// pass the queries of the other views are written too (see [`begin_query`](Self::begin_query)).
    pub fn end_query(&mut self, queries: &crate::Queries, index: u32) -> Result<()> {
        let result = self.end_query_now(queries, index);
        self.logged(result, || LoggedOp::EndQuery { queries: queries.clone(), index })
    }

    fn end_query_now(&mut self, queries: &crate::Queries, index: u32) -> Result<()> {
        self.usable()?;
        let key = queries.written.key();
        let pass = self.open_pass("end_query")?;
        let Some(open) = pass.queries_open.iter().position(|(k, i, _)| *k == key && *i == index) else {
            return Err(Error::Value(format!("end_query of query {index}, which is not open in this render pass")));
        };
        pass.queries_open.remove(open);
        let views = pass.views.max(1);
        pass.commands.push(PassCommand::EndQuery { queries: queries.inner.clone(), index, views });
        self.list_queries(queries).local[index as usize..(index + views) as usize].fill(Slot::Written);
        Ok(())
    }

    /// Write the results of queries `range` into `buffer` at `offset` (a multiple of 8),
    /// [`QueryKind::result_size`](crate::QueryKind::result_size) bytes each: a u64 for
    /// occlusion, a [`PipelineStatistics`](crate::PipelineStatistics) for statistics. Outside
    /// render passes, on a main list. Every query of the range must have been written, in this
    /// list or by a list already submitted (`Error::Value` otherwise).
    pub fn resolve_queries(&mut self, queries: &crate::Queries, range: std::ops::Range<u32>, buffer: &Buffer, offset: u64) -> Result<()> {
        let result = self.resolve_queries_now(queries, range.clone(), buffer, offset);
        self.logged(result, || LoggedOp::ResolveQueries { queries: queries.clone(), range, buffer: buffer.clone(), offset })
    }

    fn resolve_queries_now(&mut self, queries: &crate::Queries, range: std::ops::Range<u32>, buffer: &Buffer, offset: u64) -> Result<()> {
        self.usable()?;
        self.not_in_pass("resolve_queries")?;
        if self.kind != QueueKind::Main {
            return Err(Error::Value("resolve_queries on a main command list only".into()));
        }
        self.check_device(&queries.device)?;
        self.check_device(&buffer.device)?;
        if !buffer.info().is_buffer() || buffer.inner.is_view() || buffer.inner.is_acceleration_structure() {
            return Err(Error::Value("resolve_queries writes into a Buffer".into()));
        }
        if buffer.info().heap_type == HeapType::Upload {
            return Err(Error::Value("resolve_queries cannot write an Upload buffer: use a Default or Readback one".into()));
        }
        if range.start >= range.end || range.end > queries.count() {
            return Err(Error::Value(format!("query range {range:?} is empty or outside the {} queries", queries.count())));
        }
        if offset % 8 != 0 {
            return Err(Error::Value(format!("resolve offset {offset} is not a multiple of 8")));
        }
        let n = range.end - range.start;
        let end = offset.checked_add(queries.kind().result_size() * n as u64);
        if !end.is_some_and(|end| end <= buffer.size()) {
            return Err(Error::Value(format!("resolving {n} queries at offset {offset} does not fit the {} bytes of the buffer", buffer.size())));
        }
        let committed = queries.written.slots.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let local = self.list_queries(queries).local.clone();
        if let Some(i) = range.clone().find(|i| local[*i as usize] == Slot::Unwritten && committed[*i as usize] == Slot::Unwritten) {
            return Err(Error::Value(format!("query {i} was never written: a resolve reads queries ended in this list or in a submitted one")));
        }
        let mut uses = self.take_uses();
        self.resource_use(&mut uses, buffer, Access::CopyDst, Stages::TRANSFER)?;
        let result = self.run(&uses, false, Op::ResolveQueries { queries: queries.inner.as_ref(), first: range.start, count: n, dst: buffer.inner.as_ref(), offset });
        self.uses = uses;
        result
    }

    /// The range of the depth bounds test for the following draws of the open render pass
    /// (pipelines with [`RasterizerDesc::depth_bounds`](crate::RasterizerDesc::depth_bounds)):
    /// `0 <= min <= max <= 1`. Every pass opens at `0..=1`. `Error::Unsupported` without
    /// [`Capabilities::depth_bounds`](crate::Capabilities::depth_bounds).
    pub fn set_depth_bounds(&mut self, min: f32, max: f32) -> Result<()> {
        let result = self.set_depth_bounds_now(min, max);
        self.logged(result, || LoggedOp::SetDepthBounds(min, max))
    }

    fn set_depth_bounds_now(&mut self, min: f32, max: f32) -> Result<()> {
        self.usable()?;
        if !self.device.capabilities().depth_bounds {
            return Err(Error::Unsupported(format!("the depth bounds test on this {} device", self.device.backend().name())));
        }
        if !(0.0 <= min && min <= max && max <= 1.0) {
            return Err(Error::Value(format!("depth bounds {min}..={max}: 0 <= min <= max <= 1")));
        }
        self.open_pass("set_depth_bounds")?;
        self.pass_command(PassCommand::SetDepthBounds(min, max))?;
        Ok(())
    }

    /// Shade the following draws of the open render pass at `rate`: one pixel shader invocation
    /// per block of pixels (until the pass ends or the next `set_shading_rate`; every pass
    /// starts at `R1x1`). `Error::Unsupported` without
    /// [`Capabilities::shading_rate`](crate::Capabilities::shading_rate) or for a rate the device
    /// lacks ([`Device::shading_rate_limits`]); `Error::Value` in a pass with a shading rate
    /// image, which decides the rate of every draw of the pass.
    pub fn set_shading_rate(&mut self, rate: ShadingRate) -> Result<()> {
        let result = self.set_shading_rate_now(rate);
        self.logged(result, || LoggedOp::SetShadingRate(rate))
    }

    fn set_shading_rate_now(&mut self, rate: ShadingRate) -> Result<()> {
        self.usable()?;
        self.device.check_shading_rate(rate)?;
        let pass = self.open_pass("set_shading_rate")?;
        if pass.shading_rate_image.is_some() {
            return Err(Error::Value("this render pass has a shading rate image: it replaces the rate of every draw of the pass".into()));
        }
        let samples = pass.samples;
        if samples > 1 && !self.device.shading_rate_limits().is_some_and(|l| l.supports_at(rate, samples)) {
            return Err(Error::Unsupported(format!("{rate:?} in a render pass of {samples} samples a pixel on this device (ShadingRateLimits::rates_at)")));
        }
        let pass = self.pass.as_mut().unwrap();
        pass.shading_rate_set = true;
        pass.commands.push(PassCommand::SetShadingRate(rate));
        Ok(())
    }

    /// Shade every draw of the open render pass at the rates in `image`
    /// ([`Device::create_shading_rate_image`], of the pass's targets): each tile of the targets
    /// at the rate of its byte. Once per pass, before its first draw and instead of
    /// [`set_shading_rate`](Self::set_shading_rate): the image replaces the draws' own rate (the
    /// only way to combine the two that every D3D12 and Vulkan device with images has).
    /// `Error::Unsupported` without
    /// [`Capabilities::shading_rate_image`](crate::Capabilities::shading_rate_image).
    pub fn set_shading_rate_image(&mut self, image: &Texture) -> Result<()> {
        let result = self.set_shading_rate_image_now(image);
        self.logged(result, || LoggedOp::SetShadingRateImage(image.clone()))
    }

    fn set_shading_rate_image_now(&mut self, image: &Texture) -> Result<()> {
        self.usable()?;
        let limits = self.device.shading_rate_limits().filter(|l| l.image).ok_or_else(|| Error::Unsupported(format!("shading rate images on this {} device", self.device.backend().name())))?;
        self.check_device(&image.device)?;
        let pass = self.open_pass("set_shading_rate_image")?;
        if !image.backend_impl().is_shading_rate_image() {
            return Err(Error::Value("not a shading rate image: create it with Device::create_shading_rate_image".into()));
        }
        if pass.shading_rate_image.is_some() || pass.shading_rate_set || pass.drawn {
            return Err(Error::Value("set_shading_rate_image comes once in a render pass, before its draws and without set_shading_rate".into()));
        }
        let (size, wanted) = ((image.info().width(), image.info().height()), limits.image_size(pass.size.0, pass.size.1));
        if Some(size) != wanted {
            let (w, h) = wanted.unwrap_or_default();
            return Err(Error::Value(format!(
                "a {} x {} shading rate image for {} x {} targets: {w} x {h} needed ({} pixel tiles)",
                size.0, size.1, pass.size.0, pass.size.1, limits.image_tile_size
            )));
        }
        let mut uses = Vec::new();
        self.touch(&mut uses, image.backend_impl(), Access::ShadingRate, Stages::GRAPHICS);
        self.not_resolved_late(&uses)?;
        let pass = self.pass.as_mut().unwrap();
        pass.add_uses(&uses)?;
        pass.shading_rate_image = Some(image.backend_impl().clone());
        Ok(())
    }

    /// Shade the open render pass by a density map
    /// ([`Device::create_density_map`](crate::Device::create_density_map), where foveated
    /// rendering is explained): once in a pass, before its draws, whose pipelines all have
    /// [`RasterizerDesc::density_map`](crate::RasterizerDesc::density_map). The map covers the
    /// whole of the targets. Its contents are read as the pass is recorded
    /// ([`end_render`](Self::end_render)): they are there by then.
    pub fn set_density_map(&mut self, map: &Texture) -> Result<()> {
        let result = self.set_density_map_now(map);
        self.logged(result, || LoggedOp::SetDensityMap(map.clone()))
    }

    fn set_density_map_now(&mut self, map: &Texture) -> Result<()> {
        self.usable()?;
        let limits = self.device.density_map_limits().ok_or_else(|| Error::Unsupported(format!("fragment density maps on this {} device", self.device.backend().name())))?;
        self.check_device(&map.device)?;
        let pass = self.open_pass("set_density_map")?;
        if !map.backend_impl().is_density_map() {
            return Err(Error::Value("not a density map: create it with Device::create_density_map".into()));
        }
        if pass.density_map.is_some() || pass.drawn {
            return Err(Error::Value("set_density_map comes once in a render pass, before its draws".into()));
        }
        let layers = map.info().texture.map_or(1, |t| t.slices);
        if layers != 1 && layers != pass.views {
            return Err(Error::Value(format!("a density map of {layers} layers in a render pass of {} view(s): one layer for all, or one for each", pass.views)));
        }
        let size = (map.info().width(), map.info().height());
        let (min, max) = (limits.min_size(pass.size.0, pass.size.1), limits.max_size(pass.size.0, pass.size.1));
        if size.0 < min.0 || size.1 < min.1 || size.0 > max.0 || size.1 > max.1 {
            return Err(Error::Value(format!(
                "a {} x {} density map for {} x {} targets: from {} x {} to {} x {} texels on this device",
                size.0, size.1, pass.size.0, pass.size.1, min.0, min.1, max.0, max.1
            )));
        }
        let mut uses = Vec::new();
        self.touch(&mut uses, map.backend_impl(), Access::ShadingRate, Stages::GRAPHICS);
        self.not_resolved_late(&uses)?;
        let pass = self.pass.as_mut().unwrap();
        pass.add_uses(&uses)?;
        pass.density_map = Some(map.backend_impl().clone());
        Ok(())
    }

    /// Bind the index buffer of the following indexed draws of the open render pass: indices
    /// of `format` from `offset` (a multiple of the index size).
    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) -> Result<()> {
        let result = self.set_index_buffer_now(buffer, offset, format);
        self.logged(result, || LoggedOp::SetIndexBuffer { buffer: buffer.clone(), offset, format })
    }

    fn set_index_buffer_now(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) -> Result<()> {
        self.usable()?;
        self.open_pass("set_index_buffer")?;
        self.check_device(&buffer.device)?;
        if !buffer.info().is_buffer() {
            return Err(Error::Value("the index buffer must be a Buffer".into()));
        }
        crate::not_a_buffer_view(buffer, "set_index_buffer")?;
        if buffer.info().heap_type == HeapType::Readback {
            return Err(Error::Value("a READBACK buffer cannot be an index buffer".into()));
        }
        // The offset must leave at least one byte: Vulkan requires offset < size, and WebGPU
        // refuses an empty range.
        if offset % format.size() != 0 || offset >= buffer.size() {
            return Err(Error::Value(format!("invalid index buffer offset {offset}: a multiple of {} below the {} bytes of the buffer", format.size(), buffer.size())));
        }
        self.pass_buffer(&buffer.inner, Access::Index)?;
        let pass = self.pass.as_mut().unwrap();
        pass.index = Some((format, offset, buffer.size()));
        if pass.direct {
            let result = self.inner.record(Op::SetIndexBuffer { buffer: &*buffer.inner, offset, format });
            return self.recorded(result);
        }
        pass.commands.push(PassCommand::SetIndexBuffer { buffer: buffer.inner.clone(), offset, format });
        Ok(())
    }

    /// Bind vertex buffer `slot` of the following draws of the open render pass: `buffer` from
    /// `offset` (a multiple of 4), read as the drawing [`Rasterizer`]'s
    /// [`vertex_buffers`](crate::RasterizerDesc::vertex_buffers) layout `slot` says. Only with
    /// [`Capabilities::vertex_buffers`](crate::Capabilities::vertex_buffers).
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Buffer, offset: u64) -> Result<()> {
        let result = self.set_vertex_buffer_now(slot, buffer, offset);
        self.logged(result, || LoggedOp::SetVertexBuffer { slot, buffer: buffer.clone(), offset })
    }

    fn set_vertex_buffer_now(&mut self, slot: u32, buffer: &Buffer, offset: u64) -> Result<()> {
        self.usable()?;
        self.open_pass("set_vertex_buffer")?;
        if !self.device.capabilities().vertex_buffers {
            return Err(Error::Unsupported(format!("vertex buffers on the {} backend (Capabilities::vertex_buffers)", self.device.backend().name())));
        }
        self.check_device(&buffer.device)?;
        if !buffer.info().is_buffer() {
            return Err(Error::Value("a vertex buffer must be a Buffer".into()));
        }
        crate::not_a_buffer_view(buffer, "set_vertex_buffer")?;
        if buffer.info().heap_type == HeapType::Readback {
            return Err(Error::Value("a READBACK buffer cannot be a vertex buffer".into()));
        }
        if slot as usize >= crate::raster_state::MAX_VERTEX_BUFFERS {
            return Err(Error::Value(format!("vertex buffer slot {slot} (below {})", crate::raster_state::MAX_VERTEX_BUFFERS)));
        }
        if offset % 4 != 0 || offset >= buffer.size() {
            return Err(Error::Value(format!("invalid vertex buffer offset {offset}: a multiple of 4 below the {} bytes of the buffer", buffer.size())));
        }
        self.pass_buffer(&buffer.inner, Access::Vertex)?;
        let pass = self.pass.as_mut().unwrap();
        if pass.vertex.len() <= slot as usize {
            pass.vertex.resize(slot as usize + 1, None);
        }
        pass.vertex[slot as usize] = Some((offset, buffer.size()));
        if pass.direct {
            let result = self.inner.record(Op::SetVertexBuffer { slot, buffer: &*buffer.inner, offset });
            return self.recorded(result);
        }
        pass.commands.push(PassCommand::SetVertexBuffer { slot, buffer: buffer.inner.clone(), offset });
        Ok(())
    }

    /// The vertex buffers a draw of `r` reads: every slot of its layout with attributes bound in this pass, and,
    /// where the draw says which vertices (`vertices`: count and first) and instances it reads,
    /// those inside the buffers. Indexed and indirect draws are not range checked.
    fn check_vertex_buffers(&self, r: &Rasterizer, vertices: Option<(u32, u32)>, instances: Option<(u32, u32)>) -> Result<()> {
        let slots = &r.state.vertex;
        if slots.is_empty() {
            return Ok(());
        }
        let Some(pass) = self.pass.as_ref() else {
            return Err(Error::Value("a Rasterizer with vertex buffers draws in a render pass".into()));
        };
        for (i, s) in slots.iter().enumerate() {
            // A slot with no attributes is never read, and needs no buffer.
            let Some(end) = s.attributes.iter().map(|a| (a.offset + a.format.size()) as u64).max() else { continue };
            let Some((offset, size)) = pass.vertex.get(i).copied().flatten() else {
                return Err(Error::Value(format!("vertex buffer {i} is not bound: set_vertex_buffer first (in this pass)")));
            };
            if let Some((count, first)) = if s.per_instance { instances } else { vertices } {
                if count == 0 {
                    continue;
                }
                let need = offset + (first as u64 + count as u64 - 1) * s.stride as u64 + end;
                if need > size {
                    let what = if s.per_instance { "instances" } else { "vertices" };
                    return Err(Error::Value(format!("{count} {what} from {first} need {need} bytes of vertex buffer {i}, it has {size}")));
                }
            }
        }
        Ok(())
    }

    /// Draw `indices` indices of the pass's index buffer from `first_index`, `instances` times,
    /// each index plus `base_vertex` giving `SV_VertexID` (see [`Rasterizer`] for D3D12's
    /// `first_instance`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(&mut self, r: &Rasterizer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.kind_allows("draw_indexed", false, false)?;
        let index = self.open_pass("draw_indexed")?.index;
        self.check_device(&r.device)?;
        let (format, offset, size) = index.ok_or_else(|| Error::Value("draw_indexed needs set_index_buffer first (in this pass)".into()))?;
        r.check_vertex()?;
        r.check_push(push)?;
        let end = offset + (first_index as u64 + indices as u64) * format.size();
        if end > size {
            return Err(Error::Value(format!("{indices} indices from index {first_index} at offset {offset} need {end} bytes, the index buffer has {size}")));
        }
        self.check_vertex_buffers(r, None, Some((instances, first_instance)))?;
        self.check_offsets(&r.dynamic_cbv, &r.bindings)?;
        let snap = self.snapped(r.bindings.stamp(), &|| r.snapshot(), |l, stamp, take| {
            l.draw_indexed_with(r.raster_ref(), stamp, take, indices, instances, first_index, base_vertex, first_instance, push)
        })?;
        self.log_snapped(snap, |s| LoggedOp::draw_indexed(r, s, indices, instances, first_index, base_vertex, first_instance, push));
        Ok(())
    }

    /// `draw_indexed` after its validation (the index buffer's range was checked when it was
    /// recorded).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_indexed_with(
        &mut self,
        r: RasterRef<'_>,
        stamp: u64,
        take: &dyn Fn() -> Snapshot,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
        push: &[u8],
    ) -> Result<()> {
        self.pass_draw(r, stamp, take, None, |pipeline, bindings, offsets| PassCommand::DrawIndexed { pipeline, bindings, offsets, indices, instances, first_index, base_vertex, first_instance, push: push.to_vec() })
    }

    /// Indexed draws with arguments from a GPU buffer ([`DRAW_INDEXED_INDIRECT_ARGS_SIZE`](crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE)
    /// bytes each: build `indirect` with [`DrawIndirect::multi`] and a stride of at least 20).
    pub fn draw_indexed_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.kind_allows("draw_indexed_indirect", false, false)?;
        let index = self.open_pass("draw_indexed_indirect")?.index;
        self.check_device(&r.device)?;
        if index.is_none() {
            return Err(Error::Value("draw_indexed_indirect needs set_index_buffer first (in this pass)".into()));
        }
        r.check_draw_indirect(&indirect, push, crate::DRAW_INDEXED_INDIRECT_ARGS_SIZE)?;
        self.check_vertex_buffers(r, None, None)?;
        self.check_offsets(&r.dynamic_cbv, &r.bindings)?;
        let snap = self.snapped(r.bindings.stamp(), &|| r.snapshot(), |l, stamp, take| l.draw_indexed_indirect_with(r.raster_ref(), stamp, take, indirect, push))?;
        self.log_snapped(snap, |s| LoggedOp::draw_indexed_indirect(r, s, &indirect, push));
        Ok(())
    }

    pub(crate) fn draw_indexed_indirect_with(&mut self, r: RasterRef<'_>, stamp: u64, take: &dyn Fn() -> Snapshot, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        self.pass_draw(r, stamp, take, Some((indirect.args, indirect.count)), |pipeline, bindings, offsets| PassCommand::DrawIndexedIndirect {
            pipeline,
            bindings,
            offsets,
            args: indirect.args.inner.clone(),
            offset: indirect.offset,
            draw_count: indirect.draw_count,
            stride: indirect.stride,
            count: indirect.count.map(|(c, o)| (c.inner.clone(), o)),
            push: push.to_vec(),
        })
    }

    /// Clear the render targets of `r` to `color` and its depth target to 1.0.
    pub fn clear(&mut self, r: &Rasterizer, color: [f32; 4]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("clear")?;
        self.kind_allows("clear", false, false)?;
        self.check_device(&r.device)?;
        if r.formats_only() {
            return Err(Error::Value("this Rasterizer has target formats only: nothing to clear (clear with Load::Clear in a render pass)".into()));
        }
        let result = self.clear_with(r.raster_ref(), color);
        self.logged(result, || LoggedOp::clear(r, color))
    }

    pub(crate) fn clear_with(&mut self, r: RasterRef<'_>, color: [f32; 4]) -> Result<()> {
        let mut uses = Vec::new();
        self.target_uses(&mut uses, r);
        // No shader runs: the pipeline's heap or bindless slots are not involved.
        self.run(&uses, false, Op::Clear { pipeline: r.pipe.inner, color, depth: 1.0 })?;
        self.hold(r.pipe.inner, None, &[], None);
        Ok(())
    }

    /// GPU copy from `src` to `dst` (buffer to buffer, buffer to texture, texture to texture).
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &CopyRegion) -> Result<()> {
        let result = self.copy_now(src, dst, region);
        self.logged(result, || LoggedOp::Copy { src: src.clone(), dst: dst.clone(), region: *region })
    }

    fn copy_now(&mut self, src: &Resource, dst: &Resource, region: &CopyRegion) -> Result<()> {
        self.usable()?;
        self.not_in_pass("copy")?;
        self.check_device(&src.device)?;
        self.check_device(&dst.device)?;
        let resolved = src.check_copy(dst, region)?;
        self.copy_allowed(src, dst, &resolved)?;
        if resource_key(&src.inner) == resource_key(&dst.inner) {
            if src.info().heap_type != HeapType::Default {
                return Err(Error::Value("a copy within one resource needs a Default heap resource (Upload and Readback buffers have fixed states)".into()));
            }
            match resolved {
                ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } if src_offset < dst_offset + size && dst_offset < src_offset + size => {
                    return Err(Error::Value("a copy within one buffer cannot overlap itself".into()));
                }
                ResolvedCopy::TextureToTexture { src_slice, dst_slice, src_mip, dst_mip, .. } if src_slice == dst_slice && src_mip == dst_mip => {
                    return Err(Error::Value("a copy within one texture needs another slice or mip as destination".into()));
                }
                _ => {}
            }
        }
        // Each side touches only the subresource it names (spec §7).
        let (src_sub, dst_sub) = match resolved {
            ResolvedCopy::BufferToBuffer { .. } => (Sub::Whole, Sub::Whole),
            ResolvedCopy::BufferToTexture { dst_slice, dst_mip, dst_plane, .. } => (Sub::Whole, copy_sub(&dst.inner, dst_mip, dst_slice, dst_plane)?),
            ResolvedCopy::TextureToBuffer { src_slice, src_mip, src_plane, .. } => (copy_sub(&src.inner, src_mip, src_slice, src_plane)?, Sub::Whole),
            ResolvedCopy::TextureToTexture { src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane, .. } => {
                (copy_sub(&src.inner, src_mip, src_slice, src_plane)?, copy_sub(&dst.inner, dst_mip, dst_slice, dst_plane)?)
            }
        };
        let (src_key, dst_key) = (resource_key(&src.inner), resource_key(&dst.inner));
        let mut uses = Vec::new();
        if src_key == dst_key && overlaps(src_sub, dst_sub) {
            // One use that reads and writes: two would order the read before the write.
            let sub = if src_sub == dst_sub { src_sub } else { Sub::Whole };
            add_use(&mut uses, src_key, sub, src.info().subresources(), Access::CopyWithin, Stages::TRANSFER);
        } else {
            add_use(&mut uses, src_key, src_sub, src.info().subresources(), Access::CopySrc, Stages::TRANSFER);
            add_use(&mut uses, dst_key, dst_sub, dst.info().subresources(), Access::CopyDst, Stages::TRANSFER);
        }
        self.resources.entry(src_key).or_insert_with(|| src.inner.clone());
        self.resources.entry(dst_key).or_insert_with(|| dst.inner.clone());
        self.run(&uses, false, Op::Copy { src: src.inner.as_ref(), dst: dst.inner.as_ref(), copy: &resolved })
    }

    /// Fill mips `1..` of `texture` from its first mip (see [`Resource::generate_mips`]): one
    /// render pass a mip and slice, recorded here, so that a texture drawn earlier in this list
    /// gets its mips in the same submit. Outside render passes; not on reusable lists.
    pub fn generate_mips(&mut self, texture: &Resource) -> Result<()> {
        self.usable()?;
        self.not_in_pass("generate_mips")?;
        if self.reusable {
            return Err(Error::Value("generate_mips on a reusable command list: record it on a one-shot list".into()));
        }
        crate::mips::record(self, texture)
    }

    /// Resolve multisampled colour texture `src` into `dst`, an ordinary texture of the same
    /// format and size (see [`Resource::resolve_to`]). Main lists only, outside render passes.
    pub fn resolve(&mut self, src: &Resource, dst: &Resource) -> Result<()> {
        // A pass's own resolve after it (`resolves_after`) skips this: its samples were kept.
        let result = if src.is_transient() || dst.is_transient() {
            Err(Error::Value("a transient texture is resolved by its render pass only (ColorTarget::resolve)".into()))
        } else {
            self.resolve_now(src, dst)
        };
        self.logged(result, || LoggedOp::Resolve { src: src.clone(), dst: dst.clone() })
    }

    fn resolve_now(&mut self, src: &Resource, dst: &Resource) -> Result<()> {
        self.usable()?;
        self.not_in_pass("resolve")?;
        self.kind_allows("resolve", false, false)?;
        self.check_device(&src.device)?;
        self.check_device(&dst.device)?;
        src.check_resolve(dst)?;
        let mut uses = Vec::new();
        self.resource_use(&mut uses, src, Access::CopySrc, Stages::TRANSFER)?;
        self.resource_use(&mut uses, dst, Access::CopyDst, Stages::TRANSFER)?;
        self.run(&uses, false, Op::Resolve { src: src.inner.as_ref(), dst: dst.inner.as_ref() })
    }

    /// The copy kind rules (spec 2026-12-02-async-queues §3.2): depth and stencil copies are
    /// main only, and buffer-texture copies on copy lists need a buffer offset that is a
    /// multiple of 4.
    fn copy_allowed(&self, src: &Resource, dst: &Resource, copy: &ResolvedCopy) -> Result<()> {
        if self.kind == QueueKind::Main {
            return Ok(());
        }
        let depth = |r: &Resource| {
            let formats = [r.info().texture.map(|t| t.format), r.inner.view_of().and_then(|(p, _)| p.info().texture.map(|t| t.format))];
            formats.into_iter().flatten().any(|f| f.is_depth() || f.has_stencil())
        };
        if depth(src) || depth(dst) {
            return Err(Error::Value(format!("a depth or stencil copy on a {} command list: depth and stencil copies are main only", self.kind.name())));
        }
        let offset = match *copy {
            ResolvedCopy::BufferToTexture { src_offset, .. } => Some(src_offset),
            ResolvedCopy::TextureToBuffer { dst_offset, .. } => Some(dst_offset),
            _ => None,
        };
        if self.kind == QueueKind::Copy
            && let Some(o) = offset
            && o % 4 != 0
        {
            return Err(Error::Value(format!("a buffer-texture copy on a copy command list needs a buffer offset that is a multiple of 4 ({o} given)")));
        }
        Ok(())
    }

    /// Build (or update) `blas` from `geometry`, whose counts and offsets must fit the BLAS's
    /// description. Builds of different structures need no barrier between them.
    pub fn build_blas(&mut self, blas: &Blas, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()> {
        let result = self.build_blas_now(blas, geometry, mode);
        self.logged(result, || LoggedOp::build_blas(blas, geometry, mode))
    }

    fn build_blas_now(&mut self, blas: &Blas, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_blas")?;
        self.kind_allows("build_blas", true, false)?;
        self.check_device(&blas.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        blas.state.check_not_adopted("BLAS")?;
        blas.state.check_not_compacted()?;
        if blas.clusters.is_some() {
            return Err(Error::Value("a BLAS of clusters is built by build_cluster_blas".into()));
        }
        let inputs: Vec<_> = geometry.iter().map(|g| g.input_shape()).collect();
        let built = Built::Blas(crate::accel::check_inputs(blas.descs(), &inputs)?);
        if self.device.backend() == BackendKind::Metal {
            crate::accel::check_metal_offsets(&inputs)?;
        }
        // Everything that can refuse the build outside `run` comes before the update check,
        // which may leave a submit-time check behind.
        for g in geometry {
            let buffers = match *g {
                BlasGeometry::Triangles { vertices, indices, .. } => [Some(vertices), indices],
                BlasGeometry::Aabbs { aabbs, .. } => [Some(aabbs), None],
            };
            for b in buffers.into_iter().flatten() {
                self.check_device(&b.device)?;
                crate::not_a_build_input(b, "build_blas")?;
            }
        }
        if blas.state.flags.frozen && self.accel.built_before(&blas.state) {
            return Err(Error::Value("a frozen BLAS is built once: create another".into()));
        }
        if mode == BuildMode::Update {
            self.accel.check_update(&blas.state, &built, None)?;
        }
        self.read_before_write(&blas.inner)?;
        let mut uses = Vec::new();
        // An update reads the BLAS too (in place, spec §3.4): the write covers it.
        self.touch(&mut uses, &blas.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        for g in geometry {
            let inputs = match *g {
                BlasGeometry::Triangles { vertices, indices, .. } => [Some(vertices), indices],
                BlasGeometry::Aabbs { aabbs, .. } => [Some(aabbs), None],
            };
            for r in inputs.into_iter().flatten() {
                self.resource_use(&mut uses, r, Access::ShaderRead, Stages::ACCEL_BUILD)?;
            }
        }
        for link in blas.micromaps.iter().flatten() {
            self.touch(&mut uses, &link.micromap.inner, Access::AccelRead, Stages::ACCEL_BUILD);
            self.resource_use(&mut uses, &link.indices, Access::ShaderRead, Stages::ACCEL_BUILD)?;
        }
        let list = crate::accel::blas_geometry_impl(geometry);
        self.accel.wrote_blas(resource_key(&blas.inner), self.tracker.ops());
        if blas.state.flags.frozen {
            self.accel.wrote_frozen(resource_key(&blas.inner));
        }
        self.run(&uses, false, Op::BuildBlas { blas: blas.inner.as_ref(), geometry: &list, mode })?;
        self.accel.record(&blas.state, built);
        Ok(())
    }

    /// Build `clusters` into slots `first..` of `set`, from the vertices and indices of `input`
    /// (buffers in GPU memory). A slot can be built again; the BLASes that use it must be built
    /// again after it.
    pub fn build_clusters(&mut self, set: &Clusters, first: u32, input: &ClusterInput<'_>, clusters: &[Cluster]) -> Result<()> {
        let result = self.build_clusters_now(set, first, input, clusters);
        self.logged(result, || LoggedOp::build_clusters(set, first, input, clusters))
    }

    fn build_clusters_now(&mut self, set: &Clusters, first: u32, input: &ClusterInput<'_>, clusters: &[Cluster]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_clusters")?;
        self.kind_allows("build_clusters", true, false)?;
        self.check_device(&set.device)?;
        for b in [input.vertices, input.indices] {
            self.build_input(b, "build_clusters")?;
        }
        let (vertex, index) = ((input.vertex_offset, input.vertex_stride), (input.index_offset, input.index_format));
        crate::clusters::check_clusters(&set.desc, first, clusters, vertex, index, (input.vertices.size(), input.indices.size()))?;
        self.read_before_write(&set.inner)?;
        let mut uses = Vec::new();
        self.touch(&mut uses, &set.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        self.resource_use(&mut uses, input.vertices, Access::ShaderRead, Stages::ACCEL_BUILD)?;
        self.resource_use(&mut uses, input.indices, Access::ShaderRead, Stages::ACCEL_BUILD)?;
        self.accel.wrote_blas(resource_key(&set.inner), self.tracker.ops());
        let native = ClusterInputImpl {
            vertices: input.vertices.inner.as_ref(),
            vertex_offset: input.vertex_offset,
            vertex_stride: input.vertex_stride,
            indices: input.indices.inner.as_ref(),
            index_offset: input.index_offset,
            index_format: input.index_format,
        };
        self.run(&uses, false, Op::BuildClusters { clusters: set.inner.as_ref(), first, input: native, list: clusters })?;
        set.mark_built(first, clusters.len());
        Ok(())
    }

    /// Build `blas` ([`Device::create_cluster_blas`](crate::Device::create_cluster_blas)) from
    /// `refs`. Cheap next to a build from triangles: the clusters are already built.
    pub fn build_cluster_blas(&mut self, blas: &Blas, refs: ClusterRefs<'_>) -> Result<()> {
        let result = self.build_cluster_blas_now(blas, refs);
        self.logged(result, || LoggedOp::build_cluster_blas(blas, refs))
    }

    fn build_cluster_blas_now(&mut self, blas: &Blas, refs: ClusterRefs<'_>) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_cluster_blas")?;
        self.kind_allows("build_cluster_blas", true, false)?;
        self.check_device(&blas.device)?;
        let Some((set, max)) = &blas.clusters else {
            return Err(Error::Value("not a BLAS of clusters (Device::create_cluster_blas)".into()));
        };
        let (count, native, buffer) = match refs {
            ClusterRefs::Slots(slots) => {
                set.check_slots(slots)?;
                (slots.len() as u64, ClusterRefsImpl::Slots(slots), None)
            }
            ClusterRefs::Addresses { buffer, offset, count } => {
                self.build_input(buffer, "build_cluster_blas")?;
                if offset % 8 != 0 || offset.checked_add(count as u64 * 8).is_none_or(|end| end > buffer.size()) {
                    return Err(Error::Value(format!("{count} cluster addresses from {offset}: a multiple of 8, inside the buffer's {} bytes", buffer.size())));
                }
                (count as u64, ClusterRefsImpl::Addresses { buffer: buffer.inner.as_ref(), offset, count }, Some(buffer))
            }
        };
        if count == 0 || count > *max as u64 {
            return Err(Error::Value(format!("a BLAS of {count} clusters: this one takes 1 to {max}")));
        }
        self.read_before_write(&blas.inner)?;
        let mut uses = Vec::new();
        self.touch(&mut uses, &blas.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        self.touch(&mut uses, &set.inner, Access::AccelRead, Stages::ACCEL_BUILD);
        if let Some(buffer) = buffer {
            self.resource_use(&mut uses, buffer, Access::ShaderRead, Stages::ACCEL_BUILD)?;
        }
        self.accel.wrote_blas(resource_key(&blas.inner), self.tracker.ops());
        self.run(&uses, false, Op::BuildClusterBlas { blas: blas.inner.as_ref(), refs: native })?;
        self.accel.record(&blas.state, Built::Blas(Vec::new()));
        Ok(())
    }

    /// Refuse a build input that is not a whole buffer of this device.
    fn build_input(&self, b: &Buffer, what: &str) -> Result<()> {
        self.check_device(&b.device)?;
        crate::not_a_build_input(b, what)?;
        if !b.info().is_buffer() || b.inner.is_acceleration_structure() {
            return Err(Error::Value(format!("{what} reads from Buffers")));
        }
        Ok(())
    }

    /// A build of `blas` comes next. One from instances earlier in the list may read it without
    /// having been recorded as reading it: a read first orders the write after it.
    fn read_before_write(&mut self, blas: &Arc<dyn ResourceImpl>) -> Result<()> {
        if self.accel.order_after_from(resource_key(blas)) {
            let mut read = Vec::new();
            self.touch(&mut read, blas, Access::AccelRead, Stages::ACCEL_BUILD);
            self.run_with(&read, false, |_| Ok(()))?;
        }
        Ok(())
    }

    /// Build `micromap` from the opacity bits at `data` + `data_offset` and its triangle records
    /// at `triangles` + `triangles_offset`: one [`MICROMAP_TRIANGLE_SIZE`](crate::MICROMAP_TRIANGLE_SIZE)-byte
    /// record (`u32` data byte offset, `u16` subdivision level, `u16` format) per triangle of its
    /// usage. Both offsets are multiples of [`MICROMAP_BUILD_ALIGNMENT`](crate::MICROMAP_BUILD_ALIGNMENT).
    /// Meant for load time: the build is fenced from everything before and after it.
    pub fn build_micromap(&mut self, micromap: &crate::Micromap, data: &Buffer, data_offset: u64, triangles: &Buffer, triangles_offset: u64) -> Result<()> {
        let result = self.build_micromap_now(micromap, data, data_offset, triangles, triangles_offset);
        self.logged(result, || LoggedOp::BuildMicromap { micromap: micromap.clone(), data: data.clone(), data_offset, triangles: triangles.clone(), triangles_offset })
    }

    fn build_micromap_now(&mut self, micromap: &crate::Micromap, data: &Buffer, data_offset: u64, triangles: &Buffer, triangles_offset: u64) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_micromap")?;
        self.kind_allows("build_micromap", true, false)?;
        self.check_device(&micromap.device)?;
        self.check_device(&data.device)?;
        self.check_device(&triangles.device)?;
        if !self.device.capabilities().opacity_micromap {
            return Err(Error::Unsupported("opacity micromaps on this device".into()));
        }
        for (b, what) in [(data, "micromap data"), (triangles, "micromap triangles")] {
            crate::not_a_build_input(b, "build_micromap")?;
            if !b.info().is_buffer() || b.inner.is_acceleration_structure() {
                return Err(Error::Value(format!("{what} must be a Buffer")));
            }
        }
        let align = crate::MICROMAP_BUILD_ALIGNMENT;
        if data_offset % align != 0 || triangles_offset % align != 0 {
            return Err(Error::Value(format!("micromap data and triangle offsets must be multiples of {align} ({data_offset} and {triangles_offset} given)")));
        }
        let records = micromap.triangles() * crate::MICROMAP_TRIANGLE_SIZE;
        if triangles_offset.checked_add(records).is_none_or(|end| end > triangles.size()) {
            return Err(Error::Value(format!("{records} bytes of micromap triangles from {triangles_offset}: the buffer has {}", triangles.size())));
        }
        if data_offset >= data.size() {
            return Err(Error::Value(format!("micromap data offset {data_offset}: the buffer has {}", data.size())));
        }
        let mut uses = Vec::new();
        self.touch(&mut uses, &micromap.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        self.resource_use(&mut uses, data, Access::ShaderRead, Stages::ACCEL_BUILD)?;
        self.resource_use(&mut uses, triangles, Access::ShaderRead, Stages::ACCEL_BUILD)?;
        self.run(&uses, false, Op::BuildMicromap { micromap: micromap.inner.as_ref(), data: data.inner.as_ref(), data_offset, triangles: triangles.inner.as_ref(), triangles_offset })
    }

    /// Build (or update) `tlas` from `instances`. Every referenced BLAS must be built earlier in
    /// this list or by a list submitted before this one (checked at submit).
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>], mode: BuildMode) -> Result<()> {
        let result = self.build_tlas_now(tlas, instances, mode);
        self.logged(result, || LoggedOp::build_tlas(tlas, instances, mode))
    }

    fn build_tlas_now(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>], mode: BuildMode) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_tlas")?;
        self.kind_allows("build_tlas", true, false)?;
        self.check_device(&tlas.resource.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        tlas.state.check_not_adopted("TLAS")?;
        for i in instances {
            self.check_device(&i.blas.device)?;
        }
        let list = tlas.instances_impl(instances)?;
        let built = Tlas::built(instances);
        if mode == BuildMode::Update {
            self.accel.check_update(&tlas.state, &built, Some(tlas))?;
        }
        let mut uses = Vec::new();
        // An update reads the TLAS too (in place, spec §3.4): the write covers it.
        self.touch(&mut uses, &tlas.resource.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        for i in instances {
            self.touch(&mut uses, &i.blas.inner, Access::AccelRead, Stages::ACCEL_BUILD);
        }
        self.run(&uses, false, Op::BuildTlas { tlas: tlas.resource.inner.as_ref(), instances: &list, mode })?;
        for i in instances {
            self.accel.require_built(&i.blas.state);
        }
        self.accel.record(&tlas.state, built);
        self.accel.built_tlas(resource_key(&tlas.resource.inner), Some(crate::accel::blas_set(instances.iter().map(|i| &i.blas.inner))), false);
        Ok(())
    }

    /// Build (or update) `tlas` from what `instances` holds when the list is submitted (spec
    /// 2026-12-02-reusable-command-lists §3.2): a [`RecordedList`] moves instances between its
    /// submissions this way. The instances' room must fit the TLAS's. Every BLAS they reference
    /// must be built earlier in this list or by a list submitted before, and an update must keep
    /// the BLASes, instance flags and count of the build it refits, and refit a build from
    /// instances: all checked at submit, where a failure is `Error::Value` naming the TLAS.
    ///
    /// D3D12 and Vulkan read the instances when the GPU runs the build. The build is tracked like
    /// any other operation: it reads the instances' buffer and the BLASes they reference (those
    /// written when it is recorded, and those the list built before it), and writes the TLAS.
    /// A BLAS the instances reference only at submit (a `write` in between) is read from the
    /// list's start: a fix-up and a wait for its last build, or a full barrier first where the
    /// list uses it otherwise. Metal encodes the build now, with the count and BLASes written so
    /// far, and reads the transforms when the GPU runs it: a one-shot list is refused at submit
    /// if the instances were written by the CPU since (see [`TlasInstances`]). Main and compute
    /// lists record it; its submissions wait on the GPU for another queue's work on what it
    /// reads (the instances, their BLASes) and writes (the TLAS).
    pub fn build_tlas_from(&mut self, tlas: &Tlas, instances: &TlasInstances, mode: BuildMode) -> Result<()> {
        let result = self.build_tlas_from_now(tlas, instances, mode);
        self.logged(result, || LoggedOp::BuildTlasFrom { tlas: tlas.clone(), instances: instances.clone(), mode })
    }

    fn build_tlas_from_now(&mut self, tlas: &Tlas, instances: &TlasInstances, mode: BuildMode) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_tlas_from")?;
        self.kind_allows("build_tlas_from", true, false)?;
        self.check_device(&tlas.resource.device)?;
        self.check_device(&instances.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        tlas.state.check_not_adopted("TLAS")?;
        if instances.max > tlas.max_instances() {
            return Err(Error::Value(format!("TLAS instances with room for {}, {} holds at most {}", instances.max, tlas.name(), tlas.max_instances())));
        }
        if mode == BuildMode::Update && !tlas.state.flags.allow_update {
            return Err(Error::Value("update of an acceleration structure created without allow_update".into()));
        }
        let mut uses = Vec::new();
        // An update reads the TLAS too (in place, spec §3.4): the write covers it.
        self.touch(&mut uses, &tlas.resource.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        let native = &instances.inner;
        let op = Op::BuildTlasFrom { tlas: tlas.resource.inner.as_ref(), instances: native.as_ref(), mode };
        if native.encodes_at_record() {
            // Encoded now (Metal), with the count and BLASes written so far: checked at submit
            // against the instances' generation. The BLASes are known now, so they are tracked.
            let w = instances.shared.lock();
            for b in w.blases.iter() {
                self.touch(&mut uses, &b.inner, Access::AccelRead, Stages::ACCEL_BUILD);
            }
            let built = w.built(instances.max);
            let generation = w.generation;
            let blases = w.set.clone();
            // Held while the backend encodes, so it encodes what `generation` wrote.
            self.run(&uses, false, op)?;
            drop(w);
            self.keep_instances(native);
            self.accel.record_from(tlas, instances, mode, Some((generation, built)), None);
            self.accel.built_tlas(resource_key(&tlas.resource.inner), Some(blases), false);
        } else {
            // Read at execution (spec 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not
            // fenced"): the instances' buffer, and the BLASes the instances reference now and
            // those this list built before (the instances may be written to reference them by the
            // submit). Others they reference at submit are read from the list's start (see
            // `Device::submit_parts`).
            self.touch(&mut uses, &instances.shared.buffer, Access::ShaderRead, Stages::ACCEL_BUILD);
            let (generation, mut blases) = {
                let w = instances.shared.lock();
                (w.generation, w.blases.iter().map(|b| b.inner.clone()).collect::<Vec<_>>())
            };
            blases.extend(self.accel.blases_written().filter_map(|k| self.resources.get(&k).cloned()));
            let blases = crate::accel::blas_set(blases.iter());
            // Unique (`blas_set`): pushed directly, as `blas_uses` does.
            self.blas_uses(&mut uses, Some(&blases), Stages::ACCEL_BUILD);
            let seen = blases.iter().map(|(k, _)| *k).collect();
            self.run(&uses, false, op)?;
            self.keep_instances(native);
            self.accel.record_from(tlas, instances, mode, None, Some((generation, seen)));
            self.accel.built_tlas(resource_key(&tlas.resource.inner), Some(blases), true);
        }
        Ok(())
    }

    /// Keep `native` alive with the list (once).
    fn keep_instances(&mut self, native: &Arc<dyn crate::backend::TlasInstancesImpl>) {
        if self.kept.insert(Arc::as_ptr(native) as *const () as usize) {
            self.keep.push(keep(native.clone()));
        }
    }

    /// When the GPU runs this command, copy `count` transforms from `src` at `offset` into
    /// instances `first..first + count` of `instances` (spec 2026-12-03-gpu-tlas-transforms).
    /// Each transform is 12 `f32` (48 bytes, tightly packed): the row-major 3x4 object-to-world
    /// matrix of [`TlasInstance::transform`]. The rest of each instance (BLAS, id, mask, hit
    /// group, flags) is unchanged.
    ///
    /// - **Order:** commands recorded before it, and earlier submissions, see the old
    ///   transforms; commands recorded after it (a [`build_tlas_from`](Self::build_tlas_from) of
    ///   the same instances in particular), and later submissions, see the new ones. A recorded
    ///   list may hold any number of writes and builds of the same instances, each build seeing
    ///   the writes recorded before it.
    /// - **Persistence:** the transforms stay until a later GPU write or a CPU
    ///   [`TlasInstances::write`]. Writes to entries at or past the written count are allowed and
    ///   have no effect (those entries are inactive).
    /// - **Hazards:** `src` is tracked as read by a copy (by a compute pass on Vulkan), so a dispatch that writes it before
    ///   gets the usual barrier. On D3D12 and Vulkan the instances' buffer is tracked too: the
    ///   write writes it and builds from the instances read it, so the usual barriers order them
    ///   (in the list, and against other submissions and queues). On Metal it is a compute
    ///   dispatch that converts the transforms to column-major, and Metal orders it against the
    ///   builds (the instances' buffer is hazard-tracked).
    /// - **The CPU:** [`TlasInstances::write`] is refused while a submission holding this
    ///   command is in flight.
    /// - **No checks on the data:** NaN, infinities or degenerate matrices reach the native build
    ///   as written, and its result is then undefined.
    /// - **Queues:** main and compute lists record it; a copy list refuses it (on D3D12 the
    ///   instances leave the copy in a state copy lists can't use, and on Metal it is a compute
    ///   dispatch). A list that writes transforms into instances waits on the GPU for another
    ///   queue's work that read or wrote the same instances, or wrote `src`.
    ///
    /// `Error::Value` (the list stays usable) on a copy list, inside a render pass, for objects of another
    /// device, a source that is not a buffer or is a Readback buffer, an `offset` that is not a
    /// multiple of 4, a range past the end of `src` or past `instances.max_instances()`.
    /// `count == 0` records nothing. `Error::Unsupported` without ray tracing (D3D12, Vulkan and
    /// Metal have it; WebGPU doesn't).
    pub fn write_tlas_transforms(&mut self, instances: &TlasInstances, src: &Buffer, offset: u64, first: u32, count: u32) -> Result<()> {
        let result = self.write_tlas_transforms_now(instances, src, offset, first, count);
        self.logged(result, || LoggedOp::WriteTlasTransforms { instances: instances.clone(), src: src.clone(), offset, first, count })
    }

    fn write_tlas_transforms_now(&mut self, instances: &TlasInstances, src: &Buffer, offset: u64, first: u32, count: u32) -> Result<()> {
        self.usable()?;
        self.not_in_pass("write_tlas_transforms")?;
        self.kind_allows("write_tlas_transforms", true, false)?;
        self.check_device(&instances.device)?;
        self.check_device(&src.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let info = src.info();
        if !info.is_buffer() || src.inner.is_acceleration_structure() {
            return Err(Error::Value("the source of write_tlas_transforms must be a Buffer".into()));
        }
        crate::not_a_buffer_view(src, "write_tlas_transforms")?;
        if info.heap_type == HeapType::Readback {
            return Err(Error::Value("a READBACK buffer cannot be the source of write_tlas_transforms".into()));
        }
        if offset % 4 != 0 {
            return Err(Error::Value(format!("write_tlas_transforms offset {offset} is not a multiple of 4")));
        }
        match offset.checked_add(48 * count as u64) {
            Some(end) if end <= src.size() => {}
            _ => return Err(Error::Value(format!("{count} transforms of 48 bytes at offset {offset} are past the {} bytes of the source", src.size()))),
        }
        if first as u64 + count as u64 > instances.max as u64 {
            return Err(Error::Value(format!("instances {first}..{}, the TlasInstances holds at most {}", first as u64 + count as u64, instances.max)));
        }
        let native = &instances.inner;
        if count == 0 {
            return Ok(());
        }
        let mut uses = Vec::new();
        let (read, write, stages) = if native.writes_by_dispatch() { (Access::ShaderRead, Access::Storage, Stages::COMPUTE) } else { (Access::CopySrc, Access::CopyDst, Stages::TRANSFER) };
        self.resource_use(&mut uses, src, read, stages)?;
        // The instances' buffer, where the backend reads it at execution (spec
        // 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not fenced"); Metal orders it itself.
        if !native.encodes_at_record() {
            self.touch(&mut uses, &instances.shared.buffer, write, stages);
        }
        self.run(&uses, false, Op::WriteTlasTransforms { instances: native.as_ref(), src: src.inner.as_ref(), offset, first, count })?;
        self.keep_instances(native);
        self.accel.record_write(instances);
        Ok(())
    }

    /// Mark `resources` so that their next use waits for everything before it (an escape
    /// hatch; heap and bindless pipelines are already fenced automatically, unless the
    /// operation has a declaration ([`heap_accesses`](Self::heap_accesses)), in which case
    /// undeclared heap resources are the caller's responsibility).
    pub fn barrier(&mut self, resources: &[&Resource]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("barrier")?;
        let mut keys = Vec::with_capacity(resources.len());
        for r in resources {
            self.check_device(&r.device)?;
            keys.push(crate::tracked_key(&r.inner));
        }
        self.tracker.barrier_on(&keys);
        if self.reusable {
            self.log.push(LoggedOp::Barrier(resources.iter().map(|r| (*r).clone()).collect()));
        }
        Ok(())
    }

    /// Barriers the backend emitted so far (tests: D3D12 and Vulkan count barriers, Metal
    /// counts encoder boundaries and memory barriers, other backends return 0).
    /// [`debug_encoder_count`](Self::debug_encoder_count) counts the Metal encoders themselves.
    #[doc(hidden)]
    pub fn barrier_count(&self) -> usize {
        self.inner.debug_barrier_count()
    }

    /// Acceleration structure build calls recorded so far: on Vulkan, merged builds count once; 0 elsewhere (tests).
    #[doc(hidden)]
    pub fn build_call_count(&self) -> usize {
        self.inner.debug_build_calls()
    }

    /// Scratch bytes this list holds for its builds (tests).
    #[doc(hidden)]
    pub fn scratch_bytes(&self) -> u64 {
        self.inner.debug_scratch_bytes()
    }
}

impl CommandList {
    /// Close a list from [`Device::create_reusable_command_list`] for reuse:
    /// [`Device::submit_recorded`] then submits it as often as needed. The list is consumed
    /// whether it succeeds or not.
    ///
    /// `Error::Value` for a list from [`Device::create_command_list`], with a render pass or a
    /// debug group open; the recorded error on a list a backend error made unusable.
    pub fn finish(self) -> Result<RecordedList> {
        if !self.reusable {
            return Err(Error::Value("finish of a command list from create_command_list: create it with create_reusable_command_list".into()));
        }
        self.usable()?;
        if self.pass.is_some() {
            return Err(Error::Value("finish of a command list with an open render pass: call end_render first".into()));
        }
        self.groups.check_closed("finish")?;
        let CommandList { device, id, kind, queue, inner, tracker, resources, heaps, keep, accel, timestamps, groups, label, log, .. } = self;
        // Without a native body (the backend's lists run once), every submission replays `log`.
        let body = if inner.wants_second_copy() {
            // Two native copies taking turns (D3D12, spec §5.2): the second records the log
            // again. A failure drops this list, which gives back what it took.
            let second = device.native_copy(id, kind, &label, &log)?;
            device.observe(inner.finish_with_second(second))?
        } else {
            device.observe(inner.finish())?
        };
        let parts = SubmitParts { queue, kind, tracker, resources, heaps, accel, timestamps };
        Ok(RecordedList::new(device, id, parts, keep, groups.into_events().into(), label, body, log))
    }

    /// The backend list alone (a second native copy: the recorded list's own parts hold the
    /// same pipelines, versions and resources).
    pub(crate) fn into_inner(self) -> Box<dyn CommandListImpl> {
        self.inner
    }
}

// Creation-time and present-time work, recorded by the core.
impl CommandList {
    /// A full barrier before the next operation (before anything else in an empty list, as the
    /// present path submits it).
    pub(crate) fn full_barrier(&mut self) -> Result<()> {
        self.usable()?;
        let first = self.tracker.ops() == 0;
        self.tracker.full_barrier();
        if !first
            && let Err(e) = self.inner.full_barrier()
        {
            self.poisoned = true;
            return self.device.observe(Err(e));
        }
        Ok(())
    }

    /// Return `sub` of `r`, left in `from` by a list on physical queue `holder`, to the state of
    /// a new resource before the present path reads it (see `CommandListImpl::settle`).
    pub(crate) fn settle(&mut self, r: &Resource, sub: Sub, from: State, holder: QueueIndex) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        let target = crate::tracked_parent(&r.inner).unwrap_or(&r.inner).clone();
        let result = self.inner.settle(target.as_ref(), sub, from, holder);
        self.resources.entry(resource_key(&target)).or_insert(target);
        if let Err(e) = result {
            self.poisoned = true;
            return self.device.observe(Err(e));
        }
        Ok(())
    }

    /// Append, at submit, the return of every resting resource the list used to COMMON (spec
    /// 2026-12-08-native-adopt §4.2): a full barrier, then a settle from the list's final
    /// state. Returns what `DeviceState::commit_rest` takes of each.
    pub(crate) fn rest(&mut self, state: &DeviceState) -> Result<Vec<Rested>> {
        if !state.any_resting(self.tracker.keys()) {
            return Ok(Vec::new());
        }
        let keys: Vec<ResourceKey> = self.tracker.used_keys().into_iter().filter(|k| state.is_resting(*k)).collect();
        self.full_barrier()?;
        let mut rested = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(target) = self.resources.get(&key).cloned() else {
                self.poisoned = true;
                return Err(Error::Backend("resting resources: a resource the list does not hold".into()));
            };
            let states = self.tracker.last_states(key);
            let rest = state.rest_target(key);
            if rest.is_some() && self.queue != crate::stamps::MAIN {
                self.poisoned = true;
                return Err(Error::Unsupported("a swapchain image, or a texture adopted as a render target, is used by main queue lists only".into()));
            }
            for (sub, from) in &states {
                if let Err(e) = settle_to(self.inner.as_mut(), target.as_ref(), *sub, *from, rest, self.queue) {
                    self.poisoned = true;
                    return self.device.observe(Err(e));
                }
            }
            rested.push((key, states.into_iter().map(|(sub, _)| sub).collect(), self.tracker.sub_count(key)));
        }
        Ok(rested)
    }

    /// Initial layout and zero fill of a new texture. Takes the core handle, which exists only
    /// once the texture is tracked (see `Device::track`).
    pub(crate) fn init_texture(&mut self, texture: &Resource) -> Result<()> {
        self.usable()?;
        self.not_in_pass("init_texture")?;
        let mut uses = Vec::new();
        self.resource_use(&mut uses, texture, Access::CopyDst, Stages::TRANSFER)?;
        self.run(&uses, false, Op::InitTexture { texture: texture.inner.as_ref() })
    }
}

#[cfg(test)]
mod tests {
    //! Recording logic against a fake backend (no GPU): poisoning and where full barriers go.
    use super::*;
    use crate::accel::{AccelKind, AccelState};
    use crate::fake::*;
    use crate::RayTracerDesc;
    use crate::{BufferDesc, ColorTarget, ComputeDesc, DepthTarget, HeapType, Load, RasterizerDesc, ShaderBinaryType, ShaderBlob, TextureDesc};
    use std::sync::Mutex;


    fn buffer(device: &Device) -> Resource {
        device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap()
    }

    /// A pipeline the tracker cannot see through (bindless slots).
    fn bindless_compute(device: &Device) -> Compute {
        let blob = ShaderBlob { binary_type: ShaderBinaryType::Spirv, code: vec![0; 4], entry_point: None, workgroup_size: [1, 1, 1] };
        device.create_compute(&blob, ComputeDesc { bindless: 4, ..Default::default() }).unwrap()
    }

    fn is_poisoned(r: Result<()>) -> bool {
        r == Err(Error::Backend(POISONED.into()))
    }

    #[test]
    fn a_backend_error_poisons_the_list() {
        let (device, log) = fake(Some(0));
        let (a, b) = (buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        assert_eq!(list.copy(&a, &b, &CopyRegion::default()), Err(Error::Backend("fake record failure".into())));
        // The tracker counted the failed copy but the backend never recorded it: without
        // poisoning, later operations would get barriers for work that is not in the list.
        assert!(is_poisoned(list.dispatch(&compute, 1, 1, 1, &[])));
        assert!(is_poisoned(list.copy(&a, &b, &CopyRegion::default())));
        assert!(is_poisoned(list.barrier(&[&a])));
        assert_eq!(device.submit(list).unwrap_err(), Error::Backend(POISONED.into()));
        let log = log.lock().unwrap();
        assert_eq!((log.records, log.full_barriers, log.submits.len()), (1, 0, 0));
    }

    #[test]
    fn a_validation_error_does_not_poison_the_list() {
        let (device, log) = fake(None);
        let (other, _) = fake(None);
        let (a, b, c) = (buffer(&device), buffer(&device), buffer(&other));
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.copy(&a, &c, &CopyRegion::default()), Err(Error::Value(_))));
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits, vec![false]);
    }

    #[test]
    fn a_leading_fenced_operation_gets_its_full_barrier_at_submit() {
        let (device, log) = fake(None);
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap();
        let log = log.lock().unwrap();
        assert_eq!((log.full_barriers, log.submits.as_slice()), (0, &[true][..]));
    }

    #[test]
    fn a_later_fenced_operation_gets_its_full_barrier_in_the_list() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap();
        let log = log.lock().unwrap();
        assert_eq!((log.full_barriers, log.submits.as_slice()), (1, &[false][..]));
    }

    const RGBA: crate::Format = crate::Format::R8G8B8A8_UNORM;

    fn blob() -> ShaderBlob {
        ShaderBlob { binary_type: ShaderBinaryType::Spirv, code: vec![0; 4], entry_point: None, workgroup_size: [1, 1, 1] }
    }

    fn texture(device: &Device) -> Texture {
        device.create_texture(TextureDesc::d2(16, 16, RGBA)).unwrap()
    }

    /// A formats-only pipeline (one RGBA target) reading `srv` and writing `uav`.
    fn raster(device: &Device, srv: &[&Resource], uav: &[&Resource], bindless: u32) -> Rasterizer {
        device.create_rasterizer(&blob(), &blob(), RasterizerDesc { rtv_formats: &[RGBA], srv, uav, bindless, ..Default::default() }).unwrap()
    }

    fn color(view: &Texture) -> ColorTarget<'_> {
        ColorTarget { view, load: Load::Clear([0.0; 4]), store: true, resolve: None }
    }

    fn begin(list: &mut CommandList, t: &Texture) {
        list.begin_render(&RenderPassDesc { color: &[color(t)], depth: None }).unwrap();
    }

    fn ops(log: &Arc<Mutex<Log>>) -> Vec<&'static str> {
        log.lock().unwrap().ops.clone()
    }

    fn value(r: Result<()>) -> bool {
        matches!(r, Err(Error::Value(_)))
    }

    #[test]
    fn a_pass_reaches_the_backend_at_end_render_after_its_barriers() {
        let (device, log) = fake(None);
        let (a, b, ib) = (buffer(&device), buffer(&device), buffer(&device));
        let t = texture(&device);
        let r = raster(&device, &[&a], &[], 0);
        let mut list = device.create_command_list().unwrap();
        // b is written first: the pass's read of it needs a barrier, before the pass.
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        begin(&mut list, &t);
        list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        r.bind_srv(0, &b).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &[]).unwrap();
        assert_eq!(ops(&log), ["Copy"], "nothing of the pass before end_render");
        list.end_render().unwrap();
        assert_eq!(ops(&log), ["Copy", "barriers", "BeginRender", "SetViewport", "Draw", "SetIndexBuffer", "DrawIndexed", "EndRender"]);
        assert_eq!(log.lock().unwrap().untracked, Some(false));
        device.submit(list).unwrap();
    }

    /// A backend that places the barriers itself gets the pass as it is recorded, refused calls
    /// left out, and the core's checks and tracking are the buffered pass's.
    #[test]
    fn a_direct_pass_reaches_the_backend_as_it_is_recorded() {
        let (device, log) = fake(None);
        log.lock().unwrap().direct_passes = true;
        let (a, b, ib) = (buffer(&device), buffer(&device), buffer(&device));
        let t = texture(&device);
        let (r, writes) = (raster(&device, &[&a], &[], 0), raster(&device, &[], &[&a], 0));
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        assert_eq!(ops(&log), ["BeginRender"]);
        list.push_group("draws");
        list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        // Read by the draw above: written in the same pass, it needs a barrier.
        assert!(value(list.draw(&writes, 3, 1, 0, 0, &[])));
        assert!(value(list.draw_indexed(&r, 3, 1, 0, 0, 0, &[])), "no index buffer yet");
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &[]).unwrap();
        list.pop_group().unwrap();
        let recorded = ["BeginRender", "Push", "SetViewport", "Draw", "SetIndexBuffer", "DrawIndexed", "Pop"];
        assert_eq!(ops(&log), recorded);
        list.end_render().unwrap();
        // The pass is one operation of the tracker still: what it read is written after it.
        list.copy(&b, &a, &CopyRegion::default()).unwrap();
        let after: Vec<_> = ops(&log)[recorded.len()..].iter().copied().filter(|o| *o != "barriers").collect();
        assert_eq!(after, ["EndRender", "Copy"]);
        assert!(log.lock().unwrap().barrier_log.iter().any(|(before, after, _)| (*before, *after) == (Access::ShaderRead, Access::CopyDst)));
        device.submit(list).unwrap();
    }

    #[test]
    fn a_direct_pass_the_backend_refuses_poisons_the_list() {
        for at in 0..2 {
            let (device, log) = fake(Some(at));
            log.lock().unwrap().direct_passes = true;
            let t = texture(&device);
            let r = raster(&device, &[], &[], 0);
            let mut list = device.create_command_list().unwrap();
            let begun = list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: None });
            assert_eq!(begun.is_err(), at == 0);
            if at == 1 {
                assert!(list.draw(&r, 3, 1, 0, 0, &[]).is_err());
            }
            assert!(matches!(list.draw(&r, 3, 1, 0, 0, &[]), Err(Error::Backend(_))), "poisoned");
            assert!(list.end_render().is_err());
        }
    }

    /// A draw of the last draw's pipeline and bindings skips their checks: only while nothing
    /// they depend on changed.
    #[test]
    fn a_repeated_draw_is_checked_again_once_something_changed() {
        for direct in [false, true] {
            let (device, log) = fake(None);
            log.lock().unwrap().direct_passes = direct;
            let (a, b) = (buffer(&device), buffer(&device));
            let (t, other) = (texture(&device), texture(&device));
            let (r, writes) = (raster(&device, &[&a], &[], 0), raster(&device, &[], &[&b], 0));
            let mut list = device.create_command_list().unwrap();
            begin(&mut list, &t);
            for _ in 0..3 {
                list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            }
            // Another binding, and one the pass refuses.
            r.bind_srv(0, &b).unwrap();
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            r.bind_srv(0, &t).unwrap();
            assert!(value(list.draw(&r, 3, 1, 0, 0, &[])), "a target of the pass");
            assert!(value(list.draw(&r, 3, 1, 0, 0, &[])), "still refused");
            assert!(value(list.draw(&writes, 3, 1, 0, 0, &[])), "read above");
            r.bind_srv(0, &a).unwrap();
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            // A new pass knows nothing of the last one's draw.
            begin(&mut list, &other);
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            // A storage write never repeats unchecked.
            begin(&mut list, &other);
            list.draw(&writes, 3, 1, 0, 0, &[]).unwrap();
            assert!(value(list.draw(&writes, 3, 1, 0, 0, &[])));
            list.end_render().unwrap();
            assert_eq!(ops(&log).iter().filter(|o| **o == "Draw").count(), 7);
            // Both buffers were seen: the copy into each waits for its read.
            let c = buffer(&device);
            list.copy(&c, &a, &CopyRegion::default()).unwrap();
            assert!(log.lock().unwrap().barrier_log.iter().any(|(before, after, _)| (*before, *after) == (Access::ShaderRead, Access::CopyDst)));
            device.submit(list).unwrap();
        }
    }

    #[test]
    fn an_empty_pass_still_clears() {
        let (device, log) = fake(None);
        let t = texture(&device);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        list.end_render().unwrap();
        assert_eq!(ops(&log), ["BeginRender", "EndRender"]);
        device.submit(list).unwrap();
    }

    #[test]
    fn a_fenced_pass_gets_full_barriers_around_it() {
        let (device, log) = fake(None);
        let (a, b, c, d) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
        let t = texture(&device);
        let r = raster(&device, &[], &[], 4);
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        begin(&mut list, &t);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        // After the pass everything is unknown: the next first use waits for it.
        list.copy(&c, &d, &CopyRegion::default()).unwrap();
        assert_eq!(ops(&log), ["Copy", "full_barrier", "BeginRender", "Draw", "EndRender", "full_barrier", "Copy"]);
        assert_eq!(log.lock().unwrap().untracked, Some(true));
        device.submit(list).unwrap();
    }

    #[test]
    fn a_leading_fenced_pass_gets_its_full_barrier_at_submit() {
        let (device, log) = fake(None);
        let t = texture(&device);
        let r = raster(&device, &[], &[], 4);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap();
        let log = log.lock().unwrap();
        assert_eq!((log.full_barriers, log.submits.as_slice()), (0, &[true][..]));
    }

    #[test]
    fn a_backend_error_at_end_render_poisons_the_list() {
        let (device, log) = fake(Some(1));
        let t = texture(&device);
        let r = raster(&device, &[], &[], 0);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        assert_eq!(list.end_render(), Err(Error::Backend("fake record failure".into())));
        assert!(is_poisoned(list.end_render()));
        assert!(is_poisoned(list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: None })));
        assert_eq!(device.submit(list).unwrap_err(), Error::Backend(POISONED.into()));
        assert_eq!(log.lock().unwrap().submits.len(), 0);
    }

    #[test]
    fn pass_rules_are_validation_errors() {
        let (device, log) = fake(None);
        let (a, b, counter) = (buffer(&device), buffer(&device), buffer(&device));
        let t = texture(&device);
        let r = raster(&device, &[], &[&counter], 0);
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        // Outside a pass.
        assert!(value(list.draw(&r, 3, 1, 0, 0, &[])), "rule 4");
        assert!(value(list.clear(&r, [0.0; 4])), "rule 4, clear");
        assert!(value(list.set_scissor(Rect { x: 0, y: 0, width: 1, height: 1 })));
        assert!(value(list.end_render()));
        // Inside one.
        begin(&mut list, &t);
        assert!(value(list.dispatch(&compute, 1, 1, 1, &[])));
        assert!(value(list.copy(&a, &b, &CopyRegion::default())));
        assert!(value(list.barrier(&[&a])));
        assert!(value(list.draw_indexed(&r, 3, 1, 0, 0, 0, &[])), "no index buffer");
        assert!(value(list.set_index_buffer(&a, 2, IndexFormat::U32)), "unaligned index offset");
        assert!(value(list.set_index_buffer(&t, 0, IndexFormat::U32)), "a texture as index buffer");
        let rb = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        assert!(value(list.set_index_buffer(&rb, 0, IndexFormat::U32)), "a readback buffer as index buffer");
        list.set_index_buffer(&a, 0, IndexFormat::U16).unwrap();
        assert!(value(list.draw_indexed(&r, 128, 1, 1, 0, 0, &[])), "indices past the end");
        assert!(value(list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 0.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 })));
        assert!(value(list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.5, max_depth: 0.4 })));
        assert!(value(list.set_scissor(Rect { x: 8, y: 0, width: 9, height: 1 })));
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        assert!(value(list.draw(&r, 3, 1, 0, 0, &[])), "UAV hazard in a pass");
        let mut open = device.create_command_list().unwrap();
        begin(&mut open, &t);
        assert!(value(device.submit(open).map(|_| ())), "submit with an open pass");
        // None of this poisoned the list: the pass ends and submits.
        list.end_render().unwrap();
        device.submit(list).unwrap();
        assert_eq!(ops(&log).iter().filter(|o| **o == "Draw").count(), 1);
    }

    #[test]
    fn pass_targets_are_validated() {
        let (device, _) = fake(None);
        let (t, small, buf) = (texture(&device), device.create_texture(TextureDesc::d2(8, 8, RGBA)).unwrap(), buffer(&device));
        let depth = device.create_texture(TextureDesc::d2(16, 16, crate::Format::D32_FLOAT)).unwrap();
        let volume = device.create_texture(TextureDesc::d3(16, 16, 2, RGBA)).unwrap();
        let mut list = device.create_command_list().unwrap();
        let mut refused = |color: &[ColorTarget<'_>], depth: Option<DepthTarget<'_>>| value(list.begin_render(&RenderPassDesc { color, depth }));
        assert!(refused(&[], None), "no target");
        assert!(refused(&[color(&t); 9], None), "nine targets");
        assert!(refused(&[color(&t), color(&small)], None), "two sizes");
        assert!(refused(&[color(&depth)], None), "depth as colour");
        assert!(refused(&[color(&buf)], None), "a buffer");
        assert!(refused(&[color(&volume)], None), "a 3D texture");
        assert!(refused(&[color(&t), color(&t)], None), "one texture twice");
        assert!(refused(&[], Some(DepthTarget { view: &t, load: Load::Load, store: true, stencil: Load::DontCare, resolve: None })), "colour as depth");
        list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: Some(DepthTarget { view: &depth, load: Load::Clear(1.0), store: false, stencil: Load::DontCare, resolve: None }) }).unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: None })), "nested");
        list.end_render().unwrap();
    }

    #[test]
    fn targets_must_support_attachments() {
        let (device, _) = fake(None);
        let sparse = device.create_texture(TextureDesc { sparse: true, ..TextureDesc::d2(16, 16, RGBA) }).unwrap();
        let array = device.create_texture(TextureDesc { slices: 2, ..TextureDesc::d2(16, 16, RGBA) }).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&sparse)], depth: None })), "sparse");
        // One view per slice, on a device with views (the fake one has none).
        assert!(matches!(list.begin_render(&RenderPassDesc { color: &[color(&array)], depth: None }), Err(Error::Unsupported(_))), "array");
        device.submit(list).unwrap();
    }

    #[test]
    fn depth_clear_values_are_in_zero_one() {
        let (device, log) = fake(None);
        let t = texture(&device);
        let depth = device.create_texture(TextureDesc::d2(16, 16, crate::Format::D32_FLOAT)).unwrap();
        let mut list = device.create_command_list().unwrap();
        for bad in [1.5, -0.25, f32::NAN, f32::INFINITY] {
            let d = DepthTarget { view: &depth, load: Load::Clear(bad), store: true, stencil: Load::DontCare, resolve: None };
            assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: Some(d) })), "{bad}");
        }
        // Refused before the pass opened, without poisoning the list.
        assert!(list.pass.is_none());
        for good in [0.0, 1.0] {
            list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: Some(DepthTarget { view: &depth, load: Load::Clear(good), store: true, stencil: Load::DontCare, resolve: None }) }).unwrap();
            list.end_render().unwrap();
        }
        device.submit(list).unwrap();
        assert_eq!(ops(&log).iter().filter(|o| **o == "BeginRender").count(), 2);
    }

    #[test]
    fn stencil_load_needs_a_stencil_plane() {
        // Spec §10.1, ruling R3: Load or Clear of a stencil the target lacks is an error; DontCare is fine.
        let (device, _) = fake(None);
        let t = texture(&device);
        let depth = device.create_texture(TextureDesc::d2(16, 16, crate::Format::D32_FLOAT)).unwrap();
        let mut list = device.create_command_list().unwrap();
        for bad in [Load::Load, Load::Clear(1)] {
            let d = DepthTarget { view: &depth, load: Load::Clear(1.0), store: true, stencil: bad, resolve: None };
            assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: Some(d) })), "{bad:?}");
        }
        assert!(list.pass.is_none());
        let d = DepthTarget { view: &depth, load: Load::Clear(1.0), store: true, stencil: Load::DontCare, resolve: None };
        list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: Some(d) }).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap();
    }

    #[test]
    fn baked_targets_must_support_attachments() {
        let (device, _) = fake(None);
        let sparse = device.create_texture(TextureDesc { sparse: true, ..TextureDesc::d2(16, 16, RGBA) }).unwrap();
        let r = device.create_rasterizer(&blob(), &blob(), RasterizerDesc { rtv: &[&sparse], ..Default::default() });
        assert!(matches!(r, Err(Error::Value(_))), "a sparse baked target");
        let t = texture(&device);
        assert!(device.create_rasterizer(&blob(), &blob(), RasterizerDesc { rtv: &[&t], ..Default::default() }).is_ok());
    }

    #[test]
    fn a_device_without_rasterizers_has_no_passes() {
        let (device, log) = fake(None);
        let t = texture(&device);
        log.lock().unwrap().no_rasterizer = true;
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.begin_render(&RenderPassDesc { color: &[color(&t)], depth: None }), Err(Error::Unsupported(_))));
        // Refused before the pass opened: the list is usable and empty.
        device.submit(list).unwrap();
        assert!(ops(&log).is_empty());
    }

    #[test]
    fn indexed_indirect_draws_take_20_byte_arguments() {
        let (device, log) = fake(None);
        let (args, ib) = (buffer(&device), buffer(&device));
        let t = texture(&device);
        let r = raster(&device, &[], &[], 0);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        assert!(value(list.draw_indexed_indirect(&r, DrawIndirect::multi(&args, 0, 1, 20), &[])), "no index buffer");
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        assert!(value(list.set_index_buffer(&ib, 260, IndexFormat::U32)), "offset past the end");
        assert!(value(list.set_index_buffer(&ib, 256, IndexFormat::U32)), "offset at the end (an empty index buffer)");
        list.set_index_buffer(&ib, 252, IndexFormat::U32).unwrap();
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        assert!(value(list.draw_indexed_indirect(&r, DrawIndirect::new(&args, 0), &[])), "stride 16");
        list.draw_indexed_indirect(&r, DrawIndirect::multi(&args, 0, 2, 20), &[]).unwrap();
        // Overflowing ranges are refused, not wrapped.
        assert!(value(list.draw_indexed_indirect(&r, DrawIndirect::multi(&args, u64::MAX - 3, 1, 20), &[])), "offset overflow");
        assert!(value(list.draw_indirect(&r, DrawIndirect::new(&args, u64::MAX - 3), &[])), "offset overflow, not indexed");
        list.end_render().unwrap();
        device.submit(list).unwrap();
        assert!(ops(&log).contains(&"other"), "DrawIndexedIndirect reached the backend");
    }

    #[test]
    fn viewports_must_be_finite_and_bounded() {
        let (device, _) = fake(None);
        let t = texture(&device);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        let v = Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 };
        list.set_viewport(v).unwrap();
        list.set_viewport(Viewport { x: -32768.0, width: 65535.0, ..v }).unwrap();
        assert!(value(list.set_viewport(Viewport { x: f32::NAN, ..v })));
        assert!(value(list.set_viewport(Viewport { width: f32::INFINITY, ..v })));
        assert!(value(list.set_viewport(Viewport { x: -40000.0, ..v })));
        assert!(value(list.set_viewport(Viewport { y: 32760.0, height: 16.0, ..v })));
        list.end_render().unwrap();
    }

    #[test]
    fn a_baked_pipeline_in_a_pass_does_not_use_its_baked_targets() {
        let (device, _) = fake(None);
        let (t, baked) = (texture(&device), texture(&device));
        let r = device.create_rasterizer(&blob(), &blob(), RasterizerDesc { rtv: &[&baked], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        let keys: Vec<ResourceKey> = list.pass.as_ref().unwrap().uses().iter().map(|u| u.key).collect();
        assert_eq!(keys, [resource_key(t.backend_impl())]);
        list.end_render().unwrap();
        device.submit(list).unwrap();
    }

    fn lost_with(r: Result<()>, why: &str) -> bool {
        matches!(r, Err(Error::DeviceLost { reason, report: None }) if reason == why)
    }

    #[test]
    fn a_lost_device_refuses_every_later_call() {
        let (device, _) = fake(None);
        let b = buffer(&device);
        let mut list = device.create_command_list().unwrap();
        let fence = device.submit(device.create_command_list().unwrap()).unwrap();
        assert!(!device.is_lost());
        device.debug_lose("test hook");
        assert!(device.is_lost());
        assert!(lost_with(fence.wait(), "test hook"));
        assert!(lost_with(list.barrier(&[&b]), "test hook"));
        assert!(lost_with(device.create_command_list().map(|_| ()), "test hook"));
        assert!(lost_with(device.create_buffer(BufferDesc { size: 16, ..Default::default() }).map(|_| ()), "test hook"));
        assert!(lost_with(device.submit(list).map(|_| ()), "test hook"));
        // The first reason stays.
        device.debug_lose("another");
        assert!(lost_with(device.create_command_list().map(|_| ()), "test hook"));
    }

    #[test]
    fn a_loss_the_backend_reports_is_sticky() {
        let (device, log) = fake(None);
        log.lock().unwrap().lose_on_submit = true;
        assert!(lost_with(device.submit(device.create_command_list().unwrap()).map(|_| ()), "fake removal"));
        assert!(device.is_lost());
        log.lock().unwrap().lose_on_submit = false;
        assert!(lost_with(device.create_command_list().map(|_| ()), "fake removal"));
    }

    #[test]
    fn groups_in_a_pass_reach_the_backend_in_order_at_end_render() {
        let (device, log) = fake(None);
        let t = texture(&device);
        let r = raster(&device, &[], &[], 0);
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        begin(&mut list, &t);
        list.push_group("draws");
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.marker("first draw");
        list.pop_group().unwrap();
        assert_eq!(log.lock().unwrap().groups, ["push frame 1"], "the pass's groups wait for end_render");
        list.end_render().unwrap();
        list.pop_group().unwrap();
        device.submit(list).unwrap();
        let log = log.lock().unwrap();
        let ops: Vec<&str> = log.ops.iter().copied().filter(|o| *o != "barriers").collect();
        assert_eq!(ops, ["Push", "BeginRender", "Push", "Draw", "Marker", "Pop", "EndRender", "Pop"]);
        assert_eq!(log.groups, ["push frame 1", "push draws 2", "marker first draw 3", "pop 4", "pop 5"]);
    }

    #[test]
    fn refused_group_calls_record_nothing() {
        let (device, log) = fake(None);
        let mut list = device.create_command_list().unwrap();
        assert_eq!(list.pop_group(), Err(Error::Value("pop_group with no open debug group".into())));
        list.push_group(&"x".repeat(100));
        // R13: without a pass, end_render says so, whatever groups are open.
        assert_eq!(list.end_render(), Err(Error::Value("end_render without begin_render".into())));
        assert!(matches!(device.submit(list).err().unwrap(), Error::Value(m) if m.contains(&"x".repeat(64)) && !m.contains(&"x".repeat(65))));
        assert!(log.lock().unwrap().submits.is_empty());
        // A refused pop takes no number: the push above was 1.
        let mut list = device.create_command_list().unwrap();
        list.marker("m");
        device.debug_lose("test hook");
        list.push_group("after the loss");
        list.marker("after the loss");
        assert!(lost_with(list.pop_group(), "test hook"));
        // The backend (capture tools) got the whole name; the stored one above is cut to 64 bytes.
        assert_eq!(log.lock().unwrap().groups, [format!("push {} 1", "x".repeat(100)), "marker m 2".into()]);
    }

    /// Spec 2026-12-02 §6 rules 5, 6, 8 and 9 (Q6): refused before the tracker moves, so the
    /// list stays usable.
    #[test]
    fn dispatch_indirect_checks_its_arguments() {
        let (device, log) = fake(None);
        let c = device.create_compute(&blob(), ComputeDesc::default()).unwrap();
        let args = buffer(&device);
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let t = texture(&device);
        let mut list = device.create_command_list().unwrap();
        for (r, offset, why) in [(&args, 2, "unaligned"), (&args, 248, "past the end"), (&args, u64::MAX - 3, "overflow"), (&readback, 0, "readback"), (&t, 0, "texture")] {
            assert!(matches!(list.dispatch_indirect(&c, r, offset, &[]), Err(Error::Value(_))), "{why}");
        }
        // The last 12 bytes, at an aligned offset: accepted.
        list.dispatch_indirect(&c, &args, 244, &[]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().ops.iter().filter(|o| **o == "DispatchIndirect").count(), 1);
    }

    /// Spec 2026-12-02 §5: the argument buffer is tracked with the access the backend reads it
    /// with (D3D12 copies it, Metal reads it in a shader, Vulkan fetches it as arguments).
    #[test]
    fn dispatch_rays_indirect_tracks_args_with_the_backend_access() {
        for (access, stages) in [(Access::Indirect, Stages::INDIRECT), (Access::CopySrc, Stages::TRANSFER), (Access::ShaderRead, Stages::COMPUTE)] {
            let (device, log) = fake(None);
            log.lock().unwrap().rays_access = Some((access, stages));
            let (src, args) = (buffer(&device), buffer(&device));
            let rt = device.create_raytracer(&blob(), RayTracerDesc::default()).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.copy(&src, &args, &CopyRegion::default()).unwrap();
            list.dispatch_rays_indirect(&rt, &args, 16, &[]).unwrap();
            device.submit(list).unwrap();
            let log = log.lock().unwrap();
            assert_eq!(log.ops, vec!["Copy", "barriers", "DispatchRaysIndirect"], "{access:?}");
            assert_eq!(log.barrier_after, vec![access]);
        }
    }

    /// Spec 2026-12-02 §6: every refusal comes before the tracker moves, so the list stays
    /// usable; the capability check is the list call's own (Q4).
    #[test]
    fn dispatch_rays_indirect_refusals_leave_the_list_usable() {
        let (device, log) = fake(None);
        let (other, _) = fake(None);
        let rt = device.create_raytracer(&blob(), RayTracerDesc { push_size: 4, ..Default::default() }).unwrap();
        let args = buffer(&device);
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let sparse = device.create_buffer(BufferDesc { size: 256, sparse: true, ..Default::default() }).unwrap();
        let foreign = buffer(&other);
        let t = texture(&device);
        let mut list = device.create_command_list().unwrap();
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 2, &[])), "unaligned");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 248, &[])), "past the end");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, u64::MAX - 3, &[])), "overflow");
        assert!(value(list.dispatch_rays_indirect(&rt, &t, 0, &[])), "texture");
        assert!(value(list.dispatch_rays_indirect(&rt, &readback, 0, &[])), "readback");
        assert!(value(list.dispatch_rays_indirect(&rt, &sparse, 0, &[])), "sparse");
        assert!(value(list.dispatch_rays_indirect(&rt, &foreign, 0, &[])), "another device");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[0; 8])), "push");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[])), "in a pass");
        list.end_render().unwrap();
        log.lock().unwrap().no_rt_pipeline = true;
        assert!(matches!(list.dispatch_rays_indirect(&rt, &args, 0, &[]), Err(Error::Unsupported(_))), "capability");
        log.lock().unwrap().no_rt_pipeline = false;
        // The last 12 bytes at an aligned offset, with push constants: accepted.
        list.dispatch_rays_indirect(&rt, &args, 244, &[1, 2, 3, 4]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().ops.iter().filter(|o| **o == "DispatchRaysIndirect").count(), 1);
    }

    // Reusable lists (spec 2026-12-02-reusable-command-lists §3.1, §4.2 to §4.5).

    /// A reusable list copying `a` into `b`, finished.
    fn recorded_copy(device: &Device, a: &Resource, b: &Resource) -> RecordedList {
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(a, b, &CopyRegion::default()).unwrap();
        list.finish().unwrap()
    }

    fn recorded_fulls(log: &Arc<Mutex<Log>>) -> Vec<bool> {
        log.lock().unwrap().recorded_submits.iter().map(|(_, full)| *full).collect()
    }

    #[test]
    fn finish_needs_a_reusable_list() {
        let (device, log) = fake(None);
        let list = device.create_command_list().unwrap();
        assert!(value(list.finish().map(|_| ())));
        device.create_reusable_command_list().unwrap().finish().unwrap();
        assert_eq!(log.lock().unwrap().created, [false, true], "the backend is told which lists are reusable");
    }

    #[test]
    fn finish_refuses_an_open_group() {
        let (device, _) = fake(None);
        let mut list = device.create_reusable_command_list().unwrap();
        list.push_group("frame");
        assert!(value(list.finish().map(|_| ())));
    }

    #[test]
    fn finish_refuses_an_open_pass() {
        let (device, _) = fake(None);
        let t = texture(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        begin(&mut list, &t);
        assert!(value(list.finish().map(|_| ())));
    }

    #[test]
    fn finish_refuses_a_poisoned_list() {
        let (device, _) = fake(Some(0));
        let (a, b) = (buffer(&device), buffer(&device));
        let mut list = device.create_reusable_command_list().unwrap();
        assert!(list.copy(&a, &b, &CopyRegion::default()).is_err());
        assert_eq!(list.finish().err(), Some(Error::Backend(POISONED.into())));
    }

    #[test]
    fn a_recorded_list_submits_many_times() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let recorded = recorded_copy(&device, &a, &b);
        let fences: Vec<Fence> = (0..3).map(|_| device.submit_recorded(&recorded).unwrap()).collect();
        for f in &fences {
            f.wait().unwrap();
        }
        assert_eq!(recorded.debug_submit_count(), 3);
        let log = log.lock().unwrap();
        assert_eq!(log.recorded_submits.len(), 3);
        assert!(log.submits.is_empty(), "no one-shot submission");
    }

    #[test]
    fn resubmits_need_no_transitions() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let recorded = recorded_copy(&device, &a, &b);
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap();
        let log = log.lock().unwrap();
        let (first, second) = (&log.recorded_submits[0].0, &log.recorded_submits[1].0);
        assert!(first.iter().any(|(before, after)| before != after), "new resources transition: {first:?}");
        // The list's exit states are its entry states: only the write after the earlier
        // submission's write remains (a hazard, not a transition).
        assert_eq!(second, &[(Access::CopyDst, Access::CopyDst)]);
    }

    #[test]
    fn fixups_follow_the_device_state() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        let mut copy = device.create_command_list().unwrap();
        copy.copy(&b, &a, &CopyRegion::default()).unwrap();
        device.submit(copy).unwrap();
        device.submit_recorded(&recorded).unwrap();
        let log = log.lock().unwrap();
        assert!(log.recorded_submits[1].0.contains(&(Access::CopySrc, Access::Storage)), "{:?}", log.recorded_submits[1].0);
    }

    #[test]
    fn builds_submit_full_after_the_first() {
        let (device, log) = fake(None);
        // The fake has no ray tracing: a build record without a backend build.
        let blas = Arc::new(AccelState::new(AccelKind::Blas(Vec::new()), crate::AccelFlags::default()));
        let mut list = device.create_reusable_command_list().unwrap();
        list.accel.record(&blas, Built::Blas(Vec::new()));
        let recorded = list.finish().unwrap();
        for _ in 0..3 {
            device.submit_recorded(&recorded).unwrap();
        }
        assert_eq!(recorded_fulls(&log), [false, true, true]);
        // Without builds, resubmissions need no full barrier.
        let (a, b) = (buffer(&device), buffer(&device));
        let plain = recorded_copy(&device, &a, &b);
        for _ in 0..2 {
            device.submit_recorded(&plain).unwrap();
        }
        assert_eq!(recorded_fulls(&log)[3..], [false, false]);
    }

    #[test]
    fn the_fence_keeps_the_recorded_list() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let recorded = recorded_copy(&device, &a, &b);
        let fence = device.submit_recorded(&recorded).unwrap();
        drop(recorded);
        assert_eq!(log.lock().unwrap().recorded_drops, 0);
        drop(fence);
        assert_eq!(log.lock().unwrap().recorded_drops, 1);
    }

    #[test]
    fn a_lost_device_refuses_submit_recorded() {
        let (device, log) = fake(None);
        let recorded = device.create_reusable_command_list().unwrap().finish().unwrap();
        device.debug_lose("test hook");
        assert!(lost_with(device.submit_recorded(&recorded).map(|_| ()), "test hook"));
        assert!(log.lock().unwrap().recorded_submits.is_empty());
    }

    #[test]
    fn submit_takes_a_reusable_list_once() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let log = log.lock().unwrap();
        assert_eq!((log.submits.as_slice(), log.recorded_submits.len()), (&[false][..], 0));
    }

    #[test]
    fn a_busy_body_replays_the_log() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let recorded = recorded_copy(&device, &a, &b);
        log.lock().unwrap().recorded_busy = true;
        device.submit_recorded(&recorded).unwrap();
        {
            let log = log.lock().unwrap();
            assert_eq!((log.recorded_submits.len(), log.submits.len(), log.copies.len()), (0, 1, 2), "recorded once, replayed once");
        }
        log.lock().unwrap().recorded_busy = false;
        device.submit_recorded(&recorded).unwrap();
        assert_eq!(log.lock().unwrap().recorded_submits.len(), 1);
        assert_eq!((recorded.debug_replays(), recorded.debug_submit_count()), (1, 1));
    }

    /// A fake device whose reusable lists have no native body (Metal and WebGPU).
    fn replaying(breadcrumbs: bool) -> (Device, Arc<Mutex<Log>>) {
        let log = Arc::new(Mutex::new(Log { no_native: true, ..Default::default() }));
        (Device::wrap(Arc::new(FakeDevice::new(log.clone())), breadcrumbs), log)
    }

    /// The backend calls since the last `take`, and the group commands.
    fn take_ops(log: &Arc<Mutex<Log>>) -> (Vec<&'static str>, Vec<String>) {
        let mut log = log.lock().unwrap();
        (std::mem::take(&mut log.ops), std::mem::take(&mut log.groups))
    }

    #[test]
    fn a_replay_records_the_same_operations() {
        let (device, log) = replaying(false);
        let (a, b, ib) = (buffer(&device), buffer(&device), buffer(&device));
        let t = texture(&device);
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
        let r = raster(&device, &[&a], &[], 0);
        let mut list = device.create_reusable_command_list().unwrap();
        list.push_group("frame");
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.dispatch(&c, 1, 2, 3, &[]).unwrap();
        list.marker("half");
        begin(&mut list, &t);
        list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.set_index_buffer(&ib, 0, IndexFormat::U16).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        list.pop_group().unwrap();
        // A refused call is not logged.
        assert!(value(list.end_render()));
        let recorded_ops = take_ops(&log);
        let recorded = list.finish().unwrap();
        for _ in 0..2 {
            device.submit_recorded(&recorded).unwrap();
            assert_eq!(take_ops(&log), recorded_ops, "the same backend calls, with the recorded group numbers");
        }
        let log = log.lock().unwrap();
        assert_eq!((log.submits.len(), log.recorded_submits.len(), recorded.debug_replays()), (2, 0, 2));
        assert_eq!(log.created, [true, false, false], "replays record into one-shot lists");
    }

    /// Spec §5.2: a backend that keeps two native copies gets the second recorded from the log at
    /// `finish`, into a one-shot list with the same backend calls and group numbers.
    #[test]
    fn a_second_copy_records_the_log_again() {
        let (device, log) = fake(None);
        log.lock().unwrap().second_copy = true;
        let (a, b) = (buffer(&device), buffer(&device));
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
        let rt = device.create_raytracer(&blob(), RayTracerDesc::default()).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_label("tick");
        list.push_group("frame");
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.dispatch(&c, 1, 2, 3, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &a, 0, &[]).unwrap();
        list.pop_group().unwrap();
        let recorded_ops = take_ops(&log);
        let recorded = list.finish().unwrap();
        assert_eq!(take_ops(&log), recorded_ops, "the second copy records the same calls");
        let log = log.lock().unwrap();
        assert_eq!(log.second_copies, 1);
        assert_eq!(log.created, [true, false], "the second copy records into a one-shot list");
        assert_eq!(log.labels, ["tick", "tick"]);
        drop(log);
        // Both copies belong to one body: submissions execute it natively.
        device.submit_recorded(&recorded).unwrap();
        assert_eq!((recorded.debug_submit_count(), recorded.debug_replays()), (1, 0));
    }

    /// A recorded dispatch_rays_indirect replays with its arguments buffer and offset.
    #[test]
    fn a_replay_records_dispatch_rays_indirect() {
        let (device, log) = replaying(false);
        let (src, args) = (buffer(&device), buffer(&device));
        let rt = device.create_raytracer(&blob(), RayTracerDesc::default()).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&src, &args, &CopyRegion::default()).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 16, &[]).unwrap();
        let recorded_ops = take_ops(&log);
        assert_eq!(recorded_ops.0, ["Copy", "barriers", "DispatchRaysIndirect"]);
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        assert_eq!(take_ops(&log), recorded_ops);
        assert_eq!(recorded.debug_replays(), 1);
    }

    #[test]
    fn a_rebind_after_finish_does_not_reach_the_replay() {
        let (device, log) = replaying(false);
        let a = buffer(&device);
        let b = device.create_buffer(BufferDesc { size: 512, ..Default::default() }).unwrap();
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&a], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        c.bind_uav(0, &b).unwrap();
        device.submit_recorded(&recorded).unwrap();
        let log = log.lock().unwrap();
        // A new resource enters the list's state: the replay's fix-ups name what it uses.
        assert_eq!(log.fixups.last().unwrap().iter().map(|f| (f.0, f.2)).collect::<Vec<_>>(), [(256, Access::Storage)]);
    }

    #[test]
    fn a_replay_uses_the_recorded_push_bytes_and_regions() {
        let (device, log) = replaying(false);
        let (a, b) = (buffer(&device), buffer(&device));
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&b], push_size: 8, ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        let mut push = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        list.dispatch(&c, 1, 1, 1, &push).unwrap();
        let region = CopyRegion { size: 16, src_offset: 4, dst_offset: 32, ..Default::default() };
        list.copy(&a, &b, &region).unwrap();
        // The caller's buffer changes after recording: the log owns its own copy.
        push.fill(0);
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        let log = log.lock().unwrap();
        assert_eq!(log.pushes, [vec![1u8, 2, 3, 4, 5, 6, 7, 8], vec![1, 2, 3, 4, 5, 6, 7, 8]]);
        assert_eq!(log.copies.len(), 2);
        assert_eq!(log.copies[0], log.copies[1]);
        assert!(matches!(log.copies[1], crate::ResolvedCopy::BufferToBuffer { size: 16, src_offset: 4, dst_offset: 32 }), "{:?}", log.copies[1]);
    }

    #[test]
    fn a_replay_copies_the_label() {
        let (device, log) = replaying(false);
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_label("frame");
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        recorded.set_label("tick");
        device.submit_recorded(&recorded).unwrap();
        assert_eq!(log.lock().unwrap().labels, ["frame", "frame", "tick"]);
    }

    #[test]
    fn a_replay_is_a_submission_of_the_recorded_list() {
        let (device, _) = replaying(true);
        let mut list = device.create_reusable_command_list().unwrap();
        let id = list.id;
        list.set_label("tick");
        list.push_group("frame");
        list.pop_group().unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap();
        let table = device.lost.in_flight();
        assert_eq!(table.iter().map(|f| (f.id, f.submission, f.label.as_str())).collect::<Vec<_>>(), [(id, 1, "tick"), (id, 2, "tick")]);
        assert!(Arc::ptr_eq(&table[0].events, &table[1].events), "the recorded events are shared");
        assert_eq!(table[0].events.len(), 2);
        let report = device.lost.current_report().unwrap();
        assert_eq!((report.list.as_str(), report.submission), ("tick", 2));
    }

    #[test]
    fn a_failed_replay_leaves_the_list_usable() {
        let (device, log) = replaying(false);
        let (a, b) = (buffer(&device), buffer(&device));
        let recorded = recorded_copy(&device, &a, &b);
        // The replay's copy is the second record call.
        log.lock().unwrap().fail_record = Some(1);
        assert_eq!(device.submit_recorded(&recorded).err(), Some(Error::Backend("fake record failure".into())));
        log.lock().unwrap().fail_record = None;
        device.submit_recorded(&recorded).unwrap();
        assert_eq!((log.lock().unwrap().submits.len(), recorded.debug_replays()), (1, 1));
    }

    #[test]
    fn one_shot_lists_keep_no_log() {
        let (device, _) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.push_group("g");
        list.pop_group().unwrap();
        assert!(list.log.is_empty());
        let mut reusable = device.create_reusable_command_list().unwrap();
        reusable.copy(&a, &b, &CopyRegion::default()).unwrap();
        reusable.dispatch(&c, 1, 1, 1, &[]).unwrap();
        assert_eq!(reusable.log.len(), 2);
    }

    #[test]
    fn recorded_lists_keep_their_label() {
        let (device, _) = fake(None);
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_label("frame");
        let recorded = list.finish().unwrap();
        assert_eq!(recorded.label(), "frame");
        recorded.set_label("tick");
        assert_eq!(recorded.label(), "tick");
    }

    #[test]
    fn each_submission_has_its_own_number() {
        let log = Arc::new(Mutex::new(Log::default()));
        let device = Device::wrap(Arc::new(FakeDevice::new(log)), true);
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_label("tick");
        list.push_group("frame");
        list.pop_group().unwrap();
        let recorded = list.finish().unwrap();
        device.submit(device.create_command_list().unwrap()).unwrap();
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap();
        // Every fence reads done: the report names the last submission.
        let report = device.lost.current_report().unwrap();
        assert_eq!((report.list.as_str(), report.submission), ("tick", 3));
    }

    /// Buffer SRVs and UAVs past the device's view limits are refused where they are bound
    /// (pipeline creation and rebinding), before the backend sees them; a buffer that big can
    /// still be created, and bound as a CBV.
    #[test]
    fn buffer_views_past_the_limits() {
        let (device, log) = fake(None);
        let mut l = device.inner.limits();
        l.max_structured_buffer_range = 1024;
        l.max_texel_buffer_elements = 64;
        log.lock().unwrap().limits = Some(l);
        let make = |size, stride, format| device.create_buffer(BufferDesc { size, stride, format, ..Default::default() }).unwrap();
        let fits = make(1031, 12, None);
        let over = make(1032, 12, None);
        let raw_over = make(1028, 0, None);
        let typed_over = make(65 * 4, 0, Some(Format::R32_FLOAT));
        let typed_fits = make(64 * 4 + 3, 0, Some(Format::R32_FLOAT));
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&fits], srv: &[&typed_fits], ..Default::default() }).unwrap();
        for (r, limit) in [(&over, "max_structured_buffer_range (1024 bytes)"), (&raw_over, "max_structured_buffer_range (1024 bytes)"), (&typed_over, "max_texel_buffer_elements (64)")] {
            for e in [
                device.create_compute(&blob(), ComputeDesc { uav: &[r], ..Default::default() }).err().unwrap(),
                device.create_compute(&blob(), ComputeDesc { srv: &[r], ..Default::default() }).err().unwrap(),
                c.bind_uav(0, r).unwrap_err(),
                c.bind_srv(0, r).unwrap_err(),
            ] {
                assert!(matches!(&e, Error::Value(m) if m.contains(limit) && m.contains(&r.size().to_string())), "{e}");
            }
            assert!(device.create_compute(&blob(), ComputeDesc { cbv: &[r], ..Default::default() }).is_ok(), "CBVs are clamped, not refused");
        }
        c.bind_uav(0, &typed_fits).unwrap();
    }

    // TLAS transforms written by the GPU (spec 2026-12-03-gpu-tlas-transforms §3.1, §4, §7 test
    // 10), on a fake backend whose instances are read at execution (as on D3D12 and Vulkan).

    /// A fake device with ray tracing, and TLAS instances of room for 4.
    fn rt_fake() -> (Device, Arc<Mutex<Log>>, TlasInstances) {
        let (device, log) = fake(None);
        log.lock().unwrap().no_raytracing = false;
        let instances = device.create_tlas_instances(4).unwrap();
        (device, log, instances)
    }

    fn fake_blas(device: &Device) -> Blas {
        let geometry = [crate::GeometryDesc::Aabbs { max_count: 1, flags: crate::GeometryFlags::default() }];
        device.create_blas_with(&crate::BlasDesc { geometry: &geometry, flags: crate::AccelFlags::default() }).unwrap()
    }

    /// Spec §3.1: every refusal is `Error::Value` before the tracker moves (the list stays
    /// usable, as for the other recording checks); `count == 0` records nothing.
    #[test]
    fn transform_write_checks() {
        let (device, log, instances) = rt_fake();
        let (other, other_log) = fake(None);
        other_log.lock().unwrap().no_raytracing = false;
        let foreign_instances = other.create_tlas_instances(4).unwrap();
        let foreign = buffer(&other);
        let src = buffer(&device);
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let t = texture(&device);
        let tlas = device.create_tlas(4).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.write_tlas_transforms(&instances, &src, 0, 3, 2)), "past max_instances");
        assert!(value(list.write_tlas_transforms(&instances, &src, 0, u32::MAX, 1)), "first + count overflows");
        assert!(value(list.write_tlas_transforms(&instances, &src, 2, 0, 1)), "unaligned");
        assert!(value(list.write_tlas_transforms(&instances, &src, 68, 0, 4)), "past the end of the source");
        assert!(value(list.write_tlas_transforms(&instances, &src, u64::MAX - 3, 0, 1)), "overflow");
        assert!(value(list.write_tlas_transforms(&instances, &t, 0, 0, 1)), "texture");
        assert!(value(list.write_tlas_transforms(&instances, tlas.resource(), 0, 0, 1)), "TLAS");
        assert!(value(list.write_tlas_transforms(&instances, &readback, 0, 0, 1)), "readback");
        assert!(value(list.write_tlas_transforms(&instances, &foreign, 0, 0, 1)), "another device's buffer");
        assert!(value(list.write_tlas_transforms(&foreign_instances, &src, 0, 0, 1)), "another device's instances");
        begin(&mut list, &t);
        assert!(value(list.write_tlas_transforms(&instances, &src, 0, 0, 1)), "in a pass");
        list.end_render().unwrap();
        log.lock().unwrap().no_raytracing = true;
        assert!(matches!(list.write_tlas_transforms(&instances, &src, 0, 0, 1), Err(Error::Unsupported(_))), "no ray tracing");
        log.lock().unwrap().no_raytracing = false;
        let before = ops(&log).len();
        list.write_tlas_transforms(&instances, &src, 0, 4, 0).unwrap();
        assert_eq!(ops(&log).len(), before, "count 0 records nothing");
        // The last 4 transforms of the source, and a range ending at max_instances: accepted.
        list.write_tlas_transforms(&instances, &src, 64, 0, 4).unwrap();
        list.write_tlas_transforms(&instances, &src, 4, 2, 2).unwrap();
        device.submit(list).unwrap();
        let log = log.lock().unwrap();
        assert_eq!(log.ops.iter().filter(|o| **o == "WriteTlasTransforms").count(), 2);
        assert_eq!(log.transform_writes, [(64, 0, 4), (4, 2, 2)]);
    }

    /// Errata "Tracked, not fenced": the write is an ordinary use of the source and of the
    /// instances' buffer, with no full barrier around it, and the list's submissions begin with
    /// none (a recorded list without builds never gets one).
    #[test]
    fn transform_write_is_tracked() {
        let (device, log, instances) = rt_fake();
        let (a, b, c, d, src) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device), buffer(&device));
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        list.copy(&c, &d, &CopyRegion::default()).unwrap();
        assert_eq!(ops(&log), ["Copy", "WriteTlasTransforms", "Copy"]);
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits, [false]);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap();
        assert_eq!(recorded_fulls(&log), [false, false]);
    }

    /// A BLAS built and submitted, for builds from instances.
    fn built_blas(device: &Device) -> Blas {
        let blas = fake_blas(device);
        let aabbs = buffer(device);
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&blas, &[crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }], BuildMode::Build).unwrap();
        device.submit(list).unwrap();
        blas
    }

    /// A frozen BLAS (`AccelFlags::frozen`) built, submitted and done.
    fn frozen_blas(device: &Device) -> Blas {
        let geometry = [crate::GeometryDesc::Aabbs { max_count: 1, flags: crate::GeometryFlags::default() }];
        let blas = device.create_blas_with(&crate::BlasDesc { geometry: &geometry, flags: crate::AccelFlags { frozen: true, ..Default::default() } }).unwrap();
        let aabbs = buffer(device);
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&blas, &[crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        blas
    }

    /// A frozen BLAS is built once and allows no updates.
    #[test]
    fn frozen_blases_are_built_once() {
        let (device, _log, _) = rt_fake();
        let geometry = [crate::GeometryDesc::Aabbs { max_count: 1, flags: crate::GeometryFlags::default() }];
        let both = crate::AccelFlags { frozen: true, allow_update: true, ..Default::default() };
        assert!(value(device.create_blas_with(&crate::BlasDesc { geometry: &geometry, flags: both }).map(drop)));
        let blas = frozen_blas(&device);
        let aabbs = buffer(&device);
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.build_blas(&blas, &[crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }], BuildMode::Build)));
        // Twice in one list too.
        let fresh = device.create_blas_with(&crate::BlasDesc { geometry: &geometry, flags: crate::AccelFlags { frozen: true, ..Default::default() } }).unwrap();
        let mut list = device.create_command_list().unwrap();
        let g = [crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }];
        list.build_blas(&fresh, &g, BuildMode::Build).unwrap();
        assert!(value(list.build_blas(&fresh, &g, BuildMode::Build)));
    }

    /// Lists recorded once a frozen BLAS's build is done do not track it: a TLAS build from
    /// instances that reference it, and a dispatch through the TLAS, use the TLAS (and an
    /// ordinary BLAS) only. The TLAS keeps it alive.
    #[test]
    fn settled_frozen_blases_are_not_tracked() {
        let (device, _log, instances) = rt_fake();
        let frozen = frozen_blas(&device);
        let plain = built_blas(&device);
        instances.write(&[TlasInstance::new(&frozen, TlasInstance::IDENTITY, 0), TlasInstance::new(&plain, TlasInstance::IDENTITY, 1)]).unwrap();
        let tlas = device.create_tlas(4).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        assert!(!list.tracker.uses(resource_key(&frozen.inner)), "a settled frozen BLAS is not a use");
        assert!(list.tracker.uses(resource_key(&plain.inner)));
        device.submit(list).unwrap().wait().unwrap();
        let key = resource_key(&tlas.resource.inner);
        assert_eq!(device.state.lock().unwrap().tlas_blases.get(&key).map(|s| s.len()), Some(2), "the TLAS still holds both");
        // Dropped by the application: the TLAS keeps it.
        let weak = Arc::downgrade(&frozen.inner);
        drop(frozen);
        instances.write(&[TlasInstance::new(&plain, TlasInstance::IDENTITY, 1)]).unwrap();
        assert!(weak.upgrade().is_some());
    }

    /// Errata "Tracked, not fenced": a build from instances is no longer fenced. It reads the
    /// instances' buffer and a transform write writes it, so the two are ordered by barriers on
    /// it, both ways, and nothing else in the list gets a full barrier. The first submission of a
    /// recorded list begins with none; later ones do, for the scratch (reusable-lists §4.3).
    #[test]
    fn builds_from_instances_are_tracked() {
        let (device, log, instances) = rt_fake();
        let blas = built_blas(&device);
        instances.write(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let tlas = device.create_tlas(4).unwrap();
        let (a, b, src) = (buffer(&device), buffer(&device), buffer(&device));
        log.lock().unwrap().ops.clear();
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        list.copy(&b, &a, &CopyRegion::default()).unwrap();
        assert_eq!(ops(&log), ["Copy", "WriteTlasTransforms", "barriers", "BuildTlasFrom", "barriers", "WriteTlasTransforms", "barriers", "Copy"]);
        assert_eq!(log.lock().unwrap().barrier_after, [Access::ShaderRead, Access::CopyDst, Access::CopySrc, Access::CopyDst]);
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits, [false, false]);
        let mut list = device.create_reusable_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap();
        assert_eq!(recorded_fulls(&log), [false, true]);
    }

    /// Errata "Tracked, not fenced": the build reads the BLASes the instances held when it was
    /// recorded, and those the list built before it (the instances may be written to reference
    /// them before the submit): a BLAS built earlier in the list gets a barrier before the build.
    #[test]
    fn builds_from_instances_read_blases_built_before() {
        let (device, log, instances) = rt_fake();
        let blas = fake_blas(&device);
        let tlas = device.create_tlas(4).unwrap();
        let aabbs = buffer(&device);
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&blas, &[crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }], BuildMode::Build).unwrap();
        log.lock().unwrap().barrier_after.clear();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        assert_eq!(log.lock().unwrap().barrier_after, [Access::AccelRead]);
        // Written after the recording: the build reads it.
        instances.write(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits.last(), Some(&false));
    }

    /// Errata "Tracked, not fenced": a BLAS the build did not see at record time may be read by
    /// it (the instances are written before the submit), so a later build of that BLAS in the
    /// list is ordered after the build by a read recorded before it. A BLAS the build saw needs
    /// nothing more: its read is tracked.
    #[test]
    fn a_later_build_of_an_unseen_blas_waits_for_the_build_from_instances() {
        let (device, log, instances) = rt_fake();
        let (seen, unseen) = (built_blas(&device), built_blas(&device));
        instances.write(&[TlasInstance::new(&seen, TlasInstance::IDENTITY, 0)]).unwrap();
        let tlas = device.create_tlas(4).unwrap();
        let aabbs = buffer(&device);
        let geometry = [crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }];
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        let mark = |log: &Arc<Mutex<Log>>| {
            let mut l = log.lock().unwrap();
            l.ops.clear();
            l.barrier_after.clear();
        };
        mark(&log);
        list.build_blas(&unseen, &geometry, BuildMode::Build).unwrap();
        assert_eq!(ops(&log), ["barriers", "BuildBlas"]);
        assert_eq!(log.lock().unwrap().barrier_after, [Access::AccelWrite]);
        // Once ordered, a second build of it needs only its own write-after-write barrier.
        mark(&log);
        list.build_blas(&unseen, &geometry, BuildMode::Build).unwrap();
        assert_eq!(log.lock().unwrap().barrier_after, [Access::AccelWrite]);
        mark(&log);
        list.build_blas(&seen, &geometry, BuildMode::Build).unwrap();
        assert_eq!(ops(&log), ["barriers", "BuildBlas"]);
        assert_eq!(log.lock().unwrap().barrier_after, [Access::AccelWrite]);
        instances.write(&[TlasInstance::new(&seen, TlasInstance::IDENTITY, 0), TlasInstance::new(&unseen, TlasInstance::IDENTITY, 1)]).unwrap();
        device.submit(list).unwrap();
    }

    /// Errata "Tracked, not fenced": a BLAS the instances reference at submit that the build
    /// did not see when it was recorded is an extra first use of the submission (a fix-up from
    /// its last build); when the list uses that BLAS otherwise, the submission begins with a
    /// full barrier instead.
    #[test]
    fn blases_written_into_the_instances_after_recording_are_read_at_submit() {
        let (device, log, instances) = rt_fake();
        let (old, new) = (built_blas(&device), built_blas(&device));
        instances.write(&[TlasInstance::new(&old, TlasInstance::IDENTITY, 0)]).unwrap();
        let tlas = device.create_tlas(4).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        let accesses = |log: &Arc<Mutex<Log>>| log.lock().unwrap().recorded_submits.last().unwrap().0.clone();
        assert!(accesses(&log).contains(&(Access::AccelWrite, Access::AccelRead)), "the BLAS seen at record: {:?}", accesses(&log));
        instances.write(&[TlasInstance::new(&new, TlasInstance::IDENTITY, 0)]).unwrap();
        // `new`'s build is still the last use: the fix-up from it.
        let fresh = || {
            let mut list = device.create_command_list().unwrap();
            let aabbs = buffer(&device);
            list.build_blas(&new, &[crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }], BuildMode::Build).unwrap();
            device.submit(list).unwrap();
        };
        fresh();
        device.submit_recorded(&recorded).unwrap();
        assert!(accesses(&log).contains(&(Access::AccelWrite, Access::AccelRead)), "the BLAS written since: {:?}", accesses(&log));
        assert_eq!(recorded_fulls(&log).last(), Some(&true), "the scratch's full barrier (second submission)");
        // A one-shot list that also reads the new BLAS through a TLAS: a leading full barrier.
        instances.write(&[TlasInstance::new(&old, TlasInstance::IDENTITY, 0)]).unwrap();
        let other = device.create_tlas(4).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas(&other, &[TlasInstance::new(&new, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        instances.write(&[TlasInstance::new(&new, TlasInstance::IDENTITY, 0)]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits.last(), Some(&true));
    }

    /// Spec §5.1: the log replays the write with the same arguments, and D3D12's second copy
    /// (`wants_second_copy`) records it too.
    #[test]
    fn transform_write_is_logged() {
        let (device, log, instances) = rt_fake();
        log.lock().unwrap().second_copy = true;
        let src = buffer(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&instances, &src, 8, 1, 3).unwrap();
        let recorded_ops = take_ops(&log);
        let recorded = list.finish().unwrap();
        assert_eq!(take_ops(&log), recorded_ops, "the second copy records the same calls");
        assert_eq!(log.lock().unwrap().transform_writes, [(8, 1, 3), (8, 1, 3)]);
        device.submit_recorded(&recorded).unwrap();
        // Without a native body every submission replays the log.
        let (device, log) = replaying(false);
        log.lock().unwrap().no_raytracing = false;
        let instances = device.create_tlas_instances(4).unwrap();
        let src = buffer(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&instances, &src, 8, 1, 3).unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap();
        assert_eq!(recorded.debug_replays(), 2);
        let log = log.lock().unwrap();
        assert_eq!(log.transform_writes, [(8, 1, 3), (8, 1, 3), (8, 1, 3)]);
        assert_eq!(log.submits, [false, false], "a replay of a list without builds begins with no full barrier");
    }

    /// Spec §4.2: a submission that only writes transforms is the instances' last user: `write`
    /// and `write_range` are refused until its fence completes.
    #[test]
    fn transform_write_makes_last_user() {
        let (device, log, instances) = rt_fake();
        let blas = fake_blas(&device);
        let one = [TlasInstance::new(&blas, TlasInstance::IDENTITY, 1)];
        instances.write(&one).unwrap();
        let src = buffer(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        let recorded = list.finish().unwrap();
        for one_shot in [false, true] {
            let fence = Arc::new(ManualFence::default());
            log.lock().unwrap().fence = Some(fence.clone());
            let _fence = if one_shot {
                let mut list = device.create_command_list().unwrap();
                list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
                device.submit(list).unwrap()
            } else {
                device.submit_recorded(&recorded).unwrap()
            };
            assert!(value(instances.write(&one)), "write in flight (one-shot {one_shot})");
            assert!(value(instances.write_range(0, &one)), "write_range in flight (one-shot {one_shot})");
            assert!(value(instances.write_transforms(&[(0, TlasInstance::IDENTITY)])), "write_transforms in flight (one-shot {one_shot})");
            fence.0.store(true, std::sync::atomic::Ordering::SeqCst);
            instances.write(&one).unwrap();
            instances.write_range(0, &one).unwrap();
            instances.write_transforms(&[(0, TlasInstance::IDENTITY)]).unwrap();
        }
    }

    /// `write_transforms` reaches the backend in the order given, for written instances only
    /// (all or nothing), and keeps what the update checks read.
    #[test]
    fn write_transforms_checks() {
        let (device, log, instances) = rt_fake();
        let blas = fake_blas(&device);
        let m = TlasInstance::IDENTITY;
        assert!(value(instances.write_transforms(&[(0, m)])), "none written yet");
        instances.write(&[TlasInstance::new(&blas, m, 7), TlasInstance::new(&blas, m, 8)]).unwrap();
        let (generation, record) = { let w = instances.shared.lock(); (w.generation, w.record_address()) };
        assert!(value(instances.write_transforms(&[(0, m), (2, m)])), "past the 2 written, in room for 4");
        instances.write_transforms(&[]).unwrap();
        assert_eq!(instances.shared.lock().generation, generation, "neither changes anything");
        assert!(log.lock().unwrap().cpu_transform_writes.is_empty(), "nor reaches the backend");
        instances.write_transforms(&[(1, m), (0, m), (1, m)]).unwrap();
        assert_eq!(log.lock().unwrap().cpu_transform_writes, [vec![1, 0, 1]]);
        let w = instances.shared.lock();
        assert_eq!(w.generation, generation + 1);
        assert_eq!(w.record_address(), record, "the BLASes and flags stand");
        assert_eq!(w.instances.iter().map(|i| i.id).collect::<Vec<_>>(), [7, 8]);
    }

    /// Spec §4.1: the source is read by a copy, so a dispatch writing it just before gets a
    /// transition to `CopySrc`.
    #[test]
    fn transform_write_tracks_source() {
        let (device, log, instances) = rt_fake();
        let src = buffer(&device);
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&src], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        assert_eq!(ops(&log), ["Dispatch", "barriers", "WriteTlasTransforms"]);
        assert_eq!(log.lock().unwrap().barrier_after, [Access::CopySrc]);
        device.submit(list).unwrap();
    }

    /// Spec §3.2 (Q12): `write_range` replaces a range without holes, keeps the rest, and stores
    /// what the update checks read; the backend writes only the range.
    #[test]
    fn write_range_checks() {
        let (device, log, instances) = rt_fake();
        let (b1, b2) = (fake_blas(&device), fake_blas(&device));
        let at = |blas, id| TlasInstance::new(blas, TlasInstance::IDENTITY, id);
        instances.write(&[at(&b1, 0), at(&b1, 1)]).unwrap();
        assert!(value(instances.write_range(3, &[at(&b1, 3)])), "a hole after the 2 written");
        assert!(value(instances.write_range(2, &[at(&b1, 2), at(&b1, 3), at(&b1, 4)])), "past max_instances");
        assert!(value(instances.write_range(u32::MAX, &[at(&b1, 2)])), "overflow");
        let (other, other_log) = fake(None);
        other_log.lock().unwrap().no_raytracing = false;
        let foreign = fake_blas(&other);
        assert!(value(instances.write_range(0, &[at(&foreign, 0)])), "another device's BLAS");
        let generation = instances.shared.lock().generation;
        instances.write_range(2, &[]).unwrap();
        assert_eq!(instances.shared.lock().generation, generation, "an empty range changes nothing");
        assert_eq!(log.lock().unwrap().instance_writes, [(None, 2)], "only the whole write reached the backend");
        // Inside and past the count: instance 1 replaced, instance 2 appended.
        instances.write_range(1, &[at(&b2, 11), at(&b2, 12)]).unwrap();
        // At the count: appended.
        instances.write_range(3, &[at(&b1, 13)]).unwrap();
        assert_eq!(log.lock().unwrap().instance_writes[1..], [(Some(1), 2), (Some(3), 1)]);
        let w = instances.shared.lock();
        assert_eq!(w.generation, generation + 2);
        assert_eq!(w.instances.iter().map(|i| i.id).collect::<Vec<_>>(), [0, 11, 12, 13]);
        // The update checks see the BLASes and flags of every instance, as a whole write stores them.
        let whole = device.create_tlas_instances(4).unwrap();
        whole.write(&[at(&b1, 0), at(&b2, 11), at(&b2, 12), at(&b1, 13)]).unwrap();
        assert!(w.built(4) == whole.shared.lock().built(4));
        let mixed = device.create_tlas_instances(4).unwrap();
        mixed.write(&[at(&b1, 0), at(&b1, 11), at(&b2, 12), at(&b1, 13)]).unwrap();
        assert!(w.built(4) != mixed.shared.lock().built(4));
    }

    /// Two `TlasInstances` of equal instances, one per frame in flight, share one record once a
    /// TLAS was updated from both: the submits compare it by address, not instance by instance.
    #[test]
    fn updates_from_equal_instances_share_their_record() {
        let (device, _log, a) = rt_fake();
        let (b1, b2) = (fake_blas(&device), fake_blas(&device));
        *b1.state.submitted.lock().unwrap() = Some(crate::accel::Built::Blas(Vec::new()));
        *b2.state.submitted.lock().unwrap() = Some(crate::accel::Built::Blas(Vec::new()));
        let at = |blas, id| TlasInstance::new(blas, TlasInstance::IDENTITY, id);
        let b = device.create_tlas_instances(4).unwrap();
        for i in [&a, &b] {
            i.write(&[at(&b1, 0), at(&b2, 1)]).unwrap();
        }
        let tlas = device.create_tlas_with(&crate::TlasDesc { max_instances: 4, flags: crate::AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let submit = |i: &crate::TlasInstances, mode| {
            let mut list = device.create_command_list().unwrap();
            list.build_tlas_from(&tlas, i, mode).unwrap();
            device.submit(list)
        };
        let record = |i: &crate::TlasInstances| i.shared.lock().record_address();
        submit(&a, BuildMode::Build).unwrap();
        assert_ne!(record(&a), record(&b));
        submit(&b, BuildMode::Update).unwrap();
        let shared = record(&a);
        for _ in 0..3 {
            for i in [&a, &b] {
                submit(i, BuildMode::Update).unwrap();
                assert_eq!((record(&a), record(&b)), (shared, shared));
                // Moving an instance keeps it.
                i.write_range(1, &[at(&b2, 1)]).unwrap();
            }
        }
        // Another BLAS is a record of its own: the update is refused, the other is unchanged.
        b.write_range(1, &[at(&b1, 1)]).unwrap();
        assert!(value(submit(&b, BuildMode::Update).map(drop)));
        assert_ne!(record(&b), shared);
        assert_eq!(record(&a), shared);
        submit(&a, BuildMode::Update).unwrap();
        // A refused update shares nothing; rebuilt from it, the TLAS refuses the other.
        submit(&b, BuildMode::Build).unwrap();
        assert!(value(submit(&a, BuildMode::Update).map(drop)));
    }

    /// Moving instances (`write_range` of new transforms, same BLASes and flags) keeps the BLAS
    /// set the device records for the TLAS the same `Arc`: the submits that follow find nothing
    /// new to track. A new BLAS makes a new set.
    #[test]
    fn moving_instances_keeps_the_tlas_blas_set() {
        let (device, _log, a) = rt_fake();
        let (b1, b2) = (fake_blas(&device), fake_blas(&device));
        *b1.state.submitted.lock().unwrap() = Some(crate::accel::Built::Blas(Vec::new()));
        *b2.state.submitted.lock().unwrap() = Some(crate::accel::Built::Blas(Vec::new()));
        let at = |blas, id, x: f32| {
            let mut m = TlasInstance::IDENTITY;
            m[0][3] = x;
            TlasInstance::new(blas, m, id)
        };
        a.write(&[at(&b1, 0, 0.0), at(&b2, 1, 0.0), at(&b1, 2, 0.0)]).unwrap();
        let tlas = device.create_tlas_with(&crate::TlasDesc { max_instances: 4, flags: crate::AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let submit = |mode| {
            let mut list = device.create_command_list().unwrap();
            list.build_tlas_from(&tlas, &a, mode).unwrap();
            device.submit(list).unwrap()
        };
        let key = resource_key(&tlas.resource.inner);
        let held = || device.state.lock().unwrap().tlas_blases.get(&key).cloned().expect("the TLAS's BLASes");
        submit(BuildMode::Build).wait().unwrap();
        let set = held();
        assert_eq!(set.len(), 2, "each BLAS once");
        for k in 1..4 {
            a.write_range(1, &[at(&b2, 1, k as f32)]).unwrap();
            submit(BuildMode::Update).wait().unwrap();
            assert!(Arc::ptr_eq(&held(), &set), "a move keeps the set");
        }
        // Instance 2 on another BLAS: a new set (a rebuild, an update must keep the BLASes).
        let b3 = fake_blas(&device);
        *b3.state.submitted.lock().unwrap() = Some(crate::accel::Built::Blas(Vec::new()));
        a.write_range(2, &[at(&b3, 2, 0.0)]).unwrap();
        submit(BuildMode::Build).wait().unwrap();
        let now = held();
        assert!(!Arc::ptr_eq(&now, &set));
        assert_eq!(now.len(), 3);
    }

    // Declared heap accesses (spec 2026-11-28-bindless-gaps §3, plan 2026-12-04 Task 2): a
    // declared heap or bindless operation is tracked like a slot operation instead of fenced.

    /// A heap or bindless operation declaring `uses` once.
    fn declare(list: &mut CommandList, uses: &[(&Resource, HeapAccess)]) {
        list.heap_accesses(uses).unwrap();
    }

    #[test]
    fn declared_bindless_dispatch_is_not_fenced() {
        let (device, log) = fake(None);
        let (x, other) = (buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        list.copy(&other, &x, &CopyRegion::default()).unwrap();
        log.lock().unwrap().barrier_log.clear();
        declare(&mut list, &[(&x, HeapAccess::Write)]);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        declare(&mut list, &[(&x, HeapAccess::Read)]);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        {
            let log = log.lock().unwrap();
            assert_eq!(log.full_barriers, 0);
            assert_eq!(log.barrier_log, [(Access::CopyDst, Access::Storage, Sub::Whole), (Access::Storage, Access::ShaderRead, Sub::Whole)]);
            assert_eq!(log.ops, ["Copy", "barriers", "Dispatch", "barriers", "Dispatch"]);
            assert_eq!(log.declared, [false, true, true], "the backend hears which operations are declared");
        }
        assert!(!list.tracker.is_unknown());
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits, [false]);
    }

    #[test]
    fn undeclared_bindless_dispatch_still_fences() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().full_barriers, 1);
        assert!(list.tracker.is_unknown());
        assert_eq!(log.lock().unwrap().declared, [false, false]);
        device.submit(list).unwrap();
    }

    #[test]
    fn empty_declaration_is_not_fenced() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        declare(&mut list, &[]);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().full_barriers, 0);
        assert!(!list.tracker.is_unknown());
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submits, [false]);
    }

    #[test]
    fn one_shot_declaration_applies_once() {
        let (device, log) = fake(None);
        let (a, b) = (buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let plain = device.create_compute(&blob(), ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        declare(&mut list, &[(&a, HeapAccess::Read)]);
        // An operation on another pipeline leaves the declaration for the next heap one.
        list.dispatch(&plain, 1, 1, 1, &[]).unwrap();
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().full_barriers, 0);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().full_barriers, 1, "the second heap dispatch is fenced");
        device.submit(list).unwrap();
    }

    #[test]
    fn sticky_declaration_applies_until_cleared() {
        let (device, log) = fake(None);
        let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
        let compute = bindless_compute(&device);
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        list.set_heap_accesses(&[(&a, HeapAccess::Read), (&c, HeapAccess::Write)]).unwrap();
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        // A one-shot declaration adds to the sticky one.
        declare(&mut list, &[(&b, HeapAccess::Read)]);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().full_barriers, 0);
        // a (copied from) read by the first; then b (copied to) read by the second, and c
        // written by both (a UAV barrier between them).
        assert_eq!(log.lock().unwrap().barrier_log, [(Access::CopySrc, Access::ShaderRead, Sub::Whole), (Access::CopyDst, Access::ShaderRead, Sub::Whole), (Access::Storage, Access::Storage, Sub::Whole)]);
        list.clear_heap_accesses();
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().full_barriers, 1, "only the third is fenced");
        device.submit(list).unwrap();
    }

    #[test]
    fn declared_texture_view_tracks_only_its_mips() {
        let (device, log) = fake(None);
        let t = device.create_texture(TextureDesc::d2(16, 16, RGBA).with_mips(4)).unwrap();
        let mip2 = t.mip_view(2).unwrap();
        let compute = bindless_compute(&device);
        let reader = device.create_compute(&blob(), ComputeDesc { srv: &[&t], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        declare(&mut list, &[(&mip2, HeapAccess::Write)]);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        declare(&mut list, &[(&mip2, HeapAccess::ReadWrite)]);
        list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().barrier_log, [(Access::Storage, Access::Storage, Sub::Sub(2))]);
        log.lock().unwrap().barrier_log.clear();
        // The whole texture read: only mip 2 was written in the list; the others are first uses
        // (fix-ups at submit).
        list.dispatch(&reader, 1, 1, 1, &[]).unwrap();
        assert_eq!(log.lock().unwrap().barrier_log, [(Access::Storage, Access::ShaderRead, Sub::Sub(2))]);
        assert_eq!(log.lock().unwrap().full_barriers, 0);
        device.submit(list).unwrap();
        let fixups = log.lock().unwrap().submitted.last().unwrap().fixups.clone();
        let storage = fixups.iter().filter(|f| f.1 == Access::Storage).count();
        let reads = fixups.iter().filter(|f| f.1 == Access::ShaderRead).count();
        assert_eq!((storage, reads), (1, 3), "{fixups:?}");
    }

    #[test]
    fn declared_tlas_reads_blases() {
        // The same list twice: once with the TLAS in a slot, once declared on a bindless dispatch.
        let run = |declared: bool| {
            let (device, log, instances) = rt_fake();
            let blas = fake_blas(&device);
            let aabbs = buffer(&device);
            instances.write(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
            let tlas = device.create_tlas(4).unwrap();
            let compute = if declared { bindless_compute(&device) } else { device.create_compute(&blob(), ComputeDesc { srv: &[tlas.resource()], ..Default::default() }).unwrap() };
            let mut list = device.create_command_list().unwrap();
            list.build_blas(&blas, &[crate::BlasGeometry::Aabbs { aabbs: &aabbs, offset: 0, stride: 24, count: 1 }], BuildMode::Build).unwrap();
            list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
            log.lock().unwrap().barrier_log.clear();
            if declared {
                declare(&mut list, &[(tlas.resource(), HeapAccess::Read)]);
            }
            list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
            let l = log.lock().unwrap();
            assert_eq!(l.full_barriers, 0);
            l.barrier_log.clone()
        };
        let slot = run(false);
        assert_eq!(slot.iter().filter(|b| b.1 == Access::AccelRead).count(), 2, "the TLAS and its BLAS: {slot:?}");
        assert_eq!(run(true), slot);
    }

    #[test]
    fn declared_tlas_write_is_refused() {
        let (device, _log, _instances) = rt_fake();
        let tlas = device.create_tlas(4).unwrap();
        let (other, _) = fake(None);
        let foreign = buffer(&other);
        let mut list = device.create_command_list().unwrap();
        for access in [HeapAccess::Write, HeapAccess::ReadWrite] {
            assert!(value(list.heap_accesses(&[(tlas.resource(), access)])));
            assert!(value(list.set_heap_accesses(&[(tlas.resource(), access)])));
        }
        assert!(value(list.heap_accesses(&[(&foreign, HeapAccess::Read)])), "another device's resource");
        // Refusals declare nothing: the next heap dispatch is fenced.
        list.heap_accesses(&[(tlas.resource(), HeapAccess::Read)]).unwrap();
        device.submit(list).unwrap();
    }

    #[test]
    fn declared_draws_do_not_fence_pass() {
        let (device, log) = fake(None);
        let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
        let t = texture(&device);
        let r = raster(&device, &[], &[], 4);
        let mut list = device.create_command_list().unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        begin(&mut list, &t);
        declare(&mut list, &[(&b, HeapAccess::Read)]);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        declare(&mut list, &[(&c, HeapAccess::Read)]);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        // A write declared by one draw and read by another of the pass would need a barrier
        // inside it: refused, as for slots.
        declare(&mut list, &[(&c, HeapAccess::Write)]);
        assert!(value(list.draw(&r, 3, 1, 0, 0, &[])));
        list.clear_heap_accesses();
        list.end_render().unwrap();
        {
            let log = log.lock().unwrap();
            assert_eq!(log.untracked, Some(false));
            assert_eq!(log.full_barriers, 0);
            // b's barrier (copy, then read by the first draw) is hoisted before the pass.
            assert_eq!(log.ops, ["Copy", "barriers", "BeginRender", "Draw", "Draw", "EndRender"]);
            assert_eq!(log.declared.last(), Some(&true));
        }
        assert!(!list.tracker.is_unknown());
        // One undeclared draw fences the whole pass.
        begin(&mut list, &t);
        declare(&mut list, &[(&b, HeapAccess::Read)]);
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        assert_eq!(log.lock().unwrap().untracked, Some(true));
        assert_eq!(log.lock().unwrap().declared.last(), Some(&false));
        assert!(list.tracker.is_unknown());
        device.submit(list).unwrap();
    }

    #[test]
    fn declared_list_does_not_wait_all_queues() {
        let waits = |declared: bool| {
            let (device, log) = fake_queues(2);
            let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
            // Pending work on the main queue, on resources the compute list does not use.
            let mut main = device.create_command_list().unwrap();
            main.copy(&a, &b, &CopyRegion::default()).unwrap();
            device.submit(main).unwrap();
            let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
            if declared {
                declare(&mut list, &[(&c, HeapAccess::Write)]);
            }
            list.dispatch(&bindless_compute(&device), 1, 1, 1, &[]).unwrap();
            device.submit(list).unwrap();
            let log = log.lock().unwrap();
            log.submitted.last().unwrap().waits.clone()
        };
        assert_eq!(waits(false), [(0, 1)], "a fenced list waits for every other queue");
        assert_eq!(waits(true), []);
    }

    #[test]
    fn recorded_declarations_replay() {
        for second_copy in [false, true] {
            let (device, log) = if second_copy { fake(None) } else { replaying(false) };
            log.lock().unwrap().second_copy = second_copy;
            let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
            let compute = bindless_compute(&device);
            let mut list = device.create_reusable_command_list().unwrap();
            list.set_heap_accesses(&[(&a, HeapAccess::Read)]).unwrap();
            declare(&mut list, &[(&b, HeapAccess::Write)]);
            list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
            declare(&mut list, &[(&b, HeapAccess::Read), (&c, HeapAccess::Write)]);
            list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
            list.clear_heap_accesses();
            declare(&mut list, &[]);
            list.dispatch(&compute, 1, 1, 1, &[]).unwrap();
            let recorded_ops = take_ops(&log);
            let barriers = std::mem::take(&mut log.lock().unwrap().barrier_log);
            assert_eq!(barriers, [(Access::Storage, Access::ShaderRead, Sub::Whole)]);
            let recorded = list.finish().unwrap();
            if second_copy {
                assert_eq!(take_ops(&log), recorded_ops, "the second copy records the same calls");
                assert_eq!(std::mem::take(&mut log.lock().unwrap().barrier_log), barriers);
            }
            for _ in 0..2 {
                device.submit_recorded(&recorded).unwrap();
                if !second_copy {
                    assert_eq!(take_ops(&log), recorded_ops, "each replay records the same calls");
                    assert_eq!(std::mem::take(&mut log.lock().unwrap().barrier_log), barriers);
                }
            }
            assert_eq!(log.lock().unwrap().full_barriers, 0);
            assert!(log.lock().unwrap().submitted.iter().all(|s| !s.full), "{second_copy}");
        }
    }

    // Dynamic constant-buffer offsets (spec 2026-11-28-bindless-gaps §4, plan 2026-12-04 Task 3).

    fn sized_buffer(device: &Device, size: u64) -> Resource {
        device.create_buffer(BufferDesc { size, ..Default::default() }).unwrap()
    }

    /// A compute pipeline whose CBVs `cbv` are dynamic with windows `windows`.
    fn dynamic_compute(device: &Device, cbv: &[&Resource], windows: &[u32]) -> Result<Compute> {
        device.create_compute(&blob(), ComputeDesc { cbv, dynamic_cbv: windows, ..Default::default() })
    }

    fn offsets_log(log: &Arc<Mutex<Log>>) -> Vec<Vec<u32>> {
        std::mem::take(&mut log.lock().unwrap().dynamic_offsets)
    }

    #[test]
    fn dynamic_offsets_reach_backend() {
        let (device, log) = fake(None);
        let cb = sized_buffer(&device, 1024);
        let c = dynamic_compute(&device, &[&cb], &[256]).unwrap();
        let plain = device.create_compute(&blob(), ComputeDesc { cbv: &[&cb], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        for offset in [0, 256, 512] {
            list.set_dynamic_offsets(&[offset]).unwrap();
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        }
        // A pipeline without dynamic constant buffers ignores the offsets.
        list.dispatch(&plain, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(offsets_log(&log), [vec![0], vec![256], vec![512], vec![]]);
    }

    #[test]
    fn dynamic_offsets_must_be_aligned() {
        let (device, _log) = fake(None);
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.set_dynamic_offsets(&[100])));
        assert!(value(list.set_dynamic_offsets(&[0, 128])));
        assert!(value(list.set_dynamic_offsets(&[0; 9])), "at most MAX_DYNAMIC_CBV");
        list.set_dynamic_offsets(&[0, 256, 65536]).unwrap();
        list.set_dynamic_offsets(&[]).unwrap();
        device.submit(list).unwrap();
    }

    #[test]
    fn dynamic_offsets_count_mismatch() {
        let (device, log) = fake(None);
        let (a, b) = (sized_buffer(&device, 1024), sized_buffer(&device, 1024));
        let c = dynamic_compute(&device, &[&a, &b], &[256, 256]).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.dispatch(&c, 1, 1, 1, &[])), "none set");
        list.set_dynamic_offsets(&[0]).unwrap();
        let e = list.dispatch(&c, 1, 1, 1, &[]).unwrap_err();
        assert!(matches!(&e, Error::Value(m) if m.contains("expected 2")), "{e}");
        // A validation error: the list stays usable.
        list.set_dynamic_offsets(&[0, 512]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(offsets_log(&log), [vec![0, 512]]);
    }

    #[test]
    fn dynamic_offsets_out_of_range() {
        let (device, log) = fake(None);
        let cb = sized_buffer(&device, 1024);
        let c = dynamic_compute(&device, &[&cb], &[256]).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_dynamic_offsets(&[768]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.set_dynamic_offsets(&[1024]).unwrap();
        assert!(value(list.dispatch(&c, 1, 1, 1, &[])), "the window ends past the buffer");
        // Checked against what is bound when the operation is recorded.
        c.bind_cbv(0, &sized_buffer(&device, 512)).unwrap();
        list.set_dynamic_offsets(&[512]).unwrap();
        assert!(value(list.dispatch(&c, 1, 1, 1, &[])));
        list.set_dynamic_offsets(&[256]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(offsets_log(&log), [vec![768], vec![256]]);
    }

    #[test]
    fn dynamic_cbv_refused_on_heap_pipeline() {
        let (device, _log) = fake(None);
        let heap = device.create_descriptor_heap(crate::DescriptorHeapDesc { resources: 4, samplers: 0 }).unwrap();
        let e = device.create_compute(&blob(), ComputeDesc { heap: Some(&heap), dynamic_cbv: &[256], ..Default::default() }).err().unwrap();
        assert!(matches!(&e, Error::Unsupported(m) if m.contains("heap")), "{e}");
        let e = device.create_rasterizer(&blob(), &blob(), RasterizerDesc { heap: Some(&heap), rtv_formats: &[RGBA], dynamic_cbv: &[256], ..Default::default() }).err().unwrap();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        let e = device.create_raytracer(&blob(), RayTracerDesc { heap: Some(&heap), dynamic_cbv: &[256], ..Default::default() }).err().unwrap();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        // Bindless pipelines may have them (in the slot set).
        let cb = sized_buffer(&device, 1024);
        device.create_compute(&blob(), ComputeDesc { cbv: &[&cb], bindless: 4, dynamic_cbv: &[256], ..Default::default() }).unwrap();
    }

    #[test]
    fn dynamic_cbv_window_validation() {
        let (device, log) = fake(None);
        let cb = sized_buffer(&device, 1 << 20);
        for windows in [&[0][..], &[8], &[65536 + 16], &[256; 9]] {
            let cbv = vec![&cb; windows.len()];
            assert!(matches!(dynamic_compute(&device, &cbv, windows), Err(Error::Value(_))), "{windows:?}");
        }
        dynamic_compute(&device, &[&cb], &[65536]).unwrap();
        // The slots are bound when the pipeline is created, to buffers of at least the window.
        assert!(matches!(dynamic_compute(&device, &[], &[256]), Err(Error::Value(_))));
        assert!(matches!(dynamic_compute(&device, &[&sized_buffer(&device, 128)], &[256]), Err(Error::Value(_))));
        log.lock().unwrap().no_dynamic_cbv = true;
        assert!(matches!(dynamic_compute(&device, &[&cb], &[256]), Err(Error::Unsupported(_))));
    }

    #[test]
    fn dynamic_offsets_per_draw_in_pass() {
        let (device, log) = fake(None);
        let cb = sized_buffer(&device, 4096);
        let t = texture(&device);
        let r = device.create_rasterizer(&blob(), &blob(), RasterizerDesc { rtv_formats: &[RGBA], cbv: &[&cb], dynamic_cbv: &[256], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t);
        for offset in [0, 256, 512] {
            list.set_dynamic_offsets(&[offset]).unwrap();
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        }
        list.set_dynamic_offsets(&[1024]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap();
        assert_eq!(offsets_log(&log), [vec![0], vec![256], vec![512]], "each draw keeps the offsets it was recorded with");
    }

    #[test]
    fn one_shot_calls_use_offset_zero() {
        let (device, log) = fake(None);
        let cb = sized_buffer(&device, 1024);
        let c = dynamic_compute(&device, &[&cb, &cb], &[256, 512]).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(offsets_log(&log), [vec![0, 0]]);
    }

    #[test]
    fn recorded_dynamic_offsets_replay() {
        for second_copy in [false, true] {
            let (device, log) = if second_copy { fake(None) } else { replaying(false) };
            log.lock().unwrap().second_copy = second_copy;
            let cb = sized_buffer(&device, 1024);
            let c = dynamic_compute(&device, &[&cb], &[256]).unwrap();
            let mut list = device.create_reusable_command_list().unwrap();
            list.set_dynamic_offsets(&[256]).unwrap();
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
            list.set_dynamic_offsets(&[768]).unwrap();
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
            assert_eq!(offsets_log(&log), [vec![256], vec![768]]);
            let recorded = list.finish().unwrap();
            if second_copy {
                assert_eq!(offsets_log(&log), [vec![256], vec![768]], "the second copy records the same offsets");
            }
            for _ in 0..2 {
                device.submit_recorded(&recorded).unwrap();
                if !second_copy {
                    assert_eq!(offsets_log(&log), [vec![256], vec![768]], "each replay records the same offsets");
                }
            }
        }
    }

    // Buffer range views (spec 2026-11-28-bindless-gaps §5, plan 2026-12-04 Task 4).

    fn view_of(b: &Resource, offset: u64, size: u64) -> Resource {
        b.buffer_view(&crate::BufferViewDesc { offset, size, ..Default::default() }).unwrap()
    }

    #[test]
    fn buffer_view_checked_with_own_size() {
        let (device, log) = fake(None);
        // Before the device asks (it keeps the first answer).
        let mut limits = fake(None).0.limits();
        (limits.max_buffer_size, limits.max_structured_buffer_range) = (1 << 40, u32::MAX as u64);
        log.lock().unwrap().limits = Some(limits);
        let big = device.create_buffer(BufferDesc { size: (1 << 32) + 16, stride: 16, ..Default::default() }).unwrap();
        let e = device.create_compute(&blob(), ComputeDesc { srv: &[&big], ..Default::default() }).err().unwrap();
        assert!(matches!(&e, Error::Value(m) if m.contains("max_structured_buffer_range")), "{e}");
        // A view of 1 MiB of it binds: it is checked with its own size.
        let view = view_of(&big, 1 << 32, 16);
        assert_eq!((view.size(), view.info().buffer.unwrap().stride), (16, 16));
        let window = view_of(&big, 1 << 20, 1 << 20);
        device.create_compute(&blob(), ComputeDesc { srv: &[&window], uav: &[&view], ..Default::default() }).unwrap();
        assert_eq!(log.lock().unwrap().view_binds, [(BindingClass::Srv, 1 << 20, 1 << 20), (BindingClass::Uav, 1 << 32, 16)]);
        // A view as big as the limit allows.
        assert!(big.buffer_view(&crate::BufferViewDesc { offset: 16, ..Default::default() }).is_err(), "2^32 bytes is past the limit");
    }

    #[test]
    fn buffer_view_alignment() {
        let (device, _log) = fake(None);
        let raw = sized_buffer(&device, 4096);
        let structured = device.create_buffer(BufferDesc { size: 4800, stride: 12, ..Default::default() }).unwrap();
        let typed = device.create_buffer(BufferDesc { size: 4096, format: Some(crate::Format::R32G32B32A32_FLOAT), ..Default::default() }).unwrap();
        let desc = |offset, size| crate::BufferViewDesc { offset, size, ..Default::default() };
        let refused = |b: &Resource, d: crate::BufferViewDesc| matches!(b.buffer_view(&d), Err(Error::Value(_)));
        assert!(refused(&raw, desc(8, 64)), "raw views start at 16 bytes");
        assert!(refused(&raw, desc(16, 6)), "raw views show whole words");
        assert!(!refused(&raw, desc(16, 64)));
        assert!(refused(&structured, desc(16, 48)), "a structured view starts at an element");
        assert!(refused(&structured, desc(48, 40)), "a structured view shows whole elements");
        assert!(!refused(&structured, desc(48, 48)));
        // A view's own stride (here of a raw buffer).
        assert!(!refused(&raw, crate::BufferViewDesc { offset: 64, size: 64, stride: 32, format: None }));
        assert!(refused(&typed, desc(8, 64)), "a typed view starts at a texel");
        assert!(!refused(&typed, desc(32, 64)));
        assert!(refused(&raw, crate::BufferViewDesc { offset: 0, size: 64, stride: 0, format: Some(crate::Format::BC1_UNORM) }), "not a texel format");
        // As a CBV: 256-byte offsets, at most max_constant_buffer_range bytes.
        let cbv = |r: &Resource| device.create_compute(&blob(), ComputeDesc { cbv: &[r], ..Default::default() }).map(|_| ());
        assert!(value(cbv(&view_of(&raw, 128, 256))));
        cbv(&view_of(&raw, 256, 256)).unwrap();
        let large = sized_buffer(&device, 1 << 20);
        assert!(value(cbv(&view_of(&large, 0, 65536 + 256))));
        cbv(&large).unwrap();
        let heap = device.create_descriptor_heap(crate::DescriptorHeapDesc { resources: 4, samplers: 0 }).unwrap();
        assert!(matches!(heap.add_cbv(&view_of(&raw, 128, 256)), Err(Error::Value(_))));
        heap.add_cbv(&view_of(&raw, 512, 256)).unwrap();
        heap.add_srv(&view_of(&raw, 128, 256)).unwrap();
    }

    #[test]
    fn buffer_view_device_alignment() {
        let (device, log) = fake(None);
        // Before the device asks (it keeps the first answer).
        let mut limits = fake(None).0.limits();
        limits.min_buffer_view_offset_alignment = 64;
        log.lock().unwrap().limits = Some(limits);
        let raw = sized_buffer(&device, 4096);
        assert!(raw.buffer_view(&crate::BufferViewDesc { offset: 16, size: 64, ..Default::default() }).is_err());
        view_of(&raw, 64, 64);
    }

    #[test]
    fn buffer_view_out_of_range() {
        let (device, _log) = fake(None);
        let b = sized_buffer(&device, 1024);
        let refused = |offset, size| matches!(b.buffer_view(&crate::BufferViewDesc { offset, size, ..Default::default() }), Err(Error::Value(_)));
        assert!(refused(1024, 0));
        assert!(refused(512, 528));
        assert!(refused(16, u64::MAX - 8));
        assert!(!refused(512, 512));
        assert_eq!(view_of(&b, 512, 0).size(), 512, "0: to the end");
    }

    #[test]
    fn buffer_view_of_view_refused() {
        let (device, _log) = fake(None);
        let b = sized_buffer(&device, 1024);
        let v = view_of(&b, 256, 256);
        assert!(matches!(v.buffer_view(&crate::BufferViewDesc::default()), Err(Error::Value(_))));
        assert!(matches!(v.view(&crate::ViewDesc::new()), Err(Error::Value(_))));
    }

    #[test]
    fn buffer_view_of_accel_refused() {
        let (device, _log, _instances) = rt_fake();
        let tlas = device.create_tlas(4).unwrap();
        assert!(matches!(tlas.resource().buffer_view(&crate::BufferViewDesc::default()), Err(Error::Value(_))));
    }

    #[test]
    fn texture_view_api_refuses_buffer() {
        let (device, _log) = fake(None);
        let b = sized_buffer(&device, 1024);
        let e = b.view(&crate::ViewDesc::new()).err().unwrap();
        assert!(matches!(&e, Error::Value(m) if m.contains("buffer_view")), "{e}");
        let e = texture(&device).buffer_view(&crate::BufferViewDesc::default()).err().unwrap();
        assert!(matches!(&e, Error::Value(m) if m.contains("with view")), "{e}");
    }

    #[test]
    fn buffer_view_tracks_parent() {
        let (device, log) = fake(None);
        let (a, b) = (sized_buffer(&device, 1024), sized_buffer(&device, 1024));
        let (low, high) = (view_of(&a, 0, 512), view_of(&a, 512, 512));
        let write_low = device.create_compute(&blob(), ComputeDesc { uav: &[&low], ..Default::default() }).unwrap();
        let write_high = device.create_compute(&blob(), ComputeDesc { uav: &[&high], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&write_low, 1, 1, 1, &[]).unwrap();
        // Disjoint ranges of one buffer: tracked as the whole buffer, so ordered by a barrier.
        list.dispatch(&write_high, 1, 1, 1, &[]).unwrap();
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap();
        let log = log.lock().unwrap();
        assert_eq!(log.barrier_log, [(Access::Storage, Access::Storage, Sub::Whole), (Access::Storage, Access::CopySrc, Sub::Whole)]);
        assert_eq!(log.ops, ["Dispatch", "barriers", "Dispatch", "barriers", "Copy"]);
        assert_eq!(log.fixups.last().unwrap().iter().filter(|(size, _, _)| *size == 1024).count(), 2, "the submit fix-ups name the buffers, not the views");
    }

    #[test]
    fn buffer_view_keeps_parent_alive() {
        let (device, _log) = fake(None);
        let parent = sized_buffer(&device, 1024);
        let view = view_of(&parent, 256, 256);
        drop(parent);
        let c = device.create_compute(&blob(), ComputeDesc { uav: &[&view], ..Default::default() }).unwrap();
        drop(view);
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
    }

    #[test]
    fn buffer_view_copy_refused() {
        let (device, _log) = fake(None);
        let (a, b) = (sized_buffer(&device, 1024), sized_buffer(&device, 1024));
        let v = view_of(&a, 256, 256);
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.copy(&v, &b, &CopyRegion::default())));
        assert!(value(list.copy(&b, &v, &CopyRegion::default())));
        let c = device.create_compute(&blob(), ComputeDesc::default()).unwrap();
        assert!(value(list.dispatch_indirect(&c, &v, 0, &[])), "indirect arguments take the buffer and an offset");
        let t = texture(&device);
        begin(&mut list, &t);
        assert!(value(list.set_index_buffer(&v, 0, IndexFormat::U32)));
        list.end_render().unwrap();
        device.submit(list).unwrap();
        let upload = device.create_buffer(BufferDesc { size: 1024, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let uv = view_of(&upload, 256, 256);
        assert!(matches!(uv.upload(&[0; 4], 0), Err(Error::Value(_))));
        assert!(matches!(uv.readback(4, 0), Err(Error::Value(_))));
    }
}
