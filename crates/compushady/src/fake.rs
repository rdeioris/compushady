//! A fake backend for the core's tests (no GPU): it logs what it is asked, gives a device one,
//! two or three physical queues with fence values, and answers the queue hooks per test.
#![allow(dead_code)]

use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::backend::{
    BarrierImpl, CommandListImpl, CommandListImplDesc, ComputeDescImpl, ComputeImpl, CrossQueue, DeviceImpl, FenceImpl, GroupCmd, HeapImpl, Op, QueueImpl, QueueIndex, RasterizerDescImpl, RasterizerImpl, RayTracerDescImpl, RayTracerImpl,
    RecordedBindings, RecordedImpl, ResourceImpl, ResourceInfo, SamplerImpl, TileMappingImpl, TimestampsImpl, Wait,
};
use crate::stamps::{MAIN, QUEUES};
use crate::tracker::{Access, Stages, State, Sub};
use crate::{BackendKind, BindingClass, BufferDesc, Capabilities, Device, DeviceInfo, Error, Format, FormatCaps, HeapType, NATIVE_STATE_COMMON, NATIVE_VERSION, NativeDevice, NativeResource, QueueKind, QueueLock, Result, SamplerDesc, ShaderBinaryType, ShaderBlob, TextureDesc};

/// The fake backend's number in `NativeDevice::backend`.
pub(crate) const NATIVE_BACKEND_FAKE: u32 = 0xfa4e;

/// What the fake backend saw.
#[derive(Default)]
pub(crate) struct Log {
    /// What `limits` returns (`None`: the fake's defaults).
    pub(crate) limits: Option<crate::Limits>,
    pub(crate) records: usize,
    /// The recorded operations by name, with barrier batches ("barriers") and full barriers.
    pub(crate) ops: Vec<&'static str>,
    /// `untracked` of the last `BeginRender`.
    pub(crate) untracked: Option<bool>,
    /// The device reports no graphics pipelines.
    pub(crate) no_rasterizer: bool,
    /// What `shading_rate_limits` returns (`None`: no variable rate shading).
    pub(crate) shading_rates: Option<crate::ShadingRateLimits>,
    /// Each `SetShadingRate`, and whether each `BeginRender` had a shading rate image.
    pub(crate) shading: Vec<Option<crate::ShadingRate>>,
    pub(crate) full_barriers: usize,
    /// `full` of each submit.
    pub(crate) submits: Vec<bool>,
    /// Fail the record call with this index.
    pub(crate) fail_record: Option<usize>,
    /// Submits fail with a device loss.
    pub(crate) lose_on_submit: bool,
    /// Group commands, as "push <name> <seq>", "pop <seq>", "marker <name> <seq>".
    pub(crate) groups: Vec<String>,
    /// The device reports no ray tracing pipelines.
    pub(crate) no_rt_pipeline: bool,
    /// What `rays_indirect_args_access` returns (`None`: the trait's default).
    pub(crate) rays_access: Option<(Access, Stages)>,
    /// The `after` access of every barrier the backend got, in order.
    pub(crate) barrier_after: Vec<Access>,
    /// The (before, after, subresource) of every barrier the backend got, in order.
    pub(crate) barrier_log: Vec<(Access, Access, Sub)>,
    /// Each `set_declared` of a list, in order.
    pub(crate) declared: Vec<bool>,
    /// The dynamic offsets of each pipeline operation (dispatch, draw, ray dispatch), in order.
    pub(crate) dynamic_offsets: Vec<Vec<u32>>,
    /// The device's lists take render passes directly (`CommandListImpl::direct_passes`).
    pub(crate) direct_passes: bool,
    /// The device reports no dynamic constant buffers.
    pub(crate) no_dynamic_cbv: bool,
    /// (class, offset, size) of each buffer view a created compute pipeline binds.
    pub(crate) view_binds: Vec<(BindingClass, u64, u64)>,
    /// `CommandListImplDesc::reusable` of each list created.
    pub(crate) created: Vec<bool>,
    /// `FakeRecorded::ready` returns false.
    pub(crate) recorded_busy: bool,
    /// `FakeRecorded::ready`'s next answers, before `recorded_busy` applies again.
    pub(crate) ready_answers: std::collections::VecDeque<bool>,
    /// `FakeRecorded::wait_ready` calls.
    pub(crate) wait_readies: usize,
    /// Each `FakeRecorded::submit`: the fixups' accesses (before, after), and `full`.
    pub(crate) recorded_submits: Vec<(Vec<(Access, Access)>, bool)>,
    /// `FakeRecorded`s dropped.
    pub(crate) recorded_drops: usize,
    /// `FakeList::finish` makes no native body: every submission replays the log.
    pub(crate) no_native: bool,
    /// Each `set_label` of a list.
    pub(crate) labels: Vec<String>,
    /// The push bytes of each dispatch, and the resolved region of each copy.
    pub(crate) pushes: Vec<Vec<u8>>,
    pub(crate) copies: Vec<crate::ResolvedCopy>,
    /// Each one-shot submit's fixups: the resource's size and the accesses (before, after).
    pub(crate) fixups: Vec<Vec<(u64, Access, Access)>>,
    /// `finish` takes a second copy (`wants_second_copy`), as on D3D12.
    pub(crate) second_copy: bool,
    /// `finish_with_second` calls.
    pub(crate) second_copies: usize,
    /// Physical queues the device has (spec 2026-12-02-async-queues): 1 (or 0) aliases both
    /// extra kinds, 2 adds a compute queue (copy aliases main), 3 a copy queue too.
    pub(crate) queues: usize,
    /// The copy queue leaves what its lists touch in COMMON (`QueueImpl::decays_to_common`).
    pub(crate) copy_decays: bool,
    /// Fences stay pending until waited for (else each completes at submit).
    pub(crate) pending: bool,
    /// Per queue, the last fence value submitted and the value completed.
    pub(crate) values: [u64; QUEUES],
    pub(crate) completed: [u64; QUEUES],
    /// Every submission, one-shot, recorded, transition list or sparse bind, in order.
    pub(crate) submitted: Vec<Submitted>,
    /// What `cross_queue` answers (`None`: the default, `Same`).
    pub(crate) cross: Option<CrossQueue>,
    /// Each `cross_queue` question: (before, from, after, to).
    pub(crate) asked: Vec<(Access, QueueIndex, Access, QueueIndex)>,
    /// The device has timestamps (1 ns ticks), on copy lists too with `copy_timestamps`; never
    /// on the compute queue with `no_compute_timestamps`.
    pub(crate) timestamps: bool,
    pub(crate) copy_timestamps: bool,
    pub(crate) no_compute_timestamps: bool,
    /// `settle` calls of lists, and the subresource of each.
    pub(crate) settles: usize,
    pub(crate) settled_subs: Vec<Sub>,
    /// The submit of a list with settles fails (a recorded list's settle tail).
    pub(crate) fail_tail: bool,
    /// The queue `hold_queue` holds now (ruling R3).
    pub(crate) held: Option<QueueIndex>,
    /// `held` at each `lost_info` call (a device-lost report).
    pub(crate) lost_info_held: Vec<Option<QueueIndex>>,
    /// The device reports no compute shaders.
    pub(crate) no_compute: bool,
    /// The device reports no ray tracing (BLAS, TLAS and native TLAS instances otherwise).
    pub(crate) no_raytracing: bool,
    /// Each `WriteTlasTransforms`: (offset, first, count).
    pub(crate) transform_writes: Vec<(u64, u32, u32)>,
    /// Each `TlasInstancesImpl::write` (`None`) or `write_range` (`Some(first)`), with the
    /// instance count.
    pub(crate) instance_writes: Vec<(Option<u32>, usize)>,
    /// Each `TlasInstancesImpl::write_transforms`: the instances' indices.
    pub(crate) cpu_transform_writes: Vec<Vec<u32>>,
    /// Submits return this fence (completed by hand) instead of the queue's next value.
    pub(crate) fence: Option<Arc<ManualFence>>,
    /// TLAS instances created from now on encode builds when recorded, as on Metal.
    pub(crate) instances_at_record: bool,
    /// What `host_buffer_layout` returns (`None`: no cross-device buffers).
    pub(crate) host_layout: Option<(u64, u64)>,
    /// `create_buffer` fails for this kind of memory.
    pub(crate) fail_buffers: Option<HeapType>,
    /// `create_host_buffer` fails.
    pub(crate) fail_host: bool,
    /// Cross-device buffers alive.
    pub(crate) host_buffers: usize,
    /// Each `queue_wait_foreign`: the waiting queue, then the fence's queue and value.
    pub(crate) foreign_waits: Vec<(QueueIndex, QueueIndex, u64)>,
    /// `queue_wait_foreign` is unsupported.
    pub(crate) no_foreign: bool,
}

/// A fence a test completes by hand.
#[derive(Default)]
pub(crate) struct ManualFence(pub(crate) std::sync::atomic::AtomicBool);

impl FenceImpl for ManualFence {
    fn is_done(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn wait(&self) -> Result<()> {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// Native TLAS instances of the fake backend: read at execution, as on D3D12 and Vulkan, or
/// encoded when recorded, as on Metal (`.1`, from `Log::instances_at_record`).
pub(crate) struct FakeInstances(Arc<Mutex<Log>>, bool);

impl crate::backend::TlasInstancesImpl for FakeInstances {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn write(&self, instances: &[crate::backend::TlasInstanceImpl<'_>]) -> Result<()> {
        self.0.lock().unwrap().instance_writes.push((None, instances.len()));
        Ok(())
    }
    fn write_range(&self, first: u32, instances: &[crate::backend::TlasInstanceImpl<'_>]) -> Result<()> {
        self.0.lock().unwrap().instance_writes.push((Some(first), instances.len()));
        Ok(())
    }
    fn write_transforms(&self, items: &[(u32, [[f32; 4]; 3])]) -> Result<()> {
        self.0.lock().unwrap().cpu_transform_writes.push(items.iter().map(|i| i.0).collect());
        Ok(())
    }
    fn encodes_at_record(&self) -> bool {
        self.1
    }
}

/// One submission the fake backend saw.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Submitted {
    pub(crate) queue: QueueIndex,
    pub(crate) value: u64,
    pub(crate) waits: Vec<Wait>,
    /// The fix-ups' accesses (before, after), holders, and whether `before` was dirty.
    pub(crate) fixups: Vec<(Access, Access, QueueIndex, bool)>,
    pub(crate) full: bool,
    /// `settle` calls recorded into the list (a transition list has some).
    pub(crate) settles: usize,
    /// The queue held (`hold_queue`) at the submit.
    pub(crate) held: Option<QueueIndex>,
}

impl Log {
    /// The next fence value of `queue`, as a fence (completed at once unless `pending`), or the
    /// manual `fence` when a test set one.
    fn fence(&mut self, log: &Arc<Mutex<Log>>, queue: QueueIndex) -> Arc<dyn FenceImpl> {
        self.values[queue] += 1;
        let value = self.values[queue];
        if !self.pending {
            self.completed[queue] = value;
        }
        if let Some(f) = &self.fence {
            return f.clone();
        }
        Arc::new(FakeFence { log: log.clone(), queue, value })
    }

    /// The submissions' waits, in order.
    pub(crate) fn waits(&self) -> Vec<Vec<Wait>> {
        self.submitted.iter().map(|s| s.waits.clone()).collect()
    }
}

/// A fence of the fake backend: value `value` of physical queue `queue`.
pub(crate) struct FakeFence {
    log: Arc<Mutex<Log>>,
    queue: QueueIndex,
    value: u64,
}

impl FenceImpl for FakeFence {
    fn is_done(&self) -> bool {
        self.log.lock().unwrap().completed[self.queue] >= self.value
    }
    fn wait(&self) -> Result<()> {
        let mut log = self.log.lock().unwrap();
        log.completed[self.queue] = log.completed[self.queue].max(self.value);
        Ok(())
    }
    fn point(&self) -> Option<(QueueIndex, u64)> {
        Some((self.queue, self.value))
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// An extra queue of the fake backend.
struct FakeQueue {
    index: QueueIndex,
    decays: bool,
}

impl QueueImpl for FakeQueue {
    fn index(&self) -> QueueIndex {
        self.index
    }
    fn decays_to_common(&self) -> bool {
        self.decays
    }
}

/// A list of the fake backend, for physical queue `.1`, with its `settle` calls (`.2`).
pub(crate) struct FakeList(Arc<Mutex<Log>>, QueueIndex, usize);

impl CommandListImpl for FakeList {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
        let mut log = self.0.lock().unwrap();
        log.ops.push("barriers");
        log.barrier_after.extend(barriers.iter().map(|b| b.after.access));
        log.barrier_log.extend(barriers.iter().map(|b| (b.before.access, b.after.access, b.sub)));
        Ok(())
    }
    fn direct_passes(&self) -> bool {
        self.0.lock().unwrap().direct_passes
    }
    fn full_barrier(&mut self) -> Result<()> {
        let mut log = self.0.lock().unwrap();
        log.full_barriers += 1;
        log.ops.push("full_barrier");
        Ok(())
    }
    fn record(&mut self, op: Op<'_>) -> Result<()> {
        let mut log = self.0.lock().unwrap();
        log.records += 1;
        if let Op::Dispatch { offsets, .. }
        | Op::DispatchIndirect { offsets, .. }
        | Op::DispatchRays { offsets, .. }
        | Op::DispatchRaysIndirect { offsets, .. }
        | Op::Draw { offsets, .. }
        | Op::DrawIndirect { offsets, .. }
        | Op::DrawIndexed { offsets, .. }
        | Op::DrawIndexedIndirect { offsets, .. }
        | Op::DispatchMesh { offsets, .. }
        | Op::DispatchMeshIndirect { offsets, .. } = &op
        {
            log.dynamic_offsets.push(offsets.to_vec());
        }
        let name = match op {
            Op::BeginRender { pass } => {
                log.untracked = Some(pass.untracked);
                if pass.shading_rate.is_some() {
                    log.shading.push(None);
                }
                "BeginRender"
            }
            Op::SetShadingRate(rate) => {
                log.shading.push(Some(rate));
                "SetShadingRate"
            }
            Op::EndRender => "EndRender",
            Op::SetDepthBounds(..) => "SetDepthBounds",
            Op::ResetQuery { .. } => "ResetQuery",
            Op::BeginQuery { .. } => "BeginQuery",
            Op::EndQuery { .. } => "EndQuery",
            Op::ResolveQueries { .. } => "ResolveQueries",
            Op::Draw { .. } => "Draw",
            Op::DrawIndexed { .. } => "DrawIndexed",
            Op::SetIndexBuffer { .. } => "SetIndexBuffer",
            Op::SetVertexBuffer { .. } => "SetVertexBuffer",
            Op::SetViewport(_) => "SetViewport",
            Op::Copy { copy, .. } => {
                log.copies.push(*copy);
                "Copy"
            }
            Op::Resolve { .. } => "Resolve",
            Op::Dispatch { push, .. } => {
                log.pushes.push(push.to_vec());
                "Dispatch"
            }
            Op::DispatchIndirect { .. } => "DispatchIndirect",
            Op::DispatchRaysIndirect { .. } => "DispatchRaysIndirect",
            Op::BuildTlasFrom { .. } => "BuildTlasFrom",
            Op::BuildBlas { .. } => "BuildBlas",
            Op::BuildMicromap { .. } => "BuildMicromap",
            Op::BuildClusters { .. } => "BuildClusters",
            Op::BuildClusterBlas { .. } => "BuildClusterBlas",
            Op::WriteTlasTransforms { offset, first, count, .. } => {
                log.transform_writes.push((offset, first, count));
                "WriteTlasTransforms"
            }
            _ => "other",
        };
        log.ops.push(name);
        if log.fail_record == Some(log.records - 1) {
            return Err(Error::Backend("fake record failure".into()));
        }
        Ok(())
    }
    fn debug_group(&mut self, cmd: GroupCmd<'_>) -> Result<()> {
        let mut log = self.0.lock().unwrap();
        let (op, text) = match cmd {
            GroupCmd::Push { name, seq } => ("Push", format!("push {name} {seq}")),
            GroupCmd::Pop { seq } => ("Pop", format!("pop {seq}")),
            GroupCmd::Marker { name, seq } => ("Marker", format!("marker {name} {seq}")),
        };
        log.ops.push(op);
        log.groups.push(text);
        Ok(())
    }
    fn submit(self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool, waits: &[Wait]) -> Result<Arc<dyn FenceImpl>> {
        if self.0.lock().unwrap().lose_on_submit {
            return Err(Error::DeviceLost { reason: "fake removal".into(), report: None });
        }
        let mut log = self.0.lock().unwrap();
        if self.2 > 0 && log.fail_tail {
            return Err(Error::Backend("fake tail failure".into()));
        }
        if self.2 == 0 {
            log.submits.push(full);
            log.fixups.push(fixups.iter().map(|b| (b.resource.info().size, b.before.access, b.after.access)).collect());
        }
        let fence = log.fence(&self.0, self.1);
        let value = log.values[self.1];
        let held = log.held;
        log.submitted.push(Submitted { queue: self.1, value, waits: waits.to_vec(), fixups: fixups.iter().map(|b| (b.before.access, b.after.access, b.holder, b.before.dirty)).collect(), full, settles: self.2, held });
        Ok(fence)
    }
    fn write_timestamp(&mut self, _q: &dyn TimestampsImpl, _index: u32) -> Result<()> {
        Ok(())
    }
    fn resolve_timestamps(&mut self, _q: &dyn TimestampsImpl, _runs: &[crate::backend::TimestampRun], _dst: &dyn ResourceImpl) -> Result<()> {
        Ok(())
    }
    fn settle(&mut self, _resource: &dyn ResourceImpl, sub: Sub, _from: State, _holder: crate::backend::QueueIndex) -> Result<()> {
        self.2 += 1;
        let mut log = self.0.lock().unwrap();
        log.settles += 1;
        log.settled_subs.push(sub);
        Ok(())
    }
    fn set_label(&mut self, label: &str) {
        self.0.lock().unwrap().labels.push(label.to_string());
    }
    fn set_declared(&mut self, declared: bool) {
        self.0.lock().unwrap().declared.push(declared);
    }
    fn finish(self: Box<Self>) -> Result<Option<Box<dyn RecordedImpl>>> {
        if self.0.lock().unwrap().no_native {
            return Ok(None);
        }
        Ok(Some(Box::new(FakeRecorded(self.0.clone(), self.1))))
    }
    fn wants_second_copy(&self) -> bool {
        self.0.lock().unwrap().second_copy
    }
    fn finish_with_second(self: Box<Self>, _second: Box<dyn CommandListImpl>) -> Result<Option<Box<dyn RecordedImpl>>> {
        self.0.lock().unwrap().second_copies += 1;
        self.finish()
    }
}

/// A finished reusable list of the fake backend, for physical queue `.1`.
pub(crate) struct FakeRecorded(Arc<Mutex<Log>>, QueueIndex);

impl RecordedImpl for FakeRecorded {
    fn ready(&self) -> bool {
        let mut log = self.0.lock().unwrap();
        log.ready_answers.pop_front().unwrap_or(!log.recorded_busy)
    }
    fn wait_ready(&self) -> Result<()> {
        self.0.lock().unwrap().wait_readies += 1;
        Ok(())
    }
    fn submit(&self, fixups: &[BarrierImpl<'_>], full: bool, waits: &[Wait]) -> Result<Arc<dyn FenceImpl>> {
        let accesses = fixups.iter().map(|b| (b.before.access, b.after.access)).collect();
        let mut log = self.0.lock().unwrap();
        log.recorded_submits.push((accesses, full));
        let fence = log.fence(&self.0, self.1);
        let value = log.values[self.1];
        let held = log.held;
        log.submitted.push(Submitted { queue: self.1, value, waits: waits.to_vec(), fixups: fixups.iter().map(|b| (b.before.access, b.after.access, b.holder, b.before.dirty)).collect(), full, settles: 0, held });
        Ok(fence)
    }
}

impl Drop for FakeRecorded {
    fn drop(&mut self) {
        self.0.lock().unwrap().recorded_drops += 1;
    }
}

/// A resource of the fake backend (`.1`: the log, for sparse binds; `.2`: an acceleration
/// structure).
pub(crate) struct FakeResource(ResourceInfo, Arc<Mutex<Log>>, bool);

impl ResourceImpl for FakeResource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn can_be_target(&self) -> bool {
        self.0.texture.is_some_and(|t| !t.sparse)
    }
    fn is_shading_rate_image(&self) -> bool {
        self.0.texture.is_some_and(|t| t.format == crate::SHADING_RATE_IMAGE_FORMAT) && self.1.lock().unwrap().shading_rates.is_some()
    }
    fn info(&self) -> &ResourceInfo {
        &self.0
    }
    /// Kept nowhere: what is read is zeros.
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        Ok(())
    }
    fn read(&self, _offset: u64, out: &mut [u8]) -> Result<()> {
        out.fill(0);
        Ok(())
    }
    fn is_acceleration_structure(&self) -> bool {
        self.2
    }
    fn export_native(&self) -> Result<NativeResource> {
        Ok(NativeResource { version: NATIVE_VERSION, handles: [self as *const _ as u64, 0], offset: 0, state: NATIVE_STATE_COMMON })
    }
    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(FakeView { parent: this.clone(), view: v.clone() }))
    }
    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(FakeBufferView { info: crate::view::buffer_view_info(&self.0, v), parent: this.clone(), view: *v }))
    }
    /// A bind on the main queue, as D3D12 and Vulkan do.
    fn bind_tiles_submit(&self, _tiles: &[TileMappingImpl<'_>]) -> Result<Arc<dyn FenceImpl>> {
        let mut log = self.1.lock().unwrap();
        let fence = log.fence(&self.1, MAIN);
        let value = log.values[MAIN];
        let held = log.held;
        log.submitted.push(Submitted { queue: MAIN, value, waits: Vec::new(), fixups: Vec::new(), full: false, settles: 0, held });
        Ok(fence)
    }
}

/// A cross-device buffer of the fake backend.
struct FakeHostBuffer {
    info: ResourceInfo,
    block: Arc<crate::cross_device::HostBlock>,
    log: Arc<Mutex<Log>>,
}

impl Drop for FakeHostBuffer {
    fn drop(&mut self) {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).host_buffers -= 1;
    }
}

impl ResourceImpl for FakeHostBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn host_memory(&self) -> bool {
        true
    }
    fn export_native(&self) -> Result<NativeResource> {
        unreachable!("the core refuses it")
    }
    fn map(&self) -> Result<*mut u8> {
        Ok(self.block.ptr())
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.block.ptr().add(offset as usize), data.len()) };
        Ok(())
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        unsafe { std::ptr::copy_nonoverlapping(self.block.ptr().add(offset as usize), out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

/// A texture view of the fake backend.
pub(crate) struct FakeView {
    parent: Arc<dyn ResourceImpl>,
    view: crate::view::ResolvedView,
}

impl ResourceImpl for FakeView {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        self.parent.info()
    }
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        unimplemented!()
    }
    fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
        unimplemented!()
    }
    fn is_view(&self) -> bool {
        true
    }
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        Some((&self.parent, &self.view))
    }
}

/// A buffer view of the fake backend: its own info, its buffer and its range.
pub(crate) struct FakeBufferView {
    info: ResourceInfo,
    parent: Arc<dyn ResourceImpl>,
    view: crate::view::ResolvedBufferView,
}

impl ResourceImpl for FakeBufferView {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        unimplemented!()
    }
    fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
        unimplemented!()
    }
    fn is_view(&self) -> bool {
        true
    }
    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        Some((&self.parent, &self.view))
    }
}

pub(crate) struct FakeCompute;

impl ComputeImpl for FakeCompute {
    fn snapshot(&self) -> RecordedBindings {
        Arc::new(())
    }
    fn bind(&self, _class: BindingClass, _index: u32, _resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        Ok(())
    }
}

pub(crate) struct FakeRasterizer;

impl RasterizerImpl for FakeRasterizer {
    fn snapshot(&self) -> RecordedBindings {
        Arc::new(())
    }
    fn bind(&self, _class: BindingClass, _index: u32, _resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        Ok(())
    }
}

pub(crate) struct FakeRayTracer;

impl RayTracerImpl for FakeRayTracer {
    fn snapshot(&self) -> RecordedBindings {
        Arc::new(())
    }
    fn bind(&self, _class: BindingClass, _index: u32, _resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        Ok(())
    }
}

pub(crate) struct FakeDevice {
    info: DeviceInfo,
    log: Arc<Mutex<Log>>,
    lock: QueueLock,
}

impl FakeDevice {
    pub(crate) fn new(log: Arc<Mutex<Log>>) -> Self {
        Self { info: DeviceInfo::default(), log, lock: QueueLock::new() }
    }

    fn buffer_info(desc: &BufferDesc) -> ResourceInfo {
        ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: desc.size, row_pitch: 0, heap_type: desc.heap_type }
    }

    fn texture_info(desc: &TextureDesc) -> ResourceInfo {
        let size = desc.width as u64 * desc.height as u64 * desc.depth as u64 * 4;
        ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch: desc.width * 4, heap_type: HeapType::Default }
    }

    fn accel(&self, size: u64) -> Arc<dyn ResourceImpl> {
        let desc = BufferDesc { size, ..Default::default() };
        let info = ResourceInfo { texture: None, buffer: Some(desc), size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default };
        Arc::new(FakeResource(info, self.log.clone(), true))
    }
}

impl DeviceImpl for FakeDevice {
    fn queue_wait_foreign(&self, q: QueueIndex, fence: &dyn FenceImpl) -> Result<()> {
        let mut log = self.log.lock().unwrap();
        if log.no_foreign {
            return Err(Error::Unsupported("foreign fences".into()));
        }
        let f = fence.as_any().and_then(|f| f.downcast_ref::<FakeFence>()).unwrap();
        log.foreign_waits.push((q, f.queue, f.value));
        Ok(())
    }
    fn hold_queue(&self, q: QueueIndex) -> Option<Box<dyn crate::backend::QueueHold + '_>> {
        struct Held(Arc<Mutex<Log>>);
        impl Drop for Held {
            fn drop(&mut self) {
                self.0.lock().unwrap().held = None;
            }
        }
        let mut log = self.log.lock().unwrap();
        assert_eq!(log.held, None, "a queue held twice");
        log.held = Some(q);
        Some(Box::new(Held(self.log.clone())))
    }
    fn lost_info(&self) -> crate::backend::LostInfo {
        let mut log = self.log.lock().unwrap();
        let held = log.held;
        log.lost_info_held.push(held);
        crate::backend::LostInfo::default()
    }
    fn backend(&self) -> BackendKind {
        BackendKind::Vulkan
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        let log = self.log.lock().unwrap();
        Capabilities {
            compute: !log.no_compute,
            rasterizer: !log.no_rasterizer,
            bindless: true,
            raytracing: !log.no_raytracing,
            raytracing_pipeline: !log.no_rt_pipeline,
            reusable_lists: true,
            timestamps: log.timestamps,
            copy_timestamps: log.copy_timestamps,
            async_compute: log.queues >= 2,
            copy_queue: log.queues >= 3,
            dynamic_constant_buffers: !log.no_dynamic_cbv,
            heap_acceleration_structures: !log.no_raytracing,
            shared_memory: false,
            shared_fences: false,
            draw_indirect_count: self.draw_indirect_count(),
            vertex_buffers: true,
            shading_rate: log.shading_rates.is_some(),
            shading_rate_image: log.shading_rates.is_some_and(|l| l.image),
            max_views: 0,
            depth_clamp: true,
            conservative_rasterization: true,
            depth_bounds: true,
            occlusion_queries: true,
            pipeline_statistics: true,
            cross_device_buffers: log.host_layout.is_some(),
            ..Default::default()
        }
    }
    fn limits(&self) -> crate::Limits {
        if let Some(l) = self.log.lock().unwrap().limits {
            return l;
        }
        crate::Limits {
            max_texture_2d: 16384,
            max_texture_array_layers: 2048,
            max_buffer_size: 1 << 31,
            max_structured_buffer_range: 1 << 31,
            max_texel_buffer_elements: 1 << 27,
            max_constant_buffer_range: 65536,
            max_color_targets: 8,
            max_color_target_bytes_per_sample: 64,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroups_per_dimension: 65535,
            max_srv_per_stage: 128,
            max_uav_per_stage: 64,
            max_samplers_per_stage: 16,
            min_buffer_view_offset_alignment: 16,
        }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Spirv
    }
    fn create_heap(&self, _heap_type: HeapType, _size: u64) -> Result<Arc<dyn HeapImpl>> {
        unimplemented!()
    }
    fn create_buffer(&self, desc: &BufferDesc, _heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if self.log.lock().unwrap().fail_buffers == Some(desc.heap_type) {
            return Err(Error::Buffer("fake: out of memory".into()));
        }
        Ok(Arc::new(FakeResource(Self::buffer_info(desc), self.log.clone(), false)))
    }
    fn host_buffer_layout(&self, _desc: &BufferDesc) -> Result<(u64, u64)> {
        Ok(self.log.lock().unwrap().host_layout.unwrap())
    }
    fn create_host_buffer(&self, block: &Arc<crate::cross_device::HostBlock>, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let mut log = self.log.lock().unwrap();
        let (size, alignment) = log.host_layout.unwrap();
        assert!(block.size() >= size && block.size().is_multiple_of(alignment) && (block.ptr() as u64).is_multiple_of(alignment));
        if log.fail_host {
            return Err(Error::Buffer("no".into()));
        }
        log.host_buffers += 1;
        Ok(Arc::new(FakeHostBuffer { info: Self::buffer_info(desc), block: block.clone(), log: self.log.clone() }))
    }
    fn create_texture(&self, desc: &TextureDesc, _heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(FakeResource(Self::texture_info(desc), self.log.clone(), false)))
    }
    fn shading_rate_limits(&self) -> Option<crate::ShadingRateLimits> {
        self.log.lock().unwrap().shading_rates
    }
    fn create_shading_rate_image(&self, width: u32, height: u32) -> Result<Arc<dyn ResourceImpl>> {
        self.create_texture(&TextureDesc::d2(width, height, crate::SHADING_RATE_IMAGE_FORMAT), None)
    }
    /// Handle 0 is the log: an adopted fake device logs into the exporter's.
    fn export_native(&self) -> Result<NativeDevice> {
        Ok(NativeDevice { version: NATIVE_VERSION, backend: NATIVE_BACKEND_FAKE, handles: [Arc::as_ptr(&self.log) as u64, 0, 0, 0, 0, 0, 0, 0], features: 0, queue_lock: self.lock.native() })
    }
    unsafe fn adopt_buffer(&self, _native: &NativeResource, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(FakeResource(Self::buffer_info(desc), self.log.clone(), false)))
    }
    unsafe fn adopt_texture(&self, _native: &NativeResource, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(FakeResource(Self::texture_info(desc), self.log.clone(), false)))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        // Depth-stencil textures too (kind checks refuse their copies on extra queues).
        crate::backend::legacy_caps(if format == Format::D24_UNORM_S8_UINT { Format::D32_FLOAT } else { format })
    }
    /// 2 and 4 samples, not 8 (so the core's refusal of a count the device lacks is tested).
    fn sample_counts(&self, _format: Format) -> u32 {
        2 | 4
    }
    fn can_resolve(&self, format: Format) -> bool {
        format != Format::R32_FLOAT
    }
    fn create_sampler(&self, _desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        unimplemented!()
    }
    fn create_descriptor_heap(&self, _resources: u32, _samplers: u32) -> Result<Arc<dyn crate::backend::DescriptorHeapImpl>> {
        Ok(Arc::new(FakeDescriptorHeap))
    }
    fn create_compute(&self, _shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        let mut log = self.log.lock().unwrap();
        for (class, list) in [(BindingClass::Cbv, desc.cbv), (BindingClass::Srv, desc.srv), (BindingClass::Uav, desc.uav)] {
            for (_, v) in list.iter().flatten().filter_map(|r| r.buffer_view_of()) {
                log.view_binds.push((class, v.offset, v.size));
            }
        }
        Ok(Arc::new(FakeCompute))
    }
    fn create_rasterizer(&self, _vs: &ShaderBlob, _ps: &ShaderBlob, _desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Ok(Arc::new(FakeRasterizer))
    }
    fn create_raytracer(&self, _library: &ShaderBlob, _desc: &RayTracerDescImpl<'_>) -> Result<Arc<dyn RayTracerImpl>> {
        Ok(Arc::new(FakeRayTracer))
    }
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (Access, Stages) {
        self.log.lock().unwrap().rays_access.unwrap_or((Access::Indirect, Stages::INDIRECT))
    }
    fn create_command_list(&self, desc: &CommandListImplDesc) -> Result<Box<dyn CommandListImpl>> {
        self.log.lock().unwrap().created.push(desc.reusable);
        let queue = match desc.kind {
            QueueKind::Main => MAIN,
            kind => self.queue(kind).map_or(MAIN, |q| q.index()),
        };
        Ok(Box::new(FakeList(self.log.clone(), queue, 0)))
    }
    fn create_blas(&self, _desc: &crate::BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(self.accel(256))
    }
    fn compact_blases(&self, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        Ok(blases.iter().map(|_| self.accel(128)).collect())
    }
    fn create_tlas(&self, _desc: &crate::TlasDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(self.accel(512))
    }
    /// Read at execution, as on D3D12 and Vulkan, unless `Log::instances_at_record`.
    fn create_tlas_instances(&self, _max: u32) -> Result<Arc<dyn crate::backend::TlasInstancesImpl>> {
        let at_record = self.log.lock().unwrap().instances_at_record;
        Ok(Arc::new(FakeInstances(self.log.clone(), at_record)))
    }
    fn create_timestamps(&self, _count: u32) -> Result<Arc<dyn TimestampsImpl>> {
        Ok(Arc::new(FakeTimestamps))
    }
    fn create_queries(&self, _kind: crate::QueryKind, _count: u32) -> Result<Arc<dyn crate::backend::QueriesImpl>> {
        Ok(Arc::new(FakeTimestamps))
    }
    fn timestamp_period_ns(&self) -> f64 {
        if self.log.lock().unwrap().timestamps { 1.0 } else { 0.0 }
    }
    fn queue_timestamp_period_ns(&self, queue: QueueIndex) -> f64 {
        if queue == 1 && self.log.lock().unwrap().no_compute_timestamps { 0.0 } else { self.timestamp_period_ns() }
    }
    fn completed(&self, queue: QueueIndex) -> u64 {
        self.log.lock().unwrap().completed[queue]
    }
    fn queue(&self, kind: QueueKind) -> Option<Arc<dyn QueueImpl>> {
        let log = self.log.lock().unwrap();
        match kind {
            QueueKind::Compute if log.queues >= 2 => Some(Arc::new(FakeQueue { index: 1, decays: false })),
            QueueKind::Copy if log.queues >= 3 => Some(Arc::new(FakeQueue { index: 2, decays: log.copy_decays })),
            _ => None,
        }
    }
    #[allow(private_interfaces)]
    fn cross_queue(&self, _list: Option<&dyn Any>, _resource: &dyn ResourceImpl, _sub: Sub, before: State, from: QueueIndex, after: State, to: QueueIndex) -> CrossQueue {
        let mut log = self.log.lock().unwrap();
        log.asked.push((before.access, from, after.access, to));
        log.cross.unwrap_or(CrossQueue::Same)
    }
}

/// A descriptor heap of the fake backend: writes succeed and are forgotten.
struct FakeDescriptorHeap;

impl crate::backend::DescriptorHeapImpl for FakeDescriptorHeap {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn write(&self, _index: u32, _class: BindingClass, _resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        Ok(())
    }
    fn write_sampler(&self, _index: u32, _sampler: &Arc<dyn SamplerImpl>) -> Result<()> {
        Ok(())
    }
}

/// Timestamp slots of the fake backend.
struct FakeTimestamps;

impl TimestampsImpl for FakeTimestamps {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl crate::backend::QueriesImpl for FakeTimestamps {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A fake device over the log and the queue lock of the fake device `native` exported.
///
/// # Safety
/// The exporting device is alive.
pub(crate) unsafe fn adopt(native: &NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    let ptr = native.handles[0] as *const Mutex<Log>;
    let log = unsafe {
        Arc::increment_strong_count(ptr);
        Arc::from_raw(ptr)
    };
    Ok(Arc::new(FakeDevice { info: DeviceInfo::default(), log, lock: QueueLock::foreign(native.queue_lock)? }))
}

pub(crate) fn fake(fail_record: Option<usize>) -> (Device, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log { fail_record, ..Default::default() }));
    (Device::wrap(Arc::new(FakeDevice::new(log.clone())), false), log)
}

/// A fake device that reports `info`.
pub(crate) fn fake_info(info: DeviceInfo) -> (Device, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    (Device::wrap(Arc::new(FakeDevice { info, ..FakeDevice::new(log.clone()) }), false), log)
}

/// A fake device with `queues` physical queues (1 to 3) whose fences stay pending until waited
/// for.
pub(crate) fn fake_queues(queues: usize) -> (Device, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log { queues, pending: true, ..Default::default() }));
    (Device::wrap(Arc::new(FakeDevice::new(log.clone())), false), log)
}

#[cfg(test)]
mod tests {
    //! Export and adoption, and the resting rule (spec 2026-12-08-native-adopt), on the fake.
    use super::*;
    use crate::tracker::{State, Sub};
    use crate::{BufferViewDesc, CopyRegion, NATIVE_STATE_COMMON, NATIVE_VERSION, NativeResource, tracked_key};

    fn desc(size: u64) -> BufferDesc {
        BufferDesc { size, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false }
    }

    /// (name, bytes, hardware, discrete, ray tracing) of each device, in the order listed.
    fn devices(list: &[(&str, u64, bool, bool, bool)]) -> Vec<Device> {
        let device = |&(name, memory, is_hardware, is_discrete, raytracing): &(&str, u64, bool, bool, bool)| {
            let (d, log) = fake_info(DeviceInfo { name: name.into(), dedicated_video_memory: memory, is_hardware, is_discrete, ..Default::default() });
            log.lock().unwrap().no_raytracing = !raytracing;
            d
        };
        list.iter().map(device).collect()
    }

    // An 8 GB pair as the drivers report them.
    const RADEON: (&str, u64, bool, bool, bool) = ("radeon", 8589934592, true, true, true);
    const GEFORCE: (&str, u64, bool, bool, bool) = ("geforce", 8847884288, true, true, false);
    const SOFTWARE: (&str, u64, bool, bool, bool) = ("software", 0, false, false, true);

    #[test]
    fn best_device_compares_memory_in_whole_gib() {
        let best = |list: &[_]| Device::pick_best(devices(list)).unwrap().info().name.clone();
        assert_eq!(best(&[RADEON, GEFORCE, SOFTWARE]), "radeon");
        assert_eq!(best(&[GEFORCE, RADEON]), "geforce"); // a tie: the first listed
        assert_eq!(best(&[RADEON, ("12", 12 << 30, true, true, false)]), "12");
        assert_eq!(best(&[("integrated", 0, true, false, true), GEFORCE]), "geforce");
        assert_eq!(best(&[SOFTWARE, ("integrated", 0, true, false, true)]), "integrated");
        assert!(matches!(Device::pick_best(Vec::new()), Err(Error::Backend(_))));
    }

    #[test]
    fn best_device_with_features() {
        let raytracing = Capabilities { raytracing: true, ..Default::default() };
        let best = |list: &[_], required: &Capabilities| Device::pick_best_with(devices(list), required).map(|d| d.info().name.clone());
        let bigger = ("12", 12 << 30, true, true, false);
        assert_eq!(best(&[bigger, GEFORCE, SOFTWARE, RADEON], &raytracing).unwrap(), "radeon");
        assert_eq!(best(&[bigger, RADEON], &Capabilities::default()).unwrap(), "12");
        assert_eq!(best(&[GEFORCE, SOFTWARE], &raytracing).unwrap(), "software");
        let Err(Error::Unsupported(message)) = best(&[GEFORCE, RADEON], &Capabilities { opacity_micromap: true, max_views: 2, ..raytracing }) else { panic!() };
        assert_eq!(message, "no device has the required features: geforce lacks raytracing, opacity_micromap, max_views; radeon lacks opacity_micromap, max_views");
        assert!(matches!(best(&[], &raytracing), Err(Error::Backend(_))));
    }

    #[test]
    fn capabilities_by_name() {
        let caps = Capabilities { mesh_shader: true, ..Default::default() };
        assert_eq!(caps.feature("mesh_shader"), Some(true));
        assert_eq!(caps.feature("raytracing"), Some(false));
        assert_eq!(caps.feature("mesh_shaders"), None);
        assert_eq!(caps.features().filter(|(_, has)| *has).count(), 1);
    }

    #[test]
    fn adopt_checks_version_and_backend() {
        let (d, _) = fake(None);
        let mut n = d.export_native().unwrap();
        n.version = 7;
        let e = unsafe { Device::adopt_native(&n) }.err().unwrap();
        // Both versions named.
        assert!(matches!(&e, Error::Unsupported(m) if m.contains('7') && m.contains(&NATIVE_VERSION.to_string())), "{e:?}");
        n.version = NATIVE_VERSION;
        n.backend = 99;
        assert!(matches!(unsafe { Device::adopt_native(&n) }, Err(Error::Unsupported(_))));
    }

    #[test]
    fn adopted_devices_share_the_log_and_the_lock() {
        let (d, log) = fake(None);
        let n = d.export_native().unwrap();
        let a = unsafe { Device::adopt_native(&n) }.unwrap();
        let before = log.lock().unwrap().submitted.len();
        Device::finish(a.submit(a.create_command_list().unwrap()).unwrap()).unwrap();
        assert_eq!(log.lock().unwrap().submitted.len(), before + 1);
        // The adopter re-exports the exporter's lock.
        let m = a.export_native().unwrap();
        assert_eq!(m.queue_lock.ctx, n.queue_lock.ctx);
        let zeroed = crate::NativeDevice { queue_lock: crate::NativeLock { ctx: std::ptr::null(), lock: None, unlock: None }, ..n };
        assert!(matches!(unsafe { Device::adopt_native(&zeroed) }, Err(Error::Value(_))));
    }

    #[test]
    fn adopting_one_device_twice_gives_the_same_device() {
        let (d, _) = fake(None);
        let n = d.export_native().unwrap();
        let a = unsafe { Device::adopt_native(&n) }.unwrap();
        let b = unsafe { Device::adopt_native(&n) }.unwrap();
        assert!(a.same(&b), "one native device, one Device");
        assert!(!a.same(&d), "the exporter stays a device of its own");
        // Objects of either adoption mix in one command list.
        let src = a.create_buffer(desc(256)).unwrap();
        let dst = b.create_buffer(desc(256)).unwrap();
        let mut list = b.create_command_list().unwrap();
        list.copy(&src, &dst, &CopyRegion { size: 256, ..Default::default() }).unwrap();
        Device::finish(b.submit(list).unwrap()).unwrap();
        // Once every handle is gone, the next adoption is a new Device (nothing kept alive).
        let weak = Arc::downgrade(&a.state);
        drop((a, b, src, dst));
        assert!(weak.upgrade().is_none(), "the table does not keep an adopted device alive");
        let c = unsafe { Device::adopt_native(&n) }.unwrap();
        assert!(c.same(&unsafe { Device::adopt_native(&n) }.unwrap()));
    }

    #[test]
    fn adopt_resource_checks() {
        let (d, _) = fake(None);
        let mut n = NativeResource { version: NATIVE_VERSION, handles: [1, 0], offset: 0, state: 5 };
        assert!(matches!(unsafe { d.adopt_buffer(&n, desc(256)) }, Err(Error::Value(_))));
        n.state = NATIVE_STATE_COMMON;
        assert!(matches!(unsafe { d.adopt_buffer(&n, desc(0)) }, Err(Error::Buffer(_))));
        assert!(matches!(unsafe { d.adopt_buffer(&n, BufferDesc { sparse: true, ..desc(256) }) }, Err(Error::Unsupported(_))));
        n.version = 2;
        assert!(matches!(unsafe { d.adopt_buffer(&n, desc(256)) }, Err(Error::Unsupported(_))));
        n.version = NATIVE_VERSION;
        let b = unsafe { d.adopt_buffer(&n, desc(256)) }.unwrap();
        assert_eq!(b.info().size, 256);
        // Adopted resources rest from the start.
        assert!(d.state.lock().unwrap().is_resting(tracked_key(&b.inner)));
        let t = unsafe { d.adopt_texture(&n, TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)) }.unwrap();
        assert_eq!(t.info().width(), 8);
        assert!(matches!(unsafe { d.adopt_texture(&n, TextureDesc::d2(0, 8, Format::R8G8B8A8_UNORM)) }, Err(Error::Value(_))));
    }

    #[test]
    fn resting_resources_end_each_submission_in_common() {
        let (d, log) = fake(None);
        let b = d.create_buffer(desc(256)).unwrap();
        let other = d.create_buffer(desc(256)).unwrap();
        let n = b.export_native().unwrap();
        assert_eq!(n.state, NATIVE_STATE_COMMON);
        assert!(d.state.lock().unwrap().is_resting(tracked_key(&b.inner)));
        let settles = log.lock().unwrap().settles;
        let full_barriers = log.lock().unwrap().full_barriers;
        let mut list = d.create_command_list().unwrap();
        list.copy(&other, &b, &CopyRegion::default()).unwrap();
        Device::finish(d.submit(list).unwrap()).unwrap();
        let l = log.lock().unwrap();
        // One settle of `b` (the resting one), none of `other`, after a full barrier.
        assert_eq!(l.settles, settles + 1);
        assert_eq!(l.full_barriers, full_barriers + 1);
        assert_eq!(l.ops.iter().rev().take(2).collect::<Vec<_>>(), [&"full_barrier", &"Copy"]);
        assert_eq!(l.submitted.last().unwrap().settles, 1);
        drop(l);
        let state = d.state.lock().unwrap();
        assert_eq!(state.states_of(tracked_key(&b.inner)), vec![(Sub::Whole, State::COMMON)]);
        assert_ne!(state.states_of(tracked_key(&other.inner)), vec![(Sub::Whole, State::COMMON)]);
    }

    #[test]
    fn unused_resting_resources_are_left_alone() {
        let (d, log) = fake(None);
        let b = d.create_buffer(desc(256)).unwrap();
        let (x, y) = (d.create_buffer(desc(4)).unwrap(), d.create_buffer(desc(4)).unwrap());
        b.export_native().unwrap();
        let (settles, full_barriers) = {
            let l = log.lock().unwrap();
            (l.settles, l.full_barriers)
        };
        let mut list = d.create_command_list().unwrap();
        list.copy(&x, &y, &CopyRegion::default()).unwrap();
        Device::finish(d.submit(list).unwrap()).unwrap();
        let l = log.lock().unwrap();
        assert_eq!(l.settles, settles);
        assert_eq!(l.full_barriers, full_barriers);
    }

    #[test]
    fn dropping_a_resting_resource_forgets_it() {
        let (d, _) = fake(None);
        let b = d.create_buffer(desc(256)).unwrap();
        b.export_native().unwrap();
        let key = tracked_key(&b.inner);
        drop(b);
        assert!(!d.state.lock().unwrap().is_resting(key));
    }

    #[test]
    fn recorded_lists_with_resting_resources_get_a_settle_tail() {
        let (d, log) = fake(None);
        let b = d.create_buffer(desc(256)).unwrap();
        let x = d.create_buffer(desc(256)).unwrap();
        let mut list = d.create_reusable_command_list().unwrap();
        list.copy(&x, &b, &CopyRegion::default()).unwrap();
        let rec = list.finish().unwrap();
        b.export_native().unwrap();
        let (settles, submitted) = {
            let l = log.lock().unwrap();
            (l.settles, l.submitted.len())
        };
        for _ in 0..2 {
            let fence = d.submit_recorded(&rec).unwrap();
            // The caller's fence is the tail's: it follows the body on the same queue.
            let l = log.lock().unwrap();
            let (body, tail) = (&l.submitted[l.submitted.len() - 2], l.submitted.last().unwrap());
            assert_eq!((body.queue, body.settles, tail.queue, tail.settles), (MAIN, 0, MAIN, 1));
            assert!(tail.full && tail.waits.is_empty() && tail.fixups.is_empty());
            assert_eq!(fence.point(), Some((MAIN, tail.value)));
            drop(l);
            Device::finish(fence).unwrap();
            assert_eq!(d.state.lock().unwrap().states_of(tracked_key(&b.inner)), vec![(Sub::Whole, State::COMMON)]);
        }
        let l = log.lock().unwrap();
        assert_eq!(l.settles, settles + 2);
        assert_eq!(l.submitted.len(), submitted + 4);
        drop(l);
        // The body is submitted as recorded, not replayed one-shot.
        assert_eq!((rec.debug_submit_count(), rec.debug_replays()), (2, 0));
    }

    #[test]
    fn recorded_lists_without_resting_resources_get_no_tail() {
        let (d, log) = fake(None);
        let b = d.create_buffer(desc(256)).unwrap();
        let (x, y) = (d.create_buffer(desc(256)).unwrap(), d.create_buffer(desc(256)).unwrap());
        b.export_native().unwrap();
        let mut list = d.create_reusable_command_list().unwrap();
        list.copy(&x, &y, &CopyRegion::default()).unwrap();
        let rec = list.finish().unwrap();
        let submitted = log.lock().unwrap().submitted.len();
        Device::finish(d.submit_recorded(&rec).unwrap()).unwrap();
        assert_eq!(log.lock().unwrap().submitted.len(), submitted + 1);
    }

    #[test]
    fn other_queues_wait_for_the_settle() {
        // The settle is a write (a layout transition on Vulkan): a read of the resting resource
        // on another queue waits for it, where a read after a read would not.
        let (d, log) = fake_queues(2);
        let b = d.create_buffer(desc(256)).unwrap();
        let (x, y) = (d.create_buffer(desc(256)).unwrap(), d.create_buffer(desc(256)).unwrap());
        let mut rec = d.create_reusable_command_list().unwrap();
        rec.copy(&b, &x, &CopyRegion::default()).unwrap();
        let rec = rec.finish().unwrap();
        b.export_native().unwrap();
        let compute_read = |d: &Device| {
            let mut list = d.create_command_list_for(QueueKind::Compute).unwrap();
            list.copy(&b, &y, &CopyRegion::default()).unwrap();
            d.submit(list).unwrap()
        };
        // One-shot: the settle is in the list.
        let mut list = d.create_command_list().unwrap();
        list.copy(&b, &x, &CopyRegion::default()).unwrap();
        let _one_shot = d.submit(list).unwrap();
        let main = log.lock().unwrap().submitted.last().unwrap().value;
        let _read = compute_read(&d);
        assert_eq!(log.lock().unwrap().submitted.last().unwrap().waits, [(MAIN, main)]);
        // Recorded: the settle is in the tail.
        let _tail = d.submit_recorded(&rec).unwrap();
        let tail = log.lock().unwrap().submitted.last().unwrap().value;
        let _read = compute_read(&d);
        assert_eq!(log.lock().unwrap().submitted.last().unwrap().waits, [(MAIN, tail)]);
    }

    #[test]
    fn a_resolve_is_one_operation_between_a_copy_source_and_a_copy_destination() {
        let (d, log) = fake(None);
        let rgba = |samples| TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM).with_samples(samples);
        let (ms, dst) = (d.create_texture(rgba(4)).unwrap(), d.create_texture(rgba(1)).unwrap());
        // The fake device has 2 and 4 samples, not 8.
        assert_eq!(d.sample_counts(Format::R8G8B8A8_UNORM), [1, 2, 4]);
        assert!(matches!(d.create_texture(rgba(8)), Err(Error::Unsupported(_))));
        assert!(matches!(d.create_texture(rgba(3)), Err(Error::Value(_))));
        let mut list = d.create_command_list().unwrap();
        list.resolve(&ms, &dst).unwrap();
        // Refusals record nothing: no source to resolve, a format the backend does not resolve.
        assert!(matches!(list.resolve(&dst, &dst), Err(Error::Value(_))));
        let float = |samples| d.create_texture(TextureDesc::d2(8, 8, Format::R32_FLOAT).with_samples(samples)).unwrap();
        assert!(matches!(list.resolve(&float(4), &float(1)), Err(Error::Unsupported(_))));
        assert!(matches!(list.copy(&ms, &dst, &CopyRegion::default()), Err(Error::Value(_))));
        Device::finish(d.submit(list).unwrap()).unwrap();
        assert_eq!(log.lock().unwrap().ops.iter().filter(|o| **o == "Resolve").count(), 1);
        let state = d.state.lock().unwrap();
        assert_eq!(state.states_of(tracked_key(&ms.inner)), vec![(Sub::Whole, State::new(Access::CopySrc, Stages::TRANSFER))]);
        assert_eq!(state.states_of(tracked_key(&dst.inner)), vec![(Sub::Whole, State::new(Access::CopyDst, Stages::TRANSFER))]);
    }

    #[test]
    fn resting_textures_settle_the_subresources_a_list_used() {
        let (d, log) = fake(None);
        let t = d.create_texture(TextureDesc { slices: 4, ..TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM) }).unwrap();
        let src = d.create_buffer(desc(256)).unwrap();
        t.export_native().unwrap();
        let settled = log.lock().unwrap().settled_subs.len();
        let mut list = d.create_command_list().unwrap();
        list.copy(&src, &t, &CopyRegion { dst_slice: 2, width: 8, height: 8, depth: 1, ..Default::default() }).unwrap();
        Device::finish(d.submit(list).unwrap()).unwrap();
        // Only slice 2: the list did not touch the others, which rest in COMMON already.
        assert_eq!(log.lock().unwrap().settled_subs[settled..], [Sub::Sub(2)]);
        let key = tracked_key(&t.inner);
        let state = d.state.lock().unwrap();
        assert_eq!(state.states_of(key), vec![(Sub::Whole, State::COMMON)]);
        // The settle's write record is per subresource, over all four.
        assert_eq!(state.record_count(key), 4);
    }

    #[test]
    fn recorded_tails_run_on_the_queue_of_the_list() {
        let (d, log) = fake_queues(2);
        let b = d.create_buffer(desc(256)).unwrap();
        let x = d.create_buffer(desc(256)).unwrap();
        let mut list = d.create_reusable_command_list_for(QueueKind::Compute).unwrap();
        list.copy(&x, &b, &CopyRegion::default()).unwrap();
        let rec = list.finish().unwrap();
        b.export_native().unwrap();
        let fence = d.submit_recorded(&rec).unwrap();
        // The tail's list is of the list's kind: the fake puts a compute list on queue 1.
        let tail = {
            let l = log.lock().unwrap();
            let (body, tail) = (&l.submitted[l.submitted.len() - 2], l.submitted.last().unwrap());
            assert_eq!((body.queue, body.settles, tail.queue, tail.settles), (1, 0, 1, 1));
            tail.value
        };
        assert_eq!(fence.point(), Some((1, tail)));
        // The settle is committed on the list's queue: a read of `b` on main waits for it.
        let y = d.create_buffer(desc(256)).unwrap();
        let mut list = d.create_command_list().unwrap();
        list.copy(&b, &y, &CopyRegion::default()).unwrap();
        let _read = d.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().submitted.last().unwrap().waits, [(1, tail)]);
    }

    /// Review I-1: the hold of ruling R3 covers the body and the tail only. A transition list
    /// (on main) goes before it: under the queue lock it would take main's mutex.
    #[test]
    fn the_transition_list_goes_before_the_queue_hold() {
        let (d, log) = fake_queues(2);
        let b = d.create_buffer(desc(256)).unwrap();
        let x = d.create_buffer(desc(256)).unwrap();
        let y = d.create_buffer(desc(256)).unwrap();
        // `x` written on main: its first use on the compute queue asks for a transition.
        let mut main = d.create_command_list().unwrap();
        main.copy(&y, &x, &CopyRegion::default()).unwrap();
        d.submit(main).unwrap();
        let mut list = d.create_reusable_command_list_for(QueueKind::Compute).unwrap();
        list.copy(&x, &b, &CopyRegion::default()).unwrap();
        let rec = list.finish().unwrap();
        b.export_native().unwrap();
        log.lock().unwrap().cross = Some(CrossQueue::Transition);
        let before = log.lock().unwrap().submitted.len();
        d.submit_recorded(&rec).unwrap();
        // Copied out first: a failed assertion must not poison the log the drops below lock.
        let (s, held): (Vec<(QueueIndex, usize, Option<QueueIndex>)>, _) = {
            let l = log.lock().unwrap();
            (l.submitted[before..].iter().map(|s| (s.queue, s.settles, s.held)).collect(), l.held)
        };
        assert_eq!(d.transition_list_count(), 1);
        // The transition list on main, unheld; then the body and its tail on queue 1, held.
        assert_eq!(s.len(), 3, "{s:?}");
        assert_eq!(s[0].0, MAIN);
        assert!(s[0].1 > 0);
        assert_eq!(s[0].2, None, "{s:?}");
        assert_eq!(s[1], (1, 0, Some(1)));
        assert_eq!(s[2], (1, 1, Some(1)));
        assert_eq!(held, None);
    }

    /// The reviewer's question on I-1: a loss in the tail is observed, and its report (which on
    /// Vulkan with NV checkpoints locks every queue) made, once the queue is released.
    #[test]
    fn a_lost_tail_is_reported_after_the_queue_hold() {
        let log = Arc::new(Mutex::new(Log { queues: 1, pending: true, ..Default::default() }));
        let d = Device::wrap(Arc::new(FakeDevice::new(log.clone())), true);
        let b = d.create_buffer(desc(256)).unwrap();
        let x = d.create_buffer(desc(256)).unwrap();
        let mut list = d.create_reusable_command_list().unwrap();
        list.copy(&x, &b, &CopyRegion::default()).unwrap();
        let rec = list.finish().unwrap();
        b.export_native().unwrap();
        log.lock().unwrap().lose_on_submit = true;
        assert!(matches!(d.submit_recorded(&rec), Err(Error::DeviceLost { .. })));
        let (body, reports, held) = {
            let l = log.lock().unwrap();
            (l.submitted.last().unwrap().held, l.lost_info_held.clone(), l.held)
        };
        // The body was submitted held; the report came after.
        assert_eq!(body, Some(MAIN));
        assert!(!reports.is_empty());
        assert!(reports.iter().all(|h| h.is_none()), "{reports:?}");
        assert_eq!(held, None);
    }

    #[test]
    fn a_failed_tail_waits_for_the_body_and_returns_the_error() {
        let (d, log) = fake_queues(1);
        let b = d.create_buffer(desc(256)).unwrap();
        let x = d.create_buffer(desc(256)).unwrap();
        let mut list = d.create_reusable_command_list().unwrap();
        list.copy(&x, &b, &CopyRegion::default()).unwrap();
        let rec = list.finish().unwrap();
        b.export_native().unwrap();
        log.lock().unwrap().fail_tail = true;
        let e = d.submit_recorded(&rec).err().unwrap();
        assert_eq!(e, Error::Backend("fake tail failure".into()));
        let l = log.lock().unwrap();
        // The body was submitted, and waited for before what it uses was let go.
        let body = l.submitted.last().unwrap();
        assert_eq!(body.settles, 0);
        assert!(l.completed[MAIN] >= body.value);
        drop(l);
        assert!(!d.is_lost());
        // The recorded list stays usable, and the next submission settles again.
        log.lock().unwrap().fail_tail = false;
        let settles = log.lock().unwrap().settles;
        Device::finish(d.submit_recorded(&rec).unwrap()).unwrap();
        assert_eq!(log.lock().unwrap().settles, settles + 1);
        assert_eq!(d.state.lock().unwrap().states_of(tracked_key(&b.inner)), vec![(Sub::Whole, State::COMMON)]);
    }

    #[test]
    fn export_refuses_views_and_sparse() {
        let (d, _) = fake(None);
        let b = d.create_buffer(desc(256)).unwrap();
        let v = b.buffer_view(&BufferViewDesc { offset: 0, size: 64, ..Default::default() }).unwrap();
        assert!(matches!(v.export_native(), Err(Error::Unsupported(_))));
        let s = d.create_buffer(BufferDesc { sparse: true, ..desc(65536) }).unwrap();
        assert!(matches!(s.export_native(), Err(Error::Unsupported(_))));
        let n = b.export_native().unwrap();
        assert_eq!((n.version, n.offset, n.state), (NATIVE_VERSION, 0, NATIVE_STATE_COMMON));
    }
}
