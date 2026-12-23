//! Command lists on D3D12: one `ID3D12GraphicsCommandList` per list, the tracker's barriers as
//! resource state transitions and UAV barriers (spec §6), submitted in one ExecuteCommandLists,
//! after a prefix list holding the submit-time fix-ups when they need any barrier (often none:
//! buffers are left to implicit promotion, see below).
//!
//! Lists of the COMPUTE and COPY queues map and transition per list type (spec
//! 2026-12-02-async-queues §6.1): a COMPUTE list's shader reads are NON_PIXEL_SHADER_RESOURCE
//! and its first segment leaves every decaying resource to implicit promotion (except the
//! buffers of copies within a buffer); a COPY list maps copies to COPY_SOURCE / COPY_DEST,
//! leaves decaying resources to implicit promotion in its first segment, keeps its in-list
//! transitions, leaves persistent textures in COMMON throughout and starts a new segment at an
//! in-list hazard on one (nothing else orders two copies of it). A barrier's `before` maps by the
//! type of the list that left it (`BarrierImpl::holder`).
//!
//! Resource states:
//! - a tracked access maps to one D3D12 state whatever its stages: every shader read is
//!   `ALL_SHADER_RESOURCE` (plus `VERTEX_AND_CONSTANT_BUFFER` on buffers), and one operation's
//!   reads of several kinds (`Access::Reads`) are the union of their states. Stages that merge
//!   (in a list, in the submit-time fix-ups, in the device state) never change the D3D12 state,
//!   so the `before` of every barrier matches the state the resource is really in, and a
//!   widening needs nothing: the transition to the read state already reached every shader;
//! - buffers and simultaneous-access textures decay to COMMON when an ExecuteCommandLists
//!   completes, so each list starts with them in COMMON whatever the device state says. In the
//!   first segment (below) buffers are promoted implicitly from COMMON by their first use;
//!   simultaneous-access textures, and buffers in later segments, get a prefix transition from
//!   COMMON to the state the segment starts from;
//! - other textures (depth, sparse) keep their state from list to list: the device state the
//!   fix-ups start from is their real state;
//! - Upload (GENERIC_READ) and Readback (COPY_DEST) resources and acceleration structures
//!   (RAYTRACING_ACCELERATION_STRUCTURE) never change state; acceleration structures get UAV
//!   barriers between builds and their uses;
//! - TLAS instance buffers (a custom heap) are COMMON at the start of each segment; the segment
//!   tracks them itself around builds and transform writes (`instance_states`). The core tracks
//!   them too, for its cross-queue waits, but they are no `D3d12Resource`: its barriers on them
//!   map to nothing.
//!
//! Heap and bindless pipelines reach resources the list cannot see, which D3D12 promotes from
//! COMMON as they are used: the list is cut into segments around each such operation, each
//! segment in an ExecuteCommandLists of its own. Buffers and simultaneous-access textures are
//! COMMON when the operation starts (implicit promotion works whatever it accesses), and again
//! after it (whatever it promoted them to decays), so the barriers that follow start from a
//! known state. Each segment has its own prefix, from COMMON to the state the segment starts
//! from (in the first one, buffers excepted), and the submit-time fix-ups go in the first one.
//!
//! An operation with a declaration of what it reaches through the heap
//! (`CommandList::heap_accesses`, `CommandListImpl::set_declared`) is not cut out: the core
//! tracks its declared resources like slot bindings (their barriers, implicit promotion and
//! prefixes are those of any tracked operation), and the rest of the heap is the caller's
//! promise (spec 2026-11-28-bindless-gaps §3.1). So is a pass whose draws are all declared
//! (`RenderPassImpl::untracked` is false then).
//!
//! A render pass is `OMSetRenderTargets` and its dynamic state, set at `BeginRender` and used by
//! every draw of the pass. A segment never ends inside a pass (a new list would lose all of
//! that): a pass with a heap or bindless draw (`RenderPassImpl::untracked`, which the core
//! fences as a whole) is a segment of its own, as one such operation is outside a pass.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface};

use super::compute::{Bound, D3d12BindingVersion, D3d12Compute, RAYS_DESC_BYTES, RAYS_TABLES_BYTES};
use super::raytracing::{D3d12AccelerationStructure, PendingBlases};
use super::resource::{D3d12Resource, weak};
use super::{D3d12Fence, ListPair, ListType, Logical, get_name, set_name};
use crate::copy::ResolvedCopy;
use crate::backend::{BarrierImpl, CommandListImpl, CrossQueue, FenceImpl, GroupCmd, Op, QueueIndex, RecordedBindings, RecordedImpl, ResourceImpl};
use crate::render_pass::Load;
use crate::scratch::{ListScratch, PatchSlots};
use crate::tracker::{Access, State, Sub, subresource};
use crate::types::HeapType;
use crate::{Error, Result};

/// Per subresource of a buffer or simultaneous-access texture (which start every list in
/// COMMON), by D3D12 subresource index.
struct Decaying {
    resource: ID3D12Resource,
    buffer: bool,
    uav: bool,
    subs: u32,
    /// The state the list assumed at its start (from its first barrier on that subresource).
    first: Vec<Option<D3D12_RESOURCE_STATES>>,
    /// The state the list's barriers left the subresource in; `None` before any.
    current: Vec<Option<D3D12_RESOURCE_STATES>>,
    /// Something the tracker cannot see wrote it (fix-ups only): a UAV barrier too.
    dirty: bool,
    /// The list moves it before using it (a copy within the resource): its prefix transition
    /// cannot be left to implicit promotion.
    pinned: bool,
}

impl Decaying {
    fn new(r: &D3d12Resource) -> Self {
        let subs = r.info().subresources();
        Self {
            resource: r.resource.clone(),
            buffer: r.is_buffer(),
            uav: uav_capable(r),
            subs,
            first: vec![None; subs as usize],
            current: vec![None; subs as usize],
            dirty: false,
            pinned: false,
        }
    }

    /// An empty entry for the same resource.
    fn fresh(&self) -> Self {
        Self {
            resource: self.resource.clone(),
            buffer: self.buffer,
            uav: self.uav,
            subs: self.subs,
            first: vec![None; self.subs as usize],
            current: vec![None; self.subs as usize],
            dirty: false,
            pinned: false,
        }
    }
}

/// CPU-only RTV or DSV descriptors for the targets of a list's passes. `OMSetRenderTargets` and
/// the clears read them as they are recorded; a full heap is replaced by one twice its size.
struct TargetHeap {
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    heap: Option<ID3D12DescriptorHeap>,
    capacity: u32,
    next: u32,
    increment: usize,
}

impl TargetHeap {
    /// Created on the first pass, with `capacity` descriptors.
    fn new(kind: D3D12_DESCRIPTOR_HEAP_TYPE, capacity: u32) -> Self {
        Self { kind, heap: None, capacity, next: 0, increment: 0 }
    }

    /// A free descriptor; a replaced heap goes to `keep` (freed with the list's fence).
    fn alloc(&mut self, logical: &Logical, keep: &mut Vec<IUnknown>) -> Result<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if self.heap.is_none() || self.next == self.capacity {
            let capacity = if self.heap.is_some() { self.capacity * 2 } else { self.capacity };
            let heap: ID3D12DescriptorHeap = unsafe {
                logical.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: self.kind, NumDescriptors: capacity, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 })
            }
            .map_err(super::hr("Unable to create a render target descriptor heap"))?;
            if let Some(old) = self.heap.replace(heap) {
                keep.push(unknown(&old)?);
            }
            self.capacity = capacity;
            self.next = 0;
            self.increment = unsafe { logical.device.GetDescriptorHandleIncrementSize(self.kind) } as usize;
        }
        let start = unsafe { self.heap.as_ref().unwrap().GetCPUDescriptorHandleForHeapStart() }.ptr;
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + self.next as usize * self.increment };
        self.next += 1;
        Ok(handle)
    }
}

/// A segment of a list closed by a heap or bindless operation (see the module comment).
struct Segment {
    list: ListPair,
    decaying: HashMap<usize, Decaying>,
}

pub(crate) struct D3d12CommandList {
    logical: Arc<Logical>,
    /// The physical queue the list is for: its allocators, pools and fence values.
    queue: QueueIndex,
    /// The type of the queue's lists: the states its barriers may name.
    ty: ListType,
    /// Decaying resources the list moves with an explicit transition (in-list, or the buffer of
    /// a copy within it), by `key`: `cross_queue` answers `Differs` for them (spec §6.1).
    explicit: HashSet<usize>,
    /// The current segment; `None` once submitted.
    list: Option<ListPair>,
    /// Earlier segments, in order.
    done: Vec<Segment>,
    /// The current segment holds commands or barriers.
    content: bool,
    barriers_emitted: usize,
    /// Binding versions the list recorded, stamped with the submission's fence value.
    versions: Vec<Arc<D3d12BindingVersion>>,
    /// Buffers the recorded work reads (TLAS instances, copy temporaries): they go to the fence.
    keep: Vec<IUnknown>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingBlases>,
    /// Scratch memory of the list's acceleration structure builds.
    accel_scratch: ListScratch<ID3D12Resource>,
    /// dispatch_rays_indirect's patch slots (spec 2026-12-02 §4.1).
    patches: PatchSlots<ID3D12Resource>,
    /// Per patch chunk: the current segment left it in INDIRECT_ARGUMENT (else it is in COMMON,
    /// promoted to COPY_DEST by the next copy: every segment starts with it decayed, Q7).
    patch_indirect: Vec<bool>,
    /// The state of each TLAS instance buffer the current segment used, by the address of its
    /// `D3d12TlasInstances` (spec 2026-12-03-gpu-tlas-transforms §5.2). Absent: COMMON, as every
    /// segment starts (buffers decay between segments). A build from instances promotes it to
    /// NON_PIXEL_SHADER_RESOURCE; a transform write goes through COPY_DEST back to it.
    instance_states: HashMap<usize, D3D12_RESOURCE_STATES>,
    /// Buffers and simultaneous-access textures the current segment's barriers touched, by
    /// resource.
    decaying: HashMap<usize, Decaying>,
    /// What the current segment's list has set: operations reusing a pipeline and its binding
    /// version skip setting them again.
    bound: Bound,
    /// The D3D12 barriers of one `barriers` call (kept for its allocation).
    scratch: Vec<D3D12_RESOURCE_BARRIER>,
    /// Between `BeginRender` and `EndRender`.
    in_pass: bool,
    /// The open pass is `untracked`: its segment ends after it.
    pass_untracked: bool,
    /// The next pipeline operation has a declaration (`CommandListImpl::set_declared`): the
    /// core tracks it, so it needs no segment of its own even on a heap or bindless pipeline.
    declared: bool,
    /// The open pass changed the list's shading rate or set a shading rate image: `EndRender`
    /// puts back 1x1 and no image, for the draws outside passes.
    shading_rate_changed: bool,
    /// The open pass has a shading rate image (the combiners of its `RSSetShadingRate`).
    pass_rate_image: bool,
    /// Subresources of the open pass's targets that are not stored (discarded at `EndRender`).
    discards: Vec<(ID3D12Resource, u32)>,
    rtvs: TargetHeap,
    dsvs: TargetHeap,
    /// What `set_label` stored: each new segment's list is named with it.
    label: Option<String>,
    /// The open debug groups, outermost first: each new segment's list begins them again.
    groups: Vec<String>,
}

unsafe impl Send for D3d12CommandList {}

impl D3d12CommandList {
    pub fn new(logical: Arc<Logical>, queue: QueueIndex) -> Result<Self> {
        let list = logical.begin_list(queue)?;
        let ty = logical.list_type(queue);
        Ok(Self {
            logical,
            queue,
            ty,
            explicit: HashSet::new(),
            list: Some(list),
            done: Vec::new(),
            content: false,
            barriers_emitted: 0,
            versions: Vec::new(),
            keep: Vec::new(),
            tlas_builds: Vec::new(),
            accel_scratch: ListScratch::new(crate::scratch::cap(), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64),
            patches: PatchSlots::new(RAYS_DESC_BYTES),
            patch_indirect: Vec::new(),
            instance_states: HashMap::new(),
            decaying: HashMap::new(),
            bound: Bound::default(),
            scratch: Vec::new(),
            in_pass: false,
            pass_untracked: false,
            shading_rate_changed: false,
            pass_rate_image: false,
            declared: false,
            discards: Vec::new(),
            rtvs: TargetHeap::new(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 64),
            dsvs: TargetHeap::new(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 16),
            label: None,
            groups: Vec::new(),
        })
    }

    fn list(&self) -> Result<ID3D12GraphicsCommandList> {
        self.list.as_ref().map(|(_, l)| l.clone()).ok_or_else(|| Error::Backend("command list already submitted".into()))
    }

    fn version<'b>(&mut self, bindings: &'b RecordedBindings) -> Result<&'b D3d12BindingVersion> {
        let v = (**bindings).downcast_ref::<D3d12BindingVersion>().ok_or_else(|| Error::Value("Expected d3d12 bindings".into()))?;
        // One stamp per version is enough; the version is kept (an `Arc` taken) only when new,
        // not on every operation repeating it.
        if !self.versions.last().is_some_and(|last| std::ptr::eq(Arc::as_ptr(last), v)) {
            self.versions.push(bindings.clone().downcast::<D3d12BindingVersion>().map_err(|_| Error::Value("Expected d3d12 bindings".into()))?);
        }
        Ok(v)
    }

    /// The GPU address of a scratch region for a build of `size` bytes; a UAV barrier first when
    /// the region was used earlier in the list (past the scratch cap).
    fn scratch_region(&mut self, size: u64) -> Result<u64> {
        let (logical, queue) = (self.logical.clone(), self.queue);
        let (chunk, offset, barrier) = self.accel_scratch.region(size, |n| logical.take_scratch(queue, n))?;
        let address = unsafe { chunk.GetGPUVirtualAddress() } + offset;
        if barrier {
            let list = self.list()?;
            let mut out = Vec::new();
            push_unique_global_uav(&mut out);
            self.emit(&list, &out);
        }
        Ok(address)
    }

    /// The next patch slot: its chunk's index, the chunk and the byte offset.
    fn patch_slot(&mut self) -> Result<(usize, ID3D12Resource, u64)> {
        let (logical, queue) = (self.logical.clone(), self.queue);
        let (i, chunk, offset) = self.patches.next(|n| logical.take_patch(queue, n))?;
        let chunk = chunk.clone();
        if self.patch_indirect.len() <= i {
            self.patch_indirect.resize(i + 1, false);
        }
        Ok((i, chunk, offset))
    }

    fn emit(&mut self, list: &ID3D12GraphicsCommandList, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if !barriers.is_empty() {
            unsafe { list.ResourceBarrier(barriers) };
            self.barriers_emitted += barriers.len();
            self.content = true;
        }
    }

    /// A copy within buffer `r` transitions it from COPY_DEST, the state of its `CopyWithin`
    /// use. A buffer the current segment has not moved yet is COMMON (after a heap or bindless
    /// operation the first segment's fix-ups have decayed): it starts the segment in COPY_DEST,
    /// which the segment's prefix sets.
    fn assume_copy_dest(&mut self, r: &D3d12Resource) {
        if let Class::Decaying(_) = class(r) {
            let d = self.decaying.entry(key(r)).or_insert_with(|| Decaying::new(r));
            d.pinned = true;
            for (first, current) in d.first.iter_mut().zip(d.current.iter_mut()) {
                if current.is_none() {
                    *first = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                    *current = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                }
            }
        }
    }

    /// Close the current segment and start another.
    fn split(&mut self) -> Result<()> {
        let next = self.logical.begin_list(self.queue)?;
        if let Some(label) = &self.label {
            set_name(&next.1, label);
        }
        // Groups don't span lists (Q7): the closing segment ends the open ones, the next begins
        // them again. A segment never ends inside a pass.
        let closing = self.list()?;
        carry_groups(&self.groups, || unsafe { closing.EndEvent() }, |name| begin_event(&next.1, name));
        let list = self.list.replace(next).ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        self.done.push(Segment { list, decaying: std::mem::take(&mut self.decaying) });
        self.content = false;
        // Buffers decay to COMMON between segments: so do the patch chunks. This holds because
        // each segment is its own ExecuteCommandLists (see `submit_segments`).
        self.patch_indirect.iter_mut().for_each(|s| *s = false);
        // And the TLAS instance buffers. Validation can't check this: the debug layer and
        // GPU-based validation take a buffer's first "before" state in a list on trust (spec
        // 2026-12-03-gpu-tlas-transforms §5.2); it rests on the decay rules, as the line above.
        self.instance_states.clear();
        // A new list starts with nothing set.
        self.bound = Bound::default();
        Ok(())
    }

    /// Close the list's segments for a recorded list (spec 2026-12-02-reusable-command-lists
    /// §5.2), with what they use: the list keeps nothing (its `Drop` gives back nothing more).
    fn into_copy(&mut self) -> Result<NativeCopy> {
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        let mut segments = std::mem::take(&mut self.done);
        if !self.content && !segments.is_empty() && self.decaying.is_empty() {
            // Nothing after the last heap or bindless operation.
            self.logical.release_list(self.queue, list);
        } else {
            segments.push(Segment { list, decaying: std::mem::take(&mut self.decaying) });
        }
        // Closed once: a closed list executes again as long as its allocator is not reset.
        let mut closed = Ok(());
        for segment in &segments {
            closed = closed.and(unsafe { segment.list.1.Close() });
        }
        if let Err(e) = closed {
            for segment in segments {
                self.logical.release_after(self.queue, segment.list, 0);
            }
            return Err(super::hr("unable to close Command List")(e));
        }
        Ok(NativeCopy {
            queue: self.queue,
            segments,
            versions: std::mem::take(&mut self.versions),
            keep: std::mem::take(&mut self.keep),
            tlas_builds: std::mem::take(&mut self.tlas_builds),
            accel_scratch: std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)),
            patches: std::mem::replace(&mut self.patches, PatchSlots::new(RAYS_DESC_BYTES)),
            last: AtomicU64::new(0),
            ty: self.ty,
            explicit: std::mem::take(&mut self.explicit),
        })
    }

    /// Before a pipeline operation: its binding version, whether it reaches untracked resources
    /// (then it starts a segment: one before it, if any, ends; the first segment always ends, so
    /// that the submit-time fix-ups run before it), and the list to record into. Inside a pass
    /// the pass is the segment: nothing splits (see `BeginRender`). A declared operation
    /// (`set_declared`) is tracked like any other: it stays in the current segment.
    /// `begin_op` without the list: a draw borrows it (no reference counted per draw).
    fn begin_draw<'b>(&mut self, p: &dyn Any, bindings: &'b RecordedBindings) -> Result<(&'b D3d12BindingVersion, bool)> {
        let v = self.version(bindings)?;
        let untracked = !self.in_pass && !self.declared && compute(p)?.reaches_untracked(v);
        if untracked {
            self.start_segment()?;
        }
        Ok((v, untracked))
    }

    fn begin_op<'b>(&mut self, p: &dyn Any, bindings: &'b RecordedBindings) -> Result<(&'b D3d12BindingVersion, bool, ID3D12GraphicsCommandList)> {
        let v = self.version(bindings)?;
        let untracked = !self.in_pass && !self.declared && compute(p)?.reaches_untracked(&v);
        if untracked {
            self.start_segment()?;
        }
        Ok((v, untracked, self.list()?))
    }

    /// Before an untracked operation or pass: end the current segment if it has content, and
    /// always the first one (the submit-time fix-ups run before it).
    fn start_segment(&mut self) -> Result<()> {
        if self.content || self.done.is_empty() {
            self.split()?;
        }
        Ok(())
    }

    /// Open a pass (`Op::BeginRender`): its targets' views, the loads, the dynamic state.
    ///
    /// An untracked pass starts an empty segment, after the one holding the pass's barriers:
    /// its colour targets (simultaneous-access) decayed to COMMON in between. They move to
    /// RENDER_TARGET explicitly here, before the clears, discards and draws (implicit promotion
    /// covers clears and draws, not obviously `DiscardResource`), and decay again when the
    /// segment ends at `EndRender`, which the tracker expects (everything is unknown after an
    /// untracked pass). The depth target keeps its state across segments (not simultaneous).
    fn begin_render(&mut self, pass: &crate::backend::RenderPassImpl<'_>) -> Result<()> {
        if pass.untracked {
            self.start_segment()?;
            let list = self.list()?;
            let mut out = Vec::new();
            for c in pass.color {
                if let Class::Decaying(r) = class(c.view.as_ref()) {
                    // Pass targets are single 2D subresources: one mip of one slice (slice 0 of
                    // a baked array target of a one-shot draw).
                    for sub in target_subresources(c.view, pass.views, 0) {
                        out.push(transition(&r.resource, sub, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    }
                }
            }
            self.emit(&list, &out);
        }
        let list = self.list()?;
        let device = self.logical.device.clone();
        let mut rtvs = Vec::with_capacity(pass.color.len());
        for c in pass.color {
            let r = resource(c.view.as_ref())?;
            let subs = target_subresources(c.view, pass.views, 0);
            let handle = self.rtvs.alloc(&self.logical, &mut self.keep)?;
            // The view's mip and first slice (slice 0 of a baked array target of a one-shot
            // draw), in the view's format: the subresource the barriers name.
            // A multiview pass draws into every slice of the view: slice `i` is view `i`.
            let desc = r.texture_rtv_desc(pass.views <= 1).ok_or_else(|| Error::Value("render targets are textures".into()))?;
            unsafe { device.CreateRenderTargetView(&r.resource, Some(&desc), handle) };
            rtvs.push(handle);
            match c.load {
                Load::Load => {}
                Load::Clear(color) => unsafe { list.ClearRenderTargetView(handle, &color, None) },
                Load::DontCare => subs.iter().for_each(|sub| discard(&list, &r.resource, *sub)),
            }
            if !c.store {
                self.discards.extend(subs.iter().map(|sub| (r.resource.clone(), *sub)));
            }
        }
        let mut dsv = None;
        if let Some(d) = &pass.depth {
            let r = resource(d.view.as_ref())?;
            let subs = target_subresources(d.view, pass.views, 0);
            let handle = self.dsvs.alloc(&self.logical, &mut self.keep)?;
            let desc = r.texture_dsv_desc(pass.views <= 1).ok_or_else(|| Error::Value("depth targets are depth textures".into()))?;
            unsafe { device.CreateDepthStencilView(&r.resource, Some(&desc), handle) };
            dsv = Some(handle);
            // The stencil plane (plane 1) of a depth-stencil target, discarded on its own.
            let stencil_subs = if r.texture_format().is_some_and(|f| f.has_stencil()) { target_subresources(d.view, pass.views, 1) } else { Vec::new() };
            let (mut flags, mut depth, mut stencil) = (D3D12_CLEAR_FLAGS(0), 0.0, 0);
            match d.load {
                Load::Load => {}
                Load::Clear(v) => (flags, depth) = (flags | D3D12_CLEAR_FLAG_DEPTH, v),
                Load::DontCare => subs.iter().for_each(|sub| discard(&list, &r.resource, *sub)),
            }
            match d.stencil {
                Load::Clear(v) => (flags, stencil) = (flags | D3D12_CLEAR_FLAG_STENCIL, v),
                Load::DontCare => stencil_subs.iter().for_each(|s| discard(&list, &r.resource, *s)),
                Load::Load => {}
            }
            if flags.0 != 0 {
                unsafe { list.ClearDepthStencilView(handle, flags, depth, stencil, None) };
            }
            // The stencil is always stored: a DontCare one was discarded at the start already
            // and nothing writes it (StencilEnable is FALSE), so it goes with the depth.
            if !d.store {
                self.discards.extend(subs.iter().map(|sub| (r.resource.clone(), *sub)));
                if d.stencil == Load::DontCare {
                    self.discards.extend(stencil_subs.iter().map(|s| (r.resource.clone(), *s)));
                }
            }
        }
        unsafe {
            list.OMSetRenderTargets(rtvs.len() as u32, if rtvs.is_empty() { None } else { Some(rtvs.as_ptr()) }, false, dsv.as_ref().map(|h| h as *const _));
            list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: pass.width as f32, Height: pass.height as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
            list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: pass.width as i32, bottom: pass.height as i32 }]);
            list.OMSetBlendFactor(Some(&[0.0; 4]));
            if self.logical.depth_bounds {
                if let Ok(list1) = list.cast::<ID3D12GraphicsCommandList1>() {
                    list1.OMSetDepthBounds(0.0, 1.0);
                }
            }
        }
        self.pass_rate_image = false;
        if let Some(image) = pass.shading_rate {
            let image = resource(image.as_ref())?;
            let list5 = list5(&list)?;
            // The image's rate replaces the draw's (1x1 here); per-primitive rates are ignored.
            let combiners = [D3D12_SHADING_RATE_COMBINER_PASSTHROUGH, D3D12_SHADING_RATE_COMBINER_OVERRIDE];
            unsafe {
                list5.RSSetShadingRate(D3D12_SHADING_RATE_1X1, Some(combiners.as_ptr()));
                list5.RSSetShadingRateImage(&image.resource);
            }
            self.shading_rate_changed = true;
            self.pass_rate_image = true;
        }
        self.in_pass = true;
        self.pass_untracked = pass.untracked;
        Ok(())
    }

    /// `Op::SetShadingRate`: the rate of the following draws, with no image and no
    /// per-primitive rate (tier 1 takes no combiners at all).
    fn set_shading_rate(&mut self, rate: crate::ShadingRate) -> Result<()> {
        let list5 = list5(&self.list()?)?;
        let tier2 = self.logical.shading_rates.is_some_and(|l| l.image);
        let combiners = [D3D12_SHADING_RATE_COMBINER_PASSTHROUGH; 2];
        unsafe { list5.RSSetShadingRate(shading_rate(rate), tier2.then_some(combiners.as_ptr())) };
        self.shading_rate_changed = true;
        Ok(())
    }

    /// `EndRender`: what follows the pass is shaded at 1x1 again.
    fn reset_shading_rate(&mut self) -> Result<()> {
        if !std::mem::take(&mut self.shading_rate_changed) {
            return Ok(());
        }
        let list5 = list5(&self.list()?)?;
        let tier2 = self.logical.shading_rates.is_some_and(|l| l.image);
        let combiners = [D3D12_SHADING_RATE_COMBINER_PASSTHROUGH; 2];
        unsafe {
            list5.RSSetShadingRate(D3D12_SHADING_RATE_1X1, tier2.then_some(combiners.as_ptr()));
            if std::mem::take(&mut self.pass_rate_image) {
                list5.RSSetShadingRateImage(None::<&ID3D12Resource>);
            }
        }
        Ok(())
    }

    /// The prefix of a segment: from COMMON to the state each mip of `decaying` starts from in
    /// it (`targets`: the fix-ups' states, first segment only), with UAV barriers on the dirty.
    ///
    /// `promote` (the first segment): buffers are left in COMMON for implicit promotion, which
    /// takes a buffer from COMMON to any single state on its first access. The first segment
    /// holds no heap or bindless operation, so every barrier its list records on a buffer comes
    /// after a use that promoted it, except the copies within a buffer (`pinned`). A buffer the
    /// segment does not use decays at its end anyway. A one-shot call then needs no prefix list.
    ///
    /// An accepted deviation: the `before` of the first barrier the list records on such a
    /// buffer is the state the tracker's access maps to, not exactly the one D3D12 promoted it
    /// to. A compute read maps to ALL_SHADER_RESOURCE | VERTEX_AND_CONSTANT_BUFFER but promotes
    /// to NON_PIXEL_SHADER_RESOURCE only, and a use that never reaches the buffer on the GPU (no
    /// groups, an unreferenced descriptor, a branch, an indirect count of 0) leaves it in
    /// COMMON. Buffers have no layout and their caches are clean after the decay, so neither is
    /// a hazard; the debug layer and GPU-based validation accept both. Only buffers rely on
    /// this, never textures.
    ///
    /// On COMPUTE and COPY lists the first segment leaves every decaying resource to implicit
    /// promotion, simultaneous-access textures too (spec 2026-12-02-async-queues §6.1): an
    /// explicit transition there would make another queue's concurrent read of the resource
    /// ERROR 1047. COMPUTE lists keep the buffers of copies within a buffer (`pinned`). Later
    /// segments start with everything decayed and transition from COMMON on every list type.
    fn prefix(mut targets: HashMap<usize, Decaying>, decaying: &HashMap<usize, Decaying>, segment: usize, ty: ListType, prefix: &mut Vec<D3D12_RESOURCE_BARRIER>) {
        for (k, d) in decaying {
            let t = targets.entry(*k).or_insert_with(|| d.fresh());
            t.pinned |= d.pinned;
            for (target, first) in t.first.iter_mut().zip(&d.first) {
                if target.is_none() {
                    *target = *first;
                }
            }
        }
        for d in targets.values() {
            let uniform = d.first.iter().all(|s| *s == d.first[0]);
            let implicit = segment == 0
                && match ty {
                    ListType::Direct => d.buffer && !d.pinned,
                    ListType::Compute => !d.pinned,
                    ListType::Copy => true,
                };
            match d.first[0] {
                _ if implicit => {}
                Some(s) if uniform => transitions(prefix, &d.resource, Sub::Whole, D3D12_RESOURCE_STATE_COMMON, s),
                _ => {
                    for (i, s) in d.first.iter().enumerate() {
                        if let Some(s) = s {
                            transitions(prefix, &d.resource, Sub::Sub(i as u32), D3D12_RESOURCE_STATE_COMMON, *s);
                        }
                    }
                }
            }
            if d.dirty {
                prefix.push(uav_barrier(Some(&d.resource)));
            }
        }
    }

    /// The D3D12 barriers of one tracker barrier recorded in the list.
    fn translate(&mut self, b: &BarrierImpl<'_>, out: &mut Vec<D3D12_RESOURCE_BARRIER>) {
        let uav = orders_uav(b);
        match class(b.resource) {
            Class::Fixed | Class::Accel | Class::Persistent(_) => translate_kept(b, out, &self.logical, self.ty),
            Class::Decaying(r) => {
                let moved = out.len();
                let d = self.decaying.entry(key(b.resource)).or_insert_with(|| Decaying::new(r));
                let tracked = state(b.before, d.buffer, self.ty);
                let after = state(b.after, d.buffer, self.ty);
                // A subresource the list has not moved yet starts the list in `tracked`.
                let before_of = |d: &Decaying, i: u32| d.current[i as usize].unwrap_or(tracked);
                let (lo, hi) = match b.sub {
                    Sub::Whole => (0, d.subs),
                    Sub::Sub(i) => (i, i + 1),
                };
                let first = before_of(d, lo);
                if matches!(b.sub, Sub::Whole) && (lo..hi).all(|i| before_of(d, i) == first) {
                    if first != after {
                        transitions(out, &d.resource, Sub::Whole, first, after);
                    }
                } else {
                    for i in lo..hi {
                        let before = before_of(d, i);
                        if before != after {
                            transitions(out, &d.resource, Sub::Sub(i), before, after);
                        }
                    }
                }
                for i in lo as usize..hi as usize {
                    if d.current[i].is_none() {
                        // The list's first barrier on this subresource.
                        d.first[i] = Some(tracked);
                    }
                    d.current[i] = Some(after);
                }
                if uav && d.uav {
                    out.push(uav_barrier(Some(&d.resource)));
                }
                if out[moved..].iter().any(|b| b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
                    self.explicit.insert(key(b.resource));
                }
            }
        }
    }

    /// Whether the list moves decaying `r` with an explicit transition (spec
    /// 2026-12-02-async-queues §6.1): an in-list transition, the buffer of a copy within it, a
    /// prefix of a later segment, and on DIRECT lists every simultaneous-access texture (their
    /// prefix from COMMON).
    fn records_explicit(&self, r: &D3d12Resource) -> bool {
        let k = key(r);
        if self.ty == ListType::Direct && !r.is_buffer() || self.explicit.contains(&k) {
            return true;
        }
        let later = self.done.iter().skip(1).map(|s| &s.decaying).chain((!self.done.is_empty()).then_some(&self.decaying));
        later.into_iter().any(|d| d.contains_key(&k))
    }
}

/// `DeviceImpl::cross_queue` on D3D12 (spec 2026-12-02-async-queues §4.3, §6.1): a first use
/// on a `to` list of `resource`, which a `from` list left in `before`.
pub(crate) fn cross_queue(list: Option<&dyn Any>, resource: &dyn ResourceImpl, before: State, from: ListType, after: State, to: ListType) -> CrossQueue {
    match class(resource) {
        Class::Fixed | Class::Accel => CrossQueue::Same,
        Class::Persistent(_) => {
            let b = state(before, false, from);
            let nameable = match to {
                // COPY lists leave persistent textures in COMMON (ERROR 1334 otherwise).
                ListType::Copy => b == D3D12_RESOURCE_STATE_COMMON,
                ListType::Compute => b.0 & !COMPUTE_STATES.0 == 0,
                ListType::Direct => true,
            };
            if !nameable {
                CrossQueue::Transition
            } else if b != state(after, false, to) {
                CrossQueue::Differs
            } else {
                CrossQueue::Same
            }
        }
        // Decaying resources are COMMON at every ExecuteCommandLists boundary: only the receiving
        // list's own explicit transitions can clash with another queue's reads (ERROR 1047).
        // A recorded list's body answers for its native copies, which record the same log.
        Class::Decaying(r) => {
            let explicit = match list {
                Some(a) => match (a.downcast_ref::<D3d12CommandList>(), a.downcast_ref::<D3d12Recorded>()) {
                    (Some(l), _) => l.records_explicit(r),
                    (_, Some(b)) => b.records_explicit(r),
                    _ => true,
                },
                None => true,
            };
            if explicit { CrossQueue::Differs } else { CrossQueue::Same }
        }
    }
}

/// The states a COMPUTE list's barriers may name.
const COMPUTE_STATES: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
        | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
        | D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | D3D12_RESOURCE_STATE_COPY_DEST.0
        | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0,
);

/// PIX-readable event text: metadata 0 is a plain UTF-16 string (WINPIX_EVENT_UNICODE_VERSION).
/// An interior NUL becomes a space, as on Vulkan.
fn wide(name: &str) -> Vec<u16> {
    name.encode_utf16().map(|c| if c == 0 { u16::from(b' ') } else { c }).chain([0]).collect()
}

/// Carry the open `groups` (outermost first) across a segment boundary: `end` once per group on
/// the closing list, then `begin` for each on the new one, outermost first.
fn carry_groups(groups: &[String], mut end: impl FnMut(), mut begin: impl FnMut(&str)) {
    for _ in groups {
        end();
    }
    for name in groups {
        begin(name);
    }
}

fn begin_event(list: &ID3D12GraphicsCommandList, name: &str) {
    let w = wide(name);
    unsafe { list.BeginEvent(0, Some(w.as_ptr() as *const std::ffi::c_void), (w.len() * 2) as u32) };
}

/// A tracker barrier also orders UAV accesses.
fn orders_uav(b: &BarrierImpl<'_>) -> bool {
    b.before.dirty || (b.before.access == Access::Storage && b.after.access == Access::Storage)
}

/// The D3D12 barriers of a tracker barrier on a resource that does not decay to COMMON (Upload,
/// Readback, acceleration structures, depth and sparse textures): the same in a list and in a
/// submission's prefix. Decaying resources are the list's business (`translate`, `prefix`). On a
/// list of type `ty`; `before` maps by the type of the list that left it.
fn translate_kept(b: &BarrierImpl<'_>, out: &mut Vec<D3D12_RESOURCE_BARRIER>, logical: &Logical, ty: ListType) {
    match class(b.resource) {
        Class::Fixed | Class::Decaying(_) => {}
        Class::Accel => {
            if b.hazard() {
                push_unique_global_uav(out);
            }
        }
        // A COPY list leaves persistent textures in COMMON (spec 2026-12-02-async-queues §6.1).
        Class::Persistent(_) if ty == ListType::Copy => {}
        Class::Persistent(r) => {
            let (before, after) = (state(b.before, r.is_buffer(), logical.list_type(b.holder)), state(b.after, r.is_buffer(), ty));
            if before != after {
                transitions(out, &r.resource, b.sub, before, after);
            }
            if orders_uav(b) && uav_capable(r) {
                out.push(uav_barrier(Some(&r.resource)));
            }
        }
    }
}

/// The prefix of each segment of a submission, from the segments' `decaying` maps: the first
/// also gets the fix-ups and the full barrier. Decaying resources are COMMON when a submission
/// starts; the state the list starts from (the fix-up's `after`, or the `before` of the list's
/// first barrier) is reached by implicit promotion for buffers and by a prefix transition for
/// simultaneous-access textures (see `prefix`). The fix-up's `before` (the device state) is what
/// the last list left, which decayed since.
fn segment_prefixes<'a>(fixups: &[BarrierImpl<'_>], full: bool, decaying: impl Iterator<Item = &'a HashMap<usize, Decaying>>, logical: &Logical, ty: ListType) -> Vec<Vec<D3D12_RESOURCE_BARRIER>> {
    let mut first = Vec::new();
    if full {
        push_unique_global_uav(&mut first);
    }
    let mut targets: HashMap<usize, Decaying> = HashMap::new();
    for b in fixups {
        match class(b.resource) {
            Class::Decaying(r) => {
                let d = targets.entry(key(b.resource)).or_insert_with(|| Decaying::new(r));
                let after = state(b.after, d.buffer, ty);
                match b.sub {
                    Sub::Whole => d.first.iter_mut().for_each(|s| *s = Some(after)),
                    Sub::Sub(i) => d.first[i as usize] = Some(after),
                }
                d.dirty |= b.before.dirty && d.uav;
            }
            _ => translate_kept(b, &mut first, logical, ty),
        }
    }
    let mut targets = Some(targets);
    decaying
        .enumerate()
        .map(|(i, d)| {
            let mut prefix = if i == 0 { std::mem::take(&mut first) } else { Vec::new() };
            D3d12CommandList::prefix(targets.take().unwrap_or_default(), d, i, ty, &mut prefix);
            prefix
        })
        .collect()
}

impl Drop for D3d12CommandList {
    fn drop(&mut self) {
        // Dropped unsubmitted: nothing ran, the lists and the scratch go back to the pools (a
        // submitted list gave its scratch back in `submit`).
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        self.logical.give_back_scratch(self.queue, chunks, 0);
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(RAYS_DESC_BYTES)).into_chunks();
        self.logical.give_back_patches(self.queue, patches, 0);
        if let Some(list) = self.list.take() {
            // Groups left open (the core refused the submit): closed before the list is reused.
            for _ in &self.groups {
                unsafe { list.1.EndEvent() };
            }
            self.logical.release_list(self.queue, list);
        }
        for segment in self.done.drain(..) {
            self.logical.release_list(self.queue, segment.list);
        }
    }
}

/// One native copy of a recorded list (spec 2026-12-02-reusable-command-lists §5.2): its closed
/// segments, executed again by each submission that picks the copy, and what they use. Its
/// pairs, scratch and patch chunks never go back to the pools while it lives: they are given
/// back on drop with the value of its last execution, as its kept buffers are.
struct NativeCopy {
    /// The physical queue it executes on (the list's): `last` is that queue's fence value.
    queue: QueueIndex,
    segments: Vec<Segment>,
    /// Binding versions, stamped with each execution's value. Both copies record from the same
    /// snapshots, so they hold the same versions.
    versions: Vec<Arc<D3d12BindingVersion>>,
    /// TLAS instance uploads, copy temporaries and replaced target heaps.
    keep: Vec<IUnknown>,
    /// Applied again at each execution: the TLASes reference these BLASes.
    tlas_builds: Vec<PendingBlases>,
    accel_scratch: ListScratch<ID3D12Resource>,
    /// dispatch_rays_indirect's patch chunks: each execution copies into them again.
    patches: PatchSlots<ID3D12Resource>,
    /// The fence value of the copy's last execution (0: never executed).
    last: AtomicU64,
    /// The list type of `queue`.
    ty: ListType,
    /// `D3d12CommandList::explicit` of the list the copy was closed from.
    explicit: HashSet<usize>,
}

impl NativeCopy {
    /// `D3d12CommandList::records_explicit` of the list the copy was closed from: its segments
    /// are that list's `done` and its last one.
    fn records_explicit(&self, r: &D3d12Resource) -> bool {
        let k = key(r);
        self.ty == ListType::Direct && !r.is_buffer() || self.explicit.contains(&k) || self.segments.iter().skip(1).any(|s| s.decaying.contains_key(&k))
    }
}

/// A finished reusable list on D3D12: two native copies taking turns, since D3D12 refuses to
/// execute a list again while an earlier execution of it runs (spec §5.2, Errata).
pub(crate) struct D3d12Recorded {
    logical: Arc<Logical>,
    copies: Vec<NativeCopy>,
    /// The list's label at `finish`: the prefix lists are named after it.
    label: Option<String>,
}

// COM objects are free threaded; the copies change only through `last` (atomic), and their
// executions are serialized by the core's device state lock.
unsafe impl Send for D3d12Recorded {}
unsafe impl Sync for D3d12Recorded {}

impl D3d12Recorded {
    /// The copy the next execution takes: the older one (both run on the list's queue, so it
    /// completes first, and it is free whenever either is).
    fn older(&self) -> Result<&NativeCopy> {
        self.copies.iter().min_by_key(|c| c.last.load(Ordering::Acquire)).ok_or_else(|| Error::Backend("a recorded list without native copies".into()))
    }

    /// Whether an execution moves decaying `r` with an explicit transition (`cross_queue`).
    fn records_explicit(&self, r: &D3d12Resource) -> bool {
        self.copies.iter().any(|c| c.records_explicit(r))
    }
}

impl RecordedImpl for D3d12Recorded {
    fn ready(&self) -> bool {
        self.copies.iter().any(|c| c.last.load(Ordering::Acquire) <= self.logical.completed(c.queue))
    }

    fn wait_ready(&self) -> Result<()> {
        let copy = self.older()?;
        self.logical.wait_for(copy.queue, copy.last.load(Ordering::Acquire))
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn submit(&self, fixups: &[BarrierImpl<'_>], full: bool, waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        // The copy whose last execution completed, the older one if both did.
        let copy = self.older()?;
        let last = copy.last.load(Ordering::Acquire);
        if !self.logical.value_done(copy.queue, last) {
            // The core checks `ready` under the device state lock, which every execution holds,
            // and waits for a busy copy before taking it (spec 2026-12-02-async-queues §4.9).
            return Err(Error::Backend("a recorded list executed while both its native copies are busy".into()));
        }
        let prefixes = segment_prefixes(fixups, full, copy.segments.iter().map(|s| &s.decaying), &self.logical, self.logical.list_type(copy.queue));
        let segments = prefixes.into_iter().zip(copy.segments.iter().map(|s| s.list.1.clone())).collect();
        let mut executed = 0;
        let submitted = self.logical.execute_kept(copy.queue, segments, self.label.as_deref(), waits, &mut executed);
        // Stamped even if the signal failed after executing: the GPU may read them.
        if executed != 0 {
            for v in &copy.versions {
                v.used_until(copy.queue, executed);
            }
            copy.last.store(executed, Ordering::Release);
        }
        let value = submitted?;
        // Under the core's device state lock, in submission order (see `D3d12CommandList::submit`).
        for b in &copy.tlas_builds {
            b.clone().apply();
        }
        Ok(Arc::new(D3d12Fence { logical: self.logical.clone(), queue: copy.queue, value, keep: Vec::new() }))
    }
}

impl Drop for D3d12Recorded {
    fn drop(&mut self) {
        for copy in self.copies.drain(..) {
            let (queue, last) = (copy.queue, copy.last.into_inner());
            for segment in copy.segments {
                self.logical.release_after(queue, segment.list, last);
            }
            self.logical.give_back_scratch(queue, copy.accel_scratch.into_chunks(), last);
            self.logical.give_back_patches(queue, copy.patches.into_chunks(), last);
            self.logical.defer(crate::stamps::single(queue, last), copy.keep);
        }
    }
}

enum Class<'a> {
    /// Upload and Readback resources: their state never changes.
    Fixed,
    /// Acceleration structures: UAV barriers only.
    Accel,
    /// Buffers and simultaneous-access textures: COMMON at the start of every list.
    Decaying(&'a D3d12Resource),
    /// Depth and sparse textures: their state persists across lists.
    Persistent(&'a D3d12Resource),
}

fn class(r: &dyn ResourceImpl) -> Class<'_> {
    if r.as_any().downcast_ref::<D3d12AccelerationStructure>().is_some() {
        return Class::Accel;
    }
    match r.as_any().downcast_ref::<D3d12Resource>() {
        Some(d) if d.info().heap_type != HeapType::Default => Class::Fixed,
        Some(d) if d.is_buffer() || !d.explicit_states => Class::Decaying(d),
        Some(d) => Class::Persistent(d),
        None => Class::Fixed,
    }
}

fn key(r: &dyn ResourceImpl) -> usize {
    r as *const dyn ResourceImpl as *const () as usize
}

/// The key of a TLAS instance buffer in `instance_states`.
fn instances_key(i: &super::raytracing::D3d12TlasInstances) -> usize {
    i as *const _ as usize
}

/// Resources created with ALLOW_UNORDERED_ACCESS (UAV barriers apply to them).
fn uav_capable(r: &D3d12Resource) -> bool {
    r.uav
}

/// The D3D12 state of a tracked access on a list of type `ty` (stages do not matter, see the
/// module comment).
fn state(s: State, buffer: bool, ty: ListType) -> D3D12_RESOURCE_STATES {
    // Reads of several kinds: all their read states at once (legal together).
    s.access.kinds().fold(D3D12_RESOURCE_STATES(0), |all, a| all | single_state(a, buffer, ty))
}

fn single_state(access: Access, buffer: bool, ty: ListType) -> D3D12_RESOURCE_STATES {
    match (access, ty) {
        // COMPUTE lists cannot name PIXEL_SHADER_RESOURCE (ERROR 537, spec §6.1).
        (Access::ShaderRead | Access::Constant | Access::AccelRead, ListType::Compute) if buffer => D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        (Access::ShaderRead | Access::Constant | Access::AccelRead, ListType::Compute) => D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        // COPY lists name COMMON, COPY_SOURCE and COPY_DEST only.
        (Access::CopySrc, ListType::Copy) => D3D12_RESOURCE_STATE_COPY_SOURCE,
        (Access::CopyDst | Access::CopyWithin, ListType::Copy) => D3D12_RESOURCE_STATE_COPY_DEST,
        (_, ListType::Copy) => D3D12_RESOURCE_STATE_COMMON,
        _ => single_direct(access, buffer),
    }
}

fn single_direct(access: Access, buffer: bool) -> D3D12_RESOURCE_STATES {
    match access {
        Access::ShaderRead | Access::Constant | Access::AccelRead if buffer => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        Access::ShaderRead | Access::Constant | Access::AccelRead => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        Access::Storage | Access::AccelWrite => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        Access::Indirect => D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        Access::Index => D3D12_RESOURCE_STATE_INDEX_BUFFER,
        Access::Vertex => D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        Access::ShadingRate => D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE,
        Access::CopySrc => D3D12_RESOURCE_STATE_COPY_SOURCE,
        Access::CopyDst => D3D12_RESOURCE_STATE_COPY_DEST,
        // The copy moves its source to COPY_SOURCE around itself (see `record`).
        Access::CopyWithin => D3D12_RESOURCE_STATE_COPY_DEST,
        Access::ColorTarget => D3D12_RESOURCE_STATE_RENDER_TARGET,
        Access::DepthTarget => D3D12_RESOURCE_STATE_DEPTH_WRITE,
        Access::Common => D3D12_RESOURCE_STATE_COMMON,
        Access::Reads(_) => unreachable!("split into kinds by `state`"),
    }
}

/// Variable rate shading exists only on devices whose command lists are ID3D12GraphicsCommandList5.
fn list5(list: &ID3D12GraphicsCommandList) -> Result<ID3D12GraphicsCommandList5> {
    list.cast().map_err(|_| Error::Unsupported("variable rate shading (ID3D12GraphicsCommandList5)".into()))
}

fn shading_rate(rate: crate::ShadingRate) -> D3D12_SHADING_RATE {
    // D3D12_SHADING_RATE is log2(width) << 2 | log2(height): the image's bytes as well.
    D3D12_SHADING_RATE(rate.image_value() as i32)
}

fn transition(resource: &ID3D12Resource, subresource: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: weak(resource), Subresource: subresource, StateBefore: before, StateAfter: after }),
        },
    }
}

/// The transition of `sub`: every subresource, or one.
fn transitions(out: &mut Vec<D3D12_RESOURCE_BARRIER>, resource: &ID3D12Resource, sub: Sub, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    match sub {
        Sub::Whole => out.push(transition(resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after)),
        // The tracker's index is D3D12's subresource index.
        Sub::Sub(i) => out.push(transition(resource, i, before, after)),
    }
}

/// The subresources of `plane` (0, or 1: the stencil of a depth-stencil target) a pass of
/// `views` views draws into: one per view from the target's first slice, as
/// the barriers name them.
fn target_subresources(view: &Arc<dyn ResourceImpl>, views: u32, plane: u32) -> Vec<u32> {
    let (mip, first, mips, slices) = match view.view_of() {
        Some((parent, v)) => (v.mips.start, v.slices.start, parent.info().mips(), parent.info().slices()),
        None => (0, 0, view.info().mips(), view.info().slices()),
    };
    (0..views.max(1)).map(|i| subresource(mip, first + i, plane, mips, slices)).collect()
}

/// A UAV barrier on `resource`, or on every UAV access (`None`).
pub(crate) fn uav_barrier(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: resource.map(weak).unwrap_or(ManuallyDrop::new(None)) }),
        },
    }
}

fn is_global_uav(b: &D3D12_RESOURCE_BARRIER) -> bool {
    b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV && unsafe { b.Anonymous.UAV.pResource.is_none() }
}

fn push_unique_global_uav(out: &mut Vec<D3D12_RESOURCE_BARRIER>) {
    if !out.iter().any(is_global_uav) {
        out.push(uav_barrier(None));
    }
}

/// Discard subresource `sub` (the mip and slice a pass draws into, see `target_subresources`) of
/// a pass target: its contents become undefined. Inside a pass the target is in RENDER_TARGET or
/// DEPTH_WRITE: from the pass's barriers, or for the colour targets of an untracked pass from the
/// transitions at the top of its segment (see `begin_render`).
fn discard(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource, sub: u32) {
    let region = D3D12_DISCARD_REGION { NumRects: 0, pRects: std::ptr::null(), FirstSubresource: sub, NumSubresources: 1 };
    unsafe { list.DiscardResource(resource, Some(&region)) };
}

fn compute(p: &dyn Any) -> Result<&D3d12Compute> {
    p.downcast_ref::<D3d12Compute>().ok_or_else(|| Error::Value("Expected a d3d12 pipeline".into()))
}

fn queries(q: &dyn crate::backend::QueriesImpl) -> Result<&super::D3d12Queries> {
    q.as_any().downcast_ref::<super::D3d12Queries>().ok_or_else(|| Error::Value("Expected d3d12 queries".into()))
}

fn timestamps(q: &dyn crate::backend::TimestampsImpl) -> Result<&super::D3d12Timestamps> {
    q.as_any().downcast_ref::<super::D3d12Timestamps>().ok_or_else(|| Error::Value("Expected d3d12 timestamps".into()))
}

fn resource(r: &dyn ResourceImpl) -> Result<&D3d12Resource> {
    r.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Resource object".into()))
}

fn buffer(r: &dyn ResourceImpl) -> Result<ID3D12Resource> {
    let r = resource(r)?;
    if !r.is_buffer() {
        return Err(Error::Value("Expected a Buffer object".into()));
    }
    Ok(r.resource.clone())
}

fn acceleration_structure(r: &dyn ResourceImpl) -> Result<&D3d12AccelerationStructure> {
    r.as_any().downcast_ref::<D3d12AccelerationStructure>().ok_or_else(|| Error::Value("Expected a d3d12 acceleration structure".into()))
}

fn unknown<T: Interface>(t: &T) -> Result<IUnknown> {
    t.cast().map_err(|e| Error::Backend(format!("IUnknown: {e}")))
}

impl CommandListImpl for D3d12CommandList {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
        // A COPY list leaves persistent textures in COMMON, so no barrier can order two of its
        // uses of one: they go in separate ExecuteCommandLists (spec 2026-12-02-async-queues
        // §6.1, §12; two copies in one COPY list overlap).
        if self.ty == ListType::Copy && self.content && barriers.iter().any(|b| matches!(class(b.resource), Class::Persistent(_)) && b.hazard()) {
            self.split()?;
        }
        let list = self.list()?;
        // Reused from call to call: lists record one barrier call per operation.
        let mut out = std::mem::take(&mut self.scratch);
        for b in barriers {
            self.translate(b, &mut out);
        }
        self.emit(&list, &out);
        out.clear();
        self.scratch = out;
        Ok(())
    }

    fn set_declared(&mut self, declared: bool) {
        self.declared = declared;
    }

    fn debug_segment_count(&self) -> usize {
        self.done.len() + self.content as usize
    }

    fn full_barrier(&mut self) -> Result<()> {
        // Resource states around heap and bindless operations are the segments' business (see
        // the module comment): this orders the memory accesses.
        let list = self.list()?;
        self.emit(&list, &[uav_barrier(None)]);
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        let mut untracked = false;
        match op {
            Op::Dispatch { pipeline: p, bindings, groups: [x, y, z], push, offsets } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, offsets, false, |l| unsafe { l.Dispatch(x, y, z) })?;
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push, offsets } => {
                let logical = self.logical.clone();
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, offsets, false, |l| unsafe { l.ExecuteIndirect(&logical.dispatch_signature, 1, &args, offset, None, 0) })?;
            }
            Op::DispatchRays { pipeline: p, bindings, size, push, offsets } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let c = compute(p.as_ref() as &dyn Any)?;
                let desc = c.dispatch_rays_desc(size)?;
                let list4: ID3D12GraphicsCommandList4 = list.cast().map_err(|_| Error::Unsupported("ray tracing (ID3D12GraphicsCommandList4)".into()))?;
                c.record_into(&list, &v, &mut self.bound, push, offsets, false, |_| unsafe { list4.DispatchRays(&desc) })?;
            }
            Op::DispatchRaysIndirect { pipeline: p, bindings, args, offset, push, offsets } => {
                let logical = self.logical.clone();
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let c = compute(p.as_ref() as &dyn Any)?;
                let (table, template) = c.rays_template()?;
                let args = buffer(args)?;
                let signature = logical.dispatch_rays_signature()?;
                let (i, chunk, slot) = self.patch_slot()?;
                // The template's tables and the user's 12 bytes into the slot, then the slot
                // becomes indirect arguments (spec 2026-12-02 §4.1). The user's buffer is already
                // in COPY_SOURCE (or an Upload buffer): the tracker's barrier came before.
                if self.patch_indirect[i] {
                    self.emit(&list, &[transition(&chunk, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                unsafe {
                    list.CopyBufferRegion(&chunk, slot, &table, template, RAYS_TABLES_BYTES);
                    list.CopyBufferRegion(&chunk, slot + RAYS_TABLES_BYTES, &args, offset, crate::DISPATCH_RAYS_ARGS_SIZE as u64);
                }
                self.emit(&list, &[transition(&chunk, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);
                self.patch_indirect[i] = true;
                c.record_into(&list, &v, &mut self.bound, push, offsets, false, |l| unsafe { l.ExecuteIndirect(&signature, 1, &chunk, slot, None, 0) })?;
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push, offsets } => {
                let (v, u) = self.begin_draw(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let list = &self.list.as_ref().ok_or_else(|| Error::Backend("command list already submitted".into()))?.1;
                compute(p.as_ref() as &dyn Any)?.record_into(list, v, &mut self.bound, push, offsets, self.in_pass, |l| unsafe { l.DrawInstanced(vertices, instances, first_vertex, first_instance) })?;
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let logical = self.logical.clone();
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.draw_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, offsets, self.in_pass, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
            Op::DispatchMesh { pipeline: p, bindings, groups: [x, y, z], push, offsets } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                // Mesh pipelines exist only on devices whose command lists are ID3D12GraphicsCommandList6.
                let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(|_| Error::Unsupported("mesh shaders (ID3D12GraphicsCommandList6)".into()))?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, offsets, self.in_pass, |_| unsafe { list6.DispatchMesh(x, y, z) })?;
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let logical = self.logical.clone();
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.dispatch_mesh_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, offsets, self.in_pass, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
            Op::Clear { pipeline: p, color, depth } => compute(p.as_ref() as &dyn Any)?.record_clear(&self.list()?, color, depth)?,
            Op::Copy { src, dst, copy } => {
                let logical = self.logical.clone();
                let (src, dst) = (resource(src)?, resource(dst)?);
                let list = self.list()?;
                // A copy within one texture names two subresources, which the tracker moved to
                // COPY_SOURCE and COPY_DEST: nothing more. A copy within one buffer is one
                // `CopyWithin` use, in COPY_DEST.
                // On a COPY list the buffer is left to implicit promotion when the list has not
                // moved it yet (spec 2026-12-02-async-queues §6.1, the promoted sequence below).
                let promoted = self.ty == ListType::Copy && self.decaying.get(&key(src)).is_none_or(|d| d.current[0].is_none());
                if src.resource == dst.resource && src.is_buffer() && !promoted {
                    self.assume_copy_dest(src);
                }
                match *copy {
                    // D3D12 has no state in which one buffer is both the source and the
                    // destination of a copy: go through a temporary buffer (COMMON, promoted to
                    // COPY_DEST by the first copy), the buffer in COPY_SOURCE then back in COPY_DEST.
                    // On a COPY list a buffer still in COMMON is promoted to COPY_SOURCE by the
                    // first copy instead of a transition (no first-use transitions there).
                    ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } if src.resource == dst.resource => {
                        let temp = super::raytracing::buffer(&logical, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)?;
                        if !promoted {
                            self.emit(&list, &[transition(&src.resource, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        }
                        unsafe { list.CopyBufferRegion(&temp, 0, &src.resource, src_offset, size) };
                        self.emit(
                            &list,
                            &[transition(&temp, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(&src.resource, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)],
                        );
                        unsafe { list.CopyBufferRegion(&src.resource, dst_offset, &temp, 0, size) };
                        self.keep.push(unknown(&temp)?);
                        // In COPY_DEST now, as the tracker's CopyWithin maps; an explicit move.
                        let d = self.decaying.entry(key(src)).or_insert_with(|| Decaying::new(src));
                        d.current[0] = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                        self.explicit.insert(key(src));
                    }
                    _ => unsafe { src.record_copy(&list, dst, *copy) },
                }
            }
            Op::Resolve { src, dst } => {
                let (src, dst) = (resource(src)?, resource(dst)?);
                let list = self.list()?;
                let format = super::dxgi_format(src.texture_format().ok_or_else(|| Error::Value("resolve takes textures".into()))?).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
                // The tracker has the source in COPY_SOURCE and the destination in COPY_DEST (a
                // main list names both explicitly on textures): to the resolve states and back.
                // Every slice into the slice of the same index; one mip, so slice = subresource.
                let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                let to = [
                    transition(&src.resource, all, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RESOLVE_SOURCE),
                    transition(&dst.resource, all, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RESOLVE_DEST),
                ];
                let back = [
                    transition(&src.resource, all, D3D12_RESOURCE_STATE_RESOLVE_SOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(&dst.resource, all, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_DEST),
                ];
                self.emit(&list, &to);
                let slices = ResourceImpl::info(src).slices().max(1);
                for slice in 0..slices {
                    unsafe { list.ResolveSubresource(&dst.resource, slice, &src.resource, slice, format) };
                }
                self.emit(&list, &back);
                self.explicit.insert(key(dst));
            }
            Op::BuildTlas { tlas, instances, mode } => {
                // Set everything again after a build (it may leave the list's state undefined).
                self.bound = Bound::default();
                let a = acceleration_structure(tlas)?;
                let scratch = self.scratch_region(a.scratch_size(mode))?;
                let (upload, blases) = a.record_build_tlas(&self.list()?, instances, scratch, mode)?;
                self.keep.push(unknown(&upload)?);
                self.tlas_builds.push(blases);
            }
            Op::BuildTlasFrom { tlas, instances, mode } => {
                self.bound = Bound::default();
                let a = acceleration_structure(tlas)?;
                let i = instances.as_any().downcast_ref::<super::raytracing::D3d12TlasInstances>().ok_or_else(|| Error::Value("expected d3d12 TLAS instances".into()))?;
                let scratch = self.scratch_region(a.scratch_size(mode))?;
                a.record_build_tlas_from(&self.list()?, i, scratch, mode)?;
                // No transition: the build promotes the buffer from COMMON implicitly, and the
                // debug layer assumes NON_PIXEL_SHADER_RESOURCE from then on (a later barrier
                // from COMMON is error 527). After a transform write it is in that state already.
                self.instance_states.insert(instances_key(i), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            Op::BuildClusters { .. } | Op::BuildClusterBlas { .. } => return Err(Error::Unsupported("cluster acceleration structures on this backend".into())),
            Op::BuildMicromap { micromap, data, data_offset, triangles, triangles_offset } => {
                self.bound = Bound::default();
                let m = acceleration_structure(micromap)?;
                let data = unsafe { buffer(data)?.GetGPUVirtualAddress() } + data_offset;
                let triangles = unsafe { buffer(triangles)?.GetGPUVirtualAddress() } + triangles_offset;
                let scratch = self.scratch_region(m.scratch_size(crate::BuildMode::Build))?;
                m.record_build_micromap(&self.list()?, data, triangles, scratch)?;
            }
            Op::WriteTlasTransforms { instances, src, offset, first, count } => {
                // The core tracks the instances' buffer (spec 2026-12-03-gpu-tlas-transforms,
                // Errata "Tracked, not fenced") but its barriers on it map to nothing here: the
                // transitions below order the copies after earlier builds in the segment that
                // read the buffer, and later builds after them; earlier segments and lists are
                // ordered by the decay at their ExecuteCommandLists boundary.
                self.bound = Bound::default();
                let i = instances.as_any().downcast_ref::<super::raytracing::D3d12TlasInstances>().ok_or_else(|| Error::Value("expected d3d12 TLAS instances".into()))?;
                let src = buffer(src)?;
                let list = self.list()?;
                // First use in the segment (COMMON): the first copy promotes it to COPY_DEST.
                // Else it is in NON_PIXEL_SHADER_RESOURCE (after a build or a write).
                if let Some(&s) = self.instance_states.get(&instances_key(i)) {
                    self.emit(&list, &[transition(&i.buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, s, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                // The transform is the first 48 bytes of each 64-byte descriptor.
                let desc = std::mem::size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64;
                for k in 0..count as u64 {
                    unsafe { list.CopyBufferRegion(&i.buffer, desc * (first as u64 + k), &src, offset + 48 * k, 48) };
                }
                // Required: a build reading a buffer in COPY_DEST is a debug-layer error.
                self.emit(&list, &[transition(&i.buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                self.instance_states.insert(instances_key(i), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            Op::BuildBlas { blas, geometry, mode } => {
                self.bound = Bound::default();
                let a = acceleration_structure(blas)?;
                let scratch = self.scratch_region(a.scratch_size(mode))?;
                a.record_build_blas(&self.list()?, geometry, scratch, mode)?;
            }
            // D3D12 textures need no initialisation (`needs_texture_init` is false).
            Op::InitTexture { .. } => return Ok(()),
            Op::BeginRender { pass } => self.begin_render(pass)?,
            Op::EndRender => {
                let list = self.list()?;
                for (r, sub) in self.discards.drain(..) {
                    discard(&list, &r, sub);
                }
                self.reset_shading_rate()?;
                self.bound.clear_vertex_buffers();
                self.in_pass = false;
                // What the pass's heap or bindless draws promoted decays before the rest.
                untracked = std::mem::take(&mut self.pass_untracked);
            }
            Op::SetViewport(v) => unsafe {
                self.list()?.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: v.x, TopLeftY: v.y, Width: v.width, Height: v.height, MinDepth: v.min_depth, MaxDepth: v.max_depth }]);
            },
            Op::SetScissor(r) => unsafe {
                self.list()?.RSSetScissorRects(&[RECT { left: r.x as i32, top: r.y as i32, right: (r.x + r.width) as i32, bottom: (r.y + r.height) as i32 }]);
            },
            Op::SetBlendConstant(c) => unsafe { self.list()?.OMSetBlendFactor(Some(&c)) },
            // A D3D12 query is ready to begin again as it is.
            Op::ResetQuery { .. } => {}
            Op::BeginQuery { queries: q, index } => {
                let q = queries(q)?;
                unsafe { self.list()?.BeginQuery(&q.heap, q.query_type(), index) };
            }
            Op::EndQuery { queries: q, index, views } => {
                let q = queries(q)?;
                unsafe { self.list()?.EndQuery(&q.heap, q.query_type(), index) };
                // The query counted every view: nothing for the others.
                for i in index + 1..index + views {
                    unsafe {
                        self.list()?.BeginQuery(&q.heap, q.query_type(), i);
                        self.list()?.EndQuery(&q.heap, q.query_type(), i);
                    }
                }
            }
            Op::ResolveQueries { queries: q, first, count, dst, offset } => {
                let q = queries(q)?;
                unsafe { self.list()?.ResolveQueryData(&q.heap, q.query_type(), first, count, &resource(dst)?.resource, offset) };
                self.content = true;
            }
            Op::SetDepthBounds(min, max) => {
                let list1: ID3D12GraphicsCommandList1 = self.list()?.cast().map_err(|_| Error::Unsupported("the depth bounds test (ID3D12GraphicsCommandList1)".into()))?;
                unsafe { list1.OMSetDepthBounds(min, max) };
            }
            Op::SetShadingRate(rate) => self.set_shading_rate(rate)?,
            Op::SetIndexBuffer { buffer, offset, format } => {
                let r = resource(buffer)?;
                if !r.is_buffer() {
                    return Err(Error::Value("Expected a Buffer object".into()));
                }
                let size = r.info().size.saturating_sub(offset).min(u32::MAX as u64) as u32;
                let view = D3D12_INDEX_BUFFER_VIEW { BufferLocation: unsafe { r.resource.GetGPUVirtualAddress() } + offset, SizeInBytes: size, Format: super::compute::index_format(format) };
                unsafe { self.list()?.IASetIndexBuffer(Some(&view)) };
            }
            Op::SetVertexBuffer { slot, buffer, offset } => {
                let r = resource(buffer)?;
                if !r.is_buffer() {
                    return Err(Error::Value("Expected a Buffer object".into()));
                }
                let bytes = r.info().size.saturating_sub(offset).min(u32::MAX as u64) as u32;
                self.bound.set_vertex_buffer(slot, unsafe { r.resource.GetGPUVirtualAddress() } + offset, bytes);
            }
            Op::DrawIndexed { pipeline: p, bindings, indices, instances, first_index, base_vertex, first_instance, push, offsets } => {
                let (v, u) = self.begin_draw(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let list = &self.list.as_ref().ok_or_else(|| Error::Backend("command list already submitted".into()))?.1;
                compute(p.as_ref() as &dyn Any)?.record_into(list, v, &mut self.bound, push, offsets, self.in_pass, |l| unsafe {
                    l.DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance)
                })?;
            }
            Op::DrawIndexedIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let logical = self.logical.clone();
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.draw_indexed_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, offsets, self.in_pass, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
        }
        self.content = true;
        if untracked {
            // What the operation promoted decays before the rest of the list.
            self.split()?;
        }
        Ok(())
    }

    fn submit(mut self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool, waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        let mut segments = std::mem::take(&mut self.done);
        let last_empty = !self.content && !segments.is_empty();
        segments.push(Segment { list, decaying: std::mem::take(&mut self.decaying) });
        // The first segment's prefix holds the fix-ups (see `segment_prefixes`).
        let prefixes = segment_prefixes(fixups, full, segments.iter().map(|s| &s.decaying), &self.logical, self.ty);
        let count = segments.len();
        let mut batches = Vec::with_capacity(count);
        for (i, (segment, prefix)) in segments.into_iter().zip(prefixes).enumerate() {
            if i == count - 1 && last_empty && prefix.is_empty() {
                // Nothing after the last heap or bindless operation.
                self.logical.release_list(self.queue, segment.list);
                continue;
            }
            batches.push((prefix, segment.list));
        }
        let mut executed = 0;
        let submitted = self.logical.submit_segments(self.queue, batches, self.label.as_deref(), waits, &mut executed);
        // Stamped even if the signal failed after executing: the GPU may read the tables.
        if executed != 0 {
            for v in self.versions.drain(..) {
                v.used_until(self.queue, executed);
            }
        }
        // The scratch leaves the list here: free once the fence reaches the submission's value;
        // on a failure once it reaches `executed`, the value of segments that did execute
        // (their builds may still use the chunks; 0 when nothing executed).
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(RAYS_DESC_BYTES)).into_chunks();
        let value = match submitted {
            Ok(value) => value,
            Err(e) => {
                self.logical.give_back_scratch(self.queue, chunks, executed);
                self.logical.give_back_patches(self.queue, patches, executed);
                return Err(e);
            }
        };
        self.logical.give_back_scratch(self.queue, chunks, value);
        self.logical.give_back_patches(self.queue, patches, value);
        // `Device::submit` holds the core's device state lock across this call, so hand-offs
        // happen in submission order: the TLASes now reference these BLASes.
        for b in self.tlas_builds.drain(..) {
            b.apply();
        }
        Ok(Arc::new(D3d12Fence { logical: self.logical.clone(), queue: self.queue, value, keep: std::mem::take(&mut self.keep) }))
    }

    fn finish(mut self: Box<Self>) -> Result<Option<Box<dyn RecordedImpl>>> {
        let copy = self.into_copy()?;
        Ok(Some(Box::new(D3d12Recorded { logical: self.logical.clone(), copies: vec![copy], label: self.label.clone() })))
    }

    fn wants_second_copy(&self) -> bool {
        // D3D12 refuses to execute a list again before its earlier execution completes
        // (debug-layer error 553): two copies take turns (spec 2026-12-02-reusable-command-lists
        // §5.2 and Errata).
        true
    }

    fn finish_with_second(mut self: Box<Self>, mut second: Box<dyn CommandListImpl>) -> Result<Option<Box<dyn RecordedImpl>>> {
        let other = second.as_any_mut().and_then(|a| a.downcast_mut::<D3d12CommandList>()).ok_or_else(|| Error::Backend("expected a d3d12 command list".into()))?;
        let mut recorded = D3d12Recorded { logical: self.logical.clone(), copies: vec![self.into_copy()?], label: self.label.clone() };
        // A failure drops `recorded`, which gives the first copy back.
        recorded.copies.push(other.into_copy()?);
        Ok(Some(Box::new(recorded)))
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn debug_barrier_count(&self) -> usize {
        self.barriers_emitted
    }

    fn debug_scratch_bytes(&self) -> u64 {
        self.accel_scratch.held()
    }

    fn debug_native_label(&self) -> Option<String> {
        self.list.as_ref().and_then(|(_, list)| get_name(list))
    }

    fn set_label(&mut self, label: &str) {
        // Every segment so far, and (in `split`) the ones to come.
        for (_, list) in self.done.iter().map(|s| &s.list).chain(self.list.as_ref()) {
            set_name(list, label);
        }
        self.label = Some(label.to_string());
        self.logical.names_used.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn debug_group(&mut self, cmd: GroupCmd<'_>) -> Result<()> {
        // Group commands leave `content` alone: a segment holding only them is still empty.
        let list = self.list()?;
        match cmd {
            GroupCmd::Push { name, .. } => {
                begin_event(&list, name);
                self.groups.push(name.to_string());
            }
            GroupCmd::Pop { .. } => {
                unsafe { list.EndEvent() };
                self.groups.pop();
            }
            GroupCmd::Marker { name, .. } => {
                let w = wide(name);
                unsafe { list.SetMarker(0, Some(w.as_ptr() as *const std::ffi::c_void), (w.len() * 2) as u32) };
            }
        }
        Ok(())
    }

    /// Copy lists write into the set's COPY_QUEUE_TIMESTAMP heap (spec 2026-12-02-async-queues §5).
    fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
        let t = timestamps(q)?;
        let heap = if self.ty == ListType::Copy { t.copy_heap(&self.logical.device)? } else { t.heap.clone() };
        unsafe { self.list()?.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, index) };
        self.content = true;
        Ok(())
    }

    fn check_resolve(&self, runs: &[crate::backend::TimestampRun]) -> Result<()> {
        if runs.iter().any(|r| !r.written) && self.logical.write_buffer_immediate.0 & self.ty.support_flag().0 == 0 {
            return Err(Error::Value(format!("a resolve of unwritten timestamp slots on a {:?} list: the device has no WriteBufferImmediate there", self.ty)));
        }
        Ok(())
    }

    /// Each run from the heap its slots were written in (spec 2026-12-02-async-queues §5).
    fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[crate::backend::TimestampRun], dst: &dyn ResourceImpl) -> Result<()> {
        let t = timestamps(q)?;
        let dst = resource(dst)?;
        let list = self.list()?;
        self.check_resolve(runs)?;
        // WriteBufferImmediate zeroes the slots nothing wrote (Q2); cast once, only when needed.
        let list2 = if runs.iter().any(|r| !r.written) { Some(list.cast::<ID3D12GraphicsCommandList2>().map_err(|_| Error::Unsupported("WriteBufferImmediate (ID3D12GraphicsCommandList2)".into()))?) } else { None };
        for run in runs {
            let n = run.slots.end - run.slots.start;
            if run.written {
                let copy;
                let heap = if run.copy {
                    copy = t.copy_heap_made().ok_or_else(|| Error::Backend("a resolve of copy-list timestamps of a set no copy list wrote".into()))?;
                    &copy
                } else {
                    &t.heap
                };
                unsafe { list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, run.slots.start, n, &dst.resource, run.offset) };
            } else {
                // The destination is in COPY_DEST on direct and compute lists, as the tracker
                // left it (Q2); on a copy list it stays in COMMON and is promoted implicitly
                // (spec 2026-12-02-async-queues §5, §6.1).
                let list2 = list2.as_ref().expect("cast above");
                let base = unsafe { dst.resource.GetGPUVirtualAddress() } + run.offset;
                let words: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = (0..2 * n as u64).map(|k| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: base + 4 * k, Value: 0 }).collect();
                unsafe { list2.WriteBufferImmediate(words.len() as u32, words.as_ptr(), None) };
            }
        }
        self.content = true;
        Ok(())
    }

    fn settle(&mut self, resource: &dyn ResourceImpl, sub: Sub, from: State, holder: QueueIndex) -> Result<()> {
        // Only persistent states need it: decaying resources are COMMON after any list.
        let Class::Persistent(r) = class(resource) else { return Ok(()) };
        let list = self.list()?;
        let before = state(from, r.is_buffer(), self.logical.list_type(holder));
        if before != D3D12_RESOURCE_STATE_COMMON {
            let mut out = Vec::new();
            transitions(&mut out, &r.resource, sub, before, D3D12_RESOURCE_STATE_COMMON);
            self.emit(&list, &out);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calls `split` makes for `open` groups, in order.
    fn carried(open: &[&str]) -> Vec<String> {
        let groups: Vec<String> = open.iter().map(|s| s.to_string()).collect();
        let calls = std::cell::RefCell::new(Vec::new());
        carry_groups(&groups, || calls.borrow_mut().push("end".to_string()), |name| calls.borrow_mut().push(format!("begin {name}")));
        calls.into_inner()
    }

    #[test]
    fn a_split_ends_the_open_groups_and_begins_them_again_outermost_first() {
        assert!(carried(&[]).is_empty());
        assert_eq!(carried(&["frame"]), ["end", "begin frame"]);
        assert_eq!(carried(&["frame", "shadows"]), ["end", "end", "begin frame", "begin shadows"]);
    }

    #[test]
    fn event_text_is_nul_terminated_utf16_without_interior_nuls() {
        assert_eq!(wide("a\0b"), [u16::from(b'a'), u16::from(b' '), u16::from(b'b'), 0]);
        assert_eq!(wide("é"), [0xe9, 0]);
    }
}
