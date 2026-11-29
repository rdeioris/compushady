//! Command lists on D3D12: one `ID3D12GraphicsCommandList` per list, the tracker's barriers as
//! resource state transitions and UAV barriers (spec §6), submitted in one ExecuteCommandLists,
//! after a prefix list holding the submit-time fix-ups when they need any barrier (often none:
//! buffers are left to implicit promotion, see below).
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
//!   barriers between builds and their uses.
//!
//! Heap and bindless pipelines reach resources the list cannot see, which D3D12 promotes from
//! COMMON as they are used: the list is cut into segments around each such operation, each
//! segment in an ExecuteCommandLists of its own. Buffers and simultaneous-access textures are
//! COMMON when the operation starts (implicit promotion works whatever it accesses), and again
//! after it (whatever it promoted them to decays), so the barriers that follow start from a
//! known state. Each segment has its own prefix, from COMMON to the state the segment starts
//! from (in the first one, buffers excepted), and the submit-time fix-ups go in the first one.

use std::any::Any;
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface};

use super::compute::{Bound, D3d12BindingVersion, D3d12Compute};
use super::raytracing::{D3d12AccelerationStructure, PendingBlases};
use super::resource::{D3d12Resource, weak};
use super::{D3d12Fence, ListPair, Logical};
use crate::copy::ResolvedCopy;
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, Op, RecordedBindings, ResourceImpl};
use crate::tracker::{Access, State, Sub};
use crate::types::HeapType;
use crate::{Error, Result};

/// Per mip of a buffer or simultaneous-access texture (which start every list in COMMON).
struct Decaying {
    resource: ID3D12Resource,
    buffer: bool,
    uav: bool,
    mips: u32,
    slices: u32,
    /// The state the list assumed at its start (from its first barrier on that mip).
    first: Vec<Option<D3D12_RESOURCE_STATES>>,
    /// The state the list's barriers left the mip in; `None` before any.
    current: Vec<Option<D3D12_RESOURCE_STATES>>,
    /// Something the tracker cannot see wrote it (fix-ups only): a UAV barrier too.
    dirty: bool,
    /// The list moves it before using it (a copy within the resource): its prefix transition
    /// cannot be left to implicit promotion.
    pinned: bool,
}

impl Decaying {
    fn new(r: &D3d12Resource) -> Self {
        let mips = r.info().mips();
        Self {
            resource: r.resource.clone(),
            buffer: r.is_buffer(),
            uav: uav_capable(r),
            mips,
            slices: r.info().slices(),
            first: vec![None; mips as usize],
            current: vec![None; mips as usize],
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
            mips: self.mips,
            slices: self.slices,
            first: vec![None; self.mips as usize],
            current: vec![None; self.mips as usize],
            dirty: false,
            pinned: false,
        }
    }
}

/// A segment of a list closed by a heap or bindless operation (see the module comment).
struct Segment {
    list: ListPair,
    decaying: HashMap<usize, Decaying>,
}

pub(crate) struct D3d12CommandList {
    logical: Arc<Logical>,
    /// The current segment; `None` once submitted.
    list: Option<ListPair>,
    /// Earlier segments, in order.
    done: Vec<Segment>,
    /// The current segment holds commands or barriers.
    content: bool,
    barriers_emitted: usize,
    /// Binding versions the list recorded, stamped with the submission's fence value.
    versions: Vec<Arc<D3d12BindingVersion>>,
    /// Buffers the recorded work reads (TLAS instances, BLAS scratch): they go to the fence.
    keep: Vec<IUnknown>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingBlases>,
    /// Buffers and simultaneous-access textures the current segment's barriers touched, by
    /// resource.
    decaying: HashMap<usize, Decaying>,
    /// What the current segment's list has set: operations reusing a pipeline and its binding
    /// version skip setting them again.
    bound: Bound,
    /// The D3D12 barriers of one `barriers` call (kept for its allocation).
    scratch: Vec<D3D12_RESOURCE_BARRIER>,
}

unsafe impl Send for D3d12CommandList {}

impl D3d12CommandList {
    pub fn new(logical: Arc<Logical>) -> Result<Self> {
        let list = logical.begin_list()?;
        Ok(Self { logical, list: Some(list), done: Vec::new(), content: false, barriers_emitted: 0, versions: Vec::new(), keep: Vec::new(), tlas_builds: Vec::new(), decaying: HashMap::new(), bound: Bound::default(), scratch: Vec::new() })
    }

    fn list(&self) -> Result<ID3D12GraphicsCommandList> {
        self.list.as_ref().map(|(_, l)| l.clone()).ok_or_else(|| Error::Backend("command list already submitted".into()))
    }

    fn version(&mut self, bindings: &RecordedBindings) -> Result<Arc<D3d12BindingVersion>> {
        let v = bindings.clone().downcast::<D3d12BindingVersion>().map_err(|_| Error::Value("Expected d3d12 bindings".into()))?;
        // One stamp per version is enough.
        if !self.versions.last().is_some_and(|last| Arc::ptr_eq(last, &v)) {
            self.versions.push(v.clone());
        }
        Ok(v)
    }

    fn emit(&mut self, list: &ID3D12GraphicsCommandList, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if !barriers.is_empty() {
            unsafe { list.ResourceBarrier(barriers) };
            self.barriers_emitted += barriers.len();
            self.content = true;
        }
    }

    /// A copy within `r` transitions it from COPY_DEST, the state of its `CopyWithin` use. A
    /// buffer or simultaneous-access texture the current segment has not moved yet is COMMON
    /// (after a heap or bindless operation the first segment's fix-ups have decayed): its
    /// untouched mips start the segment in COPY_DEST, which the segment's prefix sets.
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
        let next = self.logical.begin_list()?;
        let list = self.list.replace(next).ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        self.done.push(Segment { list, decaying: std::mem::take(&mut self.decaying) });
        self.content = false;
        // A new list starts with nothing set.
        self.bound = Bound::default();
        Ok(())
    }

    /// Before a pipeline operation: its binding version, whether it reaches untracked resources
    /// (then it starts a segment: one before it, if any, ends; the first segment always ends, so
    /// that the submit-time fix-ups run before it), and the list to record into.
    fn begin_op(&mut self, p: &dyn Any, bindings: &RecordedBindings) -> Result<(Arc<D3d12BindingVersion>, bool, ID3D12GraphicsCommandList)> {
        let v = self.version(bindings)?;
        let untracked = compute(p)?.reaches_untracked(&v);
        if untracked && (self.content || self.done.is_empty()) {
            self.split()?;
        }
        Ok((v, untracked, self.list()?))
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
    fn prefix(mut targets: HashMap<usize, Decaying>, decaying: &HashMap<usize, Decaying>, promote: bool, prefix: &mut Vec<D3D12_RESOURCE_BARRIER>) {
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
            match d.first[0] {
                _ if promote && d.buffer && !d.pinned => {}
                Some(s) if uniform => transitions(prefix, &d.resource, Sub::Whole, d.mips, d.slices, D3D12_RESOURCE_STATE_COMMON, s),
                _ => {
                    for (m, s) in d.first.iter().enumerate() {
                        if let Some(s) = s {
                            transitions(prefix, &d.resource, Sub::Mip(m as u32), d.mips, d.slices, D3D12_RESOURCE_STATE_COMMON, *s);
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
        let uav = b.before.dirty || (b.before.access == Access::Storage && b.after.access == Access::Storage);
        match class(b.resource) {
            Class::Fixed => {}
            Class::Accel => {
                if b.hazard() {
                    push_unique_global_uav(out);
                }
            }
            Class::Persistent(r) => {
                let (before, after) = (state(b.before, r.is_buffer()), state(b.after, r.is_buffer()));
                if before != after {
                    transitions(out, &r.resource, b.sub, r.info().mips(), r.info().slices(), before, after);
                }
                if uav && uav_capable(r) {
                    out.push(uav_barrier(Some(&r.resource)));
                }
            }
            Class::Decaying(r) => {
                let d = self.decaying.entry(key(b.resource)).or_insert_with(|| Decaying::new(r));
                let tracked = state(b.before, d.buffer);
                let after = state(b.after, d.buffer);
                // A mip the list has not moved yet starts the list in `tracked`.
                let before_of = |d: &Decaying, m: u32| d.current[m as usize].unwrap_or(tracked);
                let (lo, hi) = match b.sub {
                    Sub::Whole => (0, d.mips),
                    Sub::Mip(m) => (m, m + 1),
                };
                let first = before_of(d, lo);
                if matches!(b.sub, Sub::Whole) && (lo..hi).all(|m| before_of(d, m) == first) {
                    if first != after {
                        transitions(out, &d.resource, Sub::Whole, d.mips, d.slices, first, after);
                    }
                } else {
                    for m in lo..hi {
                        let before = before_of(d, m);
                        if before != after {
                            transitions(out, &d.resource, Sub::Mip(m), d.mips, d.slices, before, after);
                        }
                    }
                }
                for m in lo as usize..hi as usize {
                    if d.current[m].is_none() {
                        // The list's first barrier on this mip.
                        d.first[m] = Some(tracked);
                    }
                    d.current[m] = Some(after);
                }
                if uav && d.uav {
                    out.push(uav_barrier(Some(&d.resource)));
                }
            }
        }
    }
}

impl Drop for D3d12CommandList {
    fn drop(&mut self) {
        // Dropped unsubmitted: nothing ran, the lists go back to the pool.
        if let Some(list) = self.list.take() {
            self.logical.release_list(list);
        }
        for segment in self.done.drain(..) {
            self.logical.release_list(segment.list);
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

/// Resources created with ALLOW_UNORDERED_ACCESS (UAV barriers apply to them).
fn uav_capable(r: &D3d12Resource) -> bool {
    r.info().heap_type == HeapType::Default && (r.is_buffer() || r.info().texture.is_some_and(|t| !t.format.is_depth()))
}

/// The D3D12 state of a tracked access (stages do not matter, see the module comment).
fn state(s: State, buffer: bool) -> D3D12_RESOURCE_STATES {
    // Reads of several kinds: all their read states at once (legal together).
    s.access.kinds().fold(D3D12_RESOURCE_STATES(0), |all, a| all | single_state(a, buffer))
}

fn single_state(access: Access, buffer: bool) -> D3D12_RESOURCE_STATES {
    match access {
        Access::ShaderRead | Access::Constant | Access::AccelRead if buffer => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        Access::ShaderRead | Access::Constant | Access::AccelRead => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        Access::Storage | Access::AccelWrite => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        Access::Indirect => D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        Access::Index => D3D12_RESOURCE_STATE_INDEX_BUFFER,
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

fn transition(resource: &ID3D12Resource, subresource: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: weak(resource), Subresource: subresource, StateBefore: before, StateAfter: after }),
        },
    }
}

/// Transitions of `sub`: every subresource, or mip `m` of every array slice.
fn transitions(out: &mut Vec<D3D12_RESOURCE_BARRIER>, resource: &ID3D12Resource, sub: Sub, mips: u32, slices: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    match sub {
        Sub::Whole => out.push(transition(resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after)),
        // D3D12CalcSubresource(m, slice, plane 0, mips, slices).
        Sub::Mip(m) => out.extend((0..slices.max(1)).map(|slice| transition(resource, m + slice * mips, before, after))),
    }
}

/// A UAV barrier on `resource`, or on every UAV access (`None`).
fn uav_barrier(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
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

fn compute(p: &dyn Any) -> Result<&D3d12Compute> {
    p.downcast_ref::<D3d12Compute>().ok_or_else(|| Error::Value("Expected a d3d12 pipeline".into()))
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

    fn full_barrier(&mut self) -> Result<()> {
        // Resource states around heap and bindless operations are the segments' business (see
        // the module comment): this orders the memory accesses.
        let list = self.list()?;
        self.emit(&list, &[uav_barrier(None)]);
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        let logical = self.logical.clone();
        let mut untracked = false;
        match op {
            Op::Dispatch { pipeline: p, bindings, groups: [x, y, z], push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, |l| unsafe { l.Dispatch(x, y, z) })?;
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, |l| unsafe { l.ExecuteIndirect(&logical.dispatch_signature, 1, &args, offset, None, 0) })?;
            }
            Op::DispatchRays { pipeline: p, bindings, size, push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let c = compute(p.as_ref() as &dyn Any)?;
                let desc = c.dispatch_rays_desc(size)?;
                let list4: ID3D12GraphicsCommandList4 = list.cast().map_err(|_| Error::Unsupported("ray tracing (ID3D12GraphicsCommandList4)".into()))?;
                c.record_into(&list, &v, &mut self.bound, push, |_| unsafe { list4.DispatchRays(&desc) })?;
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, |l| unsafe { l.DrawInstanced(vertices, instances, first_vertex, first_instance) })?;
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.draw_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
            Op::DispatchMesh { pipeline: p, bindings, groups: [x, y, z], push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                // Mesh pipelines exist only on devices whose command lists are ID3D12GraphicsCommandList6.
                let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(|_| Error::Unsupported("mesh shaders (ID3D12GraphicsCommandList6)".into()))?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, |_| unsafe { list6.DispatchMesh(x, y, z) })?;
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.dispatch_mesh_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, &mut self.bound, push, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
            Op::Clear { pipeline: p, color, depth } => compute(p.as_ref() as &dyn Any)?.record_clear(&self.list()?, color, depth)?,
            Op::Copy { src, dst, copy } => {
                let (src, dst) = (resource(src)?, resource(dst)?);
                let list = self.list()?;
                // A copy within one texture: the tracker left it in COPY_DEST, its source
                // subresource reads from COPY_SOURCE for the copy.
                let within = match *copy {
                    ResolvedCopy::TextureToTexture { src_slice, src_mip, .. } if src.resource == dst.resource => Some(src.subresource(src_slice, src_mip)),
                    _ => None,
                };
                if src.resource == dst.resource {
                    self.assume_copy_dest(src);
                }
                let around = |before, after| within.map(|sub| transition(&src.resource, sub, before, after));
                if let Some(b) = around(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE) {
                    self.emit(&list, &[b]);
                }
                match *copy {
                    // D3D12 has no state in which one buffer is both the source and the
                    // destination of a copy: go through a temporary buffer (COMMON, promoted to
                    // COPY_DEST by the first copy), the buffer in COPY_SOURCE then back in COPY_DEST.
                    ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } if src.resource == dst.resource => {
                        let temp = super::raytracing::buffer(&logical, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)?;
                        self.emit(&list, &[transition(&src.resource, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        unsafe { list.CopyBufferRegion(&temp, 0, &src.resource, src_offset, size) };
                        self.emit(
                            &list,
                            &[transition(&temp, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(&src.resource, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)],
                        );
                        unsafe { list.CopyBufferRegion(&src.resource, dst_offset, &temp, 0, size) };
                        self.keep.push(unknown(&temp)?);
                    }
                    _ => unsafe { src.record_copy(&list, dst, *copy) },
                }
                if let Some(b) = around(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST) {
                    self.emit(&list, &[b]);
                }
            }
            Op::BuildTlas { tlas, instances } => {
                // Set everything again after a build (it may leave the list's state undefined).
                self.bound = Bound::default();
                let (upload, blases) = acceleration_structure(tlas)?.record_build_tlas(&self.list()?, instances)?;
                self.keep.push(unknown(&upload)?);
                self.tlas_builds.push(blases);
            }
            Op::BuildBlas { blas, geometry } => {
                self.bound = Bound::default();
                let scratch = acceleration_structure(blas)?.record_build_blas(&self.list()?, geometry)?;
                self.keep.push(unknown(&scratch)?);
            }
            // D3D12 textures need no initialisation (`needs_texture_init` is false).
            Op::InitTexture { .. } => return Ok(()),
            _ => return Err(Error::Unsupported("render passes on the d3d12 backend".into())),
        }
        self.content = true;
        if untracked {
            // What the operation promoted decays before the rest of the list.
            self.split()?;
        }
        Ok(())
    }

    fn submit(mut self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool) -> Result<Arc<dyn FenceImpl>> {
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        let mut segments = std::mem::take(&mut self.done);
        let last_empty = !self.content && !segments.is_empty();
        segments.push(Segment { list, decaying: std::mem::take(&mut self.decaying) });
        // The first segment's prefix: the fix-ups. Decaying resources are COMMON now; the
        // state the list starts from (the fix-up's `after`, or the `before` of the list's
        // first barrier) is reached by implicit promotion for buffers and by a prefix
        // transition for simultaneous-access textures (see `prefix`). The fix-up's `before` (the
        // device state) is what the last list left, which decayed since.
        let mut first = Vec::new();
        if full {
            push_unique_global_uav(&mut first);
        }
        let mut targets: HashMap<usize, Decaying> = HashMap::new();
        for b in fixups {
            match class(b.resource) {
                Class::Decaying(r) => {
                    let d = targets.entry(key(b.resource)).or_insert_with(|| Decaying::new(r));
                    let after = state(b.after, d.buffer);
                    match b.sub {
                        Sub::Whole => d.first.iter_mut().for_each(|s| *s = Some(after)),
                        Sub::Mip(m) => d.first[m as usize] = Some(after),
                    }
                    d.dirty |= b.before.dirty && d.uav;
                }
                _ => self.translate(b, &mut first),
            }
        }
        let count = segments.len();
        let mut batches = Vec::with_capacity(count);
        let mut targets = Some(targets);
        for (i, segment) in segments.into_iter().enumerate() {
            let mut prefix = if i == 0 { std::mem::take(&mut first) } else { Vec::new() };
            Self::prefix(targets.take().unwrap_or_default(), &segment.decaying, i == 0, &mut prefix);
            if i == count - 1 && last_empty && prefix.is_empty() {
                // Nothing after the last heap or bindless operation.
                self.logical.release_list(segment.list);
                continue;
            }
            batches.push((prefix, segment.list));
        }
        let value = self.logical.submit_segments(batches)?;
        for v in self.versions.drain(..) {
            v.used_until(value);
        }
        // `Device::submit` holds the core's device state lock across this call, so hand-offs
        // happen in submission order: the TLASes now reference these BLASes.
        for b in self.tlas_builds.drain(..) {
            b.apply();
        }
        Ok(Arc::new(D3d12Fence { logical: self.logical.clone(), value, keep: std::mem::take(&mut self.keep) }))
    }

    fn debug_barrier_count(&self) -> usize {
        self.barriers_emitted
    }

    fn settle(&mut self, resource: &dyn ResourceImpl, sub: Sub, from: State) -> Result<()> {
        // Only persistent states need it: decaying resources are COMMON after any list.
        let Class::Persistent(r) = class(resource) else { return Ok(()) };
        let list = self.list()?;
        let before = state(from, r.is_buffer());
        if before != D3D12_RESOURCE_STATE_COMMON {
            let mut out = Vec::new();
            transitions(&mut out, &r.resource, sub, r.info().mips(), r.info().slices(), before, D3D12_RESOURCE_STATE_COMMON);
            self.emit(&list, &out);
        }
        Ok(())
    }
}
