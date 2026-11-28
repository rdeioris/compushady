//! Command lists on D3D12: one `ID3D12GraphicsCommandList` per list, the tracker's barriers as
//! resource state transitions and UAV barriers (spec §6), submitted after a prefix list that
//! holds the submit-time fix-ups, in one ExecuteCommandLists.
//!
//! Resource states:
//! - a tracked access maps to one D3D12 state whatever its stages: every shader read is
//!   `ALL_SHADER_RESOURCE` (plus `VERTEX_AND_CONSTANT_BUFFER` on buffers). Stages that merge
//!   (in a list, in the submit-time fix-ups, in the device state) never change the D3D12 state,
//!   so the `before` of every barrier matches the state the resource is really in, and a
//!   widening needs nothing: the transition to the read state already reached every shader;
//! - buffers and simultaneous-access textures decay to COMMON when an ExecuteCommandLists
//!   completes. Each list takes them from COMMON (the fix-ups transition them to the state the
//!   list starts from), whatever the device state says;
//! - other textures (depth, sparse) keep their state from list to list: the device state the
//!   fix-ups start from is their real state;
//! - Upload (GENERIC_READ) and Readback (COPY_DEST) resources and acceleration structures
//!   (RAYTRACING_ACCELERATION_STRUCTURE) never change state; acceleration structures get UAV
//!   barriers between builds and their uses.

use std::any::Any;
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface};

use super::compute::{D3d12BindingVersion, D3d12Compute};
use super::raytracing::{D3d12AccelerationStructure, PendingBlases};
use super::resource::{D3d12Resource, weak};
use super::{D3d12Fence, ListPair, Logical};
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
        }
    }
}

pub(crate) struct D3d12CommandList {
    logical: Arc<Logical>,
    /// `None` once submitted.
    list: Option<ListPair>,
    barriers_emitted: usize,
    /// Binding versions the list recorded, stamped with the submission's fence value.
    versions: Vec<Arc<D3d12BindingVersion>>,
    /// Buffers the recorded work reads (TLAS instances, BLAS scratch): they go to the fence.
    keep: Vec<IUnknown>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingBlases>,
    /// Buffers and simultaneous-access textures the list's barriers touched, by resource.
    decaying: HashMap<usize, Decaying>,
}

unsafe impl Send for D3d12CommandList {}

impl D3d12CommandList {
    pub fn new(logical: Arc<Logical>) -> Result<Self> {
        let list = logical.begin_list()?;
        Ok(Self { logical, list: Some(list), barriers_emitted: 0, versions: Vec::new(), keep: Vec::new(), tlas_builds: Vec::new(), decaying: HashMap::new() })
    }

    fn list(&self) -> Result<ID3D12GraphicsCommandList> {
        self.list.as_ref().map(|(_, l)| l.clone()).ok_or_else(|| Error::Backend("command list already submitted".into()))
    }

    fn version(&mut self, bindings: &RecordedBindings) -> Result<Arc<D3d12BindingVersion>> {
        let v = bindings.clone().downcast::<D3d12BindingVersion>().map_err(|_| Error::Value("Expected d3d12 bindings".into()))?;
        self.versions.push(v.clone());
        Ok(v)
    }

    fn emit(&mut self, list: &ID3D12GraphicsCommandList, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if !barriers.is_empty() {
            unsafe { list.ResourceBarrier(barriers) };
            self.barriers_emitted += barriers.len();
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
                let mips: Vec<u32> = match b.sub {
                    Sub::Whole => (0..d.mips).collect(),
                    Sub::Mip(m) => vec![m],
                };
                let mut befores = Vec::with_capacity(mips.len());
                for &m in &mips {
                    let m = m as usize;
                    let before = match d.current[m] {
                        Some(s) => s,
                        None => {
                            // The list's first barrier on this mip: the list starts from `tracked`.
                            d.first[m] = Some(tracked);
                            tracked
                        }
                    };
                    d.current[m] = Some(after);
                    befores.push(before);
                }
                if matches!(b.sub, Sub::Whole) && befores.iter().all(|s| *s == befores[0]) {
                    if befores[0] != after {
                        transitions(out, &d.resource, Sub::Whole, d.mips, d.slices, befores[0], after);
                    }
                } else {
                    for (&m, &before) in mips.iter().zip(&befores) {
                        if before != after {
                            transitions(out, &d.resource, Sub::Mip(m), d.mips, d.slices, before, after);
                        }
                    }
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
        // Dropped unsubmitted: nothing ran, the list goes back to the pool.
        if let Some(list) = self.list.take() {
            self.logical.release_list(list);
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
    match s.access {
        Access::ShaderRead | Access::Constant | Access::AccelRead if buffer => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        Access::ShaderRead | Access::Constant | Access::AccelRead => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        Access::Storage | Access::AccelWrite => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        Access::Indirect => D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        Access::CopySrc => D3D12_RESOURCE_STATE_COPY_SOURCE,
        Access::CopyDst => D3D12_RESOURCE_STATE_COPY_DEST,
        Access::ColorTarget => D3D12_RESOURCE_STATE_RENDER_TARGET,
        Access::DepthTarget => D3D12_RESOURCE_STATE_DEPTH_WRITE,
        Access::Common => D3D12_RESOURCE_STATE_COMMON,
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
        let mut out = Vec::new();
        for b in barriers {
            self.translate(b, &mut out);
        }
        self.emit(&list, &out);
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        let list = self.list()?;
        // What follows may reach resources through descriptor heaps, in whatever state the
        // access needs: decaying resources this list moved go back to COMMON, from which D3D12
        // promotes them on access. (Mips the list never moved are still in the state its
        // fix-ups give them, which its later barriers start from.)
        let mut out = Vec::new();
        for d in self.decaying.values_mut() {
            for m in 0..d.mips {
                if let Some(s) = d.current[m as usize].filter(|s| *s != D3D12_RESOURCE_STATE_COMMON) {
                    transitions(&mut out, &d.resource, Sub::Mip(m), d.mips, d.slices, s, D3D12_RESOURCE_STATE_COMMON);
                    d.current[m as usize] = Some(D3D12_RESOURCE_STATE_COMMON);
                }
            }
        }
        out.push(uav_barrier(None));
        self.emit(&list, &out);
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        let list = self.list()?;
        let logical = self.logical.clone();
        match op {
            Op::Dispatch { pipeline: p, bindings, groups: [x, y, z], push } => {
                let v = self.version(bindings)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, push, |l| unsafe { l.Dispatch(x, y, z) })?;
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push } => {
                let v = self.version(bindings)?;
                let args = buffer(args)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, push, |l| unsafe { l.ExecuteIndirect(&logical.dispatch_signature, 1, &args, offset, None, 0) })?;
            }
            Op::DispatchRays { pipeline: p, bindings, size, push } => {
                let v = self.version(bindings)?;
                let c = compute(p.as_ref() as &dyn Any)?;
                let desc = c.dispatch_rays_desc(size)?;
                let list4: ID3D12GraphicsCommandList4 = list.cast().map_err(|_| Error::Unsupported("ray tracing (ID3D12GraphicsCommandList4)".into()))?;
                c.record_into(&list, &v, push, |_| unsafe { list4.DispatchRays(&desc) })?;
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push } => {
                let v = self.version(bindings)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, push, |l| unsafe { l.DrawInstanced(vertices, instances, first_vertex, first_instance) })?;
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let v = self.version(bindings)?;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.draw_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, push, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
            Op::DispatchMesh { pipeline: p, bindings, groups: [x, y, z], push } => {
                let v = self.version(bindings)?;
                // Mesh pipelines exist only on devices whose command lists are ID3D12GraphicsCommandList6.
                let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(|_| Error::Unsupported("mesh shaders (ID3D12GraphicsCommandList6)".into()))?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, push, |_| unsafe { list6.DispatchMesh(x, y, z) })?;
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let v = self.version(bindings)?;
                let args = buffer(args)?;
                let count = count.map(|(c, o)| buffer(c).map(|c| (c, o))).transpose()?;
                let signature = logical.dispatch_mesh_signature(stride)?;
                compute(p.as_ref() as &dyn Any)?.record_into(&list, &v, push, |l| unsafe {
                    match &count {
                        Some((c, o)) => l.ExecuteIndirect(&signature, draw_count, &args, offset, c, *o),
                        None => l.ExecuteIndirect(&signature, draw_count, &args, offset, None, 0),
                    }
                })?;
            }
            Op::Clear { pipeline: p, color, depth } => compute(p.as_ref() as &dyn Any)?.record_clear(&list, color, depth)?,
            Op::Copy { src, dst, copy } => {
                let (src, dst) = (resource(src)?, resource(dst)?);
                unsafe { src.record_copy(&list, dst, *copy) };
            }
            Op::BuildTlas { tlas, instances } => {
                let (upload, blases) = acceleration_structure(tlas)?.record_build_tlas(&list, instances)?;
                self.keep.push(unknown(&upload)?);
                self.tlas_builds.push(blases);
            }
            Op::BuildBlas { blas, geometry } => {
                let scratch = acceleration_structure(blas)?.record_build_blas(&list, geometry)?;
                self.keep.push(unknown(&scratch)?);
            }
            // D3D12 textures need no initialisation (`needs_texture_init` is false).
            Op::InitTexture { .. } => {}
        }
        Ok(())
    }

    fn submit(mut self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool) -> Result<Arc<dyn FenceImpl>> {
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        let mut prefix = Vec::new();
        if full {
            push_unique_global_uav(&mut prefix);
        }
        // Decaying resources: COMMON now, to go to the state the list starts from (the fix-up's
        // `after`, or the `before` of the list's first barrier). Its `before` (the device state)
        // is what the last list left, which decayed since.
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
                _ => self.translate(b, &mut prefix),
            }
        }
        for (k, d) in &self.decaying {
            let t = targets.entry(*k).or_insert_with(|| d.fresh());
            for (target, first) in t.first.iter_mut().zip(&d.first) {
                if target.is_none() {
                    *target = *first;
                }
            }
        }
        for d in targets.values() {
            let uniform = d.first.iter().all(|s| *s == d.first[0]);
            match d.first[0] {
                Some(s) if uniform => transitions(&mut prefix, &d.resource, Sub::Whole, d.mips, d.slices, D3D12_RESOURCE_STATE_COMMON, s),
                _ => {
                    for (m, s) in d.first.iter().enumerate() {
                        if let Some(s) = s {
                            transitions(&mut prefix, &d.resource, Sub::Mip(m as u32), d.mips, d.slices, D3D12_RESOURCE_STATE_COMMON, *s);
                        }
                    }
                }
            }
            if d.dirty {
                prefix.push(uav_barrier(Some(&d.resource)));
            }
        }
        let mut record = |l: &ID3D12GraphicsCommandList| unsafe { l.ResourceBarrier(&prefix) };
        let value = self.logical.submit_list(list, if prefix.is_empty() { None } else { Some(&mut record) })?;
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
