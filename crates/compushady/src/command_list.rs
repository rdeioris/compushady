//! Command lists: many operations recorded and submitted as one unit, with the barriers between
//! them worked out from what each operation binds (spec
//! docs/superpowers/specs/2026-11-28-command-lists-design.md, §3 to §6).

use std::any::Any;
use std::sync::Arc;

use crate::backend::{BarrierImpl, CommandListImpl, Op, RecordedBindings, ResourceImpl, SamplerImpl};
use crate::bindings::BindingTable;
use crate::copy::ResolvedCopy;
use crate::fence::{Fence, GpuFuture};
use crate::tracker::{Access, Barrier, DeviceState, KeyMap, ListTracker, ResourceKey, Stages, State, Sub, Use};
use crate::{
    BindingClass, Blas, BlasGeometry, Compute, CopyRegion, DescriptorHeap, Device, DispatchMeshIndirect, DrawIndirect, Error, HeapType, Rasterizer, RayTracer, Resource,
    Result, Tlas, TlasInstance, resource_key,
};

type Keep = Arc<dyn Any + Send + Sync>;

fn keep<T: ?Sized + Send + Sync + 'static>(a: Arc<T>) -> Keep {
    Arc::new(a)
}

/// GPU work recorded to be submitted at once with [`Device::submit`]. compushady inserts a
/// barrier only where two operations conflict, from what each one binds.
///
/// Each command uses the resources its pipeline is bound to when it is recorded (a later
/// `bind_*` only affects later commands). The list keeps everything it uses alive; dropping
/// it unsubmitted runs nothing.
pub struct CommandList {
    device: Device,
    inner: Box<dyn CommandListImpl>,
    tracker: ListTracker,
    /// Every resource (the texture, for mip views) the list touched, by tracker key.
    resources: KeyMap<ResourceKey, Arc<dyn ResourceImpl>>,
    /// Descriptor heaps of the recorded pipelines: told about the submission.
    heaps: Vec<DescriptorHeap>,
    /// Pipelines, binding versions, views and samplers, kept alive until the work completes.
    keep: Vec<Keep>,
    /// A backend call failed while recording: the backend list and the tracker may disagree,
    /// so nothing more can be recorded or submitted.
    poisoned: bool,
    /// The pipeline and binding version `hold` kept last (by address): repeating them keeps
    /// nothing new.
    last_held: (usize, usize),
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
        let inner = self.inner.create_command_list()?;
        Ok(CommandList { device: self.clone(), inner, tracker: ListTracker::new(), resources: KeyMap::default(), heaps: Vec::new(), keep: Vec::new(), poisoned: false, last_held: (0, 0) })
    }

    /// Submit `list`: the returned [`Fence`] completes when its work is done (and keeps what it
    /// uses alive until then). Lists run on the GPU in submission order.
    pub fn submit(&self, list: CommandList) -> Result<Fence> {
        self.submit_with(list, |_, _| Ok(()), |_| {})
    }

    /// `submit`, with `prepare` recording into the list and `finish` updating the device state
    /// under the device state lock (before the submit and after its commit): what `prepare`
    /// reads from the state is still true when the list runs.
    pub(crate) fn submit_with(&self, mut list: CommandList, prepare: impl FnOnce(&DeviceState, &mut CommandList) -> Result<()>, finish: impl FnOnce(&mut DeviceState)) -> Result<Fence> {
        if !list.device.same(self) {
            return Err(Error::Value("the command list was created by another device".into()));
        }
        list.usable()?;
        // Held across the backend submit: submissions and state updates happen in one order.
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        prepare(&state, &mut list)?;
        let CommandList { inner, tracker, resources, heaps, keep: mut kept, .. } = list;
        let fence = {
            let fix = state.fixups(&tracker);
            let resolved = resolve(&resources, &fix.barriers)?;
            let fence = inner.submit(&resolved, fix.full)?;
            state.commit(&tracker, fix.full);
            finish(&mut state);
            drop(state);
            fence
        };
        for h in &heaps {
            h.track(&fence);
        }
        kept.extend(resources.into_values().map(keep));
        kept.extend(heaps.into_iter().map(|h| Arc::new(h) as Keep));
        Ok(Fence::new(fence, kept, &self.waits))
    }

    /// `submit` as a future.
    pub fn submit_async(&self, list: CommandList) -> GpuFuture {
        GpuFuture::from_result(self.submit(list))
    }

    /// A one-shot call: `record` one operation in a new list and submit it.
    pub(crate) fn one_shot(&self, record: impl FnOnce(&mut CommandList) -> Result<()>) -> Result<Fence> {
        let mut list = self.create_command_list()?;
        record(&mut list)?;
        self.submit(list)
    }

    /// Wait for a synchronous one-shot call. Browsers cannot block: there the work is only queued
    /// (the queue runs it in order before any later readback).
    pub(crate) fn finish(fence: Fence) -> Result<()> {
        if cfg!(target_arch = "wasm32") { Ok(()) } else { fence.wait() }
    }
}

/// The barriers resolved to the resources the list holds.
fn resolve<'a>(resources: &'a KeyMap<ResourceKey, Arc<dyn ResourceImpl>>, barriers: &[Barrier]) -> Result<Vec<BarrierImpl<'a>>> {
    barriers
        .iter()
        .map(|b| {
            let r = resources.get(&b.key).ok_or_else(|| Error::Backend("command list: a barrier on a resource the list does not hold".into()))?;
            Ok(BarrierImpl { resource: r.as_ref(), sub: b.sub, before: b.before, after: b.after })
        })
        .collect()
}

impl CommandList {
    /// Fails once a backend error poisoned the list.
    fn usable(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Backend(POISONED.into()));
        }
        Ok(())
    }

    fn check_device(&self, device: &Device) -> Result<()> {
        if !self.device.same(device) {
            return Err(Error::Value("an object of another device in a command list".into()));
        }
        Ok(())
    }

    /// Add a use of `r` (`view_of` resolved to its texture and mip) to `uses`.
    fn touch(&mut self, uses: &mut Vec<Use>, r: &Arc<dyn ResourceImpl>, access: Access, stages: Stages) {
        let (target, sub) = match r.view_of() {
            Some((parent, mip)) => {
                // The view itself is what the backend binds: keep it too.
                self.keep.push(keep(r.clone()));
                (parent.clone(), Sub::Mip(mip))
            }
            None => (r.clone(), Sub::Whole),
        };
        let key = resource_key(&target);
        let state = State::new(access, stages);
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
            uses.push(Use { key, sub, mips: target.info().mips(), state });
        }
        self.resources.entry(key).or_insert(target);
    }

    /// The uses of a pipeline's bound resources (spec §5).
    fn binding_uses(&mut self, uses: &mut Vec<Use>, table: &BindingTable, stages: Stages) {
        for (class, _, r) in table.iter() {
            let access = match class {
                BindingClass::Cbv => Access::Constant,
                BindingClass::Srv if r.is_acceleration_structure() => Access::AccelRead,
                BindingClass::Srv => Access::ShaderRead,
                BindingClass::Uav => Access::Storage,
                BindingClass::Sampler => continue,
            };
            self.touch(uses, r, access, stages);
        }
    }

    fn target_uses(&mut self, uses: &mut Vec<Use>, r: &Rasterizer) {
        for t in &r.targets {
            self.touch(uses, t.backend_impl(), Access::ColorTarget, Stages::GRAPHICS);
        }
        if let Some(d) = &r.depth_target {
            self.touch(uses, d.backend_impl(), Access::DepthTarget, Stages::GRAPHICS);
        }
    }

    fn resource_use(&mut self, uses: &mut Vec<Use>, r: &Resource, access: Access, stages: Stages) -> Result<()> {
        self.check_device(&r.device)?;
        self.touch(uses, &r.inner, access, stages);
        Ok(())
    }

    /// Keep a recorded pipeline alive and remember its heap.
    fn hold<T: ?Sized + Send + Sync + 'static>(&mut self, pipeline: &Arc<T>, bindings: Option<RecordedBindings>, samplers: &[Arc<dyn SamplerImpl>], heap: Option<&DescriptorHeap>) {
        let held = (Arc::as_ptr(pipeline) as *const () as usize, bindings.as_ref().map_or(0, |b| Arc::as_ptr(b) as *const () as usize));
        // Operations repeating the last pipeline and binding version (its samplers are the
        // pipeline's) need nothing more kept.
        if held != self.last_held || held.1 == 0 {
            self.last_held = held;
            self.keep.push(keep(pipeline.clone()));
            if let Some(b) = bindings {
                self.keep.push(Arc::new(b));
            }
            self.keep.extend(samplers.iter().map(|s| keep(s.clone())));
        }
        if let Some(h) = heap
            && !self.heaps.iter().any(|known| Arc::ptr_eq(&known.inner, &h.inner))
        {
            self.heaps.push(h.clone());
        }
    }

    /// Record `op` after the barriers `uses` need. `fenced`: the pipeline reaches resources
    /// the tracker cannot see (a heap or bindless slots), so full barriers go around it.
    ///
    /// The tracker moves on before the backend calls, so any error from here on poisons the
    /// list (validation errors happen before and leave it usable).
    fn run(&mut self, uses: &[Use], fenced: bool, op: Op<'_>) -> Result<()> {
        let result = self.run_unchecked(uses, fenced, op);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn run_unchecked(&mut self, uses: &[Use], fenced: bool, op: Op<'_>) -> Result<()> {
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
        let rec = self.tracker.record(uses);
        if rec.full && !full {
            self.inner.full_barrier()?;
        }
        let resolved = resolve(&self.resources, &rec.barriers)?;
        if !resolved.is_empty() {
            self.inner.barriers(&resolved)?;
        }
        self.inner.record(op)?;
        if fenced {
            self.tracker.mark_unknown_after();
        }
        Ok(())
    }

    /// Run `c` on an `x * y * z` grid of thread groups.
    pub fn dispatch(&mut self, c: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&c.device)?;
        c.check_push(push)?;
        let (bindings, table) = c.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::COMPUTE);
        let fenced = c.heap.is_some() || c.bindless > 0;
        self.run(&uses, fenced, Op::Dispatch { pipeline: &c.inner, bindings: &bindings, groups: [x, y, z], push })?;
        self.hold(&c.inner, Some(bindings), &c._samplers, c.heap.as_ref());
        Ok(())
    }

    /// Like `dispatch` but the group counts are read (3 x u32) from `args` at `offset`.
    pub fn dispatch_indirect(&mut self, c: &Compute, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&c.device)?;
        c.check_indirect(args, offset, push)?;
        let (bindings, table) = c.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::COMPUTE);
        self.resource_use(&mut uses, args, Access::Indirect, Stages::INDIRECT)?;
        let fenced = c.heap.is_some() || c.bindless > 0;
        self.run(&uses, fenced, Op::DispatchIndirect { pipeline: &c.inner, bindings: &bindings, args: args.inner.as_ref(), offset, push })?;
        self.hold(&c.inner, Some(bindings), &c._samplers, c.heap.as_ref());
        Ok(())
    }

    /// Launch `x * y * z` rays.
    pub fn dispatch_rays(&mut self, rt: &RayTracer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&rt.device)?;
        // Feature checks before the tracker moves: a backend refusal would poison the list.
        if !self.device.capabilities().raytracing_pipeline {
            return Err(Error::Unsupported("ray tracing pipelines on this device".into()));
        }
        rt.check_push(push)?;
        let (bindings, table) = rt.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::RAY_TRACING);
        self.run(&uses, rt.heap.is_some(), Op::DispatchRays { pipeline: &rt.inner, bindings: &bindings, size: [x, y, z], push })?;
        self.hold(&rt.inner, Some(bindings), &rt._samplers, rt.heap.as_ref());
        Ok(())
    }

    /// The uses of a draw-like operation: bindings and targets.
    fn draw_uses(&mut self, r: &Rasterizer) -> (RecordedBindings, Vec<Use>) {
        let (bindings, table) = r.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::GRAPHICS);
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

    /// Draw `vertices` vertices (a triangle list) `instances` times, in a render pass of its own.
    /// On D3D12 `SV_VertexID`/`SV_InstanceID` do not include `first_vertex`/`first_instance`
    /// (see [`Rasterizer`]).
    pub fn draw(&mut self, r: &Rasterizer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        r.check_vertex()?;
        r.check_push(push)?;
        let (bindings, uses) = self.draw_uses(r);
        let fenced = r.heap.is_some() || r.bindless > 0;
        self.run(&uses, fenced, Op::Draw { pipeline: &r.inner, bindings: &bindings, vertices, instances, first_vertex, first_instance, push })?;
        self.hold(&r.inner, Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Draw with arguments from a GPU buffer. On D3D12 `SV_VertexID`/`SV_InstanceID` do not
    /// include the first vertex/instance of the arguments (see [`Rasterizer`]).
    pub fn draw_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        r.check_draw_indirect(&indirect, push)?;
        let (bindings, mut uses) = self.draw_uses(r);
        self.indirect_uses(&mut uses, indirect.args, indirect.count)?;
        let fenced = r.heap.is_some() || r.bindless > 0;
        self.run(
            &uses,
            fenced,
            Op::DrawIndirect {
                pipeline: &r.inner,
                bindings: &bindings,
                args: indirect.args.inner.as_ref(),
                offset: indirect.offset,
                draw_count: indirect.draw_count,
                stride: indirect.stride,
                count: indirect.count.map(|(c, o)| (c.inner.as_ref(), o)),
                push,
            },
        )?;
        self.hold(&r.inner, Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Run an `x * y * z` grid of amplification (or mesh) thread groups.
    pub fn dispatch_mesh(&mut self, r: &Rasterizer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        r.check_mesh(x, y, z, push)?;
        let (bindings, uses) = self.draw_uses(r);
        let fenced = r.heap.is_some() || r.bindless > 0;
        self.run(&uses, fenced, Op::DispatchMesh { pipeline: &r.inner, bindings: &bindings, groups: [x, y, z], push })?;
        self.hold(&r.inner, Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Mesh dispatches with thread group counts from a GPU buffer.
    pub fn dispatch_mesh_indirect(&mut self, r: &Rasterizer, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        r.check_mesh_indirect(&indirect, push)?;
        let (bindings, mut uses) = self.draw_uses(r);
        self.indirect_uses(&mut uses, indirect.args, indirect.count)?;
        let fenced = r.heap.is_some() || r.bindless > 0;
        self.run(
            &uses,
            fenced,
            Op::DispatchMeshIndirect {
                pipeline: &r.inner,
                bindings: &bindings,
                args: indirect.args.inner.as_ref(),
                offset: indirect.offset,
                draw_count: indirect.draw_count,
                stride: indirect.stride,
                count: indirect.count.map(|(c, o)| (c.inner.as_ref(), o)),
                push,
            },
        )?;
        self.hold(&r.inner, Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Clear the render targets of `r` to `color` and its depth target to 1.0.
    pub fn clear(&mut self, r: &Rasterizer, color: [f32; 4]) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        let mut uses = Vec::new();
        self.target_uses(&mut uses, r);
        // No shader runs: the pipeline's heap or bindless slots are not involved.
        self.run(&uses, false, Op::Clear { pipeline: &r.inner, color, depth: 1.0 })?;
        self.hold(&r.inner, None, &[], None);
        Ok(())
    }

    /// GPU copy from `src` to `dst` (buffer to buffer, buffer to texture, texture to texture).
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &CopyRegion) -> Result<()> {
        self.usable()?;
        self.check_device(&src.device)?;
        self.check_device(&dst.device)?;
        let resolved = src.check_copy(dst, region)?;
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
        let mut uses = Vec::new();
        if resource_key(&src.inner) == resource_key(&dst.inner) {
            // One use that reads and writes: two would order the read before the write.
            self.resource_use(&mut uses, src, Access::CopyWithin, Stages::TRANSFER)?;
        } else {
            self.resource_use(&mut uses, src, Access::CopySrc, Stages::TRANSFER)?;
            self.resource_use(&mut uses, dst, Access::CopyDst, Stages::TRANSFER)?;
        }
        self.run(&uses, false, Op::Copy { src: src.inner.as_ref(), dst: dst.inner.as_ref(), copy: &resolved })
    }

    /// Rebuild `tlas` from `instances`.
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>]) -> Result<()> {
        self.usable()?;
        self.check_device(&tlas.resource.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        for i in instances {
            self.check_device(&i.blas.device)?;
        }
        let list = tlas.instances_impl(instances)?;
        let mut uses = Vec::new();
        self.touch(&mut uses, &tlas.resource.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        for i in instances {
            self.touch(&mut uses, &i.blas.inner, Access::AccelRead, Stages::ACCEL_BUILD);
        }
        self.run(&uses, false, Op::BuildTlas { tlas: tlas.resource.inner.as_ref(), instances: &list })
    }

    /// Mark `resources` so that their next use waits for everything before it (an escape
    /// hatch; heap and bindless pipelines are already fenced automatically).
    pub fn barrier(&mut self, resources: &[&Resource]) -> Result<()> {
        self.usable()?;
        let mut keys = Vec::with_capacity(resources.len());
        for r in resources {
            self.check_device(&r.device)?;
            keys.push(match r.inner.view_of() {
                Some((parent, _)) => resource_key(parent),
                None => resource_key(&r.inner),
            });
        }
        self.tracker.barrier_on(&keys);
        Ok(())
    }

    /// Barriers the backend emitted so far (tests: Vulkan and D3D12 count them, other
    /// backends return 0).
    #[doc(hidden)]
    pub fn barrier_count(&self) -> usize {
        self.inner.debug_barrier_count()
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
            return Err(e);
        }
        Ok(())
    }

    /// Return `sub` of `r`, left in `from` by the submitted lists, to the state of a new
    /// resource before the present path reads it (see `CommandListImpl::settle`).
    pub(crate) fn settle(&mut self, r: &Resource, sub: Sub, from: State) -> Result<()> {
        self.usable()?;
        self.check_device(&r.device)?;
        let target = match r.inner.view_of() {
            Some((parent, _)) => parent.clone(),
            None => r.inner.clone(),
        };
        let result = self.inner.settle(target.as_ref(), sub, from);
        self.resources.entry(resource_key(&target)).or_insert(target);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Build `blas` from `geometry` (the build at `Device::create_blas`). Takes the core handle,
    /// which exists only once the BLAS is tracked (see `Device::track`).
    pub(crate) fn build_blas(&mut self, blas: &Blas, geometry: &[BlasGeometry<'_>]) -> Result<()> {
        self.usable()?;
        self.check_device(&blas.device)?;
        let mut uses = Vec::new();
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
        let list = crate::blas_geometry_impl(geometry);
        self.run(&uses, false, Op::BuildBlas { blas: blas.inner.as_ref(), geometry: &list })
    }

    /// Initial layout and zero fill of a new texture. Takes the core handle, which exists only
    /// once the texture is tracked (see `Device::track`).
    pub(crate) fn init_texture(&mut self, texture: &Resource) -> Result<()> {
        self.usable()?;
        let mut uses = Vec::new();
        self.resource_use(&mut uses, texture, Access::CopyDst, Stages::TRANSFER)?;
        self.run(&uses, false, Op::InitTexture { texture: texture.inner.as_ref() })
    }
}

#[cfg(test)]
mod tests {
    //! Recording logic against a fake backend (no GPU): poisoning and where full barriers go.
    use super::*;
    use crate::backend::{ComputeDescImpl, ComputeImpl, DeviceImpl, FenceImpl, HeapImpl, ResourceInfo, SignaledFence};
    use crate::{BackendKind, BufferDesc, Capabilities, ComputeDesc, DeviceInfo, HeapType, SamplerDesc, ShaderBinaryType, ShaderBlob, TextureDesc};
    use std::sync::Mutex;

    /// What the fake backend saw.
    #[derive(Default)]
    struct Log {
        records: usize,
        full_barriers: usize,
        /// `full` of each submit.
        submits: Vec<bool>,
        /// Fail the record call with this index.
        fail_record: Option<usize>,
    }

    struct FakeList(Arc<Mutex<Log>>);

    impl CommandListImpl for FakeList {
        fn barriers(&mut self, _barriers: &[BarrierImpl<'_>]) -> Result<()> {
            Ok(())
        }
        fn full_barrier(&mut self) -> Result<()> {
            self.0.lock().unwrap().full_barriers += 1;
            Ok(())
        }
        fn record(&mut self, _op: Op<'_>) -> Result<()> {
            let mut log = self.0.lock().unwrap();
            log.records += 1;
            if log.fail_record == Some(log.records - 1) {
                return Err(Error::Backend("fake record failure".into()));
            }
            Ok(())
        }
        fn submit(self: Box<Self>, _fixups: &[BarrierImpl<'_>], full: bool) -> Result<Arc<dyn FenceImpl>> {
            self.0.lock().unwrap().submits.push(full);
            Ok(Arc::new(SignaledFence))
        }
    }

    struct FakeResource(ResourceInfo);

    impl ResourceImpl for FakeResource {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn info(&self) -> &ResourceInfo {
            &self.0
        }
        fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
            unimplemented!()
        }
        fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
            unimplemented!()
        }
    }

    struct FakeCompute;

    impl ComputeImpl for FakeCompute {
        fn snapshot(&self) -> RecordedBindings {
            Arc::new(())
        }
        fn bind(&self, _class: BindingClass, _index: u32, _resource: &Arc<dyn ResourceImpl>) -> Result<()> {
            Ok(())
        }
    }

    struct FakeDevice {
        info: DeviceInfo,
        log: Arc<Mutex<Log>>,
    }

    impl DeviceImpl for FakeDevice {
        fn backend(&self) -> BackendKind {
            BackendKind::Vulkan
        }
        fn info(&self) -> &DeviceInfo {
            &self.info
        }
        fn capabilities(&self) -> Capabilities {
            Capabilities::default()
        }
        fn shader_binary_type(&self) -> ShaderBinaryType {
            ShaderBinaryType::Spirv
        }
        fn create_heap(&self, _heap_type: HeapType, _size: u64) -> Result<Arc<dyn HeapImpl>> {
            unimplemented!()
        }
        fn create_buffer(&self, desc: &BufferDesc, _heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
            let info = ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: desc.size, row_pitch: 0, heap_type: desc.heap_type };
            Ok(Arc::new(FakeResource(info)))
        }
        fn create_texture(&self, _desc: &TextureDesc, _heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
            unimplemented!()
        }
        fn create_sampler(&self, _desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
            unimplemented!()
        }
        fn create_compute(&self, _shader: &ShaderBlob, _desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
            Ok(Arc::new(FakeCompute))
        }
        fn create_command_list(&self) -> Result<Box<dyn CommandListImpl>> {
            Ok(Box::new(FakeList(self.log.clone())))
        }
    }

    fn fake(fail_record: Option<usize>) -> (Device, Arc<Mutex<Log>>) {
        let log = Arc::new(Mutex::new(Log { fail_record, ..Default::default() }));
        (Device::wrap(Arc::new(FakeDevice { info: DeviceInfo::default(), log: log.clone() })), log)
    }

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
}
