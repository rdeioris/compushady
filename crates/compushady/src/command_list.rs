//! Command lists: many operations recorded and submitted as one unit, with the barriers between
//! them worked out from what each operation binds (spec
//! docs/superpowers/specs/2026-11-28-command-lists-design.md, §3 to §6).

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::{BarrierImpl, CommandListImpl, Op, RecordedBindings, ResourceImpl, SamplerImpl};
use crate::bindings::BindingTable;
use crate::fence::{Fence, GpuFuture};
use crate::tracker::{Access, Barrier, ListTracker, ResourceKey, Stages, State, Sub, Use};
use crate::{
    BindingClass, BlasGeometry, Compute, CopyRegion, DescriptorHeap, Device, DispatchMeshIndirect, DrawIndirect, Error, Rasterizer, RayTracer, Resource,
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
    resources: HashMap<ResourceKey, Arc<dyn ResourceImpl>>,
    /// Descriptor heaps of the recorded pipelines: told about the submission.
    heaps: Vec<DescriptorHeap>,
    /// Pipelines, binding versions, views and samplers, kept alive until the work completes.
    keep: Vec<Keep>,
    /// Operations recorded so far.
    ops: u64,
}

const _: () = {
    const fn send<T: Send>() {}
    send::<CommandList>();
};

impl Device {
    /// A new, empty command list.
    pub fn create_command_list(&self) -> Result<CommandList> {
        let inner = self.inner.create_command_list()?;
        Ok(CommandList { device: self.clone(), inner, tracker: ListTracker::new(), resources: HashMap::new(), heaps: Vec::new(), keep: Vec::new(), ops: 0 })
    }

    /// Submit `list`: the returned [`Fence`] completes when its work is done (and keeps what it
    /// uses alive until then). Lists run on the GPU in submission order.
    pub fn submit(&self, list: CommandList) -> Result<Fence> {
        if !list.device.same(self) {
            return Err(Error::Value("the command list was created by another device".into()));
        }
        let CommandList { inner, tracker, resources, heaps, keep: mut kept, .. } = list;
        let fence = {
            // Held across the backend submit: submissions and state updates happen in one order.
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let fix = state.fixups(&tracker);
            let resolved = resolve(&resources, &fix.barriers)?;
            let fence = inner.submit(&resolved, fix.full)?;
            state.commit(&tracker, fix.full);
            fence
        };
        for h in &heaps {
            h.track(&fence);
        }
        kept.extend(resources.into_values().map(keep));
        kept.extend(heaps.into_iter().map(|h| Arc::new(h) as Keep));
        Ok(Fence::new(fence, kept))
    }

    /// `submit` as a future.
    pub fn submit_async(&self, list: CommandList) -> GpuFuture {
        GpuFuture::from_result(self.submit(list))
    }
}

/// The barriers resolved to the resources the list holds.
fn resolve<'a>(resources: &'a HashMap<ResourceKey, Arc<dyn ResourceImpl>>, barriers: &[Barrier]) -> Result<Vec<BarrierImpl<'a>>> {
    barriers
        .iter()
        .map(|b| {
            let r = resources.get(&b.key).ok_or_else(|| Error::Backend("command list: a barrier on a resource the list does not hold".into()))?;
            Ok(BarrierImpl { resource: r.as_ref(), sub: b.sub, before: b.before, after: b.after })
        })
        .collect()
}

impl CommandList {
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
        let state = State { access, stages, dirty: false };
        if let Some(u) = uses.iter_mut().find(|u| u.key == key && u.sub == sub) {
            // One resource in two places of one operation: the writing access wins.
            if access.writes() && !u.state.access.writes() {
                u.state.access = access;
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
        let (rtv, dsv) = r.targets();
        for t in rtv {
            self.touch(uses, t, Access::ColorTarget, Stages::GRAPHICS);
        }
        if let Some(d) = dsv {
            self.touch(uses, d, Access::DepthTarget, Stages::GRAPHICS);
        }
    }

    fn resource_use(&mut self, uses: &mut Vec<Use>, r: &Resource, access: Access, stages: Stages) -> Result<()> {
        self.check_device(&r.device)?;
        self.touch(uses, &r.inner, access, stages);
        Ok(())
    }

    /// Keep a recorded pipeline alive and remember its heap.
    fn hold(&mut self, pipeline: Keep, bindings: Option<RecordedBindings>, samplers: &[Arc<dyn SamplerImpl>], heap: Option<&DescriptorHeap>) {
        self.keep.push(pipeline);
        if let Some(b) = bindings {
            self.keep.push(Arc::new(b));
        }
        self.keep.extend(samplers.iter().map(|s| keep(s.clone())));
        if let Some(h) = heap {
            if !self.heaps.iter().any(|known| Arc::ptr_eq(&known.inner, &h.inner)) {
                self.heaps.push(h.clone());
            }
        }
    }

    /// Record `op` after the barriers `uses` need. `fenced`: the pipeline reaches resources
    /// the tracker cannot see (a heap or bindless slots), so full barriers go around it.
    fn run(&mut self, uses: &[Use], fenced: bool, op: Op<'_>) -> Result<()> {
        let mut full = false;
        if fenced {
            self.tracker.full_barrier();
            // Before the first operation, the submit fix-ups emit it (the tracker's leading_full).
            if self.ops > 0 {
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
        self.ops += 1;
        if fenced {
            self.tracker.mark_unknown_after();
        }
        Ok(())
    }

    /// Run `c` on an `x * y * z` grid of thread groups.
    pub fn dispatch(&mut self, c: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.check_device(&c.device)?;
        c.check_push(push)?;
        let (bindings, table) = c.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::COMPUTE);
        let fenced = c.heap.is_some() || c.bindless > 0;
        self.run(&uses, fenced, Op::Dispatch { pipeline: &c.inner, bindings: &bindings, groups: [x, y, z], push })?;
        self.hold(keep(c.inner.clone()), Some(bindings), &c._samplers, c.heap.as_ref());
        Ok(())
    }

    /// Like `dispatch` but the group counts are read (3 x u32) from `args` at `offset`.
    pub fn dispatch_indirect(&mut self, c: &Compute, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.check_device(&c.device)?;
        c.check_indirect(args, offset, push)?;
        let (bindings, table) = c.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::COMPUTE);
        self.resource_use(&mut uses, args, Access::Indirect, Stages::INDIRECT)?;
        let fenced = c.heap.is_some() || c.bindless > 0;
        self.run(&uses, fenced, Op::DispatchIndirect { pipeline: &c.inner, bindings: &bindings, args: args.inner.as_ref(), offset, push })?;
        self.hold(keep(c.inner.clone()), Some(bindings), &c._samplers, c.heap.as_ref());
        Ok(())
    }

    /// Launch `x * y * z` rays.
    pub fn dispatch_rays(&mut self, rt: &RayTracer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.check_device(&rt.device)?;
        rt.check_push(push)?;
        let (bindings, table) = rt.snapshot();
        let mut uses = Vec::new();
        self.binding_uses(&mut uses, &table, Stages::RAY_TRACING);
        self.run(&uses, rt.heap.is_some(), Op::DispatchRays { pipeline: &rt.inner, bindings: &bindings, size: [x, y, z], push })?;
        self.hold(keep(rt.inner.clone()), Some(bindings), &rt._samplers, rt.heap.as_ref());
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
    pub fn draw(&mut self, r: &Rasterizer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        self.check_device(&r.device)?;
        r.check_vertex()?;
        r.check_push(push)?;
        let (bindings, uses) = self.draw_uses(r);
        let fenced = r.heap.is_some() || r.bindless > 0;
        self.run(&uses, fenced, Op::Draw { pipeline: &r.inner, bindings: &bindings, vertices, instances, first_vertex, first_instance, push })?;
        self.hold(keep(r.inner.clone()), Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Draw with arguments from a GPU buffer.
    pub fn draw_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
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
        self.hold(keep(r.inner.clone()), Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Run an `x * y * z` grid of amplification (or mesh) thread groups.
    pub fn dispatch_mesh(&mut self, r: &Rasterizer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.check_device(&r.device)?;
        r.check_mesh(x, y, z, push)?;
        let (bindings, uses) = self.draw_uses(r);
        let fenced = r.heap.is_some() || r.bindless > 0;
        self.run(&uses, fenced, Op::DispatchMesh { pipeline: &r.inner, bindings: &bindings, groups: [x, y, z], push })?;
        self.hold(keep(r.inner.clone()), Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Mesh dispatches with thread group counts from a GPU buffer.
    pub fn dispatch_mesh_indirect(&mut self, r: &Rasterizer, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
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
        self.hold(keep(r.inner.clone()), Some(bindings), &r._samplers, r.heap.as_ref());
        Ok(())
    }

    /// Clear the render targets of `r` to `color` and its depth target to 1.0.
    pub fn clear(&mut self, r: &Rasterizer, color: [f32; 4]) -> Result<()> {
        self.check_device(&r.device)?;
        let mut uses = Vec::new();
        self.target_uses(&mut uses, r);
        // No shader runs: the pipeline's heap or bindless slots are not involved.
        self.run(&uses, false, Op::Clear { pipeline: &r.inner, color, depth: 1.0 })?;
        self.hold(keep(r.inner.clone()), None, &[], None);
        Ok(())
    }

    /// GPU copy from `src` to `dst` (buffer to buffer, buffer to texture, texture to texture).
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &CopyRegion) -> Result<()> {
        self.check_device(&src.device)?;
        self.check_device(&dst.device)?;
        let resolved = src.check_copy(dst, region)?;
        let mut uses = Vec::new();
        self.resource_use(&mut uses, src, Access::CopySrc, Stages::TRANSFER)?;
        self.resource_use(&mut uses, dst, Access::CopyDst, Stages::TRANSFER)?;
        self.run(&uses, false, Op::Copy { src: src.inner.as_ref(), dst: dst.inner.as_ref(), copy: &resolved })
    }

    /// Rebuild `tlas` from `instances`.
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>]) -> Result<()> {
        self.check_device(&tlas.device)?;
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

// Creation-time work, recorded by the one-shot calls.
#[allow(dead_code)] // used once the one-shot calls go through command lists
impl CommandList {
    /// Build `blas` from `geometry` (the build at `Device::create_blas`).
    pub(crate) fn build_blas(&mut self, blas: &Arc<dyn ResourceImpl>, geometry: &[BlasGeometry<'_>]) -> Result<()> {
        let mut uses = Vec::new();
        self.touch(&mut uses, blas, Access::AccelWrite, Stages::ACCEL_BUILD);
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
        self.run(&uses, false, Op::BuildBlas { blas: blas.as_ref(), geometry: &list })
    }

    /// Initial layout and zero fill of a new texture.
    pub(crate) fn init_texture(&mut self, texture: &Arc<dyn ResourceImpl>) -> Result<()> {
        let mut uses = Vec::new();
        self.touch(&mut uses, texture, Access::CopyDst, Stages::TRANSFER);
        self.run(&uses, false, Op::InitTexture { texture: texture.as_ref() })
    }
}
