//! Command lists on Vulkan: one command buffer per list, the tracker's barriers as
//! `vkCmdPipelineBarrier`s with exact stage and access masks (spec §6), submitted with the
//! submit-time fix-ups in a second command buffer that runs first.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use super::compute::{Bound, VulkanBindingVersion, VulkanCompute};
use super::raytracing::{PendingBlases, PreparedBuild, RawBuffer, ScratchChunk, VulkanAccelerationStructure, record_builds};
use super::resource::{VulkanResource, aspect};
use super::render_pass::{self, PassTargets};
use super::{ListPool, Logical, VulkanFence};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, GroupCmd, Op, QueueIndex, RecordedBindings, RecordedImpl, RenderPassImpl, ResourceImpl};
use crate::scratch::ListScratch;
use crate::tracker::{Access, Stages, State, Sub, split};
use crate::{Error, Result};

pub(crate) struct VulkanCommandList {
    logical: Arc<Logical>,
    /// The physical queue the list is for: its pools and timeline values.
    queue: QueueIndex,
    /// `None` once submitted.
    list: Option<ListPool>,
    barriers_emitted: usize,
    /// `vkCmdBuildAccelerationStructuresKHR` calls recorded (tests).
    build_calls: usize,
    /// Buffers the recorded work reads (TLAS instances): they go to the fence.
    keep: Vec<RawBuffer>,
    /// Binding versions the list recorded, stamped with the submission's timeline value so their
    /// sets are not reused before the work is done.
    versions: Vec<Arc<VulkanBindingVersion>>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingBlases>,
    /// Scratch memory of the list's acceleration structure builds.
    accel_scratch: ListScratch<ScratchChunk>,
    /// Builds not recorded yet: consecutive builds go in one call (`flush_builds`).
    pending: Vec<PreparedBuild>,
    /// What the command buffer has bound: operations reusing a pipeline and its binding
    /// version skip binding them again.
    bound: Bound,
    /// Between `BeginRender` and `EndRender`: draws record into the open pass.
    in_pass: bool,
    /// The list's ticket in the AMD marker buffer (with VK_AMD_buffer_marker): its slot is the
    /// ticket modulo `MARKER_SLOTS`, and its end marker's value comes from it.
    marker_ticket: Option<u32>,
    /// The core's id of the list (`set_list_id`): its marker slot keeps it, so a loss names it.
    list_id: u64,
    /// Begun for reuse (SIMULTANEOUS_USE, a pool of its own): `finish` may keep it.
    reusable: bool,
}

impl VulkanCommandList {
    pub fn new(logical: Arc<Logical>, queue: QueueIndex, reusable: bool) -> Result<Self> {
        let list = logical.begin_list(queue, reusable)?;
        let accel_scratch = ListScratch::new(crate::scratch::cap(), logical.scratch_alignment.max(1));
        // A fresh slot, zeroed when the list starts: what it holds later is this list's.
        let marker_ticket = logical.markers.as_ref().and_then(|m| unsafe { m.begin(list.cmd) });
        Ok(Self {
            logical,
            queue,
            list: Some(list),
            barriers_emitted: 0,
            build_calls: 0,
            keep: Vec::new(),
            versions: Vec::new(),
            tlas_builds: Vec::new(),
            accel_scratch,
            pending: Vec::new(),
            bound: Bound::default(),
            in_pass: false,
            marker_ticket,
            list_id: 0,
            reusable,
        })
    }

    fn cmd(&self) -> Result<vk::CommandBuffer> {
        self.list.as_ref().map(|l| l.cmd).ok_or_else(|| Error::Backend("command list already submitted".into()))
    }

    /// Record the builds waiting to be merged into one call.
    fn flush_builds(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let cmd = self.cmd()?;
        self.build_calls += 1;
        record_builds(&self.logical, cmd, &mut self.pending)
    }

    /// The address of a scratch region for a build of `size` bytes; past the scratch cap, an
    /// acceleration-build barrier first.
    fn scratch_region(&mut self, size: u64) -> Result<u64> {
        let (logical, queue) = (self.logical.clone(), self.queue);
        let (chunk, offset, barrier) = self.accel_scratch.region(size, |n| logical.take_scratch(queue, n))?;
        let address = chunk.address + offset;
        if barrier {
            self.flush_builds()?;
            let cmd = self.cmd()?;
            let m = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR);
            let stage = vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
            unsafe { self.logical.device.cmd_pipeline_barrier(cmd, stage, stage, vk::DependencyFlags::empty(), &[m], &[], &[]) };
            self.barriers_emitted += 1;
        }
        Ok(address)
    }

    /// Record a build of clusters, or of a BLAS of them, and keep what the GPU reads for it.
    fn build_clusters(&mut self, build: super::clusters::ClusterBuild) -> Result<()> {
        let scratch = self.scratch_region(build.scratch_size)?;
        let cmd = self.cmd()?;
        build.record(&self.logical, cmd, scratch)?;
        self.keep.push(build.arguments);
        Ok(())
    }

    /// Bind `c` with its binding version `bindings` and the operation's dynamic offsets (unless the command buffer already has
    /// them), which the list stamps at submit.
    fn bind(&mut self, c: &VulkanCompute, cmd: vk::CommandBuffer, bindings: &RecordedBindings, offsets: &[u32]) -> Result<()> {
        let v = bindings.downcast_ref::<VulkanBindingVersion>().ok_or_else(|| Error::Value("Expected vulkan bindings".into()))?;
        c.bind_into(&self.logical.device, cmd, v, offsets, &mut self.bound);
        // One stamp per version is enough; a repeated version copies no `Arc`.
        if !self.versions.last().is_some_and(|last| std::ptr::eq(Arc::as_ptr(last), v)) {
            self.versions.push(bindings.clone().downcast::<VulkanBindingVersion>().map_err(|_| Error::Value("Expected vulkan bindings".into()))?);
        }
        Ok(())
    }
}

impl Drop for VulkanCommandList {
    fn drop(&mut self) {
        // Dropped unsubmitted: nothing ran, the pool is reset when reused and the scratch goes
        // back to the device (a submitted list gave it back in `submit`).
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        self.logical.give_back_scratch(self.queue, chunks, 0);
        if let Some(list) = self.list.take() {
            self.logical.release_list(self.queue, list);
        }
    }
}

/// A finished reusable list (spec 2026-12-02-reusable-command-lists §5.3): its command buffer,
/// begun with SIMULTANEOUS_USE in a pool of its own and ended once, executes again at every
/// submission, also while earlier submissions run (`ready` is always true: the Task 1 spike
/// measured no cost). What its commands use stays here until it drops: the TLAS instance
/// uploads, the binding versions (stamped at every submission), the scratch chunks (never back
/// in the pool while it lives) and the BLASes each TLAS build hands to its TLAS.
pub(crate) struct VulkanRecorded {
    logical: Arc<Logical>,
    /// The physical queue it is submitted on (the list's): `last` is that queue's value.
    queue: QueueIndex,
    /// `None` only while dropping.
    list: Option<ListPool>,
    keep: Vec<RawBuffer>,
    versions: Vec<Arc<VulkanBindingVersion>>,
    tlas_builds: Vec<PendingBlases>,
    accel_scratch: ListScratch<ScratchChunk>,
    marker_ticket: Option<u32>,
    list_id: u64,
    /// The timeline value of the last submission (0: none yet).
    last: AtomicU64,
}

impl RecordedImpl for VulkanRecorded {
    fn submit(&self, fixups: &[BarrierImpl<'_>], full: bool, waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        let list = self.list.as_ref().ok_or_else(|| Error::Backend("recorded list already dropped".into()))?;
        let logical = &self.logical;
        // As `VulkanCommandList::submit`: the list's trailing host barrier does not order later
        // device work, so hazards and widenings need the prefix too.
        let needs_prefix = full || fixups.iter().any(emits);
        let mut prefix_result = Ok(0);
        let mut prefix = |d: &ash::Device, cmd: vk::CommandBuffer| {
            if full {
                unsafe { super::full_barrier(d, cmd) };
            }
            prefix_result = record_barriers(logical, self.queue, cmd, fixups);
        };
        // The end marker is in the body; the slot is claimed again by every submission.
        let number = match (&logical.markers, self.marker_ticket) {
            (Some(m), Some(ticket)) => m.claim(ticket, self.list_id, self.queue, |v| !logical.value_done(self.queue, v)),
            _ => 0,
        };
        let value = match logical.submit_body(self.queue, list.cmd, if needs_prefix { Some(&mut prefix) } else { None }, waits) {
            Ok(value) => value,
            Err(e) => {
                if let (Some(m), Some(ticket)) = (&logical.markers, self.marker_ticket) {
                    m.abandon(ticket, number);
                }
                return Err(e);
            }
        };
        if let (Some(m), Some(ticket)) = (&logical.markers, self.marker_ticket) {
            m.submitted_at(ticket, number, value);
        }
        self.last.fetch_max(value, Ordering::AcqRel);
        prefix_result?;
        for v in &self.versions {
            v.used_until(self.queue, value);
        }
        // Under the core's device state lock, in submission order (see `VulkanCommandList::submit`).
        for b in &self.tlas_builds {
            b.clone().apply();
        }
        // The instance uploads stay here: the fence keeps the recorded list, which keeps them.
        Ok(Arc::new(VulkanFence { logical: logical.clone(), queue: self.queue, value, keep: Vec::new(), marker: self.marker_ticket.map(|t| (t, number)) }))
    }
}

impl Drop for VulkanRecorded {
    fn drop(&mut self) {
        // Everything goes with the last submission's value (0: never submitted, free at once).
        let last = *self.last.get_mut();
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        self.logical.give_back_scratch(self.queue, chunks, last);
        let keep = std::mem::take(&mut self.keep);
        if !keep.is_empty() && !self.logical.value_done(self.queue, last) {
            self.logical.retire(self.queue, last, keep);
        }
        if let Some(list) = self.list.take() {
            self.logical.release_body(self.queue, list, last);
        }
    }
}

fn pipeline(p: &dyn Any) -> Result<&VulkanCompute> {
    p.downcast_ref::<VulkanCompute>().ok_or_else(|| Error::Value("Expected a vulkan pipeline".into()))
}

fn queries(q: &dyn crate::backend::QueriesImpl) -> Result<&super::VulkanQueries> {
    q.as_any().downcast_ref::<super::VulkanQueries>().ok_or_else(|| Error::Value("Expected vulkan queries".into()))
}

fn timestamps(q: &dyn crate::backend::TimestampsImpl) -> Result<vk::QueryPool> {
    Ok(q.as_any().downcast_ref::<super::VulkanTimestamps>().ok_or_else(|| Error::Value("Expected vulkan timestamps".into()))?.pool)
}

fn resource(r: &dyn ResourceImpl) -> Result<&VulkanResource> {
    r.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))
}

fn acceleration_structure(r: &dyn ResourceImpl) -> Result<&VulkanAccelerationStructure> {
    r.as_any().downcast_ref::<VulkanAccelerationStructure>().ok_or_else(|| Error::Value("Expected a vulkan acceleration structure".into()))
}

/// Pipeline stages of tracker stages.
fn vk_stages(logical: &Logical, s: Stages) -> vk::PipelineStageFlags {
    let mut out = vk::PipelineStageFlags::empty();
    let has = |bit: Stages| s.0 & bit.0 != 0;
    if has(Stages::COMPUTE) {
        out |= vk::PipelineStageFlags::COMPUTE_SHADER;
    }
    if has(Stages::GRAPHICS) {
        out |= vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER;
        if logical.mesh.is_some() {
            out |= vk::PipelineStageFlags::TASK_SHADER_EXT | vk::PipelineStageFlags::MESH_SHADER_EXT;
        }
        // Where a pass's shading rate image is read.
        if logical.shading_rate.as_ref().is_some_and(|(_, l)| l.image) {
            out |= vk::PipelineStageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
        }
        // Where a pass's density map is read.
        if logical.density_map.is_some() {
            out |= vk::PipelineStageFlags::FRAGMENT_DENSITY_PROCESS_EXT;
        }
    }
    if has(Stages::RAY_TRACING) {
        out |= vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR;
    }
    if has(Stages::TRANSFER) {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    if has(Stages::ACCEL_BUILD) {
        out |= vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
    if has(Stages::INDIRECT) {
        out |= vk::PipelineStageFlags::DRAW_INDIRECT;
    }
    if has(Stages::HOST) {
        out |= vk::PipelineStageFlags::HOST;
    }
    if has(Stages::INDEX) {
        out |= vk::PipelineStageFlags::VERTEX_INPUT;
    }
    out
}

/// The access mask of a single shader, indirect, transfer or acceleration structure access.
fn vk_access(logical: &Logical, access: Access) -> vk::AccessFlags {
    match access {
        Access::ShaderRead => vk::AccessFlags::SHADER_READ,
        Access::Storage => vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        Access::Constant => vk::AccessFlags::UNIFORM_READ,
        Access::AccelRead => vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
        Access::AccelWrite => vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
        Access::Indirect => vk::AccessFlags::INDIRECT_COMMAND_READ,
        Access::CopySrc => vk::AccessFlags::TRANSFER_READ,
        Access::CopyDst => vk::AccessFlags::TRANSFER_WRITE,
        Access::CopyWithin => vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
        Access::Index => vk::AccessFlags::INDEX_READ,
        Access::Vertex => vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
        // Also a pass's density map: only the accesses of the extensions the device has.
        Access::ShadingRate => {
            let rate = if logical.shading_rate.as_ref().is_some_and(|(_, l)| l.image) { vk::AccessFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR } else { vk::AccessFlags::empty() };
            let density = if logical.density_map.is_some() { vk::AccessFlags::FRAGMENT_DENSITY_MAP_READ_EXT } else { vk::AccessFlags::empty() };
            rate | density
        }
        Access::ColorTarget | Access::DepthTarget | Access::Common | Access::Reads(_) => unreachable!("handled by vk_stage_access"),
    }
}

/// Stage and access masks of a tracked state.
fn vk_stage_access(logical: &Logical, s: State) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    if s.dirty {
        return (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    }
    let access = match s.access {
        Access::ColorTarget => {
            return (vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ);
        }
        Access::DepthTarget => {
            return (
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
        }
        Access::Common => return (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty()),
        // Reads of several kinds: every kind's access (each is supported by one of the stages).
        a => a.kinds().fold(vk::AccessFlags::empty(), |all, k| all | vk_access(logical, k)),
    };
    let stages = vk_stages(logical, s.stages);
    if stages.is_empty() {
        return (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    }
    (stages, access)
}

/// One tracker barrier as Vulkan sees it: its stage pair and a memory or image barrier.
enum VkBarrier {
    Memory(vk::MemoryBarrier<'static>),
    Image(vk::ImageMemoryBarrier<'static>),
}

/// `stage` masked to `supported`, the stages of the queue's family (spec
/// 2026-12-02-async-queues §6.2); ALL_COMMANDS when that empties it. When masking drops stages,
/// the access becomes MEMORY_READ | MEMORY_WRITE, which every stage supports.
fn masked(supported: vk::PipelineStageFlags, (stage, access): (vk::PipelineStageFlags, vk::AccessFlags)) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    let kept = stage & supported;
    if kept == stage {
        return (stage, access);
    }
    let memory = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    if kept.is_empty() { (vk::PipelineStageFlags::ALL_COMMANDS, memory) } else { (kept, memory) }
}

/// The barrier `b` on physical queue `queue` (spec 2026-12-02-async-queues §6.2). A `before`
/// another queue left (a fix-up whose holder is another queue) ran there: the core's semaphore
/// wait at ALL_COMMANDS orders it and makes its writes visible, so its stages are dropped and
/// the source becomes ALL_COMMANDS (this queue's own earlier work). Both sides are masked to
/// the family's stages.
fn vk_barrier(logical: &Logical, queue: QueueIndex, b: &BarrierImpl<'_>) -> (vk::PipelineStageFlags, vk::PipelineStageFlags, VkBarrier) {
    let supported = logical.queue(queue).stages;
    let (src_stage, src_access) = if b.holder != queue {
        (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE)
    } else {
        masked(supported, vk_stage_access(logical, b.before))
    };
    // A widening of the same access already reaches `before.stages`: only the new stages.
    let after = if !b.hazard() && b.before.access == b.after.access { State { stages: b.after.stages.minus(b.before.stages), ..b.after } } else { b.after };
    let (mut dst_stage, mut dst_access) = masked(supported, vk_stage_access(logical, after));
    // After an acceleration structure build, everything waits for it: NVIDIA 621.47 lets a ray
    // query read the structure as it was before the build when the barrier names only the
    // reading stage and acceleration structure access, and the command buffer has another
    // compute dispatch (tests/reusable_tlas.rs, write_while_in_flight_is_refused).
    if b.holder == queue && matches!(b.before.access, Access::AccelWrite) {
        dst_stage = vk::PipelineStageFlags::ALL_COMMANDS;
        dst_access |= vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    }
    let image = match b.resource.as_any().downcast_ref::<VulkanResource>() {
        Some(r) => r.image(),
        None => None,
    };
    let (old_layout, new_layout) = layouts(b);
    let (mut src_stage, mut src_access) = (src_stage, src_access);
    if old_layout != new_layout {
        // A transition is a write, after whatever used the image before and before whatever
        // uses it next: the state of a new resource names neither.
        if b.before.access == Access::Common {
            (src_stage, src_access) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::empty());
        }
        if b.after.access == Access::Common {
            (dst_stage, dst_access) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        }
    }
    let barrier = match image {
        Some((image, format)) => {
            let info = b.resource.info();
            let (base_mip, mip_count, base_layer, layer_count) = match b.sub {
                Sub::Whole => (0, vk::REMAINING_MIP_LEVELS, 0, vk::REMAINING_ARRAY_LAYERS),
                Sub::Sub(i) => {
                    // The plane is dropped: images stay in GENERAL, and the barrier takes the
                    // image's full aspect (depth and stencil, or every plane), so both planes of
                    // a mip and layer share one barrier.
                    let (mip, slice, _plane) = split(i, info.mips(), info.slices());
                    (mip, 1, slice, 1)
                }
            };
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspect(format))
                .base_mip_level(base_mip)
                .level_count(mip_count)
                .base_array_layer(base_layer)
                .layer_count(layer_count);
            VkBarrier::Image(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range),
            )
        }
        None => VkBarrier::Memory(vk::MemoryBarrier::default().src_access_mask(src_access).dst_access_mask(dst_access)),
    };
    (src_stage, dst_stage, barrier)
}

/// The layouts of the image of `b` before and after it: GENERAL both, except a target someone
/// else owns (`VulkanResource::layout_in`), which changes layout as it becomes a target or
/// stops being one.
fn layouts(b: &BarrierImpl<'_>) -> (vk::ImageLayout, vk::ImageLayout) {
    match b.resource.as_any().downcast_ref::<VulkanResource>() {
        Some(r) => (r.layout_in(b.before.access), r.layout_in(b.after.access)),
        None => (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL),
    }
}

/// Whether `b` records anything: a hazard, a widening or a layout transition (state changes
/// alone need nothing).
fn emits(b: &BarrierImpl<'_>) -> bool {
    if b.hazard() || b.widens() {
        return true;
    }
    let (old, new) = layouts(b);
    old != new
}

fn range_eq(a: &vk::ImageSubresourceRange, b: &vk::ImageSubresourceRange) -> bool {
    a.aspect_mask == b.aspect_mask && a.base_mip_level == b.base_mip_level && a.level_count == b.level_count && a.base_array_layer == b.base_array_layer && a.layer_count == b.layer_count
}

/// Record the hazards and widenings among `barriers`, one `vkCmdPipelineBarrier` per stage
/// pair (images stay in GENERAL, but the targets someone else owns; state changes alone need
/// nothing). Returns how many barriers were emitted.
/// On physical queue `queue`, whose family's stages they are masked to.
fn record_barriers(logical: &Logical, queue: QueueIndex, cmd: vk::CommandBuffer, barriers: &[BarrierImpl<'_>]) -> Result<usize> {
    let d = &logical.device;
    let relevant = barriers.iter().filter(|b| emits(b));
    // The common case, one barrier (an operation after another on the same resource): no
    // grouping.
    if let (Some(b), None) = (relevant.clone().next(), relevant.clone().nth(1)) {
        let (src, dst, barrier) = vk_barrier(logical, queue, b);
        unsafe {
            match &barrier {
                VkBarrier::Memory(m) => d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), std::slice::from_ref(m), &[], &[]),
                VkBarrier::Image(i) => d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &[], &[], std::slice::from_ref(i)),
            }
        }
        return Ok(1);
    }
    type Group = (vk::PipelineStageFlags, vk::PipelineStageFlags, Vec<vk::MemoryBarrier<'static>>, Vec<vk::ImageMemoryBarrier<'static>>);
    let mut groups: Vec<Group> = Vec::new();
    let mut emitted = 0;
    for b in relevant {
        let (src_stage, dst_stage, barrier) = vk_barrier(logical, queue, b);
        let index = match groups.iter().position(|g| g.0 == src_stage && g.1 == dst_stage) {
            Some(i) => i,
            None => {
                groups.push((src_stage, dst_stage, Vec::new(), Vec::new()));
                groups.len() - 1
            }
        };
        match barrier {
            VkBarrier::Image(i) => {
                // Two planes of one mip and layer give the same image barrier (full aspect):
                // one barrier with both access masks.
                let same = |e: &vk::ImageMemoryBarrier<'_>| e.image == i.image && range_eq(&e.subresource_range, &i.subresource_range);
                match groups[index].3.iter_mut().find(|e| same(e)) {
                    Some(e) => {
                        e.src_access_mask |= i.src_access_mask;
                        e.dst_access_mask |= i.dst_access_mask;
                        continue;
                    }
                    None => groups[index].3.push(i),
                }
            }
            VkBarrier::Memory(m) => {
                // A hundred BLASes read by one TLAS build: one barrier, not a hundred.
                if groups[index].2.iter().any(|e| e.src_access_mask == m.src_access_mask && e.dst_access_mask == m.dst_access_mask) {
                    continue;
                }
                groups[index].2.push(m)
            }
        }
        emitted += 1;
    }
    for (src, dst, memory, images) in &groups {
        unsafe { d.cmd_pipeline_barrier(cmd, *src, *dst, vk::DependencyFlags::empty(), memory, &[], images) };
    }
    Ok(emitted)
}

/// The attachments of a pass the core validated.
fn pass_targets(logical: &Logical, pass: &RenderPassImpl<'_>) -> Result<PassTargets> {
    let mut color = Vec::with_capacity(pass.color.len());
    let mut resolve = Vec::with_capacity(pass.color.len());
    for c in pass.color {
        let r = resource(&**c.view)?;
        let (view, format) = r.attachment_view()?;
        let (load, clear) = render_pass::color_load(c.load, format);
        color.push((view, format, load, render_pass::store_op(c.store), clear, r.target_layout()));
        let integer = c.view.info().texture.is_some_and(|t| t.format.is_integer());
        resolve.push(match c.resolve {
            Some(t) => {
                let t = resource(&**t)?;
                Some((t.attachment_view()?.0, t.target_layout(), integer))
            }
            None => None,
        });
    }
    let (depth, stencil) = match &pass.depth {
        Some(t) => {
            let r = resource(&**t.view)?;
            let (view, format) = r.attachment_view()?;
            let (load, stencil, clear) = render_pass::depth_load(t.load, t.stencil, format);
            (Some((view, format, load, render_pass::store_op(t.store), clear, r.target_layout())), stencil)
        }
        None => (None, None),
    };
    let depth_resolve = match pass.depth.as_ref().and_then(|d| d.resolve) {
        Some(t) => {
            let t = resource(&**t)?;
            Some((t.attachment_view()?.0, t.target_layout()))
        }
        None => None,
    };
    let density = pass
        .density_map
        .map(|map| {
            let map = resource(&**map)?;
            map.attachment_view().map(|(view, _)| (view, map.target_layout()))
        })
        .transpose()?;
    let tile = logical.shading_rate.as_ref().map_or(0, |(_, l)| l.image_tile_size);
    let shading_rate = pass.shading_rate.map(|image| resource(&**image)?.attachment_view().map(|(view, _)| (view, tile))).transpose()?;
    Ok(PassTargets { color, resolve, depth, depth_resolve, stencil, width: pass.width, height: pass.height, samples: pass.samples, views: pass.views, shading_rate, density })
}

impl CommandListImpl for VulkanCommandList {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
        if barriers.iter().any(emits) {
            self.flush_builds()?;
        }
        let cmd = self.cmd()?;
        self.barriers_emitted += record_barriers(&self.logical, self.queue, cmd, barriers)?;
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        self.flush_builds()?;
        let cmd = self.cmd()?;
        unsafe { super::full_barrier(&self.logical.device, cmd) };
        self.barriers_emitted += 1;
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        // Builds wait to be merged with the next ones; anything else records them first.
        if !matches!(op, Op::BuildBlas { .. } | Op::BuildTlas { .. } | Op::BuildTlasFrom { .. }) {
            self.flush_builds()?;
        }
        let cmd = self.cmd()?;
        match op {
            Op::Dispatch { pipeline: p, bindings, groups, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_dispatch(d, cmd, groups, push);
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_dispatch_indirect(d, cmd, args, offset, push)?;
            }
            Op::DispatchRays { pipeline: p, bindings, size, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_dispatch_rays(d, cmd, size, push)?;
            }
            Op::DispatchRaysIndirect { pipeline: p, bindings, args, offset, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_dispatch_rays_indirect(d, cmd, args, offset, push)?;
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push, offsets } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_draw(&self.logical.device, cmd, self.in_pass, vertices, instances, first_vertex, first_instance, push)?;
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_draw_indirect(d, cmd, self.in_pass, args, offset, draw_count, stride, count, push)?;
            }
            Op::DispatchMesh { pipeline: p, bindings, groups, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_dispatch_mesh(d, cmd, self.in_pass, groups, push)?;
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_dispatch_mesh_indirect(d, cmd, self.in_pass, args, offset, draw_count, stride, count, push)?;
            }
            Op::Clear { pipeline: p, color, depth } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                pipeline(p.as_ref() as &dyn Any)?.record_clear(d, cmd, color, depth)?;
            }
            Op::Copy { src, dst, copy } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                resource(src)?.record_copy(d, cmd, dst, copy)?;
            }
            Op::Resolve { src, dst } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                resource(src)?.record_resolve(d, cmd, dst)?;
            }
            Op::BuildTlas { tlas, instances, mode } => {
                let a = acceleration_structure(tlas)?;
                let scratch = self.scratch_region(a.scratch_size(mode))?;
                let (build, upload, blases) = a.prepare_build_tlas(instances, scratch, mode)?;
                self.pending.push(build);
                self.keep.push(upload);
                self.tlas_builds.push(blases);
            }
            Op::BuildTlasFrom { tlas, instances, mode } => {
                let a = acceleration_structure(tlas)?;
                let i = instances.as_any().downcast_ref::<super::raytracing::VulkanTlasInstances>().ok_or_else(|| Error::Value("expected vulkan TLAS instances".into()))?;
                let scratch = self.scratch_region(a.scratch_size(mode))?;
                self.pending.push(a.prepare_build_tlas_from(i, scratch, mode)?);
            }
            Op::WriteTlasTransforms { instances, src, offset, first, count } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                // The core tracks the instances' buffer (spec 2026-12-03-gpu-tlas-transforms,
                // Errata "Tracked, not fenced"): its memory barriers order the pass after earlier
                // builds that read the buffer (SHADER_READ at the build stage), and later builds
                // after it. Pending builds were flushed above, as for any command that isn't a
                // build.
                let i = instances.as_any().downcast_ref::<super::raytracing::VulkanTlasInstances>().ok_or_else(|| Error::Value("expected vulkan TLAS instances".into()))?;
                let src = resource(src)?.device_address()? + offset;
                let stride = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
                let dst = i.address() + stride * first as u64;
                let (layout, pipeline) = logical.transforms_pass()?;
                // (Its pipeline and push constants replace the ones bound.)
                self.bound = Bound::default();
                unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline) };
                // 64 transforms a group, 65535 groups a dispatch (the least every device takes).
                for at in (0..count).step_by(64 * 65535) {
                    let mut push = [0u8; 24];
                    push[0..8].copy_from_slice(&src.to_le_bytes());
                    push[8..16].copy_from_slice(&dst.to_le_bytes());
                    push[16..20].copy_from_slice(&at.to_le_bytes());
                    push[20..24].copy_from_slice(&count.to_le_bytes());
                    unsafe {
                        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                        d.cmd_dispatch(cmd, (count - at).min(64 * 65535).div_ceil(64), 1, 1);
                    }
                }
            }
            Op::BuildBlas { blas, geometry, mode } => {
                let a = acceleration_structure(blas)?;
                let scratch = self.scratch_region(a.scratch_size(mode))?;
                self.pending.push(a.prepare_build_blas(geometry, scratch, mode)?);
            }
            Op::BuildClusters { clusters, first, input, list } => {
                let c = clusters.as_any().downcast_ref::<super::clusters::VulkanClusters>().ok_or_else(|| Error::Value("expected vulkan Clusters".into()))?;
                self.build_clusters(c.prepare(first, &input, list)?)?;
            }
            Op::BuildClusterBlas { blas, refs } => {
                let b = blas.as_any().downcast_ref::<super::clusters::VulkanClusterBlas>().ok_or_else(|| Error::Value("expected a vulkan BLAS of clusters".into()))?;
                self.build_clusters(b.prepare(&refs)?)?;
            }
            Op::BuildMicromap { micromap, data, data_offset, triangles, triangles_offset } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let m = micromap.as_any().downcast_ref::<super::raytracing::VulkanMicromap>().ok_or_else(|| Error::Value("expected a vulkan Micromap".into()))?;
                let data = resource(data)?.device_address()? + data_offset;
                let triangles = resource(triangles)?.device_address()? + triangles_offset;
                let scratch = self.scratch_region(m.scratch_size(crate::BuildMode::Build))?;
                // Load-time work: fenced from everything around it rather than tracked by stage
                // (the micromap build stage is a synchronization2 stage).
                let cmd = self.cmd()?;
                unsafe { super::full_barrier(d, cmd) };
                m.record_build(cmd, data, triangles, scratch)?;
                unsafe { super::full_barrier(d, cmd) };
                self.barriers_emitted += 2;
            }
            Op::InitTexture { texture } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                resource(texture)?.record_init(d, cmd)?;
            }
            Op::BeginRender { pass } => {
                let logical = self.logical.clone();
                render_pass::begin(&logical, cmd, &pass_targets(&logical, pass)?)?;
                self.in_pass = true;
            }
            Op::EndRender => {
                let logical = self.logical.clone();
                render_pass::end(&logical, cmd);
                self.in_pass = false;
            }
            Op::SetViewport(v) => {
                let logical = self.logical.clone();
                let d = &logical.device;
                render_pass::set_viewport(d, cmd, &v);
            }
            Op::SetScissor(r) => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let rect = vk::Rect2D { offset: vk::Offset2D { x: r.x as i32, y: r.y as i32 }, extent: vk::Extent2D { width: r.width, height: r.height } };
                unsafe { d.cmd_set_scissor(cmd, 0, &[rect]) };
            }
            Op::ResetQuery { queries: q, index } => {
                let q = queries(q)?;
                unsafe { self.logical.device.cmd_reset_query_pool(cmd, q.pool, index, 1) };
            }
            Op::BeginQuery { queries: q, index } => {
                let q = queries(q)?;
                let flags = if q.precise && q.kind == crate::QueryKind::Occlusion { vk::QueryControlFlags::PRECISE } else { vk::QueryControlFlags::empty() };
                unsafe { self.logical.device.cmd_begin_query(cmd, q.pool, index, flags) };
            }
            // Vulkan itself writes one query a view of a multiview pass.
            Op::EndQuery { queries: q, index, .. } => {
                let q = queries(q)?;
                unsafe { self.logical.device.cmd_end_query(cmd, q.pool, index) };
            }
            Op::ResolveQueries { queries: q, first, count, dst, offset } => {
                let q = queries(q)?;
                let buffer = resource(dst)?.buffer().ok_or_else(|| Error::Value("resolve_queries writes into a Buffer".into()))?;
                let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
                unsafe { self.logical.device.cmd_copy_query_pool_results(cmd, q.pool, first, count, buffer, offset, q.kind.result_size(), flags) };
            }
            Op::SetDepthBounds(min, max) => {
                let logical = self.logical.clone();
                unsafe { logical.device.cmd_set_depth_bounds(cmd, min, max) };
            }
            Op::SetBlendConstant(c) => {
                let logical = self.logical.clone();
                let d = &logical.device;
                unsafe { d.cmd_set_blend_constants(cmd, &c) };
            }
            Op::SetShadingRate(rate) => {
                let logical = self.logical.clone();
                render_pass::set_shading_rate(&logical, cmd, rate, false);
            }
            Op::SetIndexBuffer { buffer, offset, format } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let b = resource(buffer)?.buffer().ok_or_else(|| Error::Value("the index buffer must be a Buffer".into()))?;
                unsafe { d.cmd_bind_index_buffer(cmd, b, offset, render_pass::index_type(format)) };
            }
            Op::SetVertexBuffer { slot, buffer, offset } => {
                let logical = self.logical.clone();
                let b = resource(buffer)?.buffer().ok_or_else(|| Error::Value("a vertex buffer must be a Buffer".into()))?;
                unsafe { logical.device.cmd_bind_vertex_buffers(cmd, slot, &[b], &[offset]) };
            }
            Op::DrawIndexed { pipeline: p, bindings, indices, instances, first_index, base_vertex, first_instance, push, offsets } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_draw_indexed(&self.logical.device, cmd, indices, instances, first_index, base_vertex, first_instance, push);
            }
            Op::DrawIndexedIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                let logical = self.logical.clone();
                let d = &logical.device;
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings, offsets)?;
                c.record_draw_indexed_indirect(d, cmd, args, offset, draw_count, stride, count, push)?;
            }
        }
        Ok(())
    }

    fn submit(mut self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool, waits: &[crate::backend::Wait]) -> Result<Arc<dyn FenceImpl>> {
        self.flush_builds()?;
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        let logical = self.logical.clone();
        let queue = self.queue;
        let needs_prefix = full || fixups.iter().any(emits);
        let mut prefix_result = Ok(0);
        let mut prefix = |d: &ash::Device, cmd: vk::CommandBuffer| {
            if full {
                unsafe { super::full_barrier(d, cmd) };
            }
            prefix_result = record_barriers(&logical, queue, cmd, fixups);
        };
        // The scratch leaves the list here: free once the timeline reaches the submission's value.
        // A failed `vkQueueSubmit` (device lost) may leave work running and gives no value to
        // wait on: the chunks stay in the pool, never reused, until the device drops.
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        let number = match (&logical.markers, self.marker_ticket) {
            (Some(m), Some(ticket)) => unsafe { m.end(list.cmd, ticket, self.list_id, self.queue) },
            _ => 0,
        };
        let value = match logical.submit_list(self.queue, list, if needs_prefix { Some(&mut prefix) } else { None }, waits) {
            Ok(value) => value,
            Err(e) => {
                if let (Some(m), Some(ticket)) = (&logical.markers, self.marker_ticket) {
                    m.abandon(ticket, number);
                }
                self.logical.give_back_scratch(self.queue, chunks, crate::scratch::NEVER);
                return Err(e);
            }
        };
        self.logical.give_back_scratch(self.queue, chunks, value);
        prefix_result?;
        for v in self.versions.drain(..) {
            v.used_until(self.queue, value);
        }
        // `Device::submit` holds the core's device state lock across this call (not only the
        // queue submission above), so hand-offs happen in submission order: the TLASes now reference
        // these BLASes, in recording order.
        for b in self.tlas_builds.drain(..) {
            b.apply();
        }
        Ok(Arc::new(VulkanFence { logical: self.logical.clone(), queue: self.queue, value, keep: std::mem::take(&mut self.keep), marker: self.marker_ticket.map(|t| (t, number)) }))
    }

    /// Spec 2026-12-02-reusable-command-lists §5.3: the recorded command buffer, ended once, with
    /// what its commands use, kept until the recorded list drops.
    fn finish(mut self: Box<Self>) -> Result<Option<Box<dyn RecordedImpl>>> {
        if !self.reusable {
            return Ok(None);
        }
        // The merged builds go in before the end (review I-8).
        self.flush_builds()?;
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        // The end marker is recorded once; every submission claims the slot again.
        if let (Some(m), Some(ticket)) = (&self.logical.markers, self.marker_ticket) {
            unsafe { m.record_end(list.cmd, ticket) };
        }
        if let Err(e) = self.logical.end_body(&list) {
            // Dropped as an unsubmitted list: its pool is reset when reused.
            self.list = Some(list);
            return Err(e);
        }
        Ok(Some(Box::new(VulkanRecorded {
            logical: self.logical.clone(),
            queue: self.queue,
            list: Some(list),
            keep: std::mem::take(&mut self.keep),
            versions: std::mem::take(&mut self.versions),
            tlas_builds: std::mem::take(&mut self.tlas_builds),
            accel_scratch: std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)),
            marker_ticket: self.marker_ticket,
            list_id: self.list_id,
            last: AtomicU64::new(0),
        })))
    }

    fn debug_barrier_count(&self) -> usize {
        self.barriers_emitted
    }

    fn debug_build_calls(&self) -> usize {
        self.build_calls
    }

    fn debug_scratch_bytes(&self) -> u64 {
        self.accel_scratch.held()
    }

    fn set_list_id(&mut self, id: u64) {
        self.list_id = id;
    }

    fn set_label(&mut self, label: &str) {
        if let Some(list) = &self.list {
            self.logical.name(list.cmd, label);
            self.logical.name(list.prefix, &format!("{label} (fix-ups)"));
        }
        self.logical.names_used.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn debug_validation_error(&mut self, r: &dyn ResourceImpl) -> Result<()> {
        let buffer = resource(r)?.buffer().ok_or_else(|| Error::Value("debug_validation_error needs a buffer".into()))?;
        let cmd = self.cmd()?;
        // VUID-vkCmdFillBuffer-dstOffset-00025: the offset must be a multiple of 4. Never submitted.
        unsafe { self.logical.device.cmd_fill_buffer(cmd, buffer, 1, 4, 0) };
        Ok(())
    }

    fn debug_sync_hazard(&mut self, r: &dyn ResourceImpl) -> Result<()> {
        let buffer = resource(r)?.buffer().ok_or_else(|| Error::Value("debug_sync_hazard needs a buffer".into()))?;
        let cmd = self.cmd()?;
        // SYNC-HAZARD-WRITE-AFTER-WRITE: the same 4 bytes filled twice with no barrier. Never
        // submitted.
        unsafe {
            self.logical.device.cmd_fill_buffer(cmd, buffer, 0, 4, 0);
            self.logical.device.cmd_fill_buffer(cmd, buffer, 0, 4, 1);
        }
        Ok(())
    }

    fn debug_group(&mut self, cmd: GroupCmd<'_>) -> Result<()> {
        let logical = self.logical.clone();
        // Nothing to record: no labels and no breadcrumbs (review M-8 of Task 3).
        if logical.debug_utils.is_none() && logical.markers.is_none() {
            return Ok(());
        }
        // After the builds recorded before it: a label must cover them, and a marker must not
        // be reached before them.
        self.flush_builds()?;
        let cmdbuf = self.cmd()?;
        if let Some(du) = logical.debug_utils.as_ref() {
            let label = |name: &str| std::ffi::CString::new(name.replace('\0', " ")).unwrap_or_default();
            unsafe {
                match cmd {
                    GroupCmd::Push { name, .. } => du.cmd_begin_debug_utils_label(cmdbuf, &vk::DebugUtilsLabelEXT::default().label_name(&label(name))),
                    GroupCmd::Pop { .. } => du.cmd_end_debug_utils_label(cmdbuf),
                    GroupCmd::Marker { name, .. } => du.cmd_insert_debug_utils_label(cmdbuf, &vk::DebugUtilsLabelEXT::default().label_name(&label(name))),
                }
            }
        }
        let seq = match cmd {
            GroupCmd::Push { seq, .. } | GroupCmd::Pop { seq } | GroupCmd::Marker { seq, .. } => seq,
        };
        // The number, once the work recorded before it is done.
        match (&logical.markers, self.marker_ticket) {
            (Some(super::Markers::Amd { loader, buffer, .. }), Some(ticket)) => unsafe {
                loader.cmd_write_buffer_marker(cmdbuf, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *buffer, 4 * (ticket % super::MARKER_SLOTS) as u64, seq)
            },
            (Some(super::Markers::Nv { loader }), _) => unsafe { loader.cmd_set_checkpoint(cmdbuf, seq as usize as *const std::ffi::c_void) },
            _ => {}
        }
        Ok(())
    }

    fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
        self.flush_builds()?;
        let pool = timestamps(q)?;
        let cmd = self.cmd()?;
        let d = &self.logical.device;
        // Reset right before every write (Q3): the caller never resets, and the slot is
        // available again for any later copy of the same queue (query commands run in
        // submission order).
        unsafe {
            d.cmd_reset_query_pool(cmd, pool, index, 1);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, index);
        }
        Ok(())
    }

    fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[crate::backend::TimestampRun], dst: &dyn ResourceImpl) -> Result<()> {
        self.flush_builds()?;
        let pool = timestamps(q)?;
        let buffer = resource(dst)?.buffer().ok_or_else(|| Error::Value("resolve_timestamps writes into a Buffer".into()))?;
        let cmd = self.cmd()?;
        let d = &self.logical.device;
        for run in runs {
            let n = run.slots.end - run.slots.start;
            unsafe {
                if run.written {
                    d.cmd_copy_query_pool_results(cmd, pool, run.slots.start, n, buffer, run.offset, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
                } else {
                    // Never a copy of a slot that may never become available (Q2).
                    d.cmd_fill_buffer(cmd, buffer, run.offset, 8 * n as u64, 0);
                }
            }
        }
        Ok(())
    }

    #[allow(private_interfaces)]
    fn settle(&mut self, resource: &dyn ResourceImpl, sub: Sub, from: State, holder: crate::backend::QueueIndex) -> Result<()> {
        // Nothing to return to (Vulkan states do not persist), but the builds come first.
        self.flush_builds()?;
        // But a target someone else owns, left as a target: to GENERAL, where the state of a
        // new resource has it (the present path reads it there).
        let b = BarrierImpl { resource, sub, before: from, after: State::COMMON, holder };
        let (old, new) = layouts(&b);
        if old != new {
            let cmd = self.cmd()?;
            self.barriers_emitted += record_barriers(&self.logical, self.queue, cmd, &[b])?;
        }
        Ok(())
    }
}
