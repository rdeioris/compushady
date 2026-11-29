//! Command lists on Vulkan: one command buffer per list, the tracker's barriers as
//! `vkCmdPipelineBarrier`s with exact stage and access masks (spec §6), submitted with the
//! submit-time fix-ups in a second command buffer that runs first.

use std::any::Any;
use std::sync::Arc;

use ash::vk;

use super::compute::{VulkanBindingVersion, VulkanCompute};
use super::raytracing::{PendingBlases, RawBuffer, VulkanAccelerationStructure};
use super::resource::{VulkanResource, aspect};
use super::{ListPool, Logical, VulkanFence};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, Op, RecordedBindings, ResourceImpl};
use crate::tracker::{Access, Stages, State, Sub};
use crate::{Error, Result};

pub(crate) struct VulkanCommandList {
    logical: Arc<Logical>,
    /// `None` once submitted.
    list: Option<ListPool>,
    barriers_emitted: usize,
    /// Buffers the recorded work reads (TLAS instances, BLAS scratch): they go to the fence.
    keep: Vec<RawBuffer>,
    /// Binding versions the list recorded, stamped with the submission's timeline value so their
    /// sets are not reused before the work is done.
    versions: Vec<Arc<VulkanBindingVersion>>,
    /// The BLASes of each recorded TLAS build, handed to the TLAS at submit.
    tlas_builds: Vec<PendingBlases>,
}

impl VulkanCommandList {
    pub fn new(logical: Arc<Logical>) -> Result<Self> {
        let list = logical.begin_list()?;
        Ok(Self { logical, list: Some(list), barriers_emitted: 0, keep: Vec::new(), versions: Vec::new(), tlas_builds: Vec::new() })
    }

    fn cmd(&self) -> Result<vk::CommandBuffer> {
        self.list.as_ref().map(|l| l.cmd).ok_or_else(|| Error::Backend("command list already submitted".into()))
    }

    fn version(&mut self, bindings: &RecordedBindings) -> Result<vk::DescriptorSet> {
        let v = bindings.clone().downcast::<VulkanBindingVersion>().map_err(|_| Error::Value("Expected vulkan bindings".into()))?;
        let set = v.set;
        self.versions.push(v);
        Ok(set)
    }
}

impl Drop for VulkanCommandList {
    fn drop(&mut self) {
        // Dropped unsubmitted: nothing ran, the pool is reset when reused.
        if let Some(list) = self.list.take() {
            self.logical.release_list(list);
        }
    }
}

fn pipeline(p: &dyn Any) -> Result<&VulkanCompute> {
    p.downcast_ref::<VulkanCompute>().ok_or_else(|| Error::Value("Expected a vulkan pipeline".into()))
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
    out
}

/// The access mask of a single shader, indirect, transfer or acceleration structure access.
fn vk_access(access: Access) -> vk::AccessFlags {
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
        a => a.kinds().fold(vk::AccessFlags::empty(), |all, k| all | vk_access(k)),
    };
    let stages = vk_stages(logical, s.stages);
    if stages.is_empty() {
        return (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    }
    (stages, access)
}

/// Record the hazards and widenings among `barriers`, one `vkCmdPipelineBarrier` per stage
/// pair (images stay in GENERAL; state changes alone need nothing). Returns how many barriers
/// were emitted.
fn record_barriers(logical: &Logical, cmd: vk::CommandBuffer, barriers: &[BarrierImpl<'_>]) -> Result<usize> {
    type Group = (vk::PipelineStageFlags, vk::PipelineStageFlags, Vec<vk::MemoryBarrier<'static>>, Vec<vk::ImageMemoryBarrier<'static>>);
    let mut groups: Vec<Group> = Vec::new();
    let mut emitted = 0;
    for b in barriers.iter().filter(|b| b.hazard() || b.widens()) {
        let (src_stage, src_access) = vk_stage_access(logical, b.before);
        // A widening of the same access already reaches `before.stages`: only the new stages.
        let after = if !b.hazard() && b.before.access == b.after.access { State { stages: b.after.stages.minus(b.before.stages), ..b.after } } else { b.after };
        let (dst_stage, dst_access) = vk_stage_access(logical, after);
        let index = match groups.iter().position(|g| g.0 == src_stage && g.1 == dst_stage) {
            Some(i) => i,
            None => {
                groups.push((src_stage, dst_stage, Vec::new(), Vec::new()));
                groups.len() - 1
            }
        };
        let image = match b.resource.as_any().downcast_ref::<VulkanResource>() {
            Some(r) => r.image(),
            None => None,
        };
        match image {
            Some((image, format)) => {
                let (base, count) = match b.sub {
                    Sub::Whole => (0, vk::REMAINING_MIP_LEVELS),
                    Sub::Mip(m) => (m, 1),
                };
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect(format))
                    .base_mip_level(base)
                    .level_count(count)
                    .base_array_layer(0)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS);
                groups[index].3.push(
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range),
                );
            }
            None => groups[index].2.push(vk::MemoryBarrier::default().src_access_mask(src_access).dst_access_mask(dst_access)),
        }
        emitted += 1;
    }
    let d = &logical.device;
    for (src, dst, memory, images) in &groups {
        unsafe { d.cmd_pipeline_barrier(cmd, *src, *dst, vk::DependencyFlags::empty(), memory, &[], images) };
    }
    Ok(emitted)
}

impl CommandListImpl for VulkanCommandList {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
        let cmd = self.cmd()?;
        self.barriers_emitted += record_barriers(&self.logical, cmd, barriers)?;
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        let cmd = self.cmd()?;
        unsafe { super::full_barrier(&self.logical.device, cmd) };
        self.barriers_emitted += 1;
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        let cmd = self.cmd()?;
        let logical = self.logical.clone();
        let d = &logical.device;
        match op {
            Op::Dispatch { pipeline: p, bindings, groups, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_dispatch(d, cmd, set, groups, push);
            }
            Op::DispatchIndirect { pipeline: p, bindings, args, offset, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_dispatch_indirect(d, cmd, set, args, offset, push)?;
            }
            Op::DispatchRays { pipeline: p, bindings, size, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_dispatch_rays(d, cmd, set, size, push)?;
            }
            Op::Draw { pipeline: p, bindings, vertices, instances, first_vertex, first_instance, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_draw(d, cmd, set, vertices, instances, first_vertex, first_instance, push)?;
            }
            Op::DrawIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_draw_indirect(d, cmd, set, args, offset, draw_count, stride, count, push)?;
            }
            Op::DispatchMesh { pipeline: p, bindings, groups, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_dispatch_mesh(d, cmd, set, groups, push)?;
            }
            Op::DispatchMeshIndirect { pipeline: p, bindings, args, offset, draw_count, stride, count, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                let set = self.version(bindings)?;
                c.record_dispatch_mesh_indirect(d, cmd, set, args, offset, draw_count, stride, count, push)?;
            }
            Op::Clear { pipeline: p, color, depth } => pipeline(p.as_ref() as &dyn Any)?.record_clear(d, cmd, color, depth)?,
            Op::Copy { src, dst, copy } => resource(src)?.record_copy(d, cmd, dst, copy)?,
            Op::BuildTlas { tlas, instances } => {
                let (upload, blases) = acceleration_structure(tlas)?.record_build_tlas(cmd, instances)?;
                self.keep.push(upload);
                self.tlas_builds.push(blases);
            }
            Op::BuildBlas { blas, geometry } => {
                let scratch = acceleration_structure(blas)?.record_build_blas(cmd, geometry)?;
                self.keep.push(scratch);
            }
            Op::InitTexture { texture } => resource(texture)?.record_init(d, cmd)?,
        }
        Ok(())
    }

    fn submit(mut self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool) -> Result<Arc<dyn FenceImpl>> {
        let list = self.list.take().ok_or_else(|| Error::Backend("command list already submitted".into()))?;
        let logical = self.logical.clone();
        let needs_prefix = full || fixups.iter().any(|b| b.hazard() || b.widens());
        let mut prefix_result = Ok(0);
        let mut prefix = |d: &ash::Device, cmd: vk::CommandBuffer| {
            if full {
                unsafe { super::full_barrier(d, cmd) };
            }
            prefix_result = record_barriers(&logical, cmd, fixups);
        };
        let value = logical.submit_list(list, if needs_prefix { Some(&mut prefix) } else { None })?;
        prefix_result?;
        for v in self.versions.drain(..) {
            v.used_until(value);
        }
        // `Device::submit` holds the core's device state lock across this call (not only the
        // queue submission above), so hand-offs happen in submission order: the TLASes now reference
        // these BLASes, in recording order.
        for b in self.tlas_builds.drain(..) {
            b.apply();
        }
        Ok(Arc::new(VulkanFence { logical: self.logical.clone(), value, keep: std::mem::take(&mut self.keep) }))
    }

    fn debug_barrier_count(&self) -> usize {
        self.barriers_emitted
    }
}
