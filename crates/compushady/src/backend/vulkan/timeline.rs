//! Shared timeline fences: timeline semaphores with an exportable handle type
//! (`VK_KHR_external_semaphore_win32` or `_fd`), or imported from another device's handle
//! (a Vulkan semaphore, a D3D12 or D3D11 fence).

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

use super::{Logical, submit_err, vkerr};
use crate::backend::{QueueIndex, TimelineImpl};
use crate::{Error, Result};

/// The device extension shared fence handles come from.
#[cfg(windows)]
pub(crate) const SEMAPHORE_EXTENSION: &std::ffi::CStr = ash::khr::external_semaphore_win32::NAME;
#[cfg(not(windows))]
pub(crate) const SEMAPHORE_EXTENSION: &std::ffi::CStr = ash::khr::external_semaphore_fd::NAME;

pub(crate) struct VulkanTimeline {
    logical: Arc<Logical>,
    semaphore: vk::Semaphore,
    /// The handle type exports use (empty for an import: export the original instead).
    export: vk::ExternalSemaphoreHandleTypeFlags,
    /// A queue waited for or signaled it: dropping waits for the queues first.
    queued: AtomicBool,
}

/// The external features of timeline semaphores of `handle_type` on the device.
fn features(l: &Logical, handle_type: vk::ExternalSemaphoreHandleTypeFlags) -> vk::ExternalSemaphoreFeatureFlags {
    let mut timeline = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(handle_type).push_next(&mut timeline);
    let mut props = vk::ExternalSemaphoreProperties::default();
    unsafe { l.instance.instance.get_physical_device_external_semaphore_properties(l.physical, &info, &mut props) };
    props.external_semaphore_features
}

/// The handle types an import takes, by `SHARED_FENCE_*` value.
fn import_type(l: &Logical, handle_type: u32) -> Result<vk::ExternalSemaphoreHandleTypeFlags> {
    let known: &[u32] = if cfg!(windows) { &[crate::SHARED_FENCE_OPAQUE_WIN32, crate::SHARED_FENCE_D3D12_FENCE] } else { &[crate::SHARED_FENCE_OPAQUE_FD] };
    if !known.contains(&handle_type) {
        return Err(Error::Unsupported(format!("importing a shared fence of handle type {handle_type:#x} on Vulkan here")));
    }
    let t = vk::ExternalSemaphoreHandleTypeFlags::from_raw(handle_type);
    if !features(l, t).contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE) {
        return Err(Error::Unsupported(format!("the Vulkan driver imports no timeline semaphores of handle type {handle_type:#x}")));
    }
    Ok(t)
}

impl VulkanTimeline {
    fn semaphore(l: &Logical, initial: u64, export: vk::ExternalSemaphoreHandleTypeFlags) -> Result<vk::Semaphore> {
        let mut timeline = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(initial);
        let mut exported = vk::ExportSemaphoreCreateInfo::default().handle_types(export);
        let mut info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline);
        if !export.is_empty() {
            info = info.push_next(&mut exported);
        }
        unsafe { l.device.create_semaphore(&info, None) }.map_err(vkerr)
    }

    pub fn create(logical: Arc<Logical>, initial: u64) -> Result<Self> {
        let exportable = |t| features(&logical, t).contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);
        // On Windows a D3D12 fence where the driver exports one: D3D12 and D3D11 open it.
        let candidates: &[vk::ExternalSemaphoreHandleTypeFlags] = if cfg!(windows) {
            &[vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE, vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32]
        } else {
            &[vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD]
        };
        let export = candidates.iter().copied().find(|t| exportable(*t)).ok_or_else(|| Error::Unsupported("the Vulkan driver exports no timeline semaphores".into()))?;
        let semaphore = Self::semaphore(&logical, initial, export)?;
        Ok(Self { logical, semaphore, export, queued: AtomicBool::new(false) })
    }

    /// # Safety
    /// `shared.handle` is an open handle of a timeline fence of this physical device.
    pub unsafe fn import(logical: Arc<Logical>, shared: &crate::SharedFence) -> Result<Self> {
        let t = import_type(&logical, shared.handle_type)?;
        let semaphore = Self::semaphore(&logical, 0, vk::ExternalSemaphoreHandleTypeFlags::empty())?;
        #[cfg(windows)]
        let imported = {
            let info = vk::ImportSemaphoreWin32HandleInfoKHR::default().semaphore(semaphore).handle_type(t).handle(shared.handle as usize as vk::HANDLE);
            unsafe { ash::khr::external_semaphore_win32::Device::new(&logical.instance.instance, &logical.device).import_semaphore_win32_handle(&info) }
        };
        #[cfg(not(windows))]
        let imported = {
            // Vulkan takes the descriptor over when the import succeeds.
            let info = vk::ImportSemaphoreFdInfoKHR::default().semaphore(semaphore).handle_type(t).fd(shared.handle as i32);
            unsafe { ash::khr::external_semaphore_fd::Device::new(&logical.instance.instance, &logical.device).import_semaphore_fd(&info) }
        };
        if let Err(e) = imported {
            unsafe { logical.device.destroy_semaphore(semaphore, None) };
            return Err(Error::Value(format!("unable to import the shared fence: {e}")));
        }
        Ok(Self { logical, semaphore, export: vk::ExternalSemaphoreHandleTypeFlags::empty(), queued: AtomicBool::new(false) })
    }

    /// `t`, which must be a Vulkan one; marked as used by a queue.
    fn queued(t: &dyn TimelineImpl) -> Result<vk::Semaphore> {
        let t = t.as_any().downcast_ref::<Self>().ok_or_else(|| Error::Value("a shared fence of another backend".into()))?;
        t.queued.store(true, Ordering::Relaxed);
        Ok(t.semaphore)
    }
}

impl Drop for VulkanTimeline {
    fn drop(&mut self) {
        // A pending submission may still wait for or signal it.
        if self.queued.load(Ordering::Relaxed) {
            self.logical.wait_idle_all_for(self.semaphore);
        }
        unsafe { self.logical.device.destroy_semaphore(self.semaphore, None) };
    }
}

impl TimelineImpl for VulkanTimeline {
    fn completed(&self) -> Result<u64> {
        unsafe { self.logical.device.get_semaphore_counter_value(self.semaphore) }.map_err(vkerr)
    }

    fn signal(&self, value: u64) -> Result<()> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(value);
        unsafe { self.logical.device.signal_semaphore(&info) }.map_err(vkerr)
    }

    fn wait(&self, value: u64, timeout_ns: u64) -> Result<bool> {
        let semaphores = [self.semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        match unsafe { self.logical.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(vkerr(e)),
        }
    }

    fn export_shared(&self) -> Result<crate::SharedFence> {
        if self.export.is_empty() {
            return Err(Error::Unsupported("exporting an imported shared fence on Vulkan (export the original)".into()));
        }
        #[cfg(windows)]
        let handle = {
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default().semaphore(self.semaphore).handle_type(self.export);
            unsafe { ash::khr::external_semaphore_win32::Device::new(&self.logical.instance.instance, &self.logical.device).get_semaphore_win32_handle(&info) }.map_err(vkerr)? as usize as u64
        };
        #[cfg(not(windows))]
        let handle = {
            let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(self.semaphore).handle_type(self.export);
            unsafe { ash::khr::external_semaphore_fd::Device::new(&self.logical.instance.instance, &self.logical.device).get_semaphore_fd(&info) }.map_err(vkerr)? as u64
        };
        Ok(crate::SharedFence { version: crate::SHARED_FENCE_VERSION, handle_type: self.export.as_raw(), handle })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Logical {
    /// Queue `q`'s later submissions wait on the GPU for `fence` to reach `value`: an empty
    /// batch waits for it and signals the queue's timeline, which the next submission waits for
    /// (as after a sparse binding; a semaphore wait orders only its own batch).
    pub(crate) fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let semaphore = VulkanTimeline::queued(fence)?;
        let queue = self.queue(q);
        let own = queue.timeline.ok_or_else(|| Error::Unsupported("shared fences without timeline semaphores".into()))?;
        let _queue = queue.lock_cmd();
        let mut inflight = queue.inflight.lock().unwrap();
        let next = inflight.value + 1;
        let mut waits = vec![semaphore];
        let mut wait_values = vec![value];
        if let Some(v) = inflight.sparse_wait {
            waits.push(own);
            wait_values.push(v);
        }
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let signals = [own];
        let signal_values = [next];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
        let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values)];
        {
            let _q = self.queue_lock_for(queue.queue);
            unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }.map_err(submit_err)?;
        }
        inflight.value = next;
        inflight.sparse_wait = Some(next);
        inflight.external.push((next, semaphore, value));
        Ok(())
    }

    /// An empty batch on queue `q` that signals `fence` to `value` once the work submitted
    /// before it is done (a signal's first scope is every earlier submission of the queue).
    pub(crate) fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let semaphore = VulkanTimeline::queued(fence)?;
        let queue = self.queue(q);
        let own = queue.timeline.ok_or_else(|| Error::Unsupported("shared fences without timeline semaphores".into()))?;
        let _queue = queue.lock_cmd();
        let inflight = queue.inflight.lock().unwrap();
        // After a pending shared-fence wait or sparse binding, which it leaves to the next list.
        let (waits, wait_values) = match inflight.sparse_wait {
            Some(v) => (vec![own], vec![v]),
            None => (vec![], vec![]),
        };
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let signals = [semaphore];
        let signal_values = [value];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
        let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values)];
        let _q = self.queue_lock_for(queue.queue);
        unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }.map_err(submit_err)
    }
}
