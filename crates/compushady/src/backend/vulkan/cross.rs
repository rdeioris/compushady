//! A queue waits for the fence of another Vulkan device, of any vendor (spec
//! docs/superpowers/specs/2026-12-22-cross-device-design.md, "The wait").
//!
//! Direct: the source queue signals a binary semaphore, handed over as a SYNC_FD. Relay: a
//! thread waits for the source and signals a timeline semaphore of the waiting device. Either
//! way a batch on the waiting queue waits for the semaphore and signals the queue's own timeline,
//! which the next submission waits for (as `queue_wait_fence`).
//!
//! The source queue's locks, `relay` included, and the waiting queue's are never held together: a
//! queue's mutex may be held until the queue is idle (`wait_idle_all`), and that may take a CPU
//! signal which comes only after another wait for the same source. For the same reason the direct
//! route never waits for a lock of the source: when one is taken, the relay does the wait.

use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SendError, Sender, channel};

use ash::vk;

use super::{Inflight, Logical, Queue, VulkanFence, submit_err, vkerr};
use crate::backend::QueueIndex;
use crate::{Error, Result};

/// A semaphore to destroy once `value` of its queue's timeline is reached and, for a relay's,
/// once the thread's signal call has returned.
pub(crate) struct Retired {
    value: u64,
    pub(crate) semaphore: vk::Semaphore,
    signaled: Option<Arc<AtomicBool>>,
}

/// The relay jobs that use an adopted device. They do not own it: its `Logical` waits for them when
/// it is dropped, on the thread that drops it, and nothing uses the device afterwards (its owner
/// may destroy it).
#[derive(Default)]
pub(crate) struct Jobs {
    running: Mutex<usize>,
    ended: Condvar,
}

impl Jobs {
    /// Wait until no job uses the device.
    pub(crate) fn wait(&self) {
        let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        drop(self.ended.wait_while(running, |n| *n > 0));
    }
}

/// A job's use of a device, until it is dropped.
enum InUse {
    /// The job keeps it alive: dropping it elsewhere does not wait for the job, which may need a
    /// CPU signal that comes later.
    Owned { _device: Arc<Logical> },
    /// Counted in its `Jobs`.
    Adopted(Arc<Jobs>),
}

impl InUse {
    fn new(device: &Arc<Logical>) -> Self {
        if device.owned {
            return Self::Owned { _device: device.clone() };
        }
        *device.jobs.running.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        Self::Adopted(device.jobs.clone())
    }
}

impl Drop for InUse {
    fn drop(&mut self) {
        if let Self::Adopted(jobs) = self {
            *jobs.running.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            jobs.ended.notify_all();
        }
    }
}

/// A relay's work: once `reached`, a queue's timeline on `source`, is at `value` (or the device is
/// lost), signal `semaphore` of `target`.
struct Job {
    source: ash::Device,
    reached: vk::Semaphore,
    value: u64,
    target: ash::Device,
    semaphore: vk::Semaphore,
    signaled: Arc<AtomicBool>,
    /// Both devices, which are not used once the job is dropped.
    _in_use: [InUse; 2],
}

impl Job {
    fn run(self) {
        let (reached, values) = ([self.reached], [self.value]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&reached).values(&values);
        // An error is a lost source: its own fences report it, and the target must not hang.
        let _ = unsafe { self.source.wait_semaphores(&info, u64::MAX) };
        let info = vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(1);
        if let Err(e) = unsafe { self.target.signal_semaphore(&info) } {
            log::warn!("compushady: a wait for another device could not be released: {e}");
        }
        self.signaled.store(true, Ordering::Release);
    }
}

/// The relay thread of a source queue. Its jobs' values never decrease, and a queue's fences
/// complete in order: no job waits behind one that needs more than it does. It ends once this is
/// dropped and its jobs are done.
pub(crate) struct Relay {
    jobs: Sender<Job>,
    /// The value of the last job.
    last: u64,
}

impl Relay {
    fn start() -> Result<Self> {
        let (jobs, received) = channel::<Job>();
        std::thread::Builder::new()
            .name("compushady-relay".into())
            .spawn(move || received.into_iter().for_each(Job::run))
            .map_err(|e| Error::Backend(format!("unable to start the thread that relays waits between devices: {e}")))?;
        Ok(Self { jobs, last: 0 })
    }
}

impl Queue {
    /// Give `job`, for this queue's timeline, to its relay thread.
    fn relay(&self, job: Job) -> Result<()> {
        let mut relay = self.relay.lock().unwrap_or_else(|e| e.into_inner());
        // A fence earlier than the last job's gets a new thread: the old one may be waiting for a
        // CPU signal that comes only after this wait is over. It finishes its jobs and ends.
        let thread = match &mut *relay {
            Some(r) if r.last <= job.value => r,
            r => r.insert(Relay::start()?),
        };
        thread.last = job.value;
        // The thread outlives its sender; were it gone, the wait must still end.
        if let Err(SendError(job)) = thread.jobs.send(job) {
            drop(relay);
            job.run();
        }
        Ok(())
    }
}

impl Logical {
    /// Queue `q`'s later submissions wait for `fence`, of another device.
    pub(crate) fn wait_foreign(self: &Arc<Self>, q: QueueIndex, fence: &VulkanFence) -> Result<()> {
        if self.queue(q).timeline.is_none() {
            return Err(Error::Unsupported("waiting for another device without timeline semaphores".into()));
        }
        if fence.logical.value_done(fence.queue, fence.value) {
            return Ok(());
        }
        #[cfg(unix)]
        if !sync_fd::relay_forced() && self.sync_fd.contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE) {
            match fence.logical.export_sync_fd(fence.queue) {
                Some(None) => return Ok(()),
                Some(Some(fd)) => {
                    if let Some(semaphore) = self.import_sync_fd(fd) {
                        return self.wait_batch(q, semaphore, None);
                    }
                }
                None => {}
            }
        }
        log::debug!("compushady: a wait for another device goes through a thread of the CPU");
        self.wait_relayed(q, fence)
    }

    /// `wait_foreign` through the source queue's relay thread.
    fn wait_relayed(self: &Arc<Self>, q: QueueIndex, fence: &VulkanFence) -> Result<()> {
        let source = fence.logical.queue(fence.queue);
        let Some(reached) = source.timeline else { return Ok(()) };
        let mut timeline = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let semaphore = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline), None) }.map_err(vkerr)?;
        let signaled = Arc::new(AtomicBool::new(false));
        let job = Job {
            source: fence.logical.device.clone(),
            reached,
            value: fence.value,
            target: self.device.clone(),
            semaphore,
            signaled: signaled.clone(),
            _in_use: [InUse::new(&fence.logical), InUse::new(self)],
        };
        if let Err(e) = source.relay(job) {
            unsafe { self.device.destroy_semaphore(semaphore, None) };
            return Err(e);
        }
        // After the job, which may signal first: the queue's mutex may be long in coming, and
        // `relay` is not held meanwhile.
        self.wait_batch(q, semaphore, Some(signaled))
    }

    /// Submit to queue `q` a barrier that waits for `semaphore` (a relay's timeline to reach 1
    /// with `signaled`, else a binary one) and signals the queue's timeline. Takes the semaphore
    /// over, also when it fails.
    ///
    /// The barrier makes what the other device wrote visible here: to this one it is a write of
    /// the host, made after the submissions' own implicit host barrier.
    fn wait_batch(&self, q: QueueIndex, semaphore: vk::Semaphore, signaled: Option<Arc<AtomicBool>>) -> Result<()> {
        let queue = self.queue(q);
        let own = queue.timeline.expect("checked by wait_foreign");
        let _queue = queue.lock_cmd();
        let mut inflight = queue.inflight.lock().unwrap();
        self.reap(queue, &mut inflight);
        let next = inflight.value + 1;
        let submitted = (|| -> Result<()> {
            // As `submit_timeline`: the layer crashes on a lost device.
            if self.validation && self.driver_lost() {
                return Err(submit_err(vk::Result::ERROR_DEVICE_LOST));
            }
            let cmds = [self.barrier(queue)?];
            let mut waits = vec![semaphore];
            let mut wait_values = vec![signaled.is_some() as u64];
            if let Some(v) = inflight.sparse_wait {
                waits.push(own);
                wait_values.push(v);
            }
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let (signals, signal_values) = ([own], [next]);
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds).wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values)];
            let _q = self.queue_lock_for(queue.queue);
            unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }.map_err(submit_err)
        })();
        if let Err(e) = submitted {
            match signaled {
                // The relay still signals it.
                Some(_) => inflight.retired.push(Retired { value: 0, semaphore, signaled }),
                None => unsafe { self.device.destroy_semaphore(semaphore, None) },
            }
            return Err(e);
        }
        inflight.value = next;
        inflight.sparse_wait = Some(next);
        if signaled.is_some() {
            // Destructors do not wait for it (`wait_idle_all`), and no SYNC_FD is exported behind it.
            inflight.external.push((next, semaphore, 1));
        }
        inflight.retired.push(Retired { value: next, semaphore, signaled });
        Ok(())
    }

    /// `queue`'s barrier command buffer. The caller holds the queue's mutex, which guards its pool.
    fn barrier(&self, queue: &Queue) -> Result<vk::CommandBuffer> {
        if let Some(&cmd) = queue.barrier.get() {
            return Ok(cmd);
        }
        let d = &self.device;
        unsafe {
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(queue.pool).command_buffer_count(1)).map_err(vkerr)?[0];
            let recorded = d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)).and_then(|_| {
                super::full_barrier(d, cmd);
                d.end_command_buffer(cmd)
            });
            if let Err(e) = recorded {
                d.free_command_buffers(queue.pool, &[cmd]);
                return Err(vkerr(e));
            }
            Ok(*queue.barrier.get_or_init(|| cmd))
        }
    }

    /// Destroy the retired semaphores of `queue` whose batches are done.
    fn reap(&self, queue: &Queue, inflight: &mut Inflight) {
        let completed = queue.completed(&self.device);
        let done = |r: &Retired| r.value <= completed && r.signaled.as_ref().is_none_or(|s| s.load(Ordering::Acquire));
        let (dead, alive): (Vec<_>, Vec<_>) = std::mem::take(&mut inflight.retired).into_iter().partition(done);
        inflight.retired = alive;
        for r in dead {
            inflight.external.retain(|&(_, s, _)| s != r.semaphore);
            unsafe { self.device.destroy_semaphore(r.semaphore, None) };
        }
    }
}

#[cfg(unix)]
pub(crate) use sync_fd::sync_fd_features;

#[cfg(unix)]
mod sync_fd {
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
    use std::sync::{MutexGuard, OnceLock, TryLockError};

    use super::*;

    const SYNC_FD: vk::ExternalSemaphoreHandleTypeFlags = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;

    /// COMPUSHADY_CROSS_DEVICE_RELAY=1: never the direct route (tests).
    pub(super) fn relay_forced() -> bool {
        static FORCED: OnceLock<bool> = OnceLock::new();
        *FORCED.get_or_init(|| std::env::var("COMPUSHADY_CROSS_DEVICE_RELAY").is_ok_and(|v| v == "1"))
    }

    /// What `physical`'s binary semaphores do as SYNC_FD (exportable, importable).
    pub(crate) fn sync_fd_features(instance: &ash::Instance, physical: vk::PhysicalDevice) -> vk::ExternalSemaphoreFeatureFlags {
        let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SYNC_FD);
        let mut props = vk::ExternalSemaphoreProperties::default();
        unsafe { instance.get_physical_device_external_semaphore_properties(physical, &info, &mut props) };
        props.external_semaphore_features
    }

    /// `mutex`, unless it is taken. Panics on a poisoned one, as the other users of these locks.
    fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
        match mutex.try_lock() {
            Err(TryLockError::WouldBlock) => None,
            guard => Some(guard.unwrap()),
        }
    }

    impl Logical {
        /// A SYNC_FD of the completion of everything submitted to queue `q` so far (which may be
        /// a little more than the fence waited for). `Some(None)`: done already. `None`: not
        /// possible now, use the relay: SYNC_FD export needs every signal the work depends on to
        /// be submitted, which a pending wait for a shared fence or a relay is not. Nor when
        /// another thread is using a queue: it may hold the lock until the GPU's work is done,
        /// which may need a CPU signal that comes only after this wait.
        pub(super) fn export_sync_fd(&self, q: QueueIndex) -> Option<Option<OwnedFd>> {
            if !self.sync_fd.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE) {
                return None;
            }
            // Another copy's submissions to the queues may have such waits, which `external` lacks.
            if !self.owned || self.exported.load(Ordering::Acquire) {
                return None;
            }
            let queue = self.queue(q);
            let own = queue.timeline?;
            // Held throughout: no work that waits for something newer joins the queue meanwhile.
            let _queue = try_lock(&queue.cmd)?;
            // Every queue's, as this one's work may wait for another's. One `inflight` at a time;
            // a present, or a new swapchain image's first use, holds the main queue's for long.
            for other in &self.queues {
                let mut inflight = try_lock(&other.inflight)?;
                inflight.external.retain(|&(_, s, v)| unsafe { self.device.get_semaphore_counter_value(s) }.is_ok_and(|now| now < v));
                if !inflight.external.is_empty() {
                    return None;
                }
            }
            if self.validation && self.driver_lost() {
                return None;
            }
            // Only held for long under the queue's mutex, which is ours.
            let mut inflight = queue.inflight.lock().unwrap();
            self.reap(queue, &mut inflight);
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SYNC_FD);
            let semaphore = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut export), None) }.ok()?;
            let next = inflight.value + 1;
            // Sparse bindings are not in submission order: wait, or the timeline could go back.
            let (waits, wait_values): (Vec<_>, Vec<_>) = inflight.sparse_wait.iter().map(|&v| (own, v)).unzip();
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let (signals, signal_values) = ([semaphore, own], [0, next]);
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
            let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values)];
            let submitted = {
                let _q = self.queue_lock_for(queue.queue);
                unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }
            };
            if submitted.is_err() {
                unsafe { self.device.destroy_semaphore(semaphore, None) };
                return None;
            }
            inflight.value = next;
            let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore).handle_type(SYNC_FD);
            let fd = unsafe { ash::khr::external_semaphore_fd::Device::new(&self.instance.instance, &self.device).get_semaphore_fd(&info) };
            inflight.retired.push(Retired { value: next, semaphore, signaled: None });
            // SAFETY: a new descriptor, ours; -1 is an already signaled one.
            fd.ok().map(|fd| (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) }))
        }

        /// A binary semaphore that waits for `fd`, which is closed or taken over.
        pub(super) fn import_sync_fd(&self, fd: OwnedFd) -> Option<vk::Semaphore> {
            let semaphore = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.ok()?;
            let info = vk::ImportSemaphoreFdInfoKHR::default().semaphore(semaphore).flags(vk::SemaphoreImportFlags::TEMPORARY).handle_type(SYNC_FD).fd(fd.as_raw_fd());
            match unsafe { ash::khr::external_semaphore_fd::Device::new(&self.instance.instance, &self.device).import_semaphore_fd(&info) } {
                Ok(()) => {
                    let _ = fd.into_raw_fd(); // Vulkan's now
                    Some(semaphore)
                }
                Err(_) => {
                    unsafe { self.device.destroy_semaphore(semaphore, None) };
                    None
                }
            }
        }
    }
}
