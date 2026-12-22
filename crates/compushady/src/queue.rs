//! Device queues (spec docs/superpowers/specs/2026-12-02-async-queues-design.md §3, §4): the
//! main queue, and a compute and a copy queue that run concurrently with it where the backend
//! can, or alias it.

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::{DeviceImpl, QueueImpl, QueueIndex};
use crate::fence::{Fence, GpuFuture};
use crate::stamps::{MAIN, QUEUES};
use crate::{CommandList, Device, Error, QueueKind, RecordedList, Result};

/// A device's queues, asked of the backend once.
pub(crate) struct Queues {
    /// Per kind: its physical index, and the backend queue (`None`: aliases the main queue).
    kinds: [(QueueIndex, Option<Arc<dyn QueueImpl>>); 3],
    /// Per physical queue: `QueueImpl::decays_to_common`.
    decays: [bool; QUEUES],
    /// Transition lists submitted (`Device::transition_list_count`).
    pub(crate) transition_lists: AtomicU64,
    /// Per physical queue: what `Queue::set_label` stored.
    labels: Mutex<[Option<String>; QUEUES]>,
}

impl Queues {
    pub(crate) fn new(inner: &Arc<dyn DeviceImpl>) -> Self {
        let mut kinds: [(QueueIndex, Option<Arc<dyn QueueImpl>>); 3] = [(MAIN, None), (MAIN, None), (MAIN, None)];
        let mut decays = [false; QUEUES];
        for kind in [QueueKind::Compute, QueueKind::Copy] {
            if let Some(q) = inner.queue(kind) {
                let index = q.index();
                assert!(index != MAIN && index < QUEUES, "a backend's extra queue has physical index {index}");
                decays[index] |= q.decays_to_common();
                kinds[kind as usize] = (index, Some(q));
            }
        }
        Self { kinds, decays, transition_lists: AtomicU64::new(0), labels: Mutex::default() }
    }

    /// The physical queue of `kind`.
    pub(crate) fn index(&self, kind: QueueKind) -> QueueIndex {
        self.kinds[kind as usize].0
    }

    /// `kind` aliases the main queue.
    pub(crate) fn aliased(&self, kind: QueueKind) -> bool {
        self.kinds[kind as usize].1.is_none()
    }

    /// Lists on physical queue `queue` leave what they touch in COMMON.
    pub(crate) fn decays(&self, queue: QueueIndex) -> bool {
        self.decays[queue]
    }
}

/// One of a device's queues ([`Device::queue`]). Cheap to clone; it keeps the device alive.
///
/// Each queue runs its submissions in order. Two queues are ordered by the GPU waits the core
/// inserts for the resources the lists use (a read waits for the last write on another queue,
/// a write for the last write and every reader), and by [`Queue::wait`]. Where the backend
/// cannot run a kind concurrently ([`Capabilities::async_compute`](crate::Capabilities::async_compute),
/// [`Capabilities::copy_queue`](crate::Capabilities::copy_queue)), its queue aliases the main
/// one: the same API and results, no overlap.
#[derive(Clone)]
pub struct Queue {
    device: Device,
    kind: QueueKind,
}

impl std::fmt::Debug for Queue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Queue").field("kind", &self.kind).finish()
    }
}

impl Device {
    /// The device's queue of `kind`. Always available: where it cannot run concurrently with
    /// the main queue it aliases it ([`Capabilities::async_compute`](crate::Capabilities::async_compute),
    /// [`Capabilities::copy_queue`](crate::Capabilities::copy_queue)).
    pub fn queue(&self, kind: QueueKind) -> Queue {
        Queue { device: self.clone(), kind }
    }

    /// A new, empty command list for a queue of `kind` (spec 2026-12-02-async-queues §3.2):
    /// compute lists record dispatches, ray tracing, acceleration-structure builds, copies,
    /// timestamps and barriers; copy lists record copies, barriers and, with
    /// [`Capabilities::copy_timestamps`](crate::Capabilities::copy_timestamps), timestamps.
    /// Depth and stencil copies are main only, and buffer-texture copies on copy lists need a
    /// buffer offset that is a multiple of 4. What a kind cannot record is an `Error::Value`
    /// that leaves the list usable. `create_command_list()` is `create_command_list_for(QueueKind::Main)`.
    pub fn create_command_list_for(&self, kind: QueueKind) -> Result<CommandList> {
        self.new_command_list_as(false, None, kind)
    }

    /// Block until the work submitted so far on every queue is done (browsers cannot block:
    /// there it returns at once).
    pub fn wait_idle(&self) -> Result<()> {
        self.alive()?;
        let fences = self.state.lock().unwrap_or_else(|e| e.into_inner()).last_fence.clone();
        if cfg!(target_arch = "wasm32") {
            return Ok(());
        }
        for f in fences.into_iter().flatten() {
            self.observe(f.wait())?;
        }
        Ok(())
    }

    /// Transition lists the core submitted (tests: D3D12 moves a texture another queue's lists
    /// cannot take from its state through one, spec 2026-12-02-async-queues §4.3).
    #[doc(hidden)]
    pub fn transition_list_count(&self) -> u64 {
        self.queues.transition_lists.load(Ordering::Relaxed)
    }

    /// The physical queue of `kind`.
    pub(crate) fn queue_index(&self, kind: QueueKind) -> QueueIndex {
        self.queues.index(kind)
    }
}

impl Queue {
    pub fn kind(&self) -> QueueKind {
        self.kind
    }

    /// Name the queue for capture tools and validation messages (PIX and RenderDoc show work
    /// under its queue's name). A queue that aliases the main one is the main queue: they share
    /// one label, and the last one set stays.
    pub fn set_label(&self, label: &str) {
        let queue = self.device.queue_index(self.kind);
        // The native call runs under the lock, as `Resource::set_label`.
        let mut labels = self.device.queues.labels.lock().unwrap_or_else(|e| e.into_inner());
        labels[queue] = Some(label.to_string());
        self.device.inner.set_queue_label(queue, label);
    }

    /// What [`set_label`](Self::set_label) stored, on every backend.
    pub fn label(&self) -> Option<String> {
        self.device.queues.labels.lock().unwrap_or_else(|e| e.into_inner())[self.device.queue_index(self.kind)].clone()
    }

    /// The backend's own record of the name: D3D12 private data, Metal `label` (tests; `None`
    /// where the API has no query).
    #[doc(hidden)]
    pub fn debug_native_label(&self) -> Option<String> {
        self.device.inner.debug_queue_label(self.device.queue_index(self.kind))
    }

    /// Submit `list`, created for this queue's kind (`Error::Value` otherwise, and the list is
    /// dropped). [`Device::submit`] does the same, choosing the queue from the list's kind.
    pub fn submit(&self, list: CommandList) -> Result<Fence> {
        if list.kind() != self.kind {
            return Err(Error::Value(format!("a {} command list submitted to the {} queue", list.kind().name(), self.kind.name())));
        }
        self.device.submit(list)
    }

    /// `submit` as a future.
    pub fn submit_async(&self, list: CommandList) -> GpuFuture {
        GpuFuture::from_result(self.submit(list))
    }

    /// Submit `list`, recorded for this queue's kind ([`Device::create_reusable_command_list_for`];
    /// `Error::Value` otherwise, and the list stays usable). [`Device::submit_recorded`] does
    /// the same, choosing the queue from the list's kind.
    pub fn submit_recorded(&self, list: &RecordedList) -> Result<Fence> {
        if list.kind() != self.kind {
            return Err(Error::Value(format!("a {} recorded list submitted to the {} queue", list.kind().name(), self.kind.name())));
        }
        self.device.submit_recorded(list)
    }

    /// `submit_recorded` as a future.
    pub fn submit_recorded_async(&self, list: &RecordedList) -> GpuFuture {
        GpuFuture::from_result(self.submit_recorded(list))
    }

    /// Make later work on this queue wait on the GPU for `fence`; the CPU does not wait.
    ///
    /// A fence of another queue of the same device: later list submissions wait. Never needed
    /// for what the core tracks (resources used by command lists); it orders work it cannot
    /// see, such as data written through a mapped buffer that another queue's lists read. A
    /// fence of this queue, or of work already done, needs nothing.
    ///
    /// A fence of another device (Vulkan, both sides; `Error::Unsupported` elsewhere): later
    /// lists and blocking calls wait. Always needed on a [`Device::create_cross_device_buffer`]
    /// before this device reads what the other wrote, or writes what the other still reads or
    /// writes. If that device is lost the queue goes on, with whatever is in the memory, and the
    /// loss is reported by the fence and its device.
    ///
    /// Presenting to a swapchain needs rendering that is not waiting, even through other work, for
    /// a signal the CPU has still to give. A wait for another device can be such a wait although
    /// the program signals nothing (compushady may pass it on from a thread): before presenting,
    /// call [`Fence::wait`] on the fence of the rendering submitted after it.
    pub fn wait(&self, fence: &Fence) -> Result<()> {
        self.device.alive()?;
        let queue = self.device.queue_index(self.kind);
        if !fence.of(&self.device) {
            return self.device.observe(self.device.inner.queue_wait_foreign(queue, fence.work()));
        }
        let Some((on, value)) = fence.point() else { return Ok(()) };
        if on != queue {
            self.device.state.lock().unwrap_or_else(|e| e.into_inner()).store_wait(queue, on, value);
        }
        Ok(())
    }

    /// Make the work submitted to this queue from now on (command lists and the blocking
    /// calls) wait on the GPU until `fence` reaches `value`: what another device or API
    /// signals, such as a D3D11 device after writing a shared texture. The CPU does not wait.
    /// `Error::Value` for a fence of another device.
    pub fn wait_shared(&self, fence: &crate::SharedTimeline, value: u64) -> Result<()> {
        if !fence.of(&self.device) {
            return Err(Error::Value("Queue::wait_shared on a fence of another device".into()));
        }
        self.device.alive()?;
        let q = self.device.queue_index(self.kind);
        self.device.observe(self.device.inner.queue_wait_fence(q, fence.inner.as_ref(), value))
    }

    /// Set `fence` to `value` on the GPU once the work submitted to this queue so far is done,
    /// for another device or API to wait for. The CPU does not wait.
    pub fn signal_shared(&self, fence: &crate::SharedTimeline, value: u64) -> Result<()> {
        if !fence.of(&self.device) {
            return Err(Error::Value("Queue::signal_shared on a fence of another device".into()));
        }
        self.device.alive()?;
        let q = self.device.queue_index(self.kind);
        self.device.observe(self.device.inner.queue_signal_fence(q, fence.inner.as_ref(), value))
    }

    /// Nanoseconds per tick of timestamps written on this queue (spec 2026-12-02-async-queues
    /// §5); 0.0 where lists of this kind cannot write timestamps. An aliased queue has the main
    /// queue's period. Ticks of different queues compare only approximately (see
    /// [`TimestampQueries`](crate::TimestampQueries)).
    pub fn timestamp_period_ns(&self) -> f64 {
        let caps = self.device.capabilities();
        if !caps.timestamps || (self.kind == QueueKind::Copy && !caps.copy_timestamps) {
            return 0.0;
        }
        match self.device.queue_index(self.kind) {
            MAIN => self.device.inner.timestamp_period_ns(),
            q => self.device.inner.queue_timestamp_period_ns(q),
        }
    }
}

#[cfg(test)]
mod tests;
