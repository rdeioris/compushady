//! Shared timeline fences: `MTLSharedEvent`s, exported and imported as the object itself
//! (`SHARED_FENCE_METAL_EVENT`, in this process).
//!
//! A queue's wait is kept on the queue until the event reaches the value: every list submitted
//! meanwhile waits for it before its gate opens (`MetalCommandList::submit`), as the blocking
//! work of `Gpu::submit` does. A signal is a command buffer on the queue that waits for the
//! queue's lists so far, then signals.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::Gpu;
use crate::backend::{QueueIndex, TimelineImpl};
use crate::{Error, Result};

pub(crate) type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;

pub(crate) struct MetalTimeline {
    _gpu: Arc<Gpu>,
    event: SharedEvent,
}

impl MetalTimeline {
    pub fn create(gpu: Arc<Gpu>, initial: u64) -> Result<Self> {
        let event = gpu.device.newSharedEvent().ok_or_else(|| Error::Backend("unable to create a Metal shared event".into()))?;
        event.setSignaledValue(initial);
        Ok(Self { _gpu: gpu, event })
    }

    /// # Safety
    /// `shared.handle` is a live `id<MTLSharedEvent>`.
    pub unsafe fn import(gpu: Arc<Gpu>, shared: &crate::SharedFence) -> Result<Self> {
        if shared.handle_type != crate::SHARED_FENCE_METAL_EVENT {
            return Err(Error::Unsupported(format!("importing a shared fence of handle type {:#x} on Metal (only MTLSharedEvents)", shared.handle_type)));
        }
        let event = unsafe { Retained::retain(shared.handle as usize as *mut ProtocolObject<dyn MTLSharedEvent>) }.ok_or_else(|| Error::Value("a null MTLSharedEvent".into()))?;
        // By registry ID: the MTLDevice objects of one GPU need not be the same object.
        // (`device` may be nil.)
        if event.device().is_some_and(|d| d.registryID() != gpu.device.registryID()) {
            return Err(Error::Value("the MTLSharedEvent belongs to another MTLDevice".into()));
        }
        Ok(Self { _gpu: gpu, event })
    }

    fn of(t: &dyn TimelineImpl) -> Result<&SharedEvent> {
        t.as_any().downcast_ref::<Self>().map(|t| &t.event).ok_or_else(|| Error::Value("a shared fence of another backend".into()))
    }
}

impl TimelineImpl for MetalTimeline {
    fn completed(&self) -> Result<u64> {
        Ok(self.event.signaledValue())
    }

    fn signal(&self, value: u64) -> Result<()> {
        self.event.setSignaledValue(value);
        Ok(())
    }

    fn wait(&self, value: u64, timeout_ns: u64) -> Result<bool> {
        if self.event.signaledValue() >= value {
            return Ok(true);
        }
        let ms = if timeout_ns == u64::MAX { u64::MAX } else { timeout_ns.div_ceil(1_000_000) };
        Ok(self.event.waitUntilSignaledValue_timeoutMS(value, ms))
    }

    fn export_shared(&self) -> Result<crate::SharedFence> {
        // One reference for the handle, released by `SharedFence::close`.
        let handle = Retained::into_raw(self.event.clone()) as usize as u64;
        Ok(crate::SharedFence { version: crate::SHARED_FENCE_VERSION, handle_type: crate::SHARED_FENCE_METAL_EVENT, handle })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Gpu {
    /// The waits queue `q`'s next command buffers must start with: its shared-fence waits not
    /// reached yet (the reached ones are dropped).
    pub(crate) fn external_waits(&self, q: QueueIndex) -> Vec<(SharedEvent, u64)> {
        let mut waits = self.queues[q].external.lock().unwrap_or_else(|e| e.into_inner());
        waits.retain(|(e, v)| e.signaledValue() < *v);
        waits.clone()
    }

    pub(crate) fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let event = MetalTimeline::of(fence)?.clone();
        let queue = self.queues.get(q).ok_or_else(|| Error::Backend(format!("no Metal queue {q}")))?;
        queue.external.lock().unwrap_or_else(|e| e.into_inner()).push((event, value));
        Ok(())
    }

    pub(crate) fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let event = MetalTimeline::of(fence)?;
        let queue = self.queues.get(q).ok_or_else(|| Error::Backend(format!("no Metal queue {q}")))?;
        let cb = queue.queue.commandBuffer().ok_or_else(|| Error::Backend("unable to create a Metal command buffer".into()))?;
        for (e, v) in self.external_waits(q) {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*e), v);
        }
        let _q = self.queue_lock.hold();
        let _guard = queue.lock.lock().unwrap();
        // After every list committed to the queue so far.
        let last = queue.submitted.load(Ordering::Acquire);
        if last != 0 {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.event), last);
        }
        cb.encodeSignalEvent_value(ProtocolObject::from_ref(&**event), value);
        cb.commit();
        Ok(())
    }
}
