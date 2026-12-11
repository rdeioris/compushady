//! Shared timeline fences: an `ID3D12Fence` created `D3D12_FENCE_FLAG_SHARED`, or opened from
//! the NT handle of another device's D3D12 or D3D11 fence (or of a Vulkan semaphore exported
//! as a D3D12 fence).

use std::any::Any;
use std::sync::Arc;

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use super::{Logical, hr};
use crate::backend::{QueueIndex, TimelineImpl};
use crate::{Error, Result};

pub(crate) struct D3d12Timeline {
    logical: Arc<Logical>,
    fence: ID3D12Fence,
}

// ID3D12Fence is free-threaded.
unsafe impl Send for D3d12Timeline {}
unsafe impl Sync for D3d12Timeline {}

impl D3d12Timeline {
    pub fn create(logical: Arc<Logical>, initial: u64) -> Result<Self> {
        let fence: ID3D12Fence = unsafe { logical.device.CreateFence(initial, D3D12_FENCE_FLAG_SHARED) }.map_err(|e| logical.or_lost(hr("unable to create a shared Fence")(e)))?;
        Ok(Self { logical, fence })
    }

    /// # Safety
    /// `shared.handle` is an open NT handle of a fence.
    pub unsafe fn import(logical: Arc<Logical>, shared: &crate::SharedFence) -> Result<Self> {
        if shared.handle_type != crate::SHARED_FENCE_D3D12_FENCE {
            return Err(Error::Unsupported(format!("importing a shared fence of handle type {:#x} on D3D12 (only D3D12 and D3D11 fences)", shared.handle_type)));
        }
        let handle = HANDLE(shared.handle as usize as *mut std::ffi::c_void);
        let mut fence: Option<ID3D12Fence> = None;
        unsafe { logical.device.OpenSharedHandle(handle, &mut fence) }.map_err(|e| logical.or_lost(Error::Value(format!("unable to open the shared handle as an ID3D12Fence: {e}"))))?;
        let fence = fence.ok_or_else(|| Error::Value("the shared handle opened as no ID3D12Fence".into()))?;
        Ok(Self { logical, fence })
    }

    /// The fence of `t`, which must be a D3D12 one.
    fn of(t: &dyn TimelineImpl) -> Result<&ID3D12Fence> {
        t.as_any().downcast_ref::<Self>().map(|t| &t.fence).ok_or_else(|| Error::Value("a shared fence of another backend".into()))
    }
}

impl TimelineImpl for D3d12Timeline {
    fn completed(&self) -> Result<u64> {
        let v = unsafe { self.fence.GetCompletedValue() };
        // UINT64_MAX is also what a removed device reports.
        if v == u64::MAX {
            if let Some(reason) = self.logical.removed() {
                return Err(Error::DeviceLost { reason, report: None });
            }
        }
        Ok(v)
    }

    fn signal(&self, value: u64) -> Result<()> {
        unsafe { self.fence.Signal(value) }.map_err(|e| self.logical.or_lost(hr("unable to signal the shared Fence")(e)))
    }

    fn wait(&self, value: u64, timeout_ns: u64) -> Result<bool> {
        if self.completed()? >= value {
            return Ok(true);
        }
        let ms = if timeout_ns == u64::MAX { INFINITE } else { timeout_ns.div_ceil(1_000_000).min(INFINITE as u64 - 1) as u32 };
        unsafe {
            let event = CreateEventW(None, false, false, None).map_err(hr("unable to create an event"))?;
            let r = self.fence.SetEventOnCompletion(value, event).map(|_| WaitForSingleObject(event, ms));
            let _ = CloseHandle(event);
            match r.map_err(|e| self.logical.or_lost(hr("unable to wait for the shared Fence")(e)))? {
                WAIT_OBJECT_0 => {}
                WAIT_TIMEOUT => return Ok(false),
                w => return Err(Error::Backend(format!("waiting for the shared Fence returned {:#x}", w.0))),
            }
        }
        // Signalled, or the device was removed (fences then read UINT64_MAX).
        self.completed().map(|_| true)
    }

    fn export_shared(&self) -> Result<crate::SharedFence> {
        // GENERIC_ALL: the access D3D11 and Vulkan importers ask for.
        let handle = unsafe { self.logical.device.CreateSharedHandle(&self.fence, None, 0x1000_0000, windows::core::PCWSTR::null()) }
            .map_err(|e| self.logical.or_lost(hr("unable to share the Fence")(e)))?;
        Ok(crate::SharedFence { version: crate::SHARED_FENCE_VERSION, handle_type: crate::SHARED_FENCE_D3D12_FENCE, handle: handle.0 as usize as u64 })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Logical {
    /// `ID3D12CommandQueue::Wait` on queue `q`: its later work waits on the GPU.
    pub(crate) fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let fence = D3d12Timeline::of(fence)?;
        let q = self.queue(q);
        let _q = self.queue_lock.hold();
        let _s = q.state.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { q.queue.Wait(fence, value) }.map_err(|e| self.or_lost(hr("unable to wait for the shared Fence")(e)))
    }

    /// `ID3D12CommandQueue::Signal` on queue `q`, after the work submitted so far.
    pub(crate) fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn TimelineImpl, value: u64) -> Result<()> {
        let fence = D3d12Timeline::of(fence)?;
        let q = self.queue(q);
        let _q = self.queue_lock.hold();
        let _s = q.state.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { q.queue.Signal(fence, value) }.map_err(|e| self.or_lost(hr("unable to signal the shared Fence")(e)))
    }
}
