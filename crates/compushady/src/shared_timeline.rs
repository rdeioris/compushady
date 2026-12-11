//! Timeline fences shared with other devices and APIs: a 64-bit value that queues wait for and
//! signal on the GPU, exported or imported as an OS handle ([`SharedFence`]).
//!
//! compushady's own [`crate::Fence`] stays the completion of its submissions; a
//! [`SharedTimeline`] orders its work with work it cannot see (a D3D11 device writing a shared
//! texture, another process's Vulkan queue).

use std::sync::Arc;
use std::time::Duration;

use crate::backend::TimelineImpl;
use crate::lost::Lost;
use crate::shared::{SharedFence, check_shared_fence};
use crate::{Device, Error, Result};

/// A 64-bit timeline fence that other devices and APIs share
/// ([`Device::create_shared_fence`], [`Device::import_fence`]). Queues wait for its values and
/// signal them on the GPU ([`crate::Queue::wait_shared`], [`crate::Queue::signal_shared`]); the
/// CPU reads, waits for and sets them here.
#[derive(Clone)]
pub struct SharedTimeline {
    pub(crate) inner: Arc<dyn TimelineImpl>,
    lost: Arc<Lost>,
}

impl std::fmt::Debug for SharedTimeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedTimeline").field("value", &self.inner.completed().ok()).finish()
    }
}

impl SharedTimeline {
    /// The fence belongs to `device`.
    pub(crate) fn of(&self, device: &Device) -> bool {
        Arc::ptr_eq(&self.lost, &device.lost)
    }

    /// The value the fence has reached.
    pub fn value(&self) -> Result<u64> {
        self.lost.observe(self.inner.completed())
    }

    /// Set the value from the CPU (it must grow).
    pub fn signal(&self, value: u64) -> Result<()> {
        self.lost.observe(self.inner.signal(value))
    }

    /// Block until the fence reaches `value`, at most `timeout` (`None`: no limit). `false` on
    /// timeout.
    pub fn wait(&self, value: u64, timeout: Option<Duration>) -> Result<bool> {
        let ns = timeout.map_or(u64::MAX, |t| t.as_nanos().min(u64::MAX as u128 - 1) as u64);
        self.lost.observe(self.inner.wait(value, ns))
    }

    /// A new OS handle of the fence, the caller's to close ([`SharedFence::close`]) once
    /// imported: D3D12 exports `SHARED_FENCE_D3D12_FENCE`; Vulkan `SHARED_FENCE_D3D12_FENCE`
    /// where the driver exports it (D3D12 then opens it), else `SHARED_FENCE_OPAQUE_WIN32` on
    /// Windows, `SHARED_FENCE_OPAQUE_FD` elsewhere.
    pub fn export_shared(&self) -> Result<SharedFence> {
        self.lost.observe(self.inner.export_shared())
    }
}

impl Device {
    fn check_shared_fences(&self) -> Result<()> {
        self.alive()?;
        if !self.capabilities().shared_fences {
            return Err(Error::Unsupported(format!("shared fences on this {} device", self.backend().name())));
        }
        Ok(())
    }

    /// A timeline fence at `initial` that other devices and APIs can import
    /// ([`SharedTimeline::export_shared`]). Needs [`Capabilities::shared_fences`](crate::Capabilities::shared_fences).
    pub fn create_shared_fence(&self, initial: u64) -> Result<SharedTimeline> {
        self.check_shared_fences()?;
        let inner = self.observe(self.inner.create_shared_fence(initial))?;
        Ok(SharedTimeline { inner, lost: self.lost.clone() })
    }

    /// A timeline fence of this device over the one another device or API exported: D3D12
    /// opens `SHARED_FENCE_D3D12_FENCE` handles (D3D12 and D3D11 fences, and Vulkan semaphores
    /// exported as D3D12 fences); Vulkan opens `SHARED_FENCE_OPAQUE_WIN32` and, where the driver
    /// does, `SHARED_FENCE_D3D12_FENCE` on Windows, `SHARED_FENCE_OPAQUE_FD` elsewhere. The
    /// handle stays the caller's, except a file descriptor, which the import takes over when it
    /// succeeds.
    ///
    /// # Safety
    /// `shared` is an open handle of a timeline fence of the same physical device.
    pub unsafe fn import_fence(&self, shared: &SharedFence) -> Result<SharedTimeline> {
        self.check_shared_fences()?;
        check_shared_fence(shared)?;
        let inner = self.observe(unsafe { self.inner.import_fence(shared) })?;
        Ok(SharedTimeline { inner, lost: self.lost.clone() })
    }
}
