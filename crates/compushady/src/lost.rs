//! Device loss (spec 2026-11-28-timestamps-debugging-design §6): the sticky lost state a device
//! shares with its fences and objects, and the report built when the loss is first detected.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crate::backend::DeviceImpl;
use crate::{Error, Result};

/// What compushady knows about a lost device, with breadcrumbs enabled.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceLostReport {
    /// Label of the command list that was executing (or "" when unknown).
    pub list: String,
    /// The debug groups the GPU had entered in that list and not left, outermost first.
    pub open_groups: Vec<String>,
    /// The last group or marker the GPU completed in that list.
    pub last_completed: Option<String>,
    /// A faulting GPU virtual address, when the backend reports one.
    pub fault_address: Option<u64>,
    /// Labels of resources at or near `fault_address` (D3D12 DRED), newest first.
    pub fault_resources: Vec<String>,
    /// Backend-specific text (DRED operation history, VK_EXT_device_fault vendor info, Metal
    /// encoder statuses).
    pub details: String,
}

/// The lost state of a device: set once, at the first detection, and returned by every later
/// fallible call.
pub(crate) struct Lost {
    state: OnceLock<(String, Option<Box<DeviceLostReport>>)>,
    device: Option<Weak<dyn DeviceImpl>>,
    /// `BackendOptions::breadcrumbs` (or `COMPUSHADY_BREADCRUMBS=1`) when the device was discovered.
    pub(crate) breadcrumbs: bool,
    /// Numbers of group events (push, pop, marker) across the device's lists, from 1.
    seq: AtomicU32,
}

impl Lost {
    pub(crate) fn new(device: &Arc<dyn DeviceImpl>, breadcrumbs: bool) -> Arc<Self> {
        Arc::new(Self { state: OnceLock::new(), device: Some(Arc::downgrade(device)), breadcrumbs, seq: AtomicU32::new(0) })
    }

    /// Without a backend (unit tests).
    #[cfg(test)]
    pub(crate) fn detached(breadcrumbs: bool) -> Arc<Self> {
        Arc::new(Self { state: OnceLock::new(), device: None, breadcrumbs, seq: AtomicU32::new(0) })
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.state.get().is_some()
    }

    fn to_error((reason, report): &(String, Option<Box<DeviceLostReport>>)) -> Error {
        Error::DeviceLost { reason: reason.clone(), report: report.clone() }
    }

    /// `Err` with the loss once the device is lost.
    pub(crate) fn check(&self) -> Result<()> {
        match self.state.get() {
            Some(s) => Err(Self::to_error(s)),
            None => Ok(()),
        }
    }

    /// Mark the device lost (the first reason wins) and return the sticky error.
    pub(crate) fn mark(&self, reason: String) -> Error {
        Self::to_error(self.state.get_or_init(|| (reason, self.report())))
    }

    /// The report of a loss detected now (Task 7 fills it in).
    fn report(&self) -> Option<Box<DeviceLostReport>> {
        None
    }

    /// The result of a backend call: a loss it reports becomes sticky, and once the device is
    /// lost every result is the loss.
    pub(crate) fn observe<T>(&self, r: Result<T>) -> Result<T> {
        match r {
            Err(Error::DeviceLost { reason, .. }) => Err(self.mark(reason)),
            r => {
                self.check()?;
                r
            }
        }
    }

    /// After a call the backend cannot fail (a read of mapped memory): ask it whether the device
    /// is gone.
    pub(crate) fn poll(&self) -> Result<()> {
        self.check()?;
        if let Some(reason) = self.device.as_ref().and_then(Weak::upgrade).and_then(|d| d.lost_reason()) {
            return Err(self.mark(reason));
        }
        Ok(())
    }

    /// The next group event number.
    pub(crate) fn next_seq(&self) -> u32 {
        self.seq.fetch_add(1, Ordering::Relaxed) + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observe_turns_a_backend_loss_sticky() {
        let lost = Lost::detached(false);
        assert!(lost.observe(Ok(5)).is_ok());
        let e = lost.observe::<()>(Err(Error::DeviceLost { reason: "DXGI_ERROR_DEVICE_HUNG".into(), report: None })).unwrap_err();
        assert_eq!(e, Error::DeviceLost { reason: "DXGI_ERROR_DEVICE_HUNG".into(), report: None });
        // Once lost, other results are the loss too (waits that were blocked return it).
        assert_eq!(lost.observe(Ok(1)).unwrap_err(), e);
        assert_eq!(lost.observe::<()>(Err(Error::Value("x".into()))).unwrap_err(), e);
    }

    #[test]
    fn sequence_numbers_start_at_one() {
        let lost = Lost::detached(false);
        assert_eq!(lost.next_seq(), 1);
        assert_eq!(lost.next_seq(), 2);
    }
}
