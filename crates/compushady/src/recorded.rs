//! Reusable command lists (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md):
//! a list recorded once and submitted many times, each submission with its own fence.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::RecordedImpl;
use crate::command_list::{Keep, SubmitParts};
use crate::fence::{Fence, GpuFuture};
use crate::groups::GroupEvent;
use crate::{CommandList, Device, Error, Result};

/// A command list closed for reuse by [`CommandList::finish`]: submit it with
/// [`Device::submit_recorded`] as often as needed, also while earlier submissions run.
///
/// A submission runs the commands as they were recorded: push constants, copy regions, the
/// arguments of acceleration structure builds and the pipelines' bindings are those of the
/// recording. What changes between submissions goes through the contents of buffers and
/// textures, which the GPU reads when it runs the list. Dropping it while submissions are in
/// flight is safe: each submission's fence keeps it alive.
pub struct RecordedList {
    inner: Arc<RecordedInner>,
}

pub(crate) struct RecordedInner {
    /// First, so the native body goes before what its commands reference.
    body: Option<Box<dyn RecordedImpl>>,
    device: Device,
    /// The list's id, kept by every submission (device-lost reports).
    id: u64,
    parts: SubmitParts,
    /// Pipelines, binding versions, views, samplers and timestamp queries the commands use.
    _keep: Vec<Keep>,
    /// The group events, shared by the submissions' device-lost records.
    events: Arc<[(u32, GroupEvent)]>,
    label: Mutex<String>,
    /// Native submissions so far: from the second on, a list with builds orders its builds
    /// after the previous execution's (they share its scratch memory).
    submits: AtomicU64,
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<RecordedList>();
};

impl RecordedList {
    pub(crate) fn new(device: Device, id: u64, parts: SubmitParts, keep: Vec<Keep>, events: Arc<[(u32, GroupEvent)]>, label: String, body: Option<Box<dyn RecordedImpl>>) -> Self {
        Self { inner: Arc::new(RecordedInner { body, device, id, parts, _keep: keep, events, label: Mutex::new(label), submits: AtomicU64::new(0) }) }
    }

    /// The label (device-lost reports): the list's at `finish`, or the last `set_label`.
    pub fn label(&self) -> String {
        self.inner.label.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Name the later submissions in device-lost reports.
    pub fn set_label(&self, label: &str) {
        *self.inner.label.lock().unwrap_or_else(|e| e.into_inner()) = label.to_string();
    }

    /// Native submissions so far (tests).
    #[doc(hidden)]
    pub fn debug_submit_count(&self) -> u64 {
        self.inner.submits.load(Ordering::Relaxed)
    }
}

impl Device {
    /// A command list that [`CommandList::finish`] can turn into a [`RecordedList`]. It records
    /// like any list, and can also be submitted once with [`Device::submit`].
    /// `Error::Unsupported` without [`Capabilities::reusable_lists`](crate::Capabilities::reusable_lists).
    pub fn create_reusable_command_list(&self) -> Result<CommandList> {
        self.alive()?;
        if !self.capabilities().reusable_lists {
            return Err(Error::Unsupported("reusable command lists on this device".into()));
        }
        self.new_command_list(true)
    }

    /// Submit a recorded list: the returned [`Fence`] completes when this submission's work is
    /// done. It may be called again before earlier submissions complete; the queue runs them in
    /// order. A failed submission leaves the list usable.
    pub fn submit_recorded(&self, list: &RecordedList) -> Result<Fence> {
        let r = &list.inner;
        if !r.device.same(self) {
            return Err(Error::Value("the recorded list was created by another device".into()));
        }
        self.alive()?;
        // Decided before the device lock (spec §5.1): replaying the operation log comes with it.
        let Some(body) = r.body.as_deref().filter(|b| b.ready()) else {
            return Err(Error::Unsupported("submitting a recorded list whose native body cannot execute now (no operation log yet)".into()));
        };
        let has_builds = r.parts.has_builds();
        let label = if self.lost.breadcrumbs { list.label() } else { String::new() };
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let fence = self.submit_parts(
            state,
            &r.parts,
            |_| {},
            |fixups, full| {
                // Under the device lock: the number follows the queue order (review I-7).
                let n = r.submits.fetch_add(1, Ordering::Relaxed);
                // Every execution builds in the same scratch memory: a full barrier orders this
                // execution's builds after the previous one's.
                body.submit(fixups, full || (has_builds && n > 0))
            },
            |fence, submission| self.lost.record(r.id, submission, label, r.events.clone(), fence),
        )?;
        Ok(Fence::new(fence, vec![list.inner.clone() as Keep], &self.waits, &self.lost))
    }

    /// `submit_recorded` as a future.
    pub fn submit_recorded_async(&self, list: &RecordedList) -> GpuFuture {
        GpuFuture::from_result(self.submit_recorded(list))
    }
}
