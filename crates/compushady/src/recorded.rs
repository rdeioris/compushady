//! Reusable command lists (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md):
//! a list recorded once and submitted many times, each submission with its own fence.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::{CommandListImpl, RecordedImpl};
use crate::command_list::{Keep, SubmitParts};
use crate::fence::{Fence, GpuFuture};
use crate::groups::GroupEvent;
use crate::oplog::LoggedOp;
use crate::{CommandList, Device, Error, QueueKind, Result};

/// A command list closed for reuse by [`CommandList::finish`]: submit it with
/// [`Device::submit_recorded`] (or [`Queue::submit_recorded`](crate::Queue::submit_recorded)
/// on the queue of its kind) as often as needed, also while earlier submissions run.
///
/// A submission runs the commands as they were recorded: push constants, copy regions, the
/// arguments of acceleration structure builds and the pipelines' bindings are those of the
/// recording. What changes between submissions goes through the contents of buffers and
/// textures, which the GPU reads when it runs the list. Dropping it while submissions are in
/// flight is safe: each submission's fence keeps it alive.
///
/// D3D12 and Vulkan execute the recorded native lists again. Metal and WebGPU, whose command
/// buffers run once, record the list again from its operation log at every submission: there
/// the saving is the application's own recording, not the backend's encoding. Timestamp
/// resolves are then decided again at each submission (a slot counts as written if a list
/// submitted earlier wrote it).
pub struct RecordedList {
    inner: Arc<RecordedInner>,
}

pub(crate) struct RecordedInner {
    /// First, so the native body goes before what its commands reference. `None`: every
    /// submission replays `log`.
    body: Option<Box<dyn RecordedImpl>>,
    /// The operation log (spec §5.1): replayed into a one-shot list when the body is missing or
    /// cannot execute now.
    log: Vec<LoggedOp>,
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
    /// Submissions that replayed the log.
    replays: AtomicU64,
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<RecordedList>();
};

impl RecordedList {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(device: Device, id: u64, parts: SubmitParts, keep: Vec<Keep>, events: Arc<[(u32, GroupEvent)]>, label: String, body: Option<Box<dyn RecordedImpl>>, log: Vec<LoggedOp>) -> Self {
        Self {
            inner: Arc::new(RecordedInner {
                body,
                log,
                device,
                id,
                parts,
                _keep: keep,
                events,
                label: Mutex::new(label),
                submits: AtomicU64::new(0),
                replays: AtomicU64::new(0),
            }),
        }
    }

    /// The label (device-lost reports): the list's at `finish`, or the last `set_label`.
    pub fn label(&self) -> String {
        self.inner.label.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Name the later submissions in device-lost reports.
    pub fn set_label(&self, label: &str) {
        *self.inner.label.lock().unwrap_or_else(|e| e.into_inner()) = label.to_string();
    }

    /// The kind of queue the list was recorded for
    /// ([`Device::create_reusable_command_list_for`]): its submissions run there.
    pub fn kind(&self) -> QueueKind {
        self.inner.parts.kind()
    }

    /// Native submissions so far (tests).
    #[doc(hidden)]
    pub fn debug_submit_count(&self) -> u64 {
        self.inner.submits.load(Ordering::Relaxed)
    }

    /// Submissions that replayed the operation log so far (tests).
    #[doc(hidden)]
    pub fn debug_replays(&self) -> u64 {
        self.inner.replays.load(Ordering::Relaxed)
    }
}

impl Device {
    /// A command list that [`CommandList::finish`] can turn into a [`RecordedList`]. It records
    /// like any list, and can also be submitted once with [`Device::submit`].
    /// `Error::Unsupported` without [`Capabilities::reusable_lists`](crate::Capabilities::reusable_lists).
    /// `create_reusable_command_list_for(QueueKind::Main)`.
    pub fn create_reusable_command_list(&self) -> Result<CommandList> {
        self.create_reusable_command_list_for(QueueKind::Main)
    }

    /// [`create_reusable_command_list`](Self::create_reusable_command_list) for a queue of
    /// `kind` (spec 2026-12-02-async-queues §4.6): the list records what a list of
    /// [`create_command_list_for`](Self::create_command_list_for) records, and its
    /// [`RecordedList`] runs on the queue of `kind`.
    pub fn create_reusable_command_list_for(&self, kind: QueueKind) -> Result<CommandList> {
        self.alive()?;
        if !self.capabilities().reusable_lists {
            return Err(Error::Unsupported("reusable command lists on this device".into()));
        }
        self.new_command_list_as(true, None, kind)
    }

    /// Submit a recorded list to the queue of its kind ([`RecordedList::kind`]): the returned
    /// [`Fence`] completes when this submission's work is done. It may be called again before
    /// earlier submissions complete; the queue runs them in order. A failed submission leaves
    /// the list usable.
    pub fn submit_recorded(&self, list: &RecordedList) -> Result<Fence> {
        let r = &list.inner;
        if !r.device.same(self) {
            return Err(Error::Value("the recorded list was created by another device".into()));
        }
        self.alive()?;
        let has_builds = r.parts.has_builds();
        let label = if self.lost.breadcrumbs { list.label() } else { String::new() };
        let (queue, kind) = (r.parts.queue(), r.parts.kind());
        let (body, state) = loop {
            // Decided before the device lock (spec §5.1): a replay records a whole list first.
            let Some(body) = r.body.as_deref().filter(|b| b.ready()) else {
                return self.replay(list);
            };
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            // Every execution of the body holds the lock: ready now, ready at its submit.
            if body.ready() {
                break (body, state);
            }
            // Another submission took the free copy meanwhile: wait for it without the lock
            // (spec 2026-12-02-async-queues §4.9), then try again.
            drop(state);
            self.observe(body.wait_ready())?;
        };
        // Resources shared with another copy end the submission in COMMON (spec
        // 2026-12-08-native-adopt D11): the body stays as recorded, and a settle tail follows it
        // on its queue under the same lock. The tail is recorded first, so that once the body
        // is submitted only the tail's submit can fail.
        let mut tail = self.prepare_rest_tail(&state, &r.parts)?;
        let with_tail = tail.is_some();
        // Until after the lock: what the submissions release drops unlocked.
        let released = crate::backend::AfterLock::begin();
        // With a tail, the queue is held from the body's submit to the tail's (ruling R3): the
        // other copy sharing the device submits before or after both, never between. The hold
        // starts in the backend call, after `submit_parts_locked`'s transition list (on main:
        // its queue's mutex must not be taken under the queue lock), and a failure is observed
        // (a device-lost report locks every queue) only once it is released.
        let mut held = None;
        let submitted = self.submit_parts_locked(
            state,
            &r.parts,
            None,
            Some(body),
            |_, _| {},
            |_, fixups, full, waits| {
                if with_tail {
                    held = self.inner.hold_queue(queue);
                }
                // Under the device lock: the number follows the queue order (review I-7).
                let n = r.submits.fetch_add(1, Ordering::Relaxed);
                // Every execution builds in the same scratch memory: a full barrier orders this
                // execution's builds after the previous one's.
                let fence = body.submit(fixups, full || (has_builds && n > 0), waits);
                if fence.is_err() {
                    held = None;
                }
                fence
            },
            |fence, submission| self.lost.record(queue, kind, r.id, submission, label, r.events.clone(), fence),
        );
        let (fence, read, mut state) = match submitted {
            Ok(s) => s,
            Err(e) => {
                drop(held);
                return Err(e);
            }
        };
        let tail = tail.take().map(|t| self.submit_rest_tail(&mut state, &r.parts, t));
        drop(held);
        let tail = tail.map(|t| self.observe(t));
        drop(state);
        drop(released);
        let mut keep = vec![list.inner.clone() as Keep];
        keep.extend(read);
        match tail {
            None => Ok(Fence::new(fence, queue, keep, &self.waits, &self.lost)),
            // The caller's fence is the tail's: it covers the body too (queue order).
            Some(Ok(tail)) => Ok(Fence::new(tail, queue, keep, &self.waits, &self.lost)),
            Some(Err(e)) => {
                // The body runs without its tail: what it uses (the BLASes its builds read among
                // them) stays alive until it completes. A loss is sticky by now, and the wait
                // returns at once. The resting resources stay where the body left them in this
                // copy's state, and its next submission that uses them settles them again.
                let _ = Device::finish(Fence::new(fence, queue, keep, &self.waits, &self.lost));
                Err(e)
            }
        }
    }

    /// Submit `list` by recording its operation log again into a one-shot list (spec §5.1),
    /// with the list's id, current label and group event numbers: the device-lost table sees a
    /// submission of the recorded list. A failure leaves the recorded list usable.
    fn replay(&self, list: &RecordedList) -> Result<Fence> {
        let r = &list.inner;
        let mut one_shot = self.new_command_list_as(false, Some(r.id), r.parts.kind())?;
        let label = list.label();
        if !label.is_empty() {
            one_shot.set_label(&label);
        }
        crate::oplog::replay(&mut one_shot, &r.log)?;
        let fence = self.submit_replay(one_shot, r.events.clone(), list.inner.clone() as Keep)?;
        r.replays.fetch_add(1, Ordering::Relaxed);
        Ok(fence)
    }

    /// The backend list of a second native copy of the recorded list `id` (spec §5.2): `log`
    /// recorded again, with the same snapshots, into a one-shot list of `kind` labelled `label`.
    pub(crate) fn native_copy(&self, id: u64, kind: QueueKind, label: &str, log: &[LoggedOp]) -> Result<Box<dyn CommandListImpl>> {
        let mut list = self.new_command_list_as(false, Some(id), kind)?;
        if !label.is_empty() {
            list.set_label(label);
        }
        crate::oplog::replay(&mut list, log)?;
        Ok(list.into_inner())
    }

    /// `submit_recorded` as a future.
    pub fn submit_recorded_async(&self, list: &RecordedList) -> GpuFuture {
        GpuFuture::from_result(self.submit_recorded(list))
    }
}
