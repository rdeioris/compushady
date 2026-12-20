//! Device loss (spec 2026-11-28-timestamps-debugging-design §6): the sticky lost state a device
//! shares with its fences and objects, and the report built when the loss is first detected.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::backend::{DeviceImpl, FenceImpl, LostInfo, QueueIndex};
use crate::groups::GroupEvent;
use crate::{Error, QueueKind, Result};

/// What compushady knows about a lost device, with breadcrumbs enabled.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceLostReport {
    /// Label of the command list that was executing, as far as the breadcrumbs tell ("" when
    /// unknown or unlabelled).
    ///
    /// D3D12 DRED names the list itself; when the failure is in the barriers compushady put
    /// before the list, the label is given without D3D12's " (barriers)" suffix and `details`
    /// says so. Metal names the list of the failed command buffer; work Metal runs outside
    /// lists (presenting, the empty build of a new TLAS) has no list (id 0), so a failure there
    /// is told by the numbers and fences below. Vulkan with VK_AMD_buffer_marker names the
    /// earliest submitted list that did not reach its end marker: the queue runs in order, so
    /// that list hung, also when the hang comes after its last group event or the list has no
    /// groups.
    ///
    /// Otherwise (NV checkpoints, or a backend list no longer among the last 64) the list is
    /// picked from the group events the GPU reached, numbered as they are recorded: exact only
    /// when lists are recorded in submission order, and a hang after a list's last group event,
    /// or in a list without groups, can be blamed on the next or the previous list with groups.
    /// Without a reached event (no markers, WebGPU, D3D12 without DRED output), the earliest of
    /// the last 64 lists whose fence is not done is named, or the last one when every fence
    /// reads done (after a D3D12 removal, and on WebGPU): that can be another list than the one
    /// that failed.
    pub list: String,
    /// The debug groups the GPU had entered in that list and not left, outermost first.
    ///
    /// On Metal the GPU reports encoders, not groups: a fault inside an encoder is attributed to
    /// the groups open at that encoder's start: a group pushed inside a render pass's encoder is
    /// not seen.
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
    /// The device's number (from 1) of the submission named by `list`, 0 when no submitted list
    /// is named. A recorded list submitted several times shares its group numbers between its
    /// submissions: the earliest of them whose fence is not done is named (the queue runs them
    /// in order), else the last.
    pub submission: u64,
    /// The kind of the queue `list` was submitted to (`Main` when no list is named).
    pub queue: QueueKind,
    /// One candidate per device queue that had lists among the last submitted ones, in queue
    /// order (spec 2026-12-02-async-queues §7): each queue runs its lists in order, but the
    /// queues run concurrently, so the list that failed on one queue can be far behind the work
    /// the others reached. A queue's candidate is the list the backend knows did not finish on
    /// it (Vulkan's AMD end markers), else the one its group events reached point at, else its
    /// earliest list whose fence is not done (or its last). `list` is one of them, or a list the
    /// backend names otherwise (D3D12 DRED, Metal's failed command buffer).
    pub candidates: Vec<LostCandidate>,
}

/// A queue's list that may have failed ([`DeviceLostReport::candidates`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LostCandidate {
    /// The kind of list (a physical queue may serve two kinds where they share it).
    pub queue: QueueKind,
    /// Its label ("" when unlabelled).
    pub list: String,
    /// The device's number of the submission (see [`DeviceLostReport::submission`]).
    pub submission: u64,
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
    /// The last `MAX_IN_FLIGHT` submitted lists of each physical queue, oldest first (with
    /// breadcrumbs only; each queue keeps its own order, spec 2026-12-02-async-queues §7). Finished
    /// lists stay: a fence that reads done (dropped, or completed by a reset) does not prove the
    /// list ran (review of Task 7, Important 1).
    table: Mutex<VecDeque<InFlight>>,
    /// Numbers of the device's command lists, from 1.
    list_ids: AtomicU64,
    /// Numbers of the device's submissions, from 1.
    submissions: AtomicU64,
}

/// A submitted list, kept for reports.
#[derive(Clone)]
pub(crate) struct InFlight {
    /// The physical queue it was submitted on, and its kind.
    pub queue: QueueIndex,
    pub kind: QueueKind,
    pub id: u64,
    /// The submission's number: a recorded list keeps its `id` across its submissions.
    pub submission: u64,
    pub label: String,
    /// Shared by the submissions of a recorded list.
    pub events: Arc<[(u32, GroupEvent)]>,
    /// The fence is done, or dropped; latched (review I-3, M-11).
    pub done: Arc<dyn Fn() -> bool + Send + Sync>,
}

/// Lists kept per physical queue (the oldest go first).
const MAX_IN_FLIGHT: usize = 64;

/// The report of `info` against the lists in flight, oldest first (Q11, rewritten after review
/// I-3). Pure: it must not call back into `Lost` (it runs while the loss is being set).
pub(crate) fn assemble(lists: &[InFlight], info: LostInfo) -> DeviceLostReport {
    let mut r = DeviceLostReport { fault_address: info.fault_address, fault_resources: info.fault_resources, details: info.details, ..Default::default() };
    if let Some((list, open, last)) = info.groups {
        // DRED names its node by the list's label, and D3D12 names a list's barrier prefix
        // "<label> (barriers)": report the list's own label.
        let list = match list.strip_suffix(" (barriers)") {
            Some(label) => {
                note(&mut r.details, format!("DRED: the failure is in the barriers before list '{label}'"));
                label.to_string()
            }
            None => list,
        };
        // Say when no list kept has the name (review M-14).
        if !lists.is_empty() && !lists.iter().any(|l| l.label == list) {
            note(&mut r.details, format!("DRED's list '{list}' is not among the last {} lists submitted", lists.len()));
        }
        let named = earliest_unfinished(lists, |l| l.label == list);
        r.submission = named.map_or(0, |l| l.submission);
        r.queue = named.map_or(QueueKind::Main, |l| l.kind);
        r.candidates = candidates(lists, &info.unfinished, &[]).into_iter().map(candidate).collect();
        r.list = list;
        // DRED holds the full names the backend was given: reports keep `MAX_GROUP_NAME` bytes.
        r.open_groups = open.iter().map(|n| crate::groups::stored_name(n)).collect();
        r.last_completed = last.map(|n| crate::groups::stored_name(&n));
        return r;
    }
    // Numbers are device-wide and increase in submission order (when lists are recorded in it).
    let reached_all: Vec<u32> = info.open_at.iter().chain(&info.completed_at).copied().collect();
    let reached = reached_all.iter().copied().max();
    let all: Vec<&InFlight> = lists.iter().collect();
    let per_queue = candidates(lists, &info.unfinished, &reached_all);
    r.candidates = per_queue.iter().copied().map(candidate).collect();
    let faulting = match (info.list, reached) {
        // The list the backend names, else (no longer kept) only what the numbers tell: never a
        // list known to be the wrong one (review of Task 7, Minor 1).
        (Some(id), _) => earliest_unfinished(lists, |l| l.id == id).or_else(|| {
            note(&mut r.details, format!("the failed list (#{id}) is not among the last {} lists submitted", lists.len()));
            reached.and_then(|n| by_number(&all, n))
        }),
        // With several queues, the highest number reached can belong to a queue far ahead of
        // the one that failed (spec 2026-12-02-async-queues §7): a queue's candidate that
        // stopped inside its list (an event of it beyond what its queue reached) comes first,
        // the earliest submitted of them.
        (None, Some(n)) => {
            let inside = || per_queue.iter().filter(|l| stopped_inside(l, lists, &reached_all)).min_by_key(|l| l.submission).copied();
            (if per_queue.len() > 1 { inside() } else { None }).or_else(|| by_number(&all, n)).or(lists.last())
        }
        (None, None) => lists.iter().find(|l| !(l.done)()).or(lists.last()),
    };
    let Some(faulting) = faulting else { return r };
    r.queue = faulting.kind;
    // The submissions of a recorded list share its id and its events: the numbers cannot tell
    // them apart.
    let faulting = earliest_unfinished(lists, |l| l.id == faulting.id).unwrap_or(faulting);
    r.list = faulting.label.clone();
    r.submission = faulting.submission;
    let mine = |seqs: &[u32]| seqs.iter().copied().filter(|s| faulting.events.iter().any(|(e, _)| e == s)).max();
    if let Some(open) = mine(&info.open_at) {
        r.open_groups = crate::groups::stack_at(&faulting.events, open);
    }
    if let Some(done) = mine(&info.completed_at) {
        r.last_completed = crate::groups::completed_at(&faulting.events, done);
    }
    r
}

/// The earliest of `lists` with an event beyond number `n`, else the one holding `n`.
fn by_number<'a>(lists: &[&'a InFlight], n: u32) -> Option<&'a InFlight> {
    let last_of = |l: &InFlight| l.events.last().map(|(s, _)| *s);
    lists.iter().find(|l| last_of(l).is_some_and(|last| last > n)).or_else(|| lists.iter().find(|l| l.events.iter().any(|(s, _)| *s == n))).copied()
}

/// The highest of `reached` that is an event of a list on `queue`.
fn reached_on(lists: &[&InFlight], reached: &[u32]) -> Option<u32> {
    reached.iter().copied().filter(|n| lists.iter().any(|l| l.events.iter().any(|(s, _)| s == n))).max()
}

/// `l` has an event beyond the numbers its queue reached (it was running, or about to).
fn stopped_inside(l: &InFlight, lists: &[InFlight], reached: &[u32]) -> bool {
    let mine: Vec<&InFlight> = lists.iter().filter(|x| x.queue == l.queue).collect();
    match (reached_on(&mine, reached), l.events.last()) {
        (Some(n), Some((last, _))) => *last > n,
        _ => false,
    }
}

/// One candidate per physical queue of `lists`, in queue order (spec 2026-12-02-async-queues
/// §7): the list the backend knows did not finish there (`unfinished`), else the one the
/// numbers `reached` on that queue point at, else its earliest unfinished.
fn candidates<'a>(lists: &'a [InFlight], unfinished: &[u64], reached: &[u32]) -> Vec<&'a InFlight> {
    let mut queues: Vec<QueueIndex> = lists.iter().map(|l| l.queue).collect();
    queues.sort_unstable();
    queues.dedup();
    queues
        .into_iter()
        .filter_map(|q| {
            let mine: Vec<&InFlight> = lists.iter().filter(|l| l.queue == q).collect();
            let named = mine.iter().find(|l| unfinished.contains(&l.id)).map(|l| l.id);
            let pick = match named {
                Some(id) => mine.iter().filter(|l| l.id == id).find(|l| !(l.done)()).or_else(|| mine.iter().rfind(|l| l.id == id)).copied(),
                None => reached_on(&mine, reached).and_then(|n| by_number(&mine, n)),
            };
            pick.or_else(|| mine.iter().find(|l| !(l.done)()).copied()).or_else(|| mine.last().copied())
        })
        .collect()
}

fn candidate(l: &InFlight) -> LostCandidate {
    LostCandidate { queue: l.kind, list: l.label.clone(), submission: l.submission }
}

/// Among the lists `pick` selects, the earliest whose fence is not done (the queue runs them in
/// order), else the last.
fn earliest_unfinished(lists: &[InFlight], pick: impl Fn(&InFlight) -> bool) -> Option<&InFlight> {
    lists.iter().filter(|l| pick(l)).find(|l| !(l.done)()).or_else(|| lists.iter().rfind(|l| pick(l)))
}

/// Append a line to a report's `details`.
pub(crate) fn note(details: &mut String, line: String) {
    if !details.is_empty() {
        details.push('\n');
    }
    details.push_str(&line);
}

impl Lost {
    pub(crate) fn new(device: &Arc<dyn DeviceImpl>, breadcrumbs: bool) -> Arc<Self> {
        Arc::new(Self { state: OnceLock::new(), device: Some(Arc::downgrade(device)), breadcrumbs, seq: AtomicU32::new(0), table: Mutex::default(), list_ids: AtomicU64::new(0), submissions: AtomicU64::new(0) })
    }

    /// Without a backend (unit tests).
    #[cfg(test)]
    pub(crate) fn detached(breadcrumbs: bool) -> Arc<Self> {
        Arc::new(Self { state: OnceLock::new(), device: None, breadcrumbs, seq: AtomicU32::new(0), table: Mutex::default(), list_ids: AtomicU64::new(0), submissions: AtomicU64::new(0) })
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
        Self::to_error(self.state.get_or_init(|| {
            let reason = match self.device.as_ref().and_then(Weak::upgrade) {
                Some(d) => d.specific_lost_reason(reason),
                None => reason,
            };
            (reason, self.report())
        }))
    }

    /// The report of a loss detected now. Runs inside `state`'s initialisation: nothing it
    /// calls may come back into `Lost` (`check`, `mark`, `observe`, `poll`).
    fn report(&self) -> Option<Box<DeviceLostReport>> {
        self.current_report().map(Box::new)
    }

    /// The report now, without marking the device lost (`None` without breadcrumbs).
    pub(crate) fn current_report(&self) -> Option<DeviceLostReport> {
        if !self.breadcrumbs {
            return None;
        }
        let info = self.device.as_ref().and_then(Weak::upgrade).map(|d| d.lost_info()).unwrap_or_default();
        let lists: Vec<InFlight> = self.table.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
        Some(assemble(&lists, info))
    }

    /// The in-flight table (tests).
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> Vec<InFlight> {
        self.table.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    /// The next list id (from 1).
    pub(crate) fn next_list_id(&self) -> u64 {
        self.list_ids.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The next submission number (from 1); taken under the device state lock, so numbers follow
    /// the queue order.
    pub(crate) fn next_submission(&self) -> u64 {
        self.submissions.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// A submitted list, when breadcrumbs are on: the table keeps the last `MAX_IN_FLIGHT`, done
    /// or not. Keeps only a `Weak` of the fence (review M-11), so nothing stays alive for it: a
    /// dropped fence reads done, and "done" latches (review I-3: after a loss, Vulkan's query
    /// fails and would read "not done" again). Done-ness matters only without reached numbers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(&self, queue: QueueIndex, kind: QueueKind, id: u64, submission: u64, label: String, events: impl Into<Arc<[(u32, GroupEvent)]>>, fence: &Arc<dyn FenceImpl>) {
        if !self.breadcrumbs {
            return;
        }
        let events = events.into();
        let weak = Arc::downgrade(fence);
        let latched = AtomicBool::new(false);
        let done = move || {
            if latched.load(Ordering::Relaxed) {
                return true;
            }
            let d = weak.upgrade().is_none_or(|f| f.is_done());
            if d {
                latched.store(true, Ordering::Relaxed);
            }
            d
        };
        let mut t = self.table.lock().unwrap_or_else(|e| e.into_inner());
        // A busy queue does not evict another queue's lists.
        while t.iter().filter(|l| l.queue == queue).count() >= MAX_IN_FLIGHT {
            let oldest = t.iter().position(|l| l.queue == queue).unwrap();
            t.remove(oldest);
        }
        t.push_back(InFlight { queue, kind, id, submission, label, events, done: Arc::new(done) });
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
        assert_eq!(lost.next_list_id(), 1);
        assert_eq!(lost.next_list_id(), 2);
        assert_eq!(lost.next_submission(), 1);
        assert_eq!(lost.next_submission(), 2);
    }

    /// Submissions 1 and 2 of one recorded list (they share its events), done or not.
    fn repeated(done: [bool; 2]) -> Vec<InFlight> {
        let events: Arc<[(u32, GroupEvent)]> = frame(0).into();
        (0..2).map(|i| InFlight { queue: 0, kind: QueueKind::Main, id: 7, submission: i as u64 + 1, label: "tick".into(), events: events.clone(), done: Arc::new(move || done[i]) }).collect()
    }

    #[test]
    fn repeated_submissions_name_the_earliest_unfinished() {
        let inside = || LostInfo { open_at: vec![3], completed_at: vec![2], ..Default::default() };
        // The first is done: the second.
        let r = assemble(&repeated([true, false]), inside());
        assert_eq!((r.list.as_str(), r.submission), ("tick", 2));
        assert_eq!(r.open_groups, ["frame", "shadows", "cascade 2"]);
        // Neither is done: the first (the queue runs them in order).
        assert_eq!(assemble(&repeated([false, false]), inside()).submission, 1);
        // Both are done: the last.
        assert_eq!(assemble(&repeated([true, true]), inside()).submission, 2);
        // The last event reached is the list's last: the same rule.
        let end = LostInfo { open_at: vec![7], completed_at: vec![7], ..Default::default() };
        assert_eq!(assemble(&repeated([true, false]), end).submission, 2);
        // Nothing reached: the earliest unfinished.
        assert_eq!(assemble(&repeated([true, false]), LostInfo::default()).submission, 2);
    }

    #[test]
    fn a_named_list_submitted_twice_names_the_earliest_unfinished() {
        let r = assemble(&repeated([true, false]), LostInfo { list: Some(7), ..Default::default() });
        assert_eq!(r.submission, 2);
        let r = assemble(&repeated([true, false]), LostInfo { groups: Some(("tick".into(), Vec::new(), None)), ..Default::default() });
        assert_eq!((r.list.as_str(), r.submission), ("tick", 2));
    }

    fn list(id: u64, label: &str, done: bool, events: &[(u32, GroupEvent)]) -> InFlight {
        InFlight { queue: 0, kind: QueueKind::Main, id, submission: id, label: label.into(), events: events.to_vec().into(), done: Arc::new(move || done) }
    }

    fn frame(base: u32) -> Vec<(u32, GroupEvent)> {
        vec![
            (base + 1, GroupEvent::Push("frame".into())),
            (base + 2, GroupEvent::Push("shadows".into())),
            (base + 3, GroupEvent::Push("cascade 2".into())),
            (base + 4, GroupEvent::Pop),
            (base + 5, GroupEvent::Pop),
            (base + 6, GroupEvent::Marker("lighting".into())),
            (base + 7, GroupEvent::Pop),
        ]
    }

    #[test]
    fn the_reached_numbers_pick_the_faulting_list() {
        // Frame 1 finished but was not pruned, and after a Vulkan loss it reads "not done"
        // (review I-3): the numbers, not the fences, decide.
        let lists = [list(1, "frame 1", false, &frame(0)), list(2, "frame 2", false, &frame(10)), list(3, "frame 3", false, &frame(20))];
        // The GPU reached event 13 of frame 2 (and 7, the last of frame 1).
        let info = LostInfo { open_at: vec![7, 13], completed_at: vec![7, 13], ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!(r.list, "frame 2");
        assert_eq!(r.open_groups, ["frame", "shadows", "cascade 2"]);
        assert_eq!(r.last_completed, None);
        let info = LostInfo { open_at: vec![15], completed_at: vec![15], ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!(r.open_groups, ["frame"]);
        assert_eq!(r.last_completed.as_deref(), Some("shadows"));
        // Frame 1 completed and frame 2 reached nothing: frame 2, with no groups.
        let r = assemble(&lists, LostInfo { open_at: vec![7], completed_at: vec![7], ..Default::default() });
        assert_eq!(r.list, "frame 2");
        assert!(r.open_groups.is_empty(), "{r:?}");
        // The last event of the last list reached: that list.
        let r = assemble(&lists, LostInfo { open_at: vec![27], completed_at: vec![27], ..Default::default() });
        assert_eq!(r.list, "frame 3");
    }

    #[test]
    fn a_backend_named_list_wins_over_fences() {
        // Metal: the failed command buffer's list, though it reads done and later ones run.
        let lists = [list(1, "frame 1", true, &frame(0)), list(2, "frame 2", true, &frame(10)), list(3, "frame 3", false, &frame(20))];
        let r = assemble(&lists, LostInfo { list: Some(2), open_at: vec![13], completed_at: vec![12], ..Default::default() });
        assert_eq!(r.list, "frame 2");
        assert_eq!(r.open_groups, ["frame", "shadows", "cascade 2"]);
        assert_eq!(r.last_completed, None);
    }

    /// Reads done while `done` is set (review R19: the latch is tested with a fence that turns
    /// back to "not done", as a failing Vulkan query does after a loss).
    struct FlipFence(AtomicBool);

    impl FenceImpl for FlipFence {
        fn is_done(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
        fn wait(&self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn done_latches_and_dropped_fences_count_as_done() {
        let lost = Lost::detached(true);
        // Not done, then dropped: it counts as done, and the table neither keeps it alive nor
        // forgets the list.
        let fence: Arc<dyn FenceImpl> = Arc::new(FlipFence(AtomicBool::new(false)));
        let weak = Arc::downgrade(&fence);
        lost.record(0, QueueKind::Main, 1, 1, "a".into(), Vec::new(), &fence);
        drop(fence);
        assert!(weak.upgrade().is_none(), "the table keeps no fence alive");
        let flip = Arc::new(FlipFence(AtomicBool::new(false)));
        let flip_dyn: Arc<dyn FenceImpl> = flip.clone();
        lost.record(0, QueueKind::Main, 2, 2, "b".into(), Vec::new(), &flip_dyn);
        let t = lost.table.lock().unwrap();
        assert_eq!(t.iter().map(|l| l.id).collect::<Vec<_>>(), [1, 2]);
        assert!((t[0].done)(), "a dropped fence reads done");
        assert!(!(t[1].done)());
        flip.0.store(true, Ordering::Relaxed);
        assert!((t[1].done)());
        flip.0.store(false, Ordering::Relaxed);
        assert!((t[1].done)(), "done latches");
    }

    #[test]
    fn a_hung_list_whose_fence_was_dropped_is_still_named() {
        // Fire and forget: the hung list's fence is dropped (it reads done), a later list is
        // submitted, then the loss is found with markers reached in the hung list.
        let lost = Lost::detached(true);
        let hung: Arc<dyn FenceImpl> = Arc::new(FlipFence(AtomicBool::new(false)));
        lost.record(0, QueueKind::Main, 1, 1, "frame 1".into(), frame(0), &hung);
        drop(hung);
        let next: Arc<dyn FenceImpl> = Arc::new(FlipFence(AtomicBool::new(false)));
        lost.record(0, QueueKind::Main, 2, 2, "frame 2".into(), frame(10), &next);
        let lists: Vec<InFlight> = lost.table.lock().unwrap().iter().cloned().collect();
        let r = assemble(&lists, LostInfo { open_at: vec![3], completed_at: vec![3], ..Default::default() });
        assert_eq!(r.list, "frame 1");
        assert_eq!(r.open_groups, ["frame", "shadows", "cascade 2"]);
    }

    #[test]
    fn the_table_keeps_the_last_lists() {
        let lost = Lost::detached(true);
        let fence: Arc<dyn FenceImpl> = Arc::new(crate::backend::SignaledFence);
        for id in 1..=MAX_IN_FLIGHT as u64 + 1 {
            lost.record(0, QueueKind::Main, id, id, format!("list {id}"), Vec::new(), &fence);
        }
        let t = lost.table.lock().unwrap();
        assert_eq!(t.len(), MAX_IN_FLIGHT);
        assert_eq!((t.front().unwrap().id, t.back().unwrap().id), (2, MAX_IN_FLIGHT as u64 + 1));
    }

    #[test]
    fn each_queue_keeps_its_last_lists() {
        let lost = Lost::detached(true);
        let fence: Arc<dyn FenceImpl> = Arc::new(crate::backend::SignaledFence);
        lost.record(1, QueueKind::Compute, 1, 1, "compute".into(), Vec::new(), &fence);
        for id in 2..=MAX_IN_FLIGHT as u64 + 2 {
            lost.record(0, QueueKind::Main, id, id, format!("list {id}"), Vec::new(), &fence);
        }
        // The main queue's oldest went; the compute queue's only list stays.
        let t = lost.table.lock().unwrap();
        assert_eq!(t.len(), MAX_IN_FLIGHT + 1);
        assert_eq!((t[0].queue, t[0].id), (1, 1));
        assert_eq!((t[1].queue, t[1].id), (0, 3));
    }

    fn on(queue: QueueIndex, kind: QueueKind, id: u64, label: &str, events: &[(u32, GroupEvent)]) -> InFlight {
        InFlight { queue, kind, id, submission: id, label: label.into(), events: events.to_vec().into(), done: Arc::new(|| false) }
    }

    #[test]
    fn the_numbers_pick_one_candidate_per_queue() {
        // Main reached event 13 of frame 2 and stopped there; the compute queue ran ahead to the
        // end of its second list (37). The highest number alone would blame the compute list.
        let lists = [
            on(0, QueueKind::Main, 1, "frame 1", &frame(0)),
            on(1, QueueKind::Compute, 2, "refit 1", &frame(20)),
            on(0, QueueKind::Main, 3, "frame 2", &frame(10)),
            on(1, QueueKind::Compute, 4, "refit 2", &frame(30)),
        ];
        let info = || LostInfo { open_at: vec![7, 13, 27, 37], completed_at: vec![7, 13, 27, 37], ..Default::default() };
        let r = assemble(&lists, info());
        assert_eq!((r.list.as_str(), r.queue, r.submission), ("frame 2", QueueKind::Main, 3));
        assert_eq!(r.open_groups, ["frame", "shadows", "cascade 2"]);
        let picked: Vec<(QueueKind, &str)> = r.candidates.iter().map(|c| (c.queue, c.list.as_str())).collect();
        assert_eq!(picked, [(QueueKind::Main, "frame 2"), (QueueKind::Compute, "refit 2")]);
        // The backend names the unfinished list of each queue (Vulkan's AMD end markers).
        let r = assemble(&lists, LostInfo { list: Some(2), unfinished: vec![3, 2], ..info() });
        assert_eq!((r.list.as_str(), r.queue), ("refit 1", QueueKind::Compute));
        let picked: Vec<&str> = r.candidates.iter().map(|c| c.list.as_str()).collect();
        assert_eq!(picked, ["frame 2", "refit 1"]);
        // One queue: the numbers decide as before, with one candidate.
        let main = [on(0, QueueKind::Main, 1, "frame 1", &frame(0)), on(0, QueueKind::Main, 3, "frame 2", &frame(10))];
        let r = assemble(&main, LostInfo { open_at: vec![13], completed_at: vec![13], ..Default::default() });
        assert_eq!((r.list.as_str(), r.candidates.len()), ("frame 2", 1));
    }

    #[test]
    fn a_named_list_no_longer_kept_falls_back_to_the_numbers() {
        let lists = [list(2, "frame 2", true, &frame(10)), list(3, "frame 3", false, &frame(20))];
        // List 1 was evicted: the numbers say frame 2.
        let r = assemble(&lists, LostInfo { list: Some(1), open_at: vec![13], completed_at: vec![13], ..Default::default() });
        assert_eq!(r.list, "frame 2");
        assert!(r.details.contains("#1"), "{}", r.details);
        // Nothing reached: no list, never the last one.
        let r = assemble(&lists, LostInfo { list: Some(1), ..Default::default() });
        assert_eq!(r.list, "");
        assert!(r.open_groups.is_empty());
    }

    #[test]
    fn without_breadcrumbs_nothing_is_recorded() {
        let lost = Lost::detached(false);
        let fence: Arc<dyn FenceImpl> = Arc::new(crate::backend::SignaledFence);
        lost.record(0, QueueKind::Main, 1, 1, "a".into(), Vec::new(), &fence);
        assert!(lost.table.lock().unwrap().is_empty());
        assert_eq!(lost.current_report(), None);
    }

    #[test]
    fn nothing_reached_leaves_the_groups_empty() {
        let lists = [list(2, "frame 2", false, &frame(10))];
        let r = assemble(&lists, LostInfo { details: "no marker extension".into(), ..Default::default() });
        assert_eq!(r.list, "frame 2");
        assert!(r.open_groups.is_empty() && r.last_completed.is_none());
        assert!(r.details.contains("no marker extension"));
    }

    #[test]
    fn backend_groups_win() {
        let lists = [list(2, "frame 2", false, &frame(10))];
        let info = LostInfo { groups: Some(("dred list".into(), vec!["a".into()], Some("b".into()))), fault_address: Some(0x1000), fault_resources: vec!["albedo".into()], ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!((r.list.as_str(), r.open_groups.clone(), r.last_completed.clone()), ("dred list", vec!["a".to_string()], Some("b".to_string())));
        assert_eq!((r.fault_address, r.fault_resources.clone()), (Some(0x1000), vec!["albedo".to_string()]));
        assert!(r.details.contains("'dred list' is not among the last 1 lists"), "{}", r.details);
        // A list's barrier prefix is that list, named by its label.
        let info = LostInfo { groups: Some(("frame 2 (barriers)".into(), Vec::new(), None)), ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!(r.list, "frame 2");
        assert_eq!(r.details, "DRED: the failure is in the barriers before list 'frame 2'");
        // DRED has the whole names the backend got: the report keeps 64 bytes, as elsewhere.
        let long = "g".repeat(100);
        let r = assemble(&lists, LostInfo { groups: Some(("frame 2".into(), vec![long.clone()], Some(long))), ..Default::default() });
        assert_eq!((r.open_groups, r.last_completed), (vec!["g".repeat(64)], Some("g".repeat(64))));
    }
}
