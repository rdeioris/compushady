//! GPU timestamps (spec 2026-11-28-timestamps-debugging-design §3).

use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use crate::backend::{TimestampRun, TimestampsImpl};
use crate::tracker::DeviceState;
use crate::{Device, Error, QueueKind, Result};

/// What wrote a slot last, as seen at record time (spec 2026-12-02-async-queues §5): nothing, a
/// list of another kind than copy, or a copy list (D3D12 keeps those in a second heap).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Slot {
    #[default]
    Unwritten,
    Written,
    WrittenOnCopy,
}

impl Slot {
    /// The tag a write on a list of `kind` leaves.
    pub(crate) fn by(kind: QueueKind) -> Slot {
        if kind == QueueKind::Copy { Slot::WrittenOnCopy } else { Slot::Written }
    }
}

/// The slots submitted lists wrote, shared by a set's handles and the lists that use it. Its
/// address is the set's tracker key (spec 2026-12-02-async-queues §5: one subresource per
/// slot, waits only); the records are forgotten when the last holder drops it, before its
/// memory can go to anything else.
pub(crate) struct Written {
    pub(crate) slots: Mutex<Vec<Slot>>,
    state: Weak<Mutex<DeviceState>>,
}

impl Written {
    /// The record of a new set of `count` slots of `device`, all unwritten.
    pub(crate) fn new(device: &Device, count: u32) -> Arc<Self> {
        let written = Arc::new(Written { slots: Mutex::new(vec![Slot::Unwritten; count as usize]), state: Arc::downgrade(&device.state) });
        // Whatever an object freed at this address left is not this set's.
        device.state.lock().unwrap_or_else(|e| e.into_inner()).forget(written.key());
        written
    }

    /// The tracker key of the set.
    pub(crate) fn key(self: &Arc<Self>) -> crate::tracker::ResourceKey {
        Arc::as_ptr(self) as usize
    }
}

impl Drop for Written {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade() {
            state.lock().unwrap_or_else(|e| e.into_inner()).forget(self as *const Written as usize);
        }
    }
}

/// `count()` timestamp slots ([`Device::create_timestamps`]): written by
/// [`CommandList::write_timestamp`](crate::CommandList::write_timestamp), resolved into buffers
/// as little-endian u64 ticks ([`Queue::timestamp_period_ns`](crate::Queue::timestamp_period_ns)
/// nanoseconds each, for the queue that wrote them).
///
/// One set may be written and resolved on every queue: a slot is tracked like a resource, so a
/// resolve waits on the GPU for the list that wrote the slot on another queue, and two writes
/// of a slot on different queues run in submission order (spec 2026-12-02-async-queues §5).
/// Ticks of different queues are comparable only approximately: within a couple of
/// microseconds on D3D12, one clock on Vulkan and Metal on the devices measured.
#[derive(Clone)]
pub struct TimestampQueries {
    pub(crate) inner: Arc<dyn TimestampsImpl>,
    count: u32,
    pub(crate) device: Device,
    /// Slots a submitted list wrote (Q2), and with which kind of list.
    pub(crate) written: Arc<Written>,
}

impl TimestampQueries {
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    /// The backend's own record of the name (tests; `None` where the API has no query).
    #[doc(hidden)]
    pub fn debug_native_label(&self) -> Option<String> {
        self.inner.debug_native_label()
    }
}

impl Device {
    /// `count` timestamp slots; `Error::Unsupported` without
    /// [`Capabilities::timestamps`](crate::Capabilities::timestamps).
    pub fn create_timestamps(&self, count: u32) -> Result<TimestampQueries> {
        self.alive()?;
        if !self.capabilities().timestamps {
            return Err(Error::Unsupported(format!("timestamps on this {} device", self.backend().name())));
        }
        if count == 0 {
            return Err(Error::Value("a TimestampQueries needs at least one slot".into()));
        }
        let inner = self.observe(self.inner.create_timestamps(count))?;
        let written = Written::new(self, count);
        Ok(TimestampQueries { inner, count, device: self.clone(), written })
    }

    /// Nanoseconds per tick of timestamps written on the main queue
    /// ([`Queue::timestamp_period_ns`](crate::Queue::timestamp_period_ns) for the others).
    pub fn timestamp_period_ns(&self) -> f64 {
        self.inner.timestamp_period_ns()
    }
}

/// A resolve of slots `range` into `buffer_size` bytes at `offset` fits (spec §3.1).
pub(crate) fn check_range(count: u32, range: &Range<u32>, offset: u64, buffer_size: u64) -> Result<()> {
    if range.start >= range.end || range.end > count {
        return Err(Error::Value(format!("timestamp range {range:?} is empty or outside the {count} slots")));
    }
    if offset % 8 != 0 {
        return Err(Error::Value(format!("resolve offset {offset} is not a multiple of 8")));
    }
    let n = range.end - range.start;
    // Checked: C, Python and JS callers pass any offset, and a wrapped sum would pass.
    let Some(end) = offset.checked_add(8 * n as u64) else {
        return Err(Error::Value(format!("resolving {n} slots at offset {offset} overflows")));
    };
    if end > buffer_size {
        return Err(Error::Value(format!("resolving {n} slots at offset {offset} needs {end} bytes, the buffer has {buffer_size}")));
    }
    Ok(())
}

/// `range` cut into runs of slots with the same tag.
pub(crate) fn runs(range: Range<u32>, written: impl Fn(u32) -> Slot) -> Vec<(Range<u32>, Slot)> {
    let mut out: Vec<(Range<u32>, Slot)> = Vec::new();
    for i in range {
        let w = written(i);
        match out.last_mut() {
            Some((r, last)) if *last == w && r.end == i => r.end = i + 1,
            _ => out.push((i..i + 1, w)),
        }
    }
    out
}

/// `runs` with each run's destination: slot `s` goes to `offset + 8 * (s - first slot)` (R11).
pub(crate) fn placed_runs(range: Range<u32>, offset: u64, written: impl Fn(u32) -> Slot) -> Vec<TimestampRun> {
    let first = range.start;
    runs(range, written)
        .into_iter()
        .map(|(slots, tag)| TimestampRun { offset: offset + 8 * (slots.start - first) as u64, slots, written: tag != Slot::Unwritten, copy: tag == Slot::WrittenOnCopy })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_offsets_and_sizes_are_checked() {
        assert!(check_range(4, &(0..4), 0, 32).is_ok());
        assert!(check_range(4, &(1..3), 8, 24).is_ok());
        assert!(check_range(4, &(0..5), 0, 64).is_err(), "past the set");
        assert!(check_range(4, &(2..2), 0, 64).is_err(), "empty");
        assert!(check_range(4, &(0..2), 4, 64).is_err(), "offset not a multiple of 8");
        assert!(check_range(4, &(0..4), 8, 32).is_err(), "past the buffer");
        // An offset near u64::MAX: an error, no panic and no wrap.
        let e = check_range(4, &(0..4), u64::MAX - 7, u64::MAX).unwrap_err();
        assert!(matches!(&e, Error::Value(m) if m.contains("overflows")), "{e:?}");
    }

    const W: Slot = Slot::Written;
    const C: Slot = Slot::WrittenOnCopy;
    const U: Slot = Slot::Unwritten;

    #[test]
    fn runs_split_written_and_unwritten_slots() {
        let written = [W, W, U, W, U, U];
        assert_eq!(runs(0..6, |i| written[i as usize]), vec![(0..2, W), (2..3, U), (3..4, W), (4..6, U)]);
        assert_eq!(runs(2..4, |i| written[i as usize]), vec![(2..3, U), (3..4, W)]);
    }

    #[test]
    fn runs_split_by_the_kind_that_wrote() {
        // D3D12 resolves each run from the heap its slots were written in.
        let written = [W, C, C, U, W];
        assert_eq!(runs(0..5, |i| written[i as usize]), vec![(0..1, W), (1..3, C), (3..4, U), (4..5, W)]);
        let placed: Vec<(Range<u32>, bool, bool)> = placed_runs(0..5, 0, |i| written[i as usize]).into_iter().map(|r| (r.slots, r.written, r.copy)).collect();
        assert_eq!(placed, vec![(0..1, true, false), (1..3, true, true), (3..4, false, false), (4..5, true, false)]);
    }

    #[test]
    fn placed_runs_start_at_the_offset() {
        let written = [W, W, U, W, U, U];
        let placed: Vec<(Range<u32>, bool, u64)> = placed_runs(2..6, 16, |i| written[i as usize]).into_iter().map(|r| (r.slots, r.written, r.offset)).collect();
        assert_eq!(placed, vec![(2..3, false, 16), (3..4, true, 24), (4..6, false, 32)]);
    }
}
