//! GPU timestamps (spec 2026-11-28-timestamps-debugging-design §3).

use std::ops::Range;
use std::sync::{Arc, Mutex};

use crate::backend::{TimestampRun, TimestampsImpl};
use crate::{Device, Error, Result};

/// `count()` timestamp slots ([`Device::create_timestamps`]): written by
/// [`CommandList::write_timestamp`](crate::CommandList::write_timestamp), resolved into buffers
/// as little-endian u64 ticks ([`Device::timestamp_period_ns`] nanoseconds each).
#[derive(Clone)]
pub struct TimestampQueries {
    pub(crate) inner: Arc<dyn TimestampsImpl>,
    count: u32,
    pub(crate) device: Device,
    /// Slots a submitted list wrote (Q2).
    pub(crate) written: Arc<Mutex<Vec<bool>>>,
}

impl TimestampQueries {
    pub fn count(&self) -> u32 {
        self.count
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
        Ok(TimestampQueries { inner, count, device: self.clone(), written: Arc::new(Mutex::new(vec![false; count as usize])) })
    }

    /// Nanoseconds per tick of resolved timestamps.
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

/// `range` cut into runs of slots that are all written or all not.
pub(crate) fn runs(range: Range<u32>, written: impl Fn(u32) -> bool) -> Vec<(Range<u32>, bool)> {
    let mut out: Vec<(Range<u32>, bool)> = Vec::new();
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
pub(crate) fn placed_runs(range: Range<u32>, offset: u64, written: impl Fn(u32) -> bool) -> Vec<TimestampRun> {
    let first = range.start;
    runs(range, written).into_iter().map(|(slots, written)| TimestampRun { offset: offset + 8 * (slots.start - first) as u64, slots, written }).collect()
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

    #[test]
    fn runs_split_written_and_unwritten_slots() {
        let written = [true, true, false, true, false, false];
        assert_eq!(runs(0..6, |i| written[i as usize]), vec![(0..2, true), (2..3, false), (3..4, true), (4..6, false)]);
        assert_eq!(runs(2..4, |i| written[i as usize]), vec![(2..3, false), (3..4, true)]);
    }

    #[test]
    fn placed_runs_start_at_the_offset() {
        let written = [true, true, false, true, false, false];
        let placed: Vec<(Range<u32>, bool, u64)> = placed_runs(2..6, 16, |i| written[i as usize]).into_iter().map(|r| (r.slots, r.written, r.offset)).collect();
        assert_eq!(placed, vec![(2..3, false, 16), (3..4, true, 24), (4..6, false, 32)]);
    }
}
