//! Per-queue lifetime stamps (spec 2026-12-02-async-queues §4.4): the fence value of the last
//! work using an object on each physical queue. An object is free once every queue's completed
//! value has passed its entry; a queue that never used it (stamp 0) never holds it back.
// Only the native backends stamp objects.
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::QueueIndex;

/// Physical queues a device can have: main, and at most a compute and a copy queue.
pub(crate) const QUEUES: usize = 3;

/// The main queue's physical index.
pub(crate) const MAIN: QueueIndex = 0;

/// A snapshot of [`Stamps`]: the last fence value per physical queue (0: unused).
pub(crate) type Stamp = [u64; QUEUES];

/// The stamp of work on one queue: `value` on `queue`, nothing on the others. Only D3D12 uses it.
#[cfg_attr(not(all(windows, feature = "d3d12")), allow(dead_code))]
pub(crate) fn single(queue: QueueIndex, value: u64) -> Stamp {
    let mut stamp = [0; QUEUES];
    stamp[queue] = value;
    stamp
}

/// Whether the work of `stamp` is done: every used queue's completed value (asked only for the
/// queues the stamp uses) has reached its entry.
pub(crate) fn stamp_done(stamp: &Stamp, mut completed: impl FnMut(QueueIndex) -> u64) -> bool {
    stamp.iter().enumerate().all(|(q, &v)| v == 0 || completed(q) >= v)
}

/// The fence value of the last work using an object, per physical queue.
#[derive(Default, Debug)]
pub(crate) struct Stamps([AtomicU64; QUEUES]);

impl Stamps {
    /// Work submitted on `queue` uses the object until fence value `value` (values only grow).
    pub(crate) fn stamp(&self, queue: QueueIndex, value: u64) {
        self.0[queue].fetch_max(value, Ordering::AcqRel);
    }

    /// The values now.
    pub(crate) fn get(&self) -> Stamp {
        std::array::from_fn(|q| self.0[q].load(Ordering::Acquire))
    }

    /// The values, with exclusive access (a `Drop`).
    pub(crate) fn get_mut(&mut self) -> Stamp {
        std::array::from_fn(|q| *self.0[q].get_mut())
    }

    /// Whether the work using the object is done (see [`stamp_done`]).
    pub(crate) fn done(&self, completed: impl FnMut(QueueIndex) -> u64) -> bool {
        stamp_done(&self.get(), completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_max_per_queue() {
        let s = Stamps::default();
        s.stamp(0, 5);
        s.stamp(0, 3);
        s.stamp(2, 7);
        assert_eq!(s.get(), [5, 0, 7]);
        s.stamp(2, 9);
        s.stamp(1, 1);
        assert_eq!(s.get(), [5, 1, 9]);
    }

    #[test]
    fn done_only_when_every_used_queue_passed() {
        let s = Stamps::default();
        s.stamp(0, 5);
        s.stamp(1, 4);
        assert!(!s.done(|q| [5, 3, 0][q]));
        assert!(!s.done(|q| [4, 4, 0][q]));
        assert!(s.done(|q| [5, 4, 0][q]));
        assert!(s.done(|q| [6, 9, 0][q]));
    }

    #[test]
    fn unused_queue_never_blocks() {
        let s = Stamps::default();
        // Nothing used it: done, without asking any queue.
        assert!(s.done(|_| panic!("asked an unused queue")));
        s.stamp(1, 2);
        // Queues 0 and 2 are never asked (their completed values could be anything).
        assert!(s.done(|q| if q == 1 { 2 } else { panic!("asked unused queue {q}") }));
        let mut s = s;
        assert_eq!(s.get_mut(), [0, 2, 0]);
        assert!(stamp_done(&[0, 0, 0], |_| 0));
        assert_eq!(single(2, 4), [0, 0, 4]);
    }
}
