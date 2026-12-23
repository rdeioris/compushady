//! Transient scratch memory of acceleration structure builds (spec §3.3). Pure bookkeeping:
//! the backends own the chunks (GPU buffers) and say when a list's work is done.
// Only the native backends build acceleration structures.
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]
use crate::{Error, Result};

/// The default list scratch cap.
pub(crate) const DEFAULT_CAP: u64 = 256 << 20;
/// The usual chunk size (smaller when the cap is).
pub(crate) const CHUNK: u64 = 16 << 20;
/// Free chunks a device keeps for later lists, in bytes.
pub(crate) const KEEP: u64 = 256 << 20;
/// The ticket of chunks whose list may have reached the GPU without a fence value to wait on
/// (a failed Vulkan submit): never done, so never reused; they go with the device.
pub(crate) const NEVER: u64 = u64::MAX;

/// The list scratch cap: `COMPUSHADY_SCRATCH_CAP` (bytes), else 256 MiB. Read at every list
/// creation (Q7).
pub(crate) fn cap() -> u64 {
    let Ok(value) = std::env::var("COMPUSHADY_SCRATCH_CAP") else { return DEFAULT_CAP };
    match value.trim().parse::<u64>() {
        Ok(c) if c > 0 => c,
        _ => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| log::warn!("compushady: ignoring COMPUSHADY_SCRATCH_CAP={value:?} (expected a positive number of bytes)"));
            DEFAULT_CAP
        }
    }
}

/// Where a build's scratch goes: `offset` bytes into chunk `chunk`. `barrier`: the region was
/// used earlier in the list, so an acceleration-build barrier must come first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub chunk: usize,
    pub offset: u64,
    pub barrier: bool,
}

/// A list's scratch allocator: distinct regions until the chunks reach the cap, then the
/// chunks again from the start, one barrier per pass.
pub(crate) struct Arena {
    cap: u64,
    align: u64,
    chunks: Vec<u64>,
    at: usize,
    used: u64,
}

impl Arena {
    pub(crate) fn new(cap: u64, align: u64) -> Self {
        Self { cap, align: align.max(1), chunks: Vec::new(), at: 0, used: 0 }
    }

    /// Bytes of the chunks held (the list's peak: it never gives any back).
    pub(crate) fn held(&self) -> u64 {
        self.chunks.iter().sum()
    }

    /// Place `size` bytes. `grow(min)` obtains a new chunk of `min` bytes and returns its size.
    pub(crate) fn alloc(&mut self, size: u64, grow: impl FnOnce(u64) -> Result<u64>) -> Result<Region> {
        let size = size.max(1).next_multiple_of(self.align);
        // The current chunk, then (after a wrap) the following ones.
        while self.at < self.chunks.len() {
            if self.used + size <= self.chunks[self.at] {
                let region = Region { chunk: self.at, offset: self.used, barrier: false };
                self.used += size;
                return Ok(region);
            }
            if self.at + 1 == self.chunks.len() {
                break;
            }
            self.at += 1;
            self.used = 0;
        }
        let want = size.max(CHUNK.min(self.cap));
        let wrap = if self.chunks.is_empty() || self.held() + want <= self.cap { None } else { self.chunks.iter().position(|&c| c >= size) };
        let region = match wrap {
            Some(i) => {
                self.at = i;
                Region { chunk: i, offset: 0, barrier: true }
            }
            None => {
                // Below the cap, or no chunk fits this build: one more chunk.
                let got = grow(if self.chunks.is_empty() || self.held() + want <= self.cap { want } else { size })?;
                if got < size {
                    return Err(Error::Backend("scratch chunk smaller than requested".into()));
                }
                self.chunks.push(got);
                self.at = self.chunks.len() - 1;
                Region { chunk: self.at, offset: 0, barrier: false }
            }
        };
        self.used = size;
        Ok(region)
    }
}

/// A device's free chunks, each with the ticket (fence value, command buffer) of the last list
/// that used it.
pub(crate) struct Pool<C, T> {
    free: Vec<(u64, C, T)>,
}

impl<C, T: Clone> Pool<C, T> {
    pub(crate) fn new() -> Self {
        Self { free: Vec::new() }
    }

    /// A free chunk of exactly `size` bytes whose last list is `done`.
    pub(crate) fn take(&mut self, size: u64, done: impl Fn(&T) -> bool) -> Option<C> {
        let i = self.free.iter().position(|(s, _, t)| *s == size && done(t))?;
        Some(self.free.swap_remove(i).1)
    }

    /// The chunks of a list, free again once `ticket` is done. Returns the done chunks beyond
    /// `KEEP` bytes, for the caller to release.
    pub(crate) fn give_back(&mut self, chunks: Vec<(u64, C)>, ticket: T, done: impl Fn(&T) -> bool) -> Vec<C> {
        self.free.extend(chunks.into_iter().map(|(s, c)| (s, c, ticket.clone())));
        let mut total: u64 = self.free.iter().map(|f| f.0).sum();
        let mut dropped = Vec::new();
        let mut i = 0;
        while total > KEEP && i < self.free.len() {
            if done(&self.free[i].2) {
                let (s, c, _) = self.free.remove(i);
                total -= s;
                dropped.push(c);
            } else {
                i += 1;
            }
        }
        dropped
    }

    /// The done chunks and their bytes, for the caller to release; the others stay.
    pub(crate) fn trim(&mut self, done: impl Fn(&T) -> bool) -> (Vec<C>, u64) {
        let (free, busy): (Vec<_>, Vec<_>) = self.free.drain(..).partition(|(_, _, t)| done(t));
        self.free = busy;
        let bytes = free.iter().map(|f| f.0).sum();
        (free.into_iter().map(|f| f.1).collect(), bytes)
    }

    /// Every chunk (device teardown, once the GPU is idle).
    pub(crate) fn drain(&mut self) -> Vec<C> {
        self.free.drain(..).map(|f| f.1).collect()
    }
}

/// A list's scratch: the arena and the chunks it holds.
pub(crate) struct ListScratch<C> {
    arena: Arena,
    chunks: Vec<(u64, C)>,
}

impl<C> ListScratch<C> {
    pub(crate) fn new(cap: u64, align: u64) -> Self {
        Self { arena: Arena::new(cap, align), chunks: Vec::new() }
    }

    /// A region of `size` bytes: its chunk, its offset, and whether an acceleration-build barrier
    /// must come before the build. `take(size)` obtains a chunk of `size` bytes.
    pub(crate) fn region(&mut self, size: u64, take: impl FnOnce(u64) -> Result<C>) -> Result<(&C, u64, bool)> {
        let mut fresh = None;
        let region = self.arena.alloc(size, |n| {
            fresh = Some((n, take(n)?));
            Ok(n)
        })?;
        if let Some(chunk) = fresh {
            self.chunks.push(chunk);
        }
        Ok((&self.chunks[region.chunk].1, region.offset, region.barrier))
    }

    pub(crate) fn held(&self) -> u64 {
        self.arena.held()
    }

    pub(crate) fn into_chunks(self) -> Vec<(u64, C)> {
        self.chunks
    }
}

// Only the D3D12 and Metal backends use patch slots (review M-1): no dead-code warnings elsewhere.
// The same pattern as `backend/mod.rs`; the `impl` needs its own attribute (rustc reports an
// impl's unused methods apart from its struct).
/// The chunk size of dispatch_rays_indirect's patch slots (spec 2026-12-02 §4.1, §4.3).
#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
pub(crate) const PATCH_CHUNK: u64 = 64 << 10;
/// The label of patch chunks, in captures and device-lost reports (spec 2026-12-02 §4.5).
#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
pub(crate) const PATCH_LABEL: &str = "compushady dispatch_rays_indirect patch";

/// A list's patch slots: `slot`-byte slots cut in order from chunks of `PATCH_CHUNK` bytes, a
/// new chunk when the last one is full. The chunks go back to the device's pool with the list.
#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
pub(crate) struct PatchSlots<C> {
    slot: u64,
    chunks: Vec<(u64, C)>,
    /// Bytes used in the last chunk (`PATCH_CHUNK` before the first: full).
    used: u64,
}

#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
impl<C> PatchSlots<C> {
    pub(crate) fn new(slot: u64) -> Self {
        Self { slot, chunks: Vec::new(), used: PATCH_CHUNK }
    }

    /// The next slot: its chunk's index, the chunk and the byte offset. `take(size)` obtains a
    /// chunk; when it fails nothing changes.
    pub(crate) fn next(&mut self, take: impl FnOnce(u64) -> Result<C>) -> Result<(usize, &C, u64)> {
        if self.used + self.slot > PATCH_CHUNK {
            let chunk = take(PATCH_CHUNK)?;
            self.chunks.push((PATCH_CHUNK, chunk));
            self.used = 0;
        }
        let offset = self.used;
        self.used += self.slot;
        let i = self.chunks.len() - 1;
        Ok((i, &self.chunks[i].1, offset))
    }

    pub(crate) fn into_chunks(self) -> Vec<(u64, C)> {
        self.chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grow_exact(n: u64) -> Result<u64> {
        Ok(n)
    }

    #[test]
    fn regions_are_distinct_below_the_cap() {
        let mut a = Arena::new(1 << 20, 256);
        let r: Vec<Region> = (0..4).map(|_| a.alloc(1000, grow_exact).unwrap()).collect();
        // one chunk of min(CHUNK, cap) = 1 MiB; sizes aligned to 256
        assert_eq!(r.iter().map(|r| (r.chunk, r.offset, r.barrier)).collect::<Vec<_>>(), vec![(0, 0, false), (0, 1024, false), (0, 2048, false), (0, 3072, false)]);
        assert_eq!(a.held(), 1 << 20);
    }

    #[test]
    fn past_the_cap_regions_are_reused_after_a_barrier() {
        // cap = two builds: the third reuses the first region, after a barrier
        let mut a = Arena::new(2048, 256);
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: false });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 1024, barrier: false });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: true });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 1024, barrier: false });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: true });
        assert_eq!(a.held(), 2048);
    }

    #[test]
    fn a_build_larger_than_the_cap_still_gets_memory() {
        let mut a = Arena::new(2048, 256);
        assert_eq!(a.alloc(4096, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: false });
        // the chunk is reused once the cap is passed
        assert_eq!(a.alloc(1000, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: true });
        let mut a = Arena::new(2048, 256);
        a.alloc(2048, grow_exact).unwrap();
        // no chunk fits it: one more, beyond the cap by at most this build
        assert_eq!(a.alloc(4096, grow_exact).unwrap(), Region { chunk: 1, offset: 0, barrier: false });
        assert_eq!(a.held(), 2048 + 4096);
    }

    #[test]
    fn a_failed_grow_leaves_the_arena_unchanged() {
        let mut a = Arena::new(1 << 20, 256);
        assert!(a.alloc(100, |_| Err(Error::Backend("out of memory".into()))).is_err());
        assert_eq!(a.held(), 0);
        assert_eq!(a.alloc(100, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: false });
    }

    #[test]
    fn pooled_chunks_wait_for_their_list() {
        let mut p: Pool<&str, u64> = Pool::new();
        let done = |t: &u64| *t <= 5;
        p.give_back(vec![(1024, "a"), (2048, "b")], 7, done);
        assert_eq!(p.take(1024, done), None, "list 7 still running");
        let done = |t: &u64| *t <= 7;
        assert_eq!(p.take(4096, done), None, "no chunk of that size");
        assert_eq!(p.take(1024, done), Some("a"));
        assert_eq!(p.take(1024, done), None);
        assert_eq!(p.drain(), vec!["b"]);
    }

    #[test]
    fn chunks_of_a_failed_submit_never_come_back() {
        let mut p: Pool<&str, u64> = Pool::new();
        let done = |t: &u64| *t <= 1_000_000;
        assert!(p.give_back(vec![(1024, "a")], NEVER, done).is_empty(), "kept, not dropped");
        assert_eq!(p.take(1024, done), None);
    }

    #[test]
    fn the_pool_keeps_at_most_keep_bytes_of_done_chunks() {
        let mut p: Pool<u32, u64> = Pool::new();
        let dropped = p.give_back((0..20).map(|i| (CHUNK, i)).collect(), 1, |_| true);
        assert_eq!(dropped.len() as u64, 20 - KEEP / CHUNK);
        // chunks still in use are never dropped
        let mut p: Pool<u32, u64> = Pool::new();
        assert!(p.give_back((0..20).map(|i| (CHUNK, i)).collect(), 1, |_| false).is_empty());
    }

    #[test]
    fn a_trim_releases_the_done_chunks() {
        let mut p: Pool<&str, u64> = Pool::new();
        p.give_back(vec![(1024, "a"), (2048, "b")], 1, |_| false);
        p.give_back(vec![(4096, "c")], 2, |_| false);
        p.give_back(vec![(512, "d")], NEVER, |_| false);
        assert_eq!(p.trim(|&t| t <= 1), (vec!["a", "b"], 3072));
        assert_eq!(p.trim(|&t| t <= 1), (vec![], 0));
        assert_eq!(p.take(4096, |&t| t <= 2), Some("c"), "the busy ones stay");
        assert_eq!(p.drain(), vec!["d"]);
    }

    #[test]
    fn list_scratch_takes_chunks_as_it_grows() {
        let mut taken = Vec::new();
        let mut s: ListScratch<u64> = ListScratch::new(2048, 256);
        for _ in 0..3 {
            let (c, offset, barrier) = s.region(1024, |n| {
                taken.push(n);
                Ok(n)
            })
            .unwrap();
            assert_eq!(*c, 2048);
            let _ = (offset, barrier);
        }
        assert_eq!(taken, vec![2048]);
        assert_eq!(s.held(), 2048);
        assert_eq!(s.into_chunks(), vec![(2048, 2048)]);
    }
    #[test]
    fn patch_slots_fill_a_chunk_then_take_another() {
        let mut slots: PatchSlots<u32> = PatchSlots::new(104);
        let mut taken = 0;
        let per_chunk = PATCH_CHUNK / 104;
        for n in 0..per_chunk {
            let (i, &c, offset) = slots.next(|size| {
                assert_eq!(size, PATCH_CHUNK);
                taken += 1;
                Ok(taken)
            }).unwrap();
            assert_eq!((i, c, offset), (0, 1, n * 104));
        }
        let (i, &c, offset) = slots.next(|_| Ok(7)).unwrap();
        assert_eq!((i, c, offset), (1, 7, 0));
        assert_eq!(slots.into_chunks(), vec![(PATCH_CHUNK, 1), (PATCH_CHUNK, 7)]);
    }

    #[test]
    fn a_failed_patch_chunk_leaves_the_slots_unchanged() {
        let mut slots: PatchSlots<u32> = PatchSlots::new(256);
        assert!(slots.next(|_| Err(Error::Backend("no memory".into()))).is_err());
        let (i, &c, offset) = slots.next(|_| Ok(3)).unwrap();
        assert_eq!((i, c, offset), (0, 3, 0));
    }
}
