//! Buffers of acceleration structures, micromaps, build scratch, TLAS instances and shader
//! binding tables placed in large memory blocks instead of a `VkDeviceMemory` each: drivers
//! cap the number of live allocations (`maxMemoryAllocationCount`: 4096 on NVIDIA's Windows
//! driver), and a scene has a BLAS per model (16088 in a large one).
//!
//! Each memory type has its blocks; a block hands out ranges first-fit from a list of free
//! ranges sorted by offset, merging neighbours on free, and goes back to the driver once empty
//! (but one empty block of the usual size per type stays, so a buffer made and dropped every
//! frame, as a TLAS build's instances, doesn't allocate and free a block every frame).
//!
//! BLASes that are to be compacted have an allocator of their own that keeps a few empty blocks
//! (`Suballocator::keeping`): they live until they are copied, and in the blocks of what stays
//! they would leave holes. The kept blocks serve the scene's next part, until
//! `Device::trim_scratch`.

use std::collections::HashMap;

/// Free ranges of one block (offset, length), sorted by offset, never adjacent.
struct Block<M> {
    id: u64,
    memory: M,
    free: Vec<(u64, u64)>,
    /// Live ranges.
    used: u32,
    /// Of the usual block size (not one made for a single large request).
    standard: bool,
}

impl<M> Block<M> {
    fn new(id: u64, memory: M, size: u64, standard: bool) -> Self {
        Self { id, memory, free: vec![(0, size)], used: 0, standard }
    }

    /// The offset of `size` bytes aligned to `align` (a power of two), first fit.
    fn take(&mut self, size: u64, align: u64) -> Option<u64> {
        let (i, at) = self.free.iter().enumerate().find_map(|(i, &(o, l))| {
            let at = o.next_multiple_of(align);
            (at + size <= o + l).then_some((i, at))
        })?;
        let (o, l) = self.free[i];
        let after = (at + size, o + l - at - size);
        let before = (o, at - o);
        let keep: Vec<(u64, u64)> = [before, after].into_iter().filter(|r| r.1 > 0).collect();
        self.free.splice(i..=i, keep);
        self.used += 1;
        Some(at)
    }

    fn give(&mut self, offset: u64, size: u64) {
        let i = self.free.partition_point(|&(o, _)| o < offset);
        debug_assert!(i == 0 || self.free[i - 1].0 + self.free[i - 1].1 <= offset, "range freed twice");
        debug_assert!(i == self.free.len() || offset + size <= self.free[i].0, "range freed twice");
        let joins_prev = i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == offset;
        let joins_next = i < self.free.len() && offset + size == self.free[i].0;
        match (joins_prev, joins_next) {
            (true, true) => {
                self.free[i - 1].1 += size + self.free[i].1;
                self.free.remove(i);
            }
            (true, false) => self.free[i - 1].1 += size,
            (false, true) => self.free[i] = (offset, size + self.free[i].1),
            (false, false) => self.free.insert(i, (offset, size)),
        }
        self.used -= 1;
    }
}

/// A range of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Allocation {
    pub type_index: u32,
    block: u64,
    pub offset: u64,
    pub size: u64,
}

/// The blocks of every memory type. `M` is the block's memory (the backend's handle and
/// mapping; plain numbers in the tests).
pub(crate) struct Suballocator<M> {
    pools: HashMap<u32, Vec<Block<M>>>,
    next_id: u64,
    /// Empty blocks of the usual size that stay, per type.
    keep: usize,
}

impl<M: Copy> Suballocator<M> {
    pub fn new() -> Self {
        Self::keeping(1)
    }

    /// One that keeps up to `keep` empty blocks per type, until `trim`.
    pub fn keeping(keep: usize) -> Self {
        Self { pools: HashMap::new(), next_id: 0, keep }
    }

    /// `size` bytes aligned to `align` (a power of two) in a block of memory type `type_index`.
    /// Without room in its blocks, `new_block` allocates one: of `block_size` bytes, or of the
    /// request alone when it is larger or `block_size` bytes fail. Returns the range and the
    /// memory of its block.
    pub fn alloc<E>(&mut self, type_index: u32, size: u64, align: u64, block_size: u64, mut new_block: impl FnMut(u64) -> Result<M, E>) -> Result<(Allocation, M), E> {
        let size = size.max(1);
        let align = align.max(1);
        debug_assert!(align.is_power_of_two());
        let blocks = self.pools.entry(type_index).or_default();
        for b in blocks.iter_mut() {
            if let Some(offset) = b.take(size, align) {
                return Ok((Allocation { type_index, block: b.id, offset, size }, b.memory));
            }
        }
        // A block starts at offset 0, aligned for anything.
        let alone = size.next_multiple_of(align);
        let (memory, block_bytes) = if alone < block_size {
            match new_block(block_size) {
                Ok(m) => (m, block_size),
                Err(_) => (new_block(alone)?, alone),
            }
        } else {
            (new_block(alone)?, alone)
        };
        let id = self.next_id;
        self.next_id += 1;
        let mut block = Block::new(id, memory, block_bytes, block_bytes == block_size);
        let offset = block.take(size, align).expect("a new block holds the request");
        blocks.push(block);
        Ok((Allocation { type_index, block: id, offset, size }, memory))
    }

    /// Give `a` back. Returns the memory of its block when the block is now empty (removed:
    /// the caller frees it), unless it is one of the `keep` empty blocks of the usual size that stay.
    pub fn free(&mut self, a: &Allocation) -> Option<M> {
        let blocks = self.pools.get_mut(&a.type_index)?;
        let i = blocks.iter().position(|b| b.id == a.block)?;
        blocks[i].give(a.offset, a.size);
        if blocks[i].used > 0 {
            return None;
        }
        let empty = blocks.iter().filter(|b| b.used == 0 && b.standard).count();
        if blocks[i].standard && empty <= self.keep {
            return None;
        }
        Some(blocks.swap_remove(i).memory)
    }

    /// The empty blocks, removed: their memory, for the caller to free, and its bytes.
    pub fn trim(&mut self) -> Vec<(M, u64)> {
        let mut out = Vec::new();
        for blocks in self.pools.values_mut() {
            // An empty block is one free range.
            out.extend(blocks.extract_if(.., |b| b.used == 0).map(|b| (b.memory, b.free[0].1)));
        }
        out
    }

    /// Every block's memory, removed (the device is going away).
    pub fn drain(&mut self) -> Vec<M> {
        self.pools.drain().flat_map(|(_, blocks)| blocks.into_iter().map(|b| b.memory)).collect()
    }

    /// Blocks alive.
    #[cfg(test)]
    pub fn blocks(&self) -> usize {
        self.pools.values().map(Vec::len).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block allocator handing out ids, counting live blocks; `fail_above` makes larger blocks fail.
    struct Fake {
        next: u32,
        live: Vec<u32>,
        fail_above: u64,
    }

    impl Fake {
        fn new() -> Self {
            Self { next: 0, live: Vec::new(), fail_above: u64::MAX }
        }
        fn block(&mut self, size: u64) -> Result<u32, ()> {
            if size > self.fail_above {
                return Err(());
            }
            self.next += 1;
            self.live.push(self.next);
            Ok(self.next)
        }
        fn release(&mut self, m: Option<u32>) {
            if let Some(m) = m {
                self.live.retain(|&x| x != m);
            }
        }
    }

    #[test]
    fn alignment() {
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        let (a, _) = s.alloc(0, 3, 1, 4096, |n| f.block(n)).unwrap();
        assert_eq!(a.offset, 0);
        for align in [4u64, 16, 256, 1024] {
            let (b, _) = s.alloc(0, 10, align, 4096, |n| f.block(n)).unwrap();
            assert_eq!(b.offset % align, 0, "align {align}");
            assert!(b.offset >= 3);
        }
        assert_eq!(f.live.len(), 1);
        // The padding before an aligned range stays free: a small request fits in it.
        let (c, _) = s.alloc(0, 1, 1, 4096, |n| f.block(n)).unwrap();
        assert_eq!(c.offset, 3);
    }

    #[test]
    fn no_overlap() {
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        let mut live: Vec<Allocation> = Vec::new();
        // A deterministic mix of sizes, alignments and frees.
        let mut x = 12345u64;
        for step in 0..4000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if step % 3 == 2 && !live.is_empty() {
                let a = live.swap_remove((x >> 33) as usize % live.len());
                let m = s.free(&a);
                f.release(m);
                continue;
            }
            let size = 1 + (x >> 40) % 3000;
            let align = 1u64 << ((x >> 20) % 9);
            let (a, m) = s.alloc(0, size, align, 16384, |n| f.block(n)).unwrap();
            assert_eq!(a.offset % align, 0);
            for b in &live {
                if b.block == a.block {
                    assert!(a.offset + a.size <= b.offset || b.offset + b.size <= a.offset, "{a:?} overlaps {b:?}");
                }
            }
            assert!(f.live.contains(&m));
            live.push(a);
        }
        for a in live.drain(..) {
            let m = s.free(&a);
            f.release(m);
        }
        // One empty block stays.
        assert_eq!(f.live.len(), 1);
        assert_eq!(s.blocks(), 1);
    }

    #[test]
    fn reuse_after_free() {
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        let all: Vec<_> = (0..16).map(|_| s.alloc(0, 256, 256, 4096, |n| f.block(n)).unwrap().0).collect();
        assert_eq!(f.live.len(), 1, "16 x 256 bytes fill one 4096-byte block");
        // Free two neighbours: a request of both fits where they were, merged.
        assert_eq!(s.free(&all[5]), None);
        assert_eq!(s.free(&all[6]), None);
        let (a, _) = s.alloc(0, 512, 256, 4096, |n| f.block(n)).unwrap();
        assert_eq!((a.block, a.offset), (all[5].block, all[5].offset));
        assert_eq!(f.live.len(), 1);
        // The block is full again: the next request makes a second block.
        s.alloc(0, 1, 1, 4096, |n| f.block(n)).unwrap();
        assert_eq!(f.live.len(), 2);
    }

    #[test]
    fn empty_blocks_freed() {
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        // Two full blocks of type 0, one block of type 1.
        let a = s.alloc(0, 1000, 4, 1000, |n| f.block(n)).unwrap().0;
        let b = s.alloc(0, 1000, 4, 1000, |n| f.block(n)).unwrap().0;
        let c = s.alloc(1, 100, 4, 1000, |n| f.block(n)).unwrap().0;
        assert_eq!(f.live.len(), 3);
        assert_ne!(a.block, b.block);
        // The first empty block of a type stays, for the next request.
        assert_eq!(s.free(&a), None);
        assert_eq!(f.live.len(), 3);
        // A second empty one of that type goes.
        let m = s.free(&b);
        assert!(m.is_some(), "a second empty block is freed");
        f.release(m);
        assert_eq!(f.live.len(), 2);
        // The kept block serves the next request without a new block.
        let d = s.alloc(0, 1000, 4, 1000, |n| f.block(n)).unwrap().0;
        assert_eq!(d.block, a.block);
        assert_eq!(f.live.len(), 2);
        // A block made for one large request goes as soon as it is empty.
        let big = s.alloc(1, 5000, 4, 1000, |n| f.block(n)).unwrap().0;
        assert_eq!(f.live.len(), 3);
        let m = s.free(&big);
        assert!(m.is_some(), "a block of a single large request is freed");
        f.release(m);
        assert_eq!(s.free(&c), None, "type 1's only empty block stays");
        assert_eq!(f.live.len(), 2);
        // Everything goes with the device.
        f.release(s.free(&d));
        for m in s.drain() {
            f.release(Some(m));
        }
        assert!(f.live.is_empty());
        assert_eq!(s.blocks(), 0);
    }

    #[test]
    fn make_and_drop_every_frame() {
        // A buffer made and dropped each frame doesn't make a block each frame.
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        for _ in 0..100 {
            let a = s.alloc(0, 4096, 256, 1 << 20, |n| f.block(n)).unwrap().0;
            f.release(s.free(&a));
        }
        assert_eq!(f.next, 1, "one block made in all");
    }

    #[test]
    fn kept_blocks_serve_the_next_part() {
        // Parts of a scene, each made and dropped: the same blocks, until they are trimmed.
        let mut s = Suballocator::keeping(3);
        let mut f = Fake::new();
        for _ in 0..5 {
            let part: Vec<_> = (0..4).map(|_| s.alloc(0, 1000, 4, 1000, |n| f.block(n)).unwrap().0).collect();
            for a in &part {
                f.release(s.free(a));
            }
            assert_eq!(f.live.len(), 3, "three stay");
        }
        let used = s.alloc(0, 10, 4, 1000, |n| f.block(n)).unwrap().0;
        let trimmed = s.trim();
        assert_eq!(trimmed.iter().map(|t| t.1).collect::<Vec<_>>(), [1000, 1000]);
        for (m, _) in trimmed {
            f.release(Some(m));
        }
        assert_eq!((f.live.len(), s.blocks()), (1, 1), "the used block stays");
        assert_eq!(s.free(&used), None);
        assert_eq!(s.trim().len(), 1);
        assert!(s.trim().is_empty());
    }

    #[test]
    fn large_and_fallback_blocks() {
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        // Larger than a block: a block of its own, exactly its size.
        let (a, _) = s.alloc(0, 5000, 256, 4096, |n| {
            assert_eq!(n, 5120);
            f.block(n)
        })
        .unwrap();
        assert_eq!(a.offset, 0);
        // Block-sized blocks fail (a full heap): one of the request's size instead.
        f.fail_above = 1024;
        let (b, _) = s.alloc(1, 1000, 256, 4096, |n| f.block(n)).unwrap();
        assert_eq!(b.offset, 0);
        assert_eq!(f.live.len(), 2);
        // Nothing fits: the error comes back and no block is added.
        f.fail_above = 0;
        assert!(s.alloc(1, 1000, 256, 4096, |n| f.block(n)).is_err());
        assert_eq!(s.blocks(), 2);
    }

    #[test]
    fn many_small_ranges_few_blocks() {
        // The case this exists for: thousands of small structures in a handful of blocks.
        let mut s = Suballocator::new();
        let mut f = Fake::new();
        let all: Vec<_> = (0..20000).map(|_| s.alloc(0, 3000, 256, 64 << 20, |n| f.block(n)).unwrap().0).collect();
        assert_eq!(f.live.len(), 1);
        for a in &all {
            let m = s.free(a);
            f.release(m);
        }
        assert_eq!(f.live.len(), 1);
    }
}
