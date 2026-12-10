//! Timestamps on Metal (spec §3.3, Q5): samples at encoder boundaries into per-list private
//! counter sample buffers, resolved into each TimestampQueries' store buffer.
//!
//! Apple GPUs write the samples of the last encoders late, around the completion of their command
//! buffer: a resolve in the same command buffer, or in a later one ordered only on the GPU, can
//! read their old contents (task 6 spike: 46/50 and 34/50 runs). So every resolve of a list is
//! deferred to a trailing command buffer that waits for an event the list's own command buffer
//! signals from its completed handler (0/200 runs). A resolve's destination is written only then:
//! the core refuses it later in the same list (`DeviceImpl::resolves_at_submit`).
//!
//! Lists take their samples in chunks from a device pool of a few counter sample buffers
//! (`SamplePool`): Metal allows only about 32 live counter sample buffers per process.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;

use super::Gpu;
use crate::{Error, Result};

/// Samples per chunk a list takes from the device's pool.
const CHUNK: u32 = 64;
/// Counter sample buffers of the pool: Metal allows about 32 live ones per process (task 6), so
/// lists share a few.
const POOL_BUFFERS: usize = 4;
/// The largest counter sample buffer the M2 Pro accepts (32 KB); smaller devices get halves.
const POOL_BUFFER_SAMPLES: u32 = 4096;
/// `MTLCounterDontSample`.
pub(crate) const DONT_SAMPLE: usize = usize::MAX;

pub(crate) struct MetalTimestamps {
    /// `count * 8` bytes, private: the resolved ticks of every slot written by a submitted list.
    pub(crate) store: Retained<ProtocolObject<dyn MTLBuffer>>,
}
unsafe impl Send for MetalTimestamps {}
unsafe impl Sync for MetalTimestamps {}
impl crate::backend::TimestampsImpl for MetalTimestamps {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn set_label(&self, label: &str) {
        self.store.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
    }
    fn debug_native_label(&self) -> Option<String> {
        self.store.label().map(|l| l.to_string())
    }
}

/// The timestamp counter set of the device, if it samples at stage boundaries.
pub(crate) fn timestamp_set(device: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
    if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
        return None;
    }
    let sets = device.counterSets()?;
    let wanted = unsafe { MTLCommonCounterSetTimestamp };
    sets.iter().find(|s| &*s.name() == wanted)
}

/// The device's counter sample buffers, cut into chunks of `CHUNK` samples. A list holds its
/// chunks from its first timestamp until its last command buffer completes (or until it is
/// dropped unsubmitted), so a chunk is reused only once every sample in it has landed.
#[derive(Default)]
pub(crate) struct SamplePool {
    buffers: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    /// Free chunks: (buffer index, first sample).
    free: Vec<(usize, u32)>,
    /// Metal refused a new buffer at every size: not asked again.
    failed: Option<String>,
}

impl SamplePool {
    /// A free chunk, creating a buffer (lazily, up to `POOL_BUFFERS`) when none is left.
    /// `Ok(None)` when the pool is exhausted; an `Error::Backend` when Metal refuses a new
    /// buffer at every size (remembered: later calls return it without asking again).
    fn take(&mut self, gpu: &Gpu) -> Result<Option<Chunk>> {
        if self.free.is_empty() && self.buffers.len() < POOL_BUFFERS {
            if let Some(reason) = &self.failed {
                return Err(Error::Backend(reason.clone()));
            }
            let set = gpu.timestamp_set.as_ref().ok_or_else(|| Error::Unsupported("timestamps on this Metal device".into()))?;
            let mut samples = POOL_BUFFER_SAMPLES;
            let mut refused = String::new();
            while samples >= CHUNK {
                let desc = MTLCounterSampleBufferDescriptor::new();
                desc.setCounterSet(Some(set));
                desc.setStorageMode(MTLStorageMode::Private);
                unsafe { desc.setSampleCount(samples as usize) };
                match gpu.device.newCounterSampleBufferWithDescriptor_error(&desc) {
                    Ok(buffer) => {
                        let index = self.buffers.len();
                        self.buffers.push(buffer);
                        self.free.extend((0..samples / CHUNK).rev().map(|c| (index, c * CHUNK)));
                        break;
                    }
                    Err(e) => refused = e.localizedDescription().to_string(),
                }
                samples /= 2;
            }
            if self.free.is_empty() {
                let reason = format!("unable to create a Metal counter sample buffer: {refused}");
                self.failed = Some(reason.clone());
                return Err(Error::Backend(reason));
            }
        }
        Ok(self.free.pop().map(|(index, base)| Chunk { buffer: self.buffers[index].clone(), index, base }))
    }

    pub(crate) fn give_back(&mut self, chunks: Vec<(usize, u32)>) {
        self.free.extend(chunks);
    }
}

/// A chunk of a pool buffer.
struct Chunk {
    buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    index: usize,
    base: u32,
}

/// A sample: (chunk of the list, sample index in the chunk's buffer).
pub(crate) type Sample = (usize, u32);

/// Where an encoder samples: one buffer, its start and end indices (`DONT_SAMPLE` for none).
pub(crate) struct Attachment {
    pub buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub start: usize,
    pub end: usize,
}

/// The samples an encoder about to open takes (`ListSamples::plan`).
pub(crate) struct Planned {
    pub attachment: Attachment,
    /// The pending timestamp's sample, mapped by `ListSamples::opened`.
    start: Option<Sample>,
    /// The speculative end sample.
    pub end: Option<Sample>,
}

/// The samples of one list.
#[derive(Default)]
pub(crate) struct ListSamples {
    chunks: Vec<Chunk>,
    /// Next free sample of the last chunk (from its base).
    next: u32,
    /// The list wrote a timestamp: every encoder from now on carries an end sample.
    pub seen: bool,
    /// A timestamp waiting for the next encoder's start sample: (store, slot).
    pub pending_start: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u32)>,
    /// Samples taken for slots and not yet resolved into their store: (store, slot, sample).
    mapped: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, u32, Sample)>,
    /// The list's resolves, for the trailing command buffer.
    deferred: Vec<DeferredResolve>,
}

/// One `resolve_timestamps`, as it stood when it was recorded.
struct DeferredResolve {
    store: Retained<ProtocolObject<dyn MTLBuffer>>,
    dst: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// `dst` is placed in a heap: the blit waits for and updates the device fence.
    untracked: bool,
    copies: Vec<ResolveCopy>,
}

enum ResolveCopy {
    /// A sample of this list into the destination offset.
    Sample(Sample, usize),
    /// A slot written by an earlier list: 8 bytes from the store offset to the destination offset.
    Store(usize, usize),
    /// Slots never written: zeros at the destination offset, for a size.
    Zero(usize, usize),
}

impl ListSamples {
    /// Make sure the last chunk has `n` free samples, taking a chunk from the pool if needed.
    /// `write_timestamp` reserves what its own samples need before it records anything: an
    /// exhausted pool is an `Error::Value` there, and later allocations for its samples succeed.
    pub(crate) fn reserve(&mut self, gpu: &Gpu, n: u32) -> Result<()> {
        if self.chunks.is_empty() || self.next + n > CHUNK {
            let chunk = gpu.sample_pool.lock().unwrap().take(gpu)?.ok_or_else(|| Error::Value("timestamp sample pool exhausted".into()))?;
            self.chunks.push(chunk);
            self.next = 0;
        }
        Ok(())
    }

    /// Two consecutive samples, `None` when the pool is exhausted.
    fn alloc(&mut self, gpu: &Gpu) -> Option<Sample> {
        self.reserve(gpu, 2).ok()?;
        let last = self.chunks.len() - 1;
        let first = self.chunks[last].base + self.next;
        self.next += 2;
        Some((last, first))
    }

    /// The samples of an encoder about to open: the pending timestamp at its start, a
    /// speculative end once the list has seen a timestamp. `None` when it samples nothing, or
    /// (speculative ends only) when the pool is exhausted. Nothing is mapped until `opened`.
    pub(crate) fn plan(&mut self, gpu: &Gpu) -> Option<Planned> {
        if self.pending_start.is_none() && !self.seen {
            return None;
        }
        // A pending start was reserved by its `write_timestamp`.
        let (c, first) = self.alloc(gpu)?;
        let start = self.pending_start.as_ref().map(|_| (c, first));
        let end = self.seen.then_some((c, first + 1));
        let attachment = Attachment { buffer: self.chunks[c].buffer.clone(), start: start.map_or(DONT_SAMPLE, |s| s.1 as usize), end: end.map_or(DONT_SAMPLE, |s| s.1 as usize) };
        Some(Planned { attachment, start, end })
    }

    /// The encoder `planned` was made for exists: the pending timestamp takes its start.
    pub(crate) fn opened(&mut self, planned: &Planned) {
        if let (Some(sample), Some((store, slot))) = (planned.start, self.pending_start.take()) {
            self.mapped.push((store, slot, sample));
        }
    }

    pub(crate) fn map(&mut self, store: Retained<ProtocolObject<dyn MTLBuffer>>, slot: u32, sample: Sample) {
        self.mapped.push((store, slot, sample));
    }

    /// The latest sample this list took for `slot` of `store`.
    fn lookup(&self, store: &ProtocolObject<dyn MTLBuffer>, slot: u32) -> Option<Sample> {
        self.mapped.iter().rev().find(|(s, i, _)| std::ptr::eq(&**s, store) && *i == slot).map(|(_, _, sample)| *sample)
    }

    /// Record a resolve of `runs` of `store` into `dst` for the trailing command buffer: the
    /// slots this list wrote so far from their samples, the others from the store (an earlier
    /// list's value) or as zeros.
    pub(crate) fn defer(&mut self, store: Retained<ProtocolObject<dyn MTLBuffer>>, runs: &[crate::backend::TimestampRun], dst: Retained<ProtocolObject<dyn MTLBuffer>>, untracked: bool) {
        let mut copies = Vec::new();
        for run in runs {
            let at = run.offset as usize;
            if !run.written {
                copies.push(ResolveCopy::Zero(at, 8 * (run.slots.end - run.slots.start) as usize));
                continue;
            }
            for (i, slot) in run.slots.clone().enumerate() {
                copies.push(match self.lookup(&store, slot) {
                    Some(sample) => ResolveCopy::Sample(sample, at + 8 * i),
                    None => ResolveCopy::Store(8 * slot as usize, at + 8 * i),
                });
            }
        }
        self.deferred.push(DeferredResolve { store, dst, untracked, copies });
    }

    /// The list needs a trailing command buffer: it took samples or recorded resolves.
    pub(crate) fn needs_trailing(&self) -> bool {
        !self.mapped.is_empty() || !self.deferred.is_empty()
    }

    /// Encode the trailing command buffer's work on `cb`: every deferred resolve in recording
    /// order, then every slot's latest sample into its store (for later lists).
    pub(crate) fn encode_trailing(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>, fence: &ProtocolObject<dyn MTLFence>) -> Result<()> {
        let blit = || cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()));
        let resolve = |e: &ProtocolObject<dyn MTLBlitCommandEncoder>, (c, sample): Sample, dst: &ProtocolObject<dyn MTLBuffer>, at: usize| unsafe {
            e.resolveCounters_inRange_destinationBuffer_destinationOffset(&self.chunks[c].buffer, NSRange::new(sample as usize, 1), dst, at)
        };
        // One encoder each: blit commands of one encoder are not ordered.
        for d in &self.deferred {
            let e = blit()?;
            if d.untracked {
                e.waitForFence(fence);
            }
            for c in &d.copies {
                match *c {
                    ResolveCopy::Sample(sample, at) => resolve(&e, sample, &d.dst, at),
                    ResolveCopy::Store(from, at) => unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&d.store, from, &d.dst, at, 8) },
                    ResolveCopy::Zero(at, size) => e.fillBuffer_range_value(&d.dst, NSRange::new(at, size), 0),
                }
            }
            if d.untracked {
                e.updateFence(fence);
            }
            e.endEncoding();
        }
        if !self.mapped.is_empty() {
            let e = blit()?;
            // A slot written twice in the list: only its latest sample, as the copies of one
            // encoder are not ordered (review I-2).
            let mut done = std::collections::HashSet::new();
            for (store, slot, sample) in self.mapped.iter().rev() {
                if done.insert((Retained::as_ptr(store), *slot)) {
                    resolve(&e, *sample, store, 8 * *slot as usize);
                }
            }
            e.endEncoding();
        }
        self.deferred.clear();
        self.mapped.clear();
        Ok(())
    }

    /// The list's chunks, for the pool once its last command buffer completes.
    pub(crate) fn take_chunks(&mut self) -> Vec<(usize, u32)> {
        self.next = 0;
        self.chunks.drain(..).map(|c| (c.index, c.base)).collect()
    }
}

/// CPU/GPU timestamp correlation (Q18).
pub(crate) struct Correlation {
    cpu: u64,
    gpu: u64,
    at: std::time::Instant,
    period: f64,
    /// Nanoseconds per unit of the CPU stamps: 1, or mach ticks (detected on the first period, review M-13).
    cpu_ns: f64,
}

#[repr(C)]
struct MachTimebase {
    numer: u32,
    denom: u32,
}

unsafe extern "C" {
    fn mach_timebase_info(info: *mut MachTimebase) -> i32;
}

/// Nanoseconds per mach tick.
fn mach_ns_per_tick() -> f64 {
    let mut t = MachTimebase { numer: 1, denom: 1 };
    unsafe { mach_timebase_info(&mut t) };
    t.numer as f64 / t.denom.max(1) as f64
}

pub(crate) fn sample(device: &ProtocolObject<dyn MTLDevice>) -> (u64, u64) {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    unsafe { device.sampleTimestamps_gpuTimestamp(std::ptr::NonNull::from(&mut cpu), std::ptr::NonNull::from(&mut gpu)) };
    (cpu, gpu)
}

impl Correlation {
    pub(crate) fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        let (cpu, gpu) = sample(device);
        Self { cpu, gpu, at: std::time::Instant::now(), period: 0.0, cpu_ns: 0.0 }
    }

    /// Nanoseconds per GPU tick: a second pair at least 1 ms after the first, then a new pair
    /// whenever the last is more than a second old.
    pub(crate) fn period(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> f64 {
        let elapsed = self.at.elapsed();
        if self.period != 0.0 && elapsed < std::time::Duration::from_secs(1) {
            return self.period;
        }
        if elapsed < std::time::Duration::from_millis(1) {
            std::thread::sleep(std::time::Duration::from_millis(1) - elapsed);
        }
        // A GPU stamp that has not moved yet (an idle GPU can be slow to report): retry for up
        // to 10 ms, so a working device never reports 0 (review m-2).
        let mut pair = sample(device);
        for _ in 0..10 {
            if pair.1 > self.gpu && pair.0 > self.cpu {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            pair = sample(device);
        }
        let (cpu, gpu) = pair;
        let wall = self.at.elapsed().as_nanos() as f64;
        if self.cpu_ns == 0.0 && cpu > self.cpu && wall > 0.0 {
            // Nanosecond stamps advance about as fast as `Instant`; 24 MHz mach ticks about 0.024 times as fast.
            self.cpu_ns = if (cpu - self.cpu) as f64 / wall > 0.5 { 1.0 } else { mach_ns_per_tick() };
            log::debug!("Metal CPU timestamps: {} ns per unit", self.cpu_ns);
        }
        if gpu > self.gpu && cpu > self.cpu && self.cpu_ns != 0.0 {
            self.period = (cpu - self.cpu) as f64 * self.cpu_ns / (gpu - self.gpu) as f64;
        }
        *self = Self { cpu, gpu, at: std::time::Instant::now(), period: self.period, cpu_ns: self.cpu_ns };
        self.period
    }
}
