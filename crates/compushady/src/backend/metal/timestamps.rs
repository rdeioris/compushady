//! Timestamps on Metal (spec §3.3, Q5): samples at encoder boundaries into per-list private
//! counter sample buffers, resolved into each TimestampQueries' store buffer.
//!
//! Apple GPUs write the samples of the last encoders late, around the completion of their command
//! buffer: a resolve in the same command buffer, or in a later one ordered only on the GPU, can
//! read their old contents (task 6 spike: 46/50 and 34/50 runs). So every resolve of a list is
//! deferred to a trailing command buffer that waits for an event the list's own command buffer
//! signals from its completed handler (0/200 runs). A resolve's destination is written only then:
//! the core refuses it later in the same list (`DeviceImpl::resolves_at_submit`).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;

use super::Gpu;
use crate::{Error, Result};

/// Samples per counter sample buffer of a list.
const SAMPLES_PER_BUFFER: u32 = 1024;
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

/// Where an encoder samples: one buffer, its start and end indices (`DONT_SAMPLE` for none).
pub(crate) struct Attachment {
    pub buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub start: usize,
    pub end: usize,
}

/// The samples of one list.
#[derive(Default)]
pub(crate) struct ListSamples {
    buffers: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    /// Next free sample of the last buffer.
    next: u32,
    /// The list wrote a timestamp: every encoder from now on carries an end sample.
    pub seen: bool,
    /// A timestamp waiting for the next encoder's start sample: (store, slot).
    pub pending_start: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u32)>,
    /// Samples taken for slots and not yet resolved into their store: (store, slot, buffer index, sample).
    mapped: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, u32, usize, u32)>,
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
    /// A sample of this list (buffer index, sample) into the destination offset.
    Sample(usize, u32, usize),
    /// A slot written by an earlier list: 8 bytes from the store offset to the destination offset.
    Store(usize, usize),
    /// Slots never written: zeros at the destination offset, for a size.
    Zero(usize, usize),
}

impl ListSamples {
    /// Two consecutive samples in one buffer (a new buffer when the last one is full).
    fn alloc(&mut self, gpu: &Gpu, n: u32) -> Result<(usize, u32)> {
        if self.buffers.is_empty() || self.next + n > SAMPLES_PER_BUFFER {
            let set = gpu.timestamp_set.as_ref().ok_or_else(|| Error::Unsupported("timestamps on this Metal device".into()))?;
            let desc = MTLCounterSampleBufferDescriptor::new();
            desc.setCounterSet(Some(set));
            desc.setStorageMode(MTLStorageMode::Private);
            unsafe { desc.setSampleCount(SAMPLES_PER_BUFFER as usize) };
            let buffer = gpu.device.newCounterSampleBufferWithDescriptor_error(&desc).map_err(|e| Error::Backend(format!("unable to create a Metal counter sample buffer: {}", e.localizedDescription())))?;
            self.buffers.push(buffer);
            self.next = 0;
        }
        let first = self.next;
        self.next += n;
        Ok((self.buffers.len() - 1, first))
    }

    /// The samples of an encoder about to open: the pending timestamp at its start, a
    /// speculative end once the list has seen a timestamp. `None` when it samples nothing.
    pub(crate) fn start_end(&mut self, gpu: &Gpu) -> Result<Option<(Attachment, Option<(usize, u32)>)>> {
        if self.pending_start.is_none() && !self.seen {
            return Ok(None);
        }
        let (b, first) = self.alloc(gpu, 2)?;
        let start_index = match self.pending_start.take() {
            Some((store, slot)) => {
                self.mapped.push((store, slot, b, first));
                first as usize
            }
            None => DONT_SAMPLE,
        };
        let end = self.seen.then_some((b, first + 1));
        let a = Attachment { buffer: self.buffers[b].clone(), start: start_index, end: end.map_or(DONT_SAMPLE, |(_, s)| s as usize) };
        Ok(Some((a, end)))
    }

    pub(crate) fn map(&mut self, store: Retained<ProtocolObject<dyn MTLBuffer>>, slot: u32, sample: (usize, u32)) {
        self.mapped.push((store, slot, sample.0, sample.1));
    }

    /// The latest sample this list took for `slot` of `store`.
    fn lookup(&self, store: &ProtocolObject<dyn MTLBuffer>, slot: u32) -> Option<(usize, u32)> {
        self.mapped.iter().rev().find(|(s, i, _, _)| std::ptr::eq(&**s, store) && *i == slot).map(|(_, _, b, sample)| (*b, *sample))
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
                    Some((b, sample)) => ResolveCopy::Sample(b, sample, at + 8 * i),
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
    /// order, then every sample into its store (for later lists).
    pub(crate) fn encode_trailing(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>, fence: &ProtocolObject<dyn MTLFence>) -> Result<()> {
        let blit = || cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()));
        // One encoder each: blit commands of one encoder are not ordered.
        for d in self.deferred.drain(..) {
            let e = blit()?;
            if d.untracked {
                e.waitForFence(fence);
            }
            for c in &d.copies {
                match *c {
                    ResolveCopy::Sample(b, sample, at) => unsafe { e.resolveCounters_inRange_destinationBuffer_destinationOffset(&self.buffers[b], NSRange::new(sample as usize, 1), &d.dst, at) },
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
            for (store, slot, b, sample) in self.mapped.drain(..) {
                unsafe { e.resolveCounters_inRange_destinationBuffer_destinationOffset(&self.buffers[b], NSRange::new(sample as usize, 1), &store, 8 * slot as usize) };
            }
            e.endEncoding();
        }
        Ok(())
    }

    /// The sample buffers, kept alive until the trailing command buffer completes.
    pub(crate) fn take_buffers(&mut self) -> Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
        std::mem::take(&mut self.buffers)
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
        let (cpu, gpu) = sample(device);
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
