//! Timestamps on Metal (spec §3.3, Q5): samples at encoder boundaries into per-list private
//! counter sample buffers, resolved into each TimestampQueries' store buffer.
//!
//! Apple GPUs write the samples of the last encoders before a resolve late: a resolve in the
//! same command buffer, or in the next one, can read the old contents of those samples. A tiny
//! compute dispatch between them and the resolve makes them land first (see `flush_pipeline`).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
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

/// The compute pipeline of the dispatch that makes earlier samples land before a resolve (one
/// thread, no bindings), made on first use.
pub(crate) fn flush_pipeline(gpu: &Gpu) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let mut cached = gpu.sample_flush.lock().unwrap();
    if let Some(p) = cached.as_ref() {
        return Ok(p.clone());
    }
    let library = gpu
        .device
        .newLibraryWithSource_options_error(&NSString::from_str("kernel void compushady_sample_flush() {}"), None)
        .map_err(|e| Error::Backend(format!("timestamp flush shader: {}", e.localizedDescription())))?;
    let function = library.newFunctionWithName(&NSString::from_str("compushady_sample_flush")).ok_or_else(|| Error::Backend("timestamp flush shader: no function".into()))?;
    let pipeline = gpu.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| Error::Backend(format!("timestamp flush pipeline: {}", e.localizedDescription())))?;
    *cached = Some(pipeline.clone());
    Ok(pipeline)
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

    pub(crate) fn has_mapped(&self) -> bool {
        !self.mapped.is_empty()
    }

    /// Resolve every mapped sample into its store, on `enc`: a blit encoder the list opened
    /// through `begin`, so it is counted and its group numbers recorded (review I-4).
    pub(crate) fn resolve_mapped(&mut self, enc: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
        for (store, slot, b, sample) in self.mapped.drain(..) {
            unsafe { enc.resolveCounters_inRange_destinationBuffer_destinationOffset(&self.buffers[b], NSRange::new(sample as usize, 1), &store, 8 * slot as usize) };
        }
    }

    /// The sample buffers, kept alive until the command buffer completes.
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
