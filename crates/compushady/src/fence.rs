//! Asynchronous completion of GPU work.
//!
//! Every queued operation (`Compute::dispatch_submit`, `Resource::copy_to_submit`, ...) returns a
//! [`Fence`]: poll it with [`Fence::is_done`], block with [`Fence::wait`], or `.await` it from any
//! async runtime (it implements [`IntoFuture`]). Futures do not depend on a runtime: a single
//! waiter thread blocks on pending fences and wakes the tasks waiting for them (in browsers the
//! WebGPU completion callbacks wake them instead, as there are no threads).
//!
//! Work runs in submission order on each queue, so a fence covers every earlier submission on
//! the same queue too.

use std::any::Any;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::mpsc::{Sender, channel};
use std::sync::atomic::{AtomicBool, AtomicU64};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use crate::Result;
use crate::backend::{FenceImpl, QueueIndex};
use crate::lost::Lost;
use crate::stamps::QUEUES;

/// Completion of queued GPU work. The resources and pipelines the work uses stay alive until
/// it completes, also when the fence is dropped first (dropping a pending fence does not cancel
/// the work).
#[derive(Clone)]
pub struct Fence {
    inner: Arc<dyn FenceImpl>,
    _keep: Arc<Kept>,
    /// The physical queue the work ran on (spec 2026-12-02-async-queues §4.1).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    queue: QueueIndex,
    /// The device's recent waits, per physical queue.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    waits: Arc<QueueWaits>,
    /// The device's lost state: waits return the loss.
    lost: Arc<Lost>,
}

impl std::fmt::Debug for Fence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fence").field("done", &self.is_done()).finish()
    }
}

impl Fence {
    /// `inner`, the work of a submission on physical queue `queue`.
    pub(crate) fn new(inner: Arc<dyn FenceImpl>, queue: QueueIndex, keep: Vec<Arc<dyn Any + Send + Sync>>, waits: &Arc<QueueWaits>, lost: &Arc<Lost>) -> Self {
        debug_assert!(inner.point().is_none_or(|(q, _)| q == queue), "a fence of queue {queue} waits on another queue");
        // Every submission makes a fence: what earlier, dropped fences left is freed here.
        waits.parked.sweep();
        let _keep = Arc::new(Kept { items: keep, work: inner.clone(), waits: waits.clone() });
        Self { inner, _keep, queue, waits: waits.clone(), lost: lost.clone() }
    }

    /// The fence belongs to `device`.
    pub(crate) fn of(&self, device: &crate::Device) -> bool {
        Arc::ptr_eq(&self.lost, &device.lost)
    }

    /// The physical queue and value the fence waits for (`None`: work already done, or a
    /// backend without timelines).
    pub(crate) fn point(&self) -> Option<(QueueIndex, u64)> {
        self.inner.point()
    }

    /// The backend's fence.
    pub(crate) fn work(&self) -> &dyn FenceImpl {
        self.inner.as_ref()
    }

    /// Has the work completed? Never blocks.
    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    /// Block until the work has completed.
    ///
    /// When the device's work typically completes within 200 us, polls for about twice that
    /// first: short work completes before the thread would have gone to sleep, and blocking
    /// costs a wake-up from the OS and the clock ramp-down of a sleeping core, more than the
    /// work itself for a small dispatch. Longer work blocks at once.
    ///
    /// Polling never yields: each waiting thread keeps a core busy for at most 450 us per wait
    /// (and on some drivers every poll is a system call). Work queued behind other work takes
    /// longer than 200 us to complete, so under load waits block. `COMPUSHADY_WAIT_SPIN_US` sets
    /// a fixed polling time instead, in microseconds: 0 never polls, values are capped at 10000
    /// (10 ms), and an invalid value is reported once (as a `log` warning) and ignored.
    ///
    /// Futures (`.await`) never poll: their waiter thread blocks. Apple platforms never poll
    /// unless `COMPUSHADY_WAIT_SPIN_US` asks for it (polling there was slower on a busy machine).
    ///
    /// On a lost device it returns [`Error::DeviceLost`](crate::Error::DeviceLost) at once,
    /// without waiting for the GPU to go idle.
    pub fn wait(&self) -> Result<()> {
        self.lost.check()?;
        // Browsers cannot block (nor read the time this way).
        #[cfg(not(target_arch = "wasm32"))]
        if !self.inner.is_done() {
            let start = Instant::now();
            let waits = &self.waits.stats[self.queue];
            let budget = waits.budget();
            let mut done = false;
            while !done && start.elapsed() < budget {
                std::hint::spin_loop();
                done = self.inner.is_done();
            }
            let result = self.inner.wait();
            waits.record(start.elapsed(), !done);
            return self.lost.observe(result);
        }
        // Also when done: the backend reports a lost device.
        self.lost.observe(self.inner.wait())
    }

    /// `wait` without polling and without feeding the device's wait times (the futures'
    /// waiter thread: one thread for every pending future, which must not spin for them).
    fn wait_blocking(&self) -> Result<()> {
        self.lost.check()?;
        self.lost.observe(self.inner.wait())
    }
}

/// What a fence keeps alive for its work. Dropped with the last copy of the fence: if the work
/// is still running then, the objects are parked on the device until it completes (a native
/// object released while the GPU uses it is undefined behaviour, and D3D12's debug layer
/// reports it as corruption).
struct Kept {
    items: Vec<Arc<dyn Any + Send + Sync>>,
    work: Arc<dyn FenceImpl>,
    waits: Arc<QueueWaits>,
}

impl Drop for Kept {
    fn drop(&mut self) {
        if !self.items.is_empty() && !self.work.is_done() {
            self.waits.parked.park(self.work.clone(), std::mem::take(&mut self.items));
        }
    }
}

/// The objects of work whose fences were dropped while it was running, each with its work.
#[derive(Default)]
pub(crate) struct Parked {
    entries: Mutex<Vec<(Arc<dyn FenceImpl>, Vec<Arc<dyn Any + Send + Sync>>)>>,
}

impl Parked {
    fn park(&self, work: Arc<dyn FenceImpl>, items: Vec<Arc<dyn Any + Send + Sync>>) {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).push((work, items));
    }

    /// Free the objects of the work that has completed. They are dropped outside the lock, and
    /// the callers hold no device lock: a resource's drop takes the device state lock.
    pub(crate) fn sweep(&self) {
        let done: Vec<_> = {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if entries.is_empty() {
                return;
            }
            let (done, running) = std::mem::take(&mut *entries).into_iter().partition(|(work, _)| work.is_done());
            *entries = running;
            done
        };
        drop(done);
    }

    /// Entries not freed yet (tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }
}

impl Drop for Parked {
    /// The device and its fences are gone: wait for the work still running before its objects
    /// go (browsers cannot block: there the objects go with the page's device).
    fn drop(&mut self) {
        for (work, items) in self.entries.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
            #[cfg(not(target_arch = "wasm32"))]
            let _ = work.wait();
            #[cfg(target_arch = "wasm32")]
            let _ = &work;
            drop(items);
        }
    }
}

/// A device's [`WaitStats`], one per physical queue (long waits on one queue, a compute-queue
/// refit, do not make another queue's short waits block), and what its dropped fences left.
#[derive(Default)]
pub(crate) struct QueueWaits {
    stats: [WaitStats; QUEUES],
    pub(crate) parked: Parked,
}

/// How long the waits on a queue's fences took recently, which sets how long
/// [`Fence::wait`] polls before blocking.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct WaitStats {
    /// A moving average of the waits (work not done when waited for), in nanoseconds; 0 before
    /// the first.
    typical: AtomicU64,
    /// Waits block at once (the average went above `POLL_UNTIL`; it must come back under
    /// `POLL_FROM` to poll again).
    blocking: AtomicBool,
}

#[cfg(not(target_arch = "wasm32"))]
impl WaitStats {
    /// Polling stops when the average goes above this...
    const POLL_UNTIL: Duration = Duration::from_micros(250);
    /// ...and starts again when it falls under this: an average near the limit does not
    /// switch mode at every wait.
    const POLL_FROM: Duration = Duration::from_micros(200);
    /// The longest polling (twice the average plus 50 us, at most this).
    const MAX_POLL: Duration = Duration::from_micros(450);
    /// Taken off the time of a wait that blocked: about what the OS takes to wake the thread,
    /// which is not the work's. Without it work of 150-200 us that blocked once could look
    /// longer than `POLL_FROM` and keep blocking.
    const WAKE_UP: Duration = Duration::from_micros(50);
    /// Waits count as at most this: anything longer only means "long", and one outlier (a
    /// 10 ms job among short ones) then wears off within a couple of waits.
    const LONGEST: Duration = Duration::from_micros(800);
    /// Cap of `COMPUSHADY_WAIT_SPIN_US`.
    const MAX_FIXED_US: u64 = 10_000;

    /// `COMPUSHADY_WAIT_SPIN_US`, read once.
    fn fixed() -> Option<Duration> {
        static FIXED: OnceLock<Option<Duration>> = OnceLock::new();
        *FIXED.get_or_init(|| {
            let value = std::env::var("COMPUSHADY_WAIT_SPIN_US").ok()?;
            match value.trim().parse::<u64>() {
                Ok(us) if us > Self::MAX_FIXED_US => {
                    log::warn!("compushady: COMPUSHADY_WAIT_SPIN_US={us} capped to {} us", Self::MAX_FIXED_US);
                    Some(Duration::from_micros(Self::MAX_FIXED_US))
                }
                Ok(us) => Some(Duration::from_micros(us)),
                Err(_) => {
                    log::warn!("compushady: ignoring COMPUSHADY_WAIT_SPIN_US={value:?} (expected microseconds)");
                    None
                }
            }
        })
    }

    fn budget(&self) -> Duration {
        if let Some(fixed) = Self::fixed() {
            return fixed;
        }
        // Apple platforms block by default: on an M2 Pro polling saved 9% of a one-shot call
        // when the machine was otherwise idle (129 against 141 us) but cost 20-35% while other
        // applications kept it busy (153-173 against 125-134 us), where blocking was faster.
        if cfg!(target_vendor = "apple") || self.blocking.load(Ordering::Relaxed) {
            return Duration::ZERO;
        }
        let typical = Duration::from_nanos(self.typical.load(Ordering::Relaxed));
        (typical * 2 + Duration::from_micros(50)).min(Self::MAX_POLL)
    }

    /// A wait of work not done when waited for took `took`; `blocked`: polling did not see it
    /// complete.
    fn record(&self, took: Duration, blocked: bool) {
        let took = if blocked { took.saturating_sub(Self::WAKE_UP) } else { took }.min(Self::LONGEST);
        let took = took.as_nanos() as u64;
        // Racing waits may lose an update: it is only an estimate.
        let old = self.typical.load(Ordering::Relaxed);
        let new = match old {
            0 => took,
            // Up slowly (one long wait among short ones), down fast.
            _ if took > old => old / 4 * 3 + took / 4,
            _ => old / 2 + took / 2,
        }
        .max(1);
        self.typical.store(new, Ordering::Relaxed);
        let new = Duration::from_nanos(new);
        if new > Self::POLL_UNTIL {
            self.blocking.store(true, Ordering::Relaxed);
        } else if new < Self::POLL_FROM {
            self.blocking.store(false, Ordering::Relaxed);
        }
    }
}

impl IntoFuture for Fence {
    type Output = Result<()>;
    type IntoFuture = GpuFuture;
    fn into_future(self) -> GpuFuture {
        GpuFuture { state: State::Pending(self, None) }
    }
}

enum State {
    /// Submission failed: resolve to this error.
    Failed(crate::Error),
    /// Waiting; the shared slot gets the result from the waiter thread.
    Pending(Fence, Option<Arc<Mutex<Slot>>>),
    Done,
}

#[derive(Default)]
struct Slot {
    result: Option<Result<()>>,
    waker: Option<Waker>,
}

/// A future resolving when queued GPU work completes (`Fence::into_future`, `*_async`).
pub struct GpuFuture {
    state: State,
}

impl GpuFuture {
    pub(crate) fn from_result(r: Result<Fence>) -> Self {
        match r {
            Ok(fence) => fence.into_future(),
            Err(e) => GpuFuture { state: State::Failed(e) },
        }
    }
}

impl Future for GpuFuture {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        match std::mem::replace(&mut self.state, State::Done) {
            State::Done => Poll::Ready(Ok(())),
            State::Failed(e) => Poll::Ready(Err(e)),
            State::Pending(fence, slot) => {
                if let Err(e) = fence.lost.check() {
                    return Poll::Ready(Err(e));
                }
                if slot.is_none() {
                    if fence.is_done() {
                        // The backend's own result, as `Fence::wait` asks it: after a real loss
                        // D3D12, Metal and WebGPU fences read as done (spec §6.1).
                        return Poll::Ready(fence.lost.observe(fence.inner.wait()));
                    }
                    // Backends that signal completion themselves (WebGPU) need no waiter thread.
                    if fence.inner.register_waker(cx.waker()) {
                        self.state = State::Pending(fence, None);
                        return Poll::Pending;
                    }
                }
                let slot = match slot {
                    Some(slot) => {
                        let mut s = slot.lock().unwrap();
                        if let Some(result) = s.result.take() {
                            return Poll::Ready(fence.lost.observe(result));
                        }
                        s.waker = Some(cx.waker().clone());
                        drop(s);
                        slot
                    }
                    None => {
                        let slot = Arc::new(Mutex::new(Slot { result: None, waker: Some(cx.waker().clone()) }));
                        waiter().send((fence.clone(), slot.clone())).expect("compushady fence waiter thread");
                        slot
                    }
                };
                self.state = State::Pending(fence, Some(slot));
                Poll::Pending
            }
        }
    }
}

type Job = (Fence, Arc<Mutex<Slot>>);

/// The thread that blocks on fences for pending futures.
fn waiter() -> &'static Sender<Job> {
    static WAITER: OnceLock<Sender<Job>> = OnceLock::new();
    WAITER.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("compushady-fence-waiter".into())
            .spawn(move || {
                for (fence, slot) in rx {
                    let result = fence.wait_blocking();
                    let waker = {
                        let mut s = slot.lock().unwrap();
                        s.result = Some(result);
                        s.waker.take()
                    };
                    if let Some(w) = waker {
                        w.wake();
                    }
                }
            })
            .expect("spawn the compushady fence waiter thread");
        tx
    })
}
