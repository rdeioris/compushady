//! Asynchronous completion of GPU work.
//!
//! Every queued operation (`Compute::dispatch_submit`, `Resource::copy_to_submit`, ...) returns a
//! [`Fence`]: poll it with [`Fence::is_done`], block with [`Fence::wait`], or `.await` it from any
//! async runtime (it implements [`IntoFuture`]). Futures do not depend on a runtime: a single
//! waiter thread blocks on pending fences and wakes the tasks waiting for them (in browsers the
//! WebGPU completion callbacks wake them instead, as there are no threads).
//!
//! Work runs in submission order on the device's queue, so a fence covers every earlier
//! submission on the same device too.

use std::any::Any;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};

use crate::Result;
use crate::backend::FenceImpl;

/// Completion of queued GPU work. Keeps the resources and pipelines it uses alive until it is
/// dropped (dropping a pending fence does not cancel the work).
#[derive(Clone)]
pub struct Fence {
    inner: Arc<dyn FenceImpl>,
    _keep: Arc<Vec<Arc<dyn Any + Send + Sync>>>,
}

impl std::fmt::Debug for Fence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fence").field("done", &self.is_done()).finish()
    }
}

impl Fence {
    pub(crate) fn new(inner: Arc<dyn FenceImpl>, keep: Vec<Arc<dyn Any + Send + Sync>>) -> Self {
        Self { inner, _keep: Arc::new(keep) }
    }

    /// Has the work completed? Never blocks.
    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    /// Block until the work has completed.
    pub fn wait(&self) -> Result<()> {
        self.inner.wait()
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
                if slot.is_none() {
                    if fence.is_done() {
                        return Poll::Ready(Ok(()));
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
                            return Poll::Ready(result);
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
                    let result = fence.wait();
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
