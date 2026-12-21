//! Sharing one GPU device and its resources between two copies of compushady in one process
//! (spec 2026-12-08-native-adopt). The structs are the C ABI: `compushady-capi` and the Python
//! module mirror them field for field.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};

use crate::{Error, Result};

/// The layout version of [`NativeDevice`] and [`NativeResource`].
pub const NATIVE_VERSION: u32 = 1;
pub const NATIVE_BACKEND_VULKAN: u32 = 1;
pub const NATIVE_BACKEND_D3D12: u32 = 2;
pub const NATIVE_BACKEND_METAL: u32 = 3;
/// The resting state (D3D12 COMMON, Vulkan GENERAL, Metal: no state): what
/// [`crate::Resource::export_native`] gives, and the only one for buffers.
pub const NATIVE_STATE_COMMON: u32 = 0;
/// A texture someone else owns and expects back as a colour render target after every
/// submission (D3D12 RENDER_TARGET, Vulkan COLOR_ATTACHMENT_OPTIMAL), which is also the state
/// it is adopted in: an image of an OpenXR swapchain between acquire and release. Main queue
/// lists only.
pub const NATIVE_STATE_RENDER_TARGET: u32 = 1;
/// As [`NATIVE_STATE_RENDER_TARGET`], for a depth texture (D3D12 DEPTH_WRITE, Vulkan
/// DEPTH_STENCIL_ATTACHMENT_OPTIMAL: there `D32_FLOAT` only).
pub const NATIVE_STATE_DEPTH_WRITE: u32 = 2;
/// A density map someone else owns ([`Device::adopt_density_map`](crate::Device::adopt_density_map)):
/// the Vulkan layout FRAGMENT_DENSITY_MAP_OPTIMAL_EXT, where it stays.
pub const NATIVE_STATE_DENSITY_MAP: u32 = 3;

/// [`NativeDevice::features`] of a Vulkan device someone else created (an OpenXR runtime, or the
/// application for it): the device has timeline semaphores (the `timelineSemaphore` feature of
/// Vulkan 1.2). Without it every submission is waited for when it is made.
pub const NATIVE_VULKAN_TIMELINE_SEMAPHORE: u64 = 1 << 1;
/// As [`NATIVE_VULKAN_TIMELINE_SEMAPHORE`]: a device of Vulkan 1.2 or later with
/// `VK_KHR_dynamic_rendering` and its `dynamicRendering` feature. Without it render passes use
/// render pass and framebuffer objects.
pub const NATIVE_VULKAN_DYNAMIC_RENDERING: u64 = 1 << 7;
/// As [`NATIVE_VULKAN_TIMELINE_SEMAPHORE`]: the `multiview` feature (Vulkan 1.1).
pub const NATIVE_VULKAN_MULTIVIEW: u64 = 1 << 29;
/// As [`NATIVE_VULKAN_TIMELINE_SEMAPHORE`]: `VK_EXT_fragment_density_map` and its
/// `fragmentDensityMap` feature.
pub const NATIVE_VULKAN_FRAGMENT_DENSITY_MAP: u64 = 1 << 31;
/// As [`NATIVE_VULKAN_TIMELINE_SEMAPHORE`]: the `fragmentDensityMapNonSubsampledImages` feature
/// (with [`NATIVE_VULKAN_FRAGMENT_DENSITY_MAP`]).
pub const NATIVE_VULKAN_FRAGMENT_DENSITY_MAP_PLAIN_TARGETS: u64 = 1 << 32;
/// As [`NATIVE_VULKAN_TIMELINE_SEMAPHORE`]: `VK_KHR_present_id` and `VK_KHR_present_wait` with
/// their features ([`SwapchainDesc::frame_latency`](crate::SwapchainDesc::frame_latency)).
pub const NATIVE_VULKAN_PRESENT_WAIT: u64 = 1 << 33;

/// The queue lock of a device, shared by every copy that uses the device: whoever calls a queue
/// (submit, sparse bind, present, wait idle) holds it for the call. `lock`/`unlock` are never
/// null in an exported struct. All three fields zero in the struct of a Vulkan device someone
/// else created: the owner has no lock, and the adopting device makes one
/// ([`crate::Device::export_native`] of it gives it). Refused everywhere else.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeLock {
    pub ctx: *const c_void,
    pub lock: Option<unsafe extern "C" fn(*const c_void)>,
    pub unlock: Option<unsafe extern "C" fn(*const c_void)>,
}

// The context is only passed back to the two functions, from any thread.
unsafe impl Send for NativeLock {}
unsafe impl Sync for NativeLock {}

/// A device as another copy adopts it ([`crate::Device::export_native`]). `handles` per backend:
/// - Vulkan: VkInstance, VkPhysicalDevice, VkDevice, vkGetInstanceProcAddr, then main, compute,
///   copy and video queue as `family | index << 32` (`u64::MAX`: none of its own). The video
///   queue is the last one the device has of the encode family: the ones before it are used too.
/// - D3D12: ID3D12Device, then the DIRECT, COMPUTE and COPY ID3D12CommandQueue.
/// - Metal: MTLDevice, then the main, compute and copy MTLCommandQueue.
///
/// The exporting device must outlive every device adopted from it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeDevice {
    pub version: u32,
    pub backend: u32,
    pub handles: [u64; 8],
    /// Vulkan: the features the device was created with; 0 elsewhere. The bits are private to
    /// the copy that exports them (another copy of the same version reads them back), but
    /// `NATIVE_VULKAN_*`, which someone else's device may set: 0 is a device with none of them.
    pub features: u64,
    pub queue_lock: NativeLock,
}

/// A buffer or texture as another copy adopts it ([`crate::Resource::export_native`]).
/// `handles`: Vulkan VkBuffer or VkImage, then its VkDeviceMemory (0 allowed for a texture
/// adopted in a render target state); D3D12 ID3D12Resource;
/// Metal MTLBuffer or MTLTexture, then the chroma texture of an NV12 texture. An acceleration
/// structure ([`crate::Blas::export_native`], [`crate::Tlas::export_native`]): Vulkan
/// VkAccelerationStructureKHR, then its VkBuffer; D3D12 ID3D12Resource; Metal
/// MTLAccelerationStructure, then for a TLAS compushady's own list of its BLASes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeResource {
    pub version: u32,
    pub handles: [u64; 2],
    /// Vulkan: the offset the resource is bound at in its memory; 0 elsewhere.
    pub offset: u64,
    /// Where the resource is now and rests after every submission that uses it:
    /// [`NATIVE_STATE_COMMON`], or for a texture to adopt [`NATIVE_STATE_RENDER_TARGET`] or
    /// [`NATIVE_STATE_DEPTH_WRITE`].
    pub state: u32,
}

/// One mutex that outlives no guard (locked and unlocked by C calls).
#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
pub(crate) struct RawLock {
    held: Mutex<bool>,
    free: Condvar,
}

#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
impl RawLock {
    fn new() -> Self {
        RawLock { held: Mutex::new(false), free: Condvar::new() }
    }

    fn lock(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        while *held {
            held = self.free.wait(held).unwrap_or_else(|e| e.into_inner());
        }
        *held = true;
    }

    fn unlock(&self) {
        *self.held.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.free.notify_one();
    }
}

/// A device's own queue lock: one mutex per queue of the device. This copy holds only the
/// queue it calls ([`QueueLock::hold_queue`]), so a call that blocks on one queue (a present
/// waiting for vsync, a queue's idle wait) leaves the others free. The exported lock (what
/// another copy holds around its queue calls, and [`QueueLock::hold`]) takes all of them, in
/// order: it is still one lock around every queue for the other copy.
#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
pub(crate) struct QueueLocks {
    /// The queues' handles (`slots[i]` is the lock of `keys[i]`); empty: one slot, every queue.
    keys: Box<[u64]>,
    slots: Box<[RawLock]>,
}

#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
unsafe extern "C" fn raw_lock(ctx: *const c_void) {
    let l = unsafe { &*(ctx as *const QueueLocks) };
    // Always in slot order, and this copy never holds two slots: no deadlock between the two.
    for s in l.slots.iter() {
        s.lock();
    }
}

#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
unsafe extern "C" fn raw_unlock(ctx: *const c_void) {
    let l = unsafe { &*(ctx as *const QueueLocks) };
    for s in l.slots.iter().rev() {
        s.unlock();
    }
}

thread_local! {
    /// The queue locks (their `ctx`, or the address of one queue's slot) this thread holds
    /// through this copy of the crate: a nested `hold` of one of them is a no-op (a recorded
    /// body and its settle tail are submitted under one hold, spec 2026-12-08-native-adopt R3).
    static HELD: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// The lock around every queue call of a device (spec §4.1): the device's own, or the one of the
/// device it was adopted from. Held around the queue call itself, innermost; reentrant on the
/// thread that holds it (this copy's holds only: the other copy never runs on our stack).
#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
pub(crate) enum QueueLock {
    Own(Arc<QueueLocks>),
    Foreign(NativeLock),
}

/// `None`: a nested hold, which leaves the lock to the outer one. The slot: one queue's lock,
/// `None` all of them.
#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
pub(crate) struct QueueGuard<'a>(Option<(&'a QueueLock, Option<usize>)>);

#[cfg_attr(not(any(feature = "vulkan", feature = "d3d12", feature = "metal", test)), allow(dead_code))]
impl QueueLock {
    /// One lock for every queue.
    pub fn new() -> Self {
        Self::per_queue(&[])
    }

    /// One lock per queue handle (duplicates share one), for [`QueueLock::hold_queue`].
    pub fn per_queue(queues: &[u64]) -> Self {
        let mut keys: Vec<u64> = Vec::new();
        for q in queues {
            if !keys.contains(q) {
                keys.push(*q);
            }
        }
        let slots = (0..keys.len().max(1)).map(|_| RawLock::new()).collect();
        QueueLock::Own(Arc::new(QueueLocks { keys: keys.into(), slots }))
    }

    /// The lock of a Vulkan device to adopt: its owner's, or a new one when the owner has none
    /// (a device made outside compushady: all of `native` zero).
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    pub fn adopted(native: NativeLock) -> Result<Self> {
        if native.ctx.is_null() && native.lock.is_none() && native.unlock.is_none() {
            return Ok(QueueLock::new());
        }
        QueueLock::foreign(native)
    }

    pub fn foreign(native: NativeLock) -> Result<Self> {
        if native.lock.is_none() || native.unlock.is_none() {
            return Err(Error::Value("the native device has no queue lock".into()));
        }
        Ok(QueueLock::Foreign(native))
    }

    /// Every queue: what another copy holds.
    pub fn hold(&self) -> QueueGuard<'_> {
        let n = self.native();
        let ctx = n.ctx as usize;
        if HELD.with_borrow(|h| h.contains(&ctx)) {
            return QueueGuard(None);
        }
        // Taking the others while holding one queue could deadlock with the exported lock.
        debug_assert!(!self.holds_a_queue(), "the whole queue lock taken while one queue's is held");
        unsafe { (n.lock.unwrap())(n.ctx) };
        HELD.with_borrow_mut(|h| h.push(ctx));
        QueueGuard(Some((self, None)))
    }

    /// The queue `queue` (its handle) only, on a lock of our own with a slot for it; anywhere
    /// else (a foreign lock, one slot, an unknown queue) the whole lock.
    pub fn hold_queue(&self, queue: u64) -> QueueGuard<'_> {
        let QueueLock::Own(l) = self else { return self.hold() };
        let Some(i) = l.keys.iter().position(|k| *k == queue).filter(|_| l.slots.len() > 1) else { return self.hold() };
        let (ctx, id) = (Arc::as_ptr(l) as usize, &l.slots[i] as *const RawLock as usize);
        if HELD.with_borrow(|h| h.contains(&ctx) || h.contains(&id)) {
            return QueueGuard(None);
        }
        // Two queues' slots held at once could deadlock with the exported lock (it takes them in
        // order) or with another thread holding them the other way round.
        debug_assert!(!self.holds_a_queue(), "a queue's lock taken while another queue's is held");
        l.slots[i].lock();
        HELD.with_borrow_mut(|h| h.push(id));
        QueueGuard(Some((self, Some(i))))
    }

    /// Whether this thread holds the slot of one queue of this lock.
    fn holds_a_queue(&self) -> bool {
        let QueueLock::Own(l) = self else { return false };
        HELD.with_borrow(|h| l.slots.iter().any(|s| h.contains(&(s as *const RawLock as usize))))
    }

    /// Whether this thread holds the whole lock (through this copy).
    #[cfg_attr(not(all(feature = "d3d12", windows)), allow(dead_code))]
    pub fn held(&self) -> bool {
        let ctx = self.native().ctx as usize;
        HELD.with_borrow(|h| h.contains(&ctx))
    }

    /// The lock as exported: ours points into this `QueueLock`, which must outlive the adopters.
    pub fn native(&self) -> NativeLock {
        match self {
            QueueLock::Own(l) => NativeLock { ctx: Arc::as_ptr(l) as *const c_void, lock: Some(raw_lock), unlock: Some(raw_unlock) },
            QueueLock::Foreign(n) => *n,
        }
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        let Some((lock, slot)) = self.0 else { return };
        let own = match (lock, slot) {
            (QueueLock::Own(l), Some(i)) => Some(&l.slots[i]),
            _ => None,
        };
        let id = own.map_or(lock.native().ctx as usize, |s| s as *const RawLock as usize);
        HELD.with_borrow_mut(|h| {
            if let Some(i) = h.iter().rposition(|c| *c == id) {
                h.remove(i);
            }
        });
        match own {
            Some(s) => s.unlock(),
            None => {
                let n = lock.native();
                unsafe { (n.unlock.unwrap())(n.ctx) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn layouts_are_the_abi() {
        use std::mem::{align_of, offset_of, size_of};
        // What the C and Python mirrors lay out on every target: C rules for these fields.
        let p = size_of::<usize>();
        let a64 = align_of::<u64>();
        assert_eq!(size_of::<NativeLock>(), 3 * p);
        assert_eq!(align_of::<NativeLock>(), p);
        assert_eq!((offset_of!(NativeLock, ctx), offset_of!(NativeLock, lock), offset_of!(NativeLock, unlock)), (0, p, 2 * p));
        assert_eq!((offset_of!(NativeDevice, version), offset_of!(NativeDevice, backend)), (0, 4));
        assert_eq!((offset_of!(NativeDevice, handles), offset_of!(NativeDevice, features), offset_of!(NativeDevice, queue_lock)), (8, 72, 80));
        assert_eq!(align_of::<NativeDevice>(), a64.max(p));
        // 104 on 64-bit targets; on 32-bit ones 92 where u64 aligns to 4 (x86), 96 where to 8 (ARM).
        assert_eq!(size_of::<NativeDevice>(), (80 + 3 * p).next_multiple_of(align_of::<NativeDevice>()));
        let handles = a64.max(4);
        assert_eq!(offset_of!(NativeResource, version), 0);
        assert_eq!((offset_of!(NativeResource, handles), offset_of!(NativeResource, offset), offset_of!(NativeResource, state)), (handles, handles + 16, handles + 24));
        assert_eq!(align_of::<NativeResource>(), a64);
        // 40 on 64-bit targets; 32 on x86, 40 on ARM.
        assert_eq!(size_of::<NativeResource>(), (handles + 28).next_multiple_of(a64));
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(std::mem::size_of::<NativeDevice>(), 104);
            assert_eq!(std::mem::offset_of!(NativeDevice, handles), 8);
            assert_eq!(std::mem::offset_of!(NativeDevice, features), 72);
            assert_eq!(std::mem::offset_of!(NativeDevice, queue_lock), 80);
            assert_eq!(std::mem::size_of::<NativeResource>(), 40);
            assert_eq!(std::mem::offset_of!(NativeResource, handles), 8);
            assert_eq!(std::mem::offset_of!(NativeResource, offset), 24);
            assert_eq!(std::mem::offset_of!(NativeResource, state), 32);
        }
    }

    #[test]
    fn own_lock_excludes_and_exports_itself() {
        let lock = QueueLock::new();
        let native = lock.native();
        let g = lock.hold();
        // Another thread taking the exported lock waits for `g`.
        let taken = Arc::new(AtomicU32::new(0));
        let t = {
            let taken = taken.clone();
            let ctx = native.ctx as usize;
            let (l, u) = (native.lock.unwrap(), native.unlock.unwrap());
            std::thread::spawn(move || unsafe {
                l(ctx as *const c_void);
                taken.store(1, Ordering::SeqCst);
                u(ctx as *const c_void);
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(taken.load(Ordering::SeqCst), 0);
        drop(g);
        t.join().unwrap();
        assert_eq!(taken.load(Ordering::SeqCst), 1);
    }

    /// Whether `f` returns within 50 ms on another thread (it is joined either way, once `g`
    /// drops).
    fn runs_while<G>(g: G, f: impl FnOnce() + Send + 'static) -> bool {
        let taken = Arc::new(AtomicU32::new(0));
        let t = {
            let taken = taken.clone();
            std::thread::spawn(move || {
                f();
                taken.store(1, Ordering::SeqCst);
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        let ran = taken.load(Ordering::SeqCst) == 1;
        drop(g);
        t.join().unwrap();
        ran
    }

    #[test]
    fn queues_hold_their_own_lock_the_export_all() {
        let lock = Arc::new(QueueLock::per_queue(&[10, 20, 10, 30]));
        let QueueLock::Own(l) = &*lock else { unreachable!() };
        assert_eq!(l.slots.len(), 3);
        let native = lock.native();
        let ctx = native.ctx as usize;
        let (nl, nu) = (native.lock.unwrap(), native.unlock.unwrap());
        // Another queue is free while one is held (a present waiting for vsync).
        let other = lock.clone();
        assert!(runs_while(lock.hold_queue(10), move || drop(other.hold_queue(20))));
        // The same queue waits.
        let same = lock.clone();
        assert!(!runs_while(lock.hold_queue(10), move || drop(same.hold_queue(10))));
        // The exported lock (another copy) waits for any one queue, and any queue for it.
        assert!(!runs_while(lock.hold_queue(30), move || unsafe {
            nl(ctx as *const c_void);
            nu(ctx as *const c_void);
        }));
        let one = lock.clone();
        assert!(!runs_while(lock.hold(), move || drop(one.hold_queue(20))));
        // Unknown queues take the whole lock; a queue under the whole lock nests.
        let one = lock.clone();
        assert!(!runs_while(lock.hold_queue(99), move || drop(one.hold_queue(20))));
        let all = lock.hold();
        drop(lock.hold_queue(10));
        drop(all);
        // Nested holds of one queue, then free again.
        let g = lock.hold_queue(20);
        drop(lock.hold_queue(20));
        drop(g);
        let again = lock.clone();
        assert!(runs_while((), move || drop(again.hold_queue(20))));
    }

    #[test]
    fn a_nested_hold_is_a_no_op() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn l(_: *const c_void) {
            CALLS.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn u(_: *const c_void) {
            CALLS.fetch_add(10, Ordering::SeqCst);
        }
        let lock = QueueLock::foreign(NativeLock { ctx: 0x1234 as *const c_void, lock: Some(l), unlock: Some(u) }).unwrap();
        let outer = lock.hold();
        drop(lock.hold());
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
        drop(outer);
        assert_eq!(CALLS.load(Ordering::SeqCst), 11);
        // Held again from scratch once released.
        drop(lock.hold());
        assert_eq!(CALLS.load(Ordering::SeqCst), 22);
        // The own lock too: a nested hold on the same thread does not deadlock.
        let own = QueueLock::new();
        let g = own.hold();
        drop(own.hold());
        drop(g);
    }

    #[test]
    fn foreign_lock_calls_through() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn l(_: *const c_void) {
            CALLS.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn u(_: *const c_void) {
            CALLS.fetch_add(10, Ordering::SeqCst);
        }
        let lock = QueueLock::foreign(NativeLock { ctx: std::ptr::null(), lock: Some(l), unlock: Some(u) }).unwrap();
        drop(lock.hold());
        assert_eq!(CALLS.load(Ordering::SeqCst), 11);
        // An adopter re-exports the exporter's lock unchanged.
        assert_eq!(lock.native().lock.map(|f| f as usize), Some(l as *const () as usize));
        let none = NativeLock { ctx: std::ptr::null(), lock: None, unlock: Some(u) };
        assert!(matches!(QueueLock::foreign(none), Err(crate::Error::Value(_))));
        // Adoption: half a lock is still refused, none at all is a lock of the adopter's own.
        assert!(matches!(QueueLock::adopted(none), Err(crate::Error::Value(_))));
        assert!(matches!(QueueLock::adopted(lock.native()), Ok(QueueLock::Foreign(_))));
        let own = QueueLock::adopted(NativeLock { ctx: std::ptr::null(), lock: None, unlock: None }).unwrap();
        assert!(matches!(own, QueueLock::Own(_)) && own.native().lock.is_some());
    }
}
