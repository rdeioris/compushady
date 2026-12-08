# Native Device and Resource Adoption Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a second copy of compushady in the same process (another cdylib, a Python extension that embeds its own crate, a host engine) adopts the first copy's GPU device and its buffers and textures, with no copies and no interop through the OS. `Device::export_native` / `Device::adopt_native` and `Resource::export_native` / `Device::adopt_buffer` / `Device::adopt_texture` on Vulkan, D3D12 and Metal, and the same in C and Python. The C API and Python also get the H.264 `VideoEncoder`, so a Python program can encode a texture another library rendered.

**Why:** two libraries that both embed compushady (for example a renderer and a video streamer) each open their own device today. Sharing a frame means a readback through host memory. Adoption makes the second copy a client of the first one's device, so a texture rendered by one copy is read by the other on the GPU.

**Spec:** `docs/superpowers/specs/2026-12-08-native-adopt-design.md` (approved). Read it in full first; it is binding. Where this plan narrows it, the Decisions below say so.

**Architecture:**
- **Core types and the resting rule (Task 1):** a new module `crates/compushady/src/native.rs` with the `#[repr(C)]` structs, the version and backend constants, and `QueueLock` (one lock per device, ours or the exporter's). `DeviceImpl`/`ResourceImpl` gain export and adopt hooks with `Unsupported` defaults. The tracker gains a set of *resting* resources. Every submission that uses one ends with a full barrier and a settle of that resource to `State::COMMON`, and the device state records it as COMMON. Recorded lists that use a resting resource are replayed as one-shot lists. All of this is tested on the fake backend.
- **Backends (Tasks 2–4):** Vulkan wraps a foreign `VkDevice` (`Logical.owned = false`, no `vkDestroyDevice`), takes `QueueLock` around every queue call, and wraps foreign `VkBuffer`/`VkImage` without owning their memory. D3D12 and Metal AddRef/retain the foreign device, queues and resources.
- **Front ends (Tasks 5–6):** five C functions and their Python wrappers (`Device.adopt`, `Buffer.adopt`, `Texture2D.adopt`, `export_native()`), then the video encoder in C and Python.
- **Two copies for real (Task 7):** a test-only cdylib `compushady_adopt_test` that statically links its own copy of the crate. Python loads both libraries, the test cdylib exports, `compushady_native` adopts.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), ash 0.38 (`Entry::from_static_fn`, `Instance::load`, `Device::load`, `vkGetDeviceQueue`), windows 0.62 (`ID3D12Device::GetAdapterLuid`, `IDXGIFactory4::EnumAdapterByLuid`, `Interface::from_raw_borrowed`), objc2-metal 0.3 (`Retained::retain`), ctypes on Python 3.6 syntax.

**Depends on:** `main` at `58034f3` or later. Nothing else in flight touches `native.rs`. Task 2 edits every Vulkan submit site, so rebase it last if another plan touches `vulkan/mod.rs` in the meantime.

## Decisions

- **D1. `NativeLock` function fields are `Option<unsafe extern "C" fn(*const c_void)>`.** Same ABI as the spec's bare function pointers, but a zeroed struct from C or Python is caught: adopt refuses a `None` with `Error::Value`, not a crash.
- **D2. One `QueueLock` per device, covering every queue (main, compute, copy, video, present).** The spec's single `queue_lock`; per-queue locks would need a lock array in the ABI for no measured gain.
- **D3. The queue lock is taken innermost**, after the backend's per-queue mutex and only around the queue call itself (`vkQueueSubmit`, `vkQueueBindSparse`, `vkQueuePresentKHR`, `vkQueueWaitIdle`, `ExecuteCommandLists`, `ID3D12CommandQueue::Signal`/`Wait`, `[MTLCommandBuffer commit]`). Nothing that can block on the other copy runs under it, so lock order across copies cannot invert.
- **D4. D3D12 and Metal take the lock too**, though their queues are free-threaded. One rule for every backend keeps submission order between the copies the order the GPU sees, which the resting rule relies on.
- **D5. Vulkan queues travel as `family | index << 32` in `handles[4..8]`, not as `VkQueue`.** The adopter calls `vkGetDeviceQueue` and gets the same handle, and it needs the family index anyway for barriers and pools. `u64::MAX` marks a queue the exporter has no own family for (aliasing main, as the exporter does).
- **D6. Vulkan `features` is a bitset of the booleans `create_logical` chose** (bindless, ray tracing, mesh, 16-bit, video and the rest). The adopter must not re-derive them: environment variables and `BackendOptions` may differ between the copies, and enabling something the `VkDevice` was not created with is a validation error.
- **D7. D3D12 and Metal `features` is 0.** Both query feature support from the device object itself, so there is nothing to carry.
- **D8. Adopted devices never have breadcrumbs or a device-lost report of their own** (`Device::wrap(inner, false)`). Markers and fault reporting belong to whoever created the device.
- **D9. Only `NativeResource.state == NATIVE_STATE_COMMON` (0) is accepted**; anything else is `Error::Value`. The spec defines no other state and the resting rule needs COMMON.
- **D10. A resource is resting from the moment it is exported or adopted, on both sides, until it is dropped.** `Resource::export_native` settles it to COMMON with a present-style submission and waits for it first.
- **D11. Recorded lists that use a resting resource keep their recorded body.** The settle goes in a small one-shot *tail* list, submitted on the same queue right after the body, under the same state lock. Queue order makes it follow the body. Replaying the body as one-shot is not acceptable: a host such as STRATA records its per-tick lists for speed, and exporting one of its buffers must not turn every tick back into a one-shot list. (Controller ruling, replacing the draft's replay.)
- **D12. Vulkan adopted buffers must be `HeapType::Default`; Upload/Readback adoption is `Unsupported` on Vulkan.** A `VkDeviceMemory` can be mapped once and the exporter owns the mapping. D3D12 and Metal allow all heap types (their maps are reference counted or always mapped).
- **D13. Vulkan adopted resources do not own their `VkBuffer`/`VkImage` or memory; D3D12 and Metal adopted resources hold a reference** (AddRef/retain). Vulkan handles are not reference counted, so the exporter's resource must outlive the adopter's (the Python `owner` reference does this); on COM and Objective-C the safer choice is free.
- **D14. Exported sparse resources, views, acceleration structures and Metal heap-placed resources are refused** (`Unsupported`). Sparse bindings, view parents and the Metal per-copy `MTLFence` that orders untracked heap resources do not cross a copy boundary.
- **D15. The exporter's device must outlive every adopter.** The exported `NativeLock.ctx` points into the exporter's `Logical`/`Gpu`; documented on `export_native` and enforced in Python by keeping the exporter object referenced from the adopter (`owner`).
- **D16. No C header file is added.** The repo has none for the Rust C API; the doc comments in `crates/compushady-capi/src/lib.rs` are the header, as for every other function.
- **D17. The two-copy test is a new workspace member `crates/compushady-adopt-test` (cdylib `compushady_adopt_test`), not in `default-members`.** A cdylib links its own copy of the crate, which is exactly the situation the spec targets, and keeping it out of default members keeps the normal build unchanged.
- **D18. Video encoding in C and Python follows the Rust API exactly** (`VideoEncoderDesc`, `encode(picture, force_idr)` returning Annex B bytes). `force_idr` maps to `VideoEncoder::request_idr` before `encode`.

## Global Constraints

- **Worktree and git:**
  - Work in `C:\Users\rober\compushady-adopt` (branch `native-adopt`, cut from `main`). Never touch `C:\Users\rober\compushady` or any other worktree.
  - Commit by path (`git add <paths>`), short human subject lines, **no `Co-Authored-By` or any Claude line**. `main` stays linear: the branch is rebased, never merged.
  - Never run `cargo fmt` (the code is hand formatted). Never push.
- **Builds:** `CARGO_TARGET_DIR=X:/cs-adopt-target`, `CARGO_INCREMENTAL=0`, one cargo job at a time, `-j 8`. Rust suites run with `-- --test-threads=1 --no-fail-fast`.
- **Machines:**
  - **W** (local Windows, RTX 3070): D3D12 and Vulkan. The driver is flaky under load: a single `DXGI_ERROR_DEVICE_REMOVED` or `VK_ERROR_DEVICE_LOST` in an unrelated test is rerun once before it counts.
  - **V** (remote Vulkan Linux, `ssh root@65.108.138.89`): work under `/root/strata/cs-adopt`. **Every GPU run goes through `/root/gpurun.sh <command>`** (for example `/root/gpurun.sh cargo test -p compushady --test native -- --test-threads=1`). Do not install packages without asking.
  - **L** (Linux RADV, `ssh roberto@192.168.173.111`, `/var/tmp/roberto-compushady-adopt`): Vulkan, second vendor.
  - **M** (Mac, `ssh roberta@192.168.173.5`, `~/compushady-adopt`): Metal. Metal compiles only here. No `timeout` binary: use `perl -e 'alarm 1800; exec @ARGV' -- <cmd>`.
  - Pi 5 and Android are not gated by this plan (no adopt code is platform specific there beyond Vulkan, covered by V and L).
  - Copy sources to a remote with `git bundle` or `rsync` of a commit: commit before every remote run.
- **Validation runs:** `COMPUSHADY_TEST_DEBUG=1` for every new test. D3D12 also with `COMPUSHADY_SYNC_VALIDATION=1`. Mac with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. Grep the output for `VUID`, `SYNC-HAZARD`, `D3D12 ERROR`, `CORRUPTION`: each must be absent (the tests also assert it through `debug_common::clean`).
- **Python:** 3.6 syntax (no f-strings, no walrus, no `dataclasses`). No PyO3. Tests with `python -m unittest`.
- **Lessons:**
  - Find code by symbol (`fn submit_list`, `fn submit_recorded`, `fn replay`, `struct DeviceState`, `fn set_common`, `struct ListTracker`, `fn create_logical`, `impl Drop for Logical`, `impl Drop for VulkanResource`, `fn new_texture`, `fn record_init`, `struct Queue`, `fn queue_submit`, `fn execute`, `fn submit_async`, `fn queue_op`, `fn signal`, `struct Gpu`, `fn commit`). Line numbers in this plan are from `58034f3` and drift.
  - The code wins over this plan: adapt and say so in the commit's task report.
  - Every test asserts only what its input can produce. Concurrency between the two copies is tested by ordering (lock, settle), never by timing.
  - Nothing under the device-state lock waits for the GPU. Nothing under the queue lock waits for anything but the queue call.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/native.rs` (new) | `NATIVE_*` constants, `NativeDevice`, `NativeLock`, `NativeResource`, `QueueLock`/`QueueGuard`, the raw lock thunks, unit tests |
| `crates/compushady/src/lib.rs` | `mod native; pub use native::*;`, `Device::{export_native, adopt_native, adopt_buffer, adopt_texture}`, `Resource::export_native`, desc checks split into `check_buffer_desc`/`check_texture_desc` |
| `crates/compushady/src/backend/mod.rs` | `DeviceImpl::{export_native, adopt_buffer, adopt_texture}`, `ResourceImpl::export_native`, `pub(crate) unsafe fn adopt(native)` dispatch |
| `crates/compushady/src/tracker.rs` | `DeviceState::{rest, is_resting}` and the `resting` set, `forget` clears it; `ListTracker::{used_keys, last_states}` |
| `crates/compushady/src/command_list.rs` | `CommandList::rest`, called from `submit_list`; the finish wrapper |
| `crates/compushady/src/recorded.rs` | replay when a recorded list uses a resting resource |
| `crates/compushady/src/fake.rs` | fake export/adopt (for the core tests), `Log::rested` |
| `crates/compushady/src/backend/vulkan/mod.rs` | `Logical.{owned, queue_lock}`, `create_logical` split into `choose`/`create_device`/`finish_logical`, `features` bitset, `VulkanDevice::adopt`, export, lock at every queue call |
| `crates/compushady/src/backend/vulkan/{resource,swapchain,video,kms}.rs` | adopted `VulkanResource`, view helper shared with `new_texture`, lock at queue calls |
| `crates/compushady/src/backend/d3d12/mod.rs`, `resource.rs` | `Queue::with_queue`, `create_logical` → `assemble`, adopt/export, lock at queue calls |
| `crates/compushady/src/backend/metal/mod.rs`, `resource.rs`, `command_list.rs` | `Queue::with_queue`, adopt/export, lock at commit |
| `crates/compushady/tests/native.rs` (new) | per-backend adopt tests (two `Device`s over one native device in one process) |
| `crates/compushady-capi/src/lib.rs` | the five native C functions, the three video C functions |
| `python/compushady/_native.py` | `_NativeDevice`, `_NativeResource` ctypes structs, `Device.export_native/adopt`, `Resource.export_native`, `Device.adopt_buffer/adopt_texture`, `VideoEncoder` |
| `python/compushady/__init__.py` | `Device` export, `Buffer.adopt`, `Texture2D.adopt`, `Resource.export_native`, `VideoEncoder` |
| `crates/compushady-adopt-test/` (new) | test cdylib with its own crate copy |
| `Cargo.toml` | workspace member `crates/compushady-adopt-test` (not default) |
| `test/test_native.py` (new) | Python adopt, error and two-copy tests |
| `test/test_video.py` (new) | Python video encoder tests |

---

## Task 1: Core types, the resting rule, export hooks (fake backend)

**Files:**
- Create: `crates/compushady/src/native.rs`
- Modify: `crates/compushady/src/lib.rs`, `crates/compushady/src/backend/mod.rs`, `crates/compushady/src/tracker.rs`, `crates/compushady/src/command_list.rs`, `crates/compushady/src/recorded.rs`, `crates/compushady/src/fake.rs`

**Interfaces:**
- Consumes: `DeviceState::{states_of, holder_of, set_common, forget}`, `CommandList::{full_barrier, settle}`, `CommandListImpl::settle(resource, sub, from, holder)`, `Device::{wrap, new_resource, submit_with, replay}`, `tracked_key`, `resource_key`.
- Produces:
  - `pub const NATIVE_VERSION: u32 = 1; pub const NATIVE_BACKEND_VULKAN: u32 = 1; pub const NATIVE_BACKEND_D3D12: u32 = 2; pub const NATIVE_BACKEND_METAL: u32 = 3; pub const NATIVE_STATE_COMMON: u32 = 0;`
  - `#[repr(C)] pub struct NativeLock { pub ctx: *const c_void, pub lock: Option<unsafe extern "C" fn(*const c_void)>, pub unlock: Option<unsafe extern "C" fn(*const c_void)> }`
  - `#[repr(C)] pub struct NativeDevice { pub version: u32, pub backend: u32, pub handles: [u64; 8], pub features: u64, pub queue_lock: NativeLock }`
  - `#[repr(C)] pub struct NativeResource { pub version: u32, pub handles: [u64; 2], pub offset: u64, pub state: u32 }`
  - `pub(crate) enum QueueLock`, `QueueLock::{new() -> QueueLock, foreign(NativeLock) -> Result<QueueLock>, hold(&self) -> QueueGuard<'_>, native(&self) -> NativeLock}`
  - `Device::export_native(&self) -> Result<NativeDevice>`, `pub unsafe fn Device::adopt_native(native: &NativeDevice) -> Result<Device>`, `pub unsafe fn Device::adopt_buffer(&self, native: &NativeResource, desc: BufferDesc) -> Result<Buffer>`, `pub unsafe fn Device::adopt_texture(&self, native: &NativeResource, desc: TextureDesc) -> Result<Texture>`, `Resource::export_native(&self) -> Result<NativeResource>`
  - `DeviceImpl::export_native(&self) -> Result<NativeDevice>`, `unsafe fn DeviceImpl::adopt_buffer(&self, &NativeResource, &BufferDesc) -> Result<Arc<dyn ResourceImpl>>`, `unsafe fn DeviceImpl::adopt_texture(&self, &NativeResource, &TextureDesc) -> Result<Arc<dyn ResourceImpl>>`, `ResourceImpl::export_native(&self) -> Result<NativeResource>`, `pub(crate) unsafe fn backend::adopt(native: &NativeDevice) -> Result<Arc<dyn DeviceImpl>>`
  - `DeviceState::{rest(key), is_resting(key) -> bool, any_resting(keys) -> bool}`, `ListTracker::{used_keys() -> Vec<ResourceKey>, last_states(key) -> Vec<(Sub, State)>}`

- [ ] **Step 1: Write the failing unit tests for `native.rs`.** Create `crates/compushady/src/native.rs` with only the test module below and `mod native;` in `lib.rs`. They pin the ABI sizes the C and Python mirrors depend on and the lock's behaviour.

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn layouts_are_the_abi() {
        assert_eq!(std::mem::size_of::<NativeLock>(), 3 * std::mem::size_of::<usize>());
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
        assert_eq!(lock.native().lock.map(|f| f as usize), Some(l as usize));
        let none = NativeLock { ctx: std::ptr::null(), lock: None, unlock: Some(u) };
        assert!(matches!(QueueLock::foreign(none), Err(crate::Error::Value(_))));
    }
}
```

- [ ] **Step 2: Run them to see them fail.**
  `cargo test -p compushady --lib native:: -- --test-threads=1` → compile errors (`NativeLock`, `QueueLock` not found).

- [ ] **Step 3: Implement `native.rs`.** Put this above the test module:

```rust
//! Sharing one GPU device and its resources between two copies of compushady in one process
//! (spec 2026-12-08-native-adopt). The structs are the C ABI: `compushady-capi` and the Python
//! module mirror them field for field.

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};

use crate::{Error, Result};

/// The layout version of [`NativeDevice`] and [`NativeResource`].
pub const NATIVE_VERSION: u32 = 1;
pub const NATIVE_BACKEND_VULKAN: u32 = 1;
pub const NATIVE_BACKEND_D3D12: u32 = 2;
pub const NATIVE_BACKEND_METAL: u32 = 3;
/// The resting state (D3D12 COMMON, Vulkan GENERAL, Metal: no state): the only one defined.
pub const NATIVE_STATE_COMMON: u32 = 0;

/// The queue lock of a device, shared by every copy that uses the device: whoever calls a queue
/// (submit, sparse bind, present, wait idle) holds it for the call. `lock`/`unlock` are never
/// null in an exported struct; `Option` only lets adoption refuse a zeroed one.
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
///   copy and video queue as `family | index << 32` (`u64::MAX`: none of its own).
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
    /// Vulkan: the features the device was created with (backend private bits); 0 elsewhere.
    pub features: u64,
    pub queue_lock: NativeLock,
}

/// A buffer or texture as another copy adopts it ([`crate::Resource::export_native`]).
/// `handles`: Vulkan VkBuffer or VkImage, then its VkDeviceMemory; D3D12 ID3D12Resource;
/// Metal MTLBuffer or MTLTexture, then the chroma texture of an NV12 texture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeResource {
    pub version: u32,
    pub handles: [u64; 2],
    /// Vulkan: the offset the resource is bound at in its memory; 0 elsewhere.
    pub offset: u64,
    /// Always [`NATIVE_STATE_COMMON`].
    pub state: u32,
}

/// A device's own queue lock: a mutex that outlives no guard (locked and unlocked by C calls).
pub(crate) struct RawLock {
    held: Mutex<bool>,
    free: Condvar,
}

unsafe extern "C" fn raw_lock(ctx: *const c_void) {
    let l = unsafe { &*(ctx as *const RawLock) };
    let mut held = l.held.lock().unwrap_or_else(|e| e.into_inner());
    while *held {
        held = l.free.wait(held).unwrap_or_else(|e| e.into_inner());
    }
    *held = true;
}

unsafe extern "C" fn raw_unlock(ctx: *const c_void) {
    let l = unsafe { &*(ctx as *const RawLock) };
    *l.held.lock().unwrap_or_else(|e| e.into_inner()) = false;
    l.free.notify_one();
}

/// The lock around every queue call of a device (spec §4.1): the device's own, or the one of the
/// device it was adopted from. Not reentrant: held only around the queue call itself, innermost.
pub(crate) enum QueueLock {
    Own(Arc<RawLock>),
    Foreign(NativeLock),
}

pub(crate) struct QueueGuard<'a>(&'a QueueLock);

impl QueueLock {
    pub fn new() -> Self {
        QueueLock::Own(Arc::new(RawLock { held: Mutex::new(false), free: Condvar::new() }))
    }

    pub fn foreign(native: NativeLock) -> Result<Self> {
        if native.lock.is_none() || native.unlock.is_none() {
            return Err(Error::Value("the native device has no queue lock".into()));
        }
        Ok(QueueLock::Foreign(native))
    }

    pub fn hold(&self) -> QueueGuard<'_> {
        let n = self.native();
        unsafe { (n.lock.unwrap())(n.ctx) };
        QueueGuard(self)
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
        let n = self.0.native();
        unsafe { (n.unlock.unwrap())(n.ctx) };
    }
}
```

  Add to `lib.rs` next to the other modules: `mod native;` and `pub use native::{NativeDevice, NativeLock, NativeResource, NATIVE_BACKEND_D3D12, NATIVE_BACKEND_METAL, NATIVE_BACKEND_VULKAN, NATIVE_STATE_COMMON, NATIVE_VERSION};` (and `pub(crate) use native::QueueLock;` for the backends).

- [ ] **Step 4: Run the unit tests.** `cargo test -p compushady --lib native:: -- --test-threads=1` → 3 passed.

- [ ] **Step 5: Write the failing core tests for export/adopt and the resting rule on the fake backend.** Append to the `#[cfg(test)]` module of `fake.rs` (where `fake(false)` lives):

```rust
#[test]
fn adopt_checks_version_and_backend() {
    let (d, _) = fake(false);
    let mut n = d.export_native().unwrap();
    n.version = 7;
    let e = unsafe { Device::adopt_native(&n) }.err().unwrap();
    // Both versions named.
    assert!(matches!(&e, Error::Unsupported(m) if m.contains('7') && m.contains(&NATIVE_VERSION.to_string())), "{e:?}");
    n.version = NATIVE_VERSION;
    n.backend = 99;
    assert!(matches!(unsafe { Device::adopt_native(&n) }, Err(Error::Unsupported(_))));
}

#[test]
fn adopt_resource_checks() {
    let (d, _) = fake(false);
    let mut n = NativeResource { version: NATIVE_VERSION, handles: [1, 0], offset: 0, state: 5 };
    let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false };
    assert!(matches!(unsafe { d.adopt_buffer(&n, desc) }, Err(Error::Value(_))));
    n.state = NATIVE_STATE_COMMON;
    assert!(matches!(unsafe { d.adopt_buffer(&n, BufferDesc { size: 0, ..desc }) }, Err(Error::Buffer(_))));
    assert!(matches!(unsafe { d.adopt_buffer(&n, BufferDesc { sparse: true, ..desc }) }, Err(Error::Unsupported(_))));
    let b = unsafe { d.adopt_buffer(&n, desc) }.unwrap();
    assert_eq!(b.info().size, 256);
}

#[test]
fn resting_resources_end_each_submission_in_common() {
    let (d, log) = fake(false);
    let b = d.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap();
    let other = d.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap();
    b.export_native().unwrap();
    let settles = log.lock().unwrap().settles;
    let mut list = d.create_command_list().unwrap();
    list.copy(&other, &b).unwrap();
    Device::finish(d.submit(list).unwrap()).unwrap();
    let l = log.lock().unwrap();
    // One settle of `b` (the resting one), none of `other`, after a full barrier.
    assert_eq!(l.settles, settles + 1);
    assert!(l.submitted.last().unwrap().settles >= 1);
    drop(l);
    let state = d.state.lock().unwrap();
    assert_eq!(state.states_of(tracked_key(&b.inner)), vec![(Sub::Whole, State::COMMON)]);
}

#[test]
fn unused_resting_resources_are_left_alone() {
    let (d, log) = fake(false);
    let b = d.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap();
    let (x, y) = (d.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap(), d.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap());
    b.export_native().unwrap();
    let settles = log.lock().unwrap().settles;
    let mut list = d.create_command_list().unwrap();
    list.copy(&x, &y).unwrap();
    Device::finish(d.submit(list).unwrap()).unwrap();
    assert_eq!(log.lock().unwrap().settles, settles);
}

#[test]
fn recorded_lists_with_resting_resources_get_a_settle_tail() {
    let (d, log) = fake(false);
    let b = d.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap();
    let x = d.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap();
    let mut list = d.create_command_list().unwrap();
    list.copy(&x, &b).unwrap();
    let rec = list.record().unwrap();
    b.export_native().unwrap();
    let settles = log.lock().unwrap().settles;
    Device::finish(d.submit_recorded(&rec).unwrap()).unwrap();
    Device::finish(d.submit_recorded(&rec).unwrap()).unwrap();
    assert_eq!(log.lock().unwrap().settles, settles + 2);
    // The body is submitted as recorded, not replayed one-shot: check the fake's
    // replay/record counter (add one to its log if it has none).
}

#[test]
fn export_refuses_views_and_sparse() {
    let (d, _) = fake(false);
    let b = d.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false }).unwrap();
    let v = b.view(BufferViewDesc { offset: 0, size: 64, ..Default::default() }).unwrap();
    assert!(matches!(v.export_native(), Err(Error::Unsupported(_))));
}
```

  Adapt the names to the code: the copy call may be `copy_resource` or `copy`, the recorded-list constructor `record`/`finish_recording`, the buffer view constructor and its desc whatever `Resource::view` takes. Grep `fn copy`, `fn record`, `pub fn view` in `command_list.rs`, `recorded.rs` and `lib.rs` first. `Sub` and `State` are `crate::tracker::{Sub, State}`.

- [ ] **Step 6: Run them to see them fail.**
  `cargo test -p compushady --lib fake:: -- --test-threads=1` → compile errors (`export_native`, `adopt_native`, `adopt_buffer` missing).

- [ ] **Step 7: Add the trait hooks.** In `backend/mod.rs`, in `trait DeviceImpl` next to `create_video_encoder`:

```rust
    /// This device as another copy of the crate adopts it (spec §3.1).
    fn export_native(&self) -> Result<crate::NativeDevice> {
        Err(Error::Unsupported(format!("native device export on the {} backend", self.backend().name())))
    }
    /// A buffer of the device this one was adopted from, or that adopted this one.
    /// Safety: `native` names a live buffer of this VkDevice/ID3D12Device/MTLDevice of `desc`.
    unsafe fn adopt_buffer(&self, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (native, desc);
        Err(Error::Unsupported(format!("native buffer adoption on the {} backend", self.backend().name())))
    }
    /// As `adopt_buffer`, for a texture of `desc`, resting in COMMON/GENERAL.
    unsafe fn adopt_texture(&self, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (native, desc);
        Err(Error::Unsupported(format!("native texture adoption on the {} backend", self.backend().name())))
    }
```

  In `trait ResourceImpl`:

```rust
    /// This resource's native handles (spec §3.2). The core refuses views, sparse resources and
    /// acceleration structures before calling it.
    fn export_native(&self) -> Result<crate::NativeResource> {
        Err(Error::Unsupported("native resource export on this backend".into()))
    }
```

  Next to `pub fn discover`:

```rust
/// A device of `native`, on the backend it names (spec §3.1). The version is checked by the core.
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    match native.backend {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        crate::NATIVE_BACKEND_VULKAN => unsafe { vulkan::adopt(native) },
        #[cfg(all(feature = "d3d12", windows))]
        crate::NATIVE_BACKEND_D3D12 => unsafe { d3d12::adopt(native) },
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        crate::NATIVE_BACKEND_METAL => unsafe { metal::adopt(native) },
        #[cfg(test)]
        crate::fake::NATIVE_BACKEND_FAKE => Ok(crate::fake::adopt(native)),
        b => Err(Error::Unsupported(format!("native devices of backend {b} (not built into this copy)"))),
    }
}
```

  Until Tasks 2–4, `vulkan::adopt`, `d3d12::adopt` and `metal::adopt` return `Err(Error::Unsupported("native device adoption on the … backend".into()))` so this compiles everywhere.

- [ ] **Step 8: The tracker's resting set.** In `tracker.rs`, add `resting: KeySet<ResourceKey>` to `DeviceState` (initialised empty wherever `DeviceState` is constructed) and:

```rust
    /// `key` is shared with another copy (exported or adopted): every submission that uses it
    /// leaves it in COMMON (spec §4.2).
    pub fn rest(&mut self, key: ResourceKey) {
        self.resting.insert(key);
        self.set_common(key);
    }

    pub fn is_resting(&self, key: ResourceKey) -> bool {
        self.resting.contains(&key)
    }

    pub fn any_resting(&self, keys: impl IntoIterator<Item = ResourceKey>) -> bool {
        !self.resting.is_empty() && keys.into_iter().any(|k| self.resting.contains(&k))
    }
```

  In `fn forget` add `self.resting.remove(&key);`. In `impl ListTracker`:

```rust
    /// Every key the list used.
    pub fn used_keys(&self) -> Vec<ResourceKey> {
        self.last.keys().copied().collect()
    }

    /// The list's final state of each subresource of `key` it used.
    pub fn last_states(&self, key: ResourceKey) -> Vec<(Sub, State)> {
        match self.last.get(&key) {
            None => Vec::new(),
            Some(LEntry::Whole(s)) => vec![(Sub::Whole, *s)],
            Some(LEntry::Subs(v)) => v.iter().enumerate().filter_map(|(m, s)| s.map(|s| (Sub::Sub(m as u32), s))).collect(),
        }
    }
```

  `SubmitParts` (recorded lists) needs `pub(crate) fn used_keys(&self) -> Vec<ResourceKey> { self.tracker.used_keys() }`.

- [ ] **Step 9: `CommandList::rest` and the submit path.** In `command_list.rs` next to `settle`:

```rust
    /// Append, at submit, the return of every resting resource the list used to COMMON (spec
    /// §4.2): a full barrier, then a settle from the list's final state. Returns the keys.
    pub(crate) fn rest(&mut self, state: &DeviceState) -> Result<Vec<ResourceKey>> {
        let keys: Vec<ResourceKey> = self.tracker.used_keys().into_iter().filter(|k| state.is_resting(*k)).collect();
        if keys.is_empty() {
            return Ok(keys);
        }
        self.full_barrier()?;
        for &key in &keys {
            let Some(target) = self.resources.get(&key).cloned() else { continue };
            for (sub, from) in self.tracker.last_states(key) {
                if let Err(e) = self.inner.settle(target.as_ref(), sub, from, self.queue) {
                    self.poisoned = true;
                    return self.device.observe(Err(e));
                }
            }
        }
        Ok(keys)
    }
```

  In `fn submit_list`, replace `prepare(&state, &mut list)?;` with:

```rust
        prepare(&state, &mut list)?;
        let rested = list.rest(&state)?;
        let finish = move |state: &mut DeviceState, value: u64| {
            finish(state, value);
            for key in rested {
                state.set_common(key);
            }
        };
```

  If `self.resources` is keyed by the tracked parent, use the same key `self.tracker` uses (check `fn track_use` / where `resources.entry` is filled); the code wins.

- [ ] **Step 10: Recorded lists (D11).** In `fn submit_recorded` in `recorded.rs`: when `state.any_resting(r.parts.used_keys())`, submit the recorded body as usual. Then, still holding the state lock, build a one-shot list with `CommandList::rest(&state)` for the resting resources that body used, and submit it on the same queue right after the body. Register the tail's `set_common` in the body's finish, as Step 9 does for one-shot lists. The fence returned to the caller is the tail's, so waiting on it covers both. Do not replay the body. If the queue path makes a same-queue tail impossible for some queue kind, stop and report back rather than falling back to replay.

- [ ] **Step 11: Core `Device`/`Resource` methods.** In `lib.rs`, first move the validation at the top of `create_buffer_placed` (zero size, format) into `fn check_buffer_desc(&self, desc: &BufferDesc) -> Result<()>` and the checks of `create_texture_placed` up to `format_caps` into `fn check_texture_desc(&self, desc: &TextureDesc) -> Result<()>`, called from both create functions (no behaviour change). Then add to `impl Device`:

```rust
    /// This device for another copy of compushady in the process ([`Device::adopt_native`]).
    /// This device must outlive every device adopted from it. `Unsupported` on wgpu.
    pub fn export_native(&self) -> Result<NativeDevice> {
        self.alive()?;
        self.inner.export_native()
    }

    /// The device `native` exported by another copy (spec §3.1). The two copies share its queues
    /// under `native.queue_lock`.
    ///
    /// # Safety
    /// `native` comes from [`Device::export_native`] (any copy) and its device is alive.
    pub unsafe fn adopt_native(native: &NativeDevice) -> Result<Device> {
        if native.version != NATIVE_VERSION {
            return Err(Error::Unsupported(format!("native device version {} (this copy has version {NATIVE_VERSION})", native.version)));
        }
        Ok(Device::wrap(unsafe { crate::backend::adopt(native)? }, false))
    }

    /// A buffer exported by the other copy sharing this device (spec §3.2), resting in COMMON.
    ///
    /// # Safety
    /// `native` comes from [`Resource::export_native`] of a buffer of this device, of `desc`,
    /// alive as long as the result.
    pub unsafe fn adopt_buffer(&self, native: &NativeResource, desc: BufferDesc) -> Result<Buffer> {
        self.alive()?;
        check_native_resource(native)?;
        self.check_buffer_desc(&desc)?;
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse buffer".into()));
        }
        let inner = self.observe(unsafe { self.inner.adopt_buffer(native, &desc) })?;
        Ok(self.adopted(inner))
    }

    /// As [`Device::adopt_buffer`], for a texture of `desc`.
    ///
    /// # Safety
    /// As [`Device::adopt_buffer`].
    pub unsafe fn adopt_texture(&self, native: &NativeResource, desc: TextureDesc) -> Result<Texture> {
        self.alive()?;
        check_native_resource(native)?;
        self.check_texture_desc(&desc)?;
        if desc.sparse {
            return Err(Error::Unsupported("adopting a sparse texture".into()));
        }
        // No init: the exporter initialised it.
        let inner = self.observe(unsafe { self.inner.adopt_texture(native, &desc) })?;
        Ok(self.adopted(inner))
    }

    fn adopted(&self, inner: Arc<dyn ResourceImpl>) -> Resource {
        let r = self.new_resource(inner, None);
        self.state.lock().unwrap_or_else(|e| e.into_inner()).rest(tracked_key(&r.inner));
        r
    }
```

  and the free function:

```rust
fn check_native_resource(native: &NativeResource) -> Result<()> {
    if native.version != NATIVE_VERSION {
        return Err(Error::Unsupported(format!("native resource version {} (this copy has version {NATIVE_VERSION})", native.version)));
    }
    if native.state != NATIVE_STATE_COMMON {
        return Err(Error::Value(format!("native resource state {} (only {NATIVE_STATE_COMMON}, COMMON, is defined)", native.state)));
    }
    Ok(())
}
```

  To `impl Resource`:

```rust
    /// This resource for the other copy sharing its device ([`Device::adopt_buffer`],
    /// [`Device::adopt_texture`]). From now on every submission that uses it leaves it in COMMON.
    /// Not for views, sparse resources or acceleration structures.
    pub fn export_native(&self) -> Result<NativeResource> {
        self.device.alive()?;
        if self.inner.is_view() || self.inner.is_acceleration_structure() || self.info().sparse {
            return Err(Error::Unsupported("exporting a view, sparse resource or acceleration structure".into()));
        }
        let native = self.inner.export_native()?;
        // As Swapchain::present: settle wherever it is, then rest.
        let key = tracked_key(&self.inner);
        let mut list = self.device.create_command_list()?;
        list.full_barrier()?;
        let fence = self.device.submit_with(
            list,
            |state, list| {
                for (sub, from) in state.states_of(key) {
                    let holder = state.holder_of(key, sub);
                    list.settle(self, sub, from, holder)?;
                }
                Ok(())
            },
            |state, value| {
                state.rest(key);
                state.record_read(key, stamps::MAIN, value);
            },
        )?;
        Device::finish(fence)?;
        Ok(native)
    }
```

  If `ResourceInfo` has no `sparse` field, use the field the code has (grep `sparse` in `struct ResourceInfo`).

- [ ] **Step 12: Fake backend.** In `fake.rs` add `pub(crate) const NATIVE_BACKEND_FAKE: u32 = 0xfa4e;`. `FakeDevice::export_native` returns `NativeDevice { version: NATIVE_VERSION, backend: NATIVE_BACKEND_FAKE, handles: [Arc::as_ptr(&log) as u64, 0, 0, 0, 0, 0, 0, 0], features: 0, queue_lock: self.lock.native() }` (give `FakeDevice` a `lock: QueueLock` field). `fake::adopt(native)` rebuilds a `FakeDevice` over the same `Log` (`Arc::increment_strong_count` then `Arc::from_raw` on handle 0) with `QueueLock::foreign(native.queue_lock)`. `FakeDevice::adopt_buffer`/`adopt_texture` return `FakeResource` with the info `create_buffer`/`create_texture` would give. `FakeResource::export_native` returns `NativeResource { version: NATIVE_VERSION, handles: [self as *const _ as u64, 0], offset: 0, state: NATIVE_STATE_COMMON }`.

- [ ] **Step 13: Run the core tests.** `cargo test -p compushady --lib -- --test-threads=1 --no-fail-fast` → all pass, including the 6 new fake tests and the 3 native tests.

- [ ] **Step 14: Build every backend.** `cargo build -p compushady --features vulkan,d3d12,wgpu` on W; `cargo build -p compushady --features metal,wgpu` on M. Both clean, no warnings from the new code.

- [ ] **Step 15: Commit.**

```
git add crates/compushady/src/native.rs crates/compushady/src/lib.rs crates/compushady/src/backend/mod.rs crates/compushady/src/tracker.rs crates/compushady/src/command_list.rs crates/compushady/src/recorded.rs crates/compushady/src/fake.rs crates/compushady/src/backend/vulkan/mod.rs crates/compushady/src/backend/d3d12/mod.rs crates/compushady/src/backend/metal/mod.rs
git commit -m "Add native device and resource export types and the resting rule"
```

---

## Task 2: Vulkan adoption and the queue lock

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/mod.rs`, `resource.rs`, `swapchain.rs`, `video.rs`, `kms.rs` (if it calls a queue)
- Create: `crates/compushady/tests/native.rs`

**Interfaces:**
- Consumes: `QueueLock`, `NativeDevice`, `NativeResource`, `VulkanDevice::new`, `Logical`, `Queue`, `video::VideoQueue`, `VulkanResource`, `Kind`.
- Produces: `pub(crate) unsafe fn vulkan::adopt(native: &NativeDevice) -> Result<Arc<dyn DeviceImpl>>`; `Logical.owned: bool`, `Logical.queue_lock: QueueLock`; `struct Chosen` (the booleans `create_logical` picks) with `fn bits(&self) -> u64` and `fn from_bits(u64) -> Chosen`; `unsafe fn finish_logical(&self, device: ash::Device, chosen: Chosen, queues: &QueuePlan, video_family: Option<u32>, owned: bool, lock: QueueLock) -> Result<Logical>`; `VulkanResource.adopted: bool`; `unsafe fn VulkanResource::adopt_buffer(logical, native, desc)`, `unsafe fn VulkanResource::adopt_texture(logical, native, desc)`, `fn texture_views(...)` shared with `new_texture`.

- [ ] **Step 1: Write the failing integration tests.** Create `crates/compushady/tests/native.rs`:

```rust
//! Native device and resource adoption (spec 2026-12-08-native-adopt): an exporter and an
//! adopter Device over one native device, in one process.

mod debug_common;
use compushady::*;
use debug_common::*;

const FILL: &str = "RWByteAddressBuffer b : register(u0); [numthreads(64, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { b.Store(t.x * 4, t.x * 3 + 1); }";
const DOUBLE: &str = "RWByteAddressBuffer b : register(u0); [numthreads(64, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { b.Store(t.x * 4, b.Load(t.x * 4) * 2); }";
const PAINT: &str = "RWTexture2D<float4> t : register(u0); [numthreads(8, 8, 1)] void main(uint3 i : SV_DispatchThreadID) { t[i.xy] = float4(i.x / 255.0, i.y / 255.0, 0.5, 1); }";

fn adoptable() -> Vec<Device> {
    devices().into_iter().filter(|d| d.backend() != BackendKind::Wgpu).collect()
}

fn run(device: &Device, src: &str, uav: &Resource, groups: (u32, u32)) {
    let shader = shaders::hlsl(src, "main", "cs_6_0").unwrap();
    let c = device.create_compute(&shader, ComputeDesc { uav: &[uav], ..Default::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.dispatch(&c, groups.0, groups.1, 1, &[]).unwrap();
    Device::finish(device.submit(list).unwrap()).unwrap();
}

#[test]
fn buffer_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        assert_eq!(adopter.backend(), exporter.backend());
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false };
        let b = exporter.create_buffer(desc).unwrap();
        run(&exporter, FILL, &b, (1, 1));
        let native = b.export_native().unwrap();
        let a = unsafe { adopter.adopt_buffer(&native, desc) }.unwrap();
        // The adopter reads and writes what the exporter wrote, and the exporter sees it back.
        run(&adopter, DOUBLE, &a, (1, 1));
        run(&exporter, DOUBLE, &b, (1, 1));
        let words = words_of(&exporter, &b);
        assert_eq!(&words[..4], &[4, 16, 28, 40]);
        drop(a);
        clean(&adopter);
        clean(&exporter);
    }
}

#[test]
fn texture_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let desc = TextureDesc::d2(16, 16, Format::R8G8B8A8Unorm);
        let t = exporter.create_texture(desc).unwrap();
        let native = t.export_native().unwrap();
        let a = unsafe { adopter.adopt_texture(&native, desc) }.unwrap();
        run(&adopter, PAINT, &a, (2, 2));
        let pixels = bytes(&exporter, &t);
        assert_eq!(&pixels[..8], &[0, 0, 128, 255, 1, 0, 128, 255]);
        drop(a);
        clean(&adopter);
        clean(&exporter);
    }
}

#[test]
fn adopted_devices_share_the_queue_lock() {
    for exporter in adoptable() {
        let n = exporter.export_native().unwrap();
        let adopter = unsafe { Device::adopt_native(&n) }.unwrap();
        let again = adopter.export_native().unwrap();
        assert_eq!(again.queue_lock.ctx, n.queue_lock.ctx);
        assert_eq!(again.handles, n.handles);
        assert_eq!(again.features, n.features);
    }
}

#[test]
fn adopt_errors() {
    for exporter in adoptable() {
        let mut n = exporter.export_native().unwrap();
        n.queue_lock.lock = None;
        assert!(matches!(unsafe { Device::adopt_native(&n) }, Err(Error::Value(_))));
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let up = exporter.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, stride: 0, format: None, sparse: false }).unwrap();
        let un = up.export_native().unwrap();
        let r = unsafe { adopter.adopt_buffer(&un, BufferDesc { size: 256, heap_type: HeapType::Upload, stride: 0, format: None, sparse: false }) };
        match exporter.backend() {
            BackendKind::Vulkan => assert!(matches!(r, Err(Error::Unsupported(_)))),
            _ => assert!(r.is_ok()),
        }
    }
}

#[test]
fn wgpu_refuses() {
    for d in devices().into_iter().filter(|d| d.backend() == BackendKind::Wgpu) {
        assert!(matches!(d.export_native(), Err(Error::Unsupported(_))));
    }
}
```

  Use the helpers in `tests/debug_common/mod.rs` as they are (`words_of`, `bytes`, `clean`; if `bytes` reads buffers only, read the texture through a readback copy the way other texture tests in `tests/` do). Check `CommandList::dispatch`'s argument order and `Format::R8G8B8A8Unorm`'s exact name.

- [ ] **Step 2: Run on Vulkan to see them fail.**
  `COMPUSHADY_TEST_BACKEND=vulkan cargo test -p compushady --features vulkan,dxc --test native -- --test-threads=1 --no-fail-fast` → `buffer_round_trip`, `texture_round_trip`, `adopted_devices_share_the_queue_lock`, `adopt_errors` fail with `Unsupported("native device export on the vulkan backend")`.

- [ ] **Step 3: The queue lock at every Vulkan queue call.** Add `pub queue_lock: QueueLock` and `pub owned: bool` to `Logical`. At each queue call, take the lock immediately around it, after any per-queue mutex is already held:

```rust
let r = {
    let _q = logical.queue_lock.hold();
    logical.device.queue_submit(queue.queue, &[submit], fence)
};
```

  The sites at `58034f3` (grep to find them, they drift): `vulkan/mod.rs` `queue_submit` ×3, `queue_bind_sparse` ×2, `queue_wait_idle` ×2, plus the submit in the swapchain acquire path; `resource.rs` `queue_bind_sparse` ×2; `swapchain.rs` `queue_submit` and `queue_present` ×3; `video.rs` `queue_submit` ×3 (the video queue too: same lock, D2); `kms.rs` any `queue_submit`. Add a unit test at the bottom of `vulkan/mod.rs` that keeps it so:

```rust
#[cfg(test)]
mod queue_lock_tests {
    /// Every queue call holds the queue lock (spec §4.1): within 3 lines after a `hold()`.
    #[test]
    fn every_queue_call_holds_the_lock() {
        let calls = [".queue_submit(", "queue_bind_sparse(", ".queue_present(", ".queue_wait_idle("];
        for (name, src) in [
            ("mod.rs", include_str!("mod.rs")),
            ("resource.rs", include_str!("resource.rs")),
            ("swapchain.rs", include_str!("swapchain.rs")),
            ("video.rs", include_str!("video.rs")),
        ] {
            let lines: Vec<&str> = src.lines().collect();
            for (i, l) in lines.iter().enumerate() {
                if l.trim_start().starts_with("//") || l.contains("\"") || !calls.iter().any(|c| l.contains(c)) {
                    continue;
                }
                let from = i.saturating_sub(3);
                assert!(lines[from..i].iter().any(|p| p.contains("queue_lock.hold()")), "{name}:{} calls a queue without the queue lock", i + 1);
            }
        }
    }
}
```

  `Logical::wait_idle_all` (used by `Drop for VulkanResource`) waits on its own timelines, not `vkDeviceWaitIdle`; if it calls `device_wait_idle` anywhere, replace that with per-queue `queue_wait_idle` under the lock (a device wait would also wait on the other copy's work, and `vkDeviceWaitIdle` needs every queue externally synchronized).

- [ ] **Step 4: Split `create_logical`.** Move the extension and feature choices into `struct Chosen { bindless: bool, timeline: bool, raytracing: bool, accel_update_after_bind: bool, rt_pipeline: bool, micromap: bool, mesh: bool, dynamic_rendering: bool, astc_hdr: bool, ycbcr: bool, view_reinterpretation: bool, shader_16bit: bool, push_constant16: bool, input_output16: bool, int64_atomics: bool, int64_atomics_shared: bool, draw_indirect_count: bool, swapchain: bool, dmabuf_import: bool, video: bool, mutable_types: bool, timestamps: bool, portability: bool, queue_sparse: bool, debug_utils: bool }` (one field per boolean that `create_logical` computes today and stores in `Logical` or uses to fill the create-info chain; the code wins on the exact set). `Chosen::bits` packs them in declaration order, bit 0 first; `Chosen::from_bits` unpacks. Then:
  - `unsafe fn choose(&self) -> Result<Chosen>`: today's body up to building the extension list.
  - `unsafe fn create_device(&self, chosen: &Chosen) -> Result<ash::Device>`: builds the create-info chain from `chosen` and calls `create_device`.
  - `unsafe fn finish_logical(&self, device: ash::Device, chosen: Chosen, owned: bool, lock: QueueLock) -> Result<Logical>`: everything after `create_device` (queues from `self.plan`, per-queue pool/cmd/fence/timeline, the `VideoQueue`, limits, names), filling `owned` and `queue_lock`. Breadcrumb markers and `fault` only when `owned` (D8).
  - `create_logical` becomes `let c = self.choose()?; let d = self.create_device(&c)?; self.finish_logical(d, c, true, QueueLock::new())`.
  Run `cargo test -p compushady --features vulkan,dxc -- --test-threads=1 --no-fail-fast` on W with `COMPUSHADY_TEST_BACKEND=vulkan`: everything that passed before still passes (this step is behaviour free).

- [ ] **Step 5: `impl Drop for Logical` for adopted devices.** When `!self.owned`: wait for this copy's own submissions (its timelines/fences, as today), free its pools, fences, semaphores, framebuffers, render passes and markers, and **skip `destroy_device`**. Never `device_wait_idle` when not owned (it would wait on the other copy, D3).

- [ ] **Step 6: Export and adopt the device.** In `impl DeviceImpl for VulkanDevice`:

```rust
    fn export_native(&self) -> Result<crate::NativeDevice> {
        let l = self.logical()?;
        let queue = |q: Option<(u32, u32)>| q.map_or(u64::MAX, |(f, i)| f as u64 | (i as u64) << 32);
        Ok(crate::NativeDevice {
            version: crate::NATIVE_VERSION,
            backend: crate::NATIVE_BACKEND_VULKAN,
            handles: [
                self.instance.instance.handle().as_raw(),
                self.physical.as_raw(),
                l.device.handle().as_raw(),
                self.instance.entry.static_fn().get_instance_proc_addr as usize as u64,
                queue(Some(self.plan.queues[0])),
                queue(self.plan.compute.map(|i| self.plan.queues[i])),
                queue(self.plan.copy.map(|i| self.plan.queues[i])),
                queue(l.video.as_ref().map(|v| (v.family, 0))),
            ],
            features: l.chosen.bits(),
            queue_lock: l.queue_lock.native(),
        })
    }
```

  (keep the `Chosen` in `Logical` as `chosen`; adapt `QueuePlan` field access to its real shape.) Then the module function:

```rust
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    unsafe {
        let lock = QueueLock::foreign(native.queue_lock)?;
        let gipa: vk::PFN_vkGetInstanceProcAddr = std::mem::transmute(native.handles[3] as usize);
        let entry = ash::Entry::from_static_fn(vk::StaticFn { get_instance_proc_addr: gipa });
        let raw = vk::Instance::from_raw(native.handles[0]);
        let instance = ash::Instance::load(entry.static_fn(), raw);
        let physical = vk::PhysicalDevice::from_raw(native.handles[1]);
        let instance = Arc::new(Instance::foreign(entry, instance, &native.features)?);
        let device = ash::Device::load(instance.instance.fp_v1_0(), vk::Device::from_raw(native.handles[2]));
        let plan = QueuePlan::from_native(&native.handles[4..8]);
        let chosen = Chosen::from_bits(native.features);
        let d = VulkanDevice::with_plan(instance, physical, false, chosen.video, plan);
        let logical = d.finish_logical(device, chosen, false, lock)?;
        d.logical.set(Ok(Arc::new(logical))).ok();
        Ok(Arc::new(d))
    }
}
```

  - `Instance::foreign(entry, instance, features)` builds an `Instance` with `debug = false`, `sync_validation = false`, `surfaces`/`debug_utils` from the `Chosen` bits (the exporter's instance had them iff it enabled them). It never destroys the instance (no `Drop` today; keep it so).
  - `QueuePlan::from_native` decodes `family | index << 32` for main/compute/copy; `u64::MAX` → that kind aliases main, as `QueuePlan` already expresses.
  - `VulkanDevice::with_plan` is `VulkanDevice::new` with the plan given instead of computed; `info` is read from `physical` as `new` does.
  - `finish_logical` takes the video queue family from handle 7 when `chosen.video` (`get_device_queue(family, 0)`, as today).

- [ ] **Step 7: Export and adopt resources.** In `resource.rs`:
  - Add `pub adopted: bool` to `VulkanResource` (false in `new_buffer`/`new_texture`). In `impl Drop for VulkanResource`, when `adopted`: destroy only the views this copy made, never `destroy_buffer`/`destroy_image`/`free_memory`.
  - Move the view creation at the end of `new_texture` into `unsafe fn texture_views(logical: &Logical, image: vk::Image, desc: &TextureDesc, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Result<(vk::ImageView, …)>` returning what `new_texture` stores today; `new_texture` calls it (behaviour free). Move the usage/flags computation into `fn texture_usage(logical: &Logical, desc: &TextureDesc) -> (vk::ImageUsageFlags, vk::ImageCreateFlags)` for the same reason: the adopter must create views with the usage the exporter's image has, and both copies compute it from the same `TextureDesc` and the same `Chosen`.
  - `ResourceImpl::export_native` for `VulkanResource`:

```rust
    fn export_native(&self) -> Result<crate::NativeResource> {
        if self._heap.is_some() || self.tiles.is_some() {
            return Err(Error::Unsupported("exporting a heap-placed or sparse Vulkan resource".into()));
        }
        let handle = match &self.kind {
            Kind::Buffer { buffer, .. } => buffer.as_raw(),
            Kind::Image { image, .. } => image.as_raw(),
        };
        Ok(crate::NativeResource { version: crate::NATIVE_VERSION, handles: [handle, self.memory.as_raw()], offset: self.offset, state: crate::NATIVE_STATE_COMMON })
    }
```

  - `VulkanResource::adopt_buffer(logical, native, desc)`: refuse `desc.heap_type != HeapType::Default` with `Error::Unsupported("adopting an Upload or Readback buffer on Vulkan (its memory is mapped by the exporter)")` (D12). Wrap `vk::Buffer::from_raw(native.handles[0])`, `memory = vk::DeviceMemory::from_raw(native.handles[1])`, `offset = native.offset`, `owned_memory = None`, `adopted = true`, `mapping = None`; create the typed buffer view when `desc.format` is set exactly as `new_buffer` does; the device address when `logical` has buffer device addresses enabled, as `new_buffer` does.
  - `VulkanResource::adopt_texture(logical, native, desc)`: `vk::Image::from_raw(native.handles[0])`, `texture_views(...)` with `texture_usage(logical, desc)`, `extent`/`format` as `new_texture`, `adopted = true`, `level0` as `new_texture`. No `record_init` (the image is already GENERAL, D10).
  - `DeviceImpl::adopt_buffer`/`adopt_texture` for `VulkanDevice` call these with `self.logical()?`.

- [ ] **Step 8: Run the Vulkan tests on W, with validation.**
  `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -p compushady --features vulkan,dxc --test native -- --test-threads=1 --no-fail-fast 2>&1 | tee X:/cs-adopt-target/vk-native.log`, then `grep -E "VUID|SYNC-HAZARD|CORRUPTION" X:/cs-adopt-target/vk-native.log` → no match. Expected: 5 passed (`wgpu_refuses` trivially).
  `cargo test -p compushady --features vulkan --lib queue_lock_tests` → 1 passed.

- [ ] **Step 9: Full Vulkan suite on W, V and L.** W: `COMPUSHADY_TEST_BACKEND=vulkan cargo test -p compushady --features vulkan,dxc -- --test-threads=1 --no-fail-fast`. V (after committing and copying): `cd /root/strata/cs-adopt && /root/gpurun.sh cargo test -p compushady --features vulkan,dxc -- --test-threads=1 --no-fail-fast`, then `/root/gpurun.sh env COMPUSHADY_TEST_DEBUG=1 cargo test -p compushady --features vulkan,dxc --test native -- --test-threads=1`. L: the same two runs without `gpurun.sh`. Expected: no new failures against the `58034f3` baseline; the native suite passes with no `VUID`/`SYNC-HAZARD`.

- [ ] **Step 10: Commit.**

```
git add crates/compushady/src/backend/vulkan crates/compushady/tests/native.rs
git commit -m "Adopt Vulkan devices and resources from another compushady"
```

---

## Task 3: D3D12 adoption

**Files:**
- Modify: `crates/compushady/src/backend/d3d12/mod.rs`, `resource.rs`, `command_list.rs` (if it executes lists), `swapchain.rs` (Present does not touch a queue: no lock)

**Interfaces:**
- Consumes: `QueueLock`, `Queue::new`, `create_logical`, `D3d12Device`, `D3d12Resource::{new_buffer, new_texture}`.
- Produces: `pub(crate) unsafe fn d3d12::adopt(native: &NativeDevice) -> Result<Arc<dyn DeviceImpl>>`; `Queue::with_queue(device: &ID3D12Device, queue: ID3D12CommandQueue, list_type) -> Result<Queue>`; `fn assemble(&self, device: ID3D12Device, queues: [ID3D12CommandQueue; 3], lock: QueueLock, owned: bool) -> Result<Logical>`; `D3d12Resource::adopt(logical, native, info) -> Result<D3d12Resource>`.

- [ ] **Step 1: Run the native tests on D3D12 to see them fail.**
  `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -p compushady --features d3d12,dxc --test native -- --test-threads=1 --no-fail-fast` → the four adopt tests fail with `Unsupported("native device export on the d3d12 backend")`.

- [ ] **Step 2: Split queue and logical creation (behaviour free).** `Queue::new(device, list_type)` becomes `CreateCommandQueue` followed by `Queue::with_queue(device, queue, list_type)` (fence, allocator, list). `create_logical` becomes `D3D12CreateDevice` + feature queries' inputs, then `self.assemble(device, [main, compute, copy], QueueLock::new(), true)`, where `assemble` holds the rest (feature queries, `write_buffer_immediate`, `copy_timestamps`, event, info queue). Add `queue_lock: QueueLock` and `owned: bool` to `Logical`. Run `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -p compushady --features d3d12,dxc -- --test-threads=1 --no-fail-fast`: unchanged.

- [ ] **Step 3: The lock at every queue call.** Wrap `ExecuteCommandLists`, `Signal` and `Wait` on any `ID3D12CommandQueue` (`fn execute`, `fn submit_async`, `fn queue_op`, `fn signal`, and the tiled-resource `UpdateTileMappings`, which is a queue call too) as `{ let _q = self.queue_lock.hold(); unsafe { q.queue.ExecuteCommandLists(&lists) } }`. Add the same source-scan unit test as Task 2 Step 3 to `d3d12/mod.rs`, with the calls `.ExecuteCommandLists(`, `.Signal(`, `.Wait(`, `.UpdateTileMappings(`, filtered to receivers named `queue` (`l.contains("queue.")`), over `mod.rs`, `resource.rs` and `command_list.rs`.

- [ ] **Step 4: Export and adopt the device.**

```rust
    fn export_native(&self) -> Result<crate::NativeDevice> {
        let l = self.logical()?;
        let mut handles = [0u64; 8];
        handles[0] = l.device.as_raw() as u64;
        for (i, q) in l.queues.iter().enumerate().take(3) {
            handles[1 + i] = q.queue.as_raw() as u64;
        }
        Ok(crate::NativeDevice { version: crate::NATIVE_VERSION, backend: crate::NATIVE_BACKEND_D3D12, handles, features: 0, queue_lock: l.queue_lock.native() })
    }
```

```rust
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    unsafe {
        let lock = QueueLock::foreign(native.queue_lock)?;
        let borrow = |h: u64| -> Result<windows::core::IUnknown> {
            let raw = h as *mut std::ffi::c_void;
            windows::core::IUnknown::from_raw_borrowed(&raw).cloned().ok_or_else(|| Error::Value("null native handle".into()))
        };
        // Cloning a borrowed interface AddRefs it: the adopter holds its own references.
        let device: ID3D12Device = borrow(native.handles[0])?.cast().map_err(|e| Error::Backend(e.to_string()))?;
        let queue = |i: usize| -> Result<ID3D12CommandQueue> { borrow(native.handles[i])?.cast().map_err(|e| Error::Backend(e.to_string())) };
        let queues = [queue(1)?, queue(2)?, queue(3)?];
        let luid = device.GetAdapterLuid();
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| Error::Backend(e.to_string()))?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(luid).map_err(|e| Error::Backend(e.to_string()))?;
        let d = D3d12Device::from_adapter(adapter, false, false)?;
        let logical = d.assemble(device, queues, lock, false)?;
        d.logical.set(Ok(Arc::new(logical))).ok();
        Ok(Arc::new(d))
    }
}
```

  `D3d12Device::from_adapter(adapter, debug, breadcrumbs)` is the part of `discover` that fills `info` from an adapter. The adopter never enables DRED or the debug layer (D8). `Logical`'s `Drop` when `!owned` flushes only its own fences and does not touch `_driver_release` teardown that assumes device ownership (the COM references drop by themselves).

- [ ] **Step 5: Export and adopt resources.** `D3d12Resource::export_native`: refuse heap-placed (`!self.heaps.is_empty()`) and tiled ones as Vulkan does; `handles = [self.resource.as_raw() as u64, 0]`, `offset = 0`. `D3d12Resource::adopt(logical, native, info)`: borrow + clone the `ID3D12Resource` (AddRef, D13), read `GetDesc()`; `explicit_states` as `new_texture` computes it from the desc (depth, planar) and `uav` from `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` in `GetDesc().Flags`; `format` and `footprint` as `new_buffer`/`new_texture` (`GetCopyableFootprints` on the same desc). Check that `GetDesc().Width` (buffer) or `Width/Height/MipLevels/DepthOrArraySize` (texture) match `desc`, else `Error::Value("the native resource is not of the given size")`.

- [ ] **Step 6: Run on W with validation.**
  `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=d3d12 cargo test -p compushady --features d3d12,dxc --test native -- --test-threads=1 --no-fail-fast 2>&1 | tee X:/cs-adopt-target/dx-native.log; grep -E "D3D12 ERROR|CORRUPTION" X:/cs-adopt-target/dx-native.log` → 5 passed, no match. Then the full D3D12 suite: `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -p compushady --features d3d12,dxc -- --test-threads=1 --no-fail-fast` → no new failures.

- [ ] **Step 7: Commit.**

```
git add crates/compushady/src/backend/d3d12
git commit -m "Adopt D3D12 devices and resources from another compushady"
```

---

## Task 4: Metal adoption (on M)

**Files:**
- Modify: `crates/compushady/src/backend/metal/mod.rs`, `resource.rs`, `command_list.rs`

**Interfaces:**
- Consumes: `QueueLock`, `Queue::new`, `Gpu`, `MetalDevice::new`, `MetalResource`.
- Produces: `pub(crate) unsafe fn metal::adopt(native: &NativeDevice) -> Result<Arc<dyn DeviceImpl>>`; `Queue::with_queue(device: &ProtocolObject<dyn MTLDevice>, queue: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Queue`; `Gpu.queue_lock: QueueLock`.

- [ ] **Step 1: On M, run the native tests to see them fail.**
  `perl -e 'alarm 1800; exec @ARGV' -- cargo test -p compushady --features metal,dxc,spirv-cross --test native -- --test-threads=1 --no-fail-fast` → the four adopt tests fail with `Unsupported`.

- [ ] **Step 2: Split queue creation (behaviour free).** `Queue::new(device)` becomes `newCommandQueue` + `Queue::with_queue(device, queue)` (event, fence, lock). Add `queue_lock: QueueLock` to `Gpu`, `QueueLock::new()` in the normal path.

- [ ] **Step 3: The lock at every commit.** Wrap each `commit()` (in `command_list.rs` and `mod.rs`, grep `.commit()`) as `{ let _q = gpu.queue_lock.hold(); buffer.commit(); }`. Do not hold it across `waitUntilCompleted` or any wait. Add the source-scan unit test for `.commit()` over `mod.rs`, `command_list.rs`, `swapchain.rs`, `resource.rs`.

- [ ] **Step 4: Export and adopt.** `export_native`: `handles[0] = Retained::as_ptr(&gpu.device) as u64`, `handles[1..4]` the three queues' pointers, `features: 0`. `adopt`: `Retained::retain(handle as *mut ProtocolObject<dyn MTLDevice>)` (retains, D13) for the device and each queue, refusing null with `Error::Value`; `MetalDevice::with_queues(device, queues, lock)` builds `Gpu` like `MetalDevice::new` but with the given queues and `breadcrumbs = false`. Resources: `export_native` refuses `untracked` (heap-placed, D14), returns `[buffer or texture pointer, uv pointer or 0]`; `adopt_buffer`/`adopt_texture` retain them and fill `info` from `desc` after checking `length()` (buffer) or `width()/height()/mipmapLevelCount()` (texture) against `desc`.

- [ ] **Step 5: Run on M with validation.**
  `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 COMPUSHADY_TEST_DEBUG=1 perl -e 'alarm 1800; exec @ARGV' -- cargo test -p compushady --features metal,dxc,spirv-cross --test native -- --test-threads=1 --no-fail-fast` → 5 passed. Then the full Metal suite without validation → no new failures.

- [ ] **Step 6: Commit** (on M, then bring the commit back; or edit on W, commit, and verify on M before the commit is final).

```
git add crates/compushady/src/backend/metal
git commit -m "Adopt Metal devices and resources from another compushady"
```

---

## Task 5: C API and Python export/adopt

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`, `python/compushady/_native.py`, `python/compushady/__init__.py`
- Create: `test/test_native.py`

**Interfaces:**
- Consumes: `Device::{export_native, adopt_native, adopt_buffer, adopt_texture}`, `Resource::export_native`, capi `guard`, `obj`, `out`, `heap_type`, `CompushadyDevice`, `CompushadyResource`, `CompushadyTextureDesc`, the texture desc conversion `compushady_device_create_texture2` uses.
- Produces (C):
  - `int32_t compushady_device_export_native(const CompushadyDevice *device, NativeDevice *native)`
  - `int32_t compushady_device_adopt_native(const NativeDevice *native, CompushadyDevice **device)`
  - `int32_t compushady_resource_export_native(const CompushadyResource *resource, NativeResource *native)`
  - `int32_t compushady_device_adopt_buffer(const CompushadyDevice *device, const NativeResource *native, uint32_t heap_type, uint64_t size, uint32_t stride, uint32_t format, CompushadyResource **resource)`
  - `int32_t compushady_device_adopt_texture(const CompushadyDevice *device, const NativeResource *native, const CompushadyTextureDesc *desc, CompushadyResource **resource)`
- Produces (Python): `compushady.Device` (exported), `Device.export_native() -> bytes`, `Device.adopt(native, owner=None)` (classmethod; `native` is the 104-byte `bytes` or an `int` address of a `NativeDevice`), `Resource.export_native() -> bytes`, `Buffer.adopt(device, native, size, heap_type=HEAP_DEFAULT, stride=0, format=0, owner=None)`, `Texture2D.adopt(device, native, width, height, format, owner=None)`.

- [ ] **Step 1: Write the failing Python tests.** `test/test_native.py`:

```python
import struct
import unittest

import compushady
from compushady import Buffer, Device, Texture2D, HEAP_DEFAULT, HEAP_UPLOAD, HEAP_READBACK
from compushady.formats import R32_UINT, R8G8B8A8_UNORM


def adoptable():
    device = compushady.get_current_device()
    return device.backend != "wgpu"


class NativeAdoptTests(unittest.TestCase):

    def setUp(self):
        if not adoptable():
            self.skipTest("wgpu has no native devices")

    def test_device_round_trip(self):
        native = compushady.get_current_device().export_native()
        self.assertEqual(len(native), 104)
        version, backend = struct.unpack_from("<II", native, 0)
        self.assertEqual(version, 1)
        self.assertIn(backend, (1, 2, 3))
        adopted = Device.adopt(native)
        self.assertEqual(adopted.backend, compushady.get_current_device().backend)
        self.assertEqual(adopted.export_native()[8:80], native[8:80])

    def test_buffer_round_trip(self):
        exporter = compushady.get_current_device()
        adopter = Device.adopt(exporter.export_native(), owner=exporter)
        upload = Buffer(16, HEAP_UPLOAD)
        upload.upload(struct.pack("<4I", 1, 2, 3, 4))
        b = Buffer(16, HEAP_DEFAULT)
        upload.copy_to(b)
        a = Buffer.adopt(adopter, b.export_native(), 16, owner=b)
        readback = Buffer(16, HEAP_READBACK, device=adopter)
        a.copy_to(readback)
        self.assertEqual(struct.unpack("<4I", readback.readback(16)), (1, 2, 3, 4))

    def test_texture_round_trip(self):
        exporter = compushady.get_current_device()
        adopter = Device.adopt(exporter.export_native(), owner=exporter)
        t = Texture2D(4, 4, R8G8B8A8_UNORM)
        a = Texture2D.adopt(adopter, t.export_native(), 4, 4, R8G8B8A8_UNORM, owner=t)
        self.assertEqual((a.width, a.height), (4, 4))

    def test_errors(self):
        native = bytearray(compushady.get_current_device().export_native())
        struct.pack_into("<I", native, 0, 99)
        with self.assertRaises(NotImplementedError) as e:
            Device.adopt(bytes(native))
        self.assertIn("99", str(e.exception))
        with self.assertRaises(ValueError):
            Device.adopt(b"\0" * 10)
        b = Buffer(16, HEAP_DEFAULT)
        bad = bytearray(b.export_native())
        struct.pack_into("<I", bad, 32, 3)
        with self.assertRaises(ValueError):
            Buffer.adopt(compushady.get_current_device(), bytes(bad), 16)


if __name__ == "__main__":
    unittest.main()
```

  Use the real Python method names of the package (`upload`, `copy_to`, `readback`, `backend`; grep `def ` in `python/compushady/__init__.py`) and the real format import path.

- [ ] **Step 2: Run to see them fail.** Build the C API (`cargo build -p compushady-capi --release` and copy `compushady_native.dll` into `python/compushady/lib/` as the repo's Python test instructions do), then `python -m unittest test.test_native -v` → `ImportError: cannot import name 'Device'` or `AttributeError: export_native`.

- [ ] **Step 3: The C functions.** In `crates/compushady-capi/src/lib.rs`, next to `compushady_device_create_buffer`:

```rust
/// Writes `device` as a `NativeDevice` (104 bytes on 64-bit: version, backend, handles[8],
/// features, queue_lock{ctx, lock, unlock}) for another copy of compushady in the process. The
/// device must outlive every device adopted from it. UNSUPPORTED on wgpu.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_export_native(device: *const CompushadyDevice, native: *mut cs::NativeDevice) -> i32 {
    guard(|| {
        let d = unsafe { obj(device) }?;
        let n = d.0.export_native().check()?;
        unsafe { out(native, n) }
    })
}

/// Adopts the device `native` exported by another copy (`compushady_device_export_native`).
/// UNSUPPORTED (naming both versions) when `native->version` is not this copy's.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_native(native: *const cs::NativeDevice, device: *mut *mut CompushadyDevice) -> i32 {
    guard(|| {
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("null native device"))?;
        let d = unsafe { cs::Device::adopt_native(n) }.check()?;
        unsafe { out(device, Box::into_raw(Box::new(CompushadyDevice(d)))) }
    })
}

/// Writes `resource` as a `NativeResource` (40 bytes: version, handles[2], offset, state) for the
/// other copy sharing its device. From now on it rests in COMMON between submissions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_export_native(resource: *const CompushadyResource, native: *mut cs::NativeResource) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource) }?;
        let n = r.0.export_native().check()?;
        unsafe { out(native, n) }
    })
}

/// A buffer exported by the other copy sharing `device`, of the given heap type, size, stride
/// and format (as `compushady_device_create_buffer`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_buffer(device: *const CompushadyDevice, native: *const cs::NativeResource, heap_type_id: u32, size: u64, stride: u32, format: u32, resource: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let d = unsafe { obj(device) }?;
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("null native resource"))?;
        let desc = cs::BufferDesc { size, heap_type: heap_type(heap_type_id, …)?, stride, format: buffer_format(format)?, sparse: false };
        let r = unsafe { d.0.adopt_buffer(n, desc) }.check()?;
        unsafe { out(resource, Box::into_raw(Box::new(CompushadyResource(r)))) }
    })
}

/// A texture exported by the other copy sharing `device`, of `desc` (as
/// `compushady_device_create_texture2`; `sparse` must be 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_texture(device: *const CompushadyDevice, native: *const cs::NativeResource, desc: *const CompushadyTextureDesc, resource: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let d = unsafe { obj(device) }?;
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("null native resource"))?;
        let desc = texture_desc(unsafe { desc.as_ref() }.ok_or_else(|| value_error("null texture desc"))?)?;
        let r = unsafe { d.0.adopt_texture(n, desc) }.check()?;
        unsafe { out(resource, Box::into_raw(Box::new(CompushadyResource(r)))) }
    })
}
```

  Match the helpers exactly as the file has them: `heap_type(v, err)`'s second argument, how `compushady_device_create_buffer` turns `format: u32` into `Option<Format>` (factor that into `buffer_format` if it is inline), how `compushady_device_create_texture2` turns `CompushadyTextureDesc` into `TextureDesc` (factor into `texture_desc`), and how `CompushadyResource` is built there (it may carry more than the `cs::Resource`). `guard`'s closure returns `Result<(), i32>`; `Check::check` maps `cs::Error` to codes and sets the message.

- [ ] **Step 4: Python `_native.py`.** Add ctypes mirrors and signatures:

```python
class _NativeLock(ctypes.Structure):
    _fields_ = [("ctx", ctypes.c_void_p), ("lock", ctypes.c_void_p), ("unlock", ctypes.c_void_p)]


class _NativeDevice(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("backend", ctypes.c_uint32), ("handles", ctypes.c_uint64 * 8), ("features", ctypes.c_uint64), ("queue_lock", _NativeLock)]


class _NativeResource(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("handles", ctypes.c_uint64 * 2), ("offset", ctypes.c_uint64), ("state", ctypes.c_uint32)]


_device_export_native = _sig("compushady_device_export_native", [ctypes.c_void_p, ctypes.POINTER(_NativeDevice)])
_device_adopt_native = _sig("compushady_device_adopt_native", [ctypes.POINTER(_NativeDevice), _out])
_resource_export_native = _sig("compushady_resource_export_native", [ctypes.c_void_p, ctypes.POINTER(_NativeResource)])
_device_adopt_buffer = _sig("compushady_device_adopt_buffer", [ctypes.c_void_p, ctypes.POINTER(_NativeResource), _u32, _u64, _u32, _u32, _out])
_device_adopt_texture = _sig("compushady_device_adopt_texture", [ctypes.c_void_p, ctypes.POINTER(_NativeResource), ctypes.POINTER(_TextureDesc), _out])


def _struct_from(cls, native):
    """`native` as a `cls`: its bytes, or an int address of one."""
    if isinstance(native, int):
        return cls.from_address(native)
    native = bytes(native)
    if len(native) != ctypes.sizeof(cls):
        raise ValueError("a native {0} is {1} bytes, not {2}".format(cls.__name__.strip("_"), ctypes.sizeof(cls), len(native)))
    return cls.from_buffer_copy(native)
```

  In `class Device`:

```python
    def export_native(self):
        native = _NativeDevice()
        _check(_device_export_native(self._handle, ctypes.byref(native)))
        return ctypes.string_at(ctypes.addressof(native), ctypes.sizeof(native))

    @classmethod
    def adopt(cls, native, owner=None):
        handle = _create(_device_adopt_native, ctypes.byref(_struct_from(_NativeDevice, native)))
        device = cls(handle)
        device._owner = owner
        return device

    def adopt_buffer(self, native, size, heap_type, stride, format, owner=None):
        handle = _create(_device_adopt_buffer, self._handle, ctypes.byref(_struct_from(_NativeResource, native)), heap_type, size, stride, format)
        resource = Resource(handle)
        resource._owner = owner
        return resource

    def adopt_texture(self, native, desc, owner=None):
        handle = _create(_device_adopt_texture, self._handle, ctypes.byref(_struct_from(_NativeResource, native)), ctypes.byref(desc))
        resource = Resource(handle)
        resource._owner = owner
        return resource
```

  In `class Resource`: `export_native(self)` as `Device.export_native` with `_NativeResource`. Use the attribute the `_Handle` class really stores the pointer in (grep `self._handle` / `self.handle`) and whatever `_create` expects for the out parameter.

- [ ] **Step 5: Python `__init__.py`.** Export `Device` (`from ._native import Device` alongside `Fence, Queue, QueueKind`). Add:

```python
    @classmethod
    def adopt(cls, device, native, size, heap_type=HEAP_DEFAULT, stride=0, format=0, owner=None):
        """A Buffer exported by another copy of compushady sharing `device` (see Device.adopt).
        `owner` is kept referenced: pass the exporting object so it outlives this one."""
        self = cls.__new__(cls)
        self.device = device
        self.heap = None
        self.size = size
        self.heap_type = heap_type
        self.stride = stride
        self.format = format
        self.handle = device.adopt_buffer(native, size, heap_type, stride, format, owner)
        return self
```

  to `Buffer` (setting exactly the attributes `Buffer.__init__` sets; copy that list), a matching `Texture2D.adopt(cls, device, native, width, height, format, owner=None)` building the `_TextureDesc` the way `Texture2D.__init__` does (dimension 2, depth 1, slices 1, mips 1, sparse 0, mutable 0), and `export_native(self)` returning `self.handle.export_native()` on the shared base class of `Buffer`/`Texture*` (or on each if there is none).

- [ ] **Step 6: Run the Python tests** on W with each backend: `COMPUSHADY_BACKEND=vulkan python -m unittest test.test_native -v` and `COMPUSHADY_BACKEND=d3d12 python -m unittest test.test_native -v` (use the env var the package reads; grep `environ` in `python/compushady/__init__.py`) → 4 passed each. Also `python -m unittest test.test_capi -v` → unchanged. On M: `COMPUSHADY_BACKEND=metal python3 -m unittest test.test_native -v` → 4 passed.

- [ ] **Step 7: Commit.**

```
git add crates/compushady-capi/src/lib.rs python/compushady/_native.py python/compushady/__init__.py test/test_native.py
git commit -m "Export and adopt native devices and resources from C and Python"
```

---

## Task 6: Video encoder in C and Python

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`, `python/compushady/_native.py`, `python/compushady/__init__.py`
- Create: `test/test_video.py`

**Interfaces:**
- Consumes: `Device::create_video_encoder(VideoEncoderDesc) -> Result<VideoEncoder>`, `VideoEncoder::{encode, request_idr, desc}`, `Format::NV12`.
- Produces (C):
  - `#[repr(C)] struct CompushadyVideoEncoderDesc { codec: u32, width: u32, height: u32, fps: u32, bitrate: u64, gop: u32 }` (`codec` 0 = H.264)
  - `int32_t compushady_device_create_video_encoder(const CompushadyDevice *device, const CompushadyVideoEncoderDesc *desc, CompushadyVideoEncoder **encoder)`
  - `int32_t compushady_video_encoder_encode(const CompushadyVideoEncoder *encoder, const CompushadyResource *picture, uint32_t force_idr, uint8_t **data, uintptr_t *size)` (the bytes are freed with the existing byte-buffer free function the C API uses for owned outputs; grep `owned_bytes`/`compushady_free_bytes`, else add `compushady_bytes_free(uint8_t *data, uintptr_t size)`)
  - `void compushady_video_encoder_destroy(CompushadyVideoEncoder *encoder)`
- Produces (Python): `compushady.VideoEncoder(width, height, bitrate=8000000, fps=30, gop=60, device=None)`, `encode(picture, force_idr=False) -> bytes`, `picture() -> Texture2D` (an NV12 `Texture2D` of the encoder's size on its device).

- [ ] **Step 1: Write the failing Python test.** `test/test_video.py`:

```python
import unittest

import compushady
from compushady import VideoEncoder


class VideoEncoderTests(unittest.TestCase):

    def make(self, **kw):
        try:
            return VideoEncoder(64, 64, **kw)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_idr_then_p(self):
        enc = self.make(gop=4)
        picture = enc.picture()
        first = enc.encode(picture)
        # Annex B with an SPS (NAL type 7) in the IDR frame.
        self.assertEqual(first[:4], b"\0\0\0\1")
        self.assertIn(b"\0\0\0\1\x67", first[:64])
        second = enc.encode(picture)
        self.assertGreater(len(second), 0)
        self.assertNotIn(b"\0\0\0\1\x67", second[:64])
        forced = enc.encode(picture, force_idr=True)
        self.assertIn(b"\0\0\0\1\x67", forced[:64])

    def test_bad_picture(self):
        enc = self.make()
        with self.assertRaises(ValueError):
            enc.encode(compushady.Texture2D(64, 64, compushady.formats.R8G8B8A8_UNORM))

    def test_bad_desc(self):
        with self.assertRaises((ValueError, NotImplementedError)):
            VideoEncoder(63, 64)


if __name__ == "__main__":
    unittest.main()
```

  Check the first NAL type the Vulkan encoder emits on an IDR frame (`video.rs` prepends SPS and PPS); if the start code is 3 bytes, adapt the asserts to what the encoder writes.

- [ ] **Step 2: Run to see it fail.** `python -m unittest test.test_video -v` → `ImportError: cannot import name 'VideoEncoder'`.

- [ ] **Step 3: C functions.** `pub struct CompushadyVideoEncoder(cs::VideoEncoder);` and:

```rust
/// An H.264 encoder of NV12 pictures of `desc->width` x `desc->height` (even). UNSUPPORTED where
/// the device has no encoder (Vulkan needs video enabled: COMPUSHADY_VIDEO=1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_video_encoder(device: *const CompushadyDevice, desc: *const CompushadyVideoEncoderDesc, encoder: *mut *mut CompushadyVideoEncoder) -> i32 {
    guard(|| {
        let d = unsafe { obj(device) }?;
        let c = unsafe { desc.as_ref() }.ok_or_else(|| value_error("null video encoder desc"))?;
        if c.codec != 0 {
            return Err(fail(COMPUSHADY_ERROR_VALUE, format!("unknown video codec {}", c.codec)));
        }
        let desc = cs::VideoEncoderDesc { codec: cs::VideoCodec::H264, width: c.width, height: c.height, fps: c.fps, bitrate: c.bitrate, gop: c.gop };
        let e = d.0.create_video_encoder(desc).check()?;
        unsafe { out(encoder, Box::into_raw(Box::new(CompushadyVideoEncoder(e)))) }
    })
}

/// Encodes `picture` (an NV12 texture of the encoder's size): one access unit, Annex B, into
/// `*data`/`*size` (free with compushady_bytes_free). An IDR frame when `force_idr` is nonzero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_encoder_encode(encoder: *const CompushadyVideoEncoder, picture: *const CompushadyResource, force_idr: u32, data: *mut *mut u8, size: *mut usize) -> i32 {
    guard(|| {
        let e = unsafe { obj(encoder) }?;
        let p = unsafe { obj(picture) }?;
        if force_idr != 0 {
            e.0.request_idr();
        }
        let bytes = e.0.encode(&p.0).check()?;
        unsafe { owned_bytes(bytes, data, size) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_encoder_destroy(encoder: *mut CompushadyVideoEncoder) {
    unsafe { free(encoder) }
}
```

  Use the real names of `fail`, the error constant and the owned-bytes helper; if no owned-bytes helper exists, add `owned_bytes` (boxed slice into raw parts) and `compushady_bytes_free` as its pair, documented next to it.

- [ ] **Step 4: Python.** In `_native.py`: `_VideoEncoderDesc` ctypes struct (`codec, width, height, fps` `c_uint32`, `bitrate` `c_uint64`, `gop` `c_uint32`), the three `_sig`s, and `class VideoEncoder(_Handle)` with `_free = _video_encoder_destroy` and `encode(self, resource, force_idr)` returning `ctypes.string_at(data, size)` then freeing. In `__init__.py`:

```python
class VideoEncoder(object):
    """H.264 encoder of NV12 Texture2D pictures (Annex B access units)."""

    def __init__(self, width, height, bitrate=8000000, fps=30, gop=60, device=None):
        self.device = device if device else get_current_device()
        self.width = width
        self.height = height
        self.handle = self.device.create_video_encoder(width, height, fps, bitrate, gop)

    def picture(self):
        """An NV12 Texture2D of this encoder's size, on its device."""
        return Texture2D(self.width, self.height, NV12, device=self.device)

    def encode(self, picture, force_idr=False):
        return self.handle.encode(picture.handle, bool(force_idr))
```

  (`Device.create_video_encoder` in `_native.py` builds the desc and calls `_create`.) Use the real NV12 format constant name from `compushady.formats`.

- [ ] **Step 5: Run.** On W: `COMPUSHADY_VIDEO=1 COMPUSHADY_BACKEND=vulkan python -m unittest test.test_video -v` → 3 passed if the RTX 3070's Vulkan driver exposes H.264 encode, else 2 skipped and `test_bad_desc` passed. `COMPUSHADY_BACKEND=d3d12 python -m unittest test.test_video -v` → skipped/passed per the D3D12 encoder's presence (`Unsupported` → skip). On V: `/root/gpurun.sh env COMPUSHADY_VIDEO=1 python3 -m unittest test.test_video -v`. Record which machines actually encoded in the task report.

- [ ] **Step 6: Commit.**

```
git add crates/compushady-capi/src/lib.rs python/compushady/_native.py python/compushady/__init__.py test/test_video.py
git commit -m "Expose the video encoder in C and Python"
```

---

## Task 7: Two copies of the crate in one process

**Files:**
- Create: `crates/compushady-adopt-test/Cargo.toml`, `crates/compushady-adopt-test/src/lib.rs`
- Modify: `Cargo.toml` (workspace `members` only), `test/test_native.py`

**Interfaces:**
- Consumes: the public Rust API (`Device::discover`, `export_native`, `Resource::export_native`, `create_buffer`, `submit`), the Python `Device.adopt`/`Buffer.adopt`.
- Produces (C, from `compushady_adopt_test`):
  - `int32_t adopt_test_open(uint32_t backend_kind, NativeDevice *native)` (creates the copy's own device; 0 on success, 8 unsupported)
  - `int32_t adopt_test_buffer(uint32_t count, NativeResource *native)` (a Default buffer of `count` u32 holding `i * 7`, written by a GPU copy from an upload buffer, exported)
  - `int32_t adopt_test_check(uint32_t count)` (reads the buffer back in this copy: 0 when every word is `i * 7 + 1`, else the first wrong index + 1)
  - `void adopt_test_close(void)`

- [ ] **Step 1: Write the failing two-copy Python test.** Append to `test/test_native.py`:

```python
def _adopt_test_library():
    import ctypes
    import glob
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    target = os.environ.get("CARGO_TARGET_DIR", os.path.join(here, "..", "target"))
    names = ("compushady_adopt_test.dll", "libcompushady_adopt_test.so", "libcompushady_adopt_test.dylib")
    for build in ("release", "debug"):
        for name in names:
            path = os.path.join(target, build, name)
            if os.path.exists(path):
                return ctypes.CDLL(path)
    return None


class TwoCopiesTests(unittest.TestCase):

    def test_other_copy_buffer(self):
        import ctypes
        lib = _adopt_test_library()
        if lib is None:
            self.skipTest("build it with: cargo build -p compushady-adopt-test")
        if not adoptable():
            self.skipTest("wgpu has no native devices")
        backends = {"vulkan": 1, "d3d12": 2, "metal": 3}
        native = ctypes.create_string_buffer(104)
        code = lib.adopt_test_open(backends[compushady.get_current_device().backend], native)
        if code == 8:
            self.skipTest("the test library has no such backend")
        self.assertEqual(code, 0)
        try:
            device = Device.adopt(native.raw)
            resource = ctypes.create_string_buffer(40)
            self.assertEqual(lib.adopt_test_buffer(64, resource), 0)
            b = Buffer.adopt(device, resource.raw, 256, owner=lib)
            readback = Buffer(256, HEAP_READBACK, device=device)
            b.copy_to(readback)
            words = struct.unpack("<64I", readback.readback(256))
            self.assertEqual(list(words), [i * 7 for i in range(64)])
            # This copy writes, the other copy reads it back on its own device.
            upload = Buffer(256, HEAP_UPLOAD, device=device)
            upload.upload(struct.pack("<64I", *[i * 7 + 1 for i in range(64)]))
            upload.copy_to(b)
            self.assertEqual(lib.adopt_test_check(64), 0)
            del b, readback, upload, device
        finally:
            lib.adopt_test_close()
```

  `device.backend` may be an enum or a string; map it the way the package exposes it.

- [ ] **Step 2: Run to see it skip, then fail.** `python -m unittest test.test_native.TwoCopiesTests -v` → skipped ("build it with …"). After Step 3's empty crate builds, → fails on `adopt_test_open` missing.

- [ ] **Step 3: The test cdylib.** `crates/compushady-adopt-test/Cargo.toml`:

```toml
[package]
name = "compushady-adopt-test"
description = "A second copy of compushady in one process, for the native adoption tests"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
authors.workspace = true
repository.workspace = true
publish = false

[lib]
name = "compushady_adopt_test"
crate-type = ["cdylib"]

[dependencies]
compushady = { workspace = true, features = ["vulkan", "d3d12", "metal"] }
```

  Add `"crates/compushady-adopt-test"` to `members` in the root `Cargo.toml`, not to `default-members` (D17). `src/lib.rs`:

```rust
//! A second copy of compushady, statically linked into its own cdylib: test/test_native.py
//! adopts its device and buffer from `compushady_native`, the first copy.

use std::sync::Mutex;

use compushady::*;

struct Copy {
    device: Device,
    buffer: Option<Buffer>,
}

static COPY: Mutex<Option<Copy>> = Mutex::new(None);

fn kind(backend: u32) -> Option<BackendKind> {
    match backend {
        NATIVE_BACKEND_VULKAN => Some(BackendKind::Vulkan),
        NATIVE_BACKEND_D3D12 => Some(BackendKind::D3D12),
        NATIVE_BACKEND_METAL => Some(BackendKind::Metal),
        _ => None,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn adopt_test_open(backend: u32, native: *mut NativeDevice) -> i32 {
    let Some(device) = kind(backend).and_then(|k| Device::discover(k).ok()).and_then(|d| d.into_iter().next()) else { return 8 };
    let Ok(n) = device.export_native() else { return 8 };
    unsafe { native.write(n) };
    *COPY.lock().unwrap() = Some(Copy { device, buffer: None });
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn adopt_test_buffer(count: u32, native: *mut NativeResource) -> i32 {
    let mut guard = COPY.lock().unwrap();
    let Some(copy) = guard.as_mut() else { return 1 };
    let size = count as u64 * 4;
    let desc = |heap_type| BufferDesc { size, heap_type, stride: 0, format: None, sparse: false };
    let run = || -> Result<NativeResource> {
        let upload = copy.device.create_buffer(desc(HeapType::Upload))?;
        let words: Vec<u8> = (0..count).flat_map(|i| (i * 7).to_le_bytes()).collect();
        upload.write(&words)?;
        let b = copy.device.create_buffer(desc(HeapType::Default))?;
        let mut list = copy.device.create_command_list()?;
        list.copy(&upload, &b)?;
        Device::finish(copy.device.submit(list)?)?;
        let n = b.export_native()?;
        copy.buffer = Some(b);
        Ok(n)
    };
    match run() {
        Ok(n) => {
            unsafe { native.write(n) };
            0
        }
        Err(_) => 2,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn adopt_test_check(count: u32) -> i32 {
    let guard = COPY.lock().unwrap();
    let Some(copy) = guard.as_ref() else { return -1 };
    let Some(b) = copy.buffer.as_ref() else { return -1 };
    let run = || -> Result<Vec<u8>> {
        let readback = copy.device.create_buffer(BufferDesc { size: count as u64 * 4, heap_type: HeapType::Readback, stride: 0, format: None, sparse: false })?;
        let mut list = copy.device.create_command_list()?;
        list.copy(b, &readback)?;
        Device::finish(copy.device.submit(list)?)?;
        readback.read_bytes()
    };
    let Ok(bytes) = run() else { return -2 };
    for i in 0..count {
        let w = u32::from_le_bytes(bytes[i as usize * 4..i as usize * 4 + 4].try_into().unwrap());
        if w != i * 7 + 1 {
            return i as i32 + 1;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn adopt_test_close() {
    *COPY.lock().unwrap() = None;
}
```

  Use the crate's real names for `Resource::write`, the readback read, `CommandList::copy` and `BackendKind` variants (the same ones the Rust tests use). Pick features by target if the workspace's convention is to gate them (`d3d12` is a no-op off Windows and `metal` off Apple through the `cfg`s in `backend/mod.rs`, so listing all three is fine).

- [ ] **Step 4: Run on W.** `cargo build -p compushady-adopt-test` (into the same `CARGO_TARGET_DIR`), rebuild `compushady-capi`, then `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_BACKEND=vulkan python -m unittest test.test_native -v` and `COMPUSHADY_BACKEND=d3d12 python -m unittest test.test_native -v` → `test_other_copy_buffer` passed on both, no validation messages on stderr. On V: `/root/gpurun.sh python3 -m unittest test.test_native -v` (after `cargo build -p compushady-adopt-test -p compushady-capi --release`). On M: `python3 -m unittest test.test_native -v` → passed on Metal.

- [ ] **Step 5: Commit.**

```
git add Cargo.toml Cargo.lock crates/compushady-adopt-test test/test_native.py
git commit -m "Test adoption across two copies of the crate"
```

---

## Spec coverage

| Spec item | Task |
|---|---|
| `NativeDevice`, `NativeLock`, `NativeResource` layout, version, backend ids | 1 (types, ABI size test), 5 (C and Python mirrors) |
| `Device::export_native` / `adopt_native`, version mismatch naming both versions, Unsupported on wgpu | 1 (core, fake), 2–4 (backends), 2 Step 1 (`wgpu_refuses`) |
| `Resource::export_native`, `Device::adopt_buffer` / `adopt_texture` | 1 (core), 2–4 (backends) |
| Serialized submission through `queue_lock` | 1 (`QueueLock`), 2–4 (every queue call, source-scan tests) |
| Resting state: adopter starts in it, both sides return to it after each submission | 1 (`rest`, `CommandList::rest`, recorded replay, fake tests), 2–4 (real round trips with validation) |
| Host fences across kinds of work | 1 (`export_native` waits for its settle), existing `Device::finish` in the tests |
| C API names | 5, 6 |
| Python `Device.adopt`, `Buffer.adopt`, `Texture2D.adopt`, `owner` | 5 |
| Python and C `VideoEncoder` (`encode(picture, force_idr)`, `picture()`) | 6 |
| Tests: per backend exporter/adopter compute and texture, validation silent, error cases, two copies from Python | 2–4 (`tests/native.rs`), 5 (`test_native.py`), 7 (two-copy) |

## Self-review notes

- **Placeholders:** none. Where the plan names a helper it has not read line for line (`words_of`, `bytes`, `heap_type`'s second argument, Python method names), the step says which symbol to grep and that the code wins.
- **Type consistency:** `NativeDevice`/`NativeResource` field order is the same in `native.rs`, the ABI test (offsets 8/72/80 and 8/24/32), the ctypes structs and the Python size checks (104/40 bytes). `QueueLock::{new, foreign, hold, native}` is used with the same signatures in Tasks 1–4. `adopt_buffer` takes `BufferDesc` by value in `Device` and by reference in `DeviceImpl`, as `create_buffer` does.
- **Ordering:** Task 1 makes the backends compile with `Unsupported` stubs, so Tasks 2–4 are independent of each other; Task 5 needs at least one of them; Task 7 needs Task 5.
- **Risk:** Task 2 Step 4 (splitting `create_logical`, ~600 lines) is the largest change. It is behaviour free and gated by the full Vulkan suite before any adopt code lands on top.
