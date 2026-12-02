# Async compute and copy queues

Status: approved by the user 2026-12-02, after the plan review (`docs/superpowers/plans/2026-12-02-async-queues.review.md`) was folded in. This builds on:
- command lists (`2026-11-28-command-lists-design.md`), whose fix-ups run "under the queue lock";
- timestamps and debugging (`2026-11-28-timestamps-debugging-design.md`);
- reusable command lists (`2026-12-02-reusable-command-lists-design.md`), in progress on `reusable-lists`;
- `dispatch_rays_indirect` (`2026-12-02-dispatch-rays-indirect-design.md`), merged;
- the front ends' capabilities query of the int64-atomics plan (its review's ruling I-7): `compushady_device_get_capabilities`, Python `Device.capabilities`, JS `device.capabilities`. Whichever plan runs first adds it.

The review of the plan (`plans/2026-12-02-async-queues.review.md`) is folded in; its rulings say where each finding landed. The open questions are in §10. The rest of the spec follows the recommended answers.

## 1. Problem

Each device has one hardware queue, and everything runs on it in submission order:
- D3D12 creates one DIRECT queue (`backend/d3d12/mod.rs:575`).
- Vulkan takes queue 0 of the first family with graphics and compute (`backend/vulkan/mod.rs:730-743`).
- Metal has one `MTLCommandQueue` (`backend/metal/mod.rs:594`).
- wgpu has one queue, and so does WASM/JS.

So work that could overlap runs back to back:
- **Acceleration-structure builds and refits** of the next frame wait for the current frame's tracing to finish. In a renderer like the STRATA demo, the TLAS rebuild and the mover BLAS refits sit on the critical path of every tick.
- **Uploads and readbacks** (streaming textures and meshes, reading results back) occupy the same queue as rendering. They stall it on the copy engines' latency instead of using them in parallel.
- **Compute that doesn't depend on the current frame** (denoising the previous frame, culling, simulation) can't fill the gaps a ray tracing or raster pass leaves on the GPU.

The gain depends on the workload and the GPU. Task 1's spike measures it before any API work (§9).

## 2. Goal

- **Up to two extra queues per device:** `compute` (compute, ray tracing and acceleration-structure builds) and `copy` (copies only). Both run concurrently with the main queue where the hardware allows.
- **The same automatic synchronisation as today.** The core already tracks every resource's state and inserts barriers. Across queues, it also inserts GPU waits, so programs don't add semaphores themselves (§4.2).
- **Portable:** every backend exposes both queues. Where the hardware or the backend can't run them concurrently (wgpu, WASM/JS, Vulkan without timeline semaphores, devices without a separate family), they alias the main queue: same API, same results, no overlap. Capabilities say which (§3.3). The kind checks of §3.2 are the same on every backend, apart from Vulkan's copy granularity.
- **Front ends:** Rust, C, Python and JS.

Out of scope:
- more than one queue of each kind, and queue priorities;
- video encode and decode queues;
- presenting from anything but the main queue;
- render passes, draws and mesh dispatches on the compute queue (D3D12 COMPUTE lists can't record them);
- sparse binding (`bind_tiles`) on queues other than the main one. Sparse resources can still be used on every queue; the binds are ordered with them (§4.2);
- stamping each resource, pipeline and heap with its own per-queue completion values. Destruction waits for every queue instead (§4.4).

## 3. API

### 3.1 Queues

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueueKind { Main = 0, Compute = 1, Copy = 2 }

impl Device {
    /// The device's queue of this kind. Always available: where it can't run concurrently
    /// with the main queue it aliases it (`Capabilities::async_compute` / `copy_queue`).
    pub fn queue(&self, kind: QueueKind) -> Queue;
    /// A command list for a queue of this kind. `create_command_list()` is
    /// `create_command_list_for(QueueKind::Main)`.
    pub fn create_command_list_for(&self, kind: QueueKind) -> Result<CommandList>;
    /// A reusable list for a queue of this kind (§4.6). `create_reusable_command_list()` is
    /// `create_reusable_command_list_for(QueueKind::Main)`.
    pub fn create_reusable_command_list_for(&self, kind: QueueKind) -> Result<CommandList>;
    /// Submit to the queue of the list's kind (unchanged for main lists).
    pub fn submit(&self, list: CommandList) -> Result<Fence>;
    /// Block until every queue's submitted work is done.
    pub fn wait_idle(&self) -> Result<()>;
}

impl CommandList {
    pub fn kind(&self) -> QueueKind;
}

/// A handle to one of the device's queues. Cheap to clone; it keeps the device alive.
#[derive(Clone)]
pub struct Queue { .. }

impl Queue {
    pub fn kind(&self) -> QueueKind;
    /// Submit a list created for this queue's kind.
    pub fn submit(&self, list: CommandList) -> Result<Fence>;
    pub fn submit_async(&self, list: CommandList) -> GpuFuture;
    /// Submit a recorded list created for this queue's kind (§4.6).
    pub fn submit_recorded(&self, list: &RecordedList) -> Result<Fence>;
    pub fn submit_recorded_async(&self, list: &RecordedList) -> GpuFuture;
    /// Make later submissions on this queue wait on the GPU for `fence`, which may come from
    /// another queue of the same device. Never needed for resources the core tracks (§4.2);
    /// it orders work the core can't see, such as data written through a mapped buffer that
    /// another queue reads.
    pub fn wait(&self, fence: &Fence) -> Result<()>;
    /// Nanoseconds per tick for timestamps written on this queue (§5); 0.0 where lists of
    /// this kind can't write timestamps.
    pub fn timestamp_period_ns(&self) -> f64;
}
```

`Device::submit` and `Device::submit_async` route a list to the queue of its kind. Every existing list is a main list, so existing programs are unchanged. `Queue::submit` is the explicit form and checks the kind. Front ends that submit from the list object (Python, JS) need no new submit call (§8).

`Queue::wait`:
- with a fence of the same physical queue (an aliased queue, or its own), or a fence of already-completed work (`SignaledFence`, `backend/mod.rs:838`): a no-op;
- otherwise the core stores the wait, under the device-state lock, as `(queue, value)` for this queue (§4.1). The next list submission on this queue consumes it with its other waits, under the same lock. Several stored waits on one queue collapse into the highest value. Sparse binds (§4.2) don't consume them;
- with a fence from another device: `Error::Value`.

Storing the wait on every backend (rather than calling `ID3D12CommandQueue::Wait` at once on D3D12) gives one behaviour everywhere: Vulkan has no queue-level wait outside a submit.

### 3.2 What each kind of list can record

| Operation | Main | Compute | Copy |
|---|---|---|---|
| `copy` (buffers, textures, buffer↔texture) | yes | yes¹ | yes¹ ² |
| `dispatch`, `dispatch_indirect` | yes | yes | no |
| `build_blas`, `build_tlas`, `dispatch_rays`, `dispatch_rays_indirect` | yes | yes | no |
| render passes, `draw*`, `dispatch_mesh*`, `clear` (color/depth targets of a `Rasterizer`) | yes | no | no |
| `write_timestamp`, `resolve_timestamps` | yes | yes | if `copy_timestamps` |
| `barrier`, labels, debug groups | yes | yes | yes |

1. A copy whose source or destination is a depth or stencil texture is main only, on every backend. Vulkan forbids depth and stencil aspects in buffer↔image copies on a family without graphics (VUID-vkCmdCopyBufferToImage-commandBuffer-07739 and its image-to-buffer twin), and D3D12's rules for depth copies on COMPUTE and COPY lists are unverified. Refusing everywhere keeps programs portable. Task 1 probes texture↔texture depth copies; if every backend allows them, the spec can relax this.
2. On copy lists, buffer↔texture copies need a buffer offset that is a multiple of 4, on every backend (Vulkan requires it on a family with neither graphics nor compute). On Vulkan, texture copies on the copy queue must also meet the family's `minImageTransferGranularity` (§6.2); that limit is a device property, so it is the one backend-dependent refusal.

There is no clear of buffers or storage textures in the API: `CommandList::clear` takes a `Rasterizer` and clears its targets (`command_list.rs:1161-1174`), so it is main only.

A refused operation returns `Error::Value` before the tracker moves, so the list stays usable, as for every other refusal.

`Queue::submit` of a list of another kind is `Error::Value`. An aliased queue still checks the kind, so a program tested on wgpu fails the same way on D3D12.

### 3.3 Capabilities

```rust
pub struct Capabilities {
    // ...
    /// `QueueKind::Compute` runs concurrently with the main queue.
    pub async_compute: bool,
    /// `QueueKind::Copy` runs concurrently with the main queue.
    pub copy_queue: bool,
    /// Copy lists can write and resolve timestamps.
    pub copy_timestamps: bool,
}
```

`copy_timestamps` is true when copy lists can write timestamps. When the copy queue is aliased, it equals `timestamps`. On D3D12 it is `OPTIONS3.CopyQueueTimestampQueriesSupported`. On Vulkan it is false when the copy queue is on a transfer-only family (§6.2).

The front ends read these through the shared capabilities query (§8).

## 4. Semantics

### 4.1 Order, fences and queue indices

- Each queue runs its own submissions in order. Two queues are ordered only by the waits of §4.2 and `Queue::wait`.
- Queues are indexed by **physical** queue: 0 is main, and each extra queue that exists gets its own index. An aliased kind maps to the index of the queue it shares: main's 0, or, on Vulkan, the compute queue's when copy shares it (§6.2). Stamps, waits and fences all use the physical index. Indexing by kind would mis-retire on every aliased backend: a compute-kind list on an aliased queue signals the main timeline.
- A `Fence` covers its own submission and every earlier submission **on the same physical queue**. Today the fence doc says "every earlier submission on the same device" (`fence.rs:9-10`); that stays true for programs that use only the main queue, and the doc changes to say "queue". A fence from an aliased queue therefore also covers main's earlier work.
- The core reads fences through two new backend calls:
  - `FenceImpl::point() -> Option<(QueueIndex, u64)>`: the queue and value the fence waits for (`None` for `SignaledFence` and for backends without timelines);
  - `DeviceImpl::completed(QueueIndex) -> u64`: the queue's completed value, for "known complete".
- `Device::wait_idle()` is new: it waits for every queue. Programs that used "wait for the last fence" to drain the device switch to it once they use other queues.

### 4.2 Automatic cross-queue waits

The device tracker keeps each resource's current access in `State` (`tracker.rs:169-180`). `State` derives `PartialEq`, which `step` (`merged != prev`, `tracker.rs:278`), `widens` (`before != after`, `:211`) and `collapse` (`:289-292`) use to decide barriers. So the queue information lives **outside** `State`: adding it inside would stop per-subresource states from collapsing and add "changed" barriers on read merges, even with one queue.

**The record.** `DeviceState` keeps, next to its states and with the same whole-or-per-subresource split, one record per (key, sub):
- `write: (queue, value)`: the last write or unknown access;
- `reads: [u64; QUEUES]`: per queue, the highest value that read it since that write;
- `holder: queue`: the queue of the list that left the current `State` (§4.3 uses it for D3D12 states).

`DeviceState` also keeps, per queue, `latest` (the last submitted value) and the waits `Queue::wait` stored (§3.1).

**Waits.** At submit, under the device-state lock, the core compares the list's first uses with the device state, as it does now (`DeviceState::fixups`, `tracker.rs:526`). For a list on queue `q`, each first use waits:
- a read: for `write`;
- a write: for `write` and every non-zero entry of `reads`;
- a read whose backend state differs from the current one (§4.3): like a write. The state change is a write of the state;
- for the `latest` value of **every other queue** when any of these holds:
  - the first use is dirty, forced (`barrier()` on a key the list hadn't used, `tracker.rs:491-511`), or a key the device has never seen while a fresh-dirty flag is set (`tracker.rs:529-534`);
  - the list starts with a full barrier (`leading_full`);
  - the list contains any fenced operation (a heap or bindless pipeline, `command_list.rs:651`, :791 and the others): it reaches resources the tracker can't see;
  - the list is the present list (§4.7), which starts with a full barrier.

A wait on the list's own queue is dropped (queue order covers it), and so is a wait at or below the queue's `completed` value. Several waits on one queue collapse into the highest value. The stored `Queue::wait` values join them.

**Commit.** After the backend submit returns value `v`:
- every (key, sub) the list wrote, or reached through an unknown access, gets `write = (q, v)` and empty `reads`. That covers `written`, `mark_unknown_after` (`command_list.rs:513-515`), `barrier_on` and, when the list has an unknown access, every key the device knows (`tracker.rs:629-632`): such a list waited for every other queue, so `(q, v)` covers what came before it;
- every (key, sub) it only read gets `reads[q] = v`;
- `holder` becomes `q` for every key the list touched;
- `latest[q] = v`.

**Dirt is per queue.** Today `commit(…, submitted_with_full)` cleans every resource's dirt and the fresh-dirty flag (`tracker.rs:558-561`). With several queues, a full barrier on queue `q` orders only `q`'s work:
- it cleans only the dirt whose `write` is on `q`. A later list on another queue is then ordered by its wait for `write`, and a semaphore or fence wait makes the writes visible (§4.3);
- dirt whose `write` is on another queue `a` stays. A later list on `a` would otherwise run after `a`'s unknown access with no barrier on `a`;
- the fresh-dirty flag becomes one flag per queue. A list with an unknown access sets its queue's flag; a leading full barrier on `q` clears `q`'s. A never-seen key is fresh-dirty while any flag is set.

With one queue every rule above reduces to today's behaviour: every wait is dropped, and every dirt is `q`'s.

**Sparse binds.** `bind_tiles_submit` runs outside the device-state lock and outside `submit_with`, then marks the resource dirty (`lib.rs:865-879`, :896-898). It now takes the device-state lock around the backend bind and records a write of the resource at `(main, value)`, from the fence's `point()`. The binds run on the main queue (D3D12 `queue_op`, `d3d12/mod.rs:408-416`; Vulkan signals the main timeline, `vulkan/mod.rs:1289-1316`), so a later use on any queue waits for them. The dirty mark stays, with `write` on main.

**Writes the core doesn't see** (mapped memory, interop) are ordered by `Queue::wait` or by host waits, as today.

### 4.3 Barriers and backend states

- **Within a queue,** prefix barriers work as today.
- **Across queues,** the wait does the cross-queue part. A Vulkan semaphore wait at `ALL_COMMANDS`, a D3D12 fence wait and a Metal shared-event wait each make the other queue's writes available and visible. The receiving list's prefix barriers still change states where the backend needs it (D3D12 below). On Vulkan, the source stages of a fix-up barrier that ran on another queue are dropped: the wait covers them (§6.2).
- **Backend states that depend on the queue.** On D3D12, the native state of a resource depends on the list type that set it (§6.1): a shader read is `ALL_SHADER_RESOURCE` on a DIRECT list and `NON_PIXEL_SHADER_RESOURCE` on a COMPUTE list. So the record's `holder` goes into each fix-up barrier's `before` side (a field of `Barrier`, outside `State`), and the core asks the backend about each first use whose `holder` is another queue:

  ```rust
  /// A first use of `resource` on queue `to` after `before`, left by a list on queue `from`.
  fn cross_queue(&self, resource: &dyn ResourceImpl, sub: Sub, before: Access, from: QueueIndex,
                 after: Access, to: QueueIndex) -> CrossQueue; // Same (default), Differs, Transition
  ```

  - `Same`: the backend's state is the same; read→read across queues is no hazard, so two queues can read the same buffer at once.
  - `Differs`: the backend must change the state. The use waits like a write (§4.2), and the receiving list's prefix barrier changes it.
  - `Transition`: the receiving queue's list type can't name the `before` state. The core first submits a transition list (below).

  Vulkan (images stay in `GENERAL`, `vulkan/command_list.rs:262-263`), Metal, wgpu and the fake backend keep the default. On D3D12, `Differs` and `Transition` arise only for persistent textures (depth, sparse, planar: `d3d12/resource.rs:309-317`, `command_list.rs:571-572`); buffers and simultaneous-access textures decay to COMMON at every `ExecuteCommandLists` boundary (`d3d12/command_list.rs:13-30`).
- **The transition list (D3D12 only).** When a first use answers `Transition`:
  - the core submits, under the same device-state lock, a list on the **main (DIRECT)** queue that moves the subresources to COMMON. COMMON is valid on every list type, and the receiving list's prefix transitions take it from there;
  - the transition list is a tracked main-queue submission: it gets the cross-queue waits of its own uses from §4.2 (a state change waits like a write, so it waits for the last writer and every reader on other queues), and its commit records a write at `(main, v)` with `holder` main;
  - the receiving list's fix-ups are then computed against the new state, so it waits for the transition list's value by the ordinary rule.
  - Only persistent textures need it: their tracked state persists across lists, while colour targets are simultaneous-access and start every list in COMMON.
  - A hidden counter, `Device::transition_list_count()` (`#[doc(hidden)]`), lets the tests check that it ran. It is not part of `barrier_count`, which counts a list's own recorded barriers only (`d3d12/command_list.rs:920-963`).
- **Copy-queue decay.** D3D12 decays every resource accessed on a COPY queue to COMMON when its `ExecuteCommandLists` completes, persistent textures included. A queue whose `QueueImpl::decays_to_common()` is true (D3D12 COPY only) gets, at commit, `State::COMMON` for every key its list touched, as `settle` does for the present list. Otherwise the next main-queue barrier's `StateBefore` would say COPY_SOURCE or COPY_DEST while D3D12 says COMMON.

### 4.4 Resource lifetimes and destruction

Today most objects carry no stamp. Their `Drop` waits for the device's one queue:
- Vulkan: `VulkanResource::drop` calls `logical.wait_idle()` (`vulkan/resource.rs:679-682`), which is `vkQueueWaitIdle` on the main queue (`vulkan/mod.rs:1357-1362`); so do `VulkanAccelerationStructure::drop` (`vulkan/raytracing.rs:486-487`), `VulkanCompute::drop` (`vulkan/compute.rs:1376-1380`) and `VulkanDescriptorHeap::drop` (`vulkan/heap.rs:101-105`). `SetPool::drop` waits for `state.last_use` on the one timeline (`vulkan/compute.rs:341-344`).
- D3D12: `D3d12Compute::drop` (`d3d12/compute.rs:1632-1635`), `D3d12AccelerationStructure::drop` (`d3d12/raytracing.rs:386-389`), `Logical::drop` (`d3d12/mod.rs:539-541`) and `bind_tile` (`d3d12/resource.rs:848`) call `logical.flush()` on the DIRECT queue.

Dropping a pending fence doesn't cancel its work (`fence.rs:29`), so the last `Arc` of a buffer can go while a compute-queue dispatch still uses it. Every `Drop` and `bind_tile` that waits today waits for **every** queue instead: `Logical` gains `wait_idle_all()` (Vulkan) and `flush_all()` (D3D12), which wait for each queue's last signalled value, and replace each of those calls. Stamping each object with per-queue values would avoid the stall, but it is a larger change and out of scope (§2).

The places that do stamp today keep one stamp per physical queue (a `[u64; QUEUES]`, retired when every queue's completed value has passed its entry; an unused queue's 0 never blocks):
- D3D12: `D3d12BindingVersion.last_use`, `TablePage.last_use`, the `pending`/`garbage` lists, `TablePage::take`'s completed-value scan and `free_table`'s `swept` counter (`d3d12/compute.rs:204-207`, :1227-1228);
- Vulkan: the descriptor set pool's `last_use`/`used_until`;
- `DescriptorHeap.track` keeps one fence per queue. It moves under the device-state lock: today `h.track(&fence)` runs after `drop(state)` (`command_list.rs:185-190`), so two threads can store an older fence after a newer one and `quiesce` (`heap.rs:160-166`) misses the newer work.

The per-queue pools: D3D12 `Submission` and its allocators; D3D12 `scratch_pool` and `patch_pool`, which live on `Logical` (`d3d12/mod.rs:212-214`); Vulkan `Inflight` (`vulkan/mod.rs:205-217`) with `pending`, `free`, `lists_pending`, `graveyard` and `sparse_wait` (main only); the Vulkan scratch pool. A pool's chunks are tied to one queue's timeline, so they never need a cross-queue check. `WaitStats` (`fence.rs:107-114`) is kept per queue, so long compute-queue waits don't switch main-queue waits to blocking. Metal's scratch tickets are command buffers checked by status (`metal/mod.rs:301`) and need no change.

### 4.5 Acceleration structures

- **Builds on the compute queue,** then tracing on the main queue, is the main use. It's a write → read hazard on the BLAS/TLAS, so it gets an automatic wait.
- **BLASes read through a TLAS.** A pipeline's uses are its bound resources only (`command_list.rs:411-422`), and `Built::Tlas` keeps the BLASes' `AccelState`, not their tracker keys (`accel.rs:132-135`). So today a trace's read of the BLASes is invisible: a refit after a trace gets no wait across queues, and on Vulkan, within one queue, its barrier takes its source stages from the BLAS's last tracked use (`vulkan/command_list.rs:230-234`), not from the trace. Now every use of a TLAS (a bound TLAS, or the `AccelRead` of a TLAS build or refit) also adds an `AccelRead` use, in the same stages, of each BLAS of the TLAS's last build:
  - the build recorded earlier in this list (`AccelList::built`), else the submitted one (`AccelState::submitted`);
  - `Built::Tlas` gains the BLASes' tracker keys and their `Arc<dyn ResourceImpl>`, so the list can resolve their barriers;
  - a TLAS of thousands of instances adds thousands of uses, so they are deduplicated per list (as `kept` dedupes kept objects);
  - if another submission rebuilt the TLAS between this list's recording and its submit, the fix-ups at submit also add the BLASes of the submitted build, under the lock, next to `AccelList::check_submit` (`accel.rs:241`). A list that then refits one of those new BLASes after tracing through the TLAS is `Error::Value` at submit: its in-list barrier was recorded against the old build.
- **Refit while tracing.** A refit of a BLAS while another queue traces through it is serialized by the waits: the structure being traced is the one being rewritten. Overlap needs two BLAS and TLAS pairs used alternately: frame N traces pair A on the main queue while the compute queue refits pair B and rebuilds its TLAS, and frame N+1 swaps them.
- **TLAS→BLAS references** are recorded "in submission order" under the core lock (`AccelState::submitted`, `accel.rs:158`). With several queues, submission order under the lock still decides which build a TLAS refers to.

### 4.6 Reusable lists

`Device::create_reusable_command_list()` takes no kind (`reusable-lists` `recorded.rs:106`), and D3D12 records into DIRECT allocators (`d3d12/mod.rs:297-299` on that branch). So:
- `Device::create_reusable_command_list_for(kind)` records a list for that kind: D3D12 allocators of the matching type, the matching family's pool on Vulkan. The recorded list keeps its kind.
- `Queue::submit_recorded` and `submit_recorded_async` submit it; `Device::submit_recorded` routes it by its kind, like `Device::submit`.
- D3D12's per-copy bookkeeping (`NativeCopy.last`, `release_after`, `D3d12Recorded::ready`; `reusable-lists` `d3d12/command_list.rs:684-697`) reads the copy's own queue's completed value, not `logical.completed_value()` of the main fence.
- The reusable spec's full-barrier rule ("every native submission after the first begins with a full barrier… submission number taken under the device lock", `2026-12-02-reusable-command-lists-design.md:154`) uses a submission number per queue.
- The D3D12 wait for a busy copy (`wait_for(last)`, `reusable-lists` `d3d12/command_list.rs:690-697`) happens before the device-state lock is taken, retrying if another submission took the copy meanwhile (§4.9).

### 4.7 Presenting

Presenting stays on the main queue. compushady has no swapchain textures: `Swapchain::present` copies a user texture with a list that holds a leading full barrier and `settle` calls (`lib.rs:508-531`, `command_list.rs:1340-1369`). That list waits, by §4.2's `leading_full` rule, for every other queue's latest value, so a presented texture last written on another queue is waited for. Its `finish` records the present as a read of the texture on main.

### 4.8 Errors

- An operation the kind can't record (§3.2): `Error::Value`, before the tracker moves.
- `Queue::submit` of a list of another kind: `Error::Value`, and the list is dropped as on any failed submit.
- `Queue::wait` on a fence from another device: `Error::Value`.
- A list that refits a BLAS of a TLAS rebuilt since recording, after tracing through that TLAS (§4.5): `Error::Value` at submit.
- Device loss on any queue loses the device; every queue's submissions fail with `Error::DeviceLost` afterwards.

### 4.9 Locks

- The device-state lock is held across the backend submit (`command_list.rs:160-185`), so submissions on all queues serialize on the CPU. That is acceptable: a submission is short.
- **Nothing under the device-state lock waits for the GPU.** After §4.4 a destructor's wait is a wait for every queue, and under the lock it would stall every queue's submissions behind a compute-queue refit. So:
  - `PendingBlases::apply` (`d3d12/command_list.rs:985-989`) collects the BLASes it releases, and they are dropped after `drop(state)`;
  - the reusable-list copy wait happens before the lock (§4.6).
- Vulkan's `cmd` mutex guards the one queue today (`vulkan/mod.rs:236-238`, :1241-1242). Each `VkQueue` gets its own mutex. The order is: the device state, then a queue's mutex, then `inflight`. `wait_idle_all` takes the queue mutexes in index order, never under the device-state lock.

## 5. Timestamps

Timestamp periods can differ per queue:
- D3D12 reads the frequency from each queue (`GetTimestampFrequency`).
- Vulkan has one `timestampPeriod`, but each family has its own `timestampValidBits`; a family with 0 can't write them.

`Queue::timestamp_period_ns` returns each queue's period, as an `f64` like `Device::timestamp_period_ns` (`timestamps.rs:43`), and 0.0 where lists of the queue's kind can't write timestamps. `Device::timestamp_period_ns` stays the main queue's. A `Timestamps` set may be written from several queues. Ticks from different queues are comparable only where the backend says so: D3D12 `GetClockCalibration` gives each queue's offset, and the spike checks how far they drift. Comparing them is documented as approximate.

**Slots are tracked like resources.** Today `written` is committed at submit (`command_list.rs:175-180`), and a resolve counts a slot as written once its list was submitted, which on one queue meant ordered before. Across queues, a resolve on main of a slot written by an in-flight compute list would read garbage on D3D12 and a stale value on Vulkan. So each `TimestampQueries` is a tracker key with one subresource per slot: `write_timestamp` is a write of the slot and `resolve_timestamps` a read. §4.2's rules then add the waits, and two writes of a slot on different queues are ordered automatically. Their fix-ups produce waits only: the core drops their barriers. The old idea of refusing a slot written on two queues "without a wait" is dropped: there is nothing to compute it from, and the waits make it unnecessary.

**D3D12 copy timestamps.** Every set is a `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` heap today (`d3d12/mod.rs:812`), which COPY lists can't use. A set creates a second, `D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP` heap the first time a copy list writes it. Each slot records which heap its last write used, with the same record-time view as `written` (committed tags, overlaid by the list's own writes); a resolve reads each slot from that heap, splitting the range by heap. Task 1 checks whether `WriteBufferImmediate`, which the resolve of unwritten slots uses (`d3d12/command_list.rs:1046-1057`), is allowed on COPY lists; if not, a copy list's resolve of unwritten slots is `Error::Value`.

**Vulkan.** It resets each query just before writing it and relies on queue order (`vulkan/command_list.rs:591`); the waits keep that order across queues. `vkCmdResetQueryPool` and `vkCmdCopyQueryPoolResults` (`:591`, :607) are graphics and compute commands only, so on a transfer-only family `copy_timestamps` is false (§6.2).

## 6. Backends

### 6.1 D3D12

- Two more `ID3D12CommandQueue`s, of types COMPUTE and COPY, each with its own `ID3D12Fence`, `Submission` and allocator pool of the matching list type. `copy_timestamps` comes from `D3D12_FEATURE_DATA_D3D12_OPTIONS3.CopyQueueTimestampQueriesSupported`.
- Cross-queue waits are `ID3D12CommandQueue::Wait(other_fence, value)` before `ExecuteCommandLists`.
- **States per list type.** Barriers on a COMPUTE list may name only COMMON, VERTEX_AND_CONSTANT_BUFFER, UNORDERED_ACCESS, NON_PIXEL_SHADER_RESOURCE, INDIRECT_ARGUMENT, COPY_SOURCE, COPY_DEST and RAYTRACING_ACCELERATION_STRUCTURE. Barriers on a COPY list may name only COMMON, COPY_SOURCE and COPY_DEST. Today every shader read maps to `ALL_SHADER_RESOURCE`, plus `VERTEX_AND_CONSTANT_BUFFER` on buffers (`d3d12/command_list.rs:597-618`, module comment :7-12), and `ALL_SHADER_RESOURCE` includes `PIXEL_SHADER_RESOURCE`. In-list barriers apply to buffers too (`translate`, :483-516), and simultaneous-access textures get a prefix transition from COMMON to their read state (`prefix`, :445-457). So the mapping becomes a function of the list type:
  - DIRECT: as today;
  - COMPUTE: shader reads map to `NON_PIXEL_SHADER_RESOURCE`, plus `VERTEX_AND_CONSTANT_BUFFER` on buffers;
  - COPY: only COMMON, COPY_SOURCE and COPY_DEST arise.

  A `before` state from the device is mapped with its `holder`'s list type (§4.3).
- **`cross_queue`** (§4.3) on D3D12, for persistent textures only: `Transition` when the target list type can't name the holder-mapped `before` state (any state but COMMON and COPY_* for COPY; `PIXEL_SHADER_RESOURCE`, `ALL_SHADER_RESOURCE`, RENDER_TARGET, DEPTH_* and INDEX_BUFFER for COMPUTE); `Differs` when both can name it but the mapped states differ (a depth texture sampled on main and then copied on the compute queue); `Same` otherwise.
- `decays_to_common()` is true for the COPY queue (§4.3).
- `async_compute` and `copy_queue` are true on every D3D12 device; the driver decides how much actually overlaps.

### 6.2 Vulkan

- **Families:** the main queue keeps the graphics+compute family. Compute takes a compute-only family if there is one, else a second queue of the main family if it has more than one, else it aliases main. Copy takes, in order: a transfer-only family; another queue of the compute-only family; another queue of the main family; the compute queue itself (copy then maps to compute's physical index, §4.1, and `copy_queue` is still true); else it aliases main. Some drivers expose no transfer-only family by default, and some graphics families have one queue, hence the compute-family fallbacks. Task 1 records the families.
- **Synchronisation:** one timeline semaphore per queue. Cross-queue waits go into each submit's wait list through `VkSubmitInfo` with `TimelineSemaphoreSubmitInfo` (as today, `vulkan/mod.rs:1255-1268`), wait stage `ALL_COMMANDS`, as the interop spec does (`2026-11-28-interop-design.md:181`). synchronization2 is not enabled and stays off. Without timeline semaphores (the binary-fence fallback, `vulkan/mod.rs:1244`), both extra queues alias the main one.
- **Queue mutexes:** one per `VkQueue` (§4.9). The interop lock accessor (`Device::with_vulkan_queue_lock`) stays the main queue's.
- **Sharing:** every resource is `EXCLUSIVE` today (`vulkan/resource.rs:83` and others). With more than one family in use, resources are created `CONCURRENT` across those families, so no ownership transfers are needed. Images already stay in `GENERAL`. Q3 in §10 covers the cost and the alternative.
- **Barrier stages.** Fix-up barriers take their source stages from the device state (`vk_stage_access`, `vulkan/command_list.rs:199-221`; `vk_stages`, :148-175). After a draw or an index read on main those are `VERTEX_SHADER|FRAGMENT_SHADER`, `VERTEX_INPUT` or `DRAW_INDIRECT`, which a compute-only or transfer-only family can't name (VUID-vkCmdPipelineBarrier-srcStageMask-06461 and its dst twin). A transfer-only family supports none of `COMPUTE_SHADER`, `ACCELERATION_STRUCTURE_BUILD` or `DRAW_INDIRECT`. So:
  - source stages that ran on another queue are dropped: the semaphore wait at `ALL_COMMANDS` covers them;
  - source and destination stages are masked to the family's supported stages;
  - a mask that empties becomes `ALL_COMMANDS`.
- **Queries:** on a transfer-only family `copy_timestamps` is false (§5). Host query reset would allow writes there, but `resolve_timestamps` would still be refused; one capability for both is simpler.
- **Copies:** depth and stencil copies are main only (§3.2). On a transfer-only family, buffer↔image `bufferOffset` must be a multiple of 4 (enforced on every backend, §3.2), and texture copies whose regions don't meet `minImageTransferGranularity` are `Error::Value` at record time. Buffer copies have no granularity limit.
- **Ray tracing on the compute family:** needs the family to support compute, which it does by definition. The family must also support the acceleration-structure build commands, which every implementation that exposes compute-only families does.
- **Sparse binds** stay on the main queue and signal its timeline (§4.2).

### 6.3 Metal

- Two more `MTLCommandQueue`s. Apple GPUs run command buffers from different queues concurrently.
- Cross-queue waits use an `MTLSharedEvent` per queue: the signalling command buffer encodes `encodeSignalEvent`, the waiting one `encodeWaitForEvent`. Both are command-buffer calls, valid only with no encoder open. A list may commit two command buffers (`metal/command_list.rs:622-624`): the waits go on the first, before its first encoder, and the signal on the last.
- `MTLSharedEvent` rather than `MTLEvent`: "known complete" (`DeviceImpl::completed`) reads its `signaledValue`.
- The device-wide `MTLFence` (`metal/mod.rs:234`) orders encoders of untracked (heap-placed) resources within one queue. Fences don't work across queues, so each queue gets its own, and the shared events order the rest.
- Tracked resources are hazard-tracked per queue by Metal. Across queues, the core's waits order them.
- `push_recent` assumes command buffers complete in commit order (`metal/mod.rs:280-289`); it keeps one ring per queue.
- `async_compute` and `copy_queue` are true. Copy lists use blit encoders only.

### 6.4 wgpu and WASM/JS

wgpu has one queue. Both extra queues alias it: `async_compute` and `copy_queue` are false, and the kind checks of §3.2 still apply.

## 7. Device-lost reports

Each queue keeps its own order:
- "The earliest list that didn't finish" (`lost.rs:22-25`) is computed per queue. `assemble` picks by the highest group number reached across all lists (`lost.rs:108-121`); with concurrent queues that number can belong to a queue far ahead of the hung one, so `by_number` runs per queue and the report gives one candidate per queue.
- The report names the queue of each list in flight. Group event numbers stay device-wide.
- `MAX_IN_FLIGHT` applies per queue, so a busy copy queue doesn't evict the compute queue's lists.
- The Vulkan AMD marker search (`hung_list`, `vulkan/mod.rs:477`) runs per queue. NV checkpoints are read per queue (`vkGetQueueCheckpointDataNV` is per queue; today only main's, `vulkan/mod.rs:1686-1688`).
- Metal's recent command buffers are per queue (§6.3).

## 8. Front ends

- **Capabilities** come from the shared query (see the header): C `compushady_device_get_capabilities`, Python `Device.capabilities`, JS `device.capabilities`. Today there is none: C has a timestamps flag query (`compushady-capi/src/lib.rs:563`), Python has nothing, and the WASM crate exposes one boolean (`compushady-wasm/src/lib.rs:134`). This spec adds `async_compute`, `copy_queue` and `copy_timestamps` to it.
- **Submitting:** a list knows its kind, and `Device::submit` routes it (§3.1). Python submits with `CommandList.submit()` → `device.submit` (`python/compushady/__init__.py:1408-1414`, :1631-1634) and JS with `CommandList.submit()` (`js/compushady.d.ts:395`), so they keep working for every kind; only list creation gains a kind.
- **C:**
  - `CompushadyQueueKind`: `COMPUSHADY_QUEUE_MAIN = 0`, `COMPUSHADY_QUEUE_COMPUTE = 1`, `COMPUSHADY_QUEUE_COPY = 2`;
  - a `CompushadyQueue` handle: `compushady_device_get_queue(device, kind, &queue)`, `compushady_queue_free`, `compushady_queue_kind`, `compushady_queue_submit`, `compushady_queue_submit_recorded`, `compushady_queue_wait`, `compushady_queue_timestamp_period_ns` (0.0 where the queue can't write timestamps);
  - `compushady_device_create_command_list_for(device, kind, &list)`, `compushady_device_create_reusable_command_list_for`, `compushady_device_wait_idle`;
  - `compushady_device_submit` routes by kind. The one-shot `*_submit` helpers (`compushady_compute_dispatch_submit` and the others) record main lists and return main-queue fences.
- **Python:** `QueueKind` (`MAIN`, `COMPUTE`, `COPY`), `CommandList(device, kind=QueueKind.MAIN)`, the reusable-list constructor with the same `kind=`, `Device.queue(kind)` returning a `Queue` with `submit(list)`, `submit_async(list)`, `wait(fence)`, `kind` and `timestamp_period_ns`, `Device.wait_idle()`, and the capabilities.
- **JS:** `device.createCommandList(kind?)`, the reusable-list creation with the same optional kind, `device.queue(kind)`, `queue.submit(list)`, `queue.wait(fence)`, `device.waitIdle()`, the capabilities. Both queues alias on WebGPU.

## 9. Testing

- **Task 1 spike (before the API):** with hand-written native code, on Windows (D3D12 and Vulkan, RTX 3070), Linux (Vulkan, RX 6650 XT) and the Mac (Metal):
  - every queue family's flags, queue count, supported pipeline stages, `timestampValidBits` and `minImageTransferGranularity`;
  - the overlap of a TLAS rebuild during a ray dispatch, a 256 MB upload during a compute dispatch, and two compute dispatches. If nothing overlaps on a backend, its capability is false there;
  - the `CONCURRENT` cost (Q3);
  - D3D12 depth texture copies and `WriteBufferImmediate` on COMPUTE and COPY lists, and buffers promoted to different read states on two queues at once, with the debug layer and GPU-based validation;
  - Metal shared events across queues.
- **Fake backend** (it records the waits each submit gets, can give a device one, two or three physical queues, and can answer `cross_queue` per test):
  - kind checks: every refused operation of §3.2 on compute and copy lists, including depth and stencil copies and unaligned buffer offsets on copy lists;
  - `Queue::submit` of a list of another kind is refused; `Device::submit` routes by kind;
  - write→read and read→write across queues get a wait; read→read doesn't, unless `cross_queue` answers `Differs`;
  - two readers on two queues, then a writer on a third, waits for both;
  - a heap or bindless pipeline on the compute queue, then a main-queue use of a resource it could reach, waits;
  - a leading full barrier on the compute queue doesn't clean dirt left by the main queue: the next main list still gets its full barrier;
  - `barrier()` on a key, then a use on another queue, waits;
  - the present list after a compute-queue write waits for it;
  - a sparse bind, then a compute-queue use, waits for the bind's main value;
  - a TLAS trace on main, then a refit of one of its BLASes on the compute queue, waits for the trace;
  - a resolve on main of a slot written on the compute queue waits;
  - several waits on one queue collapse; a hazard already known complete gets none; with no extra queues no waits are given; a stored `Queue::wait` is consumed by the next submission on that queue only;
  - the stamps and the per-queue fences: a main fence doesn't report a later compute submission done; `wait_idle` waits for every queue;
  - the lost report names each list's queue and picks one candidate per queue.
- **On every backend** (aliased where the capability is false; overlap is never asserted):
  - a buffer written on the compute queue and read on the main queue, and the reverse: 200 iterations submitted back to back with no host wait between them, the writer slow (about 1 ms, writing its value last), every iteration checked;
  - an upload on the copy queue read by a dispatch on the main queue;
  - ping-pong refits: two BLAS and TLAS pairs, one refit on the compute queue while the main queue traces the other, swapped each frame; the hit positions are checked every frame;
  - a trace then a refit of the same BLAS in one list (Vulkan, under synchronization validation);
  - a buffer read by a draw on main, then written on the compute queue (Vulkan stage masks);
  - a dispatch writes a buffer on the compute queue, the fence and the buffer are dropped at once, then main-queue work runs: no device loss, no validation errors;
  - a resolve on main of timestamps written on the compute and copy queues;
  - `wait_idle` leaves every fence done. Whether one queue's fence implies another's is tested on the fake backend only: on aliased queues it does, and on real ones seeing it would need a race;
  - D3D12 transition lists: `depth_to_compute` (a depth texture rendered on main, sampled on the compute queue) and `planar_upload_on_copy` (a planar texture sampled on main, then uploaded on the copy queue), checking values and `transition_list_count`;
  - a recorded compute list alternated between submissions while main reads its output.
- **Validation:** the new tests run with `COMPUSHADY_TEST_DEBUG=1` on D3D12, Windows Vulkan and Linux Vulkan (no VUID or SYNC-HAZARD lines, no D3D12 errors), and with the Metal debug layer.
- **The aliased path:** the same tests on wgpu and in the JS suite, where they pass without overlap.

## 10. Open questions (with the recommended answers this spec follows)

- **Q1. Automatic cross-queue waits, or explicit only?** Recommended: automatic (§4.2). The core already knows every hazard. Explicit waits would make programs that are correct today on one queue racy on two, and every other part of compushady synchronises automatically. `Queue::wait` stays for what the core can't see. The tracker keeps per-queue read values outside `State`, and dirty, forced, fresh-dirty, full-barrier, fenced and present uses wait for every other queue.
- **Q2. Alias the extra queues where they can't overlap, or return `None`?** Recommended: alias. Programs written for async compute then run everywhere without a second path, and the capabilities say whether they overlap. Stamps, waits and fences use the physical queue index, with aliased kinds mapped to the queue they share (§4.1).
- **Q3. Vulkan: `CONCURRENT` sharing, or queue-family ownership transfers?** Recommended: `CONCURRENT`, only when a second family is in use. Ownership transfers need a release barrier on the old queue and an acquire on the new one, which doubles the cross-queue work and needs the old queue to know where the resource goes next. The cost of `CONCURRENT` is that some drivers turn off image compression for such images. The spike measures it on the RX 6650 XT and the RTX 3070; if it costs more than 5% on either, Q3 is reopened, and transfers can come later for textures only. `CONCURRENT` doesn't remove the non-graphics family rules of §6.2.
- **Q4. Can a D3D12 texture in a state another queue type can't name go to that queue?** Yes, through §4.3's transition list. It always runs on the DIRECT queue, waits itself for the last users' queues, moves the subresources to COMMON, and the target list waits for it. It applies to persistent textures (depth, sparse, planar) only. The states COMPUTE can't name include every shader read as mapped on DIRECT, not only RENDER_TARGET and DEPTH_WRITE. The alternative, refusing with `Error::Value`, would make the API depend on the backend's state model.
- **Q5. One `Timestamps` set across queues?** Recommended: yes, with ticks documented as approximate across queues (§5). It needs slots tracked like resources and, on D3D12, two heaps (TIMESTAMP and COPY_QUEUE_TIMESTAMP). Separate sets per queue would complicate every profiler for little gain.
- **Q6. What does `Device::submit` do with a compute or copy list?** It routes the list to the queue of its kind. Main lists stay on the main queue, so existing programs are unchanged, and the Python and JS `CommandList.submit()` work for every kind. `Error::Value` would force a second submit path on every front end.
- **Q7. Destruction with several queues: wait for every queue, or stamp each object?** Wait for every queue (§4.4). It is the smallest change that is correct; per-object stamps can come later.
- **Q8. Depth and stencil copies on compute and copy lists?** Main only, on every backend (§3.2), so the kind checks stay portable. Task 1 may relax it for texture↔texture copies.

## 11. Compatibility and scope

- No existing call changes behaviour. The `Fence` doc changes from "device" to "queue" (§4.1), which only matters to programs using the new queues. `Device::submit` routes by kind, which only matters for lists created for another kind.
- Source breaks: the three `Capabilities` fields in the D3D12, Vulkan and Metal literals; the new `DeviceLostReport` field (the queue of each list) in struct literals. The C report struct gains the queue too, which changes its ABI.
- Destructors that waited for the main queue now wait for every queue (§4.4); with only the main queue in use they wait for the same work.
- This is a big change inside the backends: every stamp, pool and retire list becomes per queue (§4.4). The plan sequences it so that the per-queue bookkeeping lands first, with one queue, and passes the existing gates unchanged before any second queue exists.
- The interop spec (`2026-11-28-interop-design.md`) shares the main queue with external code and says compushady doesn't create devices with extra queues (:231). That line changes: an external device (`from_raw_vulkan`) gets only the main queue, and both extra queues alias it. On devices compushady creates, `compushady_fence_raw` returns the semaphore or fence of the fence's own queue with its value, and `submit_with`'s external waits and signals (`interop-design.md:173`) apply to the submission on the queue of the list's kind.
