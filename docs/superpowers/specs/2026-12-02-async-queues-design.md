# Async compute and copy queues

Status: approved by the user 2026-12-02, after the plan review (`docs/superpowers/plans/2026-12-02-async-queues.review.md`) was folded in. This builds on:
- command lists (`2026-11-28-command-lists-design.md`), whose fix-ups run "under the queue lock";
- timestamps and debugging (`2026-11-28-timestamps-debugging-design.md`);
- reusable command lists (`2026-12-02-reusable-command-lists-design.md`), in progress on `reusable-lists`;
- `dispatch_rays_indirect` (`2026-12-02-dispatch-rays-indirect-design.md`), merged;
- the front ends' capabilities query of the int64-atomics plan (its review's ruling I-7): `compushady_device_get_capabilities`, Python `Device.capabilities`, JS `device.capabilities`. Whichever plan runs first adds it.

The review of the plan (`plans/2026-12-02-async-queues.review.md`) is folded in; its rulings say where each finding landed. The open questions are in §10. The rest of the spec follows the recommended answers.

Task 1's spike findings (`.superpowers/sdd/2026-12-02-async-queues/task-1-report.md`, "the report" below) are folded in as of 2026-12-03. §12 lists each amendment and where it landed. For D3D12 cross-queue read→read the controller took the report's option (b) (§6.1).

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

The gain depends on the workload and the GPU. Task 1 measured it with native code (the report's §2; speedup = the two workloads alone over both together, wall clock, median):
- **Every backend overlaps.** The two queues' GPU intervals intersect almost entirely on every backend and workload: 0.94–1.00 on D3D12, 0.995–1.00 on Vulkan, 1.00 on Metal.
- **Uploads on a DMA engine are the big win on discrete GPUs.** A 256 MB upload on the copy queue hides a 10 ms ray-query dispatch on the RTX 3070: 1.95x on D3D12 (COPY queue), 2.15x on Vulkan (transfer-only family). The same upload on the compute queue gains 1.02x and 1.25x. On the RX 6650 XT the upload is PCIe-bound (39 ms) and the dispatch hides inside it on either queue (1.28x, the ceiling). On the M2 Pro (unified memory) a blit is GPU work and gains nothing (1.02x).
- **Async compute against a saturating dispatch gains 1.0–1.15x.** A TLAS rebuild of 10,000 instances (0.2–0.8 ms alone) is time-sliced against a 10 ms dispatch: its GPU interval stretches to the dispatch's length on every backend (D3D12 0.28 → 11.8 ms, Metal 0.83 → 10.2 ms). It does not finish early; on D3D12 the median was 0.94x, within the RTX 3070's ±10% clock noise. Two 5 ms dispatches, one per queue: 1.05–1.08x.

So the STRATA pattern (§4.5) gains from removing serialization, not from extra throughput, and the docs don't promise that a compute-queue rebuild completes before a long main-queue dispatch.

## 2. Goal

- **Up to two extra queues per device:** `compute` (compute, ray tracing and acceleration-structure builds) and `copy` (copies only). Both run concurrently with the main queue where the hardware allows.
- **The same automatic synchronisation as today.** The core already tracks every resource's state and inserts barriers. Across queues, it also inserts GPU waits, so programs don't add semaphores themselves (§4.2).
- **Portable:** every backend exposes both queues. Where the hardware or the backend can't run them concurrently (wgpu, WASM/JS, Vulkan without timeline semaphores, devices without a separate family), they alias the main queue: same API, same results, no overlap. Capabilities say which (§3.3). The kind checks of §3.2 are the same on every backend: the Vulkan copy queue only uses families with a (1,1,1) transfer granularity (§6.2). The one device-dependent refusal is a D3D12 feature bit that the tested driver sets (§3.2 note 3).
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
| `write_timestamp`, `resolve_timestamps` | yes | yes³ ⁴ | if `copy_timestamps`³ ⁴ |
| `barrier`, labels, debug groups | yes | yes | yes |

1. A copy whose source or destination is a depth or stencil texture is main only, on every backend. Task 1 probed it (the report's §5a and §7):
   - D3D12 allows depth and stencil copies on COMPUTE lists, and on COPY lists with the texture left in COMMON (data correct, no debug-layer messages).
   - Vulkan forbids depth and stencil aspects in buffer→image copies on a family without graphics (VUID-vkCmdCopyBufferToImage-commandBuffer-07739, reported on the RTX 3070's compute and transfer families).
   - On the RTX 3070's compute family, stencil copies lost the device: buffer→image after the VUID, and image→buffer with no VUID at all, returning wrong data (4079 of 4096 bytes) before the loss.

   So the condition for relaxing it (every backend allows it) fails, and refusing everywhere keeps programs portable.
2. On copy lists, buffer↔texture copies need a buffer offset that is a multiple of 4, on every backend (Vulkan requires it on a family with neither graphics nor compute). Texture copies have no granularity refusal: the Vulkan copy queue only uses a family whose `minImageTransferGranularity` is (1,1,1) (§6.2).
3. On D3D12, a resolve that includes unwritten slots uses `WriteBufferImmediate` (§5). On a compute or copy list it is `Error::Value` only on a device whose `OPTIONS3.WriteBufferImmediateSupportFlags` lacks that list type's bit. The RTX 3070 reports every bit (0x7f).
4. A resolve may not include a slot last written by the other kind of list: copy lists resolve only slots copy lists wrote last, main and compute lists only slots main or compute lists wrote last. Unwritten slots are allowed anywhere. On every backend, from the record-time tags of §5 (user ruling, 2026-12-03, §12): D3D12 resolves a COPY_QUEUE_TIMESTAMP heap on COPY lists only and a TIMESTAMP heap never on them.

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

`copy_timestamps` is true when copy lists can write timestamps. When the copy queue is aliased, it equals `timestamps`. On D3D12 it is `OPTIONS3.CopyQueueTimestampQueriesSupported` (true on the RTX 3070). On Vulkan it is false when the copy queue is on a transfer-only family (§6.2), even where that family has 64 timestampValidBits, as on NVIDIA's: the query reset and copy are refused there.

Task 1 found overlap on every backend (§1), so no capability is turned off: `async_compute` and `copy_queue` are true on D3D12, on Vulkan when the queue has its own physical queue (§6.2), and on Metal.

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

**Waits.** At submit, under the device-state lock, the core compares the list's first uses with the device state, as it does now (`DeviceState::fixups`, `tracker.rs:526`). The cross-queue waits look at every key the list uses, not only its first use: a list that first reads a key and later writes it in the same list counts as writing it. Otherwise that later write races another queue's in-flight read on every backend (write after read). For a list on queue `q`, each key it uses waits:
- a key it only reads: for `write`;
- a key it writes anywhere in the list: for `write` and every non-zero entry of `reads`;
- a read for which the backend answers `Differs` (§4.3): like a write. A state change is a write of the state, and on D3D12 an explicit transition must not overlap another queue's read of a decaying resource (§6.1);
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
- **Backend states that depend on the queue.** On D3D12, the native state of a resource depends on the list type that set it (§6.1): a shader read is `ALL_SHADER_RESOURCE` on a DIRECT list and `NON_PIXEL_SHADER_RESOURCE` on a COMPUTE list. So the record's `holder` goes into each fix-up barrier's `before` side (a field of `Barrier`, outside `State`). The core asks the backend about each read first use whose `holder` is another queue, **or** that another queue has read since the last write at a value above that queue's `completed` (a non-zero entry of `reads`). The second case matters on D3D12: a read on another queue may still be in flight although this queue left the current `State` (the report's §5c):

  ```rust
  /// A first use of `resource` on queue `to` after `before`, left by a list on queue `from`,
  /// by the receiving `list` (it says which explicit transitions the list records).
  fn cross_queue(&self, list: &dyn CommandListImpl, resource: &dyn ResourceImpl, sub: Sub,
                 before: Access, from: QueueIndex, after: Access, to: QueueIndex) -> CrossQueue;
  // Same (default), Differs, Transition
  ```

  - `Same`: no wait is needed beyond §4.2's; read→read across queues is no hazard, so two queues can read the same buffer at once.
  - `Differs`: the use waits like a write (§4.2): for the last write and every reader on other queues. Either the backend must change the state, and the receiving list's prefix barrier changes it, or the receiving list's own explicit transitions must not overlap another queue's reads (D3D12 decaying resources, §6.1).
  - `Transition`: the receiving queue's list type can't name the `before` state, or (D3D12 COPY) must find the resource in COMMON. The core first submits a transition list (below).

  Vulkan (images stay in `GENERAL`, `vulkan/command_list.rs:262-263`), Metal, wgpu and the fake backend keep the default. On D3D12:
  - persistent textures (depth, sparse, planar: `d3d12/resource.rs:309-317`, `command_list.rs:571-572`) answer by their mapped states (§6.1);
  - buffers and simultaneous-access textures decay to COMMON at every `ExecuteCommandLists` boundary (`d3d12/command_list.rs:13-30`), so their state never needs changing across queues. They still answer `Differs` when the receiving list records an explicit transition of the resource: two queues reading it at once are clean only while at most one of the two lists holds an explicit transition of it, and both holding one is D3D12 ERROR 1047 (the report's §5c, cases P1–P7). §6.1 keeps compute and copy lists free of such transitions on first use, so most cross-queue reads stay `Same`.
- **The transition list (D3D12 only).** When a first use answers `Transition`:
  - the core submits, under the same device-state lock, a list on the **main (DIRECT)** queue that moves the subresources to COMMON. COMMON is valid on every list type. On a compute list the receiving list's prefix transitions take it from there. On a copy list COMMON is final: a copy list records no transitions of persistent textures (§6.1), which must stay in COMMON there (D3D12 ERROR 1334, the report's §5a);
  - the transition list is a tracked main-queue submission: it gets the cross-queue waits of its own uses from §4.2 (a state change waits like a write, so it waits for the last writer and every reader on other queues), and its commit records a write at `(main, v)` with `holder` main;
  - the receiving list's fix-ups are then computed against the new state, so it waits for the transition list's value by the ordinary rule.
  - Only persistent textures need it: their tracked state persists across lists, while colour targets are simultaneous-access and start every list in COMMON.
  - A hidden counter, `Device::transition_list_count()` (`#[doc(hidden)]`), lets the tests check that it ran. It is not part of `barrier_count`, which counts a list's own recorded barriers only (`d3d12/command_list.rs:920-963`).
- **Copy-queue decay.** D3D12 decays every resource accessed on a COPY queue to COMMON when its `ExecuteCommandLists` completes, persistent textures included. A queue whose `QueueImpl::decays_to_common()` is true (D3D12 COPY only) gets, at commit, `State::COMMON` for every key its list touched, as `settle` does for the present list. Otherwise the next main-queue barrier's `StateBefore` would say COPY_SOURCE or COPY_DEST while D3D12 says COMMON. Persistent textures are in COMMON throughout a copy list anyway (§6.1); the hook makes the device state say so.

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

`Queue::timestamp_period_ns` returns each queue's period, as an `f64` like `Device::timestamp_period_ns` (`timestamps.rs:43`), and 0.0 where lists of the queue's kind can't write timestamps. `Device::timestamp_period_ns` stays the main queue's. A `Timestamps` set may be written from several queues. Ticks from different queues are comparable only where the backend says so. Task 1 measured it (the report's §4):
- D3D12: all three queues of the RTX 3070 tick at 1 GHz. `GetClockCalibration`, sampled 100 times over 9.93 s, gives each queue's offset; the queue-to-queue difference has a median of 0.0 µs (COMPUTE−DIRECT) and −0.25 µs (COPY−DIRECT), a range of [−1.5, +1.25] µs, and a net drift of at most 1.75 µs over 10 s. Each queue drifts against QPC alike (−35.4 to −35.6 ppm).
- Vulkan: a timestamp written on each queue fell between calibrated device-domain readings with the same lags on every queue, on all three machines: the queues share one device clock. `VK_EXT_calibrated_timestamps` is present on all three.
- Metal: `GPUStartTime`/`GPUEndTime` are host-time seconds shared by every queue.

So ticks are comparable to within a couple of µs on D3D12 and exactly on Vulkan and Metal. Comparing them is still documented as approximate, since only these devices were measured.

**Slots are tracked like resources.** Today `written` is committed at submit (`command_list.rs:175-180`), and a resolve counts a slot as written once its list was submitted, which on one queue meant ordered before. Across queues, a resolve on main of a slot written by an in-flight compute list would read garbage on D3D12 and a stale value on Vulkan. So each `TimestampQueries` is a tracker key with one subresource per slot: `write_timestamp` is a write of the slot and `resolve_timestamps` a read. §4.2's rules then add the waits, and two writes of a slot on different queues are ordered automatically. Their fix-ups produce waits only: the core drops their barriers. The old idea of refusing a slot written on two queues "without a wait" is dropped: there is nothing to compute it from, and the waits make it unnecessary.

**D3D12 copy timestamps.** Every set is a `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` heap today (`d3d12/mod.rs:812`), which COPY lists can't use. A set creates a second, `D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP` heap the first time a copy list writes it. Each slot records which heap its last write used, with the same record-time view as `written` (committed tags, overlaid by the list's own writes); a resolve reads each slot from that heap, splitting the range by heap. Task 1 found `WriteBufferImmediate`, which the resolve of unwritten slots uses (`d3d12/command_list.rs:1045-1057`), allowed on COMPUTE and COPY lists: `OPTIONS3.WriteBufferImmediateSupportFlags` is 0x7f on the RTX 3070, and 16 words were written correctly with no messages under GPU-based validation, the destination in COMMON (implicit promotion) or COPY_DEST (the report's §5b). So a resolve of unwritten slots is allowed on every list type. The device reads the flags at creation, and the resolve is `Error::Value` only on a list type whose bit is missing (§3.2 note 3). On a copy list the destination stays in COMMON and is promoted implicitly (§6.1). The resolve's comment "the destination is in COPY_DEST, as the tracker left it" (`:1052`) then holds on direct and compute lists only. Task 1 used a COPY_QUEUE_TIMESTAMP heap on the COPY queue for its timings but didn't check which list types may resolve it. Task 7 did: the debug layer refuses a resolve of either heap on the other heap's list types (ERROR 733, §12). So **a resolve takes only slots written last by its own kind of list**, copy for copy lists, main or compute for the others, plus unwritten ones; anything else is `Error::Value` before the tracker moves, on every backend (§3.2 note 4). Copy-queue timings are resolved on the copy queue. The tags that pick the D3D12 heap are core state, so the rule costs nothing elsewhere.

**Vulkan.** It resets each query just before writing it and relies on queue order (`vulkan/command_list.rs:591`); the waits keep that order across queues. `vkCmdResetQueryPool` and `vkCmdCopyQueryPoolResults` (`:591`, :607) are graphics and compute commands only, so on a transfer-only family `copy_timestamps` is false (§6.2).

## 6. Backends

### 6.1 D3D12

- Two more `ID3D12CommandQueue`s, of types COMPUTE and COPY, each with its own `ID3D12Fence`, `Submission` and allocator pool of the matching list type. `copy_timestamps` comes from `D3D12_FEATURE_DATA_D3D12_OPTIONS3.CopyQueueTimestampQueriesSupported`.
- Cross-queue waits are `ID3D12CommandQueue::Wait(other_fence, value)` before `ExecuteCommandLists`.
- **States per list type.** Barriers on a COMPUTE list may name only COMMON, VERTEX_AND_CONSTANT_BUFFER, UNORDERED_ACCESS, NON_PIXEL_SHADER_RESOURCE, INDIRECT_ARGUMENT, COPY_SOURCE, COPY_DEST and RAYTRACING_ACCELERATION_STRUCTURE. Barriers on a COPY list may name only COMMON, COPY_SOURCE and COPY_DEST. Today every shader read maps to `ALL_SHADER_RESOURCE`, plus `VERTEX_AND_CONSTANT_BUFFER` on buffers (`d3d12/command_list.rs:597-618`, module comment :7-12), and `ALL_SHADER_RESOURCE` includes `PIXEL_SHADER_RESOURCE`. In-list barriers apply to buffers too (`translate`, :483-516), and simultaneous-access textures get a prefix transition from COMMON to their read state (`prefix`, :445-457). Task 1 confirmed the lists: a COMPUTE list naming `ALL_SHADER_RESOURCE|VERTEX_AND_CONSTANT_BUFFER` or `PIXEL_SHADER_RESOURCE` fails `Close` with E_INVALIDARG (ERROR 537), and so does a COPY list naming `NON_PIXEL_SHADER_RESOURCE|VERTEX_AND_CONSTANT_BUFFER` (the report's §5c). So the mapping and the transitions recorded become a function of the list type:
  - **DIRECT:** as today.
  - **COMPUTE:** shader reads map to `NON_PIXEL_SHADER_RESOURCE`, plus `VERTEX_AND_CONSTANT_BUFFER` on buffers. Decaying resources (buffers and simultaneous-access textures) get no explicit transition for their first use, in any segment: `prefix` (`:435-462`) records no COMMON→state transition for them on a COMPUTE list, and implicit promotion from COMMON takes them to the state of their first use (simultaneous-access textures promote to any state, like buffers). Two exceptions keep their transitions: a copy within one buffer (`pinned`, `:271-278`) and the in-list state changes `translate` records after the first use (`:483-516`). Both make `cross_queue` answer `Differs` (below). The accepted deviation of `prefix`'s comment (`:426-434`: the `before` of the first in-list barrier is the mapped state, not exactly the promoted one) then covers simultaneous-access textures on COMPUTE lists too. With the COMPUTE mapping the two agree for every use but an unreached one (left in COMMON); Task 4 checks it under GPU-based validation.
  - **COPY** (ruled after Task 4 Step 1b, §12): COPY lists record **no transitions of persistent textures and no first-use transitions**. Persistent textures stay in COMMON throughout: a COMMON→COPY_SOURCE or COPY_DEST transition of a non-simultaneous-access texture on a COPY list is accepted by the barrier but reported as ERROR 1334 at the copy, with and without GPU-based validation, for depth and colour textures alike (the report's §5a). Buffers and simultaneous-access textures: copy accesses map to COPY_SOURCE and COPY_DEST, `prefix` records nothing for them (their first use is promoted implicitly from COMMON, which is clean, §5a, §5c), and `translate` records its in-list transitions between COPY_SOURCE and COPY_DEST, whose `before` is then exactly the promoted state. A copy within one buffer uses the promoted sequence: no `pinned` prefix on COPY lists; the first copy promotes the buffer to COPY_SOURCE and the temporary to COPY_DEST, then the swap pair (temporary COPY_DEST→COPY_SOURCE, buffer COPY_SOURCE→COPY_DEST) precedes the second copy. An in-list hazard (write→read, read→write, write→write) on a persistent texture closes the segment and starts a new one (`split()`, a separate `ExecuteCommandLists`); nothing else orders two copies of it. The fix-ups of a copy list record nothing: decaying resources are promoted implicitly, and persistent textures arrive in COMMON through the transition list. Two copies inside one COPY list are **not** ordered implicitly, and two lists in one `ExecuteCommandLists` are neither ordered nor decayed between (Task 4 Step 1b, §12); null UAV and aliasing barriers are not used for copies. These transitions can't cause ERROR 1047: a COPY list can name only COPY_SOURCE and COPY_DEST, so every resource it transitions is one it writes, and such a list already waits for every reader on other queues (§4.2).

  A `before` state from the device is mapped with its `holder`'s list type (§4.3).
- **`cross_queue`** (§4.3) on D3D12:
  - **Persistent textures:** `Transition` when the target list type can't use the holder-mapped `before` state: any state but COMMON for COPY (COPY lists need COMMON, above); `PIXEL_SHADER_RESOURCE`, `ALL_SHADER_RESOURCE`, RENDER_TARGET, DEPTH_* and INDEX_BUFFER for COMPUTE. `Differs` when both can name it but the mapped states differ (a depth texture sampled on main and then copied on the compute queue). `Same` otherwise.
  - **Decaying resources** (buffers and simultaneous-access textures): `Differs` whenever the receiving list records an explicit transition of the resource (a prefix or an in-list transition), else `Same`. The D3D12 list keeps the set of decaying resources it records explicit transitions of, which `cross_queue` reads from `list`. A DIRECT list always records one for the simultaneous-access textures it uses (their prefix transition from COMMON) and for buffers that are `pinned`, change state in the list, or start a later segment; a COMPUTE list only for `pinned` buffers and in-list changes; a COPY list only for in-list changes (each of a resource it writes, §12). Implicit promotion on both queues is clean, even to different states (cases P1–P3), and so is one explicit side (P5, P6). Both explicit is ERROR 1047 (P4, P7), so the receiving list waits for every reader on another queue. Only the receiving list's transitions matter: an earlier list on another queue that recorded one was itself the receiver when it was submitted, and waited then. Simultaneous-access textures are named in the 1047 message but were not run; Task 4's tests cover them.
- `decays_to_common()` is true for the COPY queue (§4.3).
- `async_compute` and `copy_queue` are true on every D3D12 device; the driver decides how much actually overlaps. Task 1 measured overlap of 0.94–1.00 of the shorter GPU interval on every workload on the RTX 3070 (§1).

### 6.2 Vulkan

- **Families:** the main queue keeps the graphics+compute family. Compute takes, in order:
  1. a compute-only family (COMPUTE without GRAPHICS);
  2. a second queue of the main family, if it has more than one;
  3. a queue of another family with COMPUTE (on MoltenVK, another of its identical G|C|T families);
  4. else it aliases main.

  Copy takes, in order:
  1. a transfer-only family whose `minImageTransferGranularity` is (1,1,1). Transfer-only means TRANSFER without GRAPHICS, COMPUTE, VIDEO_DECODE, VIDEO_ENCODE or OPTICAL_FLOW_NV: NVIDIA's video and optical-flow families also carry TRANSFER (and 32 timestampValidBits on the video ones);
  2. another queue of the compute family in use, if it has a free one;
  3. another queue of the main family;
  4. a queue of another family with GRAPHICS or COMPUTE not yet in use (on MoltenVK, a third G|C|T family);
  5. the compute queue itself (copy then maps to compute's physical index, §4.1, and `copy_queue` is still true);
  6. else it aliases main.

  Families with GRAPHICS or COMPUTE always have a (1,1,1) granularity, so the copy queue never refuses a texture copy for granularity (§3.2 note 2). Task 1 recorded the families (the report's §1):
  - **RTX 3070 (Windows):** graphics family with 16 queues, a compute-only family with 8, a transfer-only family with 2 (granularity (1,1,1)), and video and optical-flow families. Compute = the compute-only family, copy = the transfer-only family. That family is the one that hides uploads (2.15x against 1.25x on the compute family, §1).
  - **RX 6650 XT (RADV, default):** graphics family with **1** queue, a compute-only family with 4, no transfer-only family, and video and sparse-only families. Compute = compute family queue 0, copy = compute family queue 1. With `RADV_PERFTEST=transfer_queue` RADV adds an SDMA transfer-only family with granularity (16,16,8); rule 1 skips it, so the choice doesn't change. It would refuse most texture copies and is no faster for uploads there (1.28x either way).
  - **M2 Pro (MoltenVK 1.2.8):** four identical G|C|T families with **1** queue each. Without rule 3 both extra queues would alias main, although the families overlap like Metal queues (an upload 1.20x, two dispatches 1.06x). Compute = family 1, copy = family 2.
- **Synchronisation:** one timeline semaphore per queue. Cross-queue waits go into each submit's wait list through `VkSubmitInfo` with `TimelineSemaphoreSubmitInfo` (as today, `vulkan/mod.rs:1255-1268`), wait stage `ALL_COMMANDS`, as the interop spec does (`2026-11-28-interop-design.md:181`). synchronization2 is not enabled and stays off. Without timeline semaphores (the binary-fence fallback, `vulkan/mod.rs:1244`), both extra queues alias the main one.
- **Queue mutexes:** one per `VkQueue` (§4.9). The interop lock accessor (`Device::with_vulkan_queue_lock`) stays the main queue's.
- **Sharing:** every resource is `EXCLUSIVE` today (`vulkan/resource.rs:83` and others). With more than one family in use, resources are created `CONCURRENT` across those families, so no ownership transfers are needed. Images already stay in `GENERAL`. Task 1 measured the cost under 5% on both machines, and RADV keeps DCC on `CONCURRENT` colour-attachment images; Q3 in §10 has the numbers.
- **Barrier stages.** Fix-up barriers take their source stages from the device state (`vk_stage_access`, `vulkan/command_list.rs:199-221`; `vk_stages`, :148-175). After a draw or an index read on main those are `VERTEX_SHADER|FRAGMENT_SHADER`, `VERTEX_INPUT` or `DRAW_INDIRECT`, which a compute-only or transfer-only family can't name (VUID-vkCmdPipelineBarrier-srcStageMask-06461 and its dst twin). A transfer-only family supports none of `COMPUTE_SHADER`, `ACCELERATION_STRUCTURE_BUILD` or `DRAW_INDIRECT`. So:
  - source stages that ran on another queue are dropped: the semaphore wait at `ALL_COMMANDS` covers them;
  - source and destination stages are masked to the family's supported stages. Vulkan has no per-family query for them, and NVIDIA's `checkpointExecutionStageMask` reports only TOP_OF_PIPE|BOTTOM_OF_PIPE for every family (the report's §1). So the mask comes from the queue flags: every family supports TOP_OF_PIPE, BOTTOM_OF_PIPE, HOST, ALL_COMMANDS and TRANSFER; COMPUTE adds DRAW_INDIRECT, COMPUTE_SHADER and ACCELERATION_STRUCTURE_BUILD (and RAY_TRACING_SHADER where enabled); GRAPHICS adds the graphics stages;
  - a mask that empties becomes `ALL_COMMANDS`.
- **Queries:** on a transfer-only family `copy_timestamps` is false (§5), although NVIDIA's has 64 timestampValidBits. Host query reset would allow writes there, but `resolve_timestamps` would still be refused; one capability for both is simpler. Where the copy queue is on a family with GRAPHICS or COMPUTE (RADV, MoltenVK), `copy_timestamps` follows its `timestampValidBits` (64 on every such family Task 1 saw).
- **Copies:** depth and stencil copies are main only (§3.2). On the RTX 3070, a D32 buffer→image copy on the compute or transfer family is VUID-07739, and stencil copies on the compute family lost the device (the report's §7). On a transfer-only family, buffer↔image `bufferOffset` must be a multiple of 4 (enforced on every backend, §3.2). The family rules of this section guarantee a (1,1,1) `minImageTransferGranularity` on the copy queue; device creation asserts it, and no texture copy is refused for it.
- **Ray tracing on the compute family:** needs the family to support compute, which it does by definition. The family must also support the acceleration-structure build commands, which every implementation that exposes compute-only families does.
- **Sparse binds** stay on the main queue and signal its timeline (§4.2).

### 6.3 Metal

- Two more `MTLCommandQueue`s. Apple GPUs run command buffers from different queues concurrently: on the M2 Pro the two queues' GPU intervals overlapped fully (1.00) on every workload (§1).
- Task 1 confirmed the design below (the report's §6). Queue A wrote a tag into a buffer and queue B checked it, 1,000 iterations back to back:
  - with an `MTLSharedEvent` wait each way, no iteration was stale, tracked or untracked, with and without API and shader validation;
  - with the device-wide `MTLFence` across queues, 339 (tracked) and 958 (untracked) of 1,000 iterations were stale;
  - with no synchronisation, relying on Metal's hazard tracking, 172 tracked and 998 untracked: **tracked hazard tracking does not cross queues**;
  - the API validation layer reports nothing about an `MTLFence` updated on one queue and waited on another, and shader validation slows things enough to hide most races. Value checks are the only detector (§9).
- Cross-queue waits use an `MTLSharedEvent` per queue: the signalling command buffer encodes `encodeSignalEvent`, the waiting one `encodeWaitForEvent`. Both are command-buffer calls, valid only with no encoder open. A list may commit two command buffers (`metal/command_list.rs:622-624`): the waits go on the first, before its first encoder, and the signal on the last. (As built, the waits go through a gate event per list, and signals are not chained: §12.)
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

- **Capabilities** come from the shared query (see the header): C `compushady_device_get_capabilities`, Python `Device.capabilities`, JS `device.capabilities`. (As built, one accessor per capability: §12.) Today there is none: C has a timestamps flag query (`compushady-capi/src/lib.rs:563`), Python has nothing, and the WASM crate exposes one boolean (`compushady-wasm/src/lib.rs:134`). This spec adds `async_compute`, `copy_queue` and `copy_timestamps` to it.
- **Submitting:** a list knows its kind, and `Device::submit` routes it (§3.1). Python submits with `CommandList.submit()` → `device.submit` (`python/compushady/__init__.py:1408-1414`, :1631-1634) and JS with `CommandList.submit()` (`js/compushady.d.ts:395`), so they keep working for every kind; only list creation gains a kind.
- **C:**
  - `CompushadyQueueKind`: `COMPUSHADY_QUEUE_MAIN = 0`, `COMPUSHADY_QUEUE_COMPUTE = 1`, `COMPUSHADY_QUEUE_COPY = 2`;
  - a `CompushadyQueue` handle: `compushady_device_get_queue(device, kind, &queue)`, `compushady_queue_free`, `compushady_queue_kind`, `compushady_queue_submit`, `compushady_queue_submit_recorded`, `compushady_queue_wait`, `compushady_queue_timestamp_period_ns` (0.0 where the queue can't write timestamps);
  - `compushady_device_create_command_list_for(device, kind, &list)`, `compushady_device_create_reusable_command_list_for`, `compushady_device_wait_idle`;
  - `compushady_device_submit` routes by kind. The one-shot `*_submit` helpers (`compushady_compute_dispatch_submit` and the others) record main lists and return main-queue fences.
- **Python:** `QueueKind` (`MAIN`, `COMPUTE`, `COPY`), `CommandList(device, kind=QueueKind.MAIN)`, the reusable-list constructor with the same `kind=`, `Device.queue(kind)` returning a `Queue` with `submit(list)`, `submit_async(list)`, `wait(fence)`, `kind` and `timestamp_period_ns`, `Device.wait_idle()`, and the capabilities.
- **JS:** `device.createCommandList(kind?)`, the reusable-list creation with the same optional kind, `device.queue(kind)`, `queue.submit(list)`, `queue.wait(fence)`, `device.waitIdle()`, the capabilities. Both queues alias on WebGPU.

## 9. Testing

- **Task 1 spike (before the API): done** (2026-12-03, `.superpowers/sdd/2026-12-02-async-queues/task-1-report.md`). With hand-written native code, on Windows (D3D12 and Vulkan, RTX 3070), Linux (Vulkan, RX 6650 XT) and the Mac (Metal and MoltenVK):
  - every queue family's flags, queue count, `timestampValidBits` and `minImageTransferGranularity` (§6.2); Vulkan has no per-family stage query (§6.2);
  - the overlap of a TLAS rebuild during a ray dispatch, a 256 MB upload during a compute dispatch, and two compute dispatches: every backend overlaps, so no capability is false (§1, §3.3);
  - the `CONCURRENT` cost: under 5% (Q3);
  - D3D12 depth texture copies and `WriteBufferImmediate` on COMPUTE and COPY lists, and a buffer read on two queues at once, with the debug layer and GPU-based validation (§3.2, §5, §6.1);
  - Metal shared events across queues (§6.3);
  - Vulkan depth and stencil copies on non-graphics families (§3.2);
  - the clock drift between queues (§5).

  §12 lists the amendments.
- **Fake backend** (it records the waits each submit gets, can give a device one, two or three physical queues, and can answer `cross_queue` per test):
  - kind checks: every refused operation of §3.2 on compute and copy lists, including depth and stencil copies and unaligned buffer offsets on copy lists;
  - `Queue::submit` of a list of another kind is refused; `Device::submit` routes by kind;
  - write→read and read→write across queues get a wait; read→read doesn't, unless `cross_queue` answers `Differs`;
  - `cross_queue` is asked for a read whose holder is the same queue when another queue's read since the last write isn't known complete, and its `Differs` then waits for that reader;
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
  - D3D12 transition lists: `depth_to_compute` (a depth texture rendered on main, sampled on the compute queue) and `planar_upload_on_copy` (a planar texture sampled on main, then uploaded on the copy queue, where it stays in COMMON), checking values and `transition_list_count`;
  - concurrent reads (§6.1): a buffer and a colour (simultaneous-access) texture read on the main and the compute queue, submitted back to back, then a compute list that reads and then writes them (an in-list transition, so it waits); values checked, and no D3D12 ERROR 1047;
  - copy lists on D3D12: an upload to a colour texture, a planar texture and a buffer, and a buffer copied into and then out of in one copy list; values checked, and no ERROR 1334;
  - a recorded compute list alternated between submissions while main reads its output.
- **Validation:** the new tests run with `COMPUSHADY_TEST_DEBUG=1` on D3D12, Windows Vulkan and Linux Vulkan (no VUID or SYNC-HAZARD lines, no D3D12 errors), and with the Metal debug layer. What the layers can and can't see (the report's §5c and §6):
  - D3D12 GPU-based validation (`COMPUSHADY_SYNC_VALIDATION=1`, `d3d12/mod.rs:135-138`) serialises the queues: the probes' GPU intervals never intersected under it. So a GBV run checks states but can't see overlap or races. The cross-queue errors (1047, 1334, 537) come from the CPU-side debug layer, which reports them with or without GBV, so the `COMPUSHADY_TEST_DEBUG=1` run catches them.
  - The Metal API validation layer is silent about cross-queue `MTLFence` misuse, and shader validation hides most races. The Metal backend's correctness across queues rests on the value checks of the ping-pong tests.
- **The aliased path:** the same tests on wgpu and in the JS suite, where they pass without overlap.

## 10. Open questions (with the recommended answers this spec follows)

- **Q1. Automatic cross-queue waits, or explicit only?** Recommended: automatic (§4.2). The core already knows every hazard. Explicit waits would make programs that are correct today on one queue racy on two, and every other part of compushady synchronises automatically. `Queue::wait` stays for what the core can't see. The tracker keeps per-queue read values outside `State`, and dirty, forced, fresh-dirty, full-barrier, fenced and present uses wait for every other queue.
- **Q2. Alias the extra queues where they can't overlap, or return `None`?** Recommended: alias. Programs written for async compute then run everywhere without a second path, and the capabilities say whether they overlap. Stamps, waits and fences use the physical queue index, with aliased kinds mapped to the queue they share (§4.1).
- **Q3. Vulkan: `CONCURRENT` sharing, or queue-family ownership transfers?** Recommended: `CONCURRENT`, only when a second family is in use. Ownership transfers need a release barrier on the old queue and an acquire on the new one, which doubles the cross-queue work and needs the old queue to know where the resource goes next. The cost of `CONCURRENT` is that some drivers turn off image compression for such images. If it cost more than 5% on the RX 6650 XT or the RTX 3070, Q3 would be reopened. **Task 1 measured it, and Q3 stays closed** (the report's §3): a 3840×2160 R8G8B8A8 image written and sampled by compute passes, with compushady's storage usage and with COLOR_ATTACHMENT added, `EXCLUSIVE` against `CONCURRENT` over two and over every family in use:
  - RX 6650 XT: every variant within ±0.4% (−2.1% … +0.1% with RADV's SDMA family as a third family). `RADV_DEBUG=img` shows DCC on colour-attachment images in `EXCLUSIVE` and `CONCURRENT` alike, so RADV doesn't turn compression off here.
  - RTX 3070: the minimums are identical in every variant (0.0804 / 0.0997 / 0.1807 ms for write / sample / both), apart from +2.2% on one minimum; the medians swing −11.7% … +9.7% with both signs from run to run, which is that machine's clock-state noise (it also drives the desktop).

  Transfers can still come later for textures only, if another device shows a cost. `CONCURRENT` doesn't remove the non-graphics family rules of §6.2.
- **Q4. Can a D3D12 texture in a state another queue type can't name go to that queue?** Yes, through §4.3's transition list. It always runs on the DIRECT queue, waits itself for the last users' queues, moves the subresources to COMMON, and the target list waits for it. It applies to persistent textures (depth, sparse, planar) only. The states COMPUTE can't name include every shader read as mapped on DIRECT, not only RENDER_TARGET and DEPTH_WRITE. For a copy list every state but COMMON needs it, COPY_* included, and COMMON is final there: Task 1 found that a persistent texture on a COPY list must stay in COMMON (ERROR 1334, §6.1). The alternative, refusing with `Error::Value`, would make the API depend on the backend's state model.
- **Q5. One `Timestamps` set across queues?** Recommended: yes, with ticks documented as approximate across queues (§5; Task 1 measured them within a couple of µs on D3D12 and equal on Vulkan and Metal). It needs slots tracked like resources and, on D3D12, two heaps (TIMESTAMP and COPY_QUEUE_TIMESTAMP). Separate sets per queue would complicate every profiler for little gain.
- **Q6. What does `Device::submit` do with a compute or copy list?** It routes the list to the queue of its kind. Main lists stay on the main queue, so existing programs are unchanged, and the Python and JS `CommandList.submit()` work for every kind. `Error::Value` would force a second submit path on every front end.
- **Q7. Destruction with several queues: wait for every queue, or stamp each object?** Wait for every queue (§4.4). It is the smallest change that is correct; per-object stamps can come later.
- **Q8. Depth and stencil copies on compute and copy lists?** Main only, on every backend (§3.2), so the kind checks stay portable. Task 1 settled it (the report's §5a and §7): D3D12 allows them on COMPUTE lists and, with the texture in COMMON, on COPY lists, but Vulkan refuses depth buffer→image copies on non-graphics families (VUID-07739), and on the RTX 3070 stencil copies on the compute family lost the device or returned wrong data where validation was silent. Not every backend allows them, so the rule stays.

## 11. Compatibility and scope

- No existing call changes behaviour. The `Fence` doc changes from "device" to "queue" (§4.1), which only matters to programs using the new queues. `Device::submit` routes by kind, which only matters for lists created for another kind.
- Source breaks: the three `Capabilities` fields in the D3D12, Vulkan and Metal literals; the new `DeviceLostReport` field (the queue of each list) in struct literals. The C report struct gains the queue too, which changes its ABI.
- Destructors that waited for the main queue now wait for every queue (§4.4); with only the main queue in use they wait for the same work.
- This is a big change inside the backends: every stamp, pool and retire list becomes per queue (§4.4). The plan sequences it so that the per-queue bookkeeping lands first, with one queue, and passes the existing gates unchanged before any second queue exists.
- The interop spec (`2026-11-28-interop-design.md`) shares the main queue with external code and says compushady doesn't create devices with extra queues (:231). That line changes: an external device (`from_raw_vulkan`) gets only the main queue, and both extra queues alias it. On devices compushady creates, `compushady_fence_raw` returns the semaphore or fence of the fence's own queue with its value, and `submit_with`'s external waits and signals (`interop-design.md:173`) apply to the submission on the queue of the list's kind.

## 12. Errata (from Task 1 and the implementation, 2026-12-03)

- **Write after read inside a list (controller, 2026-12-03):** §4.2's waits apply to every key a list uses, with a key written anywhere in the list counted as a write. Found while folding Task 1; not a spike result. Task 3 adds the fake-backend test `read_then_write_in_one_list_waits_for_readers`.
- **In-flight readers (controller, 2026-12-03):** the rule that the core asks `cross_queue` when another queue's read since the last write isn't known complete (§4.3) is confirmed.
- **Ordering inside one D3D12 COPY list (user ruling, 2026-12-03, option R of the Task 4 report):** Task 4 Step 1b probed it on the RTX 3070 (`task-4-report.md` "Step 1b"; raw outputs `X:/cs-aq-t4/results/win-d3d12-copyorder-{nodebug,debug,gbv}.txt`). A 16 MB copy into a buffer, a persistent texture or a simultaneous-access texture, then a copy of its last 64 KB out, in one COPY list with nothing between, read stale data in 16 of 16 iterations; the debug layer reports ERROR 538 for buffers and nothing for textures (GPU-based validation neither). Two lists in one `ExecuteCommandLists` race the same way (and ERROR 538 at `ExecuteCommandLists`: no decay between them), as the `ExecuteCommandLists` documentation allows. A COPY_DEST→COPY_SOURCE transition from the promoted state (buffers, simultaneous-access textures) and two `ExecuteCommandLists` calls are correct and clean under every layer, and so are today's and the promoted sequence of a copy within one buffer. Null UAV and aliasing barriers gave correct data but leave buffers in the wrong promoted state (ERROR 538) and are undefined for copies; a UAV barrier on a resource without the UAV flag fails `Close`. So COPY lists keep in-list transitions of buffers and simultaneous-access textures (no first-use transitions), use the promoted sequence for a copy within one buffer, and split the segment at an in-list hazard on a persistent texture (§6.1).

- **Resolves take slots of their own kind of list (user ruling, 2026-12-03, option A of the Task 7 report):** on the RTX 3070 the D3D12 debug layer refuses `ResolveQueryData` of a COPY_QUEUE_TIMESTAMP heap on DIRECT and COMPUTE lists, and of a TIMESTAMP heap on COPY lists: "D3D12 ERROR: ID3D12GraphicsCommandList::ResolveQueryData: The specified query heap type is not supported for resolve on the given command list type. [id 733]", and `Close` fails with E_INVALIDARG. All four cross cases (copy→main, copy→compute, main→copy, compute→copy) fail; a COPY list resolving its own heap, with `WriteBufferImmediate` for unwritten slots and the destination in COMMON, is clean. So a resolve may include only slots last written by its own kind of list (copy vs main/compute) and unwritten ones, on every backend, checked in the core before the tracker moves (§3.2 note 4, §5). `timestamps_on_each_queue` resolves copy slots on the copy queue; `resolve_copy_slots_on_main` and `resolve_unwritten_on_copy` check the refusals.
- **API additions of Task 7 (2026-12-03):** `DeviceLostReport` gains `queue: QueueKind` (the queue of `list`) and `candidates: Vec<LostCandidate>`, one per queue that had lists kept (`LostCandidate { queue, list, submission }`, exported), for §7's one candidate per queue. The C `CompushadyDeviceLostReport` gains `uint32_t queue` at its end (0 main, 1 compute, 2 copy), an ABI change (§11); Python's ctypes `_DeviceLostReport` gains the field in the same release (the C call writes the whole struct), and its report dict gains `"queue"`. Backends gain `DeviceImpl::queue_timestamp_period_ns`, `CommandListImpl::check_resolve` (the `WriteBufferImmediate` refusal now leaves the list usable), `LostInfo::unfinished` and `TimestampRun::copy`.
- **Reusable lists on queues (Task 8, 2026-12-03):** as §4.6, plus `RecordedList::kind()`, which `Queue::submit_recorded` checks (`Error::Value`, the list stays usable). A replay (spec 2026-12-02-reusable-command-lists §5.1) and D3D12's second native copy record into a list of the recorded list's kind. The busy-copy wait: `RecordedImpl::ready` is checked again under the device-state lock, which every execution of the body holds; when another submission took the free copy meanwhile, the core drops the lock, calls the new `RecordedImpl::wait_ready` (D3D12: the older copy's last value on its queue) and tries again, so `D3d12Recorded::submit` never waits. The full-barrier rule's submission number stays the recorded list's own counter, which is per queue since a recorded list runs on one queue. `DeviceImpl::cross_queue` takes the receiving list as `Option<&dyn Any>` (`CommandListImpl::as_any`, or the new `RecordedImpl::as_any`), so D3D12 answers for a recorded body from the explicit transitions its native copies record instead of `Differs` always.

Task 1's report is `.superpowers/sdd/2026-12-02-async-queues/task-1-report.md`; the raw outputs are in `X:\cs-aq-spike\results\`, named below. Each amendment is folded into the sections given.

- **A1. No transitions on D3D12 COPY lists.** A COMMON→COPY_SOURCE or COPY_DEST transition of a non-simultaneous-access texture on a COPY list is ERROR 1334 at the copy, with and without GPU-based validation; with the texture left in COMMON the same copies are clean (report §5a; `win-d3d12-probes-depth-wbi.txt`, `win-d3d12-probes-depth-nogbv.txt`). COPY lists record no transitions; persistent textures stay in COMMON; the transition list's COMMON is final for a copy list; `cross_queue` answers `Transition` for any state but COMMON on a copy target. Landed in §4.3, §6.1 and Q4. Sparse textures weren't probed; they are non-simultaneous like depth and planar ones. Ordering inside one COPY list (copy in then out, a copy within one buffer) is open for Task 4 (§6.1).
- **A2. D3D12 cross-queue read→read of decaying resources.** Two queues reading one buffer at once are clean while at most one of the two lists holds an explicit transition of it; both explicit is ERROR 1047 (report §5c, P1–P7; `win-d3d12-probes-promote.txt`, `-nogbv.txt`, `-nodebug.txt`). The controller took option (b): compute and copy lists record no explicit transition for the first use of buffers and simultaneous-access textures and rely on implicit promotion; `cross_queue` answers `Differs` for them whenever the receiving list records an explicit transition, and takes the receiving list as an argument. The core also asks it when another queue's read since the last write isn't known complete. Landed in §4.2, §4.3 and §6.1. The simultaneous-access texture case is inferred from the 1047 message, not run; Task 4 tests it.
- **A3. Depth and stencil copies stay main only.** D3D12 allows them on COMPUTE lists and, in COMMON, on COPY lists (report §5a). Vulkan reports VUID-vkCmdCopyBufferToImage-commandBuffer-07739 for depth buffer→image copies on the compute and transfer families, and on the RTX 3070 stencil copies on the compute family lost the device, once returning wrong data with no VUID (report §7; `win-vk-depth.txt`, `win-vk-depth-devicelost.txt`). Landed in §3.2 note 1, §6.2 and Q8.
- **A4. `WriteBufferImmediate` on compute and copy lists.** `OPTIONS3.WriteBufferImmediateSupportFlags` = 0x7f; writes correct and clean under GPU-based validation on DIRECT, COMPUTE and COPY lists, destination in COMMON or COPY_DEST (report §1 and §5b; `win-d3d12-calib.txt`, `win-d3d12-probes-depth-wbi.txt`). A resolve of unwritten slots is allowed on every list type; `Error::Value` only where the list type's support bit is missing; on copy lists the destination stays in COMMON. Landed in §3.2 note 3 and §5.
- **A5. Capabilities unchanged.** GPU interval overlap 0.94–1.00 on every backend and workload (report §2; `win-d3d12-timing.txt`, `win-vk-timing.txt`, `linux-vk-timing.txt`, `linux-vk-timing-tq.txt`, `mac-metal-timing.txt`, `mac-moltenvk-timing.txt`). `async_compute` and `copy_queue` stay true on D3D12, on Vulkan with a separate queue, and on Metal; `copy_timestamps` is true on D3D12 (OPTIONS3) and stays false on Vulkan transfer-only families despite their 64 timestampValidBits. Landed in §1, §3.3, §6.1 and §6.3.
- **A6. Vulkan family selection.** MoltenVK has four G|C|T families with one queue each, so compute and copy take other families with compute or graphics before sharing or aliasing; transfer-only excludes video and optical-flow families; a transfer-only family is used only with a (1,1,1) granularity (RADV's SDMA family is (16,16,8) and no faster); RADV's default is a 1-queue graphics family and a 4-queue compute family, so copy is compute-family queue 1 (report §1 and §2; `win-vk-families-calib.txt`, `linux-vk-families-calib.txt`, `linux-vk-families-transfer_queue.txt`, `mac-moltenvk-families.txt`, `linux-vk-timing-tq.txt`, `mac-moltenvk-timing.txt`). With the granularity rule no texture copy is refused for granularity. Landed in §2, §3.2 note 2 and §6.2.
- **A7. Stage masks from queue flags.** Vulkan has no per-family stage query, and NVIDIA's `checkpointExecutionStageMask` reports only TOP|BOTTOM (report §1; `win-vk-families-calib.txt`). Landed in §6.2.
- **A8. What validation can see.** D3D12 GPU-based validation serialises the queues (intersection 0.00 ms in all seven promotion cases), while the CPU-side debug layer reports 1047 with or without it (report §5c). The Metal API validation layer is silent about cross-queue `MTLFence` misuse, and shader validation hides races (report §6; `mac-metal-order.txt`, `mac-metal-order-apivalidation.txt`, `mac-metal-order-debug.txt`). Landed in §6.3 and §9.
- **A9. Expectations, not normative.** A small compute-queue job against a long main-queue dispatch is time-sliced and finishes with it; uploads gain nothing on Apple Silicon; the STRATA ping-pong pattern still pays by removing serialization (report §2). Landed in §1; Task 10's docs say so.
- **Q3 stays closed.** `CONCURRENT` costs under 5% on both machines, with DCC kept on RADV (report §3; `win-vk-concurrent.txt`, `linux-vk-concurrent*.txt`). Landed in §6.2 and Q3.
- **Clock drift.** Queue-to-queue offsets within [−1.5, +1.25] µs on D3D12, one shared device clock on Vulkan and Metal (report §4; `win-d3d12-calib.txt`, `win-vk-families-calib.txt`, `linux-vk-families-calib.txt`, `mac-moltenvk-families.txt`). Landed in §5 and Q5.
- **Metal shared events.** No stale iteration in 1,000 with `MTLSharedEvent`; the device `MTLFence` and tracked hazard tracking don't order queues (report §6). §6.3 confirmed as written, with the evidence added.

### From the implementation (Tasks 2–10, 2026-12-03)

Each entry is a place where the code differs from the sections above, or adds to them. The task reports are `.superpowers/sdd/2026-12-02-async-queues/task-N-report.md`.

**Core (Tasks 2, 3).**
- §4.4: besides the destructors listed there, `VulkanTlasInstances::drop` and `D3d12TlasInstances::drop` also wait for every queue. The swapchain destructors and resize paths (D3D12 `flush`, Vulkan and KMS `wait_idle`) stay on the main queue, which is the only one that touches their objects. Vulkan `bind_tile` never waited for the queue and is unchanged.
- §4.3: the core asks `cross_queue` for **every** first use whose holder is another queue, writes included, not only reads: a CopyDst on the copy queue of a texture main left in a shader-read state needs `Transition` (Task 4's `planar_upload_on_copy`). For a write, `Differs` adds nothing to §4.2's waits.
- §4.3: the transition list is built with `CommandListImpl::settle`, which gained a `holder` argument (Task 4) so D3D12 maps `from` with the holder's list type; the present path passes `DeviceState::holder_of`. A transition list moving one subresource of a resource whose state was whole split the state with the wrong count (an index out of bounds on an NV12 texture); `Transition` now carries the resource's subresource count, and `commit_transition` splits with it (the multi-plane fix, Task 4). The transition list has no list id, so it is not in the device-lost table.
- §3.1: `CommandListImpl::submit` and `RecordedImpl::submit` take the waits as `(QueueIndex, u64)` pairs; `QueueImpl`, `CrossQueue` and `DeviceImpl::queue` are as specified. `Device::wait_idle` is core-side: it waits outside the lock for the last fence of each physical queue, so no backend hook was needed. `Queue::wait` of a fence with no `point()` (a `SignaledFence`, a backend without timelines) or of the same physical queue is a no-op.
- §3.3: `Device::capabilities()` sets `copy_timestamps = timestamps` where the copy queue aliases main.
- §4.5: recording a pipeline with a TLAS bound locks the device state once per operation to read the submitted build's BLASes. No deadlock (nothing records under that lock), but it contends with submissions on other threads.
- §4.1: `DeviceImpl::completed` returns **0 on Vulkan** (Task 5). A host read of a timeline value makes nothing visible to another queue, and synchronization validation can't see the host's poll, so the Vulkan backend reports nothing known complete: every cross-queue hazard gets a semaphore wait, also for a value already reached. Stamps use the backend's own completed value. D3D12 and Metal report real values (Metal from `signaledValue`, relying on a completed command buffer's writes being visible to the other queues).
- **Strict cross-queue waits on Vulkan (user ruling, 2026-12-03, reversing the earlier ruling of the same day).** Task 11 tried dropping waits for values the other queue's timeline had already reached (`completed` reporting the timeline value, and `submit_timeline` skipping passed waits). It gained no overlap on any GPU and made Linux synchronization validation (1.4.341) report `SYNC-HAZARD-WRITE-RACING-WRITE` (9 reports in the Python suite, 0 with strict waits: the layer doesn't treat a host read of a semaphore as synchronization). So the Vulkan backend keeps every cross-queue wait, as above. The measurement behind it, `examples/queue_overlap.rs` on the RTX 3070 (Windows, driver 610.88): on the NVIDIA Windows Vulkan driver a compute-queue acceleration-structure build runs after the main queue's work whenever the main queue built a TLAS just before, even with no waits at all (a scratch print of every `vkQueueSubmit` showed none; a variant whose one-queue run built a different TLAS: overlap 0.00; `--no-one-queue`, no main-queue build: 1.00). So async compute for AS builds gains nothing there. D3D12 on the same GPU and RADV overlap fully, with or without the waits. Task 10's attribution of workload 1's serialisation to the satisfied wait was confounded: its `--no-one-queue` check removed the main-queue TLAS build along with the wait.

**D3D12 (Task 4).**
- §6.1 COMPUTE and COPY "no first-use transition in any segment" holds for the **first segment only**. A later segment (after a heap or bindless operation, or a COPY split) transitions decaying resources from COMMON on every list type, as DIRECT always did: its first in-list barrier may follow a use in an earlier segment, after which the resource has decayed. These transitions are in the list's explicit set, so `cross_queue` answers `Differs` and such lists wait for other queues' readers.
- §6.1: on DIRECT the explicit set also holds every simultaneous-access texture (its prefix from COMMON).
- Two copies into the same decaying resource (write→write) get no transition on any list type (same state, not a UAV). A probe (16 MB, then the last 64 KB from another source, on DIRECT, COMPUTE and COPY) found them in order in 16 of 16 iterations; `copies_in_one_list_stay_in_order` tests it. Persistent textures split at any hazard, write→write included.
- §3.2 note 3: the `WriteBufferImmediate` refusal runs in `CommandListImpl::check_resolve` before the tracker moves (Task 7), so the list stays usable. Untested on hardware: the RTX 3070 sets every bit.
- `copy_timestamps` was false until Task 7 added the COPY_QUEUE_TIMESTAMP heap.

**Vulkan (Task 5).**
- §6.2 families: implemented as `plan_queues`, computed when the device is discovered, so `DeviceImpl::queue` answers without opening the device. Measured: RTX 3070 compute family 2, copy family 1 (`copy_timestamps` false); RADV compute family 1 queue 0, copy family 1 queue 1 (`copy_timestamps` true); MoltenVK compute family 1, copy family 2 (no timestamps on portability devices).
- `create_logical` fails if an extra queue can't get a timeline semaphore, or the main queue can't while extra queues are planned, rather than run them unsynchronised.
- §6.2 sharing: the AMD marker buffer (written by every queue) is `CONCURRENT` too; swapchain and KMS images stay `EXCLUSIVE` (main only). Every image barrier sets `QUEUE_FAMILY_IGNORED` on both sides (VUID-VkImageMemoryBarrier-None-09053 otherwise).
- There is no `with_vulkan_queue_lock` on this branch (no interop code yet); main's queue mutex is the one that lock will take.

**Metal (Task 6).**
- §6.3 waits: **a gate per list**, not `encodeWaitForEvent` on the list's first command buffer at submit. A list's encoders are opened while it is recorded, so when `submit` learns the waits its first command buffer already holds them. Each list is created with a gate (an `MTLSharedEvent` and a value, pooled) whose wait is encoded in the empty command buffer before any encoder. At submit, with no waits the CPU opens the gate; with waits a small command buffer on a fourth queue (`Gpu.sync`) waits on each queue's event and then signals the gate. It is created under the device-state lock; creation could block only with 512 such command buffers outstanding (a GPU wait under the lock, §4.9; not seen). The gate cost nothing measurable on a stream of 4,000 one-copy lists.
- §6.3 signals: **no chain**. Each list's last command buffer signals its queue's event with the list's number, relying on a queue's command buffers completing, and signalling, in commit order (which `push_recent` and the completed handlers already assumed). Chaining each signal behind the previous value made a stream of small lists 5x slower (48 → 255 ms for 4,000). Evidence for the order: 0 stale of 1,200 iterations in a scratch test where the core collapsed a wait to a quick list's value behind a slow one. On the M2 Pro this is evidence, not proof.
- A failed command buffer may skip its signal; its completed handler raises the event to the list's number (only upwards), so other queues' waiters still run on the lost device.
- Removing the gate's waits fails 8 of 16 `queues` tests on the M2 Pro: the value checks see a missing wait there, as Task 1 predicted (the validation layers don't).
- Lost reports keep one failed command buffer ranked device-wide; the per-queue candidates of §7 come from the core.

**TLAS transforms from the GPU (Task 11, after the rebase onto main's 2026-12-03-gpu-tlas-transforms).**
- `write_tlas_transforms` records on main and compute lists; a copy list refuses it (`Error::Value`, the list stays usable). On D3D12 it is a copy into the instances' buffer followed by a COPY_DEST→NON_PIXEL_SHADER_RESOURCE transition, a state COPY lists can't use; on Vulkan a copy (a transfer family could run it, but the portable rule follows D3D12 and Metal); on Metal a compute kernel. `build_tlas_from` was already main and compute only.
- Its source is tracked as a copy read (main's `resource_use(src, CopySrc)`), so the ordinary cross-queue waits see it.
- The instances' buffer is not a resource the tracker knows. On D3D12 and Vulkan writes and builds from it are fenced, so their lists wait for every other queue (§4.2). On Metal neither is fenced (the instances' buffer is hazard-tracked inside a queue only), so the core now adds, at submit, a wait for the instances' last user (`Written::last_user`: every submission that read or wrote them, in order) when it is on another queue and still running (`Resolved::instance_waits`). The fake backend's `Log::instances_at_record` tests it (`tlas_instances_wait_for_their_last_user`); `tests/tlas_transforms.rs` runs the GPU move on the compute queue (`transform_write_on_compute`) and writes on one queue, builds and traces on the other, both ways, four times with no host wait (`transform_writes_across_queues`).
- D3D12's warm-up of allocator/list pairs on ray tracing devices (main's 038c3f7) runs per queue: DIRECT and COMPUTE pairs are warmed (both build acceleration structures), COPY pairs never (they can't record a build).
- The fake backend moved to `src/fake.rs` on this branch; main's additions (the `limits` override, ray tracing, `FakeInstances`, `ManualFence`, the transform and instance logs) moved there. Ray tracing is on by default (`Log::no_raytracing`), as this branch's tests need; main's tests set it the other way round.

- **Builds from instances and transform writes are tracked, not fenced (2026-12-03, after Task 11).** The entry above ("On D3D12 and Vulkan writes and builds from it are fenced") is replaced: the instances' buffer has a tracker key, a build from instances reads it and the BLASes the instances reference (at record time, those the list built before it, and at submit any written into the instances since), and a transform write writes it. §4.2's "fenced operation" rule therefore no longer covers them: their lists wait only for what they use, and begin with no full barrier. Metal keeps `Resolved::instance_waits` (its builds are encoded at record time). The details, per backend, are in spec 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not fenced". The renderer that splits its cameras over two queues measured 2.48 ms per tick on two queues against 2.21 on one before; the numbers after are in that Errata.

**Timestamps (Task 7).** As §5 and the ruling above, plus: a compute list refuses timestamps (`Error::Value`, list usable) where the compute queue's period is 0 (a Vulkan compute family with `timestampValidBits == 0`; none of the test machines has one, so the fake backend tests it).

**Front ends (Task 9).**
- §8 capabilities: the int64-atomics plan added one accessor per capability rather than a capabilities struct, so the queues follow that pattern: C `compushady_device_has_async_compute`, `_has_copy_queue`, `_has_copy_timestamps` (0 for a NULL device); Python `Device.has_async_compute`, `has_copy_queue`, `has_copy_timestamps`; JS `device.hasAsyncCompute`, `hasCopyQueue`, `hasCopyTimestamps`. There is no `compushady_device_get_capabilities`, `Device.capabilities` or `device.capabilities`.
- C: `compushady_queue_submit` consumes the list even on error, like `compushady_device_submit`. Python `Queue` also has `submit_recorded`; `CommandList(kind=...)` keeps `.kind`. JS kinds are the strings `'main'`, `'compute'`, `'copy'`, and `Queue.submit` returns a `Fence`.
- JS `device.waitIdle()` submits an empty main list and waits for it: on wasm `Device::wait_idle` returns at once (browsers can't block), and WebGPU's one queue serves every kind.
- The JS device-lost report had no `queue` field at first (C and Python had it). It has one since 2026-12-04: `'main'`, `'compute'` or `'copy'`, always `'main'` in browsers, where every list runs on the one queue.

**Validation (Tasks 4–8).**
- The Windows Vulkan SDK 1.3.280 validation layer, with synchronization validation on (`VK_LAYER_ENABLES`), reports cross-queue hazards in `concurrent_reads`, `copy_list_uploads` and `depth_to_compute` that are ordered by timeline semaphore waits: it ignores the wait (traced on `depth_to_compute`: the compute read is reported as racing the main queue's render pass that the same submission waits for). Layers 1.4.341 (Linux) report nothing. So the Windows Vulkan validation legs run `COMPUSHADY_TEST_DEBUG=1` alone, and the Linux legs are the synchronization-validation proof. Since main turned synchronization validation on for every debug device, `tests/debug_common::clean` (which `tests/queues.rs` now uses) skips these reports, narrowly (Task 11): only with a validation layer whose `specVersion` is 1.3.280 or older (read from the loader, `vkEnumerateInstanceLayerProperties`), and only `SYNC-HAZARD-*-RACING-*` reports (the cross-queue kind) whose prior access names another `VkQueue` than the submitting one. That a wait sits between the two accesses the message can't show; the core inserts one for every such hazard and the tests check the data. With the strict waits the layer reports four tests (`concurrent_reads`, `concurrent_reads_recorded`, `copy_list_uploads`, `depth_to_compute`), all of that kind, so the filter is still needed.
- D3D12 GPU-based validation serialises the queues (A8). It also changes CPU-side timing enough that `reusable::three_deep_replays`, which expects the third of three 50 ms submissions to find both native copies running, sees 0 replays instead of 1; it passes with the debug layer alone, and no gate leg runs `reusable` under GPU-based validation.

**Measurement (Task 10).** `examples/queue_overlap.rs` runs Task 1's three workloads through compushady; the numbers are in the crate README ("Compute and copy queues") and the Task 10 report, next to Task 1's. Through compushady the overlap matches Task 1's on D3D12 and Metal (the copy queue hides a 10 ms dispatch behind a 256 MB upload on the RTX 3070, 1.86x; a TLAS rebuild or a second dispatch gains a few percent at most). Two differences: on Windows Vulkan (NVIDIA) a compute-queue list with a satisfied wait for the main queue (the backend's `completed` is 0, above) started only after the main queue's running dispatch (GPU overlap 0.00; Task 11 showed that the main queue's preceding TLAS build, not the wait, serialises it: see the strict-waits entry above), and on RADV the upload on the compute family's second queue no longer hid the dispatch (1.03–1.09x against 1.28x natively). The queue wasn't the cause (natively the compute family's queue and the SDMA family both give 1.28x). The RX 6650 XT has no resizable BAR, and the backend put the 256 MB upload buffer in its 256 MiB host-visible VRAM heap, which it filled: the kernel kept it in system memory and the dispatch on the other queue took 45 ms instead of 10. At 128 and 192 MB it stayed in VRAM (a 2 ms copy). An upload larger than 3/4 of a host-visible VRAM heap now goes to system memory (`vulkan/resource.rs` `allocate`), and RADV gives 1.27x / 1.28x (2026-12-04). The plan's measurement of the STRATA demo with its refits on the compute queue was not run in Task 10: it will be rerun from the demo's own benchmark after this branch and the others in flight are merged.
