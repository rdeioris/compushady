# Async Compute and Copy Queues Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** each device gets up to two extra queues, `Compute` (dispatches, ray tracing, acceleration-structure builds) and `Copy` (copies only), that run concurrently with the main queue where the hardware allows. The core tracks hazards across queues and inserts GPU waits by itself, as it inserts barriers today. Where a backend can't overlap (wgpu, WASM/JS, Vulkan without timeline semaphores, no separate family), the extra queues alias the main one, and `Capabilities::{async_compute, copy_queue}` say so. Rust, C, Python and JS.

**Why:** everything runs on one queue in submission order. Next-frame BLAS refits and TLAS rebuilds wait for this frame's tracing, uploads stall rendering on copy latency, and independent compute can't fill the gaps of a ray tracing pass. Task 1 measures how much each backend actually overlaps before any API work.

**Spec:** `docs/superpowers/specs/2026-12-02-async-queues-design.md` (approved 2026-12-02, with this plan's review folded in). Read it in full first; it is binding. Task 1 is done, and its findings are folded into the spec (its §12, "Errata from Task 1 (2026-12-03)"); for D3D12 cross-queue read→read the controller took the report's option (b) (spec §6.1). The review and its rulings: `docs/superpowers/plans/2026-12-02-async-queues.review.md`.

**Architecture:**
- **Per-queue bookkeeping first (Task 2):** every place that assumes one fence timeline per device becomes per physical queue, with exactly one queue. Lifetime stamps become `[u64; QUEUES]` stamps; pools, `WaitStats` and lost-report order become per queue; every destructor that waits for the main queue waits for every queue; `FenceImpl::point` and `DeviceImpl::completed` let the core read fences. The gate is unchanged after this task.
- **Core API (Task 3):** `QueueKind`, `Queue`, `Device::{queue, create_command_list_for, wait_idle}`, `Device::submit` routing by kind, the kind checks of spec §3.2, and the tracker's per-(key, sub) queue records outside `State` (spec §4.2), producing waits. TLAS uses add uses of their BLASes (spec §4.5). `DeviceImpl` gains `queue(kind) -> Option<QueueImpl>`, `cross_queue` and the transition-list hook; `None`, the default, aliases the main queue, so every backend keeps working while the others are built.
- **Backends (Tasks 4–6):** D3D12 COMPUTE and COPY queues with states mapped per list type, `ID3D12CommandQueue::Wait`, copy-queue decay and the DIRECT transition list; Vulkan dedicated families, a timeline semaphore and a mutex per queue, masked barrier stages and `CONCURRENT` sharing; Metal extra `MTLCommandQueue`s with an `MTLSharedEvent` per queue.
- **Timestamps and lost reports per queue (Task 7)**, reusable lists on queues (Task 8), front ends (Task 9), then docs and the full gate (Task 10).

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), windows 0.62 (`D3D12_COMMAND_LIST_TYPE_COMPUTE`/`COPY`, `ID3D12CommandQueue::Wait`, `GetClockCalibration`, `OPTIONS3`, `D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP`), ash 0.38 (timeline semaphores through `VkSubmitInfo` + `TimelineSemaphoreSubmitInfo`, no synchronization2; `SharingMode::CONCURRENT`), objc2-metal (`MTLSharedEvent`, `encodeWaitForEvent`, `signaledValue`), wgpu 30.

**Depends on:**
- `main`, and **the reusable-lists branch merged first** (Q1). Task 2 rewrites the same pools, stamps and submit path that reusable-lists Tasks 4 and 5 just changed. Task 1 (spikes, no commits) can run before that.
- The front ends' capabilities query (int64-atomics review ruling I-7). If that plan hasn't added it when Task 9 starts, Task 9 adds it as that ruling specifies.
- Shares the GPU machines with the other plans: one gate at a time per machine.

## Open questions (with the recommended answers this plan follows)

- **Q1. Start before or after reusable-lists merges?** After, for every task that commits. Both rewrite the D3D12 and Vulkan submit paths and their pools. Rebasing reusable-lists over per-queue pools would be worse than the reverse. Task 8 then adds a kind to reusable lists (`create_reusable_command_list_for`).
- **Q2. One plan, or the bookkeeping refactor as its own plan?** One plan, with Task 2 as a gated, behaviour-free commit. It can be merged on its own if the rest stalls. Its list covers every destructor that waits and every stamp (Task 2 Step 2).
- **Q3. Spec Q1–Q8.** This plan follows the spec's recommended answers: automatic waits from per-queue records, aliasing by physical index, Vulkan `CONCURRENT`, the D3D12 transition list on the DIRECT queue, one `Timestamps` set with tracked slots, `Device::submit` routing by kind, destruction waiting for every queue, depth copies main only. Task 1 measured `CONCURRENT` under 5% on the RX 6650 XT and the RTX 3070, so spec Q3 stays closed.
- **Q4. Aliased queues share the main queue's object?** Yes: an aliased `Queue` submits through the main queue's path and its fences, under the main queue's physical index (spec §4.1). Its kind checks still apply.
- **Q5. Where does the D3D12 transition list run?** On the DIRECT queue, always, under the same device-state lock, with the cross-queue waits of its own uses; it moves the subresources to COMMON and the target list waits for it (spec §4.3). It is not counted in `barrier_count`; a hidden `Device::transition_list_count()` counts it for the tests.

## Global Constraints

- **Worktree and git:**
  - Work only in `C:\Users\rober\compushady-queues` (branch `async-queues`, cut from `main` once reusable-lists is merged). Never touch `C:\Users\rober\compushady` or any other worktree.
  - Commit by path, with short human messages and no trailers.
  - Never run `cargo fmt`. Never push.
  - Committed text never names a simulator.
- **Reports:** `task-N-report.md` in `C:\Users\rober\compushady-queues\.superpowers\sdd\2026-12-02-async-queues\`. Return only the status, the commits, a one-line gate summary and concerns. Never dispatch subagents.
- **Builds:** `CARGO_TARGET_DIR=X:/cs-aq-target`, `CARGO_INCREMENTAL=0`, one cargo job of yours at a time, `-j 8`, Rust suites with `-- --test-threads=1 --no-fail-fast`. Scratch under `X:/cs-aq-*`, `/var/tmp/roberto-br/cs-aq-*` and `~/cs-aq-*`.
- **GPU check, platforms, copying sources, commit before every remote run, validation runs, the full gate (W, W2, WASM, JS, L, M):** as in `C:\Users\rober\compushady-reuse\.superpowers\sdd\2026-12-02-reusable-command-lists\constraints.md`. Substitute this worktree, `X:/cs-aq-target`, `/var/tmp/roberto-br/compushady-queues` and `~/compushady-queues`. `$NEW` is `--test queues`.
- **Baseline:** Task 2 Step 0 records the full gate at the branch point.
- **Compatibility:**
  - Nothing that ran before changes. Programs using only `Device::submit` with main lists see the same order, fences and barriers, except the barriers B-3 adds where a list traces through a TLAS and then builds or refits one of its BLASes (Task 3 lists them).
  - `Fence`'s doc changes from "every earlier submission on the device" to "on the queue" (spec §4.1).
  - Source breaks: three `Capabilities` fields in the D3D12, Vulkan and Metal literals; the `DeviceLostReport` queue field; the C report struct's ABI (spec §11).
- **Lessons:**
  - Find code by symbol (`fn submit_with`, `struct DeviceState`, `fn fixups`, `fn commit`, `fn mark_unknown_after`, `fn barrier_on`, `fresh_dirty`, `struct Submission`, `struct Inflight`, `last_use`, `fn retire`, `scratch_pool`, `patch_pool`, `fn wait_idle`, `fn flush`, `impl Drop for`, `fn hung_list`, `struct Lost`, `fn assemble`, `fn push_recent`, `enum Built`, `struct AccelList`, `fn bind_tiles_submit`, `fn present`).
  - The code wins over this plan: adapt and say so.
  - Every test asserts only what its input can produce. Overlap is never asserted by a correctness test; Task 10 measures it. A cross-queue property that only a race could show is tested on the fake backend only.
  - The tracker's queue records never take part in `State`'s `PartialEq` (spec §4.2), or barrier emission changes with one queue.
  - Nothing under the device-state lock waits for the GPU (spec §4.9).
  - Metal compiles only on the Mac.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/types.rs` | `QueueKind`; `Capabilities::{async_compute, copy_queue, copy_timestamps}`. |
| `crates/compushady/src/queue.rs` (new) | `Queue`, `Device::{queue, create_command_list_for, wait_idle}`, `Queue::wait`'s stored waits, the kind table. |
| `crates/compushady/src/command_list.rs` | The list's kind; kind checks in each recording call; `submit_with` routes by kind, takes the waits, runs the transition list; `DescriptorHeap::track` under the lock. |
| `crates/compushady/src/tracker.rs` | The per-(key, sub) queue records beside `State`; `latest`, stored waits and fresh-dirty per queue; `fixups` returns waits; `commit` updates records and cleans dirt per queue. |
| `crates/compushady/src/accel.rs` | `Built::Tlas` keeps the BLASes' keys and resources; TLAS uses add BLAS uses. |
| `crates/compushady/src/lib.rs` | `Swapchain::present` records its read; `bind_tiles_submit` under the device-state lock, recording a main-queue write. |
| `crates/compushady/src/fence.rs` | `Fence` carries its physical queue; `WaitStats` per queue; doc change. |
| `crates/compushady/src/stamps.rs` (new) | `Stamps` (`[AtomicU64; QUEUES]`, `fetch_max` per queue, `done(&completed)`), shared by the backends. |
| `crates/compushady/src/recorded.rs` | `create_reusable_command_list_for`, `Queue::submit_recorded`. |
| `crates/compushady/src/lost.rs` | Per-queue order, `by_number` per queue, `MAX_IN_FLIGHT` per queue, the queue in the report. |
| `crates/compushady/src/timestamps.rs` | `Queue::timestamp_period_ns`; slots as tracker keys. |
| `crates/compushady/src/backend/mod.rs` | `QueueImpl` (`decays_to_common`); `DeviceImpl::{queue, completed, cross_queue, wait_idle_all}`; `FenceImpl::point`; `CommandListImplDesc::kind`; `submit` gets waits. |
| `crates/compushady/src/backend/{d3d12,vulkan,metal,wgpu}/` | Per-queue bookkeeping and destructors (Task 2); queues (Tasks 4–6). |
| `crates/compushady/tests/queues.rs` (new) | Integration tests. |
| `crates/compushady-capi/src/lib.rs`, `python/compushady/{_native,__init__}.py`, `test/test_queues.py` (new), `crates/compushady-wasm/src/lib.rs`, `js/compushady.{js,d.ts}`, `js/test/tests.js` | Front ends (Task 9). |
| `README.md`, `crates/compushady/README.md`, `js/README.md`, the spec, the interop spec's §9 line | Docs (Task 10). |

---

### Task 1: Research spikes (no commits): done

**Done 2026-12-03.** Report: `C:\Users\rober\compushady\.superpowers\sdd\2026-12-02-async-queues\task-1-report.md`; raw outputs in `X:\cs-aq-spike\results\`. Its amendments A1–A9 are folded into the spec (spec §12) and into Tasks 3–7 and 10 below. In short:
- every backend overlaps, so the capabilities stay true;
- `CONCURRENT` costs under 5%, so spec Q3 stays closed;
- depth and stencil copies stay main only;
- `WriteBufferImmediate` works on COMPUTE and COPY lists;
- D3D12 COPY lists record no transitions of persistent textures and no first-use transitions (in-list ordering ruled after Task 4 Step 1b, spec §12), and compute lists leave the first use of buffers and simultaneous-access textures to implicit promotion (option (b));
- Vulkan family selection changes for MoltenVK, video and optical-flow families, and transfer granularity.

In scratch crates under `X:/cs-aq-spike` (and the remotes' scratch dirs), with native code against each API, not through compushady.

- [x] **Step 1: Families and queues.** Print every queue family and its flags, queue count, supported pipeline stages, `timestampValidBits` and `minImageTransferGranularity`: Windows Vulkan (RTX 3070), Linux (RX 6650 XT), MoltenVK. Note whether a transfer-only family exists by default and how many queues the graphics family has (spec §6.2's copy fallbacks). On D3D12, `OPTIONS3.CopyQueueTimestampQueriesSupported`, and each queue type's `GetTimestampFrequency`.
- [x] **Step 2: Overlap.** On D3D12, Vulkan (Windows and Linux) and Metal, time each workload alone and with the second queue, with timestamps on both queues and wall-clock:
  1. a 10 ms ray-query compute dispatch on the main queue, plus a TLAS rebuild of 10,000 instances on the compute queue (the rebuild reads BLASes the dispatch doesn't refit; with refits, use two BLAS/TLAS pairs, spec §4.5);
  2. the same dispatch plus a 256 MB buffer upload on the copy queue;
  3. two independent 5 ms compute dispatches, one per queue.

  Record the speedup of each. A backend where nothing overlaps gets its capability set false in the spec.
- [x] **Step 3: `CONCURRENT` cost (spec Q3).** On the RX 6650 XT and the RTX 3070, a 4K `R8G8B8A8` storage texture written and sampled by a compute pass, created `EXCLUSIVE` and then `CONCURRENT` across two families. Record the time of each. More than 5% slower on either machine reopens spec Q3.
- [x] **Step 4: Clock calibration.** D3D12 `GetClockCalibration` on the direct and compute queues, sampled 100 times over 10 s: record the drift between them. On Vulkan, `VK_EXT_calibrated_timestamps` if present.
- [x] **Step 5: D3D12 probes** with the debug layer and GPU-based validation: `CopyTextureRegion` of a depth texture (texture↔texture and buffer↔texture) on COMPUTE and COPY lists; `WriteBufferImmediate` on a COPY list; a buffer implicitly promoted to different read states on the DIRECT and COMPUTE queues at once. Record what each layer says.
- [x] **Step 6: Metal.** Confirm that `MTLSharedEvent` waits order two queues (a buffer written on queue A and read on queue B, 1,000 iterations, checked), and that the device-wide `MTLFence` doesn't (with the debug layer on, record what it says).
- [x] **Step 7: Report** the tables, and the spec amendments the findings force (capabilities, spec Q3, Q8, §5's `WriteBufferImmediate` rule). Stop: the spec is amended and approved before Task 2.

---

### Task 2: Per-queue bookkeeping, one queue

**Files:** `stamps.rs` (new); `fence.rs`; `lost.rs`; `command_list.rs` (`track`); `backend/mod.rs`; the four backends' fence, retire, pool, `last_use` and `Drop` code.

No behaviour change: there is one physical queue, index 0.

- [ ] **Step 0: Record the baseline** at the branch point: the full gate, with `NEW=""`.
- [ ] **Step 1: Failing unit tests** for `Stamps`: `fetch_max` per queue; `done` only when every used queue's completed value passes its stamp; an unused queue (stamp 0) never blocks.
- [ ] **Step 2: Implement `Stamps`** and replace each single-value stamp and single-queue wait with a per-queue one:
  - D3D12 stamps: `D3d12BindingVersion.last_use`, `TablePage.last_use`, the `pending`/`garbage` lists, `TablePage::take`'s completed-value scan and `free_table`'s `swept` counter.
  - Vulkan stamps: the descriptor set pool's `last_use`/`used_until`; `SetPool::drop` waits for its stamp on every queue.
  - Destructors (spec §4.4): `Logical` gains `wait_idle_all()` (Vulkan) and `flush_all()` (D3D12), waiting for each queue's last signalled value. They replace the waits in `VulkanResource::drop`, `VulkanAccelerationStructure::drop`, `VulkanCompute::drop`, `VulkanDescriptorHeap::drop`, `D3d12Compute::drop`, `D3d12AccelerationStructure::drop`, D3D12 `Logical::drop` and D3D12 `bind_tile`. Search `impl Drop for` and `fn bind_tile` in both backends for any other `wait_idle`/`flush` and list them in the report.
  - `PendingBlases::apply` collects the BLASes it releases; they drop after `drop(state)` (spec §4.9).
  - `DescriptorHeap.track` keeps one fence per queue, and `h.track(&fence)` moves under the device-state lock in `submit_with` (M-3).
  - Metal: nothing (its scratch tickets are command buffers checked by status).
- [ ] **Step 3: Per-queue pools and fence values.** Move D3D12 `Submission`, `scratch_pool` and `patch_pool`, and Vulkan `Inflight` (with its fence, semaphore, `pending`, `free`, `lists_pending`, `graveyard` and `sparse_wait`) and scratch pool, into a per-queue struct, with one instance. `Fence` carries its physical queue index. `WaitStats` is per queue. Add `FenceImpl::point() -> Option<(QueueIndex, u64)>` and `DeviceImpl::completed(QueueIndex) -> u64` on every backend (Metal: a submission counter per queue, completed from the command buffers' completion handlers; the shared event replaces it in Task 6). `lost.rs` keeps its order per queue (one queue).
- [ ] **Step 4: Run** the unit tests, then the full gate: every count equals the baseline. Commit (`Track lifetimes per queue`).

---

### Task 3: Core API and cross-queue hazards

**Files:** `types.rs`, `queue.rs` (new), `command_list.rs`, `tracker.rs`, `accel.rs`, `lib.rs`, `fence.rs`, `backend/mod.rs`, the fake backend, an existing ray tracing test file.

- [ ] **Step 1: Failing unit tests** (fake backend; it records the waits each submit gets, can give a device one, two or three physical queues, can answer `cross_queue` and `decays_to_common` per test, and counts transition lists):
  - `kind_table`: every refused operation of spec §3.2 on compute and copy lists returns `Error::Value` and the list stays usable, including depth and stencil copies on both, and a buffer↔texture copy at an offset not a multiple of 4 on copy lists. `CommandList::clear` is the `Rasterizer` clear (main only); there is no other clear to test.
  - `wrong_queue`: a compute list given to `Queue::submit` of the copy or the main queue is `Error::Value`.
  - `device_submit_routes_by_kind`: `Device::submit` of a compute list runs on the compute queue.
  - `write_then_read_waits`: written on compute, read on main: one wait for compute's value.
  - `read_then_write_in_one_list_waits_for_readers`: a buffer read on the copy queue (in flight), then a compute list that reads and later writes it: one wait for the copy queue's read.
  - `read_then_write_waits`, `read_then_read_does_not`, `read_then_read_with_differing_states_waits` (`cross_queue` answers `Differs`).
  - `reader_in_flight_is_asked` (spec §4.3, Task 1 A2): read on compute, then on main, then on main again, with the compute read not known complete: `cross_queue` is asked for the second main read although its holder is main, and when it answers `Differs` the list waits for compute.
  - `two_readers_then_writer_waits_for_both`: read on main and on copy, written on compute: waits for both.
  - `heap_pipeline_on_compute_then_main_waits`: a heap or bindless pipeline on compute, then a main list using a resource it could reach (known to the device, and never seen): waits for compute.
  - `full_on_compute_does_not_clean_main`: main runs a heap pipeline (dirt on main), compute submits a list with a leading full barrier, then main uses the resource: its full barrier is still there.
  - `barrier_then_other_queue_waits`: `barrier()` on a key in a compute list, then a main use waits.
  - `present_after_compute_write_waits`.
  - `sparse_bind_then_compute_use_waits`: `bind_tiles_submit`, then a compute list using the resource waits for the bind's main value.
  - `refit_after_trace_through_tlas_waits`: main traces through a TLAS; a compute list refits one of its BLASes: waits for main.
  - `tlas_rebuilt_since_recording_is_refused`: the case of spec §4.5's last bullet.
  - `transition_list_runs_on_main`: with `cross_queue` answering `Transition`, the core submits a list on main that waits for the last users, and the target list waits for it; `transition_list_count` rises by one.
  - `copy_decay_sets_common`: with `decays_to_common`, a texture used on copy is `COMMON` in the device state afterwards.
  - `waits_collapse`: three buffers written in three compute submissions, read in one main list: one wait, for the highest value.
  - `known_done_needs_no_wait`: the compute fence waited on the host first: no wait.
  - `aliased_queue_needs_no_wait`: with no extra queues, the same sequences give no waits and run in order, and barriers equal the one-queue baseline.
  - `queue_wait_is_stored`: `Queue::wait` on main of a compute fence adds the wait to the next main submission only; on an aliased queue, and with a `SignaledFence`, it is a no-op; a fence of another device is `Error::Value`.
  - `fence_covers_its_queue`: a main fence doesn't report a later compute submission done.
  - `wait_idle_waits_for_every_queue`.
- [ ] **Step 2: Implement** `QueueKind`, `Queue`, `CommandList::kind`, `create_command_list_for`, `wait_idle`, `Queue::wait` (stored per queue in `DeviceState`, consumed by the next list submission on that queue) and `Device::submit` routing by kind. `CommandListImplDesc` gains `kind`. `DeviceImpl::queue(kind)` defaults to `None` (aliased, physical index 0). The kind checks of spec §3.2 run before the tracker moves.
- [ ] **Step 3: Tracker.** Per spec §4.2:
  - the per-(key, sub) records (`write`, `reads`, `holder`) in a map beside `states`, split whole or per subresource like `Entry`, never inside `State`;
  - `latest`, stored waits and the fresh-dirty flag per queue;
  - `fixups` returns `Vec<(queue, value)>` waits next to the barriers, by the rules of spec §4.2 (dirty, forced, fresh-dirty, `leading_full`, fenced operations and the present list wait for every other queue), and the `holder` in each barrier's `before` side;
  - `commit` updates the records and cleans dirt per queue;
  - `cross_queue` (default `Same`) and `QueueImpl::decays_to_common` (default false) hooks; the transition list submitted on main when the hook says `Transition`, and the hidden `Device::transition_list_count()`. `cross_queue` takes the receiving backend list (`&dyn CommandListImpl`, spec §4.3), and the core asks it for a read first use whose `holder` is another queue or that another queue read since the last write at a value above its `completed`.
- [ ] **Step 4: Present and sparse.** `Swapchain::present`'s `finish` records a read of the texture on main. `bind_tiles_submit` takes the device-state lock around the backend bind and records a write at `(main, value)` from the fence's `point()`.
- [ ] **Step 5: BLASes through TLASes** (spec §4.5). `Built::Tlas` keeps the BLASes' tracker keys and `Arc<dyn ResourceImpl>`. Every TLAS use (bound TLAS, or `AccelRead` in a TLAS build) adds `AccelRead` uses of the BLASes of its last build (`AccelList::built`, else `AccelState::submitted`), deduplicated per list. At submit, a TLAS rebuilt since recording adds its new BLASes to the fix-ups, and the refit case of spec §4.5 is refused. Add an integration test in an existing ray tracing test file: a trace through a TLAS, then a refit of one of its BLASes, in one list, checked by the hit position, under Vulkan synchronization validation (no SYNC-HAZARD). List in the report every existing test whose barrier count changes.
- [ ] **Step 6: Capabilities.** The three fields, `false` in every literal.
- [ ] **Step 7: Run** the unit tests, then the full gate: unchanged except the new tests and the barrier counts Step 5 lists. Commit (`Add queues to the core`).

---

### Task 4: D3D12

**Files:** `backend/d3d12/mod.rs`, `backend/d3d12/command_list.rs`, `backend/d3d12/resource.rs`, `tests/queues.rs` (new).

- [ ] **Step 1: Failing integration tests** (`devices()` and `clean()` copied from an existing test file; skip on the capability, `println!("skipped: …")`; overlap never asserted). The same tests run on every backend (aliased where the capability is false), so later tasks only add backends:
  - `compute_writes_main_reads`: 200 iterations submitted back to back with no host wait; the compute queue's writer is slow (about 1 ms of work, writing `i` last); the main queue copies it to a readback buffer; each iteration's value is checked after the loop.
  - `main_writes_compute_reads`: the reverse, with the same shape.
  - `copy_upload_then_dispatch`: 64 MB uploaded on the copy queue, summed by a dispatch on the main queue.
  - `refit_ping_pong`: two BLAS and TLAS pairs; each frame, the compute queue refits one pair and rebuilds its TLAS while the main queue traces the other, then they swap; the hit positions are checked every frame (spec §4.5).
  - `drop_while_in_flight`: a long compute-queue dispatch writes a buffer; its fence, then the buffer, are dropped at once; main-queue work runs after. No device loss; clean under validation.
  - `draw_read_then_compute_write`: a buffer read by a draw on main (vertex input), then written on the compute queue, then read back (Vulkan stage masks, spec §6.2).
  - `depth_to_compute`: a depth texture rendered on main, then sampled by a dispatch on the compute queue; values checked; on D3D12 `transition_list_count` rises.
  - `planar_upload_on_copy`: a planar texture sampled on main, then uploaded on the copy queue, then sampled on main; values checked; on D3D12 `transition_list_count` rises, and the copy list records no transition (the texture stays in COMMON, spec §6.1).
  - `concurrent_reads` (Task 1 A2): a buffer and a colour (simultaneous-access) texture read by a slow dispatch on main and by one on the compute queue, submitted back to back with no host wait; then a compute list that reads them and then writes them (an in-list transition, so it waits for main). Values checked; on D3D12 no ERROR 1047. This is the first run of the simultaneous-access texture case, which Task 1 only inferred.
  - `copy_list_uploads` (Task 1 A1): on the copy queue, uploads to a colour texture, a planar texture and a buffer, and a buffer copied into and then out of in one copy list; then read on main. Values checked; on D3D12 no ERROR 1334.
  - `wait_idle_drains`: work on every queue, then `wait_idle`: every fence is done.
- [ ] **Step 1b: Probe the open COPY-list cases** (spec §6.1, "Open, for Task 4"), with the debug layer and with GPU-based validation, in a scratch test like Task 1's: a buffer and a persistent texture copied into and then out of in one COPY list with no transition between the copies, and a copy within one buffer through a temporary. Record what orders them (no barrier, a null UAV or aliasing barrier, or splitting the list into two `ExecuteCommandLists`) and what each layer says. Report it before Step 3, and the controller rules on it; until then those two cases are not implemented on COPY lists. **Done 2026-12-03; ruled option R** (spec §6.1, §12).
- [ ] **Step 2: Queues.** COMPUTE and COPY `ID3D12CommandQueue`s, each with its fence and per-queue `Submission`, scratch and patch pools. Allocators and lists of the matching type. `queue(kind)` returns them; the capabilities are true; `copy_timestamps` from `OPTIONS3`; `completed` and `point` per queue.
- [ ] **Step 3: States per list type** (spec §6.1, Task 1 A1 and A2). The state mapping (`single_state`, `translate` and `prefix` in `d3d12/command_list.rs`) takes the list type:
  - DIRECT: as today.
  - COMPUTE: shader reads map to `NON_PIXEL_SHADER_RESOURCE` (plus `VERTEX_AND_CONSTANT_BUFFER` on buffers). `prefix` records no COMMON→state transition for decaying resources (buffers and simultaneous-access textures) in any segment, except `pinned` buffers: their first use is left to implicit promotion. `translate`'s in-list transitions stay.
  - COPY (ruling after Step 1b, spec §6.1): buffers and simultaneous-access textures map copy accesses to COPY_SOURCE/COPY_DEST, get no `prefix` (first-use) transition, and keep `translate`'s in-list transitions; a copy within one buffer uses the promoted sequence (no `pinned` prefix). Persistent textures stay in COMMON, and an in-list hazard on one splits the segment (`split()`). The fix-ups of a copy list record nothing. No null UAV or aliasing barriers. Check whether two copies into the same destination get a barrier (they overlap on the copy queue) and test it.

  A `before` from the device is mapped with its `holder`'s list type. Each list keeps the set of decaying resources it records an explicit transition of (a prefix transition, a `pinned` buffer, an in-list transition), for `cross_queue`.
- [ ] **Step 4: Hooks.** `cross_queue` (spec §6.1): for persistent textures `Transition` / `Differs` / `Same` by the mapped states, with `Transition` for any state but COMMON on a COPY target; for decaying resources `Differs` when the receiving list's set (Step 3) holds the resource, else `Same`. `decays_to_common` true for the COPY queue. The transition list recorded on a DIRECT list moving the subresources to COMMON; on a COPY target that COMMON is final. `WriteBufferImmediateSupportFlags` read at device creation: a resolve of unwritten slots on a list type without its bit is `Error::Value` (spec §3.2 note 3; the rest of the rule is Task 7's).
- [ ] **Step 5: Waits.** `ID3D12CommandQueue::Wait(fence, value)` for each wait before `ExecuteCommandLists`.
- [ ] **Step 6: Run** `queues` on D3D12 with and without `COMPUSHADY_TEST_DEBUG=1` (no D3D12 ERROR or CORRUPTION lines; ERROR 1047, 1334 and 537 come from the CPU-side debug layer, so this run catches them), and once more with `COMPUSHADY_SYNC_VALIDATION=1` added (GPU-based validation: it checks the states, including the implicit promotion of simultaneous-access textures on COMPUTE lists, but serialises the queues, so it can't show races; Task 1 A8). Then the full gate. Commit (`Compute and copy queues on D3D12`).

---

### Task 5: Vulkan

**Files:** `backend/vulkan/mod.rs`, `backend/vulkan/command_list.rs`, `backend/vulkan/resource.rs`, `backend/vulkan/raytracing.rs`.

- [ ] **Step 1: Families** (spec §6.2, Task 1 A6). Compute: a compute-only family; else a second queue of the main family; else a queue of another family with COMPUTE; else aliased. Copy: a transfer-only family (TRANSFER without GRAPHICS, COMPUTE, VIDEO_DECODE, VIDEO_ENCODE or OPTICAL_FLOW_NV) whose `minImageTransferGranularity` is (1,1,1); else another queue of the compute family in use; else another queue of the main family; else a queue of another unused family with GRAPHICS or COMPUTE; else the compute queue itself (copy maps to compute's physical index); else aliased. Without timeline semaphores, both alias. Request the queues at device creation. A unit test of the selection function against the three family tables of Task 1's report §1 expects: RTX 3070 compute = family 2, copy = family 1; RADV (with and without the `transfer_queue` family) compute = family 1 queue 0, copy = family 1 queue 1; MoltenVK compute = family 1, copy = family 2. Run `queues` on MoltenVK too (Task 6 Step 3), where both extra queues now exist.
- [ ] **Step 2: Sync and locks.** One timeline semaphore per queue; waits go into each submit's `VkSubmitInfo` with `TimelineSemaphoreSubmitInfo`, wait stage `ALL_COMMANDS` (no synchronization2). Per-queue command pools. One mutex per `VkQueue` in place of the `cmd` mutex's queue role, with the order device state → queue → `inflight`; `wait_idle_all` takes them in index order. `with_vulkan_queue_lock` stays main's.
- [ ] **Step 3: Sharing.** With a second family in use, buffers, images and acceleration-structure buffers are created `CONCURRENT` across the families in use (every `SharingMode::EXCLUSIVE` site found by symbol). Task 1 kept spec Q3 closed (under 5%).
- [ ] **Step 4: Barrier stages** (spec §6.2): drop source stages that ran on another queue; mask source and destination stages to the family's supported stages, derived from the family's queue flags (Vulkan has no per-family stage query; Task 1 A7); `ALL_COMMANDS` when a mask empties.
- [ ] **Step 5: Copies and queries.** No granularity refusal: Step 1 only puts the copy queue on a family with a (1,1,1) `minImageTransferGranularity`, and device creation asserts it (Task 1 A6). `copy_timestamps` false when the copy queue is on a transfer-only family, else from the family's `timestampValidBits`.
- [ ] **Step 6: Run** `queues` on Windows and Linux Vulkan with and without `COMPUSHADY_TEST_DEBUG=1` (no VUID or SYNC-HAZARD lines; synchronization validation on), then the full gate. Commit (`Compute and copy queues on Vulkan`).

---

### Task 6: Metal and wgpu

**Files:** `backend/metal/mod.rs`, `backend/metal/command_list.rs`, `backend/wgpu/mod.rs`.

- [ ] **Step 1: Metal queues.** Two more `MTLCommandQueue`s, each with an `MTLSharedEvent` and a counter, and its own `MTLFence` for untracked resources (spec §6.3). Waits are `encodeWaitForEvent` on a list's first command buffer, before its first encoder; the signal goes on its last command buffer, with no encoder open. `completed` reads `signaledValue`. `push_recent` keeps one ring per queue.
- [ ] **Step 2: wgpu.** Nothing to add: confirm the tests pass aliased and that the kind checks fire.
- [ ] **Step 3: Run** `queues` on the Mac (Metal with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, MoltenVK, wgpu) and on wgpu everywhere, then the full gate. The Metal run without validation layers is the one that matters for cross-queue order: the API validation layer doesn't report cross-queue `MTLFence` misuse, and shader validation hides most races (Task 1 A8), so the ping-pong tests' value checks are the proof. Commit (`Compute and copy queues on Metal and wgpu`).

---

### Task 7: Timestamps and device-lost reports

**Files:** `timestamps.rs`, `tracker.rs`, `command_list.rs`, `lost.rs`, `backend/d3d12/mod.rs` and `command_list.rs` (copy heap), `backend/vulkan/mod.rs` (`hung_list`, NV checkpoints), the C API's report struct.

- [ ] **Step 1: Failing tests:**
  - `timestamps_on_each_queue`: a pair of timestamps around a dispatch on the compute queue and around a copy on the copy queue (if `copy_timestamps`), resolved on the main queue and converted with `Queue::timestamp_period_ns`; each interval is positive and under 1 s.
  - `resolve_on_main_waits_for_compute_write` (fake backend): the resolve's list gets a wait for the compute list that wrote the slot.
  - `write_on_two_queues_is_ordered` (fake backend): a slot written on compute, then on copy: the second waits.
  - `timestamp_period_is_zero_without_timestamps`: `Queue::timestamp_period_ns` is 0.0 on a copy queue without `copy_timestamps`.
  - `resolve_unwritten_on_copy`: a resolve on a copy list (if `copy_timestamps`) of a range with written and unwritten slots: the unwritten ones read 0 (`WriteBufferImmediate` on a COPY list, destination left in COMMON on D3D12); no D3D12 errors under the debug layer.
  - `resolve_copy_slots_on_main`: slots written on the copy queue, resolved on the main queue; on D3D12 this resolves the `COPY_QUEUE_TIMESTAMP` heap on a DIRECT list, which Task 1 didn't check. If the debug layer refuses it, report it and stop for a ruling.
  - `lost_report_names_the_queue` and `lost_picks_one_candidate_per_queue` (fake backend, `lose_on_submit`).
- [ ] **Step 2: Implement:**
  - slots as tracker keys (one subresource per slot), waits only, their barriers dropped (spec §5);
  - D3D12: the lazily created `COPY_QUEUE_TIMESTAMP` heap, the per-slot heap tag, resolves split by heap. `WriteBufferImmediate` (Task 1 A4) is allowed on every list type: the resolve of unwritten slots is `Error::Value` only on a list type whose `WriteBufferImmediateSupportFlags` bit is missing (the check Task 4 Step 4 added). On a copy list the resolve's destination stays in COMMON and no transition is recorded (spec §6.1); the comment "the destination is in COPY_DEST" (`d3d12/command_list.rs:1052`) is updated;
  - per-queue periods (D3D12 per-queue `GetTimestampFrequency`, 1 GHz on every queue of the RTX 3070; Vulkan: the one `timestampPeriod`, 0.0 on a transfer-only copy family), as `f64`, 0.0 where the queue's lists can't write timestamps. The docs keep cross-queue tick comparisons approximate (spec §5: within a couple of µs on D3D12, one clock on Vulkan and Metal);
  - lost reports: `by_number` per queue, one candidate per queue, `MAX_IN_FLIGHT` per queue, the queue of each list, `hung_list` and NV checkpoints per queue; the C report struct gains the queue.
- [ ] **Step 3: Run**, with the validation runs, then the full gate. Commit (`Timestamps and lost reports per queue`).

---

### Task 8: Reusable lists on queues

**Files:** `recorded.rs` (`create_reusable_command_list`, `submit_recorded`), `queue.rs`, the D3D12 and Vulkan recorded-list code.

- [ ] **Step 1: Failing tests:**
  - a recorded compute list (`create_reusable_command_list_for(QueueKind::Compute)`) alternated between submissions 100 times on the compute queue while the main queue reads its output each time, values checked, on D3D12 with and without the debug layer;
  - a recorded list given to `Queue::submit_recorded` of the wrong queue is `Error::Value`; `Device::submit_recorded` routes by kind.
- [ ] **Step 2: Implement** `Device::create_reusable_command_list_for(kind)` (D3D12 allocators of the matching type, the matching Vulkan family's pool), `Queue::submit_recorded` and `submit_recorded_async`, and routing in `Device::submit_recorded`. D3D12 `NativeCopy.last`, `release_after` and `D3d12Recorded::ready` use the copy's queue index and completed value; the full-barrier rule's submission number is per queue. The wait for a busy copy moves before the device-state lock, retrying if the copy was taken meanwhile.
- [ ] **Step 3: Run**, then the full gate. Commit (`Recorded lists on every queue`).

---

### Task 9: Front ends

**Files:** `crates/compushady-capi/src/lib.rs`, `python/compushady/{_native,__init__}.py`, `test/test_queues.py` (new), `crates/compushady-wasm/src/lib.rs`, `js/compushady.{js,d.ts}`, `js/test/tests.js`.

- [ ] **Step 0: Capabilities query.** If the int64-atomics plan hasn't added it, add it as its review's ruling I-7 says (`compushady_device_get_capabilities`, `Device.capabilities`, `device.capabilities`). Add the three fields.
- [ ] **Step 1: C:** the functions and values of spec §8 (`CompushadyQueueKind` 0/1/2, the `CompushadyQueue` handle with `compushady_queue_free`, `compushady_queue_submit_recorded`, `compushady_device_create_command_list_for`, `compushady_device_create_reusable_command_list_for`, `compushady_device_wait_idle`); `compushady_device_submit` routes by kind; the one-shot `*_submit` helpers stay main. A capi test that writes on the compute queue and reads on the main queue.
- [ ] **Step 2: Python:** `QueueKind`, `CommandList(device, kind=QueueKind.MAIN)` (its `submit()` routes through `device.submit`), the reusable-list constructor's `kind=`, `Device.queue`, `Queue.submit`/`submit_async`/`wait`/`kind`/`timestamp_period_ns`, `Device.wait_idle`, the capabilities; `test_queues.py` mirrors the Rust ping-pong test (`compute_writes_main_reads`).
- [ ] **Step 3: JS:** `device.createCommandList(kind?)` (its `submit()` routes), the reusable creation's kind, `device.queue(kind)`, `queue.submit`/`wait`, `device.waitIdle()`, the capabilities; a test in `js/test/tests.js` that passes aliased on WebGPU.
- [ ] **Step 4: Run** capi, Python on every machine and backend, the JS suite in the browser pane, then the full gate. Commit (`Queues in the C API, Python and JS`).

---

### Task 10: Measurement, docs, spec errata, the full gate

- [ ] **Step 1: Measure** Task 1's three workloads through compushady on every machine, and the STRATA demo with the TLAS rebuild and mover refits moved to the compute queue on two alternating BLAS/TLAS pairs (128 cameras at 256×256). Record the speedups next to Task 1's native numbers (spec §1; the report's §2 table).
- [ ] **Step 2: Docs:** the READMEs (queues, kinds, aliasing, `Device::submit` routing, the `Fence` change, `wait_idle`, destruction waiting for every queue, ping-pong pairs for refits, and Task 1 A9's expectations: uploads on the copy queue are the big win on discrete GPUs and none on Apple Silicon; a small compute-queue job against a long main-queue dispatch is time-sliced and finishes with it, never promised earlier), the interop spec's §9 line on extra queues (spec §11), and the spec's Errata with everything that differs from it.
- [ ] **Step 3: The full gate** on every machine, with the validation runs. Commit (`Document queues`).

---

## Spec coverage

| Spec section | Task |
|---|---|
| §3.1 Queues, `Device::submit` routing, `Queue::wait` | 3 |
| §3.2 kinds (depth copies, copy offsets) | 3; Vulkan granularity guaranteed by family choice 5; `WriteBufferImmediate` bit 4, 7 |
| §3.3 capabilities | 3, 4–6, 9 |
| §4.1 order, fences, physical indices, `point`/`completed`, `wait_idle` | 2, 3 |
| §4.2 records, waits, per-queue dirt, sparse binds | 3 |
| §4.3 barriers, `cross_queue`, transition list, copy decay | 3 (core, the receiving list and the in-flight reader rule), 4 (D3D12, option (b)), 5 (Vulkan stages) |
| §4.4 lifetimes and destruction | 2; drop test 4 |
| §4.5 acceleration structures (BLAS uses, ping-pong) | 3, 4 |
| §4.6 reusable lists | 8 |
| §4.7 presenting | 3 |
| §4.8 errors | 3, 8 |
| §4.9 locks | 2 (`apply`, `track`), 5 (Vulkan mutexes), 8 (copy wait) |
| §5 timestamps | 7 |
| §6.1–6.4 backends | 4, 5, 6 |
| §7 lost reports | 2, 7 |
| §8 front ends | 9 |
| §9 testing | 1, every task, 10 |
| §11 compatibility, interop | 7 (report ABI), 10 |
| §12 errata from Task 1 | 1 (done); A1–A2 4, A3 3, A4 4 and 7, A6–A7 5, A8 4–6, A9 10 |

## Self-review notes

- Task 2 is the riskiest: it touches every lifetime path and destructor with no new behaviour to test. The full gate, including the device-loss and reusable-list suites, is its only safety net, so it runs on every machine before any queue exists. Task 4's `drop_while_in_flight` is the first test that can catch a destructor still waiting for main only.
- The tests never assert overlap: correctness tests pass aliased. Overlap is measured in Tasks 1 and 10 only. Cross-queue fence independence is a fake-backend test only.
- Task 3's TLAS→BLAS uses change barriers on one queue where a list traces and then builds or refits through the same TLAS. That is a fix (Vulkan's refit barrier missed the trace's stages); the Task 3 report lists the affected counts.
- Swapchains stay on the main queue (spec §4.7). Task 3 only records the present's read and relies on its leading full barrier for the waits.
- Sparse binding stays on the main queue (spec §2). `bind_tiles_submit` records a main-queue write under the device-state lock, so a use on any queue waits for it (Task 3 `sparse_bind_then_compute_use_waits`).
