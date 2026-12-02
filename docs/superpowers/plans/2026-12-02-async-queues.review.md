# Review: async compute and copy queues (2026-12-02)

Spec: `docs/superpowers/specs/2026-12-02-async-queues-design.md` (draft, uncommitted).
Plan: `docs/superpowers/plans/2026-12-02-async-queues.md` (uncommitted, on `main` f39de5f).
Code read (`main`): `crates/compushady/src/` `command_list.rs`, `tracker.rs`, `fence.rs`, `lost.rs`, `accel.rs`, `heap.rs`, `timestamps.rs`, `lib.rs`, `backend/mod.rs`, `backend/d3d12/{mod,command_list,compute,raytracing,resource,swapchain}.rs`, `backend/vulkan/{mod,command_list,compute,resource,raytracing,heap}.rs`, `backend/metal/{mod,command_list}.rs`; `crates/compushady-capi/src/lib.rs`, `python/compushady/__init__.py`, `js/compushady.d.ts`. From branch `reusable-lists`: `backend/d3d12/command_list.rs` (`NativeCopy`, `D3d12Recorded`), `recorded.rs`, `backend/mod.rs`. Specs: command lists, interop, ray tracing, reusable command lists.

**Counts: 4 blocking, 9 important, 14 minor.**

## Summary

The spec has the right shape: per-queue timelines, automatic waits from the tracker, and aliasing where there is no overlap. Several of its code claims hold:

- the three single-queue sites it cites (`d3d12/mod.rs:575`, `vulkan/mod.rs:730-743`, `metal/mod.rs:594`);
- the D3D12 decay comment (`d3d12/command_list.rs:13-22`);
- Vulkan's reset-before-write (`vulkan/command_list.rs:591`);
- the binary-fence fallback (`vulkan/mod.rs:1244`).

What it says about the tracker, D3D12 states, Vulkan non-graphics families and lifetimes does not match the code or the APIs:

1. **The tracker's state can't produce the waits as specified (B-1).**
   - One "(queue, value) of the last conflicting access" can't express "a write waits for every queue that read since the last write".
   - Nothing says what full barriers, dirty marks, heap or bindless pipelines, `barrier()` and the present list wait for.
   - `commit` cleans dirt device-wide after a full barrier that ordered only its own queue.
2. **D3D12 COMPUTE and COPY lists can't use compushady's state mapping (B-2).** Every shader read is `ALL_SHADER_RESOURCE`, which includes `PIXEL_SHADER_RESOURCE`, and buffers add `VERTEX_AND_CONSTANT_BUFFER`. COMPUTE lists can't name the pixel state and COPY lists can't name either. Copy-queue use also decays persistent textures to COMMON, which the tracker doesn't model.
3. **The headline use case races (B-3).** A trace reads its BLASes through the TLAS, and the tracker never sees that read. "Refit on compute while main traces" therefore gets no wait. The spec's own test is that race.
4. **Destruction waits only for the main queue (B-4).** Vulkan resource, acceleration-structure, pipeline and heap `Drop`s call `wait_idle` on the main queue. D3D12 pipelines and acceleration structures `flush` it. Spec §4.3's "every `last_use` becomes `[u64; 3]`" doesn't cover these, and Task 2 doesn't list them.
5. **Vulkan non-graphics families need work the spec doesn't mention (I-1):**
   - barrier stage masks;
   - query reset and copy, which transfer-only queues don't support;
   - depth-aspect buffer↔image copies, which need a graphics queue;
   - buffer offsets, which must be multiples of 4 on transfer-only queues.
6. **Cross-queue timestamps aren't specified enough to build (I-2).** D3D12 copy timestamps need their own heap type. The "slot written on two queues without a wait" check has nothing to compute "without a wait" from.
7. **Sparse binding isn't ordered with the other queues (I-3).**
8. **The D3D12 transition list is defined against the wrong queue (I-4).** Its test uses a colour target, which is simultaneous-access and never needs one.
9. **The front ends' assumed shapes don't exist (I-8).** There is no C or Python capabilities struct, and Python and JS submit from the list object.

## Open questions

| Q | Verdict |
|---|---|
| Spec Q1 automatic waits | **Agree**, but the tracker must keep per-queue reader stamps and treat full, dirty and fenced accesses as "wait for every other queue" (B-1). |
| Spec Q2 alias | Agree. Stamps and fences must be indexed by *physical* queue, with aliased kinds mapped to main (I-6). |
| Spec Q3 `CONCURRENT` | Agree as the starting point. It doesn't remove the non-graphics family rules of I-1. |
| Spec Q4 transition list | Agree with refusing nothing, but the list runs on the DIRECT queue and waits for the last user's queue itself, and it applies to depth, sparse and planar textures only (I-4). The states COMPUTE can't name include every shader read (B-2), not only RENDER_TARGET and DEPTH_WRITE. |
| Spec Q5 one `Timestamps` set | Feasible only with two D3D12 heaps (TIMESTAMP and COPY_QUEUE_TIMESTAMP) and with slots tracked like resources (I-2). |
| Spec Q6 `Device::submit` on main | Agree for main lists. Say what `Device::submit(compute_list)` does: routing by the list's kind is simpler than `Error::Value` (I-8). |
| Plan Q1 after reusable-lists | Agree. Task 8 then needs a kind on reusable lists, which has no API (I-9). |
| Plan Q2 one plan | Agree, if Task 2's list is completed (B-4, M-5). |
| Plan Q4 aliased share main's object | Agree; I-6 says how the indices must work. |
| Plan Q5 transition list placement | **Re-decide** (I-4). "The queue that last used it" can be a queue that can't express the transition. The barrier-count claim is void (M-9). |

---

## Blocking

### B-1. One (queue, value) per resource can't produce the waits; full, dirty and fenced accesses are unspecified

**Spec.** §4.2: "It gains the queue and the fence value of the last access that conflicts with a later one". read→read is not a hazard. Prefix barriers "work as today".

**Plan.** Task 3 Step 3: "`State` gains `(queue, value)`…; `fixups` returns `Vec<(queue, value)>`".

**Code.**

- `State` holds one access and a union of stages (`tracker.rs:170-180`). Reads after a write merge into it (`step`, `tracker.rs:270-279`). With reads on main and on copy since a write, a write on compute must wait for **both** queues; one (queue, value) names one of them.
- Dirty state:
  - `hazard()` is true for any dirty `before` (`tracker.rs:202-204`).
  - Dirt comes from heap and bindless pipelines (`mark_unknown_after`, `command_list.rs:513-515`), `barrier()` (`barrier_on`, `tracker.rs:491-511`) and `bind_tiles` (`lib.rs:896-898`).
  - None of these say which queue the unseen accesses ran on.
  - `fresh_dirty` makes every new key need a full barrier (`tracker.rs:529-534`).
- `commit(…, submitted_with_full)` cleans **every** resource's dirt device-wide (`tracker.rs:558-561`). A full barrier on the compute queue orders nothing on main. A later main list then sees a "clean" resource that the compute queue's heap pipeline wrote, and gets no wait.
- `Swapchain::present`:
  - its list holds only a leading full barrier and `settle` calls, which are not tracked uses (`lib.rs:518-529`, `command_list.rs:1340-1369`);
  - so its fix-ups contain no use of the texture, and a texture last written on the compute queue gets no wait;
  - spec §4.6 discusses "swapchain textures", which don't exist as resources: `present` copies a user texture.
- Adding stamps *inside* `State` changes barrier emission even with one queue:
  - `State` derives `PartialEq`, which `step` (`merged != prev`, `tracker.rs:278`), `widens` (`before != after`, `:211`) and `collapse` (`:289-292`) use;
  - so per-subresource states with different stamps never collapse, and read merges emit extra "changed" barriers;
  - this contradicts Task 2's and Task 3's "gate unchanged".

**Why it matters.** As specified, the core misses read→write waits whenever two other queues read, and it misses every wait for accesses it can't see. These are silent data races, the exact thing Q1 promises to prevent.

**Fix.** Specify the per-(key, sub) record:

- `write: (queue, value)` of the last write or unknown access;
- `reads: [u64; QUEUES]`, the highest value per queue that read since that write;
- both kept **outside** `State`'s equality (a parallel map in `DeviceState`, or excluded from `PartialEq`).

The waits follow from that record:

- a read waits for `write`;
- a write waits for `write` and every non-zero entry of `reads`;
- a dirty, forced or fresh-dirty first use, a `leading_full`, any list containing a fenced operation, and the present list all wait for the latest submitted value of **every other queue**, kept per queue in `DeviceState`.

`commit(with_full)` then cleans only once those waits were added, which the rule above guarantees. The present list waits like a read of the texture: add a tracked `CopySrc` use, or compute the wait from `states_of(key)`. Add fake-backend tests:

- `two_readers_then_writer_waits_for_both`;
- `heap_pipeline_on_compute_then_main_waits`;
- `full_on_compute_does_not_clean_main`;
- `present_after_compute_write_waits`.

### B-2. D3D12: compushady's resource states are invalid on COMPUTE and COPY lists

**Spec.** §4.2: "a COMPUTE list can't transition a texture out of RENDER_TARGET or DEPTH_WRITE, and a COPY list works only from COMMON". §6.1: buffers and simultaneous-access textures "pass between queues with no transition".

**Code.**

- Every shader read maps to `ALL_SHADER_RESOURCE`, plus `VERTEX_AND_CONSTANT_BUFFER` on buffers, whatever the stages (`d3d12/command_list.rs:597-618`, module comment `:7-12`). Index reads map to `INDEX_BUFFER`.
- D3D12 COMPUTE lists accept barriers naming only these states: COMMON, VERTEX_AND_CONSTANT_BUFFER, UNORDERED_ACCESS, NON_PIXEL_SHADER_RESOURCE, INDIRECT_ARGUMENT, COPY_SOURCE, COPY_DEST, RAYTRACING_ACCELERATION_STRUCTURE.
  - `PIXEL_SHADER_RESOURCE`, which is part of `ALL_SHADER_RESOURCE`, is refused there, and so are INDEX_BUFFER, RENDER_TARGET and DEPTH_*.
  - COPY lists accept COMMON, COPY_SOURCE and COPY_DEST only.
  - I am highly confident of both lists (debug-layer "not supported on command list type").
- In-list barriers apply to buffers too. `translate` emits a transition for `Decaying` buffers when the state changes after the first promotion (`:483-516`). A compute list that reads a buffer and then writes it emits `ALL_SHADER_RESOURCE|VERTEX_AND_CONSTANT_BUFFER → UNORDERED_ACCESS`, which a COMPUTE list can't name.
- Simultaneous-access textures get a prefix transition from COMMON to their read state (`prefix`, `:445-457`). That is `ALL_SHADER_RESOURCE` again.
- D3D12 decays **any resource accessed on a copy queue** to COMMON when the ExecuteCommandLists completes, persistent textures included. The `Persistent` class (depth, sparse, planar: `d3d12/resource.rs:309`, `command_list.rs:571-572`) keeps its tracked state across lists. After a copy-queue use the device state says COPY_SOURCE or COPY_DEST while D3D12 says COMMON, so the next main-queue barrier's `StateBefore` is wrong.
- Read→read across queues isn't safe for persistent textures when the read kinds differ.
  - A depth texture sampled on main (`ALL_SHADER_RESOURCE`) and then copied on the compute queue (`COPY_SOURCE`) needs a transition.
  - Under §4.2 that transition happens on the compute queue with no wait, while main may still be reading.
  - A transition is a write of the state: a race.

**Why it matters.** Every compute-queue list that reads and then writes a buffer, or reads a simultaneous-access texture, produces D3D12 debug-layer errors. Task 4's "no D3D12 ERROR lines" can't pass, and the copy-queue decay corrupts later main-queue barriers.

**Fix.** Make the D3D12 state a function of the list's queue type:

- **COMPUTE:** shader reads map to `NON_PIXEL_SHADER_RESOURCE` (plus `VERTEX_AND_CONSTANT_BUFFER` for buffers). A `before` coming from the device state (main's `ALL_SHADER_RESOURCE`) needs that state changed on a DIRECT list first (I-4).
- **COPY:** only COMMON and COPY_*.

The tracker side:

- After a COPY-queue list commits, set every persistent texture it touched to `Access::Common` in the device state (a backend hook, like `settle`).
- In §4.2, define read→read across queues as a hazard whenever the backend state differs. On D3D12 that means persistent textures with a different mapped state. Vulkan, with images always in GENERAL (`vulkan/command_list.rs:262-263`), and Metal have no such case.
- Simplest: a `DeviceImpl::read_states_differ(access, access, resource)` hook that the tracker asks.

Cite the state lists in §6.1.

### B-3. BLASes read through a TLAS are invisible to the tracker; the main use case races

**Spec.** §4.4: "Builds on the compute queue, then tracing on the main queue… gets an automatic wait". §9: "a BLAS refit on the compute queue while the main queue traces the previous version, then traces the refit". Plan Task 4: `refit_on_compute_trace_on_main`.

**Code.**

- A pipeline's uses are its bound resources only (`command_list.rs:411-422`). A TLAS binding is one `AccelRead` of the TLAS; the BLASes it references are not uses.
- `Built::Tlas` keeps the BLASes' `AccelState`, not their tracker keys (`accel.rs:132-135`). The backend keeps the BLAS objects only to keep them alive (`d3d12/raytracing.rs:197-214`).
- So in frame N+1 a refit of BLAS B on the compute queue sees B's device state as the `AccelRead@ACCEL_BUILD` of the TLAS build, on the compute queue. It gets no wait for main's frame-N trace, which reads B through the TLAS.
- This is already wrong within one Vulkan queue. The barrier before a refit takes its source stage from B's last tracked use (`ACCEL_BUILD`, `vulkan/command_list.rs:230-234`), so it doesn't cover the ray queries of an earlier trace in `COMPUTE_SHADER`/`RAY_TRACING_SHADER`. D3D12 is covered by its global UAV barrier (`d3d12/command_list.rs:469-473`).
- "Refit while main traces the previous version" is impossible with in-place refits. The structure being traced is the one being rewritten.

**Why it matters.** The STRATA motivation (§1) is exactly this pattern, and it would corrupt traces or fault. The plan's test either flakes or, if waits serialize it, can't show what it claims.

**Fix.**

- **Tracker:** every use of a TLAS (bound SRV, or `AccelRead` in a build) also adds an `AccelRead` use, in the same stages, of each BLAS of the TLAS's last build: the one recorded earlier in this list (`AccelList::built`), else the submitted one (`AccelState::submitted`). `Built::Tlas` needs the BLASes' resource keys, plus the `Arc<dyn ResourceImpl>` so the list can resolve barriers. A TLAS with thousands of instances makes this costly, so dedupe per list (`kept`) and say so.
- **Spec §4.4:** say this, and say that a refit concurrent with a trace of the same BLAS is serialized by the waits. Overlap needs two BLAS (and TLAS) copies used alternately.
- **Test:** ping-pong two BLAS and TLAS pairs. Assert the hit positions only, never overlap. Add a fake-backend test `refit_after_trace_through_tlas_waits` and a Vulkan in-list test (trace then refit in one list, under SYNC-HAZARD validation).

### B-4. Object destruction waits for the main queue only

**Spec.** §4.3: "Today each backend stamps resources with one `u64` (`last_use`, the scratch-pool tickets, `pending`/`garbage` lists). Those become one stamp per queue".

**Plan.** Task 2 Step 2 lists binding versions, table pages, `pending`/`garbage`, `lists_pending`, `graveyard`, `retire`, set pools, Metal tickets and `DescriptorHeap.track`.

**Code.** Most objects carry no stamp. Their `Drop` waits for the device's one queue:

- Vulkan:
  - `VulkanResource::drop` → `logical.wait_idle()` (`vulkan/resource.rs:679-682`), which is `vkQueueWaitIdle(self.queue)` on the main queue (`vulkan/mod.rs:1357-1362`);
  - `VulkanAccelerationStructure::drop` (`vulkan/raytracing.rs:486-487`);
  - `VulkanCompute::drop` (`vulkan/compute.rs:1376-1380`);
  - `VulkanDescriptorHeap::drop` (`vulkan/heap.rs:101-105`);
  - `SetPool::drop` → `wait_value(state.last_use)`, one timeline (`vulkan/compute.rs:341-344`).
- D3D12:
  - `D3d12Compute::drop` → `logical.flush()` on the DIRECT queue (`d3d12/compute.rs:1632-1635`);
  - `D3d12AccelerationStructure::drop` (`d3d12/raytracing.rs:386-389`);
  - `Logical::drop` (`d3d12/mod.rs:539-541`);
  - `bind_tile` (`d3d12/resource.rs:848`).
- Dropping a pending fence "does not cancel the work" (`fence.rs:29`). So the last `Arc` of a buffer can go while a compute-queue dispatch still uses it.

**Why it matters.** Use-after-free on the GPU (device loss, corrupted memory) as soon as an object last used on the compute or copy queue is dropped with its fence. Task 2's gate can't catch it with one queue, and later tasks don't test it.

**Fix.**

- List these destructors in Task 2.
- Give `Logical` (Vulkan and D3D12) a `wait_idle_all()` / `flush_all()` that waits for every queue's last signalled value. Replace every `wait_idle` and `flush` in a `Drop` with it.
- Stamping resources individually would be the better fix, but it is a larger change.
- Add a Task 4 test: a long compute-queue dispatch writes a buffer, the fence is dropped, the buffer is dropped, then main work runs. Run it under validation (no VUID, no device loss).
- Fix spec §4.3's sentence: resources are not stamped today; they rely on queue-idle waits.

---

## Important

### I-1. Vulkan: what non-graphics queue families can't record

**Spec.** §6.2 mentions only `minImageTransferGranularity` and acceleration-structure support. §3.2 allows `copy` on every kind, and `write_timestamp`/`resolve_timestamps` on copy lists with `copy_timestamps`.

**Code and API.**

- **Stage masks:**
  - Fix-up barriers take their source stages from the device state (`vk_stage_access`, `vulkan/command_list.rs:199-221`; `vk_stages`, `:148-175`). After a draw or an index read on main, those are `VERTEX_SHADER|FRAGMENT_SHADER`, `VERTEX_INPUT` or `DRAW_INDIRECT`.
  - `vkCmdPipelineBarrier` on a compute-only or transfer-only family must use only stages that family supports (VUID-vkCmdPipelineBarrier-srcStageMask-06461 and its dst twin; high confidence).
  - A transfer-only family supports none of `COMPUTE_SHADER`, `ACCELERATION_STRUCTURE_BUILD` or `DRAW_INDIRECT`.
- **Queries:**
  - `write_timestamp` resets the slot with `vkCmdResetQueryPool` (`:591`).
  - `resolve_timestamps` uses `vkCmdCopyQueryPoolResults` (`:607`).
  - Both are graphics- and compute-only commands (high confidence). `vkCmdWriteTimestamp` itself is allowed on transfer.
- **Copies:**
  - On a family without `GRAPHICS`, buffer↔image copies can't use the depth or stencil aspect (VUID-vkCmdCopyBufferToImage-commandBuffer-07739, and the image-to-buffer twin; high confidence). That covers compute-only families too.
  - On a family without `GRAPHICS` or `COMPUTE`, `bufferOffset` must be a multiple of 4 (VUID-…-04477, medium-high confidence).

**Why it matters.** Task 5's "no VUID lines" fails on the first fix-up after graphics work, on the first copy-queue timestamp, and on any depth texture upload on the copy or compute queue.

**Fix.**

- **Barriers:** in the Vulkan backend, mask source and destination stages to the family's supported stages. For a cross-queue hazard, drop the source stages that ran on the other queue (the semaphore wait at `ALL_COMMANDS` covers them). Fall back to `ALL_COMMANDS` if the mask empties.
- **Timestamps:** on transfer-only families, either set `copy_timestamps` false, or reset with host query reset (`hostQueryReset`, core 1.2) at slot write time, and refuse `resolve_timestamps` on copy lists.
- **Table:** add rows to §3.2: depth/stencil copies on compute and copy lists are `Error::Value` on Vulkan, before the tracker moves (or move them to main). Check buffer offsets on transfer-only families.
- **Task 1 Step 1:** record each family's supported stages.

### I-2. Timestamps across queues: D3D12 heap type, and ordering slots between queues

**Spec.** §5: "A `Timestamps` set may be written from several queues"; "A slot written on two queues without a wait between them is an error the core reports (`Error::Value` at submit)". Plan Task 7: `slot_written_on_two_queues_without_a_wait_is_refused`.

**Code and API.**

- D3D12 creates every set as `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` (`d3d12/mod.rs:812`).
  - Timestamps on COPY lists need a `D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP` heap (gated by `OPTIONS3.CopyQueueTimestampQueriesSupported`).
  - `EndQuery`/`ResolveQueryData` on a COPY list with a TIMESTAMP heap is invalid. Medium-high confidence.
- `written` is committed at submit (`command_list.rs:175-180`). A resolve then counts a slot as written once its list was *submitted*, which (Q2 of that spec) implied *ordered before* on one queue.
  - Across queues, a resolve on main of a slot written by an in-flight compute list reads garbage on D3D12.
  - On Vulkan it reads a stale value, or blocks on `WAIT` until the compute queue's reset and write.
- "Without a wait between them" has no data behind it. Slots aren't tracked keys, so the core never knows whether the two submissions are ordered.

**Why it matters.** Copy-queue timestamps fail on D3D12, cross-queue resolves race, and Task 7's refusal test has no implementable rule.

**Fix.**

- Track each `TimestampQueries` like a resource, one subresource per slot. `write_timestamp` is a write of the slot and `resolve_timestamps` a read, so B-1's rule inserts the waits.
- Two writes on different queues are then ordered automatically. Drop the refusal, or keep it only for slots written twice in one list.
- **D3D12:** the set creates a second `COPY_QUEUE_TIMESTAMP` heap lazily, slots record which heap holds them, and resolves pick the right heap. Alternatively, copy lists never write timestamps on D3D12, and `copy_timestamps` is then false there.

### I-3. Sparse binding is not ordered with the other queues

**Spec.** Out of scope: "sparse binding on queues other than the main one". Plan self-review: "A `bind_tiles` racing another queue's use… is ordered by the tracker like any other access".

**Code.**

- `bind_tiles_submit` runs outside the device-state lock and outside `submit_with`, then marks the resource dirty (`lib.rs:865-879`, `896-898`).
- D3D12 maps tiles on the DIRECT queue (`queue_op`, `d3d12/mod.rs:408-416`).
- Vulkan orders sparse binds with the main timeline only: `sparse_wait` is consumed by the next main submission (`vulkan/mod.rs:1289-1316`, `1257`).
- The dirty mark names no queue, and per B-1 dirtiness doesn't make another queue wait.

**Why it matters.** A compute or copy list using a sparse resource right after `bind_tiles_submit` can read through the old mapping. The plan's claim is false.

**Fix.** Make `bind_tiles_submit` take the device-state lock and record a write of the resource at `(main, value)` in the device state, so a later use on any queue waits for it. Fix the plan's self-review line. Alternatively, refuse sparse resources in compute and copy lists (`Error::Value`), and say so in §3.2.

### I-4. The D3D12 transition list: which queue, which waits, which resources, and its test

**Spec.** §4.2: "the core first submits a transition list on the queue that last used the resource (the main queue, for graphics states)". Plan Q5 says the same. Task 4 tests `render_target_to_compute`: "a texture rendered on the main queue, then read by a dispatch on the compute queue".

**Code.**

- Colour targets are simultaneous-access: `ALLOW_SIMULTANEOUS_ACCESS` whenever the texture isn't depth, sparse or planar (`d3d12/resource.rs:309-317`). They are `Decaying` (`command_list.rs:581`) and COMMON at the start of every list. A rendered colour texture never needs the transition list, so the test exercises nothing.
- The textures that need it are `Persistent`: depth, sparse and planar.
- "The queue that last used it" can be the compute queue holding a state that compute can't leave (`ALL_SHADER_RESOURCE`, B-2), or the copy queue, after which the texture is COMMON anyway.
- A transition list submitted on the main queue must itself wait for the last user's queue (B-1's waits) before the target list waits for it.

**Why it matters.** As written, the rule can submit the transition to a queue type that can't record it. The test passes without the feature existing.

**Fix.**

- **Rule:** the transition list always runs on the DIRECT (main) queue, and gets the cross-queue waits of its own uses, from the device state. It moves the subresources to a state the target queue can use (COMMON for COPY; NON_PIXEL_SHADER_RESOURCE, UNORDERED_ACCESS or COMMON for COMPUTE). The target list waits for its value.
- **Tests:** `depth_to_compute` (depth rendered on main, sampled on compute), `depth_to_copy` and `planar_upload_on_copy`. Each runs with and without the debug layer, checking the values.

### I-5. CPU waits under the device-state lock now stall every queue; per-queue external sync

**Spec.** §4.2: "At submit, under the device-state lock". The prompt asks whether that serializes queues.

**Code.**

- The lock is held across the backend submit (`command_list.rs:160-185`). CPU-side, submits on all queues serialize, which is acceptable: submission is short. Several CPU *waits* also run under it, though:
  - `D3d12Recorded::submit` waits for a busy copy with `wait_for(last)` (`reusable-lists` `d3d12/command_list.rs:690-697`).
  - `PendingBlases::apply` runs under the lock (`d3d12/command_list.rs:985-989`) and drops the TLAS's previous BLASes. A dropped BLAS's `Drop` calls `flush()` (`d3d12/raytracing.rs:386-389`) or, on Vulkan, `wait_idle()`. After B-4's fix that is a wait for **every** queue under the lock.
- Vulkan's `cmd` mutex "guards the queue" (`vulkan/mod.rs:236-238`, `1241-1242`). One mutex can't externally synchronize three `VkQueue`s without serializing them, and `wait_idle` takes it too.

**Why it matters.** Holding the lock across such a wait turns a compute-queue refit into a stall of main-queue submission. That defeats async compute on the very workload of §1, and with per-queue mutexes added carelessly it is a lock-order hazard.

**Fix.**

- **Spec:** state that nothing under the device-state lock waits for the GPU. Collect BLASes released by `apply` and drop them after `drop(state)`.
- **Reusable lists:** the D3D12 copy wait happens before taking the lock, retrying if the copy was taken meanwhile.
- **Vulkan:** a mutex per `VkQueue`, with a documented order: the device state, then a queue, then `inflight`.

### I-6. Fences, values and aliasing: what the core reads and how queues are indexed

**Spec and plan.**

- §4.2 "not yet known complete"; "several waits… collapse".
- Plan Task 2 `Stamps` `[AtomicU64; 3]`; "`Fence` carries its queue index".
- Q4: an aliased `Queue` uses the main queue's object.

**Code.**

- `FenceImpl` exposes only `is_done`, `wait` and `register_waker` (`backend/mod.rs:815-825`). The core can't get a (queue, value) to record in the device state, nor a completed value to test "known complete".
- `SignaledFence` (`backend/mod.rs:838`) has no queue.
- Stamps indexed by *kind* would break under aliasing. A compute-kind list on an aliased queue signals the main timeline; a stamp in slot 1 compared with a "compute completed value" that doesn't exist never retires, or retires early.

**Why it matters.** Task 3 can't be implemented as described, and Task 2's `Stamps` would mis-retire on every aliased backend.

**Fix.**

- **Interface:** add `FenceImpl::point() -> Option<(QueueIndex, u64)>` and `DeviceImpl::completed(QueueIndex) -> u64`.
- **Indexing:** stamps, waits and `Fence`'s queue use the *physical* queue index. An aliased kind maps to main's index 0, so a fence from an aliased compute queue covers main's earlier work as well; say so in §4.1.
- **`Queue::wait(fence)`:**
  - on an aliased queue (same physical index), a no-op;
  - with a `SignaledFence`, a no-op;
  - D3D12 can call `ID3D12CommandQueue::Wait` at once;
  - Vulkan has no queue-level wait outside a submit, so it stores the wait and adds it to the next submission's wait list.

  State both, and the lock under which the stored wait is consumed.

### I-7. Tests that can't fail, can't pass, or are missing

1. **`fences_per_queue`** (Task 4; spec §9 "waiting one queue's fence doesn't imply the other's" on every backend):
   - It is false on aliased backends.
   - On real queues it is timing-dependent: to see main's fence done while compute's isn't, the test must race. That breaks the plan's own "never assert overlap".
   - Keep it on the fake backend only (Task 3 has it). On hardware, assert only that `wait_idle` leaves every fence done.
2. **`render_target_to_compute`** doesn't reach the transition list (I-4).
3. **`refit_on_compute_trace_on_main`** is the race of B-3.
4. **`compute_writes_main_reads` / `main_writes_compute_reads`** pass without any wait if each iteration waits on the host in between, or if the compute work finishes before main starts.
   - Submit both lists back to back without a host wait.
   - Make the writer slow: a dispatch of about 1 ms that writes the value last, after spinning or after many groups.
   - Check every iteration.
   - The fake-backend tests remain the proof that the waits exist.
5. **Missing tests:**
   - B-1's multi-reader, heap and bindless, `barrier()` and present cases;
   - B-4's drop-while-in-flight;
   - I-3's sparse case;
   - a Vulkan compute-queue list after a draw that read the same buffer (stage masks, I-1);
   - a depth texture copy on the copy queue (I-1).
6. **Task 4 Step 5's validation gate** can't pass before B-2's state mapping is in Task 4's steps. Add it as a step.

### I-8. Front ends: no capability query, and submit lives on the list in Python and JS

**Spec.** §8: "The capability fields are added to the capabilities struct". Python `Device.create_command_list(kind=…)` and `Queue.submit`; JS "the same names in camelCase".

**Code.**

- The C API has no capabilities struct, only a timestamps flag query (`compushady-capi/src/lib.rs:563`). Python has none. The WASM crate exposes one boolean (`compushady-wasm/src/lib.rs:134`).
- `reusable-lists` adds none. The int64-atomics rulings (I-7 there) add `compushady_device_get_capabilities`, `Device.capabilities` and `device.capabilities`, "whichever plan runs first".
- Python builds lists with `CommandList(device)` and submits with `CommandList.submit()` → `device.submit` (`python/compushady/__init__.py:1408-1414`, `1631-1634`). JS has `device.createCommandList()` and `CommandList.submit()` (`js/compushady.d.ts:119`, `395`).

**Why it matters.**

- Task 9 would design a capabilities API inside an implementation task.
- Under §3.1, `CommandList.submit()` in Python and JS would refuse every compute or copy list, since it goes through `Device::submit` = main.

**Fix.**

- Depend on the shared capabilities query, and name it, or add it in this spec.
- Let a list remember its kind and make `Device::submit` / `CommandList.submit()` route to the queue of that kind (Spec Q6). `Queue::submit` stays as the explicit form. That keeps Python and JS unchanged apart from a `kind=` argument on `CommandList(...)` / `createCommandList(kind)`.

### I-9. Reusable lists: no way to record one for a kind, and per-copy waits use main's timeline

**Spec.** §4.5: "A recorded list keeps its kind and is submitted with `Queue::submit_recorded`".

**Code (`reusable-lists`).**

- `Device::create_reusable_command_list()` takes no kind (`recorded.rs:106`).
- D3D12 records into DIRECT allocators (`d3d12/mod.rs:297-299`, used by `begin_list`).
- `D3d12Recorded::ready` and the copy choice compare `copy.last` with `logical.completed_value()`, which is the main fence (`d3d12/command_list.rs:684-697`).
- The reusable spec's "every native submission after the first begins with a full barrier… submission number taken under the device lock" (`2026-12-02-reusable-command-lists-design.md:154`) assumes one queue order.

**Why it matters.** Task 8 can't be done as "Implement `Queue::submit_recorded`". It needs a kind at recording time (a COMPUTE allocator on D3D12, the right family's pool on Vulkan), and the copy logic must read its queue's fence.

**Fix.**

- **API:** add `Device::create_reusable_command_list_for(kind)` to §4.5 and the plan's file table.
- **Backends:** D3D12 `NativeCopy.last` and `release_after` use the copy's queue index (I-6); the full-barrier rule's submission number is per queue.
- **Test:** a recorded compute list alternated between submissions while main reads its output, on D3D12 with the debug layer.

---

## Minor

### M-1. `VkSubmitInfo2` needs synchronization2, which is not enabled
Spec §6.2 and the plan's tech stack name `VkSubmitInfo2`. The backend uses `VkSubmitInfo` + `TimelineSemaphoreSubmitInfo` (`vulkan/mod.rs:1255-1268`) and enables no synchronization2. Say `TimelineSemaphoreSubmitInfo`, wait stage `ALL_COMMANDS`, as the interop spec does (`interop-design.md:181`).

### M-2. Lost reports with several queues
- **Picking the list:** `assemble` picks by the highest group number reached across all lists (`lost.rs:108-121`). With concurrent queues, the highest reached number can belong to a queue far ahead of the hung one. Run `by_number` per queue, and report one candidate per queue.
- **NV checkpoints:** they are read from the main queue only (`vulkan/mod.rs:1686-1688`), and `vkGetQueueCheckpointDataNV` is per queue.
- **Metal:** `push_recent` assumes command buffers complete in commit order (`metal/mod.rs:280-289`).
- **Table size:** `MAX_IN_FLIGHT` is device-wide, so a busy copy queue evicts compute's lists.
- **Report shape:** a new `DeviceLostReport` field is a source change for struct literals, and the C report struct changes ABI. Say so in §11.

### M-3. `DescriptorHeap::track` runs outside the device lock
`h.track(&fence)` runs after `drop(state)` (`command_list.rs:185-190`). Two threads can store an older fence after a newer one, and then `quiesce` (`heap.rs:160-166`) doesn't wait for the newer work. This race exists today; per-queue tracking makes it likelier. Move `track` under the lock.

### M-4. Stamps and `State` equality
See B-1's last bullet. Put this explicitly in Task 2 or Task 3: stamps never take part in `State`'s `PartialEq`, or the gate changes.

### M-5. Task 2's list, beyond B-4
Missing from Task 2:
- D3D12 `scratch_pool`/`patch_pool`, which live on `Logical`, not in `Submission` (`d3d12/mod.rs:212-214`);
- `TablePage::take`'s completed-value scan and `free_table`'s `swept` sweep counter (`d3d12/compute.rs:204-207`, `1227-1228`), which assume one completed value;
- Vulkan `Inflight.pending/free/sparse_wait` (`vulkan/mod.rs:205-217`);
- `WaitStats` (`fence.rs:107-114`): long compute-queue waits would switch main waits to blocking. Keep one per queue.

Metal's scratch tickets are command buffers checked by status (`metal/mod.rs:301`, `cb_done`) and need no change. The plan's "now per queue" there is a no-op; drop it.

### M-6. C API shapes
§8 needs:
- a `CompushadyQueue` handle with `compushady_queue_free`;
- the numeric values of `QueueKind`;
- `compushady_queue_submit_recorded`;
- what happens to the one-shot `*_submit` helpers' fences (main).

`Queue::timestamp_period_ns` returns `Option<f64>` while `Device::timestamp_period_ns` returns `f64` (`timestamps.rs:43`). Pick one convention; `None` or 0.0 where the queue can't write timestamps.

### M-7. Interop
The interop spec's raw fence (`compushady_fence_raw`) and `submit_with` waits and signals must name the queue's semaphore or fence once there are several. `from_raw_vulkan` devices get only main, as §11 says.

### M-8. §4.6 swapchain wording
There are no swapchain textures in compushady's API: `present` copies a user texture (`lib.rs:508-531`). Replace the sentence with: "the presented texture's last writer on another queue is waited for" (B-1).

### M-9. Plan Q5's barrier-count claim
`barrier_count` counts the list's own recorded barriers (`barriers_emitted`). Prefix fix-ups are not counted (`d3d12/command_list.rs:920-963`), and a separate transition list belongs to no user list. Drop "counted in `barrier_count` like any prefix barrier", or add a device-level debug counter for transition lists and assert it in I-4's tests.

### M-10. Copy family fallback
§6.2 picks a transfer-only family, else a second queue of the main family, else aliases. Some drivers expose no transfer-only family by default (RADV keeps SDMA off by default, to my knowledge, medium confidence), and RADV's graphics family has one queue. Consider a queue of the compute-only family for `Copy` before aliasing. Task 1 Step 1 records the families anyway.

### M-11. Metal details
- A list may commit two command buffers (`metal/command_list.rs:622-624`): encode the waits on the first and the signal on the last.
- `encodeWaitForEvent`/`encodeSignalEvent` are command-buffer calls, valid only with no encoder open.
- "Known complete" reads `MTLSharedEvent.signaledValue`, which is a reason to prefer `MTLSharedEvent` over `MTLEvent`. Say so.

### M-12. §3.2's `clear` row describes an operation that doesn't exist
There is no clear of buffers or storage textures. `CommandList::clear` takes a `Rasterizer` and clears its render and depth targets (`command_list.rs:1161-1174`). Drop the row. `clear` belongs to "color/depth clears", main only. `kind_table` must not test a nonexistent call.

### M-13. `copy_timestamps` sentence
§3.3's "`copy_timestamps` is false where the copy queue is aliased only if the main queue lacks timestamps" is hard to parse. Restate as: "true when copy lists can write timestamps: when the copy queue is aliased, it equals `timestamps`".

### M-14. Plan housekeeping
- Task 6 commits wgpu work under "Compute and copy queues on Metal".
- The spec-coverage row "§4.6 swapchains → 3" needs B-1's present wait.
- Task 1 Step 3's "over 5%" threshold appears as "can overturn" in Q3: one wording.
- Task 1 Step 2's TLAS-rebuild-during-ray-dispatch workload reads the same BLASes it doesn't touch, which is fine. If it refits, see B-3.

---

## What I could not verify

- **Depth and stencil copies on D3D12 COMPUTE and COPY lists.** Whether `CopyTextureRegion` of a depth-stencil resource is allowed there. I believe there are restrictions but could not confirm. Task 1 should probe it with the debug layer.
- **D3D12 concurrent promotions.** How the debug layer and GPU-based validation treat a buffer implicitly promoted to different read states on two queues at once (read→read across queues for decaying resources). I believe it is legal; Task 1 should run it with GBV.
- **`WriteBufferImmediate` on COPY lists.** It is used by the D3D12 resolve of unwritten slots (`d3d12/command_list.rs:1046-1057`).
- **Exact VUID numbers** for the transfer-queue `bufferOffset` rule (I-1, medium-high confidence). The stage-mask and depth-aspect rules I hold with high confidence.
- **Metal hazard tracking across queues.** That tracked hazard tracking doesn't cross command queues, which the spec also assumes, comes from my knowledge of Apple's documentation, not from a source on disk.
- **RADV's default queue families (M-10).**
- **No GPU, validation or build runs were made**, as instructed.

---

## Rulings (controller, 2026-12-02)

The user accepted all findings on 2026-12-02, with the recommended fixes. The spec (status: draft, with this review folded in) and the plan are amended. Section numbers below are the amended spec's. I checked against the code: `tracker.rs` (`State`, `step`, `fixups`, `commit`, `mark_unknown_after`, `barrier_on`), `command_list.rs` (`submit_with`, `run_with`, `barriers_before`), `accel.rs`, `lib.rs` (`present`, `bind_tiles_submit`), `fence.rs`, `backend/mod.rs`, the Vulkan and D3D12 `Drop`s, Vulkan `Inflight`/`submit`/`bind_sparse_async`, and `recorded.rs` on `reusable-lists`.

### Blocking

- **B-1:** Accepted with change. The per-(key, sub) record (`write`, `reads`, plus `holder` for B-2) lives beside `State`, outside its `PartialEq`; reads wait for `write`, writes for `write` and every reader; dirty, forced, fresh-dirty, `leading_full`, fenced-operation and present lists wait for every other queue's `latest` (spec §4.2; plan Task 3 Step 3, the four named tests plus `barrier_then_other_queue_waits`). Change: "commit cleans only after those waits" is not enough. Counterexample: a heap pipeline on queue X dirties R; a leading-full list on q waits for X and cleans R device-wide; X's next list reads R with no barrier on X, racing X's own unknown write, because q's full barrier orders nothing on X. So dirt is cleaned per queue: a full barrier on q cleans only dirt whose `write` is on q, and fresh-dirty is one flag per queue (spec §4.2 "Dirt is per queue"). With one queue it reduces to today's behaviour. The present list is covered by its own leading full barrier, and its `finish` records a read on main (§4.7).
- **B-2:** Accepted with change. D3D12 states are mapped per list type, with the review's COMPUTE and COPY state lists cited in §6.1; copy-queue decay to COMMON through `QueueImpl::decays_to_common()` at commit (§4.3); plan Task 4 Step 3 is the state mapping, before the validation run. Change: `read_states_differ(access, access, resource)` can't decide it, because the native state depends on the queue type that set it (`ALL_SHADER_RESOURCE` on DIRECT, `NON_PIXEL_SHADER_RESOURCE` on COMPUTE). The record keeps a `holder` queue, fix-up barriers carry it, and the hook is `DeviceImpl::cross_queue(resource, sub, before, from, after, to) -> Same | Differs | Transition`, which also decides when I-4's transition list is needed.
- **B-3:** Accepted with change. TLAS uses add deduplicated `AccelRead` uses of the BLASes of the TLAS's last build; `Built::Tlas` keeps their keys and resources; §4.5 says a refit concurrent with a trace is serialized and overlap needs two alternating BLAS/TLAS pairs. Plan: Task 3 Step 5 (core, plus the in-list trace-then-refit test under Vulkan synchronization validation), `refit_after_trace_through_tlas_waits`, Task 4 `refit_ping_pong`, Task 1 and Task 10 workloads on pairs. Change: the "else the submitted one" build is a record-time view, so a TLAS rebuilt by another submission before this list's submit also adds the new build's BLASes to the fix-ups under the lock; a list that then refits one of those new BLASes after tracing is refused at submit (its in-list barrier was recorded against the old build). Test `tlas_rebuilt_since_recording_is_refused`.
- **B-4:** Accepted. §4.4 now says objects are not stamped today and rely on queue-idle waits, lists every `Drop` and `bind_tile` that waits, and replaces them with `wait_idle_all()` / `flush_all()`. Plan Task 2 Step 2 lists them; Task 4 `drop_while_in_flight`. Per-object stamps are out of scope (spec §2, Q7).

### Important

- **I-1:** Accepted with change. Vulkan barrier stages are dropped across queues, masked to the family, `ALL_COMMANDS` when empty (§6.2; plan Task 5 Step 4; test `draw_read_then_compute_write`). Task 1 Step 1 records each family's stages. Changes: (1) on transfer-only families `copy_timestamps` is false rather than host query reset, since `resolve_timestamps` would be refused there anyway and one capability for both is simpler; (2) depth and stencil copies, and buffer↔texture offsets not a multiple of 4 on copy lists, are refused on every backend, not only Vulkan, to keep the kind table portable (§3.2 notes 1–2, spec Q8). Because depth copies are main only, the review's "depth texture copy on the copy queue" test becomes a refusal case in `kind_table`.
- **I-2:** Accepted. Slots are tracker keys (one subresource per slot), writes and reads, waits only with their barriers dropped; the "without a wait" refusal is dropped; D3D12 gets a lazily created `COPY_QUEUE_TIMESTAMP` heap with a per-slot heap tag in the same record-time view as `written` (§5; plan Task 7). `WriteBufferImmediate` on COPY lists is probed in Task 1 Step 5.
- **I-3:** Accepted (primary fix, not the refusal). `bind_tiles_submit` takes the device-state lock and records a main-queue write from the fence's `point()` (§4.2 "Sparse binds"; plan Task 3 Step 4, test `sparse_bind_then_compute_use_waits`; self-review line fixed).
- **I-4:** Accepted with change. The transition list always runs on DIRECT, gets its own cross-queue waits, applies to persistent (depth, sparse, planar) textures only, and the target waits for it (§4.3, Q4; plan Q5, Task 4 Step 4). Change: it always moves to COMMON, which every list type can name, rather than choosing NON_PIXEL_SHADER_RESOURCE / UNORDERED_ACCESS / COMMON; one rule, and the target's own prefix transition takes it from there. Tests: `depth_to_compute` and `planar_upload_on_copy`; `depth_to_copy` is dropped because depth copies are main only (I-1).
- **I-5:** Accepted. §4.9: nothing under the device-state lock waits for the GPU; `PendingBlases::apply` drops released BLASes after the lock; the reusable-list copy wait moves before the lock with a retry; a Vulkan mutex per `VkQueue` with the order device state → queue → `inflight`. Plan Tasks 2, 5 and 8.
- **I-6:** Accepted with change. `FenceImpl::point()` and `DeviceImpl::completed(QueueIndex)` are added (§4.1; plan Task 2 Step 3); stamps, waits and fences use the physical index, aliased kinds mapping to the queue they share. Change: `Queue::wait` stores the wait in the device state on every backend and the next list submission on that queue consumes it, instead of calling `ID3D12CommandQueue::Wait` at once on D3D12: one behaviour everywhere, under the device-state lock (§3.1).
- **I-7:** Accepted. `fences_per_queue` on hardware is dropped (fake backend only; hardware asserts `wait_idle_drains`); `render_target_to_compute` replaced by I-4's tests; `refit_on_compute_trace_on_main` replaced by `refit_ping_pong`; the ping-pong tests submit back to back with a slow writer; the missing tests are added (B-1, B-4, I-1, I-3); the D3D12 state mapping is its own step before Task 4's validation run.
- **I-8:** Accepted. Lists remember their kind and `Device::submit` routes by it (§3.1, Q6), so Python and JS `CommandList.submit()` keep working; front ends depend on the int64-atomics capabilities query, and Task 9 Step 0 adds it if that plan hasn't. §8 describes the real shapes (`CommandList(device, kind=…)`, `createCommandList(kind?)`).
- **I-9:** Accepted. `Device::create_reusable_command_list_for(kind)`, `Queue::submit_recorded`, `Device::submit_recorded` routing, per-queue `NativeCopy` bookkeeping and full-barrier submission numbers (§4.6; plan Task 8 with the alternated recorded-list test on D3D12 with the debug layer).

### Minor

- **M-1:** Accepted. `VkSubmitInfo` + `TimelineSemaphoreSubmitInfo`, wait stage `ALL_COMMANDS`, no synchronization2 (§6.2; plan tech stack and Task 5 Step 2).
- **M-2:** Accepted. `by_number` per queue with one candidate per queue, NV checkpoints per queue, Metal `push_recent` per queue, `MAX_IN_FLIGHT` per queue (§7, §6.3); the `DeviceLostReport` source change and the C report ABI change in §11 (plan Task 7).
- **M-3:** Accepted. `DescriptorHeap::track` moves under the device-state lock (§4.4; plan Task 2 Step 2).
- **M-4:** Accepted. Records never take part in `State`'s `PartialEq` (§4.2; plan Global Constraints and Task 3 Step 3).
- **M-5:** Accepted. `scratch_pool`/`patch_pool`, `TablePage::take`, `free_table`'s `swept`, `Inflight.pending/free/sparse_wait`, `WaitStats` per queue are in §4.4 and plan Task 2; Metal's "now per queue" dropped.
- **M-6:** Accepted. C `CompushadyQueue` handle with `compushady_queue_free`, `QueueKind` values 0/1/2, `compushady_queue_submit_recorded`, one-shot helpers stay main (§8). `Queue::timestamp_period_ns` returns `f64`, 0.0 where the queue's lists can't write timestamps, matching `Device::timestamp_period_ns` and the C function.
- **M-7:** Accepted. §11: `compushady_fence_raw` returns the fence's own queue's semaphore or fence and value; `submit_with`'s external waits and signals apply to the list's kind's queue; `from_raw_vulkan` devices get only main.
- **M-8:** Accepted. §4.7 replaces "swapchain textures" with the presented texture's last writer being waited for.
- **M-9:** Accepted. The `barrier_count` claim is dropped; a hidden `Device::transition_list_count()` is asserted by I-4's tests (§4.3; plan Q5).
- **M-10:** Accepted. Copy falls back to another compute-family queue, then the main family, then sharing the compute queue, before aliasing main (§6.2; plan Task 5 Step 1).
- **M-11:** Accepted. Waits on the first command buffer, signal on the last, no encoder open; `MTLSharedEvent` for `signaledValue` (§6.3; plan Task 6 Step 1).
- **M-12:** Accepted. The `clear` row is dropped; `CommandList::clear` is listed with the main-only render rows (§3.2); `kind_table` doesn't test a nonexistent call.
- **M-13:** Accepted. §3.3 restated as suggested, plus the D3D12 and Vulkan sources.
- **M-14:** Accepted. Task 6 commits as `Compute and copy queues on Metal and wgpu`; the §4.7 presenting row names Task 3's present wait; "more than 5% … reopens spec Q3" in both Q3 and Task 1 Step 3; Task 1 Step 2's workload notes the pair rule if it refits.

### Open questions

- **Spec Q1 automatic waits:** Agreed; per-queue reader stamps outside `State`, full/dirty/fenced/present wait for every other queue, dirt cleaned per queue (B-1 ruling). Spec Q1 updated.
- **Spec Q2 alias:** Agreed; physical indices, aliased kinds map to the queue they share (I-6). Spec Q2 and §4.1 updated.
- **Spec Q3 `CONCURRENT`:** Agreed as the starting point; it doesn't remove §6.2's family rules (I-1). Threshold: more than 5% on either machine reopens it.
- **Spec Q4 transition list:** Agreed as re-decided: DIRECT queue, its own waits for the last users, persistent textures only, to COMMON (I-4 ruling). The states COMPUTE can't name include every DIRECT-mapped shader read.
- **Spec Q5 one `Timestamps` set:** Agreed with two D3D12 heaps and slots tracked like resources (I-2).
- **Spec Q6 `Device::submit`:** Agreed: it routes by the list's kind (I-8).
- **Plan Q1 after reusable-lists:** Agreed; Task 8 adds `create_reusable_command_list_for` (I-9).
- **Plan Q2 one plan:** Agreed; Task 2's list is completed (B-4, M-5).
- **Plan Q4 aliased share main's object:** Agreed, under main's physical index (I-6).
- **Plan Q5 transition list placement:** Re-decided: always DIRECT, counted by the hidden `transition_list_count`, not `barrier_count` (I-4, M-9).
- **New spec Q7 (destruction) and Q8 (depth copies main only)** record the B-4 and I-1 rulings.

### Left open

- Task 1 decides: D3D12 depth copies and `WriteBufferImmediate` on COMPUTE/COPY lists (whether §3.2 note 1 can relax, and §5's resolve rule), concurrent promotions under GPU-based validation, RADV's default families, and Metal cross-queue hazard tracking.
