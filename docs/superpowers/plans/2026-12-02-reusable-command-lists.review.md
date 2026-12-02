# Review: reusable command lists spec and plan (2026-12-02)

Spec: `docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md` (draft, uncommitted).
Plan: `docs/superpowers/plans/2026-12-02-reusable-command-lists.md` (draft, uncommitted).
Background: `2026-11-28-command-lists-design.md`, `2026-11-28-timestamps-debugging-design.md`, the timestamps plan's Global Constraints (`2026-12-01-timestamps-debugging.md`).
Code read: main checkout at `8f116fa`: `crates/compushady/src` (`command_list.rs`, `tracker.rs`, `accel.rs`, `lost.rs`, `groups.rs`, `fence.rs`, `heap.rs`, `scratch.rs`, `lib.rs`, `backend/mod.rs`, `backend/d3d12/{mod,command_list,raytracing,compute}.rs`, `backend/vulkan/{mod,command_list,raytracing,render_pass,compute}.rs`, `backend/metal/{command_list,raytracing,compute,mod}.rs`, `backend/wgpu/{mod,command_list}.rs`), `crates/compushady-capi/src/lib.rs`, `python/compushady/{__init__,_native}.py`, `test/test_command_list.py`, `crates/compushady-wasm/src/lib.rs`, `js/compushady.d.ts`.

**Counts: 1 blocking, 13 important, 14 minor.**

## Summary

The core idea holds up against the code:

- the tracker already records a list's barriers against its own first uses (`ListTracker::first`), so a recorded body is valid against any entry state, and `DeviceState::fixups`/`commit` take `&ListTracker` and can run again on every submit;
- binding versions are copy-on-write while held (`Arc::strong_count > 1` on D3D12 and Vulkan; immutable `Arc` snapshots on Metal and wgpu), so a recorded list that holds them sees no later bind;
- the D3D12 prefix already borrows each segment's `decaying` map, and the Vulkan prefix is already a separate command buffer in the same `vkQueueSubmit`;
- `lost.record` keeps only a `Weak` of the backend fence, and `heap.track` stores the backend fence, not the core `Fence`, so holding `Arc<RecordedInner>` in the core `Fence` creates no cycle;
- no backend writes a group sequence number into the GPU stream (all four `debug_group` impls ignore `seq`), and no backend fills `LostInfo::open_at`/`completed_at`. That settles Task 1 Step 3 now.

Things to fix before execution:

1. **D3D12 overlap fallback cannot work** (B-1). The only answer to the main D3D12 risk replays a log that D3D12 lists never keep. It would also replay under the device lock that `submit_parts` already holds.
2. **Wrong claim about back-to-back submissions.** They are not fix-up free: any resource the list writes gets a hazard barrier at the next submit. A Task 2 test and a tracker test assert the opposite (I-1).
3. **`TlasInstances` has five holes:**
   - native count mismatch under `Update` (I-2);
   - `write` while in flight can fault the GPU from safe code (I-3);
   - no strong BLAS references (I-4);
   - submit-time checks ignore in-list order (I-5);
   - Metal one-shot lists encode at record time (I-6).
4. **Three bugs in the submit and lifetime paths:**
   - a race on the `submits` counter loses the full barrier (I-7);
   - Vulkan `finish` drops pending builds (I-8);
   - D3D12 drop resets in-flight allocators (I-9).
5. **Tests and front ends:**
   - one test can't be written as specified (I-10);
   - the Python and C front ends are specified against APIs that don't exist (I-11, I-12);
   - the overlap-with-builds rule is never tested (I-13).

## Spec coverage

| Spec | Plan | Verdict |
|---|---|---|
| §2 goals: many submits, overlap, per-submit fence | T2, T3, T4 | D3D12 overlap depends on a broken fallback (B-1) |
| §2 "small prefix when the device state differs" | Q4, T2 | Wrong: writes always need a hazard barrier (I-1) |
| §3.1 API, `Capabilities::reusable_lists` | T2 (+T3–T5 set it) | Covered; backend literals (M-3) |
| §3.1 why the flag is set at creation | T2, T4, T5 | Covered |
| §3.2 `TlasInstances`, `write`, `build_tlas_from` | T6 | Covered in shape; I-2 to I-6, M-9 |
| §3.2 padding with mask-0 instances | T6 Step 3 | Needs a BLAS address (M-9) |
| §3.2 update checks at submit | T6 Step 2 | In-list order missing (I-5) |
| §4.1 fixed at record time | T2 tests, T10 docs | Covered; heap/bindless contents not stated (M-11) |
| §4.2 states, prefixes | T2 | Mechanism right, claim and tests wrong (I-1) |
| §4.3 overlap, full barrier for builds | T2 Step 3 | Race (I-7); untested (I-13) |
| §4.4 lifetimes | T2, T3, T4 | D3D12 drop (I-9); Vulkan graveyard type (M-1) |
| §4.5 errors | T2 Steps 1, 7 | Open pass, poisoned list, `submit(reusable)` untested (I-13) |
| §5.1 D3D12 | T3 | B-1, I-9; segment path untested (I-13) |
| §5.2 Vulkan | T4 | I-8; prefix pool exists (M-12) |
| §5.3 Metal and wgpu log | T5 | Covered; replay details (M-7) |
| §6 device-lost reports | T1 S3, T2 S5 | Covered; the rule is dead code today (M-5) |
| §7 C | T7 | Capabilities struct and instance type don't exist (I-12) |
| §7 Python | T8 | No public `Device`, no capabilities (I-11) |
| §7 JS | T9 | Covered; API shape (M-13) |
| §8 tests 1–9, 11 | T2 S1, S5, S7 | Covered except as in I-1, I-13 |
| §8 test 10 | T6 S1 | Build-then-Update in one recorded list is impossible (I-10) |
| §8 test 12 | T7–T9 | C misses tests 2 and 4, JS misses test 4 (M-14) |
| §8 `examples/resubmit.rs` | T10 | Covered |
| §9 open points | T1 | D3D12 fallback (B-1), Vulkan fallback (M-8), in-flight reset spike (M-10) |

## Blocking

**B-1. The D3D12 fallback for a list still in flight replays a log that D3D12 lists never keep.** *(spec §9 first open point; plan Q3, Task 1 Step 2, Task 3 Step 4, Task 5 Interfaces)*

- **What the documents say:**
  - If the debug layer refuses to execute a closed list again while its previous execution runs, "a D3D12 submit that finds the previous one still running replays the log of §5.3 instead" (spec §9).
  - Task 3 Step 4 returns "a marker that makes the core replay the log".
- **What the code and plan do:**
  - Task 5 creates the log only when "reusable and `DeviceImpl::native_resubmit()` is false (… `true` on D3D12 and Vulkan)". A D3D12 recorded list never has a log to replay.
  - The marker comes back from `RecordedImpl::submit`, which runs inside `submit_parts` under `self.state.lock()`. That is today's `submit_with` lock (`command_list.rs` `submit_with`, lines 160–182).
  - The replay creates a list and submits it through `submit_with` (Task 5 Step 2), which takes the same non-reentrant `Mutex`, so it deadlocks.
- **Why it matters:**
  - The D3D12 runtime rule, as I recall it, is that a direct command list must not be executed again before its previous execution completes. That is exactly what the spike tests, and the refusal is a likely outcome, not a remote one.
  - If the spike finds it, D3D12 overlap (spec §2, §4.3, test 1 "submitted 5 times without waiting") has no working implementation. Task 3 cannot land, even after Task 5.
- **Fix:** decide the fallback before Task 1 reports. Either:
  - (a) make every reusable list log, on every backend (the cost falls only on reusable lists). The D3D12 `RecordedImpl::submit` then returns a "busy" result before touching the queue, and `submit_recorded` drops the lock, replays and submits through `submit_with`. The busy check must sit in the core, before `submit_parts`, so the device state isn't committed twice.
  - (b) state that D3D12 blocks on the previous submission's fence. That is a documented departure from §2 "a submit that blocked silently".

  Write the chosen fallback into §9 and Task 3 now, rather than as a conditional reorder.

## Important

**I-1. Back-to-back submissions of a list that writes anything are not fix-up free.** *(spec §2, §4.2 "Two back-to-back submissions of the same list therefore need no prefix"; plan Q4; Task 2 Step 1 `resubmits_have_no_fixups_back_to_back`; File structure `tracker.rs` "fixups after commit of the same tracker is empty")*

- **What the code does:**
  - `tracker.rs` `step` (lines 268–285) returns no barrier only when `prev` and `next` are both reads (`!prev.access.writes() && !next.access.writes()`) and nothing merged.
  - `commit` (`settle`, lines 563–569) leaves a written resource in its last state, e.g. `Storage`. The next `fixups` (line 526) applies `step(Storage, Storage)`, which yields a `Storage → Storage` hazard barrier.
  - The same happens for a list whose first use of a resource writes and whose last use reads.
- **Per backend:**
  - Vulkan records that prefix (`VulkanCommandList::submit`, line 463: `needs_prefix = full || fixups.iter().any(|b| b.hazard() || …)`), and it must: the list's trailing host barrier does not order later device work.
  - D3D12 emits nothing for decaying buffers (`submit`, the `Class::Decaying` arm only sets `dirty`), but does emit one for persistent textures (`translate`).
- **Why it matters:**
  - Test `resubmits_have_no_fixups_back_to_back` ("a list that writes a buffer … the second, right after, has none") fails against unchanged tracker code. So does the planned tracker unit test.
  - An implementer told to make them pass would weaken the tracker.
  - The §2 cost claim ("a prefix … when the device state differs") is also wrong for Vulkan: nearly every resubmission has a prefix.
- **Fix:**
  - Correct §4.2 and Q4: back-to-back submissions need only the hazard barriers of resources the list writes (none for a read-only list). On D3D12 that is usually nothing, since buffers decay.
  - Change the fake test to assert that the second submit's fix-ups are exactly the `Storage → Storage` hazard.
  - Make the tracker test "fixups after commit of a read-only tracker is empty, and of a writing tracker is its hazards".

**I-2. `build_tlas_from` always builds `max_instances` natively, so mixing it with `build_tlas` under `Update` breaks the API's count rule while the core check passes.** *(spec §3.2 "A recorded build therefore always builds `max_instances` instances"; plan Q6, Task 6 Steps 2–3)*

- **What the code does:**
  - `build_tlas` builds exactly `instances.len()` natively: D3D12 `record_build_tlas` (`d3d12/raytracing.rs` line 345, `NumDescs: instances.len()`) and Vulkan `prepare_build_tlas` (line 451, `primitive_count(instances.len())`).
  - The core's update rule compares `Built::Tlas` lists (`accel.rs` `Built`, `check_update`, lines 208–229).
  - Task 6 takes `Built` for `build_tlas_from` from `written`, i.e. the real instances only.
- **Concrete failure:**
  - `tlas.build(&[one])` (native count 1), then a recorded `build_tlas_from(tlas, instances /* max 4, one written */, Update)`. The core sees one instance against one and accepts. The native update has `NumDescs`/`primitiveCount` 4 against a build of 1, which is invalid on both APIs (debug layer error, undefined results).
  - The reverse (`build_tlas_from` Build, then `Tlas::update(&[one])`) fails the same way.
- **Fix:**
  - Record the native count in `Built::Tlas`, e.g. a `native_count: u32` next to the instance list, or pad the list with `None` entries up to `max_instances` for `build_tlas_from`. Then an update across the two kinds of build is refused as a count change.
  - Also check `instances.max_instances() <= tlas.max_instances()` in `build_tlas_from` (the TLAS was sized for its own maximum).

**I-3. `TlasInstances::write` while a build that reads it is in flight can fault the GPU, and nothing stops it.** *(spec §3.2 "Must not be called while a submitted build that reads them is in flight"; plan Q6 "Writing while in flight")*

- **The difference from `Resource::upload`:** the rule is borrowed from `Resource::upload` into Upload buffers, where a race only gives wrong data. Here the buffer holds 64-bit BLAS addresses (D3D12 `AccelerationStructure`, Vulkan `accelerationStructureReference`). A build that reads a half-written descriptor follows a torn address, which is a page fault and device removal.
- **Why it matters:**
  - That is reachable from safe Rust, C, and Python. With overlapping submissions (spec §4.3) it is the obvious mistake to make.
  - The plan has no test and no check.
- **Fix:** keep the last submission's backend fence (or fence value) in `TlasInstances`, set at each submit that reads it (the core already knows which ones at submit: I-5). `write` then returns `Error::Value("… still read by a submitted build: wait for its fence or use another TlasInstances")` while it is not done. That costs one `is_done()` per `write`. Add a test.

**I-4. `TlasInstances` keeps no strong reference to the BLASes it writes.** *(plan Task 6 Step 2 `written: Mutex<Vec<(Weak<AccelState>, InstanceFlags)>>`; spec §3.2 "stores the BLAS references next to them")*

- **The gap:** the native buffer holds raw BLAS GPU addresses. The planned `written` holds only `Weak<AccelState>`, which keeps the bookkeeping allocation, not the BLAS resource. A recorded list can't hold these BLASes either, since they are unknown at record time.
- **Concrete failure:**
  1. `instances.write(&[TlasInstance::new(&blas, …)])`.
  2. Drop the `Blas`.
  3. `submit_recorded`. The build reads a freed acceleration structure.
- **Also affected:** the per-submit `PendingTlasFrom` (Task 6 Step 2) needs `Arc<dyn ResourceImpl>` of each BLAS to hand to `TlasState::blases` (`PendingBlases`, `d3d12/raytracing.rs` lines 204–214, `vulkan/raytracing.rs` lines 301–311). It has nowhere to get them.
- **Fix:** `written` stores `(Arc<dyn ResourceImpl>, Arc<AccelState>, InstanceFlags)` per instance (strong). `write` replaces them, and that is safe once I-3 holds, because the TLAS references applied at the previous submit keep the old ones alive. Build `Built` and `PendingTlasFrom` from it.

**I-5. The submit-time checks of `build_tlas_from` ignore where the build sits in the list.** *(plan Q6, Task 6 Step 2 "`check_submit` and `commit` read it there")*

- **What the code does:**
  - `check_submit` (`accel.rs` lines 241–257) runs before `commit`. A `SubmitCheck::Built` is met "only by a submitted build: a build later in this list comes too late", and an in-list earlier build counts only because `require_built` consulted `self.built` at record time (`require_built`, `last_build`).
- **What breaks when the instances are only known at submit:**
  - A recorded list `[build_blas(B), build_tlas_from(T, I)]` with `I` holding `B` is refused on its first submit, because `B.submitted()` is still `None`. The same list with `build_tlas` is accepted.
  - A recorded `build_tlas_from(T, I, Update)` hits `check_update` at record time, which needs a "last build" (in the list or submitted). That fails when the list that builds `T` was recorded but not yet submitted, and `Built` is unknown then anyway.
  - A `build_tlas(T, Update)` after `build_tlas_from(T, …)` in the same list has no record-time `Built` to compare against.
- **Fix:**
  - Give `AccelList` a deferred entry: `record_from(state, instances, mode, position)`. At submit, walk the list's builds in record order: resolve each deferred `Built` from `written`, treat BLASes built earlier in the list as built, and run the update comparisons against the in-list predecessor or the submitted build.
  - Skip the record-time "has a build" check for deferred updates.
  - Unit-test the four orderings on `AccelList`.

**I-6. Metal one-shot lists encode `build_tlas_from` at record time, not at submit.** *(spec §3.2 "One-shot lists can use `build_tlas_from` too, with the same result as `build_tlas`" and "from what `instances` holds when the GPU runs the build"; plan Task 6 Step 4)*

- **What the code does:**
  - Metal encodes the TLAS build when `Op::BuildTlas` is recorded (`metal/command_list.rs` lines 733–742 → `record_build_tlas`, `metal/raytracing.rs` line 289).
  - The descriptor's `instanceCount`, the `instancedAccelerationStructures` array the user-ID descriptors index into, and the `useResource` residency all come from that moment.
  - Task 6 Step 4 reasons only about the replay path ("Metal re-encodes on every submit").
- **Concrete failure:** a one-shot list records `build_tlas_from`, then the app calls `write` with another BLAS set, then submits. The GPU reads new descriptors whose `accelerationStructureIndex` points into the old array, or past it. That gives the wrong BLAS or a fault, and the new BLASes are not resident.
- **Fix:** either:
  - snapshot `written` at record time on one-shot lists everywhere, and say that a one-shot `build_tlas_from` reads the instances when recorded (as `build_tlas`); or
  - on Metal, defer the encoding of `BuildTlasFrom` to `submit` (an encoder of its own at its position is not possible after later encoders), which leaves only the snapshot option.

  Document the result in §3.2.

**I-7. The `submits > 0` test races with concurrent `submit_recorded` calls, so the full barrier that protects the shared scratch is lost.** *(plan Task 2 Step 3, items 2–4)*

- **What the plan does:**
  - The closure reads `submits > 0` inside `submit_parts`, which holds the device state lock (as `submit_with` does, lines 160–182).
  - `submits` is incremented in step 4, after `submit_parts` returns and the lock is released.
  - `RecordedList` is `Sync`, so two threads may submit it at once.
- **Concrete failure:** thread A submits first and reads 0, then releases the lock. Thread B takes the lock before A's increment and also reads 0. Both submissions run their builds on the same scratch with no barrier between them: a GPU write-after-write on scratch, which corrupts the BVH or faults.
- **Fix:** `fetch_add` (or a plain counter) inside the closure, under the lock, and decide `full` from its previous value. Better still, keep `last_value` in the `RecordedImpl` and use `full` only when the previous value isn't done.

**I-8. Vulkan `finish` must flush pending builds.** *(plan Task 4 Step 3 "Append `host_barrier` and end `cmd`, as `submit_list` does now")*

- **What the code does:** `VulkanCommandList` keeps consecutive builds unrecorded in `pending: Vec<PreparedBuild>` (`vulkan/command_list.rs` line 37) and records them in `flush_builds` (line 69). `submit` calls `self.flush_builds()?` first (line 460), before `submit_list`.
- **Why it matters:** the plan's `finish` copies only what `submit_list` does. A recorded list that ends with a build (the natural shape: a TLAS update, then dispatches in another list) silently loses its trailing builds. The scratch, `keep` and `tlas_builds` for them are still moved, so nothing fails visibly.
- **Fix:** Step 3 begins with `flush_builds()`. Add a test whose recorded list ends with `build_tlas`.

**I-9. D3D12 `Drop` through `release_list` resets allocators the GPU may still be executing.** *(plan Task 3 Step 3 "returns the pairs to the pool through `release_list` with the last signalled value")*

- **What the code does:** `Logical::release_list` (`d3d12/mod.rs` lines 311–314) takes no value. It pushes the pair straight onto `free` ("nothing ran, so it can be reused at once"), and the next `acquire` resets it (lines 273–303).
- **Why it matters:** the last `Fence` and the `RecordedList` can both be dropped with work in flight, since `Fence` doesn't wait on drop. That is spec test 6 with the fence dropped too. The next `begin_list` then resets a running allocator, which is undefined behaviour and in practice a removal or corrupted commands.
- **Fix:** add `Logical::retire_lists(value, pairs)` that pushes onto `pending` with `value` (`acquire` already recycles `pending` by fence value), and use it from `D3d12Recorded::drop`. Same for the kept `keep` (`defer`) and scratch (`give_back_scratch(chunks, last)`), which the plan already has.

**I-10. `moving_instance_between_submits` needs "Build the first time, then Update" from one recorded list, which a recorded list can't do.** *(plan Task 6 Step 1; spec §8 test 10)*

- **The problem:** `build_tlas_from`'s `mode` is fixed at record time (spec §4.1). As written, the test can't be implemented.
- **Fix:** build `T` once with a one-shot `build_tlas_from(…, Build)` (or a separate recorded Build list). Then record the list with `Update`, with `T` created with `allow_update: true`. The `t` values (1.5, 2.5, 3.5 for a box `[x−0.5, x+0.5]` hit from the origin along +x) are right.
- **Also:**
  - Use a triangle box: an AABB BLAS with `RayQuery` reports whatever `t` the shader commits.
  - Add an overlapped variant (I-13).

**I-11. The Python front end is specified against a `Device` API that the public module doesn't have.** *(spec §7 Python; plan Q13, Task 8)*

- **What the code has:**
  - `python/compushady/__init__.py` has no `Device` class. Lists are `CommandList(device=None)` (line 1360) and are submitted with `CommandList.submit()` (line 1535, which calls `self.device.submit(self.handle)` on `_native.Device`).
  - There is no `capabilities` anywhere in the Python package. Tests skip by catching exceptions (`test_command_list.py`, `test_accel.py` line 80).
- **Why it matters:** Task 8's `Device.create_command_list(reusable=False)`, `Device.submit(recorded)`, `Device.create_tlas_instances` and the skip `not device.capabilities.reusable_lists` don't map onto anything. An implementer would invent a public `Device` class.
- **Fix:** use the existing shapes:
  - `CommandList(device=None, reusable=False)`;
  - `CommandList.finish() -> RecordedList`;
  - `RecordedList.submit()` / `submit_async()`, any number of times;
  - `TLASInstances(max_instances, device=None)` with `write`;
  - `CommandList.build_tlas_from`.

  Skip on the exception the C call returns for an unsupported backend, or add a capability query (I-12).

**I-12. The C API has no `CompushadyCapabilities` and no `CompushadyTlasInstance`.** *(spec §7 "`CompushadyCapabilities` gains `reusable_lists`, appended at the end", `compushady_tlas_instances_write(…, const CompushadyTlasInstance* instances, …)`; plan Task 7 Step 1 "takes the existing `CompushadyTlasInstance` array type")*

- **What the code has:**
  - No capabilities struct or query is exported. The only device struct is `CompushadyDeviceInfo` (`compushady-capi/src/lib.rs` line 262).
  - TLAS instances are passed as parallel arrays: `compushady_command_list_build_tlas(list, tlas, blases, transforms, ids, masks, hit_groups, flags, count, mode)` (line 2814, converted by `tlas_instances`, line 1496).
- **Why it matters:** Task 7 can't "append" to a struct that doesn't exist. Python (I-11) has no way to learn the capability.
- **Fix:**
  - Add `int32_t compushady_device_supports_reusable_lists(const CompushadyDevice*)`, or a new `CompushadyCapabilities` plus `compushady_device_capabilities`, and say it is new.
  - Give `compushady_tlas_instances_write` the same parallel arrays as `compushady_command_list_build_tlas` and reuse `tlas_instances`.
  - Also clarify "consumed": `compushady_command_list_finish` empties the handle as `compushady_device_submit` does (line 2998), but the handle still needs `compushady_command_list_free`.

**I-13. The overlap rule for lists with builds, and the D3D12 multi-segment path, are never tested.** *(spec §4.3, §4.5, §5.1; plan Task 2 Step 7, Task 6 Step 1)*

- **What is missing:**
  - Every overlapping test (test 1) has no builds.
  - Every TLAS test waits between submits.
  - The full-barrier rule of §4.3, the one place where two in-flight submissions share untracked memory, is therefore never exercised under `SYNC-HAZARD`/GPU-based validation.
  - No test records a heap or bindless operation, which is the D3D12 path with several segments, per-segment decaying maps and prefixes, and the subtlest re-execution.
  - §4.5's `finish` with a render pass open, `finish` of a poisoned list, and `submit(list)` of a reusable list once are untested.
- **Fix:** add to `reusable_tlas`:
  - `builds_overlap`: a recorded `build_blas` + `build_tlas` + ray query, submitted 3 times without waiting, validation clean, final result right.
- Add to `reusable`:
  - `bindless_segments`: a recorded list with a bindless dispatch between two tracked ones, submitted twice, with readbacks checked;
  - `open_pass_fails_finish`;
  - `a_reusable_list_submits_once_with_submit`.

## Minor

**M-1. Names and signatures the plan cites differ from the code** (the "code wins" rule covers it, but fix the text):

- `CommandListImpl::submit` takes `&[BarrierImpl<'_>]` and returns `Arc<dyn FenceImpl>` (`backend/mod.rs` line 396), not `ResolvedBarrier`/`Box`. `RecordedImpl::submit` should match.
- `Keep::Recorded(…)` (Task 2 Step 3): `Keep` is a type alias, `Arc<dyn Any + Send + Sync>` (`command_list.rs` line 21). Push `Arc::new(inner.clone()) as Keep`.
- D3D12's scratch field is `accel_scratch` (`scratch` is the barrier vector) (Task 3 Interfaces).
- `PendingBlases::apply(self)` consumes, and the type isn't `Clone` (both backends). Derive `Clone` or apply from a `&self` copy.
- `GroupLog::into_events` returns `Vec<(u32, GroupEvent)>` (`groups.rs` line 99), and `InFlight::events` is that type. `Arc<[GroupEvent]>` would drop the numbers: use `Arc<[(u32, GroupEvent)]>`.
- `instances_impl` is a `Tlas` method bound to the TLAS's maximum (`accel.rs` line 487). `TlasInstances::write` needs its own conversion.
- `AccelList` has no `is_empty`. `has_builds` means `!built.is_empty()`, not `!checks.is_empty()`.
- `Logical::retire` takes `Vec<RawBuffer>`, and the graveyard holds `RawHandles` (buffer and memory). Freeing a command pool there (Task 4 Step 5) needs a new graveyard entry kind.
- `TlasInstanceImpl` borrows its BLAS (`blas: &'a Arc<…>`), so the Q10 log needs an owned twin.
- Plan Q8: `DeviceLostReport::list` is the list's label (a `String`), not "the list id".

**M-2. The D3D12 decaying maps need no clone.** `D3d12CommandList::prefix(targets, decaying: &HashMap<…>, …)` already borrows each segment's map (`d3d12/command_list.rs` line 414). Spec §5.1 step 1 and plan Task 3 Step 1 can say "reuse".

**M-3. `Capabilities` is a full struct literal in all four backends** (`d3d12/mod.rs` line 644, `vulkan/mod.rs` line 1303, `metal/mod.rs` line 425, `wgpu/mod.rs` line 1926) and in the fake. Task 2 must add `reusable_lists: false` to each, Metal included (Mac-only compile), or Task 2's gate fails. Its Files list names only the `create_command_list` signatures.

**M-4. Task 5 Step 1 lists `build_tlas_from`, which Task 6 creates later.** Either move the `LoggedOp` for it to Task 6 (where Task 6's Files list already puts it) or swap the order.

**M-5. The §6 earliest-unfinished rule changes nothing today.**

- Task 1 Step 3's question is already settled: no `debug_group` implementation uses `seq` (`d3d12/command_list.rs` lines 966–983, `vulkan/command_list.rs` lines 533–535, `metal/command_list.rs` line 441, `wgpu/command_list.rs` lines 190–204). No `lost_info` fills `open_at`/`completed_at`, so `assemble`'s `by_number` (`lost.rs` lines 94–104) never runs. Only DRED (by label) and `LostInfo::list` (Metal) name lists.
- The rule is harmless to add, but recorded lists also break `by_number`'s premise that "numbers … increase in submission order". Say so in the doc comment.
- Define `submission` on the DRED path, which returns before choosing an entry, e.g. the earliest unfinished entry with that label.

**M-6. Fake-backend tests that their fake can't support or can't fail** (Task 2 Step 1):

- The fake's `capabilities` have `raytracing: false` and it implements no `create_blas`/`create_tlas`, so `a_list_with_builds_submits_full` can't create a TLAS. Extend the fake.
- `rebinding_after_finish_does_not_change_the_list`: `FakeCompute::snapshot` returns a new `Arc<()>` per call and `bind` does nothing, so "the Arc count shows it is held" proves nothing about rebinding. Test it at integration level only (Task 2 Step 7 already does).

**M-7. Replay details on Metal and wgpu** (Task 5):

- the replayed list must copy the `RecordedList` label (spec test 8);
- `resolve_timestamps` re-decides "written" at replay time, not at original record time as §4.1 says. That only matters for slots written by another list submitted between the two, but it is a cross-backend difference to note;
- Metal's `prepare_timestamp` can fail at replay ("sample pool exhausted"), an `Error::Value` at submit that §4.5 doesn't list;
- the wrapper/`*_with` split must keep `SnapCache` reuse for non-logging lists. Calling `c.snapshot()` in every wrapper would change one-shot behaviour.

**M-8. The Vulkan fallback of Task 1 Step 4 turns overlap into a timing-dependent `Error::Value`.** Test 1 ("5 times without waiting") would then fail or pass by timing. Prefer waiting on the previous timeline value (documented), or two bodies. Also, measured only on the RTX 3070 and the Linux box, the 5% decision says nothing about tilers, where `SIMULTANEOUS_USE` matters most.

**M-9. Padding instances need an address.** "an instance whose mask is 0" (spec §3.2) still needs a valid `AccelerationStructure`/`accelerationStructureReference`. Use 0: both APIs define a null reference as an inactive instance. It must then stay inactive across updates, which the core's same-count rule already ensures once I-2 is fixed. Say so in §3.2.

**M-10. Task 1 Step 2.4 deliberately resets an in-flight allocator on the shared Windows GPU.** That is undefined behaviour and can remove the device. The timestamps plan's Global Constraints never provoke real losses on Windows. The design never resets in flight, so drop the step.

**M-11. Spec §4.1 should say what reaches a recorded list through heaps.** `DescriptorHeap` slots and bindless contents are read at execution (`DescriptorHeap::set` waits for queued work using the heap, `heap.rs`). They are per-submit data like buffers, and `heap.track` must run on every submit, which Q-list item "heap tracking" covers.

**M-12. Vulkan already has a device-level `RESET_COMMAND_BUFFER` pool with timeline recycling.** It is `Logical::pool` (`vulkan/mod.rs` line 692) with `Inflight::{free, pending}` (used by `submit_async`, line 877, guarded by the `cmd` mutex). Task 4 Step 2 can reuse it instead of creating another.

**M-13. JS shape.** JS lists submit themselves (`CommandList.submit(): Promise<void>`, `js/compushady.d.ts` line 329), and JS has no label API at all. `recorded.submit()` would match the existing style better than `device.submit(recorded)`. `label`/`setLabel` would be the first labels in JS: fine, but say so.

**M-14. Front-end test coverage is short of spec test 12.** Task 7's C tests are "finish and submit three times, finish of a plain list, double free". Spec test 12 asks for tests 1, 2 and 4 in C, Python and JS. Task 9 ports 1 and 2 only. Either add them or narrow test 12.

---

## Rulings (controller, 2026-12-02)

I checked these findings against `8f116fa` myself before ruling:
- B-1;
- I-1 (`DeviceState::fixups` and the test `fixups_compare_first_use_with_the_last_list`);
- I-6 (Metal's `record` handles `Op::BuildTlas`);
- I-8;
- I-9 (`Logical::release_list` pushes straight to `free`);
- I-11 (Python `CommandList(device=None)` with `.submit()`);
- I-12 (`compushady_command_list_build_tlas` takes parallel arrays);
- M-13.

Every finding is adopted. The spec and the plan are amended as follows.

- **B-1: every reusable list keeps the operation log, on every backend.**
  - The log holds `Arc`s and small copies, so it costs little at record time and nothing per native submit.
  - The fallback replay is chosen before the device lock is taken:
    1. `submit_recorded` asks the body whether it can execute now (`RecordedImpl::ready()`);
    2. if not, it replays the log into a one-shot list and submits that through `submit_with`.
  - Metal and wgpu always replay.
  - The D3D12 in-flight fallback (if Task 1 finds double execution refused) and the Vulkan fallback (if `SIMULTANEOUS_USE` is ruled out) both use this. That also resolves M-8: no timing-dependent `Error::Value`.
  - Task 5 (the log) now comes before Tasks 3 and 4.
- **I-1: back-to-back submissions need no state *transitions*, but they get the hazard barriers** the list's writes require, as any two consecutive lists do.
  - Spec §4.2 and Q4 are corrected.
  - The fake test asserts "no transition whose before and after layouts or states differ", not "no fixups".
  - The tracker unit test is changed the same way.
- **I-2: a TLAS built by `build_tlas_from` records `max_instances` and its source in `Built`.** An `Update` across the two kinds of build (from instances, from a slice) is refused.
- **I-3: `TlasInstances` keeps the fence of the last submission that read it.** `write` while that fence is pending is `Error::Value("instances in use by the GPU")`. The spec's "must not" becomes a check.
- **I-4: `write` stores strong `Blas` clones** until the next `write`. Each submission that reads the instances adds the set to its fence's keep.
- **I-5: submit-time accel checks walk the list's builds in record order.** Entries from instances are resolved at their position. Record-time `check_update` is skipped for `build_tlas_from`.
- **I-6: on Metal, a one-shot list encodes `build_tlas_from` at record time.** Instances carry a write generation, and a one-shot Metal list whose recorded generation differs from the current one at submit is refused (`Error::Value`). Recorded lists re-encode, so they always see the current instances. The doc says portable code writes the instances before recording a one-shot list.
- **I-7: the submission number is taken with `fetch_add` under the device lock**, before the backend call. The full-barrier decision uses it.
- **I-8: Vulkan `finish` calls `flush_builds()` first.**
- **I-9: D3D12 gets `Logical::release_after(pair, value)`**, which puts pairs in `pending` with the value, for `D3d12Recorded::drop`.
- **I-10: the moving-instance test uses a one-shot `Build`**, then a recorded list that `Update`s.
- **I-11: Python follows the existing shape:** `CommandList(device=None, reusable=False)`, `list.finish()` returning a `RecordedList` with `submit()` and `submit_async()`. The capability is read the way the existing Python tests read capabilities; the task finds that by symbol.
- **I-12: C follows the existing shape:**
  - `compushady_tlas_instances_write` takes the same parallel arrays as `compushady_command_list_build_tlas`;
  - the capability goes through whatever capability accessor the C API has (by symbol); if there is none, Task 7 adds `compushady_device_has_reusable_lists`;
  - `finish` invalidates the list handle whether it succeeds or fails: the caller frees nothing.
- **I-13: new tests:**
  - overlapping submissions of a list with builds (5 submits, no waits, then a ray check);
  - a recorded list with a bindless pipeline (the D3D12 multi-segment path);
  - `finish` with a render pass open;
  - `submit` of a reusable list once.
- **M-1:** the names are corrected in the plan. The code wins where the plan is still wrong.
- **M-2:** no clone of the decaying maps.
- **M-3:** Task 2 adds `reusable_lists: false` to all four backends' `Capabilities` literals, Metal included, and fixes it on the Mac.
- **M-4:** `build_tlas_from`'s log entry moves to Task 6.
- **M-5:** the earliest-unfinished rule stays: it is cheap and future-proof. `submission` comes from the core table on every backend, DRED included.
- **M-6:** the fake rebinding test is dropped; the integration test covers it. The fake build test uses an `AccelList` entry without a real build.
- **M-7:**
  - replay copies the label;
  - the timestamp "written" runs are re-decided at replay, and the spec says so for Metal and wgpu;
  - Metal sample-pool errors at submit are returned as is;
  - one-shot lists keep their snapshot cache.
- **M-8:** resolved by B-1.
- **M-9:** padding instances use a null BLAS address (inactive) as well as mask 0.
- **M-10:** Task 1 Step 2.4 (resetting an in-flight allocator) is dropped.
- **M-11:** spec §4.1 says descriptor-heap and bindless contents are read at execution.
- **M-12:** Vulkan prefixes come from the existing resettable `Logical::pool`.
- **M-13:** JS uses `recorded.submit()`, with no labels.
- **M-14:** the C and JS tests are extended to spec test 12.
