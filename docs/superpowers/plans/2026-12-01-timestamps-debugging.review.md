# Review: timestamps, labels, debug groups and device-lost reports plan (2026-12-01)

Plan: `docs/superpowers/plans/2026-12-01-timestamps-debugging.md` (branch `timestamps-debugging`, 608257f).
Spec: `docs/superpowers/specs/2026-11-28-timestamps-debugging-design.md` (binding).
Code read: worktree at 608257f (main 9d0c529): `crates/compushady/src` (core, the four backends), `crates/compushady-capi`, `python/compushady`, `crates/compushady-wasm`, `js/`.

**Counts: 0 blocking, 7 important, 21 minor.**

## Summary

The plan is thorough and most of it is sound:

- the trait-method backend interface (Q1) and `run_with`;
- the pure parts: `GroupLog`, `stack_at`, `completed_at`, `check_range`, `runs`, `assemble` for a single list;
- the record-time "written" decision (Q2), which is what keeps every Vulkan `WAIT` copy and D3D12 resolve off never-written slots;
- the Vulkan reset-before-every-write (Q3): query commands on one query run in submission order, so reset, write and `WAIT` copy need no barrier between them;
- D3D12 query heaps and `ResolveQueryData`/`WriteBufferImmediate` into COPY_DEST destinations;
- the wgpu resolve buffer at offset 0 (Q16);
- D3D12 segment splits closing and reopening groups (Q7).

I traced the unit-test expectations (`groups`, `timestamps`, `lost`, `reached`) and they hold against the code shown. I checked every signature the planner flagged as unconfirmed (M-1 to M-3).

Seven things need fixing before execution:

1. Task 1 breaks the C API build (I-1).
2. Futures ignore the sticky loss, a detection point of spec §6.1 (I-2).
3. The faulting list is chosen by fence state, which is wrong after a real loss on Vulkan and Metal (I-3, Q11).
4. Metal: the encoder index Task 9 relies on is off by the flush encoders (I-4).
5. Metal: a timestamp after an encoder that closed for any reason but a render op lands on the wrong sample (I-5).
6. Metal: empty carrier encoders and an empty render pass may not sample at all, and Step 6 has no answer for that (I-6).
7. Process: Task 6 commits a test that compiles nowhere, and Tasks 8 and 9 run uncommitted code on the remotes (I-7).

## Spec coverage

| Spec | Plan | Verdict |
|---|---|---|
| §3.1 API, checks, inside-pass refusal, never written → 0, rewrite → newest | T4–T6; Q2 | Covered (Q2 narrows "earlier submitted"; in the errata) |
| §3.1 any heap type | T4 | Upload destinations are invalid on D3D12 (M-7) |
| §3.1 barriers (`CopyDst` at `TRANSFER`) | T4 `run_with` | Covered |
| §3.2 D3D12, Vulkan, wgpu rows; resets, masking | T4, T5; Q3, Q4, Q16 | Covered; MoltenVK period (M-12) |
| §3.3 Metal encoder rules, period correlation | T6; Q5, Q18 | Covered in shape; I-5, I-6, M-13 |
| §2 "works on every backend" | Q16 | wgpu over Metal and browsers report false: not in the errata (M-17) |
| §4 labels, `label()`, mappings, debug utils always | T2; Q12, Q13 | Covered; thread safety (M-8) |
| §5 groups, markers, 64-byte names, mappings | T3; Q6, Q7 | Covered |
| §6.1 `DeviceLost`, report, `breadcrumbs`, env, `is_lost`, sticky | T1, T7; Q8, Q9 | Covered, except futures (I-2) and creations (M-5) |
| §6.1 detection at submit, waits, futures, readback, present | T1 | Futures missing (I-2); Metal readbacks (M-6) |
| §6.2 D3D12 DRED | T7; Q19 | Covered; node choice (M-14), singleton device (M-15) |
| §6.2 Vulkan markers, device fault | T8 | Covered; list choice (I-3), `Send` (M-9) |
| §6.2 Metal encoder status | T9 | Covered in shape; index alignment (I-4), list choice (I-3) |
| §6.2 wgpu reason only | T1 | Covered (M-21) |
| §7 C, Python, JS | T10–T12 | Covered (M-1, M-19) |
| §8 tests 1, 3 | T4–T6 | Covered; Metal empty encoders (I-6) |
| §8 test 2 | T6 | Covered; hook name (M-16), process (I-7) |
| §8 tests 4, 5 | T2, T3 | Covered |
| §8 test 6 | T1, T7, T8 | Covered; flaky blocked-wait test (M-4), env var (M-18) |
| §8 test 7 | T7 (`#[ignore]`) | Written, not run (Q15) |
| §8 test 8 | T10–T12 | Covered |

No spec requirement is missing a task. The gaps are inside tasks: I-2, M-5, M-6 and M-7.

## Open questions

| Q | Verdict |
|---|---|
| Q1 trait methods, `PassCommand::Group`, `run_with` | Agree. `run_with` keeps `run`'s poisoning; deleting `run_unchecked` is safe (its only caller is `run`). |
| Q2 "written" decided at record time | Agree. It is what makes every `WAIT` copy safe. |
| Q3 version-1 entry points, reset before every write | Agree. The Vulkan spec orders query commands on the same query in submission order, so reset → write → `WAIT` copy (and a later reset after a copy) needs no barrier. `vkCmdResetQueryPool` is outside passes because the core refuses timestamps there. |
| Q4 no masking | Agree. Bits above `timestampValidBits` read as zero. |
| Q5 speculative end samples, private store | Agree with the design. Two holes to fix: I-5 (`last_end`) and I-6 (empty encoders). |
| Q6 group boundaries end the open encoder | Agree. Command-buffer debug groups cannot be pushed while an encoder is open. |
| Q7 groups in passes close in them; D3D12 split reopens | Agree. Splits never happen inside a pass, and an untracked pass's segment boundaries fall outside its own groups. |
| Q8 what counts as lost | Agree. Consequence to document: on Metal any failed command buffer (out of memory, not permitted, page fault) makes the whole device lost for good, though Metal itself keeps running later command buffers. |
| Q9 alive checks | Agree with the rule. The implementation misses futures (I-2) and backend creations that themselves report a loss (M-5). |
| Q10 `BackendOptions` literals | Agree. I count the same 11 sites. |
| Q11 faulting list = earliest unfinished fence | **Disagree** (I-3). After a loss, Vulkan's timeline query fails, so every list reads "not done", and the oldest list still in the table is blamed. On Metal a failed command buffer reads "done" and later command buffers keep running. Pick the list from the reached sequence numbers instead. |
| Q12 label storage | Agree: clones share, views own theirs, Metal pipeline and sampler labels are read-only. The native call must run under the label lock (M-8). |
| Q13 messenger appends objects and groups | Agree. The layer already names objects; Task 3's test settles the order of `pCmdBufLabels`. |
| Q14 fresh devices for loss tests | Agree. |
| Q15 real-loss tests | The user's decision. See the consequences below. |
| Q16 wgpu | Agree on timestamps. `resolve_query_set` needs `QUERY_RESOLVE` at a 256-byte offset, which a `MAP_READ` buffer cannot have. The "every backend" departure needs an erratum (M-17). |
| Q17 C report storage | Agree. "Until the next failing call" is looser than the spec's "until the next call": add an erratum (M-17). |
| Q18 Metal period | Agree with the correlation. Prefer detecting the CPU unit at run time over Step 7's manual branch (M-13). |
| Q19 DRED process-wide | Agree, with one more caveat: D3D12 devices are singletons per adapter, so a "breadcrumb" device opened while another device on the same adapter is alive is that device, without DRED (M-15). |
| Q20 hidden hooks | Agree, except the name: the spec calls the hook `debug_encoder_count` (M-16). |

### Q15, consequences

- **If the user runs the tests:** each run resets the shared RTX 3070 (TDR, about 2 s). Any other project's GPU job on that card at that moment loses its device too, and so may the desktop session. The Linux run resets that box's GPU for every client.
- **If the user declines:** these stay unexercised outside their pure mappers:
  - DRED parsing (node choice, context strings, the `last` index);
  - NV checkpoint and `VK_EXT_device_fault` decoding;
  - the Metal encoder-status mapping, including the index alignment of I-4;
  - the faulting-list choice of I-3.

  The hook tests only prove the report's shape. Running each platform once at a quiet time is worth it after I-3 and I-4 are fixed.
- **Either way**, Task 13's report must list the commands. The doc comment's nvidia-smi gate replaces the retired GPU slot lock, and the errata records that.

## Important

**I-1. Task 1 breaks the C API build.** *(Task 1, Step 4 / Step 11)*

- `compushady-capi`'s `fail` matches `cs::Error` exhaustively, with no wildcard arm (`crates/compushady-capi/src/lib.rs`, `fn fail`).
- Task 1 adds `Error::DeviceLost` and touches the capi only for its `BackendOptions` literal. Task 1's W gate (`cargo test -p compushady-capi`, `cargo build -p compushady-capi`) and the L and M gates therefore fail to compile until Task 10.

Fix: in Task 1, add `pub const COMPUSHADY_ERROR_DEVICE_LOST: i32 = 13;` and the arm `cs::Error::DeviceLost { .. } => COMPUSHADY_ERROR_DEVICE_LOST` to `fail`. Task 10 then adds only the report. Python's `_raise` maps 13 to a plain `Exception` until Task 11, as before.

**I-2. Futures ignore the sticky loss.** *(Task 1, Step 5 `fence.rs`; spec §6.1 "GpuFuture completion")*

Task 1 changes only `wait` and `wait_blocking`. `GpuFuture::poll` still:
- returns `Poll::Ready(Ok(()))` when `fence.is_done()`;
- uses the `register_waker` path on WebGPU;
- returns the slot's result as is.

So after `debug_lose`, `fence.await` succeeds on a done fence. After a real D3D12 removal it succeeds too, because a removed fence reads `UINT64_MAX`.

Fix:
- `poll` checks `fence.lost.check()` first;
- it passes the slot result and the `is_done` shortcut through `fence.lost.observe(...)`;
- add to `device_lost.rs` an `.await` of a done fence after `debug_lose`, run with the `block_on` the async tests use, expecting `is_hook`.

**I-3. The faulting list is chosen by fence state, which fails after a real loss.** *(Task 7, Step 3 `assemble`/`record`; Q11)*

How `done()` behaves on each backend:
- **Vulkan:** `Logical::value_done` is `get_semaphore_counter_value(t).is_ok_and(..)`. After `VK_ERROR_DEVICE_LOST` the query fails, so every list reads "not done".
  - `record` prunes finished lists only when the next list is recorded. A list that finished after the last record (the usual case: frame N finishes, frame N+1 hangs) is still at the front of the table.
  - `assemble` then blames frame N. With buffer markers, `mine()` finds frame N's numbers, so the report shows its closed stack and wrong `last_completed`.
- **Metal:** `is_done` is `Completed | Error`, so the failed command buffer reads done. Metal keeps running later command buffers, so `lists.last()` is a later, healthy list.
- **D3D12 without DRED:** the same `lists.last()` fallback.

The single-list real-loss test passes all the same, because earlier one-shot lists were waited and pruned. So the bug would ship unnoticed.

Fix:
- Choose by sequence numbers, which are device-wide and increase in submission order. The faulting list is the earliest list whose last event number is above the highest reached number. If no list qualifies, use the list containing the highest reached number.
- Use fence state only when no numbers were reached, and latch `done` to true once seen, so a later failing query can't flip it.
- On Metal, `LostInfo` should name the failed command buffer's list: add a `list: Option<u64>` id, or the label, that `MetalFence` knows. `assemble` then uses that list.
- Add a unit test with frame 1 done-but-unpruned (`done: false`) and frame 2 partly reached.

**I-4. Metal: encoder states and `seqs` are matched by index, but not every encoder pushes to `seqs`.** *(Task 9, Step 3 / Step 4; Task 6 `ListSamples::flush`)*

- `reached(states, seqs)` pairs `MTLCommandBufferEncoderInfo[i]` with `seqs[i]`.
- Task 9 pushes to `seqs` only in `begin`, `begin_render` and `render_op`.
- Task 6's `ListSamples::flush` opens `cb.blitCommandEncoder()` directly, at every `resolve_timestamps` and at submit. Each such encoder shifts every later index by one, so the report names the wrong encoder's groups.

Fix:
- Create every encoder through one helper that also pushes `(last_seq, last_seq)` and sets the label: `begin`, `begin_render`, `render_op`/`encode_pass`, the flush and the carrier blits.
- Or label encoders `"#<n> <group>"` and match `MTLCommandBufferEncoderInfo.label` by its index prefix, which survives any encoder compushady forgets to count.
- Add a `reached` unit case with a flush encoder in the middle.

**I-5. Metal: `last_end` is only set by `render_op`, so timestamps land on the wrong sample.** *(Task 6, Step 4 `write_timestamp`; Q5)*

`write_timestamp` uses `self.open...end`, or else `self.last_end.take()`. But:
- `close()` is also called by `full_barrier`, by hazards in `encoder_for`, by `EndRender`, and by group boundaries (Q6). None of them records the closing encoder's end sample, so a timestamp right after them becomes a pending start.
- `last_end` is never cleared when a later encoder opens. The sequence `render_op` (sets `last_end` = X), dispatch (opens E2), `full_barrier` (closes E2), `write_timestamp` maps the slot to X, the end of the render op, before E2 ran.

In test 1, `begin_render`'s end sample is never used either: ts 3 rides on the next dispatch's start.

Fix:
- `close()` stores the closing `Open::end` into `last_end`.
- Opening any encoder (`begin`, `begin_render`, `render_op`) clears it.
- `write_timestamp` uses `open.end`, else `last_end`.
- Add a `metal_encoder_boundaries` case: dispatch, `barrier`, `write_timestamp`, dispatch. It expects 2 encoders, and the slot resolves between the two dispatches' samples.

**I-6. Metal: empty carrier encoders and an empty render pass may not sample.** *(Task 6, Steps 1, 4 and 6; Task 4 test 1)*

Several paths sample on an encoder with no work in it:
- two timestamps with nothing between them;
- a pending start at `resolve_timestamps` or `submit`;
- test 1's pass, which is a clear with no draws, so its vertex stage never runs, and `sample_render` puts the start sample at `startOfVertexSampleIndex`.

Whether Apple GPUs write samples for an encoder or stage that does no work is unverified. If they don't, the resolved value is `MTLCounterErrorValue` (`u64::MAX`) or 0. That breaks:
- `resolve_rules` (`first[1] != 0`);
- test 1's `t[2] <= t[3]` and `t[3] - t[2]` (underflow).

Step 6 attributes those values only to resolve ordering.

Fix: make Step 3 a spike on the Mac before the rest of Task 6. Resolve one empty blit encoder's start and end samples, and one clear-only render pass's vertex-start and fragment-end samples. Then:
- if the empty encoders don't sample, give carrier blits one real command: `fillBuffer` of 4 bytes into a per-device 16-byte private scratch buffer;
- for render passes, use `startOfFragmentSampleIndex` when the vertex start is invalid. The core knows at `flush_pass` whether the pass has draws, so it can pass that in `RenderPassImpl`.

Add both outcomes to Step 6.

**I-7. Process: commits that compile nowhere, and remote runs of uncommitted code.** *(Task 6 Steps 1–2 and 5; Task 8 Steps 1 and 5; Task 9 Step 5)*

**Task 6 Step 2** commits `metal_encoder_boundaries`, which calls `encoder_count`, before `encoder_count` exists. That commit compiles on no platform, which breaks bisection and every gate run from it. And the "failing state" it is meant to show isn't observable anyway:
- `metal_encoder_boundaries` iterates `ts_devices()`;
- `ts_devices()` drops Metal while `timestamps` is false;
- so once the code compiles, the test passes vacuously on the Mac.

Fix for Task 6:
- Step 1 adds, with the test, the core hook (`CommandList::debug_encoder_count` and the `CommandListImpl` default returning 0), which compiles everywhere.
- The test iterates `devices()`. For Metal it first asserts `device.capabilities().timestamps` (the M2 Pro samples at stage boundaries), so the red state is a real assertion failure on the Mac.
- Commit, archive, see it fail; then implement. Step 5's WIP commit is fine, since Metal code compiles only on the Mac and the core part builds.

**Task 8 Step 1** runs the new `amd_markers_reach_the_last_event` "on Linux after a copy", and Step 5 runs the implementation there, both before Step 6's commit. The copy is of `HEAD`, so the remote runs the old code. **Task 9 Step 5** does the same on the Mac, before Step 6's commit.

Fix for Tasks 8 and 9: commit the test first (it compiles and skips everywhere), and commit before every remote run. That is, move each "Commit" step before the remote "Run" step, as Task 6 Step 5 does with its WIP commit.

## Minor

**M-1. The capi test's `compushady_device_create_buffer` call has the wrong arity.** *(Task 10, Step 1)*
The real signature is `(device, heap_type_id, size, stride, format, heap, heap_offset, sparse, resource)`. Use `compushady_device_create_buffer(device, 2, 16, 0, 0, ptr::null(), 0, 0, &mut rb)`. The other C functions the tests use exist as written: `compushady_device_submit(device, list, &mut fence)`, `compushady_fence_wait`, `compushady_default_backend`, `with_list`, `owned_string`.

**M-2. `TextureDesc` has no `Default`.** *(Tasks 2, 3 and 4 tests)*
`TextureDesc { width, height, format, ..Default::default() }` doesn't compile. Use `TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)`, as `tests/render_pass.rs` does. `SamplerDesc::default()`, `RenderPassDesc { color, depth }`, `ColorTarget { view, load, store }` and `Load::Clear([f32; 4])` are as the plan writes them.

**M-3. wgpu `checked` already returns `Error::Value`.** *(Task 5, Step 3)*
`Gpu::checked<R>(&self, f: impl FnOnce() -> R) -> Result<R>` is private to `wgpu/mod.rs`, which is where `create_timestamps` goes. Drop the `.map_err(|e| Error::Backend(..))`: it turns a validation error into a backend error. Write `let set = gpu.checked(|| ...)?;`.

**M-4. `a_blocked_wait_returns_the_loss` races, and does not test a blocked wait.** *(Task 1, Step 8)*
The wait returns when the GPU finishes, about 2 ms. If the main thread is descheduled that long between `spawn` and `debug_lose`, which is likely on this busy machine, the wait returns `Ok` and the test fails. Fix:
- record about 20 dispatches of `long_compute(1 << 20)` in one list (about 50 ms, still far from a TDR);
- have the thread signal a `std::sync::Barrier` right before `fence.wait()`;
- call `debug_lose` after the barrier.

The test then proves the documented rule: a wait that was in progress returns the loss.

**M-5. Backend creations that report a loss don't make it sticky.** *(Task 1, Step 7; Q9)*
`vkerr` now returns `DeviceLost` from any Vulkan call (allocations, mapping, creations), but only submits, waits and present go through `Lost::observe`. A creation returning `VK_ERROR_DEVICE_LOST` leaves `is_lost()` false. Fix: wrap the backend calls of the `Device::create_*` methods in `self.lost.observe(...)`, through one helper.

**M-6. Metal never detects a loss outside `MetalFence::wait`.** *(Task 1 Step 7, Task 9)*
- `lost_reason` keeps the default `None`, so readbacks don't detect anything.
- A failed command buffer nobody waits on is never seen.

Fix: register a completed handler on each list's command buffer. With breadcrumbs it fills `gpu.failure`; in every case it stores the reason in `Gpu`. `lost_reason` returns that reason.

**M-7. Resolving into an Upload buffer is invalid on D3D12.** *(Task 4, Step 4; spec §3.1 "any heap type")*
D3D12 Upload resources stay in GENERIC_READ (`d3d12/resource.rs`), and the GPU cannot write them. Either refuse `HeapType::Upload` destinations in the core with `Error::Value` (and add an erratum), or prove it works on every backend in `resolve_rules`.

**M-8. Native naming runs outside the label lock.** *(Task 2, Step 3)*
`vkSetDebugUtilsObjectNameEXT` requires external synchronization of `objectHandle`. Two threads labelling clones of one resource race. Call `self.inner.set_label(label)` while holding the label mutex.

**M-9. `Markers::Amd { ptr: *mut u32 }` makes `Logical` neither `Send` nor `Sync`.** *(Task 8, Interfaces / Step 2)*
`Logical` is shared as `Arc<Logical>` across threads, and has no `unsafe impl Send/Sync`, so this doesn't compile. Store the mapping in a small wrapper with `unsafe impl Send + Sync`, or as a `usize`. Also pick a HOST_COHERENT memory type explicitly: `memory_type(bits, HeapType::Readback)` may return a cached, non-coherent type, which would need an invalidate before reading.

**M-10. Task 9 misses the other `MetalFence` constructor.** *(Task 9, Files)*
`metal/mod.rs` creates a command buffer and `MetalFence` of its own around line 280 (the synchronous path). The new fields `seqs` and `gpu` must be set there too. List it, and say whether that command buffer gets `errorOptions`: it shouldn't need breadcrumbs.

**M-11. The in-flight table keeps backend fences, and with them resources, alive.** *(Task 7, `Lost::record`)*
`D3d12Fence` holds `keep: Vec<IUnknown>`, and the other fences hold their command buffers. The table keeps up to 64 of them until the next submit prunes it. Store a `Weak<dyn FenceImpl>` and treat a dropped fence as done (with the latch of I-3).

**M-12. MoltenVK updates `timestampPeriod` at run time.** *(Task 4, Step 7; Task 6 Step 9)*
Reading `props.limits.timestamp_period` once at logical-device creation can be stale on MoltenVK. In `timestamp_period_ns`, call `get_physical_device_properties` again; it is cheap.

If MoltenVK's timestamps then fail test 1 rather than skip, the plan should say to stop and report, not weaken the test. Spec §8 expects MoltenVK to run it when Metal does.

**M-13. Detect Metal's CPU timestamp unit at run time.** *(Task 6, Steps 3 and 7; Q18)*
Step 7 asks a human to spot a 41x error. Instead, `Correlation` can compare the CPU delta of its two pairs with `Instant` elapsed over the same interval:
- a ratio near 1 means nanoseconds;
- a ratio near 0.024 means 24 MHz mach ticks, so multiply by `mach_timebase_info`.

That removes the branch and works on any Mac.

**M-14. DRED: prefer the node that is part way through.** *(Task 7, Step 5)*
Lists queued after the hung one also have `last < count` (with `last == 0`), and the head-to-tail order of the node list isn't documented. Pick the first node with `0 < last < count`, and fall back to the first with `last < count`. Also compare the node's `pCommandListDebugNameW` with the label of the list I-3 picks.

**M-15. D3D12 devices are singletons per adapter.** *(Task 7, Step 5; Q19)*
While any device on the adapter is alive in the process (Python's shared device, an earlier test's device), `D3D12CreateDevice` returns that device, and DRED settings applied afterwards don't reach it. `breadcrumb_kind()` then says "dred" anyway. Say this in the `BackendOptions::breadcrumbs` doc and in Q19's errata line. `device_lost_real.rs` is fine, since it creates only breadcrumb devices.

**M-16. Name the hook as the spec does.** *(Task 6, Interfaces; Q20)*
Spec §8 test 2 names it `debug_encoder_count`, like the other `debug_*` hooks. Call it `CommandList::debug_encoder_count()`; the backend method keeps its name.

**M-17. The errata miss several departures.** *(Task 13, Step 3)*
Add:
- §2/§3.2: wgpu over Metal and wgpu in browsers report no timestamps (Q16);
- §6.1: on Metal any failed command buffer is a loss (Q8);
- §7: the C report lives until the next *failing* call (Q17);
- §8: the hook names (Q20, after M-16);
- the Upload ruling (M-7);
- the D3D12 singleton caveat (M-15).

**M-18. `COMPUSHADY_BREADCRUMBS=1` in the environment breaks the hook tests.** *(Task 1, Step 8; Task 7)*
`is_hook` requires `report: None`, but `discover_with` ORs in the environment variable. Match `report: _` where the report isn't the point, or skip with a message when the variable is set.

**M-19. The C report must be stored after `set_error`.** *(Task 10, Step 3)*
`set_error` clears `LAST_LOST`, and `fail` calls `set_error`. Say explicitly that `fail` stores `LAST_LOST` after its `set_error` call, or the report is always cleared.

**M-20. A weak assertion in the groups test.** *(Task 3, Step 5)*
`balanced_groups_submit_and_one_shots_still_work` asserts only `words_of(..).len() == 64 * 64`, which any buffer satisfies. `LONG` with `ITER = 4` is deterministic. Compute the expected words on the CPU (two list dispatches and one one-shot, from zero) and compare, so the test shows the groups didn't disturb the work.

**M-21. wgpu's lost callback also fires on drop.** *(Task 1, Step 7)*
wgpu calls the device-lost callback with `DeviceLostReason::Destroyed` when the device is destroyed or dropped. Don't record that reason as a loss: it is harmless at drop, but wrong after an explicit `destroy`.
