# Review: dispatch_rays_indirect plan (2026-12-02)

Plan: `docs/superpowers/plans/2026-12-02-dispatch-rays-indirect.md` (branch `rays-indirect`, db1eff4).
Spec: `docs/superpowers/specs/2026-12-02-dispatch-rays-indirect-design.md` (binding; Q6 is the user's ruling).
Code read: the worktree at db1eff4 (main 8f116fa): the core (`lib.rs`, `command_list.rs`, `raytracer.rs`, `tracker.rs`, `scratch.rs`, `fence.rs`, `backend/mod.rs`), the D3D12, Vulkan and Metal backends, `tests/{command_list,raytracing,indirect}.rs`, `tests/debug_common`, `python/compushady`. Step 6's branch (`compushady-timestamps`, a7b7b7b) for its changes to `compushady-capi/src/lib.rs`, `python/compushady`, `backend/metal/{command_list,mod}.rs` and the other files the plan edits. Crate sources: ash 0.38.0, windows 0.62.2, objc2-metal 0.3.2.

**Counts: 0 blocking, 2 important, 10 minor.**

## Summary

The plan is sound, and close to the code:

- the shared `check_indirect_args` and the Q6 commit;
- the validation order (spec §6), all before the tracker moves; the fake-backend tests trace correctly against the real `Log`, `FakeList` and tracker (a first use goes to the submit fix-ups, so `["Copy", "barriers", "DispatchRaysIndirect"]` holds);
- `rays_indirect_args_access` and the three backend answers;
- D3D12:
  - the descriptor layout: 16 + 3 x 24 = 88 bytes of tables, then three u32s, padded to 104 at 8-byte alignment. The two `const` asserts pin it to the `windows` struct.
  - the template at the first 64-byte boundary after the tables (64 when every table is empty, past the 32-byte raygen record);
  - the `(DISPATCH_RAYS, 104)` signature in the existing cache;
  - slots at multiples of 104, so 8-byte aligned;
  - `CopyBufferRegion` needs no alignment;
  - the chunk's state machine, and Q7's reset in `split()`. I checked that each segment is its own `ExecuteCommandLists` (`submit_segments`), so a chunk really is in COMMON at a segment's start. `begin_op` runs before the slot is taken, so a split before an untracked operation resets the flags first.
  - the pool tickets on every path: Drop with 0, submit's `Err` with `executed`, and `Ok` with `value`.
- Vulkan:
  - the feature read and enable;
  - every buffer has `INDIRECT_BUFFER`, and non-sparse buffers on a `raytracing` device have `SHADER_DEVICE_ADDRESS` and `DEVICE_ADDRESS` memory (`resource.rs`, `allocate`);
  - `Indirect` at `INDIRECT` maps to `INDIRECT_COMMAND_READ` at `DRAW_INDIRECT`, the stage where the Vulkan spec consumes `VkTraceRaysIndirectCommandKHR`;
  - buffer device addresses plus a 4-byte-aligned offset meet VUID-03634.
- Metal:
  - slots are 256 bytes apart, so the `b1023` constant-buffer offset meets macOS's 256-byte rule, and `slot + 16` meets the indirect buffer's 4-byte rule;
  - compute encoders are serial and the slot buffer is tracked, so Metal orders the patch write before both of the next dispatch's reads;
  - an untracked argument buffer written earlier in the encoder gets the `memoryBarrierWithScope` that `encoder_for` emits on `untracked_hazard`, and the patch kernel reads it as a shader. So no `split` is needed, as the spec says.
  - The patch adds no encoder, so step 6's timestamps, `seqs` (one entry per `note_encoder`) and `debug_encoder_count` are unaffected.
- `debug_common::block_on` is correct: the park token covers a wake before `park`, the loop covers spurious unparks, and `GpuFuture` wakes through its waiter thread on native backends.

Step 6 interplay: I diffed step 6's branch against 8f116fa. Every anchor the plan inserts next to still exists there:

- **C:** `compushady_raytracer_dispatch_rays_submit`, `compushady_command_list_dispatch_rays`, `mod tests`, and the helpers `guard`, `obj`, `out`, `bytes_arg` and `with_list`. `BackendKind` is imported at the crate root. `compushady_command_list_free` after a submit matches the documented "consumed, free as usual".
- **Python:** the `_sig` lines, `class RayTracer`'s `dispatch_rays_submit`, `CommandList.dispatch_rays`, `DRAW_INDEXED_INDIRECT_ARGS_SIZE = 20` and `dispatch_rays_async`.
- **Metal:** the `accel_scratch` field and initializer, the Drop and submit give-backs, and the `Op::DispatchRays` arm in `record_op`.

Step 6 also changes Vulkan `mod.rs`, `command_list.rs` and `resource.rs`, the core `command_list.rs` and `backend/mod.rs`. The plan's anchors in those files survive too (M-9).

Signatures I checked (the planner flagged them as unconfirmed):

- **ash 0.38** `cmd_trace_rays_indirect(cb, &raygen, &miss, &hit, &callable, vk::DeviceAddress)` takes references, not slices, in that order. `ray_tracing_pipeline_trace_rays_indirect` exists as a field and as a builder.
- **windows 0.62** `CopyBufferRegion<P0, P2>(dst, dst_offset, src, src_offset, bytes)` takes `Param<ID3D12Resource>`, so `&ID3D12Resource` works. `ExecuteIndirect` is as the plan calls it, and `D3D12_DISPATCH_RAYS_DESC` is `repr(C)`.
- **objc2-metal 0.3.2** has every name the plan uses, including `newBufferWithLength_options`, `MTLResourceOptions::StorageModeShared` and `setLabel`. One call is mistyped (M-2).

Two things need fixing before execution:

1. Q7's segment reset is the path Sandtable will take every frame, and no test reaches it. The plan says only a heap or bindless `RayTracer` can reach it, which is wrong (I-1).
2. Test 1 claims to exercise the tracker's barrier, but neither Vulkan nor Metal can tell when it is missing (I-2).

## Spec coverage

| Spec | Plan | Verdict |
|---|---|---|
| §3.1 calls, constant, naming | T2 | Covered |
| §3.2 layout, 4-byte offset, zero sizes, limits in the docs | T1, T2, T3 test 4, T8 | Covered |
| §3.3 no flag; Vulkan feature read and enabled | T3 Step 3 (Q1) | Covered |
| §4 `Op::DispatchRaysIndirect` and its name | T2 | Covered |
| §4.1 template, slots, copies, transitions, signature, `COPY_SOURCE` | T4 (Q7–Q9) | Covered; Q7 untested (I-1) |
| §4.2 recording, cached address, usage, barriers | T3 | Covered (M-3) |
| §4.3 slots, patch kernel, one encoder, hazards, zero sizes | T5 (Q9, Q10) | Covered (M-1, M-2) |
| §4.4 wgpu | T2 | Covered |
| §4.5 timestamps, labels, breadcrumbs | T4, T5 | Covered (DRED already names `CopyBufferRegion` and `ExecuteIndirect`) |
| §5 access per backend, merges, fenced heap pipelines, untracked patches | T2, T4, T5 | Covered |
| §6 rules 1–9, order, no poisoning | T1, T2, T3 test 6 | Covered |
| §10 Q6 `dispatch_indirect` tightened, own commit, `tests/indirect.rs` | T1 | Covered |
| §7 C, Python, JS note, READMEs | T6, T7, T8 | Covered |
| §8 tests 1, 3 | T3 | Covered; the barrier is not observable on Vulkan or Metal (I-2) |
| §8 tests 2, 4, 5, 6, 7 | T3, T5 | Covered (M-8) |
| §8 test 8 validation | W2, L, M lines | Partly: VUIDs are not checked in `command_list.rs` (M-5), and `indirect.rs` has no debug devices (M-6) |
| §8 test 9 Python mirrors 1, 4, 6; C | T6, T7 | Python's test 6 is a subset with no erratum (M-7) |

No spec requirement lacks a task. The gaps are inside tasks: I-1, I-2, M-5 and M-7.

## Open questions

| Q | Verdict |
|---|---|
| Q1 feature required with `rayTracingPipeline`, still read | Agree. |
| Q2 stub arms, `RAYS_INDIRECT_NOT_YET` | Agree. Each commit's skip list matches what that commit implements, and the stubs poison only lists that the GPU tests skip. |
| Q3 test placement, `block_on` erratum | Agree. Every copied helper is used in both files, so there are no dead-code warnings in the test binaries. |
| Q4 wgpu `Unsupported` via `create_raytracer` and the fake | Agree. |
| Q5 fake `RayTracer`, switches, `barrier_after` | Agree. `Access` and `Stages` derive `PartialEq` and `Debug`, and `Log`'s `Default` still derives. |
| Q6 helper scope, sparse only for rays | Agree. Acceleration structures need no rule: their `info().buffer` is `None` on all three backends, so "is a buffer" refuses them. No existing test or JS/Python caller uses an unaligned offset or a Readback buffer. |
| Q7 per-chunk flag reset by `split()` | Agree with the design, which I traced through `begin_op`, `start_segment`, `split` and `submit_segments`. It needs a test (I-1). |
| Q8 signature in the existing cache | Agree. |
| Q9 own pool, label | Agree. Tickets are correct on every path. |
| Q10 divisors from the pipeline's threadgroup size | Agree. `rt_emulation` is behind `dxc` and `spirv-cross`, and `MetalCompute::threads` comes from the blob's `workgroup_size`. Drop the unused accessor (M-1). |
| Q11 anchor-only edits | Agree. The anchors survive step 6 (checked). The list of files step 6 touches is incomplete (M-9). |
| Q12 C test with Rust-made objects, uploaded arguments | Agree. It runs every backend in one process, though (M-4). |

## Important

**I-1. Q7's segment reset is never exercised, and is reachable without a heap `RayTracer`.** *(Task 4 Step 4–5; "Self-review notes", hard to test; Q7)*

The self-review says the reset "runs only with a heap or bindless `RayTracer`". It doesn't. Any heap or bindless operation between two `dispatch_rays_indirect` calls of one list cuts the list in two:

- `begin_op` splits before the untracked operation;
- `record` splits again after it;
- the second ray dispatch then takes slot 2 of the same chunk in a later segment, where the flag must read "not `INDIRECT_ARGUMENT`".

If the reset were wrong, D3D12 would get a transition whose `before` doesn't match the real state. The debug layer reports that as an error; a release run has undefined behaviour, and possibly a removed device. This is the normal case for a renderer like Sandtable, whose frames are full of heap and bindless work. The plan's GPU tests use only slot-bound pipelines with no untracked operation, so all of them stay in one segment.

Fix:

- Add `rays_indirect_across_a_segment_split` to `tests/command_list.rs` (Task 3, running on D3D12 from Task 4) with, in one list:
  - `dispatch_rays_indirect` with `(4, 4, 1)` at offset 0;
  - a heap compute dispatch, as in `tests/heap.rs` (a `DescriptorHeap` and `ComputeDesc { heap: Some(&heap), push_size: 4, .. }`) that increments a buffer;
  - `dispatch_rays_indirect` with `(9, 1, 1)` at offset 12, into rebound UAVs.
- Check both coverages, the increments, and `no_hazards` under W2 (GPU-based validation): a wrong reset is a D3D12 error there.
- Skip devices without `DescriptorHeap` support, as `tests/heap.rs` does.
- Correct the self-review note.

**I-2. Test 1's barrier is invisible to the Vulkan layer and to Metal, so a missing barrier would likely still pass.** *(Task 3 Step 1 `rays_indirect_args_written_by_a_dispatch`; spec §8 tests 1 and 8)*

The spec says test 1 exercises "the tracker's barrier between the compute write and the indirect read", and that test 8's validation layers fail on a hazard. Only D3D12 can catch a missing barrier:

- **D3D12:** the CPU debug layer checks `CopyBufferRegion`'s source state. A missing transition is an error.
- **Vulkan:** `vkCmdTraceRaysIndirectKHR` reads its arguments through a device address, with no `VkBuffer`. Synchronization validation tracks accesses by buffer range, so it has nothing to attribute that read to, and a missing `SHADER_WRITE` → `INDIRECT_COMMAND_READ` dependency goes unreported. Device-address accesses are a documented syncval limitation.
- **Metal:** there is no hazard validator, and the tracker's answer only sets flags.

That leaves the coverage check. The writer is one thread writing three words, which finishes in microseconds, long before the ray dispatch's argument fetch on most GPUs, with or without a barrier.

Fix:

- Make the writer slow. Run a dependent multiply-add chain first, about 1 ms as in `debug_common::LONG`, and write `(13, 7, 2)` from its result (for example `13 + (v & 0)` with `v` the chain's value, so the compiler keeps the loop). Without the dependency, the fetch reads zeros and test 1 fails.
- Once, in Task 3 (Vulkan), Task 4 (D3D12) and Task 5 (Metal), run test 1 with a local, uncommitted patch that skips `resource_use(args)` in `CommandList::dispatch_rays_indirect`. Confirm the test fails, and write the outcome in the report. If a backend still passes, say so: the barrier is then untested there.
- Add an erratum to §8 test 8: on Vulkan the layer cannot see the argument read; the slow writer and the negative run stand in for it.

## Minor

**M-1. New dead code on Linux and the Mac.** *(Task 4 Step 1; Task 5 Step 3)*

- `scratch.rs` allows dead code only on wasm32. On Linux nothing uses `PatchSlots`, `PATCH_CHUNK` or `PATCH_LABEL`, so every Linux build gains dead-code warnings.
- On the Mac, `MetalCompute::threads()` is never called: `encode_rays_indirect` reads the field directly.

Fix: put `#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]` on the three items, the pattern `backend/mod.rs` already uses, and drop the accessor.

**M-2. `RayConstants::Buffer` binds a double reference.** *(Task 5 Step 3, `encode_into`)*

`if let Some(c) = &constants { match c { RayConstants::Buffer(b, offset) => ... Some(b) ... } }` binds `b: &&ProtocolObject<dyn MTLBuffer>`. `setBuffer_offset_atIndex` takes `Option<&ProtocolObject<dyn MTLBuffer>>`, so this doesn't compile. Write `Some(*b)`, or `match constants { Some(RayConstants::Buffer(b, offset)) => ... }` by value.

**M-3. `VulkanResource` has three literals, not one.** *(Task 3 Step 4)*

The grep `"VulkanResource {"` finds the struct and the view literal (`resource.rs` ~787). It misses the buffer's `Self {` (~204) and the texture's `Self {` (~370). Say three, or initialise the field in all of them; the compiler will list them anyway.

**M-4. The C test runs every backend in one process.** *(Task 6 Step 1 and Step 6; Global Constraints)*

The constraints say all-backend runs hit 0x887A0005 on D3D12 on this machine. Task 6 Step 6 runs the capi line "without `COMPUSHADY_TEST_BACKEND`" on purpose, and every existing capi test uses only the default backend. The new test already honours the variable. Fix: in Task 6 Step 6 and in W's capi line, run `for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -p compushady-capi ...; done`.

**M-5. VUIDs go unchecked in tests 1, 3 and 7.** *(Task 3, `tests/command_list.rs`; spec §8 test 8)*

- `no_hazards` matches `SYNC-HAZARD`, D3D12 errors and barrier messages, but not `VUID-`.
- Vulkan messages go to the messenger's `DEBUG_MESSAGES` (`vulkan/mod.rs` `debug_callback`), not to stdout, so W2's `grep VUID` sees nothing.

The `raytracing.rs` tests use `clean`, which catches VUIDs, but only those tests do. Fix: in the three new `command_list.rs` tests, also assert that `device.debug_messages()` has no `VUID-` message (with `clean`'s `dstSet-04611` exception), or call `debug_common::clean` through `mod debug_common;`.

**M-6. `--test indirect` in `$NEW` validates nothing.** *(Task 1 Step 6; Global Constraints "Validation runs")*

`tests/indirect.rs` has its own non-debug `devices()`, and the new test calls no check. The refusal test touches no barriers, so either is fine:

- say that W2's `indirect` run is a plain run;
- or switch the file to the debug-aware `devices()` and add a `clean`-style check.

**M-7. Python's test 6 is a subset, with no erratum.** *(Task 7 Step 1; spec §8 test 9)*

`test_rays_indirect_refusals` leaves out the in-pass, sparse and other-device refusals. Python has `CommandList.begin_render`/`end_render`, so add the in-pass case (a `Texture2D` target, as `test_command_list.py` does). List what remains out in Task 8's errata.

**M-8. Test 2 is the first ray tracing test with push constants anywhere.** *(Task 3 Step 1 `rays_indirect_matches_dispatch_rays`)*

No existing Rust or Python test makes a `RayTracer` with `push_size`. On the Metal emulation, push constants go after the CBVs and the `b1023` constants, which has never been exercised for ray tracing. If both `indirect` and `direct` miss the `+ 0.25`, the `outcomes` assertion fails and points at indirect dispatches. Fix: before the comparison, assert the direct image's outcomes alone, with the message "direct dispatch_rays with push constants". If only that fails, stop and report a pre-existing gap rather than changing the test.

**M-9. Q11 and the preflight list too few files.** *(Q11; Task 1 Step 1)*

Step 6's remaining tasks also change:
- `backend/vulkan/mod.rs` (Logical, device creation);
- `backend/vulkan/command_list.rs` (`marker_ticket`, `debug_group`);
- `backend/vulkan/resource.rs` (a `VulkanFence` literal);
- the core `command_list.rs` and `backend/mod.rs` (`debug_encoder_numbers`).

I checked that the plan's anchors in them survive: the `rt_pipeline` block, `rt_pipeline_features`, the `Op::DispatchRays` arms, `extended_usage`, `fn draw_indirect_count` and `DispatchRays { .. },`. Add these files to Q11's list, and add `grep`s for `let mut rt_pipeline_features`, `fn record_dispatch_rays(` and `extended_usage:` to the preflight.

**M-10. Missing errata.** *(Task 8 Step 3)*

Add:
- §8 test 8: the Vulkan layer can't see the argument read; the slow writer and the negative run stand in for it (I-2);
- §8 test 9: Python's refusal subset (M-7);
- §8 test 1: the writer is slowed on purpose (I-2).

## Consequences of skipping

- **Without I-1:** the first time any frame mixes heap work and indirect rays, which Sandtable does, the reset path runs for the first time in production code. A mistake there shows up as a D3D12 device removal, not as a test failure.
- **Without I-2:** test 1 passes with or without the tracker's barrier on Vulkan and Metal. The "no user barrier needed" promise in the docs is then tested on D3D12 only.
