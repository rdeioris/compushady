# GPU TLAS Transforms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `CommandList::write_tlas_transforms(&instances, &src, offset, first, count)` copies row-major 3×4 transforms from a buffer into a range of a `TlasInstances` when the GPU runs it, so a compute pass can move instances and a later `build_tlas_from` builds from what it wrote. A renderer can then record its whole tick (compute, transform write, TLAS update, ray passes, timestamps), K times over, in one recorded list, with no per-tick CPU work. D3D12, Vulkan and Metal; wgpu `Unsupported`. Rust, C and Python.

**Why:** a renderer with 128 cameras and about 80 instances, of which 2 move per tick as a deterministic function of the tick, still computes and `write`s every instance on the CPU per tick. `write` is refused while a submission that reads the instances is in flight, and every submission costs about 0.06 ms of CPU for one tick. With the transforms written on the GPU, K ticks go in one submission: about 0.06/K ms of CPU per tick on D3D12 and Vulkan.

**Architecture:**
- **Core.**
  - A new `Op::WriteTlasTransforms`, recorded fenced on backends that read instances at execution, like `build_tlas_from`.
  - The source buffer is tracked as a copy source.
  - `AccelList` gets a step that locks the instances at submit, so a transform-writing submission becomes their last user and `write` waits for it.
  - The log gets `LoggedOp::WriteTlasTransforms`.
  - `TlasInstancesImpl::encodes_at_record()` replaces the `inner.is_none()` test for Metal's encode-at-record path.
- **D3D12:** descriptors move from the upload heap to a custom heap (`WRITE_COMBINE`, `L0`). A transform write is per-instance `CopyBufferRegion`s between explicit transitions, and each native list tracks the descriptor buffers' states per segment, as the rays-indirect patch chunks do.
- **Vulkan:** the host-visible instance buffer gains `TRANSFER_DST`. A transform write is one `vkCmdCopyBuffer` with `count` regions.
- **Metal:** a native `MetalTlasInstances`, a persistent shared buffer of UserID descriptors plus the BLAS table. `Op::BuildTlasFrom` encodes from it, and a transform write is a dispatch of an internal transpose kernel, cached like `rays_patch`.
- **wgpu:** `Unsupported`, as for all ray tracing.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), windows 0.62 (`D3D12_HEAP_TYPE_CUSTOM`, `CopyBufferRegion`), ash 0.38 (`vkCmdCopyBuffer`), objc2-metal 0.3 (`MTLAccelerationStructureUserIDInstanceDescriptor`, MSL compiled at runtime), ctypes (Python), DXC 1.9.2609.

**Spec:** `docs/superpowers/specs/2026-12-03-gpu-tlas-transforms-design.md` (approved 2026-12-03). Read it in full first; it is binding. The reusable-lists spec §3.2 and its Errata (2026-12-03), "TlasInstances", are binding too.

**Depends on:** `main` at `c9f3c0b` (reusable lists, `TlasInstances`, 64-bit atomics). It shares the GPU machines with any other plan running: run GPU steps by the GPU check, never two plans' gates at once on one machine.

## Open questions (with the recommended answers this plan follows)

- **Q1. API shape: (a), a recorded copy from a buffer into a range** (spec §3.1, §8 Q1).
  - `write_tlas_transforms(&mut self, instances: &TlasInstances, src: &Buffer, offset: u64, first: u32, count: u32) -> Result<()>`.
  - **Rejected:**
    - (b) transforms read from a user buffer at every build;
    - (c) exposing the native descriptor buffer;
    - (d) a `transforms()` buffer copied at each build.
- **Q2. Source layout:** 48 bytes per transform, tightly packed, row-major as `TlasInstance::transform`; `offset % 4 == 0`; no stride.
- **Q3. Hazards:** fenced on D3D12 and Vulkan (a full barrier before, states unknown after), and the list's submissions begin with a full barrier, as for builds from instances. The descriptor buffer is not tracked as a resource.
- **Q4. D3D12 storage:** a custom heap (`WRITE_COMBINE`, `L0`, created in `COMMON`) for every `TlasInstances`. Task 1 confirmed it (spec §5.2): a clean copy destination and build input, and the same build time as the upload heap. The staging fallback is dropped.
- **Q5. Metal:** a persistent descriptor buffer (spec §5.4), so GPU-written transforms persist as on D3D12 and Vulkan.
- **Q6. Entries past the written count:** writes are allowed and have no effect. There is no submit-time check.
- **Q7. `write` while a transform-writing submission is in flight:** refused (`Error::Value`).
- **Q8. GPU data:** not validated (no NaN checks); documented.
- **Q9. Capability:** none new.
- **Q10. `count == 0`:** succeeds and records nothing.
- **Q11. K ticks per submit** (spec §4.4) is the application's pattern. compushady guarantees:
  - record order;
  - per-build update checks at submit;
  - queue order across back-to-back submissions, behind the leading full barrier;
  - timestamps in submission order.

  Metal's cost grows with K (log replay). Task 7 measures it.
- **Q12. Writing a sub-range from the CPU:** a renderer measured `TlasInstances::write` at 0.03 ms to move 2 of 83 instances, because it rewrites all of them. It is cheap to add, so Task 2 adds `TlasInstances::write_range(first, instances)` (spec §3.2): the backends write only the range's descriptors (D3D12 and Vulkan in Task 2, Metal in Task 5), and C and Python get it in Task 6.

---

## Global Constraints

- **Worktree and git:**
  - Work only in `C:\Users\rober\compushady-tlasgpu` (branch `gpu-tlas-transforms`, cut from `main` `c9f3c0b`). Never touch `C:\Users\rober\compushady` or any other `compushady-*` worktree.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first. Never a bare `git commit`, `git add -A`, `git stash` or `--amend`.
  - Short, human commit messages, with no trailers (no `Co-Authored-By`).
  - Never run `cargo fmt`.
  - Never push.
  - Committed text never names a simulator; say "a renderer".
  - Temporary files stay in your scratch area or under `X:/cs-tg-*`. List what you leave on X: and on the remotes in your report.
- **Reports:** `task-N-report.md` in `C:\Users\rober\compushady-tlasgpu\.superpowers\sdd\2026-12-03-gpu-tlas-transforms\`, next to a `constraints.md` that the controller copies from `C:\Users\rober\compushady-reuse\.superpowers\sdd\2026-12-02-reusable-command-lists\constraints.md` with this plan's paths. Return only the status, the commits, a one-line gate summary and concerns. Never dispatch subagents.
- **Windows builds:** `CARGO_TARGET_DIR=X:/cs-tg-target`, `CARGO_INCREMENTAL=0`, one cargo job of yours at a time, `-j 8`. Rust suites run with `-- --test-threads=1 --no-fail-fast`, one backend at a time.
- **GPU check, platforms, copying sources, commit before every remote run, validation runs, the full gate (W, W2, WASM, JS, L, M):**
  - Exactly as in the timestamps plan's Global Constraints (`docs/superpowers/plans/2026-12-01-timestamps-debugging.md`) and the reusable-lists `constraints.md`, including its "Gate notes learned in Task 1".
  - Substitute this worktree, `X:/cs-tg-target`, `/var/tmp/roberto-br/compushady-tlasgpu` (Linux, `ssh roberto@192.168.173.111`) and `~/compushady-tlasgpu` (Mac, `ssh roberta@192.168.173.5`).
  - The machines: Windows RTX 3070 (D3D12, Vulkan, wgpu over both), Linux RX 6650 XT (RADV: Vulkan, wgpu), Mac M2 Pro (Metal, MoltenVK, wgpu).
  - `$NEW` is `--test reusable_tlas --test tlas_transforms` from Task 2 on (Task 2 creates `tlas_transforms` with the `write_range` test).
  - Before each GPU leg on a machine, also look for `cargo test` processes of other plans' worktrees and target dirs (`compushady-[a-z0-9-]+`, `cs-[a-z0-9]+-target`, other than this plan's), and wait for them: every 60 s, at most 30 minutes. Note any wait.
- **Validation runs (every task from 2 on):**
  - Run `$NEW` with `COMPUSHADY_TEST_DEBUG=1` on Windows D3D12, Windows Vulkan and Linux Vulkan.
  - On Linux add `VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`: `COMPUSHADY_TEST_DEBUG=1` alone doesn't enable synchronization validation, so without it the `SYNC-HAZARD` grep checks nothing (Task 1). The Windows SDK's layer (1.3.280) doesn't see acceleration-structure-input hazards even when enabled.
  - Grep for `VUID`, `SYNC-HAZARD`, `D3D12 ERROR` and `D3D12 CORRUPTION`. `clean(&device)` fails tests on them.
  - Metal runs of `$NEW` add `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.
- **Baseline:** Task 1 records it at `c9f3c0b`. For reference, the combined gate at that commit (reusable command lists and 64-bit atomics, after the atomics rebase) was:
  - **Rust:** 513/0/6 per Windows backend, 503/0/6 per Linux backend, 508/0/6 per Mac backend.
  - **W2** `command_list` + atomics64 + reusable + reusable_tlas: 63/0/1, clean. capi 13.
  - **Python, `Ran 190`:**
    - Windows d3d12 `OK (skipped=4)`, vulkan `OK (skipped=5)`, wgpu `errors=18` on both;
    - Linux vulkan `OK (skipped=5)`, wgpu `errors=18`;
    - Mac metal `OK (skipped=16)`, vulkan `errors=1`, wgpu `errors=13`.
  - **JS:** 40 passed. WASM and doc: 0 warnings.

  New tests add to the passed count; nothing else may change.
- **Compatibility (spec §9):**
  - Nothing that runs today changes behaviour.
  - The D3D12 heap and the Metal descriptor buffer change underneath `TlasInstances`, and `reusable_tlas` must pass unchanged on every backend.
  - No Rust source break; the C API and Python only grow.
- **Lessons:**
  - Find code by symbol (`fn build_tlas_from_now`, `fn record_from`, `fn check_submit`, `fn submitted`, `struct D3d12TlasInstances`, `struct VulkanTlasInstances`, `fn record_build_tlas`, `fn rays_patch`, `patch_indirect`, `LoggedOp::BuildTlasFrom`), never by line number.
  - The code wins over this plan: adapt and say so in the report.
  - Every test asserts only what its input can produce. Never weaken an assertion.
  - Metal compiles only on the Mac: fix it there in the same task.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/command_list.rs` | `write_tlas_transforms` and its checks. `build_tlas_from_now` asks `encodes_at_record()`. Fake-backend unit tests. |
| `crates/compushady/src/accel.rs` | `Step::Write` (lock and last user); `last_reader` renamed `last_user`; `native_from` also set by native transform writes; `TlasInstances::write_range`; doc comments (§4.2, §4.3). |
| `crates/compushady/src/oplog.rs` | `LoggedOp::WriteTlasTransforms` and its replay. |
| `crates/compushady/src/backend/mod.rs` | `Op::WriteTlasTransforms`; `TlasInstancesImpl::encodes_at_record` and `write_range`. |
| `crates/compushady/src/backend/d3d12/{raytracing,command_list}.rs` | Custom-heap descriptors; per-segment descriptor states; the copies and transitions. |
| `crates/compushady/src/backend/vulkan/{raytracing,command_list}.rs` | `TRANSFER_DST` usage; the copy regions. |
| `crates/compushady/src/backend/metal/{raytracing,command_list,mod}.rs` | `MetalTlasInstances`; `BuildTlasFrom`; the `cs_tlas_transforms` kernel and its cache. |
| `crates/compushady/src/backend/wgpu/command_list.rs` | `Unsupported` for the new op. |
| `crates/compushady/tests/tlas_transforms.rs` (new in Task 2) | Integration tests (spec §7). |
| `crates/compushady/examples/resubmit.rs` | `--gpu-transforms`, `--ticks K`. |
| `crates/compushady-capi/src/lib.rs`, `python/compushady/{_native,__init__}.py`, `test/test_reusable.py` | C and Python (Task 6). |
| `crates/compushady/README.md`, `README.md`, the spec | Docs and errata (Task 7). |

Task order: 1 (baseline and spikes, no commits), 2 (core on the fake, every backend compiling with `Unsupported`), 3 (D3D12), 4 (Vulkan), 5 (Metal), 6 (C and Python), 7 (measurement, docs, errata).

---

### Task 1: Baseline and research spikes (no commits)

**Files:** none committed. Scratch crates under `X:/cs-tg-spike`, `/var/tmp/roberto-br/cs-tg-spike` and `~/cs-tg-spike`, with a path dependency on this worktree's crate or on `windows`/`ash`/`objc2-metal` directly.

- [ ] **Step 1: Record the baseline** at `c9f3c0b`: the full gate (W; W2 with `NEW="--test reusable_tlas"`; WASM; JS; L; M). Write every backend's `test result` lines and the Python totals into the report.
- [ ] **Step 2: D3D12 custom heap (Q4)**, on the RTX 3070 with the debug layer and GPU-based validation on:
  1. Create the descriptor buffer of 80 instances in a custom heap (`WRITE_COMBINE`, `L0`) in `COMMON`. Map it, and write the descriptors from the CPU.
  2. In one list:
     - build a TLAS from it (reading it by GPU address);
     - transition it `→ COPY_DEST`;
     - `CopyBufferRegion` 2 transforms of 48 bytes from a default-heap buffer, at 4-byte-aligned (not 16-byte-aligned) source offsets;
     - transition `COPY_DEST → NON_PIXEL_SHADER_RESOURCE`;
     - update the TLAS and trace a ray.
  3. Do it again with the build first and the transitions placed as spec §5.2 says: does the first build need an explicit `COMMON → NON_PIXEL_SHADER_RESOURCE`, or is implicit promotion clean?
  4. Run it over two `ExecuteCommandLists` (a segment boundary) to confirm the decay to `COMMON`.

  Record:
  - every debug-layer and GPU-based-validation message;
  - the ray's result;
  - the GPU time of an 80-instance update from the custom heap against the upload heap (timestamps, 1,000 updates each).
- [ ] **Step 3: Vulkan.**
  - On the RTX 3070 and the RX 6650 XT, with validation and synchronization validation on, add `TRANSFER_DST` to a host-visible instance buffer, then in one command buffer:
    1. build;
    2. `vkCmdCopyBuffer` with 2 regions;
    3. compushady's `full_barrier`;
    4. update;
    5. trace.
  - Record the messages and the result.
  - Then check the case without the full barrier between build and copy, to confirm the validation layers see the hazard the barrier removes. That shows the test can catch a missing barrier.
- [ ] **Step 4: Metal**, on the M2 Pro with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`:
  - Record `size_of::<MTLAccelerationStructureUserIDInstanceDescriptor>()` and its field offsets.
  - Compile a draft `cs_tlas_transforms` kernel. In one command buffer:
    1. refit a TLAS from a persistent shared descriptor buffer;
    2. a compute encoder writes 2 transposed transforms into the buffer;
    3. refit again;
    4. trace.
  - Check that Metal's hazard tracking orders the encoders (the second refit sees the new transforms, every time over 100 runs), and that the transposition gives the same hit as the CPU conversion of `record_build_tlas`.
  - Repeat with a source buffer placed in a heap (untracked), as compushady's placed resources are, and record what ordering that needs.
- [ ] **Step 5: wgpu 30.** Confirm from `wgpu` 30's source that `Tlas` takes instances only from the CPU (`Vec<Option<TlasInstance>>`), so spec §5.5 stands.
- [ ] **Step 6: Report:**
  - the baseline;
  - a finding per step;
  - the amendments they force to spec §5.2–§5.4, Q4 and Q5.

  Stop: the spec is amended and approved before Task 2.

---

### Task 2: Core, on the fake backend

**Files:** `command_list.rs`, `accel.rs`, `oplog.rs`, `backend/mod.rs`, the four backends' `record` (the new op returns `Unsupported` everywhere for now), `write_range` in `backend/{d3d12,vulkan}/raytracing.rs`, and `tests/tlas_transforms.rs` (new, the `write_range` test only).

- [ ] **Step 0:** compare a fresh W leg with Task 1's baseline. Nothing may differ.
- [ ] **Step 1: Failing unit tests** in `command_list.rs`'s fake-backend module:
  - `transform_write_checks`:
    - `first + count > max` is `Error::Value` and poisons the list;
    - `offset % 4 != 0`, a range past the source's end, and `offset + 48 * count` overflowing are `Error::Value`;
    - a texture, a TLAS and a readback buffer as source are `Error::Value`;
    - another device's buffer, or instances, are `Error::Value`;
    - inside a render pass is `Error::Value`;
    - `count == 0` succeeds and records no op.
  - `transform_write_is_fenced`:
    - on native instances, a full barrier comes before the op and the next op;
    - the list's submission begins with a full barrier (`reads_instances()`), also when the list writes transforms but builds nothing.
  - `transform_write_is_logged`: a reusable list's log replays the op with the same arguments, and `finish`'s second copy (`wants_second_copy`) contains it.
  - `transform_write_makes_last_user`: after a submission that only writes transforms, `TlasInstances::write` is `Error::Value` until its fence completes. The fake fence is completed by hand.
  - `transform_write_tracks_source`: the source is a `CopySrc` read. A dispatch that writes it just before gets a transition barrier.
  - `write_range_checks` (in `accel.rs` or `command_list.rs`, wherever the fake backend's `TlasInstances` is reachable): `first` past the written count and a range past `max_instances` are `Error::Value`; a range inside or extending the count replaces only those instances (the stored BLASes, flags and count that the update checks read) and bumps the generation; refused while a submission that reads or writes the instances is in flight; an empty slice succeeds and changes nothing.
- [ ] **Step 2: Implement:**
  - `CommandList::write_tlas_transforms` and `write_tlas_transforms_now`, with spec §3.1's checks. Run the op through `run(&uses, fenced, ..)`, with `fenced = !native.encodes_at_record()`, and keep the native instances (`kept`, `keep`) as `build_tlas_from_now` does.
  - `AccelList`:
    - `record_write(&TlasInstances, native: bool)` pushes `Step::Write` and sets `native_from` when `native`;
    - `check_submit` locks the instances for it, deduplicated by the shared part's address as for `Step::From`;
    - `Resolved::submitted` records the fence on every locked instances (rename `last_reader` to `last_user`, and its doc and error text: "in use by the GPU").
  - `TlasInstancesImpl::encodes_at_record` (default `false`). `build_tlas_from_now` branches on it instead of on `inner.is_none()`. Metal still has `inner: None` until Task 5, so treat `None` as "encodes at record".
  - `LoggedOp::WriteTlasTransforms { instances: TlasInstances, src: Resource, offset, first, count }`, replayed through the public method.
  - `Op::WriteTlasTransforms`, returning `Unsupported` on D3D12, Vulkan, Metal and wgpu.
  - The doc comment of `write_tlas_transforms` (spec §4.1–§4.3), and the widened rules in `TlasInstances`' doc and `write`'s doc.
  - `TlasInstances::write_range(first, instances)` (spec §3.2, Q12), sharing `write`'s checks. `TlasInstancesImpl::write_range(first, instances)` writes only the range's descriptors on D3D12 and Vulkan (the descriptor conversion is `write`'s). Metal has no native instances until Task 5 (the core's stored instances are all it needs).
  - `tests/tlas_transforms.rs` with spec §7 test 12 (`write_range_moves_one`): three instances with ids 10, 11 and 12 on three rays; `write_range(1, [id 11 moved])`; only id 11's hit moves. It runs on every backend with ray tracing (Metal included: its builds read the core's stored instances).
- [ ] **Step 3: Run** the unit tests, then the full gate with validation runs. Nothing else changes on any backend: the counts are Task 1's plus the new tests. Commit (`Write TLAS transforms from a buffer`).

---

### Task 3: D3D12

**Files:** `backend/d3d12/raytracing.rs`, `backend/d3d12/command_list.rs`, `tests/tlas_transforms.rs`.

- [ ] **Step 0: Measure two costs a renderer reported on `main`,** before changing anything (spec §5.2 changes what they rest on). Use `examples/resubmit.rs` (or a small variant in your scratch area, never committed) on the RTX 3070, non-debug, `--spin`, with the GPU check:
  - **(a) GPU time of a TLAS update in a recorded list.** On D3D12 an `Update` built from `TlasInstances` inside a recorded list takes about 0.088 ms of GPU, against about 0.02 ms in a one-shot list (or on Vulkan). Reproduce it with timestamps around the update alone, both ways, and find why. Candidates, each to confirm or rule out with a measurement:
    - the build inputs in the upload heap read across PCIe (a one-shot `build_tlas` reads instances the backend uploads elsewhere);
    - the full-barrier prefix of each submission, or the fenced build's full barrier, draining the GPU just before the update;
    - a missed `ALLOW_UPDATE`/`PERFORM_UPDATE` path (the update runs as a full build: compare with a `Build` of the same instances);
    - the second native copy (reusable-lists §5.2): is the time the same on both copies?
  - **(b) CPU cost of `submit_recorded`:** about 0.22 ms when the list contains a build, against about 0.16 ms for a one-shot submit. Likely the full-barrier prefix list recorded and closed per submission (`segment_prefixes`, `submit_segments`). Time the submit's parts (checks, prefix recording, `ExecuteCommandLists`, signal).
  - Write the numbers and the causes found into the report. The custom heap (Step 2) may or may not fix (a): measure again after Step 3, and say for each of (a) and (b) whether this plan's changes help, hurt or leave it. Fixing a cause outside this plan's changes (for example caching the prefix list) is not in scope: report it, with the measurement, as a follow-up.
- [ ] **Step 1: Failing integration tests** (spec §7 tests 1–8), in `tests/tlas_transforms.rs`. Copy `tlas_devices()`, `unit_box()`, `box_blas()`, `at()`, `scene()`, `hit()` and `RAY_X` from `tests/reusable_tlas.rs`, and `devices()`/`clean()` from `tests/debug_common`. Skips print `println!("skipped: …")`.
  - `gpu_transform_moves_hit` (test 1): an upload buffer copied into a default buffer holds `x = 3`, then `x = 7`, between submits. The hits are at 2.5 and 6.5.
  - `gpu_and_cpu_layouts_agree` (test 2): rotate 90° about z, scale (2, 1, 0.5), translate (4, 1, 0). Five rays (in a buffer of origins) give equal hit distances and ids for the CPU-written and the GPU-written instances.
  - `partial_range` (test 3): three instances with ids 10, 11 and 12 on three rays. `first = 1, count = 1` moves only id 11.
  - `two_writes_in_one_list` (test 4).
  - `compute_written_ticks` (test 5): K = 4 ticks per list, 3 submits without waiting. The tick shader writes `x = 2 + base + k` (base starts at 0), and the last dispatch adds 4 to `base`. The 12 results are `1.5 + t` for `t = 0..12`. Assert `debug_submit_count() == 3`, and on D3D12 that at least one submission ran natively.
  - `gpu_writes_persist_and_cpu_wins` (test 6).
  - `one_shot_transform_write` (test 7).
  - `transform_write_errors` (test 8), the device-level subset of Task 2's unit checks.
- [ ] **Step 2: Custom heap.**
  - `D3d12TlasInstances::new` creates its buffer in a custom heap (`WRITE_COMBINE`, `L0`, `COMMON`), as Task 1 found valid (spec §5.2).
  - Write a small `custom_buffer` helper next to `raytracing::buffer`. Find it by symbol; don't change `buffer`'s other callers.
- [ ] **Step 3: States and copies.**
  - In `D3d12CommandList`, a map from descriptor buffer to its state in the current segment (`COMMON`, `NON_PIXEL_SHADER_RESOURCE`, `COPY_DEST`), reset to `COMMON` at segment boundaries next to `patch_indirect`. Validation can't check this reset (spec §5.2): it rests on the D3D12 decay rules.
  - `Op::BuildTlasFrom` records no transition: implicit promotion from `COMMON` is clean. It sets the state to `NON_PIXEL_SHADER_RESOURCE` (a later barrier claiming `COMMON` is error 527).
  - `Op::WriteTlasTransforms`:
    1. resets `bound` as builds do;
    2. from `NON_PIXEL_SHADER_RESOURCE`, transitions to `COPY_DEST`; from `COMMON` (first use in the segment), nothing (implicit promotion);
    3. records `count` `CopyBufferRegion`s of 48 bytes to `64 * (first + i)` from `offset + 48 * i`;
    4. transitions `COPY_DEST → NON_PIXEL_SHADER_RESOURCE` (required).
  - The source buffer's state is the core's (`CopySrc`).
- [ ] **Step 4: Run** `tlas_transforms` and `reusable_tlas` on D3D12:
  - with `COMPUSHADY_TEST_DEBUG=1`;
  - once with GPU-based validation: `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1` turns it on (the D3D12 backend reads the variable at discovery; no `debug_common` change).

  Then the full gate. Until Tasks 4 and 5, Vulkan and Metal still return `Unsupported` for the op: the tests treat exactly that error as a skip, through one helper (`transforms_supported(&device)`, printing "skipped: …"), so every commit's gate passes. Tasks 4 and 5 remove their backend from that helper, and their reports show the tests running, not skipping. Commit (`TLAS transforms from the GPU on D3D12`).

---

### Task 4: Vulkan

**Files:** `backend/vulkan/raytracing.rs`, `backend/vulkan/command_list.rs`.

- [ ] **Step 1:** `VulkanTlasInstances::new` adds `TRANSFER_DST` to its usage.
- [ ] **Step 2:** `Op::WriteTlasTransforms` (after the generic `flush_builds`): one `cmd_copy_buffer` with `count` `vk::BufferCopy` regions to `64 * (first + i)`. Take Vulkan out of `transforms_supported`'s skip.
- [ ] **Step 3: Run** `tlas_transforms` and `reusable_tlas` with `COMPUSHADY_TEST_DEBUG=1` on Windows and Linux Vulkan. On Linux add `VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`, which turns synchronization validation on (Task 1: `COMPUSHADY_TEST_DEBUG=1` alone doesn't), and grep for `SYNC-HAZARD` in particular. Note in the report that Windows can't check these hazards (the SDK's layer 1.3.280 doesn't track acceleration-structure inputs). MoltenVK skips (no ray tracing). Then the full gate. Commit (`TLAS transforms from the GPU on Vulkan`).

---

### Task 5: Metal

**Files:** `backend/metal/raytracing.rs`, `backend/metal/command_list.rs`, `backend/metal/mod.rs`; `command_list.rs` (drop the `inner: None` case).

- [ ] **Step 1: `MetalTlasInstances`.**
  - A shared buffer of `max` UserID descriptors, 68 bytes each (spec §5.4: transform 0–47 as four packed columns, `options` 48, `mask` 52, `intersectionFunctionTableOffset` 56, `accelerationStructureIndex` 60, `userID` 64).
  - `write_range` converts and writes only the range's descriptors, and grows the BLAS table as needed.
  - The BLAS table: `Vec<Arc<dyn ResourceImpl>>` and the `Accel` list.
  - `write` converts as `record_build_tlas` does, and refuses hit groups over 255.
  - `encodes_at_record()` is `true`.
  - `DeviceImpl::create_tlas_instances` returns it.
- [ ] **Step 2: `Op::BuildTlasFrom`** encodes a TLAS build from that buffer, with the written count and the table (`tlas_descriptor`). It pushes a `PendingTlas` exactly as `Op::BuildTlas` does, keeps the buffer in `residency.keep`, and uses the scratch region and `check_sizes`.
  - The core, for `encodes_at_record`, touches the written BLASes and runs `Op::BuildTlasFrom` unfenced, with the pinned generation, as it ran `Op::BuildTlas` before.
  - Remove the `inner: None` branch.
- [ ] **Step 3: The kernel.**
  - `Gpu::tlas_transforms()` compiles and caches `cs_tlas_transforms`, after `rays_patch`.
  - Start from Task 1's verified draft kernel (task-1-report §3.3).
  - `Op::WriteTlasTransforms` opens a compute encoder the way compute dispatches do (`encoder_for(Kind::Compute, touches)` with `is_untracked(src)`: a placed source waits for the device fence, or gets a memory barrier when the encoder is reused), binds the source at `offset` and the descriptor buffer (hazard-tracked), `setBytes` `{first, count}`, and dispatches `ceil(count / 64)` groups of 64.
  - Ordering holds by construction and can't be observed on the M2 Pro, which runs a command buffer's encoders one after the other (spec §5.4). Say so in a comment at the op and in the report.
- [ ] **Step 4: Take Metal out of `transforms_supported`'s skip. Run** `tlas_transforms` and `reusable_tlas` on Metal with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. `metal_one_shot_generation` must pass unchanged. Then the full gate. Commit (`TLAS transforms from the GPU on Metal`).

---

### Task 6: C and Python

- [ ] **Step 1: C.**
  - `compushady_command_list_write_tlas_transforms(list, instances, src, offset, first, count)`, next to `compushady_command_list_build_tlas_from` and in its style (`guard`, `obj`).
  - `compushady_tlas_instances_write_range(instances, first, blases, transforms, ids, masks, hit_groups, flags, count)`, next to `compushady_tlas_instances_write` (spec §6).
  - A capi test runs spec §7 test 1 where the device has ray tracing and reusable lists, and otherwise checks the `COMPUSHADY_ERROR_UNSUPPORTED` path.
- [ ] **Step 2: Python.**
  - The `_sig` in `_native.py`, a `_native` method, and `CommandList.write_tlas_transforms(instances, buffer, offset=0, first=0, count=None)` in `__init__.py`. `None` means `instances.max_instances - first`.
  - `TlasInstances.write_range(first, instances)`, as `write`.
  - In `test/test_reusable.py`, test 1 and the in-flight refusal of test 6, skipping without ray tracing.
- [ ] **Step 3:** the full gate. Commit (`TLAS transforms from the GPU in C and Python`).

---

### Task 7: Measurement, docs, errata

- [ ] **Step 1: `examples/resubmit.rs`.**
  - `--gpu-transforms`: 2 of the 80 instances are moved by a compute dispatch and `write_tlas_transforms`; the CPU `write` happens once, at setup.
  - `--ticks K`: K ticks per recorded list.
  - Report CPU per tick (before the wait) and GPU per tick for K = 1, 4 and 16, polling (`--spin`) as the reusable-lists errata says. Run on D3D12 and Vulkan (Windows), Vulkan (Linux) and Metal.
  - Report, don't tune. The expectation (spec §7) is that CPU per tick falls about as 1/K on D3D12 and Vulkan, and not on Metal.
- [ ] **Step 2: Docs.**
  - In `crates/compushady/README.md`, under "Reusable command lists", a "Transforms from the GPU" part:
    - the call and the source layout;
    - a K-ticks example (spec §4.4) with `base` kept on the GPU;
    - the ordering and persistence rules;
    - `write` refused while a writing submission is in flight;
    - no checks on GPU data;
    - the Metal cost note;
    - the numbers of Step 1.
  - Mention the method in `README.md` (Python).
- [ ] **Step 3: Spec errata** from Task 1 and every later departure.
- [ ] **Step 4: The full gate,** with JS (nothing in JS changes, but the WASM build compiles the core). Commit (`Document TLAS transforms from the GPU`).

---

## Spec coverage

| Spec | Tasks |
|---|---|
| §3.1 the command and its checks | 2 (core, unit tests), 3 (integration test 8) |
| §3.2 `TlasInstances` rules, `write_range` | 2 (core, D3D12, Vulkan, test 12), 5 (Metal), 6 (C, Python) |
| §4.1 execution, order, hazards, persistence | 2 (fencing), 3–5 (tests 1–7) |
| §4.2 CPU and GPU writes | 2 (last user), 3 (test 6) |
| §4.3 checks, no data validation | 2 (docs), 7 (README) |
| §4.4 several ticks per submission | 3 (test 5), 7 (measurement, README) |
| §4.5 errors | 2, 3 |
| §5.1 core | 2 |
| §5.2 D3D12 | 1 (spike), 3 |
| §5.3 Vulkan | 1 (spike), 4 |
| §5.4 Metal | 1 (spike), 5 |
| §5.5 wgpu | 1 (Step 5), 2 |
| §6 front ends | 6 |
| §7 tests 1–9 | 3, 4, 5 |
| §7 test 10 | 2 |
| §7 test 11 | 6 |
| §7 measurement | 7 |
| §7 test 12 | 2 |
| §8 open questions | 1 (Q4, Q5: resolved), this plan's rulings |
| §9 compatibility | Global Constraints; every gate (`reusable_tlas` unchanged) |

## Self-review notes

- **The risky part is underneath existing code.** D3D12's heap change and Metal's persistent buffer alter how today's `build_tlas_from` works, so `reusable_tlas` is in `$NEW` from Task 2 and must pass unchanged on every backend after Tasks 3 and 5. Task 1 checks both before any code is written.
- **Fencing is deliberately coarse** (Q3). It adds at most one full barrier per transform write, next to builds that are already fenced. Task 7's GPU-per-tick numbers show its cost; tracking the descriptor buffer is a later optimisation if they show it matters.
- **Test 2 is the layout test.** Rotation, non-uniform scale and translation together catch a transposed, offset or wrongly-strided copy. Metal's kernel is the only real conversion, and the same test checks it.
- **Test 5 is the motivating pattern** in miniature: compute-written transforms, K ticks per list, back-to-back submits with `base` on the GPU. It exercises D3D12's two copies and replays, and Vulkan's simultaneous use.
- **What is not built:** GPU writes of anything but transforms, indirect instance counts, and loops inside lists (spec §2). wgpu stays `Unsupported`.
