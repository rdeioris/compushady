# Indirect Ray Dispatches (`dispatch_rays_indirect`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One indirect ray dispatch whose width, height and depth (3 x u32) are read from a GPU buffer, recorded in a command list or run as a one-shot call, on D3D12, Vulkan and Metal (emulated), with the argument buffer tracked like every other operation; Rust, C and Python front ends. `dispatch_indirect` gets the same argument checks, in a commit of its own.

**Architecture:**
- **Core:** a shared `check_indirect_args` (lib.rs) used by `Compute::check_indirect` and the new `RayTracer::check_indirect`; a new `Op::DispatchRaysIndirect`; `CommandList::dispatch_rays_indirect` and three `RayTracer` one-shots; a new `DeviceImpl::rays_indirect_args_access()` that tells the tracker how the backend reads the argument buffer.
- **Vulkan:** `vkCmdTraceRaysIndirectKHR` on the buffer's device address (cached on the resource); the `rayTracingPipelineTraceRaysIndirect` feature is read and enabled with `rayTracingPipeline`.
- **D3D12:** each `RayTracer`'s shader-table upload resource grows a 128-byte `D3D12_DISPATCH_RAYS_DESC` template; each dispatch copies the template's 88 table bytes and the user's 12 bytes into a 104-byte slot of a list-owned Default-heap patch chunk, then `ExecuteIndirect` with a `DISPATCH_RAYS` command signature.
- **Metal:** a one-thread patch kernel writes `uint4(w, h, d, 0)` and the rounded-up threadgroup counts into a 256-byte slot of a list-owned patch buffer; the emulated kernel reads `b1023` from the slot and is dispatched with `dispatchThreadgroupsWithIndirectBuffer`, all in the list's current compute encoder.
- **Patch slots** (D3D12 and Metal) are cut from 64 KiB chunks by a pure `PatchSlots` helper in `scratch.rs`, and pooled per device like acceleration-structure scratch.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), windows 0.62 (D3D12 `ExecuteIndirect`, `CopyBufferRegion`), ash 0.38 (`VK_KHR_ray_tracing_pipeline`, `cmd_trace_rays_indirect`), objc2-metal 0.3.2, ctypes (Python), DXC 1.9.2609.

**Spec:** `docs/superpowers/specs/2026-12-02-dispatch-rays-indirect-design.md` (approved by the user 2026-12-02). Read it in full first; it is binding. It builds on step 1 (`2026-11-28-command-lists-design.md`, §5 barriers) and step 4 (`2026-11-28-ray-tracing-design.md`).

**Depends on:** step 6 (timestamps and debugging) merged on `main`. Tasks 1–7 of step 6 are on `main` at `8f116fa`; Tasks 8–13 (Vulkan and Metal breadcrumbs, the C, Python and JS front ends, docs) are still on their branch. This plan executes after they merge (spec Q7). Task 1 Step 1 is the preflight that checks it.

## Open questions (with the recommended answers this plan follows)

None needs the user: the one user decision in the spec (Q6, tightening `dispatch_indirect`) was ruled on 2026-12-02 and is followed as ruled. Task 8 writes every departure from the spec into a dated "Errata" section of the spec.

**Plan review folded (4cafafc).** `docs/superpowers/plans/2026-12-02-dispatch-rays-indirect.review.md` is folded in, by the controller's ruling: every finding (I-1, I-2, M-1 to M-10) is adopted.
- Q7 gains a test (I-1); Q11 lists every file step 6 still changes (M-9); Q13 is new (I-2).
- Task 3 gains `rays_indirect_across_a_segment_split` (I-1), a slow argument writer and a negative run (I-2), VUID checks in the `command_list.rs` tests (M-5), a direct-only push-constant check (M-8) and the three `VulkanResource` literals (M-3).
- Tasks 4 and 5 run the negative check too (I-2) and lose the dead code (M-1); Task 5 binds `Some(*b)` (M-2).
- Task 6 and the gate run the capi tests one backend per process (M-4); `indirect` under W2 is a plain run (M-6).
- Task 7's Python refusals add the in-pass case; the rest is an erratum (M-7). Task 8's errata grow (M-10).
- No task boundary moved: I-1's test lands in Task 3 and starts running on D3D12 in Task 4, like the other GPU tests.

- **Q1. Is `rayTracingPipelineTraceRaysIndirect` really required alongside `rayTracingPipeline` (spec §3.3, written from memory)?** Checked against the Vulkan specification on 2026-12-02 (docs.vulkan.org, Features chapter, "Feature Requirements"): "If `VK_KHR_ray_tracing_pipeline` is supported, the following features must be supported: `rayTracingPipeline`, `rayTracingPipelineTraceRaysIndirect`, `rayTraversalPrimitiveCulling` if `VK_KHR_ray_query` is supported." The claim holds.
  - **Recommended:** still read the feature at device creation and require it for `rt_pipeline`, so a non-conformant driver reports `raytracing_pipeline: false` instead of a pipeline that half works (spec §3.3). Enable it next to `rayTracingPipeline`. No new capability flag (spec Q2).
  - Task 3 also prints the feature from `vulkaninfo` on Windows and Linux, so the reports show what the test GPUs say.
- **Q2. Task order and stubs.** Metal compiles only on the Mac, and every backend's `record` matches `Op` exhaustively, so the new `Op` variant touches four backends at once.
  - **Recommended:** Task 2 lands the core with an arm in every backend: wgpu returns `Unsupported` for good (spec §4.4); D3D12, Vulkan and Metal return `Unsupported("dispatch_rays_indirect on <backend>: not implemented yet")` until their task replaces it. The core API is tested on the fake backend in Task 2.
  - Task 3 (Vulkan) brings the GPU tests. They skip the backends listed in a test-file constant `RAYS_INDIRECT_NOT_YET` (`[D3D12, Metal]`), which Task 4 shrinks to `[Metal]` and Task 5 deletes. A backend leaves the list only in the task that implements it, so every commit's gate passes.
- **Q3. Where the tests go.** The spec names `tests/raytracing.rs` and `tests/command_list.rs`. Followed:
  - `tests/command_list.rs` (its `devices()` is already debug-aware, its `no_hazards` checks the barriers): spec §8 tests 1 (coverage after a GPU write), 3 (two dispatches in one list) and 7 (Metal encoder count).
  - `tests/raytracing.rs`: tests 2 (matches the direct call), 4 (zero sizes), 5 (one-shot forms) and 6 (refusals). It gains `mod debug_common;` and calls `debug_common::devices()` and `debug_common::block_on` by path: its own `clean` and `gpu_buffer` stay, so nothing clashes.
  - `tests/indirect.rs`: the three `dispatch_indirect` refusals (spec Q6).
  - Spec §8 test 5 says "with `pollster`"; the crate has no `pollster` dev-dependency, and `debug_common::block_on` is what the async tests of step 6 use. Recorded as an erratum.
- **Q4. The "Unsupported on wgpu" refusal (spec §8 test 6, last bullet).** A `RayTracer` cannot be created without `raytracing_pipeline`, so no public call reaches `dispatch_rays_indirect`'s capability check on wgpu.
  - **Recommended:** the GPU test asserts that `create_raytracer` is `Error::Unsupported` on such devices (the only way in), and a fake-backend unit test turns the capability off after creating a `RayTracer` and asserts the list call's own `Error::Unsupported` (Task 2).
- **Q5. Fake backend.** The command-list unit tests run on a fake backend with no ray tracing.
  - **Recommended:** Task 2 gives it a `FakeRayTracer`, `raytracing_pipeline` switchable through the log (`no_rt_pipeline`), a switchable `rays_indirect_args_access` (`rays_access`), and logs each barrier's `after.access` (`barrier_after`). That tests the validation order, the non-poisoning and the access the tracker uses without a GPU.
- **Q6. Shared helper scope (spec §6, Q6).** The user's ruling applies spec rules 6, 8 and 9 (Readback, offset alignment, overflow) to `dispatch_indirect`; rule 7 (sparse) is a ray-dispatch rule (Vulkan device addresses).
  - **Recommended:** `check_indirect_args(args, offset, size, what)` does rules 5, 6, 8 and 9 and is shared; `RayTracer::check_indirect` adds rule 7. `dispatch_indirect` keeps accepting sparse buffers, as today.
  - The tightening changes what JS (`dispatchIndirect`) and Python accept too: they go through the same Rust call. Their existing tests use aligned offsets on Default buffers, so nothing breaks; the docs say so (Task 8).
- **Q7. D3D12 patch chunks across segments.** A D3D12 list is cut into segments around heap and bindless operations, each in its own `ExecuteCommandLists`, and buffers decay to `COMMON` between them (`d3d12/command_list.rs` module comment).
  - **Recommended:** the list keeps, per patch chunk, whether the current segment left it in `INDIRECT_ARGUMENT`. `split()` resets every flag to "not": the next copy into the chunk then relies on implicit promotion from `COMMON` to `COPY_DEST` (legal for buffers), exactly like a fresh chunk. A chunk already in `INDIRECT_ARGUMENT` in this segment gets an explicit `INDIRECT_ARGUMENT → COPY_DEST` first (spec §4.1 step 1).
  - **Reachable from any frame (review I-1):** any heap or bindless operation between two `dispatch_rays_indirect` calls of one list splits it (`begin_op` before the operation, `record` after it), so the second ray dispatch takes the next slot of the same chunk in a later segment. A renderer like Sandtable does this every frame. Task 3 adds `rays_indirect_across_a_segment_split` (indirect rays, a heap compute dispatch, indirect rays again, in one list); it runs on D3D12 from Task 4 under GPU-based validation, where a wrong reset is a `D3D12 ERROR`.
- **Q8. Where the D3D12 command signature lives (spec §4.1).** `Logical` already caches indirect command signatures by argument type and stride (`indirect_signature`, `draw_signatures`).
  - **Recommended:** `Logical::dispatch_rays_signature()` is `indirect_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, 104)`: created on first use and kept in `Logical`, without a new field. Erratum (the spec says "next to `dispatch_signature`").
- **Q9. Patch pools.** Spec §4.1 and §4.3 ask for per-device pools recycled when the list's fence or command buffer completes, "as the scratch pool does".
  - **Recommended:** a second `crate::scratch::Pool` per device (`patch_pool`, next to `scratch_pool`), not the scratch pool itself: patch chunks carry the label `"compushady dispatch_rays_indirect patch"` (spec §4.5), which a scratch chunk must not inherit. D3D12 chunks: Default heap, no flags, created in `COMMON`. Metal chunks: tracked, `StorageModeShared` buffers made by the device (spec §4.3).
- **Q10. The Metal patch kernel's divisors (spec §4.3, "generated from `THREADS`").** `shaders::rt_emulation` (which holds `THREADS`) compiles only with the `dxc` and `spirv-cross` features, and the Metal backend never names it.
  - **Recommended:** the kernel source is generated from the `RayTracer`'s own `MTLComputePipeline` threadgroup size (`MetalCompute::threads`, which the emulation sets from `THREADS`), and `Gpu` caches one patch pipeline per threadgroup size (one entry in practice). It can't drift from the dispatch it feeds. Erratum.
- **Q11. Narrow edits in files step 6 still changes.** Step 6 Tasks 8–13 change these files again (review M-9 completed the list):
  - `crates/compushady-capi/src/lib.rs`;
  - `python/compushady/{__init__,_native}.py`;
  - `crates/compushady/src/backend/metal/{command_list,mod}.rs`;
  - `crates/compushady/src/backend/vulkan/mod.rs` (`Logical`, device creation), `vulkan/command_list.rs` (`marker_ticket`, `debug_group`), `vulkan/resource.rs` (a `VulkanFence` literal);
  - the core `crates/compushady/src/command_list.rs` and `crates/compushady/src/backend/mod.rs` (`debug_encoder_numbers`).
  - **Recommended:** every edit to them in this plan is an insertion next to a named anchor (a function, a `def`, a `_sig` line, an `Op` arm, a struct field, the `rt_pipeline` block), never a reformat or a move. Task 1 Step 1 checks the anchors exist after the rebase. If an anchor is gone, adapt to the code and say so in the report.
- **Q12. The C test.** Spec §8 test 9 asks for the C list call and the C one-shot submit with test 1's coverage check.
  - **Recommended:** a `compushady-capi` unit test builds the device, buffers and `RayTracer` in Rust, wraps them in the C handle types (`CompushadyDevice(..)`, `CompushadyResource(..)`, `CompushadyRayTracer(..)`, possible inside the crate), and drives `compushady_command_list_dispatch_rays_indirect`, `compushady_device_submit`, `compushady_raytracer_dispatch_rays_indirect_submit` and `compushady_fence_wait` through their C signatures. The arguments are uploaded, not GPU-written: test 1's GPU write is a core path the Rust test covers; the C test checks the C plumbing and the coverage. It honours `COMPUSHADY_TEST_BACKEND`, and the gate runs it one backend per process (review M-4).
- **Q13. Can test 1 see a missing barrier? (review I-2)** Only D3D12 can tell by itself: its debug layer checks `CopyBufferRegion`'s source state. On Vulkan, `vkCmdTraceRaysIndirectKHR` reads its arguments through a device address, which synchronization validation cannot attribute to a buffer, so a missing `SHADER_WRITE → INDIRECT_COMMAND_READ` dependency goes unreported. Metal has no hazard validator. And a one-thread writer of three words finishes long before the argument fetch, barrier or not.
  - **Recommended:**
    - the argument writer runs a dependent multiply-add chain of `1 << 18` steps (about 1 ms on one thread) before it stores, and the stored values depend on the chain, so a fetch that doesn't wait reads the zeros the buffer starts with and test 1 fails;
    - Tasks 3, 4 and 5 each run a one-off negative check on their backend: a local, uncommitted patch drops `resource_use(args)` from `CommandList::dispatch_rays_indirect`, test 1 runs, the result goes into the report, and the patch is reverted (`git checkout -- crates/compushady/src/command_list.rs`). If test 1 still passes on a backend, the report says the barrier is untested there; nothing else changes;
    - an erratum to spec §8 tests 1 and 8 (Task 8).

## Global Constraints

- **Worktree and git:**
  - Work only in `C:\Users\rober\compushady-rays-indirect` (branch `rays-indirect`). Never touch `C:\Users\rober\compushady` or any other `compushady-*` worktree.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first. Never a bare `git commit`, `git add -A`, `git stash` or `--amend`.
  - Short, human commit messages, no trailers (no `Co-Authored-By`).
  - Never run `cargo fmt` (it reformats whole files); keep the surrounding style by hand (long lines, as the files have them).
  - Never push.
  - Committed text (code, comments, docs, commit messages) never names a simulator; say "a renderer" or "Sandtable".
  - Temporary files stay in your scratch area or under `R:/cs-ri-*`. `rm` on R: or X: may be refused: list what you leave there and on the remotes in your report; the controller deletes them.
- **Reports:** write the full report to `task-N-report.md` in `C:\Users\rober\compushady-rays-indirect\.superpowers\sdd\2026-12-02-dispatch-rays-indirect\`; return only the status, the commits, a one-line gate summary and concerns. Never dispatch subagents.
- **Windows builds:** `CARGO_TARGET_DIR=R:/cs-ri-target-w` (X: filled up on 2026-12-01; R: has room), `CARGO_INCREMENTAL=0`, one cargo job of yours at a time, `-j 8`. Rust suites run with `--no-fail-fast` and `-- --test-threads=1`.
- **GPU check:** before each local GPU run, read `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits` (strip `\r` and spaces). Run only with at least 2048 MiB free and under 30% utilisation. If it's busier, check again every 30 s for at most 10 minutes, then run anyway and say so in the report. Never wait for "no cargo running": other projects build all the time. Bound every background wait: give up after 15 minutes and report.
- **Platforms** (every task):
  - **Windows:** D3D12, Vulkan, and wgpu over DX12 and over Vulkan (`COMPUSHADY_TEST_BACKEND=wgpu` with `WGPU_BACKEND=dx12` or `WGPU_BACKEND=vulkan`; there is no "wgpu-dx12" backend name). One backend per `cargo test` run: all-backend runs hit "GPU device instance has been suspended" (0x887A0005) on D3D12 on this machine, which is environmental (seen on unmodified main).
  - **Linux:** `ssh roberto@192.168.173.111`, Vulkan and wgpu. Sources in `/var/tmp/roberto-br/compushady-rays-indirect`; Python `/var/tmp/roberto-br/cmdlist-venv/bin/python` (system python3 lacks numpy). The box has no `nvidia-smi`. Never WSL.
  - **Mac:** `ssh roberta@192.168.173.5`, Metal, Vulkan (MoltenVK) and wgpu. Sources in `~/compushady-rays-indirect`. Every remote command starts with `. ~/.cargo/env`. Build with `-p compushady -p compushady-capi`: the workspace needs cmake for sdl3-sys. MoltenVK has no `VK_KHR_ray_tracing_pipeline`: Mac Vulkan skips every ray-tracing test.
- **Copying sources** (Linux shown; the Mac is the same with its host and directory). Re-exporting into an existing tree is fine; don't delete the remote target dir:

  ```bash
  git -c core.autocrlf=false archive HEAD | ssh roberto@192.168.173.111 "mkdir -p /var/tmp/roberto-br/compushady-rays-indirect && tar -x -C /var/tmp/roberto-br/compushady-rays-indirect && find /var/tmp/roberto-br/compushady-rays-indirect -path '*/target' -prune -o -exec touch {} +"
  ```

  The archive is of `HEAD`, so commit first: every remote run, including a "see it fail" run, is of a commit. A test goes in with whatever stub makes it compile everywhere; WIP commits by path are fine, amending is not. Without the `touch`, cargo reuses stale objects.
- **Tests that create devices** use the debug-aware `devices()` (`tests/command_list.rs`'s own, or `debug_common::devices()`), and fail on validation reports (`no_hazards` in `command_list.rs`, `clean` in `raytracing.rs`). Skips print `println!("skipped: …")`.
- **Validation runs (spec §8 test 8):** every task that touches barriers, argument buffers or a backend's recording (Tasks 1–5) also runs the binaries in `$NEW` with validation (W2, L's debug line, M's debug line) and greps the output for `VUID`, `SYNC-HAZARD` and `D3D12 ERROR`/`D3D12 CORRUPTION`. On Windows W2 turns on Vulkan synchronization validation (`VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1`) and D3D12 GPU-based validation (`COMPUSHADY_SYNC_VALIDATION=1`), as `tests/command_list.rs`'s module comment describes. Metal runs of the new tests use `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.
  - Vulkan messages go to the device's debug-message list, not to stdout, so the `grep VUID` of these lines only catches what a test prints: the new tests themselves fail on `VUID-` messages (`clean` in `raytracing.rs`, `no_hazards_or_vuids` in `command_list.rs`, review M-5).
  - `tests/indirect.rs` keeps its plain `devices()` and checks no messages: its `indirect` run under W2 is a plain run (its refusals touch no barriers, review M-6).
  - **Negative barrier check (Q13):** Tasks 3, 4 and 5 run it once each, on their backend, with a local patch that is never committed.
- **`$NEW`:** `NEW="--test command_list --test raytracing --test indirect"` in every task.
- **The full gate.** Every task ends with it. A task may skip a platform only when it changes no code compiled there, and then says so. Write the per-backend counts into the task report and compare them with the baseline (Task 1 Step 1).
  - **W (Windows, Git Bash),** GPU check before each GPU line:

    ```bash
    cd /c/Users/rober/compushady-rays-indirect
    export CARGO_TARGET_DIR=R:/cs-ri-target-w CARGO_INCREMENTAL=0
    for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady-capi --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    export COMPUSHADY_NATIVE_LIB=R:/cs-ri-target-w/release/compushady_native.dll
    export COMPUSHADY_DXC_PATH="$(find R:/cs-ri-target-w/debug -type d -name windows-x64 -path '*compushady-dxc*' | head -1)"
    cd test
    for b in d3d12 vulkan; do COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | grep -E '^(OK|FAILED|Ran)'; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_BACKEND=wgpu PYTHONPATH=../python python -m unittest 2>&1 | grep -E '^(OK|FAILED|Ran)'; done
    cd ..
    cargo doc -j 8 -p compushady --no-deps 2>&1 | grep -cE "^warning"
    ```

    The last line prints `0`. Without `COMPUSHADY_DXC_PATH` the Vulkan SDK's DXC is used and many Python tests fail.
  - **W2 (Windows, validation):**

    ```bash
    NEW="--test command_list --test raytracing --test indirect"
    for b in d3d12 vulkan; do COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --no-fail-fast $NEW -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|VUID|SYNC-HAZARD|D3D12 ERROR|D3D12 CORRUPTION"; done
    ```

  - **WASM (Windows):** `cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm 2>&1 | grep -cE "^warning"` prints `0`. It catches code that assumes a native backend (the shared checks of Task 1 run in browsers too).
  - **L (Linux),** after a fresh copy:

    ```bash
    ssh roberto@192.168.173.111 'cd /var/tmp/roberto-br/compushady-rays-indirect && export CARGO_INCREMENTAL=0 &&
      for b in vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done;
      COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing --test indirect -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|VUID|SYNC-HAZARD";
      for b in vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady-capi --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED"; done; cargo build -j 8 --release -p compushady-capi &&
      export COMPUSHADY_DXC_PATH=$(find target -type d -name linux-x64 -path "*compushady-dxc*" | head -1 | xargs realpath) &&
      cd test && for b in vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.so COMPUSHADY_BACKEND=$b PYTHONPATH=../python /var/tmp/roberto-br/cmdlist-venv/bin/python -m unittest 2>&1 | grep -E "^(OK|FAILED|Ran)"; done'
    ```

  - **M (Mac),** after a fresh copy:

    ```bash
    ssh roberta@192.168.173.5 '. ~/.cargo/env && cd ~/compushady-rays-indirect && export CARGO_INCREMENTAL=0 &&
      for b in metal vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done;
      MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing --test indirect -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked";
      for b in metal vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady-capi --no-fail-fast -- --test-threads=1 2>&1 | grep -E "^test result|FAILED"; done; cargo build -j 8 --release -p compushady -p compushady-capi &&
      export COMPUSHADY_DXC_PATH="$(cd "$(find target -type d -name macos-universal | head -1)" && pwd)" &&
      cd test && for b in metal vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.dylib COMPUSHADY_BACKEND=$b PYTHONPATH=../python python3 -m unittest 2>&1 | grep -E "^(OK|FAILED|Ran)"; done'
    ```

    `COMPUSHADY_DXC_PATH` must be absolute on the Mac: a relative one breaks after `cd test`.
  - **Known flakes:** Mac Metal `placed_resources_in_a_pass` flaked once on the step 6 baseline, and Python on Metal occasionally reports `errors=3` and passes on rerun: rerun once before treating either as a failure, and say so in the report.
  - **capi per backend (review M-4):** every capi line runs one backend per process, like the Rust suites. The existing capi tests use the default backend whatever the variable says, so they count once per line: compare per line with the baseline, which Task 1 Step 1 records with these same lines.
  - **Baseline:** Task 1 Step 1 records it after the rebase onto `main` with step 6 merged (the counts of `9d0c529` in the step 6 plan are out of date: step 6 added tests). New tests add to the passed count; nothing else may change. Python wgpu `errors=` counts and Mac Vulkan's `errors=1` (`test_bindless`) stay as in the baseline.
- **Compatibility (spec §6, Q6):**
  - Nothing existing changes behaviour, except `dispatch_indirect` (Rust, C, Python, JS), which now refuses an unaligned offset, a Readback buffer and an `offset + 12` that overflows, with `Error::Value`. All three were undefined behaviour in the APIs before.
  - **Rust source breaks:** none. `DeviceImpl` and `CommandListImpl` gain default methods only; `Op` gains a variant (backends are in this crate).
  - **The C API grows** by three functions; no existing signature changes.
- **Constants:** `DISPATCH_RAYS_ARGS_SIZE = 12` (Rust `u32`, Python int). The D3D12 descriptor is 104 bytes, its tables 88; the template region is 128 bytes; patch chunks are 64 KiB; Metal slots are 256 bytes. The patch label is exactly `"compushady dispatch_rays_indirect patch"`.
- **Lessons from steps 1–6:**
  - Find code by symbol (`fn record_dispatch_rays`, `Op::DispatchRays`, `def dispatch_rays`), never by line number: step 6 moved most line numbers the spec cites.
  - Check every signature this plan cites against the code before calling it. If the plan names something that doesn't exist, the code wins: adapt and say so in the report.
  - Every test asserts only what its input can produce. Never weaken an assertion to make a test pass; if the input can't produce what the spec asks, stop and report.
  - Metal compiles only on the Mac: write Metal code carefully, then fix it on the Mac in the same task.
  - Trait methods returning crate-private types (`Access`, `Stages`, `State`) need `#[allow(private_interfaces)]`, as `CommandListImpl::settle` has.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/lib.rs` | `check_indirect_args` (shared, Task 1); `Compute::check_indirect` uses it; re-export `DISPATCH_RAYS_ARGS_SIZE`. |
| `crates/compushady/src/raytracer.rs` | `DISPATCH_RAYS_ARGS_SIZE`, `RayTracer::check_indirect`, `dispatch_rays_indirect{,_submit,_async}`. |
| `crates/compushady/src/command_list.rs` | `CommandList::dispatch_rays_indirect`; fake-backend unit tests. |
| `crates/compushady/src/backend/mod.rs` | `Op::DispatchRaysIndirect`, `DeviceImpl::rays_indirect_args_access`. |
| `crates/compushady/src/scratch.rs` | `PatchSlots`, `PATCH_CHUNK`, `PATCH_LABEL` (pure, unit-tested). |
| `crates/compushady/src/backend/vulkan/{mod,compute,command_list,resource}.rs` | Feature check, `record_dispatch_rays_indirect`, the `Op` arm, the cached device address. |
| `crates/compushady/src/backend/d3d12/{compute,mod,command_list}.rs` | Template, `rays_desc`, `rays_template`, `dispatch_rays_signature`, patch pool, slots, copies, transitions, `ExecuteIndirect`. |
| `crates/compushady/src/backend/metal/{compute,mod,command_list}.rs` | `RayConstants`, `encode_rays_indirect`, patch kernel and pool, the `Op` arm. |
| `crates/compushady/src/backend/wgpu/command_list.rs` | `Unsupported` arm. |
| `crates/compushady/tests/{command_list,raytracing,indirect}.rs` | Spec §8 tests 1–8 and the Q6 refusals. |
| `crates/compushady-capi/src/lib.rs` | Three C functions, one capi test. |
| `python/compushady/{__init__,_native}.py`, `test/test_raytracing.py`, `test/test_command_list.py` | Python front end and tests. |
| `README.md`, `crates/compushady/README.md`, `js/compushady.js` (comment), the spec's errata | Docs (Task 8). |

---

### Task 1: Shared indirect-argument checks; `dispatch_indirect` tightened

The spec's Q6, as the user ruled: one helper with rules 5, 6, 8 and 9 of spec §6, used by `dispatch_indirect` now and by `dispatch_rays_indirect` in Task 2, in a commit of its own, with three refusals in `tests/indirect.rs`.

**Files:**
- Modify: `crates/compushady/src/lib.rs` (`impl Compute`: `check_indirect`, the doc comments of `dispatch_indirect{,_submit,_async}`; a new free function `check_indirect_args` right above `impl Compute`)
- Modify: `crates/compushady/src/command_list.rs` (`CommandList::dispatch_indirect` doc comment; `mod tests`: the fake's op names, one unit test)
- Test: `crates/compushady/tests/indirect.rs` (one test)

**Interfaces:**
- Consumes: `Resource::{info, size}`, `ResourceInfo::{is_buffer, heap_type}`, `HeapType::Readback`.
- Produces (crate): `pub(crate) fn check_indirect_args(args: &Resource, offset: u64, size: u64, what: &str) -> Result<()>` in `lib.rs`. Rules, in order, each an `Error::Value` naming `what`: `args` is a buffer; not `HeapType::Readback`; `offset % 4 == 0`; `offset.checked_add(size)` is `Some(end)` with `end <= args.size()`. It does not look at `sparse`.

- [ ] **Step 1: Preflight and baseline**

Step 6 must be merged on `main` first (spec Q7):

```bash
cd /c/Users/rober/compushady-rays-indirect
git log --oneline -15 main          # the step 6 merge with its Tasks 8-13 (breadcrumbs, C/Python/JS front ends, docs)
git status --short                  # clean
git rebase main
git log --oneline -3                # the spec commits on top of main
```

If `main` doesn't yet hold step 6 Tasks 8–13, stop and report: the plan runs after them. If the rebase conflicts (it should not: the branch only adds the spec), stop and report.

Then check the anchors this plan inserts next to (Q11); each command prints at least one line:

```bash
grep -n "fn compushady_command_list_dispatch_rays(" crates/compushady-capi/src/lib.rs
grep -n "fn compushady_raytracer_dispatch_rays_submit(" crates/compushady-capi/src/lib.rs
grep -n "def dispatch_rays_async\|def dispatch_rays(self, raytracer" python/compushady/__init__.py
grep -n "compushady_command_list_dispatch_rays\"\|def dispatch_rays_submit" python/compushady/_native.py
grep -n "Op::DispatchRays {" crates/compushady/src/backend/metal/command_list.rs
grep -n "fn debug_encoder_count" crates/compushady/src/command_list.rs
grep -n "DRAW_INDEXED_INDIRECT_ARGS_SIZE = " python/compushady/__init__.py
grep -n "let mut rt_pipeline_features" crates/compushady/src/backend/vulkan/mod.rs
grep -n "fn record_dispatch_rays(" crates/compushady/src/backend/vulkan/compute.rs
grep -n "extended_usage:" crates/compushady/src/backend/vulkan/resource.rs
grep -n "fn draw_indirect_count" crates/compushady/src/backend/mod.rs
grep -n "Op::DispatchRays {" crates/compushady/src/backend/vulkan/command_list.rs crates/compushady/src/backend/d3d12/command_list.rs
```

Run the full gate (W; W2; WASM; L; M) on the rebased, unchanged branch, after the GPU check. Write each backend's `test result` lines, the capi count and the Python totals into the report: this is the baseline every later task compares with.

- [ ] **Step 2: Write the failing unit test**

In `crates/compushady/src/command_list.rs`, `mod tests`, `impl CommandListImpl for FakeList`, `fn record`: give the indirect dispatch its own name, after the `Op::Dispatch { .. } => "Dispatch",` line:

```rust
                Op::DispatchIndirect { .. } => "DispatchIndirect",
```

Append to `mod tests`:

```rust
    /// Spec 2026-12-02 §6 rules 5, 6, 8 and 9 (Q6): refused before the tracker moves, so the
    /// list stays usable.
    #[test]
    fn dispatch_indirect_checks_its_arguments() {
        let (device, log) = fake(None);
        let c = device.create_compute(&blob(), ComputeDesc::default()).unwrap();
        let args = buffer(&device);
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let t = texture(&device);
        let mut list = device.create_command_list().unwrap();
        for (r, offset, why) in [(&args, 2, "unaligned"), (&args, 248, "past the end"), (&args, u64::MAX - 3, "overflow"), (&readback, 0, "readback"), (&t, 0, "texture")] {
            assert!(matches!(list.dispatch_indirect(&c, r, offset, &[]), Err(Error::Value(_))), "{why}");
        }
        // The last 12 bytes, at an aligned offset: accepted.
        list.dispatch_indirect(&c, &args, 244, &[]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().ops.iter().filter(|o| **o == "DispatchIndirect").count(), 1);
    }
```

- [ ] **Step 3: Run it to see it fail**

Run (W environment): `cargo test -j 8 -p compushady --lib dispatch_indirect_checks_its_arguments`
Expected: FAIL. Offset 2 and the Readback buffer are accepted today ("unaligned" assertion), and `u64::MAX - 3 + 12` panics with "attempt to add with overflow" in a debug build.

- [ ] **Step 4: Write the helper and use it**

In `crates/compushady/src/lib.rs`, right above `/// A compute pipeline with its bound resources.` (the doc comment of `pub struct Compute`):

```rust
/// The checks every indirect dispatch makes on its argument buffer (spec
/// 2026-12-02-dispatch-rays-indirect-design §6 rules 5, 6, 8 and 9): `size` bytes at `offset` of
/// a buffer that is not a Readback one, with `offset` a multiple of 4. All are `Error::Value`
/// before the list's tracker moves.
pub(crate) fn check_indirect_args(args: &Resource, offset: u64, size: u64, what: &str) -> Result<()> {
    let info = args.info();
    if !info.is_buffer() {
        return Err(Error::Value(format!("{what}: the arguments must be in a Buffer")));
    }
    // D3D12 keeps Readback buffers in COPY_DEST: neither indirect arguments nor a copy source.
    if info.heap_type == HeapType::Readback {
        return Err(Error::Value(format!("{what}: the arguments cannot be in a Readback buffer: use a Default or Upload one")));
    }
    if offset % 4 != 0 {
        return Err(Error::Value(format!("{what}: offset {offset} is not a multiple of 4")));
    }
    match offset.checked_add(size) {
        Some(end) if end <= args.size() => Ok(()),
        _ => Err(Error::Value(format!("{what}: {size} bytes at offset {offset} do not fit in the {} bytes of the buffer", args.size()))),
    }
}
```

Replace the body of `Compute::check_indirect`:

```rust
    fn check_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.check_push(push)?;
        check_indirect_args(args, offset, 12, "dispatch_indirect")
    }
```

Doc comments: `Compute::dispatch_indirect` becomes

```rust
    /// Like `dispatch` but the group counts are read (3 x u32) from `args` at `offset`: a
    /// Default or Upload buffer, `offset` a multiple of 4 (others are `Error::Value`).
```

and `CommandList::dispatch_indirect`'s the same text. `HeapType` is already in scope in `lib.rs` (`pub use types::*`); if the compiler says otherwise, use `crate::HeapType`.

- [ ] **Step 5: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib`
Expected: PASS, including `dispatch_indirect_checks_its_arguments`.

- [ ] **Step 6: The GPU refusals in `tests/indirect.rs`**

Append to `crates/compushady/tests/indirect.rs`:

```rust
/// `buf[i] += 1` for the 64 threads of each group.
const INCREMENT: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"#;

/// dispatch_indirect refuses an unaligned offset, a Readback buffer and an offset whose end
/// overflows (spec 2026-12-02 §10 Q6, the user's ruling), in a list (which stays usable) and as
/// a one-shot call.
#[test]
fn dispatch_indirect_refusals() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let args = gpu_u32(&device, &[0, 3, 1, 1]);
        let readback = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let buf = gpu_u32(&device, &[0; 256]);
        let c = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.dispatch_indirect(&c, &args, 2, &[])), "{backend:?}: unaligned");
        assert!(value(list.dispatch_indirect(&c, &readback, 0, &[])), "{backend:?}: readback");
        assert!(value(list.dispatch_indirect(&c, &args, u64::MAX - 3, &[])), "{backend:?}: overflow");
        assert!(value(c.dispatch_indirect(&args, 2, &[])), "{backend:?}: one-shot unaligned");
        // (3, 1, 1) groups at offset 4: threads 0..192.
        list.dispatch_indirect(&c, &args, 4, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let rb = device.create_buffer(BufferDesc { size: buf.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        buf.copy_to(&rb, &CopyRegion::default()).unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let want: Vec<u32> = (0..256).map(|i| u32::from(i < 192)).collect();
        assert_eq!(got, want, "{backend:?}");
    }
}
```

Run: `COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --no-fail-fast --test indirect -- --test-threads=1` (GPU check first).
Expected: PASS (2 tests).

- [ ] **Step 7: Commit**

```bash
git commit -m "Tighten dispatch_indirect's argument checks" -- crates/compushady/src/lib.rs crates/compushady/src/command_list.rs crates/compushady/tests/indirect.rs
```

- [ ] **Step 8: The full gate**

W, W2, WASM, L, M. Expected against the baseline: `--lib` +1 on every platform; `indirect` +1 on every backend (it passes on wgpu too: `dispatch_indirect` works there); everything else unchanged.

---

### Task 2: The core API, with every backend still refusing

`DISPATCH_RAYS_ARGS_SIZE`, `Op::DispatchRaysIndirect`, `DeviceImpl::rays_indirect_args_access`, `CommandList::dispatch_rays_indirect`, the `RayTracer` one-shots and checks (spec §3, §5, §6). wgpu refuses for good (spec §4.4); D3D12, Vulkan and Metal refuse until Tasks 3–5 (Q2).

**Files:**
- Modify: `crates/compushady/src/backend/mod.rs` (`enum Op`, `trait DeviceImpl`)
- Modify: `crates/compushady/src/raytracer.rs` (constant, `impl RayTracer`)
- Modify: `crates/compushady/src/lib.rs` (`pub use raytracer::{...}`)
- Modify: `crates/compushady/src/command_list.rs` (`CommandList::dispatch_rays_indirect` after `dispatch_rays`; `mod tests`: the fake)
- Modify: `crates/compushady/src/backend/wgpu/command_list.rs` (the `Op::DispatchRays { .. } | ...` arm)
- Modify: `crates/compushady/src/backend/{d3d12,vulkan,metal}/command_list.rs` (temporary arms in `record`/`record_op`; Metal: one arm only, Q11)

**Interfaces:**
- Consumes: `check_indirect_args` (Task 1), `RayTracer::check_push`, `CommandList::{usable, not_in_pass, check_device, take_uses, bindings_of, resource_use, run, hold}`.
- Produces (public):
  - `pub const DISPATCH_RAYS_ARGS_SIZE: u32 = 12;` (re-exported from the crate root);
  - `CommandList::dispatch_rays_indirect(&mut self, rt: &RayTracer, args: &Resource, offset: u64, push: &[u8]) -> Result<()>`;
  - `RayTracer::dispatch_rays_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()>`, `dispatch_rays_indirect_submit(..) -> Result<Fence>`, `dispatch_rays_indirect_async(..) -> GpuFuture`.
- Produces (backend):
  - `Op::DispatchRaysIndirect { pipeline: &'a Arc<dyn RayTracerImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, push: &'a [u8] }`;
  - `DeviceImpl::rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages)`, default `(Access::Indirect, Stages::INDIRECT)`.
- Produces (crate): `RayTracer::check_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()>`.

- [ ] **Step 1: Extend the fake backend and write the failing unit tests**

In `crates/compushady/src/command_list.rs`, `mod tests`:

1. Add to the `use` lines: `use crate::RayTracerDesc;` and, in the `crate::backend::{...}` import, `RayTracerDescImpl, RayTracerImpl`.
2. Add to `struct Log`:

```rust
        /// The device reports no ray tracing pipelines.
        no_rt_pipeline: bool,
        /// What `rays_indirect_args_access` returns (`None`: the trait's default).
        rays_access: Option<(Access, Stages)>,
        /// The `after` access of every barrier the backend got, in order.
        barrier_after: Vec<Access>,
```

3. `FakeList::barriers` logs the accesses:

```rust
        fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
            let mut log = self.0.lock().unwrap();
            log.ops.push("barriers");
            log.barrier_after.extend(barriers.iter().map(|b| b.after.access));
            Ok(())
        }
```

4. In `FakeList::record`'s name match, after the `DispatchIndirect` arm of Task 1:

```rust
                Op::DispatchRaysIndirect { .. } => "DispatchRaysIndirect",
```

5. A fake ray tracer, next to `struct FakeRasterizer`:

```rust
    struct FakeRayTracer;

    impl RayTracerImpl for FakeRayTracer {
        fn snapshot(&self) -> RecordedBindings {
            Arc::new(())
        }
        fn bind(&self, _class: BindingClass, _index: u32, _resource: &Arc<dyn ResourceImpl>) -> Result<()> {
            Ok(())
        }
    }
```

6. In `impl DeviceImpl for FakeDevice`, `capabilities` becomes

```rust
        fn capabilities(&self) -> Capabilities {
            let log = self.log.lock().unwrap();
            Capabilities { rasterizer: !log.no_rasterizer, bindless: true, raytracing_pipeline: !log.no_rt_pipeline, ..Default::default() }
        }
```

and two methods are added:

```rust
        fn create_raytracer(&self, _library: &ShaderBlob, _desc: &RayTracerDescImpl<'_>) -> Result<Arc<dyn RayTracerImpl>> {
            Ok(Arc::new(FakeRayTracer))
        }
        #[allow(private_interfaces)]
        fn rays_indirect_args_access(&self) -> (Access, Stages) {
            self.log.lock().unwrap().rays_access.unwrap_or((Access::Indirect, Stages::INDIRECT))
        }
```

7. The tests, appended to `mod tests`:

```rust
    /// Spec 2026-12-02 §5: the argument buffer is tracked with the access the backend reads it
    /// with (D3D12 copies it, Metal reads it in a shader, Vulkan fetches it as arguments).
    #[test]
    fn dispatch_rays_indirect_tracks_args_with_the_backend_access() {
        for (access, stages) in [(Access::Indirect, Stages::INDIRECT), (Access::CopySrc, Stages::TRANSFER), (Access::ShaderRead, Stages::COMPUTE)] {
            let (device, log) = fake(None);
            log.lock().unwrap().rays_access = Some((access, stages));
            let (src, args) = (buffer(&device), buffer(&device));
            let rt = device.create_raytracer(&blob(), RayTracerDesc::default()).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.copy(&src, &args, &CopyRegion::default()).unwrap();
            list.dispatch_rays_indirect(&rt, &args, 16, &[]).unwrap();
            device.submit(list).unwrap();
            let log = log.lock().unwrap();
            assert_eq!(log.ops, vec!["Copy", "barriers", "DispatchRaysIndirect"], "{access:?}");
            assert_eq!(log.barrier_after, vec![access]);
        }
    }

    /// Spec 2026-12-02 §6: every refusal comes before the tracker moves, so the list stays
    /// usable; the capability check is the list call's own (Q4).
    #[test]
    fn dispatch_rays_indirect_refusals_leave_the_list_usable() {
        let (device, log) = fake(None);
        let (other, _) = fake(None);
        let rt = device.create_raytracer(&blob(), RayTracerDesc { push_size: 4, ..Default::default() }).unwrap();
        let args = buffer(&device);
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let sparse = device.create_buffer(BufferDesc { size: 256, sparse: true, ..Default::default() }).unwrap();
        let foreign = buffer(&other);
        let t = texture(&device);
        let mut list = device.create_command_list().unwrap();
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 2, &[])), "unaligned");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 248, &[])), "past the end");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, u64::MAX - 3, &[])), "overflow");
        assert!(value(list.dispatch_rays_indirect(&rt, &t, 0, &[])), "texture");
        assert!(value(list.dispatch_rays_indirect(&rt, &readback, 0, &[])), "readback");
        assert!(value(list.dispatch_rays_indirect(&rt, &sparse, 0, &[])), "sparse");
        assert!(value(list.dispatch_rays_indirect(&rt, &foreign, 0, &[])), "another device");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[0; 8])), "push");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[])), "in a pass");
        list.end_render().unwrap();
        log.lock().unwrap().no_rt_pipeline = true;
        assert!(matches!(list.dispatch_rays_indirect(&rt, &args, 0, &[]), Err(Error::Unsupported(_))), "capability");
        log.lock().unwrap().no_rt_pipeline = false;
        // The last 12 bytes at an aligned offset, with push constants: accepted.
        list.dispatch_rays_indirect(&rt, &args, 244, &[1, 2, 3, 4]).unwrap();
        device.submit(list).unwrap();
        assert_eq!(log.lock().unwrap().ops.iter().filter(|o| **o == "DispatchRaysIndirect").count(), 1);
    }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -j 8 -p compushady --lib dispatch_rays_indirect`
Expected: compile errors: `Op::DispatchRaysIndirect`, `rays_indirect_args_access` and `CommandList::dispatch_rays_indirect` don't exist.

- [ ] **Step 3: `Op` and the device hook**

In `crates/compushady/src/backend/mod.rs`, `enum Op`, after `DispatchRays { .. },`:

```rust
    /// `DispatchRays` with width, height and depth read (3 x u32) from `args` at `offset` when the
    /// GPU runs it (spec 2026-12-02-dispatch-rays-indirect-design §4).
    DispatchRaysIndirect { pipeline: &'a Arc<dyn RayTracerImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, push: &'a [u8] },
```

In `trait DeviceImpl`, after `fn draw_indirect_count`:

```rust
    /// How the backend reads `dispatch_rays_indirect`'s argument buffer, for the tracker (spec
    /// 2026-12-02 §5): fetched as indirect arguments (Vulkan, the default), copied (D3D12), or
    /// read by a shader (Metal).
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages) {
        (crate::tracker::Access::Indirect, crate::tracker::Stages::INDIRECT)
    }
```

- [ ] **Step 4: The constant, the checks and the one-shots**

In `crates/compushady/src/raytracer.rs`, after the `use` lines:

```rust
/// Size of the arguments of one indirect ray dispatch: 3 x u32 (width, height, depth), the
/// layout of `VkTraceRaysIndirectCommandKHR` and the tail of `D3D12_DISPATCH_RAYS_DESC`.
pub const DISPATCH_RAYS_ARGS_SIZE: u32 = 12;
```

In `impl RayTracer`, after `dispatch_rays_async`:

```rust
    /// `dispatch_rays_indirect`'s checks (spec 2026-12-02 §6 rules 4 to 9): the push constants,
    /// then the argument buffer (shared with `dispatch_indirect`), which also cannot be sparse
    /// (Vulkan takes its device address).
    pub(crate) fn check_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.check_push(push)?;
        crate::check_indirect_args(args, offset, DISPATCH_RAYS_ARGS_SIZE as u64, "dispatch_rays_indirect")?;
        if args.info().buffer.is_some_and(|b| b.sparse) {
            return Err(Error::Value("dispatch_rays_indirect: the arguments cannot be in a sparse buffer".into()));
        }
        Ok(())
    }

    /// Like `dispatch_rays`, with width, height and depth read ([`DISPATCH_RAYS_ARGS_SIZE`]
    /// bytes, 3 x u32) from `args` at `offset` when the GPU runs it, then wait. `args` is a
    /// Default or Upload buffer, not sparse; `offset` is a multiple of 4. A size of 0 launches
    /// nothing. Sizes past the device's limits (2^30 rays on D3D12, Vulkan's
    /// `maxRayDispatchInvocationCount` and per-dimension limits) are the caller's to avoid: the
    /// GPU writes them, and compushady neither checks nor clamps them.
    pub fn dispatch_rays_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        Device::finish(self.dispatch_rays_indirect_submit(args, offset, push)?)
    }

    /// Queue `dispatch_rays_indirect` without waiting.
    pub fn dispatch_rays_indirect_submit(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch_rays_indirect(self, args, offset, push))
    }

    /// `dispatch_rays_indirect` as a future.
    pub fn dispatch_rays_indirect_async(&self, args: &Resource, offset: u64, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_rays_indirect_submit(args, offset, push))
    }
```

In `crates/compushady/src/lib.rs`: `pub use raytracer::{DISPATCH_RAYS_ARGS_SIZE, HitGroup, RayTracer, RayTracerDesc};`.

- [ ] **Step 5: The list call**

In `crates/compushady/src/command_list.rs`, after `pub fn dispatch_rays`:

```rust
    /// Like `dispatch_rays`, but width, height and depth are read (3 x u32,
    /// [`DISPATCH_RAYS_ARGS_SIZE`](crate::DISPATCH_RAYS_ARGS_SIZE) bytes) from `args` at
    /// `offset` when the GPU runs the dispatch. `args` is a Default or Upload buffer, not sparse,
    /// and `offset` a multiple of 4. A GPU write of `args` earlier in the list is ordered before
    /// the dispatch. Sizes are not checked against the device's limits (see
    /// [`RayTracer::dispatch_rays_indirect`]).
    pub fn dispatch_rays_indirect(&mut self, rt: &RayTracer, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.usable()?;
        self.not_in_pass("dispatch_rays_indirect")?;
        self.check_device(&rt.device)?;
        self.check_device(&args.device)?;
        // Feature checks before the tracker moves: a backend refusal would poison the list.
        if !self.device.capabilities().raytracing_pipeline {
            return Err(Error::Unsupported("ray tracing pipelines on this device".into()));
        }
        rt.check_indirect(args, offset, push)?;
        let mut uses = self.take_uses();
        let bindings = self.bindings_of(rt.bindings.stamp(), Stages::RAY_TRACING, || rt.snapshot(), &mut uses);
        let (access, stages) = self.device.inner.rays_indirect_args_access();
        self.resource_use(&mut uses, args, access, stages)?;
        self.run(&uses, rt.heap.is_some(), Op::DispatchRaysIndirect { pipeline: &rt.inner, bindings: &bindings, args: args.inner.as_ref(), offset, push })?;
        self.hold(&rt.inner, Some(bindings), &rt._samplers, rt.heap.as_ref());
        self.uses = uses;
        Ok(())
    }
```

Also add `dispatch_rays_indirect` to the list of calls refused inside a pass in the `CommandList` doc comment ("Anything else (`dispatch`, `dispatch_rays`, `dispatch_rays_indirect`, `copy`, ...").

- [ ] **Step 6: The backend arms**

- `crates/compushady/src/backend/wgpu/command_list.rs`: the ray-tracing arm becomes `Op::DispatchRays { .. } | Op::DispatchRaysIndirect { .. } | Op::BuildTlas { .. } | Op::BuildBlas { .. } => return Err(Error::Unsupported("ray tracing on wgpu".into())),`.
- `crates/compushady/src/backend/vulkan/command_list.rs`, `fn record`, after the `Op::DispatchRays` arm:

  ```rust
            Op::DispatchRaysIndirect { .. } => return Err(Error::Unsupported("dispatch_rays_indirect on vulkan: not implemented yet".into())),
  ```

- `crates/compushady/src/backend/d3d12/command_list.rs`, `fn record`, after the `Op::DispatchRays` arm, the same with "d3d12".
- `crates/compushady/src/backend/metal/command_list.rs`, `fn record_op`, after the `Op::DispatchRays` arm (one arm, nothing else in this file, Q11):

  ```rust
            Op::DispatchRaysIndirect { .. } => Err(Error::Unsupported("dispatch_rays_indirect on metal: not implemented yet".into())),
  ```

Check each arm's surrounding shape (`return Err(...)` inside a `match` that falls through to `Ok(())`, or an expression arm) and match it; the code wins over this plan. If `Error` isn't imported in a file, use `crate::Error`.

- [ ] **Step 7: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib`
Expected: PASS, including the two new tests.

- [ ] **Step 8: Commit**

```bash
git commit -m "Add dispatch_rays_indirect to the core" -- crates/compushady/src/backend/mod.rs crates/compushady/src/raytracer.rs crates/compushady/src/lib.rs crates/compushady/src/command_list.rs crates/compushady/src/backend/wgpu/command_list.rs crates/compushady/src/backend/vulkan/command_list.rs crates/compushady/src/backend/d3d12/command_list.rs crates/compushady/src/backend/metal/command_list.rs
```

- [ ] **Step 9: The full gate**

W, W2, WASM, L, M (the Mac build is the check that the Metal arm compiles). Expected: `--lib` +2 everywhere; nothing else changes.

---

### Task 3: Vulkan, and the GPU tests

`vkCmdTraceRaysIndirectKHR` (spec §4.2), the feature (§3.3, Q1), and spec §8 tests 1–6 and 8, running on Vulkan (Windows, Linux) with D3D12 and Metal listed in `RAYS_INDIRECT_NOT_YET` (Q2).

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/mod.rs` (the `rt_pipeline` feature read; `rt_pipeline_features`)
- Modify: `crates/compushady/src/backend/vulkan/resource.rs` (`struct VulkanResource`, its one literal, a new method)
- Modify: `crates/compushady/src/backend/vulkan/compute.rs` (`record_dispatch_rays_indirect` after `record_dispatch_rays`)
- Modify: `crates/compushady/src/backend/vulkan/command_list.rs` (the arm of Task 2)
- Test: `crates/compushady/tests/command_list.rs` (helpers, tests 1, 3, 7, and the segment-split test of review I-1), `crates/compushady/tests/raytracing.rs` (helpers, tests 2, 4, 5, 6)

**Interfaces:**
- Consumes: `Op::DispatchRaysIndirect`, `CommandList::dispatch_rays_indirect`, the `RayTracer` one-shots (Task 2); `VulkanCompute::{sbt, record_into}`, `Logical::rt_pipeline`.
- Produces (backend): `VulkanResource::device_address(&self) -> Result<u64>` (cached); `VulkanCompute::record_dispatch_rays_indirect(&self, d: &ash::Device, cmd: vk::CommandBuffer, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()>`.
- Produces (tests): `RAYS_INDIRECT_NOT_YET: &[BackendKind]` in both test files (Tasks 4 and 5 edit it); `COVER_LIBRARY`, `args_writer` (slow, Q13), `cover_raytracer`, `expected_cover`, `rays_indirect_ready` in both test files; `no_hazards_or_vuids` and `HEAP_INCREMENT` in `tests/command_list.rs` only.

- [ ] **Step 1: Write the GPU tests**

In `crates/compushady/tests/command_list.rs`, after the `read_f32` helper:

```rust
/// Backends whose dispatch_rays_indirect is not built yet: their tests skip.
const RAYS_INDIRECT_NOT_YET: &[BackendKind] = &[BackendKind::D3D12, BackendKind::Metal];

/// dispatch_rays_indirect's ray generation (spec 2026-12-02 §8): every ray writes 1 + its linear
/// index into `cover`; ray (0, 0, 0) writes DispatchRaysDimensions() into `dims`.
const COVER_LIBRARY: &str = r#"
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"#;

/// A compute shader writing `(x, y, z)` at u32 `index` of `args` (a structured buffer of uints,
/// zeros before), after a dependent multiply-add chain of 1 << 18 steps (about 1 ms on one
/// thread, plan Q13). The stored values depend on the chain (`k` is 0 unless the chain lands on
/// one constant), so the compiler keeps it, and a read of `args` that doesn't wait for this
/// write sees zeros: test 1 then fails.
fn args_writer(index: u32, [x, y, z]: [u32; 3]) -> String {
    format!(
        "RWStructuredBuffer<uint> args : register(u0);\n\
         [numthreads(1, 1, 1)]\n\
         void main()\n\
         {{\n\
         uint v = args[{index}];\n\
         for (uint i = 0; i < (1u << 18); i++)\n\
         v = v * 1664525u + 1013904223u;\n\
         uint k = v == 0x9e3779b9u ? 0x80000000u : 0u;\n\
         args[{index}] = {x}u ^ k; args[{i1}] = {y}u ^ k; args[{i2}] = {z}u ^ k;\n\
         }}\n",
        i1 = index + 1,
        i2 = index + 2
    )
}

fn cover_raytracer(device: &Device, cover: &Buffer, dims: &Buffer) -> RayTracer {
    device.create_raytracer(&shaders::hlsl(COVER_LIBRARY, "", "lib_6_3"), RayTracerDesc { raygen: "raygen", uav: &[cover, dims], ..Default::default() }).unwrap()
}

/// `len` words: `1 + i` for the first `count`, the 0xFFFFFFFF prefill after.
fn expected_cover(count: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| if i < count { i + 1 } else { u32::MAX }).collect()
}

/// `no_hazards`, plus validation-layer VUIDs (review M-5), with the exception `clean` in
/// tests/raytracing.rs makes. One read of the messages: reading them clears them.
fn no_hazards_or_vuids(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| {
        !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"))
    };
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?}: {reports:#?}", device.backend());
}

/// Devices that run dispatch_rays_indirect (with DXC), or why not.
fn rays_indirect_ready(device: &Device) -> bool {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return false;
    }
    if !device.capabilities().raytracing_pipeline || RAYS_INDIRECT_NOT_YET.contains(&device.backend()) {
        println!("skipped: {:?} has no dispatch_rays_indirect", device.backend());
        return false;
    }
    true
}
```

Append to `crates/compushady/tests/command_list.rs`:

```rust
/// Spec 2026-12-02 §8 tests 1 and 8: a dispatch writes (13, 7, 2) at offset 16 (not multiples of
/// Metal's 8 x 8 groups), and dispatch_rays_indirect in the same list launches exactly those
/// 182 rays. No user barrier: the tracker orders the write before the argument read.
#[test]
fn rays_indirect_args_written_by_a_dispatch() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[0; 8]);
        let writer = device.create_compute(&shaders::hlsl(args_writer(4, [13, 7, 2]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let cover = gpu_u32(&device, &[u32::MAX; 256]);
        let dims = gpu_u32(&device, &[u32::MAX; 4]);
        let rt = cover_raytracer(&device, &cover, &dims);
        let rb = device.create_buffer(BufferDesc { size: 256 * 4, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 16, &[]).unwrap();
        list.copy(&cover, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, expected_cover(13 * 7 * 2, 256), "{backend:?}");
        assert_eq!(read_u32(&device, &dims), vec![13, 7, 2, u32::MAX], "{backend:?}");
        no_hazards_or_vuids(&device);
    }
}

/// Spec 2026-12-02 §8 tests 3 and 8: two indirect ray dispatches in one list, from offsets 0 and
/// 12 of one buffer, into different UAVs (rebound between them: bindings are taken at record
/// time). On D3D12 the second reuses the first's patch chunk; on Metal it takes a second slot.
#[test]
fn two_rays_indirect_dispatches_in_one_list() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[4, 4, 1, 9, 1, 1]);
        let (cover_a, dims_a) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let (cover_b, dims_b) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover_a, &dims_a);
        let mut list = device.create_command_list().unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        rt.bind_uav(0, &cover_b).unwrap();
        rt.bind_uav(1, &dims_b).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 12, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &cover_a), expected_cover(16, 64), "{backend:?}: first");
        assert_eq!(read_u32(&device, &dims_a), vec![4, 4, 1, u32::MAX], "{backend:?}: first");
        assert_eq!(read_u32(&device, &cover_b), expected_cover(9, 64), "{backend:?}: second");
        assert_eq!(read_u32(&device, &dims_b), vec![9, 1, 1, u32::MAX], "{backend:?}: second");
        no_hazards_or_vuids(&device);
    }
}

/// Spec 2026-12-02 §8 test 7: on Metal a compute dispatch and dispatch_rays_indirect (its patch
/// kernel and the emulated kernel) share one compute encoder; other backends count no encoders.
#[test]
fn rays_indirect_shares_the_compute_encoder() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[0; 4]);
        let writer = device.create_compute(&shaders::hlsl(args_writer(0, [5, 3, 1]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let (cover, dims) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        assert_eq!(list.debug_encoder_count(), if backend == BackendKind::Metal { 1 } else { 0 }, "{backend:?}");
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &cover), expected_cover(15, 64), "{backend:?}");
        no_hazards_or_vuids(&device);
    }
}

/// `t[i] += 1` for 64 threads, the buffer picked by heap index from the push constant.
const HEAP_INCREMENT: &str = r#"
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[id.x] += 1;
}
"#;

/// Review I-1 (plan Q7): a heap compute dispatch between two indirect ray dispatches cuts a
/// D3D12 list into segments (before and after it), so the second ray dispatch takes the next
/// slot of the first's patch chunk in a later segment, where the chunk has decayed to COMMON.
/// Under GPU-based validation (W2) a wrong chunk state is a D3D12 error. Other backends fence
/// the heap dispatch; the results must hold there too.
#[test]
fn rays_indirect_across_a_segment_split() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            Err(e) => panic!("{backend:?}: {e}"),
        };
        let shader = shaders::hlsl(HEAP_INCREMENT, "main", "cs_6_6");
        if let Err(e) = shader.compile(device.shader_binary_type()) {
            println!("skipped: {backend:?} cannot compile SM 6.6 heap access: {e}");
            continue;
        }
        let counts = gpu_u32(&device, &[0; 64]);
        let index = heap.add_uav(&counts).unwrap();
        let inc = device.create_compute(&shader, ComputeDesc { heap: Some(&heap), push_size: 4, ..Default::default() }).unwrap();
        let args = gpu_u32(&device, &[4, 4, 1, 9, 1, 1]);
        let (cover_a, dims_a) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let (cover_b, dims_b) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover_a, &dims_a);
        let mut list = device.create_command_list().unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &index.to_le_bytes()).unwrap();
        rt.bind_uav(0, &cover_b).unwrap();
        rt.bind_uav(1, &dims_b).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 12, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &cover_a), expected_cover(16, 64), "{backend:?}: before the split");
        assert_eq!(read_u32(&device, &dims_a), vec![4, 4, 1, u32::MAX], "{backend:?}: before the split");
        assert_eq!(read_u32(&device, &counts), vec![1; 64], "{backend:?}: the heap dispatch");
        assert_eq!(read_u32(&device, &cover_b), expected_cover(9, 64), "{backend:?}: after the split");
        assert_eq!(read_u32(&device, &dims_b), vec![9, 1, 1, u32::MAX], "{backend:?}: after the split");
        no_hazards_or_vuids(&device);
    }
}
```

If `DescriptorHeap::add_uav` returns another type than `u32`, push its index as 4 little-endian bytes all the same (`tests/heap.rs` shows the call).

In `crates/compushady/tests/raytracing.rs`, after `use compushady::*;`:

```rust
mod debug_common;
```

and after the `gpu_buffer` helper:

```rust
/// Backends whose dispatch_rays_indirect is not built yet: their tests skip.
const RAYS_INDIRECT_NOT_YET: &[BackendKind] = &[BackendKind::D3D12, BackendKind::Metal];

/// A structured buffer of `values` (u32).
fn gpu_words(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read_bytes(device: &Device, buffer: &Buffer) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap()
}

fn read_words(device: &Device, buffer: &Buffer) -> Vec<u32> {
    read_bytes(device, buffer).chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// An Upload buffer holding `values` (u32).
fn upload_words(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    b.upload(&bytes, 0).unwrap();
    b
}
```

followed by exact copies of `COVER_LIBRARY`, `args_writer`, `cover_raytracer`, `expected_cover` and `rays_indirect_ready` from `tests/command_list.rs` above (copying small helpers between test files is the repo convention).

Append to `crates/compushady/tests/raytracing.rs`:

```rust
// dispatch_rays_indirect against dispatch_rays: a 16 x 8 image over two triangles (instance 3,
// hit group 0, at the origin; instance 4, hit group 1, at x = 50) and misses, with a push
// constant added to every value. Ray origins avoid the triangles' edges (x + z is never 1).
const IMAGE_LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
struct Push { float bias; float3 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

struct Payload { float value; };

[shader("raygeneration")]
void raygen()
{
    uint2 i = DispatchRaysIndex().xy;
    uint2 n = DispatchRaysDimensions().xy;
    float x = (i.x % 8) / 8.0 + 0.0625 + (i.x >= 8 ? 50.0 : 0.0);
    float z = i.y / 8.0 + 0.03125;
    RayDesc ray;
    ray.Origin = float3(x, 5, z);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    result[i.y * n.x + i.x] = payload.value + push.bias;
}

[shader("miss")]
void miss(inout Payload payload) { payload.value = -1; }

[shader("closesthit")]
void first(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 100 + InstanceID() + RayTCurrent() / 10; }

[shader("closesthit")]
void second(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 200 + InstanceID() + RayTCurrent() / 10; }
"#;

/// Spec 2026-12-02 §8 test 2: the image dispatch_rays_indirect makes with (16, 8, 1) in an
/// Upload buffer is byte for byte the one dispatch_rays(16, 8, 1) makes, with miss shaders, two
/// hit groups, a TLAS and push constants (on D3D12: the template's shader-table ranges).
#[test]
fn rays_indirect_matches_dispatch_rays() {
    for device in debug_common::devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        let tlas = device.create_tlas(2).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 3), TlasInstance { hit_group: 1, ..TlasInstance::new(&blas, far, 4) }]).unwrap();
        let indirect_out = gpu_words(&device, &[u32::MAX; 128]);
        let direct_out = gpu_words(&device, &[u32::MAX; 128]);
        let rt = device
            .create_raytracer(
                &shaders::hlsl(IMAGE_LIBRARY, "", "lib_6_3"),
                RayTracerDesc {
                    raygen: "raygen",
                    miss: &["miss"],
                    hit_groups: &[HitGroup::closest_hit("first"), HitGroup::closest_hit("second")],
                    srv: &[tlas.resource()],
                    uav: &[&indirect_out],
                    push_size: 16,
                    ..Default::default()
                },
            )
            .unwrap();
        let push = floats(&[0.25, 0.0, 0.0, 0.0]);
        let args = upload_words(&device, &[16, 8, 1]);
        rt.dispatch_rays_indirect(&args, 0, &push).unwrap();
        rt.bind_uav(0, &direct_out).unwrap();
        rt.dispatch_rays(16, 8, 1, &push).unwrap();
        let (indirect, direct) = (read_bytes(&device, &indirect_out), read_bytes(&device, &direct_out));
        // The direct image alone first (review M-8): no ray tracing test used push constants
        // before this one. Not a trivial image either: every ray wrote one of the three
        // outcomes, and each occurs.
        let values: Vec<f32> = direct.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let outcomes = [103.75f32, 204.75, -0.75];
        assert!(values.iter().all(|v| outcomes.contains(v)), "{backend:?}: direct dispatch_rays with push constants: {values:?}");
        for o in outcomes {
            assert!(values.contains(&o), "{backend:?}: direct dispatch_rays with push constants: no {o} in {values:?}");
        }
        assert_eq!(indirect, direct, "{backend:?}: indirect against direct");
        clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 4: (0, 5, 1), (5, 0, 1) and (5, 5, 0) launch no rays and are not
/// errors; a direct dispatch recorded after them in the same list still runs.
#[test]
fn rays_indirect_zero_sizes_launch_nothing() {
    for device in debug_common::devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = upload_words(&device, &[0, 5, 1, 5, 0, 1, 5, 5, 0]);
        let (cover, dims) = (gpu_words(&device, &[u32::MAX; 64]), gpu_words(&device, &[u32::MAX; 4]));
        let (cover2, dims2) = (gpu_words(&device, &[u32::MAX; 64]), gpu_words(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        let mut list = device.create_command_list().unwrap();
        for offset in [0, 12, 24] {
            list.dispatch_rays_indirect(&rt, &args, offset, &[]).unwrap();
        }
        rt.bind_uav(0, &cover2).unwrap();
        rt.bind_uav(1, &dims2).unwrap();
        list.dispatch_rays(&rt, 2, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_words(&device, &cover), vec![u32::MAX; 64], "{backend:?}: zero sizes wrote");
        assert_eq!(read_words(&device, &dims), vec![u32::MAX; 4], "{backend:?}: zero sizes wrote");
        assert_eq!(read_words(&device, &cover2), expected_cover(2, 64), "{backend:?}: the direct dispatch after them");
        assert_eq!(read_words(&device, &dims2), vec![2, 1, 1, u32::MAX], "{backend:?}");
        clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 5: RayTracer::dispatch_rays_indirect, _submit then wait, and _async
/// each give test 1's coverage from GPU-written arguments.
#[test]
fn rays_indirect_one_shot_forms() {
    for device in debug_common::devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_words(&device, &[0; 8]);
        device.create_compute(&shaders::hlsl(args_writer(4, [13, 7, 2]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        let (cover, dims) = (gpu_words(&device, &[u32::MAX; 256]), gpu_words(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        for form in ["wait", "submit", "async"] {
            let (cover, dims) = (gpu_words(&device, &[u32::MAX; 256]), gpu_words(&device, &[u32::MAX; 4]));
            rt.bind_uav(0, &cover).unwrap();
            rt.bind_uav(1, &dims).unwrap();
            match form {
                "wait" => rt.dispatch_rays_indirect(&args, 16, &[]).unwrap(),
                "submit" => rt.dispatch_rays_indirect_submit(&args, 16, &[]).unwrap().wait().unwrap(),
                _ => debug_common::block_on(rt.dispatch_rays_indirect_async(&args, 16, &[])).unwrap(),
            }
            assert_eq!(read_words(&device, &cover), expected_cover(13 * 7 * 2, 256), "{backend:?}: {form}");
            assert_eq!(read_words(&device, &dims), vec![13, 7, 2, u32::MAX], "{backend:?}: {form}");
        }
        clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 6: each refusal is an Error::Value before the list changes, and a
/// valid dispatch_rays_indirect on the same list then gives the right result. Without ray
/// tracing pipelines (wgpu) no RayTracer exists: creating one is the Error::Unsupported (Q4).
#[test]
fn rays_indirect_refusals_leave_the_list_usable() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for device in debug_common::devices() {
        let backend = device.backend();
        if !device.capabilities().raytracing_pipeline {
            assert!(matches!(device.create_raytracer(&shaders::hlsl(COVER_LIBRARY, "", "lib_6_3"), RayTracerDesc::default()), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        }
        if !rays_indirect_ready(&device) {
            continue;
        }
        let args = gpu_words(&device, &[2, 1, 1, 0, 0, 0, 0, 0]);
        let (cover, dims) = (gpu_words(&device, &[u32::MAX; 64]), gpu_words(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        let readback = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let other = Device::best(backend).unwrap();
        let foreign = gpu_words(&other, &[2, 1, 1]);
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 2, &[])), "{backend:?}: unaligned");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 32 - 8, &[])), "{backend:?}: too small");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, u64::MAX - 3, &[])), "{backend:?}: overflow");
        assert!(value(list.dispatch_rays_indirect(&rt, &texture, 0, &[])), "{backend:?}: texture");
        assert!(value(list.dispatch_rays_indirect(&rt, &readback, 0, &[])), "{backend:?}: readback");
        assert!(value(list.dispatch_rays_indirect(&rt, &foreign, 0, &[])), "{backend:?}: another device");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[0; 4])), "{backend:?}: push larger than push_size");
        if device.capabilities().sparse {
            let sparse = device.create_buffer(BufferDesc { size: 64 * 1024, sparse: true, ..Default::default() }).unwrap();
            assert!(value(list.dispatch_rays_indirect(&rt, &sparse, 0, &[])), "{backend:?}: sparse");
        }
        if device.capabilities().rasterizer {
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &texture, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
            assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[])), "{backend:?}: in a pass");
            list.end_render().unwrap();
        }
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_words(&device, &cover), expected_cover(2, 64), "{backend:?}");
        assert_eq!(read_words(&device, &dims), vec![2, 1, 1, u32::MAX], "{backend:?}");
        clean(&device);
    }
}
```

If `list.end_render()` or `RenderPassDesc`'s fields differ from the above, follow `tests/render_pass.rs` (`begin_render(&RenderPassDesc { color: &[...], depth: None })`).

- [ ] **Step 2: Run them to see them fail on Vulkan**

Commit the tests as a WIP commit by path (they compile: Task 2's stub arm makes them fail at run time), then run on Windows Vulkan (GPU check first):

```bash
git commit -m "WIP: dispatch_rays_indirect GPU tests" -- crates/compushady/tests/command_list.rs crates/compushady/tests/raytracing.rs
COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing rays_indirect -- --test-threads=1
```

Expected: the 8 new tests FAIL with "dispatch_rays_indirect on vulkan: not implemented yet" (the poisoned list), except that `rays_indirect_refusals_leave_the_list_usable` gets through its refusals first. On `COMPUSHADY_TEST_BACKEND=d3d12` they print `skipped` and pass.

- [ ] **Step 3: The feature (Q1)**

In `crates/compushady/src/backend/vulkan/mod.rs`, the `rt_pipeline` block:

```rust
            let rt_pipeline = raytracing && has(ash::khr::ray_tracing_pipeline::NAME) && {
                let mut p = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut p);
                i.get_physical_device_features2(self.physical, &mut f2);
                // vkCmdTraceRaysIndirectKHR (dispatch_rays_indirect): the Vulkan spec requires it
                // with rayTracingPipeline; a driver without it gets no ray tracing pipelines
                // rather than half of them (spec 2026-12-02 §3.3).
                p.ray_tracing_pipeline != 0 && p.ray_tracing_pipeline_trace_rays_indirect != 0
            };
```

and the features chained at device creation:

```rust
            let mut rt_pipeline_features = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true).ray_tracing_pipeline_trace_rays_indirect(true);
```

- [ ] **Step 4: The cached device address**

In `crates/compushady/src/backend/vulkan/resource.rs`, `struct VulkanResource`, after `extended_usage`:

```rust
    /// The buffer's device address, fetched on first use (dispatch_rays_indirect).
    address: std::sync::OnceLock<u64>,
```

Add `address: std::sync::OnceLock::new(),` to all three literals of the struct (review M-3): the buffer's `Self {` in the buffer constructor, the texture's `Self {` in the texture constructor, and the view's `Ok(Arc::new(VulkanResource {`. The compiler lists any you miss ("missing field `address`"). In `impl VulkanResource`:

```rust
    /// The buffer's device address (fetched once). Non-sparse buffers of a ray tracing device
    /// have SHADER_DEVICE_ADDRESS, and their memory DEVICE_ADDRESS (spec 2026-12-02 §4.2).
    pub(crate) fn device_address(&self) -> Result<u64> {
        if let Some(a) = self.address.get() {
            return Ok(*a);
        }
        let buffer = self.buffer().ok_or_else(|| Error::Value("expected a vulkan Buffer".into()))?;
        let a = unsafe { self.logical.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if a == 0 {
            return Err(Error::Value("the buffer has no device address".into()));
        }
        Ok(*self.address.get_or_init(|| a))
    }
```

- [ ] **Step 5: Recording**

In `crates/compushady/src/backend/vulkan/compute.rs`, after `record_dispatch_rays`:

```rust
    /// `vkCmdTraceRaysIndirectKHR` over the pipeline's shader binding table, reading width,
    /// height and depth at `args`' device address plus `offset` (a multiple of 4, as Vulkan needs).
    pub(crate) fn record_dispatch_rays_indirect(&self, d: &ash::Device, cmd: vk::CommandBuffer, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()> {
        let sbt = self.sbt.as_ref().ok_or_else(|| Error::Value("not a ray tracing pipeline".into()))?;
        let rt = self.logical.rt_pipeline.as_ref().ok_or_else(|| Error::Unsupported("ray tracing pipelines on this vulkan device".into()))?;
        let r = args.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("indirect arguments must be in a vulkan Buffer".into()))?;
        let address = r.device_address()? + offset;
        self.record_into(d, cmd, push, |_, cmd| unsafe { rt.cmd_trace_rays_indirect(cmd, &sbt.raygen, &sbt.miss, &sbt.hit, &sbt.callable, address) });
        Ok(())
    }
```

In `crates/compushady/src/backend/vulkan/command_list.rs`, Task 2's arm becomes:

```rust
            Op::DispatchRaysIndirect { pipeline: p, bindings, args, offset, push } => {
                let c = pipeline(p.as_ref() as &dyn Any)?;
                self.bind(c, cmd, bindings)?;
                c.record_dispatch_rays_indirect(d, cmd, args, offset, push)?;
            }
```

The barriers need nothing new: the core asks the default `rays_indirect_args_access` (`Indirect` at `INDIRECT`), which this backend maps to `INDIRECT_COMMAND_READ` at `DRAW_INDIRECT`, the stage where the Vulkan spec reads `VkTraceRaysIndirectCommandKHR`.

- [ ] **Step 6: Run the tests**

Windows Vulkan, GPU check first: `COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing rays_indirect -- --test-threads=1`
Expected: PASS (8 tests).

Then the validation run (W2's line, Vulkan only first): no `VUID`, no `SYNC-HAZARD`.

Then print what the drivers report (Q1), and paste the lines into the report:

```bash
vulkaninfo 2>/dev/null | grep -iE "rayTracingPipeline(TraceRaysIndirect)? *=" | sort -u
ssh roberto@192.168.173.111 'vulkaninfo 2>/dev/null | grep -iE "rayTracingPipeline(TraceRaysIndirect)? *=" | sort -u'
```

If `vulkaninfo` is missing on a machine, say so; the tests passing on that machine already show the feature is there (without it `raytracing_pipeline` is false and the tests skip: check the skip lines).

- [ ] **Step 7: Commit**

```bash
git commit -m "Run dispatch_rays_indirect on Vulkan" -- crates/compushady/src/backend/vulkan/mod.rs crates/compushady/src/backend/vulkan/resource.rs crates/compushady/src/backend/vulkan/compute.rs crates/compushady/src/backend/vulkan/command_list.rs crates/compushady/tests/command_list.rs crates/compushady/tests/raytracing.rs
```

- [ ] **Step 8: The negative barrier check on Vulkan (Q13, review I-2)**

On the committed tree, drop the argument buffer's use with a local patch that is never committed, run test 1 on Windows Vulkan without validation (GPU check first), and restore the file:

```bash
sed -i 's/^        self.resource_use(&mut uses, args, access, stages)?;$/        let _ = (access, stages); \/\/ negative check: no barrier for args/' crates/compushady/src/command_list.rs
git diff --stat                     # exactly crates/compushady/src/command_list.rs, 1 line
COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --no-fail-fast --test command_list rays_indirect_args_written_by_a_dispatch -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|left:|right:"
git checkout -- crates/compushady/src/command_list.rs
git diff --stat                     # empty
```

Expected: test 1 FAILS (the fetch reads the zeros, or partial coverage). Write the outcome and the assertion message into the report. If it passes, write "the barrier is untested on Vulkan by test 1" in the report and change nothing else. Run the same on Linux Vulkan only if the Windows run passed: apply the same `sed` in `/var/tmp/roberto-br/compushady-rays-indirect` after a fresh copy, run the test there, then undo it with a fresh copy of `HEAD`.

- [ ] **Step 9: The full gate**

W, W2, WASM, L, M. Expected: `command_list` +4 and `raytracing` +4 on every backend (passing, or skipping inside the test where not ready: D3D12, Metal, wgpu, Mac Vulkan); Windows and Linux Vulkan actually run them (check for the absence of `skipped: Vulkan` lines in a `--nocapture` run of one of them); `rays_indirect_across_a_segment_split` runs where descriptor heaps exist and skips with a note elsewhere; the validation lines are clean.

---

### Task 4: D3D12: the template, patch slots and `ExecuteIndirect`

Spec §4.1, §4.5 (labels, breadcrumbs), §5 (the D3D12 access), Q7–Q9.

**Files:**
- Modify: `crates/compushady/src/scratch.rs` (`PatchSlots`, `PATCH_CHUNK`, `PATCH_LABEL`, unit tests)
- Modify: `crates/compushady/src/backend/d3d12/compute.rs` (constants, `rays_desc`, `enum Pipeline`, `new_raytracing`, `dispatch_rays_desc`, `rays_template`, a unit test)
- Modify: `crates/compushady/src/backend/d3d12/mod.rs` (`struct Logical`, its literal, `dispatch_rays_signature`, `take_patch`, `give_back_patches`, `DeviceImpl::rays_indirect_args_access`)
- Modify: `crates/compushady/src/backend/d3d12/command_list.rs` (fields, `new`, `split`, `Drop`, `submit`, `patch_slot`, the arm)
- Test: `crates/compushady/tests/{command_list,raytracing}.rs` (`RAYS_INDIRECT_NOT_YET`)

**Interfaces:**
- Consumes: `Op::DispatchRaysIndirect` (Task 2); `Logical::indirect_signature`, `raytracing::buffer`, `set_name`, `transition`, `emit`, `begin_op`, `D3d12Compute::record_into`.
- Produces (crate, used by Task 5 too):
  - `pub(crate) const PATCH_CHUNK: u64 = 64 << 10;`, `pub(crate) const PATCH_LABEL: &str = "compushady dispatch_rays_indirect patch";`
  - `pub(crate) struct PatchSlots<C>` with `new(slot: u64) -> Self`, `next(&mut self, take: impl FnOnce(u64) -> Result<C>) -> Result<(usize, &C, u64)>` (chunk index, chunk, byte offset), `into_chunks(self) -> Vec<(u64, C)>`.
- Produces (D3D12): `RAYS_DESC_BYTES = 104`, `RAYS_TABLES_BYTES = 88`; `D3d12Compute::rays_template(&self) -> Result<(ID3D12Resource, u64)>`; `Logical::{dispatch_rays_signature, take_patch, give_back_patches}`.

- [ ] **Step 1: `PatchSlots`, test first**

Append to `mod tests` in `crates/compushady/src/scratch.rs`:

```rust
    #[test]
    fn patch_slots_fill_a_chunk_then_take_another() {
        let mut slots: PatchSlots<u32> = PatchSlots::new(104);
        let mut taken = 0;
        let per_chunk = PATCH_CHUNK / 104;
        for n in 0..per_chunk {
            let (i, &c, offset) = slots.next(|size| {
                assert_eq!(size, PATCH_CHUNK);
                taken += 1;
                Ok(taken)
            }).unwrap();
            assert_eq!((i, c, offset), (0, 1, n * 104));
        }
        let (i, &c, offset) = slots.next(|_| Ok(7)).unwrap();
        assert_eq!((i, c, offset), (1, 7, 0));
        assert_eq!(slots.into_chunks(), vec![(PATCH_CHUNK, 1), (PATCH_CHUNK, 7)]);
    }

    #[test]
    fn a_failed_patch_chunk_leaves_the_slots_unchanged() {
        let mut slots: PatchSlots<u32> = PatchSlots::new(256);
        assert!(slots.next(|_| Err(Error::Backend("no memory".into()))).is_err());
        let (i, &c, offset) = slots.next(|_| Ok(3)).unwrap();
        assert_eq!((i, c, offset), (0, 3, 0));
    }
```

Run: `cargo test -j 8 -p compushady --lib patch`
Expected: compile error: `PatchSlots` doesn't exist.

Add to `crates/compushady/src/scratch.rs`, before `#[cfg(test)]`:

```rust
// Only the D3D12 and Metal backends use patch slots (review M-1): no dead-code warnings on
// Linux. The same pattern as `backend/mod.rs`.
/// The chunk size of dispatch_rays_indirect's patch slots (spec 2026-12-02 §4.1, §4.3).
#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
pub(crate) const PATCH_CHUNK: u64 = 64 << 10;
/// The label of patch chunks, in captures and device-lost reports (spec 2026-12-02 §4.5).
#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
pub(crate) const PATCH_LABEL: &str = "compushady dispatch_rays_indirect patch";

/// A list's patch slots: `slot`-byte slots cut in order from chunks of `PATCH_CHUNK` bytes, a
/// new chunk when the last one is full. The chunks go back to the device's pool with the list.
#[cfg_attr(not(any(all(feature = "d3d12", windows), all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
pub(crate) struct PatchSlots<C> {
    slot: u64,
    chunks: Vec<(u64, C)>,
    /// Bytes used in the last chunk (`PATCH_CHUNK` before the first: full).
    used: u64,
}

impl<C> PatchSlots<C> {
    pub(crate) fn new(slot: u64) -> Self {
        Self { slot, chunks: Vec::new(), used: PATCH_CHUNK }
    }

    /// The next slot: its chunk's index, the chunk and the byte offset. `take(size)` obtains a
    /// chunk; when it fails nothing changes.
    pub(crate) fn next(&mut self, take: impl FnOnce(u64) -> Result<C>) -> Result<(usize, &C, u64)> {
        if self.used + self.slot > PATCH_CHUNK {
            let chunk = take(PATCH_CHUNK)?;
            self.chunks.push((PATCH_CHUNK, chunk));
            self.used = 0;
        }
        let offset = self.used;
        self.used += self.slot;
        let i = self.chunks.len() - 1;
        Ok((i, &self.chunks[i].1, offset))
    }

    pub(crate) fn into_chunks(self) -> Vec<(u64, C)> {
        self.chunks
    }
}
```

Run: `cargo test -j 8 -p compushady --lib patch`
Expected: PASS (2 tests).

- [ ] **Step 2: The template**

In `crates/compushady/src/backend/d3d12/compute.rs`, after `const TABLE_ALIGNMENT`:

```rust
/// `D3D12_DISPATCH_RAYS_DESC`: its size, the bytes of its four table ranges (width, height and
/// depth follow), and the region of the shader-table resource holding a template of it.
pub(crate) const RAYS_DESC_BYTES: u64 = 104;
pub(crate) const RAYS_TABLES_BYTES: u64 = 88;
const RAYS_TEMPLATE_BYTES: u64 = 128;
const _: () = assert!(std::mem::size_of::<D3D12_DISPATCH_RAYS_DESC>() as u64 == RAYS_DESC_BYTES);
const _: () = assert!(std::mem::offset_of!(D3D12_DISPATCH_RAYS_DESC, Width) as u64 == RAYS_TABLES_BYTES);

/// The `DispatchRays` arguments of a shader table at GPU address `base` (ray generation record at
/// 0, then the `(offset, size)` of the miss, hit group and callable tables) for a `size` grid.
fn rays_desc(base: u64, miss: (u64, u64), hit: (u64, u64), callable: (u64, u64), [x, y, z]: [u32; 3]) -> D3D12_DISPATCH_RAYS_DESC {
    let range = |(offset, size): (u64, u64)| D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
        StartAddress: if size > 0 { base + offset } else { 0 },
        SizeInBytes: size,
        StrideInBytes: RECORD,
    };
    D3D12_DISPATCH_RAYS_DESC {
        RayGenerationShaderRecord: D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: base, SizeInBytes: RECORD },
        MissShaderTable: range(miss),
        HitGroupTable: range(hit),
        CallableShaderTable: range(callable),
        Width: x,
        Height: y,
        Depth: z,
    }
}
```

`enum Pipeline`'s `RayTracing` variant gains `template: u64` (its doc comment: "..., and at `template` a `D3D12_DISPATCH_RAYS_DESC` of these tables with sizes 0 (dispatch_rays_indirect)").

In `new_raytracing`, replace the lines from `let table = super::raytracing::buffer(` to the `Ok(Pipeline::RayTracing { .. })` with:

```rust
            // After the tables, the dispatch_rays_indirect template (spec 2026-12-02 §4.1): fixed
            // for the table's lifetime, so each indirect dispatch copies its first 88 bytes.
            let template = (callable_offset + callable_size).next_multiple_of(TABLE_ALIGNMENT);
            let table = super::raytracing::buffer(&table_logical, template + RAYS_TEMPLATE_BYTES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let desc = rays_desc(unsafe { table.GetGPUVirtualAddress() }, (miss_offset, miss_size), (hit_offset, hit_size), (callable_offset, callable_size), [0, 0, 0]);
            unsafe {
                let mut mapped = std::ptr::null_mut();
                table.Map(0, None, Some(&mut mapped)).map_err(hr("Unable to map the shader table"))?;
                for (offset, id) in records {
                    std::ptr::copy_nonoverlapping(id, (mapped as *mut u8).add(offset as usize), RECORD as usize);
                }
                std::ptr::copy_nonoverlapping(&desc as *const D3D12_DISPATCH_RAYS_DESC as *const u8, (mapped as *mut u8).add(template as usize), RAYS_DESC_BYTES as usize);
                table.Unmap(0, None);
            }
            Ok(Pipeline::RayTracing { state, table, miss: (miss_offset, miss_size), hit: (hit_offset, hit_size), callable: (callable_offset, callable_size), template })
```

`dispatch_rays_desc` becomes:

```rust
    /// The `DispatchRays` arguments of a ray tracing pipeline for an `size` grid.
    pub(crate) fn dispatch_rays_desc(&self, size: [u32; 3]) -> Result<D3D12_DISPATCH_RAYS_DESC> {
        let Pipeline::RayTracing { table, miss, hit, callable, .. } = &self.pipeline else {
            return Err(Error::Value("dispatch_rays needs a RayTracer".into()));
        };
        Ok(rays_desc(unsafe { table.GetGPUVirtualAddress() }, *miss, *hit, *callable, size))
    }

    /// The shader table and the offset of its `D3D12_DISPATCH_RAYS_DESC` template.
    pub(crate) fn rays_template(&self) -> Result<(ID3D12Resource, u64)> {
        let Pipeline::RayTracing { table, template, .. } = &self.pipeline else {
            return Err(Error::Value("dispatch_rays_indirect needs a RayTracer".into()));
        };
        Ok((table.clone(), *template))
    }
```

Any other `Pipeline::RayTracing { .. }` pattern in the file that lists every field gets `template` (or `..`); the compiler names them.

Add a unit test at the end of `compute.rs` (it compiles on Windows only, with the backend):

```rust
#[cfg(test)]
mod rays_desc_tests {
    use super::*;

    #[test]
    fn empty_tables_have_no_address_and_the_size_follows_the_tables() {
        let d = rays_desc(0x10000, (64, 32), (128, 0), (192, 64), [13, 7, 2]);
        assert_eq!(d.RayGenerationShaderRecord.StartAddress, 0x10000);
        assert_eq!((d.MissShaderTable.StartAddress, d.MissShaderTable.SizeInBytes), (0x10000 + 64, 32));
        assert_eq!((d.HitGroupTable.StartAddress, d.HitGroupTable.SizeInBytes), (0, 0));
        assert_eq!(d.CallableShaderTable.StartAddress, 0x10000 + 192);
        let bytes = unsafe { std::slice::from_raw_parts(&d as *const D3D12_DISPATCH_RAYS_DESC as *const u8, RAYS_DESC_BYTES as usize) };
        assert_eq!(&bytes[RAYS_TABLES_BYTES as usize..][..12], [13u32, 7, 2].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().as_slice());
    }
}
```

- [ ] **Step 3: Signature, pool and access in `Logical`**

In `crates/compushady/src/backend/d3d12/mod.rs`, `struct Logical`, after `scratch_pool`:

```rust
    /// Free dispatch_rays_indirect patch chunks, with the fence value of their last list.
    pub(crate) patch_pool: Mutex<crate::scratch::Pool<ID3D12Resource, u64>>,
```

and `patch_pool: Mutex::new(crate::scratch::Pool::new()),` in its literal next to `scratch_pool`. In `impl Logical`, after `dispatch_mesh_signature`:

```rust
    /// The command signature of indirect ray dispatches: one DISPATCH_RAYS argument, 104 bytes
    /// (created once, kept with the others; it changes no root arguments).
    pub(crate) fn dispatch_rays_signature(&self) -> Result<ID3D12CommandSignature> {
        self.indirect_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, compute::RAYS_DESC_BYTES as u32)
    }
```

(use the path the file already uses for the `compute` module, e.g. `super::d3d12::compute` or `compute::`; `mod.rs` declares it). After `give_back_scratch`:

```rust
    /// A patch chunk of `size` bytes: a free one whose list is done, else a new Default buffer in
    /// COMMON, labelled for captures and DRED.
    pub(crate) fn take_patch(&self, size: u64) -> Result<ID3D12Resource> {
        let pooled = self.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, |&v| self.value_done(v));
        if let Some(c) = pooled {
            return Ok(c);
        }
        let chunk = raytracing::buffer(self, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)?;
        set_name(&chunk, crate::scratch::PATCH_LABEL);
        Ok(chunk)
    }

    /// A list's patch chunks, free once fence value `value` is reached (0: never submitted).
    pub(crate) fn give_back_patches(&self, chunks: Vec<(u64, ID3D12Resource)>, value: u64) {
        drop(self.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, value, |&v| self.value_done(v)));
    }
```

In `impl DeviceImpl for D3d12Device`, next to `fn draw_indirect_count` (or any other default override):

```rust
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages) {
        // Copied into the list's patch slot (spec 2026-12-02 §4.1, §5).
        (crate::tracker::Access::CopySrc, crate::tracker::Stages::TRANSFER)
    }
```

- [ ] **Step 4: Slots, copies, transitions and `ExecuteIndirect`**

In `crates/compushady/src/backend/d3d12/command_list.rs`:

1. `use crate::scratch::{ListScratch, PatchSlots};` and `use super::compute::{RAYS_DESC_BYTES, RAYS_TABLES_BYTES};` (merge with the existing `use super::compute::{...}` line).
2. `struct D3d12CommandList`, after `accel_scratch`:

```rust
    /// dispatch_rays_indirect's patch slots (spec 2026-12-02 §4.1).
    patches: PatchSlots<ID3D12Resource>,
    /// Per patch chunk: the current segment left it in INDIRECT_ARGUMENT (else it is in COMMON,
    /// promoted to COPY_DEST by the next copy: every segment starts with it decayed, Q7).
    patch_indirect: Vec<bool>,
```

and in `new`: `patches: PatchSlots::new(RAYS_DESC_BYTES), patch_indirect: Vec::new(),`.
3. `split()`, after `self.content = false;`:

```rust
        // Buffers decay to COMMON between segments: so do the patch chunks.
        self.patch_indirect.iter_mut().for_each(|s| *s = false);
```

4. `impl Drop`, after the scratch give-back:

```rust
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(RAYS_DESC_BYTES)).into_chunks();
        self.logical.give_back_patches(patches, 0);
```

5. `submit`, next to the scratch hand-back: take the chunks with the scratch (`let patches = std::mem::replace(&mut self.patches, PatchSlots::new(RAYS_DESC_BYTES)).into_chunks();` right after `let chunks = ...`), give them back with `executed` in the `Err` branch (`self.logical.give_back_patches(patches, executed);` before `return Err(e);`) and with `value` after `self.logical.give_back_scratch(chunks, value);`.
6. A helper in `impl D3d12CommandList`, after `scratch_region`:

```rust
    /// The next patch slot: its chunk's index, the chunk and the byte offset.
    fn patch_slot(&mut self) -> Result<(usize, ID3D12Resource, u64)> {
        let logical = self.logical.clone();
        let (i, chunk, offset) = self.patches.next(|n| logical.take_patch(n))?;
        let chunk = chunk.clone();
        if self.patch_indirect.len() <= i {
            self.patch_indirect.resize(i + 1, false);
        }
        Ok((i, chunk, offset))
    }
```

7. Task 2's arm in `record` becomes:

```rust
            Op::DispatchRaysIndirect { pipeline: p, bindings, args, offset, push } => {
                let (v, u, list) = self.begin_op(p.as_ref() as &dyn Any, bindings)?;
                untracked = u;
                let c = compute(p.as_ref() as &dyn Any)?;
                let (table, template) = c.rays_template()?;
                let args = buffer(args)?;
                let signature = logical.dispatch_rays_signature()?;
                let (i, chunk, slot) = self.patch_slot()?;
                // The template's tables and the user's 12 bytes into the slot, then the slot
                // becomes indirect arguments (spec 2026-12-02 §4.1). The user's buffer is already
                // in COPY_SOURCE (or an Upload buffer): the tracker's barrier came before.
                if self.patch_indirect[i] {
                    self.emit(&list, &[transition(&chunk, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                unsafe {
                    list.CopyBufferRegion(&chunk, slot, &table, template, RAYS_TABLES_BYTES);
                    list.CopyBufferRegion(&chunk, slot + RAYS_TABLES_BYTES, &args, offset, crate::DISPATCH_RAYS_ARGS_SIZE as u64);
                }
                self.emit(&list, &[transition(&chunk, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);
                self.patch_indirect[i] = true;
                c.record_into(&list, &v, &mut self.bound, push, false, |l| unsafe { l.ExecuteIndirect(&signature, 1, &chunk, slot, None, 0) })?;
            }
```

`begin_op` runs first: if it splits (a heap pipeline), the flags are already reset when the slot is taken.

- [ ] **Step 5: Let the tests run on D3D12**

In both `crates/compushady/tests/command_list.rs` and `crates/compushady/tests/raytracing.rs`:

```rust
const RAYS_INDIRECT_NOT_YET: &[BackendKind] = &[BackendKind::Metal];
```

Run, GPU check first:

```bash
cargo test -j 8 -p compushady --lib
COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing rays_indirect -- --test-threads=1
COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing rays_indirect -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|D3D12 ERROR|D3D12 CORRUPTION"
```

Expected: `--lib` PASS (+3: two `patch` tests, `rays_desc_tests`); the 8 GPU tests PASS on D3D12; the validation run reports no `D3D12 ERROR` or `D3D12 CORRUPTION` (GPU-based validation checks the chunk's states as `ExecuteIndirect` reads it). A debug-layer error about the patch chunk's state is a bug in Step 4 (or in Q7's reasoning): fix it, don't filter it.

`rays_indirect_across_a_segment_split` is the run that checks Q7's reset (review I-1): confirm with `--nocapture` that it ran on D3D12 (no `skipped:` line for it) under the validation line above, and write that into the report. If D3D12 here has no descriptor heaps or can't compile SM 6.6 heap access, it skips: stop and report, since Q7 would then be untested.

- [ ] **Step 6: Commit**

```bash
git commit -m "Run dispatch_rays_indirect on D3D12" -- crates/compushady/src/scratch.rs crates/compushady/src/backend/d3d12/compute.rs crates/compushady/src/backend/d3d12/mod.rs crates/compushady/src/backend/d3d12/command_list.rs crates/compushady/tests/command_list.rs crates/compushady/tests/raytracing.rs
```

- [ ] **Step 7: The negative barrier check on D3D12 (Q13, review I-2)**

On the committed tree, drop the argument buffer's use with a local patch that is never committed, run test 1 on D3D12 twice (plain, then with the debug layer), and restore the file (GPU check first):

```bash
sed -i 's/^        self.resource_use(&mut uses, args, access, stages)?;$/        let _ = (access, stages); \/\/ negative check: no barrier for args/' crates/compushady/src/command_list.rs
git diff --stat                     # exactly crates/compushady/src/command_list.rs, 1 line
COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --no-fail-fast --test command_list rays_indirect_args_written_by_a_dispatch -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|left:|right:"
COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --no-fail-fast --test command_list rays_indirect_args_written_by_a_dispatch -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|D3D12 ERROR"
git checkout -- crates/compushady/src/command_list.rs
git diff --stat                     # empty
```

Expected: the debug run FAILS with a `D3D12 ERROR` about the argument buffer's state as a copy source; the plain run fails on coverage or passes. Write both outcomes into the report. If the debug run passes too, write "the barrier is untested on D3D12 by test 1" and change nothing else.

- [ ] **Step 8: The full gate**

W, W2, WASM, L, M. Linux and the Mac compile `scratch.rs` (+2 `--lib` there; no dead-code warnings there, M-1); the D3D12 code compiles on Windows only. Expected: D3D12 runs the 8 tests; nothing else changes.

---

### Task 5: Metal: the patch kernel and indirect threadgroups

Spec §4.3, §4.5 (labels, timestamps), §5 (the Metal access), §8 test 7, Q9, Q10. Metal compiles only on the Mac: write it here, then build and fix it on the Mac in this task.

**Files:**
- Modify: `crates/compushady/src/backend/metal/compute.rs` (`RayConstants`, `encode_into`, its three callers, `MetalRayTracer::encode_rays_indirect`)
- Modify: `crates/compushady/src/backend/metal/mod.rs` (`struct Gpu`, its literal, `rays_patch`, `rays_patch_source`, `take_patch`, `give_back_patches`, `rays_indirect_args_access`, a unit test)
- Modify: `crates/compushady/src/backend/metal/command_list.rs` (Q11: one field, its initializer, `Drop`, `submit`, the arm)
- Test: `crates/compushady/tests/{command_list,raytracing}.rs` (delete `RAYS_INDIRECT_NOT_YET` and its uses)

**Interfaces:**
- Consumes: `PatchSlots`, `PATCH_CHUNK`, `PATCH_LABEL` (Task 4); `crate::scratch::Pool`; `cb_done`; `MetalCompute::encode_into`; `MetalCommandList::compute_op`.
- Produces (Metal): `pub(crate) enum RayConstants<'a> { Inline([u32; 4]), Buffer(&'a ProtocolObject<dyn MTLBuffer>, usize) }`; `encode_into(.., constants: Option<RayConstants<'_>>, ..)`; `MetalRayTracer::encode_rays_indirect(&self, enc, residency, resources, args: &ProtocolObject<dyn MTLBuffer>, offset: u64, slot: &ProtocolObject<dyn MTLBuffer>, slot_offset: usize, push: &[u8]) -> Result<()>`; `Gpu::{rays_patch(&self, threads: [usize; 3]) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>>, take_patch, give_back_patches}`; `fn rays_patch_source(threads: [usize; 3]) -> String`.

- [ ] **Step 1: The patch kernel's source, test first**

Append to `crates/compushady/src/backend/metal/mod.rs` (it compiles on the Mac only):

```rust
#[cfg(test)]
mod rays_patch_tests {
    #[test]
    fn the_patch_kernel_divides_by_the_threadgroup_size() {
        let s = super::rays_patch_source([8, 8, 1]);
        assert!(s.contains("kernel void cs_rays_patch("), "{s}");
        assert!(s.contains("slot[4] = w / 8u + (w % 8u != 0u ? 1u : 0u);"), "{s}");
        assert!(s.contains("slot[5] = h / 8u + (h % 8u != 0u ? 1u : 0u);"), "{s}");
        assert!(s.contains("slot[6] = d / 1u + (d % 1u != 0u ? 1u : 0u);"), "{s}");
    }
}
```

Above it:

```rust
/// dispatch_rays_indirect's patch kernel (spec 2026-12-02 §4.3) for an emulated RayTracer of
/// `threads` per threadgroup: from the user's 3 x u32, the `b1023` constants (bytes 0..16 of the
/// slot) and the threadgroup counts, rounded up without overflow (bytes 16..28).
fn rays_patch_source([tx, ty, tz]: [usize; 3]) -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         kernel void cs_rays_patch(device const uint* args [[buffer(0)]], device uint* slot [[buffer(1)]]) {{\n\
         uint w = args[0], h = args[1], d = args[2];\n\
         slot[0] = w; slot[1] = h; slot[2] = d; slot[3] = 0;\n\
         slot[4] = w / {tx}u + (w % {tx}u != 0u ? 1u : 0u);\n\
         slot[5] = h / {ty}u + (h % {ty}u != 0u ? 1u : 0u);\n\
         slot[6] = d / {tz}u + (d % {tz}u != 0u ? 1u : 0u);\n\
         }}\n"
    )
}
```

The test fails before this function exists (compile error), and passes after. It runs in Step 6 on the Mac.

- [ ] **Step 2: `Gpu`: the pipeline cache, the pool and the access**

`struct Gpu`, after `scratch_pool`:

```rust
    /// Free dispatch_rays_indirect patch chunks, with the command buffer of their last list.
    pub patch_pool: Mutex<crate::scratch::Pool<raytracing::Buffer, Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>>,
    /// The patch kernel, by threadgroup size (Q10: one entry in practice).
    rays_patch: Mutex<HashMap<[usize; 3], Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
```

and in its literal, next to `scratch_pool`: `patch_pool: Mutex::new(crate::scratch::Pool::new()), rays_patch: Mutex::new(HashMap::new()),`. In `impl Gpu`, after `give_back_scratch`:

```rust
    /// A patch chunk of `size` bytes: a free one whose list is done, else a new tracked,
    /// shared-storage buffer, labelled for captures.
    pub(crate) fn take_patch(&self, size: u64) -> Result<raytracing::Buffer> {
        if let Some(c) = self.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, cb_done) {
            return Ok(c);
        }
        let b = self.device.newBufferWithLength_options(size as usize, MTLResourceOptions::StorageModeShared).ok_or_else(|| Error::Backend("unable to create a dispatch_rays_indirect patch buffer".into()))?;
        b.setLabel(Some(&objc2_foundation::NSString::from_str(crate::scratch::PATCH_LABEL)));
        Ok(b)
    }

    /// A list's patch chunks, free once its command buffer `cb` completes (`None`: never committed).
    pub(crate) fn give_back_patches(&self, chunks: Vec<(u64, raytracing::Buffer)>, cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) {
        drop(self.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, cb, cb_done));
    }

    /// The patch kernel for `threads` per threadgroup (compiled on first use).
    pub(crate) fn rays_patch(&self, threads: [usize; 3]) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let mut cache = self.rays_patch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = cache.get(&threads) {
            return Ok(p.clone());
        }
        let source = objc2_foundation::NSString::from_str(&rays_patch_source(threads));
        let library = self.device.newLibraryWithSource_options_error(&source, None).map_err(|e| Error::Backend(format!("dispatch_rays_indirect patch kernel: {}", e.localizedDescription())))?;
        let function = library.newFunctionWithName(&objc2_foundation::NSString::from_str("cs_rays_patch")).ok_or_else(|| Error::Backend("dispatch_rays_indirect patch kernel: no cs_rays_patch".into()))?;
        let pipeline = self.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| Error::Backend(format!("dispatch_rays_indirect patch kernel: {}", e.localizedDescription())))?;
        cache.insert(threads, pipeline.clone());
        Ok(pipeline)
    }
```

In `impl DeviceImpl for MetalDevice` (next to `resolves_at_submit`):

```rust
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages) {
        // The patch kernel reads the arguments as a shader (spec 2026-12-02 §4.3, §5).
        (crate::tracker::Access::ShaderRead, crate::tracker::Stages::COMPUTE)
    }
```

The objc2 method names (`newLibraryWithSource_options_error`, `newFunctionWithName`, `newComputePipelineStateWithFunction_error`, `setLabel`, `localizedDescription`) are the ones `compute.rs` and `command_list.rs` already call; follow them if the compiler disagrees.

- [ ] **Step 3: `RayConstants` and `encode_rays_indirect`**

In `crates/compushady/src/backend/metal/compute.rs`, above `impl MetalCompute`'s `encode_into`:

```rust
/// The emulated RayTracer's dispatch size (`cs_rt_dimensions`, `b1023`): 16 inline bytes, or 16
/// bytes of a buffer the GPU wrote (dispatch_rays_indirect's patch slot) at an offset.
pub(crate) enum RayConstants<'a> {
    Inline([u32; 4]),
    Buffer(&'a ProtocolObject<dyn MTLBuffer>, usize),
}
```

`encode_into`'s parameter `constants: Option<[u32; 4]>` becomes `constants: Option<RayConstants<'_>>`, and its use:

```rust
            if class == 1 {
                if let Some(c) = &constants {
                    match c {
                        RayConstants::Inline(v) => unsafe { enc.setBytes_length_atIndex(NonNull::new(v.as_ptr() as *mut _).unwrap(), 16, buffer_index) },
                        // `b` is `&&ProtocolObject<..>` here (matched through `&constants`): deref once (review M-2).
                        RayConstants::Buffer(b, offset) => unsafe { enc.setBuffer_offset_atIndex(Some(*b), *offset, buffer_index) },
                    }
                    buffer_index += 1;
                }
            }
```

`encode_rays` passes `Some(RayConstants::Inline([x, y, z, 0]))`; `encode_dispatch` and `encode_dispatch_indirect` keep `None`. No accessor for `MetalCompute::threads`: `MetalRayTracer` is in the same module and reads the field (review M-1).

In `impl MetalRayTracer`, after `encode_rays`:

```rust
    /// Encode rays whose size is read from `args` at `offset` (spec 2026-12-02 §4.3): the patch
    /// kernel writes the constants and the threadgroup counts into the 256-byte slot at
    /// `slot_offset`, then the emulated kernel runs with both from the slot. One encoder: compute
    /// encoders dispatch serially, and Metal tracks the slot (a tracked buffer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rays_indirect(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        residency: &mut Residency<'_>,
        resources: &MetalBindingVersion,
        args: &ProtocolObject<dyn MTLBuffer>,
        offset: u64,
        slot: &ProtocolObject<dyn MTLBuffer>,
        slot_offset: usize,
        push: &[u8],
    ) -> Result<()> {
        let t = self.compute.threads;
        let patch = self.compute.gpu.rays_patch([t.width, t.height, t.depth])?;
        enc.setComputePipelineState(&patch);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(args), offset as usize, 0);
            enc.setBuffer_offset_atIndex(Some(slot), slot_offset, 1);
        }
        let one = MTLSize { width: 1, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        self.compute.encode_into(enc, residency, resources, Some(RayConstants::Buffer(slot, slot_offset)), push, |enc| unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(slot, slot_offset + 16, t)
        })
    }
```

If the field is not called `gpu` in `MetalCompute`, use the one `HeapTable::new(&self.gpu, ...)` passes.

- [ ] **Step 4: The list**

In `crates/compushady/src/backend/metal/command_list.rs` (Q11: only these insertions):

1. `use crate::scratch::{ListScratch, PatchSlots};`
2. `struct MetalCommandList`, after `accel_scratch`:

```rust
    /// dispatch_rays_indirect's 256-byte patch slots (spec 2026-12-02 §4.3).
    patches: PatchSlots<Buffer>,
```

and `patches: PatchSlots::new(256),` next to `accel_scratch: ListScratch::new(...)` in the constructor.
3. `impl Drop`, after the scratch give-back:

```rust
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(256)).into_chunks();
        self.gpu.give_back_patches(patches, None);
```

4. `submit`, after `self.gpu.give_back_scratch(chunks, Some(self.cb.clone()));`:

```rust
        let patches = std::mem::replace(&mut self.patches, PatchSlots::new(256)).into_chunks();
        self.gpu.give_back_patches(patches, Some(self.cb.clone()));
```

5. Task 2's arm in `record_op` becomes:

```rust
            Op::DispatchRaysIndirect { pipeline: p, bindings, args, offset, push } => {
                let rt = (p.as_ref() as &dyn Any).downcast_ref::<MetalRayTracer>().ok_or_else(|| Error::Value("Expected a metal RayTracer".into()))?;
                let v = version(bindings)?;
                let args_buffer = resource(args)?.buffer.clone().ok_or_else(|| Error::Value("indirect arguments must be in a Buffer".into()))?;
                let gpu = self.gpu.clone();
                let (_, slot, slot_offset) = self.patches.next(|n| gpu.take_patch(n))?;
                let slot = slot.clone();
                // The patch kernel reads the arguments as a shader: an untracked (heap) buffer
                // written earlier in the encoder is ordered by the memory barrier the tracker's
                // barrier brings, so no split is needed (spec 2026-12-02 §4.3).
                let touches = rt.compute().is_bindless() || v.untracked().0 || is_untracked(args);
                self.compute_op(touches, |enc, residency| rt.encode_rays_indirect(enc, residency, v, &args_buffer, offset, &slot, slot_offset as usize, push))
            }
```

- [ ] **Step 5: Let the tests run on Metal**

In both test files, delete `RAYS_INDIRECT_NOT_YET` and the `|| RAYS_INDIRECT_NOT_YET.contains(&device.backend())` in `rays_indirect_ready`.

- [ ] **Step 6: Commit, then build and test on the Mac**

```bash
git commit -m "Run dispatch_rays_indirect on Metal" -- crates/compushady/src/backend/metal/compute.rs crates/compushady/src/backend/metal/mod.rs crates/compushady/src/backend/metal/command_list.rs crates/compushady/tests/command_list.rs crates/compushady/tests/raytracing.rs
```

Copy the sources to the Mac, then:

```bash
ssh roberta@192.168.173.5 '. ~/.cargo/env && cd ~/compushady-rays-indirect && export CARGO_INCREMENTAL=0 &&
  cargo test -j 8 -p compushady --lib rays_patch 2>&1 | grep -E "^test result|FAILED|panicked|error" ;
  MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --no-fail-fast --test command_list --test raytracing rays_indirect -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|skipped"'
```

Expected: `rays_patch_tests` PASS; the 8 GPU tests PASS on Metal, `rays_indirect_shares_the_compute_encoder` included (one encoder). Compile errors are fixed here, in follow-up commits by path (`git commit -m "Fix the Metal dispatch_rays_indirect build" -- <paths>`), then copied and rerun. If the encoder count is 2, find out what closed the encoder (a hazard path in `encoder_for`) and report it before changing anything: spec §4.3 says the patch adds no encoder.

- [ ] **Step 7: The negative barrier check on Metal (Q13, review I-2)**

On the Mac's copy of the committed tree, drop the argument buffer's use with the same one-line `sed` (never committed: it is applied to the remote tree only), run test 1, then restore the tree with a fresh copy of `HEAD`:

```bash
ssh roberta@192.168.173.5 '. ~/.cargo/env && cd ~/compushady-rays-indirect && export CARGO_INCREMENTAL=0 &&
  sed -i "" "s/^        self.resource_use(&mut uses, args, access, stages)?;\$/        let _ = (access, stages); \/\/ negative check: no barrier for args/" crates/compushady/src/command_list.rs &&
  grep -c "negative check: no barrier for args" crates/compushady/src/command_list.rs &&
  COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --no-fail-fast --test command_list rays_indirect_args_written_by_a_dispatch -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|left:|right:"'
```

Then copy the sources again (Global Constraints), which overwrites the patched file, and check `grep -c "negative check" ~/compushady-rays-indirect/crates/compushady/src/command_list.rs` prints `0`.

Expected: the `grep -c` before the run prints `1`. Metal tracks device-created buffers itself, so test 1 may still pass without the core's barrier: write the outcome into the report either way ("the core's barrier is untested on Metal by test 1" if it passes) and change nothing else.

- [ ] **Step 8: The full gate**

W, W2, WASM, L, M. Expected: every backend with ray tracing pipelines runs the 8 tests (Mac Vulkan skips: MoltenVK has none); Windows `--lib` is unchanged by this task (Metal code doesn't compile there), Mac `--lib` +1.

---

### Task 6: C API

Spec §7 (C) and §8 test 9 (C), Q12. `crates/compushady-capi/src/lib.rs` changes in step 6 too: insert next to the named anchors only (Q11).

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs` (after `compushady_raytracer_dispatch_rays_submit`; after `compushady_command_list_dispatch_rays`; `mod tests`)

**Interfaces:**
- Consumes: `cs::RayTracer::{dispatch_rays_indirect, dispatch_rays_indirect_submit}`, `cs::CommandList::dispatch_rays_indirect` (Task 2); `guard`, `obj`, `out`, `bytes_arg`, `with_list`, `.check()`.
- Produces (C ABI):
  - `int32_t compushady_raytracer_dispatch_rays_indirect(const CompushadyRayTracer*, const CompushadyResource* args, uint64_t offset, const uint8_t* push, size_t push_len)`;
  - `int32_t compushady_raytracer_dispatch_rays_indirect_submit(const CompushadyRayTracer*, const CompushadyResource* args, uint64_t offset, const uint8_t* push, size_t push_len, CompushadyFence** fence)`;
  - `int32_t compushady_command_list_dispatch_rays_indirect(CompushadyCommandList*, const CompushadyRayTracer*, const CompushadyResource* args, uint64_t offset, const uint8_t* push, size_t push_len)`.

- [ ] **Step 1: Write the failing test**

Append to `mod tests` in `crates/compushady-capi/src/lib.rs`:

```rust
    const COVER_LIBRARY: &str = r#"
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"#;

    /// Spec 2026-12-02 §8 test 9: the C list call and the C one-shot submit launch exactly the
    /// (13, 7, 2) rays at offset 16; a refusal is COMPUSHADY_ERROR_VALUE. The objects are made in
    /// Rust and wrapped in their C handles (Q12).
    #[test]
    fn dispatch_rays_indirect_from_c() {
        if !cs::shaders::dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
        for backend in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)) {
            let Ok(device) = cs::Device::best(backend) else { continue };
            if !device.capabilities().raytracing_pipeline {
                println!("skipped: {} has no ray tracing pipelines", backend.name());
                continue;
            }
            let words = |values: &[u32]| -> cs::Buffer {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let staging = device.create_buffer(cs::BufferDesc { size: bytes.len() as u64, heap_type: cs::HeapType::Upload, ..Default::default() }).unwrap();
                staging.upload(&bytes, 0).unwrap();
                let b = device.create_buffer(cs::BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
                staging.copy_to(&b, &cs::CopyRegion::default()).unwrap();
                b
            };
            let read = |b: &cs::Buffer| -> Vec<u32> {
                let rb = device.create_buffer(cs::BufferDesc { size: b.size(), heap_type: cs::HeapType::Readback, ..Default::default() }).unwrap();
                b.copy_to(&rb, &cs::CopyRegion::default()).unwrap();
                rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
            };
            let want: Vec<u32> = (0..256).map(|i| if i < 182 { i + 1 } else { u32::MAX }).collect();
            let args = CompushadyResource(words(&[0, 0, 0, 0, 13, 7, 2, 0]));
            let dev = CompushadyDevice(device.clone());
            for submit in [false, true] {
                let (cover, dims) = (words(&[u32::MAX; 256]), words(&[u32::MAX; 4]));
                let library = cs::shaders::hlsl(COVER_LIBRARY, "", "lib_6_3");
                let rt = CompushadyRayTracer(device.create_raytracer(&library, cs::RayTracerDesc { raygen: "raygen", uav: &[&cover, &dims], ..Default::default() }).unwrap());
                let mut fence = ptr::null_mut();
                if submit {
                    assert_eq!(unsafe { compushady_raytracer_dispatch_rays_indirect_submit(&rt, &args, 16, ptr::null(), 0, &mut fence) }, COMPUSHADY_OK);
                } else {
                    assert_eq!(unsafe { compushady_raytracer_dispatch_rays_indirect(&rt, &args, 2, ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE);
                    let mut list = ptr::null_mut();
                    assert_eq!(unsafe { compushady_device_create_command_list(&dev, &mut list) }, COMPUSHADY_OK);
                    assert_eq!(unsafe { compushady_command_list_dispatch_rays_indirect(list, &rt, &args, 16, ptr::null(), 0) }, COMPUSHADY_OK);
                    assert_eq!(unsafe { compushady_device_submit(&dev, list, &mut fence) }, COMPUSHADY_OK);
                    unsafe { compushady_command_list_free(list) };
                }
                assert_eq!(unsafe { compushady_fence_wait(fence) }, COMPUSHADY_OK);
                unsafe { compushady_fence_free(fence) };
                assert_eq!(read(&cover), want, "{}: submit {submit}", backend.name());
                assert_eq!(read(&dims), vec![13, 7, 2, u32::MAX], "{}: submit {submit}", backend.name());
            }
        }
    }
```

If a name differs (`COMPUSHADY_ERROR_VALUE`, `compushady_fence_free`, the wrapper structs' fields), use what the file has.

- [ ] **Step 2: Run it to see it fail**

Run (W environment): `COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady-capi --no-fail-fast dispatch_rays_indirect_from_c -- --test-threads=1`
Expected: compile errors: the three functions don't exist.

- [ ] **Step 3: The functions**

After `compushady_raytracer_dispatch_rays_submit`:

```rust
/// Like `compushady_raytracer_dispatch_rays`, with width, height and depth (3 x u32,
/// `DISPATCH_RAYS_ARGS_SIZE` bytes) read from `args` at `offset` (a multiple of 4; a Default or
/// Upload buffer, not sparse) when the GPU runs it; waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_dispatch_rays_indirect(raytracer: *const CompushadyRayTracer, args: *const CompushadyResource, offset: u64, push: *const u8, push_len: usize) -> i32 {
    guard(|| {
        let (r, a) = unsafe { (obj(raytracer)?, obj(args)?) };
        r.0.dispatch_rays_indirect(&a.0, offset, unsafe { bytes_arg(push, push_len) }).check()
    })
}

/// Queue `compushady_raytracer_dispatch_rays_indirect` without waiting; `fence` receives its completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_dispatch_rays_indirect_submit(
    raytracer: *const CompushadyRayTracer,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let (r, a) = unsafe { (obj(raytracer)?, obj(args)?) };
        let f = r.0.dispatch_rays_indirect_submit(&a.0, offset, unsafe { bytes_arg(push, push_len) }).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}
```

After `compushady_command_list_dispatch_rays`:

```rust
/// Record rays whose width, height and depth (3 x u32) are read from `args` at `offset`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch_rays_indirect(
    list: *mut CompushadyCommandList,
    raytracer: *const CompushadyRayTracer,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let (r, a) = unsafe { (obj(raytracer)?, obj(args)?) };
        unsafe { with_list(list, |l| l.dispatch_rays_indirect(&r.0, &a.0, offset, bytes_arg(push, push_len)).check()) }
    })
}
```

- [ ] **Step 4: Run the test**

Run one backend per process (review M-4; GPU check first): `for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady-capi --no-fail-fast -- --test-threads=1; done`
Expected: PASS, capi count +1.

- [ ] **Step 5: Commit**

```bash
git commit -m "Add dispatch_rays_indirect to the C API" -- crates/compushady-capi/src/lib.rs
```

- [ ] **Step 6: The full gate**

W (its capi line runs one backend per process, review M-4), L, M; W2 and WASM may be skipped (no core or wasm code changed): say so. Expected: capi +1 everywhere (skips inside the test on wgpu and Mac Vulkan).

---

### Task 7: Python

Spec §7 (Python) and §8 test 9 (Python mirrors tests 1, 4 and 6). `python/compushady/{__init__,_native}.py` change in step 6 too: insert next to the named anchors only (Q11).

**Files:**
- Modify: `python/compushady/_native.py` (`_sig` lines after `compushady_raytracer_dispatch_rays_submit` and `compushady_command_list_dispatch_rays`; `class RayTracer`; `class CommandList`)
- Modify: `python/compushady/__init__.py` (`DISPATCH_RAYS_ARGS_SIZE` after `DRAW_INDEXED_INDIRECT_ARGS_SIZE`; `class RayTracer` after `dispatch_rays_async`; `class CommandList` after `dispatch_rays`)
- Test: `test/test_command_list.py`, `test/test_raytracing.py`

**Interfaces:**
- Consumes: the three C functions (Task 6).
- Produces (Python): `compushady.DISPATCH_RAYS_ARGS_SIZE = 12`; `RayTracer.dispatch_rays_indirect(indirect_buffer, offset=0, push=None)`, `RayTracer.dispatch_rays_indirect_submit(...) -> Fence`, `async RayTracer.dispatch_rays_indirect_async(...)`; `CommandList.dispatch_rays_indirect(raytracer, indirect_buffer, offset=0, push=None)`.

- [ ] **Step 1: Write the failing tests**

`test/test_command_list.py`: extend the import line to `from compushady import Buffer, Compute, CommandList, HEAP_UPLOAD, HEAP_READBACK, Rasterizer, RayTracer, SHADER_TARGET_TYPE_LIB, Texture2D`, and append:

```python
COVER_LIBRARY = """
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"""


def args_writer(index, x, y, z):
    # Slow on purpose, as tests/command_list.rs's args_writer (plan Q13): a dependent chain of
    # 1 << 18 multiply-adds, and stored values that depend on it.
    return (
        "RWStructuredBuffer<uint> args : register(u0);\n"
        "[numthreads(1, 1, 1)]\n"
        "void main()\n"
        "{\n"
        "uint v = args[%d];\n"
        "for (uint i = 0; i < (1u << 18); i++)\n"
        "v = v * 1664525u + 1013904223u;\n"
        "uint k = v == 0x9e3779b9u ? 0x80000000u : 0u;\n"
        "args[%d] = %du ^ k; args[%d] = %du ^ k; args[%d] = %du ^ k;\n"
        "}\n" % (index, index, x, index + 1, y, index + 2, z)
    )


class CommandListRaysIndirectTests(unittest.TestCase):
    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing pipelines need the d3d12, vulkan or metal backend")

    def test_args_written_by_a_dispatch(self):
        args = gpu_u32([0] * 8)
        writer = Compute(hlsl.compile(args_writer(4, 13, 7, 2)), uav=[args])
        cover = gpu_u32([0xFFFFFFFF] * 256)
        dims = gpu_u32([0xFFFFFFFF] * 4)
        try:
            raytracer = RayTracer(hlsl.compile(COVER_LIBRARY, target_type=SHADER_TARGET_TYPE_LIB), uav=[cover, dims], raygen="raygen")
        except NotImplementedError as e:
            self.skipTest(str(e))
        cl = CommandList()
        cl.dispatch(writer, 1, 1, 1)
        cl.dispatch_rays_indirect(raytracer, args, 16)
        cl.submit().wait()
        self.assertEqual(read_u32(cover), [i + 1 if i < 182 else 0xFFFFFFFF for i in range(256)])
        self.assertEqual(read_u32(dims), [13, 7, 2, 0xFFFFFFFF])
```

`test/test_raytracing.py`: add `import asyncio`, `CommandList` and `Texture2D` to the `from compushady import (...)` list, `from compushady.formats import R8G8B8A8_UNORM`, the same `COVER_LIBRARY` string, and:

```python
def words(values, heap=None):
    data = struct.pack("<%dI" % len(values), *values)
    if heap == HEAP_UPLOAD:
        buffer = Buffer(len(data), HEAP_UPLOAD)
        buffer.upload(data)
        return buffer
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=4)
    staging.copy_to(buffer)
    return buffer


def read_words(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<%dI" % (buffer.size // 4), readback.readback()))


def cover_of(count, length):
    return [i + 1 if i < count else 0xFFFFFFFF for i in range(length)]
```

and in `class RayTracingTests`:

```python
    def _cover(self, cover, dims):
        try:
            return RayTracer(hlsl.compile(COVER_LIBRARY, target_type=SHADER_TARGET_TYPE_LIB), uav=[cover, dims], raygen="raygen")
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_rays_indirect_zero_sizes(self):
        args = words([0, 5, 1, 5, 0, 1, 5, 5, 0], HEAP_UPLOAD)
        cover, dims = words([0xFFFFFFFF] * 64), words([0xFFFFFFFF] * 4)
        cover2, dims2 = words([0xFFFFFFFF] * 64), words([0xFFFFFFFF] * 4)
        raytracer = self._cover(cover, dims)
        cl = CommandList()
        for offset in (0, 12, 24):
            cl.dispatch_rays_indirect(raytracer, args, offset)
        raytracer.bind_uav(0, cover2)
        raytracer.bind_uav(1, dims2)
        cl.dispatch_rays(raytracer, 2, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_words(cover), [0xFFFFFFFF] * 64)
        self.assertEqual(read_words(dims), [0xFFFFFFFF] * 4)
        self.assertEqual(read_words(cover2), cover_of(2, 64))
        self.assertEqual(read_words(dims2), [2, 1, 1, 0xFFFFFFFF])

    def test_rays_indirect_refusals(self):
        args = words([2, 1, 1, 0, 0, 0, 0, 0])
        cover, dims = words([0xFFFFFFFF] * 64), words([0xFFFFFFFF] * 4)
        raytracer = self._cover(cover, dims)
        cl = CommandList()
        for what, call in (
            ("unaligned", lambda: cl.dispatch_rays_indirect(raytracer, args, 2)),
            ("too small", lambda: cl.dispatch_rays_indirect(raytracer, args, 24)),
            ("overflow", lambda: cl.dispatch_rays_indirect(raytracer, args, 2**64 - 4)),
            ("readback", lambda: cl.dispatch_rays_indirect(raytracer, Buffer(32, HEAP_READBACK), 0)),
            ("texture", lambda: cl.dispatch_rays_indirect(raytracer, Texture2D(16, 16, R8G8B8A8_UNORM), 0)),
            ("push", lambda: cl.dispatch_rays_indirect(raytracer, args, 0, b"\0\0\0\0")),
        ):
            with self.assertRaises(ValueError, msg=what):
                call()
        # Inside a render pass (review M-7); sparse and other-device arguments are left to the
        # Rust tests (an erratum, Task 8).
        target = Texture2D(16, 16, R8G8B8A8_UNORM)
        cl.begin_render([(target, (0.0, 0.0, 0.0, 1.0))])
        with self.assertRaises(ValueError, msg="in a pass"):
            cl.dispatch_rays_indirect(raytracer, args, 0)
        cl.end_render()
        cl.dispatch_rays_indirect(raytracer, args, 0)
        cl.submit().wait()
        self.assertEqual(read_words(cover), cover_of(2, 64))
        self.assertEqual(read_words(dims), [2, 1, 1, 0xFFFFFFFF])

    def test_rays_indirect_one_shot_forms(self):
        self.assertEqual(compushady.DISPATCH_RAYS_ARGS_SIZE, 12)
        args = words([0, 0, 0, 0, 13, 7, 2, 0])
        for form in ("wait", "submit", "async"):
            cover, dims = words([0xFFFFFFFF] * 256), words([0xFFFFFFFF] * 4)
            raytracer = self._cover(cover, dims)
            if form == "wait":
                raytracer.dispatch_rays_indirect(args, 16)
            elif form == "submit":
                raytracer.dispatch_rays_indirect_submit(args, 16).wait()
            else:
                asyncio.run(raytracer.dispatch_rays_indirect_async(args, 16))
            self.assertEqual(read_words(cover), cover_of(182, 256), form)
            self.assertEqual(read_words(dims), [13, 7, 2, 0xFFFFFFFF], form)
```

Run (W environment, Python lines, after a release capi build): `cd test && COMPUSHADY_BACKEND=vulkan PYTHONPATH=../python python -m unittest test_command_list test_raytracing 2>&1 | tail -5`
Expected: errors: `AttributeError: 'CommandList' object has no attribute 'dispatch_rays_indirect'` and the like.

- [ ] **Step 2: `_native.py`**

After the `_sig("compushady_raytracer_dispatch_rays_submit", ...)` line:

```python
_sig("compushady_raytracer_dispatch_rays_indirect", [_vp, _vp, _u64, _vp, _usize])
_sig("compushady_raytracer_dispatch_rays_indirect_submit", [_vp, _vp, _u64, _vp, _usize, _out])
```

After the `_sig("compushady_command_list_dispatch_rays", ...)` line:

```python
_sig("compushady_command_list_dispatch_rays_indirect", [_vp, _vp, _vp, _u64, _vp, _usize])
```

In `class RayTracer(_Handle)`, after `dispatch_rays_submit`:

```python
    def dispatch_rays_indirect(self, indirect_buffer, offset=0, push=None):
        ptr, length, keep = _readable(push if push is not None else b"")
        _check(_lib.compushady_raytracer_dispatch_rays_indirect(self, indirect_buffer, offset, ptr, length))

    def dispatch_rays_indirect_submit(self, indirect_buffer, offset=0, push=None):
        ptr, length, keep = _readable(push if push is not None else b"")
        return Fence(_create(_lib.compushady_raytracer_dispatch_rays_indirect_submit, self, indirect_buffer, offset, ptr, length))
```

In the native `CommandList` class, after `dispatch_rays`:

```python
    def dispatch_rays_indirect(self, raytracer, args, offset=0, push=None):
        ptr, length, keep = _readable(push if push is not None else b"")
        _check(_lib.compushady_command_list_dispatch_rays_indirect(self, raytracer, args, offset, ptr, length))
```

- [ ] **Step 3: `__init__.py`**

After `DRAW_INDEXED_INDIRECT_ARGS_SIZE = 20`:

```python
DISPATCH_RAYS_ARGS_SIZE = 12
```

In `class RayTracer`, after `dispatch_rays_async`:

```python
    def dispatch_rays_indirect(self, indirect_buffer, offset=0, push=None):
        """Like ``dispatch_rays``, with width, height and depth (3 uint32,
        ``DISPATCH_RAYS_ARGS_SIZE`` bytes) read from ``indirect_buffer`` at ``offset`` (a
        multiple of 4; a default or upload buffer, not sparse) when the GPU runs it."""
        self.handle.dispatch_rays_indirect(indirect_buffer.handle, offset, push if push is not None else b"")

    def dispatch_rays_indirect_submit(self, indirect_buffer, offset=0, push=None):
        """Queue ``dispatch_rays_indirect`` without waiting; returns a ``Fence``."""
        return self.handle.dispatch_rays_indirect_submit(indirect_buffer.handle, offset, push if push is not None else b"")

    async def dispatch_rays_indirect_async(self, indirect_buffer, offset=0, push=None):
        await self.dispatch_rays_indirect_submit(indirect_buffer, offset, push)
```

In `class CommandList`, after `dispatch_rays`:

```python
    def dispatch_rays_indirect(self, raytracer, indirect_buffer, offset=0, push=None):
        self.handle.dispatch_rays_indirect(raytracer.handle, indirect_buffer.handle, offset, push if push is not None else b"")
```

- [ ] **Step 4: Run the tests**

Run, for `COMPUSHADY_BACKEND=d3d12` and `vulkan`: `cd test && PYTHONPATH=../python python -m unittest test_command_list test_raytracing 2>&1 | grep -E '^(OK|FAILED|Ran)'`
Expected: `OK`.

- [ ] **Step 5: Commit**

```bash
git commit -m "Add dispatch_rays_indirect to Python" -- python/compushady/_native.py python/compushady/__init__.py test/test_command_list.py test/test_raytracing.py
```

- [ ] **Step 6: The full gate**

W (Python lines in full), L, M. Rust may be skipped (no Rust changed): say so. Expected: Python `Ran` +4 everywhere; d3d12, vulkan and metal `OK` (the new tests skip on wgpu and Mac Vulkan; wgpu `errors=` counts as the baseline).

---

### Task 8: Docs, spec errata, the full gate

**Files:**
- Modify:
  - `README.md` (the feature table's footnote; "Other Compute features"; "Ray tracing: BLAS, TLAS and RayTracer"; "Command lists");
  - `crates/compushady/README.md` (the command-list paragraph; the "Ray tracing" section; its examples run as doctests through `ReadmeDoctests`);
  - `js/compushady.js` (the `CommandList` doc comment);
  - `docs/superpowers/specs/2026-12-02-dispatch-rays-indirect-design.md` (a new last section, "Errata (2026-12-02)").

**Interfaces:**
- Consumes: everything above.
- Produces: docs only.

- [ ] **Step 1: Python README**

- Ray tracing section (after the `raytracer.dispatch_rays(...)` example's bullets): a short example and its rules:

  ````markdown
  Indirect ray dispatches take width, height and depth from a GPU buffer, so a GPU pass decides how
  many rays to launch (no readback, no worst-case launch):

  ```py
  args = Buffer(DISPATCH_RAYS_ARGS_SIZE, stride=4)
  counter = Compute(hlsl.compile(COUNT_PIXELS), uav=[args, ...])  # writes uint3(count, 1, 1)
  commands = CommandList()
  commands.dispatch(counter, 64, 64, 1)
  commands.dispatch_rays_indirect(raytracer, args)  # ordered after the write: no barrier needed
  commands.submit().wait()
  ```

  * The buffer holds 3 uint32 (width, height, depth) at `offset`, a multiple of 4. It is a default
    or upload buffer, not readback and not sparse. A size of 0 launches nothing.
  * `raytracer.dispatch_rays_indirect(args, offset=0)`, `_submit` and `_async` are the one-shot forms.
  * Sizes are not checked against the device's limits (2^30 rays on D3D12): the GPU writes them.
  ````

- "Other Compute features": `dispatch_indirect(buffer, offset=0)` gains "(`offset` a multiple of 4, in a default or upload buffer: others raise `ValueError`)".
- "Command lists": `dispatch_rays` becomes `dispatch_rays`, `dispatch_rays_indirect`.
- Under the feature table, a footnote: "Indirect ray dispatches (`dispatch_rays_indirect`) are available wherever ray tracing pipelines are."

- [ ] **Step 2: Rust README and JS comment**

- `crates/compushady/README.md`: the command-list paragraph lists `dispatch_rays_indirect`; the "Ray tracing" section gets a `no_run` doctest:

  ```rust,no_run
  use compushady::*;
  # fn main() -> Result<()> {
  # let device = Device::best(BackendKind::platform_default())?;
  # let rt: RayTracer = unimplemented!();
  # let counter: Compute = unimplemented!();
  let args = device.create_buffer(BufferDesc { size: DISPATCH_RAYS_ARGS_SIZE as u64, stride: 4, ..Default::default() })?;
  let mut list = device.create_command_list()?;
  list.dispatch(&counter, 64, 64, 1, &[])?; // writes uint3(count, 1, 1) into `args`
  list.dispatch_rays_indirect(&rt, &args, 0, &[])?; // ordered after the write
  device.submit(list)?.wait()?;
  # Ok(())
  # }
  ```

  and the same three rules as the Python README (offset multiple of 4, Default or Upload and not sparse, sizes unchecked). If `BackendKind::platform_default` or `#`-hidden `unimplemented!()` bindings don't compile as a doctest here, follow the README's other doctests.
- `js/compushady.js`: "There is no ray tracing on WebGPU, so no `buildTlas`, `dispatchRays` or `dispatchRaysIndirect`."
- The `dispatch_indirect` change of Task 1 in both READMEs' indirect bullets: "the offset is a multiple of 4 and the buffer is not a Readback one (refused since 2026-12)".

Run: `cargo test -j 8 -p compushady --doc` and `cargo doc -j 8 -p compushady --no-deps 2>&1 | grep -cE "^warning"`.
Expected: doctests PASS; `0`.

- [ ] **Step 3: Spec errata**

Append to the spec:

```markdown
## Errata (2026-12-02)

Recorded with the implementation plan (`docs/superpowers/plans/2026-12-02-dispatch-rays-indirect.md`); each item names the plan's open question.

- §3.3: the Vulkan feature requirement was checked against the Vulkan specification ("Feature Requirements": `rayTracingPipelineTraceRaysIndirect` is required with `VK_KHR_ray_tracing_pipeline`). compushady still reads it at device creation (Q1).
- §4.1: the `DISPATCH_RAYS` command signature is cached in `Logical`'s existing per-type signature map, not in a field next to `dispatch_signature` (Q8). Patch chunks come from a pool of their own, next to the scratch pool (Q9). A segment split resets the chunks' state: each segment starts with them in `COMMON` (Q7).
- §4.3: the patch kernel's divisors come from the `RayTracer`'s own threadgroup size, one cached pipeline per size, not from `THREADS` directly (Q10).
- §6: rule 7 (sparse) applies to `dispatch_rays_indirect` only; `dispatch_indirect` gets rules 5, 6, 8 and 9, as ruled in Q6 (plan Q6).
- §8 test 5: futures are driven by the tests' `block_on`, not `pollster` (plan Q3).
- §8 test 6, last bullet: without ray tracing pipelines no `RayTracer` exists, so the GPU test asserts `create_raytracer`'s `Error::Unsupported`; the list call's own check is tested on the fake backend (Q4).
- §8 test 7: the test also asserts 0 encoders on the other backends, where the hook counts none.
- §8 test 9: the C test makes its objects in Rust and wraps them in the C handle types; its arguments are uploaded (Q12).
- §8 test 9, Python: the refusal test covers the unaligned, too-small and overflowing offsets, a Readback buffer, a texture, oversized push constants and a call inside a render pass; sparse and other-device arguments are tested in Rust only (review M-7).
- §8 test 1: the argument writer runs a dependent multiply-add chain of about 1 ms before it stores, on purpose, so that a fetch which doesn't wait for the write reads zeros and fails the coverage check (Q13).
- §8 test 8: the Vulkan validation layer cannot see `vkCmdTraceRaysIndirectKHR`'s argument read (a device address, not a buffer range), and Metal has no hazard validator. The slow writer and a one-off negative run per backend (test 1 without the core's barrier, recorded in each task's report) stand in for them (Q13).
- Added test: `rays_indirect_across_a_segment_split` in `tests/command_list.rs` (a heap compute dispatch between two indirect ray dispatches), which runs D3D12's segment reset under GPU-based validation (Q7, review I-1).
```

- [ ] **Step 4: The full gate, once more, on everything**

W, W2, WASM, L, M, and the doctests on Windows.

Expected against the baseline:
- **Rust, per backend:** `--lib` +6 on Windows (`dispatch_indirect_checks_its_arguments`, the two fake `dispatch_rays_indirect` tests, the two `patch` tests, `rays_desc_tests`), +5 on Linux (no D3D12 test), +6 on the Mac (`rays_patch_tests` instead of the D3D12 one); `indirect` +1; `command_list` +4; `raytracing` +4.
- **capi:** +1 on every capi line (one backend per process; the test skips inside where there are no ray tracing pipelines).
- **Python:** `Ran` +4; d3d12, vulkan and metal `OK`; wgpu and Mac Vulkan error counts as the baseline.
- **Warnings:** 0 in WASM and cargo doc.

Put a table of every count into the report, with which backends ran (not skipped) the 8 GPU tests.

- [ ] **Step 5: Commit**

```bash
git commit -m "Document dispatch_rays_indirect" -- README.md crates/compushady/README.md js/compushady.js docs/superpowers/specs/2026-12-02-dispatch-rays-indirect-design.md
```

---

## Spec coverage

| Spec | Plan |
|---|---|
| §1–§2 goal: one indirect ray dispatch, list and one-shot, same SBT, tracked arguments, D3D12/Vulkan/Metal, wgpu `Unsupported`, Rust/C/Python, no JS | T2 (core), T3 (Vulkan), T4 (D3D12), T5 (Metal), T2 (wgpu), T6 (C), T7 (Python), T8 (JS comment) |
| §3.1 calls, naming, `DISPATCH_RAYS_ARGS_SIZE` | T2 |
| §3.2 layout, 4-byte offsets, zero sizes, limits in the doc comment | T1/T2 (checks, docs), T3 test 4, T8 docs |
| §3.3 capabilities: no flag; Vulkan feature | T3 Step 3 (Q1, checked against the Vulkan spec) |
| §4 `Op::DispatchRaysIndirect` and its name | T2 (fake's op names) |
| §4.1 D3D12 template, patch slots, copies, transitions, command signature, `COPY_SOURCE` | T4; Q7, Q8, Q9 |
| §4.2 Vulkan recording, cached address, feature, usage flags, barriers | T3 |
| §4.3 Metal slots, patch kernel, one encoder, hazards, zero sizes | T5; Q9, Q10 |
| §4.4 wgpu | T2 |
| §4.5 timestamps (one encoder), labels, breadcrumbs | T5 (one encoder, test 7), T4/T5 (`PATCH_LABEL`) |
| §5 barriers, `rays_indirect_args_access`, read merges, heap pipelines fenced, patch buffers untracked | T2 (core, fake test), T4/T5 (overrides), T3 tests 1 and 3 |
| §6 validation rules 1–9, before the tracker | T1 (shared helper), T2 (order, fake test), T3 test 6 |
| §6 / Q6 `dispatch_indirect` tightened, separate commit, three refusals in `tests/indirect.rs` | T1 (user ruling) |
| §7 C | T6 |
| §7 Python | T7 |
| §7 JS note, README | T8 |
| §8 test 1 | T3 `rays_indirect_args_written_by_a_dispatch` (slow writer, negative runs in T3–T5, Q13) |
| §4.1 segment reset (Q7) | T3 `rays_indirect_across_a_segment_split`, run on D3D12 from T4 (I-1) |
| §8 test 2 | T3 `rays_indirect_matches_dispatch_rays` |
| §8 test 3 | T3 `two_rays_indirect_dispatches_in_one_list` |
| §8 test 4 | T3 `rays_indirect_zero_sizes_launch_nothing` |
| §8 test 5 | T3 `rays_indirect_one_shot_forms` |
| §8 test 6 | T3 `rays_indirect_refusals_leave_the_list_usable`, T2 fake test (Q4) |
| §8 test 7 | T3 `rays_indirect_shares_the_compute_encoder`, running on Metal from T5 |
| §8 test 8 | W2, L and M validation lines in T3, T4, T5; `no_hazards_or_vuids` and `clean` in the tests (M-5); the slow writer and the negative runs (Q13, I-2) |
| §8 test 9 | T6 (C), T7 (Python) |
| §8 platforms | every task's full gate |
| §9 out of scope | not built: counts and strides, GPU-chosen shader tables, clamping, shader-record data, wgpu/JS, enhanced barriers |
| §10 Q1–Q7 | Q1 T4; Q2 T3; Q3 T2/T3; Q4 not built; Q5 T4; Q6 T1; Q7 Task 1 Step 1 preflight |

## Self-review notes

- **Type and name consistency:**
  - `check_indirect_args(args, offset, size, what)` (T1) is what `Compute::check_indirect` (T1) and `RayTracer::check_indirect` (T2) call.
  - `Op::DispatchRaysIndirect { pipeline, bindings, args, offset, push }` (T2) is matched with these field names in T3 (Vulkan), T4 (D3D12) and T5 (Metal).
  - `rays_indirect_args_access` (T2) is overridden with the same signature and `#[allow(private_interfaces)]` in T4 and T5, and in the fake (T2).
  - `PatchSlots::{new, next, into_chunks}`, `PATCH_CHUNK`, `PATCH_LABEL` (T4) are used unchanged by T5.
  - `RAYS_DESC_BYTES` and `RAYS_TABLES_BYTES` (T4 `compute.rs`) are imported by `mod.rs` and `command_list.rs` in T4.
  - `RayConstants` (T5) replaces `Option<[u32; 4]>` at all three `encode_into` call sites.
  - Test helpers `COVER_LIBRARY`, `args_writer`, `cover_raytracer`, `expected_cover`, `rays_indirect_ready`, `RAYS_INDIRECT_NOT_YET` exist in both `tests/command_list.rs` and `tests/raytracing.rs` (T3); T4 edits the constant in both, T5 deletes it from both. `no_hazards_or_vuids` and `HEAP_INCREMENT` live in `tests/command_list.rs` only and are used there by the four new tests and the segment-split test.
  - The negative-check `sed` (T3, T4, T5) matches the exact line T2 writes in `CommandList::dispatch_rays_indirect`: `        self.resource_use(&mut uses, args, access, stages)?;`. The `git diff --stat` / `grep -c` lines after it fail loudly if it didn't match.
  - Python's `args_writer` (T7) is the same slow shader as the Rust one (T3).
- **Signatures not confirmed by reading this session:** `ash`'s `cmd_trace_rays_indirect` argument order (raygen, miss, hit, callable, address, as `cmd_trace_rays` minus the sizes); the objc2 names in T5 (copied from calls the Metal backend already makes); `windows`' `CopyBufferRegion` taking `&ID3D12Resource` for both buffers. Each task's lesson applies: the code wins, say so in the report.
- **Hard to test by design:**
  - The Vulkan feature-off path (a non-conformant driver) has no test: the spec requires the feature; T3 records what `vulkaninfo` reports.
  - The D3D12 segment reset (Q7) runs whenever a heap or bindless operation sits between two indirect ray dispatches of one list (corrected after review I-1: no heap `RayTracer` needed). `rays_indirect_across_a_segment_split` (T3, running on D3D12 from T4) reaches it under GPU-based validation.
  - A missing barrier before the argument read is visible by itself only on D3D12's debug layer (Q13). Test 1's slow writer and the per-backend negative runs (T3, T4, T5) are what checks it elsewhere; a backend where the negative run still passes is recorded as untested, not hidden.
  - `dispatch_rays_indirect`'s own `Unsupported` check is reachable only on the fake backend (Q4).
