# Timestamps, Labels, Debug Groups and Device-Lost Reports Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GPU timestamps written between the operations of a command list and resolved into buffers as 64-bit ticks with a per-device tick period (Apple silicon included); labels on resources, pipelines, heaps and command lists; nested debug groups and markers in command lists; and `Error::DeviceLost`, a sticky loss with an optional breadcrumb report (open groups, last completed group or marker, faulting address and resources where the backend can tell), on Rust, C, Python and JS.

**Architecture:**
- Three new core modules:
  - `lost.rs` holds the public `DeviceLostReport`, the sticky lost state every device shares with its fences and objects (`Lost`), the table of in-flight lists with their breadcrumbs, and the pure assembly of a report.
  - `groups.rs` holds the per-list debug group log (`GroupLog`) and its rules (balanced at submit, balanced inside a render pass, 64-byte names).
  - `timestamps.rs` holds `TimestampQueries`, `Device::create_timestamps` and the pure range checks and written/unwritten runs of a resolve.
- Backends get default-implemented trait methods, not new `Op` variants: `CommandListImpl::{debug_group, write_timestamp, resolve_timestamps, set_label}`, `set_label` on every object trait, and `DeviceImpl::{create_timestamps, timestamp_period_ns, lost_reason, lost_info, breadcrumb_kind}`. A backend that does not implement one keeps compiling, so each task lands one feature on the backends it names.
- The core decides which slots of a resolve were written; backends resolve the written runs and zero the others, so no backend ever waits on a query that was never written.
- Breadcrumbs are global sequence numbers. The core keeps, per submitted list, its label and its group events. Vulkan and Metal report which sequence numbers the GPU reached and the core maps them back to names; D3D12's DRED reports the names itself.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), windows 0.62 (D3D12, DRED), ash 0.38 (`VK_EXT_debug_utils`, `VK_AMD_buffer_marker`, `VK_NV_device_diagnostic_checkpoints`, `VK_EXT_device_fault`), objc2-metal 0.3.2 (counter sample buffers, `MTLCommandBufferDescriptor`), wgpu 30 (`TIMESTAMP_QUERY`, `TIMESTAMP_QUERY_INSIDE_ENCODERS`), wasm-bindgen 0.2.130 and js-sys, ctypes (Python), DXC 1.9.2609.

**Spec:** `docs/superpowers/specs/2026-11-28-timestamps-debugging-design.md` (approved 2026-11-28). Read it in full first; it is binding. It builds on step 1, `docs/superpowers/specs/2026-11-28-command-lists-design.md` (command lists, the tracker): read its §3–§6 too.

**Depends on:** steps 1–5, all merged on `main` (`9d0c529`).

## Open questions (with the recommended answers this plan follows)

Q15 is the only one the user must rule on. The other answers stand as recommended; the controller confirms them before Task 1. Task 13 writes every departure from the spec into a dated "Errata" section of the spec.

- **Q1. Backend interface: trait methods, not `Op` variants.** Every backend's `record` matches `Op` exhaustively, and Metal compiles only on the Mac. New `Op` variants would make every task touch all four backends. Groups also have to travel through render passes, which the core buffers as `PassCommand`s.
  - **Recommended:** new methods with default bodies on `CommandListImpl`: `debug_group`, `write_timestamp`, `resolve_timestamps`, `set_label`, `debug_validation_error` and `debug_encoder_count`.
  - `PassCommand` gains one `Group` variant, which `flush_pass` sends to `debug_group`.
  - The resolve goes through a new `CommandList::run_with`, which is `run` with a closure in place of an `Op`, so it gets its barriers and poisoning like every other operation.
- **Q2. "Resolving a slot that was never written writes 0" (spec §3.1).** Vulkan's `vkCmdCopyQueryPoolResults(WAIT)` on a slot that never becomes available is undefined behaviour and can hang the queue. D3D12's `ResolveQueryData` of a slot never ended is undefined too.
  - **Recommended:** the core decides at record time. A slot counts as written when an earlier operation of this list wrote it, or when a list submitted before this resolve was recorded wrote it.
  - The backend gets runs `(Range<u32>, written)`. It resolves the written runs and zeroes the others:
    - D3D12: `WriteBufferImmediate`;
    - Vulkan: `vkCmdFillBuffer`;
    - Metal: `fillBuffer`;
    - wgpu: `clear_buffer`.
  - A list recorded before another list that writes the slot, and submitted after it, still resolves 0 for that slot. The doc comment says so.
- **Q3. Vulkan calls without synchronization2.** compushady enables neither Vulkan 1.3 nor `VK_KHR_synchronization2`, and its barriers are `vkCmdPipelineBarrier`.
  - **Recommended:** use the version-1 entry points everywhere: `vkCmdWriteTimestamp(BOTTOM_OF_PIPE)` (the spec's stated fallback), `vkCmdWriteBufferMarkerAMD(BOTTOM_OF_PIPE)` and `vkGetQueueCheckpointDataNV`. This replaces the spec's `...2` names in §3.2 and §6.2.
  - **Resets:** the spec asks for a `vkCmdResetQueryPool` in the list that first writes a slot after its last resolve. The simplest correct form is to reset the slot immediately before every write, in the same command buffer. The query commands of one slot run in submission order, so the slot is available again by the time any later copy waits on it. The caller never resets.
- **Q4. `timestampValidBits` masking (spec §3.2).** The values go from the query pool straight into the caller's buffer, so compushady cannot mask them without a shader pass.
  - **Recommended:** no masking code. The copy holds what the driver wrote. The capability requires `timestampValidBits > 0` (spec), and the test checks monotonicity within a submission.
  - With at least 36 valid bits (the Vulkan minimum), a wrap is at least 2^36 ticks away: over a minute at 1 ns per tick.
- **Q5. Metal end-of-encoder samples are fixed when the encoder is created.** `endOfEncoderSampleIndex` is a field of the pass descriptor, so it must be set before compushady knows a `write_timestamp` will follow the encoder.
  - **Recommended:** each list owns private `MTLCounterSampleBuffer`s of 1024 samples, created lazily.
    - Once a list has seen its first `write_timestamp`, every encoder it opens carries a speculative end sample.
    - A `write_timestamp` that closes such an encoder maps its slot to that end sample.
    - A `write_timestamp` that closes an encoder opened before the list's first timestamp maps its slot to the next encoder's start sample, as at the start of a list.
    - Two timestamps with nothing between them share one empty blit encoder (start and end), which gives exactly the encoder counts of spec test 2.
  - `TimestampQueries` on Metal is a private `MTLBuffer` of `count * 8` bytes (the resolved store), not a counter sample buffer: samples land in the list's buffers and are resolved into the store with `resolveCounters` at the next `resolve_timestamps` of the list and at submit.
  - Lists that never write a timestamp pay nothing.
- **Q6. Metal command-buffer debug groups.** `-[MTLCommandBuffer pushDebugGroup:]` may not be called while an encoder is open.
  - **Recommended:** outside a render pass, `push_group` and `pop_group` end the open compute, blit or acceleration-structure encoder first (one encoder break per group boundary).
  - Inside a pass, groups go on the render encoder (see Q7).
  - Markers go on the open encoder (`insertDebugSignpost`). Without one, a marker is a zero-length group on the command buffer (spec).
  - Every encoder is labelled with the innermost open group.
- **Q7. Groups inside render passes (the spec is silent).** The core buffers a pass until `end_render`. Metal and wgpu can only nest a group inside a render encoder or pass when it stays within it.
  - **Recommended:** groups and markers are allowed inside a pass, recorded as `PassCommand::Group`.
  - `pop_group` of a group opened outside the pass is `Error::Value`.
  - `end_render` with a group opened in the pass still open is `Error::Value` naming it.
  - **D3D12 segments:** a list is cut into several `ID3D12GraphicsCommandList`s around heap and bindless operations. `split` ends the open groups in the closing segment and begins them again in the new one, so every segment is balanced and DRED sees the stack in each.
- **Q8. What counts as a lost device, per backend.**
  - **D3D12:** any call that finds `GetDeviceRemovedReason()` failing; the reason is the DXGI error name.
  - **Vulkan:** `VK_ERROR_DEVICE_LOST` from a submit, a semaphore or fence wait, or a timeline query.
  - **Metal:** every command buffer that ends with status `Error`. Apple GPUs time out a hung command buffer and keep going, but compushady can't tell which other work was affected, so the spec's "the command buffer's `MTLCommandBufferError` code" is the loss reason. The reason reads `MTLCommandBufferError <name> (<code>): <description>`.
  - **wgpu:** its device-lost callback, reported by the next wait, submit or `lost_reason` query.
- **Q9. "Every later call on that device or its objects" (spec §6.1).**
  - **Recommended:**
    - Every fallible call returns `Error::DeviceLost`, checked in one place per object:
      - `Device` creations and `submit`;
      - `CommandList::usable` (every recording call);
      - `Fence::wait` and futures;
      - `Resource` uploads, readbacks, copies, views and tile bindings;
      - `Swapchain::present`;
      - `Compute`/`Rasterizer`/`RayTracer` binds;
      - `DescriptorHeap` writes (it gains a handle on the lost state).
    - Infallible getters keep returning their values: `info`, `size`, `capabilities`, `is_done`, `label`.
    - `set_label`, `push_group` and `marker` return `()` (spec signatures) and do nothing on a lost device.
    - One-shot calls (`dispatch`, `copy_to`, ...) go through `create_command_list` and fail there.
- **Q10. `BackendOptions` literals (spec §9).** The spec says `..Default::default()` literals keep compiling, which is true. Full literals do not: `BackendOptions { debug: true }` is written 11 times in this repository: 9 test files, `examples/triangle.rs` and the C API.
  - **Recommended:** Task 1 rewrites them as `BackendOptions { debug: true, ..Default::default() }`.
  - The docs (Task 13) name the source break next to the `Error::DeviceLost` one.
- **Q11. `last_completed` and the breadcrumb sequence numbers.**
  - Every `push_group`, `pop_group` and `marker` of a list gets the next number of a device-wide counter, starting at 1.
  - A "reached" number `n` means every group event numbered up to `n` has completed: Vulkan writes the number at `BOTTOM_OF_PIPE`.
  - `open_groups` is the stack after replaying the list's events up to `n`.
  - `last_completed` is the name of the last group popped, or marker passed, up to `n`. D3D12 uses the same rule on DRED's operation history: the last `EndEvent`'s group, or the last `SetMarker`.
  - The faulting list is the earliest submitted list whose fence is not done.
- **Q12. Where labels live.**
  - `Resource` gains an `Arc<Mutex<Option<String>>>` shared by its clones; a view has its own. `label()` reads it on every backend.
  - Native naming goes through `set_label` on the backend traits.
  - Metal pipeline states and samplers have read-only labels (`-[MTLComputePipelineState label]` has no setter; only descriptors do), so on Metal pipelines and samplers store only, as on wgpu.
  - The spec does not map `DescriptorHeap`:
    - D3D12 names both of its `ID3D12DescriptorHeap`s;
    - Vulkan names its descriptor pool and set;
    - Metal and wgpu store only.
- **Q13. Vulkan validation messages that name labels and groups (spec §4, §2).**
  - The Khronos layer already prints object names that were set with `vkSetDebugUtilsObjectNameEXT` (`VkBuffer 0x...[label]`).
  - The messenger callback also appends:
    - `[objects: a, b]` from `pObjects` names missing from the text;
    - `[groups: frame > shadows]` from `pCmdBufLabels`.
  - Tests trigger a real validation error through a hidden `CommandList::debug_validation_error(&Resource)`. On Vulkan it records `vkCmdFillBuffer` at offset 1 (VUID-vkCmdFillBuffer-dstOffset-00025) into the list's command buffer and poisons the list. Other backends return `Unsupported`.
- **Q14. Device-loss tests need fresh devices.**
  - The loss is sticky, so Rust tests discover new devices per test, as `devices()` already does.
  - Python and JS test it on a second, freshly discovered device: `_native.Backend(name).get_discovered_devices()` in Python, and a new `requestDevice()` export in JS. The shared current device is never lost.
- **Q15. USER DECISION: running the real device-loss tests (spec §8 test 7).**
  - These tests hang the GPU until the OS resets it:
    - Windows TDR (about 2 s) on the shared RTX 3070;
    - a GPU reset on the Linux box;
    - a command-buffer timeout on the Mac.
  - Anything else on that GPU at the time (other projects run cargo jobs on this machine almost continuously) can lose its device too.
  - The spec says "run by hand on each platform".
  - **Recommended:** the plan writes the tests (`#[ignore]`) with their procedure in the doc comment, and the executors never run them. Task 13's report lists the exact commands, and the user runs them, or explicitly authorizes the controller to run them once per platform.
  - The spec's procedure also says to take "the GPU slot lock", which no longer exists. The doc comment gates on `nvidia-smi` instead (constraints.md).
- **Q16. wgpu (spec §3.2, §4, §5).**
  - **Timestamps:**
    - The capability needs both `TIMESTAMP_QUERY` and `TIMESTAMP_QUERY_INSIDE_ENCODERS`, requested when the adapter has them.
    - `write_timestamp` ends the open compute pass, then `CommandEncoder::write_timestamp`.
    - `resolve_query_set` needs a `QUERY_RESOLVE` destination at a 256-byte-aligned offset, which a readback buffer can't be. So each `TimestampQueries` has an internal resolve buffer of `count * 8` bytes: a written run resolves into it at offset 0, then `copy_buffer_to_buffer` moves it to the destination.
    - The period is `queue.get_timestamp_period()`.
  - **Labels:** wgpu takes labels only at creation, so labels are stored only (spec).
  - **Groups:**
    - `push_debug_group`, `pop_debug_group` and `insert_debug_marker` go on the encoder, after ending the compute pass;
    - inside a render pass they go on the render pass;
    - a marker inside an open compute pass goes on that pass.
  - **Device loss:** the reason from the device-lost callback; `report` is always `None`.
  - **In browsers:** WebGPU has no timestamps inside encoders, so `timestamps` is false there, and the JS timestamp test accepts `Unsupported`.
- **Q17. C report storage (spec §7).**
  - `compushady_last_device_lost_report(out)` returns `COMPUSHADY_OK` when the last failing call on this thread was a device loss, and `COMPUSHADY_ERROR_VALUE` otherwise.
  - The strings and arrays it points to live in thread-local storage until the next failing call on this thread.
  - `has_report` is 0 when breadcrumbs were off.
- **Q18. Metal tick period (spec §3.3).**
  - `MetalDevice::new` takes one `sampleTimestamps:gpuTimestamp:` pair.
  - The first `timestamp_period_ns()` sleeps until 1 ms has passed since that pair, takes a second pair, and computes `cpu delta / gpu delta`.
  - Later reads take a new pair when the last one is more than 1 s old, and compute against it, with no sleep.
  - The CPU timestamps are taken to be nanoseconds, per Apple's "Converting GPU Timestamps into CPU Time". If test 1 reads a pair about 41 times too short, they are 24 MHz mach ticks instead: Task 6 Step 7 says what to do then.
- **Q19. Breadcrumbs are process-wide on D3D12.** DRED settings apply to every D3D12 device created afterwards in the process.
  - compushady calls them in `d3d12::discover` whenever `breadcrumbs` is set, before any logical device of that discovery opens: logical devices open lazily.
  - A logical device that opened before still has no DRED. The doc comment of `BackendOptions::breadcrumbs` says so.
- **Q20. Hidden test hooks** (all `#[doc(hidden)]`):
  - `Device::debug_lose(reason)` (spec);
  - `CommandList::encoder_count()` (spec's `debug_encoder_count`, on Metal; 0 elsewhere);
  - `Resource::debug_native_label()`: what the backend's own query returns. D3D12 reads `GetPrivateData(WKPDID_D3DDebugObjectNameW)`, Metal the buffer's or texture's `label`, and Vulkan and wgpu return `None`;
  - `CommandList::debug_validation_error(&Resource)` (Q13);
  - `Device::debug_breadcrumb_kind()`;
  - `Device::debug_breadcrumb_report()`: the report as a loss would build it now, without marking the device lost. It is meaningful only with `VK_AMD_buffer_marker`, whose marker buffer can be read on a live device: `vkGetQueueCheckpointDataNV` requires a lost device, and DRED and the Metal encoder status exist only after a failure.

## Global Constraints

- **Worktree and git:**
  - Work only in `C:\Users\rober\compushady-timestamps` (branch `timestamps-debugging`, cut from `main` `9d0c529`). Never touch `C:\Users\rober\compushady` or any other `compushady-*` worktree.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first. Never a bare `git commit`, `git add -A`, `git stash` or `--amend`.
  - Short, human commit messages, no trailers (no `Co-Authored-By`).
  - Never run `cargo fmt` (it reformats whole files); keep the surrounding style by hand (long lines, as the files have them).
  - Never push.
  - Committed text (code, comments, docs, commit messages) never names a simulator; say "a renderer" or "Sandtable".
  - Temporary files stay in your scratch area or under `X:/cs-ts-*`. `rm` on X: may be refused: list what you leave on X: and on the remotes in your report; the controller deletes them.
- **Reports:** write the full report to `task-N-report.md` in `C:\Users\rober\compushady-timestamps\.superpowers\sdd\2026-12-01-timestamps-debugging\`; return only the status, the commits, a one-line gate summary and concerns. Never dispatch subagents.
- **Windows builds:** `CARGO_TARGET_DIR=X:/cs-ts-target` (R: and C: are full), `CARGO_INCREMENTAL=0`, one cargo job of yours at a time, `-j 8`. Rust suites run with `-- --test-threads=1`.
- **GPU check:** before each local GPU run, read `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits` (strip `\r` and spaces). Run only with at least 2048 MiB free and under 30% utilisation. If it's busier, check again every 30 s for at most 10 minutes, then run anyway and say so in the report. Never wait for "no cargo running": other projects build all the time. Bound every background wait: give up after 15 minutes and report.
- **Platforms** (every task):
  - **Windows:** D3D12, Vulkan, and wgpu over DX12 and over Vulkan (`WGPU_BACKEND=dx12|vulkan`).
  - **Linux:** `ssh roberto@192.168.173.111`, Vulkan and wgpu. Sources in `/var/tmp/roberto-br/compushady-timestamps`; Python `/var/tmp/roberto-br/cmdlist-venv/bin/python` (system python3 lacks numpy). The box has no `nvidia-smi`. Never WSL.
  - **Mac:** `ssh roberta@192.168.173.5`, Metal, Vulkan (MoltenVK) and wgpu. Sources in `~/compushady-timestamps`. Every remote command starts with `. ~/.cargo/env`. Build with `-p compushady -p compushady-capi`: the workspace needs cmake for sdl3-sys.
- **Copying sources** (Linux shown; the Mac is the same with its host and directory). Re-exporting into an existing tree is fine; don't delete the remote target dir:

  ```bash
  git -c core.autocrlf=false archive HEAD | ssh roberto@192.168.173.111 "mkdir -p /var/tmp/roberto-br/compushady-timestamps && tar -x -C /var/tmp/roberto-br/compushady-timestamps && find /var/tmp/roberto-br/compushady-timestamps -path '*/target' -prune -o -exec touch {} +"
  ```

  The archive is of `HEAD`, so commit first: the remote part of the gate runs after the task's commit step. Never ship uncommitted work by other means. Without the `touch`, cargo reuses stale objects.
- **Tests that create devices** use the debug-aware `devices()` and the `clean(&device)` of `tests/debug_common/mod.rs` (Task 1 creates it, copied from `tests/accel_common/mod.rs`). Skips print `println!("skipped: …")`.
- **Validation runs:** every task touches queries, debug utils, labels, groups or device loss, so every task also runs its test binaries with `COMPUSHADY_TEST_DEBUG=1` on Windows Vulkan, Windows D3D12 and Linux Vulkan, and greps the output for `VUID`, `SYNC-HAZARD` and `D3D12 ERROR`/`D3D12 CORRUPTION`. `clean(&device)` already fails the tests on them. Metal runs of new tests add `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.
- **The full gate.** Every task ends with it. A task may skip a platform only when it changes no code compiled there, and then says so. Write the per-backend counts into the task report and compare them with the baseline. "This plan's test binaries" means the ones that exist at that point: `device_lost` (Task 1), `labels` (Task 2), `groups` (Task 3), `timestamps` (Task 4); written below as `$NEW`, e.g. `NEW="--test device_lost --test labels"`.
  - **W (Windows, Git Bash),** GPU check before each GPU line:

    ```bash
    cd /c/Users/rober/compushady-timestamps
    export CARGO_TARGET_DIR=X:/cs-ts-target CARGO_INCREMENTAL=0
    for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    cargo test -j 8 -p compushady-capi -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"
    cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    export COMPUSHADY_NATIVE_LIB=X:/cs-ts-target/release/compushady_native.dll
    export COMPUSHADY_DXC_PATH="$(ls -d X:/cs-ts-target/debug/.compushady-dxc/*/windows-x64 | head -1)"
    cd test
    for b in d3d12 vulkan; do COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | grep -E '^(OK|FAILED|Ran)'; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_BACKEND=wgpu PYTHONPATH=../python python -m unittest 2>&1 | grep -E '^(OK|FAILED|Ran)'; done
    cd ..
    cargo doc -j 8 -p compushady --no-deps 2>&1 | grep -cE "^warning"
    ```

    The last line prints `0`. All-backend Rust runs hit "GPU device instance has been suspended" (0x887A0005) on D3D12 on this machine: that is environmental (seen on unmodified main), so always run one backend at a time as above.
  - **W2 (Windows, validation):**

    ```bash
    for b in d3d12 vulkan; do COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --test command_list $NEW -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|VUID|SYNC-HAZARD|D3D12 ERROR|D3D12 CORRUPTION"; done
    ```

  - **WASM (Windows):** `cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm 2>&1 | grep -cE "^warning"` prints `0`. The wasm crate builds compushady with only `wgpu` and `naga`, so it catches code that assumes a native backend.
  - **JS (Windows, Task 12 on):**
    - Run `node js/build.mjs`, then the browser suite as the formats-views-samplers plan's Task 21 ran it: python `http.server` on `js/`, through the `.claude/launch.json` entry of the main checkout. Copy that entry (read it; don't modify the main checkout) into this worktree's `.claude/launch.json`, pointed at this worktree's `js/`.
    - Open `test/index.html` in the browser pane. The summary line reads `N passed, 0 failed`.
  - **L (Linux),** after a fresh copy:

    ```bash
    ssh roberto@192.168.173.111 'cd /var/tmp/roberto-br/compushady-timestamps && export CARGO_INCREMENTAL=0 &&
      for b in vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done;
      COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --test command_list '"$NEW"' -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked|VUID|SYNC-HAZARD";
      cargo test -j 8 -p compushady-capi -- --test-threads=1 2>&1 | grep -E "^test result|FAILED"; cargo build -j 8 --release -p compushady-capi &&
      export COMPUSHADY_DXC_PATH=$(find target -type d -name linux-x64 -path "*compushady-dxc*" | head -1 | xargs realpath) &&
      cd test && for b in vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.so COMPUSHADY_BACKEND=$b PYTHONPATH=../python /var/tmp/roberto-br/cmdlist-venv/bin/python -m unittest 2>&1 | grep -E "^(OK|FAILED|Ran)"; done'
    ```

  - **M (Mac),** after a fresh copy:

    ```bash
    ssh roberta@192.168.173.5 '. ~/.cargo/env && cd ~/compushady-timestamps && export CARGO_INCREMENTAL=0 &&
      for b in metal vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done;
      MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady '"$NEW"' -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked";
      cargo test -j 8 -p compushady-capi -- --test-threads=1 2>&1 | grep -E "^test result|FAILED"; cargo build -j 8 --release -p compushady -p compushady-capi &&
      export COMPUSHADY_DXC_PATH="$(find target -type d -name macos-universal | head -1)" &&
      cd test && for b in metal vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.dylib COMPUSHADY_BACKEND=$b PYTHONPATH=../python python3 -m unittest 2>&1 | grep -E "^(OK|FAILED|Ran)"; done'
    ```

  - **Baseline at `9d0c529`** (constraints.md):
    - Rust: 340 passed / 0 failed / 5 ignored per Windows backend, 337/0/5 per Linux and Mac backend.
    - capi 3; WASM 0 warnings; cargo doc 0 warnings.
    - Python, `Ran 168`:
      - d3d12, vulkan and metal `OK`;
      - wgpu `errors=18` on Windows (both `WGPU_BACKEND`s) and Linux, `errors=13` on the Mac;
      - Mac Vulkan `errors=1` (`test_bindless`);
      - Mac Metal an occasional `errors=3` flake that passes on rerun.
    - Task 1 Step 1 records the fresh baseline; later tasks compare with it. New tests add to the passed count; nothing else may change.
- **Compatibility (spec §9):**
  - **Nothing existing changes behaviour.** The exceptions:
    - losses that came back as `Error::Backend` now come back as `Error::DeviceLost`;
    - a loss is sticky;
    - in Python, `DeviceLost` replaces the plain `Exception`.
  - **The only Rust source breaks:**
    - the new `Error::DeviceLost` variant (exhaustive matches add it);
    - the new `Capabilities::timestamps` field (full struct literals add it; all in this crate);
    - full `BackendOptions` literals (Q10).
  - **The C API grows.** Existing functions keep their signatures, except that `compushady_device_list_create` reads the breadcrumb switch.
- **Constants (C, Python, JS):** error code `COMPUSHADY_ERROR_DEVICE_LOST = 13`.
- **Lessons from steps 1–5:**
  - Find code by symbol (`fn record_build_blas`, `Op::BuildTlas`, `def build_tlas`), never by line number.
  - Check every signature this plan cites against the code before calling it. If the plan names something that doesn't exist, the code wins: adapt and say so in the report.
  - Every test asserts only what its input can produce. Never weaken an assertion to make a test pass; if the input can't produce what the spec asks, stop and report.
  - Metal compiles only on the Mac: write Metal code carefully, then fix it on the Mac in the same task.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/lost.rs` (new) | `DeviceLostReport` (public); `Lost`: the sticky state, the sequence counter, the in-flight breadcrumb table; `assemble` (pure). Unit tests. |
| `crates/compushady/src/groups.rs` (new) | `GroupEvent`, `GroupLog` (push, pop, marker, pass floor, submit check), `stored_name`, `stack_at`, `completed_at` (pure). Unit tests. |
| `crates/compushady/src/timestamps.rs` (new) | `TimestampQueries`, `Device::create_timestamps`, `Device::timestamp_period_ns`, `check_range`, `runs` (pure). Unit tests. |
| `crates/compushady/src/error.rs` | `Error::DeviceLost`. |
| `crates/compushady/src/lib.rs` | `mod lost; mod groups; mod timestamps;`, re-exports, `Device.lost`, `Device::wrap(inner, breadcrumbs)`, `is_lost`, the hidden hooks, alive checks, `Resource` labels, `set_label` on `Compute`, `Sampler` and `Heap`. |
| `crates/compushady/src/command_list.rs` | `usable` checks the loss, `run_with`, labels, groups, timestamps, submit-time group check and breadcrumb record. Fake-backend unit tests. |
| `crates/compushady/src/fence.rs` | `Fence` holds `Arc<Lost>`; waits observe the loss. |
| `crates/compushady/src/render_pass.rs` | `PassCommand::Group`. |
| `crates/compushady/src/{rasterizer,raytracer,heap,accel}.rs` | Alive checks; `set_label` on `Rasterizer`, `RayTracer`, `DescriptorHeap`. |
| `crates/compushady/src/types.rs` | `Capabilities::timestamps`. |
| `crates/compushady/src/backend/mod.rs` | `BackendOptions::breadcrumbs`, `GroupCmd`, `TimestampsImpl`, `LostInfo`, the new trait methods. |
| `crates/compushady/src/backend/d3d12/*` | Removal reasons, `SetName`, `BeginEvent`/`EndEvent`/`SetMarker`, timestamp query heaps, DRED. |
| `crates/compushady/src/backend/vulkan/*` | `VK_ERROR_DEVICE_LOST`, debug utils always, names, labels, query pools, buffer markers, checkpoints, device fault. |
| `crates/compushady/src/backend/metal/*` (and new `metal/timestamps.rs`) | Command buffer errors, labels, groups, counter sampling at encoder boundaries, period correlation, encoder execution status. |
| `crates/compushady/src/backend/wgpu/*` | Lost callback, stored labels, groups, timestamps. |
| `crates/compushady/tests/debug_common/mod.rs` (new) | `devices()`, `breadcrumb_devices()`, `clean()`, the long and hang shaders, helpers. |
| `crates/compushady/tests/{device_lost,labels,groups,timestamps,device_lost_real}.rs` (new) | Spec §8 tests 1–7. |
| `crates/compushady/tests/*.rs`, `examples/triangle.rs` | `BackendOptions` literals (Q10). |
| `crates/compushady-capi/src/lib.rs` | Code 13, report, timestamps, labels, groups, breadcrumbs. capi unit tests. |
| `python/compushady/{_native,__init__,config}.py`, `test/test_timestamps_debugging.py` (new) | Python front end and its tests. |
| `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`, `js/test/tests.js` | JS front end and its tests. |
| `README.md`, `crates/compushady/README.md`, `js/README.md`, the spec's errata | Docs (Task 13). |

---

### Task 1: Device loss is sticky, with a test hook

`Error::DeviceLost`, `BackendOptions::breadcrumbs` (stored, used from Task 7), the shared lost state, `Device::is_lost`, `Device::debug_lose`, the alive checks of Q9, and each backend reporting a real loss as `Error::DeviceLost` with its reason (`report: None` until Task 7).

**Files:**
- Create: `crates/compushady/src/lost.rs`, `crates/compushady/tests/debug_common/mod.rs`, `crates/compushady/tests/device_lost.rs`
- Modify:
  - `crates/compushady/src/error.rs` (`enum Error`)
  - `crates/compushady/src/lib.rs` (`struct Device`, `fn wrap`, `fn discover_with`, `fn request_async_with`, `fn debug_render_pass_fallback`, every `create_*`, `impl Resource`, `Swapchain::present`, `Compute::bind`)
  - `crates/compushady/src/fence.rs` (`struct Fence`, `Fence::new`, `wait`, `wait_blocking`)
  - `crates/compushady/src/command_list.rs` (`create_command_list`, `usable`, `submit_with`, the fake backend in `mod tests`)
  - `crates/compushady/src/{rasterizer,raytracer,heap,accel}.rs` (creations, binds, `DescriptorHeap` writes)
  - `crates/compushady/src/backend/mod.rs` (`BackendOptions`, `DeviceImpl::lost_reason`)
  - `crates/compushady/src/backend/d3d12/mod.rs` (`Logical::wait_for`, `submit_segments`, `submit_async`, `DeviceImpl::lost_reason`)
  - `crates/compushady/src/backend/vulkan/mod.rs` (`vkerr`, `submit_list`, `wait_value`, `DeviceImpl::lost_reason`)
  - `crates/compushady/src/backend/metal/mod.rs` (`MetalFence::wait`)
  - `crates/compushady/src/backend/wgpu/mod.rs` (`open`, `struct Gpu`, `WgpuFence::wait`, `Gpu::submit`, `DeviceImpl::lost_reason`)
  - `BackendOptions` literals (Q10): `crates/compushady/tests/{accel_common/mod.rs,command_list.rs,compile_options.rs,formats.rs,mesh.rs,raytracing.rs,render_pass.rs,samplers.rs,views.rs}`, `crates/compushady/examples/triangle.rs`, `crates/compushady-capi/src/lib.rs`

**Interfaces:**
- Consumes: `Device::{inner, state, waits}`, `CommandList::{usable, poisoned}`, `Fence::new`, the fake backend in `command_list.rs` `mod tests`.
- Produces (public): `Error::DeviceLost { reason: String, report: Option<Box<DeviceLostReport>> }`, `DeviceLostReport { list, open_groups, last_completed, fault_address, fault_resources, details }` (re-exported from `lib.rs`), `BackendOptions::breadcrumbs: bool`, `Device::is_lost(&self) -> bool`, `#[doc(hidden)] Device::debug_lose(&self, reason: &str)`.
- Produces (crate):
  - `lost::Lost` with `new(&Arc<dyn DeviceImpl>, breadcrumbs: bool) -> Arc<Lost>`, `is_lost()`, `check() -> Result<()>`, `mark(String) -> Error`, `observe<T>(Result<T>) -> Result<T>`, `poll() -> Result<()>`, `next_seq() -> u32`, and the field `breadcrumbs: bool`;
  - `Device::alive(&self) -> Result<()>`;
  - `Device.lost: Arc<Lost>`;
  - `Device::wrap(inner, breadcrumbs: bool)`;
  - `lib::breadcrumbs_from_env() -> bool`;
  - `Fence::new(inner, keep, waits, lost: &Arc<Lost>)`.
- Produces (backend): `DeviceImpl::lost_reason(&self) -> Option<String>` (default `None`).

- [ ] **Step 1: Record the baseline**

Run the full gate (W; W2 with `NEW=""`; WASM; L; M) on the unchanged branch, after the GPU check. Write each backend's `test result` lines and the Python totals into the task report.

- [ ] **Step 2: Write the failing unit tests**

Append to `mod tests` in `crates/compushady/src/command_list.rs`.

First add the fake's switch: a field `lose_on_submit: bool` in `struct Log` (it derives `Default`). Then, at the top of `FakeList::submit`:

```rust
            if self.0.lock().unwrap().lose_on_submit {
                return Err(Error::DeviceLost { reason: "fake removal".into(), report: None });
            }
```

The tests:

```rust
    fn lost_with(r: Result<()>, why: &str) -> bool {
        matches!(r, Err(Error::DeviceLost { reason, report: None }) if reason == why)
    }

    #[test]
    fn a_lost_device_refuses_every_later_call() {
        let (device, _) = fake(None);
        let b = buffer(&device);
        let mut list = device.create_command_list().unwrap();
        let fence = device.submit(device.create_command_list().unwrap()).unwrap();
        assert!(!device.is_lost());
        device.debug_lose("test hook");
        assert!(device.is_lost());
        assert!(lost_with(fence.wait(), "test hook"));
        assert!(lost_with(list.barrier(&[&b]), "test hook"));
        assert!(lost_with(device.create_command_list().map(|_| ()), "test hook"));
        assert!(lost_with(device.create_buffer(BufferDesc { size: 16, ..Default::default() }).map(|_| ()), "test hook"));
        assert!(lost_with(device.submit(list).map(|_| ()), "test hook"));
        // The first reason stays.
        device.debug_lose("another");
        assert!(lost_with(device.create_command_list().map(|_| ()), "test hook"));
    }

    #[test]
    fn a_loss_the_backend_reports_is_sticky() {
        let (device, log) = fake(None);
        log.lock().unwrap().lose_on_submit = true;
        assert!(lost_with(device.submit(device.create_command_list().unwrap()).map(|_| ()), "fake removal"));
        assert!(device.is_lost());
        log.lock().unwrap().lose_on_submit = false;
        assert!(lost_with(device.create_command_list().map(|_| ()), "fake removal"));
    }
```

Add `mod tests` to the new `crates/compushady/src/lost.rs`; Step 4 adds the code above it:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observe_turns_a_backend_loss_sticky() {
        let lost = Lost::detached(false);
        assert!(lost.observe(Ok(5)).is_ok());
        let e = lost.observe::<()>(Err(Error::DeviceLost { reason: "DXGI_ERROR_DEVICE_HUNG".into(), report: None })).unwrap_err();
        assert_eq!(e, Error::DeviceLost { reason: "DXGI_ERROR_DEVICE_HUNG".into(), report: None });
        // Once lost, other results are the loss too (waits that were blocked return it).
        assert_eq!(lost.observe(Ok(1)).unwrap_err(), e);
        assert_eq!(lost.observe::<()>(Err(Error::Value("x".into()))).unwrap_err(), e);
    }

    #[test]
    fn sequence_numbers_start_at_one() {
        let lost = Lost::detached(false);
        assert_eq!(lost.next_seq(), 1);
        assert_eq!(lost.next_seq(), 2);
    }
}
```

- [ ] **Step 3: Run the unit tests to see them fail**

Run: `cargo test -j 8 -p compushady --lib`, with the W environment.
Expected: compile errors: `Lost`, `Error::DeviceLost` and `debug_lose` don't exist.

- [ ] **Step 4: Add the error variant and `lost.rs`**

In `error.rs`, after `Backend(String)`:

```rust
    /// The GPU device was lost (removed, hung, reset). Sticky: every later fallible call on the
    /// device or its objects returns the same error. `report` is set when breadcrumbs were
    /// enabled ([`BackendOptions::breadcrumbs`](crate::BackendOptions::breadcrumbs)).
    #[error("device lost: {reason}")]
    DeviceLost { reason: String, report: Option<Box<crate::DeviceLostReport>> },
```

`crates/compushady/src/lost.rs`, above the tests:

```rust
//! Device loss (spec 2026-11-28-timestamps-debugging-design §6): the sticky lost state a device
//! shares with its fences and objects, and the report built when the loss is first detected.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crate::backend::DeviceImpl;
use crate::{Error, Result};

/// What compushady knows about a lost device, with breadcrumbs enabled.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceLostReport {
    /// Label of the command list that was executing (or "" when unknown).
    pub list: String,
    /// The debug groups the GPU had entered in that list and not left, outermost first.
    pub open_groups: Vec<String>,
    /// The last group or marker the GPU completed in that list.
    pub last_completed: Option<String>,
    /// A faulting GPU virtual address, when the backend reports one.
    pub fault_address: Option<u64>,
    /// Labels of resources at or near `fault_address` (D3D12 DRED), newest first.
    pub fault_resources: Vec<String>,
    /// Backend-specific text (DRED operation history, VK_EXT_device_fault vendor info, Metal
    /// encoder statuses).
    pub details: String,
}

/// The lost state of a device: set once, at the first detection, and returned by every later
/// fallible call.
pub(crate) struct Lost {
    state: OnceLock<(String, Option<Box<DeviceLostReport>>)>,
    device: Option<Weak<dyn DeviceImpl>>,
    /// `BackendOptions::breadcrumbs` (or `COMPUSHADY_BREADCRUMBS=1`) when the device was discovered.
    pub(crate) breadcrumbs: bool,
    /// Numbers of group events (push, pop, marker) across the device's lists, from 1.
    seq: AtomicU32,
}

impl Lost {
    pub(crate) fn new(device: &Arc<dyn DeviceImpl>, breadcrumbs: bool) -> Arc<Self> {
        Arc::new(Self { state: OnceLock::new(), device: Some(Arc::downgrade(device)), breadcrumbs, seq: AtomicU32::new(0) })
    }

    /// Without a backend (unit tests).
    #[cfg(test)]
    pub(crate) fn detached(breadcrumbs: bool) -> Arc<Self> {
        Arc::new(Self { state: OnceLock::new(), device: None, breadcrumbs, seq: AtomicU32::new(0) })
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.state.get().is_some()
    }

    fn to_error((reason, report): &(String, Option<Box<DeviceLostReport>>)) -> Error {
        Error::DeviceLost { reason: reason.clone(), report: report.clone() }
    }

    /// `Err` with the loss once the device is lost.
    pub(crate) fn check(&self) -> Result<()> {
        match self.state.get() {
            Some(s) => Err(Self::to_error(s)),
            None => Ok(()),
        }
    }

    /// Mark the device lost (the first reason wins) and return the sticky error.
    pub(crate) fn mark(&self, reason: String) -> Error {
        Self::to_error(self.state.get_or_init(|| (reason, self.report())))
    }

    /// The report of a loss detected now (Task 7 fills it in).
    fn report(&self) -> Option<Box<DeviceLostReport>> {
        None
    }

    /// The result of a backend call: a loss it reports becomes sticky, and once the device is
    /// lost every result is the loss.
    pub(crate) fn observe<T>(&self, r: Result<T>) -> Result<T> {
        match r {
            Err(Error::DeviceLost { reason, .. }) => Err(self.mark(reason)),
            r => {
                self.check()?;
                r
            }
        }
    }

    /// After a call the backend cannot fail (a read of mapped memory): ask it whether the device
    /// is gone.
    pub(crate) fn poll(&self) -> Result<()> {
        self.check()?;
        if let Some(reason) = self.device.as_ref().and_then(Weak::upgrade).and_then(|d| d.lost_reason()) {
            return Err(self.mark(reason));
        }
        Ok(())
    }

    /// The next group event number.
    pub(crate) fn next_seq(&self) -> u32 {
        self.seq.fetch_add(1, Ordering::Relaxed) + 1
    }
}
```

- [ ] **Step 5: Wire the device, fences and lists**

- **`backend/mod.rs`:** `BackendOptions` gains a field:

  ```rust
      /// Record breadcrumbs for device-lost reports (spec §6). Off by default;
      /// `COMPUSHADY_BREADCRUMBS=1` also enables it. On D3D12 it turns DRED on for the process,
      /// for devices whose logical device opens afterwards.
      pub breadcrumbs: bool,
  ```

  `DeviceImpl` gains:

  ```rust
      /// Why the device is lost, if a cheap query can tell (readbacks ask it): D3D12's removed
      /// reason, a failing Vulkan timeline query, wgpu's lost callback.
      fn lost_reason(&self) -> Option<String> {
          None
      }
  ```

- **`lib.rs`:**
  - Add `mod lost;` and `pub use lost::DeviceLostReport;`.
  - `struct Device` gains `pub(crate) lost: Arc<lost::Lost>`.
  - Then:

  ```rust
  /// `COMPUSHADY_BREADCRUMBS=1` turns breadcrumbs on whatever the options say.
  pub(crate) fn breadcrumbs_from_env() -> bool {
      std::env::var("COMPUSHADY_BREADCRUMBS").is_ok_and(|v| v == "1")
  }
  ```

  - `discover_with` becomes:

  ```rust
      pub fn discover_with(kind: BackendKind, mut options: BackendOptions) -> Result<Vec<Device>> {
          options.breadcrumbs |= breadcrumbs_from_env();
          Ok(backend::discover(kind, options)?.into_iter().map(|d| Device::wrap(d, options.breadcrumbs)).collect())
      }

      fn wrap(inner: Arc<dyn DeviceImpl>, breadcrumbs: bool) -> Device {
          let lost = lost::Lost::new(&inner, breadcrumbs);
          Device { inner, state: Arc::new(Mutex::new(DeviceState::new())), waits: Arc::default(), caps: Arc::default(), lost }
      }
  ```

  - `request_async_with` does the same `|=` and passes `options.breadcrumbs` to `wrap`.
  - `debug_render_pass_fallback` passes `self.lost.breadcrumbs`.
  - Add to `impl Device`:

  ```rust
      /// The device was lost (spec §6.1): every later fallible call on it or its objects returns
      /// [`Error::DeviceLost`]. Recovery means a new `Device`.
      pub fn is_lost(&self) -> bool {
          self.lost.is_lost()
      }

      /// `Err(DeviceLost)` once the device is lost.
      pub(crate) fn alive(&self) -> Result<()> {
          self.lost.check()
      }

      /// Mark the device lost with `reason`, as a backend would (tests).
      #[doc(hidden)]
      pub fn debug_lose(&self, reason: &str) {
          let _ = self.lost.mark(reason.to_string());
      }
  ```

- **`fence.rs`:**
  - `Fence` gains `lost: Arc<crate::lost::Lost>`; `Fence::new(inner, keep, waits, lost: &Arc<Lost>)` stores `lost.clone()`.
  - `wait` starts with `self.lost.check()?;` and wraps both of its `self.inner.wait()` results in `self.lost.observe(...)`. `wait_blocking` becomes `self.lost.check()?; self.lost.observe(self.inner.wait())`.
  - The two `Fence::new` callers (`command_list.rs` `submit_with`, `lib.rs` `bind_tiles_submit`) pass `&self.lost` / `&self.device.lost`.
- **`command_list.rs`:**
  - `create_command_list` starts with `self.alive()?;`.
  - `usable` starts with `self.device.lost.check()?;`.
  - In `submit_with`, `self.alive()?;` goes before `list.usable()?`, and `let fence = inner.submit(&resolved, fix.full)?;` becomes `let fence = self.lost.observe(inner.submit(&resolved, fix.full))?;`.
- **Alive checks (Q9):** add `self.alive()?;` (in `Device` methods) or `self.device.alive()?;` (in object methods) as the first line of:
  - `lib.rs`:
    - `Device::{create_heap, create_buffer_placed, create_texture_placed, create_sampler, create_compute, create_swapchain}`;
    - `Resource::{upload, upload2d, upload_chunked, readback, readback_async, readback_into, readback2d, view, plane_layout, bind_tiles_submit, bind_tile}`;
    - `Compute::bind`.
  - `rasterizer.rs`: every `Device::create_*rasterizer*` and `Rasterizer::bind`.
  - `raytracer.rs`: `Device::create_raytracer` and `RayTracer::bind`.
  - `accel.rs`: `Device::create_blas_with` and `create_tlas_with`.
  - `heap.rs`: `Device::create_descriptor_heap`.
- **Readbacks:** `Resource::{readback, readback_into, readback2d}` end with `self.device.lost.poll()?;` before returning their data, and `readback_async` checks `self.device.lost.poll()` after the await.
- **`Swapchain::present`:** its last line becomes `self.device.lost.observe(self.inner.present(texture.inner.as_ref(), x, y))`.
- **`heap.rs`:** `DescriptorHeap` gains `lost: Arc<crate::lost::Lost>` (set from `self.lost.clone()` in `create_descriptor_heap`). Its `add`, `add_sampler`, `set`, `set_sampler` and `remove` start with `self.lost.check()?;`.
- **Fake device:** `fake()` in the `command_list.rs` tests now calls `Device::wrap(Arc::new(FakeDevice { .. }), false)`.

- [ ] **Step 6: `BackendOptions` literals (Q10)**

Rewrite every `BackendOptions { debug: <expr> }` as `BackendOptions { debug: <expr>, ..Default::default() }` in the files listed above. Find them with `grep -rn "BackendOptions {" crates`.

- [ ] **Step 7: Backends report real losses as `DeviceLost`**

- **D3D12** (`d3d12/mod.rs`):

  ```rust
  /// The DXGI name of a removed reason.
  pub(crate) fn removed_reason(e: &windows::core::Error) -> String {
      let name = match e.code().0 as u32 {
          0x887A0005 => "DXGI_ERROR_DEVICE_REMOVED",
          0x887A0006 => "DXGI_ERROR_DEVICE_HUNG",
          0x887A0007 => "DXGI_ERROR_DEVICE_RESET",
          0x887A0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
          0x887A0001 => "DXGI_ERROR_INVALID_CALL",
          _ => return format!("{e}"),
      };
      name.to_string()
  }

  impl Logical {
      /// `Some(reason)` once the device is removed.
      pub(crate) fn removed(&self) -> Option<String> {
          unsafe { self.device.GetDeviceRemovedReason() }.err().map(|e| removed_reason(&e))
      }
      /// `e`, or the loss when the device is removed.
      pub(crate) fn or_lost(&self, e: Error) -> Error {
          match self.removed() {
              Some(reason) => Error::DeviceLost { reason, report: None },
              None => e,
          }
      }
  }
  ```

  - `wait_for`'s removed branch returns `Err(Error::DeviceLost { reason: removed_reason(&reason), report: None })` (rename the binding).
  - The `Signal` failures in `submit_segments` and `submit_async`, and the `SetEventOnCompletion` failure in `wait_for`, map through `self.or_lost(...)`.
  - `DeviceImpl::lost_reason` returns `self.logical.get().and_then(|l| l.as_ref().ok()).and_then(|l| l.removed())`. Never open a logical device for this.
- **Vulkan** (`vulkan/mod.rs`):

  ```rust
  pub(crate) fn vkerr(e: vk::Result) -> Error {
      if e == vk::Result::ERROR_DEVICE_LOST {
          return Error::DeviceLost { reason: "VK_ERROR_DEVICE_LOST".into(), report: None };
      }
      Error::Backend(format!("vulkan error: {e}"))
  }
  ```

  - In `submit_list`, the two `Error::Backend(format!("unable to submit to Queue: {e}"))` become `if e == vk::Result::ERROR_DEVICE_LOST { vkerr(e) } else { Error::Backend(format!("unable to submit to Queue: {e}")) }`.
  - `wait_value`'s `map_err` gets the same treatment.
  - `DeviceImpl::lost_reason`: with a logical device that has a timeline, `get_semaphore_counter_value(t)` returning `Err(ERROR_DEVICE_LOST)` gives `Some("VK_ERROR_DEVICE_LOST".into())`; otherwise `None`.
- **Metal** (`metal/mod.rs`): `MetalFence::wait`'s error becomes `Error::DeviceLost`:

  ```rust
      fn wait(&self) -> Result<()> {
          self.cb.waitUntilCompleted();
          if let Some(e) = self.cb.error() {
              return Err(Error::DeviceLost { reason: command_buffer_error(&e), report: None });
          }
          Ok(())
      }
  ```

  with

  ```rust
  /// "MTLCommandBufferError <name> (<code>): <description>" (Q8).
  pub(crate) fn command_buffer_error(e: &objc2_foundation::NSError) -> String {
      let code = e.code();
      let name = match code {
          1 => "Internal", 2 => "Timeout", 3 => "PageFault", 4 => "AccessRevoked", 7 => "NotPermitted",
          8 => "OutOfMemory", 9 => "InvalidResource", 10 => "Memoryless", 11 => "DeviceRemoved", 12 => "StackOverflow",
          _ => "Unknown",
      };
      format!("MTLCommandBufferError {name} ({code}): {}", e.localizedDescription())
  }
  ```

- **wgpu** (`wgpu/mod.rs`):
  - `Gpu` gains `pub lost: Mutex<Option<String>>`.
  - The device-lost callback in `open` also sets `*g.lost.lock().unwrap() = Some(format!("{reason:?}: {message}"))`.
  - `WgpuFence::wait`, `Gpu::wait` and `Gpu::submit` check it after polling or submitting, and return `Error::DeviceLost { reason, report: None }` when it is set.
  - `DeviceImpl::lost_reason` returns the stored reason when the `Gpu` exists.

- [ ] **Step 8: Device tests through the hook**

Create `crates/compushady/tests/debug_common/mod.rs`:
- Copy `devices()`, `clean()`, `bytes()`, `gpu_buffer()` and `words_of()` from `tests/accel_common/mod.rs`, with `#![allow(dead_code)]` and a doc line "Helpers of the timestamp, label, group and device-loss tests".
- In `devices()`, the literal becomes `BackendOptions { debug: true, ..Default::default() }`.
- Add:

```rust
/// A compute loop of about 2 ms on a desktop GPU: one dependent chain of `ITER` multiply-adds
/// per thread (64 groups of 64 threads, all resident at once).
pub const LONG: &str = r#"
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = data[id.x] + id.x;
    for (uint i = 0; i < ITER; i++)
        v = v * 1664525u + 1013904223u;
    data[id.x] = v;
}
"#;

/// The long loop and its 64 * 64 uint buffer; `None` without DXC.
pub fn long_compute(device: &Device, iterations: u32) -> Option<(Compute, Buffer)> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return None;
    }
    let shader = shaders::hlsl_with(LONG, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("ITER".into(), iterations.to_string())], ..Default::default() });
    let data = device.create_buffer(BufferDesc { size: 64 * 64 * 4, stride: 4, ..Default::default() }).unwrap();
    let c = device.create_compute(&shader, ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
    Some((c, data))
}

/// Devices with breadcrumbs on (fresh: a loss is sticky).
pub fn breadcrumb_devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::pick_best(Device::discover_with(b, BackendOptions { breadcrumbs: true, ..Default::default() }).ok()?).ok())
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}
```

Create `crates/compushady/tests/device_lost.rs`:

```rust
//! Device loss through the test hook (spec 2026-11-28-timestamps-debugging-design §8 test 6).
mod debug_common;

use compushady::*;
use debug_common::*;

fn is_hook(e: &Error) -> bool {
    matches!(e, Error::DeviceLost { reason, report: None } if reason == "test hook")
}

#[test]
fn the_hook_fails_every_later_call() {
    for device in devices() {
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let src = device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&src, &readback, &CopyRegion::default()).unwrap();
        let unsubmitted = device.create_command_list().unwrap();
        let fence = device.submit(device.create_command_list().unwrap()).unwrap();
        device.debug_lose("test hook");
        let b = device.backend();
        assert!(device.is_lost(), "{b:?}");
        assert!(is_hook(&fence.wait().unwrap_err()), "{b:?} wait");
        assert!(is_hook(&device.submit(list).unwrap_err()), "{b:?} submit");
        assert!(is_hook(&device.create_buffer(BufferDesc { size: 16, ..Default::default() }).unwrap_err()), "{b:?} creation");
        assert!(is_hook(&device.create_command_list().unwrap_err()), "{b:?} list");
        assert!(is_hook(&readback.readback(0, 0).unwrap_err()), "{b:?} readback");
        assert!(is_hook(&src.copy_to(&readback, &CopyRegion::default()).unwrap_err()), "{b:?} one-shot copy");
        // Dropping objects of a lost device is safe.
        drop((unsubmitted, readback, src, fence));
        println!("{b:?}: lost as expected");
    }
}

#[test]
fn a_blocked_wait_returns_the_loss() {
    for device in devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 20) else { return };
        let fence = c.dispatch_submit(64, 1, 1, &[]).unwrap();
        let waiter = std::thread::spawn(move || fence.wait());
        device.debug_lose("test hook");
        let r = waiter.join().unwrap();
        assert!(is_hook(&r.unwrap_err()), "{:?}", device.backend());
    }
}
```

- [ ] **Step 9: Run the tests**

Run, with the W environment and after the GPU check:
- `cargo test -j 8 -p compushady --lib`
- `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --test device_lost -- --test-threads=1`, and the same with `vulkan`, and with `WGPU_BACKEND=dx12 COMPUSHADY_TEST_BACKEND=wgpu`

Expected: all pass. Each backend prints "lost as expected".

- [ ] **Step 10: Commit**

```bash
git add -- crates/compushady/src/lost.rs crates/compushady/tests/debug_common/mod.rs crates/compushady/tests/device_lost.rs
git commit -m "Make a lost device sticky, with a test hook" -- crates/compushady/src crates/compushady/tests crates/compushady/examples/triangle.rs crates/compushady-capi/src/lib.rs
```

- [ ] **Step 11: Full gate**

W, W2 (`NEW="--test device_lost"`), WASM, L, M. Expected: the baseline plus the new tests, and `device_lost` passes on every backend.

---

### Task 2: Labels

`set_label` on `Resource`, `Compute`, `Rasterizer`, `RayTracer`, `Sampler`, `Heap`, `DescriptorHeap` and `CommandList`, and `Resource::label()` on every backend. Native naming on D3D12, Vulkan (with `VK_EXT_debug_utils` enabled whenever the instance offers it) and Metal. Vulkan validation messages name the objects.

**Files:**
- Create: `crates/compushady/tests/labels.rs`
- Modify:
  - `crates/compushady/src/lib.rs` (`struct Resource`, `new_resource`, `Resource::view`, `impl Resource`, `impl Compute`, `impl Sampler`, `impl Heap`)
  - `crates/compushady/src/{rasterizer,raytracer,heap}.rs` (`set_label`)
  - `crates/compushady/src/command_list.rs` (`struct CommandList`, `set_label`, `debug_validation_error`)
  - `crates/compushady/src/backend/mod.rs` (`set_label` defaults on `ResourceImpl`, `ComputeImpl`, `RasterizerImpl`, `RayTracerImpl`, `SamplerImpl`, `HeapImpl`, `DescriptorHeapImpl`, `CommandListImpl`; `ResourceImpl::debug_native_label`; `CommandListImpl::debug_validation_error`)
  - `crates/compushady/src/backend/d3d12/{resource,compute,heap,command_list}.rs`
  - `crates/compushady/src/backend/vulkan/{mod,resource,compute,heap,command_list}.rs` (`create_instance`, `struct Instance`, `debug_callback`, `struct Logical`, `create_logical`)
  - `crates/compushady/src/backend/metal/{resource,command_list}.rs`

**Interfaces:**
- Consumes (Task 1): `Device::alive`, `debug_common::{devices, clean}`.
- Produces (public):
  - `set_label(&self, label: &str)` on `Resource`, `Compute`, `Rasterizer`, `RayTracer`, `Sampler`, `Heap` and `DescriptorHeap`;
  - `CommandList::set_label(&mut self, label: &str)`;
  - `Resource::label(&self) -> Option<String>`;
  - `#[doc(hidden)]`: `Resource::debug_native_label(&self) -> Option<String>`, `CommandList::label(&self) -> &str` and `CommandList::debug_validation_error(&mut self, r: &Resource) -> Result<()>`.
- Produces (backend):
  - `fn set_label(&self, _label: &str) {}` on `ResourceImpl`, `ComputeImpl`, `RasterizerImpl`, `RayTracerImpl`, `SamplerImpl`, `HeapImpl` and `DescriptorHeapImpl`;
  - `CommandListImpl::set_label(&mut self, _label: &str) {}`;
  - `ResourceImpl::debug_native_label(&self) -> Option<String> { None }`;
  - `CommandListImpl::debug_validation_error(&mut self, _r: &dyn ResourceImpl) -> Result<()> { Err(Unsupported) }`;
  - Vulkan: `Logical::debug_utils: Option<ash::ext::debug_utils::Device>`, `Logical::name<H: vk::Handle>(&self, handle: H, label: &str)`.

- [ ] **Step 1: Write the failing test**

`crates/compushady/tests/labels.rs`:

```rust
//! Labels (spec 2026-11-28-timestamps-debugging-design §4, §8 test 4).
mod debug_common;

use compushady::*;
use debug_common::*;

#[test]
fn label_returns_what_set_label_stored() {
    for device in devices() {
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        assert_eq!(b.label(), None);
        b.set_label("shadow cascades");
        assert_eq!(b.label().as_deref(), Some("shadow cascades"), "{:?}", device.backend());
        // Clones share the label; a later call replaces it.
        let clone = b.clone();
        clone.set_label("cascades v2");
        assert_eq!(b.label().as_deref(), Some("cascades v2"));
        let t = device.create_texture(TextureDesc { width: 4, height: 4, format: Format::R8G8B8A8_UNORM, ..Default::default() }).unwrap();
        t.set_label("albedo");
        assert_eq!(t.label().as_deref(), Some("albedo"));
        // The backend's own name, where it can be read back (D3D12 private data, Metal `label`).
        if matches!(device.backend(), BackendKind::D3D12 | BackendKind::Metal) {
            assert_eq!(b.debug_native_label().as_deref(), Some("cascades v2"), "{:?}", device.backend());
            assert_eq!(t.debug_native_label().as_deref(), Some("albedo"));
        }
        // Pipelines, samplers, heaps and lists take labels on every backend.
        device.create_sampler(SamplerDesc::default()).unwrap().set_label("linear clamp");
        let mut list = device.create_command_list().unwrap();
        list.set_label("frame 1");
        assert_eq!(list.label(), "frame 1");
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

#[test]
fn vulkan_validation_messages_name_the_label() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        b.set_label("deliberately misused");
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.debug_validation_error(&b).unwrap();
        let messages = device.debug_messages();
        assert!(
            messages.iter().any(|m| m.contains("VUID-vkCmdFillBuffer-dstOffset-00025") && m.contains("deliberately misused")),
            "{messages:#?}"
        );
    }
}
```

`TextureDesc` and `SamplerDesc` default to a 2D texture and a point sampler. Check `types.rs` and adapt the literal if a field differs.

- [ ] **Step 2: Run it to see it fail**

Run: `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --test labels -- --test-threads=1`
Expected: compile errors (`set_label`, `label`, `debug_native_label`, `debug_validation_error` don't exist).

- [ ] **Step 3: Core**

- **`lib.rs`:**
  - `Resource` gains `label: Arc<Mutex<Option<String>>>`, set to `Arc::default()` in `new_resource` and in `Resource::view` (a view has its own).
  - Add:

  ```rust
      /// Name the resource for capture tools, validation messages and device-lost reports (spec §4).
      pub fn set_label(&self, label: &str) {
          *self.label.lock().unwrap_or_else(|e| e.into_inner()) = Some(label.to_string());
          self.inner.set_label(label);
      }

      /// What [`set_label`](Self::set_label) stored, on every backend.
      pub fn label(&self) -> Option<String> {
          self.label.lock().unwrap_or_else(|e| e.into_inner()).clone()
      }

      /// The backend's own record of the name: D3D12 private data, Metal `label` (tests; `None`
      /// where the API has no query).
      #[doc(hidden)]
      pub fn debug_native_label(&self) -> Option<String> {
          self.inner.debug_native_label()
      }
  ```

  - `Compute::set_label(&self, label: &str) { self.inner.set_label(label) }`; the same on `Sampler` and `Heap`, in `lib.rs`.
- **`rasterizer.rs`, `raytracer.rs`, `heap.rs`:** the same `set_label` on `Rasterizer`, `RayTracer` and `DescriptorHeap`.
- **`command_list.rs`:** `CommandList` gains `label: String` (empty at creation). Add:

  ```rust
      /// Name the list (capture tools, DRED, device-lost reports).
      pub fn set_label(&mut self, label: &str) {
          self.label = label.to_string();
          self.inner.set_label(label);
      }

      /// The list's label ("" without one).
      #[doc(hidden)]
      pub fn label(&self) -> &str {
          &self.label
      }

      /// Record a deliberate validation error on `r` (tests, Vulkan only): the list cannot be
      /// submitted afterwards.
      #[doc(hidden)]
      pub fn debug_validation_error(&mut self, r: &Resource) -> Result<()> {
          self.usable()?;
          self.check_device(&r.device)?;
          self.inner.debug_validation_error(r.inner.as_ref())?;
          self.poisoned = true;
          Ok(())
      }
  ```

- **`backend/mod.rs`:** add the default methods listed under Interfaces, each with a one-line doc comment ("Name the object in the backend (no-op where the API has no setter)").

- [ ] **Step 4: D3D12**

```rust
/// `ID3D12Object::SetName`: what PIX, RenderDoc, the debug layer and DRED show.
pub(crate) fn set_name(object: &impl Interface, label: &str) {
    if let Ok(o) = object.cast::<ID3D12Object>() {
        let _ = unsafe { o.SetName(&windows::core::HSTRING::from(label)) };
    }
}

/// The name `SetName` stored (WKPDID_D3DDebugObjectNameW).
pub(crate) fn get_name(object: &impl Interface) -> Option<String> {
    let o = object.cast::<ID3D12Object>().ok()?;
    let mut size = 0u32;
    unsafe { o.GetPrivateData(&windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW, &mut size, None) }.ok()?;
    let mut buf = vec![0u16; size as usize / 2];
    unsafe { o.GetPrivateData(&windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW, &mut size, Some(buf.as_mut_ptr() as *mut _)) }.ok()?;
    let end = buf.iter().position(|c| *c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..end]))
}
```

Put both in `d3d12/mod.rs`. Then:
- **`D3d12Resource`:** `set_label` calls `set_name(&self.resource, label)`; `debug_native_label` returns `get_name(&self.resource)`.
- **`D3d12AccelerationStructure`:** names its buffer the same way.
- **`D3d12Compute`:** names `root_signature`, and the object inside `pipeline` (`Pipeline::State(s)` gives `s`; `Pipeline::RayTracing { state, table, .. }` gives `state` and `table`).
- **`D3d12Heap`:** names `heap`.
- **`D3d12DescriptorHeap`:** names `resources` and `samplers`.
- **`D3d12Sampler`** is a descriptor, not an object: no-op.
- **`D3d12CommandList`** gains `label: Option<String>`. `set_label` stores it and names the current list (`self.list()`). `split()` names the new segment's list with it.

- [ ] **Step 5: Vulkan**

- **Instance:**
  - In `create_instance`, enable `VK_EXT_debug_utils` whenever `has(ash::ext::debug_utils::NAME)`. The messenger stays debug-only: `if debug && debug_utils`.
  - `Instance` gains `pub debug_utils: bool`.
- **`Logical`:**
  - gains `pub debug_utils: Option<ash::ext::debug_utils::Device>`, created in `create_logical` as `self.instance.debug_utils.then(|| ash::ext::debug_utils::Device::new(i, &device))`;
  - gains:

  ```rust
      /// vkSetDebugUtilsObjectNameEXT (no-op without VK_EXT_debug_utils).
      pub(crate) fn name<H: vk::Handle>(&self, handle: H, label: &str) {
          let Some(du) = self.debug_utils.as_ref() else { return };
          if handle.as_raw() == 0 {
              return;
          }
          let name = std::ffi::CString::new(label.replace('\0', " ")).unwrap_or_default();
          let _ = unsafe { du.set_debug_utils_object_name(&vk::DebugUtilsObjectNameInfoEXT::default().object_handle(handle).object_name(&name)) };
      }
  ```

- **Naming:**
  - `VulkanResource::set_label`: `Kind::Buffer { buffer, view }` names both; `Kind::Image { image, view, .. }` names both, plus `level0`; and it names `owned_memory`.
  - `VulkanCompute`: `pipeline` and `layout`.
  - `VulkanSampler`: `sampler`.
  - `VulkanHeap`: `memory`.
  - `VulkanDescriptorHeap`: `pool` and `set`.
  - The acceleration structure: its handle and its buffer.
  - `VulkanCommandList`: `list.cmd`, plus `list.prefix` named `"<label> (fix-ups)"`.
- **The messenger callback** appends the object names and command buffer labels the layer passes (Q13):

  ```rust
              let names = |count: u32, objects: *const vk::DebugUtilsObjectNameInfoEXT<'_>| -> Vec<String> {
                  if objects.is_null() { return Vec::new(); }
                  std::slice::from_raw_parts(objects, count as usize).iter().filter(|o| !o.p_object_name.is_null()).map(|o| CStr::from_ptr(o.p_object_name).to_string_lossy().into_owned()).collect()
              };
              let objects: Vec<String> = names((*data).object_count, (*data).p_objects).into_iter().filter(|n| !msg.contains(n.as_str())).collect();
              if !objects.is_empty() {
                  msg = format!("{msg} [objects: {}]", objects.join(", "));
              }
              if (*data).cmd_buf_label_count > 0 && !(*data).p_cmd_buf_labels.is_null() {
                  let labels: Vec<String> = std::slice::from_raw_parts((*data).p_cmd_buf_labels, (*data).cmd_buf_label_count as usize).iter().filter(|l| !l.p_label_name.is_null()).map(|l| CStr::from_ptr(l.p_label_name).to_string_lossy().into_owned()).collect();
                  // The layer lists the innermost label first.
                  msg = format!("{msg} [groups: {}]", labels.into_iter().rev().collect::<Vec<_>>().join(" > "));
              }
  ```

  Check the layer's order of `pCmdBufLabels` in Task 3's group test, which asserts `frame > shadows`: if the order comes out reversed, drop the `.rev()`.
- **`VulkanCommandList::debug_validation_error`:**

  ```rust
      fn debug_validation_error(&mut self, r: &dyn ResourceImpl) -> Result<()> {
          let buffer = resource(r)?.buffer().ok_or_else(|| Error::Value("debug_validation_error needs a buffer".into()))?;
          let cmd = self.cmd()?;
          // VUID-vkCmdFillBuffer-dstOffset-00025: the offset must be a multiple of 4. Never submitted.
          unsafe { self.logical.device.cmd_fill_buffer(cmd, buffer, 1, 4, 0) };
          Ok(())
      }
  ```

- [ ] **Step 6: Metal and wgpu**

- **Metal:**
  - `MetalResource::set_label`: `buffer.setLabel(Some(&NSString::from_str(label)))`, and the same on `texture` and `uv`.
  - `debug_native_label`: `self.buffer.as_ref().and_then(|b| b.label()).or_else(|| self.texture.as_ref().and_then(|t| t.label())).map(|s| s.to_string())`.
  - `MetalHeap` (`resource.rs`): `heap.setLabel`.
  - `MetalCommandList::set_label`: `self.cb.setLabel(Some(&NSString::from_str(label)))`.
  - Pipelines, samplers and descriptor heaps keep the default no-op (Q12).
  - Acceleration structures: `setLabel` on the `MTLAccelerationStructure`.
- **wgpu:** nothing. The defaults store nothing natively, and `Resource::label()` reads the core's copy.

- [ ] **Step 7: Run the tests**

Run, after the GPU check:
- `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --test labels -- --test-threads=1`
- the same with `vulkan`, and with `WGPU_BACKEND=dx12 COMPUSHADY_TEST_BACKEND=wgpu`
- `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --test labels -- --test-threads=1`

Expected: all pass. The last run's `vulkan_validation_messages_name_the_label` passes; the plain runs print "skipped". In the debug run, `clean(&device)` must not trip on the deliberate error: the deliberate test does not call `clean`, and `debug_messages()` drains the queue.

- [ ] **Step 8: Commit**

```bash
git add -- crates/compushady/tests/labels.rs
git commit -m "Name resources, pipelines, heaps and lists" -- crates/compushady/src crates/compushady/tests/labels.rs
```

- [ ] **Step 9: Full gate**

W, W2 (`NEW="--test device_lost --test labels"`), WASM, L, M. Expected: the baseline plus the new tests; on the Mac `labels` passes on Metal, including `debug_native_label`.

---

### Task 3: Debug groups and markers

`push_group`, `pop_group`, `marker` on command lists, with the submit and render-pass rules of spec §5 and Q7, names kept per list (64 bytes) with their sequence numbers, and the four backend mappings.

**Files:**
- Create: `crates/compushady/src/groups.rs`, `crates/compushady/tests/groups.rs`
- Modify:
  - `crates/compushady/src/lib.rs` (`mod groups;`)
  - `crates/compushady/src/command_list.rs` (`struct CommandList`, `create_command_list`, `submit_with`, `begin_render_on`, `end_render`, `flush_pass`, fake tests)
  - `crates/compushady/src/render_pass.rs` (`PassCommand::Group`, `PassCommand::op`)
  - `crates/compushady/src/backend/mod.rs` (`GroupCmd`, `CommandListImpl::debug_group`)
  - `crates/compushady/src/backend/d3d12/command_list.rs` (`debug_group`, `split`)
  - `crates/compushady/src/backend/vulkan/command_list.rs`
  - `crates/compushady/src/backend/metal/command_list.rs` (`debug_group`, `begin`, `begin_render`, `render_op`)
  - `crates/compushady/src/backend/metal/rasterizer.rs` (`encode_pass`: encoder label)
  - `crates/compushady/src/backend/wgpu/command_list.rs`

**Interfaces:**
- Consumes (Task 1): `Lost::next_seq`, `CommandList::usable`. Consumes (Task 2): `CommandList.label`, Vulkan `Logical::debug_utils`, the `[groups: …]` suffix of the messenger.
- Produces (public): `CommandList::push_group(&mut self, name: &str)`, `CommandList::pop_group(&mut self) -> Result<()>`, `CommandList::marker(&mut self, name: &str)`.
- Produces (crate):
  - `groups::{GroupEvent, GroupLog, stored_name, stack_at, completed_at, MAX_GROUP_NAME}`;
  - `GroupLog::{push(seq, name), pop(seq) -> Result<()>, marker(seq, name), enter_pass(), leave_pass() -> Result<()>, check_closed() -> Result<()>, events() -> &[(u32, GroupEvent)]}`.
- Produces (backend): `pub enum GroupCmd<'a> { Push { name: &'a str, seq: u32 }, Pop { seq: u32 }, Marker { name: &'a str, seq: u32 } }`, `CommandListImpl::debug_group(&mut self, _cmd: GroupCmd<'_>) -> Result<()> { Ok(()) }`.

- [ ] **Step 1: Write the failing unit tests**

`crates/compushady/src/groups.rs` holds only these for now (Step 3 adds the code above them):

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> GroupLog {
        let mut g = GroupLog::default();
        g.push(1, "frame");
        g.push(2, "shadows");
        g.marker(3, "cascade 0 done");
        g.pop(4).unwrap();
        g.push(5, "lighting");
        g
    }

    #[test]
    fn names_are_kept_up_to_64_bytes_at_a_char_boundary() {
        assert_eq!(stored_name("short"), "short");
        let long = "é".repeat(40); // 80 bytes
        let s = stored_name(&long);
        assert!(s.len() <= MAX_GROUP_NAME && long.starts_with(&s) && s.len() == 64);
    }

    #[test]
    fn groups_nest_and_must_close() {
        let mut g = frame();
        let e = g.check_closed().unwrap_err();
        assert!(e.to_string().contains("frame > lighting"), "{e}");
        g.pop(6).unwrap();
        g.pop(7).unwrap();
        g.check_closed().unwrap();
        assert!(g.pop(8).is_err());
    }

    #[test]
    fn a_pass_closes_what_it_opens() {
        let mut g = GroupLog::default();
        g.push(1, "frame");
        g.enter_pass();
        assert!(g.pop(2).is_err(), "a group opened outside the pass");
        g.push(3, "draws");
        assert!(g.leave_pass().unwrap_err().to_string().contains("draws"));
        g.pop(4).unwrap();
        g.leave_pass().unwrap();
        g.pop(5).unwrap();
    }

    #[test]
    fn replay_gives_the_stack_and_the_last_completed() {
        let g = frame();
        assert_eq!(stack_at(g.events(), 0), Vec::<String>::new());
        assert_eq!(stack_at(g.events(), 2), ["frame", "shadows"]);
        assert_eq!(stack_at(g.events(), 5), ["frame", "lighting"]);
        assert_eq!(completed_at(g.events(), 2), None);
        assert_eq!(completed_at(g.events(), 3).as_deref(), Some("cascade 0 done"));
        assert_eq!(completed_at(g.events(), 4).as_deref(), Some("shadows"));
    }
}
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -j 8 -p compushady --lib groups`
Expected: compile errors (nothing defined).

- [ ] **Step 3: `groups.rs`**

Above the tests:

```rust
//! Debug groups and markers of a command list (spec 2026-11-28-timestamps-debugging-design §5):
//! the nesting rules, and the names kept for device-lost reports.

use crate::{Error, Result};

/// Bytes kept of each group or marker name.
pub(crate) const MAX_GROUP_NAME: usize = 64;

/// `name` cut to at most `MAX_GROUP_NAME` bytes, at a character boundary.
pub(crate) fn stored_name(name: &str) -> String {
    let mut end = name.len().min(MAX_GROUP_NAME);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    name[..end].to_string()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GroupEvent {
    Push(String),
    Pop,
    Marker(String),
}

/// The groups of one list: its events with their device-wide sequence numbers, the open stack,
/// and the depth at which the open render pass started.
#[derive(Default)]
pub(crate) struct GroupLog {
    events: Vec<(u32, GroupEvent)>,
    open: Vec<String>,
    pass_floor: Option<usize>,
}

impl GroupLog {
    pub(crate) fn push(&mut self, seq: u32, name: &str) {
        let name = stored_name(name);
        self.open.push(name.clone());
        self.events.push((seq, GroupEvent::Push(name)));
    }

    pub(crate) fn pop(&mut self, seq: u32) -> Result<()> {
        if self.open.len() <= self.pass_floor.unwrap_or(0) {
            return Err(Error::Value(if self.pass_floor.is_some() && !self.open.is_empty() {
                "pop_group inside a render pass of a group opened outside it".into()
            } else {
                "pop_group with no open debug group".into()
            }));
        }
        self.open.pop();
        self.events.push((seq, GroupEvent::Pop));
        Ok(())
    }

    pub(crate) fn marker(&mut self, seq: u32, name: &str) {
        self.events.push((seq, GroupEvent::Marker(stored_name(name))));
    }

    pub(crate) fn enter_pass(&mut self) {
        self.pass_floor = Some(self.open.len());
    }

    /// End of the pass: every group it opened is closed.
    pub(crate) fn leave_pass(&mut self) -> Result<()> {
        let floor = self.pass_floor.unwrap_or(0);
        if self.open.len() > floor {
            return Err(Error::Value(format!("end_render with debug groups opened in the pass still open: {}", self.open[floor..].join(" > "))));
        }
        self.pass_floor = None;
        Ok(())
    }

    /// At submit: groups don't span lists.
    pub(crate) fn check_closed(&self) -> Result<()> {
        if self.open.is_empty() {
            return Ok(());
        }
        Err(Error::Value(format!("submit of a command list with open debug groups: {}", self.open.join(" > "))))
    }

    pub(crate) fn events(&self) -> &[(u32, GroupEvent)] {
        &self.events
    }
}

/// The open groups after every event numbered up to `seq` (outermost first).
pub(crate) fn stack_at(events: &[(u32, GroupEvent)], seq: u32) -> Vec<String> {
    let mut stack = Vec::new();
    for (_, e) in events.iter().take_while(|(s, _)| *s <= seq) {
        match e {
            GroupEvent::Push(n) => stack.push(n.clone()),
            GroupEvent::Pop => {
                stack.pop();
            }
            GroupEvent::Marker(_) => {}
        }
    }
    stack
}

/// The last group popped, or marker passed, up to `seq` (Q11).
pub(crate) fn completed_at(events: &[(u32, GroupEvent)], seq: u32) -> Option<String> {
    let mut stack: Vec<&str> = Vec::new();
    let mut last = None;
    for (_, e) in events.iter().take_while(|(s, _)| *s <= seq) {
        match e {
            GroupEvent::Push(n) => stack.push(n),
            GroupEvent::Pop => last = stack.pop().map(str::to_string),
            GroupEvent::Marker(n) => last = Some(n.clone()),
        }
    }
    last
}
```

Add `mod groups;` to `lib.rs`.

- [ ] **Step 4: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib groups`
Expected: 4 passed.

- [ ] **Step 5: Write the failing device tests**

`crates/compushady/tests/groups.rs`:

```rust
//! Debug groups and markers (spec 2026-11-28-timestamps-debugging-design §5, §8 test 5).
mod debug_common;

use compushady::*;
use debug_common::*;

#[test]
fn balanced_groups_submit_and_one_shots_still_work() {
    for device in devices() {
        let Some((c, data)) = long_compute(&device, 4) else { return };
        let mut list = device.create_command_list().unwrap();
        list.set_label("frame 7");
        list.push_group("frame");
        list.push_group("shadows");
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.marker("cascade 0 done");
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.pop_group().unwrap();
        list.marker("between");
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // A one-shot call after a list with groups.
        c.dispatch(64, 1, 1, &[]).unwrap();
        assert_eq!(words_of(&device, &data).len(), 64 * 64);
        clean(&device);
    }
}

#[test]
fn unbalanced_lists_fail_at_submit_with_the_open_groups() {
    for device in devices() {
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.push_group("shadows");
        list.pop_group().unwrap();
        let e = device.submit(list).unwrap_err();
        assert!(matches!(&e, Error::Value(m) if m.contains("frame")), "{e}");
        let mut empty = device.create_command_list().unwrap();
        assert!(matches!(empty.pop_group(), Err(Error::Value(_))));
    }
}

#[test]
fn groups_inside_a_render_pass_close_inside_it() {
    for device in devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no render passes", device.backend());
            continue;
        }
        let target = device.create_texture(TextureDesc { width: 8, height: 8, format: Format::R8G8B8A8_UNORM, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
        list.push_group("opaque");
        list.marker("first draw");
        assert!(list.end_render().is_err(), "opaque is still open");
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
        assert!(list.pop_group().is_err(), "frame was opened outside the pass");
        list.push_group("opaque");
        list.pop_group().unwrap();
        list.end_render().unwrap();
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

#[test]
fn vulkan_validation_messages_name_the_groups() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.push_group("shadows");
        list.debug_validation_error(&b).unwrap();
        let messages = device.debug_messages();
        assert!(messages.iter().any(|m| m.contains("VUID-vkCmdFillBuffer-dstOffset-00025") && m.contains("frame > shadows")), "{messages:#?}");
    }
}
```

`RenderPassDesc`, `ColorTarget` and `Load` are step 2's types. Check their field names in `render_pass.rs` and adapt the literal if they differ.

- [ ] **Step 6: Core recording**

- **`command_list.rs`:**
  - `CommandList` gains `groups: GroupLog` (default at creation). Add:

  ```rust
      /// Open a debug group (capture tools, validation messages, device-lost reports). Groups
      /// nest and a list must close every group it opens; inside a render pass, a group opened
      /// there must close there. On a lost device or an unusable list, nothing is recorded (the
      /// next fallible call reports it).
      pub fn push_group(&mut self, name: &str) {
          if self.usable().is_err() {
              return;
          }
          let seq = self.device.lost.next_seq();
          self.groups.push(seq, name);
          let name = crate::groups::stored_name(name);
          self.group_cmd(seq, crate::groups::GroupEvent::Push(name));
      }

      /// Close the innermost debug group.
      pub fn pop_group(&mut self) -> Result<()> {
          self.usable()?;
          let seq = self.device.lost.next_seq();
          self.groups.pop(seq)?;
          self.group_cmd(seq, crate::groups::GroupEvent::Pop);
          Ok(())
      }

      /// A point marker.
      pub fn marker(&mut self, name: &str) {
          if self.usable().is_err() {
              return;
          }
          let seq = self.device.lost.next_seq();
          self.groups.marker(seq, name);
          self.group_cmd(seq, crate::groups::GroupEvent::Marker(crate::groups::stored_name(name)));
      }

      /// To the open pass's commands, or to the backend now (a failure poisons the list).
      fn group_cmd(&mut self, seq: u32, event: crate::groups::GroupEvent) {
          if let Some(pass) = self.pass.as_mut() {
              pass.commands.push(PassCommand::Group { seq, event });
              return;
          }
          if self.inner.debug_group(group_cmd(seq, &event)).is_err() {
              self.poisoned = true;
          }
      }
  ```

  - A free function:

  ```rust
  fn group_cmd(seq: u32, e: &crate::groups::GroupEvent) -> crate::backend::GroupCmd<'_> {
      match e {
          crate::groups::GroupEvent::Push(name) => crate::backend::GroupCmd::Push { name, seq },
          crate::groups::GroupEvent::Pop => crate::backend::GroupCmd::Pop { seq },
          crate::groups::GroupEvent::Marker(name) => crate::backend::GroupCmd::Marker { name, seq },
      }
  }
  ```

  - `begin_render_on` calls `self.groups.enter_pass()` after its checks, just before `self.pass = Some(..)`.
  - `end_render` calls `self.groups.leave_pass()?` before `self.pass.take()`. The pass stays open on that error, so the caller can still pop.
  - `flush_pass` sends groups to the backend:

  ```rust
          for c in &pass.commands {
              match c {
                  PassCommand::Group { seq, event } => self.inner.debug_group(group_cmd(*seq, event))?,
                  c => self.inner.record(c.op())?,
              }
          }
  ```

  - `submit_with` calls `list.groups.check_closed()?;` right after the open-pass check.
- **`render_pass.rs`:** `PassCommand` gains `Group { seq: u32, event: crate::groups::GroupEvent }`, and `op()` gets `Self::Group { .. } => unreachable!("flush_pass sends groups to debug_group")`.
- **`backend/mod.rs`:** add `GroupCmd` and the `debug_group` default listed under Interfaces.

- [ ] **Step 7: Backends**

- **D3D12** (`d3d12/command_list.rs`):

  ```rust
  /// PIX-readable event text: metadata 0 is a plain UTF-16 string (WINPIX_EVENT_UNICODE_VERSION).
  fn wide(name: &str) -> Vec<u16> {
      name.encode_utf16().chain([0]).collect()
  }

  fn begin_event(list: &ID3D12GraphicsCommandList, name: &str) {
      let w = wide(name);
      unsafe { list.BeginEvent(0, Some(w.as_ptr() as *const std::ffi::c_void), (w.len() * 2) as u32) };
  }
  ```

  - `D3d12CommandList` gains `groups: Vec<String>`. Add:

  ```rust
      fn debug_group(&mut self, cmd: crate::backend::GroupCmd<'_>) -> Result<()> {
          let list = self.list()?;
          match cmd {
              crate::backend::GroupCmd::Push { name, .. } => {
                  begin_event(&list, name);
                  self.groups.push(name.to_string());
              }
              crate::backend::GroupCmd::Pop { .. } => {
                  unsafe { list.EndEvent() };
                  self.groups.pop();
              }
              crate::backend::GroupCmd::Marker { name, .. } => {
                  let w = wide(name);
                  unsafe { list.SetMarker(0, Some(w.as_ptr() as *const std::ffi::c_void), (w.len() * 2) as u32) };
              }
          }
          Ok(())
      }
  ```

  - Group commands do not set `content`, so a segment holding only group commands is still dropped as empty.
  - `split()` (Q7): before `self.list.replace(next)`, call `EndEvent()` once per entry of `self.groups` on the closing list. After it, call `begin_event` on the new list for every entry, outermost first. A segment never ends inside a pass, so this never cuts a pass's groups.
- **Vulkan:**

  ```rust
      fn debug_group(&mut self, cmd: crate::backend::GroupCmd<'_>) -> Result<()> {
          self.flush_builds()?;
          let Some(du) = self.logical.debug_utils.clone() else { return Ok(()) };
          let cmdbuf = self.cmd()?;
          let label = |name: &str| std::ffi::CString::new(name.replace('\0', " ")).unwrap_or_default();
          unsafe {
              match cmd {
                  crate::backend::GroupCmd::Push { name, .. } => du.cmd_begin_debug_utils_label(cmdbuf, &vk::DebugUtilsLabelEXT::default().label_name(&label(name))),
                  crate::backend::GroupCmd::Pop { .. } => du.cmd_end_debug_utils_label(cmdbuf),
                  crate::backend::GroupCmd::Marker { name, .. } => du.cmd_insert_debug_utils_label(cmdbuf, &vk::DebugUtilsLabelEXT::default().label_name(&label(name))),
              }
          }
          Ok(())
      }
  ```

  `ash::ext::debug_utils::Device` is `Clone`; if it isn't, borrow it instead.
- **Metal** (Q6):
  - `MetalCommandList` gains `groups: Vec<String>`. The current encoder of a pass is `Encoder::Render(e)` in `self.open`. Add:

  ```rust
      fn debug_group(&mut self, cmd: crate::backend::GroupCmd<'_>) -> Result<()> {
          match cmd {
              crate::backend::GroupCmd::Push { name, .. } => {
                  let s = NSString::from_str(name);
                  match (&self.open, self.in_pass) {
                      (Some(Open { encoder: Encoder::Render(e), .. }), true) => e.pushDebugGroup(&s),
                      _ => {
                          self.close();
                          self.cb.pushDebugGroup(&s);
                      }
                  }
                  self.groups.push(name.to_string());
              }
              crate::backend::GroupCmd::Pop { .. } => {
                  match (&self.open, self.in_pass) {
                      (Some(Open { encoder: Encoder::Render(e), .. }), true) => e.popDebugGroup(),
                      _ => {
                          self.close();
                          self.cb.popDebugGroup();
                      }
                  }
                  self.groups.pop();
              }
              crate::backend::GroupCmd::Marker { name, .. } => {
                  let s = NSString::from_str(name);
                  match &self.open {
                      Some(Open { encoder: Encoder::Compute(e), .. }) => e.insertDebugSignpost(&s),
                      Some(Open { encoder: Encoder::Blit(e), .. }) => e.insertDebugSignpost(&s),
                      Some(Open { encoder: Encoder::Accel(e), .. }) => e.insertDebugSignpost(&s),
                      Some(Open { encoder: Encoder::Render(e), .. }) => e.insertDebugSignpost(&s),
                      None => {
                          self.cb.pushDebugGroup(&s);
                          self.cb.popDebugGroup();
                      }
                  }
              }
          }
          Ok(())
      }
  ```

  - Encoder labels: in `begin`, after creating the encoder, `setLabel(self.groups.last().map(|g| NSString::from_str(g)).as_deref())` on it. Do the same in `begin_render` and in `rasterizer.rs` `encode_pass`, which gains a `label: Option<&str>` parameter that `render_op` passes as `self.groups.last().map(String::as_str)`.
- **wgpu:**

  ```rust
      fn debug_group(&mut self, cmd: crate::backend::GroupCmd<'_>) -> Result<()> {
          if let Some(r) = self.render.as_mut() {
              match cmd {
                  crate::backend::GroupCmd::Push { name, .. } => r.push_debug_group(name),
                  crate::backend::GroupCmd::Pop { .. } => r.pop_debug_group(),
                  crate::backend::GroupCmd::Marker { name, .. } => r.insert_debug_marker(name),
              }
              return Ok(());
          }
          if let (crate::backend::GroupCmd::Marker { name, .. }, Some(p)) = (&cmd, self.pass.as_mut()) {
              p.insert_debug_marker(name);
              return Ok(());
          }
          let enc = self.encoder()?;
          match cmd {
              crate::backend::GroupCmd::Push { name, .. } => enc.push_debug_group(name),
              crate::backend::GroupCmd::Pop { .. } => enc.pop_debug_group(),
              crate::backend::GroupCmd::Marker { name, .. } => enc.insert_debug_marker(name),
          }
          Ok(())
      }
  ```

- [ ] **Step 8: Run the tests**

Run, after the GPU check:
- `cargo test -j 8 -p compushady --lib`
- `--test groups` on `d3d12`, `vulkan`, `wgpu` (dx12)
- `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --test groups -- --test-threads=1`
- the same with `d3d12`

Expected: all pass. The debug Vulkan run includes `vulkan_validation_messages_name_the_groups`, and the debug runs show no VUID or D3D12 error from the groups themselves.

- [ ] **Step 9: Commit**

```bash
git add -- crates/compushady/src/groups.rs crates/compushady/tests/groups.rs
git commit -m "Add debug groups and markers to command lists" -- crates/compushady/src crates/compushady/tests/groups.rs
```

- [ ] **Step 10: Full gate**

W, W2 (`NEW="--test device_lost --test labels --test groups"`), WASM, L, M. Expected: the baseline plus the new tests. On the Mac, `groups` passes on Metal under `MTL_DEBUG_LAYER=1`: an unbalanced command buffer group would raise there.

---

### Task 4: Timestamps on D3D12 and Vulkan

`TimestampQueries`, `Device::create_timestamps`, `Device::timestamp_period_ns`, `Capabilities::timestamps`, `CommandList::write_timestamp` and `resolve_timestamps` with the checks of spec §3.1 and Q2, on D3D12 and Vulkan. wgpu and Metal report `timestamps: false` until Tasks 5 and 6.

**Files:**
- Create: `crates/compushady/src/timestamps.rs`, `crates/compushady/tests/timestamps.rs`
- Modify:
  - `crates/compushady/src/lib.rs` (`mod timestamps;`, `pub use timestamps::TimestampQueries;`)
  - `crates/compushady/src/types.rs` (`Capabilities::timestamps`)
  - `crates/compushady/src/command_list.rs` (`run`, new `run_with`, `write_timestamp`, `resolve_timestamps`, submit-time commit of written slots)
  - `crates/compushady/src/backend/mod.rs` (`TimestampsImpl`, `DeviceImpl::{create_timestamps, timestamp_period_ns}`, `CommandListImpl::{write_timestamp, resolve_timestamps}`)
  - `crates/compushady/src/backend/d3d12/{mod,command_list}.rs`
  - `crates/compushady/src/backend/vulkan/{mod,command_list}.rs`
  - `crates/compushady/src/backend/metal/mod.rs` and `crates/compushady/src/backend/wgpu/mod.rs` (`timestamps: false` in their `Capabilities` literals; wgpu's uses `..Default::default()` and needs nothing)

**Interfaces:**
- Consumes (Task 1): `Device::alive`, `debug_common::{devices, clean, long_compute}`. Consumes (steps 1–2): `Access::CopyDst`, `Stages::TRANSFER`, `CommandList::{resource_use, keep, kept, not_in_pass, check_device}`.
- Produces (public):
  - `TimestampQueries` (`Clone`; `count()`);
  - `Device::create_timestamps(&self, count: u32) -> Result<TimestampQueries>`;
  - `Device::timestamp_period_ns(&self) -> f64`;
  - `Capabilities::timestamps: bool`;
  - `CommandList::write_timestamp(&mut self, queries: &TimestampQueries, index: u32) -> Result<()>`;
  - `CommandList::resolve_timestamps(&mut self, queries: &TimestampQueries, range: Range<u32>, buffer: &Buffer, offset: u64) -> Result<()>`.
- Produces (crate): `timestamps::{check_range, runs}`, `CommandList::run_with`.
- Produces (backend):
  - `pub trait TimestampsImpl: Any + Send + Sync { fn as_any(&self) -> &dyn Any; }`;
  - `DeviceImpl::create_timestamps(&self, count: u32) -> Result<Arc<dyn TimestampsImpl>>` (default `Unsupported`);
  - `DeviceImpl::timestamp_period_ns(&self) -> f64` (default `0.0`);
  - `CommandListImpl::write_timestamp(&mut self, q: &dyn TimestampsImpl, index: u32) -> Result<()>` (default `Unsupported`);
  - `CommandListImpl::resolve_timestamps(&mut self, q: &dyn TimestampsImpl, runs: &[(Range<u32>, bool)], dst: &dyn ResourceImpl, offset: u64) -> Result<()>` (default `Unsupported`). A run's slots go to `offset + 8 * (run.start - runs[0].0.start)`; `written == false` runs are zeroed.

- [ ] **Step 1: Write the failing unit tests**

`crates/compushady/src/timestamps.rs` holds only these for now:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_offsets_and_sizes_are_checked() {
        assert!(check_range(4, &(0..4), 0, 32).is_ok());
        assert!(check_range(4, &(1..3), 8, 24).is_ok());
        assert!(check_range(4, &(0..5), 0, 64).is_err(), "past the set");
        assert!(check_range(4, &(2..2), 0, 64).is_err(), "empty");
        assert!(check_range(4, &(0..2), 4, 64).is_err(), "offset not a multiple of 8");
        assert!(check_range(4, &(0..4), 8, 32).is_err(), "past the buffer");
    }

    #[test]
    fn runs_split_written_and_unwritten_slots() {
        let written = [true, true, false, true, false, false];
        assert_eq!(runs(0..6, |i| written[i as usize]), vec![(0..2, true), (2..3, false), (3..4, true), (4..6, false)]);
        assert_eq!(runs(2..4, |i| written[i as usize]), vec![(2..3, false), (3..4, true)]);
    }
}
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -j 8 -p compushady --lib timestamps`
Expected: compile errors.

- [ ] **Step 3: `timestamps.rs` and the API**

Above the tests:

```rust
//! GPU timestamps (spec 2026-11-28-timestamps-debugging-design §3).

use std::ops::Range;
use std::sync::{Arc, Mutex};

use crate::backend::TimestampsImpl;
use crate::{Device, Error, Result};

/// `count()` timestamp slots ([`Device::create_timestamps`]): written by
/// [`CommandList::write_timestamp`](crate::CommandList::write_timestamp), resolved into buffers
/// as little-endian u64 ticks ([`Device::timestamp_period_ns`] nanoseconds each).
#[derive(Clone)]
pub struct TimestampQueries {
    pub(crate) inner: Arc<dyn TimestampsImpl>,
    count: u32,
    pub(crate) device: Device,
    /// Slots a submitted list wrote (Q2).
    pub(crate) written: Arc<Mutex<Vec<bool>>>,
}

impl TimestampQueries {
    pub fn count(&self) -> u32 {
        self.count
    }
}

impl Device {
    /// `count` timestamp slots; `Error::Unsupported` without
    /// [`Capabilities::timestamps`](crate::Capabilities::timestamps).
    pub fn create_timestamps(&self, count: u32) -> Result<TimestampQueries> {
        self.alive()?;
        if !self.capabilities().timestamps {
            return Err(Error::Unsupported(format!("timestamps on this {} device", self.backend().name())));
        }
        if count == 0 {
            return Err(Error::Value("a TimestampQueries needs at least one slot".into()));
        }
        let inner = self.inner.create_timestamps(count)?;
        Ok(TimestampQueries { inner, count, device: self.clone(), written: Arc::new(Mutex::new(vec![false; count as usize])) })
    }

    /// Nanoseconds per tick of resolved timestamps.
    pub fn timestamp_period_ns(&self) -> f64 {
        self.inner.timestamp_period_ns()
    }
}

/// A resolve of slots `range` into `buffer_size` bytes at `offset` fits (spec §3.1).
pub(crate) fn check_range(count: u32, range: &Range<u32>, offset: u64, buffer_size: u64) -> Result<()> {
    if range.start >= range.end || range.end > count {
        return Err(Error::Value(format!("timestamp range {range:?} is empty or outside the {count} slots")));
    }
    if offset % 8 != 0 {
        return Err(Error::Value(format!("resolve offset {offset} is not a multiple of 8")));
    }
    let end = offset + 8 * (range.end - range.start) as u64;
    if end > buffer_size {
        return Err(Error::Value(format!("resolving {} slots at offset {offset} needs {end} bytes, the buffer has {buffer_size}", range.end - range.start)));
    }
    Ok(())
}

/// `range` cut into runs of slots that are all written or all not.
pub(crate) fn runs(range: Range<u32>, written: impl Fn(u32) -> bool) -> Vec<(Range<u32>, bool)> {
    let mut out: Vec<(Range<u32>, bool)> = Vec::new();
    for i in range {
        let w = written(i);
        match out.last_mut() {
            Some((r, last)) if *last == w && r.end == i => r.end = i + 1,
            _ => out.push((i..i + 1, w)),
        }
    }
    out
}
```

`types.rs`: `Capabilities` gains

```rust
    /// GPU timestamps ([`Device::create_timestamps`](crate::Device::create_timestamps)).
    pub timestamps: bool,
```

Then fix the full `Capabilities` literals: D3D12 and Vulkan get their value in Steps 6–7; Metal's gets `timestamps: false` (Task 6 replaces it). wgpu's literal ends with `..Default::default()`.

- [ ] **Step 4: Recording in the core**

`command_list.rs`:
- Generalise `run`:

```rust
    fn run(&mut self, uses: &[Use], fenced: bool, op: Op<'_>) -> Result<()> {
        self.run_with(uses, fenced, |inner| inner.record(op))
    }

    /// `run` with a backend call in place of an operation.
    fn run_with(&mut self, uses: &[Use], fenced: bool, call: impl FnOnce(&mut dyn CommandListImpl) -> Result<()>) -> Result<()> {
        let result = self.barriers_before(uses, fenced).and_then(|_| call(self.inner.as_mut()));
        match result {
            Ok(()) => {
                if fenced {
                    self.tracker.mark_unknown_after();
                }
                Ok(())
            }
            Err(e) => {
                self.poisoned = true;
                Err(e)
            }
        }
    }
```

  Delete `run_unchecked`; its body is now in `run_with`.
- `CommandList` gains `timestamps: Vec<ListTimestamps>`, with:

```rust
/// The slots one `TimestampQueries` was written in this list (committed at submit, Q2).
struct ListTimestamps {
    written: Arc<std::sync::Mutex<Vec<bool>>>,
    local: Vec<bool>,
}
```

- The methods:

```rust
    fn list_timestamps(&mut self, q: &crate::TimestampQueries) -> &mut ListTimestamps {
        let i = match self.timestamps.iter().position(|t| Arc::ptr_eq(&t.written, &q.written)) {
            Some(i) => i,
            None => {
                self.timestamps.push(ListTimestamps { written: q.written.clone(), local: vec![false; q.count() as usize] });
                if self.kept.insert(Arc::as_ptr(&q.inner) as *const () as usize) {
                    self.keep.push(keep(q.inner.clone()));
                }
                self.timestamps.len() - 1
            }
        };
        &mut self.timestamps[i]
    }

    /// Record a timestamp in slot `index`: when the work recorded before it has finished (and
    /// the work after it may start). Not inside a render pass. compushady adds no barrier for
    /// it; use them in pairs around passes (spec §3.1 "Precision").
    pub fn write_timestamp(&mut self, queries: &crate::TimestampQueries, index: u32) -> Result<()> {
        self.usable()?;
        self.not_in_pass("write_timestamp")?;
        self.check_device(&queries.device)?;
        if index >= queries.count() {
            return Err(Error::Value(format!("timestamp slot {index} is outside the {} slots", queries.count())));
        }
        self.list_timestamps(queries);
        if let Err(e) = self.inner.write_timestamp(queries.inner.as_ref(), index) {
            self.poisoned = true;
            return Err(e);
        }
        self.list_timestamps(queries).local[index as usize] = true;
        Ok(())
    }

    /// Write slots `range` as consecutive little-endian u64 ticks into `buffer` at `offset` (a
    /// multiple of 8). A slot that no earlier operation of this list wrote, and that no list
    /// submitted before this call wrote, resolves to 0 (a list submitted later does not count,
    /// even if it is submitted before this one). `buffer` can be of any heap type.
    pub fn resolve_timestamps(&mut self, queries: &crate::TimestampQueries, range: std::ops::Range<u32>, buffer: &Buffer, offset: u64) -> Result<()> {
        self.usable()?;
        self.not_in_pass("resolve_timestamps")?;
        self.check_device(&queries.device)?;
        self.check_device(&buffer.device)?;
        if !buffer.info().is_buffer() || buffer.inner.is_view() {
            return Err(Error::Value("resolve_timestamps writes into a Buffer".into()));
        }
        crate::timestamps::check_range(queries.count(), &range, offset, buffer.size())?;
        let committed = queries.written.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let local = self.list_timestamps(queries).local.clone();
        let runs = crate::timestamps::runs(range, |i| committed[i as usize] || local[i as usize]);
        let mut uses = Vec::new();
        self.resource_use(&mut uses, buffer, Access::CopyDst, Stages::TRANSFER)?;
        let q = queries.inner.clone();
        self.run_with(&uses, false, |inner| inner.resolve_timestamps(q.as_ref(), &runs, buffer.inner.as_ref(), offset))
    }
```

- In `submit_with`, destructure `timestamps` with the rest. After `accel.commit();`, mark the written slots:

```rust
            for t in &timestamps {
                let mut w = t.written.lock().unwrap_or_else(|e| e.into_inner());
                for (slot, local) in w.iter_mut().zip(&t.local) {
                    *slot |= *local;
                }
            }
```

- [ ] **Step 5: Write the failing device tests**

`crates/compushady/tests/timestamps.rs`:

```rust
//! Timestamps (spec 2026-11-28-timestamps-debugging-design §3, §8 tests 1 and 3).
mod debug_common;

use compushady::*;
use debug_common::*;

/// Devices with timestamps; says why others are skipped.
fn ts_devices() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            if !d.capabilities().timestamps {
                assert!(matches!(d.create_timestamps(2), Err(Error::Unsupported(_))));
                println!("skipped: {:?} has no timestamps", d.backend());
            }
            d.capabilities().timestamps
        })
        .collect()
}

fn ticks(device: &Device, rb: &Buffer) -> Vec<u64> {
    let _ = device;
    rb.readback(0, 0).unwrap().chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn timestamps_measure_a_long_dispatch_and_an_empty_pass() {
    for device in ts_devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 20) else { return };
        let period = device.timestamp_period_ns();
        assert!(period > 0.0, "{:?} period {period}", device.backend());
        let q = device.create_timestamps(6).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 48, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        if device.capabilities().rasterizer {
            let target = device.create_texture(TextureDesc { width: 8, height: 8, format: Format::R8G8B8A8_UNORM, ..Default::default() }).unwrap();
            list.write_timestamp(&q, 2).unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
            assert!(matches!(list.write_timestamp(&q, 4), Err(Error::Value(_))), "inside a pass");
            assert!(matches!(list.resolve_timestamps(&q, 0..2, &rb, 0), Err(Error::Value(_))), "inside a pass");
            list.end_render().unwrap();
            list.write_timestamp(&q, 3).unwrap();
        } else {
            list.write_timestamp(&q, 2).unwrap();
            list.write_timestamp(&q, 3).unwrap();
        }
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.resolve_timestamps(&q, 0..6, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let t = ticks(&device, &rb);
        let b = device.backend();
        assert!(t[0] < t[1] && t[1] <= t[2] && t[2] <= t[3], "{b:?} not increasing: {t:?}");
        let long_ms = (t[1] - t[0]) as f64 * period / 1e6;
        assert!((0.5..1000.0).contains(&long_ms), "{b:?} long dispatch took {long_ms} ms");
        assert!(t[3] - t[2] < t[1] - t[0], "{b:?} the empty pair is not shorter: {t:?}");
        assert_eq!(&t[4..], &[0, 0], "{b:?} never written");
        println!("{b:?}: long dispatch {long_ms:.3} ms, empty pass {:.3} ms", (t[3] - t[2]) as f64 * period / 1e6);
        clean(&device);
    }
}

#[test]
fn resolve_rules() {
    for device in ts_devices() {
        let q = device.create_timestamps(4).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        // Validation.
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.write_timestamp(&q, 4), Err(Error::Value(_))));
        assert!(matches!(list.resolve_timestamps(&q, 0..5, &rb, 0), Err(Error::Value(_))));
        assert!(matches!(list.resolve_timestamps(&q, 0..2, &rb, 4), Err(Error::Value(_))));
        assert!(matches!(list.resolve_timestamps(&q, 0..4, &rb, 40), Err(Error::Value(_))));
        // A slot written in a first list, written again in a second: the newer value.
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 0..4, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let first = ticks(&device, &rb);
        assert_eq!((first[0], first[2], first[3]), (0, 0, 0), "never written: {first:?}");
        assert_ne!(first[1], 0);
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 1..2, &gpu, 8).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // A later list resolves the slot the earlier one wrote (into a Default buffer, copied back).
        let mut list = device.create_command_list().unwrap();
        list.resolve_timestamps(&q, 0..2, &rb, 16).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let second = ticks(&device, &rb);
        assert!(second[3] > first[1], "{:?}: the rewrite resolves to the newer value: {first:?} then {second:?}", device.backend());
        assert_eq!(second[2], 0);
        let copied: Vec<u64> = words_of(&device, &gpu).chunks(2).map(|w| u64::from_le_bytes([w[0], w[1]].concat().try_into().unwrap())).collect();
        assert_eq!(copied[1], second[3], "the Default buffer got the same value");
        clean(&device);
    }
}
```

`words_of` returns `Vec<[u8; 4]>`; the concatenation above turns pairs of words into u64s.

- [ ] **Step 6: D3D12**

- **`d3d12/mod.rs`:**
  - `Capabilities.timestamps: self.logical().is_ok()`.
  - `timestamp_period_ns`: `self.logical().ok().and_then(|l| unsafe { l.queue.GetTimestampFrequency() }.ok()).map_or(0.0, |f| 1e9 / f as f64)`.
  - The query heap:

  ```rust
  pub(crate) struct D3d12Timestamps {
      pub(crate) heap: ID3D12QueryHeap,
  }
  unsafe impl Send for D3d12Timestamps {}
  unsafe impl Sync for D3d12Timestamps {}
  impl super::TimestampsImpl for D3d12Timestamps {
      fn as_any(&self) -> &dyn std::any::Any {
          self
      }
  }
  ```

  - `create_timestamps`:

  ```rust
      fn create_timestamps(&self, count: u32) -> Result<Arc<dyn super::TimestampsImpl>> {
          let l = self.logical()?;
          let mut heap: Option<ID3D12QueryHeap> = None;
          unsafe { l.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap) }.map_err(hr("Unable to create a timestamp query heap"))?;
          Ok(Arc::new(D3d12Timestamps { heap: heap.ok_or_else(|| Error::Backend("Unable to create a timestamp query heap".into()))? }))
      }
  ```

- **`d3d12/command_list.rs`:**

  ```rust
      fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
          let heap = &q.as_any().downcast_ref::<super::D3d12Timestamps>().ok_or_else(|| Error::Value("Expected d3d12 timestamps".into()))?.heap;
          unsafe { self.list()?.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, index) };
          self.content = true;
          Ok(())
      }

      fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[(std::ops::Range<u32>, bool)], dst: &dyn ResourceImpl, offset: u64) -> Result<()> {
          let heap = &q.as_any().downcast_ref::<super::D3d12Timestamps>().ok_or_else(|| Error::Value("Expected d3d12 timestamps".into()))?.heap;
          let dst = resource(dst)?;
          let list = self.list()?;
          let first = runs.first().map_or(0, |(r, _)| r.start);
          for (r, written) in runs {
              let at = offset + 8 * (r.start - first) as u64;
              if *written {
                  unsafe { list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, r.start, r.end - r.start, &dst.resource, at) };
              } else {
                  // COPY_DEST, as the tracker left the destination (Q2).
                  let list2: ID3D12GraphicsCommandList2 = list.cast().map_err(|_| Error::Unsupported("WriteBufferImmediate (ID3D12GraphicsCommandList2)".into()))?;
                  let base = unsafe { dst.resource.GetGPUVirtualAddress() } + at;
                  let words: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = (0..2 * (r.end - r.start) as u64).map(|k| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: base + 4 * k, Value: 0 }).collect();
                  unsafe { list2.WriteBufferImmediate(words.len() as u32, words.as_ptr(), None) };
              }
          }
          self.content = true;
          Ok(())
      }
  ```

  If the debug layer refuses `WriteBufferImmediate` on a destination in COPY_DEST, report it: don't switch the zero fill to another method without saying so.

- [ ] **Step 7: Vulkan**

- **`vulkan/mod.rs`, `create_logical`:** read

  ```rust
            let props = i.get_physical_device_properties(self.physical);
            let timestamps = props.limits.timestamp_compute_and_graphics != 0 && families[family as usize].timestamp_valid_bits > 0;
  ```

  and store `timestamps: bool` and `timestamp_period: f32` (`props.limits.timestamp_period`) in `Logical`.
- **`capabilities()`:** `timestamps: l.as_ref().is_some_and(|l| l.timestamps)`.
- **`timestamp_period_ns`:** `self.logical().map_or(0.0, |l| l.timestamp_period as f64)`.
- **The query pool:**

  ```rust
  pub(crate) struct VulkanTimestamps {
      logical: Arc<Logical>,
      pub(crate) pool: vk::QueryPool,
  }
  impl Drop for VulkanTimestamps {
      fn drop(&mut self) {
          // Lists and fences keep this object alive until their work is done.
          unsafe { self.logical.device.destroy_query_pool(self.pool, None) };
      }
  }
  impl super::TimestampsImpl for VulkanTimestamps {
      fn as_any(&self) -> &dyn std::any::Any {
          self
      }
  }
  ```

  - `create_timestamps` creates it with `vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count)`, and names nothing.
  - The core keeps the `Arc` in the list's `keep`, which moves to the `Fence`, so the pool outlives the work.
- **`vulkan/command_list.rs`** (Q3):

  ```rust
      fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
          self.flush_builds()?;
          let pool = timestamps(q)?;
          let cmd = self.cmd()?;
          let d = &self.logical.device;
          // Reset right before every write: the caller never resets, and the slot is available
          // again for any later copy of the same queue (query commands run in submission order).
          unsafe {
              d.cmd_reset_query_pool(cmd, pool, index, 1);
              d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, index);
          }
          Ok(())
      }

      fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[(std::ops::Range<u32>, bool)], dst: &dyn ResourceImpl, offset: u64) -> Result<()> {
          self.flush_builds()?;
          let pool = timestamps(q)?;
          let buffer = resource(dst)?.buffer().ok_or_else(|| Error::Value("resolve_timestamps writes into a Buffer".into()))?;
          let cmd = self.cmd()?;
          let d = &self.logical.device;
          let first = runs.first().map_or(0, |(r, _)| r.start);
          for (r, written) in runs {
              let at = offset + 8 * (r.start - first) as u64;
              let n = r.end - r.start;
              unsafe {
                  if *written {
                      d.cmd_copy_query_pool_results(cmd, pool, r.start, n, buffer, at, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
                  } else {
                      d.cmd_fill_buffer(cmd, buffer, at, 8 * n as u64, 0);
                  }
              }
          }
          Ok(())
      }
  ```

  with

  ```rust
  fn timestamps(q: &dyn crate::backend::TimestampsImpl) -> Result<vk::QueryPool> {
      Ok(q.as_any().downcast_ref::<super::VulkanTimestamps>().ok_or_else(|| Error::Value("Expected vulkan timestamps".into()))?.pool)
  }
  ```

  `vkCmdResetQueryPool` must be outside a render pass, which the core guarantees.

- [ ] **Step 8: Run the tests**

Run, after the GPU check:
- `cargo test -j 8 -p compushady --lib timestamps`
- `--test timestamps` on `d3d12`, `vulkan` and `wgpu` (dx12: prints "skipped")
- `COMPUSHADY_TEST_DEBUG=1` runs of `--test timestamps` on `d3d12` and `vulkan`

Expected:
- D3D12 and Vulkan pass and print a long dispatch between 0.5 and 1000 ms (about 2 ms on the RTX 3070);
- no VUID, SYNC-HAZARD or D3D12 error in the debug runs;
- wgpu prints "skipped".

- [ ] **Step 9: Commit**

```bash
git add -- crates/compushady/src/timestamps.rs crates/compushady/tests/timestamps.rs
git commit -m "Add GPU timestamps on D3D12 and Vulkan" -- crates/compushady/src crates/compushady/tests/timestamps.rs
```

- [ ] **Step 10: Full gate**

W, W2 (`NEW="--test device_lost --test labels --test groups --test timestamps"`), WASM, L, M. Expected:
- Linux Vulkan runs `timestamps` for real;
- Mac Vulkan (MoltenVK) runs it when MoltenVK reports `timestampComputeAndGraphics`, and skips it otherwise;
- Mac Metal skips it until Task 6.

---

### Task 5: Timestamps on wgpu

**Files:**
- Modify: `crates/compushady/src/backend/wgpu/mod.rs` (`open`, `capabilities`, `create_timestamps`, `timestamp_period_ns`), `crates/compushady/src/backend/wgpu/command_list.rs`
- Test: `crates/compushady/tests/timestamps.rs` (unchanged; it now runs on wgpu)

**Interfaces:**
- Consumes (Task 4): `TimestampsImpl`, the `CommandListImpl::{write_timestamp, resolve_timestamps}` contract (runs, zeroing), `tests/timestamps.rs`.
- Produces: `WgpuTimestamps { set: wgpu::QuerySet, resolve: wgpu::Buffer, count: u32 }`.

- [ ] **Step 1: Confirm the test is skipped**

Run, after the GPU check: `WGPU_BACKEND=dx12 COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady --test timestamps -- --test-threads=1`
Expected: "skipped: Wgpu has no timestamps" twice. That is the failing state: on DX12 and Vulkan adapters the capability should be true.

- [ ] **Step 2: Request the features and report the capability**

- In `open`, `wanted` gains `| wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS`.
- In `capabilities`: `timestamps: self.adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)`. In browsers the second one is never there (Q16).
- `timestamp_period_ns`: `self.gpu().map_or(0.0, |g| g.queue.get_timestamp_period() as f64)`.

- [ ] **Step 3: The query set and its resolve buffer**

```rust
pub(crate) struct WgpuTimestamps {
    pub(crate) set: wgpu::QuerySet,
    /// `resolve_query_set` needs a QUERY_RESOLVE buffer at a 256-byte-aligned offset: runs resolve
    /// here at offset 0, then copy to the destination (Q16).
    pub(crate) resolve: wgpu::Buffer,
}
impl super::TimestampsImpl for WgpuTimestamps {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
```

`create_timestamps`:

```rust
    fn create_timestamps(&self, count: u32) -> Result<Arc<dyn super::TimestampsImpl>> {
        let gpu = self.gpu()?;
        let set = gpu.checked(|| gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count })).map_err(|e| Error::Backend(e.to_string()))?;
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8 * count as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        Ok(Arc::new(WgpuTimestamps { set, resolve }))
    }
```

(`gpu.checked` is the error-scope helper the buffer creation uses; check its signature.)

- [ ] **Step 4: Recording**

`wgpu/command_list.rs`:

```rust
fn timestamps(q: &dyn crate::backend::TimestampsImpl) -> Result<&super::WgpuTimestamps> {
    q.as_any().downcast_ref::<super::WgpuTimestamps>().ok_or_else(|| Error::Value("Expected wgpu timestamps".into()))
}

    fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
        let t = timestamps(q)?;
        self.encoder()?.write_timestamp(&t.set, index);
        Ok(())
    }

    fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[(std::ops::Range<u32>, bool)], dst: &dyn ResourceImpl, offset: u64) -> Result<()> {
        let t = timestamps(q)?;
        let dst = super::as_wgpu(dst)?.buffer().ok_or_else(|| Error::Value("resolve_timestamps writes into a Buffer".into()))?.clone();
        let enc = self.encoder()?;
        let first = runs.first().map_or(0, |(r, _)| r.start);
        for (r, written) in runs {
            let at = offset + 8 * (r.start - first) as u64;
            let size = 8 * (r.end - r.start) as u64;
            if *written {
                enc.resolve_query_set(&t.set, r.clone(), &t.resolve, 0);
                enc.copy_buffer_to_buffer(&t.resolve, 0, &dst, at, size);
            } else {
                enc.clear_buffer(&dst, at, Some(size));
            }
        }
        Ok(())
    }
```

`as_wgpu` and `WgpuResource::buffer` exist in `wgpu/mod.rs`; make `buffer` `pub(crate)` if it is private.

- [ ] **Step 5: Run the tests**

Run, after the GPU check: `--test timestamps` with `WGPU_BACKEND=dx12` and `WGPU_BACKEND=vulkan` (`COMPUSHADY_TEST_BACKEND=wgpu`).
Expected: both tests pass on both. `debug_messages()` empty: `clean` checks it.

- [ ] **Step 6: Commit**

```bash
git commit -m "Add GPU timestamps on wgpu" -- crates/compushady/src/backend/wgpu
```

- [ ] **Step 7: Full gate**

W, W2 (as Task 4), WASM, L, M. Expected:
- Linux wgpu runs `timestamps`;
- Mac wgpu over Metal skips it (no timestamps inside encoders on Apple silicon);
- WASM builds with 0 warnings.

---

### Task 6: Timestamps on Metal

Encoder-boundary sampling as spec §3.3 describes and Q5 settles. The tick period comes from CPU/GPU correlation (Q18), and the hidden `CommandList::encoder_count` checks the encoder rules (spec §8 test 2).

**Files:**
- Create: `crates/compushady/src/backend/metal/timestamps.rs`
- Modify:
  - `crates/compushady/src/backend/metal/mod.rs` (`mod timestamps;`, `struct Gpu`, `MetalDevice::new`, `capabilities`, `create_timestamps`, `timestamp_period_ns`)
  - `crates/compushady/src/backend/metal/command_list.rs` (`struct MetalCommandList`, `begin`, `begin_render`, `render_op`, `submit`, `write_timestamp`, `resolve_timestamps`, `debug_encoder_count`)
  - `crates/compushady/src/backend/metal/rasterizer.rs` (`encode_pass` takes the sample attachment)
  - `crates/compushady/src/backend/mod.rs` (`CommandListImpl::debug_encoder_count`)
  - `crates/compushady/src/command_list.rs` (`CommandList::encoder_count`)
  - `crates/compushady/tests/timestamps.rs` (test 2)

**Interfaces:**
- Consumes (Task 4): `TimestampsImpl`, the resolve contract, `tests/timestamps.rs`.
- Produces:
  - `#[doc(hidden)] CommandList::encoder_count(&self) -> usize`;
  - `CommandListImpl::debug_encoder_count(&self) -> usize { 0 }`;
  - Metal: `MetalTimestamps { store: Retained<ProtocolObject<dyn MTLBuffer>>, count: u32 }` and `ListSamples`, with:
    - `start_end(&mut self, gpu: &Gpu) -> Result<Option<Attachment>>`;
    - `map(store, slot, sample)`;
    - `pending_start`;
    - `seen`;
    - `flush(cb) -> Result<()>`.

- [ ] **Step 1: Write the failing test**

Append to `crates/compushady/tests/timestamps.rs`:

```rust
/// Spec §8 test 2: where timestamps fall on Apple silicon's encoder boundaries.
#[test]
fn metal_encoder_boundaries() {
    for device in ts_devices() {
        if device.backend() != BackendKind::Metal {
            continue;
        }
        let Some((c, _data)) = long_compute(&device, 4) else { return };
        let q = device.create_timestamps(4).unwrap();
        // Two dispatches with a timestamp between them: two encoders.
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        assert_eq!(list.encoder_count(), 2);
        device.submit(list).unwrap().wait().unwrap();
        // A list of timestamps only: one blit encoder.
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        assert_eq!(list.encoder_count(), 1);
        device.submit(list).unwrap().wait().unwrap();
        // A timestamp at the start of a list rides on the first encoder's start: no extra encoder.
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 2).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 3).unwrap();
        assert_eq!(list.encoder_count(), 1);
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        list.resolve_timestamps(&q, 2..4, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let t = ticks(&device, &rb);
        assert!(t[0] != 0 && t[0] != u64::MAX && t[0] < t[1], "{t:?}");
    }
}
```

The list made only of timestamps counts its blit encoder when the second `write_timestamp` opens it (Q5), so the count is 1 before submit.

- [ ] **Step 2: Run it on the Mac to see it fail**

The Mac gets sources only from a commit (Global Constraints). Commit the test by path:

```bash
git commit -m "Test Metal encoder boundaries for timestamps" -- crates/compushady/tests/timestamps.rs
```

Then archive `HEAD` to the Mac and run `COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --test timestamps -- --test-threads=1`.
Expected: compile error, because `encoder_count` doesn't exist. (Windows and Linux would not compile this commit either. That is acceptable for this one intermediate commit; Step 8 restores the build.)

- [ ] **Step 3: Capability, store and period**

- **`metal/timestamps.rs`:**

```rust
//! Timestamps on Metal (spec §3.3, Q5): samples at encoder boundaries into per-list private
//! counter sample buffers, resolved into each TimestampQueries' store buffer.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;

use super::Gpu;
use crate::{Error, Result};

/// Samples per counter sample buffer of a list.
const SAMPLES_PER_BUFFER: u32 = 1024;
/// `MTLCounterDontSample`.
pub(crate) const DONT_SAMPLE: usize = usize::MAX;

pub(crate) struct MetalTimestamps {
    /// `count * 8` bytes, private: the resolved ticks of every slot written by a submitted list.
    pub(crate) store: Retained<ProtocolObject<dyn MTLBuffer>>,
}
unsafe impl Send for MetalTimestamps {}
unsafe impl Sync for MetalTimestamps {}
impl crate::backend::TimestampsImpl for MetalTimestamps {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The timestamp counter set of the device, if it samples at stage boundaries.
pub(crate) fn timestamp_set(device: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
    if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
        return None;
    }
    let sets = device.counterSets()?;
    let wanted = unsafe { MTLCommonCounterSetTimestamp };
    sets.iter().find(|s| &*s.name() == wanted)
}

/// Where an encoder samples: one buffer, its start and end indices (`DONT_SAMPLE` for none).
pub(crate) struct Attachment {
    pub buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub start: usize,
    pub end: usize,
}

/// The samples of one list.
#[derive(Default)]
pub(crate) struct ListSamples {
    buffers: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    /// Next free sample of the last buffer.
    next: u32,
    /// The list wrote a timestamp: every encoder from now on carries an end sample.
    pub seen: bool,
    /// A timestamp waiting for the next encoder's start sample: (store, slot).
    pub pending_start: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u32)>,
    /// Samples taken for slots and not yet resolved into their store: (store, slot, buffer index, sample).
    mapped: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, u32, usize, u32)>,
}

impl ListSamples {
    /// Two consecutive samples in one buffer (a new buffer when the last one is full).
    fn alloc(&mut self, gpu: &Gpu, n: u32) -> Result<(usize, u32)> {
        if self.buffers.is_empty() || self.next + n > SAMPLES_PER_BUFFER {
            let set = gpu.timestamp_set.as_ref().ok_or_else(|| Error::Unsupported("timestamps on this Metal device".into()))?;
            let desc = MTLCounterSampleBufferDescriptor::new();
            desc.setCounterSet(Some(set));
            desc.setStorageMode(MTLStorageMode::Private);
            unsafe { desc.setSampleCount(SAMPLES_PER_BUFFER as usize) };
            let buffer = gpu.device.newCounterSampleBufferWithDescriptor_error(&desc).map_err(|e| Error::Backend(format!("unable to create a Metal counter sample buffer: {}", e.localizedDescription())))?;
            self.buffers.push(buffer);
            self.next = 0;
        }
        let first = self.next;
        self.next += n;
        Ok((self.buffers.len() - 1, first))
    }

    /// The samples of an encoder about to open: the pending timestamp at its start, a
    /// speculative end once the list has seen a timestamp. `None` when it samples nothing.
    pub(crate) fn start_end(&mut self, gpu: &Gpu) -> Result<Option<(Attachment, Option<(usize, u32)>)>> {
        let start = self.pending_start.take();
        if start.is_none() && !self.seen {
            return Ok(None);
        }
        let (b, first) = self.alloc(gpu, 2)?;
        let start_index = match start {
            Some((store, slot)) => {
                self.mapped.push((store, slot, b, first));
                first as usize
            }
            None => DONT_SAMPLE,
        };
        let end = self.seen.then_some((b, first + 1));
        let a = Attachment { buffer: self.buffers[b].clone(), start: start_index, end: end.map_or(DONT_SAMPLE, |(_, s)| s as usize) };
        Ok(Some((a, end)))
    }

    pub(crate) fn map(&mut self, store: Retained<ProtocolObject<dyn MTLBuffer>>, slot: u32, sample: (usize, u32)) {
        self.mapped.push((store, slot, sample.0, sample.1));
    }

    /// Resolve every mapped sample into its store (a blit encoder of its own).
    pub(crate) fn flush(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
        if self.mapped.is_empty() {
            return Ok(());
        }
        let enc = cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
        for (store, slot, b, sample) in self.mapped.drain(..) {
            unsafe { enc.resolveCounters_inRange_destinationBuffer_destinationOffset(&self.buffers[b], NSRange::new(sample as usize, 1), &store, 8 * slot as usize) };
        }
        enc.endEncoding();
        Ok(())
    }

    /// The sample buffers, kept alive until the command buffer completes.
    pub(crate) fn take_buffers(&mut self) -> Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
        std::mem::take(&mut self.buffers)
    }
}

/// CPU/GPU timestamp correlation (Q18).
pub(crate) struct Correlation {
    cpu: u64,
    gpu: u64,
    at: std::time::Instant,
    period: f64,
}

pub(crate) fn sample(device: &ProtocolObject<dyn MTLDevice>) -> (u64, u64) {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    unsafe { device.sampleTimestamps_gpuTimestamp(std::ptr::NonNull::from(&mut cpu), std::ptr::NonNull::from(&mut gpu)) };
    (cpu, gpu)
}

impl Correlation {
    pub(crate) fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        let (cpu, gpu) = sample(device);
        Self { cpu, gpu, at: std::time::Instant::now(), period: 0.0 }
    }

    /// Nanoseconds per GPU tick: a second pair at least 1 ms after the first, then a new pair
    /// whenever the last is more than a second old.
    pub(crate) fn period(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> f64 {
        let elapsed = self.at.elapsed();
        if self.period != 0.0 && elapsed < std::time::Duration::from_secs(1) {
            return self.period;
        }
        if elapsed < std::time::Duration::from_millis(1) {
            std::thread::sleep(std::time::Duration::from_millis(1) - elapsed);
        }
        let (cpu, gpu) = sample(device);
        if gpu > self.gpu && cpu > self.cpu {
            self.period = (cpu - self.cpu) as f64 / (gpu - self.gpu) as f64;
        }
        *self = Self { cpu, gpu, at: std::time::Instant::now(), period: self.period };
        self.period
    }
}
```

- **`metal/mod.rs`:**
  - `Gpu` gains `pub timestamp_set: Option<Retained<ProtocolObject<dyn MTLCounterSet>>>` (from `timestamps::timestamp_set(&device)` in `MetalDevice::new`) and `pub correlation: Mutex<timestamps::Correlation>`.
  - `capabilities`: `timestamps: self.gpu.timestamp_set.is_some()`.
  - `timestamp_period_ns`: `self.gpu.correlation.lock().unwrap().period(&self.gpu.device)`.
  - `create_timestamps`: `newBufferWithLength_options(8 * count as usize, MTLResourceOptions::StorageModePrivate)` wrapped in `MetalTimestamps`.

- [ ] **Step 4: Sampling in the command list**

`metal/command_list.rs`:
- `MetalCommandList` gains `samples: timestamps::ListSamples` and `encoders: usize`.
- `Open` gains `end: Option<(usize, u32)>`: the speculative end sample of the encoder.
- In `begin`, each kind is created from a pass descriptor when `self.samples.start_end(&self.gpu)?` returns an attachment, and with the plain call otherwise:

```rust
        let samples = self.samples.start_end(&self.gpu)?;
        let encoder = match kind {
            Kind::Compute => {
                let e = match &samples {
                    Some((a, _)) => {
                        let d = MTLComputePassDescriptor::new();
                        let s = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
                        s.setSampleBuffer(Some(&a.buffer));
                        unsafe { s.setStartOfEncoderSampleIndex(a.start) };
                        unsafe { s.setEndOfEncoderSampleIndex(a.end) };
                        self.cb.computeCommandEncoderWithDescriptor(&d)
                    }
                    None => self.cb.computeCommandEncoder(),
                }
                .ok_or_else(|| Error::Backend("unable to create a Metal compute encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Encoder::Compute(e)
            }
            Kind::Blit => {
                let e = match &samples {
                    Some((a, _)) => {
                        let d = MTLBlitPassDescriptor::new();
                        let s = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
                        s.setSampleBuffer(Some(&a.buffer));
                        unsafe { s.setStartOfEncoderSampleIndex(a.start) };
                        unsafe { s.setEndOfEncoderSampleIndex(a.end) };
                        self.cb.blitCommandEncoderWithDescriptor(&d)
                    }
                    None => self.cb.blitCommandEncoder(),
                }
                .ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Encoder::Blit(e)
            }
            Kind::Accel => {
                let e = match &samples {
                    Some((a, _)) => {
                        let d = MTLAccelerationStructurePassDescriptor::new();
                        let s = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
                        s.setSampleBuffer(Some(&a.buffer));
                        unsafe { s.setStartOfEncoderSampleIndex(a.start) };
                        unsafe { s.setEndOfEncoderSampleIndex(a.end) };
                        self.cb.accelerationStructureCommandEncoderWithDescriptor(&d)
                    }
                    None => self.cb.accelerationStructureCommandEncoder(),
                }
                .ok_or_else(|| Error::Backend("unable to create a Metal acceleration structure encoder".into()))?;
                if touches {
                    e.waitForFence(fence);
                }
                Encoder::Accel(e)
            }
            Kind::Render => return Err(Error::Backend("render encoders open with a render pass".into())),
        };
        self.encoders += 1;
        self.open = Some(Open { encoder, waited: touches, touched: false, end: samples.and_then(|(_, end)| end) });
```

  `accelerationStructureCommandEncoderWithDescriptor` may return the encoder without an `Option` in objc2-metal 0.3.2; drop the `ok_or_else` there if so.
- Render encoders get the attachment from a helper:

```rust
/// A render pass descriptor samples at the start of its vertex stage and the end of its
/// fragment stage.
fn sample_render(rpd: &MTLRenderPassDescriptor, a: &timestamps::Attachment) {
    let s = unsafe { rpd.sampleBufferAttachments().objectAtIndexedSubscript(0) };
    s.setSampleBuffer(Some(&a.buffer));
    unsafe {
        s.setStartOfVertexSampleIndex(a.start);
        s.setEndOfVertexSampleIndex(timestamps::DONT_SAMPLE);
        s.setStartOfFragmentSampleIndex(timestamps::DONT_SAMPLE);
        s.setEndOfFragmentSampleIndex(a.end);
    }
}
```

  - It is used in `begin_render` (before `renderCommandEncoderWithDescriptor`) and in `rasterizer.rs` `encode_pass`, which gains a parameter `samples: Option<&timestamps::Attachment>` that `render_op` passes from `self.samples.start_end(&self.gpu)?`.
  - `begin_render` stores the end sample in its `Open`. `render_op` closes its encoder inside `encode_pass`, so a `write_timestamp` right after it has no open encoder: `render_op` records the end sample in a new field `last_end: Option<(usize, u32)>`, which `write_timestamp` checks like `Open::end`.
  - `begin_render` and `render_op` add 1 to `self.encoders`.
- The backend methods:

```rust
    fn write_timestamp(&mut self, q: &dyn crate::backend::TimestampsImpl, index: u32) -> Result<()> {
        let store = q.as_any().downcast_ref::<super::timestamps::MetalTimestamps>().ok_or_else(|| Error::Value("Expected metal timestamps".into()))?.store.clone();
        self.samples.seen = true;
        // The open encoder's speculative end sample, or that of the encoder a render op just
        // closed: a timestamp ends the current encoder (spec §3.3).
        let end = self.open.as_ref().and_then(|o| o.end).or(self.last_end.take());
        if self.open.is_some() {
            self.close();
        }
        if let Some(end) = end {
            self.samples.map(store, index, end);
            return Ok(());
        }
        if self.samples.pending_start.is_some() {
            // Two timestamps with nothing between: one empty blit encoder carries both.
            self.begin(Kind::Blit, false)?;
            let end = self.open.as_ref().and_then(|o| o.end).ok_or_else(|| Error::Backend("the timestamp encoder has no end sample".into()))?;
            self.close();
            self.samples.map(store, index, end);
            return Ok(());
        }
        self.samples.pending_start = Some((store, index));
        Ok(())
    }

    fn resolve_timestamps(&mut self, q: &dyn crate::backend::TimestampsImpl, runs: &[(std::ops::Range<u32>, bool)], dst: &dyn ResourceImpl, offset: u64) -> Result<()> {
        let store = q.as_any().downcast_ref::<super::timestamps::MetalTimestamps>().ok_or_else(|| Error::Value("Expected metal timestamps".into()))?.store.clone();
        let dst_res = resource(dst)?;
        let dst_buf = dst_res.buffer.clone().ok_or_else(|| Error::Value("resolve_timestamps writes into a Buffer".into()))?;
        self.close();
        // A pending start sample needs its encoder first; then every sample of this list so far.
        if self.samples.pending_start.is_some() {
            self.begin(Kind::Blit, false)?;
            self.close();
        }
        self.samples.flush(&self.cb)?;
        self.begin(Kind::Blit, is_untracked(dst))?;
        let Some(Open { encoder: Encoder::Blit(e), .. }) = &self.open else { unreachable!() };
        let first = runs.first().map_or(0, |(r, _)| r.start);
        for (r, written) in runs {
            let at = (offset + 8 * (r.start - first) as u64) as usize;
            let size = 8 * (r.end - r.start) as usize;
            if *written {
                unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&store, 8 * r.start as usize, &dst_buf, at, size) };
            } else {
                e.fillBuffer_range_value(&dst_buf, NSRange::new(at, size), 0);
            }
        }
        if let Some(o) = self.open.as_mut() {
            o.touched |= is_untracked(dst);
        }
        self.close();
        Ok(())
    }

    fn debug_encoder_count(&self) -> usize {
        self.encoders
    }
```

  - The blit encoders opened by `resolve_timestamps`, and the flush blit, count in `self.encoders` only when `begin` opens them, which is what the test expects (it calls `encoder_count` before any resolve).
  - `submit` starts with: if `self.samples.pending_start.is_some()`, `self.begin(Kind::Blit, false)?; self.close();`. Then it calls `self.samples.flush(&self.cb)?` before `commit`, and moves `self.samples.take_buffers()` into the `keep` closure of the completed handler.
- **Core:** `CommandList::encoder_count()` (`#[doc(hidden)]`) returns `self.inner.debug_encoder_count()`, documented "Metal encoders opened so far (tests); 0 elsewhere".

- [ ] **Step 5: Copy to the Mac and run**

Commit as WIP by path (Step 8 commits the rest), archive to the Mac, then:
- `COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --test timestamps -- --test-threads=1`
- the same with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`

Expected: the three timestamp tests pass, and the long dispatch prints between 0.5 and 1000 ms.

- [ ] **Step 6: If the resolved values are wrong**

- **`u64::MAX` (`MTLCounterErrorValue`) or 0 for samples of the same command buffer:** Metal did not order the resolve after the sampled encoders. Make the flush blit `waitForFence` on `gpu.fence`, and make every sampled encoder `updateFence` when it ends (set `touched` on encoders that carry samples). Rerun.
- **A long pair about 41 times too short:** see Step 7.

- [ ] **Step 7: If the period is off by about 41x**

The CPU stamps of `sampleTimestamps` are then 24 MHz mach ticks, not nanoseconds (Q18). Multiply the CPU delta in `Correlation::period` by `numer / denom` from `mach_timebase_info`, declared as:

```rust
#[repr(C)] struct MachTimebase { numer: u32, denom: u32 }
unsafe extern "C" { fn mach_timebase_info(info: *mut MachTimebase) -> i32; }
```

Rerun, and say in the report which unit the Mac gave.

- [ ] **Step 8: Commit**

```bash
git add -- crates/compushady/src/backend/metal/timestamps.rs
git commit -m "Add GPU timestamps on Metal at encoder boundaries" -- crates/compushady/src crates/compushady/tests/timestamps.rs
```

- [ ] **Step 9: Full gate**

W, W2 (as Task 4), WASM, L, M. Expected:
- Mac Metal runs all three timestamp tests;
- Mac Vulkan (MoltenVK) reports timestamps now that Metal does, or skips: note which in the report (spec §8);
- every other platform matches Task 5.

---

### Task 7: Breadcrumb reports and D3D12 DRED

The core side of spec §6: the in-flight table, `LostInfo` from the backend, the report assembly (Q11), `Device::debug_breadcrumb_kind`, `Device::debug_breadcrumb_report`, and the D3D12 side (DRED settings, auto-breadcrumbs with context strings, page faults). Also the real-loss test file (`#[ignore]`, Q15).

**Files:**
- Create: `crates/compushady/tests/device_lost_real.rs`
- Modify:
  - `crates/compushady/src/lost.rs` (`InFlight`, `record`, `report`, `assemble`, tests)
  - `crates/compushady/src/lib.rs` (`debug_breadcrumb_kind`, `debug_breadcrumb_report`)
  - `crates/compushady/src/command_list.rs` (`submit_with` records the list)
  - `crates/compushady/src/backend/mod.rs` (`LostInfo`, `DeviceImpl::{lost_info, breadcrumb_kind}`)
  - `crates/compushady/src/backend/d3d12/mod.rs` (`discover`, `D3d12Device`, `Logical`, `lost_info`, `breadcrumb_kind`)
  - `crates/compushady/tests/device_lost.rs` (report shape with breadcrumbs)

**Interfaces:**
- Consumes (Tasks 1, 3): `Lost`, `GroupEvent`, `stack_at`, `completed_at`, `CommandList.{groups, label}`, `BackendOptions::breadcrumbs`, `debug_common::breadcrumb_devices`.
- Produces (backend):
  - `pub struct LostInfo { pub groups: Option<(String, Vec<String>, Option<String>)>, pub open_at: Vec<u32>, pub completed_at: Vec<u32>, pub fault_address: Option<u64>, pub fault_resources: Vec<String>, pub details: String }` (`Default`);
  - `DeviceImpl::lost_info(&self) -> LostInfo` (default `LostInfo::default()`);
  - `DeviceImpl::breadcrumb_kind(&self) -> &'static str` (default `"none"`).
- Produces (crate): `Lost::record(&self, label: String, events: Vec<(u32, GroupEvent)>, fence: Arc<dyn FenceImpl>)`, `lost::assemble(lists: &[InFlight], info: LostInfo) -> DeviceLostReport`.
- Produces (public, hidden): `Device::debug_breadcrumb_kind(&self) -> &'static str`, `Device::debug_breadcrumb_report(&self) -> Option<DeviceLostReport>`.

- [ ] **Step 1: Write the failing unit tests**

Append to `mod tests` in `lost.rs`:

```rust
    use crate::groups::GroupEvent;

    fn list(label: &str, done: bool, events: &[(u32, GroupEvent)]) -> InFlight {
        InFlight { label: label.into(), events: events.to_vec(), done: Arc::new(move || done) }
    }

    fn frame(base: u32) -> Vec<(u32, GroupEvent)> {
        vec![
            (base + 1, GroupEvent::Push("frame".into())),
            (base + 2, GroupEvent::Push("shadows".into())),
            (base + 3, GroupEvent::Push("cascade 2".into())),
            (base + 4, GroupEvent::Pop),
            (base + 5, GroupEvent::Pop),
            (base + 6, GroupEvent::Marker("lighting".into())),
            (base + 7, GroupEvent::Pop),
        ]
    }

    #[test]
    fn the_first_unfinished_list_and_its_reached_number_give_the_groups() {
        let lists = [list("frame 1", true, &frame(0)), list("frame 2", false, &frame(10)), list("frame 3", false, &frame(20))];
        // The GPU reached event 13 of frame 2 (and 7 of frame 1, which finished).
        let info = LostInfo { open_at: vec![7, 13], completed_at: vec![7, 13], ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!(r.list, "frame 2");
        assert_eq!(r.open_groups, ["frame", "shadows", "cascade 2"]);
        assert_eq!(r.last_completed, None);
        let info = LostInfo { open_at: vec![15], completed_at: vec![15], ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!(r.open_groups, ["frame"]);
        assert_eq!(r.last_completed.as_deref(), Some("shadows"));
    }

    #[test]
    fn nothing_reached_leaves_the_groups_empty() {
        let lists = [list("frame 2", false, &frame(10))];
        let r = assemble(&lists, LostInfo { details: "no marker extension".into(), ..Default::default() });
        assert_eq!(r.list, "frame 2");
        assert!(r.open_groups.is_empty() && r.last_completed.is_none());
        assert!(r.details.contains("no marker extension"));
    }

    #[test]
    fn backend_groups_win() {
        let lists = [list("frame 2", false, &frame(10))];
        let info = LostInfo { groups: Some(("dred list".into(), vec!["a".into()], Some("b".into()))), fault_address: Some(0x1000), fault_resources: vec!["albedo".into()], ..Default::default() };
        let r = assemble(&lists, info);
        assert_eq!((r.list.as_str(), r.open_groups.clone(), r.last_completed.clone()), ("dred list", vec!["a".to_string()], Some("b".to_string())));
        assert_eq!((r.fault_address, r.fault_resources.clone()), (Some(0x1000), vec!["albedo".to_string()]));
    }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -j 8 -p compushady --lib lost`
Expected: compile errors (`InFlight`, `LostInfo`, `assemble`).

- [ ] **Step 3: The table, the assembly, the report**

- **`backend/mod.rs`:**

  ```rust
  /// What a backend can tell about a loss, with breadcrumbs (spec §6.2).
  #[derive(Debug, Default, Clone)]
  pub struct LostInfo {
      /// The backend read the groups itself (D3D12 DRED): list label, open groups, last completed.
      pub groups: Option<(String, Vec<String>, Option<String>)>,
      /// Group event numbers the GPU reached: the stack is read at the one belonging to the
      /// faulting list (Vulkan markers, Metal's faulted encoder).
      pub open_at: Vec<u32>,
      /// Group event numbers known completed (the same as `open_at` on Vulkan).
      pub completed_at: Vec<u32>,
      pub fault_address: Option<u64>,
      pub fault_resources: Vec<String>,
      pub details: String,
  }
  ```

  `DeviceImpl` gains:

  ```rust
      /// Read the backend's breadcrumbs and fault information (called once, at the first
      /// detection of a loss, with breadcrumbs on).
      fn lost_info(&self) -> LostInfo {
          LostInfo::default()
      }
      /// Which breadcrumbs the device records: "dred", "amd-buffer-marker", "nv-checkpoints",
      /// "metal-encoder-status" or "none" (tests).
      fn breadcrumb_kind(&self) -> &'static str {
          "none"
      }
  ```

- **`lost.rs`:**

  ```rust
  /// A submitted list, kept for reports while its fence is not done.
  #[derive(Clone)]
  pub(crate) struct InFlight {
      pub label: String,
      pub events: Vec<(u32, crate::groups::GroupEvent)>,
      pub done: Arc<dyn Fn() -> bool + Send + Sync>,
  }

  /// Lists kept at most (the oldest go first).
  const MAX_IN_FLIGHT: usize = 64;

  /// The report of `info` against the lists in flight, oldest first (Q11).
  pub(crate) fn assemble(lists: &[InFlight], info: crate::backend::LostInfo) -> DeviceLostReport {
      let mut r = DeviceLostReport { fault_address: info.fault_address, fault_resources: info.fault_resources, details: info.details, ..Default::default() };
      if let Some((list, open, last)) = info.groups {
          r.list = list;
          r.open_groups = open;
          r.last_completed = last;
          return r;
      }
      let Some(faulting) = lists.iter().find(|l| !(l.done)()).or(lists.last()) else { return r };
      r.list = faulting.label.clone();
      let mine = |seqs: &[u32]| seqs.iter().copied().filter(|s| faulting.events.iter().any(|(e, _)| e == s)).max();
      if let Some(open) = mine(&info.open_at) {
          r.open_groups = crate::groups::stack_at(&faulting.events, open);
      }
      if let Some(done) = mine(&info.completed_at) {
          r.last_completed = crate::groups::completed_at(&faulting.events, done);
      }
      r
  }
  ```

  - `Lost` gains `table: std::sync::Mutex<std::collections::VecDeque<InFlight>>` (empty in `new` and `detached`).
  - Add:

  ```rust
      /// A submitted list, when breadcrumbs are on.
      pub(crate) fn record(&self, label: String, events: Vec<(u32, crate::groups::GroupEvent)>, fence: Arc<dyn crate::backend::FenceImpl>) {
          if !self.breadcrumbs {
              return;
          }
          let mut t = self.table.lock().unwrap_or_else(|e| e.into_inner());
          while t.front().is_some_and(|l| (l.done)()) || t.len() >= MAX_IN_FLIGHT {
              t.pop_front();
          }
          t.push_back(InFlight { label, events, done: Arc::new(move || fence.is_done()) });
      }

      /// The report now, without marking the device lost.
      pub(crate) fn current_report(&self) -> Option<DeviceLostReport> {
          if !self.breadcrumbs {
              return None;
          }
          let info = self.device.as_ref().and_then(Weak::upgrade).map(|d| d.lost_info()).unwrap_or_default();
          let lists: Vec<InFlight> = self.table.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
          Some(assemble(&lists, info))
      }
  ```

  - `report()` becomes `self.current_report().map(Box::new)`.
  - The `done` closure checks the fence after a loss. A lost D3D12 fence reads `UINT64_MAX` (done) and a lost Vulkan timeline query fails (`value_done` false), so the faulting list is the first one not done, or the last one when every fence reads done (`or(lists.last())`).
- **`command_list.rs` `submit_with`:** destructure `groups` and `label` too. After the backend submit succeeds, before `Fence::new`:

  ```rust
          self.lost.record(label, groups.events().to_vec(), fence.clone());
  ```

  `fence` here is the backend's `Arc<dyn FenceImpl>`.
- **`lib.rs`:**

  ```rust
      /// Which breadcrumbs this device records (tests).
      #[doc(hidden)]
      pub fn debug_breadcrumb_kind(&self) -> &'static str {
          if self.lost.breadcrumbs { self.inner.breadcrumb_kind() } else { "none" }
      }

      /// The report a loss would carry now, without losing the device (tests; meaningful with
      /// VK_AMD_buffer_marker only, see the plan's Q20).
      #[doc(hidden)]
      pub fn debug_breadcrumb_report(&self) -> Option<DeviceLostReport> {
          self.lost.current_report()
      }
  ```

- [ ] **Step 4: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib lost`
Expected: 5 passed.

- [ ] **Step 5: D3D12 DRED**

- **`discover`:** after the debug layer block, when `options.breadcrumbs` is set:

  ```rust
      if options.breadcrumbs {
          // Process-wide, for devices created from now on (Q19).
          let mut s: Option<ID3D12DeviceRemovedExtendedDataSettings1> = None;
          if unsafe { D3D12GetDebugInterface(&mut s) }.is_ok()
              && let Some(s) = s
          {
              unsafe {
                  s.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                  s.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                  s.SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
              }
          }
      }
  ```

  `D3d12Device` gains `breadcrumbs: bool` (`options.breadcrumbs`), and `breadcrumb_kind` returns `"dred"` when it is set.
- **`lost_info`:**

  ```rust
      fn lost_info(&self) -> super::LostInfo {
          let Some(l) = self.logical.get().and_then(|l| l.as_ref().ok()) else { return super::LostInfo::default() };
          let Ok(dred) = l.device.cast::<ID3D12DeviceRemovedExtendedData2>() else {
              return super::LostInfo { details: "DRED is not available on this device".into(), ..Default::default() };
          };
          let mut info = super::LostInfo::default();
          let wide = |p: windows::core::PCWSTR| if p.is_null() { String::new() } else { unsafe { p.to_string() }.unwrap_or_default() };
          if let Ok(out) = unsafe { dred.GetAutoBreadcrumbsOutput1() } {
              let mut node = out.pHeadAutoBreadcrumbNode;
              while !node.is_null() {
                  let n = unsafe { &*node };
                  let count = n.BreadcrumbCount as usize;
                  let last = if n.pLastBreadcrumbValue.is_null() { 0 } else { unsafe { *n.pLastBreadcrumbValue } as usize };
                  if last < count && info.groups.is_none() {
                      let ops = unsafe { std::slice::from_raw_parts(n.pCommandHistory, count) };
                      let contexts: std::collections::HashMap<u32, String> = (0..n.BreadcrumbContextsCount as usize)
                          .map(|i| unsafe { &*n.pBreadcrumbContexts.add(i) })
                          .map(|c| (c.BreadcrumbIndex, wide(c.pContextString)))
                          .collect();
                      let (mut stack, mut completed) = (Vec::<String>::new(), None);
                      for (i, op) in ops[..last].iter().enumerate() {
                          let text = contexts.get(&(i as u32)).cloned().unwrap_or_default();
                          if *op == D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT {
                              stack.push(text);
                          } else if *op == D3D12_AUTO_BREADCRUMB_OP_ENDEVENT {
                              completed = stack.pop();
                          } else if *op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER {
                              completed = Some(text);
                          }
                      }
                      let list = wide(n.pCommandListDebugNameW);
                      info.details = format!(
                          "DRED: list '{list}' completed {last} of {count} operations:\n{}",
                          ops.iter().enumerate().map(|(i, op)| format!("{} {:?}{}", if i < last { "  done" } else if i == last { "->    " } else { "      " }, op, contexts.get(&(i as u32)).map(|c| format!(" '{c}'")).unwrap_or_default())).collect::<Vec<_>>().join("\n")
                      );
                      info.groups = Some((list, stack, completed));
                  }
                  node = n.pNext;
              }
          }
          let mut fault = D3D12_DRED_PAGE_FAULT_OUTPUT2::default();
          if unsafe { dred.GetPageFaultAllocationOutput2(&mut fault) }.is_ok() && fault.PageFaultVA != 0 {
              info.fault_address = Some(fault.PageFaultVA);
              for head in [fault.pHeadExistingAllocationNode, fault.pHeadRecentFreedAllocationNode] {
                  let mut a = head;
                  while !a.is_null() {
                      let node = unsafe { &*a };
                      let name = wide(node.ObjectNameW);
                      if !name.is_empty() {
                          info.fault_resources.push(name);
                      }
                      a = node.pNext;
                  }
              }
          }
          info
      }
  ```

  `D3D12_AUTO_BREADCRUMB_OP` is a newtype over `i32` that derives `Debug` and `PartialEq` in windows 0.62. If `{:?}` prints only the number, print `op.0`.

- [ ] **Step 6: The report shape through the hook**

Append to `crates/compushady/tests/device_lost.rs`:

```rust
#[test]
fn with_breadcrumbs_the_hook_carries_a_report() {
    for device in breadcrumb_devices() {
        let mut list = device.create_command_list().unwrap();
        list.set_label("frame 1");
        list.push_group("frame");
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        device.debug_lose("test hook");
        let e = device.create_command_list().unwrap_err();
        let Error::DeviceLost { reason, report } = e else { panic!("{e:?}") };
        assert_eq!(reason, "test hook");
        let report = report.unwrap_or_else(|| panic!("{:?}: no report with breadcrumbs", device.backend()));
        // Nothing hung: the list is the last one submitted, and no group is open.
        assert!(report.open_groups.is_empty(), "{report:?}");
        println!("{:?} ({}): {report:?}", device.backend(), device.debug_breadcrumb_kind());
    }
}
```

- [ ] **Step 7: The real-loss tests (written, not run: Q15)**

`crates/compushady/tests/device_lost_real.rs`:

```rust
//! A real device loss (spec 2026-11-28-timestamps-debugging-design §8 test 7). `#[ignore]`d: it
//! hangs the GPU until the OS resets it. Run by hand, one backend at a time, only when nothing
//! else needs the GPU:
//!
//! 1. Windows: check `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits`
//!    shows at least 2048 MiB free and under 30% utilisation (there is no GPU slot lock any
//!    more), then:
//!    `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -p compushady --test device_lost_real -- --ignored --nocapture`
//!    and the same with `vulkan`. Windows resets the GPU after about 2 s (TDR); the display
//!    flickers.
//! 2. Linux: `COMPUSHADY_TEST_BACKEND=vulkan ...` on the test box (a GPU reset; other users of
//!    that GPU lose their devices too).
//! 3. Mac: `COMPUSHADY_TEST_BACKEND=metal ...` (the command buffer times out; the machine keeps
//!    running).
//!
//! Expected: D3D12, `open_groups == ["frame", "shadows", "cascade 2"]` and a DRED history in
//! `details`; Vulkan with AMD or NV markers, the same groups (without them, empty groups and a
//! `details` that says so); Metal, the faulted encoder's groups.
mod debug_common;

use compushady::*;
use debug_common::*;

/// Spins until a value the CPU never changes: never ends.
const HANG: &str = r#"
globallycoherent RWStructuredBuffer<uint> flag : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    uint spins = 0;
    while (flag[0] == 0)
    {
        spins++;
        flag[1] = spins;
    }
}
"#;

#[test]
#[ignore]
fn a_hung_dispatch_reports_its_groups() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in breadcrumb_devices() {
        let flag = gpu_buffer(&device, &[0u8; 8], 4);
        let hang = device.create_compute(&shaders::hlsl(HANG, "main", "cs_6_0"), ComputeDesc { uav: &[&flag], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_label("hang test");
        list.push_group("frame");
        list.push_group("shadows");
        list.push_group("cascade 2");
        list.dispatch(&hang, 1, 1, 1, &[]).unwrap();
        list.pop_group().unwrap();
        list.pop_group().unwrap();
        list.pop_group().unwrap();
        let e = device.submit(list).and_then(|f| f.wait()).unwrap_err();
        let Error::DeviceLost { reason, report } = e else { panic!("{:?}: {e:?}", device.backend()) };
        let report = report.expect("breadcrumbs are on");
        println!("{:?} ({}): {reason}\n{report:#?}", device.backend(), device.debug_breadcrumb_kind());
        assert!(device.is_lost());
        let groups = ["frame", "shadows", "cascade 2"];
        match (device.backend(), device.debug_breadcrumb_kind()) {
            (BackendKind::D3D12, _) => {
                assert_eq!(report.open_groups, groups);
                assert_eq!(report.list, "hang test");
                assert!(report.details.starts_with("DRED"), "{}", report.details);
            }
            (BackendKind::Vulkan, "none") => assert!(report.open_groups.is_empty() && !report.details.is_empty()),
            (BackendKind::Vulkan, _) | (BackendKind::Metal, _) => assert_eq!(report.open_groups, groups),
            _ => {}
        }
    }
}
```

- [ ] **Step 8: Run the tests**

Run, after the GPU check:
- `cargo test -j 8 -p compushady --lib`
- `--test device_lost` on `d3d12`, `vulkan` and `wgpu`
- `cargo test -j 8 -p compushady --test device_lost_real -- --test-threads=1`

Expected:
- all pass;
- `with_breadcrumbs_the_hook_carries_a_report` prints `D3D12 (dred)`, `Vulkan (none)` (until Task 8) and `Wgpu (none)`, each with an empty report;
- the last command reports `1 ignored`.

**Do not run it with `--ignored`** (Q15).

- [ ] **Step 9: Commit**

```bash
git add -- crates/compushady/tests/device_lost_real.rs
git commit -m "Build device-lost reports, with D3D12 DRED" -- crates/compushady/src crates/compushady/tests/device_lost.rs crates/compushady/tests/device_lost_real.rs
```

- [ ] **Step 10: Full gate**

W, W2 (as Task 4), WASM, L, M. The ignored count grows by 1 per backend run.

---

### Task 8: Breadcrumbs on Vulkan

`VK_AMD_buffer_marker` (preferred) or `VK_NV_device_diagnostic_checkpoints` with breadcrumbs, independently `VK_EXT_device_fault`, and the `LostInfo` they give (spec §6.2, Q3, Q11).

**Files:**
- Modify:
  - `crates/compushady/src/backend/vulkan/mod.rs` (`discover`, `VulkanDevice::new`, `create_logical`, `struct Logical`, `lost_info`, `breadcrumb_kind`)
  - `crates/compushady/src/backend/vulkan/command_list.rs` (`VulkanCommandList::new`, `debug_group`)
  - `crates/compushady/tests/device_lost.rs` (the AMD marker test)

**Interfaces:**
- Consumes (Task 7): `LostInfo`, `breadcrumb_kind`, `debug_breadcrumb_report`. Consumes (Task 3): `GroupCmd` with `seq`.
- Produces:
  - `VulkanDevice.breadcrumbs: bool`;
  - `Logical.markers: Option<Markers>`, where `enum Markers { Amd { loader: ash::amd::buffer_marker::Device, buffer: vk::Buffer, memory: vk::DeviceMemory, ptr: *mut u32, next: AtomicU32 }, Nv { loader: ash::nv::device_diagnostic_checkpoints::Device } }`;
  - `Logical.fault: Option<ash::ext::device_fault::Device>`;
  - `MARKER_SLOTS: u32 = 256`;
  - `VulkanCommandList.marker_slot: Option<u32>`.

- [ ] **Step 1: Write the failing test**

Append to `crates/compushady/tests/device_lost.rs`:

```rust
/// With VK_AMD_buffer_marker the marker buffer can be read on a live device (Q20): after a list
/// completes, its last event is reached.
#[test]
fn amd_markers_reach_the_last_event() {
    for device in breadcrumb_devices() {
        if device.debug_breadcrumb_kind() != "amd-buffer-marker" {
            println!("skipped: {:?} records {}", device.backend(), device.debug_breadcrumb_kind());
            continue;
        }
        let mut list = device.create_command_list().unwrap();
        list.set_label("markers");
        list.push_group("frame");
        list.push_group("shadows");
        list.pop_group().unwrap();
        list.marker("end of frame");
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let r = device.debug_breadcrumb_report().unwrap();
        assert_eq!(r.list, "markers");
        assert!(r.open_groups.is_empty(), "{r:?}");
        assert_eq!(r.last_completed.as_deref(), Some("frame"), "{r:?}");
    }
}
```

Run it on Windows Vulkan (NVIDIA: prints "skipped ... nv-checkpoints" after Step 3, "none" before) and on Linux (`COMPUSHADY_TEST_BACKEND=vulkan`, after a copy).
Expected now: "skipped ... records none" everywhere. That is the failing state where the Linux driver has `VK_AMD_buffer_marker`: RADV and ANV do. Say in the report which extension the Linux box offers (`vulkaninfo | grep -E "buffer_marker|checkpoints|device_fault"`).

- [ ] **Step 2: Enable the extensions**

- **`discover`:** passes `options.breadcrumbs` to `VulkanDevice::new`, which stores it. `render_pass_fallback` copies it.
- **`create_logical`,** when `self.breadcrumbs`:

  ```rust
            let markers_ext = if self.breadcrumbs && has(ash::amd::buffer_marker::NAME) {
                extensions.push(ash::amd::buffer_marker::NAME.as_ptr());
                Some(true)
            } else if self.breadcrumbs && has(ash::nv::device_diagnostic_checkpoints::NAME) {
                extensions.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
                Some(false)
            } else {
                None
            };
            let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default();
            let fault = self.breadcrumbs && has(ash::ext::device_fault::NAME) && {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fault_features);
                i.get_physical_device_features2(self.physical, &mut f2);
                fault_features.device_fault != 0
            };
            if fault {
                extensions.push(ash::ext::device_fault::NAME.as_ptr());
                fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
            }
  ```

  - Chain `fault_features` into `features2` when `fault` (`features2 = features2.push_next(&mut fault_features)`).
  - Add `|| fault` to the condition that pushes `features2` into the `DeviceCreateInfo`.
- **After the device exists:**
  - `fault.then(|| ash::ext::device_fault::Device::new(i, &device))`.
  - `markers_ext` gives:
    - `Some(true)`: `Markers::Amd`, with a host-visible, host-coherent buffer of `4 * MARKER_SLOTS` bytes (`TRANSFER_DST` usage), allocated and mapped with the memory helpers `VulkanResource` uses for upload buffers (`memory_type(bits, HeapType::Readback)`, `map_memory`), and zeroed;
    - `Some(false)`: `Markers::Nv { loader: ash::nv::device_diagnostic_checkpoints::Device::new(i, &device) }`.
  - `Logical`'s `Drop` destroys the marker buffer and frees its memory before the device.
- **`breadcrumb_kind`:** `Amd` gives `"amd-buffer-marker"`, `Nv` gives `"nv-checkpoints"`, and no markers gives `"none"`.

- [ ] **Step 3: Record the markers**

- **`VulkanCommandList::new`:** with `Markers::Amd`, take `slot = next.fetch_add(1) % MARKER_SLOTS` and record into the list's command buffer:

  ```rust
  unsafe { loader.cmd_write_buffer_marker(list.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, buffer, 4 * slot as u64, 0) };
  ```

  The command buffer is begun in `begin_list`; check, and record right after it begins.
- **`debug_group`,** after its debug-utils part:

  ```rust
          let seq = match cmd {
              crate::backend::GroupCmd::Push { seq, .. } | crate::backend::GroupCmd::Pop { seq } | crate::backend::GroupCmd::Marker { seq, .. } => seq,
          };
          match (&self.logical.markers, self.marker_slot) {
              (Some(super::Markers::Amd { loader, buffer, .. }), Some(slot)) => unsafe {
                  loader.cmd_write_buffer_marker(cmdbuf, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *buffer, 4 * slot as u64, seq)
              },
              (Some(super::Markers::Nv { loader }), _) => unsafe { loader.cmd_set_checkpoint(cmdbuf, seq as usize as *const std::ffi::c_void) },
              _ => {}
          }
  ```

  The debug-utils early return must not skip the markers: restructure `debug_group` so the debug-utils calls run only when `debug_utils` is present, and the markers always run.

- [ ] **Step 4: Read them on loss**

```rust
    fn lost_info(&self) -> super::LostInfo {
        let Some(l) = self.logical.get().and_then(|l| l.as_ref().ok()) else { return super::LostInfo::default() };
        let mut info = super::LostInfo::default();
        match &l.markers {
            Some(Markers::Amd { ptr, .. }) => {
                let reached: Vec<u32> = (0..MARKER_SLOTS as usize).map(|i| unsafe { std::ptr::read_volatile(ptr.add(i)) }).filter(|v| *v != 0).collect();
                info.open_at = reached.clone();
                info.completed_at = reached;
            }
            Some(Markers::Nv { loader }) => {
                let _queue = l.cmd.lock().unwrap();
                let n = unsafe { loader.get_queue_checkpoint_data_len(l.queue) };
                let mut data = vec![vk::CheckpointDataNV::default(); n];
                unsafe { loader.get_queue_checkpoint_data(l.queue, &mut data) };
                let reached: Vec<u32> = data.iter().filter(|c| c.stage.contains(vk::PipelineStageFlags::BOTTOM_OF_PIPE)).map(|c| c.p_checkpoint_marker as usize as u32).collect();
                info.details.push_str(&format!("NV checkpoints: {:?}\n", data.iter().map(|c| (c.stage, c.p_checkpoint_marker as usize)).collect::<Vec<_>>()));
                info.open_at = reached.clone();
                info.completed_at = reached;
            }
            None => info.details.push_str("no breadcrumb extension (VK_AMD_buffer_marker or VK_NV_device_diagnostic_checkpoints): no groups\n"),
        }
        if let Some(fault) = &l.fault {
            let mut counts = vk::DeviceFaultCountsEXT::default();
            let f = fault.fp().get_device_fault_info_ext;
            if unsafe { f(l.device.handle(), &mut counts, std::ptr::null_mut()) } == vk::Result::SUCCESS {
                let mut addresses = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
                let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
                counts.vendor_binary_size = 0;
                let mut fi = vk::DeviceFaultInfoEXT { p_address_infos: addresses.as_mut_ptr(), p_vendor_infos: vendors.as_mut_ptr(), ..Default::default() };
                if unsafe { f(l.device.handle(), &mut counts, &mut fi) } == vk::Result::SUCCESS {
                    let description = unsafe { std::ffi::CStr::from_ptr(fi.description.as_ptr()) }.to_string_lossy();
                    info.fault_address = addresses.first().map(|a| a.reported_address);
                    info.details.push_str(&format!(
                        "VK_EXT_device_fault: {description}\naddresses: {:?}\nvendor: {:?}\n",
                        addresses.iter().map(|a| (a.address_type, a.reported_address, a.address_precision)).collect::<Vec<_>>(),
                        vendors.iter().map(|v| (unsafe { std::ffi::CStr::from_ptr(v.description.as_ptr()) }.to_string_lossy().into_owned(), v.vendor_fault_code, v.vendor_fault_data)).collect::<Vec<_>>()
                    ));
                }
            }
        }
        info
    }
```

`vkGetQueueCheckpointDataNV` is valid only on a lost device. `lost_info` is called only from `Lost::report`, at the loss, and from `debug_breadcrumb_report`. Guard the Nv branch with `if self.lost_reason().is_some()`, so the hook never calls it on a live device.

- [ ] **Step 5: Run the tests**

Run, after the GPU check:
- `COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --test device_lost -- --test-threads=1`, on Windows and, after a copy, on Linux
- the same with `COMPUSHADY_TEST_DEBUG=1`

Expected:
- **Windows (NVIDIA):** `with_breadcrumbs_the_hook_carries_a_report` prints `Vulkan (nv-checkpoints)`; `amd_markers_reach_the_last_event` is skipped.
- **Linux:** with `VK_AMD_buffer_marker`, `amd_markers_reach_the_last_event` passes.
- No VUID in the debug runs.

- [ ] **Step 6: Commit**

```bash
git commit -m "Record Vulkan breadcrumbs with buffer markers or checkpoints" -- crates/compushady/src/backend/vulkan crates/compushady/tests/device_lost.rs
```

- [ ] **Step 7: Full gate**

W, W2 (as Task 4), WASM, L, M.

---

### Task 9: Breadcrumbs on Metal

With breadcrumbs, command buffers report each encoder's execution status. compushady labels encoders with the innermost group (Task 3 already does) and remembers the group event number at each encoder's open and close, so a failed command buffer maps to `open_groups`, `last_completed` and `details` (spec §6.2).

**Files:**
- Modify:
  - `crates/compushady/src/backend/metal/mod.rs` (`discover`, `MetalDevice::new`, `struct Gpu`, `MetalFence`, `lost_info`, `breadcrumb_kind`)
  - `crates/compushady/src/backend/metal/command_list.rs` (`MetalCommandList::new`, `begin`, `begin_render`, `render_op`, `close`, `debug_group`, `submit`)

**Interfaces:**
- Consumes (Task 7): `LostInfo`, `breadcrumb_kind`. Consumes (Task 3): `GroupCmd` with `seq`. Consumes (Task 1): `command_buffer_error`.
- Produces:
  - `Gpu.breadcrumbs: bool`;
  - `Gpu.failure: Mutex<Option<super::LostInfo>>`;
  - `MetalCommandList.seqs: Vec<(u32, u32)>`, the last group event number at each encoder's open and close, in encoder order;
  - `MetalFence { cb, seqs: Arc<Vec<(u32, u32)>>, gpu: Arc<Gpu> }`.

- [ ] **Step 1: Confirm the failing state**

Run on the Mac (after a copy): `COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --test device_lost -- --test-threads=1 --nocapture`
Expected: `with_breadcrumbs_the_hook_carries_a_report` prints `Metal (none)`. With this task it prints `Metal (metal-encoder-status)`. The faulted-encoder mapping itself can only be exercised by the ignored real-loss test (Q15): Step 2's pure helper is unit-tested instead.

- [ ] **Step 2: A pure helper and its unit test**

In `metal/mod.rs`:

```rust
/// Encoder states of a failed command buffer (MTLCommandEncoderErrorState).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EncoderState { Unknown, Completed, Affected, Pending, Faulted }

/// The group event numbers a failed command buffer reached: the faulted (or first affected)
/// encoder's open number, the last completed encoder's close number.
pub(crate) fn reached(states: &[EncoderState], seqs: &[(u32, u32)]) -> (Option<u32>, Option<u32>) {
    let faulted = states.iter().position(|s| *s == EncoderState::Faulted).or_else(|| states.iter().position(|s| *s == EncoderState::Affected));
    let completed = states.iter().rposition(|s| *s == EncoderState::Completed);
    (faulted.and_then(|i| seqs.get(i)).map(|s| s.0), completed.and_then(|i| seqs.get(i)).map(|s| s.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_faulted_encoder_gives_the_stack_and_the_last_completed_its_end() {
        use EncoderState::*;
        let seqs = [(2, 2), (3, 5), (6, 6)];
        assert_eq!(reached(&[Completed, Faulted, Affected], &seqs), (Some(3), Some(2)));
        assert_eq!(reached(&[Completed, Completed, Affected], &seqs), (Some(6), Some(5)));
        assert_eq!(reached(&[Pending, Pending, Pending], &seqs), (None, None));
    }
}
```

These unit tests run on the Mac only (the module compiles there).

- [ ] **Step 3: Command buffers with encoder status, and the numbers per encoder**

- **`discover`:** passes `options.breadcrumbs` into `MetalDevice::new`, which stores it in `Gpu.breadcrumbs`. `breadcrumb_kind` returns `"metal-encoder-status"` when it is set.
- **`MetalCommandList::new`:**

  ```rust
          let cb = if gpu.breadcrumbs {
              let d = MTLCommandBufferDescriptor::new();
              d.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
              gpu.queue.commandBufferWithDescriptor(&d)
          } else {
              gpu.queue.commandBuffer()
          }
          .ok_or_else(|| Error::Backend("unable to create a Metal command buffer".into()))?;
  ```

- **The numbers per encoder:**
  - `MetalCommandList` gains `last_seq: u32` (updated in `debug_group` from the command's `seq`) and `seqs: Vec<(u32, u32)>`.
  - `begin`, `begin_render` and `render_op` push `(self.last_seq, self.last_seq)` for every encoder they open.
  - `close` sets the last entry's `.1 = self.last_seq`.
  - `render_op` sets `.1` right after `encode_pass` returns.
- **`submit`** builds `MetalFence { cb, seqs: Arc::new(std::mem::take(&mut self.seqs)), gpu: self.gpu.clone() }`.

- [ ] **Step 4: Read the encoder status on failure**

`MetalFence::wait`, when `self.cb.error()` is `Some(e)` and `self.gpu.breadcrumbs`:

```rust
            let mut states = Vec::new();
            let mut details = String::new();
            if let Some(list) = e.userInfo().objectForKey(unsafe { MTLCommandBufferEncoderInfoErrorKey }) {
                // An NSArray of id<MTLCommandBufferEncoderInfo>.
                let list: Retained<NSArray<ProtocolObject<dyn MTLCommandBufferEncoderInfo>>> = unsafe { Retained::cast_unchecked(list) };
                for (i, info) in list.iter().enumerate() {
                    let state = match info.errorState() {
                        MTLCommandEncoderErrorState::Completed => EncoderState::Completed,
                        MTLCommandEncoderErrorState::Affected => EncoderState::Affected,
                        MTLCommandEncoderErrorState::Pending => EncoderState::Pending,
                        MTLCommandEncoderErrorState::Faulted => EncoderState::Faulted,
                        _ => EncoderState::Unknown,
                    };
                    let signposts: Vec<String> = info.debugSignposts().iter().map(|s| s.to_string()).collect();
                    details.push_str(&format!("encoder {i} '{}': {state:?} {signposts:?}\n", info.label()));
                    states.push(state);
                }
            }
            let (open, completed) = reached(&states, &self.seqs);
            *self.gpu.failure.lock().unwrap() = Some(super::LostInfo { open_at: open.into_iter().collect(), completed_at: completed.into_iter().collect(), details, ..Default::default() });
```

Then return the `DeviceLost` error as before. `lost_info` returns `self.gpu.failure.lock().unwrap().clone().unwrap_or_default()`. The core calls it right after this wait reports the loss, on the same thread, so the failure is set by then.

If an objc2 name differs (`objectForKey`, `cast_unchecked`, `MTLCommandEncoderErrorState` variants), use the objc2 0.6 / objc2-foundation 0.3 equivalent and say so in the report.

- [ ] **Step 5: Run the tests on the Mac**

After a copy:
- `cargo test -j 8 -p compushady --lib` (the new unit test)
- `COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --test device_lost -- --test-threads=1 --nocapture`
- the same with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`

Expected: all pass, and `Metal (metal-encoder-status)` is printed.

- [ ] **Step 6: Commit**

```bash
git commit -m "Report the encoder status of a failed Metal command buffer" -- crates/compushady/src/backend/metal
```

- [ ] **Step 7: Full gate**

W, W2 (as Task 4), WASM, L, M. Metal is compiled only on the Mac; Windows and Linux must still be unchanged.

---

### Task 10: C API

Error code 13 and the report, timestamps, labels, groups, breadcrumbs (spec §7 "C", Q17), with capi unit tests (spec §8 test 8, C part).

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs` (constants, `fail`, `set_error`, `compushady_device_list_create`, new functions, `mod tests`)

**Interfaces:**
- Consumes (Tasks 1–9): the Rust API.
- Produces (C ABI):
  - **Device loss:**
    - `COMPUSHADY_ERROR_DEVICE_LOST = 13`;
    - `struct CompushadyDeviceLostReport { const char* reason; uint32_t has_report; const char* list; const char* const* open_groups; uint32_t open_group_count; const char* last_completed; uint32_t has_fault_address; uint64_t fault_address; const char* const* fault_resources; uint32_t fault_resource_count; const char* details; }`;
    - `int32_t compushady_last_device_lost_report(CompushadyDeviceLostReport* out)`.
  - **Breadcrumbs:** `void compushady_set_breadcrumbs(uint32_t enable)`.
  - **Device:**
    - `uint32_t compushady_device_is_lost(const CompushadyDevice*)`;
    - `int32_t compushady_device_debug_lose(const CompushadyDevice*, const char* reason)` (tests).
  - **Timestamps:**
    - `int32_t compushady_device_create_timestamps(const CompushadyDevice*, uint32_t count, CompushadyTimestamps** out)`;
    - `void compushady_timestamps_free(CompushadyTimestamps*)`;
    - `double compushady_device_timestamp_period_ns(const CompushadyDevice*)`;
    - `uint32_t compushady_device_has_timestamps(const CompushadyDevice*)`;
    - `int32_t compushady_command_list_write_timestamp(CompushadyCommandList*, const CompushadyTimestamps*, uint32_t index)`;
    - `int32_t compushady_command_list_resolve_timestamps(CompushadyCommandList*, const CompushadyTimestamps*, uint32_t start, uint32_t end, const CompushadyResource* buffer, uint64_t offset)`.
  - **Labels:**
    - `int32_t compushady_{resource,compute,rasterizer,raytracer,sampler,heap,descriptor_heap,command_list}_set_label(<handle>, const char* label)`;
    - `char* compushady_resource_label(const CompushadyResource*)` (NULL for none; free with `compushady_string_free`).
  - **Groups:** `int32_t compushady_command_list_push_group(CompushadyCommandList*, const char*)`, `..._pop_group(CompushadyCommandList*)`, `..._marker(CompushadyCommandList*, const char*)`.

- [ ] **Step 1: Write the failing capi tests**

Append to `mod tests`:

```rust
    fn first_device() -> *mut CompushadyDevice {
        let backend = unsafe { CStr::from_ptr(compushady_default_backend()) }.to_owned();
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_list_create(backend.as_ptr(), 0, &mut list) }, COMPUSHADY_OK);
        let mut device = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_list_get(list, 0, &mut device) }, COMPUSHADY_OK);
        unsafe { compushady_device_list_free(list) };
        device
    }

    #[test]
    fn groups_labels_and_a_lost_device() {
        let device = first_device();
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_set_label(list, c"frame".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_push_group(list, c"shadows".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_marker(list, c"cascade 0".as_ptr()) }, COMPUSHADY_OK);
        let mut fence = ptr::null_mut();
        // Unbalanced: refused at submit.
        assert_eq!(unsafe { compushady_device_submit(device, list, &mut fence) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_command_list_free(list) };
        assert_eq!(unsafe { compushady_device_debug_lose(device, c"test hook".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_device_is_lost(device) }, 1);
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_ERROR_DEVICE_LOST);
        let mut report: CompushadyDeviceLostReport = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { compushady_last_device_lost_report(&mut report) }, COMPUSHADY_OK);
        assert_eq!(unsafe { CStr::from_ptr(report.reason) }.to_str().unwrap(), "test hook");
        assert_eq!(report.has_report, 0);
        unsafe { compushady_device_free(device) };
    }

    #[test]
    fn timestamps_resolve_into_a_readback_buffer() {
        let device = first_device();
        if unsafe { compushady_device_has_timestamps(device) } == 0 {
            let mut ts = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_timestamps(device, 2, &mut ts) }, COMPUSHADY_ERROR_UNSUPPORTED);
            println!("skipped: no timestamps");
            return;
        }
        assert!(unsafe { compushady_device_timestamp_period_ns(device) } > 0.0);
        let mut ts = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_timestamps(device, 2, &mut ts) }, COMPUSHADY_OK);
        let mut rb = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_buffer(device, 2, 16, 0, 0, &mut rb) }, COMPUSHADY_OK);
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_write_timestamp(list, ts, 0) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_write_timestamp(list, ts, 1) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_resolve_timestamps(list, ts, 0, 2, rb, 0) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_resolve_timestamps(list, ts, 0, 3, rb, 0) }, COMPUSHADY_ERROR_VALUE);
        let mut fence = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_submit(device, list, &mut fence) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_fence_wait(fence) }, COMPUSHADY_OK);
        let mut out = [0u8; 16];
        let mut written = 0usize;
        assert_eq!(unsafe { compushady_resource_readback(rb, 0, 0, out.as_mut_ptr(), 16, &mut written) }, COMPUSHADY_OK);
        let (a, b) = (u64::from_le_bytes(out[..8].try_into().unwrap()), u64::from_le_bytes(out[8..].try_into().unwrap()));
        assert!(a != 0 && a <= b, "{a} {b}");
        unsafe {
            compushady_fence_free(fence);
            compushady_command_list_free(list);
            compushady_resource_free(rb);
            compushady_timestamps_free(ts);
            compushady_device_free(device);
        }
    }
```

`compushady_device_create_buffer`'s argument order (heap type, size, stride, format) is a guess here: read its signature and adapt the call. Heap type 2 is Readback.

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -j 8 -p compushady-capi -- --test-threads=1`
Expected: compile errors.

- [ ] **Step 3: Implement**

- **Error code:**
  - `pub const COMPUSHADY_ERROR_DEVICE_LOST: i32 = 13;`, and the module doc's error list mentions it.
  - In `fail`: `cs::Error::DeviceLost { .. } => COMPUSHADY_ERROR_DEVICE_LOST`.
  - After `set_error`, store the report thread-locally:

```rust
/// The last device loss on this thread, as C strings (Q17).
struct StoredLost {
    reason: CString,
    report: Option<(CString, Vec<CString>, Vec<*const c_char>, Option<CString>, Option<u64>, Vec<CString>, Vec<*const c_char>, CString)>,
}

thread_local! {
    static LAST_LOST: RefCell<Option<StoredLost>> = const { RefCell::new(None) };
}
```

  - In `fail`, for `DeviceLost { reason, report }`, build it:
    - every string goes through `c_string`;
    - the pointer vectors are built from the `CString` vectors after these are in place;
    - it is stored in `LAST_LOST`.
  - `set_error` (which every failure goes through) clears `LAST_LOST` first, so only the last failure counts.
- **`compushady_last_device_lost_report`:** fills `out` from `LAST_LOST`:
  - absent report: `has_report = 0` and every pointer null except `reason`;
  - `last_completed`: null for `None`;
  - `has_fault_address`/`fault_address` from `Option<u64>`.

  It returns `COMPUSHADY_ERROR_VALUE` when `LAST_LOST` is `None`.
- **Breadcrumbs:** `static BREADCRUMBS: AtomicBool`; `compushady_set_breadcrumbs(enable)` stores `enable != 0`. `compushady_device_list_create` passes `BackendOptions { debug: debug != 0, breadcrumbs: BREADCRUMBS.load(Ordering::Relaxed), ..Default::default() }`.
- **Timestamps:** `pub struct CompushadyTimestamps(cs::TimestampQueries);` and the functions listed under Interfaces, in the style of their neighbours (`guard`, `obj`, `out`, `with_list`, `str_arg`). `compushady_device_has_timestamps` returns `capabilities().timestamps as u32`.
- **Labels:** each `..._set_label` calls the object's `set_label` through `obj(...)` and `str_arg(label)`. `compushady_resource_label` returns `owned_string(label)`, or null.

- [ ] **Step 4: Run the capi tests**

Run, after the GPU check: `cargo test -j 8 -p compushady-capi -- --test-threads=1`
Expected: 5 passed (3 old + 2 new). On a device without timestamps, the timestamp test prints "skipped".

- [ ] **Step 5: Commit**

```bash
git commit -m "Add timestamps, labels, groups and device-lost reports to the C API" -- crates/compushady-capi/src/lib.rs
```

- [ ] **Step 6: Full gate**

W, W2 (as Task 4), WASM, L, M. capi counts become 5 everywhere.

---

### Task 11: Python

Spec §7 "Python", §8 test 8 (Python mirrors of tests 1, 4, 5 and 6, with `DeviceLost.report` as a dict).

**Files:**
- Create: `test/test_timestamps_debugging.py`
- Modify:
  - `python/compushady/_native.py`: the `_sig` declarations, `_raise`, `Backend`, `Device`, `Resource`, `Compute`, `Rasterizer`, `RayTracer`, `Sampler`, `Heap`, `DescriptorHeap` and `CommandList`, plus a new `Timestamps` handle class.
  - `python/compushady/__init__.py`: `DeviceLost`; `set_label` on `Resource`, `Compute`, `Rasterizer`, `RayTracer`, `Sampler`, `Heap` and `DescriptorHeap` (find each public class by name); `Resource.label`; the `CommandList` methods; `get_backend` (breadcrumbs).
  - `python/compushady/config.py`: `breadcrumbs`, `set_breadcrumbs`.

**Interfaces:**
- Consumes (Task 10): the C functions.
- Produces (Python):
  - `compushady.DeviceLost(Exception)` with `.reason` and `.report` (dict with keys `list`, `open_groups`, `last_completed`, `fault_address`, `fault_resources`, `details`; or `None`);
  - `compushady.config.set_breadcrumbs(enable)`;
  - **native `Device`:** `create_timestamps(count)`, `timestamp_period_ns` (property), `has_timestamps` (property), `is_lost` (property), `debug_lose(reason)`;
  - **public `CommandList`:** `write_timestamp(queries, index)`, `resolve_timestamps(queries, range, buffer, offset=0)` (`range`: a `range` or `(start, stop)`), `push_group(name)`, `pop_group()`, `marker(name)`, `set_label(label)`;
  - `set_label(label)` on every public object;
  - `Resource.label` (property).

- [ ] **Step 1: Write the failing tests**

`test/test_timestamps_debugging.py`:

```python
import struct
import unittest

import compushady
import compushady.config
from compushady import Buffer, Compute, CommandList, HEAP_READBACK
from compushady.shaders import hlsl
from compushady._native import Backend, _lib

compushady.config.set_debug(True)

LONG = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = data[id.x] + id.x;
    for (uint i = 0; i < 1048576; i++)
        v = v * 1664525u + 1013904223u;
    data[id.x] = v;
}
"""


def fresh_device(breadcrumbs=False):
    """A device discovered anew: a loss is sticky, the shared one must not be lost."""
    _lib.compushady_set_breadcrumbs(1 if breadcrumbs else 0)
    try:
        devices = Backend(compushady.config.wanted_backend).get_discovered_devices()
    finally:
        _lib.compushady_set_breadcrumbs(0)
    return sorted(devices, key=lambda d: (d.is_hardware, d.is_discrete, d.dedicated_video_memory))[-1]


class TimestampTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        if not self.device.has_timestamps:
            with self.assertRaises(NotImplementedError):
                self.device.create_timestamps(2)
            self.skipTest("no timestamps on this device")

    def test_long_dispatch(self):
        data = Buffer(64 * 64 * 4, stride=4)
        compute = Compute(hlsl.compile(LONG), uav=[data])
        q = self.device.create_timestamps(4)
        rb = Buffer(32, HEAP_READBACK)
        cl = CommandList()
        cl.write_timestamp(q, 0)
        cl.dispatch(compute, 64, 1, 1)
        cl.write_timestamp(q, 1)
        cl.resolve_timestamps(q, range(0, 4), rb)
        cl.submit()
        t = struct.unpack("<4Q", rb.readback(32))
        self.assertLess(t[0], t[1])
        self.assertEqual(t[2:], (0, 0))
        ms = (t[1] - t[0]) * self.device.timestamp_period_ns / 1e6
        self.assertTrue(0.5 < ms < 1000, ms)

    def test_resolve_errors(self):
        q = self.device.create_timestamps(2)
        rb = Buffer(16, HEAP_READBACK)
        cl = CommandList()
        with self.assertRaises(ValueError):
            cl.resolve_timestamps(q, range(0, 3), rb)
        with self.assertRaises(ValueError):
            cl.resolve_timestamps(q, (0, 2), rb, 4)


class LabelAndGroupTests(unittest.TestCase):
    def test_labels(self):
        b = Buffer(64)
        self.assertIsNone(b.label)
        b.set_label("shadow cascades")
        self.assertEqual(b.label, "shadow cascades")
        cl = CommandList()
        cl.set_label("frame")
        cl.submit()

    def test_groups(self):
        data = Buffer(64 * 4, stride=4)
        compute = Compute(hlsl.compile("RWStructuredBuffer<uint> d : register(u0); [numthreads(1,1,1)] void main() { d[0] = 1; }"), uav=[data])
        cl = CommandList()
        cl.push_group("frame")
        cl.marker("start")
        cl.dispatch(compute, 1, 1, 1)
        cl.pop_group()
        cl.submit()
        cl = CommandList()
        cl.push_group("frame")
        with self.assertRaises(ValueError) as cm:
            cl.submit()
        self.assertIn("frame", str(cm.exception))
        with self.assertRaises(ValueError):
            CommandList().pop_group()
        compute.dispatch(1, 1, 1)


class DeviceLostTests(unittest.TestCase):
    def test_hook_without_breadcrumbs(self):
        device = fresh_device()
        device.debug_lose("test hook")
        self.assertTrue(device.is_lost)
        with self.assertRaises(compushady.DeviceLost) as cm:
            CommandList(device)
        self.assertEqual(cm.exception.reason, "test hook")
        self.assertIsNone(cm.exception.report)
        self.assertIsInstance(cm.exception, Exception)

    def test_hook_with_breadcrumbs_gives_a_dict(self):
        device = fresh_device(breadcrumbs=True)
        device.debug_lose("test hook")
        with self.assertRaises(compushady.DeviceLost) as cm:
            Buffer(16, device=device)
        report = cm.exception.report
        self.assertEqual(sorted(report), ["details", "fault_address", "fault_resources", "last_completed", "list", "open_groups"])
        self.assertEqual(report["open_groups"], [])
```

`Buffer(..., device=device)` and `CommandList(device)` follow the public classes' existing `device` parameter. Check that `Buffer` takes `device=`, and adapt if the keyword is different.

- [ ] **Step 2: Run them to see them fail**

Run, with the W Python environment: `cd test && COMPUSHADY_BACKEND=d3d12 PYTHONPATH=../python python -m unittest test_timestamps_debugging 2>&1 | tail -5`
Expected: errors: `compushady_set_breadcrumbs` is not declared, and `has_timestamps` doesn't exist.

- [ ] **Step 3: Implement**

- **`_native.py`:**
  - Declare every Task 10 function with `_sig`, and the report structure as a `ctypes.Structure` with the fields in C order.
  - `_raise`:

```python
    if code == 13:
        import compushady

        report = _CDeviceLostReport()
        reason, data = message, None
        if _lib.compushady_last_device_lost_report(ctypes.byref(report)) == 0:
            reason = report.reason.decode("utf8", "replace")
            if report.has_report:
                text = lambda p: p.decode("utf8", "replace") if p else None
                data = {
                    "list": text(report.list) or "",
                    "open_groups": [text(report.open_groups[i]) for i in range(report.open_group_count)],
                    "last_completed": text(report.last_completed),
                    "fault_address": report.fault_address if report.has_fault_address else None,
                    "fault_resources": [text(report.fault_resources[i]) for i in range(report.fault_resource_count)],
                    "details": text(report.details) or "",
                }
        raise compushady.DeviceLost(message, reason, data)
```

  - `Backend` gains `enable_breadcrumbs()`, which sets `self._breadcrumbs = True`; `get_discovered_devices` calls `_lib.compushady_set_breadcrumbs(1)` before `compushady_device_list_create` when it is set, and `_lib.compushady_set_breadcrumbs(0)` after.
  - `Device` gains:
    - `create_timestamps`, returning a `Timestamps(_Handle)` with `_free = _lib.compushady_timestamps_free`;
    - the properties `timestamp_period_ns`, `has_timestamps` and `is_lost`;
    - `debug_lose`.
  - `CommandList` gains `write_timestamp`, `resolve_timestamps(queries, start, stop, buffer, offset)`, `push_group`, `pop_group`, `marker` and `set_label`.
  - The other handle classes gain `set_label`; `Resource` gains `label()`.
- **`__init__.py`:**

```python
class DeviceLost(Exception):
    """The GPU device was lost (removed, hung, reset): every later call on it fails the same way.
    ``reason`` is the backend's reason; ``report`` is a dict (``list``, ``open_groups``,
    ``last_completed``, ``fault_address``, ``fault_resources``, ``details``) when breadcrumbs
    were on (``compushady.config.set_breadcrumbs(True)`` or ``COMPUSHADY_BREADCRUMBS=1``), else
    None."""

    def __init__(self, message, reason, report=None):
        super().__init__(message)
        self.reason = reason
        self.report = report
```

  - The public classes:
    - `set_label(self, label)` forwards to `self.handle.set_label(label)`;
    - `Resource.label` is a property;
    - the `CommandList` methods forward, and `resolve_timestamps` takes `range` as a `range` or a `(start, stop)` tuple, refusing a step other than 1 with `ValueError`.
  - `get_backend` calls `_backend.enable_breadcrumbs()` when `config.breadcrumbs` is set.
- **`config.py`:** `breadcrumbs = os.environ.get("COMPUSHADY_BREADCRUMBS") == "1"` and `def set_breadcrumbs(enable): global breadcrumbs; breadcrumbs = enable`.

- [ ] **Step 4: Run the Python tests**

Run, with the W environment and after the GPU check, `test_timestamps_debugging` on `d3d12`, `vulkan` and `wgpu` (`WGPU_BACKEND=dx12`).
Expected: OK on all three. Then the whole Python suite on `d3d12`: `Ran 174` (168 + 6), OK.

- [ ] **Step 5: Commit**

```bash
git add -- test/test_timestamps_debugging.py
git commit -m "Add timestamps, labels, groups and DeviceLost to Python" -- python/compushady test/test_timestamps_debugging.py
```

- [ ] **Step 6: Full gate**

W, W2 (as Task 4), WASM, L, M. Python counts become `Ran 174`. The wgpu error counts stay at the baseline (18 and 13): the new tests pass or skip there.

---

### Task 12: JS

The same API as Python in camelCase (spec §7 "JS", Q14, Q16), with browser tests for timestamps, groups and the loss (spec §8 test 8, JS part).

**Files:**
- Modify:
  - `crates/compushady-wasm/src/lib.rs`: errors as `JsValue`, `Device`, `CommandList`, `Resource`, the pipelines, a new `Timestamps`, `setDeviceLostClass`.
  - `js/compushady.js`: `DeviceLost`, `requestDevice`, the `Device` and `CommandList` methods, `setLabel` and `label`.
  - `js/compushady.d.ts`
  - `js/test/tests.js`

**Interfaces:**
- Consumes (Tasks 1–9): the Rust API.
- Produces (JS):
  - `export class DeviceLost extends Error { reason; report }`;
  - `export async function requestDevice()`: a new `Device`, not made current;
  - `Device`: `createTimestamps(count)`, `timestampPeriodNs`, `hasTimestamps`, `isLost`, `_debugLose(reason)`;
  - `CommandList`: `writeTimestamp(queries, index)`, `resolveTimestamps(queries, [start, stop], buffer, offset = 0)`, `pushGroup(name)`, `popGroup()`, `marker(name)`, `setLabel(label)`;
  - `setLabel(label)` on `Resource`, `Compute`, `Rasterizer` and `Sampler`; `Resource.label`.
  - The report object: `{ list, openGroups, lastCompleted, faultAddress (BigInt or null), faultResources, details }`.

- [ ] **Step 1: Write the failing browser tests**

Append to `js/test/tests.js`, before `export async function run`:

```js
test('timestamps (or Unsupported in browsers)', async () => {
  const device = cs.getCurrentDevice();
  if (!device.hasTimestamps) {
    let refused = false;
    try { device.createTimestamps(2); } catch (e) { refused = /unsupported/i.test(String(e.message || e)); }
    assert(refused, 'createTimestamps without timestamps is Unsupported');
    return;
  }
  const q = device.createTimestamps(2);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  const cl = device.createCommandList();
  cl.writeTimestamp(q, 0);
  cl.writeTimestamp(q, 1);
  cl.resolveTimestamps(q, [0, 2], rb);
  await cl.submit();
  const t = new BigUint64Array((await rb.readback()).buffer);
  assert(t[0] !== 0n && t[0] <= t[1], `${t}`);
});

test('labels and debug groups', async () => {
  const b = new cs.Buffer(16);
  assert(b.label === null, 'no label yet');
  b.setLabel('shadow cascades');
  assert(b.label === 'shadow cascades');
  const cl = cs.getCurrentDevice().createCommandList();
  cl.setLabel('frame');
  cl.pushGroup('frame');
  cl.marker('start');
  cl.popGroup();
  await cl.submit();
  const open = cs.getCurrentDevice().createCommandList();
  open.pushGroup('frame');
  await assertRejects(() => open.submit(), /open debug groups: frame/);
  let refused = false;
  try { cs.getCurrentDevice().createCommandList().popGroup(); } catch (e) { refused = true; }
  assert(refused, 'popGroup with no open group');
});

test('a lost device throws DeviceLost', async () => {
  const device = await cs.requestDevice();
  device._debugLose('test hook');
  assert(device.isLost);
  let error = null;
  try { device.createCommandList(); } catch (e) { error = e; }
  assert(error instanceof cs.DeviceLost, `got ${error}`);
  assert(error.reason === 'test hook' && error.report === null, JSON.stringify({ reason: error.reason, report: error.report }));
});
```

- [ ] **Step 2: Build and run them to see them fail**

Run `node js/build.mjs` and open `test/index.html` in the browser pane (the JS gate).
Expected: the three new tests fail: `hasTimestamps`, `setLabel` and `requestDevice` don't exist. The rest pass.

- [ ] **Step 3: wasm errors as `JsValue`, with `DeviceLost` built in JS**

In `crates/compushady-wasm/src/lib.rs`:
- Replace every `JsError::new(` with `js_error(` and every `JsError` type with `JsValue` (`sed -i 's/JsError::new(/js_error(/g; s/\bJsError\b/JsValue/g'`). Then fix `to_value` (now the identity: delete it and its calls) and the `use` line.
- Add:

```rust
fn js_error(s: &str) -> JsValue {
    js_sys::Error::new(s).into()
}

thread_local! {
    /// `DeviceLost` of js/compushady.js (registered at `init`).
    static DEVICE_LOST: std::cell::RefCell<Option<js_sys::Function>> = const { std::cell::RefCell::new(None) };
}

#[wasm_bindgen(js_name = setDeviceLostClass)]
pub fn set_device_lost_class(class: js_sys::Function) {
    DEVICE_LOST.with(|c| *c.borrow_mut() = Some(class));
}

/// An error for JS: `DeviceLost` (with `reason` and `report`) for a lost device.
fn js_err<E: std::fmt::Display + 'static>(e: E) -> JsValue {
    if let Some(cs::Error::DeviceLost { reason, report }) = (&e as &dyn std::any::Any).downcast_ref::<cs::Error>() {
        let report = match report {
            None => JsValue::NULL,
            Some(r) => {
                let o = js_sys::Object::new();
                let set = |k: &str, v: JsValue| { let _ = js_sys::Reflect::set(&o, &k.into(), &v); };
                set("list", r.list.clone().into());
                set("openGroups", r.open_groups.iter().map(JsValue::from).collect::<js_sys::Array>().into());
                set("lastCompleted", r.last_completed.clone().map_or(JsValue::NULL, JsValue::from));
                set("faultAddress", r.fault_address.map_or(JsValue::NULL, |a| js_sys::BigInt::from(a).into()));
                set("faultResources", r.fault_resources.iter().map(JsValue::from).collect::<js_sys::Array>().into());
                set("details", r.details.clone().into());
                o.into()
            }
        };
        if let Some(class) = DEVICE_LOST.with(|c| c.borrow().clone()) {
            let args = js_sys::Array::of3(&e.to_string().into(), &reason.into(), &report);
            if let Ok(v) = js_sys::Reflect::construct(&class, &args) {
                return v;
            }
        }
    }
    js_error(&e.to_string())
}
```

`check()` returns `Result<(), JsValue>`.

- [ ] **Step 4: The new bindings**

- **`Device`:** `createTimestamps` returns a new `Timestamps { inner: cs::TimestampQueries }`. Add the getters `timestampPeriodNs`, `hasTimestamps` and `isLost`, plus `_debugLose(reason)`.
- **`CommandList`:** `writeTimestamp`, `resolveTimestamps(queries, start, end, buffer, offset: f64)`, `pushGroup`, `popGroup`, `marker` and `setLabel`, each through `self.inner.as_mut()` as the existing methods do.
- **`Resource`:** `setLabel` and a `label` getter (`Option<String>`). `Compute`, `Rasterizer` and `Sampler` get `setLabel`.

In `js/compushady.js`:

```js
/** The GPU device was lost (removed, hung, reset): every later call on it throws this. `report` is
 * null, or `{list, openGroups, lastCompleted, faultAddress, faultResources, details}` with breadcrumbs. */
export class DeviceLost extends Error {
  constructor(message, reason, report) {
    super(message);
    this.name = 'DeviceLost';
    this.reason = reason;
    this.report = report;
  }
}

/** A new device on the WebGPU adapter (not made current). */
export async function requestDevice() {
  await init();
  return new Device(await native.requestDevice());
}
```

- `init()` calls `native.setDeviceLostClass(DeviceLost)` right after the wasm module loads.
- `Device` gains `createTimestamps(count) { return this.handle.createTimestamps(count); }` and the getters `timestampPeriodNs`, `hasTimestamps` and `isLost`, plus `_debugLose(reason)`.
- `CommandList` gains:
  - `writeTimestamp(q, i) { this.handle.writeTimestamp(q, i); }`;
  - `resolveTimestamps(q, [start, stop], buffer, offset = 0) { this.handle.resolveTimestamps(q, start, stop, buffer.handle, offset); }`;
  - `pushGroup`, `popGroup`, `marker` and `setLabel`.
- `Resource` gains `setLabel(label)` and `get label()`; `Compute`, `Rasterizer` and `Sampler` gain `setLabel`.
- Mirror every addition in `compushady.d.ts`.
- Add a README section (Task 13 writes it).

- [ ] **Step 5: Build and run**

Run `cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm 2>&1 | grep -cE "^warning"` (expect `0`), then `node js/build.mjs`, then the browser suite.
Expected: every test passes, the three new ones included. The timestamp test takes its Unsupported branch in Chrome.

- [ ] **Step 6: Commit**

```bash
git commit -m "Add timestamps, labels, groups and DeviceLost to the JS package" -- crates/compushady-wasm/src/lib.rs js/compushady.js js/compushady.d.ts js/test/tests.js
```

- [ ] **Step 7: Full gate**

W, W2 (as Task 4), WASM, JS, L, M.

---

### Task 13: Docs, spec errata, the full gate

**Files:**
- Modify:
  - `README.md` (the Python API sections);
  - `crates/compushady/README.md` (the Rust API sections; its examples run as doctests through `ReadmeDoctests`);
  - `js/README.md`;
  - `docs/superpowers/specs/2026-11-28-timestamps-debugging-design.md` (a new last section, "Errata (2026-12-01)");
  - `crates/compushady/src/command_list.rs` (the doc comment of `barrier_count`, which mentions Metal encoders).

**Interfaces:**
- Consumes: everything above.
- Produces: docs only.

- [ ] **Step 1: Rust README**

Add a section "Profiling and debugging" to `crates/compushady/README.md`, with a `no_run` doctest:

```rust
use compushady::*;
let device = Device::best(BackendKind::platform_default())?;
let queries = device.create_timestamps(2)?;
let ticks = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() })?;
let mut list = device.create_command_list()?;
list.set_label("frame 1");
list.push_group("shadows");
list.write_timestamp(&queries, 0)?;
// ... the pass ...
list.write_timestamp(&queries, 1)?;
list.pop_group()?;
list.resolve_timestamps(&queries, 0..2, &ticks, 0)?;
device.submit(list)?.wait()?;
let t: Vec<u64> = ticks.readback(0, 0)?.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
println!("shadows: {} ms", (t[1] - t[0]) as f64 * device.timestamp_period_ns() / 1e6);
# Ok::<(), compushady::Error>(())
```

The prose of the section covers:
- `Capabilities::timestamps`, and timestamps only between passes (the precision rule of spec §3.1);
- Apple silicon samples at encoder boundaries, and on Metal a `write_timestamp` ends the current encoder;
- labels on every object, with Metal pipelines and samplers stored only (Q12);
- groups nest, close within a list, and close within a render pass when opened there;
- breadcrumbs (`BackendOptions::breadcrumbs`, `COMPUSHADY_BREADCRUMBS=1`), their cost, and what each backend reports;
- `Error::DeviceLost` is sticky;
- the source breaks of Q10 and spec §9.

- [ ] **Step 2: Python and JS READMEs**

- `README.md`: the same section with the Python names. Mention `compushady.DeviceLost` and its dict, `compushady.config.set_breadcrumbs(True)`, and that `DeviceLost` replaces the plain `Exception` raised on device loss before.
- `js/README.md`: the camelCase names, `DeviceLost` with `report`, `requestDevice()`, and that browsers have no timestamps inside encoders (`hasTimestamps` is false).

- [ ] **Step 3: Spec errata**

Append to the spec:

```markdown
## Errata (2026-12-01)

Recorded with the implementation plan (`docs/superpowers/plans/2026-12-01-timestamps-debugging.md`); each item names the plan's open question.

- §3.2, §6.2: Vulkan uses the version-1 entry points (`vkCmdWriteTimestamp`, `vkCmdWriteBufferMarkerAMD`, `vkGetQueueCheckpointDataNV`); compushady enables no synchronization2 (Q3). Slots are reset right before each write (Q3). Values are not masked to `timestampValidBits` (Q4).
- §3.1: "never written" is decided when the resolve is recorded, against lists submitted before then (Q2).
- §3.2, §3.3: on Metal, `TimestampQueries` is a private buffer of resolved ticks; samples go to per-list counter sample buffers, with speculative end samples once a list has written a timestamp (Q5).
- §4: Metal pipeline states and samplers have read-only labels: stored only, as on wgpu. `DescriptorHeap` is named on D3D12 and Vulkan, stored elsewhere (Q12).
- §5: groups may open inside a render pass and must close inside it; on Metal, a group boundary outside a pass ends the open encoder; D3D12 closes and reopens groups at segment boundaries (Q6, Q7).
- §6.1: infallible getters keep answering after a loss (Q9). Full `BackendOptions` literals need `..Default::default()` (Q10).
- §8 test 7: gated on nvidia-smi, not the retired GPU slot lock; run by hand by the user (Q15, user's ruling of <date>).
```

Fill in the date of the user's ruling on Q15, and its content if it differs from the recommendation.

- [ ] **Step 4: Doc comment fixes**

`CommandList::barrier_count`'s doc already says Metal counts encoder boundaries. Add that `encoder_count` counts the encoders themselves.

Then run `cargo doc -j 8 -p compushady --no-deps 2>&1 | grep -cE "^warning"`. Expected: `0`.

- [ ] **Step 5: The full gate, once more, on everything**

W, W2 (`NEW="--test device_lost --test labels --test groups --test timestamps"`), WASM, JS, L, M. Also run the doctests (`cargo test -j 8 -p compushady --doc`) on Windows.

Expected:
- **Rust:** the baseline plus every new test:
  - Windows: `device_lost` 4, `labels` 2, `groups` 4, `timestamps` 3, `device_lost_real` 1 ignored;
  - unit tests: `lost` 5, `groups` 4, `timestamps` 2, `command_list` +2;
  - Metal: `reached` +1.
- **capi:** 5.
- **Python:** `Ran 174`; wgpu error counts as the baseline.
- **JS:** all passed.
- **Warnings:** 0 in WASM and cargo doc.

Put a table of every count into the report.

- [ ] **Step 6: The real-loss commands for the user (Q15)**

Write into the report, without running them, the exact commands of `device_lost_real.rs`'s doc comment for Windows (D3D12, Vulkan), Linux (Vulkan) and Mac (Metal), and what each should print.

- [ ] **Step 7: Commit**

```bash
git commit -m "Document timestamps, labels, groups and device-lost reports" -- README.md crates/compushady/README.md js/README.md docs/superpowers/specs/2026-11-28-timestamps-debugging-design.md crates/compushady/src/command_list.rs
```

---

## Spec coverage

| Spec | Plan |
|---|---|
| §3.1 API, validation, inside-pass refusal, any heap type, never written → 0, rewrite → newest | T4 (core, D3D12, Vulkan), T5, T6; Q2 |
| §3.1 precision (no barrier), barriers (`CopyDst` at `TRANSFER`) | T4 `resolve_timestamps` via `run_with` |
| §3.2 D3D12, Vulkan, wgpu rows; Vulkan resets and masking | T4, T5; Q3, Q4, Q16 |
| §3.3 Apple silicon encoder rules, period correlation | T6; Q5, Q18 |
| §4 labels, `label()`, D3D12/Vulkan/Metal/wgpu mappings, debug utils always on, labels in messages and reports | T2 (DRED names: T7); Q12, Q13 |
| §5 push/pop/marker, nesting, submit error naming groups, 64-byte names, backend mappings, no groups in one-shots | T3; Q6, Q7 |
| §6.1 `Error::DeviceLost`, `DeviceLostReport`, `breadcrumbs`, env switch, `is_lost`, sticky, detection points, report built once | T1, T7; Q8, Q9 |
| §6.2 D3D12 DRED | T7; Q19 |
| §6.2 Vulkan AMD/NV markers, device fault, "no extension" details | T8; Q3 |
| §6.2 Metal encoder execution status | T9 |
| §6.2 wgpu reason only | T1; Q16 |
| §6.3 cost, off by default | T1 (default false), T13 docs |
| §7 Python | T11 |
| §7 C | T10; Q17 |
| §7 JS | T12; Q14, Q16 |
| §8 tests 1, 3 | T4 (`timestamps.rs`), runs on wgpu from T5 and on Metal from T6 |
| §8 test 2 | T6 `metal_encoder_boundaries` |
| §8 test 4 | T2 `labels.rs` |
| §8 test 5 | T3 `groups.rs` |
| §8 test 6 | T1 `device_lost.rs` (+ T7 report shape, T8 markers) |
| §8 test 7 | T7 `device_lost_real.rs` (`#[ignore]`; Q15 USER DECISION) |
| §8 test 8 | T10 (C), T11 (Python), T12 (JS) |
| §8 "everything else on Windows, Linux, Mac" | every task's full gate |
| §9 compatibility and out of scope | Global Constraints; T13 docs. Not built: captures, statistics and occlusion queries, calibrated timestamps, timestamps between draws, crash dumps, in-place recovery. |

## Self-review notes

- **Type and name consistency:**
  - `GroupCmd` (backend, T3) and `GroupEvent` (core, T3) are distinct on purpose: the backend gets borrowed names, the core keeps owned ones.
  - `LostInfo` (T7) is used by T8 and T9 with the same fields.
  - `TimestampsImpl` and the run contract (T4) are used unchanged by T5 and T6.
  - `Device::wrap(inner, breadcrumbs)` (T1) is used by every call site T1 lists.
  - `debug_common` helpers (T1) are used by T2–T8.
- **Signatures that the code may name differently, flagged where they are used:**
  - the default literals of `TextureDesc` and `SamplerDesc` (T2, T3);
  - the field names of `RenderPassDesc`/`ColorTarget` (T3, T4);
  - `Buffer(..., device=)` in Python (T11);
  - `compushady_device_create_buffer`'s argument order (T10);
  - objc2 names in T6 and T9;
  - wgpu's `gpu.checked` (T5).
- **Hard to test by design:** the real hang (T7, Q15), DRED and NV checkpoints only after a real loss, and the Metal encoder status only after a real failure. Each has a pure unit test of its mapping (`assemble`, `stack_at`, `completed_at`, `reached`) and a hook test of the report shape.
