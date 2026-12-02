# Reusable Command Lists Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a command list that is recorded once and submitted many times.
- `Device::create_reusable_command_list()` makes it.
- `CommandList::finish()` turns it into a `RecordedList`.
- `Device::submit_recorded(&RecordedList)` submits it, as often as needed, each time with its own `Fence`.

Per-submit data comes from buffers the application rewrites between submits, including TLAS instances through a new `TlasInstances` object. On D3D12 and Vulkan the recorded native lists are executed again. On Metal and wgpu, whose command buffers are single-use, compushady replays an operation log that every reusable list keeps. The API and the results are the same everywhere. Rust, C, Python and JS.

**Why:** a renderer that runs the same tick every frame spends 0.6–0.8 ms per frame uploading and recording an unchanged list (128 cameras at 256×256 on an RTX 3070, D3D12: about 15% of the frame at 230 fps).

**Architecture:**
- **Core.** A reusable list records exactly like a one-shot list, and also keeps an owned operation log. `finish()` moves its tracker, resources, holds, heaps, accel record, timestamp flags, group events and log into a shared `RecordedList` (an `Arc`). `submit_recorded` then:
  1. **Before the device lock:** asks the native body whether it can execute now. If not (Metal and wgpu always; D3D12 and Vulkan only per Task 1's findings), it replays the log into a one-shot list and submits that through `submit_with`.
  2. **Otherwise:** runs, under the device lock, the parts of today's `submit_with` that depend on the device's current state:
     - the device-state `fixups` and `commit`;
     - the accel checks (walked in record order) and commit;
     - the timestamp merge;
     - heap tracking;
     - breadcrumb registration.

     The recorded body never changes.
- **Backends** get `trait RecordedImpl`, produced by `CommandListImpl::finish`.
  - D3D12 keeps its segment pairs and builds only prefix lists per submit.
  - Vulkan records reusable bodies without `ONE_TIME_SUBMIT`, and takes each prefix from the existing resettable `Logical::pool`.
  - Metal and wgpu don't implement it: they replay.
- **Ownership.** Scratch chunks, binding versions, TLAS instance uploads and copy temporaries stay with the `RecordedImpl` until it drops. Each submit re-tickets them with its own fence value. Every `Fence` holds an `Arc` of the recorded list.
- **`TlasInstances`** stores native instance descriptors, strong BLAS references and a write generation. `build_tlas_from` builds from it as it stands at submit.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), windows 0.62 (D3D12), ash 0.38 (Vulkan), objc2-metal 0.3 (Metal), wgpu 30, wasm-bindgen 0.2.130, ctypes (Python), DXC 1.9.2609.

**Spec:** `docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md` (approved 2026-12-02). Read it in full first; it is binding. The command-lists spec (`2026-11-28-command-lists-design.md`) §3–§6 (tracker, copy-on-write binding versions, lifetimes, TLAS uploads) is binding too.

**Review:** `docs/superpowers/plans/2026-12-02-reusable-command-lists.review.md`. Every finding (B-1, I-1 to I-13, M-1 to M-14) is folded in, by the controller's rulings at its end.

**Depends on:** steps 1–6, all on `main` (`8f116fa`).

## Open questions (with the recommended answers this plan follows)

- **Q1. API shape.**
  - `Device::create_reusable_command_list() -> Result<CommandList>`: an ordinary `CommandList` with a reusable flag.
  - `CommandList::finish(self) -> Result<RecordedList>`.
  - `Device::submit_recorded(&RecordedList) -> Result<Fence>` and `submit_recorded_async`.
  - `RecordedList` is neither `Clone` nor `Copy`; it is `Send + Sync`. Its methods are `label`, `set_label` and a hidden `debug_submit_count`.
  - `submit(list)` still submits a reusable list once.
  - **Rejected:** a flag on `create_command_list` (full literals); a recording closure (it can't cross the bindings); making every list reusable (log and Vulkan begin-flag cost on every list).
- **Q2. Why the flag is set at creation:** Vulkan's begin flags, and the log, which starts with the first operation.
- **Q3. Several submissions in flight.**
  - Allowed.
  - Vulkan bodies are begun with `SIMULTANEOUS_USE`.
  - D3D12 re-executes closed lists, since their allocators are never reset while they live.
  - **Task 1 found (2026-12-02):**
    - **D3D12** refuses re-executing a list still in flight (debug-layer error 553). By the user's ruling of 2026-12-02, `D3d12Recorded` keeps **two native copies**: the recorded one, and one built at `finish` by replaying the log into a fresh native list. Each submit uses the copy whose last value has completed, the older one if both have. `ready()` is false only when both are pending; that submission replays the log.
    - **Vulkan:** `SIMULTANEOUS_USE` costs nothing measurable (under 1% of GPU time on the RTX 3070 and the RX 6650 XT), so bodies use it and `ready()` is always true.

    The results are the same either way; only the CPU cost differs (review B-1, M-8).
  - **Scratch:** a list with builds passes `full = true` on every native submission after the first. The submission number comes from `fetch_add` under the device lock (review I-7).
- **Q4. States between submissions (corrected after review I-1).**
  - Every native submission runs `DeviceState::fixups(&tracker)` and `commit(&tracker, full)` again. Both take `&ListTracker` already.
  - Back-to-back submissions need no state *transitions*. They still get the hazard barriers that the list's writes require.
- **Q5. Fixed at record time** (spec §4.1):
  - push constants;
  - slice `build_tlas`/`build_blas` arguments;
  - regions, clear colours, viewports, scissors, blend constants, index buffers;
  - indirect offsets;
  - binding versions;
  - timestamp resolve runs. These are re-decided at each replay on Metal and wgpu.

  Read at execution: buffer, texture, descriptor-heap and bindless contents, and `TlasInstances`.
- **Q6. `TlasInstances`** (spec §3.2).
  - **Storage:** native descriptors, `max` of them. Unused entries are inactive: a null BLAS address and mask 0 (review M-9).
  - **What `write` keeps:** strong `Blas` clones until the next write (I-4); a generation; and the fence of the last submission that read it. `write` while that fence is pending is `Error::Value` (I-3).
  - **`Built`** for a build from instances records the source and `max`. Updates across sources are refused (I-2).
  - **Submit-time accel checks walk the list's builds in record order.** Builds from instances are resolved at their position. Record-time `check_update` is skipped for them (I-5).
  - **Metal one-shot lists** encode the build at record time. Their submit is refused if the generation changed since (I-6).
- **Q7. Accel and pending references.**
  - `AccelList::commit(&self)`.
  - `PendingBlases::apply` consumes its value (review M-1). Recorded bodies keep the pending references as a cloneable `Vec` of the pairs `apply` takes, and build a `PendingBlases` from it at each submit.
- **Q8. Breadcrumbs.**
  - No backend writes sequence numbers to the GPU (review). Events are `Vec<(u32, GroupEvent)>` today; `finish` turns them into `Arc<[(u32, GroupEvent)]>`.
  - `Lost::record` gets a submission number from a device-wide counter.
  - `assemble` picks the earliest unfinished entry among those that share a reached number.
  - `DeviceLostReport::submission` comes from the core table on every backend, DRED included (M-5).
- **Q9. Lifetimes.**
  - The `Fence` keep (`Vec<Keep>`, where `Keep` is a type alias, review M-1) gets the `Arc<RecordedInner>` as one more item.
  - The binding versions are stamped again on every submit and released when the body drops.
  - The scratch (`accel_scratch` on D3D12, review M-1) is re-ticketed on every submit.
  - **Drop:**
    - D3D12 pairs go back through a new `Logical::release_after(pair, value)` into `pending` (I-9);
    - Vulkan pools and buffers are freed after the last value through the existing deferred path. The graveyard holds buffers only, so command pools need a deferred list of their own (review M-1).
- **Q10. The log** (spec §5.1), on every backend (B-1):
  - **Entries:** `LoggedOp`, one per public recording method. Each holds the pipeline and its record-time `Snapshot`, the touched resources, owned push bytes, regions, pass descriptions, converted instances with `Arc`s of their BLASes, group names and timestamp slots.
  - **Replay** into a fresh one-shot list through the inner `*_with(snapshot, …)` methods. Replay copies the label (M-7).
  - **Metal `finish`** returns the counter samples and scratch its unused recording took.
  - **One-shot lists** keep no log, and keep their snapshot cache.
- **Q11. Swapchains and sparse resources:** unchanged. A native submit waits on `sparse_wait` as today.
- **Q12. Front ends** (spec §7):
  - **C:** parallel instance arrays, as in `compushady_command_list_build_tlas`. The capability goes through the existing capability query, or a new `compushady_device_has_reusable_lists` if there is none (I-12). After `finish` the list handle is invalid whatever the outcome.
  - **Python:** `CommandList(device=None, reusable=False)`; `finish()` returns a `RecordedList` with `submit()`, `submit_async()`, `label` and `set_label()`; `TlasInstances(max, device=None)` (I-11).
  - **JS:** `new CommandList({ reusable })`; `finish()` returns a `RecordedList` with `submit()`; no labels (M-13).

---

## Global Constraints

- **Worktree and git:**
  - Work only in `C:\Users\rober\compushady-reuse` (branch `reusable-lists`, cut from `main` `8f116fa`). Never touch `C:\Users\rober\compushady` or any other `compushady-*` worktree.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first. Never a bare `git commit`, `git add -A`, `git stash` or `--amend`.
  - Short, human commit messages, with no trailers (no `Co-Authored-By`).
  - Never run `cargo fmt`.
  - Never push.
  - Committed text never names a simulator; say "a renderer".
  - Temporary files stay in your scratch area or under `X:/cs-rl-*`. List what you leave on X: and on the remotes in your report.
- **Reports:** write the full report to `task-N-report.md` in `C:\Users\rober\compushady-reuse\.superpowers\sdd\2026-12-02-reusable-command-lists\`. Return only the status, the commits, a one-line gate summary and concerns. Never dispatch subagents.
- **Windows builds:** `CARGO_TARGET_DIR=X:/cs-rl-target`, `CARGO_INCREMENTAL=0`, one cargo job of yours at a time, `-j 8`. Rust suites run with `-- --test-threads=1`.
- **GPU check, platforms, copying sources, commit before every remote run, validation runs, the full gate (W, W2, WASM, JS, L, M):** exactly as in the timestamps plan's Global Constraints (`docs/superpowers/plans/2026-12-01-timestamps-debugging.md`). Substitute this worktree, `X:/cs-rl-target`, `/var/tmp/roberto-br/compushady-reuse` (Linux) and `~/compushady-reuse` (Mac). `$NEW` is this plan's test binaries: `reusable` (Task 2) and `reusable_tlas` (Task 6).
- **Baseline:** Task 1 records it at `8f116fa`. Later tasks compare with it: new tests add to the passed count, and nothing else may change.
- **Compatibility:**
  - Nothing existing changes behaviour.
  - Source breaks: `Capabilities::reusable_lists` and `DeviceLostReport::submission`, for full literals. `Capabilities` is a full literal in all four backends (M-3).
  - The C API only grows.
- **Lessons from steps 1–6:**
  - Find code by symbol (`fn submit_with`, `fn submit_segments`, `fn begin_list`, `fn release_list`, `fn flush_builds`, `Op::BuildTlas`), never by line number.
  - Check every name this plan cites against the code. The code wins: adapt and say so in the report.
  - Every test asserts only what its input can produce. Never weaken an assertion.
  - Metal compiles only on the Mac: fix it there in the same task.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/recorded.rs` (new) | `RecordedList`, `RecordedInner`, `Device::{create_reusable_command_list, submit_recorded, submit_recorded_async}`, the per-submit path and the replay decision. |
| `crates/compushady/src/oplog.rs` (new) | `LoggedOp`, `replay`. |
| `crates/compushady/src/command_list.rs` | The reusable flag and the log; the `*_with(snapshot, …)` split of every recording method; `finish`; `submit_with` split into `submit_parts`; `build_tlas_from` (Task 6). Fake-backend unit tests. |
| `crates/compushady/src/tracker.rs` | A unit test: after `commit`, `fixups` of the same tracker holds no state transitions. |
| `crates/compushady/src/accel.rs` | `AccelList::commit(&self)`; ordered submit-time checks; `Built` with source and count; `TlasInstances`, `Device::create_tlas_instances` (Task 6). |
| `crates/compushady/src/lost.rs` | Submission counter, shared events, the earliest-unfinished rule, `DeviceLostReport::submission`. |
| `crates/compushady/src/types.rs` | `Capabilities::reusable_lists`. |
| `crates/compushady/src/backend/mod.rs` | `CommandListImplDesc { reusable }`; `CommandListImpl::finish` (default `Unsupported`); `trait RecordedImpl { fn ready(&self) -> bool; fn submit(..) }`; `trait TlasInstancesImpl`; `Op::BuildTlasFrom`. |
| `crates/compushady/src/backend/d3d12/{mod,command_list,raytracing}.rs` | `D3d12Recorded`; `Logical::release_after`; instance buffers. |
| `crates/compushady/src/backend/vulkan/{mod,command_list,raytracing}.rs` | Begin flags; prefixes from `Logical::pool`; `VulkanRecorded`; a deferred pool list; instance buffers. |
| `crates/compushady/src/backend/metal/*` | `finish` returns what the unused recording took; `TlasInstancesImpl`, `BuildTlasFrom`; `Capabilities` literal. |
| `crates/compushady/src/backend/wgpu/*` | `Capabilities` literal; `Unsupported` for instances. |
| `crates/compushady/tests/reusable.rs`, `crates/compushady/tests/reusable_tlas.rs` (new) | Integration tests (spec §8). |
| `crates/compushady/examples/resubmit.rs` (new) | Re-record against resubmit (Task 10). |
| `crates/compushady-capi/src/lib.rs` | C API (Task 7). |
| `python/compushady/{_native,__init__}.py`, `test/test_reusable.py` (new) | Python (Task 8). |
| `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`, `js/test/tests.js` | JS (Task 9). |
| `README.md`, `crates/compushady/README.md`, `js/README.md`, the spec | Docs (Task 10). |

Task order: 1 (baseline and spikes), 2 (core on the fake), 3 (the log, which every backend then supports by replay), 4 (D3D12 native), 5 (Vulkan native), 6 (`TlasInstances`), 7 to 9 (C, Python, JS), 10 (measurement, docs, errata).

---

### Task 1: Baseline and spikes

**Files:** none committed except the report.

- [ ] **Step 1: Record the baseline.** Run the full gate (W; W2 with `NEW=""`; WASM; JS; L; M) at `8f116fa`. Write every backend's `test result` lines and the Python totals into the report.
- [ ] **Step 2: D3D12 re-execution in flight (Q3).**
  - In a scratch crate under `X:/cs-rl-spike` (not committed) that uses `windows` 0.62 directly, with the debug layer and GPU-based validation on:
    1. Record one `ID3D12GraphicsCommandList` with a 50 ms busy compute loop and close it.
    2. Execute it twice back to back on one queue without waiting, then signal.
    3. Wait, then check the output and the debug layer messages.
  - Don't reset any allocator while it's in flight (review M-10).
  - Record the exact messages. If the double execution is refused, Task 4 makes `ready()` false while the last value is pending.
- [ ] **Step 3: Vulkan `SIMULTANEOUS_USE` cost.**
  - On Windows (RTX 3070) and Linux, time 10,000 submissions of a 6-dispatch command buffer begun with `SIMULTANEOUS_USE` against the same commands begun with no flags. Measure CPU time per submit, and GPU time per execution with timestamps.
  - If `SIMULTANEOUS_USE` costs more than 5% of GPU time on either machine, Task 5 begins bodies with no flags and makes `ready()` false while the previous submission is pending.
- [ ] **Step 4: Report** the baseline and both findings.

---

### Task 2: Core: `RecordedList`, `finish`, `submit_recorded` (fake backend)

The API, the per-submit path and the breadcrumb change, proven on the fake backend. Real backends return `Unsupported` from `finish`, and their `reusable_lists` stays false until Task 3.

**Files:**
- Create: `crates/compushady/src/recorded.rs`, `crates/compushady/tests/reusable.rs`
- Modify:
  - `crates/compushady/src/command_list.rs`: `struct CommandList` gets `reusable: bool`; `create_reusable_command_list`; `finish`; the `submit_with` split; the fake backend;
  - `crates/compushady/src/accel.rs`: `AccelList::commit(&self)`; the ordered checks;
  - `crates/compushady/src/lost.rs`, `crates/compushady/src/groups.rs`;
  - `crates/compushady/src/types.rs`;
  - `crates/compushady/src/backend/mod.rs`;
  - every backend's `create_command_list` (takes the desc) and its `Capabilities` literal (`reusable_lists: false`), Metal included (M-3);
  - `crates/compushady/src/lib.rs`.

**Interfaces:**
- **Public:**
  - `Device::{create_reusable_command_list, submit_recorded, submit_recorded_async}`;
  - `CommandList::finish`;
  - `RecordedList::{label, set_label}`, `#[doc(hidden)] debug_submit_count`;
  - `Capabilities::reusable_lists`;
  - `DeviceLostReport::submission`.
- **Backend:**

  ```rust
  pub(crate) struct CommandListImplDesc { pub reusable: bool }

  pub(crate) trait RecordedImpl: Send + Sync {
      /// Whether the body can execute now. False makes the core replay the log for this
      /// submission (Q3).
      fn ready(&self) -> bool { true }
      /// Execute the body again behind a fresh prefix built from `fixups` (and a full barrier
      /// when `full`); re-ticket what the body holds with the new fence value.
      fn submit(&self, fixups: &[BarrierImpl], full: bool) -> Result<Arc<dyn FenceImpl>>;
  }

  // on CommandListImpl, with a default body:
  fn finish(self: Box<Self>) -> Result<Box<dyn RecordedImpl>> { Err(Error::Unsupported("reusable command lists".into())) }
  ```

  The types are those of today's `CommandListImpl::submit` (`BarrierImpl`, `Arc<dyn FenceImpl>`); the code wins.

- [ ] **Step 1: Failing fake-backend unit tests** in `mod tests` of `command_list.rs`.
  - Give the fake a `FakeRecorded` (a switchable `ready`, a submit counter, and the fixups and `full` of each submit in the `Log`, plus a drop counter). `FakeList::finish` returns it.
  - Tests:
    - `finish_needs_a_reusable_list`: a list from `create_command_list`, then `finish()`, is `Error::Value`.
    - `finish_refuses_an_open_group` and `finish_refuses_an_open_pass`: both `Error::Value`.
    - `a_recorded_list_submits_many_times`: three `submit_recorded` give three fences, `debug_submit_count() == 3`, and the fake saw three submits.
    - `resubmits_need_no_transitions`: a list that writes a buffer, submitted twice. The second submit's fixups hold no barrier whose before and after access differ (I-1); hazard barriers are allowed.
    - `fixups_follow_the_device_state`: submit list A (UAV write of B), then a one-shot copy from B, then A again. A's third submit carries the copy-source → UAV transition.
    - `builds_submit_full_after_the_first`: a reusable list holding an `AccelList` entry (no real build: the fake has no ray tracing, M-6). The first submit has `full == false` from the build rule; the second and third have `true`.
    - `the_fence_keeps_the_recorded_list`: drop the `RecordedList` right after `submit_recorded`. `FakeRecorded` is dropped only when the fence is.
    - `a_lost_device_refuses_submit_recorded`: `debug_lose`, then `Error::DeviceLost`.
    - `submit_takes_a_reusable_list_once`: `submit(list)` on a reusable list works.
  - Run them and see them fail.
- [ ] **Step 2: Split `submit_with`.**
  - Move everything from the device lock to the end into `fn submit_parts(&self, parts: &SubmitParts<'_>, backend: impl FnOnce(&[BarrierImpl], bool) -> Result<Arc<dyn FenceImpl>>) -> Result<Fence>`. Keep today's order and lock scope.
  - `submit_with` calls it with `inner.submit`.
  - The whole `--lib` suite must pass unchanged.
- [ ] **Step 3: `finish`, `RecordedList` and `submit_recorded`.**
  - `finish` runs `submit`'s record-once checks: usable, no open pass, groups closed. It moves the parts and the body into `RecordedInner { parts, body: Option<Box<dyn RecordedImpl>>, log: Vec<LoggedOp>, submits: AtomicU64 }`.
  - The log is empty until Task 3. On `Unsupported` from the backend, `finish` returns `Unsupported` until Task 3 makes the log the fallback.
  - `submit_recorded`:
    1. same device, alive;
    2. if `body` is `None` or `!body.ready()`, replay the log (Task 3; until then this path returns `Unsupported`);
    3. otherwise `submit_parts` with a closure that takes `n = submits.fetch_add(1)` inside the lock (I-7) and calls `body.submit(fix, full || (parts.has_builds && n > 0))`;
    4. push the `Arc<RecordedInner>` into the fence's keep.
  - `has_builds` is "the accel record holds at least one build". Add the accessor `AccelList` lacks (M-1).
- [ ] **Step 4: Accel.**
  - `AccelList::commit(&self)`.
  - `check_submit` walks the recorded builds in order. This doesn't change results for one-shot lists; it prepares Task 6 (I-5).
- [ ] **Step 5: Breadcrumbs (Q8).**
  - Events become `Arc<[(u32, GroupEvent)]>` at `finish` (`into_events` today returns `Vec<(u32, GroupEvent)>`).
  - `Lost` gets `submissions: AtomicU64`, and `record` takes the submission number.
  - `assemble` picks the earliest unfinished entry among those holding the highest reached number, else the last of them.
  - `DeviceLostReport::submission` is filled from that entry. Note that `DeviceLostReport::list` is the list's label (M-1).
  - Pure unit tests in `lost.rs`:
    - two entries with identical events, the first done: the second is picked;
    - two entries with identical events, neither done: the first is picked.
- [ ] **Step 6: Tracker unit test** in `tracker.rs`: after `commit(&t)`, `fixups(&t)` holds no barrier whose before and after access differ.
- [ ] **Step 7: Run** the unit tests until they pass, with `--lib` green.
- [ ] **Step 8: Write `tests/reusable.rs`.** Every test skips without `reusable_lists`, printing `println!("skipped: …")`.
  - `counter_runs_once_per_submit`: a shader adds 1 to `data[0]`. Submit 5 times without waiting, wait for the last fence. `data[0] == 5`.
  - `upload_between_submits`: an Upload buffer copied into a Default buffer, then doubled. For `k in 1..=3`: upload `k`, submit, wait, read back `2 * k`.
  - `indirect_arguments_are_read_at_execution`: change the args between submits; the number of groups that ran follows.
  - `rebinding_does_not_reach_a_finished_list`: bind buffer A, record, `finish`, rebind to B, submit. A is written and B untouched.
  - `fixups_between_reusable_and_one_shot_lists`: a texture written by the recorded list, read by a one-shot copy, written again. Each readback is right.
  - `drop_while_in_flight`: a 50 ms busy loop is submitted, the `RecordedList` dropped, then the fence waited. The result is right, and `clean(&device)` passes.
  - `timestamps_in_a_recorded_list`: write, dispatch, write, resolve; 3 submits with a wait each. `end >= start`, and the values change between submits.
  - `labels_and_groups`: the label round-trips, and a resubmitted list with groups validates cleanly.
  - `bindless_recorded_list`: a pipeline with bindless slots, recorded and submitted 3 times. The results are right (the D3D12 multi-segment path, I-13).
  - `finish_errors` and `submit_once`: spec test 9.
- [ ] **Step 9: Commit** (`Add recorded command lists to the core`) and run the full gate. `reusable` prints skips everywhere.

---

### Task 3: The operation log (every backend; replay on Metal and wgpu)

**Files:**
- Create: `crates/compushady/src/oplog.rs`
- Modify: `crates/compushady/src/command_list.rs` (every recording method), `crates/compushady/src/recorded.rs`, `crates/compushady/src/render_pass.rs` (owned pass descriptions), `crates/compushady/src/backend/metal/command_list.rs` (`finish` returns pool items), every backend's `Capabilities` (`reusable_lists: true`).

- [ ] **Step 1: Split every recording method** into a public wrapper and an inner `*_with(snapshot, …)`:
  - the methods: `dispatch`, `dispatch_indirect`, `dispatch_rays`, `draw*`, `dispatch_mesh*`, `begin_render`/`end_render` and the in-pass commands, `clear`, `copy`, `build_blas`, `build_tlas`, `barrier`, `push_group`/`pop_group`/`marker`, `write_timestamp`, `resolve_timestamps`, `set_viewport`, `set_scissor`, `set_blend_constant`, `set_index_buffer`;
  - the wrapper captures the pipeline's current snapshot, as `bindings_of` does now. One-shot lists keep their snapshot cache (M-7);
  - when the list is reusable, the wrapper pushes a `LoggedOp` (Q10) before calling the inner;
  - `build_tlas_from` gets its entry in Task 6 (M-4);
  - one-shot lists don't change. Run the whole suite on every Windows backend before going on.
- [ ] **Step 2: `replay`.**
  - Create a one-shot list, copy the label, and call each entry's inner `*_with` with its stored snapshot. The timestamp written runs are re-decided there (M-7).
  - `finish` on a backend whose `CommandListImpl::finish` is `Unsupported` keeps the log and sets `body: None`.
  - Metal's `finish` hook returns the counter samples and scratch its unused recording took. Add `CommandListImpl::discard(self: Box<Self>)` (default: drop). Metal implements it, and wgpu uses the default.
  - `submit_recorded` replays when `body` is `None` or `!ready()`, and submits through `submit_with`, before any device lock.
  - A replayed submission registers in the in-flight table under the *recorded* list's id, with the recorded events (`Arc`), not as a new list. Otherwise the earliest-unfinished rule can't group a recorded list's submissions (Task 2 concern 3).
- [ ] **Step 3: Unit tests on the fake** (`finish` returns `Unsupported`):
  - the replay produces the same backend op sequence as the original recording (the fake logs ops);
  - a rebind after `finish` doesn't reach the replay;
  - the push bytes and copy regions are the recorded ones;
  - the label is copied.
- [ ] **Step 4: Turn on `reusable_lists`** on all four backends: Metal and wgpu replay, and D3D12 and Vulkan replay until Tasks 4 and 5 give them native bodies.
- [ ] **Step 5: Run** `reusable` everywhere: Metal with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, and wgpu on all three machines. Then the full gate. Commit (`Replay recorded lists from an operation log`).

---

### Task 4: D3D12 native resubmission

**Files:** `crates/compushady/src/backend/d3d12/{mod.rs,command_list.rs}`.

- [ ] **Step 1: `Logical::release_after(pair, value)`.** It closes the pair if needed and puts it in `pending` with `value`, as `submit_segments` does for executed pairs (I-9).
- [ ] **Step 2: `finish`** produces a `D3d12Recorded` with two copies (Q3, spec §5.2):
  - **Copy 0** is the list just recorded. Close every segment once and keep the pairs.
  - **Copy 1:** replay the core's log into a fresh D3D12 native list and close it. The core calls a new `CommandListImpl::finish_with_second(self, second: Box<dyn CommandListImpl>)`, or the equivalent the code suggests; the code wins. Copy 1 has its own pairs, decaying maps, scratch, uploads and temporaries.
  - **Shared:** the binding versions, held once.
  - For each copy:
  - keep each segment's `decaying` map. The prefix code borrows it, so no clone is needed (M-2);
  - move in `keep`, the binding `versions` (not drained), `accel_scratch` (not given back), and the pending TLAS references as a cloneable `Vec` (Q7);
  - drop an empty last segment.
- [ ] **Step 3: `D3d12Recorded::submit`.**
  - Pick the copy whose `last` is at most `GetCompletedValue()`, the older one if both are.
  - Build the prefix lists only, from pool pairs and that copy's decaying maps, and call `ExecuteCommandLists([prefix, segment])` per segment, without `Close()` on the kept ones.
  - Signal once. The prefix pairs go to `pending`.
  - Stamp the shared versions, re-ticket that copy's scratch, and apply a `PendingBlases` built from that copy's kept `Vec`.
  - Store the value as that copy's `last`.
  - `ready()` is true when either copy's `last` has completed.
- [ ] **Step 3b: If `rays-indirect` is merged by now:** `dispatch_rays_indirect` takes per-list *patch* chunks from a device pool (D3D12: `patches` in `backend/d3d12/command_list.rs`, returned at submit and on drop; Metal: returned at submit). Treat them exactly like `accel_scratch`: kept per native copy, re-stamped with each submit's fence value, and returned on drop. Otherwise a re-executed copy copies into, and runs `ExecuteIndirect` from, chunks another list has taken, which silently corrupts the dispatch on the GPU (merge note from the rays-indirect session, 2026-12-02). Add the `LoggedOp` for it (Task 3's report says what that takes), and a test that submits a recorded `dispatch_rays_indirect` while one-shot ones run in between.
- [ ] **Step 4: Drop.** For each copy, with that copy's `last`:
  - the pairs through `release_after(pair, last)`;
  - the scratch through `give_back_scratch(chunks, last)`, or 0 if never submitted;
  - the keep items into `garbage`.
- [ ] **Step 4b: Tests** (added to `tests/reusable.rs`, D3D12 and every backend):
  - `two_frames_in_flight`: submit the same recorded list 6 times, waiting only for the fence from two submits earlier, with `COMPUSHADY_TEST_DEBUG=1`. No debug-layer error 553, and the results are right.
  - `three_deep_replays`: submit 3 times without waiting, each submission running a 50 ms busy loop so that none completes early. A hidden `RecordedList::debug_replays()` counter reads 1 on D3D12 (the third submit), 0 on Vulkan (`SIMULTANEOUS_USE`), and 3 on Metal and wgpu (always replayed). The results are right everywhere.
- [ ] **Step 5: Run** `reusable` on D3D12 with and without `COMPUSHADY_TEST_DEBUG=1`, then the full gate. Commit (`Resubmit recorded lists on D3D12`).

---

### Task 5: Vulkan native resubmission

**Files:** `crates/compushady/src/backend/vulkan/{mod.rs,command_list.rs}`.

- [ ] **Step 1: Begin flags.**
  - `begin_list` takes `reusable`. Reusable bodies begin with `SIMULTANEOUS_USE`, or no flags per Task 1.
  - Their pool is created without `TRANSIENT` and stays out of `lists_free` while the `VulkanRecorded` lives.
- [ ] **Step 2: Prefixes from `Logical::pool`** (the existing resettable pool `submit_async` uses, M-12). Each prefix buffer is recycled when its timeline value is reached.
- [ ] **Step 3: `finish`:**
  - `flush_builds()` first (I-8);
  - then append `host_barrier` and end `cmd`, as `submit_list` does;
  - move in the pool and `cmd`, the TLAS instance buffers, the versions, the scratch and the pending references.
- [ ] **Step 4: `VulkanRecorded::submit`:**
  - record a prefix only when there are fixups or `full`;
  - one `vkQueueSubmit` of `[prefix?, cmd]`, with the timeline signal and `sparse_wait` as today; the synchronous `vkFence` path without timeline semaphores;
  - stamp, re-ticket, apply;
  - `ready()` per Task 1 Step 3.
- [ ] **Step 5: Drop.** The graveyard holds buffers only (M-1), so add a deferred list of `(VkCommandPool, value)` to `Logical`. `collect()` destroys the pools whose value has been reached. The instance buffers go to the graveyard.
- [ ] **Step 5b: Breadcrumbs.** `main`'s Vulkan breadcrumbs write marker slots and tickets into the command buffer at record time (`MarkerSlot`; "own each marker slot by the list last submitted into it"), and a resubmitted body repeats them. Check that hung-list naming still names the recorded list. Add a unit test of the slot logic with a list submitted twice, and fix it if needed.
- [ ] **Step 6: Run** `reusable` on Windows and Linux Vulkan with `COMPUSHADY_TEST_DEBUG=1` (grep for `VUID` and `SYNC-HAZARD`), and on MoltenVK. Then the full gate. Commit (`Resubmit recorded lists on Vulkan`).

---

### Task 6: `TlasInstances` and `build_tlas_from`

**Files:**
- Create: `crates/compushady/tests/reusable_tlas.rs`
- Modify:
  - `crates/compushady/src/accel.rs`;
  - `crates/compushady/src/command_list.rs` (`build_tlas_from` and its `LoggedOp`);
  - `crates/compushady/src/backend/mod.rs` (`TlasInstancesImpl`, `DeviceImpl::create_tlas_instances`, `Op::BuildTlasFrom`);
  - `crates/compushady/src/backend/{d3d12,vulkan,metal}/raytracing.rs`;
  - `crates/compushady/src/backend/wgpu/mod.rs` (`Unsupported`).

- [ ] **Step 1: Failing tests** in `reusable_tlas.rs`, skipping without `raytracing` and `reusable_lists`. They use a unit-box BLAS, a `TlasInstances` of `max` 2, a one-shot list that does the `Build` from the instances, and a recorded list that `Update`s from them and casts one `RayQuery` along +x from the origin, writing the hit `t` (I-10).
  - `moving_instance_between_submits`: `write` the box at x = 2, 3, 4 between submits, waiting each time. `t` is 1.5, 2.5, 3.5 (±1e-3).
  - `count_changes_between_writes`: write 2 boxes, submit, write 1, submit. The second ray misses where the dropped box was.
  - `update_with_other_blases_is_refused_at_submit`: write a different BLAS between submits. `submit_recorded` is `Error::Value` naming the TLAS.
  - `write_while_in_flight_is_refused`: `write` right after a submit, before waiting, is `Error::Value`.
  - `update_across_sources_is_refused`: `Build` from a slice, then `Update` from instances, is refused (I-2).
  - `blas_kept_alive`: drop the `Blas` handle after `write`, then submit. The result is right, and validation is clean (I-4).
  - `overlapping_submissions_with_builds`: 5 submits without waiting, then one wait. Validation is clean and the last `t` is right (spec test 11).
  - `metal_one_shot_generation`: on Metal only, a one-shot list recorded before a `write` and submitted after it is refused (I-6).
- [ ] **Step 2: Core.**
  - **`TlasInstances`:**
    - `{ inner, max, state: Mutex<Written> }`;
    - `Written { blases: Vec<Blas>, flags: Vec<InstanceFlags>, count, generation, last_reader: Option<Weak fence or value> }`;
    - `write` checks `count <= max` and that no reader is pending (I-3). It converts the instances with `Tlas::instances_impl`'s conversion (M-1: it is a `Tlas` method, so factor the conversion out to a free function both call), writes them, and stores the rest.
  - **`build_tlas_from`** records an `AccelList` entry with source "instances" and `max`. At submit, the ordered `check_submit` resolves it against `Written` at its position (I-5).
  - **Each submit** that holds such builds:
    - adds the `Written` BLAS clones to the fence's keep (I-4);
    - sets `last_reader`;
    - passes the pending TLAS→BLAS references to the backend as `&[PendingTlasFrom]`, a new parameter of `RecordedImpl::submit` and `CommandListImpl::submit`.
  - **`Built`** gains the source and count. An `Update` against a build of the other source is `Error::Value` (I-2).
- [ ] **Step 3: D3D12 and Vulkan.**
  - The `TlasInstancesImpl` is a host-visible buffer of `max` native descriptors. Unused entries are inactive: a null BLAS address and mask 0 (M-9).
  - `BuildTlasFrom` records a build of `max` instances from that buffer's address.
- [ ] **Step 4: Metal.**
  - Recorded lists re-encode, so `BuildTlasFrom` reads the count, the BLAS set and the residency from `Written` at encode time.
  - One-shot lists encode at record time. They store the generation they encoded, and the core refuses a submit whose generation has changed since (I-6).
- [ ] **Step 5: Run** `reusable_tlas` on D3D12, Vulkan (Windows, Linux, MoltenVK) and Metal, with validation. Then the full gate. Commit (`Build TLASes from instance objects`).

---

### Task 7: C API

**Files:** `crates/compushady-capi/src/lib.rs` (and its unit tests).

- [ ] **Step 1: The spec §7 functions.**
  - `CompushadyRecordedList` is opaque.
  - Expose `DeviceLostReport::submission` in the C report struct, appended at the end (Task 2 concern 5).
  - `finish` takes the list out of its `Mutex<Option<..>>` the way `compushady_device_submit` does, so the handle is invalid whatever the outcome (I-12).
  - `compushady_tlas_instances_write` takes the same parallel arrays as `compushady_command_list_build_tlas`.
  - Find the existing capability query by symbol. If none exists, add `compushady_device_has_reusable_lists(device) -> int32_t`.
- [ ] **Step 2: capi tests**, skipping without the capability (spec test 14, C):
  - finish and submit 3 times, counting;
  - upload between submits;
  - a rebind after finish;
  - finish of a plain list, which returns `COMPUSHADY_ERROR_VALUE`.
- [ ] **Step 3: Full gate. Commit** (`Recorded lists in the C API`).

---

### Task 8: Python

**Files:** `python/compushady/_native.py`, `python/compushady/__init__.py`, `test/test_reusable.py` (new).

- [ ] **Step 1: The spec §7 Python names**, in the existing shape (I-11):
  - `CommandList(device=None, reusable=False)`;
  - `finish()` returns `RecordedList` with `submit()`, `submit_async()`, `label`, `set_label()`;
  - `TlasInstances(max_instances, device=None)` with `write(...)`, taking the instance description `build_tlas` takes;
  - `CommandList.build_tlas_from`.
  - `test_submit_twice_raises` stays for plain lists.
- [ ] **Step 2: `test/test_reusable.py`:** spec test 14 for Python (tests 1, 2, 4 and 10). Read the capability the way the existing Python tests do; find it by symbol.
- [ ] **Step 3: Full gate** (Python on every platform and backend). Commit (`Recorded lists in Python`).

---

### Task 9: JS

**Files:** `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`, `js/test/tests.js`.

- [ ] **Step 1:** `new CommandList({ reusable })`; `finish()` returns `RecordedList` with `async submit()`; typings. No labels and no `TlasInstances` (M-13).
- [ ] **Step 2: Browser tests:** spec test 14 for JS (tests 1, 2 and 4). They replay, since browsers run on wgpu.
- [ ] **Step 3: Full gate with JS. Commit** (`Recorded lists in JS`).

---

### Task 10: Measurement, docs, spec errata, the full gate

**Files:**
- Create: `crates/compushady/examples/resubmit.rs`
- Modify: `README.md`, `crates/compushady/README.md`, `js/README.md`, the spec.

- [ ] **Step 1: `examples/resubmit.rs`.**
  - The list: 6 compute dispatches (two indirect), a TLAS update from `TlasInstances`, a `dispatch_rays`, and 3 timestamp writes and a resolve. Skip the ray tracing parts without the capabilities.
  - 1,000 frames each way, one frame in flight. Print the median CPU time per frame:
    - **re-record:** create, record, submit, wait;
    - **resubmit:** write the per-frame data, `submit_recorded`, wait.
  - Run it on D3D12, Vulkan (Windows and Linux), Metal and wgpu, and put the table in the report.
  - **Expected:** on D3D12 and Vulkan, resubmit's CPU time before the wait is under a quarter of re-record's. If they miss it, stop and report rather than tune.
- [ ] **Step 2: Docs.**
  - A "Reusable command lists" section in `crates/compushady/README.md` after "Command lists": the record-once loop, the two-frame pattern, the rules of spec §4.1, the Metal one-shot rule of §3.2, and §4.2's narrowed rule: a resource written then read in a list transitions back at every resubmission.
  - The backend table gets a "Reusable lists" row: D3D12 and Vulkan native, Metal and wgpu replayed.
  - The same in `README.md` (Python) and `js/README.md`.
- [ ] **Step 3: Spec errata:** every departure, including the Task 1 findings, in a dated "Errata" section of the spec.
- [ ] **Step 4: The full gate** on every platform, compared against Task 1's baseline. Commit (`Document reusable command lists`).

---

## Merge note: `dispatch_rays_indirect` (2026-12-02)

`dispatch_rays_indirect` is being implemented on branch `rays-indirect` (worktree `compushady-rays-indirect`). Whichever of the two branches merges second rebases onto the other, and then:
- **D3D12:** the per-list `patches` pool is handled like `accel_scratch`: kept per native copy of a recorded list, re-stamped at every submit, returned on drop.
- **Metal:** recorded lists replay, so `finish` must return the patches the discarded recording took, as it returns its scratch and counter samples.
- **The log:** a `LoggedOp` for `DispatchRaysIndirect`.

The rays-indirect session has recorded the same rule on its side.

## Spec coverage

| Spec | Tasks |
|---|---|
| §3.1 API | 2, 3 |
| §3.2 `TlasInstances` | 6 |
| §4.1 record-time data | 2, 3 (tests), 10 (docs) |
| §4.2 states | 2 |
| §4.3 overlap | 1, 2, 4, 5, 6 (test) |
| §4.4 lifetimes | 2, 4, 5 |
| §4.5 errors | 2, 6 |
| §5.1 the log | 3 |
| §5.2 D3D12 | 4 |
| §5.3 Vulkan | 5 |
| §5.4 Metal, wgpu | 3, 6 |
| §6 device-lost reports | 2 |
| §7 front ends | 7, 8, 9 |
| §8 tests 1–9, 12 | 2 |
| §8 tests 10–11 | 6 |
| §8 test 13 | 2 |
| §8 test 14 | 7, 8, 9 |
| §9 open points | 1 |

## Self-review notes

- **The log lands before the native paths (Task 3).** From then on every backend supports reusable lists correctly. Tasks 4 and 5 only make D3D12 and Vulkan cheaper, and their fallback (`ready() == false`) has a working path from the start (review B-1).
- **Task 3 touches every recording method.** It is the largest diff and behaviour-neutral for one-shot lists, so Step 1 ends with the whole suite on every Windows backend.
- **Task 6 changes when TLAS→BLAS references are applied** (at submit, from the instances), but only for `build_tlas_from`. `build_tlas` keeps its path.
- **The expected effect, measured in Task 10:** the per-frame CPU cost of an unchanged list drops from recording it (0.6–0.8 ms for a 6-pass ray tracing tick on an RTX 3070) to a queue submit and a small barrier prefix.
