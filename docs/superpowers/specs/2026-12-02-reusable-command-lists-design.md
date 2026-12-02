# Reusable command lists

Status: approved by the user 2026-12-02, after the plan review (`docs/superpowers/plans/2026-12-02-reusable-command-lists.review.md`) was folded in. This builds on:
- command lists (`2026-11-28-command-lists-design.md`), which deferred reuse in §3, point 4;
- acceleration structures on command lists;
- timestamps and debugging (`2026-11-28-timestamps-debugging-design.md`).

Plan: `docs/superpowers/plans/2026-12-02-reusable-command-lists.md`.

## 1. Problem

`Device::submit` and `CommandList::submit` consume the list, so a renderer that runs the same sequence of passes every frame records it again every frame. Measured on a ray tracing tick of 6 passes for 128 cameras at 256×256 (RTX 3070, D3D12):
- uploading the frame constants and recording the list cost 0.6–0.8 ms of CPU per frame;
- the GPU work is 3.0 ms, but submit-to-wait is 4.3–4.8 ms;
- the commands are identical every frame. Only the data in a few buffers changes.

What makes a second submission impossible today:
- **The backend `submit` consumes the native list.**
  - D3D12 returns its allocator and list pairs to the pool, which resets them before reuse.
  - Vulkan begins command buffers with `ONE_TIME_SUBMIT`.
  - Metal and wgpu command buffers can be committed only once.
- **What a submit does is done once.** Scratch chunks go back to the pool, binding versions are drained and stamped with one fence value, TLAS instance uploads move into one fence, and pending TLAS→BLAS references are applied and consumed.
- **TLAS instances are fixed at record time.** `build_tlas` writes them into an upload buffer when the build is recorded (and Metal encodes the whole build then). A list that is submitted again would rebuild the same scene every time.

## 2. Goal

- **A list recorded once and submitted many times.** Each submission has its own `Fence`. Several submissions may be in flight at once.
- **The same results as recording the list again** before every submit. The exception is data that is fixed at record time (§4.1), which is documented.
- **Low per-submit CPU cost on D3D12 and Vulkan:** a queue submit, plus a small prefix of barriers when the device state differs from what the list expects.
- **Metal and wgpu support the same API by re-encoding a log.** Their saving is the application's own recording only.
- **Per-submit data through buffers.** The application rewrites buffers between submits, as with indirect arguments. TLAS instances get an object of their own (§3.2), so animated scenes work.
- **Front ends:** Rust, C, Python and JS.

Out of scope:
- secondary lists and bundles called from other lists;
- recording on several threads;
- editing a recorded list;
- swapchain images in lists. They aren't in lists today, and `present` stays outside them.

## 3. API

### 3.1 Recorded lists

```rust
impl Device {
    /// A command list that `finish` can turn into a `RecordedList`. It records like any
    /// list, and can also be submitted once with `submit`.
    pub fn create_reusable_command_list(&self) -> Result<CommandList>;
    /// Submit a recorded list. It may be called again before earlier submissions complete.
    pub fn submit_recorded(&self, list: &RecordedList) -> Result<Fence>;
    pub fn submit_recorded_async(&self, list: &RecordedList) -> GpuFuture;
}

impl CommandList {
    /// Close the list for reuse. Fails on a list from `create_command_list`, on a poisoned
    /// list, with a render pass open, or with a debug group open (as `submit` does). The
    /// list is consumed either way.
    pub fn finish(self) -> Result<RecordedList>;
}

/// A finished reusable list. Not Clone; Send + Sync. Dropping it while submissions are in
/// flight is safe: each submission's fence keeps it alive.
pub struct RecordedList { /* Arc */ }

impl RecordedList {
    pub fn label(&self) -> String;
    pub fn set_label(&self, label: &str);
}

pub struct Capabilities {
    // ...
    /// `create_reusable_command_list`, `finish` and `submit_recorded`: D3D12 and Vulkan
    /// execute the recorded native lists again; Metal and wgpu re-encode (§5.4).
    pub reusable_lists: bool,
}
```

The flag is set at creation for two reasons:
- Vulkan fixes a command buffer's begin flags when it starts.
- A reusable list logs its operations from the first one (§5.1).

The rejected alternatives:
- a flag on `create_command_list` would break callers that write full struct literals;
- making every list reusable would charge every one-shot list for the log, and on Vulkan for dropping `ONE_TIME_SUBMIT`.

### 3.2 TLAS instances from an object

```rust
impl Device {
    /// Room for `max_instances` instances, in the backend's native layout.
    pub fn create_tlas_instances(&self, max_instances: u32) -> Result<TlasInstances>;
}

pub struct TlasInstances { /* … */ }

impl TlasInstances {
    pub fn max_instances(&self) -> u32;
    /// Replace the instances. `Error::Value` while a submitted build that reads them has not
    /// completed.
    pub fn write(&self, instances: &[TlasInstance<'_>]) -> Result<()>;
}

impl CommandList {
    /// Build or update `tlas` from what `instances` holds when the list is submitted.
    pub fn build_tlas_from(&mut self, tlas: &Tlas, instances: &TlasInstances, mode: BuildMode) -> Result<()>;
}
```

- **What `write` stores:**
  - the instances, converted to the native layout:
    - D3D12: `D3D12_RAYTRACING_INSTANCE_DESC`;
    - Vulkan: `VkAccelerationStructureInstanceKHR`;
    - Metal: `MTLAccelerationStructureUserIDInstanceDescriptor`;
  - strong references to their BLASes, kept until the next `write`;
  - a write generation.
- **What a submission does with them.** Every submission that reads the instances:
  - adds the BLAS set to its fence, so the BLASes outlive the GPU's use of them;
  - records its fence as the instances' last reader;
  - applies the TLAS→BLAS references the TLAS then holds.
- **The instance count is fixed when the build is recorded** on D3D12 (`NumDescs`) and Vulkan (`primitiveCount`). So a build from instances always builds `max_instances` entries, and `write` makes the unused entries inactive: a null BLAS address and mask 0. Applications should size `max_instances` close to the real count, because inactive entries still cost build time.
- **Checks.** The rules for `BuildMode::Update` (the same BLASes, instance flags and count as the build it refits) are checked at each submit. The check walks the list's builds in record order, and resolves each build from instances at its position against what `write` stored. A TLAS built from instances and then updated from a slice, or the other way round, is refused. A failed check is `Error::Value` naming the TLAS, and nothing is submitted.
- **Metal one-shot lists.** Metal encodes a one-shot list's builds when they are recorded. A one-shot list that recorded a `build_tlas_from` and is submitted after another `write` to the same instances is refused (`Error::Value`), instead of building from stale data. Recorded lists re-encode at every submit (§5.4), so they always see the current instances. Portable code writes the instances before recording a one-shot list that reads them.
- **One-shot lists** can use `build_tlas_from` too, with the same result as `build_tlas`.
- **wgpu:** `Unsupported`, as for all ray tracing there.

## 4. Semantics

### 4.1 Fixed at record time

A recorded command always uses what was current when it was recorded:
- **push constants;**
- **the arguments of `build_tlas` and `build_blas`:** the instance slice, transforms and geometry counts. `build_tlas_from` is the way to change instances (§3.2);
- **copy regions, clear colours, viewports, scissors, blend constants and index buffer bindings;**
- **the offset of indirect arguments;**
- **the binding versions.** Rebinding a pipeline after `finish` does not change the recorded list. This is today's rule for unsubmitted lists (command-lists spec §4), extended to the list's whole life;
- **timestamp resolve runs.** A slot counts as written if the list, or a list submitted earlier, wrote it when the resolve was recorded. This is today's rule (timestamps spec §3.1). On Metal and wgpu, which re-encode, the runs are decided again at each submit.

Read when the GPU runs the command, as today:
- the contents of buffers and textures, including indirect arguments;
- the contents of descriptor heaps and bindless slots;
- `TlasInstances` (§3.2).

Data that changes per submission lives there.

### 4.2 Resource states

- Barriers inside a recorded list depend only on the list's own uses. Its first use of each resource is its entry state, as for any list (command-lists spec §6).
- At **every** submission, compushady computes the barriers from the device's current state to the list's entry states, puts them in a prefix that runs before the list, and records the list's exit states as the device's new state.
- Two back-to-back submissions of the same list need no state *transitions* for a resource whose first and last uses in the list are the same kind. They still get the hazard barriers the list's writes require, as any two consecutive lists do: a write followed by a write or a read of the same resource.
- A resource that a list first writes and then reads (or the other way round) gets a transition back to its entry state at every resubmission. That is correct and costs one barrier in the prefix.
- A one-shot list submitted in between gets its own barriers, as today.

### 4.3 Overlapping submissions

- A `RecordedList` may be submitted again before its earlier submissions complete. The queue runs submissions in order.
- A list that builds a BLAS or TLAS uses the same scratch memory in every native execution. Every native submission after the first therefore begins with a full barrier, which orders its builds after the previous execution's. The submission number that decides this is taken under the device lock. Lists without builds pay nothing.
- D3D12 cannot execute a native list that is still executing, so it alternates two native copies (§5.2). A submission that finds every native copy still running replays the log instead (§5.1). The results are the same; only the CPU cost differs.
- Applications that rewrite per-frame buffers while a submission is in flight need one recorded list per frame in flight, each with its own buffers. The README shows the two-frame pattern.

### 4.4 Lifetimes

A `RecordedList` owns, until it and every fence that holds it are dropped:
- its native command lists;
- its log;
- its scratch memory;
- its binding versions;
- its TLAS instance uploads;
- its copy temporaries.

Every native submission:
- stamps the binding versions and the scratch with its own fence value;
- applies the TLAS→BLAS references of its builds;
- tracks the descriptor heaps the list uses.

When the native objects are freed, they go back to their pools with the last signalled fence value, so no allocator or pool is reset while the GPU uses it.

### 4.5 Errors

- **`finish`** fails with `Error::Value` on a list from `create_command_list`, with a render pass open, or with a debug group open. It fails with the recorded error on a poisoned list. The list is consumed either way.
- **`submit_recorded`** fails with:
  - `Error::DeviceLost` on a lost device;
  - `Error::Value` for a failed update check, or for a Metal one-shot generation mismatch (§3.2);
  - the backend's error otherwise.

  A failed submit leaves the `RecordedList` usable.
- **`submit(list)`** with a reusable list submits it once, like any list.

## 5. Backends

### 5.1 The log (every backend)

A reusable list also stores an owned log of its operations. Each entry holds:
- the pipeline, and the bindings snapshot taken at record time;
- the resources it touches;
- copies of its push constants, regions and render pass descriptions;
- converted TLAS instances, holding their BLASes;
- group names and timestamp slots.

Replaying the log goes through the same code that recorded the list, into a fresh one-shot list that is then submitted like any list. Replay is used:
- on Metal and wgpu, at every submit;
- on D3D12 and Vulkan, for a submission whose native list cannot execute now (§9). This is decided before the device lock is taken.

One-shot lists keep no log.

### 5.2 D3D12

- **Recording** is unchanged: segments of allocator and list pairs, split around heap and bindless operations, each with its map of resources that promote from `COMMON` and decay back to it.
- **Two native copies.** D3D12 refuses to execute a closed list again while an earlier execution of it is still running (debug-layer error 553; see the Errata). So a recorded list keeps **two** native copies of its body and alternates between them, and a renderer with one frame in flight always finds a copy that has finished.
  - `finish` closes the list it recorded into as the first copy. It then builds the second copy by replaying the log (§5.1) into a fresh native list.
  - Each copy keeps its own pairs, decaying maps, scratch chunks, TLAS uploads and copy temporaries. Both share the same binding versions, since the replay uses the snapshots taken at record time.
  - A copy's pairs never return to the pool while the recorded list lives. The pool's `acquire` resets allocators, and a closed list can be executed again as long as its allocator isn't reset.
- **Each native submit:**
  1. picks the copy whose last execution has completed, the older one if both have;
  2. builds new prefix lists only, from pool pairs, from that copy's decaying maps, the barriers and the full barrier;
  3. runs `ExecuteCommandLists([prefix, segment])` per segment with that copy's segments, then signals the fence once;
  4. stamps that copy's scratch and the shared binding versions with the new value.

  If both copies are still running, that submission replays the log (§5.1), as when a list is submitted more than two deep.
- **Cost:** a second recording at `finish`, and twice the command memory.
- **Drop:** each copy's pairs go back to the pool's pending list with that copy's last signalled value, and its scratch and temporaries with that value too.
- **Bundles are not used.** They cannot hold barriers, copies, clears, queries or acceleration structure builds.

### 5.3 Vulkan

- **Command buffers.** A reusable list's command buffer is begun with `SIMULTANEOUS_USE` instead of `ONE_TIME_SUBMIT`. It comes from a pool of its own, created without `TRANSIENT`, that never returns to the shared free list while the recorded list lives.
- **Prefixes** come from the device's existing resettable command pool. Each prefix buffer is reset only once its timeline value is reached.
- **`finish`** flushes pending merged builds, then ends the command buffer, including its trailing host barrier. It keeps the scratch, versions, TLAS instance buffers and pending references.
- **Each native submit** is one `vkQueueSubmit` of `[prefix?, body]` that signals the timeline semaphore and waits for pending sparse binds, as today.
- **Drop:** the pool and buffers are freed once the last submission's value is reached.

### 5.4 Metal and wgpu

`MTLCommandBuffer` and wgpu's `CommandBuffer` can be committed only once, and neither API can replay the barriers, copies and builds a list contains:
- Metal's indirect command buffers cover draws and dispatches only;
- wgpu render bundles cover draws inside a pass only.

So every submission replays the log (§5.1). Metal therefore recomputes the per-submit data it needs anyway: TLAS residency, heap tables, counter samples and its trailing resolve buffer. `finish` drops the native command buffer it recorded into, which was never committed, and returns what that recording took from device pools, such as counter samples and scratch.

The doc comment says that on these backends the saving is the application's own recording, not the backend's encoding.

## 6. Device-lost reports

Group and marker sequence numbers are assigned when a list is recorded, so every submission of a recorded list repeats them. No backend writes them into the GPU stream today, but the in-flight table holds them. Therefore:
- each submission gets a number of its own from a device-wide counter, kept in the core's in-flight table on every backend. `DeviceLostReport` gains `submission: u64`;
- the in-flight table shares the recorded events between submissions (`Arc`), so a repeat submit doesn't copy them;
- when a reached sequence number belongs to several in-flight submissions of the same list, the report names the earliest one that has not completed, since the queue runs submissions in order.

## 7. Front ends

**C** follows the existing shape: TLAS instances are passed as parallel arrays, as in `compushady_command_list_build_tlas`.

```c
int32_t compushady_device_create_reusable_command_list(const CompushadyDevice*, CompushadyCommandList** out);
/* The list handle is invalid after this call, whether it succeeds or fails. */
int32_t compushady_command_list_finish(CompushadyCommandList* list, CompushadyRecordedList** out);
int32_t compushady_device_submit_recorded(const CompushadyDevice*, const CompushadyRecordedList*, CompushadyFence** fence_out);
void    compushady_recorded_list_set_label(const CompushadyRecordedList*, const char* label);
void    compushady_recorded_list_free(CompushadyRecordedList*);
int32_t compushady_device_create_tlas_instances(const CompushadyDevice*, uint32_t max_instances, CompushadyTlasInstances** out);
int32_t compushady_tlas_instances_write(const CompushadyTlasInstances*, const CompushadyBlas* const* blases,
                                        const float* transforms, const uint32_t* ids, const uint8_t* masks,
                                        const uint32_t* hit_groups, const uint32_t* flags, size_t count);
void    compushady_tlas_instances_free(CompushadyTlasInstances*);
int32_t compushady_command_list_build_tlas_from(CompushadyCommandList*, const CompushadyTlas*, const CompushadyTlasInstances*, uint32_t mode);
```

The capability goes through the C API's existing capability query. If there is none, the plan adds `compushady_device_has_reusable_lists`.

**Python** follows the existing shape, where lists submit themselves:
- `CommandList(device=None, reusable=False)`;
- `list.finish()` returns a `RecordedList`, with `submit()`, `submit_async()`, `label` and `set_label()`;
- a plain list still raises on a second `submit()`;
- `TlasInstances(max_instances, device=None)`, `TlasInstances.write(...)` taking the same instance description as `build_tlas`, and `CommandList.build_tlas_from`.

**JS:**
- `new CommandList({ reusable })`;
- `list.finish()` returns a `RecordedList` with `submit()`.

JS has no labels and no ray tracing, so neither `label` nor `TlasInstances` exists there. Browsers run on wgpu, so recorded lists replay there (§5.4).

## 8. Testing

On every backend with `reusable_lists`, with validation on (`COMPUSHADY_TEST_DEBUG=1` on D3D12 and Vulkan, `MTL_DEBUG_LAYER=1` on Metal):

1. **Repeat:** a dispatch that adds 1 to a counter, submitted 5 times without waiting, leaves 5.
2. **Per-submit data:** an upload copied and doubled. For each of 3 submits with different uploads, the readback is twice that upload.
3. **Indirect arguments** changed between submits change the number of groups that run.
4. **Bindings:** a rebind after `finish` does not reach the recorded list. The old buffer is written, and the new one is untouched.
5. **States:** a texture written by a recorded list, read by a one-shot copy, then written by the recorded list again. Every readback is right, and validation reports no state errors.
6. **Lifetime:** a recorded list dropped while its submission runs. The fence completes, the result is right, and validation is clean.
7. **Timestamps** in a recorded list resolve increasing values on each of 3 submits.
8. **Labels and groups** survive `finish`, and a resubmitted list with groups validates cleanly.
9. **Errors:**
   - `finish` of a plain list, with a group open, or with a render pass open is `Error::Value`;
   - `submit_recorded` on a lost device is `Error::DeviceLost`;
   - `submit` of a reusable list works once.
10. **Moving TLAS instances:** a one-shot `Build` from `TlasInstances`, then a recorded list that `Update`s and casts one ray.
    - Moving the instance between submits moves the hit distance.
    - Shrinking the written count removes hits.
    - Changing the BLAS under an update is refused at submit.
    - `write` while a reading submission runs is refused.
11. **Overlap with builds:** a recorded list that updates a TLAS and casts a ray, submitted 5 times without waiting. Every result is right, and validation is clean.
12. **Bindless:** a recorded list with a bindless pipeline (several D3D12 segments) submitted 3 times gives the right results.
13. **Device-lost reports:** pure tests of the earliest-unfinished rule (§6).
14. **Front ends:**
    - C: tests 1, 2, 4 and 9;
    - Python: tests 1, 2, 4 and 10;
    - JS: tests 1, 2 and 4.

A measurement example, `examples/resubmit.rs`, compares re-recording with resubmitting a list of 6 dispatches, a TLAS update, a ray dispatch and timestamps over 1,000 frames, on every backend. On D3D12 and Vulkan, resubmitting is expected to cost under a quarter of the CPU time of re-recording, before the wait.

## 9. Compatibility and scope

- **Nothing existing changes behaviour.**
  - `create_command_list` lists, `submit` and `build_tlas` are unchanged.
  - One-shot lists keep `ONE_TIME_SUBMIT` on Vulkan and keep no log.
- **Rust source breaks:** the new fields `Capabilities::reusable_lists` and `DeviceLostReport::submission`, for full struct literals.
- **The C API only grows.**
- **The plan's first task settled the two open points** (see the Errata).

  Departures go into the dated "Errata" section below.

## Errata (2026-12-02)

- **D3D12 re-execution in flight is refused.**
  - Executing a closed list again while an earlier execution is pending gives debug-layer ERROR id 553: "Failed to execute a command list ... because the command queue fence has not advanced past previous executions of the command list."
  - This happens for back-to-back `ExecuteCommandLists` calls and for one call holding the list twice, with GPU-based and synchronized queue validation on or off. The output was still correct, and the device wasn't removed.
  - **User ruling, 2026-12-02:** a recorded list keeps two native copies on D3D12 and alternates (§5.2). It replays the log only when both are still running.
- **§4.2 narrowed (Task 2):** "no transitions back to back" holds only for resources whose first and last uses in the list are the same kind. A list that writes a resource and then reads it transitions it back to its entry state at every resubmission.
- **Vulkan `SIMULTANEOUS_USE` costs nothing measurable.** The GPU time per execution changed by -0.14% / +0.67% on the RTX 3070 and 0.00% / -0.06% on a Radeon RX 6650 XT (RADV), with no CPU difference, over 10,000 submissions per variant. Resubmitting while pending is clean under validation and synchronization validation. §5.3 stands: one copy, begun with `SIMULTANEOUS_USE`.
