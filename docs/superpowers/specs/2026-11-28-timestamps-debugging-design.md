# Timestamps, labels, debug groups and device-lost reports

Status: approved by the user 2026-11-28. This is step 6 of the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1, command lists (`2026-11-28-command-lists-design.md`).

## 1. Problem

What compushady has today:
- no timestamps or other GPU queries;
- no names on resources or pipelines;
- no debug groups.

`BackendOptions::debug` turns on the D3D12 debug layer and Vulkan validation, and `Device::debug_messages()` collects their output. `VK_EXT_debug_utils` is enabled only in debug mode. A lost device shows up as a generic `Error::Backend`, or as a wait that never completes. There is nothing to say which pass the GPU was running when it was lost.

What Sandtable does with wgpu:
- **GPU profiler** (`render/profiler.rs`):
  - writes a pair of timestamps around every pass inside the encoder (`TIMESTAMP_QUERY_INSIDE_ENCODERS`);
  - uses one query set per frame, resolved into a buffer and read back a few frames later;
  - converts ticks with `Queue::get_timestamp_period()` and sums them per pass name.
- **Labels:** resources and pipelines carry labels in 42 files, so RenderDoc, PIX and Xcode captures show names.

## 2. Goal

- **Timestamps.** Written between operations of a command list, resolved into a buffer as 64-bit ticks, and converted with a per-device tick period. This works on every backend, including Apple silicon, which can only sample at encoder boundaries.
- **Labels.** Settable on resources, pipelines and command lists.
- **Debug groups and markers in command lists.** They are visible in capture tools and in validation messages.
- **Device-lost reports.** A lost device returns `Error::DeviceLost` with the reason. When breadcrumbs are enabled, the report also gives the debug groups the GPU had entered, and where the backend can tell, the faulting address and the resource at it.
- **Front ends:** Rust, C, Python and JS.

Out of scope, by the user's choice: programmatic captures and statistics/occlusion queries (§9).

## 3. Timestamps

### 3.1 API

```rust
pub struct TimestampQueries { /* count slots */ }

impl Device {
    pub fn create_timestamps(&self, count: u32) -> Result<TimestampQueries>;
    /// Nanoseconds per tick of resolved timestamps.
    pub fn timestamp_period_ns(&self) -> f64;
}

impl CommandList {
    /// Record a timestamp in slot `index`: when the work recorded before it has finished (and the
    /// work after it may start).
    pub fn write_timestamp(&mut self, queries: &TimestampQueries, index: u32) -> Result<()>;
    /// Write slots `range` as consecutive little-endian u64 ticks into `buffer` at `offset`.
    pub fn resolve_timestamps(&mut self, queries: &TimestampQueries, range: Range<u32>, buffer: &Buffer, offset: u64) -> Result<()>;
}

pub struct Capabilities { /* ... */ pub timestamps: bool }
```

**Validation and semantics:**
- Without `Capabilities::timestamps`, `create_timestamps` returns `Error::Unsupported`.
- An `index` or `range` outside the set, or an `offset` that isn't a multiple of 8, is an `Error::Value`.
- `write_timestamp` and `resolve_timestamps` between step 2's `begin_render` and `end_render` are an `Error::Value`. Timestamps go between passes.
- `buffer` can be any heap type, including `HeapType::Readback`, which can then be read with `readback` once the list's fence has signalled.
- Resolving a slot that was never written in the same or an earlier submitted list writes 0.
- A slot can be written again in a later list; the resolve reads the latest write.

**Precision.** Timestamps are ordered in submission order. compushady doesn't promise that a timestamp waits for every earlier operation to fully drain; it adds no barrier for one, as with wgpu. Profilers use them in start/end pairs around passes, where the difference measures the pass.

**Barriers.** `write_timestamp` isn't tracked. The `resolve_timestamps` destination is tracked as `Access::CopyDst` at `Stages::TRANSFER`.

### 3.2 Backends

| | Write | Resolve | Period | Capability |
|---|---|---|---|---|
| D3D12 | `EndQuery(D3D12_QUERY_TYPE_TIMESTAMP)` on a timestamp query heap | `ResolveQueryData` into the destination (COPY_DEST) | `1e9 / GetTimestampFrequency()` of the direct queue | always true |
| Vulkan | `vkCmdWriteTimestamp2(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)`, or `vkCmdWriteTimestamp(BOTTOM_OF_PIPE)` without synchronization2 | `vkCmdCopyQueryPoolResults(64_BIT \| WAIT)` | `timestampPeriod` | `timestampComputeAndGraphics` and the queue family's `timestampValidBits > 0` |
| Metal | encoder-boundary samples (§3.3) into an `MTLCounterSampleBuffer` of the timestamp counter set | `resolveCounterRange:` in a blit encoder, then a copy into the destination | from a `sampleTimestamps:gpuTimestamp:` CPU/GPU correlation (§3.3) | `supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary` and a timestamp counter set |
| wgpu | `write_timestamp` | `resolve_query_set` | `queue.get_timestamp_period()` | `TIMESTAMP_QUERY` and `TIMESTAMP_QUERY_INSIDE_ENCODERS` |

**Housekeeping.**
- Vulkan resets query slots with `vkCmdResetQueryPool` in the list that first writes them since their last resolve. compushady tracks which slots need it, so the caller never resets.
- Vulkan masks values to `timestampValidBits`, so the u64 values are monotonic within a submission.

### 3.3 Apple silicon

Apple-silicon GPUs sample counters only at encoder boundaries (`MTLCounterSamplingPointAtStageBoundary`), through the `sampleBufferAttachments` of a compute, render, blit or acceleration-structure pass descriptor. Step 1's Metal command list already groups consecutive operations of one kind into one encoder. A `write_timestamp`:
- **ends the current encoder.** The sample is that encoder's `endOfEncoderSampleIndex`.
- **at the start of a list, or right after another `write_timestamp`,** becomes the next encoder's `startOfEncoderSampleIndex` instead.
- **at the end of a list, with nothing after it,** becomes the end index of the last encoder. A list that holds only timestamps opens an empty blit encoder to carry them.

Sandtable writes a pair around each pass, and each pass is already its own encoder, so the extra encoder breaks cost nothing there.

**Tick period.** Metal counter ticks aren't guaranteed to be nanoseconds. At device creation, and whenever `timestamp_period_ns()` is read more than one second after the last correlation, compushady takes two `sampleTimestamps:gpuTimestamp:` pairs at least 1 ms apart. The period is the CPU nanoseconds elapsed divided by the GPU ticks elapsed.

## 4. Labels

```rust
impl Resource  { pub fn set_label(&self, label: &str); }
impl Compute   { pub fn set_label(&self, label: &str); }   // and Rasterizer, RayTracer, Sampler, Heap, DescriptorHeap
impl CommandList { pub fn set_label(&mut self, label: &str); }
impl Resource  { pub fn label(&self) -> Option<String>; }  // what set_label stored, on every backend
```

| | Mapping |
|---|---|
| D3D12 | `ID3D12Object::SetName` (wide string) on the resource, pipeline state, root signature, heap and command list |
| Vulkan | `vkSetDebugUtilsObjectNameEXT` on the buffer or image, its views and memory, the pipeline, and the command buffer |
| Metal | `.label` on the buffer or texture, pipeline state, heap and command buffer |
| wgpu | none: wgpu takes labels only at creation. `set_label` stores the label, so `label()` and reports still see it. |

`VK_EXT_debug_utils` is enabled whenever the instance offers it, not only in debug mode. It costs nothing until a function is called. Without it, `set_label` just stores the label.

Labels also go into compushady's own errors and reports: a validation message that names a Vulkan handle is matched to its label in `debug_messages()`, and device-lost reports name the faulting resource by its label.

## 5. Debug groups and markers

```rust
impl CommandList {
    pub fn push_group(&mut self, name: &str);
    pub fn pop_group(&mut self) -> Result<()>;   // Error::Value with no open group
    pub fn marker(&mut self, name: &str);
}
```

- Groups nest, and a list must close every group it opens: `submit` returns `Error::Value` naming the open groups. Groups don't span lists.
- **Group names are kept per list** (at most 64 bytes stored per name) for device-lost reports (§6).
- **Backend mapping:**

| | push, pop, marker |
|---|---|
| D3D12 | `BeginEvent`, `EndEvent`, `SetMarker` on the command list with metadata 0, which is the plain wide-string encoding PIX reads with no runtime library |
| Vulkan | `vkCmdBeginDebugUtilsLabelEXT`, `vkCmdEndDebugUtilsLabelEXT`, `vkCmdInsertDebugUtilsLabelEXT` |
| Metal | `pushDebugGroup` and `popDebugGroup` on the `MTLCommandBuffer` (macOS 10.13+), so groups can span encoders; markers are `insertDebugSignpost` on the current encoder, or a zero-length group when there is no encoder |
| wgpu | `push_debug_group`, `pop_debug_group`, `insert_debug_marker` on the list's encoder |

- One-shot calls (`dispatch`, `draw` and the others) record no groups.

## 6. Device-lost reports

### 6.1 API

```rust
pub enum Error {
    // ... existing variants ...
    #[error("device lost: {reason}")]
    DeviceLost { reason: String, report: Option<Box<DeviceLostReport>> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// Backend-specific text (DRED operation history, VK_EXT_device_fault vendor info, Metal encoder statuses).
    pub details: String,
}

pub struct BackendOptions {
    pub debug: bool,
    /// Record breadcrumbs for device-lost reports. Off by default; COMPUSHADY_BREADCRUMBS=1 also enables it.
    pub breadcrumbs: bool,
}

impl Device { pub fn is_lost(&self) -> bool; }
```

- **Without breadcrumbs,** a lost device still returns `Error::DeviceLost` with a reason:
  - D3D12: `GetDeviceRemovedReason` (for example `DXGI_ERROR_DEVICE_HUNG`);
  - Vulkan: `VK_ERROR_DEVICE_LOST`;
  - Metal: the command buffer's `MTLCommandBufferError` code;
  - wgpu: its device-lost callback's reason.

  `report` is `None`.
- **Losing the device is sticky.** Once a submit, wait or fence finds the device lost, every later call on that device or its objects returns `Error::DeviceLost` with the same reason and report. That includes creations, submits and waits. Waits that were blocked return it too. Dropping objects is still safe. Recovery means a new `Device`.
- **Where loss is detected:** `submit`, fence waits, `GpuFuture` completion, `readback`, and present. The report is built once, at the first detection.

### 6.2 Backends

**D3D12: DRED.**
- With `breadcrumbs`, compushady calls `ID3D12DeviceRemovedExtendedDataSettings1::SetAutoBreadcrumbsEnablement(FORCED_ON)`, `SetPageFaultEnablement(FORCED_ON)` and `SetBreadcrumbContextEnablement(FORCED_ON)` before creating any device.
- On loss it reads `ID3D12DeviceRemovedExtendedData2`:
  - `GetAutoBreadcrumbsOutput1`, whose nodes carry the command list name (its label), the operation history, the last completed operation, and the `BeginEvent`/`SetMarker` context strings;
  - `GetPageFaultAllocationOutput2`, which gives the faulting VA and the existing and recently freed allocations at it, by `SetName` (that is, by label).
- `open_groups` comes from the event context strings up to the last completed operation, and `last_completed` from the last completed `EndEvent` or `SetMarker`.

**Vulkan.** With `breadcrumbs`, compushady enables the first of these the device supports:
1. **`VK_AMD_buffer_marker`.** Each `push_group`, `pop_group` and `marker` writes its sequence number into a host-visible marker buffer with `vkCmdWriteBufferMarker2AMD` at `ALL_COMMANDS`.
2. **`VK_NV_device_diagnostic_checkpoints`.** Each one calls `vkCmdSetCheckpointNV` with its sequence number. On loss, `vkGetQueueCheckpointData2NV` lists the checkpoints reached.

On loss, compushady maps the last sequence number reached back to the list's stored group names. That gives `open_groups` and `last_completed`.

**Independently,** when `VK_EXT_device_fault` is available it is enabled with `breadcrumbs`, and `vkGetDeviceFaultInfoEXT` fills `fault_address` (the first address info) and `details` (the description, address infos and vendor infos). There are no `fault_resources` on Vulkan, because the driver doesn't map addresses to objects.

Without either marker extension, `open_groups` is empty and `details` says so. compushady doesn't fall back to fill-buffer markers, because they would add transfer work and change the synchronization being debugged.

**Metal.**
- With `breadcrumbs`, command buffers are created from an `MTLCommandBufferDescriptor` with `errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus`.
- On a failed command buffer, `error.userInfo[MTLCommandBufferEncoderInfoErrorKey]` lists each encoder's `label`, `debugSignposts` and `errorState`:
  - compushady labels encoders with the innermost open group;
  - `open_groups` comes from the faulted encoder's group stack;
  - `last_completed` comes from the last encoder with state `Completed`;
  - `details` lists every encoder's status.
- There is no fault address.

**wgpu.** Only the reason and message from its device-lost callback. `report` stays `None`, with or without breadcrumbs.

### 6.3 Cost

Breadcrumbs are off by default. DRED and buffer markers cost a few percent of GPU time on group-heavy frames, and `MTLCommandBufferErrorOptionEncoderExecutionStatus` costs about that on Metal. Sandtable can enable them from a setting, or let users set `COMPUSHADY_BREADCRUMBS=1` when reporting a crash.

## 7. Front ends

- **Python.**
  - `Device.create_timestamps(count)`, `Device.timestamp_period_ns`, `CommandList.write_timestamp` and `CommandList.resolve_timestamps`.
  - `set_label` on every object, plus `push_group`, `pop_group` and `marker`.
  - `compushady.DeviceLost`, a subclass of `Exception`, with `.reason` and `.report` (a dict of the report's fields, or `None`).
  - `compushady.config.set_breadcrumbs(True)`, alongside the existing debug switch.
- **C.**
  - Timestamps: `compushady_device_create_timestamps`, `compushady_device_timestamp_period_ns`, `compushady_command_list_write_timestamp`, `..._resolve_timestamps`.
  - Labels and groups: `compushady_*_set_label` per object type, plus `compushady_command_list_push_group`, `..._pop_group` and `..._marker`.
  - Device loss: a new error code `COMPUSHADY_ERROR_DEVICE_LOST = 13`, and `compushady_last_device_lost_report(CompushadyDeviceLostReport* out)`, valid until the next call on the thread.
  - Breadcrumbs: `compushady_set_breadcrumbs(bool)` before device discovery.
- **JS.** Mirrors Python. The thrown error has `reason` and `report`.

## 8. Testing

1. **Timestamps.**
   - Write timestamps around a long dispatch (a compute loop, about 2 ms) and around an empty pass, then resolve into a readback buffer.
   - The values increase.
   - The long pair's difference, times the period, is between 0.5 ms and 1 s.
   - The empty pair is shorter than the long pair.
   - All of this runs in a list with dispatches and a render pass, on every backend that reports `timestamps`.
2. **Metal encoder boundaries.** On Metal, `debug_encoder_count` (`#[doc(hidden)]`) checks each case:
   - two dispatches with a timestamp between them use two encoders;
   - a list made only of timestamps uses one blit encoder;
   - a timestamp at the start of a list goes on the first encoder's start index.
3. **Resolve rules.**
   - A never-written slot resolves to 0.
   - Writing a slot again in a second list resolves to the newer value.
   - A range outside the set, or an unaligned offset, is an error.
4. **Labels.**
   - `label()` returns what `set_label` stored, on every backend.
   - With `debug`, on Vulkan, a deliberate validation error on a labelled buffer produces a `debug_messages()` line containing the label.
5. **Groups.**
   - Balanced nesting submits.
   - An unbalanced list fails at submit with the open group's name.
   - `pop_group` with no open group is an error.
   - A one-shot `dispatch` still works after a list that used groups.
6. **Device loss through the test hook.**
   - A `#[doc(hidden)] Device::debug_lose(reason)` marks the device lost as a backend would.
   - The next `submit`, wait and creation return `Error::DeviceLost` with that reason, and so does every later call.
   - `is_lost()` is true, and dropping objects doesn't panic.
   - This runs on every backend.
7. **Real device loss** (`#[ignore]`, run by hand on each platform, since it resets the GPU and takes the shared RTX 3070 for seconds):
   - A shader loops until a counter that never changes, inside groups `frame > shadows > cascade 2`, with breadcrumbs on.
   - Expected on D3D12: `open_groups == ["frame", "shadows", "cascade 2"]` and a DRED history in `details`.
   - Expected on Vulkan with AMD or NV markers: the same groups.
   - Expected on Metal: the faulted encoder's groups.
   - The procedure goes in the test's doc comment, including taking the GPU slot lock.
8. **Front ends.**
   - Python mirrors tests 1, 4, 5 and 6, with `DeviceLost.report` as a dict.
   - C and JS cover timestamps, groups and error code 13.

Everything else runs on Windows (D3D12, Vulkan), Linux (Vulkan) and Mac (Metal, Vulkan through MoltenVK, which reports timestamps when Metal does).

## 9. Compatibility and scope

- **Compatibility.**
  - Nothing existing changes behaviour.
  - Losses that came back as `Error::Backend` now come back as `Error::DeviceLost`. Rust code that matched them as `Backend` must add the new variant. In Python, `DeviceLost` replaces the plain `Exception` raised before; it subclasses `Exception`, so broad handlers still catch it.
  - `BackendOptions` gains `breadcrumbs`. It derives `Default`, so `..Default::default()` literals keep compiling.
- **Out of scope:**
  - programmatic captures (RenderDoc, PIX, `MTLCaptureManager`);
  - pipeline statistics and occlusion queries;
  - calibrated CPU/GPU timestamps for other APIs (`VK_EXT_calibrated_timestamps`);
  - timestamps inside a render pass between draws;
  - GPU crash dumps (Nsight Aftermath, Radeon GPU Detective);
  - recovering a lost device in place.

## Errata (2026-12-02)

Planning and building step 6 (`docs/superpowers/plans/2026-12-01-timestamps-debugging.md`, questions Q1–Q21, and the rulings recorded while it was built) found places where this spec does not match the code or the APIs. These amend the sections above; where they disagree, the errata win.

### Timestamps

- **§3.2, §6.2 Vulkan entry points (Q3).** compushady enables neither Vulkan 1.3 nor `VK_KHR_synchronization2`, so it uses the version-1 entry points: `vkCmdWriteTimestamp(BOTTOM_OF_PIPE)`, `vkCmdWriteBufferMarkerAMD(BOTTOM_OF_PIPE)` and `vkGetQueueCheckpointDataNV`.
- **§3.2 Vulkan resets (Q3).** A slot is reset with `vkCmdResetQueryPool` right before each write, in the same command buffer, instead of tracking which slots a list writes first. The query commands of one slot run in submission order, so the slot is available again before any later copy waits on it. The caller never resets.
- **§3.2 no masking (Q4).** Values are not masked to `timestampValidBits`: the copy goes from the query pool straight into the caller's buffer, and masking would need a shader pass. The capability needs `timestampValidBits > 0`; with the Vulkan minimum of 36 bits, a wrap is over a minute away at 1 ns per tick.
- **§3.1 "never written" (Q2).** Whether a slot was written is decided when the resolve is recorded: by an earlier operation of the same list, or by a list submitted before then. A list submitted later does not count, even if it runs first; the slot resolves to 0.
- **§3.1 "any heap type" (Q21).** Any heap type except Upload is a resolve destination: Default and Readback buffers are accepted, and Upload buffers are refused with `Error::Value` on every backend, because D3D12 Upload buffers cannot be written by the GPU. Textures, views and acceleration structures are refused too: the destination is a buffer.
- **§8, §2 Vulkan portability devices (MoltenVK) report no timestamps.** On Apple GPUs MoltenVK's values are host-side (a 2 ms dispatch measured 0.0016 ms, and earlier slots resolved to 0), so §8's "MoltenVK, which reports timestamps when Metal does" does not hold. Any device with `VK_KHR_portability_subset` has `timestamps` false (and `timestamp_period_ns()` 0); Mac timestamps come from the Metal backend. The gate is broader than MoltenVK: a future portability layer loses timestamps too.
- **§2, §3.2 wgpu (Q16).** The capability needs `TIMESTAMP_QUERY` and `TIMESTAMP_QUERY_INSIDE_ENCODERS`. wgpu over Metal and wgpu in browsers have no timestamps inside encoders, so they report `timestamps` false, against §2's "every backend". `timestamp_period_ns()` is 0 without the capability, on every backend.
- **§3.1 wgpu query count.** wgpu caps a query set at 4096 slots: `create_timestamps` with a larger count returns `Error::Value` there, while D3D12 and Vulkan accept it.

### Timestamps on Metal

- **§3.2, §3.3 storage (Q5).** `TimestampQueries` on Metal is a private buffer of resolved ticks, not a counter sample buffer. Samples go to a device-wide pool of counter sample buffers: at most 4 buffers of 4096 samples, handed to lists in chunks of 64 samples. When the pool is exhausted, `write_timestamp` returns `Error::Value` and the list stays usable. Once a list has written a timestamp, every encoder it opens carries a speculative end sample.
- **§3.2 deferred resolve.** `resolveCounters` inside the list's own command buffer missed the samples of the last encoders on Apple silicon. Resolves are therefore recorded into one trailing command buffer, which runs after the list's command buffer completes (it waits on an `MTLSharedEvent` signalled from the list's completed handler). The ticks are written when the list completes, and the list's fence is the trailing buffer's. The Metal command queue is created with a limit of 512 command buffers (Metal's default is 64), so lists with a trailing buffer don't exhaust it. The hand-off costs GPU time: after each list with timestamps or resolves, the GPU idles for one CPU round trip (the list's buffer completes, its handler runs and signals the event, then the trailing buffer starts), and every later command buffer waits behind it. Measured on the M2 Pro (2026-12-02, release build, 300 back-to-back lists of one tiny dispatch): 15–25 µs per list without timestamps, 143–169 µs with two timestamps and a resolve, so about 130–145 µs per profiled list, the trailing buffer's own blits included.
- **§3.1 a resolve destination can't be used again later in the same list on Metal.** Its ticks arrive only after the list completes, so a later operation of the list that uses the buffer is an `Error::Value`. Uses the list can't see are not refused: a resource aliasing the buffer in a heap, or the buffer reached through a descriptor heap or bindless slots, reads its old contents.
- **§3.3 ordering.** Metal overlaps encoders that share no resource, so from a list's first timestamp on, its encoders are chained on the device fence, and a timestamp follows the work recorded before it. A list's first timestamp follows only the encoder open when it is written: encoders already ended don't join the chain. Write the first timestamp before the work you measure. Lists that never write a timestamp pay nothing.
- **§3.3 empty encoders.** On Apple silicon an empty blit encoder does not sample, so the blit encoder that carries timestamps alone does one 4-byte fill into a private scratch buffer. Clear-only render passes do sample.
- **§3.3 tick period (Q18).** One `sampleTimestamps:gpuTimestamp:` pair is taken at device creation; the first `timestamp_period_ns()` waits until 1 ms has passed and takes a second pair, and later reads take a new pair when the last is over 1 s old. The CPU stamps may be nanoseconds or mach ticks, so the unit is detected at run time against `Instant`.

### Labels

- **§4 where labels live (Q12).** Metal pipeline states and samplers have read-only labels, so on Metal they are stored only, as on wgpu. `DescriptorHeap` is named on D3D12 (both of its heaps) and Vulkan (its pool and set), and stored only on Metal and wgpu.
- **§4 the naming lock.** The plan's per-object `name_lock` is struck: one lock per Vulkan device serialises the debug-utils naming calls.
- **§4 `Blas::set_label`.** `Blas` gains a public `set_label` (no getter), since a BLAS is otherwise unreachable for naming, and so do C (`compushady_blas_set_label`) and Python (`BLAS.set_label`). `Tlas` has none: it is named through `Tlas::resource()`.
- **§4 recycled lists.** D3D12 and Vulkan reuse native command lists; a reused one gets its name cleared once any list of the device is labelled, so a stale name never shows. On D3D12 the list compushady puts before a labelled list for its barriers is named `"<label> (barriers)"`.

### Debug groups

- **§5 names.** The 64-byte cut applies to the names kept for reports (and the errors that quote open groups). The backend, and so capture tools, gets the whole name.
- **§5 groups and render passes (Q6, Q7).** Groups and markers may be used inside a render pass; a group opened inside a pass must close inside it, and `end_render` with such a group still open is an `Error::Value`. On Metal, a group boundary outside a pass ends the open encoder, and every encoder is labelled with the innermost open group. D3D12 lists are split into several native lists around heap and bindless operations; each split closes the open groups and opens them again, so every native list is balanced.

### Device-lost reports

- **§6.1 calls on a lost device (Q9).** Infallible getters (`info`, `size`, `capabilities`, `label`, `is_done`) keep answering. `set_label`, `push_group` and `marker` return `()`. `set_label` still stores the label (and calls the native setter, which is harmless); `push_group` and `marker` record nothing.
- **§6.1 `Fence::wait` on a lost device** returns `Error::DeviceLost` at once, before the GPU is idle.
- **§6.1 Metal (Q8).** Any failed command buffer (out of memory, not permitted, page fault, timeout) loses the whole device for good, although Metal itself keeps running later command buffers. The reason reads `MTLCommandBufferError <name> (<code>): <description>`.
- **§6.2 the faulting list (Q11, R21, and M-11 as amended).**
  - The list is chosen from the breadcrumb numbers the GPU reached, not from fence state, which is unreliable after a loss. Metal names the failed command buffer's list itself, and so does Vulkan with `VK_AMD_buffer_marker`: the earliest submitted list whose end marker was not reached (final review, I-1). Work Metal runs outside lists (presenting, the empty build of a new TLAS) has no list id, and a failure there is told by the numbers and fences.
  - Elsewhere (NV checkpoints) the numbers are taken when groups and markers are recorded, so the choice is exact only when lists are recorded in the order they are submitted. Lists recorded on several threads, or submitted out of order, can be misnamed, and a hang after a list's last group event, or in a list without groups, can be blamed on the next or the previous list with groups.
  - The table keeps the last 64 submitted lists, whether or not they are done; it keeps no command buffers or resources alive. A list whose fence was dropped reads as done, so with nothing reached a hung fire-and-forget list can be misnamed.
- **§6.2 wgpu (R8).** With breadcrumbs, wgpu gets a report built from compushady's own table: the list's label, empty groups, no fault address and empty details. Without breadcrumbs `report` is `None`, as on every backend.
- **§6.2 D3D12.** DRED settings are process-wide and apply to logical devices opened afterwards. D3D12 devices are singletons per adapter: a breadcrumb device opened while another device on the same adapter is alive in the process is that device, without DRED, although `debug_breadcrumb_kind()` still says `"dred"` (Q19). A DRED node named `"<label> (barriers)"` is reported under `"<label>"`, and `details` says the failure was in the barriers.
- **§6.2 Vulkan.**
  - With `VK_AMD_buffer_marker`, each list also writes an end marker into one of 256 slots, and a wait that returns without an error checks it: an end marker not reached means a loss. On RADV a GPU hang resets the ring and the hung list's wait returns success, so the end marker is what catches the loss on the list's own wait. When another list with the same slot (one created 256 list creations later) was submitted before the wait, the slot has been reused and the check gives no answer. Each slot also keeps its list's id and submit number, so the report names the earliest submitted list short of its end marker: the queue runs in order, so that list hung.
  - Without breadcrumbs there is no end marker: on RADV the loss shows up one submission late, as `VK_ERROR_DEVICE_LOST` from the next submit, and host-visible results read in between are invalid.
  - Without timeline semaphores the driver's loss cannot be queried, so NV checkpoints and `VK_EXT_device_fault` are never read there (`details` says so).
  - `COMPUSHADY_VULKAN_NV_CHECKPOINTS=1` prefers `VK_NV_device_diagnostic_checkpoints` over `VK_AMD_buffer_marker` where the driver has both. It is a test knob, not a supported option.
- **§6.2 Metal.** The GPU reports encoders, not groups: a fault inside an encoder is attributed to the groups open at that encoder's start, and a group pushed inside a render pass's encoder is not seen. When several command buffers fail, a faulted one's report beats an innocent victim's, and a list's own command buffer beats its trailing resolve buffer. The report is frozen at the first detection, so with breadcrumbs the device keeps the last 64 committed list command buffers (dropping the oldest once they succeed), and before a failed wait returns, or a completed handler marks the device lost, it keeps the report of every one whose status is an error, oldest first: a faulted list whose completed handler has not run yet still wins (final review, I-2). A failed command buffer not completed yet at that moment, one older than the last 64, and work outside lists are not seen.
- **§7 C report lifetime (Q17).** The report from `compushady_last_device_lost_report` lives until the next failing call on the thread, not the next call. Arrays are NULL when empty.
- **§7 Python.** `compushady.config.set_breadcrumbs(True)` works only before the first use of the backend, and `COMPUSHADY_BREADCRUMBS=1` wins over it.
- **§7 JS.** A browser has no environment variables, so breadcrumbs come from `init({breadcrumbs: true})` for the current device, or `requestDevice({breadcrumbs: true})`, a new export that makes a device on the WebGPU adapter. A WebGPU "device lost" message makes the loss sticky at once, so the rejection is a `DeviceLost` and `isLost` turns true.
- **§9 compatibility (Q10).** Full `BackendOptions` literals such as `BackendOptions { debug: true }` no longer compile; they need `..Default::default()`.

### Testing

- **§8 hidden hooks (Q20).** `Device::debug_lose`, `Device::debug_breadcrumb_kind`, `Device::debug_breadcrumb_report`, `Device::debug_portability`, `Device::poll_lost` (for the WASM crate), `CommandList::debug_encoder_count`, `CommandList::debug_encoder_numbers`, `CommandList::debug_validation_error`, `CommandList::label`, `CommandList::debug_native_label` and `Resource::debug_native_label`, all `#[doc(hidden)]`.
- **§8 test 7 (Q15, user ruling 2026-12-01).** The real device-loss test stays `#[ignore]` and runs only on the Linux test box, explicitly with `--ignored`, one test at a time, never on Windows or the Mac. The GPU slot lock it names no longer exists. D3D12 and Metal rely on the hook tests and on pure unit tests of DRED's node choice and replay and of Metal's encoder mapping.
- **Coverage gaps.** These paths have no test on real hardware:
  - the read of NV checkpoints after a real loss;
  - real `VK_EXT_device_fault` content (RADV returned an empty one);
  - DRED parsing on a real D3D12 removal;
  - real Metal fault behaviour: the order of the encoder array, what counts as an encoder, and innocent victims;
  - the Vulkan end marker relies on amdgpu skipping the rest of a hung job; other drivers are untested;
  - the D3D12 "empty pair" ordering of `timestamps_measure_a_long_dispatch_and_an_empty_pass` on AMD and Intel adapters (D3D12 doesn't promise that a timestamp waits for the dispatch before it; it held on NVIDIA by a wide margin);
  - Metal resolves at 8-byte destination offsets on GPU families other than the M2 Pro;
  - Metal's sweep of recent failed command buffers (only its ring and the report policy have unit tests);
  - native visibility of groups and labels on D3D12, Metal and wgpu (only Vulkan's validation messages and the stored labels are checked; Metal object names are not read back);
  - the JS branch with timestamps (no browser has timestamps inside encoders);
  - Python's conversion of a non-empty `open_groups`, of `fault_address` and of `fault_resources` (the hook gives none; Rust covers them).
