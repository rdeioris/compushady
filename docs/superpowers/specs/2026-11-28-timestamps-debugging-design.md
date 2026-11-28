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
