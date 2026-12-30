# TLAS instance transforms written by the GPU

Status: approved by the user 2026-12-03. This builds on:
- reusable command lists (`2026-12-02-reusable-command-lists-design.md`), §3.2 `TlasInstances` and its Errata (2026-12-03), which this extends;
- acceleration structures on command lists (`2026-11-28-ray-tracing-design.md`);
- timestamps and debugging (`2026-11-28-timestamps-debugging-design.md`), for §4.4.

Plan: `docs/superpowers/plans/2026-12-03-gpu-tlas-transforms.md`.

## 1. Problem

A renderer that records its tick once and resubmits it (128 cameras, a TLAS of about 80 instances) still has per-tick CPU work and a per-tick CPU→GPU dependency:
- **The transforms come from the CPU.** `TlasInstances::write` takes CPU-side instances. Per tick only 2 of the ~80 instances move, and their transforms are a deterministic function of the tick, but the CPU must compute them and rewrite all 80 instances (0.010 ms of the 0.037 ms resubmit on the RX 6650 XT, reusable-lists Errata "Measurement").
- **`write` waits for the GPU.** It is refused while a submission that reads the instances is in flight. A renderer either waits for tick *n* before writing tick *n + 1*, or keeps one `TlasInstances` and one recorded list per tick in flight.
- **Several ticks can't share a submission.** Every build from the same `TlasInstances` in one list reads the same CPU-written state, so a list of K ticks would build the same scene K times. K objects written by the CPU would work, but the CPU still computes every transform, and every submission still costs about 0.06 ms of CPU (the renderer's measurement) for one tick of work.

A compute pass could write the moving transforms. What is missing is a way to get them from a buffer into the instances that a later `build_tlas_from` reads, in the GPU's order.

## 2. Goal

- **Transforms written by the GPU:** a recorded command copies transforms from a buffer into a range of a `TlasInstances`, when the GPU runs it. A `build_tlas_from` recorded after it builds from them.
- **The same results on D3D12, Vulkan and Metal.** The source layout is the row-major 3×4 matrix of `TlasInstance::transform` everywhere; backends whose native layout differs convert on the GPU.
- **No per-tick CPU work** for a renderer whose transforms a compute pass can compute: the whole tick (compute, transform write, TLAS update, ray passes, timestamps) is in a recorded list.
- **K ticks per submission:** one recorded list may hold any number of transform writes and builds of the same instances, each build seeing the writes recorded before it (§4.4). The CPU cost per tick is then about the submission's cost divided by K on D3D12 and Vulkan.
- **Front ends:** Rust, C and Python. JS has no ray tracing.

Out of scope:
- GPU writes of anything but the transform: the BLAS, id, mask, hit group and flags stay CPU-written, so the submit-time update checks keep working (§4.3);
- GPU-chosen instance counts (indirect builds);
- loops or repeat counts inside a list: the K ticks are recorded K times;
- wgpu, which has no ray tracing in compushady (§5.5).

## 3. API

### 3.1 The command

```rust
impl CommandList {
    /// When the GPU runs this command, copy `count` transforms from `src` at `offset` into
    /// instances `first..first + count` of `instances`. Each transform is 12 `f32` (48 bytes,
    /// tightly packed): the row-major 3x4 object-to-world matrix of `TlasInstance::transform`.
    /// The rest of each instance (BLAS, id, mask, hit group, flags) is unchanged.
    pub fn write_tlas_transforms(&mut self, instances: &TlasInstances, src: &Buffer, offset: u64, first: u32, count: u32) -> Result<()>;
}
```

Checked when the command is recorded (`Error::Value`, the list poisoned like any failed recording):
- the list is not in a render pass;
- `instances` and `src` belong to the list's device;
- `src` is a buffer, not a texture or an acceleration structure, and not a readback buffer (as for indirect arguments);
- `offset` is a multiple of 4, and `offset + 48 * count` fits in `src` (no overflow);
- `first + count <= instances.max_instances()`.

`count == 0` records nothing and succeeds. Without ray tracing the call is `Error::Unsupported`, as `build_tlas_from` is.

### 3.2 What changes for `TlasInstances`

No new type. Two rules widen (§4.2):
- what the instances hold is the last write in time, by the CPU (`write`, `write_range`) or by the GPU (`write_tlas_transforms`, at execution);
- `write` is refused while a submission that reads **or writes** the instances is in flight.

One method is added, because a renderer measured `write` rewriting all its instances to move a few (0.03 ms to move 2 of 83):

```rust
impl TlasInstances {
    /// Replace instances `first..first + instances.len()` and keep the others. `first` must be at
    /// most the count written so far (no holes), and the range must fit `max_instances`; the
    /// count becomes `max(count, first + instances.len())`.
    pub fn write_range(&self, first: u32, instances: &[TlasInstance<'_>]) -> Result<()>;
}
```

- The checks of `write` apply (device, flags, refused while a submission that reads or writes the instances is in flight), plus `first <= count` and `first + len <= max_instances` (`Error::Value`).
- It is a CPU write: it bumps the write generation (Metal's one-shot rule, §4.2) and replaces the stored BLASes and flags of the range, which the update checks read.
- The backend writes only the range's native descriptors (D3D12, Vulkan; Metal from Task 5 on). An empty slice succeeds and changes nothing.

No new capability: `write_tlas_transforms` works wherever `create_tlas_instances` does (D3D12, Vulkan and Metal with ray tracing).

## 4. Semantics

### 4.1 What the command does

- **At execution**, instance `first + i` gets the 12 floats at `offset + 48 * i` of `src`, for each `i < count`. The values are copied bit for bit (converted to column-major on Metal).
- **Order.** Commands recorded before it in the list, and earlier submissions, see the old transforms. Commands recorded after it, and later submissions, see the new ones. In particular a `build_tlas_from` of the same instances recorded after it builds from the new transforms.
- **Hazards.**
  - The tracker sees `src` as read by a copy, so a compute pass that writes `src` before it gets the usual barrier.
  - The instances are not a resource the tracker knows. As a build from instances already is (reusable-lists Errata, `TlasInstances`), the command is **fenced** on D3D12 and Vulkan: a full barrier before it and the list's states unknown after it. Every submission of a list that holds one begins with a full barrier.
  - On Metal the descriptor buffer is hazard-tracked by Metal itself (§5.4).
- **Persistence.** The transforms stay until a later GPU write or a CPU `write`. A list that builds from the instances without writing them builds from whatever the last write left.
- **Instances past the written count.** Writes to entries at or past the count of the last `write` are allowed and have no effect: those entries are inactive on D3D12 and Vulkan (no BLAS, mask 0), and Metal builds only the written count. A later `write` that grows the count replaces them whole.
- **One-shot lists** can use it too.

### 4.2 CPU and GPU writes to the same instances

- **Last write wins, in time.** A CPU `write` happens when it is called. A GPU write happens when its command runs. Two GPU writes run in submission order, and in record order within a list.
- **`write` is refused** (`Error::Value`, as today) while a submission that reads or writes the instances is in flight. The submit-time step that records a submission as the instances' last reader (`Resolved::submitted`) now records submissions that only write transforms too. Without this, a GPU write still pending could overwrite a later CPU write.
- **The write generation** counts CPU writes only. GPU writes change transforms, which every build reads at execution on every backend (§5.4), so Metal's one-shot rule (reusable-lists §3.2) is unaffected.
- **What `write` keeps for the update checks** (the BLASes and the instance flags) is still exact: GPU writes can't change either.

### 4.3 Checks, and what is not checked

- **Update checks are unchanged.** A `BuildMode::Update` must keep the BLASes, instance flags and count of the build it refits, and all three come from CPU writes. Transforms are exactly what an update may change.
- **No validation of GPU-written data.** compushady doesn't look at the transforms: NaN, infinities or degenerate matrices reach the native build as written, and the native APIs don't define the result. The CPU `write` doesn't check transforms either; the doc comment says so for both.
- **The source buffer's contents** are the application's: compushady checks only the range (§3.1).

### 4.4 Several ticks per submission

compushady provides the pieces; the pattern is the application's. A recorded list holds K copies of the tick, `k = 0..K`:
1. a compute dispatch that writes the moving transforms of tick `base + k` into a buffer. `k` is a push constant (fixed at record time, reusable-lists §4.1); `base` is read from a buffer;
2. `write_tlas_transforms` from that buffer;
3. `build_tlas_from(.., BuildMode::Update)`;
4. the tick's ray passes, writing outputs at a per-`k` offset (each tick needs its own output region, or a copy into a per-`k` slot before the next tick overwrites it);
5. timestamps in per-`k` slots of one `TimestampQueries` of K × n slots.

and ends with one dispatch that adds K to `base`, and one `resolve_timestamps`.

What compushady guarantees:
- **Record order.** Within one submission the commands run in record order, with the barriers the tracker derives, and every build sees the transform writes recorded before it (§4.1). This holds for native execution and for replay, on every backend.
- **Update checks per build.** At every submission each of the K builds is checked at its position in the list (reusable-lists Errata, "Checks"); the cost is linear in K × instances, under the device lock.
- **Back-to-back submissions.** A list submitted again before the previous submission completes runs after it in queue order. Its leading full barrier (§4.1) orders its writes and builds after the previous submission's. The `base` buffer read at the start of a submission therefore holds what the previous one wrote. On D3D12 the second native copy and log replays (reusable-lists §5.2) give the same results.
- **Timestamps** are in submission order (timestamps spec, "Precision"), so the K ticks' slots measure the K ticks. On Metal a resolve destination can't be used later in the same list (timestamps spec Errata), so the resolve is the list's last command. wgpu's 4096-slot cap doesn't apply: wgpu has no ray tracing here.
- **CPU cost.** On D3D12 and Vulkan a submission costs one native submit plus the submit-time checks, whatever K is. Metal replays the log at every submission (reusable-lists §5.4), so its cost grows with K: K ticks per submission there save the application's recording only.

What it doesn't do:
- results of tick `k` become readable only when the whole submission completes, so latency grows with K;
- a recorded list is K times larger, and on D3D12 is recorded twice at `finish`;
- the CPU must not rewrite `base`, or any buffer the list reads, while a submission is in flight (reusable-lists §4.3). Keeping `base` on the GPU, as above, avoids that.

### 4.5 Errors

- **`write_tlas_transforms`:** `Error::Value` for the checks of §3.1; `Error::Unsupported` without ray tracing (and always on wgpu); `Error::DeviceLost` on a lost device.
- **`TlasInstances::write` and `write_range`:** `Error::Value` while a submission that reads or writes the instances is in flight (§4.2). `write_range` also: `Error::Value` when `first` is past the written count or the range past `max_instances`.
- **Submit:** no new error. A failed submit leaves the instances unchanged and unlocked.

## 5. Backends

### 5.1 Core

- `Op::WriteTlasTransforms { instances: &dyn TlasInstancesImpl, src: &dyn ResourceImpl, offset: u64, first: u32, count: u32 }`. Every backend matches it; wgpu returns `Unsupported`.
- The command list keeps the native instances alive, as `build_tlas_from` does (`kept`, `keep`).
- `AccelList` gets a step for a transform write. `check_submit` locks the instances for it, so the submission becomes their last user (§4.2), and the list counts as reading instances natively (its submissions begin with a full barrier) on backends that read them at execution.
- The log gets `LoggedOp::WriteTlasTransforms`, replayed through the public method.
- `TlasInstancesImpl` gains `fn encodes_at_record(&self) -> bool` (default `false`; Metal `true`). It replaces today's `inner.is_none()` test for "the backend encodes builds from instances when they are recorded" (reusable-lists Errata: Metal pins the generation).

### 5.2 D3D12

- **Today** the descriptors (`D3D12_RAYTRACING_INSTANCE_DESC`, 64 bytes, the 3×4 row-major transform in the first 48) are in an upload heap, which the GPU can't write.
- **They move to a custom heap**: `CPUPageProperty` `WRITE_COMBINE`, `MemoryPoolPreference` `L0`, mapped for the object's life as today, created in `COMMON`. It is the same system memory as an upload heap, without the upload heap's fixed `GENERIC_READ` state.
  - Task 1 checked it on the RTX 3070 under the debug layer and GPU-based validation: it is a clean copy destination and build input, and an 80-instance update from it takes the same GPU time as from the upload heap (12.50 µs against 12.50 µs). There is no staging fallback (Q4).
  - The upload heap can't be a copy destination (the list's `Close` fails with `E_INVALIDARG`), which is why the heap must change.
- **Each native list tracks the descriptor buffers' states itself**, as the `dispatch_rays_indirect` patch chunks do. Every buffer decays to `COMMON` between segments, so each segment starts with every descriptor buffer in `COMMON`. Per descriptor buffer and segment the state goes `COMMON` → (build) `NON_PIXEL_SHADER_RESOURCE` → (transform write) `COPY_DEST` → `NON_PIXEL_SHADER_RESOURCE`.
  - **A build from instances** needs no transition: implicit promotion from `COMMON` is clean. The segment's state records the buffer as `NON_PIXEL_SHADER_RESOURCE` after it (the debug layer assumes that state from the first use on).
  - **A transform write:**
    - first in its segment (state `COMMON`): no barrier before the copies (implicit promotion to `COPY_DEST`, as the patch chunks do);
    - after a build in the same segment: `NON_PIXEL_SHADER_RESOURCE → COPY_DEST`. Claiming `COMMON` as the "before" state is debug-layer error 527;
    - then one `CopyBufferRegion` of 48 bytes per instance (to `64 * (first + i)`; 4-byte-aligned source offsets are fine);
    - then `COPY_DEST → NON_PIXEL_SHADER_RESOURCE`, which is required: a build from a buffer left in `COPY_DEST` is a debug-layer error.
  - **The decay between segments isn't checked by validation:** the debug layer and GPU-based validation don't check a buffer's "before" state at the start of a list (Task 1 claimed "no decay" in a second `ExecuteCommandLists` and got no message). It rests on the D3D12 rules (buffers decay to `COMMON` at the end of every `ExecuteCommandLists`), which compushady's segments and patch chunks already rely on. Resetting the states to `COMMON` at each segment boundary is the only correct choice.
- **Two native copies** (reusable-lists §5.2): both replay the same commands into the same buffer; they never run at once (queue order, leading full barrier).

### 5.3 Vulkan

- `VkAccelerationStructureInstanceKHR` is 64 bytes with the 3×4 row-major transform in the first 48, in a host-visible buffer. It gains `TRANSFER_DST` usage.
- A transform write is one `vkCmdCopyBuffer` with `count` regions of 48 bytes, to `64 * (first + i)`. It isn't a build, so the list flushes its pending merged builds first, as for any other command.
- The fenced full barrier (`ALL_COMMANDS` to `ALL_COMMANDS`, memory reads and writes) orders the copies after earlier builds that read the buffer and before later builds. Synchronization validation must stay clean (Task 1, then every task's validation run).
- **Confirmed by Task 1** on the RTX 3070 and the RX 6650 XT: correct results and no message. Without the barrier before the copy, or after it, synchronization validation reports `SYNC-HAZARD-WRITE-AFTER-READ` or `SYNC-HAZARD-READ-AFTER-WRITE` on Linux, so a test can catch a missing barrier there.
- **Synchronization validation must be enabled explicitly:** `COMPUSHADY_TEST_DEBUG=1` alone doesn't turn it on.
  - Linux (layer 1.4.341): `VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` (or `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=1`), no code change. The Vulkan task's Linux validation run uses it.
  - Windows (SDK layer 1.3.280): the variable has no effect, and even with `VkValidationFeaturesEXT` in code the layer doesn't track the instance reads of acceleration structure builds, so it misses these hazards. Windows can't check them.

### 5.4 Metal

- **Today** Metal has no native `TlasInstancesImpl`: a build from instances is encoded as an ordinary TLAS build from the CPU-side instances, into a fresh buffer of `MTLAccelerationStructureUserIDInstanceDescriptor` (`MTLPackedFloat4x3`, column-major: four packed columns of three floats). A GPU write into that fresh buffer would not persist (§4.1).
- **It gets one:** a persistent shared buffer of `max` UserID descriptors, written by `write` (converted to column-major, as `record_build_tlas` does now), and the table of BLASes their `accelerationStructureIndex` refers to.
  - `Op::BuildTlasFrom` encodes a TLAS build from that buffer, with the written count and the BLAS table as they are when it is encoded. `encodes_at_record()` is `true`, so the core keeps pinning the generation and touching the BLASes for residency, as today.
  - The checks of `record_build_tlas` (Metal BLASes, hit group at most 255) move to `write`.
- **A transform write** is a compute dispatch of an internal kernel, `cs_tlas_transforms`. Each thread reads 12 floats at `offset + 48 * i` of `src` and writes the four columns of descriptor `first + i`. The kernel is compiled once per device and cached, like the `dispatch_rays_indirect` patch kernel (`rays_patch`); `offset`, `first` and `count` go in with `setBytes`.
- **Ordering holds by construction:** the descriptor buffer is an ordinary hazard-tracked `MTLBuffer`, so Metal orders the compute encoder that writes it against the acceleration structure encoders that read it, in the same command buffer and across command buffers. `src` is handled like any buffer a compute dispatch reads: a placed (untracked) `src` makes the encoder wait for the device fence, or get a memory barrier when the compute encoder is reused, as compute dispatches do.
  - **It can't be observed on the M2 Pro:** that GPU runs the encoders of a command buffer one after the other even with no dependency (Task 1: two independent compute encoders took twice as long as one), and Metal's validation doesn't report missing ordering. Task 1's negative controls (no fence, an untracked descriptor buffer) gave correct results 100 times out of 100. Neither the spike nor the tests can catch a mistake here; the Metal task documents this in the code.
- **The descriptor** (`MTLAccelerationStructureUserIDInstanceDescriptor`) is 68 bytes, 4-byte aligned, measured by Task 1:

  | Field | Offset |
  |---|---|
  | `transformationMatrix` (`MTLPackedFloat4x3`: four columns of three floats) | 0 |
  | `options` | 48 |
  | `mask` | 52 |
  | `intersectionFunctionTableOffset` | 56 |
  | `accelerationStructureIndex` | 60 |
  | `userID` | 64 |

  68 is the stride of the buffer and of the kernel. The MSL struct `{ packed_float3 columns[4]; uint options, mask, intersectionFunctionTableOffset, accelerationStructureIndex, userID; }` has the same layout.
- **The kernel was verified** by Task 1: binding `src` at a 4-byte offset raises no validation message, refits read the GPU-written columns, and they equal the CPU conversion of `record_build_tlas` exactly.

### 5.5 wgpu

`Unsupported`, as for all ray tracing in compushady's wgpu backend. wgpu 30 would not allow it anyway: its `Tlas` holds the instances on the CPU (`Vec<Option<TlasInstance>>`) and uploads them itself at `build_acceleration_structures`.

## 6. Front ends

**C:**

```c
int32_t compushady_command_list_write_tlas_transforms(CompushadyCommandList* list, const CompushadyTlasInstances* instances,
                                                      const CompushadyResource* src, uint64_t offset, uint32_t first, uint32_t count);
```

```c
// As compushady_tlas_instances_write, into instances first..first + count.
int32_t compushady_tlas_instances_write_range(const CompushadyTlasInstances* instances, uint32_t first,
                                              const CompushadyBlas* const* blases, const float* transforms, const uint32_t* ids,
                                              const uint8_t* masks, const uint32_t* hit_groups, const uint32_t* flags, size_t count);
```

**Python:** `CommandList.write_tlas_transforms(instances, buffer, offset=0, first=0, count=None)`. `count=None` means `instances.max_instances - first`. It is recorded like `build_tlas_from`, and works on reusable lists. `TlasInstances.write_range(first, instances)` mirrors the Rust method.

**JS:** nothing. JS has no ray tracing.

## 7. Testing

A new `tests/tlas_transforms.rs`, on every backend with ray tracing and reusable lists, with validation on (`COMPUSHADY_TEST_DEBUG=1` on D3D12 and Vulkan, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on Metal). The scene, the box BLAS and the `RAY_X` query come from `tests/reusable_tlas.rs`.

1. **GPU move:** instances written by the CPU, then a recorded list that copies a transform from a buffer, updates the TLAS and casts a ray. Changing the buffer between submits moves the hit distance.
2. **Layout:** a transform with a rotation, a non-uniform scale and a translation, written once by the CPU and once by the GPU. Several rays (hit distance and instance id) give identical results. A transposed or offset copy would fail this.
3. **Range:** with three instances, `first = 1, count = 1` changes only instance 1's hit (told apart by id); the others keep their CPU transforms.
4. **Order within a list:** write A, update, ray into slot 0; write B, update, ray into slot 1, in one list. Slot 0 sees A, slot 1 sees B.
5. **Compute-written, K ticks per submit:** a dispatch computes tick `base + k`'s transform from a push constant and a `base` buffer, and the list ends with a dispatch that adds K. K = 4 ticks per list, submitted 3 times without waiting. All 12 hit distances match the CPU's prediction. Validation is clean, which covers the leading full barrier and the D3D12 copies and replays.
6. **Persistence and the CPU:**
   - a later list that only builds sees the GPU-written transform;
   - a CPU `write` then replaces it;
   - `write` while a submission that only writes transforms is in flight is `Error::Value`.
7. **One-shot list:** the same as test 1 in a one-shot list, including Metal's encode-at-record path.
8. **Errors** (§3.1): a range past `max_instances`; `offset` not a multiple of 4; a source too small, and an overflowing range; a texture, a TLAS or a readback buffer as source; another device's buffer or instances; inside a render pass. `count == 0` succeeds.
9. **Existing `reusable_tlas` tests** pass unchanged on every backend, now over the custom heap (D3D12) and the persistent buffer (Metal).
10. **Fake-backend unit tests** in `command_list.rs`: the command is fenced on a native-instances backend, the list's submissions begin with a full barrier, the log replays it, and the submission becomes the instances' last user.
11. **Front ends:** C, test 1; Python, tests 1 and 6's refusal.
12. **`write_range`:** on every backend with ray tracing, moving one of three instances with `write_range` moves only its hit; the others keep theirs. Its checks (`first` past the count, the range past `max_instances`, in flight) are fake-backend unit tests.

**Measurement:** `examples/resubmit.rs` gains `--gpu-transforms` (2 of the 80 instances moved by a compute dispatch and `write_tlas_transforms`, no CPU `write`) and `--ticks K`. It reports CPU and GPU time per tick for K = 1, 4 and 16 on every backend. On D3D12 and Vulkan the CPU time per tick is expected to fall about as 1/K; Metal is expected not to. As in the reusable-lists plan, the numbers are reported, not tuned.

## 8. Open questions (with recommended answers)

- **Q1. API shape.** Recommended: **(a)**, a recorded `write_tlas_transforms` from a buffer into a range (§3.1). It is portable (row-major source everywhere), composes (write a subset once, build several times; several writes per build), and keeps the BLAS references on the CPU, where lifetimes and update checks need them. Rejected:
  - **(b) instances whose transforms are read from a user buffer at every build** (an internal pass before each build): a special case of (a) that hides the copy, copies all `max` transforms per build, and ties the instances to one buffer for their whole life. It can be layered on (a) later.
  - **(c) exposing the native descriptor buffer** for shaders to write: not portable (Metal is column-major and refers to BLASes by index into a CPU-built table), and a shader could write BLAS addresses that compushady neither keeps alive nor checks.
  - **(d) a `TlasInstances::transforms()` buffer that shaders write directly**, copied at each build: one less command for the application, but the same full copy per build as (b), and one more resource per `TlasInstances`.
- **Q2. Source layout.** Recommended: 48 bytes per transform, tightly packed, with `offset` a multiple of 4. No stride parameter: a compute pass can write the packed layout as easily as any other, and a stride can be added later without a break. The 4-byte rule is what Metal's kernel needs; D3D12 and Vulkan buffer copies need none.
- **Q3. Hazards: fence the command, or track the descriptor buffer?** Recommended: **fence it** on D3D12 and Vulkan, like `build_tlas_from`, and make its submissions begin with a full barrier. The builds that read the instances are fenced anyway, because the tracker can't see the BLASes. Tracking the descriptor buffer as a resource would need D3D12 states the core doesn't model for an internal buffer, and would save at most one barrier per tick.
- **Q4. D3D12 storage.** Resolved by Task 1: a **custom heap** (`WRITE_COMBINE`, `L0`, created in `COMMON`) for every `TlasInstances`. It is a valid copy destination and build input under the debug layer and GPU-based validation, and builds from it take the same GPU time as from the upload heap (§5.2). The staging fallback (a default-heap descriptor buffer plus a persistent upload staging buffer copied in a submission's prefix) is dropped.
- **Q5. Metal: persistent descriptor buffer.** Recommended: yes (§5.4), so GPU writes persist as on D3D12 and Vulkan (§4.1). Rejected: keeping Metal's per-build buffer and applying a list's pending GPU writes to the next build in the same list. Transforms would then not persist across lists or submissions, and portable code would behave differently on Metal. Task 1 confirmed it: GPU writes into a persistent buffer persist, refits read them, and the CPU and GPU conversions agree.
- **Q6. Writes past the written count.** Recommended: allowed, with no effect (§4.1), and no submit-time check. The count can change between recording and submission, a check would refuse lists that are valid for some counts, and on D3D12 and Vulkan those entries are inactive anyway.
- **Q7. `write` while a transform-writing submission is in flight.** Recommended: refused, as for readers (§4.2). The alternative, letting the CPU write and the pending GPU write land on top, would make the result depend on timing.
- **Q8. Validation of GPU data.** Recommended: none (§4.3), documented. A GPU-side check would cost a pass per build and could only report after the fact; the CPU `write` doesn't check transforms today either.
- **Q9. A capability flag.** Recommended: none. The command works wherever `create_tlas_instances` does. A device without ray tracing already refuses both.
- **Q10. `count == 0`.** Recommended: succeeds and records nothing, as an empty copy region would. Python's default `count=None` covers the usual "the rest of the room".

## 9. Compatibility and scope

- **Nothing that runs today changes behaviour.**
  - `write`, `build_tlas_from` and `build_tlas` give the same results.
  - D3D12 `TlasInstances` move from an upload heap to a custom heap of the same memory (Q4). Metal's builds from instances read a persistent buffer instead of a fresh one (§5.4); the one-shot generation rule is unchanged.
  - The only new refusal, `write` while a transform-writing submission is in flight, needs the new command.
- **Rust:** a new method on `CommandList` and one on `TlasInstances` (`write_range`). `TlasInstancesImpl::encodes_at_record`, `TlasInstancesImpl::write_range` and `Op::WriteTlasTransforms` are internal. No source break.
- **The C API and Python only grow.** JS doesn't change.
- **Departures** found while implementing go into a dated "Errata" section below, as for the earlier specs.

## Errata (2026-12-03)

- **§3.1, refused calls:** a refused `write_tlas_transforms` (`Error::Value`) leaves the list usable; it is not poisoned. That is the codebase's rule for every validation error, `build_tlas_from`'s included: only backend errors poison a list. Test 8 records valid commands on the list after its refusals.
- **§5.2, D3D12:** as written. The custom heap neither helps nor hurts the GPU time of builds: the slow builds a renderer saw in recorded lists come from the command allocators the native copies record into, not from where the descriptors live (plan Task 3, Step 0).
- **D3D12, warm command allocators (outside this spec's changes, fixed with it):** on the RTX 3070 (driver 610.88), an acceleration structure build recorded into a command allocator and list that have never recorded one costs about 60 µs more GPU time at every execution of that recording, whatever the instance count, mode, scratch, barriers or heap; once the pair has recorded a build and been reset, its builds run at full speed. A recorded list's second native copy records into a new pair and kept it, so every other submission was slow. The backend now records a TLAS build of zero instances into each pair the first time the pool hands it out, on every device with ray tracing (never executed; then the pair is reset as usual). Measured as in plan Task 3 Step 0 (80-instance update, medians of 2,000 ticks): recorded copies 13.31 / 73.73 µs before, 13.31–14.34 on both copies and on a second recorded list after; one-shot 13.31–14.34 both. A new pair costs about 300 µs of CPU to create; the warm-up adds about 10 µs to it (291–306 µs without it, 305–321 µs with it, one outlier at 381), and nothing on devices without ray tracing. Plan Task 4 first warmed pairs only once the device had created an acceleration structure or a `TlasInstances`; a reusable list created before them kept a cold pair (72.70 against 14.34 µs), so plan Task 5 warms on every ray tracing device. `bench_recorded_copies_build_alike` (in `tests/tlas_transforms.rs`, ignored) checks it, with one of its recorded lists created before the BLAS: it failed at 72.70 against 14.34 µs without the warm-up, and with the first trigger.
- **§3.2, `write_range`:** added by plan Q12, as written in §3.2. An empty slice succeeds without the in-flight check and without bumping the generation (it changes nothing).
- **§4.2, refused calls under D3D12 GPU-based validation:** with `COMPUSHADY_SYNC_VALIDATION=1` the submissions complete before the next CPU call, so the two tests of the in-flight refusal (`reusable_tlas::write_while_in_flight_is_refused`, already before this plan, and `gpu_writes_persist_and_cpu_wins`) fail there because `write` succeeds. That is the validation's timing, not a missing refusal; every other check of both tests passes, and the gates run them without GPU-based validation.
- **§5.1, native instances everywhere:** with Metal's `MetalTlasInstances` (plan Task 5) every backend with ray tracing has native instances, so `DeviceImpl::create_tlas_instances` returns `Result<Arc<dyn TlasInstancesImpl>>` instead of an `Option`, and `TlasInstances::inner` is no longer optional (both internal). The Task 2 interim, `write_tlas_transforms` returning `Unsupported` for instances without a native side, is gone. The core no longer reads stored transforms: what it keeps per instance is the BLAS and the flags, for the update checks.
- **§5.4, Metal, as built:**
  - `write`'s checks of `record_build_tlas` (a Metal BLAS, hit group at most 255: `Unsupported`) fire at `TlasInstances::write` and `write_range`, not at `build_tlas_from`.
  - `write_range` only grows the BLAS table; `write` replaces it. Entries no longer referenced stay in the build's `instancedAccelerationStructures` (and resident) until the next `write`. Updates are unaffected: the core refuses an update whose BLASes changed.
  - Builds from instances read the transforms when the GPU runs them, as on D3D12 and Vulkan, so a one-shot list sees GPU writes submitted between its recording and its submission. CPU writes in between are still refused (the generation, reusable-lists §3.2).
  - Ordering of the transform dispatch against the builds holds by construction (the descriptor buffer is hazard-tracked, checked by a `debug_assert`; a placed `src` gets the device fence or a memory barrier, as a compute dispatch does) and remains unobservable on the M2 Pro, as §5.4 says. A comment at `Op::WriteTlasTransforms` says so.
  - Test 5 asserts `debug_replays() == 3` on Metal, where every submission replays the log, and `debug_submit_count() == 3` elsewhere.
- **§6, front ends:** the C test reaches `COMPUSHADY_ERROR_UNSUPPORTED` through `compushady_device_create_tlas_instances`: without ray tracing no `TlasInstances` exists, so `write_tlas_transforms`' own `Unsupported` can't be reached from C. Python raises `ValueError` for a negative `offset`, `first` or `count` (ctypes would wrap them).
- **D3D12, `submit_recorded`'s CPU cost (plan Task 3 Step 0 (b), outside this spec):** not reproduced as a renderer reported it: on the RTX 3070 a recorded submission with an 80-instance build costs 0.0506 ms against 0.0588 ms for a one-shot submission (recording not included). The build adds 0.024 ms to a recorded submission: about 12 µs for the full-barrier prefix list (8 to record it, 4.6 more in `ExecuteCommandLists`) and 6 µs for the update checks. Follow-up, not done: put the leading full barrier into each native copy's first segment at `finish`, or keep closed prefix lists per recorded list, so such a submission executes no prefix list.
- **The RX 6650 XT's clock (RADV):** the GPU's clock follows the load (`power_dpm_force_performance_level` `auto`; levels 500–2,765 MHz). A benchmark of small submissions with waits keeps it near 700 MHz for seconds at a time, so a TLAS update measured 322 µs one-shot and 361 µs recorded in one run and 103–136 µs in another (plan Task 5). Comparisons on that machine need several runs or a pinned clock, which needs root; the gates and measurements here don't pin it.
- **§7, measurement** (plan Task 7, `examples/resubmit.rs --gpu-transforms`; the full tables are in the crate README, "Transforms from the GPU"). The tick: an 80-instance update with 2 instances moving, a ray query dispatch of 80 rays, a `dispatch_rays`, 2 timestamps; one submission in flight, waits by polling.
  - **CPU per tick falls with K on D3D12 and Vulkan, but less than 1/K.** A submission's CPU cost grows by about 5–8 µs per tick (mostly the per-build update checks of §4.4): 0.051, 0.072 and 0.155 ms for K = 1, 4 and 16 on D3D12, 0.031, 0.053 and 0.15 on Windows Vulkan, 0.025, 0.040 and 0.10 on RADV. Per tick that is 0.0096, 0.0093 and 0.0062 ms at K = 16, against 0.057, 0.039 and 0.034–0.039 ms for a CPU `write` of the 80 instances and a one-tick recorded list.
  - **Metal falls too, from 0.054 to 0.028 ms per tick,** against the "not on Metal" expectation: the fixed cost of a submission is shared by K ticks, while the replay adds about 0.026 ms per tick. It stays slightly above recording the same ticks into a one-shot list at every K (0.049 to 0.027 ms), as §4.4 says: there K ticks per submission save the application's recording only.
  - **GPU per tick:** the transform write and its fencing show no consistent cost on D3D12 (0.028–0.048 ms against 0.032–0.038 for the CPU write), RADV (0.090–0.093 against 0.092–0.110) or Metal past K = 1 (0.143–0.157 against 0.144–0.146). Windows Vulkan shows 0.044–0.082 ms against 0.029–0.035, varying with the GPU clock between runs (1,455–1,965 MHz sampled, not pinned). Tracking the descriptor buffer instead of fencing (Q3) is the follow-up if that matters. A rerun (2026-12-04) at a steady 1,815 MHz (P0, the GPU 2–15% busy) found no growth with K: one K = 16 round took 0.049 ms against 0.031 for the others, and the re-record rows vary as much. The transform write itself costs about 0.005 ms per tick.
  - **RADV's clock** moved between 700 and 2,765 MHz during the runs (sampled every 0.5 s): one run sat near 700 MHz most of the time and doubled the re-record times; the GPU-transform rows were the same in both runs.

## Errata: tracked, not fenced (2026-12-03, after the async queues)

§4.1's fence (and Q3's answer), and the reusable-lists Errata rule that a build from instances is fenced and every submission of a list holding one begins with a full barrier, are replaced. A renderer that splits its cameras over the main and compute queues measured the cost: after a fenced build every resource is unknown, so the next list on the other queue waits for everything the main queue submitted (async-queues §4.2), and the two halves took turns (2.48 ms per tick on two queues against 2.21 on one, 128 cameras, RTX 3070). Both operations are now ordinary tracked uses where the backend reads the instances at execution (D3D12, Vulkan):

- **The instances' buffer has a tracker key.** `TlasInstances` creates a core-side resource for it (`InstancesBuffer`, a buffer of 64 bytes per instance, forgotten when the last user drops it). A build from the instances reads it (`ShaderRead` at the build stage: Vulkan's `SHADER_READ` at `ACCELERATION_STRUCTURE_BUILD`, how builds read their input buffers); `write_tlas_transforms` writes it (`CopyDst`, transfer). Barriers between them, fix-ups at submit and cross-queue waits follow the ordinary rules.
- **The BLASes the build reads.** At record time the build reads (`AccelRead`, build stage) the BLASes the instances reference then, plus every BLAS the list built or refit before it: the instances may be written to reference those before the submit. This set is also what a trace through the TLAS later in the same list reads (async-queues §4.5); the device's TLAS→BLAS record at commit is still what the build read at submit.
- **At submit** (every submission of a recorded list, under the device-state lock, from what the instances hold then, as the update checks): when the instances were written by the CPU since the recording (the write generation changed), each BLAS they reference that the build was not recorded as reading is read from the start of the submission. A BLAS the list doesn't use otherwise becomes an extra first use, like a BLAS of a TLAS rebuilt since recording (async-queues §4.5): a fix-up from its last build and a wait for it on another queue, in the build and trace stages. A BLAS the list uses otherwise (read through another TLAS) gets a full barrier at the start of the submission instead: its in-list barriers were recorded without the build's read. The list's other reads of it already wait for its last write.
- **A BLAS built or refit later in the list** than a build from instances that wasn't recorded as reading it could still be read by that build at submit. The list records a read of it (build stage, no operation) just before such a build, so the write gets a barrier after the earlier build. Once per BLAS and build from instances.
- **D3D12:** the instances' buffer is no `D3d12Resource`, so the core's barriers on it map to nothing, and `cross_queue` answers `Same`. §5.2's per-segment states order a transform write against the builds of its segment (the `NON_PIXEL_SHADER_RESOURCE ↔ COPY_DEST` transitions, which drain the earlier accesses), and the decay at each `ExecuteCommandLists` boundary orders segments and lists, as for every buffer. Only lists that write transforms hold explicit transitions of the buffer, and those are writes, which wait for every other queue's readers, so two queues never hold explicit transitions of it at once (async-queues §4.3, ERROR 1047). BLAS and TLAS hazards are UAV barriers, as for slice builds.
- **Vulkan:** the core's barriers on the buffer are memory barriers (no buffer handle is needed). Merged builds are flushed at a barrier, as before.
- **Metal** is unchanged: it encodes builds at record time with the BLASes it tracks then, orders the descriptor buffer itself, and its lists wait for the instances' last user on another queue (`Resolved::instance_waits`, now for such instances only).
- **What stays:** a recorded list that builds still begins every native submission after the first with a full barrier (reusable-lists §4.3, the scratch). Heap and bindless pipelines stay fenced. No backend keeps the fence for these two operations.
- **Validation:** Windows' layer 1.3.280 doesn't track the instance reads of builds (§5.3), so the Linux layer (1.4.341) with synchronization validation is the check for Vulkan.
- **Subresource records merge after a whole use (found by the measurement below).** Without the fence the commit no longer rewrote every key's record each submission, and a texture array the renderer uploads one subresource at a time (131 slices × 11 mips) kept 1,441 per-subresource records that every submission's fix-ups walked: 40 µs more CPU per submission. A whole use now merges a key's per-subresource records when they were last written on one queue and left by one holder: the latest write and, per queue, the latest read (`REntry::merge_one_queue`). Waits can only grow, to a later value of the same queue; records written on different queues stay apart.
- **Measured** (the renderer's two-queue mode, D3D12, RTX 3070, 128 cameras at 256², blended, shade 0, `--bench --gpu-data --strata-only --ticks 96`, three interleaved runs per build, P0 at 1,815–1,965 MHz, GPU idle before each run). The renderer's bench resolves the timestamps of both queues' lists into one readback buffer, which by itself makes each compute list wait for the main queue's last list; the copy measured here resolves the compute lists' timestamps into a buffer of their own (both builds).
  - Before (main): two queues 2.464–2.468 ms GPU per tick, 389 fps end to end, 393–394 pipelined; the compute list F_A starts 0.078 ms after M_B ends (0.88 ms after M_A, the list it depends on). One queue 2.206–2.211 ms, 472 pipelined.
  - After: F_A starts 0.075 ms after M_A ends and runs beside M_B (it starts 1.27 ms before M_B ends); F_B starts 0.072 ms after M_B (0.47 before). The waits now cover only what the lists share. But on this GPU the overlapped passes slow each other down (splat 0.82 → 1.25 ms, fill_holes 0.75 → 1.54 ms, both halves added): 2.587–2.627 ms per tick, 366–371 fps end to end, 366–368 pipelined. One queue is unchanged (2.127–2.202 ms, 470–472 pipelined). CPU per tick: one queue 0.108–0.109 ms against 0.110–0.113, two queues 0.223–0.229 against 0.268–0.276.
  - The 240-tick check with two queues gives the one-queue totals: rays 246,965,099, wrong-object 5,451,499–5,451,500, hidden 3,646, dropped 0 (colour error sums within hole-order noise).

### One compute pass on Vulkan (2026-12-30)

§5.3's copy had one `VkBufferCopy` region per instance. On NVIDIA each costs the GPU about 0.4 µs: 13,312 transforms took 5.0 ms a tick (RTX PRO 4000, driver 595); 0.05 ms with one dispatch. So on Vulkan the command is now a compute pass of the backend (`tlas_transforms.comp`, reading and writing through buffer device addresses, which ray tracing requires anyway), and the core tracks it as one (`TlasInstancesImpl::writes_by_dispatch`: the source `ShaderRead`, the instances `Storage`, at the compute stage). The API, the queues that record it and its order are unchanged. It replaces the pipeline bound for compute, as every dispatch may. D3D12 still copies instance by instance (not measured with many).
