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

No new type or method. Two rules widen (§4.2):
- what the instances hold is the last write in time, by the CPU (`write`) or by the GPU (`write_tlas_transforms`, at execution);
- `write` is refused while a submission that reads **or writes** the instances is in flight.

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
- **`TlasInstances::write`:** `Error::Value` while a submission that reads or writes the instances is in flight (§4.2).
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
- **They move to a custom heap**: `CPUPageProperty` `WRITE_COMBINE`, `MemoryPoolPreference` `L0`, mapped for the object's life as today, created in `COMMON`. It is the same system memory as an upload heap, without the upload heap's fixed `GENERIC_READ` state. The plan's Task 1 checks it under the debug layer and GPU-based validation (Q4).
- **Each native list tracks the descriptor buffers' states itself**, as the `dispatch_rays_indirect` patch chunks do. Every buffer decays to `COMMON` between segments, so each segment starts with every descriptor buffer in `COMMON`.
  - **A transform write** transitions the buffer to `COPY_DEST`, records one `CopyBufferRegion` of 48 bytes per instance (to `64 * (first + i)`), then transitions it to `NON_PIXEL_SHADER_RESOURCE`.
  - **A build from instances** transitions it from `COMMON` to `NON_PIXEL_SHADER_RESOURCE` when it isn't there already. Whether the explicit transition is needed (or implicit promotion is enough) is Task 1's finding.
- **Two native copies** (reusable-lists §5.2): both replay the same commands into the same buffer; they never run at once (queue order, leading full barrier).

### 5.3 Vulkan

- `VkAccelerationStructureInstanceKHR` is 64 bytes with the 3×4 row-major transform in the first 48, in a host-visible buffer. It gains `TRANSFER_DST` usage.
- A transform write is one `vkCmdCopyBuffer` with `count` regions of 48 bytes, to `64 * (first + i)`. It isn't a build, so the list flushes its pending merged builds first, as for any other command.
- The fenced full barrier (`ALL_COMMANDS` to `ALL_COMMANDS`, memory reads and writes) orders the copies after earlier builds that read the buffer and before later builds. Synchronization validation must stay clean (Task 1, then every task's validation run).

### 5.4 Metal

- **Today** Metal has no native `TlasInstancesImpl`: a build from instances is encoded as an ordinary TLAS build from the CPU-side instances, into a fresh buffer of `MTLAccelerationStructureUserIDInstanceDescriptor` (`MTLPackedFloat4x3`, column-major: four packed columns of three floats). A GPU write into that fresh buffer would not persist (§4.1).
- **It gets one:** a persistent shared buffer of `max` UserID descriptors, written by `write` (converted to column-major, as `record_build_tlas` does now), and the table of BLASes their `accelerationStructureIndex` refers to.
  - `Op::BuildTlasFrom` encodes a TLAS build from that buffer, with the written count and the BLAS table as they are when it is encoded. `encodes_at_record()` is `true`, so the core keeps pinning the generation and touching the BLASes for residency, as today.
  - The checks of `record_build_tlas` (Metal BLASes, hit group at most 255) move to `write`.
- **A transform write** is a compute dispatch of an internal kernel, `cs_tlas_transforms`. Each thread reads 12 floats at `offset + 48 * i` of `src` and writes the four columns of descriptor `first + i`. The kernel is compiled once per device and cached, like the `dispatch_rays_indirect` patch kernel (`rays_patch`); `offset`, `first` and `count` go in with `setBytes`.
- **Ordering:** the descriptor buffer is an ordinary hazard-tracked `MTLBuffer`, so Metal orders the compute encoder that writes it against the acceleration structure encoders that read it, in the same command buffer and across command buffers. `src` is handled like any buffer a compute dispatch reads (including the untracked-resource handling of placed resources). Task 1 checks this under `MTL_DEBUG_LAYER`.
- **The descriptor's size** (68 bytes on the SDK compushady builds with; Task 1 records `size_of`) is the stride of the buffer and of the kernel.

### 5.5 wgpu

`Unsupported`, as for all ray tracing in compushady's wgpu backend. wgpu 30 would not allow it anyway: its `Tlas` holds the instances on the CPU (`Vec<Option<TlasInstance>>`) and uploads them itself at `build_acceleration_structures`.

## 6. Front ends

**C:**

```c
int32_t compushady_command_list_write_tlas_transforms(CompushadyCommandList* list, const CompushadyTlasInstances* instances,
                                                      const CompushadyResource* src, uint64_t offset, uint32_t first, uint32_t count);
```

**Python:** `CommandList.write_tlas_transforms(instances, buffer, offset=0, first=0, count=None)`. `count=None` means `instances.max_instances - first`. It is recorded like `build_tlas_from`, and works on reusable lists.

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

**Measurement:** `examples/resubmit.rs` gains `--gpu-transforms` (2 of the 80 instances moved by a compute dispatch and `write_tlas_transforms`, no CPU `write`) and `--ticks K`. It reports CPU and GPU time per tick for K = 1, 4 and 16 on every backend. On D3D12 and Vulkan the CPU time per tick is expected to fall about as 1/K; Metal is expected not to. As in the reusable-lists plan, the numbers are reported, not tuned.

## 8. Open questions (with recommended answers)

- **Q1. API shape.** Recommended: **(a)**, a recorded `write_tlas_transforms` from a buffer into a range (§3.1). It is portable (row-major source everywhere), composes (write a subset once, build several times; several writes per build), and keeps the BLAS references on the CPU, where lifetimes and update checks need them. Rejected:
  - **(b) instances whose transforms are read from a user buffer at every build** (an internal pass before each build): a special case of (a) that hides the copy, copies all `max` transforms per build, and ties the instances to one buffer for their whole life. It can be layered on (a) later.
  - **(c) exposing the native descriptor buffer** for shaders to write: not portable (Metal is column-major and refers to BLASes by index into a CPU-built table), and a shader could write BLAS addresses that compushady neither keeps alive nor checks.
  - **(d) a `TlasInstances::transforms()` buffer that shaders write directly**, copied at each build: one less command for the application, but the same full copy per build as (b), and one more resource per `TlasInstances`.
- **Q2. Source layout.** Recommended: 48 bytes per transform, tightly packed, with `offset` a multiple of 4. No stride parameter: a compute pass can write the packed layout as easily as any other, and a stride can be added later without a break. The 4-byte rule is what Metal's kernel needs; D3D12 and Vulkan buffer copies need none.
- **Q3. Hazards: fence the command, or track the descriptor buffer?** Recommended: **fence it** on D3D12 and Vulkan, like `build_tlas_from`, and make its submissions begin with a full barrier. The builds that read the instances are fenced anyway, because the tracker can't see the BLASes. Tracking the descriptor buffer as a resource would need D3D12 states the core doesn't model for an internal buffer, and would save at most one barrier per tick.
- **Q4. D3D12 storage.** Recommended: a **custom heap** (`WRITE_COMBINE`, `L0`) for every `TlasInstances`, if Task 1 shows it is a valid copy destination and build input under the debug layer and GPU-based validation, and that builds from it cost the same GPU time as from the upload heap. Fallback: a default-heap descriptor buffer plus a persistent upload staging buffer. `write` then fills the staging buffer and marks it dirty, and the next submission that reads or writes the instances copies it in its prefix. That is more code, and it adds a copy to the first submission after each `write`.
- **Q5. Metal: persistent descriptor buffer.** Recommended: yes (§5.4), so GPU writes persist as on D3D12 and Vulkan (§4.1). Rejected: keeping Metal's per-build buffer and applying a list's pending GPU writes to the next build in the same list. Transforms would then not persist across lists or submissions, and portable code would behave differently on Metal.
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
- **Rust:** a new method on `CommandList`. `TlasInstancesImpl::encodes_at_record` and `Op::WriteTlasTransforms` are internal. No source break.
- **The C API and Python only grow.** JS doesn't change.
- **Departures** found while implementing go into a dated "Errata" section below, as for the earlier specs.
