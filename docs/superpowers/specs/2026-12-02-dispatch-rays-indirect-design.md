# Indirect ray dispatches (`dispatch_rays_indirect`)

Status: approved by the user 2026-12-02. This is the step after step 6 (timestamps and debugging, `2026-11-28-timestamps-debugging-design.md`) in the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1, command lists (`2026-11-28-command-lists-design.md`), and on the ray-tracing pipelines that step 4 (`2026-11-28-ray-tracing-design.md`) left in place. It doesn't depend on step 6's code: where the two meet (§4.5) it says so.

## 1. Problem

What compushady has today:

- **Direct ray dispatches only.** `RayTracer::dispatch_rays(x, y, z, push)`, with `_submit` and `_async` (`raytracer.rs`), and `CommandList::dispatch_rays(rt, x, y, z, push)` (`command_list.rs:449`). The grid size is a CPU value fixed at record time.
- **Indirect forms for everything else.** `dispatch_indirect` (compute), `draw_indirect`, `draw_indexed_indirect` and `dispatch_mesh_indirect` read their arguments from a GPU buffer. A ray-tracing pipeline has no such call.

So a renderer whose GPU pass decides how many rays to launch (a compaction pass that counts the pixels needing a reflection ray, a probe-update pass that picks which probes to refresh, a tile classifier) must read the count back to the CPU, stall a frame, or launch the worst case and have most rays return at once. All three APIs compushady runs ray-tracing pipelines on can do better:

- D3D12: `ExecuteIndirect` with a `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` command signature (DXR 1.1);
- Vulkan: `vkCmdTraceRaysIndirectKHR`;
- Metal: the emulated pipeline is a compute kernel, and compute kernels have `dispatchThreadgroups(indirectBuffer:)`.

## 2. Goal

- **One indirect ray dispatch,** with width, height and depth read as three u32s from a GPU buffer at an offset, recorded in a command list or run as a one-shot call, mirroring `dispatch_indirect`.
- **The same shader binding table as `dispatch_rays`.** The user never sees shader-table addresses; the GPU picks only the grid size.
- **The same barriers story as every other operation:** the argument buffer is tracked, so a GPU pass that writes it earlier in the list is ordered before the dispatch with no user `barrier`.
- **Every backend that has `raytracing_pipeline`:** D3D12, Vulkan and Metal (emulated). wgpu stays `Error::Unsupported`, as for all ray tracing.
- **Front ends:** Rust, C and Python. JS has no ray tracing (WebGPU has none) and gets nothing.

Out of scope (§9): several dispatches from one call (count and stride), GPU-chosen shader tables (`VkTraceRaysIndirectCommand2KHR`), and clamping GPU-written sizes.

## 3. API

### 3.1 Calls

```rust
/// Size of the arguments of one indirect ray dispatch: 3 x u32 (width, height, depth), the
/// layout of `VkTraceRaysIndirectCommandKHR` and the tail of `D3D12_DISPATCH_RAYS_DESC`.
pub const DISPATCH_RAYS_ARGS_SIZE: u32 = 12;

impl CommandList {
    /// Like `dispatch_rays`, but width, height and depth are read (3 x u32) from `args` at
    /// `offset` when the GPU runs the dispatch.
    pub fn dispatch_rays_indirect(&mut self, rt: &RayTracer, args: &Resource, offset: u64, push: &[u8]) -> Result<()>;
}

impl RayTracer {
    /// `dispatch_rays_indirect` on a one-operation list, then wait.
    pub fn dispatch_rays_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()>;
    /// Queue it without waiting.
    pub fn dispatch_rays_indirect_submit(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<Fence>;
    /// As a future.
    pub fn dispatch_rays_indirect_async(&self, args: &Resource, offset: u64, push: &[u8]) -> GpuFuture;
}
```

Naming and argument order follow `CommandList::dispatch_indirect(c, args, offset, push)` and `Compute::dispatch_indirect{,_submit,_async}(args, offset, push)` (`lib.rs:919-939`). There is no descriptor struct: unlike `DrawIndirect`, a ray dispatch has no count buffer and no stride (§9). The constant is named after `DISPATCH_MESH_ARGS_SIZE` and `DRAW_INDIRECT_ARGS_SIZE` and exported next to them (`lib.rs:56`).

### 3.2 Argument layout

At `offset` in `args`, little-endian:

| Bytes | Field |
|---|---|
| 0..4 | width |
| 4..8 | height |
| 8..12 | depth |

This is exactly `VkTraceRaysIndirectCommandKHR`, the `Width`, `Height`, `Depth` tail of `D3D12_DISPATCH_RAYS_DESC`, and the same shape as `dispatch_indirect`'s group counts, so a compute pass that already writes `uint3` dispatch arguments writes ray dispatch arguments unchanged. `DispatchRaysDimensions()` in the shaders returns these three values, and `DispatchRaysIndex()` covers `[0, width) x [0, height) x [0, depth)`, as for the direct call.

**Offset alignment: 4 bytes.** It is what all three APIs need: `ExecuteIndirect`'s `ArgumentBufferOffset`, Vulkan's `indirectDeviceAddress` (VUID-vkCmdTraceRaysIndirectKHR-indirectDeviceAddress-03634 and its neighbours: a multiple of 4), and Metal's `indirectBufferOffset` and `setBuffer:offset:` for a `device uint*`. No backend needs more, because the user's 12 bytes are copied into an internal buffer on D3D12 and Metal (§4.1, §4.3) and read in place only on Vulkan.

**Zero sizes.** Any of the three being 0 launches no rays and is not an error. The rest of the list runs normally.

**Sizes beyond the device's limits** are the caller's responsibility, as they are for the direct call today (`dispatch_rays` doesn't check them either): D3D12 allows at most 2^30 rays per dispatch, Vulkan `maxRayDispatchInvocationCount` (at least 2^30) and per-dimension limits. compushady can't see GPU-written values at record time and doesn't clamp them (§10 Q4). The doc comment says so.

### 3.3 Capabilities

No new flag. `Capabilities::raytracing_pipeline` now also means "and `dispatch_rays_indirect` works":

- **D3D12** already requires `D3D12_RAYTRACING_TIER_1_1` for `raytracing` (`backend/d3d12/mod.rs:502`), and DXR 1.1 is what `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` needs. A tier 1.0 device reports `raytracing_pipeline: false` today, so `dispatch_rays_indirect` on it returns `Error::Unsupported` from the same check as `dispatch_rays`.
- **Vulkan.** `rayTracingPipelineTraceRaysIndirect` is required by the Vulkan spec's feature requirements whenever `rayTracingPipeline` is supported. Device creation (`backend/vulkan/mod.rs:414`) reads it next to `ray_tracing_pipeline` and enables it (`mod.rs:539`). A driver that reports `rayTracingPipeline` without it is non-conformant; compushady then leaves `rt_pipeline` off, so such a device reports `raytracing_pipeline: false` rather than a pipeline that half works (§10 Q2).
- **Metal:** the emulation needs nothing more than `dispatch_indirect` does.
- **wgpu:** `raytracing_pipeline` is false.

## 4. Backends

The core records a new `Op::DispatchRaysIndirect { pipeline, bindings, args, offset, push }` (and its name, `"DispatchRaysIndirect"`, in the op-name table at `command_list.rs:1158`). Each backend implements it as below.

### 4.1 D3D12

**The problem.** `ExecuteIndirect` with a `DISPATCH_RAYS` argument reads a whole `D3D12_DISPATCH_RAYS_DESC` (104 bytes) from the argument buffer: the ray-generation record, the miss, hit-group and callable table ranges, then width, height and depth. compushady builds the shader table itself (`backend/d3d12/compute.rs:322`, an upload-heap resource per `RayTracer`) and `dispatch_rays_desc` (`compute.rs:1220`) fills the addresses on the CPU. The user's buffer holds only the three u32s.

**Options.**

1. **The user's buffer holds a full descriptor.** compushady would expose each `RayTracer`'s shader-table addresses (a `fn dispatch_rays_desc_bytes()`), and the GPU pass would write 104 bytes. Rejected:
   - it is D3D12-only, so the argument layout would differ per backend, and portable code would need two writers;
   - it leaks GPU virtual addresses of compushady's internal tables into user buffers, where a stale copy after the `RayTracer` is dropped points at freed memory;
   - it breaks the "mirror `dispatch_indirect`" goal.
2. **The core patches an internal buffer with a compute shader.** A one-thread kernel reads the user's 12 bytes and writes them after a template. It works, but needs an internal root signature, pipeline and UAV descriptors on D3D12, and binds the user's buffer as an SRV, for no gain over a copy.
3. **The core patches an internal buffer with copies (recommended).** The descriptor's first 88 bytes (the four table ranges) are fixed for a `RayTracer`'s lifetime: its shader table never moves and has no per-dispatch data (shader-record data is out of scope, step 4 §9). Only the last 12 bytes change. So:
   - **Template.** At `RayTracer` creation the shader-table upload resource grows by one 64-byte-aligned, 128-byte region holding a `D3D12_DISPATCH_RAYS_DESC` with width, height and depth 0. It is written once, from the same values `dispatch_rays_desc` uses.
   - **Patch slots.** Each command list owns a pool of patch chunks: Default-heap buffers of 64 KiB, each cut into 104-byte slots (`ExecuteIndirect` needs 4-byte alignment and the GPU addresses inside need 8; 104 is both). A chunk returns to a per-device pool when the list's fence signals, as the scratch pool does (step 4 §3.3).
   - **Per dispatch,** in order:
     1. if the chunk is in `INDIRECT_ARGUMENT` from an earlier slot in this list, transition it to `COPY_DEST` (a fresh chunk is in `COMMON` and promotes to `COPY_DEST` implicitly);
     2. `CopyBufferRegion(slot, template, 88 bytes)`;
     3. `CopyBufferRegion(slot + 88, args, offset, 12 bytes)`;
     4. transition the chunk `COPY_DEST` → `INDIRECT_ARGUMENT`;
     5. `record_into` the pipeline, bindings and push constants as `DispatchRays` does (`command_list.rs:686`), then `ExecuteIndirect(rays_signature, 1, chunk, slot, None, 0)`.

   Why copies: no new shader or root signature, the argument layout is the same on every backend, and the user's buffer can be any non-Readback buffer (Upload buffers are valid copy sources). The cost is two small copies and up to two transitions per dispatch, against a ray dispatch that runs for hundreds of microseconds; Sandtable-style frames launch one or two of these.

**Command signature.** One per device, created on first use and kept in `Logical` next to `dispatch_signature` (`mod.rs:144`): one `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` argument, `ByteStride` 104, no root signature (it changes no root arguments). Creating it on a tier 1.1 device can't fail for capability reasons; a failure is an `Error::Backend` at record time.

**The user's buffer is a copy source on D3D12,** not an indirect argument: the tracker must transition it to `COPY_SOURCE`. §5 covers how the core learns that.

### 4.2 Vulkan

- **Recording.** `vkCmdTraceRaysIndirectKHR(cmd, &sbt.raygen, &sbt.miss, &sbt.hit, &sbt.callable, address)`, where `address` is `vkGetBufferDeviceAddress(args) + offset`. A new `record_dispatch_rays_indirect` sits next to `record_dispatch_rays` (`backend/vulkan/compute.rs:1131`) and uses the same `record_into` for the pipeline, descriptor sets and push constants. The device address is fetched once per buffer and cached on the resource (`raytracing.rs:48` fetches it ad hoc today).
- **Feature.** `rayTracingPipelineTraceRaysIndirect` enabled at device creation (§3.3).
- **Usage flags.** The argument buffer needs `INDIRECT_BUFFER` and `SHADER_DEVICE_ADDRESS`, and its memory `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`. Today every buffer gets `INDIRECT_BUFFER`, and every non-sparse buffer on a `raytracing` device gets `SHADER_DEVICE_ADDRESS` (`backend/vulkan/resource.rs:188-191`); memory from `allocate` (`resource.rs:61`), which `Heap`s use too (`resource.rs:92`), carries `DEVICE_ADDRESS`. Since `raytracing_pipeline` implies `raytracing`, every non-sparse buffer qualifies. Sparse buffers don't have `SHADER_DEVICE_ADDRESS`, so the core refuses them (§6, §10 Q3).
- **Alignment.** The address must be a multiple of 4; buffer device addresses are at least that aligned, so the 4-byte offset rule is enough.
- **Barriers.** The tracker's existing `Access::Indirect` at `Stages::INDIRECT` maps to `INDIRECT_COMMAND_READ` at `DRAW_INDIRECT` (`backend/vulkan/command_list.rs:156,176`). That is the right stage: the Vulkan spec defines `VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT` as where `VkTraceRaysIndirect*` structures are consumed. No patch buffer exists on Vulkan.

### 4.3 Metal

The emulated `RayTracer` (`shaders/rt_emulation.rs`) is a compute kernel with an 8x8x1 threadgroup (`THREADS`, `rt_emulation.rs:230`) that returns early for `id >= cs_rt_dimensions` (`rt_emulation.rs:664`). `cs_rt_dimensions` is a `uint3` in a constant buffer at `b1023`, which `encode_rays` (`backend/metal/compute.rs:355`) fills with `setBytes` and pairs with `ceil(w/8) x ceil(h/8) x d` threadgroups. The indirect version needs both values from the GPU:

- **Patch slot.** Each list owns a pool of 256-byte slots in tracked, shared-storage `MTLBuffer`s made by the device (not in a `Heap`), recycled when the list's command buffer completes. 256 bytes is the constant-buffer offset alignment Metal requires on macOS for Intel and AMD GPUs; Apple silicon needs less but one rule is simpler. A slot holds:
  - bytes 0..16: `uint4(width, height, depth, 0)`, the `b1023` constant buffer;
  - bytes 16..28: `MTLDispatchThreadgroupsIndirectArguments` = `(ceil(width/8), ceil(height/8), depth)`.
- **Patch kernel.** An internal MSL kernel, compiled once per device on first use, one thread:
  ```metal
  kernel void cs_rays_patch(device const uint* args [[buffer(0)]], device uint* slot [[buffer(1)]]) {
      uint w = args[0], h = args[1], d = args[2];
      slot[0] = w; slot[1] = h; slot[2] = d; slot[3] = 0;
      slot[4] = w / 8 + (w % 8 != 0); slot[5] = h / 8 + (h % 8 != 0); slot[6] = d;   // no overflow near u32::MAX
  }
  ```
  `args` is bound with `setBuffer:offset:` at the user's offset (4-byte aligned) and the slot at its own offset. The divisors come from `THREADS`; the kernel source is generated from it, so the two can't drift.
- **Per dispatch,** in the list's current compute encoder (step 1 groups consecutive compute operations into one encoder):
  1. `dispatchThreadgroups(1x1x1)` of the patch kernel;
  2. the emulated kernel through `encode_into`, with the `b1023` constants taken from the slot (`setBuffer:offset:`) instead of `setBytes`. `encode_into`'s `constants: Option<[u32; 4]>` (`compute.rs:190`) becomes an enum of inline bytes or a buffer and offset;
  3. `dispatchThreadgroupsWithIndirectBuffer:slot indirectBufferOffset:slot+16 threadsPerThreadgroup:8x8x1`.
- **Hazards, consistent with `dispatch_indirect`** (`backend/metal/command_list.rs:354`):
  - The patch kernel reads the user's buffer as a shader read. If that buffer is placed in a `Heap` (untracked) and was written earlier in the open encoder, the existing untracked-hazard handling (a `memoryBarrierWithScope`) orders it, because it is a shader access, not an argument fetch. So the `split` rule that `dispatch_indirect` needs for an untracked argument buffer isn't needed here.
  - The patch slot is a tracked resource, written by one dispatch and read as indirect arguments and as a constant buffer by the next, in a serial compute encoder. Metal's hazard tracking orders that, as it does today for `dispatch_indirect` on a tracked argument buffer written earlier in the same encoder.
- **Zero sizes** give 0 threadgroups in some dimension, which Metal runs as an empty dispatch.

### 4.4 wgpu

`Error::Unsupported`, from the core's `raytracing_pipeline` check before anything reaches the backend, as for `dispatch_rays`. The wgpu `Op` match gets an arm that returns `Error::Unsupported` for completeness.

### 4.5 Meeting step 6

Step 6 is on its own branch; this step is specified against main and merges after it. Where they touch:

- **Metal timestamps** sample at encoder boundaries. The patch kernel and the ray dispatch share one encoder, so a `write_timestamp` pair around `dispatch_rays_indirect` measures both, and the patch adds no encoder.
- **Labels.** D3D12 patch chunks and Metal patch buffers are labelled `"compushady dispatch_rays_indirect patch"`, so captures and DRED page-fault reports name them.
- **Breadcrumbs.** DRED shows the two `CopyBufferRegion`s and the `ExecuteIndirect` as separate operations inside the user's debug group. Nothing else changes.

## 5. Barriers

The access table of step 1 §5 gains one row. The argument buffer's access depends on how the backend reads it:

| Backend | Argument buffer access | Internal patch buffer |
|---|---|---|
| D3D12 | `Access::CopySrc` at `Stages::TRANSFER` | backend-owned: `COPY_DEST` → `INDIRECT_ARGUMENT`, emitted by the backend (§4.1) |
| Vulkan | `Access::Indirect` at `Stages::INDIRECT` | none |
| Metal | `Access::ShaderRead` at `Stages::COMPUTE` | tracked by Metal (§4.3) |

The core asks the backend once per device through a new `DeviceImpl::rays_indirect_args_access() -> (Access, Stages)`, defaulting to `(Indirect, INDIRECT)`, and passes the answer to `resource_use` (`command_list.rs:311`). The pipeline's bindings are tracked at `Stages::RAY_TRACING` exactly as for `dispatch_rays`.

- **Write, then indirect read.** A compute pass that writes the arguments as a UAV, followed by `dispatch_rays_indirect`, gets one barrier from the tracker: `UNORDERED_ACCESS` → `COPY_SOURCE` on D3D12, `SHADER_WRITE` → `INDIRECT_COMMAND_READ` on Vulkan, and Metal's own tracking.
- **Read merges.** An argument buffer that the pipeline also binds as an SRV is two reads in one operation, merged as for `dispatch_indirect` (`tracker.rs:126`). On D3D12, `COPY_SOURCE | ALL_SHADER_RESOURCE` is a legal combined state.
- **Heap and bindless pipelines** are fenced as for `dispatch_rays` (`rt.heap.is_some()`).
- **Patch buffers aren't tracked by the core.** They are created, written and read inside one backend operation and never visible to the user, as the TLAS instance upload buffer of `build_tlas` isn't (step 4 §3.4).

## 6. Validation

All `Error::Value` at record time unless noted, before the tracker moves, so a refusal never poisons the list:

1. **Inside a render pass:** `not_in_pass("dispatch_rays_indirect")`, as for `dispatch_rays`.
2. **Device:** the `RayTracer` and `args` both belong to the list's device (`check_device`).
3. **Capability:** without `raytracing_pipeline`, `Error::Unsupported`, checked before the tracker as `dispatch_rays` does (`command_list.rs:454`).
4. **Push constants:** `rt.check_push(push)`.
5. **`args` is a buffer:** a texture or a view of one is refused.
6. **Heap type:** a `HeapType::Readback` buffer is refused, as `set_index_buffer` refuses one (`command_list.rs:839`): D3D12 keeps it in `COPY_DEST` and it can be neither indirect arguments nor a copy source. Default and Upload are accepted.
7. **Sparse buffers** are refused on every backend: Vulkan can't take their device address (§4.2), and one rule everywhere beats a Vulkan-only error.
8. **Offset:** a multiple of 4.
9. **Size:** `offset + 12 <= args.size()`, computed with `checked_add`, so `u64::MAX - 3` is a clean error and not an overflow.

The checks live in a `RayTracer::check_indirect(args, offset, push)`, shared by the list call and the one-shot forms (which go through the list call).

**A gap in `dispatch_indirect` noticed on the way.** `Compute::check_indirect` (`lib.rs:905`) checks only "is a buffer" and `offset + 12 > size`: it accepts unaligned offsets and Readback buffers, and the addition can overflow. Rules 6, 8 and 9 belong there too. Whether to fix it in this step is §10 Q6.

## 7. Front ends

- **C.** Three functions, shaped like their direct and compute neighbours (`compushady-capi/src/lib.rs:806, 1204, 1649, 2675, 2691`):
  - `compushady_raytracer_dispatch_rays_indirect(raytracer, args, offset, push, push_len)`;
  - `compushady_raytracer_dispatch_rays_indirect_submit(raytracer, args, offset, push, push_len, fence_out)`;
  - `compushady_command_list_dispatch_rays_indirect(list, raytracer, args, offset, push, push_len)`.

  Errors map to the existing codes (Value, Unsupported). No new types.
- **Python.**
  - `RayTracer.dispatch_rays_indirect(indirect_buffer, offset=0, push=None)`, `dispatch_rays_indirect_submit` (returns a `Fence`) and `async dispatch_rays_indirect_async`, next to `dispatch_rays` (`python/compushady/__init__.py:1340`).
  - `CommandList.dispatch_rays_indirect(raytracer, indirect_buffer, offset=0, push=None)`, next to `dispatch_indirect` (`__init__.py:1373`).
  - `compushady.DISPATCH_RAYS_ARGS_SIZE = 12`, next to `DRAW_INDEXED_INDIRECT_ARGS_SIZE` (`__init__.py:78`).
  - `_native.py` signatures for the three C functions.
- **JS.** Nothing: WebGPU has no ray tracing. The note at `js/compushady.js:510` ("no `buildTlas` or `dispatchRays`") adds `dispatchRaysIndirect`.
- **README.**
  - The ray-tracing section (around line 741) gets a short example: a compute pass writes `uint3(count, 1, 1)` into a buffer, then `raytracer.dispatch_rays_indirect(args)`.
  - The command-list paragraph (line 849) adds `dispatch_rays_indirect` to the operations lists record.
  - The feature table's "Indirect draws / dispatches" row stays as is; a footnote under the table says indirect ray dispatches follow the "Ray tracing pipelines" row.

## 8. Testing

Rust in `crates/compushady/tests/raytracing.rs` and `tests/command_list.rs`, Python in `test/test_raytracing.py` and `test/test_command_list.py`. All use `devices()` and skip without `raytracing_pipeline`. The shaders follow the RADV rule from step 4 §7 (no `continue` inside a ray-query loop).

1. **GPU-chosen coverage.** In one list:
   - a compute pass writes `(13, 7, 2)` at offset 16 of a Default buffer (sizes that aren't multiples of 8, to exercise Metal's rounding and early return);
   - `dispatch_rays_indirect(rt, args, 16, &[])`, whose raygen writes `1 + linear index` into a UAV of 256 u32s prefilled with `0xFFFFFFFF`, and writes `DispatchRaysDimensions()` into a second UAV;
   - a copy into a Readback buffer.

   Checks: exactly the 13 x 7 x 2 = 182 entries carry their own index, the other 74 are still `0xFFFFFFFF`, and the reported dimensions are `(13, 7, 2)`. No user `barrier` is recorded: the tracker's barrier between the compute write and the indirect read is what this test exercises.
2. **Same results as the direct call.** The scene of `ray_tracing_pipeline` (`tests/raytracing.rs:118`): miss shaders, a hit group, a TLAS and push constants. The image from `dispatch_rays_indirect` with `(w, h, 1)` in an Upload buffer written by `upload()` matches `dispatch_rays(w, h, 1)` byte for byte. On D3D12 this checks the template's shader-table ranges.
3. **Two dispatches, one list.** Arguments at offsets 0 and 12 of one buffer, `(4, 4, 1)` and `(9, 1, 1)`, each writing a different UAV. Both outputs are right. On D3D12 this reuses a patch chunk across two slots (the `INDIRECT_ARGUMENT` → `COPY_DEST` transition); on Metal it takes two slots.
4. **Zero sizes.** `(0, 5, 1)`, `(5, 0, 1)` and `(5, 5, 0)`: the output UAV is untouched, and a direct dispatch recorded after them in the same list still runs.
5. **One-shot forms.** `RayTracer::dispatch_rays_indirect`, `_submit` (then `wait`) and `_async` (with `pollster`, as the other async tests do) each give test 1's coverage.
6. **Refusals,** each an `Error::Value` (or `Unsupported`), and after each one a valid `dispatch_rays_indirect` on the same list submits and gives the right result (the list isn't poisoned):
   - offset 2 (unaligned); offset `size - 8` (too small); offset `u64::MAX - 3` (overflow);
   - a texture as `args`; a Readback buffer; a sparse buffer (where `sparse` is supported);
   - inside `begin_render`/`end_render`;
   - `args` from another device (where two devices exist);
   - push constants larger than `push_size`;
   - on wgpu, and on any device without `raytracing_pipeline`: `Error::Unsupported`.
7. **Metal encoder count.** With step 6's `debug_encoder_count` (main has no encoder counter), a compute dispatch followed by `dispatch_rays_indirect` uses one compute encoder.
8. **Drivers check the barriers.** Tests 1 and 3 run under `VK_LAYER_KHRONOS_validation` with synchronization validation, and under the D3D12 debug layer with GPU-based validation, as step 1 §8 test 9 does. Any reported hazard fails the test.
9. **Front ends.** Python mirrors tests 1, 4 and 6. C covers `compushady_command_list_dispatch_rays_indirect` and `compushady_raytracer_dispatch_rays_indirect_submit` with test 1's coverage check.

Everything runs on Windows (D3D12, Vulkan), Linux (Vulkan, on 192.168.173.111) and Mac (Metal). MoltenVK has no `VK_KHR_ray_tracing_pipeline`, so Vulkan on Mac skips.

## 9. Out of scope

- **Several dispatches per call** (a count and a stride, `ExecuteIndirect`'s `MaxCommandCount` and a count buffer). Vulkan has no counted form of `vkCmdTraceRaysIndirectKHR`, so it would be a loop of single calls there; a list can record several `dispatch_rays_indirect` calls instead.
- **GPU-chosen shader tables:** `vkCmdTraceRaysIndirect2KHR` (`VK_KHR_ray_tracing_maintenance1`) or a user-written `D3D12_DISPATCH_RAYS_DESC`. compushady keeps owning the shader table.
- **Clamping or validating GPU-written sizes** (§10 Q4).
- **Shader-record (local root) data,** still out of scope from step 4.
- **wgpu and JS,** with the rest of ray tracing.
- **Enhanced barriers on D3D12** to avoid the patch chunk's state toggles.

## 10. Open questions

**Q1. D3D12: how do the shader tables get into the indirect arguments?**
Answer: copies into a list-owned patch slot, after a per-`RayTracer` template (§4.1, option 3). The user's buffer holds only width, height and depth on every backend; no GPU addresses leak; no internal shader is needed on D3D12.

**Q2. Does this need a `Capabilities` flag?**
Answer: no. D3D12 already requires DXR 1.1 for any ray tracing, Metal needs nothing new, and Vulkan's `rayTracingPipelineTraceRaysIndirect` is required alongside `rayTracingPipeline`. compushady enables it and treats a device without it as having no ray-tracing pipelines (§3.3). If testing finds a conformant driver that lacks it, a `raytracing_pipeline_indirect` flag is added then.

**Q3. Sparse argument buffers?**
Answer: refused on every backend (§6 rule 7). Giving sparse buffers `SHADER_DEVICE_ADDRESS` on Vulkan is possible but touches every sparse buffer for a case no one needs, and the rule stays the same on every backend.

**Q4. Clamp GPU-written sizes to the device's limits?**
Answer: no. The direct call doesn't check its sizes either, clamping on D3D12 would need a compute patch instead of a copy, and a clamped dispatch silently misses rays, which is harder to debug than a validation-layer report. The doc comment states the limits. A `Limits::max_ray_dispatch_invocations` field can come later if a renderer needs to size its writes against it.

**Q5. Where does the template live on D3D12?**
Answer: in the `RayTracer`'s existing shader-table upload resource, as an extra 128-byte region written at creation. It lives exactly as long as the tables it points at, and needs no new allocation.

**Q6. Fix `dispatch_indirect`'s validation gaps in this step?**
`Compute::check_indirect` accepts unaligned offsets and Readback buffers and can overflow on `offset + 12` (§6). All three are undefined behaviour in the APIs today, so making them `Error::Value` only turns silent misbehaviour into an error, but it does change what an existing call accepts. Answer (user, 2026-12-02): yes, as a separate commit in this step, sharing one helper with `dispatch_rays_indirect`, with the three refusals added to `tests/indirect.rs`.

**Q7. Does this step wait for step 6 to merge?**
Answer: implement it on main after step 6 merges. The two share the `Op` enum, the Metal compute-encoder code and test helpers (`debug_encoder_count`); landing in order avoids a conflict and lets test 7 use step 6's counter. (Step 6 Tasks 1–7, including `debug_encoder_count`, reached main at 8f116fa on 2026-12-02; the rest of step 6 still comes first.)

## Errata (2026-12-02)

Planning and building the step (`docs/superpowers/plans/2026-12-02-dispatch-rays-indirect.md`, questions Q1–Q13, and the rulings recorded while it was built) found places where this spec does not match the code or the APIs. These amend the sections above; where they disagree, the errata win. Each item names the plan's open question or review finding.

### Design

- **§3.3 Vulkan feature (plan Q1).** The requirement was checked against the Vulkan specification ("Feature Requirements": `rayTracingPipelineTraceRaysIndirect` is required with `VK_KHR_ray_tracing_pipeline`). compushady still reads the feature at device creation and requires it for `raytracing_pipeline`.
- **§4.1 D3D12 template and copies (Q1, Q5).** The template is a 128-byte region of the `RayTracer`'s own shader-table upload resource, written at creation. Each `dispatch_rays_indirect` copies the template's 88 bytes of table ranges into a list-owned patch slot and the caller's 12 bytes (width, height and depth) after them, and runs `ExecuteIndirect` on the slot. The caller's buffer is only a copy source (`COPY_SOURCE`).
- **§4.1 command signature (Q8).** The `DISPATCH_RAYS` command signature is cached in `Logical`'s existing per-type signature map (`indirect_signature`), not in a field next to `dispatch_signature`.
- **§4.1, §4.3 patch pools (Q9).** Patch chunks come from a per-device pool of their own (`patch_pool`, next to the scratch pool), not from the scratch pool, so they carry the label `"compushady dispatch_rays_indirect patch"`. D3D12 chunks are Default buffers created in `COMMON`; Metal chunks are tracked, shared-storage buffers.
- **§4.1 segment split (Q7).** A segment split resets every chunk's "left in `INDIRECT_ARGUMENT`" flag: each segment starts with the chunks in `COMMON`, because each segment is its own `ExecuteCommandLists`. The reset is correct and is kept, but validation cannot tell it from its absence: without it the second segment emits an `INDIRECT_ARGUMENT -> COPY_DEST` transition on a chunk that has decayed to `COMMON`, and for a buffer that is also legal (the debug layer accepts that before-state). It would matter if segments were ever batched into one `ExecuteCommandLists`.
- **§4.3 Metal patch kernel (Q10).** The kernel's divisors come from the `RayTracer`'s own threadgroup size (`MetalCompute::threads`, which the emulation sets from `THREADS`), with one cached pipeline per size, not from `THREADS` directly: `shaders::rt_emulation` compiles only with the `dxc` and `spirv-cross` features and the Metal backend never names it.
- **§4.3 Metal encoder.** The patch kernel and the emulated dispatch share one compute encoder, so `debug_encoder_count` is unchanged by the patch.
- **§6 `dispatch_indirect` (Q6, user ruling 2026-12-02).** `dispatch_indirect` now refuses unaligned offsets, Readback argument buffers and ranges that overflow (`offset + 12`), all as `Error::Value`, from one helper shared with `dispatch_rays_indirect` (`check_indirect_args`: rules 5, 6, 8 and 9). The change is a separate commit with the three refusals in `tests/indirect.rs`. Rule 7 (sparse) applies to `dispatch_rays_indirect` only; `dispatch_indirect` still accepts sparse buffers. The tightening reaches Python and JavaScript too (`dispatchIndirect` calls the same Rust).
- **§3.2 limits.** Sizes are not clamped or checked against the device's limits (Q4); the doc comments and the READMEs say so.

### Tests

- **§8 test 5 (R3).** Futures are driven with `pollster::block_on`, as the spec says. The plan's draft erratum (that the crate has no `pollster`) was wrong: it is a dependency through the default `wgpu` feature and other test files already use it, so no erratum applies.
- **§8 test 6, last bullet (Q4).** Without ray tracing pipelines no `RayTracer` exists, so the GPU test asserts `create_raytracer`'s `Error::Unsupported`; the list call's own check is tested on the fake backend.
- **§8 test 7.** The test also asserts 0 encoders on the other backends, where the hook counts none.
- **§8 test 9 (Q12).** The C test makes its objects in Rust and wraps them in the C handle types; its arguments are uploaded, not written by the GPU.
- **§8 test 9, Python (review M-7).** The refusal test covers the unaligned, too-small and overflowing offsets, a Readback buffer, a texture, oversized push constants and a call inside a render pass. Sparse and other-device arguments are tested in Rust only.
- **§8 test 1 (Q13, review I-2).** The argument writer runs a dependent multiply-add chain of about 1 ms before it stores, on purpose, so that a fetch which doesn't wait for the write reads zeros and fails the coverage check.
- **§8 test 8 (Q13, review I-2).** The Vulkan validation layer cannot see `vkCmdTraceRaysIndirectKHR`'s argument read (a device address, not a buffer range), and Metal has no hazard validator. The slow writer and a one-off negative run per backend stand in for them: test 1 run with the core's `resource_use(args)` removed. Results: on Vulkan (Windows and Linux) it fails 3 runs out of 3, and on D3D12 it fails (also under GPU-based validation), so the barrier is load-bearing on both. On Metal test 1 still passes without the barrier, because Metal tracks the device-created arguments buffer itself and the patch kernel waits on the writer anyway: the core's barrier is untested there by test 1.
- **Heap-placed arguments (final review I-2, P1).** `rays_indirect_args_placed_in_a_heap` in `tests/command_list.rs` is test 1 with the arguments in a buffer placed in a heap (`create_buffer_placed`), written by the slow writer in the same list. On Metal the buffer is then untracked, the one case where the core's barrier matters there (a `memoryBarrierWithScope` in the shared compute encoder). It runs on D3D12, Vulkan (Windows and Linux) and Metal. A one-off negative run on the Mac (Metal, M2 Pro) with the core's `resource_use(args)` removed still passes, 3 runs out of 3: the encoder dispatches serially and Apple silicon orders the write before the argument read anyway. The barrier stays (Metal does not promise that ordering for untracked resources) and the test is the positive check; the barrier is untested on Metal.
- **Added test: `rays_indirect_past_one_patch_chunk` (Task 4 review).** 630 dispatches of (1, 1, 1) and one of (5, 1, 1) in one list must launch 635 rays. It takes a second patch chunk on both pooled backends: on D3D12 the 631st dispatch starts chunk 1 (630 slots a chunk) and grows `patch_indirect`; on Metal the 257th starts the second 256-slot chunk.
- **Added test: `rays_indirect_across_a_segment_split` (Q7, review I-1).** In `tests/command_list.rs`: a heap compute dispatch between two indirect ray dispatches. It runs D3D12's segment split under GPU-based validation and passes; as noted above it covers the path, not the reset itself. It skips on Metal, which has no descriptor heaps (9 of the step's 10 new GPU tests run there).

### Validation layers

- **VUID-vkCmd\*-None-08608 (layer 1.3.280).** On Windows Vulkan the layer reports `VUID-vkCmdTraceRaysIndirectKHR-None-08608` (and the same for direct ray dispatches) after a `begin_render` that set the viewport, scissor and blend constants, before a ray tracing bind: it believes the pipeline does not use that dynamic state. A direct `dispatch_rays` in the same sequence reports the same ID, so it is a false positive of that layer version, not of this step. The tests' `clean()` filters exactly five IDs (the TraceRays, TraceRaysIndirect, Dispatch, DispatchIndirect and DispatchBase forms), so a real 08608 on a draw is still reported.
- **Follow-up (P2).** Set the Vulkan pass's default dynamic state lazily (at the first draw that needs it, not in `begin_render`). That removes the 08608 false positive at its source, and the filter can then go.

### Merging with reusable command lists

- **Patch pools follow `accel_scratch`.** Here `submit` gives a list's patch chunks back to the device pool at once, stamped with that submission's fence value (D3D12) or command buffer (Metal). A reusable list runs its recording again, so whichever branch merges second makes the patch chunks follow the list's acceleration-structure scratch: on D3D12 they are kept per native copy, re-stamped with each submission's fence value and given back on Drop; on Metal, which always replays, `finish` returns them as it returns scratch. `patch_indirect` needs no change: each execution starts with the chunks decayed to `COMMON`. `dispatch_rays_indirect` also needs its operation-log entry.
