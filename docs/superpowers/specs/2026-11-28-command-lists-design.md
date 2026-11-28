# Command lists with automatic barriers

Status: design, awaiting approval. Step 1 of the work that lets a full renderer (Sandtable) run on compushady.

## 1. Problem

Every compushady operation (`dispatch`, `draw`, `dispatch_rays`, `copy_to`, `Tlas::build`, `clear`) records its own command buffer, wraps the work in full memory barriers and submits it (`backend/vulkan/mod.rs` `Logical::record`). That is always correct, but a renderer that runs dozens of passes per frame pays one submission and two full GPU drains per pass.

## 2. Goal

Record many operations into one `CommandList` and submit it once. compushady inserts a barrier only where two operations really conflict, which it can work out from what each operation binds.

Out of scope for this step: render passes with several draws, configurable raster state, new formats, sampler options, binding objects, timestamps and interop. They are later steps. Pipelines are created exactly as today.

## 3. API

All additive. Existing calls keep their behaviour, including their full barriers.

```rust
pub struct CommandList { .. }   // Send, not Sync; no lifetime parameter

impl Device {
    pub fn create_command_list(&self) -> Result<CommandList>;
    pub fn submit(&self, list: CommandList) -> Result<Fence>;
    pub fn submit_async(&self, list: CommandList) -> GpuFuture;
}

impl CommandList {
    pub fn dispatch(&mut self, c: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()>;
    pub fn dispatch_indirect(&mut self, c: &Compute, args: &Resource, offset: u64, push: &[u8]) -> Result<()>;
    pub fn dispatch_rays(&mut self, rt: &RayTracer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()>;
    pub fn draw(&mut self, r: &Rasterizer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()>;
    pub fn draw_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()>;
    pub fn dispatch_mesh(&mut self, r: &Rasterizer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()>;
    pub fn dispatch_mesh_indirect(&mut self, r: &Rasterizer, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()>;
    pub fn clear(&mut self, r: &Rasterizer, color: [f32; 4]) -> Result<()>;
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &CopyRegion) -> Result<()>;
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>]) -> Result<()>;
    /// Force a full barrier on these resources before the next operation (for hazards the
    /// tracker cannot see, such as resources reached through a DescriptorHeap).
    pub fn barrier(&mut self, resources: &[&Resource]) -> Result<()>;
}
```

Recording validates its arguments as the one-shot calls do (objects from the same device and backend, indirect arguments in a buffer, and so on) and returns `Error::Value` immediately. `submit` fails only on backend errors.

## 4. Semantics

1. **Bindings are captured at record time.** Each recorded command uses the resources its pipeline is bound to when it is recorded, and its push constants are copied. A later `bind_*` affects only commands recorded afterwards. So one pipeline can be recorded many times in one list with different resources.
2. **Copy-on-write binding versions.** Each backend makes this work by giving a pipeline a new descriptor set (Vulkan), descriptor table range (D3D12) or argument table (Metal) when `bind_*` is called and the current version is referenced by an unsubmitted list or by in-flight work. Old versions are recycled once their fence completes. A side effect: `bind_*` on Vulkan stops calling `wait_idle` (today `vulkan/compute.rs` `bind`), for one-shot use too.
3. **Lifetimes.** A list holds an `Arc` to every resource, pipeline and binding version it touches. On submit, they move into the returned `Fence`'s keep-alive list (the existing `Fence::_keep`).
4. **One use.** `submit` consumes the list; reusable lists can come later. Dropping an unsubmitted list frees it without running anything.
5. **Ordering.** Lists may be recorded on different threads. The GPU runs them in submission order. One-shot calls are ordered with lists by the same rule.
6. **TLAS builds.** `build_tlas` copies the instance descriptors into an upload buffer owned by the list at record time. The synchronous `Tlas::build` stays.
7. **Draws.** A recorded `draw`, `draw_indirect`, `dispatch_mesh*` or `clear` runs in its own render pass on the targets baked into the `Rasterizer`, with the same load and store behaviour as the one-shot call. Several draws in one pass come with render passes, in a later step.

## 5. Access derived from each operation

| Source | Access |
|---|---|
| pipeline `cbv`, `srv` (buffers, textures, TLAS) | read, in the stages of the pipeline |
| pipeline `uav` | read + write |
| `Rasterizer` render targets | colour attachment write (and read when the pass loads) |
| `Rasterizer` depth target | depth read + write |
| indirect arguments | indirect read |
| `copy` | transfer read of `src`, transfer write of `dst` |
| `build_tlas` | acceleration-structure write of the TLAS; read of the BLASes |

Pipelines with `bindless` slots or a `DescriptorHeap` only report what is bound by slot. Resources they reach through a heap need `CommandList::barrier`. A later step can add a per-pipeline heap access class.

## 6. The tracker

**Core (backend-independent).**
- A per-list table keyed by the underlying resource. Buffers are tracked whole. Textures are tracked per (mip, slice) once any partial view (`mip_view`) touches them, and whole otherwise.
- Each entry holds the last access: stages, read or write, and the layout or state.
- Before each operation, the core compares the operation's accesses with the table:
  - read after read: nothing;
  - read after write, write after read, write after write: one barrier;
  - a UAV followed by a UAV on the same resource: a UAV barrier.
- The barriers needed by one operation are handed to the backend as one batch.
- Each list also keeps the first access of every resource. At `submit`, under the queue lock, the core compares those with the global state left by the previous submission and prepends a short fix-up batch, then updates the global state from the list's final accesses. This is what lets lists be recorded in parallel.
- Host access is unchanged: `upload` and `readback` on Upload and Readback heaps wait on fences, as today.

**Vulkan.**
- `vkCmdPipelineBarrier` with exact stage and access masks. No new extension is needed, so every device that works today keeps working.
- Images stay in `GENERAL`, except for transfer and the render-pass attachments, which today's render passes already transition. Optimal layouts can come later; the main gain is removing the drains.
- Lists with no hazards get no barriers at all, so independent work overlaps.

**D3D12.**
- Tracked `D3D12_RESOURCE_STATES`, with `Transition` barriers between states and `UAV` barriers between UAV writes. This replaces today's habit of returning everything to `COMMON` after each operation.
- At the end of a list, resources keep their state. The global state at submit records it, so the next list transitions from there.

**Metal.**
- One `MTLCommandBuffer` per list, with one encoder per run of consecutive compute (or render, or blit, or acceleration-structure) operations.
- Resources created by `Device` (tracked hazard mode by default) rely on Metal's own hazard tracking between and within encoders.
- Resources placed in a `Heap` (untracked) get explicit hazard handling: `memoryBarrierWithScope` inside a compute encoder, and `MTLFence` updates and waits between encoders.

**wgpu.** One `CommandEncoder` per list. The tracker emits nothing, because wgpu tracks hazards itself.

## 7. Front ends

- **C:** `cs_device_create_command_list`, `cs_command_list_dispatch`, `..._dispatch_indirect`, `..._dispatch_rays`, `..._draw`, `..._draw_indirect`, `..._dispatch_mesh`, `..._dispatch_mesh_indirect`, `..._clear`, `..._copy`, `..._build_tlas`, `..._barrier`, `cs_command_list_free`, and `cs_device_submit(device, list, fence_out)`, which consumes the list. Existing functions are unchanged.
- **Python:** `compushady.CommandList(device=None)` with the same methods, plus `submit()` returning a `Fence` and `submit_async()`.
- **JS/wasm:** `device.createCommandList()` with the same methods, and `submit()` returning a promise.

## 8. Testing

Rust (`crates/compushady/tests/command_list.rs`) and Python (`test/test_command_list.py`). Each test runs on Vulkan (Windows, Linux, macOS through MoltenVK), D3D12, Metal and wgpu:

1. A dispatch writes a buffer and the next reads it (read after write, compute to compute).
2. Two dispatches in a row increment the same UAV (UAV barrier).
3. A `copy` feeds a dispatch, and a dispatch feeds a `copy` into a readback buffer.
4. A draw renders a texture that a dispatch then reads.
5. `build_tlas` feeds a ray-query dispatch and a `dispatch_rays`.
6. Binding snapshot: record, rebind, record again. Both commands see their own resource.
7. Two lists recorded on two threads, submitted in order, with the second reading the first's output (the fix-up batch).
8. Independent dispatches: the result is correct, and on Vulkan and D3D12 no barrier is emitted between them (checked through a debug counter on the list).
9. Barriers are checked by the drivers too:
   - Vulkan tests run under `VK_LAYER_KHRONOS_validation` with synchronization validation enabled, and any reported hazard fails the test;
   - D3D12 tests run with the debug layer and GPU-based validation.
10. Speed check (an ignored-by-default bench): 1000 small dependent dispatches as one list versus 1000 one-shot calls.

JS: one browser test in `js/test`.

## 9. Compatibility

No existing signature or behaviour changes. One-shot calls keep their full barriers, so code that reaches resources through heaps, sparse tile rebinds or anything else the tracker cannot see stays correct. The only visible change is that `bind_*` no longer stalls on Vulkan.
