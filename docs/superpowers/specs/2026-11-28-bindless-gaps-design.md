# Bindless gaps: declared heap accesses, dynamic offsets, buffer views and acceleration structures in heaps

Status: approved by the user 2026-11-28. This is step 9 of the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1 (command lists) and step 4 (acceleration structures).

The user asked for this spec to be written without the usual per-decision questions. §8 lists the author's decisions for review.

## 1. Problem

compushady has two kinds of bindless access:

- **`bindless` slot arrays** on a pipeline;
- **`DescriptorHeap`.** Shader Model 6.6 `ResourceDescriptorHeap[i]` and `SamplerDescriptorHeap[i]`, on compute, rasterizer and ray tracing pipelines, with `add_*`, `set_*` and `remove` (`heap.rs`).

Four gaps matter for a renderer.

1. **Full barriers around every heap operation.** The step 1 tracker can't see which resources a heap or bindless shader touches. So every operation on such a pipeline gets a full barrier before it, and leaves the global state *unknown* after it (command lists spec §5). A frame that draws every material through the heap pays two full barriers per draw. The step 1 spec leaves "a per-pipeline heap access class" for later; this is that step.
2. **No dynamic offsets.** Sandtable uses 10 bindings with `has_dynamic_offset: true` (`lighting.rs:144`, `lines.rs:67`, `merge.rs:57`, `gi/probes.rs` …). They select a per-draw or per-probe slice of one uniform buffer with `set_bind_group(.., &[offset])`. compushady's only per-operation data is push constants, which are 128 bytes on some devices and too small for those structs. Step 1 snapshots bindings at record time, so rebinding a different buffer per draw creates a new binding version each time.
3. **No buffer views.** A buffer binds whole. Sub-allocated data (shared mesh buffers, per-frame ring buffers) can't be bound as a range, in slots or in a heap. Sandtable's ray-tracing and mesh paths read shared buffers through offsets they compute themselves; with heaps, a range view is the natural replacement.
4. **No acceleration structures in Vulkan heaps.** `vulkan/compute.rs:642` rejects acceleration structures in bindless pipelines. Heap-mode ray-query shaders, which Sandtable's material-heap passes will be, can't reach a TLAS through the heap on Vulkan.

## 2. Goal

- **Declared accesses.** A command list can declare the resources a heap or bindless operation reads and writes. With a declaration, the tracker emits precise barriers instead of full ones. Without one, today's full fencing stays.
- **Dynamic offsets** on CBV slots, set per operation in a command list.
- **Buffer views.** A range with an optional stride or format, usable anywhere a buffer is: slots, named bindings and heaps.
- **Acceleration structures in heaps on Vulkan,** where the device supports `VK_EXT_mutable_descriptor_type` with acceleration-structure descriptors.
- **Every front end.**

## 3. Declared heap accesses

### 3.1 API

```rust
impl CommandList {
    /// Declare what the next operation on a heap or bindless pipeline accesses through the heap or its
    /// bindless arrays. Resources bound in ordinary slots need no declaration (the tracker sees them).
    pub fn heap_accesses(&mut self, uses: &[(&Resource, HeapAccess)]) -> Result<()>;
    /// Declare once for every following heap/bindless operation in this list until changed or cleared.
    pub fn set_heap_accesses(&mut self, uses: &[(&Resource, HeapAccess)]) -> Result<()>;
    pub fn clear_heap_accesses(&mut self);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeapAccess { Read, Write, ReadWrite }
```

- `heap_accesses` applies to the next heap or bindless operation only. `set_heap_accesses` applies to all of them until it is replaced or cleared. When both are present, the operation uses the union.
- **The tracker records the declared uses** like slot bindings: `Read` is `ShaderRead` (`AccelRead` for a TLAS), and `Write` and `ReadWrite` are `Storage`. They are recorded in the stages of the pipeline.
- **With a declaration,** a heap or bindless operation gets no full barrier and doesn't make the state *unknown*. Only declared and slot-bound resources are tracked.
- **Without one,** behaviour is exactly as in step 1: a full barrier, then *unknown*.
- **The declaration is a promise.** Touching an undeclared resource through the heap is a data race that compushady can't detect. In debug mode, Vulkan synchronization validation and D3D12 GPU-based validation report it, as they report any missing barrier.

### 3.2 Residency on Metal

Metal needs `useResource:usage:stages:` for every resource an argument buffer reaches. Today the heap path makes every resource in the heap resident on each encoder (`metal/bindless.rs`).

- With a declaration, the encoder calls `useResource` with the declared usage for the declared resources only.
- Resources in the heap but undeclared stay resident through `useHeap:` when they live in a compushady `Heap`, and through today's all-resources path otherwise. Residency is about memory, not synchronization, so over-declaring residency is safe.

### 3.3 Sandtable's use

Per frame, the material pass calls `set_heap_accesses` once with the material textures it streams in (read) and the G-buffer targets bound as storage (write). The material textures change only when a texture finishes streaming, so the declaration is rebuilt only then, and draws stop paying full barriers.

## 4. Dynamic offsets

### 4.1 API

```rust
pub struct ComputeDesc<'a> {      // and RasterizerDesc, RayTracerDesc
    // ... existing fields ...
    /// The first `dynamic_cbv` CBV slots take an offset per operation (`set_dynamic_offsets`).
    pub dynamic_cbv: u32,         // new, default 0
}

impl CommandList {
    /// Offsets, in bytes, for the dynamic CBV slots of the next operations' pipeline; one per dynamic slot.
    /// Each must be a multiple of 256 and leave at least the CBV's declared size in the buffer.
    pub fn set_dynamic_offsets(&mut self, offsets: &[u32]) -> Result<()>;
}
```

- **Lifetime.** Offsets stay set until the next `set_dynamic_offsets` or pipeline change. A pipeline with `dynamic_cbv > 0` and no offsets set uses 0 for each.
- **Alignment.** 256 is D3D12's CBV alignment and covers every Vulkan device (`minUniformBufferOffsetAlignment` ≤ 256) and Metal (256 for constant buffers on macOS).
- **Size.** The bound size of a dynamic CBV is the buffer size minus the largest offset allowed. The CBV is bound with a size of `cbuffer` bytes from reflection, rounded up to 256.
- **Tracking.** Dynamic CBVs are tracked like other CBVs: the whole buffer, read. Offsets change no binding version, because the snapshot doesn't change.

### 4.2 Backends

| | Pipeline | Per operation |
|---|---|---|
| D3D12 | dynamic CBVs become root CBVs (`D3D12_ROOT_PARAMETER_TYPE_CBV`) instead of descriptor-table entries | `SetComputeRootConstantBufferView` or `SetGraphicsRootConstantBufferView` with the buffer's GPU VA + offset |
| Vulkan | descriptor type `UNIFORM_BUFFER_DYNAMIC` for those bindings | the `pDynamicOffsets` of `vkCmdBindDescriptorSets` |
| Metal | the CBV's argument-buffer entry is skipped, and the buffer is bound directly at a reserved buffer index per dynamic slot (SPIRV-Cross maps it through the resource binding remap compushady already uses) | `setBuffer:offset:atIndex:` or `setBufferOffset:atIndex:` |
| wgpu | `has_dynamic_offset: true` | `set_bind_group(.., offsets)` |

**Limits.** `dynamic_cbv` up to 8, which covers D3D12 root-signature space and Vulkan's guaranteed `maxDescriptorSetUniformBuffersDynamic`. More is an `Error::Value`.

**One-shot calls.** `dispatch`, `draw` and the other one-shot calls on a pipeline with `dynamic_cbv` use offsets 0. Python and C one-shot calls gain an optional `dynamic_offsets` argument.

## 5. Buffer views

### 5.1 API

```rust
pub struct BufferViewDesc {
    pub offset: u64,
    pub size: u64,                 // 0: to the end of the buffer
    pub stride: u32,               // structured view (StructuredBuffer<T>); 0 = keep the buffer's
    pub format: Option<Format>,    // typed view (Buffer<float4>); None = keep the buffer's
}
impl Buffer { pub fn view(&self, desc: &BufferViewDesc) -> Result<Buffer>; }
```

- A buffer view is a `Resource` like a texture view. It can go in slots, `named` and the heap (`add_srv`, `add_uav` and `add_cbv`). It can't be copied: copies take the buffer itself with offsets, as with texture views.
- Views of views are errors. Range alignment rules:

| View | `offset` must be a multiple of | `size` must be a multiple of |
|---|---|---|
| raw (byte address) | 16 | 4 |
| structured | the stride | the stride |
| typed | the format size | the format size |
| CBV use | 256 | — (rounded up to 256 when bound) |

- **Tracking.** The tracker keys a view as its whole buffer: one key per buffer, as today. Two views of disjoint ranges written in one list therefore get a barrier between them. Per-range tracking is out of scope (§9).

### 5.2 Backends

| | Mapping |
|---|---|
| D3D12 | SRV and UAV descriptors with `FirstElement` and `NumElements` (structured: `StructureByteStride`; raw: `R32_TYPELESS` with `RAW`); CBVs with `BufferLocation = VA + offset` |
| Vulkan | `VkDescriptorBufferInfo { offset, range }` for storage and uniform buffers; a `VkBufferView` with the format and range for typed views |
| Metal | the buffer with an offset in the argument buffer (`gpuAddress + offset`), plus a length in compushady's buffer-size table for `GetDimensions`; typed views as `newTextureWithDescriptor:offset:bytesPerRow:` texture buffers |
| wgpu | `BufferBinding { offset, size }` |

## 6. Acceleration structures in heaps on Vulkan

- **Allowed type.** The heap's mutable descriptor type list (`MUTABLE_TYPES`, `vulkan/compute.rs:311`) gains `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` when two conditions hold:
  - `VK_EXT_mutable_descriptor_type` reports support for it, checked with `vkGetDescriptorSetLayoutSupport` on a test layout at device creation;
  - the device has `rayQuery`.
- **Capability.** `Capabilities::heap_acceleration_structures: bool` is true on:
  - D3D12 with ray tracing (TLAS SRVs in the heap are standard);
  - Metal with ray tracing (acceleration structures in argument buffers);
  - Vulkan when the check above passes.

  It is false on wgpu.
- **Using it.** `DescriptorHeap::add_srv(tlas.resource())` works where the capability is true and returns `Error::Unsupported` otherwise. Bindless slot arrays take a TLAS under the same capability, which replaces the `vulkan/compute.rs:642` error.
- **Shaders.** HLSL `RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[i];`. DXC's `-fvk-bind-resource-heap` already maps the heap to the mutable binding.

## 7. Front ends

- **Python:**
  - `CommandList.heap_accesses([(res, "read"), ...])`, `set_heap_accesses` and `clear_heap_accesses`;
  - `dynamic_cbv=` on pipeline constructors;
  - `CommandList.set_dynamic_offsets([...])`, plus `dynamic_offsets=` on one-shot calls;
  - `Buffer.view(offset=, size=, stride=, format=)`.
- **C:**
  - `compushady_command_list_heap_accesses`, `..._set_heap_accesses`, `..._clear_heap_accesses`;
  - `dynamic_cbv` in the pipeline description structs;
  - `compushady_command_list_set_dynamic_offsets`;
  - `compushady_buffer_view`.
- **JS:** mirrors Python.

## 8. Decisions for review

1. **Declaring accesses.** Accesses are declared per operation or per list, instead of being derived from heap contents. Deriving them would put every resource in the heap into every operation, which means more barriers than Sandtable's declarations. It would also be wrong for resources added to the heap after recording.
2. **Dynamic offsets cover CBVs only.** Storage-buffer dynamic offsets aren't added: Sandtable's 10 uses are all uniform buffers, and buffer views cover storage ranges.
3. **Buffer views are tracked as their whole buffer.** This is simpler, and correct.
4. **Bindless descriptor versioning is unchanged.** Heap slots are written immediately, and freed slots are reused only after their fence (today's rule). The heap stays the application's to manage. compushady doesn't snapshot heap contents per list.

## 9. Testing

1. **Declared accesses remove full barriers.**
   - A list of 50 heap-mode dispatches, each reading texture A and writing buffer B (declared with `set_heap_accesses`), records the barriers the tracker derives. `debug_barrier_count` shows no full barriers, and one UAV barrier on B between dispatches.
   - The same list without a declaration shows a full barrier per dispatch.
   - Results match in both cases.
2. **Declared write then read.** Dispatch 1 writes texture T through the heap (declared `Write`). Dispatch 2 samples T through the heap (declared `Read`). Dispatch 2 sees dispatch 1's values. On Vulkan with synchronization validation and D3D12 with GPU-based validation, no hazard is reported.
3. **Metal residency.** With a declaration, the encoder's `useResource` calls cover only the declared resources: a `#[doc(hidden)]` counter of resident resources per encoder.
4. **Dynamic offsets.**
   - One 4 KiB uniform buffer holds 16 records of 256 bytes. 16 draws with `set_dynamic_offsets(&[i * 256])` each output their record's color.
   - A compute pipeline with two dynamic CBVs reads both.
   - An unaligned offset, too many offsets, an offset past the end, and `dynamic_cbv > 8` are all errors.
   - One-shot calls use offset 0.
5. **Buffer views.**
   - A structured view at element 10, 20 elements long, reads the right elements, and `GetDimensions` reports 20.
   - A raw view at 64 bytes, a typed `R32G32B32A32_FLOAT` view, and a CBV view at 512 work.
   - Views go into a heap and are read through `ResourceDescriptorHeap`.
   - The alignment errors from the table in §5.1 are reported.
   - Two views of one buffer written in one list are ordered by a barrier.
6. **TLAS in the heap.** Where `heap_acceleration_structures` is true, a heap-mode compute shader traces a ray query through `ResourceDescriptorHeap[i]` and hits. Elsewhere, `add_srv(tlas)` is an `Error::Unsupported`.
7. **Front ends.** Python mirrors tests 1, 4 and 5. C and JS cover dynamic offsets and buffer views.

These run on Windows (D3D12, Vulkan), Linux (Vulkan) and Mac (Metal; MoltenVK lacks mutable descriptors, so heap tests skip there, as today).

## 10. Compatibility and scope

- **Compatibility:**
  - Pipelines without `dynamic_cbv`, and heap or bindless operations without declarations, behave exactly as in step 1.
  - Pipeline description structs gain `dynamic_cbv`. Their struct literals must add it, or use `..Default::default()` where the struct implements `Default`.
- **Out of scope:**
  - per-range buffer tracking;
  - storage-buffer dynamic offsets;
  - snapshotting heap contents per list;
  - `VK_EXT_descriptor_buffer`;
  - D3D12 enhanced barriers;
  - descriptor heaps on MoltenVK;
  - automatic declaration from shader reflection of heap indices, which are dynamic and can't be known.

## Errata (2026-12-04)

Built on branch `bindless-gaps`. The full list of differences, with code locations, is in the plan's "Errata against the spec" table (`docs/superpowers/plans/2026-12-04-bindless-gaps.md`, E1–E46, E-M1–E-M6, E-W1–E-W3, E-F1–E-F4). This is what a reader of this spec needs.

### Resolutions of the plan's questions

| | Question | Resolution |
|---|---|---|
| Q1 | How is the dynamic CBV window size known? (§4.1 says from reflection) | Given explicitly: `dynamic_cbv: &[u32]` on `ComputeDesc`, `RasterizerDesc` (vertex and mesh) and `RayTracerDesc`, the window size in bytes of CBV slots `0..len`. Each a non-zero multiple of 16, at most `max_constant_buffer_range`; at most 8 (`MAX_DYNAMIC_CBV`). The slots must be bound at creation to buffers of at least the window. |
| Q2 | Dynamic CBVs on heap and bindless pipelines | Allowed on bindless-slot pipelines, refused on `DescriptorHeap` pipelines with `Error::Unsupported("dynamic constant buffers on heap pipelines")`. |
| Q3 | Buffer view offset alignment | `Limits::min_buffer_view_offset_alignment` on top of the per-kind rules: D3D12 16; Vulkan max(16, `min{Storage,Uniform,Texel}BufferOffsetAlignment`) (64 on an RTX 3070, 16 on RADV); Metal 256; wgpu 256. |
| Q4 | Metal: TLAS in bindless, declared residency | `heap_acceleration_structures` was false on Metal; since 2026-12-10 it is true with ray tracing and tier 2 argument buffers (the TLAS's bindless table entry is its `gpuResourceID`, its BLASes made resident; SPIRV-Cross's `spvUnsafeArray` view of the heap's acceleration structures is rewritten to a `spvDescriptor` pointer). §3.2 is dropped: Metal has no `DescriptorHeap`, every bindless slot resource is known and stays resident; declarations on Metal only stop the fencing. |
| Q5 | C ABI | New size-prefixed functions: `compushady_device_create_compute2`, `_create_raytracer2`, `_create_rasterizer3`, `_create_mesh_rasterizer2`. The old functions are unchanged. |
| Q6 | Lifetime of offsets and declarations | Both apply to the operations recorded after the call. `heap_accesses` is consumed by the next heap or bindless operation; `set_heap_accesses` lasts until replaced or `clear_heap_accesses`. `set_dynamic_offsets` lasts until the next call; an operation on a pipeline with `n` dynamic CBVs needs exactly `n` offsets set (`Error::Value`), except in one-shot calls, which read offset 0. A draw in a render pass keeps the offsets set when it is recorded. |

### Where the build differs from this spec

| § | Spec says | Built |
|---|---|---|
| 3.1 | Without a declaration, a full barrier and *unknown* | Also: the D3D12 list splits into `ExecuteCommandLists` segments, and with async queues the list waits for every other queue. A declared operation does neither (no full barrier, no split, no unknown state). |
| 3.1 | Declarations of draws are per draw | A render pass's barriers all come before it: declarations made between draws of one pass take effect at the pass start. The pass is fenced only if one of its heap or bindless draws is undeclared. |
| 3.1 | `heap_accesses` applies to the next heap or bindless operation | As written; operations on other pipelines, copies and builds leave it in place. An empty list (`heap_accesses(&[])`) is a declaration: nothing beyond the slots. `set_heap_accesses(&[])` likewise, until cleared. |
| 3.1 | A TLAS `Read` is `AccelRead` | Also the BLASes of its last build, as for a TLAS in a slot. Any acceleration structure declared `Write` or `ReadWrite` is `Error::Value`. A texture view declares only its own subresources; a buffer view declares its whole buffer. |
| 3.1 | "In debug mode, Vulkan synchronization validation and D3D12 GPU-based validation report it" | They don't. Vulkan synchronization validation does not track accesses through partially bound or update-after-bind descriptors (every heap entry and bindless slot), and D3D12 GPU-based validation reported nothing for a dropped declaration in the tests. A missing declaration is a silent race; only results show it. |
| 3.2 | Metal residency limited to declared resources | Dropped (Q4). |
| 4.1 | `dynamic_cbv: u32`, size from reflection | `dynamic_cbv: &[u32]` with explicit sizes (Q1). Pipeline descs are `ComputeDesc`, `RasterizerDesc` (shared by vertex and mesh pipelines) and `RayTracerDesc`. |
| 4.1 | Offsets stay until the next call "or pipeline change"; no offsets set means 0 | Offsets stay until the next `set_dynamic_offsets`, whatever the pipeline. Outside one-shot calls a count mismatch is `Error::Value` (Q6). `set_dynamic_offsets` checks count (≤ 8) and alignment (256); each operation checks `offset + window` against the size of what is bound at the slot then (a view's own size). |
| 4.1 | Too many dynamic CBVs is `Error::Value` | Yes; a backend limit below 8 (Vulkan `maxDescriptorSetUniformBuffersDynamic`, wgpu `max_dynamic_uniform_buffers_per_pipeline_layout`) is `Error::Unsupported`. A device without the feature: `Capabilities::dynamic_constant_buffers` (true on all four backends). |
| 4.1 | One-shot calls gain a `dynamic_offsets` argument | Only Python's waiting `Compute.dispatch(..., dynamic_offsets=)`. Rust and C one-shot calls read offset 0; for others, record a list. |
| 4.2 | D3D12: root CBVs replace the table entries | Root CBVs, one per stage that reads the slot; the table keeps the descriptors so bindless indices don't move. The 64-DWORD root signature budget is checked for every pipeline (`Error::Unsupported`, was a `Backend` serialization error). |
| 4.2 | Vulkan: `UNIFORM_BUFFER_DYNAMIC` | In a descriptor set of their own, set 1, on every pipeline (an update-after-bind bindless set can't hold them); compushady moves the shader's set-0 bindings there. A bindless pipeline also keeps them in set 0 as plain uniform buffers for `ResourceDescriptorHeap`, read at offset 0, as on D3D12. |
| 4.2 | Metal: reserved buffer index per dynamic slot | The CBV keeps its index and is bound with `setBuffer:offset:atIndex:` at view offset + dynamic offset. |
| 4.2 | wgpu: `has_dynamic_offset` | Yes, group 0, one offset per dynamic slot a stage reads; a dynamic slot the shader doesn't read as a uniform buffer is `Error::Value`. |
| 5.1 | `Buffer::view(&self, desc) -> Result<Buffer>` | `Resource::buffer_view(&BufferViewDesc)` (`Buffer` is `Resource`); `view` stays texture-only. `BufferViewDesc { offset, size, stride, format: Option<Format> }`, `Default` = the whole buffer. |
| 5.1 | Alignment table | Kept, plus `min_buffer_view_offset_alignment` (Q3). The CBV rule (offset % 256, size ≤ `max_constant_buffer_range`) is checked where a view is bound as a CBV, not at creation. Each view is checked against the view limits with its own size, so a buffer too big to bind whole binds through smaller views. |
| 5.1 | Views can't be copied | Also refused (`Error::Value`): map, upload, readback, indirect arguments and counts, index buffers, BLAS inputs, the `write_tlas_transforms` source, the `resolve_timestamps` destination. |
| 5.2 | Metal `GetDimensions` uses the existing buffer-size table | There was none, and `GetDimensions` of slot buffers returned 0 on Metal (and aborted under the debug layer). The table now exists, at buffer index 28; a classic compute shader that reads buffer sizes takes at most 28 buffers, push constants included. `GetDimensions` of a buffer read through `ResourceDescriptorHeap` is `Error::Unsupported` on Metal (SPIRV-Cross's C API lacks the option). |
| 5.2 | Metal typed views: texture buffers | Yes, of the view's range. |
| 5.2 | wgpu | `BufferBinding { offset, size }`; typed views (emulated) need no change to the emulation. |
| 6 | Capability true on Metal with ray tracing | False on Metal (Q4) and wgpu. D3D12 with ray tracing. Vulkan per device, probed with `vkGetDescriptorSetLayoutSupport` (and `descriptorBindingAccelerationStructureUpdateAfterBind`): true on NVIDIA, false on RADV (Mesa 26), false on MoltenVK (no bindless). |
| 7 | C: fields in the pipeline structs | New size-prefixed structs and functions (Q5). `compushady_buffer_view(resource, desc, &view)` returns the view through an out argument. Capability getters `compushady_device_has_dynamic_constant_buffers`, `_has_heap_acceleration_structures`, `compushady_device_min_buffer_view_offset_alignment`. |
| 7 | JS mirrors Python | Without heap declarations (no bindless on WebGPU). |
| — | Recordings not covered | Declarations and offsets are part of the recorded list: every submission of a `RecordedList` repeats them. |
| — | (new) Metal heap compute shaders | Compute shaders reading `ResourceDescriptorHeap` on Metal now take the fixed per-class buffer and texture indices of graphics shaders (before, a CBV and a UAV of one slot number collided). MSL of such shaders translated before this change must be translated again. |
