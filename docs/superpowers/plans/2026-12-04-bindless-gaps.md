# Bindless gaps: heap access declarations, dynamic CBV offsets, buffer range views, TLAS in heaps — Implementation Plan

**Goal:** Implement the approved spec `C:\Users\rober\compushady\docs\superpowers\specs\2026-11-28-bindless-gaps-design.md` on the current code (main, HEAD 4623c0c). There are four features:
1. Declared heap/bindless accesses, so a declared operation is tracked like a slot operation instead of being fenced.
2. Dynamic constant-buffer offsets.
3. Buffer range views (`BufferViewDesc` / `Buffer::view`).
4. Acceleration structures in descriptor heaps and bindless slots on Vulkan, behind a new `heap_acceleration_structures` capability.

**Why:** Today every heap or bindless operation does `full_barrier()` before and `mark_unknown_after()` after (`tracker.rs` test `heap_operations_fence_both_sides`, 1602-1613). That has four costs:
- On D3D12 it splits the list into ExecuteCommandLists segments (`d3d12/command_list.rs:384-400`).
- With async queues it makes the list wait on every other queue (`tracker.rs:769`, `wait_all = list.leading_full || list.unknown`).
- Per-draw constants need a buffer per draw.
- Vulkan refuses TLAS in bindless pipelines (`vulkan/compute.rs:805-806`).

**Architecture:**
- **Core first.** Three pieces:
  - A declaration set attached to the next operation (one-shot) or kept on the list (sticky). It feeds the existing `touch`/`binding_uses` path, which turns off the fence for that operation.
  - A new `Op::SetDynamicOffsets` before each operation of a dynamic pipeline.
  - A buffer range view carried by a new `ResourceImpl` hook.
- **Then the backends**, in this order: D3D12, Vulkan, Metal, wgpu.
- **Then the front ends**, in this order: C, Python, JS.
- **Recordings.** Every new per-operation state is logged as a `LoggedOp` (`oplog.rs:204-236`), so `RecordedList` replay on Metal and wgpu, and D3D12's `native_copy`, reproduce it.

**Tech Stack:** Rust (crates/compushady); ash (Vulkan); windows-rs (D3D12); objc2-metal; wgpu; SPIRV-Cross/naga reflection; C ABI (crates/compushady-capi); Python ctypes (python/compushady); wasm-bindgen (crates/compushady-wasm, wgpu only).

**Spec:** `C:\Users\rober\compushady\docs\superpowers\specs\2026-11-28-bindless-gaps-design.md`. Read "Errata against the spec" below first; several of the spec's assumptions no longer hold.

**Depends on:** these are already on main:
- per-subresource tracker;
- async queues (spec 2026-12-02);
- reusable recorded lists;
- buffer-view limits (`view.rs`);
- the bindless layout fix (one mutable-type list per binding);
- Vulkan sync validation on debug devices;
- GPU TLAS transforms (plan 2026-12-03).

---

## Decisions (Q1–Q6)

Decided 2026-12-04: every question takes its recommended default, as written below.

**Q1. How is the dynamic CBV window size known?** (spec §4.1 says "from reflection")
- `Reflection`/`ShaderBinding` (`crates/compushady/src/shaders/reflect.rs:11-21`) hold name/class/slot only, with no cbuffer sizes.
- Precompiled blobs carry no reflection at all.
- **Recommended:** make it explicit. `ComputeDesc::dynamic_cbv: &[u32]` gives the window size in bytes for CBV slots `0..n` (≤ 8, each a multiple of 16 and ≤ `limits.max_constant_buffer_range`). The same field goes on `RasterizerDesc`, `MeshRasterizerDesc` and `RayTracerDesc`.
- **Alternative:** `dynamic_cbv: u32` plus the size taken from the bound buffer view (`Buffer::view` with `size`). This couples features 2 and 3 and makes the bind table the size authority. It is workable, but the size can then change per bind on Vulkan and wgpu, which bake the range into the descriptor.
- The plan is written for the explicit-sizes option.

**Q2. Dynamic CBVs on heap or bindless pipelines.**
- `check_heap_pipeline` (`heap.rs:249`) forbids slot bindings in heap pipelines.
- Vulkan forbids `UNIFORM_BUFFER_DYNAMIC` in a set layout created with `UPDATE_AFTER_BIND_POOL` (VUID-VkDescriptorSetLayoutCreateInfo-descriptorType-03001). The bindless set is one, see `vulkan/compute.rs:491-516`.
- **Recommended for v1:** allow dynamic CBVs on bindless-slot pipelines only when the dynamic CBVs live in the non-bindless (slot) set, which is the normal set 0. Refuse them on heap pipelines with `Error::Unsupported("dynamic constant buffers on heap pipelines")`.
- **Needs confirmation:** the spec's motivating case is "bindless + per-draw constants".

**Q3. Buffer-view offset alignment.** The spec's §5.1 table (raw 16, structured stride, typed format size, CBV 256) is not portable:
- Vulkan needs `minStorageBufferOffsetAlignment`, `minUniformBufferOffsetAlignment` and `minTexelBufferOffsetAlignment`. RADV reports 4/4/4. On NVIDIA they are 16/64/16. Other drivers can be up to 256.
- wgpu needs 256 for both storage and uniform offsets.
- **Recommended:** add `Limits::min_buffer_view_offset_alignment: u64` (per device: the max of the spec table and the device limit, with wgpu fixed at 256). Check `offset % max(kind_alignment, limit) == 0` in core.
- **Alternative:** a portable constant of 256 for every kind. It is simpler but stricter than the spec.

**Q4. Metal: TLAS in bindless and declared residency.** See errata E6 and E7.
- **Recommended:** report `heap_acceleration_structures = false` on Metal.
- Drop the spec's "declared-only residency" (§3.2). Metal has no DescriptorHeap. Bindless slot residency must stay complete, because every slot resource is known. Declarations on Metal therefore only refine the tracker (stop fencing). They never shrink `useResource`.
- Task 1 includes a spike. If it shows that `MTLAccelerationStructure` resource IDs work in the SPIRV-Cross argument buffer, that becomes a follow-up.

**Q5. C ABI.**
- `compushady_device_create_compute` (`compushady-capi/src/lib.rs:950`) and `compushady_device_create_raytracer` (`:1840`) take positional arguments.
- `CompushadyRasterizerDesc` (`:2065`) has no size or version field, so appending to it breaks the ABI.
- **Recommended:** new functions:
  - `compushady_device_create_compute2` with a new `CompushadyComputeDesc` struct whose first field is `size`;
  - `compushady_device_create_raytracer2`;
  - `compushady_device_create_rasterizer3` with `CompushadyRasterizerDesc2` (size-prefixed);
  - `compushady_device_create_mesh_rasterizer2`.
- These follow the existing `_2` precedent (texture2, sampler2, rasterizer2).

**Q6. Lifetime of offsets and declarations.**
- **Recommended:** both apply to the operations recorded after the call.
  - `heap_accesses` (one-shot) is consumed by the next operation.
  - `set_heap_accesses` (sticky) lasts until `clear_heap_accesses`, or until `finish()` and a new recording.
  - `set_dynamic_offsets` lasts until the next call. An operation whose pipeline has `dynamic_cbv.len() == n` and whose current offset count is not `n` is refused with `Error::InvalidArgument("dynamic offsets: expected N")`.
  - A non-dynamic pipeline ignores the offsets.
  - Inside a render pass the offsets are per draw: the value current at the draw is captured.

---

## Global Constraints

- Work in a worktree: `git worktree add ../compushady-bindless-gaps -b bindless-gaps`.
- Commit by path (`git commit -- <paths>`). Use short messages with no trailers.
- Never run `cargo fmt` (the repo is hand-formatted). Never push.
- Set `CARGO_TARGET_DIR` per machine, as in the reference plan, to avoid clobbering the main checkout.
- GPU tests always run with `--test-threads=1`.
- **Validation runs:**
  - Use `COMPUSHADY_TEST_DEBUG=1`.
  - On D3D12 also use `COMPUSHADY_SYNC_VALIDATION=1` (GBV).
  - Vulkan sync validation is on by default on debug devices (`tests/sync_validation.rs`); only `COMPUSHADY_SYNC_VALIDATION=0` turns it off. Never turn it off for these tasks.
  - Grep the output for `VUID`, `SYNC-HAZARD`, `D3D12 ERROR`, `CORRUPTION`. The count must be 0 after `tests/debug_common::clean()` filtering.
  - On Mac, use `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.
- **Baseline:** before Task 2, record pass/fail counts of `cargo test -p compushady --lib`, `--test heap`, `--test bindless`, `--test reusable`, `--test reusable_tlas` and `--test sync_validation` on each machine. Each task gates on "baseline + new tests, no regressions".
- **Machines:**
  - **W:** Windows 11, RTX 3070, D3D12 and Vulkan. Local, `C:\Users\rober\compushady`.
  - **L:** Linux RADV, `ssh roberto@192.168.173.111`, checkout under `/var/tmp/roberto-br/...`.
  - **M:** Mac M2 Pro Metal, `ssh roberta@192.168.173.5`.
  - **wgpu:** over dx12 and vulkan (on W) and metal (on M), with `--features wgpu` and `COMPUSHADY_BACKEND=wgpu` plus `WGPU_BACKEND=dx12|vulkan|metal`, exactly as in the TLAS-transforms plan.
- **Core tasks** (2-4) are verified with the fake backend (`crates/compushady/src/fake.rs`) and `cargo test --lib` on all three machines, plus a compile check of every backend (`cargo check --features wgpu` on W/L/M).

---

## File structure

| File | Change |
|---|---|
| `crates/compushady/src/types.rs` | `HeapAccess` enum; `Capabilities::heap_acceleration_structures` (struct 86-135); `Capabilities::dynamic_constant_buffers`; `Limits::min_buffer_view_offset_alignment` (169-207) |
| `crates/compushady/src/command_list.rs` | `heap_accesses` / `set_heap_accesses` / `clear_heap_accesses` / `set_dynamic_offsets`; `fenced = untracked && !declared` in `dispatch_with` 1103 and the other `*_with` 1125-1398; `pass_draw` 1221/1246; `flush_pass` 1551; doc of `barrier` 2089; fake tests from 2211 |
| `crates/compushady/src/oplog.rs` | `LoggedOp::{HeapAccesses, SetHeapAccesses, ClearHeapAccesses, SetDynamicOffsets}` (enum 204-236); `replay` 302 |
| `crates/compushady/src/backend/mod.rs` | `Op::SetDynamicOffsets` (Op enum 360-430); `PassCommand` equivalent; `CommandListImpl::declared_next` hook (506-621); `RenderPassImpl.untracked` semantics (461-467); `ResourceImpl::buffer_view` / `buffer_view_of` (825-897); `ComputeDescImpl.dynamic_cbv` (926-941) |
| `crates/compushady/src/view.rs` | `BufferViewDesc`; `check_buffer_range_view`; CBV rule in `check_bindable` (230) |
| `crates/compushady/src/lib.rs` | `Buffer::view` / `Resource::buffer_view`; `tracked_key` 108 (parent of a buffer view); `binding_lists` 1032-1053 (check CBVs); `ComputeDesc.dynamic_cbv` 990-1008; `create_compute` 434-480 |
| `crates/compushady/src/rasterizer.rs`, `raytracer.rs` | `dynamic_cbv` on the descs (RasterizerDesc 82, RayTracerDesc 42) |
| `crates/compushady/src/heap.rs` | `add` 129: TLAS needs the capability; dynamic-CBV refusal in `check_heap_pipeline` 249 |
| `crates/compushady/src/fake.rs` | log `dynamic_offsets`, `declared`; buffer views; `heap_acceleration_structures` |
| `crates/compushady/src/backend/d3d12/{compute,command_list,heap,resource,device}.rs` | root CBVs; no segment split for declared ops; FirstElement/NumElements views; capability |
| `crates/compushady/src/backend/vulkan/{compute,heap,resource,mod}.rs` | per-device `mutable_types()`; AS in heap and bindless; `UNIFORM_BUFFER_DYNAMIC`; buffer views with offset and range |
| `crates/compushady/src/backend/metal/{compute,rasterizer,resource,bindless,command_list}.rs` | buffer offsets; dynamic offsets; declared ops not "untracked" |
| `crates/compushady/src/backend/wgpu/mod.rs` | `has_dynamic_offset`; `set_bind_group` offsets; `BufferBinding{offset,size}` |
| `crates/compushady/tests/heap_accesses.rs` (new) | GPU tests 1-3 of spec §9 |
| `crates/compushady/tests/dynamic_offsets.rs` (new) | GPU tests 4-5 |
| `crates/compushady/tests/buffer_views.rs` (new) | GPU test 6 |
| `crates/compushady/tests/heap_tlas.rs` (new) | GPU test 7 |
| `crates/compushady-capi/src/lib.rs`, `include/compushady.h` | C functions |
| `python/compushady/__init__.py`, `_native.py`, `test/test_heap_accesses.py`, `test/test_dynamic_offsets.py`, `test/test_buffer_views.py` | Python |
| `crates/compushady-wasm/src/lib.rs`, `js/test/tests.js` | JS |
| `docs/superpowers/specs/2026-11-28-bindless-gaps-design.md` | errata appendix (Task 13) |

---

## Task 1: Baseline and spikes (no product code)

- [x] **1.1** Create the worktree. Record the baseline counts listed in Global Constraints on W (D3D12, Vulkan, wgpu-dx12, wgpu-vulkan), L (Vulkan) and M (Metal, wgpu-metal).
- [x] **1.2 Vulkan spike** (W and L), as a throwaway test in the worktree, not committed:
  - Call `vkGetDescriptorSetLayoutSupport` on a mutable binding whose list is `MUTABLE_TYPES + ACCELERATION_STRUCTURE_KHR`, with `UPDATE_AFTER_BIND_POOL`.
  - Print `descriptorBindingAccelerationStructureUpdateAfterBind`.
  - Print the min{Storage,Uniform,Texel}BufferOffsetAlignment values.
  - Expected: NVIDIA supports it. RADV supports AS in mutable lists from Mesa 23.x. Record the answer in the task log.
- [x] **1.3 Metal spike** (M):
  - Compile an HLSL compute shader that calls `RWByteAddressBuffer::GetDimensions` and `StructuredBuffer::GetDimensions` through SPIRV-Cross with the current options (`shaders/spirv_cross_compile.rs:131-138`), and inspect the MSL.
  - Confirm whether it reads a `spvBufferSizeConstants` buffer, which needs `buffer_size_buffer_index` to be set. If it does, Task 9 must set up a buffer-size buffer. The spec says one exists; it does not (erratum E9).
  - Also try an argument buffer entry of type `MTLResourceID` for an acceleration structure (Q4).
- [x] **1.4 D3D12 spike** (W): print the root signature DWORD count of the largest pipeline in `tests/bindless.rs` and `tests/heap.rs`. Each root CBV costs 2 DWORDs, so this confirms there is room for 8 (16 DWORDs) under 64.
- **Gate:** the answers are recorded. If 1.2 fails on RADV, Task 8 makes `heap_acceleration_structures` per-device (it is per-device anyway).

### Task 1 findings (2026-12-04, worktree at ccab654)

**Baseline** (`cargo test -p compushady --no-fail-fast -- --test-threads=1`, passed/failed/ignored; every run had 0 failures):

| Machine / backend | All targets | `--lib` | `heap` | `bindless` | `reusable` | `reusable_tlas` | `sync_validation` |
|---|---|---|---|---|---|---|---|
| W D3D12 | 641/0/7 | 318/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| W Vulkan (RTX 3070, 610.88) | 641/0/7 | 318/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| W wgpu, `WGPU_BACKEND=dx12` | 641/0/7 | 318/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| W wgpu, `WGPU_BACKEND=vulkan` | 641/0/7 | 318/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| L Vulkan (RADV, Mesa 26.0.8) | 631/0/7 | 308/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| L wgpu | 631/0/7 | 308/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| M Metal | 637/0/7 | 314/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |
| M wgpu | 637/0/7 | 314/0/0 | 6/0/0 | 3/0/0 | 18/0/0 | 9/0/0 | 2/0/0 |

`cargo check -p compushady --features wgpu` passes on L and M. The `--lib` count differs per OS (platform-only unit tests).

**1.2 Vulkan** (throwaway ash test: a one-binding mutable layout, PARTIALLY_BOUND (+ UPDATE_AFTER_BIND), counts 4096 and 500000):

| | NVIDIA RTX 3070 (W, 610.88) | RADV RX 6650 XT (L, Mesa 26.0.8) |
|---|---|---|
| `descriptorBindingAccelerationStructureUpdateAfterBind` | 1 | 1 |
| `vkGetDescriptorSetLayoutSupport`, 6 base types + UAB | supported | supported |
| ... + `ACCELERATION_STRUCTURE_KHR`, UAB pool | **supported** | **not supported** |
| ... + `ACCELERATION_STRUCTURE_KHR`, no UAB | supported | **not supported** |
| min Storage / Uniform / Texel BufferOffsetAlignment | 16 / 64 / 16 | 4 / 4 / 4 |
| `maxDescriptorSetUniformBuffersDynamic` | 15 | 16 |

- RADV refuses acceleration structures in a mutable type list even though it has the UAB feature. So `heap_acceleration_structures` is **false on RADV** (Mesa 26): the gate's fallback applies, and Task 8 must decide per device through `vkGetDescriptorSetLayoutSupport`. `heap_tlas.rs` skips on L, and `heap_tlas_capability_matches_backend` expects false there.
- `min_buffer_view_offset_alignment` (Q3) would be max(16, 64, 16, 16) = 64 on NVIDIA and 16 on RADV.

**1.3 Metal** (M; HLSL -> SPIR-V -> MSL with the current options, then pipelines created at run time; the Mac has no offline Metal toolchain, `xcrun metal` is missing):
- **Slot buffers:** `GetDimensions` on `RWByteAddressBuffer` and `StructuredBuffer` reads `spvBufferSizeConstants` at `[[buffer(25)]]`, SPIRV-Cross's default `buffer_size_buffer_index`. compushady binds nothing there. **This is a bug on main today:** Metal returns `[0, 0, 16]` where Vulkan (MoltenVK) and wgpu return `[256, 20, 16]`, and with `MTL_DEBUG_LAYER=1` the validation layer aborts with "missing Buffer binding at index 25 for spvBufferSizeConstants[0]". Task 9 must set `buffer_size_buffer_index` explicitly and bind a size buffer for every slot buffer, and for every view (erratum E9 confirmed).
- **Heap buffers:** `GetDimensions` on a buffer from `ResourceDescriptorHeap` fails in SPIRV-Cross with "OpArrayLength requires rich descriptor format". That needs the MSL option `runtime_array_rich_descriptor`, which spirv-cross-sys 0.7.4's C API does not expose (it is in `spirv_msl.hpp` only). Unless Task 9 patches the C API, `get_dimensions_reports_view_size` through the heap is Metal-skip.
- **TLAS through the heap:** SPIRV-Cross declares the heap as `raytracing::acceleration_structure<instancing>` in the argument buffer, but it uses `spvDescriptorArray<...>` without emitting the helper template. Pipeline creation fails with "no template named 'spvDescriptorArray'", so the `MTLResourceID` entry was never reached. Q4 stands: `heap_acceleration_structures = false` on Metal.

**1.4 D3D12** (root signature DWORDs printed from `build` over `tests/heap.rs`, `bindless.rs`, `reusable.rs`, `command_list.rs`):
- The largest is 8 DWORDs (32 bytes of push constants, no tables).
- Bindless pipelines use 2 (two tables), and heap pipelines 3 (12 bytes of push constants).
- So 8 root CBVs (16 DWORDs) fit easily in what the tests use.
- **Note for Task 5's budget check:** push constants can be up to 128 bytes, which is 32 DWORDs per root-constant parameter. `push_constants()` emits one parameter per stage visibility when the stages' push registers differ (VS + PS: 64 DWORDs). The check must count the real parameters, not assume one.

---

## Task 2: Core API for heap access declarations (fake backend)

**Files:**
- `types.rs`, `command_list.rs`, `oplog.rs`, `backend/mod.rs`, `fake.rs`.
- `types.rs`: `pub enum HeapAccess { Read, Write, ReadWrite }`, and `pub struct HeapUse<'a> { pub resource: &'a Resource, pub access: HeapAccess }`, or a tuple slice `&[(&Resource, HeapAccess)]` to match existing style.

**Changes:**
- [x] **2.1 `CommandList` state.** Add `declared_once: Vec<(Resource, HeapAccess)>` and `declared_sticky: Vec<(Resource, HeapAccess)>`, holding clones so the list keeps the resources alive. The existing `hold` (command_list.rs:875) keeps them alive until completion.
- [x] **2.2 Public methods:**
  - `heap_accesses(&mut self, uses: &[(&Resource, HeapAccess)]) -> Result<()>` (one-shot).
  - `set_heap_accesses(..)` replaces the sticky set.
  - `clear_heap_accesses()`.
  - Each logs a `LoggedOp` (2.6) and validates its input:
    - Refuse a resource from another device.
    - Refuse a TLAS with `Write`/`ReadWrite`, using `InvalidArgument`.
    - Refuse calls inside an open render pass, matching how other state calls inside passes are handled. See `pass_draw` 1221 for the pass state. Per-draw declarations are allowed through `heap_accesses` only between draws, which is the same rule.
- [x] **2.3 Mapping to tracker accesses** (spec §3.1), in a new `fn declared_uses(&self, uses: &mut Uses)` called from each `*_with` before `run`:
  - `Read` → `ShaderRead`. A TLAS becomes `AccelRead`, through the same path as `binding_uses` (command_list.rs:767): `note_read` + `blas_uses`.
  - `Write` / `ReadWrite` → `Storage`.
  - A texture view declares only its own subresources: go through `touch` (744), which already handles `view_of`.
  - Merge into the operation's existing uses with `add_use` (498), so a resource that is both a slot binding and declared gets the merged access.
- [x] **2.4 Fence decision.**
  - In `dispatch_with` (1103) and every other `*_with` (1125-1398, including dispatch_indirect, trace_rays and the copy-free ops that take a pipeline), change `self.run(&uses, c.untracked(), op)` to `self.run(&uses, c.untracked() && !declared, op)`.
  - `declared` is true when `declared_once` or `declared_sticky` is non-empty for that operation.
  - Then clear `declared_once`.
  - An explicit empty declaration `heap_accesses(&[])` is meaningful: it says the operation touches nothing beyond its slots. Represent it as `Option<Vec<..>>`, not as an empty Vec.
  - **Render passes:** in `pass_draw` (1246), change `pass.untracked |= r.pipe.untracked()` to `pass.untracked |= r.pipe.untracked() && !declared`. Merge the declared uses into the pass uses that `flush_pass` (1551) barriers before the pass begins. Declarations made between draws of one pass are therefore hoisted to the pass start (document this).
- [x] **2.5 Backend hook.** Add `CommandListImpl::set_declared(&mut self, declared: bool)` with a default no-op. Call it right before the backend op inside `run`/`run_with` (907/922). D3D12 (Task 5) uses it to skip `start_segment`. `RenderPassImpl.untracked` (`backend/mod.rs:461-467`) is now already false for fully declared passes, because 2.4 changes the source value.
- [x] **2.6 Recordings.**
  - Add `LoggedOp::HeapAccesses(Option<Vec<(Resource, HeapAccess)>>)`, `SetHeapAccesses(Vec<..>)` and `ClearHeapAccesses` to `oplog.rs:204-236`.
  - In `replay` (302), call the public methods.
  - `finish()` (2135) must reset the sticky and one-shot sets after logging, so a recorded list starts clean at each submission.
- [x] **2.7 Async queues.** No new code. When every pipeline operation of a list is declared, `list.unknown` and `leading_full` stay false, so `fixups_on` (tracker.rs:764) no longer sets `wait_all`. `DescriptorHeap::track` (`heap.rs:243`, called from `submit_parts` 387-389) still records the heap fence per queue, and that is unchanged.
- [x] **2.8 Docs.** Update the header doc of command_list.rs (58-64) and the doc of `barrier` (2089, "heap and bindless pipelines are already fenced automatically") to say: "unless the operation has a declaration (heap_accesses), in which case undeclared heap resources are the caller's responsibility".

**Tests** (fake backend, `command_list.rs` test module from 2211, using the `bindless_compute` helper at 2227):
- `declared_bindless_dispatch_is_not_fenced`: two declared bindless dispatches, A writes a buffer and B reads it.
  - Asserts `log.full_barriers == 0`.
  - Asserts one barrier Storage→ShaderRead on that buffer between them.
  - Asserts the list's `unknown == false` after `finish`.
- `undeclared_bindless_dispatch_still_fences`: the existing behaviour. Asserts `full_barriers == 1` before and the unknown state after. This is a regression guard; keep `tracker.rs` `heap_operations_fence_both_sides` (1602) unchanged.
- `empty_declaration_is_not_fenced`: `heap_accesses(&[])` then a dispatch → 0 full barriers.
- `one_shot_declaration_applies_once`: two dispatches after one `heap_accesses` → the second is fenced.
- `sticky_declaration_applies_until_cleared`: three dispatches with set/clear around the third → only the third is fenced.
- `declared_texture_view_tracks_only_its_mips`: declare `mip_view(2..3)` as Write → the barrier names only that subresource (`Sub::Sub`), and other mips keep their state.
- `declared_tlas_reads_blases`: declare a TLAS as Read → uses contain the TLAS `AccelRead` plus its BLASes (same as a slot TLAS).
- `declared_tlas_write_is_refused`.
- `declared_draws_do_not_fence_pass`: a bindless rasterizer pass with declarations on every draw → `RenderPassImpl.untracked == false`. The fake already records `untracked`, see the Log fields.
- `declared_list_does_not_wait_all_queues`: Compute-queue list, declared dispatch → the submission waits only on queues with conflicting records (use the existing async-queue fake tests as a template).
- `recorded_declarations_replay`: `finish()` a list with sticky + one-shot declarations, submit it twice → each submission logs the same barriers and 0 full barriers. Also assert `second_copy` is unaffected.

**Verified on:** `cargo test -p compushady --lib` on W, L and M; `cargo check --features wgpu` on all three.

---

## Task 3: Core API for dynamic constant-buffer offsets (fake backend)

**Files:** `lib.rs` (ComputeDesc 990-1008, `create_compute` 434-480), `rasterizer.rs` (RasterizerDesc 82 derives Default), `raytracer.rs` (RayTracerDesc 42, manual Default; add the field there), the mesh rasterizer desc, `backend/mod.rs` (`ComputeDescImpl` 926-941, Op 360-430), `command_list.rs`, `oplog.rs`, `fake.rs`, `types.rs`.

**Changes:**
- [x] **3.1 Descriptors.**
  - Add `pub dynamic_cbv: &'a [u32]` to the four descs (Q1), defaulting to empty.
  - Validate:
    - length ≤ 8;
    - each size is non-zero, `% 16 == 0` and ≤ `limits().max_constant_buffer_range`;
    - the shader must reflect CBV slots `0..len`. Use `Reflection`, and skip the check for blobs without reflection, as done elsewhere.
  - Refuse on heap pipelines (Q2), in `check_heap_pipeline` (heap.rs:249).
  - Refuse when `!capabilities().dynamic_constant_buffers` (new capability, true on all four backends once they are done; the fake reports true).
  - Pass the sizes to `ComputeDescImpl`.
- [x] **3.2 Binding check.** Dynamic CBV slots must bind a buffer (or a buffer view) whose size ≥ window. The window at the largest offset is checked at `set_dynamic_offsets` time against the bound buffer: `offset + window <= bound.size()`. `binding_lists` (lib.rs:1032-1053) gains a CBV check (see Task 4.4).
- [x] **3.3 `CommandList::set_dynamic_offsets(&mut self, offsets: &[u32]) -> Result<()>`.**
  - Each offset must be a multiple of 256 (spec §4.2; that is also the D3D12 CBV, Vulkan worst-case and wgpu requirement).
  - Store it in `self.dynamic_offsets: SmallVec<[u32; 8]>`.
  - Log `LoggedOp::SetDynamicOffsets(Vec<u32>)`.
- [x] **3.4 Emission.** Before each operation of a pipeline whose `dynamic_cbv.len() == n > 0`:
  - check `self.dynamic_offsets.len() == n` (Q6), else `InvalidArgument`;
  - bounds-check each offset against the pipeline's bound CBV size (the bindings are on the pipeline);
  - emit `Op::SetDynamicOffsets(&offsets)` right before the op through the same `run` call. The cleanest way is to add an `offsets: &[u32]` field to `Op::Dispatch`, `DispatchIndirect`, `TraceRays` and the draw `PassCommand`s rather than a separate op, so backends cannot see stale offsets.
  - **Recommended:** add the field. It is one edit in the Op enum (360-430) and the PassCommand enum, and every backend match must take it (compile errors guide the work).
- [x] **3.5 Tracker.** The CBV is already a slot binding (`Constant` access, via `binding_uses` 767), so offsets need no tracker change. The whole buffer is tracked, which is correct and conservative.

**Tests** (fake):
- `dynamic_offsets_reach_backend`: three dispatches with offsets 0/256/512 → the fake log records those offsets per op. Add `dynamic_offsets: Vec<Vec<u32>>` to the fake Log.
- `dynamic_offsets_must_be_aligned`: 100 → `InvalidArgument`.
- `dynamic_offsets_count_mismatch`: pipeline with 2, offsets of length 1 → error at dispatch.
- `dynamic_offsets_out_of_range`: offset + window > buffer size → error.
- `dynamic_cbv_refused_on_heap_pipeline`.
- `dynamic_cbv_window_validation`: sizes 0, 8 and > max → errors.
- `dynamic_offsets_per_draw_in_pass`: three draws in one pass with different offsets → three recorded values.
- `recorded_dynamic_offsets_replay`: finish, submit twice → the same offsets each time.

**Verified on:** `--lib` on W/L/M; `cargo check --features wgpu` (each backend gets `todo`-free, ignore-the-field code in this task, with `capabilities().dynamic_constant_buffers = false` until its own task).

---

## Task 4: Core buffer range views (fake backend)

**Files:** `view.rs`, `lib.rs`, `backend/mod.rs`, `command_list.rs`, `copy.rs`, `rasterizer.rs`, `fake.rs`, `types.rs`.

**Changes:**
- [x] **4.1 API.**
  - `pub struct BufferViewDesc { pub offset: u64, pub size: u64, pub stride: u32, pub format: Format }`, with Default and `size: 0` = to the end.
  - `Resource::buffer_view(&self, desc: &BufferViewDesc) -> Result<Resource>`, and the spec's `Buffer::view` name if `Buffer` is a distinct type. Check `lib.rs:874` `view`: the texture `view` stays texture-only and buffers get the new method; refuse a buffer in `view` with a message that points to `buffer_view`.
- [x] **4.2 Validation (`view.rs`).** New `check_buffer_range_view(limits, parent, desc)`:
  - Refuse an acceleration structure, a view of a view, or offset+size > parent size.
  - Kind alignment (Q3): raw → offset % 16 (D3D12 raw) and size % 4; structured → offset % stride and size % stride; typed → offset % format size.
  - Device alignment: `% limits.min_buffer_view_offset_alignment`.
  - Then call the existing `check_buffer_view_with(...)` (203) for each kind in `buffer_view_kinds` (179), **with the view's size**, so each view is checked against its own size, as the spec requires.
  - CBV: offset % 256 and size ≤ `max_constant_buffer_range`.
  - A buffer whose whole size exceeds the structured/typed limits becomes bindable through a smaller view. This is the point of the feature; state it in the doc.
- [x] **4.3 `ResourceImpl`.**
  - Add `fn buffer_view(&self, offset: u64, size: u64, stride: u32, format: Format) -> Result<Self>` (default Unsupported) and `fn buffer_view_of(&self) -> Option<(&Self, u64, u64)>`.
  - `is_view()` (859) returns true for buffer views.
  - `info()` returns the view's own BufferDesc (size, stride, format), so `check_bindable` (230) automatically checks the view's own size.
- [x] **4.4 Core call sites that assume a view is a texture view** (from the exploration). Each must handle buffer views:
  - `lib.rs:108` `tracked_key`: the parent key with `Sub::Whole`. Buffer views are tracked as the whole parent buffer; ranges are not tracked separately (keep it conservative and say so in docs).
  - `command_list.rs:745` `touch`; `:1402`; `:1415`; `:1798`; `:2095` (barrier); `:2187`.
  - `lib.rs:803` / `:876` / `:905`; `check_copy` (799) keeps refusing views.
  - `rasterizer.rs:315`.
  - `command_list.rs:1057`, which refuses `is_view()` buffers. Keep refusing for that operation, or allow it with the offset; refuse in v1.
  - `binding_lists` (lib.rs:1048-1053): add `check_bindable` for CBVs (`BufferViewKind::Constant`, a new variant or a separate check) for both views and whole buffers. Whole-buffer CBVs larger than `max_constant_buffer_range` are refused today on no path, so this is a behaviour tightening. Make it a refusal only for views, and keep whole buffers as before to avoid breaking callers (flag in the commit message).
  - `heap.rs:129` `add`: accept buffer views (check_bindable already runs).
  - `map`/`upload`/`readback` of a view: refuse.
- [x] **4.5 Fake.** `FakeResource` stores `(parent_id, offset, size)` and logs the offset in the bind record.

**Tests** (fake + `view.rs` unit tests):
- `buffer_view_checked_with_own_size`: a 2^31 + 16 byte buffer is unbindable as structured, but its 1 MB view is bindable.
- `buffer_view_alignment`: raw offset 8 → error; structured offset not a multiple of the stride → error; typed R32G32B32A32 offset 8 → error; CBV offset 128 → error.
- `buffer_view_out_of_range`.
- `buffer_view_of_view_refused`, `buffer_view_of_accel_refused`, `texture_view_api_refuses_buffer`.
- `buffer_view_tracks_parent`: a dispatch writing view A, then a read of the parent → one barrier on the parent.
- `buffer_view_keeps_parent_alive`: drop the parent, keep the view, submit → OK.
- `buffer_view_copy_refused`.

**Verified on:** `--lib` on W/L/M; `cargo check --features wgpu`.

---

## Task 5: D3D12

**Files:** `backend/d3d12/compute.rs`, `command_list.rs`, `heap.rs`, `resource.rs`, the device capabilities, and the D3D12 rasterizer and raytracer pipeline builders that share `build` (963-1181).

- [x] **5.1 Declarations.** Implement `set_declared`. In `begin_op` (command_list.rs:384-391), skip `start_segment` (395) when the op is declared, even if `reaches_untracked(&v)` (compute.rs:1314) is true. Do the same in `begin_render` (410-423) through `RenderPassImpl.untracked` (already false after Task 2). The `native_copy` second list replays through the log, so recordings pick this up for free.
  - **Implicit promotion:** decaying buffer and simultaneous-access textures promote from COMMON. Declared resources get explicit barriers from the core, so they are no longer in the "unknown" set. Verify that `prefix` (512) does not rely on `unknown` to emit COMMON transitions for them. If it does, gate that on `declared == false`.
- [x] **5.2 Dynamic CBVs.**
  - In `build`, replace the CBV table entries for slots `0..n` with root CBV parameters (`D3D12_ROOT_PARAMETER_TYPE_CBV`, 2 DWORDs each).
  - Recompute the DWORD budget: tables 1 each, root constants N, root CBVs 2 each. Refuse with `Unsupported("root signature too large")` when it is over 64.
  - In `record_into` (1330-1442), call `SetComputeRootConstantBufferView` / `SetGraphicsRootConstantBufferView(param, GetGPUVirtualAddress + view_offset + dynamic_offset)` per op.
  - The window size isn't needed on D3D12 because root CBVs have no size; the shader reads within the window.
- [x] **5.3 Buffer views.**
  - `create_view` (1485): `FirstElement = offset / element_size` (raw: /4, structured: /stride, typed: /format size) and `NumElements = size / element_size`.
  - CBV: `BufferLocation = VA + offset`, `SizeInBytes = align256(size)`.
  - `buffer_view()` (1573): call `check_buffer_view_with(MAX_VIEW_BYTES, MAX_TEXELS, view_size, kind)` with the view size.
- [x] **5.4 Capability.** `heap_acceleration_structures = raytracing` (`d3d12/heap.rs` `write` 68-91 already handles accel). `dynamic_constant_buffers = true`.

**Tests** (new GPU files, using `debug_common::devices()`; each test skips unsupported backends via the capabilities):
- `tests/heap_accesses.rs`:
  - `declared_heap_write_then_read`: heap pipeline writes buffer X at `heap[3]` (declared Write); a slot pipeline reads X; check the result. Covers spec test 1.
  - `declared_bindless_ping_pong_64`: 64 alternating dispatches over two buffers with declarations, checking the final values. On D3D12 assert that one ExecuteCommandLists segment is used. Expose a `#[doc(hidden)] fn segment_count()` debug accessor on the list, or count through the existing test hooks in the d3d12 test module.
  - `declared_on_compute_queue`: a Compute-queue declared list and a Main-queue list writing an unrelated buffer → results are correct, no validation errors.
  - `declared_recorded_list`: `finish()` + `submit_recorded` 3 times.
  - `undeclared_still_correct`: the old path.
- `tests/dynamic_offsets.rs`:
  - `dynamic_offsets_compute`: one 4 KB CBV buffer with 16 different constants at 256-byte steps, 16 dispatches writing `cb.value` to `out[i]`. Covers spec test 4.
  - `dynamic_offsets_per_draw`: 4 draws in one pass, each with its own colour from the CBV window; read back 4 quads. Covers spec test 5.
  - `dynamic_offsets_bindless`: bindless slots + dynamic CBV in set 0 (Q2).
  - `dynamic_offsets_recorded`.
- `tests/buffer_views.rs`:
  - `raw_view_offset`, `structured_view_offset`, `typed_view_offset`: write through a view into the middle of a buffer and read back the whole buffer; assert the bytes outside the view are untouched.
  - `cbv_view`.
  - `get_dimensions_reports_view_size`: the shader writes `GetDimensions` of each kind, expected = the view's size. Covers spec test 6.
  - `view_in_heap`.
  - `view_in_bindless_slot`.
- `tests/heap_tlas.rs`:
  - `tlas_in_heap_ray_query`: a TLAS in heap slot 0 with a ray query, declared Read. Covers spec test 7.
  - `tlas_in_bindless_slot`.
  - `tlas_in_heap_after_gpu_rebuild`: build the TLAS on the GPU in the same list, then trace through the heap with a declaration → no hazard. Uses `build_tlas_from`, C 3203.
- Every test runs once more with `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1` and asserts that `clean()` returns no messages.

**Verified on:** W D3D12, debug and release. Also run `--test heap --test bindless --test reusable --test reusable_tlas` on W D3D12 against the baseline.

---

## Task 6: Vulkan dynamic offsets and buffer views

**Files:** `backend/vulkan/compute.rs`, `resource.rs`, `mod.rs`.

- [x] **6.1 Dynamic CBVs.**
  - In `build` (layout 829-915), dynamic slots in the slot set use `UNIFORM_BUFFER_DYNAMIC`.
  - Pools (917-936; `SetPool::create_pool` 304-313) count `UNIFORM_BUFFER_DYNAMIC`.
  - `descriptor_type` (262) needs a dynamic flag.
  - `write_descriptor` (1051) writes `range = window size`. Offset 0 is at 1074; it becomes the view offset, see 6.2.
  - `bind_into` (1103) passes `pDynamicOffsets`. It skips `cmd_bind_descriptor_sets` when (layout, set) is unchanged, so the cache key must include the offsets, or rebind the set whenever the offsets differ.
  - Check `maxDescriptorSetUniformBuffersDynamic` (≥ 8 everywhere in practice) and refuse above it.
- [x] **6.2 Buffer views.**
  - `ResourceImpl::buffer_view` creates a `VulkanResource` with `Kind::Buffer{ buffer: parent's, view }` plus `offset` and `size` fields (121).
  - For typed views, a new `VkBufferView` with `offset` and `range` (the whole-buffer one is made at 262).
  - `descriptor_range` (179) returns `(offset, size)`.
  - `write_descriptor` and `vulkan/heap.rs` `write` (offset 0 at 142) use it.
  - Fill `Limits::min_buffer_view_offset_alignment` = max(minStorage, minUniform, minTexel, 16) from the properties read in `mod.rs` (942-1050).
- [x] **6.3 Declarations.** Nothing backend-specific. Vulkan barriers come from the core. Verify with sync validation that undeclared resources still get the full barrier.

**Tests:** the Task 5 files, which are already written backend-neutral. Add `vulkan_dynamic_offsets_rebind_cache`: two dispatches with the same pipeline and set but different offsets → different results. This guards the `bind_into` cache.

**Verified on:** W Vulkan (NVIDIA) and L RADV. Debug runs with sync validation on (the default); `clean()` must be empty.

---

## Task 7: Vulkan heap_accesses validation pass

There is no product change unless issues appear.

- [x] Run `tests/heap_accesses.rs` on W Vulkan and L RADV with debug and sync validation.
- [x] Declared operations now get precise barriers instead of `full_barrier`, so any missing access in the mapping (e.g. `AccelRead` stage masks for ray query in compute) shows up as SYNC-HAZARD here. Fix it in the core mapping (Task 2.3) or in the Vulkan access-to-stage table.
- [x] Add `sync_validation.rs` case `declared_heap_ops_have_no_hazards`: the ping-pong test under the sync validation harness, asserting zero `SYNC-HAZARD`.

**Verified on:** W Vulkan, L RADV.

---

## Task 8: Vulkan acceleration structures in heaps and bindless slots

**Files:** `backend/vulkan/compute.rs`, `heap.rs`, `mod.rs`.

- [x] **8.1** Replace the `MUTABLE_TYPES` const (compute.rs:468-475) with `Logical::mutable_types(&self) -> &[vk::DescriptorType]`.
  - The function returns the 6 base types, plus `ACCELERATION_STRUCTURE_KHR` when all of these hold:
    - raytracing (ray query) is enabled (mod.rs:1026-1033);
    - `descriptorBindingAccelerationStructureUpdateAfterBind` is supported (probe it in 942-1050 next to `bindless = mutable && indexing` at 995, and enable it in the device create chain);
    - `vkGetDescriptorSetLayoutSupport` accepts the list.
  - Update every user: `vulkan/heap.rs:58,72`; `compute.rs:306,510`; the test at 1497 (`bindless_layout_has_one_list_and_flags_per_binding`, 1485).
- [x] **8.2** Remove the refusal at compute.rs:805-806 when the AS type is supported. Put bindless TLAS through `write_accel` (1031, currently non-bindless only) with `WriteDescriptorSetAccelerationStructureKHR` into the mutable binding at the slot index.
- [x] **8.3** In `vulkan/heap.rs` `write` (123), accept the acceleration structure at 127-130 when supported; otherwise keep the error.
- [x] **8.4** Set the capability `heap_acceleration_structures = logical.mutable_types().contains(&ACCELERATION_STRUCTURE_KHR)`. In `heap.rs:129` `add`, refuse a TLAS when the capability is false.
- [x] **8.5 Pool sizes:** the mutable pool size counts are unchanged (mutable descriptors), but the pool's `MutableDescriptorTypeCreateInfoEXT` list must match the layout list exactly. Use the same function for both.

**Tests:**
- `tests/heap_tlas.rs` (Task 5) now runs on Vulkan.
- Update the unit test at 1485 so the AS type is included only when supported.
- `heap_tlas_capability_matches_backend`: assert that the capability is true on W Vulkan and D3D12. On RADV, check against the answer from spike 1.2.

**Verified on:** W Vulkan, L RADV (debug + sync validation).

**Tasks 6-8 results** (2026-12-04; `cargo test -p compushady --no-fail-fast -- --test-threads=1`, passed/failed/ignored):
- W Vulkan (RTX 3070): 698/0/7 before, 700/0/7 after (`declared_heap_ops_have_no_hazards`, `descriptor_set_patch_moves_one_binding`); with `COMPUSHADY_TEST_DEBUG=1` (sync validation, layer 1.4.363) 700/0/7, no VUID or SYNC-HAZARD. Every test of `heap_accesses`, `dynamic_offsets`, `buffer_views` and `heap_tlas` runs (`heap_acceleration_structures` true).
- W D3D12: 700/0/7.
- L Vulkan (RADV, Mesa 26.0.8): 686/0/7 before, 688/0/7 after; debug (layer 1.4.341) on `heap_accesses dynamic_offsets buffer_views heap_tlas sync_validation heap bindless reusable reusable_tlas`: 63/0/0, clean. `heap_acceleration_structures` is false there: the three TLAS tests skip, `add_srv(tlas)` is `Unsupported`.
- M: `cargo check -p compushady --tests` passes (MoltenVK has no bindless, so the mutable types are never probed there).

---

## Task 9: Metal

**Files:** `backend/metal/compute.rs`, `rasterizer.rs`, `resource.rs`, `bindless.rs`, `command_list.rs`, `shaders/spirv_cross_compile.rs`.

- [x] **9.1 Declarations.**
  - At `command_list.rs:808-839`, change `compute_op(c.is_bindless() || v.untracked().0, ...)` to `compute_op((c.is_bindless() || v.untracked().0) && !declared, ...)`. Use the `set_declared` hook state.
  - Do the same for render encoders using `RenderPassImpl.untracked`.
  - Residency is unchanged (Q4): `encode_into` (194-272) keeps `useResource` on every slot resource (208-215), and `bind_heap` (rasterizer.rs:609) is unchanged.
  - Update the hazard doc at command_list.rs:1-20.
- [x] **9.2 Dynamic offsets.** In `encode_into`, for dynamic CBV slots, call `setBuffer:offset:atIndex:` with `view_offset + dynamic_offset`. CBVs use sequential `buffer_index`, so keep the same index assignment. Do the same in the rasterizer vertex and fragment binding.
- [x] **9.3 Buffer views.**
  - `MetalResource` (52-65) gains `offset` and `size`.
  - Slot binding uses `setBuffer:offset:`.
  - A typed view creates a texture buffer with `newTextureWithDescriptor_offset_bytesPerRow` (resource.rs:156) at the view offset. Metal requires the offset aligned to `minimumLinearTextureAlignmentForPixelFormat`; fold that into `min_buffer_view_offset_alignment`.
  - In `HeapTable::new` (bindless.rs:37-73), the entry is `gpuAddress + offset`.
  - **GetDimensions:** per spike 1.3, if SPIRV-Cross needs a buffer-size buffer:
    - set `buffer_size_buffer_index` in the compute options (131-138), and in `graphics_msl` (156) for graphics;
    - bind a small `[u32]` of the view sizes per op, at an index next to `MSL_RESOURCE_HEAP_BUFFER` (backend/mod.rs:989);
    - for bindless or heap entries, put the size into the argument buffer per SPIRV-Cross's `argument_buffers` size layout.
  - This is the largest Metal item. If it proves too large, make `get_dimensions_reports_view_size` Metal-skip with an issue and document it (flag to the user).
- [x] **9.4 Capabilities:** `heap_acceleration_structures = false` (Q4), `dynamic_constant_buffers = true`.

**Tests:** all four new files on M with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. Add `metal_declared_bindless_not_untracked`, a unit test in the metal module asserting that `compute_op` gets `false` for a declared bindless op.

**Verified on:** M Metal.

**Task 9 results** (2026-12-04, M2 Pro; `cargo test -p compushady --no-fail-fast -- --test-threads=1`, passed/failed/ignored, doctests included):
- M Metal: 694/0/7 before, 695/0/7 after (`metal_declared_bindless_not_untracked`). Every test of `heap_accesses`, `dynamic_offsets`, `buffer_views` runs and passes on Metal now (`dynamic_offsets_bindless` included; `view_in_heap` and the `DescriptorHeap` cases of `heap_accesses` skip: no descriptor heaps on Metal); `heap_tlas` skips (`heap_acceleration_structures` false; `heap_tlas_capability_matches_backend` passes unchanged, its `_` arm already expects false).
- M Metal with `COMPUSHADY_TEST_DEBUG=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: `heap_accesses dynamic_offsets buffer_views heap_tlas bindless heap reusable reusable_tlas sync_validation` 63/0/0, full suite 695/0/7, no validation reports. `get_dimensions_reports_view_size` returns `[64, 20, 16]` (it was `[0, 0, 16]`, and an abort under the debug layer, on main: Task 1 findings).
- M MoltenVK (`COMPUSHADY_TEST_BACKEND=vulkan`) 695/0/7; M wgpu-metal (`--features wgpu`) 695/0/7. W: `cargo check -p compushady --tests` passes.

---

## Task 10: wgpu

**Files:** `backend/wgpu/mod.rs`.

- [x] **10.1 Dynamic offsets.** In `reflect` (1113), set `has_dynamic_offset: true` for dynamic CBV slots (1124/1127). The window size goes in `min_binding_size`. `set_bind_group(i, g, &offsets)` goes at 1647 and 1825, in group binding order.
- [x] **10.2 Buffer views.** `BufferBinding{ offset, size: NonZero(size) }` at 1581. For typed views emulated in `texel_buffers.rs`, pass the base element offset through the emulation's existing parameter path. If the emulation has no offset parameter, add one to its uniform. `min_buffer_view_offset_alignment = 256`.
- [x] **10.3 Declarations.** Bindless and heap pipelines stay Unsupported (1389-1391, 1457), so the declaration methods simply have no effect on wgpu: the core accepts them and backends never see an untracked op. Capability `heap_acceleration_structures = false` (capabilities 1980).

**Tests:** `dynamic_offsets.rs` and `buffer_views.rs` (non-bindless cases) on wgpu-dx12, wgpu-vulkan (W) and wgpu-metal (M). `heap_accesses.rs` and `heap_tlas.rs` skip via the capabilities.

**Verified on:** W (dx12, vulkan), M (metal).

---

## Task 11: C API

**Files:** `crates/compushady-capi/src/lib.rs`, the C header, the C tests (`test_capi.py` exercises them).

- [x] `compushady_command_list_heap_accesses(list, const CompushadyHeapAccess* items, size_t count)`, where `items` is `{ resource handle, uint32 access }`. Also `_set_heap_accesses` and `_clear_heap_accesses`. A `NULL` pointer with `count == 0` means the explicit empty declaration.
- [x] `compushady_command_list_set_dynamic_offsets(list, const uint32_t*, size_t)`. The one-shot `compushady_compute_dispatch` (999) gets no new argument (positional ABI, erratum E12). Callers set the offsets on the list first.
- [x] `compushady_buffer_view(resource, const CompushadyBufferViewDesc*)`, with the desc as `{ size_t struct_size; uint64 offset, size; uint32 stride, format; }`.
- [x] `compushady_device_create_compute2` (`CompushadyComputeDesc` with `struct_size`, including bindless, max_bindless, heap, dynamic_cbv pointer + count), `compushady_device_create_raytracer2`, `compushady_device_create_rasterizer3` (`CompushadyRasterizerDesc2` = old fields + struct_size + dynamic_cbv), `compushady_device_create_mesh_rasterizer2` (Q5).
- [x] Capability getters for `heap_acceleration_structures` and `dynamic_constant_buffers`, plus the limit `min_buffer_view_offset_alignment`. Follow the pattern of the existing capability accessors.

**Tests:** the C tests are run through Python ctypes in `test/test_capi.py`:
- `test_capi_heap_accesses`
- `test_capi_dynamic_offsets`
- `test_capi_buffer_view`
- `test_capi_struct_size_too_small_rejected`

**Verified on:** W (D3D12, Vulkan), L, M.

---

## Task 12: Python and JS

**Python** (`python/compushady/__init__.py`, `_native.py`):
- [x] `HeapAccess` IntEnum.
- [x] `CommandList.heap_accesses(list_of_tuples)`, `set_heap_accesses`, `clear_heap_accesses`, `set_dynamic_offsets(list)` (CommandList 1478).
- [x] `Buffer.view(offset=0, size=0, stride=0, format=0)` (Buffer 419). `Resource.view` (347) stays texture-only.
- [x] `Compute(..., dynamic_cbv=[...])` (Compute 836). Switch `_native.create_compute` (894) to `compushady_device_create_compute2`. Do the same for rasterizer and raytracer.
- [x] The one-shot `Compute.dispatch(..., dynamic_offsets=[...])` sets the offsets on its internal list, which satisfies spec §4.1 for Python.
- [x] Tests:
  - `test/test_heap_accesses.py` (mirrors declared_heap_write_then_read);
  - `test/test_dynamic_offsets.py` (compute + one-shot);
  - `test/test_buffer_views.py` (raw/structured/typed + GetDimensions);
  - extend `test_reusable.py` with a recorded list using declarations and offsets.

**JS/WASM** (`crates/compushady-wasm/src/lib.rs`, wgpu only):
- [x] `create_compute(shader, bindings, push_size, bindless, dynamic_cbv?: Uint32Array)` (290), as an optional trailing argument.
- [x] `CommandList.set_dynamic_offsets(Uint32Array)` (next to `dispatch` 889).
- [x] `Buffer.view(desc: Float64Array [offset, size, stride, format])`, following the `view(desc: &[f64])` convention at 647.
- [x] No heap_accesses in JS (no bindless on wgpu). Document it.
- [x] Tests in `js/test/tests.js`: `test('dynamic offsets', ...)`, `test('buffer view offset', ...)`.

**Verified on:** Python on W (D3D12, Vulkan), L and M. JS in Chrome/WebGPU on W (`js` test runner as used by the existing tests).

---

## Task 13: Docs and spec errata

- [x] Append "Errata (2026-12-04)" to the spec with the table below and the resolutions of Q1-Q6.
- [x] Update the README and the docs pages on bindless, heaps and buffers.
- [ ] Final full run on all machines and backends against the baseline.

---

## Errata against the spec

| # | Spec says | Code now | Location |
|---|---|---|---|
| E1 | Vulkan refuses AS in bindless at compute.rs:642 | The refusal is at `vulkan/compute.rs:805-806` (accels split 794-807) | crates/compushady/src/backend/vulkan/compute.rs:805 |
| E2 | `MUTABLE_TYPES` at compute.rs:311; "add ACCELERATION_STRUCTURE_KHR" | The const is at `:468-475` and is used at `vulkan/heap.rs:58,72` and `compute.rs:306,510`, plus the test at 1497. Since the bindless layout fix there is one list per binding. Adding AS must be per device, so the const becomes a function | vulkan/compute.rs:468; vulkan/heap.rs:58,72 |
| E3 | AS in heap needs only the mutable type | The heap also refuses non-VulkanResource ("acceleration structures are not mutable descriptors"). The update-after-bind layout also needs `descriptorBindingAccelerationStructureUpdateAfterBind`, which the spec omits | vulkan/heap.rs:127-130; vulkan/mod.rs:942-1050 |
| E4 | Step 1 of the tracker: "the heap op leaves the tracked state unknown; declared resources are tracked" (whole-resource) | The tracker is per subresource (`Sub::Whole`/`Sub::Sub`). Heap ops do `full_barrier` + `mark_unknown_after`. A declared texture view must declare only its subresources | tracker.rs:407-560, 1602-1613; command_list.rs:744, 907 |
| E5 | No mention of queues | A fenced or unknown op makes the list wait for all queues (`wait_all`). Declarations must keep `unknown` false to get the async benefit | tracker.rs:764-769 |
| E6 | §3.2 Metal: residency limited to declared resources in heap ops | Metal has no DescriptorHeap. Bindless slots are all known, and residency already covers them (`useResource` per slot). Shrinking it would be wrong; drop it | backend/metal/compute.rs:208-215; metal/rasterizer.rs:609-623 |
| E7 | §6 Metal reports `heap_acceleration_structures` true | No heap on Metal. `HeapTable::new` skips `MetalAccel`. Report false pending the spike | backend/metal/bindless.rs:37-73 (skip at ~49) |
| E8 | §4.1 the dynamic window size comes from reflection | `ShaderBinding` has no cbuffer size; blobs carry no reflection | crates/compushady/src/shaders/reflect.rs:11-21 |
| E9 | §5.2 Metal GetDimensions uses the existing buffer-size table | There is none. The SPIRV-Cross options set only `texture_buffer_native` and the heap options | shaders/spirv_cross_compile.rs:131-138, 237, 256 |
| E10 | §5.1 alignment table (raw 16 / structured stride / typed format / CBV 256) | Not enough for Vulkan (min*BufferOffsetAlignment), wgpu (256 for storage/uniform) or Metal typed (linear texture alignment) | vulkan/mod.rs (properties); wgpu/mod.rs:1581 |
| E11 | §7 C: "add fields to the pipeline description structs" | compute and raytracer have no desc struct (positional). `CompushadyRasterizerDesc` has no size field, so appending breaks the ABI | crates/compushady-capi/src/lib.rs:950, 1840, 2065, 2221 |
| E12 | §4.1 "one-shot dispatch calls gain a dynamic_offsets argument" (all front ends) | The C one-shot is positional (`compushady_compute_dispatch` 999). Rust and C use list state; only Python keeps the argument | compushady-capi/src/lib.rs:999 |
| E13 | Spec doesn't cover recordings | `RecordedList` replays `LoggedOp`s (Metal and wgpu every submission, D3D12 `native_copy`). New state must be logged | oplog.rs:204-236, 302; recorded.rs |
| E14 | Spec doesn't cover D3D12 segmentation | Untracked ops split ExecuteCommandLists segments. Declared ops must not | backend/d3d12/command_list.rs:384-400, 410-423; d3d12/compute.rs:1314 |
| E15 | Render passes: "per-draw declarations" | The pass is fenced as a whole (`pass.untracked`, `flush_pass`). Declarations are hoisted to the pass start | command_list.rs:1246, 1551; backend/mod.rs:461-467 |
| E16 | Buffer views "use existing view machinery" | `ResolvedView`/`view_of` are texture-only, and texture views are assumed at many call sites | lib.rs:108, 803, 876, 905; command_list.rs:745, 1057, 1402, 1415, 1798, 2095, 2187; rasterizer.rs:315; d3d12/command_list.rs:983, 992; backend/mod.rs:847-863 |
| E17 | "views are checked against buffer limits" | `check_bindable` uses `info().size` (which works once a view reports its own size), but `binding_lists` checks only SRVs/UAVs, not CBVs | view.rs:179-230; lib.rs:1048-1053 |
| E18 | Test plan says to enable sync validation via `VK_LAYER_ENABLES` | It is now on by default on debug devices; `COMPUSHADY_SYNC_VALIDATION=0` turns it off | tests/sync_validation.rs; tests/debug_common/mod.rs |
| E19 | `RayTracerDesc` "derives Default" | Manual Default impl; add the field there | crates/compushady/src/raytracer.rs:42 |
| E20 | Vulkan "dynamic CBVs in the bindless set" | Forbidden with UPDATE_AFTER_BIND_POOL (VUID ...-03001); they must stay in the slot set | vulkan/compute.rs:491-516 |
| E21 | Plan 2.2: refuse declarations inside an open render pass | 2.4 and `declared_draws_do_not_fence_pass` need per-draw declarations inside a pass. `heap_accesses`, `set_heap_accesses` and `clear_heap_accesses` are allowed anywhere (state calls, like `set_viewport`). Declarations of draws in a pass are hoisted to the pass start | command_list.rs `pass_draw` |
| E22 | Plan says `Error::InvalidArgument` (Tasks 2, 3, Q6) | There is no such variant. `Error::Value` is the invalid-argument error (Python `ValueError`), so Tasks 3 and 4 use it too | error.rs |
| E23 | Q6: the one-shot declaration "is consumed by the next operation" | Implemented as spec §3.1 says: by the next *heap or bindless* operation. Operations on other pipelines (and copies, builds) ignore declarations and leave both sets in place | command_list.rs `declared_uses` |
| E24 | 2.6: `LoggedOp::HeapAccesses(Option<Vec<..>>)`; 2.4: "declared when declared_sticky is non-empty" | A logged call is always a declaration, so the log holds a `Vec` (empty = the explicit empty declaration). The sticky set is an `Option` too: `set_heap_accesses(&[])` declares "nothing beyond the slots" for every heap operation until `clear_heap_accesses`, which clears the sticky set only | command_list.rs, oplog.rs |
| E25 | 2.6: `finish()` must reset the sticky and one-shot sets | Nothing to reset: `finish` consumes the list, and the replay and the D3D12 second copy record into fresh lists that get the declarations from the log | command_list.rs `finish` |
| E26 | 2.5: call `set_declared` before the backend op in `run`/`run_with` | `run_with` calls it for every operation (false for undeclared ones and for copies), before the barriers. `flush_pass` calls it with `declared && !untracked` before the pass's barriers | command_list.rs `run_with`, `flush_pass` |
| E27 | 2.2: refuse a *TLAS* with `Write`/`ReadWrite` | Refused for any acceleration structure. A BLAS is not a public `Resource`, so in practice this is the TLAS | command_list.rs `declaration` |
| E28 | Q1/3.1: `dynamic_cbv` on "the four descs", including a mesh rasterizer desc | There are three: `ComputeDesc`, `RasterizerDesc` (vertex and mesh pipelines share it, through `build_rasterizer`) and `RayTracerDesc` | lib.rs, rasterizer.rs, raytracer.rs |
| E29 | 3.2: the window at the largest offset is checked at `set_dynamic_offsets` time against the bound buffer | `set_dynamic_offsets` does not know the pipeline: it checks only count (≤ 8) and alignment (256). Each operation checks, before anything moves, the count against the pipeline's (Q6) and `offset + window <= size` of what is bound at the slot then. Pipeline creation needs the dynamic slots bound to buffers at least the window. The reflection check uses each stage's declared reflection, and is skipped for bindless pipelines and for stages without one | lib.rs `check_dynamic_cbv`; command_list.rs `check_offsets`, `op_offsets` |
| E30 | Q6 (a count mismatch is an error) vs spec §4.2 (one-shot calls use offset 0) | Both: lists made by `Device::one_shot` (`Compute::dispatch`, `Rasterizer::draw`, ...) read every dynamic slot at 0 when no offsets were set; other lists need exactly the pipeline's count | command_list.rs `zero_offsets` |
| E31 | 3.4: an `offsets: &[u32]` field on the pipeline `Op`s and the draw `PassCommand`s | Done for all ten pipeline ops (`Dispatch*`, `DispatchRays*`, `Draw*`, `DrawIndexed*`, `DispatchMesh*`). Pass commands keep a by-value `DynamicOffsets` (≤ 8, no allocation). Until a backend's own task, `Capabilities::dynamic_constant_buffers` is false there, so pipelines with `dynamic_cbv` are refused (`Unsupported`) and backends always get empty offsets | backend/mod.rs `Op`; render_pass.rs |
| E32 | 4.1: `BufferViewDesc { .., format: Format }` with Default; 4.3: `fn buffer_view(&self, offset, size, stride, format) -> Result<Self>` and `buffer_view_of() -> Option<(&Self, u64, u64)>` | `format: Option<Format>` as in the spec and `BufferDesc` (stride 0 / `None`: the buffer's). The hooks are object safe, like the texture `view`: `buffer_view(&self, this: &Arc<dyn ResourceImpl>, v: &ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>>` and `buffer_view_of() -> Option<(&Arc<dyn ResourceImpl>, &ResolvedBufferView)>`; `view_of` stays texture-only, and backends give the view `view::buffer_view_info` as its `info` | view.rs, backend/mod.rs |
| E33 | 4.2: the CBV rule (offset % 256, size ≤ `max_constant_buffer_range`) in `check_buffer_range_view` | A view does not know at creation that it will be a CBV: `check_bindable(Cbv, view)` checks it wherever a view is bound as one (slots, named, rebinds, `DescriptorHeap::add_cbv`); `binding_lists` now runs `check_bindable` on CBVs too, which changes nothing for whole buffers. Size 0 is "to the end" and that size must also be whole elements; an empty view or an offset at or past the end is refused | view.rs `resolve_buffer_view`, `check_bindable`; lib.rs `binding_lists` |
| E34 | 4.4 lists the call sites that assume texture views | Also refused for buffer views (`Error::Value`, "give its buffer and an offset"): indirect arguments and counts, index buffers, BLAS inputs, the `write_tlas_transforms` source; and every view (texture or buffer) for `upload`/`readback` (`check_host_visible`). `barrier`, `settle` and `tracked_key` use the buffer of a buffer view (`tracked_parent`) | lib.rs `not_a_buffer_view`, `tracked_parent`; command_list.rs; rasterizer.rs |
| E35 | Q3: `min_buffer_view_offset_alignment` per device | Filled on every backend now: D3D12 16; Vulkan max(16, minStorage, minUniform, minTexel BufferOffsetAlignment); Metal 256 (constant buffers and the linear texture alignment of typed views; Task 9 may lower it); wgpu 256. `tests/limits.rs` checks it is a power of two ≥ 16 | backend `limits()` |
| E36 | 4.5: the fake logs the offset "in the bind record" | Fake pipelines keep no binds; `Log::view_binds` records (class, offset, size) of each buffer view a created compute pipeline binds | fake.rs |
| E37 | 5.4 sets `heap_acceleration_structures`; the File structure puts it in `types.rs` | Tasks 2-4 did not add it: Task 5 adds the field on every backend (D3D12 `raytracing && bindless`; Vulkan false until Task 8; Metal, wgpu false; fake `!no_raytracing`) and 8.4's core check: `DescriptorHeap::add_*` and `set_*` refuse an acceleration structure with `Unsupported` where it is false. Bindless slots get no core check (Vulkan keeps its own refusal until Task 8) | types.rs; heap.rs `check_entry`; backend `capabilities()` |
| E38 | 5.2: replace the CBV table entries of slots `0..n` with root CBVs | The descriptors keep their positions in the resource table and only the ranges leave them out (explicit `OffsetInDescriptorsFromTableStart`): bindless `ResourceDescriptorHeap[i]` indices do not move and binds write them as before. The root CBV's address (buffer VA + view offset) lives in the binding version (`root_cbvs`, copied on write) and is set on every operation plus its offset. One root CBV per stage segment that reads the slot, `DATA_VOLATILE`. The 64-DWORD budget is checked for every pipeline (`Unsupported("root signature too large ...")`; before, serialization failed with `Backend`) | d3d12/compute.rs `build`, `record_into`, `write_view` |
| E39 | 5.1: a `segment_count()` accessor | `CommandList::debug_segment_count()` (doc hidden; `CommandListImpl::debug_segment_count`, 0 off D3D12): the segments holding work so far. `prefix` needed no change: declared resources are tracked uses like slot bindings, so first-segment buffers are promoted by their first use (through the heap too) and later barriers start from the tracked state | d3d12/command_list.rs `begin_op`, `set_declared` |
| E40 | Task 5 tests: "a structured view at element 10"; "two views of one buffer written in one list are ordered" | View offsets in the shared tests are multiples of `min_buffer_view_offset_alignment` (up to 256 off D3D12), not element 10. One operation cannot read view A and write view B of one buffer (tracked as the whole buffer: SRV and UAV of one resource), so `two_views_of_one_buffer_are_ordered` chains write A, read A into another buffer, write B | tests/buffer_views.rs |
| E41 | 5 Tests: "every test runs with GBV and `clean()` returns no messages" (implying GBV catches a missing declaration) | It does: no reports on D3D12. But GBV is no oracle for declarations: dropping the writer's declaration in `declared_heap_write_then_read` (heap write of a buffer, slot read) still passed with no report. The results are the check | tests/heap_accesses.rs |
| E42 | Q2/6.1: dynamic CBVs of a bindless pipeline live "in the non-bindless (slot) set, the normal set 0"; dynamic slots "in the slot set use `UNIFORM_BUFFER_DYNAMIC`" | A Vulkan bindless pipeline has one set, set 0, created with `UPDATE_AFTER_BIND_POOL`, which cannot hold dynamic descriptors (E20). On every pipeline the dynamic CBVs are `UNIFORM_BUFFER_DYNAMIC` in a set of their own, set 1 (range = the window, offset = a view's offset), and the shader modules read them there (`patch_descriptor_set` moves set 0's variables at those bindings). A bindless pipeline keeps the slots in set 0 too, as plain uniform buffers, for `ResourceDescriptorHeap` (read at offset 0, as on D3D12). Binding versions hold both sets (copy on write copies set 1). `bind_into` caches (layout, set 0, set 1, offsets), so the same sets at other offsets bind again. More than `maxDescriptorSetUniformBuffersDynamic` is `Unsupported`, and so is `dynamic_cbv` on heap pipelines (the core refuses those first) | vulkan/compute.rs `build`, `write_descriptor`, `writable`, `bind_into` |
| E43 | 6 Tests: add `vulkan_dynamic_offsets_rebind_cache` | Covered by the shared tests: `dynamic_offsets_compute` runs 16 dispatches of one pipeline and one binding version at 16 offsets, `dynamic_offsets_through_a_view` rebinds the dynamic slot mid-list. No separate test | tests/dynamic_offsets.rs |
| E44 | 7: `declared_heap_ops_have_no_hazards` asserts zero `SYNC-HAZARD`, as a check of the declarations | Synchronization validation does not track accesses through partially bound or update-after-bind descriptors (every heap entry and bindless slot): with empty declarations (nothing orders the heap dispatches) layer 1.4.363 reports nothing either. As on D3D12 (E41) the results are the check. The test (a heap-only ping-pong, declared) asserts the results and a clean report; no Vulkan product change was needed | tests/sync_validation.rs |
| E45 | 8.1: `Logical::mutable_types(&self) -> &[vk::DescriptorType]`; the `MUTABLE_TYPES` const | A field, `Logical::mutable_types`, decided once at device creation (`vulkan::mutable_types`: vkGetDescriptorSetLayoutSupport of a 4096-entry partially bound, update-after-bind mutable binding with the AS type added). `descriptorBindingAccelerationStructureUpdateAfterBind` is probed with ray tracing and enabled in the create chain. The six base types are `vulkan::BASE_MUTABLE_TYPES`; `bindless_layout` takes the list, which layouts and pools (bindless and `DescriptorHeap`) share. A heap entry of an acceleration structure other than an SRV is `Unsupported` | vulkan/mod.rs, compute.rs, heap.rs |
| E46 | 6.2: buffer views carry `offset` and `size` fields on `VulkanResource` | They carry the `ResolvedBufferView` and the buffer (kept alive), like D3D12; `buffer_offset()` is the descriptor offset and `info` the view's own (so `descriptor_range` is the view's). A typed view gets a `VkBufferView` of its range (none past `maxTexelBufferElements`, as for buffers). Views never destroy or name the buffer's `vk::Buffer` | vulkan/resource.rs `buffer_view` |
| E-M1 | 9.1: `compute_op((c.is_bindless() \|\| v.untracked().0) && !declared, ...)` | That would also drop the fence for slot resources placed in an `MTLHeap` (untracked hazard mode whatever the declaration says). A declaration removes only the bindless part: `(bindless && !declared) \|\| v.untracked().0` (plus indirect buffers, targets). Draws outside a pass use `set_declared`; in a pass a bindless draw counts only while `RenderPassImpl::untracked` (set at `BeginRender`) is true. Residency is unchanged: every slot is still `useResource`d (Q4) | metal/command_list.rs `undeclared`, `render_touches`, `pass_draw` |
| E-M2 | 9.3: bind the buffer sizes "at an index next to `MSL_RESOURCE_HEAP_BUFFER`"; "put the size into the argument buffer" for bindless entries | 29 (push constants) and 30 (heap) are taken; the table is at `MSL_BUFFER_SIZES` = 28 (`buffer_size_buffer_index`, compute and graphics), the first index past the fixed graphics buffers. One u32 per buffer index below it: the size in bytes of the buffer or view bound there, set with `setBytes` when the MSL reads `spvBufferSizeConstants`. A classic compute shader that reads sizes takes at most 28 buffers including the push constants (a shader error otherwise); a bindless pipeline then loses argument-table slot 28 (heap only). Heap entries carry no size: see E-M3 | backend/mod.rs `MSL_BUFFER_SIZES`; shaders/spirv_cross_compile.rs; metal/compute.rs `encode_into`, rasterizer.rs `bind_all` |
| E-M3 | 9.3: `GetDimensions` through the heap via SPIRV-Cross's argument buffer size layout | Needs the MSL option `runtime_array_rich_descriptor`, which spirv-cross-sys 0.7.4's C API does not expose (not patched). Translating such a shader to MSL is now `Error::Unsupported("GetDimensions of buffers read through ResourceDescriptorHeap on Metal ...")` instead of a shader error. No shared test reaches it on Metal: `view_in_heap` skips (no `DescriptorHeap`). Follow-up: expose the option in the C API | shaders/spirv_cross_compile.rs `compile_err` |
| E-M4 | 9.2: "CBVs use sequential `buffer_index`, so keep the same index assignment" | Heap (bindless) compute shaders bound slot `i` of every class at buffer `i` (CBV 0 and UAV 0 both at 0) while SPIRV-Cross numbered the shader's registers sequentially: `dynamic_offsets_bindless` read its UAV as the dynamic CBV. Compute shaders reading `ResourceDescriptorHeap` now take the fixed per-class slots of graphics shaders (`msl_graphics`: `b#` at #, `t#` at 8 + #, `u#` at 18 + #, textures `t#`/`u#` at #/64 + #, samplers by slot), in translation and in binding. MSL of heap compute shaders translated before must be translated again. Classic and non-heap bindless pipelines are unchanged | shaders/spirv_cross_compile.rs `fixed_target`; metal/compute.rs `encode_into` |
| E-M5 | 9.3: fold the linear texture alignment into `min_buffer_view_offset_alignment`; `MetalResource` gains `offset` and `size` | The alignment stays 256 (E35): constant buffers need it and it covers `minimumLinearTextureAlignmentForPixelFormat` on Apple GPUs; a typed view checks the format's alignment anyway (`Error::Value`). Views carry the `ResolvedBufferView` and the buffer (kept alive), like D3D12 and Vulkan: `buffer` is the parent's `MTLBuffer` bound at `buffer_offset()`, `texture` a texture buffer of the typed view's range, `info` the view's. A view never names the parent's `MTLBuffer`. A dynamic CBV's heap entry is the buffer at its view offset (offset 0 of the window), as on D3D12 and Vulkan | metal/resource.rs `buffer_view`, `texture_buffer`; metal/bindless.rs |
| E-M6 | 9 Tests: `metal_declared_bindless_not_untracked` asserts that `compute_op` gets `false` | Asserted through `debug_encoder_count`: a declared bindless dispatch continues the compute encoder of a classic dispatch before it (1 encoder), an undeclared one gets its own (2) | metal/command_list.rs tests |
| E-W1 | 10.2: typed views pass "the base element offset" through the texel-buffer emulation, adding one to its uniform if it has none | Not needed: on wgpu every buffer view is a `BufferBinding` of its range (offset = the view's, 256-aligned; size = the view's rounded up to whole words, as storage bindings need), so the emulated typed buffer, a storage buffer of words, starts at the view and `arrayLength` (`GetDimensions`) is the view's. The shader is specialized on the view's format (`info.buffer.format`), as for whole buffers. No change to `texel_buffers.rs` | wgpu/mod.rs `buffer_view`, `binding_range`, `bind_groups` |
| E-W2 | 10.1: `set_bind_group(i, g, &offsets)` "in group binding order" | Dynamic offsets go to group 0 (the CBVs) only, by binding number (WebGPU's order), one per dynamic slot the layout has: a dynamic slot no stage reads is left out of the layout and gets none. The layout entry is `has_dynamic_offset` with `min_binding_size` = the window, the bind group entry the window at the bound view's offset. A dynamic slot the shader does not read as a uniform buffer is `Error::Value`; more than `max_dynamic_uniform_buffers_per_pipeline_layout` is `Unsupported` | wgpu/mod.rs `Bindings::new`, `dynamic_offsets`, `WgpuCompute::record`, `WgpuRasterizer::prepare` |
| E-W3 | 10 Tests: `buffer_views.rs` runs its typed cases on wgpu | They were gated on `Capabilities::typed_buffers`, which wgpu does not report although it emulates typed buffers; a `typed()` helper adds wgpu, so `typed_view_offset` and the typed half of `get_dimensions_reports_view_size` run there. Verified on W (wgpu-dx12, wgpu-vulkan); wgpu-metal (M) not run in this task | tests/buffer_views.rs |
| E-F1 | Q5/11: the new create functions take a `CompushadyComputeDesc`/`CompushadyRayTracerDesc` "including bindless, max_bindless"; `CompushadyRasterizerDesc2` = "old fields + struct_size + dynamic_cbv"; `compushady_buffer_view(resource, desc)` | As `compushady_device_create_rasterizer2`, the shader blobs stay positional and the desc holds the rest. `bindless` is the slot count, as in the old functions (no separate max). `CompushadyRasterizerDesc2` is `{ size_t struct_size; CompushadyRasterizerDesc desc; const uint32_t* dynamic_cbv; uint32_t dynamic_cbv_count; }` (the old struct nested, not flattened). A `struct_size` below this version's size is `COMPUSHADY_ERROR_VALUE` before anything else is read; a bigger one is read up to this version's fields. NULL desc = all zero (the raytracer needs one: raygen). `compushady_buffer_view` returns the view through a third (out) argument; NULL desc = the whole buffer. Getters: `compushady_device_has_dynamic_constant_buffers`, `_has_heap_acceleration_structures` (u32), `compushady_device_min_buffer_view_offset_alignment` (u64) | crates/compushady-capi/src/lib.rs |
| E-F2 | 11 Tests: "the C tests are run through Python ctypes in `test/test_capi.py`" | Both: `test_capi_heap_accesses`, `test_capi_dynamic_offsets`, `test_capi_buffer_view`, `test_capi_struct_size_too_small_rejected` in test_capi.py, and Rust tests in the capi crate on every backend (`heap_accesses_from_c`, `dynamic_offsets_from_c`, `buffer_view_from_c`, `struct_size_too_small_rejected`). Those create one device at a time: on Windows a wgpu device (D3D12, debug layer) created while a D3D12 device is alive removes the latter (DXGI_ERROR_DEVICE_REMOVED at its next call) | crates/compushady-capi/src/lib.rs `c_devices`; test/test_capi.py |
| E-F3 | 3.x: `check_dynamic_cbv` checks each dynamic slot is a CBV of the stages' declared reflection | That reflection lists only SPIR-V bindings with a debug name, and naga's SPIR-V in the browser (wasm) has none: a WGSL pipeline with `dynamic_cbv` was refused ("declares no constant buffer there"). The check now reads a hidden `ShaderSource::declared_slots` (SPIR-V blobs: every binding of set 0, named or not; otherwise the declared reflection) | shaders/mod.rs, shaders/reflect.rs `reflect_spirv_slots`, lib.rs `check_dynamic_cbv` |
| E-F4 | 12: Python and JS surface | Python: `HeapAccess` (READ, WRITE, READ_WRITE), `MAX_DYNAMIC_CBV`, `DYNAMIC_OFFSET_ALIGNMENT`; `device.has_dynamic_constant_buffers`, `has_heap_acceleration_structures`, `min_buffer_view_offset_alignment`; `dynamic_cbv=` on `Compute`, `Rasterizer` (vertex and mesh, through `create_rasterizer3`/`create_mesh_rasterizer2`) and `RayTracer`; `Buffer.view` overrides the texture `Resource.view` for buffers; `dynamic_offsets=` only on the waiting `Compute.dispatch` (a list of its own: set, dispatch, submit, wait), not on the `_submit`/indirect variants or draws. Mesh pipelines still take no raster state from Python. JS: `dynamicCbv` on `Compute` and `Rasterizer` (trailing optional argument of `createCompute`/`createRasterizer`), `CommandList.setDynamicOffsets`, `Buffer.view({offset, size, stride, format})` (wasm `bufferView(Float64Array)`), `device.hasDynamicConstantBuffers`/`minBufferViewOffsetAlignment`, the two constants; js/README documents them and the absence of heap declarations | python/compushady; js |

---

## Spec coverage

- §3 HeapAccess API + mapping → Task 2 (core), 5/7/9 (backends), 11/12 (front ends).
- §3.2 Metal residency → replaced by E6/Q4, Task 9.1.
- §4 dynamic CBVs → Task 3, 5.2, 6.1, 9.2, 10.1, 11, 12.
- §5 buffer views → Task 4, 5.3, 6.2, 9.3, 10.2, 11, 12.
- §6 heap TLAS → Task 5.4, 8, 9.4, 10.3.
- §7 front ends → Tasks 11-12.
- §9 tests 1-7 → `heap_accesses.rs` (1-3), `dynamic_offsets.rs` (4-5), `buffer_views.rs` (6), `heap_tlas.rs` (7), plus the fake unit tests.

## Self-review notes

- The riskiest piece is Task 9.3 (Metal buffer sizes for GetDimensions); it is gated by spike 1.3.
- The second riskiest is the D3D12 implicit promotion interaction (5.1). Verify it with GBV before anything else in Task 5.
- Embedding offsets in the Op variants (3.4) is preferred over a separate op, so a backend's bind cache can never see stale offsets on replay.
- Buffer views are tracked as the whole parent. That is conservative but correct; range tracking is out of scope.
- The CBV size check on whole buffers is deliberately not tightened (4.4), to avoid breaking callers.
- Line numbers were read at HEAD 4623c0c. Tasks that edit `command_list.rs` shift later line numbers, so re-grep for function names (`dispatch_with`, `pass_draw`, `flush_pass`) rather than trusting the numbers after Task 2.

### Critical Files for Implementation
- C:\Users\rober\compushady\crates\compushady\src\command_list.rs
- C:\Users\rober\compushady\crates\compushady\src\backend\mod.rs
- C:\Users\rober\compushady\crates\compushady\src\view.rs
- C:\Users\rober\compushady\crates\compushady\src\backend\vulkan\compute.rs
- C:\Users\rober\compushady\crates\compushady\src\backend\d3d12\compute.rs
