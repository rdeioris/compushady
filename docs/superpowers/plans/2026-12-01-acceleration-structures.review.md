# Review: acceleration structures plan (2026-12-01)

Plan: `docs/superpowers/plans/2026-12-01-acceleration-structures.md` (branch `acceleration-structures`, d077901).
Spec: `docs/superpowers/specs/2026-11-28-ray-tracing-design.md` (binding).
Code read: worktree at d077901 (main 0635072), objc2-metal 0.3.2, ash, wgpu/wgpu-core/wgpu-types 30, naga 30.0.2.

**Counts: 0 blocking, 4 important, 14 minor.**

## Summary

The plan is in good shape. Its core is sound:

- the pure checks and build records in `accel.rs`;
- the scratch arena, pool and per-list scratch;
- batched builds behind one barrier;
- update rules that match each API's in-place update;
- the Metal rasterizer TLAS.

I traced every unit-test expectation in `scratch::tests` and `accel::tests`, the barrier counts per backend, and the `updates` and `build_validation` sequences. They hold against the code as it is today.

Four things need fixing before execution:

1. The Python tests cannot run as written (I-1).
2. Two answers to the open questions are departures from the binding spec, not readings of it. They need the user's ruling and an erratum (I-2).
3. The TLAS build record identifies BLASes by a heap address that can be reused (I-3).
4. Pooled scratch goes back as reusable when a submit fails part-way (I-4).

The minor findings are mostly about Metal details, test tolerance and gate wording.

## Spec coverage

| Spec | Plan | Verdict |
|---|---|---|
| §3.1 descriptions, `IndexFormat { U32, U16, None }` | T1, as `Option<IndexFormat>` (Q2) | Covered; Q2 is a sound reading (reuses `render_pass::IndexFormat`) |
| §3.2 build flags, prefer, allow_update | T1, T3 | Covered |
| §3.3 scratch pooling, `COMPUSHADY_SCRATCH_CAP` | T2 | Covered |
| §3.4 batched builds, one barrier | T2 | Covered |
| §3.5 updates | T3 | Covered |
| §3.6 instance flags | T1 | Covered |
| §4.1–4.3 D3D12, Vulkan, Metal | T1–T4 | Covered |
| §4.4 wgpu maps directly | T6, only if Q1 is overruled | **Departure** (I-2) |
| §5 C API | T5 | Covered |
| §5 Python | T5 | Covered; signature break (m-11) |
| §5 JS uses the C functions | not done (Q5) | **Departure** (I-2) |
| §6 docs | T7 | Covered |
| §7 tests 1–7 | T1–T4 | Covered (table at plan line 3873) |
| §7 test 8 (C) | T5 `test_capi` | Covered |
| §7 test 9 (Python, JS) | T5 Python only | Python broken (I-1); JS missing (I-2) |
| §7 "wgpu runs tests 1, 2, 5 and 8" | not run | **Departure** (I-2) |

## Open questions

| Q | Verdict |
|---|---|
| Q1 wgpu left Unsupported | The user decides. Technical view below. Task 6's AABB claim is wrong (m-12). |
| Q2 `Option<IndexFormat>` | Sound. |
| Q3 Vulkan `front_ccw` = `TRIANGLE_FLIP_FACING` | Sound: `FLIP_FACING` is the alias of `FRONT_COUNTERCLOCKWISE` (0x2), the same bit as D3D12 and Metal. Test 4 settles the direction. |
| Q4 C structs only where needed, flags as a parallel array | Sound; keeps `compushady_command_list_build_tlas` callers source-compatible only if the new argument is accepted as NULL (the plan does that). |
| Q5 no JS change | **Spec departure** (I-2). |
| Q6 updates need a build in the list or a submitted one | Sound; matches `SubmitCheck::Same`. |
| Q7 cap read per list | Sound; one test in its own binary avoids `set_var` races. |
| Q8 no ray queries in Metal mesh pipelines | Sound: objc2-metal 0.3.2 has `setVertexAccelerationStructure_atBufferIndex` and `setFragmentAccelerationStructure_atBufferIndex` only, no object or mesh variant. |
| Q9 Metal emulation runs any-hit on non-opaque triangles | Sound and needed: `cs_rt_TraceRay` in `shaders/rt_emulation.rs` `continue`s past non-procedural candidates today. |
| Q10 Python keywords on the existing classes | Sound in shape; keyword placement breaks positional `device` (m-11). |
| Q11 stride checks | The rules are fine; the stated reason is overstated (m-2). |
| Q12 boxes stay non-opaque in `create_blas` | Sound: today D3D12 uses `FLAG_NONE`, Vulkan sets no OPAQUE bit, Metal calls `setOpaque(false)`. |

### Q1, technical view

The plan is right that compushady's wgpu backend has no ray tracing today:

- `wgpu/mod.rs` `capabilities()` leaves `raytracing` false.
- `Op::BuildTlas`, `Op::BuildBlas` and `Op::DispatchRays` return `Unsupported("ray tracing on wgpu")`.
- There is no `create_blas`/`create_tlas` and no acceleration-structure binding type.

Adding it is more than Task 6's three steps:

- **Shaders.** naga 30.0.2's SPIR-V front end handles neither acceleration-structure types nor ray-query ops. So no HLSL shader (DXC to SPIR-V to naga) can use a TLAS on wgpu, and none of the spec's tests can run there. The `spirv_cross_compile.rs` mapping also turns an AccelerationStructure into `Kind::Buffer`. wgpu ray queries need WGSL sources.
- **Updates.** wgpu-core 30 implements `PreferUpdate` as a rebuild ("only rebuild is implemented").
- **Instances.** wgpu 30's `TlasInstance` has only `transform`, `custom_data` and `mask`: no instance flags and no hit-group offset.

My recommendation is to defer wgpu to its own step, with WGSL ray-query tests, and amend §4.4 and §7 by the user's ruling. Implementing Task 6 now would produce a capability that no compushady test can exercise.

## API reality check

| Item | Result |
|---|---|
| D3D12 scratch alignment 256, global UAV barrier between dependent builds | Correct |
| D3D12 `PERFORM_UPDATE` with source = dest | Allowed, correct |
| D3D12 instance flag bits 1, 2, 4, 8; Vulkan and Metal same values | Correct |
| Vulkan many infos per `vkCmdBuildAccelerationStructuresKHR`, scratch non-overlapping within a call | Correct; the arena hands out disjoint regions |
| Vulkan scratch alignment `minAccelerationStructureScratchOffsetAlignment` (`logical.scratch_alignment`) | Correct |
| Vulkan `primitiveOffset` carries the index offset; `maxVertex = vertex_count - 1` | Correct |
| Vulkan UPDATE in place (src == dst) | Correct |
| Vulkan vertex formats F32x3, F16x4, Snorm16x4 | All three mandatory for `ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT` |
| Metal refit with destination None (in place), `refitScratchBufferSize` | Correct |
| Metal `setVertexFormat`, `setIndexBufferOffset`, `MTLAccelerationStructureUsage::{Refit, PreferFastBuild}` | Exist in objc2-metal 0.3.2 |
| Metal BLAS residency in render encoders via `useResource_usage_stages` | Correct |
| ash `AccelerationStructureGeometryKHR` Send/Sync for the pending batch | Correct |
| `log` dependency | Present |
| Python `capabilities()` | **Does not exist** (I-1) |
| `hlsl.compile` default target | `cs_6_0`, too low for RayQuery (I-1) |
| wgpu-types 30 AABB geometry | **Exists** (`BlasAABBGeometrySizeDescriptor`) (m-12) |

## Tests

- **Unit tests.**
  - The seven `scratch::tests` (Arena, Pool, ListScratch): I traced every expectation and all hold.
  - The `accel::tests`: six after Task 1 and nine after Task 3; the counts in Task 7 match.
- **Device tests.**
  - There are eight in `accel` plus one in `scratch_cap`.
  - Test 1's barycentrics for rotations 0, 1 and 2 are (.25,.25), (.25,.5) and (.5,.25), which is correct.
  - The `updates` sequence, including the stale-update submit check, is correct step by step.
  - The `build_validation` sequence is correct.
- **Barrier counts.** All are correct:
  - one on D3D12, via `push_unique_global_uav`;
  - one on Vulkan, via the plan's memory-barrier dedupe (no existing test asserts more than one);
  - one on Metal, via an encoder split on the hazard;
  - zero between independent BLAS builds.
- **Float comparisons.** Several asserts compare hardware results exactly (m-1).

## Gates and process

- Good choices:
  - the GPU check with bounded waits;
  - `X:/cs-accel-target`;
  - `--test-threads=1`;
  - `COMPUSHADY_TEST_DEBUG` on D3D12 and Vulkan, on both Windows and Linux;
  - archive plus `touch` for the Linux copy.
- Gaps:
  - The L gate's debug line never gains `--test scratch_cap` (m-9).
  - Between Task 5's steps the Python bindings are briefly out of step with the C signature (m-13).

## Important

### I-1. The Python tests cannot run as written

**Where:** Task 5 Step 5, `test/test_accel.py`. Plan lines 3479, 3490, 3539 and 3582.

**What is wrong:** two calls fail on every backend.

1. `setUp` calls `compushady.get_current_device().capabilities()`. No `capabilities` exists anywhere in `python/compushady` (grep finds nothing in `__init__.py`, `_native.py` or the C bindings). Every test raises AttributeError on d3d12, vulkan and metal before it skips or runs.
2. `Compute(hlsl.compile(QUERY), ...)` uses `hlsl.compile`'s default target, `cs_6_0`. DXC rejects `RayQuery` below shader model 6.5, so the compute tests fail at compile time even with a device that supports ray tracing.

**Evidence:**

- `grep -rn capabilities python/` returns nothing.
- In `python/compushady/shaders/hlsl.py`, `hlsl.compile(source, entry_point="main", target=None, ...)` turns `target=None` into `"cs_6_0"`.
- The rasterizer test, by contrast, does pass `vs_6_5`/`ps_6_5`.
- The plan's hedge "the code wins" (line 3582) assumes the attribute exists under another name. It gives no instruction when the attribute is absent, so the implementer has to invent the scope.

**Fix:**

- Compile with `hlsl.compile(QUERY, "main", "cs_6_5")`.
- For the skip, choose one, explicitly:
  - (a) Add a binding as a stated part of Task 5: a C `compushady_device_capabilities` (or a `raytracing`/`rasterizer` pair), exposed as `Device.capabilities()` in `_native.py`, with its own line in the file table.
  - (b) Skip by backend name (check `compushady.get_backend()`, defined in `__init__.py`, against the wgpu backend) and catch `NotImplementedError` from `BLAS(...)`/`TLAS(...)`. `_raise` maps code 8 to NotImplementedError.
- Option (b) adds no API surface.

### I-2. Q1 (wgpu) and Q5 (JS) change the binding spec

**Where:** Q1 (line 24), Q5, Task 6 (line 3768), and the coverage table (line 3855).

**What is wrong:** the spec is binding and user-approved, and it states:

- §4.4: "wgpu maps directly".
- §7: "wgpu runs tests 1, 2, 5 and 8".
- §5: JS uses the C functions.
- §7.9: test 9 covers JS.

The plan's recommended answers leave wgpu Unsupported and make no JS change. The coverage table reads as if §7 test 9 is covered. These are not interpretations of the spec but changes to it. The plan does list them as questions, which is the right place, but it does not say that accepting the recommendation requires an erratum to the spec.

**Evidence:**

- For wgpu, see the Q1 view above: naga 30 cannot parse ray-query SPIR-V, so no compushady test can run there.
- For JS, `js/compushady.js` states there is no ray tracing on WebGPU, and the JS layer has no `buildTlas` to extend. "JS uses the C functions" has nothing to attach to in the browser build.

**Fix:**

- In Q1 and Q5, state that the recommendation amends §4.4, §5 and §7 and needs the user's explicit ruling.
- Add a Task 7 step that writes the erratum into the spec, as a dated "Amendments" section citing the ruling.
- Change the coverage table rows for §4.4, §5 JS and §7 test 9 to "deferred by ruling Qn".

### I-3. `Built::Tlas` identifies BLASes by a reusable heap address

**Where:** Task 1, `accel.rs`. `Built::Tlas(Vec<(usize, InstanceFlags)>)` is at line 425; the key comes from `Arc::as_ptr(self) as usize` at line 448. `check_update` in Task 3 (line 2678) consumes it.

**What is wrong:** a TLAS update must keep the same instances. The check compares the recorded `usize` (the BLAS's `AccelState` address) with the one from the update. Nothing keeps the old `AccelState` alive:

- `Built` stores only the address.
- The TLAS backend object keeps the BLAS backend objects alive (`TlasState.blases`), not the core `AccelState`.

So the following sequence is possible:

1. A BLAS used by a TLAS build is dropped.
2. A new BLAS is created whose `AccelState` lands at the same address.
3. An update of the TLAS that swaps in the new BLAS passes the check.

That update changes the referenced BLAS, which D3D12 and Vulkan forbid for an update. The result is undefined behaviour, with no validation error on D3D12 release builds.

**Evidence:**

- `AccelState` is allocated per BLAS in `create_blas_with` (line 729).
- `Arc::as_ptr` addresses are reused by the allocator once the `Arc` drops.
- `KeyMap<usize, ...>` (line 467) has the same lifetime issue, but it is keyed for the list's lifetime only, while the list holds the `Blas` in its resources.

**Fix:** use one of these.

- Store `Arc<AccelState>` (or `Weak<AccelState>`, comparing with `Weak::ptr_eq`) in `Built::Tlas`, and derive `PartialEq` manually by pointer.
- Key by the backend object's `resource_key(&blas.inner)`, which `TlasState.blases` keeps alive for as long as the TLAS references it.

Either way, add a unit test that drops a BLAS and checks that an update naming a new one is refused.

### I-4. Pooled scratch is reusable after a partly executed failed submit

**Where:** Task 2, D3D12 submit (lines 2346–2360), and the same pattern on Vulkan.

**What is wrong:** the chunks go back to the pool in two places:

- after `let value = submitted?;`, with the fence value;
- otherwise in `Drop`, with value 0, which means "done now".

`submit_segments` can execute some segments and then fail. In that case `?` returns early, the list drops, and its chunks go back with value 0. The next list can take them while the GPU is still running the executed segments' builds. That is a scratch race, and corrupts structures silently.

The plan's own sentence, "If `submit_segments` fails, the chunks drop with the list as `keep` does today", describes the intended behaviour (drop them). The code it gives does the opposite, because `Drop` gives them back rather than dropping them.

**Evidence:**

- `d3d12/command_list.rs` `submit` calls `submit_segments` and `let value = submitted?;`.
- The plan's `Drop` snippet calls `give_back_scratch(chunks, 0)`.
- `Pool::give_back` with `done(0)` true makes them takeable at once (`value_done(0)`, since `GetCompletedValue() >= 0`).
- `vulkan/command_list.rs` `submit` has the same early return.

**Fix:** use one of these.

- On a submit error, move the chunks out before returning and drop them (`std::mem::take` into a local that goes out of scope, or `into_chunks()` then `drop`), so `Drop` finds the scratch empty.
- Or give them back with the last fence value signalled for the executed segments.

State the same rule for Vulkan, and add the case to the plan's sentence so the code and the prose agree.

## Minor

**m-1. Exact float asserts on hardware results.**
- Where:
  - `check_batch` (line 2159) compares barycentrics exactly;
  - `updates` (lines 2810–2836) compare `t` exactly;
  - the opaque tests (lines 1584–1586);
  - Python `trace` (line 3511).
- Problem: barycentrics and `t` come from the hardware intersector and are not guaranteed bit-exact across vendors or Metal's emulation. Test 2 already uses a tolerance.
- Fix: compare floats within 1e-5, as test 2 does. Integer-valued payload fields (ids, kinds) can stay exact.

**m-2. Q11's reason is overstated.**
- Where: line 40.
- Problem: D3D12 and Vulkan require an AABB stride that is a multiple of 8. "At least 24" is not an API requirement; wgpu has a minimum of 24. The vertex-stride rule is likewise compushady's choice.
- Fix: keep both rules, but call them compushady's own rules. Say that 24 is the size of an AABB and matches wgpu.

**m-3. `index_size` duplicates `IndexFormat::size()`.**
- Where: line 328.
- Problem: `render_pass::IndexFormat` already has `size()`.
- Fix: use it, and delete `index_size`. Task 6 line 3782 cites `index_size` too.

**m-4. Metal vertex buffer offset alignment.**
- Where: line 1242, `setVertexBufferOffset`.
- Problem: Metal requires the offset to be a multiple of the vertex stride and of the platform buffer-offset alignment. Test 2's offsets need checking on the Mac, and so does the U16 `index_offset` of 2.
- Fix: in Step 14, add "if Metal rejects the offset, validate the multiple-of-stride rule in `check_inputs` for Metal and adjust test 2". Or check it up front in the Metal record.

**m-5. Step 14 covers only Vulkan's facing.**
- Where: line 1766.
- Problem: the instruction settles `W1_FRONT` on D3D12 and covers a Vulkan inversion through Q3. If Metal's facing differs (its `triangleFrontFacingWinding` default), there is no instruction.
- Fix: add one line: "if Metal disagrees with D3D12, flip it in the Metal instance descriptor, not in the test".

**m-6. Metal's TLAS scratch check still reads the old buffer.**
- Where: Task 2 Step 10.
- Problem: `metal/raytracing.rs` `record_build_tlas` checks `sizes.buildScratchBufferSize > state.scratch.length()`. Once scratch comes from the arena, `state.scratch` goes away, and the plan does not say to replace this check.
- Fix: name it explicitly. The check is replaced by the region size, and `TlasState.scratch` goes.

**m-7. Task 4 names the wrong callers, and `check_slot` lacks mesh knowledge.**
- Where: line 3022, and `check_slot` at line 3021.
- Problems:
  - `bind_all`'s callers are `prepare` and `encode_draw` in `metal/rasterizer.rs`, not `metal/command_list.rs`.
  - `check_slot(class, index, r, bindless)` is a free function with no mesh parameter, so it needs one.
  - Its bindless branch also rejects `MetalAccel` separately.
- Fix: name the real callers, add the `mesh: bool` parameter, and say what happens to the bindless rejection (keep it).

**m-8. Vulkan has no `settle`.**
- Where: line 2513.
- Problem: `CommandListImpl::settle` has a default implementation, and Vulkan does not override it. "Call `flush_builds` in `settle`" means adding an override. That is harmless, but the plan reads as if the function exists. Line 2325 has the same issue for `emit`'s name on D3D12; there it is correct (`emit` exists).
- Fix: say "add a `settle` override" for Vulkan.

**m-9. The L gate never runs `scratch_cap` under validation.**
- Where: lines 93–100.
- Problem: W2 gains `--test scratch_cap` from Task 2 on, but L's debug line does not.
- Fix: add the same note to L.

**m-10. Barrier-count documentation.**
- Problem: `CommandList::barrier_count` is documented as counting on Vulkan and D3D12 only ("others 0"), but Metal counts encoder splits, and the plan's tests assert 1 on Metal.
- Fix: Task 7 should update the doc comment.

**m-11. Python keywords placed before `device`.**
- Where: lines 3706 and 3718.
- Problem: spec §5 says existing calls keep their signatures. Inserting `descs`/`prefer`/`allow_update` before `device` breaks callers who pass `device` positionally (`BLAS(..., aabb_stride, device)`, `TLAS(instances, max_instances, device)`).
- Fix: append the new keywords after `device`.

**m-12. Task 6 is wrong about AABBs.**
- Where: line 3781.
- Problem: it says "wgpu 30 has no AABB geometry", but wgpu-types 30 has `BlasAABBGeometrySizeDescriptor` and AABB build entries.
- Fix: correct the claim, or drop the detail until Task 6 is scheduled.

**m-13. Python is briefly out of step with C.**
- Where: Task 5, Steps 3 to 6.
- Problem: after Step 3 changes `compushady_command_list_build_tlas`, `_native.py`'s old argtypes call it with missing arguments until Step 6. Calling it then reads garbage for the new pointer.
- Fix: none needed if no test runs in between. Say so, or move the argtypes change into Step 3.

**m-14. Possible Vulkan sync-validation noise.**
- Problem: pooled scratch is reused across submissions, guarded by a host-side fence check. Sync validation may not see that host wait and could report a WAW hazard on reuse.
- Fix: if W2 shows it, add a full memory barrier when a list first touches a reused chunk. Add a note in Task 2 to watch for it.
