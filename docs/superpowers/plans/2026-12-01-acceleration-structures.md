# Acceleration Structures on Command Lists Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create BLASes and TLASes from counts and formats, then build or update them inside command lists: batched builds with no barriers between independent ones, scratch memory from a per-list pool, `BuildMode::Update` refits, geometry and instance flags, the `F16x4`/`Snorm16x4` vertex formats, `U16` and absent indices, an index offset, and ray queries in Metal rasterizers. Today's `create_blas`, `create_tlas` and `Tlas::build` keep working unchanged.

**Architecture:**
- A new core module `accel.rs` holds the public descriptions (`BlasDesc`, `GeometryDesc`, `TlasDesc`, flags, `BuildMode`), `Blas`/`Tlas`/`BlasGeometry`/`TlasInstance` (moved out of `lib.rs`), the pure checks of builds and updates, and the record of each structure's last build (in the list while recording, on the structure once submitted).
- Backends size a structure at creation from its description (no buffers), remember its geometry descriptions and flags, and read buffers only when a build is recorded.
- A new core module `scratch.rs` holds the pure allocator (`Arena`: distinct regions up to the list cap, then reuse after a barrier), the device pool of free chunks (`Pool`, each chunk waiting for its list's fence) and the per-list helper (`ListScratch`). Each native backend owns the chunk memory.
- The tracker is unchanged: each BLAS is its own key, so independent builds record no barriers; Vulkan merges identical memory barriers of one call and batches consecutive builds into one `vkCmdBuildAccelerationStructuresKHR`.
- Metal rasterizers bind TLASes at the buffer slots SPIRV-Cross already gives them, and make the referenced BLASes resident for the vertex and fragment stages. Metal's emulated `RayTracer` learns to run any-hit shaders on non-opaque triangles.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), windows 0.62 (D3D12/DXR 1.1), ash 0.38 (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`), objc2-metal 0.3.2, wgpu 30 (only if Q1 is overruled), DXC 1.9.2609, spirv-cross2 0.7, ctypes (Python).

**Spec:** `docs/superpowers/specs/2026-11-28-ray-tracing-design.md`. Read it in full first; it is binding. It builds on step 1, `docs/superpowers/specs/2026-11-28-command-lists-design.md` (command lists, the tracker, `build_tlas`); read its §3–§6 too.

**Depends on:** steps 1–3 and 5, all merged on `main` (`0635072`). The C API already has the `compushady_` prefix and `compushady_command_list_build_tlas`.

## Open questions (with the recommended answers this plan follows)

The user ruled on Q1 on 2026-12-01; the other answers stand as recommended, and the controller confirms them before Task 1. The spec's "Errata (2026-12-01)" section records every departure these answers make from the spec.

- **Q1. wgpu (spec §4.4, §7 "wgpu runs tests 1, 2, 5 and 8").** The premise "wgpu's API maps directly" does not hold for compushady's wgpu backend:
  - it has no ray tracing at all today (`Capabilities::raytracing` is false, `Op::BuildTlas`/`BuildBlas`/`DispatchRays` return `Error::Unsupported("ray tracing on wgpu")`, there is no `create_blas`/`create_tlas`, and no acceleration-structure binding type);
  - its shaders are DXC SPIR-V read by naga's SPIR-V front end, which has no ray-query support at all (naga 30 `front/spv` knows no `OpTypeAccelerationStructure` or `OpRayQuery*`), so the HLSL of every test, old and new, cannot run there: only WGSL could;
  - wgpu 30 implements `PreferUpdate` as a full rebuild (`wgpu-core` logs "only rebuild is implemented"), exposes no instance flags, and needs `ExperimentalFeatures::enabled()` plus `Features::EXPERIMENTAL_RAY_QUERY`;
  - turning `raytracing` on for wgpu would make the existing HLSL ray tracing tests (spec test 8) fail there unless they are edited to skip wgpu, which §7.8 ("pass unchanged") forbids.

  **User ruling (2026-12-01): wgpu stays `Error::Unsupported` for ray tracing in this step** (every acceleration structure call, as today); wgpu ray tracing becomes its own step with WGSL-only ray queries. This defers spec §4.4 and the wgpu parts of §5 and §7 ("wgpu runs tests 1, 2, 5 and 8"): see the spec's errata. **Task 6 is deferred and is not executed.**
- **Q2. `IndexFormat` (spec §3.1).** `compushady::IndexFormat { U16, U32 }` already exists (render passes, `set_index_buffer`), so the spec's `IndexFormat { U32, U16, None }` would clash. **Recommended:** reuse the existing type and write `index_format: Option<IndexFormat>` in `GeometryDesc::Triangles` (`None` = no index buffer). C and Python keep a three-value code (`0` U32, `1` U16, `2` none).
- **Q3. Vulkan front face (spec §4.2 "Front face").** The spec says Vulkan's default front face is the opposite of D3D12's and asks the core to map `front_ccw` per backend. The evidence says they are the same: `VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR` is an alias of `..._TRIANGLE_FRONT_COUNTERCLOCKWISE_BIT_KHR` (bit `0x2`, the same bit as D3D12's `TRIANGLE_FRONT_COUNTERCLOCKWISE`), and vkd3d-proton passes D3D12 instance descriptors to Vulkan unchanged. **Recommended:** map `front_ccw` to `TRIANGLE_FLIP_FACING` on Vulkan (no inversion); test 4 is the arbiter. If test 4 shows a difference on Vulkan, invert the mapping in `vulkan/raytracing.rs` `instance_flags` and say so in the task report. The spec's goal ("both report the same facing for the same triangles") is what the test checks.
- **Q4. C structs (spec §5 C).** `CompushadyTlasInstance` and `CompushadyBlasGeometry` don't exist: the C API passes instances as parallel arrays and BLAS geometry as arguments. **Recommended:** `compushady_command_list_build_tlas` gains a `flags` array (`const uint32_t*`, NULL = none) and `mode`, in place (step 1 is unreleased); `compushady_tlas_build` and `compushady_device_create_blas_triangles`/`_aabbs` keep their arguments (index offset 0, default flags); the new `compushady_command_list_build_blas` takes a new `CompushadyBlasGeometry` struct array that has `index_offset`; `compushady_device_create_blas_with`/`_tlas_with` take new `CompushadyBlasDesc`/`CompushadyTlasDesc` structs.
- **Q5. JS (spec §5, §7.9).** There is no ray tracing on WebGPU: `js/compushady.js` says so and has no `buildTlas`. **Recommended:** no JS change in this step (as the user's 2026-11-29 ruling deferring JS); the wasm crate must still build with 0 warnings. This defers the JS parts of §5 and §7 test 9: see the spec's errata.
- **Q6. Updates after a build in another, unsubmitted list (spec §3.2).** An update must be checked against the counts of the build it refits; a build in a list not yet submitted is not visible when the update is recorded. **Recommended:** an update needs a build recorded earlier in its own list, or submitted before it is recorded; otherwise `Error::Value` at record time. An update that relied on a submitted build is checked again at submit (another list may have rebuilt the structure with other counts in between).
- **Q7. `COMPUSHADY_SCRATCH_CAP` (spec §3.3).** **Recommended:** read at every `create_command_list` (an environment read per list is negligible), so test 7 can set it after it has measured the build sizes. Test 7 lives in its own test binary, `tests/scratch_cap.rs`, with one test, so `set_var` races nothing.
- **Q8. Mesh pipelines on Metal (spec §4.3).** `MTLRenderCommandEncoder` has `setVertexAccelerationStructure` and `setFragmentAccelerationStructure` but no object or mesh variant (objc2-metal 0.3.2). **Recommended:** a mesh `Rasterizer` with an acceleration structure bound is `Error::Unsupported` on Metal; vertex/fragment pipelines get ray queries.
- **Q9. Metal's emulated `RayTracer` and non-opaque triangles.** `rt_emulation.rs`'s traversal loop `continue`s past every non-procedural candidate, so on Metal a non-opaque triangle is never committed and its any-hit shader never runs. Test 3 and 4's pipeline parts need it. **Recommended:** Task 1 adds non-opaque triangle candidates to the emulation (any-hit, then commit unless `IgnoreHit()`).
- **Q10. Python shape (spec §5).** **Recommended:** the native device object (`compushady.get_current_device()`) gets `create_blas_with(geometry, prefer=0, allow_update=False)` and `create_tlas(max_instances, prefer=0, allow_update=False)` as the spec words them; the public layer follows its class style: `BLAS(descs=[GeometryDesc...], prefer=..., allow_update=...)` creates an unbuilt BLAS, `BLAS.build(geometry, mode=...)`, `TLAS(..., prefer=..., allow_update=...)`, `TLAS.update(instances)`, `TLASInstance(..., flags=...)`, `CommandList.build_blas(blas, geometry, mode=...)`, `CommandList.build_tlas(tlas, instances, mode=...)`.
- **Q11. Validation beyond the spec's list.** **Recommended (compushady's own rules, stricter than the APIs):** a triangle `vertex_stride` must be a multiple of the vertex component size; an AABB stride must be a multiple of 8 (that part is a D3D12 and Vulkan requirement) and at least 24 (the size of one box, and wgpu's minimum). Both are `Error::Value` at record time.
- **Q12. What `create_blas` keeps (spec §8).** Today triangles are opaque and boxes are not (D3D12 `FLAG_NONE`, Vulkan no `OPAQUE` bit, Metal `setOpaque(false)`). **Recommended:** the `create_blas` shorthand describes triangles with `GeometryFlags::default()` (opaque) and boxes with `opaque: false`, so the existing procedural any-hit test keeps its behaviour.

## Global Constraints

- **Worktree and git:**
  - Work only in `C:\Users\rober\compushady-accel` (branch `acceleration-structures`, cut from `main` `0635072`). Never touch `C:\Users\rober\compushady` (`main`, with the user's untracked files) or any other `compushady-*` worktree.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first. Never a bare `git commit`, `git add -A` or `git stash`.
  - Short, human commit messages, no trailers (no `Co-Authored-By`).
  - Never run `cargo fmt` (it reformats whole files); keep the surrounding style by hand (long lines, as the files have them).
  - Never push.
  - Committed text (code, comments, docs, commit messages) never names a simulator or the renderer this work is for; say "a renderer" if needed.
- **Windows builds:** `CARGO_TARGET_DIR=X:/cs-accel-target` (R: and C: are full), `CARGO_INCREMENTAL=0`, one cargo job at a time, `-j 8`.
- **GPU check:** before each local GPU run, read `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits`. Run only with at least 2048 MiB free and under 30% utilisation. If busier, check again every 30 s for at most 10 minutes, then run anyway and say so in the report. Never wait for "no cargo running" (other projects build all the time). Bound every background wait (`timeout`).
- **Platforms** (all three, every task):
  - Windows: D3D12, Vulkan, wgpu over DX12 and over Vulkan (`WGPU_BACKEND=dx12|vulkan`).
  - Linux: `ssh roberto@192.168.173.111`, Vulkan and wgpu, sources in `/var/tmp/roberto-br/compushady-accel`, Python `/var/tmp/roberto-br/cmdlist-venv/bin/python`. Never WSL.
  - Mac: `ssh roberta@192.168.173.5`, Metal, Vulkan (MoltenVK) and wgpu, sources in `~/compushady-accel`; every remote command starts with `. ~/.cargo/env`.
- **Copying sources** (Linux shown; Mac the same with its host and directory):

  ```bash
  git -c core.autocrlf=false archive HEAD | ssh roberto@192.168.173.111 "rm -rf /var/tmp/roberto-br/compushady-accel && mkdir -p /var/tmp/roberto-br/compushady-accel && tar -x -C /var/tmp/roberto-br/compushady-accel && cd /var/tmp/roberto-br/compushady-accel && find . -exec touch {} +"
  ```

  The archive is of `HEAD`: commit first (the gate runs after the task's commit step on the remotes, or archive a temporary commit — never ship uncommitted work by other means). Without the `touch`, cargo reuses stale objects.
- **Tests that create devices** use the debug-aware `devices()` of `tests/command_list.rs` and the `clean(&device)` of `tests/raytracing.rs` (copied into each new test file; both are in Task 1's `tests/accel.rs`). Skips print `println!("skipped: …")`. Rust suites run with `-- --test-threads=1`.
- **Validation runs:** every task that touches barriers, builds or feature enabling also runs `COMPUSHADY_TEST_DEBUG=1` on D3D12 and Vulkan (gate line W2). Validation VUIDs and D3D12 errors are how barrier and scratch bugs show; `clean(&device)` fails the test on them.
- **The full gate.** Every task ends with it; its last step names it. A task may skip a platform only when it changes no code compiled there, and then says so. Write the per-backend counts into the task report and compare them with Task 1's baseline.
  - **W (Windows, Git Bash),** GPU check before each GPU line:

    ```bash
    cd /c/Users/rober/compushady-accel
    export CARGO_TARGET_DIR=X:/cs-accel-target CARGO_INCREMENTAL=0
    for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    cargo test -j 8 -p compushady-capi -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"
    cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    export COMPUSHADY_NATIVE_LIB=X:/cs-accel-target/release/compushady_native.dll
    export COMPUSHADY_DXC_PATH="$(dirname "$(find X:/cs-accel-target -name dxcompiler.dll | head -1)")"
    cd test
    for b in d3d12 vulkan; do COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_BACKEND=wgpu PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done
    cd ..
    ```

  - **W2 (Windows, validation):**

    ```bash
    for b in d3d12 vulkan; do COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --test accel --test command_list --test raytracing -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done
    ```

    From Task 2 on add `--test scratch_cap` (here and in L's `COMPUSHADY_TEST_DEBUG` line).
  - **WASM (Windows):** `cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm 2>&1 | grep -cE "^warning"` prints `0`. The wasm crate builds compushady with only `wgpu` and `naga`, so it catches code that assumes a native backend (and dead code in the new core modules).
  - **L (Linux),** after a fresh copy (from Task 2 on, its `COMPUSHADY_TEST_DEBUG` line also gets `--test scratch_cap`):

    ```bash
    ssh roberto@192.168.173.111 'cd /var/tmp/roberto-br/compushady-accel && export CARGO_INCREMENTAL=0 &&
      for b in vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked"; done &&
      COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --test accel --test command_list --test raytracing -- --test-threads=1 2>&1 | grep -E "^test result|FAILED|panicked";
      cargo test -j 8 -p compushady-capi -- --test-threads=1 2>&1 | grep -E "^test result|FAILED"; cargo build -j 8 --release -p compushady-capi &&
      cd test && for b in vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.so COMPUSHADY_BACKEND=$b PYTHONPATH=../python /var/tmp/roberto-br/cmdlist-venv/bin/python -m unittest 2>&1 | tail -3; done'
    ```

  - **M (Mac),** after a fresh copy, the same as L with `. ~/.cargo/env &&` first, `for b in metal vulkan wgpu` for Rust and Python, `libcompushady_native.dylib`, `python3`, and `export COMPUSHADY_DXC_PATH="$(find target -type d -name macos-universal | head -1)"` before the Python loop. No `COMPUSHADY_TEST_DEBUG` line on the Mac.
  - **Known Python baseline failures (not regressions):** wgpu `errors=18` on Windows (both `WGPU_BACKEND`s) and Linux, `errors=13` on the Mac; Mac Vulkan 1 failure (`test_bindless`); Mac Metal an occasional `errors=3` flake that passes on rerun. Task 1 records the fresh baseline; later tasks compare with it.
- **Compatibility (spec §8):**
  - `Device::create_blas(&[BlasGeometry])` still builds at once (triangles opaque, boxes not, fast trace); `Device::create_tlas(max_instances)`, `Tlas::build(&[TlasInstance])` and `TlasInstance::new` behave as today.
  - The source break is exactly: `BlasGeometry::Triangles` gains `index_offset` (struct literals add `index_offset: 0`), `TlasInstance` gains `flags` (literals add `flags: InstanceFlags::default()`; `..TlasInstance::new(..)` needs nothing) and `CommandList::build_tlas` gains `mode`.
  - The existing ray tracing tests (`tests/raytracing.rs`, `tests/command_list.rs` `tlas_build_feeds_ray_query_and_dispatch_rays`, `tests/compile_options.rs`, `test/test_raytracing.py`, `test/test_command_list.py`) pass with only those mechanical edits.
- **Constants (C and Python):** geometry kind `0` triangles, `1` boxes; vertex format `0` F32x3, `1` F16x4, `2` Snorm16x4; index format `0` U32, `1` U16, `2` none; geometry flags `1` non-opaque, `2` no duplicate any-hit (zero = the defaults); prefer `0` fast trace, `1` fast build; mode `0` build, `1` update; instance flags `1` no cull, `2` front CCW, `4` force opaque, `8` force non-opaque (the D3D12, Vulkan and Metal bit values).
- **Lessons from steps 1–5:**
  - Find code by symbol (`fn record_build_blas`, `Op::BuildTlas`, `def build_tlas`), never by line number.
  - Check every signature this plan cites against the code before calling it. If the plan names something that doesn't exist, the code wins: adapt and say so in the report.
  - Every test asserts only what its input can produce. Never weaken an assertion to make a test pass; if the input can't produce what the spec asks, stop and report.
  - RADV can't run a ray query inside a loop that `continue`s: test shaders use `while (q.Proceed()) { if (...) ... }`, no `continue`.
  - Metal compiles only on the Mac: write Metal code carefully, then fix it on the Mac in the same task.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/accel.rs` (new) | Public descriptions and flags; `Blas`, `Tlas`, `BlasGeometry`, `TlasInstance` (moved from `lib.rs`); `Device::create_blas_with`/`create_tlas_with` and the shorthands; `Blas::build`, `Tlas::build`/`update`; pure checks (`check_blas_desc`, `check_geometry`, `check_instance_flags`, `check_update`); build records (`AccelState`, `Built`, `AccelList`, `SubmitCheck`). Unit tests. |
| `crates/compushady/src/scratch.rs` (new) | `cap()`, `Arena`, `Pool`, `ListScratch`. Pure, unit-tested. |
| `crates/compushady/src/lib.rs` | `mod accel; mod scratch;`, re-exports; the moved items leave. |
| `crates/compushady/src/command_list.rs` | `build_blas` (public), `build_tlas(.., mode)`, the `accel` record, submit-time checks, `scratch_bytes()`. |
| `crates/compushady/src/backend/mod.rs` | `DeviceImpl::create_blas(&BlasDesc)`/`create_tlas(&TlasDesc)`, `BlasGeometryImpl::Triangles.index_offset`, `TlasInstanceImpl.flags`, `Op::Build*.mode`, `ResourceImpl::scratch_sizes`, `CommandListImpl::debug_scratch_bytes`. |
| `crates/compushady/src/backend/d3d12/{raytracing,command_list,mod}.rs` | Sizing from descriptions, formats, flags, index offset, updates, pooled scratch. |
| `crates/compushady/src/backend/vulkan/{raytracing,command_list,mod}.rs` | The same, plus batched builds and merged memory barriers. |
| `crates/compushady/src/backend/metal/{raytracing,command_list,mod,rasterizer}.rs` | The same, plus TLASes in rasterizers. |
| `crates/compushady/src/shaders/rt_emulation.rs` | Any-hit on non-opaque triangles in the emulated `RayTracer` (Metal). |
| `crates/compushady/src/backend/wgpu/*` | Unchanged: Task 6 is deferred by the user's ruling on Q1 and not executed. |
| `crates/compushady/tests/accel.rs` (new), `tests/scratch_cap.rs` (new) | Spec §7 tests 1–7. |
| `crates/compushady/tests/{raytracing,command_list,compile_options}.rs` | Mechanical edits only (§8). |
| `crates/compushady-capi/src/lib.rs` | New structs and functions, `build_tlas` flags and mode. |
| `python/compushady/{_native,__init__}.py` | ctypes declarations; `GeometryDesc`, `TriangleGeometry`, `AabbGeometry`, constants, new keywords. |
| `test/test_accel.py` (new), `test/test_capi.py` | Python mirrors of tests 1, 5, 6; C coverage of `build_blas` and an update. |
| `README.md`, `crates/compushady/README.md` | Docs (Task 7). |

The tests in `tests/accel.rs` grow task by task. Backends that can't do a feature yet are not an issue: each task completes its feature on D3D12, Vulkan and Metal at once.

---

### Task 1: Descriptions, validation, formats and flags

Structures are created from descriptions and built by command lists; every format and flag of spec §3.1 works on D3D12, Vulkan and Metal. Scratch stays per build as today (Task 2 pools it); `BuildMode::Update` is refused with `Error::Unsupported` (Task 3 implements it).

**Files:**
- Create: `crates/compushady/src/accel.rs`, `crates/compushady/tests/accel.rs`, `crates/compushady/tests/accel_common/mod.rs`
- Modify: `crates/compushady/src/lib.rs` (the block from `pub enum BlasGeometry` to the `impl Device { create_blas, create_tlas }` after `impl Tlas` moves out; `fn new_blas` goes)
- Modify: `crates/compushady/src/command_list.rs` (`struct CommandList`, its constructor in `create_command_list`, `fn submit_with`, `fn build_tlas`, the crate-private `fn build_blas`)
- Modify: `crates/compushady/src/backend/mod.rs` (`DeviceImpl::create_blas`/`create_tlas`, `BlasGeometryImpl`, `TlasInstanceImpl`)
- Modify: `crates/compushady/src/backend/d3d12/{raytracing.rs,mod.rs}`, `backend/vulkan/{raytracing.rs,mod.rs}`, `backend/metal/{raytracing.rs,mod.rs}`
- Modify: `crates/compushady/src/shaders/rt_emulation.rs` (`cs_rt_TraceRay` in the prelude, `fn emulation_hlsl`)
- Modify (mechanical, §8): `crates/compushady/tests/{raytracing.rs,command_list.rs,compile_options.rs}`, `crates/compushady-capi/src/lib.rs`

**Interfaces:**
- Consumes: step 1's `CommandList` internals (`usable`, `not_in_pass`, `check_device`, `touch`, `resource_use`, `run`), `Access::{AccelWrite, AccelRead, ShaderRead}`, `Stages::ACCEL_BUILD`, `Device::{track, new_resource, one_shot, finish, submit}`, `KeyMap`, `TrackGuard`.
- Produces (public, re-exported from `lib.rs`): `BuildPreference`, `AccelFlags`, `VertexFormat`, `GeometryFlags`, `GeometryDesc`, `BlasDesc<'a>`, `TlasDesc`, `InstanceFlags`, `BuildMode`, `Blas`, `Tlas`, `BlasGeometry` (with `index_offset`), `TlasInstance` (with `flags`).
  - `Device::create_blas_with(&self, &BlasDesc<'_>) -> Result<Blas>`, `Device::create_tlas_with(&self, &TlasDesc) -> Result<Tlas>`
  - `Blas::build(&self, &[BlasGeometry<'_>], BuildMode) -> Result<()>`, `Tlas::update(&self, &[TlasInstance<'_>]) -> Result<()>`
  - `CommandList::build_blas(&mut self, &Blas, &[BlasGeometry<'_>], BuildMode) -> Result<()>`, `CommandList::build_tlas(&mut self, &Tlas, &[TlasInstance<'_>], BuildMode) -> Result<()>`
- Produces (crate): `accel::{AccelState, AccelKind, Built, Shape, InputShape, AccelList, check_blas_desc, check_inputs, check_instance_flags, blas_geometry_impl}`; `AccelList::{last_build, record, require_built, check_submit, commit}`.
- Produces (backend): `DeviceImpl::create_blas(&self, desc: &BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>>`, `DeviceImpl::create_tlas(&self, desc: &TlasDesc) -> Result<Arc<dyn ResourceImpl>>`; `BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }`; `TlasInstanceImpl { blas, transform, id, mask, hit_group, flags: InstanceFlags }` (replaces `opaque`). Per backend: `vertex_format`, `geometry_flags`, `build_flags(AccelFlags)`, `instance_flags(InstanceFlags)` (Metal: `usage`, `instance_options`).

- [ ] **Step 1: Record the baseline**

Run the full gate (W, W2 without `--test accel`, WASM, L and M without `--test accel`) on the unchanged branch, after the GPU check. Write each backend's `test result` lines and the Python totals into the task report: every later task compares with them.

- [ ] **Step 2: Write the pure unit tests of `accel.rs`**

Create `crates/compushady/src/accel.rs` holding only this test module for now (Step 4 adds the code above it):

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn tri(vf: VertexFormat, index_format: Option<IndexFormat>) -> GeometryDesc {
        GeometryDesc::Triangles { vertex_format: vf, max_vertices: 6, index_format, max_indices: 6, flags: GeometryFlags::default() }
    }

    fn tri_input(vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<(u64, u32)>) -> InputShape {
        InputShape::Triangles { vertex_offset, vertex_stride, vertex_count, indices }
    }

    #[test]
    fn geometry_flags_default_to_opaque() {
        assert_eq!(GeometryFlags::default(), GeometryFlags { opaque: true, no_duplicate_any_hit: false });
    }

    #[test]
    fn descriptions_need_geometry() {
        assert!(check_blas_desc(&[]).is_err());
        assert!(check_blas_desc(&[tri(VertexFormat::F32x3, None)]).is_ok());
        assert!(check_blas_desc(&[GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 0, index_format: None, max_indices: 0, flags: GeometryFlags::default() }]).is_err());
        assert!(check_blas_desc(&[GeometryDesc::Aabbs { max_count: 0, flags: GeometryFlags::default() }]).is_err());
    }

    #[test]
    fn geometry_matches_description() {
        let descs = [tri(VertexFormat::F32x3, Some(IndexFormat::U32))];
        assert_eq!(check_inputs(&descs, &[tri_input(0, 12, 6, Some((0, 6)))]).unwrap(), vec![Shape::Triangles { vertices: 6, indices: 6 }]);
        // counts within the maximums
        assert!(check_inputs(&descs, &[tri_input(0, 12, 7, Some((0, 6)))]).is_err());
        assert!(check_inputs(&descs, &[tri_input(0, 12, 6, Some((0, 9)))]).is_err());
        // indices present exactly when the format says so
        assert!(check_inputs(&descs, &[tri_input(0, 12, 6, None)]).is_err());
        assert!(check_inputs(&[tri(VertexFormat::F32x3, None)], &[tri_input(0, 12, 6, Some((0, 6)))]).is_err());
        // as many geometries, of the same kinds
        assert!(check_inputs(&descs, &[]).is_err());
        assert!(check_inputs(&descs, &[InputShape::Aabbs { offset: 0, stride: 24, count: 1 }]).is_err());
        // whole triangles only
        assert!(check_inputs(&descs, &[tri_input(0, 12, 6, Some((0, 4)))]).is_err());
        assert!(check_inputs(&[tri(VertexFormat::F32x3, None)], &[tri_input(0, 12, 5, None)]).is_err());
    }

    #[test]
    fn offsets_and_strides_are_aligned() {
        let f32s = [tri(VertexFormat::F32x3, Some(IndexFormat::U16))];
        assert!(check_inputs(&f32s, &[tri_input(4, 12, 3, Some((2, 3)))]).is_ok());
        assert!(check_inputs(&f32s, &[tri_input(2, 12, 3, Some((2, 3)))]).is_err(), "vertex offset to 4");
        assert!(check_inputs(&f32s, &[tri_input(0, 12, 3, Some((1, 3)))]).is_err(), "index offset to 2");
        assert!(check_inputs(&f32s, &[tri_input(0, 14, 3, Some((0, 3)))]).is_err(), "stride a multiple of 4");
        let halfs = [tri(VertexFormat::F16x4, Some(IndexFormat::U32))];
        assert!(check_inputs(&halfs, &[tri_input(2, 8, 3, Some((4, 3)))]).is_ok());
        assert!(check_inputs(&halfs, &[tri_input(0, 8, 3, Some((2, 3)))]).is_err(), "index offset to 4");
        let boxes = [GeometryDesc::Aabbs { max_count: 2, flags: GeometryFlags::default() }];
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 8, stride: 24, count: 2 }]).is_ok());
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 4, stride: 24, count: 2 }]).is_err(), "AABB offset to 8");
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 0, stride: 28, count: 2 }]).is_err(), "AABB stride a multiple of 8");
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 0, stride: 16, count: 2 }]).is_err(), "AABB stride at least 24");
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 0, stride: 24, count: 3 }]).is_err());
    }

    #[test]
    fn opposite_instance_flags_are_an_error() {
        assert!(check_instance_flags(InstanceFlags { force_opaque: true, ..Default::default() }).is_ok());
        assert!(check_instance_flags(InstanceFlags { force_opaque: true, force_non_opaque: true, ..Default::default() }).is_err());
    }

    #[test]
    fn builds_are_required_before_use() {
        let state = Arc::new(AccelState::new(AccelKind::Blas(vec![tri(VertexFormat::F32x3, None)]), AccelFlags::default()));
        let built = || Built::Blas(vec![Shape::Triangles { vertices: 3, indices: 0 }]);
        // never built: a TLAS referencing it fails at submit
        let mut list = AccelList::default();
        list.require_built(&state);
        assert!(list.check_submit().is_err());
        // built after the reference, in the same list: still too late
        let mut list = AccelList::default();
        list.require_built(&state);
        list.record(&state, built());
        assert!(list.check_submit().is_err());
        // built before the reference, in the same list
        let mut list = AccelList::default();
        list.record(&state, built());
        list.require_built(&state);
        assert!(list.check_submit().is_ok());
        list.commit();
        assert_eq!(*state.submitted.lock().unwrap(), Some(built()));
        // built by a submitted list
        let mut later = AccelList::default();
        later.require_built(&state);
        assert!(later.check_submit().is_ok());
    }
}
```

- [ ] **Step 3: Run the unit tests to see them fail**

Add `mod accel;` after `mod error;` in `crates/compushady/src/lib.rs`.

Run: `cargo test -j 8 -p compushady --lib accel:: 2>&1 | tail -5`
Expected: compile errors (`GeometryDesc`, `check_blas_desc`, `check_inputs`, `AccelList` not found).

- [ ] **Step 4: Write the descriptions, checks and records**

Put the code below above the test module in `crates/compushady/src/accel.rs`. Delete the old `BlasGeometry`, `blas_geometry_impl`, `Blas`, `TlasInstance`, `Tlas` and `impl Device { create_blas, create_tlas }` from `lib.rs`, and `fn new_blas` (`create_blas_with` replaces it). Add to `lib.rs`'s re-exports:

```rust
pub use accel::{AccelFlags, Blas, BlasDesc, BlasGeometry, BuildMode, BuildPreference, GeometryDesc, GeometryFlags, InstanceFlags, Tlas, TlasDesc, TlasInstance, VertexFormat};
```

`TrackGuard`, `resource_key` and `Device::track` stay in `lib.rs`; make them `pub(crate)` if they aren't. Fix the `use` paths of `KeyMap` and `TrackGuard` to wherever they live (the compiler says).

```rust
//! Acceleration structures: descriptions, the core checks of builds and updates, and the
//! record of each structure's last build (spec 2026-11-28-ray-tracing-design §3).
use std::sync::{Arc, Mutex, Weak};

use crate::backend::{self, ResourceImpl};
use crate::{Buffer, Device, Error, IndexFormat, KeyMap, Resource, Result, TrackGuard};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuildPreference {
    #[default]
    FastTrace,
    FastBuild,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccelFlags {
    pub prefer: BuildPreference,
    /// Allow `BuildMode::Update` (refits) of the structure.
    pub allow_update: bool,
}

/// Vertex positions of BLAS triangles. `F16x4` and `Snorm16x4`: the fourth component is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VertexFormat {
    #[default]
    F32x3,
    F16x4,
    Snorm16x4,
}

impl VertexFormat {
    /// Bytes of one component: vertex offsets and strides are multiples of it.
    pub fn component_size(self) -> u32 {
        match self {
            VertexFormat::F32x3 => 4,
            VertexFormat::F16x4 | VertexFormat::Snorm16x4 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryFlags {
    /// No any-hit: opaque geometry never produces `CANDIDATE_NON_OPAQUE_TRIANGLE`.
    pub opaque: bool,
    pub no_duplicate_any_hit: bool,
}

impl Default for GeometryFlags {
    fn default() -> Self {
        Self { opaque: true, no_duplicate_any_hit: false }
    }
}

/// The shape of one BLAS geometry, enough to size the BLAS; no buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryDesc {
    /// `index_format: None`: no index buffer, every three vertices are a triangle.
    Triangles { vertex_format: VertexFormat, max_vertices: u32, index_format: Option<IndexFormat>, max_indices: u32, flags: GeometryFlags },
    Aabbs { max_count: u32, flags: GeometryFlags },
}

pub struct BlasDesc<'a> {
    pub geometry: &'a [GeometryDesc],
    pub flags: AccelFlags,
}

pub struct TlasDesc {
    pub max_instances: u32,
    pub flags: AccelFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuildMode {
    #[default]
    Build,
    /// Refit a structure built with `allow_update`: same counts, same instance flags and BLASes.
    Update,
}

/// Instance flags override geometry flags. The default keeps the geometry's flags, culls back
/// faces only by ray flags, and uses the API's front face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InstanceFlags {
    pub force_opaque: bool,
    pub force_non_opaque: bool,
    /// Triangle facing culling disabled.
    pub no_cull: bool,
    /// Counter-clockwise triangles face front.
    pub front_ccw: bool,
}

/// Geometry of a [`Blas`] build; buffers live in GPU memory (`HeapType::Default`). Formats come
/// from the BLAS's [`GeometryDesc`].
pub enum BlasGeometry<'a> {
    /// `vertex_count` positions every `vertex_stride` bytes from `vertex_offset`; `indices` start
    /// at `index_offset` bytes (a multiple of the index size).
    Triangles { vertices: &'a Buffer, vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<&'a Buffer>, index_offset: u64, index_count: u32 },
    /// Procedural primitives: `count` boxes of 6 x f32 (min xyz, max xyz) every `stride` bytes.
    Aabbs { aabbs: &'a Buffer, offset: u64, stride: u32, count: u32 },
}

/// What the checks read of a `BlasGeometry` (no buffers, so the checks are unit-testable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputShape {
    Triangles { vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<(u64, u32)> },
    Aabbs { offset: u64, stride: u32, count: u32 },
}

impl BlasGeometry<'_> {
    pub(crate) fn input_shape(&self) -> InputShape {
        match *self {
            BlasGeometry::Triangles { vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count, .. } => {
                InputShape::Triangles { vertex_offset, vertex_stride, vertex_count, indices: indices.map(|_| (index_offset, index_count)) }
            }
            BlasGeometry::Aabbs { offset, stride, count, .. } => InputShape::Aabbs { offset, stride, count },
        }
    }
}

/// The counts of one geometry of a build: an update must repeat them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    Triangles { vertices: u32, indices: u32 },
    Aabbs { count: u32 },
}

/// A recorded build: what an update of the structure must match.
#[derive(Debug, Clone)]
pub(crate) enum Built {
    Blas(Vec<Shape>),
    /// Per instance: the BLAS and the instance flags. The `Weak` keeps the `AccelState`
    /// allocation alive, so a BLAS created after this one is dropped never compares equal to it
    /// (a bare address could be reused).
    Tlas(Vec<(Weak<AccelState>, InstanceFlags)>),
}

impl PartialEq for Built {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Built::Blas(a), Built::Blas(b)) => a == b,
            (Built::Tlas(a), Built::Tlas(b)) => a.len() == b.len() && a.iter().zip(b).all(|((x, f), (y, g))| Weak::ptr_eq(x, y) && f == g),
            _ => false,
        }
    }
}

pub(crate) enum AccelKind {
    Blas(Vec<GeometryDesc>),
    Tlas { max_instances: u32 },
}

/// The core side of a BLAS or TLAS: its description and its last submitted build.
pub(crate) struct AccelState {
    pub(crate) kind: AccelKind,
    pub(crate) flags: AccelFlags,
    /// Set at submit, under the device state lock (which orders submissions).
    pub(crate) submitted: Mutex<Option<Built>>,
}

impl AccelState {
    pub(crate) fn new(kind: AccelKind, flags: AccelFlags) -> Self {
        Self { kind, flags, submitted: Mutex::new(None) }
    }

    pub(crate) fn key(self: &Arc<Self>) -> usize {
        Arc::as_ptr(self) as usize
    }

    pub(crate) fn submitted(&self) -> Option<Built> {
        self.submitted.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// A check that needs the submitted state, run at submit.
pub(crate) enum SubmitCheck {
    /// A TLAS build referenced this BLAS before anything in the list built it.
    Built(Arc<AccelState>),
    /// An update was checked against this submitted build (Task 3).
    Same(Arc<AccelState>, Built),
}

/// The builds a command list recorded, and its submit-time checks.
#[derive(Default)]
pub(crate) struct AccelList {
    built: KeyMap<usize, (Arc<AccelState>, Built)>,
    checks: Vec<SubmitCheck>,
}

impl AccelList {
    /// `state`'s last build: recorded earlier in this list, else submitted.
    pub(crate) fn last_build(&self, state: &Arc<AccelState>) -> Option<Built> {
        match self.built.get(&state.key()) {
            Some((_, b)) => Some(b.clone()),
            None => state.submitted(),
        }
    }

    pub(crate) fn record(&mut self, state: &Arc<AccelState>, built: Built) {
        self.built.insert(state.key(), (state.clone(), built));
    }

    /// A TLAS build references `blas`: it must be built before (earlier in this list, or by a
    /// list submitted before this one).
    pub(crate) fn require_built(&mut self, blas: &Arc<AccelState>) {
        if self.last_build(blas).is_none() {
            self.checks.push(SubmitCheck::Built(blas.clone()));
        }
    }

    /// Run at submit under the device state lock, before the backend submit. A pending `Built`
    /// check is met only by a submitted build: a build later in this list comes too late.
    pub(crate) fn check_submit(&self) -> Result<()> {
        for c in &self.checks {
            match c {
                SubmitCheck::Built(s) => {
                    if s.submitted().is_none() {
                        return Err(Error::Value("a TLAS build references a BLAS that no earlier build has built".into()));
                    }
                }
                SubmitCheck::Same(s, b) => {
                    if s.submitted().as_ref() != Some(b) {
                        return Err(Error::Value("an update no longer matches the structure's last build: another list rebuilt it".into()));
                    }
                }
            }
        }
        Ok(())
    }

    /// Run at submit, once the backend accepted the list.
    pub(crate) fn commit(self) {
        for (_, (state, built)) in self.built {
            *state.submitted.lock().unwrap_or_else(|e| e.into_inner()) = Some(built);
        }
    }
}

pub(crate) fn check_blas_desc(geometry: &[GeometryDesc]) -> Result<()> {
    if geometry.is_empty() {
        return Err(Error::Value("a BLAS needs at least one geometry".into()));
    }
    for g in geometry {
        let empty = match *g {
            GeometryDesc::Triangles { max_vertices, .. } => max_vertices == 0,
            GeometryDesc::Aabbs { max_count, .. } => max_count == 0,
        };
        if empty {
            return Err(Error::Value("a BLAS geometry needs room for at least one primitive".into()));
        }
    }
    Ok(())
}

pub(crate) fn check_instance_flags(flags: InstanceFlags) -> Result<()> {
    if flags.force_opaque && flags.force_non_opaque {
        return Err(Error::Value("an instance cannot force both opaque and non-opaque".into()));
    }
    Ok(())
}

/// Check a build's inputs against the BLAS description (spec §3.2, Q11); returns its counts.
pub(crate) fn check_inputs(descs: &[GeometryDesc], inputs: &[InputShape]) -> Result<Vec<Shape>> {
    if descs.len() != inputs.len() {
        return Err(Error::Value(format!("{} geometries, the BLAS was created with {}", inputs.len(), descs.len())));
    }
    let bad = |what: String| Err(Error::Value(what));
    let mut shapes = Vec::with_capacity(inputs.len());
    for (i, (d, g)) in descs.iter().zip(inputs).enumerate() {
        match (*d, *g) {
            (GeometryDesc::Triangles { vertex_format, max_vertices, index_format, max_indices, .. }, InputShape::Triangles { vertex_offset, vertex_stride, vertex_count, indices }) => {
                let c = vertex_format.component_size();
                if vertex_offset % c as u64 != 0 || vertex_stride % c != 0 || vertex_stride == 0 {
                    return bad(format!("geometry {i}: vertex offset and stride must be multiples of {c} (stride non-zero)"));
                }
                if vertex_count > max_vertices {
                    return bad(format!("geometry {i}: {vertex_count} vertices, the BLAS holds at most {max_vertices}"));
                }
                let index_count = match (index_format, indices) {
                    (Some(f), Some((offset, count))) => {
                        if offset % f.size() != 0 {
                            return bad(format!("geometry {i}: the index offset must be a multiple of {}", f.size()));
                        }
                        if count > max_indices {
                            return bad(format!("geometry {i}: {count} indices, the BLAS holds at most {max_indices}"));
                        }
                        if count % 3 != 0 {
                            return bad(format!("geometry {i}: {count} indices are not whole triangles"));
                        }
                        count
                    }
                    (None, None) => {
                        if vertex_count % 3 != 0 {
                            return bad(format!("geometry {i}: {vertex_count} vertices without indices are not whole triangles"));
                        }
                        0
                    }
                    (Some(_), None) => return bad(format!("geometry {i}: the BLAS has an index format but the build has no indices")),
                    (None, Some(_)) => return bad(format!("geometry {i}: the BLAS has no index format but the build has indices")),
                };
                shapes.push(Shape::Triangles { vertices: vertex_count, indices: index_count });
            }
            (GeometryDesc::Aabbs { max_count, .. }, InputShape::Aabbs { offset, stride, count }) => {
                if offset % 8 != 0 {
                    return bad(format!("geometry {i}: the AABB offset must be a multiple of 8"));
                }
                if stride % 8 != 0 || stride < 24 {
                    return bad(format!("geometry {i}: the AABB stride must be a multiple of 8, at least 24"));
                }
                if count > max_count {
                    return bad(format!("geometry {i}: {count} boxes, the BLAS holds at most {max_count}"));
                }
                shapes.push(Shape::Aabbs { count });
            }
            _ => return bad(format!("geometry {i}: not the kind the BLAS was created with")),
        }
    }
    Ok(shapes)
}

/// The backend view of a build's geometry.
pub(crate) fn blas_geometry_impl<'a>(geometry: &[BlasGeometry<'a>]) -> Vec<backend::BlasGeometryImpl<'a>> {
    geometry
        .iter()
        .map(|g| match *g {
            BlasGeometry::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count } => backend::BlasGeometryImpl::Triangles {
                vertices: vertices.inner.as_ref(),
                vertex_offset,
                vertex_stride,
                vertex_count,
                indices: indices.map(|i| i.inner.as_ref()),
                index_offset,
                index_count,
            },
            BlasGeometry::Aabbs { aabbs, offset, stride, count } => backend::BlasGeometryImpl::Aabbs { aabbs: aabbs.inner.as_ref(), offset, stride, count },
        })
        .collect()
}

/// Bottom level acceleration structure. [`Device::create_blas_with`] creates it unbuilt;
/// command lists build and update it.
#[derive(Clone)]
pub struct Blas {
    pub(crate) inner: Arc<dyn ResourceImpl>,
    pub(crate) device: Device,
    pub(crate) state: Arc<AccelState>,
    _tracked: Arc<TrackGuard>,
}

impl Blas {
    /// Build (or update) in a one-operation list, and wait.
    pub fn build(&self, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()> {
        Device::finish(self.device.one_shot(|l| l.build_blas(self, geometry, mode))?)
    }

    pub(crate) fn descs(&self) -> &[GeometryDesc] {
        match &self.state.kind {
            AccelKind::Blas(d) => d,
            AccelKind::Tlas { .. } => unreachable!("a Blas has a BLAS state"),
        }
    }
}

/// An instance of a [`Blas`] in a [`Tlas`].
#[derive(Clone)]
pub struct TlasInstance<'a> {
    pub blas: &'a Blas,
    /// Row-major 3x4 object-to-world transform.
    pub transform: [[f32; 4]; 3],
    /// `InstanceID()` in shaders (24 bits).
    pub id: u32,
    /// Matched against the ray's instance mask.
    pub mask: u8,
    /// Offset of this instance's hit groups in a [`RayTracer`](crate::RayTracer)'s `hit_groups`
    /// (24 bits; ignored by inline ray queries).
    pub hit_group: u32,
    pub flags: InstanceFlags,
}

impl<'a> TlasInstance<'a> {
    pub const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    pub fn new(blas: &'a Blas, transform: [[f32; 4]; 3], id: u32) -> Self {
        Self { blas, transform, id, mask: 0xff, hit_group: 0, flags: InstanceFlags::default() }
    }
}

/// Top level acceleration structure: instances of BLASes. Bind it as an SRV
/// ([`Tlas::resource`]) and trace with `RayQuery` or a `RayTracer`.
#[derive(Clone)]
pub struct Tlas {
    pub(crate) resource: Resource,
    pub(crate) state: Arc<AccelState>,
    max_instances: u32,
}

impl Tlas {
    pub fn max_instances(&self) -> u32 {
        self.max_instances
    }

    /// The TLAS as a resource, to put in a pipeline's SRVs.
    pub fn resource(&self) -> &Resource {
        &self.resource
    }

    /// Build in a one-operation list, and wait.
    pub fn build(&self, instances: &[TlasInstance<'_>]) -> Result<()> {
        Device::finish(self.resource.device.one_shot(|l| l.build_tlas(self, instances, BuildMode::Build))?)
    }

    /// Update (refit) in a one-operation list, and wait: only transforms, ids, masks and hit
    /// groups may change.
    pub fn update(&self, instances: &[TlasInstance<'_>]) -> Result<()> {
        Device::finish(self.resource.device.one_shot(|l| l.build_tlas(self, instances, BuildMode::Update))?)
    }

    /// Check `instances` and convert them for the backend.
    pub(crate) fn instances_impl<'a>(&self, instances: &[TlasInstance<'a>]) -> Result<Vec<backend::TlasInstanceImpl<'a>>> {
        if instances.len() as u32 > self.max_instances {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {}", instances.len(), self.max_instances)));
        }
        for i in instances {
            check_instance_flags(i.flags)?;
        }
        Ok(instances
            .iter()
            .map(|i| backend::TlasInstanceImpl { blas: &i.blas.inner, transform: i.transform, id: i.id & 0xff_ffff, mask: i.mask, hit_group: i.hit_group & 0xff_ffff, flags: i.flags })
            .collect())
    }

    /// The record of a build from `instances` (an update must repeat it).
    pub(crate) fn built(instances: &[TlasInstance<'_>]) -> Built {
        Built::Tlas(instances.iter().map(|i| (Arc::downgrade(&i.blas.state), i.flags)).collect())
    }
}

impl Device {
    /// An unbuilt BLAS sized for `desc`; [`CommandList::build_blas`](crate::CommandList::build_blas)
    /// builds it.
    pub fn create_blas_with(&self, desc: &BlasDesc<'_>) -> Result<Blas> {
        check_blas_desc(desc.geometry)?;
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inner = self.inner.create_blas(desc)?;
        let tracked = self.track(&inner);
        Ok(Blas { inner, device: self.clone(), state: Arc::new(AccelState::new(AccelKind::Blas(desc.geometry.to_vec()), desc.flags)), _tracked: tracked })
    }

    /// An unbuilt TLAS for up to `desc.max_instances` instances.
    pub fn create_tlas_with(&self, desc: &TlasDesc) -> Result<Tlas> {
        if desc.max_instances == 0 {
            return Err(Error::Value("a TLAS needs room for at least one instance".into()));
        }
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        Ok(Tlas {
            resource: self.new_resource(self.inner.create_tlas(desc)?, None),
            state: Arc::new(AccelState::new(AccelKind::Tlas { max_instances: desc.max_instances }, desc.flags)),
            max_instances: desc.max_instances,
        })
    }

    /// A BLAS built now from `geometry` (spec §8): fast trace, no updates; triangles are F32x3,
    /// u32 indices, opaque; boxes are not opaque (Q12).
    pub fn create_blas(&self, geometry: &[BlasGeometry<'_>]) -> Result<Blas> {
        let descs: Vec<GeometryDesc> = geometry
            .iter()
            .map(|g| match *g {
                BlasGeometry::Triangles { vertex_count, indices, index_count, .. } => GeometryDesc::Triangles {
                    vertex_format: VertexFormat::F32x3,
                    max_vertices: vertex_count,
                    index_format: indices.map(|_| IndexFormat::U32),
                    max_indices: index_count,
                    flags: GeometryFlags::default(),
                },
                BlasGeometry::Aabbs { count, .. } => GeometryDesc::Aabbs { max_count: count, flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false } },
            })
            .collect();
        let blas = self.create_blas_with(&BlasDesc { geometry: &descs, flags: AccelFlags::default() })?;
        blas.build(geometry, BuildMode::Build)?;
        Ok(blas)
    }

    pub fn create_tlas(&self, max_instances: u32) -> Result<Tlas> {
        self.create_tlas_with(&TlasDesc { max_instances, flags: AccelFlags::default() })
    }
}
```

Two behaviour notes for the report:
- `create_blas` used to accept an index count, or a non-indexed vertex count, that isn't a multiple of three (the backends divided by 3). `check_inputs` now refuses both. The existing tests and front ends pass only whole triangles; if one doesn't, report it rather than loosening the check.
- `create_tlas_with` checks `raytracing` itself; wgpu's `DeviceImpl::create_tlas` default still returns `Unsupported` either way.

- [ ] **Step 5: Wire the command list**

In `crates/compushady/src/command_list.rs`:

1. `struct CommandList` gains `accel: crate::accel::AccelList,` (after `pass`); the constructor in `create_command_list` sets `accel: Default::default()`.
2. In `fn submit_with`, check before the backend submit and commit after it:

```rust
        prepare(&state, &mut list)?;
        list.accel.check_submit()?;
        let CommandList { inner, tracker, resources, heaps, keep: mut kept, accel, .. } = list;
        let fence = {
            let fix = state.fixups(&tracker);
            let resolved = resolve(&resources, &fix.barriers)?;
            let fence = inner.submit(&resolved, fix.full)?;
            state.commit(&tracker, fix.full);
            accel.commit();
            finish(&mut state);
            drop(state);
            fence
        };
```

3. Delete the crate-private `fn build_blas` (in the "Creation-time and present-time work" block) and replace `fn build_tlas` with these two public methods:

```rust
    /// Build (or update) `blas` from `geometry`, whose counts and offsets must fit the BLAS's
    /// description. Builds of different structures need no barrier between them.
    pub fn build_blas(&mut self, blas: &Blas, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_blas")?;
        self.check_device(&blas.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inputs: Vec<_> = geometry.iter().map(|g| g.input_shape()).collect();
        let built = Built::Blas(crate::accel::check_inputs(blas.descs(), &inputs)?);
        if mode == BuildMode::Update {
            return Err(Error::Unsupported("acceleration structure updates".into()));
        }
        let mut uses = Vec::new();
        self.touch(&mut uses, &blas.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        for g in geometry {
            let inputs = match *g {
                BlasGeometry::Triangles { vertices, indices, .. } => [Some(vertices), indices],
                BlasGeometry::Aabbs { aabbs, .. } => [Some(aabbs), None],
            };
            for r in inputs.into_iter().flatten() {
                self.check_device(&r.device)?;
                self.resource_use(&mut uses, r, Access::ShaderRead, Stages::ACCEL_BUILD)?;
            }
        }
        let list = crate::accel::blas_geometry_impl(geometry);
        self.run(&uses, false, Op::BuildBlas { blas: blas.inner.as_ref(), geometry: &list })?;
        self.accel.record(&blas.state, built);
        Ok(())
    }

    /// Build (or update) `tlas` from `instances`. Every referenced BLAS must be built earlier in
    /// this list or by a list submitted before this one (checked at submit).
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>], mode: BuildMode) -> Result<()> {
        self.usable()?;
        self.not_in_pass("build_tlas")?;
        self.check_device(&tlas.resource.device)?;
        if !self.device.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        for i in instances {
            self.check_device(&i.blas.device)?;
        }
        let list = tlas.instances_impl(instances)?;
        if mode == BuildMode::Update {
            return Err(Error::Unsupported("acceleration structure updates".into()));
        }
        let mut uses = Vec::new();
        self.touch(&mut uses, &tlas.resource.inner, Access::AccelWrite, Stages::ACCEL_BUILD);
        for i in instances {
            self.touch(&mut uses, &i.blas.inner, Access::AccelRead, Stages::ACCEL_BUILD);
        }
        self.run(&uses, false, Op::BuildTlas { tlas: tlas.resource.inner.as_ref(), instances: &list })?;
        for i in instances {
            self.accel.require_built(&i.blas.state);
        }
        self.accel.record(&tlas.state, Tlas::built(instances));
        Ok(())
    }
```

Import `crate::accel::Built` and `crate::{Blas, BlasGeometry, BuildMode, Tlas, TlasInstance}` as the compiler asks. The `check_device` on build inputs is new: it catches a buffer of another device.

- [ ] **Step 6: Change the backend interface**

In `crates/compushady/src/backend/mod.rs`, keep the existing error messages of the two defaults:

```rust
    fn create_blas(&self, _desc: &crate::BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>> {
        Err(Error::Unsupported("ray tracing on this backend".into()))
    }

    fn create_tlas(&self, _desc: &crate::TlasDesc) -> Result<Arc<dyn ResourceImpl>> {
        Err(Error::Unsupported("ray tracing on this backend".into()))
    }
```

```rust
/// Geometry of a bottom level acceleration structure build (buffers in GPU memory). Formats and
/// flags are the BLAS's: each backend keeps its `GeometryDesc`s from creation.
pub enum BlasGeometryImpl<'a> {
    Triangles { vertices: &'a dyn ResourceImpl, vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<&'a dyn ResourceImpl>, index_offset: u64, index_count: u32 },
    Aabbs { aabbs: &'a dyn ResourceImpl, offset: u64, stride: u32, count: u32 },
}

/// One instance of a TLAS build.
pub struct TlasInstanceImpl<'a> {
    pub blas: &'a Arc<dyn ResourceImpl>,
    /// Row-major 3x4 object-to-world transform.
    pub transform: [[f32; 4]; 3],
    /// `InstanceID()` in shaders (24 bits).
    pub id: u32,
    pub mask: u8,
    /// Hit group offset of the instance in a ray tracing pipeline's shader binding table.
    pub hit_group: u32,
    pub flags: crate::InstanceFlags,
}
```

- [ ] **Step 7: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib accel:: 2>&1 | grep -E "^test |test result"`
Expected: the six `accel::tests` pass. (The crate builds only once Steps 8–10 adapt the backends; do them first if the build fails on backend code.)

- [ ] **Step 8: D3D12 — size from descriptions; formats, flags, index offset**

In `crates/compushady/src/backend/d3d12/raytracing.rs`:

1. `D3d12AccelerationStructure` gains `descs: Vec<GeometryDesc>` (empty for a TLAS) and `flags: AccelFlags`.
2. Replace `fn geometry_descs` and `fn blas_inputs`, and add the flag mappings:

```rust
fn vertex_format(f: VertexFormat) -> DXGI_FORMAT {
    match f {
        VertexFormat::F32x3 => DXGI_FORMAT_R32G32B32_FLOAT,
        VertexFormat::F16x4 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        VertexFormat::Snorm16x4 => DXGI_FORMAT_R16G16B16A16_SNORM,
    }
}

fn index_format(f: Option<IndexFormat>) -> DXGI_FORMAT {
    match f {
        Some(IndexFormat::U32) => DXGI_FORMAT_R32_UINT,
        Some(IndexFormat::U16) => DXGI_FORMAT_R16_UINT,
        None => DXGI_FORMAT_UNKNOWN,
    }
}

fn geometry_flags(f: GeometryFlags) -> D3D12_RAYTRACING_GEOMETRY_FLAGS {
    let mut out = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    if f.opaque {
        out |= D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    }
    if f.no_duplicate_any_hit {
        out |= D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION;
    }
    out
}

pub(crate) fn build_flags(flags: AccelFlags) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let mut out = match flags.prefer {
        BuildPreference::FastTrace => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        BuildPreference::FastBuild => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
    };
    if flags.allow_update {
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    }
    out
}

/// The 8 instance flag bits of a `D3D12_RAYTRACING_INSTANCE_DESC`.
pub(crate) fn instance_flags(f: InstanceFlags) -> u32 {
    let mut out = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
    if f.no_cull {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
    }
    if f.front_ccw {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE;
    }
    if f.force_opaque {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE;
    }
    if f.force_non_opaque {
        out |= D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE;
    }
    out.0 as u32
}

/// Geometry descriptors from the BLAS's descriptions. Sizing passes `None`: maximum counts and
/// null addresses, which `GetRaytracingAccelerationStructurePrebuildInfo` allows. A build passes
/// its inputs (already checked against the descriptions by the core).
fn geometry_descs(descs: &[GeometryDesc], geometry: Option<&[BlasGeometryImpl<'_>]>) -> Result<(Vec<D3D12_RAYTRACING_GEOMETRY_DESC>, Vec<ID3D12Resource>)> {
    let mut inputs = Vec::new();
    let mut out = Vec::with_capacity(descs.len());
    for (k, d) in descs.iter().enumerate() {
        out.push(match (*d, geometry.map(|g| &g[k])) {
            (GeometryDesc::Triangles { vertex_format: vf, max_vertices, index_format: inf, max_indices, flags }, g) => {
                let (vertex_address, stride, vertex_count, index_address, index_count) = match g {
                    Some(&BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }) => {
                        let v = as_buffer(vertices, "BLAS vertices")?;
                        inputs.push(v.resource.clone());
                        let index_address = match indices {
                            Some(i) => {
                                let i = as_buffer(i, "BLAS indices")?;
                                inputs.push(i.resource.clone());
                                unsafe { i.resource.GetGPUVirtualAddress() } + index_offset
                            }
                            None => 0,
                        };
                        (unsafe { v.resource.GetGPUVirtualAddress() } + vertex_offset, vertex_stride as u64, vertex_count, index_address, if indices.is_some() { index_count } else { 0 })
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (0, 0, max_vertices, 0, if inf.is_some() { max_indices } else { 0 }),
                };
                D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: geometry_flags(flags),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: 0,
                            IndexFormat: index_format(inf),
                            VertexFormat: vertex_format(vf),
                            IndexCount: index_count,
                            VertexCount: vertex_count,
                            IndexBuffer: index_address,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertex_address, StrideInBytes: stride },
                        },
                    },
                }
            }
            (GeometryDesc::Aabbs { max_count, flags }, g) => {
                let (address, stride, count) = match g {
                    Some(&BlasGeometryImpl::Aabbs { aabbs, offset, stride, count }) => {
                        let b = as_buffer(aabbs, "BLAS AABBs")?;
                        inputs.push(b.resource.clone());
                        (unsafe { b.resource.GetGPUVirtualAddress() } + offset, stride as u64, count as u64)
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (0, 24, max_count as u64),
                };
                D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                    Flags: geometry_flags(flags),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC { AABBCount: count, AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: address, StrideInBytes: stride } },
                    },
                }
            }
        });
    }
    Ok((out, inputs))
}

fn blas_inputs(descs: &[D3D12_RAYTRACING_GEOMETRY_DESC], flags: AccelFlags) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: build_flags(flags),
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: descs.as_ptr() },
    }
}
```

3. `fn new_blas` takes `desc: &BlasDesc<'_>`: it sizes with `geometry_descs(desc.geometry, None)` and `blas_inputs(&descs, desc.flags)` through the prebuild info it already calls, and stores `desc.geometry.to_vec()` and `desc.flags`. `fn record_build_blas` calls `geometry_descs(&self.descs, Some(geometry))` and `blas_inputs(&descs, self.flags)`; its scratch stays sized from the creation's prebuild info.
4. `fn new_tlas` takes `desc: &TlasDesc`, uses `build_flags(desc.flags)` in its inputs and stores `desc.flags`; `fn record_build_tlas` uses `build_flags(self.flags)`. In the instance writer, the `_bitfield2` line becomes:

```rust
                _bitfield2: (inst.hit_group & 0x00ff_ffff) | (instance_flags(inst.flags) << 24),
```

5. `crates/compushady/src/backend/d3d12/mod.rs`: `fn create_blas(&self, desc: &BlasDesc<'_>)` and `fn create_tlas(&self, desc: &TlasDesc)` pass the descriptions on.

- [ ] **Step 9: Vulkan — the same**

In `crates/compushady/src/backend/vulkan/raytracing.rs`:

1. `VulkanAccelerationStructure` gains `descs: Vec<GeometryDesc>` and `flags: AccelFlags`.
2. Replace `fn blas_inputs` and add the mappings:

```rust
fn vertex_format(f: VertexFormat) -> vk::Format {
    match f {
        VertexFormat::F32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::F16x4 => vk::Format::R16G16B16A16_SFLOAT,
        VertexFormat::Snorm16x4 => vk::Format::R16G16B16A16_SNORM,
    }
}

fn geometry_flags(f: GeometryFlags) -> vk::GeometryFlagsKHR {
    let mut out = vk::GeometryFlagsKHR::empty();
    if f.opaque {
        out |= vk::GeometryFlagsKHR::OPAQUE;
    }
    if f.no_duplicate_any_hit {
        out |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
    }
    out
}

pub(crate) fn build_flags(flags: AccelFlags) -> vk::BuildAccelerationStructureFlagsKHR {
    let mut out = match flags.prefer {
        BuildPreference::FastTrace => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
        BuildPreference::FastBuild => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD,
    };
    if flags.allow_update {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    }
    out
}

pub(crate) fn instance_flags(f: InstanceFlags) -> vk::GeometryInstanceFlagsKHR {
    let mut out = vk::GeometryInstanceFlagsKHR::empty();
    if f.no_cull {
        out |= vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
    }
    // Q3: the same bit as D3D12's TRIANGLE_FRONT_COUNTERCLOCKWISE; test 4 checks they agree.
    if f.front_ccw {
        out |= vk::GeometryInstanceFlagsKHR::TRIANGLE_FLIP_FACING;
    }
    if f.force_opaque {
        out |= vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE;
    }
    if f.force_non_opaque {
        out |= vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE;
    }
    out
}

/// Geometries, ranges and primitive counts from the BLAS's descriptions. Sizing passes `None`:
/// maximum counts and null addresses, which `vkGetAccelerationStructureBuildSizesKHR` ignores.
/// A build passes its inputs.
fn blas_inputs(logical: &Logical, descs: &[GeometryDesc], geometry: Option<&[BlasGeometryImpl<'_>]>) -> Result<BlasInputs> {
    let mut geometries = Vec::with_capacity(descs.len());
    let mut ranges = Vec::with_capacity(descs.len());
    let mut counts = Vec::with_capacity(descs.len());
    for (k, d) in descs.iter().enumerate() {
        match (*d, geometry.map(|g| &g[k])) {
            (GeometryDesc::Triangles { vertex_format: vf, max_vertices, index_format, max_indices, flags }, g) => {
                let mut triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default().vertex_format(vertex_format(vf)).index_type(match index_format {
                    Some(IndexFormat::U32) => vk::IndexType::UINT32,
                    Some(IndexFormat::U16) => vk::IndexType::UINT16,
                    None => vk::IndexType::NONE_KHR,
                });
                let (vertices, primitives, primitive_offset) = match g {
                    Some(&BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }) => {
                        let v = as_buffer(vertices, "BLAS vertices")?;
                        triangles = triangles.vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(logical, v)? + vertex_offset }).vertex_stride(vertex_stride as u64);
                        match indices {
                            Some(i) => {
                                let i = as_buffer(i, "BLAS indices")?;
                                triangles = triangles.index_data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(logical, i)? });
                                // primitiveOffset carries the index offset (spec §4.2); firstVertex stays 0.
                                (vertex_count, index_count / 3, index_offset as u32)
                            }
                            None => (vertex_count, vertex_count / 3, 0),
                        }
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (max_vertices, if index_format.is_some() { max_indices / 3 } else { max_vertices / 3 }, 0),
                };
                triangles = triangles.max_vertex(vertices.saturating_sub(1));
                geometries.push(
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                        .flags(geometry_flags(flags)),
                );
                ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitives).primitive_offset(primitive_offset));
                counts.push(primitives);
            }
            (GeometryDesc::Aabbs { max_count, flags }, g) => {
                let (data, count) = match g {
                    Some(&BlasGeometryImpl::Aabbs { aabbs, offset, stride, count }) => {
                        let b = as_buffer(aabbs, "BLAS AABBs")?;
                        (vk::AccelerationStructureGeometryAabbsDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(logical, b)? + offset }).stride(stride as u64), count)
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => (vk::AccelerationStructureGeometryAabbsDataKHR::default().stride(24), max_count),
                };
                geometries.push(
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::AABBS)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: data })
                        .flags(geometry_flags(flags)),
                );
                ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count));
                counts.push(count);
            }
        }
    }
    Ok((geometries, ranges, counts))
}
```

The sizing `maxVertex` is `max_vertices - 1` (the largest index any build may reach); a build's is its `vertex_count - 1`.

3. `fn new_blas` takes `desc: &BlasDesc<'_>`: sizes with `blas_inputs(logical, desc.geometry, None)` and `.flags(build_flags(desc.flags))` on the `vk::AccelerationStructureBuildGeometryInfoKHR`; stores the descriptions and flags. `fn record_build_blas` uses `blas_inputs(logical, &self.descs, Some(geometry))` and `build_flags(self.flags)`. `fn new_tlas`/`fn record_build_tlas` use `build_flags`. In the instance writer, the `let flags = if inst.opaque …` line becomes `let flags = instance_flags(inst.flags);` (the `Packed24_8` line stays).
4. `crates/compushady/src/backend/vulkan/mod.rs`: `fn create_blas`/`fn create_tlas` take the descriptions and pass them on.
5. No feature check for the vertex formats: the Vulkan spec requires `ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR` for all three on every device with `VK_KHR_acceleration_structure`.

- [ ] **Step 10: Metal — the same**

In `crates/compushady/src/backend/metal/raytracing.rs`:

1. `MetalAccel` gains `descs: Vec<GeometryDesc>` and `flags: AccelFlags`.
2. Replace `fn blas_descriptor` and add the mappings:

```rust
fn usage(flags: AccelFlags) -> MTLAccelerationStructureUsage {
    let mut out = MTLAccelerationStructureUsage::None;
    if flags.allow_update {
        out |= MTLAccelerationStructureUsage::Refit;
    }
    if flags.prefer == BuildPreference::FastBuild {
        out |= MTLAccelerationStructureUsage::PreferFastBuild;
    }
    out
}

pub(crate) fn instance_options(f: InstanceFlags) -> MTLAccelerationStructureInstanceOptions {
    let mut out = MTLAccelerationStructureInstanceOptions::None;
    if f.no_cull {
        out |= MTLAccelerationStructureInstanceOptions::DisableTriangleCulling;
    }
    if f.front_ccw {
        out |= MTLAccelerationStructureInstanceOptions::TriangleFrontFacingWindingCounterClockwise;
    }
    if f.force_opaque {
        out |= MTLAccelerationStructureInstanceOptions::Opaque;
    }
    if f.force_non_opaque {
        out |= MTLAccelerationStructureInstanceOptions::NonOpaque;
    }
    out
}

/// A primitive descriptor from the BLAS's descriptions. Sizing passes `None` (maximum counts, no
/// buffers: Metal needs them only at build time); a build passes its inputs.
fn blas_descriptor(descs: &[GeometryDesc], flags: AccelFlags, geometry: Option<&[BlasGeometryImpl<'_>]>) -> Result<Retained<MTLPrimitiveAccelerationStructureDescriptor>> {
    let mut out: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = Vec::new();
    for (k, desc) in descs.iter().enumerate() {
        match (*desc, geometry.map(|g| &g[k])) {
            (GeometryDesc::Triangles { vertex_format, max_vertices, index_format, max_indices, flags: gf }, g) => {
                let d = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
                d.setVertexFormat(match vertex_format {
                    VertexFormat::F32x3 => MTLAttributeFormat::Float3,
                    VertexFormat::F16x4 => MTLAttributeFormat::Half4,
                    VertexFormat::Snorm16x4 => MTLAttributeFormat::Short4Normalized,
                });
                if let Some(f) = index_format {
                    d.setIndexType(if f == IndexFormat::U16 { MTLIndexType::UInt16 } else { MTLIndexType::UInt32 });
                }
                match g {
                    Some(&BlasGeometryImpl::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count }) => {
                        let v = buffer_of(vertices, "BLAS vertices")?;
                        d.setVertexBuffer(Some(&v));
                        unsafe { d.setVertexBufferOffset(vertex_offset as usize) };
                        d.setVertexStride(vertex_stride as usize);
                        match indices {
                            Some(i) => {
                                let i = buffer_of(i, "BLAS indices")?;
                                d.setIndexBuffer(Some(&i));
                                unsafe { d.setIndexBufferOffset(index_offset as usize) };
                                d.setTriangleCount(index_count as usize / 3);
                            }
                            None => d.setTriangleCount(vertex_count as usize / 3),
                        }
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => d.setTriangleCount(if index_format.is_some() { max_indices } else { max_vertices } as usize / 3),
                }
                d.setOpaque(gf.opaque);
                d.setAllowDuplicateIntersectionFunctionInvocation(!gf.no_duplicate_any_hit);
                out.push(Retained::into_super(d));
            }
            (GeometryDesc::Aabbs { max_count, flags: gf }, g) => {
                let d = MTLAccelerationStructureBoundingBoxGeometryDescriptor::descriptor();
                match g {
                    Some(&BlasGeometryImpl::Aabbs { aabbs, offset, stride, count }) => {
                        let b = buffer_of(aabbs, "BLAS AABBs")?;
                        d.setBoundingBoxBuffer(Some(&b));
                        unsafe {
                            d.setBoundingBoxBufferOffset(offset as usize);
                            d.setBoundingBoxStride(stride as usize);
                        }
                        d.setBoundingBoxCount(count as usize);
                    }
                    Some(_) => return Err(Error::Value("BLAS geometry kinds differ from the description".into())),
                    None => {
                        unsafe { d.setBoundingBoxStride(24) };
                        d.setBoundingBoxCount(max_count as usize);
                    }
                }
                d.setOpaque(gf.opaque);
                d.setAllowDuplicateIntersectionFunctionInvocation(!gf.no_duplicate_any_hit);
                out.push(Retained::into_super(d));
            }
        }
    }
    let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&out)));
    desc.setUsage(usage(flags));
    Ok(desc)
}
```

3. `fn new_blas` takes `desc: &BlasDesc<'_>`, sizes with `blas_descriptor(desc.geometry, desc.flags, None)` and stores the descriptions and flags; `fn record_build_blas` uses `blas_descriptor(&self.descs, self.flags, Some(geometry))`. `fn new_tlas` takes `desc: &TlasDesc` and stores `desc.flags`; `fn tlas_descriptor` gains a `flags: AccelFlags` parameter and calls `desc.setUsage(usage(flags))`. In `fn record_build_tlas`, `options:` becomes `instance_options(inst.flags)`.
4. `crates/compushady/src/backend/metal/mod.rs`: `fn create_blas`/`fn create_tlas` take the descriptions and pass them on.

Metal compiles only on the Mac. Before the Mac build, check the names against the crate: `ssh roberta@192.168.173.5 'grep -rln "fn setIndexBufferOffset\|fn setAllowDuplicateIntersectionFunctionInvocation\|fn setUsage" ~/.cargo/registry/src/*/objc2-metal-0.3.2/src/generated/'`. The code wins over this plan if a name differs. No new cargo features are expected.

- [ ] **Step 11: Metal emulation — any-hit on non-opaque triangles (Q9)**

In `crates/compushady/src/shaders/rt_emulation.rs`, replace the `while (q.Proceed())` loop of the prelude's `cs_rt_TraceRay` with this (no `continue`, for RADV):

```hlsl
    while (q.Proceed())
    {
        uint user = q.CandidateInstanceID();
        cs_rt.instance_index = q.CandidateInstanceIndex();
        cs_rt.instance_id = user & 0xFFFFFFu;
        cs_rt.geometry_index = q.CandidateGeometryIndex();
        cs_rt.primitive_index = q.CandidatePrimitiveIndex();
        cs_rt.object_origin = q.CandidateObjectRayOrigin();
        cs_rt.object_direction = q.CandidateObjectRayDirection();
        cs_rt.object_to_world = q.CandidateObjectToWorld3x4();
        cs_rt.world_to_object = q.CandidateWorldToObject3x4();
        cs_rt_group = hit_offset + (user >> 24) + geometry_stride * cs_rt.geometry_index;
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            cs_rt_limit = q.CommittedStatus() == COMMITTED_NOTHING ? ray.TMax : q.CommittedRayT();
            cs_rt.t = cs_rt_limit;
            cs_rt_reported = false;
            cs_rt_end = false;
            cs_rt_intersection(cs_rt_group, payload);
            if (cs_rt_reported)
            {
                q.CommitProceduralPrimitiveHit(cs_rt_report_t);
                cs_rt_committed_kind = cs_rt_report_kind;
            }
            if (cs_rt_end)
                q.Abort();
        }
        else
        {
            // A non-opaque triangle: any-hit decides (a group without any-hit commits it).
            cs_rt.t = q.CandidateTriangleRayT();
            cs_rt.barycentrics = q.CandidateTriangleBarycentrics();
            cs_rt.hit_kind = q.CandidateTriangleFrontFace() ? HIT_KIND_TRIANGLE_FRONT_FACE : HIT_KIND_TRIANGLE_BACK_FACE;
            cs_rt_action = 0;
            cs_rt_triangle_any_hit(cs_rt_group, payload);
            if (cs_rt_action != 1)
            {
                q.CommitNonOpaqueTriangleHit();
                if (cs_rt_action == 2 || (flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0)
                    q.Abort();
            }
        }
    }
```

In `fn emulation_hlsl`, inside the per-payload loop, after the `cs_rt_intersection` generator:

```rust
        // Payload-typed only so that the call from the TraceRay template binds late.
        epilogue += &format!("void cs_rt_triangle_any_hit(uint group, {p} payload)\n{{\n    switch (group)\n    {{\n");
        for (i, g) in groups.iter().enumerate() {
            if g.intersection.is_some() {
                continue;
            }
            if let Some((name, pk, _)) = &g.any {
                if *pk == k {
                    epilogue += &format!("    case {i}: {{ cs_rt_TriangleAttributes a; a.barycentrics = cs_rt.barycentrics; {name}(cs_rt_payload_{pk}, a); }} break;\n");
                }
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
```

The any-hit shader writes the static payload copy that `cs_rt_store_payload`/`cs_rt_load_payload` already bracket the loop with, and `RayTCurrent()` is the candidate's t, as DXR defines it for any-hit. Check what the unit test `default_library_blobs_are_unchanged` compares: if it compares two compilations of the current source, it passes unchanged; if it compares stored bytes, update them and say so in the report.

- [ ] **Step 12: Mechanical edits (§8)**

Run: `grep -rn "BlasGeometry::Triangles {\|\.build_tlas(\|TlasInstance {" crates/ --include=*.rs | grep -v "crates/compushady/src/"`
Expected: hits in `tests/raytracing.rs`, `tests/command_list.rs` (`tlas_build_feeds_ray_query_and_dispatch_rays`), `tests/compile_options.rs` and `crates/compushady-capi/src/lib.rs` (`compushady_device_create_blas_triangles`, `compushady_command_list_build_tlas`, `compushady_tlas_build`).

Edit each: `index_offset: 0,` in every `BlasGeometry::Triangles` literal; `, BuildMode::Build` as the last argument of every `build_tlas(` call (the C function passes `BuildMode::Build` until Task 5); `flags: InstanceFlags::default()` in any `TlasInstance { .. }` literal without `..TlasInstance::new(..)`. Nothing else in those files changes.

- [ ] **Step 13: Write the device tests (spec §7 tests 2, 3, 4 and the validation of §3.2)**

The helpers go in `crates/compushady/tests/accel_common/mod.rs`, shared with Task 2's `tests/scratch_cap.rs` (a directory module is not a test target of its own):

```rust
//! Helpers of the acceleration structure tests.
#![allow(dead_code)]
use compushady::*;

pub fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Fails on validation reports (debug devices only), as tests/raytracing.rs.
pub fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Devices with inline ray tracing, when DXC is there; says why others are skipped.
pub fn rt_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            let ok = d.capabilities().raytracing;
            if !ok {
                println!("skipped: {:?} has no ray tracing", d.backend());
            }
            ok
        })
        .collect()
}

pub fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size) }.to_vec()
}

/// A GPU buffer holding `data` (`stride` 0: a raw buffer).
pub fn gpu_buffer(device: &Device, data: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

pub fn words_of(device: &Device, out: &Buffer) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: out.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| c.try_into().unwrap()).collect()
}

pub fn floats_of(device: &Device, out: &Buffer) -> Vec<f32> {
    words_of(device, out).into_iter().map(f32::from_le_bytes).collect()
}

/// Intersection results (`t`, barycentrics) are not bit-exact across vendors and Metal's
/// emulation: compare them within 1e-5. Integer-valued fields (ids, kinds) stay exact.
pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5), "{what}: {got:?}, expected {want:?}");
}
```

Then `crates/compushady/tests/accel.rs`:

```rust
//! Acceleration structures on command lists (spec 2026-11-28-ray-tracing-design §7).
mod accel_common;

use accel_common::*;
use compushady::*;

/// One ray per thread, straight down from (x, 10, z) of `origins[i]`. Writes t (or -1), the
/// primitive index, the instance id and the committed front face (1 or 0). `CULL` is the ray
/// flag; with `ODD` only odd non-opaque candidates are committed.
const QUERY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float2> origins : register(t1);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(origins[id.x].x, 10, origins[id.x].y);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, CULL, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && (ODD == 0 || (q.CandidatePrimitiveIndex() & 1) == 1))
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        result[id.x] = float4(q.CommittedRayT(), q.CommittedPrimitiveIndex(), q.CommittedInstanceID(), q.CommittedTriangleFrontFace() ? 1 : 0);
    else
        result[id.x] = float4(-1, -1, -1, -1);
}
"#;

fn query_shader(cull: &str, odd: bool) -> Shader {
    let defines = vec![("CULL".to_string(), cull.to_string()), ("ODD".to_string(), if odd { "1" } else { "0" }.to_string())];
    shaders::hlsl_with(QUERY, "main", "cs_6_5", shaders::CompileOptions { defines, ..Default::default() })
}

/// One ray per origin against `tlas`: [t, primitive, instance id, front face].
fn trace(device: &Device, tlas: &Tlas, origins: &[[f32; 2]], cull: &str, odd: bool) -> Vec<[f32; 4]> {
    let o = gpu_buffer(device, &bytes(origins), 8);
    let out = device.create_buffer(BufferDesc { size: 16 * origins.len() as u64, stride: 16, ..Default::default() }).unwrap();
    let c = device.create_compute(&query_shader(cull, odd), ComputeDesc { srv: &[tlas.resource(), &o], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(origins.len() as u32, 1, 1, &[]).unwrap();
    floats_of(device, &out).chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
}

/// A BLAS of one geometry and a TLAS of one identity instance (id 5), built in one list.
fn scene(device: &Device, desc: GeometryDesc, geometry: BlasGeometry<'_>, flags: InstanceFlags) -> (Blas, Tlas) {
    let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
    let tlas = device.create_tlas(1).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
    list.build_tlas(&tlas, &[TlasInstance { flags, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 5) }], BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
    (blas, tlas)
}

/// Half floats of the only values used here.
fn f16(v: f32) -> u16 {
    match v {
        0.0 => 0x0000,
        0.5 => 0x3800,
        1.0 => 0x3C00,
        _ => unreachable!(),
    }
}

fn snorm(v: f32) -> i16 {
    (v * 32767.0).round() as i16
}

/// Spec §7 test 2: the triangle (0, .5, 0) (1, .5, 0) (0, .5, 1) in each vertex format, with u32,
/// u16 and no indices; a ray down from y = 10 hits it at t = 9.5.
#[test]
fn vertex_and_index_formats() {
    let tri = [[0.0f32, 0.5, 0.0], [1.0, 0.5, 0.0], [0.0, 0.5, 1.0]];
    for device in rt_devices() {
        for vf in [VertexFormat::F32x3, VertexFormat::F16x4, VertexFormat::Snorm16x4] {
            let (data, stride): (Vec<u8>, u32) = match vf {
                VertexFormat::F32x3 => (bytes(&tri.concat()), 12),
                VertexFormat::F16x4 => (bytes(&tri.iter().flat_map(|p| [f16(p[0]), f16(p[1]), f16(p[2]), 0]).collect::<Vec<u16>>()), 8),
                VertexFormat::Snorm16x4 => (bytes(&tri.iter().flat_map(|p| [snorm(p[0]), snorm(p[1]), snorm(p[2]), 0]).collect::<Vec<i16>>()), 8),
            };
            let vertices = gpu_buffer(&device, &data, 0);
            // One unused index first: every indexed case has a non-zero index_offset.
            let u32s = gpu_buffer(&device, &bytes(&[0u32, 0, 1, 2]), 0);
            let u16s = gpu_buffer(&device, &bytes(&[0u16, 0, 1, 2]), 0);
            for index in [Some(IndexFormat::U32), Some(IndexFormat::U16), None] {
                let desc = GeometryDesc::Triangles { vertex_format: vf, max_vertices: 3, index_format: index, max_indices: 3, flags: GeometryFlags::default() };
                let (indices, index_offset) = match index {
                    Some(IndexFormat::U32) => (Some(&u32s), 4),
                    Some(IndexFormat::U16) => (Some(&u16s), 2),
                    None => (None, 0),
                };
                let geometry = BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: stride, vertex_count: 3, indices, index_offset, index_count: if indices.is_some() { 3 } else { 0 } };
                let (_blas, tlas) = scene(&device, desc, geometry, InstanceFlags::default());
                let r = trace(&device, &tlas, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0];
                // snorm 0.5 is 16384/32767: t is off by 1.5e-5
                let tolerance = if vf == VertexFormat::Snorm16x4 { 1e-3 } else { 1e-5 };
                assert!((r[0] - 9.5).abs() < tolerance, "{:?} {vf:?} {index:?}: {r:?}", device.backend());
                assert_eq!(r[2], 5.0, "{:?} {vf:?} {index:?}: instance id", device.backend());
            }
        }
        clean(&device);
    }
}

/// Four triangles stacked at y = 4, 3, 2, 1 (primitives 0 to 3), each covering x = z = 0.25.
fn stack(device: &Device) -> Buffer {
    let mut v = Vec::new();
    for y in [4.0f32, 3.0, 2.0, 1.0] {
        v.extend_from_slice(&[0.0, y, 0.0, 1.0, y, 0.0, 0.0, y, 1.0]);
    }
    gpu_buffer(device, &bytes(&v), 0)
}

fn stack_desc(opaque: bool) -> GeometryDesc {
    GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 12, index_format: None, max_indices: 0, flags: GeometryFlags { opaque, no_duplicate_any_hit: false } }
}

fn stack_geometry(vertices: &Buffer) -> BlasGeometry<'_> {
    BlasGeometry::Triangles { vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 12, indices: None, index_offset: 0, index_count: 0 }
}

/// Spec §7 test 3, ray query: opaque geometry commits the nearest triangle (primitive 0, t = 6);
/// non-opaque geometry committing only odd primitives gives primitive 1 (t = 7).
#[test]
fn opaque_flag_in_ray_queries() {
    for device in rt_devices() {
        let v = stack(&device);
        let (_b, opaque) = scene(&device, stack_desc(true), stack_geometry(&v), InstanceFlags::default());
        assert_close(&trace(&device, &opaque, &[[0.25, 0.25]], "RAY_FLAG_NONE", true)[0][..2], &[6.0, 0.0], &format!("{:?}: opaque", device.backend()));
        let (_b, non_opaque) = scene(&device, stack_desc(false), stack_geometry(&v), InstanceFlags::default());
        assert_close(&trace(&device, &non_opaque, &[[0.25, 0.25]], "RAY_FLAG_NONE", true)[0][..2], &[7.0, 1.0], &format!("{:?}: non-opaque", device.backend()));
        clean(&device);
    }
}

/// Any-hit ignores even primitives and counts its calls.
const ANY_HIT: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
RWStructuredBuffer<uint> calls : register(u1);

struct Payload { float t; float primitive; };

[shader("raygeneration")]
void raygen()
{
    RayDesc ray;
    ray.Origin = float3(0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload p;
    p.t = -1;
    p.primitive = -1;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    result[0] = p.t;
    result[1] = p.primitive;
}

[shader("miss")]
void miss(inout Payload p) { p.t = -1; }

[shader("anyhit")]
void any(inout Payload p, BuiltInTriangleIntersectionAttributes a)
{
    InterlockedAdd(calls[0], 1);
    if ((PrimitiveIndex() & 1) == 0)
        IgnoreHit();
}

[shader("closesthit")]
void closest(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.t = RayTCurrent(); p.primitive = PrimitiveIndex(); }
"#;

/// Run `ANY_HIT` on `tlas`: (t, primitive, any-hit calls).
fn any_hit_run(device: &Device, tlas: &Tlas) -> (f32, f32, u32) {
    let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
    let calls = gpu_buffer(device, &bytes(&[0u32]), 4);
    let rt = device
        .create_raytracer(
            &shaders::hlsl(ANY_HIT, "", "lib_6_3"),
            RayTracerDesc {
                raygen: "raygen",
                miss: &["miss"],
                hit_groups: &[HitGroup { closest_hit: Some("closest"), any_hit: Some("any"), intersection: None }],
                srv: &[tlas.resource()],
                uav: &[&out, &calls],
                ..Default::default()
            },
        )
        .unwrap();
    rt.dispatch_rays(1, 1, 1, &[]).unwrap();
    let r = floats_of(device, &out);
    (r[0], r[1], u32::from_le_bytes(words_of(device, &calls)[0]))
}

/// Spec §7 tests 3 and 4, pipelines: any-hit runs on non-opaque geometry (ignoring even
/// primitives) and never on opaque geometry; instance flags override geometry flags.
#[test]
fn opaque_flag_in_ray_tracing_pipelines() {
    for device in rt_devices() {
        if !device.capabilities().raytracing_pipeline {
            println!("skipped: {:?} has no ray tracing pipelines", device.backend());
            continue;
        }
        let v = stack(&device);
        let (_b, opaque) = scene(&device, stack_desc(true), stack_geometry(&v), InstanceFlags::default());
        let (t, p, n) = any_hit_run(&device, &opaque);
        assert_close(&[t, p], &[6.0, 0.0], &format!("{:?}: opaque", device.backend()));
        assert_eq!(n, 0, "{:?}: any-hit on opaque geometry", device.backend());
        let (_b, non_opaque) = scene(&device, stack_desc(false), stack_geometry(&v), InstanceFlags::default());
        let (t, p, n) = any_hit_run(&device, &non_opaque);
        assert_close(&[t, p], &[7.0, 1.0], &format!("{:?}: non-opaque", device.backend()));
        // primitives 0 and 1 at least; the rest depends on the traversal order
        assert!(n >= 2, "{:?}: any-hit ran {n} times", device.backend());
        let (_b, forced) = scene(&device, stack_desc(false), stack_geometry(&v), InstanceFlags { force_opaque: true, ..Default::default() });
        let (t, p, n) = any_hit_run(&device, &forced);
        assert_close(&[t, p], &[6.0, 0.0], &format!("{:?}: force_opaque", device.backend()));
        assert_eq!(n, 0, "{:?}: any-hit with force_opaque", device.backend());
        let (_b, forced) = scene(&device, stack_desc(true), stack_geometry(&v), InstanceFlags { force_non_opaque: true, ..Default::default() });
        let (t, p, n) = any_hit_run(&device, &forced);
        assert_close(&[t, p], &[7.0, 1.0], &format!("{:?}: force_non_opaque", device.backend()));
        assert!(n >= 2, "{:?}: force_non_opaque any-hit ran {n} times", device.backend());
        clean(&device);
    }
}

/// Spec §7 test 4, facing. W0 is (0,0,0) (1,0,0) (0,0,1); W1 swaps its last two vertices. Seen
/// from above, the API's default front face makes exactly one of them front-facing. `W1_FRONT`
/// says which: D3D12, the reference, decides it once (Step 14), and every backend must agree.
const W1_FRONT: bool = true;

#[test]
fn instance_flags() {
    for device in rt_devices() {
        let w0 = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let w1 = [w0[0], w0[2], w0[1]];
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let at = [[0.25f32, 0.25]];
        let cull = "RAY_FLAG_CULL_BACK_FACING_TRIANGLES";
        for (name, tri, front) in [("w0", w0, !W1_FRONT), ("w1", w1, W1_FRONT)] {
            let v = gpu_buffer(&device, &bytes(&tri.concat()), 0);
            let g = || BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
            let (_b, plain) = scene(&device, desc, g(), InstanceFlags::default());
            assert_eq!(trace(&device, &plain, &at, "RAY_FLAG_NONE", false)[0][3] == 1.0, front, "{:?} {name}: reported facing", device.backend());
            // back-face culling follows the reported facing
            assert_eq!(trace(&device, &plain, &at, cull, false)[0][0] == -1.0, !front, "{:?} {name}: culling", device.backend());
            // no_cull keeps the triangle whatever its facing
            let (_b, kept) = scene(&device, desc, g(), InstanceFlags { no_cull: true, ..Default::default() });
            assert_close(&trace(&device, &kept, &at, cull, false)[0][..1], &[10.0], &format!("{:?} {name}: no_cull", device.backend()));
            // front_ccw flips the facing, and with it what is culled
            let (_b, flipped) = scene(&device, desc, g(), InstanceFlags { front_ccw: true, ..Default::default() });
            assert_eq!(trace(&device, &flipped, &at, "RAY_FLAG_NONE", false)[0][3] == 1.0, !front, "{:?} {name}: front_ccw facing", device.backend());
            assert_eq!(trace(&device, &flipped, &at, cull, false)[0][0] == -1.0, front, "{:?} {name}: front_ccw culling", device.backend());
        }
        // both forcing flags: an error at record time
        let v = gpu_buffer(&device, &bytes(&w0.concat()), 0);
        let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let both = InstanceFlags { force_opaque: true, force_non_opaque: true, ..Default::default() };
        let mut list = device.create_command_list().unwrap();
        let r = list.build_tlas(&tlas, &[TlasInstance { flags: both, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0) }], BuildMode::Build);
        assert!(matches!(r, Err(Error::Value(_))), "{:?}: both forcing flags", device.backend());
        clean(&device);
    }
}

/// Spec §3.2 validation, at record time and at submit.
#[test]
fn build_validation() {
    for device in rt_devices() {
        let v = gpu_buffer(&device, &bytes(&[0.0f32; 18]), 0);
        let i = gpu_buffer(&device, &bytes(&[0u32, 1, 2, 0, 1, 2]), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: Some(IndexFormat::U32), max_indices: 3, flags: GeometryFlags::default() };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        let tri = |vertex_count, indices: Option<&Buffer>, index_offset, index_count| BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count, indices, index_offset, index_count };
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.build_blas(&blas, &[tri(4, Some(&i), 0, 3)], BuildMode::Build)), "too many vertices");
        assert!(value(list.build_blas(&blas, &[tri(3, Some(&i), 0, 6)], BuildMode::Build)), "too many indices");
        assert!(value(list.build_blas(&blas, &[tri(3, None, 0, 0)], BuildMode::Build)), "indices missing");
        assert!(value(list.build_blas(&blas, &[tri(3, Some(&i), 2, 3)], BuildMode::Build)), "index offset unaligned");
        assert!(value(list.build_blas(&blas, &[], BuildMode::Build)), "geometry count");
        assert!(value(list.build_blas(&blas, &[BlasGeometry::Aabbs { aabbs: &v, offset: 0, stride: 24, count: 1 }], BuildMode::Build)), "geometry kind");
        assert!(value(device.create_blas_with(&BlasDesc { geometry: &[], flags: AccelFlags::default() }).map(|_| ())), "no geometry");
        // a refused record leaves the list usable
        list.build_blas(&blas, &[tri(3, Some(&i), 12, 3)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // a TLAS over a BLAS that nothing built: an error at submit
        let unbuilt = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&unbuilt, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{:?}: unbuilt BLAS", device.backend());
        // built later in the same list comes too late
        let mut list = device.create_command_list().unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&unbuilt, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        list.build_blas(&unbuilt, &[tri(3, Some(&i), 0, 3)], BuildMode::Build).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{:?}: BLAS built after the TLAS", device.backend());
        // updates come in Task 3
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_blas(&blas, &[tri(3, Some(&i), 0, 3)], BuildMode::Update), Err(Error::Unsupported(_))));
        clean(&device);
    }
}
```

Task 3 replaces the last assertion of `build_validation` (updates become supported).

- [ ] **Step 14: Run the device tests; settle `W1_FRONT` on D3D12**

GPU check first, then:

Run: `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --test accel -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"`
Expected: all five pass, except possibly `instance_flags` on `W1_FRONT`. D3D12 is the reference: if it reports w0 front-facing (the "w0: reported facing" assertion fails), set `W1_FRONT = false` and rerun; say which in the report.

Then the same with `COMPUSHADY_TEST_BACKEND=vulkan`. If `instance_flags` fails there only on `front_ccw`, that is Q3's case: invert the `front_ccw` mapping in `vulkan/raytracing.rs` `instance_flags` (set `TRIANGLE_FLIP_FACING` when `front_ccw` is false), rerun, and report it. Never change the test's expectations per backend.

The same rules hold on the Mac (Step 15's M gate):
- If Metal reports the opposite facing from D3D12, flip it in the Metal instance options (`front_ccw`'s mapping in `metal/raytracing.rs`, or the instance descriptor's winding there), never in the test.
- Metal wants a vertex buffer offset (`setVertexBufferOffset`) that is a multiple of the vertex stride and of the platform's buffer offset alignment, and an aligned index offset. If `vertex_and_index_formats` fails there on its offsets (or the U16 `index_offset` of 2), refuse such offsets in the Metal `record_build_blas` with `Error::Value` naming the rule (the core check stays as is), change only that test's offsets, for every backend, to ones every backend accepts (a whole vertex stride; one whole triangle of indices), and report it.

- [ ] **Step 15: The full gate**

W (W2 with `--test accel`), WASM; commit (Step 16); then L and M on the commit, fixing Metal compile errors on the Mac in this task. Compare with the baseline: new are the six `accel::tests` unit tests and the five tests of `tests/accel.rs`; every existing ray tracing test passes wherever it passed before.

- [ ] **Step 16: Commit**

```bash
git add -- crates/compushady/src/accel.rs crates/compushady/tests/accel.rs crates/compushady/tests/accel_common/mod.rs
git commit -m "Create acceleration structures from descriptions, with formats and flags" -- crates/compushady/src/accel.rs crates/compushady/tests/accel.rs crates/compushady/tests/accel_common/mod.rs crates/compushady/src/lib.rs crates/compushady/src/command_list.rs crates/compushady/src/backend crates/compushady/src/shaders/rt_emulation.rs crates/compushady/tests/raytracing.rs crates/compushady/tests/command_list.rs crates/compushady/tests/compile_options.rs crates/compushady-capi/src/lib.rs
```

Fixes found by L or M go in a follow-up commit by path within this task.

---

### Task 2: Scratch pool, batched builds, one barrier per dependency

Builds take scratch regions from a per-list allocator over device-pooled chunks (spec §3.3); the per-build and per-TLAS scratch buffers go away. Independent builds record no barriers, Vulkan merges them into one `vkCmdBuildAccelerationStructuresKHR`, and a TLAS build after a hundred BLAS builds costs exactly one barrier (spec §3.4, §7 tests 1 and 7).

**Files:**
- Create: `crates/compushady/src/scratch.rs`, `crates/compushady/tests/scratch_cap.rs`
- Modify: `crates/compushady/src/lib.rs` (`mod scratch;`), `crates/compushady/src/accel.rs` (`Blas::scratch_size`), `crates/compushady/src/command_list.rs` (`scratch_bytes`), `crates/compushady/src/backend/mod.rs` (`ResourceImpl::scratch_size`, `CommandListImpl::debug_scratch_bytes`)
- Modify: `crates/compushady/src/backend/d3d12/{raytracing.rs,command_list.rs,mod.rs}`, `backend/vulkan/{raytracing.rs,command_list.rs,mod.rs}`, `backend/metal/{raytracing.rs,command_list.rs,mod.rs}`
- Test: `crates/compushady/tests/accel.rs` (test 1), `crates/compushady/tests/scratch_cap.rs` (test 7)

**Interfaces:**
- Consumes: Task 1's `BuildMode`, `Blas { inner, .. }`, `accel_common` helpers, `D3d12AccelerationStructure`/`VulkanAccelerationStructure`/`MetalAccel` with `descs` and `flags`.
- Produces (crate): `scratch::{DEFAULT_CAP, CHUNK, KEEP, cap() -> u64, Region { chunk, offset, barrier }, Arena::{new(cap, align), alloc(size, grow) -> Result<Region>, held() -> u64}, Pool<C, T>::{new(), take(size, done) -> Option<C>, give_back(chunks, ticket, done) -> Vec<C>, drain() -> Vec<C>}, ListScratch<C>::{new(cap, align), region(size, take) -> Result<(&C, u64, bool)>, held() -> u64, into_chunks() -> Vec<(u64, C)>}}`.
- Produces (backend): `ResourceImpl::scratch_size(&self, mode: BuildMode) -> u64` (default 0); `CommandListImpl::debug_scratch_bytes(&self) -> u64` (default 0). D3D12 `record_build_blas(&self, list, geometry, scratch: u64)`, `record_build_tlas(&self, list, instances, scratch: u64)`; Vulkan `PreparedBuild`, `prepare_build_blas(&self, geometry, scratch: u64) -> Result<PreparedBuild>`, `prepare_build_tlas(&self, instances, scratch: u64) -> Result<(PreparedBuild, RawBuffer, PendingBlases)>`, `ScratchChunk { handles: RawHandles, address: u64 }`; Metal `record_build_blas(&self, enc, geometry, residency, scratch: &Buffer, offset: usize)`, `record_build_tlas(&self, enc, instances, residency, scratch: &Buffer, offset: usize)`.
- Produces (public, hidden): `CommandList::scratch_bytes(&self) -> u64`, `Blas::scratch_size(&self, mode: BuildMode) -> u64`, `Tlas::scratch_size(&self, mode: BuildMode) -> u64`.

- [ ] **Step 1: Write the allocator's unit tests**

Create `crates/compushady/src/scratch.rs` holding this test module first:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn grow_exact(n: u64) -> Result<u64> {
        Ok(n)
    }

    #[test]
    fn regions_are_distinct_below_the_cap() {
        let mut a = Arena::new(1 << 20, 256);
        let r: Vec<Region> = (0..4).map(|_| a.alloc(1000, grow_exact).unwrap()).collect();
        // one chunk of min(CHUNK, cap) = 1 MiB; sizes aligned to 256
        assert_eq!(r.iter().map(|r| (r.chunk, r.offset, r.barrier)).collect::<Vec<_>>(), vec![(0, 0, false), (0, 1024, false), (0, 2048, false), (0, 3072, false)]);
        assert_eq!(a.held(), 1 << 20);
    }

    #[test]
    fn past_the_cap_regions_are_reused_after_a_barrier() {
        // cap = two builds: the third reuses the first region, after a barrier
        let mut a = Arena::new(2048, 256);
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: false });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 1024, barrier: false });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: true });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 1024, barrier: false });
        assert_eq!(a.alloc(1024, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: true });
        assert_eq!(a.held(), 2048);
    }

    #[test]
    fn a_build_larger_than_the_cap_still_gets_memory() {
        let mut a = Arena::new(2048, 256);
        assert_eq!(a.alloc(4096, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: false });
        // the chunk is reused once the cap is passed
        assert_eq!(a.alloc(1000, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: true });
        let mut a = Arena::new(2048, 256);
        a.alloc(2048, grow_exact).unwrap();
        // no chunk fits it: one more, beyond the cap by at most this build
        assert_eq!(a.alloc(4096, grow_exact).unwrap(), Region { chunk: 1, offset: 0, barrier: false });
        assert_eq!(a.held(), 2048 + 4096);
    }

    #[test]
    fn a_failed_grow_leaves_the_arena_unchanged() {
        let mut a = Arena::new(1 << 20, 256);
        assert!(a.alloc(100, |_| Err(Error::Backend("out of memory".into()))).is_err());
        assert_eq!(a.held(), 0);
        assert_eq!(a.alloc(100, grow_exact).unwrap(), Region { chunk: 0, offset: 0, barrier: false });
    }

    #[test]
    fn pooled_chunks_wait_for_their_list() {
        let mut p: Pool<&str, u64> = Pool::new();
        let done = |t: &u64| *t <= 5;
        p.give_back(vec![(1024, "a"), (2048, "b")], 7, done);
        assert_eq!(p.take(1024, done), None, "list 7 still running");
        let done = |t: &u64| *t <= 7;
        assert_eq!(p.take(4096, done), None, "no chunk of that size");
        assert_eq!(p.take(1024, done), Some("a"));
        assert_eq!(p.take(1024, done), None);
        assert_eq!(p.drain(), vec!["b"]);
    }

    #[test]
    fn chunks_of_a_failed_submit_never_come_back() {
        let mut p: Pool<&str, u64> = Pool::new();
        let done = |t: &u64| *t <= 1_000_000;
        assert!(p.give_back(vec![(1024, "a")], NEVER, done).is_empty(), "kept, not dropped");
        assert_eq!(p.take(1024, done), None);
    }

    #[test]
    fn the_pool_keeps_at_most_keep_bytes_of_done_chunks() {
        let mut p: Pool<u32, u64> = Pool::new();
        let dropped = p.give_back((0..20).map(|i| (CHUNK, i)).collect(), 1, |_| true);
        assert_eq!(dropped.len() as u64, 20 - KEEP / CHUNK);
        // chunks still in use are never dropped
        let mut p: Pool<u32, u64> = Pool::new();
        assert!(p.give_back((0..20).map(|i| (CHUNK, i)).collect(), 1, |_| false).is_empty());
    }

    #[test]
    fn list_scratch_takes_chunks_as_it_grows() {
        let mut taken = Vec::new();
        let mut s: ListScratch<u64> = ListScratch::new(2048, 256);
        for _ in 0..3 {
            let (c, offset, barrier) = s.region(1024, |n| {
                taken.push(n);
                Ok(n)
            })
            .unwrap();
            assert_eq!(*c, 2048);
            let _ = (offset, barrier);
        }
        assert_eq!(taken, vec![2048]);
        assert_eq!(s.held(), 2048);
        assert_eq!(s.into_chunks(), vec![(2048, 2048)]);
    }
}
```

- [ ] **Step 2: Run them to see them fail**

Add `mod scratch;` after `mod render_pass;` in `crates/compushady/src/lib.rs`.

Run: `cargo test -j 8 -p compushady --lib scratch:: 2>&1 | tail -5`
Expected: compile errors (`Arena`, `Pool`, `ListScratch` not found).

- [ ] **Step 3: Write the allocator**

Above the test module of `crates/compushady/src/scratch.rs`:

```rust
//! Transient scratch memory of acceleration structure builds (spec §3.3). Pure bookkeeping:
//! the backends own the chunks (GPU buffers) and say when a list's work is done.
use crate::{Error, Result};

/// The default list scratch cap.
pub(crate) const DEFAULT_CAP: u64 = 256 << 20;
/// The usual chunk size (smaller when the cap is).
pub(crate) const CHUNK: u64 = 16 << 20;
/// Free chunks a device keeps for later lists, in bytes.
pub(crate) const KEEP: u64 = 256 << 20;
/// The ticket of chunks whose list may have reached the GPU without a fence value to wait on
/// (a failed Vulkan submit): never done, so never reused; they go with the device.
pub(crate) const NEVER: u64 = u64::MAX;

/// The list scratch cap: `COMPUSHADY_SCRATCH_CAP` (bytes), else 256 MiB. Read at every list
/// creation (Q7).
pub(crate) fn cap() -> u64 {
    let Ok(value) = std::env::var("COMPUSHADY_SCRATCH_CAP") else { return DEFAULT_CAP };
    match value.trim().parse::<u64>() {
        Ok(c) if c > 0 => c,
        _ => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| log::warn!("compushady: ignoring COMPUSHADY_SCRATCH_CAP={value:?} (expected a positive number of bytes)"));
            DEFAULT_CAP
        }
    }
}

/// Where a build's scratch goes: `offset` bytes into chunk `chunk`. `barrier`: the region was
/// used earlier in the list, so an acceleration-build barrier must come first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub chunk: usize,
    pub offset: u64,
    pub barrier: bool,
}

/// A list's scratch allocator: distinct regions until the chunks reach the cap, then the
/// chunks again from the start, one barrier per pass.
pub(crate) struct Arena {
    cap: u64,
    align: u64,
    chunks: Vec<u64>,
    at: usize,
    used: u64,
}

impl Arena {
    pub(crate) fn new(cap: u64, align: u64) -> Self {
        Self { cap, align: align.max(1), chunks: Vec::new(), at: 0, used: 0 }
    }

    /// Bytes of the chunks held (the list's peak: it never gives any back).
    pub(crate) fn held(&self) -> u64 {
        self.chunks.iter().sum()
    }

    /// Place `size` bytes. `grow(min)` obtains a new chunk of `min` bytes and returns its size.
    pub(crate) fn alloc(&mut self, size: u64, grow: impl FnOnce(u64) -> Result<u64>) -> Result<Region> {
        let size = size.max(1).next_multiple_of(self.align);
        // The current chunk, then (after a wrap) the following ones.
        while self.at < self.chunks.len() {
            if self.used + size <= self.chunks[self.at] {
                let region = Region { chunk: self.at, offset: self.used, barrier: false };
                self.used += size;
                return Ok(region);
            }
            if self.at + 1 == self.chunks.len() {
                break;
            }
            self.at += 1;
            self.used = 0;
        }
        let want = size.max(CHUNK.min(self.cap));
        let wrap = if self.chunks.is_empty() || self.held() + want <= self.cap { None } else { self.chunks.iter().position(|&c| c >= size) };
        let region = match wrap {
            Some(i) => {
                self.at = i;
                Region { chunk: i, offset: 0, barrier: true }
            }
            None => {
                // Below the cap, or no chunk fits this build: one more chunk.
                let got = grow(if self.chunks.is_empty() || self.held() + want <= self.cap { want } else { size })?;
                if got < size {
                    return Err(Error::Backend("scratch chunk smaller than requested".into()));
                }
                self.chunks.push(got);
                self.at = self.chunks.len() - 1;
                Region { chunk: self.at, offset: 0, barrier: false }
            }
        };
        self.used = size;
        Ok(region)
    }
}

/// A device's free chunks, each with the ticket (fence value, command buffer) of the last list
/// that used it.
pub(crate) struct Pool<C, T> {
    free: Vec<(u64, C, T)>,
}

impl<C, T: Clone> Pool<C, T> {
    pub(crate) fn new() -> Self {
        Self { free: Vec::new() }
    }

    /// A free chunk of exactly `size` bytes whose last list is `done`.
    pub(crate) fn take(&mut self, size: u64, done: impl Fn(&T) -> bool) -> Option<C> {
        let i = self.free.iter().position(|(s, _, t)| *s == size && done(t))?;
        Some(self.free.swap_remove(i).1)
    }

    /// The chunks of a list, free again once `ticket` is done. Returns the done chunks beyond
    /// `KEEP` bytes, for the caller to release.
    pub(crate) fn give_back(&mut self, chunks: Vec<(u64, C)>, ticket: T, done: impl Fn(&T) -> bool) -> Vec<C> {
        self.free.extend(chunks.into_iter().map(|(s, c)| (s, c, ticket.clone())));
        let mut total: u64 = self.free.iter().map(|f| f.0).sum();
        let mut dropped = Vec::new();
        let mut i = 0;
        while total > KEEP && i < self.free.len() {
            if done(&self.free[i].2) {
                let (s, c, _) = self.free.remove(i);
                total -= s;
                dropped.push(c);
            } else {
                i += 1;
            }
        }
        dropped
    }

    /// Every chunk (device teardown, once the GPU is idle).
    pub(crate) fn drain(&mut self) -> Vec<C> {
        self.free.drain(..).map(|f| f.1).collect()
    }
}

/// A list's scratch: the arena and the chunks it holds.
pub(crate) struct ListScratch<C> {
    arena: Arena,
    chunks: Vec<(u64, C)>,
}

impl<C> ListScratch<C> {
    pub(crate) fn new(cap: u64, align: u64) -> Self {
        Self { arena: Arena::new(cap, align), chunks: Vec::new() }
    }

    /// A region of `size` bytes: its chunk, its offset, and whether an acceleration-build barrier
    /// must come before the build. `take(size)` obtains a chunk of `size` bytes.
    pub(crate) fn region(&mut self, size: u64, take: impl FnOnce(u64) -> Result<C>) -> Result<(&C, u64, bool)> {
        let mut fresh = None;
        let region = self.arena.alloc(size, |n| {
            fresh = Some((n, take(n)?));
            Ok(n)
        })?;
        if let Some(chunk) = fresh {
            self.chunks.push(chunk);
        }
        Ok((&self.chunks[region.chunk].1, region.offset, region.barrier))
    }

    pub(crate) fn held(&self) -> u64 {
        self.arena.held()
    }

    pub(crate) fn into_chunks(self) -> Vec<(u64, C)> {
        self.chunks
    }
}
```

- [ ] **Step 4: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib scratch:: 2>&1 | grep -E "^test |test result"`
Expected: the eight `scratch::tests` pass. (`Pool`, `ListScratch` and `cap` are unused until Steps 6–9: expect dead-code warnings until then, none after.)

- [ ] **Step 5: Write test 1 (batched builds)**

Append to `crates/compushady/tests/accel.rs`:

```rust
/// Spec §7 test 1: ray `i` goes down onto block i at x = SPACING * i; writes t, the primitive
/// index, the instance id and the barycentrics.
const BATCH: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(SPACING * id.x + 0.25, 5, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    uint o = id.x * 5;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        float2 b = q.CommittedTriangleBarycentrics();
        result[o] = q.CommittedRayT();
        result[o + 1] = q.CommittedPrimitiveIndex();
        result[o + 2] = q.CommittedInstanceID();
        result[o + 3] = b.x;
        result[o + 4] = b.y;
    }
    else
    {
        result[o] = -1;
    }
}
"#;

/// Block k of the shared buffers: vertices (2k, 0, 0) (2k+1, 0, 0) (2k, 0, 1); indices a
/// degenerate triangle (primitive 0), then the block's triangle starting at vertex k % 3
/// (primitive 1), so each rotation gives other barycentrics.
pub fn batch_buffers(device: &Device, count: u32) -> (Buffer, Buffer) {
    let mut v = Vec::new();
    let mut i = Vec::new();
    for k in 0..count {
        let x = 2.0 * k as f32;
        v.extend_from_slice(&[x, 0.0, 0.0, x + 1.0, 0.0, 0.0, x, 0.0, 1.0]);
        let r = k % 3;
        i.extend_from_slice(&[0u32, 0, 0, r, (r + 1) % 3, (r + 2) % 3]);
    }
    (gpu_buffer(device, &bytes(&v), 0), gpu_buffer(device, &bytes(&i), 0))
}

pub const BATCH_DESC: GeometryDesc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: Some(IndexFormat::U32), max_indices: 6, flags: GeometryFlags { opaque: true, no_duplicate_any_hit: false } };

pub fn batch_geometry<'a>(vertices: &'a Buffer, indices: &'a Buffer, k: u32) -> BlasGeometry<'a> {
    BlasGeometry::Triangles { vertices, vertex_offset: 36 * k as u64, vertex_stride: 12, vertex_count: 3, indices: Some(indices), index_offset: 24 * k as u64, index_count: 6 }
}

/// Trace one ray per block and check every hit (t 5, primitive 1, id 1000 + k, barycentrics of
/// the rotation).
pub fn check_batch(device: &Device, tlas: &Tlas, count: u32) {
    let out = device.create_buffer(BufferDesc { size: 20 * count as u64, stride: 4, ..Default::default() }).unwrap();
    let shader = shaders::hlsl_with(BATCH, "main", "cs_6_5", shaders::CompileOptions { defines: vec![("SPACING".into(), "2".into())], ..Default::default() });
    let c = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(count, 1, 1, &[]).unwrap();
    let r = floats_of(device, &out);
    for k in 0..count as usize {
        let bary = [[0.25, 0.25], [0.25, 0.5], [0.5, 0.25]][k % 3];
        let got = &r[k * 5..k * 5 + 5];
        assert_close(got, &[5.0, 1.0, 1000.0 + k as f32, bary[0], bary[1]], &format!("{:?}: block {k}", device.backend()));
    }
}

#[test]
fn batched_builds() {
    const COUNT: u32 = 100;
    for device in rt_devices() {
        let (v, i) = batch_buffers(&device, COUNT);
        let blases: Vec<Blas> = (0..COUNT).map(|_| device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap()).collect();
        let tlas = device.create_tlas(COUNT).unwrap();
        let mut list = device.create_command_list().unwrap();
        for (k, b) in blases.iter().enumerate() {
            list.build_blas(b, &[batch_geometry(&v, &i, k as u32)], BuildMode::Build).unwrap();
        }
        let after_blases = list.barrier_count();
        let instances: Vec<TlasInstance> = blases.iter().enumerate().map(|(k, b)| TlasInstance::new(b, TlasInstance::IDENTITY, 1000 + k as u32)).collect();
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        let after_tlas = list.barrier_count();
        device.submit(list).unwrap().wait().unwrap();
        check_batch(&device, &tlas, COUNT);
        assert_eq!(after_blases, 0, "{:?}: barriers between independent BLAS builds", device.backend());
        // D3D12 and Vulkan: one barrier; Metal: one encoder boundary.
        assert_eq!(after_tlas, 1, "{:?}: barriers before the TLAS build", device.backend());
        clean(&device);
    }
}
```

`batch_buffers`, `BATCH_DESC`, `batch_geometry`, `check_batch` and `BATCH` move into `tests/accel_common/mod.rs` (with `pub`) so that `tests/scratch_cap.rs` reuses them; only `batched_builds` stays in `tests/accel.rs`.

- [ ] **Step 6: Write test 7 (scratch reuse)**

Create `crates/compushady/tests/scratch_cap.rs` (its own test binary: it sets an environment variable, Q7):

```rust
//! Spec §7 test 7: builds past the list scratch cap reuse regions after a barrier.
mod accel_common;

use accel_common::*;
use compushady::*;

#[test]
fn builds_past_the_scratch_cap() {
    const COUNT: u32 = 10;
    for device in rt_devices() {
        let (v, i) = batch_buffers(&device, COUNT);
        let blases: Vec<Blas> = (0..COUNT).map(|_| device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap()).collect();
        let size = blases[0].scratch_size(BuildMode::Build);
        assert!(size > 0, "{:?}: scratch size", device.backend());
        // The only test of this binary: nothing else reads the environment meanwhile.
        unsafe { std::env::set_var("COMPUSHADY_SCRATCH_CAP", (2 * size).to_string()) };
        let tlas = device.create_tlas(COUNT).unwrap();
        let mut list = device.create_command_list().unwrap();
        for (k, b) in blases.iter().enumerate() {
            list.build_blas(b, &[batch_geometry(&v, &i, k as u32)], BuildMode::Build).unwrap();
        }
        let instances: Vec<TlasInstance> = blases.iter().enumerate().map(|(k, b)| TlasInstance::new(b, TlasInstance::IDENTITY, 1000 + k as u32)).collect();
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        let held = list.scratch_bytes();
        unsafe { std::env::remove_var("COMPUSHADY_SCRATCH_CAP") };
        device.submit(list).unwrap().wait().unwrap();
        check_batch(&device, &tlas, COUNT);
        // The cap plus one build: the largest one (BLAS or TLAS), rounded up to the scratch
        // alignment (at most 256 on every backend here).
        let largest = size.max(tlas.scratch_size(BuildMode::Build)).next_multiple_of(256);
        assert!(held <= 2 * size + largest, "{:?}: {held} bytes of scratch, cap {}", device.backend(), 2 * size);
        assert!(held < COUNT as u64 * size, "{:?}: {held} bytes: no region was reused", device.backend());
        clean(&device);
    }
}
```

If a backend's scratch alignment is above 256 (print `scratch_alignment` on Vulkan), use it in place of 256 and say so in the report; never loosen the bound otherwise.

- [ ] **Step 7: The core hooks**

`crates/compushady/src/backend/mod.rs`, in `trait ResourceImpl`:

```rust
    /// Scratch bytes a build (or update) of this acceleration structure needs (0: not one).
    fn scratch_size(&self, _mode: crate::BuildMode) -> u64 {
        0
    }
```

and in `trait CommandListImpl`:

```rust
    /// Scratch bytes the list holds (tests only; 0 without acceleration structure builds).
    fn debug_scratch_bytes(&self) -> u64 {
        0
    }
```

`crates/compushady/src/accel.rs`, in `impl Blas`:

```rust
    /// Scratch bytes of one build or update (tests).
    #[doc(hidden)]
    pub fn scratch_size(&self, mode: BuildMode) -> u64 {
        self.inner.scratch_size(mode)
    }
```

and the same in `impl Tlas`, reading `self.resource.inner.scratch_size(mode)`.

`crates/compushady/src/command_list.rs`, next to `barrier_count`:

```rust
    /// Scratch bytes this list holds for its builds (tests).
    #[doc(hidden)]
    pub fn scratch_bytes(&self) -> u64 {
        self.inner.debug_scratch_bytes()
    }
```

- [ ] **Step 8: D3D12 — pooled scratch**

1. `crates/compushady/src/backend/d3d12/mod.rs`, `struct Logical` gains `pub(crate) scratch_pool: Mutex<crate::scratch::Pool<ID3D12Resource, u64>>` (initialised with `Mutex::new(crate::scratch::Pool::new())`) and:

```rust
    /// A scratch chunk of `size` bytes: a free one whose list is done, else a new buffer.
    pub(crate) fn take_scratch(&self, size: u64) -> Result<ID3D12Resource> {
        let pooled = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, |&v| self.value_done(v));
        match pooled {
            Some(c) => Ok(c),
            None => raytracing::buffer(self, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
        }
    }

    /// The chunks of a list, free once fence value `value` is reached (0: never submitted).
    pub(crate) fn give_back_scratch(&self, chunks: Vec<(u64, ID3D12Resource)>, value: u64) {
        let dropped = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, value, |&v| self.value_done(v));
        drop(dropped);
    }
```

(Use the existing name and signature of `value_done`; if it takes the value differently, adapt the closures.)

2. `crates/compushady/src/backend/d3d12/raytracing.rs`:
   - `D3d12AccelerationStructure` replaces `scratch_size` with `scratch: [u64; 2]` (build, update), filled from the prebuild info at creation: `[prebuild.ScratchDataSizeInBytes, prebuild.UpdateScratchDataSizeInBytes]`, for BLASes and TLASes alike. `TlasState` loses `scratch`.
   - `impl ResourceImpl for D3d12AccelerationStructure` gains `fn scratch_size(&self, mode: BuildMode) -> u64 { self.scratch[(mode == BuildMode::Update) as usize] }`.
   - `fn record_build_blas(&self, list: &ID3D12GraphicsCommandList, geometry: &[BlasGeometryImpl<'_>], scratch: u64) -> Result<()>` uses `ScratchAccelerationStructureData: scratch` and creates no buffer.
   - `fn record_build_tlas(&self, list, instances, scratch: u64) -> Result<(ID3D12Resource, PendingBlases)>` the same (the upload buffer stays).
3. `crates/compushady/src/backend/d3d12/command_list.rs`:
   - `D3d12CommandList` gains `accel_scratch: crate::scratch::ListScratch<ID3D12Resource>`, created in `fn new` as `ListScratch::new(crate::scratch::cap(), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64)`.
   - A helper on `D3d12CommandList`:

```rust
    /// The GPU address of a scratch region for a build of `size` bytes; a UAV barrier first when
    /// the region was used earlier in the list (past the scratch cap).
    fn scratch_region(&mut self, size: u64) -> Result<u64> {
        let logical = self.logical.clone();
        let (chunk, offset, barrier) = self.accel_scratch.region(size, |n| logical.take_scratch(n))?;
        let address = unsafe { chunk.GetGPUVirtualAddress() } + offset;
        if barrier {
            let list = self.list()?;
            let mut out = Vec::new();
            push_unique_global_uav(&mut out);
            self.emit(&list, &out);
        }
        Ok(address)
    }
```

   (`self.emit` is the existing helper that records barriers and adds them to `barriers_emitted`; if it has another name, use the one `settle` uses.)
   - In `fn record`, the two arms become:

```rust
            Op::BuildTlas { tlas, instances } => {
                // Set everything again after a build (it may leave the list's state undefined).
                self.bound = Bound::default();
                let a = acceleration_structure(tlas)?;
                let scratch = self.scratch_region(a.scratch_size(BuildMode::Build))?;
                let (upload, blases) = a.record_build_tlas(&self.list()?, instances, scratch)?;
                self.keep.push(unknown(&upload)?);
                self.tlas_builds.push(blases);
            }
            Op::BuildBlas { blas, geometry } => {
                self.bound = Bound::default();
                let a = acceleration_structure(blas)?;
                let scratch = self.scratch_region(a.scratch_size(BuildMode::Build))?;
                a.record_build_blas(&self.list()?, geometry, scratch)?;
            }
```

   - In `fn submit`, replace `let value = submitted?;` so the chunks always leave the list there: back with the fence value on success, and on a failure with `executed` (the fence value of segments that did execute even though the signal failed: their builds may still be using the chunks; 0 when nothing executed). Never 0 for work that ran. A list dropped unsubmitted gives them back with 0 in its `Drop` (nothing of it ran):

```rust
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        let value = match submitted {
            Ok(value) => value,
            Err(e) => {
                self.logical.give_back_scratch(chunks, executed);
                return Err(e);
            }
        };
        self.logical.give_back_scratch(chunks, value);
```

   and in `impl Drop for D3d12CommandList`, first thing:

```rust
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        self.logical.give_back_scratch(chunks, 0);
```

   (A submitted list's `Drop`, failed or not, then finds an empty `ListScratch`: `Drop`'s 0 only covers lists that never reached the queue.)
   - `fn debug_scratch_bytes(&self) -> u64 { self.accel_scratch.held() }`.

D3D12 orders UAV accesses to the same memory only with a UAV barrier: builds in distinct regions need none, which is why the BLAS builds record no barriers. The TLAS's AccelWrite → AccelRead hazards already collapse into one global UAV barrier (`push_unique_global_uav`).

- [ ] **Step 9: Vulkan — pooled scratch, batched builds, merged barriers**

1. `crates/compushady/src/backend/vulkan/raytracing.rs`:

```rust
/// A pooled scratch chunk: handles only (the pool lives in `Logical`; a `RawBuffer` would hold
/// an `Arc<Logical>` and keep it alive), destroyed by `Logical`.
pub(crate) struct ScratchChunk {
    pub handles: RawHandles,
    pub address: u64,
}

impl ScratchChunk {
    pub fn new(logical: &Arc<Logical>, size: u64) -> Result<Self> {
        let align = logical.scratch_alignment.max(1);
        let raw = RawBuffer::new(logical, size + align, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let address = raw.address.next_multiple_of(align);
        Ok(Self { handles: raw.into_raw(), address })
    }
}

/// A build waiting for the list to record it, with the inputs its info points to.
pub(crate) struct PreparedBuild {
    pub ty: vk::AccelerationStructureTypeKHR,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub mode: vk::BuildAccelerationStructureModeKHR,
    pub src: vk::AccelerationStructureKHR,
    pub dst: vk::AccelerationStructureKHR,
    pub scratch: u64,
    pub geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    pub ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
}

/// Record `builds` in one call (no barrier between them: distinct structures and scratch).
pub(crate) fn record_builds(logical: &Logical, cmd: vk::CommandBuffer, builds: &mut Vec<PreparedBuild>) -> Result<()> {
    if builds.is_empty() {
        return Ok(());
    }
    let accel = logical.accel.as_ref().ok_or_else(|| Error::Unsupported("ray tracing on this vulkan device".into()))?;
    let infos: Vec<_> = builds
        .iter()
        .map(|b| {
            vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(b.ty)
                .flags(b.flags)
                .mode(b.mode)
                .src_acceleration_structure(b.src)
                .dst_acceleration_structure(b.dst)
                .geometries(&b.geometries)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: b.scratch })
        })
        .collect();
    let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = builds.iter().map(|b| b.ranges.as_slice()).collect();
    unsafe { accel.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
    builds.clear();
    Ok(())
}
```

   - `VulkanAccelerationStructure` replaces `blas_scratch` with `scratch: [u64; 2]` = `[sizes.build_scratch_size, sizes.update_scratch_size]` for BLASes and TLASes; `TlasState` loses `scratch` and `scratch_address`; the free function `scratch()` goes. `impl ResourceImpl` gains `fn scratch_size(&self, mode: BuildMode) -> u64 { self.scratch[(mode == BuildMode::Update) as usize] }`.
   - `record_build_blas` becomes `pub fn prepare_build_blas(&self, geometry: &[BlasGeometryImpl<'_>], scratch: u64) -> Result<PreparedBuild>`: the same checks and `blas_inputs(&self.logical, &self.descs, Some(geometry))`, returning `PreparedBuild { ty: BOTTOM_LEVEL, flags: build_flags(self.flags), mode: BUILD, src: vk::AccelerationStructureKHR::null(), dst: self.handle, scratch, geometries, ranges }` instead of calling `cmd_build_acceleration_structures`.
   - `record_build_tlas` becomes `pub fn prepare_build_tlas(&self, instances: &[TlasInstanceImpl<'_>], scratch: u64) -> Result<(PreparedBuild, RawBuffer, PendingBlases)>`: the same instance upload, then `geometries: vec![instances_geometry(upload.address)]`, `ranges: vec![vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances.len() as u32)]`.
2. `crates/compushady/src/backend/vulkan/mod.rs`, `struct Logical` gains `pub(crate) scratch_pool: Mutex<crate::scratch::Pool<ScratchChunk, u64>>` and:

```rust
    pub(crate) fn take_scratch(self: &Arc<Self>, size: u64) -> Result<ScratchChunk> {
        let pooled = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, |&v| self.value_done(v));
        match pooled {
            Some(c) => Ok(c),
            None => ScratchChunk::new(self, size),
        }
    }

    /// The chunks of a list, free once timeline value `value` is reached (0: never submitted).
    pub(crate) fn give_back_scratch(&self, chunks: Vec<(u64, ScratchChunk)>, value: u64) {
        let dropped = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, value, |&v| self.value_done(v));
        for c in dropped {
            unsafe { c.handles.destroy(&self.device) };
        }
    }
```

   In `impl Drop for Logical`, after the existing device-idle wait and before the device is destroyed: `for c in self.scratch_pool.get_mut().unwrap_or_else(|e| e.into_inner()).drain() { unsafe { c.handles.destroy(&self.device) } }`.
3. `crates/compushady/src/backend/vulkan/command_list.rs`:
   - `VulkanCommandList` gains `accel_scratch: ListScratch<ScratchChunk>` (`ListScratch::new(crate::scratch::cap(), logical.scratch_alignment.max(1))`) and `pending: Vec<PreparedBuild>`.
   - Helpers:

```rust
    /// Record the builds waiting to be merged into one call.
    fn flush_builds(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let cmd = self.cmd()?;
        record_builds(&self.logical, cmd, &mut self.pending)
    }

    /// The address of a scratch region for a build of `size` bytes; past the scratch cap, an
    /// acceleration-build barrier first.
    fn scratch_region(&mut self, size: u64) -> Result<u64> {
        let logical = self.logical.clone();
        let (chunk, offset, barrier) = self.accel_scratch.region(size, |n| logical.take_scratch(n))?;
        let address = chunk.address + offset;
        if barrier {
            self.flush_builds()?;
            let cmd = self.cmd()?;
            let m = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR);
            let stage = vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
            unsafe { self.logical.device.cmd_pipeline_barrier(cmd, stage, stage, vk::DependencyFlags::empty(), &[m], &[], &[]) };
            self.barriers_emitted += 1;
        }
        Ok(address)
    }
```

   - `fn barriers` flushes first when it will record a barrier:

```rust
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()> {
        if barriers.iter().any(|b| b.hazard() || b.widens()) {
            self.flush_builds()?;
        }
        let cmd = self.cmd()?;
        self.barriers_emitted += record_barriers(&self.logical, cmd, barriers)?;
        Ok(())
    }
```

   - `fn record`: every op except `BuildBlas`/`BuildTlas` starts with `self.flush_builds()?;` (put it once before the `match`, and skip it for the two build arms with `if !matches!(op, Op::BuildBlas { .. } | Op::BuildTlas { .. }) { self.flush_builds()?; }`). The two arms become:

```rust
            Op::BuildTlas { tlas, instances } => {
                let a = acceleration_structure(tlas)?;
                let scratch = self.scratch_region(a.scratch_size(BuildMode::Build))?;
                let (build, upload, blases) = a.prepare_build_tlas(instances, scratch)?;
                self.pending.push(build);
                self.keep.push(upload);
                self.tlas_builds.push(blases);
            }
            Op::BuildBlas { blas, geometry } => {
                let a = acceleration_structure(blas)?;
                let scratch = self.scratch_region(a.scratch_size(BuildMode::Build))?;
                self.pending.push(a.prepare_build_blas(geometry, scratch)?);
            }
```

   - `fn full_barrier`, `fn settle` and `fn submit` call `self.flush_builds()?` first (before anything they record or before ending the command buffer). Vulkan has no `settle` of its own (it uses the trait default): add a `settle` override that calls `self.flush_builds()` and then does what the default does.
   - `fn submit`: take the chunks out before `logical.submit_list` and give them back with the timeline value on success. `submit_list` has no "executed" value to report, and a failed `vkQueueSubmit` (device lost) may leave work running, so any error gives them back with `crate::scratch::NEVER` (they stay in the pool until the device drops):

```rust
        let chunks = std::mem::replace(&mut self.accel_scratch, ListScratch::new(0, 1)).into_chunks();
        let value = match logical.submit_list(list, if needs_prefix { Some(&mut prefix) } else { None }) {
            Ok(value) => value,
            Err(e) => {
                self.logical.give_back_scratch(chunks, crate::scratch::NEVER);
                return Err(e);
            }
        };
        self.logical.give_back_scratch(chunks, value);
        prefix_result?;
```

     `Drop` (add one if the list has none) gives the remaining chunks back with value 0: it only sees lists that never reached the queue.
   - `fn debug_scratch_bytes(&self) -> u64 { self.accel_scratch.held() }`.
   - In `fn record_barriers`, identical memory barriers of one stage pair count once: replace `VkBarrier::Memory(m) => groups[index].2.push(m),` with

```rust
            VkBarrier::Memory(m) => {
                // A hundred BLASes read by one TLAS build: one barrier, not a hundred.
                if groups[index].2.iter().any(|e| e.src_access_mask == m.src_access_mask && e.dst_access_mask == m.dst_access_mask) {
                    continue;
                }
                groups[index].2.push(m)
            }
```

The `continue` skips `emitted += 1`, so the count is of barriers recorded.

- [ ] **Step 10: Metal — pooled scratch**

1. `crates/compushady/src/backend/metal/mod.rs`, `struct Gpu` gains `pub scratch_pool: Mutex<crate::scratch::Pool<Retained<ProtocolObject<dyn MTLBuffer>>, Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>>` and:

```rust
fn cb_done(t: &Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) -> bool {
    t.as_ref().is_none_or(|cb| matches!(cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error))
}

impl Gpu {
    pub(crate) fn take_scratch(&self, size: u64) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let pooled = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, cb_done);
        match pooled {
            Some(c) => Ok(c),
            None => raytracing::new_scratch(self, size as usize),
        }
    }

    pub(crate) fn give_back_scratch(&self, chunks: Vec<(u64, Retained<ProtocolObject<dyn MTLBuffer>>)>, cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) {
        drop(self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, cb, cb_done));
    }
}
```

   (`Buffer` in `metal/raytracing.rs` is the alias of `Retained<ProtocolObject<dyn MTLBuffer>>`; use it if it is visible in `mod.rs`. `new_scratch` becomes `pub(crate)`.)
2. `crates/compushady/src/backend/metal/raytracing.rs`: `MetalAccel` gains `scratch: [u64; 2]` (`[sizes.buildScratchBufferSize(), sizes.refitScratchBufferSize()]`, as `u64`); `TlasState` loses its scratch buffer; `impl ResourceImpl` gains `scratch_size` as on D3D12. `record_build_blas` and `record_build_tlas` gain `scratch: &Buffer, offset: usize` and pass them to `buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset` in place of their own buffers. `new_tlas`'s empty build at creation keeps its own temporary scratch (`new_scratch` with the build size), released after the `gpu.submit` it already waits for.
3. `crates/compushady/src/backend/metal/command_list.rs`: `MetalCommandList` gains `accel_scratch: ListScratch<Buffer>` (`ListScratch::new(crate::scratch::cap(), 256)`). Before each `encoder_for(Kind::Accel, ..)` of the two build arms, take the region and split on reuse:

```rust
                let gpu = self.gpu.clone();
                let (chunk, offset, barrier) = self.accel_scratch.region(a.scratch_size(BuildMode::Build), |n| gpu.take_scratch(n))?;
                let (chunk, offset) = (chunk.clone(), offset as usize);
                // A reused region: the builds before it must finish first (a new encoder).
                self.split |= barrier;
```

   then pass `&chunk, offset` to `record_build_*`. In `record_build_tlas`, the size check `sizes.accelerationStructureSize > self.accel.size() || sizes.buildScratchBufferSize > state.scratch.length()` becomes `sizes.accelerationStructureSize > self.accel.size() || sizes.buildScratchBufferSize as u64 > self.scratch[0]` (the region is `scratch[0]` bytes), and `TlasState.scratch` goes (`record_build_blas` has no such check). (`self.gpu` is the list's `Arc<Gpu>` or equivalent; `split` is reset by `begin` as for other splits — check that it is, and reset it after `encoder_for` if not.) `fn submit` gives the chunks back with the committed command buffer (`Some(cb.clone())`), `Drop` with `None`; `fn debug_scratch_bytes(&self) -> u64 { self.accel_scratch.held() }`.

A Metal commit does not fail part-way: a list that reached `commit` gives its chunks back with its command buffer, so a pooled chunk is never handed out while a build that ran still uses it.

Metal tracks hazards of tracked buffers (the scratch chunks are private, tracked buffers) across encoders, and the split opens a new encoder: the reuse is ordered. Within one acceleration structure encoder, builds of distinct structures with distinct scratch need nothing.

- [ ] **Step 11: Run the tests**

GPU check first, then on each of D3D12 and Vulkan:

Run: `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --test accel --test scratch_cap -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"`
Expected: all pass (`batched_builds`, `builds_past_the_scratch_cap` new).

Run: `COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady --test accel --test scratch_cap -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"`
Expected: all pass with no validation reports. A `VUID-vkCmdBuildAccelerationStructuresKHR-*` about overlapping scratch means two regions of one batched call overlap: check `Arena` alignment against `scratch_alignment`. A `SYNC-HAZARD` between builds means a barrier is missing on reuse.

Sync validation does not see the host-side fence check that frees a pooled chunk, so it may report a WAW `SYNC-HAZARD` on the first build into a chunk taken from the pool. If W2 or L shows one, record a memory barrier (`ACCELERATION_STRUCTURE_BUILD` write to `ACCELERATION_STRUCTURE_BUILD` read and write) before the first build of a list into a chunk it took from the pool, do not count it in `barriers_emitted` (it orders nothing inside the list, and `batched_builds` counts the list's own dependencies), and say so in the report.

If `batched_builds` reports 2 barriers before the TLAS on D3D12, print the barriers (`COMPUSHADY_TEST_DEBUG=1` and the D3D12 debug layer) and find the second dependency; do not change the expected count.

- [ ] **Step 12: The full gate**

W (W2 with `--test accel --test scratch_cap`), WASM (the new `scratch` module compiles on wasm: `cap`, `Pool` and `ListScratch` are used only by native backends, so mark them `#[cfg_attr(target_arch = "wasm32", allow(dead_code))]` if the wasm build warns), commit, L and M. New tests: eight `scratch::tests`, `batched_builds`, `builds_past_the_scratch_cap`.

- [ ] **Step 13: Commit**

```bash
git add -- crates/compushady/src/scratch.rs crates/compushady/tests/scratch_cap.rs
git commit -m "Pool acceleration structure scratch and batch builds" -- crates/compushady/src/scratch.rs crates/compushady/tests/scratch_cap.rs crates/compushady/src/lib.rs crates/compushady/src/accel.rs crates/compushady/src/command_list.rs crates/compushady/src/backend crates/compushady/tests/accel.rs crates/compushady/tests/accel_common/mod.rs
```

---

### Task 3: Updates (refits)

`BuildMode::Update` refits a BLAS or TLAS built with `allow_update` (spec §3.2, §4, §7 test 5): `PERFORM_UPDATE` on D3D12, `UPDATE` on Vulkan, a refit encoder command on Metal, each in place (source = destination) with the update scratch size.

**Files:**
- Modify: `crates/compushady/src/accel.rs` (`AccelList::check_update`), `crates/compushady/src/command_list.rs` (`fn build_blas`, `fn build_tlas`), `crates/compushady/src/backend/mod.rs` (`Op::BuildBlas`/`Op::BuildTlas` gain `mode`)
- Modify: `crates/compushady/src/backend/d3d12/{raytracing.rs,command_list.rs}`, `backend/vulkan/{raytracing.rs,command_list.rs}`, `backend/metal/{raytracing.rs,command_list.rs}`
- Test: `crates/compushady/src/accel.rs` (unit tests), `crates/compushady/tests/accel.rs` (test 5; `build_validation`'s last assertion)

**Interfaces:**
- Consumes: Task 1's `AccelList`, `Built`, `SubmitCheck::Same`, `AccelState { flags, .. }`; Task 2's `scratch_size(mode)`, `scratch_region`, D3D12 `record_build_*(.., scratch)`, Vulkan `prepare_build_*(.., scratch)`, Metal `record_build_*(.., scratch, offset)`.
- Produces: `AccelList::check_update(&mut self, state: &Arc<AccelState>, built: &Built) -> Result<()>`; `Op::BuildBlas { blas, geometry, mode: BuildMode }`, `Op::BuildTlas { tlas, instances, mode: BuildMode }`; the backend record functions gain a trailing `mode: BuildMode` (D3D12 `record_build_blas(list, geometry, scratch, mode)`, `record_build_tlas(list, instances, scratch, mode)`; Vulkan `prepare_build_blas(geometry, scratch, mode)`, `prepare_build_tlas(instances, scratch, mode)`; Metal `record_build_blas(enc, geometry, residency, scratch, offset, mode)`, `record_build_tlas(enc, instances, residency, scratch, offset, mode)`).

- [ ] **Step 1: Write the unit tests of the update checks**

Add to the test module of `crates/compushady/src/accel.rs`:

```rust
    fn updatable() -> Arc<AccelState> {
        Arc::new(AccelState::new(AccelKind::Blas(vec![tri(VertexFormat::F32x3, None)]), AccelFlags { allow_update: true, ..Default::default() }))
    }

    fn three() -> Built {
        Built::Blas(vec![Shape::Triangles { vertices: 3, indices: 0 }])
    }

    #[test]
    fn updates_need_allow_update_and_a_build() {
        let fixed = Arc::new(AccelState::new(AccelKind::Blas(vec![tri(VertexFormat::F32x3, None)]), AccelFlags::default()));
        let mut list = AccelList::default();
        list.record(&fixed, three());
        assert!(list.check_update(&fixed, &three()).is_err(), "no allow_update");
        let state = updatable();
        let mut list = AccelList::default();
        assert!(list.check_update(&state, &three()).is_err(), "no build before");
        list.record(&state, three());
        assert!(list.check_update(&state, &three()).is_ok(), "built earlier in the list");
        assert!(list.check_update(&state, &Built::Blas(vec![Shape::Triangles { vertices: 6, indices: 0 }])).is_err(), "other counts");
    }

    #[test]
    fn updates_of_submitted_builds_are_checked_again_at_submit() {
        let state = updatable();
        let mut first = AccelList::default();
        first.record(&state, three());
        first.commit();
        let mut list = AccelList::default();
        assert!(list.check_update(&state, &three()).is_ok());
        assert!(list.check_submit().is_ok());
        // another list rebuilt it with other counts meanwhile
        let mut other = AccelList::default();
        other.record(&state, Built::Blas(vec![Shape::Triangles { vertices: 6, indices: 0 }]));
        other.commit();
        assert!(list.check_submit().is_err());
    }

    #[test]
    fn tlas_updates_keep_blases_and_flags() {
        let tlas = Arc::new(AccelState::new(AccelKind::Tlas { max_instances: 4 }, AccelFlags { allow_update: true, ..Default::default() }));
        let (a, b, c) = (updatable(), updatable(), updatable());
        let d = InstanceFlags::default();
        let at = |s: &Arc<AccelState>, f: InstanceFlags| (Arc::downgrade(s), f);
        let mut list = AccelList::default();
        let built = Built::Tlas(vec![at(&a, d), at(&b, d)]);
        list.record(&tlas, built.clone());
        assert!(list.check_update(&tlas, &built).is_ok());
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d)])).is_err(), "instance count");
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d), at(&c, d)])).is_err(), "BLAS reference");
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d), at(&b, InstanceFlags { no_cull: true, ..Default::default() })])).is_err(), "instance flags");
    }

    #[test]
    fn a_blas_created_after_a_dropped_one_is_another_blas() {
        let tlas = Arc::new(AccelState::new(AccelKind::Tlas { max_instances: 1 }, AccelFlags { allow_update: true, ..Default::default() }));
        let old = updatable();
        let mut list = AccelList::default();
        list.record(&tlas, Built::Tlas(vec![(Arc::downgrade(&old), InstanceFlags::default())]));
        drop(old);
        // Whatever address the allocator gives the new state, the update names another BLAS.
        let new = updatable();
        assert!(list.check_update(&tlas, &Built::Tlas(vec![(Arc::downgrade(&new), InstanceFlags::default())])).is_err());
    }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -j 8 -p compushady --lib accel:: 2>&1 | tail -5`
Expected: compile error, `check_update` not found.

- [ ] **Step 3: Write `check_update`**

In `impl AccelList` of `crates/compushady/src/accel.rs`:

```rust
    /// An update of `state` to `built` (spec §3.2): the structure allows updates, and its last
    /// build (earlier in this list, else submitted: Q6) has the same counts, or the same
    /// instances' BLASes and flags. An update that relies on a submitted build is checked
    /// again at submit.
    pub(crate) fn check_update(&mut self, state: &Arc<AccelState>, built: &Built) -> Result<()> {
        if !state.flags.allow_update {
            return Err(Error::Value("update of an acceleration structure created without allow_update".into()));
        }
        let (last, submitted) = match self.built.get(&state.key()) {
            Some((_, b)) => (b.clone(), false),
            None => match state.submitted() {
                Some(b) => (b, true),
                None => return Err(Error::Value("update of an acceleration structure that no earlier build (in this list or a submitted one) has built".into())),
            },
        };
        if &last != built {
            return Err(Error::Value(match built {
                Built::Blas(_) => "a BLAS update must keep the vertex, index and box counts of the build it refits".into(),
                Built::Tlas(_) => "a TLAS update must keep the instance count, BLASes and instance flags of the build it refits".into(),
            }));
        }
        if submitted {
            self.checks.push(SubmitCheck::Same(state.clone(), last));
        }
        Ok(())
    }
```

- [ ] **Step 4: Run the unit tests**

Run: `cargo test -j 8 -p compushady --lib accel:: 2>&1 | grep -E "^test |test result"`
Expected: the ten `accel::tests` pass.

- [ ] **Step 5: Record updates in the command list**

1. `crates/compushady/src/backend/mod.rs`: `Op::BuildTlas { tlas, instances, mode: crate::BuildMode }`, `Op::BuildBlas { blas, geometry, mode: crate::BuildMode }`.
2. `crates/compushady/src/command_list.rs`, `fn build_blas`: replace the `Unsupported` block with

```rust
        if mode == BuildMode::Update {
            self.accel.check_update(&blas.state, &built)?;
        }
```

   after `self.touch(&mut uses, &blas.inner, Access::AccelWrite, Stages::ACCEL_BUILD);` add

```rust
        if mode == BuildMode::Update {
            // The BLAS is the update's source too (spec §3.4).
            self.touch(&mut uses, &blas.inner, Access::AccelRead, Stages::ACCEL_BUILD);
        }
```

   and pass `mode` in `Op::BuildBlas { blas: blas.inner.as_ref(), geometry: &list, mode }`.
3. `fn build_tlas`: the same with `self.accel.check_update(&tlas.state, &Tlas::built(instances))?`, the `AccelRead` touch on `tlas.resource.inner`, and `mode` in `Op::BuildTlas`. (`add_use` folds the read into the write: one use, `AccelWrite`.)

- [ ] **Step 6: D3D12**

In `crates/compushady/src/backend/d3d12/raytracing.rs`, both record functions gain `mode: BuildMode`:

```rust
        let update = mode == BuildMode::Update;
        let mut inputs = blas_inputs(&descs, self.flags);
        if update {
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: self.gpu_address(),
            Inputs: inputs,
            // In place: the source is the destination.
            SourceAccelerationStructureData: if update { self.gpu_address() } else { 0 },
            ScratchAccelerationStructureData: scratch,
        };
```

(`record_build_tlas` the same on its TLAS inputs: `Flags: build_flags(self.flags) | PERFORM_UPDATE` when updating.) In `crates/compushady/src/backend/d3d12/command_list.rs`, the arms take `mode` from the op, size the region with `a.scratch_size(mode)` and pass `mode` on.

- [ ] **Step 7: Vulkan**

In `crates/compushady/src/backend/vulkan/raytracing.rs`, `prepare_build_blas` and `prepare_build_tlas` gain `mode: BuildMode` and set

```rust
            mode: if mode == BuildMode::Update { vk::BuildAccelerationStructureModeKHR::UPDATE } else { vk::BuildAccelerationStructureModeKHR::BUILD },
            src: if mode == BuildMode::Update { self.handle } else { vk::AccelerationStructureKHR::null() },
```

in the `PreparedBuild`. In `crates/compushady/src/backend/vulkan/command_list.rs`, the arms take `mode` from the op, size the region with `a.scratch_size(mode)` and pass `mode` on. An in-place update in a batched call is allowed (`src == dst` of one info; Vulkan forbids only overlap between different infos).

- [ ] **Step 8: Metal**

In `crates/compushady/src/backend/metal/raytracing.rs`, `record_build_blas` and `record_build_tlas` gain `mode: BuildMode`; where they call `buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset`, an update calls instead

```rust
            unsafe { enc.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(&self.accel, &desc, None, Some(scratch), offset) };
```

(`destination: None`: in place.) The descriptor is the same one a build uses, with the build's buffers and counts. In `crates/compushady/src/backend/metal/command_list.rs`, the arms take `mode` from the op, size the region with `a.scratch_size(mode)` and pass `mode` on. Check the selector's argument types against objc2-metal 0.3.2 (`grep -rn "fn refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset" ~/.cargo/registry/src/*/objc2-metal-0.3.2/src/generated/` on the Mac): the code wins.

- [ ] **Step 9: Write test 5**

In `crates/compushady/tests/accel.rs`, replace the last assertion of `build_validation` (updates are no longer `Unsupported`) with

```rust
        // `blas` was built without allow_update
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_blas(&blas, &[tri(3, Some(&i), 0, 3)], BuildMode::Update), Err(Error::Value(_))));
```

and append:

```rust
/// A triangle at height `y` covering x = z = 0.25.
fn at_height(y: f32) -> Vec<u8> {
    bytes(&[0.0f32, y, 0.0, 1.0, y, 0.0, 0.0, y, 1.0])
}

/// Spec §7 test 5: a BLAS whose vertices moved up by 1 is updated, then a TLAS whose instance
/// moved up by 2; rays down from y = 10 see each move.
#[test]
fn updates() {
    for device in rt_devices() {
        let updatable = AccelFlags { allow_update: true, ..Default::default() };
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 6, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let v = gpu_buffer(&device, &at_height(0.0), 0);
        let geometry = |count| BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: count, indices: None, index_offset: 0, index_count: 0 };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: updatable }).unwrap();
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 2, flags: updatable }).unwrap();
        let at = [[0.25f32, 0.25]];
        // an update before any build
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_blas(&blas, &[geometry(3)], BuildMode::Update), Err(Error::Value(_))), "{:?}: update before a build", device.backend());
        // build, then update in the same list (both allowed)
        list.build_blas(&blas, &[geometry(3)], BuildMode::Build).unwrap();
        list.build_blas(&blas, &[geometry(3)], BuildMode::Update).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 1)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_close(&trace(&device, &tlas, &at, "RAY_FLAG_NONE", false)[0][..1], &[10.0], &format!("{:?}: built", device.backend()));
        // the vertices move up by 1: BLAS update, then the TLAS (its bounds changed)
        let staging = device.create_buffer(BufferDesc { size: 36, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&at_height(1.0), 0).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&staging, &v, &CopyRegion::default()).unwrap();
        list.build_blas(&blas, &[geometry(3)], BuildMode::Update).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 1)], BuildMode::Update).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_close(&trace(&device, &tlas, &at, "RAY_FLAG_NONE", false)[0][..1], &[9.0], &format!("{:?}: BLAS update", device.backend()));
        // the instance moves up by 2
        let up = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.update(&[TlasInstance::new(&blas, up, 1)]).unwrap();
        assert_close(&trace(&device, &tlas, &at, "RAY_FLAG_NONE", false)[0][..1], &[7.0], &format!("{:?}: TLAS update", device.backend()));
        // errors: other counts, other BLAS, other instance count, other flags
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.build_blas(&blas, &[geometry(6)], BuildMode::Update)), "{:?}: vertex count", device.backend());
        let other = device.create_blas(&[geometry(3)]).unwrap();
        assert!(value(list.build_tlas(&tlas, &[TlasInstance::new(&other, up, 1)], BuildMode::Update)), "{:?}: BLAS reference", device.backend());
        assert!(value(list.build_tlas(&tlas, &[TlasInstance::new(&blas, up, 1), TlasInstance::new(&blas, up, 2)], BuildMode::Update)), "{:?}: instance count", device.backend());
        let flags = InstanceFlags { no_cull: true, ..Default::default() };
        assert!(value(list.build_tlas(&tlas, &[TlasInstance { flags, ..TlasInstance::new(&blas, up, 1) }], BuildMode::Update)), "{:?}: instance flags", device.backend());
        // ids, masks and hit groups may change
        list.build_tlas(&tlas, &[TlasInstance { mask: 0x0f, hit_group: 3, ..TlasInstance::new(&blas, up, 9) }], BuildMode::Update).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(trace(&device, &tlas, &at, "RAY_FLAG_NONE", false)[0][2], 9.0, "{:?}: new id", device.backend());
        // a TLAS created without allow_update
        let fixed = device.create_tlas(1).unwrap();
        fixed.build(&[TlasInstance::new(&blas, up, 1)]).unwrap();
        assert!(value(fixed.update(&[TlasInstance::new(&blas, up, 1)])), "{:?}: TLAS without allow_update", device.backend());
        // an update relying on a submitted build, which another list rebuilds with two
        // instances before it is submitted: an error at submit
        let mut stale = device.create_command_list().unwrap();
        stale.build_tlas(&tlas, &[TlasInstance::new(&blas, up, 1)], BuildMode::Update).unwrap();
        let mut rebuild = device.create_command_list().unwrap();
        rebuild.build_tlas(&tlas, &[TlasInstance::new(&blas, up, 1), TlasInstance::new(&blas, TlasInstance::IDENTITY, 2)], BuildMode::Build).unwrap();
        device.submit(rebuild).unwrap().wait().unwrap();
        assert!(matches!(device.submit(stale), Err(Error::Value(_))), "{:?}: stale update", device.backend());
        clean(&device);
    }
}
```

`trace` reads `origins[0]` at 0.25, 0.25: with mask 0x0f the instance still matches the query's `0xff`. The `blas` is `geometry(3)` throughout, so `geometry(6)` differs only in count.

- [ ] **Step 10: Run the tests**

GPU check, then for `d3d12` and `vulkan` (Vulkan with `COMPUSHADY_TEST_DEBUG=1`):

Run: `COMPUSHADY_TEST_BACKEND=vulkan COMPUSHADY_TEST_DEBUG=1 cargo test -j 8 -p compushady --test accel -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"`
Expected: all pass, `updates` included, with no validation reports. A `VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03667` (update of a structure built without `ALLOW_UPDATE`) means the flags differ between the build and the update: both must use `build_flags(self.flags)`.

- [ ] **Step 11: The full gate**

W (W2 as in Task 2), WASM, commit, L, M. New: four `accel::tests`, `updates`.

- [ ] **Step 12: Commit**

```bash
git commit -m "Update acceleration structures in place" -- crates/compushady/src/accel.rs crates/compushady/src/command_list.rs crates/compushady/src/backend crates/compushady/tests/accel.rs
```

---

### Task 4: Ray queries in Metal rasterizers

A `Rasterizer` with a TLAS among its SRVs works on Metal: the vertex and fragment stages get the acceleration structure at the buffer slot SPIRV-Cross assigned, and the TLAS's BLASes are resident for those stages (spec §4.3, §7 test 6). Mesh pipelines refuse it (Q8).

**Files:**
- Modify: `crates/compushady/src/backend/metal/rasterizer.rs` (`fn check_slot`, `fn bind_all`, `fn prepare`, `fn encode_draw`), `crates/compushady/src/backend/metal/raytracing.rs` (`fn bind_render`)
- Test: `crates/compushady/tests/accel.rs` (test 6)

**Interfaces:**
- Consumes: `MetalAccel` (its `accel` and the TLAS's `resident` BLAS list, as `fn bind` uses them for compute); SPIRV-Cross graphics MSL, which already maps a `RaytracingAccelerationStructure` to a buffer slot (`spirv_cross_compile.rs` treats it as `Kind::Buffer`, MSL 2.4).
- Produces: `MetalAccel::resident(&self, &Residency<'_>) -> Vec<Accel>` (private), `MetalAccel::bind_render(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, vertex: Option<usize>, fragment: Option<usize>, residency: &mut Residency<'_>) -> Result<()>`.

- [ ] **Step 1: Write test 6**

Append to `crates/compushady/tests/accel.rs`:

```rust
/// A full-screen triangle; each pixel traces a ray along -z from (u, v, 1), u and v in [0, 1]
/// across the target, and writes 1 on a hit.
const RASTER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}

float4 ps(float4 position : SV_Position) : SV_Target
{
    RayDesc ray;
    ray.Origin = float3(position.x / 16.0, position.y / 16.0, 1);
    ray.Direction = float3(0, 0, -1);
    ray.TMin = 0;
    ray.TMax = 10;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float4(1, 1, 1, 1) : float4(0, 0, 0, 1);
}
"#;

/// Spec §7 test 6: a quad over x in [0, 0.5] (the left half of the target) at z = 0.
#[test]
fn ray_queries_in_a_rasterizer() {
    for device in rt_devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no rasterizer", device.backend());
            continue;
        }
        let quad = [[0.0f32, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let v = gpu_buffer(&device, &bytes(&quad.concat()), 0);
        let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 6, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance { flags: InstanceFlags { no_cull: true, ..Default::default() }, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0) }]).unwrap();
        let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(RASTER, "vs", "vs_6_5"), &shaders::hlsl(RASTER, "ps", "ps_6_5"), RasterizerDesc { rtv: &[&target], srv: &[tlas.resource()], ..Default::default() })
            .unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        let pixels = rb.readback2d(target.row_pitch(), 16, 16, 4).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let red = pixels[(y * 16 + x) * 4];
                assert_eq!(red, if x < 8 { 255 } else { 0 }, "{:?}: pixel ({x}, {y})", device.backend());
            }
        }
        clean(&device);
    }
}
```

Pixel centres are at (x + 0.5) / 16: columns 0–7 are below 0.5, columns 8–15 above; no ray lands on the edge.

- [ ] **Step 2: Run it on Windows**

GPU check, then:

Run: `COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady --test accel ray_queries_in_a_rasterizer -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"` (and `vulkan`)
Expected: PASS on both (D3D12 and Vulkan already bind TLASes in graphics pipelines). If it fails there, the test is wrong: fix the test, not the backends, and say how in the report.

- [ ] **Step 3: Commit the test, and see it fail on the Mac**

```bash
git commit -m "Test ray queries in rasterizers" -- crates/compushady/tests/accel.rs
git -c core.autocrlf=false archive HEAD | ssh roberta@192.168.173.5 "rm -rf ~/compushady-accel && mkdir -p ~/compushady-accel && tar -x -C ~/compushady-accel && cd ~/compushady-accel && find . -exec touch {} +"
ssh roberta@192.168.173.5 '. ~/.cargo/env && cd ~/compushady-accel && COMPUSHADY_TEST_BACKEND=metal cargo test -j 8 -p compushady --test accel ray_queries_in_a_rasterizer -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"'
```

Expected: FAIL with "acceleration structures cannot be bound to a Rasterizer on Metal".

- [ ] **Step 4: Bind TLASes in render encoders**

1. `crates/compushady/src/backend/metal/raytracing.rs`: factor the BLAS lookup out of `fn bind` (compute) and add the render variant:

```rust
    /// The BLASes this TLAS references for work recorded now: this list's last pending build
    /// of it, else its last submitted one.
    fn resident(&self, residency: &Residency<'_>) -> Vec<Accel> {
        let Some(shared) = &self.tlas else { return Vec::new() };
        match residency.pending.iter().rev().find(|p| Arc::ptr_eq(&p.state, shared)) {
            Some(p) => p.resident.clone(),
            None => shared.lock().unwrap().resident.clone(),
        }
    }

    pub(crate) fn bind(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, index: usize, residency: &mut Residency<'_>) {
        unsafe { enc.setAccelerationStructure_atBufferIndex(Some(&self.accel), index) };
        for blas in &self.resident(residency) {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**blas);
            enc.useResource_usage(r, MTLResourceUsage::Read);
            // useResource does not retain: kept until the work completes.
            residency.keep.push(r.retain());
        }
    }

    /// Bind this TLAS to the vertex and/or fragment stage of a render encoder, and make its
    /// BLASes resident for those stages (their references are only in the TLAS).
    pub(crate) fn bind_render(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, vertex: Option<usize>, fragment: Option<usize>, residency: &mut Residency<'_>) -> Result<()> {
        if self.tlas.is_none() {
            return Err(Error::Value("only a TLAS can be bound to a pipeline".into()));
        }
        let mut stages = MTLRenderStages::empty();
        if let Some(slot) = vertex {
            unsafe { enc.setVertexAccelerationStructure_atBufferIndex(Some(&self.accel), slot) };
            stages |= MTLRenderStages::Vertex;
        }
        if let Some(slot) = fragment {
            unsafe { enc.setFragmentAccelerationStructure_atBufferIndex(Some(&self.accel), slot) };
            stages |= MTLRenderStages::Fragment;
        }
        for blas in &self.resident(residency) {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**blas);
            enc.useResource_usage_stages(r, MTLResourceUsage::Read, stages);
            residency.keep.push(r.retain());
        }
        Ok(())
    }
```

   (`Accel` is the file's alias of the retained acceleration structure; `resident` is the `PendingTlas`/`TlasState` field `fn bind` reads today — use the names the code has.)
2. `crates/compushady/src/backend/metal/rasterizer.rs`:
   - `fn check_slot(class, index, r, bindless)` is a free function with no pipeline knowledge: it gains `mesh: bool`. Its two callers pass it: `MetalRasterizer::new` (whether `geometry` is the mesh variant; compute it before the `check_slot` loop, which runs before the `let (pipeline, mesh) = match geometry` that sets it today) and `RasterizerImpl::bind` (`self.mesh.is_some()`). In the non-bindless path, an SRV (`class == 1`) may hold a `MetalAccel` that is a TLAS; with `mesh` it returns `Err(Error::Unsupported("acceleration structures in mesh pipelines on Metal".into()))` (Q8). Delete "(acceleration structures cannot be bound to a Rasterizer on Metal)" from the `MetalResource` downcast error. The bindless branch keeps rejecting anything but a `MetalResource`, `MetalAccel` included: bindless TLAS slots are not part of this step.
   - `fn bind_all`: where it walks SRVs and sets vertex/fragment buffers by the `msl_graphics` slot of each stage, a `MetalAccel` goes through `a.bind_render(enc, vertex_slot, fragment_slot, residency)` instead of `setVertexBuffer`/`setFragmentBuffer`. `bind_all` gains a `residency: &mut Residency<'_>` argument, and so does its caller `fn prepare`; `prepare`'s caller `fn encode_draw` (all three in `metal/rasterizer.rs`) already takes the list's `residency` and passes it on.
   - A bindless or heap rasterizer that reaches a TLAS through a descriptor heap goes through `bind_heap`'s `useResource_usage_stages`: add the TLAS's BLASes there as well, with the same stages, through `MetalAccel::resident`.

- [ ] **Step 5: Run it on the Mac**

Commit with Step 7's command, copy (Global Constraints), then:

Run: `ssh roberta@192.168.173.5 '. ~/.cargo/env && cd ~/compushady-accel && for b in metal vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady --test accel -- --test-threads=1 2>&1 | grep -E "^test |test result|panicked"; done'`
Expected: every `accel` test passes on Metal; on MoltenVK the tests pass or print `skipped:` (no ray queries there).

- [ ] **Step 6: The full gate**

W, WASM, L, M (the code change is Metal-only, so W, WASM and L check the new test on the other backends). New: `ray_queries_in_a_rasterizer`.

- [ ] **Step 7: Commit**

```bash
git commit -m "Ray queries in Metal rasterizers" -- crates/compushady/src/backend/metal
```

(Steps 5–6 run on this commit; fixes go in a follow-up commit by path.)

---

### Task 5: C API and Python

The C API and Python reach everything of Tasks 1–3 (spec §5, Q4, Q10); Python mirrors spec §7 tests 1, 5 and 6, and the C API is tested on `build_blas` and an update (test 9). Existing C and Python calls keep their arguments.

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs` (new constants and structs after the ray tracing block that holds `compushady_device_create_tlas`; `compushady_tlas_build`; `compushady_command_list_build_tlas`; new `compushady_device_create_blas_with`, `compushady_device_create_tlas_with`, `compushady_command_list_build_blas`)
- Modify: `python/compushady/_native.py` (`_sig` declarations, `GeometryDesc`, `Device.create_blas_with`, `Device.create_tlas`, `CommandList.build_blas`, `CommandList.build_tlas`), `python/compushady/__init__.py` (constants, `TriangleGeometry`, `AabbGeometry`, `BLAS`, `TLASInstance`, `TLAS`, `CommandList.build_blas`/`build_tlas`)
- Create: `test/test_accel.py`
- Modify: `test/test_capi.py`

**Interfaces:**
- Consumes: Tasks 1–3's public Rust API (`create_blas_with`, `create_tlas_with`, `CommandList::build_blas`/`build_tlas` with `BuildMode`, the description and flag types).
- Produces (C): constants `COMPUSHADY_GEOMETRY_TRIANGLES` 0, `_AABBS` 1; `COMPUSHADY_VERTEX_F32X3` 0, `_F16X4` 1, `_SNORM16X4` 2; `COMPUSHADY_INDEX_U32` 0, `_U16` 1, `_NONE` 2; `COMPUSHADY_GEOMETRY_NON_OPAQUE` 1, `_NO_DUPLICATE_ANY_HIT` 2; `COMPUSHADY_PREFER_FAST_TRACE` 0, `_FAST_BUILD` 1; `COMPUSHADY_BUILD` 0, `COMPUSHADY_UPDATE` 1; `COMPUSHADY_INSTANCE_NO_CULL` 1, `_FRONT_CCW` 2, `_FORCE_OPAQUE` 4, `_FORCE_NON_OPAQUE` 8. Structs `CompushadyGeometryDesc { kind, vertex_format, max_vertices, index_format, max_indices, max_aabbs, flags: u32 }`, `CompushadyBlasDesc { geometry: *const CompushadyGeometryDesc, count: u32, prefer: u32, allow_update: u32 }`, `CompushadyTlasDesc { max_instances, prefer, allow_update: u32 }`, `CompushadyBlasGeometry { kind: u32, buffer: *const CompushadyResource, offset: u64, stride: u32, count: u32, indices: *const CompushadyResource, index_offset: u64, index_count: u32 }`. Functions `compushady_device_create_blas_with(device, desc, out)`, `compushady_device_create_tlas_with(device, desc, out)`, `compushady_command_list_build_blas(list, blas, geometry, count: usize, mode: u32)`; `compushady_command_list_build_tlas(list, tlas, blases, transforms, ids, masks, hit_groups, flags: *const u32, count: usize, mode: u32)`.
- Produces (Python): `GeometryDesc.triangles(max_vertices, vertex_format=VERTEX_F32X3, index_format=INDEX_NONE, max_indices=0, opaque=True, no_duplicate_any_hit=False)`, `GeometryDesc.aabbs(max_count, opaque=True, no_duplicate_any_hit=False)`; native `Device.create_blas_with(geometry, prefer=PREFER_FAST_TRACE, allow_update=False)`, `Device.create_tlas(max_instances, prefer=PREFER_FAST_TRACE, allow_update=False)`; `TriangleGeometry(vertex_buffer, vertex_count, vertex_stride=12, vertex_offset=0, index_buffer=None, index_count=0, index_offset=0)`, `AabbGeometry(aabbs, count, stride=24, offset=0)`; `BLAS(..., descs=None, prefer=PREFER_FAST_TRACE, allow_update=False)`, `BLAS.build(geometry, mode=BUILD)`; `TLASInstance(..., flags=0)`; `TLAS(..., prefer=PREFER_FAST_TRACE, allow_update=False)`, `TLAS.update(instances)`; `CommandList.build_blas(blas, geometry, mode=BUILD)`, `CommandList.build_tlas(tlas, instances, mode=BUILD)`; constants as in C without the prefix (`BUILD`, `UPDATE`, `INSTANCE_NO_CULL`, …).

- [ ] **Step 1: Write the C API test**

In `test/test_capi.py`, add the structs and declarations after `RenderPassDesc`:

```python
class GeometryDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("kind", "vertex_format", "max_vertices", "index_format", "max_indices", "max_aabbs", "flags")]


class BlasDesc(ctypes.Structure):
    _fields_ = [("geometry", ctypes.POINTER(GeometryDesc)), ("count", _u32), ("prefer", _u32), ("allow_update", _u32)]


class BlasGeometry(ctypes.Structure):
    _fields_ = [
        ("kind", _u32),
        ("buffer", _vp),
        ("offset", ctypes.c_uint64),
        ("stride", _u32),
        ("count", _u32),
        ("indices", _vp),
        ("index_offset", ctypes.c_uint64),
        ("index_count", _u32),
    ]
```

and in the `for name, args in (...)` loop:

```python
    ("compushady_device_create_blas_with", [_vp, ctypes.POINTER(BlasDesc), _out]),
    ("compushady_command_list_build_blas", [_vp, _vp, ctypes.POINTER(BlasGeometry), ctypes.c_size_t, _u32]),
    ("compushady_device_create_command_list", [_vp, _out]),
    ("compushady_device_submit", [_vp, _vp, _out]),
    ("compushady_fence_wait", [_vp]),
```

and the test, in `CApiTests`:

```python
    def test_build_blas_and_update(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing needs the d3d12, vulkan or metal backend")
        staging = Buffer(36, HEAP_UPLOAD)
        staging.upload(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        vertices = Buffer(36)
        staging.copy_to(vertices)
        descs = (GeometryDesc * 1)(GeometryDesc(0, 0, 6, 2, 0, 0, 0))  # triangles, F32x3, up to 6 vertices, no indices
        geometry = lambda count: (BlasGeometry * 1)(BlasGeometry(0, vertices.handle._as_parameter_, 0, 12, count, None, 0, 0))

        def run(blas, count, mode):
            code, lst = call(_new.compushady_device_create_command_list, self.device)
            self.assertEqual(code, 0)
            result = _new.compushady_command_list_build_blas(lst, blas, geometry(count), 1, mode)
            code, fence = call(_new.compushady_device_submit, self.device, lst)  # consumes the list
            self.assertEqual(code, 0)
            self.assertEqual(_new.compushady_fence_wait(fence), 0)
            _lib.compushady_fence_free(fence)
            return result

        code, fixed = call(_new.compushady_device_create_blas_with, self.device, ctypes.byref(BlasDesc(descs, 1, 0, 0)))
        if code == ERROR_UNSUPPORTED:
            self.skipTest("no ray tracing on this device")
        self.assertEqual(code, 0)
        self.addCleanup(_lib.compushady_blas_free, fixed)
        code, updatable = call(_new.compushady_device_create_blas_with, self.device, ctypes.byref(BlasDesc(descs, 1, 0, 1)))
        self.assertEqual(code, 0)
        self.addCleanup(_lib.compushady_blas_free, updatable)
        self.assertEqual(run(updatable, 3, 1), ERROR_VALUE, "update before a build")
        self.assertEqual(run(updatable, 3, 0), 0)
        self.assertEqual(run(updatable, 3, 1), 0)
        self.assertEqual(run(updatable, 6, 1), ERROR_VALUE, "another vertex count")
        self.assertEqual(run(fixed, 3, 0), 0)
        self.assertEqual(run(fixed, 3, 1), ERROR_VALUE, "no allow_update")
        self.assertEqual(run(updatable, 9, 0), ERROR_VALUE, "more vertices than the description")
```

(Add `import struct` at the top. `vertices.handle` is the native resource; `_as_parameter_` gives its pointer. Submitting a list whose only operation failed submits an empty list, which is valid.)

- [ ] **Step 2: Run it to see it fail**

Build the release library first (Global Constraints, W), then:

Run: `cd test && COMPUSHADY_BACKEND=d3d12 PYTHONPATH=../python python -m unittest test_capi.CApiTests.test_build_blas_and_update 2>&1 | tail -3`
Expected: `AttributeError: function 'compushady_device_create_blas_with' not found`.

- [ ] **Step 3: Write the C API**

In `crates/compushady-capi/src/lib.rs`, after `compushady_device_create_tlas`:

```rust
pub const COMPUSHADY_GEOMETRY_TRIANGLES: u32 = 0;
pub const COMPUSHADY_GEOMETRY_AABBS: u32 = 1;
pub const COMPUSHADY_VERTEX_F32X3: u32 = 0;
pub const COMPUSHADY_VERTEX_F16X4: u32 = 1;
pub const COMPUSHADY_VERTEX_SNORM16X4: u32 = 2;
pub const COMPUSHADY_INDEX_U32: u32 = 0;
pub const COMPUSHADY_INDEX_U16: u32 = 1;
pub const COMPUSHADY_INDEX_NONE: u32 = 2;
/// `CompushadyGeometryDesc::flags` bits (0: opaque, duplicate any-hit allowed).
pub const COMPUSHADY_GEOMETRY_NON_OPAQUE: u32 = 1;
pub const COMPUSHADY_GEOMETRY_NO_DUPLICATE_ANY_HIT: u32 = 2;
pub const COMPUSHADY_PREFER_FAST_TRACE: u32 = 0;
pub const COMPUSHADY_PREFER_FAST_BUILD: u32 = 1;
pub const COMPUSHADY_BUILD: u32 = 0;
pub const COMPUSHADY_UPDATE: u32 = 1;
/// Instance flag bits (the D3D12, Vulkan and Metal values).
pub const COMPUSHADY_INSTANCE_NO_CULL: u32 = 1;
pub const COMPUSHADY_INSTANCE_FRONT_CCW: u32 = 2;
pub const COMPUSHADY_INSTANCE_FORCE_OPAQUE: u32 = 4;
pub const COMPUSHADY_INSTANCE_FORCE_NON_OPAQUE: u32 = 8;

/// The shape of one BLAS geometry. Triangles use `vertex_format`, `max_vertices`,
/// `index_format` and `max_indices`; boxes use `max_aabbs`.
#[repr(C)]
pub struct CompushadyGeometryDesc {
    pub kind: u32,
    pub vertex_format: u32,
    pub max_vertices: u32,
    pub index_format: u32,
    pub max_indices: u32,
    pub max_aabbs: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct CompushadyBlasDesc {
    pub geometry: *const CompushadyGeometryDesc,
    pub count: u32,
    pub prefer: u32,
    pub allow_update: u32,
}

#[repr(C)]
pub struct CompushadyTlasDesc {
    pub max_instances: u32,
    pub prefer: u32,
    pub allow_update: u32,
}

/// The buffers of one geometry of a BLAS build. Triangles: `buffer` holds `count` vertices
/// every `stride` bytes from `offset`; `indices` (NULL: none) holds `index_count` indices from
/// `index_offset`. Boxes: `buffer` holds `count` boxes every `stride` bytes from `offset`.
#[repr(C)]
pub struct CompushadyBlasGeometry {
    pub kind: u32,
    pub buffer: *const CompushadyResource,
    pub offset: u64,
    pub stride: u32,
    pub count: u32,
    pub indices: *const CompushadyResource,
    pub index_offset: u64,
    pub index_count: u32,
}

fn bad(what: &str) -> i32 {
    set_error(COMPUSHADY_ERROR_VALUE, what.into())
}

fn accel_flags(prefer: u32, allow_update: u32) -> Result<cs::AccelFlags, i32> {
    let prefer = match prefer {
        COMPUSHADY_PREFER_FAST_TRACE => cs::BuildPreference::FastTrace,
        COMPUSHADY_PREFER_FAST_BUILD => cs::BuildPreference::FastBuild,
        _ => return Err(bad("unknown build preference")),
    };
    Ok(cs::AccelFlags { prefer, allow_update: allow_update != 0 })
}

fn build_mode(mode: u32) -> Result<cs::BuildMode, i32> {
    match mode {
        COMPUSHADY_BUILD => Ok(cs::BuildMode::Build),
        COMPUSHADY_UPDATE => Ok(cs::BuildMode::Update),
        _ => Err(bad("unknown build mode")),
    }
}

fn geometry_flags(flags: u32) -> cs::GeometryFlags {
    cs::GeometryFlags { opaque: flags & COMPUSHADY_GEOMETRY_NON_OPAQUE == 0, no_duplicate_any_hit: flags & COMPUSHADY_GEOMETRY_NO_DUPLICATE_ANY_HIT != 0 }
}

fn instance_flags(bits: u32) -> cs::InstanceFlags {
    cs::InstanceFlags {
        no_cull: bits & COMPUSHADY_INSTANCE_NO_CULL != 0,
        front_ccw: bits & COMPUSHADY_INSTANCE_FRONT_CCW != 0,
        force_opaque: bits & COMPUSHADY_INSTANCE_FORCE_OPAQUE != 0,
        force_non_opaque: bits & COMPUSHADY_INSTANCE_FORCE_NON_OPAQUE != 0,
    }
}

fn geometry_desc(d: &CompushadyGeometryDesc) -> Result<cs::GeometryDesc, i32> {
    Ok(match d.kind {
        COMPUSHADY_GEOMETRY_TRIANGLES => cs::GeometryDesc::Triangles {
            vertex_format: match d.vertex_format {
                COMPUSHADY_VERTEX_F32X3 => cs::VertexFormat::F32x3,
                COMPUSHADY_VERTEX_F16X4 => cs::VertexFormat::F16x4,
                COMPUSHADY_VERTEX_SNORM16X4 => cs::VertexFormat::Snorm16x4,
                _ => return Err(bad("unknown vertex format")),
            },
            max_vertices: d.max_vertices,
            index_format: match d.index_format {
                COMPUSHADY_INDEX_U32 => Some(cs::IndexFormat::U32),
                COMPUSHADY_INDEX_U16 => Some(cs::IndexFormat::U16),
                COMPUSHADY_INDEX_NONE => None,
                _ => return Err(bad("unknown index format")),
            },
            max_indices: d.max_indices,
            flags: geometry_flags(d.flags),
        },
        COMPUSHADY_GEOMETRY_AABBS => cs::GeometryDesc::Aabbs { max_count: d.max_aabbs, flags: geometry_flags(d.flags) },
        _ => return Err(bad("unknown geometry kind")),
    })
}

/// An unbuilt BLAS; `compushady_command_list_build_blas` builds it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_blas_with(device: *const CompushadyDevice, desc: *const CompushadyBlasDesc, blas: *mut *mut CompushadyBlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { obj(desc)? };
        if desc.count > 0 && desc.geometry.is_null() {
            return Err(bad("unexpected NULL geometry"));
        }
        let raw = if desc.count > 0 { unsafe { slice::from_raw_parts(desc.geometry, desc.count as usize) } } else { &[] };
        let geometry = raw.iter().map(geometry_desc).collect::<Result<Vec<_>, i32>>()?;
        let b = d.0.create_blas_with(&cs::BlasDesc { geometry: &geometry, flags: accel_flags(desc.prefer, desc.allow_update)? }).check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

/// An unbuilt TLAS.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_tlas_with(device: *const CompushadyDevice, desc: *const CompushadyTlasDesc, tlas: *mut *mut CompushadyTlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { obj(desc)? };
        let t = d.0.create_tlas_with(&cs::TlasDesc { max_instances: desc.max_instances, flags: accel_flags(desc.prefer, desc.allow_update)? }).check()?;
        unsafe { out(tlas, CompushadyTlas(t)) }
    })
}

/// Build (`mode` 0) or update (1) `blas` from `count` geometries, in the order of its
/// description.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_blas(list: *mut CompushadyCommandList, blas: *const CompushadyBlas, geometry: *const CompushadyBlasGeometry, count: usize, mode: u32) -> i32 {
    guard(|| {
        let b = unsafe { obj(blas)? };
        let mode = build_mode(mode)?;
        if count > 0 && geometry.is_null() {
            return Err(bad("unexpected NULL geometry"));
        }
        let raw = if count > 0 { unsafe { slice::from_raw_parts(geometry, count) } } else { &[] };
        let mut converted = Vec::with_capacity(raw.len());
        for g in raw {
            let buffer = unsafe { obj(g.buffer)? };
            converted.push(match g.kind {
                COMPUSHADY_GEOMETRY_TRIANGLES => cs::BlasGeometry::Triangles {
                    vertices: &buffer.0,
                    vertex_offset: g.offset,
                    vertex_stride: g.stride,
                    vertex_count: g.count,
                    indices: if g.indices.is_null() { None } else { Some(&unsafe { obj(g.indices)? }.0) },
                    index_offset: g.index_offset,
                    index_count: g.index_count,
                },
                COMPUSHADY_GEOMETRY_AABBS => cs::BlasGeometry::Aabbs { aabbs: &buffer.0, offset: g.offset, stride: g.stride, count: g.count },
                _ => return Err(bad("unknown geometry kind")),
            });
        }
        unsafe { with_list(list, |l| l.build_blas(&b.0, &converted, mode).check()) }
    })
}
```

Then factor the instance conversion that `compushady_tlas_build` and `compushady_command_list_build_tlas` both inline into one helper taking an optional `flags` array, and change the list function:

```rust
/// The instances of a TLAS build from the C arrays (`masks`, `hit_groups` and `flags` may be NULL).
unsafe fn tlas_instances<'a>(blases: &[&'a CompushadyBlas], transforms: *const f32, ids: *const u32, masks: *const u8, hit_groups: *const u32, flags: *const u32) -> Result<Vec<cs::TlasInstance<'a>>, i32> {
    let n = blases.len();
    if n > 0 && (transforms.is_null() || ids.is_null()) {
        return Err(bad("unexpected NULL transforms or ids"));
    }
    let transforms = if n > 0 { unsafe { slice::from_raw_parts(transforms, n * 12) } } else { &[] };
    let ids = if n > 0 { unsafe { slice::from_raw_parts(ids, n) } } else { &[] };
    let masks = if masks.is_null() { None } else { Some(unsafe { slice::from_raw_parts(masks, n) }) };
    let hit_groups = if hit_groups.is_null() { None } else { Some(unsafe { slice::from_raw_parts(hit_groups, n) }) };
    let flags = if flags.is_null() { None } else { Some(unsafe { slice::from_raw_parts(flags, n) }) };
    Ok((0..n)
        .map(|i| {
            let m = &transforms[i * 12..i * 12 + 12];
            let mut instance = cs::TlasInstance::new(&blases[i].0, [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]]], ids[i]);
            if let Some(masks) = masks {
                instance.mask = masks[i];
            }
            if let Some(hit_groups) = hit_groups {
                instance.hit_group = hit_groups[i];
            }
            if let Some(flags) = flags {
                instance.flags = instance_flags(flags[i]);
            }
            instance
        })
        .collect())
}
```

`compushady_tlas_build` keeps its arguments and calls `tlas_instances(&blases, transforms, ids, masks, hit_groups, std::ptr::null())`. `compushady_command_list_build_tlas` becomes:

```rust
/// Build (`mode` 0) or update (1) a TLAS from `count` instances: `transforms` holds 12 floats
/// (row-major 3x4) per instance; `masks`, `hit_groups` and `flags` (COMPUSHADY_INSTANCE_*) may
/// be NULL (0xff, 0 and 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_tlas(
    list: *mut CompushadyCommandList,
    tlas: *const CompushadyTlas,
    blases: *const *const CompushadyBlas,
    transforms: *const f32,
    ids: *const u32,
    masks: *const u8,
    hit_groups: *const u32,
    flags: *const u32,
    count: usize,
    mode: u32,
) -> i32 {
    guard(|| {
        let t = unsafe { obj(tlas)? };
        let mode = build_mode(mode)?;
        let blases = unsafe { handles(blases, u32::try_from(count).map_err(|_| bad("too many instances"))?)? };
        let instances = unsafe { tlas_instances(&blases, transforms, ids, masks, hit_groups, flags)? };
        unsafe { with_list(list, |l| l.build_tlas(&t.0, &instances, mode).check()) }
    })
}
```

(`set_error` returns the code, as the existing `Err(set_error(COMPUSHADY_ERROR_VALUE, …))` calls show; `bad` wraps it.)

Keep Python in step with the new C signature here, not in Step 6: in `python/compushady/_native.py`, the `_sig` of `compushady_command_list_build_tlas` gains `ctypes.POINTER(_u32)` (flags) before `_usize` and `_u32` (mode) after it, and the existing `CommandList.build_tlas` passes `None` for the flags and `0` (build) for the mode. Step 6 replaces that method.

- [ ] **Step 4: Run the C API tests**

Build the debug and release libraries (W), then:

Run: `cargo test -j 8 -p compushady-capi -- --test-threads=1 2>&1 | grep -E "^test result|FAILED"` and `cd test && COMPUSHADY_BACKEND=d3d12 PYTHONPATH=../python python -m unittest test_capi 2>&1 | tail -3`
Expected: the Rust tests of the C API pass (fix any of them that call `compushady_command_list_build_tlas`: add `std::ptr::null(), count, 0` for `flags` and `mode`); the Python C API tests pass (Step 3 already updated `_native`'s declaration of `compushady_command_list_build_tlas`).

- [ ] **Step 5: Write the Python tests**

Create `test/test_accel.py`:

```python
"""Acceleration structures on command lists (spec 2026-11-28-ray-tracing-design §7 tests 1, 5, 6)."""
import struct
import unittest

import compushady
from compushady import (
    BLAS,
    BUILD,
    HEAP_READBACK,
    HEAP_UPLOAD,
    INDEX_U32,
    INSTANCE_NO_CULL,
    TLAS,
    UPDATE,
    AabbGeometry,
    Buffer,
    CommandList,
    Compute,
    GeometryDesc,
    Rasterizer,
    Texture2D,
    TLASInstance,
    TriangleGeometry,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

QUERY = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(2 * id.x + 0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    uint o = id.x * 3;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        result[o] = q.CommittedRayT();
        result[o + 1] = q.CommittedPrimitiveIndex();
        result[o + 2] = q.CommittedInstanceID();
    }
    else
    {
        result[o] = -1;
    }
}
"""


def gpu_buffer(data, stride=0):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def trace(tlas, count):
    """[(t, primitive, id)] of one ray per block, straight down from y = 10."""
    out = Buffer(12 * count, stride=4)
    # RayQuery needs shader model 6.5; hlsl.compile's default target is cs_6_0.
    Compute(hlsl.compile(QUERY, "main", "cs_6_5"), srv=[tlas], uav=[out]).dispatch(count, 1, 1)
    readback = Buffer(out.size, HEAP_READBACK)
    out.copy_to(readback)
    values = struct.unpack("%df" % (3 * count), readback.readback())
    return [values[i * 3 : i * 3 + 3] for i in range(count)]


class AccelTests(unittest.TestCase):
    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing needs the d3d12, vulkan or metal backend")
        # There is no capabilities binding in Python: a device without ray tracing refuses the
        # TLAS with COMPUSHADY_ERROR_UNSUPPORTED, which _native raises as NotImplementedError.
        try:
            TLAS(max_instances=1)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_batched_builds(self):
        """Test 1: BLASes over one shared vertex and index buffer, built in one list."""
        count = 16
        vertices, indices = [], []
        for k in range(count):
            x = 2.0 * k
            vertices += [x, 0, 0, x + 1, 0, 0, x, 0, 1]
            indices += [0, 0, 0, 0, 1, 2]
        vb = gpu_buffer(struct.pack("%df" % len(vertices), *vertices))
        ib = gpu_buffer(struct.pack("%dI" % len(indices), *indices))
        desc = GeometryDesc.triangles(3, index_format=INDEX_U32, max_indices=6)
        blases = [BLAS(descs=[desc]) for _ in range(count)]
        tlas = TLAS(max_instances=count)
        lst = CommandList()
        for k, b in enumerate(blases):
            lst.build_blas(b, [TriangleGeometry(vb, 3, vertex_offset=36 * k, index_buffer=ib, index_count=6, index_offset=24 * k)])
        lst.build_tlas(tlas, [TLASInstance(b, id=1000 + k) for k, b in enumerate(blases)])
        lst.submit().wait()
        for k, (t, primitive, instance) in enumerate(trace(tlas, count)):
            self.assertAlmostEqual(t, 10.0, places=5)
            self.assertEqual((primitive, instance), (1.0, 1000.0 + k))

    def test_updates(self):
        """Test 5: a BLAS update after its vertices move, a TLAS update after its instance moves."""
        vb = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        blas = BLAS(descs=[GeometryDesc.triangles(3)], allow_update=True)
        blas.build([TriangleGeometry(vb, 3)])
        tlas = TLAS(blas, allow_update=True)
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 10.0, places=5)
        staging = Buffer(36, HEAP_UPLOAD)
        staging.upload(struct.pack("9f", 0, 1, 0, 1, 1, 0, 0, 1, 1))
        staging.copy_to(vb)
        lst = CommandList()
        lst.build_blas(blas, [TriangleGeometry(vb, 3)], mode=UPDATE)
        lst.build_tlas(tlas, [TLASInstance(blas)], mode=UPDATE)
        lst.submit().wait()
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 9.0, places=5)
        tlas.update([TLASInstance(blas, transform=(1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 0))])
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 7.0, places=5)
        fixed = BLAS(descs=[GeometryDesc.triangles(3)])
        fixed.build([TriangleGeometry(vb, 3)])
        with self.assertRaises(ValueError):
            fixed.build([TriangleGeometry(vb, 3)], mode=UPDATE)
        with self.assertRaises(ValueError):
            tlas.update([TLASInstance(fixed)])

    def test_ray_queries_in_a_rasterizer(self):
        """Test 6: a quad over the left half of a 16x16 target."""
        quad = [0, 0, 0, 0.5, 0, 0, 0, 1, 0, 0.5, 0, 0, 0.5, 1, 0, 0, 1, 0]
        vb = gpu_buffer(struct.pack("18f", *quad))
        tlas = TLAS(TLASInstance(BLAS(vb, vertex_count=6), flags=INSTANCE_NO_CULL))
        target = Texture2D(16, 16, R8G8B8A8_UNORM)
        source = RASTER
        try:
            r = Rasterizer(hlsl.compile(source, "vs", "vs_6_5"), hlsl.compile(source, "ps", "ps_6_5"), rtv=[target], srv=[tlas])
        except NotImplementedError as e:
            self.skipTest(str(e))
        r.draw(3)
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        pixels = readback.readback2d(target.row_pitch, 16, 16, 4)
        for y in range(16):
            for x in range(16):
                self.assertEqual(pixels[(y * 16 + x) * 4], 255 if x < 8 else 0, (x, y))


RASTER = """
RaytracingAccelerationStructure scene : register(t0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}

float4 ps(float4 position : SV_Position) : SV_Target
{
    RayDesc ray;
    ray.Origin = float3(position.x / 16.0, position.y / 16.0, 1);
    ray.Direction = float3(0, 0, -1);
    ray.TMin = 0;
    ray.TMax = 10;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float4(1, 1, 1, 1) : float4(0, 0, 0, 1);
}
"""
```

Check the attribute and method names this file uses (`get_backend().name`, `row_pitch`, `readback2d`, `Texture2D.size`, `Rasterizer(..., srv=)`, `Buffer(size, heap, stride=)`) against `python/compushady/__init__.py` and the existing tests (`test_rasterizer.py`, `test_command_list.py`); the code wins. `AabbGeometry` is imported to check it is exported. Unsupported devices are skipped by backend name, then by the `NotImplementedError` that `_native` raises for `COMPUSHADY_ERROR_UNSUPPORTED` (code 8); no Python capabilities binding is added. Python's errors: `ValueError` is what `compushady` raises for `COMPUSHADY_ERROR_VALUE` (check `_check` in `_native.py`; use what it raises).

- [ ] **Step 6: Write the Python layer**

1. `python/compushady/_native.py`:
   - Constants (module level, re-exported by `__init__.py`): `GEOMETRY_TRIANGLES, GEOMETRY_AABBS = 0, 1`; `VERTEX_F32X3, VERTEX_F16X4, VERTEX_SNORM16X4 = 0, 1, 2`; `INDEX_U32, INDEX_U16, INDEX_NONE = 0, 1, 2`; `GEOMETRY_NON_OPAQUE, GEOMETRY_NO_DUPLICATE_ANY_HIT = 1, 2`; `PREFER_FAST_TRACE, PREFER_FAST_BUILD = 0, 1`; `BUILD, UPDATE = 0, 1`; `INSTANCE_NO_CULL, INSTANCE_FRONT_CCW, INSTANCE_FORCE_OPAQUE, INSTANCE_FORCE_NON_OPAQUE = 1, 2, 4, 8`.
   - Structures:

```python
class _GeometryDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("kind", "vertex_format", "max_vertices", "index_format", "max_indices", "max_aabbs", "flags")]


class _BlasDesc(ctypes.Structure):
    _fields_ = [("geometry", ctypes.POINTER(_GeometryDesc)), ("count", _u32), ("prefer", _u32), ("allow_update", _u32)]


class _TlasDesc(ctypes.Structure):
    _fields_ = [("max_instances", _u32), ("prefer", _u32), ("allow_update", _u32)]


class _BlasGeometry(ctypes.Structure):
    _fields_ = [
        ("kind", _u32),
        ("buffer", _vp),
        ("offset", _u64),
        ("stride", _u32),
        ("count", _u32),
        ("indices", _vp),
        ("index_offset", _u64),
        ("index_count", _u32),
    ]


class GeometryDesc:
    """The shape of one BLAS geometry (no buffers): ``GeometryDesc.triangles(...)`` or
    ``GeometryDesc.aabbs(...)``."""

    def __init__(self, kind, vertex_format=VERTEX_F32X3, max_vertices=0, index_format=INDEX_NONE, max_indices=0, max_aabbs=0, opaque=True, no_duplicate_any_hit=False):
        self.kind, self.vertex_format, self.max_vertices = kind, vertex_format, max_vertices
        self.index_format, self.max_indices, self.max_aabbs = index_format, max_indices, max_aabbs
        self.flags = (0 if opaque else GEOMETRY_NON_OPAQUE) | (GEOMETRY_NO_DUPLICATE_ANY_HIT if no_duplicate_any_hit else 0)

    @staticmethod
    def triangles(max_vertices, vertex_format=VERTEX_F32X3, index_format=INDEX_NONE, max_indices=0, opaque=True, no_duplicate_any_hit=False):
        return GeometryDesc(GEOMETRY_TRIANGLES, vertex_format, max_vertices, index_format, max_indices, 0, opaque, no_duplicate_any_hit)

    @staticmethod
    def aabbs(max_count, opaque=True, no_duplicate_any_hit=False):
        return GeometryDesc(GEOMETRY_AABBS, max_aabbs=max_count, opaque=opaque, no_duplicate_any_hit=no_duplicate_any_hit)

    def _native(self):
        return _GeometryDesc(self.kind, self.vertex_format, self.max_vertices, self.index_format, self.max_indices, self.max_aabbs, self.flags)
```

   - Declarations: `_sig("compushady_device_create_blas_with", [_vp, ctypes.POINTER(_BlasDesc), _out])`, `_sig("compushady_device_create_tlas_with", [_vp, ctypes.POINTER(_TlasDesc), _out])`, `_sig("compushady_command_list_build_blas", [_vp, _vp, ctypes.POINTER(_BlasGeometry), _usize, _u32])`; `compushady_command_list_build_tlas` already has its flags and mode (Step 3).
   - `Device` methods:

```python
    def create_blas_with(self, geometry, prefer=PREFER_FAST_TRACE, allow_update=False):
        """An unbuilt BLAS for ``geometry`` (``GeometryDesc`` list)."""
        descs = (_GeometryDesc * max(len(geometry), 1))(*[g._native() for g in geometry])
        desc = _BlasDesc(ctypes.cast(descs, ctypes.POINTER(_GeometryDesc)), len(geometry), prefer, 1 if allow_update else 0)
        return Blas(_create(_lib.compushady_device_create_blas_with, self, ctypes.byref(desc)))

    def create_tlas(self, max_instances, prefer=PREFER_FAST_TRACE, allow_update=False):
        desc = _TlasDesc(max_instances, prefer, 1 if allow_update else 0)
        return Tlas(_create(_lib.compushady_device_create_tlas_with, self, ctypes.byref(desc)))
```

   - `CommandList` methods:

```python
    def build_blas(self, blas, geometry, mode=BUILD):
        """``geometry``: (kind, buffer, offset, stride, count, indices or None, index_offset, index_count) tuples."""
        items = (_BlasGeometry * max(len(geometry), 1))(
            *[_BlasGeometry(k, b._as_parameter_, o, s, c, i._as_parameter_ if i is not None else None, io, ic) for (k, b, o, s, c, i, io, ic) in geometry]
        )
        _check(_lib.compushady_command_list_build_blas(self, blas, ctypes.cast(items, ctypes.POINTER(_BlasGeometry)), len(geometry), mode))

    def build_tlas(self, tlas, instances, mode=BUILD):
        """``instances``: (blas, transform (12 floats, row-major 3x4), id, mask, hit_group[, flags]) tuples."""
        count = len(instances)
        blases = (_vp * max(count, 1))(*[i[0]._as_parameter_ for i in instances])
        transforms = (ctypes.c_float * max(count * 12, 1))(*[v for i in instances for v in i[1]])
        ids = (_u32 * max(count, 1))(*[i[2] for i in instances])
        masks = (ctypes.c_uint8 * max(count, 1))(*[i[3] for i in instances])
        hit_groups = (_u32 * max(count, 1))(*[i[4] for i in instances])
        flags = (_u32 * max(count, 1))(*[i[5] if len(i) > 5 else 0 for i in instances])
        _check(
            _lib.compushady_command_list_build_tlas(
                self, tlas, ctypes.cast(blases, ctypes.POINTER(_vp)), transforms, ids, masks, hit_groups, flags, count, mode
            )
        )
```

   (`Device.create_tlas(max_instances)` keeps working positionally. `Tlas.build` stays on `compushady_tlas_build`, without flags.)
2. `python/compushady/__init__.py`:
   - Re-export the constants and `GeometryDesc` from `_native` next to the existing `from compushady._native import Fence`.
   - New classes after `IDENTITY`:

```python
class TriangleGeometry:
    """The buffers of a triangle geometry of a BLAS build."""

    def __init__(self, vertex_buffer, vertex_count, vertex_stride=12, vertex_offset=0, index_buffer=None, index_count=0, index_offset=0):
        self.vertex_buffer, self.vertex_count, self.vertex_stride, self.vertex_offset = vertex_buffer, vertex_count, vertex_stride, vertex_offset
        self.index_buffer, self.index_count, self.index_offset = index_buffer, index_count, index_offset

    def _native(self):
        indices = self.index_buffer.handle if self.index_buffer is not None else None
        return (GEOMETRY_TRIANGLES, self.vertex_buffer.handle, self.vertex_offset, self.vertex_stride, self.vertex_count, indices, self.index_offset, self.index_count)


class AabbGeometry:
    """The buffer of a box geometry of a BLAS build (6 floats per box: min xyz, max xyz)."""

    def __init__(self, aabbs, count, stride=24, offset=0):
        self.aabbs, self.count, self.stride, self.offset = aabbs, count, stride, offset

    def _native(self):
        return (GEOMETRY_AABBS, self.aabbs.handle, self.offset, self.stride, self.count, None, 0, 0)
```

   - `BLAS.__init__` gains `descs=None, prefer=PREFER_FAST_TRACE, allow_update=False` (after `device`, so calls that pass `device` positionally keep working, spec §5); with `descs` it creates an unbuilt BLAS and returns: `self.handle = self.device.create_blas_with(descs, prefer, allow_update)`. New method:

```python
    def build(self, geometry, mode=BUILD):
        """Build (or update, ``mode=UPDATE``) from ``TriangleGeometry`` / ``AabbGeometry`` in a
        one-operation list, and wait."""
        lst = CommandList(self.device)
        lst.build_blas(self, geometry, mode)
        lst.submit().wait()
```

   - `TLASInstance.__init__` gains `flags=0` (`INSTANCE_*` bits), stored as `self.flags`.
   - `TLAS.__init__` gains `prefer=PREFER_FAST_TRACE, allow_update=False` (after `device`) and calls `self.device.create_tlas(max_instances, prefer, allow_update)`. `TLAS.build` and the new `TLAS.update` go through a one-operation `CommandList`, so instance flags apply:

```python
    def build(self, instances):
        """Rebuild with new instances (no more than ``max_instances``)."""
        lst = CommandList(self.device)
        lst.build_tlas(self, instances)
        lst.submit().wait()

    def update(self, instances):
        """Refit (``allow_update``): only transforms, ids, masks and hit groups may change."""
        lst = CommandList(self.device)
        lst.build_tlas(self, instances, UPDATE)
        lst.submit().wait()
```

   - `CommandList`:

```python
    def build_blas(self, blas, geometry, mode=BUILD):
        """Build (or update) ``blas`` from ``TriangleGeometry`` / ``AabbGeometry``."""
        self.handle.build_blas(blas.handle, [g._native() for g in geometry], mode)

    def build_tlas(self, tlas, instances, mode=BUILD):
        """Build (or update, ``mode=UPDATE``) ``tlas`` with ``instances`` (as ``TLAS.build``)."""
        self.handle.build_tlas(
            tlas.tlas, [(i.blas.handle, i.transform, i.id, i.mask, i.hit_group, i.flags) for i in TLAS._instances(instances)], mode
        )
```

   The BLASes a TLAS references must stay alive while it is used: keep `self._blases = [i.blas for i in ...]` on the `TLAS` in `build`/`update`, as the native `Tlas.build` does.

- [ ] **Step 7: Run the Python tests**

Run: `cd test && for b in d3d12 vulkan; do COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest test_accel test_capi test_raytracing test_command_list 2>&1 | tail -3; done`
Expected: `OK` on both (`test_raytracing` and `test_command_list` unchanged: spec §7.8).

- [ ] **Step 8: The full gate**

W, WASM, commit, L, M (the Python loops run `test_accel` on every backend: wgpu skips it in `setUp`). New: `test_accel` (3), `test_capi.test_build_blas_and_update`; the Python totals rise by those and nothing else changes.

- [ ] **Step 9: Commit**

```bash
git add -- test/test_accel.py
git commit -m "Acceleration structure builds in the C API and Python" -- crates/compushady-capi/src/lib.rs python/compushady/_native.py python/compushady/__init__.py test/test_accel.py test/test_capi.py
```

---

### Task 6: wgpu (deferred, not executed)

**This task is not executed.** By the user's ruling on Q1 (2026-12-01), wgpu keeps returning `Error::Unsupported` for every acceleration structure call in this step, and its `raytracing` capability stays false, so the tests skip it. wgpu ray tracing gets its own spec and plan, with WGSL-only ray queries (naga 30's SPIR-V front end reads no ray queries; wgpu 30 implements `PreferUpdate` as a rebuild and its `TlasInstance` has no instance flags or hit-group offset). The number stays so that Task 7 keeps its own; the steps this task held are dropped rather than corrected, since a later plan redoes them against the wgpu of its day.

---

### Task 7: Documentation and the final gate

**Files:**
- Modify: `README.md`, `crates/compushady/README.md` (the ray tracing sections; find them with `grep -n -i "blas\|tlas\|ray tracing" README.md crates/compushady/README.md`); `crates/compushady/src/command_list.rs` and `crates/compushady/src/backend/mod.rs` (the barrier count doc comments)

**Interfaces:**
- Consumes: everything above. Produces: docs only.

- [ ] **Step 1: Document the API**

In each README's ray tracing section, after the existing `create_blas`/`Tlas::build` example, add:

````markdown
### Building in command lists

Create acceleration structures from descriptions, then build, rebuild or refit them in command
lists. Builds of different structures need no barrier between them; scratch memory comes from a
per-list pool (at most `COMPUSHADY_SCRATCH_CAP` bytes, 256 MiB by default, reused past it).

```rust
let blas = device.create_blas_with(&BlasDesc {
    geometry: &[GeometryDesc::Triangles { vertex_format: VertexFormat::F16x4, max_vertices: 1024, index_format: Some(IndexFormat::U16), max_indices: 3072, flags: GeometryFlags::default() }],
    flags: AccelFlags { allow_update: true, ..Default::default() },
})?;
let tlas = device.create_tlas_with(&TlasDesc { max_instances: 64, flags: AccelFlags::default() })?;
let mut list = device.create_command_list()?;
list.build_blas(&blas, &[BlasGeometry::Triangles { vertices: &vb, vertex_offset: 0, vertex_stride: 8, vertex_count: 1024, indices: Some(&ib), index_offset: 0, index_count: 3072 }], BuildMode::Build)?;
list.build_tlas(&tlas, &[TlasInstance { flags: InstanceFlags { no_cull: true, ..Default::default() }, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0) }], BuildMode::Build)?;
device.submit(list)?.wait()?;
```

`BuildMode::Update` refits a structure created with `allow_update`: same counts, and for a TLAS
the same BLASes and instance flags (transforms, ids, masks and hit groups may change).
Geometry is opaque unless `GeometryFlags::opaque` is false; instance flags override it.
Rasterizers can trace rays (`RayQuery`) in vertex and pixel shaders on every backend with ray
tracing; on Metal, mesh pipelines cannot.
````

In `README.md` (Python), the same in Python:

````markdown
```python
blas = BLAS(descs=[GeometryDesc.triangles(1024, VERTEX_F16X4, INDEX_U16, 3072)], allow_update=True)
tlas = TLAS(max_instances=64)
lst = CommandList()
lst.build_blas(blas, [TriangleGeometry(vb, 1024, 8, index_buffer=ib, index_count=3072)])
lst.build_tlas(tlas, [TLASInstance(blas, flags=INSTANCE_NO_CULL)])
lst.submit().wait()
lst = CommandList()
lst.build_blas(blas, [TriangleGeometry(vb, 1024, 8, index_buffer=ib, index_count=3072)], mode=UPDATE)
```
````

Write nothing about wgpu beyond "ray tracing needs the D3D12, Vulkan or Metal backend" (if the README already says that, leave it).

Then the barrier count docs, which say only Vulkan and D3D12 count while the tests assert Metal's count too. In `crates/compushady/src/command_list.rs`, above `pub fn barrier_count`:

```rust
    /// Barriers the backend emitted so far (tests: D3D12 and Vulkan count barriers, Metal
    /// counts encoder boundaries and memory barriers, other backends return 0).
```

and in `crates/compushady/src/backend/mod.rs`, above `fn debug_barrier_count`:

```rust
    /// Barriers emitted so far (tests only; Metal counts encoder boundaries; backends that emit none return 0).
```

- [ ] **Step 2: The final full gate**

Every line of the full gate on the final commit (after Step 3's commit for L and M), all backends, including W2 with `--test accel --test scratch_cap --test command_list --test raytracing`. Compare every backend's totals with Task 1's baseline: the differences are exactly the tests this plan added (Rust: ten `accel::tests`, eight `scratch::tests`, `accel` 8 device tests, `scratch_cap` 1; Python: `test_accel` 3, `test_capi` 1), and the known baseline failures are unchanged. Run `cargo doc -j 8 -p compushady --no-deps 2>&1 | grep -c warning` and expect `0`.

- [ ] **Step 3: Commit**

```bash
git commit -m "Document acceleration structure builds" -- README.md crates/compushady/README.md crates/compushady/src/command_list.rs crates/compushady/src/backend/mod.rs
```

---

## Spec coverage

| Spec | Where |
|---|---|
| §3.1 descriptions, flags, formats, `index_offset`, instance flags | Task 1 Steps 4, 8–10; **changed:** `Option<IndexFormat>` (Q2, spec errata) |
| §3.2 `create_blas_with`/`create_tlas_with`, `build_blas`/`build_tlas` with `BuildMode`, `Blas::build`, `Tlas::build`/`update` | Task 1 Steps 4–5, Task 3 Step 5 |
| §3.2 record-time validation (counts, kinds, index presence, alignment) | Task 1 Step 4 (`check_inputs`); **changed:** Q11's stride rules added (spec errata) |
| §3.2 update rules | Task 3 Steps 3, 5; **changed:** the rule across lists (Q6, spec errata) |
| §3.2 unbuilt BLAS in a TLAS: error at submit | Task 1 Steps 4–5 (`require_built`, `check_submit`) |
| §3.2 keep-alive of BLASes by the TLAS | unchanged (`PendingBlases`, `PendingTlas`), kept through Tasks 1–3 |
| §3.3 scratch pool, cap, `COMPUSHADY_SCRATCH_CAP`, no per-TLAS scratch | Task 2 (Q7) |
| §3.4 barriers | Task 1 Step 5, Task 2 Step 9 (merged Vulkan barriers), Task 3 Step 5 |
| §4.1 D3D12 | Tasks 1 (Step 8), 2 (Step 8), 3 (Step 6) |
| §4.2 Vulkan (batched calls, `primitiveOffset`, front face) | Tasks 1 (Step 9), 2 (Step 9), 3 (Step 7); **changed:** front face mapped like D3D12, pending test 4 (Q3, spec errata) |
| §4.3 Metal (formats, usage, refit, rasterizers) | Tasks 1 (Step 10), 2 (Step 10), 3 (Step 8), 4; **changed:** mesh pipelines Unsupported (Q8, spec errata) |
| §4.4 wgpu | **Deferred** by the user's ruling (Q1, spec errata); Task 6 not executed |
| §5 Python, C | Task 5; **changed:** the C API shape (Q4) and Python keywords (Q10) (spec errata) |
| §5 JS, and wgpu behind Python and C | **Deferred** (Q5, Q1; spec errata) |
| §6 shaders (non-opaque candidates, any-hit) | Task 1 Steps 11 and 13 (Metal emulation, Q9, spec errata) |
| §7 tests 1–7 | `batched_builds` (T2), `vertex_and_index_formats` (T1), `opaque_flag_in_ray_queries` and `opaque_flag_in_ray_tracing_pipelines` (T1), `instance_flags` (T1), `updates` (T3), `ray_queries_in_a_rasterizer` (T4), `builds_past_the_scratch_cap` (T2) |
| §7 test 8 | every gate (existing ray tracing tests, mechanical edits only) |
| §7 test 9 | Task 5 for Python and C (`test_accel.py`, `test_capi.test_build_blas_and_update`); JS **deferred** (Q5, spec errata) |
| §7 "wgpu runs tests 1, 2, 5 and 8" | **Deferred** (Q1, spec errata) |
| §8 compatibility | Global Constraints, Task 1 Steps 4 and 12 (`create_blas` keeps boxes non-opaque: Q12, spec errata) |
| §9 out of scope | not planned |

## Spec ambiguities resolved

The open questions Q1–Q12 at the top of this plan, with the answers the tasks follow; the spec's "Errata (2026-12-01)" section records where they depart from it. In short: wgpu deferred by the user's ruling (Q1); `Option<IndexFormat>` (Q2); Vulkan `front_ccw` = `TRIANGLE_FLIP_FACING`, settled by test 4 (Q3); C structs added only where needed, instance flags as a parallel array (Q4); no JS change (Q5); updates need a build in their list or a submitted one (Q6); the cap read per list (Q7); no ray queries in Metal mesh pipelines (Q8); Metal emulation runs any-hit on non-opaque triangles (Q9); Python keywords on the existing classes (Q10); stride checks (Q11); `create_blas` keeps boxes non-opaque (Q12).

Two smaller points the spec leaves open, decided here:
- **Test 1's "exactly one barrier" on Metal.** Metal counts encoder boundaries (`barriers_emitted`); the TLAS build after the BLAS builds opens one, so the test expects 1 on every backend.
- **Degenerate triangles in test 1.** Each BLAS's first triangle is degenerate (`0, 0, 0`), so `PrimitiveIndex()` 1 checks that `index_offset` and primitive numbering line up. D3D12, Vulkan and Metal all keep degenerate triangles' indices (they are inactive, not removed).

## Known limits left as follow-ups

- wgpu acceleration structures (Q1, deferred by the user's ruling of 2026-12-01), with WGSL ray queries: their own step.
- JS (WebGPU) acceleration structures, after wgpu.
- Ray queries in Metal mesh pipelines (Q8): would need argument-buffer plumbing for object and mesh stages.
- The per-device scratch pool keeps up to 256 MiB of free chunks (`KEEP`) until the device is dropped; a trim on memory pressure is not planned.
- `Tlas::build` through the C function `compushady_tlas_build` takes no instance flags (Q4); the command list function does.
