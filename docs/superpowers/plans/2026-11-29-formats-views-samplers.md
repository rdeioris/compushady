# Formats, Views and Samplers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give compushady block-compressed (BC, ETC2/EAC, ASTC), packed-float, depth-stencil and NV12 formats with block- and plane-aware copies. Add per-device format capabilities, views of any mip range, slice range, compatible format and plane, and samplers with a mip filter, anisotropy, comparison, an LOD range and border colours. Track barriers per subresource, for passes and copies alike, and expose all of it in Rust, C, Python and JS.

**Architecture:**
- **Core first.** The core owns the format table, block layouts, creation rules, view resolution and binding checks, plus a per-device cache of format caps. Backends only receive validated input:
  - a `TextureDesc`, with the new `mutable_format`;
  - a `ResolvedView`;
  - a validated `SamplerDesc`;
  - `ResolvedCopy`, with planes.
- **Interim fallbacks, so every commit builds and passes.**
  - Each backend starts with fallbacks: `legacy_caps` for format caps, `require_legacy_sampler` for samplers, and the default `ResourceImpl::view`, which serves only what `mip_view` already did.
  - Tests check `format_caps` first and skip on `Error::Unsupported`, printing why.
- **Three tasks per backend, with staged caps.** Each backend gets three tasks: (a) formats, caps, creation and block uploads; (b) views, plane copies and NV12; (c) samplers, stencil and the depth-stencil formats. Task (a) reports no caps for NV12 and the depth-stencil formats, so the tests skip them; (b) and (c) each delete their half of that filter once the code behind it exists. Task 18, the last backend task, removes the fallbacks.
- **Per-subresource tracking.** The tracker's `Sub::Mip(m)` becomes `Sub::Sub(index)`, where `index = mip + slice·mips + plane·mips·slices` (D3D12's subresource index). A view records one use per subresource it covers, and a copy one use per side, for the mip, slice and plane it names.
- **One full gate.** Every task ends with the same gate on Windows, WASM, Linux and the Mac, with the validation layers on and their messages checked (Global Constraints), before its commit.
- **Front ends last.** The C API (Task 19), Python (Task 20) and JS (Task 21) follow the backends, then a final validation test, the docs and the skip list (Task 22).

**Tech Stack:** Rust 2024 (workspace `rust-version`), ash 0.38 (Vulkan), windows 0.62 (D3D12), objc2-metal 0.3 (Metal), wgpu 30, ctypes (Python), wasm-bindgen (JS).

**Spec:** `docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md`. Read it first; this plan argues from it.

**Depends on:** steps 1 and 2 merged into `main`:
- the command-lists plan: `CommandList`, `ListTracker`, `Use`, `Sub`, `BarrierImpl`, `Device::one_shot`, `barrier_count()`;
- the render-passes plan: `CompareOp`, `RenderPassDesc`, `ColorTarget`, `DepthTarget`, `Load`, `DepthTargetImpl`, formats-only rasterizers.

Read `crates/compushady/src/tracker.rs`, `command_list.rs`, `copy.rs`, `format.rs` and `backend/mod.rs` before Task 1.

## Global Constraints

- **Worktree and git:**
  - Work in the worktree `C:\Users\rober\compushady-cmdlist`, on a new branch `formats-views-samplers` cut from `main` once `render-passes` has merged: `git switch -c formats-views-samplers main`.
  - Never touch `C:\Users\rober\compushady` (`main`), which holds the user's untracked files.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first.
  - Never a bare `git commit`, `git add -A` or `git stash` (not even `git stash create`).
  - Short, human commit messages with no trailers.
  - Never run `cargo fmt`, which reformats whole files; keep the surrounding style by hand. Lines may be long, as in the existing code.
  - Ask before pushing.
- **Finding code:** find code by symbol (`grep -n "fn new_texture"`), never by line number. The files move under every task, so line numbers would be wrong.
- **Windows builds:** one cargo job at a time, `-j 8`, `CARGO_TARGET_DIR=R:/cs-cmdlist-target`. C: is nearly full; keep every target dir on R:.
- **GPU check:** there is no lock file. Before any local GPU run, check `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits`. Start only with at least 2048 MiB free and under 30% utilisation; otherwise wait and check again. Run one GPU test process at a time.
- **Platforms:**
  - Windows: D3D12, Vulkan, and wgpu over DX12 and over Vulkan (`WGPU_BACKEND=dx12` / `WGPU_BACKEND=vulkan`).
  - Linux: `ssh 192.168.173.111`, Vulkan and wgpu. Sources go under `/var/tmp/roberto-br/compushady-cmdlist`. Never WSL.
  - Mac: `ssh roberta@192.168.173.5`, Metal, Vulkan through MoltenVK, and wgpu. Sources go under `~/compushady-cmdlist`. The Metal backend compiles only there.
  - The Rust suite (`crates/compushady/tests` plus unit tests) and the Python suite (`test/`) both run on every platform.
- **Copying sources to Linux and the Mac before a commit:** the gate runs before the task's commit, so copy the working tree, not `HEAD`:

  ```bash
  git ls-files -z --cached --others --exclude-standard | tar --null -T - -cf - | ssh HOST "mkdir -p DIR && tar -x -C DIR && cd DIR && find . -exec touch {} +"
  ```

  Without the touch, cargo reuses stale objects. Check once that `git config core.autocrlf` is `false` in this worktree. If it is `true`, the working tree has CRLF files: commit first, copy with `git -c core.autocrlf=false archive HEAD | ssh …` instead, and make any fix a new commit.
- **Validation switches:**
  - `COMPUSHADY_TEST_DEBUG=1`: the Rust tests' `devices()` open debug devices, with the validation layers.
  - `COMPUSHADY_SYNC_VALIDATION=1`: D3D12 GPU-based validation on debug devices.
  - `VK_LAYER_VALIDATE_SYNC=1`: the Vulkan layer's synchronization validation.
  - `MTL_DEBUG_LAYER=1`: Metal API validation.
  - `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1`: Vulkan's second render path (render passes and framebuffers).
- **Validation is checked, not just switched on.** The layers only report into `device.debug_messages()`; nothing fails by itself.
  - Every new Rust test file (`samplers.rs`, `views.rs`, `formats.rs`) has a `clean(&device)` helper, which follows the filters of `validation_is_clean` in `tests/render_pass.rs`.
  - Every test calls `clean(&device)` at the end of each device's loop body, including the paths that `continue` after a skip. The helper is defined in Task 3 for `samplers.rs`, Task 4 for `views.rs` and Task 6 for `formats.rs`:

  ```rust
  /// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
  /// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
  fn clean(device: &Device) {
      let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
      let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
      // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
      let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
      let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
      assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
  }
  ```

  Vulkan messages are process-wide, so the gate runs the Rust suites with `--test-threads=1`. A report then belongs to the test that printed it.
- **The full gate.** Every task ends with this gate, and the step before its commit names it. Do not commit until the gate is green. A task may skip a platform only when it changes no code compiled there, and its gate step then says so.
  - Write the per-backend counts and the `skipped:` lines into the task report, and compare them with Task 1's baseline.
  - A failure in a test this task didn't touch is still this task's to fix, unless the baseline recorded it.
  - **W (Windows):** run the GPU check before each GPU line.

    ```bash
    export CARGO_TARGET_DIR=R:/cs-cmdlist-target
    COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=d3d12 cargo test -j 8 -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    for w in dx12 vulkan; do COMPUSHADY_TEST_DEBUG=1 WGPU_BACKEND=$w COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"; done
    cargo test -j 8 -p compushady-capi
    cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    cd test
    for b in d3d12 vulkan; do COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=wgpu PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done
    cd ..
    ```

  - **WASM (Windows):** `cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm`. This is the cargo build that `node js/build.mjs` wraps. The wasm crate builds compushady with only `wgpu` and `naga`, so it catches code that assumes `dxc` or a native backend. It must build with no new warnings. Tasks 2, 3 and 5 edit the wasm crate's struct literals, so they need this build too. The JS browser suite joins the gate from Task 21 (JS) on.
  - **L (Linux):** copy the sources (above) into `/var/tmp/roberto-br/compushady-cmdlist`, then:

    ```bash
    COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -j 8 -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    cargo test -j 8 -p compushady-capi && cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    cd test && for b in vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.so COMPUSHADY_BACKEND=$b PYTHONPATH=../python python3 -m unittest 2>&1 | tail -3; done; cd ..
    ```

  - **M (Mac):** copy the sources into `~/compushady-cmdlist`, then:

    ```bash
    COMPUSHADY_TEST_DEBUG=1 MTL_DEBUG_LAYER=1 COMPUSHADY_TEST_BACKEND=metal cargo test -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=vulkan cargo test -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=wgpu cargo test -p compushady -- --test-threads=1 --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
    cargo test -p compushady-capi && cargo build -p compushady-capi && cargo build --release -p compushady-capi
    cd test && for b in metal vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.dylib COMPUSHADY_BACKEND=$b PYTHONPATH=../python python3 -m unittest 2>&1 | tail -3; done; cd ..
    ```

  - **Python setup:** `COMPUSHADY_NATIVE_LIB` points Python at the build. If it then can't find DXC, set `COMPUSHADY_DXC_PATH` to the copy the `compushady` crate's build downloaded (under `<target>/debug/.compushady-dxc/`). The scripts `run_tests.bat` (D3D12, Vulkan), `run_tests.sh` (Vulkan only) and `run_tests_mac.sh` (Metal, Vulkan) don't run wgpu, so the gate calls `python -m unittest` directly.
  - **Quick inner loop:** while a task is in progress, run only the files it touches on one backend: `--test formats --test views --test samplers`, or `--lib` for unit tests. That loop never replaces the gate.
- **Dependencies:** no new crates.
- **Defaults:**
  - `SamplerDesc::default()`, `TextureDesc::d2(..)`, `CopyRegion::default()` and `ViewDesc::new()` reproduce today's behaviour (spec §9).
  - The existing Rust suite and Python suite keep passing unchanged on every backend.
  - Every existing format value and its `pixel_size()` stay as they are.
- **Texture size and layouts.** For every format outside the legacy list (`layout::is_legacy`), each backend sets `ResourceInfo::row_pitch` and `ResourceInfo::size` from `layout::mip0_layout(desc, align)`: the layout of mip 0, plane 0, one slice. That includes D3D12, whose `GetCopyableFootprints` total differs for one-row mips. So for these formats:
  - `texture.size() == texture.plane_layout(0, first plane).size`, and every other plane's mip-0 layout fits in `size()`.
  - Python's `Buffer(texture.size)` is big enough for an `upload2d(texture=...)` of mip 0 of any plane, and the Python helpers size their buffers from `plane_layout` anyway.
  - Task 6's round-trip test asserts both, on every backend.
  - Legacy formats keep the backend's numbers, unchanged.
- **Vulkan barriers use the image's full aspect.** Every image stays in `GENERAL` layout, so a barrier changes no layout, and per-plane precision buys nothing. The validation rules forbid it anyway:
  - VUID-VkImageMemoryBarrier-image-03320: depth-stencil images need DEPTH|STENCIL unless `separateDepthStencilLayouts` is enabled, which this plan does not do.
  - VUID-VkImageMemoryBarrier-image-01671: a non-disjoint multi-planar image (NV12) needs COLOR.
  
  So barriers and any transition inside `record_copy` use `aspect(format)` (DEPTH|STENCIL, COLOR for NV12) over the mip and layer of the subresource. Single-plane aspects (DEPTH, STENCIL, PLANE_0, PLANE_1) appear only in copy regions (`imageSubresource`) and in view creation.
- **Lessons from steps 1 and 2:**
  - `Device::finish(fence)` is an associated function (`Device::finish(self.submit(list)?)?`). One-shot GPU work goes through `self.device.one_shot(|l| ..)`, never a hand-made list.
  - Use the real API names, and check every signature you cite against the code before writing a call. Where this plan names something that doesn't exist, the code wins: adapt, and say so in the task report.
  - Python follows the existing naming: snake_case keywords (`num_instances`, `start_*`) and constants in `UPPER_CASE` beside the existing ones.
  - Every test asserts pixels or values that its own shader or clear can produce. Never assert a value that depends on another test or on undefined contents, and never weaken an assertion to make a test pass.
  - Every Vulkan usage flag, Vulkan feature and wgpu `TextureUsages` or `Features` a new path needs is added explicitly at creation. Nothing is implied.
  - Metal: the untracked-resource fences (`untracked` encoders, step 1) apply to every new encoder (blit, compute, render) this plan adds.
  - wgpu 30: naga's HLSL backend refuses some builtins, and WebGPU has no draw counts. A wgpu path that cannot be honest returns `Error::Unsupported`. Planned `Unsupported` paths on wgpu:
    - `D24_UNORM_S8_UINT`: `Depth24Plus` is not byte-addressable for copies.
    - NV12: not exposed through compushady's wgpu backend in this step.
    - BC, ETC2 and ASTC where the adapter lacks the feature.
    - `mutable_format` to anything but the sRGB twin.
    - Border colours without `ADDRESS_MODE_CLAMP_TO_BORDER`.
    - Uploading the depth plane of `D32_FLOAT_S8X24_UINT`.
- **Format numbers:** `ASTC_{W}X{H}_UNORM = 0x1100 + 4·i`, with `_UNORM_SRGB` at +1 and `_HDR` at +2, where `i` indexes `4×4, 5×4, 5×5, 6×5, 6×6, 8×5, 8×6, 8×8, 10×5, 10×6, 10×8, 10×10, 12×10, 12×12`. ETC2/EAC use `0x1000`–`0x1009`. Everything else uses its DXGI value (spec §3.1).
- **Names:** an sRGB twin is always `X_UNORM_SRGB` (`BC1_UNORM_SRGB`, `ETC2_R8G8B8_UNORM_SRGB`, `ASTC_4X4_UNORM_SRGB`).
- **User rulings, 2026-11-29 (the spec is binding):**
  - **R1, copies per subresource:** copies are tracked with `Sub::Sub`, as spec §7 says. A copy touches only the mip, slice and plane it names on each side. `Sub::Whole` is left for buffers and one-subresource textures. Task 5 implements this and tests that a copy into mip 1 records no barrier against a pass writing mip 0.
  - **R2, new C functions:** the C API has no texture or sampler descriptor to extend, since creation takes scalar arguments. So `compushady_device_create_texture2` and `compushady_device_create_sampler2` take new structs, and the old functions stay as wrappers. That is how this step "extends descriptors" (spec §9). `CompushadyCopyRegion` and `CompushadyDepthTarget` grow in place; the renamed C API hasn't been released, so no old binaries exist to break.
  - **R3, stencil load in C:** spec §10.1 holds in C too. A zeroed `stencil_load` is `0`, which is Load, and Load (or Clear) on a depth-only target is an error. C callers on depth-only targets set `stencil_load = 2` (DontCare) explicitly, and the C doc comment says so. The Python wrapper sets DontCare unless a stencil is given.
  - **R4, round-trip coverage:** the round-trip test covers every compressed format the device supports, by looping over `Format::ALL` and `format_caps`, not one format per family.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/format.rs` | Format table (`formats!` with block extent and size), `Plane`, `PlaneInfo`, format metadata. Unit-tested. |
| `crates/compushady/src/layout.rs` (new) | `SubresourceLayout`, block- and plane-aware layouts (`plane_layout`, `mip0_layout`), texture creation shape rules (`check_texture`). Unit-tested. |
| `crates/compushady/src/copy.rs` | `resolve_copy` with planes, block alignment and block-compatible texture copies. |
| `crates/compushady/src/view.rs` (new) | `ViewDesc`, `ResolvedView`, `resolve_view`, `view_info`, `check_bindable`. Unit-tested. |
| `crates/compushady/src/types.rs` | `SamplerDesc` fields, `BorderColor`, `AddressMode::Border`, `FormatCaps`, `TextureDesc::mutable_format`, `CopyRegion` planes. |
| `crates/compushady/src/tracker.rs` | `Sub::Sub`, `Subs` entries, `subresource`/`split`, `view_subs`. |
| `crates/compushady/src/command_list.rs` | Per-subresource view uses, per-subresource copy uses (`copy_sub`, `add_use`), target rules for views, stencil load. |
| `crates/compushady/src/render_pass.rs` | `DepthTarget::stencil`. |
| `crates/compushady/src/lib.rs` | `Device::format_caps` (cached), creation checks, `Resource::view`, `Resource::plane_layout`, binding checks. |
| `crates/compushady/src/backend/mod.rs` | `DeviceImpl::format_caps`, `check_plane_copy`, `legacy_caps`, `require_legacy_sampler`, `ResourceImpl::view`, the new `view_of`, `ResourceInfo::{planes, subresources}`, `DepthTargetImpl::stencil`. |
| `crates/compushady/src/backend/vulkan/*` | Formats, caps, feature enabling, mutable/NV12 images, views, samplers, plane and block copies, stencil, full-aspect barriers per mip and layer. |
| `crates/compushady/src/backend/d3d12/*` | Formats, typeless families, caps, depth-stencil and NV12 resources, `uav_capable` from the resource flags, views, samplers, plane copies, stencil, per-subresource transitions. |
| `crates/compushady/src/backend/metal/*` | Formats, caps table, NV12 as two textures, views, samplers, plane copies, stencil. |
| `crates/compushady/src/backend/wgpu/*` | Formats, caps, features, views, samplers, plane copies, stencil, honest `Unsupported`. |
| `crates/compushady/tests/formats.rs` (new) | Decode of known blocks, round-trip and partial copies, packed formats, NV12 (spec §8.2–8.4, 8.7). |
| `crates/compushady/tests/views.rs` (new) | Views, depth-stencil, slice targets, the barrier counts of passes and copies, and `validation_is_clean` (spec §8.5, 8.6, 8.9). |
| `crates/compushady/tests/samplers.rs` (new) | Samplers (spec §8.8). |
| `crates/compushady-capi/src/lib.rs` | `compushady_device_create_texture2`, `compushady_device_create_sampler2`, `compushady_texture_view`, `compushady_device_format_caps`, `compushady_texture_plane_layout`, planes in `CompushadyCopyRegion` (one `copy_region` helper), stencil in `CompushadyDepthTarget`. |
| `test/test_capi.py` (new) | The new C API through ctypes, with its own struct copies (spec §8.10). |
| `python/compushady/__init__.py`, `_native.py`, `formats.py` | Constants, keywords, `view`, `plane_layout`, `get_format_caps`, block metadata. |
| `test/test_formats_views.py` (new) | Python tests (spec §8.10). |
| `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`, `js/test/tests.js` | JS camelCase equivalents. |
| `js/gen-formats.mjs` (new), `js/formats.js`, `js/formats.d.ts` | The JS format constants and block metadata, generated from `formats.py`. |
| `README.md`, `js/README.md` | Docs (there is no `CHANGELOG.md`). |

---

### Task 1: Format table and metadata (core)

**Files:**
- Modify: `crates/compushady/src/format.rs`. Rewrite it; the complete file is below.
- Modify: `crates/compushady/src/lib.rs`: `pub use format::Format;` becomes `pub use format::{Format, Plane, PlaneInfo};`
- Test: unit tests at the end of `format.rs`

**Interfaces:**
- Consumes: nothing.
- Produces (public; every later task uses these):

```rust
impl Format {
    pub const fn pixel_size(self) -> Option<u32>;   // Some for 1×1 non-planar formats (RGB9E5 4, R11G11B10 4, D24S8 4, D32S8 8); None for block-compressed, NV12, unknown
    pub const fn block_size(self) -> Option<u32>;   // bytes per block; None for NV12 and unknown
    pub const fn block_extent(self) -> (u32, u32);  // (1, 1) uncompressed and unknown
    pub const fn name(self) -> Option<&'static str>;
    pub const ALL: &'static [Format];               // 116 formats
    pub const fn planes(self) -> &'static [PlaneInfo]; // empty for single-plane formats
    pub const fn plane_count(self) -> u32;          // max(1, planes().len())
    pub const fn is_compressed(self) -> bool;
    pub const fn is_bc(self) -> bool;
    pub const fn is_planar(self) -> bool;           // NV12
    pub fn is_depth(self) -> bool;                  // D32_FLOAT, D24_UNORM_S8_UINT, D32_FLOAT_S8X24_UINT
    pub const fn has_stencil(self) -> bool;
    pub const fn is_srgb(self) -> bool;
    pub const fn view_family(self) -> u32;          // the value of the family's UNORM (or FLOAT) member
    /// (plane slice, plane info). `Plane::All` resolves on single-plane formats; `Plane::Depth`
    /// on `D32_FLOAT` resolves as `All`. Errors are `Error::Value`.
    pub fn resolve_plane(self, plane: Plane) -> crate::Result<(u32, PlaneInfo)>;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)] #[repr(u32)]
pub enum Plane { #[default] All = 0, Depth = 1, Stencil = 2, Y = 3, Uv = 4 }
impl Plane { pub fn from_u32(v: u32) -> Option<Plane>; }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneInfo { pub plane: Plane, pub format: Format, pub subsampling: (u32, u32) }
```

- [ ] **Step 1: Baseline: the full gate on the untouched branch**

Before changing anything, run the full gate: W, WASM, L and M (Global Constraints). It records the suite counts and `skipped:` lines that every later task is compared with. Expected: everything passes. Write the per-platform, per-backend counts into the Task 1 report. Write down any known failure or validation report now, so later tasks aren't blamed for it.

- [ ] **Step 2: Write the failing unit tests**

Append these to `format.rs`. They use methods that don't exist yet:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    /// (format, value, block extent, block size, sRGB, view family) for every non-ASTC new format
    /// and a sample of the existing ones (spec §8.1).
    const TABLE: &[(Format, u32, (u32, u32), Option<u32>, bool, u32)] = &[
        (Format::R8G8B8A8_UNORM, 28, (1, 1), Some(4), false, 28),
        (Format::R8G8B8A8_UNORM_SRGB, 29, (1, 1), Some(4), true, 28),
        (Format::R8G8B8A8_SINT, 32, (1, 1), Some(4), false, 28),
        (Format::B8G8R8A8_UNORM_SRGB, 91, (1, 1), Some(4), true, 87),
        (Format::R32_UINT, 42, (1, 1), Some(4), false, 41),
        (Format::D32_FLOAT, 40, (1, 1), Some(4), false, 40),
        (Format::R16_UNORM, 55, (1, 1), Some(2), false, 55),
        (Format::D32_FLOAT_S8X24_UINT, 20, (1, 1), Some(8), false, 20),
        (Format::R11G11B10_FLOAT, 26, (1, 1), Some(4), false, 26),
        (Format::D24_UNORM_S8_UINT, 45, (1, 1), Some(4), false, 45),
        (Format::R9G9B9E5_SHAREDEXP, 67, (1, 1), Some(4), false, 67),
        (Format::BC1_UNORM, 71, (4, 4), Some(8), false, 71),
        (Format::BC1_UNORM_SRGB, 72, (4, 4), Some(8), true, 71),
        (Format::BC2_UNORM, 74, (4, 4), Some(16), false, 74),
        (Format::BC2_UNORM_SRGB, 75, (4, 4), Some(16), true, 74),
        (Format::BC3_UNORM, 77, (4, 4), Some(16), false, 77),
        (Format::BC3_UNORM_SRGB, 78, (4, 4), Some(16), true, 77),
        (Format::BC4_UNORM, 80, (4, 4), Some(8), false, 80),
        (Format::BC4_SNORM, 81, (4, 4), Some(8), false, 81),
        (Format::BC5_UNORM, 83, (4, 4), Some(16), false, 83),
        (Format::BC5_SNORM, 84, (4, 4), Some(16), false, 84),
        (Format::BC6H_UF16, 95, (4, 4), Some(16), false, 95),
        (Format::BC6H_SF16, 96, (4, 4), Some(16), false, 96),
        (Format::BC7_UNORM, 98, (4, 4), Some(16), false, 98),
        (Format::BC7_UNORM_SRGB, 99, (4, 4), Some(16), true, 98),
        (Format::NV12, 103, (1, 1), None, false, 103),
        (Format::ETC2_R8G8B8_UNORM, 0x1000, (4, 4), Some(8), false, 0x1000),
        (Format::ETC2_R8G8B8_UNORM_SRGB, 0x1001, (4, 4), Some(8), true, 0x1000),
        (Format::ETC2_R8G8B8A1_UNORM, 0x1002, (4, 4), Some(8), false, 0x1002),
        (Format::ETC2_R8G8B8A1_UNORM_SRGB, 0x1003, (4, 4), Some(8), true, 0x1002),
        (Format::ETC2_R8G8B8A8_UNORM, 0x1004, (4, 4), Some(16), false, 0x1004),
        (Format::ETC2_R8G8B8A8_UNORM_SRGB, 0x1005, (4, 4), Some(16), true, 0x1004),
        (Format::EAC_R11_UNORM, 0x1006, (4, 4), Some(8), false, 0x1006),
        (Format::EAC_R11_SNORM, 0x1007, (4, 4), Some(8), false, 0x1007),
        (Format::EAC_R11G11_UNORM, 0x1008, (4, 4), Some(16), false, 0x1008),
        (Format::EAC_R11G11_SNORM, 0x1009, (4, 4), Some(16), false, 0x1009),
    ];

    const ASTC_BLOCKS: [(u32, u32); 14] = [(4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (8, 5), (8, 6), (8, 8), (10, 5), (10, 6), (10, 8), (10, 10), (12, 10), (12, 12)];

    #[test]
    fn table() {
        for &(f, value, extent, size, srgb, family) in TABLE {
            let n = f.name().unwrap();
            assert_eq!(f.0, value, "{n}");
            assert_eq!(f.block_extent(), extent, "{n}");
            assert_eq!(f.block_size(), size, "{n}");
            assert_eq!(f.is_srgb(), srgb, "{n}");
            assert_eq!(f.view_family(), family, "{n}");
            assert_eq!(f.is_compressed(), extent != (1, 1), "{n}");
        }
    }

    #[test]
    fn astc() {
        for (i, &(w, h)) in ASTC_BLOCKS.iter().enumerate() {
            for (k, suffix) in ["UNORM", "UNORM_SRGB", "HDR"].iter().enumerate() {
                let f = Format(0x1100 + 4 * i as u32 + k as u32);
                assert_eq!(f.name().unwrap(), format!("ASTC_{w}X{h}_{suffix}"), "{f:?}");
                assert_eq!(f.block_extent(), (w, h));
                assert_eq!(f.block_size(), Some(16));
                assert_eq!(f.pixel_size(), None);
                assert_eq!(f.is_srgb(), k == 1);
                assert_eq!(f.view_family(), if k == 2 { f.0 } else { 0x1100 + 4 * i as u32 });
            }
        }
        assert_eq!(Format::ASTC_4X4_UNORM.0, 0x1100);
        assert_eq!(Format::ASTC_12X12_HDR.0, 0x1136);
    }

    #[test]
    fn existing_pixel_sizes_are_unchanged() {
        let old: &[(u32, u32)] = &[
            (2, 16), (3, 16), (4, 16), (6, 12), (7, 12), (8, 12), (10, 8), (11, 8), (12, 8), (13, 8), (14, 8), (16, 8), (17, 8), (18, 8),
            (24, 4), (25, 4), (28, 4), (29, 4), (30, 4), (31, 4), (32, 4), (34, 4), (35, 4), (36, 4), (37, 4), (38, 4), (40, 4), (41, 4),
            (42, 4), (43, 4), (49, 2), (50, 2), (51, 2), (52, 2), (54, 2), (55, 2), (57, 2), (58, 2), (59, 2), (61, 1), (62, 1), (63, 1),
            (64, 1), (87, 4), (91, 4),
        ];
        for &(v, size) in old {
            assert_eq!(Format(v).pixel_size(), Some(size), "{v}");
            assert_eq!(Format(v).block_size(), Some(size), "{v}");
            assert!(Format(v).planes().is_empty(), "{v}");
        }
        assert_eq!(Format::BC7_UNORM.pixel_size(), None);
        assert_eq!(Format::NV12.pixel_size(), None);
        assert_eq!(Format::D32_FLOAT_S8X24_UINT.pixel_size(), Some(8));
    }

    #[test]
    fn names_round_trip_and_values_are_unique() {
        assert_eq!(Format::ALL.len(), 116);
        for f in Format::ALL {
            let n = f.name().unwrap();
            assert_eq!(Format::ALL.iter().filter(|g| g.name() == Some(n)).count(), 1, "{n}");
            assert_eq!(Format::ALL.iter().filter(|g| g.0 == f.0).count(), 1, "{n}");
        }
        assert_eq!(Format(1).name(), None);
        assert_eq!(Format(1).block_size(), None);
    }

    #[test]
    fn planes() {
        let ds = Format::D24_UNORM_S8_UINT.planes();
        assert_eq!(ds.len(), 2);
        assert_eq!((ds[0].plane, ds[0].format, ds[0].subsampling), (Plane::Depth, Format::R32_FLOAT, (1, 1)));
        assert_eq!((ds[1].plane, ds[1].format, ds[1].subsampling), (Plane::Stencil, Format::R8_UINT, (1, 1)));
        assert_eq!(Format::D32_FLOAT_S8X24_UINT.planes(), ds);
        let nv = Format::NV12.planes();
        assert_eq!((nv[0].plane, nv[0].format, nv[0].subsampling), (Plane::Y, Format::R8_UNORM, (1, 1)));
        assert_eq!((nv[1].plane, nv[1].format, nv[1].subsampling), (Plane::Uv, Format::R8G8_UNORM, (2, 2)));
        assert!(Format::D32_FLOAT.planes().is_empty());
        assert_eq!(Format::NV12.plane_count(), 2);
        assert_eq!(Format::BC1_UNORM.plane_count(), 1);
        assert!(Format::NV12.is_planar() && !Format::D24_UNORM_S8_UINT.is_planar());
        assert!(Format::D24_UNORM_S8_UINT.is_depth() && Format::D24_UNORM_S8_UINT.has_stencil());
        assert!(Format::D32_FLOAT.is_depth() && !Format::D32_FLOAT.has_stencil());
        assert!(Format::BC1_UNORM.is_bc() && Format::BC7_UNORM_SRGB.is_bc() && !Format::ETC2_R8G8B8_UNORM.is_bc());
        assert!(!Format(73).is_bc());
    }

    #[test]
    fn resolve_plane() {
        assert_eq!(Format::BC1_UNORM.resolve_plane(Plane::All).unwrap(), (0, PlaneInfo { plane: Plane::All, format: Format::BC1_UNORM, subsampling: (1, 1) }));
        assert_eq!(Format::D32_FLOAT.resolve_plane(Plane::Depth).unwrap().1.plane, Plane::All);
        assert_eq!(Format::D32_FLOAT_S8X24_UINT.resolve_plane(Plane::Stencil).unwrap().0, 1);
        assert_eq!(Format::NV12.resolve_plane(Plane::Uv).unwrap().0, 1);
        assert!(Format::NV12.resolve_plane(Plane::All).is_err());
        assert!(Format::NV12.resolve_plane(Plane::Depth).is_err());
        assert!(Format::R8G8B8A8_UNORM.resolve_plane(Plane::Stencil).is_err());
        assert_eq!(Plane::from_u32(4), Some(Plane::Uv));
        assert_eq!(Plane::from_u32(5), None);
    }
}
```

- [ ] **Step 3: Run the tests to see them fail**

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib format::`
Expected: compile errors (`no associated item named BC1_UNORM`, `block_extent` not found).

- [ ] **Step 4: Write `format.rs`**

Replace everything above the test module with:

```rust
//! Pixel formats.
//!
//! Formats keep the DXGI numbering used by compushady since its first release, so values
//! stored by existing programs (and the Python `compushady.formats` constants) stay valid.
//! Formats DXGI lacks use compushady-only values: ETC2/EAC at 0x1000, ASTC at 0x1100 + 4·i
//! (+1 sRGB, +2 HDR) for the i-th block size (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §3).

use crate::{Error, Result};

/// A pixel/texel format (DXGI numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Format(pub u32);

/// A plane of a texture: the whole texel (`All`), the depth or stencil of a depth-stencil
/// format, or the luma (`Y`) and chroma (`Uv`) of NV12.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum Plane {
    #[default]
    All = 0,
    Depth = 1,
    Stencil = 2,
    Y = 3,
    Uv = 4,
}

impl Plane {
    /// The C, Python and JS value.
    pub fn from_u32(v: u32) -> Option<Plane> {
        Some(match v {
            0 => Plane::All,
            1 => Plane::Depth,
            2 => Plane::Stencil,
            3 => Plane::Y,
            4 => Plane::Uv,
            _ => return None,
        })
    }
}

/// One plane of a multi-plane format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneInfo {
    pub plane: Plane,
    /// What the plane reads and copies as. The depth plane of `D24_UNORM_S8_UINT` copies as
    /// 4 bytes (24 bits of depth in the low bits, 8 unused) and reads as float.
    pub format: Format,
    /// Divisor of the texture size: (1, 1), or (2, 2) for the NV12 chroma.
    pub subsampling: (u32, u32),
}

const DEPTH_STENCIL_PLANES: &[PlaneInfo] = &[
    PlaneInfo { plane: Plane::Depth, format: Format::R32_FLOAT, subsampling: (1, 1) },
    PlaneInfo { plane: Plane::Stencil, format: Format::R8_UINT, subsampling: (1, 1) },
];

const NV12_PLANES: &[PlaneInfo] = &[
    PlaneInfo { plane: Plane::Y, format: Format::R8_UNORM, subsampling: (1, 1) },
    PlaneInfo { plane: Plane::Uv, format: Format::R8G8_UNORM, subsampling: (2, 2) },
];

/// `NAME = value, bytes per block, block width, block height;` (bytes 0: planar).
macro_rules! formats {
    ($($name:ident = $value:expr, $size:expr, $bw:expr, $bh:expr;)*) => {
        impl Format {
            $(pub const $name: Format = Format($value);)*

            /// Every format known to compushady.
            pub const ALL: &'static [Format] = &[$(Format::$name),*];

            /// Size in bytes of a single texel: `None` for unknown, block-compressed and planar formats.
            pub const fn pixel_size(self) -> Option<u32> {
                match self.0 {
                    $($value => if $bw == 1 && $bh == 1 && $size > 0 { Some($size) } else { None },)*
                    _ => None,
                }
            }

            /// Bytes per block (per texel for 1×1 formats): `None` for unknown and planar formats.
            pub const fn block_size(self) -> Option<u32> {
                match self.0 {
                    $($value => if $size > 0 { Some($size) } else { None },)*
                    _ => None,
                }
            }

            /// Block width and height in texels: (1, 1) for uncompressed (and unknown) formats.
            pub const fn block_extent(self) -> (u32, u32) {
                match self.0 {
                    $($value => ($bw, $bh),)*
                    _ => (1, 1),
                }
            }

            /// The constant name (as exposed in `compushady.formats`).
            pub const fn name(self) -> Option<&'static str> {
                match self.0 {
                    $($value => Some(stringify!($name)),)*
                    _ => None,
                }
            }
        }
    };
}

formats! {
    R32G32B32A32_FLOAT = 2, 16, 1, 1;
    R32G32B32A32_UINT = 3, 16, 1, 1;
    R32G32B32A32_SINT = 4, 16, 1, 1;
    R32G32B32_FLOAT = 6, 12, 1, 1;
    R32G32B32_UINT = 7, 12, 1, 1;
    R32G32B32_SINT = 8, 12, 1, 1;
    R16G16B16A16_FLOAT = 10, 8, 1, 1;
    R16G16B16A16_UNORM = 11, 8, 1, 1;
    R16G16B16A16_UINT = 12, 8, 1, 1;
    R16G16B16A16_SNORM = 13, 8, 1, 1;
    R16G16B16A16_SINT = 14, 8, 1, 1;
    R32G32_FLOAT = 16, 8, 1, 1;
    R32G32_UINT = 17, 8, 1, 1;
    R32G32_SINT = 18, 8, 1, 1;
    R10G10B10A2_UNORM = 24, 4, 1, 1;
    R10G10B10A2_UINT = 25, 4, 1, 1;
    R8G8B8A8_UNORM = 28, 4, 1, 1;
    R8G8B8A8_UNORM_SRGB = 29, 4, 1, 1;
    R8G8B8A8_UINT = 30, 4, 1, 1;
    R8G8B8A8_SNORM = 31, 4, 1, 1;
    R8G8B8A8_SINT = 32, 4, 1, 1;
    R16G16_FLOAT = 34, 4, 1, 1;
    R16G16_UNORM = 35, 4, 1, 1;
    R16G16_UINT = 36, 4, 1, 1;
    R16G16_SNORM = 37, 4, 1, 1;
    R16G16_SINT = 38, 4, 1, 1;
    D32_FLOAT = 40, 4, 1, 1;
    R32_FLOAT = 41, 4, 1, 1;
    R32_UINT = 42, 4, 1, 1;
    R32_SINT = 43, 4, 1, 1;
    R8G8_UNORM = 49, 2, 1, 1;
    R8G8_UINT = 50, 2, 1, 1;
    R8G8_SNORM = 51, 2, 1, 1;
    R8G8_SINT = 52, 2, 1, 1;
    R16_FLOAT = 54, 2, 1, 1;
    // compushady always exposed R16_UNORM as 55 (DXGI's D16_UNORM); kept for compatibility.
    R16_UNORM = 55, 2, 1, 1;
    R16_UINT = 57, 2, 1, 1;
    R16_SNORM = 58, 2, 1, 1;
    R16_SINT = 59, 2, 1, 1;
    R8_UNORM = 61, 1, 1, 1;
    R8_UINT = 62, 1, 1, 1;
    R8_SNORM = 63, 1, 1, 1;
    R8_SINT = 64, 1, 1, 1;
    B8G8R8A8_UNORM = 87, 4, 1, 1;
    B8G8R8A8_UNORM_SRGB = 91, 4, 1, 1;
    // Packed floats and depth-stencil (depth-stencil copies go per plane).
    D32_FLOAT_S8X24_UINT = 20, 8, 1, 1;
    R11G11B10_FLOAT = 26, 4, 1, 1;
    D24_UNORM_S8_UINT = 45, 4, 1, 1;
    R9G9B9E5_SHAREDEXP = 67, 4, 1, 1;
    // BC.
    BC1_UNORM = 71, 8, 4, 4;
    BC1_UNORM_SRGB = 72, 8, 4, 4;
    BC2_UNORM = 74, 16, 4, 4;
    BC2_UNORM_SRGB = 75, 16, 4, 4;
    BC3_UNORM = 77, 16, 4, 4;
    BC3_UNORM_SRGB = 78, 16, 4, 4;
    BC4_UNORM = 80, 8, 4, 4;
    BC4_SNORM = 81, 8, 4, 4;
    BC5_UNORM = 83, 16, 4, 4;
    BC5_SNORM = 84, 16, 4, 4;
    BC6H_UF16 = 95, 16, 4, 4;
    BC6H_SF16 = 96, 16, 4, 4;
    BC7_UNORM = 98, 16, 4, 4;
    BC7_UNORM_SRGB = 99, 16, 4, 4;
    // Planar: Y R8_UNORM (1, 1) and UV R8G8_UNORM (2, 2).
    NV12 = 103, 0, 1, 1;
    // ETC2/EAC.
    ETC2_R8G8B8_UNORM = 0x1000, 8, 4, 4;
    ETC2_R8G8B8_UNORM_SRGB = 0x1001, 8, 4, 4;
    ETC2_R8G8B8A1_UNORM = 0x1002, 8, 4, 4;
    ETC2_R8G8B8A1_UNORM_SRGB = 0x1003, 8, 4, 4;
    ETC2_R8G8B8A8_UNORM = 0x1004, 16, 4, 4;
    ETC2_R8G8B8A8_UNORM_SRGB = 0x1005, 16, 4, 4;
    EAC_R11_UNORM = 0x1006, 8, 4, 4;
    EAC_R11_SNORM = 0x1007, 8, 4, 4;
    EAC_R11G11_UNORM = 0x1008, 16, 4, 4;
    EAC_R11G11_SNORM = 0x1009, 16, 4, 4;
    // ASTC: 0x1100 + 4·i (+1 sRGB, +2 HDR).
    ASTC_4X4_UNORM = 0x1100, 16, 4, 4;
    ASTC_4X4_UNORM_SRGB = 0x1101, 16, 4, 4;
    ASTC_4X4_HDR = 0x1102, 16, 4, 4;
    ASTC_5X4_UNORM = 0x1104, 16, 5, 4;
    ASTC_5X4_UNORM_SRGB = 0x1105, 16, 5, 4;
    ASTC_5X4_HDR = 0x1106, 16, 5, 4;
    ASTC_5X5_UNORM = 0x1108, 16, 5, 5;
    ASTC_5X5_UNORM_SRGB = 0x1109, 16, 5, 5;
    ASTC_5X5_HDR = 0x110A, 16, 5, 5;
    ASTC_6X5_UNORM = 0x110C, 16, 6, 5;
    ASTC_6X5_UNORM_SRGB = 0x110D, 16, 6, 5;
    ASTC_6X5_HDR = 0x110E, 16, 6, 5;
    ASTC_6X6_UNORM = 0x1110, 16, 6, 6;
    ASTC_6X6_UNORM_SRGB = 0x1111, 16, 6, 6;
    ASTC_6X6_HDR = 0x1112, 16, 6, 6;
    ASTC_8X5_UNORM = 0x1114, 16, 8, 5;
    ASTC_8X5_UNORM_SRGB = 0x1115, 16, 8, 5;
    ASTC_8X5_HDR = 0x1116, 16, 8, 5;
    ASTC_8X6_UNORM = 0x1118, 16, 8, 6;
    ASTC_8X6_UNORM_SRGB = 0x1119, 16, 8, 6;
    ASTC_8X6_HDR = 0x111A, 16, 8, 6;
    ASTC_8X8_UNORM = 0x111C, 16, 8, 8;
    ASTC_8X8_UNORM_SRGB = 0x111D, 16, 8, 8;
    ASTC_8X8_HDR = 0x111E, 16, 8, 8;
    ASTC_10X5_UNORM = 0x1120, 16, 10, 5;
    ASTC_10X5_UNORM_SRGB = 0x1121, 16, 10, 5;
    ASTC_10X5_HDR = 0x1122, 16, 10, 5;
    ASTC_10X6_UNORM = 0x1124, 16, 10, 6;
    ASTC_10X6_UNORM_SRGB = 0x1125, 16, 10, 6;
    ASTC_10X6_HDR = 0x1126, 16, 10, 6;
    ASTC_10X8_UNORM = 0x1128, 16, 10, 8;
    ASTC_10X8_UNORM_SRGB = 0x1129, 16, 10, 8;
    ASTC_10X8_HDR = 0x112A, 16, 10, 8;
    ASTC_10X10_UNORM = 0x112C, 16, 10, 10;
    ASTC_10X10_UNORM_SRGB = 0x112D, 16, 10, 10;
    ASTC_10X10_HDR = 0x112E, 16, 10, 10;
    ASTC_12X10_UNORM = 0x1130, 16, 12, 10;
    ASTC_12X10_UNORM_SRGB = 0x1131, 16, 12, 10;
    ASTC_12X10_HDR = 0x1132, 16, 12, 10;
    ASTC_12X12_UNORM = 0x1134, 16, 12, 12;
    ASTC_12X12_UNORM_SRGB = 0x1135, 16, 12, 12;
    ASTC_12X12_HDR = 0x1136, 16, 12, 12;
}

impl Format {
    pub fn is_depth(self) -> bool {
        matches!(self, Format::D32_FLOAT | Format::D24_UNORM_S8_UINT | Format::D32_FLOAT_S8X24_UINT)
    }

    pub const fn has_stencil(self) -> bool {
        matches!(self.0, 20 | 45)
    }

    pub const fn is_compressed(self) -> bool {
        let (w, h) = self.block_extent();
        w > 1 || h > 1
    }

    /// BC1–BC7: mip 0 width and height must be multiples of 4 (spec §3.3).
    pub const fn is_bc(self) -> bool {
        matches!(self.0, 71..=84 | 95..=99) && self.block_size().is_some()
    }

    pub const fn is_planar(self) -> bool {
        self.0 == 103
    }

    const fn is_astc(self) -> bool {
        self.0 >= 0x1100 && self.0 <= 0x1136 && self.0 % 4 != 3
    }

    pub const fn is_srgb(self) -> bool {
        matches!(self.0, 29 | 72 | 75 | 78 | 91 | 99 | 0x1001 | 0x1003 | 0x1005) || (self.is_astc() && self.0 % 4 == 1)
    }

    /// The formats a view of a `mutable_format` texture can use are those of the same family
    /// (spec §4.2). The value is the family's UNORM (or FLOAT) member; a format alone in its
    /// family returns its own value.
    pub const fn view_family(self) -> u32 {
        match self.0 {
            28..=32 => 28,
            87 | 91 => 87,
            41..=43 => 41,
            72 | 75 | 78 | 99 | 0x1001 | 0x1003 | 0x1005 => self.0 - 1,
            v if self.is_astc() && v % 4 == 1 => v - 1,
            v => v,
        }
    }

    /// The planes of a multi-plane format; empty for single-plane formats.
    pub const fn planes(self) -> &'static [PlaneInfo] {
        match self.0 {
            20 | 45 => DEPTH_STENCIL_PLANES,
            103 => NV12_PLANES,
            _ => &[],
        }
    }

    pub const fn plane_count(self) -> u32 {
        let n = self.planes().len() as u32;
        if n == 0 { 1 } else { n }
    }

    /// The plane slice (D3D12's `PlaneSlice`) and description of `plane`.
    pub fn resolve_plane(self, plane: Plane) -> Result<(u32, PlaneInfo)> {
        let planes = self.planes();
        let name = self.name().unwrap_or("this format");
        if planes.is_empty() {
            return match plane {
                Plane::All => Ok((0, PlaneInfo { plane: Plane::All, format: self, subsampling: (1, 1) })),
                Plane::Depth if self == Format::D32_FLOAT => Ok((0, PlaneInfo { plane: Plane::All, format: self, subsampling: (1, 1) })),
                p => Err(Error::Value(format!("{name} has no {p:?} plane"))),
            };
        }
        if plane == Plane::All {
            return Err(Error::Value(format!("{name} has several planes: name one of {:?}", planes.iter().map(|p| p.plane).collect::<Vec<_>>())));
        }
        planes
            .iter()
            .position(|p| p.plane == plane)
            .map(|i| (i as u32, planes[i]))
            .ok_or_else(|| Error::Value(format!("{name} has no {plane:?} plane")))
    }
}
```

`is_bc` also checks `block_size()`, so the values inside its ranges that are not formats (73, 76, 79, 82) return false.

- [ ] **Step 5: Run the unit tests**

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib format::`
Expected: 6 passed.

Then run every unit test in the crate: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib`. Expected: all pass. `is_depth()` now covers more formats, but nothing creates those yet.

- [ ] **Step 6: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: the baseline counts plus the 6 `format::` unit tests. Nothing creates the new formats yet, so the GPU suites are unchanged.

- [ ] **Step 7: Commit**

```bash
git commit -m "Add block-compressed, packed, depth-stencil and NV12 formats" -- crates/compushady/src/format.rs crates/compushady/src/lib.rs
```

---

### Task 2: Block layouts, texture creation rules and plane copies (core)

**Files:**
- Create: `crates/compushady/src/layout.rs`
- Modify: `crates/compushady/src/lib.rs`:
  - add `mod layout;` and `pub use layout::SubresourceLayout;`;
  - in `create_texture_placed`, the creation checks;
  - in `create_buffer_placed`, refuse typed depth-stencil buffers;
  - add `Resource::plane_layout`;
  - in `check_copy`, call the plane hook.
- Modify: `crates/compushady/src/types.rs`:
  - `TextureDesc::mutable_format` (set in `d1`/`d2`/`d3`) and `with_mutable_format`;
  - `CopyRegion::{src_plane, dst_plane}`.
- Modify: `crates/compushady/src/copy.rs`: `resolve_copy` with planes and block rules; plane fields in `ResolvedCopy`.
- Modify: `crates/compushady/src/backend/mod.rs`:
  - `ResourceInfo::{mip_row_pitch, mip_size}` become block-aware;
  - add `ResourceInfo::{planes, subresources}`;
  - add `DeviceImpl::check_plane_copy`.
- Modify: the `CopyRegion { .. }` literals in `crates/compushady-capi/src/lib.rs` (the existing `copy_region` helper) and `crates/compushady-wasm/src/lib.rs` (`copy_region`): add `src_plane: cs::Plane::All, dst_plane: cs::Plane::All` until the C and JS tasks expose them. Outside `types.rs` no `TextureDesc` literal lacks `..`; if `grep -rn "TextureDesc {" crates --include=*.rs` finds one, add `mutable_format: false` to it.
- Modify: each backend's `record_copy` (`d3d12/resource.rs`, `vulkan/resource.rs`, `metal/resource.rs`, `wgpu/mod.rs`): bind the new plane fields and refuse non-`All` planes for now.
- Test: unit tests in `layout.rs` and `copy.rs`.

**Interfaces:**
- Consumes: Task 1 `Format` metadata, `Plane`, `PlaneInfo`, `Format::resolve_plane`.
- Produces:

```rust
// layout.rs (SubresourceLayout is re-exported from lib.rs)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubresourceLayout { pub width: u32, pub height: u32, pub blocks_wide: u32, pub blocks_high: u32, pub block_size: u32, pub row_pitch: u32, pub size: u64 }
pub(crate) fn plane_layout(desc: &TextureDesc, mip: u32, plane: Plane, align: u32) -> Result<SubresourceLayout>;
pub(crate) fn is_legacy(format: Format) -> bool;   // the layout of mip 0 comes from the backend's ResourceInfo
pub(crate) fn plane0(format: Format) -> Plane;     // the first plane (All for single-plane formats)
pub(crate) fn mip0_layout(desc: &TextureDesc, align: u32) -> (u32, u64); // (row_pitch, size) of plane 0, mip 0: backends use it for non-legacy formats
pub(crate) fn check_texture(desc: &TextureDesc) -> Result<()>;           // spec §3.3 shape rules

// types.rs
pub struct TextureDesc { /* existing */ pub mutable_format: bool }
impl TextureDesc { pub fn with_mutable_format(self, mutable_format: bool) -> Self; }
pub struct CopyRegion { /* existing */ pub src_plane: Plane, pub dst_plane: Plane }

// copy.rs
pub enum ResolvedCopy {
    BufferToBuffer { size: u64, src_offset: u64, dst_offset: u64 },
    BufferToTexture { src_offset: u64, dst_slice: u32, dst_mip: u32, dst_plane: Plane },
    TextureToBuffer { dst_offset: u64, src_slice: u32, src_mip: u32, src_plane: Plane },
    TextureToTexture { src: [u32; 3], dst: [u32; 3], extent: [u32; 3], src_slice: u32, dst_slice: u32, src_mip: u32, dst_mip: u32, src_plane: Plane, dst_plane: Plane },
}
// A resolved plane is the PlaneInfo::plane of Format::resolve_plane: Plane::All for single-plane formats.

// backend/mod.rs
impl ResourceInfo { pub fn planes(&self) -> u32; pub fn subresources(&self) -> u32; } // planes: Format::plane_count (1 for buffers); subresources: mips·slices·planes
trait DeviceImpl { fn check_plane_copy(&self, format: Format, plane: Plane, into_texture: bool) -> Result<()> { Ok(()) } }

// lib.rs
impl Resource { pub fn plane_layout(&self, mip: u32, plane: Plane) -> Result<SubresourceLayout>; }
```

- [ ] **Step 1: Write `layout.rs` with failing unit tests**

```rust
//! Block- and plane-aware layouts of texture subresources in buffers, and the shape rules of
//! texture creation (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §3.3, §3.4).

use crate::copy::size_by_pitch;
use crate::{Error, Format, Plane, Result, TextureDesc, TextureDimension};

/// The layout of one mip of one plane (one slice) in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubresourceLayout {
    /// Texels of this mip and plane.
    pub width: u32,
    pub height: u32,
    pub blocks_wide: u32,
    pub blocks_high: u32,
    /// Bytes per block (per texel for uncompressed formats).
    pub block_size: u32,
    /// Bytes per row of blocks, aligned to the backend's row alignment.
    pub row_pitch: u32,
    /// Bytes of one slice.
    pub size: u64,
}

/// Formats whose mip 0 layout comes from the backend's `ResourceInfo` (`row_pitch`, `size`), as
/// before step 3: single-plane, 1×1 formats.
pub(crate) fn is_legacy(format: Format) -> bool {
    format.pixel_size().is_some() && format.planes().is_empty()
}

/// The plane that `mip_row_pitch` and `mip_size` describe: the first one.
pub(crate) fn plane0(format: Format) -> Plane {
    format.planes().first().map_or(Plane::All, |p| p.plane)
}

pub(crate) fn plane_layout(desc: &TextureDesc, mip: u32, plane: Plane, align: u32) -> Result<SubresourceLayout> {
    if mip >= desc.mips.max(1) {
        return Err(Error::Value(format!("invalid mip level {mip} (the texture has {})", desc.mips.max(1))));
    }
    let (_, info) = desc.format.resolve_plane(plane)?;
    let block_size = info.format.block_size().ok_or_else(|| Error::Value(format!("invalid pixel format {:?}", info.format)))?;
    let [w, h, d] = desc.mip_extent(mip);
    let (width, height) = (w.div_ceil(info.subsampling.0), h.div_ceil(info.subsampling.1));
    let (bw, bh) = info.format.block_extent();
    let (blocks_wide, blocks_high) = (width.div_ceil(bw), height.div_ceil(bh));
    let row_pitch = (blocks_wide * block_size).next_multiple_of(align.max(1));
    let size = size_by_pitch(row_pitch as u64, blocks_wide as u64, blocks_high as u64, d as u64, block_size as u64);
    Ok(SubresourceLayout { width, height, blocks_wide, blocks_high, block_size, row_pitch, size })
}

/// `(row_pitch, size)` of mip 0 of plane 0, for backends creating a texture in a non-legacy format.
pub(crate) fn mip0_layout(desc: &TextureDesc, align: u32) -> (u32, u64) {
    plane_layout(desc, 0, plane0(desc.format), align).map_or((0, 0), |l| (l.row_pitch, l.size))
}

/// The shape rules of spec §3.3 (the caller has already checked the format is known).
pub(crate) fn check_texture(desc: &TextureDesc) -> Result<()> {
    let f = desc.format;
    let name = f.name().unwrap_or("?");
    if f.is_compressed() {
        if desc.dimension != TextureDimension::D2 {
            return Err(Error::Value(format!("{name} textures must be 2D")));
        }
        if desc.sparse {
            return Err(Error::Unsupported(format!("sparse {name} textures")));
        }
        if f.is_bc() && (desc.width % 4 != 0 || desc.height % 4 != 0) {
            return Err(Error::Value(format!("{name} textures need a width and height multiple of 4 ({}x{} given)", desc.width, desc.height)));
        }
    }
    if f.is_planar() {
        if desc.dimension != TextureDimension::D2 || desc.width % 2 != 0 || desc.height % 2 != 0 || desc.mips != 1 || desc.slices != 1 {
            return Err(Error::Value(format!("{name} textures are 2D, with an even width and height, one mip and one slice ({}x{}, {} mips, {} slices given)", desc.width, desc.height, desc.mips, desc.slices)));
        }
        if desc.sparse {
            return Err(Error::Unsupported(format!("sparse {name} textures")));
        }
    }
    if f.has_stencil() && desc.dimension != TextureDimension::D2 {
        return Err(Error::Value(format!("{name} textures must be 2D")));
    }
    if desc.mutable_format && (f.is_depth() || f.is_planar()) {
        return Err(Error::Value(format!("mutable_format is not allowed with {name}: its plane views do not need it")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc1_layout_with_256_alignment() {
        let d = TextureDesc::d2(64, 64, Format::BC1_UNORM).with_mips(0);
        let l = plane_layout(&d, 0, Plane::All, 256).unwrap();
        assert_eq!((l.width, l.height, l.blocks_wide, l.blocks_high, l.block_size, l.row_pitch), (64, 64, 16, 16, 8, 256));
        assert_eq!(l.size, 256 * 15 + 128);
        // mip 4 is 4x4: one block; mip 5 is 2x2: still one block (a partial block)
        let l4 = plane_layout(&d, 4, Plane::All, 1).unwrap();
        assert_eq!((l4.blocks_wide, l4.blocks_high, l4.row_pitch, l4.size), (1, 1, 8, 8));
        let l5 = plane_layout(&d, 5, Plane::All, 1).unwrap();
        assert_eq!((l5.width, l5.blocks_wide, l5.size), (2, 1, 8));
        assert!(plane_layout(&d, 7, Plane::All, 1).is_err());
    }

    #[test]
    fn astc_partial_blocks() {
        let d = TextureDesc::d2(100, 30, Format::ASTC_12X12_UNORM);
        let l = plane_layout(&d, 0, Plane::All, 1).unwrap();
        assert_eq!((l.blocks_wide, l.blocks_high, l.row_pitch, l.size), (9, 3, 144, 432));
    }

    #[test]
    fn planes() {
        let nv = TextureDesc::d2(64, 32, Format::NV12);
        let y = plane_layout(&nv, 0, Plane::Y, 1).unwrap();
        assert_eq!((y.width, y.height, y.block_size, y.row_pitch, y.size), (64, 32, 1, 64, 2048));
        let uv = plane_layout(&nv, 0, Plane::Uv, 256).unwrap();
        assert_eq!((uv.width, uv.height, uv.block_size, uv.row_pitch), (32, 16, 2, 256));
        assert!(plane_layout(&nv, 0, Plane::All, 1).is_err());
        let ds = TextureDesc::d2(8, 8, Format::D32_FLOAT_S8X24_UINT);
        assert_eq!(plane_layout(&ds, 0, Plane::Depth, 1).unwrap().block_size, 4);
        assert_eq!(plane_layout(&ds, 0, Plane::Stencil, 1).unwrap().block_size, 1);
        assert_eq!(mip0_layout(&ds, 1), (32, 256));
        assert_eq!(plane0(Format::NV12), Plane::Y);
        assert!(is_legacy(Format::R9G9B9E5_SHAREDEXP) && !is_legacy(Format::D24_UNORM_S8_UINT) && !is_legacy(Format::BC1_UNORM));
    }

    #[test]
    fn creation_rules() {
        assert!(check_texture(&TextureDesc::d2(64, 64, Format::BC7_UNORM).with_mips(0).with_slices(3)).is_ok());
        assert!(matches!(check_texture(&TextureDesc::d2(6, 8, Format::BC7_UNORM)), Err(Error::Value(_))));
        assert!(check_texture(&TextureDesc::d2(6, 7, Format::ASTC_6X6_UNORM)).is_ok());
        assert!(check_texture(&TextureDesc::d3(8, 8, 8, Format::BC1_UNORM)).is_err());
        assert!(matches!(check_texture(&TextureDesc { sparse: true, ..TextureDesc::d2(8, 8, Format::BC1_UNORM) }), Err(Error::Unsupported(_))));
        assert!(check_texture(&TextureDesc::d2(8, 6, Format::NV12)).is_ok());
        assert!(check_texture(&TextureDesc::d2(7, 6, Format::NV12)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::NV12).with_mips(2)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::NV12).with_slices(2)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::D24_UNORM_S8_UINT).with_slices(4).with_mips(0)).is_ok());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::D32_FLOAT).with_mutable_format(true)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM).with_mutable_format(true)).is_ok());
    }
}
```

Add `mod layout;` and `pub use layout::SubresourceLayout;` to `lib.rs`.

- [ ] **Step 2: Add `mutable_format` and the copy planes to `types.rs`**

```rust
pub struct TextureDesc {
    // existing fields, then:
    /// Views may use another format of the texture's view family (spec §4.2): D3D12 creates
    /// it typeless, Vulkan with MUTABLE_FORMAT, Metal with PixelFormatView. Not with depth or
    /// planar formats.
    pub mutable_format: bool,
}
```

- `d1`, `d2` and `d3` set `mutable_format: false`.
- Add `pub fn with_mutable_format(mut self, mutable_format: bool) -> Self { self.mutable_format = mutable_format; self }`.
- If `grep` finds another `TextureDesc { .. }` literal without `..`, add `mutable_format: false` to it.

In `CopyRegion`, after `dst_mip`:

```rust
    /// The plane copied from a multi-plane texture (spec §3.4); `Plane::All` for single-plane
    /// formats and buffers.
    pub src_plane: crate::Plane,
    pub dst_plane: crate::Plane,
```

`CopyRegion` keeps `#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]`; `Plane` derives all of them.

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib layout::`
Expected: 4 passed. If `check_texture` is unused at this point, add `#[allow(dead_code)]` only until Step 5 wires it in, then remove it.

- [ ] **Step 3: Block-aware `ResourceInfo` (backend/mod.rs)**

Replace `mip_row_pitch` and `mip_size`, and add the two counts:

```rust
    /// Row pitch of mip level `mip` (plane 0) in a buffer (for copies), rows of blocks aligned
    /// to `align` bytes ([`ResourceImpl::row_alignment`]).
    pub fn mip_row_pitch(&self, mip: u32, align: u32) -> u32 {
        let Some(t) = self.texture else { return self.row_pitch };
        if mip == 0 && crate::layout::is_legacy(t.format) {
            return self.row_pitch;
        }
        crate::layout::plane_layout(&t, mip, crate::layout::plane0(t.format), align).map_or(0, |l| l.row_pitch)
    }
    /// Bytes of mip level `mip` (plane 0) of one slice in a buffer (for copies).
    pub fn mip_size(&self, mip: u32, align: u32) -> u64 {
        let Some(t) = self.texture else { return self.size };
        if mip == 0 && crate::layout::is_legacy(t.format) {
            return self.size;
        }
        crate::layout::plane_layout(&t, mip, crate::layout::plane0(t.format), align).map_or(0, |l| l.size)
    }
    /// Planes of a texture (1 for buffers and single-plane formats).
    pub fn planes(&self) -> u32 {
        self.texture.map_or(1, |t| t.format.plane_count())
    }
    /// Subresources (mips · slices · planes): the tracker's per-subresource index range.
    pub fn subresources(&self) -> u32 {
        self.mips() * self.slices() * self.planes()
    }
```

For legacy formats this gives exactly the old numbers. The old code computed mips above 0 with `pixel_size` and `size_by_pitch`, which `plane_layout` reproduces for 1×1 formats.

Add to `DeviceImpl`:

```rust
    /// Refuse a plane copy the backend cannot do (wgpu: the depth plane of D32S8 into a
    /// texture). `into_texture`: the plane is the copy's destination.
    fn check_plane_copy(&self, _format: Format, _plane: Plane, _into_texture: bool) -> Result<()> {
        Ok(())
    }
```

- [ ] **Step 4: Write the failing copy tests**

Append to the `tests` module of `copy.rs`:

```rust
    use crate::{Format, Plane, TextureDesc};

    fn texture(desc: TextureDesc, align: u32) -> ResourceInfo {
        let (row_pitch, size) = if crate::layout::is_legacy(desc.format) {
            let pitch = (desc.width * desc.format.pixel_size().unwrap()).next_multiple_of(align);
            (pitch, size_by_pitch(pitch as u64, desc.width as u64, desc.height as u64, 1, desc.format.pixel_size().unwrap() as u64))
        } else {
            crate::layout::mip0_layout(&desc, align)
        };
        ResourceInfo { texture: Some(desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default }
    }

    #[test]
    fn compressed_buffer_copies_use_blocks() {
        let t = texture(TextureDesc::d2(16, 8, Format::BC1_UNORM).with_mips(0), 256);
        // mip 0: 4x2 blocks, pitch 256: 256 + 32 bytes
        assert!(resolve_copy(&buffer(288), 1, &t, 256, &CopyRegion::default()).is_ok());
        assert!(resolve_copy(&buffer(287), 1, &t, 256, &CopyRegion::default()).is_err());
        // a 2x2 tail mip (mip 3) is one block of 8 bytes
        assert!(resolve_copy(&buffer(8), 1, &t, 1, &CopyRegion { dst_mip: 3, ..Default::default() }).is_ok());
        // buffer offsets are multiples of the block size
        assert!(resolve_copy(&buffer(512), 1, &t, 256, &CopyRegion { size: 288, src_offset: 4, ..Default::default() }).is_err());
        assert!(resolve_copy(&buffer(512), 1, &t, 256, &CopyRegion { size: 288, src_offset: 8, ..Default::default() }).is_ok());
    }

    #[test]
    fn compressed_texture_copies_are_block_aligned() {
        let a = texture(TextureDesc::d2(16, 16, Format::BC7_UNORM).with_mips(0), 1);
        let b = texture(TextureDesc::d2(16, 16, Format::BC7_UNORM_SRGB).with_mips(0), 1);
        let ok = |r: CopyRegion| resolve_copy(&a, 1, &b, 1, &r).is_ok();
        assert!(ok(CopyRegion { src_x: 4, dst_y: 8, width: 8, height: 4, ..Default::default() }));
        assert!(!ok(CopyRegion { src_x: 2, width: 4, height: 4, ..Default::default() }));
        assert!(!ok(CopyRegion { width: 6, height: 4, ..Default::default() }));
        // a 2x2 mip copies whole: the region reaches the edge of both mips
        assert!(ok(CopyRegion { src_mip: 3, dst_mip: 3, ..Default::default() }));
        // different block sizes cannot be copied
        let c = texture(TextureDesc::d2(16, 16, Format::BC1_UNORM), 1);
        assert!(resolve_copy(&a, 1, &c, 1, &CopyRegion::default()).is_err());
    }

    #[test]
    fn plane_copies() {
        let nv = texture(TextureDesc::d2(8, 4, Format::NV12), 1);
        // the whole of a planar texture cannot be copied
        assert!(resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion::default()).is_err());
        let c = resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion { src_plane: Plane::Uv, ..Default::default() }).unwrap();
        assert_eq!(c, ResolvedCopy::TextureToBuffer { dst_offset: 0, src_slice: 0, src_mip: 0, src_plane: Plane::Uv });
        // UV is 4x2 texels of 2 bytes: 16 bytes
        assert!(resolve_copy(&nv, 1, &buffer(15), 1, &CopyRegion { src_plane: Plane::Uv, ..Default::default() }).is_err());
        let ds = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT_S8X24_UINT), 1);
        assert!(resolve_copy(&buffer(16), 1, &ds, 1, &CopyRegion { dst_plane: Plane::Stencil, ..Default::default() }).is_ok());
        assert!(resolve_copy(&buffer(16), 1, &ds, 1, &CopyRegion::default()).is_err());
        // a plane on a buffer side, or on a single-plane texture other than Depth on D32_FLOAT
        assert!(resolve_copy(&buffer(16), 1, &ds, 1, &CopyRegion { src_plane: Plane::Y, dst_plane: Plane::Stencil, ..Default::default() }).is_err());
        let d32 = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT), 1);
        let c = resolve_copy(&d32, 1, &buffer(64), 1, &CopyRegion { src_plane: Plane::Depth, ..Default::default() }).unwrap();
        assert_eq!(c, ResolvedCopy::TextureToBuffer { dst_offset: 0, src_slice: 0, src_mip: 0, src_plane: Plane::All });
    }

    #[test]
    fn legacy_copies_are_unchanged() {
        let t = texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM), 256);
        let c = resolve_copy(&buffer(t.size), 1, &t, 256, &CopyRegion::default()).unwrap();
        assert_eq!(c, ResolvedCopy::BufferToTexture { src_offset: 0, dst_slice: 0, dst_mip: 0, dst_plane: Plane::All });
    }
```

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib copy::`
Expected: compile errors (no `src_plane` field in the `ResolvedCopy` variants).

- [ ] **Step 5: Implement the copy rules in `copy.rs`**

Replace the `ResolvedCopy` enum with the one in the Interfaces block. Then replace `resolve_copy` with:

```rust
/// Port of `compushady_check_copy_to` (legacy `common.cpp`), same rules and defaults, plus the
/// block and plane rules of spec §3.4. `src_align`/`dst_align`: row alignment of each
/// resource's backend in buffers (mip layouts).
pub fn resolve_copy(src: &ResourceInfo, src_align: u32, dst: &ResourceInfo, dst_align: u32, r: &CopyRegion) -> Result<ResolvedCopy> {
    if r.src_mip >= src.mips() || r.dst_mip >= dst.mips() {
        return Err(Error::Value(format!("invalid mip level (src_mip: {}, src mips: {}, dst_mip: {}, dst mips: {})", r.src_mip, src.mips(), r.dst_mip, dst.mips())));
    }
    let src_plane = resolve_plane(src, r.src_plane)?;
    let dst_plane = resolve_plane(dst, r.dst_plane)?;
    let size = if r.size != 0 {
        r.size
    } else if src.is_buffer() {
        src.size
    } else {
        plane_size(src, src_align, r.src_mip, src_plane)?
    };
    match (src.is_buffer(), dst.is_buffer()) {
        (true, true) => {
            if r.src_offset + size > src.size || r.dst_offset + size > dst.size {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (src_size: {}, src_offset: {}, dst_size: {}, dst_offset: {})",
                    src.size, r.src_offset, dst.size, r.dst_offset
                )));
            }
            Ok(ResolvedCopy::BufferToBuffer { size, src_offset: r.src_offset, dst_offset: r.dst_offset })
        }
        (true, false) => {
            check_block_offset(dst, dst_plane, r.src_offset)?;
            if r.src_offset + size > src.size || size < plane_size(dst, dst_align, r.dst_mip, dst_plane)? || r.dst_slice >= dst.slices() {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (src_size: {}, src_offset: {}, dst_size: {}, dst_width: {}, dst_height: {}, dst_depth: {} dst_slices: {})",
                    src.size, r.src_offset, dst.size, dst.width(), dst.height(), dst.depth(), dst.slices()
                )));
            }
            Ok(ResolvedCopy::BufferToTexture { src_offset: r.src_offset, dst_slice: r.dst_slice, dst_mip: r.dst_mip, dst_plane })
        }
        (false, true) => {
            check_block_offset(src, src_plane, r.dst_offset)?;
            if r.dst_offset + size > dst.size || size < plane_size(src, src_align, r.src_mip, src_plane)? || r.src_slice >= src.slices() {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (dst_size: {}, dst_offset: {}, src_size: {}, src_width: {}, src_height: {}, src_depth: {} src_slices: {})",
                    dst.size, r.dst_offset, src.size, src.width(), src.height(), src.depth(), src.slices()
                )));
            }
            Ok(ResolvedCopy::TextureToBuffer { dst_offset: r.dst_offset, src_slice: r.src_slice, src_mip: r.src_mip, src_plane })
        }
        (false, false) => {
            let (st, dt) = (src.texture.unwrap(), dst.texture.unwrap());
            let sf = plane_format(src, src_plane);
            let df = plane_format(dst, dst_plane);
            if sf.block_extent() != df.block_extent() || sf.block_size() != df.block_size() {
                return Err(Error::Value(format!("{sf:?} and {df:?} have different blocks: they cannot be copied into each other")));
            }
            let [sw, sh, sd] = plane_extent(&st, r.src_mip, src_plane);
            let [dw, dh, dd] = plane_extent(&dt, r.dst_mip, dst_plane);
            let width = if r.width == 0 { sw } else { r.width };
            let height = if r.height == 0 { sh } else { r.height };
            let depth = if r.depth == 0 { sd } else { r.depth };
            if r.src_x + width > sw
                || r.src_y + height > sh
                || r.src_z + depth > sd
                || r.dst_x + width > dw
                || r.dst_y + height > dh
                || r.dst_z + depth > dd
                || r.src_slice >= src.slices()
                || r.dst_slice >= dst.slices()
            {
                return Err(Error::Value(format!(
                    "Resource requested size to copy (width: {width}, height: {height}, depth: {depth}) is out of bounds (src_width: {}, src_height: {}, src_depth: {} src_slices: {}, dst_width: {}, dst_height: {}, dst_depth: {}, dst_slices: {})",
                    src.width(), src.height(), src.depth(), src.slices(), dst.width(), dst.height(), dst.depth(), dst.slices()
                )));
            }
            let (bw, bh) = sf.block_extent();
            let edge_x = r.src_x + width == sw && r.dst_x + width == dw;
            let edge_y = r.src_y + height == sh && r.dst_y + height == dh;
            if r.src_x % bw != 0 || r.dst_x % bw != 0 || r.src_y % bh != 0 || r.dst_y % bh != 0 || (width % bw != 0 && !edge_x) || (height % bh != 0 && !edge_y) {
                return Err(Error::Value(format!(
                    "{sf:?} copies go by {bw}x{bh} blocks: origins and sizes must be multiples of the block, except a size reaching the right or bottom edge of both mips"
                )));
            }
            Ok(ResolvedCopy::TextureToTexture {
                src: [r.src_x, r.src_y, r.src_z],
                dst: [r.dst_x, r.dst_y, r.dst_z],
                extent: [width, height, depth],
                src_slice: r.src_slice,
                dst_slice: r.dst_slice,
                src_mip: r.src_mip,
                dst_mip: r.dst_mip,
                src_plane,
                dst_plane,
            })
        }
    }
}

/// The plane a copy names on `info`: `Plane::All` for buffers and single-plane textures.
fn resolve_plane(info: &ResourceInfo, plane: Plane) -> Result<Plane> {
    match info.texture {
        None if plane == Plane::All => Ok(Plane::All),
        None => Err(Error::Value(format!("a buffer has no {plane:?} plane"))),
        Some(t) => Ok(t.format.resolve_plane(plane)?.1.plane),
    }
}

fn plane_format(info: &ResourceInfo, plane: Plane) -> Format {
    let f = info.texture.unwrap().format;
    f.resolve_plane(plane).map_or(f, |(_, p)| p.format)
}

fn plane_extent(t: &TextureDesc, mip: u32, plane: Plane) -> [u32; 3] {
    let [w, h, d] = t.mip_extent(mip);
    let (sx, sy) = t.format.resolve_plane(plane).map_or((1, 1), |(_, p)| p.subsampling);
    [w.div_ceil(sx), h.div_ceil(sy), d]
}

/// Bytes of one slice of `mip` and `plane` in a buffer: the backend's size for mip 0 of legacy formats.
fn plane_size(info: &ResourceInfo, align: u32, mip: u32, plane: Plane) -> Result<u64> {
    let t = info.texture.unwrap();
    if mip == 0 && crate::layout::is_legacy(t.format) {
        return Ok(info.size);
    }
    Ok(crate::layout::plane_layout(&t, mip, plane, align)?.size)
}

fn check_block_offset(texture: &ResourceInfo, plane: Plane, offset: u64) -> Result<()> {
    let f = plane_format(texture, plane);
    let block = f.block_size().unwrap_or(1) as u64;
    if f.is_compressed() && offset % block != 0 {
        return Err(Error::Value(format!("the buffer offset of a {f:?} copy must be a multiple of {block} bytes ({offset} given)")));
    }
    Ok(())
}
```

Add `use crate::{Format, Plane, TextureDesc};` at the top of `copy.rs`.

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib copy::`
Expected: compile errors in the backends' `record_copy` only; the next step fixes them.

- [ ] **Step 6: Keep the backends building**

In each backend's `record_copy`, bind the new fields. Until the backend's own task, refuse planes other than `All`. A plane is never `All` for a multi-plane texture, so this refuses every multi-plane copy:

```rust
ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane } => {
    if dst_plane != Plane::All {
        return Err(Error::Unsupported("plane copies on this backend".into()));
    }
    // the existing body
}
```

Do the same for `TextureToBuffer` (`src_plane`) and `TextureToTexture` (`src_plane`, `dst_plane`). Find each match with `grep -n "ResolvedCopy::" crates/compushady/src/backend -r`. Metal: make the same edit; the gate's M part compiles it.

- [ ] **Step 7: Creation checks, typed buffers and `plane_layout` in `lib.rs`**

In `create_texture_placed`, replace the `pixel_size().is_none()` check with:

```rust
        if desc.format.name().is_none() {
            return Err(Error::Value("invalid pixel format".into()));
        }
        layout::check_texture(&desc)?;
```

In `create_buffer_placed`, a typed buffer (one with a format) keeps its `pixel_size().is_none()` refusal; add `|| format.has_stencil()` to it. Find the check with `grep -n "pixel_size" crates/compushady/src/lib.rs`.

In `Resource::check_copy`, after the view check:

```rust
        let resolved = resolve_copy(self.info(), self.inner.row_alignment(), dst.info(), dst.inner.row_alignment(), region)?;
        match resolved {
            ResolvedCopy::BufferToTexture { dst_plane, .. } => self.device.inner.check_plane_copy(dst.info().texture.unwrap().format, dst_plane, true)?,
            ResolvedCopy::TextureToBuffer { src_plane, .. } => self.device.inner.check_plane_copy(self.info().texture.unwrap().format, src_plane, false)?,
            ResolvedCopy::TextureToTexture { src_plane, dst_plane, .. } => {
                self.device.inner.check_plane_copy(self.info().texture.unwrap().format, src_plane, false)?;
                self.device.inner.check_plane_copy(dst.info().texture.unwrap().format, dst_plane, true)?;
            }
            ResolvedCopy::BufferToBuffer { .. } => {}
        }
        Ok(resolved)
```

`Resource` has `device: Device`, and `Device::inner` is visible inside `lib.rs`. `CommandList::copy` calls `check_copy`, so lists get the check too; confirm with `grep -n "check_copy" crates/compushady/src`. The swapchain's `pixel_size()` check stays as it is (swapchain formats are step 7).

Add to `impl Resource`, next to `mip_size`:

```rust
    /// The layout of mip `mip` of `plane` in a buffer (spec §3.4): what `upload2d`,
    /// `readback2d` and copies of a block-compressed or multi-plane texture work in. For
    /// compressed formats `width`/`height` passed to `upload2d`/`readback2d` are
    /// `blocks_wide`/`blocks_high` and `bytes_per_pixel` is `block_size`.
    pub fn plane_layout(&self, mip: u32, plane: Plane) -> Result<SubresourceLayout> {
        let t = self.info().texture.ok_or_else(|| Error::Value("plane layouts are of textures".into()))?;
        let mut l = layout::plane_layout(&t, mip, plane, self.inner.row_alignment())?;
        if mip == 0 && layout::is_legacy(t.format) {
            // the backend's mip 0 layout (wgpu pads the size)
            l.row_pitch = self.info().row_pitch;
            l.size = self.info().size;
        }
        Ok(l)
    }
```

Extend the docs of `upload2d` and `readback2d` with the sentence about compressed formats from the comment above.

- [ ] **Step 8: Quick loop: the unit tests and one GPU suite**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib
COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked"
```

Expected: every unit test passes, and the D3D12 suite passes with the baseline counts.

- [ ] **Step 9: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: every unit test passes; the GPU suites, `compushady-capi` and Python match the baseline; the wasm crate builds with its new `CopyRegion` fields; Metal compiles and passes on the Mac.

- [ ] **Step 10: Commit**

```bash
git add -- crates/compushady/src/layout.rs
git commit -m "Lay out copies in blocks and planes, check texture shapes" -- crates/compushady/src/layout.rs crates/compushady/src/lib.rs crates/compushady/src/types.rs crates/compushady/src/copy.rs crates/compushady/src/backend crates/compushady/tests crates/compushady-capi/src/lib.rs crates/compushady-wasm/src/lib.rs
```

---

### Task 3: Sampler description and validation (core)

**Files:**
- Modify: `crates/compushady/src/types.rs`: `AddressMode::Border`, `BorderColor`, the new `SamplerDesc` fields with hand-written `Default`, `PartialEq`, `Eq` and `Hash`, and `SamplerDesc::validate`.
- Modify: `crates/compushady/src/lib.rs`: `Device::create_sampler` validates first.
- Modify: `crates/compushady/src/backend/mod.rs`: `pub fn require_legacy_sampler`.
- Modify: each backend's `create_sampler` (`d3d12/mod.rs`, `vulkan/mod.rs`, `metal/mod.rs`, `wgpu/mod.rs`; find them with `grep -n "fn create_sampler" -r crates/compushady/src/backend`): call `require_legacy_sampler(desc)?` first.
- Modify: the `SamplerDesc { .. }` literals in `crates/compushady/tests/heap.rs`, `crates/compushady-capi/src/lib.rs` and `crates/compushady-wasm/src/lib.rs`: add `..Default::default()`.
- Create: `crates/compushady/tests/samplers.rs`
- Test: unit tests in `types.rs` (a new `#[cfg(test)] mod sampler_tests`), and `tests/samplers.rs`.

**Interfaces:**
- Consumes: step 2's `CompareOp` (`crate::CompareOp`, derives `Clone, Copy, Debug, PartialEq, Eq, Hash`).
- Produces:

```rust
#[repr(u32)] pub enum AddressMode { #[default] Wrap = 0, Mirror = 1, Clamp = 2, Border = 3 }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)] #[repr(u32)]
pub enum BorderColor { #[default] TransparentBlack = 0, OpaqueBlack = 1, OpaqueWhite = 2 }
#[derive(Debug, Clone, Copy)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode, pub address_mode_v: AddressMode, pub address_mode_w: AddressMode,
    pub filter_min: Filter, pub filter_mag: Filter,
    pub filter_mip: Filter,          // default Point
    pub anisotropy: u32,             // 0 or 1 off; 2..=16
    pub compare: Option<CompareOp>,
    pub lod_min: f32,                // default 0.0
    pub lod_max: f32,                // default f32::MAX
    pub border: BorderColor,
}
impl SamplerDesc {
    pub(crate) fn validate(&self) -> Result<()>;   // Error::Sampler
    pub fn is_legacy(&self) -> bool;                // only step-2 fields differ from the defaults
}
// backend/mod.rs: until a backend maps the new fields
pub fn require_legacy_sampler(desc: &SamplerDesc) -> Result<()>;   // Error::Unsupported when !desc.is_legacy()
```

- [ ] **Step 1: Write the failing unit tests**

Append to `types.rs`:

```rust
#[cfg(test)]
mod sampler_tests {
    use super::*;
    use crate::CompareOp;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash(d: &SamplerDesc) -> u64 {
        let mut h = DefaultHasher::new();
        d.hash(&mut h);
        h.finish()
    }

    #[test]
    fn default_is_todays_sampler() {
        let d = SamplerDesc::default();
        assert_eq!((d.filter_min, d.filter_mag, d.filter_mip), (Filter::Point, Filter::Point, Filter::Point));
        assert_eq!((d.anisotropy, d.compare, d.lod_min, d.lod_max, d.border), (0, None, 0.0, f32::MAX, BorderColor::TransparentBlack));
        assert!(d.is_legacy());
        assert!(d.validate().is_ok());
        assert!(SamplerDesc { filter_min: Filter::Linear, address_mode_u: AddressMode::Clamp, ..Default::default() }.is_legacy());
        assert!(!SamplerDesc { filter_mip: Filter::Linear, ..Default::default() }.is_legacy());
        assert!(!SamplerDesc { address_mode_v: AddressMode::Border, ..Default::default() }.is_legacy());
    }

    #[test]
    fn eq_and_hash_compare_floats_by_bits() {
        let a = SamplerDesc { lod_max: 4.0, ..Default::default() };
        let b = SamplerDesc { lod_max: 4.0, ..Default::default() };
        assert_eq!(a, b);
        assert_eq!(hash(&a), hash(&b));
        assert_ne!(a, SamplerDesc::default());
        assert_ne!(SamplerDesc { lod_min: 0.0, ..Default::default() }, SamplerDesc { lod_min: -0.0, ..Default::default() });
        assert_ne!(SamplerDesc { compare: Some(CompareOp::LessEqual), ..Default::default() }, SamplerDesc::default());
    }

    #[test]
    fn validation() {
        let linear = SamplerDesc { filter_min: Filter::Linear, filter_mag: Filter::Linear, filter_mip: Filter::Linear, ..Default::default() };
        assert!(SamplerDesc { anisotropy: 16, ..linear }.validate().is_ok());
        assert!(SamplerDesc { anisotropy: 1, ..Default::default() }.validate().is_ok());
        assert!(matches!(SamplerDesc { anisotropy: 8, filter_mip: Filter::Point, ..linear }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { anisotropy: 17, ..linear }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { lod_min: 2.0, lod_max: 1.0, ..Default::default() }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { lod_min: -1.0, ..Default::default() }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { lod_max: f32::NAN, ..Default::default() }.validate(), Err(Error::Sampler(_))));
        assert!(SamplerDesc { lod_min: 0.0, lod_max: 0.0, ..Default::default() }.validate().is_ok());
    }
}
```

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib sampler_tests`
Expected: compile errors (`no field filter_mip`).

- [ ] **Step 2: Write the types**

In `types.rs`, add `Border = 3` to `AddressMode`, then:

```rust
/// The colour `AddressMode::Border` reads outside [0, 1].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum BorderColor {
    #[default]
    TransparentBlack = 0,
    OpaqueBlack = 1,
    OpaqueWhite = 2,
}

/// A sampler (spec §6). `SamplerDesc::default()` is the sampler of earlier releases: point
/// filters, wrap, nearest mip, no LOD clamp, no anisotropy, no comparison.
#[derive(Debug, Clone, Copy)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub filter_min: Filter,
    pub filter_mag: Filter,
    /// Filter between mips.
    pub filter_mip: Filter,
    /// 0 or 1: off. 2..=16, clamped to the device maximum; needs all three filters `Linear`.
    pub anisotropy: u32,
    /// A comparison sampler (`SamplerComparisonState`, `SampleCmp*`).
    pub compare: Option<crate::CompareOp>,
    pub lod_min: f32,
    pub lod_max: f32,
    /// Read by `AddressMode::Border`.
    pub border: BorderColor,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            address_mode_u: AddressMode::Wrap,
            address_mode_v: AddressMode::Wrap,
            address_mode_w: AddressMode::Wrap,
            filter_min: Filter::Point,
            filter_mag: Filter::Point,
            filter_mip: Filter::Point,
            anisotropy: 0,
            compare: None,
            lod_min: 0.0,
            lod_max: f32::MAX,
            border: BorderColor::TransparentBlack,
        }
    }
}

impl SamplerDesc {
    /// Everything but the floats, plus the floats' bits: the identity of `Eq` and `Hash`.
    fn key(&self) -> (AddressMode, AddressMode, AddressMode, Filter, Filter, Filter, u32, Option<crate::CompareOp>, u32, u32, BorderColor) {
        (
            self.address_mode_u,
            self.address_mode_v,
            self.address_mode_w,
            self.filter_min,
            self.filter_mag,
            self.filter_mip,
            self.anisotropy,
            self.compare,
            self.lod_min.to_bits(),
            self.lod_max.to_bits(),
            self.border,
        )
    }

    /// True when only the fields of earlier releases (address modes other than `Border`, min
    /// and mag filters) differ from the defaults.
    pub fn is_legacy(&self) -> bool {
        let d = SamplerDesc::default();
        [self.address_mode_u, self.address_mode_v, self.address_mode_w].iter().all(|m| *m != AddressMode::Border)
            && SamplerDesc { address_mode_u: d.address_mode_u, address_mode_v: d.address_mode_v, address_mode_w: d.address_mode_w, filter_min: d.filter_min, filter_mag: d.filter_mag, ..*self } == d
    }

    /// The rules of spec §6.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        if self.anisotropy > 16 {
            return Err(crate::Error::Sampler(format!("anisotropy is 0 or 1 (off) or 2 to 16 ({} given)", self.anisotropy)));
        }
        if self.anisotropy > 1 && !(self.filter_min == Filter::Linear && self.filter_mag == Filter::Linear && self.filter_mip == Filter::Linear) {
            return Err(crate::Error::Sampler("anisotropy needs filter_min, filter_mag and filter_mip all Linear".into()));
        }
        if !(self.lod_min >= 0.0 && self.lod_max >= 0.0 && self.lod_min <= self.lod_max) {
            return Err(crate::Error::Sampler(format!("the LOD range must be non-negative with lod_min <= lod_max ({}..{} given)", self.lod_min, self.lod_max)));
        }
        Ok(())
    }
}

impl PartialEq for SamplerDesc {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for SamplerDesc {}

impl std::hash::Hash for SamplerDesc {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}
```

`-0.0 >= 0.0` is true, so `lod_min: -0.0` validates. It is a different key from `0.0`, which is harmless.

In `backend/mod.rs`:

```rust
/// Backends that do not map the step 3 sampler fields yet call this first.
pub fn require_legacy_sampler(desc: &SamplerDesc) -> Result<()> {
    if desc.is_legacy() {
        Ok(())
    } else {
        Err(crate::Error::Unsupported("mip filters, anisotropy, comparison, LOD ranges and border colours on this backend".into()))
    }
}
```

In `lib.rs`:

```rust
    pub fn create_sampler(&self, desc: SamplerDesc) -> Result<Sampler> {
        desc.validate()?;
        Ok(Sampler { inner: self.inner.create_sampler(&desc)? })
    }
```

Add `require_legacy_sampler(desc)?;` as the first line of every backend's `create_sampler`. Add `..Default::default()` to the three struct literals listed under Files. Any backend `match` on `AddressMode` without a wildcard now misses `Border`. Map `Border` to the backend's clamp there; it is unreachable until that backend's task, because `require_legacy_sampler` refuses it.

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib sampler_tests`
Expected: 3 passed.

- [ ] **Step 3: Write `tests/samplers.rs` (spec §8.8)**

```rust
//! Samplers: mip filter, LOD range, anisotropy, comparison and border colours
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §6, §8.8).
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

/// Unwrap, or skip this device (printing why) when the backend does not support it yet.
macro_rules! supported {
    ($device:expr, $e:expr) => {
        match $e {
            Ok(v) => v,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {:?}: {m}", $device.backend());
                clean(&$device);
                continue;
            }
            Err(e) => panic!("{:?}: {e}", $device.backend()),
        }
    };
}

/// A 2x2 RGBA texture with 2 mips: every texel of mip `m` is `values[m]`.
fn two_mips(device: &Device, values: [u8; 2]) -> Texture {
    let t = device.create_texture(TextureDesc::d2(2, 2, Format::R8G8B8A8_UNORM).with_mips(2)).unwrap();
    for (mip, v) in values.iter().enumerate() {
        let [w, h, _] = t.info().texture.unwrap().mip_extent(mip as u32);
        let up = device.create_buffer(BufferDesc { size: t.mip_size(mip as u32), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let data: Vec<u8> = (0..w * h).flat_map(|_| [*v, *v, *v, 255]).collect();
        up.upload2d(&data, t.mip_row_pitch(mip as u32), w, h, 4).unwrap();
        up.copy_to(&t, &CopyRegion { dst_mip: mip as u32, ..Default::default() }).unwrap();
    }
    t
}

/// `out[0] = t.SampleLevel(s, push.uv, push.lod)`.
const SAMPLE_LEVEL: &str = r#"
struct Push { float2 uv; float lod; float pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, push.uv, push.lod);
}
"#;

fn sample_level(device: &Device, t: &Texture, s: &Sampler, uv: [f32; 2], lod: f32) -> [f32; 4] {
    let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
    let c = device.create_compute(&shaders::hlsl(SAMPLE_LEVEL, "main", "cs_6_0"), ComputeDesc { srv: &[t], uav: &[&out], samplers: &[s], push_size: 16, ..Default::default() }).unwrap();
    let push: Vec<u8> = [uv[0], uv[1], lod, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    c.dispatch(1, 1, 1, &push).unwrap();
    floats(device, &out, 4).try_into().unwrap()
}

fn floats(device: &Device, b: &Buffer, n: usize) -> Vec<f32> {
    let rb = device.create_buffer(BufferDesc { size: b.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:
{reports:#?}", device.backend());
}

#[test]
fn mip_filter_and_lod_range() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = two_mips(&device, [0, 255]);
        let trilinear = supported!(device, device.create_sampler(SamplerDesc { filter_min: Filter::Linear, filter_mag: Filter::Linear, filter_mip: Filter::Linear, ..Default::default() }));
        let r = sample_level(&device, &t, &trilinear, [0.5, 0.5], 0.5)[0];
        assert!((r - 0.5).abs() < 0.02, "{b:?}: trilinear at LOD 0.5 gave {r}");
        let clamped = supported!(device, device.create_sampler(SamplerDesc { lod_max: 0.0, ..Default::default() }));
        let r = sample_level(&device, &t, &clamped, [0.5, 0.5], 1.0)[0];
        assert_eq!(r, 0.0, "{b:?}: lod_max 0 must keep mip 0");
        // without the clamp, LOD 1 reads mip 1
        let point = device.create_sampler(SamplerDesc::default()).unwrap();
        assert_eq!(sample_level(&device, &t, &point, [0.5, 0.5], 1.0)[0], 1.0, "{b:?}");
        clean(&device);
    }
}

#[test]
fn anisotropy() {
    for device in devices() {
        let linear = SamplerDesc { filter_min: Filter::Linear, filter_mag: Filter::Linear, filter_mip: Filter::Linear, ..Default::default() };
        // the refusals come from the core's validation, before any backend: checked first, so the
        // interim backends (which skip below) check them too
        assert!(matches!(device.create_sampler(SamplerDesc { anisotropy: 4, filter_mip: Filter::Point, ..linear }), Err(Error::Sampler(_))));
        assert!(matches!(device.create_sampler(SamplerDesc { anisotropy: 17, ..linear }), Err(Error::Sampler(_))));
        assert!(matches!(device.create_sampler(SamplerDesc { lod_min: 2.0, lod_max: 1.0, ..Default::default() }), Err(Error::Sampler(_))));
        supported!(device, device.create_sampler(SamplerDesc { anisotropy: 16, ..linear }));
        clean(&device);
    }
}

/// `out[0]`/`out[1]`: the comparison of 0.4 and 0.6 with the depth at the centre.
const COMPARE: &str = r#"
Texture2D<float> depth : register(t0);
SamplerComparisonState s : register(s0);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.4);
    out_[1] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.6);
}
"#;

#[test]
fn comparison() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        if !device.capabilities().rasterizer || device.create_command_list().is_err() {
            continue;
        }
        let s = supported!(device, device.create_sampler(SamplerDesc { compare: Some(CompareOp::LessEqual), ..Default::default() }));
        // depth 0.5 everywhere, from a pass that only clears
        let d = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &d, load: Load::Clear(0.5), store: true }) }).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
        let c = supported!(device, device.create_compute(&shaders::hlsl(COMPARE, "main", "cs_6_0"), ComputeDesc { srv: &[&d], uav: &[&out], samplers: &[&s], ..Default::default() }));
        c.dispatch(1, 1, 1, &[]).unwrap();
        // LessEqual passes when the reference is <= the stored depth
        assert_eq!(floats(&device, &out, 2), vec![1.0, 0.0], "{b:?}");
        clean(&device);
    }
}

#[test]
fn border_colour() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = two_mips(&device, [0, 0]);
        let border = SamplerDesc { address_mode_u: AddressMode::Border, address_mode_v: AddressMode::Border, address_mode_w: AddressMode::Border, border: BorderColor::OpaqueWhite, ..Default::default() };
        let s = supported!(device, device.create_sampler(border));
        assert_eq!(sample_level(&device, &t, &s, [1.5, -0.5], 0.0), [1.0; 4], "{b:?}");
        assert_eq!(sample_level(&device, &t, &s, [0.5, 0.5], 0.0), [0.0, 0.0, 0.0, 1.0], "{b:?}");
        clean(&device);
    }
}
```

`DepthTarget` gains `stencil` in Task 5, which adds `stencil: Load::DontCare` to every `DepthTarget` literal, this one included.

The texture `two_mips` makes is 2×2, with mip 1 at 1×1. At LOD 0.5 with trilinear filtering, the result is halfway between 0 and 1 wherever it is sampled.

- [ ] **Step 4: Quick loop: the samplers file on D3D12**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test samplers -- --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected: 4 passed, with `skipped:` lines for every new sampler feature. `anisotropy` checks the three `Error::Sampler` refusals before it skips, because validation runs before the backend.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: 4 `samplers` tests passed on every backend, with `skipped:` lines for the new features (the backend tasks remove them); everything else matches the baseline; the wasm and capi crates build with `..Default::default()` in their `SamplerDesc` literals.

- [ ] **Step 6: Commit**

```bash
git add -- crates/compushady/tests/samplers.rs
git commit -m "Describe mip filters, anisotropy, comparison, LOD ranges and borders on samplers" -- crates/compushady/src/types.rs crates/compushady/src/lib.rs crates/compushady/src/backend crates/compushady/tests/samplers.rs crates/compushady/tests/heap.rs crates/compushady-capi/src/lib.rs crates/compushady-wasm/src/lib.rs
```

---

### Task 4: Views and format capabilities (core)

**Files:**
- Create: `crates/compushady/src/view.rs`
- Modify: `crates/compushady/src/types.rs`: `FormatCaps`.
- Modify: `crates/compushady/src/backend/mod.rs`:
  - `DeviceImpl::format_caps` (required) and `pub fn legacy_caps`;
  - `ResourceImpl::view` (default: the old `mip_view` cases only);
  - `view_of` returns `(&Arc<dyn ResourceImpl>, &ResolvedView)`.
- Modify: `crates/compushady/src/lib.rs`:
  - `mod view;` and `pub use view::ViewDesc;`;
  - `Device` gains `caps`, plus `Device::format_caps`;
  - the caps check in `create_texture_placed`;
  - `Resource::view`, with `mip_view` on top of it;
  - `check_bindable` in `binding_lists` and `Compute::bind`.
- Modify: `crates/compushady/src/rasterizer.rs` and `raytracer.rs` (`fn bind`), and `heap.rs` (`fn add`, `fn set`): call `view::check_bindable`.
- Modify: `crates/compushady/src/command_list.rs`:
  - `touch`, `tracked`, `check_target` and `barrier`/`settle` read the new `view_of`;
  - the test `FakeDevice` implements `format_caps`.
- Modify: every backend:
  - its `DeviceImpl` gets `fn format_caps(&self, f: Format) -> FormatCaps { legacy_caps(f) }`;
  - its view field becomes `Option<(ResolvedView, Arc<dyn ResourceImpl>)>`, and `mip_view` stores `ResolvedView::mip(&t, mip)`.
  
  The files: `d3d12/mod.rs`, `d3d12/resource.rs`, `vulkan/mod.rs`, `vulkan/resource.rs`, `metal/mod.rs`, `metal/resource.rs`, `wgpu/mod.rs`.
- Create: `crates/compushady/tests/views.rs`
- Test: unit tests in `view.rs`; `tests/views.rs`.

**Interfaces:**
- Consumes: Task 1 `Plane`, `Format::{resolve_plane, view_family, planes}`; Task 2 `TextureDesc::mutable_format`, `layout::plane_layout`.
- Produces:

```rust
// types.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FormatCaps { pub sampled: bool, pub filterable: bool, pub storage: bool, pub storage_read_write: bool, pub render: bool, pub blend: bool, pub depth: bool, pub copy: bool }

// view.rs (ViewDesc re-exported from lib.rs)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewDesc { pub mips: Range<u32>, pub slices: Range<u32>, pub format: Option<Format>, pub plane: Plane, pub array: Option<bool> }
pub const ALL: u32 = u32::MAX; // an end of ALL means "to the last mip/slice"
impl ViewDesc { pub fn new() -> Self; pub fn with_mips(self, Range<u32>) -> Self; pub fn with_slices(self, Range<u32>) -> Self;
                pub fn with_format(self, Format) -> Self; pub fn with_plane(self, Plane) -> Self; pub fn with_array(self, bool) -> Self; }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedView {
    pub mips: Range<u32>, pub slices: Range<u32>,
    pub plane: Plane,        // resolved: All for single-plane formats
    pub plane_index: u32,    // D3D12 PlaneSlice
    pub format: Format,      // the view's format (the plane's format for plane views)
    pub array: bool,
    pub whole: bool,         // covers every subresource of the texture
}
impl ResolvedView { pub fn mip(desc: &TextureDesc, mip: u32) -> ResolvedView; }
pub(crate) fn resolve_view(desc: &TextureDesc, v: &ViewDesc) -> Result<ResolvedView>;
pub(crate) fn view_info(parent: &ResourceInfo, v: &ResolvedView, align: u32) -> ResourceInfo; // the view's info: size of its first mip, its mips/slices, its format
pub(crate) fn check_bindable(class: BindingClass, r: &Resource) -> Result<()>;

// backend/mod.rs
trait DeviceImpl { fn format_caps(&self, format: Format) -> FormatCaps; }
pub fn legacy_caps(format: Format) -> FormatCaps;
trait ResourceImpl {
    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &ResolvedView) -> Result<Arc<dyn ResourceImpl>>; // default: mip_view for the old shapes, else Unsupported
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &ResolvedView)>;
}

// lib.rs
impl Device { pub fn format_caps(&self, format: Format) -> FormatCaps; }
impl Resource { pub fn view(&self, desc: &ViewDesc) -> Result<Texture>; pub fn mip_view(&self, mip: u32) -> Result<Texture>; }
```

- [ ] **Step 1: Write `view.rs` with failing unit tests**

```rust
//! Texture views: any mip range, slice range, family format and plane
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §4).

use std::ops::Range;

use crate::backend::ResourceInfo;
use crate::{BindingClass, Error, Format, Plane, PlaneInfo, Resource, Result, TextureDesc, TextureDimension};

/// An end of `ALL` in `ViewDesc::mips` or `slices` means "to the last one".
pub const ALL: u32 = u32::MAX;

/// What a view shows. `ViewDesc::new()` is the whole texture in its own format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewDesc {
    /// Default `0..ALL`: every mip.
    pub mips: Range<u32>,
    /// Default `0..ALL`: every slice.
    pub slices: Range<u32>,
    /// `None`: the texture's format, or the plane's format for a plane view. Another format of
    /// the texture's view family needs `TextureDesc::mutable_format`.
    pub format: Option<Format>,
    /// One plane of a multi-plane format (depth-stencil, NV12).
    pub plane: Plane,
    /// `None`: an array view when it shows more than one slice. `Some(true)` forces a 2D array
    /// view of one slice (to bind a `Texture2DArray`).
    pub array: Option<bool>,
}

impl Default for ViewDesc {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewDesc {
    pub fn new() -> Self {
        Self { mips: 0..ALL, slices: 0..ALL, format: None, plane: Plane::All, array: None }
    }
    pub fn with_mips(mut self, mips: Range<u32>) -> Self {
        self.mips = mips;
        self
    }
    pub fn with_slices(mut self, slices: Range<u32>) -> Self {
        self.slices = slices;
        self
    }
    pub fn with_format(mut self, format: Format) -> Self {
        self.format = Some(format);
        self
    }
    pub fn with_plane(mut self, plane: Plane) -> Self {
        self.plane = plane;
        self
    }
    pub fn with_array(mut self, array: bool) -> Self {
        self.array = Some(array);
        self
    }
}

/// A validated view: what backends build their view objects from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedView {
    pub mips: Range<u32>,
    pub slices: Range<u32>,
    /// `Plane::All` for single-plane formats (and `Plane::Depth` of `D32_FLOAT`).
    pub plane: Plane,
    /// D3D12's `PlaneSlice`; 0 for single-plane formats.
    pub plane_index: u32,
    /// The view's format: the plane's format for plane views.
    pub format: Format,
    pub array: bool,
    /// The view covers every subresource of its texture (the tracker uses `Sub::Whole`).
    pub whole: bool,
}

impl ResolvedView {
    /// What `mip_view(mip)` shows: one mip, every slice, the texture's format.
    pub fn mip(desc: &TextureDesc, mip: u32) -> ResolvedView {
        ResolvedView {
            mips: mip..mip + 1,
            slices: 0..desc.slices.max(1),
            plane: Plane::All,
            plane_index: 0,
            format: desc.format,
            array: desc.slices > 1,
            whole: desc.mips.max(1) == 1,
        }
    }
}

fn range(r: &Range<u32>, count: u32, what: &str) -> Result<Range<u32>> {
    let end = if r.end == ALL { count } else { r.end };
    if r.start >= end || end > count {
        return Err(Error::Value(format!("invalid {what} range {}..{} (the texture has {count})", r.start, end)));
    }
    Ok(r.start..end)
}

pub(crate) fn resolve_view(desc: &TextureDesc, v: &ViewDesc) -> Result<ResolvedView> {
    let mips = range(&v.mips, desc.mips.max(1), "mip")?;
    let slices = range(&v.slices, desc.slices.max(1), "slice")?;
    // `Plane::All` of a depth-stencil texture is the depth target view (both planes); it
    // cannot be sampled (`check_bindable`).
    let (plane_index, info) = if v.plane == Plane::All && desc.format.has_stencil() {
        (0, PlaneInfo { plane: Plane::All, format: desc.format, subsampling: (1, 1) })
    } else {
        desc.format.resolve_plane(v.plane)?
    };
    let name = desc.format.name().unwrap_or("?");
    let format = match v.format {
        None => info.format,
        Some(f) if f == info.format => f,
        Some(f) => {
            if !desc.format.planes().is_empty() {
                return Err(Error::Value(format!("views of {name} read as their plane's format ({:?}); they cannot change it", info.format)));
            }
            if f.view_family() != desc.format.view_family() {
                return Err(Error::Value(format!("{f:?} is not in the view family of {name}")));
            }
            if !desc.mutable_format {
                return Err(Error::Value(format!("viewing {name} as {f:?} needs a texture created with mutable_format")));
            }
            f
        }
    };
    let array = match v.array {
        None => slices.len() > 1,
        Some(true) if desc.dimension == TextureDimension::D3 => return Err(Error::Value("3D textures have no array views".into())),
        Some(false) if slices.len() > 1 => return Err(Error::Value("a view of several slices is an array view".into())),
        Some(a) => a,
    };
    let whole = mips.len() as u32 == desc.mips.max(1) && slices.len() as u32 == desc.slices.max(1) && info.plane == Plane::All;
    Ok(ResolvedView { mips, slices, plane: info.plane, plane_index, format, array, whole })
}

/// The `ResourceInfo` of a view: the size of its first mip (and plane), its mip and slice
/// counts and its format. `size` and `row_pitch` describe that mip.
pub(crate) fn view_info(parent: &ResourceInfo, v: &ResolvedView, align: u32) -> ResourceInfo {
    let t = parent.texture.expect("views are views of textures");
    let [w, h, d] = t.mip_extent(v.mips.start);
    let (sx, sy) = t.format.resolve_plane(v.plane).map_or((1, 1), |(_, p)| p.subsampling);
    let l = crate::layout::plane_layout(&t, v.mips.start, v.plane, align).ok();
    ResourceInfo {
        texture: Some(TextureDesc {
            width: w.div_ceil(sx),
            height: h.div_ceil(sy),
            depth: d,
            slices: v.slices.len() as u32,
            mips: v.mips.len() as u32,
            format: v.format,
            mutable_format: false,
            ..t
        }),
        buffer: None,
        size: l.map_or(0, |l| l.size),
        heap_size: 0,
        row_pitch: l.map_or(0, |l| l.row_pitch),
        heap_type: parent.heap_type,
    }
}

/// The use rules of spec §4.1 that do not depend on a pipeline: sampling a multi-plane texture
/// needs a plane view; storage needs one mip and a format with `storage`. Render-target rules
/// are in `CommandList::check_target`.
pub(crate) fn check_bindable(class: BindingClass, r: &Resource) -> Result<()> {
    let Some(t) = r.info().texture else { return Ok(()) };
    let (parent, view) = match r.backend_impl().view_of() {
        Some((p, v)) => (p.info().texture.expect("views are views of textures"), Some(v)),
        None => (t, None),
    };
    let name = parent.format.name().unwrap_or("?");
    match class {
        BindingClass::Srv | BindingClass::Uav if parent.format.planes().len() > 1 && view.is_none_or(|v| v.plane == Plane::All) => {
            Err(Error::Value(format!("a {name} texture binds one plane at a time: bind view(ViewDesc::new().with_plane(..))")))
        }
        BindingClass::Uav => {
            if let Some(v) = view {
                if v.mips.len() != 1 {
                    return Err(Error::Value(format!("a storage view shows exactly one mip ({} given)", v.mips.len())));
                }
            }
            let format = view.map_or(parent.format, |v| v.format);
            if !r.device.format_caps(format).storage {
                return Err(Error::Value(format!("{format:?} cannot be bound as storage on this device (format_caps)")));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba() -> TextureDesc {
        TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(4).with_slices(4)
    }

    #[test]
    fn defaults_cover_everything() {
        let v = resolve_view(&rgba(), &ViewDesc::new()).unwrap();
        assert_eq!((v.mips, v.slices, v.plane, v.format, v.array, v.whole), (0..4, 0..4, Plane::All, Format::R8G8B8A8_UNORM, true, true));
        let one = resolve_view(&TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM), &ViewDesc::new()).unwrap();
        assert!(!one.array && one.whole);
    }

    #[test]
    fn ranges() {
        let v = resolve_view(&rgba(), &ViewDesc::new().with_mips(1..3).with_slices(2..3)).unwrap();
        assert_eq!((v.mips, v.slices, v.array, v.whole), (1..3, 2..3, false, false));
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_slices(2..3).with_array(true)).unwrap().array);
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_mips(3..5)).is_err());
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_mips(2..2)).is_err());
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_slices(0..2).with_array(false)).is_err());
        assert!(resolve_view(&TextureDesc::d3(4, 4, 4, Format::R8G8B8A8_UNORM), &ViewDesc::new().with_array(true)).is_err());
        assert_eq!(ResolvedView::mip(&rgba(), 2), resolve_view(&rgba(), &ViewDesc::new().with_mips(2..3)).unwrap());
    }

    #[test]
    fn formats() {
        let srgb = ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB);
        assert!(resolve_view(&rgba(), &srgb).is_err(), "needs mutable_format");
        assert_eq!(resolve_view(&rgba().with_mutable_format(true), &srgb).unwrap().format, Format::R8G8B8A8_UNORM_SRGB);
        assert!(resolve_view(&rgba().with_mutable_format(true), &ViewDesc::new().with_format(Format::R32_FLOAT)).is_err(), "outside the family");
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_format(Format::R8G8B8A8_UNORM)).is_ok(), "its own format needs nothing");
        let bc = TextureDesc::d2(8, 8, Format::BC7_UNORM).with_mutable_format(true);
        assert!(resolve_view(&bc, &ViewDesc::new().with_format(Format::BC7_UNORM_SRGB)).is_ok());
    }

    #[test]
    fn planes() {
        let ds = TextureDesc::d2(8, 8, Format::D24_UNORM_S8_UINT).with_slices(2);
        let s = resolve_view(&ds, &ViewDesc::new().with_plane(Plane::Stencil)).unwrap();
        assert_eq!((s.plane, s.plane_index, s.format, s.whole), (Plane::Stencil, 1, Format::R8_UINT, false));
        assert!(resolve_view(&ds, &ViewDesc::new().with_plane(Plane::Depth).with_format(Format::R32_UINT)).is_err());
        // the depth target view of a depth-stencil texture: both planes
        let all = resolve_view(&ds, &ViewDesc::new().with_slices(1..2)).unwrap();
        assert_eq!((all.plane, all.format, all.whole), (Plane::All, Format::D24_UNORM_S8_UINT, false));
        assert!(resolve_view(&ds, &ViewDesc::new()).unwrap().whole);
        assert!(resolve_view(&TextureDesc::d2(8, 8, Format::NV12), &ViewDesc::new()).is_err());
        let nv = TextureDesc::d2(8, 8, Format::NV12);
        assert_eq!(resolve_view(&nv, &ViewDesc::new().with_plane(Plane::Uv)).unwrap().format, Format::R8G8_UNORM);
        let d32 = resolve_view(&TextureDesc::d2(8, 8, Format::D32_FLOAT), &ViewDesc::new().with_plane(Plane::Depth)).unwrap();
        assert_eq!((d32.plane, d32.whole), (Plane::All, true));
        let info = ResourceInfo { texture: Some(nv), buffer: None, size: 0, heap_size: 0, row_pitch: 0, heap_type: crate::HeapType::Default };
        let uv = view_info(&info, &resolve_view(&nv, &ViewDesc::new().with_plane(Plane::Uv)).unwrap(), 1);
        assert_eq!((uv.width(), uv.height(), uv.row_pitch, uv.texture.unwrap().format), (4, 4, 8, Format::R8G8_UNORM));
    }
}
```

Add `mod view;` and `pub use view::ViewDesc;` to `lib.rs`. Make `ResolvedView` reachable from the backends: they are inside the crate, so `crate::view::ResolvedView` works.

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib view::`
Expected: compile errors until Step 2 adds `view_of` to the trait. `check_bindable` uses it; `Device::format_caps` comes in Step 3.

- [ ] **Step 2: Caps and views in `backend/mod.rs` and `types.rs`**

In `types.rs`, next to `Capabilities`:

```rust
/// What a device can do with a format (spec §5). An unknown format has every field false.
/// For planar formats the fields describe the plane views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FormatCaps {
    /// SRV binding and `Load`.
    pub sampled: bool,
    /// Linear filtering.
    pub filterable: bool,
    /// UAV writes.
    pub storage: bool,
    /// UAV typed loads.
    pub storage_read_write: bool,
    /// Colour target.
    pub render: bool,
    pub blend: bool,
    /// Depth target.
    pub depth: bool,
    pub copy: bool,
}
```

In `backend/mod.rs`, add `fn format_caps(&self, format: Format) -> FormatCaps;` to `DeviceImpl`, with no default. Then add:

```rust
/// Caps for the formats of earlier releases, as every backend handled them before step 3:
/// a backend that does not query the device yet returns this. New formats get nothing.
pub fn legacy_caps(format: Format) -> FormatCaps {
    if !crate::layout::is_legacy(format) || matches!(format, Format::R9G9B9E5_SHAREDEXP | Format::R11G11B10_FLOAT) {
        return FormatCaps::default();
    }
    let int = format.name().is_some_and(|n| n.ends_with("_UINT") || n.ends_with("_SINT"));
    let depth = format.is_depth();
    FormatCaps { sampled: true, filterable: !int, storage: !depth, storage_read_write: !depth, render: !depth, blend: !depth && !int, depth, copy: true }
}
```

In `ResourceImpl`, replace the `view_of` signature and add `view` after `mip_view`:

```rust
    /// A view (`this` is this resource, to keep it alive) to bind as an SRV, UAV or render
    /// target. The default serves the shapes `mip_view` always served (one mip, every slice,
    /// the texture's format); a backend that builds every view overrides it.
    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let t = self.info().texture.ok_or_else(|| crate::Error::Value("views are views of textures".into()))?;
        if v.mips.len() == 1 && v.slices == (0..t.slices.max(1)) && v.plane == Plane::All && v.format == t.format && v.array == (t.slices > 1) {
            return self.mip_view(this, v.mips.start);
        }
        Err(crate::Error::Unsupported(format!("this view ({v:?}) on this backend")))
    }
    /// `(parent, view)` for a view; `None` for a whole resource.
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        None
    }
```

- [ ] **Step 3: The core `Device`, creation check and `Resource::view` (lib.rs)**

```rust
pub struct Device {
    inner: Arc<dyn DeviceImpl>,
    state: Arc<Mutex<DeviceState>>,
    waits: Arc<fence::WaitStats>,
    /// `format_caps` answers, asked of the backend once per format.
    caps: Arc<Mutex<std::collections::HashMap<Format, FormatCaps>>>,
}
```

`wrap()` sets `caps: Arc::default()`. Add:

```rust
    /// What this device can do with `format` (spec §5): all false for unknown formats.
    pub fn format_caps(&self, format: Format) -> FormatCaps {
        if format.name().is_none() {
            return FormatCaps::default();
        }
        *self.caps.lock().unwrap().entry(format).or_insert_with(|| self.inner.format_caps(format))
    }
```

In `create_texture_placed`, after `layout::check_texture(&desc)?;`:

```rust
        if self.format_caps(desc.format) == FormatCaps::default() {
            return Err(Error::Unsupported(format!("format {} is not supported by this device", desc.format.name().unwrap_or("?"))));
        }
```

Replace `Resource::mip_view` and add `view`:

```rust
    /// A view of this texture (spec §4): a range of mips and slices, a format of its view
    /// family (with `mutable_format`), one plane. Views bind as SRV, UAV or render target;
    /// they cannot be copied, and a view of a view is an error.
    pub fn view(&self, desc: &ViewDesc) -> Result<Texture> {
        let t = self.info().texture.ok_or_else(|| Error::Value("views are views of textures".into()))?;
        if self.inner.is_view() {
            return Err(Error::Value("a view of a view: take views from the texture".into()));
        }
        let v = view::resolve_view(&t, desc)?;
        // A view is tracked through its texture (`view_of`): no guard of its own.
        Ok(Resource { inner: self.inner.view(&self.inner, &v)?, _heap: self._heap.clone(), device: self.device.clone(), _tracked: None })
    }

    /// A view of mip level `mip` (every slice): `view(&ViewDesc::new().with_mips(mip..mip + 1))`.
    pub fn mip_view(&self, mip: u32) -> Result<Texture> {
        if self.info().texture.is_some() && mip >= self.mips() {
            return Err(Error::Value(format!("invalid mip level {mip} (the texture has {})", self.mips())));
        }
        self.view(&ViewDesc::new().with_mips(mip..mip + 1))
    }
```

Change the `check_copy` message to "views cannot be copied: copy the texture with src_mip/src_slice/src_plane".

**Binding checks:**
- At the end of `binding_lists`, on both return paths, run `for r in &lists.srv { view::check_bindable(BindingClass::Srv, r)? }` and the same for `uav` with `BindingClass::Uav`. Put the lists in a local first.
- In `Compute::bind` (lib.rs), `Rasterizer::bind` (rasterizer.rs), `RayTracer::bind` (raytracer.rs), and `DescriptorHeap::add` and `set` (heap.rs), call `view::check_bindable(class, r)?;` before anything else. All four take a `class: BindingClass` and an `r: &Resource`.

- [ ] **Step 4: Backends and the core consumers of `view_of`**

In each backend, the resource struct's view field changes type:
- D3D12: `mip: Option<(u32, Arc<dyn ResourceImpl>)>`.
- Vulkan, Metal, wgpu: `view_of: Option<(u32, Arc<dyn ResourceImpl>)>`.

It becomes `Option<(ResolvedView, Arc<dyn ResourceImpl>)>`. Then:
- `mip_view` stores `Some((ResolvedView::mip(&t, mip), this.clone()))`, where `t` is the texture desc it already reads.
- `view_of` returns `self.<field>.as_ref().map(|(v, texture)| (texture, v))`.
- Internal reads of the mip become `v.mips.start`. In Vulkan, for example, `self.view_of.as_ref().map_or(0, |(mip, _)| *mip)` becomes `self.view_of.as_ref().map_or(0, |(v, _)| v.mips.start)`. Find them with `grep -n "view_of\|\.mip\b" crates/compushady/src/backend -r`.
- Add `fn format_caps(&self, format: Format) -> FormatCaps { crate::backend::legacy_caps(format) }` to each backend's `DeviceImpl`, and to the `FakeDevice` in `command_list.rs`'s tests.

In `command_list.rs`, the consumers that read the parent only (`barrier`, `settle`, `tracked_key` in lib.rs, the `can_be_target` lookups in `check_target` and `rasterizer.rs`) keep `|(parent, _)|` and compile unchanged. `touch` and `tracked` read the mip: replace `Sub::Mip(mip)` with `Sub::Mip(v.mips.start)`. This is correct for every view the default `view` builds (one mip, all slices). Task 5 turns it into per-subresource uses.

- [ ] **Step 5: Quick loop: the unit tests and one suite**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib
COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked"
```

Expected: `view::` has 4 passed; everything else is unchanged. If an existing test now fails with "cannot be bound as storage", its format really has no storage support. Report it rather than loosening `legacy_caps`.

- [ ] **Step 6: Write `tests/views.rs` (spec §8.5, the parts that need no pass)**

```rust
//! Texture views (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §4, §8.5, §8.6, §8.9).
#![allow(dead_code)] // the helpers serve tests that later tasks append
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

macro_rules! supported {
    ($device:expr, $e:expr) => {
        match $e {
            Ok(v) => v,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {:?}: {m}", $device.backend());
                clean(&$device);
                continue;
            }
            Err(e) => panic!("{:?}: {e}", $device.backend()),
        }
    };
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Fill mip `mip` of slice `slice` with `v` (RGBA8).
fn fill(device: &Device, t: &Texture, mip: u32, slice: u32, v: [u8; 4]) {
    let [w, h, _] = t.info().texture.unwrap().mip_extent(mip);
    let up = device.create_buffer(BufferDesc { size: t.mip_size(mip), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    let data: Vec<u8> = (0..w * h).flat_map(|_| v).collect();
    up.upload2d(&data, t.mip_row_pitch(mip), w, h, 4).unwrap();
    up.copy_to(t, &CopyRegion { dst_mip: mip, dst_slice: slice, ..Default::default() }).unwrap();
}

/// Texel (0, 0) of mip `mip`, slice `slice` (RGBA8).
fn texel(device: &Device, t: &Texture, mip: u32, slice: u32) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: t.mip_size(mip), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_mip: mip, src_slice: slice, ..Default::default() }).unwrap();
    rb.readback(4, 0).unwrap().try_into().unwrap()
}

fn floats(device: &Device, b: &Buffer, n: usize) -> Vec<f32> {
    let rb = device.create_buffer(BufferDesc { size: b.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

const RGBA: Format = Format::R8G8B8A8_UNORM;

#[test]
fn view_errors() {
    for device in devices() {
        let t = device.create_texture(TextureDesc::d2(8, 8, RGBA).with_mips(2).with_slices(4)).unwrap();
        assert!(value(t.view(&ViewDesc::new().with_format(Format::R32_FLOAT))), "outside the family");
        assert!(value(t.view(&ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB))), "without mutable_format");
        assert!(value(t.view(&ViewDesc::new().with_mips(1..3))), "past the last mip");
        assert!(value(t.view(&ViewDesc::new().with_plane(Plane::Stencil))), "no such plane");
        let v = supported!(device, t.mip_view(1));
        assert!(value(v.view(&ViewDesc::new())), "a view of a view");
        assert!(value(v.copy_to(&t, &CopyRegion::default())), "views cannot be copied");
        clean(&device);
    }
}

/// `out[0] = t.SampleLevel(s, (0.5, 0.5), push.lod)`.
const SAMPLE_LEVEL: &str = r#"
struct Push { float lod; float3 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, float2(0.5, 0.5), push.lod);
}
"#;

#[test]
fn mip_range_view() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(8, 8, RGBA).with_mips(4)).unwrap();
        for mip in 0..4 {
            fill(&device, &t, mip, 0, [40 * mip as u8, 0, 0, 255]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_mips(1..3)));
        assert_eq!((v.info().width(), v.mips()), (4, 2), "{b:?}");
        let s = device.create_sampler(SamplerDesc::default()).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(SAMPLE_LEVEL, "main", "cs_6_0"), ComputeDesc { srv: &[&v], uav: &[&out], samplers: &[&s], push_size: 16, ..Default::default() }).unwrap();
        for (lod, expected) in [(0.0f32, 40u8), (1.0, 80)] {
            c.dispatch(1, 1, 1, &[lod.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat()).unwrap();
            let r = (floats(&device, &out, 1)[0] * 255.0).round() as u8;
            assert_eq!(r, expected, "{b:?}: view LOD {lod}");
        }
        clean(&device);
    }
}

/// `out[0] = t.Load(int4(0, 0, 0, 0))` from a one-slice array view.
const ARRAY_LOAD: &str = r#"
Texture2DArray<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int4(0, 0, 0, 0));
}
"#;

#[test]
fn single_slice_array_view() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        for slice in 0..4 {
            fill(&device, &t, 0, slice, [10 * slice as u8 + 5, 0, 0, 255]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_slices(2..3).with_array(true)));
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(ARRAY_LOAD, "main", "cs_6_0"), ComputeDesc { srv: &[&v], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!((floats(&device, &out, 1)[0] * 255.0).round() as u8, 25, "{b:?}");
        clean(&device);
    }
}

/// A storage view of one slice: the compute shader writes slice 1 only.
const WRITE_SLICE: &str = r#"
RWTexture2D<float4> t : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    t[uint2(0, 0)] = float4(1, 0, 0, 1);
}
"#;

#[test]
fn storage_view_of_one_slice() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(3)).unwrap();
        for slice in 0..3 {
            fill(&device, &t, 0, slice, [0, 0, 0, 255]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_slices(1..2)));
        device.create_compute(&shaders::hlsl(WRITE_SLICE, "main", "cs_6_0"), ComputeDesc { uav: &[&v], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(texel(&device, &t, 0, 0), [0, 0, 0, 255], "{b:?}");
        assert_eq!(texel(&device, &t, 0, 1), [255, 0, 0, 255], "{b:?}");
        assert_eq!(texel(&device, &t, 0, 2), [0, 0, 0, 255], "{b:?}");
        // a storage view shows one mip
        let m = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(2)).unwrap();
        let two = supported!(device, m.view(&ViewDesc::new()));
        assert!(value(device.create_compute(&shaders::hlsl(WRITE_SLICE, "main", "cs_6_0"), ComputeDesc { uav: &[&two], ..Default::default() })), "{b:?}");
        clean(&device);
    }
}
```

`storage_view_of_one_slice` binds a `Texture2D` UAV to a single-slice view of an array. With `array: None`, that view is non-array, so the shader's `RWTexture2D` matches.

- [ ] **Step 7: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: the 4 `views` tests pass on every backend, with `skipped:` lines for `mip_range_view`, `single_slice_array_view` and `storage_view_of_one_slice` until each backend's views task. `view_errors` runs everywhere, because `mip_view(1)` keeps working through the default `view`. Everything else matches the baseline.

- [ ] **Step 8: Commit**

```bash
git add -- crates/compushady/src/view.rs crates/compushady/tests/views.rs
git commit -m "Add texture views and per-device format caps" -- crates/compushady/src/view.rs crates/compushady/src/types.rs crates/compushady/src/lib.rs crates/compushady/src/rasterizer.rs crates/compushady/src/raytracer.rs crates/compushady/src/heap.rs crates/compushady/src/command_list.rs crates/compushady/src/backend crates/compushady/tests/views.rs
```

---

### Task 5: Barriers per subresource (passes and copies), view targets and the stencil load (core)

**Files:**
- Modify: `crates/compushady/src/tracker.rs`:
  - rename `Sub::Mip` to `Sub::Sub`, `Entry::Mips` to `Entry::Subs`, `LEntry::Mips` to `LEntry::Subs`, `Use::mips` to `Use::subs` and `mips_of` to `subs_of`;
  - add `subresource`, `split` and `view_subs`;
  - add new unit tests.
- Modify: `crates/compushady/src/command_list.rs`:
  - `touch` records one use per subresource;
  - `tracked` returns every subresource;
  - `check_target` applies the view rules;
  - `begin_render` passes the stencil load;
  - `copy` tracks the subresource each side touches (ruling R1).
- Modify: `crates/compushady/src/render_pass.rs`:
  - `DepthTarget::stencil` and `DepthTarget::new`;
  - `OpenPass` carries the stencil load;
  - `overlaps` matches `Sub::Sub`;
  - `Use { .. mips: 1 }` becomes `subs: 1`.
- Modify: `crates/compushady/src/backend/mod.rs`: `DepthTargetImpl::stencil: Load<u8>`.
- Modify: `crates/compushady/src/backend/d3d12/command_list.rs`:
  - `Decaying` keeps one state per subresource;
  - `transitions` takes a subresource index.
- Modify: `crates/compushady/src/backend/vulkan/command_list.rs`: `vk_barrier` narrows to the subresource's mip and layer, always with the image's full aspect (Global Constraints).
- Modify: every `DepthTarget { .. }` literal (`grep -rn "DepthTarget {" crates`, about 12), including `crates/compushady/tests/samplers.rs`: add `stencil: Load::DontCare`.
- Modify: `crates/compushady/tests/views.rs`: slice targets, the barrier counts (passes on slices, a copy into another mip), depth-stencil.
- Test: unit tests in `tracker.rs`; `tests/views.rs`.

**Interfaces:**
- Consumes: Task 4 `ResolvedView`, `view_of`; Task 2 `ResourceInfo::{planes, subresources}`.
- Produces:

```rust
// tracker.rs
pub enum Sub { Whole, Sub(u32) }              // index = mip + slice·mips + plane·mips·slices
pub struct Use { pub key: ResourceKey, pub sub: Sub, pub subs: u32, pub state: State } // subs: the resource's subresource count
pub(crate) fn subresource(mip: u32, slice: u32, plane: u32, mips: u32, slices: u32) -> u32;
pub(crate) fn split(index: u32, mips: u32, slices: u32) -> (u32, u32, u32); // (mip, slice, plane)
pub(crate) fn view_subs(v: &ResolvedView, texture: &ResourceInfo) -> Vec<Sub>; // [Whole] for a whole view
// command_list.rs
fn copy_sub(r: &Arc<dyn ResourceImpl>, mip: u32, slice: u32, plane: Plane) -> Result<Sub>; // Whole for buffers and one-subresource textures

// render_pass.rs
pub struct DepthTarget<'a> { pub view: &'a Texture, pub load: Load<f32>, pub store: bool, pub stencil: Load<u8> }
impl<'a> DepthTarget<'a> { pub fn new(view: &'a Texture, load: Load<f32>, store: bool) -> Self; } // stencil DontCare
// backend/mod.rs
pub struct DepthTargetImpl<'a> { pub view: &'a Arc<dyn ResourceImpl>, pub load: Load<f32>, pub store: bool, pub stencil: Load<u8> }
```

Backends decode `Sub::Sub(i)` with `split(i, info.mips(), info.slices())` on the texture's info. `Sub::Whole` still means every subresource.

- [ ] **Step 1: Rename in `tracker.rs` and write the new failing tests**

Make the renames listed under Files throughout the file, its tests included (`grep -n "Mip\|mips" crates/compushady/src/tracker.rs`). The per-mip logic is per index and needs no other change: `pending` keeps `(key, index)`. Rename the doc comments too ("mip" becomes "subresource" where it means the index). Then add:

```rust
/// D3D12's subresource index (`D3D12CalcSubresource`): what `Sub::Sub` holds.
pub(crate) fn subresource(mip: u32, slice: u32, plane: u32, mips: u32, slices: u32) -> u32 {
    mip + slice * mips + plane * mips * slices
}

/// `(mip, slice, plane)` of a subresource index.
pub(crate) fn split(index: u32, mips: u32, slices: u32) -> (u32, u32, u32) {
    let (mips, slices) = (mips.max(1), slices.max(1));
    (index % mips, (index / mips) % slices, index / (mips * slices))
}

/// The subresources a view shows, in its texture (`texture`: the texture's info): `[Whole]`
/// when it shows them all. `Plane::All` of a depth-stencil texture shows both planes.
pub(crate) fn view_subs(v: &crate::view::ResolvedView, texture: &crate::backend::ResourceInfo) -> Vec<Sub> {
    if v.whole {
        return vec![Sub::Whole];
    }
    let (mips, slices) = (texture.mips(), texture.slices());
    let planes = if v.plane == crate::Plane::All { 0..texture.planes() } else { v.plane_index..v.plane_index + 1 };
    planes
        .flat_map(|p| v.slices.clone().flat_map(move |s| v.mips.clone().map(move |m| Sub::Sub(subresource(m, s, p, mips, slices)))))
        .collect()
}
```

New unit tests, in the `tests` module. They follow the five per-mip rules, but use slices and planes (spec §8.9):

```rust
    /// 2 mips × 3 slices × 2 planes.
    const SUBS: u32 = 12;

    fn at(mip: u32, slice: u32, plane: u32) -> u32 {
        subresource(mip, slice, plane, 2, 3)
    }

    fn sub(i: u32, access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Sub(i), subs: SUBS, state: st(access, stages) }
    }

    fn whole12(access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Whole, subs: SUBS, state: st(access, stages) }
    }

    #[test]
    fn subresource_index_is_d3d12s() {
        assert_eq!(subresource(1, 2, 1, 2, 3), 11);
        assert_eq!(split(11, 2, 3), (1, 2, 1));
        for i in 0..SUBS {
            let (m, s, p) = split(i, 2, 3);
            assert_eq!(subresource(m, s, p, 2, 3), i);
        }
    }

    #[test]
    fn writes_to_different_slices_need_no_barrier() {
        let mut t = ListTracker::new();
        assert!(t.record(&[sub(at(0, 1, 0), Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
        assert!(t.record(&[sub(at(0, 2, 0), Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
        let again = t.record(&[sub(at(0, 1, 0), Access::Storage, Stages::COMPUTE)]).barriers;
        assert_eq!(again.len(), 1);
        assert!(again[0].hazard() && again[0].sub == Sub::Sub(at(0, 1, 0)));
    }

    #[test]
    fn a_plane_first_use_keeps_the_device_state_of_the_other_plane() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[sub(at(0, 0, 1), Access::Storage, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[sub(at(0, 0, 0), Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&b, false);
        let mut c = ListTracker::new();
        c.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&c);
        assert!(
            r.barriers.iter().any(|b| b.sub == Sub::Sub(at(0, 0, 1)) && b.hazard() && b.before.access == Access::Storage),
            "plane 1 still holds list A's write"
        );
    }

    #[test]
    fn whole_after_a_slice_use_defers_the_untouched_subresources_to_fixups() {
        let mut t = ListTracker::new();
        assert!(t.record(&[sub(at(1, 2, 0), Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
        let r = t.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(r.barriers.len(), 1);
        assert_eq!(r.barriers[0].sub, Sub::Sub(at(1, 2, 0)));
        let subs: Vec<Sub> = DeviceState::new().fixups(&t).barriers.iter().map(|b| b.sub).collect();
        assert!(subs.contains(&Sub::Sub(at(0, 0, 0))) && subs.contains(&Sub::Sub(at(1, 2, 1))));
    }

    #[test]
    fn a_slice_use_splits_and_a_whole_use_merges() {
        let mut t = ListTracker::new();
        t.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        let b = t.record(&[sub(at(0, 2, 1), Access::Storage, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].sub, Sub::Sub(at(0, 2, 1)));
        let b = t.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1, "only that subresource changed");
        assert_eq!(b[0].sub, Sub::Sub(at(0, 2, 1)));
        let w = t.record(&[whole12(Access::ShaderRead, Stages::GRAPHICS)]).barriers;
        assert_eq!(w.len(), SUBS as usize);
        assert!(t.record(&[whole12(Access::ShaderRead, Stages::GRAPHICS)]).barriers.is_empty());
    }

    #[test]
    fn barrier_on_a_split_key_dirties_its_unused_slices_on_the_device() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[sub(at(0, 1, 0), Access::ShaderRead, Stages::COMPUTE)]);
        b.barrier_on(&[1]);
        assert!(b.pending.contains(&(1, at(0, 0, 0))) && b.pending.contains(&(1, at(1, 2, 1))));
        assert!(!b.pending.contains(&(1, at(0, 1, 0))));
        dev.commit(&b, false);
        let mut c = ListTracker::new();
        c.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&c);
        assert_eq!(r.barriers.len(), SUBS as usize);
        assert!(r.barriers.iter().all(|x| x.hazard()));
    }
```

Rename `hazard_by_mip` to `hazard_by_sub`. Its sort key arm becomes `Sub::Sub(i) => i + 1`.

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib tracker::`
Expected: compile errors in `command_list.rs`, `render_pass.rs` and the backends (`Sub::Mip`, `mips:`). The next steps fix them.

- [ ] **Step 2: Views in `command_list.rs` and `render_pass.rs`**

Replace `touch`:

```rust
    /// Add the uses of `r` to `uses`: a view adds one per subresource it shows, under its
    /// texture's key (`Sub::Whole` when it shows them all).
    fn touch(&mut self, uses: &mut Vec<Use>, r: &Arc<dyn ResourceImpl>, access: Access, stages: Stages) {
        let (target, subs) = match r.view_of() {
            Some((parent, v)) => {
                // The view itself is what the backend binds: keep it too.
                self.keep.push(keep(r.clone()));
                (parent.clone(), view_subs(v, parent.info()))
            }
            None => (r.clone(), vec![Sub::Whole]),
        };
        let key = resource_key(&target);
        let count = target.info().subresources();
        for sub in subs {
            if let Some(u) = uses.iter_mut().find(|u| u.key == key && u.sub == sub) {
                // One resource in two places of one operation: the writing access wins, and reads
                // keep every kind (each must see the resource).
                if access.writes() && !u.state.access.writes() {
                    u.state.access = access;
                } else if !access.writes() && !u.state.access.writes() {
                    u.state.access = u.state.access.merge_reads(access);
                }
                u.state.stages = u.state.stages.union(stages);
            } else {
                uses.push(Use { key, sub, subs: count, state: State::new(access, stages) });
            }
        }
    }
```

Keep the existing merge body as it is if it differs from this copy. Only the loop around it and `subs: count` are new.

`tracked` returns every subresource:

```rust
    /// The tracker key and subresources of a texture or view.
    fn tracked(r: &Arc<dyn ResourceImpl>) -> (ResourceKey, Vec<Sub>) {
        match r.view_of() {
            Some((parent, v)) => (resource_key(parent), view_subs(v, parent.info())),
            None => (resource_key(r), vec![Sub::Whole]),
        }
    }
```

In `begin_render`, `views` becomes `Vec<(ResourceKey, Vec<Sub>)>`. The twice-a-target test becomes `views[..i].iter().any(|b| a.0 == b.0 && a.1.iter().any(|x| b.1.iter().any(|y| overlaps(*x, *y))))`.

Replace `check_target`:

```rust
    /// Rule 2: a target is a 2D texture (no array), or a view of one mip and one slice of a 2D
    /// texture, of the pass's size, with a depth format exactly when it is the depth target. A
    /// depth target view is `Plane::All` (spec §4.1).
    fn check_target(&self, t: &Texture, depth: bool, size: &mut Option<(u32, u32)>) -> Result<Format> {
        self.check_device(&t.device)?;
        let (texture, view) = match t.backend_impl().view_of() {
            Some((parent, v)) => (parent, Some(v)),
            None => (t.backend_impl(), None),
        };
        let tex = texture.info().texture.ok_or_else(|| Error::Value("render pass targets must be textures".into()))?;
        if tex.dimension != TextureDimension::D2 {
            return Err(Error::Value("render pass targets must be 2D textures or views of them".into()));
        }
        match view {
            None if tex.slices > 1 => return Err(Error::Value("an array texture is a render pass target through a view of one slice (ViewDesc::with_slices)".into())),
            Some(v) if v.mips.len() != 1 || v.slices.len() != 1 => {
                return Err(Error::Value(format!("a render pass target view shows one mip and one slice ({} mips, {} slices given)", v.mips.len(), v.slices.len())));
            }
            Some(v) if v.plane != Plane::All => return Err(Error::Value("a plane view cannot be a render pass target".into())),
            _ => {}
        }
        let format = view.map_or(tex.format, |v| v.format);
        if format.is_depth() != depth {
            return Err(Error::Value(if depth {
                format!("the depth target needs a depth format ({format:?} given)")
            } else {
                format!("{format:?} is a depth format: use it as the depth target")
            }));
        }
        if !texture.can_be_target() {
            return Err(Error::Value(format!("this {format:?} texture cannot be a render pass target (sparse, or a format without attachment support)")));
        }
        // A view's info describes its first mip.
        let s = (t.info().width(), t.info().height());
        if *size.get_or_insert(s) != s {
            return Err(Error::Value("render pass targets must have the same size".into()));
        }
        Ok(format)
    }
```

A whole texture with several mips stays a target at mip 0. Backends take the mip from the view, which a whole texture doesn't have, so that is today's behaviour. Its tracking is `Sub::Whole`, which is conservative and correct.

In `render_pass.rs`:
- `DepthTarget` gains `pub stencil: Load<u8>`, documented as: "`Clear(v)` clears the stencil plane and `Load` keeps it; `DontCare` (default with `new`) leaves it undefined. Any value other than `DontCare` needs a depth-stencil format (spec §10.1). Stencil is always stored."
- Add `impl<'a> DepthTarget<'a> { pub fn new(view: &'a Texture, load: Load<f32>, store: bool) -> Self { Self { view, load, store, stencil: Load::DontCare } } }`.
- `OpenPass::depth` becomes `Option<(Arc<dyn ResourceImpl>, Load<f32>, bool, Load<u8>)>`, in the field and in `OpenPass::new`.
- `overlaps` matches `(Sub::Sub(x), Sub::Sub(y)) => x == y`.
- The test helpers' `mips: 1` becomes `subs: 1`, and `Sub::Mip(n)` becomes `Sub::Sub(n)`.

In `begin_render`, after the depth target's `check_target`:

```rust
                if d.stencil != Load::DontCare && !format.has_stencil() {
                    return Err(Error::Value(format!("a stencil load needs a depth-stencil format ({format:?} has no stencil)")));
                }
```

Here `format` is what `check_target` returned. Pass `d.stencil` into `OpenPass::new`. At `end_render`, build `DepthTargetImpl { view, load: *load, store: *store, stencil: *stencil }`. In `backend/mod.rs`, add `pub stencil: Load<u8>` to `DepthTargetImpl`.

- [ ] **Step 3: D3D12 and Vulkan barriers per subresource**

**D3D12** (`d3d12/command_list.rs`):
- `Decaying::new` (and `fresh`) size `first` and `current` with `r.info().subresources()`, not `mips`. Rename its `mips` field to `subs`; `slices` becomes unused, so remove it.
- `transitions` loses `mips` and `slices`:

```rust
fn transitions(out: &mut Vec<D3D12_RESOURCE_BARRIER>, resource: &ID3D12Resource, sub: Sub, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    match sub {
        Sub::Whole => out.push(transition(resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after)),
        // The tracker's index is D3D12's subresource index.
        Sub::Sub(i) => out.push(transition(resource, i, before, after)),
    }
}
```

- In `prefix`, `translate` and the fix-up loop, `Sub::Mip(m)` becomes `Sub::Sub(i)`, and the ranges `(0, d.mips)` / `(m, m + 1)` become `(0, d.subs)` / `(i, i + 1)`. The loops over `m` loop over `i`. Update every `transitions(..)` call to the new signature.
- `discard` already takes a subresource index. In `begin_render`, pass `subresource(mip, slice, 0, mips, slices)` of the view; it is 0 for a whole texture. Use `tracker::subresource`, and read the view with `view_of()` (`v.mips.start`, `v.slices.start`). The parent's `info()` gives `mips` and `slices`.

**Vulkan** (`vulkan/command_list.rs`, `vk_barrier`). The range narrows to the subresource's mip and layer, but the aspect is always the image's full aspect. Every image stays in `GENERAL`, and validation forbids single-plane barriers on depth-stencil and non-disjoint multi-planar images (Global Constraints: VUID-VkImageMemoryBarrier-image-03320 and -01671):

```rust
        Some((image, format)) => {
            let info = b.resource.info();
            let (base_mip, mip_count, base_layer, layer_count) = match b.sub {
                Sub::Whole => (0, vk::REMAINING_MIP_LEVELS, 0, vk::REMAINING_ARRAY_LAYERS),
                Sub::Sub(i) => {
                    // the plane is dropped: both planes of a mip and layer share one barrier
                    let (mip, slice, _plane) = split(i, info.mips(), info.slices());
                    (mip, 1, slice, 1)
                }
            };
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspect(format))
                .base_mip_level(base_mip)
                .level_count(mip_count)
                .base_array_layer(base_layer)
                .layer_count(layer_count);
            // the image memory barrier as before, with this range
        }
```

`aspect(format)` is the function in `vulkan/resource.rs`. Task 7 makes it return DEPTH|STENCIL for the depth-stencil formats and COLOR for NV12. `r.image()` returns the image and its `vk::Format`; if it returns the compushady `Format` instead, convert it with `vk_format`.

Two planes of one mip and layer now give two identical barriers. Where the barriers of one batch are collected (the `Vec` of image barriers), skip a barrier whose image and range equal one already in the batch, and merge its access and stage masks into that one. Two identical image barriers in one call are valid, but sync validation reports them as noise.

Metal and wgpu read no `Sub`. Check with `grep -rn "Sub::" crates/compushady/src/backend`.

- [ ] **Step 4: Copies per subresource (ruling R1, spec §7)**

In `command_list.rs`, next to `touch`:

```rust
/// The subresource a copy touches on `r` (spec §7): `Sub::Whole` for buffers and for textures
/// with a single subresource, else the one at `(mip, slice, plane)`.
fn copy_sub(r: &Arc<dyn ResourceImpl>, mip: u32, slice: u32, plane: Plane) -> Result<Sub> {
    let info = r.info();
    let Some(t) = info.texture else { return Ok(Sub::Whole) };
    if info.subresources() == 1 {
        return Ok(Sub::Whole);
    }
    let (plane_index, _) = t.format.resolve_plane(plane)?;
    Ok(Sub::Sub(subresource(mip, slice, plane_index, info.mips(), info.slices())))
}
```

Split the per-use body of `touch` into `fn add_use(uses: &mut Vec<Use>, key: ResourceKey, sub: Sub, count: u32, access: Access, stages: Stages)`. `touch` loops over its subresources and calls it.

In `CommandList::copy` (`grep -n "fn copy" crates/compushady/src/command_list.rs`), the uses come from the `ResolvedCopy` that `check_copy` returns, not from `touch(.., Sub::Whole)`:
- `BufferToTexture { dst_slice, dst_mip, dst_plane, .. }`: the source is `Sub::Whole`; the destination is `copy_sub(dst, dst_mip, dst_slice, dst_plane)?`.
- `TextureToBuffer { src_slice, src_mip, src_plane, .. }`: the source is `copy_sub(src, src_mip, src_slice, src_plane)?`; the destination is `Sub::Whole`.
- `TextureToTexture`: each side from its own mip, slice and plane.
- `BufferToBuffer`: both are `Sub::Whole`.

Keep the access and stages the copy uses today. A copy between two subresources of one texture gives two uses under one key, which `add_use` keeps apart because their `sub` differs. The `Device`-level `copy_to` goes through `one_shot`, so it takes the same path.

The backends get the subresource in the barrier (`b.sub`), as for passes:
- D3D12 transitions exactly that subresource index.
- Vulkan narrows to its mip and layer, with the full aspect (Step 3).
- Metal and wgpu ignore `Sub`.

Add a unit test next to the tracker tests of Step 1. It uses a texture with 2 mips. A copy into mip 1 after a storage write of mip 0 needs no barrier. A second copy into mip 1 needs one, because a copy after a copy of the same subresource is a write after write:

```rust
    #[test]
    fn copies_touch_one_subresource() {
        let mut t = ListTracker::new();
        let copy_into = |m| Use { key: 7, sub: Sub::Sub(subresource(m, 0, 0, 2, 1)), subs: 2, state: st(Access::CopyDst, Stages::COPY) };
        assert!(t.record(&[Use { key: 7, sub: Sub::Sub(0), subs: 2, state: st(Access::Storage, Stages::COMPUTE) }]).barriers.is_empty());
        assert!(t.record(&[copy_into(1)]).barriers.is_empty(), "mip 1 is untouched by the write of mip 0");
        assert_eq!(t.record(&[copy_into(1)]).barriers.len(), 1, "a copy after a copy of mip 1");
    }
```

`st` is the tests' state helper from Step 1. Adapt `Access::CopyDst` and `Stages::COPY` to the tracker's real names (`grep -n "enum Access\|struct Stages" -A12 crates/compushady/src/tracker.rs`).

- [ ] **Step 5: Run the unit tests**

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib`
Expected: all pass. That includes the renamed per-mip tests, the 7 new tracker tests and `render_pass::` (whose `Sub::Mip` became `Sub::Sub`).

- [ ] **Step 6: Append the slice-target, barrier and depth-stencil tests to `tests/views.rs` (spec §8.5, §8.6, §8.9)**

```rust
fn command_list_devices() -> Vec<Device> {
    devices().into_iter().filter(|d| d.capabilities().rasterizer && d.create_command_list().is_ok()).collect()
}

fn clear_slice(list: &mut CommandList, view: &Texture, color: [f32; 4]) {
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view, load: Load::Clear(color), store: true }], depth: None }).unwrap();
    list.end_render().unwrap();
}

#[test]
fn render_into_one_slice() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        let slices: Vec<Texture> = match (0..4).map(|s| t.view(&ViewDesc::new().with_slices(s..s + 1))).collect::<Result<_>>() {
            Ok(v) => v,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {b:?}: {m}");
                clean(&device);
                continue;
            }
            Err(e) => panic!("{b:?}: {e}"),
        };
        let mut list = device.create_command_list().unwrap();
        for s in &slices {
            clear_slice(&mut list, s, [0.0, 0.0, 1.0, 1.0]);
        }
        clear_slice(&mut list, &slices[2], [1.0, 0.0, 0.0, 1.0]);
        device.submit(list).unwrap().wait().unwrap();
        for (s, expected) in [(0, [0, 0, 255, 255]), (1, [0, 0, 255, 255]), (2, [255, 0, 0, 255]), (3, [0, 0, 255, 255])] {
            assert_eq!(texel(&device, &t, 0, s), expected, "{b:?}: slice {s}");
        }
        // targets: one mip and one slice
        let m = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(2)).unwrap();
        let both = supported!(device, m.view(&ViewDesc::new()));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &both, load: Load::DontCare, store: true }], depth: None })), "{b:?}");
        assert!(value(list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::DontCare, store: true }], depth: None })), "{b:?}: a whole array");
        clean(&device);
    }
}

#[test]
fn passes_on_different_slices_need_no_barrier() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        let (s1, s2) = (supported!(device, t.view(&ViewDesc::new().with_slices(1..2))), supported!(device, t.view(&ViewDesc::new().with_slices(2..3))));
        let mut list = device.create_command_list().unwrap();
        clear_slice(&mut list, &s1, [1.0; 4]);
        clear_slice(&mut list, &s2, [1.0; 4]);
        assert_eq!(list.barrier_count(), 0, "{b:?}: slices 1 and 2 are independent");
        // the control: the same slice twice is a write after write. Vulkan emits a memory
        // barrier for it; D3D12 needs none (RENDER_TARGET to RENDER_TARGET), so it is not checked.
        clear_slice(&mut list, &s1, [0.5; 4]);
        if b == BackendKind::Vulkan {
            assert!(list.barrier_count() >= 1, "{b:?}: slice 1 written twice");
        }
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// Ruling R1 (spec §7): a copy into mip 1 records no barrier against a pass writing mip 0.
#[test]
fn a_copy_into_one_mip_needs_no_barrier_against_a_pass_on_another() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(2)).unwrap();
        let m0 = supported!(device, t.mip_view(0));
        let up = device.create_buffer(BufferDesc { size: t.mip_size(1), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload2d(&[200u8; 2 * 2 * 4], t.mip_row_pitch(1), 2, 2, 4).unwrap();
        let mut list = device.create_command_list().unwrap();
        clear_slice(&mut list, &m0, [1.0, 0.0, 0.0, 1.0]);
        let before = list.barrier_count();
        list.copy(&up, &t, &CopyRegion { dst_mip: 1, ..Default::default() }).unwrap();
        assert_eq!(list.barrier_count(), before, "{b:?}: mip 1 is not the pass's mip 0");
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(texel(&device, &t, 0, 0), [255, 0, 0, 255], "{b:?}: mip 0");
        assert_eq!(texel(&device, &t, 1, 0), [200; 4], "{b:?}: mip 1");
        clean(&device);
    }
}

/// `out[0]` = depth, `out[1]` = stencil at texel (1, 1).
const DEPTH_STENCIL: &str = r#"
Texture2D<float> depth : register(t0);
Texture2D<uint> stencil : register(t1);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.Load(int3(1, 1, 0));
    out_[1] = (float)stencil.Load(int3(1, 1, 0));
}
"#;

#[test]
fn depth_stencil() {
    if !shaders::dxc::available() {
        return;
    }
    for device in command_list_devices() {
        let b = device.backend();
        for format in [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT] {
            let caps = device.format_caps(format);
            if !(caps.depth && caps.sampled) {
                println!("skipped: {b:?}: {format:?} ({caps:?})");
                continue; // the device's clean() runs after the format loop
            }
            let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Clear(0.5), store: true, stencil: Load::Clear(7) }) }).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            let (d, s) = (t.view(&ViewDesc::new().with_plane(Plane::Depth)).unwrap(), t.view(&ViewDesc::new().with_plane(Plane::Stencil)).unwrap());
            let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
            let shader = shaders::hlsl(DEPTH_STENCIL, "main", "cs_6_0");
            device.create_compute(&shader, ComputeDesc { srv: &[&d, &s], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
            let r = floats(&device, &out, 2);
            assert!((r[0] - 0.5).abs() < 1e-6, "{b:?} {format:?}: depth {}", r[0]);
            assert_eq!(r[1], 7.0, "{b:?} {format:?}: stencil");
            // the whole texture cannot be sampled
            assert!(value(device.create_compute(&shader, ComputeDesc { srv: &[&t, &s], uav: &[&out], ..Default::default() })), "{b:?}");
            // per-plane copies: 4 and 1 bytes per texel
            assert_eq!((t.plane_layout(0, Plane::Depth).unwrap().block_size, t.plane_layout(0, Plane::Stencil).unwrap().block_size), (4, 1));
            let rb = device.create_buffer(BufferDesc { size: t.plane_layout(0, Plane::Stencil).unwrap().size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            t.copy_to(&rb, &CopyRegion { src_plane: Plane::Stencil, ..Default::default() }).unwrap();
            assert!(rb.readback(0, 0).unwrap().chunks(t.plane_layout(0, Plane::Stencil).unwrap().row_pitch as usize).all(|row| row[..4] == [7; 4]), "{b:?} {format:?}");
            let l = t.plane_layout(0, Plane::Depth).unwrap();
            let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            t.copy_to(&rb, &CopyRegion { src_plane: Plane::Depth, ..Default::default() }).unwrap();
            let word = u32::from_le_bytes(rb.readback(4, 0).unwrap().try_into().unwrap());
            if format == Format::D24_UNORM_S8_UINT {
                // 0.5 · (2^24 − 1) rounds to 8388608; vendors may round either way
                assert!(((word & 0xFF_FFFF) as i64 - 8388608).abs() <= 1, "{b:?}: D24 depth 0.5 gave {}", word & 0xFF_FFFF);
            } else {
                assert_eq!(f32::from_bits(word), 0.5, "{b:?}: D32 depth");
            }
            // a stencil load on a depth-only target is an error
            let d32 = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
            let mut list = device.create_command_list().unwrap();
            assert!(value(list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &d32, load: Load::Clear(1.0), store: true, stencil: Load::Clear(1) }) })), "{b:?}");
        }
        clean(&device);
    }
}
```

- [ ] **Step 7: Quick loop**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib
for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test views --test command_list --test render_pass --test mips -- --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"; done
```

Expected: everything passes. The new view tests skip, printing why: slice views and depth-stencil formats come with each backend's views task. `a_copy_into_one_mip_needs_no_barrier_against_a_pass_on_another` already runs, since it needs only `mip_view`. The existing `mips.rs`, `render_pass.rs` and `command_list.rs` suites pass unchanged. They now track mip views per (mip, slice), which for one-slice textures is the same index as before.

- [ ] **Step 8: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: the baseline plus the new tracker and views tests on every backend, with no validation report. Per-subresource barriers and copies are new on every backend. The wasm and capi crates build with `stencil` in their `DepthTarget` literals.

- [ ] **Step 9: Commit**

```bash
git commit -m "Track barriers per subresource, render into view targets, load stencil" -- crates/compushady/src/tracker.rs crates/compushady/src/command_list.rs crates/compushady/src/render_pass.rs crates/compushady/src/rasterizer.rs crates/compushady/src/backend crates/compushady/tests crates/compushady-capi/src/lib.rs crates/compushady-wasm/src/lib.rs
```

---

### Task 6: The GPU tests of formats (tests only)

**Files:**
- Create: `crates/compushady/tests/formats.rs`
- Modify: `crates/compushady/tests/views.rs`: append the sRGB view test.

**Interfaces:**
- Consumes: Tasks 1–5: `Format` constants, `Device::format_caps`, `Resource::{plane_layout, view}`, `CopyRegion::{src_plane, dst_plane}`, `DepthTarget::stencil`, `ViewDesc`.
- Produces: the tests the backend tasks (7–18) make pass. Each test checks `format_caps` first and prints `skipped: <backend>: <reason>` when the device lacks the format. The final gate (Task 22) compares those lines with the expected list.

This task writes no library code. It runs the file on every Windows backend to check that it compiles and that every case skips or passes. Today nothing reports the new formats, because every backend still returns `legacy_caps`.

- [ ] **Step 1: Write `tests/formats.rs` (spec §8.2, 8.3, 8.4, 8.7)**

```rust
//! Block-compressed, packed and planar formats: decode of known blocks, block copies, NV12
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §8.2–8.4, §8.7).
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// The device lacks `format` for `what`: print why and return true.
fn lacks(device: &Device, format: Format, what: impl Fn(FormatCaps) -> bool) -> bool {
    let caps = device.format_caps(format);
    if what(caps) {
        return false;
    }
    println!("skipped: {:?}: {} ({caps:?})", device.backend(), format.name().unwrap());
    true
}

/// Upload `data` (rows of blocks, tightly packed) into mip `mip` (and `plane`) of `t`.
fn upload(device: &Device, t: &Texture, mip: u32, plane: Plane, data: &[u8]) {
    let l = t.plane_layout(mip, plane).unwrap();
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
    up.copy_to(t, &CopyRegion { dst_mip: mip, dst_plane: plane, ..Default::default() }).unwrap();
}

/// Mip `mip` (and `plane`) of `t` as rows of blocks, tightly packed.
fn download(device: &Device, t: &Texture, mip: u32, plane: Plane) -> Vec<u8> {
    let l = t.plane_layout(mip, plane).unwrap();
    let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_mip: mip, src_plane: plane, ..Default::default() }).unwrap();
    rb.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap()
}

fn floats(device: &Device, b: &Buffer, n: usize) -> Vec<f32> {
    let rb = device.create_buffer(BufferDesc { size: b.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// `out[0] = t.Load(texel (0, 0) of mip 0)`.
const LOAD: &str = r#"
Texture2D<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int3(0, 0, 0));
}
"#;

fn load(device: &Device, view: &Texture) -> [f32; 4] {
    let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
    device.create_compute(&shaders::hlsl(LOAD, "main", "cs_6_0"), ComputeDesc { srv: &[view], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
    floats(device, &out, 4).try_into().unwrap()
}

/// Bit fields `(first bit, bit count, value)` of a 128-bit block, little endian.
fn pack_bits(fields: &[(u32, u32, u64)]) -> Vec<u8> {
    let mut v: u128 = 0;
    for &(at, n, x) in fields {
        v |= ((x as u128) & ((1u128 << n) - 1)) << at;
    }
    v.to_le_bytes().to_vec()
}

/// An ASTC void-extent block (the format's solid colour): `low` and `high` 64-bit halves.
fn astc(low: u64, high: u64) -> Vec<u8> {
    [low.to_le_bytes(), high.to_le_bytes()].concat()
}

/// What a decoded texel must be: bytes (round(x · 255)) or floats, `None` for an unchecked channel.
#[derive(Clone, Copy)]
enum Want {
    Unorm([Option<u8>; 4]),
    Float([Option<f32>; 4]),
}

fn known_blocks() -> Vec<(Format, Vec<u8>, Want)> {
    let ldr = astc(0xFFFF_FFFF_FFFF_FDFC, 0xFFFF_FFFF_0000_FFFF); // (1, 0, 1, 1)
    let hdr = astc(0xFFFF_FFFF_FFFF_FFFC, 0x3C00_3800_0000_4000); // (2.0, 0, 0.5, 1.0) as halves
    let magenta = Want::Unorm([Some(255), Some(0), Some(255), Some(255)]);
    let hdr_want = Want::Float([Some(2.0), Some(0.0), Some(0.5), Some(1.0)]);
    vec![
        // colour0 == colour1 == yellow (R5 31, G6 63, B5 0), indices 0
        (Format::BC1_UNORM, vec![0xE0, 0xFF, 0xE0, 0xFF, 0, 0, 0, 0], Want::Unorm([Some(255), Some(255), Some(0), Some(255)])),
        // red endpoints 255 and 255
        (Format::BC4_UNORM, vec![0xFF, 0xFF, 0, 0, 0, 0, 0, 0], Want::Unorm([Some(255), None, None, None])),
        // red 255, green 0
        (Format::BC5_UNORM, vec![0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Want::Unorm([Some(255), Some(0), None, None])),
        // mode 6, every endpoint 127 with p-bits 1: white
        (Format::BC7_UNORM, [vec![0xC0], vec![0xFF; 7], vec![0x01], vec![0; 7]].concat(), Want::Unorm([Some(255); 4])),
        // mode 11 (bits 00011), 10-bit endpoints R 495, G 0, B 495 (both), indices 0: half 1.0, 0, 1.0
        (
            Format::BC6H_UF16,
            pack_bits(&[(0, 5, 0b00011), (5, 10, 495), (15, 10, 0), (25, 10, 495), (35, 10, 495), (45, 10, 0), (55, 10, 495)]),
            Want::Float([Some(1.0), Some(0.0), Some(1.0), None]),
        ),
        // individual mode, base (8, 4, 12) · 17 = (136, 68, 204), table 0, index 0: +2
        (Format::ETC2_R8G8B8_UNORM, vec![0x88, 0x44, 0xCC, 0x00, 0, 0, 0, 0], Want::Unorm([Some(138), Some(70), Some(206), Some(255)])),
        // base 255, multiplier 1, table 0, every index 7 (+14): clamps to 2047, 1.0
        (Format::EAC_R11_UNORM, vec![0xFF, 0x10, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], Want::Float([Some(1.0), None, None, None])),
        (Format::ASTC_4X4_UNORM, ldr.clone(), magenta),
        (Format::ASTC_6X6_UNORM, ldr.clone(), magenta),
        (Format::ASTC_12X12_UNORM, ldr, magenta),
        (Format::ASTC_4X4_HDR, hdr.clone(), hdr_want),
        (Format::ASTC_6X6_HDR, hdr.clone(), hdr_want),
        (Format::ASTC_12X12_HDR, hdr, hdr_want),
    ]
}

#[test]
fn decode_known_blocks() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        for (format, block, want) in known_blocks() {
            if lacks(&device, format, |c| c.sampled && c.copy) {
                continue;
            }
            let (bw, bh) = format.block_extent();
            let t = device.create_texture(TextureDesc::d2(bw, bh, format)).unwrap();
            upload(&device, &t, 0, Plane::All, &block);
            let got = load(&device, &t);
            match want {
                Want::Unorm(w) => {
                    for (c, w) in w.iter().enumerate() {
                        if let Some(w) = w {
                            assert_eq!((got[c] * 255.0).round() as u8, *w, "{b:?} {format:?} channel {c}: {got:?}");
                        }
                    }
                }
                Want::Float(w) => {
                    for (c, w) in w.iter().enumerate() {
                        if let Some(w) = w {
                            assert!((got[c] - w).abs() < 1e-6, "{b:?} {format:?} channel {c}: {got:?}");
                        }
                    }
                }
            }
        }
        clean(&device);
    }
}

/// Every compressed format the device supports, mip 0 and a tail mip (spec §8.3, ruling R4).
/// Also checks the size rule of the Global Constraints: for these formats `size()` is the
/// layout of mip 0, so a buffer of `size()` bytes holds any plane of mip 0.
#[test]
fn compressed_round_trips() {
    for device in devices() {
        let b = device.backend();
        let mut covered = 0;
        for &format in Format::ALL.iter().filter(|f| f.is_compressed()) {
            let caps = device.format_caps(format);
            if !caps.copy {
                continue; // reported once below, not once per format
            }
            covered += 1;
            let (bw, bh) = format.block_extent();
            let t = device.create_texture(TextureDesc::d2(4 * bw, 4 * bh, format).with_mips(0)).unwrap();
            assert_eq!(t.size(), t.plane_layout(0, Plane::All).unwrap().size, "{b:?} {format:?}: size() is the mip 0 layout");
            // mip 0 and a tail mip smaller than a block in at least one direction
            for mip in [0, t.mips() - 2] {
                let l = t.plane_layout(mip, Plane::All).unwrap();
                let data: Vec<u8> = (0..l.blocks_wide * l.blocks_high * l.block_size).map(|i| (i * 37 + mip) as u8).collect();
                upload(&device, &t, mip, Plane::All, &data);
                assert_eq!(download(&device, &t, mip, Plane::All), data, "{b:?} {format:?} mip {mip}");
            }
        }
        let total = Format::ALL.iter().filter(|f| f.is_compressed()).count();
        if covered < total {
            println!("skipped: {b:?}: {} of {total} compressed formats lack copy support", total - covered);
        }
        // the size rule for the multi-plane formats: every plane's mip 0 fits in size()
        for format in [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT, Format::NV12] {
            if !device.format_caps(format).copy {
                continue;
            }
            let t = device.create_texture(TextureDesc::d2(8, 8, format)).unwrap();
            let planes: Vec<Plane> = format.planes().iter().map(|p| p.plane).collect();
            assert_eq!(t.size(), t.plane_layout(0, planes[0]).unwrap().size, "{b:?} {format:?}");
            assert!(planes.iter().all(|p| t.plane_layout(0, *p).unwrap().size <= t.size()), "{b:?} {format:?}");
        }
        clean(&device);
    }
}

#[test]
fn partial_and_misaligned_copies() {
    for device in devices() {
        let b = device.backend();
        let format = Format::BC1_UNORM;
        if lacks(&device, format, |c| c.copy) {
            clean(&device);
            continue;
        }
        let src = device.create_texture(TextureDesc::d2(16, 16, format)).unwrap();
        let dst = device.create_texture(TextureDesc::d2(16, 16, format)).unwrap();
        let data: Vec<u8> = (0..16 * 8).map(|i| i as u8).collect();
        upload(&device, &src, 0, Plane::All, &data);
        upload(&device, &dst, 0, Plane::All, &[0; 16 * 8]);
        // blocks (1, 1) and (2, 1) of src into blocks (0, 2) and (1, 2) of dst
        src.copy_to(&dst, &CopyRegion { src_x: 4, src_y: 4, width: 8, height: 4, dst_x: 0, dst_y: 8, ..Default::default() }).unwrap();
        let got = download(&device, &dst, 0, Plane::All);
        let block = |d: &[u8], x: usize, y: usize| d[(y * 4 + x) * 8..][..8].to_vec();
        assert_eq!(block(&got, 0, 2), block(&data, 1, 1), "{b:?}");
        assert_eq!(block(&got, 1, 2), block(&data, 2, 1), "{b:?}");
        assert_eq!(block(&got, 0, 0), vec![0; 8], "{b:?}: outside the region");
        // misaligned origins, sizes and buffer offsets
        assert!(value(src.copy_to(&dst, &CopyRegion { src_x: 2, width: 4, height: 4, ..Default::default() })), "{b:?}");
        assert!(value(src.copy_to(&dst, &CopyRegion { width: 6, height: 4, ..Default::default() })), "{b:?}");
        let up = device.create_buffer(BufferDesc { size: 4096, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        assert!(value(up.copy_to(&dst, &CopyRegion { size: src.size(), src_offset: 4, ..Default::default() })), "{b:?}");
        clean(&device);
    }
}

#[test]
fn packed_floats() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        // (1, 0.5, 0.25) in each packing: exact in both, so exact after decoding
        let words = [
            (Format::R9G9B9E5_SHAREDEXP, 256u32 | (128 << 9) | (64 << 18) | (16 << 27)),
            (Format::R11G11B10_FLOAT, 0x3C0u32 | (0x380 << 11) | (0x1A0 << 22)),
        ];
        for (format, word) in words {
            if lacks(&device, format, |c| c.sampled && c.copy) {
                continue;
            }
            let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let data: Vec<u8> = (0..16).flat_map(|_| word.to_le_bytes()).collect();
            upload(&device, &t, 0, Plane::All, &data);
            let got = load(&device, &t);
            assert_eq!(&got[..3], &[1.0, 0.5, 0.25], "{b:?} {format:?}");
        }
        clean(&device);
    }
}

/// Writes Y = 0.4 and UV = (0.2, 0.8) through storage views of the planes (102, 51 and 204
/// after the UNORM conversion: no rounding ties).
const NV12_WRITE: &str = r#"
RWTexture2D<float> y : register(u0);
RWTexture2D<float2> uv : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    y[id.xy] = 0.4;
    if (id.x < 4 && id.y < 4) uv[id.xy] = float2(0.2, 0.8);
}
"#;

/// `out[0] = Y at (0, 0)`, `out[1..3] = UV at (0, 0)`.
const NV12_READ: &str = r#"
Texture2D<float> y : register(t0);
Texture2D<float2> uv : register(t1);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = y.Load(int3(0, 0, 0));
    float2 c = uv.Load(int3(0, 0, 0));
    out_[1] = c.x;
    out_[2] = c.y;
}
"#;

#[test]
fn nv12() {
    for device in devices() {
        let b = device.backend();
        // creation rules hold everywhere
        assert!(value(device.create_texture(TextureDesc::d2(7, 8, Format::NV12))), "{b:?}: odd width");
        assert!(value(device.create_texture(TextureDesc::d2(8, 8, Format::NV12).with_mips(2))), "{b:?}: mips");
        if lacks(&device, Format::NV12, |c| c.sampled && c.copy) || !shaders::dxc::available() {
            clean(&device);
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(8, 8, Format::NV12)).unwrap();
        let (y, uv) = (t.view(&ViewDesc::new().with_plane(Plane::Y)).unwrap(), t.view(&ViewDesc::new().with_plane(Plane::Uv)).unwrap());
        assert_eq!((uv.info().width(), uv.info().height()), (4, 4), "{b:?}");
        // per-plane upload, then sampling
        upload(&device, &t, 0, Plane::Y, &[200; 64]);
        upload(&device, &t, 0, Plane::Uv, &[10, 20].repeat(16));
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let read = device.create_compute(&shaders::hlsl(NV12_READ, "main", "cs_6_0"), ComputeDesc { srv: &[&y, &uv], uav: &[&out], ..Default::default() }).unwrap();
        read.dispatch(1, 1, 1, &[]).unwrap();
        let r: Vec<u8> = floats(&device, &out, 3).iter().map(|f| (f * 255.0).round() as u8).collect();
        assert_eq!(r, vec![200, 10, 20], "{b:?}: sampled planes");
        // storage writes, then per-plane readback
        if device.format_caps(Format::NV12).storage {
            device.create_compute(&shaders::hlsl(NV12_WRITE, "main", "cs_6_0"), ComputeDesc { uav: &[&y, &uv], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
            assert!(download(&device, &t, 0, Plane::Y).iter().all(|v| *v == 102), "{b:?}: Y");
            assert_eq!(download(&device, &t, 0, Plane::Uv), [51, 204].repeat(16), "{b:?}: UV");
        } else {
            println!("skipped: {b:?}: NV12 storage");
        }
        clean(&device);
    }
}
```

The `nv12` creation checks expect `Error::Value`. On a device whose caps lack NV12, the shape rules still run first (`check_texture` comes before the caps check), so they hold everywhere.

- [ ] **Step 2: Append the sRGB view test to `tests/views.rs` (spec §8.5)**

```rust
#[test]
fn srgb_view_of_a_unorm_texture() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mutable_format(true)).unwrap();
        let srgb = supported!(device, t.view(&ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB)));
        if !device.format_caps(Format::R8G8B8A8_UNORM_SRGB).render {
            println!("skipped: {b:?}: sRGB targets");
            clean(&device);
            continue;
        }
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &srgb, load: Load::Clear([0.5, 0.5, 0.5, 1.0]), store: true }], depth: None }).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // linear 0.5 is sRGB 188 (0.7354 · 255)
        let p = texel(&device, &t, 0, 0);
        assert!(p[..3].iter().all(|c| (*c as i32 - 188).abs() <= 1) && p[3] == 255, "{b:?}: {p:?}");
        clean(&device);
    }
}
```

- [ ] **Step 3: Quick loop**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test formats --test views -- --nocapture 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected: all pass. `formats` skips every new format; `views` skips the slice, format and depth-stencil cases.

- [ ] **Step 4: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: all pass on every backend. `formats` skips every new format everywhere, because every backend still returns `legacy_caps`; `views` skips the slice, format and depth-stencil cases. The library is unchanged, so everything else matches Task 5's counts.

- [ ] **Step 5: Commit**

```bash
git add -- crates/compushady/tests/formats.rs
git commit -m "Test decoding, block copies, packed formats, NV12 and sRGB views" -- crates/compushady/tests/formats.rs crates/compushady/tests/views.rs
```

---

### Staged capabilities in the backend tasks (Tasks 7–18)

Each backend lands in three tasks, and each task turns on only the formats its code can fully serve. The tests check `format_caps` before using a format, so the rest keep skipping:

| Task of a backend | Formats it turns on | Why not earlier |
|---|---|---|
| (a) formats, caps, creation, block uploads | BC, ETC2/EAC, ASTC, RGB9E5, R11G11B10 (single-plane) | — |
| (b) views and plane copies | NV12 | its tests need plane views and plane copies |
| (c) samplers and stencil | D24S8, D32S8 | their tests clear the stencil in a pass |

Task (a) ends its `format_caps` with a staging filter, and Tasks (b) and (c) each delete one half of it:

```rust
        // Staged (plan Tasks 7–18): NV12 waits for plane views and copies, depth-stencil for the
        // stencil attachment.
        if format.is_planar() || format.has_stencil() {
            return FormatCaps::default();
        }
```

`D32_FLOAT` is not affected: it is legacy, and `has_stencil()` is false for it.

### Task 7: Vulkan (a): formats, caps, creation and block uploads

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/format.rs`: the new formats in `vk_format`, and `vk_family`.
- Modify: `crates/compushady/src/backend/vulkan/mod.rs`:
  - `create_logical`: ASTC HDR (the 1.3 core feature or the extension) and the sampler Y′CbCr feature;
  - the new `Logical` fields;
  - `Logical::format_caps`, `image_format_ok`;
  - the `DeviceImpl::format_caps` override.
- Modify: `crates/compushady/src/backend/vulkan/resource.rs`:
  - `new_texture`: usage from format features, `MUTABLE_FORMAT`, NV12 creation, size from `mip0_layout`;
  - `aspect`;
  - `record_copy`: buffer↔image regions in blocks, for single-plane formats.
- Test: the full gate.

**Interfaces:**
- Consumes:
  - Task 1 formats;
  - Task 2 `layout::{plane_layout, mip0_layout, is_legacy}`;
  - Task 4 `FormatCaps`;
  - Task 5 full-aspect barriers.
- Produces:
  - `pub(crate) fn aspect(format: vk::Format) -> vk::ImageAspectFlags`, now with DEPTH|STENCIL for D24S8/D32S8 and COLOR for NV12 (barriers use it, Task 5);
  - `pub fn vk_family(f: Format) -> Vec<vk::Format>`, for Task 8.

Format map (`vk_format`):

| compushady | `vk::Format` |
|---|---|
| `BC1_UNORM`, `_SRGB` | `BC1_RGBA_UNORM_BLOCK`, `BC1_RGBA_SRGB_BLOCK` |
| `BC2_*`, `BC3_*` | `BC2_UNORM_BLOCK`/`BC2_SRGB_BLOCK`, `BC3_UNORM_BLOCK`/`BC3_SRGB_BLOCK` |
| `BC4_UNORM`, `BC4_SNORM`, `BC5_UNORM`, `BC5_SNORM` | `BC4_UNORM_BLOCK`, `BC4_SNORM_BLOCK`, `BC5_UNORM_BLOCK`, `BC5_SNORM_BLOCK` |
| `BC6H_UF16`, `BC6H_SF16` | `BC6H_UFLOAT_BLOCK`, `BC6H_SFLOAT_BLOCK` |
| `BC7_UNORM`, `_SRGB` | `BC7_UNORM_BLOCK`, `BC7_SRGB_BLOCK` |
| `ETC2_R8G8B8[A1/A8]_UNORM`, `_SRGB` | `ETC2_R8G8B8[A1/A8]_UNORM_BLOCK`, `_SRGB_BLOCK` |
| `EAC_R11[G11]_UNORM`, `_SNORM` | `EAC_R11[G11]_UNORM_BLOCK`, `_SNORM_BLOCK` |
| `ASTC_{W}X{H}_UNORM`, `_UNORM_SRGB`, `_HDR` | `ASTC_{W}X{H}_UNORM_BLOCK`, `_SRGB_BLOCK`, `_SFLOAT_BLOCK` (all 14 sizes) |
| `R9G9B9E5_SHAREDEXP` | `E5B9G9R9_UFLOAT_PACK32` |
| `R11G11B10_FLOAT` | `B10G11R11_UFLOAT_PACK32` |
| `D24_UNORM_S8_UINT` | `D24_UNORM_S8_UINT` |
| `D32_FLOAT_S8X24_UINT` | `D32_SFLOAT_S8_UINT` |
| `NV12` | `G8_B8R8_2PLANE_420_UNORM` |

Write the 42 ASTC arms out in full. The ash names are `vk::Format::ASTC_4X4_UNORM_BLOCK` … `ASTC_12X12_SFLOAT_BLOCK`.

- [ ] **Step 1: Formats, device features and caps (`format.rs`, `mod.rs`)**

- Add the arms above to `vk_format`, and `pub fn vk_family(f: Format) -> Vec<vk::Format>`. It returns the `vk_format` of every format with the same `view_family()`; use `Format::ALL.iter().filter(..)`.
- **ASTC HDR in `create_logical`** (spec §5.2 names both sources):
  - On a 1.3 device, query `vk::PhysicalDeviceVulkan13Features`. If `texture_compression_astc_hdr != 0`, set it in the 1.3 feature struct the device already chains, or chain one if it doesn't.
  - Otherwise, if `VK_EXT_texture_compression_astc_hdr` is present (`ash::ext::texture_compression_astc_hdr::NAME`), query `vk::PhysicalDeviceTextureCompressionASTCHDRFeaturesEXT`, as the timeline query does. When its flag is set, push the extension and chain the struct with the flag on.
  - Never chain both the 1.3 struct's flag and the extension struct.
- **Y′CbCr:** when the device is 1.1+, query `vk::PhysicalDeviceSamplerYcbcrConversionFeatures`. If `sampler_ycbcr_conversion != 0`, chain it enabled. NV12 images need it.
- `features` (all core features) are already enabled as the device reports them. That covers `textureCompressionBC`, `textureCompressionETC2`, `textureCompressionASTC_LDR` and `samplerAnisotropy`.
- New `Logical` fields:
  - `astc_hdr: bool`, true if either source enabled it;
  - `ycbcr: bool`;
  - `max_anisotropy: f32`, from `limits.max_sampler_anisotropy`.
- Caps:

```rust
    /// Spec §5.2: optimal-tiling features of the format (of its planes for NV12). A family
    /// whose feature is not enabled reports nothing.
    pub fn format_caps(&self, format: Format) -> FormatCaps {
        let feature_on = match format {
            f if f.is_bc() => self.features.texture_compression_bc != 0,
            f if (0x1000..=0x1009).contains(&f.0) => self.features.texture_compression_etc2 != 0,
            f if (0x1100..=0x1136).contains(&f.0) && f.0 % 4 == 2 => self.astc_hdr,
            f if (0x1100..=0x1136).contains(&f.0) => self.features.texture_compression_astc_ldr != 0,
            Format::NV12 => self.ycbcr,
            _ => true,
        };
        let Some(vk) = vk_format(format).filter(|_| feature_on) else { return FormatCaps::default() };
        // Staged (plan Tasks 7–18): NV12 waits for plane views and copies, depth-stencil for the
        // stencil attachment.
        if format.is_planar() || format.has_stencil() {
            return FormatCaps::default();
        }
        let read_without_format = self.features.shader_storage_image_read_without_format != 0;
        let caps_of = |f: vk::FormatFeatureFlags| FormatCaps {
            sampled: f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            filterable: f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            storage: f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
            storage_read_write: f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) && read_without_format,
            render: f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
            blend: f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND),
            depth: f.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
            copy: f.contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST),
        };
        let own = self.format_features(vk);
        if format.is_planar() {
            // Sampled and written through R8 and R8G8 plane views: both must allow it, and the
            // image must be creatable with MUTABLE_FORMAT | EXTENDED_USAGE for that usage.
            let (y, uv) = (caps_of(self.format_features(vk::Format::R8_UNORM)), caps_of(self.format_features(vk::Format::R8G8_UNORM)));
            let creatable = |usage| self.image_format_ok(vk, usage, vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
            let copy = own.contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST);
            let sampled = y.sampled && uv.sampled && creatable(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
            let storage = y.storage && uv.storage && creatable(vk::ImageUsageFlags::STORAGE);
            return FormatCaps { sampled, filterable: sampled && y.filterable && uv.filterable, storage, storage_read_write: storage && y.storage_read_write && uv.storage_read_write, copy: copy && sampled, ..Default::default() };
        }
        let mut caps = caps_of(own);
        if format.is_depth() {
            caps.storage = false;
            caps.storage_read_write = false;
        }
        caps
    }

    /// `vkGetPhysicalDeviceImageFormatProperties` accepts a 2D optimal image of `format`.
    fn image_format_ok(&self, format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> bool {
        unsafe { self.instance.instance.get_physical_device_image_format_properties(self.physical, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, flags) }.is_ok()
    }
```

`format_features` lives on whatever holds `instance` and `physical`. That may be the adapter type rather than `Logical`; if so, put both methods there and call them through `logical`. Replace the `legacy_caps` call in the `DeviceImpl` impl with this method. The NV12 branch is unreachable until Task 8 deletes its half of the staging filter.

- [ ] **Step 2: Texture creation (`resource.rs`, `new_texture`)**

- **Row pitch and size:** for a non-legacy format, `ResourceInfo { row_pitch, size }` come from `crate::layout::mip0_layout(desc, 1)` (Global Constraints, the size rule).
- **Usage:**
  - Start from `TRANSFER_SRC | TRANSFER_DST` when the format features have both.
  - Add `SAMPLED` when `SAMPLED_IMAGE` is present.
  - Add `STORAGE` only when `STORAGE_IMAGE` is present and the format is not depth. This replaces today's unconditional `STORAGE`, which BC formats refuse.
  - Keep `attachment_usage`.
  - With `mutable_format`, take the union of these flags over `vk_family(desc.format)`, and add `vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE`.
- **NV12** (unreachable until Task 8, written now):
  - flags `MUTABLE_FORMAT | EXTENDED_USAGE`;
  - usage `SAMPLED | TRANSFER_*`, plus `STORAGE` when both plane formats have `STORAGE_IMAGE`;
  - the default view (`Kind::Image { view }`) is a `PLANE_0` view in `R8_UNORM`. It is never bound, because the core refuses binding the whole texture.
- **Depth-stencil:** the default view uses the image's own format with aspect `DEPTH | STENCIL`, so it can serve as an attachment.
- **`aspect(format)`** returns `DEPTH | STENCIL` for `D24_UNORM_S8_UINT` and `D32_SFLOAT_S8_UINT`, and `COLOR` for NV12. That fixes `record_init`'s transitions and every barrier (Task 5 uses `aspect`).

- [ ] **Step 3: Buffer↔image copies in blocks (`record_copy`)**

For single-plane formats (planes stay refused until Task 8), the buffer↔image regions work in blocks:
- `buffer_row_length = l.row_pitch / l.block_size * bw` (texels; a multiple of the block width);
- `buffer_image_height = l.blocks_high * bh`;
- `image_extent = (l.width, l.height, depth)`;
- where `l = crate::layout::plane_layout(&t, mip, Plane::All, 1)` and `(bw, bh) = t.format.block_extent()`.

For legacy formats this reduces to today's `row_pitch / pixel_size`. Image↔image copies pass the extent unchanged: Vulkan accepts a partial block at the edge of both mips, which the core guarantees. Any transition inside `record_copy` uses `aspect(format)` over the copied mip and layer (Global Constraints).

- [ ] **Step 4: Quick loop**

```bash
COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test formats -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected: `decode_known_blocks`, `compressed_round_trips`, `partial_and_misaligned_copies` and `packed_floats` run for every family the GPU reports, with no validation report. On NVIDIA, ETC2/EAC and ASTC print `skipped:`; NV12 and the depth-stencil formats skip by the staging filter.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected:
- Task 6's counts on every backend, with fewer `skipped:` lines on Vulkan: the compressed and packed formats each GPU reports now run.
- MoltenVK on the Mac reports BC, ETC2, ASTC LDR and HDR (spec §5.2), so `decode_known_blocks` runs every known block there.
- `compressed_round_trips` asserts the size rule on every format it covers.
- No validation report on Windows, Linux (both render paths) or the Mac.

- [ ] **Step 6: Commit**

```bash
git commit -m "Vulkan block-compressed and packed formats, caps and block uploads" -- crates/compushady/src/backend/vulkan
```

---

### Task 8: Vulkan (b): views, plane copies and NV12

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/resource.rs`:
  - `plane_aspect`;
  - `view`, which replaces `mip_view`;
  - `view_mip`, `attachment_view`;
  - `record_copy` with planes.
- Modify: `crates/compushady/src/backend/vulkan/mod.rs`: delete the NV12 half of the staging filter.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 4 `ResolvedView`, `view_info`, `ResourceImpl::view`; Task 7 `vk_family`, `aspect`.
- Produces: `pub(crate) fn plane_aspect(format: vk::Format, plane: Plane) -> vk::ImageAspectFlags`. Copy regions and view creation use it; barriers never do.

- [ ] **Step 1: Plane aspects and views (`resource.rs`)**

```rust
/// The aspect of one plane of an image of `format`: for copy regions and view creation only.
/// Barriers always use `aspect(format)` (Global Constraints).
pub(crate) fn plane_aspect(format: vk::Format, plane: Plane) -> vk::ImageAspectFlags {
    match plane {
        Plane::All => aspect(format),
        Plane::Depth => vk::ImageAspectFlags::DEPTH,
        Plane::Stencil => vk::ImageAspectFlags::STENCIL,
        Plane::Y => vk::ImageAspectFlags::PLANE_0,
        Plane::Uv => vk::ImageAspectFlags::PLANE_1,
    }
}
```

Replace `mip_view` with `view`. A view of the depth or stencil plane of a depth-stencil image must use the image's own format, with only the aspect choosing the plane. NV12 plane views use the plane's format (`R8_UNORM`, `R8G8_UNORM`), which `MUTABLE_FORMAT | EXTENDED_USAGE` allows:

```rust
    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let Kind::Image { image, format, .. } = self.kind else { return Err(Error::Value("views are views of textures".into())) };
        let t = self.info.texture.unwrap();
        // Depth and stencil plane views keep the image's format; the aspect picks the plane.
        let view_format = if t.format.has_stencil() || t.format == Format::D32_FLOAT {
            format
        } else {
            vk_format(v.format).ok_or_else(|| Error::Value("invalid view format".into()))?
        };
        let view_type = match (t.dimension, v.array) {
            (TextureDimension::D1, false) => vk::ImageViewType::TYPE_1D,
            (TextureDimension::D1, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (TextureDimension::D2, false) => vk::ImageViewType::TYPE_2D,
            (TextureDimension::D2, true) => vk::ImageViewType::TYPE_2D_ARRAY,
            (TextureDimension::D3, _) => vk::ImageViewType::TYPE_3D,
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(plane_aspect(format, v.plane))
            .base_mip_level(v.mips.start)
            .level_count(v.mips.len() as u32)
            .base_array_layer(v.slices.start)
            .layer_count(v.slices.len() as u32);
        let info = vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(view_format).subresource_range(range);
        let view = unsafe { self.logical.device.create_image_view(&info, None) }.map_err(|e| Error::Backend(format!("unable to create vulkan Image View: {e}")))?;
        let info = crate::view::view_info(&self.info, v, 1);
        let extent = vk::Extent3D { width: info.width(), height: info.height(), depth: info.depth() };
        Ok(Arc::new(VulkanResource {
            logical: self.logical.clone(),
            kind: Kind::Image { image, view, extent, format },
            owned_memory: vk::DeviceMemory::null(),
            memory: vk::DeviceMemory::null(),
            mapping: None,
            offset: 0,
            info,
            tiles: TileInfo::default(),
            _heap: None,
            view_of: Some((v.clone(), this.clone())),
            level0: vk::ImageView::null(),
        }))
    }
```

Match the existing `VulkanResource` fields (`grep -n "pub struct VulkanResource" -A16 crates/compushady/src/backend/vulkan/resource.rs`), keeping what `mip_view` sets today for any field not listed here.

The view keeps the parent image's `format` in `Kind::Image`, which barriers and copies need. The view's own format lives only in its `vk::ImageView` and in `info`. `Drop` destroys the view's `vk::ImageView` and nothing else: the image and memory belong to the parent, as with mip views today.

Additional rules:
- A storage view has one mip (the core checks), so `single_level_view()` returning `view` (because `level0` is null) is right.
- An attachment view has one mip and one slice. A view of `Plane::All` on a depth-stencil format gets `DEPTH | STENCIL`, which attachments need.
- `view_mip()` becomes `self.view_of.as_ref().map_or(0, |(v, _)| v.mips.start)`.
- `attachment_view()` returns the view's own format, `vk_format(self.info.texture.unwrap().format)`, not the format in `Kind::Image`. An sRGB view of a UNORM texture attaches as sRGB, which the pipeline's `rtv_formats` and the render-pass cache key must match.

- [ ] **Step 2: Plane copies (`record_copy`)**

- Remove Task 2's refusal of non-`All` planes.
- `layers(format, slice, mip)` gains a `plane: Plane` parameter and sets `imageSubresource.aspect_mask` to `plane_aspect(format, plane)`. A copy region names one plane; that is where single-plane aspects belong.
- The buffer↔image regions of Task 7 Step 3 take `l = plane_layout(&t, mip, plane, 1)`. For the UV plane of NV12, `l.width`/`l.height` are already halved, and `block_extent` is `(1, 1)`.
- Any transition or barrier inside `record_copy` keeps `aspect(format)` (Global Constraints).
- D24S8's depth plane copies as 4 bytes per texel, as Vulkan defines it, with no conversion.

- [ ] **Step 3: Turn NV12 on**

Delete `format.is_planar() ||` from the staging filter in `Logical::format_caps`.

- [ ] **Step 4: Quick loop**

```bash
COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test views --test formats -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test views 2>&1 | grep -E "^test result|FAILED|panicked"
```

Expected:
- the slice, range, array, storage-slice, sRGB and slice-target tests run;
- `nv12` runs where the GPU has the Y′CbCr feature;
- `depth_stencil` still skips (staged);
- no validation report.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 7's counts, with the Vulkan view and NV12 skips gone on Windows, Linux and MoltenVK. Expect no validation report on either Linux render path: the attachment views and the sRGB view attach through both.

- [ ] **Step 6: Commit**

```bash
git commit -m "Vulkan views of mips, slices, planes and family formats; plane copies" -- crates/compushady/src/backend/vulkan
```

---

### Task 9: Vulkan (c): samplers, stencil and depth-stencil formats

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/compute.rs`: `VulkanSampler::new` maps every field; remove `require_legacy_sampler`; the stencil attachment format in `new_graphics`.
- Modify: `crates/compushady/src/backend/vulkan/command_list.rs` and `vulkan/render_pass.rs`: the stencil attachment in passes (dynamic rendering and the render-pass cache).
- Modify: `crates/compushady/src/backend/vulkan/mod.rs`: delete the rest of the staging filter.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 3 `SamplerDesc`; Task 5 `DepthTargetImpl::stencil`; Task 7 `max_anisotropy`.
- Produces: nothing for other tasks.

- [ ] **Step 1: Samplers (`compute.rs`, `VulkanSampler::new`)**

```rust
let address = |m| match m {
    AddressMode::Wrap => vk::SamplerAddressMode::REPEAT,
    AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
    AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    AddressMode::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
};
let anisotropy = desc.anisotropy > 1 && logical.features.sampler_anisotropy != 0;
let info = vk::SamplerCreateInfo::default()
    // existing: mag/min filter and address modes from `address`
    .mipmap_mode(if desc.filter_mip == Filter::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
    .anisotropy_enable(anisotropy)
    .max_anisotropy(if anisotropy { (desc.anisotropy as f32).min(logical.max_anisotropy) } else { 1.0 })
    .compare_enable(desc.compare.is_some())
    .compare_op(desc.compare.map_or(vk::CompareOp::NEVER, vk_compare))
    .min_lod(desc.lod_min)
    .max_lod(if desc.lod_max == f32::MAX { vk::LOD_CLAMP_NONE } else { desc.lod_max })
    .border_color(match desc.border {
        BorderColor::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        BorderColor::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        BorderColor::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
    });
```

`vk_compare` is step 2's `CompareOp` → `vk::CompareOp` map, used by depth state; reuse it (`grep -n "CompareOp::LessEqual" -r crates/compushady/src/backend/vulkan`). Remove `require_legacy_sampler(desc)?`.

- [ ] **Step 2: Stencil in passes and pipelines**

- **Dynamic rendering** (`command_list.rs`, `BeginRender`): when the depth target's format has stencil, set `stencil_attachment` to the same view and layout, with:
  - `load_op`: `CLEAR` for `Load::Clear`, `LOAD` for `Load::Load`, `DONT_CARE` for `Load::DontCare`;
  - `store_op` `STORE`;
  - `clear_value.depth_stencil = { depth, stencil }`.
  
  The depth attachment's clear value carries the same struct.
- **Render-pass cache** (`render_pass.rs`): the attachment description gets `stencil_load_op` and `stencil_store_op` (`STORE`). The cache key includes the stencil load. The clear values carry the stencil.
- **Pipelines:** `PipelineRenderingCreateInfo::stencil_attachment_format(vk)` when `dsv_format` has stencil, and the fallback render pass's attachment format. The stencil test stays disabled (`stencil_test_enable(false)`).

- [ ] **Step 3: Turn the depth-stencil formats on**

Delete the staging filter from `Logical::format_caps`.

- [ ] **Step 4: Quick loop**

```bash
COMPUSHADY_TEST_DEBUG=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test samplers --test views --test formats -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected:
- every sampler test runs;
- `depth_stencil` runs for D32S8, and for D24S8 on NVIDIA and Intel;
- the round-trip size check covers the depth-stencil formats;
- no validation report (the full-aspect barriers are what keep VUID-03320 quiet).

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected:
- Task 8's counts, with the remaining Vulkan skips gone except formats a GPU lacks: ETC2/EAC and ASTC on desktop GPUs, and D24S8 on AMD and MoltenVK;
- both Linux render paths clear the stencil;
- no validation report anywhere.

- [ ] **Step 6: Commit**

```bash
git commit -m "Vulkan samplers, stencil attachments and depth-stencil formats" -- crates/compushady/src/backend/vulkan
```

---

### Task 10: D3D12 (a): formats, caps, creation and block uploads

**Files:**
- Modify: `crates/compushady/src/backend/d3d12/mod.rs`:
  - `dxgi_format` maps the new DXGI formats;
  - `typeless`, `plane_srv_format`, `dsv_format` helpers;
  - `DeviceImpl::format_caps`.
- Modify: `crates/compushady/src/backend/d3d12/resource.rs`:
  - `format_support` (Support1 and Support2), `format_caps`;
  - `new_texture`: typeless resources, flags by caps, explicit states for compressed, planar and depth-stencil, size from `mip0_layout`;
  - `record_copy` footprints in blocks for single-plane formats.
- Modify: `crates/compushady/src/backend/d3d12/command_list.rs`: `uav_capable` reads the resource's flags.
- Test: the full gate.

**Interfaces:**
- Consumes: Tasks 1–5, as Task 7 lists them.
- Produces: `dxgi_format`, `typeless`, `plane_srv_format`, `dsv_format`, `format_support`, for Tasks 11 and 12.

DXGI values, used directly:
- BC: the format's own value (71–99).
- `R11G11B10_FLOAT` 26, `R9G9B9E5_SHAREDEXP` 67, `D24_UNORM_S8_UINT` 45, `D32_FLOAT_S8X24_UINT` 20, `NV12` 103.
- ETC2/EAC and ASTC: `dxgi_format` returns `None`, and `format_caps` reports nothing.

| Texture format | Resource format | DSV | Depth-plane SRV | Stencil-plane SRV |
|---|---|---|---|---|
| `D32_FLOAT` | `R32_TYPELESS` (39), as today | 40 | `R32_FLOAT` (41) | — |
| `D24_UNORM_S8_UINT` | `R24G8_TYPELESS` (44) | 45 | `R24_UNORM_X8_TYPELESS` (46) | `X24_TYPELESS_G8_UINT` (47) |
| `D32_FLOAT_S8X24_UINT` | `R32G8X24_TYPELESS` (19) | 20 | `R32_FLOAT_X8X24_TYPELESS` (21) | `X32_TYPELESS_G8X24_UINT` (22) |

`mutable_format` creates the resource in the family's typeless format:
- `R8G8B8A8_*` 27, `B8G8R8A8_*` 90, `R32_*` 39;
- `BC1_*` 70, `BC2_*` 73, `BC3_*` 76, `BC7_*` 97.

Every family with more than one member has a typeless format, so no `mutable_format` texture is refused here.

- [ ] **Step 1: Formats and caps**

```rust
pub(crate) fn dxgi_format(f: Format) -> Option<DXGI_FORMAT> {
    let v = match f {
        Format::R16_UNORM => 56,
        f if f.pixel_size().is_some() || f.is_bc() || f.is_planar() => f.0 as i32,
        _ => return None, // ETC2/EAC, ASTC, unknown
    };
    Some(DXGI_FORMAT(v))
}

/// The typeless resource format of a mutable or depth texture (None: the format itself).
pub(crate) fn typeless(f: Format, mutable: bool) -> Option<DXGI_FORMAT> {
    let v = match f {
        Format::D32_FLOAT => 39,
        Format::D24_UNORM_S8_UINT => 44,
        Format::D32_FLOAT_S8X24_UINT => 19,
        _ if !mutable => return None,
        f => match f.view_family() {
            28 => 27,
            87 => 90,
            41 => 39,
            71 => 70,
            74 => 73,
            77 => 76,
            98 => 97,
            _ => return None,
        },
    };
    Some(DXGI_FORMAT(v))
}

/// The SRV format of a plane view.
pub(crate) fn plane_srv_format(f: Format, plane: Plane) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match (f, plane) {
        (Format::D32_FLOAT, _) => 41,
        (Format::D24_UNORM_S8_UINT, Plane::Depth) => 46,
        (Format::D24_UNORM_S8_UINT, Plane::Stencil) => 47,
        (Format::D32_FLOAT_S8X24_UINT, Plane::Depth) => 21,
        (Format::D32_FLOAT_S8X24_UINT, Plane::Stencil) => 22,
        (Format::NV12, Plane::Y) => 61,  // R8_UNORM
        (Format::NV12, Plane::Uv) => 49, // R8G8_UNORM
        _ => return None,
    }))
}

/// The DSV format of a depth texture.
pub(crate) fn dsv_format(f: Format) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match f {
        Format::D32_FLOAT => 40,
        Format::D24_UNORM_S8_UINT => 45,
        Format::D32_FLOAT_S8X24_UINT => 20,
        _ => return None,
    }))
}
```

Replace `format_support1` with a function returning both words, and keep a `format_support1` wrapper for its existing callers. The caps of a planar format come from its plane views (spec §5.1): NV12 combines the caps of `R8_UNORM` and `R8G8_UNORM`, gated on NV12 itself being a supported 2D texture format:

```rust
pub(crate) fn format_support(logical: &Logical, format: DXGI_FORMAT) -> (i32, i32) {
    let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    let ok = unsafe { logical.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut data as *mut _ as *mut _, std::mem::size_of_val(&data) as u32) };
    if ok.is_ok() { (data.Support1.0, data.Support2.0) } else { (0, 0) }
}

/// Spec §5.2 from Support1/Support2. Depth-stencil formats sample through their depth-plane
/// SRV format; NV12 reports what both of its plane views can do (spec §5.1).
pub(crate) fn format_caps(logical: &Logical, format: Format) -> FormatCaps {
    let Some(dxgi) = dxgi_format(format) else { return FormatCaps::default() };
    // Staged (plan Tasks 7–18): NV12 waits for plane views and copies, depth-stencil for the
    // stencil clear.
    if format.is_planar() || format.has_stencil() {
        return FormatCaps::default();
    }
    let (s1, s2) = format_support(logical, dxgi);
    if s1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 == 0 {
        return FormatCaps::default();
    }
    if format.is_planar() {
        let (y, uv) = (single_caps(logical, Format::R8_UNORM), single_caps(logical, Format::R8G8_UNORM));
        let sampled = y.sampled && uv.sampled;
        let storage = y.storage && uv.storage;
        return FormatCaps {
            sampled,
            filterable: sampled && y.filterable && uv.filterable,
            storage,
            storage_read_write: storage && y.storage_read_write && uv.storage_read_write,
            copy: sampled,
            ..Default::default()
        };
    }
    let has1 = |s: i32, bit: D3D12_FORMAT_SUPPORT1| s & bit.0 != 0;
    let has2 = |bit: D3D12_FORMAT_SUPPORT2| s2 & bit.0 != 0;
    let read = plane_srv_format(format, Plane::Depth).filter(|_| format.is_depth()).map_or(s1, |f| format_support(logical, f).0);
    let storage = has1(s1, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) && has2(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) && !format.is_depth();
    FormatCaps {
        sampled: has1(read, D3D12_FORMAT_SUPPORT1_SHADER_LOAD),
        filterable: has1(read, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE),
        storage,
        storage_read_write: storage && has2(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD),
        render: has1(s1, D3D12_FORMAT_SUPPORT1_RENDER_TARGET),
        blend: has1(s1, D3D12_FORMAT_SUPPORT1_BLENDABLE),
        depth: has1(s1, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL),
        copy: true,
    }
}

/// The caps of a single-plane format (the plane views of NV12).
fn single_caps(logical: &Logical, format: Format) -> FormatCaps {
    format_caps(logical, format)
}
```

The `DeviceImpl` impl returns `resource::format_caps(&self.logical, format)`. BC is always present on feature level 11+, and the query confirms it. The planar branch is unreachable until Task 11 deletes its half of the staging filter.

- [ ] **Step 2: Texture creation (`new_texture`)**

- **Resource format:** `typeless(desc.format, desc.mutable_format).unwrap_or(dxgi_format(desc.format)?)`. Keep the typed `desc.format` in `D3d12Resource::format` for the default views; for depth that is the plane SRV format, as today for `D32_FLOAT`.
- **Flags:**
  - `ALLOW_UNORDERED_ACCESS` only when `format_caps(..).storage` holds for the format or, with `mutable_format`, for any family member.
  - `ALLOW_RENDER_TARGET` likewise, from `render`.
  - `ALLOW_DEPTH_STENCIL` for depth formats.
  - `ALLOW_SIMULTANEOUS_ACCESS` only for formats that are not compressed, not planar and not depth. Those three set `explicit_states: true`, as `D32_FLOAT` does today.
- **`uav_capable`:** in `d3d12/command_list.rs`, `class()` picks the decay rule from `uav_capable`. Derive it from the resource's own flags (`desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)`, stored on `D3d12Resource` at creation) rather than from the dimension or format, so it agrees with what `new_texture` created.
- **Row pitch and size:** for a non-legacy format, `ResourceInfo { row_pitch, size }` come from `crate::layout::mip0_layout(desc, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)`, not from the `GetCopyableFootprints` total (Global Constraints, the size rule). The footprint total differs for one-row mips, and Python's `Buffer(texture.size)` relies on the rule. Keep `debug_assert_eq!(footprint.Footprint.RowPitch, row_pitch)` for mip 0.

- [ ] **Step 3: Copies in blocks (`record_copy`)**

For single-plane formats (plane copies stay refused until Task 11):
- The placed footprint of the buffer side comes from `GetCopyableFootprints` for the subresource, which is block-aware.
- Add `debug_assert_eq!(footprint.Footprint.RowPitch, plane_layout(&t, mip, Plane::All, 256).row_pitch)`.
- Texture-to-texture boxes are in texels. The core keeps them block-aligned, or ending at the mip edge, as D3D12 requires.

- [ ] **Step 4: Quick loop**

```bash
COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test formats -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected:
- BC and the packed formats run;
- ETC2/EAC and ASTC print `skipped:`;
- NV12 and the depth-stencil formats skip by the staging filter;
- no debug-layer report.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected:
- Task 9's counts, with BC and the packed formats now running on D3D12;
- the Python BC7 test (from Task 20 on) and `compressed_round_trips` both depend on the size rule, which the latter asserts here;
- L and M compile the D3D12-free build unchanged.

- [ ] **Step 6: Commit**

```bash
git commit -m "D3D12 block-compressed and packed formats, caps and typeless resources" -- crates/compushady/src/backend/d3d12
```

---

### Task 11: D3D12 (b): views, plane copies and NV12

**Files:**
- Modify: `crates/compushady/src/backend/d3d12/resource.rs`:
  - `view`, which replaces `mip_view`;
  - `texture_srv_desc`, `texture_uav_desc`, `texture_rtv_desc`, `texture_dsv_desc` from a `ResolvedView`;
  - `record_copy` with planes.
- Modify: `crates/compushady/src/backend/d3d12/command_list.rs`: `begin_render` uses the view's slice (array RTV/DSV).
- Modify: `crates/compushady/src/backend/d3d12/mod.rs`: delete the NV12 half of the staging filter.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 4 `ResolvedView`, `view_info`; Task 10's helpers.
- Produces: the descriptor builders that Task 12's stencil views reuse.

Stencil SRVs put stencil in `.g`. The stencil-plane SRV sets `Shader4ComponentMapping = 6945`, that is `D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(1, 4, 4, 5)`: G into R, then 0, 0, 1. Every backend then reads stencil in `.r`. The spec does not say which channel; this plan settles on `.r`, and the Rust, Python and JS tests rely on it. The default mapping stays `0x1688`.

- [ ] **Step 1: Views (`resource.rs`)**

Replace `mip_view` with `view`, built as `mip_view` builds its `D3d12Resource`, with these changes:
- `info` is `crate::view::view_info(&self.info, v, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)`.
- `footprint` is that of `subresource(v.mips.start, v.slices.start, v.plane_index, mips, slices)`.
- The view field is `Some((v.clone(), this.clone()))`.

The view's `format` field becomes the format its descriptors use:
- `plane_srv_format(parent, v.plane)` for plane views;
- otherwise `dxgi_format(v.format)`.

The descriptor builders read the `ResolvedView`. A whole texture uses the `ResolvedView` from `resolve_view(&t, &ViewDesc::new())`, so one path serves both:
- **SRV:**
  - `Texture2D { MostDetailedMip: mips.start, MipLevels: mips.len(), PlaneSlice: plane_index, ResourceMinLODClamp: 0.0 }`, or `Texture2DArray { .., FirstArraySlice, ArraySize, PlaneSlice }` when `v.array`.
  - 1D and 3D as today, with the mip range.
  - `Shader4ComponentMapping` is 6945 for stencil-plane views and `0x1688` otherwise.
- **UAV:** `Texture2D { MipSlice: mips.start, PlaneSlice }` or `Texture2DArray { MipSlice, FirstArraySlice, ArraySize, PlaneSlice }`.
- **RTV:**
  - a view of one slice of an array texture uses `TEXTURE2DARRAY { MipSlice, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 }`;
  - a non-array texture uses `TEXTURE2D { MipSlice, PlaneSlice: 0 }`.
- **DSV:** `dsv_format` (40, 45 or 20), with `TEXTURE2D { MipSlice }` or `TEXTURE2DARRAY { MipSlice, FirstArraySlice, ArraySize: 1 }`.

`begin_render` builds RTVs and DSVs from the view this way.

- [ ] **Step 2: Plane copies (`record_copy`)**

- Remove Task 2's refusal of non-`All` planes.
- The `D3D12_TEXTURE_COPY_LOCATION` subresource index is `tracker::subresource(mip, slice, plane_index, mips, slices)`, where `plane_index` comes from `t.format.resolve_plane(plane)`. The core never passes `Plane::All` for a multi-plane texture.
- The placed footprint comes from `GetCopyableFootprints` for that subresource. For D24S8 the depth plane copies as 4 bytes per texel and the stencil plane as 1.
- Check `debug_assert_eq!(footprint.Footprint.RowPitch, plane_layout(&t, mip, plane, 256).row_pitch)`.

- [ ] **Step 3: Turn NV12 on**

Delete `format.is_planar() ||` from the staging filter in `format_caps`.

- [ ] **Step 4: Quick loop**

```bash
COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test views --test formats -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected: the view tests and `nv12` run (storage on the planes where Support reports it), `depth_stencil` still skips (staged), and there is no debug-layer report.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 10's counts, with the D3D12 view and NV12 skips gone, and no GPU-based validation report.

- [ ] **Step 6: Commit**

```bash
git commit -m "D3D12 views of mips, slices, planes and family formats; plane copies" -- crates/compushady/src/backend/d3d12
```

---

### Task 12: D3D12 (c): samplers, stencil and depth-stencil formats

**Files:**
- Modify: `crates/compushady/src/backend/d3d12/compute.rs`: `D3d12Sampler::new` maps every field; remove `require_legacy_sampler`; `DSVFormat` for D24S8/D32S8.
- Modify: `crates/compushady/src/backend/d3d12/command_list.rs`: the stencil clear, and discards of the stencil plane.
- Modify: `crates/compushady/src/backend/d3d12/mod.rs`: delete the rest of the staging filter.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 3 `SamplerDesc`; Task 5 `DepthTargetImpl::stencil`; Task 10 `dsv_format`.
- Produces: nothing for other tasks.

- [ ] **Step 1: Samplers (`D3d12Sampler::new`)**

```rust
let reduction = if desc.compare.is_some() { D3D12_FILTER_REDUCTION_TYPE_COMPARISON } else { D3D12_FILTER_REDUCTION_TYPE_STANDARD };
let filter = if desc.anisotropy > 1 {
    if desc.compare.is_some() { D3D12_FILTER_COMPARISON_ANISOTROPIC } else { D3D12_FILTER_ANISOTROPIC }
} else {
    // D3D12_ENCODE_BASIC_FILTER(min, mag, mip, reduction)
    D3D12_FILTER((desc.filter_min as i32) << 4 | (desc.filter_mag as i32) << 2 | (desc.filter_mip as i32) | reduction.0 << 7)
};
let border = match desc.border {
    BorderColor::TransparentBlack => [0.0; 4],
    BorderColor::OpaqueBlack => [0.0, 0.0, 0.0, 1.0],
    BorderColor::OpaqueWhite => [1.0; 4],
};
D3D12_SAMPLER_DESC {
    Filter: filter,
    AddressU: address(desc.address_mode_u), // Border → D3D12_TEXTURE_ADDRESS_MODE_BORDER
    AddressV: address(desc.address_mode_v),
    AddressW: address(desc.address_mode_w),
    MipLODBias: 0.0,
    MaxAnisotropy: desc.anisotropy.clamp(1, 16),
    ComparisonFunc: desc.compare.map_or(D3D12_COMPARISON_FUNC_NEVER, d3d12_compare),
    BorderColor: border,
    MinLOD: desc.lod_min,
    MaxLOD: desc.lod_max,
}
```

`d3d12_compare` is step 2's depth-state map; reuse it. `Filter::Point = 0` and `Linear = 1` match D3D12's filter-type encoding. Remove `require_legacy_sampler(desc)?`.

- [ ] **Step 2: Stencil in passes and pipelines**

- **`begin_render`:** `ClearDepthStencilView(dsv, flags, depth, stencil, None)`, where `flags` is `DEPTH` for a depth `Clear`, plus `STENCIL` for a stencil `Clear(v)`.
- **Discards:** when the stencil is `DontCare` and the format has stencil, also discard the stencil plane's subresource, `tracker::subresource(mip, slice, 1, mips, slices)`. Do it in `begin_render` and, for `store == false`, in `end_render`. The stencil is always stored.
- **PSO:** `DSVFormat = dsv_format(state.dsv_format)` (45 or 20 for depth-stencil). `DepthStencilState.StencilEnable` stays `FALSE`.

- [ ] **Step 3: Turn the depth-stencil formats on**

Delete the staging filter from `format_caps`.

- [ ] **Step 4: Quick loop**

```bash
COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test samplers --test views --test formats -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"
```

Expected: every sampler test runs, `depth_stencil` runs for D24S8 and D32S8, the only `skipped:` lines are ETC2/EAC and ASTC, and there is no debug-layer report.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 11's counts, with the D3D12 sampler and depth-stencil skips gone, and no GPU-based validation report.

- [ ] **Step 6: Commit**

```bash
git commit -m "D3D12 samplers, stencil clears and depth-stencil formats" -- crates/compushady/src/backend/d3d12
```

---

### Task 13: Metal (a): formats, caps, creation and block uploads

**Files:**
- Modify: `crates/compushady/src/backend/metal/mod.rs`: `mtl_format`, and `format_caps`, a conservative table keyed by GPU family.
- Modify: `crates/compushady/src/backend/metal/resource.rs`:
  - `new_texture`: usage by caps, `PixelFormatView`, size from `mip0_layout`;
  - `record_copy` in blocks for single-plane formats.
- Test: the full gate.

**Interfaces:**
- Consumes: Tasks 1–5, as Task 7 lists them.
- Produces: `mtl_format`, for Tasks 14 and 15.

The Metal backend compiles only on the Mac. Edit on Windows, copy the working tree there (Global Constraints) and build there. The quick loop:

```bash
ssh roberta@192.168.173.5 "cd ~/compushady-cmdlist && MTL_DEBUG_LAYER=1 COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=metal cargo test -p compushady --test formats --test views --test samplers -- --nocapture --test-threads=1 2>&1 | grep -E '^test result|skipped|FAILED|panicked'"
```

Format map (`mtl_format`, `MTLPixelFormat::…`):

| compushady | Metal |
|---|---|
| `BC1_UNORM`/`_SRGB` … `BC7_UNORM`/`_SRGB` | `BC1_RGBA`, `BC1_RGBA_sRGB`, `BC2_RGBA`, `BC2_RGBA_sRGB`, `BC3_RGBA`, `BC3_RGBA_sRGB`, `BC4_RUnorm`, `BC4_RSnorm`, `BC5_RGUnorm`, `BC5_RGSnorm`, `BC6H_RGBUfloat`, `BC6H_RGBFloat`, `BC7_RGBAUnorm`, `BC7_RGBAUnorm_sRGB` |
| `ETC2_R8G8B8_*`, `ETC2_R8G8B8A1_*`, `ETC2_R8G8B8A8_*` | `ETC2_RGB8`/`_sRGB`, `ETC2_RGB8A1`/`_sRGB`, `EAC_RGBA8`/`_sRGB` |
| `EAC_R11_*`, `EAC_R11G11_*` | `EAC_R11Unorm`/`Snorm`, `EAC_RG11Unorm`/`Snorm` |
| `ASTC_{W}X{H}_UNORM`, `_UNORM_SRGB`, `_HDR` | `ASTC_{W}x{H}_LDR`, `ASTC_{W}x{H}_sRGB`, `ASTC_{W}x{H}_HDR` (all 14 sizes; the Metal names use a lower-case `x`) |
| `R9G9B9E5_SHAREDEXP`, `R11G11B10_FLOAT` | `RGB9E5Float`, `RG11B10Float` |
| `D24_UNORM_S8_UINT`, `D32_FLOAT_S8X24_UINT` | `Depth24Unorm_Stencil8`, `Depth32Float_Stencil8` |
| `NV12` | none: two textures, `R8Unorm` (w×h) and `RG8Unorm` (w/2×h/2), from Task 14 |

- [ ] **Step 1: Caps (`mod.rs`)**

A conservative table, after Apple's "Metal feature set tables" (pixel format capabilities). Where the tables differ by family and the case is not listed here, report `false`:

```rust
/// Spec §5.2: Metal has no query; this follows Apple's pixel-format capability tables,
/// conservatively (a capability Metal grants only on some families is reported only there).
pub(crate) fn format_caps(device: &ProtocolObject<dyn MTLDevice>, format: Format) -> FormatCaps {
    // Staged (plan Tasks 7–18): NV12 waits for plane views and copies, depth-stencil for the
    // stencil attachment.
    if format.is_planar() || format.has_stencil() {
        return FormatCaps::default();
    }
    let apple7 = device.supportsFamily(MTLGPUFamily::Apple7);
    let mac2 = device.supportsFamily(MTLGPUFamily::Mac2);
    let sampled = |filterable| FormatCaps { sampled: true, filterable, copy: true, ..Default::default() };
    match format {
        f if f.is_bc() => {
            if device.supportsBCTextureCompression() { sampled(true) } else { FormatCaps::default() }
        }
        f if f.is_compressed() => {
            // ETC2/EAC, ASTC LDR and HDR
            if apple7 { sampled(true) } else { FormatCaps::default() }
        }
        Format::R9G9B9E5_SHAREDEXP => FormatCaps { render: apple7, blend: apple7, ..sampled(true) },
        Format::R11G11B10_FLOAT => FormatCaps { render: true, blend: true, ..sampled(true) },
        Format::D32_FLOAT_S8X24_UINT => FormatCaps { depth: true, ..sampled(false) },
        Format::D24_UNORM_S8_UINT => {
            if mac2 && device.isDepth24Stencil8PixelFormatSupported() { FormatCaps { depth: true, ..sampled(false) } } else { FormatCaps::default() }
        }
        // the plane textures, R8Unorm and RG8Unorm: sampled, filtered, written everywhere
        Format::NV12 => FormatCaps { storage: true, ..sampled(true) },
        f => legacy_caps(f),
    }
}
```

The `DeviceImpl` impl returns this. `legacy_caps` keeps describing the existing formats. The NV12 and depth-stencil arms are unreachable until Tasks 14 and 15 delete their halves of the staging filter.

- [ ] **Step 2: Texture creation (`new_texture`)**

- **Usage:** `ShaderRead`; `ShaderWrite` when `caps.storage`; `RenderTarget` when `caps.render || caps.depth`.
- **`PixelFormatView`:** add it with `mutable_format`, and for depth-stencil formats, since their plane views change the pixel format (Task 14).
- **Row pitch and size:** for non-legacy formats they come from `crate::layout::mip0_layout(desc, 1)` (Global Constraints, the size rule).

- [ ] **Step 3: Copies in blocks (`record_copy`)**

Buffer↔texture uses `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:` (and the texture-to-buffer twin). Let `l = plane_layout(&t, mip, Plane::All, 1)`:
- `sourceBytesPerRow = l.row_pitch`, one row of blocks;
- `sourceBytesPerImage`: `0` for 1D and 2D textures, including each slice of an array (Metal reads it only for 3D), and `l.row_pitch * l.blocks_high` for 3D;
- `sourceSize = (l.width, l.height, depth)` in texels; Metal accepts the edge blocks of a tail mip;
- `options` empty (depth-stencil blit options come in Task 15).

Texture-to-texture copies pass the texel extent. The blit encoder follows the existing untracked-resource fence rules (`untracked`). Plane copies stay refused until Task 14.

- [ ] **Step 4: Quick loop**

Run the quick loop above. Expected on an M2: BC, ETC2/EAC, ASTC LDR and HDR and the packed formats run; NV12 and the depth-stencil formats skip by the staging filter; no Metal validation message.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 12's counts, with the compressed and packed formats now running on Metal. W and L build without the Metal backend, unchanged.

- [ ] **Step 6: Commit**

```bash
git commit -m "Metal compressed and packed formats, caps and block uploads" -- crates/compushady/src/backend/metal
```

---

### Task 14: Metal (b): views, plane copies and NV12

**Files:**
- Modify: `crates/compushady/src/backend/metal/mod.rs`: `mtl_plane_format`; delete the NV12 half of the staging filter.
- Modify: `crates/compushady/src/backend/metal/resource.rs`:
  - `MetalResource` gains `uv: Option<Retained<ProtocolObject<dyn MTLTexture>>>`, the NV12 chroma texture;
  - `new_texture` creates NV12 as two textures;
  - `view`, which replaces `mip_view`;
  - `record_copy` with planes and depth-stencil blit options.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 4 `ResolvedView`, `view_info`; Task 13 `mtl_format`.
- Produces: `mtl_plane_format`, for Task 15.

`mtl_plane_format(format, plane)` gives the view format of a plane:

| Texture | Depth plane | Stencil plane |
|---|---|---|
| `D24_UNORM_S8_UINT` | `Depth24Unorm_Stencil8` | `X24_Stencil8` |
| `D32_FLOAT_S8X24_UINT` | `Depth32Float_Stencil8` | `X32_Stencil8` |
| `NV12` | Y: `R8Unorm` | UV: `RG8Unorm` |

A depth view keeps the texture's own pixel format. Metal does not allow `Depth32Float` as a view of a `Depth32Float_Stencil8` texture, and sampling a depth-stencil format reads its depth. Only the stencil view changes the pixel format, to the `X*_Stencil8` formats, which Metal allows under `PixelFormatView`.

- [ ] **Step 1: NV12 as two textures (`new_texture`)**

Create the `R8Unorm` texture at w×h in `texture` and the `RG8Unorm` texture at w/2×h/2 in `uv`, both with the NV12 usage. One resource holds both, so one tracker key covers them. Their planes are subresources 0 and 1 (Task 5). Metal barriers are per resource, so the planes don't wait on each other there anyway.

- [ ] **Step 2: Views (`view`)**

```rust
    fn view(&self, this: &Arc<dyn ResourceImpl>, v: &ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let t = self.info.texture.ok_or_else(|| Error::Value("views are views of textures".into()))?;
        // An NV12 plane is its own texture.
        let source = if v.plane == Plane::Uv { self.uv.as_ref() } else { self.texture.as_ref() }.ok_or_else(|| Error::Value("views are views of textures".into()))?;
        let format = mtl_plane_format(t.format, v.plane).or_else(|| mtl_format(v.format)).ok_or_else(|| Error::Value("invalid view format".into()))?;
        let texture_type = match (t.dimension, v.array) {
            (TextureDimension::D1, false) => MTLTextureType::Type1D,
            (TextureDimension::D1, true) => MTLTextureType::Type1DArray,
            (TextureDimension::D2, false) => MTLTextureType::Type2D,
            (TextureDimension::D2, true) => MTLTextureType::Type2DArray,
            (TextureDimension::D3, _) => MTLTextureType::Type3D,
        };
        let levels = NSRange::new(v.mips.start as usize, v.mips.len());
        let slices = NSRange::new(v.slices.start as usize, v.slices.len());
        let view = unsafe { source.newTextureViewWithPixelFormat_textureType_levels_slices(format, texture_type, levels, slices) }
            .ok_or_else(|| Error::Backend("unable to create a Metal texture view".into()))?;
        Ok(Arc::new(MetalResource {
            gpu: self.gpu.clone(),
            buffer: None,
            texture: Some(view),
            uv: None,
            info: crate::view::view_info(&self.info, v, 1),
            _heap: None,
            view_of: Some((v.clone(), this.clone())),
            untracked: self.untracked,
        }))
    }
```

Match the existing `MetalResource` fields exactly (`grep -n "pub struct MetalResource" -A14 crates/compushady/src/backend/metal/resource.rs`), keeping what `mip_view` sets today for those not listed here. For NV12 plane views the `source` is the plane texture, and its levels and slices are `0..1`.

- [ ] **Step 3: Plane copies (`record_copy`)**

- Remove Task 2's refusal of non-`All` planes; `l = plane_layout(&t, mip, plane, 1)`.
- The texture is `uv` for `Plane::Uv`, and `texture` otherwise.
- `options`: `MTLBlitOption::DepthFromDepthStencil` for `Plane::Depth` and `StencilFromDepthStencil` for `Plane::Stencil` of a depth-stencil format, empty otherwise.

- [ ] **Step 4: Turn NV12 on**

Delete `format.is_planar() ||` from the staging filter in `format_caps`.

- [ ] **Step 5: Quick loop**

Run Task 13's quick loop. Expected: the view tests and `nv12` run, `depth_stencil` still skips (staged), and there is no Metal validation message.

- [ ] **Step 6: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 13's counts, with the Metal view and NV12 skips gone.

- [ ] **Step 7: Commit**

```bash
git commit -m "Metal views, NV12 planes and plane copies" -- crates/compushady/src/backend/metal
```

---

### Task 15: Metal (c): samplers, stencil and depth-stencil formats

**Files:**
- Modify: `crates/compushady/src/backend/metal/compute.rs`: `MetalSampler::new` maps every field; remove `require_legacy_sampler`.
- Modify: `crates/compushady/src/backend/metal/command_list.rs`: the stencil attachment in the pass descriptor.
- Modify: `crates/compushady/src/backend/metal/rasterizer.rs`: `setStencilAttachmentPixelFormat` for D24S8/D32S8.
- Modify: `crates/compushady/src/backend/metal/mod.rs`: delete the rest of the staging filter.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 3 `SamplerDesc`; Task 5 `DepthTargetImpl::stencil`.
- Produces: nothing for other tasks.

- [ ] **Step 1: Samplers (`MetalSampler::new`)**

- `setMipFilter(if filter_mip == Linear { MTLSamplerMipFilter::Linear } else { MTLSamplerMipFilter::Nearest })`. Today's default sets `Nearest` already; check that `filter_mip: Point` keeps it.
- `setMaxAnisotropy(desc.anisotropy.clamp(1, 16) as usize)`.
- `setCompareFunction(..)` when `compare` is set, with the depth-state map.
- `setLodMinClamp(desc.lod_min)`, `setLodMaxClamp(desc.lod_max)`.
- `AddressMode::Border` → `MTLSamplerAddressMode::ClampToBorderColor`, with `setBorderColor` → `TransparentBlack`/`OpaqueBlack`/`OpaqueWhite`.

Remove `require_legacy_sampler(desc)?`.

- [ ] **Step 2: Stencil in passes and pipelines**

- **Pass** (`command_list.rs`, near `rpd.depthAttachment()`): when the depth target's format has stencil, set `rpd.stencilAttachment()`:
  - the same texture;
  - `loadAction` `Clear`/`Load`/`DontCare`, with `setClearStencil(v as u32)`;
  - `storeAction` `Store`.
- **Pipeline** (`rasterizer.rs`): `pd.setStencilAttachmentPixelFormat(d)` next to `setDepthAttachmentPixelFormat(d)` when `dsv_format` has stencil. The depth-stencil state cache keeps the stencil test off.

- [ ] **Step 3: Turn the depth-stencil formats on**

Delete the staging filter from `format_caps`.

- [ ] **Step 4: Quick loop**

Run Task 13's quick loop. Expected on an M2: every sampler test runs, `depth_stencil` runs for D32S8, and the only `skipped:` line is D24S8 (Apple silicon lacks it). No Metal validation message.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 14's counts, with the Metal sampler and D32S8 skips gone.

- [ ] **Step 6: Commit**

```bash
git commit -m "Metal samplers, stencil attachments and depth-stencil formats" -- crates/compushady/src/backend/metal
```

---

### Task 16: wgpu (a): formats, caps, creation and block uploads

**Files:**
- Modify: `crates/compushady/src/backend/wgpu/mod.rs`:
  - `wgpu_format`;
  - the wanted features in `open`;
  - `format_caps`;
  - `new_texture` (size from `mip0_layout`, `view_formats`);
  - `record_copy` in rows of blocks, with edge extents, for single-plane formats.
- Test: the full gate.

**Interfaces:**
- Consumes: Tasks 1–5, as Task 7 lists them.
- Produces: `wgpu_format`, for Tasks 17 and 18.

Format map (`wgpu::TextureFormat::…`):

| compushady | wgpu |
|---|---|
| `BC1_UNORM`/`_SRGB` … `BC7_UNORM`/`_SRGB` | `Bc1RgbaUnorm`, `Bc1RgbaUnormSrgb`, `Bc2RgbaUnorm`, `Bc2RgbaUnormSrgb`, `Bc3RgbaUnorm`, `Bc3RgbaUnormSrgb`, `Bc4RUnorm`, `Bc4RSnorm`, `Bc5RgUnorm`, `Bc5RgSnorm`, `Bc6hRgbUfloat`, `Bc6hRgbFloat`, `Bc7RgbaUnorm`, `Bc7RgbaUnormSrgb` |
| `ETC2_R8G8B8_*`, `ETC2_R8G8B8A1_*`, `ETC2_R8G8B8A8_*` | `Etc2Rgb8Unorm`/`Srgb`, `Etc2Rgb8A1Unorm`/`Srgb`, `Etc2Rgba8Unorm`/`Srgb` |
| `EAC_R11_*`, `EAC_R11G11_*` | `EacR11Unorm`/`Snorm`, `EacRg11Unorm`/`Snorm` |
| `ASTC_{W}X{H}_UNORM`, `_UNORM_SRGB`, `_HDR` | `Astc { block: AstcBlock::B{W}x{H}, channel: AstcChannel::Unorm / UnormSrgb / Hdr }` |
| `R9G9B9E5_SHAREDEXP`, `R11G11B10_FLOAT` | `Rgb9e5Ufloat`, `Rg11b10Ufloat` |
| `D32_FLOAT_S8X24_UINT` | `Depth32FloatStencil8` |
| `D24_UNORM_S8_UINT`, `NV12` | none: always `Unsupported` (Global Constraints) |

For ASTC, compute the block from the table index: `i = (f.0 - 0x1100) / 4` indexes `[B4x4, B5x4, B5x5, B6x5, B6x6, B8x5, B8x6, B8x8, B10x5, B10x6, B10x8, B10x10, B12x10, B12x12]`, and `f.0 % 4` picks the channel.

On Windows the gate runs wgpu over both DX12 and Vulkan with `WGPU_BACKEND`. If the backend does not read it, check how `instance(options)` picks backends (`grep -n "fn instance" crates/compushady/src/backend/wgpu/mod.rs`) and fix that first, in this task. The quick loop:

```bash
for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=wgpu CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test formats --test views --test samplers -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|skipped|FAILED|panicked"; done
```

- [ ] **Step 1: Features and caps**

- **Features:** add `TEXTURE_COMPRESSION_BC`, `TEXTURE_COMPRESSION_ETC2`, `TEXTURE_COMPRESSION_ASTC`, `TEXTURE_COMPRESSION_ASTC_HDR` and `RG11B10UFLOAT_RENDERABLE` to `wanted` in `open`, which already intersects with `adapter.features()`.
- **Caps:**

```rust
    /// Spec §5.2: wgpu's format features, if the device enabled the format's feature.
    fn format_caps(&self, format: Format) -> FormatCaps {
        // Staged (plan Tasks 7–18): depth-stencil waits for stencil ops (NV12 has no wgpu format).
        if format.is_planar() || format.has_stencil() {
            return FormatCaps::default();
        }
        let Some(f) = wgpu_format(format) else { return FormatCaps::default() };
        if !self.device.features().contains(f.required_features()) {
            return FormatCaps::default();
        }
        let ff = self.format_features(f);
        let u = ff.allowed_usages;
        let depth = format.is_depth();
        FormatCaps {
            sampled: u.contains(wgpu::TextureUsages::TEXTURE_BINDING),
            filterable: ff.flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE),
            storage: u.contains(wgpu::TextureUsages::STORAGE_BINDING) && !depth,
            storage_read_write: ff.flags.contains(wgpu::TextureFormatFeatureFlags::STORAGE_READ_WRITE) && !depth,
            render: u.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) && !depth,
            blend: ff.flags.contains(wgpu::TextureFormatFeatureFlags::BLENDABLE),
            depth: u.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) && depth,
            copy: u.contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST),
        }
    }
```

`format_features` is the existing helper on the GPU object. The method goes wherever `DeviceImpl` reaches it (`self.gpu()?` or similar; follow `create_texture`'s access). `format_caps` can't return an error, so a device that has no GPU yet returns `FormatCaps::default()`.

- [ ] **Step 2: Texture creation (`new_texture`)**

- Usage from `allowed_usages`, as today. Depth formats never get `STORAGE_BINDING`.
- Row pitch and size for non-legacy formats come from `crate::layout::mip0_layout(desc, 256)` (Global Constraints, the size rule).
- `view_formats`: with `mutable_format`, `&[twin]`, where `twin = f.add_srgb_suffix()` for a UNORM format or `f.remove_srgb_suffix()` for an sRGB one (`twin != f`); otherwise `&[]`.

- [ ] **Step 3: Copies in blocks (`record_copy`)**

For `Plane::All` (plane copies stay refused until Task 17), with `l = plane_layout(&t, mip, Plane::All, 256)`:
- `TexelCopyBufferLayout { offset, bytes_per_row: Some(l.row_pitch), rows_per_image: Some(l.blocks_high) }`.
- The copy size is `(l.width, l.height, depth)`. wgpu wants whole blocks at the edges, so round it up to the physical size: `let (bw, bh) = f.block_extent(); let w = l.width.next_multiple_of(bw);` and the same for the height.
- Texture-to-texture: round `extent` up to whole blocks only where the region ends at the mip's edge on both sides (the core guarantees this), and clamp to each mip's physical size.
- The existing "format mismatch" staging path stays for the legacy formats that use it.

- [ ] **Step 4: Quick loop**

Run the quick loop above. Expected: BC and the packed formats run on both wgpu backends on this machine; ETC2/EAC and ASTC skip unless the adapter has them; D24S8 and NV12 skip (no wgpu format); D32S8 skips by the staging filter.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 15's counts, with the compressed and packed formats now running on wgpu (on the Mac, ETC2/EAC and ASTC too). Python on wgpu (L and M) is unchanged.

- [ ] **Step 6: Commit**

```bash
git commit -m "wgpu compressed and packed formats, caps and block uploads" -- crates/compushady/src/backend/wgpu
```

---

### Task 17: wgpu (b): views and plane copies

**Files:**
- Modify: `crates/compushady/src/backend/wgpu/mod.rs`:
  - `view`, which replaces `mip_view`;
  - `record_copy` aspects;
  - delete the NV12 half of the staging filter.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 4 `ResolvedView`, `view_info`; Task 16 `wgpu_format`.
- Produces: the plane aspects that Task 18's D32S8 relies on.

NV12 has no wgpu format, so it stays `Unsupported` after this task. The plane code is still written here, so that Task 18 only turns D32S8 on.

- [ ] **Step 1: Views (`view`)**

`view` replaces `mip_view`. It builds a `wgpu::TextureViewDescriptor` with:
- `format: Some(wgpu_format(v.format)?)`. For a plane view use `Some(wgpu_format(texture)?.aspect_specific_format(aspect)?)`: wgpu 30's `aspect_specific_format` gives `Depth32Float` / `Stencil8`.
- `dimension`: `D2` or `D2Array` from `v.array` (`D1`/`D3` as today).
- `aspect`: `DepthOnly` for `Plane::Depth` of D32S8, `StencilOnly` for `Plane::Stencil`, `All` otherwise.
- `base_mip_level: v.mips.start`, `mip_level_count: Some(v.mips.len() as u32)`, `base_array_layer: v.slices.start`, `array_layer_count: Some(v.slices.len() as u32)`.

When `v.format` differs from the texture's format and is not its sRGB twin, return `Error::Unsupported(format!("wgpu views can only switch to the sRGB twin ({:?} asked)", v.format))`.

`info` is `view_info(&self.info, v, 256)`, and the view field is `Some((v.clone(), this.clone()))`.

- [ ] **Step 2: Plane copies (`record_copy`)**

- Remove Task 2's refusal of non-`All` planes.
- `TexelCopyTextureInfo { aspect }` comes from the plane: `DepthOnly`/`StencilOnly`/`All`.
- `l = plane_layout(&t, mip, plane, 256)`; the rest is Task 16's code.

- [ ] **Step 3: Drop the NV12 half of the staging filter**

Delete `format.is_planar() ||` from the staging filter. `wgpu_format(NV12)` is `None`, so NV12 stays unsupported.

- [ ] **Step 4: Quick loop**

Run Task 16's quick loop. Expected: the mip, slice and sRGB-twin view tests run; the family-format view case prints `skipped:` with the wgpu reason; D32S8 still skips (staged).

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 16's counts, with the wgpu view skips gone except the family-format case.

- [ ] **Step 6: Commit**

```bash
git commit -m "wgpu views of mips, slices, planes and sRGB twins; plane copies" -- crates/compushady/src/backend/wgpu
```

---

### Task 18: wgpu (c): samplers, stencil, D32S8, and retiring the fallbacks

**Files:**
- Modify: `crates/compushady/src/backend/wgpu/mod.rs`: the `DEPTH32FLOAT_STENCIL8` and `ADDRESS_MODE_CLAMP_TO_BORDER` features; `check_plane_copy`; `create_sampler`; delete the rest of the staging filter.
- Modify: `crates/compushady/src/backend/wgpu/command_list.rs`: stencil ops in passes, and the pipeline's `depth_stencil` format.
- Modify: `crates/compushady/src/backend/mod.rs`: remove `ResourceImpl::mip_view` and the fallback body of `ResourceImpl::view` (it becomes `Err(Unsupported)` for backends with no textures). Remove `require_legacy_sampler`, which no backend calls any more.
- Test: the full gate.

**Interfaces:**
- Consumes: Task 3 `SamplerDesc`; Task 5 `DepthTargetImpl::stencil`; Tasks 9, 12 and 15, which removed the other backends' calls to `require_legacy_sampler` and overrode `view`.
- Produces: the trait without `mip_view`. `Resource::mip_view` (lib.rs) already goes through `view` (Task 4).

- [ ] **Step 1: Features and the D32S8 plane rule**

Add `DEPTH32FLOAT_STENCIL8` and `ADDRESS_MODE_CLAMP_TO_BORDER` to `wanted` in `open`. Then:

```rust
    fn check_plane_copy(&self, format: Format, plane: Plane, into_texture: bool) -> Result<()> {
        if format == Format::D32_FLOAT_S8X24_UINT && plane == Plane::Depth && into_texture {
            return Err(Error::Unsupported("wgpu cannot upload the depth plane of D32_FLOAT_S8X24_UINT (WebGPU forbids copies into Depth32Float aspects)".into()));
        }
        Ok(())
    }
```

- [ ] **Step 2: Samplers (`create_sampler`)**

```rust
let address = |m| match m {
    AddressMode::Wrap => wgpu::AddressMode::Repeat,
    AddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
    AddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
    AddressMode::Border => wgpu::AddressMode::ClampToBorder,
};
let border = [desc.address_mode_u, desc.address_mode_v, desc.address_mode_w].contains(&AddressMode::Border);
if border && !gpu.device.features().contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER) {
    return Err(Error::Unsupported("border colours on this wgpu adapter (no ADDRESS_MODE_CLAMP_TO_BORDER)".into()));
}
let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
    // existing: label, address modes (now from `address`), mag/min filters
    mipmap_filter: if desc.filter_mip == Filter::Linear { wgpu::MipmapFilterMode::Linear } else { wgpu::MipmapFilterMode::Nearest },
    lod_min_clamp: desc.lod_min,
    lod_max_clamp: if desc.lod_max == f32::MAX { 32.0 } else { desc.lod_max },
    compare: desc.compare.map(wgpu_compare),
    anisotropy_clamp: desc.anisotropy.clamp(1, 16) as u16,
    border_color: border.then_some(match desc.border {
        BorderColor::TransparentBlack => wgpu::SamplerBorderColor::TransparentBlack,
        BorderColor::OpaqueBlack => wgpu::SamplerBorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite => wgpu::SamplerBorderColor::OpaqueWhite,
    }),
});
```

- `lod_max_clamp: 32.0` is wgpu's default, and above any real mip count. Keep the value today's code uses for the default if it differs.
- `wgpu_compare` is the depth-state map.
- `WgpuSampler { filtering }` must be false for comparison samplers if `reflect()` matches on it. Check how `filtering` feeds `SamplerBindingType`, and set `Comparison` for a sampler with `compare`.

- [ ] **Step 3: Stencil in passes and pipelines (`command_list.rs`)**

- For a `Depth32FloatStencil8` target, `stencil_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store })`. `load` is `LoadOp::Clear(v as u32)` for `Clear(v)`, `LoadOp::Load` for `Load`, and `LoadOp::Clear(0)` for `DontCare`, since wgpu has no don't-care.
- Depth-only formats keep `stencil_ops: None`.
- The pipeline's `DepthStencilState { format }` is `Depth32FloatStencil8` for that `dsv_format`, with `stencil: Default::default()`.

- [ ] **Step 4: Turn D32S8 on**

Delete the staging filter from `format_caps`.

- [ ] **Step 5: Retire the fallbacks (`backend/mod.rs`)**

Every backend now overrides `view` and maps every sampler field:
- Delete `ResourceImpl::mip_view`.
- Make the default `view` return `Err(Unsupported("views on this backend"))`.
- Delete `require_legacy_sampler`.

`grep -rn "mip_view\|require_legacy_sampler" crates/compushady/src` must list only `Resource::mip_view` in `lib.rs` and the C/Python/JS front ends.

- [ ] **Step 6: Quick loop**

Run Task 16's quick loop. Expected: all pass. The `skipped:` lines on wgpu are:
- D24S8 and NV12 (no wgpu format);
- the D32S8 depth-plane upload;
- families the adapter lacks;
- border colours where the adapter lacks `ADDRESS_MODE_CLAMP_TO_BORDER`;
- the family-format view case.

`depth_stencil` uploads nothing into the depth plane; it reads it back, which wgpu allows.

- [ ] **Step 7: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Step 5 touched every backend's trait, so every backend's whole suite matters here, not only wgpu's. Expected: Task 17's counts, with the wgpu sampler and D32S8 skips gone except those listed in Step 6.

- [ ] **Step 8: Commit**

```bash
git commit -m "wgpu samplers, stencil and D32S8; drop the view and sampler fallbacks" -- crates/compushady/src/backend
```

---

### Task 19: C API

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`:
  - `CompushadyTextureDesc` + `compushady_device_create_texture2`;
  - `CompushadySamplerDesc` + `compushady_device_create_sampler2`;
  - `CompushadyViewDesc` + `compushady_texture_view`;
  - `CompushadyFormatCaps` + `compushady_device_format_caps`;
  - `CompushadySubresourceLayout` + `compushady_texture_plane_layout`;
  - `CompushadyCopyRegion` gains `src_plane`/`dst_plane`; the existing `copy_region` helper reads them and returns a `Result`, and the two inline conversions use it;
  - `CompushadyDepthTarget` gains `stencil_load`/`stencil_clear`.

  `compushady_device_create_texture` and `compushady_device_create_sampler` stay, as wrappers (ruling R2).
- Modify: `python/compushady/_native.py`, the ABI only: `_CopyRegion` and `_DepthTarget` gain the new fields, and the existing depth target passes `stencil_load = 2`. Task 20 adds the rest of the Python side.
- Create: `test/test_capi.py`, which calls the new C functions through ctypes.
- Test: `test/test_capi.py`, then the full gate.

**Interfaces:**
- Consumes:
  - Task 1 `Plane::from_u32`;
  - Task 2 `TextureDesc::mutable_format`, `CopyRegion::{src_plane, dst_plane}`, `Resource::plane_layout`, `SubresourceLayout`;
  - Task 3 `SamplerDesc`, `BorderColor`, `AddressMode::Border`;
  - Task 4 `ViewDesc`, `FormatCaps`, `Device::format_caps`, `Resource::view`;
  - Task 5 `DepthTarget::stencil`, and the core rule of spec §10.1: a stencil `Load` or `Clear` on a depth-only target is `Error::Value`.
- Produces (C, every struct `#[repr(C)]`, all fields `u32` unless noted), for Task 20:

```c
struct CompushadyTextureDesc { dimension, width, height, depth, slices, mips, format, sparse, mutable_format; };
int compushady_device_create_texture2(device, const CompushadyTextureDesc*, heap, uint64 heap_offset, CompushadyResource** out);
struct CompushadySamplerDesc { address_mode_u, address_mode_v, address_mode_w, filter_min, filter_mag, filter_mip,
                               anisotropy, compare_enable, compare, float lod_min, float lod_max, border; };
int compushady_device_create_sampler2(device, const CompushadySamplerDesc*, CompushadySampler** out);
struct CompushadyViewDesc { mip_start, mip_count /*0: to the end*/, slice_start, slice_count /*0: to the end*/,
                            format /*0: the texture's*/, plane /*PLANE_*/, array /*0 auto, 1 array, 2 not an array*/; };
int compushady_texture_view(resource, const CompushadyViewDesc* /*NULL: the whole texture*/, CompushadyResource** out);
struct CompushadyFormatCaps { sampled, filterable, storage, storage_read_write, render, blend, depth, copy; };
int compushady_device_format_caps(device, uint32 format, CompushadyFormatCaps* out);
struct CompushadySubresourceLayout { width, height, blocks_wide, blocks_high, block_size, row_pitch; uint64 size; };
int compushady_texture_plane_layout(resource, uint32 mip, uint32 plane, CompushadySubresourceLayout* out);
// CompushadyCopyRegion: ..., dst_mip, src_plane, dst_plane
// CompushadyDepthTarget: view, load, clear, store, stencil_load /*0 Load, 1 Clear, 2 DontCare: depth-only targets set 2*/, stencil_clear
```

The C API's structs grow in place: `CompushadyCopyRegion` and `CompushadyDepthTarget` gain fields at the end, with no versioned twin. That is allowed because the renamed C API has not been released (ruling R2). The C API is not tested by any Rust test; `test/test_capi.py` drives it through ctypes.

- [ ] **Step 1: Write the failing ctypes test**

`test/test_capi.py` declares its own copies of the new structs, so it tests the C ABI before Task 20 wraps it:

```python
"""The new C API through ctypes, before the Python layer wraps it."""
import ctypes
import unittest

import compushady
import compushady.config
from compushady import Buffer, HEAP_UPLOAD, Texture2D, _native
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM

compushady.config.set_debug(True)

_lib = _native._lib
_u32 = ctypes.c_uint32
_vp = ctypes.c_void_p
ERROR_SAMPLER, ERROR_VALUE, ERROR_UNSUPPORTED = 5, 7, 8
FLT_MAX = 3.4028234663852886e38


class TextureDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("dimension", "width", "height", "depth", "slices", "mips", "format", "sparse", "mutable_format")]


class SamplerDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("address_mode_u", "address_mode_v", "address_mode_w", "filter_min", "filter_mag", "filter_mip", "anisotropy", "compare_enable", "compare")] + [
        ("lod_min", ctypes.c_float),
        ("lod_max", ctypes.c_float),
        ("border", _u32),
    ]


class ViewDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("mip_start", "mip_count", "slice_start", "slice_count", "format", "plane", "array")]


class FormatCaps(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("sampled", "filterable", "storage", "storage_read_write", "render", "blend", "depth", "copy")]


class SubresourceLayout(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("width", "height", "blocks_wide", "blocks_high", "block_size", "row_pitch")] + [("size", ctypes.c_uint64)]


class DepthTarget(ctypes.Structure):
    _fields_ = [("view", _vp), ("load", _u32), ("clear", ctypes.c_float), ("store", _u32), ("stencil_load", _u32), ("stencil_clear", _u32)]


class RenderPassDesc(ctypes.Structure):
    _fields_ = [("color", _vp), ("color_count", _u32), ("depth", ctypes.POINTER(DepthTarget))]


_out = ctypes.POINTER(_vp)
for name, args in (
    ("compushady_device_create_texture2", [_vp, ctypes.POINTER(TextureDesc), _vp, ctypes.c_uint64, _out]),
    ("compushady_device_create_sampler2", [_vp, ctypes.POINTER(SamplerDesc), _out]),
    ("compushady_texture_view", [_vp, ctypes.POINTER(ViewDesc), _out]),
    ("compushady_device_format_caps", [_vp, _u32, ctypes.POINTER(FormatCaps)]),
    ("compushady_texture_plane_layout", [_vp, _u32, _u32, ctypes.POINTER(SubresourceLayout)]),
):
    getattr(_lib, name).argtypes = args
    getattr(_lib, name).restype = ctypes.c_int32


def validation_reports():
    """The filters of the Rust clean() helper (Global Constraints)."""

    def simultaneous_uav(m):
        return "Incompatible texture barrier layout" in m and "Binding Type In Descriptor: UAV" in m and "Layout: D3D12_BARRIER_LAYOUT_COMMON" in m

    def hazard(m):
        return not simultaneous_uav(m) and ("SYNC-HAZARD" in m or m.startswith("D3D12 ERROR") or m.startswith("D3D12 CORRUPTION") or "ResourceBarrier" in m or "RESOURCE_BARRIER" in m)

    messages = compushady.get_current_device().get_debug_messages()
    return [m for m in messages if (hazard(m) or "VUID-" in m) and "VUID-VkWriteDescriptorSet-dstSet-04611" not in m]


def call(fn, *args):
    """(error code, handle) of a C function that returns a handle through its last argument."""
    out = _vp()
    return fn(*args, ctypes.byref(out)), out


class CApiTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        validation_reports()  # drop what earlier modules left

    def tearDown(self):
        self.assertEqual(validation_reports(), [])

    def texture2(self, desc):
        code, handle = call(_lib.compushady_device_create_texture2, self.device, ctypes.byref(desc), None, 0)
        if code == 0:
            self.addCleanup(_lib.compushady_resource_free, handle)
        return code, handle

    def test_format_caps(self):
        caps = FormatCaps()
        self.assertEqual(_lib.compushady_device_format_caps(self.device, R8G8B8A8_UNORM, ctypes.byref(caps)), 0)
        self.assertTrue(caps.sampled and caps.copy)
        unknown = FormatCaps(*([7] * 8))
        self.assertEqual(_lib.compushady_device_format_caps(self.device, 0xFFFF, ctypes.byref(unknown)), 0)
        self.assertEqual([getattr(unknown, n) for n, _ in FormatCaps._fields_], [0] * 8)

    def test_texture2_views_and_layouts(self):
        code, t = self.texture2(TextureDesc(2, 8, 8, 1, 1, 2, R8G8B8A8_UNORM, 0, 0))
        self.assertEqual(code, 0)
        self.assertEqual(self.texture2(TextureDesc(4, 8, 8, 1, 1, 1, R8G8B8A8_UNORM, 0, 0))[0], ERROR_VALUE)
        layout = SubresourceLayout()
        self.assertEqual(_lib.compushady_texture_plane_layout(t, 1, 0, ctypes.byref(layout)), 0)
        self.assertEqual((layout.width, layout.height, layout.blocks_wide, layout.blocks_high, layout.block_size), (4, 4, 4, 4, 4))
        self.assertGreaterEqual(layout.size, layout.row_pitch * 3 + 16)
        self.assertEqual(_lib.compushady_texture_plane_layout(t, 0, 9, ctypes.byref(layout)), ERROR_VALUE)
        for desc in (None, ctypes.byref(ViewDesc(1, 1, 0, 0, 0, 0, 0))):
            code, view = call(_lib.compushady_texture_view, t, desc)
            if code == ERROR_UNSUPPORTED:
                self.skipTest("views on {0}".format(self.device.backend))
            self.assertEqual(code, 0)
            _lib.compushady_resource_free(view)
        self.assertEqual(call(_lib.compushady_texture_view, t, ctypes.byref(ViewDesc(0, 0, 0, 0, 0, 9, 0)))[0], ERROR_VALUE)
        self.assertEqual(call(_lib.compushady_texture_view, t, ctypes.byref(ViewDesc(0, 0, 0, 0, 0, 0, 3)))[0], ERROR_VALUE)

    def test_sampler2(self):
        def sampler(**fields):
            desc = SamplerDesc(lod_max=FLT_MAX)
            for name, value in fields.items():
                setattr(desc, name, value)
            code, handle = call(_lib.compushady_device_create_sampler2, self.device, ctypes.byref(desc))
            if code == 0:
                _lib.compushady_sampler_free(handle)
            return code

        self.assertEqual(sampler(), 0)
        self.assertEqual(sampler(filter_min=1, filter_mag=1, filter_mip=1, anisotropy=8), 0)
        self.assertEqual(sampler(anisotropy=4), ERROR_SAMPLER)  # anisotropy needs every filter linear
        self.assertEqual(sampler(anisotropy=17, filter_min=1, filter_mag=1, filter_mip=1), ERROR_SAMPLER)
        self.assertEqual(sampler(lod_min=2.0, lod_max=1.0), ERROR_SAMPLER)
        self.assertEqual(sampler(border=3), ERROR_SAMPLER)
        self.assertEqual(sampler(address_mode_u=4), ERROR_SAMPLER)

    def test_copy_region_planes(self):
        t = Texture2D(4, 4, R8G8B8A8_UNORM)
        staging = Buffer(t.size, HEAP_UPLOAD)
        region = _native._CopyRegion()
        self.assertEqual(_lib.compushady_resource_copy_to(staging.handle, t.handle, ctypes.byref(region)), 0)
        region.dst_plane = 9
        self.assertEqual(_lib.compushady_resource_copy_to(staging.handle, t.handle, ctypes.byref(region)), ERROR_VALUE)
        region.dst_plane = 1  # a depth plane of a colour texture
        self.assertEqual(_lib.compushady_resource_copy_to(staging.handle, t.handle, ctypes.byref(region)), ERROR_VALUE)

    def test_stencil_load_on_a_depth_only_target(self):
        # ruling R3: a zeroed stencil_load is Load, an error on a depth-only target (spec §10.1)
        code, cl = call(_lib.compushady_device_create_command_list, self.device)
        if code == ERROR_UNSUPPORTED:
            self.skipTest("command lists on {0}".format(self.device.backend))
        self.assertEqual(code, 0)
        self.addCleanup(_lib.compushady_command_list_free, cl)
        d = Texture2D(4, 4, D32_FLOAT)
        target = DepthTarget(d.handle._as_parameter_, 1, 1.0, 1, 0, 0)
        desc = RenderPassDesc(None, 0, ctypes.pointer(target))
        self.assertEqual(_lib.compushady_command_list_begin_render(cl, ctypes.byref(desc)), ERROR_VALUE)
        target.stencil_load = 1  # Clear
        self.assertEqual(_lib.compushady_command_list_begin_render(cl, ctypes.byref(desc)), ERROR_VALUE)
        target.stencil_load = 2  # DontCare: what depth-only callers set
        self.assertEqual(_lib.compushady_command_list_begin_render(cl, ctypes.byref(desc)), 0)
        self.assertEqual(_lib.compushady_command_list_end_render(cl), 0)
```

Adapt to the real names before running:
- `compushady.get_current_device()` returns the native `Device`; its `_as_parameter_` makes it a ctypes argument. `Texture2D(...).handle` and `Buffer(...).handle` are native `Resource`s, used the same way.
- Check the free functions and the command-list functions: `grep -n "_free\|create_command_list\|begin_render\|end_render" python/compushady/_native.py`. Keep only those the C API has.
- `_native._CopyRegion` has no plane fields until Step 3, so `test_copy_region_planes` fails first.
- `Texture2D(4, 4, D32_FLOAT)` must be a depth target; follow how `test/test_render_pass.py` makes one.

Run:

```bash
cd test && COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=d3d12 PYTHONPATH=../python python -m unittest test_capi -v 2>&1 | tail -15
```

Expected: errors, starting with `AttributeError: function 'compushady_device_create_texture2' not found`.

- [ ] **Step 2: The C API (`crates/compushady-capi/src/lib.rs`)**

Next to `compushady_device_create_texture`:

```rust
/// A texture description for `compushady_device_create_texture2`. `dimension` is 1, 2 or 3.
#[repr(C)]
pub struct CompushadyTextureDesc {
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub slices: u32,
    pub mips: u32,
    pub format: u32,
    pub sparse: u32,
    pub mutable_format: u32,
}

/// Create a texture from a description; `heap` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_texture2(
    device: *const CompushadyDevice,
    desc: *const CompushadyTextureDesc,
    heap: *const CompushadyHeap,
    heap_offset: u64,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let t = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL texture description".into()))?;
        let mut desc = match t.dimension {
            1 => cs::TextureDesc::d1(t.width, cs::Format(t.format)),
            2 => cs::TextureDesc::d2(t.width, t.height, cs::Format(t.format)),
            3 => cs::TextureDesc::d3(t.width, t.height, t.depth, cs::Format(t.format)),
            v => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid texture dimension {v}"))),
        };
        desc.slices = t.slices;
        desc.sparse = t.sparse != 0;
        desc.mips = t.mips;
        desc.mutable_format = t.mutable_format != 0;
        let heap = unsafe { heap_arg(heap, heap_offset) };
        let r = d.0.create_texture_placed(desc, heap.as_ref().map(|(h, o)| (h, *o))).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}
```

The body of `compushady_device_create_texture` becomes:

```rust
    let desc = CompushadyTextureDesc { dimension, width, height, depth, slices, mips, format, sparse, mutable_format: 0 };
    unsafe { compushady_device_create_texture2(device, &desc, heap, heap_offset, resource) }
```

The sampler goes next to `compushady_device_create_sampler`:

```rust
/// A sampler description for `compushady_device_create_sampler2`. Address modes: 0 Wrap,
/// 1 Mirror, 2 Clamp, 3 Border. Filters: 0 Point, 1 Linear. `anisotropy` 0 or 1 is off.
/// `compare` (a COMPARE_* value) applies when `compare_enable` is non-zero. `border`:
/// 0 transparent black, 1 opaque black, 2 opaque white.
#[repr(C)]
pub struct CompushadySamplerDesc {
    pub address_mode_u: u32,
    pub address_mode_v: u32,
    pub address_mode_w: u32,
    pub filter_min: u32,
    pub filter_mag: u32,
    pub filter_mip: u32,
    pub anisotropy: u32,
    pub compare_enable: u32,
    pub compare: u32,
    pub lod_min: f32,
    pub lod_max: f32,
    pub border: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_sampler2(device: *const CompushadyDevice, desc: *const CompushadySamplerDesc, sampler: *mut *mut CompushadySampler) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let s = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL sampler description".into()))?;
        let address = |m: u32| match m {
            0 => Ok(cs::AddressMode::Wrap),
            1 => Ok(cs::AddressMode::Mirror),
            2 => Ok(cs::AddressMode::Clamp),
            3 => Ok(cs::AddressMode::Border),
            _ => Err(fail(cs::Error::Sampler(format!("invalid address mode {m}")))),
        };
        let filter = |f: u32| match f {
            0 => Ok(cs::Filter::Point),
            1 => Ok(cs::Filter::Linear),
            _ => Err(fail(cs::Error::Sampler(format!("invalid filter {f}")))),
        };
        let border = match s.border {
            0 => cs::BorderColor::TransparentBlack,
            1 => cs::BorderColor::OpaqueBlack,
            2 => cs::BorderColor::OpaqueWhite,
            v => return Err(fail(cs::Error::Sampler(format!("invalid border colour {v}")))),
        };
        let desc = cs::SamplerDesc {
            address_mode_u: address(s.address_mode_u)?,
            address_mode_v: address(s.address_mode_v)?,
            address_mode_w: address(s.address_mode_w)?,
            filter_min: filter(s.filter_min)?,
            filter_mag: filter(s.filter_mag)?,
            filter_mip: filter(s.filter_mip)?,
            anisotropy: s.anisotropy,
            compare: if s.compare_enable != 0 { Some(compare_op(s.compare)?) } else { None },
            lod_min: s.lod_min,
            lod_max: s.lod_max,
            border,
        };
        let r = d.0.create_sampler(desc).check()?;
        unsafe { out(sampler, CompushadySampler(r)) }
    })
}
```

`compushady_device_create_sampler` becomes a wrapper (ruling R2). It fills the struct with `filter_mip: 0, anisotropy: 0, compare_enable: 0, compare: 0, lod_min: 0.0, lod_max: f32::MAX, border: 0` and calls `compushady_device_create_sampler2`. `compare_op` is defined further down the file; Rust allows that.

Next to `compushady_resource_mip_view`:

```rust
/// A view: mips `mip_start..mip_start + mip_count` and slices `slice_start..slice_start +
/// slice_count` (a count of 0 reaches the last one), in `format` (0: the texture's or the
/// plane's), of `plane` (0 All, 1 Depth, 2 Stencil, 3 Y, 4 Uv). `array`: 0 = an array view iff
/// more than one slice, 1 = always an array view, 2 = never.
#[repr(C)]
pub struct CompushadyViewDesc {
    pub mip_start: u32,
    pub mip_count: u32,
    pub slice_start: u32,
    pub slice_count: u32,
    pub format: u32,
    pub plane: u32,
    pub array: u32,
}

fn plane(v: u32) -> Result<cs::Plane, i32> {
    cs::Plane::from_u32(v).ok_or_else(|| value_error(format!("invalid plane {v} (0 All, 1 Depth, 2 Stencil, 3 Y, 4 Uv)")))
}

/// A view of a texture (`desc` NULL: all of it); free it with `compushady_resource_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_texture_view(resource: *const CompushadyResource, desc: *const CompushadyViewDesc, view: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let mut v = cs::ViewDesc::new();
        if let Some(d) = unsafe { desc.as_ref() } {
            let end = |start: u32, count: u32| if count == 0 { u32::MAX } else { start.saturating_add(count) };
            v = v
                .with_mips(d.mip_start..end(d.mip_start, d.mip_count))
                .with_slices(d.slice_start..end(d.slice_start, d.slice_count))
                .with_plane(plane(d.plane)?);
            if d.format != 0 {
                v = v.with_format(cs::Format(d.format));
            }
            match d.array {
                0 => {}
                1 => v = v.with_array(true),
                2 => v = v.with_array(false),
                a => return Err(value_error(format!("invalid array {a} (0 auto, 1 array, 2 not an array)"))),
            }
        }
        let t = r.0.view(&v).check()?;
        unsafe { out(view, CompushadyResource(t)) }
    })
}

#[repr(C)]
pub struct CompushadyFormatCaps {
    pub sampled: u32,
    pub filterable: u32,
    pub storage: u32,
    pub storage_read_write: u32,
    pub render: u32,
    pub blend: u32,
    pub depth: u32,
    pub copy: u32,
}

/// What `format` can do on `device` (all zero for unknown or unsupported formats).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_format_caps(device: *const CompushadyDevice, format: u32, caps: *mut CompushadyFormatCaps) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let dst = unsafe { caps.as_mut() }.ok_or_else(|| value_error("NULL caps".into()))?;
        let c = d.0.format_caps(cs::Format(format));
        *dst = CompushadyFormatCaps {
            sampled: c.sampled as u32,
            filterable: c.filterable as u32,
            storage: c.storage as u32,
            storage_read_write: c.storage_read_write as u32,
            render: c.render as u32,
            blend: c.blend as u32,
            depth: c.depth as u32,
            copy: c.copy as u32,
        };
        Ok(())
    })
}

#[repr(C)]
pub struct CompushadySubresourceLayout {
    pub width: u32,
    pub height: u32,
    pub blocks_wide: u32,
    pub blocks_high: u32,
    pub block_size: u32,
    pub row_pitch: u32,
    pub size: u64,
}

/// The layout of one mip and plane of a texture in a buffer (`copy_to` with that mip and plane).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_texture_plane_layout(resource: *const CompushadyResource, mip: u32, plane_id: u32, layout: *mut CompushadySubresourceLayout) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let dst = unsafe { layout.as_mut() }.ok_or_else(|| value_error("NULL layout".into()))?;
        let l = r.0.plane_layout(mip, plane(plane_id)?).check()?;
        *dst = CompushadySubresourceLayout {
            width: l.width,
            height: l.height,
            blocks_wide: l.blocks_wide,
            blocks_high: l.blocks_high,
            block_size: l.block_size,
            row_pitch: l.row_pitch,
            size: l.size,
        };
        Ok(())
    })
}
```

`value_error` is defined further down the file; keep these functions where they are and let Rust resolve them.

- **Copy regions (the existing helper):**
  - Append `pub src_plane: u32, pub dst_plane: u32` to `CompushadyCopyRegion`, with a doc line: 0 All, 1 Depth, 2 Stencil, 3 Y, 4 Uv.
  - The file already has `fn copy_region(r: Option<&CompushadyCopyRegion>) -> cs::CopyRegion`, used by `compushady_command_list_copy`. Task 2 gave its literal `src_plane: cs::Plane::All, dst_plane: cs::Plane::All`. Change that helper in place so it reads the planes and returns a `Result`:

```rust
fn copy_region(r: Option<&CompushadyCopyRegion>) -> Result<cs::CopyRegion, i32> {
    let Some(r) = r else { return Ok(cs::CopyRegion::default()) };
    Ok(cs::CopyRegion {
        size: r.size,
        src_offset: r.src_offset,
        dst_offset: r.dst_offset,
        width: r.width,
        height: r.height,
        depth: r.depth,
        src_x: r.src_x,
        src_y: r.src_y,
        src_z: r.src_z,
        dst_x: r.dst_x,
        dst_y: r.dst_y,
        dst_z: r.dst_z,
        src_slice: r.src_slice,
        dst_slice: r.dst_slice,
        src_mip: r.src_mip,
        dst_mip: r.dst_mip,
        src_plane: plane(r.src_plane)?,
        dst_plane: plane(r.dst_plane)?,
    })
}
```

  - Update its callers (`grep -n "copy_region(\|cs::CopyRegion {" crates/compushady-capi/src/lib.rs`):
    - `compushady_command_list_copy` gains a `?`: `let r = copy_region(unsafe { region.as_ref() })?;`.
    - `compushady_resource_copy_to` and `compushady_resource_copy_to_submit` each build the region inline today, with a `match`. Replace both `match` blocks with `copy_region(unsafe { region.as_ref() })?`, so one conversion serves all three.

- **Depth target (ruling R3, spec §10.1):** append `pub stencil_load: u32, pub stencil_clear: u32` to `CompushadyDepthTarget`. The codes are those of `load()`: 0 Load, 1 Clear, 2 DontCare. A zeroed `stencil_load` is therefore `Load`, and a `Load` or `Clear` on a depth-only target is an error, as in Rust. Write the default into the doc comment:

```rust
/// The depth target of a render pass (`load` and `store` as in `CompushadyColorTarget`).
/// `stencil_load` (0 Load, 1 Clear with `stencil_clear` (0..255), 2 DontCare) is the stencil
/// plane's: the stencil is always stored. A depth-only target has no stencil, and takes only
/// 2 (DontCare); set it explicitly, because a zeroed struct asks for Load, which is an error.
#[repr(C)]
pub struct CompushadyDepthTarget {
    pub view: *const CompushadyResource,
    pub load: u32,
    pub clear: f32,
    pub store: u32,
    pub stencil_load: u32,
    pub stencil_clear: u32,
}
```

  In `compushady_command_list_begin_render` the depth target passes the stencil through, and the core rejects what spec §10.1 rejects:

```rust
            Some(d) => Some(cs::DepthTarget {
                view: &unsafe { obj(d.view)? }.0,
                load: load(d.load, d.clear)?,
                store: d.store != 0,
                stencil: load(d.stencil_load, u8::try_from(d.stencil_clear).map_err(|_| value_error(format!("invalid stencil clear {} (0..255)", d.stencil_clear)))?)?,
            }),
```

  The C API adds no rule of its own here. A `Load` or `Clear` on a depth-only target comes back from `begin_render` as `Error::Value`, which `check()` turns into `COMPUSHADY_ERROR_VALUE`.

Build:

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo build -j 8 -p compushady-capi --release
```

Expected: builds with no warnings.

- [ ] **Step 3: Keep the Python ABI in step (`python/compushady/_native.py`)**

Two structs grew, and Python passes both, so the existing Python suite breaks until `_native.py` matches:
- Append `("src_plane", ctypes.c_uint32), ("dst_plane", ctypes.c_uint32)` to `_CopyRegion._fields_`. Existing callers build it positionally and stop before them, so they pass 0 (All).
- Append `("stencil_load", ctypes.c_uint32), ("stencil_clear", ctypes.c_uint32)` to `_DepthTarget._fields_`, and make the existing construction in `begin_render` pass DontCare: `_DepthTarget(view._as_parameter_, load, clear, 1 if store else 0, 2, 0)`. Task 20 replaces this with the stencil of the Python depth target.

- [ ] **Step 4: Run the ctypes test and the Python suite**

```bash
cd test && for b in d3d12 vulkan; do COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest test_capi -v 2>&1 | tail -8; done
cd test && COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=d3d12 PYTHONPATH=../python python -m unittest test_render_pass test_sampler test_mips 2>&1 | tail -3
```

Expected: the 5 ctypes tests pass on both backends, and the existing render-pass, sampler and mip suites pass unchanged through the wrappers.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected:
- Task 18's Rust counts, unchanged;
- the Python suite as before on every backend, plus the 5 `test_capi` tests (Python's wgpu runs included: the stencil test skips nowhere, since every backend has command lists);
- the wasm crate is untouched.

- [ ] **Step 6: Commit**

```bash
git add -- test/test_capi.py
git commit -m "C API: texture and sampler descriptions, views, format caps, plane layouts and copies, stencil" -- crates/compushady-capi/src/lib.rs python/compushady/_native.py test/test_capi.py
```

---

### Task 20: Python

**Files:**
- Modify: `python/compushady/_native.py`: the new structs, `_sig` lines, `Device.create_texture1d/2d/3d(mutable_format=)`, `Device.create_sampler2`, `Device.format_caps`, `Resource.view`, `Resource.plane_layout`, the copy regions' planes, and the depth target's stencil.
- Modify: `python/compushady/__init__.py`:
  - constants: `SAMPLER_ADDRESS_MODE_BORDER`, `SAMPLER_BORDER_COLOR_*`, `PLANE_*`;
  - `Sampler` keywords;
  - `Texture1D`/`Texture2D`/`Texture3D(mutable_format=False)`;
  - `Resource.view`, `Resource.plane_layout`, `get_format_caps`;
  - `copy_to(src_plane=, dst_plane=)`;
  - `upload2d`/`readback2d(texture=)`;
  - stencil in depth targets, DontCare by default (ruling R3).
- Modify: `python/compushady/formats.py`: the 71 new constants, `get_block_size`, `get_block_extent`.
- Create: `test/test_formats_views.py`
- Test: `test/test_formats_views.py`, then the full gate.

**Interfaces:**
- Consumes: Task 19's C functions and structs.
- Produces (Python), for Task 21's generator and for users:
  - `compushady.PLANE_ALL/DEPTH/STENCIL/Y/UV` (0–4), `SAMPLER_ADDRESS_MODE_BORDER = 3`, `SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK/OPAQUE_BLACK/OPAQUE_WHITE` (0–2);
  - `Sampler(..., filter_mip=POINT, anisotropy=0, compare=None, lod_min=0.0, lod_max=None, border=TRANSPARENT_BLACK)`;
  - `Resource.view(mips=None, slices=None, format=None, plane=PLANE_ALL, array=None)`, where `mips` and `slices` are `range`s or `(start, stop)` tuples;
  - `Resource.plane_layout(mip=0, plane=PLANE_ALL)` returns a `SubresourceLayout` namedtuple;
  - `get_format_caps(format, device=None)` returns a `FormatCaps` namedtuple;
  - a depth target is `(texture, load[, store[, stencil]])`, where `stencil` is `LOAD`, `DONT_CARE` (the default, ruling R3) or an int;
  - `formats.get_block_size(f)`, `formats.get_block_extent(f)`.

Python names follow what `_native.py` and `__init__.py` already use: `create_*` on the native `Device`, `get_*` functions at module level, keyword arguments in snake case.

- [ ] **Step 1: Write the failing Python test**

`test/test_formats_views.py`:

```python
import struct
import unittest

import compushady
import compushady.config
from compushady import (
    Buffer,
    CommandList,
    Compute,
    HEAP_READBACK,
    HEAP_UPLOAD,
    PLANE_DEPTH,
    PLANE_STENCIL,
    Sampler,
    Texture2D,
    COMPARE_LESS_EQUAL,
    SAMPLER_ADDRESS_MODE_BORDER,
    SAMPLER_BORDER_COLOR_OPAQUE_BLACK,
    SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK,
    SAMPLER_FILTER_LINEAR,
    SAMPLER_FILTER_POINT,
    get_format_caps,
)
from compushady.formats import (
    ASTC_4X4_UNORM,
    BC7_UNORM,
    D32_FLOAT,
    D32_FLOAT_S8X24_UINT,
    R8G8B8A8_UNORM,
    get_block_extent,
    get_block_size,
)
from compushady.shaders import hlsl

compushady.config.set_debug(True)

LOAD = """
Texture2D<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int3(0, 0, 0));
}
"""

LOAD_SLICE = """
Texture2D<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int3(1, 1, 0));
}
"""

DEPTH_STENCIL = """
Texture2D<float> depth : register(t0);
Texture2D<uint> stencil : register(t1);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.Load(int3(1, 1, 0));
    out_[1] = (float)stencil.Load(int3(1, 1, 0));
}
"""

COMPARE = """
Texture2D<float> depth : register(t0);
SamplerComparisonState s : register(s0);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.4);
    out_[1] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.6);
}
"""

SAMPLE_LOD = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, float2(0.5, 0.5), 0.25);
}
"""

SAMPLE_OUTSIDE = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, float2(-0.5, -0.5), 0);
}
"""


def validation_reports():
    """The filters of the Rust clean() helper (Global Constraints); the same as test_capi.py."""

    def simultaneous_uav(m):
        return "Incompatible texture barrier layout" in m and "Binding Type In Descriptor: UAV" in m and "Layout: D3D12_BARRIER_LAYOUT_COMMON" in m

    def hazard(m):
        return not simultaneous_uav(m) and ("SYNC-HAZARD" in m or m.startswith("D3D12 ERROR") or m.startswith("D3D12 CORRUPTION") or "ResourceBarrier" in m or "RESOURCE_BARRIER" in m)

    messages = compushady.get_current_device().get_debug_messages()
    return [m for m in messages if (hazard(m) or "VUID-" in m) and "VUID-VkWriteDescriptorSet-dstSet-04611" not in m]


def floats(buffer, count):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<{0}f".format(count), readback.readback(4 * count)))


def run(source, srv, count, samplers=()):
    out = Buffer(4 * count, stride=4 if count != 4 else 16)
    Compute(hlsl.compile(source), srv=srv, uav=[out], samplers=list(samplers)).dispatch(1, 1, 1)
    return floats(out, count)


def upload_block(texture, block, mip=0):
    staging = Buffer(texture.plane_layout(mip).size, HEAP_UPLOAD)
    staging.upload2d(block, texture=texture, mip=mip)
    staging.copy_to(texture, dst_mip=mip)


def depth_cleared(format, value, stencil=None):
    t = Texture2D(4, 4, format)
    cl = CommandList()
    cl.begin_render(depth=(t, value, True) if stencil is None else (t, value, True, stencil))
    cl.end_render()
    cl.submit().wait()
    return t


class FormatsViewsTests(unittest.TestCase):
    def setUp(self):
        validation_reports()  # drop what earlier modules left

    def tearDown(self):
        self.assertEqual(validation_reports(), [])

    def needs(self, format, *caps):
        c = get_format_caps(format)
        if not all(getattr(c, name) for name in caps):
            self.skipTest("{0} lacks {1} ({2})".format(format, caps, c))

    def needs_passes(self):
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_block_metadata(self):
        self.assertEqual((get_block_size(BC7_UNORM), get_block_extent(BC7_UNORM)), (16, (4, 4)))
        self.assertEqual((get_block_size(ASTC_4X4_UNORM), get_block_extent(ASTC_4X4_UNORM)), (16, (4, 4)))
        self.assertEqual((get_block_size(R8G8B8A8_UNORM), get_block_extent(R8G8B8A8_UNORM)), (4, (1, 1)))

    def test_bc7_solid_block(self):
        self.needs(BC7_UNORM, "sampled", "copy")
        t = Texture2D(4, 4, BC7_UNORM)
        layout = t.plane_layout()
        self.assertEqual((layout.blocks_wide, layout.blocks_high, layout.block_size), (1, 1, 16))
        # mode 6, every endpoint 127 with p-bits 1: white
        upload_block(t, b"\xc0" + b"\xff" * 7 + b"\x01" + b"\x00" * 7)
        self.assertEqual([round(c * 255) for c in run(LOAD, [t], 4)], [255, 255, 255, 255])

    def test_astc_void_extent(self):
        self.needs(ASTC_4X4_UNORM, "sampled", "copy")
        t = Texture2D(4, 4, ASTC_4X4_UNORM)
        # the void-extent block of (1, 0, 1, 1)
        upload_block(t, struct.pack("<QQ", 0xFFFFFFFFFFFFFDFC, 0xFFFFFFFF0000FFFF))
        self.assertEqual([round(c * 255) for c in run(LOAD, [t], 4)], [255, 0, 255, 255])

    def test_slice_view(self):
        t = Texture2D(4, 4, R8G8B8A8_UNORM, slices=3)
        staging = Buffer(t.size, HEAP_UPLOAD)
        for s in range(3):
            row = bytes([s * 100, 0, 0, 255]) * 4
            staging.upload2d(row * 4, t.row_pitch, 4, 4, 4)
            staging.copy_to(t, dst_slice=s)
        try:
            view = t.view(slices=(1, 2))
        except NotImplementedError as e:
            self.skipTest(str(e))
        self.assertEqual([round(c * 255) for c in run(LOAD_SLICE, [view], 4)], [100, 0, 0, 255])
        with self.assertRaises(ValueError):
            t.view(slices=(2, 5))
        with self.assertRaises(ValueError):
            view.view()

    def test_depth_stencil(self):
        self.needs_passes()
        self.needs(D32_FLOAT_S8X24_UINT, "depth", "sampled")
        t = depth_cleared(D32_FLOAT_S8X24_UINT, 0.5, 7)
        depth, stencil = t.view(plane=PLANE_DEPTH), t.view(plane=PLANE_STENCIL)
        self.assertEqual(run(DEPTH_STENCIL, [depth, stencil], 2), [0.5, 7.0])
        self.assertEqual((t.plane_layout(plane=PLANE_DEPTH).block_size, t.plane_layout(plane=PLANE_STENCIL).block_size), (4, 1))
        layout = t.plane_layout(plane=PLANE_STENCIL)
        readback = Buffer(layout.size, HEAP_READBACK)
        t.copy_to(readback, src_plane=PLANE_STENCIL)
        self.assertEqual(readback.readback2d(texture=t, plane=PLANE_STENCIL)[:4], b"\x07" * 4)

    def test_comparison_sampler(self):
        self.needs_passes()
        try:
            sampler = Sampler(compare=COMPARE_LESS_EQUAL)
        except NotImplementedError as e:
            self.skipTest(str(e))
        d = depth_cleared(D32_FLOAT, 0.5)
        # LessEqual passes when the reference is <= the stored depth
        self.assertEqual(run(COMPARE, [d], 2, samplers=[sampler]), [1.0, 0.0])

    def test_sampler_errors(self):
        with self.assertRaises(compushady.SamplerException):
            Sampler(anisotropy=4)
        with self.assertRaises(compushady.SamplerException):
            Sampler(lod_min=2.0, lod_max=1.0)

    def test_filter_mip(self):
        # mip 0 black, mip 1 white: LOD 0.25 gives 0.25 with a linear mip filter, 0 with point
        t = Texture2D(2, 2, R8G8B8A8_UNORM, mips=2)
        upload_block(t, b"\x00" * 16)
        upload_block(t, b"\xff" * 4, mip=1)
        linear = Sampler(filter_min=SAMPLER_FILTER_LINEAR, filter_mag=SAMPLER_FILTER_LINEAR, filter_mip=SAMPLER_FILTER_LINEAR)
        point = Sampler(filter_min=SAMPLER_FILTER_LINEAR, filter_mag=SAMPLER_FILTER_LINEAR, filter_mip=SAMPLER_FILTER_POINT)
        self.assertAlmostEqual(run(SAMPLE_LOD, [t], 4, samplers=[linear])[0], 0.25, delta=0.02)
        self.assertEqual(run(SAMPLE_LOD, [t], 4, samplers=[point])[0], 0.0)

    def test_border(self):
        t = Texture2D(1, 1, R8G8B8A8_UNORM)
        upload_block(t, b"\xff" * 4)
        for border, expected in ((SAMPLER_BORDER_COLOR_OPAQUE_BLACK, [0.0, 0.0, 0.0, 1.0]), (SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK, [0.0] * 4)):
            try:
                sampler = Sampler(SAMPLER_ADDRESS_MODE_BORDER, SAMPLER_ADDRESS_MODE_BORDER, SAMPLER_ADDRESS_MODE_BORDER, border=border)
            except NotImplementedError as e:
                self.skipTest(str(e))  # wgpu adapters without ADDRESS_MODE_CLAMP_TO_BORDER
            self.assertEqual(run(SAMPLE_OUTSIDE, [t], 4, samplers=[sampler]), expected, border)
```

`run` uses `stride=16` for the `float4` results and `stride=4` for `float` results. `setUp` and `tearDown` check the debug messages as the Rust `clean()` does. Create `Compute` and the sampler before checking the result: an `Unsupported` there raises `NotImplementedError`, and `needs` skips earlier for formats.

Run:

```bash
cd test && COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=d3d12 PYTHONPATH=../python python -m unittest test_formats_views -v 2>&1 | tail -15
```

Use the gate's Python line (Global Constraints, W), with `test_formats_views -v` in place of the module list. Expected: `ImportError: cannot import name 'PLANE_DEPTH'`.

- [ ] **Step 2: Python native layer (`python/compushady/_native.py`)**

Structs, next to `_CopyRegion`:

```python
class _TextureDesc(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("dimension", "width", "height", "depth", "slices", "mips", "format", "sparse", "mutable_format")
    ]


class _SamplerDesc(ctypes.Structure):
    _fields_ = [
        ("address_mode_u", ctypes.c_uint32),
        ("address_mode_v", ctypes.c_uint32),
        ("address_mode_w", ctypes.c_uint32),
        ("filter_min", ctypes.c_uint32),
        ("filter_mag", ctypes.c_uint32),
        ("filter_mip", ctypes.c_uint32),
        ("anisotropy", ctypes.c_uint32),
        ("compare_enable", ctypes.c_uint32),
        ("compare", ctypes.c_uint32),
        ("lod_min", ctypes.c_float),
        ("lod_max", ctypes.c_float),
        ("border", ctypes.c_uint32),
    ]


class _ViewDesc(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("mip_start", "mip_count", "slice_start", "slice_count", "format", "plane", "array")
    ]


class _FormatCaps(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("sampled", "filterable", "storage", "storage_read_write", "render", "blend", "depth", "copy")
    ]


class _SubresourceLayout(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("blocks_wide", ctypes.c_uint32),
        ("blocks_high", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32),
        ("row_pitch", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
    ]
```

`_CopyRegion` and `_DepthTarget` already have their new fields (Task 19). `test/test_capi.py` keeps its own copies of these structs, on purpose: it tests the C ABI, not this module.

Signatures, after the `compushady_resource_mip_view` line:

```python
_sig("compushady_device_create_texture2", [_vp, ctypes.POINTER(_TextureDesc), _vp, _u64, _out])
_sig("compushady_device_create_sampler2", [_vp, ctypes.POINTER(_SamplerDesc), _out])
_sig("compushady_texture_view", [_vp, ctypes.POINTER(_ViewDesc), _out])
_sig("compushady_device_format_caps", [_vp, _u32, ctypes.POINTER(_FormatCaps)])
_sig("compushady_texture_plane_layout", [_vp, _u32, _u32, ctypes.POINTER(_SubresourceLayout)])
```

`Device._texture` builds a `_TextureDesc` and calls `compushady_device_create_texture2`. The three `create_texture*d` methods gain `mutable_format=False` and pass it through:

```python
    def _texture(self, dimension, width, height, depth, slices, format, heap, heap_offset, sparse, mips=1, mutable_format=False):
        desc = _TextureDesc(dimension, width, height, depth, slices, mips, format, 1 if sparse else 0, 1 if mutable_format else 0)
        handle = _create(_lib.compushady_device_create_texture2, self, ctypes.byref(desc), heap, heap_offset)
        return Resource(handle, heap)
```

New `Device` methods:

```python
    def create_sampler2(self, address_mode_u, address_mode_v, address_mode_w, filter_min, filter_mag, filter_mip, anisotropy, compare, lod_min, lod_max, border):
        desc = _SamplerDesc(
            address_mode_u,
            address_mode_v,
            address_mode_w,
            filter_min,
            filter_mag,
            filter_mip,
            anisotropy,
            0 if compare is None else 1,
            0 if compare is None else compare,
            lod_min,
            lod_max,
            border,
        )
        return Sampler(_create(_lib.compushady_device_create_sampler2, self, ctypes.byref(desc)))

    def format_caps(self, format):
        caps = _FormatCaps()
        _check(_lib.compushady_device_format_caps(self, format, ctypes.byref(caps)))
        return {name: bool(getattr(caps, name)) for name, _ in _FormatCaps._fields_}
```

`Resource` methods:

```python
    def view(self, mip_start=0, mip_count=0, slice_start=0, slice_count=0, format=0, plane=0, array=0):
        desc = _ViewDesc(mip_start, mip_count, slice_start, slice_count, format, plane, array)
        view = Resource(_create(_lib.compushady_texture_view, self, ctypes.byref(desc)))
        view._parent = self
        return view

    def plane_layout(self, mip, plane):
        layout = _SubresourceLayout()
        _check(_lib.compushady_texture_plane_layout(self, mip, plane, ctypes.byref(layout)))
        return {name: getattr(layout, name) for name, _ in _SubresourceLayout._fields_}
```

- **Copies:** `copy_to`, `copy_to_submit` and `CommandList.copy` gain `src_plane=0, dst_plane=0` after `dst_mip`, and pass them as the last two `_CopyRegion` arguments.
- **Depth target:** `begin_render`'s depth is `(view, load, clear, store, stencil_load, stencil_clear)`, replacing Task 19's fixed `2, 0`:

```python
        if depth is not None:
            view, load, clear, store, stencil_load, stencil_clear = depth
            desc.depth = ctypes.pointer(_DepthTarget(view._as_parameter_, load, clear, 1 if store else 0, stencil_load, stencil_clear))
```

`compushady_device_create_sampler` and `compushady_device_create_texture` stay in `_sig`, for scripts that call the native layer directly.

- [ ] **Step 3: Python public layer (`python/compushady/__init__.py`)**

Constants, after `SAMPLER_ADDRESS_MODE_CLAMP = 2`:

```python
SAMPLER_ADDRESS_MODE_BORDER = 3

SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK = 0
SAMPLER_BORDER_COLOR_OPAQUE_BLACK = 1
SAMPLER_BORDER_COLOR_OPAQUE_WHITE = 2

# Texture planes (views, copies and layouts)
PLANE_ALL = 0
PLANE_DEPTH = 1
PLANE_STENCIL = 2
PLANE_Y = 3
PLANE_UV = 4
```

Module-level helpers, next to `get_current_device`:

```python
import collections

FormatCaps = collections.namedtuple(
    "FormatCaps", ["sampled", "filterable", "storage", "storage_read_write", "render", "blend", "depth", "copy"]
)
SubresourceLayout = collections.namedtuple(
    "SubresourceLayout", ["width", "height", "blocks_wide", "blocks_high", "block_size", "row_pitch", "size"]
)


def get_format_caps(format, device=None):
    """What ``format`` can do on ``device`` (default: the current one); every field False for
    unknown or unsupported formats."""
    device = device if device else get_current_device()
    return FormatCaps(**device.format_caps(format))


def _span(value):
    """(start, count) of a ``range`` or ``(start, stop)`` view range; None is everything."""
    if value is None:
        return 0, 0
    start, stop = (value.start, value.stop) if isinstance(value, range) else value
    if stop <= start:
        raise ValueError("an empty view range: {0!r}".format(value))
    return start, stop - start
```

Put `import collections` with the other imports at the top of the file.

`Resource` methods (replacing `mip_view`):

```python
    def view(self, mips=None, slices=None, format=None, plane=PLANE_ALL, array=None):
        """A view of some mips (``range`` or ``(start, stop)``), slices, a plane, or the texture in
        another format of its family (the texture needs ``mutable_format``), to bind as SRV, UAV
        or render target. Views cannot be copied, and a view of a view is an error. ``array``:
        None for an array view iff more than one slice, True or False to force it."""
        mip_start, mip_count = _span(mips)
        slice_start, slice_count = _span(slices)
        view = self.__class__.__new__(self.__class__)
        view.device = getattr(self, "device", None)
        view.heap = None
        view.handle = self.handle.view(
            mip_start, mip_count, slice_start, slice_count, format or 0, plane, 0 if array is None else (1 if array else 2)
        )
        view._parent = self
        return view

    def mip_view(self, mip):
        """A view of mip level ``mip`` (``view(mips=(mip, mip + 1))``)."""
        return self.view(mips=(mip, mip + 1))

    def plane_layout(self, mip=0, plane=PLANE_ALL):
        """Size, blocks and row pitch of one mip and plane of a texture in a buffer: the layout
        ``copy_to`` uses with that ``src_mip``/``src_plane``."""
        return SubresourceLayout(**self.handle.plane_layout(mip, plane))
```

- `Resource.copy_to` and `CommandList.copy` gain `src_plane=PLANE_ALL, dst_plane=PLANE_ALL` after `dst_mip`, passed through positionally.
- `Texture1D`, `Texture2D` and `Texture3D` gain `mutable_format=False` as the last keyword, passed to `create_texture*d(..., mutable_format=mutable_format)`.
- `upload2d` and `readback2d` take the layout from a texture (spec §3.4):

```python
    def upload2d(self, data, pitch=None, width=None, height=None, bytes_per_pixel=None, texture=None, mip=0, plane=PLANE_ALL):
        """Rows of ``data`` laid out with ``pitch``. With ``texture``, the pitch and the size in
        blocks come from ``texture.plane_layout(mip, plane)``; for compressed formats ``width``
        and ``height`` count blocks and ``bytes_per_pixel`` is the block size."""
        pitch, width, height, bytes_per_pixel = _rows(pitch, width, height, bytes_per_pixel, texture, mip, plane)
        return self.handle.upload2d(data, pitch, width, height, bytes_per_pixel)

    def readback2d(self, pitch=None, width=None, height=None, bytes_per_pixel=None, texture=None, mip=0, plane=PLANE_ALL):
        """``upload2d`` in reverse: the rows, without their padding."""
        pitch, width, height, bytes_per_pixel = _rows(pitch, width, height, bytes_per_pixel, texture, mip, plane)
        return self.handle.readback2d(pitch, width, height, bytes_per_pixel)
```

with, at module level:

```python
def _rows(pitch, width, height, bytes_per_pixel, texture, mip, plane):
    if texture is None:
        if None in (pitch, width, height, bytes_per_pixel):
            raise ValueError("upload2d/readback2d need pitch, width, height and bytes_per_pixel, or texture=")
        return pitch, width, height, bytes_per_pixel
    l = texture.plane_layout(mip, plane)
    return l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size
```

- **`Sampler`:**

```python
class Sampler:
    def __init__(
        self,
        address_mode_u=SAMPLER_ADDRESS_MODE_WRAP,
        address_mode_v=SAMPLER_ADDRESS_MODE_WRAP,
        address_mode_w=SAMPLER_ADDRESS_MODE_WRAP,
        filter_min=SAMPLER_FILTER_POINT,
        filter_mag=SAMPLER_FILTER_POINT,
        device=None,
        filter_mip=SAMPLER_FILTER_POINT,
        anisotropy=0,
        compare=None,
        lod_min=0.0,
        lod_max=None,
        border=SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK,
    ):
        """``anisotropy`` 2..16 needs every filter linear; ``compare`` (COMPARE_*) makes a
        comparison sampler (``SamplerComparisonState``); ``lod_max`` None is no clamp;
        ``border`` is the colour of ``SAMPLER_ADDRESS_MODE_BORDER``."""
        self.device = device if device else get_current_device()
        self.handle = self.device.create_sampler2(
            address_mode_u,
            address_mode_v,
            address_mode_w,
            filter_min,
            filter_mag,
            filter_mip,
            anisotropy,
            compare,
            lod_min,
            3.4028234663852886e38 if lod_max is None else lod_max,
            border,
        )
```

`device` stays sixth, so positional callers keep working.

- **Depth target:** `_target` gains the stencil element. Change `begin_render`'s depth to `_depth_target(depth)`:

```python
def _depth_target(target):
    """(texture, load[, store[, stencil]]): ``stencil`` is LOAD, DONT_CARE (the default) or a
    clear value, for depth-stencil formats. The default is DontCare because the C API's zero is
    Load, which a depth-only target refuses (ruling R3)."""
    target = tuple(target)
    if len(target) not in (2, 3, 4):
        raise ValueError("a depth target is (texture, load), (texture, load, store) or (texture, load, store, stencil)")
    load, clear = _load(target[1], None)
    store = target[2] if len(target) >= 3 else True
    stencil = target[3] if len(target) == 4 else DONT_CARE
    if stencil == LOAD:
        stencil_load, stencil_clear = 0, 0
    elif stencil == DONT_CARE:
        stencil_load, stencil_clear = 2, 0
    elif isinstance(stencil, int) and 0 <= stencil <= 255:
        stencil_load, stencil_clear = 1, stencil
    else:
        raise ValueError("a stencil load is LOAD, DONT_CARE or a clear value in 0..255, not {0!r}".format(stencil))
    return target[0].handle, load, clear[0], store, stencil_load, stencil_clear
```

`begin_render` passes `_depth_target(depth) if depth is not None else None`.

- **`formats.py`:** append the new constants after `B8G8R8A8_UNORM_SRGB = 91`, in the order of the Rust table:

```python
D32_FLOAT_S8X24_UINT = 20
R11G11B10_FLOAT = 26
D24_UNORM_S8_UINT = 45
R9G9B9E5_SHAREDEXP = 67
BC1_UNORM = 71
BC1_UNORM_SRGB = 72
BC2_UNORM = 74
BC2_UNORM_SRGB = 75
BC3_UNORM = 77
BC3_UNORM_SRGB = 78
BC4_UNORM = 80
BC4_SNORM = 81
BC5_UNORM = 83
BC5_SNORM = 84
BC6H_UF16 = 95
BC6H_SF16 = 96
BC7_UNORM = 98
BC7_UNORM_SRGB = 99
NV12 = 103
ETC2_R8G8B8_UNORM = 0x1000
ETC2_R8G8B8_UNORM_SRGB = 0x1001
ETC2_R8G8B8A1_UNORM = 0x1002
ETC2_R8G8B8A1_UNORM_SRGB = 0x1003
ETC2_R8G8B8A8_UNORM = 0x1004
ETC2_R8G8B8A8_UNORM_SRGB = 0x1005
EAC_R11_UNORM = 0x1006
EAC_R11_SNORM = 0x1007
EAC_R11G11_UNORM = 0x1008
EAC_R11G11_SNORM = 0x1009
```

followed by the 42 ASTC constants, `0x1100 + 4 * i` for size index `i` (+1 sRGB, +2 HDR). They are written out because the JS generator (Task 21) reads `NAME = value` lines, so no loops:

```python
ASTC_4X4_UNORM = 0x1100
ASTC_4X4_UNORM_SRGB = 0x1101
ASTC_4X4_HDR = 0x1102
ASTC_5X4_UNORM = 0x1104
ASTC_5X4_UNORM_SRGB = 0x1105
ASTC_5X4_HDR = 0x1106
ASTC_5X5_UNORM = 0x1108
ASTC_5X5_UNORM_SRGB = 0x1109
ASTC_5X5_HDR = 0x110A
ASTC_6X5_UNORM = 0x110C
ASTC_6X5_UNORM_SRGB = 0x110D
ASTC_6X5_HDR = 0x110E
ASTC_6X6_UNORM = 0x1110
ASTC_6X6_UNORM_SRGB = 0x1111
ASTC_6X6_HDR = 0x1112
ASTC_8X5_UNORM = 0x1114
ASTC_8X5_UNORM_SRGB = 0x1115
ASTC_8X5_HDR = 0x1116
ASTC_8X6_UNORM = 0x1118
ASTC_8X6_UNORM_SRGB = 0x1119
ASTC_8X6_HDR = 0x111A
ASTC_8X8_UNORM = 0x111C
ASTC_8X8_UNORM_SRGB = 0x111D
ASTC_8X8_HDR = 0x111E
ASTC_10X5_UNORM = 0x1120
ASTC_10X5_UNORM_SRGB = 0x1121
ASTC_10X5_HDR = 0x1122
ASTC_10X6_UNORM = 0x1124
ASTC_10X6_UNORM_SRGB = 0x1125
ASTC_10X6_HDR = 0x1126
ASTC_10X8_UNORM = 0x1128
ASTC_10X8_UNORM_SRGB = 0x1129
ASTC_10X8_HDR = 0x112A
ASTC_10X10_UNORM = 0x112C
ASTC_10X10_UNORM_SRGB = 0x112D
ASTC_10X10_HDR = 0x112E
ASTC_12X10_UNORM = 0x1130
ASTC_12X10_UNORM_SRGB = 0x1131
ASTC_12X10_HDR = 0x1132
ASTC_12X12_UNORM = 0x1134
ASTC_12X12_UNORM_SRGB = 0x1135
ASTC_12X12_HDR = 0x1136
```

These values come from Task 1's `formats!` table, which is the source of truth. Check with:

```bash
python -c "import compushady.formats as f; print(len([n for n in dir(f) if n.isupper()]))"
```

Expected `116`.

Then the metadata, after `_pixel_size`:

```python
_pixel_size[R11G11B10_FLOAT] = 4
_pixel_size[R9G9B9E5_SHAREDEXP] = 4
_pixel_size[D24_UNORM_S8_UINT] = 4
_pixel_size[D32_FLOAT_S8X24_UINT] = 8

# (bytes per block, block width, block height) of the block-compressed formats
_blocks = {}
for _f in (BC1_UNORM, BC1_UNORM_SRGB, BC4_UNORM, BC4_SNORM) + tuple(range(ETC2_R8G8B8_UNORM, ETC2_R8G8B8A1_UNORM_SRGB + 1)) + (EAC_R11_UNORM, EAC_R11_SNORM):
    _blocks[_f] = (8, 4, 4)
for _f in (BC2_UNORM, BC2_UNORM_SRGB, BC3_UNORM, BC3_UNORM_SRGB, BC5_UNORM, BC5_SNORM, BC6H_UF16, BC6H_SF16, BC7_UNORM, BC7_UNORM_SRGB,
           ETC2_R8G8B8A8_UNORM, ETC2_R8G8B8A8_UNORM_SRGB, EAC_R11G11_UNORM, EAC_R11G11_SNORM):
    _blocks[_f] = (16, 4, 4)
for _i, (_w, _h) in enumerate(((4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (8, 5), (8, 6), (8, 8), (10, 5), (10, 6), (10, 8), (10, 10), (12, 10), (12, 12))):
    for _f in range(3):
        _blocks[0x1100 + 4 * _i + _f] = (16, _w, _h)


def get_block_size(format):
    """Bytes per block (per texel for uncompressed formats); NV12 has none (it is planar)."""
    if format in _blocks:
        return _blocks[format][0]
    return _pixel_size[format]


def get_block_extent(format):
    """(width, height) of a block in texels: (1, 1) for uncompressed formats."""
    if format in _blocks:
        return _blocks[format][1:]
    return (1, 1)
```

`get_pixel_size` stays as it is: it raises `KeyError` for block and planar formats, as the Rust `pixel_size()` returns `None` (spec §9). The block-size table must match Task 1's `formats!` table: ETC2 RGB and RGB A1 and EAC R11 are 8 bytes; RGBA8 and EAC RG11 are 16.

- [ ] **Step 4: Run the new test**

```bash
cd test && for b in d3d12 vulkan; do COMPUSHADY_NATIVE_LIB=R:/cs-cmdlist-target/release/compushady_native.dll COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest test_formats_views -v 2>&1 | tail -14; done
```

Expected: every test passes or skips with its reason. On D3D12, ASTC skips (D3D12 has no ETC2 or ASTC).

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: the Python suite as before on every backend, plus the 9 `test_formats_views` tests and Task 19's `test_capi`. The skips are:
- ASTC on D3D12, and on wgpu over DX12;
- D32S8 on wgpu only where the adapter lacks `DEPTH32FLOAT_STENCIL8`;
- `test_border` on wgpu adapters without `ADDRESS_MODE_CLAMP_TO_BORDER`.

On the Mac ASTC runs. The Rust counts are Task 19's.

- [ ] **Step 6: Commit**

```bash
git add -- test/test_formats_views.py
git commit -m "Python: texture and sampler descriptions, views, format caps, plane layouts and copies, stencil" -- python/compushady/_native.py python/compushady/__init__.py python/compushady/formats.py test/test_formats_views.py
```

---

### Task 21: JS (WebAssembly package)

**Files:**
- Modify: `crates/compushady-wasm/src/lib.rs`:
  - `Device.createTexture` (mips, mutable format);
  - `Device.createSampler`, which takes a description array;
  - `Device.formatCaps`;
  - `Resource.view`, `Resource.planeLayout`;
  - `copy_region` with planes;
  - `RenderTargets.depth` with stencil.
- Modify: `js/compushady.js`, `js/compushady.d.ts`: the constants, `Texture*` options `mips` and `mutable_format`, the `Sampler` options, `Resource.view`, `Resource.planeLayout`, `getFormatCaps`, region planes and mips, and the depth target `stencil`.
- Create: `js/gen-formats.mjs`, which writes `js/formats.js` and `js/formats.d.ts` from `python/compushady/formats.py`.
- Modify (generated): `js/formats.js`, `js/formats.d.ts`.
- Modify: `js/test/tests.js`: 4 new tests.
- Test: the browser suite, run the way the existing tests run (Task 12 of the command-lists plan): python `http.server` on `js/` through the `.claude/launch.json` entry of the main checkout, copied and pointed at this worktree. From this task on, the browser suite is part of the full gate (Global Constraints, WASM).

**Interfaces:**
- Consumes: Tasks 16–18 (wgpu formats, caps, views, samplers and stencil), plus the Rust API as Task 19 lists it.
- Produces (JS):
  - constants: `SAMPLER_ADDRESS_MODE_BORDER`, `SAMPLER_BORDER_COLOR_*`, `PLANE_*`;
  - `new Texture2D(w, h, format, {slices, mips, mutable_format})`;
  - `new Sampler({..., filter_mip, anisotropy, compare, lod_min, lod_max, border})`, where `compare` is a compare-op name such as `'less-equal'`, as in rasterizer depth state;
  - `resource.view({mips: [start, stop], slices: [start, stop], format, plane, array})`;
  - `resource.planeLayout(mip = 0, plane = PLANE_ALL)`, returning `{width, height, blocksWide, blocksHigh, blockSize, rowPitch, size}`;
  - `getFormatCaps(format, device?)`, returning `{sampled, filterable, storage, storageReadWrite, render, blend, depth, copy}`;
  - `copyTo` regions take `src_mip`, `dst_mip`, `src_plane`, `dst_plane`;
  - depth targets take `stencil: 'load' | 'dont-care' | number`;
  - `formats.getBlockSize(f)`, `formats.getBlockExtent(f)`.

JS names follow the package's own conventions: camelCase methods and getters, snake_case or camelCase option keys (through `opt`), and Python's constant names.

- [ ] **Step 1: Write the failing browser tests**

Append to `js/test/tests.js`, before `export async function run`:

```js
test('format caps', async () => {
  const caps = cs.getFormatCaps(cs.R8G8B8A8_UNORM);
  assert(caps.sampled && caps.render && caps.copy, `RGBA8 ${JSON.stringify(caps)}`);
  const none = cs.getFormatCaps(cs.NV12);
  assert(!none.sampled && !none.copy, 'NV12 is unsupported on WebGPU');
  assert(cs.getBlockSize(cs.BC7_UNORM) === 16 && cs.getBlockExtent(cs.ASTC_6X6_UNORM).join() === '6,6', 'block metadata');
  if (cs.getFormatCaps(cs.BC7_UNORM).sampled) {
    const t = new cs.Texture2D(8, 8, cs.BC7_UNORM);
    const l = t.planeLayout();
    assert(l.blocksWide === 2 && l.blocksHigh === 2 && l.blockSize === 16 && l.rowPitch === 256, `BC7 layout ${JSON.stringify(l)}`);
  }
});

test('views: one slice and one mip', async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main() { output[0] = textureLoad(source, vec2<i32>(0, 0), 0); }`);
  const t = new cs.Texture2D(4, 4, cs.R32G32B32A32_FLOAT, { slices: 3, mips: 2 });
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  for (let s = 0; s < 3; s++) {
    for (let m = 0; m < 2; m++) {
      const side = 4 >> m;
      const l = t.planeLayout(m);
      up.upload2d(new Float32Array(side * side * 4).fill(s * 10 + m), l.rowPitch, side, side, 16);
      up.copyTo(t, { dst_slice: s, dst_mip: m });
    }
  }
  const out = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  new cs.Compute(shader, { srv: [t.view({ slices: [2, 3], mips: [1, 2] })], uav: [out] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  assertEqual(f32(await rb.readback()), [21, 21, 21, 21]);
  await assertRejects(() => t.view({ slices: [2, 5] }), /slice/);
  await assertRejects(() => t.view({ format: cs.R32G32B32A32_UINT }), /mutable_format|format/);
});

test('samplers: mip filter, border, errors', async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main() {
  output[0] = textureSampleLevel(source, smp, vec2<f32>(0.5, 0.5), 0.5);
  output[1] = textureSampleLevel(source, smp, vec2<f32>(1.5, -0.5), 0.0);
}`);
  // RGBA8 is filterable everywhere; WebGPU filters RGBA32F only with float32-filterable
  const t = new cs.Texture2D(2, 2, cs.R8G8B8A8_UNORM, { mips: 2 });
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  up.upload2d(new Uint8Array(16).fill(0), t.planeLayout(0).rowPitch, 2, 2, 4);
  up.copyTo(t, { dst_mip: 0 });
  up.upload2d(new Uint8Array(4).fill(255), t.planeLayout(1).rowPitch, 1, 1, 4);
  up.copyTo(t, { dst_mip: 1 });
  const linear = { filter_min: cs.SAMPLER_FILTER_LINEAR, filter_mag: cs.SAMPLER_FILTER_LINEAR, filter_mip: cs.SAMPLER_FILTER_LINEAR };
  let sampler;
  try {
    sampler = new cs.Sampler({ ...linear, address_mode_u: cs.SAMPLER_ADDRESS_MODE_BORDER, address_mode_v: cs.SAMPLER_ADDRESS_MODE_BORDER, border: cs.SAMPLER_BORDER_COLOR_OPAQUE_WHITE });
  } catch (e) {
    assert(/border/.test(String(e.message || e)), `unexpected error: ${e.message || e}`);
    sampler = null; // WebGPU has no border colours without the native-only feature
  }
  if (sampler) {
    const out = new cs.Buffer(32);
    const rb = new cs.Buffer(32, cs.HEAP_READBACK);
    new cs.Compute(shader, { srv: [t], uav: [out], samplers: [sampler] }).dispatch(1, 1, 1);
    out.copyTo(rb);
    const r = f32(await rb.readback());
    assert(Math.abs(r[0] - 0.5) < 0.02, `trilinear at LOD 0.5: ${r[0]}`); // 8-bit filtering: 127 or 128 of 255
    assertEqual(r.slice(4), [1, 1, 1, 1], 'border');
  }
  // with clamp instead of a border, the mip filter alone
  const clamped = new cs.Sampler({ ...linear, address_mode_u: cs.SAMPLER_ADDRESS_MODE_CLAMP, address_mode_v: cs.SAMPLER_ADDRESS_MODE_CLAMP });
  const out = new cs.Buffer(32);
  const rb = new cs.Buffer(32, cs.HEAP_READBACK);
  new cs.Compute(shader, { srv: [t], uav: [out], samplers: [clamped] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  assert(Math.abs(f32(await rb.readback())[0] - 0.5) < 0.02, 'trilinear at LOD 0.5 (clamp)');
  new cs.Sampler({ ...linear, anisotropy: 16 });
  await assertRejects(() => new cs.Sampler({ anisotropy: 4 }), /anisotropy/);
  await assertRejects(() => new cs.Sampler({ lod_min: 2, lod_max: 1 }), /lod/i);
});

test('comparison sampler over a cleared depth target', async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var smp: sampler_comparison;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(1)
fn main() {
  output[0] = textureSampleCompareLevel(depth, smp, vec2<f32>(0.5, 0.5), 0.4);
  output[1] = textureSampleCompareLevel(depth, smp, vec2<f32>(0.5, 0.5), 0.6);
}`);
  const d = new cs.Texture2D(4, 4, cs.D32_FLOAT);
  const list = new cs.CommandList();
  list.beginRender({ color: [], depth: { view: d, load: 0.5 } });
  list.endRender();
  await list.submit();
  const out = new cs.Buffer(8, { stride: 4 });
  const rb = new cs.Buffer(8, cs.HEAP_READBACK);
  new cs.Compute(shader, { srv: [d], uav: [out], samplers: [new cs.Sampler({ compare: 'less-equal' })] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  // less-equal passes when the reference is <= the stored depth
  assertEqual(f32(await rb.readback()), [1, 0]);
});
```

Check `CommandList`'s JS API for how a list is submitted and awaited (`grep -n "submit" js/compushady.js`), and match it.

Build (`node js/build.mjs`) and open `test/index.html` in the browser pane. Expected: the four new tests fail, because `getFormatCaps`, `NV12` and `planeLayout` don't exist yet, and the rest pass.

- [ ] **Step 2: The wasm layer (`crates/compushady-wasm/src/lib.rs`)**

`createTexture` gains mips and the mutable flag:

```rust
    /// `dimension`: 1, 2 or 3; `mips` 0 or 1 is one level.
    #[wasm_bindgen(js_name = createTexture)]
    pub fn create_texture(&self, dimension: u32, width: u32, height: u32, depth: u32, format: u32, slices: u32, mips: u32, mutable_format: bool) -> Result<Resource, JsError> {
        let format = cs::Format(format);
        let mut desc = match dimension {
            1 => cs::TextureDesc::d1(width, format),
            2 => cs::TextureDesc::d2(width, height, format),
            3 => cs::TextureDesc::d3(width, height, depth, format),
            _ => return Err(JsError::new("invalid texture dimension")),
        }
        .with_slices(slices.max(1))
        .with_mutable_format(mutable_format);
        desc.mips = mips.max(1);
        Ok(Resource { inner: self.inner.create_texture(desc).map_err(js_err)?, device: self.inner.clone() })
    }
```

`createSampler` takes the description as numbers:

```rust
    /// `desc`: address u, v, w (0 wrap, 1 mirror, 2 clamp, 3 border), filter min, mag, mip
    /// (0 point, 1 linear), anisotropy, compare (a compare-op index, -1 none), lod min, lod max,
    /// border (0 transparent black, 1 opaque black, 2 opaque white). Missing values are defaults.
    #[wasm_bindgen(js_name = createSampler)]
    pub fn create_sampler(&self, desc: &[f64]) -> Result<Sampler, JsError> {
        let v = |i: usize, default: f64| desc.get(i).copied().unwrap_or(default);
        let address = |x: f64| match x as u32 {
            0 => Ok(cs::AddressMode::Wrap),
            1 => Ok(cs::AddressMode::Mirror),
            2 => Ok(cs::AddressMode::Clamp),
            3 => Ok(cs::AddressMode::Border),
            _ => Err(JsError::new("invalid sampler address mode")),
        };
        let filter = |x: f64| match x as u32 {
            0 => Ok(cs::Filter::Point),
            1 => Ok(cs::Filter::Linear),
            _ => Err(JsError::new("invalid sampler filter")),
        };
        let compare = match v(7, -1.0) {
            c if c < 0.0 => None,
            c => Some(compare_op(c as u32)?),
        };
        let border = match v(10, 0.0) as u32 {
            0 => cs::BorderColor::TransparentBlack,
            1 => cs::BorderColor::OpaqueBlack,
            2 => cs::BorderColor::OpaqueWhite,
            _ => return Err(JsError::new("invalid sampler border colour")),
        };
        let desc = cs::SamplerDesc {
            address_mode_u: address(v(0, 0.0))?,
            address_mode_v: address(v(1, 0.0))?,
            address_mode_w: address(v(2, 0.0))?,
            filter_min: filter(v(3, 0.0))?,
            filter_mag: filter(v(4, 0.0))?,
            filter_mip: filter(v(5, 0.0))?,
            anisotropy: v(6, 0.0) as u32,
            compare,
            lod_min: v(8, 0.0) as f32,
            lod_max: v(9, f32::MAX as f64) as f32,
            border,
        };
        Ok(Sampler { inner: self.inner.create_sampler(desc).map_err(js_err)? })
    }

    /// The format's capabilities as bits: 1 sampled, 2 filterable, 4 storage, 8 storage
    /// read-write, 16 render, 32 blend, 64 depth, 128 copy.
    #[wasm_bindgen(js_name = formatCaps)]
    pub fn format_caps(&self, format: u32) -> u32 {
        let c = self.inner.format_caps(cs::Format(format));
        [c.sampled, c.filterable, c.storage, c.storage_read_write, c.render, c.blend, c.depth, c.copy]
            .iter()
            .enumerate()
            .map(|(i, &b)| (b as u32) << i)
            .sum()
    }
```

`compare_op` is the function the rasterizer's `depth` binding already uses to map its compare index (`grep -n "CompareOp" crates/compushady-wasm/src/lib.rs`). If that mapping is inline there, move it into a `fn compare_op(v: u32) -> Result<cs::CompareOp, JsError>` and use it in both places. Its order is the order of `COMPARE_OPS` in `compushady.js`.

`Resource` methods:

```rust
    /// `desc`: mip start, mip count (0: to the end), slice start, slice count (0: to the end),
    /// format (0: the texture's), plane (0 all, 1 depth, 2 stencil, 3 y, 4 uv), array (0 auto,
    /// 1 array, 2 not an array).
    pub fn view(&self, desc: &[f64]) -> Result<Resource, JsError> {
        let v = |i: usize| desc.get(i).copied().unwrap_or(0.0) as u32;
        let end = |start: u32, count: u32| if count == 0 { u32::MAX } else { start.saturating_add(count) };
        let mut d = cs::ViewDesc::new().with_mips(v(0)..end(v(0), v(1))).with_slices(v(2)..end(v(2), v(3))).with_plane(plane(v(5))?);
        if v(4) != 0 {
            d = d.with_format(cs::Format(v(4)));
        }
        match v(6) {
            0 => {}
            1 => d = d.with_array(true),
            2 => d = d.with_array(false),
            _ => return Err(JsError::new("invalid view array (0 auto, 1 array, 2 not an array)")),
        }
        Ok(Resource { inner: self.inner.view(&d).map_err(js_err)?, device: self.device.clone() })
    }

    /// width, height, blocks wide, blocks high, block size, row pitch, size.
    #[wasm_bindgen(js_name = planeLayout)]
    pub fn plane_layout(&self, mip: u32, plane_id: u32) -> Result<Vec<f64>, JsError> {
        let l = self.inner.plane_layout(mip, plane(plane_id)?).map_err(js_err)?;
        Ok(vec![l.width as f64, l.height as f64, l.blocks_wide as f64, l.blocks_high as f64, l.block_size as f64, l.row_pitch as f64, l.size as f64])
    }
```

with:

```rust
fn plane(v: u32) -> Result<cs::Plane, JsError> {
    cs::Plane::from_u32(v).ok_or_else(|| JsError::new("invalid plane (0 all, 1 depth, 2 stencil, 3 y, 4 uv)"))
}
```

- **Copy regions:** `copy_region` returns `Result<cs::CopyRegion, JsError>` and reads `src_plane: plane(v(16) as u32)?, dst_plane: plane(v(17) as u32)?`. Its three callers (`copyTo`, `copyToSubmit`, `CommandList.copy`) add `?`. Update the doc comment on `copyTo` to list the 18 values.
- **Depth target:** `RenderTargets.depth_target` holds `(cs::Resource, cs::Load<f32>, bool, cs::Load<u8>)`:

```rust
    /// Set the depth target; `load_op`: 0 = load, 1 = clear to `value`, 2 = don't care; the
    /// stencil the same with `stencil_value` (depth-stencil formats; others take 2).
    pub fn depth(&mut self, view: &Resource, load_op: u32, value: f32, store: bool, stencil_op: u32, stencil_value: u32) -> Result<(), JsError> {
        self.depth_target = Some((view.inner.clone(), load(load_op, value)?, store, load(stencil_op, stencil_value.min(255) as u8)?));
        Ok(())
    }
```

`begin_render` maps it as `cs::DepthTarget { view, load: *load, store: *store, stencil: *stencil }`.

Build: `node js/build.mjs`. Expected: builds.

- [ ] **Step 3: The JS layer (`js/compushady.js`, `js/compushady.d.ts`)**

Constants, after `SAMPLER_ADDRESS_MODE_CLAMP`:

```js
export const SAMPLER_ADDRESS_MODE_BORDER = 3;

export const SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK = 0;
export const SAMPLER_BORDER_COLOR_OPAQUE_BLACK = 1;
export const SAMPLER_BORDER_COLOR_OPAQUE_WHITE = 2;

export const PLANE_ALL = 0;
export const PLANE_DEPTH = 1;
export const PLANE_STENCIL = 2;
export const PLANE_Y = 3;
export const PLANE_UV = 4;
```

- **Regions:** `REGION` gains `'src_mip', 'dst_mip', 'src_plane', 'dst_plane'` after `'dst_slice'`. The wasm layer already reads indices 14 and 15 as mips, so this also exposes those.
- **Textures:** `texture()` passes `opt(options, 'mips', 1)` and `opt(options, 'mutable_format', false)` to `createTexture`.
- **`Resource` methods:**

```js
  /**
   * A view to bind: `{mips: [start, stop], slices: [start, stop], format, plane, array}` (all
   * optional; `array` true or false forces an array view or not). Views cannot be copied.
   */
  view(options = {}) {
    const span = (r) => (r ? [r[0], r[1] - r[0]] : [0, 0]);
    const [mipStart, mipCount] = span(options.mips);
    const [sliceStart, sliceCount] = span(options.slices);
    const array = options.array === undefined ? 0 : options.array ? 1 : 2;
    const view = Object.create(Object.getPrototypeOf(this));
    view.device = this.device;
    view.handle = this.handle.view(Float64Array.of(mipStart, mipCount, sliceStart, sliceCount, options.format ?? 0, options.plane ?? PLANE_ALL, array));
    view.parent = this;
    return view;
  }
  /** Size, blocks and row pitch of one mip and plane in a buffer (what `copyTo` uses). */
  planeLayout(mip = 0, plane = PLANE_ALL) {
    const [width, height, blocksWide, blocksHigh, blockSize, rowPitch, size] = this.handle.planeLayout(mip, plane);
    return { width, height, blocksWide, blocksHigh, blockSize, rowPitch, size };
  }
```

- **Module-level:**

```js
const CAPS = ['sampled', 'filterable', 'storage', 'storageReadWrite', 'render', 'blend', 'depth', 'copy'];

/** What `format` can do on `device` (default: the current one). */
export function getFormatCaps(format, device = undefined) {
  const bits = (device || getCurrentDevice()).handle.formatCaps(format);
  return Object.fromEntries(CAPS.map((name, i) => [name, (bits & (1 << i)) !== 0]));
}
```

- **`Sampler`:** the options form reads the new keys; the positional form keeps its five arguments:

```js
    let more = {};
    if (isOptions(addressModeU)) {
      const o = addressModeU;
      addressModeU = opt(o, 'address_mode_u', SAMPLER_ADDRESS_MODE_WRAP);
      addressModeV = opt(o, 'address_mode_v', SAMPLER_ADDRESS_MODE_WRAP);
      addressModeW = opt(o, 'address_mode_w', SAMPLER_ADDRESS_MODE_WRAP);
      filterMin = opt(o, 'filter_min', SAMPLER_FILTER_POINT);
      filterMag = opt(o, 'filter_mag', SAMPLER_FILTER_POINT);
      device = o.device;
      more = o;
    }
    const compare = opt(more, 'compare', undefined);
    this.device = device || getCurrentDevice();
    this.handle = this.device.handle.createSampler(Float64Array.of(
      addressModeU, addressModeV, addressModeW, filterMin, filterMag,
      opt(more, 'filter_mip', SAMPLER_FILTER_POINT), opt(more, 'anisotropy', 0),
      compare === undefined ? -1 : named(COMPARE_OPS, compare, 'compare op'),
      opt(more, 'lod_min', 0), opt(more, 'lod_max', 3.4028234663852886e38), opt(more, 'border', SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK)));
```

`COMPARE_OPS` and `named` are defined above `Sampler` in the file; if not, move the `Sampler` class below them.

- **`beginRender`:** the depth target's stencil:

```js
      if (desc.depth) {
        const [op, value] = loadOp(desc.depth.load, 'depth target');
        const [sop, svalue] = desc.depth.stencil === undefined ? [2, 0] : loadOp(desc.depth.stencil, 'stencil');
        targets.depth(desc.depth.view.handle, op, op === 1 ? value : 0, desc.depth.store ?? true, sop, sop === 1 ? svalue : 0);
      }
```

`loadOp` accepts a number as a clear value. Check that it does for the depth case (`grep -n "function loadOp" -A12 js/compushady.js`); the stencil uses the same branch.

- **`compushady.d.ts`:**

```ts
export declare const SAMPLER_ADDRESS_MODE_BORDER: 3;
export declare const SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK: 0;
export declare const SAMPLER_BORDER_COLOR_OPAQUE_BLACK: 1;
export declare const SAMPLER_BORDER_COLOR_OPAQUE_WHITE: 2;
export declare const PLANE_ALL: 0;
export declare const PLANE_DEPTH: 1;
export declare const PLANE_STENCIL: 2;
export declare const PLANE_Y: 3;
export declare const PLANE_UV: 4;
export type Plane = 0 | 1 | 2 | 3 | 4;

export interface FormatCaps {
  sampled: boolean;
  filterable: boolean;
  storage: boolean;
  storageReadWrite: boolean;
  render: boolean;
  blend: boolean;
  depth: boolean;
  copy: boolean;
}
export declare function getFormatCaps(format: number, device?: Device): FormatCaps;

export interface SubresourceLayout {
  width: number;
  height: number;
  blocksWide: number;
  blocksHigh: number;
  blockSize: number;
  rowPitch: number;
  size: number;
}

export interface ViewOptions {
  mips?: [number, number];
  slices?: [number, number];
  format?: number;
  plane?: Plane;
  array?: boolean;
}
```

- `CopyRegion` gains `src_mip?`, `dst_mip?`, `src_plane?: Plane`, `dst_plane?: Plane`.
- `Resource` gains `view(options?: ViewOptions): this;` and `planeLayout(mip?: number, plane?: Plane): SubresourceLayout;`.
- `TextureOptions` gains `mips?: number; mutable_format?: boolean; mutableFormat?: boolean;`.
- `SamplerOptions` gains `filter_mip?`, `anisotropy?`, `compare?: CompareOp`, `lod_min?`, `lod_max?`, `border?`, each also in camelCase. Use the compare-op type the rasterizer depth state already declares (`grep -n "less-equal" js/compushady.d.ts`).
- The depth target type gains `stencil?: 'load' | 'dont-care' | number`.

- [ ] **Step 4: Generate `formats.js` and `formats.d.ts`**

`js/gen-formats.mjs`:

```js
// Write formats.js and formats.d.ts from python/compushady/formats.py: `node gen-formats.mjs`.
import { execFileSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = path.resolve(here, '..', 'python', 'compushady', 'formats.py');
const python = process.env.PYTHON || 'python';
const dump = `
import json, runpy, sys
g = runpy.run_path(sys.argv[1])
names = [(k, v) for k, v in g.items() if k.isupper() and isinstance(v, int)]
print(json.dumps({"names": names, "pixel": g["_pixel_size"], "blocks": g["_blocks"]}))
`;
const { names, pixel, blocks } = JSON.parse(execFileSync(python, ['-I', '-c', dump, source], { encoding: 'utf8' }));
const nameOf = Object.fromEntries(names.map(([k, v]) => [v, k]));
const header = '// Pixel formats (DXGI values, as in compushady.formats; compushady-only values for formats\n'
  + '// DXGI lacks). Generated from python/compushady/formats.py by gen-formats.mjs: do not edit.\n';

let js = header + '\n';
for (const [k, v] of names) js += `export const ${k} = ${v};\n`;
js += '\nconst PIXEL_SIZE = {\n';
for (const [v, size] of Object.entries(pixel)) js += `  [${nameOf[v]}]: ${size},\n`;
js += '};\n\n// [bytes per block, block width, block height]\nconst BLOCKS = {\n';
for (const [v, [size, w, h]] of Object.entries(blocks)) js += `  [${nameOf[v]}]: [${size}, ${w}, ${h}],\n`;
js += `};

/** Bytes per pixel of \`format\` (not for block-compressed or planar formats). */
export function getPixelSize(format) {
  const size = PIXEL_SIZE[format];
  if (size === undefined) throw new Error(\`unknown pixel format \${format}\`);
  return size;
}

/** Bytes per block of \`format\` (per pixel for uncompressed formats). */
export function getBlockSize(format) {
  return BLOCKS[format] ? BLOCKS[format][0] : getPixelSize(format);
}

/** [width, height] of a block of \`format\` in texels ([1, 1] for uncompressed formats). */
export function getBlockExtent(format) {
  return BLOCKS[format] ? [BLOCKS[format][1], BLOCKS[format][2]] : [1, 1];
}
`;

let dts = header + '\n';
for (const [k, v] of names) dts += `export declare const ${k}: ${v};\n`;
dts += `
/** Bytes per pixel of \`format\` (not for block-compressed or planar formats). */
export declare function getPixelSize(format: number): number;
/** Bytes per block of \`format\` (per pixel for uncompressed formats). */
export declare function getBlockSize(format: number): number;
/** [width, height] of a block of \`format\` in texels. */
export declare function getBlockExtent(format: number): [number, number];
`;

writeFileSync(path.join(here, 'formats.js'), js);
writeFileSync(path.join(here, 'formats.d.ts'), dts);
console.log(`wrote ${names.length} formats`);
```

`formats.py` has no imports, so `runpy.run_path` runs it alone, without loading the native library. `python -I` keeps the working directory out of `sys.path`. Hex values come out as decimal, which JS reads the same.

```bash
cd js && node gen-formats.mjs && git diff --stat -- formats.js formats.d.ts
```

Expected: `wrote 116 formats`. The diff only adds lines, plus the header and the two new functions; the 45 existing constants keep their values. Check with `git diff -- js/formats.js | grep "^-export"`, which must print nothing.

- [ ] **Step 5: Run the browser suite**

```bash
node js/build.mjs
```

Then run the suite in the browser pane, as in Step 1. Expected: every test passes, the four new ones included.
- `format caps` checks BC7 only where the adapter has `texture-compression-bc`.
- `samplers` skips the border part where the browser lacks clamp-to-border, since WebGPU has no border colours.
- `comparison sampler` needs the wgpu reflection to map `texture_depth_2d` to a depth sample type and `sampler_comparison` to `SamplerBindingType::Comparison`. Task 18 set `Comparison` for samplers with `compare`; if binding validation still fails, the texture side is missing. Add it in the wgpu backend's binding reflection (`grep -n "SamplerBindingType\|TextureSampleType" crates/compushady/src/backend/wgpu/*.rs`), and include the backend file in the commit.

The browser console must show no WebGPU validation error or uncaptured error: `read_console_messages` with `onlyErrors`.

- [ ] **Step 6: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Do not commit until it is green. Expected: Task 20's counts everywhere; the WASM build with no new warnings; and the browser suite green, with the four new tests. If Step 5 touched the wgpu backend, the wgpu lines of W, L and M cover that change.

- [ ] **Step 7: Commit**

```bash
git add -- js/gen-formats.mjs
git commit -m "JS: texture mips and mutable formats, sampler options, views, format caps, plane layouts and copies, stencil" -- crates/compushady-wasm/src/lib.rs js/compushady.js js/compushady.d.ts js/formats.js js/formats.d.ts js/gen-formats.mjs js/test/tests.js
# add crates/compushady/src/backend/wgpu if Step 5 changed it
```

---

### Task 22: Validation test, docs, final cross-platform run

**Files:**
- Modify: `crates/compushady/tests/views.rs`: a `validation_is_clean` test over the new paths.
- Modify: `README.md`:
  - "Texture arrays and mips" becomes "Texture arrays, mips and views";
  - "Copies": planes and blocks;
  - `compushady.Sampler`: the new keywords;
  - a new "Formats" section after "Copies";
  - "wgpu / WebGPU limits";
  - the Rust section: a view and sampler example.
- Modify: `js/README.md`: the new options, in its API list.
- Test: the full gate, with the skip list checked.

There is no `CHANGELOG.md` (checked with `ls` at the repository root). The compatibility notes of spec §9 go into the README's Rust section instead, as the render-pass step did.

**Interfaces:**
- Consumes: everything above.
- Produces: nothing for other tasks.

- [ ] **Step 1: Write the validation test**

Append to `views.rs`. It follows `render_pass.rs`'s `validation_is_clean`: the same filters, and the same switch (`COMPUSHADY_TEST_DEBUG=1`, with `COMPUSHADY_SYNC_VALIDATION=1` for D3D12 GPU-based validation and `VK_LAYER_VALIDATE_SYNC=1` for Vulkan synchronization validation). It covers:
- passes into slice views;
- a depth-stencil pass with a stencil clear;
- sampling both planes;
- a per-plane copy;
- a mip-range view sampled after a write to another mip.

```rust
/// Validation over the paths of this step: slice-view targets, a depth-stencil pass with a
/// stencil clear, plane views sampled by compute, a per-plane copy, and a mip-range view
/// sampled after a copy into one of its mips. Runs with COMPUSHADY_TEST_DEBUG=1, like
/// render_pass.rs's validation_is_clean, whose filters it shares.
#[test]
fn validation_is_clean() {
    if !shaders::dxc::available() || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
        println!("validation_is_clean skipped (needs COMPUSHADY_TEST_DEBUG=1)");
        return;
    }
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| {
        !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"))
    };
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reported = |m: &str| (hazard(m) || m.contains("VUID-")) && !known_false(m);
    for device in command_list_devices() {
        let b = device.backend();
        // slice views as targets
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        let slices = (0..4).map(|s| t.view(&ViewDesc::new().with_slices(s..s + 1))).collect::<Result<Vec<_>>>().unwrap();
        let mut list = device.create_command_list().unwrap();
        for s in &slices {
            clear_slice(&mut list, s, [0.0, 0.0, 1.0, 1.0]);
        }
        clear_slice(&mut list, &slices[2], [1.0, 0.0, 0.0, 1.0]);
        // a depth-stencil pass with a stencil clear
        let ds = [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT].into_iter().find(|f| {
            let c = device.format_caps(*f);
            c.depth && c.sampled
        });
        let ds = ds.map(|f| device.create_texture(TextureDesc::d2(4, 4, f)).unwrap());
        if let Some(ds) = &ds {
            list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: ds, load: Load::Clear(0.5), store: true, stencil: Load::Clear(7) }) }).unwrap();
            list.end_render().unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(texel(&device, &t, 0, 2), [255, 0, 0, 255], "{b:?}: slice 2");
        // both planes sampled, then a per-plane copy
        if let Some(ds) = &ds {
            let (d, s) = (ds.view(&ViewDesc::new().with_plane(Plane::Depth)).unwrap(), ds.view(&ViewDesc::new().with_plane(Plane::Stencil)).unwrap());
            let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
            device.create_compute(&shaders::hlsl(DEPTH_STENCIL, "main", "cs_6_0"), ComputeDesc { srv: &[&d, &s], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(floats(&device, &out, 2)[1], 7.0, "{b:?}: stencil");
            let l = ds.plane_layout(0, Plane::Stencil).unwrap();
            let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            ds.copy_to(&rb, &CopyRegion { src_plane: Plane::Stencil, ..Default::default() }).unwrap();
        }
        // a mip-range view sampled after a copy into its second mip
        let m = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(3)).unwrap();
        fill(&device, &m, 1, 0, [255, 255, 0, 255]);
        let v = m.view(&ViewDesc::new().with_mips(1..3)).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let s = device.create_sampler(SamplerDesc::default()).unwrap();
        device.create_compute(&shaders::hlsl(SAMPLE_LEVEL, "main", "cs_6_0"), ComputeDesc { srv: &[&v], uav: &[&out], samplers: &[&s], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        let _ = floats(&device, &out, 4);
        let messages = device.debug_messages();
        let reports: Vec<&String> = messages.iter().filter(|m| reported(m)).collect();
        println!("{b:?}: {} validation messages, {} reported", messages.len(), reports.len());
        for m in messages.iter().filter(|m| !reported(m)) {
            println!("  not reported: {}", m.chars().take(160).collect::<String>());
        }
        assert!(reports.is_empty(), "{b:?} validation reports:\n{reports:#?}");
    }
}
```

Every backend has slice views by now, so a failure to make one is a failure here, not a skip. `fill`, `texel`, `floats`, `RGBA` and `SAMPLE_LEVEL` come from Task 4; `command_list_devices`, `clear_slice` and `DEPTH_STENCIL` from Task 5. The file's `clean()` helper does the same filtering per test; this test also prints what it did not report, which is what the final run reads. Check that `SAMPLE_LEVEL`'s bindings are one SRV, one sampler and one structured UAV of `float4` (`grep -n "const SAMPLE_LEVEL" -A12 crates/compushady/tests/views.rs`). If its push constants or registers differ, pass what `mip_range_view` passes. With `--test-threads=1`, as the render-pass gate runs it, the Vulkan messages are only this test's.

- [ ] **Step 2: Quick loop**

Pass the GPU check first (Global Constraints).

```bash
for b in d3d12 vulkan wgpu; do COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_SYNC_VALIDATION=1 VK_LAYER_VALIDATE_SYNC=1 COMPUSHADY_TEST_BACKEND=$b CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test views validation_is_clean -- --nocapture --test-threads=1 2>&1 | grep -E "^test result|validation messages|reported|FAILED|panicked"; done
```

Expected: `0 reported` on each backend. If something is reported, fix the backend: a hazard means a barrier is missing or covers the wrong subresource. Never filter a real hazard. Only performance hints may be filtered, each with a comment, as `mesh.rs` does.

- [ ] **Step 3: Docs**

`README.md`:
- **"Texture arrays and mips"** becomes "Texture arrays, mips and views". Keep the existing example, and add:

````markdown
`texture.view(...)` binds part of a texture: a mip range, a slice range, one plane of a
depth-stencil or NV12 texture, or the texture in another format of its family (create it with
`mutable_format=True`). A view used as a render target or a UAV covers one mip; as a render
target, one slice too.

```py
shadow = Texture2D(1024, 1024, D32_FLOAT, slices=4)
cascade2 = shadow.view(slices=(2, 3))                    # render into one slice
chain = texture.view(mips=(1, 4))                        # SampleLevel sees mips 1..3
depth = depth_stencil.view(plane=PLANE_DEPTH)            # sample the depth plane
stencil = depth_stencil.view(plane=PLANE_STENCIL)        # Texture2D<uint>, stencil in .r
srgb = Texture2D(256, 256, R8G8B8A8_UNORM, mutable_format=True).view(format=R8G8B8A8_UNORM_SRGB)
```

A view of a view is an error, and views cannot be copied: copy the texture with `src_mip`,
`src_slice` and `src_plane`.
````

- **"Copies":** add `src_plane`, `dst_plane` (`PLANE_*`) to the list, and this paragraph:

```markdown
Block-compressed textures (BC, ETC2/EAC, ASTC) copy in whole blocks: origins and sizes are
multiples of the block size, except where a region reaches the edge of the mip. In buffers,
rows are rows of blocks: `texture.plane_layout(mip, plane)` gives `row_pitch`, `blocks_wide`,
`blocks_high`, `block_size` and `size`, and `upload2d(data, texture=texture)` /
`readback2d(texture=texture)` use them. A depth-stencil texture copies one plane at a time.
```

- **New "Formats" section, after "Copies":**

````markdown
### Formats and capabilities

`compushady.formats` has the DXGI-numbered formats plus BC1–7, ETC2/EAC, ASTC (every block size,
`_UNORM`, `_UNORM_SRGB` and `_HDR`), `R9G9B9E5_SHAREDEXP`, `R11G11B10_FLOAT`, the depth-stencil
formats `D24_UNORM_S8_UINT` and `D32_FLOAT_S8X24_UINT`, and the planar `NV12`. Support varies
with the device: ask before using a format.

```py
caps = get_format_caps(BC7_UNORM)   # sampled, filterable, storage, storage_read_write,
if caps.sampled:                    # render, blend, depth, copy
    texture = Texture2D(1024, 1024, BC7_UNORM)
```

Creating a texture in a format with no capabilities fails with `NotImplementedError`. Expect BC
on desktop GPUs; ETC2/EAC and ASTC on Apple GPUs (Metal and MoltenVK); `D24_UNORM_S8_UINT`
nowhere on Apple silicon and AMD Vulkan; `NV12` everywhere but wgpu.
````

- **`compushady.Sampler`:** after the bullets, add the new keywords:

```markdown
* `filter_mip`: `SAMPLER_FILTER_POINT` (default) or `SAMPLER_FILTER_LINEAR` between mips
* `anisotropy`: 2..16 (0 or 1 is off); needs every filter linear
* `compare`: a `COMPARE_*` value makes a comparison sampler (`SamplerComparisonState`,
  `SampleCmpLevelZero`)
* `lod_min`, `lod_max`: the mip range sampled (default: all of it)
* `SAMPLER_ADDRESS_MODE_BORDER` with `border`: `SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK`
  (default), `_OPAQUE_BLACK` or `_OPAQUE_WHITE`
```

- **"wgpu / WebGPU limits":** add:

```markdown
* no `D24_UNORM_S8_UINT` or `NV12`; views change format only to the sRGB twin; the depth plane of
  `D32_FLOAT_S8X24_UINT` cannot be uploaded; border colours only where the adapter has them
  (never in browsers)
```

- **Rust section:** after the render-pass example:

````markdown
Views, depth-stencil targets and the new sampler fields:

```rust
let shadow = device.create_texture(TextureDesc::d2(1024, 1024, Format::D32_FLOAT_S8X24_UINT).with_slices(4))?;
let cascade = shadow.view(&ViewDesc::new().with_slices(2..3))?;
list.begin_render(&RenderPassDesc {
    color: &[],
    depth: Some(DepthTarget { view: &cascade, load: Load::Clear(1.0), store: true, stencil: Load::Clear(0) }),
})?;
let depth = shadow.view(&ViewDesc::new().with_plane(Plane::Depth))?;
let compare = device.create_sampler(SamplerDesc { compare: Some(CompareOp::LessEqual), filter_min: Filter::Linear, filter_mag: Filter::Linear, ..Default::default() })?;
```

`SamplerDesc`, `TextureDesc`, `CopyRegion` and `DepthTarget` gained fields: struct literals
without `..Default::default()` no longer compile (`DepthTarget::new` gives a don't-care stencil).
`Format::pixel_size()` is `None` for block-compressed and planar formats; use `plane_layout`.
````

- **`js/README.md`:** in its API list, add `getFormatCaps`, `resource.view({...})`, `resource.planeLayout()`, the `Sampler` options, the texture `mips` / `mutable_format` options, region `src_plane` / `dst_plane`, and the depth-target `stencil`. Mention that `formats.js` is generated by `node gen-formats.mjs`.

Check that every Python name in the README exists: `python -c "import compushady as c, compushady.formats as f; print(c.PLANE_DEPTH, c.get_format_caps, f.BC7_UNORM, f.R8G8B8A8_UNORM_SRGB)"`.

- [ ] **Step 4: The full gate, with the skip list checked**

Run the full gate: W, WASM (with the browser suite), L and M (Global Constraints). Do not commit until it is green. This is the final run, so keep its output: add `| tee <log>` before each Rust line's `grep`, one log per platform and backend (`R:/cs-final-d3d12.log`, `R:/cs-final-wgpu-dx12.log`, and so on; on Linux and the Mac under `/var/tmp/roberto-br/` and `~/`). Python's wgpu runs on Linux and the Mac (`COMPUSHADY_BACKEND=wgpu`) are part of it.

Then compare the skips with what each backend should lack: `grep -h "skipped:" R:/cs-final-*.log | sort | uniq -c`, and the same on the Linux and Mac logs. Python's skips (`python -m unittest -v`, the `skipped` lines of `test_formats_views` and `test_capi`) follow the same table.

| Backend | Expected `skipped:` lines (nothing else) |
|---|---|
| D3D12 | ETC2/EAC and ASTC formats |
| Vulkan, Windows (NVIDIA) | ETC2/EAC and ASTC formats, unless the driver reports them |
| Vulkan, Linux (both render paths) | ETC2/EAC and ASTC; D24S8 if the GPU is AMD. Compare with `vulkaninfo \| grep -i "textureCompression\|D24_UNORM_S8"` |
| Vulkan, MoltenVK | D24S8 |
| Metal (M2) | D24S8 |
| wgpu (each) | D24S8, NV12, the D32S8 depth-plane upload, ETC2/EAC and ASTC on non-Apple adapters, border colours where the adapter lacks `ADDRESS_MODE_CLAMP_TO_BORDER`, the family-format view case, and what the backend under it lacks |

Any other `skipped:` line is a bug: a backend that refuses something its caps or the spec say it supports. Fix it, and run the gate again, before committing. The existing suites' counts equal Task 1's baseline, plus the new tests. Write the counts and the skip lines per platform and backend into the body of the Step 5 commit message.

- [ ] **Step 5: Commit**

```bash
git commit -m "Validate views, depth-stencil passes and plane copies; document formats, views and samplers" -- crates/compushady/tests/views.rs README.md js/README.md
```

Add any backend file fixed in Step 2 or Step 4 to the paths.

Do not push: ask first.

---

## Self-review

**Spec coverage:**

| Spec | Tasks |
|---|---|
| §3.1 new format constants | 1 (Rust table, 116 formats), 20 (`formats.py`), 21 (`formats.js`, generated) |
| §3.2 metadata (block extent and size, planes, sRGB, families) | 1 |
| §3.3 texture creation rules | 2 (`check_texture`: shapes, mips, sparse, `mutable_format`), 4 (formats with no caps are `Unsupported`) |
| §3.4 copies, uploads and readbacks in blocks | 2 (`resolve_copy`, `plane_layout`), 7, 10, 13, 16 (block copies), 8, 11, 14, 17 (plane copies), 20–21 (`upload2d`/`readback2d` with `texture=`) |
| §4.1 views, and what each shape can bind as | 4 (`ViewDesc`, `resolve_view`, `check_bindable`), 5 (view targets), 8, 11, 14, 17 (backend views) |
| §4.2 viewing in another format | 1 (`view_family`), 2 (`mutable_format`), 7, 10, 13 (MUTABLE_FORMAT, typeless, PixelFormatView), 16–17 (sRGB twin only), 6 (sRGB test) |
| §5 format capabilities | 4 (`FormatCaps`, cache, `legacy_caps`), 7, 10, 13, 16 (each backend's source and feature enabling; NV12 from its plane views on D3D12), staged through (b) and (c) |
| §5.3 NV12 | 8 (two-plane image), 11 (`DXGI_FORMAT_NV12`), 14 (two textures), 16–17 (unsupported), 6 (test) |
| §6 samplers | 3 (fields, validation, tests), 9, 12, 15, 18 (mappings), 19–21 (front ends; filter_mip and border tested in 20 and 21) |
| §7 barriers per subresource | 5 (`Sub::Sub` for passes and copies, D3D12 subresource transitions, Vulkan ranges with the full aspect), 22 (validation) |
| §8.1 format table | 1 |
| §8.2–8.4, 8.7 decode, round trips (every supported compressed format), packed, NV12 | 6 |
| §8.5 views | 4 (errors, mip range, array of one slice, storage slice), 5 (slice targets, a copy into another mip), 6 (sRGB view) |
| §8.6 depth-stencil | 5 (`depth_stencil`, clears only; see the follow-ups), 22 (validation) |
| §8.8 samplers | 3 |
| §8.9 tracker | 5 (unit tests, `passes_on_different_slices_need_no_barrier`, `a_copy_into_one_mip_needs_no_barrier_against_a_pass_on_another`) |
| §8.10 front ends | 19 (the C API through ctypes: caps, views, layouts, samplers, copy planes, the stencil load), 20 (Python: BC7, ASTC, slice view, depth-stencil, comparison, filter_mip, border), 21 (JS: caps, views, sampler fields, comparison) |
| §9 compatibility | 2, 3, 5 (struct literals), 19 (old C functions as wrappers), 20 (old Python signatures), 22 (README notes) |
| §10.1 stencil load | 5 (core, D3D12, Vulkan), 9, 12, 15, 18 (backends), 19 (C: zero is Load, an error on depth-only), 20–21 (front ends default to DontCare) |

Nothing in §10 (out of scope) is planned. Sparse compressed textures are refused in Task 2's `check_texture`.

**Review findings addressed:**
- **B1, I8:** one full gate (W, WASM, L, M) in the Global Constraints, the step before every commit.
- **B2:** Vulkan barriers and `record_copy` transitions use the full aspect (Global Constraints; Tasks 5, 7, 8).
- **I1:** Vulkan depth and stencil plane views use the image's format, and the aspect picks the plane (Task 8).
- **I2:** Metal's depth view of D32S8 is `Depth32Float_Stencil8` (Task 14).
- **I3:** the size rule (Global Constraints), applied by every backend's (a) task, asserted in Task 6, and used by Python's `upload_block` (Task 20).
- **I4:** `clean()` in every new Rust file; `validation_reports()` in `setUp`/`tearDown` of both new Python files; the browser console in Task 21.
- **I6:** the JS sampler test uses RGBA8.
- **I7:** each backend is three tasks; the C API and Python are separate tasks.
- **R1–R4:** in the Global Constraints, implemented in Tasks 5, 19, 19–20 and 6.
- **Minor, fixed:** M1, M2, M3, M4, M6, M7 (Task 10), M8, M9 (Task 19), M10 (Task 10), M12 (Task 20), M13 (Task 13), and M11's citation (Task 11).

**Placeholder scan:** no "TBD", "TODO", "similar to Task N" or elided code. Where a step must match code another agent may have moved, it names the symbol to grep for, not a line number. The steps that say "check" name what to check and what to do with the answer:
- Task 16's `WGPU_BACKEND` handling, and Task 18's `filtering` flag;
- Task 19's free and command-list function names in `_native.py`;
- Task 21's `loadOp` and `submit`;
- Task 22's `SAMPLE_LEVEL` bindings.

**Type consistency:**
- **Names across tasks:**
  - `Plane` (`All, Depth, Stencil, Y, Uv` = 0–4) and `Plane::from_u32` are defined in Task 1 and used unchanged in Tasks 2, 4, 5, 19, 20 and 21.
  - `SubresourceLayout { width, height, blocks_wide, blocks_high, block_size, row_pitch, size }` keeps the same field order in Rust (2), C (19), Python (20) and JS (21, as camelCase).
  - `FormatCaps`'s eight fields keep one order in Rust (4), C (19), Python (20) and the JS bit mask (21).
  - `ViewDesc { mips, slices, format, plane, array }`: the C and JS forms carry the same fields as start and count, with a count of 0 meaning `ALL` (`u32::MAX`).
  - `SamplerDesc` (3) has the same eleven fields in C (19), with `compare_enable` plus `compare`, and in the wasm array (21), with compare `-1` for none.
  - `DepthTarget { view, load, store, stencil: Load<u8> }` (5) maps to `stencil_load`/`stencil_clear` (C, 19) and `stencil` (Python 20, JS 21).
  - `test/test_capi.py` declares its own copies of the C structs on purpose; Task 20's `_native.py` structs must match them field for field.
- **Format numbers:** Python's 71 new constants were generated from Task 1's `formats!` rows. Task 20 checks the total of 116, and Task 21's generator reads `formats.py`, so the three tables cannot drift.
- **Trait changes:** `ResourceImpl::view`, `view_of`, `DeviceImpl::format_caps` and `check_plane_copy` keep one signature from Task 4/2 through Task 18. Task 18 removes `mip_view` and `require_legacy_sampler` only after all four backends implement their replacements (Tasks 9, 12, 15 and 18 itself).
- **Staging filter:** the same two-clause filter goes into each backend's (a) task; (b) deletes `format.is_planar() ||` and (c) deletes the rest. `grep -rn "Staged (plan Tasks 7–18)" crates/compushady/src` lists nothing after Task 18.

## Known limits left as follow-ups

- **M5, a D3D12 barrier control.** The barrier-count tests check something only on Vulkan. On D3D12, Metal and wgpu they pass whatever the tracker does. A D3D12 control that writes storage views from compute, so that UAV barriers show up, is left for later.
- **M11, the depth-stencil test only clears.** Spec §8.6 says the test "renders depth"; `depth_stencil` clears the target and samples both planes. Drawing one triangle at a known depth is left for later. The citation is fixed: stencil in `.r` is this plan's choice (Task 11), not spec §4.1.
- **Native-only wgpu NV12.** NV12 stays `Unsupported` on wgpu (Global Constraints), though wgpu has a native-only NV12 feature.
- **The stencil test.** Pipelines keep the stencil test off on every backend. Only clears, loads, stores and sampling of the stencil plane are in this step.
