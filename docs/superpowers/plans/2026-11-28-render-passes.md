# Render Passes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give compushady pipelines declared target formats and raster state (blend, depth, bias, cull, topology), and give command lists render passes with several draws each, dynamic viewport, scissor and blend constant, and index buffers. Add one-shot indexed draws, and expose all of it in C, Python and JS.

**Architecture:**
- New core types hold the raster state. `RasterizerDesc` resolves them once into a `RasterState`, which every backend turns into pipeline state.
- `CommandList` gains a render-pass mode in the core:
  - `begin_render` opens a pass that buffers its commands (owned copies) and merges their resource uses.
  - It refuses any use that would need a barrier inside the pass.
  - At `end_render` it emits every barrier first, then forwards `BeginRender`, the buffered commands and `EndRender` to the backend as new `Op` variants.
- Backends map those ops natively:
  - Vulkan: dynamic rendering, falling back to a cache of render passes and framebuffers;
  - D3D12: `OMSetRenderTargets`;
  - Metal: one render encoder per pass;
  - wgpu: one render pass.

**Tech Stack:** Rust 2024 (workspace `rust-version`), ash 0.38 (Vulkan), windows 0.62 (D3D12), objc2-metal 0.3 (Metal), wgpu 30, ctypes (Python), wasm-bindgen (JS).

**Spec:** `docs/superpowers/specs/2026-11-28-render-passes-design.md`. Read it first; this plan argues from it.

**Depends on:** the command-lists plan (`docs/superpowers/plans/2026-11-28-command-lists.md`). It must be complete (Tasks 1–13), because this plan uses these step 1 items unchanged:
- `CommandList`, `Op`, `CommandListImpl`, `BarrierImpl`, `RecordedBindings` and `snapshot()`;
- the tracker (`Use`, `Sub`, `State`, `Access`, `Stages`, `ListTracker`);
- `RasterizerImpl::targets()`, the `compushady_` C prefix, Python `CommandList` and JS `createCommandList`.

Read `crates/compushady/src/command_list.rs` and `crates/compushady/src/tracker.rs` before Task 2.

## Global Constraints

- **Worktree and git:**
  - Work in the worktree `C:\Users\rober\compushady-cmdlist`, branch `command-lists`. Never touch `C:\Users\rober\compushady` (`main`), which has the user's untracked files.
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first.
  - Never a bare `git commit`, `git add -A` or `git stash`.
  - Short, human commit messages with no trailers.
  - Never run `cargo fmt` (it reformats whole files); keep the surrounding style by hand.
  - Ask before pushing.
- **Windows builds:** one cargo job at a time, `-j 8`, `CARGO_TARGET_DIR=R:/cs-cmdlist-target`.
- **GPU lock:** before any local GPU run, take the slot lock atomically with `set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock`. It fails if held; wait and retry. Remove it when the run ends: `rm -f R:/gpu-slot.lock`.
- **Platforms:** test on all three:
  - Windows: D3D12, Vulkan, wgpu.
  - Linux: `ssh 192.168.173.111`, Vulkan and wgpu; sources under `/var/tmp/roberto-br/compushady-cmdlist`.
  - Mac: `ssh roberta@192.168.173.5`, Metal, Vulkan through MoltenVK, wgpu.
- **Copying sources:** use `git archive` (`git -c core.autocrlf=false archive HEAD | ssh … tar -x -C …`), then `find . -exec touch {} +` on the far side so cargo doesn't reuse stale objects.
- **Shaders:** RADV: no ray query inside a loop that `continue`s (relevant to new test shaders).
- **Dependencies:** no new dependencies.
- **Running tests:**
  - Rust tests run per backend with `COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu`.
  - Python tests run from `test/` with `COMPUSHADY_BACKEND=…` (see `run_tests.bat`, `run_tests_mac.sh`).
- **Defaults:** every new `RasterizerDesc` default must reproduce today's state. The existing Rust (`crates/compushady/tests`) and Python (`test/`) suites must keep passing unchanged on every backend (spec §7.13).
- **Constants and env:**
  - `DRAW_INDEXED_INDIRECT_ARGS_SIZE = 20`.
  - `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1` forces the Vulkan fallback.
  - At most 8 colour targets per pass.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/raster_state.rs` (new) | Public raster-state types (`BlendState`, `BlendComponent`, `BlendFactor`, `BlendOp`, `ColorWrites`, `DepthState`, `CompareOp`, `DepthBias`, `CullMode`, `Topology`); the crate-private resolved `RasterState` and its validation (`resolve`). Pure Rust, unit-tested. |
| `crates/compushady/src/render_pass.rs` (new) | Public pass types (`RenderPassDesc`, `ColorTarget`, `DepthTarget`, `Load`, `Viewport`, `Rect`, `IndexFormat`, `DRAW_INDEXED_INDIRECT_ARGS_SIZE`). Also the crate-private `OpenPass` (buffered commands, merged uses, in-pass hazard check), unit-tested. |
| `crates/compushady/src/rasterizer.rs` | New `RasterizerDesc` fields; `Rasterizer` keeps its `RasterState` and baked targets; one-shot `draw_indexed*`. |
| `crates/compushady/src/command_list.rs` | Pass methods, in-pass rules, flush at `end_render`. |
| `crates/compushady/src/tracker.rs` | `Access::Index`, `Stages::INDEX`. |
| `crates/compushady/src/backend/mod.rs` | `RasterizerDescImpl::state`; new `Op` variants; `RenderPassImpl`; `require_legacy`; `DeviceImpl::render_path`. |
| `crates/compushady/src/types.rs` | `Capabilities::dual_source_blending`. |
| `crates/compushady/src/backend/vulkan/{mod,compute,command_list,resource}.rs` + new `vulkan/render_pass.rs` | Pipeline state, dynamic rendering, the fallback cache of render passes and framebuffers. |
| `crates/compushady/src/backend/d3d12/{mod,compute,command_list}.rs` | PSO state, passes, index buffers, indexed command signatures. |
| `crates/compushady/src/backend/metal/{mod,rasterizer,command_list}.rs` | Pipeline blend, depth-stencil cache, pass encoders, indexed draws. |
| `crates/compushady/src/backend/wgpu/{mod,command_list}.rs` | Pipeline state, render passes. |
| `crates/compushady/tests/render_pass.rs` (new) | Rust tests (spec §7). |
| `crates/compushady-capi/src/lib.rs` | `compushady_device_create_rasterizer2`, list pass functions, `compushady_rasterizer_draw_indexed`. |
| `python/compushady/_native.py`, `python/compushady/__init__.py` | Python state classes, constants, pass methods. |
| `test/test_render_pass.py` (new) | Python tests. |
| `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`, `js/test/` | JS camelCase equivalents. |

---

### Task 1: Raster state types, validation and the capability flag (core)

**Files:**
- Create: `crates/compushady/src/raster_state.rs`
- Modify: `crates/compushady/src/lib.rs` (add `mod raster_state;` and the `pub use` below)
- Modify: `crates/compushady/src/rasterizer.rs`. In `RasterizerDesc` add the new fields. In `build_rasterizer`, replace the "needs at least one render target" check with `raster_state::resolve` and pass `state` to backends. `Rasterizer` gains `state: Arc<RasterState>`, `targets: Vec<Texture>` and `depth_target: Option<Texture>`.
- Modify: `crates/compushady/src/backend/mod.rs`: add `RasterizerDescImpl::state: &'a RasterState` and `pub fn require_legacy`.
- Modify: `crates/compushady/src/types.rs`: add `Capabilities::dual_source_blending`.
- Modify: each backend's `create_rasterizer` and `create_mesh_rasterizer` (`vulkan/mod.rs`, `d3d12/mod.rs`, `metal/mod.rs`, `wgpu/mod.rs`): call `require_legacy(desc)?` first. Each `capabilities()` sets `dual_source_blending: false`.
- Test: unit tests inside `raster_state.rs`; one integration test appended to `crates/compushady/tests/rasterizer.rs`.

**Interfaces:**
- Produces (public, re-exported from `lib.rs`):

```rust
pub use raster_state::{BlendComponent, BlendFactor, BlendOp, BlendState, ColorWrites, CompareOp, CullMode, DepthBias, DepthState, Topology};
```

- Produces (crate-private, used by Tasks 2–9):

```rust
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RasterState {
    pub rtv_formats: Vec<Format>,      // resolved: never empty unless there is a depth format
    pub dsv_format: Option<Format>,
    pub blend: Vec<BlendState>,        // exactly rtv_formats.len() entries
    pub depth: DepthState,
    pub cull: CullMode,
    pub topology: Topology,
}
impl RasterState {
    /// Today's fixed state: no blending, all writes, depth LESS + write, cull Back, triangle list.
    pub fn is_default(&self) -> bool;
    pub fn uses_dual_source(&self) -> bool;
}
pub(crate) fn resolve(desc: &RasterizerDesc<'_>, targets: (&[Format], Option<Format>), dual_source: bool, mesh: bool) -> Result<RasterState>;

// backend/mod.rs
pub struct RasterizerDescImpl<'a> { /* existing fields */ pub state: &'a RasterState }
/// Backends that do not yet implement raster state or formats-only pipelines call this first.
pub fn require_legacy(desc: &RasterizerDescImpl<'_>) -> Result<()>;
```

- [ ] **Step 1: Write `raster_state.rs` with types and failing unit tests**

```rust
//! Raster state of graphics pipelines: blending, depth, culling and topology
//! (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §3.1).

use crate::{Error, Format, RasterizerDesc, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero, One, Src, OneMinusSrc, SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha, OneMinusDstAlpha,
    SrcAlphaSaturated, Constant, OneMinusConstant,
    /// Dual-source blending: the pixel shader's second output for target 0
    /// (`SV_Target1` with `[[vk::location(0)]] [[vk::index(1)]]`).
    Src1, OneMinusSrc1, Src1Alpha, OneMinusSrc1Alpha,
}

impl BlendFactor {
    pub fn is_dual_source(self) -> bool {
        matches!(self, Self::Src1 | Self::OneMinusSrc1 | Self::Src1Alpha | Self::OneMinusSrc1Alpha)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendOp { #[default] Add, Subtract, ReverseSubtract, Min, Max }

/// Channels written to a colour target: R = 1, G = 2, B = 4, A = 8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorWrites(pub u8);

impl ColorWrites {
    pub const R: Self = Self(1);
    pub const G: Self = Self(2);
    pub const B: Self = Self(4);
    pub const A: Self = Self(8);
    pub const ALL: Self = Self(15);
    pub const NONE: Self = Self(0);
}

impl Default for ColorWrites {
    fn default() -> Self { Self::ALL }
}

/// `src * src_factor (op) dst * dst_factor`. The default is `src * One + dst * Zero` (no blending).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendComponent { pub src: BlendFactor, pub dst: BlendFactor, pub op: BlendOp }

impl Default for BlendComponent {
    fn default() -> Self { Self { src: BlendFactor::One, dst: BlendFactor::Zero, op: BlendOp::Add } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct BlendState { pub color: BlendComponent, pub alpha: BlendComponent, pub write_mask: ColorWrites }

impl BlendState {
    /// No blending (both components are `One`/`Zero`/`Add`); the write mask may still differ.
    pub fn is_disabled(&self) -> bool {
        self.color == BlendComponent::default() && self.alpha == BlendComponent::default()
    }
    fn uses_dual_source(&self) -> bool {
        [self.color.src, self.color.dst, self.alpha.src, self.alpha.dst].iter().any(|f| f.is_dual_source())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp { Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always }

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DepthBias { pub constant: i32, pub slope: f32, pub clamp: f32 }

impl DepthBias {
    pub fn is_zero(&self) -> bool { *self == Self::default() }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthState {
    pub compare: CompareOp,
    /// Write depth (ignored without a depth target).
    pub write: bool,
    pub bias: DepthBias,
}

impl Default for DepthState {
    fn default() -> Self { Self { compare: CompareOp::Less, write: true, bias: DepthBias::default() } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CullMode { None, Front, #[default] Back }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Topology { #[default] TriangleList, TriangleStrip, LineList, LineStrip, PointList }

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RasterState {
    pub rtv_formats: Vec<Format>,
    pub dsv_format: Option<Format>,
    pub blend: Vec<BlendState>,
    pub depth: DepthState,
    pub cull: CullMode,
    pub topology: Topology,
}

impl RasterState {
    pub fn is_default(&self) -> bool {
        self.blend.iter().all(|b| *b == BlendState::default())
            && (self.dsv_format.is_none() || self.depth == DepthState::default())
            && self.cull == CullMode::Back
            && self.topology == Topology::TriangleList
    }

    pub fn uses_dual_source(&self) -> bool {
        self.blend.iter().any(|b| b.uses_dual_source())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RGBA: Format = Format::R8G8B8A8_UNORM;
    const D32: Format = Format::D32_FLOAT;

    fn ok(desc: RasterizerDesc<'_>, targets: (&[Format], Option<Format>)) -> RasterState {
        resolve(&desc, targets, true, false).unwrap()
    }

    fn value_err(r: Result<RasterState>) -> bool {
        matches!(r, Err(Error::Value(_)))
    }

    #[test]
    fn defaults_reproduce_today() {
        let s = ok(RasterizerDesc::default(), (&[RGBA], Some(D32)));
        assert_eq!(s.rtv_formats, [RGBA]);
        assert_eq!(s.dsv_format, Some(D32));
        assert_eq!(s.blend, [BlendState::default()]);
        assert!(s.is_default());
    }

    #[test]
    fn formats_only() {
        let s = ok(RasterizerDesc { rtv_formats: &[RGBA, RGBA], dsv_format: Some(D32), ..Default::default() }, (&[], None));
        assert_eq!(s.rtv_formats, [RGBA, RGBA]);
        assert_eq!(s.blend.len(), 2);
    }

    #[test]
    fn formats_must_agree_with_targets() {
        let d = RasterizerDesc { rtv_formats: &[Format::R32_FLOAT], ..Default::default() };
        assert!(value_err(resolve(&d, (&[RGBA], None), true, false)));
        let d = RasterizerDesc { dsv_format: Some(D32), ..Default::default() };
        assert!(resolve(&d, (&[RGBA], Some(D32)), true, false).is_ok());
    }

    #[test]
    fn nothing_to_draw_into() {
        assert!(value_err(resolve(&RasterizerDesc::default(), (&[], None), true, false)));
    }

    #[test]
    fn depth_format_must_be_depth_and_colour_must_not() {
        let d = RasterizerDesc { dsv_format: Some(RGBA), ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
        let d = RasterizerDesc { rtv_formats: &[D32], ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn at_most_eight_targets() {
        let d = RasterizerDesc { rtv_formats: &[RGBA; 9], ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn blend_count_must_match() {
        let b = [BlendState::default(); 2];
        let d = RasterizerDesc { rtv_formats: &[RGBA], blend: &b, ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn dual_source_rules() {
        let dual = BlendState { color: BlendComponent { src: BlendFactor::One, dst: BlendFactor::Src1, op: BlendOp::Add }, ..Default::default() };
        let one = [dual];
        let d = RasterizerDesc { rtv_formats: &[RGBA], blend: &one, ..Default::default() };
        assert!(resolve(&d, (&[], None), true, false).unwrap().uses_dual_source());
        assert!(matches!(resolve(&d, (&[], None), false, false), Err(Error::Unsupported(_))));
        let two = [dual, BlendState::default()];
        let d = RasterizerDesc { rtv_formats: &[RGBA, RGBA], blend: &two, ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn mesh_pipelines_take_triangle_lists_only() {
        let d = RasterizerDesc { rtv_formats: &[RGBA], topology: Topology::LineList, ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, true)));
        assert!(resolve(&d, (&[], None), true, false).is_ok());
    }

    #[test]
    fn depth_state_is_irrelevant_without_depth() {
        let d = RasterizerDesc { rtv_formats: &[RGBA], depth: DepthState { compare: CompareOp::Always, ..Default::default() }, ..Default::default() };
        assert!(ok(d, (&[], None)).is_default());
    }
}
```

- [ ] **Step 2: Add the `RasterizerDesc` fields so the tests compile**

In `rasterizer.rs`, add the fields after `ccw`. `RasterizerDesc` already derives `Default, Clone, Copy`, and every new type is `Copy`:

```rust
    /// Formats of the colour targets; empty = the formats of `rtv`. A pipeline with formats
    /// and no `rtv` draws only inside [`CommandList`](crate::CommandList) render passes.
    pub rtv_formats: &'a [Format],
    /// Format of the depth target; `None` = the format of `dsv` (or no depth).
    pub dsv_format: Option<Format>,
    /// Per colour target; empty = no blending, all channels written.
    pub blend: &'a [BlendState],
    /// Default: `Less`, write on when there is a depth target, no bias.
    pub depth: DepthState,
    /// Default: `Back`.
    pub cull: CullMode,
    /// Default: `TriangleList`.
    pub topology: Topology,
```

Add `Format` and the new types to the `use crate::{…}` line. Also fix the stale module doc (lines 4–7): it says triangles are always a list and back faces always culled. It should now say that these are the defaults, set by `cull` and `topology`.

- [ ] **Step 3: Run the unit tests and watch them fail**

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib raster_state`
Expected: compile error, `resolve` not found.

- [ ] **Step 4: Implement `resolve`**

```rust
pub(crate) fn resolve(desc: &RasterizerDesc<'_>, targets: (&[Format], Option<Format>), dual_source: bool, mesh: bool) -> Result<RasterState> {
    let (target_colors, target_depth) = targets;
    if !desc.rtv_formats.is_empty() && !target_colors.is_empty() && desc.rtv_formats != target_colors {
        return Err(Error::Value(format!("rtv_formats {:?} do not match the formats of rtv {:?}", desc.rtv_formats, target_colors)));
    }
    if let (Some(a), Some(b)) = (desc.dsv_format, target_depth) {
        if a != b {
            return Err(Error::Value(format!("dsv_format {a:?} does not match the format of dsv {b:?}")));
        }
    }
    let rtv_formats: Vec<Format> = if desc.rtv_formats.is_empty() { target_colors.to_vec() } else { desc.rtv_formats.to_vec() };
    let dsv_format = desc.dsv_format.or(target_depth);
    if rtv_formats.is_empty() && dsv_format.is_none() {
        return Err(Error::Value("a Rasterizer needs at least one render target or a depth target (or their formats)".into()));
    }
    if rtv_formats.len() > 8 {
        return Err(Error::Value(format!("at most 8 render targets ({} given)", rtv_formats.len())));
    }
    if let Some(f) = rtv_formats.iter().find(|f| f.is_depth()) {
        return Err(Error::Value(format!("{f:?} is a depth format: it cannot be a colour target")));
    }
    if let Some(f) = dsv_format {
        if !f.is_depth() {
            return Err(Error::Value(format!("the depth target needs a depth format ({f:?} given)")));
        }
    }
    let blend = if desc.blend.is_empty() {
        vec![BlendState::default(); rtv_formats.len()]
    } else if desc.blend.len() != rtv_formats.len() {
        return Err(Error::Value(format!("{} blend states for {} colour targets", desc.blend.len(), rtv_formats.len())));
    } else {
        desc.blend.to_vec()
    };
    let state = RasterState { rtv_formats, dsv_format, blend, depth: desc.depth, cull: desc.cull, topology: desc.topology };
    if state.uses_dual_source() {
        if state.rtv_formats.len() != 1 {
            return Err(Error::Value("dual-source blending (Src1 factors) needs exactly one colour target".into()));
        }
        if !dual_source {
            return Err(Error::Unsupported("dual-source blending on this device".into()));
        }
    }
    if mesh && state.topology != Topology::TriangleList {
        return Err(Error::Value("mesh pipelines draw what the mesh shader outputs: topology must be TriangleList".into()));
    }
    Ok(state)
}
```

`Format` must derive `Debug`, `PartialEq` and `Copy`. Check `format.rs:9`, and add any missing derive.

- [ ] **Step 5: Run the unit tests**

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib raster_state`
Expected: 10 passed.

- [ ] **Step 6: Wire `resolve` into `build_rasterizer`, add `require_legacy` and the capability**

In `build_rasterizer`:
- Delete the first check (`desc.rtv.is_empty() && desc.dsv.is_none()`) and the `desc.rtv.len() > 8` check; `resolve` covers both.
- Delete the `if let Some(d) = desc.dsv` depth-format check as well; `resolve` covers it.
- Keep the size and "must be textures" checks.
- After those checks, add:

```rust
        let target_colors: Vec<Format> = desc.rtv.iter().filter_map(|t| t.info().texture.map(|x| x.format)).collect();
        let target_depth = desc.dsv.and_then(|t| t.info().texture.map(|x| x.format));
        let state = Arc::new(crate::raster_state::resolve(&desc, (&target_colors, target_depth), self.capabilities().dual_source_blending, mesh)?);
```

Pass `state: &state` in `RasterizerDescImpl { … }`. Store these in `Rasterizer`:
- `state`;
- `targets: desc.rtv.iter().map(|t| (*t).clone()).collect()`;
- `depth_target: desc.dsv.cloned()`.

Clone them before `desc` is shadowed: the shadowing `let desc = RasterizerDesc { cbv: &lists.cbv, … ..desc }` keeps `rtv` and `dsv` anyway.

In `backend/mod.rs`:

```rust
pub fn require_legacy(desc: &RasterizerDescImpl<'_>) -> Result<()> {
    if desc.rtv.is_empty() && desc.dsv.is_none() {
        return Err(crate::Error::Unsupported("pipelines with target formats only (no rtv/dsv) on this backend yet".into()));
    }
    if !desc.state.is_default() {
        return Err(crate::Error::Unsupported("blend, depth, cull and topology state on this backend yet".into()));
    }
    Ok(())
}
```

In `types.rs`, add to `Capabilities`:

```rust
    /// Dual-source blending (`BlendFactor::Src1*`).
    pub dual_source_blending: bool,
```

Set it to `false` in the four `capabilities()` functions: `vulkan/mod.rs:775`, `d3d12/mod.rs:340`, `metal/mod.rs:194` and `wgpu/mod.rs:1449`. Add `require_legacy(desc)?;` as the first line of every backend `create_rasterizer` and `create_mesh_rasterizer`.

- [ ] **Step 7: Integration test: non-default state is refused cleanly for now**

Append to `crates/compushady/tests/rasterizer.rs`:

```rust
#[test]
fn raster_state_validation() {
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let blob = ShaderBlob { code: vec![], binary_type: device.shader_binary_type(), entry_point: None, workgroup_size: [1; 3] };
        let mismatch = device.create_rasterizer(&blob, &blob, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], blend: &[BlendState::default(); 2], ..Default::default() });
        assert!(matches!(mismatch, Err(Error::Value(_))), "{:?}", device.backend());
        let depth_as_colour = device.create_rasterizer(&blob, &blob, RasterizerDesc { rtv_formats: &[Format::D32_FLOAT], ..Default::default() });
        assert!(matches!(depth_as_colour, Err(Error::Value(_))), "{:?}", device.backend());
    }
}
```

- [ ] **Step 8: Build and run the whole Rust suite on Windows (all three backends) plus the unit tests**

```bash
cd /c/Users/rober/compushady-cmdlist
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
for b in d3d12 vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked" ; done
rm -f R:/gpu-slot.lock
```

Expected: every existing test still passes, plus the new ones.

- [ ] **Step 9: Commit**

```bash
git add -- crates/compushady/src/raster_state.rs
git commit -m "Add raster state types and their validation" -- crates/compushady/src/raster_state.rs crates/compushady/src/lib.rs crates/compushady/src/rasterizer.rs crates/compushady/src/types.rs crates/compushady/src/format.rs crates/compushady/src/backend crates/compushady/tests/rasterizer.rs
```

---

### Task 2: Render passes in the core `CommandList`

**Files:**
- Create: `crates/compushady/src/render_pass.rs`
- Modify: `crates/compushady/src/lib.rs` (add `mod render_pass;` and its `pub use`)
- Modify: `crates/compushady/src/tracker.rs` (add `Access::Index` and `Stages::INDEX`)
- Modify: `crates/compushady/src/command_list.rs` (pass methods and rules)
- Modify: `crates/compushady/src/backend/mod.rs` (new `Op` variants, `RenderPassImpl`, `DeviceImpl::render_path`)
- Modify: the stage and access tables in `vulkan/command_list.rs` and `d3d12/command_list.rs`. Each backend's `record` gets a catch-all arm that returns `Unsupported` for the new ops.
- Modify: `crates/compushady/src/lib.rs` (`Device::debug_render_path`)
- Test: unit tests in `render_pass.rs` and `tracker.rs`; create `crates/compushady/tests/render_pass.rs` with the error tests (spec §7.10). They run once a backend implements passes, starting with Task 3.

**Interfaces:**
- Consumes: Task 1 (`RasterState`, `Rasterizer::state`, `targets`, `depth_target`). Step 1: `ListTracker::record`, `Use`, `Sub`, `State`, `Access`, `Stages`, `Op`, `CommandListImpl`, `snapshot()`, and the `CommandList` internals (`tracker`, `inner`, `keep`, the resource map, the use-building helper).
- Produces (public):

```rust
pub use render_pass::{ColorTarget, DepthTarget, IndexFormat, Load, Rect, RenderPassDesc, Viewport, DRAW_INDEXED_INDIRECT_ARGS_SIZE};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> { Load, Clear(T), DontCare }
#[derive(Clone, Copy)]
pub struct ColorTarget<'a> { pub view: &'a Texture, pub load: Load<[f32; 4]>, pub store: bool }
#[derive(Clone, Copy)]
pub struct DepthTarget<'a> { pub view: &'a Texture, pub load: Load<f32>, pub store: bool }
#[derive(Clone, Copy, Default)]
pub struct RenderPassDesc<'a> { pub color: &'a [ColorTarget<'a>], pub depth: Option<DepthTarget<'a>> }
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport { pub x: f32, pub y: f32, pub width: f32, pub height: f32, pub min_depth: f32, pub max_depth: f32 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect { pub x: u32, pub y: u32, pub width: u32, pub height: u32 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat { U16, U32 }
impl IndexFormat { pub fn size(self) -> u64 }          // 2 or 4
pub const DRAW_INDEXED_INDIRECT_ARGS_SIZE: u32 = 20;

impl CommandList {
    pub fn begin_render(&mut self, desc: &RenderPassDesc<'_>) -> Result<()>;
    pub fn end_render(&mut self) -> Result<()>;
    pub fn set_viewport(&mut self, v: Viewport) -> Result<()>;
    pub fn set_scissor(&mut self, r: Rect) -> Result<()>;
    pub fn set_blend_constant(&mut self, c: [f32; 4]) -> Result<()>;
    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) -> Result<()>;
    pub fn draw_indexed(&mut self, r: &Rasterizer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()>;
    pub fn draw_indexed_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()>;
}
impl Device {
    #[doc(hidden)] pub fn debug_render_path(&self) -> &'static str;   // Vulkan: "dynamic-rendering" | "render-pass"; others: "native"
}
```

- Produces (backend contract, `backend/mod.rs`):

```rust
pub use crate::render_pass::{IndexFormat, Load, Rect, Viewport};
pub struct ColorTargetImpl<'a> { pub view: &'a Arc<dyn ResourceImpl>, pub load: Load<[f32; 4]>, pub store: bool }
pub struct DepthTargetImpl<'a> { pub view: &'a Arc<dyn ResourceImpl>, pub load: Load<f32>, pub store: bool }
pub struct RenderPassImpl<'a> { pub color: &'a [ColorTargetImpl<'a>], pub depth: Option<DepthTargetImpl<'a>>, pub width: u32, pub height: u32 }

pub enum Op<'a> {
    // ... step 1 variants unchanged ...
    /// Opens a pass: the backend sets the viewport and scissor to the whole target and the
    /// blend constant to [0; 4]. Until `EndRender`, Draw/DrawIndirect/DispatchMesh*/DrawIndexed*
    /// draw into this pass (not into the pipeline's baked targets, and with no pass of their own).
    BeginRender { pass: &'a RenderPassImpl<'a> },
    EndRender,
    SetViewport(Viewport),
    SetScissor(Rect),
    SetBlendConstant([f32; 4]),
    SetIndexBuffer { buffer: &'a dyn ResourceImpl, offset: u64, format: IndexFormat },
    DrawIndexed { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &'a [u8] },
    DrawIndexedIndirect { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: Option<(&'a dyn ResourceImpl, u64)>, push: &'a [u8] },
}

pub trait DeviceImpl {
    fn render_path(&self) -> &'static str { "native" }
}
```

How the core records a pass (spec §3.2 and §4):
- **`begin_render`:**
  - Validates the targets (rule 2): 1–8 colour targets or a depth target; all textures 2D, a mip view counting as 2D; all the same size; colour formats not depth; the depth format depth.
  - Opens an `OpenPass`. Nothing reaches the backend yet.
- **In-pass commands:** each one validates as its out-of-pass twin does, plus:
  - rule 3: the pipeline's `state.rtv_formats` and `state.dsv_format` must equal the pass formats;
  - index-buffer presence and bounds.
  - It builds its `Use`s the step 1 way. Bindings use `GRAPHICS`; the index buffer is `Access::Index`/`Stages::INDEX`; indirect buffers are `Indirect`/`INDIRECT`.
  - It calls `OpenPass::add_uses`, which returns `Error::Value` if a use needs a barrier against an earlier use in the pass.
  - It pushes an owned `PassCommand`.
- **Forbidden in a pass** (`Error::Value`): `dispatch*`, `dispatch_rays`, `copy`, `build_tlas`, `clear`, `barrier`, a nested `begin_render`, and `Device::submit`/`submit_async`.
- **Forbidden outside a pass** (`Error::Value`): `set_viewport`, `set_scissor`, `set_blend_constant`, `set_index_buffer`, `draw_indexed*`.
- **A draw outside a pass** on a pipeline with no baked targets is `Error::Value` (rule 4).
- **`end_render`** flushes:
  1. `tracker.record(&pass.uses())`; a full barrier if `rec.full`; `inner.barriers(resolved)`.
  2. If any pipeline in the pass has a heap or `bindless > 0`: `tracker.full_barrier()` and `inner.full_barrier()` before the pass, and `tracker.mark_unknown_after()` after it.
  3. `inner.record(Op::BeginRender)`, then every `PassCommand` as its `Op`, then `inner.record(Op::EndRender)`.
  4. Move every `Arc` into `keep`.

The spec says `begin_render` starts the pass lazily, at the first draw. Waiting for `end_render` is the same thing made exact: the barriers of *every* draw in the pass must come before the pass starts (§4), so nothing can be emitted before the last draw is known.

- [ ] **Step 1: Tracker additions with a failing unit test**

In `tracker.rs`, add `Index` to `Access` as a read: it is not in the writes list, so the existing `hazard()` rules treat it like `ShaderRead`. Add `Stages::INDEX` on the next free bit. If `Stages(u8)` has no free bit left (`ALL` must stay all bits), widen it to `Stages(u16)`. Make `Access::is_write(self) -> bool` `pub(crate)` if it is not already; `render_pass.rs` uses it. Add to the `tests` module:

```rust
    #[test]
    fn index_reads_after_a_compute_write_need_a_barrier() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        let b = t.record(&[u(1, Access::Index, Stages::INDEX)]).barriers;
        assert_eq!(b.len(), 1);
        assert!(b[0].hazard() && b[0].is_transition());
        assert!(t.record(&[u(1, Access::Index, Stages::INDEX)]).barriers.is_empty());
    }
```

Run `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib tracker`. Expected: it fails to compile, then passes once both are added. In `vulkan/command_list.rs` `vk_stage_access`, add `INDEX` → `VERTEX_INPUT` and `Access::Index` → `INDEX_READ`. In the D3D12 state table of `d3d12/command_list.rs`, add `Access::Index` → `D3D12_RESOURCE_STATE_INDEX_BUFFER`. Metal and wgpu ignore accesses.

- [ ] **Step 2: Write `render_pass.rs`: public types, `OpenPass` and failing unit tests**

```rust
//! Render passes of command lists (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §3.2, §4).

use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::{RasterizerImpl, RecordedBindings, ResourceImpl};
use crate::tracker::{ResourceKey, Sub, Use};
use crate::{Error, Format, Result, Texture};

/// Size of the arguments of one indexed indirect draw: 5 x u32 (index count, instance count,
/// first index, base vertex (i32), first instance), the layout of `D3D12_DRAW_INDEXED_ARGUMENTS`,
/// `VkDrawIndexedIndirectCommand`, `MTLDrawIndexedPrimitivesIndirectArguments` and WebGPU's
/// `drawIndexedIndirect`.
pub const DRAW_INDEXED_INDIRECT_ARGS_SIZE: u32 = 20;

// Load, ColorTarget, DepthTarget, RenderPassDesc, Viewport, Rect, IndexFormat: exactly as in Interfaces.

impl IndexFormat {
    pub fn size(self) -> u64 {
        match self { Self::U16 => 2, Self::U32 => 4 }
    }
}

/// A command buffered inside an open pass (owned: the pass reaches the backend at `end_render`).
pub(crate) enum PassCommand {
    SetViewport(Viewport),
    SetScissor(Rect),
    SetBlendConstant([f32; 4]),
    SetIndexBuffer { buffer: Arc<dyn ResourceImpl>, offset: u64, format: IndexFormat },
    Draw { pipeline: Arc<dyn RasterizerImpl>, bindings: RecordedBindings, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: Vec<u8> },
    DrawIndirect { pipeline: Arc<dyn RasterizerImpl>, bindings: RecordedBindings, args: Arc<dyn ResourceImpl>, offset: u64, draw_count: u32, stride: u32, count: Option<(Arc<dyn ResourceImpl>, u64)>, push: Vec<u8> },
    DrawIndexed { pipeline: Arc<dyn RasterizerImpl>, bindings: RecordedBindings, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: Vec<u8> },
    DrawIndexedIndirect { pipeline: Arc<dyn RasterizerImpl>, bindings: RecordedBindings, args: Arc<dyn ResourceImpl>, offset: u64, draw_count: u32, stride: u32, count: Option<(Arc<dyn ResourceImpl>, u64)>, push: Vec<u8> },
    DispatchMesh { pipeline: Arc<dyn RasterizerImpl>, bindings: RecordedBindings, groups: [u32; 3], push: Vec<u8> },
    DispatchMeshIndirect { pipeline: Arc<dyn RasterizerImpl>, bindings: RecordedBindings, args: Arc<dyn ResourceImpl>, offset: u64, draw_count: u32, stride: u32, count: Option<(Arc<dyn ResourceImpl>, u64)>, push: Vec<u8> },
}

pub(crate) struct OpenPass {
    pub color: Vec<(Arc<dyn ResourceImpl>, Load<[f32; 4]>, bool)>,
    pub depth: Option<(Arc<dyn ResourceImpl>, Load<f32>, bool)>,
    pub formats: (Vec<Format>, Option<Format>),
    pub size: (u32, u32),
    /// The index buffer bound by `set_index_buffer`, with its size for bounds checks.
    pub index: Option<(IndexFormat, u64, u64)>,   // (format, offset, buffer size)
    pub bindless: bool,
    pub commands: Vec<PassCommand>,
    uses: Vec<Use>,
}

impl OpenPass {
    pub fn new(color: Vec<(Arc<dyn ResourceImpl>, Load<[f32; 4]>, bool)>, depth: Option<(Arc<dyn ResourceImpl>, Load<f32>, bool)>, formats: (Vec<Format>, Option<Format>), size: (u32, u32), target_uses: Vec<Use>) -> Self {
        Self { color, depth, formats, size, index: None, bindless: false, commands: Vec::new(), uses: target_uses }
    }

    /// Merge one command's uses into the pass. A use that would need a barrier against an
    /// earlier use in the pass (a different access on the same resource, or a write on either
    /// side) cannot be honoured inside a pass: `Error::Value`. Same-access reads merge their
    /// stages. All commands are checked before anything is merged, so a refused command leaves
    /// the pass unchanged.
    pub fn add_uses(&mut self, uses: &[Use]) -> Result<()> {
        for u in uses {
            for e in self.uses.iter().filter(|e| e.key == u.key && overlaps(e.sub, u.sub)) {
                if e.state.access != u.state.access || u.state.access.is_write() {
                    return Err(Error::Value(format!(
                        "a resource used as {:?} earlier in this render pass is used as {:?}: that needs a barrier, which cannot be recorded inside a pass (end the pass first)",
                        e.state.access, u.state.access
                    )));
                }
            }
        }
        for u in uses {
            match self.uses.iter_mut().find(|e| e.key == u.key && e.sub == u.sub) {
                Some(e) => e.state.stages = e.state.stages.union(u.state.stages),
                None => self.uses.push(u.clone()),
            }
        }
        Ok(())
    }

    pub fn uses(&self) -> &[Use] {
        &self.uses
    }
}

fn overlaps(a: Sub, b: Sub) -> bool {
    match (a, b) {
        (Sub::Mip(x), Sub::Mip(y)) => x == y,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::{Access, Stages, State};

    fn u(key: ResourceKey, access: Access) -> Use {
        Use { key, sub: Sub::Whole, mips: 1, state: State { access, stages: Stages::GRAPHICS, dirty: false } }
    }

    fn pass() -> OpenPass {
        OpenPass::new(Vec::new(), None, (vec![Format::R8G8B8A8_UNORM], None), (16, 16), vec![u(100, Access::ColorTarget)])
    }

    #[test]
    fn reads_merge() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::ShaderRead)]).unwrap();
        p.add_uses(&[u(1, Access::ShaderRead), u(2, Access::Index)]).unwrap();
        assert_eq!(p.uses().len(), 3);
    }

    #[test]
    fn storage_twice_is_refused() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::Storage)]).unwrap();
        assert!(matches!(p.add_uses(&[u(1, Access::Storage)]), Err(Error::Value(_))));
    }

    #[test]
    fn read_after_storage_is_refused() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::Storage)]).unwrap();
        assert!(matches!(p.add_uses(&[u(1, Access::ShaderRead)]), Err(Error::Value(_))));
    }

    #[test]
    fn sampling_a_target_of_the_pass_is_refused() {
        let mut p = pass();
        assert!(matches!(p.add_uses(&[u(100, Access::ShaderRead)]), Err(Error::Value(_))));
    }

    #[test]
    fn a_refused_command_changes_nothing() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::Storage)]).unwrap();
        assert!(p.add_uses(&[u(2, Access::ShaderRead), u(1, Access::ShaderRead)]).is_err());
        assert_eq!(p.uses().len(), 2);
    }

    #[test]
    fn different_mips_do_not_conflict() {
        let mut p = pass();
        let mut a = u(1, Access::Storage);
        a.sub = Sub::Mip(0);
        let mut b = u(1, Access::ShaderRead);
        b.sub = Sub::Mip(1);
        p.add_uses(&[a]).unwrap();
        p.add_uses(&[b]).unwrap();
    }
}
```

`Use` must be `Clone`, and `Sub` must be `Copy + PartialEq`. Add the derives in `tracker.rs` if step 1 did not.

Run `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib render_pass`. It fails until the public types are written out (copy them from Interfaces), then gives 6 passed.

- [ ] **Step 3: Add the `Op` variants, `RenderPassImpl` and `render_path` to `backend/mod.rs`**

Add them exactly as in Interfaces. In each backend's `CommandListImpl::record`, add a final arm `_ => Err(Error::Unsupported(format!("render passes on the {} backend", "<name>")))` if the match is exhaustive today. The Draw arms stay as they are. Add `Device::debug_render_path` in `lib.rs`, returning `self.inner.render_path()`.

- [ ] **Step 4: Write the error tests (`crates/compushady/tests/render_pass.rs`)**

This file is shared by Tasks 2–8. Create it with the helpers and the §7.10 error tests. Tasks 3 and 8 append the rest.

```rust
//! Render passes, raster state and index buffers
//! (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §7).
#![allow(dead_code)] // the helpers serve tests that later tasks append
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::best(b).ok())
        .filter(|d| d.capabilities().rasterizer && d.create_command_list().is_ok())
        .collect()
}

/// Vertices from `t0` by `SV_VertexID`; each instance moves right by `push.dx`, each draw
/// forward by `push.dz`. `ps` outputs `push.color`; `ps_dual` outputs `color` and `color1` for
/// dual-source blending; `vs_point` also writes a point size of 1 (Vulkan and Metal need it).
const SHADER: &str = r#"
struct Push { float4 color; float4 color1; float dx; float dz; float2 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<float4> verts : register(t0);

float4 vs(uint id : SV_VertexID, uint inst : SV_InstanceID) : SV_Position
{
    float4 v = verts[id];
    return float4(v.x + inst * push.dx, v.y, v.z + push.dz, 1);
}

struct PointOut { float4 pos : SV_Position; [[vk::builtin("PointSize")]] float size : PSIZE; };
PointOut vs_point(uint id : SV_VertexID)
{
    PointOut o;
    o.pos = float4(verts[id].xyz, 1);
    o.size = 1;
    return o;
}

float4 ps() : SV_Target0
{
    return push.color;
}

struct Dual { [[vk::location(0)]] float4 c0 : SV_Target0; [[vk::location(0)]] [[vk::index(1)]] float4 c1 : SV_Target1; };
Dual ps_dual()
{
    Dual o;
    o.c0 = push.color;
    o.c1 = push.color1;
    return o;
}
"#;

/// Every pixel shader invocation increments u0[0].
const COUNTER: &str = r#"
RWStructuredBuffer<uint> counter : register(u0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target0
{
    InterlockedAdd(counter[0], 1);
    return 1;
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const D32: Format = Format::D32_FLOAT;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
/// Moves the left triangle onto the right half (pixel (13, 8)).
const RIGHT: f32 = 1.1;

/// Left triangle, clockwise (front facing by default); covers pixel (2, 8) of a 16x16 target, not (13, 8).
const L: [[f32; 4]; 3] = [[-1.0, -1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0], [-0.1, 0.0, 0.0, 1.0]];
/// The same triangle, counter-clockwise.
const L_CCW: [[f32; 4]; 3] = [[-0.1, 0.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0], [-1.0, -1.0, 0.0, 1.0]];
/// Right triangle (the mirror of `L`), clockwise; covers pixel (13, 8).
const R: [[f32; 4]; 3] = [[0.1, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0]];
/// Covers the whole target.
const FULL: [[f32; 4]; 3] = [[-1.0, -1.0, 0.0, 1.0], [-1.0, 3.0, 0.0, 1.0], [3.0, -1.0, 0.0, 1.0]];

fn push(color: [f32; 4], color1: [f32; 4], dx: f32, dz: f32) -> Vec<u8> {
    color.iter().chain(color1.iter()).chain([dx, dz, 0.0, 0.0].iter()).flat_map(|f| f.to_le_bytes()).collect()
}

fn solid(color: [f32; 4]) -> Vec<u8> {
    push(color, BLACK, 0.0, 0.0)
}

fn gpu_bytes(device: &Device, bytes: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn verts(device: &Device, v: &[[f32; 4]]) -> Buffer {
    let bytes: Vec<u8> = v.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    gpu_bytes(device, &bytes, 16)
}

fn u32s(device: &Device, v: &[u32]) -> Buffer {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    gpu_bytes(device, &bytes, 4)
}

fn target(device: &Device) -> Texture {
    device.create_texture(TextureDesc::d2(16, 16, RGBA)).unwrap()
}

fn depth(device: &Device) -> Texture {
    device.create_texture(TextureDesc::d2(16, 16, D32)).unwrap()
}

fn pixel(device: &Device, target: &Texture, x: u32, y: u32) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    let w = target.info().width();
    let all = rb.readback2d(target.row_pitch(), w, target.info().height(), 4).unwrap();
    all[((y * w + x) * 4) as usize..][..4].try_into().unwrap()
}

fn close(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 1)
}

/// Pipeline state for `raster`; empty/None fields keep the defaults.
#[derive(Default, Clone, Copy)]
struct St<'a> {
    vs: Option<&'a str>,
    ps: Option<&'a str>,
    colors: Option<&'a [Format]>,
    depth: Option<Format>,
    blend: &'a [BlendState],
    depth_state: Option<DepthState>,
    cull: Option<CullMode>,
    topology: Option<Topology>,
}

/// A formats-only pipeline (default: one RGBA colour target, no depth) over `SHADER`, reading `verts`.
/// `None` where the backend does not support it yet (the test then skips that backend).
fn raster(device: &Device, verts: &Buffer, s: St<'_>) -> Option<Rasterizer> {
    let vs = shaders::hlsl(SHADER, s.vs.unwrap_or("vs"), "vs_6_0");
    let ps = shaders::hlsl(SHADER, s.ps.unwrap_or("ps"), "ps_6_0");
    let desc = RasterizerDesc {
        rtv_formats: s.colors.unwrap_or(&[RGBA]),
        dsv_format: s.depth,
        blend: s.blend,
        depth: s.depth_state.unwrap_or_default(),
        cull: s.cull.unwrap_or_default(),
        topology: s.topology.unwrap_or_default(),
        srv: &[verts],
        push_size: 48,
        ..Default::default()
    };
    match device.create_rasterizer(&vs, &ps, desc) {
        Err(Error::Unsupported(_)) => None,
        other => Some(other.unwrap()),
    }
}

fn color(view: &Texture, load: Load<[f32; 4]>) -> ColorTarget<'_> {
    ColorTarget { view, load, store: true }
}

/// Open a pass on one colour target.
fn begin(list: &mut CommandList, t: &Texture, load: Load<[f32; 4]>) {
    list.begin_render(&RenderPassDesc { color: &[color(t, load)], depth: None }).unwrap();
}

/// Open a pass on one colour target (cleared to black) and a depth target.
fn begin_depth(list: &mut CommandList, t: &Texture, d: &Texture, depth_load: Load<f32>) {
    list.begin_render(&RenderPassDesc { color: &[color(t, Load::Clear(BLACK))], depth: Some(DepthTarget { view: d, load: depth_load, store: true }) }).unwrap();
}

fn submit(device: &Device, list: CommandList) {
    device.submit(list).unwrap().wait().unwrap();
}

#[test]
fn errors() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let t = target(&device);
        let float_target = device.create_texture(TextureDesc::d2(16, 16, Format::R32_FLOAT)).unwrap();

        // Rule 3: formats must match.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&float_target, Load::Load)], depth: None }).unwrap();
        assert!(matches!(list.draw(&r, 3, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: format mismatch");

        // Rule 1: nothing but draws and dynamic state inside a pass.
        let mut list = device.create_command_list().unwrap();
        let cs = shaders::hlsl("RWStructuredBuffer<uint> b : register(u0); [numthreads(1,1,1)] void main() { b[0] = 1; }", "main", "cs_6_0");
        let scratch = u32s(&device, &[0]);
        let compute = device.create_compute(&cs, ComputeDesc { uav: &[&scratch], ..Default::default() }).unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: None }).unwrap();
        assert!(matches!(list.dispatch(&compute, 1, 1, 1, &[]), Err(Error::Value(_))), "{backend:?}: dispatch in a pass");
        assert!(matches!(list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None }), Err(Error::Value(_))), "{backend:?}: nested pass");
        assert!(matches!(list.copy(&scratch, &scratch, &CopyRegion::default()), Err(Error::Value(_))), "{backend:?}: copy in a pass");
        assert!(matches!(list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: draw_indexed without an index buffer");
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: submit with an open pass");

        // Dynamic state and indexed draws need a pass.
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.set_scissor(Rect { x: 0, y: 0, width: 1, height: 1 }), Err(Error::Value(_))), "{backend:?}: scissor outside a pass");
        // Rule 4: a formats-only pipeline cannot draw outside a pass.
        assert!(matches!(list.draw(&r, 3, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: draw outside a pass, no baked targets");

        // Scissor outside the target.
        begin(&mut list, &t, Load::Clear(BLACK));
        assert!(matches!(list.set_scissor(Rect { x: 8, y: 0, width: 9, height: 1 }), Err(Error::Value(_))), "{backend:?}: scissor too large");
        // Index buffer bounds.
        let ib = u32s(&device, &[0, 1, 2]);
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        assert!(matches!(list.draw_indexed(&r, 3, 1, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: indices past the end");
        assert!(matches!(list.set_index_buffer(&ib, 2, IndexFormat::U32), Err(Error::Value(_))), "{backend:?}: unaligned index offset");
        list.end_render().unwrap();
        submit(&device, list);

        // §4: a UAV hazard between two draws of one pass.
        let counter = u32s(&device, &[0]);
        let cvs = shaders::hlsl(COUNTER, "vs", "vs_6_0");
        let cps = shaders::hlsl(COUNTER, "ps", "ps_6_0");
        let c = device.create_rasterizer(&cvs, &cps, RasterizerDesc { rtv_formats: &[RGBA], uav: &[&counter], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.draw(&c, 3, 1, 0, 0, &[]).unwrap();
        assert!(matches!(list.draw(&c, 3, 1, 0, 0, &[]), Err(Error::Value(_))), "{backend:?}: UAV hazard in a pass");
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 8, 8), [255, 255, 255, 255], "{backend:?}: the first draw still ran");
    }
}
```

- [ ] **Step 5: Run the new test file; it compiles but finds no backend yet**

Run: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass`
Expected: compile error (`begin_render` not found) now. After Step 6 it compiles and passes vacuously: every backend still refuses formats-only pipelines (`require_legacy`), so `raster` returns `None`.

- [ ] **Step 6: Implement the pass methods in `command_list.rs`**

Add `pass: Option<OpenPass>` to `CommandList`. Then:
- `fn not_in_pass(&self, what: &str) -> Result<()>` returns `Error::Value(format!("{what} inside a render pass: end the pass first"))`. Call it first in `dispatch`, `dispatch_indirect`, `dispatch_rays`, `copy`, `build_tlas`, `clear`, `barrier`, `begin_render` and the crate-private `build_blas`/`init_texture`. Call it in `Device::submit` and `submit_async` too: the list arrives by value, so check `list.pass.is_some()`.
- `fn open_pass(&mut self, what: &str) -> Result<&mut OpenPass>` is the mirror image, for `set_*` and `draw_indexed*`.
- `begin_render`:

```rust
pub fn begin_render(&mut self, desc: &RenderPassDesc<'_>) -> Result<()> {
    self.not_in_pass("begin_render")?;
    if desc.color.len() > 8 {
        return Err(Error::Value(format!("at most 8 colour targets ({} given)", desc.color.len())));
    }
    if desc.color.is_empty() && desc.depth.is_none() {
        return Err(Error::Value("a render pass needs a colour or a depth target".into()));
    }
    let mut size = None;
    let mut check = |t: &Texture, depth: bool| -> Result<Format> {
        let tex = t.info().texture.ok_or_else(|| Error::Value("render pass targets must be textures".into()))?;
        if tex.dimension != crate::TextureDimension::D2 {
            return Err(Error::Value("render pass targets must be 2D textures".into()));
        }
        if tex.format.is_depth() != depth {
            return Err(Error::Value(if depth { "the depth target needs a depth format".into() } else { format!("{:?} is a depth format: use it as the depth target", tex.format) }));
        }
        let s = (t.info().width(), t.info().height());
        if *size.get_or_insert(s) != s {
            return Err(Error::Value("render pass targets must have the same size".into()));
        }
        Ok(tex.format)
    };
    let colors = desc.color.iter().map(|c| check(c.view, false)).collect::<Result<Vec<_>>>()?;
    let depth = desc.depth.map(|d| check(d.view, true)).transpose()?;
    let mut target_uses = Vec::new();
    for c in desc.color {
        target_uses.push(self.use_of(c.view.backend_impl(), Access::ColorTarget, Stages::GRAPHICS));
    }
    if let Some(d) = &desc.depth {
        target_uses.push(self.use_of(d.view.backend_impl(), Access::DepthTarget, Stages::GRAPHICS));
    }
    self.pass = Some(OpenPass::new(
        desc.color.iter().map(|c| (c.view.backend_impl().clone(), c.load, c.store)).collect(),
        desc.depth.map(|d| (d.view.backend_impl().clone(), d.load, d.store)),
        (colors, depth),
        size.unwrap(),
        target_uses,
    ));
    Ok(())
}
```

`use_of(resource, access, stages) -> Use` is the step 1 helper that turns a resource into a `Use`: the key from `view_of()`, the sub, the mips, and registration in the resource map. Use whatever name step 1 gave it; if it is inline code, extract it into this helper. `TextureDimension::D2` and `tex.dimension`: check the field name in `types.rs` (`grep -n "pub struct TextureInfo" -A10 crates/compushady/src/types.rs`). A mip view's `info()` reports the view's size; check that `t.info().width()` of a mip view returns the mip width (see `view_of` in step 1). If it returns the parent's width, use the mip's: `max(1, width >> mip)`.

- Draws: `draw`, `draw_indirect`, `dispatch_mesh` and `dispatch_mesh_indirect` keep their step 1 body when `self.pass.is_none()`. Add the rule-4 check first:

```rust
if self.pass.is_none() && r.targets.is_empty() && r.depth_target.is_none() {
    return Err(Error::Value("this Rasterizer has target formats only: draw it inside a render pass (begin_render)".into()));
}
```

When a pass is open:
1. Run the same validation (`check_push`, `check_vertex` or `mesh_limits`, the indirect bounds helper).
2. Check rule 3:

```rust
let pass = self.pass.as_ref().unwrap();
if r.state.rtv_formats != pass.formats.0 || r.state.dsv_format != pass.formats.1 {
    return Err(Error::Value(format!("the pipeline's targets ({:?}, {:?}) do not match the render pass ({:?}, {:?})", r.state.rtv_formats, r.state.dsv_format, pass.formats.0, pass.formats.1)));
}
```

3. Build the uses from the binding-table snapshot (step 1's code), *without* the pipeline's baked targets: the pass's targets replace them.
4. Call `add_uses`, set `pass.bindless |= r.heap.is_some() || bindless > 0`, and push the `PassCommand`.

- `set_viewport` rejects `width <= 0`, `height <= 0`, and `!(0.0 <= min_depth && min_depth <= max_depth && max_depth <= 1.0)` with `Error::Value`. `set_scissor` rejects `x + width > size.0 || y + height > size.1`. Metal refuses scissors outside the target, so the rule is applied on every backend. Both then push their `PassCommand`. `set_blend_constant` pushes its command.
- `set_index_buffer`:
  - Refuse a texture.
  - Refuse `offset % format.size() != 0` and `offset > buffer.size()`.
  - Add the use `Access::Index`/`Stages::INDEX` through `add_uses`.
  - Set `pass.index = Some((format, offset, buffer.size()))` and push the command.
- `draw_indexed`:
  - `let (format, offset, size) = pass.index.ok_or_else(|| Error::Value("draw_indexed needs set_index_buffer first (in this pass)".into()))?;`
  - Refuse `offset + (first_index as u64 + indices as u64) * format.size() > size`.
- `draw_indexed_indirect`: needs an index buffer, then the step 1 indirect-buffer bounds helper with `DRAW_INDEXED_INDIRECT_ARGS_SIZE` as the per-draw size. If that helper hardcodes `DRAW_INDIRECT_ARGS_SIZE`, give it a size parameter. The count buffer is handled as in `draw_indirect`.
- `end_render`: `let pass = self.pass.take().ok_or_else(|| Error::Value("end_render without begin_render".into()))?;`, then the flush described above. Build `ColorTargetImpl`, `DepthTargetImpl` and `RenderPassImpl` from `pass.color` and `pass.depth`. Map each `PassCommand` to its `Op` by borrowing its owned fields: `push: &cmd.push`, `args: &**args`, and so on.

- [ ] **Step 7: Build; run the unit tests, the full suite (unchanged) and the new file (vacuous)**

Run the Task 1 Step 8 loop. Then run:

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib
```

Expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add -- crates/compushady/src/render_pass.rs crates/compushady/tests/render_pass.rs
git commit -m "Add render passes and index buffers to command lists" -- crates/compushady/src/render_pass.rs crates/compushady/src/command_list.rs crates/compushady/src/tracker.rs crates/compushady/src/lib.rs crates/compushady/src/backend crates/compushady/tests/render_pass.rs
```

---

### Task 3: Vulkan: pipeline state, dynamic rendering, passes, indexed draws

**Files:**
- Create: `crates/compushady/src/backend/vulkan/render_pass.rs`, which holds the maps from state to `vk::` values and the pass begin/end code
- Modify: `crates/compushady/src/backend/vulkan/mod.rs`:
  - device creation (~451–470): enable `dynamicRendering` and `dualSrcBlend`;
  - `Logical` gains `dynamic_rendering: Option<ash::khr::dynamic_rendering::Device>`;
  - `capabilities()` (775) and `render_path`;
  - remove `require_legacy`.
- Modify: `crates/compushady/src/backend/vulkan/compute.rs`:
  - graphics pipeline creation (~380–470): state, dynamic viewport, scissor and blend constants, `PipelineRenderingCreateInfo`;
  - `render_pass()` (1043) becomes a call into `render_pass.rs`.
- Modify: `crates/compushady/src/backend/vulkan/command_list.rs` (the new `Op` arms, `in_pass`)
- Modify: `crates/compushady/src/backend/vulkan/resource.rs` (`attachment_view()` per texture or mip view)
- Test: append tests 1–9 to `crates/compushady/tests/render_pass.rs`

**Interfaces:**
- Consumes: Task 1 `RasterizerDescImpl::state`; Task 2 `Op::{BeginRender, EndRender, SetViewport, SetScissor, SetBlendConstant, SetIndexBuffer, DrawIndexed, DrawIndexedIndirect}` and `RenderPassImpl`.
- Produces for Task 4:

```rust
// vulkan/render_pass.rs
pub(crate) struct PassTargets { pub color: Vec<(vk::ImageView, vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::ClearValue)>, pub depth: Option<(vk::ImageView, vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp, vk::ClearValue)>, pub width: u32, pub height: u32 }
pub(crate) fn begin(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets) -> Result<()>;   // + default viewport/scissor/blend constant
pub(crate) fn end(logical: &Logical, cmd: vk::CommandBuffer);
pub(crate) fn vk_format(f: Format) -> vk::Format;   // reuse the existing map if there is one
```

Mappings (write them as `match` functions in `render_pass.rs`):
- **`BlendFactor`** → `vk::BlendFactor`:
  - `Zero`→`ZERO`, `One`→`ONE`, `Src`→`SRC_COLOR`, `OneMinusSrc`→`ONE_MINUS_SRC_COLOR`;
  - `SrcAlpha`→`SRC_ALPHA`, `OneMinusSrcAlpha`→`ONE_MINUS_SRC_ALPHA`;
  - `Dst`→`DST_COLOR`, `OneMinusDst`→`ONE_MINUS_DST_COLOR`, `DstAlpha`→`DST_ALPHA`, `OneMinusDstAlpha`→`ONE_MINUS_DST_ALPHA`;
  - `SrcAlphaSaturated`→`SRC_ALPHA_SATURATE`, `Constant`→`CONSTANT_COLOR`, `OneMinusConstant`→`ONE_MINUS_CONSTANT_COLOR`;
  - `Src1`→`SRC1_COLOR`, `OneMinusSrc1`→`ONE_MINUS_SRC1_COLOR`, `Src1Alpha`→`SRC1_ALPHA`, `OneMinusSrc1Alpha`→`ONE_MINUS_SRC1_ALPHA`.
- **`BlendOp`** → `ADD`, `SUBTRACT`, `REVERSE_SUBTRACT`, `MIN`, `MAX`.
- **`ColorWrites(m)`** → `vk::ColorComponentFlags::from_raw(m as u32)`. The bits are the same: R=1, G=2, B=4, A=8.
- **`CompareOp`** → `NEVER`, `LESS`, `EQUAL`, `LESS_OR_EQUAL`, `GREATER`, `NOT_EQUAL`, `GREATER_OR_EQUAL`, `ALWAYS`.
- **`CullMode`** → `NONE`, `FRONT`, `BACK`. Keep today's `front_face` expression from `ccw`: the flipped viewport already accounts for the winding.
- **`Topology`** → `TRIANGLE_LIST`, `TRIANGLE_STRIP`, `LINE_LIST`, `LINE_STRIP`, `POINT_LIST`.
- **`Load`**:
  - `Load` → `LOAD`;
  - `Clear(c)` → `CLEAR` with a `ClearValue` (`color.float32 = c`, or `depth_stencil.depth = d`);
  - `DontCare` → `DONT_CARE`.
- **`store`**: `true` → `STORE`, `false` → `DONT_CARE`.
- **`IndexFormat`** → `UINT16`, `UINT32`.

- [ ] **Step 1: Append tests 1–9 to `render_pass.rs`**

```rust
#[test]
fn several_draws_in_one_pass() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let t = target(&device);
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.draw(&r, 3, 2, 0, 0, &push(BLUE, BLACK, RIGHT, 0.0)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 255, 255], "{backend:?}: last draw on the left wins");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 255, 255], "{backend:?}: second instance on the right");
        assert_eq!(pixel(&device, &t, 8, 1), [0, 0, 0, 0], "{backend:?}: background");
    }
}

#[test]
fn load_and_store() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let t = target(&device);
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(GREEN, BLACK, RIGHT, 0.0)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: Load kept the first pass");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 255, 0, 255], "{backend:?}: second pass drew");
        // An empty pass that only clears.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLUE))], depth: None }).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 255, 255], "{backend:?}: Clear replaced the contents");
        // store: false then a readback is undefined: only check it runs.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::DontCare, store: false }], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
    }
}

#[test]
fn same_pipeline_two_targets() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let (a, b) = (target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&a, Load::Clear(BLACK))], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&b, Load::Clear(BLACK))], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &a, 2, 8), [255, 0, 0, 255], "{backend:?}: first target");
        assert_eq!(pixel(&device, &b, 2, 8), [0, 255, 0, 255], "{backend:?}: second target");
    }
}

/// Draw `src` over a target cleared to `dst` with one blend state; the pixel at (8, 8).
fn blended(device: &Device, v: &Buffer, blend: BlendState, ps: &str, dst: [f32; 4], p: &[u8], constant: Option<[f32; 4]>) -> Option<[u8; 4]> {
    let r = raster(device, v, St { ps: Some(ps), blend: &[blend], ..Default::default() })?;
    let t = target(device);
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(dst))], depth: None }).unwrap();
    if let Some(c) = constant {
        list.set_blend_constant(c).unwrap();
    }
    list.draw(&r, 3, 1, 0, 0, p).unwrap();
    list.end_render().unwrap();
    submit(device, list);
    Some(pixel(device, &t, 8, 8))
}

#[test]
fn blending() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &FULL);
        if raster(&device, &v, St::default()).is_none() {
            continue;
        }
        let one_one = |op| BlendComponent { src: BlendFactor::One, dst: BlendFactor::One, op };
        let dst = [0.2, 0.4, 0.6, 1.0];
        let src = solid([0.4, 0.2, 0.2, 0.0]);
        for (op, expected) in [
            (BlendOp::Add, [153, 153, 204, 255]),
            (BlendOp::Subtract, [51, 0, 0, 0]),
            (BlendOp::ReverseSubtract, [0, 51, 102, 255]),
            (BlendOp::Min, [51, 51, 51, 0]),
            (BlendOp::Max, [102, 102, 153, 255]),
        ] {
            let b = BlendState { color: one_one(op), alpha: one_one(op), ..Default::default() };
            let got = blended(&device, &v, b, "ps", dst, &src, None).unwrap();
            assert!(close(got, expected), "{backend:?}: {op:?} gave {got:?}, expected {expected:?}");
        }
        let over = BlendState { color: BlendComponent { src: BlendFactor::SrcAlpha, dst: BlendFactor::OneMinusSrcAlpha, op: BlendOp::Add }, ..Default::default() };
        let got = blended(&device, &v, over, "ps", BLUE, &solid([1.0, 0.0, 0.0, 0.25]), None).unwrap();
        assert!(close(got, [64, 0, 191, 64]), "{backend:?}: alpha blending gave {got:?}");
        let constant = BlendState { color: BlendComponent { src: BlendFactor::Constant, dst: BlendFactor::Zero, op: BlendOp::Add }, ..Default::default() };
        let got = blended(&device, &v, constant, "ps", BLACK, &solid([1.0, 1.0, 1.0, 1.0]), Some([0.2, 0.4, 0.6, 1.0])).unwrap();
        assert!(close(got, [51, 102, 153, 255]), "{backend:?}: blend constant gave {got:?}");
        let red_only = BlendState { write_mask: ColorWrites::R, ..Default::default() };
        let got = blended(&device, &v, red_only, "ps", BLACK, &solid([1.0, 1.0, 1.0, 1.0]), None).unwrap();
        assert_eq!(got, [255, 0, 0, 0], "{backend:?}: write mask");
        if device.capabilities().dual_source_blending {
            let dual = BlendState { color: BlendComponent { src: BlendFactor::Src1, dst: BlendFactor::OneMinusSrc1, op: BlendOp::Add }, ..Default::default() };
            let got = blended(&device, &v, dual, "ps_dual", BLACK, &push([1.0, 1.0, 1.0, 1.0], [0.2, 0.4, 0.6, 1.0], 0.0, 0.0), None).unwrap();
            assert!(close(got, [51, 102, 153, 255]), "{backend:?}: dual-source blending gave {got:?}");
        }
    }
}

#[test]
fn depth() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let ds = |compare, write| DepthState { compare, write, ..Default::default() };
        let make = |d: DepthState| raster(&device, &v, St { depth: Some(D32), depth_state: Some(d), ..Default::default() });
        let Some(greater) = make(ds(CompareOp::GreaterEqual, true)) else { continue };
        // Reverse-Z: clear to 0, nearer (bigger) wins.
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(0.0));
        list.draw(&greater, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.3)).unwrap();
        list.draw(&greater, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.2)).unwrap();
        list.draw(&greater, 3, 1, 0, 0, &push(BLUE, BLACK, RIGHT, 0.7)).unwrap();
        list.draw(&greater, 3, 1, 0, 0, &push(GREEN, BLACK, RIGHT, 0.5)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: reverse-Z rejected the farther draw");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 255, 255], "{backend:?}: reverse-Z kept the nearer draw");
        // Equal after a depth pre-pass.
        let less = make(ds(CompareOp::Less, true)).unwrap();
        let equal = make(ds(CompareOp::Equal, false)).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&less, 3, 1, 0, 0, &push(BLACK, BLACK, 0.0, 0.5)).unwrap();
        list.draw(&equal, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.5)).unwrap();
        list.draw(&equal, 3, 1, 0, 0, &push(BLUE, BLACK, 0.0, 0.4)).unwrap();
        list.draw(&equal, 3, 1, 0, 0, &push(GREEN, BLACK, RIGHT, 0.5)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: Equal shaded the matching pixels only");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 0, 0], "{backend:?}: Equal against the cleared depth");
        // write: false leaves depth untouched.
        let no_write = make(ds(CompareOp::Less, false)).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&no_write, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.3)).unwrap();
        list.draw(&less, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: write: false");
        // Depth bias moves a coplanar triangle in front.
        let biased = make(DepthState { compare: CompareOp::Less, write: true, bias: DepthBias { constant: -1000, slope: 0.0, clamp: 0.0 } }).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&less, 3, 2, 0, 0, &push(RED, BLACK, RIGHT, 0.5)).unwrap();
        list.draw(&biased, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5)).unwrap();
        list.draw(&less, 3, 1, 0, 0, &push(GREEN, BLACK, RIGHT, 0.5)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: depth bias");
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: no bias, coplanar, Less rejects");
    }
}

#[test]
fn cull() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let (cw, ccw) = (verts(&device, &L), verts(&device, &L_CCW));
        for (mode, cw_drawn, ccw_drawn) in [(CullMode::None, true, true), (CullMode::Back, true, false), (CullMode::Front, false, true)] {
            let Some(a) = raster(&device, &cw, St { cull: Some(mode), ..Default::default() }) else { break };
            let b = raster(&device, &ccw, St { cull: Some(mode), ..Default::default() }).unwrap();
            let t = target(&device);
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: None }).unwrap();
            list.draw(&a, 3, 1, 0, 0, &solid(RED)).unwrap();
            list.draw(&b, 3, 1, 0, 0, &push(RED, BLACK, RIGHT, 0.0)).unwrap();
            list.end_render().unwrap();
            submit(&device, list);
            let on = |drawn| if drawn { [255, 0, 0, 255] } else { [0, 0, 0, 0] };
            assert_eq!(pixel(&device, &t, 2, 8), on(cw_drawn), "{backend:?}: {mode:?} clockwise");
            assert_eq!(pixel(&device, &t, 13, 8), on(ccw_drawn), "{backend:?}: {mode:?} counter-clockwise");
        }
    }
}

#[test]
fn topology() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let row = 1.0 - 8.5 / 8.0;
        let line = verts(&device, &[[-1.0, row, 0.0, 1.0], [1.0, row, 0.0, 1.0]]);
        let Some(lines) = raster(&device, &line, St { topology: Some(Topology::LineList), cull: Some(CullMode::None), ..Default::default() }) else { continue };
        let quad = verts(&device, &[[0.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]]);
        let strip = raster(&device, &quad, St { topology: Some(Topology::TriangleStrip), cull: Some(CullMode::None), ..Default::default() }).unwrap();
        let px = |x: f32, y: f32| [(x + 0.5) / 8.0 - 1.0, 1.0 - (y + 0.5) / 8.0, 0.0, 1.0];
        let pts = verts(&device, &[px(3.0, 3.0), px(12.0, 12.0)]);
        let points = raster(&device, &pts, St { vs: Some("vs_point"), topology: Some(Topology::PointList), ..Default::default() }).unwrap();
        let (a, b, c) = (target(&device), target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        for (t, r, n) in [(&a, &lines, 2), (&b, &strip, 4), (&c, &points, 2)] {
            list.begin_render(&RenderPassDesc { color: &[color(t, Load::Clear(BLACK))], depth: None }).unwrap();
            list.draw(r, n, 1, 0, 0, &solid(RED)).unwrap();
            list.end_render().unwrap();
        }
        submit(&device, list);
        assert_eq!(pixel(&device, &a, 5, 8), [255, 0, 0, 255], "{backend:?}: line");
        assert_eq!(pixel(&device, &a, 5, 4), [0, 0, 0, 0], "{backend:?}: off the line");
        assert_eq!(pixel(&device, &b, 12, 2), [255, 0, 0, 255], "{backend:?}: strip, first triangle");
        assert_eq!(pixel(&device, &b, 12, 14), [255, 0, 0, 255], "{backend:?}: strip, second triangle");
        assert_eq!(pixel(&device, &b, 3, 8), [0, 0, 0, 0], "{backend:?}: strip, left half empty");
        assert_eq!(pixel(&device, &c, 3, 3), [255, 0, 0, 255], "{backend:?}: first point");
        assert_eq!(pixel(&device, &c, 12, 12), [255, 0, 0, 255], "{backend:?}: second point");
        assert_eq!(pixel(&device, &c, 4, 3), [0, 0, 0, 0], "{backend:?}: one pixel per point");
    }
}

#[test]
fn viewport_and_scissor() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &FULL);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let (a, b) = (target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&a, Load::Clear(BLACK))], depth: None }).unwrap();
        list.set_viewport(Viewport { x: 8.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Dynamic state resets at begin_render: this pass sets a scissor only.
        list.begin_render(&RenderPassDesc { color: &[color(&b, Load::Clear(BLACK))], depth: None }).unwrap();
        list.set_scissor(Rect { x: 0, y: 8, width: 8, height: 8 }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &a, 12, 4), [255, 0, 0, 255], "{backend:?}: inside the viewport (top right)");
        assert_eq!(pixel(&device, &a, 4, 4), [0, 0, 0, 0], "{backend:?}: left of the viewport");
        assert_eq!(pixel(&device, &a, 12, 12), [0, 0, 0, 0], "{backend:?}: below the viewport");
        assert_eq!(pixel(&device, &b, 4, 12), [0, 255, 0, 255], "{backend:?}: inside the scissor (bottom left)");
        assert_eq!(pixel(&device, &b, 12, 12), [0, 0, 0, 0], "{backend:?}: outside the scissor");
    }
}

#[test]
fn indexed_draws() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let ib32 = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        let ib16 = gpu_bytes(&device, &[3u16, 4, 5, 0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(), 2);
        let cs = shaders::hlsl(
            "RWStructuredBuffer<uint> a : register(u0); [numthreads(1,1,1)] void main() { a[0] = 3; a[1] = 1; a[2] = 3; a[3] = 0; a[4] = 0; }",
            "main",
            "cs_6_0",
        );
        let args = u32s(&device, &[0; 5]);
        let fill = device.create_compute(&cs, ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let targets: Vec<Texture> = (0..6).map(|_| target(&device)).collect();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&fill, 1, 1, 1, &[]).unwrap();
        // u32, first_index.
        begin(&mut list, &targets[0], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 3, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // u16.
        begin(&mut list, &targets[1], Load::Clear(BLACK));
        list.set_index_buffer(&ib16, 0, IndexFormat::U16).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // base_vertex.
        begin(&mut list, &targets[2], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 3, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Instancing.
        begin(&mut list, &targets[3], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 2, 0, 0, 0, &push(RED, BLACK, RIGHT, 0.0)).unwrap();
        list.end_render().unwrap();
        // Indirect, with arguments written by the dispatch above (a barrier hoisted before the pass).
        begin(&mut list, &targets[4], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed_indirect(&r, DrawIndirect::new(&args, 0), &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Index offset (bytes) on set_index_buffer.
        begin(&mut list, &targets[5], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 12, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        let red = [255, 0, 0, 255];
        let none = [0, 0, 0, 0];
        let lr = |t: &Texture| (pixel(&device, t, 2, 8), pixel(&device, t, 13, 8));
        assert_eq!(lr(&targets[0]), (none, red), "{backend:?}: u32 indices, first_index");
        assert_eq!(lr(&targets[1]), (none, red), "{backend:?}: u16 indices");
        // D3D12's SV_VertexID does not include the base vertex (see the module doc of rasterizer.rs).
        let base = if backend == BackendKind::D3D12 { (red, none) } else { (none, red) };
        assert_eq!(lr(&targets[2]), base, "{backend:?}: base_vertex");
        assert_eq!(lr(&targets[3]), (red, red), "{backend:?}: instancing");
        assert_eq!(lr(&targets[4]), (none, red), "{backend:?}: draw_indexed_indirect");
        assert_eq!(lr(&targets[5]), (none, red), "{backend:?}: index buffer offset");
    }
}
```

The base-vertex assertion encodes the D3D convention DXC documents: D3D's `SV_VertexID` excludes both the start vertex and the base vertex (`-fvk-support-nonzero-base-vertex` exists to emulate that on Vulkan). If D3D12 in Task 5 shows the opposite, make the expectation the same on every backend and say so in the doc instead. In both cases, extend the existing paragraph of the `rasterizer.rs` module doc ("`SV_VertexID` and `SV_InstanceID` follow each API…") to cover indexed draws and the base vertex.

- [ ] **Step 2: Run on Vulkan and watch them skip**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass
rm -f R:/gpu-slot.lock
```

Expected: everything "passes", because `raster` returns `None` (`require_legacy`). Now delete the two `require_legacy` calls in `vulkan/mod.rs` and rerun. Expected: the pipeline-state tests fail on their colour asserts, and `end_render` fails with `Unsupported("render passes on the vulkan backend")`.

- [ ] **Step 3: Device features**

In device creation (`vulkan/mod.rs` ~451–470):
- If the device advertises `VK_KHR_dynamic_rendering` and `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING` is not `1`:
  - add the extension name;
  - chain `vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true)` into `features2`, checking the feature first with a `PhysicalDeviceFeatures2` query, as the mesh-shader probe at ~379 does;
  - create `ash::khr::dynamic_rendering::Device::new(instance, &device)`.
- Enable `features.dual_src_blend` when `get_physical_device_features(physical).dual_src_blend == vk::TRUE`.
- Store `dynamic_rendering: Option<…>` and `dual_source: bool` on `Logical`.
- `capabilities()`: `dual_source_blending: self.logical.dual_source`.
- `render_path()`: `"dynamic-rendering"` or `"render-pass"`.

MoltenVK advertises `VK_KHR_dynamic_rendering`, so the Mac takes the dynamic path. The instance stays at API 1.2: use the KHR extension entry points, not 1.3 core.

- [ ] **Step 4: Pipeline state in the graphics pipeline creation (`compute.rs` ~380–470)**

Build from `desc.state`:
- `PipelineColorBlendAttachmentState`, one per `state.blend[i]`: `blend_enable(!b.is_disabled())`, the six factors and ops through the maps, `color_write_mask`.
- `PipelineDepthStencilStateCreateInfo`: `depth_test_enable(state.dsv_format.is_some())`, `depth_write_enable(state.dsv_format.is_some() && state.depth.write)`, `depth_compare_op(map(state.depth.compare))`.
- `PipelineRasterizationStateCreateInfo`:
  - `cull_mode(map(state.cull))`;
  - today's `front_face` and `polygon_mode` (wireframe);
  - `depth_bias_enable(!state.depth.bias.is_zero())`;
  - `depth_bias_constant_factor(bias.constant as f32)`, `depth_bias_slope_factor(bias.slope)`, `depth_bias_clamp(bias.clamp)`.
- `PipelineInputAssemblyStateCreateInfo`: `topology(map(state.topology))`.
- `PipelineDynamicStateCreateInfo` with `VIEWPORT`, `SCISSOR` and `BLEND_CONSTANTS`. The viewport state keeps `viewport_count(1).scissor_count(1)` with no static values.
- Colour formats from `state.rtv_formats` and the depth format from `state.dsv_format`, not from `rtv`/`dsv`.
- With `logical.dynamic_rendering`: chain `vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(depth_or_UNDEFINED)` into `GraphicsPipelineCreateInfo` and leave `render_pass` null.
- Without dynamic rendering: Task 4. Until then, keep creating today's per-pipeline render pass from the resolved formats, with `LOAD`/`STORE` attachments.

The per-pipeline framebuffer for baked targets stays for out-of-pass draws in this task. Task 4 replaces it with the cache.

- [ ] **Step 5: Attachment views (`resource.rs`)**

`fn attachment_view(&self) -> Result<vk::ImageView>` on the Vulkan texture resource and on mip views returns a 2D view of the one mip (a colour or depth aspect, by format), created on first call and cached in a `OnceLock<vk::ImageView>`. It is destroyed in the resource's `Drop`, before the image. If graphics pipeline creation already creates such views for its framebuffer, replace that code with calls to `attachment_view()`.

- [ ] **Step 6: `render_pass.rs`: begin and end with dynamic rendering, default dynamic state**

```rust
pub(crate) fn begin(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets) -> Result<()> {
    let d = &logical.device;
    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: t.width, height: t.height } };
    match &logical.dynamic_rendering {
        Some(dr) => {
            let colors: Vec<vk::RenderingAttachmentInfo> = t.color.iter().map(|(view, _, load, store, clear)| {
                vk::RenderingAttachmentInfo::default().image_view(*view).image_layout(vk::ImageLayout::GENERAL).load_op(*load).store_op(*store).clear_value(*clear)
            }).collect();
            let depth = t.depth.map(|(view, _, load, store, clear)| {
                vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL).load_op(load).store_op(store).clear_value(clear)
            });
            let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
            if let Some(depth) = depth.as_ref() {
                info = info.depth_attachment(depth);
            }
            unsafe { dr.cmd_begin_rendering(cmd, &info) };
        }
        // Task 4 implements it; until then `begin_fallback` is a stub returning Err(Unsupported).
        None => begin_fallback(logical, cmd, t, area)?,
    }
    set_viewport(d, cmd, &Viewport { x: 0.0, y: 0.0, width: t.width as f32, height: t.height as f32, min_depth: 0.0, max_depth: 1.0 });
    unsafe {
        d.cmd_set_scissor(cmd, 0, &[area]);
        d.cmd_set_blend_constants(cmd, &[0.0; 4]);
    }
    Ok(())
}

/// Flipped (negative height), as today, so clip space matches the other backends.
pub(crate) fn set_viewport(d: &ash::Device, cmd: vk::CommandBuffer, v: &Viewport) {
    let vp = vk::Viewport { x: v.x, y: v.y + v.height, width: v.width, height: -v.height, min_depth: v.min_depth, max_depth: v.max_depth };
    unsafe { d.cmd_set_viewport(cmd, 0, &[vp]) };
}

pub(crate) fn end(logical: &Logical, cmd: vk::CommandBuffer) {
    match &logical.dynamic_rendering {
        Some(dr) => unsafe { dr.cmd_end_rendering(cmd) },
        None => unsafe { logical.device.cmd_end_render_pass(cmd) },
    }
}
```

Use the device handle under the name `Logical` actually has (`logical.device` above). Today's `render_pass()` helper (`compute.rs:1043`) is used for out-of-pass draws on the baked targets:
- it builds `PassTargets` from the baked targets' attachment views with `LOAD`/`STORE` (no clear);
- `Op::Clear` builds one with `CLEAR` and the colour, and depth 1.0;
- it calls `begin`, the draw closure, then `end`.

That keeps today's semantics and moves every pipeline onto the same path.

- [ ] **Step 7: The new `Op` arms in `vulkan/command_list.rs`**

Add `in_pass: bool` and `index: Option<(vk::Buffer, u64, vk::IndexType)>` to `VulkanCommandList`.
- `BeginRender`: build `PassTargets` from `pass.color` and `pass.depth` (`attachment_view()`, `vk_format`, the load/store/clear maps), call `begin`, set `in_pass = true`.
- `EndRender`: call `end`, set `in_pass = false`.
- `SetViewport(v)`: `set_viewport`. `SetScissor(r)`: `cmd_set_scissor` with `Offset2D { x: r.x as i32, y: r.y as i32 }`. `SetBlendConstant(c)`: `cmd_set_blend_constants`.
- `SetIndexBuffer`: `cmd_bind_index_buffer(cmd, buffer, offset, map(format))`.
- `Draw`, `DrawIndirect`, `DispatchMesh*`: when `in_pass`, bind the pipeline, descriptor set and push constants and draw, with no own pass. Otherwise use the step 1 path through `render_pass()`.
- `DrawIndexed`: bind as above, then `cmd_draw_indexed(cmd, indices, instances, first_index, base_vertex, first_instance)`.
- `DrawIndexedIndirect`: `cmd_draw_indexed_indirect(cmd, args, offset, draw_count, stride)`. With a count buffer, `cmd_draw_indexed_indirect_count` goes through the same loader and fallback as step 1's `DrawIndirect` count.

- [ ] **Step 8: Run tests 1–10 on Vulkan (Windows)**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass
rm -f R:/gpu-slot.lock
```

Expected: 10 passed. On a failure, check the pixel coordinates against the geometry comments before changing the backend.

- [ ] **Step 9: Full Vulkan suite on Windows, then Linux and the Mac (MoltenVK)**

Run the Task 1 Step 8 loop on Windows. Then on Linux:

```bash
git -c core.autocrlf=false archive HEAD | ssh 192.168.173.111 "mkdir -p /var/tmp/roberto-br/compushady-cmdlist && tar -x -C /var/tmp/roberto-br/compushady-cmdlist && cd /var/tmp/roberto-br/compushady-cmdlist && find . -exec touch {} + && COMPUSHADY_TEST_BACKEND=vulkan cargo test -p compushady 2>&1 | grep -E '^test result|FAILED|panicked'"
```

Run the same with `ssh roberta@192.168.173.5` and `~/compushady-cmdlist` on the Mac. Archive the committed tree: commit first (Step 10), then archive.

- [ ] **Step 10: Commit**

```bash
git add -- crates/compushady/src/backend/vulkan/render_pass.rs
git commit -m "Vulkan render passes, raster state and indexed draws" -- crates/compushady/src/backend/vulkan crates/compushady/src/rasterizer.rs crates/compushady/tests/render_pass.rs
```

---

### Task 4: Vulkan without dynamic rendering: render-pass and framebuffer cache

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/render_pass.rs` (`begin_fallback`, the caches)
- Modify: `crates/compushady/src/backend/vulkan/mod.rs` (the caches live on `Logical`, freed on drop)
- Modify: `crates/compushady/src/backend/vulkan/compute.rs`: in fallback mode, pipelines are created against the cached render pass; delete the per-pipeline render pass and framebuffer.
- Modify: `crates/compushady/src/backend/vulkan/resource.rs`: dropping an attachment view frees the framebuffers that use it.
- Test: `crates/compushady/tests/render_pass.rs` (one test that checks the path)

**Interfaces:**
- Consumes: Task 3 `PassTargets`, `begin`, `end`, `attachment_view`.
- Produces:

```rust
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct RenderPassKey { pub color: Vec<(vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp)>, pub depth: Option<(vk::Format, vk::AttachmentLoadOp, vk::AttachmentStoreOp)> }
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct FramebufferKey { pub render_pass: vk::RenderPass, pub views: Vec<vk::ImageView>, pub width: u32, pub height: u32 }
impl Logical {
    pub(crate) fn render_pass_for(&self, key: &RenderPassKey) -> Result<vk::RenderPass>;      // cached
    /// For pipeline creation: formats with LOAD/STORE (compatible with every load/store variant).
    pub(crate) fn compatible_render_pass(&self, colors: &[vk::Format], depth: Option<vk::Format>) -> Result<vk::RenderPass>;
    pub(crate) fn framebuffer_for(&self, key: &FramebufferKey) -> Result<vk::Framebuffer>;    // cached
    pub(crate) fn forget_view(&self, view: vk::ImageView);                                     // drops framebuffers using it
}
pub(crate) fn begin_fallback(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets, area: vk::Rect2D) -> Result<()>;
```

- [ ] **Step 1: Write the failing path test**

Append to `render_pass.rs`:

```rust
/// Spec §7.11: run the whole file again with COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1; this test
/// proves the variable took effect.
#[test]
fn vulkan_render_path_follows_the_environment() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan {
            continue;
        }
        let forced = std::env::var("COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING").as_deref() == Ok("1");
        if forced {
            assert_eq!(device.debug_render_path(), "render-pass");
        } else {
            assert!(["dynamic-rendering", "render-pass"].contains(&device.debug_render_path()));
        }
    }
}
```

Run: `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass` (with the GPU lock).
Expected: the path test passes, because Task 3 Step 3 already honours the variable. Every pass test fails with `Unsupported` from `begin_fallback`.

- [ ] **Step 2: Implement the caches on `Logical`**

- **Storage:** `render_passes: Mutex<HashMap<RenderPassKey, vk::RenderPass>>` and `framebuffers: Mutex<HashMap<FramebufferKey, vk::Framebuffer>>`.
- **Render pass creation:**
  - one `AttachmentDescription` per colour target and the depth target: format, `samples(TYPE_1)`, the load and store ops, `stencil_*` set to `DONT_CARE`, `initial_layout` and `final_layout` both `GENERAL`;
  - one subpass with `GENERAL` attachment references;
  - no subpass dependencies, since the tracker's barriers come before the pass.
- **Framebuffers:** `vk::FramebufferCreateInfo` with the views, the size and `layers(1)`.
- **`forget_view(view)`:** removes and destroys every framebuffer whose key contains `view`.
- **`Drop for Logical`:** destroys every cached framebuffer, then every render pass, before the device. Follow whatever order `Logical`'s drop uses for other objects.

Framebuffers in flight: a list keeps its resources alive until its fence completes (step 1 `keep`). So a view's `Drop`, and therefore `forget_view`, only runs once no submitted work uses it.

- [ ] **Step 3: `begin_fallback`**

```rust
pub(crate) fn begin_fallback(logical: &Logical, cmd: vk::CommandBuffer, t: &PassTargets, area: vk::Rect2D) -> Result<()> {
    let key = RenderPassKey {
        color: t.color.iter().map(|(_, f, l, s, _)| (*f, *l, *s)).collect(),
        depth: t.depth.map(|(_, f, l, s, _)| (f, l, s)),
    };
    let render_pass = logical.render_pass_for(&key)?;
    let views: Vec<vk::ImageView> = t.color.iter().map(|c| c.0).chain(t.depth.map(|d| d.0)).collect();
    let framebuffer = logical.framebuffer_for(&FramebufferKey { render_pass, views, width: t.width, height: t.height })?;
    let clears: Vec<vk::ClearValue> = t.color.iter().map(|c| c.4).chain(t.depth.map(|d| d.4)).collect();
    let info = vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffer).render_area(area).clear_values(&clears);
    unsafe { logical.device.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE) };
    Ok(())
}
```

- [ ] **Step 4: Pipelines in fallback mode**

When `logical.dynamic_rendering.is_none()`, graphics pipeline creation sets `render_pass(logical.compatible_render_pass(&formats, depth)?)` and `subpass(0)`. Delete the per-pipeline `VkRenderPass` and `VkFramebuffer` creation and destruction. Out-of-pass draws already go through `begin`, so `begin_fallback` covers them. The `VulkanRasterizer` fields for those objects go away.

- [ ] **Step 5: Run the whole file in both modes, then the full suite in fallback mode**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass
COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady
rm -f R:/gpu-slot.lock
```

Expected: everything passes in both modes. Repeat on Linux; it uses the same commands as Task 3 Step 9 with the variable added.

- [ ] **Step 6: Commit**

```bash
git commit -m "Vulkan render passes without dynamic rendering" -- crates/compushady/src/backend/vulkan crates/compushady/tests/render_pass.rs
```

---

### Task 5: D3D12

**Files:**
- Modify: `crates/compushady/src/backend/d3d12/compute.rs`:
  - `new_graphics` (260) and the PSO (403): blend 350/411, depth 364/425, topology type 432;
  - per-draw recording: OMSetRenderTargets 792, RSSetViewports 798, IASetPrimitiveTopology 800.
- Modify: `crates/compushady/src/backend/d3d12/command_list.rs`:
  - the new `Op` arms;
  - a per-list RTV/DSV descriptor heap;
  - an indexed command signature.
- Modify: `crates/compushady/src/backend/d3d12/mod.rs`: `capabilities()` (340) with `dual_source_blending: true`; remove `require_legacy`.

**Interfaces:**
- Consumes: Task 1 `RasterState`; Task 2 ops; the tests from Tasks 2–4 (`render_pass.rs`).
- Produces: nothing new for other tasks.

Mappings:
- **Colour component, `BlendFactor`** → `D3D12_BLEND_*`:
  - `Zero`→`ZERO`, `One`→`ONE`, `Src`→`SRC_COLOR`, `OneMinusSrc`→`INV_SRC_COLOR`;
  - `SrcAlpha`→`SRC_ALPHA`, `OneMinusSrcAlpha`→`INV_SRC_ALPHA`;
  - `Dst`→`DEST_COLOR`, `OneMinusDst`→`INV_DEST_COLOR`, `DstAlpha`→`DEST_ALPHA`, `OneMinusDstAlpha`→`INV_DEST_ALPHA`;
  - `SrcAlphaSaturated`→`SRC_ALPHA_SAT`, `Constant`→`BLEND_FACTOR`, `OneMinusConstant`→`INV_BLEND_FACTOR`;
  - `Src1`→`SRC1_COLOR`, `OneMinusSrc1`→`INV_SRC1_COLOR`, `Src1Alpha`→`SRC1_ALPHA`, `OneMinusSrc1Alpha`→`INV_SRC1_ALPHA`.
- **Alpha component:** D3D12 refuses `*_COLOR` factors there, so map them to their alpha twins: `Src`→`SRC_ALPHA`, `OneMinusSrc`→`INV_SRC_ALPHA`, `Dst`→`DEST_ALPHA`, `OneMinusDst`→`INV_DEST_ALPHA`, `Src1`→`SRC1_ALPHA`, `OneMinusSrc1`→`INV_SRC1_ALPHA`. Everything else maps as for colour. Vulkan, Metal and wgpu read the alpha channel of a colour factor in the alpha equation, so the results agree.
- **`BlendOp`** → `D3D12_BLEND_OP_ADD`, `SUBTRACT`, `REV_SUBTRACT`, `MIN`, `MAX`.
- **`ColorWrites(m)`** → `RenderTargetWriteMask = m`. The bits are the same.
- **`CompareOp`** → `D3D12_COMPARISON_FUNC_NEVER`, `LESS`, `EQUAL`, `LESS_EQUAL`, `GREATER`, `NOT_EQUAL`, `GREATER_EQUAL`, `ALWAYS`.
- **`CullMode`** → `D3D12_CULL_MODE_NONE`, `FRONT`, `BACK`.
- **`Topology`:**
  - type: `TRIANGLE` for list and strip, `LINE` for list and strip, `POINT`;
  - `IASetPrimitiveTopology`: `D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST`, `TRIANGLESTRIP`, `LINELIST`, `LINESTRIP`, `POINTLIST`.
- **`IndexFormat`** → `DXGI_FORMAT_R16_UINT`, `DXGI_FORMAT_R32_UINT`.

- [ ] **Step 1: Run the file on D3D12; everything skips**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass
rm -f R:/gpu-slot.lock
```

Delete the `require_legacy` calls in `d3d12/mod.rs` and rerun. Expected: failures (`Unsupported` from `record`, wrong colours).

- [ ] **Step 2: PSO state**

In the PSO description:
- `BlendState.IndependentBlendEnable = TRUE`. `RenderTarget[i]` comes from `state.blend[i]`: `BlendEnable = !is_disabled()`, the six fields, `RenderTargetWriteMask`.
- `NumRenderTargets` and `RTVFormats[i]` come from `state.rtv_formats`; `DSVFormat` comes from `state.dsv_format` (`DXGI_FORMAT_UNKNOWN` when `None`). `Format.0` is the DXGI value already.
- `DepthStencilState`: `DepthEnable = dsv_format.is_some()`, `DepthWriteMask = ALL` if write else `ZERO`, `DepthFunc`.
- `RasterizerState`: `CullMode`, `DepthBias = bias.constant`, `SlopeScaledDepthBias = bias.slope`, `DepthBiasClamp = bias.clamp`, and today's `FrontCounterClockwise` and `FillMode`.
- `PrimitiveTopologyType` from the map.

Store `topology: D3D_PRIMITIVE_TOPOLOGY` on the pipeline for `IASetPrimitiveTopology` (800). Apply the same changes to the mesh PSO (the stream description at 260), except topology: mesh PSOs have no topology type.

- [ ] **Step 3: Pass ops in `d3d12/command_list.rs`**

- **Heap:** the list owns a CPU-only `ID3D12DescriptorHeap` for RTVs (64 entries) and one for DSVs (16). When full, it allocates a bigger one; keep the old ones alive in the list's keep vector until the fence completes.
- **`BeginRender`:**
  - For each colour target, call `CreateRenderTargetView` with `D3D12_RENDER_TARGET_VIEW_DESC { Format, ViewDimension: TEXTURE2D, Texture2D: { MipSlice } }`. `MipSlice` is the mip from `view_of()`, 0 for a whole texture. Do the same for the depth target with `CreateDepthStencilView`.
  - `OMSetRenderTargets(n, rtvs, FALSE, dsv)`.
  - `Load::Clear(c)` → `ClearRenderTargetView(rtv, c, None)`; `Load::Clear(d)` on depth → `ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, d, 0, None)`.
  - `Load::DontCare` → `DiscardResource(resource, Some(&D3D12_DISCARD_REGION { NumRects: 0, FirstSubresource: mip, NumSubresources: 1, .. }))`.
  - `RSSetViewports` and `RSSetScissorRects` to the whole target; `OMSetBlendFactor(&[0.0; 4])`.
  - Remember the targets for `EndRender`; set `in_pass`.
- **`EndRender`:** for each target with `store == false`, `DiscardResource` on that subresource. Clear `in_pass`.
- **`SetViewport`:** `D3D12_VIEWPORT { TopLeftX: x, TopLeftY: y, Width, Height, MinDepth, MaxDepth }`.
- **`SetScissor`:** `RECT { left: x, top: y, right: x + w, bottom: y + h }`.
- **`SetBlendConstant`:** `OMSetBlendFactor`.
- **`SetIndexBuffer`:** `IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: GetGPUVirtualAddress() + offset, SizeInBytes: (size - offset) as u32, Format }))`.
- **Draw arms:**
  - When `in_pass`, skip the per-draw `OMSetRenderTargets` and viewport (792/798).
  - Always call `IASetPrimitiveTopology(pipeline.topology)`.
  - `DrawIndexed` → `DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance)`.
  - `DrawIndexedIndirect` → `ExecuteIndirect` with a command signature whose argument is `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED`, with `ByteStride = stride` (cached per stride on the device, as step 1 does for `DRAW`). The count buffer is passed as in step 1.

Resource states come from the tracker's table: `ColorTarget` → `RENDER_TARGET`, `DepthTarget` → `DEPTH_WRITE`, `Index` → `INDEX_BUFFER`. `DiscardResource` needs `RENDER_TARGET` or `DEPTH_WRITE`, which the hoisted barriers guarantee.

- [ ] **Step 4: Run the file and the full suite on D3D12, with the debug layer**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady
rm -f R:/gpu-slot.lock
```

Expected: all pass. If `indexed_draws` fails only on the base-vertex assert, apply the doc rule in Task 3 Step 1.

- [ ] **Step 5: Commit**

```bash
git commit -m "D3D12 render passes, raster state and indexed draws" -- crates/compushady/src/backend/d3d12 crates/compushady/src/rasterizer.rs crates/compushady/tests/render_pass.rs
```

---

### Task 6: Metal (on the Mac)

**Files:**
- Modify: `crates/compushady/src/backend/metal/rasterizer.rs`:
  - `new` (110), `MTLRenderPipelineDescriptor` (142): blend, formats, topology class;
  - `MTLDepthStencilDescriptor` (186): through the cache;
  - per-draw state (221–222).
- Modify: `crates/compushady/src/backend/metal/command_list.rs`: pass encoders and the new ops.
- Modify: `crates/compushady/src/backend/metal/mod.rs`:
  - the depth-stencil state cache on the device;
  - `capabilities()` (194) with `dual_source_blending: true`;
  - remove `require_legacy`.

**Interfaces:**
- Consumes: Task 1, Task 2, the tests.
- Produces: nothing new.

Mappings:
- **`BlendFactor`** → `MTLBlendFactor`:
  - `Zero`, `One`, `SourceColor`, `OneMinusSourceColor`, `SourceAlpha`, `OneMinusSourceAlpha`;
  - `DestinationColor`, `OneMinusDestinationColor`, `DestinationAlpha`, `OneMinusDestinationAlpha`;
  - `SourceAlphaSaturated`, `BlendColor`, `OneMinusBlendColor`;
  - `Source1Color`, `OneMinusSource1Color`, `Source1Alpha`, `OneMinusSource1Alpha`.
- **`BlendOp`** → `Add`, `Subtract`, `ReverseSubtract`, `Min`, `Max`.
- **`ColorWrites`:** Metal's bits run the other way (`Red` = 8, `Green` = 4, `Blue` = 2, `Alpha` = 1). Build the mask: `(m & 1) << 3 | (m & 2) << 1 | (m & 4) >> 1 | (m & 8) >> 3`.
- **`CompareOp`** → `MTLCompareFunction::{Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always}`.
- **`CullMode`** → `MTLCullMode::{None, Front, Back}`.
- **`Topology`:**
  - `MTLPrimitiveType::{Triangle, TriangleStrip, Line, LineStrip, Point}`;
  - pipeline `inputPrimitiveTopology`: `MTLPrimitiveTopologyClass::{Triangle, Triangle, Line, Line, Point}`.
- **`Load`** → `MTLLoadAction::{Load, Clear, DontCare}`; `store` → `MTLStoreAction::{Store, DontCare}`.
- **`IndexFormat`** → `MTLIndexType::{UInt16, UInt32}`.

- [ ] **Step 1: Copy the tree to the Mac and run the file on Metal; everything skips**

Commit any local work first. Then run:

```bash
git -c core.autocrlf=false archive HEAD | ssh roberta@192.168.173.5 "mkdir -p ~/compushady-cmdlist && tar -x -C ~/compushady-cmdlist && cd ~/compushady-cmdlist && find . -exec touch {} + && COMPUSHADY_TEST_BACKEND=metal cargo test -p compushady --test render_pass 2>&1 | grep -E '^test result|FAILED|panicked'"
```

Do the edits on Windows and re-archive each time, or edit on the Mac and copy the changed files back before committing on Windows. Either way, commits happen in the Windows worktree. Delete the `require_legacy` calls; expect failures.

- [ ] **Step 2: Pipeline state**

In `MetalRasterizer::new`:
- `colorAttachments[i]`: `setPixelFormat` from `state.rtv_formats[i]` (the existing DXGI→Metal map), `setBlendingEnabled(!b.is_disabled())`, the RGB/alpha factors and operations, `setWriteMask`.
- `setDepthAttachmentPixelFormat` from `state.dsv_format`.
- `setInputPrimitiveTopology` from the class map.

Store on the pipeline:
- `primitive: MTLPrimitiveType`, `cull: MTLCullMode` and `bias: DepthBias`;
- `depth_stencil: Retained<ProtocolObject<dyn MTLDepthStencilState>>` from the device cache, keyed by `(CompareOp, bool)`. With no depth format, the key is `(Always, false)`.

The cache is `Mutex<HashMap<(CompareOp, bool), Retained<…>>>` on the Metal device. `CompareOp` already derives `Hash` and `Eq`.

- [ ] **Step 3: Pass encoders and the new ops in `metal/command_list.rs`**

- **`BeginRender`:**
  - End any open compute or blit encoder (the step 1 encoder runs).
  - Build an `MTLRenderPassDescriptor`: per colour target `texture` (for a mip view, the parent texture with `setLevel(mip)`, or the view texture if step 1 made one), `loadAction`, `storeAction`, `clearColor`; the depth attachment with `clearDepth`.
  - `renderCommandEncoderWithDescriptor`.
  - Set the defaults: `setViewport(MTLViewport { originX: 0, originY: 0, width, height, znear: 0, zfar: 1 })`, `setScissorRect` to the whole target, `setBlendColorRed_green_blue_alpha(0, 0, 0, 0)`.
  - Keep the encoder as the current render encoder.
- **`EndRender`:** `endEncoding`.
- **`SetViewport`:** `MTLViewport` direct; Metal's origin is top-left like D3D12, so there is no flip.
- **`SetScissor`:** `MTLScissorRect`. **`SetBlendConstant`:** `setBlendColor…`.
- **`SetIndexBuffer`:** remember `(buffer, offset, type)` on the list; Metal has no bind call.
- **Draw arms in a pass:**
  - `setRenderPipelineState`, `setDepthStencilState`, `setCullMode`, today's `setFrontFacingWinding` and `setTriangleFillMode`;
  - `setDepthBias_slopeScale_clamp(bias.constant as f32, bias.slope, bias.clamp)`;
  - the existing resource binding;
  - `drawPrimitives` with `pipeline.primitive`.
- **`DrawIndexed`:** `drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(primitive, indices, type, buffer, offset + first_index as usize * size, instances, base_vertex as isize, first_instance as usize)`.
- **`DrawIndexedIndirect`:** for each of `draw_count` draws, `drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(primitive, type, buffer, offset, args, args_offset + i * stride)`. With a count buffer, return `Unsupported`, matching step 1's Metal `DrawIndirect` count behaviour (read it and mirror it).
- **Out-of-pass draws:** these are step 1's path. It creates its own encoder from the baked targets with load. Make sure it uses the pipeline's stored state (primitive, depth-stencil, cull, bias) too.

- [ ] **Step 4: Run the file and the full suite on Metal, then Vulkan through MoltenVK and wgpu on the Mac**

```bash
ssh roberta@192.168.173.5 "cd ~/compushady-cmdlist && for b in metal vulkan wgpu; do COMPUSHADY_TEST_BACKEND=\$b cargo test -p compushady 2>&1 | grep -E '^test result|FAILED|panicked'; done"
```

Expected: Metal and Vulkan all pass. wgpu still skips its pass tests until Task 7. If dual-source blending fails on Metal, print the MSL that SPIRV-Cross produces for `ps_dual` (temporarily, in `metal/rasterizer.rs`) and check it has `[[color(0), index(1)]]` before touching the blend code.

- [ ] **Step 5: Commit (in the Windows worktree)**

```bash
git commit -m "Metal render passes, raster state and indexed draws" -- crates/compushady/src/backend/metal
```

---

### Task 7: wgpu

**Files:**
- Modify: `crates/compushady/src/backend/wgpu/mod.rs`:
  - pipeline state (depth_stencil 1327, PrimitiveState 1334, cull 1338, render pipelines 1346 and 1635);
  - `create_rasterizer` (1500);
  - `capabilities()` (1449);
  - device features (request `DUAL_SOURCE_BLENDING` when the adapter has it);
  - remove `require_legacy`.
- Modify: `crates/compushady/src/backend/wgpu/command_list.rs` (the open `RenderPass<'static>` and the new ops)

**Interfaces:**
- Consumes: Task 1, Task 2, the tests.
- Produces: nothing new.

Mappings:
- **`BlendFactor`** → `wgpu::BlendFactor`:
  - `Zero`, `One`, `Src`, `OneMinusSrc`, `SrcAlpha`, `OneMinusSrcAlpha`, `Dst`, `OneMinusDst`, `DstAlpha`, `OneMinusDstAlpha`;
  - `SrcAlphaSaturated`, `Constant`, `OneMinusConstant`;
  - `Src1`, `OneMinusSrc1`, `Src1Alpha`, `OneMinusSrc1Alpha`.
- **`BlendOp`** → `wgpu::BlendOperation::{Add, Subtract, ReverseSubtract, Min, Max}`. WebGPU requires `One`/`One` factors with `Min` and `Max`; any other factors return `Error::Unsupported("Min/Max blending with factors other than One on wgpu")` at pipeline creation.
- **Blend state:** `None` when `is_disabled()`.
- **`ColorWrites(m)`** → `wgpu::ColorWrites::from_bits_truncate(m as u32)`. The bits are the same.
- **`CompareOp`** → `wgpu::CompareFunction::{Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always}`.
- **Depth bias** → `DepthBiasState { constant, slope_scale: slope, clamp }`.
- **`CullMode`** → `None`, `Some(Face::Front)`, `Some(Face::Back)`.
- **`Topology`** → `PrimitiveTopology::{TriangleList, TriangleStrip, LineList, LineStrip, PointList}`, with `strip_index_format: None`.
- **`Load`:** `Load` → `LoadOp::Load`; `Clear(c)` → `LoadOp::Clear(Color { r, g, b, a })` (or the depth value); `DontCare` → `LoadOp::Clear` of zeros (spec §5). `store` → `StoreOp::Store` or `StoreOp::Discard`.
- **`IndexFormat`** → `wgpu::IndexFormat::{Uint16, Uint32}`.

- [ ] **Step 1: Run the file on wgpu; everything skips. Delete `require_legacy` and see failures**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=wgpu CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass
rm -f R:/gpu-slot.lock
```

- [ ] **Step 2: Pipeline state (both render pipeline builders, 1346 and 1635)**

`ColorTargetState { format, blend, write_mask }` per target, from `state.rtv_formats` and `state.blend`. `DepthStencilState { format, depth_write_enabled: write, depth_compare, stencil: default, bias }` when `state.dsv_format` is set. `PrimitiveState { topology, front_face: <today's>, cull_mode, polygon_mode: <today's> }`. Request `Features::DUAL_SOURCE_BLENDING` at device creation when `adapter.features()` contains it; `capabilities()` reports it.

- [ ] **Step 3: The open render pass**

`WgpuCommandList` gains `pass: Option<wgpu::RenderPass<'static>>` and `index_format: Option<wgpu::IndexFormat>`.
- **`BeginRender`:**
  - Create a view per target with `TextureViewDescriptor { base_mip_level: mip, mip_level_count: Some(1), .. }`; for a whole texture, mip is 0.
  - `encoder.begin_render_pass(&RenderPassDescriptor { color_attachments, depth_stencil_attachment, .. }).forget_lifetime()`.
  - Set the defaults: `set_viewport(0, 0, w, h, 0, 1)`, `set_scissor_rect(0, 0, w, h)`, `set_blend_constant(Color::TRANSPARENT)`.
  - Views must outlive the pass: push them into the list's keep vector.
- **`EndRender`:** `self.pass = None` (dropping the pass ends it).
- **`SetViewport`/`SetScissor`/`SetBlendConstant`:** call the matching `RenderPass` methods. wgpu's viewport origin is top-left, so there is no flip.
- **`SetIndexBuffer`:** `pass.set_index_buffer(buffer.slice(offset..), format)`; remember the format.
- **Draw arms:** when `self.pass` is `Some`, draw into it, setting pipeline, bind group and push data the way the existing `pass()` helper (1367) does. Otherwise use the step 1 path.
- **`DrawIndexed`:** `draw_indexed(first_index..first_index + indices, base_vertex, first_instance..first_instance + instances)`.
- **`DrawIndexedIndirect`:** `draw_indexed_indirect(args, offset)`, or `multi_draw_indexed_indirect`/`…_count` with the same feature checks as step 1's `DrawIndirect`.

- [ ] **Step 4: Run the file and the full suite on wgpu (Windows), then Linux and the Mac**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=wgpu CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady
rm -f R:/gpu-slot.lock
```

Expected: all pass. `vs_point` writes `PointSize`, and naga's SPIR-V front end may refuse it. If so, `topology` on wgpu draws its points with `vs` (points are always one pixel in WebGPU): in the test, pick `St { vs: Some(if backend == BackendKind::Wgpu { "vs" } else { "vs_point" }), .. }` and say why in a comment.

- [ ] **Step 5: Commit**

```bash
git commit -m "wgpu render passes, raster state and indexed draws" -- crates/compushady/src/backend/wgpu crates/compushady/tests/render_pass.rs
```

---

### Task 8: One-shot indexed draws (core)

**Files:**
- Modify: `crates/compushady/src/rasterizer.rs` (`draw_indexed`, `draw_indexed_submit`, `draw_indexed_async`)
- Test: append to `crates/compushady/tests/render_pass.rs`

**Interfaces:**
- Consumes: Task 2 (`CommandList::begin_render`, `set_index_buffer`, `draw_indexed`, `end_render`), Task 1 (`Rasterizer::targets`, `depth_target`), step 1 (`Rasterizer::device`, `finish`, the `*_async` pattern of `draw_async`).
- Produces (spec §3.3):

```rust
impl Rasterizer {
    pub fn draw_indexed(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()>;
    pub fn draw_indexed_submit(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<Fence>;
    pub fn draw_indexed_async(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> GpuFuture;
}
```

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn one_shot_draw_indexed() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let t = target(&device);
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&t], srv: &[&v], push_size: 48, ..Default::default() }) {
            Err(Error::Unsupported(_)) => continue,
            other => other.unwrap(),
        };
        let ib = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        r.clear(BLACK).unwrap();
        r.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 3, 0, 0, &solid(RED)).unwrap();
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: one-shot indexed draw");
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 0, 0], "{backend:?}: loaded, not cleared");
        r.draw_indexed_submit(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &solid(GREEN)).unwrap().wait().unwrap();
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: draw_indexed_submit");
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: earlier draw kept");
        // A formats-only pipeline has nothing to draw into outside a pass.
        let f = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], srv: &[&v], push_size: 48, ..Default::default() }).unwrap();
        assert!(matches!(f.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}");
    }
}
```

- [ ] **Step 2: Run it** (with the GPU lock, `--test render_pass one_shot`). Expected: compile error (`draw_indexed` not found on `Rasterizer`).

- [ ] **Step 3: Implement**

```rust
    /// One indexed draw into the baked targets, keeping their contents (a one-operation
    /// [`CommandList`](crate::CommandList): a render pass that loads and stores).
    pub fn draw_indexed(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()> {
        finish(self.draw_indexed_submit(index_buffer, index_offset, format, indices, instances, first_index, base_vertex, first_instance, push)?)
    }

    pub fn draw_indexed_submit(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<Fence> {
        if self.targets.is_empty() && self.depth_target.is_none() {
            return Err(Error::Value("this Rasterizer has target formats only: draw it inside a CommandList render pass".into()));
        }
        let color: Vec<ColorTarget<'_>> = self.targets.iter().map(|t| ColorTarget { view: t, load: Load::Load, store: true }).collect();
        let depth = self.depth_target.as_ref().map(|t| DepthTarget { view: t, load: Load::Load, store: true });
        let mut list = self.device.create_command_list()?;
        list.begin_render(&RenderPassDesc { color: &color, depth })?;
        list.set_index_buffer(index_buffer, index_offset, format)?;
        list.draw_indexed(self, indices, instances, first_index, base_vertex, first_instance, push)?;
        list.end_render()?;
        self.device.submit(list)
    }
```

`draw_indexed_async` follows exactly the shape of the existing `draw_async` (`rasterizer.rs:408`), calling `draw_indexed_submit`. Add `Buffer`, `IndexFormat`, `ColorTarget`, `DepthTarget`, `Load` and `RenderPassDesc` to the imports.

- [ ] **Step 4: Run the file and the full suite on every Windows backend (the Task 1 Step 8 loop)**. Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git commit -m "Add one-shot indexed draws" -- crates/compushady/src/rasterizer.rs crates/compushady/tests/render_pass.rs
```

---

### Task 9: C API and Python

The Python package calls the C API through ctypes, so the Python tests are the C API's tests.

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`
- Modify: `python/compushady/_native.py` (signatures), `python/compushady/__init__.py` (classes, constants, methods)
- Create: `test/test_render_pass.py`

**Interfaces:**
- Consumes: the Rust API of Tasks 1, 2 and 8; the step 1 C list functions (`compushady_command_list_*`, their handle type and error convention).
- Produces (C):

```rust
#[repr(C)] pub struct CompushadyBlendComponent { pub src: u32, pub dst: u32, pub op: u32 }    // BlendFactor and BlendOp in spec order, from 0
#[repr(C)] pub struct CompushadyBlendState { pub color: CompushadyBlendComponent, pub alpha: CompushadyBlendComponent, pub write_mask: u32 }
/// A zeroed descriptor reproduces compushady_device_create_rasterizer with no targets.
#[repr(C)] pub struct CompushadyRasterizerDesc {
    // The fields after `ps_entry_point` of compushady_device_create_rasterizer, in order and with the same types
    // (rtv, rtv_count, dsv, cbv…, srv…, uav…, samplers…, push_size, bindless, wireframe, ccw, heap, …), then:
    pub rtv_formats: *const u32, pub rtv_formats_count: u32,
    pub dsv_format: u32,                       // 0 = none
    pub blend: *const CompushadyBlendState, pub blend_count: u32,
    pub depth_compare: u32,                    // 0 = default (Less), 1 Never, 2 Less, 3 Equal, 4 LessEqual, 5 Greater, 6 NotEqual, 7 GreaterEqual, 8 Always
    pub depth_write_disable: u32,              // 0 = write
    pub depth_bias_constant: i32, pub depth_bias_slope: f32, pub depth_bias_clamp: f32,
    pub cull: u32,                             // 0 = default (Back), 1 None, 2 Front, 3 Back
    pub topology: u32,                         // 0 TriangleList, 1 TriangleStrip, 2 LineList, 3 LineStrip, 4 PointList
}
#[repr(C)] pub struct CompushadyColorTarget { pub view: *const CompushadyResource, pub load: u32 /* 0 Load, 1 Clear, 2 DontCare */, pub clear: [f32; 4], pub store: u32 }
#[repr(C)] pub struct CompushadyDepthTarget { pub view: *const CompushadyResource, pub load: u32, pub clear: f32, pub store: u32 }
#[repr(C)] pub struct CompushadyRenderPassDesc { pub color: *const CompushadyColorTarget, pub color_count: u32, pub depth: *const CompushadyDepthTarget /* NULL = none */ }

compushady_device_create_rasterizer2(device, vs_code, vs_len, vs_binary_type, vs_entry_point, ps_code, ps_len, ps_binary_type, ps_entry_point, desc: *const CompushadyRasterizerDesc) -> *mut CompushadyRasterizer
compushady_command_list_begin_render(list, desc: *const CompushadyRenderPassDesc) -> <step 1 error type>
compushady_command_list_end_render(list)
compushady_command_list_set_viewport(list, x: f32, y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32)
compushady_command_list_set_scissor(list, x: u32, y: u32, width: u32, height: u32)
compushady_command_list_set_blend_constant(list, color: *const f32 /* 4 */)
compushady_command_list_set_index_buffer(list, buffer: *const CompushadyResource, offset: u64, format: u32 /* 0 U16, 1 U32 */)
compushady_command_list_draw_indexed(list, rasterizer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: *const u8, push_len: usize)
compushady_command_list_draw_indexed_indirect(list, rasterizer, args: *const CompushadyResource, offset: u64, draw_count: u32, stride: u32, count: *const CompushadyResource /* nullable */, count_offset: u64, push: *const u8, push_len: usize)
compushady_rasterizer_draw_indexed(rasterizer, index_buffer: *const CompushadyResource, offset: u64, format: u32, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: *const u8, push_len: usize)
```

Use the real handle type names of the step 1 C API: `CompushadyResource`, `CompushadyRasterizer` and the list handle are whatever Task 2 of step 1 renamed `CsResource` and friends to. Return values and error reporting follow the existing `compushady_command_list_draw`.

- Produces (Python), constants equal to the C numbering:

```python
BLEND_ZERO, BLEND_ONE, BLEND_SRC, BLEND_ONE_MINUS_SRC, BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA, BLEND_DST, BLEND_ONE_MINUS_DST,
BLEND_DST_ALPHA, BLEND_ONE_MINUS_DST_ALPHA, BLEND_SRC_ALPHA_SATURATED, BLEND_CONSTANT, BLEND_ONE_MINUS_CONSTANT,
BLEND_SRC1, BLEND_ONE_MINUS_SRC1, BLEND_SRC1_ALPHA, BLEND_ONE_MINUS_SRC1_ALPHA = range(17)
BLEND_OP_ADD, BLEND_OP_SUBTRACT, BLEND_OP_REVERSE_SUBTRACT, BLEND_OP_MIN, BLEND_OP_MAX = range(5)
COLOR_WRITE_R, COLOR_WRITE_G, COLOR_WRITE_B, COLOR_WRITE_A, COLOR_WRITE_ALL = 1, 2, 4, 8, 15
COMPARE_NEVER, COMPARE_LESS, COMPARE_EQUAL, COMPARE_LESS_EQUAL, COMPARE_GREATER, COMPARE_NOT_EQUAL, COMPARE_GREATER_EQUAL, COMPARE_ALWAYS = range(1, 9)
CULL_NONE, CULL_FRONT, CULL_BACK = 1, 2, 3
TOPOLOGY_TRIANGLE_LIST, TOPOLOGY_TRIANGLE_STRIP, TOPOLOGY_LINE_LIST, TOPOLOGY_LINE_STRIP, TOPOLOGY_POINT_LIST = range(5)
LOAD, DONT_CARE = "load", "dont_care"      # or a clear value: a 4-tuple (colour) / a float (depth)
INDEX_U16, INDEX_U32 = 0, 1
DRAW_INDEXED_INDIRECT_ARGS_SIZE = 20

class BlendComponent:  def __init__(self, src=BLEND_ONE, dst=BLEND_ZERO, op=BLEND_OP_ADD)
class BlendState:      def __init__(self, color=None, alpha=None, write_mask=COLOR_WRITE_ALL)   # None = BlendComponent()
class DepthBias:       def __init__(self, constant=0, slope=0.0, clamp=0.0)
class DepthState:      def __init__(self, compare=COMPARE_LESS, write=True, bias=None)

Rasterizer(..., rtv_formats=None, dsv_format=None, blend=None, depth=None, cull=CULL_BACK, topology=TOPOLOGY_TRIANGLE_LIST)
Rasterizer.draw_indexed(self, index_buffer, indices, instances=1, first_index=0, base_vertex=0, first_instance=0, push=b"", offset=0, format=INDEX_U32)
CommandList.begin_render(self, color=[], depth=None)    # color: [(texture, load, store=True)], depth: (texture, load, store=True)
CommandList.end_render(self)
CommandList.set_viewport(self, x, y, width, height, min_depth=0.0, max_depth=1.0)
CommandList.set_scissor(self, x, y, width, height)
CommandList.set_blend_constant(self, color)
CommandList.set_index_buffer(self, buffer, offset=0, format=INDEX_U32)
CommandList.draw_indexed(self, rasterizer, indices, instances=1, first_index=0, base_vertex=0, first_instance=0, push=b"")
CommandList.draw_indexed_indirect(self, rasterizer, args, offset=0, draw_count=1, stride=20, count=None, count_offset=0, push=b"")
```

Errors map to Python exceptions as the existing methods do: `Error::Value` becomes `ValueError`, `Error::Unsupported` becomes `NotImplementedError`.

- [ ] **Step 1: Write `test/test_render_pass.py`**

```python
import struct
import unittest

import compushady
from compushady import (
    HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, Rasterizer, Texture2D,
    BlendComponent, BlendState, DepthState, DepthBias,
    BLEND_ONE, BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA, BLEND_CONSTANT, BLEND_ZERO, BLEND_OP_ADD, BLEND_OP_MAX,
    COMPARE_GREATER_EQUAL, CULL_NONE, CULL_FRONT, TOPOLOGY_LINE_LIST, LOAD, DONT_CARE, INDEX_U16, INDEX_U32,
)
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM, R32_FLOAT
from compushady.shaders import hlsl

SHADER = """
struct Push { float4 color; float4 color1; float dx; float dz; float2 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<float4> verts : register(t0);

float4 vs(uint id : SV_VertexID, uint inst : SV_InstanceID) : SV_Position
{
    float4 v = verts[id];
    return float4(v.x + inst * push.dx, v.y, v.z + push.dz, 1);
}

float4 ps() : SV_Target0
{
    return push.color;
}
"""

L = [(-1, -1, 0, 1), (-1, 1, 0, 1), (-0.1, 0, 0, 1)]
L_CCW = list(reversed(L))
R = [(0.1, 0, 0, 1), (1, 1, 0, 1), (1, -1, 0, 1)]
FULL = [(-1, -1, 0, 1), (-1, 3, 0, 1), (3, -1, 0, 1)]
RIGHT = 1.1
RED, GREEN, BLUE, BLACK = (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (0, 0, 0, 0)


def push(color, color1=BLACK, dx=0.0, dz=0.0):
    return struct.pack("12f", *color, *color1, dx, dz, 0, 0)


def gpu(data, stride):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def verts(v):
    return gpu(b"".join(struct.pack("4f", *p) for p in v), 16)


def u32s(values):
    return gpu(struct.pack(f"{len(values)}I", *values), 4)


def pixel(target, x, y):
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    data = readback.readback2d(target.row_pitch, target.width, target.height, 4)
    offset = (y * target.width + x) * 4
    return tuple(data[offset : offset + 4])


def close(a, b):
    return all(abs(x - y) <= 1 for x, y in zip(a, b))


class RenderPassTests(unittest.TestCase):
    def raster(self, v, **kwargs):
        kwargs.setdefault("rtv_formats", [R8G8B8A8_UNORM])
        try:
            return Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), srv=[v], push_size=48, **kwargs)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def setUp(self):
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_several_draws_in_one_pass(self):
        r = self.raster(verts(L))
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        cl.draw(r, 3, push=push(RED))
        cl.draw(r, 3, instances=2, push=push(BLUE, dx=RIGHT))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (0, 0, 255, 255))
        self.assertEqual(pixel(t, 13, 8), (0, 0, 255, 255))
        self.assertEqual(pixel(t, 8, 1), (0, 0, 0, 0))

    def test_load_and_clear(self):
        r = self.raster(verts(L))
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        cl.draw(r, 3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(t, LOAD)])
        cl.draw(r, 3, push=push(GREEN, dx=RIGHT))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (255, 0, 0, 255))
        self.assertEqual(pixel(t, 13, 8), (0, 255, 0, 255))
        cl = CommandList()
        cl.begin_render(color=[(t, DONT_CARE, False)])
        cl.end_render()
        cl.submit().wait()

    def test_blending(self):
        v = verts(FULL)
        add = BlendComponent(BLEND_ONE, BLEND_ONE, BLEND_OP_ADD)
        cases = [
            (BlendState(add, add), (0.4, 0.2, 0.2, 0.0), (0.2, 0.4, 0.6, 1.0), None, (153, 153, 204, 255)),
            (BlendState(BlendComponent(BLEND_ONE, BLEND_ONE, BLEND_OP_MAX), BlendComponent(BLEND_ONE, BLEND_ONE, BLEND_OP_MAX)), (0.4, 0.2, 0.2, 0.0), (0.2, 0.4, 0.6, 1.0), None, (102, 102, 153, 255)),
            (BlendState(BlendComponent(BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA)), (1, 0, 0, 0.25), BLUE, None, (64, 0, 191, 64)),
            (BlendState(BlendComponent(BLEND_CONSTANT, BLEND_ZERO)), (1, 1, 1, 1), BLACK, (0.2, 0.4, 0.6, 1.0), (51, 102, 153, 255)),
        ]
        for blend, src, dst, constant, expected in cases:
            r = self.raster(v, blend=[blend])
            t = Texture2D(16, 16, R8G8B8A8_UNORM)
            cl = CommandList()
            cl.begin_render(color=[(t, dst)])
            if constant:
                cl.set_blend_constant(constant)
            cl.draw(r, 3, push=push(src))
            cl.end_render()
            cl.submit().wait()
            got = pixel(t, 8, 8)
            self.assertTrue(close(got, expected), f"{got} != {expected}")

    def test_reverse_z(self):
        r = self.raster(verts(L), dsv_format=D32_FLOAT, depth=DepthState(COMPARE_GREATER_EQUAL))
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        d = Texture2D(16, 16, D32_FLOAT)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)], depth=(d, 0.0))
        cl.draw(r, 3, push=push(RED, dz=0.3))
        cl.draw(r, 3, push=push(GREEN, dz=0.2))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (255, 0, 0, 255))

    def test_depth_bias(self):
        v = verts(L)
        less = self.raster(v, dsv_format=D32_FLOAT)
        biased = self.raster(v, dsv_format=D32_FLOAT, depth=DepthState(bias=DepthBias(constant=-1000)))
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        d = Texture2D(16, 16, D32_FLOAT)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)], depth=(d, 1.0))
        cl.draw(less, 3, push=push(RED, dz=0.5))
        cl.draw(biased, 3, push=push(GREEN, dz=0.5))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (0, 255, 0, 255))

    def test_cull(self):
        cw, ccw = verts(L), verts(L_CCW)
        for mode, cw_drawn, ccw_drawn in [(CULL_NONE, True, True), (CULL_FRONT, False, True)]:
            a = self.raster(cw, cull=mode)
            b = self.raster(ccw, cull=mode)
            t = Texture2D(16, 16, R8G8B8A8_UNORM)
            cl = CommandList()
            cl.begin_render(color=[(t, BLACK)])
            cl.draw(a, 3, push=push(RED))
            cl.draw(b, 3, push=push(RED, dx=RIGHT))
            cl.end_render()
            cl.submit().wait()
            on = lambda drawn: (255, 0, 0, 255) if drawn else (0, 0, 0, 0)
            self.assertEqual(pixel(t, 2, 8), on(cw_drawn))
            self.assertEqual(pixel(t, 13, 8), on(ccw_drawn))

    def test_line_list(self):
        row = 1 - 8.5 / 8
        r = self.raster(verts([(-1, row, 0, 1), (1, row, 0, 1)]), topology=TOPOLOGY_LINE_LIST, cull=CULL_NONE)
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        cl.draw(r, 2, push=push(RED))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 5, 8), (255, 0, 0, 255))
        self.assertEqual(pixel(t, 5, 4), (0, 0, 0, 0))

    def test_viewport_and_scissor(self):
        r = self.raster(verts(FULL))
        a = Texture2D(16, 16, R8G8B8A8_UNORM)
        b = Texture2D(16, 16, R8G8B8A8_UNORM)
        cl = CommandList()
        cl.begin_render(color=[(a, BLACK)])
        cl.set_viewport(8, 0, 8, 8)
        cl.draw(r, 3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(b, BLACK)])
        cl.set_scissor(0, 8, 8, 8)
        cl.draw(r, 3, push=push(GREEN))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(a, 12, 4), (255, 0, 0, 255))
        self.assertEqual(pixel(a, 4, 4), (0, 0, 0, 0))
        self.assertEqual(pixel(b, 4, 12), (0, 255, 0, 255))
        self.assertEqual(pixel(b, 12, 12), (0, 0, 0, 0))

    def test_indexed(self):
        r = self.raster(verts(L + R))
        ib32 = u32s([0, 1, 2, 3, 4, 5])
        ib16 = gpu(struct.pack("4H", 3, 4, 5, 0), 2)
        args = u32s([0] * 5)
        fill = Compute(hlsl.compile("RWStructuredBuffer<uint> a : register(u0); [numthreads(1,1,1)] void main() { a[0] = 3; a[1] = 1; a[2] = 3; a[3] = 0; a[4] = 0; }"), uav=[args])
        targets = [Texture2D(16, 16, R8G8B8A8_UNORM) for _ in range(3)]
        cl = CommandList()
        cl.dispatch(fill, 1, 1, 1)
        cl.begin_render(color=[(targets[0], BLACK)])
        cl.set_index_buffer(ib32)
        cl.draw_indexed(r, 3, first_index=3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(targets[1], BLACK)])
        cl.set_index_buffer(ib16, format=INDEX_U16)
        cl.draw_indexed(r, 3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(targets[2], BLACK)])
        cl.set_index_buffer(ib32)
        cl.draw_indexed_indirect(r, args, push=push(RED))
        cl.end_render()
        cl.submit().wait()
        for t in targets:
            self.assertEqual(pixel(t, 2, 8), (0, 0, 0, 0))
            self.assertEqual(pixel(t, 13, 8), (255, 0, 0, 255))

    def test_one_shot_draw_indexed(self):
        v = verts(L + R)
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        try:
            r = Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv=[t], srv=[v], push_size=48)
        except NotImplementedError as e:
            self.skipTest(str(e))
        r.clear(BLACK)
        r.draw_indexed(u32s([0, 1, 2, 3, 4, 5]), 3, first_index=3, push=push(RED))
        self.assertEqual(pixel(t, 13, 8), (255, 0, 0, 255))

    def test_errors(self):
        r = self.raster(verts(L))
        t = Texture2D(16, 16, R8G8B8A8_UNORM)
        f = Texture2D(16, 16, R32_FLOAT)
        cl = CommandList()
        cl.begin_render(color=[(f, LOAD)])
        with self.assertRaises(ValueError):
            cl.draw(r, 3, push=push(RED))
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        with self.assertRaises(ValueError):
            cl.draw_indexed(r, 3, push=push(RED))
        with self.assertRaises(ValueError):
            cl.submit()
        with self.assertRaises(ValueError):
            CommandList().set_scissor(0, 0, 1, 1)
        with self.assertRaises(ValueError):
            Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv_formats=[R8G8B8A8_UNORM], blend=[BlendState(), BlendState()])


if __name__ == "__main__":
    unittest.main()
```

Check the exact names first: `Compute(...)`, `hlsl.compile(source)` with its default entry point and profile, `Buffer(size, heap, stride=)`, `upload` and `readback2d`. Compare with `test/test_compute.py` and `test/test_command_list.py` (step 1) and match them.

- [ ] **Step 2: Run it** (from `test/`, with the GPU lock and `COMPUSHADY_BACKEND=vulkan`, after building the C library as `run_tests.bat` does). Expected: `ImportError` for the new names.

- [ ] **Step 3: Implement the C functions**

Each function converts its arguments to the Rust types and calls the Rust method:
- C enums → Rust: a `match` per enum, with out-of-range values → `Error::Value`;
- `load` and `clear` → `Load::{Load, Clear(c), DontCare}`;
- `store != 0` → `true`.

`compushady_device_create_rasterizer2` builds a `RasterizerDesc` from the struct:
- `dsv_format == 0` → `None`; otherwise `Some(Format(dsv_format))`;
- `depth_compare == 0` → `Less`;
- `cull == 0` → `Back`.

Pass the resource lists exactly as `compushady_device_create_rasterizer` does; share its conversion code by extracting a helper.

- [ ] **Step 4: Implement the Python side**

- `_native.py`: ctypes `Structure`s mirroring the four C structs, and `_sig` declarations for the ten functions.
- `__init__.py`:
  - the constants and the four helper classes;
  - `Rasterizer.__init__` always calls `compushady_device_create_rasterizer2`, filling the struct from the keyword arguments;
  - `None` → 0 / empty; `DepthState.compare` is passed as is, since the Python constants already use the C numbering;
  - `write=False` → `depth_write_disable = 1`.
- `CommandList.begin_render` turns each `(texture, load[, store])`:
  - `LOAD` → 0;
  - `DONT_CARE` → 2;
  - a tuple or list of 4 numbers → 1 with `clear`;
  - a number → 1 with the depth `clear`;
  - anything else → `ValueError`.
- Keep references to the targets on the list until `submit`, as the step 1 methods do.

- [ ] **Step 5: Run the Python suite on every Windows backend**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
cd test && for b in d3d12 vulkan wgpu; do COMPUSHADY_BACKEND=$b python -m unittest test_render_pass test_rasterizer 2>&1 | tail -3; done; cd ..
rm -f R:/gpu-slot.lock
```

Expected: `OK` on each, with skips only where a backend refuses something. Then run the whole Python suite once per backend (`run_tests.bat`). Expected: unchanged.

- [ ] **Step 6: Commit**

```bash
git add -- test/test_render_pass.py
git commit -m "Render passes and raster state in the C API and Python" -- crates/compushady-capi/src/lib.rs python/compushady/_native.py python/compushady/__init__.py test/test_render_pass.py
```

---

### Task 10: JS (wasm)

**Files:**
- Modify: `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`
- Test: `js/test/` (add a render-pass test beside step 1's command-list test, in the same style)

**Interfaces:**
- Consumes: the Rust API; step 1's `createCommandList` wrapper.
- Produces (camelCase, the spec §6 shape):

```ts
type BlendFactor = "zero" | "one" | "src" | "one-minus-src" | "src-alpha" | "one-minus-src-alpha" | "dst" | "one-minus-dst" | "dst-alpha" | "one-minus-dst-alpha" | "src-alpha-saturated" | "constant" | "one-minus-constant" | "src1" | "one-minus-src1" | "src1-alpha" | "one-minus-src1-alpha";
type BlendOp = "add" | "subtract" | "reverse-subtract" | "min" | "max";
interface BlendComponent { src?: BlendFactor; dst?: BlendFactor; op?: BlendOp }             // defaults one / zero / add
interface BlendState { color?: BlendComponent; alpha?: BlendComponent; writeMask?: number } // writeMask default 15
type CompareOp = "never" | "less" | "equal" | "less-equal" | "greater" | "not-equal" | "greater-equal" | "always";
interface DepthState { compare?: CompareOp; write?: boolean; bias?: { constant?: number; slope?: number; clamp?: number } }
// createRasterizer options gain: rtvFormats?: number[]; dsvFormat?: number; blend?: BlendState[]; depth?: DepthState;
//   cull?: "none" | "front" | "back"; topology?: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list"
type Load<T> = "load" | "dont-care" | T;   // T = [r, g, b, a] or a depth number: a clear
interface CommandList {
  beginRender(desc: { color: { view: Texture; load: Load<number[]>; store?: boolean }[]; depth?: { view: Texture; load: Load<number>; store?: boolean } }): void;
  endRender(): void;
  setViewport(x: number, y: number, width: number, height: number, minDepth?: number, maxDepth?: number): void;
  setScissor(x: number, y: number, width: number, height: number): void;
  setBlendConstant(color: number[]): void;
  setIndexBuffer(buffer: Buffer, offset?: number, format?: "u16" | "u32"): void;
  drawIndexed(rasterizer: Rasterizer, indices: number, instances?: number, firstIndex?: number, baseVertex?: number, firstInstance?: number, push?: Uint8Array): void;
  drawIndexedIndirect(rasterizer: Rasterizer, args: Buffer, offset?: number, drawCount?: number, stride?: number, push?: Uint8Array): void;
}
// Rasterizer gains drawIndexed(indexBuffer, indices, { instances, firstIndex, baseVertex, firstInstance, push, offset, format })
```

- [ ] **Step 1: Write the JS test**

Port `test_several_draws_in_one_pass`, `test_reverse_z`, `test_viewport_and_scissor` and `test_indexed` from Task 9 into the step 1 JS test harness (`js/test/`). Use the same geometry and expected pixels, and the camelCase API above. Read the step 1 command-list JS test first and copy its device setup, shader compile (WGSL or precompiled SPIR-V, whatever it uses) and readback helpers.

- [ ] **Step 2: Run it** with the harness command in `js/README.md`, and watch it fail on `beginRender`.

- [ ] **Step 3: Implement**

- `lib.rs`: `#[wasm_bindgen]` methods converting the JS objects through `serde-wasm-bindgen` or `js_sys::Reflect`, whichever step 1 used.
- `compushady.js`: thin wrappers that apply the defaults.
- `compushady.d.ts`: the types above.

- [ ] **Step 4: Build the wasm package and run the JS tests** (the commands in `js/README.md`). Expected: pass.

- [ ] **Step 5: Commit**

```bash
git commit -m "Render passes and raster state in JS" -- crates/compushady-wasm/src/lib.rs js/compushady.js js/compushady.d.ts js/test
```

---

### Task 11: Validation gate, docs, final cross-platform run

**Files:**
- Modify: `crates/compushady/src/backend/vulkan/mod.rs` and `crates/compushady/src/backend/d3d12/mod.rs`: with `COMPUSHADY_SYNC_VALIDATION=1` and a debug device, enable Vulkan synchronization validation and D3D12 GPU-based validation.
- Modify: `crates/compushady/tests/render_pass.rs` (the validation test)
- Modify: the `rasterizer.rs` module doc, `README.md` (the Rasterizer section) and `CHANGELOG.md` if the repository has one (`ls`)

**Interfaces:**
- Consumes: everything above.
- Produces: nothing for other tasks.

- [ ] **Step 1: Write the validation test (spec §7.12)**

Append to `render_pass.rs`:

```rust
/// Spec §7.12: with COMPUSHADY_SYNC_VALIDATION=1, a debug device runs a pass-heavy list and
/// reports nothing (Vulkan synchronization validation, D3D12 GPU-based validation).
#[test]
fn validation_is_clean() {
    if !shaders::dxc::available() || std::env::var("COMPUSHADY_SYNC_VALIDATION").as_deref() != Ok("1") {
        return;
    }
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    for kind in [BackendKind::Vulkan, BackendKind::D3D12].into_iter().filter(|k| only.is_none_or(|o| o == *k)) {
        let Ok(found) = Device::discover_with(kind, BackendOptions { debug: true }) else { continue };
        let Some(device) = found.into_iter().next() else { continue };
        let v = verts(&device, &[L, R].concat());
        let Some(r) = raster(&device, &v, St { depth: Some(D32), ..Default::default() }) else { continue };
        let (t, d) = (target(&device), depth(&device));
        let ib = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        let mut list = device.create_command_list().unwrap();
        for i in 0..3 {
            list.begin_render(&RenderPassDesc { color: &[color(&t, if i == 0 { Load::Clear(BLACK) } else { Load::Load })], depth: Some(DepthTarget { view: &d, load: Load::Clear(1.0), store: true }) }).unwrap();
            list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
            list.draw_indexed(&r, 6, 1, 0, 0, 0, &push(RED, BLACK, 0.0, 0.1 * i as f32)).unwrap();
            list.end_render().unwrap();
        }
        submit(&device, list);
        let _ = pixel(&device, &t, 2, 8);
        let messages: Vec<String> = device.debug_messages().into_iter().filter(|m| !m.to_lowercase().contains("info")).collect();
        assert!(messages.is_empty(), "{kind:?} validation messages:\n{}", messages.join("\n"));
    }
}
```

- [ ] **Step 2: Turn synchronization and GPU-based validation on behind the variable**

- **Vulkan** (`create_instance`): when `debug` is set and `COMPUSHADY_SYNC_VALIDATION=1`, chain `vk::ValidationFeaturesEXT::default().enabled_validation_features(&[vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION])` into the instance create info. This needs `VK_EXT_validation_features`, or the layer settings the installed layer prefers. Check what the layer accepts with `vulkaninfo`.
- **D3D12** (`discover`): after `EnableDebugLayer`, cast the debug interface to `ID3D12Debug1` and call `SetEnableGPUBasedValidation(true)`.
- Document the variable next to `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING` in the README's environment section.

- [ ] **Step 3: Run it on Windows (Vulkan, D3D12) and Linux (Vulkan)**

```bash
set -o noclobber; echo "compushady render passes" > R:/gpu-slot.lock
for b in vulkan d3d12; do COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_TEST_BACKEND=$b CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass validation 2>&1 | grep -E "^test result|FAILED|panicked|messages"; done
COMPUSHADY_SYNC_VALIDATION=1 COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1 COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test render_pass validation 2>&1 | grep -E "^test result|FAILED|panicked|messages"
rm -f R:/gpu-slot.lock
```

Expected: 1 passed each time. If there are messages, fix the backend; never add a message filter for a real hazard. Only performance hints may be filtered, as `mesh.rs` does, each with a comment.

- [ ] **Step 4: Docs**

- The `rasterizer.rs` module doc covers: target formats versus baked targets, raster state defaults, the `SV_VertexID` and base-vertex note (Task 3 Step 1), and drawing inside passes.
- `command_list.rs` doc: the pass rules (spec §3.2 rules 1–6) and the barrier rule (§4) in the crate's doc style.
- README: a short render-pass example in Rust and in Python, and the two environment variables.
- CHANGELOG (if present): one entry, including the compatibility note of spec §8. A full struct literal of `RasterizerDesc` without `..Default::default()` no longer compiles.

- [ ] **Step 5: Final gate on every platform and backend**

- **Windows:**
  - Rust: the Task 1 Step 8 loop;
  - Rust again on Vulkan with `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1`;
  - Python: `run_tests.bat` once per backend;
  - JS: the `js/README.md` commands.
- **Linux:** after a fresh `git archive` and touch, Rust on Vulkan and wgpu, and Vulkan with the fallback variable. Then Python on Vulkan.
- **Mac:** after a fresh `git archive` and touch, Rust on Metal, Vulkan and wgpu, then `run_tests_mac.sh`.

Expected: every suite passes, and the existing suites' counts equal Task 1's baseline plus the new tests. Write the counts per platform and backend into the commit message body of Step 6.

- [ ] **Step 6: Commit**

```bash
git commit -m "Validate render passes and document them" -- crates/compushady/src/backend/vulkan/mod.rs crates/compushady/src/backend/d3d12/mod.rs crates/compushady/src/rasterizer.rs crates/compushady/src/command_list.rs crates/compushady/tests/render_pass.rs README.md
```

Add `CHANGELOG.md` to the paths if it was changed.
