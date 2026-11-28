# Render passes, raster state and index buffers

Status: approved by the user 2026-11-28. Step 2 of the work that lets a full renderer (Sandtable) run on compushady. Builds on step 1, command lists (`2026-11-28-command-lists-design.md`).

## 1. Problem

A `Rasterizer` bakes its render targets in when it is created, every draw is its own render pass, and its state is fixed:
- depth `LESS` with write (when there is a depth target);
- back-face culling;
- no blending;
- triangle lists;
- a viewport covering the whole target;
- no index buffers.

A renderer needs:
- many draws into one set of targets;
- the same pipeline drawing into different targets;
- reverse-Z and `EQUAL` depth tests;
- depth bias for shadows;
- blending, including constant and dual-source;
- viewports and scissors;
- indexed draws.

Sandtable's wgpu code uses all of these. Counts from its source:
- depth compare: `GreaterEqual` ×5, `Equal`, `Less`, `LessEqual`, `Always` ×3;
- `set_viewport` and `set_scissor_rect` ×16 each;
- `LoadOp::Load` ×10;
- `draw_indexed` ×3;
- one `TriangleStrip` and one `LineList`;
- a constant blend.

## 2. Goal

- Pipelines declare the formats of their targets and their raster state.
- Command lists open render passes that supply the targets, and record several draws in each.
- Index buffers come in through `set_index_buffer` and `draw_indexed`.
- No vertex buffers. Vertex attributes stay pulled from SRVs by `SV_VertexID`/`SV_InstanceID`, as today; index buffers alone keep the GPU's post-transform cache.

Out of scope: per-slice texture views, so a pass cannot yet target one layer of an array (step 3). Also out: MSAA, stencil operations, and multiview.

## 3. API

### 3.1 Pipeline state

New fields on `RasterizerDesc`. Every default reproduces today's behaviour, so existing pipelines render identically.

```rust
pub struct RasterizerDesc<'a> {
    // ... existing fields; rtv/dsv stay and remain the targets of draws recorded outside a pass ...
    /// Formats of the colour targets; empty = the formats of `rtv`.
    pub rtv_formats: &'a [Format],
    /// Format of the depth target; `None` = the format of `dsv` (or no depth).
    pub dsv_format: Option<Format>,
    /// Per colour target; empty = no blending, all channels written (today).
    pub blend: &'a [BlendState],
    /// Default: `LESS`, write on when there is a depth target, no bias (today).
    pub depth: DepthState,
    /// Default: `Back` (today).
    pub cull: CullMode,
    /// Default: `TriangleList` (today).
    pub topology: Topology,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct BlendState { pub color: BlendComponent, pub alpha: BlendComponent, pub write_mask: ColorWrites }

/// The default is `src * One + dst * Zero` (no blending).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendComponent { pub src: BlendFactor, pub dst: BlendFactor, pub op: BlendOp }

pub enum BlendFactor {
    Zero, One, Src, OneMinusSrc, SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha, OneMinusDstAlpha,
    SrcAlphaSaturated, Constant, OneMinusConstant,
    /// Dual-source blending: the pixel shader's second output for target 0 (`SV_Target1` with `[[vk::index(1)]]`).
    Src1, OneMinusSrc1, Src1Alpha, OneMinusSrc1Alpha,
}
pub enum BlendOp { Add, Subtract, ReverseSubtract, Min, Max }
pub struct ColorWrites(pub u8);   // R = 1, G = 2, B = 4, A = 8, ALL = 15 (the default)

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthState {
    pub compare: CompareOp,
    /// Write depth (ignored without a depth target).
    pub write: bool,
    pub bias: DepthBias,
}
pub enum CompareOp { Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always }
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DepthBias { pub constant: i32, pub slope: f32, pub clamp: f32 }

pub enum CullMode { None, Front, Back }
pub enum Topology { TriangleList, TriangleStrip, LineList, LineStrip, PointList }
```

Validation when the pipeline is created:
- `blend` is empty or has exactly one entry per colour target.
- `Src1*` factors need exactly one colour target, and `Capabilities::dual_source_blending`.
- `rtv_formats` and `dsv_format` must agree with `rtv`/`dsv` when both are given.
- A pipeline with no `rtv`, no `rtv_formats`, no `dsv` and no `dsv_format` is an error, as today.

New `Capabilities` field: `dual_source_blending: bool`.

### 3.2 Render passes in command lists

```rust
pub struct RenderPassDesc<'a> {
    pub color: &'a [ColorTarget<'a>],          // up to 8
    pub depth: Option<DepthTarget<'a>>,
}
pub struct ColorTarget<'a> { pub view: &'a Texture, pub load: Load<[f32; 4]>, pub store: bool }
pub struct DepthTarget<'a> { pub view: &'a Texture, pub load: Load<f32>, pub store: bool }
pub enum Load<T> { Load, Clear(T), DontCare }

pub struct Viewport { pub x: f32, pub y: f32, pub width: f32, pub height: f32, pub min_depth: f32, pub max_depth: f32 }
pub struct Rect { pub x: u32, pub y: u32, pub width: u32, pub height: u32 }
pub enum IndexFormat { U16, U32 }

impl CommandList {
    pub fn begin_render(&mut self, desc: &RenderPassDesc<'_>) -> Result<()>;
    pub fn end_render(&mut self) -> Result<()>;
    pub fn set_viewport(&mut self, v: Viewport) -> Result<()>;
    pub fn set_scissor(&mut self, r: Rect) -> Result<()>;
    pub fn set_blend_constant(&mut self, c: [f32; 4]) -> Result<()>;
    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) -> Result<()>;
    pub fn draw_indexed(&mut self, r: &Rasterizer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()>;
    pub fn draw_indexed_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()>;
    // draw, draw_indirect, dispatch_mesh, dispatch_mesh_indirect and clear: as in step 1.
}
```

Rules:
1. **Inside a pass** (between `begin_render` and `end_render`), only these are allowed: `draw*`, `dispatch_mesh*`, `set_viewport`, `set_scissor`, `set_blend_constant` and `set_index_buffer`. Anything else (`dispatch`, `dispatch_rays`, `copy`, `build_tlas`, `clear`, a nested `begin_render`) returns `Error::Value`. So does `submit` on a list with an open pass.
2. **Pass targets.** All targets of a pass are 2D textures (or mip views) of the same size, at most 8 colour targets. A depth target has a depth format.
3. **Draws inside a pass** use the pass's targets. The pipeline's `rtv_formats` and `dsv_format` must equal the pass's target formats, in order; otherwise `Error::Value` at record time.
4. **Draws outside a pass** behave as in step 1: a pass of their own on the pipeline's baked `rtv`/`dsv`, with today's load and store. If the pipeline has no baked targets (only formats), that is an `Error::Value`.
5. **Dynamic state** applies until the pass ends:
   - viewport and scissor default to the whole target at `begin_render`;
   - the blend constant defaults to `[0; 4]`;
   - there is no default index buffer, so `draw_indexed*` without one is an error.
6. **Index buffers** are bound per pass. Indices are read from `offset + first_index * size`, and bounds are checked against the buffer size for direct draws. `draw_indexed_indirect` arguments are 5 × u32: index count, instance count, first index, base vertex (i32), first instance. That is the shared layout of `D3D12_DRAW_INDEXED_ARGUMENTS`, `VkDrawIndexedIndirectCommand`, `MTLDrawIndexedPrimitivesIndirectArguments` and WebGPU's `drawIndexedIndirect`. A new constant is `DRAW_INDEXED_INDIRECT_ARGS_SIZE = 20`. With `DrawIndirect::count`, draw counts work as in step 1, where the backend supports them.

### 3.3 One-shot API

Draws outside lists keep working as today. One-shot indexed draws are added for parity:

```rust
impl Rasterizer {
    pub fn draw_indexed(&self, index_buffer: &Buffer, index_offset: u64, format: IndexFormat, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<()>;
    // + draw_indexed_submit / draw_indexed_async, as the other calls
}
```

Each one is a one-operation list: `set_index_buffer` + `draw_indexed` on the baked targets.

## 4. Barriers

The tracker (step 1) gets these accesses:
- a pass's colour targets: `ColorTarget`;
- its depth target: `DepthTarget`;
- an index buffer: a new `Access::Index` (a read, in a new `Stages::INDEX` stage);
- each draw's bindings: as in step 1.

Barriers are not allowed inside a render pass on Vulkan or D3D12. The list therefore collects the uses of every draw recorded in the pass, and emits all their barriers just before the pass begins. That means `begin_render` records the pass start lazily: when the first draw arrives, or at `end_render` for an empty pass that only clears. A draw whose own resources would need a barrier against an earlier draw in the same pass is a write hazard inside the pass. An example is a UAV written by one draw and read by the next. That case is an `Error::Value`, because it cannot be done without splitting the pass. Render-target writes by consecutive draws are ordered by the hardware and need nothing.

## 5. Backends

**Vulkan.**
- **Dynamic rendering** (`VK_KHR_dynamic_rendering`, core in 1.3) when the device has it. Pipelines are created with `VkPipelineRenderingCreateInfo` (formats only), and passes use `vkCmdBeginRendering`.
- **Fallback** on devices without it. A cache of `VkRenderPass` objects keyed by (formats, load/store), and of `VkFramebuffer` objects keyed by (render pass, views, size). Entries are created on first use and freed with the device; a framebuffer is also freed when one of its views is dropped. Pipelines are created against a render pass compatible with their formats; render passes with the same formats are compatible.
- `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1` forces the fallback, for tests.
- Images stay in `GENERAL`, as in step 1.
- Viewport, scissor and blend constant are dynamic state. Depth bias, blend factors, cull mode and topology are pipeline state.
- The viewport is flipped (negative height) as today, so clip space matches the other backends.
- `dual_source_blending` is the `dualSrcBlend` device feature, enabled when present.

**D3D12.**
- `begin_render` → `OMSetRenderTargets`, plus `ClearRenderTargetView`/`ClearDepthStencilView` for `Load::Clear`. `DontCare` → `DiscardResource` on the target.
- Raster state goes into the PSO: `D3D12_BLEND_DESC` (dual source with `D3D12_BLEND_SRC1_*`), `D3D12_DEPTH_STENCIL_DESC`, and `D3D12_RASTERIZER_DESC` for cull and depth bias. The primitive topology type goes in the PSO, and the topology itself goes on `IASetPrimitiveTopology`.
- `dual_source_blending` is always true.

**Metal.**
- Each pass is one `MTLRenderCommandEncoder` from an `MTLRenderPassDescriptor`. Load and store map to `MTLLoadAction`/`MTLStoreAction`, and the clear values are set on the descriptor.
- Depth compare and write go in an `MTLDepthStencilState` cached per `DepthState`. Depth bias goes through `setDepthBias:slopeScale:clamp:`. Cull mode through `setCullMode`, and front-face winding as today.
- Blending is on the `MTLRenderPipelineColorAttachmentDescriptor`. Dual-source blending comes out of SPIRV-Cross as `[[color(0), index(1)]]` and is supported on Apple GPUs (`dual_source_blending` = true).
- `draw_indexed` → `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`.

**wgpu.**
- One render pass per `begin_render`, and every state maps directly.
- `dual_source_blending` is `Features::DUAL_SOURCE_BLENDING`.
- `DontCare` loads as `Clear` with zeros, since wgpu has no undefined load.

## 6. Front ends

- **C:**
  - `compushady_device_create_rasterizer2(device, vs…, ps…, const CompushadyRasterizerDesc*)`, a descriptor struct with the new state;
  - `compushady_command_list_begin_render(list, const CompushadyRenderPassDesc*)`, `..._end_render`, `..._set_viewport`, `..._set_scissor`, `..._set_blend_constant`, `..._set_index_buffer`, `..._draw_indexed`, `..._draw_indexed_indirect`;
  - `compushady_rasterizer_draw_indexed`.
  - The existing `compushady_device_create_rasterizer` stays.
- **Python:**
  - `Rasterizer(..., rtv_formats=None, dsv_format=None, blend=None, depth=None, cull=CULL_BACK, topology=TOPOLOGY_TRIANGLE_LIST)`;
  - `BlendState`, `DepthState`, `DepthBias` helper classes, plus enum constants;
  - `CommandList.begin_render(color=[(texture, load, store)...], depth=(texture, load, store))` and the other methods.
- **JS:** the same, in camelCase.

## 7. Testing

Rust (`crates/compushady/tests/render_pass.rs`) and Python (`test/test_render_pass.py`), on Vulkan (Windows, Linux, macOS), D3D12, Metal and wgpu:

1. **Several draws in one pass:** two triangles drawn by two draws into the same target.
2. **Load and store:** a pass with `Load::Load` keeps the previous contents, a pass with `Clear` replaces them, and `store: false` followed by a readback is not checked (undefined).
3. **The same pipeline into two different targets** in one list.
4. **Blending:**
   - each `BlendOp` with `One`/`One`;
   - `SrcAlpha`/`OneMinusSrcAlpha`;
   - `Constant` with `set_blend_constant`;
   - dual source (`Src1`), where `dual_source_blending` is supported;
   - `write_mask` writing only R.
5. **Depth:**
   - reverse-Z: clear to 0, `GreaterEqual`, nearer triangle wins;
   - `Equal` after a depth pre-pass, where only matching pixels shade;
   - `write: false` leaves depth untouched;
   - depth bias moves a coplanar triangle in front.
6. **Cull:** `None`, `Front` and `Back` with both windings.
7. **Topology:** `LineList` and `TriangleStrip` pixel checks; `PointList` draws one pixel per point.
8. **Viewport and scissor:** a draw restricted to a quarter of the target.
9. **Indexed draws:** u16 and u32, `first_index`, `base_vertex`, instancing, and `draw_indexed_indirect` with arguments written by a compute shader.
10. **Errors:**
    - a format mismatch between pipeline and pass;
    - `dispatch` inside a pass;
    - `submit` with an open pass;
    - `draw_indexed` without an index buffer;
    - a UAV hazard between two draws of one pass.
11. **Vulkan fallback:** tests 1–9 again with `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1`.
12. **Synchronization:** Vulkan synchronization validation and D3D12 GPU-based validation report nothing for the whole file.
13. **Regression:** the existing suites pass unchanged, since every default reproduces today's state.

## 8. Compatibility

- **Rust:** new fields on `RasterizerDesc` (which already derives `Default`) and new types. Code that builds `RasterizerDesc` with a full struct literal and no `..Default::default()` stops compiling; nothing else changes.
- **C:** additive (`compushady_device_create_rasterizer2` beside the existing function).
- **Python, JS:** additive keyword arguments and methods.
