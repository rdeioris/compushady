# Acceleration structures on command lists

Status: approved by the user 2026-11-28. This is step 4 of the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1, command lists (`2026-11-28-command-lists-design.md`). Steps 2 and 3 (render passes; formats, views and samplers) don't depend on it.

## 1. Problem

What compushady's ray tracing does today:

- **BLAS.** `Device::create_blas(&[BlasGeometry])` allocates the BLAS and builds it in one call, with one submission and one wait per BLAS (`backend/vulkan/raytracing.rs` `new_blas`).
  - Every BLAS is built `PREFER_FAST_TRACE`.
  - Every geometry is marked opaque, so any-hit shaders never run.
  - Positions must be f32×3 and indices u32, and there is no index offset.
  - A BLAS can't be updated after it is built.
- **TLAS.** `Tlas::build(&[TlasInstance])` rebuilds from scratch every time. Step 1 moves it onto command lists as `CommandList::build_tlas`, but there is no update mode, and instance flags are fixed (`opaque: false`).
- **Metal.** A rasterizer can't bind a TLAS (`backend/metal/rasterizer.rs:100`), so ray queries in vertex and fragment shaders don't work there.

What Sandtable does with wgpu (`src/render/raytrace/`, `src/render/gi/`):

- **BLAS builds.** Hundreds of BLASes are built in batches inside one encoder (`build_acceleration_structures` over many entries). Each geometry indexes into shared vertex and index buffers through `first_vertex` and `first_index`. All geometry is opaque, with f32×3 positions and u32 indices.
- **Terrain BLAS.** Created with `ALLOW_UPDATE` and built with `PreferUpdate`, so it is refit in place as the terrain changes.
- **TLASes.** Four of them (scene, coarse GI, lights, texel bake), each rebuilt on the GPU timeline every frame. Instances carry custom data and masks.
- **Ray queries in fragment shaders.**
  - Files: `lights.wgsl` (7 entry points), `gi/reflect.wgsl` and `gi/trace.wgsl`.
  - Ray flags: `FORCE_OPAQUE` and `TERMINATE_ON_FIRST_HIT`.

## 2. Goal

- **Separate creation from building.** A BLAS is created from counts and formats, then built, or updated, inside a command list. A list of many builds runs with no barriers between independent builds and no waits.
- **Transient scratch.** Scratch memory comes from the command list and is released when the list finishes.
- **Flags and formats:**
  - build preference (fast trace or fast build) and `allow_update`;
  - an `opaque` flag per geometry (default `true`, today's behaviour);
  - flags per instance;
  - vertex formats `F32x3`, `F16x4` and `Snorm16x4`;
  - index formats `U16`, `U32` and `None`;
  - an index offset.
- **Refits.** `BuildMode::Update` for both BLAS and TLAS.
- **Ray queries in rasterizers on Metal**, as on D3D12 and Vulkan.
- **Compatibility.** Today's calls keep working unchanged (§8).

Out of scope, by the user's choice (§9):

- TLAS builds from a GPU-written instance buffer;
- BLAS compaction;
- shader-record data in ray-tracing pipelines.

## 3. API

### 3.1 Descriptions

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuildPreference { #[default] FastTrace, FastBuild }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccelFlags {
    pub prefer: BuildPreference,
    pub allow_update: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VertexFormat { #[default] F32x3, F16x4, Snorm16x4 }   // F16x4/Snorm16x4: the 4th component is ignored

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexFormat { #[default] U32, U16, None }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryFlags {
    pub opaque: bool,               // default true (today: always opaque)
    pub no_duplicate_any_hit: bool, // default false
}

/// The shape of one BLAS geometry, enough to size the BLAS; no buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryDesc {
    Triangles { vertex_format: VertexFormat, max_vertices: u32, index_format: IndexFormat, max_indices: u32, flags: GeometryFlags },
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
```

`BlasGeometry` describes the buffers a build reads. It keeps today's two variants, and `Triangles` gains `index_offset` (§8).

```rust
pub enum BlasGeometry<'a> {
    Triangles {
        vertices: &'a Buffer, vertex_offset: u64, vertex_stride: u32, vertex_count: u32,
        indices: Option<&'a Buffer>, index_offset: u64, index_count: u32,
    },
    Aabbs { aabbs: &'a Buffer, offset: u64, stride: u32, count: u32 },
}
```

`index_offset` is in bytes and must be a multiple of the index size. The vertex and index formats come from the BLAS's `GeometryDesc`, so the build doesn't repeat them.

Instances gain flags:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InstanceFlags {
    pub force_opaque: bool,
    pub force_non_opaque: bool,
    pub no_cull: bool,      // triangle facing culling disabled
    pub front_ccw: bool,    // counter-clockwise triangles face front
}

pub struct TlasInstance<'a> {
    pub blas: &'a Blas,
    pub transform: [[f32; 4]; 3],
    pub id: u32,
    pub mask: u8,
    pub hit_group: u32,
    pub flags: InstanceFlags,   // new; TlasInstance::new sets the default
}
```

`force_opaque` and `force_non_opaque` together is an `Error::Value`.

### 3.2 Creating and building

```rust
impl Device {
    pub fn create_blas_with(&self, desc: &BlasDesc<'_>) -> Result<Blas>;   // allocate only
    pub fn create_tlas_with(&self, desc: &TlasDesc) -> Result<Tlas>;        // allocate only

    // unchanged, kept as shorthands
    pub fn create_blas(&self, geometry: &[BlasGeometry<'_>]) -> Result<Blas>; // create + build now, opaque, FastTrace
    pub fn create_tlas(&self, max_instances: u32) -> Result<Tlas>;          // = create_tlas_with(&TlasDesc { max_instances, flags: default })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuildMode { #[default] Build, Update }

impl CommandList {
    pub fn build_blas(&mut self, blas: &Blas, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()>;
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>], mode: BuildMode) -> Result<()>;  // step 1's call, plus `mode`
}

impl Blas { pub fn build(&self, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()>; }  // one-operation list
impl Tlas { pub fn build(&self, instances: &[TlasInstance<'_>]) -> Result<()>;                   // unchanged (mode Build)
            pub fn update(&self, instances: &[TlasInstance<'_>]) -> Result<()>; }                // one-operation list, mode Update
```

**Core validation** (an `Error::Value` at record time unless noted):

- `build_blas`:
  - `geometry` has as many entries as the `BlasDesc`, with matching kinds.
  - Each count is at most the description's maximum.
  - `indices` is present exactly when the index format isn't `None`.
  - Offsets are aligned: vertex offset to the component size, index offset to the index size, AABB offset to 8.
- **Update** (`mode == Update`):
  - requires `allow_update`;
  - needs a previous `Build` of this BLAS or TLAS submitted earlier, or recorded earlier in the same list;
  - requires the same vertex, index and AABB counts as that build (BLAS);
  - requires the same instance count (TLAS);
  - can't change instance flags or BLAS references. Only transforms, ids, masks and hit groups may change, as D3D12 and Vulkan require.

  The core keeps the counts of each structure's last recorded build to check this.
- **A TLAS build referencing a BLAS with no build recorded before it** (in this list or an earlier submitted one) is an `Error::Value` at submit. Record order is checked at record time; lists submitted out of order are checked at submit.
- **Keep-alive.** A TLAS keeps its BLASes alive until it is rebuilt with other instances, as it does today (`TlasState::blases`).

### 3.3 Scratch memory

Each command list owns a scratch pool. A build takes a fresh region aligned to the device's scratch alignment and sized from the backend's build or update scratch size. Regions return to the pool when the list's fence signals, and they are reused by later lists of the same device.

- Builds in one list use distinct regions up to the **list scratch cap** (256 MiB). Past the cap, the list reuses regions from the start and records an acceleration-build barrier before the first reuse. Any number of builds is correct; only memory and overlap vary.
- The cap can be changed with `COMPUSHADY_SCRATCH_CAP=<bytes>`, which the tests use to force reuse.

The per-TLAS scratch buffer that `new_tlas` allocates today goes away: TLAS builds use the pool too.

### 3.4 Barriers

The step 1 access table gains `build_blas`, and `build_tlas` gains its mode:

| Operation | Accesses |
|---|---|
| `build_blas` (Build) | vertex, index and AABB buffers: read at `Stages::ACCEL_BUILD`; BLAS: `AccelWrite` |
| `build_blas` (Update) | the same, plus BLAS `AccelRead` at `ACCEL_BUILD` (it is source and destination) |
| `build_tlas` (Build or Update) | BLASes: `AccelRead` at `ACCEL_BUILD`; TLAS: `AccelWrite`; instance upload buffer: list-owned, no tracking |

Two builds writing different structures don't conflict, so a list of a hundred BLAS builds records no barriers between them. The tracker treats each BLAS as its own key, and scratch regions are distinct (§3.3). A TLAS build after them gets one barrier, from the BLASes' `AccelWrite` to `AccelRead`.

## 4. Backends

### 4.1 D3D12

- **Sizing.** `GetRaytracingAccelerationStructurePrebuildInfo` with the description's maximum counts, formats and flags. The buffer pointers are left null, which this call allows.
- **Builds.** Each build is a `BuildRaytracingAccelerationStructure`, with `PERFORM_UPDATE` and the source set to the destination for updates.
- **Formats.**
  - Vertex: `DXGI_FORMAT_R32G32B32_FLOAT`, `R16G16B16A16_FLOAT` or `R16G16B16A16_SNORM`.
  - Index: `R32_UINT`, `R16_UINT` or `UNKNOWN`.
- **Flags.**
  - `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` or `NO_DUPLICATE_ANYHIT_INVOCATION`.
  - Instance flags: `FORCE_OPAQUE`, `FORCE_NON_OPAQUE`, `TRIANGLE_CULL_DISABLE`, `TRIANGLE_FRONT_COUNTERCLOCKWISE`.
  - Build flags: `PREFER_FAST_TRACE` or `PREFER_FAST_BUILD`, plus `ALLOW_UPDATE`.
- **Barriers.** Between dependent builds, a UAV barrier on the acceleration structure.

### 4.2 Vulkan

- **Sizing.** `vkGetAccelerationStructureBuildSizesKHR` with the maximum primitive counts.
- **Builds.** `vkCmdBuildAccelerationStructuresKHR`. Consecutive builds with no barrier between them go into one call with several infos. For updates, the mode is `UPDATE` and the source is the destination.
- **Formats.**
  - Vertex: `R32G32B32_SFLOAT`, `R16G16B16A16_SFLOAT` or `R16G16B16A16_SNORM`. The spec requires all three to support `ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT`.
  - Index: `UINT32`, `UINT16` or `NONE_KHR`.
- **Flags.**
  - `VK_GEOMETRY_OPAQUE_BIT_KHR` and `NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR`.
  - Instance flags: `FORCE_OPAQUE`, `FORCE_NO_OPAQUE`, `TRIANGLE_FACING_CULL_DISABLE`, `TRIANGLE_FLIP_FACING`.
- **Barriers.** Between dependent builds, `ACCELERATION_STRUCTURE_BUILD` → `ACCELERATION_STRUCTURE_BUILD` with `ACCELERATION_STRUCTURE_WRITE` → `READ`.
- **Index offset.** `primitiveOffset` carries the index offset; `firstVertex` stays 0, because `vertex_offset` already moves the vertex address.
- **Front face.** `TRIANGLE_FLIP_FACING` inverts the default. Vulkan's default front face is the opposite of D3D12's, so the core maps `front_ccw` per backend: both report the same facing for the same triangles in test 4 (§7).

### 4.3 Metal

- **Sizing.** `accelerationStructureSizesWithDescriptor:` on an `MTLPrimitiveAccelerationStructureDescriptor` or an `MTLInstanceAccelerationStructureDescriptor` built from the maximum counts. Metal needs the buffers set only at build time.
- **Builds.** `buildAccelerationStructure:descriptor:scratchBuffer:` for builds and `refitAccelerationStructure:descriptor:destination:scratchBuffer:` for updates, both in an `MTLAccelerationStructureCommandEncoder`. Consecutive builds share one encoder.
- **Formats.**
  - Vertex: `MTLAttributeFormatFloat3`, `Half4` or `Short4Normalized` (`vertexFormat`, macOS 13).
  - Index: `MTLIndexTypeUInt32` or `UInt16`, or no index buffer.
- **Flags.**
  - Geometry: `opaque` and `allowDuplicateIntersectionFunctionInvocation` (the inverse of `no_duplicate_any_hit`).
  - Instance options: `MTLAccelerationStructureInstanceOptionOpaque`, `NonOpaque`, `DisableTriangleCulling`, `TriangleFrontFacingWindingCounterClockwise`.
  - Build usage: `MTLAccelerationStructureUsageRefit` for `allow_update`, and `PreferFastBuild`.
- **Ray queries in rasterizers.**
  - The rasterizer's argument buffer gets acceleration-structure slots, as compute already has (`metal/compute.rs:171`).
  - The render encoder calls `useResource:usage:stages:` for the TLAS and every BLAS it references, with the vertex and fragment stages.
  - SPIRV-Cross already emits `raytracing::intersection_query` for `RayQuery` in any stage.
  - The error at `metal/rasterizer.rs:100` goes away.
- **Barriers.** Between dependent builds, a fence or encoder boundary, as step 1's Metal tracker does for other writes.

### 4.4 wgpu

wgpu's BLAS and TLAS API maps directly:
- `create_blas` with size descriptors;
- `build_acceleration_structures` in the list's encoder;
- `AccelerationStructureUpdateMode::PreferUpdate` for `Update`;
- `AccelerationStructureFlags`;
- `AccelerationStructureGeometryFlags`.

Instance flags other than the mask aren't exposed by wgpu: a flag set there is an `Error::Unsupported` on this backend. Scratch is wgpu's.

## 5. Front ends

- **Python.**
  - `Device.create_blas_with(geometry=[GeometryDesc...], prefer=..., allow_update=...)` and `create_tlas(max_instances, prefer=..., allow_update=...)`.
  - `CommandList.build_blas(blas, geometry, mode=...)` and `CommandList.build_tlas(tlas, instances, mode=...)`.
  - Instances accept `flags=`.
  - Existing calls keep their signatures.
- **C.**
  - New: `compushady_device_create_blas_with(device, const CompushadyBlasDesc*)`, `compushady_device_create_tlas_with`, `compushady_command_list_build_blas(list, blas, geometry, count, mode)`.
  - `compushady_command_list_build_tlas` gains `mode`. The step 1 function isn't released yet, so it changes in place.
  - `CompushadyTlasInstance` gains `flags`, and `CompushadyBlasGeometry` gains `index_offset`.
- **JS.** The same calls as Python, through the C functions.

## 6. Shaders

Nothing changes in how shaders are written. HLSL `RayQuery<flags>` and `TraceRay` read the new geometry and instance flags as each API defines them:
- a non-opaque geometry produces `CANDIDATE_NON_OPAQUE_TRIANGLE` in a `RayQuery`, and runs any-hit in a `RayTracer`;
- instance flags override geometry flags.

## 7. Testing

All tests use `devices()` and skip without `raytracing`. RayTracer tests also need `raytracing_pipeline`, and rasterizer tests need `rasterizer`.

1. **Batched builds.** 100 BLASes, each a triangle at a different place, all reading from one shared vertex and index buffer through `vertex_offset` and `index_offset`. They are built in one list, followed by a TLAS build and a compute ray query per instance. Checks:
   - every ray hits its instance with the expected `InstanceID()`, `PrimitiveIndex()` and barycentrics;
   - `debug_barrier_count` shows no barriers between the BLAS builds and exactly one before the TLAS build (D3D12 and Vulkan; Metal reports its encoder fences).
2. **Formats.** The same triangle in `F32x3`, `F16x4` and `Snorm16x4`, with `U32`, `U16` and no indices. Each case gives the same hit distance within the format's precision.
3. **Opaque flag.**
   - A geometry with `opaque: false` is traced with a `RayQuery` that commits only odd primitives: even ones are skipped.
   - With `raytracing_pipeline`, the same through an any-hit shader calling `IgnoreHit()`.
   - With the default (`opaque: true`), the any-hit shader never runs.
4. **Instance flags.**
   - A back-facing triangle is missed with `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` unless `no_cull` is set.
   - `front_ccw` flips which side is culled, with the same result on every backend.
   - `force_opaque` on a non-opaque geometry skips any-hit, and `force_non_opaque` on an opaque one runs it.
   - Setting both is an error.
5. **Updates.**
   - A BLAS built with `allow_update` is updated after its vertices move up by 1, and a ray hits it at the new height.
   - A TLAS updated with a new transform is hit at the new place.
   - Each of these is an error: an update without `allow_update`, an update before any build, an update with a different count, and an update changing a TLAS's BLAS references.
6. **Ray queries in a rasterizer.** A full-screen fragment shader shoots one ray per pixel at a TLAS holding a quad that covers the left half. The readback has 1 on the left and 0 on the right. This runs on every backend with `rasterizer` and `raytracing`, and on Metal it is the new path.
7. **Scratch reuse.** With `COMPUSHADY_SCRATCH_CAP` set to the size of two builds, ten BLAS builds in one list are all correct, as test 1 checks. Peak scratch stays within the cap plus one build, checked through a `#[doc(hidden)]` pool statistic.
8. **Compatibility.** The existing ray-tracing tests (Rust `tests/raytracing*.rs`, Python `test_raytracing*.py`) pass unchanged, through `create_blas(&[geometry])` and `Tlas::build`.
9. **Front ends.** Python mirrors tests 1, 5 and 6, and C and JS cover `build_blas` and an update.

All of these run on Windows (D3D12, Vulkan), Linux (Vulkan, RADV: no ray query inside a loop that `continue`s, so test shaders use `while (q.Proceed())` with no `continue`) and Mac (Metal; MoltenVK where ray queries are supported). wgpu runs tests 1, 2, 5 and 8, and skips instance flags.

## 8. Compatibility

- **Kept, with their behaviour unchanged:**
  - `Device::create_blas(&[BlasGeometry])` still builds immediately, opaque and fast-trace;
  - `Device::create_tlas(max_instances)` and `Tlas::build(&[TlasInstance])`;
  - `TlasInstance::new`.
- **`BlasGeometry::Triangles` gains `index_offset`.** Code building it with a struct literal must add `index_offset: 0`. That is the one source break. Python and C keep their existing argument lists, with `index_offset` defaulting to 0.
- **`TlasInstance` gains `flags`.** Struct literals add `flags: InstanceFlags::default()`. The default is today's behaviour: geometry flags decide, back faces are culled only by ray flags, and the front face is the API default.
- **`CommandList::build_tlas` gains `mode`.** Step 1 isn't released, so it changes in place.

## 9. Out of scope

- TLAS builds from a GPU-written instance buffer.
- BLAS compaction.
- Shader-record (local root) data in `RayTracer` shader tables. The user left these three for later.
- Motion blur.
- Opacity micromaps.
- Acceleration structure serialization and copies.
- Per-geometry transform buffers.
- The hit-group offset limit of 255 on Metal (`metal/raytracing.rs:199`), which stays.

## Errata (2026-12-01)

Planning step 4 (`docs/superpowers/plans/2026-12-01-acceleration-structures.md`, questions Q1–Q12) found places where this spec does not match the code or the APIs. These amend the sections above; where they disagree, the errata win.

- **wgpu is deferred to its own step (user ruling, 2026-12-01).** §4.4's premise that wgpu's API "maps directly" does not hold for compushady:
  - the wgpu backend has no ray tracing today (no BLAS or TLAS, no acceleration structure binding, `raytracing` false);
  - its shaders are DXC SPIR-V read by naga, whose SPIR-V front end has no ray queries, so only WGSL shaders could trace there;
  - wgpu 30 implements `PreferUpdate` as a full rebuild, and its `TlasInstance` has no instance flags and no hit-group offset.

  So wgpu keeps returning `Error::Unsupported` for acceleration structures in this step. Deferred with it: all of §4.4, the wgpu parts of §5, and in §7 the sentence "wgpu runs tests 1, 2, 5 and 8, and skips instance flags".
- **No JS front end in this step.** WebGPU has no ray tracing, so §5's JS bullet and the JS half of §7 test 9 are deferred, as the user's 2026-11-29 ruling deferring JS already says.
- **§3.1 `IndexFormat`.** `compushady::IndexFormat { U16, U32 }` already exists for render passes. The descriptions use `index_format: Option<IndexFormat>` (`None` = no index buffer) instead of a new enum with a `None` variant. C uses a three-value code (0 U32, 1 U16, 2 none); Python keeps `INDEX_U16` = 0 and `INDEX_U32` = 1 and adds `INDEX_NONE` = 2, mapped to the C codes in `_native`.
- **§3.2 validation.** Two rules are added beyond §3.2's list, both `Error::Value` at record time: a triangle vertex stride must be a multiple of the vertex component size, and an AABB stride a multiple of 8 and at least 24.
- **§3.2 updates across lists.** An update needs a build of the structure recorded earlier in its own list, or one already submitted. A build in another list that has not been submitted yet does not count. An update that relies on a submitted build is checked again at submit, because another list may have rebuilt the structure with other counts in between.
- **§4.2 front face.** The claim that Vulkan's default front face is the opposite of D3D12's is not supported by the evidence:
  - `TRIANGLE_FLIP_FACING` is an alias of `TRIANGLE_FRONT_COUNTERCLOCKWISE`, the same bit as D3D12's flag;
  - vkd3d-proton passes D3D12 instance flags to Vulkan unchanged.

  `front_ccw` maps to the same bit on both backends, pending test 4 (§7), which decides. If test 4 shows a difference, the Vulkan mapping is inverted. The goal is unchanged: the same facing on every backend for the same triangles.
- **§4.3 Metal BLAS residency (known limit).** Residency of the BLASes a TLAS references is resolved when the using draw or dispatch is recorded, from the TLAS's BLAS set at that point (this list's own pending build, else the last submitted one). If a Build in another list changes which BLASes the TLAS references, the using list must be recorded after that build has been submitted; updates and rebuilds with the same BLASes are unaffected. Apple silicon tolerates it, other Metal GPUs may not. Tracked as a follow-up: resolve at submit, with an `MTLResidencySet` on macOS 15+ or a registry of pending builds.
- **§4.3 mesh pipelines on Metal.** Metal has vertex and fragment acceleration structure bindings but no object or mesh ones. A mesh rasterizer with an acceleration structure bound is therefore `Error::Unsupported` on Metal; vertex and fragment pipelines get ray queries.
- **§5 C API shape.** `CompushadyTlasInstance` and `CompushadyBlasGeometry` do not exist today: instances travel as parallel arrays and BLAS geometry as arguments. So:
  - `compushady_command_list_build_tlas` gains a parallel `flags` array (NULL for none) and `mode`;
  - `compushady_tlas_build` keeps its arguments and takes no instance flags;
  - `compushady_command_list_build_blas` takes a new `CompushadyBlasGeometry` struct array that has `index_offset`;
  - `compushady_device_create_blas_with` and `compushady_device_create_tlas_with` take new `CompushadyBlasDesc` and `CompushadyTlasDesc` structs.
- **§5 Python.** The new keywords (`descs`, `prefer`, `allow_update`, `flags`, `mode`) go on the existing classes (`BLAS`, `TLAS`, `TLASInstance`, `CommandList`), after the existing arguments, so existing calls keep their signatures.
- **§6 Metal emulation.** Metal's emulated `RayTracer` skipped every non-procedural candidate, so non-opaque triangles never ran any-hit. It now runs any-hit on them and commits the hit unless `IgnoreHit()` is called.
- **§8 `create_blas`.** The shorthand keeps today's behaviour: triangles are opaque and boxes non-opaque (`opaque: false`), so the existing procedural any-hit test is unchanged.
