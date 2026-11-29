# Review: Formats, Views and Samplers plan

- Plan: `docs/superpowers/plans/2026-11-29-formats-views-samplers.md` (13 tasks)
- Spec (binding): `docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md`
- Code checked: worktree `compushady-cmdlist`, branch `render-passes` (read only)

Totals: **2 Blocking, 8 Important, 13 Minor.** Four departures need a user ruling (one optional).

The format math holds up: the BC1, BC7 mode 6, BC6H mode 11, ETC2, EAC, ASTC void-extent (LDR and HDR), RGB9E5 and R11G11B10 test blocks all decode to the values asserted. The format count (116 = 45 + 4 + 14 + 1 + 10 + 42) and the 71 new Python constants are right. The D3D12 `Shader4ComponentMapping` value for stencil reads (6945) and the `ENCODE_BASIC_FILTER` encoding are right.

## Blocking

### B1. No task runs the full gate

Every task must end with the same gate: Rust tests on Windows (d3d12, vulkan, wgpu over dx12, wgpu over vulkan), Linux (vulkan, wgpu) and Mac (metal, vulkan, wgpu); the Python suite on every backend, including wgpu on Linux and Mac through `COMPUSHADY_BACKEND=wgpu`; `cargo build -p compushady-capi`; and the wasm build. No task does all of that.

- Task 1: unit tests only.
- Task 2: Windows GPU, the capi build and a Mac `cargo check`. It runs no Linux tests, no Mac tests, no Python and no wasm build, although it edits the wasm crate's `CopyRegion` literal.
- Task 3: samplers on Windows plus D3D12. It runs no capi or wasm build, although it edits both (the wasm `SamplerDesc` literal at `compushady-wasm` line 115).
- Tasks 4 to 6: Windows only, plus a Mac `cargo check`. Task 5 commits capi and wasm changes (the `DepthTarget` literal) without building either crate.
- Tasks 7 to 10: each runs its own backend only. Task 7 runs only the three new test files on Linux and Mac.
- Tasks 11 and 13: no Python wgpu run on Linux or Mac.
- Tasks 2 to 6 run wgpu once on Windows. They do not run it over dx12 and over vulkan separately.

Fix: write one "Full gate" block near the top of the plan, listing every command per host. End every task with "Run the full gate; do not commit until it is green." Remove the per-task partial gate lists, or keep them only as the quick inner loop.

### B2. Vulkan barriers on a single aspect break the validation rules

Task 5, `barrier_aspect` (around plan line 2654), and Task 7 Step 5, the `record_copy` transitions, issue barriers on a single aspect: DEPTH, STENCIL, PLANE_0 or PLANE_1.

- VUID-VkImageMemoryBarrier-image-03320: a barrier on a depth-stencil image must name both DEPTH and STENCIL unless `separateDepthStencilLayouts` is enabled. The plan does not enable it.
- VUID-VkImageMemoryBarrier-image-01671: an image that is multi-planar but not disjoint (NV12 here) must use COLOR in barriers, not PLANE_n.

The `depth_stencil` test and the `COMPUSHADY_TEST_DEBUG` run would both report these.

Every image stays in GENERAL layout, so the barriers carry no layout change and per-plane precision buys nothing. Fix: always use the full aspect of the image's format in barriers (DEPTH|STENCIL for D24S8 and D32S8, COLOR for NV12). Keep single-aspect `imageSubresource` only in copy regions and view creation, where it is required.

## Important

### I1. Vulkan depth or stencil plane views use the wrong format

Task 7 Step 4 (around line 3338) creates views with `vk_format(v.format)`. A view of one plane of a D24S8 or D32S8 image must use the image's own format, with only the aspect mask picking depth or stencil. Using a depth-only or stencil-only format there is invalid.

Fix: for a depth-stencil image, take the view format from the image and set the aspect from the plane. Leave the color formats as they are.

### I2. The Metal D32S8 depth view format is probably invalid

Task 9 (line 3730) makes the depth view of a D32S8 texture `Depth32Float`. Metal does not allow a `Depth32Float` view of a `Depth32Float_Stencil8` texture. The plan also keeps the combined format for the D24S8 depth view, so the two cases are inconsistent.

Fix: use `Depth32Float_Stencil8` for the depth view and `X32_Stencil8` for the stencil view, the same pattern as D24S8. Verify on the Mac.

### I3. The D3D12 `info.size` for compressed textures does not match `plane_layout().size`

Task 8 Step 3 (around line 3604) keeps `info.size` as the `GetCopyableFootprints` total. For a mip with one row of blocks, `size_by_pitch` returns the pitch (256), so the footprint total and `plane_layout().size` disagree. Python's `upload_block` allocates `Buffer(texture.size)`, and `test_bc7_solid_block` then fails on D3D12 with a size mismatch on the copy.

Fix: for formats outside the legacy list, set `size` and `row_pitch` from `layout::mip0_layout(desc, 256)`. Or make the Python helper size its buffer from the plane layout. Either way, add a Rust assertion that `texture.size == plane_layout(...).size` on every backend.

### I4. The validation runs are blind

The new test files `formats.rs`, `views.rs` and `samplers.rs` never call `device.debug_messages()`. In the code, only the tests in `command_list.rs`, `mesh.rs` and `render_pass.rs` check it, and the validation layers print nothing on their own. So the `COMPUSHADY_TEST_DEBUG` runs in Task 7 (line 3434) and Task 8 (line 3676) cannot find anything, and Task 8's "read the output" step has nothing to read.

Fix: give each new file a per-device helper that asserts the debug messages are empty (or contain no VUID or hazard lines) at the end of each test. Or move the `validation_is_clean` test from Task 12 to Task 4 and run it in every backend task.

### I5. Copies are tracked as `Sub::Whole`, against spec section 7

Task 5 replaces the tracker's `Sub` but leaves `CommandList::copy` unchanged, so it still records `Sub::Whole` for both sides. The plan never says this. Spec section 7 tracks a copy at the subresource it touches; only a copy of the whole texture is `Sub::Whole`.

The section 8.9 test still passes because it uses passes on views. But partial copies, such as streaming BC mips one at a time or uploading NV12 one plane at a time, get barriers they do not need, and that is the case the spec is written for.

Fix: in `copy`, map `src_mip`, `src_slice` and `src_plane` (and the dst fields) to `Sub::Sub(index)`, and keep `Sub::Whole` only when the region covers the whole texture. Add a test: two copies into different mips of the same texture record no barrier between them. If the writer intends `Sub::Whole`, the user must rule (R1).

### I6. The JS sampler test uses a format WebGPU cannot filter

The JS sampler test (around line 5118) samples R32G32B32A32_FLOAT with linear filtering. WebGPU does not filter 32-bit float formats without `float32-filterable`. `reflect` declares the texture `Float { filterable: false }` and the sampler is a filtering one, so bind group validation fails before the test runs.

Fix: use R16G16B16A16_FLOAT or R8G8B8A8_UNORM, and adjust the expected values.

### I7. Tasks 7 to 11 are too big

Tasks 7 (Vulkan), 8 (D3D12), 9 (Metal) and 10 (wgpu) each cover formats, caps, views, samplers, copies and stencil in one commit. Task 11 covers the C API and Python together. A failure late in any of them throws away a lot of work, and a single review cannot check that much at once.

Fix: split each backend task into three, each with the full gate:
- (a) formats, caps and texture creation;
- (b) views and copies;
- (c) samplers and stencil.

Split Task 11 into the C API and Python.

### I8. Tasks 2, 3 and 5 edit the wasm crate without building it

This is part of B1, listed alone because it will break the build for the next task. The commits in Task 2 (the `CopyRegion` literal at wasm line 475), Task 3 (the `SamplerDesc` literal at line 115) and Task 5 (the `DepthTarget` literal at line 658) change the wasm crate. None of those tasks runs the wasm build.

Fix: add the wasm build to those tasks, which the full gate covers.

## Minor

- **M1. Wrong expected test counts.** Task 4 Step 5 (line 2115) expects `view::` to report "5 passed"; it has 4 tests. Task 4 Step 7 (line 2299) expects "5 passed"; `views.rs` has 4 tests at that point. Fix the numbers.
- **M2. The anisotropy refusal is not tested in the interim.** Line 1630 claims the `anisotropy` test checks the `Error::Sampler` refusal before Task 10. It does not: `supported!` continues the loop before the assert runs. Fix: assert the refusal before the `supported!` check.
- **M3. The round-trip test covers one compressed format per family.** That is 12 formats. Spec section 8 asks for "each supported compressed format". Fix: loop over every compressed format in `Format::ALL` and skip the ones the device does not support. See R4.
- **M4. The D24 depth check is too strict.** Line 2789 expects exactly 8388608. Depth rounding can differ by one between vendors. Fix: allow plus or minus 1.
- **M5. The barrier-count test only tests something on Vulkan.** On D3D12, Metal and wgpu it passes whatever the tracker does. Fix: add a D3D12 control that uses compute writes to storage views, so UAV barriers show up.
- **M6. ASTC HDR on Vulkan 1.3 is missing.** Vulkan enables ASTC HDR only through `VK_EXT_texture_compression_astc_hdr`. Spec section 5.2 also names the 1.3 core feature `textureCompressionASTC_HDR`. Fix: check both.
- **M7. The NV12 caps come from the wrong place on D3D12.** The spec says the caps of a planar format come from its plane views. Task 8 queries NV12 itself. Fix: query the caps for R8 and R8G8 and combine them.
- **M8. A moot instruction in Task 2.** Line 651 says to add `mutable_format: false` to about 12 `TextureDesc` literals. Outside `types.rs`, there is no `TextureDesc` literal without `..`. Fix: drop the instruction or say "if any".
- **M9. The capi already has a `copy_region` helper.** The plan adds a new one with the same name that returns a `Result`. The existing one, at about line 2009, returns `cs::CopyRegion`. Fix: say "change the existing helper" and update its callers.
- **M10. `uav_capable` on D3D12 must follow the caps.** Once `ALLOW_UNORDERED_ACCESS` depends on the format caps, `uav_capable` in `d3d12/command_list.rs` must read the same flag, or `class()` picks the wrong decay rule. Fix: derive it from the resource flags.
- **M11. The depth test only clears.** Spec 8.6 says "renders depth"; the test only clears the target. Also, line 3500 cites spec section 4.1 for "stencil reads in .r"; section 4.1 does not say that. Fix: draw one triangle at a known depth, and fix the citation.
- **M12. Python does not test `filter_mip` or `border`.** The spec asks the C and JS suites to cover the new sampler fields. The C API is tested through Python, so Python must cover them. Fix: add one test for each.
- **M13. Metal 2D copies and `sourceBytesPerImage`.** Check that the 2D copy path passes 0, or the whole image size, as Metal requires for 2D textures.

## Departures that need a user ruling

- **R1. Copies tracked as `Sub::Whole`.** Spec section 7 tracks a copy at the subresource it touches. The plan keeps `Sub::Whole` (see I5). The recommendation is to follow the spec.
- **R2. New C functions instead of extending in place.** Spec section 9 says the C texture and sampler descriptors are "extended in place". The capi has no `CompushadyTextureDesc` or `CompushadySamplerDesc`; texture and sampler creation take scalar arguments. The plan adds `create_texture2` and `create_sampler2`, which take new structs. The other way is to change the existing signatures, which breaks the ABI. Separately, `CompushadyDepthTarget` and `CompushadyCopyRegion` grow in place, which breaks old binaries. The spec intends this for `CopyRegion`; the user should confirm it for `DepthTarget`.
- **R3. A zeroed `stencil_load` becomes DontCare.** In the C API, a `stencil_load` of zero means Load. On a depth-only target, the plan turns it silently into DontCare. Spec section 10.1 calls that combination an error. Either follow the spec, which breaks every existing C caller that zeroes the struct, or accept the plan's rule and amend the spec.
- **R4 (optional). Round-trip coverage.** If the user accepts one format per family rather than every supported compressed format (M3), record that in the spec.

### Resolutions that are allowed without a ruling

- sRGB names follow spec section 4.2 (`X_UNORM_SRGB`).
- `pixel_size` for the new formats.
- Anisotropy above 16 is an error; the domain is 2 to 16.
- wgpu reports D24S8 and NV12 as Unsupported.
- Stencil reads in `.r`. The spec does not say, and this matches D3D12 after the component mapping.
- The interim fallbacks are removed in Task 10.
- The barrier-count control is asserted on Vulkan only. It is an extra beyond the spec.
- Metal caps come from a conservative table.

## Coverage

Every spec section maps to a task, apart from the gaps listed above:

| Spec | Plan | Gap |
| --- | --- | --- |
| 4 Formats (list, naming, sizes, blocks) | Tasks 1, 2 | none |
| 5 Caps per backend | Tasks 2, 7 to 10 | M6, M7 |
| 6 Views (mip, slice, plane, format) | Tasks 4, 7 to 10 | I1, I2 |
| 7 Tracking by subresource | Task 5 | I5 (R1), B2 |
| 8 Tests | Tasks 4, 6, 7 to 12 | M3, M4, M11, I4 |
| 9 C API | Task 11 | R2, R3, M9, M12 |
| 10 Python and JS | Tasks 11, 12 | I6, M12 |
| Samplers (anisotropy, compare, border, filter_mip) | Tasks 3, 7 to 10 | M2 |

## API checks

Symbols checked against the code. Matches:

- `TextureDesc` fields and `with_mips(0)`; `SamplerDesc` derives (not `Hash`); `AddressMode` and `Filter` derive `Hash`; `BindingClass`; `Capabilities.rasterizer`; `BufferDesc.stride`.
- `ResourceInfo::mip_row_pitch`, `mip_size`, `row_alignment`, `can_be_target`, `is_view`, `mip_view`.
- `copy::size_by_pitch` (returns the pitch for 1 row or fewer); `ResolvedCopy`; `resolve_copy`; the test helper `buffer()`.
- `Compute::bind`, `Rasterizer::bind`, `RayTracer::bind`; heap `add(class, r)` and `set(index, class, r)`.
- `CommandList::touch`, `tracked`, `check_target`, `barrier`, `settle`, `barrier_count()`; `submit` returns a `Fence` with `wait()`.
- `tracker::Use { key, sub, mips, state }`, `LEntry::Mips`, `list_apply`.
- `render_pass::DepthTarget { view, load, store }`, `RenderPassDesc { color, depth }`, `overlaps`.
- D3D12: `transitions(...)`, `Decaying { mips, slices }`, `class()`, `uav_capable`, `explicit_states`.
- Vulkan: `vk_barrier`, `aspect()`, `record_init`, `create_logical`, `Logical::format_features`, `VulkanSampler`, the `CompareOp` map.
- wgpu: `Backends::from_env()`, `format_features`, `reflect`, `WgpuSampler.filtering`.
- capi: `CompushadyDepthTarget`, `load()`, `value_error`, `compare_op`, `obj`, `out`, `guard`, `heap_arg`, `fail`, `.check()`.
- Python: `COMPARE_LESS_EQUAL`, `SamplerException`, `LOAD`, `DONT_CARE`, `_target`, `_load`, the error codes for `ValueError` and `NotImplementedError`.
- JS: the `formats.js` re-export, `getPixelSize`, `assertRejects`.

Mismatches:

1. `view_of` returns `Option<(&Arc, u32)>` today. The plan's `ResolvedView`/`view_info` replaces it; the plan must update every caller, including `check_target`.
2. D3D12 `discard(list, res, mip)` passes the mip as `FirstSubresource`. With slices and planes it must take the subresource index.
3. capi `copy_region` already exists and returns `cs::CopyRegion` (M9).
4. capi has no `CompushadyTextureDesc` or `CompushadySamplerDesc` (R2).
5. wasm `create_texture` has no mips argument; `create_sampler` takes 5 scalars; wasm has no `compare_op` function. The plan's wasm steps assume all three.
6. No `TextureDesc` literal without `..` exists outside `types.rs` (M8).
7. `BackendOptions` has only `debug`. Any option the plan reads from it must be added.
8. `run_tests.sh` runs Vulkan only, so it is not a gate.
9. The C API has no C test suite; it is tested through Python ctypes.

## Task sizing

- Tasks 1 to 6 are a reasonable size once each ends with the full gate.
- Split Tasks 7 to 10 into three each (I7).
- Split Task 11 into the C API and Python.
- Task 12 (validation and JS) stays as it is, but move `validation_is_clean` earlier (I4).
- Task 13 (closing gate) stays as it is, with Python wgpu on Linux and Mac added.

## Re-review (2026-11-29, revised plan with 22 tasks)

This pass covers only the earlier Blocking and Important findings, the user's rulings, the effects of splitting the tasks, and the `overlaps()` change on the step 2 branch. Plan line numbers refer to the revised file, which is 6783 lines long.

**Result:** all ten earlier Blocking and Important findings are fixed, and all four rulings are applied. The split introduced no new Blocking or Important issue. Four new Minor items are listed at the end.

### Earlier findings

| Finding | Status | The line that fixes it |
| --- | --- | --- |
| B1, full gate | Fixed | Line 80: "Every task ends with this gate, and the step before its commit names it. Do not commit until the gate is green." The W, WASM, L and M blocks (lines 87–123) cover d3d12, vulkan, wgpu over dx12 and over vulkan, the Linux Vulkan second render path, Metal, the capi build, the wasm build, and Python on every backend, including wgpu on Linux and the Mac. All 22 tasks have a "Step N: The full gate" with "Run the full gate: W, WASM, L and M". Task 1 records a baseline first (line 231). |
| B2, Vulkan barrier aspect | Fixed | Line 135: "barriers and any transition inside `record_copy` use `aspect(format)` (DEPTH\|STENCIL, COLOR for NV12) … Single-plane aspects … appear only in copy regions (`imageSubresource`) and in view creation." Task 5's code uses `.aspect_mask(aspect(format))` (line 2765). Task 8 repeats the rule (line 3679), and `plane_aspect` says "barriers never do" (line 3601). |
| I1, Vulkan plane view format | Fixed | Line 3625: "// Depth and stencil plane views keep the image's format; the aspect picks the plane." The `view_format` branch follows it. |
| I2, Metal D32S8 depth view | Fixed | Line 4260: "A depth view keeps the texture's own pixel format. Metal does not allow `Depth32Float` as a view of a `Depth32Float_Stencil8` texture". The stencil view uses `X32_Stencil8` (line 4257). |
| I3, D3D12 `size` | Fixed | Line 126 states the size rule for every backend. Line 3954 (Task 10): "`ResourceInfo { row_pitch, size }` come from `crate::layout::mip0_layout(desc, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)`, not from the `GetCopyableFootprints` total". Task 6 asserts it at line 3205. |
| I4, blind validation runs | Fixed | Line 63: "Every new Rust test file (`samplers.rs`, `views.rs`, `formats.rs`) has a `clean(&device)` helper". The gate sets `COMPUSHADY_TEST_DEBUG=1` and `--test-threads=1`. The `supported!` macro calls `clean` before it continues (lines 1573 and 2249). The Python files call `compushady.config.set_debug(True)` (lines 4687 and 5269) and check `validation_reports()` in `tearDown`. |
| I5, copies as `Sub::Whole` | Fixed (R1) | Task 5 Step 4: "the uses come from the `ResolvedCopy` that `check_copy` returns, not from `touch(.., Sub::Whole)`". `copy_sub` maps each side to `Sub::Sub`. |
| I6, JS sampler format | Fixed | Line 6032: "// RGBA8 is filterable everywhere; WebGPU filters RGBA32F only with float32-filterable". The test uses `cs.R8G8B8A8_UNORM` (line 6033). |
| I7, task sizing | Fixed | Line 16: "Each backend gets three tasks: (a) formats, caps, creation and block uploads; (b) views, plane copies and NV12; (c) samplers, stencil and the depth-stencil formats." The C API is Task 19 and Python is Task 20. |
| I8, wasm not built | Fixed | Line 98: "Tasks 2, 3 and 5 edit the wasm crate's struct literals, so they need this build too." The Task 2, 3 and 5 gates expect the wasm build to pass (lines 1302, 1739 and 2996). |

### Rulings

- **R1: applied.** Line 153 states the ruling.
  - `copy_sub` returns `Sub::Whole` only for buffers and for textures with one subresource. Otherwise it returns `Sub::Sub(subresource(mip, slice, plane_index, ..))`.
  - The unit test `copies_touch_one_subresource` is at line 2817.
  - The GPU test `a_copy_into_one_mip_needs_no_barrier_against_a_pass_on_another` is at line 2901. It clears mip 0 in a pass, copies into mip 1, asserts that `barrier_count()` did not change, and then checks both mips' texels.
  - The test discriminates: under the old `Sub::Whole` tracking, the copy would record a barrier inside the list. Under per-subresource tracking, mip 1's first use goes to the fix-ups instead.
  - `check_copy` refuses views, so `copy_sub` always sees a whole texture's info, and `split` gets the right mip and slice counts.
- **R2: applied.**
  - Line 154 states the ruling.
  - `compushady_device_create_texture` becomes a call to `compushady_device_create_texture2` with `mutable_format: 0` (lines 4907–4911).
  - `compushady_device_create_sampler` becomes a wrapper around `compushady_device_create_sampler2` (line 4979).
  - `CompushadyDepthTarget` gains `stencil_load` and `stencil_clear` in place (line 5131).
- **R3: applied.**
  - The C rule is at line 5131: "A zeroed `stencil_load` is therefore `Load`, and a `Load` or `Clear` on a depth-only target is an error". It is tested at line 4827.
  - In Task 19, the existing Python depth target passes 2, which is DontCare (line 5174).
  - In Task 20, the Python `_depth_target` defaults to `DONT_CARE` (line 5783).
  - In JS, `desc.depth.stencil === undefined` maps to `[2, 0]` (line 6321).
- **R4: applied.**
  - `compressed_round_trips` loops over `Format::ALL.iter().filter(|f| f.is_compressed())` and gates each format on `caps.copy` (line 3197).
  - It prints one `skipped:` line with the number of compressed formats left out.

### The split

- **Staged caps keep every commit green.**
  - The same two-clause filter (`format.is_planar() || format.has_stencil()`) appears in each (a) task: Vulkan at line 3495, D3D12 at 3899, Metal at 4174 and wgpu at 4420.
  - Each (b) task deletes `format.is_planar() ||` (lines 3684, 4040, 4308 and 4511). Each (c) task deletes the rest (lines 3764, 4113, 4359 and 4594).
  - Every new test checks `format_caps` or `Unsupported` before it uses a format. So in each (a) commit, NV12 and the depth-stencil formats skip; in each (b) commit, the depth-stencil formats skip.
  - The code that handles NV12 and depth-stencil before its caps turn on (`aspect` in Task 7, the NV12 arm of `format_caps`, the D3D12 planar branch) cannot be reached until then.
  - `D32_FLOAT` is a legacy format and has no stencil, so the filter leaves it alone (line 3419).
  - wgpu has no format for NV12 or D24S8, so those stay unsupported after Task 17 deletes its half of the filter.
- **Each task consumes what an earlier task produced.**
  - Vulkan: Task 7 produces `aspect`, `vk_family` and the `Logical::max_anisotropy` field (line 3479). Task 8 consumes the first two and Task 9 the third.
  - D3D12: Task 10 produces `dxgi_format`, `typeless`, `plane_srv_format`, `dsv_format` and `format_support` for Tasks 11 and 12.
  - Metal: Task 13 produces `mtl_format` for Task 14.
  - wgpu: Task 16 produces `wgpu_format` for Tasks 17 and 18.
  - Task 18 removes `mip_view` and `require_legacy_sampler` only after Tasks 9, 12 and 15 have replaced them on the other backends.
  - The `ResolvedCopy` fields that Task 5's `copy` reads (`dst_plane`, `src_plane`, and the rest) come from Task 2 (lines 768–770).
- **Every task ends with the full gate.** Tasks 1–22 each have one. Task 22 also keeps the logs and checks the skip list.

### `overlaps()` after the step 2 fix pass

The step 2 fix pass turns today's `match (a, b) { (Sub::Mip(x), Sub::Mip(y)) => x == y, _ => true }` (`render_pass.rs:204`) into an exhaustive match. The plan's Task 5 still fits:

- Task 5 renames `Sub::Mip` to `Sub::Sub` and keeps only two variants, `Whole` and `Sub(u32)` (line 2468).
- Line 2719 says "`overlaps` matches `(Sub::Sub(x), Sub::Sub(y)) => x == y`". That is a rename of the one arm that compares indices. The `Whole` arms keep returning true. The index now includes slice and plane, so `x == y` is still the right overlap test.
- Both callers, `OpenPass::add_uses` and `begin_render`'s twice-a-target check, keep the same signature. `begin_render` now compares lists of subresources pairwise (line 2667).

One thing to watch: an executor who rewrites the function from line 2719 alone could bring back `_ => true`. See N2.

### New Minor items

- **N1: Task 15's Consumes list omits `mtl_plane_format`.** Task 14 says it produces `mtl_plane_format` "for Task 15" (line 4250), but Task 15's Consumes line (line 4336) does not list it. Fix: add it.
- **N2: the wording of the `overlaps` step.** Change line 2719 to: "rename `Sub::Mip` to `Sub::Sub` in `overlaps`'s arms, and keep the match exhaustive (no `_` arm)". That matches the step 2 fix.
- **N3: out-of-range stencil values are handled inconsistently.**
  - In Python, `isinstance(True, int)` is true, so `stencil=True` silently clears to 1 (line 5788).
  - The wasm `depth()` clamps `stencil_value.min(255)` (line 6225), while C and Python reject values above 255.
  - Fix: reject `bool` in Python, and return a `JsError` above 255 in wasm.
- **N4: D3D12 `discard` covers only plane 0.** In `begin_render`, D3D12 `discard` passes `subresource(mip, slice, 0, ..)` (Task 5 Step 3), so for a depth-stencil target with `Load::DontCare` only the depth plane is discarded. The result is correct, but the stencil plane misses the discard. Fix: issue a second discard for plane 1 when the format has stencil, or leave it as is and add a note.
