# Review: Shader Compile Options plan vs. spec

- Plan: `docs/superpowers/plans/2026-11-29-shader-compile-options.md`
- Spec (binding): `docs/superpowers/specs/2026-11-28-shader-compile-options-design.md`
- Code checked: worktree `C:\Users\rober\compushady-cmdlist`, branch `render-passes` at `4b35de1`, read only.

**Counts:** Blocking 0, Important 4, Minor 19.

The plan covers the spec closely, and its Rust is sound against the real code. No finding stops Tasks 1–6 from being executed. Before execution:
- the user rules on the JS departure (I-1);
- the per-task gates are completed (I-2, I-3);
- Python's mirror of spec §6.4 is filled in (I-4).

---

## 1. Coverage (spec requirement → task)

| Spec | Task | Status |
|---|---|---|
| §3.1 `CompileOptions`, enums, builders, `IncludeResolver` | 2 | covered |
| §3.1 `IncludeDir`, `IncludeMap` | 3 | covered |
| §3.2 `hlsl_with` / `compile_hlsl_with` / `reflect_hlsl_with`, options owned by `Shader`, reflection under options | 2 | covered |
| §3.2 Metal RT libraries keep options | 4 | covered |
| §3.2 `spirv_env` overrides the automatic Vulkan 1.2 | 2 | covered |
| §3.3 `Diagnostic`, `Severity`, `Error::Shader`, failure table, at least one diagnostic | 1 | covered |
| §3.4 `shader_16bit`, Vulkan features at device creation, `Error::Unsupported` at pipeline creation | 5 | covered; the Unsupported path has no test (m-17) |
| §4 include handler, one per compile, `E_FAIL` without resolver, name, argument order, retry, debug flags | 1–3 | covered |
| §5 Python keywords, `ShaderError`, WGSL/GLSL raise it | 6 | covered |
| §5 C struct, `_with`, code 12, getters, `_raise` | 6 | covered |
| §5 JS `hlsl(source, entry, profile, options)` | 7 | **not covered**: departure (I-1) |
| §6.1–6.7 | 1, 2, 3, 5 | covered |
| §6.8 Python mirrors 1, 2, 4, 5 | 6 | **6.4 only partly mirrored** (I-4); 6.1 can't be mirrored (Python has no lazy `Shader`), which is acceptable |
| §6.8 C | 6 | covered |
| §6.8 JS defines/includes/diagnostics | 7 | diagnostics only (I-1) |
| §7 compatibility | 1, 2, 4, 8 | covered; the blob test is tautological (m-10) |
| §8 backends | 5 | covered; see m-15 on `VK_KHR_shader_non_semantic_info` |

## 2. The six resolved ambiguities

| Resolution | Verdict |
|---|---|
| JS gets WGSL/GLSL diagnostics only | **A departure the user must rule on** (I-1). Spec §5 and §6.8 explicitly ask for a JS `hlsl()` with options and tests for defines and includes. The constraint is real: `compushady-wasm` depends on compushady with only `["wgpu", "naga"]`, and `js/README.md` says DXC doesn't run in browsers. But the spec is approved and binding, so the plan can't make this call on its own. |
| Source name passed as DXC's positional argument | **Allowed.** `IDxcCompiler3::Compile` has no name parameter. The positional input file is how DXC receives the source name (`DxcOpts.InputFile`, default `hlsl.hlsl`), so this is exactly spec §4's "source file name argument". There is one edge case (m-19). |
| Metal RT library blobs carry options as text lines | **Allowed.** The spec fixes the outcome (the rewrite sees the same options), not the mechanism. The blob stays byte-identical for defaults, and C and Python already pass it as bytes. Two side effects (m-12): a library with includes now runs a DXC probe compile at `compile_hlsl_with(Msl, lib_*)` time, so errors surface earlier; and the include snapshot is taken from the bare library, not from the emulation program. |
| 16-bit use detected from the blob | **Allowed, with one edge case** (m-4). Spec §3.4 says "a shader built with `enable_16bit_types`". Detecting from the blob also catches precompiled blobs, which is better. The difference: a shader built with the flag that uses no 16-bit type is accepted on a device without `shader_16bit`. The user should know; there's nothing to fix unless they want the stricter reading. |
| Error code 12 | **Allowed.** Spec §5 states 12 verbatim, so this isn't an ambiguity. The note about step 3 claiming 12 is a sensible guard. |
| Missing-DXC tests run in child processes | **Allowed.** Spec §6.5 states the condition, not the harness. DXC loads once per process (`static DXC: OnceLock`), so a child process is the only correct way. |

Other departures the plan made without listing them among the six:
- `__FILE__` keeps DXC's `hlsl.hlsl` when there's no `name` (m-1). Spec §3.1 says `"<source>"`, but §7 forbids new arguments, so the spec contradicts itself. The plan's choice is reasonable; the user should confirm it.
- A semantic error stands in for spec §6.4's "syntax error" (m-6). Allowed.
- The ray-tracing test loops over `BackendKind::available()` instead of `devices()` (m-5).

## 3. API reality (symbols spot-checked against the code)

Checked and correct (24):
- **DXC:**
  - `dxc.rs`: `fn compile(source, entry_point, target, output, extra_args)`, `fn compile_with(..., optional)`, the `status < 0` block, the retry match on `"Unknown argument"`, `lib_names`, `iunknown_slots()`, `Com::method`, `blob_bytes`, `DxcOutput::{Dxil, Spirv, SpirvInferredFormats}`, `CreateInstance`, `wide`/`WChar`.
  - The `Compile` call passes `std::ptr::null_mut()` as the include handler (5th argument).
- **Error:** `Error` derives `Clone, PartialEq, Eq` and has `Compiler(String)`, so `Diagnostic` must derive `Eq`, and the plan does.
- **Shaders module:**
  - `shaders/mod.rs`: `Source` with `PartialEq, Eq` (dropping them is safe, since nothing outside compares `Source`), `Shader { source, cache, reflection }`, `compile_hlsl`, its `lib_` arm, `from_module`'s DXIL arm.
  - `lib.rs` has `pub use shaders::{Shader, ShaderSource};`.
- **naga 30.0.2:** `wgsl::ParseError::{message, location, emit_to_string}`, `glsl::ParseErrors { errors }`, `glsl::Error { kind, meta }` with `location(source)`, `ErrorKind: Display` (thiserror), `naga::SourceLocation { line_number, line_position }`.
  - The spv-in front end supports `Float16`, `StorageBuffer16BitAccess` and `NonSemantic.Shader.DebugInfo.100`, and transposes `RowMajor` members.
- **C API:**
  - Error codes 1–11 with `COMPUSHADY_ERROR_COMPILER = 11`.
  - Helpers: `set_error`, `fail`, `guard`, `str_arg`, `shader_out`, `reflection_out`, `compushady_compile_hlsl`/`_wgsl` signatures, `compushady_reflect_hlsl`, `ShaderBinaryType::from_u32` (1 = SPIR-V; 99 fails before parsing, so the unit test's VALUE expectation holds).
  - `LAST_ERROR` is thread-local.
- **Python:**
  - `_native.py`: `_sig(name, argtypes, restype)`, `_cstr`, `_vp`, `_u32`, `_out`, `_create`, `_raise` with its `(7, 11)` branch, `compile_hlsl(source, entry_point, binary_type, target)`, `reflect` using `source[1:]`, `COMPUSHADY_NATIVE_LIB`.
  - `__init__.py`: `HeapException`, and no `collections` import (the plan adds one).
  - `hlsl.compile(source, entry_point="main", target=None, target_type=0)`.
- **Rust test helpers:** `devices()` idiom, `BackendKind::{from_name, available, name}`, `Device::{best, backend, info, capabilities, shader_binary_type}`, `Buffer = Resource`, `BufferDesc { size, stride, heap_type }`, `ComputeDesc { cbv, uav }`, `Resource::{upload, readback, copy_to}`, `Compute::dispatch(x, y, z, push)`, `Reflection::get`.
- **Ray tracing:** `RayTracerDesc { raygen, callable, uav }`, `RayTracer::dispatch_rays`, `Capabilities::raytracing_pipeline`.
  - `binding_lists` calls reflection only when bindings are named, so `compile_count() == 1` in the `defines` test holds.
- **Capabilities:** derives `Default`; `dual_source_blending` is the last field.
- **D3D12:** `sm_ok`, `shader_model` (queried at 6_6), the `options5` query, the `Logical { ... }` literal; `D3D_SHADER_MODEL_*` and `OPTIONS4` come from the `Direct3D12::*` glob.
- **wgpu:** `capabilities()` uses `self.adapter.features()`; `wanted` includes `SHADER_F16`; `Backends::from_env()` honours `WGPU_BACKEND`; `parse_module` doesn't use `naga_compile::parse_spirv`.
- **Metal:** `MetalCompute::new` and `rasterizer.rs` `fn function(gpu, blob, stage)` both call `newLibraryWithSource_options_error` and today map failures to `Error::Value`.
- **`rt_emulation.rs`:** `LIBRARY_MARKER`, `library_blob(source, profile) -> ShaderBlob`, `parse_library_blob -> Option<(&str, &str)>`, `ENTRY`, `emulation_hlsl` writes `#line 1` (no file name, so the main name carries over, as the plan says), `compile_msl(source, profile, desc)`, the existing `signatures` test (so "4 pass" is right).
- **`raytracer.rs`:** `emulated_library`; `create_raytracer`'s non-Metal `library.blob_for(...)`.
- **`rasterizer.rs`:** `build_rasterizer(stages: &[&dyn ShaderSource])` with `stages.iter().map(|s| s.blob_for(...))`, so `self.pipeline_blob(*s)` type-checks with `?Sized`.
- **wasm:** `compile_wgsl`/`compile_glsl` return `Result<Shader, JsError>` through `js_err`. `js/compushady.js` `compiler()` passes exceptions through. `js/test/tests.js` has `test`/`assert`, and its `errors` test pattern still matches.
- **Build:** `dxc-download` puts DXC in `<target>/<profile>/.compushady-dxc/v1.9.2609/<platform>/`, as the plan says. Rust 1.88 covers `is_none_or`.

Mismatches:
1. **Vulkan `fn logical`** (plan lines 65 and 2250): the device is built in `unsafe fn create_logical`; `fn logical` is the `OnceLock` getter (m-7).
2. **`fn fail_shader`** exists (capi lib.rs). `shader_out` and `reflection_out` use it, not `fail`. The plan never mentions it (plan line 2542). It still works, because `fail_shader`'s fallback arm calls `fail` (m-8).
3. **`c_void` is not imported at the top of the C API crate** (only inside a function). The new `CompushadyIncludeCallback`, `CompushadyIncludeFree` and `include_user` use bare `c_void` (plan lines 2405–2414, 2617), which won't compile (m-9).
4. **`run_tests.bat`, `run_tests.sh` and `run_tests_mac.sh` are at the repo root**, not in `test/` (plan line 43).
   - `run_tests.sh` runs only Vulkan; `run_tests_mac.sh` runs Metal and Vulkan; `run_tests.bat` runs D3D12 and Vulkan.
   - So no script runs Python on wgpu (part of I-2).
5. **`handles(...)`** takes `*const *const T` and returns object references. It doesn't fit arrays of structs, so the new `array_arg` is needed. The plan hedges correctly (line 2695); this is not a defect.

## 4. Tests

- Every expected value was traced from its input:
  - lines and columns of `BROKEN` (7:5), `#line` (override.hlsl:3:5) and `lib/bad.hlsl` (3:12);
  - the `row_major` vectors (0,1,2,3 vs 0,4,8,12);
  - `0x3E00_3800`, 231, 105, the SPIR-V header words, the 28-byte `NonSemantic.Shader.DebugInfo` scan, the DXIL part table offsets 28/32;
  - the SFI0 flag `0x40000`, the WGSL column (13), and the `parse_clang` unit expectations, including the reordered include chain.

  All are consistent.
- Every test asserts something. `hlsl_version` and `explicit_spirv_env_on_ray_queries` assert through `shader_error()`'s panic.
- Weak or wrong spots: m-10 (a tautological blob test), m-11 (a wrong "may pass" claim), m-17 (the Unsupported path has no test), and I-4 (Python §6.4).

## 5. Internal consistency

- Interfaces line up across tasks:
  - `dxc_file`, `shader_error`, `parse_clang` (Task 1) → Task 2;
  - `compile_with_options` (Task 2), renamed `compile_recording` plus a wrapper (Task 3) → Task 4;
  - `is_default` (Task 2) → Task 4;
  - `uses_16bit_types` (Task 5) → `pipeline_blob`;
  - `cs::Severity` and the `cs::shaders::Include*` re-exports → Tasks 6 and 7.
- Files touched by several tasks (`raytracer.rs` in 4 and 5, `shaders/mod.rs` in 1–5) are edited in order, and each commit lists its files.
- Elided bodies are the only placeholders (m-14).

## 6. Gates

Only Task 8 has the full matrix. The earlier tasks fall short (I-2, I-3).

---

## Findings

### Blocking

None.

### Important

**I-1. The JS front end departs from the binding spec** (plan lines 69, 3142–3246, 3317; spec §5 JS bullet, §6.8).
- The spec requires `hlsl(source, entry, profile, options)` in JS, plus tests for defines and includes.
- The plan delivers only `diagnostics` on WGSL and GLSL errors, because the wasm build has no DXC.
- The constraint is real, but the plan isn't entitled to override an approved spec.
- *Fix:* get the user's ruling before Task 7. Either amend spec §5/§6.8 to "JS: diagnostics on WGSL/GLSL errors; HLSL options when DXC runs in wasm", or scope DXC-in-wasm as its own step.

**I-2. The per-task gates don't cover the required platform and suite matrix** (plan lines 597–602, 1432–1434, 1826–1832, 2130–2135, 2375–2377, 3122–3131, 3271–3285).
- Task 1: Windows Rust; Mac Metal only. No Linux, no Mac Vulkan/wgpu, no Python after the change.
- Task 2: Windows only.
- Task 3: Linux and Mac run only `--test compile_options --test diagnostics --lib`; no full suites, no Python.
- Task 4:
  - no Linux;
  - no Python, even though `test_raytracing.py` on Metal goes through the changed `library_blob`;
  - no Mac per-backend run.
- Task 5: Linux and Mac run only `compile_options --lib`; no Python.
- Task 6: Python and C run on Windows only, though this is the task that adds the ctypes struct whose layout must match on Linux/macOS.
- Task 8:
  - Linux Python covers Vulkan only (`run_tests.sh`); Mac Python covers Metal and Vulkan only (`run_tests_mac.sh`); wgpu Python never runs off Windows;
  - `cargo build -p compushady-capi` appears only as `--release` builds, and only in Tasks 1 (baseline), 6 and 8.
- *Fix:* give each task one gate block:
  - Windows: `for b in d3d12 vulkan wgpu` Rust, plus `WGPU_BACKEND=vulkan` wgpu, `cargo build -j 8 -p compushady-capi`, `cargo build -j 8 --release -p compushady-capi`, and Python per backend.
  - Linux: Rust `vulkan wgpu`, `cargo build -p compushady-capi`, and Python with `COMPUSHADY_BACKEND=vulkan` and `wgpu`.
  - Mac: Rust `metal vulkan wgpu`, the capi build, and Python on `metal vulkan wgpu`.
  
  A task may skip a platform only when it touches no code compiled there, and should say so. At minimum, Tasks 4–6 need Linux and Mac Python.

**I-3. Task 1 changes the C API but never builds it** (plan lines 386–391, 597–599).
- `Error::Shader` makes `fail`'s match non-exhaustive until the temporary arm is added.
- `cargo test -p compushady` doesn't compile `compushady-capi`, so a typo there would be committed unseen.
- The same goes for the no-`dxc` build: the wasm crate (`features = ["wgpu", "naga"]`) first builds in Task 7, although Tasks 1–5 add always-compiled modules (`diagnostics.rs`, `options.rs`).
- *Fix:* add `cargo build -j 8 -p compushady-capi` and `cargo check -j 8 -p compushady-wasm --target wasm32-unknown-unknown` (or `cargo check -p compushady --no-default-features --features wgpu,naga`) to the gates of Tasks 1–5.

**I-4. Python mirrors spec §6.4 only partly** (plan lines 2838–2859; spec §6.8 "Python mirrors tests … 4").
- Python covers the named-file diagnostic and the WGSL error.
- It doesn't cover `#line` remapping, the include-chain `Note`, or `warnings_as_errors` failing a warning-only shader. These go through the new C struct and getters (`severity == 2`, `warnings_as_errors` field), so they aren't redundant with the Rust tests.
- *Fix:* add `test_line_directive`, `test_include_chain_note` (assert a `"note"` with file `"main.hlsl"`, line 1) and `test_warnings_as_errors` to `test/test_compile_options.py`, reusing the Rust sources.

### Minor

**m-1. `__FILE__` default** (lines 674–675, 3318; spec §3.1 vs §7).
- With no `name`, `__FILE__` stays `hlsl.hlsl`, not `"<source>"`. This resolves a conflict inside the spec in favour of §7's identical arguments.
- *Fix:* none in code; state it in the task report so the user can confirm it, or add a spec erratum.

**m-2. A `#line` with no file name inside the RT emulation** (line 2059).
- Errors in the prelude are reported as `<source>` lines that don't exist in the user's file.
- The epilogue continues numbering past the library's end.
- *Fix:* emit `#line 1 "<compushady prelude>"` before `PRELUDE` and `#line 1 "<epilogue>"` before the epilogue. These lines only appear when diagnostics are produced, so default blobs are unaffected. Or document it.

**m-3. Generated HLSL from WGSL/GLSL on D3D12** (line 1107).
- `from_module`'s DXIL arm goes through DXC, whose errors now map `hlsl.hlsl` to `"<source>"`. They point into naga's generated HLSL, not the user's WGSL.
- The spec's MSL row uses `"<msl>"` for exactly this reason.
- *Fix:* in that arm, map the file to `"<hlsl>"`, for example with a `compile_with_options` variant that takes a fallback name, and note it as a spec extension.

**m-4. Detecting 16-bit use from the blob** (lines 2290–2360, 3325).
- A blob built with `enable_16bit_types` that uses no 16-bit value is accepted on a device without `shader_16bit`.
- *Fix:* none; mention it in the Task 5 report (see §2).

**m-5. The ray-tracing test ignores `COMPUSHADY_TEST_BACKEND`** (line 2128; spec §6 "Tests that dispatch use `devices()`").
- This is consistent with the existing `raytracing.rs` tests, but contradicts the spec.
- *Fix:* use a local `devices()` in this one test and say why, or have the user accept the existing pattern.

**m-6. Spec §6.4 says "syntax error"; the test uses an undeclared identifier** (lines 404, 3322).
- Acceptable, since it pins the column.
- *Fix:* none; it's already listed among the plan's ambiguities.

**m-7. The Vulkan device is created in `create_logical`, not `logical`** (lines 65, 2250).
- *Fix:* rename the reference.

**m-8. `fail_shader` is not mentioned** (line 2542).
- *Fix:* add one sentence saying `shader_out`/`reflection_out` go through `fail_shader`, whose fallback calls `fail`. That keeps `fail_shader`'s `Compiler` arm, and an implementer won't add a second diagnostics store there.

**m-9. Missing `c_void` import** (lines 2405–2414, 2617).
- *Fix:* change the top import to `use std::ffi::{CStr, CString, c_char, c_void};`, and drop the test module's own `use std::ffi::c_void;`.

**m-10. `default_options_change_nothing` is tautological** (lines 1203–1215).
- After Task 2, `compile_hlsl` and `compile_hlsl_with(default)` run the same code, so equal blobs prove nothing about §7 ("same blobs as today").
- *Fix:*
  - in Task 1 Step 1, write the pre-change blobs to a fixture (or hash them) for one compute shader per binary type, and compare against it in Task 2;
  - or call this test a smoke test and rely on `default_options_add_no_arguments` plus an assertion that `compile_with` receives the same `args` vector.

**m-11. Wrong expectation in Task 3 Step 2** (line 1653).
- `missing_include` cannot pass before the handler exists: `lib/a.hlsl` itself isn't found, so the first diagnostic is at `<source>:1`.
- *Fix:* expect it to fail too.

**m-12. Metal library probe compile** (lines 2006–2011).
- It runs DXC at library-compile time (earlier errors; the probe compiles a different program from the emulation).
- If the prelude defines macros that the library tests with `#if` around an `#include`, the recorded set can differ from what the emulation compile asks for.
- *Fix:* document it in the `library_blob` doc comment. Optionally record the includes from the emulation compile instead, by keeping the resolver in a process-local cache keyed by blob hash, which would keep the probe out of the compile path.

**m-13. Dead-code warnings** (lines 379–381).
- `msl_error` is used only under `target_vendor = "apple"`.
- `parse_clang`, `normalize_include_path`, `option_args` and `SpirvEnv::dxc_name` are unused without the `dxc` feature, so every Windows/Linux build and the wasm build warn.
- *Fix:* add `#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]` on `msl_error`, and gate or allow the DXC-only helpers.

**m-14. Elided bodies** (lines 956–958, 993–997, 1097, 1801: `// ... unchanged pushes ...`, `// the body of Task 2's compile_with_options, unchanged`).
- They are unambiguous, but they are placeholders.
- *Fix:* acceptable as is; or list the exact lines to keep (the `optional` pushes for both outputs and their comments).

**m-15. SPIR-V debug info and `VK_KHR_shader_non_semantic_info`** (lines 921–931, 1325–1345).
- `-fspv-debug=vulkan-with-source` emits `SPV_KHR_non_semantic_info`, which needs that device extension (core in 1.3). The Vulkan backend doesn't enable it, so validation layers flag such pipelines. The test only compiles, so it isn't caught.
- *Fix:* enable the extension in `create_logical` when present (a small backend change beyond spec §8; flag it to the user), or document that `debug_info` SPIR-V is for capture tools only.

**m-16. `IncludeDir` refuses every path containing `:` or starting with `/`** (line 1482).
- An absolute main `name` (common when editors want absolute paths) makes DXC ask for absolute include paths, which `IncludeDir` then always refuses.
- *Fix:* when the path is absolute and lies under `root`, strip the prefix before the checks. Or document "use a relative `name` with `IncludeDir`".

**m-17. The `Error::Unsupported` path of spec §3.4 has no test** (lines 2196–2219).
- *Fix:* add a crate-internal unit test that runs `pipeline_blob`'s check against a fake `Capabilities { shader_16bit: false }`. That needs a small seam, for example a free function `check_16bit(blob, caps)`.

**m-18. Python can't query `shader_16bit`** (lines 2225–2288).
- Capabilities aren't exposed in the C API or Python at all. Python users can set `enable_16bit_types` but learn about the capability only through a `NotImplementedError` at pipeline creation.
- *Fix:* none required by the spec. Mention it as a follow-up.

**m-19. The positional name is parsed as an option if it starts with `-`** (lines 939–941).
- *Fix:* `option_args` rejects such a name with `Error::Value`, or prefixes `./`, which `normalize_include_path` strips again in diagnostics.

Smaller notes, not counted:
- Task 1 Step 3's title says the tests "fail where they should", while its expectation says they pass (lines 358, 394).
- `include_dir`'s temp directory isn't cleaned up when the test panics (line 1648).
- Python `include_dirs="path"` (a bare string) would be iterated character by character (line 3001); consider wrapping a `str` in a list.
