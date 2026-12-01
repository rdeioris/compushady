# Shader compile options and diagnostics

Status: approved by the user 2026-11-28. This is step 5 of the work that lets a full renderer (Sandtable) run on compushady, with its shaders moved to HLSL. It is independent of steps 1–4.

## 1. Problem

`shaders::hlsl(source, entry_point, profile)` holds only those three values. DXC runs with compushady's fixed arguments (`shaders/dxc.rs` `compile_with`):

- the binding shifts (`t+1024`, `u+2048`, `s+3072`) and `-fvk-use-dx-layout`;
- the descriptor-heap bindings;
- a Vulkan 1.2 SPIR-V target, picked automatically for ray queries and mesh shaders.

The `extra_args` parameter exists, but only compushady itself uses it. A program can't pass:

- defines (`-D`), or an include handler, so `#include` fails;
- an optimisation level or debug info;
- the HLSL version, or 16-bit types;
- the matrix layout, or warnings as errors.

Every compile failure comes back as one `Error::Compiler(String)`. That includes the DXC errors, naga's WGSL and GLSL errors, SPIRV-Cross failures, and a missing or unloadable DXC. C reports them as code 11, and Python as a `ValueError`.

Sandtable composes 46 WGSL files (`include_str!`) and builds variants by text replacement:

- `.replace("ST_GLASS_TLAS", tlas)` and `ST_LAYERS_VALUE`;
- shared code pasted in front (`fullscreen_shared()`).

Its render graph (`render/compose`) overrides slot functions in user passes. It renames the built-in `st_<slot>` to `st_builtin_<slot>`, appends the user's code, and reports errors at the user's own lines. In HLSL these become:

- defines, for the replacements;
- includes, for the shared code;
- `#line N "origin"` before the appended code, which DXC honours in its messages.

compushady needs to pass the first two through and hand the messages back in a form an editor can use.

## 2. Goal

- **`CompileOptions`** on HLSL shaders, covering:
  - defines and includes;
  - HLSL version and 16-bit types;
  - optimisation level and debug info;
  - warnings as errors and row-major matrices;
  - the main file's name;
  - an optional SPIR-V target.
- **The same options for every target.** They apply alike to DXIL, SPIR-V, MSL and GLSL; MSL and GLSL come from the same SPIR-V through SPIRV-Cross.
- **Structured errors.** A failed compile returns its diagnostics (file, line, column, severity, message), parsed from each compiler's output.
- **Every front end:** Rust, C, Python and JS.
- **Unchanged calls.** `shaders::hlsl(...)` and every other existing call compile exactly as today.

Not a goal: a disk cache of compiled shaders (the user's choice; applications can cache `ShaderBlob`s, which are plain data).

## 3. API

### 3.1 Options

```rust
#[derive(Clone, Default)]
pub struct CompileOptions {
    /// `-D NAME=VALUE`; an empty value is `-D NAME`.
    pub defines: Vec<(String, String)>,
    /// Resolves `#include`; `None` makes any `#include` a compile error, as today.
    pub includes: Option<Arc<dyn IncludeResolver>>,
    /// The main source's file name in diagnostics and `__FILE__`; default "<source>".
    pub name: Option<String>,
    /// `-HV`; 0 = DXC's default (2021).
    pub hlsl_version: u32,
    /// `-enable-16bit-types` (shader model 6.2+); see Capabilities::shader_16bit.
    pub enable_16bit_types: bool,
    /// `-O0`..`-O3`; default O3 (DXC's default).
    pub optimization: Optimization,
    /// DXIL: `-Zi -Qembed_debug`; SPIR-V: `-fspv-debug=vulkan-with-source`. MSL output has none.
    pub debug_info: bool,
    /// `-WX`.
    pub warnings_as_errors: bool,
    /// `-Zpr` (row-major matrices by default; DXC's default is column-major).
    pub row_major: bool,
    /// `-fspv-target-env`; `None` keeps today's choice (DXC's default, or Vulkan 1.2 for ray queries,
    /// ray tracing libraries and mesh shaders).
    pub spirv_env: Option<SpirvEnv>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Optimization { O0, O1, O2, #[default] O3 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpirvEnv { Vulkan1_1, Vulkan1_2, Vulkan1_3 }

pub trait IncludeResolver: Send + Sync {
    /// The text of the file at `path`, or `None` if there is none. `path` is the name in the
    /// `#include`, joined to the including file's directory by DXC and normalised by compushady
    /// (forward slashes, no `./`, `..` collapsed); it is also the file name diagnostics use.
    fn resolve(&self, path: &str) -> Option<String>;
}
```

compushady provides two resolvers:

```rust
/// Files under a directory on disk. A path that would leave the directory resolves to None.
pub struct IncludeDir { /* root */ }
impl IncludeDir { pub fn new(root: impl Into<PathBuf>) -> Self; }

/// Files in memory, typically from include_str!.
pub struct IncludeMap { /* path -> text */ }
impl IncludeMap {
    pub fn new<I: IntoIterator<Item = (S, T)>, S: Into<String>, T: Into<String>>(files: I) -> Self;
}
impl IncludeResolver for IncludeDir { .. }
impl IncludeResolver for IncludeMap { .. }
```

`CompileOptions` has builder methods: `define(name, value)`, `includes(resolver)`, `name(..)`, `hlsl_version(..)`, `enable_16bit_types()`, `optimization(..)`, `debug_info()`, `warnings_as_errors()`, `row_major()`, `spirv_env(..)`.

### 3.2 Shaders and eager compilation

```rust
pub fn hlsl_with(source: impl Into<String>, entry_point: &str, profile: &str, options: CompileOptions) -> Shader;
pub fn compile_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions,
                         binary_type: ShaderBinaryType) -> Result<ShaderBlob>;
pub fn reflect_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection>;

// unchanged; each is the `_with` form with CompileOptions::default()
pub fn hlsl(source: impl Into<String>, entry_point: &str, profile: &str) -> Shader;
pub fn compile_hlsl(..) -> Result<ShaderBlob>;
pub fn reflect_hlsl(..) -> Result<Reflection>;
```

- **The options belong to the `Shader`.** Its per-target cache and its reflection both come from the same options. Two shaders that differ only in their defines are two `Shader`s, compiled separately.
- **Reflection uses the options too.** HLSL reflection compiles to SPIR-V with the same options, so names behind an `#ifdef` reflect correctly.
- **Ray tracing libraries on Metal** are kept as HLSL and rewritten by the `RayTracer` (`rt_emulation`). The rewrite runs DXC with the same options, so defines and includes work there too.
- **The `spirv_env` override.** The automatic Vulkan 1.2 choice applies only when `spirv_env` is `None`. An explicit `Vulkan1_1` on a ray-query shader is passed as given, and DXC's error comes back as a diagnostic.

### 3.3 Diagnostics

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub file: Option<String>,   // None: the compiler gave no location
    pub line: u32,              // 1-based; 0 when unknown
    pub column: u32,            // 1-based; 0 when unknown
    pub severity: Severity,
    pub message: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity { Error, Warning, Note }

pub enum Error {
    // ... existing variants ...
    /// A shader failed to compile. `message` is the compiler's full output, as Error::Compiler had it.
    #[error("{message}")]
    Shader { message: String, diagnostics: Vec<Diagnostic> },
}
```

**Which failures use which variant:**

| Failure | Variant | Diagnostics come from |
|---|---|---|
| DXC rejects the source | `Error::Shader` | DXC's `file:line:col: error: message` lines. Each one's source excerpt and caret lines are dropped from `diagnostics` but kept in `message`. Notes (`note: in file included from ...`) are kept as `Severity::Note`. |
| naga rejects WGSL or GLSL | `Error::Shader` | naga's spans, turned into line and column against the source |
| SPIRV-Cross fails | `Error::Shader` | one diagnostic with no location |
| The Metal driver rejects generated MSL | `Error::Shader` | its `program_source:L:C:` lines, with file `"<msl>"`, because they point into generated MSL |
| DXC is missing, can't be loaded, or can't create a compiler instance | `Error::Compiler` | — (this is a broken install, not a broken shader) |

`Error::Shader` always has at least one diagnostic. When parsing finds none, the whole output becomes one `Severity::Error` diagnostic with no location.

Warnings from a successful compile aren't reported (§9).

### 3.4 Capability

`Capabilities::shader_16bit: bool` says whether the device runs shaders built with `enable_16bit_types`:
- D3D12: `Native16BitShaderOpsSupported`.
- Vulkan: `shaderFloat16`, `shaderInt16` and `storageBuffer16BitAccess`, which are enabled at device creation when present.
- Metal: always true.
- wgpu: `SHADER_F16`.

Compiling doesn't need the capability; creating a pipeline from such a shader on a device without it is an `Error::Unsupported`.

## 4. DXC integration

- **Includes** go through an `IDxcIncludeHandler` implemented in Rust (`shaders/dxc.rs`). Its `LoadSource` normalises the path, calls the resolver, and returns the text as a UTF-8 blob.
  - Each compile gets a handler of its own, so concurrent compiles don't share state.
  - With no resolver, the handler returns `E_FAIL`, which DXC reports as "file not found" at the `#include`, as today.
- **The main file name.** `name` is passed as the source file name argument of `IDxcCompiler3::Compile`, with `-I` left empty. DXC resolves includes relative to that name's directory, so `name = "passes/lights.hlsl"` makes `#include "common.hlsl"` resolve to `passes/common.hlsl`.
- **Order of arguments.** The options are appended after compushady's own arguments, in a fixed order, so a compile is repeatable. The optional newer-DXC flags (`-fspv-use-unknown-image-format` and the heap bindings) keep their drop-and-retry handling.
- **`-Qembed_debug`** is passed only for DXIL. SPIR-V gets `-fspv-debug=vulkan-with-source` only when `spirv_env` (explicit or automatic) is Vulkan 1.2 or later. DXC needs that version for the extended debug info. With 1.1, SPIR-V gets plain `-Zi`, which carries line information only.

## 5. Front ends

- **Python.**
  - New keywords on `compushady.shaders.hlsl.compile(source, entry_point="main", target=None, ...)`: `defines` (dict or list of pairs), `include_dirs` (list of paths, tried in order), `includes` (dict of path to text, or a callable `path -> str | None`), `name`, `hlsl_version`, `enable_16bit_types`, `optimization`, `debug_info`, `warnings_as_errors`, `row_major`, `spirv_env` (`"vulkan1.1"`, `"vulkan1.2"` or `"vulkan1.3"`).
  - The default of each reproduces today's compile.
  - Compile failures raise a new `compushady.ShaderError`, a subclass of `ValueError`. Code that catches today's `ValueError` keeps working. It carries `.diagnostics`, a list of named tuples (`file`, `line`, `column`, `severity`, `message`).
  - The WGSL and GLSL compilers raise it too.
- **C.**
  - Options: `CompushadyCompileOptions` holds defines (array of name/value pairs), include directories, in-memory include files (path/text pairs), an include callback (`const char* (*)(const char* path, void* user)` plus a free callback), and the flags.
  - Compile: `compushady_compile_hlsl_with(source, entry_point, profile, binary_type, const CompushadyCompileOptions*, out_blob)`.
  - Errors: `Error::Shader` maps to a new code, `COMPUSHADY_ERROR_SHADER = 12`; `Error::Compiler` keeps code 11. The thread's last diagnostics are read with `compushady_last_diagnostic_count()` and `compushady_last_diagnostic(index, CompushadyDiagnostic* out)`. `compushady_last_error()` still returns the full message.
  - Python's `_raise` maps code 12 to `ShaderError`.
- **JS.** `hlsl(source, entry, profile, options)` takes the same options as an object, and the thrown error has `diagnostics`.

## 6. Testing

Every compile test runs for each binary type the platform builds:
- DXIL and SPIR-V on Windows;
- SPIR-V on Linux;
- MSL and SPIR-V on Mac.

Tests that dispatch use `devices()`.

1. **Defines.** A compute shader writes `VALUE` to a buffer.
   - Shaders built with `define("VALUE", "7")` and `define("VALUE", "9")` write 7 and 9.
   - An empty value defines the name for `#ifdef`.
   - Each shader compiles once per target (a `#[doc(hidden)]` compile counter).
2. **`IncludeMap`.**
   - `main` includes `lib/a.hlsl`, which includes `b.hlsl`; `b.hlsl` resolves as `lib/b.hlsl`, and the dispatch result shows all three.
   - A missing include is an `Error::Shader` whose first diagnostic is at the including line of `lib/a.hlsl`.
3. **`IncludeDir`.**
   - Files in a temporary directory resolve the same way.
   - `#include "../outside.hlsl"` resolves to nothing, even though the file exists, and gives a diagnostic.
4. **Diagnostics.**
   - A syntax error on line 7, column 5 of a file named `pass.hlsl` gives that file, line, column and `Severity::Error`.
   - After `#line 1 "override.hlsl"`, an error on the 3rd appended line is reported as `override.hlsl:3`.
   - An error inside an include also has a `Note` for the include chain.
   - With `warnings_as_errors`, a shader that only warns (an implicit truncation) fails, and without it the shader compiles.
   - A WGSL syntax error gives `Error::Shader` with naga's line and column.
5. **Error kinds.** With `COMPUSHADY_DXC_PATH` pointing to a missing library, HLSL compiles return `Error::Compiler` and not `Error::Shader`.
6. **Flags reach DXC.**
   - `hlsl_version: 2018` rejects a shader that uses a template function, and the default accepts it.
   - With `row_major`, a `float4x4` constant multiplied by a vector gives the row-major result.
   - `debug_info` makes the DXIL blob contain an embedded debug part (`ILDB`, found by scanning the container) and the SPIR-V contain `NonSemantic.Shader.DebugInfo`.
   - `optimization: O0` compiles and runs.
   - `spirv_env: Vulkan1_3` produces SPIR-V 1.6 (header version word).
   - `enable_16bit_types` compiles a `float16_t` buffer shader, and dispatches it where `shader_16bit` is true.
7. **Reflection under defines.** A resource declared only under `#ifdef USE_EXTRA` is in the reflection when the define is set, and not otherwise.
8. **Front ends.**
   - Python mirrors tests 1, 2 (dict and callable), 4 (with `ShaderError` caught as `ValueError`) and 5.
   - C covers the options struct, code 12 and the diagnostic getters.
   - JS covers defines, includes and `diagnostics`.

## 7. Compatibility

- **Unchanged:** `shaders::hlsl`, `compile_hlsl`, `reflect_hlsl` and the Python `compile()` with its current arguments produce the same blobs as today. Their arguments to DXC are identical when the options are the defaults.
- **Rust.** Compile failures move from `Error::Compiler` to the new `Error::Shader`. Code that matched `Error::Compiler(_)` to detect a bad shader must match `Error::Shader { .. }`. `Error::Compiler` stays, for a missing or broken DXC.
- **C.** Compile failures return code 12 instead of 11. The C API is already renamed in step 1 and not released, so this ships with it.
- **Python.** Compile failures raise `ShaderError`, a `ValueError` subclass, so existing `except ValueError` blocks still catch them.

## 8. Backends

Nothing changes in the backends except §3.4's capability and device-creation features. The `Shader` hands each backend a blob as today.

## 9. Out of scope

- A disk cache of compiled shaders (the user's choice).
- Reporting warnings from a successful compile.
- Specialization constants.
- Shader model 6.8 work graphs.
- Pre-built shader packages holding several binary types.
- Precompiled headers.
- Options for WGSL and GLSL. Those compilers stay as they are, apart from their errors becoming `Error::Shader`.

## Errata (2026-12-01)

- JS bindings are deferred entirely (user ruling 2026-11-29).
- `__FILE__` for a source without a name stays "hlsl.hlsl"; diagnostics still say "<source>" (user ruling 2026-11-29).
- DXC 1.9.2609 compiles ray queries even at Vulkan 1.0/1.1, so the explicit-spirv_env test checks the SPIR-V version word (1.3 for Vulkan1_1, 1.5 for Vulkan1_2 and the automatic pick) instead of expecting an error.
- The automatic Vulkan 1.2 pick also looks at loaded include files: a ray query only in an include triggers one recompile with Vulkan 1.2.
- Vulkan `shader_16bit` also requires and enables uniformAndStorageBuffer16BitAccess (DXC's default SPIR-V puts RW buffers in the Uniform storage class).
- Vulkan enables storagePushConstant16 and storageInputOutput16 when supported (not part of `shader_16bit`) and refuses SPIR-V declaring StoragePushConstant16/StorageInputOutput16 without them with `Error::Unsupported`. wgpu goes through naga, which this check doesn't cover; wgpu's SHADER_F16 covers float16 but not int16.
- D3D12's shader-model query asks for 6.6, so an old runtime that doesn't know 6.6 reports `shader_16bit` false even on a 6.2 device.
- A failed Metal library compile is now `Error::Shader` (was `Error::Value`; C code 12, Python `ShaderError`, which is still a `ValueError`).
- Metal ray-tracing library blobs refuse a source starting with the option marker line and a profile containing a newline (`Error::Value`).
- C and Python don't expose `Capabilities`; a 16-bit shader on a device without support fails at pipeline creation with an unsupported error.
- Metal ray tracing libraries need HLSL 2021 or later: the emulation compushady generates uses templates. A `lib_` compile for MSL with `hlsl_version` 1..2020 is refused with `Error::Unsupported` when it is compiled (and a hand-made blob carrying one when the RayTracer is created); the version is not raised silently. D3D12 and Vulkan compile such libraries as before.
- SPIR-V `debug_info` uses SPV_KHR_non_semantic_info. The instance asks for Vulkan 1.2, so the extension is never core for compushady: the Vulkan backend enables VK_KHR_shader_non_semantic_info wherever the device advertises it. A device without it gets the validation error (VUID-VkShaderModuleCreateInfo-pCode-08742); such pipelines are not refused.
- `CompushadyCompileOptions` has no size or version field: appending a field later breaks the ABI until the C API gets one.
- A `-fspv-target-env=` in the raw `dxc::compile_with_options` `extra_args` wins over `options.spirv_env`, and the SPIR-V debug flags follow it.
- An include that exists but isn't UTF-8 (an `IncludeDir` file, or C include-callback text) resolves to an `#error` line saying so, so the compile fails at the include with that message instead of "file not found".
- wgpu (naga's SPIR-V front end) takes neither SPIR-V debug info (`OpLine`) nor 16-bit stage IO (StorageInputOutput16): such pipelines fail on wgpu with `Error::Value` ("unable to parse SPIR-V for wgpu").
