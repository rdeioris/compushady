# Shader Compile Options Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give HLSL shaders `CompileOptions`: defines, includes, the main file name, HLSL version, 16-bit types, optimisation, debug info, warnings as errors, row-major matrices and the SPIR-V target. Turn every shader compile failure into a structured `Error::Shader` with diagnostics, add `Capabilities::shader_16bit`, and expose all of it in C and Python. JS is deferred (User rulings 2026-11-29).

**Architecture:**
- A new `shaders/diagnostics.rs` holds `Diagnostic`, `Severity` and the parsers:
  - clang-style output from DXC and from the Metal compiler;
  - naga spans.
- Every shader failure becomes `Error::Shader { message, diagnostics }`. `Error::Compiler` stays only for a missing or broken DXC.
- A new `shaders/options.rs` holds `CompileOptions`, the `IncludeResolver` trait and the two resolvers.
- `dxc.rs` turns the options into arguments appended after compushady's own, in a fixed order. It also implements `IDxcIncludeHandler` in Rust, one per compile.
- `Source::Hlsl` carries the options, so a `Shader`'s per-target cache and its reflection use them.
- Metal ray tracing libraries carry their options inside the library blob. The include files are recorded by a probe compile, since a resolver cannot be serialised.
- The C API gains an options struct, code 12 and thread-local diagnostics. Python builds that struct and raises `ShaderError`. JS is untouched; the wasm crate must still build.

**Tech Stack:** Rust 2024 (workspace `rust-version` 1.88), DXC 1.9.2609 loaded at run time through its COM ABI, naga 30, spirv-cross2 0.7, ash 0.38 (Vulkan), windows 0.62 (D3D12), objc2-metal 0.3 (Metal), wgpu 30, ctypes (Python).

**Spec:** `docs/superpowers/specs/2026-11-28-shader-compile-options-design.md`. Read it in full first; this plan argues from it and the spec is binding.

**Depends on:** nothing in steps 1–4 functionally (spec §0). It starts from `main` after step 2 (render passes) merges, so the C API already has the `compushady_` prefix and step 2's functions.

## Global Constraints

- **Worktree and git:**
  - Work in a worktree on branch `shader-compile-options`, cut from `main` after step 2 merges. The controller creates it; the default path is `C:\Users\rober\compushady-shaderopts`. Never touch `C:\Users\rober\compushady` (`main`, with the user's untracked files) or `C:\Users\rober\compushady-cmdlist` (another agent's work).
  - Commit by path: `git commit -m "<short message>" -- <paths>`. A new file needs `git add -- <path>` first.
  - Never a bare `git commit`, `git add -A` or `git stash`.
  - Short, human commit messages with no trailers.
  - Never run `cargo fmt` (it reformats whole files); keep the surrounding style by hand.
  - Ask before pushing.
- **Windows builds:** one cargo job at a time, `-j 8`, `CARGO_TARGET_DIR=R:/cs-shaderopts-target`. C: is nearly full; keep every target dir on R:.
- **GPU check (no lock file any more):** before any local GPU run, read `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits`. Run only with at least 2048 MiB free and under 30% utilisation. If it is busier, wait and check again. Run one GPU job at a time.
- **Platforms:** test on all three:
  - Windows: D3D12, Vulkan, wgpu (over DX12 and Vulkan; `WGPU_BACKEND=dx12` / `vulkan` picks the one wgpu uses).
  - Linux: `ssh 192.168.173.111`, Vulkan and wgpu; sources under `/var/tmp/roberto-br/compushady-shaderopts` (not the step 2/3 directories). Never WSL.
  - Mac: `ssh roberta@192.168.173.5`, Metal, Vulkan through MoltenVK, wgpu; sources under `~/compushady-shaderopts`.
  - Both the Rust suite (`crates/compushady/tests`, plus unit tests) and the Python suite (`test/`) run on every platform.
- **Copying sources:** `git -c core.autocrlf=false archive HEAD | ssh … "mkdir -p <dir> && tar -x -C <dir> && cd <dir> && find . -exec touch {} +"`. Without the touch, cargo reuses stale objects.
- **Running tests:**
  - Rust: per backend with `COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu`.
  - Python: from `test/` with `COMPUSHADY_BACKEND=…`.
    - The scripts `run_tests.bat` (D3D12, Vulkan), `run_tests.sh` (Vulkan) and `run_tests_mac.sh` (Metal, Vulkan) are at the repo root, not in `test/`. None of them runs wgpu, so the gate below calls `python -m unittest` directly for every backend.
    - Point Python at the build with `COMPUSHADY_NATIVE_LIB`:
      - Windows: `R:/cs-shaderopts-target/release/compushady_native.dll`;
      - Linux: `../target/release/libcompushady_native.so`;
      - Mac: `../target/release/libcompushady_native.dylib`.
    - If it then can't find DXC, set `COMPUSHADY_DXC_PATH` to the copy the `compushady` crate's build downloaded, under `<target>/debug/.compushady-dxc/v1.9.2609/<platform>/`.
- **The full gate.** Every task ends with this gate; its last step names it. A task may skip a platform only when it changes no code compiled there, and its gate step then says so. Write the per-backend counts into the task report and compare them with Task 1's baseline.
  - **W (Windows):** run the GPU check before each GPU line.

    ```bash
    export CARGO_TARGET_DIR=R:/cs-shaderopts-target
    for b in d3d12 vulkan; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked"; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_TEST_BACKEND=wgpu cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked"; done
    cargo test -j 8 -p compushady-capi
    cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    cd test
    for b in d3d12 vulkan; do COMPUSHADY_NATIVE_LIB=R:/cs-shaderopts-target/release/compushady_native.dll COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done
    for w in dx12 vulkan; do WGPU_BACKEND=$w COMPUSHADY_NATIVE_LIB=R:/cs-shaderopts-target/release/compushady_native.dll COMPUSHADY_BACKEND=wgpu PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done
    cd ..
    ```

  - **WASM (Windows, no DXC):** `cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm`. This is the cargo build that `node js/build.mjs` wraps; the wasm crate builds compushady with only `wgpu` and `naga`, so it catches code that assumes `dxc`. It must build with no new warnings. No JS file changes in this step, so `node js/build.mjs` and the JS tests are not part of the gate.
  - **L (Linux):** fresh `git archive` and touch into `/var/tmp/roberto-br/compushady-shaderopts`, then:

    ```bash
    for b in vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked"; done
    cargo test -j 8 -p compushady-capi && cargo build -j 8 -p compushady-capi && cargo build -j 8 --release -p compushady-capi
    cd test && for b in vulkan wgpu; do COMPUSHADY_NATIVE_LIB=../target/release/libcompushady_native.so COMPUSHADY_BACKEND=$b PYTHONPATH=../python python3 -m unittest 2>&1 | tail -3; done; cd ..
    ```

  - **M (Mac):** fresh `git archive` and touch into `~/compushady-shaderopts`, then the same as L with `for b in metal vulkan wgpu` for both Rust and Python, and `libcompushady_native.dylib`.
  - Before Task 6 the Python suite is a regression check only: shader failures still return code 11, and Python still raises `ValueError` for them.
- **Dependencies:** no new dependencies (the include-directory tests use `std::env::temp_dir()`, not `tempfile`).
- **Compatibility (spec §7):**
  - `shaders::hlsl`, `compile_hlsl`, `reflect_hlsl`, the C `compushady_compile_hlsl` and the Python `hlsl.compile(...)` with today's arguments pass DXC exactly today's arguments and produce the same blobs. `CompileOptions::default()` adds no argument, not even the main file name.
  - The existing Rust and Python suites must keep passing unchanged on every backend.
- **Constants:**
  - `COMPUSHADY_ERROR_SHADER = 12`. `COMPUSHADY_ERROR_COMPILER = 11` stays, for a missing or broken DXC.
  - Diagnostic severities in C are `0` error, `1` warning, `2` note. In Python they are `"error"`, `"warning"`, `"note"`.
  - With no `name`, the main file is called `"<source>"` in diagnostics. naga diagnostics with a location use `"<source>"` too, and Metal diagnostics use `"<msl>"`.
- **Lessons from executing the step 1 and step 2 plans:**
  - Find code by symbol (`fn compile_with`, `fn fail`, `def _raise`), never by line number. The line numbers in this plan are not given on purpose.
  - Use the real API names, and check every signature you cite against the code before writing a call. If this plan names something that doesn't exist, the code wins: adapt and say so in the task report.
  - Python follows the existing naming conventions: snake_case keywords, module-level constants, classes in `compushady/__init__.py`, ctypes declarations in `_native.py`.
  - Every test asserts only what its own input can produce. Don't weaken an assertion to make a test pass. If the input can't produce what the spec asks, stop and report.
  - Check how each backend gets its shader before assuming an option reaches it:
    - D3D12 gets DXIL from DXC.
    - Vulkan gets SPIR-V from DXC.
    - wgpu gets the same SPIR-V, parsed by naga's SPIR-V front end (`backend/wgpu/mod.rs` `parse_module`).
    - Metal gets MSL from SPIRV-Cross over DXC's SPIR-V (`DxcOutput::SpirvInferredFormats`). Its ray tracing libraries are rewritten HLSL (`rt_emulation`).
    - Defines, includes and `#line` are handled by DXC's preprocessor before any of this, so they behave the same everywhere.
- **Files shared with other steps:** the step 3 plan (formats, views and samplers) is being written in parallel and will touch some of the same files. Whichever lands second rebases; keep both sides.
  - `crates/compushady/src/types.rs` `Capabilities`: add `shader_16bit` after `dual_source_blending`. Step 3 may add fields there too.
  - Each backend's `capabilities()` and the Vulkan device creation `features2` chain (`backend/vulkan/mod.rs` `unsafe fn create_logical`; `fn logical` is only its `OnceLock` getter).
  - `crates/compushady-capi/src/lib.rs`: the error-code block, `fn fail`, new functions. Code 12 belongs to this step by spec §5. If the step 3 plan also claims a new code, it takes 13 or later; if it claims 12, stop and tell the controller.
  - `python/compushady/__init__.py` (exception classes near the top), `python/compushady/_native.py` (the `_sig` list and `_raise`).
  - `README.md` and `crates/compushady/README.md` (the shader sections).
- **User rulings 2026-11-29:**
  - **JS is deferred entirely.** This step changes no JS: no `diagnostics` on errors and no `hlsl()` with options. That departs from spec §5's JS bullet and §6.8's JS tests. The wasm crate still has to build without DXC, which the WASM gate checks. JS is listed under the follow-ups at the end.
  - **`__FILE__` without a `name` keeps DXC's default.** With `name: None`, DXC gets no extra argument, so `__FILE__` stays `"hlsl.hlsl"`; diagnostics show that file as `"<source>"` (`dxc_file`). That departs from spec §3.1, which says `"<source>"` for both. Spec §7's identical arguments win.

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/shaders/diagnostics.rs` (new) | `Diagnostic`, `Severity`, `shader_error` (always at least one diagnostic), `parse_clang` (DXC and Metal output), `msl_error`, `naga_diagnostic`, `normalize_include_path`, `SOURCE_NAME`. Pure, unit-tested. |
| `crates/compushady/src/shaders/options.rs` (new) | `CompileOptions` and builders, `Optimization`, `SpirvEnv`, `IncludeResolver`, `IncludeDir`, `IncludeMap`. Pure, unit-tested. |
| `crates/compushady/src/error.rs` | `Error::Shader { message, diagnostics }`. |
| `crates/compushady/src/shaders/dxc.rs` | `option_args` (pure, unit-tested), `compile_with_options`, `compile_recording`, the Rust `IDxcIncludeHandler`, diagnostics from DXC output, the drop-and-retry on `Error::Shader`. |
| `crates/compushady/src/shaders/mod.rs` | `Source::Hlsl.options`, `hlsl_with`, `compile_hlsl_with`, `reflect_hlsl_with`, the hidden compile counter, `ShaderBlob::uses_16bit_types`, re-exports. |
| `crates/compushady/src/shaders/naga_compile.rs`, `spirv_cross_compile.rs` | Their failures become `Error::Shader`. |
| `crates/compushady/src/shaders/rt_emulation.rs`, `crates/compushady/src/raytracer.rs` | Library blobs carry options; `compile_msl` uses them. |
| `crates/compushady/src/backend/metal/compute.rs`, `metal/rasterizer.rs` | MSL compile failures become `Error::Shader` with `"<msl>"` diagnostics. |
| `crates/compushady/src/types.rs`, `backend/{d3d12,vulkan,metal,wgpu}/mod.rs`, `lib.rs`, `rasterizer.rs` | `Capabilities::shader_16bit`, Vulkan 16-bit features, D3D12 OPTIONS4, `Device::pipeline_blob`. |
| `crates/compushady/tests/diagnostics.rs` (new), `tests/compile_options.rs` (new), `tests/raytracing.rs` | Rust tests (spec §6). |
| `crates/compushady/tests/default_blobs.rs` (new), `tests/fixtures/default-blobs/` (new) | Pre-change blobs frozen in Task 1 Step 1; spec §7 is checked against them. |
| `crates/compushady-capi/src/lib.rs` | `CompushadyCompileOptions`, `compushady_compile_hlsl_with`, `compushady_reflect_hlsl_with`, code 12, diagnostic getters, unit tests. |
| `python/compushady/_native.py`, `python/compushady/__init__.py`, `python/compushady/shaders/hlsl.py` | ctypes struct, `ShaderError`, `Diagnostic`, the new keywords. |
| `test/test_compile_options.py` (new) | Python tests (spec §6.8). |

---

### Task 1: `Error::Shader` and structured diagnostics (core)

Every shader compile failure becomes `Error::Shader` with parsed diagnostics. No options yet. The C API keeps returning code 11 for it until Task 6, so Python is unaffected in between.

**Files:**
- Create: `crates/compushady/src/shaders/diagnostics.rs`
- Modify: `crates/compushady/src/error.rs` (new variant)
- Modify: `crates/compushady/src/shaders/mod.rs` (`mod diagnostics;`, re-exports)
- Modify: `crates/compushady/src/lib.rs` (`pub use shaders::{Diagnostic, Severity}` beside `pub use shaders::{Shader, ShaderSource};`)
- Modify: `crates/compushady/src/shaders/dxc.rs` (`fn compile_with`'s failed status; `fn compile`'s retry match)
- Modify: `crates/compushady/src/shaders/naga_compile.rs`, `crates/compushady/src/shaders/spirv_cross_compile.rs` (every `Error::Compiler`)
- Modify: `crates/compushady/src/shaders/rt_emulation.rs` (`fn compile_msl`'s recursion match)
- Modify: `crates/compushady/src/backend/metal/compute.rs` (`newLibraryWithSource_options_error` in `MetalCompute::new`), `crates/compushady/src/backend/metal/rasterizer.rs` (`fn function`)
- Modify: `crates/compushady-capi/src/lib.rs` (`fn fail`: one temporary arm)
- Test: unit tests in `diagnostics.rs`; create `crates/compushady/tests/diagnostics.rs`
- Create (Step 1, before any change): `crates/compushady/tests/default_blobs.rs`, `crates/compushady/tests/fixtures/default-blobs/{spirv,dxil,msl}.bin`

**Interfaces:**
- Produces (public):

```rust
// crates/compushady/src/shaders/diagnostics.rs, re-exported as compushady::shaders::{Diagnostic, Severity}
// and compushady::{Diagnostic, Severity}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic { pub file: Option<String>, pub line: u32, pub column: u32, pub severity: Severity, pub message: String }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity { Error, Warning, Note }

// crates/compushady/src/error.rs
pub enum Error { /* existing */ #[error("{message}")] Shader { message: String, diagnostics: Vec<Diagnostic> } }
```

- Produces (crate-private, used by Tasks 2–5):

```rust
pub(crate) const SOURCE_NAME: &str = "<source>";
pub(crate) fn shader_error(message: impl Into<String>, diagnostics: Vec<Diagnostic>) -> Error;   // never an empty list
pub(crate) fn parse_clang(output: &str, map_file: &dyn Fn(&str) -> String) -> Vec<Diagnostic>;
pub(crate) fn msl_error(message: String) -> Error;                                               // Metal driver output
pub(crate) fn normalize_include_path(path: &str) -> String;                                      // '/' only, no "./", ".." collapsed
#[cfg(feature = "naga")] pub(crate) fn naga_diagnostic(message: String, location: Option<naga::SourceLocation>) -> Diagnostic;
// dxc.rs (private): const DXC_DEFAULT_NAME: &str = "hlsl.hlsl"; fn dxc_file(file: &str, named: bool) -> String;
```

- [ ] **Step 1: Baseline: the full gate, and today's blobs as fixtures**

Before changing anything, run the full gate (W, WASM, L, M; Global Constraints) on the untouched branch. It records the suite counts that every later task is compared with. Expected: everything passes. Write the per-platform, per-backend counts into the Task 1 report; known failures must be written down now, so later tasks aren't blamed for them. If the WASM build warns already, write down those warnings too.

Then freeze today's blobs, so spec §7 ("the same blobs as today") is checked against the real pre-change compiler rather than against itself. Create `crates/compushady/tests/default_blobs.rs`:

```rust
//! Spec §7: compiles without options give exactly the blobs compushady gave before compile
//! options existed. The fixtures were written by this test (COMPUSHADY_WRITE_BLOB_FIXTURES=1)
//! before any step 5 change, with DXC 1.9.2609.
use compushady::*;

const SHADER: &str = "RWStructuredBuffer<uint> output : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { output[id.x] = id.x * 3 + 1; }
";

/// The binary types this platform builds, with the fixture file of each.
fn fixtures() -> Vec<(ShaderBinaryType, &'static str)> {
    let mut types = vec![(ShaderBinaryType::Spirv, "spirv.bin")];
    if cfg!(windows) {
        types.push((ShaderBinaryType::Dxil, "dxil.bin"));
    }
    if cfg!(target_vendor = "apple") {
        types.push((ShaderBinaryType::Msl, "msl.bin"));
    }
    types
}

fn fixture_path(file: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("default-blobs").join(file)
}

#[test]
fn default_blobs_are_unchanged() {
    if !shaders::dxc::available() {
        return;
    }
    let write = std::env::var_os("COMPUSHADY_WRITE_BLOB_FIXTURES").is_some();
    for (t, file) in fixtures() {
        let code = shaders::compile_hlsl(SHADER, "main", "cs_6_0", t).unwrap().code;
        if write {
            std::fs::create_dir_all(fixture_path("")).unwrap();
            std::fs::write(fixture_path(file), &code).unwrap();
            continue;
        }
        let expected = std::fs::read(fixture_path(file)).unwrap_or_else(|e| panic!("{t:?}: fixture {file}: {e}"));
        assert!(code == expected, "{t:?}: the blob differs from the pre-change fixture {file}");
    }
}
```

Write the fixtures before any other change:
- On Windows: `COMPUSHADY_WRITE_BLOB_FIXTURES=1 CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test default_blobs` writes `spirv.bin` and `dxil.bin`.
- On the Mac: the same command writes `msl.bin`. Copy only that file back with `scp roberta@192.168.173.5:compushady-shaderopts/crates/compushady/tests/fixtures/default-blobs/msl.bin crates/compushady/tests/fixtures/default-blobs/`.
- Then run the test without the variable on Windows, Linux and the Mac. Expected: it passes everywhere. If Linux's SPIR-V differs from Windows', DXC isn't deterministic across hosts. Stop and report; don't keep per-host fixtures silently.

Commit the test and fixtures on their own, so later diffs show they never change:

```bash
git add -- crates/compushady/tests/default_blobs.rs crates/compushady/tests/fixtures/default-blobs
git commit -m "Freeze today's shader blobs as fixtures" -- crates/compushady/tests/default_blobs.rs crates/compushady/tests/fixtures/default-blobs
```

- [ ] **Step 2: Write `diagnostics.rs` with failing unit tests**

```rust
//! Structured compile errors (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §3.3).

use crate::Error;

/// The main source's file name in diagnostics when the caller gave none.
pub(crate) const SOURCE_NAME: &str = "<source>";

/// One message of a failed compile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// `None`: the compiler gave no location.
    pub file: Option<String>,
    /// 1-based; 0 when unknown.
    pub line: u32,
    /// 1-based; 0 when unknown.
    pub column: u32,
    pub severity: Severity,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

/// `Error::Shader`, with at least one diagnostic: when parsing found none, the whole output
/// becomes one error with no location.
pub(crate) fn shader_error(message: impl Into<String>, mut diagnostics: Vec<Diagnostic>) -> Error {
    let message = message.into();
    if diagnostics.is_empty() {
        diagnostics.push(Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message: message.clone() });
    }
    Error::Shader { message, diagnostics }
}

/// An include path as resolvers and diagnostics see it: forward slashes, no `.` or empty
/// segments, `..` collapsed (a leading `..` that would leave the root is kept, so resolvers
/// can refuse it).
pub(crate) fn normalize_include_path(path: &str) -> String {
    let path = path.replace('\\', "/");
    let absolute = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else if !absolute {
                    parts.push("..");
                }
            }
            p => parts.push(p),
        }
    }
    let joined = parts.join("/");
    if absolute { format!("/{joined}") } else { joined }
}

/// Clang-style output (DXC, the Metal compiler): `file:line:col: severity: message` lines become
/// diagnostics; source excerpts and caret lines are dropped (they stay in the full message).
/// `In file included from file:line:` lines become notes placed after the diagnostic they
/// introduce, so the first diagnostic is always the real error.
pub(crate) fn parse_clang(output: &str, map_file: &dyn Fn(&str) -> String) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let mut chain: Vec<Diagnostic> = Vec::new();
    for line in output.lines() {
        let include = line.strip_prefix("In file included from ").or_else(|| (!chain.is_empty()).then(|| line.trim_start().strip_prefix("from ")).flatten());
        if let Some(rest) = include {
            let rest = rest.trim_end().trim_end_matches([':', ',']);
            if let Some((file, number)) = rest.rsplit_once(':') {
                if let Ok(number) = number.parse::<u32>() {
                    let file = map_file(file);
                    chain.push(Diagnostic { message: format!("in file included from {file}:{number}"), file: Some(file), line: number, column: 0, severity: Severity::Note });
                    continue;
                }
            }
        }
        if let Some(d) = parse_clang_line(line, map_file) {
            let primary = d.severity != Severity::Note;
            out.push(d);
            if primary {
                out.append(&mut chain);
            }
        }
    }
    out.append(&mut chain);
    out
}

fn parse_clang_line(line: &str, map_file: &dyn Fn(&str) -> String) -> Option<Diagnostic> {
    const PREFIXES: [(&str, Severity); 4] =
        [("fatal error: ", Severity::Error), ("error: ", Severity::Error), ("warning: ", Severity::Warning), ("note: ", Severity::Note)];
    for (prefix, severity) in PREFIXES {
        if let Some(message) = line.strip_prefix(prefix) {
            return Some(Diagnostic { file: None, line: 0, column: 0, severity, message: message.trim().to_string() });
        }
    }
    let (pos, kind, severity) = PREFIXES
        .iter()
        .filter_map(|(prefix, severity)| {
            let kind = format!(": {prefix}");
            line.find(&kind).map(|p| (p, kind, *severity))
        })
        .min_by_key(|(p, ..)| *p)?;
    let location = &line[..pos];
    let message = line[pos + kind.len()..].trim().to_string();
    let mut parts = location.rsplitn(3, ':');
    let last = parts.next()?.parse::<u32>().ok()?;
    let middle = parts.next().and_then(|m| m.parse::<u32>().ok());
    let (file, number, column) = match (middle, parts.next()) {
        (Some(number), Some(file)) => (file, number, last),
        _ => (location.rsplit_once(':')?.0, last, 0),
    };
    Some(Diagnostic { file: Some(map_file(file)), line: number, column, severity, message })
}

/// The Metal compiler rejected MSL: its `program_source:L:C:` lines point into generated MSL.
pub(crate) fn msl_error(message: String) -> Error {
    let diagnostics = parse_clang(&message, &|file| if file == "program_source" { "<msl>".to_string() } else { normalize_include_path(file) });
    shader_error(message, diagnostics)
}

/// A naga front-end error: its span as line and column against the source.
#[cfg(feature = "naga")]
pub(crate) fn naga_diagnostic(message: String, location: Option<naga::SourceLocation>) -> Diagnostic {
    match location {
        Some(l) => Diagnostic { file: Some(SOURCE_NAME.to_string()), line: l.line_number, column: l.line_position, severity: Severity::Error, message },
        None => Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(output: &str) -> Vec<Diagnostic> {
        parse_clang(output, &|f| normalize_include_path(f))
    }

    #[test]
    fn dxc_output() {
        let out = "In file included from main.hlsl:1:\n./lib/bad.hlsl:3:12: error: use of undeclared identifier 'missing'\n    return missing;\n           ^\nmain.hlsl:9:5: warning: implicit truncation of vector type [-Wconversion]\n    float2 t = v;\n    ^\nmain.hlsl:12:1: note: candidate function\n";
        let d = parse(out);
        assert_eq!(d.len(), 4, "{d:#?}");
        assert_eq!(d[0], Diagnostic { file: Some("lib/bad.hlsl".into()), line: 3, column: 12, severity: Severity::Error, message: "use of undeclared identifier 'missing'".into() });
        assert_eq!(d[1], Diagnostic { file: Some("main.hlsl".into()), line: 1, column: 0, severity: Severity::Note, message: "in file included from main.hlsl:1".into() });
        assert_eq!((d[2].file.as_deref(), d[2].line, d[2].column, d[2].severity), (Some("main.hlsl"), 9, 5, Severity::Warning));
        assert_eq!((d[3].line, d[3].severity), (12, Severity::Note));
    }

    #[test]
    fn nested_include_chains() {
        let d = parse("In file included from a.hlsl:1:\n                 from b.hlsl:2:\nc.hlsl:3:4: error: x\n");
        assert_eq!(d.iter().map(|d| (d.file.clone().unwrap(), d.line, d.severity)).collect::<Vec<_>>(), vec![
            ("c.hlsl".to_string(), 3, Severity::Error),
            ("a.hlsl".to_string(), 1, Severity::Note),
            ("b.hlsl".to_string(), 2, Severity::Note),
        ]);
        let d = parse("In file included from a.hlsl:1:\nIn file included from b.hlsl:2:\nc.hlsl:3:4: error: x\n");
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].severity, Severity::Error);
    }

    #[test]
    fn windows_paths_and_fatal_errors() {
        let d = parse("C:\\work\\pass.hlsl:2:10: fatal error: 'x.hlsl' file not found\n#include \"x.hlsl\"\n         ^\n");
        assert_eq!(d, vec![Diagnostic { file: Some("C:/work/pass.hlsl".into()), line: 2, column: 10, severity: Severity::Error, message: "'x.hlsl' file not found".into() }]);
    }

    #[test]
    fn lines_without_a_location() {
        let d = parse("error: validation errors\nsomething else\nfile.hlsl:4: warning: no column\n");
        assert_eq!(d[0], Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message: "validation errors".into() });
        assert_eq!((d[1].file.as_deref(), d[1].line, d[1].column), (Some("file.hlsl"), 4, 0));
    }

    #[test]
    fn metal_output() {
        let Error::Shader { message, diagnostics } = msl_error("Compilation failed: \n\nprogram_source:3:5: error: use of undeclared identifier 'x'\n    x = 1;\n    ^\n".into()) else { panic!() };
        assert!(message.starts_with("Compilation failed"));
        assert_eq!((diagnostics[0].file.as_deref(), diagnostics[0].line, diagnostics[0].column), (Some("<msl>"), 3, 5));
    }

    #[test]
    fn shader_errors_always_have_a_diagnostic() {
        let Error::Shader { diagnostics, .. } = shader_error("SPIRV-Cross: boom", Vec::new()) else { panic!() };
        assert_eq!(diagnostics, vec![Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message: "SPIRV-Cross: boom".into() }]);
    }

    #[test]
    fn include_paths() {
        assert_eq!(normalize_include_path(".\\lib/./a.hlsl"), "lib/a.hlsl");
        assert_eq!(normalize_include_path("lib/../b.hlsl"), "b.hlsl");
        assert_eq!(normalize_include_path("../x.hlsl"), "../x.hlsl");
        assert_eq!(normalize_include_path("a/b/../../../x"), "../x");
        assert_eq!(normalize_include_path("/abs/./x"), "/abs/x");
        assert_eq!(normalize_include_path("/../x"), "/x");
    }
}
```

- [ ] **Step 3: Add the variant and the module, then run the unit tests**

Without `dxc` (the wasm build) and off Apple, some helpers are unused: `parse_clang` and `msl_error` serve only DXC and Metal. Put this as the first line of `diagnostics.rs`, after its module doc, so the WASM gate and the Windows/Linux builds stay warning-free:

```rust
#![cfg_attr(not(all(feature = "dxc", target_vendor = "apple")), allow(dead_code))]
```

`error.rs`, after `Compiler(String)` (and reword `Compiler`'s doc comment):

```rust
    /// DXC is missing, could not be loaded, or could not create a compiler instance (a broken
    /// install, not a broken shader).
    #[error("{0}")]
    Compiler(String),
    /// A shader failed to compile. `message` is the compiler's full output; `diagnostics` holds
    /// at least one entry.
    #[error("{message}")]
    Shader { message: String, diagnostics: Vec<crate::shaders::Diagnostic> },
```

`shaders/mod.rs`, after `mod reflect;`:

```rust
mod diagnostics;
pub use diagnostics::{Diagnostic, Severity};
#[allow(unused_imports)]
pub(crate) use diagnostics::{SOURCE_NAME, msl_error, normalize_include_path, shader_error};
#[cfg(feature = "naga")]
pub(crate) use diagnostics::naga_diagnostic;
```

`lib.rs`: `pub use shaders::{Diagnostic, Severity, Shader, ShaderSource};`.

`crates/compushady-capi/src/lib.rs`: `fn fail` matches `cs::Error` exhaustively, so the new variant breaks the C API build until it gets an arm. Add a temporary one (Task 6 replaces it):

```rust
        // Task 6 gives shader failures their own code (12); until then they keep 11.
        cs::Error::Shader { .. } => COMPUSHADY_ERROR_COMPILER,
```

Shader compiles reach `fail` through `fn fail_shader` (used by `shader_out` and `reflection_out`). Its `cs::Error::Compiler(m)` arm sets code 11 directly, and its fallback calls `fail`. So `Error::Shader` already lands on the arm above, and `fail_shader` needs no edit in this task. Don't add a second arm there.

Run, in this order:

```bash
CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib diagnostics
CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo build -j 8 -p compushady-capi
CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo build -j 8 --target wasm32-unknown-unknown -p compushady-wasm
```

Expected:
- The 7 unit tests pass. They exercise pure functions, so implementing the module in Step 2 makes them pass directly. If one fails, fix the parser, not the test: every expectation is what that exact input must give.
- The C API and the wasm crate build with no new warnings.

- [ ] **Step 4: Write the failing integration tests**

Create `crates/compushady/tests/diagnostics.rs`:

```rust
//! Structured compile errors (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §3.3, §6.4, §6.5).
use compushady::*;

/// The error is on line 7, column 5: `missing` is not declared.
const BROKEN: &str = "RWStructuredBuffer<uint> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = 1;
    missing = 2;
}
";

const VALID: &str = "RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = 1; }
";

const BROKEN_WGSL: &str = "@compute @workgroup_size(1)\nfn main() {\n    let x = ;\n}\n";
const BROKEN_GLSL: &str = "#version 450\nlayout(local_size_x = 1) in;\nvoid main() {\n    int x = ;\n}\n";

/// The binary types this platform builds (spec §6).
fn binary_types() -> Vec<ShaderBinaryType> {
    let mut types = vec![ShaderBinaryType::Spirv];
    if cfg!(windows) {
        types.push(ShaderBinaryType::Dxil);
    }
    if cfg!(target_vendor = "apple") {
        types.push(ShaderBinaryType::Msl);
    }
    types
}

#[test]
fn dxc_errors_are_structured() {
    if !shaders::dxc::available() {
        return;
    }
    for t in binary_types() {
        let Err(Error::Shader { message, diagnostics }) = shaders::compile_hlsl(BROKEN, "main", "cs_6_0", t) else {
            panic!("{t:?}: expected Error::Shader");
        };
        assert!(message.contains("missing"), "{t:?}: {message}");
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("<source>"), 7, 5, Severity::Error), "{t:?}: {message}");
        assert!(diagnostics.iter().all(|d| !d.message.trim_start().starts_with('^')), "{t:?}: caret lines leaked: {diagnostics:#?}");
    }
}

#[test]
fn wgsl_errors_are_structured() {
    let Err(Error::Shader { message, diagnostics }) = shaders::compile_wgsl(BROKEN_WGSL, "main", ShaderBinaryType::Spirv) else {
        panic!("expected Error::Shader");
    };
    let column = BROKEN_WGSL.lines().nth(2).unwrap().find(';').unwrap() as u32 + 1;
    let d = &diagnostics[0];
    assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("<source>"), 3, column, Severity::Error), "{message}");
}

#[test]
fn glsl_errors_are_structured() {
    let Err(Error::Shader { message, diagnostics }) = shaders::compile_glsl(BROKEN_GLSL, "main", ShaderBinaryType::Spirv) else {
        panic!("expected Error::Shader");
    };
    assert_eq!((diagnostics[0].line, diagnostics[0].severity), (4, Severity::Error), "{message}");
}

/// Spec §6.5: DXC is loaded once per process, so the missing library is tried in a child
/// process (this test binary, running only this test).
#[test]
fn missing_dxc_is_a_compiler_error() {
    if std::env::var_os("COMPUSHADY_TEST_MISSING_DXC").is_some() {
        let e = shaders::compile_hlsl(VALID, "main", "cs_6_0", ShaderBinaryType::Spirv).unwrap_err();
        assert!(matches!(e, Error::Compiler(_)), "{e:?}");
        return;
    }
    let missing = std::env::temp_dir().join("compushady-no-such-dir").join(if cfg!(windows) { "dxcompiler.dll" } else { "libdxcompiler.so" });
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["missing_dxc_is_a_compiler_error", "--exact", "--nocapture", "--test-threads=1"])
        .env("COMPUSHADY_TEST_MISSING_DXC", "1")
        .env("COMPUSHADY_DXC_PATH", &missing)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test diagnostics`
Expected: `dxc_errors_are_structured`, `wgsl_errors_are_structured` and `glsl_errors_are_structured` fail (they get `Error::Compiler`). `missing_dxc_is_a_compiler_error` passes already.

- [ ] **Step 5: Turn every shader failure into `Error::Shader`**

`dxc.rs`:
- `use super::diagnostics::{SOURCE_NAME, normalize_include_path, parse_clang, shader_error};`
- Add, near `lib_names`:

```rust
/// DXC's name for the main source when no file name is passed (diagnostics say `hlsl.hlsl`).
const DXC_DEFAULT_NAME: &str = "hlsl.hlsl";

/// A file name from DXC's output as diagnostics report it: normalized, and the unnamed main
/// source as `<source>`.
fn dxc_file(file: &str, named: bool) -> String {
    let file = normalize_include_path(file);
    if !named && file == DXC_DEFAULT_NAME { SOURCE_NAME.to_string() } else { file }
}
```

- In `fn compile_with`, the `if status < 0 { … }` block becomes:

```rust
        if status < 0 {
            let mut errors = std::ptr::null_mut();
            get_errors(result.0, &mut errors);
            let message = if errors.is_null() {
                format!("Unable to compile HLSL shader ({status:#x})")
            } else {
                String::from_utf8_lossy(&blob_bytes(&Com(errors))).trim_end_matches('\0').to_string()
            };
            let diagnostics = parse_clang(&message, &|f| dxc_file(f, false));
            return Err(shader_error(message, diagnostics));
        }
```

  Every other `Error::Compiler` in `dxc.rs` stays `Error::Compiler`: the library load, the compiler instance, a failing `Compile` HRESULT, "no output" and unsigned DXIL. They are install problems.
- In `fn compile`, the retry loop now matches the new variant:

```rust
        match compile_with(source, entry_point, target, output, extra_args, &flags) {
            Err(Error::Shader { message, diagnostics }) if message.starts_with("Unknown argument") => {
                let before = optional.len();
                optional.retain(|f| !message.contains(f[0]));
                if optional.len() == before {
                    return Err(Error::Shader { message, diagnostics });
                }
            }
            other => return other,
        }
```

`naga_compile.rs`: import `use crate::shaders::{naga_diagnostic, shader_error};`. Then:

```rust
pub fn parse_wgsl(source: &str) -> Result<Module> {
    naga::front::wgsl::parse_str(source)
        .map_err(|e| shader_error(e.emit_to_string(source), vec![naga_diagnostic(e.message().to_string(), e.location(source))]))
}

pub fn parse_glsl(source: &str) -> Result<Module> {
    let mut frontend = naga::front::glsl::Frontend::default();
    frontend.parse(&naga::front::glsl::Options::from(ShaderStage::Compute), source).map_err(|e| {
        let diagnostics = e.errors.iter().map(|err| naga_diagnostic(err.kind.to_string(), err.location(source))).collect();
        shader_error(e.emit_to_string(source), diagnostics)
    })
}
```

Every remaining `Error::Compiler(x)` in `naga_compile.rs` becomes `shader_error(x, Vec::new())`. That covers `parse_spirv`, `validate`, `any_entry`, `to_spirv`, `to_wgsl`, `hlsl_profile` and `to_hlsl`: each is "naga rejects the shader", with no location.

`spirv_cross_compile.rs`: `fn err` returns `crate::shaders::shader_error(format!("SPIRV-Cross: {e}"), Vec::new())`. Every other `Error::Compiler(x)` there becomes `crate::shaders::shader_error(x, Vec::new())`.

`rt_emulation.rs` `fn compile_msl`: the recursion mapping becomes

```rust
    .map_err(|e| match e {
        Error::Shader { message, .. } if message.contains("recursi") => Error::Unsupported(format!(
            "recursive TraceRay (a shader tracing rays with its own payload type) on Metal, where ray tracing pipelines are emulated: {message}"
        )),
        e => e,
    })?;
```

Metal (only compiled on the Mac; check it there in Step 7):
- `compute.rs`: the library error becomes `.map_err(|e| crate::shaders::msl_error(format!("unable to compile MSL: {}", e.localizedDescription())))?;`
- `rasterizer.rs` `fn function`: `.map_err(|e| crate::shaders::msl_error(format!("unable to compile the {stage} shader MSL: {}", e.localizedDescription())))?;`

Don't touch the wgpu backend's `parse_module`: its WGSL-blob errors stay `Error::Value`, because the spec's table covers `compushady::shaders`' compilers.

Check nothing was missed:

```bash
grep -rn "Error::Compiler" crates/compushady/src
```

Expected: only lines in `shaders/dxc.rs` (load, instance, HRESULT, no output, unsigned DXIL) and the `error.rs` definition.

- [ ] **Step 6: Run the tests**

```bash
CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test diagnostics --lib
```

Expected: all pass. If `dxc_errors_are_structured` reports a file other than `<source>`, print the raw `message`. DXC then uses a different default name: set `DXC_DEFAULT_NAME` to what it prints and say so in the report. If naga's column for `;` differs, print `message` (naga draws a caret at its span) and report it. Never change the expected column to a magic number.

- [ ] **Step 7: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). It covers the Rust suites on every backend, `compushady-capi` (tests, debug and release builds), the wasm build without DXC, and Python on every backend, wgpu included. Expected:
- the baseline counts plus the new tests;
- `default_blobs` still passes;
- Python unchanged (shader failures still raise `ValueError` through code 11);
- the Metal changes compile only on the Mac, where `dxc_errors_are_structured` also covers MSL.

- [ ] **Step 8: Commit**

```bash
git add -- crates/compushady/src/shaders/diagnostics.rs crates/compushady/tests/diagnostics.rs
git commit -m "Report shader compile failures as structured diagnostics" -- crates/compushady/src/shaders/diagnostics.rs crates/compushady/src/error.rs crates/compushady/src/shaders/mod.rs crates/compushady/src/lib.rs crates/compushady/src/shaders/dxc.rs crates/compushady/src/shaders/naga_compile.rs crates/compushady/src/shaders/spirv_cross_compile.rs crates/compushady/src/shaders/rt_emulation.rs crates/compushady/src/backend/metal/compute.rs crates/compushady/src/backend/metal/rasterizer.rs crates/compushady-capi/src/lib.rs crates/compushady/tests/diagnostics.rs
```

---

### Task 2: `CompileOptions` and the flags reaching DXC

Options, their arguments, the main file name, and the `Shader`/eager/reflection API. Includes come in Task 3: here `includes` exists but no handler reads it, so any `#include` still fails exactly as today.

**Files:**
- Create: `crates/compushady/src/shaders/options.rs`
- Modify: `crates/compushady/src/shaders/dxc.rs` (`option_args`, `compile_with_options`, `compile` becomes a wrapper, `compile_with` takes the options)
- Modify: `crates/compushady/src/shaders/mod.rs` (`Source::Hlsl.options`, `Shader.compiles`, `hlsl_with`, `compile_hlsl_with`, `reflect_hlsl_with`, re-exports)
- Test: unit tests in `dxc.rs`; create `crates/compushady/tests/compile_options.rs`; extend `crates/compushady/tests/default_blobs.rs`

**Interfaces:**
- Consumes: Task 1's `shader_error`, `parse_clang`, `dxc_file`, `SOURCE_NAME`.
- Produces (public, `compushady::shaders::…`):

```rust
#[derive(Clone, Default)] pub struct CompileOptions {
    pub defines: Vec<(String, String)>, pub includes: Option<Arc<dyn IncludeResolver>>, pub name: Option<String>,
    pub hlsl_version: u32, pub enable_16bit_types: bool, pub optimization: Optimization, pub debug_info: bool,
    pub warnings_as_errors: bool, pub row_major: bool, pub spirv_env: Option<SpirvEnv>,
}
impl CompileOptions {
    pub fn define(self, name: impl Into<String>, value: impl Into<String>) -> Self;
    pub fn includes(self, resolver: impl IncludeResolver + 'static) -> Self;
    pub fn name(self, name: impl Into<String>) -> Self;
    pub fn hlsl_version(self, version: u32) -> Self;
    pub fn enable_16bit_types(self) -> Self;
    pub fn optimization(self, level: Optimization) -> Self;
    pub fn debug_info(self) -> Self;
    pub fn warnings_as_errors(self) -> Self;
    pub fn row_major(self) -> Self;
    pub fn spirv_env(self, env: SpirvEnv) -> Self;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)] pub enum Optimization { O0, O1, O2, #[default] O3 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum SpirvEnv { Vulkan1_1, Vulkan1_2, Vulkan1_3 }
pub trait IncludeResolver: Send + Sync { fn resolve(&self, path: &str) -> Option<String>; }
impl<T: IncludeResolver + ?Sized> IncludeResolver for Arc<T> { .. }

pub fn hlsl_with(source: impl Into<String>, entry_point: &str, profile: &str, options: CompileOptions) -> Shader;
pub fn compile_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions, binary_type: ShaderBinaryType) -> Result<ShaderBlob>;
pub fn reflect_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection>;
impl Shader { #[doc(hidden)] pub fn compile_count(&self) -> usize; }
// dxc.rs
pub fn compile_with_options(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<Vec<u8>>;
```

- Produces (crate-private): `CompileOptions::is_default(&self) -> bool`, `SpirvEnv::dxc_name(self) -> &'static str`, `SpirvEnv::has_extended_debug_info(self) -> bool`, `dxc::option_args(options: &CompileOptions, output: DxcOutput, auto_env: Option<SpirvEnv>) -> Vec<String>`.

- [ ] **Step 1: Write `options.rs`**

```rust
//! Options of HLSL compiles (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §3.1).
// Without DXC (the wasm build) the DXC-facing helpers (`dxc_name`, `is_default`, ...) are unused.
#![cfg_attr(not(feature = "dxc"), allow(dead_code))]

use std::sync::Arc;

/// How DXC compiles an HLSL shader. The default reproduces compushady's compile without options:
/// DXC gets no extra argument.
#[derive(Clone, Default)]
pub struct CompileOptions {
    /// `-D NAME=VALUE`; an empty value is `-D NAME`.
    pub defines: Vec<(String, String)>,
    /// Resolves `#include`; `None` makes any `#include` a compile error, as before.
    pub includes: Option<Arc<dyn IncludeResolver>>,
    /// The main source's file name in diagnostics and `__FILE__`; includes resolve relative to
    /// its directory. `None`: diagnostics say "<source>" (and DXC gets no name, as before, so
    /// `__FILE__` is DXC's "hlsl.hlsl"; user ruling 2026-11-29). For `IncludeDir`, use a
    /// relative name: an absolute one makes DXC ask for absolute include paths, which
    /// `IncludeDir` refuses.
    pub name: Option<String>,
    /// `-HV`; 0 = DXC's default (2021).
    pub hlsl_version: u32,
    /// `-enable-16bit-types` (shader model 6.2+); see `Capabilities::shader_16bit`.
    pub enable_16bit_types: bool,
    /// `-O0`..`-O3`; default O3 (DXC's default).
    pub optimization: Optimization,
    /// DXIL: `-Zi -Qembed_debug`; SPIR-V: `-Zi`, plus `-fspv-debug=vulkan-with-source` when the
    /// SPIR-V target is Vulkan 1.2 or later. MSL and GLSL output carry none. The extended SPIR-V
    /// debug info uses SPV_KHR_non_semantic_info, which the Vulkan backend doesn't enable: it is
    /// meant for capture tools, and validation layers may flag such pipelines.
    pub debug_info: bool,
    /// `-WX`.
    pub warnings_as_errors: bool,
    /// `-Zpr` (row-major matrices by default; DXC's default is column-major).
    pub row_major: bool,
    /// `-fspv-target-env`; `None` keeps compushady's choice (DXC's default, or Vulkan 1.2 for ray
    /// queries, ray tracing libraries and mesh shaders).
    pub spirv_env: Option<SpirvEnv>,
}

impl std::fmt::Debug for CompileOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompileOptions")
            .field("defines", &self.defines)
            .field("includes", &self.includes.as_ref().map(|_| "<resolver>"))
            .field("name", &self.name)
            .field("hlsl_version", &self.hlsl_version)
            .field("enable_16bit_types", &self.enable_16bit_types)
            .field("optimization", &self.optimization)
            .field("debug_info", &self.debug_info)
            .field("warnings_as_errors", &self.warnings_as_errors)
            .field("row_major", &self.row_major)
            .field("spirv_env", &self.spirv_env)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Optimization {
    O0,
    O1,
    O2,
    #[default]
    O3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpirvEnv {
    Vulkan1_1,
    Vulkan1_2,
    Vulkan1_3,
}

impl SpirvEnv {
    pub(crate) fn dxc_name(self) -> &'static str {
        match self {
            Self::Vulkan1_1 => "vulkan1.1",
            Self::Vulkan1_2 => "vulkan1.2",
            Self::Vulkan1_3 => "vulkan1.3",
        }
    }

    /// DXC needs Vulkan 1.2 for `-fspv-debug=vulkan-with-source` (spec §4).
    pub(crate) fn has_extended_debug_info(self) -> bool {
        !matches!(self, Self::Vulkan1_1)
    }
}

/// Resolves `#include`s.
pub trait IncludeResolver: Send + Sync {
    /// The text of the file at `path`, or `None` if there is none. `path` is the name in the
    /// `#include`, joined to the including file's directory by DXC and normalised by compushady
    /// (forward slashes, no `./`, `..` collapsed); it is also the file name diagnostics use.
    fn resolve(&self, path: &str) -> Option<String>;
}

impl<T: IncludeResolver + ?Sized> IncludeResolver for Arc<T> {
    fn resolve(&self, path: &str) -> Option<String> {
        (**self).resolve(path)
    }
}

impl CompileOptions {
    pub fn define(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.defines.push((name.into(), value.into()));
        self
    }
    pub fn includes(mut self, resolver: impl IncludeResolver + 'static) -> Self {
        self.includes = Some(Arc::new(resolver));
        self
    }
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    pub fn hlsl_version(mut self, version: u32) -> Self {
        self.hlsl_version = version;
        self
    }
    pub fn enable_16bit_types(mut self) -> Self {
        self.enable_16bit_types = true;
        self
    }
    pub fn optimization(mut self, level: Optimization) -> Self {
        self.optimization = level;
        self
    }
    pub fn debug_info(mut self) -> Self {
        self.debug_info = true;
        self
    }
    pub fn warnings_as_errors(mut self) -> Self {
        self.warnings_as_errors = true;
        self
    }
    pub fn row_major(mut self) -> Self {
        self.row_major = true;
        self
    }
    pub fn spirv_env(mut self, env: SpirvEnv) -> Self {
        self.spirv_env = Some(env);
        self
    }

    /// Every field at its default: the compile is exactly the one without options.
    pub(crate) fn is_default(&self) -> bool {
        self.defines.is_empty()
            && self.includes.is_none()
            && self.name.is_none()
            && self.hlsl_version == 0
            && !self.enable_16bit_types
            && self.optimization == Optimization::O3
            && !self.debug_info
            && !self.warnings_as_errors
            && !self.row_major
            && self.spirv_env.is_none()
    }
}
```

In `shaders/mod.rs`, after the `diagnostics` lines:

```rust
mod options;
pub use options::{CompileOptions, IncludeResolver, Optimization, SpirvEnv};
```

- [ ] **Step 2: Write the failing `option_args` unit tests at the bottom of `dxc.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::{CompileOptions, Optimization, SpirvEnv};

    #[test]
    fn default_options_add_no_arguments() {
        for output in [DxcOutput::Dxil, DxcOutput::Spirv, DxcOutput::SpirvInferredFormats] {
            assert!(option_args(&CompileOptions::default(), output, None).is_empty());
            assert!(option_args(&CompileOptions::default(), output, Some(SpirvEnv::Vulkan1_2)).is_empty());
        }
    }

    #[test]
    fn arguments_in_their_fixed_order() {
        let o = CompileOptions::default()
            .define("A", "1")
            .define("B", "")
            .name("passes/x.hlsl")
            .hlsl_version(2018)
            .enable_16bit_types()
            .optimization(Optimization::O0)
            .debug_info()
            .warnings_as_errors()
            .row_major()
            .spirv_env(SpirvEnv::Vulkan1_3);
        assert_eq!(
            option_args(&o, DxcOutput::Spirv, None),
            ["-D", "A=1", "-D", "B", "-HV", "2018", "-enable-16bit-types", "-O0", "-fspv-target-env=vulkan1.3", "-Zi", "-fspv-debug=vulkan-with-source", "-WX", "-Zpr", "passes/x.hlsl"]
        );
        assert_eq!(
            option_args(&o, DxcOutput::Dxil, None),
            ["-D", "A=1", "-D", "B", "-HV", "2018", "-enable-16bit-types", "-O0", "-Zi", "-Qembed_debug", "-WX", "-Zpr", "passes/x.hlsl"]
        );
        // MSL and GLSL come from this SPIR-V through SPIRV-Cross: no debug info.
        assert_eq!(
            option_args(&o, DxcOutput::SpirvInferredFormats, None),
            ["-D", "A=1", "-D", "B", "-HV", "2018", "-enable-16bit-types", "-O0", "-fspv-target-env=vulkan1.3", "-WX", "-Zpr", "passes/x.hlsl"]
        );
    }

    #[test]
    fn names_that_look_like_options_stay_files() {
        assert_eq!(option_args(&CompileOptions::default().name("-WX.hlsl"), DxcOutput::Dxil, None), ["./-WX.hlsl"]);
    }

    #[test]
    fn spirv_debug_info_follows_the_target() {
        let o = CompileOptions::default().debug_info();
        assert_eq!(option_args(&o, DxcOutput::Spirv, None), ["-Zi"]);
        assert_eq!(option_args(&o, DxcOutput::Spirv, Some(SpirvEnv::Vulkan1_2)), ["-Zi", "-fspv-debug=vulkan-with-source"]);
        let explicit = o.clone().spirv_env(SpirvEnv::Vulkan1_1);
        assert_eq!(option_args(&explicit, DxcOutput::Spirv, Some(SpirvEnv::Vulkan1_2)), ["-fspv-target-env=vulkan1.1", "-Zi"]);
    }

    #[test]
    fn optimization_levels() {
        for (level, flag) in [(Optimization::O0, Some("-O0")), (Optimization::O1, Some("-O1")), (Optimization::O2, Some("-O2")), (Optimization::O3, None)] {
            let args = option_args(&CompileOptions::default().optimization(level), DxcOutput::Dxil, None);
            assert_eq!(args.first().map(String::as_str), flag);
        }
    }
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib dxc::tests`
Expected: compile error, `option_args` not found.

- [ ] **Step 3: Implement `option_args`, `compile_with_options` and the new `compile_with`**

In `dxc.rs`: `use super::options::{CompileOptions, Optimization, SpirvEnv};`.

```rust
/// The DXC arguments of `options`, appended after compushady's own in this fixed order (spec
/// §4): defines, `-HV`, 16-bit types, optimisation, SPIR-V target, debug info, `-WX`, `-Zpr`,
/// then the main file name (a positional argument). Empty for the defaults. `auto_env` is the
/// SPIR-V target `compile_with_options` picked by itself, used when `options.spirv_env` is `None`.
pub(crate) fn option_args(options: &CompileOptions, output: DxcOutput, auto_env: Option<SpirvEnv>) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    for (name, value) in &options.defines {
        args.push("-D".into());
        args.push(if value.is_empty() { name.clone() } else { format!("{name}={value}") });
    }
    if options.hlsl_version != 0 {
        args.push("-HV".into());
        args.push(options.hlsl_version.to_string());
    }
    if options.enable_16bit_types {
        args.push("-enable-16bit-types".into());
    }
    match options.optimization {
        Optimization::O0 => args.push("-O0".into()),
        Optimization::O1 => args.push("-O1".into()),
        Optimization::O2 => args.push("-O2".into()),
        Optimization::O3 => {}
    }
    if output != DxcOutput::Dxil {
        if let Some(env) = options.spirv_env {
            args.push(format!("-fspv-target-env={}", env.dxc_name()));
        }
    }
    if options.debug_info {
        match output {
            DxcOutput::Dxil => args.extend(["-Zi".to_string(), "-Qembed_debug".to_string()]),
            DxcOutput::Spirv => {
                args.push("-Zi".into());
                if options.spirv_env.or(auto_env).is_some_and(SpirvEnv::has_extended_debug_info) {
                    args.push("-fspv-debug=vulkan-with-source".into());
                }
            }
            DxcOutput::SpirvInferredFormats => {}
        }
    }
    if options.warnings_as_errors {
        args.push("-WX".into());
    }
    if options.row_major {
        args.push("-Zpr".into());
    }
    // With no name, no argument (spec §7), so `__FILE__` is DXC's "hlsl.hlsl" (user ruling 2026-11-29).
    if let Some(name) = &options.name {
        // A name starting with '-' would be read as an option; "./" keeps it a file, and
        // diagnostics strip it again (`normalize_include_path`).
        args.push(if name.starts_with('-') { format!("./{name}") } else { name.clone() });
    }
    args
}
```

`compile` keeps its signature (it's public) and becomes:

```rust
/// Compile HLSL with DXC. `target` is a profile such as `cs_6_0`.
pub fn compile(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str]) -> Result<Vec<u8>> {
    compile_with_options(source, entry_point, target, output, extra_args, &CompileOptions::default())
}

/// [`compile`] with [`CompileOptions`].
pub fn compile_with_options(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<Vec<u8>> {
    // (the `optional` list exactly as in the old `compile`)
    let mut optional: Vec<&[&str]> = Vec::new();
    // ... unchanged pushes for SpirvInferredFormats and Spirv ...
    let ray_query = output != DxcOutput::Dxil
        && (target.starts_with("lib_") || source.contains("RayQuery") || source.contains("RaytracingAccelerationStructure"));
    let mesh = output != DxcOutput::Dxil && (target.starts_with("ms_") || target.starts_with("as_"));
    let mut extra: Vec<&str> = extra_args.to_vec();
    // The automatic Vulkan 1.2 applies only when the caller chose no target (spec §3.2).
    let auto = (ray_query || mesh) && options.spirv_env.is_none() && !extra.iter().any(|a| a.starts_with("-fspv-target-env"));
    if auto {
        extra.push("-fspv-target-env=vulkan1.2");
    }
    let tail = option_args(options, output, auto.then_some(SpirvEnv::Vulkan1_2));
    let extra_args = &extra[..];
    loop {
        let flags: Vec<&str> = optional.iter().flat_map(|f| f.iter().copied()).collect();
        match compile_with(source, entry_point, target, output, extra_args, &flags, options, &tail) {
            Err(Error::Shader { message, diagnostics }) if message.starts_with("Unknown argument") => {
                let before = optional.len();
                optional.retain(|f| !message.contains(f[0]));
                if optional.len() == before {
                    return Err(Error::Shader { message, diagnostics });
                }
            }
            other => return other,
        }
    }
}
```

Move the comments of the old `compile` (on the optional flags, ray queries and mesh shaders) along with their code; don't drop them.

`compile_with` gains two parameters. After the existing `args.extend(extra_args…)` line, append the tail. In the failed-status block, use the name:

```rust
#[allow(clippy::too_many_arguments)]
fn compile_with(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], optional: &[&str], options: &CompileOptions, tail: &[String]) -> Result<Vec<u8>> {
    // ...
        args.extend(optional.iter().map(|s| s.to_string()));
        args.extend(extra_args.iter().map(|s| s.to_string()));
        args.extend(tail.iter().cloned());
    // ...
            let diagnostics = parse_clang(&message, &|f| dxc_file(f, options.name.is_some()));
            return Err(shader_error(message, diagnostics));
```

- [ ] **Step 4: Run the unit tests**

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib dxc::tests`
Expected: 5 pass.

- [ ] **Step 5: The `Shader`, eager and reflection API in `shaders/mod.rs`**

```rust
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone)]
enum Source {
    Hlsl { source: String, entry_point: String, profile: String, options: CompileOptions },
    Wgsl { source: String, entry_point: String },
    Glsl { source: String, entry_point: String },
    /// Already compiled (or MSL source): used as is, for its own binary format only.
    Blob(ShaderBlob),
}
```

`Source` loses `PartialEq, Eq`: nothing compares sources (check with `grep -rn "Source::" crates/compushady/src`), and `CompileOptions` can't compare its resolver.

```rust
#[derive(Clone)]
pub struct Shader {
    source: Arc<Source>,
    cache: Arc<Mutex<HashMap<ShaderBinaryType, Arc<ShaderBlob>>>>,
    reflection: Arc<Mutex<Option<Arc<Reflection>>>>,
    /// Compiles done for this shader (tests check each target compiles once).
    compiles: Arc<AtomicUsize>,
}
```

- `Shader::new`: add `compiles: Arc::default()`.
- `Debug for Shader`: match `Source::Hlsl { entry_point, profile, .. }` (unchanged text).
- `Shader::compile`: the HLSL arm calls `compile_hlsl_with(source, entry_point, profile, options, target)?`. After building `blob`, before inserting it into the cache, count the compile. Precompiled blobs are not compiles:

```rust
        if !matches!(&*self.source, Source::Blob(_)) {
            self.compiles.fetch_add(1, Ordering::Relaxed);
        }
```

- New method:

```rust
    /// How many times this shader was compiled (once per binary type it was needed for).
    #[doc(hidden)]
    pub fn compile_count(&self) -> usize {
        self.compiles.load(Ordering::Relaxed)
    }
```

- `Shader::reflect` stays as it is. Its HLSL arm compiles through `self.compile(Spirv)`, which now uses the options (spec §3.2: reflection uses the options).

Constructors and eager functions:

```rust
/// HLSL source: `profile` is a DXC target such as `cs_6_0` (stage and shader model).
pub fn hlsl(source: impl Into<String>, entry_point: &str, profile: &str) -> Shader {
    hlsl_with(source, entry_point, profile, CompileOptions::default())
}

/// HLSL source compiled with `options` (defines, includes, flags). The options belong to the
/// shader: its per-target cache and its reflection both use them.
pub fn hlsl_with(source: impl Into<String>, entry_point: &str, profile: &str, options: CompileOptions) -> Shader {
    Shader::new(Source::Hlsl { source: source.into(), entry_point: entry_point.into(), profile: profile.into(), options })
}

/// The resources of HLSL source by name (compiled to SPIR-V to read them).
pub fn reflect_hlsl(source: &str, entry_point: &str, profile: &str) -> Result<Reflection> {
    reflect_hlsl_with(source, entry_point, profile, &CompileOptions::default())
}

/// [`reflect_hlsl`] with `options`: names behind an `#ifdef` reflect as compiled.
pub fn reflect_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection> {
    reflect_spirv(&compile_hlsl_with(source, entry_point, profile, options, ShaderBinaryType::Spirv)?.code)
}

/// Compile HLSL for `binary_type` now.
pub fn compile_hlsl(source: &str, entry_point: &str, profile: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    compile_hlsl_with(source, entry_point, profile, &CompileOptions::default(), binary_type)
}
```

`compile_hlsl_with` is the old `compile_hlsl` body with `options` threaded through:
- both `dxc::compile(…, &[])` calls become `dxc::compile_with_options(…, &[], options)`;
- the `#[cfg(not(feature = "dxc"))]` arm discards `options` too;
- the `lib_` MSL arm stays `return Ok(rt_emulation::library_blob(source, profile))` for now. Task 4 makes library blobs carry the options; add a `// Task 4` comment there, which Task 4 removes.

```rust
/// Compile HLSL for `binary_type` now, with `options`.
pub fn compile_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    #[cfg(feature = "dxc")]
    {
        // ... the old body, with dxc::compile_with_options(source, entry_point, profile, <output>, &[], options) ...
    }
    #[cfg(not(feature = "dxc"))]
    {
        let _ = (source, entry_point, profile, options);
        Err(unsupported("HLSL", binary_type))
    }
}
```

`from_module`'s DXIL arm keeps `dxc::compile(…)` (WGSL/GLSL have no options, spec §9).

Update the module doc at the top of `mod.rs`: one paragraph on `hlsl_with` and `CompileOptions` after the `compile_hlsl` paragraph.

- [ ] **Step 6: Write the integration tests**

Create `crates/compushady/tests/compile_options.rs`:

```rust
//! HLSL compile options (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §6).
use compushady::shaders::{CompileOptions, Optimization, SpirvEnv};
use compushady::*;

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

/// The binary types this platform builds (spec §6).
fn binary_types() -> Vec<ShaderBinaryType> {
    let mut types = vec![ShaderBinaryType::Spirv];
    if cfg!(windows) {
        types.push(ShaderBinaryType::Dxil);
    }
    if cfg!(target_vendor = "apple") {
        types.push(ShaderBinaryType::Msl);
    }
    types
}

/// Dispatch one thread of `shader` with a 16-byte UAV at u0 and return its contents.
fn run(device: &Device, shader: &Shader, cbv: &[&Buffer]) -> Vec<u32> {
    let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let compute = device
        .create_compute(shader, ComputeDesc { cbv, uav: &[&out], ..Default::default() })
        .unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
    compute.dispatch(1, 1, 1, &[]).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn shader_error(r: Result<ShaderBlob>) -> (String, Vec<Diagnostic>) {
    match r {
        Err(Error::Shader { message, diagnostics }) => (message, diagnostics),
        Err(e) => panic!("expected Error::Shader, got {e:?}"),
        Ok(_) => panic!("expected Error::Shader, the shader compiled"),
    }
}

const VALUE_SHADER: &str = "RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef EXTRA
    output[0] = VALUE + 100;
#else
    output[0] = VALUE;
#endif
}
";

/// Spec §6.1.
#[test]
fn defines() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let seven = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "7"));
        let nine = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "9"));
        let extra = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "5").define("EXTRA", ""));
        assert_eq!(run(&device, &seven, &[])[0], 7, "{:?}", device.backend());
        assert_eq!(run(&device, &nine, &[])[0], 9, "{:?}", device.backend());
        assert_eq!(run(&device, &extra, &[])[0], 105, "{:?}", device.backend());
        // A second pipeline from the same shader reuses its compile.
        assert_eq!(run(&device, &seven, &[])[0], 7);
        assert_eq!(seven.compile_count(), 1, "{:?}", device.backend());
    }
}

/// Spec §6.1: each shader compiles once per target.
#[test]
fn one_compile_per_target() {
    if !shaders::dxc::available() {
        return;
    }
    let shader = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "1"));
    for t in binary_types() {
        shader.compile(t).unwrap();
        shader.compile(t).unwrap();
    }
    assert_eq!(shader.compile_count(), binary_types().len());
}

/// The error is on line 7, column 5.
const BROKEN: &str = "RWStructuredBuffer<uint> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = 1;
    missing = 2;
}
";

/// Spec §6.4: the main file's name.
#[test]
fn named_source_diagnostics() {
    if !shaders::dxc::available() {
        return;
    }
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(BROKEN, "main", "cs_6_0", &CompileOptions::default().name("pass.hlsl"), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("pass.hlsl"), 7, 5, Severity::Error), "{t:?}: {message}");
    }
}

/// Spec §6.4: `#line` before appended code.
#[test]
fn line_directives() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "RWStructuredBuffer<uint> output : register(u0);\n#line 1 \"override.hlsl\"\n[numthreads(1, 1, 1)]\nvoid main()\n{   missing = 2; }\n";
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default(), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column), (Some("override.hlsl"), 3, 5), "{t:?}: {message}");
    }
}

/// Spec §6.4: a shader that only warns (implicit truncation).
#[test]
fn warnings_as_errors() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "RWStructuredBuffer<float2> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    float4 v = float4(1, 2, 3, 4);
    float2 t = v;
    output[0] = t;
}
";
    for t in binary_types() {
        shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default(), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default().warnings_as_errors(), t));
        assert!(diagnostics.iter().any(|d| d.severity == Severity::Error && d.line == 6), "{t:?}: {message}");
    }
}

/// Spec §6.6: `hlsl_version`.
#[test]
fn hlsl_version() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "template<typename T> T twice(T x) { return x * 2; }
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = twice(21u); }
";
    for t in binary_types() {
        shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default(), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
        shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default().hlsl_version(2018), t));
    }
}

/// Spec §6.6: `row_major`. The constant holds 0..15; `mul(m, (1, 0, 0, 0))` is the matrix's first
/// column: memory column 0 (0, 1, 2, 3) when column-major, every fourth value (0, 4, 8, 12) when
/// row-major.
#[test]
fn row_major() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "cbuffer Params : register(b0) { float4x4 m; };
RWStructuredBuffer<float4> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = mul(m, float4(1, 0, 0, 0)); }
";
    for device in devices() {
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&(0..16).flat_map(|i| (i as f32).to_le_bytes()).collect::<Vec<u8>>(), 0).unwrap();
        let floats = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let column = floats(run(&device, &shaders::hlsl_with(source, "main", "cs_6_0", CompileOptions::default()), &[&params]));
        let row = floats(run(&device, &shaders::hlsl_with(source, "main", "cs_6_0", CompileOptions::default().row_major()), &[&params]));
        assert_eq!(column, vec![0.0, 1.0, 2.0, 3.0], "{:?}", device.backend());
        assert_eq!(row, vec![0.0, 4.0, 8.0, 12.0], "{:?}", device.backend());
    }
}

/// The four-character codes of a DXIL container's parts.
fn dxil_parts(code: &[u8]) -> Vec<[u8; 4]> {
    let u32_at = |o: usize| u32::from_le_bytes(code[o..o + 4].try_into().unwrap()) as usize;
    assert_eq!(&code[0..4], b"DXBC");
    (0..u32_at(28)).map(|p| code[u32_at(32 + p * 4)..][..4].try_into().unwrap()).collect()
}

/// Spec §6.6: `debug_info`. SPIR-V gets the extended debug info only for Vulkan 1.2 or later
/// (DXC's default target is Vulkan 1.0), so the SPIR-V case sets it.
#[test]
fn debug_info() {
    if !shaders::dxc::available() {
        return;
    }
    let source = VALUE_SHADER.replace("VALUE", "1");
    let debug = CompileOptions::default().debug_info();
    let compile = |o: &CompileOptions, t| shaders::compile_hlsl_with(&source, "main", "cs_6_0", o, t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    if cfg!(windows) {
        assert!(!dxil_parts(&compile(&CompileOptions::default(), ShaderBinaryType::Dxil).code).contains(b"ILDB"));
        assert!(dxil_parts(&compile(&debug, ShaderBinaryType::Dxil).code).contains(b"ILDB"));
    }
    let has_debug_info = |code: &[u8]| code.windows(28).any(|w| w == b"NonSemantic.Shader.DebugInfo");
    assert!(!has_debug_info(&compile(&CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv).code));
    assert!(has_debug_info(&compile(&debug.clone().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv).code));
    if cfg!(target_vendor = "apple") {
        compile(&debug, ShaderBinaryType::Msl);
    }
}

/// Spec §6.6: `O0` compiles and runs.
#[test]
fn optimization_o0() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let shader = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "7").optimization(Optimization::O0));
        assert_eq!(run(&device, &shader, &[])[0], 7, "{:?}", device.backend());
    }
}

/// Spec §6.6: `spirv_env` (SPIR-V header version word: 1.3 for Vulkan 1.1, 1.6 for 1.3).
#[test]
fn spirv_env() {
    if !shaders::dxc::available() {
        return;
    }
    let source = VALUE_SHADER.replace("VALUE", "1");
    let version = |env| {
        let code = shaders::compile_hlsl_with(&source, "main", "cs_6_0", &CompileOptions::default().spirv_env(env), ShaderBinaryType::Spirv).unwrap().code;
        u32::from_le_bytes(code[4..8].try_into().unwrap())
    };
    assert_eq!(version(SpirvEnv::Vulkan1_1), 0x0001_0300);
    assert_eq!(version(SpirvEnv::Vulkan1_3), 0x0001_0600);
}

/// Spec §3.2: an explicit target overrides the automatic Vulkan 1.2 for ray queries.
#[test]
fn explicit_spirv_env_on_ray_queries() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 1;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    output[0] = q.CommittedStatus();
}
";
    shaders::compile_hlsl_with(source, "main", "cs_6_5", &CompileOptions::default(), ShaderBinaryType::Spirv).unwrap();
    shaders::compile_hlsl_with(source, "main", "cs_6_5", &CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv).unwrap();
    shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_5", &CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_1), ShaderBinaryType::Spirv));
}

/// Spec §6.7: reflection under defines.
#[test]
fn reflection_under_defines() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "#ifdef USE_EXTRA
StructuredBuffer<uint> extra : register(t0);
#endif
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef USE_EXTRA
    output[0] = extra[0];
#else
    output[0] = 1;
#endif
}
";
    let with = CompileOptions::default().define("USE_EXTRA", "");
    assert!(shaders::reflect_hlsl_with(source, "main", "cs_6_0", &with).unwrap().get("extra").is_some());
    assert!(shaders::reflect_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default()).unwrap().get("extra").is_none());
    assert!(shaders::hlsl_with(source, "main", "cs_6_0", with).reflect().unwrap().get("extra").is_some());
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test compile_options` (after the GPU check). Expected: all pass on Windows.
- If `explicit_spirv_env_on_ray_queries`'s last line compiles, DXC accepts ray queries at Vulkan 1.1. Stop and report: the spec's premise does not hold, and the controller decides.
- If `row_major` fails only on wgpu, that is a real finding about naga's SPIR-V front end. Report it with the values; don't skip wgpu.

Spec §7 against the frozen pre-change blobs: in `crates/compushady/tests/default_blobs.rs` (Task 1 Step 1), add to the comparison branch of `default_blobs_are_unchanged`, after the existing `assert!`:

```rust
        let with = shaders::compile_hlsl_with(SHADER, "main", "cs_6_0", &shaders::CompileOptions::default(), t).unwrap().code;
        assert!(with == expected, "{t:?}: compile_hlsl_with(default) differs from the pre-change fixture {file}");
        let lazy = shaders::hlsl_with(SHADER, "main", "cs_6_0", shaders::CompileOptions::default()).compile(t).unwrap().code.clone();
        assert!(lazy == expected, "{t:?}: hlsl_with(default) differs from the pre-change fixture {file}");
```

The fixtures themselves never change. If this test fails, the default path is no longer today's compile: fix the code, never the fixture. Check what `Shader::compile` returns (`Arc<ShaderBlob>` today) and adapt the `.code.clone()` accordingly.

- [ ] **Step 7: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Expected:
- the baseline plus the new tests;
- `default_blobs` passes on every platform;
- Python unchanged;
- `options.rs` builds warning-free in the WASM gate.

- [ ] **Step 8: Commit**

```bash
git add -- crates/compushady/src/shaders/options.rs crates/compushady/tests/compile_options.rs
git commit -m "Compile options for HLSL shaders" -- crates/compushady/src/shaders/options.rs crates/compushady/src/shaders/dxc.rs crates/compushady/src/shaders/mod.rs crates/compushady/tests/compile_options.rs crates/compushady/tests/default_blobs.rs
```

---

### Task 3: Includes: the Rust `IDxcIncludeHandler`, `IncludeDir` and `IncludeMap`

**Files:**
- Modify: `crates/compushady/src/shaders/options.rs` (`IncludeDir`, `IncludeMap`, unit tests)
- Modify: `crates/compushady/src/shaders/mod.rs` (re-export `IncludeDir`, `IncludeMap`)
- Modify: `crates/compushady/src/shaders/dxc.rs` (the handler; `compile_recording`; `compile_with` passes the handler and returns what it loaded)
- Test: `crates/compushady/tests/compile_options.rs`

**Interfaces:**
- Consumes: Task 2's `CompileOptions`, `IncludeResolver`, `compile_with_options`, `option_args`; Task 1's `normalize_include_path`.
- Produces (public): `IncludeDir::new(root: impl Into<PathBuf>) -> IncludeDir`, `IncludeMap::new<I: IntoIterator<Item = (S, T)>, S: Into<String>, T: Into<String>>(files: I) -> IncludeMap`, both `IncludeResolver + Clone + Debug`.
- Produces (crate-private, used by Task 4): `dxc::compile_recording(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<(Vec<u8>, Vec<(String, String)>)>`. It returns the code and every include file DXC loaded, as `(normalized path, text)`, first load only.

- [ ] **Step 1: Write the resolvers with failing unit tests (`options.rs`)**

```rust
use std::collections::HashMap;
use std::path::PathBuf;

use super::diagnostics::normalize_include_path;

/// Files under a directory on disk. A path that would leave the directory (`..` past the root,
/// an absolute path or a drive) resolves to `None`.
#[derive(Debug, Clone)]
pub struct IncludeDir {
    root: PathBuf,
}

impl IncludeDir {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

impl IncludeResolver for IncludeDir {
    fn resolve(&self, path: &str) -> Option<String> {
        let path = normalize_include_path(path);
        if path.is_empty() || path.starts_with('/') || path.split('/').any(|p| p == ".." || p.contains(':')) {
            return None;
        }
        std::fs::read_to_string(self.root.join(&path)).ok()
    }
}

/// Files in memory, typically from `include_str!`. Paths are normalized like the ones DXC asks for.
#[derive(Debug, Clone, Default)]
pub struct IncludeMap {
    files: HashMap<String, String>,
}

impl IncludeMap {
    pub fn new<I: IntoIterator<Item = (S, T)>, S: Into<String>, T: Into<String>>(files: I) -> Self {
        Self { files: files.into_iter().map(|(path, text)| (normalize_include_path(&path.into()), text.into())).collect() }
    }
}

impl IncludeResolver for IncludeMap {
    fn resolve(&self, path: &str) -> Option<String> {
        self.files.get(&normalize_include_path(path)).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn include_map_normalizes_both_sides() {
        let map = IncludeMap::new([("./lib\\a.hlsl", "A"), ("b.hlsl", "B")]);
        assert_eq!(map.resolve("lib/a.hlsl").as_deref(), Some("A"));
        assert_eq!(map.resolve(".\\lib/./x/../a.hlsl").as_deref(), Some("A"));
        assert_eq!(map.resolve("b.hlsl").as_deref(), Some("B"));
        assert_eq!(map.resolve("c.hlsl"), None);
    }

    #[test]
    fn include_dir_stays_inside_its_root() {
        let base = std::env::temp_dir().join(format!("compushady-includedir-unit-{}", std::process::id()));
        let root = base.join("root");
        std::fs::create_dir_all(root.join("lib")).unwrap();
        std::fs::write(root.join("lib").join("a.hlsl"), "A").unwrap();
        std::fs::write(base.join("outside.hlsl"), "OUT").unwrap();
        let dir = IncludeDir::new(&root);
        assert_eq!(dir.resolve("./lib/a.hlsl").as_deref(), Some("A"));
        assert_eq!(dir.resolve("lib/../lib/a.hlsl").as_deref(), Some("A"));
        assert_eq!(dir.resolve("../outside.hlsl"), None);
        assert_eq!(dir.resolve("lib/../../outside.hlsl"), None);
        let absolute = base.join("outside.hlsl").to_string_lossy().into_owned();
        assert_eq!(dir.resolve(&absolute), None);
        assert_eq!(dir.resolve("lib/missing.hlsl"), None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
```

Re-export in `shaders/mod.rs`: `pub use options::{CompileOptions, IncludeDir, IncludeMap, IncludeResolver, Optimization, SpirvEnv};`.

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib options::tests`
Expected: 2 pass. The absolute path is refused because it starts with `/` on Unix, or holds `C:` on Windows.

- [ ] **Step 2: Write the failing include integration tests**

Append to `crates/compushady/tests/compile_options.rs`:

```rust
use compushady::shaders::{IncludeDir, IncludeMap};

const INCLUDING: &str = "#include \"lib/a.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A() * 100 + B() * 10 + 1; }
";
const LIB_A: &str = "#include \"b.hlsl\"\nuint A() { return 2; }\n";
const LIB_B: &str = "uint B() { return 3; }\n";

/// Spec §6.2: `lib/a.hlsl` includes `b.hlsl`, which resolves next to it as `lib/b.hlsl`.
#[test]
fn include_map() {
    if !shaders::dxc::available() {
        return;
    }
    let files = IncludeMap::new([("lib/a.hlsl", LIB_A), ("lib/b.hlsl", LIB_B)]);
    for t in binary_types() {
        shaders::compile_hlsl_with(INCLUDING, "main", "cs_6_0", &CompileOptions::default().includes(files.clone()), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
    for device in devices() {
        let shader = shaders::hlsl_with(INCLUDING, "main", "cs_6_0", CompileOptions::default().includes(files.clone()));
        assert_eq!(run(&device, &shader, &[])[0], 231, "{:?}", device.backend());
    }
}

/// Spec §4: includes resolve relative to the main file's directory.
#[test]
fn includes_follow_the_name() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "#include \"common.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = C(); }
";
    let options = CompileOptions::default().name("passes/lights.hlsl").includes(IncludeMap::new([("passes/common.hlsl", "uint C() { return 4; }\n")]));
    for device in devices() {
        assert_eq!(run(&device, &shaders::hlsl_with(source, "main", "cs_6_0", options.clone()), &[])[0], 4, "{:?}", device.backend());
    }
}

/// Spec §6.2: a missing include is reported at the including line of `lib/a.hlsl`.
#[test]
fn missing_include() {
    if !shaders::dxc::available() {
        return;
    }
    let files = IncludeMap::new([("lib/a.hlsl", "uint A() { return 2; }\n#include \"missing.hlsl\"\n")]);
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(INCLUDING, "main", "cs_6_0", &CompileOptions::default().includes(files.clone()), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.severity), (Some("lib/a.hlsl"), 2, Severity::Error), "{t:?}: {message}");
    }
}

/// Spec §6.4: an error inside an include also has a note for the include chain.
#[test]
fn include_chain_note() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "#include \"lib/bad.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = Bad(); }
";
    let options = CompileOptions::default().name("main.hlsl").includes(IncludeMap::new([("lib/bad.hlsl", "uint Bad()\n{\n    return missing;\n}\n")]));
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &options, t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("lib/bad.hlsl"), 3, 12, Severity::Error), "{t:?}: {message}");
        assert!(diagnostics.iter().any(|d| d.severity == Severity::Note && d.file.as_deref() == Some("main.hlsl") && d.line == 1), "{t:?}: {diagnostics:#?}");
    }
}

/// Spec §6.3: files on disk, and `..` past the root resolving to nothing although the file exists.
#[test]
fn include_dir() {
    if !shaders::dxc::available() {
        return;
    }
    let base = std::env::temp_dir().join(format!("compushady-includedir-{}", std::process::id()));
    let root = base.join("root");
    std::fs::create_dir_all(root.join("lib")).unwrap();
    std::fs::write(root.join("lib").join("a.hlsl"), LIB_A).unwrap();
    std::fs::write(root.join("lib").join("b.hlsl"), LIB_B).unwrap();
    std::fs::write(base.join("outside.hlsl"), "uint A() { return 2; }\nuint B() { return 3; }\n").unwrap();
    let options = CompileOptions::default().includes(IncludeDir::new(&root));
    for device in devices() {
        assert_eq!(run(&device, &shaders::hlsl_with(INCLUDING, "main", "cs_6_0", options.clone()), &[])[0], 231, "{:?}", device.backend());
    }
    let escaping = INCLUDING.replace("lib/a.hlsl", "../outside.hlsl");
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(&escaping, "main", "cs_6_0", &options, t));
        assert!(diagnostics[0].severity == Severity::Error && message.contains("outside.hlsl"), "{t:?}: {message}");
    }
    let _ = std::fs::remove_dir_all(&base);
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test compile_options include`
Expected: `include_map`, `includes_follow_the_name`, `include_dir`, `include_chain_note` and `missing_include` all fail. Without a handler even `lib/a.hlsl` isn't found, so `missing_include`'s first diagnostic is at `<source>:1`, not at `lib/a.hlsl:2`.

- [ ] **Step 3: Implement the include handler in `dxc.rs`**

Change `struct Guid` to `#[derive(Clone, Copy, PartialEq, Eq)]`. Add `use std::sync::atomic::{AtomicU32, Ordering};`, `use std::sync::{Arc, Mutex};` and `use super::options::IncludeResolver;`.

```rust
// ------------------------------------------------------------------------- include handler

const IID_IUNKNOWN: Guid = Guid(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
const IID_IDXC_INCLUDE_HANDLER: Guid = Guid(0x7f61fc7d, 0x950d, 0x467f, [0xb3, 0xe3, 0x3c, 0x02, 0xfb, 0x49, 0x18, 0x7c]);
const CLSID_DXC_LIBRARY: Guid = Guid(0x6245d6af, 0x66e0, 0x48fd, [0x80, 0xb4, 0x4d, 0x27, 0x17, 0x96, 0x74, 0x8c]);
const IID_IDXC_LIBRARY: Guid = Guid(0xe5204dc7, 0xd18c, 0x4c3c, [0xbd, 0xfb, 0x85, 0x16, 0x73, 0x98, 0x0f, 0xe7]);
const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;

/// An `IDxcIncludeHandler` implemented in Rust, one per compile so concurrent compiles share
/// nothing (spec §4). DXC sees a pointer to this struct as the COM object, so `vtable` stays the
/// first field. The compile that creates it owns it: the reference count never frees it.
#[repr(C)]
struct IncludeHandler {
    vtable: *const usize,
    refs: AtomicU32,
    slots: Vec<usize>,
    create: CreateInstance,
    resolver: Option<Arc<dyn IncludeResolver>>,
    /// Every file handed to DXC, by normalized path (first load only).
    loaded: Mutex<Vec<(String, String)>>,
}

impl IncludeHandler {
    fn new(create: CreateInstance, resolver: Option<Arc<dyn IncludeResolver>>) -> Box<Self> {
        let mut slots = vec![
            handler_query_interface as *const () as usize,
            handler_add_ref as *const () as usize,
            handler_release as *const () as usize,
        ];
        // DXC builds whose IUnknown has a virtual destructor expect its two slots here.
        while slots.len() < iunknown_slots() {
            slots.push(handler_destructor as *const () as usize);
        }
        slots.push(handler_load_source as *const () as usize);
        let mut handler = Box::new(Self { vtable: std::ptr::null(), refs: AtomicU32::new(1), slots, create, resolver, loaded: Mutex::default() });
        handler.vtable = handler.slots.as_ptr();
        handler
    }

    fn as_com(&self) -> *mut c_void {
        self as *const Self as *mut c_void
    }
}

unsafe extern "system" fn handler_query_interface(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> i32 {
    unsafe {
        if out.is_null() {
            return E_FAIL;
        }
        if !iid.is_null() && (*iid == IID_IUNKNOWN || *iid == IID_IDXC_INCLUDE_HANDLER) {
            handler_add_ref(this);
            *out = this;
            S_OK
        } else {
            *out = std::ptr::null_mut();
            E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn handler_add_ref(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const IncludeHandler)).refs.fetch_add(1, Ordering::SeqCst) + 1 }
}

unsafe extern "system" fn handler_release(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const IncludeHandler)).refs.fetch_sub(1, Ordering::SeqCst).saturating_sub(1) }
}

unsafe extern "system" fn handler_destructor(_this: *mut c_void) {}

unsafe fn from_wide(p: *const WChar) -> String {
    unsafe {
        let mut n = 0;
        while *p.add(n) != 0 {
            n += 1;
        }
        let s = std::slice::from_raw_parts(p, n);
        #[cfg(windows)]
        {
            String::from_utf16_lossy(s)
        }
        #[cfg(not(windows))]
        {
            s.iter().map(|&c| char::from_u32(c).unwrap_or('\u{fffd}')).collect()
        }
    }
}

/// `LoadSource`: normalise the path, ask the resolver, hand DXC the text as a UTF-8 blob.
/// Without a resolver (or a file) it fails, which DXC reports as "file not found" at the `#include`.
unsafe extern "system" fn handler_load_source(this: *mut c_void, filename: *const WChar, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_FAIL;
    }
    unsafe { *out = std::ptr::null_mut() };
    let handler = unsafe { &*(this as *const IncludeHandler) };
    let Some(resolver) = handler.resolver.as_ref() else { return E_FAIL };
    if filename.is_null() {
        return E_FAIL;
    }
    let path = normalize_include_path(&unsafe { from_wide(filename) });
    // A panicking resolver must not unwind into DXC.
    let Ok(Some(text)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| resolver.resolve(&path))) else { return E_FAIL };
    unsafe {
        let mut library = std::ptr::null_mut();
        if (handler.create)(&CLSID_DXC_LIBRARY, &IID_IDXC_LIBRARY, &mut library) < 0 || library.is_null() {
            return E_FAIL;
        }
        let library = Com(library);
        // IDxcLibrary: SetMalloc, CreateBlobFromBlob, CreateBlobFromFile,
        // CreateBlobWithEncodingFromPinned, CreateBlobWithEncodingOnHeapCopy (copies the text).
        type CreateBlob = unsafe extern "system" fn(*mut c_void, *const c_void, u32, u32, *mut *mut c_void) -> i32;
        let create_blob: CreateBlob = library.method(iunknown_slots() + 4);
        let mut blob = std::ptr::null_mut();
        if create_blob(library.0, text.as_ptr() as *const c_void, text.len() as u32, 65001 /* CP_UTF8 */, &mut blob) < 0 || blob.is_null() {
            return E_FAIL;
        }
        let mut loaded = handler.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if !loaded.iter().any(|(p, _)| *p == path) {
            loaded.push((path, text));
        }
        *out = blob;
    }
    S_OK
}
```

Wire it in:
- `compile_with_options` becomes `compile_recording(…) -> Result<(Vec<u8>, Vec<(String, String)>)>` with the same body, and its `match` handles the tuple. A thin wrapper keeps the old name:

```rust
/// [`compile`] with [`CompileOptions`].
pub fn compile_with_options(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<Vec<u8>> {
    compile_recording(source, entry_point, target, output, extra_args, options).map(|(code, _)| code)
}

/// As [`compile_with_options`], also returning every include file DXC loaded,
/// `(normalized path, text)` (Metal ray tracing libraries keep them, see `rt_emulation`).
pub(crate) fn compile_recording(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<(Vec<u8>, Vec<(String, String)>)> {
    // the body of Task 2's compile_with_options, unchanged
}
```

- `compile_with` returns `Result<(Vec<u8>, Vec<(String, String)>)>`. Create the handler right after the compiler instance, so it lives until the function returns:

```rust
        let handler = IncludeHandler::new(dxc.create, options.includes.clone());
```

  pass `handler.as_com()` instead of `std::ptr::null_mut()` as the `Compile` call's fifth argument (the include handler), and end with:

```rust
        let loaded = std::mem::take(&mut *handler.loaded.lock().unwrap_or_else(|e| e.into_inner()));
        Ok((code, loaded))
```

Update the module doc of `dxc.rs` with one line: includes go through a Rust `IDxcIncludeHandler`.

- [ ] **Step 4: Run the tests**

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test compile_options` and `--lib` (after the GPU check). Expected: all pass.

If an include test fails with "file not found" while the map has the file, log the raw `path` in `handler_load_source` with `eprintln!` (remove it afterwards). DXC may pass a form `normalize_include_path` doesn't cover, such as an absolute virtual path. Fix normalisation and add that form to the `include_paths` unit test.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Expected: the baseline plus the new tests on every backend, `default_blobs` passing, and Python unchanged. The include handler now runs on every compile, with a null resolver for option-less ones, so the whole existing suites matter here.

L and M are the first runs of the include handler with non-Windows `wchar_t` (u32) and the `iunknown_slots()` layout, so a crash there points at `from_wide` or the vtable.

- [ ] **Step 6: Commit**

```bash
git commit -m "Resolve HLSL includes through a Rust include handler" -- crates/compushady/src/shaders/options.rs crates/compushady/src/shaders/mod.rs crates/compushady/src/shaders/dxc.rs crates/compushady/tests/compile_options.rs
```

---

### Task 4: Ray tracing libraries on Metal keep their options

Spec §3.2: the `RayTracer`'s rewrite runs DXC with the same options. The Metal library blob is plain data (`ShaderBlob`), and C and Python hand it over as bytes. So the blob carries the options as text lines after its marker line. Include files can't travel as a resolver, so a probe compile records them when the library is compiled. With default options the blob is byte-identical to today's.

**Files:**
- Modify: `crates/compushady/src/shaders/rt_emulation.rs` (`library_blob`, `parse_library_blob`, `compile_msl`, tests)
- Modify: `crates/compushady/src/shaders/mod.rs` (the `lib_` MSL arm of `compile_hlsl_with`)
- Modify: `crates/compushady/src/raytracer.rs` (`fn emulated_library`)
- Test: unit tests in `rt_emulation.rs`; append to `crates/compushady/tests/raytracing.rs`

**Interfaces:**
- Consumes: `CompileOptions` and `IncludeMap` (Tasks 2–3), `dxc::compile_recording`, `dxc::compile_with_options`.
- Produces (crate-private):

```rust
pub struct LibrarySource { pub source: String, pub profile: String, pub options: CompileOptions }
pub fn library_blob(source: &str, profile: &str, options: &CompileOptions) -> Result<ShaderBlob>;
pub fn parse_library_blob(blob: &ShaderBlob) -> Option<LibrarySource>;
pub fn compile_msl(source: &str, profile: &str, options: &CompileOptions, desc: &RayTracerDescImpl<'_>) -> Result<ShaderBlob>;
```

- [ ] **Step 1: Write the failing unit tests (append to `rt_emulation.rs`'s `mod tests`)**

```rust
    use crate::shaders::{CompileOptions, IncludeMap, Optimization, SpirvEnv};

    #[test]
    fn default_library_blobs_are_unchanged() {
        let blob = library_blob("void f() {}", "lib_6_3", &CompileOptions::default()).unwrap();
        assert_eq!(blob.code, format!("{LIBRARY_MARKER}lib_6_3\nvoid f() {{}}").into_bytes());
        let parsed = parse_library_blob(&blob).unwrap();
        assert_eq!((parsed.source.as_str(), parsed.profile.as_str()), ("void f() {}", "lib_6_3"));
        assert!(parsed.options.is_default());
    }

    #[test]
    fn library_options_round_trip() {
        let options = CompileOptions::default()
            .define("A", "x=1")
            .define("B", "")
            .define("C", "50%\nnext\tline")
            .name("rt/lib.hlsl")
            .hlsl_version(2021)
            .enable_16bit_types()
            .optimization(Optimization::O1)
            .debug_info()
            .warnings_as_errors()
            .row_major()
            .spirv_env(SpirvEnv::Vulkan1_3);
        let parsed = parse_library_blob(&library_blob("void f() {}\n", "lib_6_5", &options).unwrap()).unwrap();
        assert_eq!(parsed.source, "void f() {}\n");
        assert_eq!(parsed.profile, "lib_6_5");
        let o = parsed.options;
        assert_eq!(o.defines, options.defines);
        assert_eq!(o.name.as_deref(), Some("rt/lib.hlsl"));
        assert_eq!((o.hlsl_version, o.optimization, o.spirv_env), (2021, Optimization::O1, Some(SpirvEnv::Vulkan1_3)));
        assert!(o.enable_16bit_types && o.debug_info && o.warnings_as_errors && o.row_major && o.includes.is_none());
    }

    #[test]
    fn library_includes_are_recorded() {
        if !crate::shaders::dxc::available() {
            return;
        }
        let source = "#include \"params.hlsl\"\nRWStructuredBuffer<float> result : register(u0);\n[shader(\"raygeneration\")]\nvoid raygen() { Params p; p.value = 1; result[0] = p.value; }\n";
        let options = CompileOptions::default().includes(IncludeMap::new([("params.hlsl", "struct Params { float value; };\n"), ("unused.hlsl", "x")]));
        let parsed = parse_library_blob(&library_blob(source, "lib_6_3", &options).unwrap()).unwrap();
        let includes = parsed.options.includes.expect("the include files travel with the blob");
        assert_eq!(includes.resolve("params.hlsl").as_deref(), Some("struct Params { float value; };\n"));
        // Only what the library actually includes is recorded.
        assert_eq!(includes.resolve("unused.hlsl"), None);
    }
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib rt_emulation`
Expected: compile errors (`library_blob` takes two arguments; no `LibrarySource`).

- [ ] **Step 2: Implement**

In `rt_emulation.rs`:

```rust
use std::sync::Arc;

use crate::shaders::{CompileOptions, IncludeMap, Optimization, SpirvEnv};

/// Lines after the marker line that carry the library's compile options. They are written only
/// when the options differ from the defaults, so a default library blob is what it always was.
const OPTION_MARKER: &str = "// compushady option: ";

/// An HLSL ray tracing library as carried by its "MSL" blob.
pub struct LibrarySource {
    pub source: String,
    pub profile: String,
    pub options: CompileOptions,
}

fn escape(s: &str) -> String {
    s.replace('%', "%25").replace('\n', "%0A").replace('\r', "%0D").replace('\t', "%09")
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('%') {
        out.push_str(&rest[..i]);
        let decoded = match rest.get(i + 1..i + 3) {
            Some("25") => Some('%'),
            Some("0A") => Some('\n'),
            Some("0D") => Some('\r'),
            Some("09") => Some('\t'),
            _ => None,
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &rest[i + 3..];
            }
            None => {
                out.push('%');
                rest = &rest[i + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// What `compile_hlsl_with` returns for a `lib_6_x` profile and MSL: the HLSL source itself
/// (also what the Python `hlsl.compile(..., target_type=SHADER_TARGET_TYPE_LIB)` hands over),
/// turned into a compute shader when the RayTracer is created. Non-default options follow the
/// marker line; an include resolver cannot travel, so the files the library includes are
/// recorded now by compiling it once to SPIR-V. So a library with includes runs DXC already at
/// this point, and its errors surface here. The probe compiles the bare library, not the
/// emulation program, so an `#include` behind an `#if` on a macro of the emulation prelude is
/// recorded as the bare library sees it.
pub fn library_blob(source: &str, profile: &str, options: &CompileOptions) -> Result<ShaderBlob> {
    let mut text = format!("{LIBRARY_MARKER}{profile}\n");
    if !options.is_default() {
        let mut lines = Vec::new();
        for (name, value) in &options.defines {
            lines.push(format!("D {}={}", escape(name), escape(value)));
        }
        if let Some(name) = &options.name {
            lines.push(format!("N {}", escape(name)));
        }
        if options.hlsl_version != 0 {
            lines.push(format!("V {}", options.hlsl_version));
        }
        if options.enable_16bit_types {
            lines.push("H".into());
        }
        if options.optimization != Optimization::O3 {
            lines.push(format!("O {}", options.optimization as u32));
        }
        if options.debug_info {
            lines.push("G".into());
        }
        if options.warnings_as_errors {
            lines.push("W".into());
        }
        if options.row_major {
            lines.push("R".into());
        }
        if let Some(env) = options.spirv_env {
            lines.push(format!("E {}", match env { SpirvEnv::Vulkan1_1 => 1, SpirvEnv::Vulkan1_2 => 2, SpirvEnv::Vulkan1_3 => 3 }));
        }
        if options.includes.is_some() {
            let (_, files) = super::dxc::compile_recording(source, "", profile, super::dxc::DxcOutput::SpirvInferredFormats, &[], options)?;
            for (path, file) in files {
                lines.push(format!("I {}\t{}", escape(&path), escape(&file)));
            }
        }
        for line in lines {
            text.push_str(OPTION_MARKER);
            text.push_str(&line);
            text.push('\n');
        }
    }
    text.push_str(source);
    Ok(ShaderBlob { binary_type: ShaderBinaryType::Msl, code: text.into_bytes(), entry_point: None, workgroup_size: [0; 3] })
}

/// The library, profile and options of a `library_blob`.
pub fn parse_library_blob(blob: &ShaderBlob) -> Option<LibrarySource> {
    let text = std::str::from_utf8(&blob.code).ok()?.strip_prefix(LIBRARY_MARKER)?;
    let (profile, mut rest) = text.split_once('\n')?;
    let mut options = CompileOptions::default();
    let mut files = Vec::new();
    while let Some(line) = rest.strip_prefix(OPTION_MARKER) {
        let (option, after) = line.split_once('\n').unwrap_or((line, ""));
        rest = after;
        let (kind, value) = option.split_once(' ').unwrap_or((option, ""));
        match kind {
            "D" => {
                let (name, value) = value.split_once('=')?;
                options.defines.push((unescape(name), unescape(value)));
            }
            "N" => options.name = Some(unescape(value)),
            "V" => options.hlsl_version = value.parse().ok()?,
            "H" => options.enable_16bit_types = true,
            "O" => options.optimization = match value { "0" => Optimization::O0, "1" => Optimization::O1, "2" => Optimization::O2, _ => Optimization::O3 },
            "G" => options.debug_info = true,
            "W" => options.warnings_as_errors = true,
            "R" => options.row_major = true,
            "E" => options.spirv_env = Some(match value { "1" => SpirvEnv::Vulkan1_1, "2" => SpirvEnv::Vulkan1_2, _ => SpirvEnv::Vulkan1_3 }),
            "I" => {
                let (path, file) = value.split_once('\t')?;
                files.push((unescape(path), unescape(file)));
            }
            _ => return None,
        }
    }
    if !files.is_empty() {
        options.includes = Some(Arc::new(IncludeMap::new(files)));
    }
    Some(LibrarySource { source: rest.to_string(), profile: profile.to_string(), options })
}
```

`compile_msl` gains `options: &CompileOptions` (after `profile`). Its DXC call becomes `super::dxc::compile_with_options(&hlsl, ENTRY, &format!("cs_6_{minor}"), super::dxc::DxcOutput::SpirvInferredFormats, &[], options)`. `emulation_hlsl` already writes `#line 1` before the library, so DXC reports library lines against the options' `name`, and includes resolve relative to it.

`shaders/mod.rs`, the `lib_` arm of `compile_hlsl_with` (remove the `// Task 4` comment):

```rust
            ShaderBinaryType::Msl if profile.starts_with("lib_") => return rt_emulation::library_blob(source, profile, options),
```

`raytracer.rs` `fn emulated_library` (the `dxc` + `spirv-cross` version):

```rust
        let blob = library.blob_for(crate::ShaderBinaryType::Msl)?;
        let library = crate::shaders::rt_emulation::parse_library_blob(&blob).ok_or_else(|| {
            Error::Unsupported("ray tracing pipelines on Metal need an HLSL library (lib_6_x): they are emulated with inline ray queries".into())
        })?;
        Ok(Arc::new(crate::shaders::rt_emulation::compile_msl(&library.source, &library.profile, &library.options, desc)?))
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib rt_emulation`
Expected: 4 pass (`signatures` and the three new ones).

- [ ] **Step 3: Write the cross-backend ray tracing test (append to `tests/raytracing.rs`)**

```rust
// Spec §3.2: a library with a define and an include, on every device with ray tracing
// pipelines (Metal goes through the emulation, which must see the same options).
const OPTIONS_LIBRARY: &str = r#"#include "params.hlsl"
RWStructuredBuffer<float> result : register(u0);

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    Params p;
    p.value = i;
    CallShader(0, p);
    result[i] = p.value;
}

[shader("callable")] void scale(inout Params p) { p.value *= SCALE; }
"#;

#[test]
fn library_compile_options() {
    if !shaders::dxc::available() {
        return;
    }
    let options = shaders::CompileOptions::default().define("SCALE", "10").includes(shaders::IncludeMap::new([("params.hlsl", "struct Params { float value; };\n")]));
    // Spec §6: tests that dispatch honour COMPUSHADY_TEST_BACKEND (the older tests here don't).
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    for backend in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)) {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing_pipeline {
            continue;
        }
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let rt = device
            .create_raytracer(
                &shaders::hlsl_with(OPTIONS_LIBRARY, "", "lib_6_3", options.clone()),
                RayTracerDesc { raygen: "raygen", callable: &["scale"], uav: &[&out], ..Default::default() },
            )
            .unwrap_or_else(|e| panic!("{}: {e}", backend.name()));
        rt.dispatch_rays(3, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![0.0, 10.0, 20.0], "{}", backend.name());
    }
}
```

The existing tests in this file loop over `BackendKind::available()` and ignore `COMPUSHADY_TEST_BACKEND`. Spec §6 asks dispatching tests to honour it, so this one test filters on it. Leave the older tests alone.

- [ ] **Step 4: Run it, then the full gate**

First the new test alone:
- Windows (after the GPU check): `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test raytracing`. Expected: pass on the ray-tracing-capable D3D12 and Vulkan devices.
- Mac (fresh `git archive` and touch): `cargo test -p compushady --test raytracing --lib`. Expected: pass on Metal (the emulation).

Then run the full gate: W, WASM, L and M (Global Constraints). Python matters here: on the Mac, `test_raytracing.py` hands the library blob over as bytes through the changed `library_blob`/`parse_library_blob`. Expected: the baseline plus the new tests everywhere.

If the Mac fails in `library_blob`'s probe compile, DXC's SPIR-V back end rejects the library. Report the message: the probe would need another target. Don't silently drop the includes.

- [ ] **Step 5: Commit**

```bash
git commit -m "Keep compile options on Metal ray tracing libraries" -- crates/compushady/src/shaders/rt_emulation.rs crates/compushady/src/shaders/mod.rs crates/compushady/src/raytracer.rs crates/compushady/tests/raytracing.rs
```

---

### Task 5: `Capabilities::shader_16bit` and the pipeline check

**Files:**
- Modify: `crates/compushady/src/types.rs` (`Capabilities`)
- Modify: `crates/compushady/src/backend/d3d12/mod.rs` (`Logical.shader_16bit`, OPTIONS4 next to the OPTIONS5 query in device creation, `capabilities()`)
- Modify: `crates/compushady/src/backend/vulkan/mod.rs` (`Logical.shader_16bit`, extensions and `features2` in `unsafe fn create_logical`, `capabilities()`)
- Modify: `crates/compushady/src/backend/metal/mod.rs`, `crates/compushady/src/backend/wgpu/mod.rs` (`capabilities()`)
- Modify: `crates/compushady/src/shaders/mod.rs` (`ShaderBlob::uses_16bit_types`, unit tests)
- Modify: `crates/compushady/src/lib.rs` (`Device::pipeline_blob`; `create_compute`), `crates/compushady/src/rasterizer.rs` (`build_rasterizer`), `crates/compushady/src/raytracer.rs` (`create_raytracer`)
- Test: `crates/compushady/tests/compile_options.rs`

**Interfaces:**
- Consumes: `CompileOptions::enable_16bit_types` (Task 2).
- Produces: `Capabilities::shader_16bit: bool` (public), `ShaderBlob::uses_16bit_types(&self) -> bool` (crate-private), `Device::pipeline_blob(&self, shader: &(impl ShaderSource + ?Sized)) -> Result<Arc<ShaderBlob>>` (crate-private).

- [ ] **Step 1: Write the failing tests**

Unit tests at the bottom of `shaders/mod.rs`:

```rust
#[cfg(all(test, feature = "dxc"))]
mod tests {
    use super::*;

    const HALF: &str = "struct Half2 { float16_t2 v; };\nRWStructuredBuffer<Half2> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0].v = float16_t2(0.5, 1.5); }\n";
    const FLOAT: &str = "RWStructuredBuffer<float> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0] = 0.5; }\n";

    #[test]
    fn sixteen_bit_blobs_are_detected() {
        if !dxc::available() {
            return;
        }
        let half = CompileOptions::default().enable_16bit_types();
        let mut types = vec![ShaderBinaryType::Spirv];
        if cfg!(windows) {
            types.push(ShaderBinaryType::Dxil);
        }
        for t in types {
            assert!(compile_hlsl_with(HALF, "main", "cs_6_2", &half, t).unwrap().uses_16bit_types(), "{t:?}");
            assert!(!compile_hlsl_with(FLOAT, "main", "cs_6_2", &half, t).unwrap().uses_16bit_types(), "{t:?}");
            assert!(!compile_hlsl(FLOAT, "main", "cs_6_0", t).unwrap().uses_16bit_types(), "{t:?}");
        }
    }
}
```

`FLOAT` under `enable_16bit_types` uses no 16-bit value, so DXC emits no 16-bit capability or flag. If it does emit one, the detection is not about this option. Report it rather than changing the shader.

Integration test, appended to `tests/compile_options.rs`:

```rust
/// Spec §6.6: `enable_16bit_types` compiles a `float16_t` buffer shader for every binary type
/// and runs where `shader_16bit` is true (f16 0.5 = 0x3800, 1.5 = 0x3E00).
#[test]
fn sixteen_bit_types() {
    if !shaders::dxc::available() {
        return;
    }
    let source = "struct Half2 { float16_t2 v; };
RWStructuredBuffer<Half2> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0].v = float16_t2(0.5, 1.5); }
";
    let options = CompileOptions::default().enable_16bit_types();
    for t in binary_types() {
        shaders::compile_hlsl_with(source, "main", "cs_6_2", &options, t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
    for device in devices() {
        if !device.capabilities().shader_16bit {
            eprintln!("{:?}: no 16-bit shader types, skipped", device.backend());
            continue;
        }
        assert_eq!(run(&device, &shaders::hlsl_with(source, "main", "cs_6_2", options.clone()), &[])[0], 0x3E00_3800, "{:?}", device.backend());
    }
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test compile_options sixteen --lib shaders::tests`
Expected: compile errors (`shader_16bit`, `uses_16bit_types`).

- [ ] **Step 2: Implement the capability**

`types.rs`, after `dual_source_blending`:

```rust
    /// Shaders compiled with `CompileOptions::enable_16bit_types` run (D3D12:
    /// `Native16BitShaderOpsSupported`; Vulkan: `shaderFloat16`, `shaderInt16` and
    /// `storageBuffer16BitAccess`, enabled at device creation; Metal: always; wgpu: `SHADER_F16`).
    pub shader_16bit: bool,
```

D3D12 (`Logical` gets `pub shader_16bit: bool`), next to the `options5` query:

```rust
            let mut options4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            let shader_16bit = sm_ok
                && shader_model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_2.0
                && device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &mut options4 as *mut _ as *mut _, std::mem::size_of_val(&options4) as u32)
                    .is_ok()
                && options4.Native16BitShaderOpsSupported.as_bool();
```

Add `shader_16bit,` to the `Logical { … }` literal and `shader_16bit: l.as_ref().is_some_and(|l| l.shader_16bit),` to `capabilities()`.

Vulkan (`Logical` gets `pub shader_16bit: bool`). In `unsafe fn create_logical` (the device creation; `fn logical` is only its `OnceLock` getter), after the dynamic-rendering block:

```rust
            // 16-bit shader types: shaderInt16 (core), shaderFloat16 (VK_KHR_shader_float16_int8,
            // core in 1.2) and storageBuffer16BitAccess (VK_KHR_16bit_storage, core in 1.1).
            let shader_16bit = features.shader_int16 != 0 && {
                let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
                let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16).push_next(&mut s16);
                i.get_physical_device_features2(self.physical, &mut f2);
                f16.shader_float16 != 0 && s16.storage_buffer16_bit_access != 0
            };
            if shader_16bit {
                for name in [ash::khr::shader_float16_int8::NAME, ash::khr::_16bit_storage::NAME, ash::khr::storage_buffer_storage_class::NAME] {
                    if has(name) && !extensions.contains(&name.as_ptr()) {
                        extensions.push(name.as_ptr());
                    }
                }
            }
```

Next to the other `let mut …_features` declarations:

```rust
            let mut float16_features = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
            let mut storage16_features = vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
```

Then, after `if dynamic_rendering { … }`:

```rust
            if shader_16bit {
                features2 = features2.push_next(&mut float16_features).push_next(&mut storage16_features);
            }
```

Add `|| shader_16bit` to the `if bindless || timeline || raytracing || mesh_limits.is_some() || dynamic_rendering` condition that chains `features2`. `features` already carries `shader_int16`, because every supported core feature is enabled. Store `shader_16bit` in `Logical`; `capabilities()` gets `shader_16bit: l.as_ref().is_some_and(|l| l.shader_16bit),`.

Metal `capabilities()`: add `shader_16bit: true`. wgpu `capabilities()`: add `shader_16bit: self.adapter.features().contains(wgpu::Features::SHADER_F16),`. The device requests `SHADER_F16` whenever the adapter has it (`wanted`).

- [ ] **Step 3: Detect 16-bit blobs and refuse them where they can't run**

`shaders/mod.rs`, in `impl ShaderBlob` (beside `reflect`):

```rust
    /// The code needs 16-bit shader types (`Capabilities::shader_16bit`): SPIR-V declaring a
    /// 16-bit capability, or DXIL whose feature flags ask for native 16-bit ops. MSL is not
    /// checked (Metal always has them).
    pub(crate) fn uses_16bit_types(&self) -> bool {
        match self.binary_type {
            ShaderBinaryType::Spirv => spirv_uses_16bit(&self.code),
            ShaderBinaryType::Dxil => dxil_uses_16bit(&self.code),
            _ => false,
        }
    }
```

and, as free functions:

```rust
/// OpCapability Float16, Int16, StorageBuffer16BitAccess, UniformAndStorageBuffer16BitAccess,
/// StoragePushConstant16 or StorageInputOutput16.
fn spirv_uses_16bit(code: &[u8]) -> bool {
    const CAPABILITIES: [u32; 6] = [9, 22, 4433, 4434, 4435, 4436];
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut i = 5;
    while i < words.len() {
        let (count, opcode) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if count == 0 {
            return false;
        }
        if opcode == 17 && words.get(i + 1).is_some_and(|c| CAPABILITIES.contains(c)) {
            return true;
        }
        i += count;
    }
    false
}

/// The DXIL container's SFI0 part has D3D_SHADER_REQUIRES_NATIVE_16BIT_OPS (0x40000).
fn dxil_uses_16bit(code: &[u8]) -> bool {
    const NATIVE_16BIT_OPS: u64 = 0x40000;
    let u32_at = |o: usize| code.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    if code.get(0..4) != Some(b"DXBC") {
        return false;
    }
    let Some(parts) = u32_at(28) else { return false };
    (0..parts).filter_map(|p| u32_at(32 + p * 4)).any(|o| {
        code.get(o..o + 4) == Some(b"SFI0") && code.get(o + 8..o + 16).is_some_and(|f| u64::from_le_bytes(f.try_into().unwrap()) & NATIVE_16BIT_OPS != 0)
    })
}
```

`lib.rs`, in `impl Device` beside `shader_binary_type`:

```rust
    /// The blob of `shader` for this device. A shader built with 16-bit types is refused on a
    /// device without them (spec §3.4).
    pub(crate) fn pipeline_blob(&self, shader: &(impl ShaderSource + ?Sized)) -> Result<Arc<ShaderBlob>> {
        let blob = shader.blob_for(self.shader_binary_type())?;
        crate::shaders::check_16bit(&blob, &self.capabilities(), &self.info().name)?;
        Ok(blob)
    }
```

and, in `shaders/mod.rs` beside `uses_16bit_types` (a free function, so the refusal is testable without a device lacking the capability):

```rust
/// Spec §3.4: a blob needing 16-bit types on a device without them is `Error::Unsupported`.
pub(crate) fn check_16bit(blob: &ShaderBlob, capabilities: &crate::Capabilities, device: &str) -> Result<()> {
    if blob.uses_16bit_types() && !capabilities.shader_16bit {
        return Err(Error::Unsupported(format!("16-bit shader types (enable_16bit_types) on {device}")));
    }
    Ok(())
}
```

Append to the `shaders::tests` module of Step 1:

```rust
    #[test]
    fn sixteen_bit_blobs_need_the_capability() {
        if !dxc::available() {
            return;
        }
        let blob = compile_hlsl_with(HALF, "main", "cs_6_2", &CompileOptions::default().enable_16bit_types(), ShaderBinaryType::Spirv).unwrap();
        let without = crate::Capabilities::default();
        let with = crate::Capabilities { shader_16bit: true, ..Default::default() };
        assert!(matches!(check_16bit(&blob, &without, "test"), Err(Error::Unsupported(m)) if m.contains("16-bit")));
        check_16bit(&blob, &with, "test").unwrap();
        let plain = compile_hlsl(FLOAT, "main", "cs_6_0", ShaderBinaryType::Spirv).unwrap();
        check_16bit(&plain, &without, "test").unwrap();
    }
```

Check how `Device::info()` returns the name (a `String` field or a method) and pass a `&str` accordingly.

Call sites:
- `create_compute`: `let shader = &*self.pipeline_blob(shader)?;`
- `rasterizer.rs` `build_rasterizer`: `let blobs = stages.iter().map(|s| self.pipeline_blob(*s)).collect::<Result<Vec<_>>>()?;`
- `raytracer.rs` `create_raytracer`, the non-Metal branch: `self.pipeline_blob(library)?`.

- [ ] **Step 4: Run the tests on every Windows backend**

```bash
# GPU check first
CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --lib shaders::tests
for b in d3d12 vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test compile_options sixteen -- --nocapture; done
WGPU_BACKEND=vulkan COMPUSHADY_TEST_BACKEND=wgpu CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady --test compile_options sixteen -- --nocapture
```

Expected: pass, with no "skipped" line on this machine's GPU for D3D12 and Vulkan.
- If D3D12 shows `shader_16bit` false on a GPU that has native 16-bit ops, the OPTIONS4 query is wrong.
- If wgpu fails to create the pipeline, naga's SPIR-V front end rejects the 16-bit storage access. Report it with the error. Don't skip wgpu, since spec §3.4 says wgpu follows `SHADER_F16`.

- [ ] **Step 5: The full gate**

Run the full gate: W, WASM, L and M (Global Constraints). Expected:
- all pass, and the existing suites are unchanged;
- every pipeline now goes through `pipeline_blob`, so the Python suites on every backend are the regression check for the call sites;
- Vulkan device creation changed (the 16-bit features chain), so L's and M's (MoltenVK) Vulkan runs must create devices exactly as before.

Write in the report which devices report `shader_16bit` false. Also note the known edge (blob detection): a shader built with `enable_16bit_types` that uses no 16-bit type is accepted on a device without the capability.

- [ ] **Step 6: Commit**

```bash
git commit -m "Report and require 16-bit shader support" -- crates/compushady/src/types.rs crates/compushady/src/backend/d3d12/mod.rs crates/compushady/src/backend/vulkan/mod.rs crates/compushady/src/backend/metal/mod.rs crates/compushady/src/backend/wgpu/mod.rs crates/compushady/src/shaders/mod.rs crates/compushady/src/lib.rs crates/compushady/src/rasterizer.rs crates/compushady/src/raytracer.rs crates/compushady/tests/compile_options.rs
```

---

### Task 6: C API and Python

The Python package calls the C API through ctypes, so the Python tests are the C API's main tests. Unit tests inside the C API crate cover the options struct and the diagnostic getters without DXC.

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`
- Modify: `python/compushady/_native.py` (structs, `_sig`s, `_raise`, `compile_hlsl`, `reflect`)
- Modify: `python/compushady/__init__.py` (`Diagnostic`, `ShaderError`)
- Modify: `python/compushady/shaders/hlsl.py` (the keywords)
- Create: `test/test_compile_options.py`

**Interfaces:**
- Consumes: the Rust API of Tasks 1–5.
- Produces (C):

```rust
pub const COMPUSHADY_ERROR_SHADER: i32 = 12;
pub const COMPUSHADY_SEVERITY_ERROR: u32 = 0; pub const COMPUSHADY_SEVERITY_WARNING: u32 = 1; pub const COMPUSHADY_SEVERITY_NOTE: u32 = 2;
#[repr(C)] pub struct CompushadyDefine { pub name: *const c_char, pub value: *const c_char /* NULL or "" = -D NAME */ }
#[repr(C)] pub struct CompushadyIncludeFile { pub path: *const c_char, pub text: *const c_char }
pub type CompushadyIncludeCallback = Option<unsafe extern "C" fn(path: *const c_char, user: *mut c_void) -> *const c_char>;
pub type CompushadyIncludeFree = Option<unsafe extern "C" fn(text: *const c_char, user: *mut c_void)>;
/// A zeroed struct is the default compile.
#[repr(C)] pub struct CompushadyCompileOptions {
    pub defines: *const CompushadyDefine, pub defines_count: u32,
    pub include_dirs: *const *const c_char, pub include_dirs_count: u32,
    pub include_files: *const CompushadyIncludeFile, pub include_files_count: u32,
    pub include_callback: CompushadyIncludeCallback, pub include_free: CompushadyIncludeFree, pub include_user: *mut c_void,
    pub name: *const c_char,       // NULL = "<source>"
    pub hlsl_version: u32,         // 0 = DXC's default
    pub enable_16bit_types: u32,
    pub optimization: u32,         // 0 = default (O3), 1 = O0, 2 = O1, 3 = O2, 4 = O3
    pub debug_info: u32, pub warnings_as_errors: u32, pub row_major: u32,
    pub spirv_env: u32,            // 0 = automatic, 1 = Vulkan 1.1, 2 = 1.2, 3 = 1.3
}
#[repr(C)] pub struct CompushadyDiagnostic { pub file: *const c_char /* NULL = no location */, pub line: u32, pub column: u32, pub severity: u32, pub message: *const c_char }
compushady_compile_hlsl_with(source, entry_point, target, binary_type: u32, options: *const CompushadyCompileOptions /* NULL = defaults */, shader: *mut *mut CompushadyShader) -> i32
compushady_reflect_hlsl_with(source, entry_point, target, options: *const CompushadyCompileOptions, out_string: *mut *mut c_char) -> i32
compushady_last_diagnostic_count() -> u32
compushady_last_diagnostic(index: u32, out: *mut CompushadyDiagnostic) -> i32   // pointers valid until the next failing call on this thread
```

  Include lookup order: in-memory files, then the callback, then the directories in order.

- Produces (Python):

```python
compushady.Diagnostic          # namedtuple(file, line, column, severity, message); severity "error" | "warning" | "note"
compushady.ShaderError(ValueError)   # .diagnostics: list of Diagnostic
compushady.shaders.hlsl.compile(source, entry_point="main", target=None, target_type=0, *, defines=None, include_dirs=None,
    includes=None, name=None, hlsl_version=0, enable_16bit_types=False, optimization=3, debug_info=False,
    warnings_as_errors=False, row_major=False, spirv_env=None)
# defines: dict or list of pairs (values go through str(); None or "" = defined without a value)
# includes: dict {path: text} or callable path -> str | None; include_dirs: list of paths, tried in order
# optimization: 0..3; spirv_env: None, "vulkan1.1", "vulkan1.2" or "vulkan1.3"
```

- [ ] **Step 1: Write the C API unit tests (bottom of `crates/compushady-capi/src/lib.rs`)**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    const BROKEN_WGSL: &CStr = c"@compute @workgroup_size(1)\nfn main() {\n    let x = ;\n}\n";

    #[test]
    fn shader_errors_carry_diagnostics() {
        let mut shader = ptr::null_mut();
        let code = unsafe { compushady_compile_wgsl(BROKEN_WGSL.as_ptr(), c"main".as_ptr(), 1, &mut shader) };
        assert_eq!(code, COMPUSHADY_ERROR_SHADER);
        assert!(!unsafe { CStr::from_ptr(compushady_last_error()) }.to_bytes().is_empty());
        assert!(compushady_last_diagnostic_count() >= 1);
        let mut d = CompushadyDiagnostic { file: ptr::null(), line: 0, column: 0, severity: 99, message: ptr::null() };
        assert_eq!(unsafe { compushady_last_diagnostic(0, &mut d) }, COMPUSHADY_OK);
        assert_eq!((d.line, d.column, d.severity), (3, 13, COMPUSHADY_SEVERITY_ERROR));
        assert_eq!(unsafe { CStr::from_ptr(d.file) }, c"<source>");
        assert!(!unsafe { CStr::from_ptr(d.message) }.to_bytes().is_empty());
        assert_eq!(unsafe { compushady_last_diagnostic(999, &mut d) }, COMPUSHADY_ERROR_VALUE);
        // A failure that isn't a shader's clears them.
        let code = unsafe { compushady_compile_wgsl(BROKEN_WGSL.as_ptr(), c"main".as_ptr(), 99, &mut shader) };
        assert_eq!(code, COMPUSHADY_ERROR_VALUE);
        assert_eq!(compushady_last_diagnostic_count(), 0);
    }

    unsafe extern "C" fn callback(path: *const c_char, _user: *mut c_void) -> *const c_char {
        if unsafe { CStr::from_ptr(path) } == c"cb.hlsl" { c"uint C() { return 4; }".as_ptr() } else { ptr::null() }
    }

    #[test]
    fn options_struct() {
        let defines = [CompushadyDefine { name: c"A".as_ptr(), value: c"1".as_ptr() }, CompushadyDefine { name: c"B".as_ptr(), value: ptr::null() }];
        let files = [CompushadyIncludeFile { path: c"./lib\\a.hlsl".as_ptr(), text: c"uint A() { return 2; }".as_ptr() }];
        let mut c = CompushadyCompileOptions::zeroed();
        c.defines = defines.as_ptr();
        c.defines_count = 2;
        c.include_files = files.as_ptr();
        c.include_files_count = 1;
        c.include_callback = Some(callback);
        c.name = c"main.hlsl".as_ptr();
        c.hlsl_version = 2018;
        c.enable_16bit_types = 1;
        c.optimization = 2;
        c.debug_info = 1;
        c.warnings_as_errors = 1;
        c.row_major = 1;
        c.spirv_env = 3;
        let o = unsafe { compile_options(&c) }.unwrap();
        assert_eq!(o.defines, vec![("A".to_string(), "1".to_string()), ("B".to_string(), String::new())]);
        let r = o.includes.as_ref().unwrap();
        assert_eq!(r.resolve("lib/a.hlsl").as_deref(), Some("uint A() { return 2; }"));
        assert_eq!(r.resolve("cb.hlsl").as_deref(), Some("uint C() { return 4; }"));
        assert_eq!(r.resolve("nope.hlsl"), None);
        assert_eq!(o.name.as_deref(), Some("main.hlsl"));
        assert_eq!((o.hlsl_version, o.optimization, o.spirv_env), (2018, cs::shaders::Optimization::O1, Some(cs::shaders::SpirvEnv::Vulkan1_3)));
        assert!(o.enable_16bit_types && o.debug_info && o.warnings_as_errors && o.row_major);

        let z = unsafe { compile_options(&CompushadyCompileOptions::zeroed()) }.unwrap();
        assert!(z.defines.is_empty() && z.includes.is_none() && z.name.is_none() && z.hlsl_version == 0);
        assert!(z.optimization == cs::shaders::Optimization::O3 && z.spirv_env.is_none() && !z.debug_info);

        c.optimization = 9;
        assert_eq!(unsafe { compile_options(&c) }.err(), Some(COMPUSHADY_ERROR_VALUE));
    }
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady-capi`
Expected: compile errors (the new names). If the cdylib-only crate does not build its unit-test harness, report it rather than changing `crate-type`.

- [ ] **Step 2: Implement the C side**

- Constants beside `COMPUSHADY_ERROR_COMPILER`: `COMPUSHADY_ERROR_SHADER` and the three severities (values above). Update the crate doc's conventions list with one line: shader failures return 12, and their diagnostics are read with `compushady_last_diagnostic*`.
- Imports: `c_void` is imported at the top of the crate only inside one function today. Change the top import to `use std::ffi::{CStr, CString, c_char, c_void};` (the new callback types, `include_user` and `CIncludes` use it). Then drop the function-local `use std::ffi::c_void;` it makes redundant, and simplify the `std::ffi::c_void` paths in `compushady_metal_create_layer` only if the compiler warns.
- Thread-local diagnostics beside `LAST_ERROR`:

```rust
struct StoredDiagnostic {
    file: Option<CString>,
    line: u32,
    column: u32,
    severity: u32,
    message: CString,
}

thread_local! {
    static LAST_DIAGNOSTICS: RefCell<Vec<StoredDiagnostic>> = const { RefCell::new(Vec::new()) };
}

fn c_string(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap_or_default()
}
```

- `set_error` also clears them: `LAST_DIAGNOSTICS.with(|d| d.borrow_mut().clear());`.
- `fn fail` maps `cs::Error::Shader { .. } => COMPUSHADY_ERROR_SHADER` (replacing Task 1's temporary arm). `fn fail_shader` (used by `shader_out` and `reflection_out`) stays as it is: its `Compiler` arm keeps code 11 for a missing DXC, and its fallback calls `fail`, which stores the diagnostics. Don't add a second diagnostics store in `fail_shader`. After `set_error`, store the diagnostics:

```rust
fn fail(e: cs::Error) -> i32 {
    let code = match &e { /* … */ cs::Error::Shader { .. } => COMPUSHADY_ERROR_SHADER };
    let code = set_error(code, e.to_string());
    if let cs::Error::Shader { diagnostics, .. } = &e {
        let stored = diagnostics
            .iter()
            .map(|d| StoredDiagnostic {
                file: d.file.as_deref().map(c_string),
                line: d.line,
                column: d.column,
                severity: match d.severity {
                    cs::Severity::Error => COMPUSHADY_SEVERITY_ERROR,
                    cs::Severity::Warning => COMPUSHADY_SEVERITY_WARNING,
                    cs::Severity::Note => COMPUSHADY_SEVERITY_NOTE,
                },
                message: c_string(&d.message),
            })
            .collect();
        LAST_DIAGNOSTICS.with(|d| *d.borrow_mut() = stored);
    }
    code
}
```

- Getters, after `compushady_last_error`:

```rust
/// Diagnostics of the last shader compile failure (`COMPUSHADY_ERROR_SHADER`) on this thread;
/// any other failure clears them.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_last_diagnostic_count() -> u32 {
    LAST_DIAGNOSTICS.with(|d| d.borrow().len() as u32)
}

/// Diagnostic `index` of the last shader failure. Its strings stay valid until the next failing
/// call on this thread. A bad index or NULL `out` returns `COMPUSHADY_ERROR_VALUE` without
/// touching the thread's error state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_last_diagnostic(index: u32, out: *mut CompushadyDiagnostic) -> i32 {
    let Some(out) = (unsafe { out.as_mut() }) else { return COMPUSHADY_ERROR_VALUE };
    LAST_DIAGNOSTICS.with(|d| match d.borrow().get(index as usize) {
        Some(s) => {
            *out = CompushadyDiagnostic {
                file: s.file.as_ref().map_or(ptr::null(), |f| f.as_ptr()),
                line: s.line,
                column: s.column,
                severity: s.severity,
                message: s.message.as_ptr(),
            };
            COMPUSHADY_OK
        }
        None => COMPUSHADY_ERROR_VALUE,
    })
}
```

- The structs as listed in Interfaces, plus:

```rust
impl CompushadyCompileOptions {
    fn zeroed() -> Self {
        // SAFETY: every field is an integer, a raw pointer or an Option of a function pointer;
        // all-zero is 0 / NULL / None.
        unsafe { std::mem::zeroed() }
    }
}

/// The include sources of a CompushadyCompileOptions, tried in order: files, callback, directories.
struct CIncludes {
    files: cs::shaders::IncludeMap,
    callback: CompushadyIncludeCallback,
    free: CompushadyIncludeFree,
    user: *mut c_void,
    dirs: Vec<cs::shaders::IncludeDir>,
}

// The callback is the caller's; compiles call it on the calling thread only.
unsafe impl Send for CIncludes {}
unsafe impl Sync for CIncludes {}

impl cs::shaders::IncludeResolver for CIncludes {
    fn resolve(&self, path: &str) -> Option<String> {
        if let Some(text) = self.files.resolve(path) {
            return Some(text);
        }
        if let Some(callback) = self.callback {
            let c_path = CString::new(path).ok()?;
            let text = unsafe { callback(c_path.as_ptr(), self.user) };
            if !text.is_null() {
                let owned = unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned();
                if let Some(free) = self.free {
                    unsafe { free(text, self.user) };
                }
                return Some(owned);
            }
        }
        self.dirs.iter().find_map(|d| d.resolve(path))
    }
}

/// `CompileOptions` from the C struct (NULL = the defaults).
unsafe fn compile_options(c: *const CompushadyCompileOptions) -> Result<cs::shaders::CompileOptions, i32> {
    use cs::shaders::{CompileOptions, Optimization, SpirvEnv};
    let Some(c) = (unsafe { c.as_ref() }) else { return Ok(CompileOptions::default()) };
    let mut o = CompileOptions::default();
    if c.defines_count > 0 {
        let defines = unsafe { array_arg(c.defines, c.defines_count)? };
        for d in defines {
            let name = unsafe { str_arg(d.name)? }.to_string();
            let value = if d.value.is_null() { String::new() } else { unsafe { str_arg(d.value)? }.to_string() };
            o.defines.push((name, value));
        }
    }
    let mut files = Vec::new();
    for f in unsafe { array_arg(c.include_files, c.include_files_count)? } {
        files.push((unsafe { str_arg(f.path)? }.to_string(), unsafe { str_arg(f.text)? }.to_string()));
    }
    let mut dirs = Vec::new();
    for d in unsafe { array_arg(c.include_dirs, c.include_dirs_count)? } {
        dirs.push(cs::shaders::IncludeDir::new(unsafe { str_arg(*d)? }));
    }
    if !files.is_empty() || !dirs.is_empty() || c.include_callback.is_some() {
        o.includes = Some(std::sync::Arc::new(CIncludes { files: cs::shaders::IncludeMap::new(files), callback: c.include_callback, free: c.include_free, user: c.include_user, dirs }));
    }
    if !c.name.is_null() {
        o.name = Some(unsafe { str_arg(c.name)? }.to_string());
    }
    o.hlsl_version = c.hlsl_version;
    o.enable_16bit_types = c.enable_16bit_types != 0;
    o.optimization = match c.optimization {
        0 | 4 => Optimization::O3,
        1 => Optimization::O0,
        2 => Optimization::O1,
        3 => Optimization::O2,
        v => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid optimization level {v}"))),
    };
    o.debug_info = c.debug_info != 0;
    o.warnings_as_errors = c.warnings_as_errors != 0;
    o.row_major = c.row_major != 0;
    o.spirv_env = match c.spirv_env {
        0 => None,
        1 => Some(SpirvEnv::Vulkan1_1),
        2 => Some(SpirvEnv::Vulkan1_2),
        3 => Some(SpirvEnv::Vulkan1_3),
        v => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid SPIR-V target {v}"))),
    };
    Ok(o)
}
```

  `array_arg` is new. The existing `handles(…)` helper takes `*const *const T` and returns object references, so it doesn't fit arrays of structs.

```rust
/// `count` items at `p` (NULL with count 0 is empty).
unsafe fn array_arg<'a, T>(p: *const T, count: u32) -> Result<&'a [T], i32> {
    if count == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL array".into()));
    }
    Ok(unsafe { slice::from_raw_parts(p, count as usize) })
}
```

- The two functions, beside `compushady_compile_hlsl` and `compushady_reflect_hlsl`:

```rust
/// `compushady_compile_hlsl` with compile options (`options` may be NULL: the defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compile_hlsl_with(source: *const c_char, entry_point: *const c_char, target: *const c_char, binary_type: u32, options: *const CompushadyCompileOptions, shader: *mut *mut CompushadyShader) -> i32 {
    guard(|| {
        let t = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let (s, e, tg) = unsafe { (str_arg(source)?, str_arg(entry_point)?, str_arg(target)?) };
        let o = unsafe { compile_options(options)? };
        unsafe { shader_out(shader, cs::shaders::compile_hlsl_with(s, e, tg, &o, t)) }
    })
}

/// `compushady_reflect_hlsl` with compile options (`options` may be NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_hlsl_with(source: *const c_char, entry_point: *const c_char, target: *const c_char, options: *const CompushadyCompileOptions, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let (s, e, t) = unsafe { (str_arg(source)?, str_arg(entry_point)?, str_arg(target)?) };
        let o = unsafe { compile_options(options)? };
        unsafe { reflection_out(out_string, cs::shaders::reflect_hlsl_with(s, e, t, &o)) }
    })
}
```

Run: `CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo test -j 8 -p compushady-capi`
Expected: both tests pass. The WGSL case needs no DXC.

- [ ] **Step 3: Write `test/test_compile_options.py`**

It mirrors spec §6.8's Python list: §6.1 defines, §6.2 includes (dict, callable, directories), §6.4 diagnostics (named file, `#line`, include-chain note, `warnings_as_errors`, WGSL) and §6.5 (missing DXC), plus reflection under defines. The sources and expected values are those of the Rust tests, so both front ends are held to the same locations. §6.1's one-compile-per-target has no Python counterpart: Python has no lazy `Shader`.

```python
import os
import struct
import subprocess
import sys
import tempfile
import unittest

from compushady import HEAP_READBACK, Buffer, Compute, ShaderError
from compushady._native import reflect
from compushady.shaders import hlsl, wgsl
import compushady.config

compushady.config.set_debug(True)

VALUE_SHADER = """RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef EXTRA
    output[0] = VALUE + 100;
#else
    output[0] = VALUE;
#endif
}
"""

INCLUDING = """#include "lib/a.hlsl"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A() * 100 + B() * 10 + 1; }
"""

FILES = {"lib/a.hlsl": '#include "b.hlsl"\nuint A() { return 2; }\n', "lib/b.hlsl": "uint B() { return 3; }\n"}

# The error is on line 7, column 5.
BROKEN = """RWStructuredBuffer<uint> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = 1;
    missing = 2;
}
"""

EXTRA_SHADER = """#ifdef USE_EXTRA
StructuredBuffer<uint> extra : register(t0);
#endif
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef USE_EXTRA
    output[0] = extra[0];
#else
    output[0] = 1;
#endif
}
"""


def run(shader):
    out = Buffer(4, stride=4)
    readback = Buffer(4, HEAP_READBACK)
    Compute(shader, uav=[out]).dispatch(1, 1, 1)
    out.copy_to(readback)
    return struct.unpack("I", readback.readback())[0]


class CompileOptionsTests(unittest.TestCase):
    def test_defines(self):
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": "7"})), 7)
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines=[("VALUE", 9)])), 9)
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": 5, "EXTRA": ""})), 105)
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": 5, "EXTRA": None})), 105)

    def test_includes_dict(self):
        self.assertEqual(run(hlsl.compile(INCLUDING, includes=FILES)), 231)

    def test_includes_callable(self):
        asked = []

        def resolve(path):
            asked.append(path)
            return FILES.get(path)

        self.assertEqual(run(hlsl.compile(INCLUDING, includes=resolve)), 231)
        self.assertIn("lib/b.hlsl", asked)

    def test_include_dirs(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "lib"))
            for path, text in FILES.items():
                with open(os.path.join(root, *path.split("/")), "w") as f:
                    f.write(text)
            self.assertEqual(run(hlsl.compile(INCLUDING, include_dirs=[root])), 231)

    def test_diagnostics(self):
        with self.assertRaises(ValueError) as ctx:
            hlsl.compile(BROKEN, name="pass.hlsl")
        error = ctx.exception
        self.assertIsInstance(error, ShaderError)
        self.assertIn("missing", str(error))
        d = error.diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("pass.hlsl", 7, 5, "error"))

    def test_missing_include(self):
        files = {"lib/a.hlsl": 'uint A() { return 2; }\n#include "missing.hlsl"\n'}
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(INCLUDING, includes=files)
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.severity), ("lib/a.hlsl", 2, "error"))

    def test_line_directive(self):
        # Spec §6.4: `#line` remaps the location of code after it.
        source = 'RWStructuredBuffer<uint> output : register(u0);
#line 1 "override.hlsl"
[numthreads(1, 1, 1)]
void main()
{   missing = 2; }
'
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source)
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("override.hlsl", 3, 5, "error"))

    def test_include_chain_note(self):
        # Spec §6.4: an error inside an include, plus a note for the including line.
        source = '#include "lib/bad.hlsl"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = Bad(); }
'
        files = {"lib/bad.hlsl": "uint Bad()
{
    return missing;
}
"}
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source, name="main.hlsl", includes=files)
        diagnostics = ctx.exception.diagnostics
        d = diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("lib/bad.hlsl", 3, 12, "error"))
        self.assertTrue(any(n.severity == "note" and n.file == "main.hlsl" and n.line == 1 for n in diagnostics), diagnostics)

    def test_warnings_as_errors(self):
        # Spec §6.4: a shader that only warns (implicit truncation, line 6) compiles, and fails with -WX.
        source = """RWStructuredBuffer<float2> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    float4 v = float4(1, 2, 3, 4);
    float2 t = v;
    output[0] = t;
}
"""
        hlsl.compile(source)
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source, warnings_as_errors=True)
        self.assertTrue(any(d.severity == "error" and d.line == 6 for d in ctx.exception.diagnostics), ctx.exception.diagnostics)

    def test_wgsl_error(self):
        source = "@compute @workgroup_size(1)\nfn main() {\n    let x = ;\n}\n"
        with self.assertRaises(ShaderError) as ctx:
            wgsl.compile(source)
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("<source>", 3, source.splitlines()[2].index(";") + 1, "error"))

    def test_reflection_under_defines(self):
        self.assertIn("extra", reflect(hlsl.compile(EXTRA_SHADER, defines={"USE_EXTRA": ""})))
        self.assertNotIn("extra", reflect(hlsl.compile(EXTRA_SHADER)))

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            hlsl.compile(VALUE_SHADER, defines={"VALUE": 1}, optimization=7)
        with self.assertRaises(ValueError):
            hlsl.compile(VALUE_SHADER, defines={"VALUE": 1}, spirv_env="vulkan9")

    def test_missing_dxc(self):
        # DXC is loaded once per process: try the missing library in a fresh interpreter.
        script = (
            "import compushady\n"
            "from compushady.shaders import hlsl\n"
            "try:\n"
            "    hlsl.compile('[numthreads(1, 1, 1)] void main() {}')\n"
            "except compushady.ShaderError:\n"
            "    print('ShaderError')\n"
            "except ValueError:\n"
            "    print('ValueError')\n"
        )
        missing = os.path.join(tempfile.gettempdir(), "compushady-no-such-dir", "dxcompiler")
        env = dict(os.environ, COMPUSHADY_DXC_PATH=missing)
        out = subprocess.run([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(out.stdout.decode().strip(), "ValueError", out.stderr.decode())


if __name__ == "__main__":
    unittest.main()
```

Run it (Windows, Vulkan, after building the library: `cargo build -j 8 --release -p compushady-capi`):

```bash
cd test && COMPUSHADY_NATIVE_LIB=R:/cs-shaderopts-target/release/compushady_native.dll COMPUSHADY_BACKEND=vulkan PYTHONPATH=../python python -m unittest test_compile_options; cd ..
```

Expected: `ImportError` on `ShaderError`.

- [ ] **Step 4: Implement the Python side**

`__init__.py`: add `import collections` to the imports. After `HeapException`:

```python
Diagnostic = collections.namedtuple("Diagnostic", ["file", "line", "column", "severity", "message"])
Diagnostic.__doc__ = """One message of a failed compile: ``severity`` is "error", "warning" or "note"; ``file`` is
None and ``line``/``column`` are 0 when the compiler gave no location."""


class ShaderError(ValueError):
    """A shader failed to compile (a ``ValueError``, as compile errors always were).
    ``diagnostics`` lists :data:`Diagnostic` tuples parsed from the compiler's output."""

    def __init__(self, message, diagnostics=()):
        super().__init__(message)
        self.diagnostics = list(diagnostics)
```

`_native.py`:
- Structures, defined before the `_sig` declarations that use them:

```python
_INCLUDE_CALLBACK = ctypes.CFUNCTYPE(_vp, _cstr, _vp)
_INCLUDE_FREE = ctypes.CFUNCTYPE(None, _vp, _vp)


class _Define(ctypes.Structure):
    _fields_ = [("name", _cstr), ("value", _cstr)]


class _IncludeFile(ctypes.Structure):
    _fields_ = [("path", _cstr), ("text", _cstr)]


class _CompileOptions(ctypes.Structure):
    _fields_ = [
        ("defines", ctypes.POINTER(_Define)),
        ("defines_count", _u32),
        ("include_dirs", ctypes.POINTER(_cstr)),
        ("include_dirs_count", _u32),
        ("include_files", ctypes.POINTER(_IncludeFile)),
        ("include_files_count", _u32),
        ("include_callback", _INCLUDE_CALLBACK),
        ("include_free", _INCLUDE_FREE),
        ("include_user", _vp),
        ("name", _cstr),
        ("hlsl_version", _u32),
        ("enable_16bit_types", _u32),
        ("optimization", _u32),
        ("debug_info", _u32),
        ("warnings_as_errors", _u32),
        ("row_major", _u32),
        ("spirv_env", _u32),
    ]


class _Diagnostic(ctypes.Structure):
    _fields_ = [("file", _cstr), ("line", _u32), ("column", _u32), ("severity", _u32), ("message", _cstr)]
```

- Signatures, beside `compushady_compile_hlsl` and `compushady_reflect_hlsl`:

```python
_sig("compushady_compile_hlsl_with", [_cstr, _cstr, _cstr, _u32, ctypes.POINTER(_CompileOptions), _out])
_sig("compushady_reflect_hlsl_with", [_cstr, _cstr, _cstr, ctypes.POINTER(_CompileOptions), _out])
_sig("compushady_last_diagnostic_count", [], _u32)
_sig("compushady_last_diagnostic", [_u32, ctypes.POINTER(_Diagnostic)])
```

- Building the struct:

```python
_SPIRV_ENVS = {None: 0, "vulkan1.1": 1, "vulkan1.2": 2, "vulkan1.3": 3}


def _options_struct(defines=None, include_dirs=None, includes=None, name=None, hlsl_version=0, enable_16bit_types=False,
                    optimization=3, debug_info=False, warnings_as_errors=False, row_major=False, spirv_env=None):
    """``(struct, keepalive)`` for compushady_*_with, or ``(None, None)`` when every option is the
    default (then the plain functions run, exactly as before)."""
    if optimization not in (0, 1, 2, 3):
        raise ValueError("optimization must be 0, 1, 2 or 3, got {0!r}".format(optimization))
    if spirv_env not in _SPIRV_ENVS:
        raise ValueError("spirv_env must be None, 'vulkan1.1', 'vulkan1.2' or 'vulkan1.3', got {0!r}".format(spirv_env))
    if includes is not None and not (isinstance(includes, dict) or callable(includes)):
        raise ValueError("includes must be a dict {path: text} or a callable path -> text or None")
    if (not defines and not include_dirs and includes is None and name is None and not hlsl_version and not enable_16bit_types
            and optimization == 3 and not debug_info and not warnings_as_errors and not row_major and spirv_env is None):
        return None, None
    keep = []
    options = _CompileOptions()
    if defines:
        pairs = list(defines.items()) if isinstance(defines, dict) else list(defines)
        array = (_Define * len(pairs))()
        for i, (key, value) in enumerate(pairs):
            array[i].name = str(key).encode("utf8")
            array[i].value = ("" if value is None else str(value)).encode("utf8")
        keep.append(array)
        options.defines, options.defines_count = array, len(pairs)
    if isinstance(include_dirs, (str, bytes, os.PathLike)):
        include_dirs = [include_dirs]
    if include_dirs:
        dirs = (_cstr * len(include_dirs))(*[os.fspath(d).encode("utf8") for d in include_dirs])
        keep.append(dirs)
        options.include_dirs, options.include_dirs_count = dirs, len(include_dirs)
    if isinstance(includes, dict):
        files = (_IncludeFile * len(includes))()
        for i, (path, text) in enumerate(includes.items()):
            files[i].path = path.encode("utf8")
            files[i].text = text.encode("utf8")
        keep.append(files)
        options.include_files, options.include_files_count = files, len(includes)
    elif includes is not None:
        texts = []

        def call(path, user):
            text = includes(path.decode("utf8"))
            if text is None:
                return None
            buffer = ctypes.create_string_buffer(text.encode("utf8") if isinstance(text, str) else bytes(text))
            texts.append(buffer)
            return ctypes.addressof(buffer)

        callback = _INCLUDE_CALLBACK(call)
        keep += [callback, texts]
        options.include_callback = callback
    if name is not None:
        options.name = name.encode("utf8")
    options.hlsl_version = hlsl_version
    options.enable_16bit_types = int(bool(enable_16bit_types))
    options.optimization = optimization + 1
    options.debug_info = int(bool(debug_info))
    options.warnings_as_errors = int(bool(warnings_as_errors))
    options.row_major = int(bool(row_major))
    options.spirv_env = _SPIRV_ENVS[spirv_env]
    return options, keep
```

- `compile_hlsl` and `reflect`:

```python
def compile_hlsl(source, entry_point, binary_type, target="cs_6_0", options=None):
    struct, keep = _options_struct(**(options or {}))
    args = (source.encode("utf8"), entry_point.encode("utf8"), target.encode("utf8"), binary_type)
    if struct is None:
        handle = _create(_lib.compushady_compile_hlsl, *args)
    else:
        handle = _create(_lib.compushady_compile_hlsl_with, *(args + (ctypes.byref(struct),)))
    shader = _shader(handle)
    shader._source = ("hlsl", source, entry_point, target, options)
    return shader
```

  In `reflect`, the `kind == "hlsl"` branch becomes:

```python
        if kind == "hlsl":
            args = [s.encode("utf8") for s in source[1:4]]
            struct, keep = _options_struct(**((source[4] if len(source) > 4 else None) or {}))
            if struct is None:
                ptr = _create(_lib.compushady_reflect_hlsl, *args)
            else:
                ptr = _create(_lib.compushady_reflect_hlsl_with, *(args + [ctypes.byref(struct)]))
```

- `_raise`: code 12 before the `(7, 11)` branch. The diagnostics are read first, while they are still the thread's:

```python
_SEVERITIES = {0: "error", 1: "warning", 2: "note"}


def _last_diagnostics():
    import compushady

    diagnostics = []
    for i in range(_lib.compushady_last_diagnostic_count()):
        d = _Diagnostic()
        if _lib.compushady_last_diagnostic(i, ctypes.byref(d)) == 0:
            diagnostics.append(
                compushady.Diagnostic(
                    d.file.decode("utf8", "replace") if d.file else None,
                    d.line,
                    d.column,
                    _SEVERITIES.get(d.severity, "error"),
                    (d.message or b"").decode("utf8", "replace"),
                )
            )
    return diagnostics
```

  and in `_raise`:

```python
    if code == 12:
        import compushady

        raise compushady.ShaderError(message, _last_diagnostics())
```

`shaders/hlsl.py`:

```python
def compile(source, entry_point="main", target=None, target_type=0, *, defines=None, include_dirs=None, includes=None,
            name=None, hlsl_version=0, enable_16bit_types=False, optimization=3, debug_info=False,
            warnings_as_errors=False, row_major=False, spirv_env=None):
    """Compile for the current backend. ``target_type=SHADER_TARGET_TYPE_LIB`` (or a
    ``lib_6_x`` target) makes a ray tracing shader library (every ``[shader("...")]``).

    ``defines`` is a dict or a list of pairs (None or "" defines the name without a value);
    ``includes`` is a dict ``{path: text}`` or a callable ``path -> text or None``;
    ``include_dirs`` are tried in order after it; ``name`` is the main file's name in error
    messages (includes resolve relative to it). ``optimization`` is 0..3, ``spirv_env`` one of
    "vulkan1.1", "vulkan1.2", "vulkan1.3". Errors raise ``compushady.ShaderError``."""
    if target is None:
        target = "lib_6_3" if target_type == 1 else "cs_6_0"
    if target.startswith("lib_"):
        entry_point = ""
    options = dict(defines=defines, include_dirs=include_dirs, includes=includes, name=name, hlsl_version=hlsl_version,
                   enable_16bit_types=enable_16bit_types, optimization=optimization, debug_info=debug_info,
                   warnings_as_errors=warnings_as_errors, row_major=row_major, spirv_env=spirv_env)
    return _compile_hlsl(source, entry_point, get_backend().get_shader_binary_type(), target, options)
```

- [ ] **Step 5: Run the Python suite, then the full gate**

```bash
CARGO_TARGET_DIR=R:/cs-shaderopts-target cargo build -j 8 --release -p compushady-capi
# GPU check first
cd test && for b in d3d12 vulkan wgpu; do COMPUSHADY_NATIVE_LIB=R:/cs-shaderopts-target/release/compushady_native.dll COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest test_compile_options 2>&1 | tail -3; done; cd ..
cd test && for b in d3d12 vulkan wgpu; do COMPUSHADY_NATIVE_LIB=R:/cs-shaderopts-target/release/compushady_native.dll COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done; cd ..
```

Expected: `OK` for the new file on each backend. The whole suite equals the baseline plus the new tests: compile errors that used to raise `ValueError` still do.

Then run the full gate: W, WASM, L and M (Global Constraints). L and M matter most in this task: `_CompileOptions` and `_Diagnostic` must match the `#[repr(C)]` layout on Linux and macOS (LP64) as well as on Windows (LLP64). `test_compile_options` must be `OK` on every backend, including Python on wgpu on Linux and the Mac.

- [ ] **Step 6: Commit**

```bash
git add -- test/test_compile_options.py
git commit -m "Compile options and shader diagnostics in the C API and Python" -- crates/compushady-capi/src/lib.rs python/compushady/_native.py python/compushady/__init__.py python/compushady/shaders/hlsl.py test/test_compile_options.py
```

---

### Task 7: Docs and the final cross-platform gate

**Files:**
- Modify: `crates/compushady/README.md` (Shaders section), `README.md` (Python shader compilers section), `crates/compushady/src/shaders/mod.rs` (module doc, if Task 2 left it short)

**Interfaces:**
- Consumes: everything above.
- Produces: nothing for other tasks.

- [ ] **Step 1: Docs**

- `crates/compushady/README.md`, Shaders section:
  - a `hlsl_with` example with a define and an `IncludeMap` from `include_str!`;
  - one line on `IncludeDir`, `name` and `#line`;
  - a short `Error::Shader` paragraph: match it to read `diagnostics`; `Error::Compiler` now means DXC itself is missing or broken (spec §7: code that matched `Error::Compiler(_)` for bad shaders must match `Error::Shader { .. }`);
  - `Capabilities::shader_16bit` for `enable_16bit_types`.
- `README.md`, next to the `hlsl.compile` bullet:
  - the new keywords, one line each, as in the `hlsl.py` docstring;
  - `compushady.ShaderError` (a `ValueError`) with `.diagnostics`.
- `crates/compushady-capi/src/lib.rs` crate doc already gained its line in Task 6. Check that it names `compushady_compile_hlsl_with` and the getters.

- [ ] **Step 2: Final gate on every platform and backend**

Run the full gate one last time from a fresh `git archive` on each platform: W, WASM, L and M (Global Constraints). The `run_tests*.sh` and `.bat` scripts at the repo root may also be run, but they don't replace the gate's per-backend Python loops: none of them covers wgpu.

Expected: every suite passes on every platform and backend, and the existing suites' counts equal Task 1's baseline plus the new tests. Write the counts per platform and backend into the Task 7 report, not into the commit message.

- [ ] **Step 3: Commit**

```bash
git commit -m "Document shader compile options and diagnostics" -- crates/compushady/README.md README.md crates/compushady/src/shaders/mod.rs
```

---

## Spec coverage

| Spec | Task |
|---|---|
| §3.1 `CompileOptions`, `Optimization`, `SpirvEnv`, `IncludeResolver`, builders | 2 |
| §3.1 `IncludeDir`, `IncludeMap` | 3 |
| §3.2 `hlsl_with`, `compile_hlsl_with`, `reflect_hlsl_with`; options owned by the `Shader`; reflection with options | 2 |
| §3.2 Metal ray tracing libraries with options | 4 |
| §3.2 `spirv_env` override of the automatic Vulkan 1.2 | 2 (`compile_with_options`, `explicit_spirv_env_on_ray_queries`) |
| §3.3 `Diagnostic`, `Severity`, `Error::Shader`; the failure table; at least one diagnostic | 1 |
| §3.4 `shader_16bit` and `Error::Unsupported` at pipeline creation | 5 (`sixteen_bit_blobs_need_the_capability` covers the refusal) |
| §4 include handler, per compile, `E_FAIL` without a resolver | 3 |
| §4 main file name, argument order, drop-and-retry kept, debug flags per target | 2 (retry moved to `Error::Shader` in 1) |
| §5 Python, C (struct, `_with`, code 12, getters), `_raise` | 6 |
| §5 JS | deferred by user ruling 2026-11-29 (follow-ups) |
| §6.1–6.7 | 2, 3, 5 (Rust); 1 for 6.4's WGSL case and 6.5 |
| §6.8 | 6 (Python mirrors 6.1 defines, 6.2, 6.4 in full, 6.5; C); JS deferred by user ruling 2026-11-29 |
| §7 compatibility | 1 (baseline gate, pre-change blob fixtures in `default_blobs.rs`), 2 (`default_blobs` against `compile_hlsl_with`/`hlsl_with` defaults, `default_options_add_no_arguments`), 4 (`default_library_blobs_are_unchanged`), 7 (final counts) |
| §8 backends: only the capability | 5 |

## Spec ambiguities resolved in this plan

- **JS (spec §5, §6.8):** deferred entirely by user ruling 2026-11-29.
- **`__FILE__` without a `name`** (§3.1 vs §7), user ruling 2026-11-29: DXC gets no file name, so its arguments stay identical and `__FILE__` stays `hlsl.hlsl`. Diagnostics say `"<source>"`.
- **IDxcCompiler3 has no source-name parameter** (§4): the name goes in as DXC's positional input-file argument, the last of the option arguments.
- **Debug info for MSL and GLSL** (§3.1): the SPIR-V compiled for SPIRV-Cross gets no debug flags.
- **SPIR-V debug test** (§6.6): DXC's default target is Vulkan 1.0, which only gets `-Zi` (§4), so the `NonSemantic.Shader.DebugInfo` check sets `spirv_env: Vulkan1_2`.
- **"Syntax error at 7:5"** (§6.4): the test uses an undeclared identifier, which pins the column exactly.
- **Include notes** (§3.3): clang prints "In file included from" before the error. Those notes are moved after the error they introduce, so the first diagnostic is always the error, as §6.2 requires.
- **Metal ray tracing libraries with includes** (§3.2): a resolver can't travel in the blob that C and Python pass around. The library's include files are recorded by a probe SPIR-V compile and stored in the blob; default options leave the blob byte-identical.
- **16-bit detection at pipeline creation** (§3.4): from the blob. SPIR-V 16-bit capabilities and the DXIL SFI0 native-16-bit flag are checked; MSL is not, since Metal always supports 16-bit types.
- **C details** (§5): a zeroed struct means the defaults. `optimization` is 0 for the default, then 1–4 for O0–O3; `spirv_env` is 0 for automatic. Includes are looked up in files, then the callback, then the directories.
- **Python details** (§5): `optimization` is 0–3 and `includes` is a dict or a callable. `ShaderError` and `Diagnostic` live in `compushady`, and severities are strings.
- **Shader errors outside `compushady::shaders`**: the wgpu backend's raw-WGSL-blob parse errors stay `Error::Value`, since the spec's table covers the shader compilers.
- **A main `name` starting with `-`** is passed as `./name`, so DXC doesn't read it as an option; diagnostics strip the `./`.
- **The compile error test (§6.5)** runs DXC loading in a child process, in both Rust and Python, because DXC loads once per process.

## Known limits left as follow-ups (review minor findings not fixed here)

- JS (user ruling 2026-11-29): no structured `diagnostics` on `wgsl.compile`/`glsl.compile` errors, and no `hlsl()` with compile options. The latter needs DXC running in wasm.
- Errors in the Metal ray tracing emulation's prelude and epilogue are reported as `<source>` lines, because `#line 1` carries no file name (m-2).
- On D3D12, DXC errors in naga-generated HLSL (WGSL/GLSL → DXIL) are reported as `<source>`, not as a generated-code name like `<msl>` (m-3).
- `IncludeDir` refuses absolute include paths, so an absolute `name` doesn't work with it. This is documented on `CompileOptions::name` (m-16).
- Python and C can't query `Capabilities::shader_16bit`; they learn of it only through `NotImplementedError` at pipeline creation (m-18).
- The include-directory tests don't clean up their temp directory when they panic.
