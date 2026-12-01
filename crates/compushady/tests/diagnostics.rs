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
