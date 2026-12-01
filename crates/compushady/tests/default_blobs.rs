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
        let with = shaders::compile_hlsl_with(SHADER, "main", "cs_6_0", &shaders::CompileOptions::default(), t).unwrap().code;
        assert!(with == expected, "{t:?}: compile_hlsl_with(default) differs from the pre-change fixture {file}");
        let lazy = shaders::hlsl_with(SHADER, "main", "cs_6_0", shaders::CompileOptions::default()).compile(t).unwrap().code.clone();
        assert!(lazy == expected, "{t:?}: hlsl_with(default) differs from the pre-change fixture {file}");
    }
}
