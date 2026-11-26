//! Compile the HLSL compute shader to SPIR-V with DXC on the build machine.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/mandelbrot.hlsl");
    println!("cargo:rerun-if-env-changed=COMPUSHADY_DXC_PATH");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("mandelbrot.spv");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("android") {
        // The app only exists on Android; keep workspace builds working without DXC.
        std::fs::write(out, []).unwrap();
        return;
    }
    if std::env::var_os("COMPUSHADY_DXC_PATH").is_none() {
        // Source checkouts: the DXC fetched by scripts/fetch_dxc.py for this (host) machine.
        let host = if cfg!(windows) { "windows-x64" } else { "linux-x64" };
        let dxc = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../third_party/dxc").join(host);
        unsafe { std::env::set_var("COMPUSHADY_DXC_PATH", dxc) };
    }
    let source = std::fs::read_to_string("src/mandelbrot.hlsl").unwrap();
    let blob = compushady::shaders::compile_hlsl(&source, "main", "cs_6_0", compushady::ShaderBinaryType::Spirv)
        .unwrap_or_else(|e| panic!("HLSL compilation failed (run scripts/fetch_dxc.py or set COMPUSHADY_DXC_PATH): {e}"));
    std::fs::write(out, blob.code).unwrap();
}
