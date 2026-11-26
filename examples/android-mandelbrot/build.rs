//! Compile the HLSL compute shader to SPIR-V with DXC on the build machine.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/mandelbrot.hlsl");
    println!("cargo:rerun-if-env-changed=COMPUSHADY_DXC_PATH");
    if std::env::var_os("COMPUSHADY_DXC_PATH").is_none() {
        // Source checkouts: the DXC fetched by scripts/fetch_dxc.py for this (host) machine.
        let host = if cfg!(windows) { "windows-x64" } else { "linux-x64" };
        let dxc = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../third_party/dxc").join(host);
        unsafe { std::env::set_var("COMPUSHADY_DXC_PATH", dxc) };
    }
    let source = std::fs::read_to_string("src/mandelbrot.hlsl").unwrap();
    let blob = compushady_shaders::hlsl(&source, "main", "cs_6_0", compushady::ShaderBinaryType::Spirv)
        .unwrap_or_else(|e| panic!("HLSL compilation failed: {e}"));
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("mandelbrot.spv");
    std::fs::write(out, blob.code).unwrap();
}
