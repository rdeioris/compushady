//! Print the HLSL naga generates for a WGSL compute shader (debugging aid for the DXIL path).
fn main() {
    let src = std::env::args().nth(1).map(|p| std::fs::read_to_string(p).unwrap()).unwrap_or_else(|| {
        "@group(0) @binding(0) var s: sampler;
@group(0) @binding(1) var t: texture_2d<f32>;
@group(0) @binding(2) var o: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { textureStore(o, id.xy, textureSampleLevel(t, s, vec2<f32>(0.0), 0.0)); }"
            .to_string()
    });
    let mut module = compushady::shaders::naga_compile::parse_wgsl(&src).unwrap();
    compushady::shaders::naga_compile::remap_to_compushady(&mut module);
    let (hlsl, entry, _) = compushady::shaders::naga_compile::to_hlsl(&module, "main").unwrap();
    println!("// entry: {entry}\n{hlsl}");
}
