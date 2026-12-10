//! Compile a small HLSL compute shader with DXC and print what came out (DXC sanity check).
fn main() {
    let src = "RWStructuredBuffer<uint> b : register(u0); [numthreads(4,1,1)] void main(uint3 t : SV_DispatchThreadID) { b[t.x] = t.x; }";
    let blob = compushady::shaders::compile_hlsl(src, "main", "cs_6_0", compushady::ShaderBinaryType::Spirv).expect("compile");
    let words: Vec<String> = blob.code.chunks(4).take(2).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
    println!("spirv bytes={} header={:?}", blob.code.len(), words);
    println!("{:#?}", blob.shader_reflection().expect("reflect"));
    match compushady::shaders::compile_hlsl("this is not hlsl", "main", "cs_6_0", compushady::ShaderBinaryType::Spirv) {
        Ok(_) => println!("ERROR: invalid source compiled"),
        Err(e) => println!("error reporting ok: {}", e.to_string().lines().next().unwrap_or("")),
    }
}
