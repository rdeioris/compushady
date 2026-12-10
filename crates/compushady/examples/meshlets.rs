//! An 8 x 8 grid of quads from a mesh shader (one thread group per quad, no vertex buffers),
//! rendered offscreen and saved as `meshlets.ppm`.
//!
//! `cargo run -p compushady --example meshlets [d3d12|vulkan|metal]`
//! (`COMPUSHADY_DEBUG=1` enables the validation layers and prints their messages).

use compushady::*;

const SHADER: &str = r#"
struct V
{
    float4 pos : SV_Position;
    float3 color : COLOR0;
};

// One group per quad: SV_GroupID picks the cell, the four threads write a corner each.
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices V v[4], out indices uint3 tri[2])
{
    SetMeshOutputCounts(4, 2);
    float2 corner = float2(gi >= 2 ? 0.9 : 0.1, (gi == 1 || gi == 2) ? 0.1 : 0.9);
    float2 p = (gid.xy + corner) / 8.0;
    v[gi].pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1);
    v[gi].color = float3(gid.xy / 7.0, 0.5);
    if (gi < 2) tri[gi] = gi == 0 ? uint3(0, 1, 2) : uint3(0, 2, 3);
}

float4 ps(V v) : SV_Target
{
    return float4(v.color, 1);
}
"#;

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let debug = std::env::var("COMPUSHADY_DEBUG").is_ok_and(|v| v == "1");
    let device = Device::pick_best(Device::discover_with(backend, BackendOptions { debug, ..Default::default() })?)?;
    println!("{:?} on {}", device.backend(), device.info().name);
    let Some(limits) = device.mesh_shader_limits() else {
        println!("no mesh shaders on this device");
        return Ok(());
    };
    println!("{limits:?}");

    let (width, height) = (256, 256);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;

    let ms = shaders::hlsl(SHADER, "ms", "ms_6_5");
    let ps = shaders::hlsl(SHADER, "ps", "ps_6_5");
    let rasterizer = device.create_mesh_rasterizer(None, &ms, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() })?;

    rasterizer.clear([0.0, 0.0, 0.0, 1.0])?;
    rasterizer.dispatch_mesh(8, 8, 1, &[])?;

    let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    target.copy_to(&readback, &CopyRegion::default())?;
    let pixels = readback.readback2d(target.row_pitch(), width, height, 4)?;
    for m in device.debug_messages() {
        eprintln!("{m}");
    }

    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write("meshlets.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved meshlets.ppm");

    let at = |x: u32, y: u32| &pixels[((y * width + x) * 4) as usize..][..4];
    assert_eq!(at(0, 0), [0, 0, 0, 255], "the gaps keep the clear color");
    assert_eq!(at(16, 16)[..2], [0, 0], "the first quad is at the top left");
    assert_eq!(at(240, 16)[..2], [255, 0], "red grows to the right");
    assert_eq!(at(16, 240)[..2], [0, 255], "green grows downwards");
    assert_eq!(at(240, 240)[..2], [255, 255], "all 64 groups ran");
    println!("ok");
    Ok(())
}
