//! A red triangle with the Rasterizer, rendered offscreen and saved as `triangle.ppm`.
//!
//! `cargo run -p compushady --example triangle [d3d12|vulkan|metal|wgpu]`
//! (`COMPUSHADY_DEBUG=1` enables the validation layers and prints their messages).

use compushady::*;

const SHADER: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(0, 0.6), float2(0.6, -0.6), float2(-0.6, -0.6) };
    return float4(p[id], 0, 1);
}

float4 ps() : SV_Target
{
    return float4(1, 0, 0, 1);
}
"#;

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let debug = std::env::var("COMPUSHADY_DEBUG").is_ok_and(|v| v == "1");
    let device = Device::pick_best(Device::discover_with(backend, BackendOptions { debug, ..Default::default() })?)?;
    println!("{:?} on {}", device.backend(), device.info().name);

    let (width, height) = (256, 256);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;

    // Shaders are only described here: create_rasterizer compiles them for the device.
    let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
    let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
    let rasterizer = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() })?;

    rasterizer.clear([0.0, 0.0, 0.0, 1.0])?;
    rasterizer.draw(3, 1, 0, 0, &[])?;

    let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    target.copy_to(&readback, &CopyRegion::default())?;
    let pixels = readback.readback2d(target.row_pitch(), width, height, 4)?;
    for m in device.debug_messages() {
        eprintln!("{m}");
    }

    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write("triangle.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved triangle.ppm");

    let at = |x: u32, y: u32| &pixels[((y * width + x) * 4) as usize..][..4];
    let (red, black) = ([255, 0, 0, 255], [0, 0, 0, 255]);
    assert_eq!(at(128, 128), red, "the centre is red");
    assert_eq!(at(0, 0), black, "the corner is the clear color");
    // The base is at the bottom: wide near the bottom, narrow near the apex.
    assert_eq!(at(83, 180), red, "the triangle points up");
    assert_eq!(at(83, 76), black, "the triangle points up");
    println!("ok");
    Ok(())
}
