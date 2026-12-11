//! Variable rate shading: a checkerboard drawn with a shading rate image that is fine in the
//! middle of the target and coarser towards its edges (the blocks show in `shading_rate.ppm`).
//!
//! `cargo run -p compushady --example shading_rate [d3d12|vulkan]`
//! (`COMPUSHADY_DEBUG=1` enables the validation layers and prints their messages).

use compushady::*;

const SHADER: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}

// One pixel squares: every pixel shader invocation is visible.
float4 ps(float4 pos : SV_Position) : SV_Target
{
    uint2 p = uint2(pos.xy);
    float c = (p.x ^ p.y) & 1;
    return float4(c, pos.x / 512.0, pos.y / 512.0, 1);
}
"#;

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let debug = std::env::var("COMPUSHADY_DEBUG").is_ok_and(|v| v == "1");
    let device = Device::pick_best(Device::discover_with(backend, BackendOptions { debug, ..Default::default() })?)?;
    println!("{:?} on {}", device.backend(), device.info().name);
    let Some(limits) = device.shading_rate_limits() else {
        println!("no variable rate shading on this device");
        return Ok(());
    };
    println!("{limits:?}");

    let (width, height) = (512, 512);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
    let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
    let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
    let rasterizer = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], cull: CullMode::None, ..Default::default() })?;

    // The coarsest rate the device has, for the edges.
    let coarse = if limits.supports(ShadingRate::R4x4) { ShadingRate::R4x4 } else { ShadingRate::R2x2 };
    if limits.image {
        // One rate per tile of `image_tile_size` pixels, by distance from the centre.
        let image = device.create_shading_rate_image(width, height)?;
        let (w, h) = (image.info().width(), image.info().height());
        let mut rates = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = ((x as f32 + 0.5) / w as f32 - 0.5, (y as f32 + 0.5) / h as f32 - 0.5);
                let distance = (dx * dx + dy * dy).sqrt();
                rates.push(if distance < 0.2 {
                    ShadingRate::R1x1
                } else if distance < 0.35 {
                    ShadingRate::R2x2
                } else {
                    coarse
                });
            }
        }
        device.upload_shading_rates(&image, &rates)?;
        println!("a {w} x {h} shading rate image, {} x {} pixels per tile", limits.image_tile_size, limits.image_tile_size);
        rasterizer.draw_shaded(Shading::Image(&image), 3, 1, 0, 0, &[])?;
    } else {
        // No images: the whole draw at one rate.
        println!("no shading rate images: one draw at {coarse:?}");
        rasterizer.draw_shaded(Shading::Rate(coarse), 3, 1, 0, 0, &[])?;
    }

    let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    target.copy_to(&readback, &CopyRegion::default())?;
    let pixels = readback.readback2d(target.row_pitch(), width, height, 4)?;
    for m in device.debug_messages() {
        eprintln!("{m}");
    }

    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write("shading_rate.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved shading_rate.ppm");

    let at = |x: u32, y: u32| pixels[((y * width + x) * 4) as usize];
    assert_eq!(at(0, 0), at(1, 1), "the corner is shaded in blocks");
    if limits.image {
        assert_ne!(at(256, 256), at(257, 256), "the centre is shaded per pixel");
    }
    println!("ok");
    Ok(())
}
