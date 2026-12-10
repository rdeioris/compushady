//! GPU-driven drawing: a compute shader culls a grid of quads and writes the arguments of the
//! draw that follows, so the CPU never learns how many survive. Saved as `indirect.ppm`.
//!
//! `cargo run -p compushady --example indirect [d3d12|vulkan|metal|wgpu]`

use compushady::*;

/// Keeps the cells of an 8x8 grid inside a disc: their ids go to `visible`, and `args` becomes
/// one draw of 6 vertices per surviving cell (vertex count, instance count, first vertex, first
/// instance).
const CULL: &str = r#"
RWStructuredBuffer<uint> visible : register(u0);
RWStructuredBuffer<uint> args : register(u1);

[numthreads(1, 1, 1)]
void main()
{
    uint count = 0;
    for (uint id = 0; id < 64; id++)
    {
        float2 centre = float2(id % 8, id / 8) + 0.5 - 4.0;
        if (length(centre) < 3.2)
            visible[count++] = id;
    }
    args[0] = 6;
    args[1] = count;
    args[2] = 0;
    args[3] = 0;
}
"#;

const DRAW: &str = r#"
StructuredBuffer<uint> visible : register(t0);

float4 vs(uint vertex : SV_VertexID, uint instance : SV_InstanceID) : SV_Position
{
    // two clockwise triangles
    float2 corners[6] = { float2(0, 0), float2(0, 1), float2(1, 0), float2(1, 0), float2(0, 1), float2(1, 1) };
    uint id = visible[instance];
    float2 cell = float2(id % 8, id / 8) + 0.1 + corners[vertex] * 0.8;
    return float4(cell / 4.0 - 1.0, 0, 1);
}

float4 ps() : SV_Target
{
    return float4(1, 0.6, 0, 1);
}
"#;

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{:?} on {}, GPU draw counts: {}", device.backend(), device.info().name, device.capabilities().draw_indirect_count);

    let (width, height) = (256, 256);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
    let visible = device.create_buffer(BufferDesc { size: 64 * 4, stride: 4, ..Default::default() })?;
    let args = device.create_buffer(BufferDesc { size: DRAW_INDIRECT_ARGS_SIZE as u64, stride: 4, ..Default::default() })?;

    let cull = device.create_compute(&shaders::hlsl(CULL, "main", "cs_6_0"), ComputeDesc { uav: &[&visible, &args], ..Default::default() })?;
    let rasterizer = device.create_rasterizer(
        &shaders::hlsl(DRAW, "vs", "vs_6_0"),
        &shaders::hlsl(DRAW, "ps", "ps_6_0"),
        RasterizerDesc { rtv: &[&target], srv: &[&visible], cull: CullMode::None, ..Default::default() },
    )?;

    // One list: it orders the compute writes before the draw reads them.
    let mut list = device.create_command_list()?;
    list.dispatch(&cull, 1, 1, 1, &[])?;
    list.clear(&rasterizer, [0.0, 0.0, 0.0, 1.0])?;
    list.draw_indirect(&rasterizer, DrawIndirect::new(&args, 0), &[])?;
    device.submit(list)?.wait()?;

    let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    target.copy_to(&readback, &CopyRegion::default())?;
    let pixels = readback.readback2d(target.row_pitch(), width, height, 4)?;

    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write("indirect.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved indirect.ppm");

    let at = |x: u32, y: u32| &pixels[((y * width + x) * 4) as usize..][..4];
    assert_eq!(at(144, 144), [255, 153, 0, 255], "a cell near the centre survives");
    assert_eq!(at(16, 16), [0, 0, 0, 255], "a corner cell is culled");
    println!("ok");
    Ok(())
}
