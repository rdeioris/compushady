//! Tessellation pipelines (`Device::create_tessellation_rasterizer`).

use compushady::*;

mod debug_common;

/// A quad patch over the whole target, cut `push.factor` times along every edge and inside;
/// the domain shader places each vertex and the pixel shader paints `push.color`.
const SHADER: &str = r#"
struct Push { float4 color; float factor; float z; uint pad0; uint pad1; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

struct Point { float4 position : POSITION; };

Point vs(uint id : SV_VertexID)
{
    float2 corners[4] = { float2(-1, -1), float2(-1, 1), float2(1, -1), float2(1, 1) };
    Point p;
    p.position = float4(corners[id], push.z, 1);
    return p;
}

struct Factors { float edges[4] : SV_TessFactor; float inside[2] : SV_InsideTessFactor; };

Factors constants()
{
    Factors f;
    f.edges[0] = f.edges[1] = f.edges[2] = f.edges[3] = push.factor;
    f.inside[0] = f.inside[1] = push.factor;
    return f;
}

[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("constants")]
Point hs(InputPatch<Point, 4> patch, uint id : SV_OutputControlPointID)
{
    return patch[id];
}

[domain("quad")]
float4 ds(Factors f, float2 uv : SV_DomainLocation, const OutputPatch<Point, 4> patch) : SV_Position
{
    float4 a = lerp(patch[0].position, patch[1].position, uv.x);
    float4 b = lerp(patch[2].position, patch[3].position, uv.x);
    return lerp(a, b, uv.y);
}

float4 ps() : SV_Target0
{
    return push.color;
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const SIZE: u32 = 16;

fn push(color: [f32; 4], factor: f32) -> Vec<u8> {
    let mut bytes: Vec<u8> = color.iter().chain(&[factor, 0.5]).flat_map(|f| f.to_le_bytes()).collect();
    bytes.extend([0u8; 8]);
    bytes
}

fn stages() -> [Shader; 4] {
    [shaders::hlsl(SHADER, "vs", "vs_6_0"), shaders::hlsl(SHADER, "hs", "hs_6_0"), shaders::hlsl(SHADER, "ds", "ds_6_0"), shaders::hlsl(SHADER, "ps", "ps_6_0")]
}

fn pixels(device: &Device, t: &Texture) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap().chunks_exact(4).map(|p| p.try_into().unwrap()).collect()
}

/// The patch covers the target whatever the factor, and the tessellator makes `2 * factor^2`
/// triangles of it.
#[test]
fn a_quad_patch_is_cut_by_its_factors() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let [vs, hs, ds, ps] = stages();
        let desc = RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, push_size: 32, ..Default::default() };
        if !device.capabilities().tessellation {
            assert!(matches!(device.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, 4, desc), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        }
        let r = device.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, 4, desc).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        let statistics = device.capabilities().pipeline_statistics.then(|| device.create_queries(QueryKind::PipelineStatistics, 2).unwrap());
        let readback = device.create_buffer(BufferDesc { size: 2 * PipelineStatistics::SIZE, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([0.0, 0.0, 0.0, 1.0]), true)], depth: None }).unwrap();
        for (query, factor, color) in [(0, 1.0, [1.0, 0.0, 0.0, 1.0]), (1, 4.0, [0.0, 1.0, 0.0, 1.0])] {
            if let Some(q) = &statistics {
                list.begin_query(q, query).unwrap();
            }
            list.draw(&r, 4, 1, 0, 0, &push(color, factor)).unwrap();
            if let Some(q) = &statistics {
                list.end_query(q, query).unwrap();
            }
        }
        list.end_render().unwrap();
        if let Some(q) = &statistics {
            list.resolve_queries(q, 0..2, &readback, 0).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert!(pixels(&device, &target).iter().all(|p| *p == [0, 255, 0, 255]), "{backend:?}: the second patch covers the first");
        if statistics.is_some() {
            let bytes = readback.readback(0, 0).unwrap();
            let coarse = PipelineStatistics::from_bytes(&bytes).unwrap();
            let fine = PipelineStatistics::from_bytes(&bytes[PipelineStatistics::SIZE as usize..]).unwrap();
            assert_eq!((coarse.input_vertices, coarse.hull_invocations), (4, 1), "{backend:?}: {coarse:?}");
            assert_eq!((coarse.clip_invocations, fine.clip_invocations), (2, 32), "{backend:?}: {coarse:?} {fine:?}");
            assert!(coarse.domain_invocations >= 4 && fine.domain_invocations >= 25, "{backend:?}: {coarse:?} {fine:?}");
        }
        debug_common::clean(&device);
    }
}

/// Back faces are culled the same way on every backend: the patch's triangles are clockwise.
#[test]
fn tessellated_winding_is_the_hull_shaders() {
    for device in debug_common::devices() {
        let backend = device.backend();
        if !device.capabilities().tessellation {
            continue;
        }
        let [vs, hs, ds, ps] = stages();
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        let mut seen = Vec::new();
        for ccw in [false, true] {
            let desc = RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::Back, ccw, push_size: 32, ..Default::default() };
            let r = device.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, 4, desc).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([0.0, 0.0, 0.0, 1.0]), true)], depth: None }).unwrap();
            list.draw(&r, 4, 1, 0, 0, &push([1.0; 4], 2.0)).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            let all = pixels(&device, &target);
            assert!(all.iter().all(|p| *p == all[0]), "{backend:?}: ccw {ccw}");
            seen.push(all[0] == [255; 4]);
        }
        println!("{backend:?}: drawn with clockwise fronts {}, with counter-clockwise fronts {}", seen[0], seen[1]);
        assert_ne!(seen[0], seen[1], "{backend:?}: one winding is the front");
        assert!(seen[0] ^ WINDING_FLIPPED, "{backend:?}: the patch's triangles face the viewer with clockwise fronts");
        debug_common::clean(&device);
    }
}

/// Whether the corners above make the hull shader's `triangle_cw` face away (they do not).
const WINDING_FLIPPED: bool = false;

#[test]
fn tessellation_refusals() {
    for device in debug_common::devices() {
        let backend = device.backend();
        if !device.capabilities().tessellation {
            continue;
        }
        let [vs, hs, ds, ps] = stages();
        let desc = RasterizerDesc { rtv_formats: &[RGBA], push_size: 32, ..Default::default() };
        let value = |r: Result<Rasterizer>| matches!(r, Err(Error::Value(_)));
        assert!(value(device.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, 0, desc)), "{backend:?}: no control points");
        assert!(value(device.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, 33, desc)), "{backend:?}: too many");
        assert!(value(device.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, 4, RasterizerDesc { topology: Topology::LineList, ..desc })), "{backend:?}: topology");
    }
}
