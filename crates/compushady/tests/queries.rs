//! Occlusion and pipeline statistics queries (`Device::create_queries`).

use compushady::*;

mod debug_common;

fn devices() -> Vec<Device> {
    debug_common::devices()
}

/// A triangle over the whole target at depth `push.z`, in `push.color`.
const SHADER: &str = r#"
struct Push { float4 color; float z; uint pad0; uint pad1; uint pad2; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(whole[id], push.z, 1);
}

float4 ps() : SV_Target0
{
    return push.color;
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const D32: Format = Format::D32_FLOAT;
const SIZE: u32 = 16;
const PIXELS: u64 = (SIZE * SIZE) as u64;

fn push(z: f32) -> Vec<u8> {
    let mut bytes: Vec<u8> = [1.0f32, 1.0, 1.0, 1.0, z].iter().flat_map(|f| f.to_le_bytes()).collect();
    bytes.extend([0u8; 12]);
    bytes
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

struct Scene {
    target: Texture,
    depth: Texture,
    pipeline: Rasterizer,
    readback: Buffer,
}

impl Scene {
    fn new(device: &Device) -> Self {
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let pipeline = device
            .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(D32), cull: CullMode::None, push_size: 32, ..Default::default() })
            .unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
        Self {
            target: device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap(),
            depth: device.create_texture(TextureDesc::d2(SIZE, SIZE, D32)).unwrap(),
            pipeline,
            readback: device.create_buffer(BufferDesc { size: 1024, heap_type: HeapType::Readback, ..Default::default() }).unwrap(),
        }
    }

    /// A pass on the targets, depth cleared to 1.
    fn begin(&self, list: &mut CommandList) {
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget::new(&self.target, Load::Clear([0.0, 0.0, 0.0, 1.0]), true)],
            depth: Some(DepthTarget::new(&self.depth, Load::Clear(1.0), true)),
        })
        .unwrap();
    }

    fn draw(&self, list: &mut CommandList, z: f32) {
        list.draw(&self.pipeline, 3, 1, 0, 0, &push(z)).unwrap();
    }

    fn words(&self, count: usize) -> Vec<u64> {
        self.readback.readback(8 * count as u64, 0).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

/// Hidden draws count nothing, visible ones their samples, the scissor cuts the count; and a
/// query is written again by a later list.
#[test]
fn occlusion_counts_visible_samples() {
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().occlusion_queries {
            assert!(matches!(device.create_queries(QueryKind::Occlusion, 4), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        }
        let s = Scene::new(&device);
        let q = device.create_queries(QueryKind::Occlusion, 4).unwrap();
        assert_eq!((q.kind(), q.count()), (QueryKind::Occlusion, 4));
        q.set_label("occlusion");
        let mut list = device.create_command_list().unwrap();
        s.begin(&mut list);
        s.draw(&mut list, 0.5);
        list.begin_query(&q, 0).unwrap();
        s.draw(&mut list, 0.75);
        list.end_query(&q, 0).unwrap();
        list.begin_query(&q, 1).unwrap();
        s.draw(&mut list, 0.25);
        list.end_query(&q, 1).unwrap();
        list.set_scissor(Rect { x: 0, y: 0, width: SIZE / 2, height: SIZE }).unwrap();
        list.begin_query(&q, 2).unwrap();
        s.draw(&mut list, 0.125);
        list.end_query(&q, 2).unwrap();
        list.end_render().unwrap();
        list.resolve_queries(&q, 0..3, &s.readback, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got = s.words(3);
        // Exact where the device counts samples; "some or none" is all Vulkan promises otherwise.
        if got[1] == PIXELS {
            assert_eq!(got, [0, PIXELS, PIXELS / 2], "{backend:?}");
        } else {
            assert!(got[0] == 0 && got[1] > 0 && got[2] > 0, "{backend:?}: {got:?}");
        }

        // Query 0 again, visible this time, resolved by a third list with query 1 of the first.
        let mut list = device.create_command_list().unwrap();
        s.begin(&mut list);
        list.begin_query(&q, 0).unwrap();
        s.draw(&mut list, 0.5);
        list.end_query(&q, 0).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let mut list = device.create_command_list().unwrap();
        list.resolve_queries(&q, 0..2, &s.readback, 8).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let again = s.readback.readback(16, 8).unwrap();
        let again: Vec<u64> = again.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(again[0] > 0 && again[1] == got[1], "{backend:?}: {again:?}");
        debug_common::clean(&device);
    }
}

/// One triangle over the target: three vertices, one primitive, pixels shaded.
#[test]
fn statistics_count_the_pipeline() {
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().pipeline_statistics {
            assert!(matches!(device.create_queries(QueryKind::PipelineStatistics, 1), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        }
        let s = Scene::new(&device);
        let q = device.create_queries(QueryKind::PipelineStatistics, 2).unwrap();
        let occlusion = device.create_queries(QueryKind::Occlusion, 1).unwrap();
        let mut list = device.create_command_list().unwrap();
        s.begin(&mut list);
        // Empty, and beside an occlusion query (one of each kind may be open).
        list.begin_query(&q, 1).unwrap();
        list.end_query(&q, 1).unwrap();
        list.begin_query(&q, 0).unwrap();
        list.begin_query(&occlusion, 0).unwrap();
        s.draw(&mut list, 0.5);
        list.end_query(&q, 0).unwrap();
        list.end_query(&occlusion, 0).unwrap();
        list.end_render().unwrap();
        list.resolve_queries(&q, 0..2, &s.readback, 0).unwrap();
        list.resolve_queries(&occlusion, 0..1, &s.readback, 2 * PipelineStatistics::SIZE).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let bytes = s.readback.readback(2 * PipelineStatistics::SIZE + 8, 0).unwrap();
        let drawn = PipelineStatistics::from_bytes(&bytes).unwrap();
        let empty = PipelineStatistics::from_bytes(&bytes[PipelineStatistics::SIZE as usize..]).unwrap();
        assert_eq!((drawn.input_vertices, drawn.input_primitives), (3, 1), "{backend:?}: {drawn:?}");
        assert!(drawn.vertex_invocations >= 3 && drawn.clip_invocations >= 1 && drawn.clip_primitives >= 1, "{backend:?}: {drawn:?}");
        assert!(drawn.pixel_invocations >= PIXELS, "{backend:?}: {drawn:?}");
        // No geometry stage either, but RADV counts one invocation of it a primitive.
        assert_eq!((drawn.hull_invocations, drawn.domain_invocations, drawn.compute_invocations), (0, 0, 0), "{backend:?}: {drawn:?}");
        assert_eq!(empty, PipelineStatistics::default(), "{backend:?}");
        assert!(u64::from_le_bytes(bytes[2 * PipelineStatistics::SIZE as usize..].try_into().unwrap()) > 0, "{backend:?}");
        assert!(PipelineStatistics::from_bytes(&bytes[..80]).is_none());
        debug_common::clean(&device);
    }
}

#[test]
fn query_misuse_is_refused() {
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().occlusion_queries {
            continue;
        }
        let s = Scene::new(&device);
        assert!(value(device.create_queries(QueryKind::Occlusion, 0)), "{backend:?}: no queries");
        let q = device.create_queries(QueryKind::Occlusion, 3).unwrap();
        let other = device.create_queries(QueryKind::Occlusion, 1).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.begin_query(&q, 0)), "{backend:?}: outside a pass");
        assert!(value(list.resolve_queries(&q, 0..1, &s.readback, 0)), "{backend:?}: never written");
        s.begin(&mut list);
        assert!(value(list.begin_query(&q, 3)), "{backend:?}: index");
        assert!(value(list.end_query(&q, 0)), "{backend:?}: not open");
        list.begin_query(&q, 0).unwrap();
        assert!(value(list.begin_query(&other, 0)), "{backend:?}: two of a kind");
        assert!(value(list.end_render()), "{backend:?}: open at the end");
        assert!(value(list.resolve_queries(&q, 0..1, &s.readback, 0)), "{backend:?}: in a pass");
        list.end_query(&q, 0).unwrap();
        assert!(value(list.begin_query(&q, 0)), "{backend:?}: twice in a pass");
        list.end_render().unwrap();
        assert!(value(list.resolve_queries(&q, 0..2, &s.readback, 0)), "{backend:?}: query 1 unwritten");
        assert!(value(list.resolve_queries(&q, 0..0, &s.readback, 0)), "{backend:?}: empty range");
        assert!(value(list.resolve_queries(&q, 0..4, &s.readback, 0)), "{backend:?}: range");
        assert!(value(list.resolve_queries(&q, 0..1, &s.readback, 4)), "{backend:?}: offset");
        assert!(value(list.resolve_queries(&q, 0..1, &s.readback, 1024)), "{backend:?}: past the end");
        assert!(value(list.resolve_queries(&q, 0..1, &s.target, 0)), "{backend:?}: a texture");
        list.resolve_queries(&q, 0..1, &s.readback, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(s.words(1), [0], "{backend:?}: nothing drawn");
        debug_common::clean(&device);
    }
}

/// A triangle over both views of a multiview pass, at a depth of its own in each.
const VIEWS: &str = r#"
struct Push { float4 depth; float4 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
float4 vs(uint id : SV_VertexID, uint view : SV_ViewID) : SV_Position
{
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(whole[id], view == 0 ? push.depth.x : push.depth.y, 1);
}
float4 ps() : SV_Target0 { return 1; }
"#;

/// A query of a pass with two views takes two indices, and their sum counts both views. The
/// indices of one that hid everything hold 0, whatever they held before.
#[test]
fn queries_count_every_view() {
    // And the render pass objects of devices without VK_KHR_dynamic_rendering (the Quest).
    let fallbacks: Vec<Device> = devices().iter().filter_map(|d| d.debug_render_pass_fallback()).collect();
    for device in devices().into_iter().chain(fallbacks) {
        let backend = device.backend();
        let caps = device.capabilities();
        if !caps.occlusion_queries || caps.max_views < 2 || !shaders::dxc::available() {
            continue;
        }
        let (vs, ps) = (shaders::hlsl(VIEWS, "vs", "vs_6_1"), shaders::hlsl(VIEWS, "ps", "ps_6_1"));
        let pipeline = device
            .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(D32), cull: CullMode::None, push_size: 32, views: 2, ..Default::default() })
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let colour = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_slices(2)).unwrap();
        let depth = device.create_texture(TextureDesc::d2(SIZE, SIZE, D32).with_slices(2)).unwrap();
        let readback = device.create_buffer(BufferDesc { size: 1024, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let q = device.create_queries(QueryKind::Occlusion, 8).unwrap();
        let statistics = caps.pipeline_statistics.then(|| device.create_queries(QueryKind::PipelineStatistics, 2).unwrap());
        let push = |a: f32, b: f32| [a, b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        for _ in 0..2 {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc {
                color: &[ColorTarget::new(&colour, Load::Clear([0.0; 4]), true)],
                depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), true)),
            })
            .unwrap();
            assert!(value(list.begin_query(&q, 7)), "{backend:?}: one query left for two views");
            // Seen in both views, in the second alone, in none.
            for (i, depths) in [(0, (0.5, 0.5)), (2, (0.75, 0.25)), (4, (0.9, 0.9))] {
                list.begin_query(&q, i).unwrap();
                if let (0, Some(s)) = (i, &statistics) {
                    list.begin_query(s, 0).unwrap();
                }
                list.draw(&pipeline, 3, 1, 0, 0, &push(depths.0, depths.1)).unwrap();
                list.end_query(&q, i).unwrap();
                if let (0, Some(s)) = (i, &statistics) {
                    list.end_query(s, 0).unwrap();
                }
            }
            assert!(value(list.begin_query(&q, 5)), "{backend:?}: the second view's query of 4");
            list.end_render().unwrap();
            assert!(value(list.resolve_queries(&q, 0..7, &readback, 0)), "{backend:?}: query 6 unwritten");
            list.resolve_queries(&q, 0..6, &readback, 0).unwrap();
            if let Some(s) = &statistics {
                list.resolve_queries(s, 0..2, &readback, 64).unwrap();
            }
            device.submit(list).unwrap().wait().unwrap();
            let got: Vec<u64> = readback.readback(48, 0).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            println!("{backend:?}: {got:?}");
            let sums: Vec<u64> = got.chunks(2).map(|v| v[0] + v[1]).collect();
            if sums[0] == 2 * PIXELS {
                assert_eq!(sums, [2 * PIXELS, PIXELS, 0], "{backend:?}: {got:?}");
            } else {
                // Not counted precisely: "some or none".
                assert!(sums[0] > 0 && sums[1] > 0 && sums[2] == 0, "{backend:?}: {got:?}");
            }
            if statistics.is_some() {
                let bytes = readback.readback(2 * PipelineStatistics::SIZE, 64).unwrap();
                let each = [0, PipelineStatistics::SIZE as usize].map(|at| PipelineStatistics::from_bytes(&bytes[at..]).unwrap());
                println!("{backend:?}: {each:?}");
                assert!(each[0].pixel_invocations + each[1].pixel_invocations >= 2 * PIXELS, "{backend:?}: {each:?}");
            }
        }
        debug_common::clean(&device);
    }
}
