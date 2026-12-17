//! Conservative rasterization: every pixel a triangle touches is drawn, where without it only
//! those whose centre it covers are.
mod debug_common;
use compushady::*;

const SHADER: &str = r#"
struct Push { float4 ab; float2 c; float2 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { push.ab.xy, push.ab.zw, push.c };
    return float4(p[id % 3], 0.5, 1);
}

float4 ps() : SV_Target0
{
    return 1;
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const SIZE: u32 = 32;

/// A triangle in pixels of the target, from its top left corner.
type Triangle = [[f32; 2]; 3];

/// None of them covers the centre of a pixel but the last, a large one.
const TRIANGLES: [Triangle; 4] = [
    // Inside one pixel, off its centre.
    [[5.1, 5.1], [5.35, 5.1], [5.1, 5.35]],
    // A sliver along a row, between two rows of centres.
    [[3.2, 10.8], [27.7, 10.7], [3.2, 11.2]],
    // A vertical one.
    [[20.9, 3.3], [21.2, 3.3], [20.95, 28.6]],
    [[4.3, 3.1], [29.6, 12.7], [9.8, 28.2]],
];

fn devices() -> Vec<Device> {
    debug_common::devices().into_iter().filter(|d| d.capabilities().rasterizer && d.create_command_list().is_ok()).collect()
}

fn desc(conservative: bool) -> RasterizerDesc<'static> {
    RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, push_size: 32, conservative, ..Default::default() }
}

/// How far the pixel box `[x, x + 1] x [y, y + 1]`, grown by `grow`, is from missing the
/// triangle: positive where they overlap (separating axes: the box's and the triangle's edges).
fn overlap(t: &Triangle, x: u32, y: u32, grow: f32) -> f32 {
    let centre = [x as f32 + 0.5, y as f32 + 0.5];
    let half = 0.5 + grow;
    let mut axes = vec![[1.0, 0.0], [0.0, 1.0]];
    for i in 0..3 {
        let (a, b) = (t[i], t[(i + 1) % 3]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        axes.push([-dy / l, dx / l]);
    }
    axes.into_iter().fold(f32::MAX, |least, n| {
        let on = t.map(|p| (p[0] - centre[0]) * n[0] + (p[1] - centre[1]) * n[1]);
        let (lo, hi) = (on.iter().copied().fold(f32::MAX, f32::min), on.iter().copied().fold(f32::MIN, f32::max));
        let r = half * (n[0].abs() + n[1].abs());
        least.min(hi + r).min(r - lo)
    })
}

/// Which pixels `r` draws of `t`, row by row.
fn draw(device: &Device, r: &Rasterizer, t: &Triangle, samples: u32) -> Vec<bool> {
    let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
    let multi = (samples > 1).then(|| device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_samples(samples)).unwrap());
    let push: Vec<u8> = t.iter().flat_map(|p| [2.0 * p[0] / SIZE as f32 - 1.0, 1.0 - 2.0 * p[1] / SIZE as f32]).chain([0.0; 2]).flat_map(f32::to_le_bytes).collect();
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(multi.as_ref().unwrap_or(&target), Load::Clear([0.0; 4]), true)], depth: None }).unwrap();
    list.draw(r, 3, 1, 0, 0, &push).unwrap();
    list.end_render().unwrap();
    if let Some(m) = &multi {
        list.resolve(m, &target).unwrap();
    }
    device.submit(list).unwrap().wait().unwrap();
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(target.row_pitch(), SIZE, SIZE, 4).unwrap().chunks_exact(4).map(|p| p[0] > 0).collect()
}

#[test]
fn every_touched_pixel_is_drawn() {
    let (vs, ps) = (shaders::hlsl(SHADER, "vs", "vs_6_0"), shaders::hlsl(SHADER, "ps", "ps_6_0"));
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().conservative_rasterization {
            println!("skipped: {backend:?}: no conservative rasterization");
            assert!(matches!(device.create_rasterizer(&vs, &ps, desc(true)), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        }
        let pipeline = |d: RasterizerDesc| device.create_rasterizer(&vs, &ps, d).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let (normal, conservative) = (pipeline(desc(false)), pipeline(desc(true)));
        let four = device.sample_counts(RGBA).contains(&4).then(|| pipeline(RasterizerDesc { samples: 4, ..desc(true) }));
        for (i, t) in TRIANGLES.iter().enumerate() {
            let (few, all) = (draw(&device, &normal, t, 1), draw(&device, &conservative, t, 1));
            let count = |v: &[bool]| v.iter().filter(|d| **d).count();
            println!("{backend:?}: triangle {i}: {} pixels, {} conservative", count(&few), count(&all));
            assert_eq!(count(&few) > 0, i == 3, "{backend:?}: triangle {i} without it");
            let check = |drawn: &[bool], what: &str| {
                for (at, drawn) in drawn.iter().enumerate() {
                    let (x, y) = (at as u32 % SIZE, at as u32 / SIZE);
                    // Vertices snap to 1/256 of a pixel: the pixels barely touched can go
                    // either way. D3D12's tier 1 (and a driver's overestimation) reaches half a
                    // pixel further.
                    assert!(*drawn || overlap(t, x, y, 0.0) < 0.02, "{backend:?} {what}: triangle {i} misses ({x}, {y})");
                    assert!(!*drawn || overlap(t, x, y, 0.55) > 0.0, "{backend:?} {what}: triangle {i} reaches ({x}, {y})");
                }
            };
            check(&all, "one sample");
            assert!(few.iter().zip(&all).all(|(f, a)| !f || *a), "{backend:?}: triangle {i} keeps its pixels");
            if let Some(r) = &four {
                check(&draw(&device, r, t, 4), "four samples");
            }
        }
        debug_common::clean(&device);
    }
}

#[test]
fn filled_triangles_only() {
    let (vs, ps) = (shaders::hlsl(SHADER, "vs", "vs_6_0"), shaders::hlsl(SHADER, "ps", "ps_6_0"));
    for device in devices().into_iter().filter(|d| d.capabilities().conservative_rasterization) {
        let backend = device.backend();
        let create = |d: RasterizerDesc| device.create_rasterizer(&vs, &ps, d);
        assert!(matches!(create(RasterizerDesc { wireframe: true, ..desc(true) }), Err(Error::Value(_))), "{backend:?}: wireframe");
        for topology in [Topology::LineList, Topology::LineStrip, Topology::PointList] {
            assert!(matches!(create(RasterizerDesc { topology, ..desc(true) }), Err(Error::Value(_))), "{backend:?}: {topology:?}");
        }
        create(RasterizerDesc { topology: Topology::TriangleStrip, ..desc(true) }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        debug_common::clean(&device);
    }
}
