//! Multiview: one draw renders to every slice of 2D array targets, the shaders reading the
//! view as `SV_ViewID` (`@builtin(view_index)` in WGSL).

mod debug_common;
use compushady::*;
use debug_common::*;

const SIZE: u32 = 16;
const RGBA: Format = Format::R8G8B8A8_UNORM;
const DEPTH: Format = Format::D32_FLOAT;

/// A full target triangle per view: the view's tint, at the view's depth.
const HLSL: &str = r#"
cbuffer Eyes : register(b0) { float4 tint[2]; float4 depth[2]; };
float4 vs(uint id : SV_VertexID, uint view : SV_ViewID) : SV_Position {
    float2 p = float2((id << 1) & 2, id & 2) * 2.0 - 1.0;
    return float4(p, depth[view].x, 1);
}
float4 ps(uint view : SV_ViewID) : SV_Target { return tint[view]; }

// The second pass: what the first one left in the same view of its colour and depth.
Texture2DArray<float4> colour : register(t0);
Texture2DArray<float> depths : register(t1);
float4 vs_read(uint id : SV_VertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}
float4 ps_read(float4 pos : SV_Position, uint view : SV_ViewID) : SV_Target {
    int4 at = int4(pos.xy, view, 0);
    return float4(colour.Load(at).r, depths.Load(at), colour.Load(at).b, 1);
}
"#;

const WGSL: &str = r#"
struct Eyes { tint: array<vec4<f32>, 2>, depth: array<vec4<f32>, 2> }
@group(0) @binding(0) var<uniform> eyes: Eyes;
@group(0) @binding(1) var colour: texture_2d_array<f32>;
@group(0) @binding(2) var depths: texture_depth_2d_array;
struct Out { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) view: u32 }

@vertex
fn vs(@builtin(vertex_index) id: u32, @builtin(view_index) view: u32) -> Out {
    let p = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return Out(vec4<f32>(p, eyes.depth[view].x, 1.0), view);
}
@fragment
fn ps(in: Out) -> @location(0) vec4<f32> { return eyes.tint[in.view]; }

@vertex
fn vs_read(@builtin(vertex_index) id: u32, @builtin(view_index) view: u32) -> Out {
    let p = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return Out(vec4<f32>(p, 0.0, 1.0), view);
}
@fragment
fn ps_read(in: Out) -> @location(0) vec4<f32> {
    let at = vec2<i32>(in.pos.xy);
    let c = textureLoad(colour, at, i32(in.view), 0);
    return vec4<f32>(c.r, textureLoad(depths, at, i32(in.view), 0), c.b, 1.0);
}
"#;

fn multiview() -> Vec<Device> {
    // And the render pass objects of devices without VK_KHR_dynamic_rendering (the Quest).
    let fallbacks: Vec<Device> = devices().iter().filter_map(|d| d.debug_render_pass_fallback()).collect();
    devices().into_iter().chain(fallbacks).inspect(|d| println!("{:?}: max_views {}", d.backend(), d.capabilities().max_views)).filter(|d| d.capabilities().max_views >= 2).collect()
}

fn array(device: &Device, format: Format) -> Texture {
    device.create_texture(TextureDesc::d2(SIZE, SIZE, format).with_slices(2)).unwrap()
}

/// The centre pixel of slice `slice`.
fn centre(device: &Device, t: &Texture, slice: u32) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_slice: slice, ..Default::default() }).unwrap();
    let all = rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap();
    all[((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize..][..4].try_into().unwrap()
}

fn eyes(device: &Device) -> Buffer {
    let b = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    // Red at depth 0.25 for view 0, blue at depth 0.75 for view 1.
    let v: [f32; 16] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.25, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0];
    b.upload(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>(), 0).unwrap();
    b
}

/// One draw fills both slices of the colour and depth arrays, each from its view; a second
/// multiview pass then reads them by view.
fn two_passes(device: &Device, shaders: [Shader; 4], what: &str) {
    let [vs, ps, vs_read, ps_read] = shaders;
    let (colour, depth, out) = (array(device, RGBA), array(device, DEPTH), array(device, RGBA));
    let eyes = eyes(device);
    let depth_state = DepthState { compare: CompareOp::Always, ..Default::default() };
    let first = device
        .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(DEPTH), cbv: &[&eyes], cull: CullMode::None, depth: depth_state, views: 2, ..Default::default() })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    let second = device
        .create_rasterizer(&vs_read, &ps_read, RasterizerDesc { rtv_formats: &[RGBA], srv: &[&colour, &depth], cull: CullMode::None, views: 2, ..Default::default() })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    for _ in 0..2 {
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget { view: &colour, load: Load::Clear([0.0; 4]), store: true, resolve: None }],
            depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), true)),
        })
        .unwrap();
        list.draw(&first, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &out, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&second, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
    }
    assert_eq!(centre(device, &colour, 0), [255, 0, 0, 255], "{what}: view 0");
    assert_eq!(centre(device, &colour, 1), [0, 0, 255, 255], "{what}: view 1");
    assert_eq!(centre(device, &out, 0), [255, 64, 0, 255], "{what}: view 0 read back");
    assert_eq!(centre(device, &out, 1), [0, 191, 255, 255], "{what}: view 1 read back");
    clean(device);
}

#[test]
fn hlsl_views() {
    if !shaders::dxc::available() {
        return;
    }
    for device in multiview() {
        let s = |entry, profile| shaders::hlsl(HLSL, entry, profile);
        // wgpu over Vulkan refuses a fragment shader that reads the view index itself.
        let fragment_view = device.create_rasterizer(&s("vs", "vs_6_1"), &s("ps", "ps_6_1"), RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(DEPTH), cbv: &[&eyes(&device)], cull: CullMode::None, views: 2, ..Default::default() });
        if device.backend() == BackendKind::Wgpu && matches!(fragment_view, Err(Error::Unsupported(_))) {
            continue;
        }
        two_passes(&device, [s("vs", "vs_6_1"), s("ps", "ps_6_1"), s("vs_read", "vs_6_1"), s("ps_read", "ps_6_1")], &format!("{:?} HLSL", device.backend()));
    }
}

#[test]
fn wgsl_views() {
    for device in multiview() {
        if device.backend() == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let s = |entry| shaders::wgsl(WGSL, entry);
        two_passes(&device, [s("vs"), s("ps"), s("vs_read"), s("ps_read")], &format!("{:?} WGSL", device.backend()));
    }
}

/// A two-channel float target per view (screen-space gradients, negative values included),
/// read by view in a second multiview pass.
const GRADIENTS: &str = r#"
@group(0) @binding(0) var gradients: texture_2d_array<f32>;
struct Out { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) view: u32 }

@vertex
fn vs(@builtin(vertex_index) id: u32, @builtin(view_index) view: u32) -> Out {
    let p = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return Out(vec4<f32>(p, 0.0, 1.0), view);
}
@fragment
fn ps_write(in: Out) -> @location(0) vec2<f32> {
    return vec2<f32>(0.75 - 0.5 * f32(in.view), -1.0 - 2.0 * f32(in.view));
}
@fragment
fn ps_read(in: Out) -> @location(0) vec4<f32> {
    let g = textureLoad(gradients, vec2<i32>(in.pos.xy), i32(in.view), 0);
    return vec4<f32>(g.x, -g.y / 4.0, 0.0, 1.0);
}
"#;

#[test]
fn float_pair_targets_by_view() {
    const RG16F: Format = Format::R16G16_FLOAT;
    for device in multiview() {
        if device.backend() == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let b = device.backend();
        let s = |entry| shaders::wgsl(GRADIENTS, entry);
        let (gradients, out) = (array(&device, RG16F), array(&device, RGBA));
        let write = device.create_rasterizer(&s("vs"), &s("ps_write"), RasterizerDesc { rtv_formats: &[RG16F], cull: CullMode::None, views: 2, ..Default::default() }).unwrap_or_else(|e| panic!("{b:?}: {e}"));
        let read = device.create_rasterizer(&s("vs"), &s("ps_read"), RasterizerDesc { rtv_formats: &[RGBA], srv: &[&gradients], cull: CullMode::None, views: 2, ..Default::default() }).unwrap_or_else(|e| panic!("{b:?}: {e}"));
        for _ in 0..2 {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &gradients, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            list.draw(&write, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &out, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            list.draw(&read, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
        }
        assert_eq!(centre(&device, &out, 0), [191, 64, 0, 255], "{b:?}: view 0");
        assert_eq!(centre(&device, &out, 1), [64, 191, 0, 255], "{b:?}: view 1");
        clean(&device);
    }
}

#[test]
fn views_must_agree() {
    for device in devices().into_iter().filter(|d| d.capabilities().rasterizer) {
        let max = device.capabilities().max_views;
        let (colour, depth, single) = (array(&device, RGBA), array(&device, DEPTH), device.create_texture(TextureDesc::d2(SIZE, SIZE, DEPTH)).unwrap());
        let mut list = device.create_command_list().unwrap();
        let targets = [ColorTarget { view: &colour, load: Load::DontCare, store: true, resolve: None }];
        let pass = |depth| RenderPassDesc { color: &targets, depth: Some(DepthTarget::new(depth, Load::Clear(1.0), true)) };
        // Arrays of different slice counts are never one pass.
        assert!(matches!(list.begin_render(&pass(&single)), Err(Error::Value(_))), "{:?}", device.backend());
        match list.begin_render(&pass(&depth)) {
            Ok(()) => assert!(max >= 2),
            Err(Error::Unsupported(_)) => assert!(max < 2),
            Err(e) => panic!("{:?}: {e}", device.backend()),
        }
    }
}

/// A half-target triangle per view, its hypotenuse across the pixels: red in view 0, blue in
/// view 1.
const HALF: &str = r#"
struct Out { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) view: u32 }

@vertex
fn vs(@builtin(vertex_index) id: u32, @builtin(view_index) view: u32) -> Out {
    var corners = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0));
    return Out(vec4<f32>(corners[id], 0.5, 1.0), view);
}
@fragment
fn ps(in: Out) -> @location(0) vec4<f32> {
    return select(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 0.0, 1.0, 1.0), in.view == 1u);
}
"#;

/// Every pixel of slice `slice`, RGBA8.
fn pixels(device: &Device, t: &Texture, slice: u32) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_slice: slice, ..Default::default() }).unwrap();
    rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap().chunks(4).map(|p| p.try_into().unwrap()).collect()
}

/// Multisampled arrays as multiview targets: one draw into both slices of a 4-sample colour and
/// depth array, resolved into a 2-slice texture -- each slice its own view's colour, and the
/// pixels the hypotenuse crosses a blend of it and the background.
#[test]
fn multisampled_views() {
    for device in multiview() {
        if device.backend() == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let b = device.backend();
        if !device.sample_counts(RGBA).contains(&4) || !device.sample_counts(DEPTH).contains(&4) {
            continue;
        }
        // wgpu has no multisampled arrays.
        if matches!(device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_slices(2).with_samples(4)), Err(Error::Unsupported(_))) {
            continue;
        }
        let ms = |format| device.create_texture(TextureDesc::d2(SIZE, SIZE, format).with_slices(2).with_samples(4)).unwrap_or_else(|e| panic!("{b:?}: {e}"));
        let (colour, depth, out) = (ms(RGBA), ms(DEPTH), array(&device, RGBA));
        let s = |entry| shaders::wgsl(HALF, entry);
        let draw = device
            .create_rasterizer(&s("vs"), &s("ps"), RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(DEPTH), cull: CullMode::None, samples: 4, views: 2, ..Default::default() })
            .unwrap_or_else(|e| panic!("{b:?}: {e}"));
        for _ in 0..2 {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc {
                color: &[ColorTarget { view: &colour, load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: true, resolve: None }],
                depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), true)),
            })
            .unwrap_or_else(|e| panic!("{b:?}: {e}"));
            list.draw(&draw, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            list.resolve(&colour, &out).unwrap_or_else(|e| panic!("{b:?}: {e}"));
            device.submit(list).unwrap().wait().unwrap();
        }
        for (slice, full) in [(0, [255, 0, 0, 255]), (1, [0, 0, 255, 255])] {
            let p = pixels(&device, &out, slice);
            let channel = if slice == 0 { 0 } else { 2 };
            // Bottom-left (the image's last row, first column) is inside; top-right outside.
            assert_eq!(p[((SIZE - 1) * SIZE) as usize], full, "{b:?}: slice {slice} inside");
            assert_eq!(p[(SIZE - 1) as usize], [0, 0, 0, 255], "{b:?}: slice {slice} outside");
            let other = 2 - channel;
            assert!(p.iter().all(|q| q[other] == 0 && q[1] == 0), "{b:?}: slice {slice} has the other view's colour");
            let blended = p.iter().filter(|q| q[channel] > 0 && q[channel] < 255).count();
            assert!(blended >= SIZE as usize / 2, "{b:?}: slice {slice}: {blended} blended pixels along the hypotenuse");
        }
        clean(&device);
    }
}

/// A half-target triangle per instance and view: the view's tint (red in view 0, blue in view
/// 1), and green from the second instance on.
const KINDS: &str = r#"
struct Eyes { tint: array<vec4<f32>, 2>, depth: array<vec4<f32>, 2> }
@group(0) @binding(0) var<uniform> eyes: Eyes;
struct Out { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) tint: vec3<f32> }

@vertex
fn vs(@builtin(vertex_index) id: u32, @builtin(instance_index) instance: u32, @builtin(view_index) view: u32) -> Out {
    var corners = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0));
    return Out(vec4<f32>(corners[id], 0.5, 1.0), eyes.tint[view].rgb + vec3<f32>(0.0, f32(instance), 0.0));
}
@fragment
fn ps(in: Out) -> @location(0) vec4<f32> { return vec4<f32>(in.tint, 1.0); }
"#;

/// Every kind of draw goes to every view, the indirect ones included, and the views leave the
/// instances alone: two instances of a triangle, the second (green) over the first, in both
/// slices.
#[test]
fn every_draw_kind_by_view() {
    for device in multiview() {
        if device.backend() == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let b = device.backend();
        let s = |entry| shaders::wgsl(KINDS, entry);
        let r = device.create_rasterizer(&s("vs"), &s("ps"), RasterizerDesc { rtv_formats: &[RGBA], cbv: &[&eyes(&device)], cull: CullMode::None, views: 2, ..Default::default() }).unwrap_or_else(|e| panic!("{b:?}: {e}"));
        let indices = gpu_buffer(&device, &bytes(&[0u32, 1, 2]), 4);
        let args = gpu_buffer(&device, &bytes(&[3u32, 2, 0, 0]), 4);
        let indexed_args = gpu_buffer(&device, &bytes(&[3u32, 2, 0, 0, 0]), 4);
        for kind in ["draw", "draw_indexed", "draw_indirect", "draw_indexed_indirect"] {
            let out = array(&device, RGBA);
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &out, load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: true, resolve: None }], depth: None }).unwrap();
            list.set_index_buffer(&indices, 0, IndexFormat::U32).unwrap();
            let drawn = match kind {
                "draw" => list.draw(&r, 3, 2, 0, 0, &[]),
                "draw_indexed" => list.draw_indexed(&r, 3, 2, 0, 0, 0, &[]),
                "draw_indirect" => list.draw_indirect(&r, DrawIndirect::new(&args, 0), &[]),
                _ => list.draw_indexed_indirect(&r, DrawIndirect::multi(&indexed_args, 0, 1, DRAW_INDEXED_INDIRECT_ARGS_SIZE), &[]),
            };
            drawn.unwrap_or_else(|e| panic!("{b:?} {kind}: {e}"));
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            for (slice, inside) in [(0, [255, 255, 0, 255]), (1, [0, 255, 255, 255])] {
                let p = pixels(&device, &out, slice);
                // Bottom-left (the image's last row, first column) is inside; top-right outside.
                assert_eq!(p[((SIZE - 1) * SIZE) as usize], inside, "{b:?} {kind}: slice {slice} inside");
                assert_eq!(p[(SIZE - 1) as usize], [0, 0, 0, 255], "{b:?} {kind}: slice {slice} outside");
            }
        }
        clean(&device);
    }
}

/// A shader that reads the view draws as view 0 in a pipeline and a pass without views.
#[test]
fn view_zero_without_views() {
    for device in multiview() {
        if device.backend() == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let b = device.backend();
        let s = |entry| shaders::wgsl(HALF, entry);
        let out = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        let r = match device.create_rasterizer(&s("vs"), &s("ps"), RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, ..Default::default() }) {
            Err(Error::Unsupported(e)) => {
                println!("{b:?}: skipped ({e})");
                continue;
            }
            r => r.unwrap_or_else(|e| panic!("{b:?}: {e}")),
        };
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &out, load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let p = pixels(&device, &out, 0);
        assert_eq!(p[((SIZE - 1) * SIZE) as usize], [255, 0, 0, 255], "{b:?}: inside");
        assert_eq!(p[(SIZE - 1) as usize], [0, 0, 0, 255], "{b:?}: outside");
        clean(&device);
    }
}
