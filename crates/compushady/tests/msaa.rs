//! Multisampling: sample counts on textures and pipelines, resolves, per-sample reads and
//! per-sample shading, and what a multisampled texture refuses.
mod debug_common;
use compushady::*;

/// Every backend that can draw (debug devices with `COMPUSHADY_TEST_DEBUG=1`).
fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        // wgpu runs on the same D3D12 device as the D3D12 backend, and its resolves leave
        // debug-layer errors of their own (uninitialized destinations) in the queue the
        // D3D12 tests read: under the debug layer, wgpu is tested alone (COMPUSHADY_TEST_BACKEND).
        .filter(|b| !(debug && only.is_none() && *b == BackendKind::Wgpu && BackendKind::available().contains(&BackendKind::D3D12)))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok() && d.capabilities().rasterizer)
        .collect()
}

/// `devices`, and each Vulkan device again without dynamic rendering (render pass and
/// framebuffer objects).
fn devices_and_fallbacks() -> Vec<Device> {
    let devices = devices();
    let fallbacks: Vec<Device> = devices.iter().filter_map(|d| d.debug_render_pass_fallback()).collect();
    devices.into_iter().chain(fallbacks).collect()
}

/// `vs` draws a triangle whose long edge crosses the target at a slant (or, with `push.full`,
/// one that covers it) at depth `push.z`; `ps` outputs `push.color`; `ps_sample` outputs the
/// index of the sample it runs for, as `(index + 1) / 8` in red.
const SHADER: &str = r#"
struct Push { float4 color; float z; uint full; uint pad0; uint pad1; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 slanted[3] = { float2(-1, -1), float2(-1, 1), float2(0.8, -0.6) };
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    float2 p = push.full != 0 ? whole[id] : slanted[id];
    return float4(p, push.z, 1);
}

float4 ps() : SV_Target0
{
    return push.color;
}

float4 ps_sample(uint index : SV_SampleIndex) : SV_Target0
{
    return float4((index + 1) / 8.0, 0, 0, 1);
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const D32: Format = Format::D32_FLOAT;
const SIZE: u32 = 16;
const WHITE: [f32; 4] = [1.0; 4];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

fn push(color: [f32; 4], z: f32, full: bool) -> Vec<u8> {
    let mut bytes: Vec<u8> = color.iter().chain([z].iter()).flat_map(|f| f.to_le_bytes()).collect();
    bytes.extend([full as u32, 0, 0].iter().flat_map(|v| v.to_le_bytes()));
    bytes
}

fn texture(device: &Device, format: Format, samples: u32) -> Texture {
    device.create_texture(TextureDesc::d2(SIZE, SIZE, format).with_samples(samples)).unwrap()
}

/// A formats-only pipeline over `SHADER` drawing `samples` samples per pixel.
fn raster(device: &Device, ps: &str, samples: u32, depth: Option<Format>) -> Rasterizer {
    let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
    let ps = shaders::hlsl(SHADER, ps, "ps_6_0");
    device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: depth, cull: CullMode::None, push_size: 32, samples, ..Default::default() }).unwrap()
}

/// Every pixel of an ordinary RGBA8 texture, row by row.
fn pixels(device: &Device, t: &Texture) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    let all = rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap();
    all.chunks_exact(4).map(|p| p.try_into().unwrap()).collect()
}

/// The white slanted triangle on black in a pass on `target`.
fn draw_edge(device: &Device, r: &Rasterizer, target: &Texture) {
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: target, load: Load::Clear(BLACK), store: true, resolve: None }], depth: None }).unwrap();
    list.draw(r, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

fn partial(v: u8) -> bool {
    v > 8 && v < 247
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

fn unsupported<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Unsupported(_)))
}

/// The message of a refusal.
fn message<T>(r: Result<T>) -> String {
    match r {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected an error"),
    }
}

#[test]
fn sample_counts_are_listed() {
    for device in devices() {
        let backend = device.backend();
        let counts = device.sample_counts(RGBA);
        assert!(counts.contains(&1) && counts.contains(&4), "{backend:?}: {counts:?}");
        assert!(counts.windows(2).all(|w| w[0] < w[1]) && counts.iter().all(|n| SAMPLE_COUNTS.contains(n)), "{backend:?}: {counts:?}");
        assert!(device.sample_counts(D32).contains(&1), "{backend:?}");
        // Formats that are not targets have one sample; unknown formats have none.
        if device.format_caps(Format::BC1_UNORM).sampled {
            assert_eq!(device.sample_counts(Format::BC1_UNORM), [1], "{backend:?}");
        }
        assert!(device.sample_counts(Format(0xFFFF)).is_empty(), "{backend:?}");
        for n in counts {
            let t = texture(&device, RGBA, n);
            assert_eq!((t.samples(), t.info().samples()), (n, n), "{backend:?}");
        }
        debug_common::clean(&device);
    }
}

/// The edge of a triangle has intermediate coverage once resolved, and none without
/// multisampling; inside and outside agree.
#[test]
fn a_resolved_edge_has_intermediate_coverage() {
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        let plain = texture(&device, RGBA, 1);
        draw_edge(&device, &raster(&device, "ps", 1, None), &plain);
        let aliased = pixels(&device, &plain);
        assert!(aliased.iter().all(|p| p[0] == 0 || p[0] == 255), "{backend:?}: a pixel is partly covered without multisampling");
        assert!(aliased.iter().any(|p| p[0] == 0) && aliased.iter().any(|p| p[0] == 255), "{backend:?}");

        for samples in device.sample_counts(RGBA).into_iter().filter(|n| *n > 1) {
            let ms = texture(&device, RGBA, samples);
            let resolved = texture(&device, RGBA, 1);
            draw_edge(&device, &raster(&device, "ps", samples, None), &ms);
            ms.resolve_to(&resolved).unwrap();
            let smooth = pixels(&device, &resolved);
            let edge = smooth.iter().filter(|p| partial(p[0])).count();
            assert!(edge >= 4, "{backend:?} x{samples}: {edge} partly covered pixels");
            // Coverage only moves a pixel between its aliased value and the other one: a pixel
            // that is fully in or out with multisampling is the same without it.
            for (i, (a, s)) in aliased.iter().zip(&smooth).enumerate() {
                assert!(partial(s[0]) || s[0] == a[0], "{backend:?} x{samples}: pixel {i} is {} aliased and {} resolved", a[0], s[0]);
                assert_eq!((s[0], s[3]), (s[1], 255), "{backend:?} x{samples}: pixel {i}");
            }
            // The levels are multiples of 1 / samples.
            for s in smooth.iter().filter(|p| partial(p[0])) {
                let level = s[0] as f32 * samples as f32 / 255.0;
                assert!((level - level.round()).abs() < 0.05, "{backend:?} x{samples}: {} is not a multiple of 1/{samples}", s[0]);
            }
        }
        debug_common::clean(&device);
    }
}

/// Baked multisampled targets: `clear` and `draw` outside a pass, and the resolve in a list.
#[test]
fn baked_targets_and_list_resolves() {
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        let ms = texture(&device, RGBA, 4);
        let resolved = texture(&device, RGBA, 1);
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        // The sample count comes from the target.
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&ms], cull: CullMode::None, push_size: 32, ..Default::default() }).unwrap();
        r.clear(BLUE).unwrap();
        ms.resolve_to(&resolved).unwrap();
        assert!(pixels(&device, &resolved).iter().all(|p| *p == [0, 0, 255, 255]), "{backend:?}: clear");

        let mut list = device.create_command_list().unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(RED, 0.0, false)).unwrap();
        list.resolve(&ms, &resolved).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let p = pixels(&device, &resolved);
        assert_eq!((p[(8 * SIZE) as usize], p[(SIZE - 1) as usize]), ([255, 0, 0, 255], [0, 0, 255, 255]), "{backend:?}");
        assert!(p.iter().any(|p| partial(p[0]) && partial(p[2])), "{backend:?}: no blended edge");

        // A resolve replaces the destination, and can be recorded again after more draws.
        let mut list = device.create_command_list().unwrap();
        list.clear(&r, GREEN).unwrap();
        list.resolve(&ms, &resolved).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(pixels(&device, &resolved).iter().all(|p| *p == [0, 255, 0, 255]), "{backend:?}: second resolve");
        debug_common::clean(&device);
    }
}

/// A pass resolves its samples as it ends (`ColorTarget::resolve`), with or without storing
/// them: the same pixels as a resolve after the pass, and the samples kept when stored.
#[test]
fn a_pass_resolves_its_samples() {
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        let r = raster(&device, "ps", 4, None);
        // The reference: the samples stored, then resolved by a list.
        let ms = texture(&device, RGBA, 4);
        let reference = texture(&device, RGBA, 1);
        draw_edge(&device, &r, &ms);
        ms.resolve_to(&reference).unwrap();
        let expected = pixels(&device, &reference);
        assert!(expected.iter().any(|p| partial(p[0])), "{backend:?}: no blended edge");
        for store in [false, true] {
            let ms = texture(&device, RGBA, 4);
            let resolved = texture(&device, RGBA, 1);
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear(BLACK), store, resolve: Some(&resolved) }], depth: None }).unwrap();
            list.draw(&r, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            assert_eq!(pixels(&device, &resolved), expected, "{backend:?} store {store}");
            if store {
                // The stored samples resolve again to the same.
                let again = texture(&device, RGBA, 1);
                ms.resolve_to(&again).unwrap();
                assert_eq!(pixels(&device, &again), expected, "{backend:?}: stored samples");
            }
        }
        // A resolve in a reusable list, submitted twice over a cleared destination.
        let ms = texture(&device, RGBA, 4);
        let resolved = texture(&device, RGBA, 1);
        let mut list = device.create_reusable_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear(BLACK), store: false, resolve: Some(&resolved) }], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
        list.end_render().unwrap();
        let list = list.finish().unwrap();
        for round in 0..2 {
            device.submit_recorded(&list).unwrap().wait().unwrap();
            assert_eq!(pixels(&device, &resolved), expected, "{backend:?}: reusable, round {round}");
        }
        debug_common::clean(&device);
    }
}

/// A texture made with `no_storage` is drawn into, resolved into, copied and sampled as any
/// other, and refused as a UAV.
#[test]
fn no_storage_textures_are_everything_but_uavs() {
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_no_storage(true)).unwrap();
        assert!(target.info().texture.is_some_and(|t| t.no_storage), "{backend:?}");
        draw_edge(&device, &raster(&device, "ps", 1, None), &target);
        let p = pixels(&device, &target);
        assert!(p.iter().any(|p| p[0] == 255) && p.iter().any(|p| p[0] == 0), "{backend:?}: drawn");
        // The destination of a pass's resolve.
        let ms = texture(&device, RGBA, 4);
        let r = raster(&device, "ps", 4, None);
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear(BLACK), store: false, resolve: Some(&target) }], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(pixels(&device, &target).iter().any(|p| partial(p[0])), "{backend:?}: resolved");
        let cs = shaders::hlsl("RWTexture2D<float4> t : register(u0); [numthreads(1, 1, 1)] void main() { t[uint2(0, 0)] = 1; }", "main", "cs_6_0");
        let m = message(device.create_compute(&cs, ComputeDesc { uav: &[&target], ..Default::default() }));
        assert!(m.contains("no_storage"), "{backend:?}: {m}");
        debug_common::clean(&device);
    }
}

/// What a pass's resolve refuses: a target of one sample, another format, a destination that
/// is a target of the pass.
#[test]
fn pass_resolves_refuse_what_resolves_refuse() {
    for device in devices() {
        let backend = device.backend();
        let ms = texture(&device, RGBA, 4);
        let plain = texture(&device, RGBA, 1);
        let other = device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::R16G16B16A16_FLOAT)).unwrap();
        let resolved = texture(&device, RGBA, 1);
        let mut list = device.create_command_list().unwrap();
        let one = [ColorTarget { view: &plain, load: Load::Clear(BLACK), store: true, resolve: Some(&resolved) }];
        assert!(value(list.begin_render(&RenderPassDesc { color: &one, depth: None })), "{backend:?}: one sample");
        let format = [ColorTarget { view: &ms, load: Load::Clear(BLACK), store: false, resolve: Some(&other) }];
        assert!(value(list.begin_render(&RenderPassDesc { color: &format, depth: None })), "{backend:?}: format");
        let twice = [ColorTarget { view: &ms, load: Load::Clear(BLACK), store: false, resolve: Some(&ms) }];
        assert!(list.begin_render(&RenderPassDesc { color: &twice, depth: None }).is_err(), "{backend:?}: itself");
        debug_common::clean(&device);
    }
}

/// A multisampled depth target tests and writes depth per sample.
#[test]
fn multisampled_depth() {
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        if !device.sample_counts(D32).contains(&4) {
            continue;
        }
        let (ms, depth, resolved) = (texture(&device, RGBA, 4), texture(&device, D32, 4), texture(&device, RGBA, 1));
        let r = raster(&device, "ps", 4, Some(D32));
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget { view: &ms, load: Load::Clear(BLACK), store: true, resolve: None }],
            depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), false)),
        })
        .unwrap();
        // The near triangle, then a far full-screen one that must not cover it.
        list.draw(&r, 3, 1, 0, 0, &push(RED, 0.2, false)).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(GREEN, 0.7, true)).unwrap();
        list.end_render().unwrap();
        list.resolve(&ms, &resolved).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let p = pixels(&device, &resolved);
        assert_eq!((p[(8 * SIZE) as usize], p[(SIZE - 1) as usize]), ([255, 0, 0, 255], [0, 255, 0, 255]), "{backend:?}");
        // Along the edge each sample is red or green: the two always add up.
        let edge: Vec<_> = p.iter().filter(|p| partial(p[0])).collect();
        assert!(edge.len() >= 4, "{backend:?}");
        assert!(edge.iter().all(|p| (p[0] as i32 + p[1] as i32 - 255).abs() <= 2), "{backend:?}: {edge:?}");
        debug_common::clean(&device);
    }
}

/// A compute shader that copies the 4 samples of pixel (`x`, `y`) of `t0` into `u0`.
fn read_samples(device: &Device, ms: &Texture, x: u32, y: u32) -> Vec<[f32; 4]> {
    let source = format!(
        r#"
Texture2DMS<float4> ms : register(t0);
RWStructuredBuffer<float4> samples : register(u0);
[numthreads(1, 1, 1)]
void main()
{{
    for (uint i = 0; i < 4; i++)
        samples[i] = ms.Load(int2({x}, {y}), i);
}}
"#
    );
    let out = device.create_buffer(BufferDesc { size: 64, stride: 16, ..Default::default() }).unwrap();
    let compute = device.create_compute(&shaders::hlsl(source, "main", "cs_6_0"), ComputeDesc { srv: &[ms], uav: &[&out], ..Default::default() }).unwrap();
    compute.dispatch(1, 1, 1, &[]).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    let bytes = rb.readback(64, 0).unwrap();
    bytes.chunks_exact(16).map(|s| std::array::from_fn(|i| f32::from_le_bytes(s[i * 4..][..4].try_into().unwrap()))).collect()
}

/// `Texture2DMS` SRVs read single samples: at an edge pixel they are each in or out, and
/// their average is what the resolve wrote.
#[test]
fn shaders_read_single_samples() {
    for device in devices() {
        let backend = device.backend();
        let (ms, resolved) = (texture(&device, RGBA, 4), texture(&device, RGBA, 1));
        draw_edge(&device, &raster(&device, "ps", 4, None), &ms);
        ms.resolve_to(&resolved).unwrap();
        let p = pixels(&device, &resolved);
        let (i, edge) = p.iter().enumerate().find(|(_, p)| partial(p[0])).unwrap();
        let samples = read_samples(&device, &ms, i as u32 % SIZE, i as u32 / SIZE);
        assert!(samples.iter().all(|s| s[0] == 0.0 || s[0] == 1.0), "{backend:?}: {samples:?}");
        let average = samples.iter().map(|s| s[0]).sum::<f32>() / 4.0;
        assert!((average * 255.0 - edge[0] as f32).abs() <= 1.0, "{backend:?}: samples {samples:?}, resolved {}", edge[0]);
        debug_common::clean(&device);
    }
}

/// A pixel shader reading `SV_SampleIndex` runs once per sample.
#[test]
fn sample_index_shades_per_sample() {
    for device in devices() {
        let backend = device.backend();
        let (ms, resolved) = (texture(&device, RGBA, 4), texture(&device, RGBA, 1));
        let r = raster(&device, "ps_sample", 4, None);
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear(BLACK), store: true, resolve: None }], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(WHITE, 0.0, true)).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let samples = read_samples(&device, &ms, 5, 9);
        for (i, s) in samples.iter().enumerate() {
            assert!((s[0] - (i + 1) as f32 / 8.0).abs() < 0.01, "{backend:?}: sample {i} is {s:?}");
        }
        ms.resolve_to(&resolved).unwrap();
        // (1 + 2 + 3 + 4) / 8 / 4 of 255.
        assert!(pixels(&device, &resolved).iter().all(|p| p[0].abs_diff(80) <= 1), "{backend:?}");
        debug_common::clean(&device);
    }
}

#[test]
fn mismatched_sample_counts_are_refused() {
    for device in devices() {
        let backend = device.backend();
        let (ms, plain) = (texture(&device, RGBA, 4), texture(&device, RGBA, 1));
        let (ms_depth, plain_depth) = (texture(&device, D32, 4), texture(&device, D32, 1));
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let create = |desc: RasterizerDesc<'_>| device.create_rasterizer(&vs, &ps, RasterizerDesc { push_size: 32, ..desc });

        // Baked targets: the description and every target agree.
        assert!(value(create(RasterizerDesc { rtv: &[&ms], samples: 1, ..Default::default() })), "{backend:?}: samples 1 on a x4 target");
        assert!(value(create(RasterizerDesc { rtv: &[&plain], samples: 4, ..Default::default() })), "{backend:?}: samples 4 on a x1 target");
        assert!(value(create(RasterizerDesc { rtv: &[&ms, &plain], ..Default::default() })), "{backend:?}: two counts");
        assert!(value(create(RasterizerDesc { rtv: &[&ms], dsv: Some(&plain_depth), ..Default::default() })), "{backend:?}: x4 colour, x1 depth");
        assert!(value(create(RasterizerDesc { rtv: &[&plain], dsv: Some(&ms_depth), ..Default::default() })), "{backend:?}: x1 colour, x4 depth");
        assert!(create(RasterizerDesc { rtv: &[&ms], samples: 4, ..Default::default() }).is_ok(), "{backend:?}");
        assert!(value(create(RasterizerDesc { rtv_formats: &[RGBA], samples: 3, ..Default::default() })), "{backend:?}: samples 3");

        // A pass: every target has one count, and so do the pipelines drawn in it.
        let color = |view| ColorTarget { view, load: Load::Load, store: true, resolve: None };
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&ms), color(&plain)], depth: None })), "{backend:?}: two counts in a pass");
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&ms)], depth: Some(DepthTarget::new(&plain_depth, Load::Load, true)) })), "{backend:?}: x1 depth in a x4 pass");
        let (one, four) = (raster(&device, "ps", 1, None), raster(&device, "ps", 4, None));
        list.begin_render(&RenderPassDesc { color: &[color(&ms)], depth: None }).unwrap();
        let refusal = message(list.draw(&one, 3, 1, 0, 0, &push(WHITE, 0.0, false)));
        assert!(refusal.contains("1 sample") && refusal.contains("4"), "{backend:?}: {refusal}");
        list.draw(&four, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&plain)], depth: None }).unwrap();
        assert!(value(list.draw(&four, 3, 1, 0, 0, &push(WHITE, 0.0, false))), "{backend:?}: a x4 pipeline in a x1 pass");
        list.draw(&one, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        debug_common::clean(&device);
    }
}

#[test]
fn unsupported_sample_counts_are_refused() {
    for device in devices() {
        let backend = device.backend();
        let d2 = |samples| TextureDesc::d2(SIZE, SIZE, RGBA).with_samples(samples);
        for n in [0, 3, 5, 16, 32] {
            assert!(value(device.create_texture(d2(n))), "{backend:?}: {n} samples");
        }
        // The counts the device lacks for a format are `Unsupported`, with the ones it has.
        let counts = device.sample_counts(RGBA);
        for n in SAMPLE_COUNTS.into_iter().filter(|n| !counts.contains(n)) {
            let refusal = device.create_texture(d2(n));
            assert!(matches!(refusal, Err(Error::Unsupported(_))), "{backend:?}: {n} samples");
            assert!(message(refusal).contains("sample_counts"), "{backend:?}");
            assert!(unsupported(device.create_rasterizer(
                &shaders::hlsl(SHADER, "vs", "vs_6_0"),
                &shaders::hlsl(SHADER, "ps", "ps_6_0"),
                RasterizerDesc { rtv_formats: &[RGBA], samples: n, push_size: 32, ..Default::default() }
            )));
        }
        // Multisampled textures are plain 2D targets.
        assert!(value(device.create_texture(d2(4).with_mips(2))), "{backend:?}: mips");
        // Several slices (a multiview pass's targets, tests/multiview.rs) on D3D12 and Vulkan.
        let slices = device.create_texture(d2(4).with_slices(2));
        if matches!(backend, BackendKind::D3D12 | BackendKind::Vulkan) {
            assert!(slices.is_ok(), "{backend:?}: slices");
        } else {
            assert!(unsupported(slices), "{backend:?}: slices");
        }
        assert!(value(device.create_texture(TextureDesc::d3(SIZE, SIZE, 2, RGBA).with_samples(4))), "{backend:?}: 3D");
        assert!(unsupported(device.create_texture(d2(4).with_mutable_format(true))), "{backend:?}: mutable_format");
        if device.format_caps(Format::BC1_UNORM).sampled {
            assert!(unsupported(device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::BC1_UNORM).with_samples(4))), "{backend:?}: BC1");
        }
        if device.capabilities().heaps {
            let heap = device.create_heap(HeapType::Default, 16 << 20).unwrap();
            assert!(unsupported(device.create_texture_placed(d2(4), Some((&heap, 0)))), "{backend:?}: placed");
        }
        debug_common::clean(&device);
    }
}

#[test]
fn multisampled_textures_refuse_what_they_cannot_do() {
    for device in devices() {
        let backend = device.backend();
        let (ms, plain, other) = (texture(&device, RGBA, 4), texture(&device, RGBA, 1), texture(&device, RGBA, 4));
        let buffer = device.create_buffer(BufferDesc { size: plain.size(), ..Default::default() }).unwrap();
        let region = CopyRegion::default();

        // Copies in every direction, with a message that says what to do instead.
        for (what, refusal) in [("readback", ms.copy_to(&buffer, &region)), ("copy", ms.copy_to(&plain, &region)), ("copy x4 to x4", ms.copy_to(&other, &region))] {
            let m = message(refusal);
            assert!(m.contains("resolve it first"), "{backend:?}: {what}: {m}");
        }
        assert!(value(buffer.copy_to(&ms, &region)), "{backend:?}: upload");
        assert!(value(plain.copy_to(&ms, &region)), "{backend:?}: copy into");
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.copy(&ms, &buffer, &region)), "{backend:?}: list copy");

        // No views, so no mips either; no UAVs.
        assert!(message(ms.view(&ViewDesc::new())).contains("no views"), "{backend:?}");
        assert!(value(ms.mip_view(0)), "{backend:?}: mip view");
        let cs = shaders::hlsl("RWTexture2D<float4> t : register(u0); [numthreads(1, 1, 1)] void main() { t[uint2(0, 0)] = 1; }", "main", "cs_6_0");
        assert!(message(device.create_compute(&cs, ComputeDesc { uav: &[&ms], ..Default::default() })).contains("UAV"), "{backend:?}");
        assert!(unsupported(ms.export_native()), "{backend:?}: export_native");

        // Resolves: a multisampled colour source, an ordinary destination of the same format and size.
        assert!(value(plain.resolve_to(&other)), "{backend:?}: x1 source");
        assert!(value(ms.resolve_to(&other)), "{backend:?}: x4 destination");
        assert!(value(ms.resolve_to(&buffer)), "{backend:?}: buffer destination");
        assert!(value(ms.resolve_to(&device.create_texture(TextureDesc::d2(8, 8, RGBA)).unwrap())), "{backend:?}: another size");
        assert!(value(ms.resolve_to(&texture(&device, Format::B8G8R8A8_UNORM, 1))), "{backend:?}: another format");
        assert!(value(ms.resolve_to(&device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_mips(2)).unwrap())), "{backend:?}: destination mips");
        if device.sample_counts(D32).contains(&4) {
            assert!(unsupported(texture(&device, D32, 4).resolve_to(&texture(&device, D32, 1))), "{backend:?}: depth resolve");
        }
        if device.sample_counts(Format::R8G8B8A8_UINT).contains(&4) {
            assert!(unsupported(texture(&device, Format::R8G8B8A8_UINT, 4).resolve_to(&texture(&device, Format::R8G8B8A8_UINT, 1))), "{backend:?}: integer resolve");
        }
        // Main lists only, and not inside a pass.
        if let Ok(mut compute) = device.create_command_list_for(QueueKind::Compute) {
            assert!(value(compute.resolve(&ms, &plain)), "{backend:?}: resolve on a compute list");
        }
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &other, load: Load::Load, store: true, resolve: None }], depth: None }).unwrap();
        assert!(value(list.resolve(&ms, &plain)), "{backend:?}: resolve in a pass");
        list.end_render().unwrap();
        list.resolve(&ms, &plain).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        debug_common::clean(&device);
    }
}

/// A pass resolves an integer target to each pixel's sample zero where
/// `Device::resolves_integer_in_pass` (Vulkan with dynamic rendering): every resolved pixel is
/// the clear or the triangle's value, never a blend of the two, and the edge pixels the
/// triangle half covers come out as one or the other. Elsewhere the pass is refused; a resolve
/// outside a pass always is.
#[test]
fn a_pass_resolves_an_integer_target_by_sample_zero() {
    const INT_SHADER: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 slanted[3] = { float2(-1, -1), float2(-1, 1), float2(0.8, -0.6) };
    return float4(slanted[id], 0, 1);
}
uint2 ps() : SV_Target0
{
    return uint2(7, 0xDEADBEEF);
}
"#;
    const RG32U: Format = Format::R32G32_UINT;
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        if !device.sample_counts(RG32U).contains(&4) {
            continue;
        }
        let vs = shaders::hlsl(INT_SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(INT_SHADER, "ps", "ps_6_0");
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RG32U], cull: CullMode::None, samples: 4, ..Default::default() }).unwrap();
        let ms = texture(&device, RG32U, 4);
        let resolved = texture(&device, RG32U, 1);
        assert!(unsupported(ms.resolve_to(&resolved)), "{backend:?}: an integer resolve outside a pass");
        let mut list = device.create_command_list().unwrap();
        let begun = list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear([0.0; 4]), store: false, resolve: Some(&resolved) }], depth: None });
        if !device.resolves_integer_in_pass() {
            assert!(unsupported(begun), "{backend:?}: refused where the device cannot");
            continue;
        }
        begun.unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let rb = device.create_buffer(BufferDesc { size: resolved.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        resolved.copy_to(&rb, &CopyRegion::default()).unwrap();
        let all = rb.readback2d(resolved.row_pitch(), SIZE, SIZE, 8).unwrap();
        let px: Vec<[u32; 2]> = all.chunks_exact(8).map(|p| [u32::from_le_bytes(p[..4].try_into().unwrap()), u32::from_le_bytes(p[4..].try_into().unwrap())]).collect();
        for (i, p) in px.iter().enumerate() {
            assert!(*p == [0, 0] || *p == [7, 0xDEADBEEF], "{backend:?}: pixel {i} is {p:x?}, a blend");
        }
        assert!(px.contains(&[0, 0]) && px.contains(&[7, 0xDEADBEEF]), "{backend:?}: the triangle and the clear");
        debug_common::clean(&device);
    }
}

/// A pass resolves its depth target to each pixel's sample zero where
/// `Device::resolves_depth_in_pass`: a slanted plane's depth, read at sample zero's place --
/// (0.375, 0.125) in the pixel where `Device::standard_sample_locations` -- not at the centre
/// and not an average. Elsewhere the pass is refused.
#[test]
fn a_pass_resolves_its_depth_to_sample_zero() {
    const PLANE: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    float2 p = whole[id];
    return float4(p, 0.5 + 0.25 * p.x + 0.125 * p.y, 1);
}
float4 ps() : SV_Target0
{
    return float4(1, 1, 1, 1);
}
"#;
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        if !device.sample_counts(D32).contains(&4) {
            continue;
        }
        let vs = shaders::hlsl(PLANE, "vs", "vs_6_0");
        let ps = shaders::hlsl(PLANE, "ps", "ps_6_0");
        let r = device
            .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(D32), depth: DepthState { compare: CompareOp::Always, write: true, ..Default::default() }, cull: CullMode::None, samples: 4, ..Default::default() })
            .unwrap();
        let colour = texture(&device, RGBA, 4);
        let ms = texture(&device, D32, 4);
        let resolved = texture(&device, D32, 1);
        let mut list = device.create_command_list().unwrap();
        let begun = list.begin_render(&RenderPassDesc {
            color: &[ColorTarget::new(&colour, Load::Clear(BLACK), false)],
            depth: Some(DepthTarget { resolve: Some(&resolved), ..DepthTarget::new(&ms, Load::Clear(0.0), false) }),
        });
        if !device.resolves_depth_in_pass() {
            assert!(unsupported(begun), "{backend:?}: refused where the device cannot");
            continue;
        }
        begun.unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let rb = device.create_buffer(BufferDesc { size: resolved.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        resolved.copy_to(&rb, &CopyRegion::default()).unwrap();
        let all = rb.readback2d(resolved.row_pitch(), SIZE, SIZE, 4).unwrap();
        let depth: Vec<f32> = all.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        // The plane at a point of the target, x right and y down in pixels.
        let plane = |fx: f32, fy: f32| 0.5 + 0.25 * (2.0 * fx / SIZE as f32 - 1.0) + 0.125 * (1.0 - 2.0 * fy / SIZE as f32);
        let (ox, oy) = if device.standard_sample_locations() { (0.375, 0.125) } else { (0.5, 0.5) };
        for (i, d) in depth.iter().enumerate() {
            let (x, y) = ((i as u32 % SIZE) as f32, (i as u32 / SIZE) as f32);
            if device.standard_sample_locations() {
                assert!((d - plane(x + ox, y + oy)).abs() < 1e-5, "{backend:?}: pixel ({x}, {y}) is {d}, sample zero's plane {}", plane(x + ox, y + oy));
            } else {
                assert!((d - plane(x + 0.5, y + 0.5)).abs() < 0.02, "{backend:?}: pixel ({x}, {y}) is {d}");
            }
        }
        // Sample zero is not the centre: the two differ by more than the tolerance above.
        assert!((plane(0.375, 0.125) - plane(0.5, 0.5)).abs() > 1e-3);
        debug_common::clean(&device);
    }
}

/// Alpha-to-coverage: a half-transparent triangle over the whole target covers about half of
/// each pixel's samples, with no blending; without it, every sample.
#[test]
fn alpha_becomes_coverage() {
    for device in devices() {
        let backend = device.backend();
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let (ms, resolved) = (texture(&device, RGBA, 4), texture(&device, RGBA, 1));
        let reds = |alpha_to_coverage: bool, alpha: f32| {
            let r = device
                .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, push_size: 32, samples: 4, alpha_to_coverage, ..Default::default() })
                .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&ms, Load::Clear(BLACK), true)], depth: None }).unwrap();
            list.draw(&r, 3, 1, 0, 0, &push([1.0, 0.0, 0.0, alpha], 0.0, true)).unwrap();
            list.end_render().unwrap();
            list.resolve(&ms, &resolved).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            pixels(&device, &resolved).iter().map(|p| p[0] as u32).sum::<u32>() / (SIZE * SIZE)
        };
        assert_eq!(reds(false, 0.5), 255, "{backend:?}: without");
        let half = reds(true, 0.5);
        assert!((64..=191).contains(&half), "{backend:?}: half coverage gave {half}");
        assert_eq!(reds(true, 1.0), 255, "{backend:?}: opaque");
        assert_eq!(reds(true, 0.0), 0, "{backend:?}: transparent");
        debug_common::clean(&device);
    }
}

/// The View's merged pass on transient targets (`TextureDesc::transient`): an averaged colour,
/// an integer word resolved to sample zero (`resolves_integer_in_pass`) and a depth resolved to
/// sample zero (`resolves_depth_in_pass`), each multisampled target transient, none stored.
/// The resolved images are the same as with ordinary targets, and the transient ones get no
/// memory exactly where the device has memoryless targets.
#[test]
fn transient_targets_resolve_as_kept_ones() {
    const MERGED: &str = r#"
struct Push { float4 color; float z; uint full; uint pad0; uint pad1; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
struct Out { float4 color : SV_Target0; uint word : SV_Target1; };
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 slanted[3] = { float2(-1, -1), float2(-1, 1), float2(0.8, -0.6) };
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    float2 p = push.full != 0 ? whole[id] : slanted[id];
    return float4(p, push.z + (push.full != 0 ? 0.125 * p.x : 0.0), 1);
}
Out ps()
{
    Out o;
    o.color = push.color;
    o.word = push.full != 0 ? 0xC0FFEEu : 0xBADF00Du;
    return o;
}
"#;
    const WORD: Format = Format::R32_UINT;
    for device in devices_and_fallbacks() {
        let backend = device.backend();
        if !device.sample_counts(D32).contains(&4) || !device.sample_counts(WORD).contains(&4) {
            continue;
        }
        let word = device.resolves_integer_in_pass();
        let depth = device.resolves_depth_in_pass();
        let formats: &[Format] = if word { &[RGBA, WORD] } else { &[RGBA] };
        let ps = if word { "ps" } else { "ps_colour" };
        let source = format!("{MERGED}\nfloat4 ps_colour() : SV_Target0 {{ return push.color; }}\n");
        let vs = shaders::hlsl(&source, "vs", "vs_6_0");
        let ps = shaders::hlsl(&source, ps, "ps_6_0");
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: formats, dsv_format: Some(D32), cull: CullMode::None, push_size: 32, samples: 4, ..Default::default() }).unwrap();
        // One frame: the resolved colour, word and depth (as bytes), its targets transient or not.
        let frame = |transient: bool| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let ms = |format| device.create_texture(TextureDesc::d2(SIZE, SIZE, format).with_samples(4).with_transient(transient)).unwrap();
            let (colour, word_ms, depth_ms) = (ms(RGBA), ms(WORD), ms(D32));
            for t in [&colour, &word_ms, &depth_ms] {
                assert_eq!(t.info().texture.unwrap().transient, transient, "{backend:?}");
            }
            // The word may keep memory where a device resolves integers outside the tile
            // (MoltenVK).
            for t in [&colour, &depth_ms] {
                assert_eq!(t.memoryless(), transient && device.memoryless_targets(), "{backend:?}: transient {transient}");
            }
            assert!(transient || !word_ms.memoryless(), "{backend:?}");
            let (colour_out, word_out, depth_out) = (texture(&device, RGBA, 1), texture(&device, WORD, 1), texture(&device, D32, 1));
            let mut color = vec![ColorTarget { view: &colour, load: Load::Clear(BLACK), store: false, resolve: Some(&colour_out) }];
            if word {
                color.push(ColorTarget { view: &word_ms, load: Load::Clear([0.0; 4]), store: false, resolve: Some(&word_out) });
            }
            let depth_target = DepthTarget { resolve: depth.then_some(&depth_out), ..DepthTarget::new(&depth_ms, Load::Clear(1.0), false) };
            // Twice over the same targets: each frame clears what the last left undefined.
            for _ in 0..2 {
                let mut list = device.create_command_list().unwrap();
                list.begin_render(&RenderPassDesc { color: &color, depth: Some(depth_target) }).unwrap();
                list.draw(&r, 3, 1, 0, 0, &push(RED, 0.2, false)).unwrap();
                list.draw(&r, 3, 1, 0, 0, &push(GREEN, 0.5, true)).unwrap();
                list.end_render().unwrap();
                device.submit(list).unwrap().wait().unwrap();
            }
            let bytes = |t: &Texture, size: u32| {
                let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
                t.copy_to(&rb, &CopyRegion::default()).unwrap();
                rb.readback2d(t.row_pitch(), SIZE, SIZE, size).unwrap()
            };
            let w = if word { bytes(&word_out, 4) } else { Vec::new() };
            let d = if depth { bytes(&depth_out, 4) } else { Vec::new() };
            (bytes(&colour_out, 4), w, d)
        };
        let kept = frame(false);
        let px: Vec<&[u8]> = kept.0.chunks_exact(4).collect();
        assert!(px.iter().any(|p| partial(p[0])) && px.contains(&&[255, 0, 0, 255][..]) && px.contains(&&[0, 255, 0, 255][..]), "{backend:?}: the near triangle over the far plane");
        if word {
            let words: Vec<u32> = kept.1.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            assert!(words.contains(&0xBADF00D) && words.contains(&0xC0FFEE) && words.iter().all(|w| *w == 0xBADF00D || *w == 0xC0FFEE), "{backend:?}: words");
        }
        if depth {
            let depths: Vec<f32> = kept.2.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            assert!(depths.iter().any(|d| (d - 0.2).abs() < 1e-6) && depths.iter().any(|d| *d > 0.3 && *d < 0.7), "{backend:?}: depths");
        }
        assert!(kept == frame(true), "{backend:?} ({}): transient targets resolve otherwise than kept ones", device.info().name);
        // Apple-silicon Macs are tilers: Metal must give transient targets no memory there.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if backend == BackendKind::Metal {
            assert!(device.memoryless_targets(), "Metal on Apple silicon has memoryless targets");
        }
        debug_common::clean(&device);
    }
}

/// Depth clamp: a triangle beyond the far plane is clipped away, or drawn at depth 1 with it.
#[test]
fn depth_clamp_draws_what_clipping_drops() {
    for device in devices() {
        let backend = device.backend();
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let desc = |depth_clamp| RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, push_size: 32, depth_clamp, ..Default::default() };
        if !device.capabilities().depth_clamp {
            assert!(unsupported(device.create_rasterizer(&vs, &ps, desc(true))), "{backend:?}");
            continue;
        }
        let target = texture(&device, RGBA, 1);
        for (depth_clamp, expected) in [(false, [0, 0, 0, 255]), (true, [0, 255, 0, 255])] {
            let r = device.create_rasterizer(&vs, &ps, desc(depth_clamp)).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear(BLACK), true)], depth: None }).unwrap();
            list.draw(&r, 3, 1, 0, 0, &push(GREEN, 1.5, true)).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            assert!(pixels(&device, &target).iter().all(|p| *p == expected), "{backend:?}: clamp {depth_clamp}");
        }
        debug_common::clean(&device);
    }
}

/// The depth bounds test: draws land only where the depth already in the target is inside the
/// range of `set_depth_bounds`, and every pass opens at the whole range.
#[test]
fn depth_bounds_keep_pixels_by_stored_depth() {
    for device in devices() {
        let backend = device.backend();
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let depth_state = DepthState { compare: CompareOp::Always, write: false, ..Default::default() };
        let desc = RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(D32), depth: depth_state, cull: CullMode::None, push_size: 32, depth_bounds: true, ..Default::default() };
        let (target, depth) = (texture(&device, RGBA, 1), texture(&device, D32, 1));
        let mut list = device.create_command_list().unwrap();
        if !device.capabilities().depth_bounds {
            assert!(unsupported(device.create_rasterizer(&vs, &ps, desc)), "{backend:?}");
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear(BLACK), true)], depth: None }).unwrap();
            assert!(unsupported(list.set_depth_bounds(0.0, 1.0)), "{backend:?}");
            continue;
        }
        assert!(value(device.create_rasterizer(&vs, &ps, RasterizerDesc { dsv_format: None, ..desc })), "{backend:?}: no depth target");
        let r = device.create_rasterizer(&vs, &ps, desc).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let half = SIZE / 2;
        let depth_target = Some(DepthTarget::new(&depth, Load::Clear(0.5), true));
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear(BLACK), true)], depth: depth_target }).unwrap();
        assert!(value(list.set_depth_bounds(0.5, 0.25)), "{backend:?}: min above max");
        assert!(value(list.set_depth_bounds(0.0, 1.5)), "{backend:?}: max above 1");
        list.set_scissor(Rect { x: half, y: 0, width: half, height: SIZE }).unwrap();
        list.set_depth_bounds(0.25, 0.75).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(GREEN, 0.0, true)).unwrap();
        list.set_scissor(Rect { x: 0, y: 0, width: half, height: SIZE }).unwrap();
        list.set_depth_bounds(0.0, 0.25).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(RED, 0.0, true)).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        for (i, p) in pixels(&device, &target).iter().enumerate() {
            let expected = if (i as u32 % SIZE) < half { [0, 0, 0, 255] } else { [0, 255, 0, 255] };
            assert_eq!(*p, expected, "{backend:?}: pixel {i}");
        }
        // The next pass is back at 0..=1, whatever the last one ended with.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Load, true)], depth: depth_target }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(BLUE, 0.0, true)).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(pixels(&device, &target).iter().all(|p| *p == [0, 0, 255, 255]), "{backend:?}: second pass");
        debug_common::clean(&device);
    }
}

/// A transient texture is only ever a target of a render pass that neither loads nor stores
/// it: everything else is refused, on every backend.
#[test]
fn transient_textures_are_only_pass_targets() {
    for device in devices() {
        let backend = device.backend();
        let ms = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_samples(4).with_transient(true)).unwrap();
        let one = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_transient(true)).unwrap();
        let resolved = texture(&device, RGBA, 1);
        let r = raster(&device, "ps", 4, None);
        let pass = |load: Load<[f32; 4]>, store: bool, target: &Texture, resolve: Option<&Texture>| {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: target, load, store, resolve }], depth: None }).map(|_| list)
        };
        assert!(value(pass(Load::Load, false, &ms, Some(&resolved))), "{backend:?}: loaded");
        assert!(value(pass(Load::Clear(BLACK), true, &ms, Some(&resolved))), "{backend:?}: stored");
        assert!(value(pass(Load::Clear(BLACK), true, &one, None)), "{backend:?}: stored (1 sample)");
        let ms_kept = texture(&device, RGBA, 4);
        assert!(value(pass(Load::Clear(BLACK), false, &ms_kept, Some(&one))), "{backend:?}: a transient resolve destination");
        // The pass that is allowed, drawn.
        let mut list = pass(Load::DontCare, false, &ms, Some(&resolved)).unwrap();
        list.draw(&r, 3, 1, 0, 0, &push(WHITE, 0.0, false)).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(value(ms.resolve_to(&resolved)), "{backend:?}: resolved outside a pass");
        let rb = device.create_buffer(BufferDesc { size: one.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        assert!(value(one.copy_to(&rb, &CopyRegion::default())), "{backend:?}: copied");
        assert!(value(resolved.copy_to(&one, &CopyRegion::default())), "{backend:?}: copied to");
        let cs = shaders::hlsl("Texture2D<float4> t : register(t0); RWTexture2D<float4> o : register(u0); [numthreads(1, 1, 1)] void main() { o[uint2(0, 0)] = t[uint2(0, 0)]; }", "main", "cs_6_0");
        let out = texture(&device, RGBA, 1);
        assert!(value(device.create_compute(&cs, ComputeDesc { srv: &[&one], uav: &[&out], ..Default::default() })), "{backend:?}: an SRV");
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        assert!(value(device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&one], cull: CullMode::None, push_size: 32, ..Default::default() })), "{backend:?}: a baked target");
        if let Ok(heap) = device.create_heap(HeapType::Default, 1 << 20) {
            assert!(unsupported(device.create_texture_placed(TextureDesc::d2(SIZE, SIZE, RGBA).with_transient(true), Some((&heap, 0)))), "{backend:?}: in a heap");
        }
        assert!(unsupported(device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::BC1_UNORM).with_transient(true))), "{backend:?}: not a target format");
        assert!(unsupported(device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_subsampled(true).with_transient(true))), "{backend:?}: subsampled");
        debug_common::clean(&device);
    }
}
