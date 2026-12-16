//! Fragment density maps (`Device::create_density_map`, `CommandList::set_density_map`).
//! WGSL only, so the file also runs where there is no DXC (Android).

use compushady::*;

mod debug_common;

const SHADER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}
@fragment
fn ps() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
"#;

/// A subsampled target drawn into an ordinary texture, through a subsampled sampler.
const UNPACK: &str = r#"
@group(0) @binding(1024) var t: texture_2d<f32>;
@group(0) @binding(3072) var s: sampler;
struct V { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}
@fragment fn ps(v: V) -> @location(0) vec4<f32> {
    return textureSample(t, s, v.uv);
}
"#;

/// The targets of a pass with a density map: subsampled where the device wants them so, or
/// with `CS_SUBSAMPLED` set.
fn target(device: &Device) -> Texture {
    let plain = device.density_map_limits().unwrap().plain_targets && std::env::var_os("CS_SUBSAMPLED").is_none();
    device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_subsampled(!plain)).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()))
}

/// The pixels of a target: read back, or drawn into an ordinary texture first.
fn target_pixels(device: &Device, t: &Texture) -> Vec<[u8; 4]> {
    if !t.info().texture.unwrap().subsampled {
        return pixels(device, t);
    }
    assert!(matches!(t.copy_to(&device.create_buffer(BufferDesc { size: 4 * (SIZE * SIZE) as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap(), &CopyRegion::default()), Err(Error::Value(_))));
    let sampler = device.create_sampler(SamplerDesc { address_mode_u: AddressMode::Clamp, address_mode_v: AddressMode::Clamp, subsampled: true, ..Default::default() }).unwrap();
    let (vs, ps) = (shaders::wgsl(UNPACK, "vs"), shaders::wgsl(UNPACK, "ps"));
    let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], srv: &[t], samplers: &[&sampler], cull: CullMode::None, ..Default::default() }).unwrap();
    let out = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&out, Load::Clear([0.0, 0.0, 1.0, 1.0]), true)], depth: None }).unwrap();
    list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
    pixels(device, &out)
}

const RGBA: Format = Format::R8G8B8A8_UNORM;
const SIZE: u32 = 512;

fn pixels(device: &Device, t: &Texture) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap().chunks_exact(4).map(|p| p.try_into().unwrap()).collect()
}

/// One full-target triangle in a pass with `map`: the target's pixels are all green. Returns
/// the pixel shader's invocations where the device counts them.
fn draw(device: &Device, r: &Rasterizer, map: &Texture) -> Option<u64> {
    let backend = device.backend();
    let target = target(device);
    let statistics = device.capabilities().pipeline_statistics.then(|| device.create_queries(QueryKind::PipelineStatistics, 1).unwrap());
    let readback = device.create_buffer(BufferDesc { size: PipelineStatistics::SIZE, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([1.0, 0.0, 0.0, 1.0]), true)], depth: None }).unwrap();
    list.set_density_map(map).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
    if let Some(q) = &statistics {
        list.begin_query(q, 0).unwrap();
    }
    list.draw(r, 3, 1, 0, 0, &[]).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
    if let Some(q) = &statistics {
        list.end_query(q, 0).unwrap();
    }
    list.end_render().unwrap();
    if let Some(q) = &statistics {
        list.resolve_queries(q, 0..1, &readback, 0).unwrap();
    }
    device.submit(list).unwrap().wait().unwrap();
    let all = target_pixels(device, &target);
    let green = all.iter().filter(|p| **p == [0, 255, 0, 255]).count();
    assert_eq!(green, all.len(), "{backend:?}: the triangle covers the target whatever the density (a pixel: {:?})", all[all.len() / 2]);
    statistics.map(|_| PipelineStatistics::from_bytes(&readback.readback(0, 0).unwrap()).unwrap().pixel_invocations)
}

#[test]
fn a_density_map_thins_the_pixel_shaders_work() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let Some(limits) = device.density_map_limits() else {
            assert!(!device.capabilities().density_map);
            assert!(matches!(device.create_density_map(8, 8), Err(Error::Unsupported(_))), "{backend:?}");
            let (vs, ps) = (shaders::wgsl(SHADER, "vs"), shaders::wgsl(SHADER, "ps"));
            let desc = RasterizerDesc { rtv_formats: &[RGBA], density_map: true, cull: CullMode::None, ..Default::default() };
            assert!(matches!(device.create_rasterizer(&vs, &ps, desc), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        };
        assert!(device.capabilities().density_map);
        let (min, max) = (limits.min_size(SIZE, SIZE), limits.max_size(SIZE, SIZE));
        println!("{backend:?}: {limits:?}, maps for {SIZE} x {SIZE} from {min:?} to {max:?}, {}", device.debug_render_path());
        let (w, h) = (16.clamp(min.0, max.0), 16.clamp(min.1, max.1));
        let (vs, ps) = (shaders::wgsl(SHADER, "vs"), shaders::wgsl(SHADER, "ps"));
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], density_map: true, cull: CullMode::None, ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let full = device.create_density_map(w, h).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        device.upload_densities(&full, &vec![[1.0, 1.0]; (w * h) as usize]).unwrap();
        let coarse = device.create_density_map(w, h).unwrap();
        device.upload_densities(&coarse, &vec![[0.25, 0.25]; (w * h) as usize]).unwrap();
        // The middle at full resolution, the rest at a quarter: foveation.
        let fovea = device.create_density_map(w, h).unwrap();
        let densities: Vec<[f32; 2]> = (0..w * h).map(|i| if (i % w).abs_diff(w / 2) <= w / 4 && (i / w).abs_diff(h / 2) <= h / 4 { [1.0, 1.0] } else { [0.25, 0.25] }).collect();
        device.upload_densities(&fovea, &densities).unwrap();
        let counts = [draw(&device, &r, &full), draw(&device, &r, &fovea), draw(&device, &r, &coarse)];
        println!("{backend:?}: pixel shader invocations at full density, foveated, coarse: {counts:?}");
        if let [Some(full), Some(fovea), Some(coarse)] = counts {
            assert!(coarse < fovea && fovea < full, "{backend:?}: {counts:?}");
        }
        debug_common::clean(&device);
    }
}

#[test]
fn density_map_mistakes() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let Some(limits) = device.density_map_limits() else { continue };
        let (min, max) = (limits.min_size(SIZE, SIZE), limits.max_size(SIZE, SIZE));
        let (vs, ps) = (shaders::wgsl(SHADER, "vs"), shaders::wgsl(SHADER, "ps"));
        let with = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], density_map: true, cull: CullMode::None, ..Default::default() }).unwrap();
        let without = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], ..Default::default() }).unwrap();
        let target = target(&device);
        let map = device.create_density_map(min.0, min.1).unwrap();
        device.upload_densities(&map, &vec![[1.0, 1.0]; (min.0 * min.1) as usize]).unwrap();
        let plain = device.create_texture(TextureDesc::d2(min.0, min.1, DENSITY_MAP_FORMAT)).unwrap();
        let pass = RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([0.0; 4]), true)], depth: None };
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));

        let mut list = device.create_command_list().unwrap();
        assert!(value(list.set_density_map(&map)), "{backend:?}: outside a pass");
        list.begin_render(&pass).unwrap();
        assert!(value(list.draw(&with, 3, 1, 0, 0, &[])), "{backend:?}: a density pipeline in a pass without a map");
        assert!(value(list.set_density_map(&plain)), "{backend:?}: any texture");
        if max.0 < u32::MAX / 2 {
            let big = device.create_density_map(max.0 + 1, max.1).unwrap();
            assert!(value(list.set_density_map(&big)), "{backend:?}: too fine a map");
        }
        list.set_density_map(&map).unwrap();
        assert!(value(list.set_density_map(&map)), "{backend:?}: twice");
        assert!(value(list.draw(&without, 3, 1, 0, 0, &[])), "{backend:?}: an ordinary pipeline in a pass with a map");
        list.draw(&with, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(value(device.upload_densities(&map, &[[1.0, 1.0]])), "{backend:?}: too few densities");
        debug_common::clean(&device);
    }
}

/// How far apart the shaded pixels are: an eighth a pixel.
const SPACING: &str = r#"
@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}
@fragment
fn ps(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(abs(dpdx(pos.x)) / 8.0, abs(dpdy(pos.y)) / 8.0, 0.0, 1.0);
}
"#;

/// Stereo foveation: a multiview pass with one map for both views, and with a layer for each.
#[test]
fn each_view_has_its_own_densities() {
    for device in debug_common::devices() {
        let backend = device.backend();
        let Some(limits) = device.density_map_limits() else {
            assert!(matches!(device.create_density_map_array(8, 8, 2), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        };
        assert!(matches!(device.create_density_map_array(8, 8, 0), Err(Error::Value(_))));
        if device.capabilities().max_views < 2 || !limits.plain_targets {
            println!("{backend:?}: skipped, {} views, {limits:?}", device.capabilities().max_views);
            continue;
        }
        let (min, max) = (limits.min_size(SIZE, SIZE), limits.max_size(SIZE, SIZE));
        let (w, h) = (16.clamp(min.0, max.0), 16.clamp(min.1, max.1));
        let layer = (w * h) as usize;
        let (fine, coarse) = ([1.0f32, 1.0], [0.25f32, 0.25]);
        let (vs, ps) = (shaders::wgsl(SPACING, "vs"), shaders::wgsl(SPACING, "ps"));
        let pipeline = |views| device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], density_map: true, cull: CullMode::None, views, ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let stereo = pipeline(2);
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA).with_slices(2)).unwrap();
        let spacing = |map: &Texture| -> [u8; 2] {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([1.0; 4]), true)], depth: None }).unwrap();
            list.set_density_map(map).unwrap();
            list.draw(&stereo, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            [0, 1].map(|slice| {
                let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
                target.copy_to(&rb, &CopyRegion { src_slice: slice, ..Default::default() }).unwrap();
                rb.readback2d(target.row_pitch(), SIZE, SIZE, 4).unwrap()[((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize]
            })
        };
        let of = |layers: &[[f32; 2]]| {
            let map = device.create_density_map_array(w, h, layers.len() as u32).unwrap();
            let densities: Vec<[f32; 2]> = layers.iter().flat_map(|d| vec![*d; layer]).collect();
            device.upload_densities(&map, &densities).unwrap();
            assert!(matches!(device.upload_densities(&map, &densities[1..]), Err(Error::Value(_))));
            map
        };
        let got = [spacing(&of(&[fine])), spacing(&of(&[coarse])), spacing(&of(&[fine, coarse])), spacing(&of(&[coarse, fine]))];
        println!("{backend:?} ({}): pixel spacing by view, in 1/32: fine {:?}, coarse {:?}, fine and coarse {:?}, coarse and fine {:?}", device.debug_render_path(), got[0], got[1], got[2], got[3]);
        let [near, far] = [got[0][0], got[1][0]];
        assert!(far > near, "{backend:?}: {got:?}");
        assert_eq!(got, [[near, near], [far, far], [near, far], [far, near]], "{backend:?}");

        // A layer too many for the views, or for a pass without multiview.
        let single = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        for (target, layers) in [(&target, 3), (&single, 2)] {
            let map = of(&vec![fine; layers]);
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(target, Load::Clear([1.0; 4]), true)], depth: None }).unwrap();
            assert!(matches!(list.set_density_map(&map), Err(Error::Value(_))), "{backend:?}: {layers} layers");
        }
        debug_common::clean(&device);
    }
}
