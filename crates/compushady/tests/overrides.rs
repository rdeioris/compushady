//! WGSL `override` declarations given their values when the shader is made
//! (`shaders::wgsl_overrides`).

use compushady::shaders::WgslOptions;
use compushady::*;

mod debug_common;

const COMPUTE: &str = r#"
override scale: f32 = 2.0;
@id(7) override bonus: bool = false;
override count: u32;
const BASE: f32 = 1.0;

@group(0) @binding(0) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn main() {
    out[0] = f32(count) * scale + BASE + select(0.0, 100.0, bonus);
}
"#;

/// Overrides beside immediates, a texture and a second entry point: the rest of the module
/// survives the rewrite.
const RASTER: &str = r#"
struct P { tint: vec4<f32> }
var<immediate> p: P;
override red: f32 = 0.0;
override size: f32 = 1.0;
@group(0) @binding(1024) var t: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy * size, 0.0, 1.0);
}
@fragment
fn ps() -> @location(0) vec4<f32> {
    return vec4<f32>(red, textureLoad(t, vec2<i32>(0, 0), 0).g, 0.0, 1.0) * p.tint;
}
"#;

fn run(device: &Device, overrides: &[(&str, f64)]) -> f32 {
    let shader = shaders::wgsl_overrides(COMPUTE, "main", WgslOptions::default(), overrides).unwrap();
    let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
    let compute = device.create_compute(&shader, ComputeDesc { uav: &[&out], ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
    compute.dispatch(1, 1, 1, &[]).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    f32::from_le_bytes(rb.readback(4, 0).unwrap().try_into().unwrap())
}

#[test]
fn overrides_take_values_and_defaults() {
    for device in debug_common::devices() {
        let backend = device.backend();
        assert_eq!(run(&device, &[("count", 3.0)]), 7.0, "{backend:?}: defaults");
        assert_eq!(run(&device, &[("count", 3.0), ("scale", 0.5), ("7", 1.0)]), 102.5, "{backend:?}: by name and by id");
        debug_common::clean(&device);
    }
}

#[test]
fn override_mistakes_are_shader_errors() {
    let make = |overrides: &[(&str, f64)]| shaders::wgsl_overrides(COMPUTE, "main", WgslOptions::default(), overrides);
    let shader = |r: Result<Shader>| matches!(r, Err(Error::Shader { .. }));
    assert!(shader(make(&[])), "count has no value");
    assert!(shader(make(&[("count", 1.0), ("missing", 1.0)])), "no such override");
    assert!(shader(make(&[("count", 1.0), ("bonus", 1.0)])), "an override with an id goes by its number");
    assert!(shader(make(&[("count", -1.0)])), "a u32 cannot be negative");
    assert!(shader(shaders::wgsl_overrides("not wgsl", "main", WgslOptions::default(), &[])), "parse error");
    assert!(make(&[("count", 1.0)]).is_ok());
}

#[test]
fn overrides_beside_immediates_and_textures() {
    for device in debug_common::devices() {
        let backend = device.backend();
        if backend == BackendKind::Wgpu {
            continue;
        }
        let stage = |entry, overrides: &[(&str, f64)]| shaders::wgsl_overrides(RASTER, entry, WgslOptions::default(), overrides).unwrap();
        let green = device.create_texture(TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM)).unwrap();
        let up = device.create_buffer(BufferDesc { size: green.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&[0, 255, 0, 255], 0).unwrap();
        up.copy_to(&green, &CopyRegion::default()).unwrap();
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        let tint: Vec<u8> = [1.0f32, 0.2, 1.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        for (red, expected) in [(0.0, [0, 51, 0, 255]), (1.0, [255, 51, 0, 255])] {
            let (vs, ps) = (stage("vs", &[("size", 3.0)]), stage("ps", &[("red", red)]));
            let r = device
                .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], srv: &[&green], cull: CullMode::None, push_size: 16, ..Default::default() })
                .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([0.0; 4]), true)], depth: None }).unwrap();
            list.draw(&r, 3, 1, 0, 0, &tint).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            target.copy_to(&rb, &CopyRegion::default()).unwrap();
            let pixels = rb.readback2d(target.row_pitch(), 4, 4, 4).unwrap();
            assert!(pixels.chunks_exact(4).all(|p| p == expected), "{backend:?}: red {red}: {:?}", &pixels[..4]);
        }
        debug_common::clean(&device);
    }
}
