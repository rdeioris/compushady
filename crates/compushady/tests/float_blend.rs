//! Additive blending on single-channel float targets: what the compushady::html mask atlas needs.
use compushady::shaders;
use compushady::{
    BackendKind, BlendComponent, BlendFactor, BlendOp, BlendState, BufferDesc, ColorTarget,
    CopyRegion, CullMode, Device, Format, HeapType, Load, RasterizerDesc, RenderPassDesc,
    TextureDesc,
};

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

const WGSL: &str = r#"
@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[id], 0.0, 1.0);
}

@fragment
fn ps_pos() -> @location(0) vec4<f32> {
    return vec4<f32>(0.75, 0.0, 0.0, 0.0);
}

@fragment
fn ps_neg() -> @location(0) vec4<f32> {
    return vec4<f32>(-0.5, 0.0, 0.0, 0.0);
}
"#;

fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let mantissa = (bits & 1023) as f32;
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        31 => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

#[test]
fn float_targets_blend_additively() {
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().rasterizer {
            continue;
        }
        if backend == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        for (name, format, bytes) in [("R16_FLOAT", Format::R16_FLOAT, 2u32), ("R32_FLOAT", Format::R32_FLOAT, 4u32)] {
            let caps = device.format_caps(format);
            if !(caps.render && caps.blend) {
                println!("float_blend: {backend:?} {name}: not blendable (render {} blend {})", caps.render, caps.blend);
                continue;
            }
            let target = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let add = BlendComponent { src: BlendFactor::One, dst: BlendFactor::One, op: BlendOp::Add };
            let blend = [BlendState { color: add, alpha: add, ..Default::default() }];
            let vs = shaders::wgsl(WGSL, "vs");
            let desc = RasterizerDesc { rtv_formats: &[format], blend: &blend, cull: CullMode::None, ..Default::default() };
            let pos = device.create_rasterizer(&vs, &shaders::wgsl(WGSL, "ps_pos"), desc).unwrap_or_else(|e| panic!("{backend:?} {name}: {e}"));
            let neg = device.create_rasterizer(&vs, &shaders::wgsl(WGSL, "ps_neg"), desc).unwrap_or_else(|e| panic!("{backend:?} {name}: {e}"));

            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc {
                color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }],
                depth: None,
            })
            .unwrap();
            for _ in 0..3 {
                list.draw(&pos, 3, 1, 0, 0, &[]).unwrap();
            }
            list.draw(&neg, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();

            let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            target.copy_to(&readback, &CopyRegion::default()).unwrap();
            let data = readback.readback2d(target.row_pitch(), 4, 4, bytes).unwrap();
            let value = if bytes == 2 { half(u16::from_le_bytes([data[0], data[1]])) } else { f32::from_le_bytes([data[0], data[1], data[2], data[3]]) };
            // 3 * 0.75 - 0.5: above 1 (no clamping) and with a negative term (signed accumulation).
            assert!((value - 1.75).abs() < 1e-3, "{backend:?} {name}: accumulated {value}, expected 1.75");
            println!("float_blend: {backend:?} {name}: ok");
        }
    }
}
