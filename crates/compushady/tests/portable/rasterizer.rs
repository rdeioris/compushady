use compushady::*;

use crate::common::{f32_bytes, read_texture, texel};

/// A triangle pointing up, colored by a uniform buffer seen by the fragment stage.
const TRIANGLE: &str = r#"
struct Params { color: vec4<f32> }
@group(0) @binding(0) var<uniform> params: Params;

@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(0.0, 0.6), vec2<f32>(0.6, -0.6), vec2<f32>(-0.6, -0.6));
    return vec4<f32>(p[id], 0.0, 1.0);
}

@fragment
fn ps() -> @location(0) vec4<f32> {
    return params.color;
}
"#;

portable_test!(
    async fn clear_and_draw_a_triangle(device) {
        if !device.capabilities().rasterizer {
            return;
        }
        let target = device.create_texture(TextureDesc::d2(64, 64, Format::R8G8B8A8_UNORM)).unwrap();
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&f32_bytes(&[0.0, 1.0, 0.0, 1.0]), 0).unwrap();
        let r = device
            .create_rasterizer(&shaders::wgsl(TRIANGLE, "vs"), &shaders::wgsl(TRIANGLE, "ps"), RasterizerDesc { rtv: &[&target], cbv: &[&params], ..Default::default() })
            .unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        let rows = read_texture(&device, &target).await;
        let (green, black) = ([0, 255, 0, 255], [0, 0, 0, 255]);
        assert_eq!(texel(&rows, 64, 32, 32), green, "{:?}: centre", device.backend());
        assert_eq!(texel(&rows, 64, 20, 45), green, "{:?}: base", device.backend());
        assert_eq!(texel(&rows, 64, 20, 19), black, "{:?}: apex side", device.backend());
        assert_eq!(texel(&rows, 64, 0, 0), black, "{:?}: corner", device.backend());
    }
);
