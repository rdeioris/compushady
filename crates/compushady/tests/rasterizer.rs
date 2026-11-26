use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

/// A full-screen triangle at depth `z`, colored by push constants.
const SHADER: &str = r#"
struct Push { float4 color; float z; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], push.z, 1);
}

float4 ps() : SV_Target
{
    return push.color;
}
"#;

fn push(color: [f32; 4], z: f32) -> Vec<u8> {
    color.iter().chain([z, 0.0, 0.0, 0.0].iter()).flat_map(|f| f.to_le_bytes()).collect()
}

fn pixel(device: &Device, target: &Texture, x: u32, y: u32) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    let w = target.info().width();
    let all = rb.readback2d(target.row_pitch(), w, target.info().height(), 4).unwrap();
    all[((y * w + x) * 4) as usize..][..4].to_vec()
}

#[test]
fn depth_test_and_push_constants() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let color = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let depth = device.create_texture(TextureDesc::d2(16, 16, Format::D32_FLOAT)).unwrap();
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&color], dsv: Some(&depth), push_size: 32, ..Default::default() }) {
            Err(Error::Unsupported(_)) => continue,
            other => other.unwrap(),
        };
        let backend = device.backend();
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw(3, 1, 0, 0, &push([1.0, 0.0, 0.0, 1.0], 0.5)).unwrap();
        assert_eq!(pixel(&device, &color, 8, 8), [255, 0, 0, 255], "{backend:?}: first draw");
        // Behind: rejected by the depth test.
        r.draw(3, 1, 0, 0, &push([0.0, 1.0, 0.0, 1.0], 0.7)).unwrap();
        assert_eq!(pixel(&device, &color, 8, 8), [255, 0, 0, 255], "{backend:?}: depth test");
        // In front: drawn.
        r.draw(3, 1, 0, 0, &push([0.0, 0.0, 1.0, 1.0], 0.3)).unwrap();
        assert_eq!(pixel(&device, &color, 8, 8), [0, 0, 255, 255], "{backend:?}: nearer draw");
        // Clearing resets depth to 1.
        r.clear([0.0, 0.0, 0.0, 0.0]).unwrap();
        r.draw(3, 1, 0, 0, &push([0.0, 1.0, 0.0, 1.0], 0.9)).unwrap();
        assert_eq!(pixel(&device, &color, 8, 8), [0, 255, 0, 255], "{backend:?}: after clear");
    }
}

#[test]
fn rasterizer_validation() {
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let a = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let b = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let blob = ShaderBlob { code: vec![], binary_type: device.shader_binary_type(), entry_point: None, workgroup_size: [1; 3] };
        let empty = device.create_rasterizer(&blob, &blob, RasterizerDesc::default());
        assert!(matches!(empty, Err(Error::Value(_))));
        let mismatch = device.create_rasterizer(&blob, &blob, RasterizerDesc { rtv: &[&a, &b], ..Default::default() });
        assert!(matches!(mismatch, Err(Error::Value(_))));
        let not_depth = device.create_rasterizer(&blob, &blob, RasterizerDesc { rtv: &[&a], dsv: Some(&a), ..Default::default() });
        assert!(matches!(not_depth, Err(Error::Value(_))));
    }
}
