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

/// Formats and blend state are validated before any shader is looked at.
#[test]
fn raster_state_validation() {
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let blob = ShaderBlob { code: vec![], binary_type: device.shader_binary_type(), entry_point: None, workgroup_size: [1; 3] };
        let mismatch = device.create_rasterizer(&blob, &blob, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], blend: &[BlendState::default(); 2], ..Default::default() });
        assert!(matches!(mismatch, Err(Error::Value(_))), "{:?}", device.backend());
        let depth_as_colour = device.create_rasterizer(&blob, &blob, RasterizerDesc { rtv_formats: &[Format::D32_FLOAT], ..Default::default() });
        assert!(matches!(depth_as_colour, Err(Error::Value(_))), "{:?}", device.backend());
    }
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

/// Two render targets, a triangle wound by `ccw` (push constant) and a small triangle drawn
/// solid or as edges.
const TARGETS_SHADER: &str = r#"
struct Push { uint ccw; uint small; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

struct Out { float4 a : SV_Target0; float4 b : SV_Target1; };

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 cw[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    float2 small[3] = { float2(-0.5, -0.5), float2(-0.5, 0.5), float2(0.5, -0.5) };
    uint i = push.ccw ? (3 - id) % 3 : id;
    return float4(push.small ? small[i] : cw[i], 0, 1);
}

Out ps()
{
    Out o;
    o.a = float4(1, 0, 0, 1);
    o.b = float4(0, 0, 1, 1);
    return o;
}
"#;

fn pushes(ccw: bool, small: bool) -> Vec<u8> {
    [ccw as u32, small as u32].iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn targets_winding_and_wireframe() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let backend = device.backend();
        let a = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let b = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let vs = shaders::hlsl(TARGETS_SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(TARGETS_SHADER, "ps", "ps_6_0");
        let (red, blue, black) = ([255, 0, 0, 255], [0, 0, 255, 255], [0, 0, 0, 0]);
        for ccw in [false, true] {
            let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&a, &b], push_size: 8, ccw, ..Default::default() }).unwrap();
            for wound_ccw in [false, true] {
                r.clear([0.0; 4]).unwrap();
                r.draw(3, 1, 0, 0, &pushes(wound_ccw, false)).unwrap();
                let front = wound_ccw == ccw;
                let what = format!("{backend:?}: ccw={ccw} triangle ccw={wound_ccw}");
                assert_eq!(pixel(&device, &a, 8, 8), if front { red } else { black }, "{what} (target 0)");
                assert_eq!(pixel(&device, &b, 8, 8), if front { blue } else { black }, "{what} (target 1)");
            }
        }
        let wire = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&a, &b], push_size: 8, wireframe: true, ..Default::default() }) {
            Err(Error::Unsupported(_)) => continue,
            other => other.unwrap(),
        };
        wire.clear([0.0; 4]).unwrap();
        wire.draw(3, 1, 0, 0, &pushes(false, true)).unwrap();
        // Inside the triangle, more than 2 pixels away from its edges: empty.
        assert_eq!(pixel(&device, &a, 6, 9), black, "{backend:?}: wireframe interior");
        // The vertical edge (x = -0.5, pixel column 4) is drawn.
        assert!([3, 4].iter().any(|&x| pixel(&device, &a, x, 8) == red), "{backend:?}: wireframe edge");
    }
}

/// WGSL vertex and fragment entry points: the same orientation (y-up) and culling as HLSL, and a
/// uniform buffer seen by the fragment stage.
const WGSL_TRIANGLE: &str = r#"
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

#[test]
fn wgsl_rasterizer() {
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let backend = device.backend();
        if backend == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(64, 64, Format::R8G8B8A8_UNORM)).unwrap();
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&[0.0f32, 1.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>(), 0).unwrap();
        let vs = shaders::wgsl(WGSL_TRIANGLE, "vs");
        let ps = shaders::wgsl(WGSL_TRIANGLE, "ps");
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], cbv: &[&params], ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        let (green, black) = ([0, 255, 0, 255], [0, 0, 0, 255]);
        assert_eq!(pixel(&device, &target, 32, 32), green, "{backend:?}: centre");
        // Pointing up: wide near the bottom, narrow near the apex.
        assert_eq!(pixel(&device, &target, 20, 45), green, "{backend:?}: base");
        assert_eq!(pixel(&device, &target, 20, 19), black, "{backend:?}: apex side");
    }
}
