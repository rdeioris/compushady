//! Bindless graphics pipelines: shaders pick resources by index from ResourceDescriptorHeap.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

const SLOTS: u32 = 8;

const SHADER: &str = r#"
struct Push { uint index; };
// Push constants follow the CBV slots: b<SLOTS> on D3D12 (Vulkan ignores the register).
[[vk::push_constant]] ConstantBuffer<Push> push : register(b8);
static const uint SLOTS = 8;

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}

float4 ps() : SV_Target
{
    // SRV i lives at SLOTS + i in the heap.
    StructuredBuffer<float4> color = ResourceDescriptorHeap[SLOTS + push.index];
    return color[0];
}
"#;

#[test]
fn bindless_rasterizer() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let colors: Vec<Buffer> = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]
            .iter()
            .map(|c| {
                let bytes: Vec<u8> = c.iter().flat_map(|f| f.to_le_bytes()).collect();
                let staging = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
                staging.upload(&bytes, 0).unwrap();
                let b = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
                staging.copy_to(&b, &CopyRegion::default()).unwrap();
                b
            })
            .collect();
        let created = device.create_rasterizer(
            &shaders::hlsl(SHADER, "vs", "vs_6_6"),
            &shaders::hlsl(SHADER, "ps", "ps_6_6"),
            RasterizerDesc { rtv: &[&target], srv: &[&colors[0]], push_size: 4, bindless: SLOTS, ..Default::default() },
        );
        let r = match created {
            Err(Error::Unsupported(m)) => {
                eprintln!("{:?}: {m}", device.backend());
                continue;
            }
            other => other.unwrap(),
        };
        // the other two slots are bound after creation, out of order
        r.bind_srv(5, &colors[2]).unwrap();
        r.bind_srv(3, &colors[1]).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for (index, expected) in [(0u32, [255, 0, 0, 255]), (3, [0, 255, 0, 255]), (5, [0, 0, 255, 255])] {
            r.draw(3, 1, 0, 0, &index.to_le_bytes()).unwrap();
            target.copy_to(&rb, &CopyRegion::default()).unwrap();
            let pixels = rb.readback2d(target.row_pitch(), 8, 8, 4).unwrap();
            assert_eq!(&pixels[..4], expected, "{:?}: slot {index}", device.backend());
        }
        assert!(r.bind_srv(SLOTS, &colors[0]).is_err());
    }
}
