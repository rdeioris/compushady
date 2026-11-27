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

const MIXED: &str = r#"
struct Push { uint value; };
// Push constants follow the CBV slots: b<SLOTS> on D3D12 (Vulkan ignores the register).
[[vk::push_constant]] ConstantBuffer<Push> push : register(b4);
static const uint SLOTS = 4;

[numthreads(1, 1, 1)]
void main()
{
    // Buffers and textures of every class from the same heap: SRV i = SLOTS + i, UAV i = 2 * SLOTS + i.
    Texture2D<float> texture = ResourceDescriptorHeap[SLOTS + 0];
    StructuredBuffer<float> buffer = ResourceDescriptorHeap[SLOTS + 1];
    RWStructuredBuffer<float> output = ResourceDescriptorHeap[2 * SLOTS + 0];
    RWTexture2D<float> target = ResourceDescriptorHeap[2 * SLOTS + 3];
    output[0] = texture[uint2(0, 0)] + buffer[0];
    output[1] = push.value;
    target[uint2(0, 0)] = 7.0;
}
"#;

#[test]
fn bindless_compute_mixed() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().bindless {
            eprintln!("{:?}: no bindless pipelines", device.backend());
            continue;
        }
        let upload = |bytes: &[u8], dst: &Resource| {
            let staging = device.create_buffer(BufferDesc { size: dst.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
            staging.upload(bytes, 0).unwrap();
            staging.copy_to(dst, &CopyRegion::default()).unwrap();
        };
        let texture = device.create_texture(TextureDesc::d2(1, 1, Format::R32_FLOAT)).unwrap();
        upload(&40.0f32.to_le_bytes(), &texture);
        let buffer = device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() }).unwrap();
        upload(&2.0f32.to_le_bytes(), &buffer);
        let output = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
        let target = device.create_texture(TextureDesc::d2(1, 1, Format::R32_FLOAT)).unwrap();
        let created = device.create_compute(
            &shaders::hlsl(MIXED, "main", "cs_6_6"),
            ComputeDesc { srv: &[&texture, &buffer], uav: &[&output], push_size: 4, bindless: 4, ..Default::default() },
        );
        let compute = match created {
            Err(Error::Unsupported(m)) => {
                eprintln!("{:?}: {m}", device.backend());
                continue;
            }
            other => other.unwrap(),
        };
        // bound after creation
        compute.bind_uav(3, &target).unwrap();
        compute.dispatch(1, 1, 1, &5u32.to_le_bytes()).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        output.copy_to(&rb, &CopyRegion::default()).unwrap();
        let values: Vec<f32> = rb.readback(8, 0).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(values, [42.0, 5.0], "{:?}", device.backend());
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(f32::from_le_bytes(rb.readback(4, 0).unwrap().try_into().unwrap()), 7.0, "{:?}", device.backend());
        assert!(compute.bind_uav(4, &target).is_err());
    }
}
