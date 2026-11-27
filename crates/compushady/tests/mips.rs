//! Mipmapped textures: per-level copies, single-level views, sampling the whole chain.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn read_level(device: &Device, texture: &Texture, mip: u32) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: texture.mip_size(mip), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    texture.copy_to(&rb, &CopyRegion { src_mip: mip, ..Default::default() }).unwrap();
    let w = texture.info().texture.unwrap().mip_extent(mip);
    rb.readback2d(texture.mip_row_pitch(mip), w[0], w[1], 4).unwrap()
}

fn write_level(device: &Device, texture: &Texture, mip: u32, value: [u8; 4]) {
    let [w, h, _] = texture.info().texture.unwrap().mip_extent(mip);
    let up = device.create_buffer(BufferDesc { size: texture.mip_size(mip), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    let data: Vec<u8> = (0..w * h).flat_map(|_| value).collect();
    up.upload2d(&data, texture.mip_row_pitch(mip), w, h, 4).unwrap();
    up.copy_to(texture, &CopyRegion { dst_mip: mip, ..Default::default() }).unwrap();
}

#[test]
fn mip_chain_description() {
    let d = TextureDesc::d2(64, 16, Format::R8G8B8A8_UNORM).with_mips(0);
    assert_eq!(d.mips, 7);
    assert_eq!(d.mip_extent(3), [8, 2, 1]);
    assert_eq!(d.mip_extent(6), [1, 1, 1]);
    assert_eq!(TextureDesc::d3(8, 32, 4, Format::R8G8B8A8_UNORM).with_mips(0).mips, 6);
}

#[test]
fn per_level_copies() {
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM).with_mips(0)).unwrap();
        assert_eq!(t.mips(), 7, "{b:?}");
        for mip in 0..t.mips() {
            write_level(&device, &t, mip, [mip as u8 * 10, 1, 2, 255]);
        }
        for mip in 0..t.mips() {
            let level = read_level(&device, &t, mip);
            assert!(level.chunks(4).all(|p| p == [mip as u8 * 10, 1, 2, 255]), "{b:?}: level {mip}");
        }
        // texture to texture, level 2 of one into level 0 of a smaller one
        let small = device.create_texture(TextureDesc::d2(16, 8, Format::R8G8B8A8_UNORM)).unwrap();
        t.copy_to(&small, &CopyRegion { src_mip: 2, ..Default::default() }).unwrap();
        assert!(read_level(&device, &small, 0).chunks(4).all(|p| p == [20, 1, 2, 255]), "{b:?}: texture to texture");
        // invalid level, views cannot be copied
        assert!(t.copy_to(&small, &CopyRegion { src_mip: 7, ..Default::default() }).is_err());
        let view = t.mip_view(1).unwrap();
        assert!(view.copy_to(&small, &CopyRegion::default()).is_err());
        assert!(t.mip_view(7).is_err());
    }
}

/// Box filter: level `m` from level `m - 1` (views of both levels).
const DOWNSAMPLE: &str = r#"
Texture2D<float4> source : register(t0);
RWTexture2D<float4> target : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    target.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    int2 p = int2(id.xy) * 2;
    float4 sum = source.Load(int3(p, 0)) + source.Load(int3(p + int2(1, 0), 0)) + source.Load(int3(p + int2(0, 1), 0)) + source.Load(int3(p + int2(1, 1), 0));
    target[id.xy] = sum * 0.25;
}
"#;

/// Reads level `push.level` through the full-chain SRV.
const SAMPLE: &str = r#"
struct Push { float level; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
Texture2D<float4> chain : register(t0);
SamplerState point_sampler : register(s0);
RWStructuredBuffer<float4> result : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    result[0] = chain.SampleLevel(point_sampler, float2(0.5, 0.5), push.level);
}
"#;

#[test]
fn generate_and_sample_mips() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        // a checkerboard of 0 and 255 in red: every level below 0 averages to ~128
        let t = device.create_texture(TextureDesc::d2(32, 32, Format::R8G8B8A8_UNORM).with_mips(0)).unwrap();
        let up = device.create_buffer(BufferDesc { size: t.mip_size(0), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let data: Vec<u8> = (0..32 * 32).flat_map(|i| [if (i % 32 + i / 32) % 2 == 0 { 255 } else { 0 }, 0, 0, 255]).collect();
        up.upload2d(&data, t.mip_row_pitch(0), 32, 32, 4).unwrap();
        up.copy_to(&t, &CopyRegion::default()).unwrap();

        let shader = shaders::hlsl(DOWNSAMPLE, "main", "cs_6_0");
        for mip in 1..t.mips() {
            let (src, dst) = (t.mip_view(mip - 1).unwrap(), t.mip_view(mip).unwrap());
            let [w, h, _] = dst.info().texture.unwrap().mip_extent(0);
            device
                .create_compute(&shader, ComputeDesc { srv: &[&src], uav: &[&dst], ..Default::default() })
                .unwrap()
                .dispatch(w.div_ceil(8), h.div_ceil(8), 1, &[])
                .unwrap();
        }
        for mip in 1..t.mips() {
            let level = read_level(&device, &t, mip);
            assert!(level.chunks(4).all(|p| (p[0] as i32 - 128).abs() <= 1 && p[3] == 255), "{b:?}: generated level {mip}: {:?}", &level[..4]);
        }

        // sampling: level 0 at the centre is a checker texel, the last level is the average
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let compute = device
            .create_compute(&shaders::hlsl(SAMPLE, "main", "cs_6_0"), ComputeDesc { srv: &[&t], uav: &[&out], samplers: &[&sampler], push_size: 4, ..Default::default() })
            .unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for (level, expected) in [(0.0f32, None), ((t.mips() - 1) as f32, Some(128.0 / 255.0))] {
            compute.dispatch(1, 1, 1, &level.to_le_bytes()).unwrap();
            out.copy_to(&rb, &CopyRegion::default()).unwrap();
            let r = f32::from_le_bytes(rb.readback(4, 0).unwrap()[..4].try_into().unwrap());
            match expected {
                Some(e) => assert!((r - e).abs() < 0.01, "{b:?}: level {level} red {r}"),
                None => assert!(r < 0.01 || r > 0.99, "{b:?}: level 0 red {r}"),
            }
        }
    }
}

const FILL: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target { return float4(0, 1, 0, 1); }
"#;

#[test]
fn render_into_a_level() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(3)).unwrap();
        for mip in 0..3 {
            write_level(&device, &t, mip, [0, 0, 0, 255]);
        }
        let level1 = t.mip_view(1).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(FILL, "vs", "vs_6_0"), &shaders::hlsl(FILL, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&level1], ..Default::default() })
            .unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        assert!(read_level(&device, &t, 1).chunks(4).all(|p| p == [0, 255, 0, 255]), "{b:?}: level 1 drawn");
        assert!(read_level(&device, &t, 0).chunks(4).all(|p| p == [0, 0, 0, 255]), "{b:?}: level 0 untouched");
        assert!(read_level(&device, &t, 2).chunks(4).all(|p| p == [0, 0, 0, 255]), "{b:?}: level 2 untouched");
    }
}
