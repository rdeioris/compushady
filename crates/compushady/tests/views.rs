//! Texture views (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §4, §8.5, §8.6, §8.9).
#![allow(dead_code)] // the helpers serve tests that later tasks append
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

macro_rules! supported {
    ($device:expr, $e:expr) => {
        match $e {
            Ok(v) => v,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {:?}: {m}", $device.backend());
                clean(&$device);
                continue;
            }
            Err(e) => panic!("{:?}: {e}", $device.backend()),
        }
    };
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Fill mip `mip` of slice `slice` with `v` (RGBA8).
fn fill(device: &Device, t: &Texture, mip: u32, slice: u32, v: [u8; 4]) {
    let [w, h, _] = t.info().texture.unwrap().mip_extent(mip);
    let up = device.create_buffer(BufferDesc { size: t.mip_size(mip), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    let data: Vec<u8> = (0..w * h).flat_map(|_| v).collect();
    up.upload2d(&data, t.mip_row_pitch(mip), w, h, 4).unwrap();
    up.copy_to(t, &CopyRegion { dst_mip: mip, dst_slice: slice, ..Default::default() }).unwrap();
}

/// Texel (0, 0) of mip `mip`, slice `slice` (RGBA8).
fn texel(device: &Device, t: &Texture, mip: u32, slice: u32) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: t.mip_size(mip), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_mip: mip, src_slice: slice, ..Default::default() }).unwrap();
    rb.readback(4, 0).unwrap().try_into().unwrap()
}

fn floats(device: &Device, b: &Buffer, n: usize) -> Vec<f32> {
    let rb = device.create_buffer(BufferDesc { size: b.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

const RGBA: Format = Format::R8G8B8A8_UNORM;

#[test]
fn view_errors() {
    for device in devices() {
        let t = device.create_texture(TextureDesc::d2(8, 8, RGBA).with_mips(2).with_slices(4)).unwrap();
        assert!(value(t.view(&ViewDesc::new().with_format(Format::R32_FLOAT))), "outside the family");
        assert!(value(t.view(&ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB))), "without mutable_format");
        assert!(value(t.view(&ViewDesc::new().with_mips(1..3))), "past the last mip");
        assert!(value(t.view(&ViewDesc::new().with_plane(Plane::Stencil))), "no such plane");
        let v = supported!(device, t.mip_view(1));
        assert!(value(v.view(&ViewDesc::new())), "a view of a view");
        assert!(value(v.copy_to(&t, &CopyRegion::default())), "views cannot be copied");
        clean(&device);
    }
}

/// `out[0] = t.SampleLevel(s, (0.5, 0.5), push.lod)`.
const SAMPLE_LEVEL: &str = r#"
struct Push { float lod; float3 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, float2(0.5, 0.5), push.lod);
}
"#;

#[test]
fn mip_range_view() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(8, 8, RGBA).with_mips(4)).unwrap();
        for mip in 0..4 {
            fill(&device, &t, mip, 0, [40 * mip as u8, 0, 0, 255]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_mips(1..3)));
        assert_eq!((v.info().width(), v.mips()), (4, 2), "{b:?}");
        let s = device.create_sampler(SamplerDesc::default()).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(SAMPLE_LEVEL, "main", "cs_6_0"), ComputeDesc { srv: &[&v], uav: &[&out], samplers: &[&s], push_size: 16, ..Default::default() }).unwrap();
        for (lod, expected) in [(0.0f32, 40u8), (1.0, 80)] {
            c.dispatch(1, 1, 1, &[lod.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat()).unwrap();
            let r = (floats(&device, &out, 1)[0] * 255.0).round() as u8;
            assert_eq!(r, expected, "{b:?}: view LOD {lod}");
        }
        clean(&device);
    }
}

/// `out[0] = t.Load(int4(0, 0, 0, 0))` from a one-slice array view.
const ARRAY_LOAD: &str = r#"
Texture2DArray<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int4(0, 0, 0, 0));
}
"#;

#[test]
fn single_slice_array_view() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        for slice in 0..4 {
            fill(&device, &t, 0, slice, [10 * slice as u8 + 5, 0, 0, 255]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_slices(2..3).with_array(true)));
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(ARRAY_LOAD, "main", "cs_6_0"), ComputeDesc { srv: &[&v], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!((floats(&device, &out, 1)[0] * 255.0).round() as u8, 25, "{b:?}");
        clean(&device);
    }
}

/// A storage view of one slice: the compute shader writes slice 1 only.
const WRITE_SLICE: &str = r#"
RWTexture2D<float4> t : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    t[uint2(0, 0)] = float4(1, 0, 0, 1);
}
"#;

#[test]
fn storage_view_of_one_slice() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(3)).unwrap();
        for slice in 0..3 {
            fill(&device, &t, 0, slice, [0, 0, 0, 255]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_slices(1..2)));
        device.create_compute(&shaders::hlsl(WRITE_SLICE, "main", "cs_6_0"), ComputeDesc { uav: &[&v], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(texel(&device, &t, 0, 0), [0, 0, 0, 255], "{b:?}");
        assert_eq!(texel(&device, &t, 0, 1), [255, 0, 0, 255], "{b:?}");
        assert_eq!(texel(&device, &t, 0, 2), [0, 0, 0, 255], "{b:?}");
        // a storage view shows one mip
        let m = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(2)).unwrap();
        let two = supported!(device, m.view(&ViewDesc::new()));
        assert!(value(device.create_compute(&shaders::hlsl(WRITE_SLICE, "main", "cs_6_0"), ComputeDesc { uav: &[&two], ..Default::default() })), "{b:?}");
        clean(&device);
    }
}
