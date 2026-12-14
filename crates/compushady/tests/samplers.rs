//! Samplers: mip filter, LOD range, anisotropy, comparison and border colours
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §6, §8.8).
mod debug_common;
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

/// Unwrap, or skip this device (printing why) when the backend does not support it yet.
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

/// A 2x2 RGBA texture with 2 mips: every texel of mip `m` is `values[m]`.
fn two_mips(device: &Device, values: [u8; 2]) -> Texture {
    let t = device.create_texture(TextureDesc::d2(2, 2, Format::R8G8B8A8_UNORM).with_mips(2)).unwrap();
    for (mip, v) in values.iter().enumerate() {
        let [w, h, _] = t.info().texture.unwrap().mip_extent(mip as u32);
        let up = device.create_buffer(BufferDesc { size: t.mip_size(mip as u32), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let data: Vec<u8> = (0..w * h).flat_map(|_| [*v, *v, *v, 255]).collect();
        up.upload2d(&data, t.mip_row_pitch(mip as u32), w, h, 4).unwrap();
        up.copy_to(&t, &CopyRegion { dst_mip: mip as u32, ..Default::default() }).unwrap();
    }
    t
}

/// `out[0] = t.SampleLevel(s, push.uv, push.lod)`.
const SAMPLE_LEVEL: &str = r#"
struct Push { float2 uv; float lod; float pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, push.uv, push.lod);
}
"#;

fn sample_level(device: &Device, t: &Texture, s: &Sampler, uv: [f32; 2], lod: f32) -> [f32; 4] {
    let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
    let c = device.create_compute(&shaders::hlsl(SAMPLE_LEVEL, "main", "cs_6_0"), ComputeDesc { srv: &[t], uav: &[&out], samplers: &[s], push_size: 16, ..Default::default() }).unwrap();
    let push: Vec<u8> = [uv[0], uv[1], lod, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    c.dispatch(1, 1, 1, &push).unwrap();
    floats(device, &out, 4).try_into().unwrap()
}

fn floats(device: &Device, b: &Buffer, n: usize) -> Vec<f32> {
    let rb = device.create_buffer(BufferDesc { size: b.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Reports of older validation layers known to be false (debug_common::old_layer_false).
    let known_false = |m: &str| debug_common::old_layer_false(m);
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

#[test]
fn mip_filter_and_lod_range() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = two_mips(&device, [0, 255]);
        let trilinear = supported!(device, device.create_sampler(SamplerDesc { filter_min: Filter::Linear, filter_mag: Filter::Linear, filter_mip: Filter::Linear, ..Default::default() }));
        let r = sample_level(&device, &t, &trilinear, [0.5, 0.5], 0.5)[0];
        assert!((r - 0.5).abs() < 0.02, "{b:?}: trilinear at LOD 0.5 gave {r}");
        let clamped = supported!(device, device.create_sampler(SamplerDesc { lod_max: 0.0, ..Default::default() }));
        let r = sample_level(&device, &t, &clamped, [0.5, 0.5], 1.0)[0];
        assert_eq!(r, 0.0, "{b:?}: lod_max 0 must keep mip 0");
        // without the clamp, LOD 1 reads mip 1
        let point = device.create_sampler(SamplerDesc::default()).unwrap();
        assert_eq!(sample_level(&device, &t, &point, [0.5, 0.5], 1.0)[0], 1.0, "{b:?}");
        clean(&device);
    }
}

#[test]
fn anisotropy() {
    for device in devices() {
        let linear = SamplerDesc { filter_min: Filter::Linear, filter_mag: Filter::Linear, filter_mip: Filter::Linear, ..Default::default() };
        // the refusals come from the core's validation, before any backend: checked first, so the
        // interim backends (which skip below) check them too
        assert!(matches!(device.create_sampler(SamplerDesc { anisotropy: 4, filter_mip: Filter::Point, ..linear }), Err(Error::Sampler(_))));
        assert!(matches!(device.create_sampler(SamplerDesc { anisotropy: 17, ..linear }), Err(Error::Sampler(_))));
        assert!(matches!(device.create_sampler(SamplerDesc { lod_min: 2.0, lod_max: 1.0, ..Default::default() }), Err(Error::Sampler(_))));
        supported!(device, device.create_sampler(SamplerDesc { anisotropy: 16, ..linear }));
        clean(&device);
    }
}

/// `out[0]`/`out[1]`: the comparison of 0.4 and 0.6 with the depth at the centre.
const COMPARE: &str = r#"
Texture2D<float> depth : register(t0);
SamplerComparisonState s : register(s0);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.4);
    out_[1] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.6);
}
"#;

#[test]
fn comparison() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        if !device.capabilities().rasterizer || device.create_command_list().is_err() {
            println!("skipped: {b:?}: no render passes");
            clean(&device);
            continue;
        }
        let s = supported!(device, device.create_sampler(SamplerDesc { compare: Some(CompareOp::LessEqual), ..Default::default() }));
        // depth 0.5 everywhere, from a pass that only clears
        let d = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &d, load: Load::Clear(0.5), store: true, stencil: Load::DontCare, resolve: None }) }).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
        let c = supported!(device, device.create_compute(&shaders::hlsl(COMPARE, "main", "cs_6_0"), ComputeDesc { srv: &[&d], uav: &[&out], samplers: &[&s], ..Default::default() }));
        c.dispatch(1, 1, 1, &[]).unwrap();
        // Metal shader validation (MTL_SHADER_VALIDATION=1) reads every comparison as 0:
        // SPIRV-Cross declares the HLSL Texture2D<float> as a texture2d and reinterprets it as a
        // depth2d for sample_compare (spvDepthCast), whatever the SPIR-V says, and the
        // validation's handle checks refuse the cast ("MTLResourceUsage flags mismatch or
        // missing for texture"). Without shader validation the results are right.
        if b == BackendKind::Metal && std::env::var("MTL_SHADER_VALIDATION").as_deref() == Ok("1") {
            println!("skipped: Metal comparison results under MTL_SHADER_VALIDATION (spvDepthCast)");
            clean(&device);
            continue;
        }
        // LessEqual passes when the reference is <= the stored depth
        assert_eq!(floats(&device, &out, 2), vec![1.0, 0.0], "{b:?}");
        clean(&device);
    }
}

#[test]
fn border_colour() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = two_mips(&device, [0, 0]);
        let border = SamplerDesc { address_mode_u: AddressMode::Border, address_mode_v: AddressMode::Border, address_mode_w: AddressMode::Border, border: BorderColor::OpaqueWhite, ..Default::default() };
        let s = supported!(device, device.create_sampler(border));
        assert_eq!(sample_level(&device, &t, &s, [1.5, -0.5], 0.0), [1.0; 4], "{b:?}");
        assert_eq!(sample_level(&device, &t, &s, [0.5, 0.5], 0.0), [0.0, 0.0, 0.0, 1.0], "{b:?}");
        clean(&device);
    }
}
