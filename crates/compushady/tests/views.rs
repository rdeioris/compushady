//! Texture views (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §4, §8.5, §8.6, §8.9).
#![allow(dead_code)] // the helpers serve tests that later tasks append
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
    // Reports of older validation layers known to be false (debug_common::old_layer_false).
    let known_false = |m: &str| debug_common::old_layer_false(m);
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

fn command_list_devices() -> Vec<Device> {
    devices().into_iter().filter(|d| d.capabilities().rasterizer && d.create_command_list().is_ok()).collect()
}

fn clear_slice(list: &mut CommandList, view: &Texture, color: [f32; 4]) {
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view, load: Load::Clear(color), store: true, resolve: None }], depth: None }).unwrap();
    list.end_render().unwrap();
}

#[test]
fn render_into_one_slice() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        let slices: Vec<Texture> = match (0..4).map(|s| t.view(&ViewDesc::new().with_slices(s..s + 1))).collect::<Result<_>>() {
            Ok(v) => v,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {b:?}: {m}");
                clean(&device);
                continue;
            }
            Err(e) => panic!("{b:?}: {e}"),
        };
        let mut list = device.create_command_list().unwrap();
        for s in &slices {
            clear_slice(&mut list, s, [0.0, 0.0, 1.0, 1.0]);
        }
        clear_slice(&mut list, &slices[2], [1.0, 0.0, 0.0, 1.0]);
        device.submit(list).unwrap().wait().unwrap();
        for (s, expected) in [(0, [0, 0, 255, 255]), (1, [0, 0, 255, 255]), (2, [255, 0, 0, 255]), (3, [0, 0, 255, 255])] {
            assert_eq!(texel(&device, &t, 0, s), expected, "{b:?}: slice {s}");
        }
        // targets: one mip and one slice
        let m = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(2)).unwrap();
        let both = supported!(device, m.view(&ViewDesc::new()));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &both, load: Load::DontCare, store: true, resolve: None }], depth: None })), "{b:?}");
        // A whole array is a multiview pass, one view per slice (tests/multiview.rs).
        let whole = device.create_command_list().unwrap().begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::DontCare, store: true, resolve: None }], depth: None });
        assert!(if device.capabilities().max_views >= 4 { whole.is_ok() } else { matches!(whole, Err(Error::Unsupported(_))) }, "{b:?}: a whole array");
        clean(&device);
    }
}

#[test]
fn passes_on_different_slices_need_no_barrier() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        let (s1, s2) = (supported!(device, t.view(&ViewDesc::new().with_slices(1..2))), supported!(device, t.view(&ViewDesc::new().with_slices(2..3))));
        let mut list = device.create_command_list().unwrap();
        clear_slice(&mut list, &s1, [1.0; 4]);
        clear_slice(&mut list, &s2, [1.0; 4]);
        assert_eq!(list.barrier_count(), 0, "{b:?}: slices 1 and 2 are independent");
        // the control: the same slice twice is a write after write. Vulkan emits a memory
        // barrier for it; D3D12 needs none (RENDER_TARGET to RENDER_TARGET), so it is not checked.
        clear_slice(&mut list, &s1, [0.5; 4]);
        if b == BackendKind::Vulkan {
            assert!(list.barrier_count() >= 1, "{b:?}: slice 1 written twice");
        }
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// Ruling R1 (spec §7): a copy into mip 1 records no barrier against a pass writing mip 0.
#[test]
fn a_copy_into_one_mip_needs_no_barrier_against_a_pass_on_another() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(2)).unwrap();
        let m0 = supported!(device, t.mip_view(0));
        let up = device.create_buffer(BufferDesc { size: t.mip_size(1), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload2d(&[200u8; 2 * 2 * 4], t.mip_row_pitch(1), 2, 2, 4).unwrap();
        let mut list = device.create_command_list().unwrap();
        clear_slice(&mut list, &m0, [1.0, 0.0, 0.0, 1.0]);
        let before = list.barrier_count();
        list.copy(&up, &t, &CopyRegion { dst_mip: 1, ..Default::default() }).unwrap();
        assert_eq!(list.barrier_count(), before, "{b:?}: mip 1 is not the pass's mip 0");
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(texel(&device, &t, 0, 0), [255, 0, 0, 255], "{b:?}: mip 0");
        assert_eq!(texel(&device, &t, 1, 0), [200; 4], "{b:?}: mip 1");
        clean(&device);
    }
}

/// `out[0]` = depth, `out[1]` = stencil at texel (1, 1).
const DEPTH_STENCIL: &str = r#"
Texture2D<float> depth : register(t0);
Texture2D<uint> stencil : register(t1);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.Load(int3(1, 1, 0));
    out_[1] = (float)stencil.Load(int3(1, 1, 0));
}
"#;

#[test]
fn depth_stencil() {
    if !shaders::dxc::available() {
        return;
    }
    for device in command_list_devices() {
        let b = device.backend();
        for format in [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT] {
            let caps = device.format_caps(format);
            if !(caps.depth && caps.sampled) {
                println!("skipped: {b:?}: {format:?} ({caps:?})");
                continue; // the device's clean() runs after the format loop
            }
            let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Clear(0.5), store: true, stencil: Load::Clear(7), resolve: None }) }).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            let (d, s) = (t.view(&ViewDesc::new().with_plane(Plane::Depth)).unwrap(), t.view(&ViewDesc::new().with_plane(Plane::Stencil)).unwrap());
            let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
            let shader = shaders::hlsl(DEPTH_STENCIL, "main", "cs_6_0");
            device.create_compute(&shader, ComputeDesc { srv: &[&d, &s], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
            let r = floats(&device, &out, 2);
            assert!((r[0] - 0.5).abs() < 1e-6, "{b:?} {format:?}: depth {}", r[0]);
            assert_eq!(r[1], 7.0, "{b:?} {format:?}: stencil");
            // the whole texture cannot be sampled
            assert!(value(device.create_compute(&shader, ComputeDesc { srv: &[&t, &s], uav: &[&out], ..Default::default() })), "{b:?}");
            // per-plane copies: 4 and 1 bytes per texel
            assert_eq!((t.plane_layout(0, Plane::Depth).unwrap().block_size, t.plane_layout(0, Plane::Stencil).unwrap().block_size), (4, 1));
            let rb = device.create_buffer(BufferDesc { size: t.plane_layout(0, Plane::Stencil).unwrap().size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            t.copy_to(&rb, &CopyRegion { src_plane: Plane::Stencil, ..Default::default() }).unwrap();
            assert!(rb.readback(0, 0).unwrap().chunks(t.plane_layout(0, Plane::Stencil).unwrap().row_pitch as usize).all(|row| row[..4] == [7; 4]), "{b:?} {format:?}");
            let l = t.plane_layout(0, Plane::Depth).unwrap();
            let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            t.copy_to(&rb, &CopyRegion { src_plane: Plane::Depth, ..Default::default() }).unwrap();
            let word = u32::from_le_bytes(rb.readback(4, 0).unwrap().try_into().unwrap());
            if format == Format::D24_UNORM_S8_UINT {
                // 0.5 · (2^24 − 1) rounds to 8388608; vendors may round either way
                assert!(((word & 0xFF_FFFF) as i64 - 8388608).abs() <= 1, "{b:?}: D24 depth 0.5 gave {}", word & 0xFF_FFFF);
            } else {
                assert_eq!(f32::from_bits(word), 0.5, "{b:?}: D32 depth");
            }
            // a stencil load on a depth-only target is an error
            let d32 = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
            let mut list = device.create_command_list().unwrap();
            assert!(value(list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &d32, load: Load::Clear(1.0), store: true, stencil: Load::Clear(1), resolve: None }) })), "{b:?}");
        }
        clean(&device);
    }
}

const WRITE_FLOAT: &str = r#"
RWTexture2D<float> t : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    t[uint2(0, 0)] = 1;
}
"#;

#[test]
fn storage_views_of_depth_planes_are_refused() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let shader = shaders::hlsl(WRITE_FLOAT, "main", "cs_6_0");
        let mut tried = 0;
        for format in [Format::D16_UNORM, Format::D32_FLOAT, Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT] {
            let caps = device.format_caps(format);
            if !(caps.depth && caps.sampled) {
                continue;
            }
            let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let planes: &[Plane] = if format.has_stencil() { &[Plane::Depth, Plane::Stencil] } else { &[Plane::Depth] };
            for &plane in planes {
                // the view shows R32_FLOAT or R8_UINT, which may be storage formats: the texture's format decides
                let v = t.view(&ViewDesc::new().with_plane(plane)).unwrap();
                let r = device.create_compute(&shader, ComputeDesc { uav: &[&v], ..Default::default() });
                assert!(matches!(r, Err(Error::Unsupported(_))), "{b:?} {format:?} {plane:?}: {:?}", r.err());
                tried += 1;
            }
        }
        if tried == 0 {
            println!("skipped: {b:?}: no depth-stencil format");
        }
        clean(&device);
    }
}

#[test]
fn srgb_view_of_a_unorm_texture() {
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mutable_format(true)).unwrap();
        let srgb = supported!(device, t.view(&ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB)));
        if !device.format_caps(Format::R8G8B8A8_UNORM_SRGB).render {
            println!("skipped: {b:?}: sRGB targets");
            clean(&device);
            continue;
        }
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &srgb, load: Load::Clear([0.5, 0.5, 0.5, 1.0]), store: true, resolve: None }], depth: None }).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // linear 0.5 is sRGB 188 (0.7354 · 255)
        let p = texel(&device, &t, 0, 0);
        assert!(p[..3].iter().all(|c| (*c as i32 - 188).abs() <= 1) && p[3] == 255, "{b:?}: {p:?}");
        clean(&device);
    }
}

/// A `mutable_format` sRGB texture: its image takes the usage of the whole family (storage from
/// the UNORM member), its own views only what sRGB allows (Vulkan
/// VUID-VkImageViewCreateInfo-usage-02275 under validation).
#[test]
fn mutable_srgb_texture() {
    for device in devices() {
        let b = device.backend();
        let format = Format::R8G8B8A8_UNORM_SRGB;
        let caps = device.format_caps(format);
        if !(caps.sampled && caps.copy) {
            println!("skipped: {b:?}: {} ({caps:?})", format.name().unwrap());
            clean(&device);
            continue;
        }
        // two mips: the default view and the mip 0 view
        let t = supported!(device, device.create_texture(TextureDesc::d2(4, 4, format).with_mips(2).with_mutable_format(true)));
        fill(&device, &t, 1, 0, [10, 20, 30, 40]);
        fill(&device, &t, 0, 0, [1, 2, 3, 4]);
        assert_eq!(texel(&device, &t, 0, 0), [1, 2, 3, 4], "{b:?}");
        assert_eq!(texel(&device, &t, 1, 0), [10, 20, 30, 40], "{b:?}");
        clean(&device);
    }
}

/// A full-screen triangle; `ps` writes float targets, `ps_uint` integer ones. Only the baked
/// targets matter: the tests clear, they never draw.
const FLAT: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target { return float4(0, 0, 0, 1); }
uint4 ps_uint() : SV_Target { return uint4(0, 0, 0, 1); }
"#;

fn baked(device: &Device, target: &Texture, ps: &str) -> Result<Rasterizer> {
    device.create_rasterizer(&shaders::hlsl(FLAT, "vs", "vs_6_0"), &shaders::hlsl(FLAT, ps, "ps_6_0"), RasterizerDesc { rtv: &[target], ..Default::default() })
}

/// A baked clear through a view in another format of a mutable texture clears in the view's
/// format: UINT values land as integers, sRGB is encoded.
#[test]
fn baked_clear_in_the_view_format() {
    if !shaders::dxc::available() {
        return;
    }
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mutable_format(true)).unwrap();
        let uint = supported!(device, t.view(&ViewDesc::new().with_format(Format::R8G8B8A8_UINT)));
        let srgb = supported!(device, t.view(&ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB)));
        if !(device.format_caps(Format::R8G8B8A8_UINT).render && device.format_caps(Format::R8G8B8A8_UNORM_SRGB).render) {
            println!("skipped: {b:?}: UINT or sRGB targets");
            clean(&device);
            continue;
        }
        // one-shot, through the UINT view
        supported!(device, baked(&device, &uint, "ps_uint")).clear([5.0, 6.0, 7.0, 8.0]).unwrap();
        assert_eq!(texel(&device, &t, 0, 0), [5, 6, 7, 8], "{b:?}: UINT view");
        // recorded, through the sRGB view: linear 0.5 is sRGB 188 (0.7354 · 255)
        let r = supported!(device, baked(&device, &srgb, "ps"));
        let mut list = device.create_command_list().unwrap();
        list.clear(&r, [0.5, 0.5, 0.5, 1.0]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let p = texel(&device, &t, 0, 0);
        assert!(p[..3].iter().all(|c| (*c as i32 - 188).abs() <= 1) && p[3] == 255, "{b:?}: sRGB view {p:?}");
        clean(&device);
    }
}

/// `CommandList::clear` of a one-slice target view of an array texture clears that slice only.
#[test]
fn baked_clear_of_one_slice() {
    if !shaders::dxc::available() {
        return;
    }
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(3)).unwrap();
        for slice in 0..3 {
            fill(&device, &t, 0, slice, [10 * slice as u8 + 1, 2, 3, 4]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_slices(1..2)));
        let r = supported!(device, baked(&device, &v, "ps"));
        let mut list = device.create_command_list().unwrap();
        list.clear(&r, [1.0, 0.0, 0.0, 1.0]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(texel(&device, &t, 0, 0), [1, 2, 3, 4], "{b:?}: slice 0");
        assert_eq!(texel(&device, &t, 0, 1), [255, 0, 0, 255], "{b:?}: slice 1");
        assert_eq!(texel(&device, &t, 0, 2), [21, 2, 3, 4], "{b:?}: slice 2");
        clean(&device);
    }
}

/// A mip view of a whole array texture is a baked target: the one-shot indexed draw lands in its
/// first slice, as on the texture itself.
#[test]
fn baked_mip_view_of_an_array() {
    if !shaders::dxc::available() {
        return;
    }
    for device in command_list_devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(8, 8, RGBA).with_mips(2).with_slices(2)).unwrap();
        for slice in 0..2 {
            fill(&device, &t, 0, slice, [1, 2, 3, 4]);
            fill(&device, &t, 1, slice, [5, 6, 7, 8]);
        }
        let v = supported!(device, t.view(&ViewDesc::new().with_mips(1..2)));
        let r = supported!(device, baked(&device, &v, "ps"));
        let bytes: Vec<u8> = [0u32, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
        let up = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&bytes, 0).unwrap();
        let ib = device.create_buffer(BufferDesc { size: 12, ..Default::default() }).unwrap();
        up.copy_to(&ib, &CopyRegion::default()).unwrap();
        r.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &[]).unwrap();
        assert_eq!(texel(&device, &t, 1, 0), [0, 0, 0, 255], "{b:?}: mip 1, slice 0");
        assert_eq!(texel(&device, &t, 1, 1), [5, 6, 7, 8], "{b:?}: mip 1, slice 1");
        assert_eq!(texel(&device, &t, 0, 0), [1, 2, 3, 4], "{b:?}: mip 0, slice 0");
        clean(&device);
    }
}

/// Byte (0, 0) of the stencil plane of `t`, read with a plane copy.
fn stencil_texel(device: &Device, t: &Texture) -> u8 {
    let l = t.plane_layout(0, Plane::Stencil).unwrap();
    let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_plane: Plane::Stencil, ..Default::default() }).unwrap();
    rb.readback(1, 0).unwrap()[0]
}

/// Stencil through passes and baked targets (spec §10.1): a cleared stencil survives a second
/// pass that loads it and a baked draw (which loads and stores it), and a baked clear sets it to 0.
#[test]
fn stencil_load_and_baked_clear() {
    if !shaders::dxc::available() {
        return;
    }
    for device in command_list_devices() {
        let b = device.backend();
        for format in [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT] {
            let caps = device.format_caps(format);
            if !(caps.depth && caps.copy && device.format_caps(RGBA).render) {
                println!("skipped: {b:?}: {format:?} ({caps:?})");
                continue; // the device's clean() runs after the format loop
            }
            let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Clear(0.5), store: true, stencil: Load::Clear(3), resolve: None }) }).unwrap();
            list.end_render().unwrap();
            list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Clear(0.25), store: true, stencil: Load::Load, resolve: None }) }).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            assert_eq!(stencil_texel(&device, &t), 3, "{b:?} {format:?}: stencil Load after Clear(3)");
            // a baked draw on the depth-stencil target keeps the stencil (the stencil test is off)
            let c = device.create_texture(TextureDesc::d2(4, 4, RGBA)).unwrap();
            let r = device.create_rasterizer(&shaders::hlsl(FLAT, "vs", "vs_6_0"), &shaders::hlsl(FLAT, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&c], dsv: Some(&t), ..Default::default() }).unwrap();
            r.draw(3, 1, 0, 0, &[]).unwrap();
            assert_eq!(stencil_texel(&device, &t), 3, "{b:?} {format:?}: stencil after a baked draw");
            // the baked clear clears the stencil plane too
            r.clear([0.0; 4]).unwrap();
            assert_eq!(stencil_texel(&device, &t), 0, "{b:?} {format:?}: stencil after a baked clear");
        }
        clean(&device);
    }
}

/// Validation over the paths of this step: slice-view targets, a depth-stencil pass with a
/// stencil clear, plane views sampled by compute, a per-plane copy, and a mip-range view
/// sampled after a copy into one of its mips. Runs with COMPUSHADY_TEST_DEBUG=1, like
/// render_pass.rs's validation_is_clean, whose filters it shares.
#[test]
fn validation_is_clean() {
    if !shaders::dxc::available() || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
        println!("validation_is_clean skipped (needs COMPUSHADY_TEST_DEBUG=1)");
        return;
    }
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| {
        !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"))
    };
    let known_false = |m: &str| debug_common::old_layer_false(m);
    let reported = |m: &str| (hazard(m) || m.contains("VUID-")) && !known_false(m);
    for device in command_list_devices() {
        let b = device.backend();
        // slice views as targets
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(4)).unwrap();
        let slices = (0..4).map(|s| t.view(&ViewDesc::new().with_slices(s..s + 1))).collect::<Result<Vec<_>>>().unwrap();
        let mut list = device.create_command_list().unwrap();
        for s in &slices {
            clear_slice(&mut list, s, [0.0, 0.0, 1.0, 1.0]);
        }
        clear_slice(&mut list, &slices[2], [1.0, 0.0, 0.0, 1.0]);
        // a depth-stencil pass with a stencil clear
        let ds = [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT].into_iter().find(|f| {
            let c = device.format_caps(*f);
            c.depth && c.sampled
        });
        let ds = ds.map(|f| device.create_texture(TextureDesc::d2(4, 4, f)).unwrap());
        if ds.is_none() {
            println!("skipped: {b:?}: no depth-stencil format");
        }
        if let Some(ds) = &ds {
            list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: ds, load: Load::Clear(0.5), store: true, stencil: Load::Clear(7), resolve: None }) }).unwrap();
            list.end_render().unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(texel(&device, &t, 0, 2), [255, 0, 0, 255], "{b:?}: slice 2");
        // both planes sampled, then a per-plane copy
        if let Some(ds) = &ds {
            let (d, s) = (ds.view(&ViewDesc::new().with_plane(Plane::Depth)).unwrap(), ds.view(&ViewDesc::new().with_plane(Plane::Stencil)).unwrap());
            let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
            device.create_compute(&shaders::hlsl(DEPTH_STENCIL, "main", "cs_6_0"), ComputeDesc { srv: &[&d, &s], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(floats(&device, &out, 2)[1], 7.0, "{b:?}: stencil");
            let l = ds.plane_layout(0, Plane::Stencil).unwrap();
            let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            ds.copy_to(&rb, &CopyRegion { src_plane: Plane::Stencil, ..Default::default() }).unwrap();
        }
        // a mip-range view sampled after a copy into its second mip (SAMPLE_LEVEL takes the LOD as a push constant, as in mip_range_view)
        let m = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_mips(3)).unwrap();
        fill(&device, &m, 1, 0, [255, 255, 0, 255]);
        let v = m.view(&ViewDesc::new().with_mips(1..3)).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let s = device.create_sampler(SamplerDesc::default()).unwrap();
        device.create_compute(&shaders::hlsl(SAMPLE_LEVEL, "main", "cs_6_0"), ComputeDesc { srv: &[&v], uav: &[&out], samplers: &[&s], push_size: 16, ..Default::default() }).unwrap().dispatch(1, 1, 1, &[0u8; 16]).unwrap();
        let _ = floats(&device, &out, 4);
        let messages = device.debug_messages();
        let reports: Vec<&String> = messages.iter().filter(|m| reported(m)).collect();
        println!("{b:?}: {} validation messages, {} reported", messages.len(), reports.len());
        for m in messages.iter().filter(|m| !reported(m)) {
            println!("  not reported: {}", m.chars().take(160).collect::<String>());
        }
        assert!(reports.is_empty(), "{b:?} validation reports:\n{reports:#?}");
    }
}

/// `out[i]` = the cube texel seen along each axis direction (+X, -X, +Y, -Y, +Z, -Z), from a
/// cube view and from cube 1 of a cube array view.
const CUBE_SAMPLE: &str = r#"
TextureCube<float4> cube : register(t0);
TextureCubeArray<float4> cubes : register(t1);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    const float3 dirs[6] = { float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1) };
    for (uint i = 0; i < 6; i++)
    {
        out_[i] = cube.SampleLevel(s, dirs[i], 0);
        out_[6 + i] = cubes.SampleLevel(s, float4(dirs[i], 1), 0);
    }
}
"#;

#[test]
fn cube_views() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, RGBA).with_slices(12)).unwrap();
        for slice in 0..12 {
            fill(&device, &t, 0, slice, [10 * slice as u8 + 5, 0, 0, 255]);
        }
        let cube = supported!(device, t.view(&ViewDesc::new().with_slices(0..6).with_cube(true)));
        let cubes = supported!(device, t.view(&ViewDesc::new().with_cube(true)));
        let s = device.create_sampler(SamplerDesc::default()).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16 * 12, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(CUBE_SAMPLE, "main", "cs_6_0"), ComputeDesc { srv: &[&cube, &cubes], uav: &[&out], samplers: &[&s], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        let got: Vec<u8> = floats(&device, &out, 48).chunks(4).map(|c| (c[0] * 255.0).round() as u8).collect();
        let expected: Vec<u8> = (0..12).map(|s| 10 * s as u8 + 5).collect();
        assert_eq!(got, expected, "{b:?}: faces of cube 0, then of cube 1");
        // Refused: not square, not a multiple of 6 slices, a storage view.
        let wide = device.create_texture(TextureDesc::d2(8, 4, RGBA).with_slices(6)).unwrap();
        assert!(value(wide.view(&ViewDesc::new().with_cube(true))), "{b:?}: non-square cube");
        assert!(value(t.view(&ViewDesc::new().with_slices(0..5).with_cube(true))), "{b:?}: 5 slices");
        let c = device.create_compute(&shaders::hlsl(WRITE_SLICE, "main", "cs_6_0"), ComputeDesc { uav: &[&cube], ..Default::default() });
        assert!(c.is_err(), "{b:?}: cube storage view");
        clean(&device);
    }
}
