//! Shaders without explicit registers: the holes dropped resources leave in the slots, and
//! (D3D12) stages whose DXIL numbers its registers over what that stage reads only.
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

/// Fails on validation reports since the last call (VUIDs, D3D12 errors); silent without
/// COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| m.contains("VUID-") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION")).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

fn bytes<T: Copy>(data: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(data);
    // SAFETY: plain data (u32 / f32) read as bytes.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, size) }.to_vec()
}

/// A default-heap buffer holding `data`, with `stride`.
fn upload(device: &Device, data: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

/// An upload-heap constant buffer holding `data`.
fn constants(device: &Device, data: &[u8]) -> Buffer {
    let b = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    b.upload(data, 0).unwrap();
    b
}

fn read_u32(device: &Device, buffer: &Buffer, n: usize) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A 1x1 RGBA8 texture of `texel`.
fn texel(device: &Device, texel: [u8; 4]) -> Texture {
    let t = device.create_texture(TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM)).unwrap();
    let up = device.create_buffer(BufferDesc { size: t.mip_size(0), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(&texel, t.mip_row_pitch(0), 1, 1, 4).unwrap();
    up.copy_to(&t, &CopyRegion::default()).unwrap();
    t
}

/// The first of each class is declared, never read and dropped by DXC, leaving a hole at slot
/// 0 (and at t2 between the two SRVs it reads).
const HOLES: &str = r#"
struct Value { uint value; };
ConstantBuffer<Value> unused_constants;
ConstantBuffer<Value> constants;
StructuredBuffer<uint> unused_values;
StructuredBuffer<uint> values;
Texture2D<float4> unused_texture;
Texture2D<float4> texture;
SamplerState unused_sampler;
SamplerState point_sampler;
RWStructuredBuffer<uint> unused_output;
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main()
{
    output[0] = constants.value;
    output[1] = values[0];
    output[2] = (uint)round(texture.SampleLevel(point_sampler, float2(0.5, 0.5), 0).g * 255.0);
}
"#;

#[test]
fn a_dropped_resource_leaves_a_legal_hole() {
    if !shaders::dxc::available() {
        return;
    }
    let shader = shaders::hlsl(HOLES, "main", "cs_6_0");
    let reflection = shader.reflect().unwrap();
    let slot = |n: &str| reflection.get(n).map(|b| (b.class, b.slot));
    // The holes: what DXC dropped is not reflected, what follows keeps its declared slot.
    assert_eq!(slot("unused_values"), None);
    assert_eq!(slot("constants"), Some((BindingClass::Cbv, 1)));
    assert_eq!(slot("values"), Some((BindingClass::Srv, 1)));
    assert_eq!(slot("texture"), Some((BindingClass::Srv, 3)));
    assert_eq!(slot("point_sampler"), Some((BindingClass::Sampler, 1)));
    assert_eq!(slot("output"), Some((BindingClass::Uav, 1)));
    for device in devices() {
        let backend = device.backend();
        let cb = constants(&device, &bytes(&[7u32]));
        let values = upload(&device, &bytes(&[11u32]), 4);
        let texture = texel(&device, [0, 13, 0, 255]);
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let output = upload(&device, &bytes(&[0u32; 3]), 4);
        let compute = device
            .create_compute(
                &shader,
                ComputeDesc {
                    named: &[("output", &output), ("texture", &texture), ("constants", &cb), ("values", &values)],
                    named_samplers: &[("point_sampler", &sampler)],
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &output, 3), [7, 11, 13], "{backend:?}");
        // Rebinding by name still finds the slot after the hole.
        let other = upload(&device, &bytes(&[17u32]), 4);
        compute.bind_named("values", &other).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &output, 3), [7, 17, 13], "{backend:?}");
        // A hole takes nothing, by slot either, on every backend.
        for (what, result) in [("t0", compute.bind_srv(0, &other)), ("t2", compute.bind_srv(2, &other)), ("b0", compute.bind_cbv(0, &cb)), ("u0", compute.bind_uav(0, &output))] {
            match result {
                Err(Error::Value(m)) => assert!(m.contains(&format!("{what} is a hole")), "{backend:?}: {m}"),
                other => panic!("{backend:?}: binding into {what} gave {:?}", other.err()),
            }
        }
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &output, 3), [7, 17, 13], "{backend:?}");
        clean(&device);
    }
}

#[test]
fn a_resource_the_shader_reads_must_still_be_bound() {
    if !shaders::dxc::available() {
        return;
    }
    let shader = shaders::hlsl(HOLES, "main", "cs_6_0");
    for device in devices() {
        let cb = constants(&device, &bytes(&[7u32]));
        let texture = texel(&device, [0, 13, 0, 255]);
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let output = upload(&device, &bytes(&[0u32; 3]), 4);
        // `values` (t1) is read but not given: below `texture` (t3), so refused, by name.
        let err = device.create_compute(
            &shader,
            ComputeDesc { named: &[("output", &output), ("texture", &texture), ("constants", &cb)], named_samplers: &[("point_sampler", &sampler)], ..Default::default() },
        );
        match err {
            Err(Error::Value(m)) => assert!(m.contains("no resource for t1 ('values')") && !m.contains("t0") && !m.contains("t2"), "{m}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("{:?}: expected an error", device.backend()),
        }
    }
    // The public resolve() cannot give holes: it names them.
    let reflection = shader.reflect().unwrap();
    let device = devices().into_iter().next();
    if let Some(device) = device {
        let output = upload(&device, &bytes(&[0u32; 3]), 4);
        match reflection.resolve(&[("output", &output)], &[]) {
            Err(Error::Value(m)) => assert!(m.contains("no resource for u0"), "{m}"),
            other => panic!("expected an error, got {}", other.is_ok()),
        }
    }
}

/// Only `second` (t1) is read: DXIL puts it at t0, SPIR-V at binding t1.
const SECOND_ONLY: &str = r#"
StructuredBuffer<uint> first;
StructuredBuffer<uint> second;
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main() { output[0] = second[0]; }
"#;

/// Only the push constant is read, the CBV before it is not: DXIL puts the push constant at
/// b0, where the CBV bound by slot would be.
const PUSH_ONLY: &str = r#"
struct Value { uint value; };
ConstantBuffer<Value> unread;
[[vk::push_constant]] ConstantBuffer<Value> push;
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main() { output[0] = push.value; }
"#;

/// Metal compute numbers its buffers over the resources the MSL has, while the backend counts
/// every slot bound: a resource bound by slot that the shader does not read shifts the ones
/// after it (named bindings only bind what the shader reads). Not covered here.
fn metal_compute_by_slot(device: &Device) -> bool {
    device.backend() == BackendKind::Metal
}

#[test]
fn a_stage_reading_a_non_prefix_reads_the_right_slot() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices().into_iter().filter(|d| !metal_compute_by_slot(d)) {
        let backend = device.backend();
        let first = upload(&device, &bytes(&[10u32]), 4);
        let second = upload(&device, &bytes(&[20u32]), 4);
        let output = upload(&device, &bytes(&[0u32]), 4);
        let compute = device.create_compute(&shaders::hlsl(SECOND_ONLY, "main", "cs_6_0"), ComputeDesc { srv: &[&first, &second], uav: &[&output], ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &output, 1), [20], "{backend:?}");
        // Rebinding slot 1 changes what the shader reads, slot 0 does not.
        compute.bind_srv(0, &second).unwrap();
        compute.bind_srv(1, &first).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &output, 1), [10], "{backend:?}");
        clean(&device);
    }
}

#[test]
fn a_stage_reading_only_the_push_constant_gets_it() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices().into_iter().filter(|d| !metal_compute_by_slot(d)) {
        let backend = device.backend();
        if !device.capabilities().push_constants {
            continue;
        }
        let cb = constants(&device, &bytes(&[7u32]));
        let output = upload(&device, &bytes(&[0u32]), 4);
        let compute =
            device.create_compute(&shaders::hlsl(PUSH_ONLY, "main", "cs_6_0"), ComputeDesc { cbv: &[&cb], uav: &[&output], push_size: 4, ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &bytes(&[42u32])).unwrap();
        assert_eq!(read_u32(&device, &output, 1), [42], "{backend:?}");
        clean(&device);
    }
}

/// The vertex stage reads the push constant and `scales` only, the pixel stage `tint` and
/// `colors` only (after the dropped `unused`): each stage's DXIL numbers its own from b0/t0.
const RASTER: &str = r#"
struct Push { float4 color; };
struct Tint { float4 value; };
ConstantBuffer<Tint> tint;
StructuredBuffer<float4> unused;
StructuredBuffer<float4> colors;
StructuredBuffer<float4> scales;
[[vk::push_constant]] ConstantBuffer<Push> push;
struct V { float4 position : SV_Position; float4 color : COLOR; };
V vs(uint id : SV_VertexID)
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    V v;
    v.position = float4(p[id] * scales[0].x, 0, 1);
    v.color = push.color;
    return v;
}
float4 ps(V v) : SV_Target { return v.color + tint.value + colors[0]; }
"#;

#[test]
fn stages_reading_different_slots_each_get_theirs() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().rasterizer || !device.capabilities().push_constants {
            continue;
        }
        let floats = |v: &[f32]| upload(&device, &bytes(v), 16);
        let tint = constants(&device, &bytes(&[0.0f32, 1.0, 0.0, 0.0]));
        let colors = floats(&[0.0, 0.0, 1.0, 1.0]);
        // A scale of 0 (what `colors` would give the vertex stage) draws nothing.
        let scales = floats(&[1.0, 1.0, 1.0, 1.0]);
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(
                &shaders::hlsl(RASTER, "vs", "vs_6_0"),
                &shaders::hlsl(RASTER, "ps", "ps_6_0"),
                RasterizerDesc { rtv: &[&target], named: &[("scales", &scales), ("colors", &colors), ("tint", &tint)], push_size: 16, ..Default::default() },
            )
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        r.draw(3, 1, 0, 0, &bytes(&[1.0f32, 0.0, 0.0, 0.0])).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        let pixels = rb.readback2d(target.row_pitch(), 4, 4, 4).unwrap();
        assert_eq!(&pixels[..4], [255, 255, 255, 255], "{backend:?}");
        clean(&device);
    }
}

/// An explicit register among implicit ones: SPIR-V gives `unused` t0 (dropped, its slot
/// stays a hole), `b` t1 and `c` t2; DXIL gives `b` t1 and `c` t0, the first free register.
const MIXED: &str = r#"
StructuredBuffer<uint> unused;
StructuredBuffer<uint> c;
StructuredBuffer<uint> b : register(t1);
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main() { output[0] = b[0] * 100 + c[0]; }
"#;

#[test]
fn explicit_and_implicit_registers_mixed() {
    if !shaders::dxc::available() {
        return;
    }
    let shader = shaders::hlsl(MIXED, "main", "cs_6_0");
    for device in devices() {
        let backend = device.backend();
        let b = upload(&device, &bytes(&[3u32]), 4);
        let c = upload(&device, &bytes(&[4u32]), 4);
        let output = upload(&device, &bytes(&[0u32]), 4);
        let compute = device.create_compute(&shader, ComputeDesc { named: &[("c", &c), ("b", &b), ("output", &output)], ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &output, 1), [304], "{backend:?}");
        clean(&device);
    }
}

/// One stage reads the push constant and a CBV declared after it: DXIL puts the push constant
/// at b0 and the CBV at b1, so the CBV table must start at b1.
const PUSH_FIRST: &str = r#"
struct Value { uint value; };
[[vk::push_constant]] ConstantBuffer<Value> push;
ConstantBuffer<Value> params;
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main() { output[0] = push.value * 100 + params.value; }
"#;

#[test]
fn push_constant_before_a_cbv_in_one_stage() {
    if !shaders::dxc::available() {
        return;
    }
    let explicit = PUSH_FIRST.replace("ConstantBuffer<Value> push;", "ConstantBuffer<Value> push : register(b0);");
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().push_constants {
            continue;
        }
        for source in [PUSH_FIRST, explicit.as_str()] {
            let params = constants(&device, &bytes(&[7u32]));
            let output = upload(&device, &bytes(&[0u32]), 4);
            let compute = device
                .create_compute(&shaders::hlsl(source, "main", "cs_6_0"), ComputeDesc { named: &[("params", &params), ("output", &output)], push_size: 4, ..Default::default() })
                .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
            compute.dispatch(1, 1, 1, &bytes(&[3u32])).unwrap();
            assert_eq!(read_u32(&device, &output, 1), [307], "{backend:?}");
            clean(&device);
        }
    }
}

/// A 128-byte push constant both stages read at b0, with different SRVs: one root constants
/// parameter for both (two would take 64 of the 64 DWORDs a root signature has, plus a table).
const BIG_PUSH: &str = r#"
struct Push { float4 v[8]; };
[[vk::push_constant]] ConstantBuffer<Push> push;
StructuredBuffer<float4> colors;
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id] * push.v[0].x, 0, 1);
}
float4 ps() : SV_Target { return push.v[7] + colors[0]; }
"#;

fn pixel(device: &Device, target: &Texture) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    let w = target.info().width();
    let h = target.info().height();
    rb.readback2d(target.row_pitch(), w, h, 4).unwrap()[..4].try_into().unwrap()
}

#[test]
fn a_large_push_constant_read_by_two_stages() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().rasterizer || !device.capabilities().push_constants {
            continue;
        }
        let colors = upload(&device, &bytes(&[0.0f32, 0.0, 1.0, 1.0]), 16);
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device.create_rasterizer(
            &shaders::hlsl(BIG_PUSH, "vs", "vs_6_0"),
            &shaders::hlsl(BIG_PUSH, "ps", "ps_6_0"),
            RasterizerDesc { rtv: &[&target], named: &[("colors", &colors)], push_size: 128, ..Default::default() },
        );
        let r = match r {
            // WebGPU immediates may be smaller than 128 bytes.
            Err(e) if backend == BackendKind::Wgpu => {
                println!("skipped on wgpu: {e}");
                continue;
            }
            r => r.unwrap_or_else(|e| panic!("{backend:?}: {e}")),
        };
        let mut push = [0.0f32; 32];
        push[0] = 1.0;
        push[28..32].copy_from_slice(&[1.0, 1.0, 0.0, 0.0]);
        r.draw(3, 1, 0, 0, &bytes(&push)).unwrap();
        assert_eq!(pixel(&device, &target), [255, 255, 255, 255], "{backend:?}");
        clean(&device);
    }
}

/// `both` is read by both stages, at t0 in the vertex stage and t1 in the pixel stage.
const SHARED: &str = r#"
StructuredBuffer<float4> unused;
StructuredBuffer<float4> colors;
StructuredBuffer<float4> both;
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id] * both[0].x, 0, 1);
}
float4 ps() : SV_Target { return colors[0] + float4(0, both[0].y, 0, 0); }
"#;

#[test]
fn a_slot_two_stages_read_at_different_registers_rebinds_in_both() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().rasterizer {
            continue;
        }
        let floats = |v: &[f32]| upload(&device, &bytes(v), 16);
        let colors = floats(&[1.0, 0.0, 0.0, 1.0]);
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(
                &shaders::hlsl(SHARED, "vs", "vs_6_0"),
                &shaders::hlsl(SHARED, "ps", "ps_6_0"),
                RasterizerDesc { rtv: &[&target], named: &[("both", &floats(&[1.0, 1.0, 0.0, 0.0])), ("colors", &colors)], ..Default::default() },
            )
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        // Recorded in command lists, a rebind between them.
        let draw = || {
            let mut list = device.create_command_list().unwrap();
            list.clear(&r, [0.0; 4]).unwrap();
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            pixel(&device, &target)
        };
        assert_eq!(draw(), [255, 255, 0, 255], "{backend:?}");
        // The pixel stage sees the new one...
        r.bind_named("both", &floats(&[1.0, 0.0, 0.0, 0.0])).unwrap();
        assert_eq!(draw(), [255, 0, 0, 255], "{backend:?}");
        // ...and so does the vertex stage (a scale of 0 draws nothing).
        r.bind_named("both", &floats(&[0.0, 1.0, 0.0, 0.0])).unwrap();
        assert_eq!(draw(), [0, 0, 0, 0], "{backend:?}");
        clean(&device);
    }
}

/// A resource array makes D3D12 fall back to register n = slot n, which a hole would shift:
/// refused there, by name.
const ARRAY_AFTER_A_HOLE: &str = r#"
StructuredBuffer<uint> unused;
StructuredBuffer<uint> values;
StructuredBuffer<uint> pages[2];
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main() { output[0] = values[0] + pages[1][0]; }
"#;

#[test]
fn d3d12_refuses_a_hole_it_cannot_place() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices().into_iter().filter(|d| d.backend() == BackendKind::D3D12) {
        let values = upload(&device, &bytes(&[1u32]), 4);
        let output = upload(&device, &bytes(&[0u32]), 4);
        let shader = shaders::hlsl(ARRAY_AFTER_A_HOLE, "main", "cs_6_0");
        match device.create_compute(&shader, ComputeDesc { named: &[("values", &values), ("pages", &values), ("output", &output)], ..Default::default() }) {
            Err(Error::Value(m)) => assert!(m.contains("no resource for t0") && m.contains("resource arrays"), "{m}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("expected a refusal"),
        }
    }
}
