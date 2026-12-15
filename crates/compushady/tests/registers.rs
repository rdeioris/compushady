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
            Err(Error::Value(m)) => assert!(m.contains("no resource for t1 ('values', stage 0):") && !m.contains("t0") && !m.contains("t2"), "{m}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("{:?}: expected an error", device.backend()),
        }
    }
    // The public resolve() cannot give holes: it names them.
    let reflection = shader.reflect().unwrap();
    let device = devices().into_iter().next();
    if let Some(device) = device {
        let output = upload(&device, &bytes(&[0u32; 3]), 4);
        // Every resource of the shader named: only the holes are left, with their own message.
        let cb = constants(&device, &bytes(&[7u32]));
        let values = upload(&device, &bytes(&[11u32]), 4);
        let texture = texel(&device, [0, 13, 0, 255]);
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        match reflection.resolve(&[("output", &output), ("constants", &cb), ("values", &values), ("texture", &texture)], &[("point_sampler", &sampler)]) {
            Err(Error::Value(m)) => assert!(m.starts_with("holes at b0, t0, t2, u0, s0:"), "{m}"),
            other => panic!("expected an error, got {}", other.is_ok()),
        }
        // Resources of the shader left out are all named, above every bound slot too.
        match reflection.resolve(&[("constants", &cb)], &[]) {
            Err(Error::Value(m)) => assert!(m.starts_with("no resource for t1 ('values'), t3 ('texture'), u1 ('output'), s1 ('point_sampler'):"), "{m}"),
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

#[test]
fn a_stage_reading_a_non_prefix_reads_the_right_slot() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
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
    for device in devices() {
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
            Err(Error::Value(m)) => assert!(m.starts_with("holes at t0:") && m.contains("resource arrays"), "{m}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("expected a refusal"),
        }
    }
}
/// Two of each class, all read: the last declared of each (`last_*`) sits above every other
/// slot of its class.
const LAST_OF_EACH: &str = r#"
struct Value { uint value; };
ConstantBuffer<Value> first_cbv;
ConstantBuffer<Value> last_cbv;
StructuredBuffer<uint> first_srv;
Texture2D<float4> last_srv;
SamplerState first_sampler;
SamplerState last_sampler;
RWStructuredBuffer<uint> first_uav;
RWStructuredBuffer<uint> last_uav;
uint read_all()
{
    float4 a = last_srv.SampleLevel(first_sampler, float2(0.5, 0.5), 0);
    float4 b = last_srv.SampleLevel(last_sampler, float2(0.5, 0.5), 0);
    return first_cbv.value + last_cbv.value + first_srv[0] + (uint)round((a.g + b.g) * 255.0) + last_uav[0];
}
[numthreads(1, 1, 1)]
void main() { first_uav[0] = read_all(); }
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target { first_uav[0] = read_all(); return float4(1, 1, 1, 1); }
"#;

/// The resources of LAST_OF_EACH on one device.
struct LastOfEach {
    first_cbv: Buffer,
    last_cbv: Buffer,
    first_srv: Buffer,
    last_srv: Texture,
    first_uav: Buffer,
    last_uav: Buffer,
    first_sampler: Sampler,
    last_sampler: Sampler,
}

impl LastOfEach {
    fn new(device: &Device) -> Self {
        Self {
            first_cbv: constants(device, &bytes(&[1u32])),
            last_cbv: constants(device, &bytes(&[10u32])),
            first_srv: upload(device, &bytes(&[100u32]), 4),
            last_srv: texel(device, [0, 1, 0, 255]),
            first_uav: upload(device, &bytes(&[0u32]), 4),
            last_uav: upload(device, &bytes(&[1000u32]), 4),
            first_sampler: device.create_sampler(SamplerDesc::default()).unwrap(),
            last_sampler: device.create_sampler(SamplerDesc::default()).unwrap(),
        }
    }

    /// Every resource by name, but `skip`.
    fn named(&self, skip: &str) -> (Vec<(&str, &Resource)>, Vec<(&str, &Sampler)>) {
        let resources: [(&str, &Resource); 6] = [
            ("first_cbv", &self.first_cbv),
            ("last_cbv", &self.last_cbv),
            ("first_srv", &self.first_srv),
            ("last_srv", &self.last_srv),
            ("first_uav", &self.first_uav),
            ("last_uav", &self.last_uav),
        ];
        let samplers: [(&str, &Sampler); 2] = [("first_sampler", &self.first_sampler), ("last_sampler", &self.last_sampler)];
        (resources.into_iter().filter(|(n, _)| *n != skip).collect(), samplers.into_iter().filter(|(n, _)| *n != skip).collect())
    }

    /// Every resource by slot, but the last of the class of `skip`.
    #[allow(clippy::type_complexity)]
    fn by_slot(&self, skip: &str) -> (Vec<&Resource>, Vec<&Resource>, Vec<&Resource>, Vec<&Sampler>) {
        let keep = |n: &str| n != skip;
        let mut cbv: Vec<&Resource> = vec![&self.first_cbv];
        let mut srv: Vec<&Resource> = vec![&self.first_srv];
        let mut uav: Vec<&Resource> = vec![&self.first_uav];
        let mut samplers = vec![&self.first_sampler];
        if keep("last_cbv") {
            cbv.push(&self.last_cbv);
        }
        if keep("last_srv") {
            srv.push(&self.last_srv);
        }
        if keep("last_uav") {
            uav.push(&self.last_uav);
        }
        if keep("last_sampler") {
            samplers.push(&self.last_sampler);
        }
        (cbv, srv, uav, samplers)
    }
}

/// The last declared resource of each class, where it is (b1, t1, u1, s1), and that it is
/// above every other slot of its class.
const LAST: [(&str, &str); 4] = [("last_cbv", "b1"), ("last_srv", "t1"), ("last_uav", "u1"), ("last_sampler", "s1")];

/// Refused, naming `slot`, `name` and the stages reading it (`stages`, as the message gives them).
fn expect_unbound<T>(backend: BackendKind, what: &str, result: Result<T>, slot: &str, name: &str, stages: &str) {
    let wanted = format!("no resource for {slot} ('{name}', {stages}): the shader reads it but none is bound");
    match result {
        Err(Error::Value(m)) => assert_eq!(m, wanted, "{backend:?} {what}"),
        Err(e) => panic!("{backend:?} {what}: {e}"),
        Ok(_) => panic!("{backend:?} {what}: {name} ({slot}) is read but unbound, and the pipeline was made"),
    }
}

#[test]
fn a_read_resource_above_every_bound_slot_is_refused_compute() {
    if !shaders::dxc::available() {
        return;
    }
    let shader = shaders::hlsl(LAST_OF_EACH, "main", "cs_6_0");
    let reflection = shader.reflect().unwrap();
    for (name, slot) in LAST {
        let b = reflection.get(name).unwrap();
        assert_eq!(format!("{}{}", &slot[..1], b.slot), slot, "{name}");
    }
    for device in devices() {
        let backend = device.backend();
        // Everything bound: made, and reads every resource (fresh resources each time, so
        // each pass shows its own dispatch ran).
        for by_name in [true, false] {
            let r = LastOfEach::new(&device);
            assert_eq!(read_u32(&device, &r.first_uav, 1), [0], "{backend:?}");
            let compute = if by_name {
                let (named, named_samplers) = r.named("");
                device.create_compute(&shader, ComputeDesc { named: &named, named_samplers: &named_samplers, ..Default::default() })
            } else {
                let (cbv, srv, uav, samplers) = r.by_slot("");
                device.create_compute(&shader, ComputeDesc { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, ..Default::default() })
            };
            let compute = compute.unwrap_or_else(|e| panic!("{backend:?} by_name={by_name}: {e}"));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read_u32(&device, &r.first_uav, 1), [1113], "{backend:?} by_name={by_name}");
        }
        let r = LastOfEach::new(&device);
        for (name, slot) in LAST {
            let (named, named_samplers) = r.named(name);
            let result = device.create_compute(&shader, ComputeDesc { named: &named, named_samplers: &named_samplers, ..Default::default() });
            expect_unbound(backend, "by name", result, slot, name, "stage 0");
            let (cbv, srv, uav, samplers) = r.by_slot(name);
            let result = device.create_compute(&shader, ComputeDesc { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, ..Default::default() });
            expect_unbound(backend, "by slot", result, slot, name, "stage 0");
        }
        clean(&device);
    }
}

#[test]
fn a_read_resource_above_every_bound_slot_is_refused_graphics() {
    if !shaders::dxc::available() {
        return;
    }
    let vs = shaders::hlsl(LAST_OF_EACH, "vs", "vs_6_0");
    let ps = shaders::hlsl(LAST_OF_EACH, "ps", "ps_6_0");
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().rasterizer {
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        for by_name in [true, false] {
            let r = LastOfEach::new(&device);
            assert_eq!(read_u32(&device, &r.first_uav, 1), [0], "{backend:?}");
            let rasterizer = if by_name {
                let (named, named_samplers) = r.named("");
                device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], named: &named, named_samplers: &named_samplers, ..Default::default() })
            } else {
                let (cbv, srv, uav, samplers) = r.by_slot("");
                device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, ..Default::default() })
            };
            let rasterizer = rasterizer.unwrap_or_else(|e| panic!("{backend:?} by_name={by_name}: {e}"));
            rasterizer.draw(3, 1, 0, 0, &[]).unwrap();
            assert_eq!(read_u32(&device, &r.first_uav, 1), [1113], "{backend:?} by_name={by_name}");
        }
        let r = LastOfEach::new(&device);
        // The pixel stage (stage 1) reads them all.
        for (name, slot) in LAST {
            let (named, named_samplers) = r.named(name);
            let result = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], named: &named, named_samplers: &named_samplers, ..Default::default() });
            expect_unbound(backend, "by name", result, slot, name, "stage 1");
            let (cbv, srv, uav, samplers) = r.by_slot(name);
            let result = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, ..Default::default() });
            expect_unbound(backend, "by slot", result, slot, name, "stage 1");
        }
        clean(&device);
    }
}

/// `unused` (u1) is declared and never read: an unoptimized compile keeps it.
const DECLARED_ONLY: &str = r#"
RWStructuredBuffer<uint> used;
RWStructuredBuffer<uint> unused;
[numthreads(1, 1, 1)]
void main() { used[0] = 3; }
"#;

#[test]
fn an_unoptimized_shader_needs_only_what_it_reads() {
    if !shaders::dxc::available() {
        return;
    }
    use compushady::shaders::{CompileOptions, Optimization};
    for device in devices() {
        let backend = device.backend();
        // A fresh shader each time: one pipeline per binding style.
        let o0 = || shaders::hlsl_with(DECLARED_ONLY, "main", "cs_6_0", CompileOptions::default().optimization(Optimization::O0));
        for by_name in [true, false] {
            let used = upload(&device, &bytes(&[0u32]), 4);
            let compute = if by_name {
                device.create_compute(&o0(), ComputeDesc { named: &[("used", &used)], ..Default::default() })
            } else {
                device.create_compute(&o0(), ComputeDesc { uav: &[&used], ..Default::default() })
            };
            let compute = compute.unwrap_or_else(|e| panic!("{backend:?} by_name={by_name}: {e}"));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read_u32(&device, &used, 1), [3], "{backend:?} by_name={by_name}");
        }
        clean(&device);
    }
}

/// Both UAVs are read.
const TWO_UAVS: &str = r#"
RWStructuredBuffer<uint> a;
RWStructuredBuffer<uint> b;
[numthreads(1, 1, 1)]
void main() { a[0] = 1; b[0] = 2; }
"#;

#[test]
fn a_spirv_blob_by_slot_is_checked_too() {
    if !shaders::dxc::available() {
        return;
    }
    let blob = shaders::hlsl(TWO_UAVS, "main", "cs_6_0").compile(ShaderBinaryType::Spirv).unwrap();
    for device in devices().into_iter().filter(|d| d.shader_binary_type() == ShaderBinaryType::Spirv) {
        let backend = device.backend();
        let a = upload(&device, &bytes(&[0u32]), 4);
        let b = upload(&device, &bytes(&[0u32]), 4);
        expect_unbound(backend, "blob by slot", device.create_compute(blob.as_ref(), ComputeDesc { uav: &[&a], ..Default::default() }), "u1", "b", "stage 0");
        let compute = device.create_compute(blob.as_ref(), ComputeDesc { uav: &[&a, &b], ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!((read_u32(&device, &a, 1), read_u32(&device, &b, 1)), (vec![1], vec![2]), "{backend:?}");
        clean(&device);
    }
}

/// Two entry points: `clear` uses `out` (u0) only, `fill` reads `src` (t0) too.
const TWO_ENTRIES: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn clear() { out[0] = 5u; }
@compute @workgroup_size(1) fn fill() { out[0] = src[0]; }
"#;

#[test]
fn each_entry_point_needs_only_what_it_uses() {
    for device in devices() {
        let backend = device.backend();
        let src = upload(&device, &bytes(&[9u32]), 4);
        let out = upload(&device, &bytes(&[0u32]), 4);
        let clear = device
            .create_compute(&shaders::wgsl(TWO_ENTRIES, "clear"), ComputeDesc { named: &[("out", &out)], ..Default::default() })
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        clear.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &out, 1), [5], "{backend:?}");
        expect_unbound(backend, "fill by name", device.create_compute(&shaders::wgsl(TWO_ENTRIES, "fill"), ComputeDesc { named: &[("out", &out)], ..Default::default() }), "t0", "src", "stage 0");
        // By slot D3D12 checks HLSL only (from its DXIL).
        if backend != BackendKind::D3D12 {
            expect_unbound(backend, "fill by slot", device.create_compute(&shaders::wgsl(TWO_ENTRIES, "fill"), ComputeDesc { uav: &[&out], ..Default::default() }), "t0", "src", "stage 0");
        }
        let fill = device
            .create_compute(&shaders::wgsl(TWO_ENTRIES, "fill"), ComputeDesc { named: &[("out", &out), ("src", &src)], ..Default::default() })
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        fill.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read_u32(&device, &out, 1), [9], "{backend:?}");
        clean(&device);
    }
}

/// `one` uses `a` (u0) only, `two` uses `b` (u1) only: for `two`, u0 is a hole below a slot it
/// uses.
const HOLE_BELOW: &str = r#"
@group(0) @binding(2) var<storage, read_write> a: array<u32>;
@group(0) @binding(3) var<storage, read_write> b: array<u32>;
@compute @workgroup_size(1) fn one() { a[0] = 1u; }
@compute @workgroup_size(1) fn two() { b[0] = 2u; }
"#;

#[test]
fn an_entry_point_may_leave_a_hole_below_what_it_uses() {
    for device in devices() {
        let backend = device.backend();
        let a = upload(&device, &bytes(&[0u32]), 4);
        let b = upload(&device, &bytes(&[0u32]), 4);
        let two = || shaders::wgsl(HOLE_BELOW, "two");
        // By name: only `b`; `b` and `a` (declared, unused by `two`: accepted and ignored).
        for named in [&[("b", &b)][..], &[("a", &a), ("b", &b)][..]] {
            let compute = device.create_compute(&two(), ComputeDesc { named, ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?} {}: {e}", named.len()));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read_u32(&device, &b, 1), [2], "{backend:?}");
            // Rebinding the ignored name does nothing, a name the module lacks is refused.
            if named.len() == 2 {
                compute.bind_named("a", &a).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
            }
            assert!(matches!(compute.bind_named("c", &a), Err(Error::Value(m)) if m.contains("no resource called 'c'")), "{backend:?}");
        }
        assert_eq!(read_u32(&device, &a, 1), [0], "{backend:?}: `two` wrote `a`");
        // A name the module does not declare is refused.
        match device.create_compute(&two(), ComputeDesc { named: &[("b", &b), ("c", &a)], ..Default::default() }) {
            Err(Error::Value(m)) => assert!(m.contains("no resource called 'c'"), "{backend:?}: {m}"),
            other => panic!("{backend:?}: expected a refusal, got {:?}", other.err()),
        }
        // By slot, something at u0.
        let compute = device.create_compute(&two(), ComputeDesc { uav: &[&a, &b], ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let fresh = upload(&device, &bytes(&[0u32]), 4);
        compute.bind_uav(1, &fresh).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!((read_u32(&device, &a, 1), read_u32(&device, &fresh, 1)), (vec![0], vec![2]), "{backend:?}");
        clean(&device);
    }
}

/// `unused` (u0) is declared below `used` (u1) and never read.
const DECLARED_BELOW: &str = r#"
RWStructuredBuffer<uint> unused;
RWStructuredBuffer<uint> used;
[numthreads(1, 1, 1)]
void main() { used[0] = 4; }
"#;

/// As DECLARED_BELOW, writing a push constant, with `unused` after `used`: on Metal the MSL
/// numbers `unused` and puts the push constants after it.
const DECLARED_AROUND_PUSH: &str = r#"
struct Push { uint value; };
[[vk::push_constant]] ConstantBuffer<Push> push;
RWStructuredBuffer<uint> unused_below;
RWStructuredBuffer<uint> used;
RWStructuredBuffer<uint> unused_above;
[numthreads(1, 1, 1)]
void main() { used[0] = push.value; }
"#;

#[test]
fn an_unoptimized_shader_may_leave_a_hole_below_what_it_reads() {
    if !shaders::dxc::available() {
        return;
    }
    use compushady::shaders::{CompileOptions, Optimization};
    let o0 = |source: &str| shaders::hlsl_with(source, "main", "cs_6_0", CompileOptions::default().optimization(Optimization::O0));
    for device in devices() {
        let backend = device.backend();
        let x = upload(&device, &bytes(&[0u32]), 4);
        // `used` only (a hole at u0), `unused` named as well (accepted and ignored), by slot.
        for what in ["used", "both", "by slot"] {
            let used = upload(&device, &bytes(&[0u32]), 4);
            let (only, both, uav): ([(&str, &Resource); 1], [(&str, &Resource); 2], [&Resource; 2]) = ([("used", &used)], [("unused", &x), ("used", &used)], [&x, &used]);
            let desc = match what {
                "used" => ComputeDesc { named: &only, ..Default::default() },
                "both" => ComputeDesc { named: &both, ..Default::default() },
                _ => ComputeDesc { uav: &uav, ..Default::default() },
            };
            let compute = device.create_compute(&o0(DECLARED_BELOW), desc).unwrap_or_else(|e| panic!("{backend:?} {what}: {e}"));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!((read_u32(&device, &used, 1), read_u32(&device, &x, 1)), (vec![4], vec![0]), "{backend:?} {what}");
            // Rebinding reaches `used`'s slot.
            let fresh = upload(&device, &bytes(&[0u32]), 4);
            if what == "by slot" {
                compute.bind_uav(1, &fresh).unwrap();
            } else {
                compute.bind_named("used", &fresh).unwrap();
            }
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read_u32(&device, &fresh, 1), [4], "{backend:?} {what} rebound");
        }
        // Push constants after a declared, unused buffer above the used one (on Metal, after the
        // last buffer the MSL numbers).
        if device.capabilities().push_constants {
            for what in ["used", "by slot"] {
                let used = upload(&device, &bytes(&[0u32]), 4);
                let (only, uav): ([(&str, &Resource); 1], [&Resource; 2]) = ([("used", &used)], [&x, &used]);
                let desc = match what {
                    "used" => ComputeDesc { named: &only, push_size: 4, ..Default::default() },
                    _ => ComputeDesc { uav: &uav, push_size: 4, ..Default::default() },
                };
                let compute = device.create_compute(&o0(DECLARED_AROUND_PUSH), desc).unwrap_or_else(|e| panic!("{backend:?} push {what}: {e}"));
                compute.dispatch(1, 1, 1, &bytes(&[9u32])).unwrap();
                assert_eq!(read_u32(&device, &used, 1), [9], "{backend:?} push {what}");
            }
        }
        clean(&device);
    }
}

/// An unused texture (t0) and an unused sampler (s0) declared below the used ones: Metal
/// numbers them, a texture and a sampler index each.
const UNUSED_TEXTURE_AND_SAMPLER: &str = r#"
Texture2D<float4> unused_texture;
Texture2D<float4> texture;
SamplerState unused_sampler;
SamplerState point_sampler;
RWStructuredBuffer<uint> output;
[numthreads(1, 1, 1)]
void main() { output[0] = (uint)round(texture.SampleLevel(point_sampler, float2(0.5, 0.5), 0).g * 255.0); }
"#;

#[test]
fn unused_textures_and_samplers_below_the_used_ones() {
    if !shaders::dxc::available() {
        return;
    }
    use compushady::shaders::{CompileOptions, Optimization};
    let o0 = || shaders::hlsl_with(UNUSED_TEXTURE_AND_SAMPLER, "main", "cs_6_0", CompileOptions::default().optimization(Optimization::O0));
    for device in devices() {
        let backend = device.backend();
        let other = texel(&device, [0, 99, 0, 255]);
        let texture = texel(&device, [0, 13, 0, 255]);
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        // A buffer given for the unused texture's name: ignored, and on Metal not given the
        // texture's index (it is another kind).
        let wrong_kind = upload(&device, &bytes(&[0u32]), 4);
        for what in ["used only", "with unused", "by slot"] {
            let output = upload(&device, &bytes(&[0u32]), 4);
            let only: [(&str, &Resource); 2] = [("texture", &texture), ("output", &output)];
            let with_unused: [(&str, &Resource); 3] = [("unused_texture", &wrong_kind), ("texture", &texture), ("output", &output)];
            let (srv, uav): ([&Resource; 2], [&Resource; 1]) = ([&other, &texture], [&output]);
            let (named_samplers, samplers): ([(&str, &Sampler); 2], [&Sampler; 2]) = ([("unused_sampler", &sampler), ("point_sampler", &sampler)], [&sampler, &sampler]);
            let desc = match what {
                "used only" => ComputeDesc { named: &only, named_samplers: &named_samplers[1..], ..Default::default() },
                "with unused" => ComputeDesc { named: &with_unused, named_samplers: &named_samplers, ..Default::default() },
                _ => ComputeDesc { srv: &srv, uav: &uav, samplers: &samplers, ..Default::default() },
            };
            let compute = device.create_compute(&o0(), desc).unwrap_or_else(|e| panic!("{backend:?} {what}: {e}"));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read_u32(&device, &output, 1), [13], "{backend:?} {what}");
        }
        clean(&device);
    }
}

/// WGSL immediates in a module that also declares a uniform the pipeline's entry points do
/// not read: the root constants go where each stage's DXIL reads them, not after the CBVs
/// the pipeline binds.
#[test]
fn wgsl_immediates_beside_a_uniform_of_another_entry_point() {
    const SRC: &str = r#"
struct P { a: u32, b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<uniform> u: vec4<f32>;
@group(0) @binding(1) var<uniform> far: vec4<f32>;
@group(0) @binding(1024) var t: texture_2d<f32>;

@vertex
fn v(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy * f32(p.a), 0.0, 1.0);
}
@fragment
fn f(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(t, vec2<i32>(0, 0), 0) * f32(p.b) / 2.0;
}
@fragment
fn g() -> @location(0) vec4<f32> { return u + far; }
@fragment
fn h() -> @location(0) vec4<f32> { return far * f32(p.b) / 2.0; }
"#;
    for device in devices().into_iter().filter(|d| d.capabilities().rasterizer && d.capabilities().push_constants && d.backend() != BackendKind::Wgpu) {
        if device.backend() == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        let b = device.backend();
        let s = |entry| shaders::wgsl(SRC, entry);
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        let source = texel(&device, [255, 128, 0, 255]);
        let push = bytes(&[1u32, 2u32]);
        let draw = |r: &Rasterizer| {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear([0.0; 4]), true)], depth: None }).unwrap();
            list.draw(r, 3, 1, 0, 0, &push).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            pixel(&device, &target)
        };
        // No uniform bound at all: the immediates are still found.
        let r = device
            .create_rasterizer(&s("v"), &s("f"), RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], srv: &[&source], push_size: 8, cull: CullMode::None, ..Default::default() })
            .unwrap_or_else(|e| panic!("{b:?}: {e}"));
        assert_eq!(draw(&r), [255, 128, 0, 255], "{b:?}");
        // Every uniform bound, one read with the immediates.
        let far = constants(&device, &bytes(&[0.0f32, 1.0, 0.0, 1.0]));
        let r = device
            .create_rasterizer(&s("v"), &s("h"), RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], cbv: &[&far, &far], push_size: 8, cull: CullMode::None, ..Default::default() });
        let r = r.unwrap_or_else(|e| panic!("{b:?}: {e}"));
        assert_eq!(draw(&r), [0, 255, 0, 255], "{b:?}: far uniform");
        clean(&device);
    }
}
