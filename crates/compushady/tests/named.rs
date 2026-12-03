//! Resources by name instead of slot.
use compushady::*;
use compushady::shaders::{CompileOptions, Optimization, Reflection};

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn upload(device: &Device, data: &[u32]) -> Buffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

// Two SRVs and two UAVs declared out of slot order, so names must map to the right slots.
const HLSL: &str = r#"
StructuredBuffer<uint> second : register(t1);
StructuredBuffer<uint> first : register(t0);
RWStructuredBuffer<uint> sum : register(u1);
RWStructuredBuffer<uint> difference : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    sum[id.x] = first[id.x] + second[id.x];
    difference[id.x] = first[id.x] - second[id.x];
}
"#;

const WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> first: array<u32>;
@group(0) @binding(1) var<storage, read> second: array<u32>;
@group(0) @binding(2) var<storage, read_write> difference: array<u32>;
@group(0) @binding(3) var<storage, read_write> sum: array<u32>;
@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    sum[id.x] = first[id.x] + second[id.x];
    difference[id.x] = first[id.x] - second[id.x];
}
"#;

#[test]
fn reflection_names_and_slots() {
    if !shaders::dxc::available() {
        return;
    }
    let r = shaders::reflect_hlsl(HLSL, "main", "cs_6_0").unwrap();
    let slot = |n: &str| r.get(n).map(|b| (b.class, b.slot));
    assert_eq!(slot("first"), Some((BindingClass::Srv, 0)));
    assert_eq!(slot("second"), Some((BindingClass::Srv, 1)));
    assert_eq!(slot("difference"), Some((BindingClass::Uav, 0)));
    assert_eq!(slot("sum"), Some((BindingClass::Uav, 1)));
    let w = shaders::reflect_wgsl(WGSL).unwrap();
    assert_eq!(w.get("second").map(|b| (b.class, b.slot)), Some((BindingClass::Srv, 1)));
    assert_eq!(w.get("sum").map(|b| (b.class, b.slot)), Some((BindingClass::Uav, 1)));
}

#[test]
fn compute_by_name() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        for (lang, shader) in [("hlsl", shaders::hlsl(HLSL, "main", "cs_6_0")), ("wgsl", shaders::wgsl(WGSL, "main"))] {
            let first = upload(&device, &[10, 20, 30, 40]);
            let second = upload(&device, &[1, 2, 3, 4]);
            let sum = upload(&device, &[0; 4]);
            let difference = upload(&device, &[0; 4]);
            // in any order
            let compute = device
                .create_compute(
                    &shader,
                    ComputeDesc { named: &[("sum", &sum), ("second", &second), ("difference", &difference), ("first", &first)], ..Default::default() },
                )
                .unwrap();
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read(&device, &sum), [11, 22, 33, 44], "{backend:?} {lang}");
            assert_eq!(read(&device, &difference), [9, 18, 27, 36], "{backend:?} {lang}");

            // rebind by name
            let other = upload(&device, &[100, 200, 300, 400]);
            compute.bind_named("first", &other).unwrap();
            compute.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read(&device, &sum), [101, 202, 303, 404], "{backend:?} {lang}");
            assert!(compute.bind_named("nope", &other).is_err());
        }
    }
}

#[test]
fn named_errors() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let shader = shaders::hlsl(HLSL, "main", "cs_6_0");
        let a = upload(&device, &[0; 4]);
        let err = |named: &[(&str, &Resource)]| match device.create_compute(&shader, ComputeDesc { named, ..Default::default() }) {
            Err(Error::Value(m)) => m,
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("expected an error"),
        };
        assert!(err(&[("frist", &a)]).contains("no resource called 'frist'"));
        // t1 bound, t0 missing
        assert!(err(&[("second", &a)]).contains("t0 ('first', stage 0)"));
        assert!(err(&[("first", &a), ("first", &a)]).contains("bound twice"));
        // names and slots together
        let mixed = device.create_compute(&shader, ComputeDesc { srv: &[&a], named: &[("second", &a)], ..Default::default() });
        assert!(matches!(mixed, Err(Error::Value(_))));
        // rebinding by name needs a pipeline created by name
        let by_slot = device.create_compute(&shader, ComputeDesc { srv: &[&a, &a], uav: &[&a, &a], ..Default::default() }).unwrap();
        assert!(by_slot.bind_named("first", &a).is_err());
    }
}

const RASTER: &str = r#"
StructuredBuffer<float4> colors : register(t0);
struct Params { uint index; };
ConstantBuffer<Params> params : register(b0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target { return colors[params.index]; }
"#;

#[test]
fn rasterizer_by_name() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let colors: Vec<u8> = [[0.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]].iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let staging = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&colors, 0).unwrap();
        let colors_buffer = device.create_buffer(BufferDesc { size: 32, stride: 16, ..Default::default() }).unwrap();
        staging.copy_to(&colors_buffer, &CopyRegion::default()).unwrap();
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&1u32.to_le_bytes(), 0).unwrap();
        let r = device
            .create_rasterizer(
                &shaders::hlsl(RASTER, "vs", "vs_6_0"),
                &shaders::hlsl(RASTER, "ps", "ps_6_0"),
                RasterizerDesc { rtv: &[&target], named: &[("params", &params), ("colors", &colors_buffer)], ..Default::default() },
            )
            .unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        let pixels = rb.readback2d(target.row_pitch(), 8, 8, 4).unwrap();
        assert_eq!(&pixels[..4], [0, 255, 0, 255], "{:?}", device.backend());
    }
}

/// Two entry points: `clear` uses `out` only, `fill` uses `src` and `out`.
const TWO_ENTRIES: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn clear() { out[0] = 5u; }
@compute @workgroup_size(1) fn fill() { out[0] = src[0]; }
"#;

/// `unused` is declared and never read: an unoptimized compile keeps it in the SPIR-V.
const DECLARED_ONLY: &str = r#"
RWStructuredBuffer<uint> used;
RWStructuredBuffer<uint> unused;
[numthreads(1, 1, 1)]
void main() { used[0] = 3; }
"#;

#[test]
fn reflection_lists_what_the_entry_point_uses() {
    // A module's reflection has every resource, a shader's those of its entry point.
    let names = |r: &Reflection| r.bindings.iter().map(|b| b.name.clone()).collect::<Vec<_>>();
    assert_eq!(names(&shaders::reflect_wgsl(TWO_ENTRIES).unwrap()), ["src", "out"]);
    assert_eq!(names(&shaders::wgsl(TWO_ENTRIES, "clear").reflect().unwrap()), ["out"]);
    assert_eq!(names(&shaders::wgsl(TWO_ENTRIES, "fill").reflect().unwrap()), ["src", "out"]);
    // `out` keeps its slot (u0) in both.
    assert_eq!(shaders::wgsl(TWO_ENTRIES, "clear").reflect().unwrap().get("out").map(|b| (b.class, b.slot)), Some((BindingClass::Uav, 0)));
    if !shaders::dxc::available() {
        return;
    }
    // Unoptimized SPIR-V declares `unused` (u1): what the shader uses leaves it out, from the
    // source or the blob; the declared view (the public reflect functions) keeps it.
    let o0 = shaders::hlsl_with(DECLARED_ONLY, "main", "cs_6_0", CompileOptions::default().optimization(Optimization::O0));
    assert_eq!(names(&o0.reflect().unwrap()), ["used"]);
    assert_eq!(names(&o0.reflect_declared().unwrap()), ["used", "unused"]);
    assert_eq!(names(&shaders::reflect_hlsl_used(DECLARED_ONLY, "main", "cs_6_0").unwrap()), ["used"]);
    let blob = o0.compile(ShaderBinaryType::Spirv).unwrap();
    assert_eq!(names(&blob.reflect_used().unwrap()), ["used"]);
    assert_eq!(names(&blob.reflect().unwrap()), ["used", "unused"]);
    // A Shader made from the blob reflects the used view, as every Shader does.
    assert_eq!(names(&Shader::from((*blob).clone()).reflect().unwrap()), ["used"]);
    assert_eq!(names(&shaders::reflect_spirv_used(&blob.code).unwrap()), ["used"]);
    // With debug info (line numbers among the operands) and many lines, whatever ids they are.
    let padded = format!("{}{DECLARED_ONLY}", "\n".repeat(400));
    let debug = shaders::hlsl_with(padded, "main", "cs_6_0", CompileOptions::default().optimization(Optimization::O0).debug_info());
    assert_eq!(names(&debug.reflect().unwrap()), ["used"]);
    assert_eq!(names(&shaders::reflect_hlsl_with(DECLARED_ONLY, "main", "cs_6_0", &CompileOptions::default().optimization(Optimization::O0)).unwrap()), ["used", "unused"]);
    // Per entry point, from WGSL source through the public function too.
    assert_eq!(names(&shaders::reflect_wgsl_used(TWO_ENTRIES, "clear").unwrap()), ["out"]);
}
