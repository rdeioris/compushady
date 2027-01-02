//! Inline ray tracing (BLAS/TLAS + RayQuery) on every backend that supports it.
use compushady::*;

mod debug_common;
use debug_common::{args_writer, cover_raytracer, expected_cover, rays_indirect_ready, COVER_LIBRARY};

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn gpu_buffer(device: &Device, data: &[u8]) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

/// A structured buffer of `values` (u32).
fn gpu_words(device: &Device, values: &[u32]) -> Buffer {
    debug_common::gpu_buffer(device, &debug_common::bytes(values), 4)
}

fn read_bytes(device: &Device, buffer: &Buffer) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap()
}

fn read_words(device: &Device, buffer: &Buffer) -> Vec<u32> {
    read_bytes(device, buffer).chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// An Upload buffer holding `values` (u32).
fn upload_words(device: &Device, values: &[u32]) -> Buffer {
    let b = device.create_buffer(BufferDesc { size: (values.len() * 4) as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    b.upload(&debug_common::bytes(values), 0).unwrap();
    b
}

// A ray straight down onto a triangle at y = 0 (instance 7); a procedural box far away
// (instance 9) must not be hit; a second ray is aimed at the box and commits t = 2.
const SHADER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

float2 trace(float3 origin)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
            q.CommitProceduralPrimitiveHit(2.0);
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) return float2(-1, -1);
    return float2(q.CommittedRayT(), (float)q.CommittedInstanceID());
}

[numthreads(1, 1, 1)]
void main()
{
    float2 a = trace(float3(0.25, 5, 0.25));
    float2 b = trace(float3(50, 5, 0));
    result[0] = a.x; result[1] = a.y; result[2] = b.x; result[3] = b.y;
}
"#;

#[test]
fn ray_query_hits() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for backend in BackendKind::for_tests() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing {
            eprintln!("{}: no ray tracing, skipping", backend.name());
            continue;
        }
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let boxes = gpu_buffer(&device, &floats(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        let box_blas = device.create_blas(&[BlasGeometry::Aabbs { aabbs: &boxes, offset: 0, stride: 24, count: 1 }]).unwrap();
        let tlas = device.create_tlas(4).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 7), TlasInstance::new(&box_blas, far, 9)]).unwrap();
        let shader = shaders::hlsl(SHADER, "main", "cs_6_5");
        let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let compute = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![5.0, 7.0, 2.0, 9.0], "{}", backend.name());
        // acceleration structures cannot be copied
        assert!(tlas.resource().copy_to(&out, &CopyRegion::default()).is_err());
    }
}

// Ray tracing pipeline: each instance picks its hit group (the shader writes which one ran),
// misses go to the miss shader.
const LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

struct Payload { float value; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    float3 origins[3] = { float3(0.25, 5, 0.25), float3(50.25, 5, 0.25), float3(-50, 5, 0) };
    RayDesc ray;
    ray.Origin = origins[i];
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    result[i] = payload.value;
}

[shader("miss")]
void miss(inout Payload payload) { payload.value = -1; }

[shader("closesthit")]
void first(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 100 + InstanceID() + RayTCurrent() / 10; }

[shader("closesthit")]
void second(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 200 + InstanceID() + RayTCurrent() / 10; }
"#;

#[test]
fn ray_tracing_pipeline() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for backend in BackendKind::for_tests() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing_pipeline {
            eprintln!("{}: no ray tracing pipelines, skipping", backend.name());
            continue;
        }
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        let tlas = device.create_tlas(2).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 3), TlasInstance { hit_group: 1, ..TlasInstance::new(&blas, far, 4) }]).unwrap();
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let rt = device
            .create_raytracer(
                &shaders::hlsl(LIBRARY, "", "lib_6_3"),
                RayTracerDesc {
                    raygen: "raygen",
                    miss: &["miss"],
                    hit_groups: &[HitGroup::closest_hit("first"), HitGroup::closest_hit("second")],
                    srv: &[tlas.resource()],
                    uav: &[&out],
                    ..Default::default()
                },
            )
            .unwrap();
        rt.dispatch_rays(3, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![103.5, 204.5, -1.0], "{}", backend.name());
        // unknown entry points are reported
        let bad = device.create_raytracer(&shaders::hlsl(LIBRARY, "", "lib_6_3"), RayTracerDesc { raygen: "nope", srv: &[tlas.resource()], uav: &[&out], ..Default::default() });
        assert!(bad.is_err(), "{}", backend.name());
        // The library reads u0: left out by slot, Vulkan refuses it by name (Metal does not
        // check libraries by slot, D3D12 refuses it at its root signature).
        if backend == BackendKind::Vulkan {
            let unbound = device.create_raytracer(
                &shaders::hlsl(LIBRARY, "", "lib_6_3"),
                RayTracerDesc { raygen: "raygen", miss: &["miss"], hit_groups: &[HitGroup::closest_hit("first"), HitGroup::closest_hit("second")], srv: &[tlas.resource()], ..Default::default() },
            );
            match unbound {
                Err(Error::Value(m)) => assert!(m.contains("no resource for u0 ('result', stage 0)"), "{m}"),
                other => panic!("expected a refusal, got {:?}", other.err()),
            }
        }
    }
}

// Callable shaders: CallShader(i) runs callable i.
const CALLABLE_LIBRARY: &str = r#"
RWStructuredBuffer<float> result : register(u0);

struct Params { float value; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    Params p;
    p.value = i;
    CallShader(i, p);
    result[i] = p.value;
}

[shader("callable")] void times_ten(inout Params p) { p.value *= 10; }
[shader("callable")] void plus_hundred(inout Params p) { p.value += 100; }
[shader("callable")] void negate(inout Params p) { p.value = -p.value; }
"#;

#[test]
fn callable_shaders() {
    if !shaders::dxc::available() {
        return;
    }
    for backend in BackendKind::for_tests() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing_pipeline {
            continue;
        }
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let rt = device
            .create_raytracer(
                &shaders::hlsl(CALLABLE_LIBRARY, "", "lib_6_3"),
                RayTracerDesc { raygen: "raygen", callable: &["times_ten", "plus_hundred", "negate"], uav: &[&out], ..Default::default() },
            )
            .unwrap();
        rt.dispatch_rays(3, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![0.0, 101.0, -2.0], "{}", backend.name());
    }
}

// Callable shaders of other libraries, after the library's own: one library gives two, one is in
// the table twice, one reads the pipeline's buffer and its push constants.
#[test]
fn callable_shaders_of_other_libraries() {
    if !shaders::dxc::available() {
        return;
    }
    let scale = shaders::hlsl("struct Params { float value; }; [shader(\"callable\")] void a(inout Params p) { p.value *= 10; } [shader(\"callable\")] void b(inout Params p) { p.value += 100; }", "", "lib_6_3");
    let bound = shaders::hlsl(
        "struct Params { float value; }; struct Push { float add; }; [[vk::push_constant]] ConstantBuffer<Push> push : register(b0, space1); StructuredBuffer<float> table : register(t0);\n\
         [shader(\"callable\")] void c(inout Params p) { p.value = table[1] + push.add; }",
        "",
        "lib_6_3",
    );
    for backend in BackendKind::for_tests() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing_pipeline {
            continue;
        }
        let out = device.create_buffer(BufferDesc { size: 28, stride: 4, ..Default::default() }).unwrap();
        let table = debug_common::gpu_buffer(&device, &floats(&[5.0, 7.0]), 4);
        let make = |others: &[(&dyn shaders::ShaderSource, &str)]| {
            device.create_raytracer(
                &shaders::hlsl(CALLABLE_LIBRARY, "", "lib_6_3"),
                RayTracerDesc { raygen: "raygen", callable: &["negate", "times_ten"], callable_libraries: others, srv: &[&table], uav: &[&out], push_size: 4, ..Default::default() },
            )
        };
        let others: [(&dyn shaders::ShaderSource, &str); 5] = [(&scale, "b"), (&bound, "c"), (&scale, "a"), (&scale, "b"), (&bound, "c")];
        if backend != BackendKind::Vulkan {
            assert!(matches!(make(&others), Err(Error::Unsupported(_))), "{}", backend.name());
            continue;
        }
        assert!(matches!(make(&[(&scale, "missing")]), Err(Error::Value(_))));
        make(&others).unwrap().dispatch_rays(7, 1, 1, &0.5f32.to_le_bytes()).unwrap();
        let r: Vec<f32> = read_bytes(&device, &out).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![0.0, 10.0, 102.0, 7.5, 40.0, 105.0, 7.5]);
    }
}

// Procedural hit group: the intersection shader reports the box (t = 4, hit kind 7) with the object
// space x as attribute, the any hit shader ignores hits with x > 0.5, the closest hit reads
// RayTCurrent(), HitKind() and the attribute.
const PROCEDURAL_LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

struct Payload { float value; };
struct Attributes { float x; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    float3 origins[3] = { float3(0.25, 5, 0), float3(0.75, 5, 0), float3(-50, 5, 0) };
    RayDesc ray;
    ray.Origin = origins[i];
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    result[i] = payload.value;
}

[shader("miss")]
void miss(inout Payload payload) { payload.value = -1; }

// Bounding boxes may be tested conservatively (Metal does): intersect the real box.
[shader("intersection")]
void box_intersection()
{
    float3 inv = 1.0 / ObjectRayDirection();
    float3 t0 = (-1 - ObjectRayOrigin()) * inv;
    float3 t1 = (1 - ObjectRayOrigin()) * inv;
    float3 lo = min(t0, t1);
    float3 hi = max(t0, t1);
    float tnear = max(max(lo.x, lo.y), lo.z);
    float tfar = min(min(hi.x, hi.y), hi.z);
    if (tnear <= tfar && tnear >= RayTMin())
    {
        Attributes a;
        a.x = ObjectRayOrigin().x;
        ReportHit(tnear, 7, a);
    }
}

[shader("anyhit")]
void box_any(inout Payload payload, Attributes a)
{
    if (a.x > 0.5)
        IgnoreHit();
}

[shader("closesthit")]
void box_hit(inout Payload payload, Attributes a)
{
    payload.value = 100 + RayTCurrent() + HitKind() * 10 + a.x;
}
"#;

#[test]
fn procedural_hit_groups() {
    if !shaders::dxc::available() {
        return;
    }
    for backend in BackendKind::for_tests() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing_pipeline {
            continue;
        }
        let boxes = gpu_buffer(&device, &floats(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
        let blas = device.create_blas(&[BlasGeometry::Aabbs { aabbs: &boxes, offset: 0, stride: 24, count: 1 }]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let rt = device
            .create_raytracer(
                &shaders::hlsl(PROCEDURAL_LIBRARY, "", "lib_6_3"),
                RayTracerDesc {
                    raygen: "raygen",
                    miss: &["miss"],
                    hit_groups: &[HitGroup { closest_hit: Some("box_hit"), any_hit: Some("box_any"), intersection: Some("box_intersection") }],
                    max_attribute_size: 4,
                    srv: &[tlas.resource()],
                    uav: &[&out],
                    ..Default::default()
                },
            )
            .unwrap();
        rt.dispatch_rays(3, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![174.25, -1.0, -1.0], "{}", backend.name());
    }
}

// A library for two pipelines, each leaving out shaders that use types of their own. In the
// second a hit group has only an intersection shader: the ray asks whether something is there.
const SHARED_LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
struct Near { float t; };
struct Shadow { float lit; };
struct Box { float side; };
struct Nothing { uint unused; };

RayDesc down(uint i)
{
    RayDesc ray = { float3(i * 5.0, 5, 0), 0, float3(0, -1, 0), 100 };
    return ray;
}

// Intersection shaders may run for rays that miss the box.
bool inside() { return abs(ObjectRayOrigin().x) <= 1; }

[shader("raygeneration")] void nearest()
{
    uint i = DispatchRaysIndex().x;
    Near p = { 0 };
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, down(i), p);
    result[i] = p.t;
}
[shader("miss")] void nearest_miss(inout Near p) { p.t = -1; }
[shader("closesthit")] void nearest_hit(inout Near p, Box b) { p.t = RayTCurrent() + b.side; }
[shader("intersection")] void box() { Box b = { 0.5 }; if (inside()) ReportHit(4, 0, b); }

[shader("raygeneration")] void shadows()
{
    uint i = DispatchRaysIndex().x;
    Shadow p = { 0 };
    TraceRay(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 0xff, 0, 1, 0, down(i), p);
    result[i] = 10 + p.lit;
}
[shader("miss")] void lit(inout Shadow p) { p.lit = 1; }
[shader("intersection")] void blocker() { Nothing n = { 0 }; if (inside()) ReportHit(4, 0, n); }
"#;

#[test]
fn pipelines_of_one_library_with_types_of_their_own() {
    if !shaders::dxc::available() {
        return;
    }
    for backend in BackendKind::for_tests() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing_pipeline {
            continue;
        }
        let boxes = gpu_buffer(&device, &floats(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
        let blas = device.create_blas(&[BlasGeometry::Aabbs { aabbs: &boxes, offset: 0, stride: 24, count: 1 }]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for (raygen, miss, group, want) in [
            ("nearest", "nearest_miss", HitGroup { intersection: Some("box"), ..HitGroup::closest_hit("nearest_hit") }, [4.5, -1.0]),
            ("shadows", "lit", HitGroup { intersection: Some("blocker"), ..Default::default() }, [10.0, 11.0]),
        ] {
            let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
            let rt = device
                .create_raytracer(
                    &shaders::hlsl(SHARED_LIBRARY, "", "lib_6_3"),
                    RayTracerDesc { raygen, miss: &[miss], hit_groups: &[group], max_attribute_size: 4, srv: &[tlas.resource()], uav: &[&out], ..Default::default() },
                )
                .unwrap_or_else(|e| panic!("{}, {raygen}: {e}", backend.name()));
            rt.dispatch_rays(2, 1, 1, &[]).unwrap();
            out.copy_to(&rb, &CopyRegion::default()).unwrap();
            let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            assert_eq!(r, want, "{}, {raygen}", backend.name());
        }
    }
}

// Spec §3.2: a library with a define and an include, on every device with ray tracing
// pipelines (Metal goes through the emulation, which must see the same options).
const OPTIONS_LIBRARY: &str = r#"#include "params.hlsl"
RWStructuredBuffer<float> result : register(u0);

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    Params p;
    p.value = i;
    CallShader(0, p);
    result[i] = p.value;
}

[shader("callable")] void scale(inout Params p) { p.value *= SCALE; }
"#;

#[test]
fn library_compile_options() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    let options = shaders::CompileOptions::default().define("SCALE", "10").includes(shaders::IncludeMap::new([("params.hlsl", "struct Params { float value; };\n")]));
    // Spec §6: tests that dispatch honour COMPUSHADY_TEST_BACKEND.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    for backend in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)) {
        let device = if debug { Device::discover_with(backend, BackendOptions { debug: true, ..Default::default() }).and_then(Device::pick_best) } else { Device::best(backend) };
        let Ok(device) = device else { continue };
        if !device.capabilities().raytracing_pipeline {
            println!("skipped: {} has no ray tracing pipelines", backend.name());
            continue;
        }
        // warnings_as_errors reaches Metal's emulation code too, which must not warn.
        for options in [options.clone(), options.clone().warnings_as_errors()] {
            let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
            let rb = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            let rt = device
                .create_raytracer(
                    &shaders::hlsl_with(OPTIONS_LIBRARY, "", "lib_6_3", options),
                    RayTracerDesc { raygen: "raygen", callable: &["scale"], uav: &[&out], ..Default::default() },
                )
                .unwrap_or_else(|e| panic!("{}: {e}", backend.name()));
            rt.dispatch_rays(3, 1, 1, &[]).unwrap();
            out.copy_to(&rb, &CopyRegion::default()).unwrap();
            let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            assert_eq!(r, vec![0.0, 10.0, 20.0], "{}", backend.name());
        }
        debug_common::clean(&device);
    }
}

// dispatch_rays_indirect against dispatch_rays: a 16 x 8 image over two triangles (instance 3,
// hit group 0, at the origin; instance 4, hit group 1, at x = 50) and misses, with a push
// constant added to every value. Ray origins avoid the triangles' edges (x + z is never 1).
const IMAGE_LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
struct Push { float bias; float3 pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

struct Payload { float value; };

[shader("raygeneration")]
void raygen()
{
    uint2 i = DispatchRaysIndex().xy;
    uint2 n = DispatchRaysDimensions().xy;
    float x = (i.x % 8) / 8.0 + 0.0625 + (i.x >= 8 ? 50.0 : 0.0);
    float z = i.y / 8.0 + 0.03125;
    RayDesc ray;
    ray.Origin = float3(x, 5, z);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    result[i.y * n.x + i.x] = payload.value + push.bias;
}

[shader("miss")]
void miss(inout Payload payload) { payload.value = -1; }

[shader("closesthit")]
void first(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 100 + InstanceID() + RayTCurrent() / 10; }

[shader("closesthit")]
void second(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 200 + InstanceID() + RayTCurrent() / 10; }
"#;

/// Spec 2026-12-02 §8 test 2: the image dispatch_rays_indirect makes with (16, 8, 1) in an
/// Upload buffer is byte for byte the one dispatch_rays(16, 8, 1) makes, with miss shaders, two
/// hit groups, a TLAS and push constants (on D3D12: the template's shader-table ranges).
#[test]
fn rays_indirect_matches_dispatch_rays() {
    for device in debug_common::devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        let tlas = device.create_tlas(2).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 3), TlasInstance { hit_group: 1, ..TlasInstance::new(&blas, far, 4) }]).unwrap();
        let indirect_out = gpu_words(&device, &[u32::MAX; 128]);
        let direct_out = gpu_words(&device, &[u32::MAX; 128]);
        let rt = device
            .create_raytracer(
                &shaders::hlsl(IMAGE_LIBRARY, "", "lib_6_3"),
                RayTracerDesc {
                    raygen: "raygen",
                    miss: &["miss"],
                    hit_groups: &[HitGroup::closest_hit("first"), HitGroup::closest_hit("second")],
                    srv: &[tlas.resource()],
                    uav: &[&indirect_out],
                    push_size: 16,
                    ..Default::default()
                },
            )
            .unwrap();
        let push = floats(&[0.25, 0.0, 0.0, 0.0]);
        let args = upload_words(&device, &[16, 8, 1]);
        rt.dispatch_rays_indirect(&args, 0, &push).unwrap();
        rt.bind_uav(0, &direct_out).unwrap();
        rt.dispatch_rays(16, 8, 1, &push).unwrap();
        let (indirect, direct) = (read_bytes(&device, &indirect_out), read_bytes(&device, &direct_out));
        // The direct image alone first (review M-8): no ray tracing test used push constants
        // before this one. Not a trivial image either: every ray wrote one of the three
        // outcomes, and each occurs.
        let values: Vec<f32> = direct.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let outcomes = [103.75f32, 204.75, -0.75];
        assert!(values.iter().all(|v| outcomes.contains(v)), "{backend:?}: direct dispatch_rays with push constants: {values:?}");
        for o in outcomes {
            assert!(values.contains(&o), "{backend:?}: direct dispatch_rays with push constants: no {o} in {values:?}");
        }
        assert_eq!(indirect, direct, "{backend:?}: indirect against direct");
        debug_common::clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 4: (0, 5, 1), (5, 0, 1) and (5, 5, 0) launch no rays and are not
/// errors; a direct dispatch recorded after them in the same list still runs.
#[test]
fn rays_indirect_zero_sizes_launch_nothing() {
    for device in debug_common::devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = upload_words(&device, &[0, 5, 1, 5, 0, 1, 5, 5, 0]);
        let (cover, dims) = (gpu_words(&device, &[u32::MAX; 64]), gpu_words(&device, &[u32::MAX; 4]));
        let (cover2, dims2) = (gpu_words(&device, &[u32::MAX; 64]), gpu_words(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        let mut list = device.create_command_list().unwrap();
        for offset in [0, 12, 24] {
            list.dispatch_rays_indirect(&rt, &args, offset, &[]).unwrap();
        }
        rt.bind_uav(0, &cover2).unwrap();
        rt.bind_uav(1, &dims2).unwrap();
        list.dispatch_rays(&rt, 2, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_words(&device, &cover), vec![u32::MAX; 64], "{backend:?}: zero sizes wrote");
        assert_eq!(read_words(&device, &dims), vec![u32::MAX; 4], "{backend:?}: zero sizes wrote");
        assert_eq!(read_words(&device, &cover2), expected_cover(2, 64), "{backend:?}: the direct dispatch after them");
        assert_eq!(read_words(&device, &dims2), vec![2, 1, 1, u32::MAX], "{backend:?}");
        debug_common::clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 5: RayTracer::dispatch_rays_indirect, _submit then wait, and _async
/// each give test 1's coverage from GPU-written arguments.
#[test]
fn rays_indirect_one_shot_forms() {
    for device in debug_common::devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_words(&device, &[0; 8]);
        device.create_compute(&shaders::hlsl(args_writer(4, [13, 7, 2]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        let (cover, dims) = (gpu_words(&device, &[u32::MAX; 256]), gpu_words(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        for form in ["wait", "submit", "async"] {
            let (cover, dims) = (gpu_words(&device, &[u32::MAX; 256]), gpu_words(&device, &[u32::MAX; 4]));
            rt.bind_uav(0, &cover).unwrap();
            rt.bind_uav(1, &dims).unwrap();
            match form {
                "wait" => rt.dispatch_rays_indirect(&args, 16, &[]).unwrap(),
                "submit" => rt.dispatch_rays_indirect_submit(&args, 16, &[]).unwrap().wait().unwrap(),
                _ => pollster::block_on(rt.dispatch_rays_indirect_async(&args, 16, &[])).unwrap(),
            }
            assert_eq!(read_words(&device, &cover), expected_cover(13 * 7 * 2, 256), "{backend:?}: {form}");
            assert_eq!(read_words(&device, &dims), vec![13, 7, 2, u32::MAX], "{backend:?}: {form}");
        }
        debug_common::clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 6: each refusal is an Error::Value before the list changes, and a
/// valid dispatch_rays_indirect on the same list then gives the right result. Without ray
/// tracing pipelines no RayTracer exists: creating one is the Error::Unsupported (Q4).
/// Rule 6 both ways: arguments in a Readback buffer are refused, in an Upload buffer accepted.
#[test]
fn rays_indirect_refusals_leave_the_list_usable() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for device in debug_common::devices() {
        let backend = device.backend();
        if !device.capabilities().raytracing_pipeline {
            assert!(matches!(device.create_raytracer(&shaders::hlsl(COVER_LIBRARY, "", "lib_6_3"), RayTracerDesc::default()), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        }
        if !rays_indirect_ready(&device) {
            continue;
        }
        let args = gpu_words(&device, &[2, 1, 1, 0, 0, 0, 0, 0]);
        let (cover, dims) = (gpu_words(&device, &[u32::MAX; 64]), gpu_words(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        let readback = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let other = Device::best(backend).unwrap();
        let foreign = gpu_words(&other, &[2, 1, 1]);
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 2, &[])), "{backend:?}: unaligned");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 32 - 8, &[])), "{backend:?}: too small");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, u64::MAX - 3, &[])), "{backend:?}: overflow");
        assert!(value(list.dispatch_rays_indirect(&rt, &texture, 0, &[])), "{backend:?}: texture");
        assert!(value(list.dispatch_rays_indirect(&rt, &readback, 0, &[])), "{backend:?}: readback");
        assert!(value(list.dispatch_rays_indirect(&rt, &foreign, 0, &[])), "{backend:?}: another device");
        assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[0; 4])), "{backend:?}: push larger than push_size");
        if device.capabilities().sparse {
            let sparse = device.create_buffer(BufferDesc { size: 64 * 1024, sparse: true, ..Default::default() }).unwrap();
            assert!(value(list.dispatch_rays_indirect(&rt, &sparse, 0, &[])), "{backend:?}: sparse");
        }
        if device.capabilities().rasterizer {
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &texture, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            assert!(value(list.dispatch_rays_indirect(&rt, &args, 0, &[])), "{backend:?}: in a pass");
            list.end_render().unwrap();
        }
        // Upload arguments are accepted: 3 rays (cover 1..=3), then the Default ones' 2 rays
        // (dims 2, 1, 1), so the two dispatches leave different marks.
        let upload = upload_words(&device, &[3, 1, 1]);
        list.dispatch_rays_indirect(&rt, &upload, 0, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_words(&device, &cover), expected_cover(3, 64), "{backend:?}: the Upload dispatch");
        assert_eq!(read_words(&device, &dims), vec![2, 1, 1, u32::MAX], "{backend:?}: the Default dispatch");
        debug_common::clean(&device);
    }
}

// Bindless ray tracing: the TLAS and the output in slots (t0, u0), each instance's colour read
// by the closest hit shader from the texture its InstanceID picks in ResourceDescriptorHeap,
// the miss colour from a buffer there.
const BINDLESS_LIBRARY: &str = r#"
static const uint SLOTS = 8;
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
SamplerState point_clamp : register(s0);

struct Payload { float4 color; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = float3(0.25 + 50 * i, 5, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload p;
    p.color = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    result[i] = p.color;
}

[shader("miss")]
void miss(inout Payload p)
{
    StructuredBuffer<float4> sky = ResourceDescriptorHeap[SLOTS + 1];
    p.color = sky[0];
}

[shader("closesthit")]
void hit(inout Payload p, in BuiltInTriangleIntersectionAttributes a)
{
    Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(SLOTS + InstanceID())];
    p.color = t.SampleLevel(point_clamp, float2(0.5, 0.5), 0);
}
"#;

#[test]
fn bindless_ray_tracing_pipeline() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for device in debug_common::devices() {
        let backend = device.backend();
        let caps = device.capabilities();
        if !caps.raytracing_pipeline || !caps.bindless {
            eprintln!("{}: no bindless ray tracing pipelines, skipping", backend.name());
            continue;
        }
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        // Instances 2 and 3 at x = 0 and x = 50; the ray at x = 100 misses.
        let tlas = device.create_tlas(2).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 2), TlasInstance::new(&blas, far, 3)]).unwrap();
        let texture = |rgba: [u8; 4]| {
            let t = device.create_texture(TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM)).unwrap();
            let up = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
            up.upload(&rgba, 0).unwrap();
            up.copy_to(&t, &CopyRegion::default()).unwrap();
            t
        };
        let (red, blue) = (texture([255, 0, 0, 255]), texture([0, 0, 255, 255]));
        let sky = debug_common::gpu_buffer(&device, &floats(&[0.0, 1.0, 0.0, 1.0]), 16);
        let out = device.create_buffer(BufferDesc { size: 48, stride: 16, ..Default::default() }).unwrap();
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let created = device.create_raytracer(
            &shaders::hlsl(BINDLESS_LIBRARY, "", "lib_6_6"),
            RayTracerDesc {
                raygen: "raygen",
                miss: &["miss"],
                hit_groups: &[HitGroup::closest_hit("hit")],
                max_payload_size: 16,
                srv: &[tlas.resource(), &sky, &red],
                uav: &[&out],
                samplers: &[&sampler],
                bindless: 8,
                ..Default::default()
            },
        );
        let rt = match created {
            Err(Error::Unsupported(m)) => {
                eprintln!("{}: {m}", backend.name());
                continue;
            }
            other => other.unwrap(),
        };
        // SRV 3 bound after creation.
        rt.bind_srv(3, &blue).unwrap();
        assert!(rt.bind_srv(8, &blue).is_err(), "{}", backend.name());
        rt.dispatch_rays(3, 1, 1, &[]).unwrap();
        let r: Vec<f32> = read_bytes(&device, &out).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        if backend == BackendKind::D3D12 && !device.info().is_hardware && r == [0.0; 12] {
            // Windows' WARP (10.0.26100.10248) reads `ResourceDescriptorHeap` as zeros in miss and
            // closest hit shaders, though not in the ray generation shader of the same dispatch,
            // and it reads the same views from registers in all of them. Fixed in the
            // Microsoft.Direct3D.WARP package (1.0.23), whose colours are compared.
            eprintln!("{}: this WARP reads the heap as zeros in miss and hit shaders, colours not compared", backend.name());
        } else {
            assert_eq!(r, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], "{}", backend.name());
        }
        // More initial SRVs than slots are refused.
        let many: Vec<&Resource> = (0..9).map(|_| &sky as &Resource).collect();
        let refused = device.create_raytracer(
            &shaders::hlsl(BINDLESS_LIBRARY, "", "lib_6_6"),
            RayTracerDesc { raygen: "raygen", miss: &["miss"], hit_groups: &[HitGroup::closest_hit("hit")], srv: &many, uav: &[&out], samplers: &[&sampler], bindless: 8, ..Default::default() },
        );
        assert!(matches!(refused, Err(Error::Value(_))), "{}", backend.name());
        if backend == BackendKind::Metal {
            // Metal's heap ray tracers hold the dispatch size at the last CBV index: b7 is refused.
            let library = BINDLESS_LIBRARY.replace("SamplerState point_clamp : register(s0);", "SamplerState point_clamp : register(s0);
cbuffer extra : register(b7) { float4 tint; };").replace("p.color = sky[0];", "p.color = sky[0] * tint;");
            let c = device.create_raytracer(
                &shaders::hlsl(library, "", "lib_6_6"),
                RayTracerDesc { raygen: "raygen", miss: &["miss"], hit_groups: &[HitGroup::closest_hit("hit")], max_payload_size: 16, srv: &[tlas.resource(), &sky, &red], uav: &[&out], samplers: &[&sampler], bindless: 8, ..Default::default() },
            );
            assert!(matches!(&c, Err(Error::Shader { message, .. }) if message.contains("b0 to b6")), "Metal: {:?}", c.err());
        }
        debug_common::clean(&device);
    }
}
