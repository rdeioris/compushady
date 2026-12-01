//! Inline ray tracing (BLAS/TLAS + RayQuery) on every backend that supports it.
use compushady::*;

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
    for backend in BackendKind::available() {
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
    for backend in BackendKind::available() {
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
    for backend in BackendKind::available() {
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
    for backend in BackendKind::available() {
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

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:
{reports:#?}", device.backend());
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
    // Spec §6: tests that dispatch honour COMPUSHADY_TEST_BACKEND (the older tests here don't).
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
        clean(&device);
    }
}
