//! Shader Execution Reordering's hit objects, `dx::HitObject`: a library tracing with them draws
//! exactly what the same library draws with `TraceRay`, on every device with ray tracing
//! pipelines. `Capabilities::hit_objects` says whether they are the device's own;
//! `COMPUSHADY_NO_HIT_OBJECTS=1` tests the fallback on a device that has them, and
//! `COMPUSHADY_VULKAN_NV_REORDER=1` NVIDIA's older extension.
mod accel_common;

use accel_common::*;
use compushady::*;

/// One ray straight down per pixel, and one slanted (another payload type). Defines:
/// - `HIT_OBJECTS`: traced into hit objects, both alive at once, instead of with TraceRay;
/// - `QUERIES`: what the first ray hit is read from its hit object instead of from the payload.
const LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);

struct Payload
{
    float3 color;
    float t;
    uint instance, id, geometry, primitive, kind;
    uint holes;
};
struct Slanted { float3 color; float holes; };
struct Sphere { float3 normal; };

// DXC asks for the Vulkan memory model, which compushady does not enable, when a library has both
// an intersection shader and RayTCurrent(): the distance is compared without ANY_HIT.
#ifdef ANY_HIT
#define HIT_T 1
#else
#define HIT_T RayTCurrent()
#endif

float3 shade(float2 b)
{
    return float3(b, InstanceIndex() * 100 + InstanceID() + GeometryIndex() * 10 + PrimitiveIndex());
}

[shader("raygeneration")]
void raygen()
{
    uint2 pixel = DispatchRaysIndex().xy;
    uint i = pixel.y * DispatchRaysDimensions().x + pixel.x;
    RayDesc ray;
    // precise: the same rays, to the bit, in every variant of this shader.
    precise float3 origin = float3((pixel + 0.5) / DispatchRaysDimensions().xy * float2(10, 2), 10).xzy;
    precise float mirrored = 10 - origin.x;
    precise float3 slant = normalize(float3(0.1, -1, 0.05));
    ray.Origin = origin;
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0.5;
    ray.TMax = 100;
    RayDesc other = ray;
    other.Origin.x = mirrored;
    other.Direction = slant;
    Payload p = (Payload)0;
    Slanted q = (Slanted)0;
#ifdef HIT_OBJECTS
    dx::HitObject first = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
#ifndef QUERIES
    // Between the trace and the shader: kept in the payload.
    p.t = 1000;
#endif
    dx::HitObject second = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 5, 1, 1, other, q);
    dx::MaybeReorderThread(second);
    dx::HitObject::Invoke(second, q);
    dx::MaybeReorderThread(first, i & 3, 2);
    dx::HitObject::Invoke(first, p);
#ifdef QUERIES
    p.t = first.GetRayTCurrent();
    p.instance = first.GetInstanceIndex();
    p.id = first.GetInstanceID();
    p.geometry = first.GetGeometryIndex();
    p.primitive = first.GetPrimitiveIndex();
    p.kind = first.GetHitKind();
    if (first.IsHit() == first.IsMiss() || first.IsMiss() != (p.t == 100))
        p.t = -1;
#ifdef ANY_HIT
    if (first.IsHit() && p.t > 0)
        p.t = 1;
#endif
    if (first.GetRayTMin() != 0.5 || first.GetRayFlags() != RAY_FLAG_NONE || any(first.GetWorldRayOrigin() != ray.Origin) || any(first.GetWorldRayDirection() != ray.Direction))
        p.t = -2;
#endif
#else
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 5, 1, 1, other, q);
#endif
    result[i * 4] = float4(p.color, p.t);
    result[i * 4 + 1] = float4(p.instance, p.id, p.geometry, p.primitive);
    result[i * 4 + 2] = float4(p.kind, p.holes, q.holes, i);
    result[i * 4 + 3] = float4(q.color, 1);
}

void record(inout Payload p)
{
    p.t = HIT_T;
    p.instance = InstanceIndex();
    p.id = InstanceID();
    p.geometry = GeometryIndex();
    p.primitive = PrimitiveIndex();
    p.kind = HitKind();
}

[shader("miss")] void miss(inout Payload p) { p.color = float3(-1, -2, -3); p.t = 100; }
[shader("closesthit")] void red(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.color = shade(a.barycentrics); record(p); }
[shader("closesthit")] void green(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.color = -shade(a.barycentrics); record(p); }
[shader("closesthit")] void ball(inout Payload p, Sphere s) { p.color = s.normal; record(p); }

[shader("miss")] void slanted_miss(inout Slanted p) { p.color = float3(-4, -5, -6); }
[shader("closesthit")] void slanted_hit(inout Slanted p, BuiltInTriangleIntersectionAttributes a) { p.color = shade(a.barycentrics) * 2; }
[shader("closesthit")] void slanted_ball(inout Slanted p, Sphere s) { p.color = s.normal * 2; }

// Holes, counted: an any hit shader run twice for a ray would show.
bool hole(float2 b) { return frac(b.x * 4) > 0.5; }
[shader("anyhit")] void holes(inout Payload p, BuiltInTriangleIntersectionAttributes a) { if (hole(a.barycentrics)) { p.holes++; IgnoreHit(); } }
[shader("anyhit")] void slanted_holes(inout Slanted p, BuiltInTriangleIntersectionAttributes a) { if (hole(a.barycentrics)) { p.holes++; IgnoreHit(); } }

#ifdef ANY_HIT // Metal compiles no intersection shader that the pipeline leaves out.
[shader("intersection")]
void sphere()
{
    float3 o = ObjectRayOrigin(), d = ObjectRayDirection();
    float b = dot(o, d), c = dot(o, o) - 1, a = dot(d, d), k = b * b - a * c;
    if (k < 0)
        return;
    float t = (-b - sqrt(k)) / a;
    Sphere s;
    s.normal = o + d * t;
    ReportHit(t, 5, s);
}
#endif
"#;

const WIDTH: u32 = 160;
const HEIGHT: u32 = 32;

struct Scene {
    tlas: Tlas,
    _blases: Vec<Blas>,
}

/// Along x, two units each: squares of two geometries (red), the same again (green), a square
/// with holes above a red one, spheres (or nothing), nothing.
fn scene(device: &Device, spheres: bool) -> Scene {
    let square = |x: f32, y: f32| [x, y, 0.0, x + 1.0, y, 0.0, x, y, 2.0, x + 1.0, y, 0.0, x + 1.0, y, 2.0, x, y, 2.0];
    let vertices = gpu_buffer(device, &bytes(&[square(0.0, 0.0), square(1.0, 1.0)].concat()), 0);
    let boxes = gpu_buffer(device, &bytes(&[-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0]), 0);
    let flags = |opaque| GeometryFlags { opaque, no_duplicate_any_hit: true };
    let triangles = |opaque| GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 6, index_format: None, max_indices: 0, flags: flags(opaque) };
    let geometry = |k: u64| BlasGeometry::Triangles { vertices: &vertices, vertex_offset: k * 72, vertex_stride: 12, vertex_count: 6, indices: None, index_offset: 0, index_count: 0 };
    let blas = |geometry: &[GeometryDesc]| device.create_blas_with(&BlasDesc { geometry, flags: AccelFlags::default() }).unwrap();
    let solid = blas(&[triangles(true), triangles(true)]);
    let holes = blas(&[triangles(false), triangles(false)]);
    let ball = blas(&[GeometryDesc::Aabbs { max_count: 1, flags: flags(true) }]);
    let at = |x: f32, y: f32, z: f32| [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z]];
    // Ids and hit groups unlike the instance indices.
    let instance = |blas, transform, id, hit_group| TlasInstance { hit_group, ..TlasInstance::new(blas, transform, id) };
    let mut instances = vec![
        instance(&solid, at(4.0, 0.0, 0.0), 77, 0),
        instance(&solid, at(0.0, 0.0, 0.0), 55, 0),
        instance(&holes, at(4.0, 3.0, 0.0), 33, 2),
        instance(&solid, at(2.0, 0.0, 0.0), 11, 1),
    ];
    if spheres {
        instances.push(instance(&ball, at(7.0, 1.0, 1.0), 99, 4));
    }
    let tlas = device.create_tlas(8).unwrap();
    let mut list = device.create_command_list().unwrap();
    for b in [&solid, &holes] {
        list.build_blas(b, &[geometry(0), geometry(1)], BuildMode::Build).unwrap();
    }
    list.build_blas(&ball, &[BlasGeometry::Aabbs { aabbs: &boxes, offset: 0, stride: 24, count: 1 }], BuildMode::Build).unwrap();
    list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
    Scene { tlas, _blases: vec![solid, holes, ball] }
}

/// Hit groups 0..5 of the first ray, 5..10 of the second. Instance hit group + geometry: red,
/// green, and from 2 on the squares with holes.
fn hit_groups(any_hit: bool) -> Vec<HitGroup<'static>> {
    let holes = |closest, any| HitGroup { any_hit: any_hit.then_some(any), ..HitGroup::closest_hit(closest) };
    let ball = |closest| if any_hit { HitGroup { intersection: Some("sphere"), ..HitGroup::closest_hit(closest) } } else { HitGroup::closest_hit("red") };
    let slanted_ball = if any_hit { ball("slanted_ball") } else { HitGroup::closest_hit("slanted_hit") };
    vec![
        HitGroup::closest_hit("red"),
        HitGroup::closest_hit("green"),
        holes("green", "holes"),
        holes("red", "holes"),
        ball("ball"),
        HitGroup::closest_hit("slanted_hit"),
        HitGroup::closest_hit("slanted_hit"),
        holes("slanted_hit", "slanted_holes"),
        holes("slanted_hit", "slanted_holes"),
        slanted_ball,
    ]
}

fn draw(device: &Device, scene: &Scene, defines: &str, any_hit: bool) -> Result<Vec<f32>> {
    let out = device.create_buffer(BufferDesc { size: (WIDTH * HEIGHT) as u64 * 64, stride: 16, ..Default::default() })?;
    // lib_6_5: GeometryIndex(). Where hit objects need more, compushady raises it.
    let any = if any_hit { "#define ANY_HIT\n" } else { "" };
    let library = shaders::hlsl(format!("{any}{defines}{LIBRARY}"), "", "lib_6_5");
    let rt = device.create_raytracer(
        &library,
        RayTracerDesc {
            raygen: "raygen",
            miss: &["miss", "slanted_miss"],
            hit_groups: &hit_groups(any_hit),
            max_payload_size: 40,
            max_attribute_size: 12,
            srv: &[scene.tlas.resource()],
            uav: &[&out],
            ..Default::default()
        },
    )?;
    rt.dispatch_rays(WIDTH, HEIGHT, 1, &[])?;
    Ok(floats_of(device, &out))
}

fn pipeline_devices() -> Vec<Device> {
    let devices: Vec<Device> = rt_devices().into_iter().filter(|d| d.capabilities().raytracing_pipeline).collect();
    for d in &devices {
        let c = d.capabilities();
        println!("{:?} {}: hit objects: {}, reorders: {}", d.backend(), d.info().name, c.hit_objects, c.shader_execution_reordering);
    }
    devices
}

/// The same bits, but Metal's emulation compiles two different shaders (fast math).
fn assert_same(device: &Device, got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.chunks(16).zip(want.chunks(16)).enumerate() {
        let what = format!("{:?}, {what}: pixel ({}, {})", device.backend(), i as u32 % WIDTH, i as u32 / WIDTH);
        if device.backend() == BackendKind::Metal { assert_close(g, w, &what) } else { assert_eq!(g, w, "{what}") }
    }
}

/// What the picture must have in it for the comparison to mean something.
fn check_contents(pixels: &[f32], any_hit: bool) {
    let count = |f: &dyn Fn(&[f32]) -> bool| pixels.chunks(16).filter(|p| f(p)).count();
    // Without any hit shaders the squares with holes have none, and cover instance 0.
    for instance in if any_hit { 0..4 } else { 1..4 } {
        assert!(count(&|p| p[3] < 100.0 && p[4] == instance as f32) > 100, "instance {instance}");
    }
    assert!(count(&|p| p[2] == -3.0) > 100 && count(&|p| p[14] == -6.0) > 100, "misses");
    assert!(count(&|p| p[6] == 1.0) > 100 && count(&|p| p[7] == 1.0) > 100, "geometries and primitives");
    if any_hit {
        assert!(count(&|p| p[4] == 4.0 && p[8] == 5.0) > 100, "spheres");
        assert!(count(&|p| p[9] == 1.0) > 100 && count(&|p| p[10] == 1.0) > 100, "holes");
    }
}

#[test]
fn hit_objects_draw_what_trace_ray_draws() {
    for device in pipeline_devices() {
        let scene = scene(&device, true);
        let plain = draw(&device, &scene, "", true).unwrap();
        check_contents(&plain, true);
        let hits = draw(&device, &scene, "#define HIT_OBJECTS\n", true).unwrap();
        assert_same(&device, &hits, &plain, "hit objects");
        clean(&device);
    }
}

#[test]
fn queries_say_what_was_hit() {
    for device in pipeline_devices() {
        // Without any hit and intersection shaders every device answers.
        let bare = scene(&device, false);
        let plain = draw(&device, &bare, "", false).unwrap();
        check_contents(&plain, false);
        let hits = draw(&device, &bare, "#define HIT_OBJECTS\n#define QUERIES\n", false).unwrap();
        assert_same(&device, &hits, &plain, "queries");

        // With them, the device's hit objects do (and Metal's emulation); a ray query cannot.
        let full = scene(&device, true);
        let hits = draw(&device, &full, "#define HIT_OBJECTS\n#define QUERIES\n", true);
        if device.capabilities().hit_objects || device.backend() == BackendKind::Metal {
            assert_same(&device, &hits.unwrap(), &draw(&device, &full, "", true).unwrap(), "queries with any hit shaders");
        } else {
            assert!(matches!(&hits, Err(Error::Unsupported(m)) if m.contains("Capabilities::hit_objects")), "{:?}", hits.err());
        }
        clean(&device);
    }
}
