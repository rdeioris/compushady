//! Acceleration structures on command lists (spec 2026-11-28-ray-tracing-design §7).
mod accel_common;

use accel_common::*;
use compushady::*;

/// One ray per thread, straight down from (x, 10, z) of `origins[i]`. Writes t (or -1), the
/// primitive index, the instance id and the committed front face (1 or 0), then the committed
/// barycentrics. `CULL` is the ray flag; with `ODD` only odd non-opaque candidates are committed.
/// `MASK` is the ray's instance mask.
const QUERY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float2> origins : register(t1);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(origins[id.x].x, 10, origins[id.x].y);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, CULL, MASK, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && (ODD == 0 || (q.CandidatePrimitiveIndex() & 1) == 1))
            q.CommitNonOpaqueTriangleHit();
    }
    result[id.x * 2 + 1] = float4(-1, -1, 0, 0);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        result[id.x * 2] = float4(q.CommittedRayT(), q.CommittedPrimitiveIndex(), q.CommittedInstanceID(), q.CommittedTriangleFrontFace() ? 1 : 0);
        result[id.x * 2 + 1] = float4(q.CommittedTriangleBarycentrics(), 0, 0);
    }
    else
        result[id.x * 2] = float4(-1, -1, -1, -1);
}
"#;

fn query_shader(cull: &str, odd: bool, mask: u8) -> Shader {
    let defines = vec![("CULL".to_string(), cull.to_string()), ("ODD".to_string(), if odd { "1" } else { "0" }.to_string()), ("MASK".to_string(), mask.to_string())];
    shaders::hlsl_with(QUERY, "main", "cs_6_5", shaders::CompileOptions { defines, ..Default::default() })
}

/// One ray per origin against `tlas`: [t, primitive, instance id, front face, barycentrics].
fn trace(device: &Device, tlas: &Tlas, origins: &[[f32; 2]], cull: &str, odd: bool) -> Vec<[f32; 6]> {
    trace_masked(device, tlas, origins, cull, odd, 0xff)
}

/// `trace` with the ray instance mask `mask`.
fn trace_masked(device: &Device, tlas: &Tlas, origins: &[[f32; 2]], cull: &str, odd: bool, mask: u8) -> Vec<[f32; 6]> {
    let o = gpu_buffer(device, &bytes(origins), 8);
    let out = device.create_buffer(BufferDesc { size: 32 * origins.len() as u64, stride: 16, ..Default::default() }).unwrap();
    let c = device.create_compute(&query_shader(cull, odd, mask), ComputeDesc { srv: &[tlas.resource(), &o], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(origins.len() as u32, 1, 1, &[]).unwrap();
    floats_of(device, &out).chunks(8).map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]]).collect()
}

/// A BLAS of one geometry and a TLAS of one identity instance (id 5), built in one list.
fn scene(device: &Device, desc: GeometryDesc, geometry: BlasGeometry<'_>, flags: InstanceFlags) -> (Blas, Tlas) {
    scene_with(device, desc, geometry, flags, AccelFlags::default())
}

/// `scene`, both structures created with `accel` flags.
fn scene_with(device: &Device, desc: GeometryDesc, geometry: BlasGeometry<'_>, flags: InstanceFlags, accel: AccelFlags) -> (Blas, Tlas) {
    let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: accel }).unwrap();
    let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: accel }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
    list.build_tlas(&tlas, &[TlasInstance { flags, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 5) }], BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
    (blas, tlas)
}

/// Half floats of the only values used here.
fn f16(v: f32) -> u16 {
    match v {
        0.0 => 0x0000,
        0.5 => 0x3800,
        1.0 => 0x3C00,
        _ => unreachable!(),
    }
}

fn snorm(v: f32) -> i16 {
    (v * 32767.0).round() as i16
}

/// Spec §7 test 2: the triangle (0, .5, 0) (1, .5, 0) (0, .5, 1) in each vertex format, with u32,
/// u16 and no indices; a ray down from y = 10 hits it at t = 9.5.
#[test]
fn vertex_and_index_formats() {
    let tri = [[0.0f32, 0.5, 0.0], [1.0, 0.5, 0.0], [0.0, 0.5, 1.0]];
    for device in rt_devices() {
        for vf in [VertexFormat::F32x3, VertexFormat::F16x4, VertexFormat::Snorm16x4] {
            let (data, stride): (Vec<u8>, u32) = match vf {
                VertexFormat::F32x3 => (bytes(&tri.concat()), 12),
                VertexFormat::F16x4 => (bytes(&tri.iter().flat_map(|p| [f16(p[0]), f16(p[1]), f16(p[2]), 0]).collect::<Vec<u16>>()), 8),
                VertexFormat::Snorm16x4 => (bytes(&tri.iter().flat_map(|p| [snorm(p[0]), snorm(p[1]), snorm(p[2]), 0]).collect::<Vec<i16>>()), 8),
            };
            let vertices = gpu_buffer(&device, &data, 0);
            // One unused index first: every indexed case has a non-zero index_offset.
            let u32s = gpu_buffer(&device, &bytes(&[0u32, 0, 1, 2]), 0);
            let u16s = gpu_buffer(&device, &bytes(&[0u16, 0, 1, 2]), 0);
            for index in [Some(IndexFormat::U32), Some(IndexFormat::U16), None] {
                let desc = GeometryDesc::Triangles { vertex_format: vf, max_vertices: 3, index_format: index, max_indices: 3, flags: GeometryFlags::default() };
                let (indices, index_offset) = match index {
                    Some(IndexFormat::U32) => (Some(&u32s), 4),
                    Some(IndexFormat::U16) => (Some(&u16s), 2),
                    None => (None, 0),
                };
                let geometry = BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: stride, vertex_count: 3, indices, index_offset, index_count: if indices.is_some() { 3 } else { 0 } };
                let (_blas, tlas) = scene(&device, desc, geometry, InstanceFlags::default());
                let r = trace(&device, &tlas, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0];
                // snorm 0.5 is 16384/32767: t is off by 1.5e-5
                let tolerance = if vf == VertexFormat::Snorm16x4 { 1e-3 } else { 1e-5 };
                assert!((r[0] - 9.5).abs() < tolerance, "{:?} {vf:?} {index:?}: {r:?}", device.backend());
                assert_eq!(r[2], 5.0, "{:?} {vf:?} {index:?}: instance id", device.backend());
                // x and z decoded, and the vertex order kept: (0.25, 0.25) weights v1 and v2
                assert_close(&r[4..6], &[0.25, 0.25], &format!("{:?} {vf:?} {index:?}: barycentrics", device.backend()));
            }
        }
        clean(&device);
    }
}

/// Rays straight down from (x, 10, z) of `origins[i]` against boxes. Each procedural candidate is
/// tested in the shader against the box the build should have read for it: the floats of `boxes`
/// from `FIRST` (the AABB offset under test, in floats), 6 per primitive. A hit commits at the
/// slab-entry t of the candidate's object-space ray. Writes [t, primitive, instance id] (-1 when
/// nothing is committed).
const BOX_QUERY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float2> origins : register(t1);
StructuredBuffer<float> boxes : register(t2);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(origins[id.x].x, 10, origins[id.x].y);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint b = FIRST + q.CandidatePrimitiveIndex() * 6;
            float3 lo = float3(boxes[b], boxes[b + 1], boxes[b + 2]);
            float3 hi = float3(boxes[b + 3], boxes[b + 4], boxes[b + 5]);
            float3 origin = q.CandidateObjectRayOrigin();
            float3 inv = 1.0 / q.CandidateObjectRayDirection();
            float3 t0 = (lo - origin) * inv;
            float3 t1 = (hi - origin) * inv;
            float3 near = min(t0, t1);
            float3 far = max(t0, t1);
            float enter = max(max(near.x, near.y), near.z);
            float leave = min(min(far.x, far.y), far.z);
            if (enter <= leave && enter >= 0 && (q.CommittedStatus() == COMMITTED_NOTHING || enter < q.CommittedRayT()))
                q.CommitProceduralPrimitiveHit(enter);
        }
    }
    if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT)
        result[id.x] = float4(q.CommittedRayT(), q.CommittedPrimitiveIndex(), q.CommittedInstanceID(), 0);
    else
        result[id.x] = float4(-1, -1, -1, -1);
}
"#;

/// `BOX_QUERY` on `tlas`, the boxes read from `boxes` at `offset` bytes: [t, primitive, id].
fn trace_boxes(device: &Device, tlas: &Tlas, boxes: &Buffer, offset: u64, origins: &[[f32; 2]]) -> Vec<[f32; 3]> {
    let o = gpu_buffer(device, &bytes(origins), 8);
    let out = device.create_buffer(BufferDesc { size: 16 * origins.len() as u64, stride: 16, ..Default::default() }).unwrap();
    let defines = vec![("FIRST".to_string(), (offset / 4).to_string())];
    let shader = shaders::hlsl_with(BOX_QUERY, "main", "cs_6_5", shaders::CompileOptions { defines, ..Default::default() });
    let c = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource(), &o, boxes], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(origins.len() as u32, 1, 1, &[]).unwrap();
    floats_of(device, &out).chunks(4).map(|c| [c[0], c[1], c[2]]).collect()
}

/// Non-zero vertex and AABB offsets (a whole stride, valid everywhere) select the geometry after
/// a decoy.
/// - Triangles: the ray over the real triangle hits at t = 9.5, the ray over the decoy misses.
/// - Boxes: the buffer holds a decoy D and then the real boxes A and B, of different heights, so
///   each gives its own entry t (D 7, A 9, B 8). The build reads 2 boxes from offset 24. The
///   shader tests each candidate against the box at the offset under test for its primitive, so
///   a box only commits at the t of the box the offset selects: rays over A and B must commit
///   (9, primitive 0) and (8, primitive 1). With a wrong offset of 0 the structure would hold D
///   and A: the ray over A would meet A as primitive 1, tested against B's bounds (no hit), and
///   the ray over B would find no box there. This rests on the structure culling a box the ray
///   does not reach in a 2-box BLAS, which every backend does (Metal reports every ray as a
///   candidate only for a lone box), not on asserting a miss.
/// Metal also refuses vertex and AABB offsets that are not multiples of their strides, and the
/// refused records leave the list usable.
#[test]
fn geometry_offsets() {
    for device in rt_devices() {
        let at = [[0.25f32, 0.25], [5.25, 5.25]];
        // the decoy triangle at x, z in [5, 6], then the real one at the origin
        let v = gpu_buffer(&device, &bytes(&[5.0f32, 0.5, 5.0, 6.0, 0.5, 5.0, 5.0, 0.5, 6.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0]), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let tri = |vertex_offset| BlasGeometry::Triangles { vertices: &v, vertex_offset, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
        let (_b, tlas) = scene(&device, desc, tri(36), InstanceFlags::default());
        let r = trace(&device, &tlas, &at, "RAY_FLAG_NONE", false);
        assert_close(&r[0][..2], &[9.5, 0.0], &format!("{:?}: vertex offset", device.backend()));
        assert_eq!(r[1][0], -1.0, "{:?}: vertex offset, decoy", device.backend());
        // D: x, z in [5, 6], y in [0, 3]; A: [0, 1]^3; B: x, z in [10, 11], y in [0, 2]
        let boxes = gpu_buffer(&device, &bytes(&[5.0f32, 0.0, 5.0, 6.0, 3.0, 6.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 10.0, 0.0, 10.0, 11.0, 2.0, 11.0]), 4);
        let box_desc = GeometryDesc::Aabbs { max_count: 2, flags: GeometryFlags::default() };
        let (_b, tlas) = scene(&device, box_desc, BlasGeometry::Aabbs { aabbs: &boxes, offset: 24, stride: 24, count: 2 }, InstanceFlags::default());
        let r = trace_boxes(&device, &tlas, &boxes, 24, &[[0.25, 0.25], [10.5, 10.5]]);
        assert_eq!(r, vec![[9.0, 0.0, 5.0], [8.0, 1.0, 5.0]], "{:?}: AABB offset", device.backend());
        if device.backend() == BackendKind::Metal {
            let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
            let mut list = device.create_command_list().unwrap();
            let r = list.build_blas(&blas, &[tri(4)], BuildMode::Build);
            assert!(matches!(r, Err(Error::Value(_))), "Metal: a vertex offset that is not a multiple of the stride: {:?}", r.err());
            let boxed = device.create_blas_with(&BlasDesc { geometry: &[box_desc], flags: AccelFlags::default() }).unwrap();
            let r = list.build_blas(&boxed, &[BlasGeometry::Aabbs { aabbs: &boxes, offset: 8, stride: 24, count: 1 }], BuildMode::Build);
            assert!(matches!(r, Err(Error::Value(_))), "Metal: an AABB offset that is not a multiple of the stride: {:?}", r.err());
            list.build_blas(&blas, &[tri(36)], BuildMode::Build).unwrap();
            device.submit(list).unwrap().wait().unwrap();
        }
        clean(&device);
    }
}

/// A tilted ray against a non-opaque triangle in a rotated, scaled instance. Writes the
/// candidate's object ray origin and direction, then the committed ones, then (t, primitive).
const OBJECT_RAY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(1.25, 10, 3.25);
    ray.Direction = float3(0.1, -1, 0.2);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    result[0] = -1;
    result[1] = -1;
    while (q.Proceed())
    {
        result[0] = float4(q.CandidateObjectRayOrigin(), 0);
        result[1] = float4(q.CandidateObjectRayDirection(), 0);
        q.CommitNonOpaqueTriangleHit();
    }
    result[2] = float4(q.CommittedObjectRayOrigin(), 0);
    result[3] = float4(q.CommittedObjectRayDirection(), 0);
    result[4] = float4(q.CommittedRayT(), q.CommittedPrimitiveIndex(), 0, 0);
}
"#;

/// Object-space ray origin and direction in ray queries, both read by one shader (NVIDIA's
/// compiler crashes on that without the Vulkan backend's rewrite of the direction), under an
/// instance transform that rotates, scales and moves: x' = 2z + 1, y' = 4y, z' = 3 - 2x. The
/// world ray (1.25, 10, 3.25) + t (0.1, -1, 0.2) is (-0.125, 2.5, 0.125) + t (-0.1, -0.25, 0.05)
/// in object space, and meets the triangle at y = 0.5 at t = 8.
#[test]
fn object_ray_in_ray_queries() {
    for device in rt_devices() {
        let v = gpu_buffer(&device, &bytes(&[-10.0f32, 0.5, -10.0, 30.0, 0.5, -10.0, -10.0, 0.5, 30.0]), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false } };
        let geometry = BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
        let transform = [[0.0, 0.0, 2.0, 1.0], [0.0, 4.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 3.0]];
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, transform, 5)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let out = device.create_buffer(BufferDesc { size: 80, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(OBJECT_RAY, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        let r = floats_of(&device, &out);
        let (origin, direction) = ([-0.125, 2.5, 0.125, 0.0], [-0.1, -0.25, 0.05, 0.0]);
        let what = |s: &str| format!("{:?}: {s}", device.backend());
        assert_close(&r[0..4], &origin, &what("candidate object ray origin"));
        assert_close(&r[4..8], &direction, &what("candidate object ray direction"));
        assert_close(&r[8..12], &origin, &what("committed object ray origin"));
        assert_close(&r[12..16], &direction, &what("committed object ray direction"));
        assert_close(&r[16..18], &[8.0, 0.0], &what("t and primitive"));
        clean(&device);
    }
}

/// The non-default description flags reach the device: fast build, updatable, and non-opaque
/// geometry without duplicate any-hit calls. A ray query still commits the triangle.
#[test]
fn description_flags() {
    for device in rt_devices() {
        let v = gpu_buffer(&device, &bytes(&[0.0f32, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0]), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags { opaque: false, no_duplicate_any_hit: true } };
        let geometry = BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
        let accel = AccelFlags { prefer: BuildPreference::FastBuild, allow_update: true, ..Default::default() };
        let (_b, tlas) = scene_with(&device, desc, geometry, InstanceFlags::default(), accel);
        let r = trace(&device, &tlas, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0];
        assert_close(&[r[0], r[1], r[2], r[4], r[5]], &[9.5, 0.0, 5.0, 0.25, 0.25], &format!("{:?}: fast build, updatable, no duplicate any-hit", device.backend()));
        clean(&device);
    }
}

/// A BLAS reports the memory reserved for its descriptions: nonzero, unchanged by a build, and
/// larger for room for more triangles.
#[test]
fn blas_size() {
    for device in rt_devices() {
        let name = format!("{:?}", device.backend());
        let small = device.create_blas_with(&BlasDesc { geometry: &[stack_desc(true)], flags: AccelFlags::default() }).unwrap();
        let before = small.size();
        assert!(before > 0, "{name}: an unbuilt BLAS has a size");
        let v = stack(&device);
        small.build(&[stack_geometry(&v)], BuildMode::Build).unwrap();
        assert_eq!(small.size(), before, "{name}: a build keeps the size");
        let big = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3 * 4096, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let big = device.create_blas_with(&BlasDesc { geometry: &[big], flags: AccelFlags::default() }).unwrap();
        assert!(big.size() > before, "{name}: 4096 triangles take more than 4 ({} vs {before})", big.size());
        clean(&device);
    }
}

/// Compacted copies are no larger, trace as their originals (which can go), and are neither built
/// nor compacted again.
#[test]
fn compacted_blases() {
    for device in rt_devices() {
        let name = format!("{:?}", device.backend());
        // A grid of 32 x 32 cells at y = height.
        let grid = |height: f32| -> Vec<f32> {
            let mut v = Vec::new();
            for (x, z) in (0..32).flat_map(|x| (0..32).map(move |z| (x as f32, z as f32))) {
                v.extend_from_slice(&[x, height, z, x + 1.0, height, z, x, height, z + 1.0, x + 1.0, height, z, x + 1.0, height, z + 1.0, x, height, z + 1.0]);
            }
            v
        };
        let n = 32 * 32 * 6;
        let (low, high) = (gpu_buffer(&device, &bytes(&grid(1.0)), 0), gpu_buffer(&device, &bytes(&grid(3.0)), 0));
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: n, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let geometry = |v| [BlasGeometry::Triangles { vertices: v, vertex_offset: 0, vertex_stride: 12, vertex_count: n, indices: None, index_offset: 0, index_count: 0 }];
        for frozen in [false, true] {
            let flags = AccelFlags { compact: true, frozen, ..Default::default() };
            let create = || device.create_blas_with(&BlasDesc { geometry: &[desc], flags }).unwrap();
            let (a, b) = (create(), create());
            assert!(matches!(device.compact_blases(&[&a]), Err(Error::Value(_))), "{name}: not built");
            let mut list = device.create_command_list().unwrap();
            list.build_blas(&a, &geometry(&low), BuildMode::Build).unwrap();
            list.build_blas(&b, &geometry(&high), BuildMode::Build).unwrap();
            device.submit(list).unwrap();
            let copies = device.compact_blases(&[&a, &b]).unwrap();
            println!("{name}: {} bytes, {} compacted", a.size(), copies[0].size());
            assert!(copies.iter().all(|c| c.size() > 0 && c.size() <= a.size()), "{name}: {} to {}", a.size(), copies[0].size());
            assert!(matches!(device.compact_blases(&[&copies[0]]), Err(Error::Value(_))), "{name}: compacted twice");
            assert!(matches!(copies[0].build(&geometry(&low), BuildMode::Build), Err(Error::Value(_))), "{name}: built again");
            drop((a, b));
            let tlas = device.create_tlas_with(&TlasDesc { max_instances: 2, flags: AccelFlags::default() }).unwrap();
            let mut shifted = TlasInstance::IDENTITY;
            shifted[0][3] = 100.0;
            tlas.build(&[TlasInstance::new(&copies[0], TlasInstance::IDENTITY, 5), TlasInstance::new(&copies[1], shifted, 6)]).unwrap();
            drop(copies);
            let r = trace(&device, &tlas, &[[0.25, 0.25], [31.25, 31.25], [100.25, 0.25], [50.0, 0.0]], "RAY_FLAG_NONE", false);
            let last = (32 * 32 * 2 - 2) as f32;
            for (r, want) in r.iter().zip([[9.0, 0.0, 5.0], [9.0, last, 5.0], [7.0, 0.0, 6.0], [-1.0, -1.0, -1.0]]) {
                assert_close(&r[..3], &want, &format!("{name}: frozen {frozen}"));
            }
        }
        let both = AccelFlags { compact: true, allow_update: true, ..Default::default() };
        assert!(matches!(device.create_blas_with(&BlasDesc { geometry: &[desc], flags: both }), Err(Error::Value(_))), "{name}: compact and updatable");
        let plain = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        plain.build(&geometry(&low), BuildMode::Build).unwrap();
        assert!(matches!(device.compact_blases(&[&plain]), Err(Error::Value(_))), "{name}: created without the flag");
        assert!(device.compact_blases(&[]).unwrap().is_empty());
        clean(&device);
    }
}

/// The scratch of finished builds is released once, and builds go on after it.
#[test]
fn trimmed_scratch() {
    for device in rt_devices() {
        let name = format!("{:?}", device.backend());
        assert_eq!(device.trim_scratch().unwrap(), 0, "{name}: nothing built yet");
        let v = stack(&device);
        for _ in 0..2 {
            let blas = device.create_blas_with(&BlasDesc { geometry: &[stack_desc(true)], flags: AccelFlags::default() }).unwrap();
            blas.build(&[stack_geometry(&v)], BuildMode::Build).unwrap();
            device.wait_idle().unwrap();
            assert!(device.trim_scratch().unwrap() > 0, "{name}: a build leaves scratch");
            assert_eq!(device.trim_scratch().unwrap(), 0, "{name}: released once");
            let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
            tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
            assert_close(&trace(&device, &tlas, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0][..1], &[6.0], &name);
            device.wait_idle().unwrap();
            device.trim_scratch().unwrap();
        }
        clean(&device);
    }
}

/// Four triangles stacked at y = 4, 3, 2, 1 (primitives 0 to 3), each covering x = z = 0.25.
fn stack(device: &Device) -> Buffer {
    let mut v = Vec::new();
    for y in [4.0f32, 3.0, 2.0, 1.0] {
        v.extend_from_slice(&[0.0, y, 0.0, 1.0, y, 0.0, 0.0, y, 1.0]);
    }
    gpu_buffer(device, &bytes(&v), 0)
}

fn stack_desc(opaque: bool) -> GeometryDesc {
    GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 12, index_format: None, max_indices: 0, flags: GeometryFlags { opaque, no_duplicate_any_hit: false } }
}

fn stack_geometry(vertices: &Buffer) -> BlasGeometry<'_> {
    BlasGeometry::Triangles { vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 12, indices: None, index_offset: 0, index_count: 0 }
}

/// Spec §7 test 3, ray query: opaque geometry commits the nearest triangle (primitive 0, t = 6);
/// non-opaque geometry committing only odd primitives gives primitive 1 (t = 7).
#[test]
fn opaque_flag_in_ray_queries() {
    for device in rt_devices() {
        let v = stack(&device);
        let (_b, opaque) = scene(&device, stack_desc(true), stack_geometry(&v), InstanceFlags::default());
        assert_close(&trace(&device, &opaque, &[[0.25, 0.25]], "RAY_FLAG_NONE", true)[0][..2], &[6.0, 0.0], &format!("{:?}: opaque", device.backend()));
        let (_b, non_opaque) = scene(&device, stack_desc(false), stack_geometry(&v), InstanceFlags::default());
        assert_close(&trace(&device, &non_opaque, &[[0.25, 0.25]], "RAY_FLAG_NONE", true)[0][..2], &[7.0, 1.0], &format!("{:?}: non-opaque", device.backend()));
        clean(&device);
    }
}

/// Any-hit ignores even primitives and counts its calls.
const ANY_HIT: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
RWStructuredBuffer<uint> calls : register(u1);

struct Payload { float t; float primitive; };

[shader("raygeneration")]
void raygen()
{
    RayDesc ray;
    ray.Origin = float3(0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload p;
    p.t = -1;
    p.primitive = -1;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    result[0] = p.t;
    result[1] = p.primitive;
}

[shader("miss")]
void miss(inout Payload p) { p.t = -1; }

[shader("anyhit")]
void any(inout Payload p, BuiltInTriangleIntersectionAttributes a)
{
    InterlockedAdd(calls[0], 1);
    if ((PrimitiveIndex() & 1) == 0)
        IgnoreHit();
}

[shader("closesthit")]
void closest(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.t = RayTCurrent(); p.primitive = PrimitiveIndex(); }
"#;

/// Run `ANY_HIT` on `tlas`: (t, primitive, any-hit calls).
fn any_hit_run(device: &Device, tlas: &Tlas) -> (f32, f32, u32) {
    let out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
    let calls = gpu_buffer(device, &bytes(&[0u32]), 4);
    let rt = device
        .create_raytracer(
            &shaders::hlsl(ANY_HIT, "", "lib_6_3"),
            RayTracerDesc {
                raygen: "raygen",
                miss: &["miss"],
                hit_groups: &[HitGroup { closest_hit: Some("closest"), any_hit: Some("any"), intersection: None }],
                srv: &[tlas.resource()],
                uav: &[&out, &calls],
                ..Default::default()
            },
        )
        .unwrap();
    rt.dispatch_rays(1, 1, 1, &[]).unwrap();
    let r = floats_of(device, &out);
    (r[0], r[1], u32::from_le_bytes(words_of(device, &calls)[0]))
}

/// Spec §7 tests 3 and 4, pipelines: any-hit runs on non-opaque geometry (ignoring even
/// primitives) and never on opaque geometry; instance flags override geometry flags.
#[test]
fn opaque_flag_in_ray_tracing_pipelines() {
    for device in rt_devices() {
        if !device.capabilities().raytracing_pipeline {
            println!("skipped: {:?} has no ray tracing pipelines", device.backend());
            continue;
        }
        let v = stack(&device);
        let (_b, opaque) = scene(&device, stack_desc(true), stack_geometry(&v), InstanceFlags::default());
        let (t, p, n) = any_hit_run(&device, &opaque);
        assert_close(&[t, p], &[6.0, 0.0], &format!("{:?}: opaque", device.backend()));
        assert_eq!(n, 0, "{:?}: any-hit on opaque geometry", device.backend());
        let (_b, non_opaque) = scene(&device, stack_desc(false), stack_geometry(&v), InstanceFlags::default());
        let (t, p, n) = any_hit_run(&device, &non_opaque);
        assert_close(&[t, p], &[7.0, 1.0], &format!("{:?}: non-opaque", device.backend()));
        // primitives 0 and 1 at least; the rest depends on the traversal order
        assert!(n >= 2, "{:?}: any-hit ran {n} times", device.backend());
        let (_b, forced) = scene(&device, stack_desc(false), stack_geometry(&v), InstanceFlags { force_opaque: true, ..Default::default() });
        let (t, p, n) = any_hit_run(&device, &forced);
        assert_close(&[t, p], &[6.0, 0.0], &format!("{:?}: force_opaque", device.backend()));
        assert_eq!(n, 0, "{:?}: any-hit with force_opaque", device.backend());
        let (_b, forced) = scene(&device, stack_desc(true), stack_geometry(&v), InstanceFlags { force_non_opaque: true, ..Default::default() });
        let (t, p, n) = any_hit_run(&device, &forced);
        assert_close(&[t, p], &[7.0, 1.0], &format!("{:?}: force_non_opaque", device.backend()));
        assert!(n >= 2, "{:?}: force_non_opaque any-hit ran {n} times", device.backend());
        clean(&device);
    }
}

/// Spec §7 test 4, facing. W0 is (0,0,0) (1,0,0) (0,0,1); W1 swaps its last two vertices. Seen
/// from above, the API's default front face makes exactly one of them front-facing. `W1_FRONT`
/// says which: D3D12, the reference, decides it once (Step 14), and every backend must agree.
const W1_FRONT: bool = true;

#[test]
fn instance_flags() {
    for device in rt_devices() {
        let w0 = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let w1 = [w0[0], w0[2], w0[1]];
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let at = [[0.25f32, 0.25]];
        let cull = "RAY_FLAG_CULL_BACK_FACING_TRIANGLES";
        for (name, tri, front) in [("w0", w0, !W1_FRONT), ("w1", w1, W1_FRONT)] {
            let v = gpu_buffer(&device, &bytes(&tri.concat()), 0);
            let g = || BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
            let (_b, plain) = scene(&device, desc, g(), InstanceFlags::default());
            assert_eq!(trace(&device, &plain, &at, "RAY_FLAG_NONE", false)[0][3] == 1.0, front, "{:?} {name}: reported facing", device.backend());
            // back-face culling follows the reported facing
            assert_eq!(trace(&device, &plain, &at, cull, false)[0][0] == -1.0, !front, "{:?} {name}: culling", device.backend());
            // no_cull keeps the triangle whatever its facing
            let (_b, kept) = scene(&device, desc, g(), InstanceFlags { no_cull: true, ..Default::default() });
            assert_close(&trace(&device, &kept, &at, cull, false)[0][..1], &[10.0], &format!("{:?} {name}: no_cull", device.backend()));
            // front_ccw flips the facing, and with it what is culled
            let (_b, flipped) = scene(&device, desc, g(), InstanceFlags { front_ccw: true, ..Default::default() });
            assert_eq!(trace(&device, &flipped, &at, "RAY_FLAG_NONE", false)[0][3] == 1.0, !front, "{:?} {name}: front_ccw facing", device.backend());
            assert_eq!(trace(&device, &flipped, &at, cull, false)[0][0] == -1.0, front, "{:?} {name}: front_ccw culling", device.backend());
        }
        // both forcing flags: an error at record time
        let v = gpu_buffer(&device, &bytes(&w0.concat()), 0);
        let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let both = InstanceFlags { force_opaque: true, force_non_opaque: true, ..Default::default() };
        let mut list = device.create_command_list().unwrap();
        let r = list.build_tlas(&tlas, &[TlasInstance { flags: both, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0) }], BuildMode::Build);
        assert!(matches!(r, Err(Error::Value(_))), "{:?}: both forcing flags", device.backend());
        clean(&device);
    }
}

/// Spec §3.2 validation, at record time and at submit.
#[test]
fn build_validation() {
    for device in rt_devices() {
        let v = gpu_buffer(&device, &bytes(&[0.0f32; 18]), 0);
        let i = gpu_buffer(&device, &bytes(&[0u32, 1, 2, 0, 1, 2]), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: Some(IndexFormat::U32), max_indices: 3, flags: GeometryFlags::default() };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        let tri = |vertex_count, indices, index_offset, index_count| BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count, indices, index_offset, index_count };
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.build_blas(&blas, &[tri(4, Some(&i), 0, 3)], BuildMode::Build)), "too many vertices");
        assert!(value(list.build_blas(&blas, &[tri(3, Some(&i), 0, 6)], BuildMode::Build)), "too many indices");
        assert!(value(list.build_blas(&blas, &[tri(3, None, 0, 0)], BuildMode::Build)), "indices missing");
        assert!(value(list.build_blas(&blas, &[tri(3, Some(&i), 2, 3)], BuildMode::Build)), "index offset unaligned");
        assert!(value(list.build_blas(&blas, &[], BuildMode::Build)), "geometry count");
        assert!(value(list.build_blas(&blas, &[BlasGeometry::Aabbs { aabbs: &v, offset: 0, stride: 24, count: 1 }], BuildMode::Build)), "geometry kind");
        assert!(value(device.create_blas_with(&BlasDesc { geometry: &[], flags: AccelFlags::default() }).map(|_| ())), "no geometry");
        // a refused record leaves the list usable
        list.build_blas(&blas, &[tri(3, Some(&i), 12, 3)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // a TLAS over a BLAS that nothing built: an error at submit
        let unbuilt = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&unbuilt, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{:?}: unbuilt BLAS", device.backend());
        // built later in the same list comes too late
        let mut list = device.create_command_list().unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&unbuilt, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        list.build_blas(&unbuilt, &[tri(3, Some(&i), 0, 3)], BuildMode::Build).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{:?}: BLAS built after the TLAS", device.backend());
        // `blas` was built without allow_update
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_blas(&blas, &[tri(3, Some(&i), 0, 3)], BuildMode::Update), Err(Error::Value(_))));
        clean(&device);
    }
}

#[test]
fn batched_builds() {
    const COUNT: u32 = 100;
    for device in rt_devices() {
        let (v, i) = batch_buffers(&device, COUNT);
        let blases: Vec<Blas> = (0..COUNT).map(|_| device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap()).collect();
        let tlas = device.create_tlas(COUNT).unwrap();
        let mut list = device.create_command_list().unwrap();
        for (k, b) in blases.iter().enumerate() {
            list.build_blas(b, &[batch_geometry(&v, &i, k as u32)], BuildMode::Build).unwrap();
        }
        let after_blases = list.barrier_count();
        let instances: Vec<TlasInstance> = blases.iter().enumerate().map(|(k, b)| TlasInstance::new(b, TlasInstance::IDENTITY, 1000 + k as u32)).collect();
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        let after_tlas = list.barrier_count();
        let build_calls = list.build_call_count();
        device.submit(list).unwrap().wait().unwrap();
        check_batch(&device, &tlas, COUNT);
        if device.backend() == BackendKind::Vulkan {
            // the 100 BLAS builds flushed as one call when the TLAS build needed them
            assert_eq!(build_calls, 1, "vulkan: {COUNT} independent BLAS builds in one call");
        }
        assert_eq!(after_blases, 0, "{:?}: barriers between independent BLAS builds", device.backend());
        // D3D12 and Vulkan: one barrier; Metal: one encoder boundary.
        assert_eq!(after_tlas, 1, "{:?}: barriers before the TLAS build", device.backend());
        clean(&device);
    }
}

/// Ray queries report each instance's id and hit group offset (`InstanceID()`,
/// `InstanceContributionToHitGroupIndex()`), candidate and committed: two instances of one
/// non-opaque triangle, (id 0x123456, offset 7) at x = 0 and (id 3, offset 0) at x = 2. On Metal
/// both share the TLAS user ID (`msl_user_ids`).
#[test]
fn hit_group_offset_in_ray_queries() {
    const SHADER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> result : register(u0);
[numthreads(2, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(2 * id.x + 0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    result[id.x * 4] = 0xdead;
    result[id.x * 4 + 1] = 0xdead;
    while (q.Proceed())
    {
        result[id.x * 4] = q.CandidateInstanceID();
        result[id.x * 4 + 1] = q.CandidateInstanceContributionToHitGroupIndex();
        q.CommitNonOpaqueTriangleHit();
    }
    result[id.x * 4 + 2] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedInstanceID() : 0xdead;
    result[id.x * 4 + 3] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedInstanceContributionToHitGroupIndex() : 0xdead;
}
"#;
    for device in rt_devices() {
        let v = gpu_buffer(&device, &tri_at(0.0, 0.0), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false } };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }).unwrap();
        let tlas = device.create_tlas(2).unwrap();
        let right = [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&blas, &[BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }], BuildMode::Build).unwrap();
        let instances = [TlasInstance { hit_group: 7, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0x12_3456) }, TlasInstance::new(&blas, right, 3)];
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let out = device.create_buffer(BufferDesc { size: 32, stride: 4, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(SHADER, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        let got: Vec<u32> = words_of(&device, &out).into_iter().map(u32::from_le_bytes).collect();
        assert_eq!(got, [0x12_3456, 7, 0x12_3456, 7, 3, 0, 3, 0], "{:?}", device.backend());
        clean(&device);
    }
}

/// A triangle at height `y` from (x, z) = (`x`, 0), one unit wide and deep.
fn tri_at(x: f32, y: f32) -> Vec<u8> {
    bytes(&[x, y, 0.0, x + 1.0, y, 0.0, x, y, 1.0])
}

/// Spec §7 test 5: a BLAS whose vertices moved is updated, then a TLAS whose instance moved up
/// by 2; rays down from y = 10 see each move.
#[test]
fn updates() {
    for device in rt_devices() {
        let updatable = AccelFlags { allow_update: true, ..Default::default() };
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 6, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let v = gpu_buffer(&device, &tri_at(0.0, 0.0), 0);
        let geometry = |count| BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: count, indices: None, index_offset: 0, index_count: 0 };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: updatable }).unwrap();
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 2, flags: updatable }).unwrap();
        let staging = |data: &[u8]| {
            let b = device.create_buffer(BufferDesc { size: 36, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
            b.upload(data, 0).unwrap();
            b
        };
        let (at, moved) = ([[0.25f32, 0.25]], [[5.25f32, 0.25]]);
        // an update before any build
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_blas(&blas, &[geometry(3)], BuildMode::Update), Err(Error::Value(_))), "{:?}: update before a build", device.backend());
        // a build at y = 0, then the vertices move up by 1 and an update in the same list (both
        // allowed): the TLAS built after it sees y = 1 (t = 9), the build alone y = 0 (t = 10)
        let up_one = staging(&tri_at(0.0, 1.0));
        list.build_blas(&blas, &[geometry(3)], BuildMode::Build).unwrap();
        list.copy(&up_one, &v, &CopyRegion::default()).unwrap();
        list.build_blas(&blas, &[geometry(3)], BuildMode::Update).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 1)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_close(&trace(&device, &tlas, &at, "RAY_FLAG_NONE", false)[0][..1], &[9.0], &format!("{:?}: built, then updated", device.backend()));
        // the vertices move 5 along x: BLAS update, then TLAS update; a ray at the new place
        // hits only through the TLAS's refitted bounds
        let aside = staging(&tri_at(5.0, 1.0));
        let mut list = device.create_command_list().unwrap();
        list.copy(&aside, &v, &CopyRegion::default()).unwrap();
        list.build_blas(&blas, &[geometry(3)], BuildMode::Update).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 1)], BuildMode::Update).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_close(&trace(&device, &tlas, &moved, "RAY_FLAG_NONE", false)[0][..1], &[9.0], &format!("{:?}: BLAS and TLAS update, new place", device.backend()));
        assert_eq!(trace(&device, &tlas, &at, "RAY_FLAG_NONE", false)[0][0], -1.0, "{:?}: BLAS and TLAS update, old place", device.backend());
        // the instance moves up by 2
        let up = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.update(&[TlasInstance::new(&blas, up, 1)]).unwrap();
        assert_close(&trace(&device, &tlas, &moved, "RAY_FLAG_NONE", false)[0][..1], &[7.0], &format!("{:?}: TLAS update", device.backend()));
        assert_close(&trace_masked(&device, &tlas, &moved, "RAY_FLAG_NONE", false, 0xf0)[0][..1], &[7.0], &format!("{:?}: instance mask 0xff, ray mask 0xf0", device.backend()));
        // errors: other counts, other BLAS, other instance count, other flags
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.build_blas(&blas, &[geometry(6)], BuildMode::Update)), "{:?}: vertex count", device.backend());
        let other = device.create_blas(&[geometry(3)]).unwrap();
        assert!(value(list.build_tlas(&tlas, &[TlasInstance::new(&other, up, 1)], BuildMode::Update)), "{:?}: BLAS reference", device.backend());
        assert!(value(list.build_tlas(&tlas, &[TlasInstance::new(&blas, up, 1), TlasInstance::new(&blas, up, 2)], BuildMode::Update)), "{:?}: instance count", device.backend());
        let flags = InstanceFlags { no_cull: true, ..Default::default() };
        assert!(value(list.build_tlas(&tlas, &[TlasInstance { flags, ..TlasInstance::new(&blas, up, 1) }], BuildMode::Update)), "{:?}: instance flags", device.backend());
        // ids, masks and hit groups may change (inline ray queries ignore the hit group)
        list.build_tlas(&tlas, &[TlasInstance { mask: 0x0f, hit_group: 3, ..TlasInstance::new(&blas, up, 9) }], BuildMode::Update).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(trace(&device, &tlas, &moved, "RAY_FLAG_NONE", false)[0][2], 9.0, "{:?}: new id", device.backend());
        assert_eq!(trace_masked(&device, &tlas, &moved, "RAY_FLAG_NONE", false, 0xf0)[0][0], -1.0, "{:?}: the new mask excludes the ray", device.backend());
        assert_close(&trace_masked(&device, &tlas, &moved, "RAY_FLAG_NONE", false, 0x01)[0][..1], &[7.0], &format!("{:?}: the new mask includes the ray", device.backend()));
        // a TLAS created without allow_update
        let fixed = device.create_tlas(1).unwrap();
        fixed.build(&[TlasInstance::new(&blas, up, 1)]).unwrap();
        assert!(value(fixed.update(&[TlasInstance::new(&blas, up, 1)])), "{:?}: TLAS without allow_update", device.backend());
        // an update relying on a submitted build, which another list rebuilds with two
        // instances before it is submitted: an error at submit
        let mut stale = device.create_command_list().unwrap();
        stale.build_tlas(&tlas, &[TlasInstance::new(&blas, up, 1)], BuildMode::Update).unwrap();
        let mut rebuild = device.create_command_list().unwrap();
        rebuild.build_tlas(&tlas, &[TlasInstance::new(&blas, up, 1), TlasInstance::new(&blas, TlasInstance::IDENTITY, 2)], BuildMode::Build).unwrap();
        device.submit(rebuild).unwrap().wait().unwrap();
        assert!(matches!(device.submit(stale), Err(Error::Value(_))), "{:?}: stale update", device.backend());
        clean(&device);
    }
}

/// A trace through a TLAS, then a refit of one of its BLASes, in one list (spec
/// 2026-12-02-async-queues §4.5): the trace reads the BLAS through the TLAS, so the refit waits
/// for it. The trace sees the triangle where it was (t = 10), a later trace where it moved
/// (t = 9).
#[test]
fn trace_then_refit_in_one_list() {
    for device in rt_devices() {
        let updatable = AccelFlags { allow_update: true, ..Default::default() };
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let v = gpu_buffer(&device, &tri_at(0.0, 0.0), 0);
        let geometry = || BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
        let (blas, tlas) = scene_with(&device, desc, geometry(), InstanceFlags::default(), updatable);
        let up = device.create_buffer(BufferDesc { size: 36, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&tri_at(0.0, 1.0), 0).unwrap();
        let origins = gpu_buffer(&device, &bytes(&[[0.25f32, 0.25]]), 8);
        let out = device.create_buffer(BufferDesc { size: 32, stride: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&query_shader("RAY_FLAG_NONE", false, 0xff), ComputeDesc { srv: &[tlas.resource(), &origins], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.copy(&up, &v, &CopyRegion::default()).unwrap();
        list.build_blas(&blas, &[geometry()], BuildMode::Update).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 5)], BuildMode::Update).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_close(&floats_of(&device, &out)[..1], &[10.0], &format!("{:?}: traced before the refit", device.backend()));
        assert_close(&trace(&device, &tlas, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0][..1], &[9.0], &format!("{:?}: traced after the refit", device.backend()));
        clean(&device);
    }
}

/// An update refused outside the backend (geometry of another device) leaves no submit-time
/// check behind: a rebuild of the BLAS by another list doesn't fail the refusing list.
#[test]
fn refused_updates_leave_no_check() {
    for device in rt_devices() {
        let Ok(second) = Device::best(device.backend()) else {
            println!("skipped: no second {:?} device", device.backend());
            continue;
        };
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 6, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let mut six = tri_at(0.0, 0.0);
        six.extend(tri_at(2.0, 0.0));
        let v = gpu_buffer(&device, &six, 0);
        let elsewhere = gpu_buffer(&second, &six, 0);
        let geometry = |vertices, count| BlasGeometry::Triangles { vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: count, indices: None, index_offset: 0, index_count: 0 };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        blas.build(&[geometry(&v, 3)], BuildMode::Build).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_blas(&blas, &[geometry(&elsewhere, 3)], BuildMode::Update), Err(Error::Value(_))), "{:?}: geometry of another device", device.backend());
        // another list rebuilds the BLAS with other counts: no concern of this list's
        blas.build(&[geometry(&v, 6)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// A full-screen triangle; each pixel traces a ray along -z from (u, v, 1), u and v in [0, 1]
/// across the target, and writes 1 on a hit.
const RASTER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}

float4 ps(float4 position : SV_Position) : SV_Target
{
    RayDesc ray;
    ray.Origin = float3(position.x / 16.0, position.y / 16.0, 1);
    ray.Direction = float3(0, 0, -1);
    ray.TMin = 0;
    ray.TMax = 10;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float4(1, 1, 1, 1) : float4(0, 0, 0, 1);
}
"#;

/// Spec §7 test 6: a quad over x in [0, 0.5] (the left half of the target) at z = 0.
#[test]
fn ray_queries_in_a_rasterizer() {
    for device in rt_devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no rasterizer", device.backend());
            continue;
        }
        let quad = [[0.0f32, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let v = gpu_buffer(&device, &bytes(&quad.concat()), 0);
        let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 6, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance { flags: InstanceFlags { no_cull: true, ..Default::default() }, ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0) }]).unwrap();
        let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(RASTER, "vs", "vs_6_5"), &shaders::hlsl(RASTER, "ps", "ps_6_5"), RasterizerDesc { rtv: &[&target], srv: &[tlas.resource()], ..Default::default() })
            .unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        let pixels = rb.readback2d(target.row_pitch(), 16, 16, 4).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let red = pixels[(y * 16 + x) * 4];
                assert_eq!(red, if x < 8 { 255 } else { 0 }, "{:?}: pixel ({x}, {y})", device.backend());
            }
        }
        clean(&device);
    }
}

/// Native adoption (spec 2026-12-08-native-adopt): a TLAS and a BLAS built by one copy are
/// traced, and put in TLASes of its own, by a device adopted from it; builds of them are refused.
#[test]
fn adopted_blas_and_tlas() {
    let tri = [[0.0f32, 0.5, 0.0], [1.0, 0.5, 0.0], [0.0, 0.5, 1.0]];
    for exporter in rt_devices() {
        let vertices = gpu_buffer(&exporter, &bytes(&tri.concat()), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let geometry = BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
        let (exported_blas, exported_tlas) = scene(&exporter, desc, geometry, InstanceFlags::default());
        let natives = exporter.export_native().and_then(|d| Ok((d, exported_blas.export_native()?, exported_tlas.export_native()?)));
        let (device_native, blas_native, tlas_native) = match natives {
            Ok(n) => n,
            Err(Error::Unsupported(m)) => {
                eprintln!("skipped {}: {m}", exporter.backend().name());
                continue;
            }
            Err(e) => panic!("{:?}: {e}", exporter.backend()),
        };
        let adopter = unsafe { Device::adopt_native(&device_native) }.unwrap();
        let tlas = unsafe { adopter.adopt_tlas(&tlas_native, 1) }.unwrap();
        let blas = unsafe { adopter.adopt_blas(&blas_native) }.unwrap();
        // The exporter's TLAS, traced by the adopter: its instance id 5.
        let r = trace(&adopter, &tlas, &[[0.25, 0.25], [0.75, 0.75]], "RAY_FLAG_NONE", false);
        assert!((r[0][0] - 9.5).abs() < 1e-5 && r[0][2] == 5.0, "{:?}: {:?}", exporter.backend(), r[0]);
        assert_eq!(r[1][0], -1.0, "{:?}: a miss", exporter.backend());
        // A TLAS of the adopter's own from the adopted BLAS, moved up by 2 and with id 9.
        let own = adopter.create_tlas(2).unwrap();
        let up = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 0.0]];
        own.build(&[TlasInstance::new(&blas, up, 9)]).unwrap();
        let r = trace(&adopter, &own, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0];
        assert!((r[0] - 7.5).abs() < 1e-5 && r[2] == 9.0, "{:?}: {r:?}", exporter.backend());
        // The exporter rebuilds its TLAS from a BLAS made after the adoption, 4 lower with id 6,
        // and drops the first one's instance: the adopter traces the new one.
        let later = exporter.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let down = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -4.0], [0.0, 0.0, 1.0, 0.0]];
        exported_tlas.build(&[TlasInstance::new(&later, down, 6)]).unwrap();
        let r = trace(&adopter, &tlas, &[[0.25, 0.25]], "RAY_FLAG_NONE", false)[0];
        assert!((r[0] - 13.5).abs() < 1e-5 && r[2] == 6.0, "{:?}: after a rebuild: {r:?}", exporter.backend());
        // The adopter never builds them.
        assert!(matches!(tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 1)]), Err(Error::Value(_))));
        let mine = gpu_buffer(&adopter, &bytes(&tri.concat()), 0);
        let geometry = BlasGeometry::Triangles { vertices: &mine, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 };
        assert!(matches!(blas.build(&[geometry], BuildMode::Build), Err(Error::Value(_))));
        drop((own, tlas, blas, mine));
        clean(&adopter);
        clean(&exporter);
    }
}
