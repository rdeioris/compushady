//! Opacity micromaps (VK_EXT_opacity_micromap, DXR 1.2) on non-opaque triangles, seen by ray queries.
mod accel_common;

use accel_common::*;
use compushady::*;

/// One ray per thread straight down from (x, 10, z) of `origins[i]`. Non-opaque candidates are
/// counted and never committed: what is committed was opaque (by the micromap). Writes
/// [t or -1, primitive or -1, non-opaque candidates, 0].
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
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    uint candidates = 0;
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            candidates++;
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        result[id.x] = float4(q.CommittedRayT(), q.CommittedPrimitiveIndex(), candidates, 0);
    else
        result[id.x] = float4(-1, -1, candidates, 0);
}
"#;

fn trace(device: &Device, tlas: &Tlas, origins: &[[f32; 2]]) -> Vec<[f32; 3]> {
    let shader = shaders::hlsl(QUERY, "main", "cs_6_5");
    let o = gpu_buffer(device, &bytes(origins), 8);
    let out = device.create_buffer(BufferDesc { size: 16 * origins.len() as u64, stride: 16, ..Default::default() }).unwrap();
    let c = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource(), &o], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(origins.len() as u32, 1, 1, &[]).unwrap();
    floats_of(device, &out).chunks(4).map(|c| [c[0], c[1], c[2]]).collect()
}

/// A triangle record of a micromap build.
fn record(data_offset: u32, level: u16, format: MicromapFormat) -> [u8; 8] {
    let mut r = [0u8; 8];
    r[..4].copy_from_slice(&data_offset.to_le_bytes());
    r[4..6].copy_from_slice(&level.to_le_bytes());
    r[6..].copy_from_slice(&format.raw().to_le_bytes());
    r
}

const TRIANGLES: u32 = 6;

/// Triangle k: (2k, .5, 0) (2k + 1, .5, 0) (2k, .5, 1), not opaque.
fn triangles(device: &Device) -> Buffer {
    let v: Vec<f32> = (0..TRIANGLES).flat_map(|k| {
        let x = 2.0 * k as f32;
        [x, 0.5, 0.0, x + 1.0, 0.5, 0.0, x, 0.5, 1.0]
    }).collect();
    gpu_buffer(device, &bytes(&v), 0)
}

fn origins() -> Vec<[f32; 2]> {
    (0..TRIANGLES).map(|k| [2.0 * k as f32 + 0.25, 0.25]).collect()
}

/// With `compact`, the TLAS references the compacted copy, and the original is gone.
fn build(device: &Device, micromap: Option<(&Micromap, &Buffer)>, vertices: &Buffer, compact: bool) -> (Blas, Tlas) {
    let desc = GeometryDesc::Triangles {
        vertex_format: VertexFormat::F32x3,
        max_vertices: 3 * TRIANGLES,
        index_format: None,
        max_indices: 0,
        flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false },
    };
    let blas_desc = BlasDesc { geometry: &[desc], flags: AccelFlags { compact, ..Default::default() } };
    let mut blas = match micromap {
        Some((m, indices)) => device
            .create_blas_with_micromaps(&blas_desc, &[Some(BlasMicromap { micromap: m, indices, index_offset: 0, index_format: IndexFormat::U32, base_triangle: 0 })])
            .unwrap(),
        None => device.create_blas_with(&blas_desc).unwrap(),
    };
    let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
    let geometry = BlasGeometry::Triangles { vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3 * TRIANGLES, indices: None, index_offset: 0, index_count: 0 };
    let mut list = device.create_command_list().unwrap();
    list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
    if compact {
        device.submit(list).unwrap();
        blas = device.compact_blases(&[&blas]).unwrap().remove(0);
        list = device.create_command_list().unwrap();
    }
    list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
    (blas, tlas)
}

/// Triangles 0..6 use: micromap triangle 0 (two-state, level 0, opaque), micromap triangle 1
/// (two-state, level 0, transparent), fully opaque, fully transparent, fully unknown
/// (transparent), micromap triangle 2 (four-state, level 1, all four micro-triangles opaque).
#[test]
fn special_indices_and_states() {
    let mut tested = 0;
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            continue;
        }
        tested += 1;
        let vertices = triangles(&device);
        // Without a micromap every triangle is a non-opaque candidate the shader never commits.
        let (_b, tlas) = build(&device, None, &vertices, false);
        for (k, r) in trace(&device, &tlas, &origins()).iter().enumerate() {
            assert_eq!(*r, [-1.0, -1.0, 1.0], "triangle {k} without a micromap");
        }

        let usage = [
            MicromapUsage { count: 2, subdivision_level: 0, format: MicromapFormat::TwoState },
            MicromapUsage { count: 1, subdivision_level: 1, format: MicromapFormat::FourState },
        ];
        let micromap = device.create_micromap(&usage).unwrap();
        micromap.set_label("test micromap");
        assert_eq!(micromap.triangles(), 3);
        assert!(micromap.size() > 0);
        // Opaque bit, transparent bit, four micro-triangles of state 1 (opaque).
        let data = gpu_buffer(&device, &[0x01, 0x00, 0x55, 0x00], 0);
        let records = gpu_buffer(&device, &[record(0, 0, MicromapFormat::TwoState), record(1, 0, MicromapFormat::TwoState), record(2, 1, MicromapFormat::FourState)].concat(), 0);
        let mut list = device.create_command_list().unwrap();
        list.build_micromap(&micromap, &data, 0, &records, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();

        let indices = gpu_buffer(&device, &bytes(&[0u32, 1, MICROMAP_FULLY_OPAQUE, MICROMAP_FULLY_TRANSPARENT, MICROMAP_FULLY_UNKNOWN_TRANSPARENT, 2]), 0);
        let scenes = [false, true].map(|compact| build(&device, Some((&micromap, &indices)), &vertices, compact));
        // The BLAS keeps the micromap alive.
        drop(micromap);
        let want = [[9.5, 0.0, 0.0], [-1.0, -1.0, 0.0], [9.5, 2.0, 0.0], [-1.0, -1.0, 0.0], [-1.0, -1.0, 1.0], [9.5, 5.0, 0.0]];
        for ((_b, tlas), what) in scenes.iter().zip(["as built", "compacted"]) {
            for (k, (g, w)) in trace(&device, tlas, &origins()).iter().zip(want).enumerate() {
                assert_eq!(g[1..], w[1..], "triangle {k}, {what}: {g:?}");
                assert!((g[0] - w[0]).abs() < 1e-5, "triangle {k}, {what}: {g:?}");
            }
        }
        clean(&device);
    }
    eprintln!("micromap devices tested: {tested}");
}

/// `micro_triangle` covers the triangle once at every level.
#[test]
fn micro_triangles_tile() {
    for level in 0..5u32 {
        let n = 1u32 << (2 * level);
        let mut centroids = std::collections::HashSet::new();
        for i in 0..n {
            let c = micro_triangle(i, level);
            let area = ((c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (c[1][1] - c[0][1])).abs() / 2.0;
            assert!((area - 0.5 / n as f32).abs() < 1e-7, "level {level} index {i}: {c:?}");
            for p in c {
                assert!(p[0] >= 0.0 && p[1] >= 0.0 && p[0] + p[1] <= 1.0 + 1e-6, "level {level} index {i}: {c:?}");
            }
            let m = [(c[0][0] + c[1][0] + c[2][0]) / 3.0, (c[0][1] + c[1][1] + c[2][1]) / 3.0];
            assert!(centroids.insert(((m[0] * 3e4) as i32, (m[1] * 3e4) as i32)), "level {level} index {i} repeats");
        }
    }
}

/// The driver agrees with `micro_triangle`: at level 2, triangle k has only micro-triangle k
/// opaque, and a ray through the centre of micro-triangle j of triangle k hits iff j == k.
#[test]
fn bird_curve_order() {
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            continue;
        }
        const N: u32 = 16;
        let v: Vec<f32> = (0..N)
            .flat_map(|k| {
                let x = 2.0 * k as f32;
                [x, 0.5, 0.0, x + 1.0, 0.5, 0.0, x, 0.5, 1.0]
            })
            .collect();
        let vertices = gpu_buffer(&device, &bytes(&v), 0);
        let micromap = device.create_micromap(&[MicromapUsage { count: N, subdivision_level: 2, format: MicromapFormat::TwoState }]).unwrap();
        let data: Vec<u8> = (0..N).flat_map(|k| (1u16 << k).to_le_bytes()).collect();
        let records: Vec<u8> = (0..N).flat_map(|k| record(2 * k, 2, MicromapFormat::TwoState)).collect();
        let (data, records) = (gpu_buffer(&device, &data, 0), gpu_buffer(&device, &records, 0));
        let mut list = device.create_command_list().unwrap();
        list.build_micromap(&micromap, &data, 0, &records, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let indices = gpu_buffer(&device, &bytes(&(0..N).collect::<Vec<u32>>()), 0);
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3 * N, index_format: None, max_indices: 0, flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false } };
        let blas = device
            .create_blas_with_micromaps(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() }, &[Some(BlasMicromap { micromap: &micromap, indices: &indices, index_offset: 0, index_format: IndexFormat::U32, base_triangle: 0 })])
            .unwrap();
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        let geometry = BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3 * N, indices: None, index_offset: 0, index_count: 0 };
        list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let mut origins = vec![];
        for k in 0..N {
            for j in 0..N {
                let c = micro_triangle(j, 2);
                origins.push([2.0 * k as f32 + (c[0][0] + c[1][0] + c[2][0]) / 3.0, (c[0][1] + c[1][1] + c[2][1]) / 3.0]);
            }
        }
        let got = trace(&device, &tlas, &origins);
        for k in 0..N {
            for j in 0..N {
                let g = got[(k * N + j) as usize];
                let want = if j == k { k as f32 } else { -1.0 };
                assert_eq!(g[1], want, "triangle {k}, micro-triangle {j}: {g:?}");
            }
        }
        clean(&device);
    }
}

/// STRATA's shape: indexed triangles, an opaque geometry first and a non-opaque one linked
/// to the micromap at an index offset, many instances in an updatable TLAS built from a
/// TlasInstances buffer, then refitted.
#[test]
fn indexed_second_geometry_many_instances() {
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            continue;
        }
        // Triangle 0 (opaque geometry) at x 0..1, triangle 1 (micromapped) at x 2..3.
        let v: Vec<f32> = vec![0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0, 2.0, 0.5, 0.0, 3.0, 0.5, 0.0, 2.0, 0.5, 1.0];
        let vertices = gpu_buffer(&device, &bytes(&v), 0);
        let indices = gpu_buffer(&device, &bytes(&[7u32, 7, 7, 0, 1, 2, 3, 4, 5]), 0);
        let micromap = device.create_micromap(&[MicromapUsage { count: 1, subdivision_level: 0, format: MicromapFormat::TwoState }]).unwrap();
        let data = gpu_buffer(&device, &[0x01, 0, 0, 0], 0);
        let records = gpu_buffer(&device, &record(0, 0, MicromapFormat::TwoState), 0);
        let mut list = device.create_command_list().unwrap();
        list.build_micromap(&micromap, &data, 0, &records, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let mm_indices = gpu_buffer(&device, &bytes(&[99u32, 99, 0]), 0);
        let tri = |opaque| GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 6, index_format: Some(IndexFormat::U32), max_indices: 3, flags: GeometryFlags { opaque, no_duplicate_any_hit: false } };
        let blas = device
            .create_blas_with_micromaps(
                &BlasDesc { geometry: &[tri(true), tri(false)], flags: AccelFlags::default() },
                &[None, Some(BlasMicromap { micromap: &micromap, indices: &mm_indices, index_offset: 8, index_format: IndexFormat::U32, base_triangle: 0 })],
            )
            .unwrap();
        let geometry = [
            BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 6, indices: Some(&indices), index_offset: 12, index_count: 3 },
            BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 6, indices: Some(&indices), index_offset: 24, index_count: 3 },
        ];
        blas.build(&geometry, BuildMode::Build).unwrap();
        const INSTANCES: u32 = 2000;
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: INSTANCES, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let set = device.create_tlas_instances(INSTANCES).unwrap();
        // Instance k is 10 m further along z, the first at the origin.
        let all: Vec<TlasInstance> = (0..INSTANCES)
            .map(|k| {
                let mut x = TlasInstance::IDENTITY;
                x[2][3] = 10.0 * k as f32;
                TlasInstance::new(&blas, x, k)
            })
            .collect();
        set.write(&all).unwrap();
        for mode in [BuildMode::Build, BuildMode::Update] {
            let mut list = device.create_command_list().unwrap();
            list.build_tlas_from(&tlas, &set, mode).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            let got = trace(&device, &tlas, &[[0.25, 0.25], [2.25, 0.25], [2.25, 10.25]]);
            assert_eq!(got[0][..2], [9.5, 0.0], "{mode:?} opaque geometry: {got:?}");
            assert_eq!(got[1][..2], [9.5, 0.0], "{mode:?} micromapped geometry: {got:?}");
            assert_eq!(got[2][..2], [9.5, 0.0], "{mode:?} second instance: {got:?}");
        }
        clean(&device);
    }
}

/// The ray tracing pipeline's version of QUERY: hit groups with an any-hit shader that accepts
/// every candidate (and counts them), plus an inline ray query from the closest hit shader.
const PIPELINE: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float2> origins : register(t1);
RWStructuredBuffer<float4> result : register(u0);

struct Payload { float t; float prim; float anyhits; float query; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = float3(origins[i].x, 10, origins[i].y);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload p = { -1, -1, 0, -1 };
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    result[i] = float4(p.t, p.prim, p.anyhits, p.query);
}

[shader("miss")]
void miss(inout Payload p) { }

[shader("anyhit")]
void any(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.anyhits += 1; }

[shader("closesthit")]
void hit(inout Payload p, BuiltInTriangleIntersectionAttributes a)
{
    p.t = RayTCurrent();
    p.prim = PrimitiveIndex();
    // The same ray again, inline, from the hit shader (as STRATA's visibility rays).
    RayDesc ray;
    ray.Origin = WorldRayOrigin();
    ray.Direction = WorldRayDirection();
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    p.query = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedPrimitiveIndex() : -1;
}
"#;

/// `special_indices_and_states` through a ray tracing pipeline.
#[test]
fn pipeline_any_hit() {
    if !shaders::dxc::available() {
        return;
    }
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap || !device.capabilities().raytracing_pipeline {
            continue;
        }
        let vertices = triangles(&device);
        let usage = [MicromapUsage { count: 2, subdivision_level: 0, format: MicromapFormat::TwoState }, MicromapUsage { count: 1, subdivision_level: 1, format: MicromapFormat::FourState }];
        let micromap = device.create_micromap(&usage).unwrap();
        let data = gpu_buffer(&device, &[0x01, 0x00, 0x55, 0x00], 0);
        let records = gpu_buffer(&device, &[record(0, 0, MicromapFormat::TwoState), record(1, 0, MicromapFormat::TwoState), record(2, 1, MicromapFormat::FourState)].concat(), 0);
        let mut list = device.create_command_list().unwrap();
        list.build_micromap(&micromap, &data, 0, &records, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let indices = gpu_buffer(&device, &bytes(&[0u32, 1, MICROMAP_FULLY_OPAQUE, MICROMAP_FULLY_TRANSPARENT, MICROMAP_FULLY_UNKNOWN_TRANSPARENT, 2]), 0);
        let (_b, tlas) = build(&device, Some((&micromap, &indices)), &vertices, false);
        let o = gpu_buffer(&device, &bytes(&origins()), 8);
        let out = device.create_buffer(BufferDesc { size: 16 * TRIANGLES as u64, stride: 16, ..Default::default() }).unwrap();
        let rt = device
            .create_raytracer(
                &shaders::hlsl(PIPELINE, "", "lib_6_5"),
                RayTracerDesc {
                    raygen: "raygen",
                    miss: &["miss"],
                    hit_groups: &[HitGroup { closest_hit: Some("hit"), any_hit: Some("any"), intersection: None }],
                    max_payload_size: 16,
                    srv: &[tlas.resource(), &o],
                    uav: &[&out],
                    ..Default::default()
                },
            )
            .unwrap();
        rt.dispatch_rays(TRIANGLES, 1, 1, &[]).unwrap();
        let got: Vec<[f32; 4]> = floats_of(&device, &out).chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        // [t, primitive, any-hits, the inline query's primitive]
        let want = [[9.5, 0.0, 0.0, 0.0], [-1.0, -1.0, 0.0, -1.0], [9.5, 2.0, 0.0, 2.0], [-1.0, -1.0, 0.0, -1.0], [9.5, 4.0, 1.0, 4.0], [9.5, 5.0, 0.0, 5.0]];
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g[1..], w[1..], "triangle {k}: {got:?}");
        }
        clean(&device);
    }
}

/// A big opaque geometry (900k triangles, as STRATA's human models) before a small linked
/// one of special indices. A BLAS sized without its micromap was too small for this build: it
/// wrote past its storage and hung the GPU.
#[test]
fn big_opaque_geometry_first() {
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            continue;
        }
        const BIG: u32 = 900_000;
        const SMALL: u32 = 250;
        // BIG thin triangles along x in [-100, -1] (away from the rays), then SMALL at x 0..1, one every 2 m in z.
        let mut v: Vec<f32> = Vec::new();
        for k in 0..BIG {
            let x = -100.0 + 99.0 * k as f32 / BIG as f32;
            v.extend_from_slice(&[x, 0.5, 0.0, x + 1e-4, 0.5, 0.0, x, 0.5, 1.0]);
        }
        for k in 0..SMALL {
            let z = 2.0 * k as f32;
            v.extend_from_slice(&[0.0, 0.5, z, 1.0, 0.5, z, 0.0, 0.5, z + 1.0]);
        }
        let n = (v.len() / 3) as u32;
        let vertices = gpu_buffer(&device, &bytes(&v), 0);
        let indices = gpu_buffer(&device, &bytes(&(0..n).collect::<Vec<u32>>()), 0);
        let micromap = device.create_micromap(&[MicromapUsage { count: 1, subdivision_level: 0, format: MicromapFormat::TwoState }]).unwrap();
        let data = gpu_buffer(&device, &[0x01, 0, 0, 0], 0);
        let records = gpu_buffer(&device, &record(0, 0, MicromapFormat::TwoState), 0);
        let mut list = device.create_command_list().unwrap();
        list.build_micromap(&micromap, &data, 0, &records, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let specials: Vec<u32> = (0..SMALL).map(|k| if k % 2 == 0 { MICROMAP_FULLY_OPAQUE } else { MICROMAP_FULLY_TRANSPARENT }).collect();
        let mm_indices = gpu_buffer(&device, &bytes(&specials), 0);
        let tri = |opaque, count| GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: n, index_format: Some(IndexFormat::U32), max_indices: count, flags: GeometryFlags { opaque, no_duplicate_any_hit: false } };
        let blas = device
            .create_blas_with_micromaps(
                &BlasDesc { geometry: &[tri(true, 3 * BIG), tri(false, 3 * SMALL)], flags: AccelFlags::default() },
                &[None, Some(BlasMicromap { micromap: &micromap, indices: &mm_indices, index_offset: 0, index_format: IndexFormat::U32, base_triangle: 0 })],
            )
            .unwrap();
        let geometry = [
            BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: n, indices: Some(&indices), index_offset: 0, index_count: 3 * BIG },
            BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: n, indices: Some(&indices), index_offset: BIG as u64 * 12, index_count: 3 * SMALL },
        ];
        blas.build(&geometry, BuildMode::Build).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let got = trace(&device, &tlas, &[[0.25, 0.25], [0.25, 2.25]]);
        assert_eq!(got[0][1], 0.0, "{got:?}");
        assert_eq!(got[1][1], -1.0, "{got:?}");
        clean(&device);
    }
}

/// Bad offsets and sizes are refused before the GPU sees them.
#[test]
fn checks() {
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            assert!(matches!(device.create_micromap(&[MicromapUsage { count: 1, subdivision_level: 0, format: MicromapFormat::TwoState }]), Err(Error::Unsupported(_))));
            continue;
        }
        assert!(device.create_micromap(&[]).is_err());
        assert!(device.create_micromap(&[MicromapUsage { count: 1, subdivision_level: 99, format: MicromapFormat::FourState }]).is_err());
        let micromap = device.create_micromap(&[MicromapUsage { count: 4, subdivision_level: 0, format: MicromapFormat::TwoState }]).unwrap();
        let small = gpu_buffer(&device, &[0u8; 16], 0);
        let big = gpu_buffer(&device, &[0u8; 1024], 0);
        let mut list = device.create_command_list().unwrap();
        // 4 records need 32 bytes.
        assert!(list.build_micromap(&micromap, &big, 0, &small, 0).is_err());
        assert!(list.build_micromap(&micromap, &big, 4, &big, 0).is_err());
        assert!(list.build_micromap(&micromap, &big, 0, &big, 8).is_err());
        list.build_micromap(&micromap, &big, 0, &big, 256).unwrap();
        clean(&device);
    }
}
