//! Shader Execution Reordering's hint, `dx::MaybeReorderThread(hint, bits)`: every device with
//! ray tracing pipelines runs it (reordering where `Capabilities::shader_execution_reordering`
//! says so), and no thread's result changes.
mod accel_common;

use accel_common::*;
use compushady::*;

/// Thread i traces straight down at x = 0.25 (the stack's top triangle, t = 6), or at x = 50
/// (nothing) when i is a multiple of 3: once with TraceRay, regrouped by hit or miss, then with a
/// ray query, regrouped by 16 hints. Writes (TraceRay's t, the ray query's t, i).
const RAYGEN: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);

struct Payload { float t; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = float3(i % 3 == 0 ? 50 : 0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload p;
    p.t = -1;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    dx::MaybeReorderThread(p.t > 0 ? 1 : 0, 1);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    float t = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
    dx::MaybeReorderThread(i & 15, 4);
    result[i] = float4(p.t, t, i, DispatchRaysIndex().x);
}

[shader("miss")]
void miss(inout Payload p) { p.t = -1; }

[shader("closesthit")]
void closest(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.t = RayTCurrent(); }
"#;

const RAYS: u32 = 4096;

/// (kind, major, minor) of a DXIL container's program: its DXIL part's first word.
fn dxil_program_version(code: &[u8]) -> Option<(u32, u32, u32)> {
    let word = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let parts = word(28)? as usize;
    (0..parts).find_map(|i| {
        let offset = word(32 + i * 4)? as usize;
        (code.get(offset..offset + 4)? == b"DXIL").then(|| word(offset + 8)).flatten()
    })
    .map(|v| (v >> 16, (v >> 4) & 15, v & 15))
}

#[test]
fn reordered_threads_keep_their_results() {
    for device in rt_devices() {
        if !device.capabilities().raytracing_pipeline {
            println!("skipped: {:?} has no ray tracing pipelines", device.backend());
            continue;
        }
        println!("{:?} {}: reorders: {}", device.backend(), device.info().name, device.capabilities().shader_execution_reordering);
        let mut v = Vec::new();
        for y in [4.0f32, 3.0] {
            v.extend_from_slice(&[0.0, y, 0.0, 1.0, y, 0.0, 0.0, y, 1.0]);
        }
        let vertices = gpu_buffer(&device, &bytes(&v), 0);
        let blas = device
            .create_blas_with(&BlasDesc {
                geometry: &[GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 6, index_format: None, max_indices: 0, flags: GeometryFlags { opaque: true, no_duplicate_any_hit: false } }],
                flags: AccelFlags::default(),
            })
            .unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let mut list = device.create_command_list().unwrap();
        let geometry = BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 6, indices: None, index_offset: 0, index_count: 0 };
        list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();

        let out = device.create_buffer(BufferDesc { size: RAYS as u64 * 16, stride: 16, ..Default::default() }).unwrap();
        // lib_6_5 (ray queries) everywhere: below Shader Model 6.9 the call compiles on every backend.
        let library = shaders::hlsl(RAYGEN, "", "lib_6_5");
        let rt = device
            .create_raytracer(
                &library,
                RayTracerDesc {
                    raygen: "raygen",
                    miss: &["miss"],
                    hit_groups: &[HitGroup::closest_hit("closest")],
                    max_payload_size: 4,
                    srv: &[tlas.resource()],
                    uav: &[&out],
                    ..Default::default()
                },
            )
            .unwrap();
        // A D3D12 device that reorders got the library as lib_6_9, where the call reaches the
        // driver (payloads without access qualifiers, as written for lib_6_5).
        if device.backend() == BackendKind::D3D12 && device.capabilities().shader_execution_reordering {
            let dxil = library.reorder_dxil().expect("raised to lib_6_9").unwrap();
            assert_eq!(dxil_program_version(&dxil.code), Some((6, 6, 9)), "a library (kind 6) of Shader Model 6.9");
        }
        rt.dispatch_rays(RAYS, 1, 1, &[]).unwrap();
        let r = floats_of(&device, &out);
        for i in 0..RAYS as usize {
            let t = if i % 3 == 0 { -1.0 } else { 6.0 };
            assert_close(&r[i * 4..i * 4 + 4], &[t, t, i as f32, i as f32], &format!("{:?}: thread {i}", device.backend()));
        }
        clean(&device);
    }
}
