//! TLAS instances moved without rewriting all of them (spec
//! docs/superpowers/specs/2026-12-03-gpu-tlas-transforms-design.md §3.2 and §7): `write_range`
//! from the CPU, and transforms written by the GPU. Every test skips devices without ray tracing
//! or reusable lists.
//!
//! With `COMPUSHADY_TEST_DEBUG=1` devices are created with validation, and every test fails on
//! a validation report (run with `--test-threads=1` to attribute one to its test).
mod debug_common;

use compushady::*;
use debug_common::*;

/// Devices with ray tracing and reusable lists, when DXC can compile the tests' shaders; says why
/// others are skipped.
fn tlas_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            let caps = d.capabilities();
            if !caps.raytracing || !caps.reusable_lists {
                println!("skipped: {:?} has no ray tracing or no reusable command lists", d.backend());
                return false;
            }
            true
        })
        .collect()
}

/// Three rays along +x, from (0, 3 * i, 0): `result[2 * i]` gets ray i's hit distance and
/// `result[2 * i + 1]` the instance id, or -1.
const RAYS_X: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(3, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(0, 3.0 * tid.x, 0);
    ray.Direction = float3(1, 0, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    result[2 * tid.x] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
    result[2 * tid.x + 1] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? (float)q.CommittedInstanceID() : -1;
}
"#;

/// The 36 vertices (12 triangles) of the box [-0.5, 0.5]^3.
fn unit_box() -> Vec<f32> {
    let mut v = Vec::new();
    for axis in 0..3 {
        for side in [-0.5f32, 0.5] {
            // The face of the box at `side` on `axis`, as two triangles.
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let corner = |a: f32, b: f32| {
                let mut p = [0f32; 3];
                p[axis] = side;
                p[u] = a;
                p[w] = b;
                p
            };
            for p in [corner(-0.5, -0.5), corner(0.5, -0.5), corner(0.5, 0.5), corner(-0.5, -0.5), corner(0.5, 0.5), corner(-0.5, 0.5)] {
                v.extend_from_slice(&p);
            }
        }
    }
    v
}

/// A box BLAS, built.
fn box_blas(device: &Device) -> Blas {
    let vertices = gpu_buffer(device, &bytes(&unit_box()), 0);
    device.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }]).unwrap()
}

/// The box moved to (`x`, `y`, 0), on ray `y / 3`.
fn at(blas: &Blas, x: f32, y: f32, id: u32) -> TlasInstance<'_> {
    TlasInstance::new(blas, [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, 0.0]], id)
}

/// The hit distance and instance id of each of the three rays.
fn hits(device: &Device, out: &Buffer) -> Vec<(f32, f32)> {
    let got: Vec<f32> = words_of(device, out).into_iter().map(f32::from_le_bytes).collect();
    got.chunks(2).map(|c| (c[0], c[1])).collect()
}

fn assert_hits(backend: BackendKind, got: &[(f32, f32)], want: &[(f32, u32)], what: &str) {
    assert_eq!(got.len(), want.len(), "{backend:?}: {what}");
    for (i, ((t, id), (wt, wid))) in got.iter().zip(want).enumerate() {
        assert!((t - wt).abs() < 1e-3 && *id == *wid as f32, "{backend:?}: {what}: ray {i} hit {t} id {id}, expected {wt} id {wid}");
    }
}

/// Spec §7 test 12: `write_range` appends an instance, then moves one of three; only its hit
/// changes, and an update refits from the range written.
#[test]
fn write_range_moves_one() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 3, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let instances = device.create_tlas_instances(3).unwrap();
        let out = gpu_buffer(&device, &bytes(&[0f32; 6]), 4);
        let rays = device.create_compute(&shaders::hlsl(RAYS_X, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        let recorded = |mode| {
            let mut list = device.create_reusable_command_list().unwrap();
            list.build_tlas_from(&tlas, &instances, mode).unwrap();
            list.dispatch(&rays, 1, 1, 1, &[]).unwrap();
            list.finish().unwrap()
        };
        let (build, update) = (recorded(BuildMode::Build), recorded(BuildMode::Update));
        instances.write(&[at(&blas, 2.0, 0.0, 10), at(&blas, 3.0, 3.0, 11)]).unwrap();
        instances.write_range(2, &[at(&blas, 4.0, 6.0, 12)]).unwrap();
        device.submit_recorded(&build).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &out), &[(1.5, 10), (2.5, 11), (3.5, 12)], "appended");
        instances.write_range(1, &[at(&blas, 5.0, 3.0, 11)]).unwrap();
        device.submit_recorded(&update).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &out), &[(1.5, 10), (4.5, 11), (3.5, 12)], "instance 1 moved");
        clean(&device);
    }
}
