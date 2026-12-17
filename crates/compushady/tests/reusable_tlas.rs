//! TLAS instances from an object (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md
//! §3.2, §8 tests 10 and 11): `TlasInstances`, `build_tlas_from`, and recorded lists that build
//! from instances rewritten between their submissions. Every test skips devices without ray
//! tracing or reusable lists.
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
                assert!(matches!(d.create_tlas_instances(2), Err(Error::Unsupported(_))) || caps.raytracing, "{:?}", d.backend());
                println!("skipped: {:?} has no ray tracing or no reusable command lists", d.backend());
                return false;
            }
            true
        })
        .collect()
}

/// A ray from the origin along +x: `result` gets the hit distance and the instance id, or -1.
const RAY_X: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(1, 0, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    result[0] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
    result[1] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? (float)q.CommittedInstanceID() : -1;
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

/// The box moved to `x` on the x axis.
fn at(blas: &Blas, x: f32, id: u32) -> TlasInstance<'_> {
    TlasInstance::new(blas, [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], id)
}

/// A scene: a TLAS of 2 instances that allows updates (labelled "scene"), instances of 2, and
/// the ray pipeline writing into `out`.
struct Scene {
    tlas: Tlas,
    instances: TlasInstances,
    out: Buffer,
    ray: Compute,
}

fn scene(device: &Device) -> Scene {
    let tlas = device.create_tlas_with(&TlasDesc { max_instances: 2, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
    tlas.resource().set_label("scene");
    let instances = device.create_tlas_instances(2).unwrap();
    assert_eq!(instances.max_instances(), 2);
    let out = gpu_buffer(device, &bytes(&[0f32; 2]), 4);
    let ray = device.create_compute(&shaders::hlsl(RAY_X, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
    Scene { tlas, instances, out, ray }
}

/// The hit distance and instance id the ray wrote.
fn hit(device: &Device, out: &Buffer) -> (f32, f32) {
    let got: Vec<f32> = words_of(device, out).into_iter().map(f32::from_le_bytes).collect();
    (got[0], got[1])
}

/// A one-shot `Build` of the scene's TLAS from its instances, waited.
fn build_once(device: &Device, s: &Scene) {
    let mut list = device.create_command_list().unwrap();
    list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

/// A recorded list that builds the scene's TLAS from its instances with `mode`, then casts the
/// ray.
fn recorded_ray(device: &Device, s: &Scene, mode: BuildMode) -> RecordedList {
    let mut list = device.create_reusable_command_list().unwrap();
    list.build_tlas_from(&s.tlas, &s.instances, mode).unwrap();
    list.dispatch(&s.ray, 1, 1, 1, &[]).unwrap();
    list.finish().unwrap()
}

#[test]
fn moving_instance_between_submits() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = scene(&device);
        s.instances.write(&[at(&blas, 2.0, 5)]).unwrap();
        build_once(&device, &s);
        let recorded = recorded_ray(&device, &s, BuildMode::Update);
        for x in [2.0f32, 3.0, 4.0] {
            s.instances.write(&[at(&blas, x, 5)]).unwrap();
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            let (t, id) = hit(&device, &s.out);
            assert!((t - (x - 0.5)).abs() < 1e-3 && id == 5.0, "{backend:?}: box at {x}: {t} {id}");
        }
        clean(&device);
    }
}

#[test]
fn count_changes_between_writes() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = scene(&device);
        // A count change needs a build: the recorded list builds every time.
        let recorded = recorded_ray(&device, &s, BuildMode::Build);
        s.instances.write(&[at(&blas, 2.0, 1), at(&blas, 5.0, 2)]).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let (t, id) = hit(&device, &s.out);
        assert!((t - 1.5).abs() < 1e-3 && id == 1.0, "{backend:?}: two boxes: {t} {id}");
        // The near box dropped: the ray goes on to the far one.
        s.instances.write(&[at(&blas, 5.0, 2)]).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let (t, id) = hit(&device, &s.out);
        assert!((t - 4.5).abs() < 1e-3 && id == 2.0, "{backend:?}: the far box only: {t} {id}");
        // No instance: a miss.
        s.instances.write(&[]).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        assert_eq!(hit(&device, &s.out), (-1.0, -1.0), "{backend:?}: no box");
        clean(&device);
    }
}

#[test]
fn update_with_other_blases_is_refused_at_submit() {
    for device in tlas_devices() {
        let backend = device.backend();
        let (a, b) = (box_blas(&device), box_blas(&device));
        let s = scene(&device);
        s.instances.write(&[at(&a, 2.0, 1)]).unwrap();
        build_once(&device, &s);
        let recorded = recorded_ray(&device, &s, BuildMode::Update);
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        s.instances.write(&[at(&b, 3.0, 1)]).unwrap();
        match device.submit_recorded(&recorded) {
            Err(Error::Value(m)) => assert!(m.contains("scene"), "{backend:?}: the error names the TLAS: {m}"),
            other => panic!("{backend:?}: an update with another BLAS: {other:?}"),
        }
        // The same instance flags but another flag set is refused too.
        let mut flagged = at(&a, 3.0, 1);
        flagged.flags.no_cull = true;
        s.instances.write(&[flagged]).unwrap();
        assert!(matches!(device.submit_recorded(&recorded), Err(Error::Value(_))), "{backend:?}: other instance flags");
        // A failed submit leaves the list usable.
        s.instances.write(&[at(&a, 3.0, 1)]).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let (t, _) = hit(&device, &s.out);
        assert!((t - 2.5).abs() < 1e-3, "{backend:?}: after the refusal: {t}");
        clean(&device);
    }
}

#[test]
fn write_while_in_flight_is_refused() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = scene(&device);
        // About 50 ms on a desktop GPU, before the build.
        let (long, _data) = long_compute(&device, debug_common::LONG_50_MS).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&long, 64, 1, 1, &[]).unwrap();
        list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Build).unwrap();
        list.dispatch(&s.ray, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        s.instances.write(&[at(&blas, 2.0, 1)]).unwrap();
        let fence = device.submit_recorded(&recorded).unwrap();
        // Refused while the submission runs; accepted only once it is done (D3D12 GPU-based
        // validation can finish the 50 ms before the write is tried).
        match s.instances.write(&[at(&blas, 3.0, 1)]) {
            Err(Error::Value(_)) => {}
            Ok(()) => assert!(fence.is_done(), "{backend:?}: a write accepted while a submission reads the instances"),
            other => panic!("{backend:?}: a write while a submission reads the instances: {other:?}"),
        }
        fence.wait().unwrap();
        let (t, _) = hit(&device, &s.out);
        assert!((t - 1.5).abs() < 1e-3, "{backend:?}: the submission saw the first write: {t}");
        s.instances.write(&[at(&blas, 3.0, 1)]).unwrap();
        // A one-shot list reads them too.
        let mut one_shot = device.create_command_list().unwrap();
        one_shot.dispatch(&long, 64, 1, 1, &[]).unwrap();
        one_shot.build_tlas_from(&s.tlas, &s.instances, BuildMode::Build).unwrap();
        let fence = device.submit(one_shot).unwrap();
        let write = s.instances.write(&[at(&blas, 4.0, 1)]);
        assert!(matches!(write, Err(Error::Value(_))) || fence.is_done(), "{backend:?}: one-shot reader: {write:?}");
        fence.wait().unwrap();
        s.instances.write(&[at(&blas, 4.0, 1)]).unwrap();
        clean(&device);
    }
}

#[test]
fn update_across_sources_is_refused() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = scene(&device);
        // Built from a slice, updated from instances (the same BLAS, flags and count).
        let mut list = device.create_command_list().unwrap();
        list.build_tlas(&s.tlas, &[at(&blas, 2.0, 1)], BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        s.instances.write(&[at(&blas, 3.0, 1)]).unwrap();
        let recorded = recorded_ray(&device, &s, BuildMode::Update);
        assert!(matches!(device.submit_recorded(&recorded), Err(Error::Value(_))), "{backend:?}: recorded update from instances of a slice build");
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Update).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: one-shot update from instances of a slice build");
        // Built from instances, updated from a slice.
        build_once(&device, &s);
        assert!(matches!(s.tlas.update(&[at(&blas, 3.0, 1)]), Err(Error::Value(_))), "{backend:?}: slice update of a build from instances");
        // In one list: a build from instances, then a slice update.
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Build).unwrap();
        list.build_tlas(&s.tlas, &[at(&blas, 3.0, 1)], BuildMode::Update).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: slice update after a build from instances in one list");
        // The instances' room must fit the TLAS's.
        let big = device.create_tlas_instances(3).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.build_tlas_from(&s.tlas, &big, BuildMode::Build), Err(Error::Value(_))), "{backend:?}: 3 instances into a TLAS of 2");
        // And the rest still works.
        let recorded = recorded_ray(&device, &s, BuildMode::Update);
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let (t, _) = hit(&device, &s.out);
        assert!((t - 2.5).abs() < 1e-3, "{backend:?}: {t}");
        clean(&device);
    }
}

#[test]
fn instances_errors() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        assert!(matches!(device.create_tlas_instances(0), Err(Error::Value(_))), "{backend:?}: room for none");
        let instances = device.create_tlas_instances(1).unwrap();
        assert!(matches!(instances.write(&[at(&blas, 1.0, 0), at(&blas, 2.0, 1)]), Err(Error::Value(_))), "{backend:?}: over the maximum");
        let mut both = at(&blas, 1.0, 0);
        both.flags = InstanceFlags { force_opaque: true, force_non_opaque: true, ..Default::default() };
        assert!(matches!(instances.write(&[both]), Err(Error::Value(_))), "{backend:?}: opposite flags");
        // A build from instances whose BLAS was never built is refused at submit.
        let unbuilt = device.create_blas_with(&BlasDesc { geometry: &[GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 36, index_format: None, max_indices: 0, flags: GeometryFlags::default() }], flags: AccelFlags::default() }).unwrap();
        instances.write(&[at(&unbuilt, 1.0, 0)]).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: an unbuilt BLAS");
        // Built later in the same list: too late.
        let vertices = gpu_buffer(&device, &bytes(&unit_box()), 0);
        let geometry = [BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }];
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        list.build_blas(&unbuilt, &geometry, BuildMode::Build).unwrap();
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: a BLAS built after the build from instances");
        // Built earlier in the same list: in time, and the ray sees it.
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let ray = device.create_compute(&shaders::hlsl(RAY_X, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&unbuilt, &geometry, BuildMode::Build).unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        list.dispatch(&ray, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let (t, _) = hit(&device, &out);
        assert!((t - 0.5).abs() < 1e-3, "{backend:?}: a BLAS built earlier in the list: {t}");
        clean(&device);
    }
}

#[test]
fn blas_kept_alive() {
    for device in tlas_devices() {
        let backend = device.backend();
        let s = scene(&device);
        let recorded = recorded_ray(&device, &s, BuildMode::Build);
        {
            let blas = box_blas(&device);
            s.instances.write(&[at(&blas, 2.0, 9)]).unwrap();
        }
        // The instances hold the only BLAS handle now.
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let (t, id) = hit(&device, &s.out);
        assert!((t - 1.5).abs() < 1e-3 && id == 9.0, "{backend:?}: {t} {id}");
        // Rewriting drops it; the TLAS keeps it while it references it.
        s.instances.write(&[]).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&s.ray, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let (t, id) = hit(&device, &s.out);
        assert!((t - 1.5).abs() < 1e-3 && id == 9.0, "{backend:?}: the TLAS still traces its last build: {t} {id}");
        clean(&device);
    }
}

/// A recorded list that builds a BLAS, updates the TLAS from instances holding it and casts the
/// ray, submitted 5 times without waiting (spec test 11).
#[test]
fn overlapping_submissions_with_builds() {
    for device in tlas_devices() {
        let backend = device.backend();
        let vertices = gpu_buffer(&device, &bytes(&unit_box()), 0);
        let geometry = [BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }];
        let blas = device.create_blas(&geometry).unwrap();
        let s = scene(&device);
        s.instances.write(&[at(&blas, 2.0, 3), at(&blas, -4.0, 4)]).unwrap();
        build_once(&device, &s);
        let mut list = device.create_reusable_command_list().unwrap();
        list.build_blas(&blas, &geometry, BuildMode::Build).unwrap();
        list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Update).unwrap();
        list.dispatch(&s.ray, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let fences: Vec<Fence> = (0..5).map(|_| device.submit_recorded(&recorded).unwrap()).collect();
        fences.last().unwrap().wait().unwrap();
        let (t, id) = hit(&device, &s.out);
        assert!((t - 1.5).abs() < 1e-3 && id == 3.0, "{backend:?}: {t} {id}");
        for f in &fences {
            assert!(f.is_done(), "{backend:?}");
        }
        clean(&device);
    }
}

/// Metal encodes a one-shot list's builds when they are recorded: a write between the recording
/// and the submit refuses the submit. Elsewhere the build reads the instances when it runs.
#[test]
fn metal_one_shot_generation() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = scene(&device);
        s.instances.write(&[at(&blas, 2.0, 1)]).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Build).unwrap();
        list.dispatch(&s.ray, 1, 1, 1, &[]).unwrap();
        s.instances.write(&[at(&blas, 3.0, 1)]).unwrap();
        if backend == BackendKind::Metal {
            assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: a write after the recording");
        } else {
            device.submit(list).unwrap().wait().unwrap();
            let (t, _) = hit(&device, &s.out);
            assert!((t - 2.5).abs() < 1e-3, "{backend:?}: the build read the instances at submit: {t}");
        }
        // Recorded lists see the current instances everywhere.
        let recorded = recorded_ray(&device, &s, BuildMode::Build);
        s.instances.write(&[at(&blas, 4.0, 1)]).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let (t, _) = hit(&device, &s.out);
        assert!((t - 3.5).abs() < 1e-3, "{backend:?}: {t}");
        clean(&device);
    }
}
