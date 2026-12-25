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

/// `write_transforms` moves instances out of order (the last of a repeated index wins), keeps
/// their ids, and an update refits from it. The transform is not symmetric (a turn about z, a
/// scale and a shift), so a transposed one would miss; instance 2 stays.
#[test]
fn cpu_write_transforms_moves_instances() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        // Local x to -y and y to x, the box 2 long along the ray: hit at 7 - 1.
        let turned = [[0.0, 2.0, 0.0, 7.0], [-1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, 0.0]];
        let shift = |x: f32| [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        s.instances.write_transforms(&[(1, turned), (0, shift(20.0)), (0, shift(9.0))]).unwrap();
        assert!(matches!(s.instances.write_transforms(&[(0, shift(1.0)), (3, shift(1.0))]), Err(Error::Value(_))), "{backend:?}: past the instances");
        let mut list = device.create_command_list().unwrap();
        s.update_and_trace(&mut list);
        device.submit(list).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &[(8.5, 10), (6.0, 11), (3.5, 12)], "moved");
        clean(&device);
    }
}

/// The 12 floats of the box moved to (`x`, `y`, 0), row-major.
fn moved(x: f32, y: f32) -> [f32; 12] {
    [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0]
}

/// Three boxes with ids 10, 11 and 12, one on each ray of `RAYS_X`, in a TLAS that allows
/// updates, built from them.
struct Three {
    tlas: Tlas,
    instances: TlasInstances,
    out: Buffer,
    rays: Compute,
}

/// The hits of `Three::place`.
const PLACED: [(f32, u32); 3] = [(1.5, 10), (2.5, 11), (3.5, 12)];

impl Three {
    fn new(device: &Device, blas: &Blas) -> Three {
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 3, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let instances = device.create_tlas_instances(3).unwrap();
        let out = gpu_buffer(device, &bytes(&[0f32; 6]), 4);
        let rays = Self::rays_into(device, &tlas, &out);
        let three = Three { tlas, instances, out, rays };
        three.place(blas);
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&three.tlas, &three.instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        three
    }

    fn rays_into(device: &Device, tlas: &Tlas, out: &Buffer) -> Compute {
        device.create_compute(&shaders::hlsl(RAYS_X, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[out], ..Default::default() }).unwrap()
    }

    /// The CPU writes the boxes at x = 2, 3 and 4 (hits `PLACED`).
    fn place(&self, blas: &Blas) {
        self.instances.write(&[at(blas, 2.0, 0.0, 10), at(blas, 3.0, 3.0, 11), at(blas, 4.0, 6.0, 12)]).unwrap();
    }

    /// Update the TLAS from the instances and cast the rays.
    fn update_and_trace(&self, list: &mut CommandList) {
        list.build_tlas_from(&self.tlas, &self.instances, BuildMode::Update).unwrap();
        list.dispatch(&self.rays, 1, 1, 1, &[]).unwrap();
    }
}

/// Spec §7 tests 1 and 7: a transform copied from a buffer that an Upload buffer refills between
/// submissions moves the hit, in a recorded list or in one-shot lists, on the queue of `kind`.
fn gpu_move(one_shot: bool, kind: QueueKind) {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        let upload = device.create_buffer(BufferDesc { size: 48, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let src = device.create_buffer(BufferDesc { size: 48, ..Default::default() }).unwrap();
        let record = |list: &mut CommandList| {
            list.copy(&upload, &src, &CopyRegion::default()).unwrap();
            list.write_tlas_transforms(&s.instances, &src, 0, 0, 1).unwrap();
            s.update_and_trace(list);
        };
        let recorded = (!one_shot).then(|| {
            let mut list = device.create_reusable_command_list_for(kind).unwrap();
            record(&mut list);
            list.finish().unwrap()
        });
        let queue = device.queue(kind);
        for x in [3.0f32, 7.0, 4.0] {
            upload.upload(&bytes(&moved(x, 0.0)), 0).unwrap();
            let fence = match &recorded {
                Some(r) => queue.submit_recorded(r).unwrap(),
                None => {
                    let mut list = device.create_command_list_for(kind).unwrap();
                    record(&mut list);
                    queue.submit(list).unwrap()
                }
            };
            fence.wait().unwrap();
            assert_hits(backend, &hits(&device, &s.out), &[(x - 0.5, 10), PLACED[1], PLACED[2]], &format!("{kind:?}: x = {x}"));
        }
        clean(&device);
    }
}

#[test]
fn gpu_transform_moves_hit() {
    gpu_move(false, QueueKind::Main);
}

#[test]
fn one_shot_transform_write() {
    gpu_move(true, QueueKind::Main);
}

/// `gpu_move` on the compute queue (spec 2026-12-02-async-queues: compute lists record
/// transform writes and builds from instances), recorded and one-shot.
#[test]
fn transform_write_on_compute() {
    gpu_move(false, QueueKind::Compute);
    gpu_move(true, QueueKind::Compute);
}

/// Transforms written on one queue and built from and traced on another, four times back to
/// back with no host wait, both ways (spec 2026-12-02-async-queues §12, Task 11): each build
/// waits for its write, and each next write for the build that read the instances before. Where
/// the compute queue aliases the main one this runs in order on it.
#[test]
fn transform_writes_across_queues() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        let xs = [3.0f32, 7.0, 4.0, 6.0];
        let srcs: Vec<Buffer> = xs.iter().map(|&x| gpu_buffer(&device, &bytes(&moved(x, 0.0)), 4)).collect();
        let outs: Vec<Buffer> = xs.iter().map(|_| gpu_buffer(&device, &bytes(&[0f32; 6]), 4)).collect();
        for (write_kind, trace_kind) in [(QueueKind::Compute, QueueKind::Main), (QueueKind::Main, QueueKind::Compute)] {
            let mut fences = Vec::new();
            for (src, out) in srcs.iter().zip(&outs) {
                let mut write = device.create_command_list_for(write_kind).unwrap();
                write.write_tlas_transforms(&s.instances, src, 0, 0, 1).unwrap();
                fences.push(device.queue(write_kind).submit(write).unwrap());
                let mut trace = device.create_command_list_for(trace_kind).unwrap();
                s.update_and_trace(&mut trace);
                trace.copy(&s.out, out, &CopyRegion::default()).unwrap();
                fences.push(device.queue(trace_kind).submit(trace).unwrap());
            }
            for f in fences {
                f.wait().unwrap();
            }
            for (x, out) in xs.iter().zip(&outs) {
                assert_hits(backend, &hits(&device, out), &[(x - 0.5, 10), PLACED[1], PLACED[2]], &format!("written on {write_kind:?}, traced on {trace_kind:?}: x = {x}"));
            }
        }
        clean(&device);
    }
}

/// Five rays from a buffer of (origin, direction) pairs: `result[2 * i]` gets ray i's hit
/// distance and `result[2 * i + 1]` the instance id, or -1.
const RAYS_FROM: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float4> rays : register(t1);
RWStructuredBuffer<float> result : register(u0);
[numthreads(5, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = rays[2 * tid.x].xyz;
    ray.Direction = rays[2 * tid.x + 1].xyz;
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

/// Spec §7 test 2: a rotation of 90 degrees about z, a scale of (2, 1, 0.5) and a translation of
/// (4, 1, 0), written by the CPU and by the GPU, give the same hits on five rays. The box lands on
/// x in [3.5, 4.5], y in [0, 2], z in [-0.25, 0.25]: a transposed, offset or wrongly strided copy
/// misses some rays.
#[test]
fn gpu_and_cpu_layouts_agree() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        // Rotation times scale in the upper 3x3, the translation in the last column.
        let m = [0.0f32, -1.0, 0.0, 4.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0];
        let transform = [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]]];
        let rays: [[f32; 4]; 10] = [
            [0.0, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.9, 0.2, 0.0], [1.0, 0.0, 0.0, 0.0],
            [4.2, 5.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0],
            [3.8, 5.0, 0.1, 0.0], [0.0, -1.0, 0.0, 0.0],
            [4.0, 1.0, -5.0, 0.0], [0.0, 0.0, 1.0, 0.0],
        ];
        let want = [(3.5, 20), (3.5, 20), (3.0, 20), (3.0, 20), (4.75, 20)];
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let instances = device.create_tlas_instances(1).unwrap();
        let ray_buffer = gpu_buffer(&device, &bytes(&rays), 16);
        let out = gpu_buffer(&device, &bytes(&[0f32; 10]), 4);
        let trace = device.create_compute(&shaders::hlsl(RAYS_FROM, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource(), &ray_buffer], uav: &[&out], ..Default::default() }).unwrap();
        let src = gpu_buffer(&device, &bytes(&m), 0);
        // The CPU's.
        instances.write(&[TlasInstance::new(&blas, transform, 20)]).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        list.dispatch(&trace, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let cpu: Vec<f32> = words_of(&device, &out).into_iter().map(f32::from_le_bytes).collect();
        let cpu_hits: Vec<(f32, f32)> = cpu.chunks(2).map(|c| (c[0], c[1])).collect();
        assert_hits(backend, &cpu_hits, &want, "CPU-written");
        // The GPU's, over an instance the CPU put elsewhere (all rays miss it).
        instances.write(&[at(&blas, 50.0, 50.0, 20)]).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Update).unwrap();
        list.dispatch(&trace, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        let gpu: Vec<f32> = words_of(&device, &out).into_iter().map(f32::from_le_bytes).collect();
        assert_eq!(gpu, cpu, "{backend:?}: GPU-written against CPU-written hits");
        clean(&device);
    }
}

/// Spec §7 test 3: `first = 1, count = 1`, from the second of three transforms in the source,
/// moves only id 11.
#[test]
fn partial_range() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        let src = gpu_buffer(&device, &bytes(&[moved(9.0, 0.0), moved(5.0, 3.0), moved(9.0, 6.0)]), 0);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&s.instances, &src, 48, 1, 1).unwrap();
        s.update_and_trace(&mut list);
        let recorded = list.finish().unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &[PLACED[0], (4.5, 11), PLACED[2]], "instance 1 moved");
        clean(&device);
    }
}

/// Spec §7 test 4: write A, update, trace into one buffer; write B, update, trace into another,
/// in one list. The first trace sees A and the second B, at every submission (D3D12's two
/// native copies take turns).
#[test]
fn two_writes_in_one_list() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        let second = gpu_buffer(&device, &bytes(&[0f32; 6]), 4);
        let rays2 = Three::rays_into(&device, &s.tlas, &second);
        let src = gpu_buffer(&device, &bytes(&[moved(5.0, 0.0), moved(8.0, 0.0)]), 0);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&s.instances, &src, 0, 0, 1).unwrap();
        s.update_and_trace(&mut list);
        list.write_tlas_transforms(&s.instances, &src, 48, 0, 1).unwrap();
        list.build_tlas_from(&s.tlas, &s.instances, BuildMode::Update).unwrap();
        list.dispatch(&rays2, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for n in 0..3 {
            s.place(&blas);
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            assert_hits(backend, &hits(&device, &s.out), &[(4.5, 10), PLACED[1], PLACED[2]], &format!("submission {n}: A"));
            assert_hits(backend, &hits(&device, &second), &[(7.5, 10), PLACED[1], PLACED[2]], &format!("submission {n}: B"));
        }
        clean(&device);
    }
}

/// Writes tick `base + k`'s transform of instance 0: the box at x = 2 + base + k.
const TICK: &str = r#"
struct Push { uint k; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<uint> base : register(t0);
RWStructuredBuffer<float> transforms : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    float x = 2.0 + (float)(base[0] + push.k);
    float m[12] = { 1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0 };
    for (uint i = 0; i < 12; i++)
        transforms[i] = m[i];
}
"#;

/// Casts ray 0 of `RAYS_X` and writes its hit distance into slot `base + k`.
const TICK_RAY: &str = r#"
struct Push { uint k; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<uint> base : register(t1);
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
    result[base[0] + push.k] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
}
"#;

const ADD_K: &str = r#"
RWStructuredBuffer<uint> base : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    base[0] += 4;
}
"#;

/// Spec §7 test 5: K = 4 ticks per recorded list, each a dispatch computing the transform of
/// tick `base + k`, the transform write, an update and a ray; the list ends by adding K to `base`
/// on the GPU. Three submissions without waiting give the 12 ticks in order.
#[test]
fn compute_written_ticks() {
    const K: u32 = 4;
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let instances = device.create_tlas_instances(1).unwrap();
        instances.write(&[at(&blas, 2.0, 0.0, 10)]).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let base = gpu_buffer(&device, &bytes(&[0u32]), 4);
        let src = gpu_buffer(&device, &bytes(&[0f32; 12]), 4);
        let out = gpu_buffer(&device, &bytes(&[0f32; 12]), 4);
        let tick = device.create_compute(&shaders::hlsl(TICK, "main", "cs_6_0"), ComputeDesc { srv: &[&base], uav: &[&src], push_size: 4, ..Default::default() }).unwrap();
        let ray = device.create_compute(&shaders::hlsl(TICK_RAY, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource(), &base], uav: &[&out], push_size: 4, ..Default::default() }).unwrap();
        let add = device.create_compute(&shaders::hlsl(ADD_K, "main", "cs_6_0"), ComputeDesc { uav: &[&base], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        for k in 0..K {
            list.dispatch(&tick, 1, 1, 1, &k.to_le_bytes()).unwrap();
            list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
            list.build_tlas_from(&tlas, &instances, BuildMode::Update).unwrap();
            list.dispatch(&ray, 1, 1, 1, &k.to_le_bytes()).unwrap();
        }
        list.dispatch(&add, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let fences: Vec<Fence> = (0..3).map(|_| device.submit_recorded(&recorded).unwrap()).collect();
        for f in fences {
            f.wait().unwrap();
        }
        let got: Vec<f32> = words_of(&device, &out).into_iter().map(f32::from_le_bytes).collect();
        let want: Vec<f32> = (0..12).map(|t| 1.5 + t as f32).collect();
        // llvmpipe rounds some of the distances by one bit.
        assert!(got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-4), "{backend:?}: the 12 ticks: {got:?}");
        if backend == BackendKind::Metal {
            // Metal replays the log at every submission (reusable-lists §5.4).
            assert_eq!(recorded.debug_replays(), 3, "{backend:?}");
        } else if backend != BackendKind::D3D12 {
            assert_eq!(recorded.debug_submit_count(), 3, "{backend:?}");
        }
        if backend == BackendKind::D3D12 {
            // D3D12 has two native copies: a submission that finds both still running replays
            // the log (reusable-lists §5.2), as the third one does on WARP.
            assert_eq!(recorded.debug_submit_count() + recorded.debug_replays(), 3, "{backend:?}");
            assert!(recorded.debug_replays() < 3, "{backend:?}: no submission ran natively");
        }
        clean(&device);
    }
}

/// Spec §7 test 6: a GPU-written transform persists into a later list that only builds; a CPU
/// `write` replaces it; `write` and `write_range` are refused while a submission that only
/// writes transforms is in flight.
#[test]
fn gpu_writes_persist_and_cpu_wins() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        let src = gpu_buffer(&device, &bytes(&moved(5.0, 0.0)), 0);
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_tlas_transforms(&s.instances, &src, 0, 0, 1).unwrap();
        s.update_and_trace(&mut list);
        let write = list.finish().unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        s.update_and_trace(&mut list);
        let build = list.finish().unwrap();
        device.submit_recorded(&write).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &[(4.5, 10), PLACED[1], PLACED[2]], "written");
        device.submit_recorded(&build).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &[(4.5, 10), PLACED[1], PLACED[2]], "persisted");
        s.place(&blas);
        device.submit_recorded(&build).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &PLACED, "the CPU's write");
        // About 50 ms on a desktop GPU, before a list that only writes transforms.
        let (long, _data) = long_compute(&device, debug_common::LONG_50_MS).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&long, 64, 1, 1, &[]).unwrap();
        list.write_tlas_transforms(&s.instances, &src, 0, 0, 1).unwrap();
        let only_writes = list.finish().unwrap();
        let fence = device.submit_recorded(&only_writes).unwrap();
        // Refused while the transform write runs; accepted only once it is done (D3D12 GPU-based
        // validation can finish the 50 ms first, and then the rest can't be checked).
        let write = s.instances.write(&[at(&blas, 2.0, 0.0, 10)]);
        let in_flight = !matches!(write, Ok(()));
        assert!(matches!(write, Err(Error::Value(_))) || fence.is_done(), "{backend:?}: write while a transform write is in flight: {write:?}");
        if in_flight {
            let range = s.instances.write_range(0, &[at(&blas, 2.0, 0.0, 10)]);
            assert!(matches!(range, Err(Error::Value(_))) || fence.is_done(), "{backend:?}: write_range while a transform write is in flight: {range:?}");
        }
        fence.wait().unwrap();
        if !in_flight {
            println!("skipped the rest: {backend:?}: the transform write finished before the CPU's write (GPU-based validation)");
            clean(&device);
            continue;
        }
        device.submit_recorded(&build).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &[(4.5, 10), PLACED[1], PLACED[2]], "after the transform-only submission");
        s.place(&blas);
        device.submit_recorded(&build).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &PLACED, "the CPU's write after it");
        clean(&device);
    }
}

/// Spec §7 test 8: each refusal is an `Error::Value` that leaves the list usable, `count == 0`
/// succeeds, and a valid write on the same list then moves the hit.
#[test]
fn transform_write_errors() {
    for device in tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let s = Three::new(&device, &blas);
        let src = gpu_buffer(&device, &bytes(&[moved(9.0, 0.0), moved(6.0, 0.0)]), 0);
        let readback = device.create_buffer(BufferDesc { size: 96, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let other = Device::best(backend).unwrap();
        let foreign = gpu_buffer(&other, &bytes(&[0f32; 24]), 0);
        let foreign_instances = other.create_tlas_instances(3).unwrap();
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.write_tlas_transforms(&s.instances, &src, 0, 2, 2)), "{backend:?}: past max_instances");
        assert!(value(list.write_tlas_transforms(&s.instances, &src, 2, 0, 1)), "{backend:?}: unaligned offset");
        assert!(value(list.write_tlas_transforms(&s.instances, &src, 52, 0, 1)), "{backend:?}: past the end of the source");
        assert!(value(list.write_tlas_transforms(&s.instances, &src, 0, 0, 3)), "{backend:?}: more transforms than the source holds");
        assert!(value(list.write_tlas_transforms(&s.instances, &src, u64::MAX - 3, 0, 1)), "{backend:?}: overflowing range");
        assert!(value(list.write_tlas_transforms(&s.instances, &texture, 0, 0, 1)), "{backend:?}: texture");
        assert!(value(list.write_tlas_transforms(&s.instances, s.tlas.resource(), 0, 0, 1)), "{backend:?}: TLAS");
        assert!(value(list.write_tlas_transforms(&s.instances, &readback, 0, 0, 1)), "{backend:?}: readback");
        assert!(value(list.write_tlas_transforms(&s.instances, &foreign, 0, 0, 1)), "{backend:?}: another device's buffer");
        assert!(value(list.write_tlas_transforms(&foreign_instances, &src, 0, 0, 1)), "{backend:?}: another device's instances");
        if device.capabilities().rasterizer {
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &texture, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            assert!(value(list.write_tlas_transforms(&s.instances, &src, 0, 0, 1)), "{backend:?}: in a pass");
            list.end_render().unwrap();
        }
        list.write_tlas_transforms(&s.instances, &src, 0, 3, 0).unwrap();
        list.write_tlas_transforms(&s.instances, &src, 48, 0, 1).unwrap();
        s.update_and_trace(&mut list);
        device.submit(list).unwrap().wait().unwrap();
        assert_hits(backend, &hits(&device, &s.out), &[(5.5, 10), PLACED[1], PLACED[2]], "the valid write after the refusals");
        clean(&device);
    }
}

/// GPU time of a TLAS update of 80 instances, by timestamps around it: in one-shot lists, and in
/// each native copy of three recorded lists, the first created before any acceleration
/// structure (submissions alternate between a recorded list's copies on D3D12). On the RTX 3070 an update recorded into a command allocator that never
/// recorded a build took about 60 µs more at every execution, so one copy ran about 5× slower
/// than the other until the D3D12 backend warmed new allocators (spec Errata). A benchmark:
/// timing asserts are too noisy for the normal suite. Run without validation, on an idle GPU:
/// `cargo test -p compushady --release --test tlas_transforms bench_recorded_copies_build_alike -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_recorded_copies_build_alike() {
    const N: u32 = 80;
    const RUNS: usize = 400;
    for device in tlas_devices() {
        if !device.capabilities().timestamps {
            println!("skipped: {:?} has no timestamps", device.backend());
            continue;
        }
        // Holds the device's first command allocator from before the BLAS exists.
        let mut early = Some(device.create_reusable_command_list().unwrap());
        let blas = box_blas(&device);
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: N, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
        let instances = device.create_tlas_instances(N).unwrap();
        let placed: Vec<TlasInstance<'_>> = (0..N).map(|i| at(&blas, 2.0 * i as f32, 0.0, i)).collect();
        instances.write(&placed).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let q = device.create_timestamps(2).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let period = device.timestamp_period_ns();
        let record = |list: &mut CommandList| {
            list.write_timestamp(&q, 0).unwrap();
            list.build_tlas_from(&tlas, &instances, BuildMode::Update).unwrap();
            list.write_timestamp(&q, 1).unwrap();
            list.resolve_timestamps(&q, 0..2, &rb, 0).unwrap();
        };
        let elapsed_us = || {
            let t = rb.readback(0, 0).unwrap();
            let ts: Vec<u64> = t.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            ts[1].wrapping_sub(ts[0]) as f64 * period / 1e3
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let mut one_shot = Vec::new();
        for _ in 0..RUNS {
            let mut list = device.create_command_list().unwrap();
            record(&mut list);
            device.submit(list).unwrap().wait().unwrap();
            one_shot.push(elapsed_us());
        }
        let one_shot = median(one_shot);
        let mut copies = Vec::new();
        for name in ["early", "first", "second"] {
            let mut list = match name {
                "early" => early.take().unwrap(),
                _ => device.create_reusable_command_list().unwrap(),
            };
            record(&mut list);
            let recorded = list.finish().unwrap();
            let mut parity = [Vec::new(), Vec::new()];
            for n in 0..RUNS {
                device.submit_recorded(&recorded).unwrap().wait().unwrap();
                parity[n % 2].push(elapsed_us());
            }
            let [even, odd] = parity;
            copies.push((format!("{name} recorded list, even submissions"), median(even)));
            copies.push((format!("{name} recorded list, odd submissions"), median(odd)));
        }
        println!("{:?}: TLAS update of {N} instances, median GPU µs: one-shot {one_shot:.2}", device.backend());
        for (what, us) in &copies {
            println!("    {what}: {us:.2}");
        }
        for (what, us) in &copies {
            assert!(*us <= 2.0 * one_shot + 20.0, "{:?}: {what}: {us:.2} µs against {one_shot:.2} µs one-shot", device.backend());
        }
    }
}
