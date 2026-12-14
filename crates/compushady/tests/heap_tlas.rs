//! Acceleration structures in descriptor heaps and bindless slots (spec
//! docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §6, §9 test 6): where
//! `Capabilities::heap_acceleration_structures` is true, a heap-mode compute shader traces a ray
//! query through `ResourceDescriptorHeap[i]`; elsewhere `add_srv(tlas)` is `Error::Unsupported`.
//!
//! With `COMPUSHADY_TEST_DEBUG=1` devices are created with validation (add
//! `COMPUSHADY_SYNC_VALIDATION=1` for D3D12 GPU-based validation), and every test fails on a
//! validation report.
mod debug_common;

use compushady::*;
use debug_common::*;

/// Devices with ray tracing and `heap_acceleration_structures`, when DXC is there; says why
/// others are skipped.
fn heap_tlas_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            let caps = d.capabilities();
            let ok = caps.raytracing && caps.heap_acceleration_structures;
            if !ok {
                println!("skipped: {:?} has no acceleration structures in heaps", d.backend());
            }
            ok
        })
        .collect()
}

/// The 36 vertices (12 triangles) of the box [-0.5, 0.5]^3.
fn unit_box() -> Vec<f32> {
    let mut v = Vec::new();
    for axis in 0..3 {
        for side in [-0.5f32, 0.5] {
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

fn box_blas(device: &Device) -> Blas {
    let vertices = gpu_buffer(device, &bytes(&unit_box()), 0);
    device.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }]).unwrap()
}

/// The box at (`x`, 0, 0) with instance id `id`.
fn at(blas: &Blas, x: f32, id: u32) -> TlasInstance<'_> {
    TlasInstance::new(blas, [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], id)
}

/// A TLAS of the box at (`x`, 0, 0), built.
fn scene(device: &Device, blas: &Blas, x: f32) -> Tlas {
    let tlas = device.create_tlas(1).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.build_tlas(&tlas, &[at(blas, x, 7)], BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
    tlas
}

/// The hit distance and instance id written by the shaders below.
fn hit(device: &Device, out: &Buffer) -> (f32, f32) {
    let got: Vec<f32> = words_of(device, out).into_iter().map(f32::from_le_bytes).collect();
    (got[0], got[1])
}

/// A ray along +x from the origin through the scene, its hit distance and instance id (or -1)
/// into `o`.
const TRACE: &str = r#"
void trace(RaytracingAccelerationStructure scene, RWStructuredBuffer<float> o)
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
    bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    o[0] = hit ? q.CommittedRayT() : -1;
    o[1] = hit ? (float)q.CommittedInstanceID() : -1;
}
"#;

const HEAP: &str = r#"
struct Push { uint scene; uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(1, 1, 1)]
void main()
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[push.scene];
    RWStructuredBuffer<float> o = ResourceDescriptorHeap[push.out_index];
    trace(scene, o);
}
"#;

const BINDLESS: &str = r#"
static const uint SLOTS = 1;
[numthreads(1, 1, 1)]
void main()
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[SLOTS + 0];
    RWStructuredBuffer<float> o = ResourceDescriptorHeap[2 * SLOTS + 0];
    trace(scene, o);
}
"#;

fn assert_hit(backend: BackendKind, got: (f32, f32), t: f32, what: &str) {
    assert!((got.0 - t).abs() < 1e-3 && got.1 == 7.0, "{backend:?}: {what}: hit {got:?}, expected t {t} id 7");
}

/// The capability is what each backend promises, and `add_srv` of a TLAS follows it.
#[test]
fn heap_tlas_capability_matches_backend() {
    for device in devices() {
        let backend = device.backend();
        let caps = device.capabilities();
        match backend {
            BackendKind::D3D12 => assert_eq!(caps.heap_acceleration_structures, caps.raytracing && caps.bindless, "D3D12: TLAS SRVs in heaps with ray tracing"),
            // Vulkan decides per device, by vkGetDescriptorSetLayoutSupport of a mutable list
            // with acceleration structures (plan 2026-12-04-bindless-gaps Task 1 findings, Task 8).
            BackendKind::Vulkan => {
                let info = device.info();
                if caps.heap_acceleration_structures {
                    assert!(caps.raytracing && caps.bindless, "Vulkan: heap TLASes need ray tracing and bindless");
                }
                if info.vendor_id == 0x10de && caps.raytracing && caps.bindless {
                    assert!(caps.heap_acceleration_structures, "Vulkan: NVIDIA takes acceleration structures in mutable descriptors ({})", info.name);
                }
                if info.name.contains("RADV") {
                    assert!(!caps.heap_acceleration_structures, "Vulkan: RADV (Mesa 26) refused acceleration structures in mutable descriptors; a newer Mesa may take them ({})", info.name);
                }
            }
            // A bindless table (tier 2 argument buffer) takes a TLAS's gpuResourceID; Metal has no
            // descriptor heaps.
            BackendKind::Metal => assert_eq!(caps.heap_acceleration_structures, caps.raytracing && caps.bindless, "Metal: TLASes in bindless tables with ray tracing"),
            _ => assert!(!caps.heap_acceleration_structures, "{backend:?}"),
        }
        if !caps.raytracing {
            continue;
        }
        let tlas = device.create_tlas(1).unwrap();
        if caps.bindless && !caps.heap_acceleration_structures && shaders::dxc::available() {
            // A bindless pipeline's slots are its bindless table: refused as in a heap (Metal used
            // to leave the slot empty).
            let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
            let c = device.create_compute(&shaders::hlsl(format!("{TRACE}{BINDLESS}"), "main", "cs_6_6"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], bindless: 1, ..Default::default() });
            assert!(matches!(c, Err(Error::Unsupported(_))), "{backend:?}: {:?}", c.err());
        }
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            Err(Error::Unsupported(_)) => continue,
            Err(e) => panic!("{backend:?}: {e}"),
        };
        let added = heap.add_srv(tlas.resource());
        if caps.heap_acceleration_structures {
            added.unwrap();
        } else {
            assert!(matches!(added, Err(Error::Unsupported(_))), "{backend:?}: {added:?}");
        }
        clean(&device);
    }
}

/// Spec §9 test 6: a TLAS in a heap, traced with a ray query (declared Read).
#[test]
fn tlas_in_heap_ray_query() {
    for device in heap_tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let tlas = scene(&device, &blas, 3.0);
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            // Metal: no descriptor heaps (its TLASes go in bindless tables).
            Err(Error::Unsupported(_)) => continue,
            Err(e) => panic!("{backend:?}: {e}"),
        };
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let (is, io) = (heap.add_srv(tlas.resource()).unwrap(), heap.add_uav(&out).unwrap());
        let c = device.create_compute(&shaders::hlsl(format!("{TRACE}{HEAP}"), "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[(tlas.resource(), HeapAccess::Read), (&out, HeapAccess::Write)]).unwrap();
        list.dispatch(&c, 1, 1, 1, &bytes(&[is, io])).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_hit(backend, hit(&device, &out), 2.5, "heap");
        clean(&device);
    }
}

/// A TLAS in a bindless SRV slot.
#[test]
fn tlas_in_bindless_slot() {
    for device in heap_tlas_devices() {
        let backend = device.backend();
        if !device.capabilities().bindless {
            continue;
        }
        let blas = box_blas(&device);
        let tlas = scene(&device, &blas, 4.0);
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let c = device.create_compute(&shaders::hlsl(format!("{TRACE}{BINDLESS}"), "main", "cs_6_6"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], bindless: 1, ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_hit(backend, hit(&device, &out), 3.5, "bindless");
        clean(&device);
    }
}

/// A TLAS in a bindless slot, built on the GPU in the same list as the trace and moved: the
/// trace sees each build, its BLAS resident (on Metal the TLAS is a bindless table entry, its
/// BLASes are made resident as the list's pending builds say).
#[test]
fn tlas_in_bindless_slot_after_gpu_rebuild() {
    for device in heap_tlas_devices() {
        let backend = device.backend();
        if !device.capabilities().bindless {
            continue;
        }
        let blas = box_blas(&device);
        let tlas = device.create_tlas(1).unwrap();
        let instances = device.create_tlas_instances(1).unwrap();
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let c = device.create_compute(&shaders::hlsl(format!("{TRACE}{BINDLESS}"), "main", "cs_6_6"), ComputeDesc { srv: &[tlas.resource()], uav: &[&out], bindless: 1, ..Default::default() }).unwrap();
        for x in [3.0f32, 6.0] {
            instances.write(&[at(&blas, x, 7)]).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            assert_hit(backend, hit(&device, &out), x - 0.5, &format!("box at {x}"));
        }
        clean(&device);
    }
}

/// The TLAS is built on the GPU in the same list as the declared heap trace (twice, moving the
/// box): the declaration orders the trace after the build.
#[test]
fn tlas_in_heap_after_gpu_rebuild() {
    for device in heap_tlas_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let tlas = device.create_tlas(1).unwrap();
        let instances = device.create_tlas_instances(1).unwrap();
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            // Metal: no descriptor heaps (its TLASes go in bindless tables).
            Err(Error::Unsupported(_)) => continue,
            Err(e) => panic!("{backend:?}: {e}"),
        };
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let (is, io) = (heap.add_srv(tlas.resource()).unwrap(), heap.add_uav(&out).unwrap());
        let c = device.create_compute(&shaders::hlsl(format!("{TRACE}{HEAP}"), "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() }).unwrap();
        for x in [3.0f32, 6.0] {
            instances.write(&[at(&blas, x, 7)]).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
            list.set_heap_accesses(&[(tlas.resource(), HeapAccess::Read), (&out, HeapAccess::Write)]).unwrap();
            list.dispatch(&c, 1, 1, 1, &bytes(&[is, io])).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            assert_hit(backend, hit(&device, &out), x - 0.5, &format!("box at {x}"));
        }
        clean(&device);
    }
}

/// A heap pipeline reading its TLAS from SRV slot 0 (`t0`) and its output from the heap.
const HEAP_SLOT: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
struct Push { uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(1, 1, 1)]
void main()
{
    RWStructuredBuffer<float> o = ResourceDescriptorHeap[push.out_index];
    trace(scene, o);
}
"#;

/// Devices with ray tracing and descriptor heaps (TLASes in heaps or not), when DXC is there.
fn heap_slot_devices() -> Vec<(Device, DescriptorHeap)> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| d.capabilities().raytracing)
        .filter_map(|d| match d.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => Some((d, h)),
            Err(Error::Unsupported(_)) => {
                println!("skipped: {:?} has no descriptor heaps", d.backend());
                None
            }
            Err(e) => panic!("{:?}: {e}", d.backend()),
        })
        .collect()
}

/// A heap pipeline takes TLASes in SRV slots, on devices whose heaps cannot hold them too
/// (D3D12: a root SRV, Vulkan: set 1). Rebinding the slot while a recorded list holds the
/// first TLAS leaves that list's trace alone.
#[test]
fn tlas_in_slot_of_heap_pipeline() {
    for (device, heap) in heap_slot_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let (near, far) = (scene(&device, &blas, 3.0), scene(&device, &blas, 6.0));
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let io = heap.add_uav(&out).unwrap();
        let c = device
            .create_compute(&shaders::hlsl(format!("{TRACE}{HEAP_SLOT}"), "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), srv: &[near.resource()], push_size: 4, ..Default::default() })
            .unwrap();
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[(&out, HeapAccess::Write)]).unwrap();
        list.dispatch(&c, 1, 1, 1, &bytes(&[io])).unwrap();
        // Rebound after recording: the list keeps the near box.
        c.bind_srv(0, far.resource()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_hit(backend, hit(&device, &out), 2.5, "heap pipeline slot, recorded before the rebind");
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[(&out, HeapAccess::Write)]).unwrap();
        list.dispatch(&c, 1, 1, 1, &bytes(&[io])).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_hit(backend, hit(&device, &out), 5.5, "heap pipeline slot, rebound");
        clean(&device);
    }
}

/// A heap pipeline's slots are TLAS SRVs only: a buffer there, or bound there, is refused.
#[test]
fn heap_pipeline_slots_are_tlases_only() {
    for (device, heap) in heap_slot_devices() {
        let backend = device.backend();
        let blas = box_blas(&device);
        let tlas = scene(&device, &blas, 3.0);
        let buffer = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let source = shaders::hlsl(format!("{TRACE}{HEAP_SLOT}"), "main", "cs_6_6");
        let mixed = device.create_compute(&source, ComputeDesc { heap: Some(&heap), srv: &[&buffer], push_size: 4, ..Default::default() });
        assert!(matches!(mixed, Err(Error::Value(_))), "{backend:?}: a buffer SRV: {:?}", mixed.err());
        let c = device.create_compute(&source, ComputeDesc { heap: Some(&heap), srv: &[tlas.resource()], push_size: 4, ..Default::default() }).unwrap();
        assert!(matches!(c.bind_srv(0, &buffer), Err(Error::Value(_))), "{backend:?}: a buffer bound");
        assert!(matches!(c.bind_uav(0, &buffer), Err(Error::Value(_))), "{backend:?}: a UAV bound");
        clean(&device);
    }
}
