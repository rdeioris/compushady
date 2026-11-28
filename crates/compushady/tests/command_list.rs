//! Command lists with automatic barriers (spec docs/superpowers/specs/2026-11-28-command-lists-design.md §8).
//!
//! With `COMPUSHADY_TEST_DEBUG=1` devices are created with validation, and every test fails on
//! a reported synchronization hazard. On Vulkan, enable synchronization validation with
//! `VK_LAYER_VALIDATE_SYNC=1`, and add `VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1` or the
//! layer does not check accesses made through descriptors. The validation messages are
//! collected process-wide: run with `--test-threads=1` to attribute a hazard to its test.
//!
//! On Vulkan, `two_lists_from_two_threads` does not exercise the submit-time fix-ups (every
//! list ends with a host barrier that orders everything), and `draw_feeds_dispatch` does not
//! exercise draw barriers (the render pass's external dependencies already drain).
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Fails on synchronization hazards reported by the validation layers (debug devices only):
/// Vulkan's synchronization validation, and D3D12 errors (resource states included, checked by
/// GPU-based validation too) and any message about a resource barrier.
fn no_hazards(device: &Device) {
    let hazard = |m: &str| m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER");
    let hazards: Vec<String> = device.debug_messages().into_iter().filter(|m| hazard(m)).collect();
    assert!(hazards.is_empty(), "{:?}: {hazards:#?}", device.backend());
}

fn gpu_u32(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read_u32(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_f32(device: &Device, buffer: &Buffer) -> Vec<f32> {
    read_u32(device, buffer).into_iter().map(f32::from_bits).collect()
}

/// u0[i] = t0[i] * 2 + 1 for 64 elements.
const DOUBLE: &str = r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2 + 1; }
"#;

/// u0[i] += 1 for 64 elements.
const INCREMENT: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"#;

#[test]
fn read_after_write_between_dispatches() {
    for device in devices() {
        let a = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let b = gpu_u32(&device, &[0; 64]);
        let c = gpu_u32(&device, &[0; 64]);
        let shader = shaders::hlsl(DOUBLE, "main", "cs_6_0");
        let first = device.create_compute(&shader, ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let second = device.create_compute(&shader, ComputeDesc { srv: &[&b], uav: &[&c], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        list.dispatch(&second, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| (i * 2 + 1) * 2 + 1).collect();
        assert_eq!(read_u32(&device, &c), expected, "{:?}", device.backend());
        no_hazards(&device);
    }
}

#[test]
fn storage_after_storage_on_the_same_buffer() {
    for device in devices() {
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        for _ in 0..10 {
            list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &buf), vec![10; 64], "{:?}", device.backend());
        no_hazards(&device);
    }
}

/// Elements of each heap buffer in `ping_pong_on_buffers_placed_in_a_heap`.
const PING_PONG_N: u32 = 1 << 20;

/// `dst[i] = src[(i * MUL + ADD) % N] + 1` (N a power of two, MUL odd: a permutation), so every
/// element reads one another workgroup wrote.
fn permute_shader(mul: u32, add: u32) -> String {
    format!(
        r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ dst[id.x] = src[(id.x * {mul}u + {add}u) & {mask}u] + 1; }}
"#,
        mask = PING_PONG_N - 1
    )
}

/// Buffers placed in a heap are untracked by Metal: the lists order their uses themselves. Two
/// 1M-element buffers ping-pong through permuted reads (read after write and write after read
/// between dispatches of one encoder), over two lists submitted without waiting (across lists),
/// then into a copy (compute to blit), checked against the same steps on the CPU.
#[test]
fn ping_pong_on_buffers_placed_in_a_heap() {
    const STEPS: usize = 32;
    let (n, size) = (PING_PONG_N as usize, PING_PONG_N as u64 * 4);
    let (ab_mul, ab_add, ba_mul, ba_add) = (7919u32, 1u32, 104729u32, 3u32);
    let initial: Vec<u32> = (0..PING_PONG_N).map(|i| i.wrapping_mul(2654435761) >> 8).collect();
    let mut expected = initial.clone();
    let mut other = vec![0u32; n];
    for step in 0..STEPS {
        let (mul, add) = if step % 2 == 0 { (ab_mul, ab_add) } else { (ba_mul, ba_add) };
        let (src, dst) = if step % 2 == 0 { (&expected, &mut other) } else { (&other, &mut expected) };
        for i in 0..n {
            dst[i] = src[((i as u32).wrapping_mul(mul).wrapping_add(add) & (PING_PONG_N - 1)) as usize] + 1;
        }
    }
    for device in devices() {
        if !device.capabilities().heaps {
            continue;
        }
        let heap = device.create_heap(HeapType::Default, 4 * size).unwrap();
        let a = device.create_buffer_placed(BufferDesc { size, stride: 4, ..Default::default() }, Some((&heap, 0))).unwrap();
        let b = device.create_buffer_placed(BufferDesc { size, stride: 4, ..Default::default() }, Some((&heap, 2 * size))).unwrap();
        let staging = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&initial.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), 0).unwrap();
        staging.copy_to(&a, &CopyRegion::default()).unwrap();
        let rb = device.create_buffer(BufferDesc { size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let ab = device.create_compute(&shaders::hlsl(&permute_shader(ab_mul, ab_add), "main", "cs_6_0"), ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let ba = device.create_compute(&shaders::hlsl(&permute_shader(ba_mul, ba_add), "main", "cs_6_0"), ComputeDesc { srv: &[&b], uav: &[&a], ..Default::default() }).unwrap();
        let groups = PING_PONG_N / 64;
        let mut list = device.create_command_list().unwrap();
        for step in 0..STEPS / 2 {
            list.dispatch(if step % 2 == 0 { &ab } else { &ba }, groups, 1, 1, &[]).unwrap();
        }
        device.submit(list).unwrap();
        // Submitted without waiting for the first list.
        let mut list = device.create_command_list().unwrap();
        for step in STEPS / 2..STEPS {
            list.dispatch(if step % 2 == 0 { &ab } else { &ba }, groups, 1, 1, &[]).unwrap();
        }
        list.copy(&a, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let wrong = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
        assert_eq!(wrong, 0, "{:?}: {wrong} of {n} elements differ from the CPU reference", device.backend());
        no_hazards(&device);
    }
}

#[test]
fn copy_feeds_dispatch_and_dispatch_feeds_copy() {
    for device in devices() {
        let up = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&(0u32..64).flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), 0).unwrap();
        let a = device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap();
        let b = device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let double = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&up, &a, &CopyRegion::default()).unwrap();
        list.dispatch(&double, 1, 1, 1, &[]).unwrap();
        list.copy(&b, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, (0..64).map(|i| i * 2 + 1).collect::<Vec<_>>(), "{:?}", device.backend());
        no_hazards(&device);
    }
}

#[test]
fn binding_snapshot_at_record_time() {
    for device in devices() {
        let a = gpu_u32(&device, &[0; 64]);
        let b = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&a], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        inc.bind_uav(0, &b).unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &a), vec![1; 64], "{:?}", device.backend());
        assert_eq!(read_u32(&device, &b), vec![2; 64], "{:?}", device.backend());
        no_hazards(&device);
    }
}

#[test]
fn two_lists_from_two_threads() {
    for device in devices() {
        let a = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let b = gpu_u32(&device, &[0; 64]);
        let c = gpu_u32(&device, &[0; 64]);
        let shader = shaders::hlsl(DOUBLE, "main", "cs_6_0");
        let first = device.create_compute(&shader, ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let second = device.create_compute(&shader, ComputeDesc { srv: &[&b], uav: &[&c], ..Default::default() }).unwrap();
        let (l1, l2) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                let mut l = device.create_command_list().unwrap();
                l.dispatch(&first, 1, 1, 1, &[]).unwrap();
                l
            });
            let h2 = s.spawn(|| {
                let mut l = device.create_command_list().unwrap();
                l.dispatch(&second, 1, 1, 1, &[]).unwrap();
                l
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        device.submit(l1).unwrap();
        device.submit(l2).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| (i * 2 + 1) * 2 + 1).collect();
        assert_eq!(read_u32(&device, &c), expected, "{:?}", device.backend());
        no_hazards(&device);
    }
}

#[test]
fn independent_dispatches_need_no_barrier() {
    for device in devices() {
        let bufs: Vec<Buffer> = (0..4).map(|_| gpu_u32(&device, &[0; 64])).collect();
        let shader = shaders::hlsl(INCREMENT, "main", "cs_6_0");
        let pipes: Vec<Compute> = bufs.iter().map(|b| device.create_compute(&shader, ComputeDesc { uav: &[b], ..Default::default() }).unwrap()).collect();
        let mut list = device.create_command_list().unwrap();
        for p in &pipes {
            list.dispatch(p, 1, 1, 1, &[]).unwrap();
        }
        if matches!(device.backend(), BackendKind::Vulkan | BackendKind::D3D12) {
            assert_eq!(list.barrier_count(), 0, "{:?}", device.backend());
        }
        device.submit(list).unwrap().wait().unwrap();
        for b in &bufs {
            assert_eq!(read_u32(&device, b), vec![1; 64]);
        }
        no_hazards(&device);
    }
}

/// A full-screen triangle at depth `z`, colored by push constants (from tests/rasterizer.rs).
const TRIANGLE: &str = r#"
struct Push { float4 color; float z; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], push.z, 1);
}

float4 ps() : SV_Target
{
    return push.color;
}
"#;

fn push(color: [f32; 4], z: f32) -> Vec<u8> {
    color.iter().chain([z, 0.0, 0.0, 0.0].iter()).flat_map(|f| f.to_le_bytes()).collect()
}

/// u0[0] = texel (16, 16) of t0.
const FETCH: &str = r#"
Texture2D<float4> source : register(t0);
RWStructuredBuffer<float4> result : register(u0);
[numthreads(1, 1, 1)]
void main() { result[0] = source.Load(int3(16, 16, 0)); }
"#;

#[test]
fn draw_feeds_dispatch() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM)).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
        let vs = shaders::hlsl(TRIANGLE, "vs", "vs_6_0");
        let ps = shaders::hlsl(TRIANGLE, "ps", "ps_6_0");
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], push_size: 32, ..Default::default() }).unwrap();
        let fetch = device.create_compute(&shaders::hlsl(FETCH, "main", "cs_6_0"), ComputeDesc { srv: &[&target], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.draw(&r, 3, 1, 0, 0, &push([1.0, 0.0, 0.0, 1.0], 0.5)).unwrap();
        list.dispatch(&fetch, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_f32(&device, &out), vec![1.0, 0.0, 0.0, 1.0], "{:?}", device.backend());
        no_hazards(&device);
    }
}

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

/// A ray straight down onto a triangle at y = 0 (instance 7), and one onto a procedural box at
/// x = 50 (instance 9) that commits t = 2; -1 for a miss (from tests/raytracing.rs).
const RAY_QUERY: &str = r#"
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

/// Two rays: one onto the triangle instance, one missing everything (from tests/raytracing.rs).
const LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

struct Payload { float value; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    float3 origins[2] = { float3(0.25, 5, 0.25), float3(-50, 5, 0) };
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
void hit(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = 100 + InstanceID() + RayTCurrent() / 10; }
"#;

#[test]
fn tlas_build_feeds_ray_query_and_dispatch_rays() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for device in devices() {
        if !device.capabilities().raytracing {
            continue;
        }
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let boxes = gpu_buffer(&device, &floats(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_count: 0 }])
            .unwrap();
        let box_blas = device.create_blas(&[BlasGeometry::Aabbs { aabbs: &boxes, offset: 0, stride: 24, count: 1 }]).unwrap();
        // Pipelines are created with the TLAS before it is ever built.
        let tlas = device.create_tlas(4).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let instances = [TlasInstance::new(&blas, TlasInstance::IDENTITY, 7), TlasInstance::new(&box_blas, far, 9)];
        let first_out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let second_out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let shader = shaders::hlsl(RAY_QUERY, "main", "cs_6_5");
        let first = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&first_out], ..Default::default() }).unwrap();
        let second = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&second_out], ..Default::default() }).unwrap();
        let rays_out = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
        let rt = if device.capabilities().raytracing_pipeline {
            let desc = RayTracerDesc { raygen: "raygen", miss: &["miss"], hit_groups: &[HitGroup::closest_hit("hit")], srv: &[tlas.resource()], uav: &[&rays_out], ..Default::default() };
            Some(device.create_raytracer(&shaders::hlsl(LIBRARY, "", "lib_6_3"), desc).unwrap())
        } else {
            None
        };
        let mut list = device.create_command_list().unwrap();
        // The triangle only: the box ray misses.
        list.build_tlas(&tlas, &instances[..1]).unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        if let Some(rt) = &rt {
            list.dispatch_rays(rt, 2, 1, 1, &[]).unwrap();
        }
        // A rebuild in the same list waits for the traces before it.
        list.build_tlas(&tlas, &instances).unwrap();
        list.dispatch(&second, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_f32(&device, &first_out), vec![5.0, 7.0, -1.0, -1.0], "{:?}", device.backend());
        assert_eq!(read_f32(&device, &second_out), vec![5.0, 7.0, 2.0, 9.0], "{:?}", device.backend());
        if rt.is_some() {
            assert_eq!(read_f32(&device, &rays_out), vec![107.5, -1.0], "{:?}", device.backend());
        }
        no_hazards(&device);
    }
}

#[test]
fn rebind_while_a_one_shot_dispatch_is_in_flight() {
    for device in devices() {
        let a = gpu_u32(&device, &[0; 64]);
        let b = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&a], ..Default::default() }).unwrap();
        // Several dispatches still queued on `a` when the slot changes: none may see `b`.
        let fences: Vec<Fence> = (0..8).map(|_| inc.dispatch_submit(1, 1, 1, &[]).unwrap()).collect();
        inc.bind_uav(0, &b).unwrap();
        let after = inc.dispatch_submit(1, 1, 1, &[]).unwrap();
        for f in &fences {
            f.wait().unwrap();
        }
        after.wait().unwrap();
        assert_eq!(read_u32(&device, &a), vec![8; 64], "{:?}", device.backend());
        assert_eq!(read_u32(&device, &b), vec![1; 64], "{:?}", device.backend());
        no_hazards(&device);
    }
}

/// Every texel of mip 0 of slice `slice` of an RGBA8 texture.
fn slice_texels(device: &Device, texture: &Texture, slice: u32) -> Vec<[u8; 4]> {
    mip_texels(device, texture, slice, 0)
}

/// Every texel of mip `mip` of slice `slice` of an RGBA8 texture.
fn mip_texels(device: &Device, texture: &Texture, slice: u32, mip: u32) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    texture.copy_to(&rb, &CopyRegion { src_slice: slice, src_mip: mip, ..Default::default() }).unwrap();
    let (w, h) = ((texture.info().width() >> mip).max(1), (texture.info().height() >> mip).max(1));
    rb.readback2d(texture.mip_row_pitch(mip), w, h, 4).unwrap()[..(w * h * 4) as usize].chunks(4).map(|c| c.try_into().unwrap()).collect()
}

#[test]
fn clear_covers_every_array_layer() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_slices(3)).unwrap();
        let vs = shaders::hlsl(TRIANGLE, "vs", "vs_6_0");
        let ps = shaders::hlsl(TRIANGLE, "ps", "ps_6_0");
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], push_size: 32, ..Default::default() }).unwrap();
        // One-shot.
        r.clear([0.0, 1.0, 0.0, 1.0]).unwrap();
        for slice in 0..3 {
            assert!(slice_texels(&device, &target, slice).iter().all(|t| *t == [0, 255, 0, 255]), "{:?}: one-shot clear, slice {slice}", device.backend());
        }
        // Recorded, after a draw (layer 0) in the same list.
        let mut list = device.create_command_list().unwrap();
        list.draw(&r, 3, 1, 0, 0, &push([1.0, 0.0, 0.0, 1.0], 0.5)).unwrap();
        list.clear(&r, [0.0, 0.0, 1.0, 1.0]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        for slice in 0..3 {
            assert!(slice_texels(&device, &target, slice).iter().all(|t| *t == [0, 0, 255, 255]), "{:?}: recorded clear, slice {slice}", device.backend());
        }
        no_hazards(&device);
    }
}

#[test]
fn clear_of_a_mip_view_clears_that_mip_only() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(2).with_slices(2)).unwrap();
        let level1 = texture.mip_view(1).unwrap();
        let vs = shaders::hlsl(TRIANGLE, "vs", "vs_6_0");
        let ps = shaders::hlsl(TRIANGLE, "ps", "ps_6_0");
        let whole = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&texture], push_size: 32, ..Default::default() }).unwrap();
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&level1], push_size: 32, ..Default::default() }).unwrap();
        // Mip 0 red, then (in the same list) mip 1 green through the view: mip 0 stays red.
        let mut list = device.create_command_list().unwrap();
        list.clear(&whole, [1.0, 0.0, 0.0, 1.0]).unwrap();
        list.clear(&r, [0.0, 1.0, 0.0, 1.0]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        for slice in 0..2 {
            assert!(mip_texels(&device, &texture, slice, 0).iter().all(|t| *t == [255, 0, 0, 255]), "{:?}: mip 0, slice {slice}", device.backend());
            assert!(mip_texels(&device, &texture, slice, 1).iter().all(|t| *t == [0, 255, 0, 255]), "{:?}: mip 1, slice {slice}", device.backend());
        }
        no_hazards(&device);
    }
}
