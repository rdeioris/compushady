//! Command lists with automatic barriers (spec docs/superpowers/specs/2026-11-28-command-lists-design.md §8).
//!
//! With `COMPUSHADY_TEST_DEBUG=1` devices are created with validation, and every test fails on
//! a reported synchronization hazard. On Vulkan a debug device turns on the layer's
//! synchronization validation, with `syncval_shader_accesses_heuristic` so recent layers check
//! accesses made through descriptors too (`COMPUSHADY_SYNC_VALIDATION=0` turns both off;
//! tests/sync_validation.rs checks it is on). On D3D12, `COMPUSHADY_SYNC_VALIDATION=1` adds
//! GPU-based validation (resource states as shaders use them). The validation messages are
//! collected process-wide: run with `--test-threads=1` to attribute a hazard to its test.
//!
//! On Vulkan, `two_lists_from_two_threads` does not exercise the submit-time fix-ups (every
//! list ends with a host barrier that orders everything), and `draw_feeds_dispatch` does not
//! exercise draw barriers (the render pass's external dependencies already drain).
use compushady::*;

mod debug_common;
use debug_common::{args_writer, cover_raytracer, expected_cover, rays_indirect_ready};

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Fails on synchronization hazards reported by the validation layers (debug devices only):
/// Vulkan's synchronization validation, and D3D12 errors (resource states included, checked by
/// GPU-based validation too when enabled) and any message about a resource barrier.
///
/// Not counted: GPU-based validation's "Incompatible texture barrier layout" for a UAV in layout
/// COMMON. compushady's textures are simultaneous-access, which are always in layout COMMON and
/// usable as UAVs; GPU-based validation reports it even after a transition to
/// UNORDERED_ACCESS (the same list on a texture without simultaneous access is clean).
fn no_hazards(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| {
        !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"))
    };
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

/// Two pipelines alternating in one list, one of them rebound in the middle: each dispatch uses
/// the bindings its pipeline had when it was recorded.
#[test]
fn alternating_pipelines_with_a_rebind() {
    for device in devices() {
        let (x, y, z) = (gpu_u32(&device, &[0; 64]), gpu_u32(&device, &[0; 64]), gpu_u32(&device, &[0; 64]));
        let shader = shaders::hlsl(INCREMENT, "main", "cs_6_0");
        let a = device.create_compute(&shader, ComputeDesc { uav: &[&x], ..Default::default() }).unwrap();
        let b = device.create_compute(&shader, ComputeDesc { uav: &[&z], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&a, 1, 1, 1, &[]).unwrap();
        list.dispatch(&b, 1, 1, 1, &[]).unwrap();
        list.dispatch(&a, 1, 1, 1, &[]).unwrap();
        a.bind_uav(0, &y).unwrap();
        list.dispatch(&b, 1, 1, 1, &[]).unwrap();
        list.dispatch(&a, 1, 1, 1, &[]).unwrap();
        list.dispatch(&b, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let backend = device.backend();
        assert_eq!(read_u32(&device, &x), vec![2; 64], "{backend:?}: a before the rebind");
        assert_eq!(read_u32(&device, &y), vec![1; 64], "{backend:?}: a after the rebind");
        assert_eq!(read_u32(&device, &z), vec![3; 64], "{backend:?}: b throughout");
        no_hazards(&device);
    }
}

/// The same with the pipelines and the source buffers dropped before the list is submitted:
/// the list keeps alive everything its commands use.
#[test]
fn alternating_pipelines_outlive_their_handles() {
    for device in devices() {
        let (d1, d2, d3) = (gpu_u32(&device, &[0; 64]), gpu_u32(&device, &[0; 64]), gpu_u32(&device, &[0; 64]));
        let mut list = device.create_command_list().unwrap();
        {
            let s1 = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
            let s2 = gpu_u32(&device, &(100..164).collect::<Vec<_>>());
            let scratch = gpu_u32(&device, &[0; 64]);
            let a = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { srv: &[&s1], uav: &[&d1], ..Default::default() }).unwrap();
            let b = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&scratch], ..Default::default() }).unwrap();
            list.dispatch(&a, 1, 1, 1, &[]).unwrap();
            list.dispatch(&b, 1, 1, 1, &[]).unwrap();
            a.bind_srv(0, &s2).unwrap();
            a.bind_uav(0, &d2).unwrap();
            b.bind_uav(0, &d3).unwrap();
            list.dispatch(&a, 1, 1, 1, &[]).unwrap();
            list.dispatch(&b, 1, 1, 1, &[]).unwrap();
            list.dispatch(&b, 1, 1, 1, &[]).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        let backend = device.backend();
        assert_eq!(read_u32(&device, &d1), (0..64).map(|i| i * 2 + 1).collect::<Vec<_>>(), "{backend:?}: a before the rebind");
        assert_eq!(read_u32(&device, &d2), (100..164).map(|i| i * 2 + 1).collect::<Vec<_>>(), "{backend:?}: a after the rebind");
        assert_eq!(read_u32(&device, &d3), vec![2; 64], "{backend:?}: b after the rebind");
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
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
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
        list.build_tlas(&tlas, &instances[..1], BuildMode::Build).unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        if let Some(rt) = &rt {
            list.dispatch_rays(rt, 2, 1, 1, &[]).unwrap();
        }
        // A rebuild in the same list waits for the traces before it.
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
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

/// Writes `value` (0..=255, as UNORM) into every texel of u0 (8x8 threads per group).
fn fill_shader(value: u32) -> String {
    format!(
        r#"
RWTexture2D<float4> dst : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ dst[id.xy] = float4({value}.0 / 255.0, 0, 0, 1); }}
"#
    )
}

/// dst[y * 8 + x] = red of mip 1 at (x, y), read through the whole texture.
const READ_MIP1: &str = r#"
Texture2D<float4> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.y * 8 + id.x] = (uint)round(src.Load(int3(id.xy, 1)).r * 255.0); }
"#;

/// A mip view and its texture are one resource to the tracker: in one list, a dispatch writes
/// mip 1 through the view, a dispatch reads it through the texture, another write through the
/// view follows that read, and a copy of the texture's mip 1 reads the second write.
#[test]
fn mip_view_and_its_texture_in_one_list() {
    for device in devices() {
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(2)).unwrap();
        let level1 = texture.mip_view(1).unwrap();
        let out = gpu_u32(&device, &[0; 64]);
        let rb = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let fill = |value| device.create_compute(&shaders::hlsl(&fill_shader(value), "main", "cs_6_0"), ComputeDesc { uav: &[&level1], ..Default::default() }).unwrap();
        let (first, second) = (fill(51), fill(204));
        let read = device.create_compute(&shaders::hlsl(READ_MIP1, "main", "cs_6_0"), ComputeDesc { srv: &[&texture], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        list.dispatch(&read, 1, 1, 1, &[]).unwrap();
        list.dispatch(&second, 1, 1, 1, &[]).unwrap();
        list.copy(&texture, &rb, &CopyRegion { src_mip: 1, ..Default::default() }).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &out), vec![51; 64], "{:?}: read through the texture", device.backend());
        let texels: Vec<u8> = rb.readback2d(texture.mip_row_pitch(1), 8, 8, 4).unwrap()[..8 * 8 * 4].chunks(4).map(|c| c[0]).collect();
        assert_eq!(texels, vec![204; 64], "{:?}: copy of mip 1", device.backend());
        no_hazards(&device);
    }
}

/// A copy inside one buffer (between two halves) and between two mips of one texture (mip 0
/// zeroed through the texture, mip 1 filled through a view), each after writes in the same list.
/// wgpu cannot copy within one buffer (WebGPU forbids it): only the texture copy runs there.
#[test]
fn copies_within_one_resource() {
    for device in devices() {
        let buf = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(2)).unwrap();
        let level1 = texture.mip_view(1).unwrap();
        let fill = device.create_compute(&shaders::hlsl(&fill_shader(102), "main", "cs_6_0"), ComputeDesc { uav: &[&level1], ..Default::default() }).unwrap();
        let zero = device.create_compute(&shaders::hlsl(&fill_shader(0), "main", "cs_6_0"), ComputeDesc { uav: &[&texture], ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        // Overlapping ranges and one subresource onto itself are refused (the list stays usable).
        assert!(list.copy(&buf, &buf, &CopyRegion { size: 128, src_offset: 0, dst_offset: 64, ..Default::default() }).is_err());
        assert!(list.copy(&texture, &texture, &CopyRegion { width: 4, height: 4, depth: 1, dst_x: 4, ..Default::default() }).is_err());
        let within_buffer = device.backend() != BackendKind::Wgpu;
        if within_buffer {
            list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
            list.copy(&buf, &buf, &CopyRegion { size: 128, src_offset: 0, dst_offset: 128, ..Default::default() }).unwrap();
        }
        list.dispatch(&zero, 2, 2, 1, &[]).unwrap();
        list.dispatch(&fill, 1, 1, 1, &[]).unwrap();
        list.copy(&texture, &texture, &CopyRegion { width: 8, height: 8, depth: 1, src_mip: 1, dst_mip: 0, ..Default::default() }).unwrap();
        list.copy(&texture, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        if within_buffer {
            // 1..=64 after the dispatch, then the first half over the second.
            let expected: Vec<u32> = (0..64).map(|i| i % 32 + 1).collect();
            assert_eq!(read_u32(&device, &buf), expected, "{:?}: buffer", device.backend());
        }
        let pitch = texture.mip_row_pitch(0) as usize;
        let data = rb.readback(0, 0).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let red = data[y * pitch + x * 4];
                let want = if x < 8 && y < 8 { 102 } else { 0 };
                assert_eq!(red, want, "{:?}: texel ({x}, {y}) of mip 0", device.backend());
            }
        }
        no_hazards(&device);
    }
}

/// dst[i] = src[i] + 100, both picked from ResourceDescriptorHeap (bindless slots).
const BINDLESS_ADD: &str = r#"
static const uint SLOTS = 4;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint> src = ResourceDescriptorHeap[SLOTS + 0];
    RWStructuredBuffer<uint> dst = ResourceDescriptorHeap[2 * SLOTS + 0];
    dst[id.x] = src[id.x] + 100;
}
"#;

/// A bindless dispatch between tracked ones in one list: it reads what the first wrote, and the
/// last reads what it wrote (on D3D12 it runs in a segment of its own).
#[test]
fn bindless_dispatch_between_tracked_ones() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().bindless {
            eprintln!("{:?}: no bindless pipelines", device.backend());
            continue;
        }
        let a = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let b = gpu_u32(&device, &[0; 64]);
        let c = gpu_u32(&device, &[0; 64]);
        let d = gpu_u32(&device, &[0; 64]);
        let shader = shaders::hlsl(DOUBLE, "main", "cs_6_0");
        let first = device.create_compute(&shader, ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let bindless = match device.create_compute(&shaders::hlsl(BINDLESS_ADD, "main", "cs_6_6"), ComputeDesc { srv: &[&b], uav: &[&c], bindless: 4, ..Default::default() }) {
            Err(Error::Unsupported(m)) => {
                eprintln!("{:?}: {m}", device.backend());
                continue;
            }
            other => other.unwrap(),
        };
        let last = device.create_compute(&shader, ComputeDesc { srv: &[&c], uav: &[&d], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        list.dispatch(&bindless, 1, 1, 1, &[]).unwrap();
        list.dispatch(&last, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| ((i * 2 + 1) + 100) * 2 + 1).collect();
        assert_eq!(read_u32(&device, &d), expected, "{:?}", device.backend());
        no_hazards(&device);
    }
}

/// After a bindless dispatch (a segment of its own on D3D12), copies within one buffer and
/// within one texture that are those resources' first uses in the list.
#[test]
fn copies_within_one_resource_after_a_bindless_dispatch() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().bindless {
            eprintln!("{:?}: no bindless pipelines", device.backend());
            continue;
        }
        let a = gpu_u32(&device, &[7; 64]);
        let b = gpu_u32(&device, &[0; 64]);
        let bindless = match device.create_compute(&shaders::hlsl(BINDLESS_ADD, "main", "cs_6_6"), ComputeDesc { srv: &[&a], uav: &[&b], bindless: 4, ..Default::default() }) {
            Err(Error::Unsupported(m)) => {
                eprintln!("{:?}: {m}", device.backend());
                continue;
            }
            other => other.unwrap(),
        };
        let buf = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(2)).unwrap();
        let level1 = texture.mip_view(1).unwrap();
        // Mip 0 zeroed and mip 1 filled, before the list.
        device.create_compute(&shaders::hlsl(&fill_shader(0), "main", "cs_6_0"), ComputeDesc { uav: &[&texture], ..Default::default() }).unwrap().dispatch(2, 2, 1, &[]).unwrap();
        device.create_compute(&shaders::hlsl(&fill_shader(153), "main", "cs_6_0"), ComputeDesc { uav: &[&level1], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        let within_buffer = device.backend() != BackendKind::Wgpu;
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&bindless, 1, 1, 1, &[]).unwrap();
        if within_buffer {
            list.copy(&buf, &buf, &CopyRegion { size: 128, src_offset: 0, dst_offset: 128, ..Default::default() }).unwrap();
        }
        list.copy(&texture, &texture, &CopyRegion { width: 8, height: 8, depth: 1, src_mip: 1, dst_mip: 0, ..Default::default() }).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &b), vec![107; 64], "{:?}: bindless", device.backend());
        if within_buffer {
            assert_eq!(read_u32(&device, &buf), (0..64).map(|i| i % 32).collect::<Vec<_>>(), "{:?}: buffer", device.backend());
        }
        let texels = mip_texels(&device, &texture, 0, 0);
        for (i, t) in texels.iter().enumerate() {
            let (x, y) = (i % 16, i / 16);
            assert_eq!(t[0], if x < 8 && y < 8 { 153 } else { 0 }, "{:?}: texel ({x}, {y}) of mip 0", device.backend());
        }
        no_hazards(&device);
    }
}

/// Writes indirect dispatch arguments (2, 1, 1) and a payload (7) into `args`, then the
/// arguments of a draw of one triangle: args[4..8] = (3, 1, 0, 0).
const ARGS_WRITER: &str = r#"
RWStructuredBuffer<uint> args : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    args[0] = 2; args[1] = 1; args[2] = 1; args[3] = 7;
    args[4] = 3; args[5] = 1; args[6] = 0; args[7] = 0;
}
"#;

/// Reads the arguments buffer it was dispatched from, as a CBV and as an SRV:
/// out[group] = head.w * 100 + args[3] * 10 + group.
const ARGS_READER: &str = r#"
cbuffer Head : register(b0) { uint4 head; };
StructuredBuffer<uint> args : register(t0);
RWStructuredBuffer<uint> result : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) { result[group.x] = head.w * 100 + args[3] * 10 + group.x; }
"#;

/// A triangle on the left half, red where the pixel shader reads the draw's vertex count (3)
/// from the arguments buffer it is drawn from.
const ARGS_DRAW: &str = r#"
StructuredBuffer<uint> args : register(t0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-0.9, -0.9), float2(-0.5, 0.9), float2(-0.1, -0.9) };
    return float4(p[id % 3], 0, 1);
}
float4 ps() : SV_Target { return float4(args[4] == 3 ? 1 : 0, 0, 0, 1); }
"#;

/// An indirect dispatch (and draw) whose arguments buffer the pipeline also reads, as a CBV and
/// an SRV: one operation reads the buffer three ways, and each of those reads must see the
/// write before it (D3D12 needs INDIRECT_ARGUMENT in the merged state, Vulkan
/// INDIRECT_COMMAND_READ in the barrier). In a list after the write, and as one-shot calls.
#[test]
fn indirect_arguments_also_bound_as_cbv_and_srv() {
    for device in devices() {
        let backend = device.backend();
        let args = device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap();
        let writer = device.create_compute(&shaders::hlsl(ARGS_WRITER, "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let out = gpu_u32(&device, &[0; 4]);
        let reader = device.create_compute(&shaders::hlsl(ARGS_READER, "main", "cs_6_0"), ComputeDesc { cbv: &[&args], srv: &[&args], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.dispatch_indirect(&reader, &args, 0, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &out), vec![770, 771, 0, 0], "{backend:?}: list");
        no_hazards(&device);

        // One-shot calls: the write and the indirect dispatch in two submissions (the
        // submit-time fix-ups).
        let out2 = gpu_u32(&device, &[0; 4]);
        let reader2 = device.create_compute(&shaders::hlsl(ARGS_READER, "main", "cs_6_0"), ComputeDesc { cbv: &[&args], srv: &[&args], uav: &[&out2], ..Default::default() }).unwrap();
        writer.dispatch(1, 1, 1, &[]).unwrap();
        reader2.dispatch_indirect(&args, 0, &[]).unwrap();
        assert_eq!(read_u32(&device, &out2), vec![770, 771, 0, 0], "{backend:?}: one-shot");
        no_hazards(&device);

        if !device.capabilities().rasterizer || !shaders::dxc::available() {
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(ARGS_DRAW, "vs", "vs_6_0"), &shaders::hlsl(ARGS_DRAW, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&target], srv: &[&args], ..Default::default() })
            .unwrap();
        let mut list = device.create_command_list().unwrap();
        list.clear(&r, [0.0, 0.0, 0.0, 1.0]).unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.draw_indirect(&r, DrawIndirect::new(&args, 16), &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(slice_texels(&device, &target, 0)[16 * 64 + 16], [255, 0, 0, 255], "{backend:?}: draw");
        no_hazards(&device);
    }
}

/// A dispatch, a draw with other descriptor heaps, then the same dispatch again: the second
/// dispatch must get its descriptor tables again (D3D12 tables do not survive a heap change).
#[test]
fn dispatch_after_a_draw_with_other_heaps() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let backend = device.backend();
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let args = gpu_u32(&device, &[0, 0, 0, 0, 3, 0, 0, 0]);
        let target = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(ARGS_DRAW, "vs", "vs_6_0"), &shaders::hlsl(ARGS_DRAW, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&target], srv: &[&args], ..Default::default() })
            .unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &buf), vec![2; 64], "{backend:?}");
        assert_eq!(slice_texels(&device, &target, 0)[16 * 64 + 16], [255, 0, 0, 255], "{backend:?}: draw");
        no_hazards(&device);
    }
}

/// A feature the device lacks (an indirect draw count on wgpu and Metal) is refused when it is
/// recorded, before the list changes: the list stays usable.
#[test]
fn an_unsupported_feature_leaves_the_list_usable() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let backend = device.backend();
        let target = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(TRIANGLE, "vs", "vs_6_0"), &shaders::hlsl(TRIANGLE, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&target], push_size: 32, ..Default::default() })
            .unwrap();
        let args = gpu_u32(&device, &[3, 1, 0, 0]);
        let count = gpu_u32(&device, &[1]);
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        match list.draw_indirect(&r, DrawIndirect { count: Some((&count, 0)), ..DrawIndirect::new(&args, 0) }, &push([1.0, 0.0, 0.0, 1.0], 0.5)) {
            Err(Error::Unsupported(m)) => eprintln!("{backend:?}: {m}"),
            other => other.unwrap(),
        }
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &buf), vec![1; 64], "{backend:?}");
        no_hazards(&device);
    }
}

/// Upload and Readback buffers have fixed states: a copy within one is refused.
#[test]
fn copy_within_an_upload_or_readback_buffer_is_refused() {
    for device in devices() {
        for heap_type in [HeapType::Upload, HeapType::Readback] {
            let buf = device.create_buffer(BufferDesc { size: 256, heap_type, ..Default::default() }).unwrap();
            let region = CopyRegion { size: 128, src_offset: 0, dst_offset: 128, ..Default::default() };
            let mut list = device.create_command_list().unwrap();
            assert!(matches!(list.copy(&buf, &buf, &region), Err(Error::Value(_))), "{:?}: {heap_type:?}", device.backend());
            assert!(buf.copy_to(&buf, &region).is_err(), "{:?}: {heap_type:?} one-shot", device.backend());
        }
    }
}

/// 1000 dispatches one at a time, then 1000 in one list, twice: cold (first use of the device's
/// pools) and warm. Run with
/// `cargo test -p compushady --test command_list bench_list_versus_one_shot -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_list_versus_one_shot() {
    for device in devices() {
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        for round in ["cold", "warm"] {
            let t = std::time::Instant::now();
            for _ in 0..1000 {
                inc.dispatch(1, 1, 1, &[]).unwrap();
            }
            let one_shot = t.elapsed();
            let t = std::time::Instant::now();
            let mut list = device.create_command_list().unwrap();
            for _ in 0..1000 {
                list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
            }
            device.submit(list).unwrap().wait().unwrap();
            let listed = t.elapsed();
            println!("{:?} ({round}): 1000 one-shot dispatches {:?}, one list {:?}", device.backend(), one_shot, listed);
        }
        assert_eq!(read_u32(&device, &buf), vec![4000; 64], "{:?}", device.backend());
    }
}

/// Spec 2026-12-02 §8 tests 1 and 8: a dispatch writes (13, 7, 2) at offset 16 (not multiples of
/// Metal's 8 x 8 groups), and dispatch_rays_indirect in the same list launches exactly those
/// 182 rays. No user barrier: the tracker orders the write before the argument read.
#[test]
fn rays_indirect_args_written_by_a_dispatch() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[0; 8]);
        let writer = device.create_compute(&shaders::hlsl(args_writer(4, [13, 7, 2]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let cover = gpu_u32(&device, &[u32::MAX; 256]);
        let dims = gpu_u32(&device, &[u32::MAX; 4]);
        let rt = cover_raytracer(&device, &cover, &dims);
        let rb = device.create_buffer(BufferDesc { size: 256 * 4, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 16, &[]).unwrap();
        list.copy(&cover, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, expected_cover(13 * 7 * 2, 256), "{backend:?}");
        assert_eq!(read_u32(&device, &dims), vec![13, 7, 2, u32::MAX], "{backend:?}");
        debug_common::clean(&device);
    }
}

/// Final review I-2 (P1): test 1 with the arguments in a buffer placed in a heap. On Metal a
/// placed buffer is untracked, so the write and the argument read in the same compute encoder
/// are ordered only by the memory barrier the core's use of `args` brings.
#[test]
fn rays_indirect_args_placed_in_a_heap() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        if !device.capabilities().heaps {
            println!("skipped: {backend:?} has no heaps");
            continue;
        }
        let heap = device.create_heap(HeapType::Default, 1 << 16).unwrap();
        let args = device.create_buffer_placed(BufferDesc { size: 32, stride: 4, ..Default::default() }, Some((&heap, 0))).unwrap();
        gpu_u32(&device, &[0; 8]).copy_to(&args, &CopyRegion::default()).unwrap();
        let writer = device.create_compute(&shaders::hlsl(args_writer(4, [13, 7, 2]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let cover = gpu_u32(&device, &[u32::MAX; 256]);
        let dims = gpu_u32(&device, &[u32::MAX; 4]);
        let rt = cover_raytracer(&device, &cover, &dims);
        let rb = device.create_buffer(BufferDesc { size: 256 * 4, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 16, &[]).unwrap();
        list.copy(&cover, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, expected_cover(13 * 7 * 2, 256), "{backend:?}");
        assert_eq!(read_u32(&device, &dims), vec![13, 7, 2, u32::MAX], "{backend:?}");
        debug_common::clean(&device);
    }
}

/// Every ray adds one to `count[0]`.
const COUNT_LIBRARY: &str = r#"
RWStructuredBuffer<uint> count : register(u0);

[shader("raygeneration")]
void raygen()
{
    InterlockedAdd(count[0], 1);
}
"#;

/// Task 4 review minor 2: 631 indirect ray dispatches in one list take more than one patch chunk
/// (D3D12: 630 slots a chunk, so the last starts a second chunk and grows `patch_indirect`;
/// Metal: 256 slots a chunk, so the 257th starts the second). 630 dispatches of (1, 1, 1), then
/// one of (5, 1, 1): 635 rays.
#[test]
fn rays_indirect_past_one_patch_chunk() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[1, 1, 1, 5, 1, 1]);
        let count = gpu_u32(&device, &[0]);
        let rt = device.create_raytracer(&shaders::hlsl(COUNT_LIBRARY, "", "lib_6_3"), RayTracerDesc { raygen: "raygen", uav: &[&count], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        for _ in 0..630 {
            list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        }
        list.dispatch_rays_indirect(&rt, &args, 12, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &count), vec![635], "{backend:?}");
        debug_common::clean(&device);
    }
}

/// Spec 2026-12-02 §8 tests 3 and 8: two indirect ray dispatches in one list, from offsets 0 and
/// 12 of one buffer, into different UAVs (rebound between them: bindings are taken at record
/// time). On D3D12 the second reuses the first's patch chunk; on Metal it takes a second slot.
#[test]
fn two_rays_indirect_dispatches_in_one_list() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[4, 4, 1, 9, 1, 1]);
        let (cover_a, dims_a) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let (cover_b, dims_b) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover_a, &dims_a);
        let mut list = device.create_command_list().unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        rt.bind_uav(0, &cover_b).unwrap();
        rt.bind_uav(1, &dims_b).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 12, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &cover_a), expected_cover(16, 64), "{backend:?}: first");
        assert_eq!(read_u32(&device, &dims_a), vec![4, 4, 1, u32::MAX], "{backend:?}: first");
        assert_eq!(read_u32(&device, &cover_b), expected_cover(9, 64), "{backend:?}: second");
        assert_eq!(read_u32(&device, &dims_b), vec![9, 1, 1, u32::MAX], "{backend:?}: second");
        debug_common::clean(&device);
    }
}

/// Spec 2026-12-02 §8 test 7: on Metal a compute dispatch and dispatch_rays_indirect (its patch
/// kernel and the emulated kernel) share one compute encoder; other backends count no encoders.
#[test]
fn rays_indirect_shares_the_compute_encoder() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let args = gpu_u32(&device, &[0; 4]);
        let writer = device.create_compute(&shaders::hlsl(args_writer(0, [5, 3, 1]), "main", "cs_6_0"), ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let (cover, dims) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover, &dims);
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&writer, 1, 1, 1, &[]).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        assert_eq!(list.debug_encoder_count(), if backend == BackendKind::Metal { 1 } else { 0 }, "{backend:?}");
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &cover), expected_cover(15, 64), "{backend:?}");
        debug_common::clean(&device);
    }
}

/// `t[i] += 1` for 64 threads, the buffer picked by heap index from the push constant.
const HEAP_INCREMENT: &str = r#"
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[id.x] += 1;
}
"#;

/// Review I-1 (plan Q7): a heap compute dispatch between two indirect ray dispatches cuts a
/// D3D12 list into segments (before and after it), so the second ray dispatch takes the next
/// slot of the first's patch chunk in a later segment, where the chunk has decayed to COMMON.
/// Under GPU-based validation (W2) a wrong chunk state is a D3D12 error. Other backends fence
/// the heap dispatch; the results must hold there too.
#[test]
fn rays_indirect_across_a_segment_split() {
    for device in devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            Err(e) => panic!("{backend:?}: {e}"),
        };
        let shader = shaders::hlsl(HEAP_INCREMENT, "main", "cs_6_6");
        if let Err(e) = shader.compile(device.shader_binary_type()) {
            println!("skipped: {backend:?} cannot compile SM 6.6 heap access: {e}");
            continue;
        }
        let counts = gpu_u32(&device, &[0; 64]);
        let index = heap.add_uav(&counts).unwrap();
        let inc = device.create_compute(&shader, ComputeDesc { heap: Some(&heap), push_size: 4, ..Default::default() }).unwrap();
        let args = gpu_u32(&device, &[4, 4, 1, 9, 1, 1]);
        let (cover_a, dims_a) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let (cover_b, dims_b) = (gpu_u32(&device, &[u32::MAX; 64]), gpu_u32(&device, &[u32::MAX; 4]));
        let rt = cover_raytracer(&device, &cover_a, &dims_a);
        let mut list = device.create_command_list().unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &index.to_le_bytes()).unwrap();
        rt.bind_uav(0, &cover_b).unwrap();
        rt.bind_uav(1, &dims_b).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 12, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &cover_a), expected_cover(16, 64), "{backend:?}: before the split");
        assert_eq!(read_u32(&device, &dims_a), vec![4, 4, 1, u32::MAX], "{backend:?}: before the split");
        assert_eq!(read_u32(&device, &counts), vec![1; 64], "{backend:?}: the heap dispatch");
        assert_eq!(read_u32(&device, &cover_b), expected_cover(9, 64), "{backend:?}: after the split");
        assert_eq!(read_u32(&device, &dims_b), vec![9, 1, 1, u32::MAX], "{backend:?}: after the split");
        debug_common::clean(&device);
    }
}
