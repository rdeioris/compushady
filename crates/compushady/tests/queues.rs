//! Compute and copy queues (spec docs/superpowers/specs/2026-12-02-async-queues-design.md §9).
//!
//! The same tests run on every backend: where a queue cannot run concurrently with the main one
//! it aliases it, and the results are the same. Overlap is never asserted. With
//! `COMPUSHADY_TEST_DEBUG=1` every test fails on a validation report; on D3D12 the CPU-side
//! debug layer reports the cross-queue errors (1047, 1334, 537), and `COMPUSHADY_SYNC_VALIDATION=1`
//! adds GPU-based validation (resource states; it serialises the queues).
mod debug_common;

use compushady::*;
use debug_common::{clean, devices};

/// Without DXC the shader tests cannot run: say so and return true.
fn no_dxc() -> bool {
    if shaders::dxc::available() {
        return false;
    }
    println!("skipped: no dxc");
    true
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size) }.to_vec()
}

fn upload_buffer(device: &Device, data: &[u8]) -> Buffer {
    let up = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload(data, 0).unwrap();
    up
}

fn gpu_u32(device: &Device, values: &[u32]) -> Buffer {
    let staging = upload_buffer(device, &bytes(values));
    let buffer = device.create_buffer(BufferDesc { size: staging.size(), stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read_u32(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    words(&rb.readback(0, 0).unwrap())
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Mip 0 (and `plane`) of `t` as tightly packed rows of blocks, read on the main queue.
fn download(device: &Device, t: &Texture, plane: Plane) -> Vec<u8> {
    let l = t.plane_layout(0, plane).unwrap();
    let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_plane: plane, ..Default::default() }).unwrap();
    rb.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap()
}

/// An upload buffer holding `data` (tightly packed rows of blocks) laid out for mip 0 / `plane` of `t`.
fn staging_for(device: &Device, t: &Texture, plane: Plane, data: &[u8]) -> Buffer {
    let l = t.plane_layout(0, plane).unwrap();
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
    up
}

/// A slow writer (about 1 ms on a desktop GPU): one dependent chain of `ITER` multiply-adds per
/// thread, then `buf[i] += 1` (its value is written last).
const SLOW_INCREMENT: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = id.x;
    for (uint i = 0; i < ITER; i++)
        v = v * 1664525u + 1013904223u;
    buf[id.x] = buf[id.x] + 1 + (v == 0x7FFFFFFFu ? 1u : 0u);
}
"#;

fn slow_increment(device: &Device, buf: &Buffer) -> Compute {
    let shader = shaders::hlsl_with(SLOW_INCREMENT, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("ITER".into(), (1u32 << 18).to_string())], ..Default::default() });
    device.create_compute(&shader, ComputeDesc { uav: &[buf], ..Default::default() }).unwrap()
}

/// How `ping_pong` makes its buffer and its writer lists.
#[derive(Clone, Copy, Default)]
struct PingPong {
    /// The buffer is placed in a heap (Metal: untracked, ordered by fences within a queue only).
    placed: bool,
    /// Each writer list writes two timestamps around its dispatch (Metal: a trailing command
    /// buffer, the list's last).
    timestamps: bool,
}

/// `writer` lists on `write_kind` increment a 64-word buffer slowly; `reader` lists on
/// `read_kind` copy it into slot `i` of a readback buffer. 200 iterations back to back with no
/// host wait: slot `i` holds `i + 1` only if every read waited for its write and every write for
/// the read before it.
fn ping_pong(write_kind: QueueKind, read_kind: QueueKind) {
    ping_pong_with(write_kind, read_kind, PingPong::default());
}

fn ping_pong_with(write_kind: QueueKind, read_kind: QueueKind, how: PingPong) {
    if no_dxc() {
        return;
    }
    const N: u32 = 200;
    for device in devices() {
        if how.timestamps && !device.capabilities().timestamps {
            println!("skipped: {:?} has no timestamps", device.backend());
            continue;
        }
        if how.placed && !device.capabilities().heaps {
            println!("skipped: {:?} has no heaps", device.backend());
            continue;
        }
        let heap = how.placed.then(|| device.create_heap(HeapType::Default, 1 << 16).unwrap());
        let buf = match &heap {
            Some(heap) => {
                let buf = device.create_buffer_placed(BufferDesc { size: 256, stride: 4, ..Default::default() }, Some((heap, 0))).unwrap();
                upload_buffer(&device, &[0; 256]).copy_to(&buf, &CopyRegion::default()).unwrap();
                buf
            }
            None => gpu_u32(&device, &[0; 64]),
        };
        let inc = slow_increment(&device, &buf);
        let queries = how.timestamps.then(|| device.create_timestamps(2).unwrap());
        let rb = device.create_buffer(BufferDesc { size: 256 * N as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let (writer, reader) = (device.queue(write_kind), device.queue(read_kind));
        for i in 0..N {
            let mut w = device.create_command_list_for(write_kind).unwrap();
            if let Some(q) = &queries {
                w.write_timestamp(q, 0).unwrap();
            }
            w.dispatch(&inc, 1, 1, 1, &[]).unwrap();
            if let Some(q) = &queries {
                w.write_timestamp(q, 1).unwrap();
            }
            writer.submit(w).unwrap();
            let mut r = device.create_command_list_for(read_kind).unwrap();
            r.copy(&buf, &rb, &CopyRegion { size: 256, dst_offset: 256 * i as u64, ..Default::default() }).unwrap();
            reader.submit(r).unwrap();
        }
        device.wait_idle().unwrap();
        let got = words(&rb.readback(0, 0).unwrap());
        for i in 0..N as usize {
            assert!(got[i * 64..i * 64 + 64].iter().all(|v| *v == i as u32 + 1), "{:?}: iteration {i} read {:?}", device.backend(), &got[i * 64..i * 64 + 4]);
        }
        clean(&device);
    }
}

#[test]
fn compute_writes_main_reads() {
    ping_pong(QueueKind::Compute, QueueKind::Main);
}

#[test]
fn main_writes_compute_reads() {
    ping_pong(QueueKind::Main, QueueKind::Compute);
}

#[test]
fn compute_writes_copy_reads_placed() {
    ping_pong_with(QueueKind::Compute, QueueKind::Copy, PingPong { placed: true, ..Default::default() });
}

#[test]
fn main_writes_compute_reads_placed() {
    ping_pong_with(QueueKind::Main, QueueKind::Compute, PingPong { placed: true, ..Default::default() });
}

#[test]
fn compute_writes_main_reads_with_timestamps() {
    ping_pong_with(QueueKind::Compute, QueueKind::Main, PingPong { timestamps: true, ..Default::default() });
}

/// `ping_pong` with one recorded writer list on `write_kind`, submitted again at every iteration
/// (spec §4.6). The host waits for the writer's submission two before, so that D3D12 always has
/// a native copy free (its two copies take turns) and nothing replays where the backend
/// executes recorded lists again; the writer and the reader of the iteration before are still
/// in flight, so every cross-queue wait is the core's.
fn recorded_ping_pong(write_kind: QueueKind, read_kind: QueueKind) {
    if no_dxc() {
        return;
    }
    const N: u32 = 100;
    for device in devices() {
        if !device.capabilities().reusable_lists {
            println!("skipped: {:?} has no reusable lists", device.backend());
            continue;
        }
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = slow_increment(&device, &buf);
        let rb = device.create_buffer(BufferDesc { size: 256 * N as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut w = device.create_reusable_command_list_for(write_kind).unwrap();
        w.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        let writer = w.finish().unwrap();
        assert_eq!(writer.kind(), write_kind);
        let mut fences: Vec<Fence> = Vec::new();
        for i in 0..N as usize {
            if i >= 2 {
                fences[i - 2].wait().unwrap();
            }
            // Device::submit_recorded routes by kind; Queue::submit_recorded is the explicit form.
            let f = if i % 2 == 0 { device.submit_recorded(&writer) } else { device.queue(write_kind).submit_recorded(&writer) };
            fences.push(f.unwrap());
            let mut r = device.create_command_list_for(read_kind).unwrap();
            r.copy(&buf, &rb, &CopyRegion { size: 256, dst_offset: 256 * i as u64, ..Default::default() }).unwrap();
            device.queue(read_kind).submit(r).unwrap();
        }
        device.wait_idle().unwrap();
        let got = words(&rb.readback(0, 0).unwrap());
        for i in 0..N as usize {
            assert!(got[i * 64..i * 64 + 64].iter().all(|v| *v == i as u32 + 1), "{:?}: iteration {i} read {:?}", device.backend(), &got[i * 64..i * 64 + 4]);
        }
        if matches!(device.backend(), BackendKind::D3D12 | BackendKind::Vulkan) {
            assert_eq!((writer.debug_submit_count(), writer.debug_replays()), (N as u64, 0), "{:?}: native executions, replays", device.backend());
        }
        // On the wrong queue: refused, and the list stays usable.
        let other = if write_kind == QueueKind::Copy { QueueKind::Main } else { QueueKind::Copy };
        assert!(matches!(device.queue(other).submit_recorded(&writer), Err(Error::Value(_))), "{:?}", device.backend());
        device.queue(write_kind).submit_recorded(&writer).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &buf)[0], N + 1, "{:?}", device.backend());
        clean(&device);
    }
}

#[test]
fn recorded_compute_writes_main_reads() {
    recorded_ping_pong(QueueKind::Compute, QueueKind::Main);
}

#[test]
fn recorded_main_writes_compute_reads() {
    recorded_ping_pong(QueueKind::Main, QueueKind::Compute);
}

/// `out[t]` = the wrapping sum of `data[t + 1024 k]`.
const SUM: &str = r#"
StructuredBuffer<uint> data : register(t0);
RWStructuredBuffer<uint> out_ : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint s = 0;
    for (uint k = 0; k < COUNT; k++)
        s += data[id.x + 1024 * k];
    out_[id.x] = s;
}
"#;

#[test]
fn copy_upload_then_dispatch() {
    if no_dxc() {
        return;
    }
    const WORDS: usize = 16 << 20; // 64 MB
    for device in devices() {
        let data: Vec<u32> = (0..WORDS as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let up = upload_buffer(&device, &bytes(&data));
        let big = device.create_buffer(BufferDesc { size: up.size(), stride: 4, ..Default::default() }).unwrap();
        let out = device.create_buffer(BufferDesc { size: 4096, stride: 4, ..Default::default() }).unwrap();
        let shader = shaders::hlsl_with(SUM, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("COUNT".into(), (WORDS / 1024).to_string())], ..Default::default() });
        let sum = device.create_compute(&shader, ComputeDesc { srv: &[&big], uav: &[&out], ..Default::default() }).unwrap();
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        copy.copy(&up, &big, &CopyRegion::default()).unwrap();
        device.queue(QueueKind::Copy).submit(copy).unwrap();
        let mut main = device.create_command_list().unwrap();
        main.dispatch(&sum, 16, 1, 1, &[]).unwrap();
        device.submit(main).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..1024).map(|t| (0..WORDS / 1024).fold(0u32, |s, k| s.wrapping_add(data[t + 1024 * k]))).collect();
        assert_eq!(read_u32(&device, &out), expected, "{:?}", device.backend());
        clean(&device);
    }
}

/// One ray straight down from (0.25, 10, 0.25): writes t, or -1 on a miss.
const TRACE: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    result[0] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
}
"#;

fn geometry(v: &Buffer) -> BlasGeometry<'_> {
    BlasGeometry::Triangles { vertices: v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }
}

fn tri_at(y: f32) -> Vec<u8> {
    bytes(&[0.0f32, y, 0.0, 1.0, y, 0.0, 0.0, y, 1.0])
}

/// Two BLAS and TLAS pairs: in frame f the main queue traces pair f % 2 while the compute
/// queue moves the other pair's triangle to y = f + 1 and refits it; then they swap (spec
/// §4.5). Frame f sees its pair at y = f (refit in frame f - 1), t = 10 - f.
#[test]
fn refit_ping_pong() {
    if no_dxc() {
        return;
    }
    const FRAMES: usize = 8;
    for device in devices() {
        if !device.capabilities().raytracing {
            println!("skipped: {:?} has no ray tracing", device.backend());
            continue;
        }
        let updatable = AccelFlags { allow_update: true, ..Default::default() };
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let shader = shaders::hlsl(TRACE, "main", "cs_6_5");
        let pairs: Vec<(Buffer, Blas, Tlas)> = (0..2)
            .map(|_| {
                let v = upload_buffer(&device, &tri_at(0.0));
                let gv = device.create_buffer(BufferDesc { size: 36, ..Default::default() }).unwrap();
                v.copy_to(&gv, &CopyRegion::default()).unwrap();
                let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: updatable }).unwrap();
                let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: updatable }).unwrap();
                let mut list = device.create_command_list().unwrap();
                list.build_blas(&blas, &[geometry(&gv)], BuildMode::Build).unwrap();
                list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
                device.submit(list).unwrap().wait().unwrap();
                (gv, blas, tlas)
            })
            .collect();
        let staging: Vec<Buffer> = (0..FRAMES).map(|f| upload_buffer(&device, &tri_at(f as f32 + 1.0))).collect();
        let outs: Vec<Buffer> = (0..FRAMES).map(|_| device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() }).unwrap()).collect();
        let traces: Vec<[Compute; 2]> = outs.iter().map(|o| std::array::from_fn(|p| device.create_compute(&shader, ComputeDesc { srv: &[pairs[p].2.resource()], uav: &[o], ..Default::default() }).unwrap())).collect();
        let compute = device.queue(QueueKind::Compute);
        for f in 0..FRAMES {
            let (p, q) = (f % 2, 1 - f % 2);
            let mut refit = device.create_command_list_for(QueueKind::Compute).unwrap();
            refit.copy(&staging[f], &pairs[q].0, &CopyRegion::default()).unwrap();
            refit.build_blas(&pairs[q].1, &[geometry(&pairs[q].0)], BuildMode::Update).unwrap();
            refit.build_tlas(&pairs[q].2, &[TlasInstance::new(&pairs[q].1, TlasInstance::IDENTITY, 0)], BuildMode::Update).unwrap();
            compute.submit(refit).unwrap();
            let mut trace = device.create_command_list().unwrap();
            trace.dispatch(&traces[f][p], 1, 1, 1, &[]).unwrap();
            device.submit(trace).unwrap();
        }
        device.wait_idle().unwrap();
        for (f, o) in outs.iter().enumerate() {
            let t = f32::from_bits(read_u32(&device, o)[0]);
            assert!((t - (10.0 - f as f32)).abs() < 1e-4, "{:?}: frame {f} traced t = {t}", device.backend());
        }
        clean(&device);
    }
}

/// Builds from TLAS instances are tracked, not fenced (spec 2026-12-03-gpu-tlas-transforms,
/// Errata "Tracked, not fenced"): frame f's compute-queue list moves the triangle to
/// y = `height(f)`, refits the BLAS and writes the instance's transform (a lift of `lift(f)`); the
/// main queue then
/// updates the TLAS from the instances and traces, with no host wait in between. The main build
/// waits for the refit and the transform write only through the BLAS and the instances' buffer
/// it reads, and the next frame's refit and write wait for the main build and trace that read
/// them. Every frame sees its own refit and transform: t = 10 - height(f) - lift(f). `recorded`:
/// the main queue's update and trace are one recorded list, submitted every frame. `transforms`:
/// false leaves the transforms alone (lift 0), so only the BLAS orders the main build after the
/// refit.
fn instances_ping_pong(recorded: bool, transforms: bool) {
    if no_dxc() {
        return;
    }
    const FRAMES: usize = 48;
    // Consecutive frames differ in both, and the triangle stays below the ray's origin.
    let height = |f: usize| 1.0 + (f % 8) as f32 * 0.5;
    let lift = |f: usize| if transforms { (f % 4) as f32 * 0.125 } else { 0.0 };
    for device in devices() {
        if !device.capabilities().raytracing {
            println!("skipped: {:?} has no ray tracing", device.backend());
            continue;
        }
        let updatable = AccelFlags { allow_update: true, ..Default::default() };
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let shader = shaders::hlsl(TRACE, "main", "cs_6_5");
        let vertices = device.create_buffer(BufferDesc { size: 36, ..Default::default() }).unwrap();
        upload_buffer(&device, &tri_at(0.0)).copy_to(&vertices, &CopyRegion::default()).unwrap();
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: updatable }).unwrap();
        let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: updatable }).unwrap();
        let instances = device.create_tlas_instances(1).unwrap();
        instances.write(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_blas(&blas, &[geometry(&vertices)], BuildMode::Build).unwrap();
        list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let staging: Vec<Buffer> = (0..FRAMES).map(|f| upload_buffer(&device, &tri_at(height(f)))).collect();
        let lifts: Vec<Buffer> = (0..FRAMES).map(|f| upload_buffer(&device, &bytes(&[1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, lift(f), 0.0, 0.0, 1.0, 0.0]))).collect();
        let out = device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() }).unwrap();
        let results = device.create_buffer(BufferDesc { size: 4 * FRAMES as u64, ..Default::default() }).unwrap();
        let trace = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        let record = |list: &mut CommandList| {
            list.build_tlas_from(&tlas, &instances, BuildMode::Update).unwrap();
            list.dispatch(&trace, 1, 1, 1, &[]).unwrap();
        };
        let body = recorded.then(|| {
            let mut list = device.create_reusable_command_list().unwrap();
            record(&mut list);
            list.finish().unwrap()
        });
        let compute = device.queue(QueueKind::Compute);
        for f in 0..FRAMES {
            let mut moving = device.create_command_list_for(QueueKind::Compute).unwrap();
            moving.copy(&staging[f], &vertices, &CopyRegion::default()).unwrap();
            moving.build_blas(&blas, &[geometry(&vertices)], BuildMode::Update).unwrap();
            if transforms {
                moving.write_tlas_transforms(&instances, &lifts[f], 0, 0, 1).unwrap();
            }
            compute.submit(moving).unwrap();
            match &body {
                Some(body) => {
                    device.submit_recorded(body).unwrap();
                }
                None => {
                    let mut list = device.create_command_list().unwrap();
                    record(&mut list);
                    device.submit(list).unwrap();
                }
            }
            let mut keep = device.create_command_list().unwrap();
            keep.copy(&out, &results, &CopyRegion { size: 4, dst_offset: 4 * f as u64, ..Default::default() }).unwrap();
            device.submit(keep).unwrap();
        }
        device.wait_idle().unwrap();
        let got = read_u32(&device, &results);
        for (f, bits) in got.iter().enumerate() {
            let t = f32::from_bits(*bits);
            let want = 10.0 - height(f) - lift(f);
            assert!((t - want).abs() < 1e-4, "{:?}: frame {f} traced t = {t}, want {want} (recorded {recorded}, transforms {transforms})", device.backend());
        }
        clean(&device);
    }
}

#[test]
fn instances_ping_pong_one_shot() {
    instances_ping_pong(false, true);
}

#[test]
fn instances_ping_pong_recorded() {
    instances_ping_pong(true, true);
}

#[test]
fn instances_ping_pong_refit_only() {
    instances_ping_pong(false, false);
    instances_ping_pong(true, false);
}

/// A long compute-queue dispatch writes a buffer; its fence, the pipeline and the buffer are
/// dropped at once, then the main queue runs: no device loss, nothing reported.
#[test]
fn drop_while_in_flight() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        {
            let buf = gpu_u32(&device, &[0; 64]);
            let shader = shaders::hlsl_with(SLOW_INCREMENT, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("ITER".into(), (1u32 << 22).to_string())], ..Default::default() });
            let c = device.create_compute(&shader, ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
            let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
            let fence = device.queue(QueueKind::Compute).submit(list).unwrap();
            drop(fence);
            drop(c);
            drop(buf);
        }
        let other = gpu_u32(&device, &[7; 64]);
        let inc = slow_increment(&device, &other);
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &other), vec![8; 64], "{:?}", device.backend());
        device.wait_idle().unwrap();
        clean(&device);
    }
}

/// A full-screen triangle whose vertices the vertex shader reads from `verts`.
const PULL: &str = r#"
StructuredBuffer<float2> verts : register(t0);
float4 vs(uint id : SV_VertexID) : SV_Position { return float4(verts[id], 0, 1); }
float4 ps() : SV_Target { return float4(1, 1, 1, 1); }
"#;

const OVERWRITE: &str = r#"
RWStructuredBuffer<float2> verts : register(u0);
[numthreads(3, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { verts[id.x] = float2(5, 5 + id.x); }
"#;

/// A buffer read by a draw on main (vertex pulling), then written on the compute queue, then
/// read back (Vulkan stage masks across families, spec §6.2).
#[test]
fn draw_read_then_compute_write() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no rasterizer", device.backend());
            continue;
        }
        let verts = device.create_buffer(BufferDesc { size: 24, stride: 8, ..Default::default() }).unwrap();
        upload_buffer(&device, &bytes(&[-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0])).copy_to(&verts, &CopyRegion::default()).unwrap();
        let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device.create_rasterizer(&shaders::hlsl(PULL, "vs", "vs_6_0"), &shaders::hlsl(PULL, "ps", "ps_6_0"), RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], srv: &[&verts], ..Default::default() }).unwrap();
        let w = device.create_compute(&shaders::hlsl(OVERWRITE, "main", "cs_6_0"), ComputeDesc { uav: &[&verts], ..Default::default() }).unwrap();
        let mut draw = device.create_command_list().unwrap();
        draw.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        draw.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        draw.end_render().unwrap();
        device.submit(draw).unwrap();
        let mut write = device.create_command_list_for(QueueKind::Compute).unwrap();
        write.dispatch(&w, 1, 1, 1, &[]).unwrap();
        device.submit(write).unwrap();
        let v: Vec<f32> = read_u32(&device, &verts).into_iter().map(f32::from_bits).collect();
        assert_eq!(v, vec![5.0, 5.0, 5.0, 6.0, 5.0, 7.0], "{:?}", device.backend());
        assert!(download(&device, &target, Plane::All).chunks(4).all(|p| p == [255; 4]), "{:?}: the draw read the old vertices", device.backend());
        clean(&device);
    }
}

const SAMPLE_DEPTH: &str = r#"
Texture2D<float> depth : register(t0);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main() { out_[0] = depth.Load(int3(1, 1, 0)); }
"#;

/// A depth texture rendered on main, then sampled by a dispatch on the compute queue. On D3D12
/// a COMPUTE list cannot name the depth texture's state: a transition list moves it first.
#[test]
fn depth_to_compute() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let caps = device.format_caps(Format::D32_FLOAT);
        if !(caps.depth && caps.sampled) || !device.capabilities().rasterizer {
            println!("skipped: {:?}: D32_FLOAT depth and sampled ({caps:?})", device.backend());
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
        let d = t.view(&ViewDesc::new().with_plane(Plane::Depth)).unwrap();
        let out = device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(SAMPLE_DEPTH, "main", "cs_6_0"), ComputeDesc { srv: &[&d], uav: &[&out], ..Default::default() }).unwrap();
        let mut render = device.create_command_list().unwrap();
        render.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Clear(0.5), store: true, stencil: Load::DontCare, resolve: None }) }).unwrap();
        render.end_render().unwrap();
        device.submit(render).unwrap();
        let before = device.transition_list_count();
        let mut sample = device.create_command_list_for(QueueKind::Compute).unwrap();
        sample.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(sample).unwrap().wait().unwrap();
        assert_eq!(f32::from_bits(read_u32(&device, &out)[0]), 0.5, "{:?}", device.backend());
        if device.backend() == BackendKind::D3D12 {
            assert!(device.transition_list_count() > before, "D3d12: no transition list before the compute queue's sample");
        }
        clean(&device);
    }
}

/// `out[0] = Y at (0, 0)`, `out[1..3] = UV at (0, 0)`, as UNORM bytes.
const NV12_READ: &str = r#"
Texture2D<float> y : register(t0);
Texture2D<float2> uv : register(t1);
RWStructuredBuffer<uint> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = (uint)round(y.Load(int3(0, 0, 0)) * 255);
    float2 c = uv.Load(int3(0, 0, 0));
    out_[1] = (uint)round(c.x * 255);
    out_[2] = (uint)round(c.y * 255);
}
"#;

/// A planar texture sampled on main, uploaded on the copy queue, sampled on main again. On
/// D3D12 the copy list needs the texture in COMMON (a transition list moves it) and records no
/// transition.
#[test]
fn planar_upload_on_copy() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let caps = device.format_caps(Format::NV12);
        if !(caps.sampled && caps.copy) {
            println!("skipped: {:?}: NV12 sampled and copy ({caps:?})", device.backend());
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(8, 8, Format::NV12)).unwrap();
        let (y, uv) = (t.view(&ViewDesc::new().with_plane(Plane::Y)).unwrap(), t.view(&ViewDesc::new().with_plane(Plane::Uv)).unwrap());
        staging_for(&device, &t, Plane::Y, &[200; 64]).copy_to(&t, &CopyRegion { dst_plane: Plane::Y, ..Default::default() }).unwrap();
        staging_for(&device, &t, Plane::Uv, &[10, 20].repeat(16)).copy_to(&t, &CopyRegion { dst_plane: Plane::Uv, ..Default::default() }).unwrap();
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let read = device.create_compute(&shaders::hlsl(NV12_READ, "main", "cs_6_0"), ComputeDesc { srv: &[&y, &uv], uav: &[&out], ..Default::default() }).unwrap();
        let mut first = device.create_command_list().unwrap();
        first.dispatch(&read, 1, 1, 1, &[]).unwrap();
        device.submit(first).unwrap();
        assert_eq!(read_u32(&device, &out), vec![200, 10, 20], "{:?}: before the upload", device.backend());
        let before = device.transition_list_count();
        let ys = staging_for(&device, &t, Plane::Y, &[90; 64]);
        let uvs = staging_for(&device, &t, Plane::Uv, &[30, 40].repeat(16));
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        copy.copy(&ys, &t, &CopyRegion { dst_plane: Plane::Y, ..Default::default() }).unwrap();
        copy.copy(&uvs, &t, &CopyRegion { dst_plane: Plane::Uv, ..Default::default() }).unwrap();
        assert_eq!(copy.barrier_count(), 0, "{:?}: barriers on the copy list", device.backend());
        device.submit(copy).unwrap();
        let mut second = device.create_command_list().unwrap();
        second.dispatch(&read, 1, 1, 1, &[]).unwrap();
        device.submit(second).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &out), vec![90, 30, 40], "{:?}: after the upload on the copy queue", device.backend());
        if device.backend() == BackendKind::D3D12 {
            assert!(device.transition_list_count() > before, "D3d12: no transition list before the copy queue's upload");
        }
        clean(&device);
    }
}

/// `out[i] = b[i] + t[i, 0]` after a slow loop.
const READ_BOTH: &str = r#"
StructuredBuffer<uint> b : register(t0);
Texture2D<uint> t : register(t1);
RWStructuredBuffer<uint> out_ : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = id.x;
    for (uint i = 0; i < ITER; i++)
        v = v * 1664525u + 1013904223u;
    out_[id.x] = b[id.x] + t.Load(int3(id.x, 0, 0)) + (v == 0x7FFFFFFFu ? 1u : 0u);
}
"#;

const WRITE_BOTH: &str = r#"
RWStructuredBuffer<uint> b : register(u0);
RWTexture2D<uint> t : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    b[id.x] = 1000 + id.x;
    t[uint2(id.x, 0)] = 2000 + id.x;
}
"#;

/// A buffer and a colour (simultaneous-access) texture read by slow dispatches on main and on
/// the compute queue at once, then a compute list that reads them and then writes them (an
/// in-list transition: it waits for main's read). On D3D12 no ERROR 1047 (spec §6.1).
#[test]
fn concurrent_reads() {
    concurrent_reads_with(false);
}

/// `concurrent_reads` with the two compute lists recorded (spec §4.6): on D3D12 the recorded
/// body tells which explicit transitions it records, as a one-shot list does.
#[test]
fn concurrent_reads_recorded() {
    concurrent_reads_with(true);
}

fn concurrent_reads_with(recorded: bool) {
    if no_dxc() {
        return;
    }
    for device in devices() {
        if recorded && !device.capabilities().reusable_lists {
            println!("skipped: {:?} has no reusable lists", device.backend());
            continue;
        }
        let compute_list = || if recorded { device.create_reusable_command_list_for(QueueKind::Compute) } else { device.create_command_list_for(QueueKind::Compute) }.unwrap();
        let submit = |list: CommandList| -> Fence {
            if recorded {
                let r = list.finish().unwrap();
                let f = device.queue(QueueKind::Compute).submit_recorded(&r).unwrap();
                if matches!(device.backend(), BackendKind::D3D12 | BackendKind::Vulkan) {
                    assert_eq!(r.debug_replays(), 0, "{:?}", device.backend());
                }
                f
            } else {
                device.submit(list).unwrap()
            }
        };
        if !device.format_caps(Format::R32_UINT).storage {
            println!("skipped: {:?}: R32_UINT storage", device.backend());
            continue;
        }
        let b = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let t = device.create_texture(TextureDesc::d2(64, 1, Format::R32_UINT)).unwrap();
        staging_for(&device, &t, Plane::All, &bytes(&(0..64u32).map(|i| 100 * i).collect::<Vec<_>>())).copy_to(&t, &CopyRegion::default()).unwrap();
        let read_shader = shaders::hlsl_with(READ_BOTH, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("ITER".into(), (1u32 << 18).to_string())], ..Default::default() });
        let outs: Vec<Buffer> = (0..3).map(|_| device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap()).collect();
        let reads: Vec<Compute> = outs.iter().map(|o| device.create_compute(&read_shader, ComputeDesc { srv: &[&b, &t], uav: &[o], ..Default::default() }).unwrap()).collect();
        let write = device.create_compute(&shaders::hlsl(WRITE_BOTH, "main", "cs_6_0"), ComputeDesc { uav: &[&b, &t], ..Default::default() }).unwrap();
        let mut main = device.create_command_list().unwrap();
        main.dispatch(&reads[0], 1, 1, 1, &[]).unwrap();
        device.submit(main).unwrap();
        let mut compute = compute_list();
        compute.dispatch(&reads[1], 1, 1, 1, &[]).unwrap();
        submit(compute);
        let mut both = compute_list();
        both.dispatch(&reads[2], 1, 1, 1, &[]).unwrap();
        both.dispatch(&write, 1, 1, 1, &[]).unwrap();
        submit(both);
        device.wait_idle().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| i + 100 * i).collect();
        for (k, o) in outs.iter().enumerate() {
            assert_eq!(read_u32(&device, o), expected, "{:?}: read {k}", device.backend());
        }
        assert_eq!(read_u32(&device, &b), (1000..1064).collect::<Vec<_>>(), "{:?}: buffer written", device.backend());
        assert_eq!(words(&download(&device, &t, Plane::All)), (2000..2064).collect::<Vec<_>>(), "{:?}: texture written", device.backend());
        clean(&device);
    }
}

/// Uploads on the copy queue to a colour texture, a planar texture and a buffer, and a buffer
/// copied into and then out of in one copy list; then read on main. On D3D12 no ERROR 1334.
#[test]
fn copy_list_uploads() {
    for device in devices() {
        let colour = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let rgba: Vec<u8> = (0..1024u32).map(|i| (i * 7) as u8).collect();
        let planar = {
            let caps = device.format_caps(Format::NV12);
            if caps.copy { Some(device.create_texture(TextureDesc::d2(8, 8, Format::NV12)).unwrap()) } else {
                println!("skipped: {:?}: NV12 copy ({caps:?})", device.backend());
                None
            }
        };
        let data: Vec<u32> = (0..1024).map(|i| i * 3 + 1).collect();
        let buffer = device.create_buffer(BufferDesc { size: 4096, ..Default::default() }).unwrap();
        let through = device.create_buffer(BufferDesc { size: 4096, ..Default::default() }).unwrap();
        let out = device.create_buffer(BufferDesc { size: 4096, ..Default::default() }).unwrap();
        let (cs, bs) = (staging_for(&device, &colour, Plane::All, &rgba), upload_buffer(&device, &bytes(&data)));
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        copy.copy(&cs, &colour, &CopyRegion::default()).unwrap();
        let planar_staging = planar.as_ref().map(|p| (staging_for(&device, p, Plane::Y, &[77; 64]), staging_for(&device, p, Plane::Uv, &[5, 6].repeat(16))));
        if let (Some(p), Some((ys, uvs))) = (&planar, &planar_staging) {
            copy.copy(ys, p, &CopyRegion { dst_plane: Plane::Y, ..Default::default() }).unwrap();
            copy.copy(uvs, p, &CopyRegion { dst_plane: Plane::Uv, ..Default::default() }).unwrap();
        }
        copy.copy(&bs, &buffer, &CopyRegion::default()).unwrap();
        copy.copy(&bs, &through, &CopyRegion::default()).unwrap();
        copy.copy(&through, &out, &CopyRegion::default()).unwrap();
        device.queue(QueueKind::Copy).submit(copy).unwrap();
        assert_eq!(download(&device, &colour, Plane::All), rgba, "{:?}: colour texture", device.backend());
        if let Some(p) = &planar {
            assert_eq!(download(&device, p, Plane::Y), vec![77; 64], "{:?}: Y plane", device.backend());
            assert_eq!(download(&device, p, Plane::Uv), [5, 6].repeat(16), "{:?}: UV plane", device.backend());
        }
        assert_eq!(read_u32(&device, &buffer), data, "{:?}: buffer", device.backend());
        assert_eq!(read_u32(&device, &out), data, "{:?}: buffer copied in and out in one copy list", device.backend());
        clean(&device);
    }
}

/// Work on every queue, then `wait_idle`: every fence is done.
#[test]
fn wait_idle_drains() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let a = gpu_u32(&device, &[0; 64]);
        let b = gpu_u32(&device, &[0; 64]);
        let (ia, ib) = (slow_increment(&device, &a), slow_increment(&device, &b));
        let mut main = device.create_command_list().unwrap();
        main.dispatch(&ia, 1, 1, 1, &[]).unwrap();
        let mut compute = device.create_command_list_for(QueueKind::Compute).unwrap();
        compute.dispatch(&ib, 1, 1, 1, &[]).unwrap();
        let up = upload_buffer(&device, &[1; 1 << 20]);
        let c = device.create_buffer(BufferDesc { size: 1 << 20, ..Default::default() }).unwrap();
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        copy.copy(&up, &c, &CopyRegion::default()).unwrap();
        let fences = [device.submit(main).unwrap(), device.submit(compute).unwrap(), device.submit(copy).unwrap()];
        device.wait_idle().unwrap();
        for (k, f) in fences.iter().enumerate() {
            assert!(f.is_done(), "{:?}: fence {k} not done after wait_idle", device.backend());
        }
        clean(&device);
    }
}

/// Copies in one list on each queue: 16 MB into a buffer, then 64 KB into its tail (write after
/// write), then the head and the tail out (read after write); and a planar texture's Y plane
/// uploaded and read back in the same list (on D3D12 COPY lists the texture stays in COMMON
/// and the list is split between the two, spec §6.1). Two copies in one COPY list overlap
/// unless something orders them.
#[test]
fn copies_in_one_list_stay_in_order() {
    const BIG: usize = 4 << 20; // words: 16 MB
    const TAIL: usize = 16 << 10; // words: 64 KB
    for device in devices() {
        let a: Vec<u32> = (0..BIG as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let c: Vec<u32> = (0..TAIL as u32).map(|i| !i).collect();
        let (ua, uc) = (upload_buffer(&device, &bytes(&a)), upload_buffer(&device, &bytes(&c)));
        let planar = device.format_caps(Format::NV12).copy.then(|| device.create_texture(TextureDesc::d2(8, 8, Format::NV12)).unwrap());
        for kind in QueueKind::ALL {
            let b = device.create_buffer(BufferDesc { size: ua.size(), ..Default::default() }).unwrap();
            let rb = device.create_buffer(BufferDesc { size: 8 * TAIL as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            let tail = 4 * (BIG - TAIL) as u64;
            let mut list = device.create_command_list_for(kind).unwrap();
            list.copy(&ua, &b, &CopyRegion::default()).unwrap();
            list.copy(&uc, &b, &CopyRegion { size: 4 * TAIL as u64, dst_offset: tail, ..Default::default() }).unwrap();
            list.copy(&b, &rb, &CopyRegion { size: 4 * TAIL as u64, ..Default::default() }).unwrap();
            list.copy(&b, &rb, &CopyRegion { size: 4 * TAIL as u64, src_offset: tail, dst_offset: 4 * TAIL as u64, ..Default::default() }).unwrap();
            let y = planar.as_ref().map(|t| {
                let l = t.plane_layout(0, Plane::Y).unwrap();
                let ys = staging_for(&device, t, Plane::Y, &(0..64).map(|v| v as u8 * 3).collect::<Vec<_>>());
                let yrb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
                list.copy(&ys, t, &CopyRegion { dst_plane: Plane::Y, ..Default::default() }).unwrap();
                list.copy(t, &yrb, &CopyRegion { src_plane: Plane::Y, ..Default::default() }).unwrap();
                (ys, yrb, l)
            });
            device.queue(kind).submit(list).unwrap().wait().unwrap();
            let got = words(&rb.readback(0, 0).unwrap());
            assert!(got[..TAIL] == a[..TAIL], "{:?} {kind:?}: the head", device.backend());
            assert!(got[TAIL..] == c[..], "{:?} {kind:?}: the tail written last", device.backend());
            if let Some((_, yrb, l)) = y {
                let got = yrb.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
                assert_eq!(got, (0..64).map(|v| v as u8 * 3).collect::<Vec<_>>(), "{:?} {kind:?}: Y plane read back in the same list", device.backend());
            }
        }
        clean(&device);
    }
}

/// Each device says which queues it runs concurrently (the logs show them per machine), and a
/// copy queue that writes timestamps needs a device that does.
#[test]
fn capabilities_name_the_queues() {
    for device in devices() {
        let caps = device.capabilities();
        println!("{:?} {}: async_compute {} copy_queue {} copy_timestamps {}", device.backend(), device.info().name, caps.async_compute, caps.copy_queue, caps.copy_timestamps);
        assert!(!caps.copy_timestamps || caps.timestamps, "{:?}: copy timestamps without timestamps", device.backend());
        for kind in [QueueKind::Main, QueueKind::Compute, QueueKind::Copy] {
            assert_eq!(device.queue(kind).kind(), kind);
        }
    }
}

/// Little-endian u64 ticks.
fn ticks(b: &[u8]) -> Vec<u64> {
    b.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A pair of timestamps around a dispatch on the compute queue (slots 0, 1), resolved on the
/// main queue, and around a 16 MB copy on the copy queue (slots 2, 3, with
/// `Capabilities::copy_timestamps`), resolved on the copy queue (copy-list slots resolve on copy
/// lists only, spec 2026-12-02-async-queues §5). Neither resolve waits on the host: the core
/// makes each wait for its writer. Each interval, in its queue's period, is positive and under
/// a second.
#[test]
fn timestamps_on_each_queue() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let caps = device.capabilities();
        if !caps.timestamps {
            println!("skipped: {:?} has no timestamps", device.backend());
            continue;
        }
        let queries = device.create_timestamps(4).unwrap();
        let buf = gpu_u32(&device, &[0; 64]);
        let slow = slow_increment(&device, &buf);
        let mut compute = device.create_command_list_for(QueueKind::Compute).unwrap();
        compute.write_timestamp(&queries, 0).unwrap();
        compute.dispatch(&slow, 1, 1, 1, &[]).unwrap();
        compute.write_timestamp(&queries, 1).unwrap();
        let up = upload_buffer(&device, &[7; 16 << 20]);
        let big = device.create_buffer(BufferDesc { size: up.size(), ..Default::default() }).unwrap();
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        if caps.copy_timestamps {
            copy.write_timestamp(&queries, 2).unwrap();
        }
        copy.copy(&up, &big, &CopyRegion::default()).unwrap();
        if caps.copy_timestamps {
            copy.write_timestamp(&queries, 3).unwrap();
        }
        device.submit(compute).unwrap();
        device.submit(copy).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut main = device.create_command_list().unwrap();
        main.resolve_timestamps(&queries, 0..2, &rb, 0).unwrap();
        let main_fence = device.submit(main).unwrap();
        let copy_fence = if caps.copy_timestamps {
            let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
            copy.resolve_timestamps(&queries, 2..4, &rb, 16).unwrap();
            Some(device.submit(copy).unwrap())
        } else {
            None
        };
        main_fence.wait().unwrap();
        if let Some(f) = copy_fence {
            f.wait().unwrap();
        }
        let t = ticks(&rb.readback(0, 0).unwrap());
        let mut pairs = vec![(QueueKind::Compute, t[0], t[1])];
        if caps.copy_timestamps {
            pairs.push((QueueKind::Copy, t[2], t[3]));
        }
        for (kind, start, end) in pairs {
            let period = device.queue(kind).timestamp_period_ns();
            assert!(period > 0.0, "{:?} {kind:?}: period {period}", device.backend());
            let ns = end.wrapping_sub(start) as f64 * period;
            println!("{:?} {kind:?}: {ns:.0} ns ({period} ns per tick)", device.backend());
            assert!(end > start && ns < 1e9, "{:?} {kind:?}: ticks {start} -> {end}", device.backend());
        }
        clean(&device);
    }
}

/// `Queue::timestamp_period_ns` is 0.0 where a queue's lists cannot write timestamps: the copy
/// queue without `copy_timestamps`, every queue without `timestamps`.
#[test]
fn timestamp_period_is_zero_without_timestamps() {
    for device in devices() {
        let caps = device.capabilities();
        let periods: Vec<f64> = QueueKind::ALL.iter().map(|k| device.queue(*k).timestamp_period_ns()).collect();
        println!("{:?}: periods {periods:?}", device.backend());
        if !caps.timestamps {
            assert!(periods.iter().all(|p| *p == 0.0), "{:?}: {periods:?}", device.backend());
            continue;
        }
        assert!(periods[0] > 0.0 && periods[0] == device.timestamp_period_ns(), "{:?}: {periods:?}", device.backend());
        assert_eq!(periods[2] > 0.0, caps.copy_timestamps, "{:?}: {periods:?}", device.backend());
        if !caps.copy_timestamps {
            let queries = device.create_timestamps(2).unwrap();
            let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
            assert!(matches!(copy.write_timestamp(&queries, 0), Err(Error::Value(_))), "{:?}", device.backend());
        }
    }
}

/// On a copy list (with `copy_timestamps`), a resolve of slots written and unwritten: the
/// unwritten ones read 0 (D3D12: WriteBufferImmediate on a COPY list, its destination in
/// COMMON), the written ones in order.
#[test]
fn resolve_unwritten_on_copy() {
    for device in devices() {
        if !device.capabilities().copy_timestamps {
            println!("skipped: {:?} has no copy timestamps", device.backend());
            continue;
        }
        let up = upload_buffer(&device, &[3; 4 << 20]);
        let big = device.create_buffer(BufferDesc { size: up.size(), ..Default::default() }).unwrap();
        for dst_heap in [HeapType::Readback, HeapType::Default] {
            let queries = device.create_timestamps(4).unwrap();
            let rb = device.create_buffer(BufferDesc { size: 32, heap_type: dst_heap, ..Default::default() }).unwrap();
            let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
            copy.write_timestamp(&queries, 0).unwrap();
            copy.copy(&up, &big, &CopyRegion::default()).unwrap();
            copy.write_timestamp(&queries, 2).unwrap();
            copy.resolve_timestamps(&queries, 0..4, &rb, 0).unwrap();
            device.submit(copy).unwrap().wait().unwrap();
            let t = match dst_heap {
                HeapType::Readback => ticks(&rb.readback(0, 0).unwrap()),
                _ => {
                    let out = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
                    rb.copy_to(&out, &CopyRegion::default()).unwrap();
                    ticks(&out.readback(0, 0).unwrap())
                }
            };
            assert_eq!((t[1], t[3]), (0, 0), "{:?} {dst_heap:?}: unwritten slots {t:?}", device.backend());
            assert!(t[0] > 0 && t[2] >= t[0], "{:?} {dst_heap:?}: written slots {t:?}", device.backend());
            // A slot a main list wrote last cannot be resolved on a copy list (D3D12 ERROR 733);
            // the refusal leaves the list usable.
            let mut main = device.create_command_list().unwrap();
            main.write_timestamp(&queries, 1).unwrap();
            device.submit(main).unwrap();
            let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
            assert!(matches!(copy.resolve_timestamps(&queries, 0..4, &rb, 0), Err(Error::Value(_))), "{:?}", device.backend());
            copy.resolve_timestamps(&queries, 2..4, &rb, 16).unwrap();
            device.submit(copy).unwrap().wait().unwrap();
            let again = match dst_heap {
                HeapType::Readback => ticks(&rb.readback(0, 0).unwrap()),
                _ => {
                    let out = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
                    rb.copy_to(&out, &CopyRegion::default()).unwrap();
                    ticks(&out.readback(0, 0).unwrap())
                }
            };
            assert!(again == t, "{:?} {dst_heap:?}: {again:?} after {t:?}", device.backend());
        }
        clean(&device);
    }
}

/// Slots written on the copy queue cannot be resolved on the main or compute queue (D3D12
/// resolves a COPY_QUEUE_TIMESTAMP heap on COPY lists only, ERROR 733): `Error::Value`, the list
/// stays usable, and the same range resolves on the copy queue, next to slots written on main
/// resolved on main.
#[test]
fn resolve_copy_slots_on_main() {
    for device in devices() {
        if !device.capabilities().copy_timestamps {
            println!("skipped: {:?} has no copy timestamps", device.backend());
            continue;
        }
        let queries = device.create_timestamps(4).unwrap();
        let up = upload_buffer(&device, &[5; 4 << 20]);
        let big = device.create_buffer(BufferDesc { size: up.size(), ..Default::default() }).unwrap();
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        copy.write_timestamp(&queries, 0).unwrap();
        copy.copy(&up, &big, &CopyRegion::default()).unwrap();
        copy.write_timestamp(&queries, 1).unwrap();
        device.submit(copy).unwrap();
        let mut main = device.create_command_list().unwrap();
        main.write_timestamp(&queries, 2).unwrap();
        device.submit(main).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for kind in [QueueKind::Main, QueueKind::Compute] {
            let mut list = device.create_command_list_for(kind).unwrap();
            assert!(matches!(list.resolve_timestamps(&queries, 0..4, &rb, 0), Err(Error::Value(_))), "{:?} {kind:?}", device.backend());
            list.resolve_timestamps(&queries, 2..4, &rb, 16).unwrap();
            device.submit(list).unwrap().wait().unwrap();
        }
        let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
        copy.resolve_timestamps(&queries, 0..2, &rb, 0).unwrap();
        device.submit(copy).unwrap().wait().unwrap();
        let t = ticks(&rb.readback(0, 0).unwrap());
        assert!(t[0] > 0 && t[1] >= t[0] && t[2] > 0 && t[3] == 0, "{:?}: {t:?}", device.backend());
        clean(&device);
    }
}
