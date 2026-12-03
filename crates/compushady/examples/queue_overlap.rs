//! How much the compute and copy queues overlap the main queue, through compushady.
//!
//! Three workloads, each a job A on the main queue and a job B on another queue:
//! 1. A: a ray query dispatch of about 10 ms (65,536 threads tracing vertical rays through a TLAS
//!    of 10,000 instances of a 512-triangle BLAS); B: a rebuild of another TLAS over the same
//!    10,000 instances, on the compute queue. B reads the BLAS that A traces, so neither waits.
//! 2. A: the same dispatch; B: a 256 MB copy from an upload buffer, on the copy queue.
//! 3. A and B: two independent dispatches of about 5 ms each (a dependent chain of multiply-adds),
//!    B on the compute queue.
//!
//! Without ray tracing, A of workload 2 is a 10 ms spin dispatch and workload 1 is skipped.
//!
//! Each rep runs A alone, B alone, A and B back to back on the main queue ("one queue"), and A on
//! the main queue with B on its own ("two queues"). Wall time runs from the first submission to
//! the last fence; the lists are recorded before it starts. Where the queue's lists can write
//! timestamps, each list writes one at its start and one at its end, and "overlap" is the
//! intersection of A's and B's GPU intervals in the two-queue run divided by the shorter one (1.0:
//! the shorter ran entirely inside the other). The tables give medians over the reps of a round.
//!
//!     cargo run --release -p compushady --example queue_overlap -- [--backend d3d12|vulkan|metal|wgpu] [--rounds N] [--reps N] [--workloads 1,2,3] [--upload-mb N] [--no-one-queue] [--no-timestamps]
//!
//! `--no-one-queue` leaves out B in the one-queue runs, so B never runs on the main queue and
//! its lists never wait for it (the one-queue column is then A alone). `--no-timestamps` leaves
//! the timestamps out of every list.
//!
//! The sizes are calibrated after a 3 s warm-up, so a GPU that was idle doesn't calibrate at its
//! idle clock. GPU clocks are not pinned. Needs DXC (`python scripts/fetch_dxc.py`, or
//! COMPUSHADY_DXC_PATH).

use std::time::{Duration, Instant};

use compushady::*;

const THREADS: u32 = 65536;

const SPIN: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = id.x;
    for (uint i = 0; i < ITER; i++)
        v = v * 1664525u + 1013904223u;
    buf[id.x] = v;
}
"#;

/// 256 x 256 threads over the 100 x 100 grid of instances, `ITER` vertical rays each.
const RAYS: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = (id.x % 256) * (100.0 / 256.0);
    float z = (id.x / 256) * (100.0 / 256.0);
    float acc = 0;
    for (uint i = 0; i < ITER; i++)
    {
        RayDesc ray;
        ray.Origin = float3(x + frac(i * 0.618034) * 0.39, 10, z + frac(i * 0.381966) * 0.39);
        ray.Direction = float3(0, -1, 0);
        ray.TMin = 0;
        ray.TMax = 100;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
        while (q.Proceed())
        {
        }
        acc += q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : 0;
    }
    result[id.x] = acc;
}
"#;

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size) }.to_vec()
}

fn upload_buffer(device: &Device, data: &[u8]) -> Result<Buffer> {
    let up = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() })?;
    up.upload(data, 0)?;
    Ok(up)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { f64::NAN } else { v[v.len() / 2] }
}

/// What a job records between its two timestamps.
enum Op<'a> {
    Dispatch(&'a Compute, u32),
    BuildTlas(&'a Tlas, &'a [TlasInstance<'a>]),
    Copy(&'a Buffer, &'a Buffer),
}

struct Job<'a> {
    op: Op<'a>,
    /// Where B runs in the two-queue run (A: always main).
    kind: QueueKind,
    queries: Option<TimestampQueries>,
    readback: Buffer,
}

impl<'a> Job<'a> {
    fn new(device: &Device, op: Op<'a>, kind: QueueKind) -> Result<Self> {
        let caps = device.capabilities();
        let timed = caps.timestamps && !std::env::args().any(|a| a == "--no-timestamps");
        let queries = if timed { Some(device.create_timestamps(2)?) } else { None };
        let readback = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() })?;
        Ok(Self { op, kind, queries, readback })
    }

    fn timed_on(&self, device: &Device, kind: QueueKind) -> bool {
        self.queries.is_some() && device.queue(kind).timestamp_period_ns() > 0.0
    }

    fn record(&self, device: &Device, kind: QueueKind) -> Result<CommandList> {
        let mut list = device.create_command_list_for(kind)?;
        let timed = self.timed_on(device, kind);
        if timed {
            list.write_timestamp(self.queries.as_ref().unwrap(), 0)?;
        }
        match self.op {
            Op::Dispatch(c, groups) => list.dispatch(c, groups, 1, 1, &[])?,
            Op::BuildTlas(t, i) => list.build_tlas(t, i, BuildMode::Build)?,
            Op::Copy(src, dst) => list.copy(src, dst, &CopyRegion::default())?,
        }
        if timed {
            let q = self.queries.as_ref().unwrap();
            list.write_timestamp(q, 1)?;
            list.resolve_timestamps(q, 0..2, &self.readback, 0)?;
        }
        Ok(list)
    }

    /// The GPU interval of the last run on `kind`, in ns.
    fn interval(&self, device: &Device, kind: QueueKind) -> Result<Option<(f64, f64)>> {
        if !self.timed_on(device, kind) {
            return Ok(None);
        }
        let b = self.readback.readback(16, 0)?;
        let t0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let p = device.queue(kind).timestamp_period_ns();
        Ok(Some((t0 as f64 * p, t1 as f64 * p)))
    }
}

struct Run {
    wall_ms: f64,
    intervals: Vec<Option<(f64, f64)>>,
}

/// Records every job's list, then submits them back to back and waits for all of them.
fn run(device: &Device, jobs: &[(&Job, QueueKind)]) -> Result<Run> {
    let lists = jobs.iter().map(|(j, k)| j.record(device, *k)).collect::<Result<Vec<_>>>()?;
    let start = Instant::now();
    let fences = lists.into_iter().zip(jobs).map(|(l, (_, k))| device.queue(*k).submit(l)).collect::<Result<Vec<_>>>()?;
    for f in &fences {
        f.wait()?;
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let intervals = jobs.iter().map(|(j, k)| j.interval(device, *k)).collect::<Result<Vec<_>>>()?;
    Ok(Run { wall_ms, intervals })
}

fn gpu_ms(r: &Run, i: usize) -> Option<f64> {
    r.intervals[i].map(|(a, b)| (b - a) / 1e6)
}

/// A dispatch's GPU time (timestamps where there are, else wall), median of 5.
fn time_dispatch(device: &Device, c: &Compute, groups: u32) -> Result<f64> {
    let job = Job::new(device, Op::Dispatch(c, groups), QueueKind::Main)?;
    let mut t: Vec<f64> = (0..5).map(|_| run(device, &[(&job, QueueKind::Main)]).map(|r| gpu_ms(&r, 0).unwrap_or(r.wall_ms))).collect::<Result<_>>()?;
    Ok(median(&mut t))
}

/// A pipeline of `source` with `ITER` chosen for about `target_ms` of GPU time.
fn calibrate(device: &Device, source: &str, target_ms: f64, start: u32, srv: &[&Resource], uav: &[&Resource]) -> Result<(Compute, u32, f64)> {
    let make = |iter: u32| -> Result<Compute> {
        let shader = shaders::hlsl_with(source, "main", "cs_6_5", shaders::CompileOptions { defines: vec![("ITER".into(), iter.to_string())], ..Default::default() });
        device.create_compute(&shader, ComputeDesc { srv, uav, ..Default::default() })
    };
    let mut iter = start;
    let mut c = make(iter)?;
    let mut ms = time_dispatch(device, &c, THREADS / 64)?;
    for _ in 0..4 {
        if (ms / target_ms - 1.0).abs() < 0.05 {
            break;
        }
        iter = ((iter as f64 * target_ms / ms.max(0.01)).round() as u32).clamp(1, 1 << 30);
        c = make(iter)?;
        ms = time_dispatch(device, &c, THREADS / 64)?;
    }
    Ok((c, iter, ms))
}

/// One BLAS of a 16 x 16 quad patch (512 triangles), a TLAS of 100 x 100 instances of it that the
/// ray query dispatch traces, and another TLAS that workload 1 rebuilds over the same instances.
struct Scene {
    _vertices: Buffer,
    blas: Blas,
    traced: Tlas,
    rebuilt: Tlas,
    hits: Buffer,
}

fn instances(blas: &Blas) -> Vec<TlasInstance<'_>> {
    (0..10000u32).map(|n| TlasInstance::new(blas, [[1.0, 0.0, 0.0, (n % 100) as f32], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, (n / 100) as f32]], n)).collect()
}

impl Scene {
    fn new(device: &Device) -> Result<Self> {
        let mut verts: Vec<f32> = Vec::new();
        let y = |x: f32, z: f32| 0.1 * (x * 6.0).sin() * (z * 6.0).cos();
        for j in 0..16 {
            for i in 0..16 {
                let (x0, z0, x1, z1) = (i as f32 / 16.0, j as f32 / 16.0, (i + 1) as f32 / 16.0, (j + 1) as f32 / 16.0);
                for (x, z) in [(x0, z0), (x1, z0), (x0, z1), (x1, z0), (x1, z1), (x0, z1)] {
                    verts.extend([x, y(x, z), z]);
                }
            }
        }
        let staging = upload_buffer(device, &bytes(&verts))?;
        let vertices = device.create_buffer(BufferDesc { size: staging.size(), ..Default::default() })?;
        staging.copy_to(&vertices, &CopyRegion::default())?;
        let count = (verts.len() / 3) as u32;
        let desc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: count, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        let blas = device.create_blas_with(&BlasDesc { geometry: &[desc], flags: AccelFlags::default() })?;
        let traced = device.create_tlas_with(&TlasDesc { max_instances: 10000, flags: AccelFlags::default() })?;
        let rebuilt = device.create_tlas_with(&TlasDesc { max_instances: 10000, flags: AccelFlags::default() })?;
        let mut list = device.create_command_list()?;
        list.build_blas(&blas, &[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: count, indices: None, index_offset: 0, index_count: 0 }], BuildMode::Build)?;
        let all = instances(&blas);
        list.build_tlas(&traced, &all, BuildMode::Build)?;
        list.build_tlas(&rebuilt, &all, BuildMode::Build)?;
        device.submit(list)?.wait()?;
        drop(all);
        let hits = device.create_buffer(BufferDesc { size: THREADS as u64 * 4, stride: 4, ..Default::default() })?;
        Ok(Self { _vertices: vertices, blas, traced, rebuilt, hits })
    }
}

struct Workload<'a> {
    name: String,
    a: Job<'a>,
    b: Job<'a>,
}

fn measure(device: &Device, w: &Workload, rounds: u32, reps: u32) -> Result<()> {
    let bk = w.b.kind;
    println!("\n{}", w.name);
    println!("  round: A alone, B alone, one queue, two queues (wall ms, medians) | one/two, (A+B)/two | GPU in two queues: A, B (ms), overlap (GPU A, B alone; in one queue)");
    for round in 1..=rounds {
        let (mut a, mut b, mut one, mut two, mut ga, mut gb, mut ov) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut sa, mut sb, mut aa, mut ab) = (vec![], vec![], vec![], vec![]);
        for rep in 0..reps + 2 {
            let ra = run(device, &[(&w.a, QueueKind::Main)])?;
            let rb = run(device, &[(&w.b, bk)])?;
            let rs = if std::env::args().any(|a| a == "--no-one-queue") { run(device, &[(&w.a, QueueKind::Main)])? } else { run(device, &[(&w.a, QueueKind::Main), (&w.b, QueueKind::Main)])? };
            let rp = run(device, &[(&w.a, QueueKind::Main), (&w.b, bk)])?;
            if rep < 2 {
                continue; // warm-up
            }
            a.push(ra.wall_ms);
            b.push(rb.wall_ms);
            one.push(rs.wall_ms);
            two.push(rp.wall_ms);
            if let (Some(x), Some(y)) = (gpu_ms(&ra, 0), gpu_ms(&rb, 0)) {
                aa.push(x);
                ab.push(y);
            }
            if let (Some(x), Some(y)) = (gpu_ms(&rs, 0), rs.intervals.get(1).and_then(|_| gpu_ms(&rs, 1))) {
                sa.push(x);
                sb.push(y);
            }
            if let (Some((a0, a1)), Some((b0, b1))) = (rp.intervals[0], rp.intervals[1]) {
                ga.push((a1 - a0) / 1e6);
                gb.push((b1 - b0) / 1e6);
                let inter = (a1.min(b1) - a0.max(b0)).max(0.0);
                ov.push(inter / (a1 - a0).min(b1 - b0).max(1.0));
            }
        }
        let (ma, mb, ms, mp) = (median(&mut a), median(&mut b), median(&mut one), median(&mut two));
        let gpu = if ov.is_empty() {
            "n/a (no timestamps on B's queue)".to_string()
        } else {
            format!("{:.2}, {:.2}, {:.2} (alone: {:.2}, {:.2}; one queue: {:.2}, {:.2})", median(&mut ga), median(&mut gb), median(&mut ov), median(&mut aa), median(&mut ab), median(&mut sa), median(&mut sb))
        };
        println!("  {round}: {ma:.2}, {mb:.2}, {ms:.2}, {mp:.2} | {:.2}x, {:.2}x | {gpu}", ms / mp, (ma + mb) / mp);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let rounds: u32 = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(3);
    let reps: u32 = arg("--reps").and_then(|s| s.parse().ok()).unwrap_or(7);
    let upload_mb: u64 = arg("--upload-mb").and_then(|s| s.parse().ok()).unwrap_or(256);
    let which: Vec<u32> = arg("--workloads").map(|s| s.split(',').filter_map(|w| w.parse().ok()).collect()).unwrap_or(vec![1, 2, 3]);
    let device = Device::best(backend)?;
    let caps = device.capabilities();
    println!("queue_overlap: {} on {}", backend.name(), device.info().name);
    println!("  async_compute {}, copy_queue {}, copy_timestamps {}, timestamps {}, raytracing {}", caps.async_compute, caps.copy_queue, caps.copy_timestamps, caps.timestamps, caps.raytracing);
    if !caps.async_compute || !caps.copy_queue {
        println!("  (an aliased queue runs on the main queue: the two-queue runs are one-queue runs)");
    }

    let spin_out = device.create_buffer(BufferDesc { size: THREADS as u64 * 4, stride: 4, ..Default::default() })?;
    let spin_out2 = device.create_buffer(BufferDesc { size: THREADS as u64 * 4, stride: 4, ..Default::default() })?;
    let (spin, spin_iter, _) = calibrate(&device, SPIN, 5.0, 1 << 14, &[], &[&spin_out])?;
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(3) {
        spin.dispatch(THREADS / 64, 1, 1, &[])?;
    }
    let (spin5, spin_iter, spin_ms) = calibrate(&device, SPIN, 5.0, spin_iter, &[], &[&spin_out])?;
    let (spin5b, _, _) = calibrate(&device, SPIN, 5.0, spin_iter, &[], &[&spin_out2])?;
    let (spin10, spin10_iter, spin10_ms) = calibrate(&device, SPIN, 10.0, spin_iter * 2, &[], &[&spin_out])?;
    println!("  spin: ITER {spin_iter} for {spin_ms:.2} ms, {spin10_iter} for {spin10_ms:.2} ms");

    let scene = if caps.raytracing { Some(Scene::new(&device)?) } else { None };
    let all = scene.as_ref().map(|s| instances(&s.blas)).unwrap_or_default();
    let rays = match &scene {
        Some(s) => {
            let (rays, rays_iter, rays_ms) = calibrate(&device, RAYS, 10.0, 16, &[s.traced.resource()], &[&s.hits])?;
            println!("  ray query: {rays_iter} rays per thread for {rays_ms:.2} ms");
            let rb = device.create_buffer(BufferDesc { size: s.hits.size(), heap_type: HeapType::Readback, ..Default::default() })?;
            s.hits.copy_to(&rb, &CopyRegion::default())?;
            let sum: f64 = rb.readback(0, 0)?.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).sum();
            println!("  (mean hit t per ray {:.3}: about 10 when every ray hits the patches near y = 0)", sum / THREADS as f64 / rays_iter as f64);
            Some(rays)
        }
        None => None,
    };

    let size = upload_mb << 20;
    let src = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() })?;
    src.upload(&vec![0x5au8; size as usize], 0)?;
    let dst = device.create_buffer(BufferDesc { size, ..Default::default() })?;

    let long = rays.as_ref().unwrap_or(&spin10);
    let long_name = if rays.is_some() { "a 10 ms ray query dispatch" } else { "a 10 ms spin dispatch (no ray tracing)" };
    for w in which {
        let workload = match (w, &scene) {
            (1, Some(s)) => Workload {
                name: "1. A: a 10 ms ray query dispatch (main); B: a TLAS rebuild of 10,000 instances (compute)".into(),
                a: Job::new(&device, Op::Dispatch(long, THREADS / 64), QueueKind::Main)?,
                b: Job::new(&device, Op::BuildTlas(&s.rebuilt, &all), QueueKind::Compute)?,
            },
            (1, None) => {
                println!("\n1. skipped: no ray tracing");
                continue;
            }
            (2, _) => Workload {
                name: format!("2. A: {long_name} (main); B: a {upload_mb} MB upload (copy)"),
                a: Job::new(&device, Op::Dispatch(long, THREADS / 64), QueueKind::Main)?,
                b: Job::new(&device, Op::Copy(&src, &dst), QueueKind::Copy)?,
            },
            (3, _) => Workload {
                name: "3. A and B: two independent 5 ms dispatches (main, compute)".into(),
                a: Job::new(&device, Op::Dispatch(&spin5, THREADS / 64), QueueKind::Main)?,
                b: Job::new(&device, Op::Dispatch(&spin5b, THREADS / 64), QueueKind::Compute)?,
            },
            _ => continue,
        };
        measure(&device, &workload, rounds, reps)?;
    }
    Ok(())
}
