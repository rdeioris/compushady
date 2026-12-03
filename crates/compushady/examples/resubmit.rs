//! Re-recording a command list every frame against recording it once and resubmitting it
//! (`create_reusable_command_list`, `finish`, `submit_recorded`).
//!
//! The frame: an upload of the frame constants, 5 compute dispatches (two of them indirect), a
//! TLAS update of 80 moving instances, a ray query dispatch that casts one ray per instance, a
//! `dispatch_rays`, debug groups, and 3 timestamps with their resolve. The ray tracing parts and
//! the timestamps are left out where the device lacks them.
//!
//! - **re-record:** create a list, record the frame (the TLAS update from a slice of
//!   instances), submit, wait;
//! - **resubmit:** upload the constants, `TlasInstances::write` the instances,
//!   `submit_recorded`, wait.
//!
//! One frame in flight. Both modes run the same frames, and their results are compared at the
//! end. The example prints the median and 90th percentile CPU time per frame before the wait
//! (what the application thread spends), the median whole frame (with the wait), and the
//! median `TlasInstances::write`.
//!
//!     cargo run --release -p compushady --example resubmit -- [--backend d3d12|vulkan|metal|wgpu] [--frames N] [--instances N] [--rounds N] [--skip rays,timestamps] [--spin]
//!
//! `--skip` leaves parts of the frame out, to see what each one costs. `--spin` waits for each
//! frame by polling its fence instead of blocking, which keeps the CPU from slowing down while it
//! waits (CPU frequency scaling makes short frames noisy).
//!
//! `--gpu-transforms` runs a different benchmark, the tick of a renderer whose moving instances a
//! compute pass places (`CommandList::write_tlas_transforms`). The tick: a timestamp, the TLAS
//! update of 80 instances of which 2 move as a function of the tick, a ray query dispatch of one
//! ray per instance (and a `dispatch_rays` where the device has ray tracing pipelines), a
//! timestamp. Three ways to run it, each over the same ticks, with the hits checked against the
//! CPU's prediction:
//!
//! - **re-record:** a one-shot list of K ticks (the updates from slices), submit, wait;
//! - **CPU write:** `TlasInstances::write` of the 80 instances (`write_range` of the 2 moving
//!   ones with `--write-range`), `submit_recorded` of a one-tick list, wait (K = 1 only: `write`
//!   waits for the GPU, and every build of a list reads the same CPU-written instances);
//! - **GPU transforms:** a recorded list of K ticks, each a dispatch writing the 2 moving
//!   transforms of tick `base + k` into a buffer, `write_tlas_transforms`, the update and the ray
//!   passes, then a dispatch adding K to `base` on the GPU; `submit_recorded`, wait. The CPU writes
//!   the instances once, at setup.
//!
//! For each K of `--ticks` (default 1,4,16) it prints, per tick: the CPU time before the wait (per
//! submission / K), the whole submission with its wait / K, the GPU time of a tick (median of the
//! per-tick timestamp spans) and the GPU span of a submission / K.
//!
//!     cargo run --release -p compushady --example resubmit -- --gpu-transforms [--backend B] [--ticks 1,4,16] [--frames N] [--instances N] [--rounds N] [--write-range] [--spin]
//!
//! Needs DXC (`python scripts/fetch_dxc.py`, or COMPUSHADY_DXC_PATH).

use std::time::{Duration, Instant};

use compushady::*;

/// 4096 floats per buffer, 64 groups of 64 threads.
const LEN: u32 = 4096;
const GROUPS: u32 = LEN / 64;

const FILL: &str = r#"
StructuredBuffer<float4> constants : register(t0);
RWStructuredBuffer<float> a : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    a[id.x] = constants[0].x * id.x + constants[0].y;
}
"#;

const SCALE: &str = r#"
RWStructuredBuffer<float> a : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    a[id.x] = a[id.x] * 0.5 + 1.0;
}
"#;

const MIX: &str = r#"
StructuredBuffer<float> a : register(t0);
RWStructuredBuffer<float> b : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    b[id.x] = a[id.x] * 0.25 + a[(id.x * 7) % 4096];
}
"#;

/// Without ray tracing, the sixth dispatch is this one.
const CLEAR: &str = r#"
RWStructuredBuffer<float> b : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    b[id.x] = 0;
}
"#;

/// One ray per instance, from z = -10 towards +z at x = 2i: the hit distance, or -1.
const RAYS: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> hits : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    hits.GetDimensions(count, stride);
    if (id.x >= count)
        return;
    RayDesc ray;
    ray.Origin = float3(2.0 * id.x, 0, -10);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    hits[id.x] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
}
"#;

const RAYGEN: &str = r#"
RWStructuredBuffer<uint> cover : register(u0);
[shader("raygeneration")]
void raygen()
{
    cover[DispatchRaysIndex().x] = DispatchRaysIndex().x + 1;
}
"#;

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size) }.to_vec()
}

/// A GPU buffer holding `data` (`stride` 0: a raw buffer).
fn gpu_buffer(device: &Device, data: &[u8], stride: u32) -> Result<Buffer> {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() })?;
    staging.upload(data, 0)?;
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, stride, ..Default::default() })?;
    staging.copy_to(&buffer, &CopyRegion::default())?;
    Ok(buffer)
}

fn contents(device: &Device, buffer: &Buffer) -> Result<Vec<u8>> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    buffer.copy_to(&rb, &CopyRegion::default())?;
    rb.readback(0, 0)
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

/// The ray tracing half of a mode: its TLAS, the ray query pipeline reading it, and the hits.
struct Rays {
    tlas: Tlas,
    query: Compute,
    hits: Buffer,
}

struct Frame {
    device: Device,
    upload: Buffer,
    constants: Buffer,
    args: Buffer,
    a: Buffer,
    b: Buffer,
    fill: Compute,
    scale: Compute,
    mix: Compute,
    clear: Compute,
    blas: Option<Blas>,
    instances: u32,
    /// The re-record mode's and the resubmit mode's.
    rays: Option<(Rays, Rays)>,
    tlas_instances: Option<TlasInstances>,
    raygen: Option<(RayTracer, Buffer)>,
    timestamps: Option<(TimestampQueries, Buffer)>,
    spin: bool,
}

impl Frame {
    fn new(device: Device, instances: u32, skip: &[String]) -> Result<Frame> {
        let caps = capabilities(&device, skip);
        let upload = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() })?;
        let constants = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() })?;
        let args = gpu_buffer(&device, &bytes(&[GROUPS, 1, 1]), 0)?;
        let a = device.create_buffer(BufferDesc { size: LEN as u64 * 4, stride: 4, ..Default::default() })?;
        let b = device.create_buffer(BufferDesc { size: LEN as u64 * 4, stride: 4, ..Default::default() })?;
        let cs = |source: &str, srv: &[&Resource], uav: &[&Resource]| device.create_compute(&shaders::hlsl(source, "main", "cs_6_0"), ComputeDesc { srv, uav, ..Default::default() });
        let fill = cs(FILL, &[&constants], &[&a])?;
        let scale = cs(SCALE, &[], &[&a])?;
        let mix = cs(MIX, &[&a], &[&b])?;
        let clear = cs(CLEAR, &[], &[&b])?;
        let (mut blas, mut rays, mut tlas_instances) = (None, None, None);
        if caps.raytracing {
            let vertices = gpu_buffer(&device, &bytes(&unit_box()), 0)?;
            let box_blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }])?;
            let side = || -> Result<Rays> {
                let tlas = device.create_tlas_with(&TlasDesc { max_instances: instances, flags: AccelFlags { allow_update: true, ..Default::default() } })?;
                let hits = device.create_buffer(BufferDesc { size: instances as u64 * 4, stride: 4, ..Default::default() })?;
                let query = device.create_compute(&shaders::hlsl(RAYS, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&hits], ..Default::default() })?;
                Ok(Rays { tlas, query, hits })
            };
            let (again, recorded) = (side()?, side()?);
            // The first builds: from a slice for the re-record mode, from the instances object
            // for the resubmit mode (an update keeps the source of its build).
            let placed = placements(0, instances);
            let first: Vec<TlasInstance> = placed.iter().enumerate().map(|(i, t)| TlasInstance::new(&box_blas, *t, i as u32)).collect();
            let objects = device.create_tlas_instances(instances)?;
            objects.write(&first)?;
            let mut list = device.create_command_list()?;
            list.build_tlas(&again.tlas, &first, BuildMode::Build)?;
            list.build_tlas_from(&recorded.tlas, &objects, BuildMode::Build)?;
            device.submit(list)?.wait()?;
            drop(first);
            blas = Some(box_blas);
            rays = Some((again, recorded));
            tlas_instances = Some(objects);
        }
        let raygen = if caps.raytracing_pipeline {
            let cover = device.create_buffer(BufferDesc { size: 64 * 4, stride: 4, ..Default::default() })?;
            let rt = device.create_raytracer(&shaders::hlsl(RAYGEN, "", "lib_6_3"), RayTracerDesc { raygen: "raygen", uav: &[&cover], ..Default::default() })?;
            Some((rt, cover))
        } else {
            None
        };
        let timestamps = if caps.timestamps {
            let q = device.create_timestamps(3)?;
            let rb = device.create_buffer(BufferDesc { size: 24, heap_type: HeapType::Readback, ..Default::default() })?;
            Some((q, rb))
        } else {
            None
        };
        Ok(Frame { device, upload, constants, args, a, b, fill, scale, mix, clear, blas, instances, rays, tlas_instances, raygen, timestamps, spin: false })
    }

    /// Record a frame. `recorded`: the resubmit mode's list (the TLAS update from the instances
    /// object), else the re-record mode's, with the instances of `frame` as a slice.
    fn record(&self, list: &mut CommandList, recorded: bool, frame: u64) -> Result<()> {
        list.push_group("frame");
        if let Some((q, _)) = &self.timestamps {
            list.write_timestamp(q, 0)?;
        }
        list.copy(&self.upload, &self.constants, &CopyRegion::default())?;
        list.push_group("compute");
        list.dispatch(&self.fill, GROUPS, 1, 1, &[])?;
        list.dispatch(&self.scale, GROUPS, 1, 1, &[])?;
        list.dispatch_indirect(&self.scale, &self.args, 0, &[])?;
        list.dispatch(&self.mix, GROUPS, 1, 1, &[])?;
        list.dispatch_indirect(&self.mix, &self.args, 0, &[])?;
        list.pop_group()?;
        if let Some((q, _)) = &self.timestamps {
            list.write_timestamp(q, 1)?;
        }
        list.push_group("rays");
        match &self.rays {
            Some((again, resubmitted)) => {
                if recorded {
                    list.build_tlas_from(&resubmitted.tlas, self.tlas_instances.as_ref().unwrap(), BuildMode::Update)?;
                    list.dispatch(&resubmitted.query, self.instances.div_ceil(64), 1, 1, &[])?;
                } else {
                    let blas = self.blas.as_ref().unwrap();
                    let placed = placements(frame, self.instances);
                    let instances: Vec<TlasInstance> = placed.iter().enumerate().map(|(i, t)| TlasInstance::new(blas, *t, i as u32)).collect();
                    list.build_tlas(&again.tlas, &instances, BuildMode::Update)?;
                    list.dispatch(&again.query, self.instances.div_ceil(64), 1, 1, &[])?;
                }
            }
            None => list.dispatch(&self.clear, GROUPS, 1, 1, &[])?,
        }
        if let Some((rt, _)) = &self.raygen {
            list.dispatch_rays(rt, 64, 1, 1, &[])?;
        }
        list.pop_group()?;
        if let Some((q, rb)) = &self.timestamps {
            list.write_timestamp(q, 2)?;
            list.resolve_timestamps(q, 0..3, rb, 0)?;
        }
        list.pop_group()?;
        Ok(())
    }

    /// The per-frame data both modes write before submitting.
    fn constants_of(&self, frame: u64) -> Result<()> {
        self.upload.upload(&bytes(&[1.0f32 + (frame % 13) as f32, (frame % 5) as f32, 0.0, 0.0]), 0)
    }
}

/// The device's capabilities without the parts `--skip` leaves out.
fn capabilities(device: &Device, skip: &[String]) -> Capabilities {
    let mut caps = device.capabilities();
    if skip.iter().any(|s| s == "rays") {
        (caps.raytracing, caps.raytracing_pipeline) = (false, false);
    }
    if skip.iter().any(|s| s == "timestamps") {
        caps.timestamps = false;
    }
    caps
}

/// Instance `i` of `frame`: the unit box at x = 2i, z = (frame + i) mod 7.
fn placements(frame: u64, count: u32) -> Vec<[[f32; 4]; 3]> {
    (0..count).map(|i| [[1.0, 0.0, 0.0, 2.0 * i as f32], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, ((frame + i as u64) % 7) as f32]]).collect()
}

struct Times {
    cpu: Vec<Duration>,
    frame: Vec<Duration>,
    /// Resubmit: the `TlasInstances::write` part of `cpu`.
    write: Vec<Duration>,
}

impl Times {
    fn new() -> Times {
        Times { cpu: Vec::new(), frame: Vec::new(), write: Vec::new() }
    }
}

fn percentile(v: &[Duration], p: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().map(|d| d.as_secs_f64() * 1e3).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * p).round() as usize]
}

fn wait(fence: &Fence, spin: bool) -> Result<()> {
    while spin && !fence.is_done() {
        std::hint::spin_loop();
    }
    fence.wait()
}

/// `frames` frames of the re-record mode, starting at frame number `first`.
fn rerecord(f: &Frame, first: u64, frames: u64, times: &mut Times) -> Result<()> {
    for frame in first..first + frames {
        let t0 = Instant::now();
        f.constants_of(frame)?;
        let mut list = f.device.create_command_list()?;
        f.record(&mut list, false, frame)?;
        let fence = f.device.submit(list)?;
        let t1 = Instant::now();
        wait(&fence, f.spin)?;
        times.cpu.push(t1 - t0);
        times.frame.push(t0.elapsed());
    }
    Ok(())
}

/// `frames` frames of the resubmit mode.
fn resubmit(f: &Frame, recorded: &RecordedList, first: u64, frames: u64, times: &mut Times) -> Result<()> {
    for frame in first..first + frames {
        let t0 = Instant::now();
        f.constants_of(frame)?;
        if let (Some(objects), Some(blas)) = (&f.tlas_instances, &f.blas) {
            let w = Instant::now();
            let placed = placements(frame, f.instances);
            let instances: Vec<TlasInstance> = placed.iter().enumerate().map(|(i, t)| TlasInstance::new(blas, *t, i as u32)).collect();
            objects.write(&instances)?;
            times.write.push(w.elapsed());
        }
        let fence = f.device.submit_recorded(recorded)?;
        let t1 = Instant::now();
        wait(&fence, f.spin)?;
        times.cpu.push(t1 - t0);
        times.frame.push(t0.elapsed());
    }
    Ok(())
}

/// What a frame left in the buffers: the compute results, and the hits of the mode's rays.
fn results(f: &Frame, recorded: bool) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let hits = match &f.rays {
        Some((again, resubmitted)) => contents(&f.device, if recorded { &resubmitted.hits } else { &again.hits })?,
        None => Vec::new(),
    };
    Ok((contents(&f.device, &f.a)?, contents(&f.device, &f.b)?, hits))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let frames: u64 = arg("--frames").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let instances: u32 = arg("--instances").and_then(|s| s.parse().ok()).unwrap_or(80);
    let rounds: u32 = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(2);
    let skip: Vec<String> = arg("--skip").map(|s| s.split(',').map(str::to_owned).collect()).unwrap_or_default();
    let device = Device::best(backend)?;
    let caps = capabilities(&device, &skip);
    if !caps.reusable_lists {
        return Err(Error::Unsupported(format!("reusable command lists on {}", backend.name())));
    }
    if args.iter().any(|a| a == "--gpu-transforms") {
        let ticks: Vec<u32> = arg("--ticks").map(|s| s.split(',').filter_map(|k| k.parse().ok()).filter(|k| *k > 0).collect()).unwrap_or_else(|| vec![1, 4, 16]);
        let spin = args.iter().any(|a| a == "--spin");
        let range = args.iter().any(|a| a == "--write-range");
        let frames = arg("--frames").and_then(|s| s.parse().ok()).unwrap_or(1600);
        return gpu_transforms(device, instances, &ticks, frames, rounds, spin, range);
    }
    println!("resubmit: {} on {}", backend.name(), device.info().name);
    println!(
        "  frame: 5 dispatches (2 indirect), {}, {}, {}, debug groups; {frames} frames per mode and round, one in flight",
        if caps.raytracing { format!("a TLAS update of {instances} instances and a ray query dispatch") } else { "no ray tracing (a sixth dispatch instead)".into() },
        if caps.raytracing_pipeline { "dispatch_rays" } else { "no dispatch_rays" },
        if caps.timestamps { "3 timestamps and a resolve" } else { "no timestamps" },
    );
    let f = Frame { spin: args.iter().any(|a| a == "--spin"), ..Frame::new(device, instances, &skip)? };
    if f.spin {
        println!("  waiting for each frame by polling its fence");
    }
    let mut list = f.device.create_reusable_command_list()?;
    list.set_label("tick");
    f.record(&mut list, true, 0)?;
    let recorded = list.finish()?;
    // Warm up both paths.
    rerecord(&f, 0, 50, &mut Times::new())?;
    resubmit(&f, &recorded, 0, 50, &mut Times::new())?;
    for round in 1..=rounds {
        let (mut again, mut once) = (Times::new(), Times::new());
        rerecord(&f, 0, frames, &mut again)?;
        let r = results(&f, false)?;
        let replays = recorded.debug_replays();
        resubmit(&f, &recorded, 0, frames, &mut once)?;
        let replays = recorded.debug_replays() - replays;
        if results(&f, true)? != r {
            return Err(Error::Value("the two modes left different results".into()));
        }
        let (a, o) = (percentile(&again.cpu, 0.5), percentile(&once.cpu, 0.5));
        println!("round {round}: CPU per frame before the wait (median / p90), whole frame (median), in ms");
        println!("  re-record  {:.4} / {:.4}   {:.4}", a, percentile(&again.cpu, 0.9), percentile(&again.frame, 0.5));
        println!("  resubmit   {:.4} / {:.4}   {:.4}   ({:.0}% of re-record, {replays} of {frames} submissions replayed)", o, percentile(&once.cpu, 0.9), percentile(&once.frame, 0.5), 100.0 * o / a);
        if !once.write.is_empty() {
            println!("  of which TlasInstances::write of {instances} instances: {:.4} (median)", percentile(&once.write, 0.5));
        }
    }
    println!("results match");
    Ok(())
}

// --- `--gpu-transforms`: K ticks per submission, the moving transforms written by the GPU ---

/// The instances the tick moves: the first two.
const MOVING: u32 = 2;

/// Writes the transforms of the `MOVING` instances at tick `base + k`, as `tick_placement` does.
const MOVE: &str = r#"
struct Push { uint k; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<uint> base : register(t0);
RWStructuredBuffer<float> transforms : register(u0);
[numthreads(2, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    float z = (float)((base[0] + push.k + i) % 7);
    float m[12] = { 1, 0, 0, (float)(2 * i), 0, 1, 0, 0, 0, 0, 1, z };
    for (uint j = 0; j < 12; j++)
        transforms[12 * i + j] = m[j];
}
"#;

/// Adds the list's tick count to `base`, the last dispatch of a GPU-transforms list.
const ADD_TICKS: &str = r#"
struct Push { uint k; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
RWStructuredBuffer<uint> base : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    base[0] += push.k;
}
"#;

/// `RAYS` writing tick `k`'s hits at `k * n`.
const TICK_RAYS: &str = r#"
struct Push { uint k; uint n; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> hits : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.n)
        return;
    RayDesc ray;
    ray.Origin = float3(2.0 * id.x, 0, -10);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    hits[push.k * push.n + id.x] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
}
"#;

/// The z of instance `i` at `tick`: the `MOVING` instances follow the tick, the others stay.
fn tick_z(tick: u64, i: u32) -> f32 {
    ((if i < MOVING { tick } else { 0 }) + i as u64).rem_euclid(7) as f32
}

fn tick_placement(tick: u64, i: u32) -> [[f32; 4]; 3] {
    [[1.0, 0.0, 0.0, 2.0 * i as f32], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, tick_z(tick, i)]]
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// A one-shot list per submission, the updates from slices.
    Again,
    /// `TlasInstances::write` (or `write_range`) and a recorded one-tick list.
    Cpu,
    /// A recorded list of K ticks writing the moving transforms on the GPU.
    Gpu,
}

struct Ticks {
    device: Device,
    blas: Blas,
    n: u32,
    /// Each mode's TLAS, ray query and hits (K × n floats).
    sides: [Rays; 3],
    cpu_instances: TlasInstances,
    gpu_instances: TlasInstances,
    base: Buffer,
    base_upload: Buffer,
    src: Buffer,
    mover: Compute,
    add: Compute,
    raygen: Option<(RayTracer, Buffer)>,
    timestamps: Option<(TimestampQueries, Buffer)>,
    spin: bool,
    range: bool,
}

/// Per-submission samples of one run.
struct TickTimes {
    cpu: Vec<Duration>,
    whole: Vec<Duration>,
    /// GPU ns of each tick (timestamp spans) and of each submission (first to last timestamp).
    gpu_tick: Vec<f64>,
    gpu_submission: Vec<f64>,
    write: Vec<Duration>,
}

impl TickTimes {
    fn new() -> TickTimes {
        TickTimes { cpu: Vec::new(), whole: Vec::new(), gpu_tick: Vec::new(), gpu_submission: Vec::new(), write: Vec::new() }
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.is_empty() { f64::NAN } else { s[s.len() / 2] }
}

impl Ticks {
    fn new(device: Device, n: u32, max_k: u32, spin: bool, range: bool) -> Result<Ticks> {
        let caps = device.capabilities();
        if !caps.raytracing {
            return Err(Error::Unsupported(format!("--gpu-transforms needs ray tracing, which this {} device lacks", device.backend().name())));
        }
        let vertices = gpu_buffer(&device, &bytes(&unit_box()), 0)?;
        let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }])?;
        let side = || -> Result<Rays> {
            let tlas = device.create_tlas_with(&TlasDesc { max_instances: n, flags: AccelFlags { allow_update: true, ..Default::default() } })?;
            let hits = device.create_buffer(BufferDesc { size: (max_k * n) as u64 * 4, stride: 4, ..Default::default() })?;
            let query = device.create_compute(&shaders::hlsl(TICK_RAYS, "main", "cs_6_5"), ComputeDesc { srv: &[tlas.resource()], uav: &[&hits], push_size: 8, ..Default::default() })?;
            Ok(Rays { tlas, query, hits })
        };
        let sides = [side()?, side()?, side()?];
        let first: Vec<TlasInstance> = (0..n).map(|i| TlasInstance::new(&blas, tick_placement(0, i), i)).collect();
        let cpu_instances = device.create_tlas_instances(n)?;
        cpu_instances.write(&first)?;
        let gpu_instances = device.create_tlas_instances(n)?;
        gpu_instances.write(&first)?;
        let mut list = device.create_command_list()?;
        list.build_tlas(&sides[0].tlas, &first, BuildMode::Build)?;
        list.build_tlas_from(&sides[1].tlas, &cpu_instances, BuildMode::Build)?;
        list.build_tlas_from(&sides[2].tlas, &gpu_instances, BuildMode::Build)?;
        device.submit(list)?.wait()?;
        drop(first);
        let base = gpu_buffer(&device, &bytes(&[0u32]), 4)?;
        let base_upload = device.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Upload, ..Default::default() })?;
        let src = gpu_buffer(&device, &bytes(&vec![0f32; 12 * MOVING as usize]), 4)?;
        let mover = device.create_compute(&shaders::hlsl(MOVE, "main", "cs_6_0"), ComputeDesc { srv: &[&base], uav: &[&src], push_size: 4, ..Default::default() })?;
        let add = device.create_compute(&shaders::hlsl(ADD_TICKS, "main", "cs_6_0"), ComputeDesc { uav: &[&base], push_size: 4, ..Default::default() })?;
        let raygen = if caps.raytracing_pipeline {
            let cover = device.create_buffer(BufferDesc { size: 64 * 4, stride: 4, ..Default::default() })?;
            let rt = device.create_raytracer(&shaders::hlsl(RAYGEN, "", "lib_6_3"), RayTracerDesc { raygen: "raygen", uav: &[&cover], ..Default::default() })?;
            Some((rt, cover))
        } else {
            None
        };
        let timestamps = if caps.timestamps {
            let q = device.create_timestamps(2 * max_k)?;
            let rb = device.create_buffer(BufferDesc { size: 16 * max_k as u64, heap_type: HeapType::Readback, ..Default::default() })?;
            Some((q, rb))
        } else {
            None
        };
        Ok(Ticks { device, blas, n, sides, cpu_instances, gpu_instances, base, base_upload, src, mover, add, raygen, timestamps, spin, range })
    }

    fn side(&self, mode: Mode) -> &Rays {
        &self.sides[mode as usize]
    }

    fn instances_at(&self, tick: u64) -> Vec<TlasInstance<'_>> {
        (0..self.n).map(|i| TlasInstance::new(&self.blas, tick_placement(tick, i), i)).collect()
    }

    /// Tick `k` of a list (`tick`: its number, for the slices of the re-record mode).
    fn record_tick(&self, list: &mut CommandList, mode: Mode, k: u32, tick: u64) -> Result<()> {
        if let Some((q, _)) = &self.timestamps {
            list.write_timestamp(q, 2 * k)?;
        }
        let side = self.side(mode);
        match mode {
            Mode::Again => list.build_tlas(&side.tlas, &self.instances_at(tick), BuildMode::Update)?,
            Mode::Cpu => list.build_tlas_from(&side.tlas, &self.cpu_instances, BuildMode::Update)?,
            Mode::Gpu => {
                list.dispatch(&self.mover, 1, 1, 1, &k.to_le_bytes())?;
                list.write_tlas_transforms(&self.gpu_instances, &self.src, 0, 0, MOVING)?;
                list.build_tlas_from(&side.tlas, &self.gpu_instances, BuildMode::Update)?;
            }
        }
        list.dispatch(&side.query, self.n.div_ceil(64), 1, 1, &bytes(&[k, self.n]))?;
        if let Some((rt, _)) = &self.raygen {
            list.dispatch_rays(rt, 64, 1, 1, &[])?;
        }
        if let Some((q, _)) = &self.timestamps {
            list.write_timestamp(q, 2 * k + 1)?;
        }
        Ok(())
    }

    /// `ticks` ticks from `first` (only the re-record mode reads `first`: the others take the
    /// tick from the instances or from `base`).
    fn record(&self, list: &mut CommandList, mode: Mode, ticks: u32, first: u64) -> Result<()> {
        for k in 0..ticks {
            self.record_tick(list, mode, k, first + k as u64)?;
        }
        if mode == Mode::Gpu {
            list.dispatch(&self.add, 1, 1, 1, &ticks.to_le_bytes())?;
        }
        if let Some((q, rb)) = &self.timestamps {
            list.resolve_timestamps(q, 0..2 * ticks, rb, 0)?;
        }
        Ok(())
    }

    fn set_base(&self, tick: u64) -> Result<()> {
        self.base_upload.upload(&bytes(&[tick as u32]), 0)?;
        self.base_upload.copy_to(&self.base, &CopyRegion::default())
    }

    /// `submissions` submissions of `ticks` ticks each, from tick `first`; `recorded` for the
    /// CPU-write and GPU-transforms modes. Checks the hits of the last submission.
    fn run(&self, mode: Mode, recorded: Option<&RecordedList>, ticks: u32, first: u64, submissions: u64, times: &mut TickTimes) -> Result<()> {
        if mode == Mode::Gpu {
            self.set_base(first)?;
        }
        let period = self.device.timestamp_period_ns();
        for s in 0..submissions {
            let tick = first + s * ticks as u64;
            let t0 = Instant::now();
            let fence = match mode {
                Mode::Again => {
                    let mut list = self.device.create_command_list()?;
                    self.record(&mut list, mode, ticks, tick)?;
                    self.device.submit(list)?
                }
                Mode::Cpu => {
                    let w = Instant::now();
                    if self.range {
                        let moving: Vec<TlasInstance> = (0..MOVING).map(|i| TlasInstance::new(&self.blas, tick_placement(tick, i), i)).collect();
                        self.cpu_instances.write_range(0, &moving)?;
                    } else {
                        self.cpu_instances.write(&self.instances_at(tick))?;
                    }
                    times.write.push(w.elapsed());
                    self.device.submit_recorded(recorded.unwrap())?
                }
                Mode::Gpu => self.device.submit_recorded(recorded.unwrap())?,
            };
            let t1 = Instant::now();
            wait(&fence, self.spin)?;
            times.cpu.push(t1 - t0);
            times.whole.push(t0.elapsed());
            if let Some((_, rb)) = &self.timestamps {
                let raw = rb.readback(16 * ticks as u64, 0)?;
                let ts: Vec<u64> = raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                for k in 0..ticks as usize {
                    times.gpu_tick.push(ts[2 * k + 1].wrapping_sub(ts[2 * k]) as f64 * period);
                }
                times.gpu_submission.push(ts[2 * ticks as usize - 1].wrapping_sub(ts[0]) as f64 * period);
            }
        }
        // The last submission's K ticks, against the CPU's prediction.
        let last = first + (submissions - 1) * ticks as u64;
        let hits: Vec<f32> = contents(&self.device, &self.side(mode).hits)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for k in 0..ticks {
            for i in 0..self.n {
                let (got, want) = (hits[(k * self.n + i) as usize], 9.5 + tick_z(last + k as u64, i));
                if (got - want).abs() > 1e-3 {
                    return Err(Error::Value(format!("tick {} ray {i}: hit at {got}, expected {want}", last + k as u64)));
                }
            }
        }
        Ok(())
    }
}

fn ms(d: &[Duration]) -> Vec<f64> {
    d.iter().map(|d| d.as_secs_f64() * 1e3).collect()
}

/// One line of the table: per tick, CPU before the wait (median / p90), whole / K, GPU tick, GPU
/// submission / K; then the CPU per submission.
fn report(name: &str, t: &TickTimes, ticks: u32, extra: &str) {
    let k = ticks as f64;
    let gpu = |v: &[f64], div: f64| if v.is_empty() { "     -".to_string() } else { format!("{:.4}", median(v) / 1e6 / div) };
    println!(
        "  {name:<16} {:.4} / {:.4}   {:.4}   {}   {}   (CPU per submission {:.4}){extra}",
        median(&ms(&t.cpu)) / k,
        percentile(&t.cpu, 0.9) / k,
        median(&ms(&t.whole)) / k,
        gpu(&t.gpu_tick, 1.0),
        gpu(&t.gpu_submission, k),
        median(&ms(&t.cpu)),
    );
}

fn gpu_transforms(device: Device, n: u32, ks: &[u32], frames: u64, rounds: u32, spin: bool, range: bool) -> Result<()> {
    let max_k = ks.iter().copied().max().unwrap_or(1);
    let backend = device.backend();
    println!("resubmit --gpu-transforms: {} on {}", backend.name(), device.info().name);
    let t = Ticks::new(device, n, max_k, spin, range)?;
    println!(
        "  tick: a TLAS update of {n} instances ({MOVING} moving), a ray query dispatch of {n} rays{}, {}; about {frames} ticks per mode, one submission in flight{}",
        if t.raygen.is_some() { ", dispatch_rays" } else { "" },
        if t.timestamps.is_some() { "2 timestamps" } else { "no timestamps" },
        if spin { ", waits by polling" } else { "" },
    );
    let mut one = t.device.create_reusable_command_list()?;
    t.record(&mut one, Mode::Cpu, 1, 0)?;
    let cpu_list = one.finish()?;
    let gpu_lists: Vec<RecordedList> = ks
        .iter()
        .map(|&k| {
            let mut list = t.device.create_reusable_command_list()?;
            list.set_label("ticks");
            t.record(&mut list, Mode::Gpu, k, 0)?;
            list.finish()
        })
        .collect::<Result<_>>()?;
    // Warm up every path.
    t.run(Mode::Cpu, Some(&cpu_list), 1, 0, 50, &mut TickTimes::new())?;
    for (&k, list) in ks.iter().zip(&gpu_lists) {
        t.run(Mode::Again, None, k, 0, 50, &mut TickTimes::new())?;
        t.run(Mode::Gpu, Some(list), k, 0, 50, &mut TickTimes::new())?;
    }
    for round in 1..=rounds {
        println!("round {round}: per tick in ms: CPU before the wait (median / p90), whole submission / K, GPU of a tick, GPU of a submission / K");
        let mut cpu = TickTimes::new();
        t.run(Mode::Cpu, Some(&cpu_list), 1, 0, frames, &mut cpu)?;
        let what = if range { format!("write_range of {MOVING}") } else { format!("write of {n}") };
        report("CPU write, K=1", &cpu, 1, &format!(", {what} {:.4}", median(&ms(&cpu.write))));
        for (&k, list) in ks.iter().zip(&gpu_lists) {
            let submissions = (frames / k as u64).max(1);
            let (mut again, mut gpu) = (TickTimes::new(), TickTimes::new());
            t.run(Mode::Again, None, k, 0, submissions, &mut again)?;
            let replays = list.debug_replays();
            t.run(Mode::Gpu, Some(list), k, 0, submissions, &mut gpu)?;
            let replays = list.debug_replays() - replays;
            report(&format!("re-record, K={k}"), &again, k, "");
            report(&format!("GPU xforms, K={k}"), &gpu, k, &format!(", {replays} of {submissions} replayed"));
        }
    }
    println!("hits match the prediction in every mode");
    Ok(())
}
