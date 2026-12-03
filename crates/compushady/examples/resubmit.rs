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
