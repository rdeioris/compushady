//! Times a path tracer on the best device with `TraceRay`, and with Shader Execution Reordering's
//! hit objects: `cargo run --release -p compushady --example hit_objects_bench [width height]`.
//!
//! The scene is 8000 cubes. Rays bounce off them in random directions, and each material has a
//! closest hit shader of its own, so threads that started side by side soon want different
//! shaders. Every way of tracing must draw the same image. `COMPUSHADY_BACKEND` picks the backend.
use compushady::*;

/// Defines: `HIT_OBJECTS`, `REORDER`, `BOUNCES` and `COST` (how long a material's shader runs).
const LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> image : register(u0);

struct Payload { float3 color; float t; float3 normal; };

uint next(inout uint seed)
{
    seed = seed * 747796405u + 2891336453u;
    uint word = ((seed >> ((seed >> 28) + 4)) ^ seed) * 277803737u;
    return (word >> 22) ^ word;
}
float random(inout uint seed) { return next(seed) / 4294967296.0; }

[shader("raygeneration")]
void raygen()
{
    uint2 pixel = DispatchRaysIndex().xy, size = DispatchRaysDimensions().xy;
    uint seed = pixel.y * size.x + pixel.x;
    float2 at = (pixel + 0.5) / size * 2 - 1;
    RayDesc ray;
    ray.Origin = float3(0, 0, -45);
    ray.Direction = normalize(float3(at.x * size.x / size.y * 0.5, -at.y * 0.5, 1));
    ray.TMin = 0.001;
    ray.TMax = 1000;
    float3 light = 0, through = 1;
    for (uint bounce = 0; bounce < BOUNCES; bounce++)
    {
        Payload p = (Payload)0;
#ifdef HIT_OBJECTS
        dx::HitObject hit = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
#ifdef REORDER
        dx::MaybeReorderThread(hit);
#endif
        dx::HitObject::Invoke(hit, p);
#else
        TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
#endif
        if (p.t < 0)
        {
            light += through * p.color;
            break;
        }
        through *= p.color;
        float z = random(seed) * 2 - 1, angle = random(seed) * 6.2831853, r = sqrt(1 - z * z);
        // precise: the same rays, to the bit, however the compiler arranges each library.
        precise float3 origin = ray.Origin + ray.Direction * p.t + p.normal * 0.001;
        precise float3 direction = normalize(p.normal * 1.001 + float3(r * cos(angle), r * sin(angle), z));
        ray.Origin = origin;
        ray.Direction = direction;
    }
    image[pixel.y * size.x + pixel.x] = float4(light, 1);
}

[shader("miss")] void miss(inout Payload p) { p.color = lerp(float3(1, 1, 1), float3(0.4, 0.6, 1), WorldRayDirection().y * 0.5 + 0.5); p.t = -1; }

void shade(inout Payload p, float3 tint)
{
    // The face of the cube that was hit.
    float3 at = ObjectRayOrigin() + ObjectRayDirection() * RayTCurrent(), size = abs(at);
    p.normal = size.x > max(size.y, size.z) ? float3(sign(at.x), 0, 0) : size.y > size.z ? float3(0, sign(at.y), 0) : float3(0, 0, sign(at.z));
    p.t = RayTCurrent();
    float3 v = at;
    for (uint i = 0; i < COST; i++)
        v = sin(v.yzx * 1.7 + tint * i) * 0.5 + 0.5;
    p.color = saturate(tint + v * 0.1);
}
"#;

const MATERIALS: usize = 16;

/// A closest hit shader for each material. Written out, as Metal finds shaders by their text.
fn materials() -> String {
    (0..MATERIALS)
        .map(|n| format!("[shader(\"closesthit\")] void material{n}(inout Payload p, BuiltInTriangleIntersectionAttributes a) {{ shade(p, 0.5 + 0.4 * sin(float3({n}, {n} * 2.1, {n} * 3.7))); }}\n"))
        .collect()
}

const ROUNDS: usize = 15;

fn bytes(v: impl IntoIterator<Item = f32>) -> Vec<u8> {
    v.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn cube() -> Vec<u8> {
    let corner = |k: usize| [0, 1, 2].map(|axis| if k >> axis & 1 == 1 { 0.5 } else { -0.5 });
    let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    bytes(faces.iter().flat_map(|f| [f[0], f[1], f[2], f[0], f[2], f[3]]).flat_map(corner))
}

fn main() -> Result<()> {
    let args: Vec<u32> = std::env::args().skip(1).map(|a| a.parse().expect("a size")).collect();
    let (width, height) = (args.first().copied().unwrap_or(1920), args.get(1).copied().unwrap_or(1080));
    let device = Device::best(BackendKind::platform_default())?;
    let caps = device.capabilities();
    if !caps.raytracing_pipeline || !caps.timestamps {
        return Err(Error::Unsupported("ray tracing pipelines and timestamps".into()));
    }
    println!("{} ({:?}), {width}x{height}: hit objects: {}, reorders: {}", device.info().name, device.backend(), caps.hit_objects, caps.shader_execution_reordering);

    let data = cube();
    let upload = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() })?;
    upload.upload(&data, 0)?;
    let vertices = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() })?;
    upload.copy_to(&vertices, &CopyRegion::default())?;
    let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 36, indices: None, index_offset: 0, index_count: 0 }])?;
    // A grid, each cube moved a little, with a material picked by a small random generator.
    let mut seed = 1u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1 << 24) as f32
    };
    let instances: Vec<TlasInstance> = (0..8000u32)
        .map(|i| {
            let mut at = |k: u32| (k as f32 - 9.5) * 2.0 + random() - 0.5;
            let (x, y, z) = (at(i % 20), at(i / 20 % 20), at(i / 400));
            let transform = [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z]];
            TlasInstance { hit_group: (random() * MATERIALS as f32) as u32, ..TlasInstance::new(&blas, transform, i) }
        })
        .collect();
    let tlas = device.create_tlas(instances.len() as u32)?;
    tlas.build(&instances)?;

    let names: Vec<String> = (0..MATERIALS).map(|n| format!("material{n}")).collect();
    let hit_groups: Vec<HitGroup> = names.iter().map(|n| HitGroup::closest_hit(n)).collect();
    let image = device.create_buffer(BufferDesc { size: (width * height) as u64 * 16, stride: 16, ..Default::default() })?;
    let pixels = device.create_buffer(BufferDesc { size: image.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    let queries = device.create_timestamps(2)?;
    let ticks = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() })?;
    let ways = [("TraceRay", ""), ("hit objects", "#define HIT_OBJECTS\n"), ("hit objects, reordered", "#define HIT_OBJECTS\n#define REORDER\n")];

    println!("{:>7} {:>5} | {}   (median GPU ms of {ROUNDS}, and against TraceRay)", "bounces", "cost", ways.map(|w| format!("{:>23}", w.0)).join(" | "));
    for bounces in [1, 8] {
        for cost in [0, 32, 256] {
            let mut tracers = Vec::new();
            for (_, defines) in ways {
                let library = shaders::hlsl(format!("{defines}#define BOUNCES {bounces}\n#define COST {cost}\n{LIBRARY}{}", materials()), "", "lib_6_5");
                let desc = RayTracerDesc { raygen: "raygen", miss: &["miss"], hit_groups: &hit_groups, max_payload_size: 28, srv: &[tlas.resource()], uav: &[&image], ..Default::default() };
                tracers.push(device.create_raytracer(&library, desc)?);
            }
            let mut times = vec![Vec::new(); ways.len()];
            let mut images = Vec::new();
            // Taking turns, in another order each round: what slows the GPU down slows them all.
            // The first round warms up.
            for round in 0..=ROUNDS {
                for k in 0..ways.len() {
                    let way = (k + round) % ways.len();
                    let mut list = device.create_command_list()?;
                    list.write_timestamp(&queries, 0)?;
                    list.dispatch_rays(&tracers[way], width, height, 1, &[])?;
                    list.write_timestamp(&queries, 1)?;
                    list.resolve_timestamps(&queries, 0..2, &ticks, 0)?;
                    device.submit(list)?.wait()?;
                    if round == 0 {
                        image.copy_to(&pixels, &CopyRegion::default())?;
                        images.push((way, pixels.readback(0, 0)?));
                        continue;
                    }
                    let t: Vec<u64> = ticks.readback(0, 0)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                    times[way].push((t[1] - t[0]) as f64 * device.timestamp_period_ns() / 1e6);
                }
            }
            let different = |way: usize| images[way].1.chunks(16).zip(images[0].1.chunks(16)).filter(|(a, b)| a != b).count();
            let median = |way: usize| {
                let mut t = times[way].clone();
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            };
            let row = |way: usize| match different(way) {
                0 => format!("{:>13.3} ({:>5.2}x)", median(way), median(0) / median(way)),
                n => format!("{:>13.3} ({:>5.2}x) {n} pixels differ", median(way), median(0) / median(way)),
            };
            println!("{bounces:>7} {cost:>5} | {}", (0..ways.len()).map(|w| format!("{:>23}", row(w))).collect::<Vec<_>>().join(" | "));
        }
    }
    Ok(())
}
