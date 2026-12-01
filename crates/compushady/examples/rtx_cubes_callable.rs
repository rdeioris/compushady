//! Three cubes, one closest hit shader, three callable shaders: the closest hit shader works
//! out the hit point and face in object space and lets `CallShader` paint it, picking the
//! callable by the cube's `InstanceID()` (0: one color per face, 1: stripes, 2: polka dots).
//! Then it lights the result and traces a shadow ray, as in `rtx_cube_pipeline`.
//! Saved as `rtx_cubes_callable.ppm`.
//!
//! `cargo run -p compushady --example rtx_cubes_callable [d3d12|vulkan]`

use compushady::*;

const SHADER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> target : register(u0);

static const float3 SUN = normalize(float3(0.6, 1.0, 0.35));

static const float3 FACE_NORMALS[6] = {
    float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)
};

struct Payload { float3 color; float distance; };
struct ShadowPayload { float lit; };

// What a callable gets (object space hit point and face) and returns (color).
struct Paint { float3 position; uint face; float3 color; };

float3 sky(float3 direction)
{
    return lerp(float3(0.85, 0.90, 1.0), float3(0.35, 0.55, 0.9), saturate(direction.y * 2));
}

// The two coordinates across a face, in [-1, 1].
float2 face_uv(float3 p, uint face)
{
    return face < 2 ? p.yz : (face < 4 ? p.xz : p.xy);
}

[shader("raygeneration")]
void raygen()
{
    uint2 id = DispatchRaysIndex().xy;
    uint2 size = DispatchRaysDimensions().xy;
    float3 eye = float3(0, 3.2, 8.5);
    float3 forward = normalize(float3(0, -0.2, 0) - eye);
    float3 right = normalize(cross(forward, float3(0, 1, 0)));
    float3 up = cross(right, forward);
    float2 uv = (float2(id) + 0.5) / float2(size) * 2 - 1;
    uv.y = -uv.y;
    uv.x *= float(size.x) / float(size.y);

    RayDesc ray;
    ray.Origin = eye;
    ray.Direction = normalize(forward * 1.9 + right * uv.x + up * uv.y);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    float3 color = lerp(payload.color, sky(ray.Direction), saturate((payload.distance - 12) / 20));
    target[id] = float4(pow(color, 1.0 / 2.2), 1);
}

[shader("miss")]
void sky_miss(inout Payload payload)
{
    payload.color = sky(WorldRayDirection());
    payload.distance = 0;
}

[shader("miss")]
void shadow_miss(inout ShadowPayload payload)
{
    payload.lit = 1;
}

float3 shade(float3 albedo, float3 normal)
{
    float3 position = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    float diffuse = saturate(dot(normal, SUN));
    if (diffuse > 0)
    {
        RayDesc ray;
        ray.Origin = position + normal * 0.002;
        ray.Direction = SUN;
        ray.TMin = 0.001;
        ray.TMax = 100;
        ShadowPayload shadow;
        shadow.lit = 0;
        TraceRay(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 0xff, 0, 1, 1, ray, shadow);
        diffuse *= shadow.lit;
    }
    return albedo * (0.18 + 0.82 * diffuse);
}

// One closest hit shader for every cube: the callable picked by InstanceID() paints it.
[shader("closesthit")]
void cube_hit(inout Payload payload, BuiltInTriangleIntersectionAttributes attributes)
{
    Paint paint;
    paint.position = ObjectRayOrigin() + ObjectRayDirection() * RayTCurrent();
    paint.face = PrimitiveIndex() / 2;
    paint.color = float3(1, 0, 1);
    CallShader(InstanceID(), paint);
    float3 normal = normalize(mul(ObjectToWorld3x4(), float4(FACE_NORMALS[paint.face], 0)));
    payload.color = shade(paint.color, normal);
    payload.distance = RayTCurrent();
}

[shader("closesthit")]
void ground_hit(inout Payload payload, BuiltInTriangleIntersectionAttributes attributes)
{
    float3 position = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    float2 checker = floor(position.xz);
    float3 albedo = fmod(abs(checker.x + checker.y), 2) < 1 ? float3(0.80, 0.80, 0.78) : float3(0.55, 0.55, 0.53);
    payload.color = shade(albedo, float3(0, 1, 0));
    payload.distance = RayTCurrent();
}

// Callable 0: one color per face.
[shader("callable")]
void paint_faces(inout Paint paint)
{
    static const float3 COLORS[6] = {
        float3(0.90, 0.25, 0.20), float3(0.20, 0.55, 0.90), float3(0.95, 0.80, 0.25),
        float3(0.30, 0.80, 0.40), float3(0.75, 0.35, 0.85), float3(0.95, 0.55, 0.20)
    };
    paint.color = COLORS[paint.face];
}

// Callable 1: diagonal stripes.
[shader("callable")]
void paint_stripes(inout Paint paint)
{
    float2 uv = face_uv(paint.position, paint.face);
    paint.color = frac((uv.x + uv.y) * 2.5) < 0.5 ? float3(0.95, 0.95, 0.92) : float3(0.15, 0.45, 0.85);
}

// Callable 2: polka dots.
[shader("callable")]
void paint_dots(inout Paint paint)
{
    float2 cell = frac((face_uv(paint.position, paint.face) + 1) * 2) - 0.5;
    paint.color = length(cell) < 0.3 ? float3(0.98, 0.92, 0.30) : float3(0.85, 0.20, 0.35);
}
"#;

fn gpu_buffer(device: &Device, data: &[u8]) -> Result<Buffer> {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() })?;
    staging.upload(data, 0)?;
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() })?;
    staging.copy_to(&buffer, &CopyRegion::default())?;
    Ok(buffer)
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Rotation around Y by `yaw`, translated to `at`.
fn placed(yaw: f32, at: [f32; 3]) -> [[f32; 4]; 3] {
    let (s, c) = yaw.sin_cos();
    [[c, 0.0, s, at[0]], [0.0, 1.0, 0.0, at[1]], [-s, 0.0, c, at[2]]]
}

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{:?} on {}", device.backend(), device.info().name);
    if !device.capabilities().raytracing_pipeline {
        return Err(Error::Unsupported(format!("ray tracing pipelines on {}", device.info().name)));
    }

    // One cube BLAS (faces +X, -X, +Y, -Y, +Z, -Z, two triangles each), instanced three times.
    let vertices: Vec<f32> = (0..8).flat_map(|i| [0, 1, 2].map(|b| if i & (1 << b) != 0 { 1.0 } else { -1.0 })).collect();
    #[rustfmt::skip]
    let indices: [u32; 36] = [
        1, 3, 7, 1, 7, 5,   0, 4, 6, 0, 6, 2,
        2, 6, 7, 2, 7, 3,   0, 1, 5, 0, 5, 4,
        4, 5, 7, 4, 7, 6,   0, 2, 3, 0, 3, 1,
    ];
    let cube_vertices = gpu_buffer(&device, &floats(&vertices))?;
    let cube_indices = gpu_buffer(&device, &indices.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>())?;
    let cube = device.create_blas(&[BlasGeometry::Triangles {
        vertices: &cube_vertices,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 8,
        indices: Some(&cube_indices),
        index_offset: 0,
        index_count: 36,
    }])?;

    let g = 40.0f32;
    let ground_vertices = gpu_buffer(&device, &floats(&[-g, -1.0, -g, g, -1.0, -g, g, -1.0, g, -g, -1.0, -g, g, -1.0, g, -g, -1.0, g]))?;
    let ground = device.create_blas(&[BlasGeometry::Triangles {
        vertices: &ground_vertices,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 6,
        indices: None,
        index_offset: 0,
        index_count: 0,
    }])?;

    // InstanceID() of each cube is the callable that paints it; hit group 0 is cube_hit for
    // all of them, hit group 1 is the ground.
    let tlas = device.create_tlas(4)?;
    tlas.build(&[
        TlasInstance::new(&cube, placed(-0.25, [-3.3, 0.3, 0.0]), 0),
        TlasInstance::new(&cube, placed(-0.35, [0.0, 0.3, -0.5]), 1),
        TlasInstance::new(&cube, placed(-0.9, [3.3, 0.3, 0.0]), 2),
        TlasInstance { hit_group: 1, ..TlasInstance::new(&ground, TlasInstance::IDENTITY, 0) },
    ])?;

    let (width, height) = (1280, 540);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
    let raytracer = device.create_raytracer(
        &shaders::hlsl(SHADER, "", "lib_6_3"),
        RayTracerDesc {
            raygen: "raygen",
            miss: &["sky_miss", "shadow_miss"],
            hit_groups: &[HitGroup::closest_hit("cube_hit"), HitGroup::closest_hit("ground_hit")],
            callable: &["paint_faces", "paint_stripes", "paint_dots"],
            // the largest of the payloads and of the callable parameter (Paint, 28 bytes)
            max_payload_size: 28,
            max_attribute_size: 8,
            max_recursion: 2,
            srv: &[tlas.resource()],
            uav: &[&target],
            ..Default::default()
        },
    )?;
    raytracer.dispatch_rays(width, height, 1, &[])?;

    let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    target.copy_to(&readback, &CopyRegion::default())?;
    let pixels = readback.readback2d(target.row_pitch(), width, height, 4)?;
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write("rtx_cubes_callable.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved rtx_cubes_callable.ppm");
    Ok(())
}
