//! The `rtx_cube` scene with a ray tracing pipeline instead of inline ray queries: a ray
//! generation shader casts the camera rays, closest hit shaders (one per instance, picked by
//! the instance's hit group) shade the cube and the ground and trace shadow rays toward the
//! sun, miss shaders draw the sky and mark lit points. Saved as `rtx_cube_pipeline.ppm`.
//!
//! `cargo run -p compushady --example rtx_cube_pipeline [d3d12|vulkan]`

use compushady::*;

const SHADER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> target : register(u0);

static const float3 SUN = normalize(float3(0.6, 1.0, 0.35));

static const float3 FACE_NORMALS[6] = {
    float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)
};
static const float3 FACE_COLORS[6] = {
    float3(0.90, 0.25, 0.20), float3(0.20, 0.55, 0.90), float3(0.95, 0.80, 0.25),
    float3(0.30, 0.80, 0.40), float3(0.75, 0.35, 0.85), float3(0.95, 0.55, 0.20)
};

struct Payload { float3 color; float distance; };
struct ShadowPayload { float lit; };

float3 sky(float3 direction)
{
    return lerp(float3(0.85, 0.90, 1.0), float3(0.35, 0.55, 0.9), saturate(direction.y * 2));
}

[shader("raygeneration")]
void raygen()
{
    uint2 id = DispatchRaysIndex().xy;
    uint2 size = DispatchRaysDimensions().xy;
    float3 eye = float3(3.6, 2.6, 4.8);
    float3 forward = normalize(-eye);
    float3 right = normalize(cross(forward, float3(0, 1, 0)));
    float3 up = cross(right, forward);
    float2 uv = (float2(id) + 0.5) / float2(size) * 2 - 1;
    uv.y = -uv.y;
    uv.x *= float(size.x) / float(size.y);

    RayDesc ray;
    ray.Origin = eye;
    ray.Direction = normalize(forward * 1.8 + right * uv.x + up * uv.y);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    // Hit group = the instance's own (cube or ground), miss shader 0 (sky).
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);

    float3 color = lerp(payload.color, sky(ray.Direction), saturate((payload.distance - 8) / 20));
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

// Diffuse lighting with a shadow ray toward the sun (miss shader 1 marks the point lit).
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

[shader("closesthit")]
void cube_hit(inout Payload payload, BuiltInTriangleIntersectionAttributes attributes)
{
    uint face = PrimitiveIndex() / 2;
    float3 normal = normalize(mul(ObjectToWorld3x4(), float4(FACE_NORMALS[face], 0)));
    payload.color = shade(FACE_COLORS[face], normal);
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

fn rotation_y(angle: f32) -> [[f32; 4]; 3] {
    let (s, c) = angle.sin_cos();
    [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0]]
}

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{:?} on {}", device.backend(), device.info().name);
    if !device.capabilities().raytracing_pipeline {
        return Err(Error::Unsupported(format!("ray tracing pipelines on {}", device.info().name)));
    }

    // Cube: vertex i has x/y/z = +1 when bit 0/1/2 of i is set; two triangles per face, faces
    // in the order of FACE_NORMALS (+X, -X, +Y, -Y, +Z, -Z).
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

    // Each instance picks its hit group: 0 is cube_hit, 1 is ground_hit.
    let mut cube_transform = rotation_y(-0.35);
    cube_transform[1][3] = 0.4;
    let tlas = device.create_tlas(2)?;
    tlas.build(&[
        TlasInstance { hit_group: 0, ..TlasInstance::new(&cube, cube_transform, 1) },
        TlasInstance { hit_group: 1, ..TlasInstance::new(&ground, TlasInstance::IDENTITY, 0) },
    ])?;

    let (width, height) = (960, 540);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;

    // A shader library: every [shader("...")] entry point, compiled for this device.
    let library = shaders::hlsl(SHADER, "", "lib_6_3");
    let raytracer = device.create_raytracer(
        &library,
        RayTracerDesc {
            raygen: "raygen",
            miss: &["sky_miss", "shadow_miss"],
            hit_groups: &[HitGroup::closest_hit("cube_hit"), HitGroup::closest_hit("ground_hit")],
            max_payload_size: 16,
            max_attribute_size: 8,
            // camera ray -> closest hit -> shadow ray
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
    std::fs::write("rtx_cube_pipeline.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved rtx_cube_pipeline.ppm");
    Ok(())
}
