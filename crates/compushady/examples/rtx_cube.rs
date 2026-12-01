//! Hardware ray tracing over a cube: a BLAS with the 12 triangles of a cube and one with a
//! ground quad, two instances in a TLAS (the cube rotated), and a compute shader that casts
//! a camera ray per pixel with an inline `RayQuery`, shades the hit face and casts a shadow
//! ray toward the sun. Saved as `rtx_cube.ppm`.
//!
//! `cargo run -p compushady --example rtx_cube [d3d12|vulkan]`

use compushady::*;

const SHADER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> target : register(u0);

static const float3 SUN = normalize(float3(0.6, 1.0, 0.35));

// Object space normal of each face (two triangles per face, in index buffer order).
static const float3 FACE_NORMALS[6] = {
    float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)
};
static const float3 FACE_COLORS[6] = {
    float3(0.90, 0.25, 0.20), float3(0.20, 0.55, 0.90), float3(0.95, 0.80, 0.25),
    float3(0.30, 0.80, 0.40), float3(0.75, 0.35, 0.85), float3(0.95, 0.55, 0.20)
};

bool occluded(float3 origin, float3 direction)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;

    // Pinhole camera looking at the cube.
    float3 eye = float3(3.6, 2.6, 4.8);
    float3 forward = normalize(float3(0, 0, 0) - eye);
    float3 right = normalize(cross(forward, float3(0, 1, 0)));
    float3 up = cross(right, forward);
    float2 uv = (float2(id.xy) + 0.5) / float2(width, height) * 2 - 1;
    uv.y = -uv.y;
    uv.x *= float(width) / float(height);

    RayDesc ray;
    ray.Origin = eye;
    ray.Direction = normalize(forward * 1.8 + right * uv.x + up * uv.y);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();

    float3 sky = lerp(float3(0.85, 0.90, 1.0), float3(0.35, 0.55, 0.9), saturate(ray.Direction.y * 2));
    float3 color = sky;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        float3 hit = ray.Origin + ray.Direction * q.CommittedRayT();
        float3 normal;
        float3 albedo;
        if (q.CommittedInstanceID() == 1)
        {
            uint face = q.CommittedPrimitiveIndex() / 2;
            normal = normalize(mul(q.CommittedObjectToWorld3x4(), float4(FACE_NORMALS[face], 0)));
            albedo = FACE_COLORS[face];
        }
        else
        {
            normal = float3(0, 1, 0);
            float2 checker = floor(hit.xz * 1.0);
            albedo = fmod(abs(checker.x + checker.y), 2) < 1 ? float3(0.80, 0.80, 0.78) : float3(0.55, 0.55, 0.53);
        }
        float diffuse = saturate(dot(normal, SUN));
        if (diffuse > 0 && occluded(hit + normal * 0.002, SUN)) diffuse = 0;
        color = albedo * (0.18 + 0.82 * diffuse);
        // Fade the ground into the sky with distance.
        color = lerp(color, sky, saturate((q.CommittedRayT() - 8) / 20));
    }
    target[id.xy] = float4(pow(color, 1.0 / 2.2), 1);
}
"#;

fn gpu_buffer(device: &Device, data: &[u8]) -> Result<Buffer> {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() })?;
    staging.upload(data, 0)?;
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() })?;
    staging.copy_to(&buffer, &CopyRegion::default())?;
    Ok(buffer)
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    // f32 and u32 only: plain little-endian words.
    v.iter().flat_map(|x| unsafe { std::slice::from_raw_parts(x as *const T as *const u8, std::mem::size_of::<T>()) }.to_vec()).collect()
}

/// Rotation around Y by `yaw` then around X by `pitch`, as a row-major 3x4 transform.
fn rotation(yaw: f32, pitch: f32) -> [[f32; 4]; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
    let mut m = [[0.0f32; 4]; 3];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().take(3).enumerate() {
            *value = (0..3).map(|k| ry[r][k] * rx[k][c]).sum();
        }
    }
    m
}

fn main() -> Result<()> {
    let backend = std::env::args().nth(1).and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let device = Device::best(backend)?;
    println!("{:?} on {}", device.backend(), device.info().name);
    if !device.capabilities().raytracing {
        return Err(Error::Unsupported(format!("hardware ray tracing on {}", device.info().name)));
    }

    // Cube: vertex i has x/y/z = +1 when bit 0/1/2 of i is set; two triangles per face, the
    // faces in the order of FACE_NORMALS (+X, -X, +Y, -Y, +Z, -Z).
    let vertices: Vec<f32> = (0..8).flat_map(|i| [0, 1, 2].map(|b| if i & (1 << b) != 0 { 1.0 } else { -1.0 })).collect();
    #[rustfmt::skip]
    let indices: [u32; 36] = [
        1, 3, 7, 1, 7, 5,   0, 4, 6, 0, 6, 2,
        2, 6, 7, 2, 7, 3,   0, 1, 5, 0, 5, 4,
        4, 5, 7, 4, 7, 6,   0, 2, 3, 0, 3, 1,
    ];
    let cube_vertices = gpu_buffer(&device, &bytes(&vertices))?;
    let cube_indices = gpu_buffer(&device, &bytes(&indices))?;
    let cube = device.create_blas(&[BlasGeometry::Triangles {
        vertices: &cube_vertices,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 8,
        indices: Some(&cube_indices),
        index_offset: 0,
        index_count: 36,
    }])?;

    // Ground: a large quad at y = -1.
    let g = 40.0f32;
    let ground_vertices = gpu_buffer(&device, &bytes(&[-g, -1.0, -g, g, -1.0, -g, g, -1.0, g, -g, -1.0, -g, g, -1.0, g, -g, -1.0, g]))?;
    let ground = device.create_blas(&[BlasGeometry::Triangles {
        vertices: &ground_vertices,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 6,
        indices: None,
        index_offset: 0,
        index_count: 0,
    }])?;

    // The scene: the ground (instance 0) and the cube (instance 1), turned and floating a bit
    // above the ground so its shadow shows.
    let mut cube_transform = rotation(-0.35, 0.0);
    cube_transform[1][3] = 0.4;
    let tlas = device.create_tlas(2)?;
    tlas.build(&[TlasInstance::new(&ground, TlasInstance::IDENTITY, 0), TlasInstance::new(&cube, cube_transform, 1)])?;

    let (width, height) = (960, 540);
    let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
    let shader = shaders::hlsl(SHADER, "main", "cs_6_5");
    let compute = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&target], ..Default::default() })?;
    compute.dispatch(width.div_ceil(8), height.div_ceil(8), 1, &[])?;

    let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    target.copy_to(&readback, &CopyRegion::default())?;
    let pixels = readback.readback2d(target.row_pitch(), width, height, 4)?;
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write("rtx_cube.ppm", ppm).map_err(|e| Error::Value(e.to_string()))?;
    println!("saved rtx_cube.ppm");
    Ok(())
}
