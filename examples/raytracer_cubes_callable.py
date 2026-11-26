"""Three cubes, one closest hit shader, three callable shaders (Python version of the Rust
``rtx_cubes_callable`` example).

The closest hit shader works out the hit point and face in object space and lets
``CallShader`` paint it, picking the callable by the cube's ``InstanceID()`` (0: one color
per face, 1: stripes, 2: polka dots), then lights it and traces a shadow ray toward the sun.
The image is saved as ``raytracer_cubes_callable.ppm``.

Needs a device with ray tracing pipelines (DXR on D3D12, VK_KHR_ray_tracing_pipeline).
"""
import struct

import compushady
from compushady import (
    BLAS,
    HEAP_READBACK,
    HEAP_UPLOAD,
    SHADER_TARGET_TYPE_LIB,
    TLAS,
    Buffer,
    HitGroup,
    RayTracer,
    Texture2D,
    TLASInstance,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl
import math

SHADER = """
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
"""


def gpu_buffer(data):
    """Upload ``data`` to a GPU (default heap) buffer."""
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data))
    staging.copy_to(buffer)
    return buffer


def placed(yaw, x, y, z):
    """Rotation around Y by ``yaw``, translated to (x, y, z): a row-major 3x4 transform."""
    s, c = math.sin(yaw), math.cos(yaw)
    return (c, 0, s, x, 0, 1, 0, y, -s, 0, c, z)


print(
    "Using device",
    compushady.get_current_device().name,
    "with backend",
    compushady.get_backend().name,
)

# One cube BLAS (faces +X, -X, +Y, -Y, +Z, -Z, two triangles each), instanced three times.
vertices = []
for i in range(8):
    vertices += [1.0 if i & (1 << axis) else -1.0 for axis in range(3)]
indices = [
    1, 3, 7, 1, 7, 5,  0, 4, 6, 0, 6, 2,
    2, 6, 7, 2, 7, 3,  0, 1, 5, 0, 5, 4,
    4, 5, 7, 4, 7, 6,  0, 2, 3, 0, 3, 1,
]  # fmt: skip
cube = BLAS(
    gpu_buffer(struct.pack("{0}f".format(len(vertices)), *vertices)),
    gpu_buffer(struct.pack("{0}I".format(len(indices)), *indices)),
)

g = 40.0
ground = BLAS(gpu_buffer(struct.pack("18f", -g, -1, -g, g, -1, -g, g, -1, g, -g, -1, -g, g, -1, g, -g, -1, g)))

# InstanceID() of each cube is the callable that paints it; hit group 0 (cube_hit) for all of
# them, hit group 1 (ground_hit) for the ground.
tlas = TLAS(
    [
        TLASInstance(cube, placed(-0.25, -3.3, 0.3, 0.0), id=0),
        TLASInstance(cube, placed(-0.35, 0.0, 0.3, -0.5), id=1),
        TLASInstance(cube, placed(-0.9, 3.3, 0.3, 0.0), id=2),
        TLASInstance(ground, id=0, hit_group=1),
    ]
)

target = Texture2D(1280, 540, R8G8B8A8_UNORM)

raytracer = RayTracer(
    hlsl.compile(SHADER, target_type=SHADER_TARGET_TYPE_LIB),
    srv=[tlas],
    uav=[target],
    raygen="raygen",
    miss=["sky_miss", "shadow_miss"],
    hit_groups=[HitGroup(closest_hit="cube_hit"), HitGroup(closest_hit="ground_hit")],
    callable=["paint_faces", "paint_stripes", "paint_dots"],
    max_payload_size=28,  # the largest payload / callable parameter (Paint)
    max_recursion=2,  # camera ray -> closest hit -> shadow ray
)
raytracer.dispatch_rays(target.width, target.height, 1)

readback = Buffer(target.size, HEAP_READBACK)
target.copy_to(readback)
pixels = readback.readback2d(target.row_pitch, target.width, target.height, 4)

with open("raytracer_cubes_callable.ppm", "wb") as f:
    f.write("P6\n{0} {1}\n255\n".format(target.width, target.height).encode("ascii"))
    rgb = bytearray(target.width * target.height * 3)
    rgb[0::3] = pixels[0::4]
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[2::4]
    f.write(rgb)
print("saved raytracer_cubes_callable.ppm")
