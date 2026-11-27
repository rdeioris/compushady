"""Modern bindless: ONE descriptor heap, three pipelines, indices living in GPU data.

The point of an application-owned heap: every resource is registered once and gets a stable
index; any pipeline created with the heap can read it, with no binding work per pipeline or per
draw. The indices are just numbers, so they go wherever data goes, here a "material table"
buffer the draw reads per instance.

    heap = DescriptorHeap()
    albedo = heap.add_srv(texture)      # -> an index, valid for every pipeline below

1. paint (compute): writes 64 textures, each through its own UAV index
   (read from a table in the heap: no assumption that indices are contiguous).
2. draw (rasterizer): 64 spinning tiles in ONE draw; each instance looks up its material in a
   GPU buffer, which holds the SRV index of its texture, and samples it with a sampler that is
   also in the heap (`SamplerDescriptorHeap`).
3. post (compute): reads the rendered scene through its SRV index and writes the final image
   through a UAV index (chromatic aberration, vignette, scanlines).

In the window, a tile gets a new texture every half second: the new one is added to the heap,
its index written into the material table, and the old index removed. The removal is deferred
until the GPU is done with the frames that may still use it, then the index is reused.

Run with ``--save`` to render one frame into ``bindless_heap.ppm``.
Needs D3D12 or Vulkan (descriptor heaps) and Shader Model 6.6 HLSL.
"""
import math
import platform
import random
import struct
import sys

import compushady
from compushady import (
    HEAP_READBACK,
    HEAP_UPLOAD,
    SAMPLER_ADDRESS_MODE_CLAMP,
    SAMPLER_FILTER_LINEAR,
    Buffer,
    Compute,
    DescriptorHeap,
    Rasterizer,
    Sampler,
    Texture2D,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

TILES = 64
SIZE = 64
WIDTH, HEIGHT = 768, 768

PAINT = """
struct Push { uint table; uint seed; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float3 palette(float t, uint seed)
{
    float3 phase = float3(seed %% 7, seed %% 11, seed %% 13) / float3(7, 11, 13);
    return 0.5 + 0.5 * cos(6.28318 * (t + phase));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // the table holds the UAV index of each texture to paint
    StructuredBuffer<uint> table = ResourceDescriptorHeap[push.table];
    RWTexture2D<float4> texture = ResourceDescriptorHeap[NonUniformResourceIndex(table[id.z])];
    uint seed = push.seed + id.z * 31;
    float2 uv = (id.xy + 0.5) / %d * 2 - 1;
    float t;
    switch (seed %% 4)
    {
        case 0: t = length(uv) * 3; break;
        case 1: t = (uv.x + uv.y) * 2; break;
        case 2: t = (floor(uv.x * 4) + floor(uv.y * 4)) * 0.25; break;
        default: t = atan2(uv.y, uv.x) / 6.28318 * 3; break;
    }
    texture[id.xy] = float4(palette(t, seed) * saturate(1.3 - length(uv) * 0.5), 1);
}
""" % SIZE

DRAW = """
struct Push { uint materials; uint linear_sampler; float time; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

struct VSOutput { float4 position : SV_Position; float2 uv : TEXCOORD; nointerpolation uint texture_index : TEXTURE; };

VSOutput vs(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    // the material table: per instance, the SRV index of its texture
    StructuredBuffer<uint> materials = ResourceDescriptorHeap[push.materials];
    float2 cell = float2(instance % 8, instance / 8) - 3.5;
    float2 corners[6] = { float2(-1, -1), float2(-1, 1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(1, -1) };
    float spin = push.time * 0.8 + instance * 0.4;
    float2 c = corners[vertex];
    float2 rotated = float2(c.x * cos(spin) - c.y * sin(spin), c.x * sin(spin) + c.y * cos(spin));
    float bob = sin(push.time * 1.5 + instance * 0.9) * 0.02;
    VSOutput o;
    o.position = float4(cell / 4.6 + rotated * 0.085 + float2(0, bob), 0, 1);
    o.uv = c * 0.5 + 0.5;
    o.texture_index = materials[instance];
    return o;
}

float4 ps(VSOutput i) : SV_Target
{
    Texture2D texture = ResourceDescriptorHeap[NonUniformResourceIndex(i.texture_index)];
    SamplerState linear_sampler = SamplerDescriptorHeap[push.linear_sampler];
    return texture.Sample(linear_sampler, i.uv);
}
"""

POST = """
struct Push { uint scene; uint output_index; uint linear_sampler; float time; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    Texture2D scene = ResourceDescriptorHeap[push.scene];
    RWTexture2D<float4> output = ResourceDescriptorHeap[push.output_index];
    SamplerState linear_sampler = SamplerDescriptorHeap[push.linear_sampler];
    uint width, height;
    output.GetDimensions(width, height);
    float2 uv = (id.xy + 0.5) / float2(width, height);
    float2 from_center = uv - 0.5;
    float2 shift = from_center * 0.012;
    float3 color;
    color.r = scene.SampleLevel(linear_sampler, uv + shift, 0).r;
    color.g = scene.SampleLevel(linear_sampler, uv, 0).g;
    color.b = scene.SampleLevel(linear_sampler, uv - shift, 0).b;
    color *= saturate(1.25 - dot(from_center, from_center) * 2.2);       // vignette
    color *= 0.92 + 0.08 * sin(id.y * 3.14159 + push.time * 4);          // scanlines
    output[id.xy] = float4(color, 1);
}
"""

print("Using device", compushady.get_current_device().name, "with backend", compushady.get_backend().name)

heap = DescriptorHeap(resources=1024, samplers=16)

# one sampler, used by the draw and by the post pass
linear = heap.add_sampler(
    Sampler(
        address_mode_u=SAMPLER_ADDRESS_MODE_CLAMP,
        address_mode_v=SAMPLER_ADDRESS_MODE_CLAMP,
        filter_min=SAMPLER_FILTER_LINEAR,
        filter_mag=SAMPLER_FILTER_LINEAR,
    )
)


def gpu_u32(values, buffer=None):
    data = struct.pack("{0}I".format(len(values)), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    if buffer is None:
        buffer = Buffer(len(data), stride=4)
    staging.copy_to(buffer)
    return buffer


paint = Compute(hlsl.compile(PAINT, "main", "cs_6_6"), heap=heap, push_size=8)


def new_textures(count, seed):
    """Paint `count` new textures in one dispatch; returns them with their SRV indices."""
    textures = [Texture2D(SIZE, SIZE, R8G8B8A8_UNORM) for _ in range(count)]
    uav_indices = [heap.add_uav(t) for t in textures]
    table = heap.add_srv(gpu_u32(uav_indices))
    paint.dispatch(SIZE // 8, SIZE // 8, count, struct.pack("II", table, seed))
    # the UAV entries and the table were only needed for painting
    for index in uav_indices + [table]:
        heap.remove(index)
    return textures, [heap.add_srv(t) for t in textures]


textures, srv_indices = new_textures(TILES, 1)

# the material table: per tile, the SRV index of its texture (data, not bindings)
materials_buffer = gpu_u32(srv_indices)
materials = heap.add_srv(materials_buffer)

scene = Texture2D(WIDTH, HEIGHT, R8G8B8A8_UNORM)
final = Texture2D(WIDTH, HEIGHT, R8G8B8A8_UNORM)
scene_srv = heap.add_srv(scene)
final_uav = heap.add_uav(final)

draw = Rasterizer(hlsl.compile(DRAW, "vs", "vs_6_6"), hlsl.compile(DRAW, "ps", "ps_6_6"), rtv=[scene], heap=heap, push_size=12)
post = Compute(hlsl.compile(POST, "main", "cs_6_6"), heap=heap, push_size=16)


def render(t):
    draw.clear((0.03, 0.03, 0.06, 1))
    draw.draw(6, TILES, push=struct.pack("IIf", materials, linear, t))
    post.dispatch(WIDTH // 8, HEIGHT // 8, 1, struct.pack("IIIf", scene_srv, final_uav, linear, t))


if "--save" in sys.argv:
    render(1.2)
    readback = Buffer(final.size, HEAP_READBACK)
    final.copy_to(readback)
    pixels = readback.readback2d(final.row_pitch, WIDTH, HEIGHT, 4)
    rgb = bytearray(WIDTH * HEIGHT * 3)
    rgb[0::3] = pixels[0::4]
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[2::4]
    with open("bindless_heap.ppm", "wb") as f:
        f.write("P6\n{0} {1}\n255\n".format(WIDTH, HEIGHT).encode("ascii"))
        f.write(rgb)
    print("saved bindless_heap.ppm ({0} resources, {1} samplers in the heap)".format(heap.resources, heap.samplers))
    sys.exit(0)

import glfw  # noqa: E402

glfw.init()
glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
window = glfw.create_window(WIDTH, HEIGHT, "Bindless heap: 1 heap, 3 pipelines", None, None)
if platform.system() == "Windows":
    swapchain = compushady.Swapchain(glfw.get_win32_window(window), R8G8B8A8_UNORM, 2)
elif platform.system() == "Darwin":
    from compushady.backends.metal import create_metal_layer

    swapchain = compushady.Swapchain(create_metal_layer(glfw.get_cocoa_window(window), R8G8B8A8_UNORM), R8G8B8A8_UNORM, 2)
else:
    swapchain = compushady.Swapchain((glfw.get_x11_display(), glfw.get_x11_window(window)), R8G8B8A8_UNORM, 2)

t = 0.0
next_swap = 0.5
seed = 1000
while not glfw.window_should_close(window):
    glfw.poll_events()
    if t >= next_swap:
        # a tile gets a new texture: add it, point the material table at it, remove the old
        # index (reused once the GPU is done with the frames that may still read it)
        tile = random.randrange(TILES)
        seed += 1
        new, (new_index,) = new_textures(1, seed)
        heap.remove(srv_indices[tile])
        textures[tile], srv_indices[tile] = new[0], new_index
        gpu_u32(srv_indices, materials_buffer)
        next_swap += 0.5
    render(t)
    swapchain.present(final)
    t += 1 / 60.0

swapchain = None
glfw.terminate()
