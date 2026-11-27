"""Bindless rendering: 256 objects, 256 different textures, ONE draw call.

This is the case bindless exists for. With classic binding, every object that uses its own
texture needs its own draw (rebind the texture, draw, repeat), and a shader can only see the
handful of textures bound to its slots. With bindless, every texture lives in one big
descriptor heap and the shader picks one by index, per instance, per pixel if it wants.

What happens here:

1. One compute dispatch paints all 256 textures: thread group z is the texture index, and each
   thread writes through ``ResourceDescriptorHeap[UAVS + z]`` (a different UAV per z, no
   rebinding). Every texture gets its own pattern and palette.
2. One instanced draw (6 vertices x 256 instances) lays the tiles out on a swirling grid; each
   instance chooses its texture with ``ResourceDescriptorHeap[SRVS + index]``. The index is
   different for every instance in the same draw, hence ``NonUniformResourceIndex``.

Run with ``--save`` to render one frame into ``bindless_gallery.ppm`` instead of a window.
Needs a backend with bindless graphics pipelines (D3D12, Vulkan with VK_EXT_mutable_descriptor_type, Metal with tier 2 argument buffers) and Shader Model 6.6 HLSL.
"""
import math
import platform
import struct
import sys

import compushady
from compushady import (
    HEAP_READBACK,
    SAMPLER_ADDRESS_MODE_CLAMP,
    SAMPLER_FILTER_LINEAR,
    Buffer,
    Compute,
    Rasterizer,
    Sampler,
    Texture2D,
)
from compushady.formats import B8G8R8A8_UNORM, R8G8B8A8_UNORM
from compushady.shaders import hlsl

COUNT = 256  # textures and tiles
SIZE = 64  # texture size
SLOTS = COUNT  # bindless slots per class: CBV i = i, SRV i = SLOTS + i, UAV i = 2 * SLOTS + i

PAINT = """
static const uint SLOTS = %d;
static const uint SIZE = %d;

float3 palette(float t, uint seed)
{
    float3 phase = float3(seed %% 7, seed %% 11, seed %% 13) / float3(7, 11, 13);
    return 0.5 + 0.5 * cos(6.28318 * (t + phase));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // Texture `id.z`, chosen by index: no binding per texture.
    RWTexture2D<float4> texture = ResourceDescriptorHeap[2 * SLOTS + id.z];
    float2 uv = (id.xy + 0.5) / SIZE * 2 - 1;
    float t;
    switch (id.z %% 5)
    {
        case 0: t = length(uv) * 3; break;                                       // rings
        case 1: t = (uv.x + uv.y) * 2; break;                                    // stripes
        case 2: t = (floor(uv.x * 4) + floor(uv.y * 4)) * 0.25; break;           // checker
        case 3: t = atan2(uv.y, uv.x) / 6.28318 * (2 + id.z %% 4); break;        // spiral
        default: t = sin(uv.x * 9) * cos(uv.y * 9) * 0.5; break;                // waves
    }
    float vignette = saturate(1.3 - length(uv) * 0.5);
    texture[id.xy] = float4(palette(t, id.z) * vignette, 1);
}
""" % (SLOTS, SIZE)

DRAW = """
static const uint SLOTS = %d;
static const uint COUNT = %d;

struct Push { float time; };
// Push constants come right after the CBV slots: b<SLOTS> on D3D12 (Vulkan ignores it).
[[vk::push_constant]] ConstantBuffer<Push> push : register(b%d);
SamplerState linear_sampler : register(s0);

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD;
    nointerpolation uint texture_index : TEXTURE;
};

VSOutput vs(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    // a 16 x 16 grid, swirled around the center over time
    float2 cell = float2(instance %% 16, instance / 16) - 7.5;
    float angle = push.time * 0.4 + length(cell) * 0.18;
    float2 center = float2(cell.x * cos(angle) - cell.y * sin(angle), cell.x * sin(angle) + cell.y * cos(angle)) / 9.0;
    float2 corners[6] = { float2(-1, -1), float2(-1, 1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(1, -1) };
    float2 corner = corners[vertex];
    float spin = push.time + instance * 0.7;
    float2 rotated = float2(corner.x * cos(spin) - corner.y * sin(spin), corner.x * sin(spin) + corner.y * cos(spin));
    VSOutput o;
    o.position = float4(center + rotated * 0.045, 0, 1);
    o.uv = corner * 0.5 + 0.5;
    // any texture for any instance: here a scrambled one
    o.texture_index = (instance * 97 + 13) %% COUNT;
    return o;
}

float4 ps(VSOutput i) : SV_Target
{
    // The index changes from tile to tile inside the same draw: NonUniformResourceIndex.
    Texture2D texture = ResourceDescriptorHeap[NonUniformResourceIndex(SLOTS + i.texture_index)];
    return texture.Sample(linear_sampler, i.uv);
}
""" % (SLOTS, COUNT, SLOTS)

print("Using device", compushady.get_current_device().name, "with backend", compushady.get_backend().name)

textures = [Texture2D(SIZE, SIZE, R8G8B8A8_UNORM) for _ in range(COUNT)]

# 1. paint every texture in one dispatch (they are its UAVs 0..255)
paint = Compute(hlsl.compile(PAINT, "main", "cs_6_6"), uav=textures, bindless=True, max_bindless=SLOTS)
paint.dispatch(SIZE // 8, SIZE // 8, COUNT)

# 2. draw every tile, each with its own texture (SRVs 0..255), in one draw call
target = Texture2D(768, 768, B8G8R8A8_UNORM)
rasterizer = Rasterizer(
    hlsl.compile(DRAW, "vs", "vs_6_6"),
    hlsl.compile(DRAW, "ps", "ps_6_6"),
    rtv=[target],
    srv=textures,
    samplers=[
        Sampler(
            address_mode_u=SAMPLER_ADDRESS_MODE_CLAMP,
            address_mode_v=SAMPLER_ADDRESS_MODE_CLAMP,
            filter_min=SAMPLER_FILTER_LINEAR,
            filter_mag=SAMPLER_FILTER_LINEAR,
        )
    ],
    push_size=4,
    bindless=True,
    max_bindless=SLOTS,
)


def render(t):
    rasterizer.clear((0.02, 0.02, 0.04, 1))
    rasterizer.draw(6, COUNT, push=struct.pack("f", t))  # 256 tiles, 256 textures, 1 draw


if "--save" in sys.argv:
    render(0.8)
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    pixels = readback.readback2d(target.row_pitch, target.width, target.height, 4)
    rgb = bytearray(target.width * target.height * 3)
    rgb[0::3] = pixels[2::4]  # BGRA -> RGB
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[0::4]
    with open("bindless_gallery.ppm", "wb") as f:
        f.write("P6\n{0} {1}\n255\n".format(target.width, target.height).encode("ascii"))
        f.write(rgb)
    print("saved bindless_gallery.ppm")
    sys.exit(0)

import glfw  # noqa: E402

glfw.init()
glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
window = glfw.create_window(target.width, target.height, "Bindless gallery: 256 textures, 1 draw", None, None)
if platform.system() == "Windows":
    swapchain = compushady.Swapchain(glfw.get_win32_window(window), B8G8R8A8_UNORM, 2)
elif platform.system() == "Darwin":
    from compushady.backends.metal import create_metal_layer

    swapchain = compushady.Swapchain(create_metal_layer(glfw.get_cocoa_window(window), B8G8R8A8_UNORM), B8G8R8A8_UNORM, 2)
else:
    swapchain = compushady.Swapchain((glfw.get_x11_display(), glfw.get_x11_window(window)), B8G8R8A8_UNORM, 2)

t = 0.0
while not glfw.window_should_close(window):
    glfw.poll_events()
    render(t)
    swapchain.present(target)
    t += 1 / 60.0

swapchain = None
glfw.terminate()
