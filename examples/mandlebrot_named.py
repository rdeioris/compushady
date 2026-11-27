"""The Mandelbrot example with resources bound by name instead of by slot.

The shader's resources are found by the names used in the HLSL (``Config`` for the cbuffer,
``target`` for the texture), so the ``register()`` numbers never appear on the Python side.

Run it with ``--save`` to render a single frame into ``mandlebrot_named.ppm`` instead of
opening a window (no glfw needed).
"""
import math
import platform
import struct
import sys

import compushady
import compushady.formats
from compushady.shaders import hlsl

print("Using device", compushady.get_current_device().name, "with backend", compushady.get_backend().name)

target = compushady.Texture2D(768, 768, compushady.formats.B8G8R8A8_UNORM)

config = compushady.Buffer(16, compushady.HEAP_UPLOAD)
config_fast = compushady.Buffer(config.size)

shader = hlsl.compile(
    """
cbuffer Config : register(b0)
{
    float multiplier;
};

RWTexture2D<float4> target : register(u0);

float mandlebrot(float2 xy)
{
    const uint max_iterations = 100;
    xy = (xy - 0.5) * 2 - float2(1, 0);
    float2 z = float2(0, 0);
    for (uint i = 0; i < max_iterations; i++)
    {
        z = float2(z.x * z.x - z.y * z.y, z.x * z.y * 2) + xy;
        if (length(z) > multiplier * 2) return float(i) / max_iterations;
    }
    return 1; // white
}

[numthreads(8, 8, 1)]
void main(int3 tid : SV_DispatchThreadID)
{
    uint width;
    uint height;
    target.GetDimensions(width, height);
    float2 xy = tid.xy / float2(width, height);
    float m = mandlebrot(xy);
    target[tid.xy] = float4(m, 0, multiplier, 1);
}
"""
)

# What the shader declares, by name: {'Config': ('cbv', 0), 'target': ('uav', 0)}
print("shader resources:", shader.reflection)

# Bind by name: no slot lists, any order.
compute = compushady.Compute(shader, bindings={"target": target, "Config": config_fast})


def render(t):
    config.upload(struct.pack("f", abs(math.sin(t))))
    config.copy_to(config_fast)
    compute.dispatch(target.width // 8, target.height // 8, 1)


if "--save" in sys.argv:
    render(1.0)
    readback = compushady.Buffer(target.size, compushady.HEAP_READBACK)
    target.copy_to(readback)
    pixels = readback.readback2d(target.row_pitch, target.width, target.height, 4)
    rgb = bytearray(target.width * target.height * 3)
    rgb[0::3] = pixels[2::4]  # BGRA -> RGB
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[0::4]
    with open("mandlebrot_named.ppm", "wb") as f:
        f.write("P6\n{0} {1}\n255\n".format(target.width, target.height).encode("ascii"))
        f.write(rgb)
    print("saved mandlebrot_named.ppm")
    sys.exit(0)

import glfw  # noqa: E402

glfw.init()
# we do not want implicit OpenGL!
glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)

window = glfw.create_window(target.width, target.height, "Mandlebrot (named bindings)", None, None)

if platform.system() == "Windows":
    swapchain = compushady.Swapchain(glfw.get_win32_window(window), compushady.formats.B8G8R8A8_UNORM, 2)
elif platform.system() == "Darwin":
    from compushady.backends.metal import create_metal_layer

    ca_metal_layer = create_metal_layer(glfw.get_cocoa_window(window), compushady.formats.B8G8R8A8_UNORM)
    swapchain = compushady.Swapchain(ca_metal_layer, compushady.formats.B8G8R8A8_UNORM, 2)
else:
    swapchain = compushady.Swapchain(
        (glfw.get_x11_display(), glfw.get_x11_window(window)), compushady.formats.B8G8R8A8_UNORM, 2
    )

t = 0
while not glfw.window_should_close(window):
    glfw.poll_events()
    render(t)
    swapchain.present(target)
    t += 0.02

swapchain = None  # this ensures the swapchain is destroyed before the window

glfw.terminate()
