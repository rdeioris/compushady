"""Animated gradient straight on the display through DRM/KMS (Linux console, no X11/Wayland).

    COMPUSHADY_BACKEND=vulkan python3 kms_gradient.py [frames]
"""
import struct
import sys
import time

import compushady
from compushady import Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl
from compushady.utils import create_swapchain_kms

frames = int(sys.argv[1]) if len(sys.argv) > 1 else 300

swapchain = create_swapchain_kms(R8G8B8A8_UNORM)
print("KMS {0}x{1} on {2} ({3})".format(swapchain.width, swapchain.height, compushady.get_current_device().name, compushady.get_backend().name))
target = Texture2D(swapchain.width, swapchain.height, R8G8B8A8_UNORM)

shader = hlsl.compile(
    """
struct Params { float time; float width; float height; float pad; };
[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
RWTexture2D<float4> target : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    float2 uv = tid.xy / float2(params.width, params.height);
    float t = params.time;
    target[tid.xy] = float4(0.5 + 0.5 * sin(t + uv.x * 6.28), uv.y, 0.5 + 0.5 * cos(t * 0.7 + uv.y * 3.14), 1);
}
"""
)
compute = Compute(shader, uav=[target], push_size=16)

start = time.time()
for i in range(frames):
    compute.dispatch((target.width + 7) // 8, (target.height + 7) // 8, 1, struct.pack("ffff", time.time() - start, target.width, target.height, 0))
    swapchain.present(target)
elapsed = time.time() - start
print("{0} frames in {1:.1f} s: {2:.1f} fps".format(frames, elapsed, frames / elapsed))
swapchain = None  # restore the console before exiting
