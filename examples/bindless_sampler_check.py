"""Minimal check: bindless heap reads with and without a sampler binding."""
import struct
import sys

from compushady import HEAP_READBACK, Buffer, Compute, Sampler, Texture2D
from compushady.formats import R32_FLOAT
from compushady.shaders import hlsl

N = 4
SLOTS = 8

paint = hlsl.compile(
    """
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    RWTexture2D<float> t = ResourceDescriptorHeap[%d + tid.z];
    t[uint2(0, 0)] = 10.0 + tid.z;
}
"""
    % (2 * SLOTS),
    target="cs_6_6",
)

read = hlsl.compile(
    """
RWStructuredBuffer<float> output : register(u0);
[numthreads(%d, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    Texture2D<float> t = ResourceDescriptorHeap[NonUniformResourceIndex(%d + tid.x)];
    output[tid.x] = t[uint2(0, 0)];
}
"""
    % (N, SLOTS),
    target="cs_6_6",
)

textures = [Texture2D(1, 1, R32_FLOAT) for _ in range(N)]

ok = True
for samplers in ([], [Sampler()]):
    output = Buffer(4 * N, stride=4)
    Compute(paint, uav=textures, bindless=True, max_bindless=SLOTS).dispatch(1, 1, N)
    Compute(read, srv=textures, uav=[output], samplers=samplers, bindless=True, max_bindless=SLOTS).dispatch(1, 1, 1)
    rb = Buffer(output.size, HEAP_READBACK)
    output.copy_to(rb)
    values = struct.unpack("%df" % N, rb.readback())
    good = values == tuple(10.0 + i for i in range(N))
    ok = ok and good
    print("samplers=%d" % len(samplers), values, "OK" if good else "WRONG")
sys.exit(0 if ok else 1)
