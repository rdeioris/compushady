import struct
import unittest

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
from compushady.formats import R8G8B8A8_UNORM, R32_FLOAT
from compushady.shaders import hlsl

ADD = """
struct Push { uint a; uint b; uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint> a = ResourceDescriptorHeap[push.a];
    StructuredBuffer<uint> b = ResourceDescriptorHeap[push.b];
    RWStructuredBuffer<uint> o = ResourceDescriptorHeap[push.out_index];
    o[id.x] = a[id.x] * 10 + b[id.x];
}
"""

INCREMENT = """
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[id.x] += 1;
}
"""

SAMPLE = """
struct Push { uint texture; uint sampler_index; uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(1, 1, 1)]
void main()
{
    Texture2D<float4> t = ResourceDescriptorHeap[push.texture];
    SamplerState s = SamplerDescriptorHeap[push.sampler_index];
    RWStructuredBuffer<float4> o = ResourceDescriptorHeap[push.out_index];
    o[0] = t.SampleLevel(s, float2(0.5, 0.5), 0);
}
"""

RASTER = """
struct Push { uint color; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target
{
    StructuredBuffer<float4> c = ResourceDescriptorHeap[push.color];
    return c[0];
}
"""


def gpu(data, stride=4):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def u32s(values):
    return gpu(struct.pack("{0}I".format(len(values)), *values))


def read(buffer, fmt="I"):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("{0}{1}".format(buffer.size // 4, fmt), readback.readback()))


class DescriptorHeapTests(unittest.TestCase):
    def setUp(self):
        try:
            self.heap = DescriptorHeap(64, 4)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def shader(self, source, entry="main", target="cs_6_6"):
        try:
            return hlsl.compile(source, entry, target)
        except (ValueError, NotImplementedError) as e:
            # older DXC builds cannot compile the SM 6.6 heaps to SPIR-V
            self.skipTest(str(e))

    def test_shared_between_pipelines(self):
        add, increment = self.shader(ADD), self.shader(INCREMENT)
        a, b, out = u32s([1, 2, 3, 4]), u32s([5, 6, 7, 8]), u32s([0] * 4)
        ia, ib, io = self.heap.add_srv(a), self.heap.add_srv(b), self.heap.add_uav(out)
        self.assertEqual(self.heap.resources, 3)
        first = Compute(add, heap=self.heap, push_size=12)
        second = Compute(increment, heap=self.heap, push_size=4)
        first.dispatch(1, 1, 1, struct.pack("3I", ia, ib, io))
        self.assertEqual(read(out), [15, 26, 37, 48])
        second.dispatch(1, 1, 1, struct.pack("I", io))
        self.assertEqual(read(out), [16, 27, 38, 49])
        # in-place update
        self.heap.set_srv(ia, u32s([100, 200, 300, 400]))
        first.dispatch(1, 1, 1, struct.pack("3I", ia, ib, io))
        self.assertEqual(read(out), [1005, 2006, 3007, 4008])

    def test_sampler(self):
        shader = self.shader(SAMPLE)
        texture = Texture2D(2, 2, R32_FLOAT)
        staging = Buffer(texture.row_pitch * 2, HEAP_UPLOAD)
        staging.upload2d(struct.pack("4f", 0, 1, 0, 1), texture.row_pitch, 2, 2, 4)
        staging.copy_to(texture)
        out = Buffer(16, stride=16)
        sampler = Sampler(
            address_mode_u=SAMPLER_ADDRESS_MODE_CLAMP,
            address_mode_v=SAMPLER_ADDRESS_MODE_CLAMP,
            filter_min=SAMPLER_FILTER_LINEAR,
            filter_mag=SAMPLER_FILTER_LINEAR,
        )
        it, io, isamp = self.heap.add_srv(texture), self.heap.add_uav(out), self.heap.add_sampler(sampler)
        self.assertEqual(self.heap.samplers, 1)
        Compute(shader, heap=self.heap, push_size=12).dispatch(1, 1, 1, struct.pack("3I", it, isamp, io))
        self.assertAlmostEqual(read(out, "f")[0], 0.5, places=2)

    def test_remove_and_reuse(self):
        a = u32s([0] * 4)
        index = self.heap.add_srv(a)
        self.heap.remove(index)
        self.assertEqual(self.heap.add_srv(a), index)
        with self.assertRaises(ValueError):
            self.heap.remove(63)
        with self.assertRaises(ValueError):
            self.heap.set_srv(62, a)
        self.assertEqual(self.heap.capacity, (64, 4))

    def test_no_slots_with_a_heap(self):
        shader = self.shader(INCREMENT)
        with self.assertRaises(ValueError):
            Compute(shader, heap=self.heap, uav=[u32s([0] * 4)], push_size=4)

    def test_rasterizer(self):
        vs, ps = self.shader(RASTER, "vs", "vs_6_6"), self.shader(RASTER, "ps", "ps_6_6")
        red = gpu(struct.pack("4f", 1, 0, 0, 1), stride=16)
        target = Texture2D(8, 8, R8G8B8A8_UNORM)
        try:
            rasterizer = Rasterizer(vs, ps, rtv=[target], heap=self.heap, push_size=4)
        except NotImplementedError as e:
            self.skipTest(str(e))
        rasterizer.draw(3, push=struct.pack("I", self.heap.add_srv(red)))
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        self.assertEqual(readback.readback2d(target.row_pitch, 8, 8, 4)[:4], b"\xff\x00\x00\xff")
