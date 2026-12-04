"""Dynamic constant-buffer offsets (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md
§4, §7): CBV slots ``0..len(dynamic_cbv)`` read a window of their buffer at the offsets
``CommandList.set_dynamic_offsets`` sets per operation; the one-shot ``Compute.dispatch`` reads
offset 0, or its ``dynamic_offsets``."""
import struct
import unittest

import compushady
import compushady.config
from compushady import (
    DYNAMIC_OFFSET_ALIGNMENT,
    HEAP_READBACK,
    HEAP_UPLOAD,
    MAX_DYNAMIC_CBV,
    Buffer,
    CommandList,
    Compute,
    Rasterizer,
    Texture2D,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

compushady.config.set_debug(True)

ADD = """
cbuffer Record : register(b0) { uint value; };
struct Push { uint index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b1);
RWStructuredBuffer<uint> out_buffer : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_buffer[push.index] += value;
}
"""

TWO = """
cbuffer A : register(b0) { uint a; };
cbuffer B : register(b1) { uint b; };
RWStructuredBuffer<uint> out_buffer : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_buffer[0] = a + b * 1000;
}
"""

DRAW = """
cbuffer Color : register(b0) { float4 color; };
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target
{
    return color;
}
"""


def gpu(data, stride=0):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=stride)
    staging.copy_to(buf)
    return buf


def records(base):
    """16 records of 256 bytes, record ``i`` starting with ``base + i``."""
    data = bytearray(4096)
    for i in range(16):
        struct.pack_into("<I", data, i * 256, base + i)
    return gpu(bytes(data))


def read(buf):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%dI" % (buf.size // 4), rb.readback()))


class DynamicOffsetsTests(unittest.TestCase):
    def setUp(self):
        if not compushady.get_current_device().has_dynamic_constant_buffers:
            self.skipTest("no dynamic constant buffers on this device")

    def add(self, cb, out):
        return Compute(hlsl.compile(ADD), cbv=[cb], uav=[out], push_size=4, dynamic_cbv=[16])

    def test_compute(self):
        """16 dispatches of one list, each at its own record; the one-shot dispatch reads offset 0
        or its ``dynamic_offsets``."""
        cb, out = records(100), gpu(bytes(64), 4)
        c = self.add(cb, out)
        cl = CommandList()
        for i in range(16):
            cl.set_dynamic_offsets([i * DYNAMIC_OFFSET_ALIGNMENT])
            cl.dispatch(c, 1, 1, 1, struct.pack("<I", i))
        cl.submit().wait()
        self.assertEqual(read(out), list(range(100, 116)))
        c.dispatch(1, 1, 1, struct.pack("<I", 3))
        c.dispatch(1, 1, 1, struct.pack("<I", 4), dynamic_offsets=[5 * 256])
        got = read(out)
        self.assertEqual((got[3], got[4]), (103 + 100, 104 + 105))

    def test_errors(self):
        cb, out = records(0), gpu(bytes(64), 4)
        c = self.add(cb, out)
        cl = CommandList()
        with self.assertRaises(ValueError):
            cl.set_dynamic_offsets([100])
        with self.assertRaises(ValueError):
            cl.set_dynamic_offsets([0] * (MAX_DYNAMIC_CBV + 1))
        with self.assertRaises(ValueError):
            cl.dispatch(c, 1, 1, 1, struct.pack("<I", 0))
        cl.set_dynamic_offsets([4096])
        with self.assertRaises(ValueError):
            cl.dispatch(c, 1, 1, 1, struct.pack("<I", 0))
        with self.assertRaises(ValueError):
            c.dispatch(1, 1, 1, struct.pack("<I", 0), dynamic_offsets=[0, 0])

    def test_two_cbvs(self):
        a, b, out = records(0), records(50), gpu(bytes(4), 4)
        c = Compute(hlsl.compile(TWO), cbv=[a, b], uav=[out], dynamic_cbv=[16, 16])
        cl = CommandList()
        cl.set_dynamic_offsets([3 * 256, 7 * 256])
        cl.dispatch(c, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read(out), [3 + 57 * 1000])

    def test_per_draw(self):
        """Four draws in one pass, each in its own quadrant with its own colour."""
        colors = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0)]
        data = bytearray(1024)
        for i, color in enumerate(colors):
            struct.pack_into("<4f", data, i * 256, *color)
        cb = gpu(bytes(data))
        target = Texture2D(4, 4, R8G8B8A8_UNORM)
        r = Rasterizer(hlsl.compile(DRAW, "vs", "vs_6_0"), hlsl.compile(DRAW, "ps", "ps_6_0"), rtv=[target], cbv=[cb], dynamic_cbv=[16])
        cl = CommandList()
        cl.begin_render([(target, (0.0, 0.0, 0.0, 0.0))])
        for i in range(4):
            cl.set_scissor((i % 2) * 2, (i // 2) * 2, 2, 2)
            cl.set_dynamic_offsets([i * 256])
            cl.draw(r, 3)
        cl.end_render()
        cl.submit().wait()
        rb = Buffer(target.size, HEAP_READBACK)
        target.copy_to(rb)
        pixels = rb.readback2d(target.row_pitch, 4, 4, 4)
        for y in range(4):
            for x in range(4):
                want = bytes(int(c * 255) for c in colors[(y // 2) * 2 + x // 2])
                self.assertEqual(pixels[(y * 4 + x) * 4 : (y * 4 + x) * 4 + 4], want, "pixel ({0}, {1})".format(x, y))


if __name__ == "__main__":
    unittest.main()
