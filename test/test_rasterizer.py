import struct
import unittest

import compushady
from compushady import HEAP_READBACK, Buffer, Rasterizer, Texture2D
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM
from compushady.shaders import hlsl

# A full-screen triangle at depth z, colored by push constants.
SHADER = """
struct Push { float4 color; float z; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], push.z, 1);
}

float4 ps() : SV_Target
{
    return push.color;
}
"""

TRIANGLE = """
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(0, 0.6), float2(0.6, -0.6), float2(-0.6, -0.6) };
    return float4(p[id], 0, 1);
}

float4 ps() : SV_Target
{
    return float4(1, 0, 0, 1);
}
"""


def push(color, z):
    return struct.pack("8f", color[0], color[1], color[2], color[3], z, 0, 0, 0)


class RasterizerTests(unittest.TestCase):
    def setUp(self):
        # probe with a color target only: no depth texture is created where Rasterizers do
        # not exist (wgpu cannot make D32_FLOAT textures yet)
        try:
            Rasterizer(
                hlsl.compile(TRIANGLE, "vs", "vs_6_0"),
                hlsl.compile(TRIANGLE, "ps", "ps_6_0"),
                rtv=[Texture2D(8, 8, R8G8B8A8_UNORM)],
            )
        except NotImplementedError as e:
            self.skipTest(str(e))

    def _rasterizer(self, source, **kwargs):
        try:
            return Rasterizer(hlsl.compile(source, "vs", "vs_6_0"), hlsl.compile(source, "ps", "ps_6_0"), **kwargs)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def _pixels(self, target):
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        return readback.readback2d(target.row_pitch, target.width, target.height, 4)

    def _pixel(self, target, x, y):
        offset = (y * target.width + x) * 4
        return tuple(self._pixels(target)[offset : offset + 4])

    def test_triangle(self):
        target = Texture2D(64, 64, R8G8B8A8_UNORM)
        rasterizer = self._rasterizer(TRIANGLE, rtv=[target])
        rasterizer.clear((0, 0, 0, 1))
        rasterizer.draw(3)
        self.assertEqual(self._pixel(target, 32, 32), (255, 0, 0, 255))
        self.assertEqual(self._pixel(target, 0, 0), (0, 0, 0, 255))
        # pointing up: wide near the bottom, narrow near the top
        self.assertEqual(self._pixel(target, 20, 45), (255, 0, 0, 255))
        self.assertEqual(self._pixel(target, 20, 19), (0, 0, 0, 255))

    def test_clear_default_is_transparent_black(self):
        target = Texture2D(8, 8, R8G8B8A8_UNORM)
        rasterizer = self._rasterizer(TRIANGLE, rtv=[target])
        rasterizer.clear((1, 1, 1, 1))
        rasterizer.clear()
        self.assertEqual(self._pixel(target, 4, 4), (0, 0, 0, 0))

    def test_depth_and_push_constants(self):
        target = Texture2D(16, 16, R8G8B8A8_UNORM)
        depth = Texture2D(16, 16, D32_FLOAT)
        rasterizer = self._rasterizer(SHADER, rtv=[target], dsv=depth, push_size=32)
        rasterizer.clear()
        rasterizer.draw(3, push=push((1, 0, 0, 1), 0.5))
        rasterizer.draw(3, push=push((0, 1, 0, 1), 0.7))  # behind: rejected
        self.assertEqual(self._pixel(target, 8, 8), (255, 0, 0, 255))
        rasterizer.draw(3, push=push((0, 0, 1, 1), 0.3))  # in front
        self.assertEqual(self._pixel(target, 8, 8), (0, 0, 255, 255))

    def test_draw_submit(self):
        target = Texture2D(16, 16, R8G8B8A8_UNORM)
        rasterizer = self._rasterizer(TRIANGLE, rtv=[target])
        rasterizer.clear_submit((0, 0, 0, 1)).wait()
        fence = rasterizer.draw_submit(3)
        fence.wait()
        self.assertTrue(fence.done)
        self.assertEqual(self._pixel(target, 8, 8), (255, 0, 0, 255))

    def test_mismatched_targets(self):
        a = Texture2D(16, 16, R8G8B8A8_UNORM)
        b = Texture2D(8, 8, R8G8B8A8_UNORM)
        with self.assertRaises((ValueError, NotImplementedError)):
            Rasterizer(hlsl.compile(TRIANGLE, "vs", "vs_6_0"), hlsl.compile(TRIANGLE, "ps", "ps_6_0"), rtv=[a, b])

    def test_mesh_shaders_unsupported(self):
        target = Texture2D(8, 8, R8G8B8A8_UNORM)
        with self.assertRaises(NotImplementedError):
            Rasterizer(b"", b"", ms=b"\x00", rtv=[target])


BINDLESS = """
struct Push { uint index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b4);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target
{
    StructuredBuffer<float4> color = ResourceDescriptorHeap[4 + push.index];  // SRV i = slots + i
    return color[0];
}
"""


class BindlessRasterizerTests(unittest.TestCase):
    def test_bindless(self):
        from compushady import HEAP_UPLOAD

        colors = []
        for c in ((1, 0, 0, 1), (0, 1, 0, 1)):
            staging = Buffer(16, HEAP_UPLOAD)
            staging.upload(struct.pack("4f", *c))
            b = Buffer(16, stride=16)
            staging.copy_to(b)
            colors.append(b)
        target = Texture2D(8, 8, R8G8B8A8_UNORM)
        try:
            vs = hlsl.compile(BINDLESS, "vs", "vs_6_6")
            ps = hlsl.compile(BINDLESS, "ps", "ps_6_6")
        except (ValueError, NotImplementedError) as e:
            # older DXC builds cannot compile ResourceDescriptorHeap to SPIR-V
            self.skipTest(str(e))
        try:
            rasterizer = Rasterizer(
                vs,
                ps,
                rtv=[target],
                srv=[colors[0]],
                push_size=4,
                bindless=True,
                max_bindless=4,
            )
        except NotImplementedError as e:
            self.skipTest(str(e))
        rasterizer.bind_srv(2, colors[1])
        readback = Buffer(target.size, HEAP_READBACK)
        for index, expected in ((0, b"\xff\x00\x00\xff"), (2, b"\x00\xff\x00\xff")):
            rasterizer.draw(3, push=struct.pack("I", index))
            target.copy_to(readback)
            self.assertEqual(readback.readback2d(target.row_pitch, 8, 8, 4)[:4], expected)
