import struct
import unittest

from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute, Rasterizer, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

# vertices 0..3: left triangle, 3..6: right triangle (draws start at vertex 0: the vertex count
# picks what is drawn)
SHADER = """
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-0.9, -0.6), float2(-0.5, 0.6), float2(-0.1, -0.6) };
    return float4(p[id % 3] + float2(id >= 3 ? 1.0 : 0.0, 0), 0, 1);
}
float4 ps() : SV_Target { return float4(1, 0, 0, 1); }
"""

WRITER = """
RWStructuredBuffer<uint> args : register(u0);
[numthreads(1, 1, 1)]
void main() { args[0] = 6; args[1] = 1; args[2] = 0; args[3] = 0; }
"""

RED = b"\xff\x00\x00\xff"
BLACK = b"\x00\x00\x00\xff"


def gpu_u32(values):
    data = struct.pack("{0}I".format(len(values)), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=4)
    staging.copy_to(buffer)
    return buffer


class IndirectDrawTests(unittest.TestCase):
    def setUp(self):
        self.target = Texture2D(64, 32, R8G8B8A8_UNORM)
        try:
            self.rasterizer = Rasterizer(
                hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv=[self.target]
            )
        except NotImplementedError as e:
            self.skipTest(str(e))

    def sides(self):
        readback = Buffer(self.target.size, HEAP_READBACK)
        self.target.copy_to(readback)
        pixels = readback.readback2d(self.target.row_pitch, 64, 32, 4)
        at = lambda x, y: pixels[(y * 64 + x) * 4 : (y * 64 + x) * 4 + 4]  # noqa: E731
        return at(16, 16), at(48, 16)

    def test_single_and_offset(self):
        args = gpu_u32([3, 1, 0, 0, 6, 1, 0, 0])
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indirect(args)
        self.assertEqual(self.sides(), (RED, BLACK))
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indirect(args, 16)
        self.assertEqual(self.sides(), (RED, RED))

    def test_multi_and_stride(self):
        args = gpu_u32([3, 1, 0, 0, 6, 1, 0, 0, 0, 1, 0, 0])
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indirect(args, draw_count=2, stride=32)
        self.assertEqual(self.sides(), (RED, BLACK))
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indirect(args, draw_count=3)
        self.assertEqual(self.sides(), (RED, RED))

    def test_gpu_written_and_submit(self):
        args = gpu_u32([0, 0, 0, 0])
        Compute(hlsl.compile(WRITER), uav=[args]).dispatch(1, 1, 1)
        self.rasterizer.clear((0, 0, 0, 1))
        fence = self.rasterizer.draw_indirect_submit(args)
        fence.wait()
        self.assertEqual(self.sides(), (RED, RED))

    def test_count_buffer(self):
        args = gpu_u32([3, 1, 0, 0, 6, 1, 0, 0])
        self.rasterizer.clear((0, 0, 0, 1))
        try:
            self.rasterizer.draw_indirect(args, draw_count=2, count_buffer=gpu_u32([1]))
        except NotImplementedError as e:
            self.skipTest(str(e))
        self.assertEqual(self.sides(), (RED, BLACK))

    def test_validation(self):
        args = gpu_u32([3, 1, 0, 0])
        with self.assertRaises(ValueError):
            self.rasterizer.draw_indirect(args, 4)
        with self.assertRaises(ValueError):
            self.rasterizer.draw_indirect(args, draw_count=2)
        with self.assertRaises(ValueError):
            self.rasterizer.draw_indirect(args, stride=8)
