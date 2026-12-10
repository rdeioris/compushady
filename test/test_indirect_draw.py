import struct
import unittest

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, Rasterizer, Texture2D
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


INCREMENT = """
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"""


def writer(target, first, values):
    """A compute shader storing ``values`` from word ``first`` of ``target``."""
    body = "".join("args[{0}] = {1}; ".format(first + i, v) for i, v in enumerate(values))
    source = "RWStructuredBuffer<uint> args : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { " + body + "}\n"
    return Compute(hlsl.compile(source), uav=[target])


def read_u32(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<{0}I".format(buffer.size // 4), readback.readback()))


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


class GpuWrittenTests(unittest.TestCase):
    """Arguments and counts produced by compute shaders."""

    setUp = IndirectDrawTests.setUp
    sides = IndirectDrawTests.sides

    def test_dispatch_group_count(self):
        args = gpu_u32([0] * 8)
        buf = gpu_u32([0] * 256)
        increment = Compute(hlsl.compile(INCREMENT), uav=[buf])
        # (2, 1, 1) groups at word 1: threads 0..128
        writer(args, 1, [2, 1, 1]).dispatch(1, 1, 1)
        increment.dispatch_indirect(args, 4)
        self.assertEqual(read_u32(buf), [1 if i < 128 else 0 for i in range(256)])
        # (3, 1, 1) groups at word 4, written and used by one list: threads 0..192 again
        w = writer(args, 4, [3, 1, 1])
        cl = CommandList()
        cl.dispatch(w, 1, 1, 1)
        cl.dispatch_indirect(increment, args, 16)
        cl.submit().wait()
        self.assertEqual(read_u32(buf), [(1 if i < 128 else 0) + (1 if i < 192 else 0) for i in range(256)])

    def test_indexed(self):
        indices = gpu_u32([0, 1, 2, 3, 4, 5])
        args = gpu_u32([0] * 10)
        writer(args, 0, [3, 1, 0, 0, 0, 3, 1, 3, 0, 0]).dispatch(1, 1, 1)
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indexed_indirect(indices, args)
        self.assertEqual(self.sides(), (RED, BLACK))
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indexed_indirect_submit(indices, args, 20).wait()
        self.assertEqual(self.sides(), (BLACK, RED))
        self.rasterizer.clear((0, 0, 0, 1))
        self.rasterizer.draw_indexed_indirect(indices, args, draw_count=2)
        self.assertEqual(self.sides(), (RED, RED))
        with self.assertRaises(ValueError):
            self.rasterizer.draw_indexed_indirect(indices, args, draw_count=2, stride=16)
        with self.assertRaises(ValueError):
            self.rasterizer.draw_indexed_indirect(indices, args, draw_count=3)

    def test_multi_draw_count(self):
        indices = gpu_u32([0, 1, 2, 3, 4, 5])
        draws = gpu_u32([0] * 8)
        writer(draws, 0, [3, 1, 0, 0, 6, 1, 0, 0]).dispatch(1, 1, 1)
        indexed = gpu_u32([0] * 10)
        writer(indexed, 0, [3, 1, 0, 0, 0, 3, 1, 3, 0, 0]).dispatch(1, 1, 1)
        count = gpu_u32([7, 0])
        device = compushady.get_current_device()
        if compushady.get_backend().name == "d3d12":
            self.assertTrue(device.has_draw_indirect_count)
        if not device.has_draw_indirect_count:
            with self.assertRaises(NotImplementedError):
                self.rasterizer.draw_indirect(draws, draw_count=2, count_buffer=count, count_offset=4)
            with self.assertRaises(NotImplementedError):
                self.rasterizer.draw_indexed_indirect(indices, indexed, draw_count=2, count_buffer=count, count_offset=4)
            self.skipTest("no indirect draw count on this device")
        for n, want in ((0, (BLACK, BLACK)), (1, (RED, BLACK)), (2, (RED, RED)), (9, (RED, RED))):
            writer(count, 1, [n]).dispatch(1, 1, 1)
            self.rasterizer.clear((0, 0, 0, 1))
            self.rasterizer.draw_indirect(draws, draw_count=2, count_buffer=count, count_offset=4)
            self.assertEqual(self.sides(), want, "count {0}".format(n))
            self.rasterizer.clear((0, 0, 0, 1))
            self.rasterizer.draw_indexed_indirect(indices, indexed, draw_count=2, count_buffer=count, count_offset=4)
            self.assertEqual(self.sides(), want, "indexed, count {0}".format(n))
        # one list: the count is written, then read by the draws
        for n, want in ((1, (RED, BLACK)), (2, (RED, RED))):
            w = writer(count, 1, [n])
            cl = CommandList()
            cl.dispatch(w, 1, 1, 1)
            cl.clear(self.rasterizer, (0, 0, 0, 1))
            cl.draw_indirect(self.rasterizer, draws, draw_count=2, count_buffer=count, count_offset=4)
            cl.submit().wait()
            self.assertEqual(self.sides(), want, "list, count {0}".format(n))
