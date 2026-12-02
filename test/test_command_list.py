import struct
import unittest

import compushady.config
from compushady import Buffer, Compute, CommandList, HEAP_UPLOAD, HEAP_READBACK, Rasterizer, RayTracer, SHADER_TARGET_TYPE_LIB, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

compushady.config.set_debug(True)

DOUBLE = """
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2 + 1; }
"""

INCREMENT = """
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"""


def gpu_u32(values):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=4)
    staging.copy_to(buf)
    return buf


def read_u32(buf):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%dI" % (buf.size // 4), rb.readback()))


class CommandListTests(unittest.TestCase):
    def test_read_after_write(self):
        a = gpu_u32(list(range(64)))
        b = gpu_u32([0] * 64)
        c = gpu_u32([0] * 64)
        shader = hlsl.compile(DOUBLE)
        first = Compute(shader, srv=[a], uav=[b])
        second = Compute(shader, srv=[b], uav=[c])
        cl = CommandList()
        cl.dispatch(first, 1, 1, 1)
        cl.dispatch(second, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(c), [(i * 2 + 1) * 2 + 1 for i in range(64)])

    def test_uav_after_uav(self):
        buf = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[buf])
        cl = CommandList()
        for _ in range(10):
            cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(buf), [10] * 64)

    def test_snapshot(self):
        a = gpu_u32([0] * 64)
        b = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[a])
        cl = CommandList()
        cl.dispatch(inc, 1, 1, 1)
        inc.bind_uav(0, b)
        cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(a), [1] * 64)
        self.assertEqual(read_u32(b), [1] * 64)

    def test_copy_in_list(self):
        up = Buffer(256, HEAP_UPLOAD)
        up.upload(struct.pack("<64I", *range(64)))
        gpu = Buffer(256, stride=4)
        rb = Buffer(256, HEAP_READBACK)
        cl = CommandList()
        cl.copy(up, gpu)
        cl.copy(gpu, rb)
        cl.submit().wait()
        self.assertEqual(list(struct.unpack("<64I", rb.readback())), list(range(64)))

    def test_submit_twice_raises(self):
        cl = CommandList()
        cl.submit().wait()
        with self.assertRaises(ValueError):
            cl.submit()

DRAW = """
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-0.9, -0.6), float2(-0.5, 0.6), float2(-0.1, -0.6) };
    return float4(p[id % 3] + float2(id >= 3 ? 1.0 : 0.0, 0), 0, 1);
}
float4 ps() : SV_Target { return float4(1, 0, 0, 1); }
"""

RED = b"\xff\x00\x00\xff"
BLACK = b"\x00\x00\x00\xff"


class CommandListDrawTests(unittest.TestCase):
    def setUp(self):
        self.target = Texture2D(64, 32, R8G8B8A8_UNORM)
        try:
            self.rasterizer = Rasterizer(hlsl.compile(DRAW, "vs", "vs_6_0"), hlsl.compile(DRAW, "ps", "ps_6_0"), rtv=[self.target])
        except NotImplementedError as e:
            self.skipTest(str(e))

    def sides(self):
        rb = Buffer(self.target.size, HEAP_READBACK)
        self.target.copy_to(rb)
        pixels = rb.readback2d(self.target.row_pitch, 64, 32, 4)
        at = lambda x, y: pixels[(y * 64 + x) * 4 : (y * 64 + x) * 4 + 4]  # noqa: E731
        return at(16, 16), at(48, 16)

    def test_clear_and_draw(self):
        cl = CommandList()
        cl.clear(self.rasterizer, (0, 0, 1, 1))
        cl.submit().wait()
        self.assertEqual(self.sides(), (b"\x00\x00\xff\xff",) * 2)
        cl = CommandList()
        cl.clear(self.rasterizer, (0, 0, 0, 1))
        cl.draw(self.rasterizer, 3)
        cl.submit().wait()
        self.assertEqual(self.sides(), (RED, BLACK))
        cl = CommandList()
        cl.clear(self.rasterizer, (0, 0, 0, 1))
        cl.draw(self.rasterizer, num_vertices=3, start_vertex=3)
        cl.submit().wait()
        # SV_VertexID counts from start_vertex on Vulkan, Metal and wgpu (the shader moves the
        # triangle right), but from 0 on D3D12, where it excludes StartVertexLocation.
        if compushady.get_backend().name == "d3d12":
            self.assertEqual(self.sides(), (RED, BLACK))
        else:
            self.assertEqual(self.sides(), (BLACK, RED))

    def test_draw_indirect(self):
        args = gpu_u32([3, 1, 0, 0, 6, 1, 0, 0])
        cl = CommandList()
        cl.clear(self.rasterizer, (0, 0, 0, 1))
        cl.draw_indirect(self.rasterizer, args, 16)
        cl.submit().wait()
        self.assertEqual(self.sides(), (RED, RED))

    def test_draw_indirect_count(self):
        args = gpu_u32([3, 1, 0, 0, 6, 1, 0, 0])
        cl = CommandList()
        cl.clear(self.rasterizer, (0, 0, 0, 1))
        try:
            cl.draw_indirect(self.rasterizer, args, draw_count=2, count_buffer=gpu_u32([1]))
            cl.submit().wait()
        except NotImplementedError as e:
            self.skipTest(str(e))
        self.assertEqual(self.sides(), (RED, BLACK))


class CommandListBarrierTests(unittest.TestCase):
    def test_barrier(self):
        buf = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[buf])
        cl = CommandList()
        cl.dispatch(inc, 1, 1, 1)
        cl.barrier(buf)
        cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(buf), [2] * 64)


COVER_LIBRARY = """
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"""


def args_writer(index, x, y, z):
    # Slow on purpose, as tests/command_list.rs's args_writer (plan Q13): a dependent chain of
    # 1 << 18 multiply-adds, and stored values that depend on it.
    return (
        "RWStructuredBuffer<uint> args : register(u0);\n"
        "[numthreads(1, 1, 1)]\n"
        "void main()\n"
        "{\n"
        "uint v = args[%d];\n"
        "for (uint i = 0; i < (1u << 18); i++)\n"
        "v = v * 1664525u + 1013904223u;\n"
        "uint k = v == 0x9e3779b9u ? 0x80000000u : 0u;\n"
        "args[%d] = %du ^ k; args[%d] = %du ^ k; args[%d] = %du ^ k;\n"
        "}\n" % (index, index, x, index + 1, y, index + 2, z)
    )


class CommandListRaysIndirectTests(unittest.TestCase):
    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing pipelines need the d3d12, vulkan or metal backend")

    def test_args_written_by_a_dispatch(self):
        args = gpu_u32([0] * 8)
        writer = Compute(hlsl.compile(args_writer(4, 13, 7, 2)), uav=[args])
        cover = gpu_u32([0xFFFFFFFF] * 256)
        dims = gpu_u32([0xFFFFFFFF] * 4)
        try:
            raytracer = RayTracer(hlsl.compile(COVER_LIBRARY, target_type=SHADER_TARGET_TYPE_LIB), uav=[cover, dims], raygen="raygen")
        except NotImplementedError as e:
            self.skipTest(str(e))
        cl = CommandList()
        cl.dispatch(writer, 1, 1, 1)
        cl.dispatch_rays_indirect(raytracer, args, 16)
        cl.submit().wait()
        self.assertEqual(read_u32(cover), [i + 1 if i < 182 else 0xFFFFFFFF for i in range(256)])
        self.assertEqual(read_u32(dims), [13, 7, 2, 0xFFFFFFFF])


if __name__ == "__main__":
    unittest.main()
