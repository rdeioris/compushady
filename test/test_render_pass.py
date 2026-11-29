import struct
import unittest

import compushady
from compushady import (
    HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, Rasterizer, Texture2D,
    BlendComponent, BlendState, DepthState, DepthBias,
    BLEND_ONE, BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA, BLEND_CONSTANT, BLEND_ZERO, BLEND_OP_ADD, BLEND_OP_MAX,
    BLEND_OP_SUBTRACT, BLEND_OP_REVERSE_SUBTRACT, BLEND_OP_MIN,
    COLOR_WRITE_R, COMPARE_LESS, COMPARE_EQUAL, COMPARE_GREATER_EQUAL, CULL_NONE, CULL_FRONT, CULL_BACK,
    TOPOLOGY_LINE_LIST, TOPOLOGY_TRIANGLE_STRIP, TOPOLOGY_POINT_LIST, LOAD, DONT_CARE, INDEX_U16, INDEX_U32,
)
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM, R32_FLOAT
from compushady.shaders import hlsl

# Vertices from t0 by SV_VertexID; each instance moves right by push.dx, each draw right by
# push.shift and forward by push.dz. vs_point also writes a point size of 1 (Vulkan and Metal
# need it).
SHADER = """
struct Push { float4 color; float4 color1; float dx; float dz; float shift; float pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<float4> verts : register(t0);

float4 vs(uint id : SV_VertexID, uint inst : SV_InstanceID) : SV_Position
{
    float4 v = verts[id];
    return float4(v.x + inst * push.dx + push.shift, v.y, v.z + push.dz, 1);
}

struct PointOut { float4 pos : SV_Position; [[vk::builtin("PointSize")]] float size : PSIZE; };
PointOut vs_point(uint id : SV_VertexID)
{
    PointOut o;
    o.pos = float4(verts[id].xyz, 1);
    o.size = 1;
    return o;
}

float4 ps() : SV_Target0
{
    return push.color;
}
"""

# Every pixel shader invocation increments u0[0].
COUNTER = """
RWStructuredBuffer<uint> counter : register(u0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target0
{
    InterlockedAdd(counter[0], 1);
    return 1;
}
"""

# Left triangle, clockwise: covers pixel (2, 8) of a 16x16 target, not (13, 8).
L = [(-1, -1, 0, 1), (-1, 1, 0, 1), (-0.1, 0, 0, 1)]
L_CCW = list(reversed(L))
# Right triangle (the mirror of L): covers pixel (13, 8).
R = [(0.1, 0, 0, 1), (1, 1, 0, 1), (1, -1, 0, 1)]
FULL = [(-1, -1, 0, 1), (-1, 3, 0, 1), (3, -1, 0, 1)]
# Moves the left triangle onto the right half: a shift, or a dx per instance.
RIGHT = 1.1
RED, GREEN, BLUE, BLACK = (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (0, 0, 0, 0)
ON_RED, OFF = (255, 0, 0, 255), (0, 0, 0, 0)


def push(color, color1=BLACK, dx=0.0, dz=0.0, shift=0.0):
    return struct.pack("12f", *color, *color1, dx, dz, shift, 0)


def gpu(data, stride):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def verts(v):
    return gpu(b"".join(struct.pack("4f", *p) for p in v), 16)


def u32s(values):
    return gpu(struct.pack(f"{len(values)}I", *values), 4)


def u16s(values):
    return gpu(struct.pack(f"{len(values)}H", *values), 2)


def target(format=R8G8B8A8_UNORM):
    return Texture2D(16, 16, format)


def pixel(target, x, y):
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    data = readback.readback2d(target.row_pitch, target.width, target.height, 4)
    offset = (y * target.width + x) * 4
    return tuple(data[offset : offset + 4])


def close(a, b):
    return all(abs(x - y) <= 1 for x, y in zip(a, b))


def backend():
    return compushady.get_backend().name


class RenderPassTests(unittest.TestCase):
    def raster(self, v, vs="vs", **kwargs):
        kwargs.setdefault("rtv_formats", [R8G8B8A8_UNORM])
        try:
            return Rasterizer(hlsl.compile(SHADER, vs, "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), srv=[v], push_size=48, **kwargs)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def setUp(self):
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_several_draws_in_one_pass(self):
        r = self.raster(verts(L))
        t = target()
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        cl.draw(r, 3, push=push(RED))
        cl.draw(r, 3, num_instances=2, push=push(BLUE, dx=RIGHT))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (0, 0, 255, 255))
        self.assertEqual(pixel(t, 13, 8), (0, 0, 255, 255))
        self.assertEqual(pixel(t, 8, 1), OFF)

    def test_load_and_clear(self):
        r = self.raster(verts(L))
        t = target()
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        cl.draw(r, 3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(t, LOAD)])
        cl.draw(r, 3, push=push(GREEN, shift=RIGHT))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), ON_RED, "Load kept the first pass")
        self.assertEqual(pixel(t, 13, 8), (0, 255, 0, 255), "second pass drew")
        # An empty pass that only clears.
        cl = CommandList()
        cl.begin_render(color=[(t, BLUE)])
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (0, 0, 255, 255), "Clear replaced the contents")
        # store=False then a readback is undefined: only check it runs.
        cl = CommandList()
        cl.begin_render(color=[(t, DONT_CARE, False)])
        cl.draw(r, 3, push=push(RED))
        cl.end_render()
        cl.submit().wait()

    def test_same_pipeline_two_targets(self):
        r = self.raster(verts(L))
        a, b = target(), target()
        cl = CommandList()
        cl.begin_render(color=[(a, BLACK)])
        cl.draw(r, 3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(b, BLACK)])
        cl.draw(r, 3, push=push(GREEN))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(a, 2, 8), ON_RED)
        self.assertEqual(pixel(b, 2, 8), (0, 255, 0, 255))

    def test_blending(self):
        v = verts(FULL)
        one_one = lambda op: BlendState(BlendComponent(BLEND_ONE, BLEND_ONE, op), BlendComponent(BLEND_ONE, BLEND_ONE, op))
        src, dst = (0.4, 0.2, 0.2, 0.0), (0.2, 0.4, 0.6, 1.0)
        cases = [
            (one_one(BLEND_OP_ADD), src, dst, None, (153, 153, 204, 255)),
            (one_one(BLEND_OP_SUBTRACT), src, dst, None, (51, 0, 0, 0)),
            (one_one(BLEND_OP_REVERSE_SUBTRACT), src, dst, None, (0, 51, 102, 255)),
            (one_one(BLEND_OP_MIN), src, dst, None, (51, 51, 51, 0)),
            (one_one(BLEND_OP_MAX), src, dst, None, (102, 102, 153, 255)),
            (BlendState(BlendComponent(BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA)), (1, 0, 0, 0.25), BLUE, None, (64, 0, 191, 64)),
            (BlendState(BlendComponent(BLEND_CONSTANT, BLEND_ZERO)), (1, 1, 1, 1), BLACK, (0.2, 0.4, 0.6, 1.0), (51, 102, 153, 255)),
            (BlendState(write_mask=COLOR_WRITE_R), (1, 1, 1, 1), BLACK, None, (255, 0, 0, 0)),
        ]
        for blend, src, dst, constant, expected in cases:
            r = self.raster(v, blend=[blend])
            t = target()
            cl = CommandList()
            cl.begin_render(color=[(t, dst)])
            if constant:
                cl.set_blend_constant(constant)
            cl.draw(r, 3, push=push(src))
            cl.end_render()
            cl.submit().wait()
            got = pixel(t, 8, 8)
            self.assertTrue(close(got, expected), f"{got} != {expected}")

    def depth_pass(self, clear, draws):
        """Draw ``(rasterizer, push)`` pairs into a target cleared to black and a depth target
        cleared to ``clear``; the target."""
        t, d = target(), target(D32_FLOAT)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)], depth=(d, clear))
        for r, p in draws:
            cl.draw(r, 3, push=p)
        cl.end_render()
        cl.submit().wait()
        return t

    def test_depth(self):
        v = verts(L)
        make = lambda state: self.raster(v, dsv_format=D32_FLOAT, depth=state)
        # Reverse-Z: cleared to 0, the nearer (bigger) draw wins.
        greater = make(DepthState(COMPARE_GREATER_EQUAL))
        t = self.depth_pass(
            0.0,
            [
                (greater, push(RED, dz=0.3)),
                (greater, push(GREEN, dz=0.2)),
                (greater, push(BLUE, dz=0.7, shift=RIGHT)),
                (greater, push(GREEN, dz=0.5, shift=RIGHT)),
            ],
        )
        self.assertEqual(pixel(t, 2, 8), ON_RED, "reverse-Z rejected the farther draw")
        self.assertEqual(pixel(t, 13, 8), (0, 0, 255, 255), "reverse-Z kept the nearer draw")
        # Equal after a depth pre-pass.
        less = make(None)
        equal = make(DepthState(COMPARE_EQUAL, write=False))
        t = self.depth_pass(
            1.0,
            [
                (less, push(BLACK, dz=0.5)),
                (equal, push(RED, dz=0.5)),
                (equal, push(BLUE, dz=0.4)),
                (equal, push(GREEN, dz=0.5, shift=RIGHT)),
            ],
        )
        self.assertEqual(pixel(t, 2, 8), ON_RED, "Equal shaded the matching pixels only")
        self.assertEqual(pixel(t, 13, 8), OFF, "Equal against the cleared depth")
        # write=False leaves depth untouched.
        no_write = make(DepthState(COMPARE_LESS, write=False))
        t = self.depth_pass(1.0, [(no_write, push(RED, dz=0.3)), (less, push(GREEN, dz=0.5))])
        self.assertEqual(pixel(t, 2, 8), (0, 255, 0, 255), "write=False")
        # Depth bias moves a coplanar triangle in front; without it, Less rejects the coplanar draw.
        biased = make(DepthState(bias=DepthBias(constant=-1000)))
        t, d = target(), target(D32_FLOAT)
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)], depth=(d, 1.0))
        cl.draw(less, 3, num_instances=2, push=push(RED, dx=RIGHT, dz=0.5))
        cl.draw(biased, 3, push=push(GREEN, dz=0.5))
        cl.draw(less, 3, push=push(GREEN, dz=0.5, shift=RIGHT))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 2, 8), (0, 255, 0, 255), "depth bias")
        self.assertEqual(pixel(t, 13, 8), ON_RED, "no bias, coplanar, Less rejects")

    def test_cull(self):
        cw, ccw = verts(L), verts(L_CCW)
        for mode, cw_drawn, ccw_drawn in [(CULL_NONE, True, True), (CULL_BACK, True, False), (CULL_FRONT, False, True)]:
            a = self.raster(cw, cull=mode)
            b = self.raster(ccw, cull=mode)
            t = target()
            cl = CommandList()
            cl.begin_render(color=[(t, BLACK)])
            cl.draw(a, 3, push=push(RED))
            cl.draw(b, 3, push=push(RED, shift=RIGHT))
            cl.end_render()
            cl.submit().wait()
            on = lambda drawn: ON_RED if drawn else OFF
            self.assertEqual(pixel(t, 2, 8), on(cw_drawn), f"cull {mode}, clockwise")
            self.assertEqual(pixel(t, 13, 8), on(ccw_drawn), f"cull {mode}, counter-clockwise")

    def test_topology(self):
        row = 1 - 8.5 / 8
        lines = self.raster(verts([(-1, row, 0, 1), (1, row, 0, 1)]), topology=TOPOLOGY_LINE_LIST, cull=CULL_NONE)
        quad = verts([(0, -1, 0, 1), (0, 1, 0, 1), (1, -1, 0, 1), (1, 1, 0, 1)])
        strip = self.raster(quad, topology=TOPOLOGY_TRIANGLE_STRIP, cull=CULL_NONE)
        px = lambda x, y: ((x + 0.5) / 8 - 1, 1 - (y + 0.5) / 8, 0, 1)
        pts = verts([px(3, 3), px(12, 12)])
        try:
            points = self.raster(pts, vs="vs_point", topology=TOPOLOGY_POINT_LIST)
        except Exception as e:
            # wgpu over D3D12 refuses PointSize at pipeline creation (a backend error, which
            # Python raises as a plain Exception); WebGPU points are always one pixel.
            if backend() != "wgpu" or type(e) is not Exception:
                raise
            points = self.raster(pts, topology=TOPOLOGY_POINT_LIST)
        a, b, c, d = target(), target(), target(), target()
        cl = CommandList()
        for t, r, n in [(a, lines, 2), (b, strip, 4), (c, points, 2)]:
            cl.begin_render(color=[(t, BLACK)])
            cl.draw(r, n, push=push(RED))
            cl.end_render()
        # An indexed strip with u16 indices (wgpu bakes the index format into strip pipelines).
        cl.begin_render(color=[(d, BLACK)])
        cl.set_index_buffer(u16s([0, 1, 2, 3]), format=INDEX_U16)
        cl.draw_indexed(strip, 4, push=push(RED))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(a, 5, 8), ON_RED, "line")
        self.assertEqual(pixel(a, 5, 4), OFF, "off the line")
        for t, what in [(b, "strip"), (d, "indexed strip")]:
            self.assertEqual(pixel(t, 12, 2), ON_RED, f"{what}, second triangle")
            self.assertEqual(pixel(t, 12, 14), ON_RED, f"{what}, first triangle")
            self.assertEqual(pixel(t, 3, 8), OFF, f"{what}, left half empty")
        self.assertEqual(pixel(c, 3, 3), ON_RED, "first point")
        self.assertEqual(pixel(c, 12, 12), ON_RED, "second point")
        self.assertEqual(pixel(c, 4, 3), OFF, "one pixel per point")

    def test_viewport_and_scissor(self):
        r = self.raster(verts(FULL))
        a, b = target(), target()
        cl = CommandList()
        cl.begin_render(color=[(a, BLACK)])
        cl.set_viewport(8, 0, 8, 8)
        cl.draw(r, 3, push=push(RED))
        cl.end_render()
        cl.begin_render(color=[(b, BLACK)])
        cl.set_scissor(0, 8, 8, 8)
        cl.draw(r, 3, push=push(GREEN))
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(a, 12, 4), ON_RED)
        self.assertEqual(pixel(a, 4, 4), OFF)
        self.assertEqual(pixel(b, 4, 12), (0, 255, 0, 255))
        self.assertEqual(pixel(b, 12, 12), OFF)

    def test_indexed(self):
        r = self.raster(verts(L + R))
        ib32 = u32s([0, 1, 2, 3, 4, 5])
        ib16 = u16s([3, 4, 5, 0])
        args = u32s([0] * 5)
        fill = Compute(hlsl.compile("RWStructuredBuffer<uint> a : register(u0); [numthreads(1,1,1)] void main() { a[0] = 3; a[1] = 1; a[2] = 3; a[3] = 0; a[4] = 0; }"), uav=[args])
        targets = [target() for _ in range(6)]
        cl = CommandList()
        cl.dispatch(fill, 1, 1, 1)
        # u32, start_index.
        cl.begin_render(color=[(targets[0], BLACK)])
        cl.set_index_buffer(ib32)
        cl.draw_indexed(r, 3, start_index=3, push=push(RED))
        cl.end_render()
        # u16.
        cl.begin_render(color=[(targets[1], BLACK)])
        cl.set_index_buffer(ib16, format=INDEX_U16)
        cl.draw_indexed(r, 3, push=push(RED))
        cl.end_render()
        # base_vertex.
        cl.begin_render(color=[(targets[2], BLACK)])
        cl.set_index_buffer(ib32, format=INDEX_U32)
        cl.draw_indexed(r, 3, base_vertex=3, push=push(RED))
        cl.end_render()
        # Instancing.
        cl.begin_render(color=[(targets[3], BLACK)])
        cl.set_index_buffer(ib32)
        cl.draw_indexed(r, 3, num_instances=2, push=push(RED, dx=RIGHT))
        cl.end_render()
        # Indirect, with arguments written by the dispatch above.
        cl.begin_render(color=[(targets[4], BLACK)])
        cl.set_index_buffer(ib32)
        cl.draw_indexed_indirect(r, args, push=push(RED))
        cl.end_render()
        # Index buffer offset (bytes).
        cl.begin_render(color=[(targets[5], BLACK)])
        cl.set_index_buffer(ib32, offset=12)
        cl.draw_indexed(r, 3, push=push(RED))
        cl.end_render()
        cl.submit().wait()
        lr = lambda t: (pixel(t, 2, 8), pixel(t, 13, 8))
        self.assertEqual(lr(targets[0]), (OFF, ON_RED), "u32 indices, start_index")
        self.assertEqual(lr(targets[1]), (OFF, ON_RED), "u16 indices")
        # D3D12's SV_VertexID does not include the base vertex.
        self.assertEqual(lr(targets[2]), (ON_RED, OFF) if backend() == "d3d12" else (OFF, ON_RED), "base_vertex")
        self.assertEqual(lr(targets[3]), (ON_RED, ON_RED), "instancing")
        self.assertEqual(lr(targets[4]), (OFF, ON_RED), "draw_indexed_indirect")
        self.assertEqual(lr(targets[5]), (OFF, ON_RED), "index buffer offset")

    def test_one_shot_draw_indexed(self):
        v = verts(L + R)
        t = target()
        vs, ps = hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0")
        try:
            r = Rasterizer(vs, ps, rtv=[t], srv=[v], push_size=48)
        except NotImplementedError as e:
            self.skipTest(str(e))
        r.clear(BLACK)
        r.draw_indexed(u32s([0, 1, 2, 3, 4, 5]), 3, start_index=3, push=push(RED))
        self.assertEqual(pixel(t, 13, 8), ON_RED)
        self.assertEqual(pixel(t, 2, 8), OFF, "loaded, not cleared")
        r.draw_indexed(u16s([5, 0, 1, 2]), 3, push=push(GREEN), offset=2, format=INDEX_U16)
        self.assertEqual(pixel(t, 2, 8), (0, 255, 0, 255), "u16 indices from a byte offset")
        self.assertEqual(pixel(t, 13, 8), ON_RED, "earlier draw kept")
        # A formats-only pipeline has nothing to draw into outside a pass.
        f = Rasterizer(vs, ps, rtv_formats=[R8G8B8A8_UNORM], srv=[v], push_size=48)
        with self.assertRaises(ValueError):
            f.draw_indexed(u32s([0, 1, 2]), 3, push=push(RED))

    def test_errors(self):
        r = self.raster(verts(L))
        t = target()
        f = target(R32_FLOAT)
        # The pipeline's formats are not the pass's.
        cl = CommandList()
        cl.begin_render(color=[(f, LOAD)])
        with self.assertRaises(ValueError):
            cl.draw(r, 3, push=push(RED))
        # A formats-only pipeline cannot draw outside a pass.
        with self.assertRaises(ValueError):
            CommandList().draw(r, 3, push=push(RED))
        # Neither a dispatch nor an indexed draw without an index buffer inside a pass.
        buf = u32s([0])
        compute = Compute(hlsl.compile("RWStructuredBuffer<uint> b : register(u0); [numthreads(1,1,1)] void main() { b[0] = 1; }"), uav=[buf])
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        with self.assertRaises(ValueError):
            cl.dispatch(compute, 1, 1, 1)
        with self.assertRaises(ValueError):
            cl.draw_indexed(r, 3, push=push(RED))
        with self.assertRaises(ValueError):
            cl.submit()
        with self.assertRaises(ValueError):
            CommandList().set_scissor(0, 0, 1, 1)
        # A blend constant is exactly 4 floats (no padding, no truncation).
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        for bad in ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0, 1.0), ()):
            with self.assertRaises(ValueError):
                cl.set_blend_constant(bad)
        cl.set_blend_constant((1.0, 1.0, 1.0, 1.0))
        cl.end_render()
        with self.assertRaises(ValueError):
            CommandList().begin_render(color=[(t, "clear")])
        with self.assertRaises(ValueError):
            CommandList().begin_render(color=[(t, BLACK)], depth=(target(D32_FLOAT), BLACK))
        with self.assertRaises(ValueError):
            CommandList().begin_render(color=[(t, BLACK)], depth=(target(D32_FLOAT), True))
        with self.assertRaises(ValueError):
            Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv_formats=[R8G8B8A8_UNORM], blend=[BlendState(), BlendState()])
        # A UAV hazard between two draws of one pass.
        counter = u32s([0])
        c = Rasterizer(hlsl.compile(COUNTER, "vs", "vs_6_0"), hlsl.compile(COUNTER, "ps", "ps_6_0"), rtv_formats=[R8G8B8A8_UNORM], uav=[counter])
        cl = CommandList()
        cl.begin_render(color=[(t, BLACK)])
        cl.draw(c, 3)
        with self.assertRaises(ValueError):
            cl.draw(c, 3)
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixel(t, 8, 8), (255, 255, 255, 255), "the first draw still ran")


if __name__ == "__main__":
    unittest.main()
