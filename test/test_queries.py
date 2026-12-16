import struct
import unittest

import compushady
from compushady import (
    CULL_NONE,
    HEAP_READBACK,
    QUERY_OCCLUSION,
    QUERY_PIPELINE_STATISTICS,
    Buffer,
    CommandList,
    PipelineStatistics,
    Rasterizer,
    Texture2D,
)
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM
from compushady.shaders import hlsl

# A triangle over the whole target at depth push.z.
SHADER = """
struct Push { float z; uint pad0; uint pad1; uint pad2; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(whole[id], push.z, 1);
}

float4 ps() : SV_Target0
{
    return 1;
}
"""

SIZE = 16
PIXELS = SIZE * SIZE
BLACK = (0.0, 0.0, 0.0, 1.0)


def push(z):
    return struct.pack("f3I", z, 0, 0, 0)


class QueriesTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        self.target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        self.depth = Texture2D(SIZE, SIZE, D32_FLOAT)

    def raster(self):
        return Rasterizer(
            vs=hlsl.compile(SHADER, "vs", "vs_6_0"),
            ps=hlsl.compile(SHADER, "ps", "ps_6_0"),
            rtv_formats=[R8G8B8A8_UNORM],
            dsv_format=D32_FLOAT,
            push_size=16,
            cull=CULL_NONE,
        )

    def need(self, kind):
        if not (self.device.has_occlusion_queries if kind == QUERY_OCCLUSION else self.device.has_pipeline_statistics):
            with self.assertRaises(NotImplementedError):
                self.device.create_queries(kind, 1)
            self.skipTest("no queries of kind {0} on this device".format(kind))

    def test_occlusion_counts_what_passes_the_depth_test(self):
        self.need(QUERY_OCCLUSION)
        queries = self.device.create_queries(QUERY_OCCLUSION, 3)
        self.assertEqual((queries.kind, queries.count, queries.result_size), (QUERY_OCCLUSION, 3, 8))
        queries.set_label("visibility")
        r = self.raster()
        readback = Buffer(64, HEAP_READBACK)
        cl = CommandList()
        cl.begin_render(color=[(self.target, BLACK)], depth=(self.depth, 1.0))
        cl.begin_query(queries, 0)
        cl.draw(r, 3, push=push(0.25))
        cl.end_query(queries, 0)
        # behind the first triangle
        cl.begin_query(queries, 1)
        cl.draw(r, 3, push=push(0.75))
        cl.end_query(queries, 1)
        cl.end_render()
        cl.resolve_queries(queries, range(0, 2), readback, 8)
        cl.submit().wait()
        visible, hidden = struct.unpack_from("<2Q", readback.readback(16, 8))
        self.assertGreater(visible, 0)
        self.assertLessEqual(visible, PIXELS)
        self.assertEqual(hidden, 0)
        # A later list resolves what a submitted one wrote.
        cl = CommandList()
        cl.resolve_queries(queries, (0, 1), readback)
        cl.submit().wait()
        self.assertEqual(struct.unpack("<Q", readback.readback(8))[0], visible)

    def test_pipeline_statistics(self):
        self.need(QUERY_PIPELINE_STATISTICS)
        queries = self.device.create_queries(QUERY_PIPELINE_STATISTICS, 2)
        self.assertEqual(queries.result_size, PipelineStatistics.SIZE)
        r = self.raster()
        readback = Buffer(2 * PipelineStatistics.SIZE, HEAP_READBACK)
        cl = CommandList()
        cl.begin_render(color=[(self.target, BLACK)], depth=(self.depth, 1.0))
        cl.begin_query(queries, 0)
        cl.draw(r, 3, push=push(0.5))
        cl.end_query(queries, 0)
        cl.begin_query(queries, 1)
        cl.end_query(queries, 1)
        cl.end_render()
        cl.resolve_queries(queries, range(2), readback)
        cl.submit().wait()
        data = readback.readback()
        drawn = PipelineStatistics.from_bytes(data)
        empty = PipelineStatistics.from_bytes(data, PipelineStatistics.SIZE)
        self.assertEqual((drawn.input_vertices, drawn.input_primitives), (3, 1), drawn)
        self.assertGreaterEqual(drawn.vertex_invocations, 3, drawn)
        self.assertGreaterEqual(drawn.pixel_invocations, PIXELS, drawn)
        self.assertEqual((drawn.hull_invocations, drawn.domain_invocations, drawn.compute_invocations), (0, 0, 0), drawn)
        self.assertEqual(empty, PipelineStatistics(*([0] * 11)))

    def test_mistakes(self):
        self.need(QUERY_OCCLUSION)
        with self.assertRaises(ValueError):
            self.device.create_queries(QUERY_OCCLUSION, 0)
        with self.assertRaises(ValueError):
            self.device.create_queries(7, 1)
        queries = self.device.create_queries(QUERY_OCCLUSION, 2)
        other = self.device.create_queries(QUERY_OCCLUSION, 1)
        readback = Buffer(64, HEAP_READBACK)
        cl = CommandList()
        with self.assertRaises(ValueError):
            cl.begin_query(queries, 0)  # outside a pass
        with self.assertRaises(ValueError):
            cl.resolve_queries(queries, range(1), readback)  # never written
        cl.begin_render(color=[(self.target, BLACK)], depth=(self.depth, 1.0))
        with self.assertRaises(ValueError):
            cl.begin_query(queries, 2)
        with self.assertRaises(ValueError):
            cl.end_query(queries, 0)  # not open
        cl.begin_query(queries, 0)
        with self.assertRaises(ValueError):
            cl.begin_query(other, 0)  # one of a kind at a time
        with self.assertRaises(ValueError):
            cl.end_render()  # a query is open
        cl.end_query(queries, 0)
        with self.assertRaises(ValueError):
            cl.begin_query(queries, 0)  # once in a pass
        cl.end_render()
        with self.assertRaises(ValueError):
            cl.resolve_queries(queries, range(0, 2), readback)  # query 1 unwritten
        with self.assertRaises(ValueError):
            cl.resolve_queries(queries, range(0, 2, 2), readback)
        with self.assertRaises(ValueError):
            cl.resolve_queries(queries, (-1, 1), readback)
        with self.assertRaises(TypeError):
            cl.resolve_queries(queries, 1, readback)
        with self.assertRaises(ValueError):
            cl.resolve_queries(queries, (0, 1), readback, 4)  # not a multiple of 8
        with self.assertRaises(ValueError):
            cl.resolve_queries(queries, (0, 1), readback, 1024)
        cl.resolve_queries(queries, (0, 1), readback)
        cl.submit().wait()
        self.assertEqual(struct.unpack("<Q", readback.readback(8))[0], 0, "nothing was drawn")

    def test_multiview_passes_take_a_query_a_view(self):
        self.need(QUERY_OCCLUSION)
        if self.device.max_views < 2:
            self.skipTest("no multiview on this device")
        queries = self.device.create_queries(QUERY_OCCLUSION, 1)
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, slices=2)
        cl = CommandList()
        cl.begin_render(color=[(target, BLACK)])
        # One a view: there is one, for two views.
        with self.assertRaises(ValueError):
            cl.begin_query(queries, 0)


if __name__ == "__main__":
    unittest.main()
