import struct
import unittest

import compushady
from compushady import (
    CULL_BACK,
    CULL_NONE,
    HEAP_READBACK,
    QUERY_PIPELINE_STATISTICS,
    TOPOLOGY_LINE_LIST,
    Buffer,
    CommandList,
    PipelineStatistics,
    Rasterizer,
    Texture2D,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

# A quad patch over the whole target, cut push.factor times along every edge and inside; the
# domain shader places each vertex and the pixel shader paints push.color.
SHADER = """
struct Push { float4 color; float factor; float z; uint pad0; uint pad1; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

struct Point { float4 position : POSITION; };

Point vs(uint id : SV_VertexID)
{
    float2 corners[4] = { float2(-1, -1), float2(-1, 1), float2(1, -1), float2(1, 1) };
    Point p;
    p.position = float4(corners[id], push.z, 1);
    return p;
}

struct Factors { float edges[4] : SV_TessFactor; float inside[2] : SV_InsideTessFactor; };

Factors constants()
{
    Factors f;
    f.edges[0] = f.edges[1] = f.edges[2] = f.edges[3] = push.factor;
    f.inside[0] = f.inside[1] = push.factor;
    return f;
}

[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("constants")]
Point hs(InputPatch<Point, 4> patch, uint id : SV_OutputControlPointID)
{
    return patch[id];
}

[domain("quad")]
float4 ds(Factors f, float2 uv : SV_DomainLocation, const OutputPatch<Point, 4> patch) : SV_Position
{
    float4 a = lerp(patch[0].position, patch[1].position, uv.x);
    float4 b = lerp(patch[2].position, patch[3].position, uv.x);
    return lerp(a, b, uv.y);
}

float4 ps() : SV_Target0
{
    return push.color;
}
"""

SIZE = 16
BLACK = (0.0, 0.0, 0.0, 1.0)


def push(color, factor):
    return struct.pack("6f2I", *(tuple(color) + (factor, 0.5, 0, 0)))


def pixels(texture):
    readback = Buffer(texture.size, HEAP_READBACK)
    texture.copy_to(readback)
    data = readback.readback2d(texture.row_pitch, texture.width, texture.height, 4)
    return [tuple(data[i : i + 4]) for i in range(0, len(data), 4)]


class TessellationTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        self.stages = dict(
            vs=hlsl.compile(SHADER, "vs", "vs_6_0"),
            hs=hlsl.compile(SHADER, "hs", "hs_6_0"),
            ds=hlsl.compile(SHADER, "ds", "ds_6_0"),
            ps=hlsl.compile(SHADER, "ps", "ps_6_0"),
        )

    def raster(self, control_points=4, **kwargs):
        kwargs.setdefault("cull", CULL_NONE)
        stages = dict(self.stages)
        stages.update(kwargs)
        return Rasterizer(rtv_formats=[R8G8B8A8_UNORM], push_size=32, control_points=control_points, **stages)

    def need(self):
        if not self.device.has_tessellation:
            with self.assertRaises(NotImplementedError):
                self.raster()
            self.skipTest("no tessellation on this device")

    def test_a_quad_patch_is_cut_by_its_factors(self):
        self.need()
        r = self.raster()
        self.assertTrue(r.is_tessellation)
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        statistics = self.device.create_queries(QUERY_PIPELINE_STATISTICS, 2) if self.device.has_pipeline_statistics else None
        readback = Buffer(2 * PipelineStatistics.SIZE, HEAP_READBACK)
        cl = CommandList()
        cl.begin_render(color=[(target, BLACK)])
        for query, factor, color in ((0, 1.0, (1.0, 0.0, 0.0, 1.0)), (1, 4.0, (0.0, 1.0, 0.0, 1.0))):
            if statistics is not None:
                cl.begin_query(statistics, query)
            cl.draw(r, 4, push=push(color, factor))
            if statistics is not None:
                cl.end_query(statistics, query)
        cl.end_render()
        if statistics is not None:
            cl.resolve_queries(statistics, range(2), readback)
        cl.submit().wait()
        self.assertEqual(set(pixels(target)), {(0, 255, 0, 255)}, "the second patch covers the first")
        if statistics is not None:
            data = readback.readback()
            coarse = PipelineStatistics.from_bytes(data)
            fine = PipelineStatistics.from_bytes(data, PipelineStatistics.SIZE)
            self.assertEqual((coarse.input_vertices, coarse.hull_invocations), (4, 1), coarse)
            # 2 * factor^2 triangles
            self.assertEqual((coarse.clip_invocations, fine.clip_invocations), (2, 32), (coarse, fine))
            self.assertGreaterEqual(fine.domain_invocations, 25, fine)

    def test_winding_is_the_hull_shaders(self):
        self.need()
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        drawn = []
        for ccw in (False, True):
            cl = CommandList()
            cl.begin_render(color=[(target, BLACK)])
            cl.draw(self.raster(cull=CULL_BACK, ccw=ccw), 4, push=push((1.0, 1.0, 1.0, 1.0), 2.0))
            cl.end_render()
            cl.submit().wait()
            seen = set(pixels(target))
            self.assertEqual(len(seen), 1)
            drawn.append(seen == {(255, 255, 255, 255)})
        self.assertEqual(drawn, [True, False], "the patch's triangles are clockwise")

    def test_refusals(self):
        with self.assertRaises(ValueError):
            self.raster(ds=b"")  # a hull shader alone
        with self.assertRaises(ValueError):
            self.raster(hs=b"")
        self.need()
        with self.assertRaises(ValueError):
            self.raster(control_points=0)
        with self.assertRaises(ValueError):
            self.raster(control_points=33)
        with self.assertRaises(ValueError):
            self.raster(topology=TOPOLOGY_LINE_LIST)
        if self.device.max_views >= 2:
            with self.assertRaises(NotImplementedError):
                self.raster(views=2)


if __name__ == "__main__":
    unittest.main()
