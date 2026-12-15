import struct
import unittest

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Rasterizer, Texture2D, CULL_NONE
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

# A triangle over the whole target, in the tint of its view.
SHADER = """
cbuffer Eyes : register(b0) { float4 tint[2]; };
float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}
float4 ps(uint view : SV_ViewID) : SV_Target0
{
    return tint[view];
}

struct Vertex { float4 position : SV_Position; nointerpolation uint view : VIEW; };
Vertex vs_view(uint id : SV_VertexID, uint view : SV_ViewID)
{
    Vertex v;
    v.position = float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
    v.view = view;
    return v;
}
float4 ps_passed(Vertex v) : SV_Target0
{
    return tint[v.view];
}
"""


class MultiviewTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()

    def pixel(self, texture, slice):
        readback = Buffer(texture.size, HEAP_READBACK)
        texture.copy_to(readback, src_slice=slice)
        return tuple(readback.readback(4))

    def both_slices(self, vs, ps):
        eyes = Buffer(256, HEAP_UPLOAD)
        eyes.upload(struct.pack("8f", 1, 0, 0, 1, 0, 0, 1, 1))
        target = Texture2D(16, 16, R8G8B8A8_UNORM, slices=2)
        vs = hlsl.compile(SHADER, vs, "vs_6_1")
        ps = hlsl.compile(SHADER, ps, "ps_6_1")
        rasterizer = Rasterizer(vs, ps, rtv_formats=[R8G8B8A8_UNORM], cbv=[eyes], cull=CULL_NONE, views=2)
        cl = CommandList()
        cl.begin_render(color=[(target, (0, 0, 0, 1))])
        cl.draw(rasterizer, 3)
        cl.end_render()
        cl.submit()
        self.assertEqual(self.pixel(target, 0), (255, 0, 0, 255))
        self.assertEqual(self.pixel(target, 1), (0, 0, 255, 255))

    def test_one_draw_fills_both_slices(self):
        if self.device.max_views < 2:
            self.skipTest("no multiview on this device")
        try:
            self.both_slices("vs", "ps")
        except NotImplementedError as e:
            # wgpu over Vulkan: a fragment shader cannot read the view index itself
            if compushady.get_backend().name != "wgpu":
                raise
            self.skipTest(str(e))

    def test_the_vertex_shader_passes_the_view_on(self):
        if self.device.max_views < 2:
            self.skipTest("no multiview on this device")
        self.both_slices("vs_view", "ps_passed")

    def test_views_must_match_the_pass(self):
        if self.device.max_views < 2:
            self.skipTest("no multiview on this device")
        target = Texture2D(16, 16, R8G8B8A8_UNORM, slices=2)
        vs = hlsl.compile(SHADER, "vs_view", "vs_6_1")
        ps = hlsl.compile(SHADER, "ps_passed", "ps_6_1")
        eyes = Buffer(256, HEAP_UPLOAD)
        single = Rasterizer(vs, ps, rtv_formats=[R8G8B8A8_UNORM], cbv=[eyes], cull=CULL_NONE)
        cl = CommandList()
        cl.begin_render(color=[(target, (0, 0, 0, 1))])
        with self.assertRaises(ValueError):
            cl.draw(single, 3)

    def test_array_targets_need_multiview(self):
        if self.device.max_views >= 2:
            self.skipTest("the device has multiview")
        target = Texture2D(16, 16, R8G8B8A8_UNORM, slices=2)
        cl = CommandList()
        with self.assertRaises(NotImplementedError):
            cl.begin_render(color=[(target, (0, 0, 0, 1))])
