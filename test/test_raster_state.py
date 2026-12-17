import struct
import unittest

import compushady
from compushady import COMPARE_ALWAYS, CULL_NONE, HEAP_READBACK, Buffer, CommandList, DepthState, Rasterizer, Texture2D
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM
from compushady.shaders import hlsl

# A triangle over the whole target at depth push.z, in push.color.
SHADER = """
struct Push { float4 color; float z; uint pad0; uint pad1; uint pad2; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(whole[id], push.z, 1);
}

float4 ps() : SV_Target0
{
    return push.color;
}
"""

SIZE = 16
BLACK = (0.0, 0.0, 0.0, 1.0)
GREEN = (0.0, 1.0, 0.0, 1.0)


def push(color, z=0.5):
    return struct.pack("5f3I", *(tuple(color) + (z, 0, 0, 0)))


def pixels(texture):
    readback = Buffer(texture.size, HEAP_READBACK)
    texture.copy_to(readback)
    data = readback.readback2d(texture.row_pitch, texture.width, texture.height, 4)
    return [tuple(data[i : i + 4]) for i in range(0, len(data), 4)]


class RasterStateTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))

    def raster(self, **kwargs):
        kwargs.setdefault("rtv_formats", [R8G8B8A8_UNORM])
        return Rasterizer(vs=hlsl.compile(SHADER, "vs", "vs_6_0"), ps=hlsl.compile(SHADER, "ps", "ps_6_0"), push_size=32, cull=CULL_NONE, **kwargs)

    def test_alpha_becomes_coverage(self):
        if 4 not in compushady.get_sample_counts(R8G8B8A8_UNORM):
            self.skipTest("no 4x multisampling on this device")
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4)
        resolved = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)

        def red(alpha_to_coverage, alpha):
            cl = CommandList()
            cl.begin_render(color=[(target, BLACK)])
            cl.draw(self.raster(samples=4, alpha_to_coverage=alpha_to_coverage), 3, push=push((1.0, 0.0, 0.0, alpha)))
            cl.end_render()
            cl.resolve(target, resolved)
            cl.submit().wait()
            return sum(p[0] for p in pixels(resolved)) // (SIZE * SIZE)

        self.assertEqual(red(False, 0.5), 255, "without it every sample is covered")
        self.assertTrue(64 <= red(True, 0.5) <= 191, "half the samples")
        self.assertEqual(red(True, 1.0), 255)
        self.assertEqual(red(True, 0.0), 0)

    def test_depth_clamp_draws_what_clipping_drops(self):
        if not self.device.has_depth_clamp:
            with self.assertRaises(NotImplementedError):
                self.raster(depth_clamp=True)
            return
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        for depth_clamp, expected in ((False, (0, 0, 0, 255)), (True, (0, 255, 0, 255))):
            cl = CommandList()
            cl.begin_render(color=[(target, BLACK)])
            # beyond the far plane
            cl.draw(self.raster(depth_clamp=depth_clamp), 3, push=push(GREEN, 1.5))
            cl.end_render()
            cl.submit().wait()
            self.assertEqual(set(pixels(target)), {expected}, "depth_clamp={0}".format(depth_clamp))

    def test_conservative_draws_what_is_touched(self):
        thin = SHADER.replace("float2(-1, -1), float2(-1, 3), float2(3, -1)", "float2(-0.9, 0.01), float2(0.9, 0.01), float2(-0.9, 0.03)")
        vs, ps = hlsl.compile(thin, "vs", "vs_6_0"), hlsl.compile(thin, "ps", "ps_6_0")

        def raster(**kwargs):
            return Rasterizer(vs=vs, ps=ps, push_size=32, cull=CULL_NONE, rtv_formats=[R8G8B8A8_UNORM], **kwargs)

        if not self.device.has_conservative_rasterization:
            with self.assertRaises(NotImplementedError):
                raster(conservative=True)
            return
        with self.assertRaises(ValueError):
            raster(conservative=True, wireframe=True)
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        for conservative in (False, True):
            cl = CommandList()
            cl.begin_render(color=[(target, BLACK)])
            # A sliver just above the middle of the target, off every pixel's centre.
            cl.draw(raster(conservative=conservative), 3, push=push(GREEN))
            cl.end_render()
            cl.submit().wait()
            green = [p == (0, 255, 0, 255) for p in pixels(target)]
            if conservative:
                row = SIZE * (SIZE // 2 - 1)
                self.assertTrue(all(green[row + 1 : row + SIZE - 1]), "the row it is in")
            else:
                self.assertFalse(any(green))

    def test_depth_bounds_read_the_depth_target(self):
        if not self.device.has_depth_bounds:
            with self.assertRaises(NotImplementedError):
                self.raster(dsv_format=D32_FLOAT, depth_bounds=True)
            cl = CommandList()
            with self.assertRaises(NotImplementedError):
                cl.set_depth_bounds(0.0, 1.0)
            return
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        depth = Texture2D(SIZE, SIZE, D32_FLOAT)
        # The depth test always passes and nothing is written: only the bounds decide.
        r = self.raster(dsv_format=D32_FLOAT, depth=DepthState(compare=COMPARE_ALWAYS, write=False), depth_bounds=True)
        for bounds, expected in ((None, (0, 255, 0, 255)), ((0.0, 0.5), (0, 0, 0, 255)), ((0.5, 1.0), (0, 255, 0, 255))):
            cl = CommandList()
            cl.begin_render(color=[(target, BLACK)], depth=(depth, 0.75))
            if bounds is not None:
                cl.set_depth_bounds(*bounds)
            cl.draw(r, 3, push=push(GREEN, 0.25))
            cl.end_render()
            cl.submit().wait()
            self.assertEqual(set(pixels(target)), {expected}, "bounds {0}".format(bounds))

    def test_depth_bounds_mistakes(self):
        if not self.device.has_depth_bounds:
            self.skipTest("no depth bounds test on this device")
        with self.assertRaises(ValueError):
            self.raster(depth_bounds=True)  # no depth target
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        cl = CommandList()
        with self.assertRaises(ValueError):
            cl.set_depth_bounds(0.0, 1.0)  # outside a pass
        cl.begin_render(color=[(target, BLACK)])
        with self.assertRaises(ValueError):
            cl.set_depth_bounds(0.6, 0.4)
        with self.assertRaises(ValueError):
            cl.set_depth_bounds(0.0, 1.5)
        with self.assertRaises(ValueError):
            cl.set_depth_bounds("near", 1.0)
        cl.set_depth_bounds(0.25, 0.75)
        cl.end_render()
        cl.submit().wait()


if __name__ == "__main__":
    unittest.main()
