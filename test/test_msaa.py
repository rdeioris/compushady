import asyncio
import struct
import unittest

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, Rasterizer, Texture2D, CULL_NONE
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM, R8G8B8A8_UINT, R32_FLOAT
from compushady.shaders import hlsl

# `vs` draws a triangle whose long edge crosses the target at a slant, or one that covers it
# (push.full); `ps` outputs push.color; `ps_sample` runs once per sample and outputs its index.
SHADER = """
struct Push { float4 color; float z; uint full; uint pad0; uint pad1; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 slanted[3] = { float2(-1, -1), float2(-1, 1), float2(0.8, -0.6) };
    float2 whole[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    float2 p = push.full != 0 ? whole[id] : slanted[id];
    return float4(p, push.z, 1);
}

float4 ps() : SV_Target0
{
    return push.color;
}

float4 ps_sample(uint index : SV_SampleIndex) : SV_Target0
{
    return float4((index + 1) / 8.0, 0, 0, 1);
}
"""

# The four samples of pixel (0, 0) of a Texture2DMS, as their red channels.
READ_SAMPLES = """
Texture2DMS<float4> source : register(t0);
RWStructuredBuffer<float> samples : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    for (uint i = 0; i < 4; i++)
        samples[i] = source.Load(int2(0, 0), i).r;
}
"""

SIZE = 16
WHITE = (1.0, 1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0, 1.0)


def push(color=WHITE, z=0.5, full=False):
    return struct.pack("5f3I", *(tuple(color) + (z, 1 if full else 0, 0, 0)))


def pixels(texture):
    """The red channel of every pixel of an ordinary RGBA8 texture, row by row."""
    readback = Buffer(texture.size, HEAP_READBACK)
    texture.copy_to(readback)
    data = readback.readback2d(texture.row_pitch, texture.width, texture.height, 4)
    return [data[i] for i in range(0, len(data), 4)]


class MsaaTests(unittest.TestCase):
    def setUp(self):
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))
        if 4 not in compushady.get_sample_counts(R8G8B8A8_UNORM):
            self.skipTest("no 4x multisampling on this device")

    def raster(self, ps="ps", **kwargs):
        kwargs.setdefault("rtv_formats", [R8G8B8A8_UNORM])
        return Rasterizer(
            vs=hlsl.compile(SHADER, "vs", "vs_6_0"),
            ps=hlsl.compile(SHADER, ps, "ps_6_0"),
            push_size=32,
            cull=CULL_NONE,
            **kwargs
        )

    def edge(self, samples):
        """The slanted triangle, white on black, drawn with `samples` samples per pixel."""
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=samples)
        self.assertEqual(target.samples, samples)
        cl = CommandList()
        cl.begin_render(color=[(target, BLACK)])
        cl.draw(self.raster(samples=samples), 3, push=push())
        cl.end_render()
        cl.submit().wait()
        if samples == 1:
            return pixels(target)
        resolved = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        target.resolve_to(resolved)
        return pixels(resolved)

    def test_sample_counts(self):
        counts = compushady.get_sample_counts(R8G8B8A8_UNORM)
        self.assertEqual(counts[0], 1)
        self.assertTrue(set(counts) <= {1, 2, 4, 8})
        self.assertEqual(compushady.get_sample_counts(0), [], "a format the device lacks")
        self.assertIn(1, compushady.get_sample_counts(D32_FLOAT))
        self.assertEqual(Texture2D(4, 4, R8G8B8A8_UNORM).samples, 1)

    def test_a_resolved_edge_has_intermediate_coverage(self):
        plain = self.edge(1)
        self.assertEqual(set(plain) - {0, 255}, set(), "one sample per pixel is all or nothing")
        self.assertIn(0, plain)
        self.assertIn(255, plain)
        resolved = self.edge(4)
        partial = [v for v in resolved if 0 < v < 255]
        self.assertTrue(partial, "the resolved edge has partly covered pixels")
        # Four samples: coverage comes in quarters.
        for v in partial:
            self.assertTrue(min(abs(v - q) for q in (64, 128, 191)) <= 2, v)
        self.assertIn(0, resolved)
        self.assertIn(255, resolved)

    def test_baked_targets_take_their_sample_count(self):
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4)
        depth = Texture2D(SIZE, SIZE, D32_FLOAT, samples=4)
        r = self.raster(rtv=[target], dsv=depth, rtv_formats=[])
        resolved = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        cl = CommandList()
        cl.clear(r, BLACK)
        cl.draw(r, 3, push=push())
        cl.resolve(target, resolved)
        cl.submit().wait()
        self.assertTrue([v for v in pixels(resolved) if 0 < v < 255])

    def test_resolve_async(self):
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4)
        cl = CommandList()
        cl.begin_render(color=[(target, WHITE)])
        cl.end_render()
        cl.submit().wait()
        resolved = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        target.resolve_to_submit(resolved).wait()
        self.assertEqual(set(pixels(resolved)), {255})
        again = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        # asyncio.run() appeared in 3.7
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(target.resolve_to_async(again))
        finally:
            loop.close()
        self.assertEqual(set(pixels(again)), {255})

    def test_shaders_read_single_samples(self):
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4)
        cl = CommandList()
        cl.begin_render(color=[(target, BLACK)])
        cl.draw(self.raster("ps_sample", samples=4), 3, push=push(full=True))
        cl.end_render()
        cl.submit().wait()
        out = Buffer(16, stride=4)
        try:
            Compute(hlsl.compile(READ_SAMPLES), srv=[target], uav=[out]).dispatch(1, 1, 1)
        except NotImplementedError as e:
            self.skipTest(str(e))
        readback = Buffer(16, HEAP_READBACK)
        out.copy_to(readback)
        values = struct.unpack("4f", readback.readback(16))
        # Each sample was shaded on its own: (index + 1) / 8, as UNORM8.
        for index, value in enumerate(values):
            self.assertAlmostEqual(value, (index + 1) / 8.0, delta=1.5 / 255)

    def test_mismatched_sample_counts_are_refused(self):
        plain = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        multi = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4)
        # A pipeline of one sample in a pass of four, and the other way round.
        for target, samples in ((multi, 1), (plain, 4)):
            cl = CommandList()
            cl.begin_render(color=[(target, BLACK)])
            with self.assertRaises(ValueError) as e:
                cl.draw(self.raster(samples=samples), 3, push=push())
            self.assertIn("sample", str(e.exception))
        # Targets of one pass share their count.
        with self.assertRaises(ValueError):
            CommandList().begin_render(color=[(multi, BLACK)], depth=(Texture2D(SIZE, SIZE, D32_FLOAT), 1.0))
        # So do the baked targets and the count a pipeline asks for.
        with self.assertRaises(ValueError):
            self.raster(rtv=[multi], rtv_formats=[], samples=1)

    def test_unsupported_sample_counts_are_refused(self):
        for samples in (0, 3, 16):
            with self.assertRaises(ValueError):
                Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=samples)
        for samples in (2, 4, 8):
            if samples not in compushady.get_sample_counts(R8G8B8A8_UNORM):
                with self.assertRaises(NotImplementedError):
                    Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=samples)
        with self.assertRaises(ValueError):
            Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4, mips=2)
        with self.assertRaises(ValueError):
            Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4, slices=2)
        with self.assertRaises(ValueError):
            self.raster(samples=3)

    def test_multisampled_textures_refuse_what_they_cannot_do(self):
        multi = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4)
        plain = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        staging = Buffer(plain.size, HEAP_UPLOAD)
        readback = Buffer(plain.size, HEAP_READBACK)
        for refused in (
            lambda: multi.copy_to(readback),
            lambda: multi.copy_to(plain),
            lambda: staging.copy_to(multi),
            lambda: CommandList().copy(multi, plain),
        ):
            with self.assertRaises(ValueError) as e:
                refused()
            self.assertIn("multisampled", str(e.exception))
        with self.assertRaises(ValueError) as e:
            multi.copy_to(readback)
        self.assertIn("resolve it first", str(e.exception))
        # Resolves: from a multisampled texture into an ordinary one of the same format and size.
        with self.assertRaises(ValueError):
            plain.resolve_to(Texture2D(SIZE, SIZE, R8G8B8A8_UNORM))
        with self.assertRaises(ValueError):
            multi.resolve_to(Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4))
        with self.assertRaises(ValueError):
            multi.resolve_to(Texture2D(SIZE // 2, SIZE, R8G8B8A8_UNORM))
        with self.assertRaises(ValueError):
            multi.resolve_to(Texture2D(SIZE, SIZE, R32_FLOAT))
        if 4 in compushady.get_sample_counts(D32_FLOAT):
            with self.assertRaises(NotImplementedError):
                Texture2D(SIZE, SIZE, D32_FLOAT, samples=4).resolve_to(Texture2D(SIZE, SIZE, D32_FLOAT))
        if 4 in compushady.get_sample_counts(R8G8B8A8_UINT):
            with self.assertRaises(NotImplementedError):
                Texture2D(SIZE, SIZE, R8G8B8A8_UINT, samples=4).resolve_to(Texture2D(SIZE, SIZE, R8G8B8A8_UINT))
        # No resolve inside a render pass.
        cl = CommandList()
        cl.begin_render(color=[(multi, BLACK)])
        with self.assertRaises(ValueError):
            cl.resolve(multi, plain)


if __name__ == "__main__":
    unittest.main()
