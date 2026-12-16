import unittest

import compushady
from compushady import (
    DENSITY_MAP_FORMAT,
    SAMPLER_ADDRESS_MODE_CLAMP,
    SAMPLER_FILTER_LINEAR,
    CommandList,
    DensityMap,
    DensityMapLimits,
    Rasterizer,
    Sampler,
    Texture2D,
)
from compushady.formats import R8G8_UNORM, R8G8B8A8_UNORM
from compushady.shaders import hlsl

SHADER = """
float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}
float4 ps() : SV_Target0 { return float4(0, 1, 0, 1); }
"""

SIZE = 64


def raster(**kwargs):
    return Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv_formats=[R8G8B8A8_UNORM], cull=compushady.CULL_NONE, **kwargs)


def subsampled_sampler():
    return Sampler(
        SAMPLER_ADDRESS_MODE_CLAMP,
        SAMPLER_ADDRESS_MODE_CLAMP,
        SAMPLER_ADDRESS_MODE_CLAMP,
        SAMPLER_FILTER_LINEAR,
        SAMPLER_FILTER_LINEAR,
        subsampled=True,
    )


class DensityMapTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()

    def test_limits_give_the_sizes_of_a_map(self):
        self.assertEqual(DENSITY_MAP_FORMAT, R8G8_UNORM)
        limits = DensityMapLimits((8, 8), (32, 16), False)
        self.assertEqual(limits.min_size(64, 64), (2, 4))
        self.assertEqual(limits.max_size(64, 64), (8, 8))
        self.assertEqual(limits.min_size(65, 1), (3, 1))
        self.assertEqual(limits.max_size(65, 1), (9, 1))
        self.assertEqual(limits.min_texel_size, (8, 8))
        self.assertFalse(limits.plain_targets)

    def test_without_density_maps_everything_says_so(self):
        if self.device.has_density_map:
            self.skipTest("the device has density maps")
        self.assertIsNone(self.device.density_map_limits)
        with self.assertRaises(NotImplementedError):
            DensityMap(8, 8)
        with self.assertRaises(NotImplementedError):
            DensityMap.adopt(1, 8, 8)
        with self.assertRaises(NotImplementedError):
            raster(density_map=True)
        with self.assertRaises(NotImplementedError):
            Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, subsampled=True)
        with self.assertRaises(NotImplementedError):
            subsampled_sampler()
        try:
            cl = CommandList()
        except NotImplementedError:
            return
        cl.begin_render(color=[(Texture2D(SIZE, SIZE, R8G8B8A8_UNORM), (0, 0, 0, 1))])
        with self.assertRaises(NotImplementedError):
            cl.set_density_map(Texture2D(8, 8, R8G8_UNORM))
        # The flags left off are the pipelines, textures and samplers there always were.
        cl.draw(raster(density_map=False), 3)
        cl.end_render()
        cl.submit().wait()
        Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, subsampled=False)

    def test_a_multisampled_texture_is_not_subsampled(self):
        with self.assertRaises(ValueError):
            Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, samples=4, subsampled=True)

    def test_a_map_and_its_densities(self):
        if not self.device.has_density_map:
            self.skipTest("no density maps on this device")
        limits = self.device.density_map_limits
        self.assertIsInstance(limits, DensityMapLimits)
        width, height = limits.min_size(SIZE, SIZE)
        with self.assertRaises(ValueError):
            DensityMap(0, height)
        density_map = DensityMap(width, height)
        self.assertEqual((density_map.width, density_map.height, density_map.format), (width, height, DENSITY_MAP_FORMAT))
        with self.assertRaises(ValueError):
            density_map.upload_densities([(1.0, 1.0)] * (width * height + 1))
        density_map.upload_densities([(1.0, 0.25)] * (width * height))
        density_map.upload_densities((0.5, 0.5))
        pair = DensityMap(width, height, slices=2)
        pair.upload_densities([(1.0, 1.0)] * (width * height) + [(0.25, 0.25)] * (width * height))
        pair.upload_densities((0.5, 0.5))
        with self.assertRaises(ValueError):
            pair.upload_densities([(1.0, 1.0)] * (width * height))
        target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM, subsampled=not limits.plain_targets)
        with_map, without = raster(density_map=True), raster()
        cl = CommandList()
        with self.assertRaises(ValueError):
            cl.set_density_map(density_map)  # outside a pass
        cl.begin_render(color=[(target, (0, 0, 0, 1))])
        with self.assertRaises(ValueError):
            cl.draw(with_map, 3)  # no map yet
        with self.assertRaises(ValueError):
            cl.set_density_map(Texture2D(width, height, R8G8_UNORM))  # any texture
        cl.set_density_map(density_map)
        with self.assertRaises(ValueError):
            cl.set_density_map(density_map)  # once
        with self.assertRaises(ValueError):
            cl.draw(without, 3)
        cl.draw(with_map, 3)
        cl.end_render()
        cl.submit().wait()
        subsampled_sampler()


if __name__ == "__main__":
    unittest.main()
