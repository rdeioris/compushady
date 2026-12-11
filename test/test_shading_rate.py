import unittest

import compushady
from compushady import (
    HEAP_READBACK,
    SHADING_RATE_1X1,
    SHADING_RATE_2X1,
    SHADING_RATE_2X2,
    SHADING_RATE_4X4,
    Buffer,
    CommandList,
    Rasterizer,
    ShadingRateImage,
    Texture2D,
    shading_rate_image_value,
)
from compushady.formats import R8_UINT, R8G8B8A8_UNORM
from compushady.shaders import hlsl

# A full-screen triangle whose colour changes at every pixel: a coarse rate shows as blocks.
SHADER = """
float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}
float4 ps(float4 pos : SV_Position) : SV_Target { return float4(pos.xy / 64.0, 0, 1); }
"""

SIZE = 64
SIZES = {SHADING_RATE_1X1: (1, 1), SHADING_RATE_2X1: (2, 1), SHADING_RATE_2X2: (2, 2), SHADING_RATE_4X4: (4, 4)}


def pixels(target):
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    data = readback.readback2d(target.row_pitch, target.width, target.height, 4)
    return [[tuple(data[(y * SIZE + x) * 4 : (y * SIZE + x) * 4 + 4]) for x in range(SIZE)] for y in range(SIZE)]


def constant(image, x0, x1, width, height):
    """Every ``width`` x ``height`` block of columns ``x0..x1`` holds one colour."""
    for y in range(0, SIZE, height):
        for x in range(x0, x1, width):
            if len(set(image[y + j][x + i] for j in range(height) for i in range(width))) != 1:
                return False
    return True


def shaded_at(image, rate, x0=0, x1=SIZE):
    """Columns ``x0..x1`` were shaded at exactly ``rate``."""
    width, height = SIZES[rate]
    if not constant(image, x0, x1, width, height):
        return False
    # not coarser in either direction
    return not constant(image, x0, x1, width * 2, height) and not constant(image, x0, x1, width, height * 2)


def rasterizer(target):
    return Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv=[target], cull=compushady.CULL_NONE)


class ShadingRateTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        self.limits = self.device.shading_rate_limits
        self.target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)

    def need_rates(self):
        if not self.device.has_shading_rate:
            self.skipTest("no shading rates on this device")

    def need_images(self):
        if not self.device.has_shading_rate_image:
            self.skipTest("no shading rate images on this device")

    def halves_image(self, left, right):
        image = ShadingRateImage(SIZE, SIZE)
        image.upload_rates([left if x < image.width // 2 else right for _ in range(image.height) for x in range(image.width)])
        return image

    def test_capabilities(self):
        if self.limits is None:
            self.assertFalse(self.device.has_shading_rate)
            self.assertFalse(self.device.has_shading_rate_image)
            return
        self.assertTrue(self.device.has_shading_rate)
        self.assertEqual(self.device.has_shading_rate_image, self.limits.image)
        for rate in (SHADING_RATE_1X1, SHADING_RATE_2X1, SHADING_RATE_2X2):
            self.assertIn(rate, self.limits.rates)
        if self.limits.image:
            tile = self.limits.image_tile_size
            self.assertEqual(tile & (tile - 1), 0)
            self.assertGreaterEqual(tile, 1)

    def test_image_values(self):
        self.assertEqual(shading_rate_image_value(SHADING_RATE_1X1), 0)
        self.assertEqual(shading_rate_image_value(SHADING_RATE_2X1), 4)
        self.assertEqual(shading_rate_image_value(SHADING_RATE_2X2), 5)
        self.assertEqual(shading_rate_image_value(SHADING_RATE_4X4), 10)
        with self.assertRaises(ValueError):
            shading_rate_image_value(7)

    def test_refused_without_the_capability(self):
        if self.device.has_shading_rate:
            self.skipTest("the device has shading rates")
        r = rasterizer(self.target)
        with self.assertRaises(NotImplementedError):
            r.draw(3, shading_rate=SHADING_RATE_2X2)
        with self.assertRaises(NotImplementedError):
            ShadingRateImage(SIZE, SIZE)
        cl = CommandList()
        cl.begin_render(color=[(self.target, (0, 0, 0, 1))])
        with self.assertRaises(NotImplementedError):
            cl.set_shading_rate(SHADING_RATE_2X2)
        cl.draw(r, 3)
        cl.end_render()
        cl.submit().wait()
        self.assertTrue(shaded_at(pixels(self.target), SHADING_RATE_1X1))

    def test_draw_at_a_rate(self):
        self.need_rates()
        r = rasterizer(self.target)
        r.draw(3)
        self.assertTrue(shaded_at(pixels(self.target), SHADING_RATE_1X1))
        r.draw(3, shading_rate=SHADING_RATE_2X2)
        self.assertTrue(shaded_at(pixels(self.target), SHADING_RATE_2X2))
        r.draw_submit(3, shading_rate=SHADING_RATE_2X1).wait()
        self.assertTrue(shaded_at(pixels(self.target), SHADING_RATE_2X1))
        # the rate does not stick
        r.draw(3)
        self.assertTrue(shaded_at(pixels(self.target), SHADING_RATE_1X1))

    def test_unsupported_rate(self):
        self.need_rates()
        r = rasterizer(self.target)
        missing = [rate for rate in range(7) if rate not in self.limits.rates]
        for rate in missing:
            with self.assertRaises(NotImplementedError):
                r.draw(3, shading_rate=rate)
        for bad in (7, -1, "2x2", True):
            with self.assertRaises(ValueError):
                r.draw(3, shading_rate=bad)

    def test_rate_in_a_pass(self):
        self.need_rates()
        r = rasterizer(self.target)
        cl = CommandList()
        cl.begin_render(color=[(self.target, (0, 0, 0, 1))])
        cl.set_shading_rate(SHADING_RATE_2X2)
        cl.set_scissor(0, 0, SIZE // 2, SIZE)
        cl.draw(r, 3)
        cl.set_shading_rate(SHADING_RATE_1X1)
        cl.set_scissor(SIZE // 2, 0, SIZE // 2, SIZE)
        cl.draw(r, 3)
        cl.end_render()
        cl.submit().wait()
        image = pixels(self.target)
        self.assertTrue(shaded_at(image, SHADING_RATE_2X2, 0, SIZE // 2))
        self.assertTrue(shaded_at(image, SHADING_RATE_1X1, SIZE // 2, SIZE))

    def test_image(self):
        self.need_images()
        image = self.halves_image(SHADING_RATE_2X2, SHADING_RATE_1X1)
        self.assertEqual(image.format, R8_UINT)
        tile = self.limits.image_tile_size
        self.assertEqual((image.width, image.height), ((SIZE + tile - 1) // tile, (SIZE + tile - 1) // tile))
        r = rasterizer(self.target)
        r.draw(3, shading_rate_image=image)
        result = pixels(self.target)
        self.assertTrue(shaded_at(result, SHADING_RATE_2X2, 0, SIZE // 2))
        self.assertTrue(shaded_at(result, SHADING_RATE_1X1, SIZE // 2, SIZE))

        image.upload_rates(SHADING_RATE_2X1)
        r.draw_submit(3, shading_rate_image=image).wait()
        self.assertTrue(shaded_at(pixels(self.target), SHADING_RATE_2X1))

    def test_image_in_a_pass(self):
        self.need_images()
        image = self.halves_image(SHADING_RATE_1X1, SHADING_RATE_2X2)
        r = rasterizer(self.target)
        cl = CommandList()
        cl.begin_render(color=[(self.target, (0, 0, 0, 1))])
        cl.set_shading_rate_image(image)
        cl.draw(r, 3)
        cl.end_render()
        cl.submit().wait()
        result = pixels(self.target)
        self.assertTrue(shaded_at(result, SHADING_RATE_1X1, 0, SIZE // 2))
        self.assertTrue(shaded_at(result, SHADING_RATE_2X2, SIZE // 2, SIZE))

    def test_image_misuse(self):
        self.need_images()
        r = rasterizer(self.target)
        image = self.halves_image(SHADING_RATE_1X1, SHADING_RATE_2X2)
        with self.assertRaises(ValueError):
            r.draw(3, shading_rate=SHADING_RATE_2X2, shading_rate_image=image)
        with self.assertRaises(ValueError):
            image.upload_rates([SHADING_RATE_1X1])
        # an image made for other targets
        other = ShadingRateImage(SIZE * 4, SIZE * 4)
        other.upload_rates(SHADING_RATE_1X1)
        with self.assertRaises(ValueError):
            r.draw(3, shading_rate_image=other)
        # an ordinary texture is not a shading rate image
        plain = Texture2D(image.width, image.height, R8_UINT)
        with self.assertRaises(ValueError):
            r.draw(3, shading_rate_image=plain)
        cl = CommandList()
        cl.begin_render(color=[(self.target, (0, 0, 0, 1))])
        cl.set_shading_rate_image(image)
        with self.assertRaises(ValueError):
            cl.set_shading_rate(SHADING_RATE_2X2)
        cl.end_render()
        cl.submit().wait()


if __name__ == "__main__":
    unittest.main()
