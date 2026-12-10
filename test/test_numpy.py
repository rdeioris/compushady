import unittest

try:
    import numpy
except ImportError:
    numpy = None

from compushady import Buffer, Texture1D, Texture2D, Texture3D, HEAP_UPLOAD, HEAP_READBACK
from compushady.formats import (
    R8G8B8A8_UNORM,
    B8G8R8A8_UNORM,
    R16G16B16A16_FLOAT,
    R32_FLOAT,
    R32G32B32A32_UINT,
    R16G16_SINT,
    R10G10B10A2_UNORM,
    BC1_UNORM,
    numpy_layout,
)
import compushady.config

compushady.config.set_debug(True)


def can_map():
    try:
        Buffer(8, HEAP_UPLOAD).map()
        return True
    except Exception:
        return False


@unittest.skipIf(numpy is None, "numpy is not installed")
class LayoutTests(unittest.TestCase):
    def test_layouts(self):
        self.assertEqual(numpy_layout(R8G8B8A8_UNORM), ("uint8", 4))
        self.assertEqual(numpy_layout(B8G8R8A8_UNORM), ("uint8", 4))
        self.assertEqual(numpy_layout(R16G16B16A16_FLOAT), ("float16", 4))
        self.assertEqual(numpy_layout(R32_FLOAT), ("float32", 1))
        self.assertEqual(numpy_layout(R16G16_SINT), ("int16", 2))
        self.assertEqual(numpy_layout(R10G10B10A2_UNORM), ("uint32", 1))
        self.assertRaises(ValueError, numpy_layout, BC1_UNORM)


@unittest.skipIf(numpy is None, "numpy is not installed")
class BufferTests(unittest.TestCase):
    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_numpy_shares_the_mapping(self):
        up = Buffer(64, HEAP_UPLOAD)
        array = up.numpy("float32", (4, 4))
        self.assertEqual((array.dtype, array.shape), (numpy.dtype("float32"), (4, 4)))
        array[:] = numpy.arange(16, dtype="float32").reshape(4, 4)
        self.assertTrue(numpy.shares_memory(array, numpy.frombuffer(up.map(), dtype="uint8")))
        rb = Buffer(64, HEAP_READBACK)
        up.copy_to(rb)
        mapped = rb.numpy("float32")
        self.assertFalse(mapped.flags.writeable)
        self.assertEqual(mapped.tolist(), list(range(16)))
        self.assertEqual(up.numpy("uint32", offset=60).shape, (1,))

    def test_upload_and_readback(self):
        up = Buffer(32, HEAP_UPLOAD)
        rb = Buffer(32, HEAP_READBACK)
        source = numpy.arange(16, dtype="uint32")[::2]  # not contiguous
        up.upload_numpy(source)
        up.copy_to(rb)
        out = rb.readback_numpy("uint32", (2, 4))
        self.assertTrue(out.flags.owndata or out.base.flags.owndata)
        self.assertTrue(out.flags.writeable)
        self.assertEqual(out.tolist(), [[0, 2, 4, 6], [8, 10, 12, 14]])
        self.assertEqual(rb.readback_numpy("uint32", offset=24).tolist(), [12, 14])


@unittest.skipIf(numpy is None, "numpy is not installed")
class TextureTests(unittest.TestCase):
    def roundtrip(self, texture, array, **where):
        texture.from_numpy(array, **where)
        out = texture.to_numpy(**where)
        self.assertEqual(out.dtype, array.dtype)
        self.assertTrue(numpy.array_equal(out.reshape(array.shape), array))
        return out

    def test_formats(self):
        rng = numpy.random.RandomState(1)
        for format, dtype, channels in (
            (R8G8B8A8_UNORM, "uint8", 4),
            (R16G16B16A16_FLOAT, "float16", 4),
            (R32G32B32A32_UINT, "uint32", 4),
            (R16G16_SINT, "int16", 2),
            (R10G10B10A2_UNORM, "uint32", 1),
        ):
            array = rng.randint(0, 100, size=(3, 5, channels)).astype(dtype)  # width 5: padded rows on D3D12
            out = self.roundtrip(Texture2D(5, 3, format), array)
            self.assertEqual(out.shape, (3, 5, channels))

    def test_one_channel_without_the_axis(self):
        array = numpy.arange(15, dtype="float32").reshape(3, 5)
        out = self.roundtrip(Texture2D(5, 3, R32_FLOAT), array)
        self.assertEqual(out.shape, (3, 5, 1))

    def test_mips_and_slices(self):
        texture = Texture2D(8, 4, R8G8B8A8_UNORM, slices=2, mips=2)
        a = numpy.full((4, 8, 4), 1, dtype="uint8")
        b = numpy.arange(2 * 4 * 4, dtype="uint8").reshape(2, 4, 4)
        self.roundtrip(texture, a, slice=1)
        self.roundtrip(texture, b, mip=1, slice=1)
        self.roundtrip(texture, b + 100, mip=1)
        self.assertTrue(numpy.array_equal(texture.to_numpy(slice=1), a))
        self.assertTrue(numpy.array_equal(texture.to_numpy(mip=1, slice=1), b))

    def test_1d_and_3d(self):
        line = numpy.arange(7 * 4, dtype="uint8").reshape(7, 4)
        self.assertEqual(self.roundtrip(Texture1D(7, R8G8B8A8_UNORM), line).shape, (7, 4))
        volume = numpy.arange(3 * 2 * 5 * 4, dtype="uint8").reshape(3, 2, 5, 4)
        self.assertEqual(self.roundtrip(Texture3D(5, 2, 3, R8G8B8A8_UNORM), volume).shape, (3, 2, 5, 4))

    def test_refusals(self):
        texture = Texture2D(4, 4, R8G8B8A8_UNORM)
        self.assertRaises(ValueError, texture.from_numpy, numpy.zeros((4, 4, 4), dtype="float32"))
        self.assertRaises(ValueError, texture.from_numpy, numpy.zeros((4, 4, 3), dtype="uint8"))
        self.assertRaises(ValueError, texture.from_numpy, numpy.zeros((2, 2, 4), dtype="uint8"))
        try:
            compressed = Texture2D(4, 4, BC1_UNORM)
        except Exception:
            return
        self.assertRaises(ValueError, compressed.to_numpy)


if __name__ == "__main__":
    unittest.main()
