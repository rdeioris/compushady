import unittest

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute, Texture2D
from compushady.formats import (
    ASTC_4X4_UNORM,
    BC1_UNORM,
    BC3_UNORM,
    BC4_UNORM,
    BC5_UNORM,
    BC6H_UF16,
    BC7_UNORM,
    BC7_UNORM_SRGB,
    D32_FLOAT,
    R8G8B8A8_UNORM,
    R8G8B8A8_UNORM_SRGB,
)
from compushady.shaders import hlsl
from unsupported import skip_unsupported

# What a shader reads from a texture, texel by texel.
DECODE = """
Texture2D<float4> source : register(t0);
RWTexture2D<float4> target : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    target.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    target[id.xy] = source.Load(int3(id.xy, 0));
}
"""

SIZE = 32


def gradient():
    """Smooth ramps in every channel: what block formats keep well."""
    return b"".join(bytes([x * 8, y * 8, 255 - x * 4 - y * 4, 128 + x * 2]) for y in range(SIZE) for x in range(SIZE))


def ramp():
    """One ramp along the diagonal, every channel following it: each block is a line of colours."""
    return b"".join(bytes([(x + y) * 4, 255 - (x + y) * 4, (x + y) * 2, 255]) for y in range(SIZE) for x in range(SIZE))


def flat():
    return bytes([200, 100, 50, 255]) * (SIZE * SIZE)


def texture(data, format=R8G8B8A8_UNORM, mips=1):
    t = Texture2D(SIZE, SIZE, format, mips=mips)
    upload = Buffer(t.get_mip_size(0), HEAP_UPLOAD)
    upload.upload2d(data, t.get_mip_row_pitch(0), SIZE, SIZE, 4)
    upload.copy_to(t)
    return t


def decoded(source, mip=0):
    """The texels of a mip of ``source`` as a shader reads them, as RGBA8 bytes."""
    size = max(SIZE >> mip, 1)
    target = Texture2D(size, size, R8G8B8A8_UNORM)
    view = source.mip_view(mip) if source.mips > 1 else source
    Compute(hlsl.compile(DECODE), srv=[view], uav=[target]).dispatch((size + 7) // 8, (size + 7) // 8, 1)
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    return readback.readback2d(target.row_pitch, size, size, 4)


def error(a, b, channels):
    """The mean and the worst difference between two RGBA8 images, over ``channels``."""
    diffs = [abs(a[i + c] - b[i + c]) for i in range(0, len(a), 4) for c in channels]
    return sum(diffs) / float(len(diffs)), max(diffs)


@skip_unsupported
class CompressTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()

    def has(self, format):
        return compushady.get_format_caps(format).sampled

    def test_block_formats_decode_to_their_source(self):
        cases = (
            (BC1_UNORM, (0, 1, 2), 6.0, 5),
            (BC3_UNORM, (0, 1, 2, 3), 6.0, 5),
            (BC4_UNORM, (0,), 3.0, 1),
            (BC5_UNORM, (0, 1), 3.0, 1),
            (BC7_UNORM, (0, 1, 2, 3), 4.0, 1),
            (ASTC_4X4_UNORM, (0, 1, 2, 3), 6.0, 1),
        )
        tried = 0
        for format, channels, mean, flat_off in cases:
            source, plain = texture(gradient()), texture(flat())
            if not self.has(format):
                with self.assertRaises(NotImplementedError):
                    source.compress(format)
                continue
            tried += 1
            compressed = source.compress(format)
            self.assertIsInstance(compressed, Texture2D)
            self.assertEqual((compressed.format, compressed.width, compressed.height, compressed.mips), (format, SIZE, SIZE, 1))
            got = error(decoded(compressed), gradient(), channels)
            self.assertLessEqual(got[0], mean, "format {0}: {1}".format(format, got))
            got = error(decoded(plain.compress(format)), flat(), channels)
            self.assertLessEqual(got[1], flat_off, "format {0}: a flat colour {1}".format(format, got))
        if not tried:
            self.skipTest("no block-compressed formats on this device")

    def test_srgb(self):
        if not self.has(BC7_UNORM_SRGB):
            self.skipTest("no BC7 on this device")
        source = texture(gradient(), R8G8B8A8_UNORM_SRGB)
        compressed = source.compress(BC7_UNORM_SRGB)
        self.assertLessEqual(error(decoded(compressed), decoded(source), (0, 1, 2, 3))[0], 4.0)

    def test_every_mip_is_compressed(self):
        if not self.has(BC7_UNORM):
            self.skipTest("no BC7 on this device")
        source = texture(ramp(), mips=4)
        source.generate_mips()
        compressed = source.compress(BC7_UNORM)
        self.assertEqual(compressed.mips, 4)
        for mip in range(4):
            got = error(decoded(compressed, mip), decoded(source, mip), (0, 1, 2, 3))
            self.assertLessEqual(got[0], 4.0, "mip {0}: {1}".format(mip, got))

    def test_mistakes(self):
        source = texture(gradient())
        with self.assertRaises(ValueError):
            source.compress(R8G8B8A8_UNORM)  # not a block format
        with self.assertRaises(ValueError):
            source.compress(BC6H_UF16)  # no encoder
        with self.assertRaises(ValueError):
            Texture2D(SIZE, SIZE, D32_FLOAT).compress(BC4_UNORM)
        with self.assertRaises(ValueError):
            texture(gradient(), mips=2).mip_view(0).compress(BC1_UNORM)  # the texture, not a view


if __name__ == "__main__":
    unittest.main()
