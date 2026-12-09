import unittest

import compushady
from compushady import VideoEncoder
from compushady.formats import R8G8B8A8_UNORM

# The Vulkan encoder needs the device's video queue: run with COMPUSHADY_VIDEO=1 (the Python
# package has no other way to ask for it). Without it, or where the backend has no encoder,
# VideoEncoder raises NotImplementedError and the tests skip.

# 160x64 is the smallest the RTX 3070 encodes.
W, H = 256, 128
START = b"\0\0\0\1"
SPS = START + b"\x67"


class VideoEncoderTests(unittest.TestCase):

    def make(self, **kw):
        try:
            return VideoEncoder(W, H, **kw)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_idr_then_p(self):
        enc = self.make(gop=4)
        picture = enc.picture()
        first = enc.encode(picture)
        # Annex B with an SPS (NAL type 7) in the IDR frame.
        self.assertEqual(first[:4], START)
        self.assertIn(SPS, first[:64])
        second = enc.encode(picture)
        self.assertGreater(len(second), 0)
        self.assertNotIn(SPS, second[:64])
        forced = enc.encode(picture, force_idr=True)
        self.assertIn(SPS, forced[:64])

    def test_bad_picture(self):
        enc = self.make()
        with self.assertRaises(ValueError):
            enc.encode(compushady.Texture2D(W, H, R8G8B8A8_UNORM))

    def test_bad_desc(self):
        with self.assertRaises((ValueError, NotImplementedError)):
            VideoEncoder(63, 64)


if __name__ == "__main__":
    unittest.main()
