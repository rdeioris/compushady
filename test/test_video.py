import os
import unittest

import compushady
from compushady import HEAP_READBACK, PLANE_UV, PLANE_Y, Buffer, VideoDecoder, VideoEncoder, video_access_units, video_info
from compushady.formats import R8G8B8A8_UNORM

# The Vulkan encoder needs the device's video queue: run with COMPUSHADY_VIDEO=1 (the Python
# package has no other way to ask for it). Without it, or where the backend has no encoder,
# VideoEncoder raises NotImplementedError and the tests skip.

# 160x64 is the smallest the RTX 3070 encodes.
W, H = 256, 128
START = b"\0\0\0\1"


def has_sps(data):
    """An SPS (NAL type 7) starts in `data`, whatever its nal_ref_idc (VideoToolbox writes 1,
    the other encoders 3)."""
    i = data.find(b"\0\0\1")
    while 0 <= i < len(data) - 3:
        if data[i + 3] & 31 == 7:
            return True
        i = data.find(b"\0\0\1", i + 3)
    return False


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
        self.assertTrue(has_sps(first[:64]))
        second = enc.encode(picture)
        self.assertGreater(len(second), 0)
        self.assertFalse(has_sps(second[:64]))
        forced = enc.encode(picture, force_idr=True)
        self.assertTrue(has_sps(forced[:64]))

    def test_bad_picture(self):
        enc = self.make()
        with self.assertRaises(ValueError):
            enc.encode(compushady.Texture2D(W, H, R8G8B8A8_UNORM))

    def test_bad_desc(self):
        with self.assertRaises((ValueError, NotImplementedError)):
            VideoEncoder(63, 64)


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "compushady", "tests", "fixtures", "video")


def fixture(name):
    with open(os.path.join(FIXTURES, name + ".h264"), "rb") as f:
        stream = f.read()
    with open(os.path.join(FIXTURES, name + ".txt")) as f:
        return stream, f.read().split()


def fnv1a(data):
    h = 0xCBF29CE484222325
    for b in bytearray(data):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "{0:016x}".format(h)


def read_picture(picture):
    """The luma then the chroma, rows packed."""
    out = []
    for plane in (PLANE_Y, PLANE_UV):
        readback = Buffer(picture.plane_layout(plane=plane).size, HEAP_READBACK)
        picture.copy_to(readback, src_plane=plane)
        out.append(bytes(readback.readback2d(texture=picture, plane=plane)))
    return b"".join(out)


class VideoDecoderTests(unittest.TestCase):

    def make(self, *args, **kw):
        try:
            return VideoDecoder(*args, **kw)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_headers_and_access_units(self):
        stream, frames = fixture("b_pyramid")
        info = video_info(stream)
        self.assertEqual((info.width, info.height, info.max_references, info.full_range), (322, 180, 4, False))
        self.assertGreater(info.max_reorder, 0)
        units = video_access_units(stream)
        self.assertEqual(len(units), len(frames))
        self.assertEqual(b"".join(units), stream)
        self.assertEqual(video_access_units(b""), [])
        with self.assertRaises(ValueError):
            video_info(b"not a video")

    def test_pictures_are_exact(self):
        stream, frames = fixture("b_pyramid")
        info = video_info(stream)
        decoder = self.make(info.width, info.height, info.max_references)
        picture = decoder.picture()
        shown = []
        for i, unit in enumerate(video_access_units(stream)):
            order, key = decoder.decode(unit, picture)
            self.assertEqual(key, i in (0, 16))
            shown.append((order, fnv1a(read_picture(picture))))
        self.assertEqual([h for _, h in sorted(shown)], frames)

    def test_other_codecs_are_exact(self):
        for name, codec, hashes in (("b_pyramid.h265", "h265", "b_pyramid_265.txt"), ("hidden.obu", "av1", "hidden_av1.txt"),
                                    ("ten_bits.h265", "h265", "ten_bits_265.txt"), ("ten_bits.obu", "av1", "ten_bits_av1.txt")):
            with self.subTest(name=name):
                with open(os.path.join(FIXTURES, name), "rb") as f:
                    stream = f.read()
                with open(os.path.join(FIXTURES, hashes)) as f:
                    frames = f.read().split()
                info = video_info(stream, codec)
                self.assertEqual(info.bits, 10 if name.startswith("ten_bits") else 8)
                units = video_access_units(stream, codec)
                self.assertEqual(b"".join(units), stream)
                decoder = self.make(info.width, info.height, info.max_references, codec=codec, bits=info.bits)
                picture = decoder.picture()
                shown = []
                for unit in units:
                    order = decoder.decode(unit, picture).order
                    shown.append((order, fnv1a(read_picture(picture))))
                self.assertEqual([h for _, h in sorted(shown)], frames)
        with self.assertRaises(ValueError):
            video_info(b"", "mpeg2")

    def test_errors(self):
        for args in ((321, 240), (0, 240), (320, 240, 17)):
            with self.assertRaises(ValueError):
                VideoDecoder(*args)
        stream, _ = fixture("baseline")
        decoder = self.make(320, 240, 3)
        units = video_access_units(stream)
        with self.assertRaises(ValueError):
            decoder.decode(units[1], decoder.picture())
        with self.assertRaises(ValueError):
            decoder.decode(units[0], compushady.Texture2D(320, 240, R8G8B8A8_UNORM))
        decoder.decode(units[0], decoder.picture())


if __name__ == "__main__":
    unittest.main()
