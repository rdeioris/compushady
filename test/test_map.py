import gc
import sys
import unittest
from compushady import Buffer, HEAP_UPLOAD, HEAP_READBACK
import compushady.config

compushady.config.set_debug(True)


def can_map():
    try:
        Buffer(8, HEAP_UPLOAD).map()
        return True
    except Exception:
        return False


@unittest.skipUnless(can_map(), "the backend cannot map buffers")
class MapTests(unittest.TestCase):
    def test_write_through_the_mapping(self):
        up = Buffer(8, HEAP_UPLOAD)
        gpu = Buffer(8)
        rb = Buffer(8, HEAP_READBACK)
        view = up.map()
        self.assertEqual((view.format, view.ndim, view.nbytes, view.readonly), ("B", 1, 8, False))
        view[:] = b"mapped!!"
        up.copy_to(gpu)
        gpu.copy_to(rb)
        self.assertEqual(rb.readback(), b"mapped!!")
        self.assertEqual(bytes(rb.map()), b"mapped!!")

    def test_readback_mapping_is_read_only(self):
        view = Buffer(8, HEAP_READBACK).map()
        if sys.version_info >= (3, 8):
            self.assertTrue(view.readonly)

    def test_the_view_keeps_the_buffer(self):
        for heap_type in (HEAP_UPLOAD, HEAP_READBACK):
            up = Buffer(16, HEAP_UPLOAD)
            up.upload(b"\x07" * 16)
            target = up
            if heap_type == HEAP_READBACK:
                target = Buffer(16, HEAP_READBACK)
                up.copy_to(target)
            view = target.map()
            del up, target
            gc.collect()
            # memory freed under the view would be reused by these
            spare = [Buffer(16, HEAP_UPLOAD) for _ in range(8)]
            self.assertEqual(bytes(view), b"\x07" * 16)
            del spare

    def test_refusals(self):
        self.assertRaises(Exception, Buffer(8).map)
        up = Buffer(512, HEAP_UPLOAD)
        self.assertRaises(ValueError, up.view(256, 256).map)


class CopyTests(unittest.TestCase):
    def roundtrip(self, data, size=16):
        up = Buffer(size, HEAP_UPLOAD)
        rb = Buffer(size, HEAP_READBACK)
        up.upload(data)
        up.copy_to(rb)
        return rb

    def test_read_only_sources(self):
        payload = bytes(range(16))
        sources = [payload, memoryview(payload), bytearray(payload), memoryview(bytearray(payload))]
        if sys.version_info >= (3, 8):
            sources.append(memoryview(bytearray(payload)).toreadonly())
        for source in sources:
            self.assertEqual(self.roundtrip(source).readback(), payload)

    def test_non_contiguous_source(self):
        payload = bytes(range(32))
        self.assertEqual(self.roundtrip(memoryview(payload)[::2]).readback(), payload[::2])

    def test_readback_sizes(self):
        rb = self.roundtrip(bytes(range(16)))
        self.assertEqual(type(rb.readback()), bytes)
        self.assertEqual(rb.readback(4, 2), bytes(range(2, 6)))
        self.assertEqual(rb.readback(0, 12), bytes(range(12, 16)))
        self.assertEqual(rb.readback(0, 16), b"")
        self.assertEqual(rb.readback2d(8, 4, 2, 1), bytes(range(0, 4)) + bytes(range(8, 12)))


if __name__ == "__main__":
    unittest.main()
