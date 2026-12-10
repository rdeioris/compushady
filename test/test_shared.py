import gc
import struct
import unittest

import compushady
from compushady import Buffer, Compute, HEAP_UPLOAD, HEAP_READBACK, Texture2D, SharedMemory
from compushady.formats import R32_UINT, R8G8B8A8_UNORM, D32_FLOAT
from compushady.shaders import hlsl
import compushady.config

compushady.config.set_debug(True)

SHARING = compushady.get_current_device().has_shared_memory
BACKEND = compushady.get_backend().name

ADD = """
RWBuffer<uint> buffer : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    buffer[tid.x] += 1000;
}
"""


def words(buffer, count):
    rb = Buffer(count * 4, HEAP_READBACK)
    buffer.copy_to(rb, size=count * 4)
    return struct.unpack("{0}I".format(count), rb.readback())


def fill(buffer, values):
    up = Buffer(len(values) * 4, HEAP_UPLOAD)
    up.upload(struct.pack("{0}I".format(len(values)), *values))
    up.copy_to(buffer)


@unittest.skipIf(SHARING, "the device shares memory")
class NoSharingTests(unittest.TestCase):
    def test_shared_resources_are_refused(self):
        self.assertRaises(NotImplementedError, Buffer, 256, shared=True)
        self.assertRaises(NotImplementedError, Texture2D, 8, 8, R8G8B8A8_UNORM, shared=True)


@unittest.skipUnless(SHARING, "the device shares no memory")
class SharedTests(unittest.TestCase):
    def test_export_describes_the_memory(self):
        buffer = Buffer(1000, shared=True)
        with buffer.export_shared() as shared:
            self.assertIsInstance(shared, SharedMemory)
            self.assertEqual((shared.dimension, shared.offset, shared.dedicated, shared.resource_size), (0, 0, 1, 1000))
            self.assertGreaterEqual(shared.size, 1000)
            self.assertNotEqual(shared.handle, 0)
            if BACKEND == "d3d12":
                self.assertEqual(shared.handle_type, compushady.SHARED_HANDLE_D3D12_RESOURCE)
            else:
                self.assertIn(shared.handle_type, (compushady.SHARED_HANDLE_OPAQUE_WIN32, compushady.SHARED_HANDLE_OPAQUE_FD))
            with buffer.export_shared() as again:
                self.assertNotEqual(again.handle, shared.handle)
        self.assertTrue(shared.closed)
        shared.close()  # twice is fine
        texture = Texture2D(64, 32, R8G8B8A8_UNORM, mips=3, shared=True)
        with texture.export_shared() as shared:
            self.assertEqual((shared.dimension, shared.format, shared.width, shared.height, shared.depth), (2, R8G8B8A8_UNORM, 64, 32, 1))
            self.assertEqual((shared.slices, shared.mips, shared.mutable_format), (1, 3, 0))

    def test_what_is_not_shared_is_refused(self):
        self.assertRaises(NotImplementedError, Buffer, 256, HEAP_UPLOAD, shared=True)
        self.assertRaises(NotImplementedError, Texture2D, 16, 16, D32_FLOAT, shared=True)
        self.assertRaises(ValueError, Buffer(256).export_shared)
        shared_buffer = Buffer(512, shared=True)
        self.assertRaises(NotImplementedError, shared_buffer.view(256, 256).export_shared)
        shared = shared_buffer.export_shared()
        self.assertRaises(ValueError, compushady.import_shared_texture, shared)
        shared.close()
        self.assertRaises(ValueError, Buffer.import_shared, shared)
        self.assertRaises(TypeError, Buffer.import_shared, b"not shared memory")

    def test_an_imported_buffer_is_the_same_memory(self):
        buffer = Buffer(256, format=R32_UINT, shared=True)
        fill(buffer, range(64))
        with buffer.export_shared() as shared:
            twin = Buffer.import_shared(shared, format=R32_UINT)
        self.assertEqual(twin.size, 256)
        self.assertEqual(words(twin, 64), tuple(range(64)))
        Compute(hlsl.compile(ADD), uav=[twin]).dispatch(64, 1, 1)
        self.assertEqual(words(buffer, 64), tuple(range(1000, 1064)))
        Compute(hlsl.compile(ADD), uav=[buffer]).dispatch(64, 1, 1)
        self.assertEqual(words(twin, 2), (2000, 2001))
        # the memory lives as long as either side
        del buffer
        gc.collect()
        spare = [Buffer(256) for _ in range(8)]
        self.assertEqual(words(twin, 64)[63], 2063)
        del spare

    def test_an_imported_texture_is_the_same_memory(self):
        texture = Texture2D(16, 16, R8G8B8A8_UNORM, shared=True)
        pixels = bytes(i % 251 for i in range(16 * 16 * 4))
        up = Buffer(texture.size, HEAP_UPLOAD)
        up.upload2d(pixels, texture.row_pitch, 16, 16, 4)
        up.copy_to(texture)
        with texture.export_shared() as shared:
            twin = compushady.import_shared_texture(shared)
        self.assertIsInstance(twin, Texture2D)
        self.assertEqual((twin.width, twin.height, twin.format), (16, 16, R8G8B8A8_UNORM))
        rb = Buffer(twin.size, HEAP_READBACK)
        twin.copy_to(rb)
        self.assertEqual(rb.readback2d(twin.row_pitch, 16, 16, 4), pixels)
        shader = hlsl.compile(
            """
        RWTexture2D<float4> t : register(u0);
        [numthreads(8, 8, 1)]
        void main(uint3 i : SV_DispatchThreadID) { t[i.xy] = float4(i.x / 255.0, i.y / 255.0, 128.0 / 255.0, 1); }
        """
        )
        Compute(shader, uav=[twin]).dispatch(2, 2, 1)
        texture.copy_to(rb)
        painted = rb.readback2d(texture.row_pitch, 16, 16, 4)
        self.assertEqual(painted[:8], bytes([0, 0, 128, 255, 1, 0, 128, 255]))
        self.assertEqual(painted[-4:], bytes([15, 15, 128, 255]))


if __name__ == "__main__":
    unittest.main()
