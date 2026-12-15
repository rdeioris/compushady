import gc
import struct
import unittest

import compushady
from compushady import Buffer, Compute, HEAP_UPLOAD, HEAP_READBACK, Texture2D, SharedMemory
from compushady.formats import R32_UINT, R8G8B8A8_UNORM, D32_FLOAT, NV12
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
        self.assertRaises(NotImplementedError, Texture2D, 16, 16, NV12, shared=True)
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


    def test_an_imported_depth_texture_is_sampled(self):
        from compushady import PLANE_DEPTH
        from compushady.formats import D16_UNORM, R32_FLOAT

        shader = hlsl.compile(
            """
        Texture2D<float> d : register(t0);
        RWStructuredBuffer<float> o : register(u0);
        [numthreads(16, 16, 1)]
        void main(uint3 i : SV_DispatchThreadID) { o[i.y * 16 + i.x] = d.Load(int3(i.xy, 0)); }
        """
        )
        for format, size, pack, scale in ((D32_FLOAT, 4, "f", 1.0 / 256), (D16_UNORM, 2, "H", 256)):
            texture = Texture2D(16, 16, format, shared=True)
            values = [i * scale for i in range(256)] if format == D32_FLOAT else [i * 256 for i in range(256)]
            up = Buffer(texture.size, HEAP_UPLOAD)
            up.upload2d(struct.pack("<256" + pack, *values), texture.row_pitch, 16, 16, size)
            up.copy_to(texture)
            with texture.export_shared() as shared:
                self.assertEqual(shared.format, format)
                twin = compushady.import_shared_texture(shared)
            out = Buffer(1024, stride=4)
            Compute(shader, srv=[twin.view(plane=PLANE_DEPTH)], uav=[out]).dispatch(1, 1, 1)
            rb = Buffer(1024, HEAP_READBACK)
            out.copy_to(rb)
            got = struct.unpack("<256f", rb.readback(1024))
            want = values if format == D32_FLOAT else [v / 65535.0 for v in values]
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, delta=1.0 / 65535)



FENCES = compushady.get_current_device().has_shared_fences


@unittest.skipUnless(FENCES, "the device shares no fences")
class SharedFenceTests(unittest.TestCase):
    def test_a_fence_orders_two_devices(self):
        from compushady import QueueKind, SHARED_FENCE_OPAQUE_FD

        # A device of its own: the Vulkan validation layer 1.4.341 (Ubuntu 26.04) dereferences
        # null in its synchronization validation of vkSignalSemaphore once its device's main
        # queue ran a sparse binding (test_mips) and then submissions of the device and of an
        # adopted copy of it (test_native), with no validation report before. Layer 1.4.363
        # (Windows) runs the same calls; COMPUSHADY_SYNC_VALIDATION=0 avoids the crash too.
        current = compushady.get_current_device()
        if current.luid:
            device = compushady.open_device(luid=current.luid)
        else:
            device = compushady.open_device(index=[d.name for d in compushady.get_discovered_devices()].index(current.name))
        self.assertEqual(device.name, current.name)
        timeline = device.create_shared_fence(1)
        self.assertEqual(timeline.value, 1)
        timeline.signal(3)
        self.assertEqual(timeline.value, 3)
        self.assertFalse(timeline.wait(4, timeout=0.02))
        with timeline.export_shared() as shared:
            self.assertIn(shared.handle_type, (SHARED_FENCE_OPAQUE_FD, 0x2, 0x8, 0x20000000))
            twin = device.import_fence(shared)
        self.assertEqual(twin.value, 3)
        queue = device.queue(QueueKind.MAIN)
        # the GPU signals the import, the CPU sees it on the original
        queue.signal_shared(twin, 5)
        self.assertTrue(timeline.wait(5, timeout=10))
        self.assertTrue(twin.wait(5, timeout=10))
        # later work waits on the GPU for a CPU signal
        up = Buffer(4, HEAP_UPLOAD, device=device)
        up.upload(struct.pack("I", 77))
        rb = Buffer(4, HEAP_READBACK, device=device)
        command_list = compushady.CommandList(device=device)
        command_list.copy(up, rb)
        queue.wait_shared(timeline, 6)
        fence = queue.submit(command_list)
        self.assertFalse(fence.done)
        twin.signal(6)
        fence.wait()
        self.assertEqual(struct.unpack("I", rb.readback(4))[0], 77)


if __name__ == "__main__":
    unittest.main()
