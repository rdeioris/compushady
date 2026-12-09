import struct
import unittest

import compushady
import compushady.config
from compushady import Buffer, Device, Texture2D, HEAP_DEFAULT, HEAP_UPLOAD, HEAP_READBACK
from compushady.formats import R8G8B8A8_UNORM

compushady.config.set_debug(True)


_REASON = []


def unsupported_reason():
    """Why this backend cannot adopt (wgpu has no native devices; D3D12 and Metal adoption is not
    there yet), or None. Probed once: adopting a device is not free."""
    if not _REASON:
        _REASON.append(_probe())
    return _REASON[0]


def _probe():
    device = compushady.get_current_device()
    if device.backend != "vulkan":
        return "{0} cannot adopt devices yet".format(device.backend)
    try:
        Device.adopt(device.export_native())
    except NotImplementedError as e:
        return "{0} cannot adopt devices yet: {1}".format(device.backend, e)
    return None


class NativeAdoptTests(unittest.TestCase):

    def setUp(self):
        reason = unsupported_reason()
        if reason:
            self.skipTest(reason)

    def test_device_round_trip(self):
        native = compushady.get_current_device().export_native()
        self.assertEqual(len(native), 104)
        version, backend = struct.unpack_from("<II", native, 0)
        self.assertEqual(version, 1)
        self.assertIn(backend, (1, 2, 3))
        adopted = Device.adopt(native)
        self.assertEqual(adopted.backend, compushady.get_current_device().backend)
        self.assertEqual(adopted.export_native()[8:80], native[8:80])

    def test_buffer_round_trip(self):
        exporter = compushady.get_current_device()
        adopter = Device.adopt(exporter.export_native(), owner=exporter)
        upload = Buffer(16, HEAP_UPLOAD)
        upload.upload(struct.pack("<4I", 1, 2, 3, 4))
        b = Buffer(16, HEAP_DEFAULT)
        upload.copy_to(b)
        a = Buffer.adopt(adopter, b.export_native(), 16, owner=b)
        readback = Buffer(16, HEAP_READBACK, device=adopter)
        a.copy_to(readback)
        self.assertEqual(struct.unpack("<4I", readback.readback(16)), (1, 2, 3, 4))

    def test_texture_round_trip(self):
        exporter = compushady.get_current_device()
        adopter = Device.adopt(exporter.export_native(), owner=exporter)
        t = Texture2D(4, 4, R8G8B8A8_UNORM)
        a = Texture2D.adopt(adopter, t.export_native(), 4, 4, R8G8B8A8_UNORM, owner=t)
        self.assertEqual((a.width, a.height), (4, 4))

    def test_texture_mips_slices(self):
        exporter = compushady.get_current_device()
        adopter = Device.adopt(exporter.export_native(), owner=exporter)
        t = Texture2D(8, 8, R8G8B8A8_UNORM, slices=3, mips=0)
        a = Texture2D.adopt(adopter, t.export_native(), 8, 8, R8G8B8A8_UNORM, owner=t, slices=3, mips=0)
        self.assertEqual((a.slices, a.mips), (t.slices, t.mips))
        self.assertEqual((a.slices, a.mips), (3, 4))

    def test_errors(self):
        native = bytearray(compushady.get_current_device().export_native())
        struct.pack_into("<I", native, 0, 99)
        with self.assertRaises(NotImplementedError) as e:
            Device.adopt(bytes(native))
        self.assertIn("99", str(e.exception))
        with self.assertRaises(ValueError):
            Device.adopt(b"\0" * 10)
        b = Buffer(16, HEAP_DEFAULT)
        bad = bytearray(b.export_native())
        struct.pack_into("<I", bad, 32, 3)
        with self.assertRaises(ValueError):
            Buffer.adopt(compushady.get_current_device(), bytes(bad), 16)


class AdoptedLifetimeTests(unittest.TestCase):

    def setUp(self):
        reason = unsupported_reason()
        if reason:
            self.skipTest(reason)

    def test_objects_outlive_the_adopted_device(self):
        """Objects made on an adopted device that hold its last reference free themselves before
        the device's owner goes (that owner keeps the exporting device, and so the VkDevice,
        alive)."""
        import gc
        import weakref
        from compushady import Compute
        from compushady._native import Backend
        from compushady.shaders import hlsl

        backend = Backend(compushady.get_current_device().backend)
        backend.enable_debug()
        exporter = backend.get_discovered_devices()[0]
        del backend
        handles = []
        closed = []

        class Owner(object):
            def __init__(self, device):
                self.device = device

            def __del__(self):
                closed.append([h() is not None for h in handles])

        device = Device.adopt(exporter.export_native(), owner=Owner(exporter))
        del exporter
        b = Buffer(64, HEAP_DEFAULT, device=device)
        shader = hlsl.compile("RWByteAddressBuffer b : register(u0); [numthreads(1, 1, 1)] void main() { b.Store(0, 7); }")
        c = Compute(shader, uav=[b], device=device)
        handles.extend([weakref.ref(b.handle), weakref.ref(c.handle)])
        del device
        gc.collect()
        self.assertEqual(closed, [])
        del c
        gc.collect()
        self.assertEqual(closed, [])
        del b
        gc.collect()
        self.assertEqual(closed, [[False, False]])


def _adopt_test_library():
    import ctypes
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    target = os.environ.get("CARGO_TARGET_DIR", os.path.join(here, "..", "target"))
    names = ("compushady_adopt_test.dll", "libcompushady_adopt_test.so", "libcompushady_adopt_test.dylib")
    for build in ("release", "debug"):
        for name in names:
            path = os.path.join(target, build, name)
            if os.path.exists(path):
                return ctypes.CDLL(path)
    return None


class TwoCopiesTests(unittest.TestCase):

    def test_other_copy_buffer(self):
        import ctypes
        lib = _adopt_test_library()
        if lib is None:
            self.skipTest("build it with: cargo build -p compushady-adopt-test")
        reason = unsupported_reason()
        if reason:
            self.skipTest(reason)
        backends = {"vulkan": 1, "d3d12": 2, "metal": 3}
        native = ctypes.create_string_buffer(104)
        code = lib.adopt_test_open(backends[compushady.get_current_device().backend], native)
        if code == 8:
            self.skipTest("the test library has no such backend")
        self.assertEqual(code, 0)
        device = b = readback = upload = None
        try:
            device = Device.adopt(native.raw)
            resource = ctypes.create_string_buffer(40)
            self.assertEqual(lib.adopt_test_buffer(64, resource), 0)
            b = Buffer.adopt(device, resource.raw, 256, owner=lib)
            readback = Buffer(256, HEAP_READBACK, device=device)
            b.copy_to(readback)
            words = struct.unpack("<64I", readback.readback(256))
            self.assertEqual(list(words), [i * 7 for i in range(64)])
            # This copy writes, the other copy reads it back on its own device.
            upload = Buffer(256, HEAP_UPLOAD, device=device)
            upload.upload(struct.pack("<64I", *[i * 7 + 1 for i in range(64)]))
            upload.copy_to(b)
            self.assertEqual(lib.adopt_test_check(64), 0)
        finally:
            # The adopter goes first, even when an assertion failed: the exporter must outlive it.
            device = b = readback = upload = None
            lib.adopt_test_close()


if __name__ == "__main__":
    unittest.main()
