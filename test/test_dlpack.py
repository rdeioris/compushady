import ctypes
import gc
import struct
import unittest

try:
    import numpy
except ImportError:
    numpy = None

try:
    import torch
except ImportError:
    torch = None

import compushady
from compushady import Buffer, HEAP_UPLOAD, HEAP_READBACK, _dlpack
import compushady.config

compushady.config.set_debug(True)


def can_map():
    try:
        Buffer(8, HEAP_UPLOAD).map()
        return True
    except Exception:
        return False


def address(buffer):
    view = buffer.map()
    if view.readonly:
        return numpy.frombuffer(view, dtype="uint8").__array_interface__["data"][0]
    return ctypes.addressof(ctypes.c_char.from_buffer(view))


def readback(buffer, size):
    rb = Buffer(size, HEAP_READBACK)
    buffer.copy_to(rb)
    return rb.readback()


def filled(data, heap_type=HEAP_UPLOAD):
    up = Buffer(len(data), HEAP_UPLOAD)
    up.upload(data)
    if heap_type == HEAP_UPLOAD:
        return up
    rb = Buffer(len(data), HEAP_READBACK)
    up.copy_to(rb)
    return rb


class OnGpu(object):
    """A producer that says its tensor is Vulkan memory."""

    def __dlpack_device__(self):
        return (7, 0)

    def __dlpack__(self, **kwargs):
        raise AssertionError("a tensor on another device must not be asked for its capsule")


@unittest.skipUnless(can_map(), "the backend cannot map buffers")
class ExportTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        self.live = _dlpack.live()

    def assertLive(self, count):
        gc.collect()
        self.assertEqual(_dlpack.live() - self.live, count)

    def test_device(self):
        up = Buffer(8, HEAP_UPLOAD)
        self.assertEqual(up.__dlpack_device__(), (1, 0))
        self.assertEqual(up.as_dlpack("float32").__dlpack_device__(), (1, 0))

    def test_capsule_names(self):
        up = Buffer(8, HEAP_UPLOAD)
        self.assertIn('"dltensor"', repr(up.__dlpack__()))
        self.assertIn('"dltensor"', repr(up.__dlpack__(max_version=(0, 8))))
        self.assertIn('"dltensor_versioned"', repr(up.__dlpack__(max_version=(1, 0))))
        self.assertIn('"dltensor_versioned"', repr(up.__dlpack__(max_version=(1, 3), dl_device=(1, 0), copy=False)))

    def test_a_capsule_never_consumed_frees_its_tensor(self):
        up = Buffer(8, HEAP_UPLOAD)
        for max_version in (None, (1, 0)):
            capsule = up.__dlpack__(max_version=max_version)
            self.assertLive(1)
            del capsule
            self.assertLive(0)

    def test_a_capsule_dropped_while_raising_keeps_the_exception(self):
        def raising():
            capsule = Buffer(8, HEAP_UPLOAD).__dlpack__()
            self.assertEqual(_dlpack.live() - self.live, 1)
            raise KeyError(capsule is not None)

        self.assertRaises(KeyError, raising)
        self.assertLive(0)

    def test_the_capsule_outlives_the_buffer(self):
        for heap_type in (HEAP_UPLOAD, HEAP_READBACK):
            for max_version in (None, (1, 0)):
                target = filled(b"\x07" * 16, heap_type)
                capsule = target.as_dlpack("uint32", (2, 2)).__dlpack__(max_version=max_version)
                del target
                gc.collect()
                # memory freed under the capsule would be reused by these
                spare = [Buffer(16, HEAP_UPLOAD) for _ in range(8)]
                tensor = _dlpack.Imported(capsule)
                self.assertEqual((tensor.code, tensor.bits, tensor.shape, tensor.nbytes), (1, 32, (2, 2), 16))
                self.assertEqual(bytes(tensor.memory), b"\x07" * 16)
                del spare
                self.assertLive(1)
                tensor.close()
                self.assertLive(0)

    def test_a_consumed_capsule_is_deleted_once(self):
        up = Buffer(8, HEAP_UPLOAD)
        for max_version in (None, (1, 0)):
            first, second = up.__dlpack__(max_version=max_version), up.__dlpack__(max_version=max_version)
            self.assertLive(2)
            tensor = _dlpack.Imported(first)
            self.assertIn('"used_dltensor', repr(first))
            self.assertRaises(ValueError, _dlpack.Imported, first)
            del first  # consumed: the capsule no longer owns the tensor
            self.assertLive(2)
            tensor.close()
            self.assertLive(1)
            tensor.close()  # a second deleter call would free `second`'s tensor or crash
            self.assertLive(1)
            del second
            self.assertLive(0)

    def test_dtype_and_shape(self):
        up = Buffer(64, HEAP_UPLOAD)
        for dtype, code, bits in (("uint8", 1, 8), ("int16", 0, 16), ("float32", 2, 32), ("float64", 2, 64), ("bool", 6, 8), ("complex64", 5, 64), (float, 2, 64)):
            tensor = _dlpack.Imported(up.as_dlpack(dtype))
            self.assertEqual((tensor.code, tensor.bits, tensor.shape), (code, bits, (64 * 8 // bits,)))
            tensor.close()
        tensor = _dlpack.Imported(up.as_dlpack("float32", (3, 5), offset=4))
        self.assertEqual((tensor.shape, tensor.nbytes), ((3, 5), 60))
        self.assertEqual(ctypes.addressof(tensor.memory), ctypes.addressof(ctypes.c_char.from_buffer(up.map())) + 4)
        tensor.close()
        tensor = _dlpack.Imported(up.as_dlpack("uint16", 7))
        self.assertEqual(tensor.shape, (7,))
        tensor.close()
        self.assertLive(0)

    def test_read_only(self):
        rb = filled(b"readback", HEAP_READBACK)
        mapped = ctypes.c_void_p()
        self.assertEqual(compushady._native._lib.compushady_resource_map(rb.handle, ctypes.byref(mapped), ctypes.byref(ctypes.c_uint64())), 0)
        # DLPack 1.0: the mapping itself, flagged read-only
        capsule = rb.__dlpack__(max_version=(1, 0))
        managed = _dlpack._DLManagedTensorVersioned.from_address(_dlpack._capsule_get_pointer(capsule, _dlpack._NAMES[1]))
        self.assertEqual((managed.major, managed.minor, managed.flags), (1, 0, 1))
        self.assertEqual(managed.dl_tensor.data, mapped.value)
        # older consumers cannot be told: they get a copy
        legacy = rb.__dlpack__()
        tensor = _dlpack._DLManagedTensor.from_address(_dlpack._capsule_get_pointer(legacy, _dlpack._NAMES[0])).dl_tensor
        self.assertNotEqual(tensor.data, mapped.value)
        self.assertEqual(ctypes.string_at(tensor.data, 8), b"readback")
        self.assertRaises(BufferError, rb.__dlpack__, copy=False)
        # an upload buffer is writable either way, and a wanted copy says it is one
        up = Buffer(8, HEAP_UPLOAD)
        capsule = up.__dlpack__(max_version=(1, 0))
        self.assertEqual(_dlpack._DLManagedTensorVersioned.from_address(_dlpack._capsule_get_pointer(capsule, _dlpack._NAMES[1])).flags, 0)
        capsule = up.__dlpack__(max_version=(1, 0), copy=True)
        self.assertEqual(_dlpack._DLManagedTensorVersioned.from_address(_dlpack._capsule_get_pointer(capsule, _dlpack._NAMES[1])).flags, 2)

    def test_refusals(self):
        up = Buffer(512, HEAP_UPLOAD)
        self.assertRaises(BufferError, up.__dlpack__, stream=1)
        self.assertRaises(BufferError, up.__dlpack__, dl_device=(2, 0))
        self.assertRaises(ValueError, up.as_dlpack, "utf8")
        self.assertRaises(ValueError, up.as_dlpack, "float128")
        self.assertRaises(ValueError, up.as_dlpack("float32", (129,)).__dlpack__)
        self.assertRaises(ValueError, up.as_dlpack("float32", (2, -1)).__dlpack__)
        self.assertRaises(ValueError, up.as_dlpack("uint8", offset=513).__dlpack__)
        self.assertRaises(ValueError, up.view(256, 256).as_dlpack)
        self.assertRaises(ValueError, up.view(256, 256).__dlpack__)
        self.assertRaises(Exception, Buffer(8).__dlpack__)
        self.assertLive(0)


class ImportTests(unittest.TestCase):
    def test_refuses_other_devices(self):
        with self.assertRaises(BufferError) as raised:
            compushady.from_dlpack(OnGpu())
        self.assertIn("vulkan", str(raised.exception))
        self.assertIn("CPU and CUDA tensors only", str(raised.exception))
        self.assertRaises(TypeError, compushady.from_dlpack, b"bytes")

    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_from_a_compushady_buffer(self):
        live = _dlpack.live()
        payload = struct.pack("8f", *range(8))
        up = filled(payload)
        for source in (up, up.as_dlpack("float32", (2, 4)), up.__dlpack__(), up.__dlpack__(max_version=(1, 0)), filled(payload, HEAP_READBACK)):
            for heap_type in (compushady.HEAP_DEFAULT, HEAP_UPLOAD, HEAP_READBACK):
                if type(source).__name__ == "PyCapsule" and heap_type != HEAP_UPLOAD:
                    continue  # a capsule is consumed once
                copy = compushady.from_dlpack(source, heap_type)
                self.assertEqual(copy.size, 32)
                self.assertEqual(copy.readback() if heap_type == HEAP_READBACK else readback(copy, 32), payload)
        del source
        gc.collect()
        self.assertEqual(_dlpack.live(), live)
        self.assertRaises(ValueError, compushady.from_dlpack, up.as_dlpack("float32", (0,)))


@unittest.skipIf(numpy is None, "numpy is not installed")
class NumpyTests(unittest.TestCase):
    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_numpy_wraps_the_mapping(self):
        up = Buffer(64, HEAP_UPLOAD)
        flat = numpy.from_dlpack(up)
        self.assertEqual((flat.dtype, flat.shape), (numpy.dtype("uint8"), (64,)))
        self.assertEqual(flat.__array_interface__["data"][0], address(up))
        array = numpy.from_dlpack(up.as_dlpack(numpy.float32, (4, 4)))
        self.assertEqual((array.dtype, array.shape), (numpy.dtype("float32"), (4, 4)))
        self.assertTrue(numpy.shares_memory(array, up.numpy()))
        array[:] = numpy.arange(16, dtype="float32").reshape(4, 4)
        self.assertEqual(readback(up, 64), struct.pack("16f", *range(16)))
        tail = numpy.from_dlpack(up.as_dlpack(numpy.dtype("uint32"), offset=60))
        self.assertEqual(tail.tolist(), [struct.unpack("I", struct.pack("f", 15.0))[0]])

    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_numpy_readback_is_read_only(self):
        rb = filled(struct.pack("4f", 1, 2, 3, 4), HEAP_READBACK)
        array = numpy.from_dlpack(rb.as_dlpack("float32"))
        self.assertEqual(array.tolist(), [1, 2, 3, 4])
        self.assertFalse(array.flags.writeable)
        self.assertEqual(array.__array_interface__["data"][0], address(rb))
        copy = numpy.from_dlpack(rb.as_dlpack("float32"), copy=True)
        self.assertNotEqual(copy.__array_interface__["data"][0], address(rb))
        self.assertEqual(copy.tolist(), [1, 2, 3, 4])

    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_the_array_outlives_the_buffer(self):
        gc.collect()
        live = _dlpack.live()
        target = filled(b"\x07" * 16)
        array = numpy.from_dlpack(target)
        del target
        gc.collect()
        spare = [Buffer(16, HEAP_UPLOAD) for _ in range(8)]
        self.assertEqual(array.tobytes(), b"\x07" * 16)
        del spare
        self.assertEqual(_dlpack.live(), live + 1)
        del array
        gc.collect()
        self.assertEqual(_dlpack.live(), live)

    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_an_array_dropped_while_raising_keeps_the_exception(self):
        gc.collect()
        live = _dlpack.live()

        def raising():
            array = numpy.from_dlpack(Buffer(8, HEAP_UPLOAD))
            raise KeyError(array.shape)

        self.assertRaises(KeyError, raising)
        gc.collect()
        self.assertEqual(_dlpack.live(), live)

    def test_from_numpy(self):
        array = numpy.arange(24, dtype="float32").reshape(2, 3, 4)
        for heap_type in (compushady.HEAP_DEFAULT, HEAP_UPLOAD):
            buffer = compushady.from_dlpack(array, heap_type)
            self.assertEqual(buffer.size, array.nbytes)
            self.assertEqual(readback(buffer, array.nbytes), array.tobytes())
        frozen = array.copy()
        frozen.flags.writeable = False
        self.assertEqual(readback(compushady.from_dlpack(frozen), array.nbytes), array.tobytes())
        sliced = array[:, 1:, :]
        self.assertEqual(readback(compushady.from_dlpack(numpy.ascontiguousarray(sliced)), sliced.nbytes), sliced.tobytes())
        self.assertRaises(BufferError, compushady.from_dlpack, array[:, :, ::2])
        self.assertEqual(readback(compushady.from_dlpack(array[1:]), 48), array[1:].tobytes())


@unittest.skipIf(torch is None, "torch is not installed")
class TorchTests(unittest.TestCase):
    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_torch_wraps_the_mapping(self):
        gc.collect()
        live = _dlpack.live()
        up = Buffer(64, HEAP_UPLOAD)
        tensor = torch.from_dlpack(up.as_dlpack(torch.float32, (4, 4)))
        self.assertEqual((tensor.dtype, tuple(tensor.shape), tensor.device.type), (torch.float32, (4, 4), "cpu"))
        self.assertEqual(tensor.data_ptr(), ctypes.addressof(ctypes.c_char.from_buffer(up.map())))
        tensor[:] = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        self.assertEqual(readback(up, 64), struct.pack("16f", *range(16)))
        self.assertEqual(torch.from_dlpack(up).dtype, torch.uint8)
        del up
        gc.collect()
        spare = [Buffer(64, HEAP_UPLOAD) for _ in range(8)]
        self.assertEqual(tensor.sum().item(), 120)
        del spare
        self.assertEqual(_dlpack.live(), live + 1)
        del tensor
        gc.collect()
        self.assertEqual(_dlpack.live(), live)

    @unittest.skipUnless(can_map(), "the backend cannot map buffers")
    def test_torch_reads_a_readback_buffer(self):
        rb = filled(struct.pack("4f", 1, 2, 3, 4), HEAP_READBACK)
        tensor = torch.from_dlpack(rb.as_dlpack("float32"))
        self.assertEqual(tensor.tolist(), [1, 2, 3, 4])

    def test_from_torch(self):
        tensor = torch.arange(24, dtype=torch.int16).reshape(4, 6)
        buffer = compushady.from_dlpack(tensor)
        self.assertEqual(buffer.size, 48)
        self.assertEqual(readback(buffer, 48), struct.pack("24h", *range(24)))
        self.assertRaises(BufferError, compushady.from_dlpack, tensor[:, ::2])


if __name__ == "__main__":
    unittest.main()
