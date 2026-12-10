"""Shared buffers in CUDA: the CUDA driver, then Numba, CuPy and PyTorch where they are installed
with CUDA support, read what compute shaders wrote and write what shaders read, at the same
device address (no copy)."""
import ctypes
import gc
import struct
import unittest

try:
    import numpy
except ImportError:
    numpy = None

import compushady
from compushady import Buffer, Compute, HEAP_UPLOAD, HEAP_READBACK, _dlpack, cuda
from compushady.formats import R32_UINT, R32_FLOAT
from compushady.shaders import hlsl
import compushady.config

compushady.config.set_debug(True)

COUNT = 64

FILL = """
RWBuffer<uint> buffer : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    buffer[tid.x] = tid.x * 3 + 7;
}
"""

DOUBLE = """
RWBuffer<uint> buffer : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    buffer[tid.x] = buffer[tid.x] * 2;
}
"""

HALVE = """
RWBuffer<float> buffer : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    buffer[tid.x] = buffer[tid.x] * 0.5;
}
"""

FILLED = tuple(i * 3 + 7 for i in range(COUNT))


def cuda_maps():
    """Whether CUDA maps a shared buffer of the current device (None), or why not."""
    if not compushady.get_current_device().has_shared_memory:
        return "the device shares no memory"
    if not cuda.available():
        return "no CUDA driver"
    try:
        Buffer(64, shared=True).cuda().close()
    except cuda.CudaError as e:
        return "CUDA does not import this device's memory: {0}".format(e)
    return None


WHY_NOT = cuda_maps()


def shared(format=R32_UINT):
    return Buffer(COUNT * 4, format=format, shared=True)


def run(source, buffer):
    Compute(hlsl.compile(source), uav=[buffer]).dispatch(COUNT, 1, 1)


def words(buffer, code="I"):
    rb = Buffer(COUNT * 4, HEAP_READBACK)
    buffer.copy_to(rb)
    return struct.unpack("{0}{1}".format(COUNT, code), rb.readback())


def numba_cuda():
    """numba.cuda when it wraps and copies device memory (kernels need the toolkit; these don't)."""
    try:
        from numba import cuda as numba_cuda

        probe = Buffer(64, shared=True)
        numba_cuda.as_cuda_array(probe).copy_to_host()
        return numba_cuda
    except Exception:
        return None


def cupy_module():
    try:
        import cupy

        cupy.cuda.runtime.getDeviceCount()
        return cupy
    except Exception:
        return None


def torch_cuda():
    try:
        import torch

        return torch if torch.cuda.is_available() else None
    except Exception:
        return None


@unittest.skipIf(WHY_NOT, WHY_NOT)
class CudaDriverTests(unittest.TestCase):
    """The CUDA driver alone (cuMemcpy) as the other side."""

    def test_cuda_reads_what_a_shader_wrote(self):
        buffer = shared()
        memory = buffer.cuda()
        self.assertIs(buffer.cuda(), memory)
        self.assertEqual((memory.size, memory.device_id), (COUNT * 4, buffer.__dlpack_device__()[1]))
        self.assertNotEqual(memory.ptr, 0)
        run(FILL, buffer)
        self.assertEqual(struct.unpack("{0}I".format(COUNT), memory.read()), FILLED)
        # again through the same mapping: nothing was snapshotted
        run(DOUBLE, buffer)
        self.assertEqual(struct.unpack("4I", memory.read(16, 8)), tuple(v * 2 for v in FILLED[2:6]))

    def test_a_shader_reads_what_cuda_wrote(self):
        buffer = shared()
        buffer.cuda().write(struct.pack("{0}I".format(COUNT), *range(COUNT)))
        run(DOUBLE, buffer)
        self.assertEqual(words(buffer), tuple(i * 2 for i in range(COUNT)))
        buffer.cuda().write(struct.pack("2I", 500, 600), 8)
        self.assertEqual(words(buffer)[:4], (0, 2, 500, 600))

    def test_cuda_array_interface(self):
        buffer = shared()
        memory = buffer.cuda()
        self.assertEqual(buffer.__cuda_array_interface__, {"shape": (COUNT * 4,), "typestr": "|u1", "data": (memory.ptr, False), "version": 3, "strides": None})
        view = buffer.as_dlpack("float32", (4, 8), offset=16)
        self.assertEqual(view.__cuda_array_interface__, {"shape": (4, 8), "typestr": "<f4", "data": (memory.ptr + 16, False), "version": 3, "strides": None})
        self.assertEqual(memory.view("uint16").__cuda_array_interface__["shape"], (COUNT * 2,))
        self.assertEqual(memory.view("bool", 3).__cuda_array_interface__["typestr"], "|b1")
        self.assertRaises(ValueError, memory.view, "float32", (COUNT + 1,))
        self.assertRaises(ValueError, memory.view, "float32", None, COUNT * 4 + 4)

    def test_only_shared_buffers_are_cuda_arrays(self):
        plain = Buffer(64)
        self.assertFalse(hasattr(plain, "__cuda_array_interface__"))
        self.assertRaises(ValueError, plain.cuda)
        self.assertEqual(Buffer(64, HEAP_UPLOAD).__dlpack_device__(), (1, 0))
        buffer = shared()
        self.assertTrue(hasattr(buffer, "__cuda_array_interface__"))
        self.assertRaises(ValueError, buffer.view(0, 64).cuda)

    def test_dlpack_tensor_is_the_cuda_mapping(self):
        buffer = shared(R32_FLOAT)
        memory = buffer.cuda()
        self.assertEqual(buffer.__dlpack_device__(), (2, memory.device_id))
        for versioned in (False, True):
            view = buffer.as_dlpack("float32", (4, 16))
            capsule = view.__dlpack__(max_version=(1, 0)) if versioned else view.__dlpack__()
            tensor = _dlpack.Imported(capsule, cuda=True)
            try:
                self.assertTrue(tensor.on_cuda)
                self.assertIsNone(tensor.memory)
                self.assertEqual((tensor.address, tensor.device_id), (memory.ptr, memory.device_id))
                self.assertEqual((tensor.shape, tensor.code, tensor.bits, tensor.nbytes), ((4, 16), 2, 32, COUNT * 4))
            finally:
                tensor.close()
        offset = _dlpack.Imported(buffer.as_dlpack("uint8", offset=24).__dlpack__(), cuda=True)
        self.assertEqual((offset.address, offset.shape), (memory.ptr + 24, (COUNT * 4 - 24,)))
        offset.close()
        # CPU consumers are told where the memory is, and refuse it
        self.assertRaises(BufferError, _dlpack.Imported, buffer)
        self.assertRaises(BufferError, buffer.__dlpack__, dl_device=(1, 0))
        self.assertRaises(BufferError, buffer.__dlpack__, copy=True)
        self.assertEqual(memory._mapping.users.value, 0)

    def test_tensors_keep_the_buffer_and_the_mapping(self):
        buffer = shared()
        run(FILL, buffer)
        before = _dlpack.live()
        capsule = buffer.__dlpack__(max_version=(1, 0))
        tensor = _dlpack.Imported(capsule, cuda=True)
        mapping = buffer.cuda()._mapping
        self.assertEqual((_dlpack.live(), mapping.users.value), (before + 1, 1))
        del buffer, capsule
        gc.collect()
        self.assertGreaterEqual(cuda.pending(), 1)  # closed, but the tensor still uses it
        self.assertIsNotNone(mapping.external)
        # the device memory is still there, at the tensor's address
        out = ctypes.create_string_buffer(16)
        with cuda._Current(mapping.context) as driver:
            driver.check(driver.cuMemcpyDtoH(out, tensor.address, 16), "cuMemcpyDtoH")
        self.assertEqual(struct.unpack("4I", out.raw), FILLED[:4])
        tensor.close()
        self.assertEqual((_dlpack.live(), mapping.users.value), (before, 0))
        cuda.pending()
        self.assertIsNone(mapping.external)

    def test_an_unconsumed_capsule_releases_everything(self):
        buffer = shared()
        before = _dlpack.live()
        capsule = buffer.__dlpack__()
        self.assertEqual(_dlpack.live(), before + 1)
        del capsule
        gc.collect()
        self.assertEqual((_dlpack.live(), buffer.cuda()._mapping.users.value), (before, 0))

    def test_closing_and_mapping_again(self):
        buffer = shared()
        run(FILL, buffer)
        first = buffer.cuda()
        first.close()
        self.assertTrue(first.closed)
        self.assertRaises(ValueError, first.read)
        first.close()
        again = buffer.cuda()
        self.assertIsNot(again, first)
        self.assertEqual(struct.unpack("2I", again.read(8)), FILLED[:2])
        with cuda.map(shared()) as memory:
            memory.synchronize()
        self.assertTrue(memory.closed)

    def test_the_mapping_keeps_the_buffer(self):
        buffer = shared()
        run(FILL, buffer)
        memory = buffer.cuda()
        del buffer
        gc.collect()
        spare = [shared() for _ in range(8)]
        self.assertEqual(struct.unpack("{0}I".format(COUNT), memory.read()), FILLED)
        del spare

    def test_from_dlpack_copies_a_cuda_tensor_on_the_gpu(self):
        source = shared()
        run(FILL, source)
        copy = compushady.from_dlpack(source.as_dlpack("uint32"), format=R32_UINT)
        self.assertTrue(copy.shared)
        self.assertNotEqual(copy.cuda().ptr, source.cuda().ptr)
        self.assertEqual(words(copy), FILLED)
        run(DOUBLE, copy)
        self.assertEqual(words(source), FILLED)
        self.assertRaises(ValueError, compushady.from_dlpack, source, HEAP_UPLOAD)


@unittest.skipIf(WHY_NOT, WHY_NOT)
class FrameworkTests(unittest.TestCase):
    """CUDA frameworks, each skipped where it is not installed with CUDA support."""

    def test_numba(self):
        numba_cuda_module = numba_cuda()
        if numba_cuda_module is None or numpy is None:
            self.skipTest("numba.cuda does not wrap device memory here")
        buffer = shared()
        run(FILL, buffer)
        array = numba_cuda_module.as_cuda_array(buffer.as_dlpack("uint32"))
        self.assertEqual(array.device_ctypes_pointer.value, buffer.cuda().ptr)
        self.assertEqual(tuple(array.copy_to_host()), FILLED)
        # and the reverse: Numba writes, the shader reads
        array.copy_to_device(numpy.arange(COUNT, dtype=numpy.uint32))
        numba_cuda_module.synchronize()
        run(DOUBLE, buffer)
        self.assertEqual(words(buffer), tuple(i * 2 for i in range(COUNT)))
        self.assertEqual(tuple(array.copy_to_host()), tuple(i * 2 for i in range(COUNT)))
        # the array keeps the buffer
        del buffer
        gc.collect()
        self.assertEqual(int(array.copy_to_host()[1]), 2)

    def test_cupy(self):
        cupy = cupy_module()
        if cupy is None:
            self.skipTest("no CuPy")
        buffer = shared(R32_FLOAT)
        buffer.cuda().write(struct.pack("{0}f".format(COUNT), *range(COUNT)))
        run(HALVE, buffer)
        for array in (cupy.asarray(buffer.as_dlpack("float32")), cupy.from_dlpack(buffer.as_dlpack("float32"))):
            self.assertEqual(array.data.ptr, buffer.cuda().ptr)
            self.assertEqual(array.shape, (COUNT,))
            self.assertEqual(cupy.asnumpy(array).tolist(), [i * 0.5 for i in range(COUNT)])
        # and the reverse: CuPy writes in place, the shader reads. set() and asarray() are plain
        # copies: arithmetic would have CuPy compile a kernel, which needs the CUDA toolkit
        array.set(cupy.asnumpy(array) + 10)
        cupy.cuda.Stream.null.synchronize()
        run(HALVE, buffer)
        self.assertEqual(words(buffer, "f"), tuple((i * 0.5 + 10) * 0.5 for i in range(COUNT)))
        # a CuPy array of its own becomes a buffer with one GPU copy
        import numpy as host

        copy = compushady.from_dlpack(cupy.asarray(host.arange(COUNT, dtype=host.uint32)), format=R32_UINT)
        self.assertEqual(words(copy), tuple(range(COUNT)))

    def test_torch(self):
        torch = torch_cuda()
        if torch is None:
            self.skipTest("no PyTorch with CUDA")
        buffer = shared(R32_FLOAT)
        buffer.cuda().write(struct.pack("{0}f".format(COUNT), *range(COUNT)))
        run(HALVE, buffer)
        tensor = torch.from_dlpack(buffer.as_dlpack("float32", (4, COUNT // 4)))
        self.assertEqual((tensor.device.type, tuple(tensor.shape), tensor.dtype), ("cuda", (4, COUNT // 4), torch.float32))
        self.assertEqual(tensor.data_ptr(), buffer.cuda().ptr)
        self.assertEqual(tensor.flatten().tolist(), [i * 0.5 for i in range(COUNT)])
        through_interface = torch.as_tensor(buffer.as_dlpack("float32"), device="cuda")
        self.assertEqual(through_interface.data_ptr(), buffer.cuda().ptr)
        # and the reverse: PyTorch writes in place, the shader reads
        tensor.add_(10)
        torch.cuda.synchronize()
        run(HALVE, buffer)
        self.assertEqual(words(buffer, "f"), tuple((i * 0.5 + 10) * 0.5 for i in range(COUNT)))
        # the tensor keeps the buffer and its mapping
        del buffer, through_interface
        gc.collect()
        self.assertEqual(tensor[0, 1].item(), 5.25)
        # a tensor of PyTorch's own becomes a buffer with one GPU copy
        copy = compushady.from_dlpack(torch.arange(COUNT, dtype=torch.int32, device="cuda"), format=R32_UINT)
        self.assertEqual(words(copy), tuple(range(COUNT)))


class NoCudaTests(unittest.TestCase):
    def test_the_module_imports_without_cuda(self):
        self.assertIn(cuda.available(), (True, False))
        if not compushady.get_current_device().has_shared_memory:
            self.assertRaises(NotImplementedError, Buffer, 64, shared=True)


if __name__ == "__main__":
    unittest.main()
