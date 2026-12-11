"""Shared buffers in CUDA (NVIDIA) or HIP (AMD, ROCm): the driver, then Numba, CuPy and PyTorch
where they are installed with CUDA or ROCm support, read what compute shaders wrote and write
what shaders read, at the same device address (no copy)."""
import ctypes
import gc
import os
import struct
import subprocess
import sys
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


VENDOR = None  # "cuda" or "hip": what maps the shared buffers of the current device


def device_memory_maps():
    """Whether CUDA or HIP maps a shared buffer of the current device (None), or why not."""
    global VENDOR
    if not compushady.get_current_device().has_shared_memory:
        return "the device shares no memory"
    try:
        with Buffer(64, shared=True).device_memory() as memory:
            VENDOR = memory.vendor
    except cuda.CudaError as e:
        return "neither CUDA nor HIP imports this device's memory: {0}".format(e)
    return None


WHY_NOT = device_memory_maps()
DL_DEVICE_TYPE = {"cuda": 2, "hip": 10}.get(VENDOR)  # kDLCUDA, kDLROCM


def open_files():
    """How many file descriptors the process holds (Linux), or None."""
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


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
    """The driver alone (cuMemcpy, hipMemcpy) as the other side."""

    def test_cuda_reads_what_a_shader_wrote(self):
        buffer = shared()
        memory = buffer.device_memory()
        self.assertIs(buffer.device_memory(), memory)
        self.assertEqual(memory.vendor, {0x10DE: "cuda", 0x1002: "hip"}.get(compushady.get_current_device().vendor_id, memory.vendor))
        self.assertTrue(cuda.available(memory.vendor))
        self.assertLess(memory.device_id, cuda.device_count(memory.vendor))
        self.assertTrue(cuda.device_name(memory.device_id, memory.vendor))
        self.assertEqual((memory.size, memory.device_id), (COUNT * 4, buffer.__dlpack_device__()[1]))
        self.assertNotEqual(memory.ptr, 0)
        run(FILL, buffer)
        self.assertEqual(struct.unpack("{0}I".format(COUNT), memory.read()), FILLED)
        # again through the same mapping: nothing was snapshotted
        run(DOUBLE, buffer)
        self.assertEqual(struct.unpack("4I", memory.read(16, 8)), tuple(v * 2 for v in FILLED[2:6]))

    def test_a_shader_reads_what_cuda_wrote(self):
        buffer = shared()
        buffer.device_memory().write(struct.pack("{0}I".format(COUNT), *range(COUNT)))
        run(DOUBLE, buffer)
        self.assertEqual(words(buffer), tuple(i * 2 for i in range(COUNT)))
        buffer.device_memory().write(struct.pack("2I", 500, 600), 8)
        self.assertEqual(words(buffer)[:4], (0, 2, 500, 600))

    def test_cuda_array_interface(self):
        buffer = shared()
        memory = buffer.device_memory()
        self.assertEqual(buffer.__cuda_array_interface__, {"shape": (COUNT * 4,), "typestr": "|u1", "data": (memory.ptr, False), "version": 3, "strides": None})
        view = buffer.dlpack("float32", (4, 8), offset=16)
        self.assertEqual(view.__cuda_array_interface__, {"shape": (4, 8), "typestr": "<f4", "data": (memory.ptr + 16, False), "version": 3, "strides": None})
        self.assertEqual(memory.view("uint16").__cuda_array_interface__["shape"], (COUNT * 2,))
        self.assertEqual(memory.view("bool", 3).__cuda_array_interface__["typestr"], "|b1")
        self.assertRaises(ValueError, memory.view, "float32", (COUNT + 1,))
        self.assertRaises(ValueError, memory.view, "float32", None, COUNT * 4 + 4)

    def test_only_shared_buffers_are_cuda_arrays(self):
        plain = Buffer(64)
        self.assertFalse(hasattr(plain, "__cuda_array_interface__"))
        self.assertRaises(ValueError, plain.device_memory)
        self.assertEqual(Buffer(64, HEAP_UPLOAD).__dlpack_device__(), (1, 0))
        buffer = shared()
        self.assertTrue(hasattr(buffer, "__cuda_array_interface__"))
        self.assertRaises(ValueError, buffer.view(0, 64).device_memory)

    def test_dlpack_tensor_is_the_cuda_mapping(self):
        buffer = shared(R32_FLOAT)
        memory = buffer.device_memory()
        self.assertEqual(buffer.__dlpack_device__(), (DL_DEVICE_TYPE, memory.device_id))
        self.assertEqual(memory.__dlpack_device__(), buffer.dlpack("float32").__dlpack_device__())
        for versioned in (False, True):
            view = buffer.dlpack("float32", (4, 16))
            capsule = view.__dlpack__(max_version=(1, 0)) if versioned else view.__dlpack__()
            tensor = _dlpack.Imported(capsule, gpu=True)
            try:
                self.assertEqual(tensor.vendor, VENDOR)
                self.assertIsNone(tensor.memory)
                self.assertEqual((tensor.address, tensor.device_id), (memory.ptr, memory.device_id))
                self.assertEqual((tensor.shape, tensor.code, tensor.bits, tensor.nbytes), ((4, 16), 2, 32, COUNT * 4))
            finally:
                tensor.close()
        offset = _dlpack.Imported(buffer.dlpack("uint8", offset=24).__dlpack__(), gpu=True)
        self.assertEqual((offset.address, offset.shape), (memory.ptr + 24, (COUNT * 4 - 24,)))
        offset.close()
        # CPU consumers are told where the memory is, and refuse it
        self.assertRaises(BufferError, _dlpack.Imported, buffer)
        self.assertRaises(BufferError, buffer.__dlpack__, dl_device=(1, 0))
        # nor is it handed out as the other vendor's memory
        self.assertRaises(BufferError, buffer.__dlpack__, dl_device=(12 - DL_DEVICE_TYPE, memory.device_id))
        buffer.__dlpack__(dl_device=(DL_DEVICE_TYPE, memory.device_id))
        self.assertRaises(BufferError, buffer.__dlpack__, copy=True)
        self.assertEqual(memory._mapping.users.value, 0)

    def test_tensors_keep_the_buffer_and_the_mapping(self):
        buffer = shared()
        run(FILL, buffer)
        before = _dlpack.live()
        capsule = buffer.__dlpack__(max_version=(1, 0))
        tensor = _dlpack.Imported(capsule, gpu=True)
        mapping = buffer.device_memory()._mapping
        self.assertEqual((_dlpack.live(), mapping.users.value), (before + 1, 1))
        del buffer, capsule
        gc.collect()
        self.assertGreaterEqual(cuda.pending(), 1)  # closed, but the tensor still uses it
        self.assertIsNotNone(mapping.external)
        # the device memory is still there, at the tensor's address
        out = ctypes.create_string_buffer(16)
        with cuda._Current(mapping.driver, mapping.device_id) as driver:
            driver.to_host(out, tensor.address, 16)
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
        self.assertEqual((_dlpack.live(), buffer.device_memory()._mapping.users.value), (before, 0))

    def test_closing_and_mapping_again(self):
        buffer = shared()
        run(FILL, buffer)
        first = buffer.device_memory()
        first.close()
        self.assertTrue(first.closed)
        self.assertRaises(ValueError, first.read)
        first.close()
        again = buffer.device_memory()
        self.assertIsNot(again, first)
        self.assertEqual(struct.unpack("2I", again.read(8)), FILLED[:2])
        with cuda.map(shared()) as memory:
            memory.synchronize()
        self.assertTrue(memory.closed)

    def test_mapping_and_closing_many_times(self):
        buffer = shared()
        run(FILL, buffer)
        buffer.device_memory().close()
        gc.collect()
        files, live = open_files(), _dlpack.live()
        for i in range(200):
            memory = buffer.device_memory()
            if i % 50 == 0:
                self.assertEqual(struct.unpack("2I", memory.read(8)), FILLED[:2])
            if i % 2:
                capsule = memory.__dlpack__()  # closed first, unmapped when the capsule goes
                memory.close()
                del capsule
            else:
                memory.close()
            # buffers of their own, mapped and dropped whole
            other = shared()
            other.device_memory().write(b"\1\2\3\4")
            del other
        gc.collect()
        self.assertEqual((cuda.pending(), _dlpack.live()), (0, live))
        self.assertEqual(open_files(), files)
        # the buffer is as it was, for the shader and for a new mapping
        run(DOUBLE, buffer)
        self.assertEqual(struct.unpack("2I", buffer.device_memory().read(8)), tuple(v * 2 for v in FILLED[:2]))

    def test_a_refused_import_leaves_nothing_behind(self):
        buffer = shared()
        files = open_files()
        for _ in range(4):
            self.assertRaises(cuda.CudaError, cuda.CudaMemory, buffer.handle, 1000)
        self.assertEqual((cuda.pending(), open_files()), (0, files))
        self.assertRaises(cuda.CudaError, cuda.CudaMemory, buffer.handle, None, "hip" if VENDOR == "cuda" else "cuda")
        self.assertRaises(ValueError, cuda.CudaMemory, buffer.handle, None, "opencl")

    def test_the_mapping_keeps_the_buffer(self):
        buffer = shared()
        run(FILL, buffer)
        memory = buffer.device_memory()
        del buffer
        gc.collect()
        spare = [shared() for _ in range(8)]
        self.assertEqual(struct.unpack("{0}I".format(COUNT), memory.read()), FILLED)
        del spare

    def test_from_dlpack_copies_a_cuda_tensor_on_the_gpu(self):
        source = shared()
        run(FILL, source)
        copy = compushady.from_dlpack(source.dlpack("uint32"), format=R32_UINT)
        self.assertTrue(copy.shared)
        self.assertNotEqual(copy.device_memory().ptr, source.device_memory().ptr)
        self.assertEqual(words(copy), FILLED)
        run(DOUBLE, copy)
        self.assertEqual(words(source), FILLED)
        self.assertRaises(ValueError, compushady.from_dlpack, source, HEAP_UPLOAD)


@unittest.skipIf(WHY_NOT, WHY_NOT)
class FrameworkTests(unittest.TestCase):
    """CUDA frameworks, each skipped where it is not installed with CUDA (or ROCm) support."""

    def test_numba(self):
        numba_cuda_module = numba_cuda()
        if numba_cuda_module is None or numpy is None:
            self.skipTest("numba.cuda does not wrap device memory here")
        buffer = shared()
        run(FILL, buffer)
        array = numba_cuda_module.as_cuda_array(buffer.dlpack("uint32"))
        self.assertEqual(array.device_ctypes_pointer.value, buffer.device_memory().ptr)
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
        buffer.device_memory().write(struct.pack("{0}f".format(COUNT), *range(COUNT)))
        run(HALVE, buffer)
        for array in (cupy.asarray(buffer.dlpack("float32")), cupy.from_dlpack(buffer.dlpack("float32"))):
            self.assertEqual(array.data.ptr, buffer.device_memory().ptr)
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
            self.skipTest("no PyTorch with CUDA or ROCm")
        buffer = shared(R32_FLOAT)
        buffer.device_memory().write(struct.pack("{0}f".format(COUNT), *range(COUNT)))
        run(HALVE, buffer)
        tensor = torch.from_dlpack(buffer.dlpack("float32", (4, COUNT // 4)))
        self.assertEqual((tensor.device.type, tuple(tensor.shape), tensor.dtype), ("cuda", (4, COUNT // 4), torch.float32))
        self.assertEqual(tensor.data_ptr(), buffer.device_memory().ptr)
        self.assertEqual(tensor.flatten().tolist(), [i * 0.5 for i in range(COUNT)])
        through_interface = torch.as_tensor(buffer.dlpack("float32"), device="cuda")
        self.assertEqual(through_interface.data_ptr(), buffer.device_memory().ptr)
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
        own = torch.arange(COUNT, dtype=torch.int32, device="cuda")
        self.assertEqual(own.__dlpack_device__()[0], DL_DEVICE_TYPE)
        copy = compushady.from_dlpack(own, format=R32_UINT)
        self.assertEqual(words(copy), tuple(range(COUNT)))

    def test_torch_tensors_outlive_the_buffer(self):
        torch = torch_cuda()
        if torch is None:
            self.skipTest("no PyTorch with CUDA or ROCm")
        files = open_files()
        for i in range(20):
            buffer = shared(R32_FLOAT)
            buffer.device_memory().write(struct.pack("{0}f".format(COUNT), *range(COUNT)))
            run(HALVE, buffer)
            tensor = torch.from_dlpack(buffer.dlpack("float32"))
            buffer.device_memory().close()  # asked to unmap: not before the tensor is gone
            del buffer
            gc.collect()
            self.assertEqual(cuda.pending(), 1)
            tensor.mul_(4)
            self.assertEqual(tensor.tolist(), [i * 2.0 for i in range(COUNT)])
            del tensor
            gc.collect()
            self.assertEqual(cuda.pending(), 0)
        self.assertEqual(open_files(), files)


class NoCudaTests(unittest.TestCase):
    def test_the_module_imports_without_cuda(self):
        self.assertIn(cuda.available(), (True, False))
        self.assertEqual(cuda.available(), cuda.available("cuda") or cuda.available("hip"))
        self.assertRaises(ValueError, cuda.available, "opencl")

    def test_errors_name_the_library(self):
        for vendor, library in (("cuda", "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"), ("hip", "libamdhip64.so")):
            if cuda.available(vendor):
                continue
            with self.assertRaises(cuda.CudaError) as raised:
                cuda.device_count(vendor)
            if vendor == "cuda" or sys.platform.startswith("linux"):
                self.assertIn(library, str(raised.exception))
            self.assertIn("COMPUSHADY_{0}_LIB".format(vendor.upper()), str(raised.exception))

    def test_a_named_library_comes_first(self):
        script = (
            "import sys, compushady.cuda as c\n"
            "for v in ('cuda', 'hip'):\n"
            "    try: c.device_count(v)\n"
            "    except c.CudaError as e: assert 'no-such-library (COMPUSHADY_%s_LIB)' % v.upper() in str(e), e\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\n"
        )
        env = dict(os.environ, COMPUSHADY_CUDA_LIB="no-such-library", COMPUSHADY_HIP_LIB="no-such-library")
        done = subprocess.run([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(done.returncode, 0, done.stdout.decode("utf8", "replace"))

    def test_torch_is_not_imported(self):
        script = (
            "import sys, compushady, compushady.cuda as c\n"
            "from compushady import Buffer\n"
            "c.available('cuda'); c.available('hip')\n"
            "if compushady.get_current_device().has_shared_memory:\n"
            "    try: Buffer(64, shared=True).device_memory().read()\n"
            "    except c.CudaError: pass\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\n"
        )
        done = subprocess.run([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(done.returncode, 0, done.stdout.decode("utf8", "replace"))
        if not compushady.get_current_device().has_shared_memory:
            self.assertRaises(NotImplementedError, Buffer, 64, shared=True)


if __name__ == "__main__":
    unittest.main()
