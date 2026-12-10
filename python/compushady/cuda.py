"""CUDA over shared buffers: no copy between compushady and CuPy, PyTorch, Numba and the like.

A buffer created with ``shared=True`` exports its GPU memory (``Buffer.export_shared``); this
module imports it into CUDA (``cuImportExternalMemory``) and shows the mapping as
``__cuda_array_interface__`` and as DLPack tensors on a ``kDLCUDA`` device. It needs nothing
but the NVIDIA driver: the CUDA driver library (``nvcuda.dll``, ``libcuda.so.1``) is loaded
with ctypes on first use, and the mapping lives in the device's primary context, the one the
CUDA frameworks use. No CUDA toolkit, CuPy or PyTorch is required or imported.

Neither side sees the other's pending work. compushady's blocking calls are done when they
return, and ``__dlpack__`` and ``__cuda_array_interface__`` wait for the device to be idle
before they hand the memory out (so does ``CudaMemory.synchronize``, which also waits for
CUDA); after writing with a CUDA framework, synchronize its stream before reading the buffer
with compushady.
"""

import ctypes
import sys
import os
import threading

from . import _native
from . import _dlpack

_vp = ctypes.c_void_p
_u64 = ctypes.c_uint64

kDLCUDA = 2

# CUexternalMemoryHandleType of each SharedMemory.handle_type
_HANDLE_TYPES = {
    _native.SHARED_HANDLE_OPAQUE_FD: 1,
    _native.SHARED_HANDLE_OPAQUE_WIN32: 2,
    _native.SHARED_HANDLE_D3D12_RESOURCE: 5,
}
_CUDA_EXTERNAL_MEMORY_DEDICATED = 1

_TYPESTR = {0: "i", 1: "u", 2: "f", 5: "c", 6: "b"}  # DLDataTypeCode -> array interface kind


class CudaError(RuntimeError):
    """CUDA is missing or refused a call."""


class _Win32Handle(ctypes.Structure):
    _fields_ = [("handle", _vp), ("name", _vp)]


class _Handle(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", _Win32Handle), ("nvSciBufObject", _vp)]


class _ExternalMemoryHandleDesc(ctypes.Structure):
    """CUDA_EXTERNAL_MEMORY_HANDLE_DESC"""

    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _Handle),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _ExternalMemoryBufferDesc(ctypes.Structure):
    """CUDA_EXTERNAL_MEMORY_BUFFER_DESC"""

    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


_lock = threading.RLock()
_driver = None
_driver_error = None
_contexts = {}  # CUDA device ordinal -> its primary context, retained for the process
_pending = []  # mappings closed while DLPack tensors still used them


def _load():
    names = []
    if os.environ.get("COMPUSHADY_CUDA_LIB"):
        names.append(os.environ["COMPUSHADY_CUDA_LIB"])
    if sys.platform == "win32":
        names.append("nvcuda.dll")
        loader = ctypes.WinDLL
    else:
        names.extend(["libcuda.so.1", "libcuda.so"])
        loader = ctypes.CDLL
    errors = []
    for name in names:
        try:
            return loader(name)
        except OSError as e:
            errors.append("{0}: {1}".format(name, e))
    raise CudaError("unable to load the CUDA driver library ({0})".format("; ".join(errors)))


class _Driver(object):
    """The entry points of the CUDA driver API this module calls."""

    _SIGNATURES = {
        "cuInit": [ctypes.c_uint],
        "cuDeviceGetCount": [ctypes.POINTER(ctypes.c_int)],
        "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        "cuDeviceGetName": [ctypes.c_char_p, ctypes.c_int, ctypes.c_int],
        "cuDevicePrimaryCtxRetain": [ctypes.POINTER(_vp), ctypes.c_int],
        "cuCtxGetCurrent": [ctypes.POINTER(_vp)],
        "cuCtxGetDevice": [ctypes.POINTER(ctypes.c_int)],
        "cuCtxPushCurrent": [_vp],
        "cuCtxPopCurrent": [ctypes.POINTER(_vp)],
        "cuCtxSynchronize": [],
        "cuImportExternalMemory": [ctypes.POINTER(_vp), ctypes.POINTER(_ExternalMemoryHandleDesc)],
        "cuExternalMemoryGetMappedBuffer": [ctypes.POINTER(_u64), _vp, ctypes.POINTER(_ExternalMemoryBufferDesc)],
        "cuDestroyExternalMemory": [_vp],
        "cuMemcpyDtoH": [_vp, _u64, ctypes.c_size_t],
        "cuMemcpyHtoD": [_u64, _vp, ctypes.c_size_t],
        "cuMemcpyDtoD": [_u64, _u64, ctypes.c_size_t],
        "cuGetErrorName": [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
    }

    _V2 = ("cuCtxPushCurrent", "cuCtxPopCurrent", "cuMemcpyDtoH", "cuMemcpyHtoD", "cuMemcpyDtoD")

    def __init__(self):
        lib = _load()
        for name, argtypes in self._SIGNATURES.items():
            # cuda.h renames these to their current ABI (64-bit device pointers, contexts per
            # thread); other *_v2 exports of the library are different functions
            exported = name + "_v2" if name in self._V2 else name
            function = getattr(lib, exported, None)
            if function is None:
                raise CudaError("the CUDA driver library has no {0} (a driver older than CUDA 10?)".format(name))
            function.argtypes = argtypes
            function.restype = ctypes.c_int
            setattr(self, name, function)
        self.check(self.cuInit(0), "cuInit")

    def check(self, code, what):
        if code != 0:
            name = ctypes.c_char_p()
            self.cuGetErrorName(code, ctypes.byref(name))
            raise CudaError("{0} failed: {1} ({2})".format(what, (name.value or b"unknown error").decode("ascii", "replace"), code))


def _cuda():
    global _driver, _driver_error
    with _lock:
        if _driver is None:
            if _driver_error is not None:
                raise CudaError(_driver_error)
            try:
                _driver = _Driver()
            except CudaError as e:
                _driver_error = str(e)
                raise
        return _driver


def available():
    """Whether the CUDA driver library is there and initialises (an NVIDIA GPU and its driver)."""
    try:
        _cuda()
        return True
    except CudaError:
        return False


def device_count():
    cuda = _cuda()
    count = ctypes.c_int()
    cuda.check(cuda.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
    return count.value


def device_name(ordinal):
    cuda = _cuda()
    device = ctypes.c_int()
    cuda.check(cuda.cuDeviceGet(ctypes.byref(device), ordinal), "cuDeviceGet")
    name = ctypes.create_string_buffer(256)
    cuda.check(cuda.cuDeviceGetName(name, len(name), device), "cuDeviceGetName")
    return name.value.decode("utf8", "replace")


def _ordinal_of(resource):
    """The CUDA device a compushady resource lives on: the only one, or the one of its name."""
    count = device_count()
    if count == 0:
        raise CudaError("CUDA has no device")
    if count > 1:
        name = getattr(getattr(resource, "_device", None), "name", None)
        for ordinal in range(count):
            if name and device_name(ordinal) in name:
                return ordinal
    return 0


def _context(ordinal):
    """The primary context of a CUDA device: the one the CUDA frameworks use, kept for good."""
    cuda = _cuda()
    with _lock:
        if ordinal not in _contexts:
            device = ctypes.c_int()
            cuda.check(cuda.cuDeviceGet(ctypes.byref(device), ordinal), "cuDeviceGet")
            context = _vp()
            cuda.check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device), "cuDevicePrimaryCtxRetain")
            _contexts[ordinal] = context.value
        return _contexts[ordinal]


class _Current(object):
    """``with _Current(context):`` runs CUDA calls in ``context`` and puts back what the thread
    had (another context of a framework, or none)."""

    def __init__(self, context):
        self.context = context

    def __enter__(self):
        cuda = _cuda()
        cuda.check(cuda.cuCtxPushCurrent(self.context), "cuCtxPushCurrent")
        return cuda

    def __exit__(self, *exc):
        popped = _vp()
        _cuda().cuCtxPopCurrent(ctypes.byref(popped))


class _Mapping(object):
    """What must outlive every user of the device pointer: CUDA's external memory object, the
    native buffer and the count of DLPack tensors (which the native deleters decrement)."""

    def __init__(self, resource, context, external):
        self.resource = resource
        self.context = context
        self.external = external
        self.users = ctypes.c_int64(0)

    def release(self):
        """Unmap now, or once the tensors made from it are gone (checked at later calls)."""
        with _lock:
            if self not in _pending:
                _pending.append(self)
        _sweep()

    def _destroy(self):
        external, self.external = self.external, None
        if external:
            try:
                with _Current(self.context) as cuda:
                    cuda.cuDestroyExternalMemory(external)
            except Exception:  # interpreter shutdown, or the context is gone
                pass
        self.resource = None


def _sweep():
    with _lock:
        idle = [m for m in _pending if m.users.value <= 0]
        for mapping in idle:
            _pending.remove(mapping)
    for mapping in idle:
        mapping._destroy()


def pending():
    """How many closed mappings wait for DLPack tensors that still use them."""
    _sweep()
    with _lock:
        return len(_pending)


def _typestr(code, bits):
    kind = _TYPESTR.get(code)
    if kind is None:
        raise ValueError("no __cuda_array_interface__ typestr for DLPack type code {0}".format(code))
    return "{0}{1}{2}".format("|" if bits == 8 else "<", kind, bits // 8)


class CudaMemory(object):
    """The device memory of a shared buffer, mapped into CUDA: ``ptr`` (a CUDA device pointer
    in the primary context of CUDA device ``device_id``) and ``size`` bytes.

    It is a flat uint8 array for anything that takes ``__cuda_array_interface__``
    (``cupy.asarray``, ``numba.cuda.as_cuda_array``, ``torch.as_tensor``) or DLPack
    (``from_dlpack``); ``view()`` gives it a dtype and a shape. The mapping keeps the buffer
    alive, and so does every array and tensor made from it. ``close()`` unmaps (or the object's
    end does): only once no ``__cuda_array_interface__`` consumer uses ``ptr``; DLPack tensors
    are counted, and the unmapping waits for them."""

    def __init__(self, resource, cuda_device=None):
        self._mapping = None
        self.ptr = 0
        self.size = resource.size
        self.device_id = _ordinal_of(resource) if cuda_device is None else int(cuda_device)
        context = _context(self.device_id)
        _sweep()
        shared = resource.export_shared()
        try:
            if shared.handle_type not in _HANDLE_TYPES:
                raise CudaError("CUDA imports no shared memory of handle type {0:#x}".format(shared.handle_type))
            desc = _ExternalMemoryHandleDesc()
            desc.type = _HANDLE_TYPES[shared.handle_type]
            if shared.handle_type == _native.SHARED_HANDLE_OPAQUE_FD:
                desc.handle.fd = shared.handle
            else:
                desc.handle.win32.handle = shared.handle
            desc.size = shared.size
            desc.flags = _CUDA_EXTERNAL_MEMORY_DEDICATED if shared.dedicated else 0
            with _Current(context) as cuda:
                external = _vp()
                cuda.check(cuda.cuImportExternalMemory(ctypes.byref(external), ctypes.byref(desc)), "cuImportExternalMemory")
                if shared.handle_type == _native.SHARED_HANDLE_OPAQUE_FD:
                    shared.detach()  # the file descriptor is CUDA's now
                mapping = _Mapping(resource, context, external.value)
                window = _ExternalMemoryBufferDesc()
                window.offset = shared.offset
                window.size = self.size
                pointer = _u64()
                code = cuda.cuExternalMemoryGetMappedBuffer(ctypes.byref(pointer), external, ctypes.byref(window))
                if code != 0:
                    mapping._destroy()
                    cuda.check(code, "cuExternalMemoryGetMappedBuffer")
        finally:
            shared.close()  # CUDA has its own reference to the memory
        self._mapping = mapping
        self.ptr = pointer.value

    @property
    def closed(self):
        return self._mapping is None

    def close(self):
        mapping, self._mapping, self.ptr = self._mapping, None, 0
        if mapping is not None:
            mapping.release()

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _live(self):
        if self._mapping is None:
            raise ValueError("the CUDA mapping was closed")
        return self._mapping

    def synchronize(self):
        """Wait for the compushady device's submitted work and for CUDA's (every stream of the
        context): after it, each side reads what the other wrote."""
        mapping = self._live()
        device = getattr(mapping.resource, "_device", None)
        if device is not None:
            device.wait_idle()
        with _Current(mapping.context) as cuda:
            cuda.check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def _wait_idle(self):
        device = getattr(self._live().resource, "_device", None)
        if device is not None:
            device.wait_idle()

    def _range(self, size, offset):
        if size is None:
            size = self.size - offset
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("{0} bytes at offset {1} do not fit the {2} bytes of the buffer".format(size, offset, self.size))
        return size

    def read(self, size=None, offset=0):
        """``size`` bytes at ``offset``, copied to the host by CUDA (``cuMemcpyDtoH``)."""
        size = self._range(size, offset)
        self._wait_idle()
        out = ctypes.create_string_buffer(size)
        with _Current(self._live().context) as cuda:
            cuda.check(cuda.cuMemcpyDtoH(out, self.ptr + offset, size), "cuMemcpyDtoH")
        return out.raw

    def write(self, data, offset=0):
        """Copy host bytes into the buffer at ``offset`` with CUDA (``cuMemcpyHtoD``)."""
        data = bytes(data)
        self._range(len(data), offset)
        self._wait_idle()
        with _Current(self._live().context) as cuda:
            cuda.check(cuda.cuMemcpyHtoD(self.ptr + offset, data, len(data)), "cuMemcpyHtoD")

    def copy_from(self, ptr, size, offset=0):
        """Copy ``size`` bytes from the CUDA device pointer ``ptr`` (same context) to the buffer
        at ``offset``, on the GPU (``cuMemcpyDtoD``), after the context's pending work."""
        self._range(size, offset)
        self._wait_idle()
        with _Current(self._live().context) as cuda:
            cuda.check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")
            cuda.check(cuda.cuMemcpyDtoD(self.ptr + offset, ptr, size), "cuMemcpyDtoD")

    def view(self, dtype="uint8", shape=None, offset=0):
        """The memory as elements of ``dtype`` (a name such as "float32", or a numpy, cupy or
        torch dtype) in ``shape`` (None: one dimension, as many whole elements as fit after
        ``offset``): an object with ``__cuda_array_interface__`` and ``__dlpack__``."""
        return CudaView(self, dtype, shape, offset)

    @property
    def __cuda_array_interface__(self):
        return self.view().__cuda_array_interface__

    def __dlpack__(self, **kwargs):
        return self.view().__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return (kDLCUDA, self.device_id)


class CudaView(object):
    """A ``CudaMemory`` with a dtype, a shape and an offset. It keeps the mapping alive."""

    def __init__(self, memory, dtype="uint8", shape=None, offset=0):
        self.memory = memory
        self.dtype = dtype
        self._code, self._bits = _dlpack.dtype_of(dtype)
        itemsize = self._bits // 8
        if offset < 0 or offset > memory.size:
            raise ValueError("offset {0} is outside the {1} bytes of the buffer".format(offset, memory.size))
        if shape is None:
            shape = ((memory.size - offset) // itemsize,)
        elif isinstance(shape, int):
            shape = (shape,)
        shape = tuple(int(extent) for extent in shape)
        count = 1
        for extent in shape:
            if extent < 0:
                raise ValueError("negative dimension: {0}".format(extent))
            count *= extent
        if offset + count * itemsize > memory.size:
            raise ValueError("{0} bytes at offset {1} do not fit the {2} bytes of the buffer".format(count * itemsize, offset, memory.size))
        self.shape = shape
        self.offset = offset

    @property
    def __cuda_array_interface__(self):
        memory = self.memory
        memory._wait_idle()
        return {
            "shape": self.shape,
            "typestr": _typestr(self._code, self._bits),
            "data": (memory.ptr + self.offset, False),
            "version": 3,
            "strides": None,
        }

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """A capsule on (kDLCUDA, device). ``stream``: CUDA has no pending work of this module's
        on the memory, and compushady's is waited for here, whatever the stream (-1: no wait)."""
        memory = self.memory
        mapping = memory._live()
        if dl_device is not None and (int(dl_device[0]), int(dl_device[1])) != (kDLCUDA, memory.device_id):
            raise BufferError("the buffer is CUDA memory of device {0}: it is not exported to another device".format(memory.device_id))
        if copy:
            raise BufferError("the buffer's own memory is exported: there is no copy to give")
        if stream != -1:
            memory._wait_idle()
        versioned = max_version is not None and max_version[0] >= 1
        return _dlpack.export_device(mapping.resource, memory.ptr, (kDLCUDA, memory.device_id), mapping.users, self._code, self._bits, self.shape, self.offset, versioned)

    def __dlpack_device__(self):
        return (kDLCUDA, self.memory.device_id)


def map(buffer, cuda_device=None):
    """The ``CudaMemory`` of a shared buffer (``Buffer(size, shared=True)``), mapped once and
    kept by the buffer: as ``buffer.cuda()``. ``cuda_device``: the CUDA ordinal of the buffer's
    GPU, when there are several and their names do not tell."""
    return buffer.cuda(cuda_device)
