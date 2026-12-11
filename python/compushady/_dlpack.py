"""DLPack interop: mapped buffers out and CPU tensors in, and the device memory of shared
buffers out as CUDA or ROCm tensors (see cuda.py).

The exported tensors are built and deleted by the native library (see dlpack.rs): no Python
code runs when a consumer drops one, so that can happen on any thread, at interpreter exit or
while an exception is being raised.
"""

import ctypes
import re

from . import _native

_lib = _native._lib
_vp = ctypes.c_void_p

kDLCPU = 1
kDLCUDA = 2
kDLCUDAHost = 3
kDLROCM = 10
kDLROCMHost = 11

# the API (the ``vendor`` of cuda.py) behind each device type of GPU tensors
_GPU_VENDORS = {kDLCUDA: "cuda", kDLROCM: "hip"}

_DEVICE_NAMES = {
    1: "cpu",
    2: "cuda",
    3: "cuda host",
    4: "opencl",
    7: "vulkan",
    8: "metal",
    9: "vpi",
    10: "rocm",
    11: "rocm host",
    12: "ext_dev",
    13: "cuda managed",
    14: "oneapi",
    15: "webgpu",
    16: "hexagon",
    17: "maia",
}

_VERSIONED, _READ_ONLY, _COPY = 1, 2, 4

# DLDataTypeCode
_CODES = {"int": 0, "uint": 1, "float": 2, "bfloat": 4, "complex": 5, "bool": 6}
_DTYPE = re.compile(r"^(bool|uint|int|float|bfloat|complex)(\d*)$")

_native._sig("compushady_resource_dlpack", [_vp, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_vp)])
_native._sig(
    "compushady_resource_dlpack_device",
    [_vp, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32]
    + [ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_vp)],
)
_native._sig("compushady_dlpack_live", [], ctypes.c_uint64)
_native._sig("compushady_dlpack_delete", [_vp, ctypes.c_uint32], None)
_native._sig("compushady_dlpack_capsule_name", [ctypes.c_uint32], _vp)
_native._sig("compushady_dlpack_python", [_vp, _vp], None)


# Indexing pythonapi (instead of attribute access) gives functions of our own: setting their
# argtypes does not change what other users of ctypes.pythonapi get.
def _python(name, argtypes, restype):
    f = ctypes.pythonapi[name]
    f.argtypes = argtypes
    f.restype = restype
    return f


_capsule_new = _python("PyCapsule_New", [_vp, _vp, _vp], ctypes.py_object)
_capsule_is_valid = _python("PyCapsule_IsValid", [ctypes.py_object, _vp], ctypes.c_int)
_capsule_get_pointer = _python("PyCapsule_GetPointer", [ctypes.py_object, _vp], _vp)
_capsule_set_name = _python("PyCapsule_SetName", [ctypes.py_object, _vp], ctypes.c_int)

# "dltensor", "dltensor_versioned", "used_dltensor", "used_dltensor_versioned": capsules keep
# the pointer, not the string, so the names are the native library's.
_NAMES = [_lib.compushady_dlpack_capsule_name(kind) for kind in range(4)]
_destructor = ctypes.cast(_lib.compushady_dlpack_capsule_destructor, _vp).value
_lib.compushady_dlpack_python(
    ctypes.cast(ctypes.pythonapi["PyCapsule_IsValid"], _vp),
    ctypes.cast(ctypes.pythonapi["PyCapsule_GetPointer"], _vp),
)


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", _vp),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", _vp), ("deleter", _vp)]


class _DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("manager_ctx", _vp),
        ("deleter", _vp),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


def live():
    """How many exported tensors no consumer has deleted yet (each keeps its buffer alive)."""
    return _lib.compushady_dlpack_live()


def dtype_of(dtype):
    """(DLPack type code, bits) of a dtype given by name ("float32", "uint8", "bool"...) or as
    anything with such a name: numpy dtypes and scalar types, torch dtypes."""
    name = getattr(dtype, "name", None) or getattr(dtype, "__name__", None) or str(dtype)
    match = _DTYPE.match(str(name).rsplit(".", 1)[-1])
    if match:
        kind, bits = match.group(1), match.group(2)
        bits = int(bits) if bits else {"bool": 8, "int": 64, "float": 64, "complex": 128}.get(kind, 0)
        if bits in {"bool": (8,), "int": (8, 16, 32, 64), "uint": (8, 16, 32, 64), "float": (16, 32, 64), "bfloat": (16,), "complex": (64, 128)}[kind]:
            return _CODES[kind], bits
    raise ValueError("unsupported DLPack dtype: {0!r}".format(dtype))


def _device_name(device_type):
    return _DEVICE_NAMES.get(device_type, "device type {0}".format(device_type))


def export(resource, code, bits, shape, offset, readonly, stream=None, max_version=None, dl_device=None, copy=None):
    """The PyCapsule of ``__dlpack__`` for the mapped memory of the native ``resource``."""
    if stream is not None:
        raise BufferError("compushady buffers are exported as CPU memory: stream must be None")
    if dl_device is not None and (int(dl_device[0]), int(dl_device[1])) != (kDLCPU, 0):
        raise BufferError("compushady buffers are exported as CPU memory, not to {0}".format(_device_name(int(dl_device[0]))))
    versioned = max_version is not None and max_version[0] >= 1
    flags = _VERSIONED if versioned else 0
    if readonly:
        if versioned or copy:
            flags |= _READ_ONLY
        elif copy is None:
            # a DLManagedTensor cannot say read-only, and D3D12 forbids writing readback memory
            copy = True
        else:
            raise BufferError("a readback buffer is read-only, which only DLPack 1.0 consumers (max_version) understand: allow a copy")
    if copy:
        flags |= _COPY
    if offset < 0:
        raise ValueError("negative offset")
    if shape is None:
        shape = (max(resource.size - offset, 0) // (bits // 8),)
    elif isinstance(shape, int):
        shape = (shape,)
    dims = (ctypes.c_int64 * len(shape))(*shape)
    managed = _vp()
    _native._check(_lib.compushady_resource_dlpack(resource, offset, code, bits, dims, len(shape), flags, ctypes.byref(managed)))
    try:
        return _capsule_new(managed, _NAMES[1 if versioned else 0], _destructor)
    except BaseException:
        _lib.compushady_dlpack_delete(managed, 1 if versioned else 0)
        raise


def export_device(resource, address, device, users, code, bits, shape, offset, versioned):
    """The PyCapsule of ``__dlpack__`` for the device memory of the shared native ``resource``,
    which another API mapped at ``address`` on DLPack ``device`` (type, id). ``users``: a
    ``ctypes.c_int64`` the caller keeps, one more for every such tensor not yet deleted."""
    dims = (ctypes.c_int64 * len(shape))(*shape)
    managed = _vp()
    flags = _VERSIONED if versioned else 0
    _native._check(
        _lib.compushady_resource_dlpack_device(
            resource, address, device[0], device[1], ctypes.byref(users), offset, code, bits, dims, len(shape), flags, ctypes.byref(managed)
        )
    )
    try:
        return _capsule_new(managed, _NAMES[1 if versioned else 0], _destructor)
    except BaseException:
        _lib.compushady_dlpack_delete(managed, 1 if versioned else 0)
        raise


class View(object):
    """What ``Buffer.dlpack`` returns for mapped memory: the buffer's memory with a dtype and a shape, for
    ``from_dlpack`` of numpy, torch and the like. It keeps the buffer alive."""

    def __init__(self, buffer, dtype, shape, offset, readonly):
        self.buffer = buffer
        self.dtype = dtype
        self.shape = shape
        self.offset = offset
        self._code, self._bits = dtype_of(dtype)
        self._readonly = readonly

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        return export(self.buffer.handle, self._code, self._bits, self.shape, self.offset, self._readonly, stream, max_version, dl_device, copy)

    def __dlpack_device__(self):
        return (kDLCPU, 0)


class Imported(object):
    """The tensor of a DLPack producer (or of a "dltensor" capsule), consumed: ``memory`` is its
    bytes in place, valid until ``close()`` calls the producer's deleter. With ``gpu``, CUDA
    and ROCm tensors are taken too: ``memory`` is None, ``address`` their device pointer on
    device ``device_id`` and ``vendor`` "cuda" or "hip" (None for a CPU tensor)."""

    def __init__(self, obj, gpu=False):
        self._managed = None
        if type(obj).__name__ == "PyCapsule":
            capsule = obj
        else:
            if not hasattr(obj, "__dlpack__"):
                raise TypeError("from_dlpack needs an object with __dlpack__, not {0}".format(type(obj).__name__))
            if hasattr(obj, "__dlpack_device__"):
                _check_device(int(obj.__dlpack_device__()[0]), gpu)
            try:
                capsule = obj.__dlpack__(max_version=(1, 0))
            except TypeError:  # a producer older than DLPack 1.0
                capsule = obj.__dlpack__()
        if _capsule_is_valid(capsule, _NAMES[1]):
            versioned = 1
            managed = _DLManagedTensorVersioned.from_address(_capsule_get_pointer(capsule, _NAMES[1]))
            if managed.major != 1:
                # not ours to read; the capsule deletes it
                raise BufferError("unsupported DLPack version {0}.{1}".format(managed.major, managed.minor))
        elif _capsule_is_valid(capsule, _NAMES[0]):
            versioned = 0
            managed = _DLManagedTensor.from_address(_capsule_get_pointer(capsule, _NAMES[0]))
        else:
            raise ValueError("not a DLPack capsule, or one that was already consumed")
        tensor = managed.dl_tensor
        _check_device(tensor.device.device_type, gpu)
        if tensor.dtype.lanes != 1 or tensor.dtype.bits % 8:
            raise BufferError("unsupported DLPack data type: {0} bits, {1} lanes".format(tensor.dtype.bits, tensor.dtype.lanes))
        self.code, self.bits = tensor.dtype.code, tensor.dtype.bits
        self.shape = tuple(tensor.shape[i] for i in range(tensor.ndim))
        count = 1
        for extent in self.shape:
            count *= extent
        if tensor.strides and count:
            expected = 1
            for i in reversed(range(tensor.ndim)):
                if self.shape[i] != 1 and tensor.strides[i] != expected:
                    raise BufferError("from_dlpack needs a C-contiguous tensor: make it contiguous first")
                expected *= self.shape[i]
        self.nbytes = count * (self.bits // 8)
        self.address = (tensor.data or 0) + tensor.byte_offset
        self.vendor = _GPU_VENDORS.get(tensor.device.device_type)
        self.device_id = tensor.device.device_id
        if self.vendor:
            self.memory = None
        else:
            self.memory = (ctypes.c_ubyte * self.nbytes).from_address(self.address) if self.nbytes else b""
        # consumed from here on: the capsule no longer deletes the tensor, close() does
        if _capsule_set_name(capsule, _NAMES[2 + versioned]) != 0:
            raise ValueError("unable to consume the DLPack capsule")
        self._managed, self._versioned = ctypes.addressof(managed), versioned

    def close(self):
        managed, self._managed, self.memory = self._managed, None, None
        if managed:
            _lib.compushady_dlpack_delete(managed, self._versioned)


def _check_device(device_type, gpu=False):
    if device_type not in (kDLCPU, kDLCUDAHost, kDLROCMHost) and not (gpu and device_type in _GPU_VENDORS):
        raise BufferError(
            "from_dlpack copies CPU, CUDA and ROCm tensors only and this one is on {0}: move it to the CPU first".format(_device_name(device_type))
        )
