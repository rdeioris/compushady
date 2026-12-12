"""CUDA and HIP over shared buffers: no copy between compushady and CuPy, PyTorch, Numba and
the like, on NVIDIA GPUs (CUDA) and on AMD ones (HIP, the CUDA-like API of ROCm; Linux).

A buffer created with ``shared=True`` exports its GPU memory (``Buffer.export_shared``); this
module imports it into CUDA (``cuImportExternalMemory``) or HIP (``hipImportExternalMemory``)
and shows the mapping as ``__cuda_array_interface__`` and as DLPack tensors, on a ``kDLCUDA``
device or a ``kDLROCM`` one. ``Buffer.device_memory()`` is the way in.

On NVIDIA it needs nothing but the driver: the CUDA driver library (``nvcuda.dll``,
``libcuda.so.1``) is loaded with ctypes on first use, and the mapping lives in the device's
primary context, the one the CUDA frameworks use. On AMD it needs the HIP runtime
(``libamdhip64.so``), which is part of ROCm and of the ROCm wheels of PyTorch: the one the
process has already loaded (after ``import torch``), else the system's, else the one in the
``lib`` directory of an installed PyTorch; ``COMPUSHADY_HIP_LIB`` names another. No toolkit,
CuPy or PyTorch is required or imported.

Neither side sees the other's pending work. compushady's blocking calls are done when they
return, and ``__dlpack__`` and ``__cuda_array_interface__`` wait for the device to be idle
before they hand the memory out (so does ``CudaMemory.synchronize``, which also waits for
CUDA or HIP); after writing with a framework, synchronize its stream before reading the
buffer with compushady.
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
kDLROCM = 10

# CUexternalMemoryHandleType (and hipExternalMemoryHandleType) of each SharedMemory.handle_type
_HANDLE_TYPES = {
    _native.SHARED_HANDLE_OPAQUE_FD: 1,
    _native.SHARED_HANDLE_OPAQUE_WIN32: 2,
    _native.SHARED_HANDLE_D3D12_RESOURCE: 5,
}
_EXTERNAL_MEMORY_DEDICATED = 1  # CUDA_EXTERNAL_MEMORY_DEDICATED, hipExternalMemoryDedicated

_TYPESTR = {0: "i", 1: "u", 2: "f", 5: "c", 6: "b"}  # DLDataTypeCode -> array interface kind


class CudaError(RuntimeError):
    """CUDA or HIP is missing or refused a call."""


class _Win32Handle(ctypes.Structure):
    _fields_ = [("handle", _vp), ("name", _vp)]


class _Handle(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", _Win32Handle), ("nvSciBufObject", _vp)]


class _ExternalMemoryHandleDesc(ctypes.Structure):
    """CUDA_EXTERNAL_MEMORY_HANDLE_DESC, and hipExternalMemoryHandleDesc"""

    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _Handle),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _ExternalMemoryBufferDesc(ctypes.Structure):
    """CUDA_EXTERNAL_MEMORY_BUFFER_DESC, and hipExternalMemoryBufferDesc"""

    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


_lock = threading.RLock()
_drivers = {}  # vendor -> _Driver
_errors = {}  # vendor -> why its library is not usable
_pending = []  # mappings closed while DLPack tensors still used them


def _open(candidates, loader, what, hint):
    """The first of ``candidates`` (name or path, where it comes from) that loads."""
    errors = []
    for name, origin in candidates:
        try:
            return loader(name)
        except OSError as e:
            errors.append("{0} ({1}): {2}".format(name, origin, e))
    raise CudaError("unable to load {0}; looked for {1}{2}".format(what, "; ".join(errors) or "nothing", hint))


def _loaded(prefix):
    """Paths of the libraries named ``prefix``* that this process has already loaded (Linux)."""
    paths = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.rstrip("\n").partition("/")
                path = path[1] + path[2]
                if os.path.basename(path).startswith(prefix) and path not in paths:
                    paths.append(path)
    except (OSError, IOError):
        pass
    return paths


def _torch_lib():
    """The ``lib`` directory of PyTorch, which its ROCm wheels ship the HIP runtime in. PyTorch
    is located, not imported."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None:
            roots = [os.path.dirname(torch.__file__)]
        else:
            import importlib.util

            spec = importlib.util.find_spec("torch")
            roots = list(spec.submodule_search_locations or []) if spec is not None else []
    except Exception:
        roots = []
    return [os.path.join(root, "lib") for root in roots]


class _Driver(object):
    """A CUDA-like API, loaded with ctypes. ``_FUNCTIONS`` names what this module calls
    (``driver.import_memory(...)``) and the entry point and arguments behind each name; a call
    that fails raises a ``CudaError`` naming the entry point."""

    vendor = None
    dl_device_type = None
    _FUNCTIONS = {}

    def __init__(self):
        lib = self._library()
        for name, (exported, argtypes) in self._FUNCTIONS.items():
            function = getattr(lib, exported, None)
            if function is None:
                raise CudaError("{0} has no {1} ({2})".format(self.library, exported, self._too_old))
            function.argtypes = argtypes
            function.restype = ctypes.c_int
            setattr(self, name, self._checked(function, exported))
        self._error_name = self._error_names(lib)
        self.init(0)

    def _checked(self, function, exported):
        def call(*args):
            code = function(*args)
            if code != 0:
                raise CudaError("{0} failed: {1} ({2})".format(exported, self._error_name(code), code))

        call.unchecked = function
        return call

    def device_count(self):
        count = ctypes.c_int()
        self.count(ctypes.byref(count))
        return count.value

    def device_name(self, ordinal):
        device = ctypes.c_int()
        self.device(ctypes.byref(device), ordinal)
        name = ctypes.create_string_buffer(256)
        self.name(name, len(name), device)
        return name.value.decode("utf8", "replace")


class _Cuda(_Driver):
    """The CUDA driver API (``nvcuda.dll``, ``libcuda.so.1``: part of the NVIDIA driver). Calls
    run in the primary context of the device, the one the CUDA frameworks use."""

    vendor = "cuda"
    dl_device_type = kDLCUDA
    library = "the CUDA driver library"
    takes_fd = True  # an imported file descriptor is CUDA's to close
    _too_old = "a driver older than CUDA 10?"

    # cuda.h renames some of these to their current ABI (64-bit device pointers, contexts per
    # thread): the _v2 exports. Other *_v2 exports of the library are different functions.
    _FUNCTIONS = {
        "init": ("cuInit", [ctypes.c_uint]),
        "count": ("cuDeviceGetCount", [ctypes.POINTER(ctypes.c_int)]),
        "device": ("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
        "name": ("cuDeviceGetName", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]),
        "retain": ("cuDevicePrimaryCtxRetain", [ctypes.POINTER(_vp), ctypes.c_int]),
        "push": ("cuCtxPushCurrent_v2", [_vp]),
        "pop": ("cuCtxPopCurrent_v2", [ctypes.POINTER(_vp)]),
        "synchronize": ("cuCtxSynchronize", []),
        "import_memory": ("cuImportExternalMemory", [ctypes.POINTER(_vp), ctypes.POINTER(_ExternalMemoryHandleDesc)]),
        "mapped_buffer": ("cuExternalMemoryGetMappedBuffer", [ctypes.POINTER(_u64), _vp, ctypes.POINTER(_ExternalMemoryBufferDesc)]),
        "destroy_memory": ("cuDestroyExternalMemory", [_vp]),
        "to_host": ("cuMemcpyDtoH_v2", [_vp, _u64, ctypes.c_size_t]),
        "from_host": ("cuMemcpyHtoD_v2", [_u64, _vp, ctypes.c_size_t]),
        "copy": ("cuMemcpyDtoD_v2", [_u64, _u64, ctypes.c_size_t]),
    }

    def __init__(self):
        self._contexts = {}  # device ordinal -> its primary context, retained for the process
        _Driver.__init__(self)

    def _library(self):
        candidates = []
        if os.environ.get("COMPUSHADY_CUDA_LIB"):
            candidates.append((os.environ["COMPUSHADY_CUDA_LIB"], "COMPUSHADY_CUDA_LIB"))
        if sys.platform == "win32":
            candidates.append(("nvcuda.dll", "the NVIDIA driver"))
            loader = ctypes.WinDLL
        else:
            candidates.extend([("libcuda.so.1", "the NVIDIA driver"), ("libcuda.so", "the NVIDIA driver")])
            loader = ctypes.CDLL
        return _open(candidates, loader, self.library, " (COMPUSHADY_CUDA_LIB can name it)")

    def _error_names(self, lib):
        function = lib.cuGetErrorName
        function.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        function.restype = ctypes.c_int

        def error_name(code):
            name = ctypes.c_char_p()
            function(code, ctypes.byref(name))
            return (name.value or b"unknown error").decode("ascii", "replace")

        return error_name

    def enter(self, ordinal):
        with _lock:
            if ordinal not in self._contexts:
                device = ctypes.c_int()
                self.device(ctypes.byref(device), ordinal)
                context = _vp()
                self.retain(ctypes.byref(context), device)
                self._contexts[ordinal] = context.value
            context = self._contexts[ordinal]
        self.push(context)

    def leave(self, entered):
        popped = _vp()
        self.pop.unchecked(ctypes.byref(popped))


class _Hip(_Driver):
    """AMD's HIP runtime (``libamdhip64.so``, part of ROCm; Linux). HIP has a current device per
    thread where CUDA has a context: calls run with the device current, and what the thread
    had is put back."""

    vendor = "hip"
    dl_device_type = kDLROCM
    library = "the HIP runtime library"
    takes_fd = False  # HIP keeps its own reference: an imported file descriptor stays the caller's to close
    _too_old = "a ROCm older than 4.3?"

    _FUNCTIONS = {
        "init": ("hipInit", [ctypes.c_uint]),
        "count": ("hipGetDeviceCount", [ctypes.POINTER(ctypes.c_int)]),
        "device": ("hipDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
        "name": ("hipDeviceGetName", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]),
        "get_device": ("hipGetDevice", [ctypes.POINTER(ctypes.c_int)]),
        "set_device": ("hipSetDevice", [ctypes.c_int]),
        "synchronize": ("hipDeviceSynchronize", []),
        "import_memory": ("hipImportExternalMemory", [ctypes.POINTER(_vp), ctypes.POINTER(_ExternalMemoryHandleDesc)]),
        "mapped_buffer": ("hipExternalMemoryGetMappedBuffer", [ctypes.POINTER(_u64), _vp, ctypes.POINTER(_ExternalMemoryBufferDesc)]),
        "destroy_memory": ("hipDestroyExternalMemory", [_vp]),
        "to_host": ("hipMemcpyDtoH", [_vp, _u64, ctypes.c_size_t]),
        "from_host": ("hipMemcpyHtoD", [_u64, _vp, ctypes.c_size_t]),
        "copy": ("hipMemcpyDtoD", [_u64, _u64, ctypes.c_size_t]),
    }

    def __init__(self):
        try:
            _Driver.__init__(self)
        except CudaError as e:
            if "hipInit" not in str(e):
                raise
            raise CudaError("{0}: ROCm found no GPU it supports (one off its list may work with HSA_OVERRIDE_GFX_VERSION)".format(e))

    def _library(self):
        """``COMPUSHADY_HIP_LIB``; the runtime this process already loaded (a framework's: two
        runtimes would not know each other's memory); the system's; the one PyTorch ships."""
        candidates = []
        if os.environ.get("COMPUSHADY_HIP_LIB"):
            candidates.append((os.environ["COMPUSHADY_HIP_LIB"], "COMPUSHADY_HIP_LIB"))
        if sys.platform.startswith("linux"):
            candidates.extend((path, "already loaded") for path in _loaded("libamdhip64.so"))
            names = ["libamdhip64.so"] + ["libamdhip64.so.{0}".format(major) for major in (7, 6, 5)]
            candidates.extend((name, "the library path") for name in names)
            for root in [os.environ.get("ROCM_PATH"), "/opt/rocm"]:
                if root and os.path.isdir(os.path.join(root, "lib")):
                    candidates.extend((os.path.join(root, "lib", name), "ROCm") for name in names[:1])
            for directory in _torch_lib():
                found = sorted(name for name in (os.listdir(directory) if os.path.isdir(directory) else ()) if name.startswith("libamdhip64.so"))
                if found:
                    candidates.extend((os.path.join(directory, name), "PyTorch") for name in found)
                else:
                    candidates.append((os.path.join(directory, "libamdhip64.so"), "PyTorch"))
            hint = " (COMPUSHADY_HIP_LIB can name it)"
        else:
            hint = ": HIP is used on Linux only, unless COMPUSHADY_HIP_LIB names a library"
        return _open(candidates, ctypes.CDLL, self.library, hint)

    def _error_names(self, lib):
        function = lib.hipGetErrorName
        function.argtypes = [ctypes.c_int]
        function.restype = ctypes.c_char_p

        def error_name(code):
            return (function(code) or b"unknown error").decode("ascii", "replace")

        return error_name

    def enter(self, ordinal):
        previous = ctypes.c_int(ordinal)
        if self.get_device.unchecked(ctypes.byref(previous)) != 0:
            previous.value = ordinal
        self.set_device(ordinal)
        return previous.value if previous.value != ordinal else None

    def leave(self, entered):
        if entered is not None:
            self.set_device.unchecked(entered)


_VENDORS = {"cuda": _Cuda, "hip": _Hip}
_PCI_VENDORS = {0x10DE: "cuda", 0x1002: "hip"}


def _driver(vendor):
    with _lock:
        if vendor not in _VENDORS:
            raise ValueError("unknown vendor {0!r}: expected 'cuda' or 'hip'".format(vendor))
        if vendor not in _drivers:
            if vendor in _errors:
                raise CudaError(_errors[vendor])
            try:
                _drivers[vendor] = _VENDORS[vendor]()
            except CudaError as e:
                _errors[vendor] = str(e)
                raise
        return _drivers[vendor]


def _any_driver(vendor=None):
    """The driver of ``vendor``, or with None the first there is: CUDA, then HIP."""
    if vendor is not None:
        return _driver(vendor)
    errors = []
    for name in ("cuda", "hip"):
        try:
            return _driver(name)
        except CudaError as e:
            errors.append(str(e))
    raise CudaError("neither CUDA nor HIP is here: " + "; ".join(errors))


def _driver_of(resource):
    """The API that maps the memory of a compushady resource: CUDA on an NVIDIA GPU, HIP on an
    AMD one, and whichever is there on anything else."""
    vendor_id = getattr(getattr(resource, "_device", None), "vendor_id", None)
    return _any_driver(_PCI_VENDORS.get(vendor_id))


def available(vendor=None):
    """Whether shared memory can be mapped: the CUDA driver library ("cuda": an NVIDIA GPU and
    its driver) or the HIP runtime ("hip": an AMD GPU and ROCm) is there and initialises.
    ``vendor`` None: either of them."""
    try:
        _any_driver(vendor)
        return True
    except CudaError:
        return False


def device_count(vendor=None):
    return _any_driver(vendor).device_count()


def device_name(ordinal, vendor=None):
    return _any_driver(vendor).device_name(ordinal)


def _ordinal_of(driver, resource):
    """The device of ``driver`` a compushady resource lives on: the only one, or the one of its name."""
    count = driver.device_count()
    if count == 0:
        raise CudaError("{0} has no device".format(driver.vendor.upper()))
    if count > 1:
        name = getattr(getattr(resource, "_device", None), "name", None)
        for ordinal in range(count):
            if name and driver.device_name(ordinal) in name:
                return ordinal
    return 0


class _Current(object):
    """``with _Current(driver, ordinal):`` runs the driver's calls on a device (in its primary
    context for CUDA) and puts back what the thread had (a framework's, or nothing)."""

    def __init__(self, driver, ordinal):
        self.driver = driver
        self.ordinal = ordinal

    def __enter__(self):
        self.entered = self.driver.enter(self.ordinal)
        return self.driver

    def __exit__(self, *exc):
        self.driver.leave(self.entered)


class _Mapping(object):
    """What must outlive every user of the device pointer: the driver's external memory object,
    the native buffer and the count of DLPack tensors (which the native deleters decrement)."""

    def __init__(self, resource, driver, device_id, external):
        self.resource = resource
        self.driver = driver
        self.device_id = device_id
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
                with _Current(self.driver, self.device_id) as driver:
                    driver.destroy_memory.unchecked(external)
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
    """The device memory of a shared buffer, mapped into CUDA or HIP (``vendor``: "cuda" or
    "hip"): ``ptr`` (a device pointer of device ``device_id``; for CUDA in its primary context)
    and ``size`` bytes.

    It is a flat uint8 array for anything that takes ``__cuda_array_interface__``
    (``cupy.asarray``, ``numba.cuda.as_cuda_array``, ``torch.as_tensor``) or DLPack
    (``from_dlpack``); ``view()`` gives it a dtype and a shape. The mapping keeps the buffer
    alive, and so does every array and tensor made from it. ``close()`` unmaps (or the object's
    end does): only once no ``__cuda_array_interface__`` consumer uses ``ptr``; DLPack tensors
    are counted, and the unmapping waits for them."""

    def __init__(self, resource, device_id=None, vendor=None):
        self._mapping = None
        self.ptr = 0
        self.size = resource.size
        driver = _driver_of(resource) if vendor is None else _driver(vendor)
        self.vendor = driver.vendor
        self.device_id = _ordinal_of(driver, resource) if device_id is None else int(device_id)
        _sweep()
        shared = resource.export_shared()
        mapping = None
        try:
            if shared.handle_type not in _HANDLE_TYPES:
                raise CudaError("{0} imports no shared memory of handle type {1:#x}".format(self.vendor.upper(), shared.handle_type))
            desc = _ExternalMemoryHandleDesc()
            desc.type = _HANDLE_TYPES[shared.handle_type]
            if shared.handle_type == _native.SHARED_HANDLE_OPAQUE_FD:
                desc.handle.fd = shared.handle
            else:
                desc.handle.win32.handle = shared.handle
            desc.size = shared.size
            desc.flags = _EXTERNAL_MEMORY_DEDICATED if shared.dedicated else 0
            with _Current(driver, self.device_id):
                external = _vp()
                driver.import_memory(ctypes.byref(external), ctypes.byref(desc))
                mapping = _Mapping(resource, driver, self.device_id, external.value)
                if shared.handle_type == _native.SHARED_HANDLE_OPAQUE_FD and driver.takes_fd:
                    shared.detach()  # the file descriptor is CUDA's now
                window = _ExternalMemoryBufferDesc()
                window.offset = shared.offset
                window.size = self.size
                pointer = _u64()
                driver.mapped_buffer(ctypes.byref(pointer), external, ctypes.byref(window))
        except BaseException:
            if mapping is not None:
                mapping._destroy()
            raise
        finally:
            shared.close()  # the driver has its own reference to the memory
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
            raise ValueError("the {0} mapping was closed".format(self.vendor.upper()))
        return self._mapping

    def synchronize(self):
        """Wait for the compushady device's submitted work and for CUDA's or HIP's (every
        stream of the device): after it, each side reads what the other wrote."""
        mapping = self._live()
        self._wait_idle()
        with _Current(mapping.driver, mapping.device_id) as driver:
            driver.synchronize()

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
        """``size`` bytes at ``offset``, copied to the host by the driver (``cuMemcpyDtoH``,
        ``hipMemcpyDtoH``)."""
        size = self._range(size, offset)
        mapping = self._live()
        self._wait_idle()
        out = ctypes.create_string_buffer(size)
        with _Current(mapping.driver, mapping.device_id) as driver:
            driver.to_host(out, self.ptr + offset, size)
        return out.raw

    def write(self, data, offset=0):
        """Copy host bytes into the buffer at ``offset`` with the driver (``cuMemcpyHtoD``,
        ``hipMemcpyHtoD``)."""
        data = bytes(data)
        self._range(len(data), offset)
        mapping = self._live()
        self._wait_idle()
        with _Current(mapping.driver, mapping.device_id) as driver:
            driver.from_host(self.ptr + offset, data, len(data))

    def copy_from(self, ptr, size, offset=0):
        """Copy ``size`` bytes from the device pointer ``ptr`` (same API and device) to the
        buffer at ``offset``, on the GPU (``cuMemcpyDtoD``, ``hipMemcpyDtoD``), after the
        device's pending work. It returns once the copy is done: a device-to-device copy is
        asynchronous to the host, and the buffer is read next by D3D12 or Vulkan."""
        self._range(size, offset)
        mapping = self._live()
        self._wait_idle()
        with _Current(mapping.driver, mapping.device_id) as driver:
            driver.synchronize()
            driver.copy(self.ptr + offset, ptr, size)
            driver.synchronize()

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
        """(kDLCUDA, device) with CUDA, (kDLROCM, device) with HIP."""
        return (_VENDORS[self.vendor].dl_device_type, self.device_id)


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
        """A capsule on (kDLCUDA, device) or, with HIP, (kDLROCM, device). ``stream``: the
        driver has no pending work of this module's on the memory, and compushady's is waited
        for here, whatever the stream (-1: no wait)."""
        memory = self.memory
        mapping = memory._live()
        device = memory.__dlpack_device__()
        if dl_device is not None and (int(dl_device[0]), int(dl_device[1])) != device:
            raise BufferError("the buffer is {0} memory of device {1}: it is not exported to another device".format(memory.vendor.upper(), memory.device_id))
        if copy:
            raise BufferError("the buffer's own memory is exported: there is no copy to give")
        if stream != -1:
            memory._wait_idle()
        versioned = max_version is not None and max_version[0] >= 1
        return _dlpack.export_device(mapping.resource, memory.ptr, device, mapping.users, self._code, self._bits, self.shape, self.offset, versioned)

    def __dlpack_device__(self):
        return self.memory.__dlpack_device__()


def map(buffer, device_id=None):
    """The ``CudaMemory`` of a shared buffer (``Buffer(size, shared=True)``), mapped once and
    kept by the buffer: as ``buffer.device_memory()``. ``device_id``: the CUDA or HIP ordinal
    of the buffer's GPU, when there are several and their names do not tell."""
    return buffer.device_memory(device_id)
