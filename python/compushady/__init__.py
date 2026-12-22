import collections
import enum
import functools
import importlib
from . import config
import atexit
import os

HEAP_DEFAULT = 0
HEAP_UPLOAD = 1
HEAP_READBACK = 2

SHADER_BINARY_TYPE_DXIL = 0
SHADER_BINARY_TYPE_SPIRV = 1
SHADER_BINARY_TYPE_DXBC = 2
SHADER_BINARY_TYPE_MSL = 3
SHADER_BINARY_TYPE_GLSL = 4
SHADER_BINARY_TYPE_WGSL = 5

SAMPLER_FILTER_POINT = 0
SAMPLER_FILTER_LINEAR = 1

SAMPLER_ADDRESS_MODE_WRAP = 0
SAMPLER_ADDRESS_MODE_MIRROR = 1
SAMPLER_ADDRESS_MODE_CLAMP = 2
SAMPLER_ADDRESS_MODE_BORDER = 3

SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK = 0
SAMPLER_BORDER_COLOR_OPAQUE_BLACK = 1
SAMPLER_BORDER_COLOR_OPAQUE_WHITE = 2

# Texture planes (views, copies and layouts)
PLANE_ALL = 0
PLANE_DEPTH = 1
PLANE_STENCIL = 2
PLANE_Y = 3
PLANE_UV = 4

# Raster state and render passes (numbered as in the C API)
(
    BLEND_ZERO,
    BLEND_ONE,
    BLEND_SRC,
    BLEND_ONE_MINUS_SRC,
    BLEND_SRC_ALPHA,
    BLEND_ONE_MINUS_SRC_ALPHA,
    BLEND_DST,
    BLEND_ONE_MINUS_DST,
    BLEND_DST_ALPHA,
    BLEND_ONE_MINUS_DST_ALPHA,
    BLEND_SRC_ALPHA_SATURATED,
    BLEND_CONSTANT,
    BLEND_ONE_MINUS_CONSTANT,
    BLEND_SRC1,
    BLEND_ONE_MINUS_SRC1,
    BLEND_SRC1_ALPHA,
    BLEND_ONE_MINUS_SRC1_ALPHA,
) = range(17)
BLEND_OP_ADD, BLEND_OP_SUBTRACT, BLEND_OP_REVERSE_SUBTRACT, BLEND_OP_MIN, BLEND_OP_MAX = range(5)
COLOR_WRITE_R, COLOR_WRITE_G, COLOR_WRITE_B, COLOR_WRITE_A, COLOR_WRITE_ALL = 1, 2, 4, 8, 15
(
    COMPARE_NEVER,
    COMPARE_LESS,
    COMPARE_EQUAL,
    COMPARE_LESS_EQUAL,
    COMPARE_GREATER,
    COMPARE_NOT_EQUAL,
    COMPARE_GREATER_EQUAL,
    COMPARE_ALWAYS,
) = range(1, 9)
CULL_NONE, CULL_FRONT, CULL_BACK = 1, 2, 3
TOPOLOGY_TRIANGLE_LIST, TOPOLOGY_TRIANGLE_STRIP, TOPOLOGY_LINE_LIST, TOPOLOGY_LINE_STRIP, TOPOLOGY_POINT_LIST = range(5)
# Render pass loads: LOAD keeps the contents, DONT_CARE leaves them undefined, and a clear value
# (4 floats for a colour target, a float for the depth target) clears.
LOAD, DONT_CARE = "load", "dont_care"
# Index format codes for draws and GeometryDesc; INDEX_NONE (2) is only for GeometryDesc.
# _native._INDEX_CODE maps them to the C API's own codes (0 U32, 1 U16, 2 none).
INDEX_U16, INDEX_U32 = 0, 1
# Vertex attribute formats (``VertexAttribute``).
(
    ATTRIBUTE_FLOAT32,
    ATTRIBUTE_FLOAT32X2,
    ATTRIBUTE_FLOAT32X3,
    ATTRIBUTE_FLOAT32X4,
    ATTRIBUTE_FLOAT16X2,
    ATTRIBUTE_FLOAT16X4,
    ATTRIBUTE_SNORM16X2,
    ATTRIBUTE_SNORM16X4,
    ATTRIBUTE_UNORM16X2,
    ATTRIBUTE_UNORM16X4,
    ATTRIBUTE_SNORM8X4,
    ATTRIBUTE_UNORM8X4,
    ATTRIBUTE_UINT8X4,
    ATTRIBUTE_UINT32,
    ATTRIBUTE_UINT32X2,
    ATTRIBUTE_UINT32X3,
    ATTRIBUTE_UINT32X4,
    ATTRIBUTE_SINT32,
    ATTRIBUTE_SINT32X2,
    ATTRIBUTE_SINT32X3,
    ATTRIBUTE_SINT32X4,
) = range(21)
# Shading rates (variable rate shading): how many pixels, wide x high, one pixel shader
# invocation shades. ``device.shading_rate_limits.rates`` lists the ones a device has.
(
    SHADING_RATE_1X1,
    SHADING_RATE_1X2,
    SHADING_RATE_2X1,
    SHADING_RATE_2X2,
    SHADING_RATE_2X4,
    SHADING_RATE_4X2,
    SHADING_RATE_4X4,
) = range(7)
DRAW_INDEXED_INDIRECT_ARGS_SIZE = 20
DRAW_INDIRECT_ARGS_SIZE = 16
DISPATCH_INDIRECT_ARGS_SIZE = 12
DISPATCH_RAYS_ARGS_SIZE = 12
# Dynamic constant buffers: at most MAX_DYNAMIC_CBV per pipeline (``dynamic_cbv``), their offsets
# (``CommandList.set_dynamic_offsets``) multiples of DYNAMIC_OFFSET_ALIGNMENT.
MAX_DYNAMIC_CBV = 8
DYNAMIC_OFFSET_ALIGNMENT = 256


class HeapAccess(enum.IntEnum):
    """How an operation reaches a resource through a descriptor heap or bindless slots
    (``CommandList.heap_accesses``)."""

    READ = 0
    WRITE = 1
    READ_WRITE = 2


class UnknownBackend(Exception):
    pass


class BufferException(Exception):
    pass


class Texture1DException(Exception):
    pass


class Texture2DException(Exception):
    pass


class Texture3DException(Exception):
    pass


class SamplerException(Exception):
    pass


class HeapException(Exception):
    pass


class DeviceLost(Exception):
    """The GPU device was lost (removed, hung, reset): every later call on it fails the same way.
    ``reason`` is the backend's reason; ``report`` is a dict (``list``, ``open_groups``,
    ``last_completed``, ``fault_address``, ``fault_resources``, ``details``, ``submission``,
    the device-wide number of the submission that was executing, and ``queue``, the kind of
    queue it ran on: 0 main, 1 compute, 2 copy) when breadcrumbs
    were on (``compushady.config.set_breadcrumbs(True)`` or ``COMPUSHADY_BREADCRUMBS=1``), else
    None."""

    def __init__(self, message, reason, report=None):
        # Every argument in ``args``: the exception pickles and copies (multiprocessing).
        super().__init__(message, reason, report)
        self.message = message
        self.reason = reason
        self.report = report

    def __str__(self):
        return self.message


Diagnostic = collections.namedtuple("Diagnostic", ["file", "line", "column", "severity", "message"])
Diagnostic.__doc__ = """One message of a failed compile: ``severity`` is "error", "warning" or "note"; ``file`` is
None and ``line``/``column`` are 0 when the compiler gave no location."""


class ShaderError(ValueError):
    """A shader failed to compile (a ``ValueError``, as compile errors always were).
    ``diagnostics`` lists :data:`Diagnostic` tuples parsed from the compiler's output."""

    def __init__(self, message, diagnostics=()):
        super().__init__(message)
        self.diagnostics = list(diagnostics)


_backend = None


def available_backends():
    """Names of the backends compiled into this build."""
    from compushady._native import available_backends as _available

    return _available()

_discovered_devices = None
_current_device = None


def get_backend():
    def debug_callback():
        messages = get_current_device().get_debug_messages()
        for message in messages:
            print(message)

    global _backend
    if _backend is None:
        try:
            _backend = importlib.import_module(
                "compushady.backends.{0}".format(config.wanted_backend)
            )
        except ImportError:
            raise UnknownBackend(
                "backend '{0}' is not available (available: {1})".format(
                    config.wanted_backend, ", ".join(available_backends())
                )
            )
        if config.breadcrumbs:
            _backend.enable_breadcrumbs()
        if config.pipeline_cache:
            _backend.enable_pipeline_cache()
        if config.debug:
            _backend.enable_debug()
            atexit.register(debug_callback)
    return _backend


def get_discovered_devices():
    global _discovered_devices
    if _discovered_devices is None:
        _discovered_devices = get_backend().get_discovered_devices()
    return _discovered_devices


def open_device(luid=None, index=None):
    """The device of one adapter of the current backend, by ``luid`` (8 bytes, ``Device.luid``)
    or ``index``, without opening the others (``get_discovered_devices`` opens every adapter).
    ``set_current_device`` does not change: pass it as ``device=`` or make it current with
    ``use_device``."""
    return get_backend().open_device(luid=luid, index=index)


def use_device(device):
    """Make ``device`` (from ``open_device``) the current device."""
    global _current_device
    _current_device = device


def set_current_device(index):
    global _current_device
    _current_device = get_discovered_devices()[index]


def get_current_device():
    global _current_device
    if _current_device is None:
        _current_device = get_best_device()
    return _current_device


FormatCaps = collections.namedtuple(
    "FormatCaps", ["sampled", "filterable", "storage", "storage_read_write", "render", "blend", "depth", "copy"]
)
SubresourceLayout = collections.namedtuple(
    "SubresourceLayout", ["width", "height", "blocks_wide", "blocks_high", "block_size", "row_pitch", "size"]
)


def get_sample_counts(format, device=None):
    """The sample counts a ``Texture2D`` of ``format`` can have on ``device`` (default: the
    current one): 1 and those of 2, 4 and 8 it can be drawn into with (``[1]`` when it cannot be
    multisampled, empty for a format the device lacks)."""
    device = device if device else get_current_device()
    return device.sample_counts(format)


def get_format_caps(format, device=None):
    """What ``format`` can do on ``device`` (default: the current one); every field False for
    unknown or unsupported formats."""
    device = device if device else get_current_device()
    return FormatCaps(**device.format_caps(format))


def _span(value):
    """(start, count) of a ``range`` or ``(start, stop)`` view range; None is everything."""
    if value is None:
        return 0, 0
    if isinstance(value, range) and value.step != 1:
        raise ValueError("a view range has a step of 1: {0!r}".format(value))
    start, stop = (value.start, value.stop) if isinstance(value, range) else value
    if stop <= start:
        raise ValueError("an empty view range: {0!r}".format(value))
    return start, stop - start


def _rows(pitch, width, height, bytes_per_pixel, texture, mip, plane):
    if texture is None:
        if None in (pitch, width, height, bytes_per_pixel):
            raise ValueError("upload2d/readback2d need pitch, width, height and bytes_per_pixel, or texture=")
        return pitch, width, height, bytes_per_pixel
    l = texture.plane_layout(mip, plane)
    return l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size


def _numpy():
    try:
        import numpy
    except ImportError:
        raise ImportError("this method needs numpy (pip install numpy)")
    return numpy


def from_dlpack(obj, heap_type=HEAP_DEFAULT, stride=0, format=0, device=None, shared=False):
    """A new Buffer holding a copy of a tensor: any object with ``__dlpack__`` (numpy arrays,
    torch tensors, cupy arrays...) or a "dltensor" capsule. The buffer has the tensor's size in
    bytes and nothing of its dtype or shape. The tensor must be C-contiguous, and on the CPU
    or on the GPU of a CUDA or ROCm framework.

    A GPU tensor (CUDA on NVIDIA, ROCm on AMD) is copied on the GPU, never through the CPU:
    the new buffer is a ``shared`` one (HEAP_DEFAULT only) that CUDA or HIP maps and copies
    into, on a device with ``has_shared_memory`` that is the tensor's GPU. Neither can hand
    its own memory to D3D12 or Vulkan, so there is one GPU copy; to have none, create the
    shared buffer first and let the framework write into ``buffer.dlpack()``."""
    from . import _dlpack

    tensor = _dlpack.Imported(obj, gpu=True)
    try:
        if not tensor.nbytes:
            raise ValueError("from_dlpack needs a tensor with at least one element")
        if tensor.vendor:
            if heap_type != HEAP_DEFAULT:
                raise ValueError("a GPU tensor is copied into a HEAP_DEFAULT buffer")
            buffer = Buffer(tensor.nbytes, heap_type, stride, format, device=device, shared=True)
            memory = buffer.device_memory(tensor.device_id)
            if memory.vendor != tensor.vendor:
                raise ValueError("a {0} tensor cannot be copied into a buffer of this device, which {1} maps".format(tensor.vendor.upper(), memory.vendor.upper()))
            memory.copy_from(tensor.address, tensor.nbytes)
            return buffer
        buffer = Buffer(tensor.nbytes, heap_type, stride, format, device=device, shared=shared)
        staging = buffer if heap_type == HEAP_UPLOAD else Buffer(tensor.nbytes, HEAP_UPLOAD, device=device)
        staging.upload(tensor.memory)
        if staging is not buffer:
            staging.copy_to(buffer)
    finally:
        tensor.close()
    return buffer


def get_best_device(features=()):
    """The device compushady picks by default (``COMPUSHADY_DEVICE`` in the environment chooses
    another). ``features``: names it must have, as ``Device.has_feature`` takes them
    (``["raytracing", "opacity_micromap"]``); NotImplementedError when no device, or not the one
    of ``COMPUSHADY_DEVICE``, has them all. Make it current with ``use_device``."""
    devices = get_discovered_devices()
    if "COMPUSHADY_DEVICE" in os.environ:
        devices = [devices[int(os.environ["COMPUSHADY_DEVICE"])]]
    return _best_of(devices, features)


def _best_of(devices, features=()):
    """The most capable of ``devices`` with all ``features``, as Rust's ``Device::pick_best_with``:
    hardware before software, discrete before integrated, then the most video memory in whole GiB
    (drivers count the memory of equal cards a little differently); of equals the first listed
    (DXGI lists a GPU again with no display, where presenting to a window costs a copy to the
    other adapter)."""
    if isinstance(features, str):
        raise TypeError("features must be a list of names, not a string")
    features = list(features)
    lacking = []
    # Asking for a feature may open the device: best first, and no further than needed.
    for device in sorted(devices, key=lambda x: (x.is_hardware, x.is_discrete, (x.dedicated_video_memory + (1 << 29)) >> 30), reverse=True):
        missing = [name for name in features if not device.has_feature(name)]
        if not missing:
            return device
        lacking.append("{0} lacks {1}".format(device.name, ", ".join(missing)))
    if not lacking:
        raise ValueError("no GPU device found")
    raise NotImplementedError("no device has the required features: " + "; ".join(lacking))


class _Labelled:
    def set_label(self, label):
        """Name the object for capture tools, validation messages and device-lost reports."""
        self.handle.set_label(label)


class Resource(_Labelled):
    @property
    def label(self):
        """What ``set_label`` stored, or None."""
        return self.handle.label

    def copy_to(
        self,
        destination,
        size=0,
        src_offset=0,
        dst_offset=0,
        width=0,
        height=0,
        depth=0,
        src_x=0,
        src_y=0,
        src_z=0,
        dst_x=0,
        dst_y=0,
        dst_z=0,
        src_slice=0,
        dst_slice=0,
        src_mip=0,
        dst_mip=0,
        src_plane=PLANE_ALL,
        dst_plane=PLANE_ALL,
    ):
        self.handle.copy_to(
            destination.handle,
            size,
            src_offset,
            dst_offset,
            width,
            height,
            depth,
            src_x,
            src_y,
            src_z,
            dst_x,
            dst_y,
            dst_z,
            src_slice,
            dst_slice,
            src_mip,
            dst_mip,
            src_plane,
            dst_plane,
        )

    def export_native(self):
        """This resource as the 40 bytes of a NativeResource, for ``Buffer.adopt`` or
        ``Texture2D.adopt`` in another copy of compushady sharing its device. From now on it
        rests in COMMON between submissions."""
        return self.handle.export_native()

    def export_shared(self):
        """The memory of a resource created with ``shared=True`` as a ``SharedMemory``: an OS
        handle (a new one at every call, closed with the object) and what an importer needs,
        for CUDA or HIP (``Buffer.device_memory()`` does it all), another Vulkan or D3D12 device, or
        ``import_shared`` on another compushady device. The memory lives as long as the
        resource or any import of it.

        Nothing tells the importer when this device's work is done: the blocking calls
        (``dispatch``, ``copy_to``) are done when they return; after ``*_submit`` calls wait
        for the fence or ``device.wait_idle()`` before the other side reads, and let the other
        side finish its writes before using the resource here. An exported texture rests in
        COMMON (Vulkan: GENERAL) between submissions."""
        return self.handle.export_shared()

    def resolve_to(self, destination):
        """Resolve this multisampled colour texture into ``destination``, an ordinary Texture2D
        of the same format and size: each pixel becomes the average of its samples. Depth and
        integer formats do not resolve (read their samples in a shader, ``Texture2DMS``)."""
        self.handle.resolve_to(destination.handle)

    def resolve_to_submit(self, destination):
        """Queue ``resolve_to`` without waiting; returns a ``Fence``."""
        return self.handle.resolve_to_submit(destination.handle)

    async def resolve_to_async(self, destination):
        """``resolve_to`` as an asyncio coroutine."""
        await self.resolve_to_submit(destination)

    def generate_mips(self):
        """Fill every mip of this texture below the first from the one above it, then wait:
        each texel the linear average of the texels it covers (sRGB formats are averaged in
        linear light). For 2D textures of one sample, arrays and cubes slice by slice, in a
        format the device draws into and filters: depth, integer and compressed formats raise
        ValueError. A texture of one mip is left as it is."""
        self.handle.generate_mips()

    def generate_mips_submit(self):
        """Queue ``generate_mips`` without waiting; returns a ``Fence``."""
        return self.handle.generate_mips(True)

    async def generate_mips_async(self):
        """``generate_mips`` as an asyncio coroutine."""
        await self.generate_mips_submit()

    def copy_to_submit(self, destination, **kwargs):
        """Queue ``copy_to`` without waiting; returns a ``Fence``."""
        return self.handle.copy_to_submit(destination.handle, **kwargs)

    async def copy_to_async(self, destination, **kwargs):
        """``copy_to`` as an asyncio coroutine."""
        await self.copy_to_submit(destination, **kwargs)

    @property
    def size(self):
        return self.handle.size

    @property
    def heap_size(self):
        return self.handle.heap_size

    def bind_tile(
        self,
        x,
        y,
        z,
        heap,
        heap_offset=0,
        slice=0,
    ):
        self.handle.bind_tile(
            x, y, z, heap.handle if heap else None, heap_offset, slice
        )

    @property
    def mips(self):
        return self.handle.mips

    def get_mip_row_pitch(self, mip):
        """Row pitch of mip level ``mip`` in a buffer (``copy_to`` with ``src_mip``/``dst_mip``)."""
        return self.handle.mip_layout(mip)[0]

    def get_mip_size(self, mip):
        """Bytes of mip level ``mip`` (of one slice) in a buffer."""
        return self.handle.mip_layout(mip)[1]

    def view(self, mips=None, slices=None, format=None, plane=PLANE_ALL, array=None, cube=False):
        """A view of some mips (``range`` or ``(start, stop)``), slices, a plane, or the texture in
        another format of its family (the texture needs ``mutable_format``), to bind as SRV, UAV
        or render target. Views cannot be copied, and a view of a view is an error. ``array``:
        None for an array view iff more than one slice, True or False to force it. ``cube``: a
        cube view of a square 2D texture, 6 slices per cube (+X, -X, +Y, -Y, +Z, -Z), bound as
        an SRV only (``TextureCube``; ``TextureCubeArray`` when it shows several cubes, or with
        ``array=True``)."""
        mip_start, mip_count = _span(mips)
        slice_start, slice_count = _span(slices)
        view = self.__class__.__new__(self.__class__)
        view.device = getattr(self, "device", None)
        view.heap = None
        view.handle = self.handle.view(
            mip_start, mip_count, slice_start, slice_count, format or 0, plane, (0 if array is None else (1 if array else 2)) | (0x10 if cube else 0)
        )
        view.format = format or getattr(self, "format", None)
        view._parent = self
        return view

    def mip_view(self, mip):
        """A view of mip level ``mip`` (``view(mips=(mip, mip + 1))``)."""
        return self.view(mips=(mip, mip + 1))

    def plane_layout(self, mip=0, plane=PLANE_ALL):
        """Size, blocks and row pitch of one mip and plane of a texture in a buffer: the layout
        ``copy_to`` uses with that ``src_mip``/``src_plane``."""
        return SubresourceLayout(**self.handle.plane_layout(mip, plane))

    def _numpy_shape(self, mip):
        """(numpy module, dtype, depth slices, shape) of one mip of this texture."""
        from .formats import numpy_layout

        numpy = _numpy()
        format = getattr(self, "format", None)
        if not format:
            raise ValueError("to_numpy/from_numpy need a texture")
        dtype, channels = numpy_layout(format)
        width = max(1, self.handle.width >> mip)
        height = max(1, self.handle.height >> mip)
        if isinstance(self, Texture3D):
            depth = max(1, self.handle.depth >> mip)
            return numpy, numpy.dtype(dtype), depth, (depth, height, width, channels)
        if isinstance(self, Texture1D):
            return numpy, numpy.dtype(dtype), 1, (width, channels)
        return numpy, numpy.dtype(dtype), 1, (height, width, channels)

    def to_numpy(self, mip=0, slice=0, plane=PLANE_ALL):
        """The texels of one mip of one slice as a new numpy array, read through a temporary
        readback buffer: shape (height, width, channels) for a Texture2D, (width, channels) for
        a Texture1D, (depth, height, width, channels) for a Texture3D, row padding removed.
        dtype and channels come from the format (``formats.numpy_layout``); channels are in
        the format's order (B first for BGRA). To read every frame keep a readback buffer and
        use ``Buffer.numpy()`` instead."""
        numpy, dtype, depth, shape = self._numpy_shape(mip)
        l = self.plane_layout(mip, plane)
        # a 3D mip is copied whole: its depth slices follow each other, row after row
        packed, rows = l.blocks_wide * l.block_size, l.blocks_high * depth
        staging = Buffer(max(l.size, l.row_pitch * rows), HEAP_READBACK, device=self.device)
        self.copy_to(staging, src_mip=mip, src_slice=slice, src_plane=plane)
        raw = staging.readback_numpy()
        if l.row_pitch != packed:
            # rows at row_pitch, each `packed` bytes long (the last one may lack its padding)
            raw = numpy.ascontiguousarray(numpy.lib.stride_tricks.as_strided(raw, shape=(rows, packed), strides=(l.row_pitch, 1)))
        return raw.reshape(-1)[: rows * packed].view(dtype).reshape(shape)

    def from_numpy(self, array, mip=0, slice=0, plane=PLANE_ALL):
        """Write an array of ``to_numpy``'s shape and dtype into one mip of one slice, through a
        temporary upload buffer. The channel axis may be left out for 1-channel formats."""
        numpy, dtype, depth, shape = self._numpy_shape(mip)
        array = numpy.asarray(array)
        if array.dtype != dtype:
            raise ValueError("the texture holds {0}, the array is {1}".format(dtype, array.dtype))
        if array.shape != shape and not (shape[-1] == 1 and array.shape == shape[:-1]):
            raise ValueError("mip {0} of the texture is {1}, the array is {2}".format(mip, shape, array.shape))
        l = self.plane_layout(mip, plane)
        rows = l.blocks_high * depth
        staging = Buffer(max(l.size, l.row_pitch * rows), HEAP_UPLOAD, device=self.device)
        staging.upload2d(numpy.ascontiguousarray(array), l.row_pitch, l.blocks_wide, rows, l.block_size)
        staging.copy_to(self, dst_mip=mip, dst_slice=slice, dst_plane=plane)

    def bind_tiles(self, tiles):
        """Map (or unmap) many tiles in one queue operation and wait: ``tiles`` is a list of
        ``(x, y, z, heap)`` or ``(x, y, z, heap, heap_offset, slice)``, heap None to unmap."""
        self.handle.bind_tiles(self._tiles(tiles))

    def bind_tiles_submit(self, tiles):
        """``bind_tiles`` without waiting; returns a ``Fence``. Work submitted later is ordered
        after the mappings."""
        return self.handle.bind_tiles(self._tiles(tiles), submit=True)

    async def bind_tiles_async(self, tiles):
        await self.bind_tiles_submit(tiles)

    @staticmethod
    def _tiles(tiles):
        out = []
        for t in tiles:
            t = tuple(t) + (0, 0)[max(0, len(t) - 4) :]
            x, y, z, heap, heap_offset, slice = t[:6]
            out.append((x, y, z, heap.handle if heap is not None else None, heap_offset, slice))
        return out

    @property
    def tiles_x(self):
        return self.handle.tiles_x

    @property
    def tiles_y(self):
        return self.handle.tiles_y

    @property
    def tiles_z(self):
        return self.handle.tiles_z

    @property
    def tile_width(self):
        return self.handle.tile_width

    @property
    def tile_height(self):
        return self.handle.tile_height

    @property
    def tile_depth(self):
        return self.handle.tile_depth


def import_shared_texture(shared, device=None):
    """A Texture1D, Texture2D or Texture3D of ``device`` over the memory of a ``SharedMemory``
    another device exported from a shared texture, which describes it (size, format, slices,
    mips): the same pixels, no copy. As ``Buffer.import_shared`` for the rest."""
    if not isinstance(shared, SharedMemory):
        raise TypeError("expected a SharedMemory, not {0}".format(type(shared).__name__))
    device = device if device else get_current_device()
    cls = {1: Texture1D, 2: Texture2D, 3: Texture3D}.get(shared.dimension)
    if cls is None:
        raise ValueError("the shared memory holds a buffer, not a texture")
    self = cls.__new__(cls)
    self.device = device
    self.heap = None
    self.format = shared.format
    self.handle = device.import_texture(shared)
    if shared.handle_type == SHARED_HANDLE_OPAQUE_FD:
        shared.detach()
    return self


def create_cross_device_buffer(size, devices, stride=0, format=0):
    """One block of system RAM as a ``Buffer`` of each of ``devices`` (two or more, of any
    vendor, each with ``has_cross_device_buffers``), in their order: what one GPU writes, the
    others and the CPU (``map``, ``upload``, ``readback``) read with no copy.

    Wait for the GPU's work before reading or writing the memory from the CPU, as with
    HEAP_READBACK buffers.

    compushady cannot see that the buffers are the same memory. Before a device reads what
    another wrote, or writes what another still reads or writes, make its queue wait for that
    work, or the data may be old or wrong::

        fence = on_first.dispatch_submit(64, 64, 1)
        second.queue(QueueKind.MAIN).wait(fence)
        on_second.dispatch_submit(64, 64, 1)

    Every GPU access crosses the PCIe bus: copy the data to a ``Buffer`` of the device's own for
    shaders that read it many times. Acceleration structures are not built from these buffers."""
    from compushady._native import create_cross_device_buffer as create

    devices = list(devices)
    buffers = []
    for device, handle in zip(devices, create(devices, size, stride, format)):
        buffer = Buffer.__new__(Buffer)
        buffer.device = device
        buffer.heap = None
        buffer.shared = False
        buffer.handle = handle
        buffers.append(buffer)
    return buffers


class Buffer(Resource):
    def __init__(
        self,
        size,
        heap_type=HEAP_DEFAULT,
        stride=0,
        format=0,
        heap=None,
        heap_offset=0,
        sparse=False,
        device=None,
        shared=False,
    ):
        """``shared``: the buffer's memory can be exported (``export_shared``, ``device_memory()``):
        HEAP_DEFAULT only, not sparse or in a heap, on a device with ``has_shared_memory``."""
        self.device = device if device else get_current_device()
        self.heap = heap
        self.shared = bool(shared)
        self.handle = self.device.create_buffer(
            heap_type,
            size,
            stride,
            format,
            heap.handle if heap else None,
            heap_offset,
            sparse,
            shared,
        )

    @classmethod
    def import_shared(cls, shared, size=None, stride=0, format=0, device=None):
        """A Buffer of ``device`` over the memory of a ``SharedMemory`` another device exported
        (``export_shared``): the same bytes, no copy. ``size`` None: the exporter's. Vulkan
        imports Vulkan and D3D12 memory, D3D12 imports D3D12 memory, of the same GPU. The
        handle stays the ``SharedMemory``'s to close, except a file descriptor (Linux), which
        the import takes over."""
        if not isinstance(shared, SharedMemory):
            raise TypeError("expected a SharedMemory, not {0}".format(type(shared).__name__))
        self = cls.__new__(cls)
        self.device = device if device else get_current_device()
        self.heap = None
        self.shared = True
        self.handle = self.device.import_buffer(shared, shared.resource_size if size is None else size, stride, format)
        if shared.handle_type == SHARED_HANDLE_OPAQUE_FD:
            shared.detach()
        return self

    def device_memory(self, device_id=None):
        """The memory of a ``shared`` buffer mapped into the compute API of its GPU's vendor,
        CUDA on NVIDIA and HIP on AMD (``compushady.cuda.CudaMemory``, whose ``vendor`` is
        "cuda" or "hip"): a device pointer, ``__cuda_array_interface__`` and DLPack on a CUDA
        or ROCm device, with no copy. Mapped once and kept; the mapping and what is made from
        it keep the buffer alive. ``device_id``: the CUDA or HIP ordinal of this buffer's GPU,
        when it cannot be told."""
        from . import cuda

        if not getattr(self, "shared", False) or getattr(self, "_parent", None) is not None:
            raise ValueError("only buffers created with shared=True have their device memory mapped (not their views)")
        memory = getattr(self, "_device_memory", None)
        if memory is None or memory.closed:
            memory = self._device_memory = cuda.CudaMemory(self.handle, device_id)
        return memory

    @property
    def __cuda_array_interface__(self):
        """Shared buffers only (an AttributeError otherwise, or without CUDA or HIP): flat uint8."""
        from . import cuda

        if not getattr(self, "shared", False):
            raise AttributeError("__cuda_array_interface__ (the buffer was not created with shared=True)")
        try:
            return self.device_memory().__cuda_array_interface__
        except (cuda.CudaError, ValueError) as e:
            raise AttributeError("__cuda_array_interface__ ({0})".format(e))

    @classmethod
    def adopt(cls, device, native, size, heap_type=HEAP_DEFAULT, stride=0, format=0, owner=None):
        """A Buffer exported by another copy of compushady sharing `device` (see Device.adopt).
        `owner` is kept referenced: pass the exporting object so it outlives this one."""
        self = cls.__new__(cls)
        self.device = device
        self.heap = None
        self.shared = False
        self.handle = device.adopt_buffer(native, size, heap_type, stride, format, owner)
        return self

    def upload(self, data, offset=0):
        self.handle.upload(data, offset)

    def upload2d(self, data, pitch=None, width=None, height=None, bytes_per_pixel=None, texture=None, mip=0, plane=PLANE_ALL):
        """Rows of ``data`` laid out with ``pitch``. With ``texture``, the pitch and the size in
        blocks come from ``texture.plane_layout(mip, plane)``; for compressed formats ``width``
        and ``height`` count blocks and ``bytes_per_pixel`` is the block size."""
        pitch, width, height, bytes_per_pixel = _rows(pitch, width, height, bytes_per_pixel, texture, mip, plane)
        return self.handle.upload2d(data, pitch, width, height, bytes_per_pixel)

    def upload_chunked(self, data, stride, filler):
        return self.handle.upload_chunked(data, stride, filler)

    def readback(self, buffer_or_size=0, offset=0):
        if isinstance(buffer_or_size, int):
            return self.handle.readback(buffer_or_size, offset)
        self.handle.readback_to_buffer(buffer_or_size, offset)

    def readback2d(self, pitch=None, width=None, height=None, bytes_per_pixel=None, texture=None, mip=0, plane=PLANE_ALL):
        """``upload2d`` in reverse: the rows, without their padding."""
        pitch, width, height, bytes_per_pixel = _rows(pitch, width, height, bytes_per_pixel, texture, mip, plane)
        return self.handle.readback2d(pitch, width, height, bytes_per_pixel)

    def map(self):
        """A memoryview (format 'B') of the buffer's own memory: no copy in either direction.
        HEAP_UPLOAD, HEAP_READBACK and cross-device buffers only, not range views.
        Writable for upload and cross-device buffers; read-only for readback buffers on
        Python 3.8+ (on older versions do not write it). The view keeps the buffer alive.
        Readback memory shows what finished work wrote."""
        if getattr(self, "_parent", None) is not None:
            raise ValueError("views cannot be mapped: map the buffer itself")
        return self.handle.map(self.handle.heap_type == HEAP_READBACK)

    def numpy(self, dtype="uint8", shape=None, offset=0):
        """A numpy array over the mapped memory (``map()``): no copy, and writes to the array
        are writes to the buffer. ``shape`` None: one dimension, as many whole elements as fit
        after ``offset``. Read-only for readback buffers."""
        numpy = _numpy()
        dtype = numpy.dtype(dtype)
        view = self.map()
        count = (view.nbytes - offset) // dtype.itemsize if shape is None else int(numpy.prod(shape))
        array = numpy.frombuffer(view, dtype=dtype, count=count, offset=offset)
        if self.handle.heap_type == HEAP_READBACK:
            array.flags.writeable = False
        return array if shape is None else array.reshape(shape)

    def dlpack(self, dtype="uint8", shape=None, offset=0):
        """The buffer's memory as an object ``from_dlpack`` of numpy, torch and other DLPack
        consumers wraps with no copy: elements of ``dtype`` (a name such as "float32", or a
        numpy or torch dtype) in ``shape``. ``shape`` None: one dimension, as many whole
        elements as fit after ``offset``. The consumer's array keeps the buffer alive. The
        buffer itself is such an object too, of flat uint8.

        It is the mapped memory (``map()``) of upload and readback buffers, on the CPU
        (read-only for readback buffers), and the device memory (``device_memory()``) of
        ``shared`` buffers, on the GPU."""
        from . import _dlpack

        if getattr(self, "shared", False):
            # a CUDA or ROCm tensor (and __cuda_array_interface__), see device_memory()
            return self.device_memory().view(dtype, shape, offset)
        self.map()  # refuses what cannot be mapped
        return _dlpack.View(self, dtype, shape, offset, self.handle.heap_type == HEAP_READBACK)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """The DLPack capsule of ``dlpack()``. A consumer older than DLPack 1.0 (no
        ``max_version``) cannot be told that readback memory is read-only: it gets a copy,
        or a BufferError with ``copy=False``."""
        return self.dlpack().__dlpack__(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def __dlpack_device__(self):
        if getattr(self, "shared", False):
            return self.device_memory().__dlpack_device__()  # (kDLCUDA or kDLROCM, ordinal)
        return (1, 0)  # kDLCPU: the mapping is system memory

    def upload_numpy(self, array, offset=0):
        """``upload`` of an array of any shape (copied first only when not contiguous)."""
        self.upload(_numpy().ascontiguousarray(array), offset)

    def readback_numpy(self, dtype="uint8", shape=None, offset=0):
        """``readback`` into a new array that owns its memory (one copy). ``shape`` None: one
        dimension, as many whole elements as fit after ``offset``."""
        numpy = _numpy()
        dtype = numpy.dtype(dtype)
        count = (self.size - offset) // dtype.itemsize if shape is None else int(numpy.prod(shape))
        out = numpy.empty(count, dtype=dtype)
        if count:
            self.readback(out, offset)
        return out if shape is None else out.reshape(shape)

    def view(self, offset=0, size=0, stride=0, format=0):
        """A range view of the buffer: ``size`` bytes (0: to the end) at ``offset``, with its own
        ``stride`` (structured) or ``format`` (typed; 0: the buffer's), bound like a buffer as
        CBV, SRV or UAV, by name and in a ``DescriptorHeap``. ``offset`` is a multiple of
        ``device.min_buffer_view_offset_alignment`` and of the element size, and of 256 to be
        bound as a CBV. The view keeps the buffer alive and is tracked as the whole buffer; it
        cannot be copied, read back, uploaded to, or used for indirect arguments or index
        buffers, and a view of a view is an error (ValueError)."""
        view = self.__class__.__new__(self.__class__)
        view.device = self.device
        view.heap = None
        view.handle = self.handle.buffer_view(offset, size, stride, format)
        view.shared = False  # a view exports nothing
        view._parent = self
        return view


class Texture1D(Resource):
    def __init__(
        self,
        width,
        format,
        heap=None,
        heap_offset=0,
        slices=1,
        sparse=False,
        device=None,
        mips=1,
        mutable_format=False,
        shared=False,
    ):
        self.device = device if device else get_current_device()
        self.heap = heap
        if mips == 0:
            mips = width.bit_length()
        self.format = format
        self.handle = self.device.create_texture1d(
            width, format, heap.handle if heap else None, heap_offset, slices, sparse, mips, mutable_format, shared
        )

    @property
    def width(self):
        return self.handle.width

    @property
    def slices(self):
        return self.handle.slices

    @property
    def row_pitch(self):
        return self.handle.row_pitch


class Texture2D(Resource):
    def __init__(
        self,
        width,
        height,
        format,
        heap=None,
        heap_offset=0,
        slices=1,
        sparse=False,
        device=None,
        mips=1,
        mutable_format=False,
        shared=False,
        samples=1,
        subsampled=False,
    ):
        """``mips``: mip levels (0 for the whole chain down to 1x1). ``shared``: the texture's
        memory can be exported (``export_shared``): not sparse, in a heap, depth or planar, on
        a device with ``has_shared_memory``. ``samples``: samples per pixel (2, 4 or 8, one of
        ``get_sample_counts(format)``) of a multisampled render or depth target, which is drawn
        into, read sample by sample (``Texture2DMS``) and resolved (``resolve_to``): it has one
        mip and one slice and takes no upload, readback, copy or UAV. ``subsampled``: a target
        of render passes with a density map (``DensityMap``) that the device keeps at the
        densities it was drawn with, where ``device.density_map_limits.plain_targets`` is
        False: one mip and one sample, drawn into and read as an SRV through a
        ``Sampler(subsampled=True)``, never copied, read back, presented or bound as a UAV
        (NotImplementedError without ``device.has_density_map``)."""
        self.device = device if device else get_current_device()
        self.heap = heap
        if mips == 0:
            mips = max(width, height).bit_length()
        self.format = format
        self.handle = self.device.create_texture2d(
            width,
            height,
            format,
            heap.handle if heap else None,
            heap_offset,
            slices,
            sparse,
            mips,
            mutable_format,
            shared,
            samples,
            subsampled,
        )

    def compress(self, format):
        """A block-compressed copy of this texture, encoded on the GPU: a new ``Texture2D`` of
        ``format`` with the same size, mips and slices. ``format`` is ``BC1_UNORM``,
        ``BC3_UNORM``, ``BC7_UNORM`` or ``ASTC_4X4_UNORM`` (each also ``_SRGB``), ``BC4_UNORM``
        (the red channel) or ``BC5_UNORM`` (red and green), and one the device has
        (``get_format_caps``; NotImplementedError otherwise). This texture has one sample and
        a format shaders read as floats; its values are clamped to 0..1 and BC1 drops alpha.

        The encoders are the fast kind, for textures made at run time: BC7 uses its mode 6
        only and ASTC one partition. Every mip is encoded from the same mip of this texture
        (``generate_mips`` fills them first if they are empty). Waits for the result."""
        texture = Texture2D.__new__(Texture2D)
        texture.device = self.device
        texture.heap = None
        texture.format = format
        texture.handle = self.device.compress_texture(self.handle, format)
        return texture

    @classmethod
    def adopt(cls, device, native, width, height, format, owner=None, slices=1, mips=1, mutable_format=False):
        """A Texture2D exported by another copy of compushady sharing `device` (see Device.adopt).
        `owner` is kept referenced: pass the exporting object so it outlives this one.
        `slices`, `mips` (0 for the whole chain) and `mutable_format` describe the exported texture."""
        from compushady import _native

        if mips == 0:
            mips = max(width, height).bit_length()
        self = cls.__new__(cls)
        self.device = device
        self.heap = None
        self.format = format
        self.handle = device.adopt_texture(native, _native._TextureDesc(2, width, height, 1, slices, mips, format, 0, 1 if mutable_format else 0), owner)
        return self

    @property
    def width(self):
        return self.handle.width

    @property
    def height(self):
        return self.handle.height

    @property
    def slices(self):
        return self.handle.slices

    @property
    def samples(self):
        """Samples per pixel (1 unless the texture was created with ``samples``)."""
        return self.handle.samples

    @property
    def row_pitch(self):
        return self.handle.row_pitch


class Texture3D(Resource):
    def __init__(
        self,
        width,
        height,
        depth,
        format,
        heap=None,
        heap_offset=0,
        sparse=False,
        device=None,
        mips=1,
        mutable_format=False,
        shared=False,
    ):
        self.device = device if device else get_current_device()
        self.heap = heap
        if mips == 0:
            mips = max(width, height, depth).bit_length()
        self.format = format
        self.handle = self.device.create_texture3d(
            width,
            height,
            depth,
            format,
            heap.handle if heap else None,
            heap_offset,
            sparse,
            mips,
            mutable_format,
            shared,
        )

    @property
    def width(self):
        return self.handle.width

    @property
    def height(self):
        return self.handle.height

    @property
    def depth(self):
        return self.handle.depth

    @property
    def row_pitch(self):
        return self.handle.row_pitch


class VideoEncoder(object):
    """H.264 encoder of NV12 Texture2D pictures (Annex B access units), on D3D12, Metal and
    Vulkan. A Vulkan device needs its video queue: set ``COMPUSHADY_VIDEO=1`` before the first
    device is made.
    An adopted Vulkan device gets its video queue from the exporting device (if that one was
    created with it), regardless of the adopter's ``COMPUSHADY_VIDEO``.
    Raises NotImplementedError where there is no encoder."""

    def __init__(self, width, height, bitrate=8000000, fps=30, gop=60, device=None):
        self.device = device if device else get_current_device()
        self.width = width
        self.height = height
        self.handle = self.device.create_video_encoder(width, height, fps, bitrate, gop)

    def picture(self):
        """An NV12 Texture2D of this encoder's size, on its device."""
        from compushady.formats import NV12

        return Texture2D(self.width, self.height, NV12, device=self.device)

    def encode(self, picture, force_idr=False):
        """The access unit (Annex B bytes) of ``picture``, an IDR frame when ``force_idr``."""
        return self.handle.encode(picture.handle, bool(force_idr))


def video_info(data, codec="h264"):
    """What the headers in ``data`` (a stream, or its first access unit) say, ``codec`` being
    "h264" or "h265" (in Annex B, with start codes) or "av1" (the low overhead format of .obu
    files): ``width``, ``height`` and ``max_references`` to create a ``VideoDecoder`` with,
    ``max_reorder`` (how many pictures can be decoded before one that is shown before them),
    ``full_range`` (luma from 0 to 255, not 16 to 235) and ``bits`` (of a sample, 8 or 10, for
    ``VideoDecoder`` too)."""
    from compushady._native import video_info as info

    return info(data, codec)


def video_access_units(stream, codec="h264"):
    """The access units of a whole stream (as ``video_info`` takes it), one for each picture
    shown, as bytes."""
    from compushady._native import video_access_units as access_units

    return access_units(stream, codec)


class VideoDecoder(object):
    """Decoder of a ``codec``, "h264", "h265" or "av1", into NV12 Texture2D pictures (P010 for
    streams of 10 ``bits``, which are H.265 or AV1), on D3D12, Metal (not AV1) and Vulkan (which needs ``COMPUSHADY_VIDEO=1``, as for ``VideoEncoder``).
    ``video_info`` gives the arguments for a stream. Raises NotImplementedError where there is no
    decoder."""

    def __init__(self, width, height, max_references=16, device=None, codec="h264", bits=8):
        self.device = device if device else get_current_device()
        self.width = width
        self.height = height
        self.codec = codec
        self.bits = bits
        self.handle = self.device.create_video_decoder(width, height, max_references, codec, bits)

    def picture(self):
        """An NV12 Texture2D of this decoder's size (P010 for 10 bits), on its device."""
        from compushady.formats import NV12, P010

        return Texture2D(self.width, self.height, P010 if self.bits == 10 else NV12, device=self.device)

    def decode(self, access_unit, picture):
        """Decode the stream's next access unit (bytes, as ``video_access_units`` gives them) into ``picture``. Returns
        ``(order, key)``: ``order`` grows from a picture to the next one shown (with B frames
        pictures are not decoded in that order), ``key`` is True where decoding can start.
        After an error, go on from a key frame."""
        return self.handle.decode(access_unit, picture.handle)


class Swapchain:
    def __init__(
        self, window_handle, format, num_buffers=3, device=None, width=0, height=0, color_space=None,
        present_mode=None, frame_latency=None
    ):
        """``color_space``: "srgb", "scrgb" (linear values in R16G16B16A16_FLOAT, 1.0 is SDR
        white) or "hdr10" (PQ-encoded BT.2020 values in R10G10B10A2_UNORM): exactly that
        colour space with exactly ``format``, or NotImplementedError when the window's display
        does not take the pair now (``Device.surface_formats`` lists those it takes). None, as
        before: SDR, converting from ``format`` when the window has another; on D3D12
        R10G10B10A2_UNORM is HDR10 and R16G16B16A16_FLOAT scRGB, as they always were.
        ``present`` to an HDR swapchain takes textures of its format only: nothing is tone
        mapped.

        ``present_mode``: "vsync" (None is the same: ``present`` waits for the display, one
        frame per refresh), "immediate" (no wait, the picture may tear) or "mailbox" (no
        wait, the display shows the newest frame at each refresh). It is fixed for the life
        of the swapchain; a mode ``Device.surface_present_modes`` does not list for the
        window is a NotImplementedError.

        ``frame_latency``: 1 to 16, how many presented frames may still be on their way to the
        display when ``wait_frame`` returns (None: no frame pacing, and no ``wait_frame``).
        NotImplementedError without ``device.has_frame_pacing``."""
        self.device = device if device else get_current_device()
        self.handle = self.device.create_swapchain(
            window_handle, format, num_buffers, width, height, color_space, present_mode, frame_latency
        )
        self._images = []

    @property
    def format(self):
        """The format of the swapchain images."""
        return self.handle.format

    @property
    def color_space(self):
        """"srgb", "scrgb" or "hdr10": what was chosen."""
        return self.handle.color_space

    @property
    def present_mode(self):
        """"vsync", "immediate" or "mailbox": what the swapchain was created with."""
        return self.handle.present_mode

    def wait_frame(self, timeout=1.0):
        """Wait until the swapchain wants the next frame: until fewer than ``frame_latency``
        presented frames are still on their way to the display. Call it once a frame, before
        reading the input and recording. False when ``timeout`` seconds passed first (a
        minimized window may show nothing for long). ValueError for a swapchain created
        without a ``frame_latency``."""
        return self.handle.wait_frame(timeout)

    def display_info(self):
        """The display the window is on now: a ``DisplayInfo`` with ``hdr`` and, where the
        system reports them (None otherwise), ``max_luminance``, ``max_full_frame_luminance``,
        ``min_luminance``, ``sdr_white`` (nits) and ``edr_headroom``."""
        return self.handle.display_info()

    def set_hdr_metadata(
        self,
        max_mastering_luminance=1000.0,
        min_mastering_luminance=0.001,
        max_content_light_level=1000.0,
        max_frame_average_light_level=400.0,
        red=(0.708, 0.292),
        green=(0.170, 0.797),
        blue=(0.131, 0.046),
        white=(0.3127, 0.3290),
    ):
        """Describe the content of an HDR swapchain to the display: luminances in nits, CIE xy
        chromaticities of the mastering display (BT.2020 and D65 by default)."""
        self.handle.set_hdr_metadata(
            red, green, blue, white, max_mastering_luminance, min_mastering_luminance, max_content_light_level, max_frame_average_light_level
        )

    @property
    def width(self):
        return self.handle.width

    @property
    def height(self):
        return self.handle.height

    def present(self, resource, x=0, y=0):
        self.handle.present(resource.handle, x, y)

    def acquire(self):
        """The swapchain image to draw the next frame into, for ``present_acquired``: a
        Texture2D of the swapchain's size and format that command lists render to, copy to and
        from and (where the backend allows) read in shaders; no copy and no submission of its
        own. Each image is the same Texture2D object every time it comes back, so what was made
        for it can be kept. Calling it again before presenting gives the same texture. Its
        contents are undefined: clear or overwrite all of it. When ``out_of_date`` turns True
        (the window was resized), drop the textures it gave and what was made for them: the next
        ``acquire`` gives images of the new size once nothing holds the old ones. NotImplementedError on KMS swapchains."""
        return _acquired_texture(self._images, self.handle, self.handle.acquire, self.device, self.format)

    def present_acquired(self):
        """Present the image ``acquire`` gave once the work submitted so far is done."""
        self.handle.present_acquired()

    @property
    def out_of_date(self):
        """The images no longer have the window's size (see ``acquire``)."""
        return self.handle.out_of_date


def _acquired_texture(cache, swapchain_handle, acquire, device, format):
    """The Texture2D of the image ``acquire()`` gives: the one in ``cache`` for the same image,
    else a new one added to it (``cache`` is emptied when the images are out of date)."""
    if swapchain_handle.out_of_date:
        del cache[:]
    handle = acquire()
    for texture in cache:
        if texture.handle.same(handle):
            return texture
    if cache and (cache[0].width, cache[0].height) != (handle.width, handle.height):
        del cache[:]
    texture = Texture2D.__new__(Texture2D)
    texture.device = device
    texture.heap = None
    texture.format = format
    texture.handle = handle
    cache.append(texture)
    return texture


class Sampler(_Labelled):
    def __init__(
        self,
        address_mode_u=SAMPLER_ADDRESS_MODE_WRAP,
        address_mode_v=SAMPLER_ADDRESS_MODE_WRAP,
        address_mode_w=SAMPLER_ADDRESS_MODE_WRAP,
        filter_min=SAMPLER_FILTER_POINT,
        filter_mag=SAMPLER_FILTER_POINT,
        device=None,
        filter_mip=SAMPLER_FILTER_POINT,
        anisotropy=0,
        compare=None,
        lod_min=0.0,
        lod_max=None,
        border=SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK,
        subsampled=False,
    ):
        """``anisotropy`` 2..16 needs every filter linear; ``compare`` (COMPARE_*) makes a
        comparison sampler (``SamplerComparisonState``); ``lod_max`` None is no clamp;
        ``border`` is the colour of ``SAMPLER_ADDRESS_MODE_BORDER``. ``subsampled``: the
        sampler reads textures created with ``subsampled=True`` and only those: both filters
        alike, ``filter_mip`` point, clamp or border addressing, no anisotropy, no comparison
        (NotImplementedError without ``device.has_density_map``)."""
        self.device = device if device else get_current_device()
        self.handle = self.device.create_sampler2(
            address_mode_u,
            address_mode_v,
            address_mode_w,
            filter_min,
            filter_mag,
            filter_mip,
            anisotropy,
            compare,
            lod_min,
            3.4028234663852886e38 if lod_max is None else lod_max,
            border,
            subsampled,
        )


class Heap(_Labelled):
    def __init__(self, heap_type, size, device=None):
        self.device = device if device else get_current_device()
        self.handle = self.device.create_heap(heap_type, size)

    @property
    def size(self):
        return self.handle.size

    @property
    def heap_type(self):
        return self.handle.heap_type


_CLASS_LETTERS = {"cbv": "b", "srv": "t", "uav": "u", "sampler": "s"}


def _reflection(shader):
    """The resources ``shader`` uses (what a pipeline must be given)."""
    from compushady._native import reflect

    reflection = getattr(shader, "reflection", None)
    return dict(reflection) if reflection is not None else reflect(shader, used=True)


def _declared(shader):
    """Every resource ``shader`` declares, used or not."""
    from compushady._native import reflect

    declared = getattr(shader, "declared", None)
    return dict(declared) if declared is not None else reflect(shader)


def _resolve_bindings(shaders, bindings, cbv, srv, uav, samplers):
    """``bindings`` ({name: resource or sampler}) to slot lists, using the shaders' reflection.

    Returns ``(cbv, srv, uav, samplers, names)``; with no ``bindings`` the lists are returned
    as given and ``names`` is None."""
    if not bindings:
        return cbv, srv, uav, samplers, None
    if cbv or srv or uav or samplers:
        raise ValueError("give resources either by name (bindings) or by slot (cbv, srv, uav, samplers), not both")
    names = {}
    # The stages reading each name.
    readers = {}
    for stage, shader in enumerate(shaders):
        for name, binding in _reflection(shader).items():
            readers.setdefault(name, []).append(stage)
            if name in names and names[name] != binding:
                raise ValueError(
                    "'{0}' is {1}{2} in one stage and {3}{4} in another".format(
                        name, _CLASS_LETTERS[names[name][0]], names[name][1], _CLASS_LETTERS[binding[0]], binding[1]
                    )
                )
            names[name] = binding
    # A name the shaders declare but do not use goes to its slot, as before the use was
    # reflected (the lists are dense: it may fill what would be a hole); one they do not
    # declare is refused.
    unused = [name for name in bindings if name not in names]
    if unused:
        declared = {}
        for shader in shaders:
            declared.update(_declared(shader))
        used = dict(names)
        for name in unused:
            if name in declared and declared[name] not in used.values():
                names[name] = declared[name]
    slots = {"cbv": {}, "srv": {}, "uav": {}, "sampler": {}}
    for name, item in bindings.items():
        if name not in names:
            raise ValueError(
                "the shader has no resource called '{0}' (unused resources are removed by the compiler; known: {1})".format(
                    name, ", ".join(sorted(names))
                )
            )
        cls, slot = names[name]
        if (cls == "sampler") != isinstance(item, Sampler):
            raise ValueError(
                "'{0}' is {1}{2}: pass a {3}".format(name, _CLASS_LETTERS[cls], slot, "Sampler" if cls == "sampler" else "resource")
            )
        slots[cls][slot] = item
    # Every resource the shaders read must be named, wherever its slot is (as in Rust).
    order = {"cbv": 0, "srv": 1, "uav": 2, "sampler": 3}
    unbound = sorted((b for n, b in names.items() if n in readers and b[1] not in slots[b[0]]), key=lambda b: (order[b[0]], b[1]))
    if unbound:
        labels = []
        for cls, s in unbound:
            name = [n for n, b in names.items() if b == (cls, s) and n in readers][0]
            stages = readers[name]
            where = "stage {0}".format(stages[0]) if len(stages) == 1 else "stages " + " and ".join(str(x) for x in stages)
            labels.append("{0}{1} ('{2}', {3})".format(_CLASS_LETTERS[cls], s, name, where))
        raise ValueError(
            "no resource for {0}: the shader reads {1} but none {2} bound".format(", ".join(labels), *(("it", "is") if len(labels) == 1 else ("them", "are")))
        )
    # Slots no resource of the shader has (dropped by the compiler): the lists given to the
    # native API are dense, so these cannot be left.
    holes = []
    for cls, by_slot in slots.items():
        holes += ["{0}{1}".format(_CLASS_LETTERS[cls], s) for s in range(max(by_slot) + 1) if s not in by_slot] if by_slot else []
    if holes:
        raise ValueError("holes at {0}: no resource of the shader is there (unused ones are removed by the compiler), and these lists cannot leave one".format(", ".join(holes)))
    lists = {}
    for cls, by_slot in slots.items():
        lists[cls] = [by_slot[s] for s in sorted(by_slot)]
    return lists["cbv"], lists["srv"], lists["uav"], lists["sampler"], names


class _NamedBind(_Labelled):
    """``bind(name, resource)`` for pipelines created with named ``bindings``."""

    _names = None

    def bind(self, name, resource):
        if self._names is None:
            raise ValueError("rebinding by name needs a pipeline created with bindings={...}")
        if name not in self._names:
            raise ValueError("the shader has no resource called '{0}'".format(name))
        cls, slot = self._names[name]
        if cls == "sampler":
            raise ValueError("'{0}' is a sampler: samplers cannot be rebound".format(name))
        getattr(self, "bind_" + cls)(slot, resource)


class DescriptorHeap(_Labelled):
    """An application-owned descriptor heap (modern bindless): resources and samplers are
    registered once and get a stable index; every pipeline created with ``heap=`` reads them
    from HLSL (Shader Model 6.6) with ``ResourceDescriptorHeap[i]`` / ``SamplerDescriptorHeap[i]``,
    indices passed in push constants or buffers.

    ``remove`` keeps an index (and its resource) reserved until the GPU work submitted with the
    heap so far has completed; ``set_*`` overwrite an index in place after waiting for that work
    (add a new entry and remove the old one to swap without stalling)."""

    def __init__(self, resources=65536, samplers=256, device=None):
        self.device = device if device else get_current_device()
        self.handle = self.device.create_descriptor_heap(resources, samplers)

    def add_cbv(self, resource):
        return self.handle.add(0, resource.handle)

    def add_srv(self, resource):
        return self.handle.add(1, resource.handle)

    def add_uav(self, resource):
        return self.handle.add(2, resource.handle)

    def add_sampler(self, sampler):
        return self.handle.add_sampler(sampler.handle)

    def set_cbv(self, index, resource):
        self.handle.set(index, 0, resource.handle)

    def set_srv(self, index, resource):
        self.handle.set(index, 1, resource.handle)

    def set_uav(self, index, resource):
        self.handle.set(index, 2, resource.handle)

    def set_sampler(self, index, sampler):
        self.handle.set_sampler(index, sampler.handle)

    def remove(self, index):
        self.handle.remove(index)

    def remove_sampler(self, index):
        self.handle.remove(index, sampler=True)

    @property
    def resources(self):
        """Resource indices in use."""
        return self.handle.info()[0]

    @property
    def samplers(self):
        """Sampler indices in use."""
        return self.handle.info()[1]

    @property
    def capacity(self):
        """(resource descriptors, sampler descriptors)."""
        info = self.handle.info()
        return info[2], info[3]


class Compute(_NamedBind):
    def __init__(
        self,
        shader,
        cbv=[],
        srv=[],
        uav=[],
        samplers=[],
        push_size=0,
        bindless=False,
        max_bindless=64,
        device=None,
        bindings=None,
        heap=None,
        dynamic_cbv=None,
    ):
        """``bindings``: resources and samplers by name ({"name": resource}), instead of
        ``cbv``/``srv``/``uav``/``samplers`` by slot. ``heap``: a ``DescriptorHeap`` the shader
        reads every resource from (then no slots, names or bindless, but TLASes in ``srv``, read at
        ``t<slot>``: for devices whose heaps cannot hold them). ``dynamic_cbv``: window
        sizes in bytes (multiples of 16) of dynamic constant buffers, CBV slots
        ``0..len(dynamic_cbv)``, read at the offsets ``CommandList.set_dynamic_offsets`` sets
        (``device.has_dynamic_constant_buffers``; not with ``heap``)."""
        cbv, srv, uav, samplers, self._names = _resolve_bindings([shader], bindings, cbv, srv, uav, samplers)
        self.device = device if device else get_current_device()
        self.handle = self.device.create_compute(
            shader,
            cbv=[resource.handle for resource in cbv],
            srv=[resource.handle for resource in srv],
            uav=[resource.handle for resource in uav],
            samplers=[sampler.handle for sampler in samplers],
            push_size=push_size,
            bindless=max_bindless if bindless else 0,
            heap=heap.handle if heap is not None else None,
            dynamic_cbv=list(dynamic_cbv or []),
        )

    def dispatch(self, x, y, z, push=None, dynamic_offsets=None):
        """Dispatch ``x * y * z`` thread groups and wait. ``dynamic_offsets``: the byte offsets
        of the dynamic constant buffers (one per ``dynamic_cbv`` slot; None: all 0)."""
        if dynamic_offsets is None:
            self.handle.dispatch(x, y, z, push if push else b"")
            return
        command_list = self.device.create_command_list()
        command_list.set_dynamic_offsets(list(dynamic_offsets))
        command_list.dispatch(self.handle, x, y, z, push if push else b"")
        self.device.submit(command_list).wait()

    def dispatch_indirect(self, indirect_buffer, offset=0, push=None):
        """Dispatch with the group counts read from ``indirect_buffer`` at ``offset`` (a multiple
        of 4): 3 uint32 (x, y, z; ``DISPATCH_INDIRECT_ARGS_SIZE`` bytes), on every backend."""
        self.handle.dispatch_indirect(
            indirect_buffer.handle, offset, push if push else b""
        )

    def dispatch_submit(self, x, y, z, push=None):
        """Queue ``dispatch`` without waiting; returns a ``Fence`` (``wait()``, ``done``, ``await``)."""
        return self.handle.dispatch_submit(x, y, z, push if push is not None else b"")

    async def dispatch_async(self, x, y, z, push=None):
        """``dispatch`` as an asyncio coroutine."""
        await self.dispatch_submit(x, y, z, push)

    def dispatch_indirect_submit(self, indirect_buffer, offset=0, push=None):
        return self.handle.dispatch_indirect_submit(indirect_buffer.handle, offset, push if push is not None else b"")

    async def dispatch_indirect_async(self, indirect_buffer, offset=0, push=None):
        await self.dispatch_indirect_submit(indirect_buffer, offset, push)

    def bind_cbv(self, index, cbv):
        self.handle.bind_cbv(index, cbv.handle)

    def bind_srv(self, index, srv):
        self.handle.bind_srv(index, srv.handle)

    def bind_uav(self, index, uav):
        self.handle.bind_uav(index, uav.handle)


from compushady._native import Device  # noqa: E402,F401  (Device.adopt)
from compushady._native import SharedMemory, SHARED_HANDLE_OPAQUE_FD, SHARED_HANDLE_OPAQUE_WIN32, SHARED_HANDLE_D3D12_RESOURCE, SHARED_HANDLE_D3D11_TEXTURE  # noqa: E402,F401
from compushady._native import SharedFence, SharedTimeline, SHARED_FENCE_OPAQUE_FD, SHARED_FENCE_OPAQUE_WIN32, SHARED_FENCE_D3D12_FENCE, SHARED_FENCE_METAL_EVENT, SHARED_HANDLE_IOSURFACE  # noqa: E402,F401
from compushady._native import DisplayInfo  # noqa: E402,F401  (Swapchain.display_info)
from compushady._native import Fence  # noqa: E402,F401  (completion of *_submit work)
from compushady._native import ShadingRateLimits, shading_rate_image_value  # noqa: E402,F401  (variable rate shading)
from compushady._native import Queue, QueueKind  # noqa: E402,F401  (Device.queue, CommandList kinds)
from compushady._native import QUERY_OCCLUSION, QUERY_PIPELINE_STATISTICS, PipelineStatistics, Queries  # noqa: E402,F401  (Device.create_queries)
from compushady._native import DensityMapLimits  # noqa: E402,F401  (Device.density_map_limits)
from compushady.formats import R8G8_UNORM as DENSITY_MAP_FORMAT  # noqa: E402,F401  (the format of a DensityMap)
from compushady._native import (  # noqa: E402,F401
    BUILD,
    GEOMETRY_AABBS,
    GEOMETRY_NO_DUPLICATE_ANY_HIT,
    GEOMETRY_NON_OPAQUE,
    GEOMETRY_TRIANGLES,
    INDEX_NONE,
    INSTANCE_FORCE_NON_OPAQUE,
    INSTANCE_FORCE_OPAQUE,
    INSTANCE_FRONT_CCW,
    INSTANCE_NO_CULL,
    PREFER_FAST_BUILD,
    PREFER_FAST_TRACE,
    UPDATE,
    VERTEX_F16X4,
    VERTEX_F32X3,
    VERTEX_SNORM16X4,
    GeometryDesc,
    MICROMAP_BUILD_ALIGNMENT,
    MICROMAP_FOUR_STATE,
    MICROMAP_FULLY_OPAQUE,
    MICROMAP_FULLY_TRANSPARENT,
    MICROMAP_FULLY_UNKNOWN_OPAQUE,
    MICROMAP_FULLY_UNKNOWN_TRANSPARENT,
    MICROMAP_TRIANGLE_SIZE,
    MICROMAP_TWO_STATE,
)


class BlendComponent:
    """``src * src_factor (op) dst * dst_factor`` (BLEND_* factors, BLEND_OP_* operation). The
    default, ``src * ONE + dst * ZERO``, does not blend."""

    def __init__(self, src=BLEND_ONE, dst=BLEND_ZERO, op=BLEND_OP_ADD):
        self.src = src
        self.dst = dst
        self.op = op


class BlendState:
    """Blending of one colour target: ``color`` and ``alpha`` components (None: no blending) and
    the channels written (COLOR_WRITE_*)."""

    def __init__(self, color=None, alpha=None, write_mask=COLOR_WRITE_ALL):
        self.color = color if color is not None else BlendComponent()
        self.alpha = alpha if alpha is not None else BlendComponent()
        self.write_mask = write_mask


class VertexAttribute:
    """One input of a vertex shader: its ``location``, the ``format`` (ATTRIBUTE_*) it has in the
    buffer, and its ``offset`` in bytes into each vertex (or instance).

    The location is ``@location(n)`` in WGSL and ``layout(location = n)`` in GLSL. HLSL inputs
    count from 0 in their order, system values (``SV_VertexID``...) left out."""

    def __init__(self, location, format, offset=0):
        self.location = location
        self.format = format
        self.offset = offset


class VertexBufferLayout:
    """A vertex buffer slot of a ``Rasterizer``: ``stride`` bytes from one vertex to the next (or
    one instance to the next, ``per_instance``), and its ``VertexAttribute`` list."""

    def __init__(self, stride, attributes, per_instance=False):
        self.stride = stride
        self.attributes = attributes
        self.per_instance = per_instance


class DepthBias:
    def __init__(self, constant=0, slope=0.0, clamp=0.0):
        self.constant = constant
        self.slope = slope
        self.clamp = clamp


class DepthState:
    """Depth test (COMPARE_*), whether depth is written, and an optional ``DepthBias``."""

    def __init__(self, compare=COMPARE_LESS, write=True, bias=None):
        self.compare = compare
        self.write = write
        self.bias = bias


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _load(load, size):
    """(C load, clear value) of a render pass target; ``size`` floats in a colour clear, None for depth."""
    if isinstance(load, str):
        if load == LOAD:
            return 0, (0.0,) * (size or 1)
        if load == DONT_CARE:
            return 2, (0.0,) * (size or 1)
    elif size is None and _number(load):
        return 1, (float(load),)
    elif size is not None and isinstance(load, (tuple, list)) and len(load) == size and all(_number(c) for c in load):
        return 1, tuple(float(c) for c in load)
    raise ValueError(
        "a render target load is LOAD, DONT_CARE or a clear value ({0}), not {1!r}".format(
            "a float" if size is None else "{0} floats".format(size), load
        )
    )


def _target(target, size):
    target = tuple(target)
    if len(target) not in (2, 3):
        raise ValueError("a render target is (texture, load) or (texture, load, store)")
    load, clear = _load(target[1], size)
    store = target[2] if len(target) == 3 else True
    return target[0].handle, load, clear if size else clear[0], store


def _depth_target(target):
    """(texture, load[, store[, stencil]]): ``stencil`` is LOAD, DONT_CARE (the default) or a
    clear value, for depth-stencil formats. The default is DontCare because the C API's zero is
    Load, which a depth-only target refuses (ruling R3)."""
    target = tuple(target)
    if len(target) not in (2, 3, 4):
        raise ValueError("a depth target is (texture, load), (texture, load, store) or (texture, load, store, stencil)")
    load, clear = _load(target[1], None)
    store = target[2] if len(target) >= 3 else True
    stencil = target[3] if len(target) == 4 else DONT_CARE
    if isinstance(stencil, str) and stencil == LOAD:
        stencil_load, stencil_clear = 0, 0
    elif isinstance(stencil, str) and stencil == DONT_CARE:
        stencil_load, stencil_clear = 2, 0
    elif isinstance(stencil, int) and not isinstance(stencil, bool) and 0 <= stencil <= 255:
        stencil_load, stencil_clear = 1, stencil
    else:
        raise ValueError("a stencil load is LOAD, DONT_CARE or a clear value in 0..255, not {0!r}".format(stencil))
    return target[0].handle, load, clear[0], store, stencil_load, stencil_clear


def _shading_rate(rate):
    if isinstance(rate, bool) or not isinstance(rate, int) or not SHADING_RATE_1X1 <= rate <= SHADING_RATE_4X4:
        raise ValueError("a shading rate is a SHADING_RATE_* constant, not {0!r}".format(rate))
    return rate


class ShadingRateImage(Texture2D):
    """A shading rate image for render targets of ``target_width`` x ``target_height`` pixels
    (``device.has_shading_rate_image``; NotImplementedError otherwise): an ``R8_UINT`` 2D
    texture with one byte per tile of ``device.shading_rate_limits.image_tile_size`` pixels,
    each the ``shading_rate_image_value`` of a rate. Its ``width`` and ``height`` are in tiles.

    It starts undefined: write every tile, with ``upload_rates``, a copy from a buffer or a
    compute shader (as a UAV), then draw with ``Rasterizer.draw(shading_rate_image=...)`` or
    ``CommandList.set_shading_rate_image``."""

    def __init__(self, target_width, target_height, device=None):
        from compushady.formats import R8_UINT

        self.device = device if device else get_current_device()
        self.heap = None
        self.format = R8_UINT
        self.handle = self.device.create_shading_rate_image(target_width, target_height)

    def upload_rates(self, rates):
        """Write one SHADING_RATE_* per tile, row by row from the top left (``width * height``
        of them), or a single rate for every tile."""
        if isinstance(rates, int):
            rates = [rates] * (self.width * self.height)
        self.device.upload_shading_rates(self.handle, [_shading_rate(r) for r in rates])


class DensityMap(Texture2D):
    """A fragment density map of ``width`` x ``height`` texels (``device.has_density_map``;
    NotImplementedError otherwise): foveated rendering on tile-based GPUs. It is a
    ``DENSITY_MAP_FORMAT`` (``R8G8_UNORM``) 2D texture laid over the targets of a render pass:
    each texel says at what fraction of the resolution its region is shaded (red across, green
    down; 255 is every pixel, 64 a quarter of them). For targets of a given size it has between
    ``device.density_map_limits.min_size(w, h)`` and ``max_size(w, h)`` texels.

    It starts undefined: write every texel (``upload_densities``, or a copy from a buffer),
    create the pipelines of the pass with ``Rasterizer(density_map=True)`` and give the map to
    the pass with ``CommandList.set_density_map``. The device reads the map when the pass is
    recorded: its contents must be there by then, and it is not written again while lists that
    use it wait to be submitted. Densities are a hint: a device rounds them to what it can do.

    With ``slices`` layers each view of a multiview pass has the densities of its own layer
    (each eye its own centre); a map of one layer gives them to every view."""

    def __init__(self, width, height, device=None, slices=1):
        self.device = device if device else get_current_device()
        self.heap = None
        self.format = DENSITY_MAP_FORMAT
        self.handle = self.device.create_density_map(width, height, slices)
        self._slices = slices

    @classmethod
    def adopt(cls, image, width, height, device=None, owner=None, slices=1):
        """The density map someone else made and owns: ``image`` is the ``VkImage`` handle (an
        int) of ``width`` x ``height`` texels an OpenXR runtime hands out for a foveated
        swapchain (``XrSwapchainImageFoveationVulkanFB``), in
        ``VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT``, where it stays. A pass takes it
        with ``CommandList.set_density_map`` like any other map; it is never written or copied
        here (``upload_densities`` raises ValueError), and it must outlive this object and the
        lists that use it. ``owner`` is kept referenced. ``slices``: the layers
        of the image, one per view of a multiview pass. NotImplementedError without
        ``device.has_density_map``."""
        self = cls.__new__(cls)
        self.device = device if device else get_current_device()
        self.heap = None
        self.format = DENSITY_MAP_FORMAT
        self.handle = self.device.adopt_density_map(image, width, height, owner, slices)
        self._slices = slices
        return self

    def upload_densities(self, densities):
        """Write one ``(across, down)`` pair per texel, row by row from the top left
        (``width * height`` of them, layer after layer), or a single pair for every texel: each from just above 0
        (coarsest) to 1 (every pixel). Waits."""
        densities = list(densities)
        if len(densities) == 2 and all(_number(d) for d in densities):
            densities = [densities] * (self.width * self.height * self._slices)
        self.device.upload_densities(self.handle, densities)


class Rasterizer(_NamedBind):
    """A graphics pipeline (the ``rasterizer2`` API): a vertex and a pixel shader drawing
    into ``rtv`` (2D textures of the same size) and an optional ``dsv`` (a ``D32_FLOAT``
    texture), or, with ``rtv_formats`` / ``dsv_format`` and no targets, into the targets of
    ``CommandList.begin_render`` passes.

    Raster state: ``blend`` (one ``BlendState`` per colour target; None: no blending),
    ``depth`` (a ``DepthState``; None: test LESS, depth writes, no bias), ``cull``
    (CULL_*; back faces by default, clockwise is front unless ``ccw``) and ``topology``
    (TOPOLOGY_*; triangle lists by default).

    Vertex shaders read their data from SRVs by ``SV_VertexID`` / ``SV_InstanceID``, or from
    vertex buffers: ``vertex_buffers`` (one ``VertexBufferLayout`` per slot) with
    ``rtv_formats`` / ``dsv_format``, the buffers bound in each render pass by
    ``CommandList.set_vertex_buffer`` (``device.has_vertex_buffers``).

    With ``ms`` (a mesh shader, ``ms_6_5``) instead of ``vs``, and optionally ``amplification``
    (``as_6_5``), it is a mesh pipeline: draw it with ``dispatch_mesh``. Mesh pipelines need
    D3D12 (mesh shader tier 1), Vulkan (VK_EXT_mesh_shader) or Metal 3, otherwise they raise
    NotImplementedError; ``device.mesh_shader_limits`` is None then. Mesh pipelines take no
    raster state here (NotImplementedError).

    With ``hs`` (a hull shader, ``hs_6_0``) and ``ds`` (a domain shader, ``ds_6_0``) beside
    ``vs`` and ``ps`` it is a tessellation pipeline: the vertex shader outputs control points
    and every draw's vertices are patches of ``control_points`` (1 to 32) each. What the
    tessellator makes of a patch is the hull shader's to say: ``topology`` stays
    TOPOLOGY_TRIANGLE_LIST. Not with ``views``. D3D12 and Vulkan only
    (``device.has_tessellation``; NotImplementedError otherwise)."""

    def __init__(
        self,
        vs=b"",
        ps=b"",
        ms=b"",
        rtv=[],
        dsv=None,
        cbv=[],
        srv=[],
        uav=[],
        samplers=[],
        wireframe=False,
        ccw=False,
        push_size=0,
        bindless=False,
        max_bindless=64,
        device=None,
        bindings=None,
        amplification=b"",
        heap=None,
        rtv_formats=None,
        dsv_format=None,
        blend=None,
        depth=None,
        cull=CULL_BACK,
        topology=TOPOLOGY_TRIANGLE_LIST,
        dynamic_cbv=None,
        samples=0,
        views=0,
        alpha_to_coverage=False,
        depth_clamp=False,
        depth_bounds=False,
        density_map=False,
        hs=b"",
        ds=b"",
        control_points=0,
        conservative=False,
        vertex_buffers=None,
    ):
        """``samples``: samples per pixel of the targets the pipeline draws into; 0 (default)
        takes those of ``rtv``/``dsv``, or 1 for a pipeline of ``rtv_formats``/``dsv_format``. A
        render pass refuses a pipeline whose count is not that of its targets.

        ``views``: the views each draw renders to (multiview, up to ``device.max_views``), for a
        render pass whose targets are 2D arrays of that many slices: view ``i`` goes to slice
        ``i`` and the shaders read it as ``SV_ViewID``. With ``rtv_formats``/``dsv_format`` only.

        ``alpha_to_coverage``: the alpha the pixel shader writes to target 0 becomes a coverage
        mask over the samples of a multisampled target (cut-out edges antialiased with no
        blending and no sorting); no effect on targets of one sample.

        ``depth_clamp``: fragments nearer than the near plane or farther than the far plane are
        drawn, at depth 0 or 1, instead of clipped (``device.has_depth_clamp``).

        ``depth_bounds``: the depth bounds test: a fragment is dropped when the depth already
        in the depth target at its pixel is outside the range of
        ``CommandList.set_depth_bounds`` (the whole 0..1 when a pass opens). Needs a depth
        target and ``device.has_depth_bounds`` (D3D12 and Vulkan).

        ``density_map``: the pipeline draws in render passes with a density map
        (``CommandList.set_density_map``), and only in those; with ``rtv_formats`` /
        ``dsv_format`` only (``device.has_density_map``).

        ``conservative``: conservative rasterization: every pixel a triangle touches is drawn,
        not only those whose centre it covers (voxelization, culling, binning, baking). Filled
        triangles only (``device.has_conservative_rasterization``: D3D12 and Vulkan).

        What a device lacks raises NotImplementedError."""
        if ms and vs:
            raise ValueError("a Rasterizer takes a vertex shader (vs) or a mesh shader (ms), not both")
        if amplification and not ms:
            raise ValueError("an amplification shader needs a mesh shader (ms)")
        if bool(hs) != bool(ds):
            raise ValueError("a tessellation pipeline takes a hull shader (hs) and a domain shader (ds)")
        if hs and ms:
            raise ValueError("a mesh pipeline takes no hull and domain shaders")
        self.is_mesh = bool(ms)
        self.is_tessellation = bool(hs)
        stages = [amplification, ms, ps] if ms else ([vs, hs, ds, ps] if hs else [vs, ps])
        cbv, srv, uav, samplers, self._names = _resolve_bindings([s for s in stages if s], bindings, cbv, srv, uav, samplers)
        self.device = device if device else get_current_device()
        if ms:
            if vertex_buffers:
                raise ValueError("a mesh pipeline takes no vertex buffers")
            if rtv_formats or dsv_format or blend or depth is not None or cull != CULL_BACK or topology != TOPOLOGY_TRIANGLE_LIST:
                raise NotImplementedError("mesh pipelines take no raster state from Python")
            create = functools.partial(self.device.create_mesh_rasterizer, amplification or None, ms, ps)
        else:
            if depth is not None:
                bias = depth.bias if depth.bias is not None else DepthBias()
                depth = (depth.compare, depth.write, bias.constant, bias.slope, bias.clamp)
            create = functools.partial(
                self.device.create_rasterizer,
                vs,
                ps,
                rtv_formats=rtv_formats or [],
                dsv_format=dsv_format or 0,
                blend=[((b.color.src, b.color.dst, b.color.op), (b.alpha.src, b.alpha.dst, b.alpha.op), b.write_mask) for b in blend or []],
                depth=depth,
                cull=cull,
                topology=topology,
                views=views,
                hs=hs or None,
                ds=ds or None,
                control_points=control_points,
                vertex_buffers=[(v.stride, v.per_instance, [(a.location, a.format, a.offset) for a in v.attributes]) for v in vertex_buffers or []],
            )
        self.handle = create(
            rtv=[resource.handle for resource in rtv],
            dsv=dsv.handle if dsv else None,
            cbv=[resource.handle for resource in cbv],
            srv=[resource.handle for resource in srv],
            uav=[resource.handle for resource in uav],
            samplers=[sampler.handle for sampler in samplers],
            push_size=push_size,
            wireframe=wireframe,
            ccw=ccw,
            bindless=max_bindless if bindless else 0,
            heap=heap.handle if heap is not None else None,
            dynamic_cbv=list(dynamic_cbv or []),
            samples=samples,
            alpha_to_coverage=alpha_to_coverage,
            depth_clamp=depth_clamp,
            depth_bounds=depth_bounds,
            density_map=density_map,
            conservative=conservative,
        )

    def draw(self, num_vertices, num_instances=1, start_vertex=0, start_instance=0, push=None, shading_rate=None, shading_rate_image=None):
        """Draw ``num_vertices`` vertices from ``start_vertex``, ``num_instances`` times. On D3D12
        ``SV_VertexID`` and ``SV_InstanceID`` start at 0 whatever ``start_vertex`` and
        ``start_instance`` are; on Vulkan and Metal they start at those values.

        ``shading_rate`` (a SHADING_RATE_* the device has: ``device.has_shading_rate``) shades
        the draw once per block of pixels; ``shading_rate_image`` (a ``ShadingRateImage`` of the
        targets: ``device.has_shading_rate_image``) gives a rate per tile instead. One or the
        other; NotImplementedError where the device cannot."""
        push = push if push is not None else b""
        if shading_rate is None and shading_rate_image is None:
            self.handle.draw(num_vertices, num_instances, start_vertex, start_instance, push)
        else:
            self.handle.draw_shaded(*self._shading(shading_rate, shading_rate_image), num_vertices, num_instances, start_vertex, start_instance, push)

    @staticmethod
    def _shading(shading_rate, shading_rate_image):
        if shading_rate is not None and shading_rate_image is not None:
            raise ValueError("a draw takes a shading_rate or a shading_rate_image, not both")
        if shading_rate_image is not None:
            return SHADING_RATE_1X1, shading_rate_image.handle
        return _shading_rate(shading_rate), None

    def draw_submit(self, num_vertices, num_instances=1, start_vertex=0, start_instance=0, push=None, shading_rate=None, shading_rate_image=None):
        """Queue ``draw`` without waiting; returns a ``Fence``."""
        push = push if push is not None else b""
        if shading_rate is None and shading_rate_image is None:
            return self.handle.draw_submit(num_vertices, num_instances, start_vertex, start_instance, push)
        return self.handle.draw_shaded(
            *self._shading(shading_rate, shading_rate_image), num_vertices, num_instances, start_vertex, start_instance, push, True
        )

    async def draw_async(self, num_vertices, num_instances=1, start_vertex=0, start_instance=0, push=None, shading_rate=None, shading_rate_image=None):
        await self.draw_submit(num_vertices, num_instances, start_vertex, start_instance, push, shading_rate, shading_rate_image)

    def draw_indexed(
        self, index_buffer, num_indices, num_instances=1, start_index=0, base_vertex=0, start_instance=0, push=None, offset=0, format=INDEX_U32
    ):
        """Draw ``num_indices`` indices of ``index_buffer`` (from byte ``offset``, INDEX_U16 or
        INDEX_U32) from ``start_index``, ``num_instances`` times, into the targets, which keep
        their contents. On D3D12 ``SV_VertexID`` does not include ``base_vertex``; on Vulkan and
        Metal it does."""
        self.handle.draw_indexed(
            index_buffer.handle, num_indices, num_instances, start_index, base_vertex, start_instance, push if push is not None else b"", offset, format
        )

    def draw_indexed_indirect(
        self,
        index_buffer,
        indirect_buffer,
        offset=0,
        draw_count=1,
        stride=DRAW_INDEXED_INDIRECT_ARGS_SIZE,
        count_buffer=None,
        count_offset=0,
        push=None,
        index_offset=0,
        format=INDEX_U32,
    ):
        """Indexed draws into the targets (which keep their contents) with the indices of
        ``index_buffer`` (from byte ``index_offset``, INDEX_U16 or INDEX_U32) and arguments read
        from ``indirect_buffer`` at ``offset``: 5 uint32 per draw (index count, instance count,
        first index, base vertex, first instance), ``draw_count`` draws ``stride`` bytes apart.
        With ``count_buffer`` the number of draws is the uint32 at ``count_offset`` there (at
        most ``draw_count``; needs ``device.has_draw_indirect_count``)."""
        self.handle.draw_indexed_indirect(
            index_buffer.handle,
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
            index_offset,
            format,
        )

    def draw_indexed_indirect_submit(
        self,
        index_buffer,
        indirect_buffer,
        offset=0,
        draw_count=1,
        stride=DRAW_INDEXED_INDIRECT_ARGS_SIZE,
        count_buffer=None,
        count_offset=0,
        push=None,
        index_offset=0,
        format=INDEX_U32,
    ):
        """Queue ``draw_indexed_indirect`` without waiting; returns a ``Fence``."""
        return self.handle.draw_indexed_indirect(
            index_buffer.handle,
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
            index_offset,
            format,
            submit=True,
        )

    async def draw_indexed_indirect_async(
        self,
        index_buffer,
        indirect_buffer,
        offset=0,
        draw_count=1,
        stride=DRAW_INDEXED_INDIRECT_ARGS_SIZE,
        count_buffer=None,
        count_offset=0,
        push=None,
        index_offset=0,
        format=INDEX_U32,
    ):
        await self.draw_indexed_indirect_submit(
            index_buffer, indirect_buffer, offset, draw_count, stride, count_buffer, count_offset, push, index_offset, format
        )

    def draw_indirect(self, indirect_buffer, offset=0, draw_count=1, stride=16, count_buffer=None, count_offset=0, push=None):
        """Draw with arguments read from ``indirect_buffer`` at ``offset``: 4 uint32 per draw
        (vertex count, instance count, first vertex, first instance), ``draw_count`` draws
        ``stride`` bytes apart. With ``count_buffer`` the number of draws is the uint32 at
        ``count_offset`` there (at most ``draw_count``; needs ``device.has_draw_indirect_count``:
        D3D12, Vulkan)."""
        self.handle.draw_indirect(
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
        )

    def draw_indirect_submit(self, indirect_buffer, offset=0, draw_count=1, stride=16, count_buffer=None, count_offset=0, push=None):
        """Queue ``draw_indirect`` without waiting; returns a ``Fence``."""
        return self.handle.draw_indirect(
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
            submit=True,
        )

    async def draw_indirect_async(self, indirect_buffer, offset=0, draw_count=1, stride=16, count_buffer=None, count_offset=0, push=None):
        await self.draw_indirect_submit(indirect_buffer, offset, draw_count, stride, count_buffer, count_offset, push)

    def dispatch_mesh(self, x=1, y=1, z=1, push=None):
        """Run an ``x * y * z`` grid of amplification thread groups (or of mesh thread groups,
        without an amplification shader)."""
        self.handle.dispatch_mesh(x, y, z, push if push is not None else b"")

    def dispatch_mesh_submit(self, x=1, y=1, z=1, push=None):
        """Queue ``dispatch_mesh`` without waiting; returns a ``Fence``."""
        return self.handle.dispatch_mesh(x, y, z, push if push is not None else b"", submit=True)

    async def dispatch_mesh_async(self, x=1, y=1, z=1, push=None):
        await self.dispatch_mesh_submit(x, y, z, push)

    def dispatch_mesh_indirect(self, indirect_buffer, offset=0, draw_count=1, stride=12, count_buffer=None, count_offset=0, push=None):
        """Mesh dispatches with thread group counts read from ``indirect_buffer`` at ``offset``:
        3 uint32 per dispatch (x, y, z), ``draw_count`` dispatches ``stride`` bytes apart. With
        ``count_buffer`` the number is the uint32 at ``count_offset`` there (D3D12 and Vulkan only)."""
        self.handle.dispatch_mesh_indirect(
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
        )

    def dispatch_mesh_indirect_submit(
        self, indirect_buffer, offset=0, draw_count=1, stride=12, count_buffer=None, count_offset=0, push=None
    ):
        """Queue ``dispatch_mesh_indirect`` without waiting; returns a ``Fence``."""
        return self.handle.dispatch_mesh_indirect(
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
            submit=True,
        )

    async def dispatch_mesh_indirect_async(
        self, indirect_buffer, offset=0, draw_count=1, stride=12, count_buffer=None, count_offset=0, push=None
    ):
        await self.dispatch_mesh_indirect_submit(indirect_buffer, offset, draw_count, stride, count_buffer, count_offset, push)

    def clear(self, color=(0.0, 0.0, 0.0, 0.0)):
        """Clear the render targets to ``color`` and the depth target to 1."""
        self.handle.clear(color)

    def clear_submit(self, color=(0.0, 0.0, 0.0, 0.0)):
        return self.handle.clear_submit(color)

    def bind_cbv(self, index, cbv):
        self.handle.bind_cbv(index, cbv.handle)

    def bind_srv(self, index, srv):
        self.handle.bind_srv(index, srv.handle)

    def bind_uav(self, index, uav):
        self.handle.bind_uav(index, uav.handle)


# ---------------------------------------------------------------------------------------------
# Ray tracing (the API of the legacy ``raytracer`` branch, extended)

SHADER_TARGET_TYPE_CS = 0
SHADER_TARGET_TYPE_LIB = 1

IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class TriangleGeometry:
    """The buffers of a triangle geometry of a BLAS build."""

    def __init__(self, vertex_buffer, vertex_count, vertex_stride=12, vertex_offset=0, index_buffer=None, index_count=0, index_offset=0):
        self.vertex_buffer, self.vertex_count, self.vertex_stride, self.vertex_offset = vertex_buffer, vertex_count, vertex_stride, vertex_offset
        self.index_buffer, self.index_count, self.index_offset = index_buffer, index_count, index_offset

    def _native(self):
        indices = self.index_buffer.handle if self.index_buffer is not None else None
        return (GEOMETRY_TRIANGLES, self.vertex_buffer.handle, self.vertex_offset, self.vertex_stride, self.vertex_count, indices, self.index_offset, self.index_count)


class AabbGeometry:
    """The buffer of a box geometry of a BLAS build (6 floats per box: min xyz, max xyz)."""

    def __init__(self, aabbs, count, stride=24, offset=0):
        self.aabbs, self.count, self.stride, self.offset = aabbs, count, stride, offset

    def _native(self):
        return (GEOMETRY_AABBS, self.aabbs.handle, self.offset, self.stride, self.count, None, 0, 0)


class Cluster:
    """The triangles of one cluster in the buffers of ``CommandList.build_clusters``:
    ``vertex_count`` vertices from ``first_vertex``, and three indices a triangle from index
    ``first_index``, counting from ``first_vertex``. ``geometry`` is ``GeometryIndex()`` of its
    triangles, ``id`` the cluster ID of SPIR-V."""

    def __init__(self, vertex_count, triangle_count, first_vertex=0, first_index=0, geometry=0, id=0, opaque=True, no_duplicate_any_hit=False):
        self.vertex_count, self.triangle_count = vertex_count, triangle_count
        self.first_vertex, self.first_index = first_vertex, first_index
        self.geometry, self.id = geometry, id
        self.opaque, self.no_duplicate_any_hit = opaque, no_duplicate_any_hit

    def _native(self):
        flags = (0 if self.opaque else GEOMETRY_NON_OPAQUE) | (GEOMETRY_NO_DUPLICATE_ANY_HIT if self.no_duplicate_any_hit else 0)
        return (self.id, self.first_vertex, self.vertex_count, self.first_index, self.triangle_count, self.geometry, flags)


class Clusters:
    """A set of ``count`` slots for clusters of at most ``max_vertices`` vertices and
    ``max_triangles`` triangles (``Device.cluster_limits()``), built by
    ``CommandList.build_clusters``. ``BLAS.of_clusters`` makes a BLAS from any of them.
    ``NotImplementedError`` without ``Device.has_cluster_acceleration``."""

    def __init__(self, count, max_vertices, max_triangles, max_geometry=0, vertex_format=VERTEX_F32X3, prefer=PREFER_FAST_TRACE, device=None):
        self.device = device if device else get_current_device()
        self.handle = self.device.create_clusters(count, max_vertices, max_triangles, max_geometry, vertex_format, prefer)
        self.count = count

    def address(self, slot=0):
        """The GPU address of a slot: ``address(0) + slot * slot_size``, for shaders that pick
        clusters (``CommandList.build_cluster_blas(addresses=...)``)."""
        return self.handle.address(slot)

    @property
    def slot_size(self):
        """Bytes from a slot to the next."""
        return self.handle.slot_size

    @property
    def size(self):
        """Bytes of GPU memory of the set."""
        return self.handle.size


class Micromap:
    """An opacity micromap (VK_EXT_opacity_micromap, D3D12 ray tracing tier 1.2: see
    ``Device.has_opacity_micromap``): per-triangle opacity masks that let traversal skip the
    alpha test over the fully opaque and fully transparent parts of alpha-tested triangles.
    ``usage`` is (count, subdivision_level, format) tuples; build it with
    ``CommandList.build_micromap``, link it to a BLAS geometry with ``BLAS(descs=...,
    micromaps=...)``."""

    def __init__(self, usage, device=None):
        self.device = device if device else get_current_device()
        self.handle = self.device.create_micromap(usage)

    @property
    def size(self):
        """Bytes of GPU memory the built micromap takes."""
        return self.handle.size


class BLAS(_Labelled):
    """Bottom level acceleration structure: triangles from a vertex buffer (3 floats at the
    start of every ``vertex_stride`` bytes) and an optional uint32 index buffer, or, with
    ``aabbs``, procedural boxes (6 floats: min xyz, max xyz)."""

    def __init__(
        self,
        vertex_buffer=None,
        index_buffer=None,
        vertex_stride=None,
        vertex_count=None,
        index_count=None,
        vertex_offset=0,
        aabbs=None,
        aabb_count=None,
        aabb_stride=24,
        device=None,
        descs=None,
        prefer=PREFER_FAST_TRACE,
        allow_update=False,
        micromaps=None,
    ):
        """``micromaps`` (with ``descs``): one entry per geometry, None or (Micromap, index
        buffer, index_offset, index_format (INDEX_U16 / INDEX_U32), base_triangle): triangle
        ``t`` uses micromap triangle ``indices[t] + base_triangle`` or a ``MICROMAP_FULLY_*``
        index. The BLAS keeps them alive."""
        self.device = device if device else get_current_device()
        if descs is not None:
            if micromaps is not None:
                native = [None if m is None else (m[0].handle, m[1].handle) + tuple(m[2:]) for m in micromaps]
                self.handle = self.device.create_blas_with_micromaps(descs, native, prefer, allow_update)
                return
            self.handle = self.device.create_blas_with(descs, prefer, allow_update)
            return
        if aabbs is not None:
            count = aabb_count if aabb_count is not None else aabbs.size // aabb_stride
            self.handle = self.device.create_blas_aabbs(aabbs.handle, count, aabb_stride)
            return
        if vertex_stride is None:
            vertex_stride = vertex_buffer.handle.stride or 12
        if vertex_count is None:
            vertex_count = (vertex_buffer.size - vertex_offset) // vertex_stride
        if index_buffer is not None and index_count is None:
            index_count = index_buffer.size // 4
        self.handle = self.device.create_blas_triangles(
            vertex_buffer.handle,
            vertex_count,
            vertex_stride,
            vertex_offset,
            index_buffer.handle if index_buffer is not None else None,
            index_count or 0,
        )

    def build(self, geometry, mode=BUILD):
        """Build (or update, ``mode=UPDATE``) from ``TriangleGeometry`` / ``AabbGeometry`` in a
        one-operation list, and wait."""
        lst = CommandList(self.device)
        lst.build_blas(self, geometry, mode)
        lst.submit().wait()

    @classmethod
    def of_clusters(cls, clusters, max_clusters):
        """An unbuilt BLAS of at most ``max_clusters`` clusters of the set ``clusters``, which it
        keeps alive: ``CommandList.build_cluster_blas`` builds it, any number of times."""
        self = cls.__new__(cls)
        self.device = clusters.device
        self.handle = self.device.create_cluster_blas(clusters.handle, max_clusters)
        return self

    @classmethod
    def adopt(cls, device, native, owner=None):
        """A built BLAS another copy of compushady sharing ``device`` exported (``native``: the
        40 bytes of ``export_native``; see ``Device.adopt``). Put it in this copy's TLASes; it
        is never built here. ``owner`` stays referenced: it must keep the BLAS alive.
        Vulkan, D3D12 and Metal."""
        self = cls.__new__(cls)
        self.device = device
        self.handle = device.adopt_blas(native, owner)
        return self

    @property
    def size(self):
        """Bytes of GPU memory the BLAS takes: the room reserved at creation for its geometry
        (BLASes are not compacted), the same before and after builds."""
        return self.handle.size

    def export_native(self):
        """This BLAS as the 40 bytes of a NativeResource, for ``BLAS.adopt`` in another copy of
        compushady sharing its device. Vulkan, D3D12 and Metal."""
        return self.handle.export_native()


class TLASInstance:
    """A BLAS placed in a TLAS: ``transform`` is a row-major 3x4 matrix (12 floats),
    ``id`` is ``InstanceID()``, ``hit_group`` the offset of its hit groups in a RayTracer."""

    def __init__(self, blas, transform=IDENTITY, id=0, mask=0xFF, hit_group=0, flags=0):
        self.blas = blas
        self.transform = tuple(transform)
        if len(self.transform) != 12:
            raise ValueError("a TLAS instance transform is 12 floats (row-major 3x4)")
        self.id = id
        self.mask = mask
        self.hit_group = hit_group
        self.flags = flags


class TLAS(Resource):
    """Top level acceleration structure, bound as an SRV (``RaytracingAccelerationStructure``).
    ``instances`` is a BLAS, or a list of BLAS / TLASInstance."""

    def __init__(self, instances=None, max_instances=None, device=None, prefer=PREFER_FAST_TRACE, allow_update=False):
        self.device = device if device else get_current_device()
        instances = self._instances(instances)
        if max_instances is None:
            max_instances = max(len(instances), 1)
        self.tlas = self.device.create_tlas(max_instances, prefer, allow_update)
        self.handle = self.tlas.resource()
        if instances:
            self.build(instances)

    @staticmethod
    def _instances(instances):
        if instances is None:
            return []
        if isinstance(instances, (BLAS, TLASInstance)):
            instances = [instances]
        return [i if isinstance(i, TLASInstance) else TLASInstance(i) for i in instances]

    def build(self, instances):
        """Rebuild with new instances (no more than ``max_instances``)."""
        instances = self._instances(instances)
        lst = CommandList(self.device)
        lst.build_tlas(self, instances)
        lst.submit().wait()
        self._blases = [i.blas for i in instances]

    def update(self, instances):
        """Refit (``allow_update``): only transforms, ids, masks and hit groups may change."""
        instances = self._instances(instances)
        lst = CommandList(self.device)
        lst.build_tlas(self, instances, UPDATE)
        lst.submit().wait()
        self._blases = [i.blas for i in instances]

    @classmethod
    def adopt(cls, device, native, max_instances, owner=None):
        """A TLAS of room for ``max_instances`` another copy of compushady sharing ``device``
        exported (``native``: the 40 bytes of ``export_native``; see ``Device.adopt``). Bind it
        as an SRV and trace it; it is never built here. Work submitted on the shared queue sees
        the exporter's builds submitted before it. ``owner`` stays referenced: it must keep the
        TLAS and its BLASes alive. Vulkan, D3D12 and Metal."""
        self = cls.__new__(cls)
        self.device = device
        self.tlas = device.adopt_tlas(native, max_instances, owner)
        self.handle = self.tlas.resource()
        return self

    def export_native(self):
        """This TLAS as the 40 bytes of a NativeResource, for ``TLAS.adopt`` in another copy of
        compushady sharing its device. Vulkan, D3D12 and Metal."""
        return self.tlas.export_native()


class TlasInstances:
    """Room for ``max_instances`` TLAS instances, read by ``CommandList.build_tlas_from`` when
    the list is submitted: write them between the submissions of a ``RecordedList`` to move a
    scene. ``write`` raises ValueError while a submission that reads (a build) or writes them
    (``CommandList.write_tlas_transforms``) runs. On Metal a one-shot list encodes the build
    when it is recorded, so write the instances before recording a one-shot list that reads
    them."""

    def __init__(self, max_instances, device=None):
        self.device = device if device else get_current_device()
        self.handle = self.device.create_tlas_instances(max_instances)

    @property
    def max_instances(self):
        return self.handle.max_instances

    def write(self, instances):
        """Replace the instances: a BLAS, or a list of BLAS / TLASInstance (as ``TLAS.build``)."""
        self.handle.write([(i.blas.handle, i.transform, i.id, i.mask, i.hit_group, i.flags) for i in TLAS._instances(instances)])

    def write_range(self, first, instances):
        """Replace instances ``first..first + len(instances)`` (as ``write`` takes them) and keep
        the others: moving a few instances costs a few. ``first`` is at most the count written so
        far (no holes) and the range fits ``max_instances``, else ValueError, as while a
        submission that reads or writes the instances runs."""
        if first < 0:
            raise ValueError("write_range from instance {0}, which is negative".format(first))
        self.handle.write_range(first, [(i.blas.handle, i.transform, i.id, i.mask, i.hit_group, i.flags) for i in TLAS._instances(instances)])


class HitGroup:
    """Shaders run when a ray hits: a closest hit and/or any hit shader, plus an intersection
    shader for procedural (AABB) geometry."""

    def __init__(self, closest_hit=None, any_hit=None, intersection=None):
        self.closest_hit = closest_hit
        self.any_hit = any_hit
        self.intersection = intersection


class RayTracer(_NamedBind):
    """A ray tracing pipeline from a shader library (``hlsl.compile(source,
    target_type=SHADER_TARGET_TYPE_LIB)``): ``raygen`` launched by ``dispatch_rays``,
    ``miss`` shaders (``MissShaderIndex``), ``hit_groups`` (names of closest hit shaders or
    HitGroup objects) and ``callable`` shaders (``CallShader`` index)."""

    def __init__(
        self,
        shader,
        cbv=[],
        srv=[],
        uav=[],
        samplers=[],
        raygen="main",
        miss=[],
        hit_groups=[],
        callable=[],
        max_payload_size=16,
        max_attribute_size=8,
        max_recursion=1,
        push_size=0,
        device=None,
        bindings=None,
        heap=None,
        dynamic_cbv=None,
    ):
        cbv, srv, uav, samplers, self._names = _resolve_bindings([shader], bindings, cbv, srv, uav, samplers)
        self.device = device if device else get_current_device()
        groups = []
        for g in hit_groups:
            if isinstance(g, HitGroup):
                groups.append((g.closest_hit, g.any_hit, g.intersection))
            else:
                groups.append((g, None, None))
        self.handle = self.device.create_raytracer(
            shader,
            raygen=raygen,
            miss=list(miss),
            hit_groups=groups,
            callable=list(callable),
            max_payload_size=max_payload_size,
            max_attribute_size=max_attribute_size,
            max_recursion=max_recursion,
            cbv=[resource.handle for resource in cbv],
            srv=[resource.handle for resource in srv],
            uav=[resource.handle for resource in uav],
            samplers=[sampler.handle for sampler in samplers],
            push_size=push_size,
            heap=heap.handle if heap is not None else None,
            dynamic_cbv=list(dynamic_cbv or []),
        )

    def dispatch_rays(self, x, y, z, push=None):
        self.handle.dispatch_rays(x, y, z, push if push else b"")

    def dispatch_rays_submit(self, x, y, z, push=None):
        """Queue ``dispatch_rays`` without waiting; returns a ``Fence``."""
        return self.handle.dispatch_rays_submit(x, y, z, push if push is not None else b"")

    async def dispatch_rays_async(self, x, y, z, push=None):
        await self.dispatch_rays_submit(x, y, z, push)

    def dispatch_rays_indirect(self, indirect_buffer, offset=0, push=None):
        """Like ``dispatch_rays``, with width, height and depth (3 uint32,
        ``DISPATCH_RAYS_ARGS_SIZE`` bytes) read from ``indirect_buffer`` at ``offset`` (a
        multiple of 4; a default or upload buffer, not sparse) when the GPU runs it."""
        self.handle.dispatch_rays_indirect(indirect_buffer.handle, offset, push if push is not None else b"")

    def dispatch_rays_indirect_submit(self, indirect_buffer, offset=0, push=None):
        """Queue ``dispatch_rays_indirect`` without waiting; returns a ``Fence``."""
        return self.handle.dispatch_rays_indirect_submit(indirect_buffer.handle, offset, push if push is not None else b"")

    async def dispatch_rays_indirect_async(self, indirect_buffer, offset=0, push=None):
        await self.dispatch_rays_indirect_submit(indirect_buffer, offset, push)

    def bind_cbv(self, index, cbv):
        self.handle.bind_cbv(index, cbv.handle)

    def bind_srv(self, index, srv):
        self.handle.bind_srv(index, srv.handle)

    def bind_uav(self, index, uav):
        self.handle.bind_uav(index, uav.handle)


class CommandList:
    """Many operations recorded, then submitted as one unit with ``submit()``. compushady
    inserts the barriers between them from what each one binds. Each command uses the
    resources its pipeline is bound to when it is recorded (a later ``bind_*`` only affects
    later commands). The list cannot be used after ``submit``.

    A ``reusable`` list (where ``device.has_reusable_lists``) can instead be closed with
    ``finish()``, which returns a ``RecordedList`` to submit as often as needed.

    ``kind`` (a ``QueueKind``) picks the queue the list runs on: ``submit()`` sends it there,
    and ``Device.queue(kind).submit(list)`` is the explicit form. Compute lists record
    dispatches, ray tracing, acceleration-structure builds, copies, timestamps and barriers;
    copy lists record copies, barriers and, with ``device.has_copy_timestamps``, timestamps.
    What a kind cannot record raises ValueError, and the list stays usable. compushady makes
    each queue wait for the others where they use the same resources."""

    def __init__(self, device=None, reusable=False, kind=QueueKind.MAIN):
        self.device = device if device else get_current_device()
        self.kind = QueueKind(kind)
        self.handle = self.device.create_command_list(reusable, self.kind)

    def set_label(self, label):
        """Name the list for capture tools and device-lost reports."""
        self.handle.set_label(label)

    def push_group(self, name):
        """Open a debug group (shown by capture tools, named in device-lost reports); close it
        with ``pop_group`` before ``submit``."""
        self.handle.push_group(name)

    def pop_group(self):
        """Close the innermost debug group."""
        self.handle.pop_group()

    def marker(self, name):
        """A point marker in the list."""
        self.handle.marker(name)

    def write_timestamp(self, queries, index):
        """Record the GPU time in slot ``index`` of ``queries`` (``Device.create_timestamps``)."""
        self.handle.write_timestamp(queries, index)

    def resolve_timestamps(self, queries, range, buffer, offset=0):
        """Write the slots in ``range`` (a ``range`` or ``(start, stop)``) of ``queries`` as
        little-endian uint64 ticks into ``buffer`` at ``offset``; ``timestamp_period_ns`` converts
        ticks to nanoseconds."""
        import builtins

        if isinstance(range, builtins.range):
            if range.step != 1:
                raise ValueError("a timestamp range must have a step of 1")
            start, stop = range.start, range.stop
        else:
            try:
                start, stop = range
            except TypeError:
                raise TypeError("a timestamp range is a range or a (start, stop) pair, not {0}".format(type(range).__name__)) from None
            except ValueError:
                raise ValueError("a timestamp range is a range or a (start, stop) pair, not {0!r}".format(range)) from None
        # ctypes would wrap a negative number to a huge unsigned one.
        if start < 0 or stop < 0:
            raise ValueError("timestamp range {0}..{1} is negative".format(start, stop))
        if offset < 0:
            raise ValueError("resolve offset {0} is negative".format(offset))
        self.handle.resolve_timestamps(queries, start, stop, buffer.handle, offset)

    def begin_query(self, queries, index):
        """Count the following draws of the open render pass into query ``index`` of
        ``queries`` (``Device.create_queries``), until ``end_query``. One query of a kind is
        open at a time, and a query is begun once in a pass. In a multiview pass of n views the
        query takes n indices from ``index``, whose results add up to the count over every view:
        resolve them all and add them."""
        self.handle.begin_query(queries, index)

    def end_query(self, queries, index):
        """Stop counting into query ``index`` of ``queries`` (open in this render pass)."""
        self.handle.end_query(queries, index)

    def resolve_queries(self, queries, range, buffer, offset=0):
        """Write the results of the queries in ``range`` (a ``range`` or ``(start, stop)``)
        into ``buffer`` at ``offset`` (a multiple of 8), ``queries.result_size`` bytes each: a
        little-endian uint64 for QUERY_OCCLUSION (the samples that passed the depth and stencil
        tests; where the device does not count precisely, any value other than 0 means "some"),
        a ``PipelineStatistics`` (``PipelineStatistics.from_bytes``) for
        QUERY_PIPELINE_STATISTICS. Outside render passes, on a main list; every query of the
        range was ended in this list or in a submitted one (ValueError otherwise)."""
        import builtins

        if isinstance(range, builtins.range):
            if range.step != 1:
                raise ValueError("a query range must have a step of 1")
            start, stop = range.start, range.stop
        else:
            try:
                start, stop = range
            except TypeError:
                raise TypeError("a query range is a range or a (start, stop) pair, not {0}".format(type(range).__name__)) from None
            except ValueError:
                raise ValueError("a query range is a range or a (start, stop) pair, not {0!r}".format(range)) from None
        # ctypes would wrap a negative number to a huge unsigned one.
        if start < 0 or stop < 0:
            raise ValueError("query range {0}..{1} is negative".format(start, stop))
        if offset < 0:
            raise ValueError("resolve offset {0} is negative".format(offset))
        self.handle.resolve_queries(queries, start, stop, buffer.handle, offset)

    def generate_mips(self, texture):
        """Fill the mips of ``texture`` below the first from its first mip (see
        ``Resource.generate_mips``): one render pass a mip and slice, recorded here, so that a
        texture drawn earlier in this list gets its mips in the same submit. Outside render
        passes; not on reusable lists."""
        self.handle.generate_mips(texture.handle)

    def dispatch(self, compute, x, y, z, push=None):
        self.handle.dispatch(compute.handle, x, y, z, push if push is not None else b"")

    def dispatch_indirect(self, compute, indirect_buffer, offset=0, push=None):
        self.handle.dispatch_indirect(compute.handle, indirect_buffer.handle, offset, push if push is not None else b"")

    def dispatch_rays(self, raytracer, x, y, z, push=None):
        self.handle.dispatch_rays(raytracer.handle, x, y, z, push if push is not None else b"")

    def dispatch_rays_indirect(self, raytracer, indirect_buffer, offset=0, push=None):
        self.handle.dispatch_rays_indirect(raytracer.handle, indirect_buffer.handle, offset, push if push is not None else b"")

    def draw(self, rasterizer, num_vertices, num_instances=1, start_vertex=0, start_instance=0, push=None):
        """Record a draw with ``rasterizer`` (see ``Rasterizer.draw``: on D3D12 ``SV_VertexID``
        and ``SV_InstanceID`` start at 0 whatever ``start_vertex`` and ``start_instance`` are)."""
        self.handle.draw(rasterizer.handle, num_vertices, num_instances, start_vertex, start_instance, push if push is not None else b"")

    def draw_indirect(self, rasterizer, indirect_buffer, offset=0, draw_count=1, stride=16, count_buffer=None, count_offset=0, push=None):
        self.handle.draw_indirect(
            rasterizer.handle,
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
        )

    def dispatch_mesh(self, rasterizer, x=1, y=1, z=1, push=None):
        self.handle.dispatch_mesh(rasterizer.handle, x, y, z, push if push is not None else b"")

    def dispatch_mesh_indirect(
        self, rasterizer, indirect_buffer, offset=0, draw_count=1, stride=12, count_buffer=None, count_offset=0, push=None
    ):
        self.handle.dispatch_mesh_indirect(
            rasterizer.handle,
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
        )

    def clear(self, rasterizer, color=(0.0, 0.0, 0.0, 0.0)):
        self.handle.clear(rasterizer.handle, color)

    def resolve(self, source, destination):
        """Record ``Resource.resolve_to``: outside render passes."""
        self.handle.resolve(source.handle, destination.handle)

    def copy(
        self,
        source,
        destination,
        size=0,
        src_offset=0,
        dst_offset=0,
        width=0,
        height=0,
        depth=0,
        src_x=0,
        src_y=0,
        src_z=0,
        dst_x=0,
        dst_y=0,
        dst_z=0,
        src_slice=0,
        dst_slice=0,
        src_mip=0,
        dst_mip=0,
        src_plane=PLANE_ALL,
        dst_plane=PLANE_ALL,
    ):
        """GPU copy with the keyword arguments of ``Resource.copy_to``."""
        self.handle.copy(
            source.handle,
            destination.handle,
            size,
            src_offset,
            dst_offset,
            width,
            height,
            depth,
            src_x,
            src_y,
            src_z,
            dst_x,
            dst_y,
            dst_z,
            src_slice,
            dst_slice,
            src_mip,
            dst_mip,
            src_plane,
            dst_plane,
        )

    def build_blas(self, blas, geometry, mode=BUILD):
        """Build (or update) ``blas`` from ``TriangleGeometry`` / ``AabbGeometry``."""
        self.handle.build_blas(blas.handle, [g._native() for g in geometry], mode)

    def build_clusters(self, clusters, items, vertices, indices, vertex_stride=12, index_size=1, first=0, vertex_offset=0, index_offset=0):
        """Build ``items`` (a list of ``Cluster``) into the slots of ``clusters`` from ``first``.
        ``index_size`` is the bytes of one index: 1, 2 or 4. The BLASes that use a slot built
        again must be built again after it."""
        self.handle.build_clusters(clusters.handle, first, [i._native() for i in items], vertices.handle, vertex_offset, vertex_stride, indices.handle, index_offset, index_size)

    def build_cluster_blas(self, blas, slots=None, addresses=None, count=0, offset=0):
        """Build ``blas`` (``BLAS.of_clusters``) from a list of ``slots`` of its set, or from
        ``count`` 64-bit cluster addresses (``Clusters.address``) that a shader wrote into the
        buffer ``addresses``, from ``offset`` bytes."""
        if (slots is None) == (addresses is None):
            raise ValueError("a cluster BLAS is built from slots or from addresses")
        if slots is not None:
            self.handle.build_cluster_blas(blas.handle, list(slots))
        else:
            self.handle.build_cluster_blas_from(blas.handle, addresses.handle, offset, count)

    def build_micromap(self, micromap, data, triangles, data_offset=0, triangles_offset=0):
        """Build ``micromap`` from the packed opacity bits in ``data`` and one 8-byte record per
        micromap triangle in ``triangles`` (uint32 byte offset into the data, uint16
        subdivision level, uint16 format); offsets are multiples of 256."""
        self.handle.build_micromap(micromap.handle, data.handle, data_offset, triangles.handle, triangles_offset)

    def build_tlas(self, tlas, instances, mode=BUILD):
        """Build (or update, ``mode=UPDATE``) ``tlas`` with ``instances`` (as ``TLAS.build``)."""
        self.handle.build_tlas(
            tlas.tlas, [(i.blas.handle, i.transform, i.id, i.mask, i.hit_group, i.flags) for i in TLAS._instances(instances)], mode
        )

    def build_tlas_from(self, tlas, instances, mode=BUILD):
        """Build (or update, ``mode=UPDATE``) ``tlas`` from what ``instances`` (a
        ``TlasInstances``) holds when the list is submitted. A build always covers
        ``instances.max_instances`` entries; the unwritten ones are inactive."""
        self.handle.build_tlas_from(tlas.tlas, instances.handle, mode)

    def write_tlas_transforms(self, instances, buffer, offset=0, first=0, count=None):
        """When the GPU runs it, copy ``count`` transforms from ``buffer`` at ``offset`` into
        instances ``first..first + count`` of ``instances`` (a ``TlasInstances``); ``None`` means
        up to ``instances.max_instances``. Each transform is 12 float32 (48 bytes, tightly
        packed): the row-major 3x4 of ``TLASInstance.transform``; the rest of each instance is
        kept. Builds recorded after it (``build_tlas_from``), and later submissions, see the new
        transforms, which stay until a later write; ``TlasInstances.write`` raises ValueError
        while a submission holding it runs. The values are not checked. ValueError for a range
        past ``buffer`` or ``max_instances``, an ``offset`` not a multiple of 4, or a READBACK
        buffer; ``count=0`` records nothing."""
        if count is None:
            count = instances.max_instances - first
        # ctypes would wrap a negative number to a huge unsigned one.
        if offset < 0 or first < 0 or count < 0:
            raise ValueError("write_tlas_transforms of {0} transforms from offset {1} into instance {2}: negative".format(count, offset, first))
        self.handle.write_tlas_transforms(instances.handle, buffer.handle, offset, first, count)

    def barrier(self, *resources):
        """Make the next use of each resource wait for everything recorded before it."""
        self.handle.barrier([r.handle for r in resources])

    def heap_accesses(self, uses):
        """Declare what the next operation on a heap or bindless pipeline reaches through the
        heap or its bindless slots: ``uses`` is a list of ``(resource, HeapAccess)``. The
        operation is then tracked like one with slot bindings instead of being fenced. An empty
        list declares that it reaches nothing beyond its slots. Operations on other pipelines
        leave the declaration for the next heap or bindless one; inside a render pass it applies
        to the next draw. ValueError for an acceleration structure declared written."""
        self.handle.heap_accesses([(r.handle, HeapAccess(a)) for r, a in uses])

    def set_heap_accesses(self, uses):
        """Declare what every following heap or bindless operation reaches through the heap
        (added to a ``heap_accesses`` one), until replaced or ``clear_heap_accesses``."""
        self.handle.set_heap_accesses([(r.handle, HeapAccess(a)) for r, a in uses])

    def clear_heap_accesses(self):
        """Drop the ``set_heap_accesses`` declaration."""
        self.handle.clear_heap_accesses()

    def set_dynamic_offsets(self, offsets):
        """The byte offsets of the dynamic constant buffers (``dynamic_cbv``) for the following
        operations, one per dynamic slot of their pipelines, until the next call: at most
        MAX_DYNAMIC_CBV, each a multiple of DYNAMIC_OFFSET_ALIGNMENT. An operation on a pipeline
        with ``n`` dynamic constant buffers needs ``n`` offsets set, each keeping the window in
        the buffer bound there (ValueError otherwise); inside a render pass each draw keeps the
        offsets set when it is recorded."""
        self.handle.set_dynamic_offsets(list(offsets))

    def begin_render(self, color=[], depth=None):
        """Open a render pass: the draws until ``end_render`` go to its targets. ``color`` is a
        list of ``(texture, load)`` or ``(texture, load, store)`` (at most 8), ``depth`` one or
        None. ``load`` is LOAD, DONT_CARE or a clear value (4 floats for a colour target, a
        float for the depth target); ``store=False`` lets the pass discard what it drew. A depth
        target is ``(texture, load[, store[, stencil]])`` where ``stencil`` is LOAD, DONT_CARE
        (the default) or a clear value 0..255.
        Viewport and scissor start as the whole target, the blend constant as zero."""
        self.handle.begin_render([_target(c, 4) for c in color], _depth_target(depth) if depth is not None else None)

    def end_render(self):
        """Close the open render pass."""
        self.handle.end_render()

    def set_viewport(self, x, y, width, height, min_depth=0.0, max_depth=1.0):
        """Viewport of the open pass, in pixels."""
        self.handle.set_viewport(x, y, width, height, min_depth, max_depth)

    def set_scissor(self, x, y, width, height):
        """Scissor rectangle of the open pass, in pixels."""
        self.handle.set_scissor(x, y, width, height)

    def set_blend_constant(self, color):
        """Blend constant (4 floats, for BLEND_CONSTANT) of the open pass."""
        color = tuple(color)
        if len(color) != 4 or not all(_number(c) for c in color):
            raise ValueError("a blend constant is 4 floats, not {0!r}".format(color))
        self.handle.set_blend_constant(tuple(float(c) for c in color))

    def set_shading_rate(self, rate):
        """Shade the following draws of the open pass at ``rate`` (SHADING_RATE_*): one pixel
        shader invocation per block of pixels. Every pass starts at SHADING_RATE_1X1.
        NotImplementedError without ``device.has_shading_rate`` or for a rate the device lacks
        (``device.shading_rate_limits.rates``)."""
        self.handle.set_shading_rate(_shading_rate(rate))

    def set_shading_rate_image(self, image):
        """Shade every draw of the open pass at the rates of ``image`` (a ``ShadingRateImage``
        made for targets of the pass's size): once per pass, before its draws, and instead of
        ``set_shading_rate``. NotImplementedError without ``device.has_shading_rate_image``."""
        self.handle.set_shading_rate_image(image.handle)

    def set_depth_bounds(self, min_depth, max_depth):
        """The range of the depth bounds test for the following draws of the open pass
        (pipelines with ``depth_bounds``): ``0 <= min_depth <= max_depth <= 1``. Every pass
        opens at 0..1. NotImplementedError without ``device.has_depth_bounds``."""
        if not (_number(min_depth) and _number(max_depth)):
            raise ValueError("depth bounds are two floats, not {0!r} and {1!r}".format(min_depth, max_depth))
        self.handle.set_depth_bounds(float(min_depth), float(max_depth))

    def set_density_map(self, map):
        """Shade the open render pass by ``map`` (a ``DensityMap``): once in a pass, before
        its draws, whose pipelines all have ``density_map=True``. The map covers the whole of
        the targets, and its contents are read as the pass is recorded (``end_render``): they
        are there by then. NotImplementedError without ``device.has_density_map``."""
        self.handle.set_density_map(map.handle)

    def set_vertex_buffer(self, slot, buffer, offset=0):
        """The buffer of slot ``slot`` (of the pipelines' ``vertex_buffers``) for the following
        draws of the open pass, from byte ``offset`` (a multiple of 4). A pass starts with
        none."""
        self.handle.set_vertex_buffer(slot, buffer.handle, offset)

    def set_index_buffer(self, buffer, offset=0, format=INDEX_U32):
        """Index buffer of the open pass, from byte ``offset`` (INDEX_U16 or INDEX_U32)."""
        self.handle.set_index_buffer(buffer.handle, offset, format)

    def draw_indexed(self, rasterizer, num_indices, num_instances=1, start_index=0, base_vertex=0, start_instance=0, push=None):
        """Record an indexed draw in the open pass, from its index buffer. On D3D12
        ``SV_VertexID`` does not include ``base_vertex``; on Vulkan and Metal it does."""
        self.handle.draw_indexed(
            rasterizer.handle, num_indices, num_instances, start_index, base_vertex, start_instance, push if push is not None else b""
        )

    def draw_indexed_indirect(
        self, rasterizer, indirect_buffer, offset=0, draw_count=1, stride=DRAW_INDEXED_INDIRECT_ARGS_SIZE, count_buffer=None, count_offset=0, push=None
    ):
        """Indexed draws in the open pass with arguments read from ``indirect_buffer`` at
        ``offset``: 5 uint32 per draw (index count, instance count, first index, base vertex,
        first instance), ``draw_count`` draws ``stride`` bytes apart. With ``count_buffer`` the
        number of draws is the uint32 at ``count_offset`` there (at most ``draw_count``)."""
        self.handle.draw_indexed_indirect(
            rasterizer.handle,
            indirect_buffer.handle,
            offset,
            draw_count,
            stride,
            count_buffer.handle if count_buffer is not None else None,
            count_offset,
            push if push is not None else b"",
        )

    def submit(self):
        """Submit the list to the queue of its kind; returns a ``Fence`` (``wait()``, ``done``,
        ``await``). The list cannot be used afterwards."""
        return self.device.submit(self.handle)

    async def submit_async(self):
        """``submit`` as an asyncio coroutine."""
        await self.submit()

    def finish(self):
        """Close a ``reusable`` list for reuse: returns a ``RecordedList``. Raises ValueError
        for a list that is not reusable, or with a render pass or a debug group open. The list
        cannot be used afterwards, whether it succeeds or not."""
        return RecordedList(self.device, self.handle.finish())


class RecordedList:
    """A list recorded once (``CommandList(reusable=True)`` then ``finish()``) and submitted as
    often as needed with ``submit()``, also while earlier submissions run. Each submission runs
    the commands as recorded: push constants, copy regions, the arguments of TLAS and BLAS
    builds and the pipelines' bindings are those of the recording. What changes between
    submissions goes through the contents of buffers and textures, and TLAS instances through
    a ``TlasInstances``. On D3D12 and Vulkan the recorded native lists run again; on Metal the
    list is recorded again from its log at each submission."""

    def __init__(self, device, handle):
        self.device = device
        self.handle = handle

    @property
    def label(self):
        """The list's label at ``finish``, or the last ``set_label``."""
        return self.handle.label

    def set_label(self, label):
        """Name the later submissions in device-lost reports."""
        self.handle.set_label(label)

    def submit(self):
        """Submit the list once more; returns this submission's ``Fence``."""
        return self.device.submit_recorded(self.handle)

    async def submit_async(self):
        """``submit`` as an asyncio coroutine."""
        await self.submit()
