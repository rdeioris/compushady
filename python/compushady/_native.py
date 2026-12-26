"""ctypes bindings to the compushady native library (Rust, see crates/compushady-capi).

ctypes keeps one binary compatible with every CPython from 3.6 on. Calls that can wait or take
long release the GIL; short ones keep it (see _HOLD_GIL). The classes here mirror the objects of the legacy C extension modules
(``Device.create_buffer``, resource ``upload``/``readback``/``copy_to``...), which the public
``compushady`` package wraps.
"""
import collections
import ctypes
import enum
import functools
import os
import types
import platform
import struct as _struct
import sys

__all__ = [
    "Backend",
    "Device",
    "Resource",
    "Heap",
    "Sampler",
    "Compute",
    "Swapchain",
    "Fence",
    "Queue",
    "QueueKind",
    "Shader",
    "compile_hlsl",
    "compile_wgsl",
    "compile_glsl",
    "available_backends",
    "default_backend",
    "lib_dir",
]

lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")


def _library_name():
    system = platform.system()
    if system == "Windows":
        return "compushady_native.dll"
    if system == "Darwin":
        return "libcompushady_native.dylib"
    return "libcompushady_native.so"


def _load():
    name = _library_name()
    candidates = []
    if os.environ.get("COMPUSHADY_NATIVE_LIB"):
        candidates.append(os.environ["COMPUSHADY_NATIVE_LIB"])
    candidates.append(os.path.join(lib_dir, name))
    # source checkouts: the cargo build output
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for profile in ("release", "debug"):
        candidates.append(os.path.join(root, "target", profile, name))
    # A source checkout (the tests and examples of compushady itself): the shader cache is off
    # unless asked for, so the test suite always runs the compilers.
    if os.path.isfile(os.path.join(root, "Cargo.toml")) and os.path.isdir(os.path.join(root, "crates", "compushady")):
        os.environ.setdefault("COMPUSHADY_CACHE", "0")
    for path in candidates:
        if os.path.isfile(path):
            # DXC and friends live next to the native library
            os.environ.setdefault("COMPUSHADY_LIB_DIR", lib_dir)
            return ctypes.CDLL(path)
    raise ImportError(
        "unable to find the compushady native library ({0}); searched: {1}".format(
            name, ", ".join(candidates)
        )
    )


_lib = _load()

# The same library through PyDLL, with the same handle (nothing is loaded twice): its functions
# keep the GIL during the call. A CDLL function releases it, and getting it back while another
# Python thread is busy takes up to the switch interval (5 ms), so a call that takes
# microseconds alone takes milliseconds. Functions in _HOLD_GIL go through _lib_gil, the rest
# release the GIL. COMPUSHADY_GIL=release makes every call release it, as before.
_lib_gil = ctypes.PyDLL(_lib._name, handle=_lib._handle)

_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_vp = ctypes.c_void_p


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 256),
        ("dedicated_video_memory", ctypes.c_uint64),
        ("dedicated_system_memory", ctypes.c_uint64),
        ("shared_system_memory", ctypes.c_uint64),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("is_hardware", ctypes.c_uint32),
        ("is_discrete", ctypes.c_uint32),
        ("shader_binary_type", ctypes.c_uint32),
        ("has_luid", ctypes.c_uint32),
        ("luid", ctypes.c_uint8 * 8),
    ]


class _ResourceInfo(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint64),
        ("heap_size", ctypes.c_uint64),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("slices", ctypes.c_uint32),
        ("row_pitch", ctypes.c_uint32),
        ("stride", ctypes.c_uint32),
        ("heap_type", ctypes.c_uint32),
        ("is_buffer", ctypes.c_uint32),
        ("tiles_x", ctypes.c_uint32),
        ("tiles_y", ctypes.c_uint32),
        ("tiles_z", ctypes.c_uint32),
        ("tile_width", ctypes.c_uint32),
        ("tile_height", ctypes.c_uint32),
        ("tile_depth", ctypes.c_uint32),
        ("mips", ctypes.c_uint32),
    ]


class _DisplayInfo(ctypes.Structure):
    _fields_ = [("hdr", ctypes.c_uint32)] + [
        (name, ctypes.c_float) for name in ("max_luminance", "max_full_frame_luminance", "min_luminance", "sdr_white", "edr_headroom")
    ]


class _HdrMetadata(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float * 2) for name in ("red", "green", "blue", "white")] + [
        (name, ctypes.c_float)
        for name in ("max_mastering_luminance", "min_mastering_luminance", "max_content_light_level", "max_frame_average_light_level")
    ]


# SwapchainDesc::color_space: None is "not given"
_COLOR_SPACES = {None: 0, "srgb": 1, "scrgb": 2, "hdr10": 3}
_COLOR_SPACE_NAMES = {1: "srgb", 2: "scrgb", 3: "hdr10"}


# SwapchainDesc::present_mode: None is vsync
_PRESENT_MODES = {None: 0, "vsync": 0, "immediate": 1, "mailbox": 2}
_PRESENT_MODE_NAMES = {0: "vsync", 1: "immediate", 2: "mailbox"}


def _frame_latency(frame_latency):
    """``frame_latency`` for the C API, where 0 is none."""
    if frame_latency is None:
        return 0
    if not 1 <= frame_latency <= 16:
        raise ValueError("frame_latency must be None or 1 to 16, not {0!r}".format(frame_latency))
    return frame_latency


def _wait_frame(timeout, call):
    """``call(timeout_ns, ready)`` for ``wait_frame``: True when the next frame is wanted."""
    ready = ctypes.c_uint32()
    call(min(max(int(timeout * 1e9), 0), 2 ** 64 - 1), ctypes.byref(ready))
    return bool(ready.value)


def _present_mode(present_mode):
    if present_mode not in _PRESENT_MODES:
        raise ValueError("present_mode must be None, 'vsync', 'immediate' or 'mailbox', not {0!r}".format(present_mode))
    return _PRESENT_MODES[present_mode]


def _color_space(color_space):
    if color_space not in _COLOR_SPACES:
        raise ValueError("color_space must be None, 'srgb', 'scrgb' or 'hdr10', not {0!r}".format(color_space))
    return _COLOR_SPACES[color_space]


class DisplayInfo(object):
    """The display a swapchain's window is on: ``hdr`` (it is in an HDR mode), and, where the
    system reports them (None otherwise), ``max_luminance``, ``max_full_frame_luminance``,
    ``min_luminance`` and ``sdr_white`` in nits and ``edr_headroom`` (macOS: how many times
    brighter than SDR white the display shows now)."""

    __slots__ = ("hdr", "max_luminance", "max_full_frame_luminance", "min_luminance", "sdr_white", "edr_headroom")

    def __init__(self, info):
        self.hdr = bool(info.hdr)
        for name in self.__slots__[1:]:
            value = getattr(info, name)
            setattr(self, name, value if value >= 0 else None)

    def __repr__(self):
        return "DisplayInfo({0})".format(", ".join("{0}={1!r}".format(name, getattr(self, name)) for name in self.__slots__))


class _CopyRegion(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint64),
        ("src_offset", ctypes.c_uint64),
        ("dst_offset", ctypes.c_uint64),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("src_x", ctypes.c_uint32),
        ("src_y", ctypes.c_uint32),
        ("src_z", ctypes.c_uint32),
        ("dst_x", ctypes.c_uint32),
        ("dst_y", ctypes.c_uint32),
        ("dst_z", ctypes.c_uint32),
        ("src_slice", ctypes.c_uint32),
        ("dst_slice", ctypes.c_uint32),
        ("src_mip", ctypes.c_uint32),
        ("dst_mip", ctypes.c_uint32),
        ("src_plane", ctypes.c_uint32),
        ("dst_plane", ctypes.c_uint32),
    ]


class _TextureDesc(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("dimension", "width", "height", "depth", "slices", "mips", "format", "sparse", "mutable_format")
    ]


class _SamplerDesc(ctypes.Structure):
    _fields_ = [
        ("address_mode_u", ctypes.c_uint32),
        ("address_mode_v", ctypes.c_uint32),
        ("address_mode_w", ctypes.c_uint32),
        ("filter_min", ctypes.c_uint32),
        ("filter_mag", ctypes.c_uint32),
        ("filter_mip", ctypes.c_uint32),
        ("anisotropy", ctypes.c_uint32),
        ("compare_enable", ctypes.c_uint32),
        ("compare", ctypes.c_uint32),
        ("lod_min", ctypes.c_float),
        ("lod_max", ctypes.c_float),
        ("border", ctypes.c_uint32),
    ]


class _ViewDesc(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("mip_start", "mip_count", "slice_start", "slice_count", "format", "plane", "array")
    ]


class _FormatCaps(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("sampled", "filterable", "storage", "storage_read_write", "render", "blend", "depth", "copy")
    ]


_INCLUDE_CALLBACK = ctypes.CFUNCTYPE(_vp, ctypes.c_char_p, _vp)
_INCLUDE_FREE = ctypes.CFUNCTYPE(None, _vp, _vp)


class _Define(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("value", ctypes.c_char_p)]


class _IncludeFile(ctypes.Structure):
    _fields_ = [("path", ctypes.c_char_p), ("text", ctypes.c_char_p)]


class _CompileOptions(ctypes.Structure):
    _fields_ = [
        ("defines", ctypes.POINTER(_Define)),
        ("defines_count", ctypes.c_uint32),
        ("include_dirs", ctypes.POINTER(ctypes.c_char_p)),
        ("include_dirs_count", ctypes.c_uint32),
        ("include_files", ctypes.POINTER(_IncludeFile)),
        ("include_files_count", ctypes.c_uint32),
        ("include_callback", _INCLUDE_CALLBACK),
        ("include_free", _INCLUDE_FREE),
        ("include_user", _vp),
        ("name", ctypes.c_char_p),
        ("hlsl_version", ctypes.c_uint32),
        ("enable_16bit_types", ctypes.c_uint32),
        ("optimization", ctypes.c_uint32),
        ("debug_info", ctypes.c_uint32),
        ("warnings_as_errors", ctypes.c_uint32),
        ("row_major", ctypes.c_uint32),
        ("spirv_env", ctypes.c_uint32),
    ]


class _Diagnostic(ctypes.Structure):
    _fields_ = [
        ("file", ctypes.c_char_p),
        ("line", ctypes.c_uint32),
        ("column", ctypes.c_uint32),
        ("severity", ctypes.c_uint32),
        ("message", ctypes.c_char_p),
    ]


class _SubresourceLayout(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("blocks_wide", ctypes.c_uint32),
        ("blocks_high", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32),
        ("row_pitch", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
    ]


class _BlendComponent(ctypes.Structure):
    _fields_ = [("src", ctypes.c_uint32), ("dst", ctypes.c_uint32), ("op", ctypes.c_uint32)]


class _BlendState(ctypes.Structure):
    _fields_ = [("color", _BlendComponent), ("alpha", _BlendComponent), ("write_mask", ctypes.c_uint32)]


class _RasterizerDesc(ctypes.Structure):
    _fields_ = [
        ("rtv", ctypes.POINTER(_vp)),
        ("rtv_count", ctypes.c_uint32),
        ("dsv", _vp),
        ("cbv", ctypes.POINTER(_vp)),
        ("cbv_count", ctypes.c_uint32),
        ("srv", ctypes.POINTER(_vp)),
        ("srv_count", ctypes.c_uint32),
        ("uav", ctypes.POINTER(_vp)),
        ("uav_count", ctypes.c_uint32),
        ("samplers", ctypes.POINTER(_vp)),
        ("samplers_count", ctypes.c_uint32),
        ("push_size", ctypes.c_uint32),
        ("wireframe", ctypes.c_uint32),
        ("ccw", ctypes.c_uint32),
        ("bindless", ctypes.c_uint32),
        ("heap", _vp),
        ("rtv_formats", ctypes.POINTER(ctypes.c_uint32)),
        ("rtv_formats_count", ctypes.c_uint32),
        ("dsv_format", ctypes.c_uint32),
        ("blend", ctypes.POINTER(_BlendState)),
        ("blend_count", ctypes.c_uint32),
        ("depth_compare", ctypes.c_uint32),
        ("depth_write_disable", ctypes.c_uint32),
        ("depth_bias_constant", ctypes.c_int32),
        ("depth_bias_slope", ctypes.c_float),
        ("depth_bias_clamp", ctypes.c_float),
        ("cull", ctypes.c_uint32),
        ("topology", ctypes.c_uint32),
    ]


class _VertexAttribute(ctypes.Structure):
    _fields_ = [("location", ctypes.c_uint32), ("format", ctypes.c_uint32), ("offset", ctypes.c_uint32)]


class _VertexBufferLayout(ctypes.Structure):
    _fields_ = [("attributes", ctypes.POINTER(_VertexAttribute))] + [(name, ctypes.c_uint32) for name in ("attributes_count", "stride", "per_instance", "reserved")]


class _RasterizerDesc2(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_size_t), ("desc", _RasterizerDesc), ("dynamic_cbv", ctypes.POINTER(ctypes.c_uint32)), ("dynamic_cbv_count", ctypes.c_uint32), ("samples", ctypes.c_uint32), ("views", ctypes.c_uint32)]
    _fields_ += [(name, ctypes.c_uint32) for name in ("reserved", "alpha_to_coverage", "depth_clamp", "depth_bounds", "density_map", "conservative", "reserved2")]
    _fields_ += [("vertex_buffers", ctypes.POINTER(_VertexBufferLayout)), ("vertex_buffers_count", ctypes.c_uint32), ("reserved3", ctypes.c_uint32)]


class _ComputeDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("cbv", ctypes.POINTER(_vp)),
        ("cbv_count", ctypes.c_uint32),
        ("srv", ctypes.POINTER(_vp)),
        ("srv_count", ctypes.c_uint32),
        ("uav", ctypes.POINTER(_vp)),
        ("uav_count", ctypes.c_uint32),
        ("samplers", ctypes.POINTER(_vp)),
        ("samplers_count", ctypes.c_uint32),
        ("push_size", ctypes.c_uint32),
        ("bindless", ctypes.c_uint32),
        ("heap", _vp),
        ("dynamic_cbv", ctypes.POINTER(ctypes.c_uint32)),
        ("dynamic_cbv_count", ctypes.c_uint32),
    ]


class _RayTracerDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("raygen", ctypes.c_char_p),
        ("miss", ctypes.POINTER(ctypes.c_char_p)),
        ("miss_count", ctypes.c_uint32),
        ("hit_closest", ctypes.POINTER(ctypes.c_char_p)),
        ("hit_any", ctypes.POINTER(ctypes.c_char_p)),
        ("hit_intersection", ctypes.POINTER(ctypes.c_char_p)),
        ("hit_count", ctypes.c_uint32),
        ("callable", ctypes.POINTER(ctypes.c_char_p)),
        ("callable_count", ctypes.c_uint32),
        ("max_payload_size", ctypes.c_uint32),
        ("max_attribute_size", ctypes.c_uint32),
        ("max_recursion", ctypes.c_uint32),
        ("cbv", ctypes.POINTER(_vp)),
        ("cbv_count", ctypes.c_uint32),
        ("srv", ctypes.POINTER(_vp)),
        ("srv_count", ctypes.c_uint32),
        ("uav", ctypes.POINTER(_vp)),
        ("uav_count", ctypes.c_uint32),
        ("samplers", ctypes.POINTER(_vp)),
        ("samplers_count", ctypes.c_uint32),
        ("push_size", ctypes.c_uint32),
        ("heap", _vp),
        ("dynamic_cbv", ctypes.POINTER(ctypes.c_uint32)),
        ("dynamic_cbv_count", ctypes.c_uint32),
    ]


class _BufferViewDesc(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_size_t), ("offset", ctypes.c_uint64), ("size", ctypes.c_uint64), ("stride", ctypes.c_uint32), ("format", ctypes.c_uint32)]


class _HeapAccess(ctypes.Structure):
    _fields_ = [("resource", _vp), ("access", ctypes.c_uint32)]


def _sized(struct_type):
    """A zeroed ``struct_type`` with its ``struct_size`` set."""
    desc = struct_type()
    desc.struct_size = ctypes.sizeof(struct_type)
    return desc


def _u32_array(values):
    """(pointer, count) of a uint32 array of ``values``."""
    values = list(values)
    return (ctypes.c_uint32 * max(len(values), 1))(*values), len(values)


class _ColorTarget(ctypes.Structure):
    _fields_ = [("view", _vp), ("load", ctypes.c_uint32), ("clear", ctypes.c_float * 4), ("store", ctypes.c_uint32)]


class _DepthTarget(ctypes.Structure):
    _fields_ = [("view", _vp), ("load", ctypes.c_uint32), ("clear", ctypes.c_float), ("store", ctypes.c_uint32), ("stencil_load", ctypes.c_uint32), ("stencil_clear", ctypes.c_uint32)]


class _RenderPassDesc(ctypes.Structure):
    _fields_ = [("color", ctypes.POINTER(_ColorTarget)), ("color_count", ctypes.c_uint32), ("depth", ctypes.POINTER(_DepthTarget))]


class _DeviceLostReport(ctypes.Structure):
    _fields_ = [
        ("reason", ctypes.c_char_p),
        ("has_report", ctypes.c_uint32),
        ("list", ctypes.c_char_p),
        ("open_groups", ctypes.POINTER(ctypes.c_char_p)),
        ("open_group_count", ctypes.c_uint32),
        ("last_completed", ctypes.c_char_p),
        ("has_fault_address", ctypes.c_uint32),
        ("fault_address", ctypes.c_uint64),
        ("fault_resources", ctypes.POINTER(ctypes.c_char_p)),
        ("fault_resource_count", ctypes.c_uint32),
        ("details", ctypes.c_char_p),
        ("submission", ctypes.c_uint64),
        ("queue", ctypes.c_uint32),
    ]


class _NativeLock(ctypes.Structure):
    _fields_ = [("ctx", ctypes.c_void_p), ("lock", ctypes.c_void_p), ("unlock", ctypes.c_void_p)]


class _NativeDevice(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("backend", ctypes.c_uint32),
        ("handles", ctypes.c_uint64 * 8),
        ("features", ctypes.c_uint64),
        ("queue_lock", _NativeLock),
    ]


class _NativeResource(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("handles", ctypes.c_uint64 * 2), ("offset", ctypes.c_uint64), ("state", ctypes.c_uint32)]


class _SharedFence(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("handle_type", ctypes.c_uint32), ("handle", ctypes.c_uint64)]


class _SharedMemory(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("handle_type", ctypes.c_uint32),
        ("handle", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("dedicated", ctypes.c_uint32),
        ("memory_type", ctypes.c_uint32),
        ("dimension", ctypes.c_uint32),
        ("format", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("slices", ctypes.c_uint32),
        ("mips", ctypes.c_uint32),
        ("mutable_format", ctypes.c_uint32),
        ("resource_size", ctypes.c_uint64),
    ]


class _VideoEncoderDesc(ctypes.Structure):
    _fields_ = [
        ("codec", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("fps", ctypes.c_uint32),
        ("bitrate", ctypes.c_uint64),
        ("gop", ctypes.c_uint32),
    ]


class _VideoInfo(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("max_references", ctypes.c_uint32),
        ("max_reorder", ctypes.c_uint32),
        ("full_range", ctypes.c_uint32),
        ("bits", ctypes.c_uint32),
    ]


class _VideoDecoderDesc(ctypes.Structure):
    _fields_ = [
        ("codec", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("max_references", ctypes.c_uint32),
        ("bits", ctypes.c_uint32),
    ]


def _struct_from(cls, native):
    """`native` as a `cls`: its bytes, or an int address of one."""
    if isinstance(native, int):
        if native == 0:
            raise ValueError("null native address")
        return cls.from_address(native)
    native = bytes(native)
    if len(native) != ctypes.sizeof(cls):
        raise ValueError("a native {0} is {1} bytes, not {2}".format(cls.__name__.strip("_"), ctypes.sizeof(cls), len(native)))
    return cls.from_buffer_copy(native)


# The functions that keep the GIL (see _lib_gil), without the compushady_ prefix: short calls
# that never wait on the GPU, the OS or another thread's long work, and never call back into
# Python. Everything else releases the GIL: waits, readbacks, copies that wait, video,
# compilation, creation of devices, pipelines, resources and acceleration structures, HTML
# load/layout/draw, file and image I/O, windows and the app loop (whose frame callback and
# main-thread dispatch would deadlock against a held GIL), and frees of objects that may wait.
_HOLD_GIL_PREFIXES = (
    "device_has_",  # capability flags
    "command_list_",  # recording into a list (but see _RELEASE_GIL)
)
_RELEASE_GIL = frozenset(
    [
        "command_list_finish",  # closes a reusable list: may record its native copy
        "command_list_build_tlas",  # converts host arrays of any number of instances
    ]
)
_HOLD_GIL = frozenset(
    [
        # strings, errors, diagnostics
        "version",
        "last_error",
        "string_free",
        "bytes_free",
        "last_diagnostic_count",
        "last_diagnostic",
        "last_device_lost_report",
        # what a device, queue or object is
        "device_info",
        "device_backend",
        "device_debug_messages",
        "device_format_caps",
        "device_sample_counts",
        "device_min_buffer_view_offset_alignment",
        "device_mesh_shader_limits",
        "device_max_views",
        "device_shading_rate_limits",
        "device_density_map_limits",
        "device_cluster_limits",
        "device_timestamp_period_ns",
        "device_is_lost",
        "heap_info",
        "resource_info",
        "resource_texture_desc",
        "resource_mip_layout",
        "texture_plane_layout",
        "resource_samples",
        "resource_same",
        "resource_label",
        "queue_label",
        "queue_kind",
        "queue_timestamp_period_ns",
        "recorded_list_label",
        "swapchain_format",
        "swapchain_size",
        "swapchain_present_mode",
        "shading_rate_image_value",
        "query_result_size",
        "descriptor_heap_info",
        "clusters_address",
        "clusters_slot_size",
        "clusters_size",
        "blas_size",
        "micromap_size",
        "tlas_instances_max",
        "tlas_resource",
        "shared_timeline_value",
        "fence_is_done",
        # bindings and descriptors: CPU-side descriptor writes
        "compute_bind",
        "rasterizer_bind",
        "raytracer_bind",
        "descriptor_heap_add",
        "descriptor_heap_add_sampler",
        "descriptor_heap_set",
        "descriptor_heap_set_sampler",
        "descriptor_heap_remove",
        # submits: they take the device's state mutex and the queue lock, which present and
        # wait_idle hold while they block, but nothing holding either calls into Python, so a
        # held GIL can make them wait, never deadlock
        "device_submit",
        "device_submit_recorded",
        "queue_submit",
        "queue_submit_recorded",
        # frees of per-frame objects: a fence or list only drops references
        "fence_free",
        "recorded_list_free",
        # host-visible writes (a memcpy), up to _UPLOAD_HOLD_GIL bytes: see Resource.upload
        "resource_upload",
        "resource_upload2d",
        # HTML: DOM edits and queries, events on the last layout (a view is single-threaded)
        "html_query",
        "html_query_all",
        "html_text",
        "html_attribute",
        "html_bounds",
        "html_set_text",
        "html_set_attribute",
        "html_set_style",
        "html_invalidate",
        "html_pointer_move",
        "html_pointer_button",
        "html_wheel",
        "html_key",
        "html_text_input",
        "html_poll_events",
        "html_events_free",
        # ONNX: descriptions, recording and submits of a session (loading and compiling release it)
        "onnx_model_values",
        "onnx_model_operators",
        "onnx_session_tensors",
        "onnx_session_buffer",
        "onnx_session_kernel_labels",
        "onnx_session_record",
        "onnx_session_run_submit",
        "onnx_texture_to_tensor_set_texture",
        "onnx_texture_to_tensor_placement",
        "onnx_texture_to_tensor_texture_point",
        "onnx_texture_to_tensor_record",
        "onnx_tensor_to_texture_set_texture",
        "onnx_tensor_to_texture_record",
        # utils: lookups in memory
        "utils_key_name",
        "utils_mp4_frames",
        "utils_texture_file_desc",
        "utils_texture_file_subresource",
        "utils_gamepads_count",
        "utils_gamepad_info",
        "utils_gamepad_state",
    ]
)

# Uploads up to this size keep the GIL (a memcpy of 64 KiB takes a few microseconds).
_UPLOAD_HOLD_GIL = 64 * 1024


def _holds_gil(name):
    """Whether the C function ``name`` keeps the GIL (it is called through _lib_gil)."""
    if os.environ.get("COMPUSHADY_GIL", "").lower() == "release":
        return False
    short = name[len("compushady_"):] if name.startswith("compushady_") else name
    if short in _RELEASE_GIL:
        return False
    return short in _HOLD_GIL or short.startswith(_HOLD_GIL_PREFIXES)


def _sig(name, argtypes, restype=ctypes.c_int32):
    f = (_lib_gil if _holds_gil(name) else _lib)[name]  # AttributeError when the library lacks it
    f.argtypes = argtypes
    f.restype = restype
    # every caller looks it up as _lib.<name>
    setattr(_lib, name, f)
    return f


def _releasing(name):
    """The GIL-releasing twin of a function declared with _sig (the same one if it releases)."""
    f = _lib[name]
    held = getattr(_lib, name)
    f.argtypes, f.restype = held.argtypes, held.restype
    return f


_u32, _u64, _usize, _cstr = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_char_p
_out = ctypes.POINTER(_vp)

GEOMETRY_TRIANGLES, GEOMETRY_AABBS = 0, 1
VERTEX_F32X3, VERTEX_F16X4, VERTEX_SNORM16X4 = 0, 1, 2
# The index formats keep the values compushady already gives INDEX_U16 and INDEX_U32 (render passes);
# the C API's codes (0 U32, 1 U16, 2 none) are what _INDEX_CODE maps them to.
INDEX_U16, INDEX_U32, INDEX_NONE = 0, 1, 2
_INDEX_CODE = {INDEX_U32: 0, INDEX_U16: 1, INDEX_NONE: 2}
GEOMETRY_NON_OPAQUE, GEOMETRY_NO_DUPLICATE_ANY_HIT = 1, 2
PREFER_FAST_TRACE, PREFER_FAST_BUILD = 0, 1
BUILD, UPDATE = 0, 1
INSTANCE_NO_CULL, INSTANCE_FRONT_CCW, INSTANCE_FORCE_OPAQUE, INSTANCE_FORCE_NON_OPAQUE = 1, 2, 4, 8


class _GeometryDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("kind", "vertex_format", "max_vertices", "index_format", "max_indices", "max_aabbs", "flags")]


class _BlasDesc(ctypes.Structure):
    _fields_ = [("geometry", ctypes.POINTER(_GeometryDesc)), ("count", _u32), ("prefer", _u32), ("allow_update", _u32)]


class _MicromapUsage(ctypes.Structure):
    _fields_ = [("count", _u32), ("subdivision_level", _u32), ("format", _u32)]


class _BlasMicromap(ctypes.Structure):
    _fields_ = [("micromap", _vp), ("indices", _vp), ("index_offset", _u64), ("index_format", _u32), ("base_triangle", _u32)]


class _ClusterLimits(ctypes.Structure):
    _fields_ = [("max_vertices", _u32), ("max_triangles", _u32), ("max_geometry", _u32)]


class _ClustersDesc(ctypes.Structure):
    _fields_ = [(name, _u32) for name in ("count", "max_vertices", "max_triangles", "max_geometry", "vertex_format", "prefer")]


class _Cluster(ctypes.Structure):
    _fields_ = [(name, _u32) for name in ("id", "first_vertex", "vertex_count", "first_index", "triangle_count", "geometry", "flags")]


class _ClusterInput(ctypes.Structure):
    _fields_ = [("vertices", _vp), ("vertex_offset", _u64), ("indices", _vp), ("index_offset", _u64), ("vertex_stride", _u32), ("index_size", _u32)]


MICROMAP_TWO_STATE, MICROMAP_FOUR_STATE = 1, 2
MICROMAP_TRIANGLE_SIZE, MICROMAP_BUILD_ALIGNMENT = 8, 256
# Special micromap indices of a triangle (as uint32; the low 16 bits for 16-bit indices).
MICROMAP_FULLY_TRANSPARENT, MICROMAP_FULLY_OPAQUE = 0xFFFFFFFF, 0xFFFFFFFE
MICROMAP_FULLY_UNKNOWN_TRANSPARENT, MICROMAP_FULLY_UNKNOWN_OPAQUE = 0xFFFFFFFD, 0xFFFFFFFC


class _TlasDesc(ctypes.Structure):
    _fields_ = [("max_instances", _u32), ("prefer", _u32), ("allow_update", _u32)]


class _BlasGeometry(ctypes.Structure):
    _fields_ = [
        ("kind", _u32),
        ("buffer", _vp),
        ("offset", _u64),
        ("stride", _u32),
        ("count", _u32),
        ("indices", _vp),
        ("index_offset", _u64),
        ("index_count", _u32),
    ]


class GeometryDesc:
    """The shape of one BLAS geometry (no buffers): ``GeometryDesc.triangles(...)`` or
    ``GeometryDesc.aabbs(...)``."""

    def __init__(self, kind, vertex_format=VERTEX_F32X3, max_vertices=0, index_format=INDEX_NONE, max_indices=0, max_aabbs=0, opaque=True, no_duplicate_any_hit=False):
        self.kind, self.vertex_format, self.max_vertices = kind, vertex_format, max_vertices
        if index_format not in _INDEX_CODE:
            raise ValueError("index_format is INDEX_U16, INDEX_U32 or INDEX_NONE")
        self.index_format, self.max_indices, self.max_aabbs = index_format, max_indices, max_aabbs
        self.flags = (0 if opaque else GEOMETRY_NON_OPAQUE) | (GEOMETRY_NO_DUPLICATE_ANY_HIT if no_duplicate_any_hit else 0)

    @staticmethod
    def triangles(max_vertices, vertex_format=VERTEX_F32X3, index_format=INDEX_NONE, max_indices=0, opaque=True, no_duplicate_any_hit=False):
        return GeometryDesc(GEOMETRY_TRIANGLES, vertex_format, max_vertices, index_format, max_indices, 0, opaque, no_duplicate_any_hit)

    @staticmethod
    def aabbs(max_count, opaque=True, no_duplicate_any_hit=False):
        return GeometryDesc(GEOMETRY_AABBS, max_aabbs=max_count, opaque=opaque, no_duplicate_any_hit=no_duplicate_any_hit)

    def _native(self):
        return _GeometryDesc(self.kind, self.vertex_format, self.max_vertices, _INDEX_CODE[self.index_format], self.max_indices, self.max_aabbs, self.flags)


_sig("compushady_version", [], _cstr)
_sig("compushady_last_error", [], _cstr)
_sig("compushady_string_free", [_vp], None)
_sig("compushady_available_backends", [], _vp)
_sig("compushady_default_backend", [], _vp)


class _ShaderCacheStats(ctypes.Structure):
    _fields_ = [("hits", ctypes.c_uint64), ("misses", ctypes.c_uint64), ("entries", ctypes.c_uint64), ("bytes", ctypes.c_uint64)]


_sig("compushady_shader_cache_stats", [ctypes.POINTER(_ShaderCacheStats)])
_sig("compushady_shader_cache_clear", [])
_sig("compushady_shader_cache_dir", [], _vp)
_sig("compushady_shader_cache_set_dir", [_cstr])
_sig("compushady_shader_cache_set_enabled", [ctypes.c_int32])
_sig("compushady_shader_cache_max_size", [], ctypes.c_uint64)
_sig("compushady_shader_cache_set_max_size", [ctypes.c_uint64])
_sig("compushady_device_list_create", [_cstr, _u32, _out])
_sig("compushady_device_list_len", [_vp], _u32)
if hasattr(_lib, "compushady_device_open"):
    _sig("compushady_device_open", [_cstr, _u32, ctypes.c_char_p, _u32, _out])
_sig("compushady_device_list_get", [_vp, _u32, _out])
_sig("compushady_device_list_free", [_vp], None)
_sig("compushady_device_free", [_vp], None)
_sig("compushady_device_info", [_vp, ctypes.POINTER(_DeviceInfo)])
_sig("compushady_device_backend", [_vp], _cstr)
_sig("compushady_device_debug_messages", [_vp], _vp)
_sig("compushady_device_create_heap", [_vp, _u32, _u64, _out])
_sig("compushady_heap_info", [_vp, ctypes.POINTER(_u32), ctypes.POINTER(_u64)])
_sig("compushady_heap_free", [_vp], None)
_sig("compushady_device_create_buffer", [_vp, _u32, _u64, _u32, _u32, _vp, _u64, _u32, _out])
_sig("compushady_device_create_texture", [_vp, _u32, _u32, _u32, _u32, _u32, _u32, _vp, _u64, _u32, _u32, _out])
_sig("compushady_resource_mip_layout", [_vp, _u32, ctypes.POINTER(_u32), ctypes.POINTER(_u64)])
_sig("compushady_resource_mip_view", [_vp, _u32, _out])
_sig("compushady_device_create_texture2", [_vp, ctypes.POINTER(_TextureDesc), _vp, _u64, _out])
_sig("compushady_device_export_native", [_vp, ctypes.POINTER(_NativeDevice)])
_sig("compushady_device_adopt_native", [ctypes.POINTER(_NativeDevice), _out])
_sig("compushady_resource_export_native", [_vp, ctypes.POINTER(_NativeResource)])
_sig("compushady_device_adopt_buffer", [_vp, ctypes.POINTER(_NativeResource), _u32, _u64, _u32, _u32, _out])
_sig("compushady_device_adopt_texture", [_vp, ctypes.POINTER(_NativeResource), ctypes.POINTER(_TextureDesc), _out])
_sig("compushady_device_adopt_blas", [_vp, ctypes.POINTER(_NativeResource), _out])
_sig("compushady_device_adopt_tlas", [_vp, ctypes.POINTER(_NativeResource), _u32, _out])
_sig("compushady_blas_export_native", [_vp, ctypes.POINTER(_NativeResource)])
_sig("compushady_tlas_export_native", [_vp, ctypes.POINTER(_NativeResource)])
_sig("compushady_device_has_shared_memory", [_vp], _u32)
_sig("compushady_resource_export_shared", [_vp, ctypes.POINTER(_SharedMemory)])
_sig("compushady_shared_memory_close", [ctypes.POINTER(_SharedMemory)])
_sig("compushady_device_import_buffer", [_vp, ctypes.POINTER(_SharedMemory), _u64, _u32, _u32, _out])
_sig("compushady_device_import_texture", [_vp, ctypes.POINTER(_SharedMemory), ctypes.POINTER(_TextureDesc), _out])
_sig("compushady_device_has_cross_device_buffers", [_vp], _u32)
_sig("compushady_create_cross_device_buffer", [ctypes.POINTER(_vp), _usize, _u64, _u32, _u32, ctypes.POINTER(_vp)])
if hasattr(_lib, "compushady_device_has_shared_fences"):
    _sig("compushady_device_has_shared_fences", [_vp], _u32)
    _sig("compushady_device_create_shared_fence", [_vp, _u64, _out])
    _sig("compushady_device_import_fence", [_vp, ctypes.POINTER(_SharedFence), _out])
    _sig("compushady_shared_timeline_free", [_vp], None)
    _sig("compushady_shared_timeline_value", [_vp, ctypes.POINTER(_u64)])
    _sig("compushady_shared_timeline_signal", [_vp, _u64])
    _sig("compushady_shared_timeline_wait", [_vp, _u64, _u64, ctypes.POINTER(_u32)])
    _sig("compushady_shared_timeline_export", [_vp, ctypes.POINTER(_SharedFence)])
    _sig("compushady_shared_fence_close", [ctypes.POINTER(_SharedFence)])
    _sig("compushady_queue_wait_shared", [_vp, _vp, _u64])
    _sig("compushady_queue_signal_shared", [_vp, _vp, _u64])
_sig("compushady_device_create_sampler2", [_vp, ctypes.POINTER(_SamplerDesc), _out])
_sig("compushady_texture_view", [_vp, ctypes.POINTER(_ViewDesc), _out])
_sig("compushady_device_format_caps", [_vp, _u32, ctypes.POINTER(_FormatCaps)])
_sig("compushady_device_create_texture_multisampled", [_vp, _u32, _u32, _u32, _u32, _out])
_sig("compushady_device_sample_counts", [_vp, _u32, ctypes.POINTER(_u32)])
_sig("compushady_resource_samples", [_vp, ctypes.POINTER(_u32)])
_sig("compushady_resource_resolve_to", [_vp, _vp])
_sig("compushady_resource_resolve_to_submit", [_vp, _vp, _out])
_sig("compushady_command_list_resolve", [_vp, _vp, _vp])
_sig("compushady_texture_plane_layout", [_vp, _u32, _u32, ctypes.POINTER(_SubresourceLayout)])
_sig(
    "compushady_resource_bind_tiles",
    [_vp, _u32] + [ctypes.POINTER(_u32)] * 4 + [ctypes.POINTER(_vp), ctypes.POINTER(_u64), _vp],
)
_sig("compushady_resource_free", [_vp], None)
_sig("compushady_resource_info", [_vp, ctypes.POINTER(_ResourceInfo)])
_sig("compushady_resource_texture_desc", [_vp, ctypes.POINTER(_TextureDesc)])
_sig("compushady_resource_upload", [_vp, _vp, _usize, _u64])
_sig("compushady_resource_upload2d", [_vp, _vp, _usize, _u32, _u32, _u32, _u32])
_upload_releasing = _releasing("compushady_resource_upload")
_upload2d_releasing = _releasing("compushady_resource_upload2d")
_sig("compushady_resource_upload_chunked", [_vp, _vp, _usize, _u32, _vp, _usize])
_sig("compushady_resource_readback", [_vp, _u64, _u64, _vp, _usize, ctypes.POINTER(_usize)])
_sig("compushady_resource_readback_into", [_vp, _vp, _usize, _u64])
_sig("compushady_resource_readback2d", [_vp, _u32, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_resource_map", [_vp, ctypes.POINTER(_vp), ctypes.POINTER(_u64)])
_sig("compushady_resource_copy_to", [_vp, _vp, ctypes.POINTER(_CopyRegion)])
_sig("compushady_resource_bind_tile", [_vp, _u32, _u32, _u32, _vp, _u64, _u32])
_sig("compushady_device_create_sampler", [_vp, _u32, _u32, _u32, _u32, _u32, _out])
_sig("compushady_sampler_free", [_vp], None)
_sig(
    "compushady_device_create_compute",
    [_vp, _vp, _usize, _u32, _cstr, ctypes.POINTER(_u32)]
    + [ctypes.POINTER(_vp), _u32] * 4
    + [_u32, _u32, _vp, _out],
)
_sig("compushady_compute_free", [_vp], None)
_sig("compushady_device_create_compute2", [_vp, _vp, _usize, _u32, _cstr, ctypes.POINTER(_u32), ctypes.POINTER(_ComputeDesc), _out])
_sig("compushady_device_create_raytracer2", [_vp, _vp, _usize, _u32, ctypes.POINTER(_RayTracerDesc), _out])
_sig("compushady_device_create_rasterizer3", [_vp, _vp, _usize, _u32, _cstr, _vp, _usize, _u32, _cstr, ctypes.POINTER(_RasterizerDesc2), _out])
_sig(
    "compushady_device_create_mesh_rasterizer2",
    [_vp, _vp, _usize, _u32, _cstr, ctypes.POINTER(_u32), _vp, _usize, _u32, _cstr, ctypes.POINTER(_u32), _vp, _usize, _u32, _cstr, ctypes.POINTER(_RasterizerDesc2), _out],
)
_sig("compushady_buffer_view", [_vp, ctypes.POINTER(_BufferViewDesc), _out])
_sig("compushady_device_has_dynamic_constant_buffers", [_vp], _u32)
_sig("compushady_device_has_heap_acceleration_structures", [_vp], _u32)
_sig("compushady_device_has_draw_indirect_count", [_vp], _u32)
_sig("compushady_device_min_buffer_view_offset_alignment", [_vp], _u64)
_sig("compushady_command_list_heap_accesses", [_vp, ctypes.POINTER(_HeapAccess), _usize])
_sig("compushady_command_list_set_heap_accesses", [_vp, ctypes.POINTER(_HeapAccess), _usize])
_sig("compushady_command_list_clear_heap_accesses", [_vp])
_sig("compushady_command_list_set_dynamic_offsets", [_vp, ctypes.POINTER(_u32), _usize])
_sig("compushady_compute_dispatch", [_vp, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_compute_dispatch_indirect", [_vp, _vp, _u64, _vp, _usize])
_sig("compushady_compute_bind", [_vp, _u32, _u32, _vp])
_sig("compushady_compile_hlsl", [_cstr, _cstr, _cstr, _u32, _out])
_sig("compushady_compile_hlsl_with", [_cstr, _cstr, _cstr, _u32, ctypes.POINTER(_CompileOptions), _out])
_sig("compushady_last_diagnostic_count", [], _u32)
_sig("compushady_last_diagnostic", [_u32, ctypes.POINTER(_Diagnostic)])
_sig("compushady_compile_wgsl", [_cstr, _cstr, _u32, _out])
_sig("compushady_compile_glsl", [_cstr, _cstr, _u32, _out])
_sig(
    "compushady_shader_info",
    [_vp, ctypes.POINTER(_c_u8_p), ctypes.POINTER(_usize), ctypes.POINTER(_u32), ctypes.POINTER(_cstr), ctypes.POINTER(_u32)],
)
_sig("compushady_shader_free", [_vp], None)
_sig("compushady_device_create_swapchain", [_vp, _u32, _usize, _usize, _u32, _u32, _u32, _u32, _out])
_sig("compushady_device_create_swapchain2", [_vp, _u32, _usize, _usize, _u32, _u32, _u32, _u32, _u32, _out])
_sig("compushady_device_create_swapchain3", [_vp, _u32, _usize, _usize, _u32, _u32, _u32, _u32, _u32, _u32, _out])
_sig("compushady_device_create_swapchain4", [_vp, _u32, _usize, _usize, _u32, _u32, _u32, _u32, _u32, _u32, _u32, _out])
_sig("compushady_swapchain_wait_frame", [_vp, ctypes.c_uint64, ctypes.POINTER(_u32)])
_sig("compushady_device_has_frame_pacing", [_vp], _u32)
_sig("compushady_device_surface_formats", [_vp, _u32, _usize, _usize, _vp, _usize, ctypes.POINTER(_usize)])
_sig("compushady_device_surface_present_modes", [_vp, _u32, _usize, _usize, _vp, _usize, ctypes.POINTER(_usize)])
_sig("compushady_swapchain_present_mode", [_vp, ctypes.POINTER(_u32)])
_sig("compushady_swapchain_format", [_vp, ctypes.POINTER(_u32), ctypes.POINTER(_u32)])
_sig("compushady_swapchain_display_info", [_vp, ctypes.POINTER(_DisplayInfo)])
_sig("compushady_swapchain_set_hdr_metadata", [_vp, ctypes.POINTER(_HdrMetadata)])
_sig("compushady_swapchain_size", [_vp, ctypes.POINTER(_u32), ctypes.POINTER(_u32)])
_sig("compushady_swapchain_present", [_vp, _vp, _u32, _u32])
_sig("compushady_swapchain_acquire", [_vp, _vp])
_sig("compushady_swapchain_present_acquired", [_vp])
_sig("compushady_swapchain_out_of_date", [_vp, _vp])
_sig("compushady_resource_same", [_vp, _vp, _vp])
_sig("compushady_swapchain_free", [_vp], None)
_sig("compushady_compute_dispatch_submit", [_vp, _u32, _u32, _u32, _vp, _usize, _out])
_sig("compushady_compute_dispatch_indirect_submit", [_vp, _vp, _u64, _vp, _usize, _out])
_sig("compushady_resource_copy_to_submit", [_vp, _vp, ctypes.POINTER(_CopyRegion), _out])
_sig("compushady_fence_is_done", [_vp], _u32)
_sig("compushady_fence_wait", [_vp])
_sig("compushady_fence_free", [_vp], None)
_sig("compushady_device_create_video_encoder", [_vp, ctypes.POINTER(_VideoEncoderDesc), _out])
_sig("compushady_video_encoder_encode", [_vp, _vp, _u32, ctypes.POINTER(_vp), ctypes.POINTER(_usize)])
_sig("compushady_video_encoder_destroy", [_vp], None)
_sig("compushady_video_info", [_u32, _vp, _usize, ctypes.POINTER(_VideoInfo)])
_sig("compushady_video_access_units", [_u32, _vp, _usize, ctypes.POINTER(_usize), ctypes.POINTER(_usize), _usize, ctypes.POINTER(_usize)])
_sig("compushady_device_create_video_decoder", [_vp, ctypes.POINTER(_VideoDecoderDesc), _out])
_sig("compushady_video_decoder_decode", [_vp, _vp, _usize, _vp, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(_u32)])
_sig("compushady_video_decoder_destroy", [_vp], None)
_sig("compushady_bytes_free", [_vp, _usize], None)
_sig(
    "compushady_device_create_rasterizer",
    [_vp, _vp, _usize, _u32, _cstr, _vp, _usize, _u32, _cstr, ctypes.POINTER(_vp), _u32, _vp]
    + [ctypes.POINTER(_vp), _u32] * 4
    + [_u32, _u32, _u32, _u32, _vp, _out],
)
_sig(
    "compushady_device_create_rasterizer2",
    [_vp, _vp, _usize, _u32, _cstr, _vp, _usize, _u32, _cstr, ctypes.POINTER(_RasterizerDesc), _out],
)
_sig("compushady_rasterizer_draw_indexed", [_vp, _vp, _u64, _u32, _u32, _u32, _u32, ctypes.c_int32, _u32, _vp, _usize])
_sig("compushady_rasterizer_draw_indexed_indirect", [_vp, _vp, _u64, _u32, _vp, _u64, _u32, _u32, _vp, _u64, _vp, _usize, _vp])
_sig("compushady_rasterizer_free", [_vp], None)
_sig("compushady_rasterizer_draw", [_vp, _u32, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_rasterizer_draw_submit", [_vp, _u32, _u32, _u32, _u32, _vp, _usize, _out])
_sig("compushady_rasterizer_clear", [_vp, ctypes.POINTER(ctypes.c_float)])
_sig("compushady_rasterizer_clear_submit", [_vp, ctypes.POINTER(ctypes.c_float), _out])
_sig("compushady_rasterizer_bind", [_vp, _u32, _u32, _vp])
_sig("compushady_rasterizer_draw_indirect", [_vp, _vp, _u64, _u32, _u32, _vp, _u64, _vp, _usize, _vp])
_sig(
    "compushady_device_create_mesh_rasterizer",
    [_vp, _vp, _usize, _u32, _cstr, _vp, _vp, _usize, _u32, _cstr, _vp, _vp, _usize, _u32, _cstr, ctypes.POINTER(_vp), _u32, _vp]
    + [ctypes.POINTER(_vp), _u32] * 4
    + [_u32, _u32, _u32, _u32, _vp, _out],
)
_sig("compushady_device_mesh_shader_limits", [_vp, _vp])
_sig("compushady_device_has_shading_rate", [_vp], _u32)
_sig("compushady_device_has_shading_rate_image", [_vp], _u32)
_sig("compushady_device_max_views", [_vp], _u32)
_sig("compushady_device_shading_rate_limits", [_vp, _vp])
_sig("compushady_shading_rate_image_value", [_u32], _u32)
_sig("compushady_device_create_shading_rate_image", [_vp, _u32, _u32, _out])
_sig("compushady_device_upload_shading_rates", [_vp, _vp, _vp, _usize])
_sig("compushady_rasterizer_draw_shaded", [_vp, _u32, _vp, _u32, _u32, _u32, _u32, _vp, _usize, _vp])
_sig("compushady_command_list_set_shading_rate", [_vp, _u32])
_sig("compushady_command_list_set_shading_rate_image", [_vp, _vp])
_sig("compushady_device_has_depth_clamp", [_vp], _u32)
_sig("compushady_device_has_conservative_rasterization", [_vp], _u32)
_sig("compushady_device_has_depth_bounds", [_vp], _u32)
_sig("compushady_device_has_vertex_buffers", [_vp], _u32)
_sig("compushady_command_list_set_depth_bounds", [_vp, ctypes.c_float, ctypes.c_float])
_sig("compushady_resource_generate_mips", [_vp, _vp])
_sig("compushady_command_list_generate_mips", [_vp, _vp])
_sig("compushady_device_compress_texture", [_vp, _vp, _u32, _out])
_sig("compushady_device_has_occlusion_queries", [_vp], _u32)
_sig("compushady_device_has_pipeline_statistics", [_vp], _u32)
_sig("compushady_device_create_queries", [_vp, _u32, _u32, _out])
_sig("compushady_queries_free", [_vp], None)
_sig("compushady_query_result_size", [_u32], _u64)
_sig("compushady_command_list_begin_query", [_vp, _vp, _u32])
_sig("compushady_command_list_end_query", [_vp, _vp, _u32])
_sig("compushady_command_list_resolve_queries", [_vp, _vp, _u32, _u32, _vp, _u64])
_sig("compushady_device_has_density_map", [_vp], _u32)
_sig("compushady_device_density_map_limits", [_vp, _vp])
_sig("compushady_device_create_density_map", [_vp, _u32, _u32, _out])
_sig("compushady_device_create_density_map_array", [_vp, _u32, _u32, _u32, _out])
_sig("compushady_device_adopt_density_map_array", [_vp, ctypes.POINTER(_NativeResource), _u32, _u32, _u32, _out])
_sig("compushady_device_adopt_density_map", [_vp, ctypes.POINTER(_NativeResource), _u32, _u32, _out])
_sig("compushady_device_upload_densities", [_vp, _vp, ctypes.POINTER(ctypes.c_float), _usize])
_sig("compushady_command_list_set_density_map", [_vp, _vp])
_sig("compushady_device_has_tessellation", [_vp], _u32)
_sig("compushady_device_create_tessellation_rasterizer", [_vp] + [_vp, _usize, _u32, _cstr] * 4 + [_u32, ctypes.POINTER(_RasterizerDesc2), _out])
_sig("compushady_device_create_sampler3", [_vp, ctypes.POINTER(_SamplerDesc), _u32, _out])
_sig("compushady_compile_wgsl_overrides", [_cstr, _cstr, _u32, ctypes.POINTER(_cstr), ctypes.POINTER(ctypes.c_double), _u32, _out])
_sig("compushady_rasterizer_dispatch_mesh", [_vp, _u32, _u32, _u32, _vp, _usize, _vp])
_sig("compushady_rasterizer_dispatch_mesh_indirect", [_vp, _vp, _u64, _u32, _u32, _vp, _u64, _vp, _usize, _vp])
_sig("compushady_device_create_descriptor_heap", [_vp, _u32, _u32, _out])
_sig("compushady_descriptor_heap_free", [_vp], None)
_sig("compushady_descriptor_heap_add", [_vp, _u32, _vp, ctypes.POINTER(_u32)])
_sig("compushady_descriptor_heap_add_sampler", [_vp, _vp, ctypes.POINTER(_u32)])
_sig("compushady_descriptor_heap_set", [_vp, _u32, _u32, _vp])
_sig("compushady_descriptor_heap_set_sampler", [_vp, _u32, _vp])
_sig("compushady_descriptor_heap_remove", [_vp, _u32, _u32])
_sig("compushady_descriptor_heap_info", [_vp] + [ctypes.POINTER(_u32)] * 4)
_sig("compushady_reflect_hlsl", [_cstr, _cstr, _cstr, _out])
_sig("compushady_reflect_hlsl_with", [_cstr, _cstr, _cstr, ctypes.POINTER(_CompileOptions), _out])
_sig("compushady_reflect_wgsl", [_cstr, _out])
_sig("compushady_reflect_glsl", [_cstr, _out])
_sig("compushady_reflect_spirv", [_vp, _usize, _out])
_sig("compushady_reflect_hlsl_used", [_cstr, _cstr, _cstr, _out])
_sig("compushady_reflect_hlsl_used_with", [_cstr, _cstr, _cstr, ctypes.POINTER(_CompileOptions), _out])
_sig("compushady_reflect_wgsl_used", [_cstr, _cstr, _out])
_sig("compushady_reflect_glsl_used", [_cstr, _cstr, _out])
_sig("compushady_reflect_spirv_used", [_vp, _usize, _out])
_sig("compushady_shader_reflection_blob", [_vp, _usize, _u32, _cstr, _out])
_sig("compushady_shader_reflection_hlsl", [_cstr, _cstr, _cstr, ctypes.POINTER(_CompileOptions), _out])
_sig("compushady_shader_reflection_wgsl", [_cstr, _cstr, _out])
_sig("compushady_shader_reflection_glsl", [_cstr, _cstr, _out])
_sig("compushady_device_create_blas_triangles", [_vp, _vp, _u64, _u32, _u32, _vp, _u32, _out])
_sig("compushady_device_create_blas_aabbs", [_vp, _vp, _u64, _u32, _u32, _out])
_sig("compushady_blas_free", [_vp], None)
_sig("compushady_blas_size", [_vp], _u64)
_sig("compushady_device_create_tlas", [_vp, _u32, _out])
_sig("compushady_device_create_blas_with", [_vp, ctypes.POINTER(_BlasDesc), _out])
_sig("compushady_device_has_feature", [_vp, _cstr, ctypes.POINTER(_u32)])
_sig("compushady_device_has_opacity_micromap", [_vp], _u32)
_sig("compushady_device_cluster_limits", [_vp, ctypes.POINTER(_ClusterLimits)])
_sig("compushady_device_create_clusters", [_vp, ctypes.POINTER(_ClustersDesc), _out])
_sig("compushady_clusters_free", [_vp], None)
_sig("compushady_clusters_address", [_vp, _u32], _u64)
_sig("compushady_clusters_slot_size", [_vp], _u64)
_sig("compushady_clusters_size", [_vp], _u64)
_sig("compushady_device_create_cluster_blas", [_vp, _vp, _u32, _out])
_sig("compushady_command_list_build_clusters", [_vp, _vp, _u32, ctypes.POINTER(_ClusterInput), ctypes.POINTER(_Cluster), _usize])
_sig("compushady_command_list_build_cluster_blas", [_vp, _vp, ctypes.POINTER(_u32), _usize])
_sig("compushady_command_list_build_cluster_blas_from", [_vp, _vp, _vp, _u64, _u32])
_sig("compushady_device_create_micromap", [_vp, ctypes.POINTER(_MicromapUsage), _usize, _out])
_sig("compushady_micromap_free", [_vp], None)
_sig("compushady_micromap_size", [_vp], _u64)
_sig("compushady_command_list_build_micromap", [_vp, _vp, _vp, _u64, _vp, _u64])
_sig("compushady_device_create_blas_with_micromaps", [_vp, ctypes.POINTER(_BlasDesc), ctypes.POINTER(_BlasMicromap), _out])
_sig("compushady_device_create_tlas_with", [_vp, ctypes.POINTER(_TlasDesc), _out])
_sig(
    "compushady_tlas_build",
    [_vp, ctypes.POINTER(_vp), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(_u32), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(_u32), _u32],
)
_sig("compushady_tlas_resource", [_vp, _out])
_sig("compushady_tlas_free", [_vp], None)
_sig(
    "compushady_device_create_raytracer",
    [_vp, _vp, _usize, _u32, _cstr, ctypes.POINTER(_cstr), _u32]
    + [ctypes.POINTER(_cstr)] * 3
    + [_u32, ctypes.POINTER(_cstr), _u32, _u32, _u32, _u32]
    + [ctypes.POINTER(_vp), _u32] * 4
    + [_u32, _vp, _out],
)
_sig("compushady_raytracer_free", [_vp], None)
_sig("compushady_raytracer_dispatch_rays", [_vp, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_raytracer_dispatch_rays_submit", [_vp, _u32, _u32, _u32, _vp, _usize, _out])
_sig("compushady_raytracer_dispatch_rays_indirect", [_vp, _vp, _u64, _vp, _usize])
_sig("compushady_raytracer_dispatch_rays_indirect_submit", [_vp, _vp, _u64, _vp, _usize, _out])
_sig("compushady_raytracer_bind", [_vp, _u32, _u32, _vp])
_sig("compushady_device_create_command_list", [_vp, _out])
_sig("compushady_command_list_free", [_vp], None)
_sig("compushady_command_list_dispatch", [_vp, _vp, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_command_list_dispatch_indirect", [_vp, _vp, _vp, _u64, _vp, _usize])
_sig("compushady_command_list_dispatch_rays", [_vp, _vp, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_command_list_dispatch_rays_indirect", [_vp, _vp, _vp, _u64, _vp, _usize])
_sig("compushady_command_list_draw", [_vp, _vp, _u32, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_command_list_draw_indirect", [_vp, _vp, _vp, _u64, _u32, _u32, _vp, _u64, _vp, _usize])
_sig("compushady_command_list_dispatch_mesh", [_vp, _vp, _u32, _u32, _u32, _vp, _usize])
_sig("compushady_command_list_dispatch_mesh_indirect", [_vp, _vp, _vp, _u64, _u32, _u32, _vp, _u64, _vp, _usize])
_sig("compushady_command_list_clear", [_vp, _vp, ctypes.POINTER(ctypes.c_float)])
_sig("compushady_command_list_copy", [_vp, _vp, _vp, ctypes.POINTER(_CopyRegion)])
_sig(
    "compushady_command_list_build_tlas",
    [_vp, _vp, ctypes.POINTER(_vp), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(_u32), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(_u32), ctypes.POINTER(_u32), _usize, _u32],
)
_sig("compushady_command_list_build_blas", [_vp, _vp, ctypes.POINTER(_BlasGeometry), _usize, _u32])
_sig("compushady_command_list_barrier", [_vp, ctypes.POINTER(_vp), _usize])
_sig("compushady_command_list_begin_render", [_vp, ctypes.POINTER(_RenderPassDesc)])
_sig("compushady_command_list_end_render", [_vp])
_f32 = ctypes.c_float
_sig("compushady_command_list_set_viewport", [_vp, _f32, _f32, _f32, _f32, _f32, _f32])
_sig("compushady_command_list_set_scissor", [_vp, _u32, _u32, _u32, _u32])
_sig("compushady_command_list_set_blend_constant", [_vp, ctypes.POINTER(_f32)])
_sig("compushady_command_list_set_index_buffer", [_vp, _vp, _u64, _u32])
_sig("compushady_command_list_set_vertex_buffer", [_vp, _u32, _vp, _u64])
_sig("compushady_command_list_draw_indexed", [_vp, _vp, _u32, _u32, _u32, ctypes.c_int32, _u32, _vp, _usize])
_sig("compushady_command_list_draw_indexed_indirect", [_vp, _vp, _vp, _u64, _u32, _u32, _vp, _u64, _vp, _usize])
_sig("compushady_device_submit", [_vp, _vp, _out])
_sig("compushady_device_has_reusable_lists", [_vp], _u32)
_sig("compushady_device_create_reusable_command_list", [_vp, _out])
_sig("compushady_command_list_finish", [_vp, _out])
_sig("compushady_device_submit_recorded", [_vp, _vp, _out])
_sig("compushady_recorded_list_label", [_vp], _vp)
_sig("compushady_recorded_list_free", [_vp], None)
_sig("compushady_device_has_async_compute", [_vp], _u32)
_sig("compushady_device_has_copy_queue", [_vp], _u32)
_sig("compushady_device_has_copy_timestamps", [_vp], _u32)
_sig("compushady_device_get_queue", [_vp, _u32, _out])
_sig("compushady_queue_free", [_vp], None)
_sig("compushady_queue_kind", [_vp], _u32)
_sig("compushady_queue_submit", [_vp, _vp, _out])
_sig("compushady_queue_submit_recorded", [_vp, _vp, _out])
_sig("compushady_queue_wait", [_vp, _vp])
_sig("compushady_queue_timestamp_period_ns", [_vp], ctypes.c_double)
_sig("compushady_device_create_command_list_for", [_vp, _u32, _out])
_sig("compushady_device_create_reusable_command_list_for", [_vp, _u32, _out])
_sig("compushady_device_wait_idle", [_vp])
_sig("compushady_device_create_tlas_instances", [_vp, _u32, _out])
_sig("compushady_tlas_instances_max", [_vp], _u32)
_sig(
    "compushady_tlas_instances_write",
    [_vp, ctypes.POINTER(_vp), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(_u32), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(_u32), ctypes.POINTER(_u32), _usize],
)
_sig(
    "compushady_tlas_instances_write_range",
    [_vp, _u32, ctypes.POINTER(_vp), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(_u32), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(_u32), ctypes.POINTER(_u32), _usize],
)
_sig("compushady_tlas_instances_free", [_vp], None)
_sig("compushady_command_list_build_tlas_from", [_vp, _vp, _vp, _u32])
_sig("compushady_command_list_write_tlas_transforms", [_vp, _vp, _vp, _u64, _u32, _u32])
_sig("compushady_last_device_lost_report", [ctypes.POINTER(_DeviceLostReport)])
_sig("compushady_set_breadcrumbs", [_u32], None)
_sig("compushady_set_pipeline_cache", [_u32], None)
_sig("compushady_device_is_lost", [_vp], _u32)
_sig("compushady_device_debug_lose", [_vp, _cstr])
_sig("compushady_device_create_timestamps", [_vp, _u32, _out])
_sig("compushady_timestamps_free", [_vp], None)
_sig("compushady_device_timestamp_period_ns", [_vp], ctypes.c_double)
_sig("compushady_device_has_timestamps", [_vp], _u32)
_sig("compushady_device_has_int64_atomics", [_vp], _u32)
_sig("compushady_device_has_int64_atomics_shared", [_vp], _u32)
_sig("compushady_device_has_int64_atomics_min_max", [_vp], _u32)
_sig("compushady_device_has_shader_execution_reordering", [_vp], _u32)
_sig("compushady_device_has_hit_objects", [_vp], _u32)
_sig("compushady_command_list_set_label", [_vp, _cstr])
_sig("compushady_command_list_push_group", [_vp, _cstr])
_sig("compushady_command_list_pop_group", [_vp])
_sig("compushady_command_list_marker", [_vp, _cstr])
_sig("compushady_command_list_write_timestamp", [_vp, _vp, _u32])
_sig("compushady_command_list_resolve_timestamps", [_vp, _vp, _u32, _u32, _vp, _u64])
for _kind in ("resource", "compute", "rasterizer", "raytracer", "sampler", "heap", "descriptor_heap", "blas", "recorded_list", "queue", "timestamps", "queries"):
    _sig("compushady_{0}_set_label".format(_kind), [_vp, _cstr])
_sig("compushady_resource_label", [_vp], _vp)
_sig("compushady_queue_label", [_vp], _vp)
if hasattr(_lib, "compushady_metal_create_layer"):
    _sig("compushady_metal_create_layer", [_vp], _vp)

_WINDOW_KINDS = {"win32": 1, "xlib": 2, "wayland": 3, "android": 4, "xcb": 5, "drm": 6, "appkit": 7}

__version__ = _lib.compushady_version().decode("utf8")

_EXCEPTIONS = {
    1: "BufferException",
    2: "Texture1DException",
    3: "Texture2DException",
    4: "Texture3DException",
    5: "SamplerException",
    6: "HeapException",
    10: "UnknownBackend",
}


_SEVERITIES = {0: "error", 1: "warning", 2: "note"}


def _last_diagnostics():
    import compushady

    diagnostics = []
    for i in range(_lib.compushady_last_diagnostic_count()):
        d = _Diagnostic()
        if _lib.compushady_last_diagnostic(i, ctypes.byref(d)) == 0:
            diagnostics.append(
                compushady.Diagnostic(
                    d.file.decode("utf8", "replace") if d.file else None,
                    d.line,
                    d.column,
                    _SEVERITIES.get(d.severity, "error"),
                    (d.message or b"").decode("utf8", "replace"),
                )
            )
    return diagnostics


def _last_device_lost(message):
    """(reason, report) of this thread's last device loss: the report is a dict, or None when
    breadcrumbs were off."""
    report = _DeviceLostReport()
    if _lib.compushady_last_device_lost_report(ctypes.byref(report)) != 0:
        return message, None

    def text(pointer):
        return pointer.decode("utf8", "replace") if pointer else None

    reason = text(report.reason) or message
    if not report.has_report:
        return reason, None
    return reason, {
        "list": text(report.list) or "",
        "open_groups": [text(report.open_groups[i]) for i in range(report.open_group_count)],
        "last_completed": text(report.last_completed),
        "fault_address": report.fault_address if report.has_fault_address else None,
        "fault_resources": [text(report.fault_resources[i]) for i in range(report.fault_resource_count)],
        "details": text(report.details) or "",
        "submission": report.submission,
        "queue": report.queue,
    }


def _raise(code):
    message = (_lib.compushady_last_error() or b"").decode("utf8", "replace")
    if code == 13:
        import compushady

        raise compushady.DeviceLost(message, *_last_device_lost(message))
    if code == 12:
        # read the diagnostics while they are still this thread's
        import compushady

        raise compushady.ShaderError(message, _last_diagnostics())
    if code in _EXCEPTIONS:
        import compushady

        raise getattr(compushady, _EXCEPTIONS[code])(message)
    if code in (7, 11):
        raise ValueError(message)
    if code == 8:
        raise NotImplementedError(message)
    if code == 14:
        raise OSError(message)
    raise Exception(message)


def _check(code):
    if code != 0:
        _raise(code)


def _take_string(ptr):
    if not ptr:
        return ""
    try:
        return ctypes.cast(ptr, _cstr).value.decode("utf8", "replace")
    finally:
        _lib.compushady_string_free(ptr)


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    ]


try:
    # CPython: read-only buffers are read in place and bytes results are filled in place.
    _get_buffer = ctypes.pythonapi.PyObject_GetBuffer
    _get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
    _get_buffer.restype = ctypes.c_int
    _release_buffer = ctypes.pythonapi.PyBuffer_Release
    _release_buffer.argtypes = [ctypes.POINTER(_PyBuffer)]
    _release_buffer.restype = None
    _new_bytes = ctypes.pythonapi.PyBytes_FromStringAndSize
    _new_bytes.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
    _new_bytes.restype = ctypes.py_object
    _bytes_address = ctypes.pythonapi.PyBytes_AsString
    _bytes_address.argtypes = [ctypes.py_object]
    _bytes_address.restype = ctypes.c_void_p
    _CPYTHON = True
except Exception:
    _CPYTHON = False


class _Pinned(object):
    """The address of a buffer-protocol object (PyObject_GetBuffer), held until dropped."""

    def __init__(self, obj):
        self.view = _PyBuffer()
        self.held = False
        _get_buffer(obj, ctypes.byref(self.view), 0)  # PyBUF_SIMPLE; raises BufferError
        self.held = True

    def __del__(self):
        if getattr(self, "held", False):
            self.held = False
            _release_buffer(ctypes.byref(self.view))


def _filled_bytes(size, fill):
    """bytes of ``size`` written by ``fill(address)``: one copy on CPython."""
    if _CPYTHON and size > 0:
        out = _new_bytes(None, size)
        fill(_bytes_address(out))
        return out
    out = ctypes.create_string_buffer(max(size, 1))
    fill(ctypes.addressof(out))
    return out.raw[:size]


# The pointers _readable and _writable return are only ever passed to C (c_void_p arguments,
# which take bytes in place and byref() of a ctypes object): building a c_void_p costs more
# than the call it is for (scripts/bench_binding.py).


def _readable(data):
    """(pointer, length, keepalive) for any bytes-like object (None: no data)."""
    if data is None:
        return None, 0, None
    if isinstance(data, bytes):
        return data, len(data), data
    if type(data) is bytearray:
        if not data:
            return None, 0, None
        first = ctypes.c_char.from_buffer(data)
        return ctypes.byref(first), len(data), first
    view = memoryview(data)
    if view.nbytes == 0:
        return None, 0, None
    if not view.c_contiguous:
        data = view.tobytes()
        return data, len(data), data
    if view.readonly:
        if _CPYTHON:
            pinned = _Pinned(view)
            return _vp(pinned.view.buf), pinned.view.len, (view, pinned)
        data = view.tobytes()
        return data, len(data), data
    first = ctypes.c_char.from_buffer(view)
    return ctypes.byref(first), view.nbytes, (view, first)


def _writable(data):
    if type(data) is bytearray:
        if not data:
            return None, 0, None
        first = ctypes.c_char.from_buffer(data)
        return ctypes.byref(first), len(data), first
    view = memoryview(data)
    if view.readonly:
        raise ValueError("expected a writable buffer")
    if not view.c_contiguous:
        raise ValueError("expected a contiguous buffer")
    if view.nbytes == 0:
        return None, 0, None
    first = ctypes.c_char.from_buffer(view)
    return ctypes.byref(first), view.nbytes, (view, first)


class _Handle(object):
    _free = None

    def __init__(self, handle):
        self._as_parameter_ = handle

    def __del__(self):
        handle = getattr(self, "_as_parameter_", None)
        if handle and self._free is not None:
            try:
                self._free(handle)
            except Exception:  # interpreter shutdown
                pass
            self._as_parameter_ = None


# ctypes takes a str, bytes, an int and any _Handle for a c_void_p argument, whatever object the
# function wants, and the library then reads wild memory. What a caller of the package hands over
# as an object to pass on goes through one of the functions below, and so does the `handle` of a
# public object: a SharedMemory's or a SharedFence's is an int. (Not the BLASes of TLAS instances,
# thousands a frame: an int among them is an AttributeError.)


def _handle_arg(cls):
    """The check of a ``cls``: a function that returns its argument if it is one, an object standing
    for one (with ``_as_parameter_``) or None (which the library refuses itself), and raises
    TypeError otherwise. A function for each class: Python inlines a call to it, unlike a partial."""

    def check(handle):
        if type(handle) is cls or handle is None or isinstance(handle, cls) or (not isinstance(handle, _Handle) and hasattr(handle, "_as_parameter_")):
            return handle
        raise TypeError("expected a {0}, not {1}".format(cls.__name__, type(handle).__name__))

    return check


def _pointer(arg, handle):
    """The pointer in a struct's field: ``handle`` checked by ``arg`` (``_resource_arg``...), or None."""
    return arg(handle)._as_parameter_ if handle is not None else None


def _pointers(arg, handles):
    """An array of the pointers of ``handles``, each checked by ``arg``, and its length."""
    pointers = [arg(h)._as_parameter_ for h in handles]
    return ctypes.cast((_vp * max(len(pointers), 1))(*pointers), ctypes.POINTER(_vp)), len(pointers)


def _device_arg(device):
    """``device`` if it is a ``Device`` or an object standing for one: with ``_as_parameter_``, or
    with any of the methods the constructors call."""
    if isinstance(device, Device):
        return device
    if not isinstance(device, _Handle) and (hasattr(device, "_as_parameter_") or any(hasattr(device, name) for name in _DEVICE_METHODS)):
        return device
    raise TypeError("a device is a compushady Device (get_discovered_devices, open_device), not {0}".format(type(device).__name__))


# The `sparse` argument and field of the create functions: bits.
_RESOURCE_SPARSE, _RESOURCE_SHARED, _RESOURCE_SUBSAMPLED = 1, 2, 4
_SAMPLER_SUBSAMPLED = 1

# SharedMemory.handle_type (the values of VkExternalMemoryHandleTypeFlagBits)
SHARED_HANDLE_OPAQUE_FD = 0x1
SHARED_HANDLE_OPAQUE_WIN32 = 0x2
SHARED_HANDLE_D3D12_RESOURCE = 0x40
# An NT handle of a D3D11 texture (D3D11_RESOURCE_MISC_SHARED_NTHANDLE): imported only.
SHARED_HANDLE_D3D11_TEXTURE = 0x8
# An IOSurfaceRef of this process (Metal): imported only.
SHARED_HANDLE_IOSURFACE = 0x10000000

# SharedFence.handle_type (the values of VkExternalSemaphoreHandleTypeFlagBits)
SHARED_FENCE_OPAQUE_FD = 0x1
SHARED_FENCE_OPAQUE_WIN32 = 0x2
# An ID3D12Fence or ID3D11Fence created shared (CreateSharedHandle).
SHARED_FENCE_D3D12_FENCE = 0x8
# An id<MTLSharedEvent> of this process (Metal).
SHARED_FENCE_METAL_EVENT = 0x20000000


class SharedMemory(object):
    """The memory of a shared buffer or texture as an OS handle (``Resource.export_shared``),
    with what an importer needs: ``handle_type`` (a ``SHARED_HANDLE_*`` constant), ``handle``
    (a Windows HANDLE or a file descriptor), ``size`` (bytes of the allocation), ``offset``,
    ``dedicated``, ``memory_type`` (Vulkan), ``resource_size`` and, for a texture,
    ``dimension`` (0 for a buffer), ``format``, ``width``, ``height``, ``depth``, ``slices``,
    ``mips`` and ``mutable_format``.

    The handle is this object's: ``close()`` (or the end of a ``with`` block, or the object's
    end) closes it, which every importer allows once it has imported the memory. ``detach()``
    gives it away instead: for a file descriptor handed to an importer that takes it over
    (Vulkan, CUDA)."""

    def __init__(self, native):
        self._native = native
        self._open = True
        for field, _ in _SharedMemory._fields_:
            setattr(self, field, getattr(native, field))

    def close(self):
        if self._open:
            self._open = False
            _check(_lib.compushady_shared_memory_close(ctypes.byref(self._native)))

    def detach(self):
        """The handle, no longer closed by this object."""
        self._open = False
        return self.handle

    @property
    def closed(self):
        return not self._open

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown
            pass

    def __repr__(self):
        return "SharedMemory(handle_type={0:#x}, handle={1:#x}, size={2}, dimension={3})".format(self.handle_type, self.handle, self.size, self.dimension)


class SharedFence(object):
    """A timeline fence as an OS handle (``SharedTimeline.export_shared``, or built from another
    API's handle with ``SharedFence(handle_type, handle)``): ``handle_type`` (a
    ``SHARED_FENCE_*`` constant) and ``handle``. ``close()``, ``detach()`` and ``with`` as
    ``SharedMemory``; one built from a handle does not close it unless ``owned=True``."""

    def __init__(self, handle_type, handle, owned=False, version=1):
        self._native = _SharedFence(version, handle_type, handle)
        self.version, self.handle_type, self.handle = version, handle_type, handle
        self._open = owned

    @classmethod
    def _of(cls, native):
        return cls(native.handle_type, native.handle, owned=True, version=native.version)

    def close(self):
        if self._open:
            self._open = False
            _check(_lib.compushady_shared_fence_close(ctypes.byref(self._native)))

    def detach(self):
        """The handle, no longer closed by this object."""
        self._open = False
        return self.handle

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown
            pass

    def __repr__(self):
        return "SharedFence(handle_type={0:#x}, handle={1:#x})".format(self.handle_type, self.handle)


class SharedTimeline(_Handle):
    """A 64-bit timeline fence shared with other devices and APIs (``Device.create_shared_fence``,
    ``Device.import_fence``): queues wait for and signal its values on the GPU
    (``Queue.wait_shared``, ``Queue.signal_shared``), the CPU here."""

    _free = _lib.compushady_shared_timeline_free if hasattr(_lib, "compushady_shared_timeline_free") else None

    @property
    def value(self):
        """The value the fence has reached."""
        v = _u64()
        _check(_lib.compushady_shared_timeline_value(self, ctypes.byref(v)))
        return v.value

    def signal(self, value):
        """Set the value from the CPU."""
        _check(_lib.compushady_shared_timeline_signal(self, value))

    def wait(self, value, timeout=None):
        """Block until the fence reaches ``value``, at most ``timeout`` seconds (None: no
        limit). False on timeout."""
        ns = 0xFFFFFFFFFFFFFFFF if timeout is None else max(0, int(timeout * 1e9))
        reached = _u32()
        _check(_lib.compushady_shared_timeline_wait(self, value, ns, ctypes.byref(reached)))
        return bool(reached.value)

    def export_shared(self):
        """A new ``SharedFence`` of the fence, closed by its ``close()``."""
        native = _SharedFence()
        _check(_lib.compushady_shared_timeline_export(self, ctypes.byref(native)))
        return SharedFence._of(native)


def _shared_arg(shared):
    if not isinstance(shared, SharedMemory):
        raise TypeError("expected a SharedMemory, not {0}".format(type(shared).__name__))
    if shared.closed:
        raise ValueError("the shared memory handle was closed or detached")
    return ctypes.byref(shared._native)


class _Labelled(_Handle):
    """A handle whose C API has ``compushady_<_label_kind>_set_label``."""

    _label_kind = None

    def set_label(self, label):
        _check(getattr(_lib, "compushady_{0}_set_label".format(self._label_kind))(self, _label_arg(label)))


def _label_arg(label):
    """``label`` as a C string: a str without NUL (C would cut the label there)."""
    if not isinstance(label, str):
        raise TypeError("a label must be a str, not {0}".format(type(label).__name__))
    if "\0" in label:
        raise ValueError("a label cannot contain a NUL character")
    return label.encode("utf8")


class Timestamps(_Labelled):
    """Timestamp query slots (``Device.create_timestamps``)."""

    _free = _lib.compushady_timestamps_free
    _label_kind = "timestamps"


QUERY_OCCLUSION, QUERY_PIPELINE_STATISTICS = 0, 1


class PipelineStatistics(
    collections.namedtuple(
        "PipelineStatistics",
        [
            "input_vertices",
            "input_primitives",
            "vertex_invocations",
            "geometry_invocations",
            "geometry_primitives",
            "clip_invocations",
            "clip_primitives",
            "pixel_invocations",
            "hull_invocations",
            "domain_invocations",
            "compute_invocations",
        ],
    )
):
    """The result of one ``QUERY_PIPELINE_STATISTICS`` query: eleven counters, ``SIZE`` (88)
    bytes as resolved. Counts are the device's own: implementations differ in how many times
    they run a shader for the same draw."""

    __slots__ = ()
    SIZE = 88

    @classmethod
    def from_bytes(cls, data, offset=0):
        """The statistics in the ``SIZE`` bytes of ``data`` at ``offset``."""
        return cls(*_struct.unpack_from("<11Q", data, offset))


class Queries(_Labelled):
    """Occlusion or pipeline statistics queries (``Device.create_queries``): ``kind`` (a
    ``QUERY_*``), ``count`` of them, each resolving to ``result_size`` bytes."""

    _free = _lib.compushady_queries_free
    _label_kind = "queries"
    kind = None
    count = 0

    @property
    def result_size(self):
        return _lib.compushady_query_result_size(self.kind)


class _DensityMapLimitsC(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("min_texel_width", "min_texel_height", "max_texel_width", "max_texel_height", "plain_targets")]


ClusterLimits = collections.namedtuple("ClusterLimits", ["max_vertices", "max_triangles", "max_geometry"])


class DensityMapLimits(collections.namedtuple("DensityMapLimits", ["min_texel_size", "max_texel_size", "plain_targets"])):
    """What fragment density maps can do (``Device.density_map_limits``): the smallest and the
    largest region of the targets a texel of a map may cover, in pixels (width, height), and
    ``plain_targets``: any texture can be a target of a pass with a density map (without it
    the targets are textures created with ``subsampled=True``)."""

    __slots__ = ()

    def min_size(self, width, height):
        """The smallest map (width, height in texels) for targets of ``width`` x ``height`` pixels."""
        return max(-(-width // max(self.max_texel_size[0], 1)), 1), max(-(-height // max(self.max_texel_size[1], 1)), 1)

    def max_size(self, width, height):
        """The largest map for targets of ``width`` x ``height`` pixels."""
        return max(-(-width // max(self.min_texel_size[0], 1)), 1), max(-(-height // max(self.min_texel_size[1], 1)), 1)


def _create(fn, *args):
    out = _vp()
    _check(fn(*(args + (ctypes.byref(out),))))
    return out.value


def create_cross_device_buffer(devices, size, stride=0, format=0):
    """One ``Resource`` per device over the same system memory."""
    count = len(devices)
    handles = (_vp * max(count, 1))(*[d._as_parameter_ for d in devices])
    out = (_vp * max(count, 1))()
    _check(_lib.compushady_create_cross_device_buffer(handles, count, size, stride, format, out))
    return [Resource(out[i], None) for i in range(count)]


def create_metal_layer(window_or_view):
    """A CAMetalLayer attached to an NSWindow's content view or an NSView (macOS)."""
    if not hasattr(_lib, "compushady_metal_create_layer"):
        raise NotImplementedError("CAMetalLayers exist only on Apple platforms")
    layer = _lib.compushady_metal_create_layer(window_or_view)
    if not layer:
        raise ValueError("unable to attach a CAMetalLayer to {0!r}".format(window_or_view))
    return layer


def available_backends():
    names = _take_string(_lib.compushady_available_backends())
    return [n for n in names.split(",") if n]


def default_backend():
    return _take_string(_lib.compushady_default_backend())


ShaderCacheStats = collections.namedtuple("ShaderCacheStats", ["hits", "misses", "entries", "bytes"])


def shader_cache_stats():
    stats = _ShaderCacheStats()
    _check(_lib.compushady_shader_cache_stats(ctypes.byref(stats)))
    return ShaderCacheStats(stats.hits, stats.misses, stats.entries, stats.bytes)


def shader_cache_clear():
    _check(_lib.compushady_shader_cache_clear())


def shader_cache_dir():
    ptr = _lib.compushady_shader_cache_dir()
    return _take_string(ptr) if ptr else None


def shader_cache_set_dir(path):
    _check(_lib.compushady_shader_cache_set_dir(os.fspath(path).encode("utf8")))


def shader_cache_set_enabled(enabled):
    _check(_lib.compushady_shader_cache_set_enabled(int(bool(enabled))))


def shader_cache_max_size():
    return _lib.compushady_shader_cache_max_size()


def shader_cache_set_max_size(size):
    _check(_lib.compushady_shader_cache_set_max_size(int(size)))


class Backend(object):
    """A backend, mirroring the legacy ``compushady.backends.<name>`` extension modules."""

    def __init__(self, name):
        self.name = name
        self._debug = False
        self._breadcrumbs = False
        self._pipeline_cache = False
        self._devices = None

    def enable_debug(self):
        self._debug = True

    def enable_breadcrumbs(self):
        """Record breadcrumbs (for ``DeviceLost.report``) on the devices this backend discovers."""
        self._breadcrumbs = True

    def enable_pipeline_cache(self):
        """Keep the driver's pipeline cache on disk for the devices this backend discovers."""
        self._pipeline_cache = True

    def get_discovered_devices(self):
        if self._devices is None:
            # the setting is process wide: apply it just for this discovery
            _lib.compushady_set_breadcrumbs(1 if self._breadcrumbs else 0)
            _lib.compushady_set_pipeline_cache(1 if self._pipeline_cache else 0)
            try:
                handle = _create(_lib.compushady_device_list_create, self.name.encode("utf8"), 1 if self._debug else 0)
            finally:
                _lib.compushady_set_breadcrumbs(0)
                _lib.compushady_set_pipeline_cache(0)
            try:
                count = _lib.compushady_device_list_len(handle)
                self._devices = [
                    Device(_create(_lib.compushady_device_list_get, handle, i)) for i in range(count)
                ]
            finally:
                _lib.compushady_device_list_free(handle)
        return list(self._devices)

    def open_device(self, luid=None, index=None):
        """The ``Device`` of one adapter, by ``luid`` (8 bytes, as ``Device.luid``) or ``index``
        (the API's enumeration order), without opening the other adapters as
        ``get_discovered_devices`` does. ValueError when there is no such adapter."""
        if (luid is None) == (index is None):
            raise ValueError("give luid or index")
        if luid is not None and len(luid) != 8:
            raise ValueError("a LUID has 8 bytes")
        _lib.compushady_set_breadcrumbs(1 if self._breadcrumbs else 0)
        _lib.compushady_set_pipeline_cache(1 if self._pipeline_cache else 0)
        try:
            handle = _create(_lib.compushady_device_open, self.name.encode("utf8"), 1 if self._debug else 0, bytes(luid) if luid is not None else None, index or 0)
        finally:
            _lib.compushady_set_breadcrumbs(0)
            _lib.compushady_set_pipeline_cache(0)
        return Device(handle)

    def get_shader_binary_type(self):
        devices = self.get_discovered_devices()
        return devices[0].shader_binary_type if devices else 1


class Device(_Handle):
    _free = _lib.compushady_device_free

    def __init__(self, handle):
        _Handle.__init__(self, handle)
        info = _DeviceInfo()
        _check(_lib.compushady_device_info(self, ctypes.byref(info)))
        self.name = info.name.decode("utf8", "replace")
        self.dedicated_video_memory = info.dedicated_video_memory
        self.dedicated_system_memory = info.dedicated_system_memory
        self.shared_system_memory = info.shared_system_memory
        self.vendor_id = info.vendor_id
        self.device_id = info.device_id
        self.is_hardware = bool(info.is_hardware)
        self.is_discrete = bool(info.is_discrete)
        self.shader_binary_type = info.shader_binary_type
        # The adapter LUID (8 bytes, as DXGI and Vulkan give it), or None.
        self.luid = bytes(bytearray(info.luid)) if info.has_luid else None
        self.backend = _lib.compushady_device_backend(self).decode("utf8")

    def __repr__(self):
        return "<compushady.Device '{0}' ({1})>".format(self.name, self.backend)

    def export_native(self):
        """This device as the 104 bytes of a NativeDevice, for ``Device.adopt`` in another copy of
        compushady in the process. It must outlive every device adopted from it."""
        native = _NativeDevice()
        _check(_lib.compushady_device_export_native(self, ctypes.byref(native)))
        return ctypes.string_at(ctypes.addressof(native), ctypes.sizeof(native))

    @classmethod
    def adopt(cls, native, owner=None):
        """The device a NativeDevice (bytes or int address) describes. `owner` stays referenced.
        Dropping the device and everything made from it blocks until its waits with other devices
        (``Queue.wait``) are over."""
        handle = _create(_lib.compushady_device_adopt_native, ctypes.byref(_struct_from(_NativeDevice, native)))
        device = cls(handle)
        device._owner = owner
        return device

    def adopt_buffer(self, native, size, heap_type, stride, format, owner=None):
        handle = _create(
            _lib.compushady_device_adopt_buffer, self, ctypes.byref(_struct_from(_NativeResource, native)), heap_type, size, stride, format
        )
        resource = Resource(handle)
        resource._owner = owner
        return resource

    def adopt_texture(self, native, desc, owner=None):
        handle = _create(
            _lib.compushady_device_adopt_texture, self, ctypes.byref(_struct_from(_NativeResource, native)), ctypes.byref(desc)
        )
        resource = Resource(handle)
        resource._owner = owner
        return resource

    def adopt_blas(self, native, owner=None):
        """A built Blas another copy of compushady exported (``Blas.export_native``): for this
        copy's TLASes, never built here. `owner` stays referenced."""
        blas = Blas(_create(_lib.compushady_device_adopt_blas, self, ctypes.byref(_struct_from(_NativeResource, native))))
        blas._owner = owner
        return blas

    def adopt_tlas(self, native, max_instances, owner=None):
        """A Tlas of room for `max_instances` another copy exported (``Tlas.export_native``): to
        trace, never built here. `owner` stays referenced."""
        tlas = Tlas(_create(_lib.compushady_device_adopt_tlas, self, ctypes.byref(_struct_from(_NativeResource, native)), max_instances))
        tlas._owner = owner
        return tlas

    def create_video_encoder(self, width, height, fps, bitrate, gop):
        """An H.264 encoder (NotImplementedError where the device has none: on Vulkan the
        video queue needs ``COMPUSHADY_VIDEO=1`` in the environment)."""
        desc = _VideoEncoderDesc(0, width, height, fps, bitrate, gop)
        return VideoEncoder(_create(_lib.compushady_device_create_video_encoder, self, ctypes.byref(desc)))

    def create_video_decoder(self, width, height, max_references, codec="h264", bits=8):
        """A decoder of "h264", "h265" or "av1" (NotImplementedError where the device has none: on
        Vulkan the video queue needs ``COMPUSHADY_VIDEO=1`` in the environment)."""
        desc = _VideoDecoderDesc(_video_codec(codec), width, height, max_references, bits)
        return VideoDecoder(_create(_lib.compushady_device_create_video_decoder, self, ctypes.byref(desc)))

    def get_debug_messages(self):
        messages = _take_string(_lib.compushady_device_debug_messages(self))
        return [m for m in messages.split("\n") if m]

    def create_heap(self, heap_type, size):
        return Heap(_create(_lib.compushady_device_create_heap, self, heap_type, size))

    def create_buffer(self, heap_type, size, stride=0, format=0, heap=None, heap_offset=0, sparse=False, shared=False):
        flags = (_RESOURCE_SPARSE if sparse else 0) | (_RESOURCE_SHARED if shared else 0)
        handle = _create(_lib.compushady_device_create_buffer, self, heap_type, size, stride, format, _heap_arg(heap), heap_offset, flags)
        return Resource(handle, heap)

    def _texture(self, dimension, width, height, depth, slices, format, heap, heap_offset, sparse, mips=1, mutable_format=False, shared=False, subsampled=False):
        flags = (_RESOURCE_SPARSE if sparse else 0) | (_RESOURCE_SHARED if shared else 0) | (_RESOURCE_SUBSAMPLED if subsampled else 0)
        desc = _TextureDesc(dimension, width, height, depth, slices, mips, format, flags, 1 if mutable_format else 0)
        handle = _create(_lib.compushady_device_create_texture2, self, ctypes.byref(desc), _heap_arg(heap), heap_offset)
        return Resource(handle, heap)

    def create_texture1d(self, width, format, heap=None, heap_offset=0, slices=1, sparse=False, mips=1, mutable_format=False, shared=False):
        return self._texture(1, width, 1, 1, slices, format, heap, heap_offset, sparse, mips, mutable_format, shared)

    def create_texture2d(self, width, height, format, heap=None, heap_offset=0, slices=1, sparse=False, mips=1, mutable_format=False, shared=False, samples=1, subsampled=False):
        if samples != 1:
            if heap is not None or slices != 1 or sparse or mips != 1 or mutable_format or shared or subsampled:
                raise ValueError("a multisampled texture has one mip and one slice, and is not sparse, shared, subsampled, of a mutable format or in a heap")
            return Resource(_create(_lib.compushady_device_create_texture_multisampled, self, width, height, format, samples))
        return self._texture(2, width, height, 1, slices, format, heap, heap_offset, sparse, mips, mutable_format, shared, subsampled)

    def create_texture3d(self, width, height, depth, format, heap=None, heap_offset=0, sparse=False, mips=1, mutable_format=False, shared=False):
        return self._texture(3, width, height, depth, 1, format, heap, heap_offset, sparse, mips, mutable_format, shared)

    def import_buffer(self, shared, size, stride=0, format=0):
        """A buffer of this device over the memory of a ``SharedMemory``."""
        return Resource(_create(_lib.compushady_device_import_buffer, self, _shared_arg(shared), size, stride, format))

    def create_shared_fence(self, initial=0):
        """A ``SharedTimeline`` at ``initial`` that other devices and APIs can import."""
        return SharedTimeline(_create(_lib.compushady_device_create_shared_fence, self, initial))

    def import_fence(self, shared):
        """A ``SharedTimeline`` of this device over the fence a ``SharedFence`` names; a file
        descriptor is the import's afterwards."""
        if not isinstance(shared, SharedFence):
            raise TypeError("expected a SharedFence, not {0}".format(type(shared).__name__))
        timeline = SharedTimeline(_create(_lib.compushady_device_import_fence, self, ctypes.byref(shared._native)))
        if shared.handle_type == SHARED_FENCE_OPAQUE_FD:
            shared.detach()
        return timeline

    def import_texture(self, shared):
        """A texture of this device over the memory of a ``SharedMemory`` (which describes it)."""
        if shared.dimension == 0:
            raise ValueError("the shared memory holds a buffer, not a texture")
        desc = _TextureDesc(
            shared.dimension, shared.width, shared.height, shared.depth, shared.slices, shared.mips, shared.format, _RESOURCE_SHARED, shared.mutable_format
        )
        return Resource(_create(_lib.compushady_device_import_texture, self, _shared_arg(shared), ctypes.byref(desc)))

    def create_sampler(self, address_mode_u, address_mode_v, address_mode_w, filter_min, filter_mag):
        return Sampler(
            _create(_lib.compushady_device_create_sampler, self, address_mode_u, address_mode_v, address_mode_w, filter_min, filter_mag)
        )

    def create_sampler2(self, address_mode_u, address_mode_v, address_mode_w, filter_min, filter_mag, filter_mip, anisotropy, compare, lod_min, lod_max, border, subsampled=False):
        desc = _SamplerDesc(
            address_mode_u,
            address_mode_v,
            address_mode_w,
            filter_min,
            filter_mag,
            filter_mip,
            anisotropy,
            0 if compare is None else 1,
            0 if compare is None else compare,
            lod_min,
            lod_max,
            border,
        )
        if subsampled:
            return Sampler(_create(_lib.compushady_device_create_sampler3, self, ctypes.byref(desc), _SAMPLER_SUBSAMPLED))
        return Sampler(_create(_lib.compushady_device_create_sampler2, self, ctypes.byref(desc)))

    def sample_counts(self, format):
        mask = _u32()
        _check(_lib.compushady_device_sample_counts(self, format, ctypes.byref(mask)))
        return [n for n in (1, 2, 4, 8) if mask.value & n]

    def format_caps(self, format):
        caps = _FormatCaps()
        _check(_lib.compushady_device_format_caps(self, format, ctypes.byref(caps)))
        return {name: bool(getattr(caps, name)) for name, _ in _FormatCaps._fields_}

    def create_compute(self, shader, cbv=(), srv=(), uav=(), samplers=(), push_size=0, bindless=0, heap=None, dynamic_cbv=()):
        code, length, keep = _readable(shader)
        binary_type = getattr(shader, "binary_type", None)
        if binary_type is None:
            binary_type = self.shader_binary_type
        entry_point = getattr(shader, "entry_point", None)
        workgroup = getattr(shader, "workgroup_size", None) or (0, 0, 0)
        workgroup_array = (_u32 * 3)(*workgroup)

        desc = _sized(_ComputeDesc)
        desc.cbv, desc.cbv_count = _pointers(_resource_arg, cbv)
        desc.srv, desc.srv_count = _pointers(_resource_arg, srv)
        desc.uav, desc.uav_count = _pointers(_resource_arg, uav)
        desc.samplers, desc.samplers_count = _pointers(_sampler_arg, samplers)
        desc.push_size = push_size
        desc.bindless = bindless
        desc.heap = _pointer(_descriptor_heap_arg, heap)
        desc.dynamic_cbv, desc.dynamic_cbv_count = _u32_array(dynamic_cbv)
        handle = _create(
            _lib.compushady_device_create_compute2,
            self,
            code,
            length,
            binary_type,
            entry_point.encode("utf8") if entry_point else None,
            workgroup_array,
            ctypes.byref(desc),
        )
        compute = Compute(handle)
        compute._heap = heap
        compute._keep = [list(cbv), list(srv), list(uav), list(samplers)]
        return compute

    def create_rasterizer(
        self,
        vs,
        ps,
        rtv=(),
        dsv=None,
        cbv=(),
        srv=(),
        uav=(),
        samplers=(),
        push_size=0,
        wireframe=False,
        ccw=False,
        bindless=0,
        heap=None,
        rtv_formats=(),
        dsv_format=0,
        blend=(),
        depth=None,
        cull=0,
        topology=0,
        dynamic_cbv=(),
        samples=0,
        views=0,
        alpha_to_coverage=False,
        depth_clamp=False,
        depth_bounds=False,
        density_map=False,
        conservative=False,
        hs=None,
        ds=None,
        control_points=0,
        vertex_buffers=(),
    ):
        """``blend``: one ((src, dst, op), (src, dst, op), write_mask) per colour target (colour,
        then alpha); ``depth``: (compare, write, bias constant, bias slope, bias clamp) or None
        for the default (Less, write, no bias). Enums use the C numbering. With ``hs`` and
        ``ds`` (hull and domain shader blobs) it is a tessellation pipeline of
        ``control_points`` vertices a patch."""

        def blob(shader):
            code, length, keep = _readable(shader)
            binary_type = getattr(shader, "binary_type", None)
            if binary_type is None:
                binary_type = self.shader_binary_type
            entry_point = getattr(shader, "entry_point", None)
            return [code, length, binary_type, entry_point.encode("utf8") if entry_point else None], keep

        vs_args, vs_keep = blob(vs)
        ps_args, ps_keep = blob(ps)
        if hs or ds:
            hs_args, hs_keep = blob(hs if hs else b"")
            ds_args, ds_keep = blob(ds if ds else b"")
        desc = _RasterizerDesc()
        desc.rtv, desc.rtv_count = _pointers(_resource_arg, rtv)
        desc.dsv = _pointer(_resource_arg, dsv)
        desc.cbv, desc.cbv_count = _pointers(_resource_arg, cbv)
        desc.srv, desc.srv_count = _pointers(_resource_arg, srv)
        desc.uav, desc.uav_count = _pointers(_resource_arg, uav)
        desc.samplers, desc.samplers_count = _pointers(_sampler_arg, samplers)
        desc.push_size = push_size
        desc.wireframe = 1 if wireframe else 0
        desc.ccw = 1 if ccw else 0
        desc.bindless = bindless
        desc.heap = _pointer(_descriptor_heap_arg, heap)
        rtv_formats = list(rtv_formats)
        desc.rtv_formats = (_u32 * max(len(rtv_formats), 1))(*rtv_formats)
        desc.rtv_formats_count = len(rtv_formats)
        desc.dsv_format = dsv_format or 0
        blend = list(blend)
        desc.blend = (_BlendState * max(len(blend), 1))(*[_BlendState(_BlendComponent(*c), _BlendComponent(*a), m) for c, a, m in blend])
        desc.blend_count = len(blend)
        if depth is not None:
            compare, write, desc.depth_bias_constant, desc.depth_bias_slope, desc.depth_bias_clamp = depth
            desc.depth_compare = compare
            desc.depth_write_disable = 0 if write else 1
        desc.cull = cull
        desc.topology = topology
        desc2 = _sized(_RasterizerDesc2)
        desc2.desc = desc
        desc2.dynamic_cbv, desc2.dynamic_cbv_count = _u32_array(dynamic_cbv)
        desc2.samples = samples
        desc2.views = views
        desc2.alpha_to_coverage = 1 if alpha_to_coverage else 0
        desc2.depth_clamp = 1 if depth_clamp else 0
        desc2.depth_bounds = 1 if depth_bounds else 0
        desc2.density_map = 1 if density_map else 0
        desc2.conservative = 1 if conservative else 0
        layouts = []
        for stride, per_instance, attributes in vertex_buffers:
            attributes = [_VertexAttribute(*a) for a in attributes]
            array = (_VertexAttribute * max(len(attributes), 1))(*attributes)
            layouts.append(_VertexBufferLayout(array, len(attributes), stride, 1 if per_instance else 0, 0))
        desc2.vertex_buffers = (_VertexBufferLayout * max(len(layouts), 1))(*layouts)
        desc2.vertex_buffers_count = len(layouts)
        if hs or ds:
            stages = tuple(vs_args + hs_args + ds_args + ps_args)
            rasterizer = Rasterizer(_create(_lib.compushady_device_create_tessellation_rasterizer, self, *(stages + (control_points, ctypes.byref(desc2)))))
        else:
            rasterizer = Rasterizer(_create(_lib.compushady_device_create_rasterizer3, self, *(tuple(vs_args + ps_args) + (ctypes.byref(desc2),))))
        rasterizer._keep = [list(rtv), [dsv], list(cbv), list(srv), list(uav), list(samplers)]
        rasterizer._heap = heap
        return rasterizer

    def create_mesh_rasterizer(
        self, amplification, ms, ps, rtv=(), dsv=None, cbv=(), srv=(), uav=(), samplers=(), push_size=0, wireframe=False, ccw=False, bindless=0, heap=None, dynamic_cbv=(), samples=0,
        alpha_to_coverage=False, depth_clamp=False, depth_bounds=False, density_map=False, conservative=False
    ):
        """A mesh pipeline: ``amplification`` (may be None), ``ms`` and ``ps`` shader blobs."""

        def blob(shader, with_size):
            code, length, keep = _readable(shader)
            binary_type = getattr(shader, "binary_type", None)
            if binary_type is None:
                binary_type = self.shader_binary_type
            entry_point = getattr(shader, "entry_point", None)
            args = [code, length, binary_type, entry_point.encode("utf8") if entry_point else None]
            if with_size:
                workgroup = getattr(shader, "workgroup_size", None) or (0, 0, 0)
                size = (_u32 * 3)(*workgroup)
                args.append(size)
                keep = [keep, size]
            return args, keep

        if amplification:
            as_args, as_keep = blob(amplification, True)
        else:
            as_args, as_keep = [None, 0, 0, None, None], None
        ms_args, ms_keep = blob(ms, True)
        ps_args, ps_keep = blob(ps, False)
        desc2 = _sized(_RasterizerDesc2)
        desc = desc2.desc
        desc.rtv, desc.rtv_count = _pointers(_resource_arg, rtv)
        desc.dsv = _pointer(_resource_arg, dsv)
        desc.cbv, desc.cbv_count = _pointers(_resource_arg, cbv)
        desc.srv, desc.srv_count = _pointers(_resource_arg, srv)
        desc.uav, desc.uav_count = _pointers(_resource_arg, uav)
        desc.samplers, desc.samplers_count = _pointers(_sampler_arg, samplers)
        desc.push_size = push_size
        desc.wireframe = 1 if wireframe else 0
        desc.ccw = 1 if ccw else 0
        desc.bindless = bindless
        desc.heap = _pointer(_descriptor_heap_arg, heap)
        desc2.dynamic_cbv, desc2.dynamic_cbv_count = _u32_array(dynamic_cbv)
        desc2.samples = samples
        desc2.alpha_to_coverage = 1 if alpha_to_coverage else 0
        desc2.depth_clamp = 1 if depth_clamp else 0
        desc2.depth_bounds = 1 if depth_bounds else 0
        desc2.density_map = 1 if density_map else 0
        desc2.conservative = 1 if conservative else 0
        handle = _create(_lib.compushady_device_create_mesh_rasterizer2, self, *(tuple(as_args + ms_args + ps_args) + (ctypes.byref(desc2),)))
        rasterizer = Rasterizer(handle)
        rasterizer._keep = [list(rtv), [dsv], list(cbv), list(srv), list(uav), list(samplers)]
        rasterizer._heap = heap
        return rasterizer

    @property
    def mesh_shader_limits(self):
        """Mesh pipeline limits (``MeshShaderLimits``), None without mesh shaders."""
        limits = _MeshShaderLimitsC()
        if _lib.compushady_device_mesh_shader_limits(self, ctypes.byref(limits)) != 0:
            return None
        return MeshShaderLimits(
            limits.max_threads_per_group,
            limits.max_output_vertices,
            limits.max_output_primitives,
            limits.max_payload_size,
            tuple(limits.max_groups_per_dimension),
            limits.max_groups_total,
            bool(limits.indirect_count),
        )


    def create_descriptor_heap(self, resources, samplers):
        return DescriptorHeap(_create(_lib.compushady_device_create_descriptor_heap, self, resources, samplers))

    def create_blas_triangles(self, vertices, vertex_count, vertex_stride=12, vertex_offset=0, indices=None, index_count=0):
        blas = Blas(
            _create(_lib.compushady_device_create_blas_triangles, self, _resource_arg(vertices), vertex_offset, vertex_stride, vertex_count, _resource_arg(indices), index_count)
        )
        blas._keep = [vertices, indices]
        return blas

    def create_blas_aabbs(self, aabbs, count, stride=24, offset=0):
        blas = Blas(_create(_lib.compushady_device_create_blas_aabbs, self, _resource_arg(aabbs), offset, stride, count))
        blas._keep = [aabbs]
        return blas

    def create_timestamps(self, count):
        return Timestamps(_create(_lib.compushady_device_create_timestamps, self, count))

    @property
    def timestamp_period_ns(self):
        return _lib.compushady_device_timestamp_period_ns(self)

    def has_feature(self, name):
        """Whether the device has the feature ``name``: a ``has_*`` property without its prefix
        (``"opacity_micromap"``), or any other yes-or-no field of Rust's ``Capabilities``
        (``"raytracing"``, ``"mesh_shader"``). ValueError for an unknown name."""
        has = _u32()
        _check(_lib.compushady_device_has_feature(self, name.encode("utf8"), ctypes.byref(has)))
        return bool(has.value)

    @property
    def has_timestamps(self):
        return bool(_lib.compushady_device_has_timestamps(self))

    @property
    def has_int64_atomics(self):
        """64-bit integer atomics on storage buffers (``Capabilities::int64_atomics``)."""
        return bool(_lib.compushady_device_has_int64_atomics(self))

    @property
    def has_int64_atomics_shared(self):
        """64-bit integer atomics on group-shared memory too (``Capabilities::int64_atomics_shared``)."""
        return bool(_lib.compushady_device_has_int64_atomics_shared(self))

    @property
    def has_opacity_micromap(self):
        """Opacity micromaps (``Capabilities::opacity_micromap``: VK_EXT_opacity_micromap, or
        D3D12 ray tracing tier 1.2)."""
        return bool(_lib.compushady_device_has_opacity_micromap(self))

    @property
    def has_cluster_acceleration(self):
        """Cluster acceleration structures (``Capabilities::cluster_acceleration``:
        VK_NV_cluster_acceleration_structure)."""
        return self.cluster_limits() is not None

    def cluster_limits(self):
        """What one cluster can hold, a ``ClusterLimits``, or None without clusters."""
        limits = _ClusterLimits()
        if _lib.compushady_device_cluster_limits(self, ctypes.byref(limits)) != 0:
            return None
        return ClusterLimits(limits.max_vertices, limits.max_triangles, limits.max_geometry)

    def create_clusters(self, count, max_vertices, max_triangles, max_geometry=0, vertex_format=VERTEX_F32X3, prefer=PREFER_FAST_TRACE):
        """A set of ``count`` cluster slots, none built."""
        desc = _ClustersDesc(count, max_vertices, max_triangles, max_geometry, vertex_format, prefer)
        return Clusters(_create(_lib.compushady_device_create_clusters, self, ctypes.byref(desc)))

    def create_cluster_blas(self, clusters, max_clusters):
        """An unbuilt BLAS of at most ``max_clusters`` clusters of ``clusters``."""
        return Blas(_create(_lib.compushady_device_create_cluster_blas, self, _clusters_arg(clusters), max_clusters))

    def create_micromap(self, usage):
        """An unbuilt opacity micromap: ``usage`` is (count, subdivision_level, format) tuples,
        format ``MICROMAP_TWO_STATE`` or ``MICROMAP_FOUR_STATE``."""
        items = (_MicromapUsage * max(len(usage), 1))(*[_MicromapUsage(c, l, f) for (c, l, f) in usage])
        return Micromap(_create(_lib.compushady_device_create_micromap, self, ctypes.cast(items, ctypes.POINTER(_MicromapUsage)), len(usage)))

    def create_blas_with_micromaps(self, geometry, micromaps, prefer=PREFER_FAST_TRACE, allow_update=False):
        """As ``create_blas_with``, with one entry per geometry in ``micromaps``: None, or
        (micromap, indices buffer, index_offset, index_format (INDEX_U16 / INDEX_U32),
        base_triangle). The BLAS keeps them alive."""
        if len(micromaps) != len(geometry):
            raise ValueError("one micromap entry per geometry")
        descs = (_GeometryDesc * max(len(geometry), 1))(*[g._native() for g in geometry])
        maps = (_BlasMicromap * max(len(micromaps), 1))(
            *[_BlasMicromap() if m is None else _BlasMicromap(_pointer(_micromap_arg, m[0]), _pointer(_resource_arg, m[1]), m[2], _INDEX_CODE[m[3]], m[4]) for m in micromaps]
        )
        desc = _BlasDesc(ctypes.cast(descs, ctypes.POINTER(_GeometryDesc)), len(geometry), prefer, 1 if allow_update else 0)
        return Blas(_create(_lib.compushady_device_create_blas_with_micromaps, self, ctypes.byref(desc), ctypes.cast(maps, ctypes.POINTER(_BlasMicromap))))

    @property
    def has_int64_atomics_min_max(self):
        """Unsigned 64-bit atomic min and max on storage buffers, their original value unread
        (``Capabilities::int64_atomics_min_max``: also on Metal from M2 GPUs)."""
        return bool(_lib.compushady_device_has_int64_atomics_min_max(self))

    @property
    def has_shader_execution_reordering(self):
        """``dx::MaybeReorderThread(hint, bits)`` in a ray generation shader regroups threads by
        ``hint`` (``Capabilities::shader_execution_reordering``: Vulkan with
        VK_EXT_ray_tracing_invocation_reorder or its NV twin; D3D12 with Shader Model 6.9 through
        the Agility SDK, ``COMPUSHADY_D3D12_SDK``). Every device compiles the call; elsewhere it
        does nothing."""
        return bool(_lib.compushady_device_has_shader_execution_reordering(self))

    @property
    def has_hit_objects(self):
        """``dx::HitObject`` in ray tracing libraries uses the device's own hit objects
        (``Capabilities::hit_objects``: Vulkan with VK_EXT_ray_tracing_invocation_reorder or its
        NV twin; D3D12 with Shader Model 6.9 through the Agility SDK, ``COMPUSHADY_D3D12_SDK``).
        ``dx::MaybeReorderThread(hit)`` regroups threads where ``has_shader_execution_reordering``
        is True too. Every device compiles it; elsewhere ``dx::HitObject::Invoke`` traces the ray."""
        return bool(_lib.compushady_device_has_hit_objects(self))

    @property
    def has_dynamic_constant_buffers(self):
        """Pipelines take ``dynamic_cbv`` (``Capabilities::dynamic_constant_buffers``)."""
        return bool(_lib.compushady_device_has_dynamic_constant_buffers(self))

    @property
    def has_shared_memory(self):
        """Buffers and textures can be created ``shared`` and shared memory imported
        (``Capabilities::shared_memory``): D3D12, and Vulkan with external memory."""
        return bool(_lib.compushady_device_has_shared_memory(self))

    @property
    def has_cross_device_buffers(self):
        """The device takes part in ``create_cross_device_buffer``
        (``Capabilities::cross_device_buffers``): Vulkan with VK_EXT_external_memory_host."""
        return bool(_lib.compushady_device_has_cross_device_buffers(self))

    @property
    def has_shared_fences(self):
        """Timeline fences can be shared with other devices and APIs
        (``Capabilities::shared_fences``): D3D12, and Vulkan with external semaphores."""
        return hasattr(_lib, "compushady_device_has_shared_fences") and bool(_lib.compushady_device_has_shared_fences(self))

    @property
    def has_draw_indirect_count(self):
        """Indirect draws take a ``count_buffer`` (``Capabilities::draw_indirect_count``)."""
        return bool(_lib.compushady_device_has_draw_indirect_count(self))

    @property
    def has_shading_rate(self):
        """Draws take a shading rate (``Capabilities::shading_rate``): D3D12 and Vulkan devices
        with variable rate shading."""
        return bool(_lib.compushady_device_has_shading_rate(self))

    @property
    def max_views(self):
        """The most views one draw renders to (multiview; 0: none)."""
        return _lib.compushady_device_max_views(self)

    @property
    def has_shading_rate_image(self):
        """Render passes take a shading rate image (``Capabilities::shading_rate_image``)."""
        return bool(_lib.compushady_device_has_shading_rate_image(self))

    @property
    def shading_rate_limits(self):
        """What variable rate shading can do (``ShadingRateLimits``: the supported ``rates``,
        whether shading rate images are supported and their tile size), None without it."""
        limits = _ShadingRateLimitsC()
        if _lib.compushady_device_shading_rate_limits(self, ctypes.byref(limits)) != 0:
            return None
        return ShadingRateLimits(tuple(r for r in range(7) if limits.rates & (1 << r)), bool(limits.image), limits.image_tile_size)

    def create_shading_rate_image(self, target_width, target_height):
        return Resource(_create(_lib.compushady_device_create_shading_rate_image, self, target_width, target_height), None)

    def upload_shading_rates(self, image, rates):
        data = bytes(bytearray(rates))
        _check(_lib.compushady_device_upload_shading_rates(self, _resource_arg(image), data, len(data)))

    @property
    def has_depth_clamp(self):
        """Pipelines can clamp depth instead of clipping at the near and far planes
        (``Capabilities::depth_clamp``)."""
        return bool(_lib.compushady_device_has_depth_clamp(self))

    @property
    def has_conservative_rasterization(self):
        """Pipelines can draw every pixel a triangle touches
        (``Capabilities::conservative_rasterization``)."""
        return bool(_lib.compushady_device_has_conservative_rasterization(self))

    @property
    def has_vertex_buffers(self):
        """Pipelines read vertex buffers (``Rasterizer(vertex_buffers=...)``,
        ``CommandList.set_vertex_buffer``)."""
        return bool(_lib.compushady_device_has_vertex_buffers(self))

    @property
    def has_depth_bounds(self):
        """The depth bounds test (``Capabilities::depth_bounds``): D3D12 and Vulkan devices
        with it."""
        return bool(_lib.compushady_device_has_depth_bounds(self))

    @property
    def has_occlusion_queries(self):
        """Occlusion queries (``Capabilities::occlusion_queries``): D3D12, Vulkan and Metal."""
        return bool(_lib.compushady_device_has_occlusion_queries(self))

    @property
    def has_pipeline_statistics(self):
        """Pipeline statistics queries (``Capabilities::pipeline_statistics``): D3D12, and
        Vulkan with ``pipelineStatisticsQuery``."""
        return bool(_lib.compushady_device_has_pipeline_statistics(self))

    @property
    def has_tessellation(self):
        """Tessellation pipelines (``Capabilities::tessellation``): D3D12, and Vulkan with
        ``tessellationShader``."""
        return bool(_lib.compushady_device_has_tessellation(self))

    @property
    def has_density_map(self):
        """Fragment density maps (``Capabilities::density_map``): Vulkan with
        ``VK_EXT_fragment_density_map``."""
        return bool(_lib.compushady_device_has_density_map(self))

    @property
    def density_map_limits(self):
        """What fragment density maps can do (``DensityMapLimits``), None without them."""
        limits = _DensityMapLimitsC()
        if _lib.compushady_device_density_map_limits(self, ctypes.byref(limits)) != 0:
            return None
        return DensityMapLimits((limits.min_texel_width, limits.min_texel_height), (limits.max_texel_width, limits.max_texel_height), bool(limits.plain_targets))

    @property
    def has_frame_pacing(self):
        """Swapchains with a ``frame_latency`` (``Capabilities::frame_pacing``): D3D12,
        Vulkan with ``VK_KHR_present_wait``, and Metal."""
        return bool(_lib.compushady_device_has_frame_pacing(self))

    def create_density_map(self, width, height, slices=1):
        return Resource(_create(_lib.compushady_device_create_density_map_array, self, width, height, slices), None)

    def adopt_density_map(self, image, width, height, owner=None, slices=1):
        # version 1, the VkImage alone, NATIVE_STATE_DENSITY_MAP
        native = _NativeResource(1, (ctypes.c_uint64 * 2)(image, 0), 0, 3)
        resource = Resource(_create(_lib.compushady_device_adopt_density_map_array, self, ctypes.byref(native), width, height, slices), None)
        resource._owner = owner
        return resource

    def upload_densities(self, map, densities):
        """``densities``: one (across, down) pair of floats per texel of ``map``."""
        flat = [float(v) for pair in densities for v in pair]
        if len(flat) % 2:
            raise ValueError("a density is an (across, down) pair")
        data = (ctypes.c_float * max(len(flat), 1))(*flat)
        _check(_lib.compushady_device_upload_densities(self, _resource_arg(map), data, len(flat) // 2))

    def create_queries(self, kind, count):
        """``count`` queries of ``kind`` (``QUERY_OCCLUSION`` or ``QUERY_PIPELINE_STATISTICS``);
        NotImplementedError where the device has none of that kind."""
        queries = Queries(_create(_lib.compushady_device_create_queries, self, kind, count))
        queries.kind, queries.count = kind, count
        return queries

    def compress_texture(self, source, format):
        return Resource(_create(_lib.compushady_device_compress_texture, self, _resource_arg(source), format), None)

    @property
    def has_heap_acceleration_structures(self):
        """TLASes go in descriptor heaps and bindless slots (``Capabilities::heap_acceleration_structures``)."""
        return bool(_lib.compushady_device_has_heap_acceleration_structures(self))

    @property
    def min_buffer_view_offset_alignment(self):
        """What every buffer view offset is a multiple of (``Limits::min_buffer_view_offset_alignment``)."""
        return _lib.compushady_device_min_buffer_view_offset_alignment(self)

    @property
    def is_lost(self):
        return bool(_lib.compushady_device_is_lost(self))

    def debug_lose(self, reason):
        """Mark the device lost, as a backend would (tests)."""
        _check(_lib.compushady_device_debug_lose(self, reason.encode("utf8")))

    @property
    def has_reusable_lists(self):
        """Whether ``create_command_list(reusable=True)`` works on this device."""
        return bool(_lib.compushady_device_has_reusable_lists(self))

    @property
    def has_async_compute(self):
        """``QueueKind.COMPUTE`` runs concurrently with the main queue (``Capabilities::async_compute``);
        otherwise it aliases the main queue: the same calls and results, with no overlap."""
        return bool(_lib.compushady_device_has_async_compute(self))

    @property
    def has_copy_queue(self):
        """``QueueKind.COPY`` runs concurrently with the main queue (``Capabilities::copy_queue``)."""
        return bool(_lib.compushady_device_has_copy_queue(self))

    @property
    def has_copy_timestamps(self):
        """Copy lists can write and resolve timestamps (``Capabilities::copy_timestamps``)."""
        return bool(_lib.compushady_device_has_copy_timestamps(self))

    def create_command_list(self, reusable=False, kind=None):
        """A new list for a queue of ``kind`` (a ``QueueKind``, default main); a ``reusable`` one
        can also be closed for reuse with ``finish``."""
        kind = QueueKind(QueueKind.MAIN if kind is None else kind)
        if reusable:
            return CommandList(_create(_lib.compushady_device_create_reusable_command_list_for, self, kind))
        return CommandList(_create(_lib.compushady_device_create_command_list_for, self, kind))

    def submit(self, command_list):
        """Submit a ``CommandList`` to the queue of its kind: returns a ``Fence``. The list cannot
        be used afterwards."""
        return Fence(_create(_lib.compushady_device_submit, self, _command_list_arg(command_list)))

    def submit_recorded(self, recorded):
        """Submit a ``RecordedList`` once more, to the queue of its kind: returns this
        submission's ``Fence``."""
        return Fence(_create(_lib.compushady_device_submit_recorded, self, _recorded_list_arg(recorded)))

    def queue(self, kind):
        """The device's ``Queue`` of ``kind`` (a ``QueueKind``)."""
        return Queue(_create(_lib.compushady_device_get_queue, self, QueueKind(kind)))

    def wait_idle(self):
        """Block until the work submitted so far on every queue is done."""
        _check(_lib.compushady_device_wait_idle(self))

    def create_tlas_instances(self, max_instances):
        """Room for ``max_instances`` TLAS instances (``CommandList.build_tlas_from``)."""
        return TlasInstances(_create(_lib.compushady_device_create_tlas_instances, self, max_instances))

    def create_blas_with(self, geometry, prefer=PREFER_FAST_TRACE, allow_update=False):
        """An unbuilt BLAS for ``geometry`` (``GeometryDesc`` list)."""
        descs = (_GeometryDesc * max(len(geometry), 1))(*[g._native() for g in geometry])
        desc = _BlasDesc(ctypes.cast(descs, ctypes.POINTER(_GeometryDesc)), len(geometry), prefer, 1 if allow_update else 0)
        return Blas(_create(_lib.compushady_device_create_blas_with, self, ctypes.byref(desc)))

    def create_tlas(self, max_instances, prefer=PREFER_FAST_TRACE, allow_update=False):
        desc = _TlasDesc(max_instances, prefer, 1 if allow_update else 0)
        return Tlas(_create(_lib.compushady_device_create_tlas_with, self, ctypes.byref(desc)))

    def create_raytracer(
        self,
        shader,
        raygen="main",
        miss=(),
        hit_groups=(),
        callable=(),
        max_payload_size=16,
        max_attribute_size=8,
        max_recursion=1,
        cbv=(),
        srv=(),
        uav=(),
        samplers=(),
        push_size=0,
        heap=None,
        dynamic_cbv=(),
    ):
        """``hit_groups``: (closest_hit, any_hit, intersection) tuples, None for unused."""
        code, length, keep = _readable(shader)
        binary_type = getattr(shader, "binary_type", None)
        if binary_type is None:
            binary_type = self.shader_binary_type

        def names(items):
            items = [i.encode("utf8") if i else None for i in items]
            return (_cstr * max(len(items), 1))(*items), len(items)

        hit_groups = [tuple(g) + (None,) * (3 - len(g)) for g in hit_groups]
        miss_array, miss_count = names(miss)
        closest, hit_count = names([g[0] for g in hit_groups])
        any_hit, _ = names([g[1] for g in hit_groups])
        intersection, _ = names([g[2] for g in hit_groups])
        callable_array, callable_count = names(callable)

        desc = _sized(_RayTracerDesc)
        desc.raygen = raygen.encode("utf8")
        desc.miss, desc.miss_count = miss_array, miss_count
        desc.hit_closest, desc.hit_any, desc.hit_intersection, desc.hit_count = closest, any_hit, intersection, hit_count
        desc.callable, desc.callable_count = callable_array, callable_count
        desc.max_payload_size, desc.max_attribute_size, desc.max_recursion = max_payload_size, max_attribute_size, max_recursion
        desc.cbv, desc.cbv_count = _pointers(_resource_arg, cbv)
        desc.srv, desc.srv_count = _pointers(_resource_arg, srv)
        desc.uav, desc.uav_count = _pointers(_resource_arg, uav)
        desc.samplers, desc.samplers_count = _pointers(_sampler_arg, samplers)
        desc.push_size = push_size
        desc.heap = _pointer(_descriptor_heap_arg, heap)
        desc.dynamic_cbv, desc.dynamic_cbv_count = _u32_array(dynamic_cbv)
        handle = _create(_lib.compushady_device_create_raytracer2, self, code, length, binary_type, ctypes.byref(desc))
        raytracer = RayTracer(handle)
        raytracer._heap = heap
        raytracer._keep = [list(cbv), list(srv), list(uav), list(samplers)]
        return raytracer

    @staticmethod
    def _window(window_handle):
        """(kind, display, window) of a window handle, as the C API takes them."""
        if isinstance(window_handle, tuple) and len(window_handle) == 3:
            kind, display, window = window_handle
            kind = _WINDOW_KINDS[kind]
        elif isinstance(window_handle, tuple):
            kind, (display, window) = _WINDOW_KINDS["xlib"], window_handle
        elif platform.system() == "Windows":
            kind, display, window = _WINDOW_KINDS["win32"], 0, window_handle
        elif platform.system() == "Darwin":
            # a CAMetalLayer (``backends.metal.create_metal_layer``) or an NSView
            kind, display, window = _WINDOW_KINDS["appkit"], 0, window_handle
        else:
            raise ValueError("unsupported window handle {0!r}".format(window_handle))
        if display is None:
            display = 0
        if display < 0:  # size_t argument: -1 travels as its two's complement
            display &= (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1
        return kind, display, window or 0

    def create_swapchain(self, window_handle, format, num_buffers=3, width=0, height=0, color_space=None, present_mode=None, frame_latency=None):
        """``window_handle`` as the legacy module took it: an HWND (int) on Windows, a
        ``(display, window)`` X11 tuple on Linux, or an explicit ``(kind, display, window)``
        tuple with kind in "win32", "xlib", "xcb", "wayland", "android", "drm" (for "drm":
        ``display`` is a DRM card fd or -1 for the first connected display, ``window`` the
        plane, 0 for the primary one). ``color_space``: None, "srgb", "scrgb" or "hdr10".
        ``present_mode``: None, "vsync", "immediate" or "mailbox". ``frame_latency``: None, or
        1 to 16 for ``Swapchain.wait_frame``."""
        kind, display, window = self._window(window_handle)
        handle = _create(
            _lib.compushady_device_create_swapchain4, self, kind, display, window, format, num_buffers, width, height, _color_space(color_space),
            _present_mode(present_mode), _frame_latency(frame_latency)
        )
        return Swapchain(handle)

    def surface_formats(self, window_handle):
        """The (format, color_space) pairs a swapchain on this window can be created with now;
        color_space is "srgb", "scrgb" or "hdr10"."""
        kind, display, window = self._window(window_handle)
        count = _usize()
        _check(_lib.compushady_device_surface_formats(self, kind, display, window, None, 0, ctypes.byref(count)))
        pairs = (_u32 * (2 * count.value))()
        _check(_lib.compushady_device_surface_formats(self, kind, display, window, pairs, count.value, ctypes.byref(count)))
        return [(pairs[2 * i], _COLOR_SPACE_NAMES[pairs[2 * i + 1]]) for i in range(min(count.value, len(pairs) // 2))]

    def surface_present_modes(self, window_handle):
        """The present modes a swapchain on this window can be created with: "vsync" always,
        "immediate" and "mailbox" where the window system has them."""
        kind, display, window = self._window(window_handle)
        count = _usize()
        _check(_lib.compushady_device_surface_present_modes(self, kind, display, window, None, 0, ctypes.byref(count)))
        modes = (_u32 * count.value)()
        _check(_lib.compushady_device_surface_present_modes(self, kind, display, window, modes, count.value, ctypes.byref(count)))
        return [_PRESENT_MODE_NAMES[modes[i]] for i in range(min(count.value, len(modes)))]


class Heap(_Labelled):
    _label_kind = "heap"
    _free = _lib.compushady_heap_free

    @property
    def size(self):
        size = _u64()
        _check(_lib.compushady_heap_info(self, None, ctypes.byref(size)))
        return size.value

    @property
    def heap_type(self):
        heap_type = _u32()
        _check(_lib.compushady_heap_info(self, ctypes.byref(heap_type), None))
        return heap_type.value


class Sampler(_Labelled):
    _label_kind = "sampler"
    _free = _lib.compushady_sampler_free


class Resource(_Labelled):
    _label_kind = "resource"
    _free = _lib.compushady_resource_free

    def __init__(self, handle, heap=None):
        _Handle.__init__(self, handle)
        self._heap = heap
        self._info = _ResourceInfo()
        _check(_lib.compushady_resource_info(self, ctypes.byref(self._info)))
        for field, _ in _ResourceInfo._fields_:
            setattr(self, field, getattr(self._info, field))

    @property
    def label(self):
        """What ``set_label`` stored, or None."""
        pointer = _lib.compushady_resource_label(self)
        return _take_string(pointer) if pointer else None

    @property
    def samples(self):
        samples = _u32()
        _check(_lib.compushady_resource_samples(self, ctypes.byref(samples)))
        return samples.value

    def same(self, other):
        """The same resource object as the handle ``other`` (not merely the same memory)."""
        v = _u32()
        _check(_lib.compushady_resource_same(self, other, ctypes.byref(v)))
        return bool(v.value)

    def resolve_to(self, destination):
        _check(_lib.compushady_resource_resolve_to(self, _resource_arg(destination)))

    def resolve_to_submit(self, destination):
        return Fence(_create(_lib.compushady_resource_resolve_to_submit, self, _resource_arg(destination)))

    def generate_mips(self, submit=False):
        fence = _vp()
        _check(_lib.compushady_resource_generate_mips(self, ctypes.byref(fence) if submit else None))
        return Fence(fence.value) if submit else None

    def export_native(self):
        """This resource as the 40 bytes of a NativeResource, for the adopt methods of another copy
        of compushady sharing its device."""
        native = _NativeResource()
        _check(_lib.compushady_resource_export_native(self, ctypes.byref(native)))
        return ctypes.string_at(ctypes.addressof(native), ctypes.sizeof(native))

    def export_shared(self):
        """The memory of a resource created ``shared``, as a ``SharedMemory`` with a new handle."""
        native = _SharedMemory()
        _check(_lib.compushady_resource_export_shared(self, ctypes.byref(native)))
        return SharedMemory(native)

    def upload(self, data, offset=0):
        ptr, length, keep = _readable(data)
        upload = _lib.compushady_resource_upload if length <= _UPLOAD_HOLD_GIL else _upload_releasing
        _check(upload(self, ptr, length, offset))

    def upload2d(self, data, pitch, width, height, bytes_per_pixel):
        ptr, length, keep = _readable(data)
        upload2d = _lib.compushady_resource_upload2d if length <= _UPLOAD_HOLD_GIL else _upload2d_releasing
        _check(upload2d(self, ptr, length, pitch, width, height, bytes_per_pixel))

    def upload_chunked(self, data, stride, filler):
        ptr, length, keep = _readable(data)
        fptr, flength, fkeep = _readable(filler)
        _check(_lib.compushady_resource_upload_chunked(self, ptr, length, stride, fptr, flength))

    def readback(self, size=0, offset=0):
        wanted = size if size else max(self.size - offset, 0)
        written = _usize()
        out = _filled_bytes(wanted, lambda address: _check(_lib.compushady_resource_readback(self, size, offset, address, wanted, ctypes.byref(written))))
        return out if written.value == wanted else out[: written.value]

    def map(self, readonly):
        ptr, size = _vp(), _u64()
        _check(_lib.compushady_resource_map(self, ctypes.byref(ptr), ctypes.byref(size)))
        array = (ctypes.c_ubyte * size.value).from_address(ptr.value)
        array._compushady_owner = self  # the memory lives as long as the native resource
        view = memoryview(array).cast("B")
        if readonly and hasattr(view, "toreadonly"):
            view = view.toreadonly()
        return view

    def readback_to_buffer(self, buffer, offset=0):
        ptr, length, keep = _writable(buffer)
        _check(_lib.compushady_resource_readback_into(self, ptr, length, offset))

    def readback2d(self, pitch, width, height, bytes_per_pixel):
        wanted = width * height * bytes_per_pixel
        return _filled_bytes(wanted, lambda address: _check(_lib.compushady_resource_readback2d(self, pitch, width, height, bytes_per_pixel, address, wanted)))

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
        src_plane=0,
        dst_plane=0,
    ):
        region = _CopyRegion(
            size, src_offset, dst_offset, width, height, depth, src_x, src_y, src_z, dst_x, dst_y, dst_z, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane
        )
        _check(_lib.compushady_resource_copy_to(self, _resource_arg(destination), ctypes.byref(region)))

    def copy_to_submit(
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
        src_plane=0,
        dst_plane=0,
    ):
        region = _CopyRegion(
            size, src_offset, dst_offset, width, height, depth, src_x, src_y, src_z, dst_x, dst_y, dst_z, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane
        )
        return Fence(_create(_lib.compushady_resource_copy_to_submit, self, _resource_arg(destination), ctypes.byref(region)))

    def bind_tile(self, x, y, z, heap=None, heap_offset=0, slice=0):
        _check(_lib.compushady_resource_bind_tile(self, x, y, z, _heap_arg(heap), heap_offset, slice))

    def bind_tiles(self, tiles, submit=False):
        """``tiles``: (x, y, z, heap or None, heap_offset, slice) tuples."""
        count = len(tiles)
        arrays = [(_u32 * max(count, 1))(*[t[i] for t in tiles]) for i in (0, 1, 2, 5)]
        heaps = (_vp * max(count, 1))(*[_pointer(_heap_arg, t[3]) for t in tiles])
        offsets = (_u64 * max(count, 1))(*[t[4] for t in tiles])
        fence = _vp()
        _check(
            _lib.compushady_resource_bind_tiles(
                self, count, arrays[0], arrays[1], arrays[2], arrays[3], heaps, offsets, ctypes.byref(fence) if submit else None
            )
        )
        if submit:
            return Fence(fence.value)

    def mip_layout(self, mip):
        row_pitch, size = _u32(), _u64()
        _check(_lib.compushady_resource_mip_layout(self, mip, ctypes.byref(row_pitch), ctypes.byref(size)))
        return row_pitch.value, size.value

    def mip_view(self, mip):
        view = Resource(_create(_lib.compushady_resource_mip_view, self, mip))
        view._parent = self
        return view

    def view(self, mip_start=0, mip_count=0, slice_start=0, slice_count=0, format=0, plane=0, array=0):
        desc = _ViewDesc(mip_start, mip_count, slice_start, slice_count, format, plane, array)
        view = Resource(_create(_lib.compushady_texture_view, self, ctypes.byref(desc)))
        view._parent = self
        return view

    def buffer_view(self, offset=0, size=0, stride=0, format=0):
        desc = _sized(_BufferViewDesc)
        desc.offset, desc.size, desc.stride, desc.format = offset, size, stride, format
        view = Resource(_create(_lib.compushady_buffer_view, self, ctypes.byref(desc)))
        view._parent = self
        return view

    def plane_layout(self, mip, plane):
        layout = _SubresourceLayout()
        _check(_lib.compushady_texture_plane_layout(self, mip, plane, ctypes.byref(layout)))
        return {name: getattr(layout, name) for name, _ in _SubresourceLayout._fields_}


class Compute(_Labelled):
    _label_kind = "compute"
    _free = _lib.compushady_compute_free

    def dispatch(self, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_compute_dispatch(self, x, y, z, ptr, length))

    def dispatch_indirect(self, indirect_buffer, offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_compute_dispatch_indirect(self, _resource_arg(indirect_buffer), offset, ptr, length))

    def dispatch_submit(self, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        return Fence(_create(_lib.compushady_compute_dispatch_submit, self, x, y, z, ptr, length))

    def dispatch_indirect_submit(self, indirect_buffer, offset=0, push=None):
        ptr, length, keep = _readable(push)
        return Fence(_create(_lib.compushady_compute_dispatch_indirect_submit, self, _resource_arg(indirect_buffer), offset, ptr, length))

    def _bind(self, cls, index, resource):
        _check(_lib.compushady_compute_bind(self, cls, index, _resource_arg(resource)))
        self._keep.append([resource])

    def bind_cbv(self, index, resource):
        self._bind(0, index, resource)

    def bind_srv(self, index, resource):
        self._bind(1, index, resource)

    def bind_uav(self, index, resource):
        self._bind(2, index, resource)


class _MeshShaderLimitsC(ctypes.Structure):
    _fields_ = [
        ("max_threads_per_group", _u32),
        ("max_output_vertices", _u32),
        ("max_output_primitives", _u32),
        ("max_payload_size", _u32),
        ("max_groups_per_dimension", _u32 * 3),
        ("max_groups_total", _u32),
        ("indirect_count", _u32),
    ]


class _ShadingRateLimitsC(ctypes.Structure):
    _fields_ = [("rates", _u32), ("image", _u32), ("image_tile_size", _u32)]


ShadingRateLimits = collections.namedtuple("ShadingRateLimits", ["rates", "image", "image_tile_size"])


def shading_rate_image_value(rate):
    """The byte that stands for shading rate ``rate`` (0..6) in a shading rate image."""
    value = _lib.compushady_shading_rate_image_value(rate)
    if value == 0xFF:
        raise ValueError("invalid shading rate {0!r}".format(rate))
    return value


MeshShaderLimits = collections.namedtuple(
    "MeshShaderLimits",
    [
        "max_threads_per_group",
        "max_output_vertices",
        "max_output_primitives",
        "max_payload_size",
        "max_groups_per_dimension",
        "max_groups_total",
        "indirect_count",
    ],
)


class DescriptorHeap(_Labelled):
    _label_kind = "descriptor_heap"
    _free = _lib.compushady_descriptor_heap_free

    def add(self, cls, resource):
        index = _u32()
        _check(_lib.compushady_descriptor_heap_add(self, cls, _resource_arg(resource), ctypes.byref(index)))
        return index.value

    def add_sampler(self, sampler):
        index = _u32()
        _check(_lib.compushady_descriptor_heap_add_sampler(self, _sampler_arg(sampler), ctypes.byref(index)))
        return index.value

    def set(self, index, cls, resource):
        _check(_lib.compushady_descriptor_heap_set(self, index, cls, _resource_arg(resource)))

    def set_sampler(self, index, sampler):
        _check(_lib.compushady_descriptor_heap_set_sampler(self, index, _sampler_arg(sampler)))

    def remove(self, index, sampler=False):
        _check(_lib.compushady_descriptor_heap_remove(self, index, 1 if sampler else 0))

    def info(self):
        values = [_u32() for _ in range(4)]
        _check(_lib.compushady_descriptor_heap_info(self, *[ctypes.byref(v) for v in values]))
        return tuple(v.value for v in values)


class Rasterizer(_Labelled):
    _label_kind = "rasterizer"
    _free = _lib.compushady_rasterizer_free

    def dispatch_mesh(self, x=1, y=1, z=1, push=None, submit=False):
        ptr, length, keep = _readable(push)
        fence = _vp()
        _check(_lib.compushady_rasterizer_dispatch_mesh(self, x, y, z, ptr, length, ctypes.byref(fence) if submit else None))
        return Fence(fence.value) if submit else None

    def dispatch_mesh_indirect(self, args, offset=0, draw_count=1, stride=12, count=None, count_offset=0, push=None, submit=False):
        ptr, length, keep = _readable(push)
        fence = _vp()
        _check(
            _lib.compushady_rasterizer_dispatch_mesh_indirect(
                self, _resource_arg(args), offset, draw_count, stride, _resource_arg(count), count_offset, ptr, length, ctypes.byref(fence) if submit else None
            )
        )
        return Fence(fence.value) if submit else None

    def draw(self, vertex_count, instance_count=1, first_vertex=0, first_instance=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_rasterizer_draw(self, vertex_count, instance_count, first_vertex, first_instance, ptr, length))

    def draw_submit(self, vertex_count, instance_count=1, first_vertex=0, first_instance=0, push=None):
        ptr, length, keep = _readable(push)
        return Fence(
            _create(_lib.compushady_rasterizer_draw_submit, self, vertex_count, instance_count, first_vertex, first_instance, ptr, length)
        )

    def draw_shaded(self, rate, image, vertex_count, instance_count=1, first_vertex=0, first_instance=0, push=None, submit=False):
        ptr, length, keep = _readable(push)
        fence = _vp()
        _check(
            _lib.compushady_rasterizer_draw_shaded(
                self, rate, _resource_arg(image), vertex_count, instance_count, first_vertex, first_instance, ptr, length, ctypes.byref(fence) if submit else None
            )
        )
        return Fence(fence.value) if submit else None

    def draw_indirect(self, args, offset=0, draw_count=1, stride=16, count=None, count_offset=0, push=None, submit=False):
        ptr, length, keep = _readable(push)
        fence = _vp()
        _check(
            _lib.compushady_rasterizer_draw_indirect(
                self, _resource_arg(args), offset, draw_count, stride, _resource_arg(count), count_offset, ptr, length, ctypes.byref(fence) if submit else None
            )
        )
        return Fence(fence.value) if submit else None

    def draw_indexed(self, index_buffer, indices, instances=1, first_index=0, base_vertex=0, first_instance=0, push=None, offset=0, format=1):
        ptr, length, keep = _readable(push)
        _check(
            _lib.compushady_rasterizer_draw_indexed(
                self, _resource_arg(index_buffer), offset, format, indices, instances, first_index, base_vertex, first_instance, ptr, length
            )
        )

    def draw_indexed_indirect(
        self, index_buffer, args, offset=0, draw_count=1, stride=20, count=None, count_offset=0, push=None, index_offset=0, format=1, submit=False
    ):
        ptr, length, keep = _readable(push)
        fence = _vp()
        _check(
            _lib.compushady_rasterizer_draw_indexed_indirect(
                self,
                _resource_arg(index_buffer),
                index_offset,
                format,
                _resource_arg(args),
                offset,
                draw_count,
                stride,
                _resource_arg(count),
                count_offset,
                ptr,
                length,
                ctypes.byref(fence) if submit else None,
            )
        )
        return Fence(fence.value) if submit else None

    def clear(self, color=(0.0, 0.0, 0.0, 0.0)):
        _check(_lib.compushady_rasterizer_clear(self, (ctypes.c_float * 4)(*color)))

    def clear_submit(self, color=(0.0, 0.0, 0.0, 0.0)):
        return Fence(_create(_lib.compushady_rasterizer_clear_submit, self, (ctypes.c_float * 4)(*color)))

    def _bind(self, cls, index, resource):
        _check(_lib.compushady_rasterizer_bind(self, cls, index, _resource_arg(resource)))
        self._keep.append([resource])

    def bind_cbv(self, index, resource):
        self._bind(0, index, resource)

    def bind_srv(self, index, resource):
        self._bind(1, index, resource)

    def bind_uav(self, index, resource):
        self._bind(2, index, resource)


class Clusters(_Handle):
    """Cluster slots (``Device.create_clusters``), built by ``CommandList.build_clusters``."""

    _free = _lib.compushady_clusters_free

    def address(self, slot):
        """The GPU address of a slot: ``address(0) + slot * slot_size``."""
        return _lib.compushady_clusters_address(self, slot)

    @property
    def slot_size(self):
        return _lib.compushady_clusters_slot_size(self)

    @property
    def size(self):
        """Bytes of GPU memory of the set."""
        return _lib.compushady_clusters_size(self)


class Micromap(_Handle):
    """An opacity micromap (``Device.create_micromap``), built by ``CommandList.build_micromap``."""

    _free = _lib.compushady_micromap_free

    @property
    def size(self):
        """Bytes of GPU memory the built micromap takes."""
        return _lib.compushady_micromap_size(self)


class Blas(_Labelled):
    _free = _lib.compushady_blas_free
    _label_kind = "blas"

    @property
    def size(self):
        """Bytes of GPU memory the BLAS takes."""
        return _lib.compushady_blas_size(self)

    def export_native(self):
        """This BLAS as the 40 bytes of a NativeResource, for ``Device.adopt_blas`` in another
        copy of compushady sharing its device."""
        native = _NativeResource()
        _check(_lib.compushady_blas_export_native(self, ctypes.byref(native)))
        return ctypes.string_at(ctypes.addressof(native), ctypes.sizeof(native))


def _instance_arrays(instances):
    """The C arrays of TLAS instances: (blases, transforms, ids, masks, hit_groups, flags, count)
    from (blas, transform (12 floats, row-major 3x4), id, mask, hit_group[, flags]) tuples."""
    count = len(instances)
    blases = (_vp * max(count, 1))(*[_blas_arg(i[0])._as_parameter_ for i in instances])
    transforms = (ctypes.c_float * max(count * 12, 1))(*[v for i in instances for v in i[1]])
    ids = (_u32 * max(count, 1))(*[i[2] for i in instances])
    masks = (ctypes.c_uint8 * max(count, 1))(*[i[3] for i in instances])
    hit_groups = (_u32 * max(count, 1))(*[i[4] for i in instances])
    flags = (_u32 * max(count, 1))(*[i[5] if len(i) > 5 else 0 for i in instances])
    return ctypes.cast(blases, ctypes.POINTER(_vp)), transforms, ids, masks, hit_groups, flags, count


class TlasInstances(_Handle):
    """TLAS instances that ``CommandList.build_tlas_from`` reads when the list is submitted."""

    _free = _lib.compushady_tlas_instances_free

    @property
    def max_instances(self):
        return _lib.compushady_tlas_instances_max(self)

    def write(self, instances):
        """Replace the instances: (blas, transform, id, mask, hit_group[, flags]) tuples."""
        _check(_lib.compushady_tlas_instances_write(self, *_instance_arrays(instances)))

    def write_range(self, first, instances):
        """Replace instances ``first..first + len(instances)`` and keep the others."""
        _check(_lib.compushady_tlas_instances_write_range(self, first, *_instance_arrays(instances)))


class RecordedList(_Labelled):
    """A list closed for reuse (``CommandList.finish``), submitted with ``Device.submit_recorded``."""

    _free = _lib.compushady_recorded_list_free
    _label_kind = "recorded_list"

    @property
    def label(self):
        return _take_string(_lib.compushady_recorded_list_label(self))


class QueueKind(enum.IntEnum):
    """The kind of a queue and of the command lists submitted to it: ``MAIN`` records
    everything; ``COMPUTE`` dispatches, ray tracing, acceleration-structure builds, copies,
    timestamps and barriers; ``COPY`` copies, barriers and, with ``has_copy_timestamps``,
    timestamps. What a kind cannot record raises ValueError, and the list stays usable."""

    MAIN = 0
    COMPUTE = 1
    COPY = 2


def _native_handle(obj):
    """The native object of a ``compushady.CommandList`` or ``RecordedList`` (or ``obj``)."""
    return getattr(obj, "handle", obj)


class Queue(_Labelled):
    """One of the device's queues (``Device.queue``). ``Device.submit`` already submits a list
    to the queue of its kind; a ``Queue`` is the explicit form, and orders work compushady
    cannot see with ``wait``. Where a queue cannot run concurrently with the main one it
    aliases it (``Device.has_async_compute``, ``has_copy_queue``)."""

    _free = _lib.compushady_queue_free
    _label_kind = "queue"

    @property
    def kind(self):
        return QueueKind(_lib.compushady_queue_kind(self))

    @property
    def label(self):
        """What ``set_label`` stored, or None. A queue that aliases the main one shares its
        label."""
        pointer = _lib.compushady_queue_label(self)
        return _take_string(pointer) if pointer else None

    def submit(self, command_list):
        """Submit a ``CommandList`` created for this queue's kind (ValueError otherwise; the
        list cannot be used afterwards either way): returns a ``Fence``."""
        return Fence(_create(_lib.compushady_queue_submit, self, _command_list_arg(_native_handle(command_list))))

    async def submit_async(self, command_list):
        """``submit`` as an asyncio coroutine."""
        await self.submit(command_list)

    def submit_recorded(self, recorded):
        """Submit a ``RecordedList`` recorded for this queue's kind (ValueError otherwise, and it
        stays usable): returns this submission's ``Fence``."""
        return Fence(_create(_lib.compushady_queue_submit_recorded, self, _recorded_list_arg(_native_handle(recorded))))

    def wait(self, fence):
        """Make later work on this queue wait on the GPU for ``fence``; the CPU does not wait.
        A fence of another queue of the device: later list submissions wait; never needed for
        what command lists use, it orders work compushady cannot see, such as data written
        through a mapped buffer. A fence of another device (Vulkan on both sides, else
        NotImplementedError): later lists and blocking calls wait; always needed on a
        ``create_cross_device_buffer`` before this device reads what the other wrote, or writes
        what the other still reads or writes."""
        _check(_lib.compushady_queue_wait(self, _fence_arg(fence)))

    def wait_shared(self, timeline, value):
        """Make the work submitted to this queue from now on wait on the GPU until the
        ``SharedTimeline`` reaches ``value`` (what another device or API signals)."""
        _check(_lib.compushady_queue_wait_shared(self, _timeline_arg(timeline), value))

    def signal_shared(self, timeline, value):
        """Set the ``SharedTimeline`` to ``value`` on the GPU once the work submitted to this
        queue so far is done."""
        _check(_lib.compushady_queue_signal_shared(self, _timeline_arg(timeline), value))

    @property
    def timestamp_period_ns(self):
        """Nanoseconds per tick of timestamps written on this queue; 0.0 where its lists cannot
        write timestamps."""
        return _lib.compushady_queue_timestamp_period_ns(self)


class Tlas(_Handle):
    _free = _lib.compushady_tlas_free

    def resource(self):
        """The TLAS as a ``Resource``, to bind as an SRV."""
        resource = Resource(_create(_lib.compushady_tlas_resource, self))
        resource._tlas = self
        return resource

    def export_native(self):
        """This TLAS as the 40 bytes of a NativeResource, for ``Device.adopt_tlas`` in another
        copy of compushady sharing its device."""
        native = _NativeResource()
        _check(_lib.compushady_tlas_export_native(self, ctypes.byref(native)))
        return ctypes.string_at(ctypes.addressof(native), ctypes.sizeof(native))

    def build(self, instances):
        """``instances``: (blas, transform (12 floats, row-major 3x4), id, mask, hit_group) tuples."""
        count = len(instances)
        blases = (_vp * max(count, 1))(*[_blas_arg(i[0])._as_parameter_ for i in instances])
        transforms = (ctypes.c_float * max(count * 12, 1))(*[v for i in instances for v in i[1]])
        ids = (_u32 * max(count, 1))(*[i[2] for i in instances])
        masks = (ctypes.c_uint8 * max(count, 1))(*[i[3] for i in instances])
        hit_groups = (_u32 * max(count, 1))(*[i[4] for i in instances])
        _check(_lib.compushady_tlas_build(self, ctypes.cast(blases, ctypes.POINTER(_vp)), transforms, ids, masks, hit_groups, count))
        self._blases = [i[0] for i in instances]


class RayTracer(_Labelled):
    _label_kind = "raytracer"
    _free = _lib.compushady_raytracer_free

    def dispatch_rays(self, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_raytracer_dispatch_rays(self, x, y, z, ptr, length))

    def dispatch_rays_submit(self, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        return Fence(_create(_lib.compushady_raytracer_dispatch_rays_submit, self, x, y, z, ptr, length))

    def dispatch_rays_indirect(self, indirect_buffer, offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_raytracer_dispatch_rays_indirect(self, _resource_arg(indirect_buffer), offset, ptr, length))

    def dispatch_rays_indirect_submit(self, indirect_buffer, offset=0, push=None):
        ptr, length, keep = _readable(push)
        return Fence(_create(_lib.compushady_raytracer_dispatch_rays_indirect_submit, self, _resource_arg(indirect_buffer), offset, ptr, length))

    def _bind(self, cls, index, resource):
        _check(_lib.compushady_raytracer_bind(self, cls, index, _resource_arg(resource)))
        self._keep.append([resource])

    def bind_cbv(self, index, resource):
        self._bind(0, index, resource)

    def bind_srv(self, index, resource):
        self._bind(1, index, resource)

    def bind_uav(self, index, resource):
        self._bind(2, index, resource)


class Swapchain(_Handle):
    _free = _lib.compushady_swapchain_free

    def _size(self):
        width, height = _u32(), _u32()
        _check(_lib.compushady_swapchain_size(self, ctypes.byref(width), ctypes.byref(height)))
        return width.value, height.value

    @property
    def width(self):
        return self._size()[0]

    @property
    def height(self):
        return self._size()[1]

    def present(self, resource, x=0, y=0):
        _check(_lib.compushady_swapchain_present(self, _resource_arg(resource), x, y))

    def acquire(self):
        return Resource(_create(_lib.compushady_swapchain_acquire, self))

    def present_acquired(self):
        _check(_lib.compushady_swapchain_present_acquired(self))

    @property
    def out_of_date(self):
        v = _u32()
        _check(_lib.compushady_swapchain_out_of_date(self, ctypes.byref(v)))
        return bool(v.value)

    def _format(self):
        format, color_space = _u32(), _u32()
        _check(_lib.compushady_swapchain_format(self, ctypes.byref(format), ctypes.byref(color_space)))
        return format.value, _COLOR_SPACE_NAMES[color_space.value]

    @property
    def format(self):
        return self._format()[0]

    @property
    def color_space(self):
        return self._format()[1]

    @property
    def present_mode(self):
        mode = _u32()
        _check(_lib.compushady_swapchain_present_mode(self, ctypes.byref(mode)))
        return _PRESENT_MODE_NAMES[mode.value]

    def wait_frame(self, timeout):
        return _wait_frame(timeout, lambda ns, ready: _check(_lib.compushady_swapchain_wait_frame(self, ns, ready)))

    def display_info(self):
        info = _DisplayInfo()
        _check(_lib.compushady_swapchain_display_info(self, ctypes.byref(info)))
        return DisplayInfo(info)

    def set_hdr_metadata(self, red, green, blue, white, max_mastering_luminance, min_mastering_luminance, max_content_light_level, max_frame_average_light_level):
        metadata = _HdrMetadata(
            (ctypes.c_float * 2)(*red),
            (ctypes.c_float * 2)(*green),
            (ctypes.c_float * 2)(*blue),
            (ctypes.c_float * 2)(*white),
            max_mastering_luminance,
            min_mastering_luminance,
            max_content_light_level,
            max_frame_average_light_level,
        )
        _check(_lib.compushady_swapchain_set_hdr_metadata(self, ctypes.byref(metadata)))


class CommandList(_Handle):
    """Operations recorded to be submitted at once with ``Device.submit``."""

    _free = _lib.compushady_command_list_free

    def set_label(self, label):
        _check(_lib.compushady_command_list_set_label(self, _label_arg(label)))

    def push_group(self, name):
        _check(_lib.compushady_command_list_push_group(self, name.encode("utf8")))

    def pop_group(self):
        _check(_lib.compushady_command_list_pop_group(self))

    def marker(self, name):
        _check(_lib.compushady_command_list_marker(self, name.encode("utf8")))

    def write_timestamp(self, queries, index):
        _check(_lib.compushady_command_list_write_timestamp(self, _timestamps_arg(queries), index))

    def resolve_timestamps(self, queries, start, stop, buffer, offset=0):
        _check(_lib.compushady_command_list_resolve_timestamps(self, _timestamps_arg(queries), start, stop, _resource_arg(buffer), offset))

    def dispatch(self, compute, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_dispatch(self, _compute_arg(compute), x, y, z, ptr, length))

    def dispatch_indirect(self, compute, args, offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_dispatch_indirect(self, _compute_arg(compute), _resource_arg(args), offset, ptr, length))

    def dispatch_rays(self, raytracer, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_dispatch_rays(self, _raytracer_arg(raytracer), x, y, z, ptr, length))

    def dispatch_rays_indirect(self, raytracer, args, offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_dispatch_rays_indirect(self, _raytracer_arg(raytracer), _resource_arg(args), offset, ptr, length))

    def draw(self, rasterizer, vertices, instances=1, first_vertex=0, first_instance=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_draw(self, _rasterizer_arg(rasterizer), vertices, instances, first_vertex, first_instance, ptr, length))

    def draw_indirect(self, rasterizer, args, offset=0, draw_count=1, stride=16, count=None, count_offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_draw_indirect(self, _rasterizer_arg(rasterizer), _resource_arg(args), offset, draw_count, stride, _resource_arg(count), count_offset, ptr, length))

    def dispatch_mesh(self, rasterizer, x, y, z, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_dispatch_mesh(self, _rasterizer_arg(rasterizer), x, y, z, ptr, length))

    def dispatch_mesh_indirect(self, rasterizer, args, offset=0, draw_count=1, stride=12, count=None, count_offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(
            _lib.compushady_command_list_dispatch_mesh_indirect(self, _rasterizer_arg(rasterizer), _resource_arg(args), offset, draw_count, stride, _resource_arg(count), count_offset, ptr, length)
        )

    def clear(self, rasterizer, color=(0.0, 0.0, 0.0, 0.0)):
        _check(_lib.compushady_command_list_clear(self, _rasterizer_arg(rasterizer), (ctypes.c_float * 4)(*color)))

    def resolve(self, source, destination):
        _check(_lib.compushady_command_list_resolve(self, _resource_arg(source), _resource_arg(destination)))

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
        src_plane=0,
        dst_plane=0,
    ):
        region = _CopyRegion(
            size, src_offset, dst_offset, width, height, depth, src_x, src_y, src_z, dst_x, dst_y, dst_z, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane
        )
        _check(_lib.compushady_command_list_copy(self, _resource_arg(source), _resource_arg(destination), ctypes.byref(region)))

    def build_blas(self, blas, geometry, mode=BUILD):
        """``geometry``: (kind, buffer, offset, stride, count, indices or None, index_offset, index_count) tuples."""
        items = (_BlasGeometry * max(len(geometry), 1))(
            *[_BlasGeometry(k, _pointer(_resource_arg, b), o, s, c, _pointer(_resource_arg, i), io, ic) for (k, b, o, s, c, i, io, ic) in geometry]
        )
        _check(_lib.compushady_command_list_build_blas(self, _blas_arg(blas), ctypes.cast(items, ctypes.POINTER(_BlasGeometry)), len(geometry), mode))

    def build_clusters(self, clusters, first, items, vertices, vertex_offset, vertex_stride, indices, index_offset, index_size):
        """Build ``items`` ((id, first_vertex, vertex_count, first_index, triangle_count,
        geometry, flags) tuples) into slots ``first..``."""
        native = (_Cluster * max(len(items), 1))(*[_Cluster(*i) for i in items])
        source = _ClusterInput(_pointer(_resource_arg, vertices), vertex_offset, _pointer(_resource_arg, indices), index_offset, vertex_stride, index_size)
        _check(_lib.compushady_command_list_build_clusters(self, _clusters_arg(clusters), first, ctypes.byref(source), native, len(items)))

    def build_cluster_blas(self, blas, slots):
        """Build a BLAS of clusters from slots of its set."""
        _check(_lib.compushady_command_list_build_cluster_blas(self, _blas_arg(blas), (_u32 * max(len(slots), 1))(*slots), len(slots)))

    def build_cluster_blas_from(self, blas, buffer, offset, count):
        """Build a BLAS of clusters from 64-bit cluster addresses in ``buffer``."""
        _check(_lib.compushady_command_list_build_cluster_blas_from(self, _blas_arg(blas), _resource_arg(buffer), offset, count))

    def build_micromap(self, micromap, data, data_offset, triangles, triangles_offset):
        """Build ``micromap`` from packed opacity bits in ``data`` and 8-byte triangle records
        (uint32 data byte offset, uint16 subdivision level, uint16 format) in ``triangles``;
        both offsets multiples of 256."""
        _check(_lib.compushady_command_list_build_micromap(self, _micromap_arg(micromap), _resource_arg(data), data_offset, _resource_arg(triangles), triangles_offset))

    def build_tlas(self, tlas, instances, mode=BUILD):
        """``instances``: (blas, transform (12 floats, row-major 3x4), id, mask, hit_group[, flags]) tuples."""
        _check(_lib.compushady_command_list_build_tlas(self, _tlas_arg(tlas), *(_instance_arrays(instances) + (mode,))))

    def build_tlas_from(self, tlas, instances, mode=BUILD):
        """Build (or update) ``tlas`` from what the ``TlasInstances`` hold when the list is submitted."""
        _check(_lib.compushady_command_list_build_tlas_from(self, _tlas_arg(tlas), _tlas_instances_arg(instances), mode))

    def write_tlas_transforms(self, instances, src, offset, first, count):
        """Copy ``count`` row-major 3x4 transforms (48 bytes each) from ``src`` at ``offset`` into
        instances ``first..first + count`` when the GPU runs the list."""
        _check(_lib.compushady_command_list_write_tlas_transforms(self, _tlas_instances_arg(instances), _resource_arg(src), offset, first, count))

    def finish(self):
        """Close a reusable list for reuse: returns a ``RecordedList``. The list cannot be used
        afterwards, whether it succeeds or not."""
        return RecordedList(_create(_lib.compushady_command_list_finish, self))

    def barrier(self, resources):
        count = len(resources)
        handles = (_vp * max(count, 1))(*[_resource_arg(r)._as_parameter_ for r in resources])
        _check(_lib.compushady_command_list_barrier(self, ctypes.cast(handles, ctypes.POINTER(_vp)), count))

    @staticmethod
    def _accesses(uses):
        uses = list(uses)
        items = (_HeapAccess * max(len(uses), 1))(*[_HeapAccess(_resource_arg(r)._as_parameter_, int(a)) for r, a in uses])
        return items, len(uses)

    def heap_accesses(self, uses):
        """``uses``: (resource, access) pairs, access 0 Read, 1 Write, 2 ReadWrite."""
        items, count = self._accesses(uses)
        _check(_lib.compushady_command_list_heap_accesses(self, items, count))

    def set_heap_accesses(self, uses):
        items, count = self._accesses(uses)
        _check(_lib.compushady_command_list_set_heap_accesses(self, items, count))

    def clear_heap_accesses(self):
        _check(_lib.compushady_command_list_clear_heap_accesses(self))

    def set_dynamic_offsets(self, offsets):
        array, count = _u32_array(offsets)
        _check(_lib.compushady_command_list_set_dynamic_offsets(self, array, count))

    def begin_render(self, color=(), depth=None):
        """``color``: (resource, load, clear (4 floats), store) per target; ``depth``: (resource, load, clear (a float), store,
        stencil_load, stencil_clear), or None. ``load``: 0 Load, 1 Clear, 2 DontCare."""
        color = list(color)
        targets = (_ColorTarget * max(len(color), 1))(
            *[_ColorTarget(_resource_arg(view)._as_parameter_, load, (ctypes.c_float * 4)(*clear), 1 if store else 0) for view, load, clear, store in color]
        )
        desc = _RenderPassDesc(targets, len(color), None)
        if depth is not None:
            view, load, clear, store, stencil_load, stencil_clear = depth
            desc.depth = ctypes.pointer(_DepthTarget(_resource_arg(view)._as_parameter_, load, clear, 1 if store else 0, stencil_load, stencil_clear))
        _check(_lib.compushady_command_list_begin_render(self, ctypes.byref(desc)))

    def end_render(self):
        _check(_lib.compushady_command_list_end_render(self))

    def set_viewport(self, x, y, width, height, min_depth=0.0, max_depth=1.0):
        _check(_lib.compushady_command_list_set_viewport(self, x, y, width, height, min_depth, max_depth))

    def set_scissor(self, x, y, width, height):
        _check(_lib.compushady_command_list_set_scissor(self, x, y, width, height))

    def set_blend_constant(self, color):
        _check(_lib.compushady_command_list_set_blend_constant(self, (ctypes.c_float * 4)(*color)))

    def set_shading_rate(self, rate):
        _check(_lib.compushady_command_list_set_shading_rate(self, rate))

    def set_shading_rate_image(self, image):
        _check(_lib.compushady_command_list_set_shading_rate_image(self, _resource_arg(image)))

    def set_depth_bounds(self, min_depth, max_depth):
        _check(_lib.compushady_command_list_set_depth_bounds(self, min_depth, max_depth))

    def set_density_map(self, map):
        _check(_lib.compushady_command_list_set_density_map(self, _resource_arg(map)))

    def generate_mips(self, texture):
        _check(_lib.compushady_command_list_generate_mips(self, _resource_arg(texture)))

    def begin_query(self, queries, index):
        _check(_lib.compushady_command_list_begin_query(self, _queries_arg(queries), index))

    def end_query(self, queries, index):
        _check(_lib.compushady_command_list_end_query(self, _queries_arg(queries), index))

    def resolve_queries(self, queries, start, stop, buffer, offset=0):
        _check(_lib.compushady_command_list_resolve_queries(self, _queries_arg(queries), start, stop, _resource_arg(buffer), offset))

    def set_vertex_buffer(self, slot, buffer, offset=0):
        _check(_lib.compushady_command_list_set_vertex_buffer(self, slot, _resource_arg(buffer), offset))

    def set_index_buffer(self, buffer, offset=0, format=1):
        _check(_lib.compushady_command_list_set_index_buffer(self, _resource_arg(buffer), offset, format))

    def draw_indexed(self, rasterizer, indices, instances=1, first_index=0, base_vertex=0, first_instance=0, push=None):
        ptr, length, keep = _readable(push)
        _check(_lib.compushady_command_list_draw_indexed(self, _rasterizer_arg(rasterizer), indices, instances, first_index, base_vertex, first_instance, ptr, length))

    def draw_indexed_indirect(self, rasterizer, args, offset=0, draw_count=1, stride=20, count=None, count_offset=0, push=None):
        ptr, length, keep = _readable(push)
        _check(
            _lib.compushady_command_list_draw_indexed_indirect(self, _rasterizer_arg(rasterizer), _resource_arg(args), offset, draw_count, stride, _resource_arg(count), count_offset, ptr, length)
        )


class VideoEncoder(_Handle):
    _free = _lib.compushady_video_encoder_destroy

    def encode(self, resource, force_idr):
        data = _vp()
        size = _usize()
        _check(_lib.compushady_video_encoder_encode(self, _resource_arg(resource), 1 if force_idr else 0, ctypes.byref(data), ctypes.byref(size)))
        try:
            return ctypes.string_at(data, size.value) if size.value else b""
        finally:
            _lib.compushady_bytes_free(data, size.value)


VideoInfo = collections.namedtuple("VideoInfo", ["width", "height", "max_references", "max_reorder", "full_range", "bits"])
VideoPicture = collections.namedtuple("VideoPicture", ["order", "key"])


_VIDEO_CODECS = {"h264": 0, "h265": 1, "av1": 2}


def _video_codec(name):
    if name not in _VIDEO_CODECS:
        raise ValueError("unknown video codec %r (expected one of %s)" % (name, ", ".join(sorted(_VIDEO_CODECS))))
    return _VIDEO_CODECS[name]


def video_info(data, codec="h264"):
    info = _VideoInfo()
    pointer, length, keep = _readable(data)
    _check(_lib.compushady_video_info(_video_codec(codec), pointer, length, ctypes.byref(info)))
    return VideoInfo(info.width, info.height, info.max_references, info.max_reorder, bool(info.full_range), info.bits)


def video_access_units(stream, codec="h264"):
    stream = bytes(stream)
    codec = _video_codec(codec)
    count = _usize()
    _check(_lib.compushady_video_access_units(codec, stream, len(stream), None, None, 0, ctypes.byref(count)))
    n = count.value
    offsets, sizes = (_usize * n)(), (_usize * n)()
    _check(_lib.compushady_video_access_units(codec, stream, len(stream), offsets, sizes, n, ctypes.byref(count)))
    return [stream[o:o + s] for o, s in zip(offsets, sizes)]


class VideoDecoder(_Handle):
    _free = _lib.compushady_video_decoder_destroy

    def decode(self, access_unit, resource):
        order = ctypes.c_int64()
        key = _u32()
        pointer, length, keep = _readable(access_unit)
        _check(_lib.compushady_video_decoder_decode(self, pointer, length, _resource_arg(resource), ctypes.byref(order), ctypes.byref(key)))
        return VideoPicture(order.value, bool(key.value))


class Fence(_Handle):
    """Completion of queued GPU work: ``done``, ``wait()``, or ``await fence`` (asyncio).

    The work keeps running if the fence is dropped; it keeps the resources it uses alive."""

    _free = _lib.compushady_fence_free

    @property
    def done(self):
        return bool(_lib.compushady_fence_is_done(self))

    def wait(self):
        # ctypes releases the GIL while the native call blocks.
        _check(_lib.compushady_fence_wait(self))

    def __await__(self):
        if self.done:
            return _completed().__await__()
        import asyncio

        return asyncio.get_event_loop().run_in_executor(None, self.wait).__await__()


# _handle_arg by class, so that the methods using them do not name one: _HANDLE_MAKERS below would
# take them for methods that make a handle.
_timestamps_arg = _handle_arg(Timestamps)
_queries_arg = _handle_arg(Queries)
_command_list_arg = _handle_arg(CommandList)
_recorded_list_arg = _handle_arg(RecordedList)
_timeline_arg = _handle_arg(SharedTimeline)
_fence_arg = _handle_arg(Fence)
_resource_arg = _handle_arg(Resource)
_heap_arg = _handle_arg(Heap)
_sampler_arg = _handle_arg(Sampler)
_descriptor_heap_arg = _handle_arg(DescriptorHeap)
_compute_arg = _handle_arg(Compute)
_rasterizer_arg = _handle_arg(Rasterizer)
_raytracer_arg = _handle_arg(RayTracer)
_blas_arg = _handle_arg(Blas)
_tlas_arg = _handle_arg(Tlas)
_tlas_instances_arg = _handle_arg(TlasInstances)
_clusters_arg = _handle_arg(Clusters)
_micromap_arg = _handle_arg(Micromap)
# What makes an object that is not a Device stand for one (_device_arg).
_DEVICE_METHODS = [name for name in vars(Device) if name.startswith(("create_", "adopt_", "import_")) or name in ("sample_counts", "format_caps")]


async def _completed():
    return None


def _keeps_device(method):
    """``method`` giving every handle it creates a reference to the native Device it comes from
    (``_device``). A handle frees itself in ``__del__``, before its attributes go: so the device,
    and whatever keeps the device's native objects alive (``Device.adopt``'s ``owner``), outlive
    it, whatever order the Python objects holding them are dropped in."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        if isinstance(result, _Handle) and not isinstance(result, Device) and getattr(result, "_device", None) is None:
            result._device = self if isinstance(self, Device) else getattr(self, "_device", None)
        return result

    return wrapper


def _code_names(code):
    """The global and attribute names ``code`` and the functions nested in it use."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _code_names(const)
    return names


_HANDLE_CLASSES = [c for c in list(globals().values()) if isinstance(c, type) and issubclass(c, _Handle)]
# Only the methods that can return a new handle: those naming _create or a handle class
# (directly or in a nested function). The wrapper costs a call frame on every call
# (scripts/bench_binding.py), which hot methods such as dispatch and upload do without.
_HANDLE_MAKERS = {c.__name__ for c in _HANDLE_CLASSES} | {"_create"}
for _cls in _HANDLE_CLASSES:
    for _name, _method in list(vars(_cls).items()):
        if isinstance(_method, types.FunctionType) and not _name.startswith("__") and _code_names(_method.__code__) & _HANDLE_MAKERS:
            setattr(_cls, _name, _keeps_device(_method))
del _cls, _name, _method


ShaderBinding = collections.namedtuple("ShaderBinding", "kind slot name count")
ShaderBinding.__doc__ = """A resource a shader reads: ``kind`` ("cbv", "srv", "uav" or "sampler"), ``slot``, ``name``
and ``count`` (elements of a resource array: 1 for a single resource, 0 for an unbounded array)."""

PushMember = collections.namedtuple("PushMember", "name offset size type scalar scalar_size components vectors stride")
PushMember.__doc__ = """A member of a shader's push constants: ``name``, ``offset`` and ``size`` in bytes, and
``type`` in HLSL's words ("float", "uint3", "float4x4", "int[8]", a struct's name).

``scalar`` ("float", "int", "uint", "bool", or None for structs and other members that only
take bytes) with ``scalar_size`` bytes: the member is ``vectors`` vectors of ``components``
scalars, ``stride`` bytes apart."""

ShaderInfo = collections.namedtuple("ShaderInfo", "stage entry_point thread_group_size bindings push_name push_size push_members")

_PUSH_FORMATS = {
    "float": {2: "e", 4: "f", 8: "d"},
    "int": {1: "b", 2: "h", 4: "i", 8: "q"},
    "uint": {1: "B", 2: "H", 4: "I", 8: "Q"},
    "bool": {4: "I"},
}


def _flatten(value):
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        value = value.tolist()
    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
        return [scalar for item in value for scalar in _flatten(item)]
    return [value]


def _pack_member(member, value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        if len(data) > member.size:
            raise ValueError("{0} bytes for push constant '{1}' ({2}), which takes {3}".format(len(data), member.name, member.type, member.size))
        return [(member.offset, data)]
    code = _PUSH_FORMATS.get(member.scalar, {}).get(member.scalar_size)
    if code is None:
        raise ValueError("push constant '{0}' ({1}) takes bytes only".format(member.name, member.type))
    values = _flatten(value)
    if len(values) != member.components * member.vectors:
        raise ValueError(
            "push constant '{0}' ({1}) takes {2} values, got {3}".format(member.name, member.type, member.components * member.vectors, len(values))
        )
    if member.scalar == "bool":
        values = [1 if v else 0 for v in values]
    elif member.scalar != "float":
        values = [int(v) if isinstance(v, bool) else v for v in values]
    chunks = []
    try:
        for i in range(member.vectors):
            vector = values[i * member.components:(i + 1) * member.components]
            chunks.append((member.offset + i * member.stride, _struct.pack("<{0}{1}".format(member.components, code), *vector)))
    except _struct.error as error:
        raise ValueError("push constant '{0}' ({1}): {2}".format(member.name, member.type, error))
    return chunks


class Shader(bytes):
    """A compiled shader (``bytes``) with ``entry_point``, ``workgroup_size`` and ``binary_type``.

    ``reflection`` maps the name of every resource the shader uses to its ``(class, slot)``,
    class being "cbv", "srv", "uav" or "sampler" (computed on first use); ``declared`` also
    has the resources it declares and does not use.

    What the shader declares, reflected on first use (see ``shader_info``): ``stage``,
    ``thread_group_size``, ``bindings`` (``ShaderBinding`` tuples), ``push_size`` and
    ``push_members`` (``PushMember`` tuples), and ``pack_push(name=value, ...)`` to build the
    push constants."""

    entry_point = None
    workgroup_size = (0, 0, 0)
    binary_type = None
    _source = None
    _reflection = None
    _declared = None
    _info = None

    @property
    def info(self):
        if self._info is None:
            self._info = shader_info(self)
        return self._info

    @property
    def stage(self):
        """"compute", "vertex", "pixel", "geometry", "hull", "domain", "amplification", "mesh"
        or "library"."""
        return self.info.stage

    @property
    def thread_group_size(self):
        """``(x, y, z)`` of a compute, amplification or mesh shader, else None."""
        return self.info.thread_group_size

    @property
    def bindings(self):
        """The resources the shader reads, as ``ShaderBinding(kind, slot, name, count)``."""
        return self.info.bindings

    @property
    def push_size(self):
        """Bytes of push constants the shader declares (the ``push_size`` its pipeline needs);
        0 when it has none, or when they cannot be told (a DXIL blob without its source)."""
        return self.info.push_size

    @property
    def push_members(self):
        """The members of the push constants, as ``PushMember`` tuples."""
        return self.info.push_members

    def pack_push(self, **values):
        """The push constants (``push_size`` bytes) with each ``name=value`` at its member's
        place; members not given are zero.

        A value is a number, a sequence of numbers (nested or flat, numpy arrays too) with one
        number per component, or bytes (at most the member's size, copied as they are: the
        only way for structs). Matrices take their vectors in the order the shader stores
        them: columns for HLSL (unless compiled ``row_major``) and WGSL."""
        info = self.info
        members = dict((member.name, member) for member in info.push_members)
        data = bytearray(info.push_size)
        for name, value in values.items():
            if name not in members:
                raise ValueError(
                    "the push constants have no member called '{0}' (members: {1})".format(name, ", ".join(m.name for m in info.push_members) or "none")
                )
            for offset, chunk in _pack_member(members[name], value):
                data[offset:offset + len(chunk)] = chunk
        return bytes(data)

    @property
    def reflection(self):
        if self._reflection is None:
            self._reflection = reflect(self, used=True)
        return self._reflection

    @property
    def declared(self):
        if self._declared is None:
            self._declared = reflect(self)
        return self._declared


_DXIL = 0
_SPIRV = 1


def _parse_reflection(text):
    reflection = {}
    for line in text.splitlines():
        if line:
            cls, slot, name = line.split(" ", 2)
            reflection[name] = (cls, int(slot))
    return reflection


def reflect(shader, used=False):
    """``{name: (class, slot)}`` of a shader compiled by ``compushady.shaders`` or of SPIR-V:
    every resource it declares, or with ``used`` only those its entry point uses (what a
    pipeline must be given).

    An HLSL shader is compiled again for its reflection, with the options it was compiled
    with: an ``includes`` callable is called again."""
    source = getattr(shader, "_source", None)
    if source is not None:
        kind = source[0]
        if kind == "hlsl":
            args = [s.encode("utf8") for s in source[1:4]]
            struct, keep = _options_struct(**((source[4] if len(source) > 4 else None) or {}))
            if used and struct is None:
                ptr = _create(_lib.compushady_reflect_hlsl_used, *args)
            elif used:
                ptr = _create(_lib.compushady_reflect_hlsl_used_with, *(args + [ctypes.byref(struct)]))
            elif struct is None:
                ptr = _create(_lib.compushady_reflect_hlsl, *args)
            else:
                ptr = _create(_lib.compushady_reflect_hlsl_with, *(args + [ctypes.byref(struct)]))
        elif used and len(source) > 2:
            fn = _lib.compushady_reflect_wgsl_used if kind == "wgsl" else _lib.compushady_reflect_glsl_used
            ptr = _create(fn, source[1].encode("utf8"), source[2].encode("utf8"))
        elif kind == "wgsl":
            ptr = _create(_lib.compushady_reflect_wgsl, source[1].encode("utf8"))
        else:
            ptr = _create(_lib.compushady_reflect_glsl, source[1].encode("utf8"))
        return _parse_reflection(_take_string(ptr))
    if getattr(shader, "binary_type", None) == _SPIRV or bytes(shader[:4]) == b"\x03\x02\x23\x07":
        code, length, keep = _readable(shader)
        fn = _lib.compushady_reflect_spirv_used if used else _lib.compushady_reflect_spirv
        return _parse_reflection(_take_string(_create(fn, code, length)))
    raise ValueError("resource names need a shader compiled by compushady.shaders (or SPIR-V)")


def _parse_shader_info(text):
    stage, entry, threads, bindings, push_name, push_size, members = None, None, None, [], None, 0, []
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "stage":
            stage = rest
        elif kind == "entry":
            entry = rest
        elif kind == "threads":
            threads = tuple(int(v) for v in rest.split(" "))
        elif kind == "resource":
            cls, slot, count, name = rest.split(" ", 3)
            bindings.append(ShaderBinding(cls, int(slot), name, int(count)))
        elif kind == "push":
            size, push_name = rest.split(" ", 1)
            push_size = int(size)
        elif kind == "member":
            offset, size, ty, scalar, scalar_size, components, vectors, stride, name = rest.split(" ", 8)
            members.append(
                PushMember(name, int(offset), int(size), ty, None if scalar == "-" else scalar, int(scalar_size), int(components), int(vectors), int(stride))
            )
    return ShaderInfo(stage, entry, threads, tuple(bindings), push_name, push_size, tuple(members))


def shader_info(shader):
    """What a shader declares, as a ``ShaderInfo``: ``stage``, ``entry_point``,
    ``thread_group_size``, ``bindings``, ``push_name``, ``push_size`` and ``push_members``.

    A shader compiled by ``compushady.shaders`` is reflected from its source (HLSL is compiled
    again, with the options it was compiled with), the same on every backend. Other bytes must
    be SPIR-V or DXIL: DXIL has no push constants to tell (they are one more "cbv") and DXIL
    libraries are not reflected. MSL and GLSL raise ``NotImplementedError``."""
    source = getattr(shader, "_source", None)
    binary_type = getattr(shader, "binary_type", None)
    if source is not None:
        kind = source[0]
        try:
            if kind == "hlsl":
                args = [s.encode("utf8") for s in source[1:4]]
                options, keep = _options_struct(**((source[4] if len(source) > 4 else None) or {}))
                ptr = _create(_lib.compushady_shader_reflection_hlsl, *(args + [ctypes.byref(options) if options is not None else None]))
            else:
                fn = _lib.compushady_shader_reflection_wgsl if kind == "wgsl" else _lib.compushady_shader_reflection_glsl
                ptr = _create(fn, source[1].encode("utf8"), source[2].encode("utf8"))
            return _parse_shader_info(_take_string(ptr))
        except Exception:
            # HLSL that only compiles for this backend: what its blob says, if it can be read
            if binary_type not in (_DXIL, _SPIRV):
                raise
    if binary_type is None:
        binary_type = _SPIRV if bytes(shader[:4]) == b"\x03\x02\x23\x07" else _DXIL if bytes(shader[:4]) == b"DXBC" else None
    if binary_type is None:
        raise ValueError("reflection needs a shader compiled by compushady.shaders, SPIR-V or DXIL")
    code, length, keep = _readable(shader)
    entry = getattr(shader, "entry_point", None)
    ptr = _create(_lib.compushady_shader_reflection_blob, code, length, binary_type, entry.encode("utf8") if entry else None)
    return _parse_shader_info(_take_string(ptr))


def _shader(handle):
    try:
        code = _c_u8_p()
        length = _usize()
        binary_type = _u32()
        entry = _cstr()
        workgroup = (_u32 * 3)()
        _check(
            _lib.compushady_shader_info(
                handle, ctypes.byref(code), ctypes.byref(length), ctypes.byref(binary_type), ctypes.byref(entry), workgroup
            )
        )
        blob = Shader(ctypes.string_at(code, length.value))
        blob.binary_type = binary_type.value
        blob.entry_point = entry.value.decode("utf8") if entry.value else None
        blob.workgroup_size = tuple(workgroup)
        return blob
    finally:
        _lib.compushady_shader_free(handle)


_SPIRV_ENVS = {None: 0, "vulkan1.1": 1, "vulkan1.2": 2, "vulkan1.3": 3}


def _options_struct(defines=None, include_dirs=None, includes=None, name=None, hlsl_version=0, enable_16bit_types=False,
                    optimization=3, debug_info=False, warnings_as_errors=False, row_major=False, spirv_env=None):
    """``(struct, keepalive)`` for compushady_*_with, or ``(None, None)`` when every option is the
    default (then the plain functions run, exactly as before)."""
    if isinstance(optimization, bool) or not isinstance(optimization, int) or optimization not in (0, 1, 2, 3):
        raise ValueError("optimization must be 0, 1, 2 or 3, got {0!r}".format(optimization))
    if not (spirv_env is None or isinstance(spirv_env, str)) or spirv_env not in _SPIRV_ENVS:
        raise ValueError("spirv_env must be None, 'vulkan1.1', 'vulkan1.2' or 'vulkan1.3', got {0!r}".format(spirv_env))
    if isinstance(hlsl_version, bool) or not isinstance(hlsl_version, int) or not 0 <= hlsl_version <= 0xFFFFFFFF:
        raise ValueError("hlsl_version must be 0 (DXC's default) or a year such as 2021, got {0!r}".format(hlsl_version))
    if includes is not None and not (isinstance(includes, dict) or callable(includes)):
        raise ValueError("includes must be a dict {path: text} or a callable path -> text or None")
    if isinstance(includes, dict) and not all(isinstance(p, str) and isinstance(t, str) for p, t in includes.items()):
        raise ValueError("includes must map str paths to str texts")
    if (not defines and not include_dirs and includes is None and name is None and not hlsl_version and not enable_16bit_types
            and optimization == 3 and not debug_info and not warnings_as_errors and not row_major and spirv_env is None):
        return None, None
    keep = []
    options = _CompileOptions()
    if defines:
        pairs = list(defines.items()) if isinstance(defines, dict) else list(defines)
        array = (_Define * len(pairs))()
        for i, (key, value) in enumerate(pairs):
            array[i].name = str(key).encode("utf8")
            array[i].value = ("" if value is None else str(value)).encode("utf8")
        keep.append(array)
        options.defines, options.defines_count = array, len(pairs)
    if isinstance(include_dirs, (str, bytes, os.PathLike)):
        include_dirs = [include_dirs]
    if include_dirs:
        dirs = (_cstr * len(include_dirs))(*[d if isinstance(d, bytes) else os.fspath(d).encode("utf8") for d in include_dirs])
        keep.append(dirs)
        options.include_dirs, options.include_dirs_count = dirs, len(include_dirs)
    if isinstance(includes, dict):
        files = (_IncludeFile * len(includes))()
        for i, (path, text) in enumerate(includes.items()):
            files[i].path = path.encode("utf8")
            files[i].text = text.encode("utf8")
        keep.append(files)
        options.include_files, options.include_files_count = files, len(includes)
    elif includes is not None:
        # the buffers live as long as ``keep``, past the compile: no include_free needed
        texts = []

        def call(path, user):
            try:
                text = includes(path.decode("utf8"))
                if text is None:
                    return None
                buffer = ctypes.create_string_buffer(text.encode("utf8") if isinstance(text, str) else bytes(text))
            except Exception:  # an exception can't cross the C callback: the include is not found
                return None
            texts.append(buffer)
            return ctypes.addressof(buffer)

        callback = _INCLUDE_CALLBACK(call)
        keep += [callback, texts]
        options.include_callback = callback
    if name is not None:
        options.name = name.encode("utf8")
    options.hlsl_version = hlsl_version
    options.enable_16bit_types = int(bool(enable_16bit_types))
    options.optimization = optimization + 1
    options.debug_info = int(bool(debug_info))
    options.warnings_as_errors = int(bool(warnings_as_errors))
    options.row_major = int(bool(row_major))
    options.spirv_env = _SPIRV_ENVS[spirv_env]
    return options, keep


def compile_hlsl(source, entry_point, binary_type, target="cs_6_0", options=None):
    struct, keep = _options_struct(**(options or {}))
    args = (source.encode("utf8"), entry_point.encode("utf8"), target.encode("utf8"), binary_type)
    if struct is None:
        handle = _create(_lib.compushady_compile_hlsl, *args)
    else:
        handle = _create(_lib.compushady_compile_hlsl_with, *(args + (ctypes.byref(struct),)))
    shader = _shader(handle)
    shader._source = ("hlsl", source, entry_point, target, options)
    return shader


def compile_wgsl(source, entry_point, binary_type, overrides=None):
    """``overrides``: {name (or the number of its ``@id``): value} for the ``override``
    declarations of the source, given their values now."""
    if overrides is None:
        shader = _shader(_create(_lib.compushady_compile_wgsl, source.encode("utf8"), entry_point.encode("utf8"), binary_type))
    else:
        pairs = list(overrides.items()) if isinstance(overrides, dict) else list(overrides)
        names = (_cstr * max(len(pairs), 1))(*[str(name).encode("utf8") for name, _ in pairs])
        values = (ctypes.c_double * max(len(pairs), 1))(*[float(value) for _, value in pairs])
        shader = _shader(
            _create(_lib.compushady_compile_wgsl_overrides, source.encode("utf8"), entry_point.encode("utf8"), binary_type, names, values, len(pairs))
        )
    shader._source = ("wgsl", source, entry_point)
    return shader


def compile_glsl(source, entry_point, binary_type):
    shader = _shader(_create(_lib.compushady_compile_glsl, source.encode("utf8"), entry_point.encode("utf8"), binary_type))
    shader._source = ("glsl", source, entry_point)
    return shader


if sys.version_info < (3, 6):  # pragma: no cover
    raise ImportError("compushady requires Python 3.6 or newer")
