import platform
from compushady import Swapchain
from compushady.formats import B8G8R8A8_UNORM, R8G8B8A8_UNORM


def create_swapchain_from_glfw(window, format=B8G8R8A8_UNORM, num_buffers=3):
    import glfw

    if platform.system() == "Windows":
        swapchain = Swapchain(glfw.get_win32_window(window), format, 2)
    elif platform.system() == "Darwin":
        from compushady.backends.metal import create_metal_layer

        ca_metal_layer = create_metal_layer(glfw.get_cocoa_window(window), format)
        swapchain = Swapchain(ca_metal_layer, format, num_buffers)
    else:
        swapchain = Swapchain(
            (glfw.get_x11_display(), glfw.get_x11_window(window)),
            format,
            num_buffers,
        )
    return swapchain


def load_image(filename):
    from PIL import Image

    rgba = Image.open(filename).convert("RGBA")
    return (rgba.tobytes(), *rgba.size)


def create_swapchain_kms(format=R8G8B8A8_UNORM, num_buffers=3, card_fd=-1, width=0, height=0, color_space=None):
    """A swapchain presenting straight to a display through DRM/KMS (Linux console, no X11 or
    Wayland), Vulkan backend. ``card_fd`` -1 picks the first DRM card with a connected output;
    ``width``/``height`` 0 use the display's preferred mode. Only one program can drive the
    display (DRM master) at a time. ``color_space="hdr10"`` with ``R10G10B10A2_UNORM`` puts
    the display in HDR10 where ``device.surface_formats(("drm", card_fd, 0))`` lists the
    pair."""
    return Swapchain(("drm", card_fd, 0), format, num_buffers, width=width, height=height, color_space=color_space)


# ---------------------------------------------------------------------------------------------
# compushady::utils: image files, MP4 muxing, windows and input (native, see _utils_native.py)

import collections
import ctypes
import math
import os

from compushady._native import _lib, _check, _create, _readable, _Handle, _resource_arg, _vp, _u32, _u64, _usize
from compushady._utils_native import HAS_UTILS_IMAGE, HAS_UTILS_WINDOW, _ImageDesc, _ImageEncoding, _TextureFileDesc, _WindowDesc, _InputState, _Event, _Touch
from compushady._utils_native import HAS_UTILS_GAMEPAD, HAS_UTILS_HID, _GamepadInfo, _GamepadState, _GamepadEvent, _HidInfo

_SAMPLES = {"u8": 0, "u16": 1, "u32": 2, "f16": 3, "f32": 4}
_SAMPLE_NAMES = dict((v, k) for k, v in _SAMPLES.items())
_ENCODINGS = {"png": 1, "jpeg": 2, "jpg": 2, "tiff": 3, "tif": 3, "exr": 4, "hdr": 5}
_COMPRESSIONS = {"deflate": 0, "none": 1, "lzw": 2}
# "deflate", the default of the save functions, is EXR's ZIP
_EXR_COMPRESSIONS = {"deflate": 0, "zip": 0, "none": 1, "rle": 2, "zips": 3}

ImageDesc = collections.namedtuple("ImageDesc", "width height channels sample row_pitch")
Event = collections.namedtuple("Event", "kind flags window code extra x y")
Touch = collections.namedtuple("Touch", "id phase x y")

try:
    import numpy

    EVENT_DTYPE = numpy.dtype(
        [("kind", "<u4"), ("flags", "<u4"), ("window", "<u8"), ("code", "<u4"), ("extra", "<u4"), ("x", "<f4"), ("y", "<f4")]
    )
except ImportError:
    EVENT_DTYPE = None


def _need(flag, what):
    if not flag:
        raise NotImplementedError("this compushady build has no {0} support".format(what))


def _need_image():
    _need(HAS_UTILS_IMAGE, "image/MP4")


def _need_window():
    _need(HAS_UTILS_WINDOW, "window")


def _path(path):
    return os.fspath(path).encode("utf8")


def _image_desc(width, height, channels, sample, row_pitch):
    if sample not in _SAMPLES:
        raise ValueError("sample must be one of u8, u16, u32, f16, f32, not {0!r}".format(sample))
    return _ImageDesc(width, height, channels, _SAMPLES[sample], row_pitch)


def _encoding(path, encoding, quality, compression):
    """None (the library reads the extension) or a ctypes reference to an _ImageEncoding."""
    if encoding is None:
        # a known extension: taken here, so that quality and compression apply
        encoding = os.path.splitext(str(path))[1][1:].lower()
        if encoding not in _ENCODINGS:
            return None
    if encoding not in _ENCODINGS:
        raise ValueError("encoding must be png, jpeg, tiff, exr or hdr, not {0!r}".format(encoding))
    compressions = _EXR_COMPRESSIONS if encoding == "exr" else _COMPRESSIONS
    if compression not in compressions:
        if encoding not in ("tiff", "tif", "exr"):
            compression = "deflate"  # not used by this encoding
        else:
            raise ValueError("{0} compression must be one of {1}, not {2!r}".format(encoding, ", ".join(sorted(compressions)), compression))
    return ctypes.byref(_ImageEncoding(_ENCODINGS[encoding], quality, compressions[compression]))


def save_image(path, data, width, height, channels, sample="u8", row_pitch=0, encoding=None, quality=90, compression="deflate"):
    """Save pixels (any bytes-like object) as PNG, JPEG, TIFF, OpenEXR or Radiance HDR;
    ``encoding`` None picks it from the extension (png, jpg/jpeg, tif/tiff, exr, hdr). TIFF takes
    any number of channels of u8/u16/u32/f16/f32, with ``compression`` deflate, none or lzw; EXR
    1 to 4 channels of f16/f32/u32, with ``compression`` zip, zips, rle or none; HDR 3 channels
    of f32/f16."""
    _need_image()
    ptr, length, keep = _readable(data)
    desc = _image_desc(width, height, channels, sample, row_pitch)
    _check(_lib.compushady_utils_save_image(_path(path), ptr, length, ctypes.byref(desc), _encoding(path, encoding, quality, compression)))


def save_texture(path, texture, encoding=None, quality=90, compression="deflate", cube=False):
    """Save mip 0, slice 0 of a Texture2D as an image (BGRA textures are written as RGBA), or,
    as DDS or KTX2 (``.dds``/``.ktx2``, or ``encoding`` "dds"/"ktx2"), every mip and slice of
    a texture of any dimension in its own format, block-compressed ones included; ``cube``
    then marks the slices as cube faces (6 per cube, square). Saving a four-channel float
    texture as Radiance HDR (.hdr) drops its alpha: the format has none."""
    _need_image()
    container = _texture_encoding(path, encoding)
    if container:
        _check(_lib.compushady_utils_save_texture_as(_path(path), _resource_arg(texture.handle), container, 1 if cube else 0))
        return
    if cube:
        raise ValueError("cube needs a DDS or KTX2 file")
    _check(_lib.compushady_utils_save_texture(_path(path), _resource_arg(texture.handle), _encoding(path, encoding, quality, compression)))


def save_buffer_image(path, buffer, width, height, channels, sample="u8", offset=0, row_pitch=0, encoding=None, quality=90, compression="deflate"):
    """Save an image stored in a Buffer at ``offset``."""
    _need_image()
    desc = _image_desc(width, height, channels, sample, row_pitch)
    _check(_lib.compushady_utils_save_buffer_image(_path(path), _resource_arg(buffer.handle), offset, ctypes.byref(desc), _encoding(path, encoding, quality, compression)))


def save_binary(path, resource):
    """Save the raw bytes of a Buffer, or of mip 0 / slice 0 of a texture (tightly packed)."""
    _need_image()
    _check(_lib.compushady_utils_save_binary(_path(path), _resource_arg(resource.handle)))


def load_image_data(path):
    """(ImageDesc, bytes) of a PNG, JPEG, TIFF, OpenEXR or Radiance HDR file; the pixels are
    tightly packed."""
    _need_image()
    desc = _ImageDesc()
    data = _vp()
    size = _usize()
    _check(_lib.compushady_utils_load_image(_path(path), ctypes.byref(desc), ctypes.byref(data), ctypes.byref(size)))
    try:
        pixels = (ctypes.c_char * size.value).from_address(data.value).raw if size.value else b""
    finally:
        _lib.compushady_bytes_free(data, size.value)
    return ImageDesc(desc.width, desc.height, desc.channels, _SAMPLE_NAMES[desc.sample], 0), pixels


def _texture(device, handle):
    """The Texture1D/2D/3D that owns a native texture handle."""
    import compushady
    from compushady._native import Resource as _Resource, _TextureDesc

    resource = _Resource(handle)
    desc = _TextureDesc()
    _check(_lib.compushady_resource_texture_desc(resource, ctypes.byref(desc)))
    cls = {1: compushady.Texture1D, 2: compushady.Texture2D, 3: compushady.Texture3D}[desc.dimension]
    texture = cls.__new__(cls)
    texture.device = device
    texture.heap = None
    texture.format = desc.format
    texture.handle = resource
    return texture


def load_texture(path, format=None, device=None):
    """A new texture from a file. An image (PNG, JPEG, TIFF, OpenEXR, Radiance HDR) gives a
    Texture2D with one mip (3 channels get an opaque alpha). A DDS or KTX2 gives the whole
    texture it holds: a Texture1D, Texture2D or Texture3D with its mips and slices (the faces
    of a cubemap are slices, 6 per cube); ``format`` may then only be the file's format or its
    sRGB / UNORM twin."""
    _need_image()
    from compushady import _device_or_current

    device = _device_or_current(device)
    return _texture(device, _create(_lib.compushady_utils_load_texture, device, _path(path), format or 0))


_TEXTURE_ENCODINGS = {"dds": 1, "ktx2": 2}


def _texture_encoding(path, encoding):
    """1 (DDS), 2 (KTX2) or 0: from ``encoding``, else from the extension."""
    if encoding is None:
        encoding = os.path.splitext(str(path))[1][1:]
    return _TEXTURE_ENCODINGS.get(str(encoding).lower(), 0)


class _TextureFileHandle(_Handle):
    _free = _lib.compushady_utils_texture_file_free if HAS_UTILS_IMAGE else None


class TextureFile(object):
    """What a DDS or KTX2 file holds: every mip, array layer and cube face of a texture, in
    the texture's own format. ``load_texture_file(path)`` reads one, ``TextureFile.decode``
    takes the bytes of one, and the constructor makes one of zeroes to fill with
    ``set_subresource``.

    ``dimension`` is 1, 2 or 3 (from ``height`` and ``depth`` when not given); ``layers``
    counts array layers, 6 per cube when ``cube`` (the faces +X, -X, +Y, -Y, +Z, -Z)."""

    def __init__(self, width, height=1, format=0, depth=1, layers=1, mips=1, cube=False, dimension=None):
        _need_image()
        if dimension is None:
            dimension = 3 if depth > 1 else 2
        desc = _TextureFileDesc(dimension, format, width, height, depth, layers, mips, 1 if cube else 0)
        self._adopt(_create(_lib.compushady_utils_texture_file_new, ctypes.byref(desc)))

    def _adopt(self, handle):
        self._handle = _TextureFileHandle(handle)
        desc = _TextureFileDesc()
        _check(_lib.compushady_utils_texture_file_desc(self._handle, ctypes.byref(desc)))
        self.dimension = desc.dimension
        self.format = desc.format
        self.width = desc.width
        self.height = desc.height
        self.depth = desc.depth
        self.layers = desc.layers
        self.mips = desc.mips
        self.cube = bool(desc.cube)
        return self

    @classmethod
    def decode(cls, data):
        """The TextureFile in the bytes of a DDS or KTX2."""
        _need_image()
        ptr, length, keep = _readable(data)
        return cls.__new__(cls)._adopt(_create(_lib.compushady_utils_texture_file_decode, ptr, length))

    def mip_size(self, mip):
        """(width, height, depth) of a mip."""
        return tuple(max(1, v >> mip) for v in (self.width, self.height, self.depth))

    def _span(self, mip, layer):
        data = _vp()
        size = _usize()
        _check(_lib.compushady_utils_texture_file_subresource(self._handle, mip, layer, ctypes.byref(data), ctypes.byref(size)))
        return (ctypes.c_char * size.value).from_address(data.value)

    def subresource(self, mip=0, layer=0):
        """The bytes of one layer of one mip: rows (block rows for compressed formats) tightly
        packed, every depth slice of a 3D mip one after the other."""
        return self._span(mip, layer).raw

    def set_subresource(self, data, mip=0, layer=0):
        """Replace one layer of one mip with ``data`` (any bytes-like object of its size)."""
        span = self._span(mip, layer)
        ptr, length, keep = _readable(data)
        if length != len(span):
            raise ValueError("mip {0} of a layer is {1} bytes, not {2}".format(mip, len(span), length))
        ctypes.memmove(span, ptr, length)

    def save(self, path, encoding=None):
        """Write the file: ``encoding`` "dds" or "ktx2", or None for the extension's."""
        if encoding is not None and str(encoding).lower() not in _TEXTURE_ENCODINGS:
            raise ValueError("encoding must be dds or ktx2, not {0!r}".format(encoding))
        _check(_lib.compushady_utils_texture_file_save(self._handle, _path(path), _TEXTURE_ENCODINGS[encoding.lower()] if encoding else 0))

    def to_texture(self, format=None, device=None):
        """A new Texture1D, Texture2D or Texture3D with every mip and layer of the file (cube
        faces are slices); ``format`` may be the file's format or its sRGB / UNORM twin."""
        from compushady import _device_or_current

        device = _device_or_current(device)
        return _texture(device, _create(_lib.compushady_utils_load_texture_from, device, self._handle, format or 0))


def load_texture_file(path):
    """The TextureFile of a DDS or KTX2 file (recognised by its content)."""
    _need_image()
    return TextureFile.__new__(TextureFile)._adopt(_create(_lib.compushady_utils_texture_file_load, _path(path)))


class _Mp4Handle(_Handle):
    _free = _lib.compushady_utils_mp4_destroy if HAS_UTILS_IMAGE else None


class Mp4Writer(object):
    """An MP4 file of H.264 access units (``VideoEncoder.encode`` output). Call ``finish()``,
    or use ``with``: the file plays only once finished."""

    def __init__(self, path, width, height, fps=30):
        _need_image()
        self._handle = _Mp4Handle(_create(_lib.compushady_utils_mp4_create, _path(path), width, height, fps))
        self._frames = 0
        self._finished = False

    def write_frame(self, access_unit):
        ptr, length, keep = _readable(access_unit)
        _check(_lib.compushady_utils_mp4_write_frame(self._handle, ptr, length))

    @property
    def frames(self):
        """Frames written so far (still readable after ``finish``)."""
        if self._finished:
            return self._frames
        n = _u64()
        _check(_lib.compushady_utils_mp4_frames(self._handle, ctypes.byref(n)))
        return n.value

    def finish(self):
        """Write the index; the file plays only after this. Calling it again does nothing."""
        if self._finished:
            return
        n = _u64()
        _check(_lib.compushady_utils_mp4_frames(self._handle, ctypes.byref(n)))
        self._frames = n.value
        try:
            _check(_lib.compushady_utils_mp4_finish(self._handle))
        finally:
            self._finished = True  # the native writer is consumed either way

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finish()


class Key(object):
    """Physical keys (USB HID usage IDs), filled from the native table: Key.A, Key.ESCAPE, ..."""

    UNKNOWN = 0


def _load_keys():
    value = _u32()
    index = 0
    while True:
        name = _lib.compushady_utils_key_name(index, ctypes.byref(value))
        if not name:
            break
        setattr(Key, name.decode("ascii"), value.value)
        index += 1


if HAS_UTILS_WINDOW:
    _load_keys()


class MouseButton(object):
    LEFT = 0
    RIGHT = 1
    MIDDLE = 2
    BACK = 3
    FORWARD = 4


class EventKind(object):
    RESIZED = 1
    CLOSE_REQUESTED = 2
    FOCUSED = 3
    KEY = 4
    TEXT = 5
    MOUSE_MOVE = 6
    MOUSE_BUTTON = 7
    WHEEL = 8
    MOUSE_DELTA = 9
    TOUCH = 10
    SCALE_FACTOR = 11
    SUSPENDED = 12
    RESUMED = 13
    MOUSE_LEFT = 14
    # App level (window 0): a Waker woke the loop.
    WAKE = 15


class TouchPhase(object):
    STARTED = 0
    MOVED = 1
    ENDED = 2
    CANCELLED = 3


class Input(object):
    """A window's input for the current frame (one native call per window per frame)."""

    def __init__(self, state, text, touches):
        self._state = state
        self.text = text
        self.touches = touches

    @staticmethod
    def _bit(words, key):
        return 0 <= key < 256 and (words[key // 64] >> (key % 64)) & 1 == 1

    def key_down(self, key):
        return self._bit(self._state.down, key)

    def key_pressed(self, key):
        return self._bit(self._state.pressed, key)

    def key_released(self, key):
        return self._bit(self._state.released, key)

    def button_down(self, button):
        return 0 <= button < 32 and (self._state.buttons_down >> button) & 1 == 1

    def button_pressed(self, button):
        return 0 <= button < 32 and (self._state.buttons_pressed >> button) & 1 == 1

    def button_released(self, button):
        return 0 <= button < 32 and (self._state.buttons_released >> button) & 1 == 1

    @property
    def mouse_position(self):
        return (self._state.mouse_x, self._state.mouse_y) if self._state.has_mouse else None

    @property
    def mouse_delta(self):
        return (self._state.delta_x, self._state.delta_y)

    @property
    def wheel(self):
        return (self._state.wheel_x, self._state.wheel_y)

    @property
    def focused(self):
        return bool(self._state.focused)


_GRABS = {"none": 0, "confined": 1, "locked": 2}
_THEMES = {None: 0, "light": 1, "dark": 2}

_memory_view = ctypes.pythonapi.PyMemoryView_FromMemory
_memory_view.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
_memory_view.restype = ctypes.py_object


class Window(object):
    def __init__(self, app, id):
        self._app = app
        self.id = id
        self._input = None
        self._input_frame = -1

    def _call(self, name, *args):
        _check(getattr(_lib, "compushady_utils_window_" + name)(self._app._handle, self.id, *args))

    @property
    def is_open(self):
        v = _u32()
        self._call("is_open", ctypes.byref(v))
        return bool(v.value)

    @property
    def size(self):
        w, h = _u32(), _u32()
        self._call("size", ctypes.byref(w), ctypes.byref(h))
        return (w.value, h.value)

    def surface_formats(self):
        """The (format, color_space) pairs ``create_window`` can ask for on this window's
        display now; color_space is "srgb", "scrgb" or "hdr10"."""
        from compushady._native import _COLOR_SPACE_NAMES

        count = ctypes.c_size_t()
        self._call("surface_formats", None, 0, ctypes.byref(count))
        pairs = (_u32 * (2 * count.value))()
        self._call("surface_formats", pairs, count.value, ctypes.byref(count))
        return [(pairs[2 * i], _COLOR_SPACE_NAMES[pairs[2 * i + 1]]) for i in range(min(count.value, len(pairs) // 2))]

    def _swapchain_format(self):
        from compushady._native import _COLOR_SPACE_NAMES

        format, color_space = _u32(), _u32()
        self._call("swapchain_format", ctypes.byref(format), ctypes.byref(color_space))
        return format.value, _COLOR_SPACE_NAMES[color_space.value]

    @property
    def format(self):
        """The format of the window's swapchain images."""
        return self._swapchain_format()[0]

    @property
    def color_space(self):
        """"srgb", "scrgb" or "hdr10": the colour space of the window's swapchain."""
        return self._swapchain_format()[1]

    def surface_present_modes(self):
        """The present modes ``create_window`` can ask for on this window: "vsync" always,
        "immediate" and "mailbox" where the window system has them."""
        from compushady._native import _PRESENT_MODE_NAMES

        count = ctypes.c_size_t()
        self._call("surface_present_modes", None, 0, ctypes.byref(count))
        modes = (_u32 * count.value)()
        self._call("surface_present_modes", modes, count.value, ctypes.byref(count))
        return [_PRESENT_MODE_NAMES[modes[i]] for i in range(min(count.value, len(modes)))]

    @property
    def present_mode(self):
        """"vsync", "immediate" or "mailbox": the present mode of the window's swapchain."""
        from compushady._native import _PRESENT_MODE_NAMES

        mode = _u32()
        self._call("present_mode", ctypes.byref(mode))
        return _PRESENT_MODE_NAMES[mode.value]

    def wait_frame(self, timeout=1.0):
        """As ``compushady.Swapchain.wait_frame``, for a window with a ``frame_latency``."""
        from compushady._native import _wait_frame

        return _wait_frame(timeout, lambda ns, ready: self._call("wait_frame", ns, ready))

    def display_info(self):
        """The display the window is on now, as ``compushady.Swapchain.display_info``."""
        from compushady._native import DisplayInfo, _DisplayInfo

        info = _DisplayInfo()
        self._call("display_info", ctypes.byref(info))
        return DisplayInfo(info)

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
        """As ``compushady.Swapchain.set_hdr_metadata``; set it again after a resize."""
        from compushady._native import _HdrMetadata

        f2 = ctypes.c_float * 2
        metadata = _HdrMetadata(
            f2(*red), f2(*green), f2(*blue), f2(*white), max_mastering_luminance, min_mastering_luminance, max_content_light_level, max_frame_average_light_level
        )
        self._call("set_hdr_metadata", ctypes.byref(metadata))

    @property
    def width(self):
        return self.size[0]

    @property
    def height(self):
        return self.size[1]

    @property
    def scale_factor(self):
        s = ctypes.c_double()
        self._call("scale_factor", ctypes.byref(s))
        return s.value

    def close(self):
        self._call("close")

    def set_title(self, title):
        self._call("set_title", title.encode("utf8"))

    def set_fullscreen(self, on=True):
        self._call("set_fullscreen", 1 if on else 0)

    def set_cursor_visible(self, visible):
        self._call("set_cursor_visible", 1 if visible else 0)

    def set_cursor(self, name):
        """The cursor's shape over the window, by its CSS name: "default", "pointer" (hand),
        "text", "move", "crosshair", "wait", "progress", "not-allowed", "grab", "grabbing",
        "ew-resize", "ns-resize", "nesw-resize", "nwse-resize", "n-resize" (and the other
        directions), "col-resize", "row-resize", "all-scroll", "help", "zoom-in"... (winit's
        CursorIcon)."""
        self._call("set_cursor", name.encode("utf8"))

    def set_icon(self, rgba, width=0, height=0):
        """The window's icon from ``width`` x ``height`` RGBA8 pixels (bytes-like, ``width *
        height * 4`` bytes); None restores the default. Windows and X11 (Wayland and macOS take
        the icon from the application)."""
        if rgba is None:
            self._call("set_icon", None, 0, 0)
            return
        data = bytes(rgba)
        if width <= 0 or height <= 0 or len(data) != width * height * 4:
            raise ValueError("an icon of {0}x{1} RGBA8 pixels is {2} bytes, not {3}".format(width, height, max(width, 0) * max(height, 0) * 4, len(data)))
        self._call("set_icon", data, width, height)

    def set_theme(self, theme):
        """None (follow the system), "light" or "dark" decorations (Windows: a dark title bar)."""
        if theme not in _THEMES:
            raise ValueError("theme must be None, light or dark, not {0!r}".format(theme))
        self._call("set_theme", _THEMES[theme])

    @property
    def theme(self):
        """"light", "dark", or None where the platform can't say."""
        t = _u32()
        self._call("theme", ctypes.byref(t))
        return {1: "light", 2: "dark"}.get(t.value)

    def set_cursor_grab(self, mode):
        """``"none"``, ``"confined"`` or ``"locked"``."""
        if mode not in _GRABS:
            raise ValueError("cursor grab must be none, confined or locked, not {0!r}".format(mode))
        self._call("set_cursor_grab", _GRABS[mode])

    @property
    def input(self):
        if self._input_frame != self._app._frame:
            state = _InputState()
            self._call("input", ctypes.byref(state))
            text = ctypes.c_char_p()
            self._call("text", ctypes.byref(text))
            ptr = ctypes.POINTER(_Touch)()
            count = _usize()
            self._call("touches", ctypes.byref(ptr), ctypes.byref(count))
            touches = [Touch(ptr[i].id, ptr[i].phase, ptr[i].x, ptr[i].y) for i in range(count.value)]
            self._input = Input(state, (text.value or b"").decode("utf8"), touches)
            self._input_frame = self._app._frame
        return self._input

    def present(self, texture, x=0, y=0):
        self._call("present", _resource_arg(texture.handle), x, y)

    def acquire(self):
        """The swapchain image to draw the next frame into, as ``compushady.Swapchain.acquire``."""
        from compushady import _acquired_texture
        from compushady._native import Resource, _create

        if not hasattr(self, "_images"):
            self._images = []
        return _acquired_texture(self._images, self, lambda: Resource(_create(lambda *a: _lib.compushady_utils_window_acquire(self._app._handle, self.id, *a))), self._device, self.format)

    def present_acquired(self):
        """Present the image ``acquire`` gave once the work submitted so far is done."""
        self._call("present_acquired")

    @property
    def out_of_date(self):
        """The images no longer have the window's size (see ``compushady.Swapchain.acquire``)."""
        v = _u32()
        self._call("out_of_date", ctypes.byref(v))
        return bool(v.value)

    def set_size(self, width, height):
        """Ask for a client area of ``width`` x ``height`` physical pixels; a resize event
        follows once the window system took it."""
        self._call("set_size", width, height)


class _WakerHandle(_Handle):
    _free = _lib.compushady_utils_waker_free if HAS_UTILS_WINDOW and hasattr(_lib, "compushady_utils_waker_free") else None


class Waker(object):
    """Wakes an App's loop from any thread (``App.waker()``): a blocked ``wait`` returns and
    ``EventKind.WAKE`` is among the events."""

    def __init__(self, handle):
        self._handle = handle

    def wake(self):
        """Wake the loop; False once the App is gone."""
        delivered = _u32()
        _check(_lib.compushady_utils_waker_wake(self._handle, ctypes.byref(delivered)))
        return bool(delivered.value)


class _AppHandle(_Handle):
    _free = _lib.compushady_utils_app_destroy if HAS_UTILS_WINDOW else None


class App(object):
    """The event loop and its windows: one per process.

    ``while app.poll(): ...`` runs a frame per iteration; ``app.events`` and each window's
    ``input`` describe that frame.

    Every call on the app and its windows (``poll``, ``create_window``, ``present``, ...) and
    its destruction must happen on the thread that created the App (on macOS, the main thread)."""

    def __init__(self):
        _need_window()
        self._handle = _AppHandle(_create(_lib.compushady_utils_app_create))
        self._frame = 0
        self._windows = []
        self._events = None

    def create_window(self, device=None, title="compushady", width=1024, height=768, resizable=True, visible=True, format=B8G8R8A8_UNORM, num_buffers=3, close_on_request=True, color_space=None, present_mode=None, frame_latency=None):
        """``color_space``: None, "srgb", "scrgb" or "hdr10", and ``present_mode``: None,
        "vsync", "immediate" or "mailbox", and ``frame_latency`` (None, or 1 to 16 for
        ``Window.wait_frame``), as ``compushady.Swapchain``."""
        from compushady import _device_or_current
        from compushady._native import _color_space, _frame_latency, _present_mode

        device = _device_or_current(device)
        desc = _WindowDesc(title.encode("utf8"), width, height, int(resizable), int(visible), format, num_buffers, int(close_on_request), _color_space(color_space))
        wid = _u64()
        _check(_lib.compushady_utils_app_create_window3(self._handle, device, ctypes.byref(desc), _present_mode(present_mode), _frame_latency(frame_latency), ctypes.byref(wid)))
        self._events = None  # the native event list is invalid after create_window
        window = Window(self, wid.value)
        window._device = device
        self._windows.append(window)
        return window

    def _step(self, fn, *args):
        running = _u32()
        _check(fn(self._handle, *(args + (ctypes.byref(running),))))
        self._frame += 1
        self._events = None
        return bool(running.value)

    def poll(self):
        """Run one frame without blocking; False once done."""
        return self._step(_lib.compushady_utils_app_poll)

    def wait(self, timeout=None):
        """As poll, but sleeps until an event arrives or ``timeout`` seconds pass (None: no limit; negative: 0)."""
        return self._step(_lib.compushady_utils_app_wait, -1 if timeout is None else max(0, int(timeout * 1000)))

    def exit(self):
        _check(_lib.compushady_utils_app_exit(self._handle))

    @property
    def clipboard_text(self):
        """The system clipboard's text, or None when it holds none. Assign a str to set it."""
        text = ctypes.c_char_p()
        has = _u32()
        _check(_lib.compushady_utils_app_clipboard_text(self._handle, ctypes.byref(text), ctypes.byref(has)))
        return text.value.decode("utf8") if has.value else None

    @clipboard_text.setter
    def clipboard_text(self, text):
        _check(_lib.compushady_utils_app_set_clipboard_text(self._handle, text.encode("utf8")))

    def waker(self):
        """A Waker another thread can wake this loop with (instead of polling ``wait`` on a
        timeout). Its ``wake`` may be called from any thread."""
        if not hasattr(_lib, "compushady_utils_app_waker"):
            raise NotImplementedError("this compushady native library has no App.waker: rebuild it")
        return Waker(_WakerHandle(_create(_lib.compushady_utils_app_waker, self._handle)))

    def run(self, frame):
        """Let the app drive: ``frame(app)`` is called once per frame, where a ``poll`` loop
        would run one iteration, and keeps being called while a window is dragged or resized
        (which blocks ``poll`` and ``wait`` on Windows and macOS). Inside it use the app and its
        windows as in a poll loop (``events``, ``input``, ``present``, ``exit``...), but not
        ``poll``, ``wait`` or ``run``. Returns when ``exit`` is called or every window created is
        closed; an exception raised by ``frame`` stops the loop and is raised here. The app is
        used up afterwards."""
        _need_window()
        from compushady._utils_native import FRAME_CALLBACK

        if not hasattr(_lib, "compushady_utils_app_run"):
            raise NotImplementedError("this compushady native library has no App.run: rebuild it")
        raised = []

        def callback(_app, _user_data):
            if raised:  # never reached: a non-zero return stops the loop
                return 1
            self._frame += 1
            self._events = None
            try:
                frame(self)
            except BaseException as e:  # KeyboardInterrupt and SystemExit included
                raised.append(e)
                return 1
            return 0

        native = FRAME_CALLBACK(callback)  # kept alive for the whole call
        result = _lib.compushady_utils_app_run(self._handle, native, None)
        self._frame += 1
        self._events = None
        if raised:
            raise raised[0]
        _check(result)

    @property
    def windows(self):
        return [w for w in self._windows if w.is_open]

    def _raw_events(self):
        ptr = ctypes.POINTER(_Event)()
        count = _usize()
        _check(_lib.compushady_utils_app_events(self._handle, ctypes.byref(ptr), ctypes.byref(count)))
        return ptr, count.value

    @property
    def events(self):
        """This frame's events, as Event namedtuples."""
        if self._events is None:
            ptr, count = self._raw_events()
            self._events = [Event(e.kind, e.flags, e.window, e.code, e.extra, e.x, e.y) for e in (ptr[i] for i in range(count))]
        return self._events

    @property
    def events_buffer(self):
        """This frame's events as one zero-copy memoryview of 32-byte records (``EVENT_DTYPE``):
        ``numpy.frombuffer(app.events_buffer, EVENT_DTYPE)``. The view points at native memory and
        is INVALID after the next ``poll``, ``wait`` or ``create_window`` call: do not touch it
        (or arrays made from it) afterwards; copy it, or use ``events``, to keep the data."""
        ptr, count = self._raw_events()
        if count == 0:
            return memoryview(b"")
        # A plain "B" view of the native array (a ctypes array would carry a "<c" format).
        return _memory_view(ctypes.addressof(ptr.contents), 32 * count, 0x100)  # PyBUF_READ


# ---------------------------------------------------------------------------------------------
# Gamepads

GamepadEvent = collections.namedtuple("GamepadEvent", "kind pad code flags value")


class GamepadButton(object):
    """Named by position: SOUTH is A on an Xbox pad, the cross on a PlayStation one."""

    SOUTH = 0
    EAST = 1
    WEST = 2
    NORTH = 3
    LEFT_BUMPER = 4
    RIGHT_BUMPER = 5
    LEFT_TRIGGER = 6
    RIGHT_TRIGGER = 7
    SELECT = 8
    START = 9
    MODE = 10
    LEFT_STICK = 11
    RIGHT_STICK = 12
    DPAD_UP = 13
    DPAD_DOWN = 14
    DPAD_LEFT = 15
    DPAD_RIGHT = 16


class GamepadAxis(object):
    """Sticks go from -1 to 1, up and right positive; triggers from 0 to 1."""

    LEFT_X = 0
    LEFT_Y = 1
    RIGHT_X = 2
    RIGHT_Y = 3
    LEFT_TRIGGER = 4
    RIGHT_TRIGGER = 5


class GamepadEventKind(object):
    CONNECTED = 1
    DISCONNECTED = 2
    BUTTON = 3  # code = GamepadButton, flags 1 = pressed
    AXIS = 4  # code = GamepadAxis, value


class Gamepad(object):
    """A pad of a ``Gamepads``. "Pressed" and "released" mean during the last ``update``."""

    def __init__(self, handle, id):
        self._handle = handle  # the native object, whose _frame counts the updates
        self.id = id
        self.name = ""
        self.vendor_id = self.product_id = None
        self.rumble_supported = False
        self._state = None
        self._frame = -1

    def _set_info(self, info):
        self.name = (info.name or b"").decode("utf8", "replace")
        self.vendor_id = info.vendor_id if info.vendor_id >= 0 else None
        self.product_id = info.product_id if info.product_id >= 0 else None
        self.rumble_supported = bool(info.rumble)

    def _read(self):
        if self._frame != self._handle._frame:
            state = _GamepadState()
            _check(_lib.compushady_utils_gamepad_state(self._handle, self.id, ctypes.byref(state)))
            self._state = state
            self._frame = self._handle._frame
        return self._state

    @staticmethod
    def _bit(bits, button):
        return 0 <= button < 32 and (bits >> button) & 1 == 1

    @property
    def connected(self):
        return bool(self._read().connected)

    def button_down(self, button):
        return self._bit(self._read().down, button)

    def pressed(self, button):
        return self._bit(self._read().pressed, button)

    def released(self, button):
        return self._bit(self._read().released, button)

    def axis(self, axis):
        """The raw position of a GamepadAxis, no deadzone."""
        return self._read().axes[axis] if 0 <= axis < 6 else 0.0

    def stick(self, side, deadzone=0.15):
        """(x, y) of the ``"left"`` or ``"right"`` stick: 0 inside the round ``deadzone``,
        growing from 0 at its edge, at most 1 long."""
        if side not in ("left", "right"):
            raise ValueError("stick must be left or right, not {0!r}".format(side))
        first = GamepadAxis.LEFT_X if side == "left" else GamepadAxis.RIGHT_X
        x, y = self.axis(first), self.axis(first + 1)
        deadzone = min(max(deadzone, 0.0), 0.99)
        length = math.hypot(x, y)
        if length <= deadzone or length == 0.0:
            return 0.0, 0.0
        k = min(1.0, (length - deadzone) / (1.0 - deadzone)) / length
        return x * k, y * k

    def rumble(self, strong, weak, seconds):
        """Run the motors (0 to 1: ``strong`` is the low rumble, ``weak`` the buzz) for
        ``seconds``, in steps of 0.05. Replaces the rumble in course; two zeros stop it; a
        motor below 0.05 stays still. Fine to call every frame.
        NotImplementedError if the pad or the platform (macOS) has no rumble."""
        if math.isnan(seconds):
            raise ValueError("rumble for NaN seconds")
        milliseconds = int(min(max(seconds * 1000.0, 0.0), 0xFFFFFFFF))
        _check(_lib.compushady_utils_gamepad_rumble(self._handle, self.id, strong, weak, milliseconds))


class _GamepadsHandle(_Handle):
    _frame = 0  # counts updates; a Gamepad sees it through the handle, so there is no cycle
    _free = _lib.compushady_utils_gamepads_destroy if HAS_UTILS_GAMEPAD else None


class Gamepads(object):
    """The gamepads of this machine: make one per program, use it from one thread.

    Call ``update()`` once per frame, then iterate over the connected pads, or read ``events``.
    On Windows input arrives only while a window of the program has focus. On Windows and macOS
    pads show up a moment after creation, as CONNECTED events."""

    def __init__(self):
        _need(HAS_UTILS_GAMEPAD, "gamepad")
        self._handle = _GamepadsHandle(_create(_lib.compushady_utils_gamepads_create))
        self._pads = {}
        self._connected = []
        self._events = None
        self._scan()

    def _scan(self):
        count = _u32()
        _check(_lib.compushady_utils_gamepads_count(self._handle, ctypes.byref(count)))
        self._connected = []
        for index in range(count.value):
            info = _GamepadInfo()
            _check(_lib.compushady_utils_gamepad_info(self._handle, index, ctypes.byref(info)))
            pad = self._pads.get(info.id)
            if pad is None:
                pad = self._pads[info.id] = Gamepad(self._handle, info.id)
            pad._set_info(info)
            self._connected.append(pad)

    def update(self):
        """Read what happened since the last update."""
        _check(_lib.compushady_utils_gamepads_update(self._handle))
        self._handle._frame += 1
        self._events = None
        self._scan()

    def __iter__(self):
        return iter(self._connected)

    def get(self, id):
        """A pad by id, even if it has been disconnected (or connected and gone again within
        one update); None for an id never seen."""
        if isinstance(id, bool):  # True would find pad 1
            return None
        pad = self._pads.get(id)
        if pad is None and isinstance(id, int) and 0 <= id <= 0xFFFFFFFF:
            try:
                _check(_lib.compushady_utils_gamepad_state(self._handle, id, ctypes.byref(_GamepadState())))
            except ValueError:  # the native library does not know the id
                return None
            pad = self._pads[id] = Gamepad(self._handle, id)
        return pad

    @property
    def events(self):
        """What happened in the last update, as GamepadEvent namedtuples."""
        if self._events is None:
            ptr = ctypes.POINTER(_GamepadEvent)()
            count = _usize()
            _check(_lib.compushady_utils_gamepads_events(self._handle, ctypes.byref(ptr), ctypes.byref(count)))
            self._events = [GamepadEvent(e.kind, e.pad, e.code, e.flags, e.value) for e in (ptr[i] for i in range(count.value))]
        return self._events


# ---------------------------------------------------------------------------------------------
# Raw HID

HidInfo = collections.namedtuple("HidInfo", "path vendor_id product_id usage_page usage name serial")


class _HidListHandle(_Handle):
    _free = _lib.compushady_utils_hid_list_destroy if HAS_UTILS_HID else None


class _HidHandle(_Handle):
    _free = _lib.compushady_utils_hid_close if HAS_UTILS_HID else None


def hid_devices():
    """The HID devices plugged in now, as HidInfo namedtuples (one for each function of a device)."""
    _need(HAS_UTILS_HID, "HID")
    handle = _HidListHandle(_create(_lib.compushady_utils_hid_enumerate))
    count = _u32()
    _check(_lib.compushady_utils_hid_list_count(handle, ctypes.byref(count)))
    devices = []
    for index in range(count.value):
        i = _HidInfo()
        _check(_lib.compushady_utils_hid_list_get(handle, index, ctypes.byref(i)))
        path, name, serial = [(s or b"").decode("utf8", "replace") for s in (i.path, i.name, i.serial)]
        devices.append(HidInfo(path, i.vendor_id, i.product_id, i.usage_page, i.usage, name, serial))
    return devices


def _report_size(size):
    if size < 1:
        raise ValueError("a HID report of {0} bytes".format(size))
    return size


class HidDevice(object):
    """An open HID device, from a HidInfo or a path. The first byte of a report given to
    ``write`` or ``send_feature`` is the report id, 0 when the device has none. Errors are
    OSError; on Linux opening usually needs a udev rule."""

    def __init__(self, info_or_path):
        _need(HAS_UTILS_HID, "HID")
        path = info_or_path.path if isinstance(info_or_path, HidInfo) else info_or_path
        if isinstance(path, str):
            path = path.encode("utf8")
        if not isinstance(path, bytes):
            raise TypeError("a HID device is a HidInfo or a path, not {0!r}".format(info_or_path))
        if b"\0" in path:
            raise ValueError("a NUL in a HID device path")
        self._handle = _HidHandle(_create(_lib.compushady_utils_hid_open, path))

    def _open(self):
        if self._handle is None:
            raise ValueError("the HID device is closed")
        return self._handle

    def read(self, size=64):
        """The next input report as bytes, b"" if none is waiting. Never blocks."""
        buffer = (ctypes.c_char * _report_size(size))()
        count = _usize()
        _check(_lib.compushady_utils_hid_read(self._open(), buffer, len(buffer), ctypes.byref(count)))
        return buffer.raw[: count.value]

    def write(self, report):
        """Send an output report; returns its size."""
        ptr, length, keep = _readable(report)
        count = _usize()
        _check(_lib.compushady_utils_hid_write(self._open(), ptr, length, ctypes.byref(count)))
        return count.value

    def get_feature(self, report_id, size):
        """A feature report of up to ``size`` bytes, its id included."""
        buffer = (ctypes.c_char * _report_size(size))()
        buffer[0] = bytes(bytearray([report_id]))
        count = _usize()
        _check(_lib.compushady_utils_hid_get_feature(self._open(), buffer, len(buffer), ctypes.byref(count)))
        return buffer.raw[: count.value]

    def send_feature(self, report):
        ptr, length, keep = _readable(report)
        _check(_lib.compushady_utils_hid_send_feature(self._open(), ptr, length))

    def close(self):
        self._handle = None  # its __del__ closes the device

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
