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


def create_swapchain_kms(format=R8G8B8A8_UNORM, num_buffers=3, card_fd=-1, width=0, height=0):
    """A swapchain presenting straight to a display through DRM/KMS (Linux console, no X11 or
    Wayland), Vulkan backend. ``card_fd`` -1 picks the first DRM card with a connected output;
    ``width``/``height`` 0 use the display's preferred mode. Only one program can drive the
    display (DRM master) at a time."""
    return Swapchain(("drm", card_fd, 0), format, num_buffers, width=width, height=height)


# ---------------------------------------------------------------------------------------------
# compushady::utils: image files, MP4 muxing, windows and input (native, see _utils_native.py)

import collections
import ctypes
import os

from compushady._native import _lib, _check, _create, _readable, _Handle, _vp, _u32, _u64, _usize
from compushady._utils_native import HAS_UTILS_IMAGE, HAS_UTILS_WINDOW, _ImageDesc, _ImageEncoding, _TextureFileDesc, _WindowDesc, _InputState, _Event, _Touch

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
        _check(_lib.compushady_utils_save_texture_as(_path(path), texture.handle, container, 1 if cube else 0))
        return
    if cube:
        raise ValueError("cube needs a DDS or KTX2 file")
    _check(_lib.compushady_utils_save_texture(_path(path), texture.handle, _encoding(path, encoding, quality, compression)))


def save_buffer_image(path, buffer, width, height, channels, sample="u8", offset=0, row_pitch=0, encoding=None, quality=90, compression="deflate"):
    """Save an image stored in a Buffer at ``offset``."""
    _need_image()
    desc = _image_desc(width, height, channels, sample, row_pitch)
    _check(_lib.compushady_utils_save_buffer_image(_path(path), buffer.handle, offset, ctypes.byref(desc), _encoding(path, encoding, quality, compression)))


def save_binary(path, resource):
    """Save the raw bytes of a Buffer, or of mip 0 / slice 0 of a texture (tightly packed)."""
    _need_image()
    _check(_lib.compushady_utils_save_binary(_path(path), resource.handle))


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
    from compushady import get_current_device

    device = device if device else get_current_device()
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
        from compushady import get_current_device

        device = device if device else get_current_device()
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
        self._call("present", texture.handle, x, y)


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

    def create_window(self, device=None, title="compushady", width=1024, height=768, resizable=True, visible=True, format=B8G8R8A8_UNORM, num_buffers=3, close_on_request=True):
        from compushady import get_current_device

        device = device if device else get_current_device()
        desc = _WindowDesc(title.encode("utf8"), width, height, int(resizable), int(visible), format, num_buffers, int(close_on_request))
        wid = _u64()
        _check(_lib.compushady_utils_app_create_window(self._handle, device, ctypes.byref(desc), ctypes.byref(wid)))
        self._events = None  # the native event list is invalid after create_window
        window = Window(self, wid.value)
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
