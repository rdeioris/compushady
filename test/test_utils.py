import ctypes
import os
import shutil
import struct
import tempfile
import time
import unittest

import compushady
from compushady import Buffer, Texture2D, HEAP_UPLOAD, HEAP_READBACK
from compushady.formats import R8G8B8A8_UNORM, R32_FLOAT
from compushady import utils
from compushady.utils import (
    App,
    EventKind,
    Key,
    Mp4Writer,
    load_image_data,
    load_texture,
    save_binary,
    save_buffer_image,
    save_image,
    save_texture,
)

SPS = b"\x67\x64\x00\x1f\xac"
PPS = b"\x68\xeb\xe3\xcb"
IDR = b"\x65\x88\x84\x00\x33"
P = b"\x41\x9a\x02"


def annexb(*units):
    return b"".join(b"\x00\x00\x00\x01" + u for u in units)


class UtilsTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_png_round_trip(self):
        data = bytes(range(4 * 3 * 4))
        save_image(self.path("a.png"), data, 4, 3, 4)
        desc, back = load_image_data(self.path("a.png"))
        self.assertEqual((desc.width, desc.height, desc.channels, desc.sample), (4, 3, 4, "u8"))
        self.assertEqual(back, data)

    def test_tiff_five_float_channels(self):
        data = struct.pack("<60f", *[i * 0.5 for i in range(60)])
        save_image(self.path("a.tiff"), data, 4, 3, 5, sample="f32", compression="lzw")
        desc, back = load_image_data(self.path("a.tiff"))
        self.assertEqual((desc.channels, desc.sample), (5, "f32"))
        self.assertEqual(back, data)

    def test_exr_round_trip(self):
        data = struct.pack("<48f", *[i * 0.25 for i in range(48)])
        sizes = {}
        for compression in ("zip", "zips", "rle", "none"):
            name = self.path(compression + ".exr")
            save_image(name, data, 4, 3, 4, sample="f32", compression=compression)
            desc, back = load_image_data(name)
            self.assertEqual((desc.width, desc.height, desc.channels, desc.sample), (4, 3, 4, "f32"))
            self.assertEqual(back, data)
            sizes[compression] = os.path.getsize(name)
        self.assertLess(sizes["zip"], sizes["none"])
        save_image(self.path("default.exr"), data, 4, 3, 4, sample="f32")
        self.assertEqual(os.path.getsize(self.path("default.exr")), sizes["zip"])
        with self.assertRaises(ValueError):
            save_image(self.path("x.exr"), data, 4, 3, 4, sample="f32", compression="lzw")
        with self.assertRaises(ValueError):
            save_image(self.path("x.exr"), bytes(48), 4, 3, 4)

    def test_compression_applies_without_an_encoding(self):
        data = bytes(64 * 64)
        save_image(self.path("d.tiff"), data, 64, 64, 1)
        save_image(self.path("n.tiff"), data, 64, 64, 1, compression="none")
        self.assertLess(os.path.getsize(self.path("d.tiff")), os.path.getsize(self.path("n.tiff")))

    def test_hdr_round_trip(self):
        values = [0.5, 0.25, 8.0] * 12
        data = struct.pack("<36f", *values)
        save_image(self.path("a.hdr"), data, 4, 3, 3, sample="f32")
        desc, back = load_image_data(self.path("a.hdr"))
        self.assertEqual((desc.width, desc.height, desc.channels, desc.sample), (4, 3, 3, "f32"))
        for a, b in zip(struct.unpack("<36f", back), values):
            self.assertAlmostEqual(a, b, delta=8.0 / 128)
        with self.assertRaises(ValueError):
            save_image(self.path("b.hdr"), struct.pack("<48f", *([1.0] * 48)), 4, 3, 4, sample="f32")

    def test_errors(self):
        with self.assertRaises(OSError):
            load_image_data(self.path("missing.png"))
        with self.assertRaises(ValueError):
            save_image(self.path("f.png"), b"\0" * 16, 2, 2, 1, sample="f32")
        with self.assertRaises(ValueError):
            save_image(self.path("f.png"), b"\0" * 4, 2, 2, 1, sample="f64")

    def test_texture_round_trip(self):
        w, h = 33, 5
        data = bytes(i * 37 % 251 for i in range(w * h * 4))
        texture = Texture2D(w, h, R8G8B8A8_UNORM)
        staging = Buffer(texture.size, HEAP_UPLOAD)
        staging.upload2d(data, texture.row_pitch, w, h, 4)
        staging.copy_to(texture)
        save_texture(self.path("t.png"), texture)
        self.assertEqual(load_image_data(self.path("t.png"))[1], data)
        back = load_texture(self.path("t.png"))
        self.assertEqual((back.width, back.height), (w, h))
        save_binary(self.path("t.bin"), back)
        with open(self.path("t.bin"), "rb") as f:
            self.assertEqual(f.read(), data)

    def test_texture_files(self):
        from compushady import Texture1D, Texture3D
        from compushady.formats import BC1_UNORM, R8_UNORM, R8G8B8A8_UNORM_SRGB
        from compushady.utils import TextureFile, load_texture_file

        def fill(file):
            for mip in range(file.mips):
                for layer in range(file.layers):
                    size = len(file.subresource(mip, layer))
                    file.set_subresource(bytes((i * 7 + mip * 31 + layer * 101 + 1) % 256 for i in range(size)), mip, layer)
            return file

        def same(a, b):
            self.assertEqual(
                (a.dimension, a.format, a.width, a.height, a.depth, a.layers, a.mips, a.cube),
                (b.dimension, b.format, b.width, b.height, b.depth, b.layers, b.mips, b.cube),
            )
            for mip in range(a.mips):
                for layer in range(a.layers):
                    self.assertEqual(a.subresource(mip, layer), b.subresource(mip, layer))

        array = fill(TextureFile(20, 12, R8G8B8A8_UNORM, layers=3, mips=4))
        self.assertEqual((array.dimension, array.mip_size(3), len(array.subresource(3, 2))), (2, (2, 1, 1), 8))
        cube = fill(TextureFile(8, 8, R8G8B8A8_UNORM, layers=6, mips=2, cube=True))
        volume = fill(TextureFile(6, 4, R8_UNORM, depth=5, mips=3))
        line = fill(TextureFile(7, format=R32_FLOAT, dimension=1))
        blocks = fill(TextureFile(12, 8, BC1_UNORM, mips=4))
        self.assertEqual((volume.dimension, len(volume.subresource()), len(blocks.subresource())), (3, 120, 48))
        for ext in ("dds", "ktx2"):
            for name, file, cls in (("array", array, Texture2D), ("cube", cube, Texture2D), ("volume", volume, Texture3D), ("line", line, Texture1D)):
                path = self.path("{0}.{1}".format(name, ext))
                file.save(path)
                same(load_texture_file(path), file)
                with open(path, "rb") as f:
                    same(TextureFile.decode(f.read()), file)
                # through a texture and back
                texture = load_texture(path)
                self.assertIs(type(texture), cls)
                self.assertEqual((texture.format, texture.width, texture.mips), (file.format, file.width, file.mips))
                if cls is not Texture3D:
                    self.assertEqual(texture.slices, file.layers)
                out = self.path("out_{0}.{1}".format(name, ext))
                save_texture(out, texture, cube=file.cube)
                same(load_texture_file(out), file)
                save_texture(self.path("named.bin"), file.to_texture(), encoding=ext, cube=file.cube)
                same(load_texture_file(self.path("named.bin")), file)
            # compressed blocks never touch the GPU here: not every device has BC
            blocks.save(self.path("named.bin"), encoding=ext)
            same(load_texture_file(self.path("named.bin")), blocks)
        srgb = load_texture(self.path("array.dds"), format=R8G8B8A8_UNORM_SRGB)
        self.assertEqual(srgb.format, R8G8B8A8_UNORM_SRGB)
        # the first image of a texture file is an image too
        desc, pixels = load_image_data(self.path("array.ktx2"))
        self.assertEqual((desc.width, desc.height, desc.channels), (20, 12, 4))
        self.assertEqual(pixels, array.subresource())
        with self.assertRaises(ValueError):
            load_texture(self.path("array.dds"), format=R8_UNORM)
        with self.assertRaises(ValueError):
            array.save(self.path("x.png"))
        with self.assertRaises(ValueError):
            array.save(self.path("x.dds"), encoding="png")
        with self.assertRaises(ValueError):
            array.set_subresource(bytes(7), 3, 0)
        with self.assertRaises(ValueError):
            array.subresource(4, 0)
        with self.assertRaises(ValueError):
            TextureFile(8, 4, R8G8B8A8_UNORM, layers=6, cube=True)
        with self.assertRaises(ValueError):
            save_texture(self.path("x.png"), load_texture(self.path("array.dds")), cube=True)
        with self.assertRaises(OSError):
            load_texture_file(self.path("missing.ktx2"))

    def test_loaded_textures_know_their_format(self):
        save_image(self.path("f.exr"), struct.pack("<16f", *range(16)), 2, 2, 4, sample="f32")
        texture = load_texture(self.path("f.exr"))
        self.assertIs(type(texture), Texture2D)
        self.assertEqual((texture.format, texture.width, texture.height), (compushady.formats.R32G32B32A32_FLOAT, 2, 2))

    def test_buffer_image_and_refusal(self):
        buffer = Buffer(256, HEAP_UPLOAD)
        buffer.upload(bytes(range(256)))
        save_buffer_image(self.path("b.tiff"), buffer, 4, 4, 1, sample="u32", offset=64)
        self.assertEqual(load_image_data(self.path("b.tiff"))[1], bytes(range(64, 128)))
        with self.assertRaises(ValueError):
            save_texture(self.path("r.png"), Texture2D(4, 4, R32_FLOAT))

    def test_mp4(self):
        with Mp4Writer(self.path("a.mp4"), 64, 64, fps=25) as mp4:
            mp4.write_frame(annexb(SPS, PPS, IDR))
            mp4.write_frame(annexb(P))
            self.assertEqual(mp4.frames, 2)
        self.assertEqual(mp4.frames, 2)  # still known after finish
        mp4.finish()  # idempotent
        with open(self.path("a.mp4"), "rb") as f:
            self.assertEqual(f.read(8)[4:], b"ftyp")
        with self.assertRaises(ValueError):
            Mp4Writer(self.path("b.mp4"), 64, 64).write_frame(annexb(P))

    @unittest.skipUnless(utils.HAS_UTILS_GAMEPAD, "built without gamepads")
    def test_gamepads(self):  # with whatever is plugged in, nothing included
        pads = utils.Gamepads()
        seen = set()
        for _ in range(20):
            pads.update()
            for e in pads.events:
                if e.kind == utils.GamepadEventKind.CONNECTED:
                    seen.add(e.pad)
            time.sleep(0.01)
        for pad in pads:
            self.assertIn(pad.id, seen)
            self.assertIs(pads.get(pad.id), pad)
            self.assertTrue(pad.connected)
            self.assertIsInstance(pad.name, str)
            self.assertIn(pad.button_down(utils.GamepadButton.SOUTH), (True, False))
            self.assertLessEqual(abs(pad.axis(utils.GamepadAxis.LEFT_X)), 1.0)
            x, y = pad.stick("left")
            self.assertLessEqual(x * x + y * y, 1.001)
            with self.assertRaises(ValueError):
                pad.stick("middle")
            if pad.rumble_supported:
                for _ in range(50):  # every frame, below what moves a motor
                    pad.rumble(0.01, 0.01, 0.1)
                pad.rumble(0.01, 0.0, float("inf"))
                pad.rumble(0.0, 0.0, 0.1)
            with self.assertRaises(ValueError):
                pad.rumble(0.0, 0.0, float("nan"))
        self.assertIsNone(pads.get(1000))
        self.assertIsNone(pads.get(True))
        self.assertIsNone(pads.get("1"))

    @unittest.skipUnless(utils.HAS_UTILS_GAMEPAD, "built without gamepads")
    def test_gamepads_freed_without_gc(self):  # no reference cycle: dropping it frees the native object
        import gc
        import weakref

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            pads = utils.Gamepads()
            pad = None
            for _ in range(25):
                pads.update()
                time.sleep(0.02)
            for pad in pads:
                pad.connected
            alive = weakref.ref(pads._handle)
            del pad
            del pads
            self.assertIsNone(alive())
        finally:
            if was_enabled:
                gc.enable()

    def test_gamepad_state(self):
        class Fake(object):
            _frame = 1

        pad = utils.Gamepad(Fake(), 0)
        pad._frame = 1  # the state below is this frame's
        pad._state = utils._GamepadState(1, 0b101, 0b1, 0b10, (ctypes.c_float * 6)(0.1, 0.1, 1.0, 1.0, 0.5, 0.0))
        self.assertTrue(pad.connected)
        self.assertTrue(pad.button_down(utils.GamepadButton.SOUTH) and pad.button_down(utils.GamepadButton.WEST))
        self.assertTrue(pad.pressed(0) and not pad.pressed(1) and pad.released(1) and not pad.released(99))
        self.assertEqual(pad.axis(utils.GamepadAxis.LEFT_TRIGGER), 0.5)
        self.assertEqual(pad.axis(99), 0.0)
        self.assertEqual(pad.stick("left"), (0.0, 0.0))  # inside the deadzone
        self.assertNotEqual(pad.stick("left", deadzone=0), (0.0, 0.0))
        x, y = pad.stick("right")
        self.assertAlmostEqual(x * x + y * y, 1.0, places=5)
        pad._state = utils._GamepadState(1, 0, 0, 0, (ctypes.c_float * 6)(0.0, -0.575, 0.0, 0.0, 0.0, 0.0))
        x, y = pad.stick("left")  # rescaled from the deadzone's edge: (0.575 - 0.15) / 0.85
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, -0.5, places=5)

    @unittest.skipUnless(utils.HAS_UTILS_HID, "built without HID")
    def test_hid(self):
        for info in utils.hid_devices():
            self.assertTrue(info.path)
            self.assertIsInstance(info.name, str)
        with self.assertRaises(OSError):
            utils.HidDevice("no/such/device")
        with self.assertRaises(ValueError):
            utils.HidDevice("a\0b")
        with self.assertRaises(OSError):
            utils.HidDevice(b"no/such/device")
        with self.assertRaises(TypeError):
            utils.HidDevice(5)
        closed = utils.HidDevice.__new__(utils.HidDevice)
        closed._handle = None
        for call in (closed.read, lambda: closed.write(b"\0"), lambda: closed.get_feature(0, 8), lambda: closed.read(0), lambda: closed.get_feature(0, -1)):
            with self.assertRaises(ValueError):
                call()

    def test_missing_native_groups(self):
        saved = utils.HAS_UTILS_IMAGE, utils.HAS_UTILS_WINDOW, utils.HAS_UTILS_GAMEPAD, utils.HAS_UTILS_HID
        try:
            utils.HAS_UTILS_GAMEPAD = utils.HAS_UTILS_HID = False
            with self.assertRaises(NotImplementedError):
                utils.Gamepads()
            with self.assertRaises(NotImplementedError):
                utils.hid_devices()
            with self.assertRaises(NotImplementedError):
                utils.HidDevice("x")
            utils.HAS_UTILS_WINDOW = False
            with self.assertRaises(NotImplementedError):
                App()
            utils.HAS_UTILS_IMAGE = False
            with self.assertRaises(NotImplementedError):
                Mp4Writer(self.path("c.mp4"), 64, 64)
            with self.assertRaises(NotImplementedError):
                load_image_data(self.path("missing.png"))
        finally:
            utils.HAS_UTILS_IMAGE, utils.HAS_UTILS_WINDOW, utils.HAS_UTILS_GAMEPAD, utils.HAS_UTILS_HID = saved

    def test_keys_and_events(self):
        self.assertEqual(Key.A, 4)
        self.assertEqual(Key.ESCAPE, 0x29)
        self.assertEqual(Key.SUPER_RIGHT, 0xE7)
        self.assertEqual(EventKind.MOUSE_LEFT, 14)
        if utils.EVENT_DTYPE is not None:
            self.assertEqual(utils.EVENT_DTYPE.itemsize, 32)

    @unittest.skipUnless(os.environ.get("COMPUSHADY_TEST_WINDOWS") == "1", "needs a display: COMPUSHADY_TEST_WINDOWS=1")
    def test_two_windows(self):
        app = App()
        a = app.create_window(title="a", width=128, height=96)
        b = app.create_window(title="b", width=128, height=96)
        texture = Texture2D(128, 96, compushady.formats.B8G8R8A8_UNORM)
        for _ in range(10):
            self.assertTrue(app.poll())
            a.present(texture)
            b.present(texture)
            self.assertEqual(len(app.events_buffer), 32 * len(app.events))
            self.assertFalse(a.input.key_down(Key.A))
        self.assertEqual(a.size, (128, 96))
        a.close()
        self.assertTrue(app.poll())
        self.assertFalse(a.is_open)
        b.close()
        self.assertFalse(app.poll())

    _COLOUR_SCRIPT = """
import compushady
from compushady import Texture2D, formats
from compushady.utils import App

def raises(kind, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except kind:
        return
    raise AssertionError("expected {0}".format(kind.__name__))

app = App()
raises(ValueError, app.create_window, color_space="rec709")
window = app.create_window(title="sdr", width=128, height=96, color_space="srgb")
assert app.poll()
pairs = window.surface_formats()
assert (formats.B8G8R8A8_UNORM, "srgb") in pairs, pairs
assert (window.format, window.color_space) == (formats.B8G8R8A8_UNORM, "srgb")
info = window.display_info()
assert isinstance(info, compushady.DisplayInfo) and isinstance(info.hdr, bool)
assert "hdr=" in repr(info)
# metadata describes HDR content only
raises(NotImplementedError, window.set_hdr_metadata)
window.present(Texture2D(128, 96, formats.B8G8R8A8_UNORM))
# a pair the display does not list is refused, never replaced
assert (formats.R8G8B8A8_UNORM, "hdr10") not in pairs
raises(NotImplementedError, app.create_window, format=formats.R8G8B8A8_UNORM, color_space="hdr10")
tried = []
for format, space in pairs:
    if space == "srgb":
        continue
    hdr = app.create_window(title=space, width=128, height=96, format=format, color_space=space)
    assert app.poll()
    assert (hdr.format, hdr.color_space) == (format, space)
    try:
        hdr.set_hdr_metadata(max_content_light_level=600.0)
    except NotImplementedError:
        # wgpu sends none, and Vulkan needs VK_EXT_hdr_metadata
        pass
    raises(ValueError, hdr.set_hdr_metadata, red=(2.0, 0.0))
    hdr.present(Texture2D(128, 96, format))
    # nothing is tone mapped: another format is refused
    raises(ValueError, hdr.present, Texture2D(128, 96, formats.B8G8R8A8_UNORM))
    hdr.close()
    tried.append(space)
print("colour spaces ok", tried)
"""

    @unittest.skipUnless(os.environ.get("COMPUSHADY_TEST_WINDOWS") == "1", "needs a display: COMPUSHADY_TEST_WINDOWS=1")
    def test_window_colour_spaces(self):
        # One App per process: run in a fresh interpreter.
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._COLOUR_SCRIPT], universal_newlines=True)
        self.assertIn("colour spaces ok", out)
        print(out.strip())

    _ACQUIRE_SCRIPT = """
import struct
import compushady
from compushady import Buffer, CommandList, HEAP_READBACK, formats
from compushady.utils import App

app = App()
window = app.create_window(title="acquire", width=128, height=96)
assert app.poll()
try:
    first = window.acquire()
except NotImplementedError as e:
    print("acquire unsupported", e)
    raise SystemExit(0)
assert window.acquire() is first
seen = []
for i in range(8):
    assert app.poll()
    texture = window.acquire()
    if texture not in seen:
        seen.append(texture)
    readback = Buffer(texture.row_pitch * texture.height, HEAP_READBACK)
    colour = (float(i % 2), 0.5, 0.0, 1.0)
    command_list = CommandList()
    command_list.begin_render([(texture, colour)])
    command_list.end_render()
    command_list.copy(texture, readback)
    fence = command_list.submit()
    window.present_acquired()
    fence.wait()
    b, g, r, a = struct.unpack_from("4B", readback.readback(4))
    assert (r, g, a) == ((i % 2) * 255, 128, 255) or (r, g, a) == ((i % 2) * 255, 127, 255), (i, b, g, r, a)
print("acquire ok", len(seen), "textures", window.out_of_date)
"""

    @unittest.skipUnless(os.environ.get("COMPUSHADY_TEST_WINDOWS") == "1", "needs a display: COMPUSHADY_TEST_WINDOWS=1")
    def test_window_acquire(self):
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._ACQUIRE_SCRIPT], universal_newlines=True)
        self.assertTrue("acquire ok" in out or "acquire unsupported" in out, out)
        print(out.strip())

    _PRESENT_SCRIPT = """
import time
import compushady
from compushady import Texture2D, formats
from compushady.utils import App

def raises(kind, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except kind:
        return
    raise AssertionError("expected {0}".format(kind.__name__))

def rate(window, frames):
    texture = Texture2D(128, 96, formats.B8G8R8A8_UNORM)
    for _ in range(5):
        assert app.poll()
        window.present(texture)
    start = time.time()
    for _ in range(frames):
        assert app.poll()
        window.present(texture)
    return frames / (time.time() - start)

app = App()
raises(ValueError, app.create_window, present_mode="fast")
raises(ValueError, compushady.Swapchain, 0, formats.B8G8R8A8_UNORM, present_mode="fast")
window = app.create_window(title="vsync", width=128, height=96)
assert app.poll()
assert window.present_mode == "vsync"
modes = window.surface_present_modes()
assert "vsync" in modes and set(modes) <= {"vsync", "immediate", "mailbox"}, modes
rates = {"vsync": rate(window, 30)}
window.close()
for mode in ("immediate", "mailbox"):
    if mode not in modes:
        # refused, never replaced
        raises(NotImplementedError, app.create_window, present_mode=mode)
        continue
    window = app.create_window(title=mode, width=128, height=96, present_mode=mode)
    assert app.poll()
    assert window.present_mode == mode
    rates[mode] = rate(window, 200)
    window.close()
print("present modes ok", modes, " ".join("{0}={1:.0f}/s".format(m, r) for m, r in sorted(rates.items())))
"""

    _PACING_SCRIPT = """
import compushady, time
from compushady import Texture2D, formats
from compushady.utils import App

def raises(exception, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exception:
        return
    raise AssertionError("{0} not raised".format(exception.__name__))

app = App()
raises(ValueError, app.create_window, frame_latency=0)
raises(ValueError, app.create_window, frame_latency=17)
texture = Texture2D(64, 64, formats.B8G8R8A8_UNORM)
plain = app.create_window(title="plain", width=128, height=96)
assert app.poll()
raises(ValueError, plain.wait_frame, 0)
plain.present(texture)
plain.close()
if compushady.get_current_device().has_frame_pacing:
    window = app.create_window(title="paced", width=128, height=96, frame_latency=1)
    late = 0
    for _ in range(30):
        assert app.poll()
        late += not window.wait_frame(1.0)
        window.present(texture)
    assert late < 8, late
    window.close()
else:
    raises(NotImplementedError, app.create_window, frame_latency=1)
print("frame pacing ok", compushady.get_current_device().has_frame_pacing)
"""

    @unittest.skipUnless(os.environ.get("COMPUSHADY_TEST_WINDOWS") == "1", "needs a display: COMPUSHADY_TEST_WINDOWS=1")
    def test_window_frame_pacing(self):
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._PACING_SCRIPT], universal_newlines=True)
        self.assertIn("frame pacing ok", out)
        print(out.strip())

    @unittest.skipUnless(os.environ.get("COMPUSHADY_TEST_WINDOWS") == "1", "needs a display: COMPUSHADY_TEST_WINDOWS=1")
    def test_window_present_modes(self):
        # One App per process: run in a fresh interpreter.
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._PRESENT_SCRIPT], universal_newlines=True)
        self.assertIn("present modes ok", out)
        print(out.strip())

    _RUN_SCRIPT = """
import compushady
from compushady import Texture2D
from compushady.formats import B8G8R8A8_UNORM
from compushady.utils import App

app = App()
window = app.create_window(title="run", width=128, height=96)
texture = Texture2D(128, 96, B8G8R8A8_UNORM)
frames = []

def frame(app):
    frames.append(len(app.events))
    window.present(texture)
    if len(frames) == 5:
        raise ValueError("stop at 5")

try:
    app.run(frame)
except ValueError as e:
    print("raised", e, len(frames))
try:
    app.run(frame)
except Exception as e:
    print("again", type(e).__name__, e)
"""

    @unittest.skipUnless(os.environ.get("COMPUSHADY_TEST_WINDOWS") == "1", "needs a display: COMPUSHADY_TEST_WINDOWS=1")
    def test_run(self):
        # One App per process: run in a fresh interpreter.
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._RUN_SCRIPT], universal_newlines=True)
        self.assertIn("raised stop at 5 5", out)
        self.assertIn("again ValueError the app has already run", out)


    _WAKER_SCRIPT = """
import threading, time
from compushady.utils import App, EventKind
try:
    app = App()
except Exception as e:
    print("no app", e)
    raise SystemExit(0)
while app.wait(0.05) and app.events:
    pass
waker = app.waker()
t = threading.Thread(target=lambda: (time.sleep(0.2), waker.wake()))
start = time.time()
t.start()
woke = False
while time.time() - start < 10 and not woke:
    app.wait()
    woke = any(e.kind == EventKind.WAKE for e in app.events)
t.join()
print("woke", woke, round(time.time() - start, 2))
del app
import gc
gc.collect()
print("after", waker.wake())
"""

    def test_waker(self):
        # One App per process, no window: run in a fresh interpreter.
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._WAKER_SCRIPT], universal_newlines=True)
        if out.startswith("no app"):
            self.skipTest(out.strip())
        self.assertIn("woke True", out)
        self.assertIn("after False", out)


    _FEATURES_SCRIPT = """
import os
from compushady.utils import App
try:
    app = App()
except Exception as e:
    print("no app", e)
    raise SystemExit(0)
w = app.create_window(title="hidden", width=64, height=64, visible=False)
for name in ("default", "pointer", "text", "move", "crosshair", "wait", "not-allowed", "ew-resize", "nwse-resize"):
    w.set_cursor(name)
try:
    w.set_cursor("no-such-cursor")
except ValueError:
    print("bad cursor refused")
w.set_icon(bytes(range(256)) * 16, 32, 32)
try:
    w.set_icon(b"1234", 32, 32)
except ValueError:
    print("bad icon refused")
w.set_icon(None)
w.set_theme("dark")
print("dark", w.theme)
w.set_theme("light")
print("light", w.theme)
w.set_theme(None)
if os.environ.get("COMPUSHADY_TEST_CLIPBOARD") == "1":
    before = app.clipboard_text
    app.clipboard_text = u"compushady \u00e8 clipboard"
    print("clipboard", app.clipboard_text == u"compushady \u00e8 clipboard")
    if before is not None:
        app.clipboard_text = before
w.close()
app.poll()
print("done")
"""

    def test_window_features(self):
        # One App per process: a hidden window in a fresh interpreter.
        import subprocess
        import sys

        out = subprocess.check_output([sys.executable, "-c", self._FEATURES_SCRIPT], universal_newlines=True)
        if out.startswith("no app"):
            self.skipTest(out.strip())
        for line in ("bad cursor refused", "bad icon refused", "dark dark", "light light", "done"):
            self.assertIn(line, out)
        if os.environ.get("COMPUSHADY_TEST_CLIPBOARD") == "1":
            self.assertIn("clipboard True", out)


if __name__ == "__main__":
    unittest.main()
