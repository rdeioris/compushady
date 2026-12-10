"""An HDR test card in a window: an SDR grey ramp, patches of known luminance (80 to 4000 nits),
colour bars at 1000 nits and a pulsing highlight. On an SDR swapchain everything above SDR white
clips, so the patches from 200 nits up all look the same; on an HDR one they step up in brightness
until the display's peak.

    python hdr.py [--space scrgb|hdr10|srgb] [--frames N]

Without --space the first HDR colour space the window's display lists is used, scRGB before
HDR10, and sRGB when it lists none (on Windows: switch HDR on in the display settings). Escape
closes the window.

The shader works in nits and encodes them for the colour space itself: compushady does no tone
mapping.
"""
import os
import struct
import sys
import time

import compushady
from compushady import Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM, R10G10B10A2_UNORM, R16G16B16A16_FLOAT
from compushady.shaders import hlsl
from compushady.utils import App, Key

# colour space: (window format, SPIR-V image format, mode in the shader)
SPACES = {
    "scrgb": (R16G16B16A16_FLOAT, "rgba16f", 1),
    "hdr10": (R10G10B10A2_UNORM, "rgb10_a2", 2),
    "srgb": (R8G8B8A8_UNORM, "rgba8", 0),
}


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    print("{0} on {1}".format(compushady.get_backend().name, compushady.get_current_device().name))
    app = App()
    # A first window, to ask what its display takes.
    probe = app.create_window(title="hdr", width=960, height=540, format=R8G8B8A8_UNORM, visible=False)
    pairs = probe.surface_formats()
    names = dict((value, name) for name, value in vars(compushady.formats).items() if isinstance(value, int) and name.isupper())
    print("the display takes: " + ", ".join("{0} {1}".format(names.get(f, f), s) for f, s in pairs))
    probe.close()

    space = option("--space")
    if space is None:
        space = next((s for s in ("scrgb", "hdr10") if (SPACES[s][0], s) in pairs), "srgb")
    if space not in SPACES:
        sys.exit("--space is scrgb, hdr10 or srgb")
    format, image_format, mode = SPACES[space]
    try:
        window = app.create_window(title="compushady HDR ({0})".format(space), width=960, height=540, format=format, color_space=space)
    except NotImplementedError as e:
        sys.exit("no {0} swapchain here: {1}".format(space, e))

    info = window.display_info()
    print("swapchain: {0} {1}".format(names.get(window.format, window.format), window.color_space))
    print("display: {0}".format(info))
    sdr_white = info.sdr_white or 80.0
    peak = info.max_luminance or 1000.0

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdr.hlsl")) as f:
        shader = hlsl.compile(f.read().replace("IMAGE_FORMAT", image_format))
    state = {"target": None, "compute": None, "frames": 0}
    start = time.time()
    max_frames = option("--frames")

    def frame(app):
        if not window.is_open:
            return
        if window.input.focused and window.input.key_pressed(Key.ESCAPE):
            window.close()
            return
        width, height = window.size
        if width == 0 or height == 0:  # minimised
            return
        target = state["target"]
        if target is None or (target.width, target.height) != (width, height):
            state["target"] = Texture2D(width, height, format)
            state["compute"] = Compute(shader, uav=[state["target"]], push_size=16)
            if space != "srgb":
                # the swapchain was rebuilt with the window: describe the content again
                try:
                    window.set_hdr_metadata(max_mastering_luminance=peak, max_content_light_level=min(peak, 4000.0), max_frame_average_light_level=400.0)
                except NotImplementedError as e:
                    print("no HDR metadata: {0}".format(e))
        state["compute"].dispatch((width + 7) // 8, (height + 7) // 8, 1, struct.pack("fIff", time.time() - start, mode, sdr_white, peak))
        window.present(state["target"])
        state["frames"] += 1
        if max_frames is not None and state["frames"] >= int(max_frames):
            print("{0} frames".format(state["frames"]))
            app.exit()

    app.run(frame)


if __name__ == "__main__":
    main()
