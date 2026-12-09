"""Four windows from one App, each with its own animated fractal (Mandelbrot, Julia, Burning
Ship, Newton), driven by App.run: the animation keeps going while a window is dragged or
resized. Left-click a window for a random palette; Escape closes the focused window; the
program ends when all four are closed.

    python utils_fractals.py [--poll] [--frames N]

--poll drives the same frame with a ``while app.poll()`` loop instead, for comparison: there a
drag (Windows, macOS) freezes every window until the mouse is released.
"""
import os
import random
import struct
import sys
import time

import compushady
from compushady import Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl
from compushady.utils import App, EventKind, Key, MouseButton

NAMES = ["Mandelbrot", "Julia", "Burning Ship", "Newton"]
CLASSIC = (1.0, (0.0, 0.33, 0.67), 0.0)  # frequency, phase, offset


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class View(object):
    def __init__(self, window, kind):
        self.window = window
        self.kind = kind
        self.palette = CLASSIC
        self.target = None
        self.compute = None


class Demo(object):
    def __init__(self, app, shader, max_frames):
        self.app = app
        self.shader = shader
        self.views = [View(app.create_window(title="{0} (click: new colours)".format(name), width=560, height=400, format=R8G8B8A8_UNORM), kind) for kind, name in enumerate(NAMES)]
        self.start = time.time()
        self.frames = 0
        self.max_frames = max_frames
        self.report = time.time()
        self.report_frames = 0

    def frame(self, app):
        for e in app.events:
            if e.kind == EventKind.MOUSE_BUTTON and e.flags & 1 and e.code == MouseButton.LEFT:
                for v in self.views:
                    if v.window.id == e.window:
                        v.palette = (random.uniform(0.5, 2.0), (random.random(), random.random(), random.random()), random.random())
                        print("{0}: new palette".format(NAMES[v.kind]))
        for w in app.windows:
            if w.input.focused and w.input.key_pressed(Key.ESCAPE):
                w.close()

        now = time.time() - self.start
        for v in self.views:
            if not v.window.is_open:
                continue
            width, height = v.window.size
            if width == 0 or height == 0:  # minimised
                continue
            if v.target is None or (v.target.width, v.target.height) != (width, height):
                v.target = Texture2D(width, height, R8G8B8A8_UNORM)
                v.compute = Compute(self.shader, uav=[v.target], push_size=32)
            frequency, phase, offset = v.palette
            push = struct.pack("ffIfffff", now, width / height, v.kind, frequency, phase[0], phase[1], phase[2], offset)
            v.compute.dispatch((width + 7) // 8, (height + 7) // 8, 1, push)
            v.window.present(v.target)

        self.frames += 1
        self.report_frames += 1
        elapsed = time.time() - self.report
        if elapsed >= 1.0:
            print("{0:.1f} fps".format(self.report_frames / elapsed))
            sys.stdout.flush()
            self.report = time.time()
            self.report_frames = 0
        if self.max_frames is not None and self.frames >= self.max_frames:
            print("{0} frames".format(self.frames))
            app.exit()


def main():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fractals.hlsl")) as f:
        shader = hlsl.compile(f.read())
    print("{0} on {1}".format(compushady.get_backend().name, compushady.get_current_device().name))
    app = App()
    frames = option("--frames")
    demo = Demo(app, shader, int(frames) if frames else None)
    if "--poll" in sys.argv:
        while app.poll():
            demo.frame(app)
    else:
        app.run(demo.frame)


if __name__ == "__main__":
    main()
