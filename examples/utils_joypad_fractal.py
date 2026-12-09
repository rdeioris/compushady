"""Fly through the Mandelbrot set with a joypad, and steer its Julia set at the same time.

The window is split: on the left the Mandelbrot set you pan and zoom, with a ring marking the
point c; on the right the Julia set of that c. Moving c across the Mandelbrot set reshapes the
Julia set live, and the pad rumbles while c is inside the set (where its Julia set is connected).

    python utils_joypad_fractal.py [--frames N]

Joypad                                      Keyboard (always, and without a pad)
  left stick       pan                         W A S D
  RT / LT          zoom in / out               E / Q
  right stick      move c                      arrow keys
  A                random palette              Space
  B                reset the view              R
  LB / RB          fewer / more iterations     1 / 2
  Back             quit                        Escape
"""
import math
import random
import struct
import sys
import time

import compushady
from compushady import Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl
from compushady.utils import App, GamepadAxis, GamepadButton, GamepadEventKind, Gamepads, Key

SHADER = """
struct Params
{
    float2 center;     // Mandelbrot view
    float scale;
    float aspect;      // of one half
    float2 c;          // Julia constant, also the ring on the Mandelbrot side
    float time;
    uint iterations;
    float3 phase;
    float frequency;
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
[[vk::image_format("rgba8")]] RWTexture2D<float4> target : register(u0);

float3 palette(float t)
{
    return 0.5 + 0.5 * cos(6.28318 * (params.phase + t * params.frequency));
}

// Smooth escape count of z -> z^2 + c, or -1 inside.
float escape(float2 z, float2 c)
{
    uint i = 0;
    for (; i < params.iterations && dot(z, z) < 256.0; i++)
        z = float2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
    if (i == params.iterations)
        return -1;
    return i + 1 - log2(log2(dot(z, z)) * 0.5);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;
    uint half_width = width / 2;
    bool julia = tid.x >= half_width;
    float2 local = float2(julia ? tid.x - half_width : tid.x, tid.y);
    float2 uv = (local / float2(half_width, height) - 0.5) * 2.0;
    uv.x *= params.aspect;
    uv.y = -uv.y;

    float3 color;
    if (julia)
    {
        float n = escape(uv * 1.6, params.c);
        color = n < 0 ? float3(0.02, 0.02, 0.05) : palette(n / 32.0 + params.time * 0.05);
    }
    else
    {
        float2 p = params.center + uv * params.scale;
        float n = escape(float2(0, 0), p);
        color = n < 0 ? float3(0, 0, 0) : palette(n / 48.0 + params.time * 0.05);
        // The ring around c, a fixed size on screen.
        float d = length(p - params.c) / params.scale;
        float ring = smoothstep(0.035, 0.03, abs(d - 0.05));
        color = lerp(color, float3(1, 1, 1), ring);
    }
    // A thin divider between the halves.
    if (tid.x == half_width || tid.x + 1 == half_width)
        color = float3(0.3, 0.3, 0.3);
    target[tid.xy] = float4(color, 1);
}
"""


class Pad(object):
    """The joypad in use: one that rumbles if there is a choice (a wheel is a pad too), or the
    last one a button was pressed on. All zero when there is none."""

    BUTTONS = {
        "back": GamepadButton.SELECT,
        "lb": GamepadButton.LEFT_BUMPER,
        "rb": GamepadButton.RIGHT_BUMPER,
        "a": GamepadButton.SOUTH,
        "b": GamepadButton.EAST,
    }

    def __init__(self):
        try:
            self.pads = Gamepads()
        except NotImplementedError:  # a compushady built without gamepads
            self.pads = None
        except Exception as e:  # the backend failed: keyboard only
            print("gamepads unavailable ({0}): keyboard only".format(e))
            self.pads = None
        self.pad = None
        self.lx = self.ly = self.rx = self.ry = self.lt = self.rt = 0.0
        self.strength = 0.0
        self.refresh = 0.0

    def update(self):
        if self.pads is None:
            return
        self.pads.update()
        for e in self.pads.events:
            pad = self.pads.get(e.pad)
            if pad is None:
                continue
            if e.kind == GamepadEventKind.CONNECTED:
                print("joypad connected: {0}".format(pad.name))
                if self.pad is None or (pad.rumble_supported and not self.pad.rumble_supported):
                    self.pad = pad
            elif e.kind == GamepadEventKind.DISCONNECTED:
                print("joypad disconnected: {0}".format(pad.name))
            elif e.kind == GamepadEventKind.BUTTON and e.flags:
                self.pad = pad
        if self.pad is not None and not self.pad.connected:
            self.pad = next(iter(self.pads), None)
        pad = self.pad
        if pad is None:
            self.lx = self.ly = self.rx = self.ry = self.lt = self.rt = 0.0
            return
        self.lx, self.ly = pad.stick("left")
        self.rx, self.ry = pad.stick("right")
        self.lt, self.rt = pad.axis(GamepadAxis.LEFT_TRIGGER), pad.axis(GamepadAxis.RIGHT_TRIGGER)

    def pressed(self, name):
        return self.pad is not None and self.pad.pressed(Pad.BUTTONS[name])

    def rumble(self, strength):
        """Rumble until told otherwise: renewed before it runs out."""
        pad = self.pad
        if pad is None or not pad.connected or not pad.rumble_supported:
            return
        now = time.time()
        if strength == self.strength and (strength == 0 or now < self.refresh):
            return
        self.strength = strength
        self.refresh = now + 0.4
        pad.rumble(strength, strength / 2, 0.5)


def inside_mandelbrot(c, iterations=200):
    """True when z -> z^2 + c stays bounded: c is in the set and its Julia set is connected."""
    z = 0j
    for _ in range(iterations):
        z = z * z + c
        if z.real * z.real + z.imag * z.imag > 4.0:
            return False
    return True


class Explorer(object):
    HOME = (-0.6, 0.0, 1.4)  # center x, y and scale of the Mandelbrot view

    def __init__(self, app, shader):
        self.window = app.create_window(title="Mandelbrot | Julia (joypad or keyboard)", width=1280, height=560, format=R8G8B8A8_UNORM)
        self.shader = shader
        self.pad = Pad()
        self.target = self.compute = None
        self.cx, self.cy, self.scale = Explorer.HOME
        self.c = complex(-0.8, 0.156)
        self.iterations = 256
        self.palette = (1.0, (0.0, 0.33, 0.67))
        self.start = self.last = time.time()
        self.was_inside = None
        self.frames = 0
        self.max_frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else None

    def frame(self, app):
        now = time.time()
        dt = min(now - self.last, 0.1)
        self.last = now
        pad, keys = self.pad, self.window.input
        pad.update()

        def key(k):
            return 1.0 if keys.key_down(k) else 0.0

        if pad.pressed("back") or keys.key_pressed(Key.ESCAPE):
            pad.rumble(0)
            app.exit()
            return
        # Pan (screen-relative, so speed follows the zoom), zoom, move c.
        px = pad.lx + key(Key.D) - key(Key.A)
        py = pad.ly + key(Key.W) - key(Key.S)
        self.cx += px * self.scale * 1.2 * dt
        self.cy += py * self.scale * 1.2 * dt
        zoom = pad.rt - pad.lt + key(Key.E) - key(Key.Q)
        self.scale = min(4.0, max(2e-5, self.scale * math.exp(-zoom * 1.5 * dt)))
        cx = pad.rx + key(Key.RIGHT) - key(Key.LEFT)
        cy = pad.ry + key(Key.UP) - key(Key.DOWN)
        self.c += complex(cx, cy) * self.scale * 0.5 * dt
        if pad.pressed("a") or keys.key_pressed(Key.SPACE):
            self.palette = (random.uniform(0.5, 2.0), (random.random(), random.random(), random.random()))
        if pad.pressed("b") or keys.key_pressed(Key.R):
            self.cx, self.cy, self.scale = Explorer.HOME
        if pad.pressed("lb") or keys.key_pressed(Key.DIGIT1):
            self.iterations = max(32, self.iterations // 2)
        if pad.pressed("rb") or keys.key_pressed(Key.DIGIT2):
            self.iterations = min(4096, self.iterations * 2)

        inside = inside_mandelbrot(self.c)
        pad.rumble(0.35 if inside else 0.0)
        if inside != self.was_inside:
            self.was_inside = inside
            self.window.set_title("Mandelbrot | Julia  c = {0:+.4f}{1:+.4f}i  {2}  ({3} iterations)".format(self.c.real, self.c.imag, "connected" if inside else "dust", self.iterations))

        width, height = self.window.size
        if width < 2 or height == 0:  # minimised
            return
        if self.target is None or (self.target.width, self.target.height) != (width, height):
            self.target = Texture2D(width, height, R8G8B8A8_UNORM)
            self.compute = Compute(self.shader, uav=[self.target], push_size=48)
        frequency, phase = self.palette
        # Params: center, scale, aspect, c, time, iterations, phase, frequency (48 bytes).
        push = struct.pack("fffffffIffff", self.cx, self.cy, self.scale, (width / 2) / height, self.c.real, self.c.imag, now - self.start, self.iterations, phase[0], phase[1], phase[2], frequency)
        self.compute.dispatch((width + 7) // 8, (height + 7) // 8, 1, push)
        self.window.present(self.target)
        self.frames += 1
        if self.max_frames is not None and self.frames >= self.max_frames:
            print("{0} frames".format(self.frames))
            pad.rumble(0)
            app.exit()


def main():
    shader = hlsl.compile(SHADER)
    print("{0} on {1}".format(compushady.get_backend().name, compushady.get_current_device().name))
    app = App()
    explorer = Explorer(app, shader)
    if explorer.pad.pads is None:
        print("no gamepads: keyboard only")
    print(__doc__.split("\n\n")[-1])
    try:
        app.run(explorer.frame)
    finally:
        try:
            explorer.pad.rumble(0)
        except Exception as e:  # do not hide the error that got us here
            print("could not stop the rumble: {0}".format(e))
        time.sleep(0.1)  # the motors are driven by a thread, every 50 ms


if __name__ == "__main__":
    main()
