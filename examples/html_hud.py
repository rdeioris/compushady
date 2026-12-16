"""An HTML and CSS HUD over a moving scene, in a window: pip install compushady[html].

The scene (a horizon) is drawn by a compute shader and the HUD over it in the same command
list. Click the warning line to acknowledge it; Escape closes the window.

    python html_hud.py [frames]
"""
import math
import struct
import sys
import time
from collections import deque

from compushady import CommandList, Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.html import Click, Cursor, HtmlView
from compushady.shaders import hlsl
from compushady.utils import App, EventKind, Key

PAGE = """<style>
html, body { margin: 0; color: #d8ffe0; font-family: sans-serif }
.panel { position: absolute; top: 24px; padding: 12px 16px; border-radius: 12px;
         background: rgba(10, 30, 20, 0.55); border: 2px solid rgba(120, 255, 160, 0.8) }
.value { font-size: 56px; line-height: 1 }
.bar { width: 300px; height: 14px; margin-top: 8px; border-radius: 7px; overflow: hidden;
       background: rgba(255, 255, 255, 0.12) }
#throttle { height: 100%; background: linear-gradient(90deg, #2fd36b, #e8d44a, #e2533a) }
#warning { margin-top: 6px; color: #ffb347; cursor: pointer }
</style>
<div class=panel style="left: 24px">AIRSPEED<div class=value id=speed>000</div></div>
<div class=panel style="right: 24px">THROTTLE<div class=bar><div id=throttle></div></div>
<div id=warning>CLICK TO ACKNOWLEDGE</div></div>"""

HORIZON = """
RWTexture2D<float4> target : register(u0);
struct Push { float pitch; float roll; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    float2 size;
    target.GetDimensions(size.x, size.y);
    float2 p = (tid.xy + 0.5 - size * 0.5) / size.y;
    float up = p.x * sin(push.roll) - p.y * cos(push.roll) + push.pitch;
    target[tid.xy] = float4(up > 0 ? lerp(float3(0.55, 0.70, 0.85), float3(0.10, 0.25, 0.50), saturate(up * 2))
                                   : lerp(float3(0.35, 0.38, 0.25), float3(0.12, 0.16, 0.10), saturate(-up * 2)), 1);
}
"""

# The keys a page uses that are not typed text, by their web names.
KEYS = {
    Key.TAB: "Tab", Key.ENTER: "Enter", Key.BACKSPACE: "Backspace", Key.DELETE: "Delete",
    Key.LEFT: "ArrowLeft", Key.RIGHT: "ArrowRight", Key.UP: "ArrowUp", Key.DOWN: "ArrowDown",
}


def forward(view, event, mouse):
    """Hand a window event to the page, which covers the window."""
    pressed = bool(event.flags & 1)
    if event.kind == EventKind.MOUSE_MOVE:
        view.pointer_move(event.x, event.y)
    elif event.kind == EventKind.MOUSE_BUTTON:
        (view.pointer_down if pressed else view.pointer_up)(event.x, event.y, event.code)
    elif event.kind == EventKind.WHEEL:
        view.wheel(mouse[0], mouse[1], event.x, event.y)
    elif event.kind == EventKind.KEY and event.code in KEYS:
        view.key(KEYS[event.code], pressed)
    elif event.kind == EventKind.TEXT and event.code >= 32 and event.code != 127:
        view.text_input(chr(event.code))


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else None
    app = App()
    window = app.create_window(title="compushady HTML HUD", width=1280, height=720, format=R8G8B8A8_UNORM)
    view = HtmlView(1280, 720)
    view.load_html(PAGE)
    speed, throttle, warning = view.query("#speed"), view.query("#throttle"), view.query("#warning")
    shader = hlsl.compile(HORIZON)
    target = horizon = None
    pending, start, shown, count = deque(), time.perf_counter(), None, 0
    while app.poll() and window.is_open and not window.input.key_pressed(Key.ESCAPE):
        width, height = window.size
        if not width or not height:
            time.sleep(0.01)
            continue
        if target is None or (target.width, target.height) != (width, height):
            target = Texture2D(width, height, R8G8B8A8_UNORM)
            horizon = Compute(shader, uav=[target], push_size=8)
            view.resize(width, height, height / 720.0)

        # Input and values first, then update, then draw.
        for event in app.events:
            forward(view, event, window.input.mouse_position or (0, 0))
        for event in view.poll_events():
            if isinstance(event, Click) and event.id == "warning":
                view.set_text(warning, "ACKNOWLEDGED")
            elif isinstance(event, Cursor):
                window.set_cursor_visible(event.name is not None)
                window.set_cursor(event.name or "default")
        now = time.perf_counter() - start
        tick = int(now * 30)
        if tick != shown:  # the values change 30 times a second, whatever the display's rate
            shown = tick
            view.set_text(speed, "{0:03}".format(300 + int(40 * math.sin(now))))
            view.set_style(throttle, "width", "{0}%".format(int(50 + 45 * math.sin(now * 0.7))))
        view.update()

        while len(pending) >= 2:
            pending.popleft().wait()
        commands = CommandList()
        commands.dispatch(horizon, (width + 7) // 8, (height + 7) // 8, 1, push=struct.pack("<2f", 0.15 * math.sin(now * 0.5), 0.4 * math.sin(now * 0.3)))
        view.draw(commands, target)
        pending.append(commands.submit())
        window.present(target)
        count += 1
        if count == frames:
            break
    print("{0} frames in {1:.1f} s".format(count, time.perf_counter() - start))


if __name__ == "__main__":
    main()
