"""Virtual texturing: a 16384x16384 world (1 GB of texels) living in 32 MB of memory.

The world texture is *sparse*: it has no memory of its own. A heap of 512 tiles (64 KB each,
128x128 texels) backs whatever part of it the camera looks at, and the tiles are created on
demand by a compute shader (procedural terrain, expensive on purpose: you only pay for what you
see).

Every frame:

1. render (compute): for each pixel, sample the world texture where its tile is resident,
   otherwise fall back to a tiny always-resident preview (128x128, one texel per tile): blurry
   at first, sharp once streamed. Every pixel also writes the tile it wanted into a *feedback*
   buffer: the GPU tells the CPU what it needs, no guessing from the camera.
2. stream (CPU): read the feedback, pick the missing tiles closest to the view center, evict
   the least recently used tiles, and remap ALL of them in one batch:
   ``world.bind_tiles_submit([...])`` - one queue operation, no CPU wait, ordered before the
   next GPU work.
3. generate (compute): write the new tiles straight into the sparse texture (a UAV).

Controls: drag to pan, scroll to zoom, T tile overlay, F freeze streaming, R evict all,
A autopilot (on at start), Esc quit.

Run with ``--save`` to render 120 autopilot frames headless into ``virtual_texture.ppm``
(``--frames N`` for another count, ``--overlay`` to show the tiles).
Needs sparse textures (D3D12 or Vulkan).
"""
import math
import platform
import struct
import sys
import time
from array import array

import compushady
from compushady import (
    HEAP_DEFAULT,
    HEAP_READBACK,
    HEAP_UPLOAD,
    SAMPLER_ADDRESS_MODE_CLAMP,
    SAMPLER_FILTER_LINEAR,
    Buffer,
    Compute,
    Heap,
    Sampler,
    Texture2D,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

WIDTH, HEIGHT = 1280, 720
WORLD = 16384
POOL = 512  # physical tiles (64 KB each: 32 MB)
BUDGET = 48  # tiles generated per frame
MIN_ZOOM, MAX_ZOOM = 0.125, 2.0  # world texels per screen pixel

# ---------------------------------------------------------------------------------------------
# The world: domain-warped fractal terrain, shaded. Shared by the tile generator and the preview.

WORLD_HLSL = """
uint pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// integer lattice hash: no precision loss far from the origin
float hash(int2 i)
{
    return pcg(uint(i.x) + pcg(uint(i.y))) * (1.0 / 4294967295.0);
}

float noise(float2 p)
{
    float2 cell = floor(p);
    int2 i = int2(cell);
    float2 f = p - cell;
    float2 u = f * f * (3 - 2 * f);
    return lerp(lerp(hash(i), hash(i + int2(1, 0)), u.x), lerp(hash(i + int2(0, 1)), hash(i + int2(1, 1)), u.x), u.y);
}

float fbm(float2 p, int octaves)
{
    float value = 0;
    float amplitude = 0.5;
    for (int i = 0; i < octaves; i++)
    {
        value += amplitude * noise(p);
        p = float2(p.x * 1.6 - p.y * 1.2, p.x * 1.2 + p.y * 1.6) + 17.3;
        amplitude *= 0.5;
    }
    return value;
}

// p: world texel coordinates (0..WORLD)
float height_at(float2 p)
{
    float2 q = p / 1400.0;
    float2 warp = float2(fbm(q + 3.1, 5), fbm(q + 8.7, 5));
    float h = fbm(q + warp * 0.7, 10);
    // a continent: lower towards the borders of the world
    float2 c = p / WORLD_SIZE - 0.5;
    return h - dot(c, c) * 0.9;
}

float3 shade(float2 p)
{
    float h = height_at(p);
    float hx = height_at(p + float2(1.5, 0));
    float hy = height_at(p + float2(0, 1.5));
    float3 normal = normalize(float3((h - hx) * 220, (h - hy) * 220, 1));
    float light = saturate(dot(normal, normalize(float3(-0.6, -0.5, 0.65))));
    float sea = 0.42;
    float3 color;
    if (h < sea)
    {
        float depth = saturate((sea - h) * 6);
        color = lerp(float3(0.16, 0.55, 0.62), float3(0.02, 0.08, 0.25), depth);
        // waves near the coast
        color += 0.04 * sin(h * 900) * (1 - depth);
        return color;
    }
    float t = (h - sea) / (1 - sea);
    if (t < 0.03) color = float3(0.86, 0.80, 0.58);              // beach
    else if (t < 0.25) color = float3(0.30, 0.55, 0.20);         // grass
    else if (t < 0.45) color = float3(0.13, 0.36, 0.14);         // forest
    else if (t < 0.62) color = float3(0.42, 0.37, 0.32);         // rock
    else color = float3(0.95, 0.96, 0.98);                       // snow
    color *= 0.35 + 0.85 * light;
    // fields of detail only visible up close
    color *= 0.93 + 0.07 * noise(p * 0.35);
    // a faint survey grid every 1024 texels
    float2 g = abs(frac(p / 1024.0 + 0.5) - 0.5) * 1024.0;
    if (min(g.x, g.y) < 0.75) color = lerp(color, float3(1, 0.9, 0.5), 0.45);
    return color;
}
""".replace("WORLD_SIZE", "%d.0" % WORLD)

GENERATE = (
    WORLD_HLSL
    + """
struct Push { uint count; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<uint> tiles : register(t0);     // tile index (y * tiles_x + x) per new tile
RWTexture2D<float4> world : register(u0);        // the sparse texture

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint tile = tiles[id.z];
    uint2 texel = uint2(tile %% %d, tile / %d) * %d + id.xy;
    world[texel] = float4(shade(texel + 0.5), 1);
}
"""
)

PREVIEW = (
    WORLD_HLSL
    + """
RWTexture2D<float4> preview : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // one texel per tile: the average of 4x4 samples in it
    float3 color = 0;
    for (uint y = 0; y < 4; y++)
        for (uint x = 0; x < 4; x++)
            color += shade((id.xy + (float2(x, y) + 0.5) / 4) * %d);
    preview[id.xy] = float4(color / 16, 1);
}
"""
)

RENDER = """
struct Push { float2 center; float zoom; uint overlay; uint frame; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
Texture2D<float4> world : register(t0);
Texture2D<float4> preview : register(t1);
StructuredBuffer<uint> residency : register(t2);   // 1 if the tile is mapped and generated
RWTexture2D<float4> target : register(u0);
RWStructuredBuffer<uint> feedback : register(u1);  // tiles the frame wanted
SamplerState linear_clamp : register(s0);

static const uint TILES = %d;
static const float TILE = %d.0;
static const float WORLD_SIZE = %d.0;

bool resident(int2 tile)
{
    tile = clamp(tile, 0, int(TILES) - 1);
    return residency[tile.y * TILES + tile.x] != 0;
}

void want(int2 tile)
{
    tile = clamp(tile, 0, int(TILES) - 1);
    feedback[tile.y * TILES + tile.x] = push.frame;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    float2 pixel = id.xy + 0.5;
    float2 p = push.center + (pixel - float2(width, height) * 0.5) * push.zoom;   // world texels
    float3 color;
    bool inside = all(p >= 0) && all(p < WORLD_SIZE);
    if (inside)
    {
        // bilinear filtering touches the texels around p: their tiles must all be resident
        int2 t0 = int2(floor((p - 0.5) / TILE));
        int2 t1 = int2(floor((p + 0.5) / TILE));
        want(t0); want(t1); want(int2(t0.x, t1.y)); want(int2(t1.x, t0.y));
        bool sharp = resident(t0) && resident(t1) && resident(int2(t0.x, t1.y)) && resident(int2(t1.x, t0.y));
        float2 uv = p / WORLD_SIZE;
        if (sharp)
            color = world.SampleLevel(linear_clamp, uv, 0).rgb;
        else
            color = preview.SampleLevel(linear_clamp, uv, 0).rgb;
        if (push.overlay)
        {
            float2 inner = frac(p / TILE) * TILE;
            float border = min(min(inner.x, inner.y), min(TILE - inner.x, TILE - inner.y)) / push.zoom;
            if (border < 1.0)
                color = sharp ? float3(0.2, 1, 0.3) : float3(1, 0.25, 0.2);
            else if (!sharp)
                color = lerp(color, float3(1, 0.2, 0.1), 0.25);
        }
    }
    else
    {
        color = float3(0.05, 0.05, 0.07) + 0.02 * ((uint(pixel.x / 16) + uint(pixel.y / 16)) & 1);
    }

    // minimap: the whole world (preview), bright where resident, the view as a rectangle
    const float MAP = 256;
    float2 corner = float2(width - MAP - 16, 16);
    float2 m = pixel - corner;
    if (all(m >= 0) && all(m < MAP))
    {
        float2 uv = m / MAP;
        int2 tile = int2(uv * TILES);
        float3 map = preview.SampleLevel(linear_clamp, uv, 0).rgb;
        color = resident(tile) ? lerp(map, float3(0.3, 1, 0.4), 0.35) : map * 0.35;
        float2 half_view = float2(width, height) * 0.5 * push.zoom / WORLD_SIZE * MAP;
        float2 view = push.center / WORLD_SIZE * MAP;
        float2 d = abs(m - view) - half_view;
        if (max(d.x, d.y) < 0 && max(d.x, d.y) > -1.5)
            color = float3(1, 1, 1);
    }
    else if (all(m >= -2) && all(m < MAP + 2))
    {
        color = float3(0.8, 0.8, 0.85);
    }
    target[id.xy] = float4(color, 1);
}
"""


class VirtualTexture:
    """A sparse world texture, a pool of physical tiles and the streaming logic."""

    def __init__(self):
        self.world = Texture2D(WORLD, WORLD, R8G8B8A8_UNORM, sparse=True)
        self.tile = self.world.tile_width
        assert self.world.tile_width == self.world.tile_height, "square tiles expected"
        self.tiles_x = self.world.tiles_x
        count = self.tiles_x * self.world.tiles_y
        self.heap = Heap(HEAP_DEFAULT, POOL * 65536)
        self.free = list(range(POOL))
        self.slot_of = {}  # tile index -> pool slot
        self.last_used = [0] * count
        self.residency = array("I", [0]) * count

        self.preview = Texture2D(self.tiles_x, self.world.tiles_y, R8G8B8A8_UNORM)
        Compute(hlsl.compile(PREVIEW % self.tile), uav=[self.preview]).dispatch(
            math.ceil(self.tiles_x / 8), math.ceil(self.world.tiles_y / 8), 1
        )

        self.residency_gpu = Buffer(count * 4, stride=4)
        self.residency_upload = Buffer(count * 4, HEAP_UPLOAD)
        self.feedback = Buffer(count * 4, stride=4)
        self.feedback_readback = Buffer(count * 4, HEAP_READBACK)
        self.zeros = Buffer(count * 4, HEAP_UPLOAD)
        self.zeros.upload(bytes(count * 4))
        self.new_tiles = Buffer(BUDGET * 4, stride=4)
        self.new_tiles_upload = Buffer(BUDGET * 4, HEAP_UPLOAD)
        self.generate = Compute(
            hlsl.compile(GENERATE % (self.tiles_x, self.tiles_x, self.tile)),
            srv=[self.new_tiles],
            uav=[self.world],
            push_size=4,
        )
        self.streamed = 0
        self.evicted = 0

    def wanted(self, frame):
        """Tiles the last frame asked for (and clear the feedback for the next one)."""
        self.feedback.copy_to(self.feedback_readback)
        self.zeros.copy_to(self.feedback)
        data = array("I")
        data.frombytes(self.feedback_readback.readback())
        return [i for i, f in enumerate(data) if f == frame]

    def stream(self, wanted, frame, center):
        last_used = self.last_used
        for i in wanted:
            last_used[i] = frame
        cx, cy = center[0] / self.tile, center[1] / self.tile
        tx = self.tiles_x
        missing = [i for i in wanted if i not in self.slot_of]
        missing.sort(key=lambda i: (i % tx - cx) ** 2 + (i // tx - cy) ** 2)
        mappings, new = [], []
        for i in missing[:BUDGET]:
            if self.free:
                slot = self.free.pop()
            else:
                victim = min(self.slot_of, key=last_used.__getitem__)
                if last_used[victim] == frame:
                    break  # every resident tile is on screen: the pool is full
                slot = self.slot_of.pop(victim)
                self.residency[victim] = 0
                mappings.append((victim % tx, victim // tx, 0, None))  # unmap
                self.evicted += 1
            self.slot_of[i] = slot
            mappings.append((i % tx, i // tx, 0, self.heap, slot * 65536))
            new.append(i)
        if not mappings:
            return 0
        # every eviction and mapping of the frame in ONE queue operation, no CPU wait:
        # the generate dispatch below is ordered after it on the GPU
        self.world.bind_tiles_submit(mappings)
        if new:
            self.new_tiles_upload.upload(array("I", new).tobytes())
            self.new_tiles_upload.copy_to(self.new_tiles, size=len(new) * 4)
            self.generate.dispatch(self.tile // 8, self.tile // 8, len(new), struct.pack("I", len(new)))
            for i in new:
                self.residency[i] = 1
            self.streamed += len(new)
        self.residency_upload.upload(self.residency.tobytes())
        self.residency_upload.copy_to(self.residency_gpu)
        return len(new)

    def evict_all(self):
        tx = self.tiles_x
        self.world.bind_tiles([(i % tx, i // tx, 0, None) for i in self.slot_of])
        self.free = list(range(POOL))
        self.evicted += len(self.slot_of)
        self.slot_of = {}
        self.residency = array("I", [0]) * len(self.residency)
        self.residency_upload.upload(self.residency.tobytes())
        self.residency_upload.copy_to(self.residency_gpu)


print("Using device", compushady.get_current_device().name, "with backend", compushady.get_backend().name)
vt = VirtualTexture()
print(
    "world {0}x{0} ({1} MB virtual), tiles {2}x{2} texels, pool {3} tiles ({4} MB)".format(
        WORLD, WORLD * WORLD * 4 // (1024 * 1024), vt.tile, POOL, POOL * 64 // 1024
    )
)

target = Texture2D(WIDTH, HEIGHT, R8G8B8A8_UNORM)
render = Compute(
    hlsl.compile(RENDER % (vt.tiles_x, vt.tile, WORLD)),
    srv=[vt.world, vt.preview, vt.residency_gpu],
    uav=[target, vt.feedback],
    samplers=[
        Sampler(
            address_mode_u=SAMPLER_ADDRESS_MODE_CLAMP,
            address_mode_v=SAMPLER_ADDRESS_MODE_CLAMP,
            filter_min=SAMPLER_FILTER_LINEAR,
            filter_mag=SAMPLER_FILTER_LINEAR,
        )
    ],
    push_size=20,
)


class Camera:
    def __init__(self):
        self.center = [WORLD * 0.5, WORLD * 0.5]
        self.zoom = 1.0
        self.autopilot = True
        self.t = 7.5  # start zoomed out: watch the tiles stream in over the preview

    def fly(self, dt):
        """A slow tour: a Lissajous path over the continent, zooming in and out."""
        self.t += dt
        t = self.t * 0.05
        self.center = [WORLD * (0.5 + 0.3 * math.sin(t * 1.3)), WORLD * (0.5 + 0.3 * math.sin(t * 0.9 + 1.0))]
        self.zoom = math.exp(math.log(MIN_ZOOM * 2) + (math.log(MAX_ZOOM) - math.log(MIN_ZOOM * 2)) * (0.5 + 0.5 * math.sin(self.t * 0.21)))


camera = Camera()
state = {"overlay": "--overlay" in sys.argv, "freeze": False}
frame = 0


def step(dt):
    """Render a frame with the current residency, then stream what it asked for."""
    global frame
    frame += 1
    if camera.autopilot:
        camera.fly(dt)
    push = struct.pack("fffII", camera.center[0], camera.center[1], camera.zoom, 1 if state["overlay"] else 0, frame)
    render.dispatch(math.ceil(WIDTH / 8), math.ceil(HEIGHT / 8), 1, push)
    wanted = vt.wanted(frame)
    if not state["freeze"]:
        vt.stream(wanted, frame, camera.center)
    return len(wanted)


if "--save" in sys.argv:
    frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 120
    for _ in range(frames):
        step(1 / 60.0)
    step(0)  # a last frame with the tiles streamed so far
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    pixels = readback.readback2d(target.row_pitch, WIDTH, HEIGHT, 4)
    rgb = bytearray(WIDTH * HEIGHT * 3)
    rgb[0::3] = pixels[0::4]
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[2::4]
    with open("virtual_texture.ppm", "wb") as f:
        f.write("P6\n{0} {1}\n255\n".format(WIDTH, HEIGHT).encode("ascii"))
        f.write(rgb)
    print("saved virtual_texture.ppm: {0} tiles resident, {1} streamed, {2} evicted".format(len(vt.slot_of), vt.streamed, vt.evicted))
    sys.exit(0)

import glfw  # noqa: E402

glfw.init()
glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
window = glfw.create_window(WIDTH, HEIGHT, "Virtual texture", None, None)
if platform.system() == "Windows":
    swapchain = compushady.Swapchain(glfw.get_win32_window(window), R8G8B8A8_UNORM, 2)
elif platform.system() == "Darwin":
    from compushady.backends.metal import create_metal_layer

    swapchain = compushady.Swapchain(create_metal_layer(glfw.get_cocoa_window(window), R8G8B8A8_UNORM), R8G8B8A8_UNORM, 2)
else:
    swapchain = compushady.Swapchain((glfw.get_x11_display(), glfw.get_x11_window(window)), R8G8B8A8_UNORM, 2)

drag = {"from": None}


def on_key(window, key, scancode, action, mods):
    if action != glfw.PRESS:
        return
    if key == glfw.KEY_ESCAPE:
        glfw.set_window_should_close(window, True)
    elif key == glfw.KEY_T:
        state["overlay"] = not state["overlay"]
    elif key == glfw.KEY_F:
        state["freeze"] = not state["freeze"]
    elif key == glfw.KEY_R:
        vt.evict_all()
    elif key == glfw.KEY_A:
        camera.autopilot = not camera.autopilot


def on_mouse_button(window, button, action, mods):
    if button == glfw.MOUSE_BUTTON_LEFT:
        drag["from"] = glfw.get_cursor_pos(window) if action == glfw.PRESS else None
        camera.autopilot = False


def on_cursor(window, x, y):
    if drag["from"] is not None:
        fx, fy = drag["from"]
        camera.center[0] -= (x - fx) * camera.zoom
        camera.center[1] -= (y - fy) * camera.zoom
        drag["from"] = (x, y)


def on_scroll(window, dx, dy):
    # zoom around the cursor
    camera.autopilot = False
    x, y = glfw.get_cursor_pos(window)
    before = (camera.center[0] + (x - WIDTH / 2) * camera.zoom, camera.center[1] + (y - HEIGHT / 2) * camera.zoom)
    camera.zoom = min(MAX_ZOOM, max(MIN_ZOOM, camera.zoom * (0.85 ** dy)))
    camera.center[0] = before[0] - (x - WIDTH / 2) * camera.zoom
    camera.center[1] = before[1] - (y - HEIGHT / 2) * camera.zoom


glfw.set_key_callback(window, on_key)
glfw.set_mouse_button_callback(window, on_mouse_button)
glfw.set_cursor_pos_callback(window, on_cursor)
glfw.set_scroll_callback(window, on_scroll)

last = time.time()
title_at = last
while not glfw.window_should_close(window):
    glfw.poll_events()
    now = time.time()
    wanted = step(min(now - last, 0.1))
    last = now
    swapchain.present(target)
    if now - title_at > 0.25:
        title_at = now
        glfw.set_window_title(
            window,
            "Virtual texture {0}x{0} | visible {1} tiles | resident {2}/{3} | streamed {4} evicted {5} | zoom {6:.2f}{7}{8}".format(
                WORLD,
                wanted,
                len(vt.slot_of),
                POOL,
                vt.streamed,
                vt.evicted,
                camera.zoom,
                " | autopilot" if camera.autopilot else "",
                " | FROZEN" if state["freeze"] else "",
            ),
        )

swapchain = None
glfw.terminate()
