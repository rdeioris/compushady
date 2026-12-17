"""The same triangles drawn with normal and with conservative rasterization, side by side, into
conservative_closeup.png and conservative_wheel.png. Each pixel of the render is a square, and
white lines are the triangles as they are (the close-up only). On the right, orange pixels are those
conservative rasterization adds."""
import math
import struct
import zlib

import compushady
from compushady import CULL_NONE, HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Rasterizer, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

SHADER = """
StructuredBuffer<float2> points : register(t0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(points[id], 0.5, 1);
}

float4 ps() : SV_Target0
{
    return 1;
}
"""

BACKGROUND, GRID, DRAWN, ADDED, LINE = (24, 27, 34), (44, 49, 60), (86, 156, 214), (240, 140, 50), (255, 255, 255)


def draw(triangles, width, height, conservative):
    """Whether each pixel is drawn. The triangles are in pixels, from the top left corner."""
    points = [p for t in triangles for p in t]
    data = b"".join(struct.pack("2f", 2 * x / width - 1, 1 - 2 * y / height) for x, y in points)
    upload = Buffer(len(data), HEAP_UPLOAD)
    upload.upload(data)
    vertices = Buffer(len(data), stride=8)
    upload.copy_to(vertices)
    target = Texture2D(width, height, R8G8B8A8_UNORM)
    rasterizer = Rasterizer(
        vs=hlsl.compile(SHADER, "vs", "vs_6_0"), ps=hlsl.compile(SHADER, "ps", "ps_6_0"),
        srv=[vertices], rtv_formats=[R8G8B8A8_UNORM], cull=CULL_NONE, conservative=conservative,
    )
    commands = CommandList()
    commands.begin_render(color=[(target, (0, 0, 0, 0))])
    commands.draw(rasterizer, len(points))
    commands.end_render()
    commands.submit().wait()
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    pixels = bytearray(readback.readback2d(target.row_pitch, width, height, 4))
    return [p > 0 for p in pixels[::4]]


def panel(drawn, normal, triangles, width, height, scale):
    """Rows of RGB of the picture, `scale` times larger."""
    rows = []
    for y in range(height * scale):
        row = bytearray()
        for x in range(width):
            at = (y // scale) * width + x
            color = BACKGROUND if not drawn[at] else (DRAWN if normal[at] else ADDED)
            if y % scale == 0:
                row += bytes(GRID) * scale
            else:
                row += bytes(GRID) + bytes(color) * (scale - 1)
        rows.append(row)
    for t in triangles:
        for (ax, ay), (bx, by) in zip(t, t[1:] + t[:1]):
            steps = int(max(abs(bx - ax), abs(by - ay)) * scale) + 1
            for i in range(steps + 1):
                x = int((ax + (bx - ax) * i / steps) * scale)
                y = int((ay + (by - ay) * i / steps) * scale)
                if 0 <= x < width * scale and 0 <= y < height * scale:
                    rows[y][3 * x : 3 * x + 3] = bytes(LINE)
    return rows


def save(path, rows):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">2I5B", len(rows[0]) // 3, len(rows), 8, 2, 0, 0, 0)
    data = zlib.compress(b"".join(b"\0" + bytes(r) for r in rows))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b""))


def compare(path, triangles, width, height, scale, outlines):
    normal = draw(triangles, width, height, False)
    conservative = draw(triangles, width, height, True)
    lines = triangles if outlines else []
    left = panel(normal, normal, lines, width, height, scale)
    right = panel(conservative, normal, lines, width, height, scale)
    save(path, [a + b"\xff" * (3 * 12) + b for a, b in zip(left, right)])
    print("{0}: {1} pixels, {2} with conservative rasterization".format(path, sum(normal), sum(conservative)))


def bar(ax, ay, bx, by, thickness):
    """A straight bar, as two triangles."""
    length = math.hypot(bx - ax, by - ay)
    nx, ny = -(by - ay) / length * thickness / 2, (bx - ax) / length * thickness / 2
    a, b, c, d = (ax + nx, ay + ny), (ax - nx, ay - ny), (bx - nx, by - ny), (bx + nx, by + ny)
    return [[a, b, c], [a, c, d]]


def wheel(cx, cy, radius, sides, thickness):
    """A Ferris wheel far away: every bar is thinner than a pixel."""
    out = []
    rim = [[(cx + r * math.cos(2 * math.pi * i / sides), cy + r * math.sin(2 * math.pi * i / sides)) for i in range(sides)] for r in (radius, radius * 0.88)]
    for i in range(sides):
        j = (i + 1) % sides
        out += bar(*(rim[0][i] + rim[0][j] + (thickness,)))
        out += bar(*(rim[1][i] + rim[1][j] + (thickness,)))
        out += bar(*(rim[0][i] + rim[1][j] + (thickness,)))
        if i % 2 == 0:
            out += bar(*((cx, cy) + rim[1][i] + (thickness,)))
    for side in (-1, 1):
        out += bar(cx, cy, cx + side * radius * 0.6, cy + radius * 1.25, thickness * 1.5)
    return out


if __name__ == "__main__":
    device = compushady.get_current_device()
    if not device.has_conservative_rasterization:
        raise SystemExit("no conservative rasterization on {0}".format(device.name))
    closeup = [
        [(2.4, 2.7), (14.3, 4.9), (5.2, 13.6)],  # large
        [(17.2, 2.8), (29.6, 2.65), (17.2, 3.3)],  # slivers between the centres of pixels
        [(17.1, 5.2), (29.8, 10.9), (17.3, 5.6)],
        [(17.1, 12.1), (17.4, 12.1), (17.1, 12.4)],  # smaller than a pixel
        [(20.7, 11.6), (21.2, 12.2), (20.8, 12.3)],
        [(24.1, 12.7), (24.4, 12.6), (24.3, 12.9)],
        [(28.8, 12.1), (29.3, 12.3), (28.9, 13.2)],
    ]
    compare("conservative_closeup.png", closeup, 32, 16, 22, True)
    compare("conservative_wheel.png", wheel(48.3, 41.2, 36.0, 24, 0.22), 96, 88, 8, False)
