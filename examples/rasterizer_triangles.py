"""Rasterizer from Python: two triangles crossing each other with a depth buffer, colored by
vertex, rendered offscreen and saved as ``rasterizer_triangles.ppm``.

The vertex shader reads the vertices from a structured buffer (SRV) by ``SV_VertexID``: the
Rasterizer has no vertex input layout.

``python rasterizer_triangles.py 4`` draws with 4 samples per pixel (MSAA) and resolves the
result: compare the edges of the two images.
"""
import struct
import sys

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Rasterizer, Texture2D
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM
from compushady.shaders import hlsl

SHADER = """
struct Vertex { float3 position; float3 color; };
StructuredBuffer<Vertex> vertices : register(t0);

struct VSOutput { float4 position : SV_Position; float3 color : COLOR; };

VSOutput vs(uint id : SV_VertexID)
{
    VSOutput o;
    o.position = float4(vertices[id].position, 1);
    o.color = vertices[id].color;
    return o;
}

float4 ps(VSOutput i) : SV_Target
{
    return float4(i.color, 1);
}
"""

print(
    "Using device",
    compushady.get_current_device().name,
    "with backend",
    compushady.get_backend().name,
)

# x, y, z, r, g, b: the red/yellow triangle leans back (z from 0.1 to 0.9), the blue/cyan
# one leans forward, so each one is in front of the other on one side.
triangles = [
    (-0.8, -0.6, 0.1, 1, 0, 0), (0.0, 0.8, 0.5, 1, 1, 0), (0.8, -0.6, 0.9, 1, 0, 0),
    (-0.8, 0.6, 0.9, 0, 0.3, 1), (0.8, 0.6, 0.1, 0, 0.3, 1), (0.0, -0.8, 0.5, 0, 1, 1),
]  # fmt: skip
data = b"".join(struct.pack("6f", *v) for v in triangles)

staging = Buffer(len(data), HEAP_UPLOAD)
staging.upload(data)
vertices = Buffer(len(data), stride=24)
staging.copy_to(vertices)

# Multisampled targets are drawn into, then resolved into an ordinary texture to read back.
samples = int(sys.argv[1]) if len(sys.argv) > 1 else 1
if samples not in compushady.get_sample_counts(R8G8B8A8_UNORM) or samples not in compushady.get_sample_counts(D32_FLOAT):
    sys.exit("this device draws with {0} samples per pixel".format(compushady.get_sample_counts(R8G8B8A8_UNORM)))
target = Texture2D(512, 512, R8G8B8A8_UNORM, samples=samples)
depth = Texture2D(512, 512, D32_FLOAT, samples=samples)

rasterizer = Rasterizer(
    vs=hlsl.compile(SHADER, "vs", "vs_6_0"),
    ps=hlsl.compile(SHADER, "ps", "ps_6_0"),
    rtv=[target],
    dsv=depth,
    srv=[vertices],
)
rasterizer.clear((0.1, 0.1, 0.1, 1))
rasterizer.draw(6)

if samples > 1:
    resolved = Texture2D(512, 512, R8G8B8A8_UNORM)
    target.resolve_to(resolved)
    target = resolved

readback = Buffer(target.size, HEAP_READBACK)
target.copy_to(readback)
pixels = readback.readback2d(target.row_pitch, target.width, target.height, 4)

with open("rasterizer_triangles.ppm", "wb") as f:
    f.write("P6\n{0} {1}\n255\n".format(target.width, target.height).encode("ascii"))
    rgb = bytearray(target.width * target.height * 3)
    rgb[0::3] = pixels[0::4]
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[2::4]
    f.write(rgb)
print("saved rasterizer_triangles.ppm")
