"""GPU-driven drawing: a compute shader decides how many triangles to draw (here, the stars of
a grid that fall inside a circle) and writes the draw arguments; the Rasterizer draws them
with ``draw_indirect``, without the CPU ever knowing the count.

The image is saved as ``rasterizer_indirect.ppm``.
"""
import struct

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute, Rasterizer, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

GRID = 24

CULL = """
// One thread per grid cell: visible cells append their index and bump the instance count.
RWStructuredBuffer<uint> args : register(u0);      // vertex count, instance count, first vertex, first instance
RWStructuredBuffer<uint> visible : register(u1);   // indices of the visible cells

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint GRID = %d;
    if (id.x >= GRID || id.y >= GRID) return;
    float2 p = (float2(id.xy) + 0.5) / GRID * 2 - 1;
    if (length(p) > 0.9) return;                    // outside the circle: culled
    uint slot;
    InterlockedAdd(args[1], 1, slot);
    visible[slot] = id.y * GRID + id.x;
}
""" % GRID

DRAW = """
StructuredBuffer<uint> visible : register(t0);

struct VSOutput { float4 position : SV_Position; float3 color : COLOR; };

VSOutput vs(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    const uint GRID = %d;
    uint cell = visible[instance];
    float2 center = (float2(cell %% GRID, cell / GRID) + 0.5) / GRID * 2 - 1;
    float2 corners[3] = { float2(-0.6, -0.5), float2(0, 0.7), float2(0.6, -0.5) };
    VSOutput o;
    o.position = float4(center + corners[vertex] / GRID, 0, 1);
    o.color = float3(1, 0.4 + 0.6 * (center.y * 0.5 + 0.5), 0.2);
    return o;
}

float4 ps(VSOutput i) : SV_Target { return float4(i.color, 1); }
""" % GRID

print("Using device", compushady.get_current_device().name, "with backend", compushady.get_backend().name)

# Draw arguments start as "3 vertices, 0 instances": the compute shader counts the instances.
staging = Buffer(16, HEAP_UPLOAD)
staging.upload(struct.pack("4I", 3, 0, 0, 0))
args = Buffer(16, stride=4)
staging.copy_to(args)
visible = Buffer(GRID * GRID * 4, stride=4)

cull = Compute(hlsl.compile(CULL), bindings={"args": args, "visible": visible})
cull.dispatch((GRID + 7) // 8, (GRID + 7) // 8, 1)

target = Texture2D(512, 512, R8G8B8A8_UNORM)
rasterizer = Rasterizer(
    hlsl.compile(DRAW, "vs", "vs_6_0"),
    hlsl.compile(DRAW, "ps", "ps_6_0"),
    rtv=[target],
    bindings={"visible": visible},
)
rasterizer.clear((0.05, 0.05, 0.1, 1))
rasterizer.draw_indirect(args)

# Only to print it: the CPU did not need the count to draw.
readback = Buffer(16, HEAP_READBACK)
args.copy_to(readback)
print("the GPU drew {0} triangles".format(struct.unpack("4I", readback.readback())[1]))

readback = Buffer(target.size, HEAP_READBACK)
target.copy_to(readback)
pixels = readback.readback2d(target.row_pitch, target.width, target.height, 4)
with open("rasterizer_indirect.ppm", "wb") as f:
    f.write("P6\n{0} {1}\n255\n".format(target.width, target.height).encode("ascii"))
    rgb = bytearray(target.width * target.height * 3)
    rgb[0::3] = pixels[0::4]
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[2::4]
    f.write(rgb)
print("saved rasterizer_indirect.ppm")
