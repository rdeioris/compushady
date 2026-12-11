"""Variable rate shading: a checkerboard drawn with a shading rate image that is fine in the
middle of the target and coarser towards its edges, where one pixel shader invocation colours
a whole block of pixels.

The image is saved as ``rasterizer_shading_rate.ppm``.
"""
import compushady
from compushady import (
    CULL_NONE,
    HEAP_READBACK,
    SHADING_RATE_1X1,
    SHADING_RATE_2X2,
    SHADING_RATE_4X4,
    Buffer,
    Rasterizer,
    ShadingRateImage,
    Texture2D,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

SHADER = """
float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}

// One pixel squares: every pixel shader invocation is visible.
float4 ps(float4 pos : SV_Position) : SV_Target
{
    uint2 p = uint2(pos.xy);
    float c = (p.x ^ p.y) & 1;
    return float4(c, pos.x / 512.0, pos.y / 512.0, 1);
}
"""

device = compushady.get_current_device()
limits = device.shading_rate_limits
print(device.name, limits)
if limits is None:
    raise SystemExit("no variable rate shading on this device")

target = Texture2D(512, 512, R8G8B8A8_UNORM)
rasterizer = Rasterizer(hlsl.compile(SHADER, "vs", "vs_6_0"), hlsl.compile(SHADER, "ps", "ps_6_0"), rtv=[target], cull=CULL_NONE)

# The coarsest rate the device has, for the edges.
coarse = SHADING_RATE_4X4 if SHADING_RATE_4X4 in limits.rates else SHADING_RATE_2X2
if limits.image:
    # One rate per tile of ``image_tile_size`` pixels, by distance from the centre.
    image = ShadingRateImage(target.width, target.height)
    rates = []
    for y in range(image.height):
        for x in range(image.width):
            dx, dy = (x + 0.5) / image.width - 0.5, (y + 0.5) / image.height - 0.5
            distance = (dx * dx + dy * dy) ** 0.5
            rates.append(SHADING_RATE_1X1 if distance < 0.2 else SHADING_RATE_2X2 if distance < 0.35 else coarse)
    image.upload_rates(rates)
    rasterizer.draw(3, shading_rate_image=image)
else:
    # No images: the whole draw at one rate.
    rasterizer.draw(3, shading_rate=coarse)

readback = Buffer(target.size, HEAP_READBACK)
target.copy_to(readback)
pixels = readback.readback2d(target.row_pitch, target.width, target.height, 4)
with open("rasterizer_shading_rate.ppm", "wb") as f:
    f.write("P6\n{0} {1}\n255\n".format(target.width, target.height).encode("ascii"))
    rgb = bytearray(target.width * target.height * 3)
    rgb[0::3] = pixels[0::4]
    rgb[1::3] = pixels[1::4]
    rgb[2::3] = pixels[2::4]
    f.write(rgb)
print("saved rasterizer_shading_rate.ppm")
