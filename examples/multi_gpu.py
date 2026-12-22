"""A Mandelbrot image rendered by two GPUs into one block of system RAM, against the faster GPU
alone. Usage: multi_gpu.py [iterations] [output.png]

Tiles go to whichever GPU is free. GPUs of different vendors round floating point differently, so
pixels near the set's edge can differ from one tile to the next."""
import struct
import sys
import time

import compushady
from compushady import HEAP_UPLOAD, Buffer, Compute
from compushady.shaders import hlsl

SIZE, ROWS = 2048, 64
TILES = SIZE // ROWS
SHADER = """
cbuffer Tile : register(b0) { uint size, first_row, iterations; };
RWStructuredBuffer<uint> image : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 p = uint2(id.x, id.y + first_row);
    float2 c = float2(p) / size * float2(3.0, 2.4) - float2(2.2, 1.2), z = 0;
    uint n = 0;
    while (n < iterations && dot(z, z) < 4) { z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c; n++; }
    float t = n == iterations ? 0 : frac(log2(n + 1.0) / 6);
    uint3 rgb = uint3(255 * float3(t, t * t, sqrt(t)));
    image[p.y * size + p.x] = rgb.r | rgb.g << 8 | rgb.b << 16 | 0xff000000;
}
"""


class Renderer:
    def __init__(self, image, shader, iterations):
        self.device = image.device
        self.tiles = []
        for tile in range(TILES):
            params = Buffer(256, HEAP_UPLOAD, device=self.device)
            params.upload(struct.pack("<3I", SIZE, tile * ROWS, iterations))
            self.tiles.append(Compute(shader, cbv=[params], uav=[image], device=self.device))
        self.running = []
        self.seconds = None  # per tile, a moving average

    def start(self, tile):
        self.running.append((self.tiles[tile].dispatch_submit(SIZE // 8, ROWS // 8, 1), time.perf_counter()))

    def collect(self):
        while self.running and self.running[0][0].done:
            took = (time.perf_counter() - self.running.pop(0)[1]) / (len(self.running) + 1)
            self.seconds = took if self.seconds is None else (self.seconds + took) / 2


def render(renderers):
    """Seconds to render every tile, and how many each renderer took."""
    todo, taken = list(range(TILES)), [0] * len(renderers)
    begin = time.perf_counter()
    while todo or any(r.running for r in renderers):
        for i, r in enumerate(renderers):
            r.collect()
            # A slow GPU stops when the others would finish what is left before its next tile.
            rest = [o.seconds for o in renderers if o is not r and o.seconds]
            too_slow = r.seconds and rest and r.seconds > min(rest) * (len(todo) + 1)
            if todo and len(r.running) < 2 and not too_slow:
                r.start(todo.pop())
                taken[i] += 1
        time.sleep(0)
    return time.perf_counter() - begin, taken


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    devices = [d for d in compushady.get_discovered_devices() if d.is_hardware and d.has_feature("cross_device_buffers")][:2]
    if len(devices) < 2:
        sys.exit("this example needs two GPUs with cross-device buffers (Vulkan)")
    images = compushady.create_cross_device_buffer(SIZE * SIZE * 4, devices, stride=4)
    shader = hlsl.compile(SHADER)
    renderers = [Renderer(image, shader, iterations) for image in images]
    render(renderers)  # warm up
    alone = [min(render([r])[0] for _ in range(3)) for r in renderers]
    for r, seconds in zip(renderers, alone):
        print("{0}: {1:.0f} ms".format(r.device.name, seconds * 1000))
    both, taken = min(render(renderers) for _ in range(3))
    print("both: {0:.0f} ms, {1:.2f} times the faster one, tiles {2}".format(both * 1000, min(alone) / both, taken))
    if len(sys.argv) > 2:
        from PIL import Image

        # The CPU reads the same memory: every fence is done.
        Image.frombuffer("RGBA", (SIZE, SIZE), images[0].map(), "raw", "RGBA", 0, 1).save(sys.argv[2])


if __name__ == "__main__":
    main()
