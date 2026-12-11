"""A network learns the Mandelbrot set while you watch. One window, two halves: on the left a
compute shader renders a slow Mandelbrot zoom; on the right a small PyTorch network (pixel
coordinates through Fourier features to RGB) trains a few steps per frame to reproduce the left
half, so its picture sharpens from a blur and then chases the zoom.

    python learn_mandelbrot.py [--size N] [--steps N] [--cpu] [--frames N]

The point is the memory: PyTorch and the shaders work on the same buffers.

* With a CUDA build of PyTorch, on a device with ``has_shared_memory`` (D3D12 or Vulkan on an
  NVIDIA GPU; or a ROCm build and Vulkan on an AMD GPU, on Linux), both pictures are ``shared``
  buffers in GPU memory. ``torch.from_dlpack`` wraps
  them as CUDA tensors: the network trains on the very memory the shader wrote, and writes its
  prediction into the memory the window is drawn from. Nothing is read back or uploaded.
* Otherwise (or with --cpu) the pictures go through the CPU, still without a copy on the Python
  side: the shader's picture is copied to a readback buffer that PyTorch wraps as a tensor, and
  the prediction is computed into a tensor that is an upload buffer.

The title says which path runs. Needs torch; Escape closes the window.
"""
import math
import struct
import sys
import time

import torch

import compushady
import compushady.cuda
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl
from compushady.utils import App, Key

# Both pictures are buffers of float4 pixels, row after row: a tensor of shape (size, size, 4).
MANDELBROT = """
struct Params
{
    float2 center;
    float scale;
    uint size;
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
RWStructuredBuffer<float4> picture : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= params.size || tid.y >= params.size)
        return;
    float2 c = params.center + ((tid.xy + 0.5) / params.size - 0.5) * params.scale;
    float2 z = 0;
    float n = 0;
    const float limit = 160;
    for (; n < limit && dot(z, z) < 64.0; n++)
        z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c;
    float3 color = 0;
    if (n < limit)
    {
        // a smooth iteration count through a cosine palette
        float smooth = n - log2(log2(dot(z, z))) + 4.0;
        color = 0.5 + 0.5 * cos(3.0 + smooth * 0.15 + float3(0.0, 0.6, 1.0));
    }
    picture[tid.y * params.size + tid.x] = float4(color, 1);
}
"""

SIDE_BY_SIDE = """
struct Params
{
    uint size;
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
StructuredBuffer<float4> shader_picture : register(t0);
StructuredBuffer<float4> network_picture : register(t1);
[[vk::image_format("rgba8")]] RWTexture2D<float4> target : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;
    uint half = max(width / 2, 1);
    bool right = tid.x >= half;
    uint2 at = min(uint2((right ? tid.x - half : tid.x) * params.size / half, tid.y * params.size / height), params.size - 1);
    uint index = at.y * params.size + at.x;
    float3 color = right ? network_picture[index].rgb : shader_picture[index].rgb;
    if (tid.x + 1 == half || tid.x == half)
        color = 1;
    target[tid.xy] = float4(saturate(color), 1);
}
"""


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class Network(torch.nn.Module):
    """Pixel coordinates to RGB. A plain network on (x, y) learns only a blur: the random
    Fourier features in front are what let it draw detail."""

    def __init__(self, frequencies=128, width=256, spread=12.0):
        super(Network, self).__init__()
        self.register_buffer("frequencies", torch.randn(2, frequencies) * spread)
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(frequencies * 2, width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, 3),
            torch.nn.Sigmoid(),
        )

    def forward(self, xy):
        angles = 2.0 * math.pi * xy @ self.frequencies
        return self.layers(torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1))


def main():
    size = int(option("--size", 192))
    max_frames = option("--frames")
    device = compushady.get_current_device()
    on_cuda = "--cpu" not in sys.argv and torch.cuda.is_available() and device.has_shared_memory and compushady.cuda.available()
    steps = int(option("--steps", 8 if on_cuda else 2))
    count = size * size
    nbytes = count * 16
    print("{0} on {1}".format(compushady.get_backend().name, device.name))

    if on_cuda:
        path = "shared GPU memory, CUDA tensors"
        # The two pictures, in GPU memory that CUDA (or HIP) maps: the tensors below are that memory.
        shader_picture = Buffer(nbytes, stride=16, shared=True)
        network_picture = Buffer(nbytes, stride=16, shared=True)
        truth = torch.from_dlpack(shader_picture.dlpack("float32", (size, size, 4)))
        prediction = torch.from_dlpack(network_picture.dlpack("float32", (size, size, 4)))
        assert truth.is_cuda and truth.data_ptr() == shader_picture.device_memory().ptr
    else:
        path = "CPU tensors over mapped buffers"
        shader_picture = Buffer(nbytes, stride=16)
        network_picture = Buffer(nbytes, stride=16)
        # The shader's picture is copied to `readback` every frame, and `truth` is its mapped
        # memory. The export is read-only: this tensor is only ever read.
        readback = Buffer(nbytes, HEAP_READBACK)
        truth = torch.from_dlpack(readback.dlpack("float32", (size, size, 4)))
        # `prediction` is the mapped memory of `upload`, copied to the GPU every frame.
        upload = Buffer(nbytes, HEAP_UPLOAD)
        prediction = torch.from_dlpack(upload.dlpack("float32", (size, size, 4)))
    print("path: " + path)
    where = truth.device

    torch.manual_seed(1)
    network = Network().to(where)
    optimizer = torch.optim.Adam(network.parameters(), lr=2e-3)
    axis = (torch.arange(size, dtype=torch.float32, device=where) + 0.5) / size - 0.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    coordinates = torch.stack((x, y), dim=-1).reshape(count, 2)
    target_colors = truth.reshape(count, 4)[:, :3]  # a view: it follows the shader
    batch = count if on_cuda else min(count, 8192)

    mandelbrot = Compute(hlsl.compile(MANDELBROT), uav=[shader_picture], push_size=16)
    side_by_side = hlsl.compile(SIDE_BY_SIDE)
    app = App()
    window = app.create_window(title="compushady: a network learns the Mandelbrot set", width=size * 6, height=size * 3, format=R8G8B8A8_UNORM)
    state = {"target": None, "compute": None, "frames": 0, "loss": 0.0, "since": time.time(), "shown": 0}
    start = time.time()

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
            state["target"] = Texture2D(width, height, R8G8B8A8_UNORM)
            state["compute"] = Compute(side_by_side, srv=[shader_picture, network_picture], uav=[state["target"]], push_size=4)

        # The shader draws: a zoom into the seahorse valley and back out, in two minutes, slow
        # enough for the network to keep up.
        t = time.time() - start
        scale = 2.6 * math.exp(-3.2 * (1.0 - math.cos(t * math.pi / 60.0)))
        mandelbrot.dispatch((size + 7) // 8, (size + 7) // 8, 1, struct.pack("fffI", -0.7453, 0.1127, scale, size))
        if not on_cuda:
            shader_picture.copy_to(readback)
        # dispatch() and copy_to() return when the GPU is done, so `truth` is this frame's picture

        # The network learns it...
        for _ in range(steps):
            if batch < count:
                chosen = torch.randint(0, count, (batch,), device=where)
                loss = torch.nn.functional.mse_loss(network(coordinates[chosen]), target_colors[chosen])
            else:
                loss = torch.nn.functional.mse_loss(network(coordinates), target_colors)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        state["loss"] = 0.9 * state["loss"] + 0.1 * loss.item() if state["frames"] else loss.item()

        # ...and draws what it has learnt, straight into the buffer the window is drawn from.
        with torch.no_grad():
            prediction[:, :, :3] = network(coordinates).reshape(size, size, 3)
        if on_cuda:
            torch.cuda.synchronize()  # PyTorch has finished writing before the shader reads
        else:
            upload.copy_to(network_picture)

        state["compute"].dispatch((width + 7) // 8, (height + 7) // 8, 1, struct.pack("I", size))
        window.present(state["target"])
        state["frames"] += 1
        now = time.time()
        if now - state["since"] >= 0.5:
            fps = (state["frames"] - state["shown"]) / (now - state["since"])
            window.set_title("shader | network ({0}) - loss {1:.4f}, {2} steps a frame, {3:.0f} fps".format(path, state["loss"], steps, fps))
            state["since"], state["shown"] = now, state["frames"]
        if max_frames is not None and state["frames"] >= int(max_frames):
            print("{0} frames in {1:.1f}s, loss {2:.4f}".format(state["frames"], now - start, state["loss"]))
            app.exit()

    app.run(frame)


if __name__ == "__main__":
    main()
