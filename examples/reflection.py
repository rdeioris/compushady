"""Shader reflection: ask a compiled shader what it declares instead of repeating it by hand.

The script prints the stage, entry point, thread group size, resources and push constants of
a compute shader, then uses them to create the pipeline: the resources are matched to their
slots by name, the number of thread groups comes from ``thread_group_size``, and the push
constants are packed by member name with ``pack_push``.

No window needed. Pass ``wgsl`` to run the same shader written in WGSL.
"""
import struct
import sys

import compushady
import compushady.formats
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute, Texture2D
from compushady.shaders import hlsl, wgsl

HLSL = """
struct Push
{
    float4 tint;
    float2 center;
    float radius;
    uint frame;
};
[[vk::push_constant]] ConstantBuffer<Push> push;

cbuffer Config : register(b0)
{
    float brightness;
};
Texture2D<float4> source : register(t0);
RWTexture2D<float4> output : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float4 color = source[id.xy] * push.tint * brightness;
    if (distance(float2(id.xy), push.center) < push.radius + push.frame)
    {
        color = float4(1, 1, 1, 1);
    }
    output[id.xy] = color;
}
"""

WGSL = """
struct Push { tint: vec4<f32>, center: vec2<f32>, radius: f32, frame: u32 }
struct Config { brightness: f32 }
var<immediate> push: Push;
@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var output: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var color = textureLoad(source, id.xy, 0) * push.tint * config.brightness;
    if (distance(vec2<f32>(id.xy), push.center) < push.radius + f32(push.frame)) {
        color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    textureStore(output, id.xy, color);
}
"""

SIZE = 64

print("Using device", compushady.get_current_device().name, "with backend", compushady.get_backend().name)

use_wgsl = "wgsl" in sys.argv[1:]
shader = wgsl.compile(WGSL) if use_wgsl else hlsl.compile(HLSL)

# ---------------------------------------------------------------- what the shader declares

print("stage:", shader.stage)
print("entry point:", shader.entry_point)
print("thread group size:", shader.thread_group_size)

print("resources:")
for binding in shader.bindings:
    # kind is "cbv", "srv", "uav" or "sampler"; count is the length of a resource array
    print("  {0:8} {1:7} slot {2}  count {3}".format(binding.name, binding.kind, binding.slot, binding.count))

print("push constants: '{0}', {1} bytes".format(shader.info.push_name, shader.push_size))
for member in shader.push_members:
    print("  {0:8} {1:7} offset {2:2}  size {3:2}".format(member.name, member.type, member.offset, member.size))

# ---------------------------------------------------------------- resources, found by name

source = Texture2D(SIZE, SIZE, compushady.formats.R8G8B8A8_UNORM)
staging = Buffer(source.size, HEAP_UPLOAD)
staging.upload(bytes([255, 128, 64, 255]) * (SIZE * SIZE))
staging.copy_to(source)

target = Texture2D(SIZE, SIZE, compushady.formats.R8G8B8A8_UNORM)

config = Buffer(256, HEAP_UPLOAD)
config.upload(struct.pack("<f", 0.5))

# the constant buffer is called "Config" in the HLSL and "config" in the WGSL
resources = {"config": config, "source": source, "output": target}

# one list per kind, each resource at the slot the shader gives its name
lists = {"cbv": {}, "srv": {}, "uav": {}}
for binding in shader.bindings:
    lists[binding.kind][binding.slot] = resources[binding.name.lower()]
cbv, srv, uav = ([by_slot[slot] for slot in sorted(by_slot)] for by_slot in (lists["cbv"], lists["srv"], lists["uav"]))

compute = Compute(shader, cbv=cbv, srv=srv, uav=uav, push_size=shader.push_size)

# ---------------------------------------------------------------- dispatch

# members are given by name; the ones left out are zero
push = shader.pack_push(tint=(1.0, 0.5, 1.0, 1.0), center=(SIZE / 2, SIZE / 2), radius=8.0, frame=2)

threads_x, threads_y, _ = shader.thread_group_size
compute.dispatch((SIZE + threads_x - 1) // threads_x, (SIZE + threads_y - 1) // threads_y, 1, push)

readback = Buffer(target.size, HEAP_READBACK)
target.copy_to(readback)
pixels = readback.readback()


def pixel(x, y):
    offset = y * target.row_pitch + x * 4
    return tuple(pixels[offset:offset + 4])


print("corner pixel:", pixel(0, 0), "(source * tint * brightness)")
print("center pixel:", pixel(SIZE // 2, SIZE // 2), "(inside the circle)")

# ---------------------------------------------------------------- what a missing resource says

try:
    Compute(shader, cbv=cbv, srv=srv, push_size=shader.push_size)
except ValueError as error:
    print("without the output texture:", error)
