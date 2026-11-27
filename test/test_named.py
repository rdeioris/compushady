import struct
import unittest

from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute, Rasterizer, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl, wgsl

HLSL = """
StructuredBuffer<uint> second : register(t1);
StructuredBuffer<uint> first : register(t0);
RWStructuredBuffer<uint> sum : register(u1);
RWStructuredBuffer<uint> difference : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    sum[id.x] = first[id.x] + second[id.x];
    difference[id.x] = first[id.x] - second[id.x];
}
"""

WGSL = """
@group(0) @binding(0) var<storage, read> first: array<u32>;
@group(0) @binding(1) var<storage, read> second: array<u32>;
@group(0) @binding(2) var<storage, read_write> difference: array<u32>;
@group(0) @binding(3) var<storage, read_write> sum: array<u32>;
@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    sum[id.x] = first[id.x] + second[id.x];
    difference[id.x] = first[id.x] - second[id.x];
}
"""

RASTER = """
StructuredBuffer<float4> colors : register(t0);
struct Params { uint index; };
ConstantBuffer<Params> params : register(b0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target { return colors[params.index]; }
"""


def upload(values, stride=4, fmt="I"):
    data = struct.pack("{0}{1}".format(len(values), fmt), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def read(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("{0}I".format(buffer.size // 4), readback.readback()))


class NamedBindingsTests(unittest.TestCase):
    def test_reflection(self):
        shader = hlsl.compile(HLSL)
        self.assertEqual(
            shader.reflection,
            {"first": ("srv", 0), "second": ("srv", 1), "difference": ("uav", 0), "sum": ("uav", 1)},
        )
        self.assertEqual(wgsl.compile(WGSL).reflection["sum"], ("uav", 1))

    def test_compute_by_name(self):
        for shader in (hlsl.compile(HLSL), wgsl.compile(WGSL)):
            first = upload([10, 20, 30, 40])
            second = upload([1, 2, 3, 4])
            total = upload([0] * 4)
            difference = upload([0] * 4)
            compute = Compute(shader, bindings={"sum": total, "second": second, "difference": difference, "first": first})
            compute.dispatch(1, 1, 1)
            self.assertEqual(read(total), [11, 22, 33, 44])
            self.assertEqual(read(difference), [9, 18, 27, 36])
            compute.bind("first", upload([100, 200, 300, 400]))
            compute.dispatch(1, 1, 1)
            self.assertEqual(read(total), [101, 202, 303, 404])
            with self.assertRaises(ValueError):
                compute.bind("nope", first)

    def test_errors(self):
        shader = hlsl.compile(HLSL)
        a = upload([0] * 4)
        with self.assertRaisesRegex(ValueError, "no resource called 'frist'"):
            Compute(shader, bindings={"frist": a})
        with self.assertRaisesRegex(ValueError, r"t0 \('first'\)"):
            Compute(shader, bindings={"second": a})
        with self.assertRaises(ValueError):
            Compute(shader, srv=[a], bindings={"second": a})
        with self.assertRaises(ValueError):
            Compute(shader, srv=[a, a], uav=[a, a]).bind("first", a)

    def test_rasterizer_by_name(self):
        target = Texture2D(8, 8, R8G8B8A8_UNORM)
        colors = upload([0, 0, 0, 1, 0, 1, 0, 1], stride=16, fmt="f")
        params = Buffer(256, HEAP_UPLOAD)
        params.upload(struct.pack("I", 1))
        try:
            rasterizer = Rasterizer(
                hlsl.compile(RASTER, "vs", "vs_6_0"),
                hlsl.compile(RASTER, "ps", "ps_6_0"),
                rtv=[target],
                bindings={"params": params, "colors": colors},
            )
        except NotImplementedError as e:
            self.skipTest(str(e))
        rasterizer.draw(3)
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        self.assertEqual(readback.readback2d(target.row_pitch, 8, 8, 4)[:4], b"\x00\xff\x00\xff")
