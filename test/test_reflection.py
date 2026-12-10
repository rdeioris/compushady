import struct
import unittest

import compushady
import compushady.config
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute
from compushady.shaders import ShaderBlob, hlsl, msl, wgsl

compushady.config.set_debug(True)

HLSL = """
struct Params { uint bias; };
struct Push { uint scale; uint3 offset; float4x4 transform; float4 weights[2]; };
ConstantBuffer<Params> params : register(b0);
StructuredBuffer<uint> input : register(t0);
RWStructuredBuffer<uint> output : register(u0);
RWStructuredBuffer<uint> extra : register(u1);
[[vk::push_constant]] ConstantBuffer<Push> push;
[numthreads(4, 2, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = input[id.x] * push.scale + push.offset.y + params.bias + uint(push.transform[0][0] + push.weights[1].y);
    extra[id.x] = id.x;
}
"""

WGSL = """
struct Params { bias: u32 }
struct Push { scale: u32, offset: vec3<u32>, transform: mat4x4<f32>, weights: array<vec4<f32>, 2> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read_write> extra: array<u32>;
var<immediate> push: Push;
@compute @workgroup_size(4, 2, 1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    output[id.x] = input[id.x] * push.scale + push.offset.y + params.bias + u32(push.transform[0][0] + push.weights[1].y);
    extra[id.x] = id.x;
}
"""

RASTER = """
Texture2D<float4> textures[4] : register(t0);
SamplerState smp : register(s0);
float4 vs(uint id : SV_VertexID) : SV_Position { return float4(id, 0, 0, 1); }
float4 ps(float4 p : SV_Position) : SV_Target { return textures[2].Sample(smp, p.xy) + textures[1].Sample(smp, p.xy); }
"""


def uints(values):
    buffer = Buffer(4 * len(values), stride=4)
    staging = Buffer(buffer.size, HEAP_UPLOAD)
    staging.upload(struct.pack("<{0}I".format(len(values)), *values))
    staging.copy_to(buffer)
    return buffer


def read(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<{0}I".format(buffer.size // 4), readback.readback()))


def sources():
    return (("hlsl", hlsl.compile(HLSL)), ("wgsl", wgsl.compile(WGSL)))


class ReflectionTests(unittest.TestCase):
    def test_stage_entry_point_and_threads(self):
        for language, shader in sources():
            with self.subTest(language=language):
                self.assertEqual(shader.stage, "compute")
                self.assertEqual(shader.entry_point, "main")
                self.assertEqual(shader.thread_group_size, (4, 2, 1))
                self.assertEqual(shader.info.entry_point, "main")

    def test_bindings(self):
        for language, shader in sources():
            with self.subTest(language=language):
                self.assertEqual(
                    [tuple(b) for b in shader.bindings],
                    [("cbv", 0, "params", 1), ("srv", 0, "input", 1), ("uav", 0, "output", 1), ("uav", 1, "extra", 1)],
                )
                self.assertEqual(shader.bindings[3].kind, "uav")
                self.assertEqual(shader.bindings[3].name, "extra")

    def test_push_members(self):
        for language, shader in sources():
            with self.subTest(language=language):
                members = dict((m.name, m) for m in shader.push_members)
                self.assertEqual([m.name for m in shader.push_members], ["scale", "offset", "transform", "weights"])
                self.assertEqual([m.type for m in shader.push_members], ["uint", "uint3", "float4x4", "float4[2]"])
                self.assertEqual((members["scale"].offset, members["scale"].size), (0, 4))
                self.assertEqual(members["offset"].size, 12)
                self.assertEqual(members["transform"].size, 64)
                self.assertEqual((members["transform"].scalar, members["transform"].components, members["transform"].vectors), ("float", 4, 4))
                self.assertEqual((members["weights"].size, members["weights"].stride), (32, 16))
                self.assertEqual(shader.info.push_name, "push")
                self.assertEqual(shader.push_size % 4, 0)
                self.assertEqual(shader.push_size, members["weights"].offset + 32)

    def test_pack_push(self):
        for language, shader in sources():
            with self.subTest(language=language):
                members = dict((m.name, m) for m in shader.push_members)
                data = shader.pack_push(scale=3, offset=(0, 7, 0), weights=[[0, 0, 0, 0], [0, 4.0, 0, 0]])
                self.assertEqual(len(data), shader.push_size)
                self.assertEqual(data[0:4], struct.pack("<I", 3))
                offset = members["offset"].offset
                self.assertEqual(data[offset:offset + 12], struct.pack("<3I", 0, 7, 0))
                weights = members["weights"].offset
                self.assertEqual(data[weights:weights + 32], struct.pack("<8f", 0, 0, 0, 0, 0, 4.0, 0, 0))
                transform = members["transform"].offset
                self.assertEqual(data[transform:transform + 64], bytes(64))
                # flat sequences and bytes
                flat = shader.pack_push(transform=range(16), weights=struct.pack("<f", 1.5))
                self.assertEqual(flat[transform:transform + 64], struct.pack("<16f", *range(16)))
                self.assertEqual(flat[weights:weights + 32], struct.pack("<f", 1.5) + bytes(28))
                self.assertEqual(shader.pack_push(), bytes(shader.push_size))

    def test_pack_push_errors(self):
        shader = wgsl.compile(WGSL)
        with self.assertRaisesRegex(ValueError, "no member called 'nope'.*scale, offset, transform, weights"):
            shader.pack_push(nope=1)
        with self.assertRaisesRegex(ValueError, "'offset' \\(uint3\\) takes 3 values, got 2"):
            shader.pack_push(offset=(1, 2))
        with self.assertRaisesRegex(ValueError, "5 bytes for push constant 'scale'"):
            shader.pack_push(scale=bytes(5))
        with self.assertRaisesRegex(ValueError, "'scale'"):
            shader.pack_push(scale=-1)
        with self.assertRaisesRegex(ValueError, "'scale'"):
            shader.pack_push(scale=1.5)

    def test_packed_push_reaches_the_shader(self):
        for language, shader in sources():
            with self.subTest(language=language):
                params = Buffer(256, HEAP_UPLOAD)
                params.upload(struct.pack("<I", 100))
                source, output, extra = uints([1, 2, 3, 4]), uints([0] * 4), uints([9] * 4)
                compute = Compute(shader, cbv=[params], srv=[source], uav=[output, extra], push_size=shader.push_size)
                transform = [0.0] * 16
                transform[0] = 2.0
                compute.dispatch(1, 1, 1, shader.pack_push(scale=3, offset=(0, 7, 0), transform=transform, weights=[(0, 0, 0, 0), (0, 4, 0, 0)]))
                # input * 3 + 7 + 100 + (2 + 4)
                self.assertEqual(read(output), [116, 119, 122, 125])
                self.assertEqual(read(extra), [0, 1, 2, 3])

    def test_fewer_resources_than_declared(self):
        for language, shader in sources():
            params = Buffer(256, HEAP_UPLOAD)
            source, output, extra = uints([1, 2, 3, 4]), uints([0] * 4), uints([0] * 4)
            cases = (
                ("u1", dict(cbv=[params], srv=[source], uav=[output])),
                ("t0", dict(cbv=[params], uav=[output, extra])),
                ("b0", dict(srv=[source], uav=[output, extra])),
                ("u0", dict(cbv=[params], srv=[source])),
            )
            for missing, lists in cases:
                with self.subTest(language=language, missing=missing):
                    with self.assertRaisesRegex(ValueError, "no resource for .*{0}.*none (is|are) bound".format(missing)):
                        Compute(shader, push_size=shader.push_size, **lists)

    def test_precompiled_blobs(self):
        compiled = hlsl.compile(HLSL)
        blob = ShaderBlob(bytes(compiled))
        blob.binary_type = compiled.binary_type
        blob.entry_point = "main"
        self.assertEqual(blob.stage, "compute")
        self.assertEqual(blob.thread_group_size, (4, 2, 1))
        kinds = [(b.kind, b.slot, b.count) for b in blob.bindings]
        if compushady.get_backend().name == "d3d12":
            # DXIL: the push constants are one more constant buffer, nothing says which
            self.assertEqual(kinds, [("cbv", 0, 1), ("cbv", 1, 1), ("srv", 0, 1), ("uav", 0, 1), ("uav", 1, 1)])
            self.assertEqual((blob.push_size, blob.push_members), (0, ()))
            self.assertEqual(blob.pack_push(), b"")
        else:
            self.assertEqual(kinds, [("cbv", 0, 1), ("srv", 0, 1), ("uav", 0, 1), ("uav", 1, 1)])
            self.assertEqual(blob.push_size, compiled.push_size)
            self.assertEqual(blob.push_members, compiled.push_members)
        # bytes with nothing attached: the format is found from the header
        self.assertEqual(compushady._native.shader_info(bytes(compiled)).bindings, blob.bindings)

    def test_stages_and_arrays(self):
        vs = hlsl.compile(RASTER, "vs", "vs_6_0")
        self.assertEqual((vs.stage, vs.thread_group_size, vs.bindings, vs.push_size), ("vertex", None, (), 0))
        ps = hlsl.compile(RASTER, "ps", "ps_6_0")
        self.assertEqual(ps.stage, "pixel")
        self.assertEqual([tuple(b) for b in ps.bindings], [("srv", 0, "textures", 4), ("sampler", 0, "smp", 1)])

    def test_formats_that_are_not_reflected(self):
        with self.assertRaises(NotImplementedError):
            msl.compile("kernel void main() {}", (1, 1, 1)).stage
        with self.assertRaises(ValueError):
            compushady._native.shader_info(b"neither SPIR-V nor DXIL")


if __name__ == "__main__":
    unittest.main()
