import struct
import unittest

import compushady
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Rasterizer, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

# Mesh groups draw vertical tiles of a 32 x 8 target (8 tiles, 4 pixels wide): ms_direct draws
# tile = group ID, ms_amp the tiles the amplification shader picked (bits of push.mask).
SHADER = """
struct Push { uint mask; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<float4> colors : register(t0);

struct Payload { uint ids[8]; };
groupshared Payload payload;
groupshared uint visible;

[numthreads(8, 1, 1)]
void as_main(uint gi : SV_GroupIndex)
{
    if (gi == 0) visible = 0;
    GroupMemoryBarrierWithGroupSync();
    if ((push.mask >> gi) & 1)
    {
        uint slot;
        InterlockedAdd(visible, 1, slot);
        payload.ids[slot] = gi;
    }
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(visible, 1, 1, payload);
}

struct V { float4 pos : SV_Position; };

float4 corner(uint tile, uint i)
{
    float x = -1.0 + 0.25 * (tile + (i >= 2 ? 1 : 0));
    float y = (i == 1 || i == 2) ? 1.0 : -1.0;
    return float4(x, y, 0, 1);
}

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms_direct(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices V v[4], out indices uint3 tri[2])
{
    SetMeshOutputCounts(4, 2);
    v[gi].pos = corner(gid.x, gi);
    if (gi < 2) tri[gi] = gi == 0 ? uint3(0, 1, 2) : uint3(0, 2, 3);
}

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms_amp(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, in payload Payload p, out vertices V v[4], out indices uint3 tri[2])
{
    SetMeshOutputCounts(4, 2);
    v[gi].pos = corner(p.ids[gid.x], gi);
    if (gi < 2) tri[gi] = gi == 0 ? uint3(0, 1, 2) : uint3(0, 2, 3);
}

float4 ps() : SV_Target { return colors[0]; }
"""

TRIANGLE = """
float4 vs(uint id : SV_VertexID) : SV_Position { return 0; }
float4 ps() : SV_Target { return 1; }
"""

RED = (255, 0, 0, 255)


def gpu_buffer(data, stride=0):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


class MeshShaderTests(unittest.TestCase):
    def setUp(self):
        self.limits = compushady.get_current_device().mesh_shader_limits
        if self.limits is None:
            self.skipTest("no mesh shaders on this device")
        self.target = Texture2D(32, 8, R8G8B8A8_UNORM)
        self.colors = gpu_buffer(struct.pack("4f", 1, 0, 0, 1), 16)

    def drawn_tiles(self):
        readback = Buffer(self.target.size, HEAP_READBACK)
        self.target.copy_to(readback)
        pixels = readback.readback2d(self.target.row_pitch, self.target.width, self.target.height, 4)
        tiles = []
        for tile in range(8):
            offset = (4 * 32 + tile * 4 + 2) * 4
            if tuple(pixels[offset : offset + 4]) == RED:
                tiles.append(tile)
        return tiles

    def test_limits(self):
        self.assertGreaterEqual(self.limits.max_output_vertices, 256)
        self.assertGreaterEqual(self.limits.max_payload_size, 16384)
        self.assertEqual(len(self.limits.max_groups_per_dimension), 3)

    def test_legacy_ms_argument(self):
        # rasterizer2 signature: Rasterizer(vs, ps, ms, rtv, ...)
        rasterizer = Rasterizer(
            b"",
            hlsl.compile(SHADER, "ps", "ps_6_5"),
            hlsl.compile(SHADER, "ms_direct", "ms_6_5"),
            [self.target],
            srv=[self.colors],
            push_size=4,
        )
        self.assertTrue(rasterizer.is_mesh)
        rasterizer.clear((0, 0, 0, 1))
        rasterizer.dispatch_mesh(3)
        self.assertEqual(self.drawn_tiles(), [0, 1, 2])
        with self.assertRaises(ValueError):
            rasterizer.draw(3)

    def test_amplification_and_named_bindings(self):
        rasterizer = Rasterizer(
            ms=hlsl.compile(SHADER, "ms_amp", "ms_6_5"),
            ps=hlsl.compile(SHADER, "ps", "ps_6_5"),
            amplification=hlsl.compile(SHADER, "as_main", "as_6_5"),
            rtv=[self.target],
            bindings={"colors": self.colors},
            push_size=4,
        )
        rasterizer.clear((0, 0, 0, 1))
        rasterizer.dispatch_mesh_submit(1, push=struct.pack("I", 0b10100101)).wait()
        self.assertEqual(self.drawn_tiles(), [0, 2, 5, 7])

    def test_indirect(self):
        rasterizer = Rasterizer(
            ms=hlsl.compile(SHADER, "ms_direct", "ms_6_5"),
            ps=hlsl.compile(SHADER, "ps", "ps_6_5"),
            rtv=[self.target],
            srv=[self.colors],
            push_size=4,
        )
        args = gpu_buffer(struct.pack("8I", 1, 1, 1, 0, 5, 1, 1, 0), 4)
        rasterizer.clear((0, 0, 0, 1))
        rasterizer.dispatch_mesh_indirect(args, draw_count=2, stride=16)
        self.assertEqual(self.drawn_tiles(), [0, 1, 2, 3, 4])
        rasterizer.clear((0, 0, 0, 1))
        count = gpu_buffer(struct.pack("I", 1), 4)
        if self.limits.indirect_count:
            rasterizer.dispatch_mesh_indirect(args, draw_count=2, stride=16, count_buffer=count)
            self.assertEqual(self.drawn_tiles(), [0])
        else:
            with self.assertRaises(NotImplementedError):
                rasterizer.dispatch_mesh_indirect(args, draw_count=2, stride=16, count_buffer=count)

    def test_wrong_arguments(self):
        ms = hlsl.compile(SHADER, "ms_direct", "ms_6_5")
        ps = hlsl.compile(SHADER, "ps", "ps_6_5")
        with self.assertRaises(ValueError):
            Rasterizer(hlsl.compile(TRIANGLE, "vs", "vs_6_0"), ps, ms, rtv=[self.target])
        with self.assertRaises(ValueError):
            Rasterizer(ps=ps, amplification=hlsl.compile(SHADER, "as_main", "as_6_5"), rtv=[self.target])
        vertex = Rasterizer(hlsl.compile(TRIANGLE, "vs", "vs_6_0"), hlsl.compile(TRIANGLE, "ps", "ps_6_0"), rtv=[self.target])
        self.assertFalse(vertex.is_mesh)
        with self.assertRaises(ValueError):
            vertex.dispatch_mesh(1)


class MeshShaderUnsupportedTests(unittest.TestCase):
    def test_unsupported(self):
        if compushady.get_current_device().mesh_shader_limits is not None:
            self.skipTest("this device has mesh shaders")
        target = Texture2D(8, 8, R8G8B8A8_UNORM)
        with self.assertRaises(NotImplementedError):
            Rasterizer(b"", b"\x00", ms=b"\x00", rtv=[target])


if __name__ == "__main__":
    unittest.main()
