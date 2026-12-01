"""Acceleration structures on command lists (spec 2026-11-28-ray-tracing-design §7 tests 1, 5, 6)."""
import struct
import unittest

import compushady
from compushady import (
    BLAS,
    HEAP_READBACK,
    HEAP_UPLOAD,
    INDEX_U32,
    INSTANCE_NO_CULL,
    TLAS,
    UPDATE,
    Buffer,
    CommandList,
    Compute,
    GeometryDesc,
    Rasterizer,
    Texture2D,
    TLASInstance,
    TriangleGeometry,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import hlsl

QUERY = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(2 * id.x + 0.25, 10, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    uint o = id.x * 3;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        result[o] = q.CommittedRayT();
        result[o + 1] = q.CommittedPrimitiveIndex();
        result[o + 2] = q.CommittedInstanceID();
    }
    else
    {
        result[o] = -1;
    }
}
"""


def gpu_buffer(data, stride=0):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def trace(tlas, count):
    """[(t, primitive, id)] of one ray per block, straight down from y = 10."""
    out = Buffer(12 * count, stride=4)
    # RayQuery needs shader model 6.5; hlsl.compile's default target is cs_6_0.
    Compute(hlsl.compile(QUERY, "main", "cs_6_5"), srv=[tlas], uav=[out]).dispatch(count, 1, 1)
    readback = Buffer(out.size, HEAP_READBACK)
    out.copy_to(readback)
    values = struct.unpack("%df" % (3 * count), readback.readback())
    return [values[i * 3 : i * 3 + 3] for i in range(count)]


class AccelTests(unittest.TestCase):
    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing needs the d3d12, vulkan or metal backend")
        # There is no capabilities binding in Python: a device without ray tracing refuses the
        # TLAS with COMPUSHADY_ERROR_UNSUPPORTED, which _native raises as NotImplementedError.
        try:
            TLAS(max_instances=1)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_batched_builds(self):
        """Test 1: BLASes over one shared vertex and index buffer, built in one list."""
        count = 16
        vertices, indices = [], []
        for k in range(count):
            x = 2.0 * k
            vertices += [x, 0, 0, x + 1, 0, 0, x, 0, 1]
            indices += [0, 0, 0, 0, 1, 2]
        vb = gpu_buffer(struct.pack("%df" % len(vertices), *vertices))
        ib = gpu_buffer(struct.pack("%dI" % len(indices), *indices))
        desc = GeometryDesc.triangles(3, index_format=INDEX_U32, max_indices=6)
        blases = [BLAS(descs=[desc]) for _ in range(count)]
        tlas = TLAS(max_instances=count)
        lst = CommandList()
        for k, b in enumerate(blases):
            lst.build_blas(b, [TriangleGeometry(vb, 3, vertex_offset=36 * k, index_buffer=ib, index_count=6, index_offset=24 * k)])
        lst.build_tlas(tlas, [TLASInstance(b, id=1000 + k) for k, b in enumerate(blases)])
        lst.submit().wait()
        for k, (t, primitive, instance) in enumerate(trace(tlas, count)):
            self.assertAlmostEqual(t, 10.0, places=5)
            self.assertEqual((primitive, instance), (1.0, 1000.0 + k))

    def test_updates(self):
        """Test 5: a BLAS update after its vertices move, a TLAS update after its instance moves."""
        vb = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        blas = BLAS(descs=[GeometryDesc.triangles(3)], allow_update=True)
        blas.build([TriangleGeometry(vb, 3)])
        tlas = TLAS(blas, allow_update=True)
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 10.0, places=5)
        staging = Buffer(36, HEAP_UPLOAD)
        staging.upload(struct.pack("9f", 0, 1, 0, 1, 1, 0, 0, 1, 1))
        staging.copy_to(vb)
        lst = CommandList()
        lst.build_blas(blas, [TriangleGeometry(vb, 3)], mode=UPDATE)
        lst.build_tlas(tlas, [TLASInstance(blas)], mode=UPDATE)
        lst.submit().wait()
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 9.0, places=5)
        tlas.update([TLASInstance(blas, transform=(1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 0))])
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 7.0, places=5)
        fixed = BLAS(descs=[GeometryDesc.triangles(3)])
        fixed.build([TriangleGeometry(vb, 3)])
        with self.assertRaises(ValueError):
            fixed.build([TriangleGeometry(vb, 3)], mode=UPDATE)
        with self.assertRaises(ValueError):
            tlas.update([TLASInstance(fixed)])

    def test_tlas_build_and_update_take_a_generator(self):
        vb = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        blas = BLAS(descs=[GeometryDesc.triangles(3)], allow_update=True)
        blas.build([TriangleGeometry(vb, 3)])
        tlas = TLAS(max_instances=1, allow_update=True)
        tlas.build(TLASInstance(blas) for _ in range(1))
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 10.0, places=5)
        tlas.update(TLASInstance(blas, transform=(1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 0)) for _ in range(1))
        self.assertAlmostEqual(trace(tlas, 1)[0][0], 8.0, places=5)

    def test_ray_queries_in_a_rasterizer(self):
        """Test 6: a quad over the left half of a 16x16 target."""
        quad = [0, 0, 0, 0.5, 0, 0, 0, 1, 0, 0.5, 0, 0, 0.5, 1, 0, 0, 1, 0]
        vb = gpu_buffer(struct.pack("18f", *quad))
        tlas = TLAS(TLASInstance(BLAS(vb, vertex_count=6), flags=INSTANCE_NO_CULL))
        target = Texture2D(16, 16, R8G8B8A8_UNORM)
        source = RASTER
        try:
            r = Rasterizer(hlsl.compile(source, "vs", "vs_6_5"), hlsl.compile(source, "ps", "ps_6_5"), rtv=[target], srv=[tlas])
        except NotImplementedError as e:
            self.skipTest(str(e))
        r.draw(3)
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        pixels = readback.readback2d(target.row_pitch, 16, 16, 4)
        for y in range(16):
            for x in range(16):
                self.assertEqual(pixels[(y * 16 + x) * 4], 255 if x < 8 else 0, (x, y))


RASTER = """
RaytracingAccelerationStructure scene : register(t0);

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}

float4 ps(float4 position : SV_Position) : SV_Target
{
    RayDesc ray;
    ray.Origin = float3(position.x / 16.0, position.y / 16.0, 1);
    ray.Direction = float3(0, 0, -1);
    ray.TMin = 0;
    ray.TMax = 10;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float4(1, 1, 1, 1) : float4(0, 0, 0, 1);
}
"""
