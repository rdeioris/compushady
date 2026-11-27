import struct
import unittest

import compushady
from compushady import (
    BLAS,
    HEAP_READBACK,
    HEAP_UPLOAD,
    SHADER_TARGET_TYPE_LIB,
    TLAS,
    Buffer,
    HitGroup,
    RayTracer,
    TLASInstance,
)
from compushady.shaders import hlsl

LIBRARY = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

struct Payload { float value; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    float3 origins[3] = { float3(0.25, 5, 0.25), float3(50.25, 5, 0.25), float3(-50, 5, 0) };
    RayDesc ray;
    ray.Origin = origins[i];
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    result[i] = payload.value;
}

[shader("miss")]
void miss(inout Payload payload) { payload.value = -1; }

[shader("closesthit")]
void first(inout Payload payload, BuiltInTriangleIntersectionAttributes a)
{
    payload.value = InstanceID();
    CallShader(0, payload);
}

[shader("closesthit")]
void second(inout Payload payload, BuiltInTriangleIntersectionAttributes a)
{
    payload.value = InstanceID();
    CallShader(1, payload);
}

[shader("callable")] void plus_hundred(inout Payload p) { p.value += 100; }
[shader("callable")] void plus_two_hundred(inout Payload p) { p.value += 200; }
"""


def gpu_buffer(data):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data))
    staging.copy_to(buffer)
    return buffer


class RayTracingTests(unittest.TestCase):
    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing pipelines need the d3d12, vulkan or metal backend")

    def _raytracer(self, **kwargs):
        try:
            return RayTracer(hlsl.compile(LIBRARY, target_type=SHADER_TARGET_TYPE_LIB), **kwargs)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_hit_groups_miss_and_callables(self):
        triangle = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        try:
            blas = BLAS(triangle)
        except NotImplementedError as e:
            self.skipTest(str(e))
        far = (1, 0, 0, 50, 0, 1, 0, 0, 0, 0, 1, 0)
        tlas = TLAS([TLASInstance(blas, id=3), TLASInstance(blas, far, id=4, hit_group=1)])
        out = Buffer(12, stride=4)
        raytracer = self._raytracer(
            srv=[tlas],
            uav=[out],
            raygen="raygen",
            miss=["miss"],
            hit_groups=["first", HitGroup(closest_hit="second")],
            callable=["plus_hundred", "plus_two_hundred"],
        )
        raytracer.dispatch_rays(3, 1, 1)
        readback = Buffer(12, HEAP_READBACK)
        out.copy_to(readback)
        self.assertEqual(struct.unpack("3f", readback.readback()), (103.0, 204.0, -1.0))

    def test_rebuild_tlas(self):
        triangle = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        try:
            blas = BLAS(triangle)
        except NotImplementedError as e:
            self.skipTest(str(e))
        tlas = TLAS(blas, max_instances=2)
        tlas.build([TLASInstance(blas, id=7)])
        with self.assertRaises(ValueError):
            tlas.build([blas, blas, blas])

    def test_unknown_entry_point(self):
        triangle = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        try:
            blas = BLAS(triangle)
        except NotImplementedError as e:
            self.skipTest(str(e))
        tlas = TLAS(blas)
        with self.assertRaises(ValueError):
            self._raytracer(srv=[tlas], uav=[Buffer(12, stride=4)], raygen="nope")
