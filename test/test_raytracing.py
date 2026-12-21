import asyncio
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
    CommandList,
    HitGroup,
    RayTracer,
    TLASInstance,
    Texture2D,
)
from compushady.formats import R8G8B8A8_UNORM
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


COVER_LIBRARY = """
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"""


def gpu_buffer(data, stride=0):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


def words(values, heap=None):
    data = struct.pack("<%dI" % len(values), *values)
    if heap == HEAP_UPLOAD:
        buffer = Buffer(len(data), HEAP_UPLOAD)
        buffer.upload(data)
        return buffer
    return gpu_buffer(data, stride=4)


def read_words(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<%dI" % (buffer.size // 4), readback.readback()))


def cover_of(count, length):
    return [i + 1 if i < count else 0xFFFFFFFF for i in range(length)]


class RayTracingTests(unittest.TestCase):
    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing pipelines need the d3d12, vulkan or metal backend")

    def _raytracer(self, library=LIBRARY, **kwargs):
        try:
            return RayTracer(hlsl.compile(library, target_type=SHADER_TARGET_TYPE_LIB), **kwargs)
        except NotImplementedError as e:
            self.skipTest(str(e))

    def _cover(self, cover, dims):
        return self._raytracer(library=COVER_LIBRARY, uav=[cover, dims], raygen="raygen")

    def test_rays_indirect_zero_sizes(self):
        args = words([0, 5, 1, 5, 0, 1, 5, 5, 0], HEAP_UPLOAD)
        cover, dims = words([0xFFFFFFFF] * 64), words([0xFFFFFFFF] * 4)
        cover2, dims2 = words([0xFFFFFFFF] * 64), words([0xFFFFFFFF] * 4)
        raytracer = self._cover(cover, dims)
        cl = CommandList()
        for offset in (0, 12, 24):
            cl.dispatch_rays_indirect(raytracer, args, offset)
        raytracer.bind_uav(0, cover2)
        raytracer.bind_uav(1, dims2)
        cl.dispatch_rays(raytracer, 2, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_words(cover), [0xFFFFFFFF] * 64)
        self.assertEqual(read_words(dims), [0xFFFFFFFF] * 4)
        self.assertEqual(read_words(cover2), cover_of(2, 64))
        self.assertEqual(read_words(dims2), [2, 1, 1, 0xFFFFFFFF])

    def test_rays_indirect_refusals(self):
        args = words([2, 1, 1, 0, 0, 0, 0, 0])
        cover, dims = words([0xFFFFFFFF] * 64), words([0xFFFFFFFF] * 4)
        raytracer = self._cover(cover, dims)
        cl = CommandList()
        for what, call in (
            ("unaligned", lambda: cl.dispatch_rays_indirect(raytracer, args, 2)),
            ("too small", lambda: cl.dispatch_rays_indirect(raytracer, args, 24)),
            ("overflow", lambda: cl.dispatch_rays_indirect(raytracer, args, 2**64 - 4)),
            ("readback", lambda: cl.dispatch_rays_indirect(raytracer, Buffer(32, HEAP_READBACK), 0)),
            ("texture", lambda: cl.dispatch_rays_indirect(raytracer, Texture2D(16, 16, R8G8B8A8_UNORM), 0)),
            ("push", lambda: cl.dispatch_rays_indirect(raytracer, args, 0, b"\0\0\0\0")),
        ):
            with self.assertRaises(ValueError, msg=what):
                call()
        # Inside a render pass (review M-7); sparse and other-device arguments are left to the
        # Rust tests (an erratum, Task 8).
        target = Texture2D(16, 16, R8G8B8A8_UNORM)
        cl.begin_render([(target, (0.0, 0.0, 0.0, 1.0))])
        with self.assertRaises(ValueError, msg="in a pass"):
            cl.dispatch_rays_indirect(raytracer, args, 0)
        cl.end_render()
        cl.dispatch_rays_indirect(raytracer, args, 0)
        cl.submit().wait()
        self.assertEqual(read_words(cover), cover_of(2, 64))
        self.assertEqual(read_words(dims), [2, 1, 1, 0xFFFFFFFF])

    def test_rays_indirect_one_shot_forms(self):
        self.assertEqual(compushady.DISPATCH_RAYS_ARGS_SIZE, 12)
        args = words([0, 0, 0, 0, 13, 7, 2, 0])
        for form in ("wait", "submit", "async"):
            cover, dims = words([0xFFFFFFFF] * 256), words([0xFFFFFFFF] * 4)
            raytracer = self._cover(cover, dims)
            if form == "wait":
                raytracer.dispatch_rays_indirect(args, 16)
            elif form == "submit":
                raytracer.dispatch_rays_indirect_submit(args, 16).wait()
            else:
                asyncio.run(raytracer.dispatch_rays_indirect_async(args, 16))
            self.assertEqual(read_words(cover), cover_of(182, 256), form)
            self.assertEqual(read_words(dims), [13, 7, 2, 0xFFFFFFFF], form)

    def test_hit_groups_miss_and_callables(self):
        self._hit_groups_miss_and_callables(LIBRARY)

    def test_hit_objects(self):
        self.assertIsInstance(compushady.get_current_device().has_hit_objects, bool)
        trace = "TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);"
        self.assertIn(trace, LIBRARY)
        self._hit_groups_miss_and_callables(LIBRARY.replace(
            trace,
            "dx::HitObject hit = dx::HitObject::" + trace
            + "dx::MaybeReorderThread(hit); dx::HitObject::Invoke(hit, payload); if (hit.IsMiss() != (i == 2)) payload.value = -5;",
        ))

    def _hit_groups_miss_and_callables(self, library):
        triangle = gpu_buffer(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        try:
            blas = BLAS(triangle)
        except NotImplementedError as e:
            self.skipTest(str(e))
        far = (1, 0, 0, 50, 0, 1, 0, 0, 0, 0, 1, 0)
        tlas = TLAS([TLASInstance(blas, id=3), TLASInstance(blas, far, id=4, hit_group=1)])
        out = Buffer(12, stride=4)
        raytracer = self._raytracer(
            library=library,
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
