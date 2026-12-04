"""Reusable command lists (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md
§7, §8 test 14 for Python: tests 1, 2, 4 and 10), recorded once with
``CommandList(reusable=True)`` and ``finish()``, then submitted many times. TLAS transforms
written by the GPU (spec docs/superpowers/specs/2026-12-03-gpu-tlas-transforms-design.md §7
test 11: tests 1 and 6's refusal) and ``TlasInstances.write_range``."""
import asyncio
import struct
import unittest

import compushady
import compushady.config
from compushady import (
    BLAS,
    BUILD,
    Buffer,
    CommandList,
    Compute,
    DescriptorHeap,
    HEAP_READBACK,
    HEAP_UPLOAD,
    HeapAccess,
    TLAS,
    TLASInstance,
    TlasInstances,
    UPDATE,
)
from compushady.shaders import hlsl

compushady.config.set_debug(True)

COUNT = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { data[0] += 1; }
"""

DOUBLE = """
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2; }
"""

ADD = """
cbuffer Record : register(b0) { uint value; };
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { data[0] += value; }
"""

HEAP_COUNT = """
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(1, 1, 1)]
void main()
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[0] += 1;
}
"""

# A ray from the origin along +x: result gets the hit distance and the instance id, or -1.
RAY_X = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(1, 0, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    result[0] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
    result[1] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? (float)q.CommittedInstanceID() : -1;
}
"""

# About 50 ms on a desktop GPU with 64 groups.
LONG = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = data[id.x] + id.x;
    for (uint i = 0; i < 26214400; i++)
        v = v * 1664525u + 1013904223u;
    data[id.x] = v;
}
"""


def gpu_u32(values):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=4)
    staging.copy_to(buf)
    return buf


def read(buf, fmt="I"):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%d%s" % (buf.size // 4, fmt), rb.readback()))


def unit_box():
    """The 36 vertices (12 triangles) of the box [-0.5, 0.5]^3."""
    vertices = []
    for axis in range(3):
        for side in (-0.5, 0.5):
            u, w = (axis + 1) % 3, (axis + 2) % 3
            for a, b in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                p = [0.0] * 3
                p[axis], p[u], p[w] = side, a, b
                vertices += p
    return vertices


def at(blas, x, id):
    """The box moved to ``x`` on the x axis."""
    return TLASInstance(blas, transform=(1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0), id=id)


class ReusableTests(unittest.TestCase):
    def setUp(self):
        if not compushady.get_current_device().has_reusable_lists:
            self.skipTest("no reusable command lists on this device")

    def counter(self):
        data = gpu_u32([0])
        return Compute(hlsl.compile(COUNT), uav=[data]), data

    def test_counter_runs_once_per_submit(self):
        """Test 1: 5 submissions without waiting count 5."""
        count, data = self.counter()
        cl = CommandList(reusable=True)
        cl.dispatch(count, 1, 1, 1)
        recorded = cl.finish()
        fences = [recorded.submit() for _ in range(5)]
        fences[-1].wait()
        self.assertEqual(read(data), [5])
        asyncio.run(recorded.submit_async())
        self.assertEqual(read(data), [6])

    def test_upload_between_submits(self):
        """Test 2: an upload copied and doubled; each submission reads the upload of its time."""
        upload = Buffer(256, HEAP_UPLOAD)
        src = gpu_u32([0] * 64)
        dst = gpu_u32([0] * 64)
        cl = CommandList(reusable=True)
        cl.copy(upload, src)
        cl.dispatch(Compute(hlsl.compile(DOUBLE), srv=[src], uav=[dst]), 1, 1, 1)
        recorded = cl.finish()
        for k in (1, 2, 3):
            values = [k * 100 + i for i in range(64)]
            upload.upload(struct.pack("<64I", *values))
            recorded.submit().wait()
            self.assertEqual(read(dst), [v * 2 for v in values])

    def test_rebinding_does_not_reach_a_finished_list(self):
        """Test 4: a rebind after finish leaves the recorded list on the old buffer."""
        count, a = self.counter()
        b = gpu_u32([0])
        cl = CommandList(reusable=True)
        cl.dispatch(count, 1, 1, 1)
        recorded = cl.finish()
        count.bind_uav(0, b)
        recorded.submit().wait()
        self.assertEqual((read(a), read(b)), ([1], [0]))

    def test_declarations_and_offsets_are_recorded(self):
        """A recorded list keeps its dynamic offsets and heap declarations: each submission
        adds the records at the recorded offsets, and runs the declared heap dispatch again."""
        device = compushady.get_current_device()
        if not device.has_dynamic_constant_buffers:
            self.skipTest("no dynamic constant buffers on this device")
        data = bytearray(1024)
        for i in range(4):
            struct.pack_into("<I", data, i * 256, 1 << (i * 8))
        staging = Buffer(1024, HEAP_UPLOAD)
        staging.upload(bytes(data))
        cb = Buffer(1024)
        staging.copy_to(cb)
        out = gpu_u32([0])
        add = Compute(hlsl.compile(ADD), cbv=[cb], uav=[out], dynamic_cbv=[16])
        cl = CommandList(reusable=True)
        for i in (1, 3):
            cl.set_dynamic_offsets([i * 256])
            cl.dispatch(add, 1, 1, 1)
        heap_data = None
        try:
            heap = DescriptorHeap(4, 0)
        except NotImplementedError:
            heap = None
        if heap is not None:
            heap_data = gpu_u32([0])
            index = heap.add_uav(heap_data)
            heap_count = Compute(hlsl.compile(HEAP_COUNT, target="cs_6_6"), heap=heap, push_size=4)
            cl.heap_accesses([(heap_data, HeapAccess.READ_WRITE)])
            cl.dispatch(heap_count, 1, 1, 1, struct.pack("<I", index))
        recorded = cl.finish()
        for k in (1, 2):
            recorded.submit().wait()
            self.assertEqual(read(out), [k * 0x01000100])
            if heap_data is not None:
                self.assertEqual(read(heap_data), [k])

    def test_labels(self):
        cl = CommandList(reusable=True)
        cl.set_label("frame")
        cl.push_group("tick")
        cl.pop_group()
        recorded = cl.finish()
        self.assertEqual(recorded.label, "frame")
        recorded.set_label("next")
        self.assertEqual(recorded.label, "next")
        for _ in range(2):
            recorded.submit().wait()

    def test_finish_errors(self):
        """Test 9: finish of a plain list, or with a group open, raises ValueError and consumes
        the list; a reusable list submits once like any list."""
        count, data = self.counter()
        plain = CommandList()
        plain.dispatch(count, 1, 1, 1)
        with self.assertRaises(ValueError):
            plain.finish()
        with self.assertRaises(ValueError):
            plain.submit()
        open_group = CommandList(reusable=True)
        open_group.push_group("open")
        with self.assertRaises(ValueError):
            open_group.finish()
        with self.assertRaises(ValueError):
            open_group.pop_group()
        once = CommandList(reusable=True)
        once.dispatch(count, 1, 1, 1)
        once.submit().wait()
        with self.assertRaises(ValueError):
            once.submit()
        with self.assertRaises(ValueError):
            once.finish()
        self.assertEqual(read(data), [1])

    def test_submit_twice_raises(self):
        """A plain list still submits once."""
        cl = CommandList()
        cl.submit().wait()
        with self.assertRaises(ValueError):
            cl.submit()


class ReusableTlasTests(unittest.TestCase):
    """Test 10: TLAS instances rewritten between the submissions of a recorded list."""

    def setUp(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing needs the d3d12, vulkan or metal backend")
        if not compushady.get_current_device().has_reusable_lists:
            self.skipTest("no reusable command lists on this device")
        # No capabilities binding for ray tracing in Python: a device without it refuses the
        # instances with NotImplementedError.
        try:
            self.instances = TlasInstances(2)
        except NotImplementedError as e:
            self.skipTest(str(e))
        self.assertEqual(self.instances.max_instances, 2)
        self.blas = BLAS(self.blas_vertices(), vertex_count=36)
        self.tlas = TLAS(max_instances=2, allow_update=True)
        self.tlas.set_label("scene")
        self.out = gpu_u32([0, 0])
        # RayQuery needs shader model 6.5; hlsl.compile's default target is cs_6_0.
        self.ray = Compute(hlsl.compile(RAY_X, "main", "cs_6_5"), srv=[self.tlas], uav=[self.out])

    def recorded_ray(self, mode):
        cl = CommandList(reusable=True)
        cl.build_tlas_from(self.tlas, self.instances, mode)
        cl.dispatch(self.ray, 1, 1, 1)
        return cl.finish()

    def hit(self):
        return tuple(read(self.out, "f"))

    def assertHit(self, t, id):
        got = self.hit()
        self.assertAlmostEqual(got[0], t, places=3, msg=got)
        self.assertEqual(got[1], id, msg=got)

    def test_moving_instance_between_submits(self):
        self.instances.write([at(self.blas, 2.0, 5)])
        build = CommandList()
        build.build_tlas_from(self.tlas, self.instances, BUILD)
        build.submit().wait()
        recorded = self.recorded_ray(UPDATE)
        for x in (2.0, 3.0, 4.0):
            self.instances.write([at(self.blas, x, 5)])
            recorded.submit().wait()
            self.assertHit(x - 0.5, 5.0)

    def test_count_changes_between_writes(self):
        recorded = self.recorded_ray(BUILD)
        self.instances.write([at(self.blas, 2.0, 1), at(self.blas, 5.0, 2)])
        recorded.submit().wait()
        self.assertHit(1.5, 1.0)
        self.instances.write([at(self.blas, 5.0, 2)])
        recorded.submit().wait()
        self.assertHit(4.5, 2.0)
        self.instances.write([])
        recorded.submit().wait()
        self.assertEqual(self.hit(), (-1.0, -1.0))
        with self.assertRaises(ValueError):
            self.instances.write([self.blas] * 3)

    def test_update_with_another_blas_is_refused_at_submit(self):
        self.instances.write([at(self.blas, 2.0, 1)])
        build = CommandList()
        build.build_tlas_from(self.tlas, self.instances, BUILD)
        build.submit().wait()
        recorded = self.recorded_ray(UPDATE)
        other = BLAS(self.blas_vertices(), vertex_count=36)
        self.instances.write([at(other, 2.0, 1)])
        with self.assertRaises(ValueError) as cm:
            recorded.submit()
        self.assertIn("scene", str(cm.exception))
        # The recorded list is still usable.
        self.instances.write([at(self.blas, 3.0, 1)])
        recorded.submit().wait()
        self.assertHit(2.5, 1.0)

    def blas_vertices(self):
        data = struct.pack("108f", *unit_box())
        staging = Buffer(len(data), HEAP_UPLOAD)
        staging.upload(data)
        vertices = Buffer(len(data))
        staging.copy_to(vertices)
        return vertices

    def test_write_while_in_flight_is_refused(self):
        long = Compute(hlsl.compile(LONG), uav=[gpu_u32([0] * 64 * 64)])
        cl = CommandList(reusable=True)
        cl.dispatch(long, 64, 1, 1)
        cl.build_tlas_from(self.tlas, self.instances, BUILD)
        cl.dispatch(self.ray, 1, 1, 1)
        recorded = cl.finish()
        self.instances.write([at(self.blas, 2.0, 1)])
        fence = recorded.submit()
        with self.assertRaises(ValueError):
            self.instances.write([at(self.blas, 3.0, 1)])
        fence.wait()
        self.assertHit(1.5, 1.0)
        self.instances.write([at(self.blas, 3.0, 1)])

    def test_gpu_transform_moves_hit(self):
        """GPU TLAS transforms, spec test 1: a recorded list copies a transform from a buffer
        that an upload buffer refills between submissions, updates the TLAS and casts a ray."""
        self.instances.write([at(self.blas, 2.0, 5)])
        build = CommandList()
        build.build_tlas_from(self.tlas, self.instances, BUILD)
        build.submit().wait()
        upload = Buffer(48, HEAP_UPLOAD)
        src = Buffer(48)
        cl = CommandList(reusable=True)
        cl.copy(upload, src)
        with self.assertRaises(ValueError):
            cl.write_tlas_transforms(self.instances, src, offset=2, count=1)
        with self.assertRaises(ValueError):
            # count=None is max_instances (2): 96 bytes, past the 48 of src.
            cl.write_tlas_transforms(self.instances, src)
        with self.assertRaises(ValueError):
            cl.write_tlas_transforms(self.instances, src, first=2, count=1)
        with self.assertRaises(ValueError):
            cl.write_tlas_transforms(self.instances, src, first=-1, count=1)
        cl.write_tlas_transforms(self.instances, src, first=1, count=0)
        cl.write_tlas_transforms(self.instances, src, count=1)
        cl.build_tlas_from(self.tlas, self.instances, UPDATE)
        cl.dispatch(self.ray, 1, 1, 1)
        recorded = cl.finish()
        for x in (3.0, 7.0, 4.0):
            upload.upload(struct.pack("<12f", 1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0))
            recorded.submit().wait()
            self.assertHit(x - 0.5, 5.0)

    def test_write_while_transform_write_in_flight_is_refused(self):
        """GPU TLAS transforms, spec test 6: ``write`` and ``write_range`` raise ValueError while
        a submission that only writes transforms runs; afterwards the written transform stays
        until the CPU writes again."""
        self.instances.write([at(self.blas, 2.0, 1)])
        src = Buffer(96)
        staging = Buffer(96, HEAP_UPLOAD)
        staging.upload(struct.pack("<24f", *([0] * 12 + [1, 0, 0, 5.0, 0, 1, 0, 0, 0, 0, 1, 0])))
        staging.copy_to(src)
        long = Compute(hlsl.compile(LONG), uav=[gpu_u32([0] * 64 * 64)])
        cl = CommandList(reusable=True)
        cl.dispatch(long, 64, 1, 1)
        cl.write_tlas_transforms(self.instances, src, offset=48, count=1)
        only_writes = cl.finish()
        fence = only_writes.submit()
        with self.assertRaises(ValueError):
            self.instances.write([at(self.blas, 3.0, 1)])
        with self.assertRaises(ValueError):
            self.instances.write_range(0, [at(self.blas, 3.0, 1)])
        fence.wait()
        trace = self.recorded_ray(BUILD)
        trace.submit().wait()
        self.assertHit(4.5, 1.0)
        self.instances.write_range(0, [at(self.blas, 3.0, 1)])
        trace.submit().wait()
        self.assertHit(2.5, 1.0)

    def test_write_range(self):
        """``write_range`` appends and moves one instance and keeps the others; no holes."""
        self.instances.write([at(self.blas, 4.0, 1)])
        with self.assertRaises(ValueError):
            self.instances.write_range(2, [at(self.blas, 2.0, 2)])
        with self.assertRaises(ValueError):
            self.instances.write_range(1, [at(self.blas, 2.0, 2)] * 2)
        recorded = self.recorded_ray(BUILD)
        self.instances.write_range(1, [at(self.blas, 2.0, 2)])
        recorded.submit().wait()
        self.assertHit(1.5, 2.0)
        self.instances.write_range(1, [at(self.blas, 9.0, 2)])
        recorded.submit().wait()
        self.assertHit(3.5, 1.0)
        self.instances.write_range(0, [])
        recorded.submit().wait()
        self.assertHit(3.5, 1.0)
