"""Cluster acceleration structures (VK_NV_cluster_acceleration_structure)."""
import struct
import unittest

import compushady
from compushady import BLAS, HEAP_READBACK, HEAP_UPLOAD, TLAS, Buffer, Cluster, Clusters, CommandList, Compute, TLASInstance
from compushady.shaders import hlsl

QUERY = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float2> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(4 * id.x + 0.25, 100, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 1000;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    result[id.x] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float2(100 - q.CommittedRayT(), q.CommittedGeometryIndex()) : float2(-1, -1);
}
"""
COUNT = 4


def gpu_buffer(data, stride=0):
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buffer = Buffer(len(data), stride=stride)
    staging.copy_to(buffer)
    return buffer


class ClusterTests(unittest.TestCase):
    def test_without_clusters_it_says_so(self):
        device = compushady.get_current_device()
        if device.has_cluster_acceleration:
            self.assertGreaterEqual(device.cluster_limits().max_triangles, 64)
            return
        self.assertIsNone(device.cluster_limits())
        with self.assertRaises(NotImplementedError):
            Clusters(1, 3, 1)

    def test_rays_see_the_selected_clusters(self):
        if not compushady.get_current_device().has_cluster_acceleration:
            self.skipTest("no cluster acceleration structures on this device")
        positions, indices, items = [], [], []
        for k in range(COUNT):
            positions += [4.0 * k, 1.0 + k, 0.0, 4.0 * k + 1, 1.0 + k, 0.0, 4.0 * k, 1.0 + k, 1.0]
            indices += [0, 1, 2]
            items.append(Cluster(3, 1, first_vertex=3 * k, first_index=3 * k, geometry=k, id=k))
        vertices = gpu_buffer(struct.pack("<{0}f".format(len(positions)), *positions))
        for size, code in ((1, "B"), (2, "H"), (4, "I")):
            packed = struct.pack("<{0}{1}".format(len(indices), code), *indices)
            index_buffer = gpu_buffer(packed + bytes(-len(packed) % 4))
            clusters = Clusters(COUNT, 3, 1, max_geometry=COUNT - 1)
            self.assertEqual(clusters.address(2), clusters.address() + 2 * clusters.slot_size)
            self.assertGreaterEqual(clusters.size, COUNT * clusters.slot_size)
            blas = BLAS.of_clusters(clusters, COUNT)
            tlas = TLAS(max_instances=1)
            output = Buffer(8 * COUNT, stride=8)
            compute = Compute(hlsl.compile(QUERY, "main", "cs_6_5"), srv=[tlas], uav=[output])
            addresses = gpu_buffer(struct.pack("<3Q", 0, clusters.address(3), clusters.address(1)))
            for n, (selection, seen) in enumerate((({"slots": [0, 2]}, (0, 2)), ({"addresses": addresses, "offset": 8, "count": 2}, (1, 3)))):
                commands = CommandList()
                if n == 0:
                    commands.build_clusters(clusters, items[:1], vertices, index_buffer, index_size=size)
                    commands.build_clusters(clusters, items[1:], vertices, index_buffer, index_size=size, first=1)
                commands.build_cluster_blas(blas, **selection)
                commands.build_tlas(tlas, [TLASInstance(blas)])
                commands.dispatch(compute, COUNT, 1, 1)
                commands.submit().wait()
                readback = Buffer(output.size, HEAP_READBACK)
                output.copy_to(readback)
                got = struct.unpack("<{0}f".format(2 * COUNT), readback.readback())
                for k in range(COUNT):
                    want = (1.0 + k, float(k)) if k in seen else (-1.0, -1.0)
                    self.assertAlmostEqual(got[2 * k], want[0], places=3)
                    self.assertEqual(got[2 * k + 1], want[1])

    def test_refusals(self):
        if not compushady.get_current_device().has_cluster_acceleration:
            self.skipTest("no cluster acceleration structures on this device")
        clusters = Clusters(2, 3, 1)
        blas = BLAS.of_clusters(clusters, 1)
        data = gpu_buffer(bytes(64))
        commands = CommandList()
        with self.assertRaises(ValueError):
            commands.build_cluster_blas(blas)
        with self.assertRaises(ValueError):
            commands.build_cluster_blas(blas, slots=[0])  # never built
        with self.assertRaises(ValueError):
            commands.build_clusters(clusters, [Cluster(3, 1)], data, data, index_size=3)
        with self.assertRaises(ValueError):
            commands.build_clusters(clusters, [Cluster(4, 1)], data, data)
        with self.assertRaises(ValueError):
            BLAS.of_clusters(clusters, 0)


if __name__ == "__main__":
    unittest.main()
