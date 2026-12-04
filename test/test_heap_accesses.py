"""Declared heap accesses (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §3,
§7): an operation on a heap or bindless pipeline with a declaration (``heap_accesses``,
``set_heap_accesses``) is tracked like a slot operation instead of fenced, with the same
results. Skipped where there are no descriptor heaps."""
import struct
import unittest

import compushady
import compushady.config
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, DescriptorHeap, HeapAccess
from compushady.shaders import hlsl
from unsupported import skip_unsupported

compushady.config.set_debug(True)

WRITE = """
struct Push { uint out_index; uint add; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> o = ResourceDescriptorHeap[push.out_index];
    o[id.x] = id.x * 3 + 1 + push.add;
}
"""

INCREMENT = """
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[id.x] += 1;
}
"""

DOUBLE = """
StructuredBuffer<uint> s : register(t0);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    o[id.x] = s[id.x] * 2;
}
"""


def gpu(values):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=4)
    staging.copy_to(buf)
    return buf


def read(buf):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%dI" % (buf.size // 4), rb.readback()))


@skip_unsupported
class HeapAccessesTests(unittest.TestCase):
    def test_declared_heap_write_then_read(self):
        """Spec §9 test 2: a heap dispatch writes X (declared WRITE), a slot dispatch reads it
        in the same list."""
        heap = DescriptorHeap(8, 0)
        x = gpu([0] * 16)
        index = heap.add_uav(x)
        write = Compute(hlsl.compile(WRITE, target="cs_6_6"), heap=heap, push_size=8)
        out = gpu([0] * 16)
        double = Compute(hlsl.compile(DOUBLE), srv=[x], uav=[out])
        cl = CommandList()
        cl.heap_accesses([(x, HeapAccess.WRITE)])
        cl.dispatch(write, 1, 1, 1, struct.pack("<II", index, 0))
        cl.dispatch(double, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read(out), [(i * 3 + 1) * 2 for i in range(16)])

    def test_sticky_declarations(self):
        """Heap dispatches incrementing two buffers in turn, declared once for the whole list
        with ``set_heap_accesses``, then fenced again after ``clear_heap_accesses``."""
        heap = DescriptorHeap(8, 0)
        a, b = gpu([0] * 16), gpu([10] * 16)
        ia, ib = heap.add_uav(a), heap.add_uav(b)
        inc = Compute(hlsl.compile(INCREMENT, target="cs_6_6"), heap=heap, push_size=4)
        cl = CommandList()
        cl.set_heap_accesses([(a, HeapAccess.READ_WRITE), (b, HeapAccess.READ_WRITE)])
        for i in range(6):
            cl.dispatch(inc, 1, 1, 1, struct.pack("<I", ia if i % 2 == 0 else ib))
        cl.clear_heap_accesses()
        cl.heap_accesses([])
        cl.dispatch(inc, 1, 1, 1, struct.pack("<I", ia))
        cl.dispatch(inc, 1, 1, 1, struct.pack("<I", ia))
        cl.submit().wait()
        self.assertEqual((read(a), read(b)), ([5] * 16, [13] * 16))

    def test_errors(self):
        cl = CommandList()
        x = gpu([0])
        with self.assertRaises(ValueError):
            cl.heap_accesses([(x, 3)])
        cl.heap_accesses([(x, 2)])
        cl.set_heap_accesses([])
        cl.clear_heap_accesses()


if __name__ == "__main__":
    unittest.main()
