"""Buffer range views (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §5, §7):
``Buffer.view(offset, size, stride, format)`` binds a range of a buffer with its own stride or
format; writes through it stay inside it and ``GetDimensions`` reports its size. Offsets are
multiples of ``device.min_buffer_view_offset_alignment``."""
import struct
import unittest

import compushady
import compushady.config
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, Compute
from compushady.formats import R32_UINT
from compushady.shaders import hlsl
from unsupported import skip_unsupported

compushady.config.set_debug(True)

SENTINEL = 0xDEADBEEF

RAW = """
RWByteAddressBuffer b : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b.Store(id.x * 4, id.x + 1); }
"""

STRUCTURED = """
RWStructuredBuffer<uint4> b : register(u0);
[numthreads(20, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b[id.x] = uint4(id.x, id.x + 100, id.x + 200, id.x + 300); }
"""

TYPED = """
RWBuffer<uint> b : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b[id.x] = id.x + 7; }
"""

CBV = """
cbuffer C : register(b0) { uint4 v; };
RWStructuredBuffer<uint4> o : register(u0);
[numthreads(1, 1, 1)]
void main() { o[0] = v; }
"""

DIMENSIONS = """
ByteAddressBuffer r : register(t0);
StructuredBuffer<uint4> s : register(t1);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    uint n, stride;
    r.GetDimensions(n);
    o[0] = n;
    s.GetDimensions(n, stride);
    o[1] = n;
    o[2] = stride;
}
"""


def gpu(values, stride=0, format=0):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=stride, format=format)
    staging.copy_to(buf)
    return buf


def read(buf):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%dI" % (buf.size // 4), rb.readback()))


def first_offset(unit):
    """The smallest offset past 0 a view of ``unit``-byte elements can start at."""
    align = compushady.get_current_device().min_buffer_view_offset_alignment
    k = 1
    while (k * align) % unit:
        k += 1
    return k * align


@skip_unsupported
class BufferViewTests(unittest.TestCase):
    def check_window(self, got, first, inside):
        for i, v in enumerate(got):
            want = inside[i - first] if first <= i < first + len(inside) else SENTINEL
            self.assertEqual(v, want, "word {0}".format(i))

    def test_alignment(self):
        align = compushady.get_current_device().min_buffer_view_offset_alignment
        self.assertGreaterEqual(align, 16)
        self.assertEqual(align & (align - 1), 0)

    def test_raw_view_offset(self):
        b = gpu([SENTINEL] * 256)
        offset = first_offset(16)
        v = b.view(offset, 64)
        self.assertEqual(v.size, 64)
        Compute(hlsl.compile(RAW), uav=[v]).dispatch(1, 1, 1)
        self.check_window(read(b), offset // 4, list(range(1, 17)))

    def test_structured_view_offset(self):
        b = gpu([SENTINEL] * 512, stride=16)
        offset = first_offset(16)
        Compute(hlsl.compile(STRUCTURED), uav=[b.view(offset, 20 * 16)]).dispatch(1, 1, 1)
        inside = [x for i in range(20) for x in (i, i + 100, i + 200, i + 300)]
        self.check_window(read(b), offset // 4, inside)

    def test_typed_view_offset(self):
        b = gpu([SENTINEL] * 256, format=R32_UINT)
        offset = first_offset(4)
        Compute(hlsl.compile(TYPED), uav=[b.view(offset, 64)]).dispatch(1, 1, 1)
        self.check_window(read(b), offset // 4, list(range(7, 23)))

    def test_structured_view_of_a_raw_buffer(self):
        """A view with its own stride."""
        b = gpu([SENTINEL] * 512)
        offset = first_offset(16)
        Compute(hlsl.compile(STRUCTURED), uav=[b.view(offset, 20 * 16, stride=16)]).dispatch(1, 1, 1)
        inside = [x for i in range(20) for x in (i, i + 100, i + 200, i + 300)]
        self.check_window(read(b), offset // 4, inside)

    def test_cbv_view(self):
        b = gpu(list(range(256)))
        out = gpu([0] * 4, stride=16)
        Compute(hlsl.compile(CBV), cbv=[b.view(512, 256)], uav=[out]).dispatch(1, 1, 1)
        self.assertEqual(read(out), [128, 129, 130, 131])

    def test_get_dimensions_reports_view_size(self):
        raw = gpu([SENTINEL] * 256)
        structured = gpu([SENTINEL] * 512, stride=16)
        out = gpu([0] * 3, stride=4)
        offset = first_offset(16)
        Compute(hlsl.compile(DIMENSIONS), srv=[raw.view(offset, 64), structured.view(offset, 20 * 16)], uav=[out]).dispatch(1, 1, 1)
        self.assertEqual(read(out), [64, 20, 16])

    def test_errors(self):
        b = gpu([SENTINEL] * 256)
        v = b.view(first_offset(16), 64)
        with self.assertRaises(ValueError):
            v.view(0, 16)
        with self.assertRaises(ValueError):
            b.view(4, 16)
        with self.assertRaises(ValueError):
            b.view(0, 2048)
        with self.assertRaises(ValueError):
            v.readback(16)
        with self.assertRaises(ValueError):
            v.copy_to(gpu([0] * 16))


if __name__ == "__main__":
    unittest.main()
