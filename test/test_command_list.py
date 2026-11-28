import struct
import unittest

import compushady.config
from compushady import Buffer, Compute, CommandList, HEAP_UPLOAD, HEAP_READBACK
from compushady.shaders import hlsl

compushady.config.set_debug(True)

DOUBLE = """
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2 + 1; }
"""

INCREMENT = """
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"""


def gpu_u32(values):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=4)
    staging.copy_to(buf)
    return buf


def read_u32(buf):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%dI" % (buf.size // 4), rb.readback()))


class CommandListTests(unittest.TestCase):
    def test_read_after_write(self):
        a = gpu_u32(list(range(64)))
        b = gpu_u32([0] * 64)
        c = gpu_u32([0] * 64)
        shader = hlsl.compile(DOUBLE)
        first = Compute(shader, srv=[a], uav=[b])
        second = Compute(shader, srv=[b], uav=[c])
        cl = CommandList()
        cl.dispatch(first, 1, 1, 1)
        cl.dispatch(second, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(c), [(i * 2 + 1) * 2 + 1 for i in range(64)])

    def test_uav_after_uav(self):
        buf = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[buf])
        cl = CommandList()
        for _ in range(10):
            cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(buf), [10] * 64)

    def test_snapshot(self):
        a = gpu_u32([0] * 64)
        b = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[a])
        cl = CommandList()
        cl.dispatch(inc, 1, 1, 1)
        inc.bind_uav(0, b)
        cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(a), [1] * 64)
        self.assertEqual(read_u32(b), [1] * 64)

    def test_copy_in_list(self):
        up = Buffer(256, HEAP_UPLOAD)
        up.upload(struct.pack("<64I", *range(64)))
        gpu = Buffer(256, stride=4)
        rb = Buffer(256, HEAP_READBACK)
        cl = CommandList()
        cl.copy(up, gpu)
        cl.copy(gpu, rb)
        cl.submit().wait()
        self.assertEqual(list(struct.unpack("<64I", rb.readback())), list(range(64)))

    def test_submit_twice_raises(self):
        cl = CommandList()
        cl.submit().wait()
        with self.assertRaises(Exception):
            cl.submit()


if __name__ == "__main__":
    unittest.main()
