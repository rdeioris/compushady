import struct
import unittest

import compushady
import compushady.config
from compushady import Buffer, Compute, HEAP_READBACK, HEAP_UPLOAD
from compushady.shaders import hlsl

compushady.config.set_debug(True)

U64_MAX = 0xFFFFFFFFFFFFFFFF

# The thread index in the low word and a hash of it in the high word: values a 32-bit atomic
# would order by their low words differ in the high one.
VALUE_OF = """
uint64_t value_of(uint i)
{
    uint h = i * 2654435761u;
    h ^= h >> 13;
    return ((uint64_t)(h & 0xffff) << 32) | i;
}
"""


def value_of(i):
    h = (i * 2654435761) & 0xFFFFFFFF
    h ^= h >> 13
    return ((h & 0xFFFF) << 32) | i


def run(shader, init, groups):
    """Dispatch ``shader`` over ``groups`` groups with a structured buffer of 64-bit ``init``
    values at u0, and return its contents."""
    size = len(init) * 8
    up = Buffer(size, HEAP_UPLOAD)
    up.upload(struct.pack("<{0}Q".format(len(init)), *init))
    out = Buffer(size, stride=8)
    up.copy_to(out)
    Compute(shader, uav=[out]).dispatch(groups, 1, 1)
    rb = Buffer(size, HEAP_READBACK)
    out.copy_to(rb)
    return list(struct.unpack("<{0}Q".format(len(init)), rb.readback(size)))


class Int64AtomicsTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        if not self.device.has_int64_atomics:
            self.assertFalse(self.device.has_int64_atomics_shared)
            self.skipTest("no int64_atomics on this device")

    def test_min_over_many_threads(self):
        shader = hlsl.compile(
            "RWStructuredBuffer<uint64_t> slots : register(u0);\n"
            + VALUE_OF
            + "[numthreads(64, 1, 1)]\n"
            "void main(uint3 id : SV_DispatchThreadID) { InterlockedMin(slots[id.x % 16], value_of(id.x)); }\n",
            target="cs_6_6",
        )
        want = [U64_MAX] * 16
        for i in range(1024):
            want[i % 16] = min(want[i % 16], value_of(i))
        # A 32-bit atomic would order by the low words: slot s would end at s.
        self.assertTrue(any(v & 0xFFFFFFFF != s for s, v in enumerate(want)))
        self.assertEqual(run(shader, [U64_MAX] * 16, 16), want)

    def test_add_carries_into_the_high_word(self):
        shader = hlsl.compile(
            "RWStructuredBuffer<uint64_t> slots : register(u0);\n"
            "[numthreads(64, 1, 1)]\n"
            "void main() { InterlockedAdd(slots[0], 0x100000000ull / 4096 + 1); }\n",
            target="cs_6_6",
        )
        self.assertEqual(run(shader, [0], 64), [0x100001000])
