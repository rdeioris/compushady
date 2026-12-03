"""Queues (spec docs/superpowers/specs/2026-12-02-async-queues-design.md §8 for Python): lists
made for a ``QueueKind``, ``Device.queue``, ``Queue.submit``/``wait``, ``Device.wait_idle`` and
the capabilities. Where a queue can't run concurrently with the main one (wgpu) it aliases it,
and every test passes the same way."""
import asyncio
import struct
import unittest

import compushady
import compushady.config
from compushady import Buffer, CommandList, Compute, HEAP_READBACK, HEAP_UPLOAD, QueueKind
from compushady.shaders import hlsl

compushady.config.set_debug(True)

# A slow writer (about 1 ms on a desktop GPU): one dependent chain of ITER multiply-adds per
# thread, then buf[i] += 1 (its value is written last).
SLOW_INCREMENT = """
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = id.x;
    for (uint i = 0; i < ITER; i++)
        v = v * 1664525u + 1013904223u;
    buf[id.x] = buf[id.x] + 1 + (v == 0x7FFFFFFFu ? 1u : 0u);
}
"""

COUNT = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { data[0] += 1; }
"""


def gpu_u32(values):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=4)
    staging.copy_to(buf)
    return buf


def words(data):
    return list(struct.unpack("<%dI" % (len(data) // 4), data))


class QueuesTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()

    def test_compute_writes_main_reads(self):
        """The Rust ping-pong test (compute_writes_main_reads): compute lists increment a buffer
        slowly, main lists copy it into slot i of a readback buffer, 200 times back to back with
        no host wait. Slot i holds i + 1 only if every read waited for its write and every write
        for the read before it."""
        n = 200
        buf = gpu_u32([0] * 64)
        shader = hlsl.compile(SLOW_INCREMENT, defines={"ITER": str(1 << 18)})
        inc = Compute(shader, uav=[buf])
        rb = Buffer(256 * n, HEAP_READBACK)
        compute = self.device.queue(QueueKind.COMPUTE)
        self.assertEqual(compute.kind, QueueKind.COMPUTE)
        for i in range(n):
            w = CommandList(kind=QueueKind.COMPUTE)
            w.dispatch(inc, 1, 1, 1)
            compute.submit(w)
            r = CommandList(self.device, kind=QueueKind.MAIN)
            r.copy(buf, rb, size=256, dst_offset=256 * i)
            r.submit()
        self.device.wait_idle()
        got = words(rb.readback())
        for i in range(n):
            self.assertEqual(got[i * 64 : i * 64 + 64], [i + 1] * 64, "iteration %d" % i)

    def test_queue_calls(self):
        """Kinds, routing, the refusals, Queue.wait, submit_async and reusable lists of a kind."""
        device = self.device
        for name in ("has_async_compute", "has_copy_queue", "has_copy_timestamps"):
            self.assertIsInstance(getattr(device, name), bool, name)
        if not device.has_timestamps:
            self.assertFalse(device.has_copy_timestamps)
        main, compute, copy = (device.queue(k) for k in QueueKind)
        self.assertEqual([q.kind for q in (main, compute, copy)], list(QueueKind))
        self.assertIsInstance(compute.timestamp_period_ns, float)
        if not device.has_copy_timestamps:
            self.assertEqual(copy.timestamp_period_ns, 0.0)
        with self.assertRaises(ValueError):
            device.queue(3)

        data = gpu_u32([0])
        count = Compute(hlsl.compile(COUNT), uav=[data])
        rb = Buffer(4, HEAP_READBACK)
        # A copy list can't dispatch, and stays usable.
        c = CommandList(kind=QueueKind.COPY)
        self.assertEqual(c.kind, QueueKind.COPY)
        with self.assertRaises(ValueError):
            c.dispatch(count, 1, 1, 1)
        c.copy(data, rb)
        # A copy list on the main queue is refused.
        with self.assertRaises(ValueError):
            main.submit(c)

        # Compute, then an explicit wait on main for its fence, then a main copy.
        w = CommandList(kind=QueueKind.COMPUTE)
        w.dispatch(count, 1, 1, 1)
        fence = w.submit()
        main.wait(fence)
        r = CommandList()
        r.copy(data, rb)
        asyncio.run(main.submit_async(r))
        self.assertEqual(words(rb.readback()), [1])

        # A reusable compute list: refused by the main queue (and still usable), then submitted
        # on the compute queue and through RecordedList.submit (routed by its kind).
        lst = CommandList(reusable=True, kind=QueueKind.COMPUTE)
        lst.dispatch(count, 1, 1, 1)
        recorded = lst.finish()
        with self.assertRaises(ValueError):
            main.submit_recorded(recorded)
        compute.submit_recorded(recorded)
        recorded.submit()
        r = CommandList(kind=QueueKind.COPY)
        r.copy(data, rb)
        copy.submit(r)
        device.wait_idle()
        self.assertEqual(words(rb.readback()), [3])


if __name__ == "__main__":
    unittest.main()
