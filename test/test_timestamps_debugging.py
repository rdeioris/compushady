import copy
import os
import pickle
import struct
import unittest
from unittest import mock

import compushady
import compushady.config
from compushady import Buffer, Compute, CommandList, HEAP_READBACK
from compushady.shaders import hlsl
from compushady._native import Backend, QueueKind

compushady.config.set_debug(True)

LONG = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = data[id.x] + id.x;
    for (uint i = 0; i < 1048576; i++)
        v = v * 1664525u + 1013904223u;
    data[id.x] = v;
}
"""


def fresh_device(breadcrumbs=False):
    """A device discovered anew: a loss is sticky, the shared one must not be lost."""
    backend = Backend(compushady.config.wanted_backend)
    if breadcrumbs:
        backend.enable_breadcrumbs()
    # COMPUSHADY_BREADCRUMBS=1 turns breadcrumbs on at discovery: hidden for a device without.
    with mock.patch.dict(os.environ):
        if not breadcrumbs:
            os.environ.pop("COMPUSHADY_BREADCRUMBS", None)
        return compushady._best_of(backend.get_discovered_devices())


class TimestampTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        if not self.device.has_timestamps:
            with self.assertRaises(NotImplementedError):
                self.device.create_timestamps(2)
            self.skipTest("no timestamps on this device")

    def test_long_dispatch(self):
        data = Buffer(64 * 64 * 4, stride=4)
        compute = Compute(hlsl.compile(LONG), uav=[data])
        q = self.device.create_timestamps(4)
        rb = Buffer(32, HEAP_READBACK)
        cl = CommandList()
        cl.write_timestamp(q, 0)
        cl.dispatch(compute, 64, 1, 1)
        cl.write_timestamp(q, 1)
        cl.resolve_timestamps(q, range(0, 4), rb)
        cl.submit().wait()
        t = struct.unpack("<4Q", rb.readback(32))
        self.assertLess(t[0], t[1])
        self.assertEqual(t[2:], (0, 0))
        ms = (t[1] - t[0]) * self.device.timestamp_period_ns / 1e6
        self.assertTrue(0.5 < ms < 1000, ms)

    def test_resolve_errors(self):
        q = self.device.create_timestamps(2)
        rb = Buffer(16, HEAP_READBACK)
        cl = CommandList()
        with self.assertRaises(ValueError) as cm:
            cl.resolve_timestamps(q, range(0, 3), rb)
        self.assertIn("outside the 2 slots", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            cl.resolve_timestamps(q, (0, 2), rb, 4)
        self.assertIn("not a multiple of 8", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            cl.resolve_timestamps(q, range(-1, 2), rb)
        self.assertIn("negative", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            cl.resolve_timestamps(q, (0, 2), rb, -8)
        self.assertIn("negative", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            cl.resolve_timestamps(q, range(0, 2, 2), rb)
        self.assertIn("step of 1", str(cm.exception))
        # Any 2-sequence is a range; anything else says what it wants.
        with self.assertRaises(ValueError) as cm:
            cl.resolve_timestamps(q, [0, 1, 2], rb)
        self.assertIn("(start, stop) pair", str(cm.exception))
        with self.assertRaises(TypeError) as cm:
            cl.resolve_timestamps(q, 2, rb)
        self.assertIn("(start, stop) pair", str(cm.exception))
        cl.resolve_timestamps(q, [0, 2], rb)


class LabelAndGroupTests(unittest.TestCase):
    def test_labels(self):
        b = Buffer(64)
        self.assertIsNone(b.label)
        b.set_label("shadow cascades")
        self.assertEqual(b.label, "shadow cascades")
        cl = CommandList()
        cl.set_label("frame")
        with self.assertRaises(ValueError) as cm:
            cl.set_label("fr\0ame")
        self.assertIn("NUL", str(cm.exception))
        with self.assertRaises(TypeError) as cm:
            b.set_label(7)
        self.assertIn("str", str(cm.exception))
        self.assertEqual(b.label, "shadow cascades")
        cl.submit()

    def test_queue_and_timestamps_labels(self):
        device = compushady.get_current_device()
        main = device.queue(QueueKind.MAIN)
        self.assertIn(main.label, (None, "main queue"))  # None unless an earlier run of this test named it
        main.set_label("main queue")
        self.assertEqual(main.label, "main queue")
        # Another handle of the queue sees it; a queue of its own has its own label.
        self.assertEqual(device.queue(QueueKind.MAIN).label, "main queue")
        compute = device.queue(QueueKind.COMPUTE)
        if device.has_async_compute:
            compute.set_label("async compute")
            self.assertEqual(compute.label, "async compute")
        else:
            self.assertEqual(compute.label, "main queue")
        self.assertEqual(main.label, "main queue")
        with self.assertRaises(ValueError):
            main.set_label("ma\0in")
        with self.assertRaises(TypeError):
            main.set_label(None)
        cl = CommandList()
        cl.push_group("on a named queue")
        cl.pop_group()
        main.submit(cl).wait()
        if device.has_timestamps:
            q = device.create_timestamps(2)
            q.set_label("frame timings")
            rb = Buffer(16, HEAP_READBACK)
            cl = CommandList()
            cl.write_timestamp(q, 0)
            cl.write_timestamp(q, 1)
            cl.resolve_timestamps(q, (0, 2), rb)
            cl.submit().wait()

    def test_a_dropped_fence_keeps_what_its_list_uses(self):
        # Fire and forget: nothing the list uses is released while it runs (D3D12 aborted).
        device = compushady.get_current_device()
        if not device.has_timestamps:
            self.skipTest("no timestamp queries")
        device.get_debug_messages()  # drop what earlier tests left

        def fire():
            q = device.create_timestamps(2)
            rb = Buffer(16, HEAP_READBACK)
            cl = CommandList()
            cl.write_timestamp(q, 0)
            cl.write_timestamp(q, 1)
            cl.resolve_timestamps(q, (0, 2), rb)
            cl.submit()

        for _ in range(8):
            fire()
        CommandList().submit().wait()
        released = [m for m in device.get_debug_messages() if "in-flight" in m or "CORRUPTION" in m]
        self.assertEqual(released, [])

    def test_groups(self):
        data = Buffer(64 * 4, stride=4)
        compute = Compute(hlsl.compile("RWStructuredBuffer<uint> d : register(u0); [numthreads(1,1,1)] void main() { d[0] = 1; }"), uav=[data])
        cl = CommandList()
        cl.push_group("frame")
        cl.marker("start")
        cl.dispatch(compute, 1, 1, 1)
        cl.pop_group()
        cl.submit()
        cl = CommandList()
        cl.push_group("frame")
        with self.assertRaises(ValueError) as cm:
            cl.submit()
        self.assertIn("frame", str(cm.exception))
        with self.assertRaises(ValueError):
            CommandList().pop_group()
        compute.dispatch(1, 1, 1)


class DeviceLostTests(unittest.TestCase):
    def test_hook_without_breadcrumbs(self):
        device = fresh_device()
        device.debug_lose("test hook")
        self.assertTrue(device.is_lost)
        with self.assertRaises(compushady.DeviceLost) as cm:
            CommandList(device)
        self.assertEqual(cm.exception.reason, "test hook")
        self.assertIsNone(cm.exception.report)
        self.assertIsInstance(cm.exception, Exception)
        # It pickles and copies (multiprocessing), with its reason and report.
        for e in (pickle.loads(pickle.dumps(cm.exception)), copy.copy(cm.exception)):
            self.assertIsInstance(e, compushady.DeviceLost)
            self.assertEqual((str(e), e.reason, e.report), (str(cm.exception), "test hook", None))

    def test_hook_with_breadcrumbs_gives_a_dict(self):
        device = fresh_device(breadcrumbs=True)
        device.debug_lose("test hook")
        with self.assertRaises(compushady.DeviceLost) as cm:
            Buffer(16, device=device)
        self.assertEqual(cm.exception.reason, "test hook")
        report = cm.exception.report
        self.assertEqual(sorted(report), ["details", "fault_address", "fault_resources", "last_completed", "list", "open_groups", "queue", "submission"])
        self.assertIsInstance(report["submission"], int)
        self.assertEqual(report["open_groups"], [])
        self.assertIsNone(report["fault_address"])
        self.assertEqual(report["fault_resources"], [])
        self.assertIsInstance(report["list"], str)
        self.assertIsInstance(report["details"], str)
        e = pickle.loads(pickle.dumps(cm.exception))
        self.assertEqual((e.reason, e.report), ("test hook", report))


if __name__ == "__main__":
    unittest.main()
