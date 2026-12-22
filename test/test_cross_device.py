import struct
import unittest

import compushady
from compushady import Compute, QueueKind
from compushady.shaders import hlsl

ADD = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { data[id.x] = data[id.x] * 3 + id.x; }
"""


def pair():
    """Two GPUs, else two devices of one."""
    capable = [d for d in compushady.get_discovered_devices() if d.has_feature("cross_device_buffers")]
    gpus = [d for d in capable if d.is_hardware]
    if len(gpus) >= 2:
        return gpus[:2]
    for index, device in enumerate(compushady.get_discovered_devices()):
        if device in capable:
            return [device, compushady.open_device(index=index)]
    return None


class CrossDeviceTests(unittest.TestCase):
    def setUp(self):
        self.devices = pair()
        if self.devices is None:
            self.skipTest("no device with cross-device buffers")

    def test_round_trips(self):
        buffers = compushady.create_cross_device_buffer(4096, self.devices, stride=4)
        self.assertEqual([b.device for b in buffers], self.devices)
        shader = hlsl.compile(ADD)
        pipelines = [Compute(shader, uav=[b], device=b.device) for b in buffers]
        fence = None
        for turn in range(20):
            device = self.devices[turn % 2]
            if fence is not None:
                device.queue(QueueKind.MAIN).wait(fence)
            fence = pipelines[turn % 2].dispatch_submit(16, 1, 1)
        fence.wait()
        expected = []
        for i in range(1024):
            value = 0
            for _ in range(20):
                value = (value * 3 + i) & 0xFFFFFFFF
            expected.append(value)
        self.assertEqual(list(struct.unpack("<1024I", buffers[0].readback())), expected)

    def test_cpu(self):
        a, b = compushady.create_cross_device_buffer(256, self.devices)
        a.upload(b"hello", 8)
        self.assertEqual(bytes(b.map()[8:13]), b"hello")
        b.map()[8:13] = b"world"
        self.assertEqual(a.readback(5, 8), b"world")

    def test_errors(self):
        with self.assertRaises(ValueError):
            compushady.create_cross_device_buffer(256, self.devices[:1])
        with self.assertRaises(ValueError):
            compushady.create_cross_device_buffer(256, [self.devices[0], self.devices[0]])
        with self.assertRaises(compushady.BufferException):
            compushady.create_cross_device_buffer(0, self.devices)

    def test_feature(self):
        for device in compushady.get_discovered_devices():
            self.assertEqual(device.has_cross_device_buffers, device.has_feature("cross_device_buffers"))


if __name__ == "__main__":
    unittest.main()
