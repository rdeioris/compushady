import asyncio
import struct
import unittest

import compushady.config
from compushady import Buffer, Compute, Fence, HEAP_READBACK, HEAP_UPLOAD
from compushady.shaders import hlsl

compushady.config.set_debug(True)

SHADER = """
RWStructuredBuffer<uint> buffer : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    buffer[tid.x] += 1;
}
"""


def run(coroutine):
    # asyncio.run() appeared in 3.7
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.close()


class AsyncTests(unittest.TestCase):
    def setUp(self):
        self.b0 = Buffer(16, stride=4)
        self.rb = Buffer(16, HEAP_READBACK)
        self.compute = Compute(hlsl.compile(SHADER), uav=[self.b0])

    def values(self):
        return struct.unpack("4I", self.rb.readback(16))

    def test_submit_and_wait(self):
        fences = [self.compute.dispatch_submit(4, 1, 1) for _ in range(32)]
        self.assertIsInstance(fences[0], Fence)
        fence = self.b0.copy_to_submit(self.rb)
        fence.wait()
        self.assertTrue(fence.done)
        self.assertTrue(all(f.done for f in fences))
        self.assertEqual(self.values(), (32, 32, 32, 32))

    def test_asyncio(self):
        async def work():
            await asyncio.gather(*[self.compute.dispatch_async(4, 1, 1) for _ in range(16)])
            await self.b0.copy_to_async(self.rb)

        run(work())
        self.assertEqual(self.values(), (16, 16, 16, 16))

    def test_await_fence(self):
        async def work():
            for _ in range(8):
                self.compute.dispatch_submit(4, 1, 1)
            await self.b0.copy_to_submit(self.rb)

        run(work())
        self.assertEqual(self.values(), (8, 8, 8, 8))

    def test_upload_then_async_copy(self):
        up = Buffer(16, HEAP_UPLOAD)
        up.upload(struct.pack("4I", 1, 2, 3, 4))
        up.copy_to_submit(self.b0)
        self.compute.dispatch_submit(4, 1, 1)
        self.b0.copy_to_submit(self.rb).wait()
        self.assertEqual(self.values(), (2, 3, 4, 5))
