import struct
import unittest

from unsupported import skip_unsupported
from compushady import HEAP_DEFAULT, HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, Heap, Texture2D
from compushady.formats import R8G8B8A8_UNORM, R32_UINT
from compushady.shaders import hlsl

DOWNSAMPLE = """
Texture2D<float4> source : register(t0);
RWTexture2D<float4> target : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    target.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    int2 p = int2(id.xy) * 2;
    target[id.xy] = (source.Load(int3(p, 0)) + source.Load(int3(p + int2(1, 0), 0)) + source.Load(int3(p + int2(0, 1), 0)) + source.Load(int3(p + int2(1, 1), 0))) * 0.25;
}
"""


def read_level(texture, mip):
    readback = Buffer(texture.get_mip_size(mip), HEAP_READBACK)
    texture.copy_to(readback, src_mip=mip)
    width, height = max(texture.width >> mip, 1), max(texture.height >> mip, 1)
    return readback.readback2d(texture.get_mip_row_pitch(mip), width, height, 4)


class MipsTests(unittest.TestCase):
    def test_levels(self):
        t = Texture2D(64, 32, R8G8B8A8_UNORM, mips=0)
        self.assertEqual(t.mips, 7)
        for mip in range(t.mips):
            width, height = max(64 >> mip, 1), max(32 >> mip, 1)
            upload = Buffer(t.get_mip_size(mip), HEAP_UPLOAD)
            upload.upload2d(bytes([mip * 10, 1, 2, 255]) * width * height, t.get_mip_row_pitch(mip), width, height, 4)
            upload.copy_to(t, dst_mip=mip)
        for mip in range(t.mips):
            level = read_level(t, mip)
            self.assertEqual(level[:4], bytes([mip * 10, 1, 2, 255]))
            self.assertEqual(level[-4:], bytes([mip * 10, 1, 2, 255]))
        with self.assertRaises(ValueError):
            t.copy_to(Buffer(1024, HEAP_READBACK), src_mip=7)
        with self.assertRaises(ValueError):
            Texture2D(8, 8, R8G8B8A8_UNORM, mips=5)

    def test_generate_chain(self):
        t = Texture2D(32, 32, R8G8B8A8_UNORM, mips=0)
        upload = Buffer(t.get_mip_size(0), HEAP_UPLOAD)
        upload.upload2d(
            b"".join(bytes([255 if (i % 32 + i // 32) % 2 == 0 else 0, 0, 0, 255]) for i in range(32 * 32)),
            t.get_mip_row_pitch(0),
            32,
            32,
            4,
        )
        upload.copy_to(t)
        shader = hlsl.compile(DOWNSAMPLE)
        for mip in range(1, t.mips):
            source, target = t.mip_view(mip - 1), t.mip_view(mip)
            Compute(shader, srv=[source], uav=[target]).dispatch(max(target.width // 8, 1), max(target.height // 8, 1), 1)
        for mip in range(1, t.mips):
            red = read_level(t, mip)[0]
            self.assertLessEqual(abs(red - 128), 1, "level {0}".format(mip))


class TilesTests(unittest.TestCase):
    def test_bind_tiles(self):
        try:
            heap = Heap(HEAP_DEFAULT, 4 * 65536)
            sparse = Buffer(4 * 65536, sparse=True)
        except (ValueError, NotImplementedError) as e:
            self.skipTest(str(e))
        # tiles are the driver's sparse granularity (64KB on D3D12, 4KB on RADV)
        tile = sparse.tile_width
        fence = sparse.bind_tiles_submit([(0, 0, 0, heap), (1, 0, 0, heap, tile), (3, 0, 0, heap, 0)])
        upload = Buffer(16, HEAP_UPLOAD)
        upload.upload(b"compushady tile!")
        upload.copy_to(sparse, size=16)
        readback = Buffer(16, HEAP_READBACK)
        sparse.copy_to(readback, size=16, src_offset=3 * tile)
        self.assertTrue(fence.done)
        self.assertEqual(readback.readback(), b"compushady tile!")
        sparse.bind_tiles([(3, 0, 0, None)])


def checker(texture):
    """Red and black texels in turn in the first mip of a 32 x 32 texture."""
    upload = Buffer(texture.get_mip_size(0), HEAP_UPLOAD)
    upload.upload2d(
        b"".join(bytes([255 if (i % 32 + i // 32) % 2 == 0 else 0, 0, 0, 255]) for i in range(32 * 32)),
        texture.get_mip_row_pitch(0),
        32,
        32,
        4,
    )
    upload.copy_to(texture)


@skip_unsupported
class GenerateMipsTests(unittest.TestCase):
    def check(self, texture):
        for mip in range(1, texture.mips):
            level = read_level(texture, mip)
            self.assertLessEqual(abs(level[0] - 128), 1, "level {0}".format(mip))
            self.assertEqual(level[3], 255, "level {0}".format(mip))

    def test_generate_mips(self):
        t = Texture2D(32, 32, R8G8B8A8_UNORM, mips=0)
        checker(t)
        t.generate_mips()
        self.check(t)

    def test_generate_mips_submit(self):
        t = Texture2D(32, 32, R8G8B8A8_UNORM, mips=0)
        checker(t)
        t.generate_mips_submit().wait()
        self.check(t)

    def test_generate_mips_async(self):
        import asyncio

        t = Texture2D(32, 32, R8G8B8A8_UNORM, mips=0)
        checker(t)
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(t.generate_mips_async())
        finally:
            loop.close()
        self.check(t)

    def test_generate_mips_in_a_command_list(self):
        t = Texture2D(32, 32, R8G8B8A8_UNORM, mips=0)
        checker(t)
        cl = CommandList()
        cl.generate_mips(t)
        cl.submit().wait()
        self.check(t)

    def test_what_generate_mips_refuses(self):
        one = Texture2D(8, 8, R8G8B8A8_UNORM)
        one.generate_mips()  # one mip: nothing to do
        with self.assertRaises(ValueError):
            Texture2D(8, 8, R32_UINT, mips=0).generate_mips()  # integers have no filtered mips
        t = Texture2D(8, 8, R8G8B8A8_UNORM, mips=0)
        with self.assertRaises(ValueError):
            t.mip_view(0).generate_mips()  # the texture, not a view of it
        with self.assertRaises(ValueError):
            Buffer(64).generate_mips()
