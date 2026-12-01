import struct
import unittest

import compushady
import compushady.config
from compushady import (
    Buffer,
    CommandList,
    Compute,
    HEAP_READBACK,
    HEAP_UPLOAD,
    PLANE_DEPTH,
    PLANE_STENCIL,
    Sampler,
    Texture2D,
    COMPARE_LESS_EQUAL,
    SAMPLER_ADDRESS_MODE_BORDER,
    SAMPLER_BORDER_COLOR_OPAQUE_BLACK,
    SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK,
    SAMPLER_FILTER_LINEAR,
    SAMPLER_FILTER_POINT,
    get_format_caps,
)
from compushady.formats import (
    ASTC_4X4_UNORM,
    BC7_UNORM,
    D32_FLOAT,
    D32_FLOAT_S8X24_UINT,
    R8G8B8A8_UNORM,
    get_block_extent,
    get_block_size,
)
from compushady.shaders import hlsl

compushady.config.set_debug(True)

LOAD = """
Texture2D<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int3(0, 0, 0));
}
"""

LOAD_SLICE = """
Texture2D<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int3(1, 1, 0));
}
"""

DEPTH_STENCIL = """
Texture2D<float> depth : register(t0);
Texture2D<uint> stencil : register(t1);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.Load(int3(1, 1, 0));
    out_[1] = (float)stencil.Load(int3(1, 1, 0));
}
"""

COMPARE = """
Texture2D<float> depth : register(t0);
SamplerComparisonState s : register(s0);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.4);
    out_[1] = depth.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.6);
}
"""

SAMPLE_LOD = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, float2(0.5, 0.5), 0.25);
}
"""

SAMPLE_OUTSIDE = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.SampleLevel(s, float2(-0.5, -0.5), 0);
}
"""


def validation_reports():
    """The filters of the Rust clean() helper (Global Constraints); the same as test_capi.py."""

    def simultaneous_uav(m):
        return "Incompatible texture barrier layout" in m and "Binding Type In Descriptor: UAV" in m and "Layout: D3D12_BARRIER_LAYOUT_COMMON" in m

    def hazard(m):
        return not simultaneous_uav(m) and ("SYNC-HAZARD" in m or m.startswith("D3D12 ERROR") or m.startswith("D3D12 CORRUPTION") or "ResourceBarrier" in m or "RESOURCE_BARRIER" in m)

    messages = compushady.get_current_device().get_debug_messages()
    return [m for m in messages if (hazard(m) or "VUID-" in m) and "VUID-VkWriteDescriptorSet-dstSet-04611" not in m]


def floats(buffer, count):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<{0}f".format(count), readback.readback(4 * count)))


def run(source, srv, count, samplers=()):
    out = Buffer(4 * count, stride=4 if count != 4 else 16)
    Compute(hlsl.compile(source), srv=srv, uav=[out], samplers=list(samplers)).dispatch(1, 1, 1)
    return floats(out, count)


def upload_block(texture, block, mip=0):
    staging = Buffer(texture.plane_layout(mip).size, HEAP_UPLOAD)
    staging.upload2d(block, texture=texture, mip=mip)
    staging.copy_to(texture, dst_mip=mip)


def depth_cleared(format, value, stencil=None):
    t = Texture2D(4, 4, format)
    cl = CommandList()
    cl.begin_render(depth=(t, value, True) if stencil is None else (t, value, True, stencil))
    cl.end_render()
    cl.submit().wait()
    return t


class FormatsViewsTests(unittest.TestCase):
    def setUp(self):
        validation_reports()  # drop what earlier modules left

    def tearDown(self):
        self.assertEqual(validation_reports(), [])

    def needs(self, format, *caps):
        c = get_format_caps(format)
        if not all(getattr(c, name) for name in caps):
            self.skipTest("{0} lacks {1} ({2})".format(format, caps, c))

    def needs_passes(self):
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))

    def test_block_metadata(self):
        self.assertEqual((get_block_size(BC7_UNORM), get_block_extent(BC7_UNORM)), (16, (4, 4)))
        self.assertEqual((get_block_size(ASTC_4X4_UNORM), get_block_extent(ASTC_4X4_UNORM)), (16, (4, 4)))
        self.assertEqual((get_block_size(R8G8B8A8_UNORM), get_block_extent(R8G8B8A8_UNORM)), (4, (1, 1)))

    def test_bc7_solid_block(self):
        self.needs(BC7_UNORM, "sampled", "copy")
        t = Texture2D(4, 4, BC7_UNORM)
        layout = t.plane_layout()
        self.assertEqual((layout.blocks_wide, layout.blocks_high, layout.block_size), (1, 1, 16))
        # mode 6, every endpoint 127 with p-bits 1: white
        upload_block(t, b"\xc0" + b"\xff" * 7 + b"\x01" + b"\x00" * 7)
        self.assertEqual([round(c * 255) for c in run(LOAD, [t], 4)], [255, 255, 255, 255])

    def test_astc_void_extent(self):
        self.needs(ASTC_4X4_UNORM, "sampled", "copy")
        t = Texture2D(4, 4, ASTC_4X4_UNORM)
        # the void-extent block of (1, 0, 1, 1)
        upload_block(t, struct.pack("<QQ", 0xFFFFFFFFFFFFFDFC, 0xFFFFFFFF0000FFFF))
        self.assertEqual([round(c * 255) for c in run(LOAD, [t], 4)], [255, 0, 255, 255])

    def test_slice_view(self):
        t = Texture2D(4, 4, R8G8B8A8_UNORM, slices=3)
        staging = Buffer(t.size, HEAP_UPLOAD)
        for s in range(3):
            row = bytes([s * 100, 0, 0, 255]) * 4
            staging.upload2d(row * 4, t.row_pitch, 4, 4, 4)
            staging.copy_to(t, dst_slice=s)
        try:
            view = t.view(slices=(1, 2))
        except NotImplementedError as e:
            self.skipTest(str(e))
        self.assertEqual([round(c * 255) for c in run(LOAD_SLICE, [view], 4)], [100, 0, 0, 255])
        with self.assertRaises(ValueError):
            t.view(slices=(2, 5))
        with self.assertRaises(ValueError):
            view.view()
        # a range with a step is not a view range
        with self.assertRaises(ValueError):
            t.view(slices=range(0, 3, 2))
        # a range end past 2**32 is refused by the C API, not taken as "to the end"
        with self.assertRaises(ValueError):
            t.view(slices=(1, 1 + 0xFFFFFFFF))

    def test_depth_stencil(self):
        self.needs_passes()
        self.needs(D32_FLOAT_S8X24_UINT, "depth", "sampled")
        t = depth_cleared(D32_FLOAT_S8X24_UINT, 0.5, 7)
        depth, stencil = t.view(plane=PLANE_DEPTH), t.view(plane=PLANE_STENCIL)
        self.assertEqual(run(DEPTH_STENCIL, [depth, stencil], 2), [0.5, 7.0])
        self.assertEqual((t.plane_layout(plane=PLANE_DEPTH).block_size, t.plane_layout(plane=PLANE_STENCIL).block_size), (4, 1))
        layout = t.plane_layout(plane=PLANE_STENCIL)
        readback = Buffer(layout.size, HEAP_READBACK)
        t.copy_to(readback, src_plane=PLANE_STENCIL)
        self.assertEqual(readback.readback2d(texture=t, plane=PLANE_STENCIL)[:4], b"\x07" * 4)

    def test_comparison_sampler(self):
        self.needs_passes()
        try:
            sampler = Sampler(compare=COMPARE_LESS_EQUAL)
        except NotImplementedError as e:
            self.skipTest(str(e))
        d = depth_cleared(D32_FLOAT, 0.5)
        # LessEqual passes when the reference is <= the stored depth
        self.assertEqual(run(COMPARE, [d], 2, samplers=[sampler]), [1.0, 0.0])

    def test_sampler_errors(self):
        with self.assertRaises(compushady.SamplerException):
            Sampler(anisotropy=4)
        with self.assertRaises(compushady.SamplerException):
            Sampler(lod_min=2.0, lod_max=1.0)

    def test_filter_mip(self):
        # mip 0 black, mip 1 white: LOD 0.25 gives 0.25 with a linear mip filter, 0 with point
        t = Texture2D(2, 2, R8G8B8A8_UNORM, mips=2)
        upload_block(t, b"\x00" * 16)
        upload_block(t, b"\xff" * 4, mip=1)
        linear = Sampler(filter_min=SAMPLER_FILTER_LINEAR, filter_mag=SAMPLER_FILTER_LINEAR, filter_mip=SAMPLER_FILTER_LINEAR)
        point = Sampler(filter_min=SAMPLER_FILTER_LINEAR, filter_mag=SAMPLER_FILTER_LINEAR, filter_mip=SAMPLER_FILTER_POINT)
        self.assertAlmostEqual(run(SAMPLE_LOD, [t], 4, samplers=[linear])[0], 0.25, delta=0.02)
        self.assertEqual(run(SAMPLE_LOD, [t], 4, samplers=[point])[0], 0.0)

    def test_border(self):
        t = Texture2D(1, 1, R8G8B8A8_UNORM)
        upload_block(t, b"\xff" * 4)
        for border, expected in ((SAMPLER_BORDER_COLOR_OPAQUE_BLACK, [0.0, 0.0, 0.0, 1.0]), (SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK, [0.0] * 4)):
            try:
                sampler = Sampler(SAMPLER_ADDRESS_MODE_BORDER, SAMPLER_ADDRESS_MODE_BORDER, SAMPLER_ADDRESS_MODE_BORDER, border=border)
            except NotImplementedError as e:
                self.skipTest(str(e))  # wgpu adapters without ADDRESS_MODE_CLAMP_TO_BORDER
            self.assertEqual(run(SAMPLE_OUTSIDE, [t], 4, samplers=[sampler]), expected, border)

    def test_depth_target_stencil_args(self):
        self.needs_passes()
        t = Texture2D(4, 4, D32_FLOAT)
        cl = CommandList()
        # bool is an int subclass: True would otherwise be a clear value of 1
        for bad in (True, False, -1, 256, "clear", 1.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                cl.begin_render(depth=(t, 1.0, True, bad))
        # a stencil load or clear on a depth-only target is refused by the core
        with self.assertRaises(ValueError):
            cl.begin_render(depth=(t, 1.0, True, 3))
        with self.assertRaises(ValueError):
            cl.begin_render(depth=(t, 1.0, True, compushady.LOAD))

