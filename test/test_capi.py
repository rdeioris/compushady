"""The new C API through ctypes, before the Python layer wraps it."""
import ctypes
import struct
import unittest

import compushady
import compushady.config
from compushady import Buffer, HEAP_UPLOAD, Texture2D, _native
from compushady.formats import D32_FLOAT, R8G8B8A8_UNORM

compushady.config.set_debug(True)

_lib = _native._lib
# the new functions get this file's own struct types on a separate library object, so the argtypes
# set below cannot replace the ones compushady._native declares for the same functions
_new = ctypes.CDLL(_lib._name)
_u32 = ctypes.c_uint32
_vp = ctypes.c_void_p
ERROR_SAMPLER, ERROR_VALUE, ERROR_UNSUPPORTED = 5, 7, 8
FLT_MAX = 3.4028234663852886e38


class TextureDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("dimension", "width", "height", "depth", "slices", "mips", "format", "sparse", "mutable_format")]


class SamplerDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("address_mode_u", "address_mode_v", "address_mode_w", "filter_min", "filter_mag", "filter_mip", "anisotropy", "compare_enable", "compare")] + [
        ("lod_min", ctypes.c_float),
        ("lod_max", ctypes.c_float),
        ("border", _u32),
    ]


class ViewDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("mip_start", "mip_count", "slice_start", "slice_count", "format", "plane", "array")]


class FormatCaps(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("sampled", "filterable", "storage", "storage_read_write", "render", "blend", "depth", "copy")]


class SubresourceLayout(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("width", "height", "blocks_wide", "blocks_high", "block_size", "row_pitch")] + [("size", ctypes.c_uint64)]


class DepthTarget(ctypes.Structure):
    _fields_ = [("view", _vp), ("load", _u32), ("clear", ctypes.c_float), ("store", _u32), ("stencil_load", _u32), ("stencil_clear", _u32)]


class RenderPassDesc(ctypes.Structure):
    _fields_ = [("color", _vp), ("color_count", _u32), ("depth", ctypes.POINTER(DepthTarget))]


class GeometryDesc(ctypes.Structure):
    _fields_ = [(n, _u32) for n in ("kind", "vertex_format", "max_vertices", "index_format", "max_indices", "max_aabbs", "flags")]


class BlasDesc(ctypes.Structure):
    _fields_ = [("geometry", ctypes.POINTER(GeometryDesc)), ("count", _u32), ("prefer", _u32), ("allow_update", _u32)]


class BlasGeometry(ctypes.Structure):
    _fields_ = [
        ("kind", _u32),
        ("buffer", _vp),
        ("offset", ctypes.c_uint64),
        ("stride", _u32),
        ("count", _u32),
        ("indices", _vp),
        ("index_offset", ctypes.c_uint64),
        ("index_count", _u32),
    ]


_out = ctypes.POINTER(_vp)
for name, args in (
    ("compushady_device_create_texture2", [_vp, ctypes.POINTER(TextureDesc), _vp, ctypes.c_uint64, _out]),
    ("compushady_device_create_sampler2", [_vp, ctypes.POINTER(SamplerDesc), _out]),
    ("compushady_texture_view", [_vp, ctypes.POINTER(ViewDesc), _out]),
    ("compushady_device_format_caps", [_vp, _u32, ctypes.POINTER(FormatCaps)]),
    ("compushady_texture_plane_layout", [_vp, _u32, _u32, ctypes.POINTER(SubresourceLayout)]),
    ("compushady_device_create_blas_with", [_vp, ctypes.POINTER(BlasDesc), _out]),
    ("compushady_command_list_build_blas", [_vp, _vp, ctypes.POINTER(BlasGeometry), ctypes.c_size_t, _u32]),
    ("compushady_device_create_command_list", [_vp, _out]),
    ("compushady_device_submit", [_vp, _vp, _out]),
    ("compushady_fence_wait", [_vp]),
):
    getattr(_new, name).argtypes = args
    getattr(_new, name).restype = ctypes.c_int32


def validation_reports():
    """The filters of the Rust clean() helper (Global Constraints)."""

    def simultaneous_uav(m):
        return "Incompatible texture barrier layout" in m and "Binding Type In Descriptor: UAV" in m and "Layout: D3D12_BARRIER_LAYOUT_COMMON" in m

    def hazard(m):
        return not simultaneous_uav(m) and ("SYNC-HAZARD" in m or m.startswith("D3D12 ERROR") or m.startswith("D3D12 CORRUPTION") or "ResourceBarrier" in m or "RESOURCE_BARRIER" in m)

    messages = compushady.get_current_device().get_debug_messages()
    return [m for m in messages if (hazard(m) or "VUID-" in m) and "VUID-VkWriteDescriptorSet-dstSet-04611" not in m]


def as_native(desc):
    """begin_render's argtypes name _native's own descriptor type; this file's copy has the same layout."""
    return ctypes.cast(ctypes.byref(desc), ctypes.POINTER(_native._RenderPassDesc))


def call(fn, *args):
    """(error code, handle) of a C function that returns a handle through its last argument."""
    out = _vp()
    return fn(*args, ctypes.byref(out)), out


class CApiTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        validation_reports()  # drop what earlier modules left

    def tearDown(self):
        self.assertEqual(validation_reports(), [])

    def texture2(self, desc):
        code, handle = call(_new.compushady_device_create_texture2, self.device, ctypes.byref(desc), None, 0)
        if code == 0:
            self.addCleanup(_lib.compushady_resource_free, handle)
        return code, handle

    def test_format_caps(self):
        caps = FormatCaps()
        self.assertEqual(_new.compushady_device_format_caps(self.device, R8G8B8A8_UNORM, ctypes.byref(caps)), 0)
        self.assertTrue(caps.sampled and caps.copy)
        unknown = FormatCaps(*([7] * 8))
        self.assertEqual(_new.compushady_device_format_caps(self.device, 0xFFFF, ctypes.byref(unknown)), 0)
        self.assertEqual([getattr(unknown, n) for n, _ in FormatCaps._fields_], [0] * 8)

    def test_texture2_views_and_layouts(self):
        code, t = self.texture2(TextureDesc(2, 8, 8, 1, 1, 2, R8G8B8A8_UNORM, 0, 0))
        self.assertEqual(code, 0)
        self.assertEqual(self.texture2(TextureDesc(4, 8, 8, 1, 1, 1, R8G8B8A8_UNORM, 0, 0))[0], ERROR_VALUE)
        layout = SubresourceLayout()
        self.assertEqual(_new.compushady_texture_plane_layout(t, 1, 0, ctypes.byref(layout)), 0)
        self.assertEqual((layout.width, layout.height, layout.blocks_wide, layout.blocks_high, layout.block_size), (4, 4, 4, 4, 4))
        self.assertGreaterEqual(layout.size, layout.row_pitch * 3 + 16)
        self.assertEqual(_new.compushady_texture_plane_layout(t, 0, 9, ctypes.byref(layout)), ERROR_VALUE)
        for desc in (None, ctypes.byref(ViewDesc(1, 1, 0, 0, 0, 0, 0))):
            code, view = call(_new.compushady_texture_view, t, desc)
            if code == ERROR_UNSUPPORTED:
                self.skipTest("views on {0}".format(self.device.backend))
            self.assertEqual(code, 0)
            _lib.compushady_resource_free(view)
        self.assertEqual(call(_new.compushady_texture_view, t, ctypes.byref(ViewDesc(0, 0, 0, 0, 0, 9, 0)))[0], ERROR_VALUE)
        self.assertEqual(call(_new.compushady_texture_view, t, ctypes.byref(ViewDesc(0, 0, 0, 0, 0, 0, 3)))[0], ERROR_VALUE)

    def test_sampler2(self):
        def sampler(**fields):
            desc = SamplerDesc(lod_max=FLT_MAX)
            for name, value in fields.items():
                setattr(desc, name, value)
            code, handle = call(_new.compushady_device_create_sampler2, self.device, ctypes.byref(desc))
            if code == 0:
                _lib.compushady_sampler_free(handle)
            return code

        self.assertEqual(sampler(), 0)
        self.assertEqual(sampler(filter_min=1, filter_mag=1, filter_mip=1, anisotropy=8), 0)
        self.assertEqual(sampler(anisotropy=4), ERROR_SAMPLER)  # anisotropy needs every filter linear
        self.assertEqual(sampler(anisotropy=17, filter_min=1, filter_mag=1, filter_mip=1), ERROR_SAMPLER)
        self.assertEqual(sampler(lod_min=2.0, lod_max=1.0), ERROR_SAMPLER)
        self.assertEqual(sampler(border=3), ERROR_SAMPLER)
        self.assertEqual(sampler(address_mode_u=4), ERROR_SAMPLER)

    def test_copy_region_planes(self):
        t = Texture2D(4, 4, R8G8B8A8_UNORM)
        staging = Buffer(t.size, HEAP_UPLOAD)
        region = _native._CopyRegion()
        self.assertEqual(_lib.compushady_resource_copy_to(staging.handle, t.handle, ctypes.byref(region)), 0)
        region.dst_plane = 9
        self.assertEqual(_lib.compushady_resource_copy_to(staging.handle, t.handle, ctypes.byref(region)), ERROR_VALUE)
        region.dst_plane = 1  # a depth plane of a colour texture
        self.assertEqual(_lib.compushady_resource_copy_to(staging.handle, t.handle, ctypes.byref(region)), ERROR_VALUE)

    def test_stencil_load_on_a_depth_only_target(self):
        # ruling R3: a zeroed stencil_load is Load, an error on a depth-only target (spec §10.1)
        code, cl = call(_lib.compushady_device_create_command_list, self.device)
        if code == ERROR_UNSUPPORTED:
            self.skipTest("command lists on {0}".format(self.device.backend))
        self.assertEqual(code, 0)
        self.addCleanup(_lib.compushady_command_list_free, cl)
        d = Texture2D(4, 4, D32_FLOAT)
        target = DepthTarget(d.handle._as_parameter_, 1, 1.0, 1, 0, 0)
        desc = RenderPassDesc(None, 0, ctypes.pointer(target))
        self.assertEqual(_lib.compushady_command_list_begin_render(cl, as_native(desc)), ERROR_VALUE)
        target.stencil_load = 1  # Clear
        self.assertEqual(_lib.compushady_command_list_begin_render(cl, as_native(desc)), ERROR_VALUE)
        target.stencil_load = 2  # DontCare: what depth-only callers set
        self.assertEqual(_lib.compushady_command_list_begin_render(cl, as_native(desc)), 0)
        self.assertEqual(_lib.compushady_command_list_end_render(cl), 0)

    def test_build_blas_and_update(self):
        if compushady.get_backend().name not in ("d3d12", "vulkan", "metal"):
            self.skipTest("ray tracing needs the d3d12, vulkan or metal backend")
        staging = Buffer(36, HEAP_UPLOAD)
        staging.upload(struct.pack("9f", 0, 0, 0, 1, 0, 0, 0, 0, 1))
        vertices = Buffer(36)
        staging.copy_to(vertices)
        descs = (GeometryDesc * 1)(GeometryDesc(0, 0, 6, 2, 0, 0, 0))  # triangles, F32x3, up to 6 vertices, no indices

        def geometry(count):
            return (BlasGeometry * 1)(BlasGeometry(0, vertices.handle._as_parameter_, 0, 12, count, None, 0, 0))

        def run(blas, count, mode):
            code, lst = call(_new.compushady_device_create_command_list, self.device)
            self.assertEqual(code, 0)
            result = _new.compushady_command_list_build_blas(lst, blas, geometry(count), 1, mode)
            code, fence = call(_new.compushady_device_submit, self.device, lst)  # consumes the list
            self.assertEqual(code, 0)
            self.assertEqual(_new.compushady_fence_wait(fence), 0)
            _lib.compushady_fence_free(fence)
            return result

        code, fixed = call(_new.compushady_device_create_blas_with, self.device, ctypes.byref(BlasDesc(descs, 1, 0, 0)))
        if code == ERROR_UNSUPPORTED:
            self.skipTest("no ray tracing on this device")
        self.assertEqual(code, 0)
        self.addCleanup(_lib.compushady_blas_free, fixed)
        code, updatable = call(_new.compushady_device_create_blas_with, self.device, ctypes.byref(BlasDesc(descs, 1, 0, 1)))
        self.assertEqual(code, 0)
        self.addCleanup(_lib.compushady_blas_free, updatable)
        self.assertEqual(run(updatable, 3, 1), ERROR_VALUE, "update before a build")
        self.assertEqual(run(updatable, 3, 0), 0)
        self.assertEqual(run(updatable, 3, 1), 0)
        self.assertEqual(run(updatable, 6, 1), ERROR_VALUE, "another vertex count")
        self.assertEqual(run(fixed, 3, 0), 0)
        self.assertEqual(run(fixed, 3, 1), ERROR_VALUE, "no allow_update")
        self.assertEqual(run(updatable, 9, 0), ERROR_VALUE, "more vertices than the description")
        # Unknown flag bits and a non 0/1 allow_update are refused at creation.
        bad_flags = (GeometryDesc * 1)(GeometryDesc(0, 0, 6, 2, 0, 0, 4))
        self.assertEqual(call(_new.compushady_device_create_blas_with, self.device, ctypes.byref(BlasDesc(bad_flags, 1, 0, 0)))[0], ERROR_VALUE, "unknown geometry flag bit")
        self.assertEqual(call(_new.compushady_device_create_blas_with, self.device, ctypes.byref(BlasDesc(descs, 1, 0, 2)))[0], ERROR_VALUE, "allow_update must be 0 or 1")
