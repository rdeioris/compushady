R32G32B32A32_FLOAT = 2
R32G32B32A32_UINT = 3
R32G32B32A32_SINT = 4
R32G32B32_FLOAT = 6
R32G32B32_UINT = 7
R32G32B32_SINT = 8
R16G16B16A16_FLOAT = 10
R16G16B16A16_UNORM = 11
R16G16B16A16_UINT = 12
R16G16B16A16_SNORM = 13
R16G16B16A16_SINT = 14
R32G32_FLOAT = 16
R32G32_UINT = 17
R32G32_SINT = 18
R10G10B10A2_UNORM = 24
R10G10B10A2_UINT = 25
R8G8B8A8_UNORM = 28
R8G8B8A8_UNORM_SRGB = 29
R8G8B8A8_UINT = 30
R8G8B8A8_SNORM = 31
R8G8B8A8_SINT = 32
R16G16_FLOAT = 34
R16G16_UNORM = 35
R16G16_UINT = 36
R16G16_SNORM = 37
R16G16_SINT = 38
D32_FLOAT = 40
R32_FLOAT = 41
R32_UINT = 42
R32_SINT = 43
R8G8_UNORM = 49
R8G8_UINT = 50
R8G8_SNORM = 51
R8G8_SINT = 52
R16_FLOAT = 54
R16_UNORM = 55
R16_UINT = 57
R16_SNORM = 58
R16_SINT = 59
R8_UNORM = 61
R8_UINT = 62
R8_SNORM = 63
R8_SINT = 64
B8G8R8A8_UNORM = 87
B8G8R8A8_UNORM_SRGB = 91
D32_FLOAT_S8X24_UINT = 20
R11G11B10_FLOAT = 26
D24_UNORM_S8_UINT = 45
R9G9B9E5_SHAREDEXP = 67
BC1_UNORM = 71
BC1_UNORM_SRGB = 72
BC2_UNORM = 74
BC2_UNORM_SRGB = 75
BC3_UNORM = 77
BC3_UNORM_SRGB = 78
BC4_UNORM = 80
BC4_SNORM = 81
BC5_UNORM = 83
BC5_SNORM = 84
BC6H_UF16 = 95
BC6H_SF16 = 96
BC7_UNORM = 98
BC7_UNORM_SRGB = 99
NV12 = 103
P010 = 104
ETC2_R8G8B8_UNORM = 0x1000
ETC2_R8G8B8_UNORM_SRGB = 0x1001
ETC2_R8G8B8A1_UNORM = 0x1002
ETC2_R8G8B8A1_UNORM_SRGB = 0x1003
ETC2_R8G8B8A8_UNORM = 0x1004
ETC2_R8G8B8A8_UNORM_SRGB = 0x1005
EAC_R11_UNORM = 0x1006
EAC_R11_SNORM = 0x1007
EAC_R11G11_UNORM = 0x1008
EAC_R11G11_SNORM = 0x1009
ASTC_4X4_UNORM = 0x1100
ASTC_4X4_UNORM_SRGB = 0x1101
ASTC_4X4_HDR = 0x1102
ASTC_5X4_UNORM = 0x1104
ASTC_5X4_UNORM_SRGB = 0x1105
ASTC_5X4_HDR = 0x1106
ASTC_5X5_UNORM = 0x1108
ASTC_5X5_UNORM_SRGB = 0x1109
ASTC_5X5_HDR = 0x110A
ASTC_6X5_UNORM = 0x110C
ASTC_6X5_UNORM_SRGB = 0x110D
ASTC_6X5_HDR = 0x110E
ASTC_6X6_UNORM = 0x1110
ASTC_6X6_UNORM_SRGB = 0x1111
ASTC_6X6_HDR = 0x1112
ASTC_8X5_UNORM = 0x1114
ASTC_8X5_UNORM_SRGB = 0x1115
ASTC_8X5_HDR = 0x1116
ASTC_8X6_UNORM = 0x1118
ASTC_8X6_UNORM_SRGB = 0x1119
ASTC_8X6_HDR = 0x111A
ASTC_8X8_UNORM = 0x111C
ASTC_8X8_UNORM_SRGB = 0x111D
ASTC_8X8_HDR = 0x111E
ASTC_10X5_UNORM = 0x1120
ASTC_10X5_UNORM_SRGB = 0x1121
ASTC_10X5_HDR = 0x1122
ASTC_10X6_UNORM = 0x1124
ASTC_10X6_UNORM_SRGB = 0x1125
ASTC_10X6_HDR = 0x1126
ASTC_10X8_UNORM = 0x1128
ASTC_10X8_UNORM_SRGB = 0x1129
ASTC_10X8_HDR = 0x112A
ASTC_10X10_UNORM = 0x112C
ASTC_10X10_UNORM_SRGB = 0x112D
ASTC_10X10_HDR = 0x112E
ASTC_12X10_UNORM = 0x1130
ASTC_12X10_UNORM_SRGB = 0x1131
ASTC_12X10_HDR = 0x1132
ASTC_12X12_UNORM = 0x1134
ASTC_12X12_UNORM_SRGB = 0x1135
ASTC_12X12_HDR = 0x1136
# 16-bit depth: compushady-only value (DXGI's 55 is R16_UNORM here)
D16_UNORM = 0x1200

_pixel_size = {}
_pixel_size[D32_FLOAT] = 4
_pixel_size[R32G32B32A32_FLOAT] = 16
_pixel_size[R32G32B32A32_UINT] = 16
_pixel_size[R32G32B32A32_SINT] = 16
_pixel_size[R32G32B32_FLOAT] = 12
_pixel_size[R32G32B32_UINT] = 12
_pixel_size[R32G32B32_SINT] = 12
_pixel_size[R16G16B16A16_FLOAT] = 8
_pixel_size[R16G16B16A16_UNORM] = 8
_pixel_size[R16G16B16A16_UINT] = 8
_pixel_size[R16G16B16A16_SNORM] = 8
_pixel_size[R16G16B16A16_SINT] = 8
_pixel_size[R32G32_FLOAT] = 8
_pixel_size[R32G32_UINT] = 8
_pixel_size[R32G32_SINT] = 8
_pixel_size[R10G10B10A2_UNORM] = 4
_pixel_size[R10G10B10A2_UINT] = 4
_pixel_size[R8G8B8A8_UNORM] = 4
_pixel_size[R8G8B8A8_UNORM_SRGB] = 4
_pixel_size[R8G8B8A8_UINT] = 4
_pixel_size[R8G8B8A8_SNORM] = 4
_pixel_size[R8G8B8A8_SINT] = 4
_pixel_size[R16G16_FLOAT] = 4
_pixel_size[R16G16_UNORM] = 4
_pixel_size[R16G16_UINT] = 4
_pixel_size[R16G16_SNORM] = 4
_pixel_size[R16G16_SINT] = 4
_pixel_size[R32_FLOAT] = 4
_pixel_size[R32_UINT] = 4
_pixel_size[R32_SINT] = 4
_pixel_size[R8G8_UNORM] = 2
_pixel_size[R8G8_UINT] = 2
_pixel_size[R8G8_SNORM] = 2
_pixel_size[R8G8_SINT] = 2
_pixel_size[R16_FLOAT] = 2
_pixel_size[R16_UNORM] = 2
_pixel_size[R16_UINT] = 2
_pixel_size[R16_SNORM] = 2
_pixel_size[R16_SINT] = 2
_pixel_size[R8_UNORM] = 1
_pixel_size[R8_UINT] = 1
_pixel_size[R8_SNORM] = 1
_pixel_size[R8_SINT] = 1
_pixel_size[B8G8R8A8_UNORM] = 4
_pixel_size[B8G8R8A8_UNORM_SRGB] = 4

_pixel_size[R11G11B10_FLOAT] = 4
_pixel_size[R9G9B9E5_SHAREDEXP] = 4
_pixel_size[D24_UNORM_S8_UINT] = 4
_pixel_size[D32_FLOAT_S8X24_UINT] = 8
_pixel_size[D16_UNORM] = 2

# (bytes per block, block width, block height) of the block-compressed formats
_blocks = {}
for _f in (BC1_UNORM, BC1_UNORM_SRGB, BC4_UNORM, BC4_SNORM) + tuple(range(ETC2_R8G8B8_UNORM, ETC2_R8G8B8A1_UNORM_SRGB + 1)) + (EAC_R11_UNORM, EAC_R11_SNORM):
    _blocks[_f] = (8, 4, 4)
for _f in (BC2_UNORM, BC2_UNORM_SRGB, BC3_UNORM, BC3_UNORM_SRGB, BC5_UNORM, BC5_SNORM, BC6H_UF16, BC6H_SF16, BC7_UNORM, BC7_UNORM_SRGB,
           ETC2_R8G8B8A8_UNORM, ETC2_R8G8B8A8_UNORM_SRGB, EAC_R11G11_UNORM, EAC_R11G11_SNORM):
    _blocks[_f] = (16, 4, 4)
for _i, (_w, _h) in enumerate(((4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (8, 5), (8, 6), (8, 8), (10, 5), (10, 6), (10, 8), (10, 10), (12, 10), (12, 12))):
    for _f in range(3):
        _blocks[0x1100 + 4 * _i + _f] = (16, _w, _h)


def get_pixel_size(format):
    return _pixel_size[format]


def get_block_size(format):
    """Bytes per block (per texel for uncompressed formats); NV12 and P010 have none (planar)."""
    if format in _blocks:
        return _blocks[format][0]
    return _pixel_size[format]


def get_block_extent(format):
    """(width, height) of a block in texels: (1, 1) for uncompressed formats."""
    if format in _blocks:
        return _blocks[format][1:]
    return (1, 1)


def _numpy_layouts():
    import re

    out = {}
    kinds = {"FLOAT": "float", "UNORM": "uint", "UNORM_SRGB": "uint", "UINT": "uint", "SNORM": "int", "SINT": "int", "SHAREDEXP": "uint"}
    pattern = re.compile(r"^((?:[RGBAX]\d+)+)_(FLOAT|UNORM_SRGB|UNORM|UINT|SNORM|SINT|SHAREDEXP)$")
    for name, value in list(globals().items()):
        if not isinstance(value, int) or name.startswith("_"):
            continue
        match = pattern.match(name)
        if not match:
            continue
        bits = [int(b) for b in re.findall(r"\d+", match.group(1))]
        if len(set(bits)) == 1 and bits[0] in (8, 16, 32) and not (bits[0] == 8 and match.group(2) == "FLOAT"):
            out[value] = (kinds[match.group(2)] + str(bits[0]), len(bits))
        elif sum(bits) == 32:
            out[value] = ("uint32", 1)  # packed: R10G10B10A2, R11G11B10, R9G9B9E5
    for name, layout in (("D32_FLOAT", ("float32", 1)), ("D16_UNORM", ("uint16", 1))):
        if name in globals():
            out[globals()[name]] = layout
    return out


_numpy = _numpy_layouts()


def numpy_layout(format):
    """(dtype name, channels) of one texel of ``format`` as numpy sees it. Packed formats
    (R10G10B10A2, R11G11B10_FLOAT, R9G9B9E5) are one uint32. ValueError for block-compressed,
    planar and depth-stencil formats, which have no array form."""
    try:
        return _numpy[format]
    except KeyError:
        raise ValueError("format {0} has no numpy layout (use readback2d/upload2d)".format(format))
