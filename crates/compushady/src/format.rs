//! Pixel formats.
//!
//! Formats keep the DXGI numbering used by compushady since its first release, so values
//! stored by existing programs (and the Python `compushady.formats` constants) stay valid.
//! Formats DXGI lacks use compushady-only values: ETC2/EAC at 0x1000, ASTC at 0x1100 + 4·i
//! (+1 sRGB, +2 HDR) for the i-th block size (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §3).
//! `D16_UNORM` is 0x1200: its DXGI value, 55, has always been compushady's `R16_UNORM`.

use crate::{Error, Result};

/// A pixel/texel format (DXGI numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Format(pub u32);

/// A plane of a texture: the whole texel (`All`), the depth or stencil of a depth-stencil
/// format, or the luma (`Y`) and chroma (`Uv`) of NV12 and P010.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum Plane {
    #[default]
    All = 0,
    Depth = 1,
    Stencil = 2,
    Y = 3,
    Uv = 4,
}

impl Plane {
    /// The C, Python and JS value.
    pub fn from_u32(v: u32) -> Option<Plane> {
        Some(match v {
            0 => Plane::All,
            1 => Plane::Depth,
            2 => Plane::Stencil,
            3 => Plane::Y,
            4 => Plane::Uv,
            _ => return None,
        })
    }
}

/// One plane of a multi-plane format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneInfo {
    pub plane: Plane,
    /// What the plane reads and copies as. The depth plane of `D24_UNORM_S8_UINT` copies as
    /// 4 bytes (24 bits of depth in the low bits, 8 unused) and reads as float.
    pub format: Format,
    /// Divisor of the texture size: (1, 1), or (2, 2) for the NV12 and P010 chroma.
    pub subsampling: (u32, u32),
}

const DEPTH_STENCIL_PLANES: &[PlaneInfo] = &[
    PlaneInfo { plane: Plane::Depth, format: Format::R32_FLOAT, subsampling: (1, 1) },
    PlaneInfo { plane: Plane::Stencil, format: Format::R8_UINT, subsampling: (1, 1) },
];

const NV12_PLANES: &[PlaneInfo] = &[
    PlaneInfo { plane: Plane::Y, format: Format::R8_UNORM, subsampling: (1, 1) },
    PlaneInfo { plane: Plane::Uv, format: Format::R8G8_UNORM, subsampling: (2, 2) },
];

const P010_PLANES: &[PlaneInfo] = &[
    PlaneInfo { plane: Plane::Y, format: Format::R16_UNORM, subsampling: (1, 1) },
    PlaneInfo { plane: Plane::Uv, format: Format::R16G16_UNORM, subsampling: (2, 2) },
];

/// `NAME = value, bytes per block, block width, block height;` (bytes 0: planar).
macro_rules! formats {
    ($($name:ident = $value:expr, $size:expr, $bw:expr, $bh:expr;)*) => {
        impl Format {
            $(pub const $name: Format = Format($value);)*

            /// Every format known to compushady.
            pub const ALL: &'static [Format] = &[$(Format::$name),*];

            /// Size in bytes of a single texel: `None` for unknown, block-compressed and planar formats.
            pub const fn pixel_size(self) -> Option<u32> {
                match self.0 {
                    $($value => if $bw == 1 && $bh == 1 && $size > 0 { Some($size) } else { None },)*
                    _ => None,
                }
            }

            /// Bytes per block (per texel for 1×1 formats): `None` for unknown and planar formats.
            pub const fn block_size(self) -> Option<u32> {
                match self.0 {
                    $($value => if $size > 0 { Some($size) } else { None },)*
                    _ => None,
                }
            }

            /// Block width and height in texels: (1, 1) for uncompressed (and unknown) formats.
            pub const fn block_extent(self) -> (u32, u32) {
                match self.0 {
                    $($value => ($bw, $bh),)*
                    _ => (1, 1),
                }
            }

            /// The constant name (as exposed in `compushady.formats`).
            pub const fn name(self) -> Option<&'static str> {
                match self.0 {
                    $($value => Some(stringify!($name)),)*
                    _ => None,
                }
            }
        }
    };
}

formats! {
    R32G32B32A32_FLOAT = 2, 16, 1, 1;
    R32G32B32A32_UINT = 3, 16, 1, 1;
    R32G32B32A32_SINT = 4, 16, 1, 1;
    R32G32B32_FLOAT = 6, 12, 1, 1;
    R32G32B32_UINT = 7, 12, 1, 1;
    R32G32B32_SINT = 8, 12, 1, 1;
    R16G16B16A16_FLOAT = 10, 8, 1, 1;
    R16G16B16A16_UNORM = 11, 8, 1, 1;
    R16G16B16A16_UINT = 12, 8, 1, 1;
    R16G16B16A16_SNORM = 13, 8, 1, 1;
    R16G16B16A16_SINT = 14, 8, 1, 1;
    R32G32_FLOAT = 16, 8, 1, 1;
    R32G32_UINT = 17, 8, 1, 1;
    R32G32_SINT = 18, 8, 1, 1;
    R10G10B10A2_UNORM = 24, 4, 1, 1;
    R10G10B10A2_UINT = 25, 4, 1, 1;
    R8G8B8A8_UNORM = 28, 4, 1, 1;
    R8G8B8A8_UNORM_SRGB = 29, 4, 1, 1;
    R8G8B8A8_UINT = 30, 4, 1, 1;
    R8G8B8A8_SNORM = 31, 4, 1, 1;
    R8G8B8A8_SINT = 32, 4, 1, 1;
    R16G16_FLOAT = 34, 4, 1, 1;
    R16G16_UNORM = 35, 4, 1, 1;
    R16G16_UINT = 36, 4, 1, 1;
    R16G16_SNORM = 37, 4, 1, 1;
    R16G16_SINT = 38, 4, 1, 1;
    D32_FLOAT = 40, 4, 1, 1;
    R32_FLOAT = 41, 4, 1, 1;
    R32_UINT = 42, 4, 1, 1;
    R32_SINT = 43, 4, 1, 1;
    R8G8_UNORM = 49, 2, 1, 1;
    R8G8_UINT = 50, 2, 1, 1;
    R8G8_SNORM = 51, 2, 1, 1;
    R8G8_SINT = 52, 2, 1, 1;
    R16_FLOAT = 54, 2, 1, 1;
    // compushady always exposed R16_UNORM as 55 (DXGI's D16_UNORM); kept for compatibility.
    R16_UNORM = 55, 2, 1, 1;
    R16_UINT = 57, 2, 1, 1;
    R16_SNORM = 58, 2, 1, 1;
    R16_SINT = 59, 2, 1, 1;
    R8_UNORM = 61, 1, 1, 1;
    R8_UINT = 62, 1, 1, 1;
    R8_SNORM = 63, 1, 1, 1;
    R8_SINT = 64, 1, 1, 1;
    B8G8R8A8_UNORM = 87, 4, 1, 1;
    B8G8R8A8_UNORM_SRGB = 91, 4, 1, 1;
    // Packed floats and depth-stencil (depth-stencil copies go per plane).
    D32_FLOAT_S8X24_UINT = 20, 8, 1, 1;
    R11G11B10_FLOAT = 26, 4, 1, 1;
    D24_UNORM_S8_UINT = 45, 4, 1, 1;
    R9G9B9E5_SHAREDEXP = 67, 4, 1, 1;
    // BC.
    BC1_UNORM = 71, 8, 4, 4;
    BC1_UNORM_SRGB = 72, 8, 4, 4;
    BC2_UNORM = 74, 16, 4, 4;
    BC2_UNORM_SRGB = 75, 16, 4, 4;
    BC3_UNORM = 77, 16, 4, 4;
    BC3_UNORM_SRGB = 78, 16, 4, 4;
    BC4_UNORM = 80, 8, 4, 4;
    BC4_SNORM = 81, 8, 4, 4;
    BC5_UNORM = 83, 16, 4, 4;
    BC5_SNORM = 84, 16, 4, 4;
    BC6H_UF16 = 95, 16, 4, 4;
    BC6H_SF16 = 96, 16, 4, 4;
    BC7_UNORM = 98, 16, 4, 4;
    BC7_UNORM_SRGB = 99, 16, 4, 4;
    // Planar: Y R8_UNORM (1, 1) and UV R8G8_UNORM (2, 2).
    NV12 = 103, 0, 1, 1;
    // Planar: Y R16_UNORM (1, 1) and UV R16G16_UNORM (2, 2), 10 bits in the high ones.
    P010 = 104, 0, 1, 1;
    // ETC2/EAC.
    ETC2_R8G8B8_UNORM = 0x1000, 8, 4, 4;
    ETC2_R8G8B8_UNORM_SRGB = 0x1001, 8, 4, 4;
    ETC2_R8G8B8A1_UNORM = 0x1002, 8, 4, 4;
    ETC2_R8G8B8A1_UNORM_SRGB = 0x1003, 8, 4, 4;
    ETC2_R8G8B8A8_UNORM = 0x1004, 16, 4, 4;
    ETC2_R8G8B8A8_UNORM_SRGB = 0x1005, 16, 4, 4;
    EAC_R11_UNORM = 0x1006, 8, 4, 4;
    EAC_R11_SNORM = 0x1007, 8, 4, 4;
    EAC_R11G11_UNORM = 0x1008, 16, 4, 4;
    EAC_R11G11_SNORM = 0x1009, 16, 4, 4;
    // 16-bit depth (DXGI's 55 is R16_UNORM here).
    D16_UNORM = 0x1200, 2, 1, 1;
    // ASTC: 0x1100 + 4·i (+1 sRGB, +2 HDR).
    ASTC_4X4_UNORM = 0x1100, 16, 4, 4;
    ASTC_4X4_UNORM_SRGB = 0x1101, 16, 4, 4;
    ASTC_4X4_HDR = 0x1102, 16, 4, 4;
    ASTC_5X4_UNORM = 0x1104, 16, 5, 4;
    ASTC_5X4_UNORM_SRGB = 0x1105, 16, 5, 4;
    ASTC_5X4_HDR = 0x1106, 16, 5, 4;
    ASTC_5X5_UNORM = 0x1108, 16, 5, 5;
    ASTC_5X5_UNORM_SRGB = 0x1109, 16, 5, 5;
    ASTC_5X5_HDR = 0x110A, 16, 5, 5;
    ASTC_6X5_UNORM = 0x110C, 16, 6, 5;
    ASTC_6X5_UNORM_SRGB = 0x110D, 16, 6, 5;
    ASTC_6X5_HDR = 0x110E, 16, 6, 5;
    ASTC_6X6_UNORM = 0x1110, 16, 6, 6;
    ASTC_6X6_UNORM_SRGB = 0x1111, 16, 6, 6;
    ASTC_6X6_HDR = 0x1112, 16, 6, 6;
    ASTC_8X5_UNORM = 0x1114, 16, 8, 5;
    ASTC_8X5_UNORM_SRGB = 0x1115, 16, 8, 5;
    ASTC_8X5_HDR = 0x1116, 16, 8, 5;
    ASTC_8X6_UNORM = 0x1118, 16, 8, 6;
    ASTC_8X6_UNORM_SRGB = 0x1119, 16, 8, 6;
    ASTC_8X6_HDR = 0x111A, 16, 8, 6;
    ASTC_8X8_UNORM = 0x111C, 16, 8, 8;
    ASTC_8X8_UNORM_SRGB = 0x111D, 16, 8, 8;
    ASTC_8X8_HDR = 0x111E, 16, 8, 8;
    ASTC_10X5_UNORM = 0x1120, 16, 10, 5;
    ASTC_10X5_UNORM_SRGB = 0x1121, 16, 10, 5;
    ASTC_10X5_HDR = 0x1122, 16, 10, 5;
    ASTC_10X6_UNORM = 0x1124, 16, 10, 6;
    ASTC_10X6_UNORM_SRGB = 0x1125, 16, 10, 6;
    ASTC_10X6_HDR = 0x1126, 16, 10, 6;
    ASTC_10X8_UNORM = 0x1128, 16, 10, 8;
    ASTC_10X8_UNORM_SRGB = 0x1129, 16, 10, 8;
    ASTC_10X8_HDR = 0x112A, 16, 10, 8;
    ASTC_10X10_UNORM = 0x112C, 16, 10, 10;
    ASTC_10X10_UNORM_SRGB = 0x112D, 16, 10, 10;
    ASTC_10X10_HDR = 0x112E, 16, 10, 10;
    ASTC_12X10_UNORM = 0x1130, 16, 12, 10;
    ASTC_12X10_UNORM_SRGB = 0x1131, 16, 12, 10;
    ASTC_12X10_HDR = 0x1132, 16, 12, 10;
    ASTC_12X12_UNORM = 0x1134, 16, 12, 12;
    ASTC_12X12_UNORM_SRGB = 0x1135, 16, 12, 12;
    ASTC_12X12_HDR = 0x1136, 16, 12, 12;
}

impl Format {
    /// An unsigned or signed integer colour format (`*_UINT`, `*_SINT`; not a depth format).
    pub fn is_integer(self) -> bool {
        !self.is_depth() && self.name().is_some_and(|n| n.ends_with("_UINT") || n.ends_with("_SINT"))
    }

    pub fn is_depth(self) -> bool {
        matches!(self, Format::D32_FLOAT | Format::D16_UNORM | Format::D24_UNORM_S8_UINT | Format::D32_FLOAT_S8X24_UINT)
    }

    pub const fn has_stencil(self) -> bool {
        matches!(self.0, 20 | 45)
    }

    pub const fn is_compressed(self) -> bool {
        let (w, h) = self.block_extent();
        w > 1 || h > 1
    }

    /// BC1–BC7: mip 0 width and height must be multiples of 4 (spec §3.3).
    pub const fn is_bc(self) -> bool {
        matches!(self.0, 71..=84 | 95..=99) && self.block_size().is_some()
    }

    pub const fn is_planar(self) -> bool {
        matches!(self.0, 103 | 104)
    }

    const fn is_astc(self) -> bool {
        self.0 >= 0x1100 && self.0 <= 0x1136 && self.0 % 4 != 3
    }

    pub const fn is_srgb(self) -> bool {
        matches!(self.0, 29 | 72 | 75 | 78 | 91 | 99 | 0x1001 | 0x1003 | 0x1005) || (self.is_astc() && self.0 % 4 == 1)
    }

    /// The formats a view of a `mutable_format` texture can use are those of the same family
    /// (spec §4.2). The value is the family's UNORM (or FLOAT) member; a format alone in its
    /// family returns its own value.
    pub const fn view_family(self) -> u32 {
        match self.0 {
            28..=32 => 28,
            87 | 91 => 87,
            41..=43 => 41,
            72 | 75 | 78 | 99 | 0x1001 | 0x1003 | 0x1005 => self.0 - 1,
            v if self.is_astc() && v % 4 == 1 => v - 1,
            v => v,
        }
    }

    /// The planes of a multi-plane format; empty for single-plane formats.
    pub const fn planes(self) -> &'static [PlaneInfo] {
        match self.0 {
            20 | 45 => DEPTH_STENCIL_PLANES,
            103 => NV12_PLANES,
            104 => P010_PLANES,
            _ => &[],
        }
    }

    pub const fn plane_count(self) -> u32 {
        let n = self.planes().len() as u32;
        if n == 0 { 1 } else { n }
    }

    /// The plane slice (D3D12's `PlaneSlice`) and description of `plane`.
    pub fn resolve_plane(self, plane: Plane) -> Result<(u32, PlaneInfo)> {
        let planes = self.planes();
        let name = self.name().unwrap_or("this format");
        if planes.is_empty() {
            return match plane {
                Plane::All => Ok((0, PlaneInfo { plane: Plane::All, format: self, subsampling: (1, 1) })),
                Plane::Depth if self == Format::D32_FLOAT || self == Format::D16_UNORM => Ok((0, PlaneInfo { plane: Plane::All, format: self, subsampling: (1, 1) })),
                p => Err(Error::Value(format!("{name} has no {p:?} plane"))),
            };
        }
        if plane == Plane::All {
            return Err(Error::Value(format!("{name} has several planes: name one of {:?}", planes.iter().map(|p| p.plane).collect::<Vec<_>>())));
        }
        planes
            .iter()
            .position(|p| p.plane == plane)
            .map(|i| (i as u32, planes[i]))
            .ok_or_else(|| Error::Value(format!("{name} has no {plane:?} plane")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (format, value, block extent, block size, sRGB, view family) for every non-ASTC new format
    /// and a sample of the existing ones (spec §8.1).
    const TABLE: &[(Format, u32, (u32, u32), Option<u32>, bool, u32)] = &[
        (Format::R8G8B8A8_UNORM, 28, (1, 1), Some(4), false, 28),
        (Format::R8G8B8A8_UNORM_SRGB, 29, (1, 1), Some(4), true, 28),
        (Format::R8G8B8A8_SINT, 32, (1, 1), Some(4), false, 28),
        (Format::B8G8R8A8_UNORM_SRGB, 91, (1, 1), Some(4), true, 87),
        (Format::R32_UINT, 42, (1, 1), Some(4), false, 41),
        (Format::D32_FLOAT, 40, (1, 1), Some(4), false, 40),
        (Format::R16_UNORM, 55, (1, 1), Some(2), false, 55),
        (Format::D32_FLOAT_S8X24_UINT, 20, (1, 1), Some(8), false, 20),
        (Format::R11G11B10_FLOAT, 26, (1, 1), Some(4), false, 26),
        (Format::D24_UNORM_S8_UINT, 45, (1, 1), Some(4), false, 45),
        (Format::R9G9B9E5_SHAREDEXP, 67, (1, 1), Some(4), false, 67),
        (Format::BC1_UNORM, 71, (4, 4), Some(8), false, 71),
        (Format::BC1_UNORM_SRGB, 72, (4, 4), Some(8), true, 71),
        (Format::BC2_UNORM, 74, (4, 4), Some(16), false, 74),
        (Format::BC2_UNORM_SRGB, 75, (4, 4), Some(16), true, 74),
        (Format::BC3_UNORM, 77, (4, 4), Some(16), false, 77),
        (Format::BC3_UNORM_SRGB, 78, (4, 4), Some(16), true, 77),
        (Format::BC4_UNORM, 80, (4, 4), Some(8), false, 80),
        (Format::BC4_SNORM, 81, (4, 4), Some(8), false, 81),
        (Format::BC5_UNORM, 83, (4, 4), Some(16), false, 83),
        (Format::BC5_SNORM, 84, (4, 4), Some(16), false, 84),
        (Format::BC6H_UF16, 95, (4, 4), Some(16), false, 95),
        (Format::BC6H_SF16, 96, (4, 4), Some(16), false, 96),
        (Format::BC7_UNORM, 98, (4, 4), Some(16), false, 98),
        (Format::BC7_UNORM_SRGB, 99, (4, 4), Some(16), true, 98),
        (Format::NV12, 103, (1, 1), None, false, 103),
        (Format::P010, 104, (1, 1), None, false, 104),
        (Format::ETC2_R8G8B8_UNORM, 0x1000, (4, 4), Some(8), false, 0x1000),
        (Format::ETC2_R8G8B8_UNORM_SRGB, 0x1001, (4, 4), Some(8), true, 0x1000),
        (Format::ETC2_R8G8B8A1_UNORM, 0x1002, (4, 4), Some(8), false, 0x1002),
        (Format::ETC2_R8G8B8A1_UNORM_SRGB, 0x1003, (4, 4), Some(8), true, 0x1002),
        (Format::ETC2_R8G8B8A8_UNORM, 0x1004, (4, 4), Some(16), false, 0x1004),
        (Format::ETC2_R8G8B8A8_UNORM_SRGB, 0x1005, (4, 4), Some(16), true, 0x1004),
        (Format::EAC_R11_UNORM, 0x1006, (4, 4), Some(8), false, 0x1006),
        (Format::EAC_R11_SNORM, 0x1007, (4, 4), Some(8), false, 0x1007),
        (Format::EAC_R11G11_UNORM, 0x1008, (4, 4), Some(16), false, 0x1008),
        (Format::EAC_R11G11_SNORM, 0x1009, (4, 4), Some(16), false, 0x1009),
    ];

    const ASTC_BLOCKS: [(u32, u32); 14] = [(4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (8, 5), (8, 6), (8, 8), (10, 5), (10, 6), (10, 8), (10, 10), (12, 10), (12, 12)];

    #[test]
    fn table() {
        for &(f, value, extent, size, srgb, family) in TABLE {
            let n = f.name().unwrap();
            assert_eq!(f.0, value, "{n}");
            assert_eq!(f.block_extent(), extent, "{n}");
            assert_eq!(f.block_size(), size, "{n}");
            assert_eq!(f.is_srgb(), srgb, "{n}");
            assert_eq!(f.view_family(), family, "{n}");
            assert_eq!(f.is_compressed(), extent != (1, 1), "{n}");
        }
    }

    #[test]
    fn astc() {
        for (i, &(w, h)) in ASTC_BLOCKS.iter().enumerate() {
            for (k, suffix) in ["UNORM", "UNORM_SRGB", "HDR"].iter().enumerate() {
                let f = Format(0x1100 + 4 * i as u32 + k as u32);
                assert_eq!(f.name().unwrap(), format!("ASTC_{w}X{h}_{suffix}"), "{f:?}");
                assert_eq!(f.block_extent(), (w, h));
                assert_eq!(f.block_size(), Some(16));
                assert_eq!(f.pixel_size(), None);
                assert_eq!(f.is_srgb(), k == 1);
                assert_eq!(f.view_family(), if k == 2 { f.0 } else { 0x1100 + 4 * i as u32 });
            }
        }
        assert_eq!(Format::ASTC_4X4_UNORM.0, 0x1100);
        assert_eq!(Format::ASTC_12X12_HDR.0, 0x1136);
    }

    #[test]
    fn existing_pixel_sizes_are_unchanged() {
        let old: &[(u32, u32)] = &[
            (2, 16), (3, 16), (4, 16), (6, 12), (7, 12), (8, 12), (10, 8), (11, 8), (12, 8), (13, 8), (14, 8), (16, 8), (17, 8), (18, 8),
            (24, 4), (25, 4), (28, 4), (29, 4), (30, 4), (31, 4), (32, 4), (34, 4), (35, 4), (36, 4), (37, 4), (38, 4), (40, 4), (41, 4),
            (42, 4), (43, 4), (49, 2), (50, 2), (51, 2), (52, 2), (54, 2), (55, 2), (57, 2), (58, 2), (59, 2), (61, 1), (62, 1), (63, 1),
            (64, 1), (87, 4), (91, 4),
        ];
        for &(v, size) in old {
            assert_eq!(Format(v).pixel_size(), Some(size), "{v}");
            assert_eq!(Format(v).block_size(), Some(size), "{v}");
            assert!(Format(v).planes().is_empty(), "{v}");
        }
        assert_eq!(Format::BC7_UNORM.pixel_size(), None);
        assert_eq!(Format::NV12.pixel_size(), None);
        assert_eq!(Format::D32_FLOAT_S8X24_UINT.pixel_size(), Some(8));
    }

    #[test]
    fn names_round_trip_and_values_are_unique() {
        assert_eq!(Format::ALL.len(), 118);
        for f in Format::ALL {
            let n = f.name().unwrap();
            assert_eq!(Format::ALL.iter().filter(|g| g.name() == Some(n)).count(), 1, "{n}");
            assert_eq!(Format::ALL.iter().filter(|g| g.0 == f.0).count(), 1, "{n}");
        }
        assert_eq!(Format(1).name(), None);
        assert_eq!(Format(1).block_size(), None);
    }

    #[test]
    fn planes() {
        let ds = Format::D24_UNORM_S8_UINT.planes();
        assert_eq!(ds.len(), 2);
        assert_eq!((ds[0].plane, ds[0].format, ds[0].subsampling), (Plane::Depth, Format::R32_FLOAT, (1, 1)));
        assert_eq!((ds[1].plane, ds[1].format, ds[1].subsampling), (Plane::Stencil, Format::R8_UINT, (1, 1)));
        assert_eq!(Format::D32_FLOAT_S8X24_UINT.planes(), ds);
        let nv = Format::NV12.planes();
        assert_eq!((nv[0].plane, nv[0].format, nv[0].subsampling), (Plane::Y, Format::R8_UNORM, (1, 1)));
        assert_eq!((nv[1].plane, nv[1].format, nv[1].subsampling), (Plane::Uv, Format::R8G8_UNORM, (2, 2)));
        let p010 = Format::P010.planes();
        assert_eq!((p010[0].plane, p010[0].format, p010[0].subsampling), (Plane::Y, Format::R16_UNORM, (1, 1)));
        assert_eq!((p010[1].plane, p010[1].format, p010[1].subsampling), (Plane::Uv, Format::R16G16_UNORM, (2, 2)));
        assert!(Format::P010.is_planar() && Format::P010.plane_count() == 2);
        assert!(Format::D32_FLOAT.planes().is_empty());
        assert_eq!(Format::NV12.plane_count(), 2);
        assert_eq!(Format::BC1_UNORM.plane_count(), 1);
        assert!(Format::NV12.is_planar() && !Format::D24_UNORM_S8_UINT.is_planar());
        assert!(Format::D24_UNORM_S8_UINT.is_depth() && Format::D24_UNORM_S8_UINT.has_stencil());
        assert!(Format::D32_FLOAT.is_depth() && !Format::D32_FLOAT.has_stencil());
        assert!(Format::D16_UNORM.is_depth() && !Format::D16_UNORM.has_stencil() && Format::D16_UNORM.planes().is_empty());
        assert_eq!((Format::D16_UNORM.pixel_size(), Format::D16_UNORM.view_family()), (Some(2), 0x1200));
        assert!(Format::BC1_UNORM.is_bc() && Format::BC7_UNORM_SRGB.is_bc() && !Format::ETC2_R8G8B8_UNORM.is_bc());
        assert!(!Format(73).is_bc());
    }

    #[test]
    fn resolve_plane() {
        assert_eq!(Format::BC1_UNORM.resolve_plane(Plane::All).unwrap(), (0, PlaneInfo { plane: Plane::All, format: Format::BC1_UNORM, subsampling: (1, 1) }));
        assert_eq!(Format::D32_FLOAT.resolve_plane(Plane::Depth).unwrap().1.plane, Plane::All);
        assert_eq!(Format::D16_UNORM.resolve_plane(Plane::Depth).unwrap().1.plane, Plane::All);
        assert_eq!(Format::D32_FLOAT_S8X24_UINT.resolve_plane(Plane::Stencil).unwrap().0, 1);
        assert_eq!(Format::NV12.resolve_plane(Plane::Uv).unwrap().0, 1);
        assert!(Format::NV12.resolve_plane(Plane::All).is_err());
        assert!(Format::NV12.resolve_plane(Plane::Depth).is_err());
        assert!(Format::R8G8B8A8_UNORM.resolve_plane(Plane::Stencil).is_err());
        assert_eq!(Plane::from_u32(4), Some(Plane::Uv));
        assert_eq!(Plane::from_u32(5), None);
    }
}
