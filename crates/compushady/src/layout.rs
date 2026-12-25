//! Block- and plane-aware layouts of texture subresources in buffers, and the shape rules of
//! texture creation (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §3.3, §3.4).

use crate::copy::size_by_pitch;
use crate::{Error, Format, Plane, Result, TextureDesc, TextureDimension};

/// The layout of one mip of one plane (one slice) in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubresourceLayout {
    /// Texels of this mip and plane.
    pub width: u32,
    pub height: u32,
    pub blocks_wide: u32,
    pub blocks_high: u32,
    /// Bytes per block (per texel for uncompressed formats).
    pub block_size: u32,
    /// Bytes per row of blocks, aligned to the backend's row alignment.
    pub row_pitch: u32,
    /// Bytes of one slice.
    pub size: u64,
}

/// Formats whose mip 0 layout comes from the backend's `ResourceInfo` (`row_pitch`, `size`), as
/// before step 3: single-plane, 1×1 formats.
pub(crate) fn is_legacy(format: Format) -> bool {
    format.pixel_size().is_some() && format.planes().is_empty()
}

/// The plane that `mip_row_pitch` and `mip_size` describe: the first one.
pub(crate) fn plane0(format: Format) -> Plane {
    format.planes().first().map_or(Plane::All, |p| p.plane)
}

pub(crate) fn plane_layout(desc: &TextureDesc, mip: u32, plane: Plane, align: u32) -> Result<SubresourceLayout> {
    if mip >= desc.mips.max(1) {
        return Err(Error::Value(format!("invalid mip level {mip} (the texture has {})", desc.mips.max(1))));
    }
    let (_, info) = desc.format.resolve_plane(plane)?;
    let block_size = info.format.block_size().ok_or_else(|| Error::Value(format!("invalid pixel format {:?}", info.format)))?;
    let [w, h, d] = desc.mip_extent(mip);
    let (width, height) = (w.div_ceil(info.subsampling.0), h.div_ceil(info.subsampling.1));
    let (bw, bh) = info.format.block_extent();
    let (blocks_wide, blocks_high) = (width.div_ceil(bw), height.div_ceil(bh));
    let row_pitch = (blocks_wide * block_size).next_multiple_of(align.max(1));
    let size = size_by_pitch(row_pitch as u64, blocks_wide as u64, blocks_high as u64, d as u64, block_size as u64);
    Ok(SubresourceLayout { width, height, blocks_wide, blocks_high, block_size, row_pitch, size })
}

/// `(row_pitch, size)` of mip 0 of plane 0, for backends creating a texture in a non-legacy format.
#[allow(dead_code)] // used by the backends from their format tasks on
pub(crate) fn mip0_layout(desc: &TextureDesc, align: u32) -> (u32, u64) {
    plane_layout(desc, 0, plane0(desc.format), align).map_or((0, 0), |l| (l.row_pitch, l.size))
}

/// The row pitch and size of mip 0 of a texture in a buffer, the same in both browser backends:
/// every row of the usual formats is padded to `align`, the last one too.
#[cfg(all(any(feature = "webgpu-wgsl", feature = "webgl2"), target_arch = "wasm32"))]
pub(crate) fn web_texture_size(desc: &crate::TextureDesc, align: u32) -> (u32, u64) {
    match desc.format.pixel_size() {
        Some(pixel) if is_legacy(desc.format) => {
            let row_pitch = (desc.width * pixel).next_multiple_of(align);
            let rows = match desc.dimension {
                crate::TextureDimension::D1 => 1,
                crate::TextureDimension::D2 => desc.height as u64,
                crate::TextureDimension::D3 => desc.height as u64 * desc.depth as u64,
            };
            (row_pitch, row_pitch as u64 * rows)
        }
        _ => mip0_layout(desc, align),
    }
}

/// The shape rules of spec §3.3 (the caller has already checked the format is known).
pub(crate) fn check_texture(desc: &TextureDesc) -> Result<()> {
    let f = desc.format;
    let name = f.name().unwrap_or("?");
    if f.is_compressed() {
        if desc.dimension != TextureDimension::D2 {
            return Err(Error::Value(format!("{name} textures must be 2D")));
        }
        if desc.sparse {
            return Err(Error::Unsupported(format!("sparse {name} textures")));
        }
        if f.is_bc() && (desc.width % 4 != 0 || desc.height % 4 != 0) {
            return Err(Error::Value(format!("{name} textures need a width and height multiple of 4 ({}x{} given)", desc.width, desc.height)));
        }
    }
    if f.is_planar() {
        if desc.dimension != TextureDimension::D2 || desc.width % 2 != 0 || desc.height % 2 != 0 || desc.mips != 1 || desc.slices != 1 {
            return Err(Error::Value(format!("{name} textures are 2D, with an even width and height, one mip and one slice ({}x{}, {} mips, {} slices given)", desc.width, desc.height, desc.mips, desc.slices)));
        }
        if desc.sparse {
            return Err(Error::Unsupported(format!("sparse {name} textures")));
        }
    }
    if f.has_stencil() && desc.dimension != TextureDimension::D2 {
        return Err(Error::Value(format!("{name} textures must be 2D")));
    }
    if desc.mutable_format && (f.is_depth() || f.is_planar()) {
        return Err(Error::Value(format!("mutable_format is not allowed with {name}: its plane views do not need it")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc1_layout_with_256_alignment() {
        let d = TextureDesc::d2(64, 64, Format::BC1_UNORM).with_mips(0);
        let l = plane_layout(&d, 0, Plane::All, 256).unwrap();
        assert_eq!((l.width, l.height, l.blocks_wide, l.blocks_high, l.block_size, l.row_pitch), (64, 64, 16, 16, 8, 256));
        assert_eq!(l.size, 256 * 15 + 128);
        // mip 4 is 4x4: one block; mip 5 is 2x2: still one block (a partial block)
        let l4 = plane_layout(&d, 4, Plane::All, 1).unwrap();
        assert_eq!((l4.blocks_wide, l4.blocks_high, l4.row_pitch, l4.size), (1, 1, 8, 8));
        let l5 = plane_layout(&d, 5, Plane::All, 1).unwrap();
        assert_eq!((l5.width, l5.blocks_wide, l5.size), (2, 1, 8));
        assert!(plane_layout(&d, 7, Plane::All, 1).is_err());
    }

    #[test]
    fn astc_partial_blocks() {
        let d = TextureDesc::d2(100, 30, Format::ASTC_12X12_UNORM);
        let l = plane_layout(&d, 0, Plane::All, 1).unwrap();
        assert_eq!((l.blocks_wide, l.blocks_high, l.row_pitch, l.size), (9, 3, 144, 432));
    }

    #[test]
    fn planes() {
        let nv = TextureDesc::d2(64, 32, Format::NV12);
        let y = plane_layout(&nv, 0, Plane::Y, 1).unwrap();
        assert_eq!((y.width, y.height, y.block_size, y.row_pitch, y.size), (64, 32, 1, 64, 2048));
        let uv = plane_layout(&nv, 0, Plane::Uv, 256).unwrap();
        assert_eq!((uv.width, uv.height, uv.block_size, uv.row_pitch), (32, 16, 2, 256));
        assert!(plane_layout(&nv, 0, Plane::All, 1).is_err());
        let ds = TextureDesc::d2(8, 8, Format::D32_FLOAT_S8X24_UINT);
        assert_eq!(plane_layout(&ds, 0, Plane::Depth, 1).unwrap().block_size, 4);
        assert_eq!(plane_layout(&ds, 0, Plane::Stencil, 1).unwrap().block_size, 1);
        assert_eq!(mip0_layout(&ds, 1), (32, 256));
        assert_eq!(plane0(Format::NV12), Plane::Y);
        assert!(is_legacy(Format::R9G9B9E5_SHAREDEXP) && !is_legacy(Format::D24_UNORM_S8_UINT) && !is_legacy(Format::BC1_UNORM));
    }

    #[test]
    fn creation_rules() {
        assert!(check_texture(&TextureDesc::d2(64, 64, Format::BC7_UNORM).with_mips(0).with_slices(3)).is_ok());
        assert!(matches!(check_texture(&TextureDesc::d2(6, 8, Format::BC7_UNORM)), Err(Error::Value(_))));
        assert!(check_texture(&TextureDesc::d2(6, 7, Format::ASTC_6X6_UNORM)).is_ok());
        assert!(check_texture(&TextureDesc::d3(8, 8, 8, Format::BC1_UNORM)).is_err());
        assert!(matches!(check_texture(&TextureDesc { sparse: true, ..TextureDesc::d2(8, 8, Format::BC1_UNORM) }), Err(Error::Unsupported(_))));
        assert!(check_texture(&TextureDesc::d2(8, 6, Format::NV12)).is_ok());
        assert!(check_texture(&TextureDesc::d2(7, 6, Format::NV12)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::NV12).with_mips(2)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::NV12).with_slices(2)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::D24_UNORM_S8_UINT).with_slices(4).with_mips(0)).is_ok());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::D32_FLOAT).with_mutable_format(true)).is_err());
        assert!(check_texture(&TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM).with_mutable_format(true)).is_ok());
    }
}
