//! Backend independent validation of copies and CPU side 2D layouts.

use crate::backend::ResourceInfo;
use crate::types::CopyRegion;
use crate::{Error, Format, Plane, Result, TextureDesc};

/// A copy whose bounds have been validated and defaults resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedCopy {
    BufferToBuffer { size: u64, src_offset: u64, dst_offset: u64 },
    BufferToTexture { src_offset: u64, dst_slice: u32, dst_mip: u32, dst_plane: Plane },
    TextureToBuffer { dst_offset: u64, src_slice: u32, src_mip: u32, src_plane: Plane },
    TextureToTexture {
        src: [u32; 3],
        dst: [u32; 3],
        extent: [u32; 3],
        src_slice: u32,
        dst_slice: u32,
        src_mip: u32,
        dst_mip: u32,
        src_plane: Plane,
        dst_plane: Plane,
    },
}

/// Port of `compushady_check_copy_to` (legacy `common.cpp`), same rules and defaults, plus the
/// block and plane rules of spec §3.4. `src_align`/`dst_align`: row alignment of each
/// resource's backend in buffers (mip layouts).
pub fn resolve_copy(src: &ResourceInfo, src_align: u32, dst: &ResourceInfo, dst_align: u32, r: &CopyRegion) -> Result<ResolvedCopy> {
    if r.src_mip >= src.mips() || r.dst_mip >= dst.mips() {
        return Err(Error::Value(format!("invalid mip level (src_mip: {}, src mips: {}, dst_mip: {}, dst mips: {})", r.src_mip, src.mips(), r.dst_mip, dst.mips())));
    }
    let src_plane = resolve_plane(src, r.src_plane)?;
    let dst_plane = resolve_plane(dst, r.dst_plane)?;
    let size = if r.size != 0 {
        r.size
    } else if src.is_buffer() {
        src.size
    } else {
        plane_size(src, src_align, r.src_mip, src_plane)?
    };
    match (src.is_buffer(), dst.is_buffer()) {
        (true, true) => {
            if r.src_offset + size > src.size || r.dst_offset + size > dst.size {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (src_size: {}, src_offset: {}, dst_size: {}, dst_offset: {})",
                    src.size, r.src_offset, dst.size, r.dst_offset
                )));
            }
            Ok(ResolvedCopy::BufferToBuffer { size, src_offset: r.src_offset, dst_offset: r.dst_offset })
        }
        (true, false) => {
            check_block_offset(dst, dst_plane, r.src_offset)?;
            if r.src_offset + size > src.size || size < plane_size(dst, dst_align, r.dst_mip, dst_plane)? || r.dst_slice >= dst.slices() {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (src_size: {}, src_offset: {}, dst_size: {}, dst_width: {}, dst_height: {}, dst_depth: {} dst_slices: {})",
                    src.size, r.src_offset, dst.size, dst.width(), dst.height(), dst.depth(), dst.slices()
                )));
            }
            Ok(ResolvedCopy::BufferToTexture { src_offset: r.src_offset, dst_slice: r.dst_slice, dst_mip: r.dst_mip, dst_plane })
        }
        (false, true) => {
            check_block_offset(src, src_plane, r.dst_offset)?;
            if r.dst_offset + size > dst.size || size < plane_size(src, src_align, r.src_mip, src_plane)? || r.src_slice >= src.slices() {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (dst_size: {}, dst_offset: {}, src_size: {}, src_width: {}, src_height: {}, src_depth: {} src_slices: {})",
                    dst.size, r.dst_offset, src.size, src.width(), src.height(), src.depth(), src.slices()
                )));
            }
            Ok(ResolvedCopy::TextureToBuffer { dst_offset: r.dst_offset, src_slice: r.src_slice, src_mip: r.src_mip, src_plane })
        }
        (false, false) => {
            let (st, dt) = (src.texture.unwrap(), dst.texture.unwrap());
            let sf = plane_format(src, src_plane);
            let df = plane_format(dst, dst_plane);
            if sf.block_extent() != df.block_extent() || sf.block_size() != df.block_size() {
                return Err(Error::Value(format!("{sf:?} and {df:?} have different blocks: they cannot be copied into each other")));
            }
            let ds = |f: Format| f.is_depth() || f.has_stencil();
            if (ds(st.format) || ds(dt.format)) && st.format != dt.format {
                return Err(Error::Value(format!("{:?} and {:?}: depth and stencil formats copy only into the same format", st.format, dt.format)));
            }
            let [sw, sh, sd] = plane_extent(&st, r.src_mip, src_plane);
            let [dw, dh, dd] = plane_extent(&dt, r.dst_mip, dst_plane);
            let width = if r.width == 0 { sw } else { r.width };
            let height = if r.height == 0 { sh } else { r.height };
            let depth = if r.depth == 0 { sd } else { r.depth };
            if r.src_x + width > sw
                || r.src_y + height > sh
                || r.src_z + depth > sd
                || r.dst_x + width > dw
                || r.dst_y + height > dh
                || r.dst_z + depth > dd
                || r.src_slice >= src.slices()
                || r.dst_slice >= dst.slices()
            {
                return Err(Error::Value(format!(
                    "Resource requested size to copy (width: {width}, height: {height}, depth: {depth}) is out of bounds (src_width: {}, src_height: {}, src_depth: {} src_slices: {}, dst_width: {}, dst_height: {}, dst_depth: {}, dst_slices: {})",
                    src.width(), src.height(), src.depth(), src.slices(), dst.width(), dst.height(), dst.depth(), dst.slices()
                )));
            }
            // D3D12 and Vulkan copy depth and stencil only by whole subresources.
            if ds(st.format) && (r.src_x | r.src_y | r.src_z | r.dst_x | r.dst_y | r.dst_z != 0 || [width, height, depth] != [sw, sh, sd] || [width, height, depth] != [dw, dh, dd]) {
                return Err(Error::Value(format!(
                    "{:?} texture copies cover the whole mip on both sides: origins 0 and the full extent ({sw}x{sh}x{sd} to {dw}x{dh}x{dd}, {width}x{height}x{depth} given)",
                    st.format
                )));
            }
            let (bw, bh) = sf.block_extent();
            let edge_x = r.src_x + width == sw && r.dst_x + width == dw;
            let edge_y = r.src_y + height == sh && r.dst_y + height == dh;
            if r.src_x % bw != 0 || r.dst_x % bw != 0 || r.src_y % bh != 0 || r.dst_y % bh != 0 || (width % bw != 0 && !edge_x) || (height % bh != 0 && !edge_y) {
                return Err(Error::Value(format!(
                    "{sf:?} copies go by {bw}x{bh} blocks: origins and sizes must be multiples of the block, except a size reaching the right or bottom edge of both mips"
                )));
            }
            Ok(ResolvedCopy::TextureToTexture {
                src: [r.src_x, r.src_y, r.src_z],
                dst: [r.dst_x, r.dst_y, r.dst_z],
                extent: [width, height, depth],
                src_slice: r.src_slice,
                dst_slice: r.dst_slice,
                src_mip: r.src_mip,
                dst_mip: r.dst_mip,
                src_plane,
                dst_plane,
            })
        }
    }
}

/// The plane a copy names on `info`: `Plane::All` for buffers and single-plane textures.
fn resolve_plane(info: &ResourceInfo, plane: Plane) -> Result<Plane> {
    match info.texture {
        None if plane == Plane::All => Ok(Plane::All),
        None => Err(Error::Value(format!("a buffer has no {plane:?} plane"))),
        Some(t) => Ok(t.format.resolve_plane(plane)?.1.plane),
    }
}

fn plane_format(info: &ResourceInfo, plane: Plane) -> Format {
    let f = info.texture.unwrap().format;
    f.resolve_plane(plane).map_or(f, |(_, p)| p.format)
}

fn plane_extent(t: &TextureDesc, mip: u32, plane: Plane) -> [u32; 3] {
    let [w, h, d] = t.mip_extent(mip);
    let (sx, sy) = t.format.resolve_plane(plane).map_or((1, 1), |(_, p)| p.subsampling);
    [w.div_ceil(sx), h.div_ceil(sy), d]
}

/// Bytes of one slice of `mip` and `plane` in a buffer: the backend's size for mip 0 of legacy formats.
fn plane_size(info: &ResourceInfo, align: u32, mip: u32, plane: Plane) -> Result<u64> {
    let t = info.texture.unwrap();
    if mip == 0 && crate::layout::is_legacy(t.format) {
        return Ok(info.size);
    }
    Ok(crate::layout::plane_layout(&t, mip, plane, align)?.size)
}

/// Buffer offsets go by whole texels (blocks of compressed formats) of the plane. Depth and stencil formats (every plane,
/// and D32_FLOAT, whose depth resolves to `Plane::All`): by 4 bytes, as Vulkan and WebGPU require
/// (D3D12 is stricter still, Metal is satisfied).
fn check_block_offset(texture: &ResourceInfo, plane: Plane, offset: u64) -> Result<()> {
    let tf = texture.texture.unwrap().format;
    if (tf.is_depth() || tf.has_stencil()) && offset % 4 != 0 {
        return Err(Error::Value(format!("the buffer offset of a {tf:?} copy must be a multiple of 4 bytes ({offset} given)")));
    }
    let f = plane_format(texture, plane);
    let block = f.block_size().unwrap_or(1) as u64;
    if offset % block != 0 {
        return Err(Error::Value(format!("the buffer offset of a {f:?} copy must be a multiple of {block} bytes ({offset} given)")));
    }
    Ok(())
}

/// Port of `compushady_get_size_by_pitch`.
pub fn size_by_pitch(pitch: u64, width: u64, height: u64, depth: u64, bytes_per_pixel: u64) -> u64 {
    let rows = height * depth;
    if rows > 1 { pitch * (rows - 1) + bytes_per_pixel * width } else { pitch }
}

/// Lay `data` (tightly packed rows) out with `pitch` bytes per row. Mirrors legacy `upload2d`,
/// including its tolerance for short input.
pub fn layout_2d(data: &[u8], pitch: u32, width: u32, height: u32, bytes_per_pixel: u32, resource_size: u64) -> Vec<(u64, std::ops::Range<usize>)> {
    let mut chunks = Vec::new();
    let mut offset = 0usize;
    let mut remains = data.len() as u64;
    let mut resource_remains = resource_size;
    let row = width as u64 * bytes_per_pixel as u64;
    for y in 0..height as u64 {
        let amount = row.min(remains.min(resource_remains));
        chunks.push((pitch as u64 * y, offset..offset + amount as usize));
        remains -= amount;
        if remains == 0 {
            break;
        }
        resource_remains -= amount;
        offset += amount as usize;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BufferDesc, HeapType};

    fn buffer(size: u64) -> ResourceInfo {
        ResourceInfo {
            texture: None,
            buffer: Some(BufferDesc { size, ..Default::default() }),
            size,
            heap_size: size,
            row_pitch: 0,
            heap_type: HeapType::Default,
        }
    }

    #[test]
    fn buffer_copy_defaults_to_source_size() {
        let c = resolve_copy(&buffer(8), 1, &buffer(8), 1, &CopyRegion::default()).unwrap();
        assert_eq!(c, ResolvedCopy::BufferToBuffer { size: 8, src_offset: 0, dst_offset: 0 });
    }

    #[test]
    fn buffer_copy_out_of_bounds() {
        let r = CopyRegion { size: 16, ..Default::default() };
        assert!(resolve_copy(&buffer(8), 1, &buffer(32), 1, &r).is_err());
    }

    #[test]
    fn layout_2d_pads_rows() {
        let chunks = layout_2d(&[1u8; 8], 16, 2, 2, 2, 64);
        assert_eq!(chunks, vec![(0, 0..4), (16, 4..8)]);
    }

    use crate::{Format, Plane, TextureDesc};

    fn texture(desc: TextureDesc, align: u32) -> ResourceInfo {
        let (row_pitch, size) = if crate::layout::is_legacy(desc.format) {
            let pitch = (desc.width * desc.format.pixel_size().unwrap()).next_multiple_of(align);
            (pitch, size_by_pitch(pitch as u64, desc.width as u64, desc.height as u64, 1, desc.format.pixel_size().unwrap() as u64))
        } else {
            crate::layout::mip0_layout(&desc, align)
        };
        ResourceInfo { texture: Some(desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default }
    }

    #[test]
    fn compressed_buffer_copies_use_blocks() {
        let t = texture(TextureDesc::d2(16, 8, Format::BC1_UNORM).with_mips(0), 256);
        // mip 0: 4x2 blocks, pitch 256: 256 + 32 bytes
        assert!(resolve_copy(&buffer(288), 1, &t, 256, &CopyRegion::default()).is_ok());
        assert!(resolve_copy(&buffer(287), 1, &t, 256, &CopyRegion::default()).is_err());
        // a 2x2 tail mip (mip 3) is one block of 8 bytes
        assert!(resolve_copy(&buffer(8), 1, &t, 1, &CopyRegion { dst_mip: 3, ..Default::default() }).is_ok());
        // buffer offsets are multiples of the block size
        assert!(resolve_copy(&buffer(512), 1, &t, 256, &CopyRegion { size: 288, src_offset: 4, ..Default::default() }).is_err());
        assert!(resolve_copy(&buffer(512), 1, &t, 256, &CopyRegion { size: 288, src_offset: 8, ..Default::default() }).is_ok());
    }

    #[test]
    fn compressed_texture_copies_are_block_aligned() {
        let a = texture(TextureDesc::d2(16, 16, Format::BC7_UNORM).with_mips(0), 1);
        let b = texture(TextureDesc::d2(16, 16, Format::BC7_UNORM_SRGB).with_mips(0), 1);
        let ok = |r: CopyRegion| resolve_copy(&a, 1, &b, 1, &r).is_ok();
        assert!(ok(CopyRegion { src_x: 4, dst_y: 8, width: 8, height: 4, ..Default::default() }));
        assert!(!ok(CopyRegion { src_x: 2, width: 4, height: 4, ..Default::default() }));
        assert!(!ok(CopyRegion { width: 6, height: 4, ..Default::default() }));
        // a 2x2 mip copies whole: the region reaches the edge of both mips
        assert!(ok(CopyRegion { src_mip: 3, dst_mip: 3, ..Default::default() }));
        // different block sizes cannot be copied
        let c = texture(TextureDesc::d2(16, 16, Format::BC1_UNORM), 1);
        assert!(resolve_copy(&a, 1, &c, 1, &CopyRegion::default()).is_err());
    }

    #[test]
    fn plane_copies() {
        let nv = texture(TextureDesc::d2(8, 4, Format::NV12), 1);
        // the whole of a planar texture cannot be copied
        assert!(resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion::default()).is_err());
        let c = resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion { src_plane: Plane::Uv, ..Default::default() }).unwrap();
        assert_eq!(c, ResolvedCopy::TextureToBuffer { dst_offset: 0, src_slice: 0, src_mip: 0, src_plane: Plane::Uv });
        // UV is 4x2 texels of 2 bytes: 16 bytes
        assert!(resolve_copy(&nv, 1, &buffer(15), 1, &CopyRegion { src_plane: Plane::Uv, ..Default::default() }).is_err());
        let ds = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT_S8X24_UINT), 1);
        assert!(resolve_copy(&buffer(16), 1, &ds, 1, &CopyRegion { dst_plane: Plane::Stencil, ..Default::default() }).is_ok());
        assert!(resolve_copy(&buffer(16), 1, &ds, 1, &CopyRegion::default()).is_err());
        // a plane on a buffer side, or on a single-plane texture other than Depth on D32_FLOAT
        assert!(resolve_copy(&buffer(16), 1, &ds, 1, &CopyRegion { src_plane: Plane::Y, dst_plane: Plane::Stencil, ..Default::default() }).is_err());
        let d32 = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT), 1);
        let c = resolve_copy(&d32, 1, &buffer(64), 1, &CopyRegion { src_plane: Plane::Depth, ..Default::default() }).unwrap();
        assert_eq!(c, ResolvedCopy::TextureToBuffer { dst_offset: 0, src_slice: 0, src_mip: 0, src_plane: Plane::All });
    }

    #[test]
    fn depth_stencil_copy_rules() {
        let d32 = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT), 256);
        let ds = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT_S8X24_UINT), 256);
        let r32 = texture(TextureDesc::d2(4, 4, Format::R32_FLOAT), 256);
        // buffer offsets of depth and stencil copies are multiples of 4, on every plane
        assert!(matches!(resolve_copy(&d32, 256, &buffer(2048), 1, &CopyRegion { dst_offset: 2, ..Default::default() }), Err(Error::Value(_))));
        assert!(resolve_copy(&d32, 256, &buffer(2048), 1, &CopyRegion { dst_offset: 4, ..Default::default() }).is_ok());
        assert!(matches!(resolve_copy(&buffer(2048), 1, &ds, 256, &CopyRegion { size: 1024, src_offset: 1, dst_plane: Plane::Stencil, ..Default::default() }), Err(Error::Value(_))));
        assert!(resolve_copy(&buffer(2048), 1, &ds, 256, &CopyRegion { size: 1024, src_offset: 4, dst_plane: Plane::Stencil, ..Default::default() }).is_ok());
        // colour formats go by their own texel size
        assert!(matches!(resolve_copy(&r32, 256, &buffer(2048), 1, &CopyRegion { dst_offset: 2, ..Default::default() }), Err(Error::Value(_))));
        assert!(resolve_copy(&r32, 256, &buffer(2048), 1, &CopyRegion { dst_offset: 4, ..Default::default() }).is_ok());
        // depth and stencil formats copy between textures of the same format only
        assert!(matches!(resolve_copy(&r32, 1, &d32, 1, &CopyRegion::default()), Err(Error::Value(_))));
        assert!(matches!(resolve_copy(&d32, 1, &r32, 1, &CopyRegion::default()), Err(Error::Value(_))));
        assert!(resolve_copy(&d32, 1, &d32, 1, &CopyRegion::default()).is_ok());
    }

    #[test]
    fn depth_stencil_texture_copies_are_whole() {
        let a = texture(TextureDesc::d2(8, 8, Format::D32_FLOAT_S8X24_UINT).with_mips(2), 1);
        let b = texture(TextureDesc::d2(8, 8, Format::D32_FLOAT_S8X24_UINT).with_mips(2), 1);
        let small = texture(TextureDesc::d2(4, 4, Format::D32_FLOAT_S8X24_UINT), 1);
        let d32 = texture(TextureDesc::d2(8, 8, Format::D32_FLOAT), 1);
        let value = |r: Result<ResolvedCopy>| matches!(r, Err(Error::Value(_)));
        let depth = CopyRegion { src_plane: Plane::Depth, dst_plane: Plane::Depth, ..Default::default() };
        assert!(resolve_copy(&a, 1, &b, 1, &depth).is_ok());
        assert!(resolve_copy(&a, 1, &b, 1, &CopyRegion { src_mip: 1, dst_mip: 1, ..depth }).is_ok());
        assert!(resolve_copy(&a, 1, &small, 1, &CopyRegion { src_mip: 1, ..depth }).is_ok(), "mip 1 of 8x8 is the whole 4x4");
        // partial extents, non-zero origins, or mips of different sizes are refused
        assert!(value(resolve_copy(&a, 1, &b, 1, &CopyRegion { width: 4, height: 4, ..depth })));
        assert!(value(resolve_copy(&a, 1, &b, 1, &CopyRegion { src_x: 4, dst_x: 4, width: 4, ..depth })));
        assert!(value(resolve_copy(&a, 1, &b, 1, &CopyRegion { dst_y: 4, height: 4, src_mip: 1, ..depth })));
        assert!(value(resolve_copy(&small, 1, &b, 1, &depth)), "4x4 into the 8x8 mip 0");
        assert!(value(resolve_copy(&a, 1, &b, 1, &CopyRegion { src_plane: Plane::Stencil, dst_plane: Plane::Stencil, width: 2, height: 2, ..Default::default() })));
        assert!(value(resolve_copy(&d32, 1, &d32, 1, &CopyRegion { src_x: 1, width: 7, ..Default::default() })));
        assert!(resolve_copy(&d32, 1, &d32, 1, &CopyRegion::default()).is_ok());
    }

    #[test]
    fn buffer_offsets_go_by_texels() {
        let f = texture(TextureDesc::d2(4, 4, Format::R32G32B32A32_FLOAT), 256);
        let value = |r: Result<ResolvedCopy>| matches!(r, Err(Error::Value(_)));
        assert!(value(resolve_copy(&buffer(4096), 1, &f, 256, &CopyRegion { size: 1024, src_offset: 4, ..Default::default() })));
        assert!(value(resolve_copy(&f, 256, &buffer(4096), 1, &CopyRegion { dst_offset: 8, ..Default::default() })));
        assert!(resolve_copy(&buffer(4096), 1, &f, 256, &CopyRegion { size: 1024, src_offset: 16, ..Default::default() }).is_ok());
        assert!(resolve_copy(&f, 256, &buffer(4096), 1, &CopyRegion { dst_offset: 16, ..Default::default() }).is_ok());
        // the plane decides: NV12's chroma texels are 2 bytes, its luma 1
        let nv = texture(TextureDesc::d2(8, 4, Format::NV12), 1);
        assert!(value(resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion { dst_offset: 1, src_plane: Plane::Uv, ..Default::default() })));
        assert!(resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion { dst_offset: 2, src_plane: Plane::Uv, ..Default::default() }).is_ok());
        assert!(resolve_copy(&nv, 1, &buffer(64), 1, &CopyRegion { dst_offset: 1, src_plane: Plane::Y, ..Default::default() }).is_ok());
    }

    #[test]
    fn legacy_copies_are_unchanged() {
        let t = texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM), 256);
        let c = resolve_copy(&buffer(t.size), 1, &t, 256, &CopyRegion::default()).unwrap();
        assert_eq!(c, ResolvedCopy::BufferToTexture { src_offset: 0, dst_slice: 0, dst_mip: 0, dst_plane: Plane::All });
    }
}
