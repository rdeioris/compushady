//! Backend independent validation of copies and CPU side 2D layouts.

use crate::backend::ResourceInfo;
use crate::types::CopyRegion;
use crate::{Error, Result};

/// A copy whose bounds have been validated and defaults resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedCopy {
    BufferToBuffer { size: u64, src_offset: u64, dst_offset: u64 },
    BufferToTexture { src_offset: u64, dst_slice: u32, dst_mip: u32 },
    TextureToBuffer { dst_offset: u64, src_slice: u32, src_mip: u32 },
    TextureToTexture {
        src: [u32; 3],
        dst: [u32; 3],
        extent: [u32; 3],
        src_slice: u32,
        dst_slice: u32,
        src_mip: u32,
        dst_mip: u32,
    },
}

/// Port of `compushady_check_copy_to` (legacy `common.cpp`), same rules and defaults.
/// `src_align`/`dst_align`: row alignment of each resource's backend in buffers (mip layouts).
pub fn resolve_copy(src: &ResourceInfo, src_align: u32, dst: &ResourceInfo, dst_align: u32, r: &CopyRegion) -> Result<ResolvedCopy> {
    if r.src_mip >= src.mips() || r.dst_mip >= dst.mips() {
        return Err(Error::Value(format!("invalid mip level (src_mip: {}, src mips: {}, dst_mip: {}, dst mips: {})", r.src_mip, src.mips(), r.dst_mip, dst.mips())));
    }
    let size = if r.size != 0 {
        r.size
    } else if src.is_buffer() {
        src.size
    } else {
        src.mip_size(r.src_mip, src_align)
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
            if r.src_offset + size > src.size || size < dst.mip_size(r.dst_mip, dst_align) || r.dst_slice >= dst.slices() {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (src_size: {}, src_offset: {}, dst_size: {}, dst_width: {}, dst_height: {}, dst_depth: {} dst_slices: {})",
                    src.size, r.src_offset, dst.size, dst.width(), dst.height(), dst.depth(), dst.slices()
                )));
            }
            Ok(ResolvedCopy::BufferToTexture { src_offset: r.src_offset, dst_slice: r.dst_slice, dst_mip: r.dst_mip })
        }
        (false, true) => {
            if r.dst_offset + size > dst.size || size < src.mip_size(r.src_mip, src_align) || r.src_slice >= src.slices() {
                return Err(Error::Value(format!(
                    "Resource requested size to copy ({size}) is out of bounds (dst_size: {}, dst_offset: {}, src_size: {}, src_width: {}, src_height: {}, src_depth: {} src_slices: {})",
                    dst.size, r.dst_offset, src.size, src.width(), src.height(), src.depth(), src.slices()
                )));
            }
            Ok(ResolvedCopy::TextureToBuffer { dst_offset: r.dst_offset, src_slice: r.src_slice, src_mip: r.src_mip })
        }
        (false, false) => {
            let [sw, sh, sd] = src.texture.unwrap().mip_extent(r.src_mip);
            let [dw, dh, dd] = dst.texture.unwrap().mip_extent(r.dst_mip);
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
            Ok(ResolvedCopy::TextureToTexture {
                src: [r.src_x, r.src_y, r.src_z],
                dst: [r.dst_x, r.dst_y, r.dst_z],
                extent: [width, height, depth],
                src_slice: r.src_slice,
                dst_slice: r.dst_slice,
                src_mip: r.src_mip,
                dst_mip: r.dst_mip,
            })
        }
    }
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
}
