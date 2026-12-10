//! Whole textures in files: DDS and KTX2 hold every mip, array layer and cube face of a
//! texture in the texture's own format, block-compressed formats included.

use super::{dds, ktx2};
use crate::{Error, Format, Result, TextureDimension};
use std::io::Write;
use std::path::Path;

/// What a DDS or KTX2 file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureFileDesc {
    pub dimension: TextureDimension,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    /// 1 unless the texture is 3D.
    pub depth: u32,
    /// Array layers; a cubemap has 6 per cube.
    pub layers: u32,
    pub mips: u32,
    /// The layers are cube faces, in the order +X, -X, +Y, -Y, +Z, -Z for each cube.
    pub cube: bool,
}

impl TextureFileDesc {
    /// A 2D texture with one layer and one mip.
    pub fn d2(width: u32, height: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D2, format, width, height, depth: 1, layers: 1, mips: 1, cube: false }
    }

    /// Width, height and depth of mip `mip`.
    pub fn mip_size(&self, mip: u32) -> (u32, u32, u32) {
        let at = |v: u32| v.checked_shr(mip).unwrap_or(0).max(1);
        (at(self.width), at(self.height), at(self.depth))
    }

    /// Bytes of one layer of mip `mip`: rows of blocks tightly packed, every depth slice of a 3D
    /// mip one after the other (saturating for sizes no texture has).
    pub fn subresource_size(&self, mip: u32) -> u64 {
        let (w, h, d) = self.mip_size(mip);
        let (bw, bh) = self.format.block_extent();
        (w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64).saturating_mul(d as u64).saturating_mul(self.format.block_size().unwrap_or(0) as u64)
    }

    /// Refuse what no file holds, and sizes past the address space; the offset of every
    /// (mip, layer) and the total size otherwise.
    fn layout(&self) -> Result<(Vec<usize>, usize)> {
        let f = self.format;
        let name = f.name().unwrap_or("this format");
        if f.block_size().is_none() || !f.planes().is_empty() || f.is_depth() || f.has_stencil() {
            return Err(Error::Value(format!("{name} textures cannot be stored in DDS or KTX2 files")));
        }
        let (w, h, d) = (self.width, self.height, self.depth);
        if w == 0 || h == 0 || d == 0 || self.layers == 0 || self.mips == 0 {
            return Err(Error::Value(format!("texture of {w}x{h}x{d}, {} layers and {} mips: all must be non zero", self.layers, self.mips)));
        }
        let shape_ok = match self.dimension {
            TextureDimension::D1 => h == 1 && d == 1,
            TextureDimension::D2 => d == 1,
            TextureDimension::D3 => self.layers == 1,
        };
        if !shape_ok {
            return Err(Error::Value(format!("a {:?} texture cannot be {w}x{h}x{d} with {} layers", self.dimension, self.layers)));
        }
        if self.cube && (self.dimension != TextureDimension::D2 || w != h || self.layers % 6 != 0) {
            return Err(Error::Value(format!("a cubemap is square, 2D and has 6 layers per cube, not {w}x{h} with {} layers", self.layers)));
        }
        if self.mips > 32 - w.max(h).max(d).leading_zeros() {
            return Err(Error::Value(format!("{} mips are more than a {w}x{h}x{d} texture has", self.mips)));
        }
        if self.layers > 1 << 16 {
            return Err(Error::Value(format!("{} layers are more than any device takes", self.layers)));
        }
        let mut offsets = Vec::with_capacity((self.mips * self.layers) as usize);
        let mut total: u64 = 0;
        for mip in 0..self.mips {
            let size = self.subresource_size(mip);
            for _ in 0..self.layers {
                // the offsets fit: the total is checked against isize::MAX on every step
                offsets.push(total as usize);
                total = total.checked_add(size).filter(|t| *t <= isize::MAX as u64).ok_or_else(|| Error::Value("texture too large".into()))?;
            }
        }
        Ok((offsets, total as usize))
    }
}

/// A decoded DDS or KTX2: the description and every subresource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureFile {
    desc: TextureFileDesc,
    data: Vec<u8>,
    /// Where (mip, layer) starts in `data`, at `mip * layers + layer`.
    offsets: Vec<usize>,
}

impl TextureFile {
    /// A texture of zeroes.
    pub fn new(desc: TextureFileDesc) -> Result<Self> {
        let (offsets, total) = desc.layout()?;
        Ok(Self { desc, data: vec![0; total], offsets })
    }

    /// The decoders' constructor: `data` is taken as the subresources mip by mip, layer by layer.
    pub(super) fn from_data(desc: TextureFileDesc, data: Vec<u8>) -> Result<Self> {
        let (offsets, total) = desc.layout()?;
        if data.len() != total {
            return Err(Error::Value(format!("texture data is {} bytes, {total} expected", data.len())));
        }
        Ok(Self { desc, data, offsets })
    }

    /// The total size of a texture described by `desc`, when it is one a file can hold.
    pub(super) fn size_of(desc: &TextureFileDesc) -> Result<usize> {
        Ok(desc.layout()?.1)
    }

    pub fn desc(&self) -> &TextureFileDesc {
        &self.desc
    }

    /// Width, height and depth of mip `mip`.
    pub fn mip_size(&self, mip: u32) -> (u32, u32, u32) {
        self.desc.mip_size(mip)
    }

    /// The bytes of mip `mip`: all its layers, one after the other.
    pub fn mip(&self, mip: u32) -> &[u8] {
        let start = self.range(mip, 0).start;
        &self.data[start..start + self.desc.subresource_size(mip) as usize * self.desc.layers as usize]
    }

    fn range(&self, mip: u32, layer: u32) -> std::ops::Range<usize> {
        assert!(mip < self.desc.mips && layer < self.desc.layers, "mip {mip}, layer {layer} of {} mips and {} layers", self.desc.mips, self.desc.layers);
        let start = self.offsets[(mip * self.desc.layers + layer) as usize];
        start..start + self.desc.subresource_size(mip) as usize
    }

    /// One layer of one mip: rows (block rows for compressed formats) tightly packed, every
    /// depth slice of a 3D mip one after the other. Panics when out of range.
    pub fn subresource(&self, mip: u32, layer: u32) -> &[u8] {
        &self.data[self.range(mip, layer)]
    }

    pub fn subresource_mut(&mut self, mip: u32, layer: u32) -> &mut [u8] {
        let range = self.range(mip, layer);
        &mut self.data[range]
    }
}

/// A texture container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureEncoding {
    /// DirectDraw Surface with the DX10 header. Not for ETC2, EAC and ASTC formats.
    Dds,
    /// Khronos KTX 2, without supercompression.
    Ktx2,
}

impl TextureEncoding {
    /// From the extension: .dds or .ktx2, case ignored; `None` for anything else.
    pub fn from_path(path: &Path) -> Option<TextureEncoding> {
        match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
            Some("dds") => Some(TextureEncoding::Dds),
            Some("ktx2") => Some(TextureEncoding::Ktx2),
            _ => None,
        }
    }

    /// From a file's first bytes.
    pub(crate) fn from_content(data: &[u8]) -> Option<TextureEncoding> {
        if data.starts_with(&dds::MAGIC) {
            Some(TextureEncoding::Dds)
        } else if data.starts_with(&ktx2::MAGIC) {
            Some(TextureEncoding::Ktx2)
        } else {
            None
        }
    }
}

/// Decode a DDS or KTX2 file (recognised by its first bytes).
pub fn decode_texture_file(data: &[u8]) -> Result<TextureFile> {
    match TextureEncoding::from_content(data) {
        Some(TextureEncoding::Dds) => dds::decode(data),
        Some(TextureEncoding::Ktx2) => ktx2::decode(data),
        None => Err(Error::Value("unknown texture file format (not DDS or KTX2)".into())),
    }
}

/// Read a DDS or KTX2 file (by its content).
pub fn load_texture_file(path: impl AsRef<Path>) -> Result<TextureFile> {
    let path = path.as_ref();
    decode_texture_file(&std::fs::read(path).map_err(|e| crate::utils::io(path, e))?)
}

/// Encode `file` into `out`.
pub fn encode_texture_file(mut out: impl Write, file: &TextureFile, enc: TextureEncoding) -> Result<()> {
    let bytes = match enc {
        TextureEncoding::Dds => dds::encode(file)?,
        TextureEncoding::Ktx2 => ktx2::encode(file)?,
    };
    out.write_all(&bytes).map_err(|e| Error::Io(e.to_string()))
}

/// Save `file` to `path`; `enc` `None` picks the encoding from the extension (.dds, .ktx2).
/// Encodes in memory first, so a refused format leaves no file behind.
pub fn save_texture_file(path: impl AsRef<Path>, file: &TextureFile, enc: Option<TextureEncoding>) -> Result<()> {
    let path = path.as_ref();
    let enc = enc.or_else(|| TextureEncoding::from_path(path)).ok_or_else(|| Error::Value(format!("{}: unknown texture file extension (use .dds or .ktx2, or pass a TextureEncoding)", path.display())))?;
    let mut bytes = Vec::new();
    encode_texture_file(&mut bytes, file, enc)?;
    std::fs::write(path, bytes).map_err(|e| crate::utils::io(path, e))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A texture whose every byte depends on its place.
    pub fn filled(desc: TextureFileDesc) -> TextureFile {
        let mut file = TextureFile::new(desc).unwrap();
        for mip in 0..desc.mips {
            for layer in 0..desc.layers {
                for (i, b) in file.subresource_mut(mip, layer).iter_mut().enumerate() {
                    *b = (i * 7 + mip as usize * 31 + layer as usize * 101 + 1) as u8;
                }
            }
        }
        file
    }

    /// Shapes both containers hold: mips, arrays, cubes, volumes, 1D, compressed.
    pub fn shapes() -> Vec<TextureFileDesc> {
        let d2 = TextureFileDesc::d2;
        vec![
            d2(1, 1, Format::R8_UNORM),
            d2(5, 3, Format::R8G8B8A8_UNORM),
            TextureFileDesc { mips: 4, ..d2(9, 6, Format::R8G8B8A8_UNORM_SRGB) },
            TextureFileDesc { mips: 3, layers: 3, ..d2(8, 4, Format::R16G16_FLOAT) },
            TextureFileDesc { mips: 2, layers: 6, cube: true, ..d2(4, 4, Format::R32G32B32A32_FLOAT) },
            TextureFileDesc { layers: 12, cube: true, ..d2(2, 2, Format::B8G8R8A8_UNORM) },
            TextureFileDesc { dimension: TextureDimension::D3, depth: 5, mips: 3, ..d2(6, 4, Format::R8_UINT) },
            TextureFileDesc { dimension: TextureDimension::D1, mips: 2, layers: 2, ..d2(7, 1, Format::R32_UINT) },
            TextureFileDesc { mips: 4, ..d2(10, 6, Format::BC1_UNORM) },
            TextureFileDesc { mips: 2, layers: 2, ..d2(8, 8, Format::BC7_UNORM_SRGB) },
            d2(4, 4, Format::BC6H_UF16),
            d2(3, 3, Format::R10G10B10A2_UNORM),
            d2(3, 3, Format::R32G32B32_FLOAT),
        ]
    }

    #[test]
    fn sizes_and_subresources() {
        let desc = TextureFileDesc { mips: 4, layers: 2, ..TextureFileDesc::d2(10, 6, Format::BC1_UNORM) };
        // 3x2, 2x1, 1x1, 1x1 blocks of 8 bytes
        assert_eq!((0..4).map(|m| desc.subresource_size(m)).collect::<Vec<_>>(), [48, 16, 8, 8]);
        assert_eq!(desc.mip_size(3), (1, 1, 1));
        let file = filled(desc);
        assert_eq!(file.subresource(0, 1).len(), 48);
        assert_ne!(file.subresource(1, 0), file.subresource(1, 1));
        let volume = TextureFileDesc { dimension: TextureDimension::D3, depth: 4, mips: 2, ..TextureFileDesc::d2(4, 4, Format::R8_UNORM) };
        assert_eq!((volume.subresource_size(0), volume.subresource_size(1)), (64, 8));
    }

    #[test]
    fn refused_descriptions() {
        let d2 = TextureFileDesc::d2;
        for desc in [
            d2(4, 4, Format::NV12),
            d2(4, 4, Format::D32_FLOAT),
            d2(0, 4, Format::R8_UNORM),
            TextureFileDesc { mips: 4, ..d2(4, 4, Format::R8_UNORM) },
            TextureFileDesc { depth: 2, ..d2(4, 4, Format::R8_UNORM) },
            TextureFileDesc { cube: true, layers: 5, ..d2(4, 4, Format::R8_UNORM) },
            TextureFileDesc { cube: true, layers: 6, ..d2(4, 2, Format::R8_UNORM) },
            TextureFileDesc { dimension: TextureDimension::D3, layers: 2, ..d2(4, 4, Format::R8_UNORM) },
            TextureFileDesc { layers: u32::MAX, ..d2(1 << 16, 1 << 16, Format::R32G32B32A32_FLOAT) },
        ] {
            assert!(matches!(TextureFile::new(desc), Err(Error::Value(_))), "{desc:?}");
        }
    }
}
