//! Image and binary files from buffers and textures: PNG, JPEG, TIFF (any channel count), and
//! the float formats OpenEXR and Radiance HDR.

mod dds;
mod exr;
mod gpu;
mod hdr;
mod jpeg;
mod ktx2;
mod png;
mod texture_file;
mod tiff;

use crate::{Error, Result};
use std::borrow::Cow;
use std::io::Write;
use std::path::Path;

pub use texture_file::{decode_texture_file, encode_texture_file, load_texture_file, save_texture_file, TextureEncoding, TextureFile, TextureFileDesc};
pub use gpu::{image_layout, load_texture, load_texture_from, save_binary, save_buffer_image, save_texture, save_texture_as, texture_format};

/// The type of one channel of one pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Sample {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    F16 = 3,
    F32 = 4,
}

impl Sample {
    /// Bytes of one sample.
    pub const fn size(self) -> u32 {
        match self {
            Sample::U8 => 1,
            Sample::U16 | Sample::F16 => 2,
            Sample::U32 | Sample::F32 => 4,
        }
    }
    /// True for the floating point samples (F16, F32).
    pub const fn is_float(self) -> bool {
        matches!(self, Sample::F16 | Sample::F32)
    }
    /// The sample type of a C ABI code (`Sample as u32`), `None` if unknown.
    pub fn from_u32(v: u32) -> Option<Sample> {
        [Sample::U8, Sample::U16, Sample::U32, Sample::F16, Sample::F32].get(v as usize).copied()
    }
}

/// Pixels in memory: rows of `width` pixels of `channels` samples, little-endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub sample: Sample,
    /// Bytes from one row to the next; `None` = tightly packed.
    pub row_pitch: Option<u32>,
}

impl ImageDesc {
    /// A tightly packed image.
    pub fn new(width: u32, height: u32, channels: u32, sample: Sample) -> Self {
        Self { width, height, channels, sample, row_pitch: None }
    }
    /// Bytes of one pixel.
    pub fn pixel_size(&self) -> u32 {
        self.channels * self.sample.size()
    }
    /// Bytes of one row, tightly packed.
    pub fn packed_pitch(&self) -> u32 {
        self.width * self.pixel_size()
    }
    /// Bytes from one row to the next (`row_pitch`, or the packed size).
    pub fn pitch(&self) -> u32 {
        self.row_pitch.unwrap_or_else(|| self.packed_pitch())
    }
    /// Bytes `data` must hold: every row but the last at `pitch`, the last one packed.
    pub(crate) fn validate(&self, data_len: usize) -> Result<()> {
        if self.width == 0 || self.height == 0 || self.channels == 0 {
            return Err(Error::Value(format!("image size {}x{} with {} channels: all must be non zero", self.width, self.height, self.channels)));
        }
        let packed = self.width as u64 * self.channels as u64 * self.sample.size() as u64;
        if packed > u32::MAX as u64 {
            return Err(Error::Value("image rows larger than 4 GB".into()));
        }
        let pitch = self.row_pitch.map_or(packed, |p| p as u64);
        if pitch < packed {
            return Err(Error::Value(format!("row pitch {pitch} is smaller than a row ({packed} bytes)")));
        }
        let needed = pitch * (self.height as u64 - 1) + packed;
        if (data_len as u64) < needed {
            return Err(Error::Value(format!("image data is {data_len} bytes, {needed} needed")));
        }
        Ok(())
    }
    /// `data` without row padding (call `validate` first).
    pub(crate) fn packed<'a>(&self, data: &'a [u8]) -> Cow<'a, [u8]> {
        let (packed, pitch) = (self.packed_pitch() as usize, self.pitch() as usize);
        if pitch == packed {
            return Cow::Borrowed(&data[..packed * self.height as usize]);
        }
        let mut out = Vec::with_capacity(packed * self.height as usize);
        for y in 0..self.height as usize {
            out.extend_from_slice(&data[y * pitch..y * pitch + packed]);
        }
        Cow::Owned(out)
    }
}

/// TIFF strip compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiffCompression {
    None,
    #[default]
    Deflate,
    Lzw,
}

/// OpenEXR scanline compression: `Zips` deflates each scanline, `Zip` 16 at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExrCompression {
    None,
    Rle,
    Zips,
    #[default]
    Zip,
}

/// A file encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Png,
    /// `quality` 1..=100.
    Jpeg { quality: u8 },
    Tiff { compression: TiffCompression },
    /// OpenEXR: 1 to 4 channels of F16, F32 or U32.
    Exr { compression: ExrCompression },
    /// Radiance HDR (RGBE): 3 channels of F32 or F16, stored with 8-bit mantissas and a shared
    /// exponent. Negative values are stored as 0.
    Hdr,
}

/// A half float's value.
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let (exponent, mantissa) = ((h >> 10) & 0x1F, (h & 0x3FF) as f32);
    let value = match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e as i32 - 15),
    };
    if h & 0x8000 != 0 { -value } else { value }
}

/// The half float nearest to `v` (ties to even; infinity past the range).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 255 {
        return sign | 0x7C00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let e = exponent - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e < -10 {
        return sign;
    }
    // normal halves keep 10 of the 23 mantissa bits; subnormal ones lose 1 - e more
    let (shift, base) = if e <= 0 { (14 - e, 0) } else { (13, (e as u32) << 10) };
    let m = mantissa | 0x80_0000;
    let (kept, rest, half) = (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1));
    let up = (rest > half || (rest == half && kept & 1 == 1)) as u32;
    // a carry out of the mantissa moves into the exponent, as it should
    sign | (base + (kept & if e <= 0 { 0x7FF } else { 0x3FF }) + up) as u16
}

impl Encoding {
    /// From the extension: .png, .jpg/.jpeg (quality 90), .tif/.tiff (Deflate), .exr (ZIP),
    /// .hdr; case ignored.
    pub fn from_path(path: &Path) -> Result<Encoding> {
        let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("png") => Ok(Encoding::Png),
            Some("jpg") | Some("jpeg") => Ok(Encoding::Jpeg { quality: 90 }),
            Some("tif") | Some("tiff") => Ok(Encoding::Tiff { compression: TiffCompression::Deflate }),
            Some("exr") => Ok(Encoding::Exr { compression: ExrCompression::Zip }),
            Some("hdr") => Ok(Encoding::Hdr),
            Some("dds") | Some("ktx2") => Err(Error::Value(format!("{}: DDS and KTX2 hold whole textures: use save_texture or save_texture_file", path.display()))),
            _ => Err(Error::Value(format!("{}: unknown image extension (use .png, .jpg, .jpeg, .tif, .tiff, .exr or .hdr, or pass an Encoding)", path.display()))),
        }
    }
}

/// Encode `data` (described by `desc`) into `out`.
pub fn encode_image(mut out: impl Write, data: &[u8], desc: &ImageDesc, enc: Encoding) -> Result<()> {
    encode_with(&mut out, data, desc, enc, false)
}

fn encode_with(out: &mut dyn Write, data: &[u8], desc: &ImageDesc, enc: Encoding, srgb: bool) -> Result<()> {
    desc.validate(data.len())?;
    let packed = desc.packed(data);
    match enc {
        Encoding::Png => png::encode(out, &packed, desc, srgb),
        Encoding::Jpeg { quality } => jpeg::encode(out, &packed, desc, quality),
        Encoding::Tiff { compression } => tiff::encode(out, &packed, desc, compression),
        Encoding::Exr { compression } => exr::encode(out, &packed, desc, compression),
        Encoding::Hdr => hdr::encode(out, &packed, desc),
    }
}

/// Save `data` to `path`; `enc` `None` picks the encoding from the extension.
pub fn save_image(path: impl AsRef<Path>, data: &[u8], desc: &ImageDesc, enc: Option<Encoding>) -> Result<()> {
    save_with(path.as_ref(), data, desc, enc, false)
}

/// Encodes in memory first, so a refused combination leaves no file behind. `srgb` marks PNGs.
pub(crate) fn save_with(path: &Path, data: &[u8], desc: &ImageDesc, enc: Option<Encoding>, srgb: bool) -> Result<()> {
    let enc = match enc {
        Some(e) => e,
        None => Encoding::from_path(path)?,
    };
    let mut bytes = Vec::new();
    encode_with(&mut bytes, data, desc, enc, srgb)?;
    std::fs::write(path, bytes).map_err(|e| super::io(path, e))
}

/// The first image of a DDS or KTX2: mip 0 of layer 0 (the first depth slice of a volume), for
/// the formats `image_layout` knows; BGRA comes out as RGBA.
fn first_image(file: &TextureFile) -> Result<(ImageDesc, Vec<u8>)> {
    let d = file.desc();
    let (channels, sample, swizzle) = image_layout(d.format).ok_or_else(|| Error::Value(format!("{} texels are not an image: use load_texture_file", d.format.name().unwrap_or("these"))))?;
    let desc = ImageDesc::new(d.width, d.height, channels, sample);
    let mut pixels = file.subresource(0, 0)[..desc.packed_pitch() as usize * d.height as usize].to_vec();
    if swizzle {
        pixels.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
    }
    Ok((desc, pixels))
}

/// Decode a PNG, JPEG, TIFF, OpenEXR or Radiance HDR (recognised by its first bytes) into
/// tightly packed rows. Of a DDS or KTX2 it decodes the first image (mip 0 of layer 0) when its
/// format is an image's; `decode_texture_file` gives the whole texture.
pub fn decode_image(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        png::decode(data)
    } else if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        jpeg::decode(data)
    } else if data.starts_with(b"II") || data.starts_with(b"MM") {
        tiff::decode(data)
    } else if data.starts_with(&exr::MAGIC) {
        exr::decode(data)
    } else if hdr::is_hdr(data) {
        hdr::decode(data)
    } else if TextureEncoding::from_content(data).is_some() {
        first_image(&decode_texture_file(data)?)
    } else {
        Err(Error::Value("unknown image format (not PNG, JPEG, TIFF, EXR, HDR, DDS or KTX2)".into()))
    }
}

/// Read a PNG, JPEG, TIFF, OpenEXR or Radiance HDR file (by its content): the description and
/// tightly packed pixels.
pub fn load_image(path: impl AsRef<Path>) -> Result<(ImageDesc, Vec<u8>)> {
    let path = path.as_ref();
    decode_image(&std::fs::read(path).map_err(|e| super::io(path, e))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(desc: &ImageDesc) -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..desc.height {
            for x in 0..desc.width {
                for c in 0..desc.channels {
                    // stays below 256 for the sizes used here: no wrap-around edge for JPEG
                    let v = (x * 3 + y * 4 + c * 40) as u16;
                    match desc.sample {
                        Sample::U8 => out.push(v as u8),
                        Sample::U16 => out.extend_from_slice(&(v * 251).to_le_bytes()),
                        _ => out.extend_from_slice(&(v as f32).to_le_bytes()),
                    }
                }
            }
        }
        out
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("cs-utils-{}-{name}", std::process::id()))
    }

    #[test]
    fn png_round_trips() {
        for sample in [Sample::U8, Sample::U16] {
            for channels in 1..=4 {
                let desc = ImageDesc::new(9, 4, channels, sample);
                let data = gradient(&desc);
                let mut file = Vec::new();
                encode_image(&mut file, &data, &desc, Encoding::Png).unwrap();
                assert_eq!(decode_image(&file).unwrap(), (desc, data), "{channels} x {sample:?}");
            }
        }
    }

    #[test]
    fn jpeg_round_trips_closely() {
        for channels in [1, 3] {
            let desc = ImageDesc::new(32, 16, channels, Sample::U8);
            let data = gradient(&desc);
            let mut file = Vec::new();
            encode_image(&mut file, &data, &desc, Encoding::Jpeg { quality: 95 }).unwrap();
            let (back, pixels) = decode_image(&file).unwrap();
            assert_eq!(back, desc);
            let err: u32 = pixels.iter().zip(&data).map(|(a, b)| a.abs_diff(*b) as u32).sum::<u32>() / data.len() as u32;
            assert!(err < 8, "mean error {err} with {channels} channels");
        }
    }

    #[test]
    fn row_pitch_is_stripped() {
        let mut desc = ImageDesc::new(3, 2, 1, Sample::U8);
        desc.row_pitch = Some(8);
        let data = [1, 2, 3, 0, 0, 0, 0, 0, 4, 5, 6];
        let mut file = Vec::new();
        encode_image(&mut file, &data, &desc, Encoding::Png).unwrap();
        assert_eq!(decode_image(&file).unwrap().1, vec![1, 2, 3, 4, 5, 6]);
        assert!(matches!(encode_image(&mut Vec::new(), &data[..10], &desc, Encoding::Png), Err(Error::Value(_))));
    }

    #[test]
    fn refused_combinations() {
        let refuse = |channels, sample, enc| {
            let desc = ImageDesc::new(2, 2, channels, sample);
            let data = vec![0; desc.packed_pitch() as usize * 2];
            assert!(matches!(encode_image(&mut Vec::new(), &data, &desc, enc), Err(Error::Value(_))), "{channels} x {sample:?} {enc:?}");
        };
        refuse(4, Sample::F32, Encoding::Png);
        refuse(5, Sample::U8, Encoding::Png);
        refuse(4, Sample::U8, Encoding::Jpeg { quality: 90 });
        refuse(3, Sample::U16, Encoding::Jpeg { quality: 90 });
        refuse(3, Sample::U8, Encoding::Jpeg { quality: 0 });
    }

    #[test]
    fn save_picks_the_encoding_and_writes_nothing_on_refusal() {
        let desc = ImageDesc::new(4, 4, 5, Sample::F32);
        let data = gradient(&desc);
        let tiff = tmp("five.TIFF");
        save_image(&tiff, &data, &desc, None).unwrap();
        assert_eq!(load_image(&tiff).unwrap(), (desc, data.clone()));
        std::fs::remove_file(&tiff).unwrap();

        let png = tmp("five.png");
        assert!(matches!(save_image(&png, &data, &desc, None), Err(Error::Value(_))));
        assert!(!png.exists());
        assert!(matches!(save_image(tmp("x.bmp"), &data, &desc, None), Err(Error::Value(_))));
        assert!(matches!(load_image(tmp("missing.png")), Err(Error::Io(_))));
        assert!(matches!(decode_image(b"GIF89a"), Err(Error::Value(_))));
    }

    #[test]
    fn truncated_png_and_jpeg_are_errors() {
        let desc = ImageDesc::new(32, 16, 3, Sample::U8);
        let data = gradient(&desc);
        for enc in [Encoding::Png, Encoding::Jpeg { quality: 90 }] {
            let mut file = Vec::new();
            encode_image(&mut file, &data, &desc, enc).unwrap();
            for cut in [file.len() / 4, file.len() / 2, file.len() * 3 / 4] {
                assert!(matches!(decode_image(&file[..cut]), Err(Error::Value(_))), "{enc:?} cut at {cut}");
            }
        }
    }
}
