//! Image and binary files from buffers and textures: PNG, JPEG, TIFF (any channel count).

// Until the image writers and the GPU layer call it (Tasks 4 to 6).
#[allow(dead_code)]
mod tiff;

use crate::{Error, Result};
use std::borrow::Cow;
use std::path::Path;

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
    pub const fn is_float(self) -> bool {
        matches!(self, Sample::F16 | Sample::F32)
    }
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
    pub fn new(width: u32, height: u32, channels: u32, sample: Sample) -> Self {
        Self { width, height, channels, sample, row_pitch: None }
    }
    pub fn pixel_size(&self) -> u32 {
        self.channels * self.sample.size()
    }
    /// Bytes of one row, tightly packed.
    pub fn packed_pitch(&self) -> u32 {
        self.width * self.pixel_size()
    }
    pub fn pitch(&self) -> u32 {
        self.row_pitch.unwrap_or_else(|| self.packed_pitch())
    }
    /// Bytes `data` must hold: every row but the last at `pitch`, the last one packed.
    // Until the image writers and the GPU layer call it (Tasks 4 to 6).
    #[allow(dead_code)]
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
    // Until the image writers and the GPU layer call it (Tasks 4 to 6).
    #[allow(dead_code)]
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

/// A file encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Png,
    /// `quality` 1..=100.
    Jpeg { quality: u8 },
    Tiff { compression: TiffCompression },
}

impl Encoding {
    /// From the extension: .png, .jpg/.jpeg (quality 90), .tif/.tiff (Deflate); case ignored.
    pub fn from_path(path: &Path) -> Result<Encoding> {
        let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("png") => Ok(Encoding::Png),
            Some("jpg") | Some("jpeg") => Ok(Encoding::Jpeg { quality: 90 }),
            Some("tif") | Some("tiff") => Ok(Encoding::Tiff { compression: TiffCompression::Deflate }),
            _ => Err(Error::Value(format!("{}: unknown image extension (use .png, .jpg, .jpeg, .tif or .tiff, or pass an Encoding)", path.display()))),
        }
    }
}
