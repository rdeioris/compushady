use super::{ImageDesc, Sample};
use crate::{Error, Result};
use std::io::Write;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

pub(super) fn encode(out: &mut dyn Write, packed: &[u8], desc: &ImageDesc, quality: u8) -> Result<()> {
    if desc.sample != Sample::U8 {
        return Err(Error::Value(format!("JPEG takes U8 samples only, not {:?}", desc.sample)));
    }
    let color = match desc.channels {
        1 => jpeg_encoder::ColorType::Luma,
        3 => jpeg_encoder::ColorType::Rgb,
        n => return Err(Error::Value(format!("JPEG takes 1 or 3 channels, not {n} (a 4th channel is not dropped silently: use PNG or TIFF)"))),
    };
    if !(1..=100).contains(&quality) {
        return Err(Error::Value(format!("JPEG quality must be 1 to 100, not {quality}")));
    }
    if desc.width > u16::MAX as u32 || desc.height > u16::MAX as u32 {
        return Err(Error::Value("JPEG images are at most 65535 x 65535".into()));
    }
    jpeg_encoder::Encoder::new(out, quality)
        .encode(packed, desc.width as u16, desc.height as u16, color)
        .map_err(|e| Error::Value(format!("JPEG: {e}")))
}

pub(super) fn decode(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)> {
    let err = |e: zune_jpeg::errors::DecodeErrors| Error::Value(format!("JPEG: {e:?}"));
    let mut probe = JpegDecoder::new(data);
    probe.decode_headers().map_err(err)?;
    let gray = probe.get_input_colorspace() == Some(ColorSpace::Luma);
    let out = if gray { ColorSpace::Luma } else { ColorSpace::RGB };
    let mut decoder = JpegDecoder::new_with_options(data, DecoderOptions::default().jpeg_set_out_colorspace(out));
    let pixels = decoder.decode().map_err(err)?;
    let (w, h) = decoder.dimensions().ok_or_else(|| Error::Value("JPEG: no dimensions".into()))?;
    Ok((ImageDesc::new(w as u32, h as u32, if gray { 1 } else { 3 }, Sample::U8), pixels))
}
