use super::{ImageDesc, Sample};
use crate::{Error, Result};
use std::io::Write;

fn err(e: impl std::fmt::Display) -> Error {
    Error::Value(format!("PNG: {e}"))
}

pub(super) fn encode(out: &mut dyn Write, packed: &[u8], desc: &ImageDesc, srgb: bool) -> Result<()> {
    let color = match desc.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => return Err(Error::Value(format!("PNG takes 1 to 4 channels, not {n} (use TIFF)"))),
    };
    let depth = match desc.sample {
        Sample::U8 => png::BitDepth::Eight,
        Sample::U16 => png::BitDepth::Sixteen,
        s => return Err(Error::Value(format!("PNG takes U8 or U16 samples, not {s:?} (use TIFF)"))),
    };
    let mut encoder = png::Encoder::new(out, desc.width, desc.height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    if srgb {
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }
    let mut writer = encoder.write_header().map_err(err)?;
    if depth == png::BitDepth::Sixteen {
        // PNG samples are big-endian.
        let be: Vec<u8> = packed.chunks_exact(2).flat_map(|c| [c[1], c[0]]).collect();
        writer.write_image_data(&be).map_err(err)?;
    } else {
        writer.write_image_data(packed).map_err(err)?;
    }
    writer.finish().map_err(err)
}

pub(super) fn decode(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)> {
    let mut decoder = png::Decoder::new(data);
    // Palettes to RGB(A), 1/2/4-bit gray to 8-bit, tRNS to alpha.
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(err)?;
    let mut pixels = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).map_err(err)?;
    pixels.truncate(info.buffer_size());
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err(Error::Value("PNG: palette left after expansion".into())),
    };
    let sample = if info.bit_depth == png::BitDepth::Sixteen { Sample::U16 } else { Sample::U8 };
    if sample == Sample::U16 {
        for s in pixels.chunks_exact_mut(2) {
            s.swap(0, 1);
        }
    }
    Ok((ImageDesc::new(info.width, info.height, channels, sample), pixels))
}
