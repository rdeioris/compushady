//! Radiance HDR (`.hdr`, RGBE): 8-bit mantissas of red, green and blue sharing one exponent.

use super::{ImageDesc, Sample, f16_to_f32};
use crate::{Error, Result};
use std::io::Write;

fn err(what: impl std::fmt::Display) -> Error {
    Error::Value(format!("HDR: {what}"))
}

fn truncated() -> Error {
    err("truncated file")
}

/// True for the signatures Radiance files start with.
pub(super) fn is_hdr(data: &[u8]) -> bool {
    data.starts_with(b"#?RADIANCE") || data.starts_with(b"#?RGBE")
}

fn to_rgbe(rgb: [f32; 3]) -> [u8; 4] {
    // negative values and NaN have no RGBE form: 0
    let [r, g, b] = rgb.map(|c| if c > 0.0 { c.min(f32::MAX) } else { 0.0 });
    let max = r.max(g).max(b);
    if max < 1e-32 {
        return [0; 4];
    }
    // max = m * 2^e with m in [0.5, 1)
    let mut e = max.log2().floor() as i32 + 1;
    let mut scale = 256.0 / 2f32.powi(e);
    if max * scale >= 256.0 {
        // log2 rounded down across a power of two
        e += 1;
        scale *= 0.5;
    }
    if e > 127 {
        return [255, 255, 255, 255];
    }
    [(r * scale) as u8, (g * scale) as u8, (b * scale) as u8, (e + 128) as u8]
}

fn from_rgbe(p: [u8; 4]) -> [f32; 3] {
    if p[3] == 0 {
        return [0.0; 3];
    }
    let f = 2f32.powi(p[3] as i32 - 136);
    [p[0] as f32 * f, p[1] as f32 * f, p[2] as f32 * f]
}

/// One scanline of `width` pixels with each of the four bytes run-length coded on its own.
fn rle_scanline(out: &mut Vec<u8>, pixels: &[[u8; 4]]) {
    let width = pixels.len();
    out.extend_from_slice(&[2, 2, (width >> 8) as u8, width as u8]);
    for c in 0..4 {
        let mut x = 0;
        while x < width {
            let mut run = 1;
            while x + run < width && run < 127 && pixels[x + run][c] == pixels[x][c] {
                run += 1;
            }
            if run >= 3 {
                out.push(128 + run as u8);
                out.push(pixels[x][c]);
                x += run;
            } else {
                let start = x;
                while x < width && x - start < 128 && !(x + 2 < width && pixels[x][c] == pixels[x + 1][c] && pixels[x][c] == pixels[x + 2][c]) {
                    x += 1;
                }
                out.push((x - start) as u8);
                out.extend(pixels[start..x].iter().map(|p| p[c]));
            }
        }
    }
}

/// Write `packed` (3 channels of F32 or F16, tightly packed) top to bottom, left to right.
pub(super) fn encode(out: &mut dyn Write, packed: &[u8], desc: &ImageDesc) -> Result<()> {
    if desc.channels != 3 {
        return Err(Error::Value(format!("HDR takes 3 channels, not {} (use EXR or TIFF)", desc.channels)));
    }
    let size = desc.sample.size() as usize;
    let read: fn(&[u8]) -> f32 = match desc.sample {
        Sample::F32 => |b| f32::from_le_bytes(b.try_into().unwrap()),
        Sample::F16 => |b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())),
        s => return Err(Error::Value(format!("HDR takes F32 or F16 samples, not {s:?} (use PNG or TIFF)"))),
    };
    let mut file = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n", desc.height, desc.width).into_bytes();
    let width = desc.width as usize;
    let mut line = Vec::with_capacity(width);
    for row in packed.chunks_exact(width * 3 * size) {
        line.clear();
        line.extend(row.chunks_exact(3 * size).map(|p| to_rgbe([read(&p[..size]), read(&p[size..2 * size]), read(&p[2 * size..])])));
        if (8..=0x7FFF).contains(&width) {
            rle_scanline(&mut file, &line);
        } else {
            // run-length coding is defined for widths 8 to 32767 only
            file.extend(line.iter().flatten());
        }
    }
    out.write_all(&file).map_err(|e| Error::Io(format!("HDR: {e}")))
}

/// The scanlines' length and count, and how they map to the image: (width, height, transposed,
/// flip_x, flip_y).
fn resolution(line: &str) -> Result<(usize, usize, bool, bool, bool)> {
    let bad = || err(format!("unreadable resolution line '{line}'"));
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 4 {
        return Err(bad());
    }
    let (first, second) = ((parts[0], parts[1].parse::<usize>().map_err(|_| bad())?), (parts[2], parts[3].parse::<usize>().map_err(|_| bad())?));
    // standard files are "-Y height +X width": rows from the top, pixels from the left
    let (transposed, y, x) = match (&first.0[1..], &second.0[1..]) {
        ("Y", "X") => (false, first, second),
        ("X", "Y") => (true, second, first),
        _ => return Err(bad()),
    };
    if !"+-".contains(&y.0[..1]) || !"+-".contains(&x.0[..1]) || x.1 == 0 || y.1 == 0 {
        return Err(bad());
    }
    Ok((x.1, y.1, transposed, x.0.starts_with('-'), y.0.starts_with('+')))
}

pub(super) fn decode(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)> {
    // header: text lines up to an empty one, then the resolution line
    let mut pos = 0;
    let next_line = |pos: &mut usize| -> Result<&str> {
        let rest = &data[*pos..];
        let len = rest.iter().take(4096).position(|b| *b == b'\n').ok_or_else(truncated)?;
        *pos += len + 1;
        std::str::from_utf8(&rest[..len]).map(|l| l.trim_end_matches('\r')).map_err(|_| err("the header is not text"))
    };
    if !is_hdr(data) {
        return Err(err("not a Radiance file"));
    }
    loop {
        let line = next_line(&mut pos)?;
        if line.is_empty() {
            break;
        }
        if let Some(format) = line.strip_prefix("FORMAT=").map(str::trim).filter(|f| *f != "32-bit_rle_rgbe") {
            return Err(err(format!("{format} pixels are not supported (only 32-bit_rle_rgbe)")));
        }
    }
    let line = next_line(&mut pos)?;
    let (width, height, transposed, flip_x, flip_y) = resolution(line.get(0..).filter(|l| l.len() > 2 && l.is_char_boundary(1)).ok_or_else(|| err("no resolution line"))?)?;
    if width > u32::MAX as usize / 12 || height > u32::MAX as usize {
        return Err(err("image too large"));
    }
    // scanlines run along the second axis of the resolution line
    let (length, count) = if transposed { (height, width) } else { (width, height) };
    // Refuse sizes the file cannot plausibly hold before allocating: a scanline takes at least 4
    // bytes, and run-length coding shrinks pixels 63 times (the old run code can do better on
    // flat images: up to 4096 times is accepted).
    let rest = &data[pos..];
    if count.saturating_mul(4) > rest.len() || count.saturating_mul(length) / 4096 > rest.len() {
        return Err(truncated());
    }
    let mut pixels = vec![0u8; width * height * 12];
    let mut scan = vec![[0u8; 4]; length];
    let mut at = 0;
    let take = |at: &mut usize, n: usize| -> Result<&[u8]> {
        let s = rest.get(*at..*at + n).ok_or_else(truncated)?;
        *at += n;
        Ok(s)
    };
    for line_index in 0..count {
        let head = rest.get(at..at + 4).ok_or_else(truncated)?;
        if (8..=0x7FFF).contains(&length) && head[0] == 2 && head[1] == 2 && head[2] & 0x80 == 0 {
            if (head[2] as usize) << 8 | head[3] as usize != length {
                return Err(err("a scanline has the wrong length"));
            }
            at += 4;
            for c in 0..4 {
                let mut x = 0;
                while x < length {
                    let count = take(&mut at, 1)?[0] as usize;
                    if count > 128 {
                        let (run, value) = (count - 128, take(&mut at, 1)?[0]);
                        scan.get_mut(x..x + run).ok_or_else(|| err("a run passes the end of its scanline"))?.iter_mut().for_each(|p| p[c] = value);
                        x += run;
                    } else if count == 0 {
                        return Err(err("an empty run"));
                    } else {
                        let values = take(&mut at, count)?;
                        let dst = scan.get_mut(x..x + count).ok_or_else(|| err("a run passes the end of its scanline"))?;
                        dst.iter_mut().zip(values).for_each(|(p, v)| p[c] = *v);
                        x += count;
                    }
                }
            }
        } else {
            // flat pixels, with the old run-length code: (1, 1, 1, n) repeats the pixel before
            let (mut x, mut shift) = (0, 0u32);
            while x < length {
                let p: [u8; 4] = take(&mut at, 4)?.try_into().unwrap();
                if p[0] == 1 && p[1] == 1 && p[2] == 1 && x > 0 {
                    let run = (p[3] as usize).checked_shl(shift).unwrap_or(usize::MAX);
                    let previous = scan[x - 1];
                    scan.get_mut(x..x.saturating_add(run)).ok_or_else(|| err("a run passes the end of its scanline"))?.fill(previous);
                    x += run;
                    shift += 8;
                } else {
                    scan[x] = p;
                    x += 1;
                    shift = 0;
                }
            }
        }
        for (i, p) in scan.iter().enumerate() {
            let (mut x, mut y) = if transposed { (line_index, i) } else { (i, line_index) };
            if flip_x {
                x = width - 1 - x;
            }
            if flip_y {
                y = height - 1 - y;
            }
            let dst = (y * width + x) * 12;
            for (c, v) in from_rgbe(*p).iter().enumerate() {
                pixels[dst + c * 4..dst + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok((ImageDesc::new(width as u32, height as u32, 3, Sample::F32), pixels))
}

#[cfg(test)]
mod tests {
    use super::super::f32_to_f16;
    use super::*;

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    fn image(width: u32, height: u32) -> (ImageDesc, Vec<u8>) {
        let desc = ImageDesc::new(width, height, 3, Sample::F32);
        let mut data = Vec::new();
        for i in 0..width * height {
            // flat areas (runs), dark and very bright pixels
            let base = if i % 50 < 20 { 0.5 } else { (i % 13) as f32 * 0.37 + 0.01 };
            for c in 0..3 {
                data.extend_from_slice(&(base * [1.0, 0.25, 900.0][c]).to_le_bytes());
            }
        }
        (desc, data)
    }

    /// Each channel within 1/128 of the pixel's largest one (the mantissas are 8 bits).
    fn close(a: &[u8], b: &[u8]) {
        for (pa, pb) in floats(a).chunks(3).zip(floats(b).chunks(3)) {
            let max = pa.iter().cloned().fold(0.0, f32::max);
            for (x, y) in pa.iter().zip(pb) {
                assert!((x - y).abs() <= max / 128.0, "{pa:?} {pb:?}");
            }
        }
    }

    #[test]
    fn round_trips_within_rgbe_precision() {
        for (width, height) in [(1, 1), (7, 3), (8, 2), (200, 9)] {
            let (desc, data) = image(width, height);
            let mut file = Vec::new();
            encode(&mut file, &data, &desc).unwrap();
            let (back, pixels) = decode(&file).unwrap();
            assert_eq!(back, desc);
            close(&data, &pixels);
            // a second trip is exact: the values are RGBE values already
            let mut again = Vec::new();
            encode(&mut again, &pixels, &desc).unwrap();
            assert_eq!(decode(&again).unwrap().1, pixels, "{width}x{height}");
        }
    }

    #[test]
    fn half_floats_and_odd_values() {
        let desc = ImageDesc::new(2, 1, 3, Sample::F16);
        let data: Vec<u8> = [1.0f32, 0.5, 0.25, -1.0, 0.0, 2.0].iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect();
        let mut file = Vec::new();
        encode(&mut file, &data, &desc).unwrap();
        assert_eq!(floats(&decode(&file).unwrap().1), [1.0, 0.5, 0.25, 0.0, 0.0, 2.0]);
        assert_eq!(to_rgbe([f32::NAN, f32::INFINITY, 1.0])[3], 255);
        assert_eq!(to_rgbe([1e-38, 0.0, 0.0]), [0; 4]);
        assert_eq!(from_rgbe(to_rgbe([1.0, 1.0, 1.0])), [1.0; 3]);
        assert_eq!(from_rgbe(to_rgbe([0.999_999_9, 0.0, 0.0]))[0], 255.0 / 256.0);
    }

    #[test]
    fn run_length_coding_shrinks_flat_images() {
        let desc = ImageDesc::new(64, 64, 3, Sample::F32);
        let data: Vec<u8> = std::iter::repeat_n(1f32.to_le_bytes(), 64 * 64 * 3).flatten().collect();
        let mut file = Vec::new();
        encode(&mut file, &data, &desc).unwrap();
        assert!(file.len() < 64 * 64, "{}", file.len());
    }

    fn file(header: &str, pixels: &[u8]) -> Vec<u8> {
        [header.as_bytes(), pixels].concat()
    }

    #[test]
    fn flat_files_and_orientations() {
        let one = to_rgbe([1.0, 0.0, 0.0]);
        let two = to_rgbe([2.0, 0.0, 0.0]);
        let three = to_rgbe([3.0, 0.0, 0.0]);
        let four = to_rgbe([4.0, 0.0, 0.0]);
        let flat = [one, two, three, four].concat();
        let reds = |f: &[u8]| -> Vec<f32> { floats(&decode(f).unwrap().1).chunks(3).map(|p| p[0]).collect() };
        // rows of 2 from the top
        assert_eq!(reds(&file("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n", &flat)), [1.0, 2.0, 3.0, 4.0]);
        // bottom row first
        assert_eq!(reds(&file("#?RGBE\n\n+Y 2 +X 2\n", &flat)), [3.0, 4.0, 1.0, 2.0]);
        // mirrored
        assert_eq!(reds(&file("#?RADIANCE\r\n\r\n-Y 2 -X 2\r\n", &flat)), [2.0, 1.0, 4.0, 3.0]);
        // columns from the left
        assert_eq!(reds(&file("#?RADIANCE\n\n+X 2 -Y 2\n", &flat)), [1.0, 3.0, 2.0, 4.0]);
        // old run-length code: 1 then "repeat 3 times"
        assert_eq!(reds(&file("#?RADIANCE\n\n-Y 1 +X 4\n", &[one, [1, 1, 1, 3]].concat())), [1.0; 4]);
    }

    #[test]
    fn refused_and_damaged_files() {
        let refuse = |channels, sample| {
            let desc = ImageDesc::new(2, 2, channels, sample);
            let data = vec![0; desc.packed_pitch() as usize * 2];
            assert!(matches!(encode(&mut Vec::new(), &data, &desc), Err(Error::Value(_))), "{channels} x {sample:?}");
        };
        refuse(4, Sample::F32);
        refuse(1, Sample::F32);
        refuse(3, Sample::U8);
        let xyze = file("#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n", &[0; 4]);
        assert!(matches!(decode(&xyze), Err(Error::Value(m)) if m.contains("xyze")));
        for header in ["#?RADIANCE\n\n-Y 1\n", "#?RADIANCE\n\n-Z 1 +X 1\n", "#?RADIANCE\n\n-Y 0 +X 1\n", "#?RADIANCE\n\n\n", "#?RADIANCE\n\n-Y 99999999 +X 99999999\n", "#?RADIANCE"] {
            assert!(matches!(decode(&file(header, &[0; 4])), Err(Error::Value(_))), "{header:?}");
        }
        let (desc, data) = image(40, 6);
        let mut good = Vec::new();
        encode(&mut good, &data, &desc).unwrap();
        for cut in [5, 20, good.len() / 2, good.len() - 1] {
            assert!(matches!(decode(&good[..cut]), Err(Error::Value(_))), "cut at {cut}");
        }
        for i in 0..good.len() {
            let mut damaged = good.clone();
            damaged[i] ^= 0xFF;
            let _ = decode(&damaged);
        }
    }
}
