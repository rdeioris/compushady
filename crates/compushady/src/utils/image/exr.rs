//! OpenEXR: single-part scanline images, uncompressed or RLE, ZIPS and ZIP compressed.
//!
//! A file is a header of named attributes, a table of chunk offsets, and chunks of 1 (NONE, RLE,
//! ZIPS) or 16 (ZIP) scanlines. A scanline stores its channels one after the other, in the
//! header's (alphabetical) order, each as `width` little-endian samples.

use super::{ExrCompression, ImageDesc, Sample};
use crate::{Error, Result};
use std::io::{Read, Write};

pub(super) const MAGIC: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];

const TILED: u32 = 0x200;
const DEEP: u32 = 0x800;
const MULTI_PART: u32 = 0x1000;

/// Most bytes reserved up front when decoding; a bigger image grows as its chunks arrive.
const MAX_RESERVE: usize = 64 << 20;

fn err(what: impl std::fmt::Display) -> Error {
    Error::Value(format!("EXR: {what}"))
}

fn truncated() -> Error {
    err("truncated file")
}

fn unsupported(what: impl std::fmt::Display) -> Error {
    err(format!("{what} not supported"))
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|e| *e <= self.data.len()).ok_or_else(truncated)?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    /// A NUL-terminated name (at most 255 bytes, the long-name limit).
    fn name(&mut self) -> Result<&'a str> {
        let rest = &self.data[self.pos..];
        let len = rest.iter().take(256).position(|b| *b == 0).ok_or_else(|| err("unterminated name"))?;
        self.pos += len + 1;
        std::str::from_utf8(&rest[..len]).map_err(|_| err("a name is not UTF-8"))
    }
}

/// Scanlines per chunk.
fn lines_per_chunk(compression: u8) -> usize {
    if compression == 3 { 16 } else { 1 }
}

fn compression_name(c: u8) -> String {
    match c {
        4 => "PIZ".into(),
        5 => "PXR24".into(),
        6 => "B44".into(),
        7 => "B44A".into(),
        8 => "DWAA".into(),
        9 => "DWAB".into(),
        n => format!("compression {n}"),
    }
}

/// Channel names in the header, with their pixel type (0 UINT, 1 HALF, 2 FLOAT).
fn parse_channels(value: &[u8]) -> Result<Vec<(String, u32)>> {
    let mut c = Cursor { data: value, pos: 0 };
    let mut channels = Vec::new();
    loop {
        let name = c.name()?;
        if name.is_empty() {
            return Ok(channels);
        }
        let kind = c.u32()?;
        c.take(4)?; // pLinear and 3 reserved bytes
        let (xs, ys) = (c.i32()?, c.i32()?);
        if (xs, ys) != (1, 1) {
            return Err(unsupported(format!("subsampled channels ('{name}' is sampled {xs}x{ys}) are")));
        }
        channels.push((name.to_string(), kind));
    }
}

/// Where each channel goes in memory: R, G, B (or Y), A first, the others in file order.
fn memory_order(names: &[String]) -> Vec<usize> {
    let mut order: Vec<usize> = ["R", "G", "B", "Y", "A"].iter().filter_map(|n| names.iter().position(|c| c == n)).collect();
    order.extend((0..names.len()).filter(|i| !["R", "G", "B", "Y", "A"].contains(&names[*i].as_str())));
    order
}

/// Undo the byte predictor and the split into even and odd bytes (RLE and ZIP chunks).
fn unfilter(mut t: Vec<u8>) -> Vec<u8> {
    for i in 1..t.len() {
        t[i] = t[i - 1].wrapping_add(t[i]).wrapping_sub(128);
    }
    let half = t.len().div_ceil(2);
    let mut out = vec![0; t.len()];
    for (i, o) in out.iter_mut().enumerate() {
        *o = if i % 2 == 0 { t[i / 2] } else { t[half + i / 2] };
    }
    out
}

/// Even bytes, then odd bytes, then each byte as the difference from the one before.
fn filter(raw: &[u8]) -> Vec<u8> {
    let mut t: Vec<u8> = raw.iter().step_by(2).chain(raw.iter().skip(1).step_by(2)).copied().collect();
    for i in (1..t.len()).rev() {
        t[i] = t[i].wrapping_sub(t[i - 1]).wrapping_add(128);
    }
    t
}

fn rle_decode(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected);
    let mut i = 0;
    while i < data.len() {
        let count = data[i] as i8;
        i += 1;
        if count < 0 {
            let n = -(count as isize) as usize;
            let run = data.get(i..i + n).ok_or_else(|| err("corrupt RLE chunk"))?;
            out.extend_from_slice(run);
            i += n;
        } else {
            let byte = *data.get(i).ok_or_else(|| err("corrupt RLE chunk"))?;
            out.resize(out.len() + count as usize + 1, byte);
            i += 1;
        }
        if out.len() > expected {
            return Err(err("an RLE chunk holds more than its scanlines"));
        }
    }
    Ok(out)
}

fn rle_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        let mut run = 1;
        while i + run < data.len() && data[i + run] == data[i] && run < 128 {
            run += 1;
        }
        if run >= 3 {
            out.push((run - 1) as u8);
            out.push(data[i]);
            i += run;
        } else {
            // literals up to the next run of 3, at most 127
            let start = i;
            while i < data.len() && i - start < 127 && !(i + 2 < data.len() && data[i] == data[i + 1] && data[i] == data[i + 2]) {
                i += 1;
            }
            out.push((-((i - start) as isize)) as u8);
            out.extend_from_slice(&data[start..i]);
        }
    }
    out
}

fn inflate(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected);
    flate2::read::ZlibDecoder::new(data).take(expected as u64 + 1).read_to_end(&mut out).map_err(|e| err(format!("ZIP chunk: {e}")))?;
    Ok(out)
}

pub(super) fn decode(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)> {
    let mut c = Cursor { data, pos: 0 };
    if c.take(4)? != MAGIC {
        return Err(err("not an OpenEXR file"));
    }
    let version = c.u32()?;
    if version & 0xFF != 2 {
        return Err(unsupported(format!("version {} files are", version & 0xFF)));
    }
    for (flag, what) in [(TILED, "tiled files are"), (DEEP, "deep files are"), (MULTI_PART, "multi-part files are")] {
        if version & flag != 0 {
            return Err(unsupported(what));
        }
    }
    let (mut channels, mut compression, mut window, mut line_order) = (None, None, None, 0);
    loop {
        let name = c.name()?;
        if name.is_empty() {
            break;
        }
        let kind = c.name()?;
        let size = usize::try_from(c.i32()?).map_err(|_| err("negative attribute size"))?;
        let value = c.take(size)?;
        match (name, kind) {
            ("channels", "chlist") => channels = Some(parse_channels(value)?),
            ("compression", "compression") => compression = value.first().copied(),
            ("lineOrder", "lineOrder") => line_order = value.first().copied().unwrap_or(0),
            ("dataWindow", "box2i") if size == 16 => {
                let v: Vec<i64> = value.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect();
                window = Some((v[0], v[1], v[2], v[3]));
            }
            _ => {}
        }
    }
    let channels = channels.ok_or_else(|| err("no channels attribute"))?;
    let compression = compression.ok_or_else(|| err("no compression attribute"))?;
    let (x_min, y_min, x_max, y_max) = window.ok_or_else(|| err("no dataWindow attribute"))?;
    if compression > 3 {
        return Err(unsupported(format!("{} compression is", compression_name(compression))));
    }
    if line_order > 1 {
        return Err(unsupported("random line order is"));
    }
    if channels.is_empty() {
        return Err(err("no channels"));
    }
    let kind = channels[0].1;
    if let Some((name, other)) = channels.iter().find(|(_, k)| *k != kind) {
        return Err(unsupported(format!("channels of different types ('{name}' is type {other}, '{}' is type {kind}) are", channels[0].0)));
    }
    let sample = match kind {
        0 => Sample::U32,
        1 => Sample::F16,
        2 => Sample::F32,
        k => return Err(err(format!("unknown pixel type {k}"))),
    };
    let (width, height) = (x_max - x_min + 1, y_max - y_min + 1);
    if width <= 0 || height <= 0 || width > u32::MAX as i64 || height > u32::MAX as i64 {
        return Err(err(format!("invalid dataWindow ({x_min}, {y_min}) to ({x_max}, {y_max})")));
    }
    let (width, height, n, size) = (width as usize, height as usize, channels.len(), sample.size() as usize);
    let row = width.checked_mul(n * size).filter(|r| *r <= u32::MAX as usize).ok_or_else(|| err("rows larger than 4 GB"))?;
    let total = row.checked_mul(height).ok_or_else(|| err("image too large"))?;
    let lines = lines_per_chunk(compression);
    let chunks = height.div_ceil(lines);
    // The offset table bounds the height by the file's size before anything is allocated.
    let table = c.take(chunks.checked_mul(8).ok_or_else(truncated)?)?;
    let names: Vec<String> = channels.into_iter().map(|(name, _)| name).collect();
    let order = memory_order(&names);

    let mut pixels = Vec::with_capacity(total.min(MAX_RESERVE));
    for (i, offset) in table.chunks_exact(8).enumerate() {
        let offset = usize::try_from(u64::from_le_bytes(offset.try_into().unwrap())).map_err(|_| truncated())?;
        let mut c = Cursor { data, pos: offset.min(data.len()) };
        let y = c.i32()? as i64;
        // the table is in increasing y whatever the line order of the chunks
        if y != y_min + (i * lines) as i64 {
            return Err(err(format!("chunk {i} starts at scanline {y}, not {}", y_min + (i * lines) as i64)));
        }
        let stored_size = usize::try_from(c.i32()?).map_err(|_| err("negative chunk size"))?;
        let stored = c.take(stored_size)?;
        let rows = lines.min(height - i * lines);
        let expected = rows * row;
        // Deflate expands at most 1032 times and RLE 64 times: refuse sizes the chunk cannot hold.
        if expected > stored.len().saturating_mul(1040).saturating_add(64) {
            return Err(err("a chunk is too small for its scanlines"));
        }
        let block = if compression == 0 || stored.len() == expected {
            // compressors store a chunk as it is when compressing does not make it smaller
            stored.to_vec()
        } else if compression == 1 {
            unfilter(rle_decode(stored, expected)?)
        } else {
            unfilter(inflate(stored, expected)?)
        };
        if block.len() != expected {
            return Err(err(format!("chunk {i} holds {} bytes, {expected} expected", block.len())));
        }
        for line in block.chunks_exact(row) {
            for x in 0..width {
                for file_channel in &order {
                    let at = (file_channel * width + x) * size;
                    pixels.extend_from_slice(&line[at..at + size]);
                }
            }
        }
    }
    Ok((ImageDesc::new(width as u32, height as u32, n as u32, sample), pixels))
}

fn attribute(header: &mut Vec<u8>, name: &str, kind: &str, value: &[u8]) {
    header.extend_from_slice(name.as_bytes());
    header.push(0);
    header.extend_from_slice(kind.as_bytes());
    header.push(0);
    header.extend_from_slice(&(value.len() as i32).to_le_bytes());
    header.extend_from_slice(value);
}

/// Write `packed` (tightly packed rows, little-endian samples) as a scanline OpenEXR.
pub(super) fn encode(out: &mut dyn Write, packed: &[u8], desc: &ImageDesc, compression: ExrCompression) -> Result<()> {
    let kind: u32 = match desc.sample {
        Sample::U32 => 0,
        Sample::F16 => 1,
        Sample::F32 => 2,
        s => return Err(Error::Value(format!("EXR takes F16, F32 or U32 samples, not {s:?} (use TIFF or PNG)"))),
    };
    // names in the file's alphabetical order, with the memory channel each one holds
    let names: &[(&str, usize)] = match desc.channels {
        1 => &[("Y", 0)],
        2 => &[("A", 1), ("Y", 0)],
        3 => &[("B", 2), ("G", 1), ("R", 0)],
        4 => &[("A", 3), ("B", 2), ("G", 1), ("R", 0)],
        n => return Err(Error::Value(format!("EXR takes 1 to 4 channels, not {n} (use TIFF)"))),
    };
    if desc.width > i32::MAX as u32 || desc.height > i32::MAX as u32 {
        return Err(Error::Value("image too large for EXR".into()));
    }
    let code: u8 = match compression {
        ExrCompression::None => 0,
        ExrCompression::Rle => 1,
        ExrCompression::Zips => 2,
        ExrCompression::Zip => 3,
    };
    let (width, n, size) = (desc.width as usize, desc.channels as usize, desc.sample.size() as usize);
    let row = desc.packed_pitch() as usize;

    let mut header = Vec::new();
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&2u32.to_le_bytes());
    let mut chlist = Vec::new();
    for (name, _) in names {
        chlist.extend_from_slice(name.as_bytes());
        chlist.push(0);
        chlist.extend_from_slice(&kind.to_le_bytes());
        chlist.extend_from_slice(&[0; 4]); // pLinear, reserved
        chlist.extend_from_slice(&1i32.to_le_bytes());
        chlist.extend_from_slice(&1i32.to_le_bytes());
    }
    chlist.push(0);
    let window: Vec<u8> = [0, 0, desc.width as i32 - 1, desc.height as i32 - 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    attribute(&mut header, "channels", "chlist", &chlist);
    attribute(&mut header, "compression", "compression", &[code]);
    attribute(&mut header, "dataWindow", "box2i", &window);
    attribute(&mut header, "displayWindow", "box2i", &window);
    attribute(&mut header, "lineOrder", "lineOrder", &[0]);
    attribute(&mut header, "pixelAspectRatio", "float", &1f32.to_le_bytes());
    attribute(&mut header, "screenWindowCenter", "v2f", &[0; 8]);
    attribute(&mut header, "screenWindowWidth", "float", &1f32.to_le_bytes());
    header.push(0);

    let lines = lines_per_chunk(code);
    let mut chunks = Vec::new();
    for rows in packed.chunks(row * lines) {
        // each scanline: one channel after the other
        let mut block = Vec::with_capacity(rows.len());
        for line in rows.chunks_exact(row) {
            for (_, channel) in names {
                for x in 0..width {
                    let at = (x * n + channel) * size;
                    block.extend_from_slice(&line[at..at + size]);
                }
            }
        }
        let stored = match compression {
            ExrCompression::None => None,
            ExrCompression::Rle => Some(rle_encode(&filter(&block))),
            ExrCompression::Zips | ExrCompression::Zip => {
                let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
                Some(z.write_all(&filter(&block)).and_then(|_| z.finish()).map_err(|e| err(format!("ZIP: {e}")))?)
            }
        };
        // a chunk that does not shrink is stored as it is
        chunks.push(stored.filter(|s| s.len() < block.len()).unwrap_or(block));
    }

    let mut offset = (header.len() + 8 * chunks.len()) as u64;
    let mut table = Vec::with_capacity(8 * chunks.len());
    for chunk in &chunks {
        table.extend_from_slice(&offset.to_le_bytes());
        offset += 8 + chunk.len() as u64;
    }
    let io = |e: std::io::Error| Error::Io(format!("EXR: {e}"));
    out.write_all(&header).map_err(io)?;
    out.write_all(&table).map_err(io)?;
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.len() > i32::MAX as usize {
            return Err(Error::Value("image too large for EXR (a chunk past 2 GB)".into()));
        }
        out.write_all(&((i * lines) as i32).to_le_bytes()).map_err(io)?;
        out.write_all(&(chunk.len() as i32).to_le_bytes()).map_err(io)?;
        out.write_all(chunk).map_err(io)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(desc: &ImageDesc) -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..desc.width * desc.height * desc.channels {
            // runs (for RLE), ramps and noise
            let v = if i % 97 < 40 { 7 } else { i.wrapping_mul(2654435761) >> 20 };
            match desc.sample {
                Sample::F16 => out.extend_from_slice(&(v as u16 & 0x7BFF).to_le_bytes()),
                Sample::F32 => out.extend_from_slice(&(v as f32 * 0.25).to_le_bytes()),
                _ => out.extend_from_slice(&v.to_le_bytes()),
            }
        }
        out
    }

    #[test]
    fn round_trips() {
        for compression in [ExrCompression::None, ExrCompression::Rle, ExrCompression::Zips, ExrCompression::Zip] {
            for sample in [Sample::F16, Sample::F32, Sample::U32] {
                for channels in 1..=4 {
                    for (width, height) in [(1, 1), (7, 5), (33, 35)] {
                        let desc = ImageDesc::new(width, height, channels, sample);
                        let data = image(&desc);
                        let mut file = Vec::new();
                        encode(&mut file, &data, &desc, compression).unwrap();
                        assert_eq!(decode(&file).unwrap(), (desc, data), "{compression:?} {channels} x {sample:?} {width}x{height}");
                    }
                }
            }
        }
    }

    #[test]
    fn compression_shrinks_flat_images() {
        let desc = ImageDesc::new(64, 64, 4, Sample::F32);
        let data = vec![0; 64 * 64 * 16];
        let size = |c| {
            let mut file = Vec::new();
            encode(&mut file, &data, &desc, c).unwrap();
            file.len()
        };
        let none = size(ExrCompression::None);
        assert!(none > data.len());
        for c in [ExrCompression::Rle, ExrCompression::Zips, ExrCompression::Zip] {
            assert!(size(c) < none / 8, "{c:?}");
        }
    }

    #[test]
    fn filter_round_trips() {
        for len in 0..9 {
            let raw: Vec<u8> = (0..len).map(|i| (i * 37 + 5) as u8).collect();
            assert_eq!(unfilter(filter(&raw)), raw);
            assert_eq!(rle_decode(&rle_encode(&raw), raw.len()).unwrap(), raw);
        }
        let runs = [vec![3; 300], vec![1, 2, 2, 2, 2, 3, 3, 4, 4, 4], (0..=255).collect::<Vec<u8>>()].concat();
        assert_eq!(rle_decode(&rle_encode(&runs), runs.len()).unwrap(), runs);
    }

    #[test]
    fn refused_inputs() {
        let refuse = |channels, sample| {
            let desc = ImageDesc::new(2, 2, channels, sample);
            let data = vec![0; desc.packed_pitch() as usize * 2];
            assert!(matches!(encode(&mut Vec::new(), &data, &desc, ExrCompression::Zip), Err(Error::Value(_))), "{channels} x {sample:?}");
        };
        refuse(5, Sample::F32);
        refuse(3, Sample::U8);
        refuse(1, Sample::U16);
    }

    /// A file like `encode`'s with one header byte patched.
    fn patched(find: &[u8], at: usize, value: u8) -> Vec<u8> {
        let desc = ImageDesc::new(4, 4, 3, Sample::F16);
        let mut file = Vec::new();
        encode(&mut file, &image(&desc), &desc, ExrCompression::Zip).unwrap();
        let pos = file.windows(find.len()).position(|w| w == find).unwrap();
        file[pos + find.len() + at] = value;
        file
    }

    fn message(file: &[u8]) -> String {
        match decode(file) {
            Err(Error::Value(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn unsupported_files_say_why() {
        // the compression attribute's value follows its 4-byte size
        assert!(message(&patched(b"compression\0compression\0", 4, 4)).contains("PIZ"));
        assert!(message(&patched(b"lineOrder\0lineOrder\0", 4, 2)).contains("random line order"));
        // the version field's flag byte
        let mut tiled = patched(b"compression\0compression\0", 4, 3);
        tiled[5] = 0x02;
        assert!(message(&tiled).contains("tiled"));
        let mut multi = tiled.clone();
        multi[5] = 0x10;
        assert!(message(&multi).contains("multi-part"));
        // a channel sampled 2x1: the x sampling follows name, type and 4 bytes
        assert!(message(&patched(b"chlist\0", 4 + 2 + 4 + 4, 2)).contains("subsampled"));
        // the second channel as FLOAT among HALFs
        assert!(message(&patched(b"chlist\0", 4 + 18 + 2, 2)).contains("different types"));
    }

    #[test]
    fn data_windows_and_line_orders() {
        let desc = ImageDesc::new(5, 3, 3, Sample::F32);
        let data = image(&desc);
        let mut file = Vec::new();
        encode(&mut file, &data, &desc, ExrCompression::None).unwrap();
        // the window moved to (10, 20): its corners, and every chunk's scanline number
        let window = file.windows(17).position(|w| w == b"dataWindow\0box2i\0").unwrap() + 17 + 4;
        let moved: Vec<u8> = [10i32, 20, 14, 22].iter().flat_map(|v| v.to_le_bytes()).collect();
        file[window..window + 16].copy_from_slice(&moved);
        let header_end = file.windows(22).position(|w| w == b"screenWindowWidth\0floa").unwrap() + 24 + 4 + 4 + 1;
        let chunk = 8 + 5 * 3 * 4;
        for i in 0..3 {
            let at = header_end + 3 * 8 + i * chunk;
            assert_eq!(file[at..at + 4], (i as i32).to_le_bytes());
            file[at..at + 4].copy_from_slice(&(20 + i as i32).to_le_bytes());
        }
        assert_eq!(decode(&file).unwrap(), (desc, data.clone()));
        // decreasing line order: the chunks are stored last scanline first, the table still
        // lists them from the first
        let line_order = file.windows(20).position(|w| w == b"lineOrder\0lineOrder\0").unwrap() + 20 + 4;
        file[line_order] = 1;
        let chunks: Vec<Vec<u8>> = (0..3).map(|i| file[header_end + 24 + i * chunk..header_end + 24 + (i + 1) * chunk].to_vec()).collect();
        for (slot, i) in [2usize, 1, 0].into_iter().enumerate() {
            let at = header_end + 24 + slot * chunk;
            file[at..at + chunk].copy_from_slice(&chunks[i]);
            file[header_end + i * 8..header_end + i * 8 + 8].copy_from_slice(&(at as u64).to_le_bytes());
        }
        assert_eq!(decode(&file).unwrap(), (desc, data));
    }

    #[test]
    fn damaged_files_are_errors() {
        let desc = ImageDesc::new(9, 20, 4, Sample::F32);
        let data = image(&desc);
        for compression in [ExrCompression::None, ExrCompression::Rle, ExrCompression::Zip] {
            let mut file = Vec::new();
            encode(&mut file, &data, &desc, compression).unwrap();
            for cut in [3, 9, file.len() / 4, file.len() / 2, file.len() * 3 / 4, file.len() - 1] {
                assert!(matches!(decode(&file[..cut]), Err(Error::Value(_))), "{compression:?} cut at {cut}");
            }
            // every header and table byte flipped: an error or an image, never a panic
            for i in 0..file.len().min(700) {
                let mut damaged = file.clone();
                damaged[i] ^= 0xFF;
                let _ = decode(&damaged);
            }
        }
    }

    #[test]
    fn huge_claims_do_not_allocate() {
        // a 2^31-1 square image in a few bytes
        let desc = ImageDesc::new(2, 2, 1, Sample::F16);
        let mut file = Vec::new();
        encode(&mut file, &[0; 8], &desc, ExrCompression::Zip).unwrap();
        let pos = file.windows(17).position(|w| w == b"dataWindow\0box2i\0").unwrap() + 17 + 4;
        file[pos + 8..pos + 16].copy_from_slice(&[0xFE, 0xFF, 0xFF, 0x7F, 0xFE, 0xFF, 0xFF, 0x7F]);
        assert!(matches!(decode(&file), Err(Error::Value(_))));
        // wide but one chunk tall: the chunk cannot hold that row
        file[pos + 8..pos + 16].copy_from_slice(&[0xFE, 0xFF, 0xFF, 0x7F, 0x01, 0, 0, 0]);
        assert!(matches!(decode(&file), Err(Error::Value(_))));
    }
}
