//! Baseline TIFF: our writer (any channel count) and a reader for strip images.

use super::{ImageDesc, Sample, TiffCompression};
use crate::{Error, Result};
use std::collections::HashMap;
use std::io::{Read, Write};

pub(super) const SHORT: u16 = 3;
pub(super) const LONG: u16 = 4;
const BYTE: u16 = 1;

/// Uncompressed bytes per strip (whole rows, at least one).
const STRIP_BYTES: usize = 64 * 1024;

/// Most bytes reserved up front when decoding; a bigger image grows as its strips arrive.
const MAX_RESERVE: usize = 64 << 20;

/// Keeps the first `left` bytes written to it and discards the rest.
struct Capped<'a> {
    out: &'a mut Vec<u8>,
    left: usize,
}

impl Write for Capped<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = buf.len().min(self.left);
        self.out.extend_from_slice(&buf[..n]);
        self.left -= n;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Entry {
    tag: u16,
    kind: u16,
    values: Vec<u32>,
}

impl Entry {
    fn short(tag: u16, values: Vec<u32>) -> Self {
        Self { tag, kind: SHORT, values }
    }
    fn long(tag: u16, values: Vec<u32>) -> Self {
        Self { tag, kind: LONG, values }
    }
    fn bytes(&self) -> Vec<u8> {
        if self.kind == SHORT {
            self.values.iter().flat_map(|v| (*v as u16).to_le_bytes()).collect()
        } else {
            self.values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
    }
}

fn too_large() -> Error {
    Error::Value("image too large for TIFF (offsets past 4 GB)".into())
}

fn compress(chunk: &[u8], compression: TiffCompression) -> Result<Vec<u8>> {
    match compression {
        TiffCompression::None => Ok(chunk.to_vec()),
        TiffCompression::Deflate => {
            let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            z.write_all(chunk).and_then(|_| z.finish()).map_err(|e| Error::Value(format!("TIFF Deflate: {e}")))
        }
        TiffCompression::Lzw => weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8).encode(chunk).map_err(|e| Error::Value(format!("TIFF LZW: {e}"))),
    }
}

/// Write `packed` (tightly packed rows, little-endian samples) as a little-endian TIFF:
/// header, strips, the IFD, then the IFD values that do not fit in 4 bytes.
pub(crate) fn encode(out: &mut dyn Write, packed: &[u8], desc: &ImageDesc, compression: TiffCompression) -> Result<()> {
    let n = desc.channels;
    if n > u16::MAX as u32 {
        return Err(Error::Value(format!("TIFF takes at most 65535 channels, not {n}")));
    }
    let row = desc.packed_pitch() as usize;
    let rows_per_strip = (STRIP_BYTES / row).max(1);
    let strips = packed.chunks(row * rows_per_strip).map(|c| compress(c, compression)).collect::<Result<Vec<_>>>()?;

    let mut offsets = Vec::with_capacity(strips.len());
    let mut pos: u64 = 8;
    for s in &strips {
        offsets.push(u32::try_from(pos).map_err(|_| too_large())?);
        pos += s.len() as u64 + (s.len() as u64 & 1);
    }
    let colour = if n >= 3 { 3 } else { 1 };
    let extra: Vec<u32> = (colour..n).map(|i| if (n == 2 || n == 4) && i == n - 1 { 2 } else { 0 }).collect();
    let mut entries = vec![
        Entry::long(256, vec![desc.width]),
        Entry::long(257, vec![desc.height]),
        Entry::short(258, vec![desc.sample.size() * 8; n as usize]),
        Entry::short(259, vec![match compression { TiffCompression::None => 1, TiffCompression::Lzw => 5, TiffCompression::Deflate => 8 }]),
        Entry::short(262, vec![if colour == 3 { 2 } else { 1 }]),
        Entry::long(273, offsets),
        Entry::short(277, vec![n]),
        Entry::long(278, vec![rows_per_strip as u32]),
        Entry::long(279, strips.iter().map(|s| s.len() as u32).collect()),
        Entry::short(284, vec![1]),
    ];
    if !extra.is_empty() {
        entries.push(Entry::short(338, extra));
    }
    entries.push(Entry::short(339, vec![if desc.sample.is_float() { 3 } else { 1 }; n as usize]));

    let ifd = pos;
    let mut data_pos = ifd + 2 + 12 * entries.len() as u64 + 4;
    let values: Vec<Vec<u8>> = entries.iter().map(Entry::bytes).collect();
    let end = data_pos + values.iter().filter(|v| v.len() > 4).map(|v| v.len() as u64 + (v.len() as u64 & 1)).sum::<u64>();
    if end > u32::MAX as u64 {
        return Err(too_large());
    }

    let w = |out: &mut dyn Write, b: &[u8]| out.write_all(b).map_err(|e| Error::Io(format!("TIFF: {e}")));
    w(out, b"II*\0")?;
    w(out, &(ifd as u32).to_le_bytes())?;
    for s in &strips {
        w(out, s)?;
        if s.len() & 1 == 1 {
            w(out, &[0])?;
        }
    }
    w(out, &(entries.len() as u16).to_le_bytes())?;
    for (e, v) in entries.iter().zip(&values) {
        w(out, &e.tag.to_le_bytes())?;
        w(out, &e.kind.to_le_bytes())?;
        w(out, &(e.values.len() as u32).to_le_bytes())?;
        if v.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..v.len()].copy_from_slice(v);
            w(out, &inline)?;
        } else {
            w(out, &(data_pos as u32).to_le_bytes())?;
            data_pos += v.len() as u64 + (v.len() as u64 & 1);
        }
    }
    w(out, &0u32.to_le_bytes())?;
    for v in values.iter().filter(|v| v.len() > 4) {
        w(out, v)?;
        if v.len() & 1 == 1 {
            w(out, &[0])?;
        }
    }
    Ok(())
}

struct Reader<'a> {
    data: &'a [u8],
    be: bool,
}

impl Reader<'_> {
    fn bytes(&self, at: usize, n: usize) -> Result<&[u8]> {
        self.data.get(at..at.checked_add(n).ok_or_else(truncated)?).ok_or_else(truncated)
    }
    fn u16(&self, at: usize) -> Result<u16> {
        let b: [u8; 2] = self.bytes(at, 2)?.try_into().unwrap();
        Ok(if self.be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }
    fn u32(&self, at: usize) -> Result<u32> {
        let b: [u8; 4] = self.bytes(at, 4)?.try_into().unwrap();
        Ok(if self.be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }
    /// The first IFD: tag -> values (BYTE, SHORT and LONG; other types are skipped).
    fn ifd(&self) -> Result<HashMap<u16, Vec<u32>>> {
        let at = self.u32(4)? as usize;
        let count = self.u16(at)? as usize;
        let mut tags = HashMap::new();
        for i in 0..count {
            let e = at + 2 + 12 * i;
            let (tag, kind, n) = (self.u16(e)?, self.u16(e + 2)?, self.u32(e + 4)? as usize);
            let size = match kind { BYTE => 1, SHORT => 2, LONG => 4, _ => continue };
            let base = if n * size <= 4 { e + 8 } else { self.u32(e + 8)? as usize };
            let values = (0..n)
                .map(|j| match size { 1 => self.bytes(base + j, 1).map(|b| b[0] as u32), 2 => self.u16(base + 2 * j).map(u32::from), _ => self.u32(base + 4 * j) })
                .collect::<Result<Vec<u32>>>()?;
            tags.insert(tag, values);
        }
        Ok(tags)
    }
}

fn truncated() -> Error {
    Error::Value("TIFF: truncated file".into())
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("TIFF: {what}"))
}

/// One value of a tag that must hold the same value for every sample (or a single value).
fn uniform(tags: &HashMap<u16, Vec<u32>>, tag: u16, default: u32, what: &str) -> Result<u32> {
    match tags.get(&tag) {
        None => Ok(default),
        Some(v) if v.is_empty() => Ok(default),
        Some(v) if v.iter().all(|x| *x == v[0]) => Ok(v[0]),
        Some(_) => Err(unsupported(&format!("{what} differs between channels"))),
    }
}

/// Decode a baseline strip TIFF into tightly packed rows of little-endian samples.
pub(crate) fn decode(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)> {
    let be = match data.get(..4) {
        Some(b"II*\0") => false,
        Some(b"MM\0*") => true,
        Some(b"II+\0") | Some(b"MM\0+") => return Err(unsupported("BigTIFF")),
        _ => return Err(Error::Value("not a TIFF file".into())),
    };
    let r = Reader { data, be };
    let tags = r.ifd()?;
    let one = |tag: u16| tags.get(&tag).and_then(|v| v.first().copied());
    let (width, height) = (one(256).ok_or_else(truncated)?, one(257).ok_or_else(truncated)?);
    if tags.contains_key(&322) {
        return Err(unsupported("tiled images"));
    }
    if one(284).unwrap_or(1) != 1 {
        return Err(unsupported("planar (separate) channels"));
    }
    match one(262).unwrap_or(1) {
        1 | 2 => {}
        p => return Err(unsupported(&format!("photometric interpretation {p}"))),
    }
    let channels = one(277).unwrap_or(1);
    if width == 0 || height == 0 || channels == 0 {
        return Err(Error::Value(format!("TIFF: image size {width}x{height} with {channels} channels: all must be non zero")));
    }
    let bits = uniform(&tags, 258, 1, "BitsPerSample")?;
    let sample = match (uniform(&tags, 339, 1, "SampleFormat")?, bits) {
        (1, 8) => Sample::U8,
        (1, 16) => Sample::U16,
        (1, 32) => Sample::U32,
        (3, 16) => Sample::F16,
        (3, 32) => Sample::F32,
        (f, b) => return Err(unsupported(&format!("{b}-bit samples of format {f}"))),
    };
    let predictor = one(317).unwrap_or(1);
    if predictor != 1 && (predictor != 2 || sample.is_float()) {
        return Err(unsupported(&format!("predictor {predictor} on {sample:?} samples")));
    }
    let compression = one(259).unwrap_or(1);
    let (offsets, counts) = (tags.get(&273).ok_or_else(truncated)?, tags.get(&279).ok_or_else(truncated)?);
    if offsets.len() != counts.len() {
        return Err(Error::Value("TIFF: strip offsets and counts differ in number".into()));
    }
    let desc = ImageDesc::new(width, height, channels, sample);
    let too_large = || Error::Value("TIFF: image too large".into());
    let row = width as u64 * channels as u64 * sample.size() as u64;
    if row > u32::MAX as u64 {
        return Err(too_large());
    }
    let total = usize::try_from(row.checked_mul(height as u64).filter(|t| *t <= isize::MAX as u64).ok_or_else(too_large)?).map_err(|_| too_large())?;
    let row = row as usize;
    let mut pixels = Vec::with_capacity(total.min(MAX_RESERVE));
    for (o, c) in offsets.iter().zip(counts) {
        let left = total - pixels.len();
        if left == 0 {
            break;
        }
        let strip = r.bytes(*o as usize, *c as usize)?;
        match compression {
            1 => pixels.extend_from_slice(&strip[..strip.len().min(left)]),
            5 => {
                let mut sink = Capped { out: &mut pixels, left };
                let status = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8).into_stream(&mut sink).decode(strip);
                status.status.map_err(|e| Error::Value(format!("TIFF LZW: {e}")))?;
            }
            8 | 32946 => {
                flate2::read::ZlibDecoder::new(strip).take(left as u64).read_to_end(&mut pixels).map_err(|e| Error::Value(format!("TIFF Deflate: {e}")))?;
            }
            c => return Err(unsupported(&format!("compression {c}"))),
        }
    }
    if pixels.len() < total {
        return Err(truncated());
    }
    let size = sample.size() as usize;
    if be && size > 1 {
        for s in pixels.chunks_exact_mut(size) {
            s.reverse();
        }
    }
    if predictor == 2 {
        let n = channels as usize;
        for line in pixels.chunks_exact_mut(row) {
            for i in n..width as usize * n {
                match size {
                    1 => line[i] = line[i].wrapping_add(line[i - n]),
                    2 => {
                        let v = u16::from_le_bytes([line[2 * i], line[2 * i + 1]]).wrapping_add(u16::from_le_bytes([line[2 * (i - n)], line[2 * (i - n) + 1]]));
                        line[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
                    }
                    _ => {
                        let a = u32::from_le_bytes(line[4 * i..4 * i + 4].try_into().unwrap());
                        let b = u32::from_le_bytes(line[4 * (i - n)..4 * (i - n) + 4].try_into().unwrap());
                        line[4 * i..4 * i + 4].copy_from_slice(&a.wrapping_add(b).to_le_bytes());
                    }
                }
            }
        }
    }
    Ok((desc, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::image::{ImageDesc, Sample, TiffCompression};

    fn pattern(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as u8 }).collect()
    }

    fn round_trip(w: u32, h: u32, channels: u32, sample: Sample, compression: TiffCompression) {
        let desc = ImageDesc::new(w, h, channels, sample);
        let mut data = pattern(desc.packed_pitch() as usize * h as usize, channels * 31 + sample as u32);
        if sample == Sample::F32 {
            // keep NaN payloads out of the comparison: small finite floats
            for c in data.chunks_exact_mut(4) { c[3] = 0x3f; }
        }
        let mut file = Vec::new();
        encode(&mut file, &data, &desc, compression).unwrap();
        assert_eq!(&file[..4], b"II*\0");
        let (back, pixels) = decode(&file).unwrap();
        assert_eq!(back, desc, "{channels} x {sample:?} {compression:?}");
        assert_eq!(pixels, data, "{channels} x {sample:?} {compression:?}");
    }

    #[test]
    fn round_trips_every_layout() {
        for sample in [Sample::U8, Sample::U16, Sample::U32, Sample::F16, Sample::F32] {
            for channels in 1..=7 {
                for compression in [TiffCompression::None, TiffCompression::Deflate, TiffCompression::Lzw] {
                    round_trip(5, 3, channels, sample, compression);
                }
            }
        }
    }

    #[test]
    fn several_strips() {
        // 300 x 4 x 4 = 4800-byte rows: 13 rows per strip, 24 strips.
        round_trip(300, 300, 4, Sample::U32, TiffCompression::Deflate);
        round_trip(300, 300, 4, Sample::U32, TiffCompression::None);
    }

    /// The value of `tag` in the first IFD of a little-endian file we wrote (inline values).
    fn tag(file: &[u8], tag: u16) -> Option<Vec<u32>> {
        let ifd = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(file[ifd..ifd + 2].try_into().unwrap()) as usize;
        (0..count).map(|i| ifd + 2 + 12 * i).find(|&e| u16::from_le_bytes(file[e..e + 2].try_into().unwrap()) == tag).map(|e| {
            let kind = u16::from_le_bytes(file[e + 2..e + 4].try_into().unwrap());
            let n = u32::from_le_bytes(file[e + 4..e + 8].try_into().unwrap()) as usize;
            let size = if kind == SHORT { 2 } else { 4 };
            let at = if n * size <= 4 { e + 8 } else { u32::from_le_bytes(file[e + 8..e + 12].try_into().unwrap()) as usize };
            (0..n).map(|i| if size == 2 { u16::from_le_bytes(file[at + 2 * i..at + 2 * i + 2].try_into().unwrap()) as u32 } else { u32::from_le_bytes(file[at + 4 * i..at + 4 * i + 4].try_into().unwrap()) }).collect()
        })
    }

    #[test]
    fn extra_samples_and_photometric() {
        let write = |channels: u32| {
            let desc = ImageDesc::new(2, 2, channels, Sample::U8);
            let mut file = Vec::new();
            encode(&mut file, &vec![0; 4 * channels as usize], &desc, TiffCompression::None).unwrap();
            file
        };
        assert_eq!(tag(&write(1), 338), None);
        assert_eq!(tag(&write(1), 262), Some(vec![1]));
        assert_eq!(tag(&write(2), 338), Some(vec![2]));
        assert_eq!(tag(&write(3), 262), Some(vec![2]));
        assert_eq!(tag(&write(4), 338), Some(vec![2]));
        assert_eq!(tag(&write(5), 338), Some(vec![0, 0]));
        assert_eq!(tag(&write(7), 339), Some(vec![1; 7]));
    }

    /// A one-strip, uncompressed TIFF of height 1 built by hand (`be`: big-endian "MM"), with
    /// `channels` samples of `bits` bits per pixel. Values too big for an IFD entry follow the pixels.
    fn handmade(be: bool, width: u32, channels: u16, bits: u16, predictor: u16, pixels: &[u8]) -> Vec<u8> {
        let (u16b, u32b): (fn(u16) -> [u8; 2], fn(u32) -> [u8; 4]) = if be { (u16::to_be_bytes, u32::to_be_bytes) } else { (u16::to_le_bytes, u32::to_le_bytes) };
        let entries: Vec<(u16, u16, Vec<u32>)> = vec![
            (256, LONG, vec![width]), (257, LONG, vec![1]), (258, SHORT, vec![bits as u32; channels as usize]), (259, SHORT, vec![1]), (262, SHORT, vec![1]),
            (273, LONG, vec![8]), (277, SHORT, vec![channels as u32]), (279, LONG, vec![pixels.len() as u32]), (317, SHORT, vec![predictor as u32]),
        ];
        let mut f = Vec::new();
        f.extend_from_slice(if be { b"MM\0*" } else { b"II*\0" });
        f.extend_from_slice(&[0; 4]); // the IFD offset, set below
        f.extend_from_slice(pixels);
        if pixels.len() & 1 == 1 { f.push(0); }
        let ifd = f.len() as u32;
        let mut data = ifd + 2 + 12 * entries.len() as u32 + 4;
        let mut tail = Vec::new();
        f.extend_from_slice(&u16b(entries.len() as u16));
        for (t, kind, values) in &entries {
            let bytes: Vec<u8> = values.iter().flat_map(|v| if *kind == SHORT { u16b(*v as u16).to_vec() } else { u32b(*v).to_vec() }).collect();
            f.extend_from_slice(&u16b(*t));
            f.extend_from_slice(&u16b(*kind));
            f.extend_from_slice(&u32b(values.len() as u32));
            if bytes.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..bytes.len()].copy_from_slice(&bytes);
                f.extend_from_slice(&inline);
            } else {
                f.extend_from_slice(&u32b(data));
                tail.extend_from_slice(&bytes);
                if bytes.len() & 1 == 1 { tail.push(0); }
                data += bytes.len() as u32 + (bytes.len() as u32 & 1);
            }
        }
        f.extend_from_slice(&u32b(0));
        f.extend_from_slice(&tail);
        f[4..8].copy_from_slice(&u32b(ifd));
        f
    }

    /// Overwrite the inline value of LONG or SHORT `tag` in the first IFD of a little-endian file.
    fn patch(file: &mut [u8], tag: u16, value: u32) {
        let ifd = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(file[ifd..ifd + 2].try_into().unwrap()) as usize;
        let e = (0..count).map(|i| ifd + 2 + 12 * i).find(|&e| u16::from_le_bytes(file[e..e + 2].try_into().unwrap()) == tag).expect("tag");
        file[e + 8..e + 12].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn big_endian_samples_become_little_endian() {
        let file = handmade(true, 2, 1, 16, 1, &[0x01, 0x02, 0x03, 0x04]);
        let (desc, pixels) = decode(&file).unwrap();
        assert_eq!(desc, ImageDesc::new(2, 1, 1, Sample::U16));
        assert_eq!(pixels, vec![0x02, 0x01, 0x04, 0x03]);
    }

    #[test]
    fn horizontal_predictor() {
        let file = handmade(false, 4, 1, 8, 2, &[10, 1, 1, 250]);
        let (_, pixels) = decode(&file).unwrap();
        assert_eq!(pixels, vec![10, 11, 12, 6]);
    }

    #[test]
    fn horizontal_predictor_keeps_channels_apart() {
        // 3 pixels of 2 u16 channels; each sample is stored as its difference from the same
        // channel of the previous pixel, with wrapping subtraction.
        let orig: [[u16; 2]; 3] = [[1000, 60000], [1500, 100], [65535, 7]];
        let mut stored = orig;
        for p in 1..3 {
            for c in 0..2 {
                stored[p][c] = orig[p][c].wrapping_sub(orig[p - 1][c]);
            }
        }
        let bytes = |px: &[[u16; 2]; 3]| px.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect::<Vec<u8>>();
        let file = handmade(false, 3, 2, 16, 2, &bytes(&stored));
        let (desc, pixels) = decode(&file).unwrap();
        assert_eq!(desc, ImageDesc::new(3, 1, 2, Sample::U16));
        assert_eq!(pixels, bytes(&orig));
    }

    #[test]
    fn refusals() {
        assert!(matches!(decode(b"II+\0\x08\0\0\0"), Err(Error::Unsupported(_))), "BigTIFF");
        assert!(matches!(decode(b"PK\x03\x04"), Err(Error::Value(_))));
        let float_predictor = handmade(false, 1, 1, 8, 3, &[0]);
        assert!(matches!(decode(&float_predictor), Err(Error::Unsupported(_))));
    }

    #[test]
    fn truncated_files_are_errors() {
        for compression in [TiffCompression::None, TiffCompression::Deflate, TiffCompression::Lzw] {
            let desc = ImageDesc::new(5, 3, 3, Sample::U16);
            let mut file = Vec::new();
            encode(&mut file, &pattern(desc.packed_pitch() as usize * 3, 7), &desc, compression).unwrap();
            assert!(matches!(decode(&file[..file.len() / 2]), Err(Error::Value(_))), "{compression:?}");
        }
    }

    #[test]
    fn strip_offset_past_the_end_is_an_error() {
        let mut file = handmade(false, 2, 1, 8, 1, &[1, 2]);
        patch(&mut file, 273, 0xFFFF_FFF0);
        assert!(matches!(decode(&file), Err(Error::Value(_))));
    }

    #[test]
    fn zero_dimensions_are_errors() {
        assert!(matches!(decode(&handmade(false, 0, 1, 8, 2, &[])), Err(Error::Value(_))), "width 0 with predictor 2");
        let mut file = handmade(false, 2, 1, 8, 1, &[1, 2]);
        patch(&mut file, 257, 0);
        assert!(matches!(decode(&file), Err(Error::Value(_))), "height 0");
        let mut file = handmade(false, 2, 1, 8, 1, &[1, 2]);
        patch(&mut file, 277, 0);
        assert!(matches!(decode(&file), Err(Error::Value(_))), "0 channels");
    }

    #[test]
    fn huge_sizes_are_errors() {
        // a row of 2^32 bytes is past the u32 pitch
        let mut file = handmade(false, 1, 1, 16, 1, &[1, 2]);
        patch(&mut file, 256, 0x8000_0000);
        assert!(matches!(decode(&file), Err(Error::Value(_))), "row too big");
        // 4 GB rows and 4 G rows: the total is past isize::MAX
        let mut file = handmade(false, 1, 1, 8, 1, &[1]);
        patch(&mut file, 256, 0xFFFF_FFFF);
        patch(&mut file, 257, 0xFFFF_FFFF);
        assert!(matches!(decode(&file), Err(Error::Value(_))), "total too big");
        // 4 G pixels that are not in the file
        let mut file = handmade(false, 1, 1, 8, 1, &[1]);
        patch(&mut file, 257, 0xFFFF_FFFF);
        assert!(matches!(decode(&file), Err(Error::Value(_))), "pixels missing");
    }
}
