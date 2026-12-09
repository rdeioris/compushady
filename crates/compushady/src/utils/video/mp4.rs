use super::annexb::{nal_type, nal_units};
use crate::{Error, Result, VideoEncoderDesc};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// Writes H.264 access units into an MP4 file: `ftyp`, `mdat` (64-bit size), then `moov` at
/// `finish`. Frame n is shown at n / fps.
pub struct Mp4Writer<W: Write + Seek> {
    out: Option<W>,
    /// Names the file in write errors: the path, or "MP4" for a writer of your own.
    label: String,
    width: u32,
    height: u32,
    fps: u32,
    /// Where `mdat` starts, and the end of the data written so far.
    mdat: u64,
    pos: u64,
    sizes: Vec<u32>,
    offsets: Vec<u64>,
    /// 1-based numbers of the IDR samples.
    sync: Vec<u32>,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
}

fn io_err(label: &str, e: std::io::Error) -> Error {
    Error::Io(format!("{label}: {e}"))
}

impl Mp4Writer<BufWriter<File>> {
    /// Create `path` and write the MP4 header; write errors name the path.
    pub fn create(path: impl AsRef<Path>, desc: &VideoEncoderDesc) -> Result<Self> {
        let path = path.as_ref();
        let file = File::create(path).map_err(|e| crate::utils::io(path, e))?;
        Mp4Writer::with_label(BufWriter::new(file), desc, path.display().to_string())
    }
}

impl<W: Write + Seek> Mp4Writer<W> {
    /// Uses `desc.width`, `desc.height` and `desc.fps`.
    pub fn new(out: W, desc: &VideoEncoderDesc) -> Result<Self> {
        Self::with_label(out, desc, "MP4".to_string())
    }

    fn with_label(mut out: W, desc: &VideoEncoderDesc, label: String) -> Result<Self> {
        if desc.width == 0 || desc.height == 0 || desc.fps == 0 || desc.width > u16::MAX as u32 || desc.height > u16::MAX as u32 {
            return Err(Error::Value(format!("MP4 needs a size of 1 to 65535 and a non zero fps, not {}x{} at {}", desc.width, desc.height, desc.fps)));
        }
        let base = out.stream_position().map_err(|e| io_err(&label, e))?;
        let mut head = Vec::with_capacity(48);
        head.extend(bx(b"ftyp", [&b"isom"[..], &0x200u32.to_be_bytes(), b"isom", b"iso2", b"avc1", b"mp41"].concat()));
        // mdat with a 64-bit size, patched by finish.
        head.extend(1u32.to_be_bytes());
        head.extend(b"mdat");
        head.extend(0u64.to_be_bytes());
        out.write_all(&head).map_err(|e| io_err(&label, e))?;
        Ok(Self { out: Some(out), label, width: desc.width, height: desc.height, fps: desc.fps, mdat: base + 32, pos: base + 48, sizes: Vec::new(), offsets: Vec::new(), sync: Vec::new(), sps: None, pps: None })
    }

    /// Frames written so far.
    pub fn frames(&self) -> u64 {
        self.sizes.len() as u64
    }

    /// One access unit as `VideoEncoder::encode` returns it (Annex B).
    pub fn write_frame(&mut self, access_unit: &[u8]) -> Result<()> {
        let out = self.out.as_mut().ok_or_else(|| Error::Value("the MP4 writer is finished".into()))?;
        let units = nal_units(access_unit);
        if units.is_empty() {
            return Err(Error::Value("empty access unit (no Annex B start code)".into()));
        }
        let (mut sps, mut pps, mut idr) = (None, None, false);
        let mut sample = Vec::with_capacity(access_unit.len());
        for u in units {
            match nal_type(u) {
                7 => sps = Some(u),
                8 => pps = Some(u),
                9 => {}
                t => {
                    idr |= t == 5;
                    sample.extend((u.len() as u32).to_be_bytes());
                    sample.extend_from_slice(u);
                }
            }
        }
        // avcC copies profile, compatibility and level from bytes 1..4 of the SPS.
        if sps.is_some_and(|s| s.len() < 4) {
            return Err(Error::Value("the SPS is too short".into()));
        }
        for (have, new, what) in [(&self.sps, sps, "SPS"), (&self.pps, pps, "PPS")] {
            if let (Some(h), Some(n)) = (have, new) {
                if h.as_slice() != n {
                    return Err(Error::Value(format!("the {what} changed mid-stream: one MP4 holds one stream configuration")));
                }
            }
        }
        if self.sizes.is_empty() && (sps.is_none() || pps.is_none() || !idr) {
            return Err(Error::Value("the first frame must carry an SPS, a PPS and an IDR slice".into()));
        }
        if sample.is_empty() {
            return Err(Error::Value("access unit without a slice".into()));
        }
        let size = u32::try_from(sample.len()).map_err(|_| Error::Value("frame larger than 4 GB".into()))?;
        out.write_all(&sample).map_err(|e| io_err(&self.label, e))?;
        if self.sps.is_none() {
            self.sps = sps.map(<[u8]>::to_vec);
            self.pps = pps.map(<[u8]>::to_vec);
        }
        self.offsets.push(self.pos);
        self.sizes.push(size);
        if idr {
            self.sync.push(self.sizes.len() as u32);
        }
        self.pos += size as u64;
        Ok(())
    }

    /// Write the index (`moov`). The file plays only after this.
    pub fn finish(mut self) -> Result<W> {
        self.finish_inner()?;
        Ok(self.out.take().expect("finished once"))
    }

    fn finish_inner(&mut self) -> Result<()> {
        let (Some(sps), Some(pps)) = (self.sps.clone(), self.pps.clone()) else {
            return Err(Error::Value("no frames written".into()));
        };
        let moov = self.moov(&sps, &pps);
        let (mdat, pos) = (self.mdat, self.pos);
        let label = &self.label;
        let out = self.out.as_mut().ok_or_else(|| Error::Value("the MP4 writer is finished".into()))?;
        out.seek(SeekFrom::Start(mdat + 8)).map_err(|e| io_err(label, e))?;
        out.write_all(&(pos - mdat).to_be_bytes()).map_err(|e| io_err(label, e))?;
        out.seek(SeekFrom::Start(pos)).map_err(|e| io_err(label, e))?;
        out.write_all(&moov).map_err(|e| io_err(label, e))?;
        out.flush().map_err(|e| io_err(label, e))
    }

    fn moov(&self, sps: &[u8], pps: &[u8]) -> Vec<u8> {
        let n = self.sizes.len() as u32;
        let matrix: Vec<u8> = [0x10000u32, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000].iter().flat_map(|v| v.to_be_bytes()).collect();
        let mvhd = full(b"mvhd", 0, 0, cat(&[&u32s(&[0, 0, self.fps, n, 0x10000]), &[0x01, 0x00, 0, 0], &[0; 8], &matrix, &[0; 24], &u32s(&[2])]));
        let tkhd = full(b"tkhd", 0, 3, cat(&[&u32s(&[0, 0, 1, 0, n]), &[0; 8], &[0; 8], &matrix, &u32s(&[self.width << 16, self.height << 16])]));
        let mdhd = full(b"mdhd", 0, 0, cat(&[&u32s(&[0, 0, self.fps, n]), &[0x55, 0xc4, 0, 0]]));
        let hdlr = full(b"hdlr", 0, 0, cat(&[&[0; 4], b"vide", &[0; 12], b"VideoHandler\0"]));
        let vmhd = full(b"vmhd", 0, 1, vec![0; 8]);
        let dinf = bx(b"dinf", full(b"dref", 0, 0, cat(&[&u32s(&[1]), &full(b"url ", 0, 1, Vec::new())])));
        let avcc = bx(b"avcC", cat(&[&[1, sps[1], sps[2], sps[3], 0xff, 0xe1], &(sps.len() as u16).to_be_bytes(), sps, &[1], &(pps.len() as u16).to_be_bytes(), pps]));
        let avc1 = bx(b"avc1", cat(&[&[0; 6], &[0, 1], &[0; 16], &(self.width as u16).to_be_bytes(), &(self.height as u16).to_be_bytes(), &u32s(&[0x0048_0000, 0x0048_0000, 0]), &[0, 1], &[0; 32], &[0, 0x18, 0xff, 0xff], &avcc]));
        let stsd = full(b"stsd", 0, 0, cat(&[&u32s(&[1]), &avc1]));
        let stts = full(b"stts", 0, 0, u32s(&[1, n, 1]));
        let stss = full(b"stss", 0, 0, cat(&[&u32s(&[self.sync.len() as u32]), &u32s(&self.sync)]));
        let stsc = full(b"stsc", 0, 0, u32s(&[1, 1, 1, 1]));
        let stsz = full(b"stsz", 0, 0, cat(&[&u32s(&[0, n]), &u32s(&self.sizes)]));
        let chunks = if self.offsets.iter().any(|o| *o > u32::MAX as u64) {
            full(b"co64", 0, 0, cat(&[&u32s(&[n]), &self.offsets.iter().flat_map(|o| o.to_be_bytes()).collect::<Vec<u8>>()]))
        } else {
            full(b"stco", 0, 0, cat(&[&u32s(&[n]), &u32s(&self.offsets.iter().map(|o| *o as u32).collect::<Vec<u32>>())]))
        };
        let stbl = bx(b"stbl", cat(&[&stsd, &stts, &stss, &stsc, &stsz, &chunks]));
        let minf = bx(b"minf", cat(&[&vmhd, &dinf, &stbl]));
        let mdia = bx(b"mdia", cat(&[&mdhd, &hdlr, &minf]));
        let trak = bx(b"trak", cat(&[&tkhd, &mdia]));
        bx(b"moov", cat(&[&mvhd, &trak]))
    }
}

impl<W: Write + Seek> Drop for Mp4Writer<W> {
    /// Finishes a writer that was not finished; errors are lost (call `finish` to see them).
    fn drop(&mut self) {
        if self.out.is_some() {
            let _ = self.finish_inner();
        }
    }
}

fn bx(kind: &[u8; 4], body: Vec<u8>) -> Vec<u8> {
    cat(&[&(body.len() as u32 + 8).to_be_bytes(), kind, &body])
}

fn full(kind: &[u8; 4], version: u8, flags: u32, body: Vec<u8>) -> Vec<u8> {
    let vf = (version as u32) << 24 | flags;
    bx(kind, cat(&[&vf.to_be_bytes(), &body]))
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const SPS: &[u8] = &[0x67, 0x64, 0x00, 0x1f, 0xac, 0xd9, 0x40];
    const PPS: &[u8] = &[0x68, 0xeb, 0xe3, 0xcb];
    const IDR: &[u8] = &[0x65, 0x88, 0x84, 0x00, 0x33];
    const P: &[u8] = &[0x41, 0x9a, 0x02];

    fn au(units: &[&[u8]]) -> Vec<u8> {
        units.iter().flat_map(|u| [0, 0, 0, 1].iter().chain(u.iter()).copied()).collect()
    }

    fn desc() -> crate::VideoEncoderDesc {
        crate::VideoEncoderDesc { width: 256, height: 128, fps: 25, ..Default::default() }
    }

    /// (type, start, end) of the boxes in `data[start..end]`.
    fn boxes(data: &[u8], mut at: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
        let mut out = Vec::new();
        while at + 8 <= end {
            let mut size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            let kind: [u8; 4] = data[at + 4..at + 8].try_into().unwrap();
            let mut header = 8;
            if size == 1 {
                size = u64::from_be_bytes(data[at + 8..at + 16].try_into().unwrap()) as usize;
                header = 16;
            }
            out.push((kind, at + header, at + size));
            at += size;
        }
        out
    }

    fn find(data: &[u8], path: &[&[u8; 4]]) -> (usize, usize) {
        let (mut start, mut end) = (0, data.len());
        for kind in path {
            let b = boxes(data, start, end).into_iter().find(|b| &b.0 == *kind).unwrap_or_else(|| panic!("no {:?}", std::str::from_utf8(*kind)));
            (start, end) = (b.1, b.2);
            // stsd and dref are full boxes with an entry count; avc1 has 78 bytes of fields.
            match *kind {
                b"stsd" | b"dref" => start += 8,
                b"avc1" => start += 78,
                _ => {}
            }
        }
        (start, end)
    }

    fn be32(d: &[u8], at: usize) -> u32 {
        u32::from_be_bytes(d[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn writes_a_seekable_mp4() {
        let mut mp4 = Mp4Writer::new(Cursor::new(Vec::new()), &desc()).unwrap();
        for i in 0..5 {
            let frame = if i % 3 == 0 { au(&[SPS, PPS, IDR]) } else { au(&[P]) };
            mp4.write_frame(&frame).unwrap();
        }
        assert_eq!(mp4.frames(), 5);
        let file = mp4.finish().unwrap().into_inner();
        let top: Vec<[u8; 4]> = boxes(&file, 0, file.len()).iter().map(|b| b.0).collect();
        assert_eq!(top, vec![*b"ftyp", *b"mdat", *b"moov"]);

        let stbl = [b"moov", b"trak", b"mdia", b"minf", b"stbl"];
        let (s, _) = find(&file, &[&stbl[..], &[b"stsz"]].concat());
        assert_eq!((be32(&file, s + 4), be32(&file, s + 8)), (0, 5));
        let sizes: Vec<u32> = (0..5).map(|i| be32(&file, s + 12 + 4 * i)).collect();
        assert_eq!(sizes, vec![9, 7, 7, 9, 7]);
        let (s, _) = find(&file, &[&stbl[..], &[b"stss"]].concat());
        assert_eq!((be32(&file, s + 4), be32(&file, s + 8), be32(&file, s + 12)), (2, 1, 4));
        let (s, _) = find(&file, &[&stbl[..], &[b"stco"]].concat());
        let first = be32(&file, s + 8) as usize;
        assert_eq!(&file[first..first + 9], &[0, 0, 0, 5, 0x65, 0x88, 0x84, 0x00, 0x33]);
        let (s, _) = find(&file, &[&stbl[..], &[b"stsd", b"avc1", b"avcC"]].concat());
        assert_eq!(&file[s..s + 6], &[1, 0x64, 0x00, 0x1f, 0xff, 0xe1]);
        let (s, _) = find(&file, &[b"moov", b"mvhd"]);
        assert_eq!((be32(&file, s + 12), be32(&file, s + 16)), (25, 5), "timescale fps, 5 frames");
    }

    #[test]
    fn refusals() {
        let mut mp4 = Mp4Writer::new(Cursor::new(Vec::new()), &desc()).unwrap();
        assert!(matches!(mp4.write_frame(&au(&[P])), Err(Error::Value(_))), "no SPS/PPS/IDR first");
        assert!(matches!(mp4.write_frame(&[]), Err(Error::Value(_))));
        assert!(matches!(mp4.write_frame(&au(&[&[0x67, 0x64], PPS, IDR])), Err(Error::Value(_))), "short SPS must not panic");
        mp4.write_frame(&au(&[SPS, PPS, IDR])).unwrap();
        let other_sps = [0x67, 0x42, 0x00, 0x1e];
        assert!(matches!(mp4.write_frame(&au(&[&other_sps, PPS, IDR])), Err(Error::Value(_))));
        assert_eq!(mp4.frames(), 1);
        let bad = crate::VideoEncoderDesc { fps: 0, ..desc() };
        assert!(matches!(Mp4Writer::new(Cursor::new(Vec::new()), &bad), Err(Error::Value(_))));
        let empty = Mp4Writer::new(Cursor::new(Vec::new()), &desc()).unwrap();
        assert!(matches!(empty.finish(), Err(Error::Value(_))));
    }

    /// Fails every write that would grow the data past `ok` bytes.
    #[derive(Debug)]
    struct Failing {
        inner: Cursor<Vec<u8>>,
        ok: usize,
    }

    impl Write for Failing {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.inner.get_ref().len() + buf.len() > self.ok {
                return Err(std::io::Error::other("disk full"));
            }
            self.inner.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Seek for Failing {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    #[test]
    fn write_errors_name_the_file() {
        let mut mp4 = Mp4Writer::new(Failing { inner: Cursor::new(Vec::new()), ok: 48 }, &desc()).unwrap();
        match mp4.write_frame(&au(&[SPS, PPS, IDR])) {
            Err(Error::Io(m)) => assert!(m.starts_with("MP4: ") && m.contains("disk full"), "{m}"),
            other => panic!("{other:?}"),
        }
        let mut mp4 = Mp4Writer::with_label(Failing { inner: Cursor::new(Vec::new()), ok: 1000 }, &desc(), "clip.mp4".into()).unwrap();
        mp4.write_frame(&au(&[SPS, PPS, IDR])).unwrap();
        mp4.out.as_mut().unwrap().ok = 0;
        match mp4.finish() {
            Err(Error::Io(m)) => assert!(m.starts_with("clip.mp4: "), "{m}"),
            other => panic!("{other:?}"),
        }
    }
}
