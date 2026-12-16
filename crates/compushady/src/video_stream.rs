//! A video stream of any codec, as the backends' decoders take it: each access unit is described
//! by the codec's parser (`h264_decode`, `h265_decode`, `av1_decode`) as the pictures to decode,
//! each into a slot no reference is in, and the slot of the one to show.
use crate::{Result, VideoCodec, VideoInfo, av1_decode, h264_decode, h265_decode};

/// A stream's decoding state.
pub enum Stream {
    H264(h264_decode::Stream),
    H265(h265_decode::Stream),
    Av1(av1_decode::Stream),
}

pub enum Picture {
    H264(h264_decode::Picture),
    H265(h265_decode::Picture),
    Av1(av1_decode::Picture),
}

impl Picture {
    pub fn slot(&self) -> usize {
        match self {
            Picture::H264(p) => p.slot,
            Picture::H265(p) => p.slot,
            Picture::Av1(p) => p.slot,
        }
    }

    /// The slots it may read.
    pub fn references(&self) -> Vec<usize> {
        match self {
            Picture::H264(p) => p.references.iter().filter_map(|r| r.slot).collect(),
            Picture::H265(p) => p.references.iter().map(|r| r.slot).collect(),
            Picture::Av1(p) => p.used(),
        }
    }

    pub fn data(&self) -> &[u8] {
        match self {
            Picture::H264(p) => &p.data,
            Picture::H265(p) => &p.data,
            Picture::Av1(p) => &p.data,
        }
    }

    pub fn coded_size(&self) -> (u32, u32) {
        match self {
            Picture::H264(p) => p.sps.coded_size(),
            Picture::H265(p) => p.sps.coded_size(),
            Picture::Av1(p) => (p.header.upscaled_width, p.header.height),
        }
    }
}

/// What an access unit decodes and shows.
pub struct Unit {
    /// In decoding order: one for H.264 and H.265; any number for AV1, whose units can decode
    /// pictures shown later and show one decoded before.
    pub pictures: Vec<Picture>,
    /// The slot of the picture to show.
    pub show: usize,
    /// The left and top of the part of it that is shown.
    pub origin: (u32, u32),
    /// Decoding can start here.
    pub key: bool,
    pub order: i64,
    pub info: VideoInfo,
    /// AV1's pictures are in `pictures`, and what else the unit says is here.
    av1: Option<av1_decode::Unit>,
}

impl Stream {
    pub fn new(codec: VideoCodec) -> Self {
        match codec {
            VideoCodec::H264 => Stream::H264(Default::default()),
            VideoCodec::H265 => Stream::H265(Default::default()),
            VideoCodec::Av1 => Stream::Av1(Default::default()),
        }
    }

    /// Changes with the parameter sets.
    pub fn version(&self) -> u64 {
        match self {
            Stream::H264(s) => s.version(),
            Stream::H265(s) => s.version(),
            Stream::Av1(s) => s.version(),
        }
    }

    /// Read an access unit. The stream moves on only with [`Stream::decoded`].
    pub fn unit(&mut self, data: &[u8]) -> Result<Unit> {
        Ok(match self {
            Stream::H264(s) => {
                let p = s.picture(data)?;
                Unit { show: p.slot, origin: (p.sps.crop[0], p.sps.crop[2]), key: p.idr, order: p.order, info: p.sps.info(), pictures: vec![Picture::H264(p)], av1: None }
            }
            Stream::H265(s) => {
                let p = s.picture(data)?;
                Unit { show: p.slot, origin: (p.sps.crop[0], p.sps.crop[2]), key: p.irap, order: p.order, info: p.sps.info(), pictures: vec![Picture::H265(p)], av1: None }
            }
            Stream::Av1(s) => {
                let mut u = s.unit(data)?;
                let pictures = std::mem::take(&mut u.pictures).into_iter().map(Picture::Av1).collect();
                Unit { show: u.show, origin: (0, 0), key: u.key, order: u.order, info: u.info, pictures, av1: Some(u) }
            }
        })
    }

    /// `unit` was decoded: the next one follows it.
    pub fn decoded(&mut self, mut unit: Unit) {
        match (self, unit.pictures.pop(), unit.av1) {
            (Stream::H264(s), Some(Picture::H264(p)), _) => s.decoded(p),
            (Stream::H265(s), Some(Picture::H265(p)), _) => s.decoded(p),
            (Stream::Av1(s), _, Some(u)) => s.decoded(u),
            _ => {}
        }
    }
}

pub(crate) fn stream_info(codec: VideoCodec, data: &[u8]) -> Result<VideoInfo> {
    match codec {
        VideoCodec::H264 => h264_decode::stream_info(data),
        VideoCodec::H265 => h265_decode::stream_info(data),
        VideoCodec::Av1 => av1_decode::stream_info(data),
    }
}

pub(crate) fn access_units(codec: VideoCodec, stream: &[u8]) -> Vec<&[u8]> {
    match codec {
        VideoCodec::H264 => h264_decode::access_units(stream),
        VideoCodec::H265 => h265_decode::access_units(stream),
        VideoCodec::Av1 => av1_decode::access_units(stream),
    }
}
