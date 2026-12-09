//! MP4 files from the H.264 access units `VideoEncoder::encode` returns.

mod annexb;
mod mp4;

pub use mp4::Mp4Writer;
