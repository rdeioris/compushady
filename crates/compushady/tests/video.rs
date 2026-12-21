//! H.264 video encoding on every backend that has it (Vulkan Video, D3D12 Video Encode): the
//! Annex B structure, the IDR cadence and `request_idr`, size checks, and (where `ffmpeg` is on
//! the PATH) a clean decode.

use compushady::*;

/// The devices to try, with the video queue requested (Vulkan opens it only on request), one
/// at a time: on NVIDIA (610) a D3D12 device loses video encode once another D3D12 device for
/// the same adapter is created after it.
fn video_devices() -> impl Iterator<Item = Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available()
        .into_iter()
        .filter(move |b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::pick_best(Device::discover_with(b, BackendOptions { video: true, ..Default::default() }).ok()?).ok())
}

/// An encoder of `desc` on `device`, or `None` (said) where the device has none.
fn encoder(device: &Device, desc: VideoEncoderDesc) -> Option<VideoEncoder> {
    match device.create_video_encoder(desc) {
        Ok(e) => Some(e),
        Err(Error::Unsupported(why)) => {
            println!("skipped: {:?} {}: {why}", device.backend(), device.info().name);
            None
        }
        Err(e) => panic!("{:?}: {e}", device.backend()),
    }
}

/// The NAL unit types of an Annex B stream.
fn nal_types(data: &[u8]) -> Vec<u8> {
    let mut types = Vec::new();
    let mut i = 0;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            types.push(data[i + 3] & 31);
            i += 3;
        } else {
            i += 1;
        }
    }
    types
}

/// An NV12 texture holding a gradient that moves with `frame`, uploaded plane by plane.
struct Picture {
    nv12: Texture,
    y: Buffer,
    uv: Buffer,
    w: u32,
    h: u32,
}

fn staging(device: &Device, t: &Texture, plane: Plane) -> Buffer {
    let l = t.plane_layout(0, plane).unwrap();
    device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap()
}

impl Picture {
    fn new(device: &Device, w: u32, h: u32) -> Self {
        let nv12 = device.create_texture(TextureDesc::d2(w, h, Format::NV12)).unwrap();
        let (y, uv) = (staging(device, &nv12, Plane::Y), staging(device, &nv12, Plane::Uv));
        Self { nv12, y, uv, w, h }
    }

    fn draw(&self, frame: u32) {
        let (w, h) = (self.w, self.h);
        let y: Vec<u8> = (0..h).flat_map(|r| (0..w).map(move |c| (16 + (c + r + frame * 8) % 220) as u8)).collect();
        let uv: Vec<u8> = (0..h / 2).flat_map(|r| (0..w / 2).flat_map(move |c| [(64 + (c + frame) % 128) as u8, (64 + (r * 2) % 128) as u8])).collect();
        for (buffer, plane, data) in [(&self.y, Plane::Y, &y), (&self.uv, Plane::Uv, &uv)] {
            let l = self.nv12.plane_layout(0, plane).unwrap();
            buffer.upload2d(data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
        }
        self.y.copy_to(&self.nv12, &CopyRegion { dst_plane: Plane::Y, ..Default::default() }).unwrap();
        self.uv.copy_to(&self.nv12, &CopyRegion { dst_plane: Plane::Uv, ..Default::default() }).unwrap();
    }
}

/// Decode `stream` with ffmpeg when it is on the PATH: no errors, `frames` frames of `w`x`h`.
fn ffmpeg_decodes(stream: &[u8], w: u32, h: u32, frames: usize, name: &str) {
    let path = std::env::temp_dir().join(format!("compushady_video_{name}_{}.h264", std::process::id()));
    std::fs::write(&path, stream).unwrap();
    let out = std::process::Command::new("ffmpeg").args(["-hide_banner", "-v", "error", "-i"]).arg(&path).args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]).output();
    let _ = std::fs::remove_file(&path);
    let Ok(out) = out else {
        println!("no ffmpeg: decode not checked");
        return;
    };
    assert!(out.status.success() && out.stderr.is_empty(), "{name}: ffmpeg: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout.len(), (w * h * 3 / 2) as usize * frames, "{name}: decoded size");
}

#[test]
fn video_encode_idr_cadence_and_request() {
    for device in video_devices() {
        let (w, h) = (322, 240); // not a multiple of 16 wide: the SPS crops
        let Some(enc) = encoder(&device, VideoEncoderDesc { width: w, height: h, fps: 30, bitrate: 2_000_000, gop: 5, ..Default::default() }) else { continue };
        let name = format!("{:?}", device.backend());
        let picture = Picture::new(&device, w, h);
        let mut stream = Vec::new();
        let mut idr = Vec::new();
        for f in 0..12 {
            picture.draw(f);
            if f == 7 {
                enc.request_idr();
            }
            let au = enc.encode(&picture.nv12).unwrap();
            let types = nal_types(&au);
            let slices: Vec<u8> = types.iter().copied().filter(|t| *t == 1 || *t == 5).collect();
            assert!(!slices.is_empty() && slices.iter().all(|t| *t == slices[0]), "{name} frame {f}: {types:?}");
            if slices[0] == 5 {
                let sps = types.iter().position(|t| *t == 7);
                let pps = types.iter().position(|t| *t == 8);
                let first_slice = types.iter().position(|t| *t == 5);
                assert!(sps < pps && pps < first_slice && sps.is_some(), "{name} frame {f}: SPS, PPS, then the IDR slice: {types:?}");
                idr.push(f);
            } else {
                assert!(!types.contains(&7) && !types.contains(&8), "{name} frame {f}: no parameter sets before a P frame: {types:?}");
            }
            stream.extend_from_slice(&au);
        }
        // Every 5 frames, and on request (which restarts the count).
        assert_eq!(idr, [0, 5, 7], "{name}");
        ffmpeg_decodes(&stream, w, h, 12, &name);
    }
}

/// Several encoders at once, each from its own thread (Vulkan spreads them over its encode
/// queues), of two sizes, some made after others are gone: every stream is whole.
#[test]
fn video_encode_many_at_once() {
    for device in video_devices() {
        let name = format!("{:?}", device.backend());
        for round in 0..2 {
            // Opened one by one: a GPU may allow only a few sessions.
            let mut encoders = Vec::new();
            for i in 0..7u32 {
                let (w, h) = if i % 2 == 0 { (320, 240) } else { (640, 368) };
                match device.create_video_encoder(VideoEncoderDesc { width: w, height: h, fps: 30, bitrate: 2_000_000, gop: 5, ..Default::default() }) {
                    Ok(e) => encoders.push((e, Picture::new(&device, w, h), w, h)),
                    Err(e) => {
                        println!("{name}: {i} encoders: {e}");
                        break;
                    }
                }
            }
            let streams: Vec<(Vec<u8>, u32, u32)> = std::thread::scope(|s| {
                let threads: Vec<_> = encoders
                    .iter()
                    .map(|(enc, picture, w, h)| {
                        s.spawn(move || {
                            let mut stream = Vec::new();
                            for f in 0..12 {
                                picture.draw(f);
                                let au = enc.encode(&picture.nv12).unwrap();
                                assert_eq!(nal_types(&au).contains(&5), f % 5 == 0, "frame {f}: an IDR every 5 frames");
                                stream.extend_from_slice(&au);
                            }
                            (stream, *w, *h)
                        })
                    })
                    .collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            for (i, (stream, w, h)) in streams.iter().enumerate() {
                ffmpeg_decodes(stream, *w, *h, 12, &format!("{name}_round{round}_encoder{i}"));
            }
        }
    }
}

#[test]
fn video_encode_checks_sizes() {
    for device in video_devices() {
        let Some(enc) = encoder(&device, VideoEncoderDesc { width: 320, height: 240, ..Default::default() }) else { continue };
        let wrong = device.create_texture(TextureDesc::d2(320, 256, Format::NV12)).unwrap();
        assert!(matches!(enc.encode(&wrong), Err(Error::Value(_))), "{:?}", device.backend());
        // Odd sizes are refused by the core; tiny ones by the encoder, or encoded.
        assert!(matches!(device.create_video_encoder(VideoEncoderDesc { width: 321, height: 240, ..Default::default() }), Err(Error::Value(_))));
        // H.264 is the one codec encoded.
        assert!(matches!(device.create_video_encoder(VideoEncoderDesc { codec: VideoCodec::H265, width: 320, height: 240, ..Default::default() }), Err(Error::Unsupported(_))));
        match device.create_video_encoder(VideoEncoderDesc { width: 16, height: 16, ..Default::default() }) {
            Ok(_) | Err(Error::Unsupported(_)) => {}
            Err(e) => panic!("{:?}: {e}", device.backend()),
        }
    }
}
