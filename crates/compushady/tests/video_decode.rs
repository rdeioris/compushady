//! H.264 video decoding on every backend that has it (Vulkan Video, D3D12 Video Decode,
//! VideoToolbox): streams made by x264 (`fixtures/video`) decode to the very frames FFmpeg gives
//! (decoding is exact by the standard), what the encoder wrote decodes to what it was given, and
//! streams that cannot decode are errors the decoder goes on from.

use compushady::*;

fn video_devices() -> impl Iterator<Item = Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(move |b| only.is_none_or(|o| o == *b))
        .filter_map(move |b| Device::pick_best(Device::discover_with(b, BackendOptions { video: true, debug, ..Default::default() }).ok()?).ok())
}

fn decoder(device: &Device, desc: VideoDecoderDesc) -> Option<VideoDecoder> {
    match device.create_video_decoder(desc) {
        Ok(d) => Some(d),
        Err(Error::Unsupported(why)) => {
            println!("skipped: {:?} {}: {why}", device.backend(), device.info().name);
            None
        }
        Err(e) => panic!("{:?}: {e}", device.backend()),
    }
}

fn decoder_for(device: &Device, stream: &[u8]) -> Option<VideoDecoder> {
    let info = VideoCodec::H264.info(stream).unwrap();
    decoder(device, VideoDecoderDesc { width: info.width, height: info.height, max_references: info.max_references, ..Default::default() })
}

/// Nothing from the debug layer (run with `COMPUSHADY_TEST_DEBUG=1`).
fn quiet(device: &Device) {
    let said = device.debug_messages();
    assert!(said.is_empty(), "{:?}: {said:#?}", device.backend());
}

/// The luma then the chroma of `t`, rows packed.
fn read(device: &Device, t: &Texture) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in [Plane::Y, Plane::Uv] {
        let l = t.plane_layout(0, plane).unwrap();
        let b = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        t.copy_to(&b, &CopyRegion { src_plane: plane, ..Default::default() }).unwrap();
        out.extend(b.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap());
    }
    out
}

/// FNV-1a, as the fixtures' hashes.
fn hash(data: &[u8]) -> String {
    format!("{:016x}", data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3)))
}

const FIXTURES: [(&str, &[u8], &str); 3] = [
    // Three slices a picture, B pictures that are references (so reference marking commands),
    // weighted prediction, four references, a cropped height, two key frames.
    ("b_pyramid", include_bytes!("fixtures/video/b_pyramid.h264"), include_str!("fixtures/video/b_pyramid.txt")),
    ("matrices", include_bytes!("fixtures/video/matrices.h264"), include_str!("fixtures/video/matrices.txt")),
    ("baseline", include_bytes!("fixtures/video/baseline.h264"), include_str!("fixtures/video/baseline.txt")),
];

#[test]
fn streams_decode_exactly() {
    for device in video_devices() {
        for (name, stream, expected) in FIXTURES {
            let Some(d) = decoder_for(&device, stream) else { break };
            let name = format!("{:?} {name}", device.backend());
            let picture = device.create_texture(TextureDesc::d2(d.desc().width, d.desc().height, Format::NV12)).unwrap();
            let reorder = VideoCodec::H264.info(stream).unwrap().max_reorder as usize;
            // Show them as a player would: the lowest order of those waiting.
            let (mut waiting, mut shown) = (Vec::<(i64, String)>::new(), Vec::new());
            let units = VideoCodec::H264.access_units(stream);
            for (i, unit) in units.iter().enumerate() {
                let p = d.decode(unit, &picture).unwrap_or_else(|e| panic!("{name} unit {i}: {e}\n{:?}", device.debug_messages()));
                assert_eq!(p.key, unit.windows(4).any(|w| w[..3] == [0, 0, 1] && w[3] & 31 == 5), "{name} unit {i}");
                waiting.push((p.order, hash(&read(&device, &picture))));
                waiting.sort();
                if waiting.len() > reorder {
                    shown.push(waiting.remove(0));
                }
            }
            shown.extend(waiting);
            assert!(shown.windows(2).all(|w| w[0].0 < w[1].0), "{name}: {shown:?}");
            let shown: Vec<&str> = shown.iter().map(|s| s.1.as_str()).collect();
            let expected: Vec<&str> = expected.lines().collect();
            let wrong: Vec<usize> = (0..expected.len()).filter(|i| shown.get(*i) != Some(&expected[*i])).collect();
            assert!(wrong.is_empty() && shown.len() == expected.len(), "{name}: {} of {} frames, wrong: {wrong:?}", shown.len(), expected.len());
        }
        quiet(&device);
    }
}

#[test]
fn encoded_pictures_come_back() {
    for device in video_devices() {
        let (w, h) = (322, 240); // cropped
        let encoder = match device.create_video_encoder(VideoEncoderDesc { width: w, height: h, bitrate: 8_000_000, gop: 4, ..Default::default() }) {
            Ok(e) => e,
            Err(Error::Unsupported(why)) => {
                println!("skipped: {:?}: {why}", device.backend());
                continue;
            }
            Err(e) => panic!("{:?}: {e}", device.backend()),
        };
        let Some(d) = decoder(&device, VideoDecoderDesc { width: w, height: h, max_references: 2, ..Default::default() }) else { continue };
        let texture = || device.create_texture(TextureDesc::d2(w, h, Format::NV12)).unwrap();
        let (source, picture) = (texture(), texture());
        let mut order = i64::MIN;
        for f in 0..10u32 {
            let y: Vec<u8> = (0..h).flat_map(|r| (0..w).map(move |c| (16 + (c + r + f * 8) % 220 / 4 * 2) as u8)).collect();
            let uv: Vec<u8> = (0..h / 2).flat_map(|r| (0..w / 2).flat_map(move |c| [(64 + (c + f) % 128) as u8, (64 + r % 128) as u8])).collect();
            for (plane, data) in [(Plane::Y, &y), (Plane::Uv, &uv)] {
                let l = source.plane_layout(0, plane).unwrap();
                let b = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
                b.upload2d(data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
                b.copy_to(&source, &CopyRegion { dst_plane: plane, ..Default::default() }).unwrap();
            }
            let p = d.decode(&encoder.encode(&source).unwrap(), &picture).unwrap();
            assert_eq!(p.key, f % 4 == 0, "{:?} frame {f}", device.backend());
            assert!(p.order > order, "{:?} frame {f}", device.backend());
            order = p.order;
            let (got, want) = (read(&device, &picture), read(&device, &source));
            let error = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / want.len() as f64;
            assert!(error < 4.0, "{:?} frame {f}: {error} a sample away", device.backend());
        }
        drop(d);
        quiet(&device);
    }
}

/// The decoded texture is an ordinary one: here a copy on the GPU follows every picture, and the
/// next picture goes into it again.
#[test]
fn decoded_textures_are_used_at_once() {
    let (_, stream, expected) = FIXTURES[2];
    for device in video_devices() {
        let Some(d) = decoder_for(&device, stream) else { continue };
        let desc = TextureDesc::d2(d.desc().width, d.desc().height, Format::NV12);
        let picture = device.create_texture(desc).unwrap();
        let mut kept = Vec::new();
        for unit in VideoCodec::H264.access_units(stream) {
            d.decode(unit, &picture).unwrap();
            let copy = device.create_texture(desc).unwrap();
            for plane in [Plane::Y, Plane::Uv] {
                picture.copy_to(&copy, &CopyRegion { src_plane: plane, dst_plane: plane, ..Default::default() }).unwrap();
            }
            kept.push(copy);
        }
        let got: Vec<String> = kept.iter().map(|t| hash(&read(&device, t))).collect();
        assert_eq!(got, expected.lines().collect::<Vec<_>>(), "{:?}", device.backend());
    }
}

#[test]
fn what_does_not_decode_is_an_error() {
    let (_, stream, expected) = FIXTURES[2];
    for device in video_devices() {
        for (w, h, refs) in [(0, 240, 1), (321, 240, 1), (320, 240, 0), (320, 240, 17)] {
            let desc = VideoDecoderDesc { width: w, height: h, max_references: refs, ..Default::default() };
            assert!(matches!(device.create_video_decoder(desc), Err(Error::Value(_))), "{desc:?}");
        }
        let Some(d) = decoder_for(&device, stream) else { continue };
        let name = format!("{:?}", device.backend());
        let texture = |w, h| device.create_texture(TextureDesc::d2(w, h, Format::NV12)).unwrap();
        let picture = texture(320, 240);
        let units = VideoCodec::H264.access_units(stream);
        let refused = |data: &[u8], t: &Texture, what: &str| assert!(matches!(d.decode(data, t), Err(Error::Value(_))), "{name}: {what}");
        refused(units[0], &texture(320, 256), "a texture of another size");
        refused(units[1], &picture, "no parameter sets yet");
        refused(&[], &picture, "nothing");
        refused(&stream[..stream.len() / 2], &picture, "several pictures");
        refused(&units[0][..40], &picture, "headers alone");
        refused(FIXTURES[0].1, &picture, "a stream of another size");
        // None of that counts: the stream decodes from its start.
        let expected: Vec<&str> = expected.lines().collect();
        for (i, unit) in units.iter().enumerate() {
            d.decode(unit, &picture).unwrap();
            assert_eq!(hash(&read(&device, &picture)), expected[i], "{name} unit {i}");
        }
        // Joining at the second key frame, after frames that are lost.
        let d = decoder_for(&device, stream).unwrap();
        let second = (1..units.len()).find(|i| d.decode(units[*i], &picture).is_ok()).unwrap();
        assert_eq!((second, hash(&read(&device, &picture)).as_str()), (6, expected[6]), "{name}");
        quiet(&device);
    }
}

/// Damaged data gives an error or a concealed picture; the next key frame decodes as ever.
#[test]
fn damaged_streams_recover() {
    let (_, stream, expected) = FIXTURES[2];
    for device in video_devices() {
        let Some(d) = decoder_for(&device, stream) else { continue };
        let picture = device.create_texture(TextureDesc::d2(320, 240, Format::NV12)).unwrap();
        let expected: Vec<&str> = expected.lines().collect();
        for (i, unit) in VideoCodec::H264.access_units(stream).iter().enumerate() {
            let mut unit = unit.to_vec();
            if (1..6).contains(&i) {
                // Past the slice header, and never a start code.
                for b in unit.iter_mut().skip(40).step_by(7) {
                    *b ^= 0x55 | 0x80;
                }
            }
            let result = d.decode(&unit, &picture);
            if i >= 6 || i == 0 {
                result.unwrap();
                assert_eq!(hash(&read(&device, &picture)), expected[i], "{:?} unit {i}", device.backend());
            }
        }
    }
}
