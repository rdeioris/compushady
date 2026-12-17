//! H.264, H.265 and AV1 video decoding on every backend that has it (Vulkan Video, D3D12 Video Decode,
//! VideoToolbox): streams made by x264, x265, libaom and SVT-AV1
//! (`fixtures/video`) decode to the very frames FFmpeg gives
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

fn decoder_for(device: &Device, codec: VideoCodec, stream: &[u8]) -> Option<VideoDecoder> {
    let info = codec.info(stream).unwrap();
    decoder(device, VideoDecoderDesc { codec, width: info.width, height: info.height, max_references: info.max_references, bits: info.bits })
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

struct Fixture {
    name: &'static str,
    codec: VideoCodec,
    stream: &'static [u8],
    /// The hash of each frame, in the order they are shown.
    expected: &'static str,
}

macro_rules! fixtures {
    ($($codec:ident $name:literal $stream:literal $expected:literal),* $(,)?) => {
        &[$(Fixture { name: $name, codec: VideoCodec::$codec, stream: include_bytes!(concat!("fixtures/video/", $stream)), expected: include_str!(concat!("fixtures/video/", $expected)) }),*]
    };
}

const FIXTURES: &[Fixture] = fixtures![
    // Three slices a picture, B pictures that are references (so reference marking commands),
    // weighted prediction, four references, a cropped height, two key frames.
    H264 "b_pyramid" "b_pyramid.h264" "b_pyramid.txt",
    H264 "matrices" "matrices.h264" "matrices.txt",
    H264 "baseline" "baseline.h264" "baseline.txt",
    // As its H.264 namesake, with key frames pictures before them refer across (CRA and RASL).
    H265 "b_pyramid" "b_pyramid.h265" "b_pyramid_265.txt",
    // The default scaling lists, lossless blocks, transform skip, temporal sub-layers.
    H265 "matrices" "matrices.h265" "matrices_265.txt",
    // 10 bits: weighted prediction, scaling lists, key frames referred across; then a full range
    // stream fine enough to use the low bits.
    H265 "ten_bits" "ten_bits.h265" "ten_bits_265.txt",
    H265 "ten_bits_full" "ten_bits_full.h265" "ten_bits_full_265.txt",
    // Hidden pictures shown later, global motion, four tiles, a width that is no multiple of 8.
    Av1 "hidden" "hidden.obu" "hidden_av1.txt",
    // Superblocks of 128, quantizer matrices, quantizer and loop filter deltas.
    Av1 "tools" "tools.obu" "tools_av1.txt",
    Av1 "segments" "segments.obu" "segments_av1.txt",
    // Palettes, intra block copy, two tile groups.
    Av1 "screen" "screen.obu" "screen_av1.txt",
    Av1 "superres" "superres.obu" "superres_av1.txt",
    // Film grain, which decoding leaves out.
    Av1 "grain" "grain.obu" "grain_av1.txt",
    // 10 bits: hidden pictures and quantizer matrices; super-resolution and film grain.
    Av1 "ten_bits" "ten_bits.obu" "ten_bits_av1.txt",
    Av1 "ten_bits_superres" "ten_bits_superres.obu" "ten_bits_superres_av1.txt",
];

fn fixture(codec: VideoCodec, name: &str) -> &'static Fixture {
    FIXTURES.iter().find(|f| f.codec == codec && f.name == name).unwrap()
}

/// Whether decoding can start at an access unit.
fn is_key(codec: VideoCodec, unit: &[u8]) -> Option<bool> {
    let nal = |test: fn(u8) -> bool| Some(unit.windows(4).any(|w| w[..3] == [0, 0, 1] && test(w[3])));
    match codec {
        VideoCodec::H264 => nal(|b| b & 31 == 5),
        VideoCodec::H265 => nal(|b| (16..=21).contains(&(b >> 1 & 63))),
        VideoCodec::Av1 => None,
    }
}

#[test]
fn streams_decode_exactly() {
    for device in video_devices() {
        let mut wrong = Vec::new();
        for Fixture { name, codec, stream, expected } in FIXTURES {
            let Some(d) = decoder_for(&device, *codec, stream) else { continue };
            let name = format!("{:?} {codec:?} {name}", device.backend());
            let picture = device.create_texture(TextureDesc::d2(d.desc().width, d.desc().height, d.desc().format())).unwrap();
            let reorder = codec.info(stream).unwrap().max_reorder as usize;
            // Show them as a player would: the lowest order of those waiting.
            let (mut waiting, mut shown) = (Vec::<(i64, String)>::new(), Vec::new());
            let units = codec.access_units(stream);
            for (i, unit) in units.iter().enumerate() {
                let p = d.decode(unit, &picture).unwrap_or_else(|e| panic!("{name} unit {i}: {e}\n{:?}", device.debug_messages()));
                assert!(is_key(*codec, unit).is_none_or(|k| k == p.key) && (i > 0 || p.key), "{name} unit {i}");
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
            let frames: Vec<usize> = (0..expected.len()).filter(|i| shown.get(*i) != Some(&expected[*i])).collect();
            println!("{name}: {} frames, {} wrong", shown.len(), frames.len());
            if !frames.is_empty() || shown.len() != expected.len() {
                wrong.push(format!("{name}: {} of {} frames, wrong: {frames:?}", shown.len(), expected.len()));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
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

/// A short stream of each codec whose pictures are shown as they are decoded.
fn plain() -> [&'static Fixture; 3] {
    [fixture(VideoCodec::H264, "baseline"), fixture(VideoCodec::Av1, "segments"), fixture(VideoCodec::H265, "ten_bits_full")]
}

/// The decoded texture is an ordinary one: here a copy on the GPU follows every picture, and the
/// next picture goes into it again.
#[test]
fn decoded_textures_are_used_at_once() {
    for (device, Fixture { codec, stream, expected, .. }) in video_devices().flat_map(|d| plain().map(|f| (d.clone(), f))) {
        let Some(d) = decoder_for(&device, *codec, stream) else { continue };
        let desc = TextureDesc::d2(d.desc().width, d.desc().height, d.desc().format());
        let picture = device.create_texture(desc).unwrap();
        let mut kept = Vec::new();
        for unit in codec.access_units(stream) {
            d.decode(unit, &picture).unwrap();
            let copy = device.create_texture(desc).unwrap();
            for plane in [Plane::Y, Plane::Uv] {
                picture.copy_to(&copy, &CopyRegion { src_plane: plane, dst_plane: plane, ..Default::default() }).unwrap();
            }
            kept.push(copy);
        }
        let got: Vec<String> = kept.iter().map(|t| hash(&read(&device, t))).collect();
        assert_eq!(got, expected.lines().collect::<Vec<_>>(), "{:?} {codec:?}", device.backend());
    }
}

#[test]
fn what_does_not_decode_is_an_error() {
    let Fixture { codec, stream, expected, .. } = fixture(VideoCodec::H264, "baseline");
    for device in video_devices() {
        for (w, h, refs) in [(0, 240, 1), (321, 240, 1), (320, 240, 0), (320, 240, 17)] {
            let desc = VideoDecoderDesc { width: w, height: h, max_references: refs, ..Default::default() };
            assert!(matches!(device.create_video_decoder(desc), Err(Error::Value(_))), "{desc:?}");
        }
        let Some(d) = decoder_for(&device, *codec, stream) else { continue };
        let name = format!("{:?}", device.backend());
        let texture = |w, h| device.create_texture(TextureDesc::d2(w, h, Format::NV12)).unwrap();
        let picture = texture(320, 240);
        let units = codec.access_units(stream);
        let refused = |data: &[u8], t: &Texture, what: &str| assert!(matches!(d.decode(data, t), Err(Error::Value(_))), "{name}: {what}");
        refused(units[0], &texture(320, 256), "a texture of another size");
        refused(units[1], &picture, "no parameter sets yet");
        refused(&[], &picture, "nothing");
        refused(&stream[..stream.len() / 2], &picture, "several pictures");
        refused(&units[0][..40], &picture, "headers alone");
        refused(fixture(VideoCodec::H264, "b_pyramid").stream, &picture, "a stream of another size");
        // None of that counts: the stream decodes from its start.
        let expected: Vec<&str> = expected.lines().collect();
        for (i, unit) in units.iter().enumerate() {
            d.decode(unit, &picture).unwrap();
            assert_eq!(hash(&read(&device, &picture)), expected[i], "{name} unit {i}");
        }
        // Joining at the second key frame, after frames that are lost.
        let d = decoder_for(&device, *codec, stream).unwrap();
        let second = (1..units.len()).find(|i| d.decode(units[*i], &picture).is_ok()).unwrap();
        assert_eq!((second, hash(&read(&device, &picture)).as_str()), (6, expected[6]), "{name}");
        quiet(&device);
    }
}

/// The bits of a decoder are its stream's, and its pictures of their format.
#[test]
fn bits_must_match() {
    for device in video_devices() {
        let desc = VideoDecoderDesc { width: 320, height: 176, ..Default::default() };
        assert!(matches!(device.create_video_decoder(VideoDecoderDesc { bits: 12, codec: VideoCodec::H265, ..desc }), Err(Error::Value(_))));
        assert!(matches!(device.create_video_decoder(VideoDecoderDesc { bits: 10, ..desc }), Err(Error::Unsupported(_))), "H.264 has no 10 bits");
        let (eight, ten) = (fixture(VideoCodec::H265, "matrices"), fixture(VideoCodec::H265, "ten_bits_full"));
        let (info8, info10) = (eight.codec.info(eight.stream).unwrap(), ten.codec.info(ten.stream).unwrap());
        assert_eq!((info8.bits, info10.bits, info8.full_range, info10.full_range), (8, 10, false, true));
        assert_eq!((info8.width, info8.height), (info10.width, info10.height));
        let Some(d) = decoder_for(&device, ten.codec, ten.stream) else { continue };
        assert_eq!(d.desc().format(), Format::P010);
        let texture = |format| device.create_texture(TextureDesc::d2(320, 176, format)).unwrap();
        let (nv12, p010) = (texture(Format::NV12), texture(Format::P010));
        let first = ten.codec.access_units(ten.stream)[0];
        assert!(matches!(d.decode(first, &nv12), Err(Error::Value(_))), "{:?}: an NV12 texture", device.backend());
        assert!(matches!(d.decode(eight.codec.access_units(eight.stream)[0], &p010), Err(Error::Value(_))), "{:?}: an 8-bit stream", device.backend());
        d.decode(first, &p010).unwrap();
        let samples = read(&device, &p010);
        let samples: Vec<u16> = samples.chunks_exact(2).map(|s| u16::from_le_bytes([s[0], s[1]])).collect();
        assert!(samples.iter().all(|s| s & 63 == 0) && samples.iter().any(|s| s >> 6 & 3 != 0), "{:?}: the high 10 bits", device.backend());
        quiet(&device);
    }
}

/// Damaged data gives an error or a concealed picture; the next key frame decodes as ever.
#[test]
fn damaged_streams_recover() {
    let Fixture { codec, stream, expected, .. } = fixture(VideoCodec::H264, "baseline");
    for device in video_devices() {
        let Some(d) = decoder_for(&device, *codec, stream) else { continue };
        let picture = device.create_texture(TextureDesc::d2(320, 240, Format::NV12)).unwrap();
        let expected: Vec<&str> = expected.lines().collect();
        for (i, unit) in codec.access_units(stream).iter().enumerate() {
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

/// H.265 and AV1 streams that cannot decode where they are joined or cut, and go on from a key
/// frame.
#[test]
fn other_codecs_join_at_key_frames() {
    for device in video_devices() {
        let Fixture { codec, stream, expected, .. } = fixture(VideoCodec::H265, "b_pyramid");
        if let Some(d) = decoder_for(&device, *codec, stream) {
            let picture = device.create_texture(TextureDesc::d2(320, 182, Format::NV12)).unwrap();
            let units = codec.access_units(stream);
            assert!(matches!(d.decode(units[1], &picture), Err(Error::Value(_))));
            assert!(matches!(d.decode(&stream[..], &picture), Err(Error::Value(_))));
            // The second key frame, then the pictures that lead it and refer across it: not
            // there. Those after them are.
            let second = (1..units.len()).find(|i| is_key(*codec, units[*i]) == Some(true)).unwrap();
            let mut refused = 0;
            let mut good = Vec::new();
            for unit in &units[second..] {
                match d.decode(unit, &picture) {
                    Ok(p) => good.push((p.order, hash(&read(&device, &picture)))),
                    Err(Error::Value(_)) => refused += 1,
                    Err(e) => panic!("{:?}: {e}", device.backend()),
                }
            }
            good.sort();
            assert_eq!((refused, good.len()), (4, units.len() - second - 4), "{:?}", device.backend());
            let shown: Vec<&str> = good.iter().map(|g| g.1.as_str()).collect();
            assert_eq!(shown, expected.lines().skip(expected.lines().count() - shown.len()).collect::<Vec<_>>(), "{:?}", device.backend());
        }
        let Fixture { codec, stream, expected, .. } = fixture(VideoCodec::Av1, "hidden");
        if let Some(d) = decoder_for(&device, *codec, stream) {
            let picture = device.create_texture(TextureDesc::d2(322, 182, Format::NV12)).unwrap();
            let units = codec.access_units(stream);
            let refused = |data: &[u8]| assert!(matches!(d.decode(data, &picture), Err(Error::Value(_))), "{:?}", device.backend());
            refused(units[1]);
            refused(stream);
            refused(&units[0][..units[0].len() - 5]);
            refused(&[]);
            for (unit, want) in units.iter().zip(expected.lines()) {
                d.decode(unit, &picture).unwrap();
                assert_eq!(hash(&read(&device, &picture)), want, "{:?}", device.backend());
            }
        }
        quiet(&device);
    }
}
