mod debug_common;

use compushady::utils::video::Mp4Writer;
use compushady::*;

/// Encodes 12 frames per device and muxes them. A device without an encoder is skipped, so this
/// passes on machines with none; set `COMPUSHADY_REQUIRE_ENCODER=1` (with `COMPUSHADY_VIDEO=1`) to
/// fail unless at least one device encoded.
#[test]
fn encodes_and_muxes_twelve_frames() {
    let mut encoded = 0;
    let mut probed = true;
    for device in debug_common::devices() {
        let desc = VideoEncoderDesc { width: 256, height: 128, fps: 30, gop: 4, ..Default::default() };
        let encoder = match device.create_video_encoder(desc) {
            Ok(e) => e,
            Err(Error::Unsupported(m)) => { eprintln!("{:?}: no encoder ({m})", device.backend()); continue; }
            Err(e) => panic!("{e}"),
        };
        let picture = device.create_texture(TextureDesc::d2(256, 128, Format::NV12)).unwrap();
        let path = std::env::temp_dir().join(format!("cs-utils-{}-{:?}.mp4", std::process::id(), device.backend()));
        let mut mp4 = Mp4Writer::create(&path, &desc).unwrap();
        for _ in 0..12 {
            mp4.write_frame(&encoder.encode(&picture).unwrap()).unwrap();
        }
        drop(mp4.finish().unwrap());
        let file = std::fs::read(&path).unwrap();
        assert_eq!(&file[4..8], b"ftyp");
        // ffprobe, where installed, must read 12 H.264 frames of 256x128.
        if let Ok(out) = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,nb_read_frames", "-of", "csv=p=0"])
            .arg(&path)
            .output()
        {
            assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "h264,256,128,12", "{}", String::from_utf8_lossy(&out.stderr));
        } else {
            probed = false;
        }
        std::fs::remove_file(&path).unwrap();
        encoded += 1;
    }
    eprintln!("utils_video: encoded on {encoded} device(s)");
    if encoded > 0 && !probed {
        eprintln!("utils_video: ffprobe not found, the ffprobe check was skipped");
    }
    if std::env::var("COMPUSHADY_REQUIRE_ENCODER").is_ok_and(|v| v == "1") {
        assert!(encoded >= 1, "COMPUSHADY_REQUIRE_ENCODER=1 but no device could encode (needs COMPUSHADY_VIDEO=1 and a Vulkan H.264 encode queue)");
    }
}
