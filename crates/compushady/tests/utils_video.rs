mod debug_common;

use compushady::utils::video::Mp4Writer;
use compushady::*;

#[test]
fn encodes_and_muxes_twelve_frames() {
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
        }
        std::fs::remove_file(&path).unwrap();
    }
}
