//! Windows, input, image files, MP4 muxing, gamepads and raw HID on top of compushady.
//!
//! Each part has its own cargo feature: `utils-window`, `utils-image`, `utils-video`
//! (`utils` = these three), `utils-gamepad` and `utils-hid`. None of them builds on wasm32.

#[cfg(all(feature = "utils-gamepad", not(target_arch = "wasm32")))]
pub mod gamepad;
#[cfg(all(feature = "utils-hid", any(windows, target_os = "macos", target_os = "linux")))]
pub mod hid;
#[cfg(feature = "utils-image")]
pub mod image;
#[cfg(feature = "utils-video")]
pub mod video;
#[cfg(feature = "utils-window")]
pub mod window;

#[cfg(any(feature = "utils-image", feature = "utils-video"))]
use crate::Error;
#[cfg(any(feature = "utils-image", feature = "utils-video"))]
use std::path::Path;

/// A file error naming the path.
#[cfg(any(feature = "utils-image", feature = "utils-video"))]
pub(crate) fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

#[cfg(all(test, any(feature = "utils-image", feature = "utils-video")))]
mod tests {
    use super::*;

    #[test]
    fn io_error_names_the_path() {
        let e = io(Path::new("x/y.png"), std::io::Error::from(std::io::ErrorKind::NotFound));
        match e {
            Error::Io(m) => assert!(m.starts_with("x/y.png: "), "{m}"),
            other => panic!("{other:?}"),
        }
    }
}
