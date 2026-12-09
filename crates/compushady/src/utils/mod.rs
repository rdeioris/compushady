//! Windows, input, image files and MP4 muxing on top of compushady.
//!
//! Each part has its own cargo feature: `utils-window`, `utils-image`, `utils-video`
//! (`utils` = all three). None of them builds on wasm32.

#[cfg(feature = "utils-image")]
pub mod image;
#[cfg(feature = "utils-video")]
pub mod video;
#[cfg(feature = "utils-window")]
pub mod window;

use crate::Error;
use std::path::Path;

/// A file error naming the path.
// Until the image and video readers call it (Tasks 2 and 5).
#[allow(dead_code)]
pub(crate) fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

#[cfg(test)]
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
