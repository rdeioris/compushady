//! Pixel formats.
//!
//! Formats keep the DXGI numbering used by compushady since its first release, so values
//! stored by existing programs (and the Python `compushady.formats` constants) stay valid.

/// A pixel/texel format (DXGI numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Format(pub u32);

macro_rules! formats {
    ($($name:ident = $value:expr, $size:expr;)*) => {
        impl Format {
            $(pub const $name: Format = Format($value);)*

            /// Every format known to compushady.
            pub const ALL: &'static [Format] = &[$(Format::$name),*];

            /// Size in bytes of a single pixel, `None` for unknown formats.
            pub const fn pixel_size(self) -> Option<u32> {
                match self.0 {
                    $($value => Some($size),)*
                    _ => None,
                }
            }

            /// The constant name (as exposed in `compushady.formats`).
            pub const fn name(self) -> Option<&'static str> {
                match self.0 {
                    $($value => Some(stringify!($name)),)*
                    _ => None,
                }
            }
        }
    };
}

formats! {
    R32G32B32A32_FLOAT = 2, 16;
    R32G32B32A32_UINT = 3, 16;
    R32G32B32A32_SINT = 4, 16;
    R32G32B32_FLOAT = 6, 12;
    R32G32B32_UINT = 7, 12;
    R32G32B32_SINT = 8, 12;
    R16G16B16A16_FLOAT = 10, 8;
    R16G16B16A16_UNORM = 11, 8;
    R16G16B16A16_UINT = 12, 8;
    R16G16B16A16_SNORM = 13, 8;
    R16G16B16A16_SINT = 14, 8;
    R32G32_FLOAT = 16, 8;
    R32G32_UINT = 17, 8;
    R32G32_SINT = 18, 8;
    R10G10B10A2_UNORM = 24, 4;
    R10G10B10A2_UINT = 25, 4;
    R8G8B8A8_UNORM = 28, 4;
    R8G8B8A8_UNORM_SRGB = 29, 4;
    R8G8B8A8_UINT = 30, 4;
    R8G8B8A8_SNORM = 31, 4;
    R8G8B8A8_SINT = 32, 4;
    R16G16_FLOAT = 34, 4;
    R16G16_UNORM = 35, 4;
    R16G16_UINT = 36, 4;
    R16G16_SNORM = 37, 4;
    R16G16_SINT = 38, 4;
    D32_FLOAT = 40, 4;
    R32_FLOAT = 41, 4;
    R32_UINT = 42, 4;
    R32_SINT = 43, 4;
    R8G8_UNORM = 49, 2;
    R8G8_UINT = 50, 2;
    R8G8_SNORM = 51, 2;
    R8G8_SINT = 52, 2;
    R16_FLOAT = 54, 2;
    // compushady always exposed R16_UNORM as 55 (DXGI's D16_UNORM); kept for compatibility.
    R16_UNORM = 55, 2;
    R16_UINT = 57, 2;
    R16_SNORM = 58, 2;
    R16_SINT = 59, 2;
    R8_UNORM = 61, 1;
    R8_UINT = 62, 1;
    R8_SNORM = 63, 1;
    R8_SINT = 64, 1;
    B8G8R8A8_UNORM = 87, 4;
    B8G8R8A8_UNORM_SRGB = 91, 4;
}

impl Format {
    pub fn is_depth(self) -> bool {
        matches!(self, Format::D32_FLOAT)
    }
}
