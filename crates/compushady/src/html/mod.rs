//! HTML/CSS for compushady, through [Blitz](https://github.com/DioxusLabs/blitz).
//!
//! [`Page`] is the headless part: it loads a document, changes it, takes input and reports
//! events. It needs no GPU. No JavaScript runs and nothing is fetched from the network.
//!
//! [`HtmlView`] draws a [`Page`] with the GPU: it derefs to its page, and
//! [`HtmlView::draw`] records the page into a compushady command list (or
//! [`HtmlView::render_to`] draws it at once). A command list that `draw` recorded into must
//! be submitted, in order, since it carries the buffer copies and mask draws of that repaint.
//! The examples `html_hud` (a HUD over a moving scene, in a window; features `html` and
//! `utils-window`) and `html_hud_bench` (what a HUD frame costs, without a window) use both.
//!
//! The `html` feature needs Rust 1.96 (Blitz does) and is not for wasm32. It turns on
//! compushady's `naga`, `dxc` and `spirv-cross` features: the painter's WGSL goes through
//! naga on every backend, DXC on D3D12 and SPIRV-Cross on Metal. SPIRV-Cross is C++, built from
//! source, so a C++ compiler is needed even where Metal is not used. On D3D12 the painter has
//! been tested on the software adapter (WARP) only, not on a GPU.
//!
//! # Repaints
//!
//! A `draw` after an [`update`](Page::update) that returned true paints the page again; other
//! draws record the same draws again, with no work on the CPU. A page changed since its last
//! `update` (`load_html`, `resize`, a DOM mutation, input) is not painted, since its layout is
//! out of date: the draw records what was last painted.
//!
//! At most three repaints may be pending on the GPU. A `draw` repaints when the page changed
//! since the last one, and its list then copies from one of three staging buffers that the
//! CPU rewrites in turn: before a draw that repaints, wait for the submission of the list
//! drawn three repaints earlier. Draws without a change write nothing and do not count;
//! `render_to` waits for its own list.
//!
//! Change the page and send input before `update`: a loop that does so after it in every frame
//! never repaints.
//!
//! When `draw` returns an error, discard its command list: it may hold part of the frame.
//! When a list that `draw` recorded into is dropped without being submitted, or its submission
//! fails, call [`HtmlView::invalidate`]: the masks and images are forgotten and the page is
//! painted again.
//!
//! # Cost
//!
//! The HUD page (24 rows), medians per frame from `cargo run --release -p compushady --features
//! html --example html_hud_bench`, 1920 x 1080 to 3840 x 2160. Desktop (RX 6650 XT, M2 Pro),
//! unpaced: with nothing changed `update` and `draw` take 0.00-0.11 ms of CPU each and the GPU
//! 0.07-0.38 ms (the page is composited again); with 3 or 33 changed values `update` takes
//! 0.02-0.62 ms, `draw` 0.12-0.65 ms and the GPU 0.13-0.51 ms. Paced at 90 Hz, as by an
//! application that waits for the display, the CPU times were about 3 to 8 times higher when
//! the page changed (cause not measured; some Metal rows of one session did not rise). Quest 2
//! (asleep, low GPU clocks): the GPU takes 1.92-6.22 ms with nothing changed and 3.00-7.98 ms
//! with changes; `update` 0.23-1.15 ms and `draw` 0.74-0.84 ms.
//! `update` may be called at a lower rate than `draw`: a `draw` with nothing changed since the
//! last `update` only records.
//!
//! # Colour
//!
//! CSS colours are sRGB. On `R8G8B8A8_UNORM` and `B8G8R8A8_UNORM` targets the page is blended
//! in sRGB-encoded space, as a browser does. On their sRGB variants and on
//! `R16G16B16A16_FLOAT` the shader writes linear colours, multiplied by
//! [`DrawDesc::white_scale`] (the paper white of an HDR target), and the blending is linear:
//! translucent colours and anti-aliased edges come out differently from a browser's. Opacity
//! groups are blended in sRGB-encoded space on every target, and made linear when they are put
//! on an sRGB or float target.
//!
//! # Not drawn in this version
//!
//! What is left out, and what is drawn instead. Each kind is logged once per view through
//! `log::warn!`, except the interpolation of SVG gradients:
//!
//! - blend modes (`mix-blend-mode`, `plus-lighter` included): blended normally;
//! - `mask` and `background-clip: text`: the content is drawn unmasked;
//! - CSS filters and backdrop filters: not applied;
//! - an image that does not fit the largest image atlas (the device's texture limit, at most
//!   8192): not drawn; an opacity group that does not fit the largest layer atlas fades its
//!   parts one by one;
//! - paths and glyphs wider or taller than 4096 pixels: not drawn, and a clip that large
//!   clips by its bounding box;
//! - stroked text: filled;
//! - synthetic bold (a bold weight the font does not have): drawn regular;
//! - in SVG: radial gradients with a focal point are drawn in their first colour, gradients
//!   are interpolated premultiplied, a `clipPath` of several shapes does not clip, patterns
//!   are not drawn.
//!
//! # Memory and uploads
//!
//! Opacity groups are drawn into layer atlases: square `R8G8B8A8_UNORM` textures, one for odd
//! and one for even nesting depths, made at 256 x 256 when a group first needs one and doubled
//! until a repaint's groups fit (up to the device's texture limit, at most 8192); they never
//! shrink. Two full-page groups at 1920 x 1080 take 4096 x 4096 (64 MiB). An atlas is
//! cleared at every repaint that draws a group in it.
//!
//! A raster image inside an SVG is decoded again at every paint, with new pixels each time, so
//! it is uploaded to the image atlas at every repaint.

mod dom;
mod events;
mod page;
mod painter;
#[cfg(feature = "html-reference")]
mod reference;
mod resources;
mod view;

pub use blitz_traits::events::MouseEventButton as PointerButton;
pub use cursor_icon::CursorIcon;
pub use dom::NodeHandle;
pub use events::HtmlEvent;
pub use keyboard_types::{Code, Key, Modifiers, NamedKey};
pub use page::{Page, PageDesc};
pub use view::{DrawDesc, HtmlDesc, HtmlView};

/// What can go wrong in `compushady::html`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A CSS selector given to `query` or `query_all` does not parse.
    #[error("invalid selector: {0}")]
    Selector(String),
    /// The node handle belongs to a document that `load_html` replaced.
    #[error("the node belongs to a document that was replaced")]
    StaleNode,
    /// The call needs an element (attributes, style, inner HTML) and the node is not one.
    #[error("the node is not an element")]
    NotElement,
    /// A resource (font, image, stylesheet, base directory) could not be read or used.
    #[error("resource: {0}")]
    Resource(String),
    /// A compushady error: the device cannot run the painter, a pipeline or buffer could not be
    /// made, the target's format is not one the painter draws to, a submission failed, or the
    /// page needs more masks than the largest atlas holds.
    #[error(transparent)]
    Gpu(#[from] crate::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
