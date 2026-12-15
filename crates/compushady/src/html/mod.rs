//! HTML/CSS for compushady, through [Blitz](https://github.com/DioxusLabs/blitz).
//!
//! [`Page`] is the headless part: it loads a document, changes it, takes input and reports
//! events. It needs no GPU. No JavaScript runs and nothing is fetched from the network.
//!
//! [`HtmlView`] draws a [`Page`] with the GPU: it derefs to its page, and
//! [`HtmlView::draw`] records the page into a compushady command list (or
//! [`HtmlView::render_to`] draws it at once). A command list that `draw` recorded into must
//! be submitted, in order, since it carries the buffer copies and mask draws of that repaint.
//!
//! At most three repaints may be pending on the GPU. A `draw` repaints when the page changed
//! since the last one, and its list then copies from one of three staging buffers that the
//! CPU rewrites in turn: before a draw that repaints, wait for the submission of the list
//! drawn three repaints earlier. Draws without a change write nothing and do not count;
//! `render_to` waits for its own list.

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
pub use keyboard_types::{Code, Key, Modifiers};
pub use page::{Page, PageDesc};
pub use view::{DrawDesc, HtmlDesc, HtmlView};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid selector: {0}")]
    Selector(String),
    #[error("the node belongs to a document that was replaced")]
    StaleNode,
    #[error("the node is not an element")]
    NotElement,
    #[error("resource: {0}")]
    Resource(String),
    /// A compushady error (device, pipeline, target format).
    #[error(transparent)]
    Gpu(#[from] crate::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
