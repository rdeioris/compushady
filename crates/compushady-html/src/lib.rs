//! HTML/CSS for compushady, through [Blitz](https://github.com/DioxusLabs/blitz).
//!
//! [`Page`] is the headless part: it loads a document, changes it, takes input and reports
//! events. It needs no GPU. No JavaScript runs and nothing is fetched from the network.

mod dom;
mod events;
mod page;
mod painter;
#[cfg(feature = "reference")]
mod reference;
mod resources;

pub use blitz_traits::events::MouseEventButton as PointerButton;
pub use cursor_icon::CursorIcon;
pub use dom::NodeHandle;
pub use events::HtmlEvent;
pub use keyboard_types::{Code, Key, Modifiers};
pub use page::{Page, PageDesc};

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
    Gpu(#[from] compushady::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
