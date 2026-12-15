use std::sync::Arc;
use std::time::Duration;

use blitz_dom::DocumentConfig;
use blitz_html::{HtmlDocument, HtmlProvider};
use blitz_traits::shell::{ColorScheme, Viewport};
use blitz_traits::time::Timestamp;

use crate::resources::{LocalNet, font_context};

/// Size of a page in pixels and how many pixels one CSS pixel covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageDesc {
    pub width: u32,
    pub height: u32,
    pub scale: f32,
}

impl Default for PageDesc {
    fn default() -> Self {
        Self { width: 1280, height: 720, scale: 1.0 }
    }
}

/// An HTML document with its style and layout. No GPU involved.
pub struct Page {
    pub(crate) doc: HtmlDocument,
    pub(crate) desc: PageDesc,
    /// Bumped by `load_html`, so handles of an old document are refused.
    pub(crate) generation: u32,
    /// Something we did may have changed what the page looks like.
    pub(crate) dirty: bool,
    pub(crate) now: Timestamp,
    pub(crate) net: Arc<LocalNet>,
    pub(crate) fonts: Vec<Vec<u8>>,
}

pub(crate) fn viewport(desc: &PageDesc) -> Viewport {
    Viewport::new(desc.width, desc.height, desc.scale, ColorScheme::Light)
}

pub(crate) fn make_doc(html: &str, desc: &PageDesc, net: &Arc<LocalNet>, fonts: &[Vec<u8>]) -> HtmlDocument {
    HtmlDocument::from_html(
        html,
        DocumentConfig {
            viewport: Some(viewport(desc)),
            base_url: Some(net.base_url()),
            net_provider: Some(net.clone() as _),
            font_ctx: font_context(fonts),
            // Needed by `set_inner_html`.
            html_parser_provider: Some(Arc::new(HtmlProvider)),
            ..Default::default()
        },
    )
}

impl Page {
    /// An empty page.
    pub fn new(desc: PageDesc) -> Self {
        let net = LocalNet::new();
        Self { doc: make_doc("", &desc, &net, &[]), desc, generation: 0, dirty: true, now: Timestamp::ZERO, net, fonts: Vec::new() }
    }

    pub fn desc(&self) -> PageDesc {
        self.desc
    }

    /// Replace the document. Node handles of the previous one become stale.
    pub fn load_html(&mut self, html: &str) {
        self.doc = make_doc(html, &self.desc, &self.net, &self.fonts);
        self.generation += 1;
        self.dirty = true;
    }

    /// Bring style and layout up to date for time `now` (since the page was created).
    /// Returns whether the page may look different from the last call.
    pub fn update(&mut self, now: Duration) -> bool {
        self.now = Timestamp::from_duration(now);
        // Resources that finished loading (stylesheets, images, fonts).
        self.doc.handle_messages();
        let changed = self.dirty || self.doc.has_changes() || self.doc.is_animating();
        self.doc.resolve_frame(self.now);
        self.doc.clear_changes();
        self.dirty = false;
        changed
    }
}
