use std::sync::Arc;
use std::time::Duration;

use blitz_dom::DocumentConfig;
use blitz_html::{HtmlDocument, HtmlProvider};
use blitz_traits::events::MouseEventButtons;
use blitz_traits::shell::{ColorScheme, Viewport};
use blitz_traits::time::Timestamp;

use crate::html::events::EventQueue;
use crate::html::resources::{LocalNet, font_context};

/// Size of a page in pixels and how many pixels one CSS pixel covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageDesc {
    pub width: u32,
    pub height: u32,
    /// View pixels per CSS pixel. A scale that is not finite and greater than zero is
    /// replaced by 1.0.
    pub scale: f32,
}

impl Default for PageDesc {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            scale: 1.0,
        }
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
    pub(crate) queue: Arc<EventQueue>,
    /// The pointer buttons held down.
    pub(crate) buttons: MouseEventButtons,
    /// How many times `update` reported a change.
    pub(crate) revision: u64,
}

/// `scale`, or 1.0 when it is not finite and greater than zero (Blitz panics on those).
fn sane_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

pub(crate) fn viewport(desc: &PageDesc) -> Viewport {
    Viewport::new(desc.width, desc.height, desc.scale, ColorScheme::Light)
}

pub(crate) fn make_doc(
    html: &str,
    desc: &PageDesc,
    net: &Arc<LocalNet>,
    fonts: &[Vec<u8>],
    queue: &Arc<EventQueue>,
) -> HtmlDocument {
    HtmlDocument::from_html(
        html,
        DocumentConfig {
            viewport: Some(viewport(desc)),
            base_url: Some(net.base_url()),
            net_provider: Some(net.clone() as _),
            navigation_provider: Some(queue.clone() as _),
            shell_provider: Some(queue.clone() as _),
            font_ctx: font_context(fonts),
            // Needed by `set_inner_html`.
            html_parser_provider: Some(Arc::new(HtmlProvider)),
            ..Default::default()
        },
    )
}

/// How many times `update` steps again when the last step asked for a redraw.
const MAX_EXTRA_STEPS: u32 = 3;

impl Page {
    /// An empty page. A `desc.scale` that is not finite and greater than zero becomes 1.0.
    pub fn new(desc: PageDesc) -> Self {
        let desc = PageDesc {
            scale: sane_scale(desc.scale),
            ..desc
        };
        let net = LocalNet::new();
        let queue = EventQueue::new();
        Self {
            doc: make_doc("", &desc, &net, &[], &queue),
            desc,
            generation: 0,
            dirty: true,
            now: Timestamp::ZERO,
            net,
            fonts: Vec::new(),
            queue,
            buttons: MouseEventButtons::None,
            revision: 0,
        }
    }

    pub fn desc(&self) -> PageDesc {
        self.desc
    }

    /// Replace the document. Node handles of the previous one become stale, and its events
    /// not polled yet are dropped (except cursor changes).
    pub fn load_html(&mut self, html: &str) {
        self.queue.clear_document_events();
        self.doc = make_doc(html, &self.desc, &self.net, &self.fonts, &self.queue);
        self.generation += 1;
        self.buttons = MouseEventButtons::None;
        self.dirty = true;
    }

    /// Change the size in pixels and the scale. The document is kept and laid out again.
    /// A `scale` that is not finite and greater than zero becomes 1.0.
    pub fn resize(&mut self, width: u32, height: u32, scale: f32) {
        self.desc = PageDesc {
            width,
            height,
            scale: sane_scale(scale),
        };
        self.doc.set_viewport(viewport(&self.desc));
        self.dirty = true;
    }

    /// Bring style and layout up to date for time `now` (since the page was created).
    /// Returns whether the page may look different from the last call.
    ///
    /// Time never goes backwards: a `now` earlier than the last one is taken as the last one.
    pub fn update(&mut self, now: Duration) -> bool {
        self.now = self.now.max(Timestamp::from_duration(now));
        // Blitz asks for a redraw when something it did changes what the page looks like:
        // a mutation, hover, focus, typing, scrolling, a resource that arrived.
        let mut changed = self.queue.take_redraw();
        // The step that ends an animation also stops `is_animating`, and asks no redraw:
        // that last frame still changes the page.
        let was_animating = self.doc.is_animating();
        self.step();
        // A step can itself ask for a redraw: a background image fetched while resolving
        // styles only lands with the next `handle_messages`, an event flushed above may have
        // changed the document. Resources here are available at once, so a few more steps
        // put them on this frame. Past the bound the request stays for the next call.
        let mut rounds = 0;
        while self.queue.redraw_requested() {
            changed = true;
            if rounds == MAX_EXTRA_STEPS {
                break;
            }
            self.queue.take_redraw();
            self.step();
            rounds += 1;
        }
        let changed = changed || self.dirty || was_animating || self.doc.is_animating();
        self.dirty = false;
        if changed {
            self.revision += 1;
        }
        changed
    }

    /// How many times `update` reported a change. A painter repaints when this moves.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether the page was changed since its last `update` in a way that `update` has not
    /// laid out yet: `load_html`, `resize`, input, or a DOM mutation (Blitz asks for a redraw).
    pub(crate) fn has_pending_changes(&self) -> bool {
        self.dirty || self.queue.redraw_requested()
    }

    /// Paints the page as of the last `update` into `scene`, in view pixels.
    pub(crate) fn paint(&mut self, scene: &mut impl anyrender::PaintScene) {
        let (width, height, scale) = (self.desc.width, self.desc.height, self.desc.scale as f64);
        blitz_paint::paint_scene(scene, &mut *self.doc, scale, width, height, 0, 0);
    }

    /// Apply the resources that finished loading (stylesheets, images, fonts), resolve style
    /// and layout, and dispatch the events the document queued for itself.
    fn step(&mut self) {
        self.doc.handle_messages();
        self.doc.resolve_frame(self.now);
        self.flush_events();
    }
}

#[cfg(test)]
mod tests {
    use blitz_traits::shell::ShellProvider;

    use super::*;

    #[test]
    fn a_redraw_request_from_blitz_is_a_change() {
        let mut page = Page::new(PageDesc::default());
        page.load_html("<p>x</p>");
        assert!(page.update(Duration::ZERO));
        assert!(!page.update(Duration::from_millis(16)));
        page.queue.request_redraw();
        assert!(
            page.update(Duration::from_millis(32)),
            "Blitz asked for a redraw"
        );
        assert!(
            !page.update(Duration::from_millis(48)),
            "the request was consumed"
        );
    }

    #[test]
    fn changes_not_laid_out_are_pending_until_update() {
        let mut page = Page::new(PageDesc::default());
        assert!(page.has_pending_changes(), "a new page is not laid out");
        page.load_html("<p id=p>x</p>");
        assert!(page.has_pending_changes());
        assert!(page.update(Duration::ZERO));
        assert!(!page.has_pending_changes());
        let p = page.query("#p").unwrap().unwrap();
        page.set_text(p, "y").unwrap();
        assert!(page.has_pending_changes(), "a mutation asks for a redraw");
        assert!(page.update(Duration::from_millis(16)));
        assert!(!page.has_pending_changes());
        page.resize(640, 480, 1.0);
        assert!(page.has_pending_changes());
        assert!(page.update(Duration::from_millis(32)));
        assert!(!page.has_pending_changes());
    }
}
