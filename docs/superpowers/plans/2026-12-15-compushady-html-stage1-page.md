# compushady-html stage 1 (headless page) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new `compushady-html` crate whose `Page` loads HTML/CSS with Blitz, mutates it, takes input, reports events and loads local resources, all without a GPU, plus a test-only CPU reference renderer.

**Architecture:** `Page` wraps a Blitz `HtmlDocument` and is the headless core that the later `HtmlView` (stage 2: `Page` + compushady painter) will own. Each concern is one module adding an `impl Page` block: `dom` (handles, queries, mutation), `resources` (a local `NetProvider`), `events` (input in, polled `HtmlEvent`s out), `reference` (feature-gated `vello_cpu` renderer that later fidelity tests compare the GPU painter against).

**Tech Stack:** Rust 2024, Blitz `=0.3.0-beta.7` (`blitz-dom`, `blitz-html`, `blitz-traits`, `blitz-paint`), `anyrender` 0.16 + `anyrender_vello_cpu` 0.20 (feature `reference` only), `parley` 0.14, `keyboard-types` 0.8, `cursor-icon` 1, `url` 2, `bytes` 1, `data-url` 0.3, `thiserror` (workspace).

**Spec:** `docs/superpowers/specs/2026-12-15-compushady-html-design.md`

This plan covers step 1 of the spec's "Order of work". Stages 2 to 6 (GPU painter, `HtmlView`, C ABI, Python) get their own plans once this stage is in: their code depends on what this stage establishes.

## Global Constraints

- Blitz crates are pinned exactly: `=0.3.0-beta.7`. Do not use APIs from Blitz's git main (it has `Submit`/`Change` events that beta.7 does not).
- Blitz needs Rust 1.96; the workspace `rust-version` is 1.88. This crate sets its own `rust-version = "1.96"` and must not be added to `default-members`.
- No network access: resources come from registered bytes, `data:` URLs, or files under the base directory. Anything else fails that request only.
- No JavaScript. `<select>` is out of scope.
- Stage 1 has no dependency on `compushady` and runs no GPU code. Never run GPU work on the Windows development machine.
- Coordinates in the public API are view pixels (physical). Blitz works in CSS pixels: divide inputs by `scale`, multiply outputs by `scale`.
- Build with `CARGO_TARGET_DIR=R:/cs-html-target` (the C: drive fills up).
- Commits: short human subject, no `Co-Authored-By` or Claude lines, straight onto `main`.
- Commands below are for Git Bash.

## File Structure

| File | Responsibility |
|---|---|
| `Cargo.toml` (modify) | add `crates/compushady-html` to `members` only |
| `crates/compushady-html/Cargo.toml` | manifest, `reference` feature |
| `crates/compushady-html/src/lib.rs` | crate docs, `Error`, re-exports |
| `crates/compushady-html/src/page.rs` | `PageDesc`, `Page`: document lifetime, `load_html`, `update`, `resize` |
| `crates/compushady-html/src/dom.rs` | `NodeHandle`, queries, reads, mutation |
| `crates/compushady-html/src/resources.rs` | `LocalNet` (`NetProvider`), fonts, `impl Page` resource methods |
| `crates/compushady-html/src/events.rs` | `HtmlEvent`, `EventQueue`, `Collector`, input methods |
| `crates/compushady-html/src/reference.rs` | `Page::render_reference` (feature `reference`) |
| `crates/compushady-html/tests/{dom,resources,events,reference}.rs` | one test file per module |
| `crates/compushady-html/tests/fixtures/hud.html` | the HUD page used by the spike, reused by later stages |

---

### Task 1: Crate skeleton, `Page::load_html`, `update`, queries and reads

**Files:**
- Modify: `Cargo.toml` (workspace `members`)
- Create: `crates/compushady-html/Cargo.toml`, `src/lib.rs`, `src/page.rs`, `src/dom.rs`
- Test: `crates/compushady-html/tests/dom.rs`

**Interfaces:**
- Produces:
  - `pub struct PageDesc { pub width: u32, pub height: u32, pub scale: f32 }` (`Default`: 1280, 720, 1.0)
  - `pub struct Page` with `pub(crate)` fields `doc: blitz_html::HtmlDocument`, `desc: PageDesc`, `generation: u32`, `dirty: bool`, `now: blitz_traits::time::Timestamp`
  - `Page::new(desc: PageDesc) -> Page`, `Page::load_html(&mut self, html: &str)`, `Page::update(&mut self, now: Duration) -> bool`, `Page::desc(&self) -> PageDesc`
  - `pub struct NodeHandle { pub(crate) id: blitz_dom::NodeId, pub(crate) generation: u32 }` (`Clone, Copy, Debug, PartialEq, Eq`)
  - `Page::query(&self, selector: &str) -> Result<Option<NodeHandle>>`, `Page::query_all(&self, selector: &str) -> Result<Vec<NodeHandle>>`, `Page::text(&self, node: NodeHandle) -> Result<String>`, `Page::attribute(&self, node: NodeHandle, name: &str) -> Result<Option<String>>`, `Page::bounds(&self, node: NodeHandle) -> Result<Option<[f32; 4]>>` (x, y, width, height in view pixels)
  - `pub(crate) fn Page::check(&self, node: NodeHandle) -> Result<blitz_dom::NodeId>`
  - `pub enum Error { Selector(String), StaleNode, NotElement, Resource(String) }`, `pub type Result<T> = std::result::Result<T, Error>`
  - `pub(crate) fn page::make_doc(html: &str, desc: &PageDesc) -> HtmlDocument` (later tasks add parameters)

- [ ] **Step 1: Add the crate to the workspace**

In the root `Cargo.toml`, change the `members` line to:

```toml
members = ["crates/compushady", "crates/compushady-capi", "crates/compushady-adopt-test", "crates/compushady-wasm", "crates/compushady-html", "examples/android-mandelbrot", "examples/red-screen"]
```

Leave `default-members` unchanged.

Create `crates/compushady-html/Cargo.toml`:

```toml
[package]
name = "compushady-html"
description = "HTML/CSS (Blitz) drawn into compushady textures"
version.workspace = true
edition.workspace = true
# Blitz 0.3 needs a newer compiler than the rest of the workspace.
rust-version = "1.96"
license.workspace = true
authors.workspace = true
repository.workspace = true
homepage.workspace = true
publish = false

[features]
# The CPU renderer (vello_cpu) that tests compare the GPU painter against. Not for run time.
reference = ["dep:blitz-paint", "dep:anyrender", "dep:anyrender_vello_cpu"]

[dependencies]
blitz-dom = "=0.3.0-beta.7"
blitz-html = "=0.3.0-beta.7"
blitz-traits = "=0.3.0-beta.7"
blitz-paint = { version = "=0.3.0-beta.7", optional = true }
anyrender = { version = "0.16.0", optional = true }
anyrender_vello_cpu = { version = "0.20.0", optional = true }
parley = "0.14"
keyboard-types = "0.8"
cursor-icon = "1"
url = "2"
bytes = "1"
data-url = "0.3"
thiserror.workspace = true
```

- [ ] **Step 2: Write the failing test**

Create `crates/compushady-html/tests/dom.rs`:

```rust
use std::time::Duration;

use compushady_html::{Error, Page, PageDesc};

const HTML: &str = "<html><body style='margin:0'>\
<div id='a' class='x'>one</div>\
<div id='b' style='position:absolute;left:10px;top:20px;width:100px;height:30px'></div>\
<p class='row'>r1</p><p class='row'>r2</p>\
</body></html>";

fn page(scale: f32) -> Page {
    let mut page = Page::new(PageDesc { width: 800, height: 600, scale });
    page.load_html(HTML);
    page.update(Duration::ZERO);
    page
}

#[test]
fn queries_and_reads() {
    let page = page(1.0);
    let a = page.query("#a").unwrap().expect("#a exists");
    assert_eq!(page.text(a).unwrap(), "one");
    assert_eq!(page.attribute(a, "class").unwrap().as_deref(), Some("x"));
    assert_eq!(page.attribute(a, "title").unwrap(), None);
    assert!(page.query("#missing").unwrap().is_none());
    assert_eq!(page.query_all(".row").unwrap().len(), 2);
}

#[test]
fn bad_selector_is_an_error() {
    let page = page(1.0);
    assert!(matches!(page.query("#["), Err(Error::Selector(_))));
}

#[test]
fn bounds_are_in_view_pixels() {
    let b1 = { let p = page(1.0); p.bounds(p.query("#b").unwrap().unwrap()).unwrap().unwrap() };
    assert_eq!(b1, [10.0, 20.0, 100.0, 30.0]);
    let mut p2 = Page::new(PageDesc { width: 1600, height: 1200, scale: 2.0 });
    p2.load_html(HTML);
    p2.update(Duration::ZERO);
    let b2 = p2.bounds(p2.query("#b").unwrap().unwrap()).unwrap().unwrap();
    assert_eq!(b2, [20.0, 40.0, 200.0, 60.0]);
}

#[test]
fn update_reports_changes_once() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(HTML);
    assert!(page.update(Duration::ZERO), "a new document is a change");
    assert!(!page.update(Duration::from_millis(16)), "nothing changed since");
}

#[test]
fn handles_of_a_replaced_document_are_stale() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.load_html(HTML);
    assert!(matches!(page.text(a), Err(Error::StaleNode)));
}
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --test dom`
Expected: FAIL to compile, `can't find crate for compushady_html` or `unresolved import` (no `src/lib.rs` yet).

- [ ] **Step 4: Write the implementation**

Create `crates/compushady-html/src/lib.rs`:

```rust
//! HTML/CSS for compushady, through [Blitz](https://github.com/DioxusLabs/blitz).
//!
//! [`Page`] is the headless part: it loads a document, changes it, takes input and reports
//! events. It needs no GPU. No JavaScript runs and nothing is fetched from the network.

mod dom;
mod page;

pub use dom::NodeHandle;
pub use page::{Page, PageDesc};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid selector: {0}")]
    Selector(String),
    #[error("the node belongs to a document that was replaced")]
    StaleNode,
    #[error("the node is not an element")]
    NotElement,
    #[error("resource: {0}")]
    Resource(String),
}

pub type Result<T> = std::result::Result<T, Error>;
```

Create `crates/compushady-html/src/page.rs`:

```rust
use std::sync::Arc;
use std::time::Duration;

use blitz_dom::DocumentConfig;
use blitz_html::{HtmlDocument, HtmlProvider};
use blitz_traits::shell::{ColorScheme, Viewport};
use blitz_traits::time::Timestamp;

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
}

pub(crate) fn viewport(desc: &PageDesc) -> Viewport {
    Viewport::new(desc.width, desc.height, desc.scale, ColorScheme::Light)
}

pub(crate) fn make_doc(html: &str, desc: &PageDesc) -> HtmlDocument {
    HtmlDocument::from_html(
        html,
        DocumentConfig {
            viewport: Some(viewport(desc)),
            // Needed by `set_inner_html`.
            html_parser_provider: Some(Arc::new(HtmlProvider)),
            ..Default::default()
        },
    )
}

impl Page {
    /// An empty page.
    pub fn new(desc: PageDesc) -> Self {
        Self { doc: make_doc("", &desc), desc, generation: 0, dirty: true, now: Timestamp::ZERO }
    }

    pub fn desc(&self) -> PageDesc {
        self.desc
    }

    /// Replace the document. Node handles of the previous one become stale.
    pub fn load_html(&mut self, html: &str) {
        self.doc = make_doc(html, &self.desc);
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
```

Create `crates/compushady-html/src/dom.rs`:

```rust
use blitz_dom::{LocalName, NodeId};

use crate::{Error, Page, Result};

/// A node of the page's current document. Stale once `Page::load_html` replaces the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeHandle {
    pub(crate) id: NodeId,
    pub(crate) generation: u32,
}

impl Page {
    pub(crate) fn handle(&self, id: NodeId) -> NodeHandle {
        NodeHandle { id, generation: self.generation }
    }

    pub(crate) fn check(&self, node: NodeHandle) -> Result<NodeId> {
        if node.generation != self.generation || self.doc.get_node(node.id).is_none() {
            return Err(Error::StaleNode);
        }
        Ok(node.id)
    }

    /// The first element matching a CSS selector.
    pub fn query(&self, selector: &str) -> Result<Option<NodeHandle>> {
        let id = self.doc.query_selector(selector).map_err(|e| Error::Selector(format!("{selector}: {e:?}")))?;
        Ok(id.map(|id| self.handle(id)))
    }

    /// Every element matching a CSS selector, in document order.
    pub fn query_all(&self, selector: &str) -> Result<Vec<NodeHandle>> {
        let ids = self.doc.query_selector_all(selector).map_err(|e| Error::Selector(format!("{selector}: {e:?}")))?;
        Ok(ids.into_iter().map(|id| self.handle(id)).collect())
    }

    /// The text inside a node (`textContent`).
    pub fn text(&self, node: NodeHandle) -> Result<String> {
        let id = self.check(node)?;
        Ok(self.doc.get_node(id).ok_or(Error::StaleNode)?.text_content())
    }

    pub fn attribute(&self, node: NodeHandle, name: &str) -> Result<Option<String>> {
        let id = self.check(node)?;
        let node = self.doc.get_node(id).ok_or(Error::StaleNode)?;
        if !node.is_element() {
            return Err(Error::NotElement);
        }
        Ok(node.attr(LocalName::from(name)).map(str::to_string))
    }

    /// Position and size (x, y, width, height) in view pixels, as of the last `update`.
    /// `None` for a node without a box.
    pub fn bounds(&self, node: NodeHandle) -> Result<Option<[f32; 4]>> {
        let id = self.check(node)?;
        let s = self.desc.scale as f64;
        Ok(self.doc.get_client_bounding_rect(id).map(|r| [(r.x * s) as f32, (r.y * s) as f32, (r.width * s) as f32, (r.height * s) as f32]))
    }
}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --test dom`
Expected: 5 tests pass. (The first build compiles Stylo and takes a few minutes.)

- [ ] **Step 6: Check the rest of the workspace is untouched**

Run: `git diff Cargo.lock | grep -E '^-[^-]' | head`
Expected: no output (the lock file only gains packages; no existing version changes).

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo check -p compushady`
Expected: `Finished`.

If the first command prints lines, stop and report them: the resolver changed versions other crates use, and that must be reviewed before committing.

- [ ] **Step 7: Commit**

```bash
git add Cargo.toml Cargo.lock crates/compushady-html
git commit -m "Add compushady-html: headless pages on Blitz with queries and updates"
```

---

### Task 2: DOM mutation

**Files:**
- Modify: `crates/compushady-html/src/dom.rs`
- Test: `crates/compushady-html/tests/dom.rs`

**Interfaces:**
- Consumes: `Page { doc, dirty, .. }`, `Page::check`, `NodeHandle`, `Error` from Task 1.
- Produces: `Page::set_text(&mut self, node: NodeHandle, text: &str) -> Result<()>`, `Page::set_attribute(&mut self, node: NodeHandle, name: &str, value: &str) -> Result<()>`, `Page::remove_attribute(&mut self, node: NodeHandle, name: &str) -> Result<()>`, `Page::set_style(&mut self, node: NodeHandle, property: &str, value: &str) -> Result<()>`, `Page::set_inner_html(&mut self, node: NodeHandle, html: &str) -> Result<()>`. Each sets `self.dirty = true`.

- [ ] **Step 1: Write the failing tests**

Append to `crates/compushady-html/tests/dom.rs`:

```rust
#[test]
fn set_text_replaces_the_content() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.set_text(a, "two").unwrap();
    assert!(page.update(Duration::from_millis(16)));
    assert_eq!(page.text(a).unwrap(), "two");
    assert!(!page.update(Duration::from_millis(32)));
}

#[test]
fn set_text_on_an_element_with_children() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.set_inner_html(a, "<b>x</b><i>y</i>").unwrap();
    page.update(Duration::from_millis(16));
    assert_eq!(page.text(a).unwrap(), "xy");
    assert!(page.query("#a b").unwrap().is_some());
    page.set_text(a, "plain").unwrap();
    page.update(Duration::from_millis(32));
    assert_eq!(page.text(a).unwrap(), "plain");
    assert!(page.query("#a b").unwrap().is_none());
}

#[test]
fn set_style_changes_layout() {
    let mut page = page(1.0);
    let b = page.query("#b").unwrap().unwrap();
    page.set_style(b, "width", "250px").unwrap();
    page.update(Duration::from_millis(16));
    assert_eq!(page.bounds(b).unwrap().unwrap()[2], 250.0);
}

#[test]
fn attributes_can_be_set_and_removed() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.set_attribute(a, "class", "warn").unwrap();
    page.update(Duration::from_millis(16));
    assert_eq!(page.attribute(a, "class").unwrap().as_deref(), Some("warn"));
    assert!(page.query(".warn").unwrap().is_some());
    page.remove_attribute(a, "class").unwrap();
    page.update(Duration::from_millis(32));
    assert_eq!(page.attribute(a, "class").unwrap(), None);
}

#[test]
fn mutating_a_stale_handle_fails() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.load_html(HTML);
    assert!(matches!(page.set_text(a, "x"), Err(Error::StaleNode)));
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --test dom`
Expected: FAIL to compile, `no method named set_text found for struct Page`.

- [ ] **Step 3: Write the implementation**

In `crates/compushady-html/src/dom.rs`, change the first `use` line to:

```rust
use blitz_dom::{LocalName, Namespace, NodeData, NodeId, QualName};
```

and append:

```rust
fn attr_name(name: &str) -> QualName {
    QualName::new(None, Namespace::from(""), LocalName::from(name))
}

impl Page {
    fn element(&self, node: NodeHandle) -> Result<NodeId> {
        let id = self.check(node)?;
        if !self.doc.get_node(id).ok_or(Error::StaleNode)?.is_element() {
            return Err(Error::NotElement);
        }
        Ok(id)
    }

    /// Replace what is inside an element with this text (`textContent = text`), or change a
    /// text node. An element holding a single text node keeps it, so only its text is redone.
    pub fn set_text(&mut self, node: NodeHandle, text: &str) -> Result<()> {
        let id = self.check(node)?;
        let n = self.doc.get_node(id).ok_or(Error::StaleNode)?;
        let is_text = |id: NodeId| self.doc.get_node(id).is_some_and(|n| matches!(n.data, NodeData::Text(_)));
        let target = if is_text(id) {
            Some(id)
        } else if n.children.len() == 1 && is_text(n.children[0]) {
            Some(n.children[0])
        } else {
            None
        };
        let mut m = self.doc.mutate();
        match target {
            Some(text_node) => m.set_node_text(text_node, text),
            None => {
                m.remove_and_drop_all_children(id);
                let child = m.create_text_node(text);
                m.append_children(id, &[child]);
            }
        }
        drop(m);
        self.dirty = true;
        Ok(())
    }

    pub fn set_attribute(&mut self, node: NodeHandle, name: &str, value: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().set_attribute(id, attr_name(name), value);
        self.dirty = true;
        Ok(())
    }

    pub fn remove_attribute(&mut self, node: NodeHandle, name: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().clear_attribute(id, attr_name(name));
        self.dirty = true;
        Ok(())
    }

    /// Set one property of the element's inline style, e.g. `("width", "40%")`.
    pub fn set_style(&mut self, node: NodeHandle, property: &str, value: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().set_style_property(id, property, value);
        self.dirty = true;
        Ok(())
    }

    /// Replace what is inside an element with parsed HTML.
    pub fn set_inner_html(&mut self, node: NodeHandle, html: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().set_inner_html(id, html);
        self.dirty = true;
        Ok(())
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --test dom`
Expected: 10 tests pass.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady-html
git commit -m "compushady-html: change text, attributes, styles and inner HTML"
```

---

### Task 3: Local resources and fonts

**Files:**
- Create: `crates/compushady-html/src/resources.rs`
- Modify: `crates/compushady-html/src/lib.rs`, `crates/compushady-html/src/page.rs`
- Test: `crates/compushady-html/tests/resources.rs`

**Interfaces:**
- Consumes: `Page`, `page::make_doc`, `Error::Resource` from Task 1.
- Produces:
  - `pub(crate) struct resources::LocalNet` implementing `blitz_traits::net::NetProvider`, with `LocalNet::new() -> Arc<LocalNet>`, `base_url(&self) -> String`, `register(&self, name: &str, bytes: Vec<u8>)`, `set_base_dir(&self, dir: &Path) -> Result<()>`
  - `pub(crate) fn resources::font_context(fonts: &[Vec<u8>]) -> Option<blitz_dom::FontContext>`
  - `Page` gains `pub(crate)` fields `net: Arc<LocalNet>`, `fonts: Vec<Vec<u8>>`
  - `Page::add_resource(&mut self, name: &str, bytes: Vec<u8>)`, `Page::set_base_dir(&mut self, dir: impl AsRef<Path>) -> Result<()>`, `Page::add_font(&mut self, bytes: Vec<u8>)`
  - `make_doc` becomes `make_doc(html: &str, desc: &PageDesc, net: &Arc<LocalNet>, fonts: &[Vec<u8>]) -> HtmlDocument`

- [ ] **Step 1: Write the failing tests**

Create `crates/compushady-html/tests/resources.rs`:

```rust
use std::time::Duration;

use compushady_html::{Page, PageDesc};

fn width_of_a(page: &mut Page) -> f32 {
    page.update(Duration::ZERO);
    let a = page.query("#a").unwrap().unwrap();
    page.bounds(a).unwrap().unwrap()[2]
}

const LINKED: &str = "<html><head><link rel='stylesheet' href='hud.css'></head>\
<body style='margin:0'><div id='a' style='position:absolute;height:10px'></div></body></html>";

#[test]
fn registered_bytes_are_served() {
    let mut page = Page::new(PageDesc::default());
    page.add_resource("hud.css", b"#a { width: 123px }".to_vec());
    page.load_html(LINKED);
    assert_eq!(width_of_a(&mut page), 123.0);
}

#[test]
fn a_missing_resource_does_not_break_the_page() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(LINKED);
    page.update(Duration::ZERO);
    assert!(page.query("#a").unwrap().is_some());
}

#[test]
fn files_come_from_the_base_directory_only() {
    let root = std::env::temp_dir().join(format!("compushady-html-test-{}", std::process::id()));
    let dir = root.join("ui");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hud.css"), "#a { width: 77px }").unwrap();
    std::fs::write(root.join("secret.css"), "#a { width: 999px }").unwrap();

    let mut page = Page::new(PageDesc::default());
    page.set_base_dir(&dir).unwrap();
    page.load_html(LINKED);
    assert_eq!(width_of_a(&mut page), 77.0);

    page.load_html(&LINKED.replace("hud.css", "../secret.css"));
    assert_ne!(width_of_a(&mut page), 999.0, "files outside the base directory are refused");

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn data_urls_are_served() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(&LINKED.replace("hud.css", "data:text/css,%23a%7Bwidth%3A55px%7D"));
    assert_eq!(width_of_a(&mut page), 55.0);
}

#[test]
fn a_missing_base_directory_is_an_error() {
    let mut page = Page::new(PageDesc::default());
    assert!(page.set_base_dir("Z:/no/such/dir/compushady-html").is_err());
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --test resources`
Expected: FAIL to compile, `no method named add_resource found for struct Page`.

- [ ] **Step 3: Write the implementation**

Create `crates/compushady-html/src/resources.rs`:

```rust
//! Where a page's stylesheets, images and fonts come from: bytes registered by name, `data:`
//! URLs, and files under a base directory. Nothing else, and never the network.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blitz_dom::FontContext;
use blitz_traits::net::{Bytes, NetHandler, NetProvider, Request, Url};

use crate::{Error, Page, Result};

/// Relative URLs resolve against this until a base directory is set. No such directory is read.
const VIRTUAL_BASE: &str = "file:///compushady-html/";

pub(crate) struct LocalNet {
    base: Mutex<Url>,
    /// Canonical path of the base directory: files are read only from inside it.
    dir: Mutex<Option<PathBuf>>,
    /// Registered bytes, by their name relative to the base URL.
    files: Mutex<HashMap<String, Bytes>>,
}

impl LocalNet {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self { base: Mutex::new(Url::parse(VIRTUAL_BASE).unwrap()), dir: Mutex::new(None), files: Mutex::new(HashMap::new()) })
    }

    pub(crate) fn base_url(&self) -> String {
        self.base.lock().unwrap().to_string()
    }

    pub(crate) fn register(&self, name: &str, bytes: Vec<u8>) {
        self.files.lock().unwrap().insert(name.to_string(), Bytes::from(bytes));
    }

    pub(crate) fn set_base_dir(&self, dir: &Path) -> Result<()> {
        let canonical = dir.canonicalize().map_err(|e| Error::Resource(format!("{}: {e}", dir.display())))?;
        let absolute = std::path::absolute(dir).map_err(|e| Error::Resource(format!("{}: {e}", dir.display())))?;
        let url = Url::from_directory_path(&absolute).map_err(|_| Error::Resource(format!("{}: not a directory path", dir.display())))?;
        *self.base.lock().unwrap() = url;
        *self.dir.lock().unwrap() = Some(canonical);
        Ok(())
    }

    fn load(&self, url: &Url) -> std::result::Result<Bytes, String> {
        if let Some(name) = self.base.lock().unwrap().make_relative(url) {
            if let Some(bytes) = self.files.lock().unwrap().get(&name) {
                return Ok(bytes.clone());
            }
        }
        match url.scheme() {
            "data" => {
                let data = data_url::DataUrl::process(url.as_str()).map_err(|e| format!("{e:?}"))?;
                let (body, _) = data.decode_to_vec().map_err(|e| format!("{e:?}"))?;
                Ok(Bytes::from(body))
            }
            "file" => {
                let dir = self.dir.lock().unwrap().clone().ok_or("no base directory is set")?;
                let path = url.to_file_path().map_err(|_| "not a file path".to_string())?;
                let path = path.canonicalize().map_err(|e| e.to_string())?;
                if !path.starts_with(&dir) {
                    return Err("outside the base directory".to_string());
                }
                std::fs::read(&path).map(Bytes::from).map_err(|e| e.to_string())
            }
            other => Err(format!("{other}: URLs are not loaded")),
        }
    }
}

impl NetProvider for LocalNet {
    fn fetch(&self, _doc_id: usize, request: Request, handler: Box<dyn NetHandler>) {
        let url = request.url.to_string();
        match self.load(&request.url) {
            Ok(bytes) => handler.bytes(url, bytes),
            Err(error) => handler.error(url, error),
        }
    }
}

/// System fonts plus these font files, or `None` (Blitz's default) when there are none.
pub(crate) fn font_context(fonts: &[Vec<u8>]) -> Option<FontContext> {
    use parley::fontique::Blob;
    if fonts.is_empty() {
        return None;
    }
    let mut ctx = FontContext::default();
    for font in fonts {
        let decoded = blitz_dom::decode_font_bytes(font).into_owned();
        ctx.collection.register_fonts(Blob::new(Arc::new(decoded) as _), None);
    }
    Some(ctx)
}

impl Page {
    /// Serve these bytes for `name` (an image, stylesheet or font URL relative to the page).
    /// Affects documents loaded afterwards and resources not fetched yet.
    pub fn add_resource(&mut self, name: &str, bytes: Vec<u8>) {
        self.net.register(name, bytes);
    }

    /// Resolve relative URLs against this directory and allow reading files inside it.
    pub fn set_base_dir(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        self.net.set_base_dir(dir.as_ref())?;
        self.doc.set_base_url(&self.net.base_url());
        Ok(())
    }

    /// Make a font file (TTF, OTF, WOFF, WOFF2) available by its family name, next to the
    /// system fonts. Applies to documents loaded afterwards.
    pub fn add_font(&mut self, bytes: Vec<u8>) {
        self.fonts.push(bytes);
    }
}
```

In `crates/compushady-html/src/lib.rs`, add `mod resources;` after `mod page;`.

In `crates/compushady-html/src/page.rs`:

Add the import:

```rust
use crate::resources::{LocalNet, font_context};
```

Add two fields at the end of `struct Page`:

```rust
    pub(crate) net: Arc<LocalNet>,
    pub(crate) fonts: Vec<Vec<u8>>,
```

Replace `make_doc` with:

```rust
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
```

Replace `Page::new` and `Page::load_html` with:

```rust
    /// An empty page.
    pub fn new(desc: PageDesc) -> Self {
        let net = LocalNet::new();
        Self { doc: make_doc("", &desc, &net, &[]), desc, generation: 0, dirty: true, now: Timestamp::ZERO, net, fonts: Vec::new() }
    }

    /// Replace the document. Node handles of the previous one become stale.
    pub fn load_html(&mut self, html: &str) {
        self.doc = make_doc(html, &self.desc, &self.net, &self.fonts);
        self.generation += 1;
        self.dirty = true;
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html`
Expected: 10 tests in `dom` and 5 in `resources` pass.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady-html
git commit -m "compushady-html: stylesheets, images and fonts from bytes, data URLs and a base directory"
```

---

### Task 4: Pointer input and events

**Files:**
- Create: `crates/compushady-html/src/events.rs`
- Modify: `crates/compushady-html/src/lib.rs`, `crates/compushady-html/src/page.rs`
- Test: `crates/compushady-html/tests/events.rs`

**Interfaces:**
- Consumes: `Page`, `NodeHandle`, `make_doc`, `LocalNet` from Tasks 1 and 3.
- Produces:
  - `pub enum HtmlEvent { Click { node: NodeHandle, id: Option<String> }, Input { node: NodeHandle, id: Option<String>, value: String }, Navigate { url: String, method: String }, Cursor(Option<CursorIcon>) }` (`Clone, Debug, PartialEq`)
  - `pub use blitz_traits::events::MouseEventButton as PointerButton;` and `pub use cursor_icon::CursorIcon;` from the crate root
  - `pub(crate) struct events::EventQueue` implementing `NavigationProvider` and `ShellProvider`, `EventQueue::new() -> Arc<EventQueue>`
  - `Page` gains `pub(crate)` fields `queue: Arc<EventQueue>`, `buttons: MouseEventButtons`
  - `Page::pointer_move(&mut self, x: f32, y: f32)`, `Page::pointer_down(&mut self, x: f32, y: f32, button: PointerButton)`, `Page::pointer_up(&mut self, x: f32, y: f32, button: PointerButton)`, `Page::poll_events(&mut self) -> Vec<HtmlEvent>`
  - `pub(crate) fn Page::dispatch(&mut self, data: UiEventData)` and `pub(crate) fn Page::coords(&self, x: f32, y: f32) -> PointerCoords` (used by Task 5)
  - `make_doc` becomes `make_doc(html, desc, net, fonts, queue: &Arc<EventQueue>)`

`id` is the `id` attribute of the event's target or of its nearest ancestor that has one.

- [ ] **Step 1: Write the failing tests**

Create `crates/compushady-html/tests/events.rs`:

```rust
use std::time::Duration;

use compushady_html::{HtmlEvent, Page, PageDesc, PointerButton};

const HTML: &str = "<html><body style='margin:0'>\
<button id='go' style='position:absolute;left:10px;top:10px;width:100px;height:40px'><span>Go</span></button>\
<a id='link' href='https://example.com/x' style='position:absolute;left:10px;top:100px;width:100px;height:20px;display:block'>link</a>\
<input type='checkbox' id='chk' style='position:absolute;left:10px;top:200px;width:20px;height:20px;margin:0'>\
</body></html>";

fn page(scale: f32) -> Page {
    let mut page = Page::new(PageDesc { width: (800.0 * scale) as u32, height: (600.0 * scale) as u32, scale });
    page.load_html(HTML);
    page.update(Duration::ZERO);
    page.poll_events();
    page
}

fn click(page: &mut Page, x: f32, y: f32) -> Vec<HtmlEvent> {
    page.pointer_move(x, y);
    page.pointer_down(x, y, PointerButton::Main);
    page.pointer_up(x, y, PointerButton::Main);
    page.poll_events()
}

fn clicked_ids(events: &[HtmlEvent]) -> Vec<Option<&str>> {
    events.iter().filter_map(|e| match e { HtmlEvent::Click { id, .. } => Some(id.as_deref()), _ => None }).collect()
}

#[test]
fn clicking_a_button_reports_its_id() {
    let mut page = page(1.0);
    let events = click(&mut page, 30.0, 30.0);
    assert_eq!(clicked_ids(&events), [Some("go")], "the span inside the button resolves to the button's id");
}

#[test]
fn clicking_nothing_reports_no_id() {
    let mut page = page(1.0);
    let events = click(&mut page, 500.0, 500.0);
    assert_eq!(clicked_ids(&events), [None]);
}

#[test]
fn coordinates_are_view_pixels() {
    let mut page = page(2.0);
    assert_eq!(clicked_ids(&click(&mut page, 60.0, 60.0)), [Some("go")]);
    assert_eq!(clicked_ids(&click(&mut page, 300.0, 60.0)), [None], "x=300 is 150 CSS px: right of the button");
}

#[test]
fn a_link_reports_navigation_and_loads_nothing() {
    let mut page = page(1.0);
    let events = click(&mut page, 20.0, 105.0);
    assert!(events.contains(&HtmlEvent::Navigate { url: "https://example.com/x".into(), method: "GET".into() }), "{events:?}");
    assert!(page.query("#go").unwrap().is_some(), "the document is still there");
}

#[test]
fn a_checkbox_reports_its_new_value() {
    let mut page = page(1.0);
    let events = click(&mut page, 15.0, 205.0);
    let values: Vec<_> = events.iter().filter_map(|e| match e { HtmlEvent::Input { id, value, .. } => Some((id.as_deref(), value.as_str())), _ => None }).collect();
    assert_eq!(values, [(Some("chk"), "true")]);
}

#[test]
fn events_are_drained_by_poll() {
    let mut page = page(1.0);
    click(&mut page, 30.0, 30.0);
    assert!(page.poll_events().is_empty());
}

#[test]
fn input_marks_the_page_changed() {
    let mut page = page(1.0);
    assert!(!page.update(Duration::from_millis(16)));
    page.pointer_move(30.0, 30.0);
    assert!(page.update(Duration::from_millis(32)));
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --test events`
Expected: FAIL to compile, `unresolved imports compushady_html::HtmlEvent, compushady_html::PointerButton`.

- [ ] **Step 3: Write the implementation**

Create `crates/compushady-html/src/events.rs`:

```rust
//! Input goes in as pointer, wheel and key calls; what the page did with it comes out of
//! `Page::poll_events`. Blitz does the hit testing, hover, focus and default actions.

use std::sync::{Arc, Mutex};

use blitz_dom::{Document, EventDriver, EventHandler, LocalName, NodeId};
use blitz_traits::events::{
    BlitzPointerEvent, BlitzPointerId, DomEvent, DomEventData, EventState, MouseEventButton, MouseEventButtons, PointerCoords, UiEvent, UiEventData,
};
use blitz_traits::navigation::{NavigationOptions, NavigationProvider};
use blitz_traits::shell::ShellProvider;
use cursor_icon::CursorIcon;

use crate::{NodeHandle, Page};

/// Something the page did in response to input.
#[derive(Clone, Debug, PartialEq)]
pub enum HtmlEvent {
    /// A click. `id` is the `id` attribute of the clicked element or of its nearest ancestor
    /// that has one.
    Click { node: NodeHandle, id: Option<String> },
    /// A form control changed: the text of a text field, `"true"`/`"false"` for a checkbox.
    Input { node: NodeHandle, id: Option<String>, value: String },
    /// A link was clicked or a form submitted. The page loads nothing: the host decides.
    Navigate { url: String, method: String },
    /// The pointer should look like this now (`None`: hidden).
    Cursor(Option<CursorIcon>),
}

/// The events not polled yet. Also what Blitz calls for navigation and cursor changes.
pub(crate) struct EventQueue {
    events: Mutex<Vec<HtmlEvent>>,
    cursor: Mutex<Option<CursorIcon>>,
}

impl EventQueue {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self { events: Mutex::new(Vec::new()), cursor: Mutex::new(Some(CursorIcon::Default)) })
    }

    fn push(&self, event: HtmlEvent) {
        self.events.lock().unwrap().push(event);
    }

    fn drain(&self) -> Vec<HtmlEvent> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

impl NavigationProvider for EventQueue {
    fn navigate_to(&self, options: NavigationOptions) {
        self.push(HtmlEvent::Navigate { url: options.url.to_string(), method: options.method.to_string() });
    }
}

impl ShellProvider for EventQueue {
    fn set_cursor(&self, icon: Option<CursorIcon>) {
        let mut last = self.cursor.lock().unwrap();
        if *last != icon {
            *last = icon;
            self.push(HtmlEvent::Cursor(icon));
        }
    }
}

/// Sees every DOM event Blitz dispatches, before its default action.
struct Collector<'a> {
    queue: &'a EventQueue,
    generation: u32,
}

impl EventHandler for Collector<'_> {
    fn handle_event(&mut self, chain: &[NodeId], event: &mut DomEvent, doc: &mut dyn Document, _state: &mut EventState) {
        let node = NodeHandle { id: event.target, generation: self.generation };
        let id = || {
            let doc = doc.inner();
            // The chain is the target followed by its ancestors.
            chain.iter().find_map(|n| doc.get_node(*n)?.attr(LocalName::from("id")).map(str::to_string))
        };
        match &event.data {
            DomEventData::Click(_) => self.queue.push(HtmlEvent::Click { node, id: id() }),
            DomEventData::Input(input) => self.queue.push(HtmlEvent::Input { node, id: id(), value: input.value.clone() }),
            _ => {}
        }
    }
}

fn button_flag(button: MouseEventButton) -> MouseEventButtons {
    match button {
        MouseEventButton::Main => MouseEventButtons::Primary,
        MouseEventButton::Auxiliary => MouseEventButtons::Auxiliary,
        MouseEventButton::Secondary => MouseEventButtons::Secondary,
        MouseEventButton::Fourth => MouseEventButtons::Fourth,
        MouseEventButton::Fifth => MouseEventButtons::Fifth,
    }
}

impl Page {
    /// View pixels to the CSS pixels Blitz works in.
    pub(crate) fn coords(&self, x: f32, y: f32) -> PointerCoords {
        let (x, y) = (x / self.desc.scale, y / self.desc.scale);
        PointerCoords { page_x: x, page_y: y, screen_x: x, screen_y: y, client_x: x, client_y: y }
    }

    fn pointer(&self, x: f32, y: f32, button: MouseEventButton) -> BlitzPointerEvent {
        BlitzPointerEvent {
            id: BlitzPointerId::MOUSE,
            is_primary: true,
            coords: self.coords(x, y),
            button,
            buttons: self.buttons,
            mods: Default::default(),
            details: Default::default(),
            element: Default::default(),
            active_pointers: Default::default(),
        }
    }

    /// Run one input event through Blitz, and then the events it queued for itself (a click
    /// is queued by the pointer release).
    pub(crate) fn dispatch(&mut self, data: UiEventData) {
        let handler = Collector { queue: &self.queue, generation: self.generation };
        let mut driver = EventDriver::new(&mut self.doc, handler);
        driver.handle_ui_event(UiEvent::new(data, self.now));
        driver.flush_pending_events();
        // Hover, focus and pressed states change how things look; Blitz does not say whether
        // they did, so every input counts as a change.
        self.dirty = true;
    }

    pub fn pointer_move(&mut self, x: f32, y: f32) {
        let event = self.pointer(x, y, MouseEventButton::Main);
        self.dispatch(UiEventData::PointerMove(event));
    }

    pub fn pointer_down(&mut self, x: f32, y: f32, button: MouseEventButton) {
        self.buttons |= button_flag(button);
        let event = self.pointer(x, y, button);
        self.dispatch(UiEventData::PointerDown(event));
    }

    pub fn pointer_up(&mut self, x: f32, y: f32, button: MouseEventButton) {
        self.buttons &= !button_flag(button);
        let event = self.pointer(x, y, button);
        self.dispatch(UiEventData::PointerUp(event));
    }

    /// What happened since the last call, oldest first.
    pub fn poll_events(&mut self) -> Vec<HtmlEvent> {
        self.queue.drain()
    }
}
```

In `crates/compushady-html/src/lib.rs`, add `mod events;` after `mod dom;` and these re-exports after the existing ones:

```rust
pub use blitz_traits::events::MouseEventButton as PointerButton;
pub use cursor_icon::CursorIcon;
pub use events::HtmlEvent;
```

In `crates/compushady-html/src/page.rs`:

Add the imports:

```rust
use blitz_traits::events::MouseEventButtons;

use crate::events::EventQueue;
```

Add two fields at the end of `struct Page`:

```rust
    pub(crate) queue: Arc<EventQueue>,
    /// The pointer buttons held down.
    pub(crate) buttons: MouseEventButtons,
```

Replace `make_doc`, `Page::new` and `Page::load_html` with:

```rust
pub(crate) fn make_doc(html: &str, desc: &PageDesc, net: &Arc<LocalNet>, fonts: &[Vec<u8>], queue: &Arc<EventQueue>) -> HtmlDocument {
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
```

```rust
    /// An empty page.
    pub fn new(desc: PageDesc) -> Self {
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
        }
    }

    /// Replace the document. Node handles of the previous one become stale.
    pub fn load_html(&mut self, html: &str) {
        self.doc = make_doc(html, &self.desc, &self.net, &self.fonts, &self.queue);
        self.generation += 1;
        self.buttons = MouseEventButtons::None;
        self.dirty = true;
    }
```

In `Page::update`, events Blitz queued during resolve (and after resources arrive) must go through our handler, not Blitz's no-op one. Replace the body of `update` with:

```rust
        self.now = Timestamp::from_duration(now);
        // Resources that finished loading (stylesheets, images, fonts).
        self.doc.handle_messages();
        let changed = self.dirty || self.doc.has_changes() || self.doc.is_animating();
        self.doc.resolve_frame(self.now);
        self.flush_events();
        self.doc.clear_changes();
        self.dirty = false;
        changed
```

and add to the `impl Page` block in `events.rs`:

```rust
    /// Dispatch the events the document queued for itself.
    pub(crate) fn flush_events(&mut self) {
        let handler = Collector { queue: &self.queue, generation: self.generation };
        EventDriver::new(&mut self.doc, handler).flush_pending_events();
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html`
Expected: `dom` 10, `resources` 5, `events` 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady-html
git commit -m "compushady-html: pointer input, and clicks, input changes, navigation and cursor as polled events"
```

---

### Task 5: Wheel, keyboard, text input and resize

**Files:**
- Modify: `crates/compushady-html/src/events.rs`, `crates/compushady-html/src/page.rs`, `crates/compushady-html/src/lib.rs`
- Test: `crates/compushady-html/tests/events.rs`, `crates/compushady-html/tests/dom.rs`

**Interfaces:**
- Consumes: `Page::dispatch`, `Page::coords`, `Page { buttons, desc, doc, dirty }`, `page::viewport` from Tasks 1 and 4.
- Produces: `Page::wheel(&mut self, x: f32, y: f32, dx: f32, dy: f32)` (deltas in view pixels), `Page::key(&mut self, key: Key, code: Code, pressed: bool, modifiers: Modifiers)`, `Page::text_input(&mut self, text: &str)`, `Page::resize(&mut self, width: u32, height: u32, scale: f32)`; `pub use keyboard_types::{Code, Key, Modifiers};` from the crate root.

The spec calls the text method `text`; `Page::text` already reads a node's text, so the input method is `text_input`.

- [ ] **Step 1: Write the failing tests**

Append to `crates/compushady-html/tests/events.rs`:

```rust
#[test]
fn typing_into_a_focused_field_reports_its_value() {
    let mut page = Page::new(PageDesc { width: 800, height: 600, scale: 1.0 });
    page.load_html("<html><body style='margin:0'><input id='name' type='text' style='position:absolute;left:10px;top:10px;width:200px;height:30px'></body></html>");
    page.update(Duration::ZERO);
    click(&mut page, 50.0, 25.0);
    page.text_input("a");
    page.text_input("b");
    let values: Vec<_> = page.poll_events().into_iter().filter_map(|e| match e { HtmlEvent::Input { id, value, .. } => Some((id, value)), _ => None }).collect();
    assert_eq!(values, [(Some("name".to_string()), "a".to_string()), (Some("name".to_string()), "ab".to_string())]);
}

#[test]
fn the_wheel_scrolls_what_is_under_the_pointer() {
    let mut page = Page::new(PageDesc { width: 800, height: 600, scale: 1.0 });
    page.load_html("<html><body style='margin:0'><div style='position:absolute;left:0;top:0;width:200px;height:100px;overflow:auto'>\
<div id='inner' style='height:1000px'></div></div></body></html>");
    page.update(Duration::ZERO);
    let inner = page.query("#inner").unwrap().unwrap();
    let before = page.bounds(inner).unwrap().unwrap()[1];
    page.pointer_move(50.0, 50.0);
    page.wheel(50.0, 50.0, 0.0, -120.0);
    page.update(Duration::from_millis(16));
    page.wheel(50.0, 50.0, 0.0, 120.0);
    page.wheel(50.0, 50.0, 0.0, 120.0);
    page.update(Duration::from_millis(32));
    let after = page.bounds(inner).unwrap().unwrap()[1];
    assert_ne!(before, after, "one of the two directions scrolls the content");
}
```

Append to `crates/compushady-html/tests/dom.rs`:

```rust
#[test]
fn resize_relayouts() {
    let mut page = Page::new(PageDesc { width: 800, height: 600, scale: 1.0 });
    page.load_html("<html><body style='margin:0'><div id='half' style='width:50%;height:10px'></div></body></html>");
    page.update(Duration::ZERO);
    let half = page.query("#half").unwrap().unwrap();
    assert_eq!(page.bounds(half).unwrap().unwrap()[2], 400.0);
    page.resize(1000, 600, 1.0);
    assert!(page.update(Duration::from_millis(16)));
    assert_eq!(page.bounds(half).unwrap().unwrap()[2], 500.0);
    assert_eq!(page.desc(), PageDesc { width: 1000, height: 600, scale: 1.0 });
    page.resize(1000, 600, 2.0);
    page.update(Duration::from_millis(32));
    assert_eq!(page.bounds(half).unwrap().unwrap()[2], 500.0, "half of 1000 view pixels at any scale");
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html`
Expected: FAIL to compile, `no method named text_input`, `wheel`, `resize`.

- [ ] **Step 3: Write the implementation**

In `crates/compushady-html/src/events.rs`, extend the `blitz_traits::events` import to:

```rust
use blitz_traits::events::{
    BlitzKeyEvent, BlitzPointerEvent, BlitzPointerId, BlitzWheelDelta, BlitzWheelEvent, DomEvent, DomEventData, EventState, MouseEventButton, MouseEventButtons, PointerCoords, UiEvent,
    UiEventData,
};
use keyboard_types::{Code, Key, KeyState, Location, Modifiers};
```

and append:

```rust
impl Page {
    /// A wheel or trackpad scroll at a position, by `dx`, `dy` view pixels.
    pub fn wheel(&mut self, x: f32, y: f32, dx: f32, dy: f32) {
        let s = self.desc.scale as f64;
        let event = BlitzWheelEvent {
            delta: BlitzWheelDelta::Pixels(dx as f64 / s, dy as f64 / s),
            phase: Default::default(),
            source: Default::default(),
            coords: self.coords(x, y),
            buttons: self.buttons,
            mods: Default::default(),
            element: Default::default(),
        };
        self.dispatch(UiEventData::Wheel(event));
    }

    fn key_event(key: Key, code: Code, pressed: bool, modifiers: Modifiers, text: Option<&str>) -> BlitzKeyEvent {
        BlitzKeyEvent {
            key,
            code,
            modifiers,
            location: Location::Standard,
            is_auto_repeating: false,
            is_composing: false,
            state: if pressed { KeyState::Down } else { KeyState::Up },
            text: text.map(Into::into),
        }
    }

    /// A key press or release, for the focused element (Tab, Enter, arrows, shortcuts).
    /// Printable characters go through [`Page::text_input`].
    pub fn key(&mut self, key: Key, code: Code, pressed: bool, modifiers: Modifiers) {
        let event = Self::key_event(key, code, pressed, modifiers, None);
        self.dispatch(if pressed { UiEventData::KeyDown(event) } else { UiEventData::KeyUp(event) });
    }

    /// Typed text, for the focused element.
    pub fn text_input(&mut self, text: &str) {
        let key = Key::Character(text.into());
        let down = Self::key_event(key.clone(), Code::Unidentified, true, Modifiers::empty(), Some(text));
        self.dispatch(UiEventData::KeyDown(down));
        let up = Self::key_event(key, Code::Unidentified, false, Modifiers::empty(), None);
        self.dispatch(UiEventData::KeyUp(up));
    }
}
```

In `crates/compushady-html/src/page.rs`, add to `impl Page`:

```rust
    /// Change the size in pixels and the scale. The document is kept and laid out again.
    pub fn resize(&mut self, width: u32, height: u32, scale: f32) {
        self.desc = PageDesc { width, height, scale };
        self.doc.set_viewport(viewport(&self.desc));
        self.dirty = true;
    }
```

In `crates/compushady-html/src/lib.rs`, add:

```rust
pub use keyboard_types::{Code, Key, Modifiers};
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html`
Expected: `dom` 11, `resources` 5, `events` 9 tests pass.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady-html
git commit -m "compushady-html: wheel, keys, typed text and resize"
```

---

### Task 6: Reference renderer and the HUD fixture

**Files:**
- Create: `crates/compushady-html/src/reference.rs`, `crates/compushady-html/tests/reference.rs`, `crates/compushady-html/tests/fixtures/hud.html`
- Modify: `crates/compushady-html/src/lib.rs`

**Interfaces:**
- Consumes: `Page { doc, desc }` from Task 1.
- Produces (only with feature `reference`): `Page::render_reference(&mut self) -> Vec<u8>`: `width * height * 4` bytes, RGBA8 with premultiplied alpha, rows top to bottom, of the page as of the last `update`. Stage 2's fidelity tests compare the GPU painter's readback with this.

- [ ] **Step 1: Write the HUD fixture**

Create `crates/compushady-html/tests/fixtures/hud.html` (the page measured in the spec: 5 panels, 24 telemetry rows, 33 changing values):

```html
<!DOCTYPE html><html><head><style>
html, body { margin:0; background: transparent; width:100%; height:100%; font-family: sans-serif; color:#d8ffe0; }
.panel { position:absolute; background: rgba(10,30,20,0.55); border:2px solid rgba(120,255,160,0.8); border-radius:12px; padding:12px 16px; }
#tl { left:24px; top:24px; width:300px; }
#tr { right:24px; top:24px; width:340px; }
#bl { left:24px; bottom:24px; width:420px; }
#br { right:24px; bottom:24px; width:300px; }
#top { left:50%; top:24px; width:600px; margin-left:-300px; text-align:center; }
.big { font-size:56px; font-weight:bold; line-height:1; }
.unit { font-size:18px; opacity:0.7; margin-left:6px; }
.label { font-size:14px; letter-spacing:2px; opacity:0.8; }
.row { display:flex; justify-content:space-between; font-size:14px; padding:2px 0; border-bottom:1px solid rgba(120,255,160,0.15); }
.bar { height:14px; background: rgba(255,255,255,0.12); border-radius:7px; overflow:hidden; margin:6px 0 10px 0; }
.fill { height:100%; background: linear-gradient(90deg,#2fd36b,#e8d44a,#e2533a); border-radius:7px; }
.warn { color:#ffb347; font-weight:bold; }
#cross { position:absolute; left:50%; top:50%; width:80px; height:80px; margin:-40px 0 0 -40px; border:2px solid rgba(120,255,160,0.9); border-radius:50%; }
</style></head><body>
<div id="cross"></div>
<div class="panel" id="tl"><div class="label">AIRSPEED</div><div><span class="big" id="speed">000</span><span class="unit">kt</span></div>
  <div class="label">ALTITUDE</div><div><span class="big" id="alt">00000</span><span class="unit">ft</span></div></div>
<div class="panel" id="top"><div class="label">HEADING</div><div class="big" id="hdg">000</div>
  <div class="bar"><div class="fill" id="hdgbar" style="width:10%"></div></div></div>
<div class="panel" id="tr"><div class="label">TELEMETRY</div><div id="rows"></div></div>
<div class="panel" id="bl"><div class="label">THROTTLE</div><div class="bar"><div class="fill" id="thr" style="width:40%"></div></div>
  <div class="label">FUEL</div><div class="bar"><div class="fill" id="fuel" style="width:80%"></div></div>
  <div class="warn" id="warn">SYSTEMS NOMINAL</div></div>
<div class="panel" id="br"><div class="label">MISSION TIME</div><div class="big" id="clock">00:00.0</div>
  <div class="label">G-LOAD</div><div><span class="big" id="g">1.0</span><span class="unit">g</span></div></div>
</body></html>
```

- [ ] **Step 2: Write the failing tests**

Create `crates/compushady-html/tests/reference.rs`:

```rust
#![cfg(feature = "reference")]

use std::time::Duration;

use compushady_html::{Page, PageDesc};

fn pixel(buffer: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [buffer[i], buffer[i + 1], buffer[i + 2], buffer[i + 3]]
}

fn near(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 2)
}

#[test]
fn solid_and_translucent_boxes() {
    let mut page = Page::new(PageDesc { width: 400, height: 300, scale: 1.0 });
    page.load_html("<html><body style='margin:0;background:transparent'>\
<div style='position:absolute;left:10px;top:10px;width:100px;height:50px;background:#ff0000'></div>\
<div style='position:absolute;left:200px;top:10px;width:100px;height:50px;background:rgba(0,0,255,0.5)'></div>\
</body></html>");
    page.update(Duration::ZERO);
    let buffer = page.render_reference();
    assert_eq!(buffer.len(), 400 * 300 * 4);
    assert_eq!(pixel(&buffer, 400, 60, 35), [255, 0, 0, 255]);
    assert!(near(pixel(&buffer, 400, 250, 35), [0, 0, 128, 128]), "premultiplied half blue, got {:?}", pixel(&buffer, 400, 250, 35));
    assert_eq!(pixel(&buffer, 400, 350, 250), [0, 0, 0, 0], "the page background is transparent");
}

#[test]
fn scale_draws_more_pixels() {
    let mut page = Page::new(PageDesc { width: 800, height: 600, scale: 2.0 });
    page.load_html("<html><body style='margin:0;background:transparent'><div style='position:absolute;left:10px;top:10px;width:100px;height:50px;background:#00ff00'></div></body></html>");
    page.update(Duration::ZERO);
    let buffer = page.render_reference();
    assert_eq!(pixel(&buffer, 800, 210, 110), [0, 255, 0, 255], "CSS (105,55) is inside the box");
    assert_eq!(pixel(&buffer, 800, 230, 110), [0, 0, 0, 0], "CSS (115,55) is outside it");
}

#[test]
fn the_hud_renders() {
    let mut page = Page::new(PageDesc { width: 1920, height: 1080, scale: 1.0 });
    page.load_html(include_str!("fixtures/hud.html"));
    page.update(Duration::ZERO);
    let rows = page.query("#rows").unwrap().unwrap();
    let html: String = (0..24).map(|i| format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>")).collect();
    page.set_inner_html(rows, &html).unwrap();
    let speed = page.query("#speed").unwrap().unwrap();
    page.set_text(speed, "312").unwrap();
    assert!(page.update(Duration::from_millis(16)));
    let buffer = page.render_reference();
    let covered = buffer.chunks_exact(4).filter(|p| p[3] != 0).count() as f64 / (1920.0 * 1080.0);
    assert!((0.15..0.35).contains(&covered), "panels cover about a quarter of the view, got {covered:.2}");
    assert_eq!(pixel(&buffer, 1920, 960, 300), [0, 0, 0, 0], "the middle of the view is clear");
}
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --features reference --test reference`
Expected: FAIL to compile, `no method named render_reference found for struct Page`.

- [ ] **Step 4: Write the implementation**

Create `crates/compushady-html/src/reference.rs`:

```rust
//! The page drawn on the CPU by vello_cpu: what tests compare the GPU painter against.

use anyrender::ImageRenderer;
use anyrender_vello_cpu::VelloCpuImageRenderer;

use crate::Page;

impl Page {
    /// The page as of the last `update`: `width * height * 4` bytes of RGBA8 with
    /// premultiplied alpha, rows top to bottom.
    pub fn render_reference(&mut self) -> Vec<u8> {
        let (width, height, scale) = (self.desc.width, self.desc.height, self.desc.scale as f64);
        let mut buffer = vec![0u8; width as usize * height as usize * 4];
        let mut renderer = VelloCpuImageRenderer::new(width, height);
        let doc = &mut *self.doc;
        renderer.render(|scene| blitz_paint::paint_scene(scene, doc, scale, width, height, 0, 0), &mut buffer);
        buffer
    }
}
```

In `crates/compushady-html/src/lib.rs`, add after `mod page;`:

```rust
#[cfg(feature = "reference")]
mod reference;
```

- [ ] **Step 5: Run every test, with and without the feature**

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html --features reference`
Expected: `dom` 11, `resources` 5, `events` 9, `reference` 3 tests pass.

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo test -p compushady-html`
Expected: `dom` 11, `resources` 5, `events` 9 pass; `reference` has 0 tests.

Run: `CARGO_TARGET_DIR=R:/cs-html-target cargo tree -p compushady-html -e normal | grep -c vello_cpu`
Expected: `0` (the CPU renderer is not a dependency without the feature).

- [ ] **Step 6: Commit**

```bash
git add crates/compushady-html
git commit -m "compushady-html: CPU reference renderer for tests and the HUD fixture"
```
