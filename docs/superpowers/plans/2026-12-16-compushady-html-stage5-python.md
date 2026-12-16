# compushady::html Stage 5 (C ABI and Python) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `pip install compushady[html]`, then `from compushady.html import HtmlView` draws HTML into compushady textures from Python, and `compushady_html_*` does from C.

**Architecture:** The C functions are a feature (`html`) of the existing `compushady-capi` crate. A second wheel, `compushady-html`, carries that same native library built with the feature; `import compushady` loads it in place of its own when both are of the same version. `compushady/html.py` is a thin ctypes module of the main package.

**Tech Stack:** Rust 1.96, Blitz `=0.3.0-beta.7`, ctypes (Python 3.6 and later), setuptools, auditwheel.

**Spec:** `docs/superpowers/specs/2026-12-15-compushady-html-design.md`, section "C ABI and Python" (item 6 of its "Order of work"). Task 5 updates it.

## Global Constraints

- Branch `html-stage5`, from `main` at `85bc7de`. Paths are relative to the repository root.
- Change only the files each task names. Nothing else in compushady; no behaviour change without the `html` feature and without the `compushady-html` package.
- NEVER run `cargo fmt`. Write by hand in the style of the file.
- NEVER run anything on the Windows machine's GPU: it is in use. Python there runs only with `COMPUSHADY_D3D12_WARP=1 COMPUSHADY_BACKEND=d3d12` (the software adapter; no GPU is opened). Never run `examples/html_hud.py` there, nor `release.py test --only windows` (it uses the GPU).
- Windows builds use `-j 3` (`CARGO_BUILD_JOBS=3` for `release.py`) and `CARGO_TARGET_DIR=F:/cs-html-target`. No DXC download may be triggered: `COMPUSHADY_LIB_DIR` points at an existing `third_party/dxc/windows-x64`.
- GPU runs go to the Linux machine, under `flock ~/refcheck/.measure.lock`, and to the Mac, in the html work directories only. No installs, no sudo.
- Python code runs on Python 3.6: no f-strings with `=`, no walrus, no positional-only arguments.
- Commits: short human subjects, no `Co-Authored-By`, no `Generated with`, no AI line. Never push, never upload a wheel. No machine addresses, user names or device serials in committed files.
- `Cargo.lock` gains no package, only the `fontique` line of `compushady`.

## What was tried for this plan

Everything below was written and run before the plan was committed, as a throwaway:

| | Result |
|---|---|
| `compushady_native` on Windows, release | 17.1 MB; 35.3 MB with `html` (Linux 47.0 MB, not stripped; Mac arm64 37.0 MB) |
| Wheels on Windows | `compushady` 17.1 MB, `compushady_html` 13.2 MB |
| `test/test_html.py` (9 tests) | pass on D3D12 (software adapter), Vulkan and wgpu on Linux, Metal, Vulkan and wgpu on the Mac |
| Both wheels in a fresh environment, smoke test with a page | pass on Python 3.14 and 3.6 (Windows, software adapter) |
| A `compushady-html` of another version, or uninstalled | `import compushady` works with its own library (a warning for another version) |
| `examples/html_hud.py`, 120 frames on the Mac | runs on Metal and Vulkan; nobody looked at the window, no input was sent |
| The changed `release.py` | compiles; its builds have not been run |

Three things this found, which the code below already answers:

- **Blitz's document is not `Send`** (the compiler names two trait objects in it, one of them in Stylo). A view is therefore refused on any thread but its own, and one freed elsewhere (Python's garbage collector) waits for its own thread.
- **The html build links `libfontconfig.so.1` on Linux**, which the manylinux image lacks. `fontique`'s `fontconfig-dlopen` feature loads it at run time; `ldd` then shows only libc, libm, libstdc++ and libgcc.
- **Node ids are 64 bits and restart with each document**, so a node needs the document's number as well: a struct in C, one int in Python.

## Departures from the spec

| Spec | This plan | Why |
|---|---|---|
| A separate cdylib that adopts the caller's device | One library, built with or without `html` | With two copies of compushady `draw` into the caller's command list is impossible, every target has to be exported and adopted, and wgpu devices cannot be adopted |
| "A thin module in the main package that loads an optional native wheel" | `import compushady` loads the library, the module finds its functions | The library has to be chosen before the first device exists |

The price: installing `compushady-html` replaces the native library for all of compushady in that environment, and 17 MB are on disk twice.

## Files

| File | Job | Task |
|---|---|---|
| `crates/compushady/src/html/dom.rs` | `NodeHandle::to_raw`, `from_raw` | 1 |
| `crates/compushady/Cargo.toml`, `Cargo.lock` | fontconfig at run time | 1 |
| `crates/compushady-capi/src/html.rs` (new), `lib.rs`, `Cargo.toml` | the C functions | 1 |
| `python/compushady/html.py` (new), `test/test_html.py` (new) | the Python module | 2 |
| `python/compushady/_native.py`, `setup.py`, `python-html/` (new), `test/test_html_package.py` (new) | the second wheel and which library is loaded | 3 |
| `scripts/release.py`, `scripts/release_smoke.py` | building, testing, publishing both wheels | 4 |
| `examples/html_hud.py` (new), `README.md`, the spec | example and documentation | 5 |

Diffs below are against the branch as each task finds it; line numbers may have moved.

---

### Task 1: The C functions

**Files:**
- Modify: `crates/compushady/src/html/dom.rs`, `crates/compushady/Cargo.toml`, `Cargo.lock`, `crates/compushady-capi/Cargo.toml`, `crates/compushady-capi/src/lib.rs`
- Create: `crates/compushady-capi/src/html.rs` (its test is in it)

**Interfaces:**
- Consumes: `compushady::html` (`HtmlView`, `HtmlDesc`, `DrawDesc`, `HtmlEvent`, ...); from `lib.rs` `guard`, `obj`, `out`, `put`, `free`, `str_arg`, `bytes_arg`, `c_string`, `value_error`, `set_error`, `fail`, `Check`, `with_list`.
- Produces: `NodeHandle::to_raw(self) -> (u64, u32)`, `NodeHandle::from_raw(node: u64, document: u32) -> Self`; every `compushady_html_*` function of the file, with the structs Task 2 mirrors.

- [ ] **Step 1: Write the test.** Create `html.rs` with its `#[cfg(test)]` module only, add the feature and `mod html;`. Run
  `CARGO_TARGET_DIR=F:/cs-html-target cargo test --locked -j 3 -p compushady-capi --features html html`
  Expected: it does not compile (`event_list` not found).

- [ ] **Step 2: The changes to existing files**

````diff
diff --git a/Cargo.lock b/Cargo.lock
--- a/Cargo.lock
+++ b/Cargo.lock
@@ -633,6 +633,7 @@ dependencies = [
  "data-url",
  "drm",
  "flate2",
+ "fontique",
  "gilrs",
  "hidapi",
  "jpeg-encoder",
diff --git a/crates/compushady-capi/Cargo.toml b/crates/compushady-capi/Cargo.toml
--- a/crates/compushady-capi/Cargo.toml
+++ b/crates/compushady-capi/Cargo.toml
@@ -17,6 +17,8 @@ crate-type = ["cdylib"]
 [features]
 # Gamepads on Linux: they need libudev (headers to build, libudev.so.1 to run). Windows and macOS always have them.
 gamepad = ["compushady/utils-gamepad"]
+# HTML pages (compushady::html): the library of the compushady-html package. Needs Rust 1.96.
+html = ["compushady/html"]
 
 [dependencies]
 compushady = { workspace = true, features = ["vulkan", "d3d12", "metal", "wgpu", "kms", "naga", "dxc", "spirv-cross"] }
diff --git a/crates/compushady-capi/src/lib.rs b/crates/compushady-capi/src/lib.rs
--- a/crates/compushady-capi/src/lib.rs
+++ b/crates/compushady-capi/src/lib.rs
@@ -34,6 +34,8 @@ use compushady::shaders::IncludeResolver;
 use compushady::{BackendKind, BackendOptions};
 
 mod dlpack;
+#[cfg(feature = "html")]
+mod html;
 mod utils;
 #[cfg(any(windows, target_os = "macos", all(target_os = "linux", feature = "gamepad")))]
 mod utils_gamepad;
diff --git a/crates/compushady/Cargo.toml b/crates/compushady/Cargo.toml
--- a/crates/compushady/Cargo.toml
+++ b/crates/compushady/Cargo.toml
@@ -45,7 +45,7 @@ utils-gamepad = ["dep:gilrs"]
 utils-hid = ["dep:hidapi"]
 # compushady::html: HTML and CSS pages (Blitz) drawn into textures. Needs Rust 1.96 (Blitz); not on wasm32.
 # The painter's WGSL goes through naga on every backend, DXC on D3D12 and SPIRV-Cross on Metal.
-html = ["dep:blitz-dom", "dep:blitz-html", "dep:blitz-traits", "dep:blitz-paint", "dep:anyrender", "dep:peniko", "dep:kurbo", "dep:skrifa", "dep:bytemuck", "dep:parley", "dep:keyboard-types", "dep:cursor-icon", "dep:url", "dep:bytes", "dep:data-url", "naga", "dxc", "spirv-cross"]
+html = ["dep:blitz-dom", "dep:blitz-html", "dep:blitz-traits", "dep:blitz-paint", "dep:anyrender", "dep:peniko", "dep:kurbo", "dep:skrifa", "dep:bytemuck", "dep:parley", "dep:keyboard-types", "dep:cursor-icon", "dep:url", "dep:bytes", "dep:data-url", "dep:fontique", "naga", "dxc", "spirv-cross"]
 # The CPU renderer (vello_cpu) that the html tests compare the GPU painter against. Not for run time.
 html-reference = ["html", "dep:anyrender_vello_cpu"]
 
@@ -106,6 +106,8 @@ winit = { workspace = true, optional = true, features = ["android-native-activit
 wgpu = { workspace = true, optional = true, features = ["fragile-send-sync-non-atomic-wasm"] }
 
 [target.'cfg(target_os = "linux")'.dependencies]
+# For its feature alone: the system's fontconfig is loaded at run time, not linked.
+fontique = { version = "0.14", optional = true, default-features = false, features = ["fontconfig-dlopen"] }
 hidapi = { workspace = true, optional = true, features = ["linux-native-basic-udev"] }
 drm = { workspace = true, optional = true }
 libc = { workspace = true, optional = true }
diff --git a/crates/compushady/src/html/dom.rs b/crates/compushady/src/html/dom.rs
--- a/crates/compushady/src/html/dom.rs
+++ b/crates/compushady/src/html/dom.rs
@@ -9,6 +9,19 @@ pub struct NodeHandle {
     pub(crate) generation: u32,
 }
 
+impl NodeHandle {
+    /// The handle as two numbers (the node, then its document), for handing it through another
+    /// language. Not for storing: they mean nothing to another view.
+    pub fn to_raw(self) -> (u64, u32) {
+        (self.id.as_u64(), self.generation)
+    }
+
+    /// The handle [`to_raw`](Self::to_raw) gave. Other numbers make a stale handle.
+    pub fn from_raw(node: u64, document: u32) -> Self {
+        Self { id: NodeId::from_u64(node), generation: document }
+    }
+}
+
 impl Page {
     pub(crate) fn handle(&self, id: NodeId) -> NodeHandle {
         NodeHandle {
````

`Cargo.lock` is updated by `cargo metadata --offline --format-version 1 > /dev/null`; check with `git diff Cargo.lock` that one line was added.

- [ ] **Step 3: `crates/compushady-capi/src/html.rs`**

````rust
//! compushady::html over the C ABI (feature `html`): HTML pages drawn into textures.
//!
//! - A view is used on the thread that made it (`COMPUSHADY_ERROR_VALUE` elsewhere): Blitz's document
//!   is not `Send`. `compushady_html_free` alone may be called on any thread.
//! - Strings and event lists given out are owned by the caller: `compushady_string_free` and
//!   `compushady_html_events_free`.
//! - Positions and sizes are in view pixels.

use super::*;
use cs::html::{Code, DrawDesc, Error, HtmlDesc, HtmlEvent, HtmlView, Key, Modifiers, NodeHandle, PointerButton};
use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::thread::ThreadId;
use std::time::Duration;

/// A view; free it with `compushady_html_free`.
pub struct CompushadyHtmlView {
    /// The only thread that touches the fields below.
    owner: ThreadId,
    view: RefCell<HtmlView>,
    /// A call panicked: the view may be half changed, and is refused from then on.
    failed: Cell<bool>,
}

/// A view freed on a thread that is not its own (Python's garbage collector runs on any).
struct Orphan(*mut CompushadyHtmlView);
// Only `owner` is read elsewhere; the view is dropped on its own thread.
unsafe impl Send for Orphan {}

static ORPHANS: Mutex<Vec<Orphan>> = Mutex::new(Vec::new());

/// Drops the views of this thread that were freed on another one.
fn drop_orphans() {
    let me = std::thread::current().id();
    let mine: Vec<Orphan> = {
        let mut all = ORPHANS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest) = std::mem::take(&mut *all).into_iter().partition(|o| unsafe { (*o.0).owner } == me);
        *all = rest;
        mine
    };
    for o in mine {
        unsafe { free(o.0) };
    }
}

#[repr(C)]
pub struct CompushadyHtmlDesc {
    pub width: u32,
    pub height: u32,
    /// View pixels per CSS pixel.
    pub scale: f32,
    /// First side of the mask atlas in pixels; 0 = 1024.
    pub atlas_size: u32,
}

/// A node of the document that was loaded when it was found. Compare both fields.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadyHtmlNode {
    pub id: u64,
    pub document: u64,
}

#[repr(C)]
pub struct CompushadyHtmlDrawDesc {
    /// Where the page's top left corner goes on the target.
    pub x: i32,
    pub y: i32,
    /// Not 0: clear the target to `clear_color` first.
    pub clear: u32,
    pub clear_color: [f32; 4],
    /// Multiplier of the linear colour on sRGB and float targets (1.0: none).
    pub white_scale: f32,
}

pub const COMPUSHADY_HTML_EVENT_CLICK: u32 = 1;
pub const COMPUSHADY_HTML_EVENT_INPUT: u32 = 2;
pub const COMPUSHADY_HTML_EVENT_NAVIGATE: u32 = 3;
pub const COMPUSHADY_HTML_EVENT_CURSOR: u32 = 4;

pub const COMPUSHADY_HTML_SHIFT: u32 = 1;
pub const COMPUSHADY_HTML_CONTROL: u32 = 2;
pub const COMPUSHADY_HTML_ALT: u32 = 4;
pub const COMPUSHADY_HTML_META: u32 = 8;

/// One event. The strings live until `compushady_html_events_free`.
#[repr(C)]
pub struct CompushadyHtmlEvent {
    /// `COMPUSHADY_HTML_EVENT_*`.
    pub kind: u32,
    /// Click and input: the target. Zeroes otherwise.
    pub node: CompushadyHtmlNode,
    /// Click and input: the `id` of the target or of its nearest ancestor with one; or NULL.
    pub id: *const c_char,
    /// Input: the new value. Navigate: the URL. Cursor: its CSS name, NULL = hidden.
    pub value: *const c_char,
    /// Navigate: the HTTP method.
    pub method: *const c_char,
}

/// The events of one `compushady_html_poll_events`.
pub struct CompushadyHtmlEvents {
    events: Vec<CompushadyHtmlEvent>,
    /// What the pointers in `events` point at.
    _strings: Vec<CString>,
}

fn html_fail(e: Error) -> i32 {
    match e {
        Error::Gpu(e) => fail(e),
        Error::Resource(_) => set_error(COMPUSHADY_ERROR_IO, e.to_string()),
        e => set_error(COMPUSHADY_ERROR_VALUE, e.to_string()),
    }
}

impl<T> Check<T> for cs::html::Result<T> {
    fn check(self) -> Result<T, i32> {
        self.map_err(html_fail)
    }
}

/// Runs `f` on the view. Refused on another thread, and after a call that panicked.
unsafe fn with_view<R>(view: *const CompushadyHtmlView, f: impl FnOnce(&mut HtmlView) -> Result<R, i32>) -> Result<R, i32> {
    let v = unsafe { obj(view)? };
    if v.owner != std::thread::current().id() {
        return Err(value_error("an HTML view is used on the thread that made it".into()));
    }
    if v.failed.replace(true) {
        return Err(set_error(COMPUSHADY_ERROR_BACKEND, "an earlier call on this HTML view failed inside: make a new view".into()));
    }
    let r = f(&mut v.view.borrow_mut());
    v.failed.set(false); // not reached when `f` panics
    r
}

unsafe fn node_arg(node: *const CompushadyHtmlNode) -> Result<NodeHandle, i32> {
    let n = unsafe { obj(node)? };
    // A document number that never was is a stale node, as an old one.
    Ok(NodeHandle::from_raw(n.id, u32::try_from(n.document).unwrap_or(u32::MAX)))
}

fn node_out(node: NodeHandle) -> CompushadyHtmlNode {
    let (id, document) = node.to_raw();
    CompushadyHtmlNode { id, document: document as u64 }
}

unsafe fn data_arg<'a>(data: *const u8, size: usize) -> Result<&'a [u8], i32> {
    if data.is_null() && size != 0 {
        return Err(value_error("NULL data".into()));
    }
    Ok(unsafe { bytes_arg(data, size) })
}

/// A view with an empty page. `COMPUSHADY_ERROR_UNSUPPORTED` when the device cannot run the painter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_create(device: *const CompushadyDevice, desc: *const CompushadyHtmlDesc, view: *mut *mut CompushadyHtmlView) -> i32 {
    guard(|| {
        let (d, desc) = unsafe { (obj(device)?, obj(desc)?) };
        if view.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let atlas_size = if desc.atlas_size == 0 { HtmlDesc::default().atlas_size } else { desc.atlas_size };
        let v = HtmlView::new(&d.0, HtmlDesc { width: desc.width, height: desc.height, scale: desc.scale, atlas_size }).check()?;
        drop_orphans();
        unsafe { out(view, CompushadyHtmlView { owner: std::thread::current().id(), view: RefCell::new(v), failed: Cell::new(false) }) }
    })
}

/// On any thread; on another than the view's, the view goes at its own thread's next
/// `compushady_html_create`, `_update` or `_free`. Lists that `compushady_html_draw` recorded into
/// keep what they use: the view may go first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_free(view: *mut CompushadyHtmlView) {
    guard(|| {
        drop_orphans();
        match unsafe { view.as_ref() } {
            Some(v) if v.owner != std::thread::current().id() => ORPHANS.lock().unwrap_or_else(|e| e.into_inner()).push(Orphan(view)),
            _ => unsafe { free(view) },
        }
        Ok(())
    });
}

/// Replace the document. Nodes of the previous one become stale (`COMPUSHADY_ERROR_VALUE`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_load(view: *const CompushadyHtmlView, html: *const c_char) -> i32 {
    guard(|| unsafe {
        let html = str_arg(html)?;
        with_view(view, |v| {
            v.load_html(html);
            Ok(())
        })
    })
}

/// Change the size in pixels and the scale; the document is kept.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_resize(view: *const CompushadyHtmlView, width: u32, height: u32, scale: f32) -> i32 {
    guard(|| unsafe {
        with_view(view, |v| {
            v.resize(width, height, scale);
            Ok(())
        })
    })
}

/// Serve a copy of these bytes for `name` (a URL as the HTML writes it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_add_resource(view: *const CompushadyHtmlView, name: *const c_char, data: *const u8, size: usize) -> i32 {
    guard(|| unsafe {
        let (name, data) = (str_arg(name)?, data_arg(data, size)?);
        with_view(view, |v| {
            v.add_resource(name, data.to_vec());
            Ok(())
        })
    })
}

/// Make a copy of this font file available by its family name to documents loaded afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_add_font(view: *const CompushadyHtmlView, data: *const u8, size: usize) -> i32 {
    guard(|| unsafe {
        let data = data_arg(data, size)?;
        with_view(view, |v| {
            v.add_font(data.to_vec());
            Ok(())
        })
    })
}

/// Resolve relative URLs of documents loaded afterwards against this directory, and allow
/// reading files inside it. `COMPUSHADY_ERROR_IO` when it cannot be used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_set_base_dir(view: *const CompushadyHtmlView, path: *const c_char) -> i32 {
    guard(|| unsafe {
        let path = str_arg(path)?;
        with_view(view, |v| v.set_base_dir(path).check())
    })
}

/// The first element matching a CSS selector: `*found` is 0, and `*node` untouched, for none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_query(view: *const CompushadyHtmlView, selector: *const c_char, node: *mut CompushadyHtmlNode, found: *mut u32) -> i32 {
    guard(|| unsafe {
        let selector = str_arg(selector)?;
        let n = with_view(view, |v| v.query(selector).check())?;
        if let Some(n) = n {
            put(node, node_out(n))?;
        }
        put(found, n.is_some() as u32)
    })
}

/// Every element matching a CSS selector, in document order. Writes at most `capacity` nodes and
/// the number there are to `*count` (`nodes` may be NULL with `capacity` 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_query_all(view: *const CompushadyHtmlView, selector: *const c_char, nodes: *mut CompushadyHtmlNode, capacity: usize, count: *mut usize) -> i32 {
    guard(|| unsafe {
        let selector = str_arg(selector)?;
        if nodes.is_null() && capacity != 0 {
            return Err(value_error("NULL nodes".into()));
        }
        let all = with_view(view, |v| v.query_all(selector).check())?;
        for (i, n) in all.iter().take(capacity).enumerate() {
            nodes.add(i).write(node_out(*n));
        }
        put(count, all.len())
    })
}

/// The text inside a node; free `*text` with `compushady_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_text(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, text: *mut *mut c_char) -> i32 {
    guard(|| unsafe {
        let node = node_arg(node)?;
        let t = with_view(view, |v| v.text(node).check())?;
        if text.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        *text = c_string(&t).into_raw();
        Ok(())
    })
}

/// An attribute's value, NULL when the element does not have it; free it with
/// `compushady_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_attribute(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, name: *const c_char, value: *mut *mut c_char) -> i32 {
    guard(|| unsafe {
        let (node, name) = (node_arg(node)?, str_arg(name)?);
        let a = with_view(view, |v| v.attribute(node, name).check())?;
        if value.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        *value = a.map_or(ptr::null_mut(), |a| c_string(&a).into_raw());
        Ok(())
    })
}

/// x, y, width and height as of the last update into `bounds[4]`; `*found` is 0 for a node
/// without a box.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_bounds(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, bounds: *mut f32, found: *mut u32) -> i32 {
    guard(|| unsafe {
        let node = node_arg(node)?;
        let b = with_view(view, |v| v.bounds(node).check())?;
        if let Some(b) = b {
            put(bounds as *mut [f32; 4], b)?;
        }
        put(found, b.is_some() as u32)
    })
}

/// Replace what is inside an element with this text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_set_text(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, text: *const c_char) -> i32 {
    guard(|| unsafe {
        let (node, text) = (node_arg(node)?, str_arg(text)?);
        with_view(view, |v| v.set_text(node, text).check())
    })
}

/// Set an attribute; a NULL `value` removes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_set_attribute(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, name: *const c_char, value: *const c_char) -> i32 {
    guard(|| unsafe {
        let (node, name) = (node_arg(node)?, str_arg(name)?);
        let value = if value.is_null() { None } else { Some(str_arg(value)?) };
        with_view(view, |v| match value {
            Some(value) => v.set_attribute(node, name, value).check(),
            None => v.remove_attribute(node, name).check(),
        })
    })
}

/// Set one property of the element's inline style.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_set_style(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, property: *const c_char, value: *const c_char) -> i32 {
    guard(|| unsafe {
        let (node, property, value) = (node_arg(node)?, str_arg(property)?, str_arg(value)?);
        with_view(view, |v| v.set_style(node, property, value).check())
    })
}

/// Replace what is inside an element with parsed HTML.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_set_inner_html(view: *const CompushadyHtmlView, node: *const CompushadyHtmlNode, html: *const c_char) -> i32 {
    guard(|| unsafe {
        let (node, html) = (node_arg(node)?, str_arg(html)?);
        with_view(view, |v| v.set_inner_html(node, html).check())
    })
}

/// Style and layout for time `now_ns` (nanoseconds since the view was made; it never goes
/// back). `*changed` (may be NULL) is not 0 when the page may look different.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_update(view: *const CompushadyHtmlView, now_ns: u64, changed: *mut u32) -> i32 {
    guard(|| unsafe {
        let c = with_view(view, |v| Ok(v.update(Duration::from_nanos(now_ns))))?;
        drop_orphans();
        if let Some(out) = changed.as_mut() {
            *out = c as u32;
        }
        Ok(())
    })
}

unsafe fn draw_desc(desc: *const CompushadyHtmlDrawDesc) -> DrawDesc {
    match unsafe { desc.as_ref() } {
        Some(d) => DrawDesc { x: d.x, y: d.y, clear: (d.clear != 0).then_some(d.clear_color), white_scale: d.white_scale },
        None => DrawDesc::default(),
    }
}

/// Record the page into `list`, over what `target` holds (`desc` NULL: at 0, 0, no clear).
/// Submit the lists in the order they were drawn, with at most three repaints pending on the
/// GPU. After an error discard the list; after a list is dropped or fails, call
/// `compushady_html_invalidate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_draw(view: *const CompushadyHtmlView, list: *mut CompushadyCommandList, target: *const CompushadyResource, desc: *const CompushadyHtmlDrawDesc) -> i32 {
    guard(|| unsafe {
        let (t, desc) = (obj(target)?, draw_desc(desc));
        with_view(view, |v| with_list(list, |l| v.draw(l, &t.0, desc).check()))
    })
}

/// Draw the page into `target` now, and wait for it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_render_to(view: *const CompushadyHtmlView, target: *const CompushadyResource, desc: *const CompushadyHtmlDrawDesc) -> i32 {
    guard(|| unsafe {
        let (t, desc) = (obj(target)?, draw_desc(desc));
        with_view(view, |v| v.render_to(&t.0, desc).check())
    })
}

/// Forget what earlier draws put on the GPU: for when a list they recorded into was dropped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_invalidate(view: *const CompushadyHtmlView) -> i32 {
    guard(|| unsafe {
        with_view(view, |v| {
            v.invalidate();
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_pointer_move(view: *const CompushadyHtmlView, x: f32, y: f32) -> i32 {
    guard(|| unsafe {
        with_view(view, |v| {
            v.pointer_move(x, y);
            Ok(())
        })
    })
}

/// A button (0 left, 1 right, 2 middle, 3 back, 4 forward) pressed (`pressed` not 0) or released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_pointer_button(view: *const CompushadyHtmlView, x: f32, y: f32, button: u32, pressed: u32) -> i32 {
    guard(|| unsafe {
        let button = match button {
            0 => PointerButton::Main,
            1 => PointerButton::Secondary,
            2 => PointerButton::Auxiliary,
            3 => PointerButton::Fourth,
            4 => PointerButton::Fifth,
            b => return Err(value_error(format!("unknown pointer button {b}"))),
        };
        with_view(view, |v| {
            if pressed != 0 { v.pointer_down(x, y, button) } else { v.pointer_up(x, y, button) }
            Ok(())
        })
    })
}

/// Scroll what is at `x`, `y` by `dx`, `dy` pixels; a positive `dy` scrolls toward the top.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_wheel(view: *const CompushadyHtmlView, x: f32, y: f32, dx: f32, dy: f32) -> i32 {
    guard(|| unsafe {
        with_view(view, |v| {
            v.wheel(x, y, dx, dy);
            Ok(())
        })
    })
}

/// A key pressed or released for the focused element. `key` is a web `KeyboardEvent.key` name
/// ("Enter", "ArrowLeft", "a"), `code` a `KeyboardEvent.code` name or NULL (the one called as
/// the key, if any), `modifiers` a sum of `COMPUSHADY_HTML_SHIFT` and the like.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_key(view: *const CompushadyHtmlView, key: *const c_char, code: *const c_char, pressed: u32, modifiers: u32) -> i32 {
    guard(|| unsafe {
        let name = str_arg(key)?;
        let key: Key = name.parse().map_err(|_| value_error(format!("unknown key {name:?}")))?;
        let code = if code.is_null() {
            name.parse().unwrap_or(Code::Unidentified)
        } else {
            let code = str_arg(code)?;
            code.parse().map_err(|_| value_error(format!("unknown key code {code:?}")))?
        };
        let mut mods = Modifiers::empty();
        for (bit, m) in [(COMPUSHADY_HTML_SHIFT, Modifiers::SHIFT), (COMPUSHADY_HTML_CONTROL, Modifiers::CONTROL), (COMPUSHADY_HTML_ALT, Modifiers::ALT), (COMPUSHADY_HTML_META, Modifiers::META)] {
            if modifiers & bit != 0 {
                mods |= m;
            }
        }
        if modifiers > 15 {
            return Err(value_error(format!("unknown modifiers {modifiers:#x}")));
        }
        with_view(view, |v| {
            v.key(key, code, pressed != 0, mods);
            Ok(())
        })
    })
}

/// Typed text for the focused element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_text_input(view: *const CompushadyHtmlView, text: *const c_char) -> i32 {
    guard(|| unsafe {
        let text = str_arg(text)?;
        with_view(view, |v| {
            v.text_input(text);
            Ok(())
        })
    })
}

fn event_list(events: Vec<HtmlEvent>) -> CompushadyHtmlEvents {
    let mut strings = Vec::new();
    // The CString heap buffers do not move when the vector does.
    let mut keep = |s: &str| {
        let s = c_string(s);
        let p = s.as_ptr();
        strings.push(s);
        p
    };
    let none = CompushadyHtmlNode { id: 0, document: 0 };
    let mut list = Vec::with_capacity(events.len());
    for e in events {
        let mut event = CompushadyHtmlEvent { kind: 0, node: none, id: ptr::null(), value: ptr::null(), method: ptr::null() };
        match e {
            HtmlEvent::Click { node, id } => {
                event.kind = COMPUSHADY_HTML_EVENT_CLICK;
                event.node = node_out(node);
                event.id = id.map_or(ptr::null(), |s| keep(&s));
            }
            HtmlEvent::Input { node, id, value } => {
                event.kind = COMPUSHADY_HTML_EVENT_INPUT;
                event.node = node_out(node);
                event.id = id.map_or(ptr::null(), |s| keep(&s));
                event.value = keep(&value);
            }
            HtmlEvent::Navigate { url, method } => {
                event.kind = COMPUSHADY_HTML_EVENT_NAVIGATE;
                event.value = keep(&url);
                event.method = keep(&method);
            }
            HtmlEvent::Cursor(icon) => {
                event.kind = COMPUSHADY_HTML_EVENT_CURSOR;
                event.value = icon.map_or(ptr::null(), |i| keep(i.name()));
            }
            _ => continue,
        }
        list.push(event);
    }
    CompushadyHtmlEvents { events: list, _strings: strings }
}

/// Takes what happened since the last call, oldest first: `*count` events at `*events`, valid
/// until `*list` is freed with `compushady_html_events_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_poll_events(view: *const CompushadyHtmlView, list: *mut *mut CompushadyHtmlEvents, events: *mut *const CompushadyHtmlEvent, count: *mut usize) -> i32 {
    guard(|| unsafe {
        if list.is_null() || events.is_null() || count.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let polled = Box::new(event_list(with_view(view, |v| Ok(v.poll_events()))?));
        *events = polled.events.as_ptr();
        *count = polled.events.len();
        *list = Box::into_raw(polled);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_html_events_free(list: *mut CompushadyHtmlEvents) {
    unsafe { free(list) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_strings_live_in_the_list() {
        let node = NodeHandle::from_raw(5, 2);
        let list = event_list(vec![
            HtmlEvent::Click { node, id: Some("ok".into()) },
            HtmlEvent::Input { node, id: None, value: "a\0b".into() },
            HtmlEvent::Navigate { url: "app:go".into(), method: "GET".into() },
            HtmlEvent::Cursor(None),
        ]);
        let text = |p: *const c_char| (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string());
        let seen: Vec<_> = list.events.iter().map(|e| (e.kind, (e.node.id, e.node.document), text(e.id), text(e.value), text(e.method))).collect();
        let s = |s: &str| Some(s.to_string());
        assert_eq!(seen[0], (COMPUSHADY_HTML_EVENT_CLICK, (5, 2), s("ok"), None, None));
        assert_eq!(seen[1], (COMPUSHADY_HTML_EVENT_INPUT, (5, 2), None, s("a b"), None));
        assert_eq!(seen[2], (COMPUSHADY_HTML_EVENT_NAVIGATE, (0, 0), None, s("app:go"), s("GET")));
        assert_eq!(seen[3], (COMPUSHADY_HTML_EVENT_CURSOR, (0, 0), None, None, None));
    }
}
````

- [ ] **Step 4: Run the test again.** The command of step 1. Expected: `event_strings_live_in_the_list ... ok`.

- [ ] **Step 5: Nothing changed without the feature**

  `COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 CARGO_TARGET_DIR=F:/cs-html-target cargo test --locked -j 3 -p compushady-capi -- --skip tlas_` passes (the ray tracing tests crash on the software adapter, on main too), and `cargo test --locked -j 3 -p compushady --features html-reference --lib html::` still passes its 80 tests.
  On Linux: `cargo build --release --locked -p compushady-capi --features html && ldd target/release/libcompushady_native.so`. Expected: no `libfontconfig`. Then the text documents still match, under the lock: `COMPUSHADY_HTML_GPU=1 COMPUSHADY_TEST_DEBUG=1 cargo test -p compushady --features html-reference --test html_fidelity -- --test-threads=1` passes its 14 tests.

- [ ] **Step 6: Commit** the six files: `html: C API`

---

### Task 2: compushady.html

**Files:**
- Create: `python/compushady/html.py`, `test/test_html.py`

**Interfaces:**
- Consumes: the functions and structs of Task 1; from `_native`: `_lib`, `_sig`, `_check`, `_Handle`, `_take_string` and the type names.
- Produces: `HtmlView(width, height, scale=1.0, atlas_size=0, device=None)` with `load_html`, `resize`, `add_resource`, `add_font`, `set_base_dir`, `query`, `query_all`, `text`, `attribute`, `bounds`, `set_text`, `set_attribute`, `remove_attribute`, `set_style`, `set_inner_html`, `update(now=None)`, `draw(command_list, target, x=0, y=0, clear=None, white_scale=1.0)`, `render_to(target, ...)`, `invalidate`, `pointer_move`, `pointer_down`, `pointer_up`, `wheel`, `key`, `text_input`, `poll_events`; the namedtuples `Click(node, id)`, `Input(node, id, value)`, `Navigate(url, method)`, `Cursor(name)`. Importing raises `ImportError` when the library has no HTML.

- [ ] **Step 1: `test/test_html.py`**

````python
import threading
import unittest

import compushady
import compushady.config
from compushady import Buffer, CommandList, Texture2D, HEAP_READBACK
from compushady.formats import R8G8B8A8_UNORM, R8_UNORM

compushady.config.set_debug(True)

try:
    from compushady.html import Click, Cursor, HtmlView, Input, Navigate
except ImportError as e:
    raise unittest.SkipTest(str(e))

BOX = """<style>html, body { margin: 0 } #box { position: absolute; left: 8px; top: 4px;
width: 16px; height: 8px; background: #f00 }</style><div id=box></div>"""


def pixels(texture):
    """The texture's rows, each a list of 4-byte pixels."""
    readback = Buffer(texture.size, HEAP_READBACK)
    texture.copy_to(readback)
    data, pitch = readback.readback(), texture.row_pitch
    return [[data[y * pitch + x * 4:y * pitch + x * 4 + 4] for x in range(texture.width)] for y in range(texture.height)]


class HtmlTests(unittest.TestCase):
    def view(self, html, width=64, height=32, **kwargs):
        view = HtmlView(width, height, **kwargs)
        view.load_html(html)
        self.assertTrue(view.update(0))
        return view

    def test_render_to(self):
        target = Texture2D(64, 32, R8G8B8A8_UNORM)
        self.view(BOX).render_to(target, clear=(0, 0, 1, 1))
        rows = pixels(target)
        red, blue = b"\xff\x00\x00\xff", b"\x00\x00\xff\xff"
        for y in range(32):
            for x in range(64):
                inside = 8 <= x < 24 and 4 <= y < 12
                self.assertEqual(rows[y][x], red if inside else blue, (x, y))

    def test_draw_records_over_the_target(self):
        target = Texture2D(64, 32, R8G8B8A8_UNORM)
        view = self.view(BOX)
        view.render_to(target, clear=(0, 1, 0, 1))
        view.set_style(view.query("#box"), "background", "#00f")
        self.assertTrue(view.update(0.1))
        commands = CommandList()
        view.draw(commands, target, x=20, y=10)
        commands.submit().wait()
        rows = pixels(target)
        self.assertEqual(rows[5][9], b"\xff\x00\x00\xff")  # the first draw is still there
        self.assertEqual(rows[15][29], b"\x00\x00\xff\xff")  # the second, moved by (20, 10)
        self.assertEqual(rows[0][0], b"\x00\xff\x00\xff")
        self.assertFalse(view.update(0.2))

    def test_invalidate_after_a_dropped_list(self):
        target = Texture2D(64, 32, R8G8B8A8_UNORM)
        view = self.view(BOX)
        dropped = CommandList()
        view.draw(dropped, target)
        del dropped
        view.invalidate()
        view.render_to(target, clear=(0, 0, 0, 1))
        self.assertEqual(pixels(target)[5][9], b"\xff\x00\x00\xff")

    def test_nodes(self):
        view = self.view("<p id=a class=x>one</p><p>two</p>")
        a = view.query("#a")
        self.assertIsInstance(a, int)
        self.assertIsNone(view.query("#none"))
        self.assertEqual([view.text(n) for n in view.query_all("p")], ["one", "two"])
        self.assertEqual(view.query_all("p")[0], a)
        view.set_text(a, "h\u00e9 <b>")
        self.assertEqual(view.text(a), "h\u00e9 <b>")
        self.assertEqual(view.attribute(a, "class"), "x")
        view.set_attribute(a, "class", "")
        self.assertEqual(view.attribute(a, "class"), "")
        view.remove_attribute(a, "class")
        self.assertIsNone(view.attribute(a, "class"))
        view.set_inner_html(a, "".join("<i>{0}</i>".format(i) for i in range(40)))
        self.assertEqual([view.text(n) for n in view.query_all("i")], [str(i) for i in range(40)])

    def test_bounds(self):
        view = self.view(BOX, width=128, height=64, scale=2.0)
        self.assertEqual(view.bounds(view.query("#box")), (16.0, 8.0, 32.0, 16.0))
        view.resize(64, 32)
        view.update(0.1)
        self.assertEqual(view.bounds(view.query("#box")), (8.0, 4.0, 16.0, 8.0))

    def test_errors(self):
        view = self.view("<p id=a>one</p>")
        a = view.query("#a")
        with self.assertRaises(ValueError):
            view.query("p[")
        with self.assertRaises(ValueError):
            view.set_text(a, "a\0b")
        with self.assertRaises(OSError):
            view.set_base_dir("no/such/directory")
        with self.assertRaises(ValueError):
            view.key("NoSuchKey")
        with self.assertRaises(ValueError):
            view.pointer_down(0, 0, button=9)
        for node in (-1, 1 << 96, a + 100000, a + (1 << 64)):
            with self.assertRaises(ValueError):
                view.text(node)
        view.load_html("<p id=a>two</p>")
        with self.assertRaises(ValueError):
            view.text(a)
        self.assertEqual(view.text(view.query("#a")), "two")
        view.update(0.1)
        with self.assertRaises(Exception):
            view.render_to(Texture2D(8, 8, R8_UNORM))

    def test_events(self):
        view = self.view("""<style>html, body { margin: 0 } a, input { position: absolute; left: 0;
            width: 64px; height: 10px; margin: 0; padding: 0; border: 0 }</style>
            <div id=box style="position: absolute; top: 0; width: 64px; height: 10px; cursor: crosshair"><b>b</b></div>
            <a href="app:go" style="top: 10px">go</a><input id=name style="top: 20px">""")
        view.pointer_move(30, 5)
        view.pointer_down(30, 5)
        view.pointer_up(30, 5)
        events = view.poll_events()
        self.assertIn(Cursor("crosshair"), events)
        self.assertIn(Click(view.query("#box"), "box"), events)
        self.assertEqual(view.poll_events(), [])

        view.pointer_move(5, 15)
        view.pointer_down(5, 15)
        view.pointer_up(5, 15)
        self.assertIn(Navigate("app:go", "GET"), view.poll_events())

        view.pointer_move(5, 25)
        view.pointer_down(5, 25)
        view.pointer_up(5, 25)
        view.update(0.1)
        view.poll_events()
        view.text_input("a")
        view.text_input("\u00e9")
        self.assertEqual([e for e in view.poll_events() if isinstance(e, Input)][-1], Input(view.query("#name"), "name", "a\u00e9"))
        view.key("Backspace")
        view.key("Backspace", pressed=False)
        self.assertEqual([e for e in view.poll_events() if isinstance(e, Input)][-1].value, "a")

    def test_add_resource(self):
        view = HtmlView(64, 32)
        view.add_resource("style.css", b"#box { width: 7px; height: 3px }")
        view.load_html("<link rel=stylesheet href=style.css><div id=box></div>")
        view.update(0)
        self.assertEqual(view.bounds(view.query("#box"))[2:], (7.0, 3.0))

    def test_a_view_belongs_to_its_thread(self):
        views = [self.view("<p id=a>0</p>")]
        errors = []

        def work():
            try:
                views[0].update()
            except ValueError as e:
                errors.append(str(e))
            views.pop()  # freed here, dropped by the next view of the main thread

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        self.assertEqual(errors, ["an HTML view is used on the thread that made it"])
        self.assertEqual(views, [])
        self.view(BOX).render_to(Texture2D(64, 32, R8G8B8A8_UNORM))


if __name__ == "__main__":
    unittest.main()
````

- [ ] **Step 2: Run it.** Build the library (`CARGO_TARGET_DIR=F:/cs-html-target cargo build --release --locked -j 3 -p compushady-capi --features html`), then in `test/`, with `COMPUSHADY_LIB_DIR` at a folder that holds DXC:

  `COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 COMPUSHADY_NATIVE_LIB=F:/cs-html-target/release/compushady_native.dll PYTHONPATH=../python python -m unittest test_html`

  Expected: skipped or an error, since there is no `compushady.html`.

- [ ] **Step 3: `python/compushady/html.py`**

````python
"""HTML and CSS pages drawn into textures by the GPU: ``HtmlView``.

Needs the compushady-html package: ``pip install compushady[html]``. No JavaScript runs and
nothing is fetched from the network. What CSS is not drawn is listed in the documentation of
the Rust module ``compushady::html``; the first time a page uses any of it nothing is raised.

    hud = HtmlView(1280, 720)
    hud.load_html("<h1 id=speed>0</h1>")
    speed = hud.query("#speed")
    while running:
        hud.set_text(speed, "312")
        hud.update()
        hud.render_to(texture)  # or hud.draw(command_list, texture)
"""
import collections
import ctypes
import os
import time

from compushady._native import _check, _cstr, _Handle, _lib, _out, _sig, _take_string, _u32, _u64, _usize, _vp

if not hasattr(_lib, "compushady_html_create"):
    raise ImportError("this compushady library has no HTML pages: pip install compushady[html]")

__all__ = ["HtmlView", "Click", "Input", "Navigate", "Cursor"]


class _HtmlDesc(ctypes.Structure):
    _fields_ = [("width", _u32), ("height", _u32), ("scale", ctypes.c_float), ("atlas_size", _u32)]


class _Node(ctypes.Structure):
    _fields_ = [("id", _u64), ("document", _u64)]


class _DrawDesc(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("clear", _u32),
        ("clear_color", ctypes.c_float * 4),
        ("white_scale", ctypes.c_float),
    ]


class _Event(ctypes.Structure):
    _fields_ = [("kind", _u32), ("node", _Node), ("id", _cstr), ("value", _cstr), ("method", _cstr)]


_f32 = ctypes.c_float
_node = ctypes.POINTER(_Node)
_pu32 = ctypes.POINTER(_u32)

_sig("compushady_html_create", [_vp, ctypes.POINTER(_HtmlDesc), _out])
_sig("compushady_html_free", [_vp], None)
_sig("compushady_html_load", [_vp, _cstr])
_sig("compushady_html_resize", [_vp, _u32, _u32, _f32])
_sig("compushady_html_add_resource", [_vp, _cstr, _cstr, _usize])
_sig("compushady_html_add_font", [_vp, _cstr, _usize])
_sig("compushady_html_set_base_dir", [_vp, _cstr])
_sig("compushady_html_query", [_vp, _cstr, _node, _pu32])
_sig("compushady_html_query_all", [_vp, _cstr, _node, _usize, ctypes.POINTER(_usize)])
_sig("compushady_html_text", [_vp, _node, _out])
_sig("compushady_html_attribute", [_vp, _node, _cstr, _out])
_sig("compushady_html_bounds", [_vp, _node, ctypes.POINTER(_f32), _pu32])
_sig("compushady_html_set_text", [_vp, _node, _cstr])
_sig("compushady_html_set_attribute", [_vp, _node, _cstr, _cstr])
_sig("compushady_html_set_style", [_vp, _node, _cstr, _cstr])
_sig("compushady_html_set_inner_html", [_vp, _node, _cstr])
_sig("compushady_html_update", [_vp, _u64, _pu32])
_sig("compushady_html_draw", [_vp, _vp, _vp, ctypes.POINTER(_DrawDesc)])
_sig("compushady_html_render_to", [_vp, _vp, ctypes.POINTER(_DrawDesc)])
_sig("compushady_html_invalidate", [_vp])
_sig("compushady_html_pointer_move", [_vp, _f32, _f32])
_sig("compushady_html_pointer_button", [_vp, _f32, _f32, _u32, _u32])
_sig("compushady_html_wheel", [_vp, _f32, _f32, _f32, _f32])
_sig("compushady_html_key", [_vp, _cstr, _cstr, _u32, _u32])
_sig("compushady_html_text_input", [_vp, _cstr])
_sig("compushady_html_poll_events", [_vp, _out, ctypes.POINTER(ctypes.POINTER(_Event)), ctypes.POINTER(_usize)])
_sig("compushady_html_events_free", [_vp], None)

Click = collections.namedtuple("Click", "node id")
Click.__doc__ = "A click; ``id`` is that of the clicked element or its nearest ancestor with one, or None."
Input = collections.namedtuple("Input", "node id value")
Input.__doc__ = 'A form control changed: the text of a text field, "true" or "false" for a checkbox.'
Navigate = collections.namedtuple("Navigate", "url method")
Navigate.__doc__ = "A link was clicked or a form submitted. The view loads nothing: you decide."
Cursor = collections.namedtuple("Cursor", "name")
Cursor.__doc__ = "The pointer should look like this now (a CSS cursor name for ``Window.set_cursor``); None: hidden."


def _text(value):
    data = value.encode("utf8")
    if b"\0" in data:
        raise ValueError("the text has a NUL character")
    return data


def _handle(node):
    # A node is one int: the document's number above the 64 bits of the node's id.
    if node < 0 or node >> 96:
        raise ValueError("not a node: {0!r}".format(node))
    return ctypes.byref(_Node(node & 0xFFFFFFFFFFFFFFFF, node >> 64))


def _int(node):
    return (node.document << 64) | node.id


def _decode(text):
    return None if text is None else text.decode("utf8")


class HtmlView(_Handle):
    """An HTML page of ``width`` x ``height`` pixels, ``scale`` pixels per CSS pixel, and what
    draws it on ``device`` (None: the current one).

    Change the page and send input first, then ``update``, then ``draw`` or ``render_to``: a
    page changed since its last ``update`` is not painted, the last painted one is drawn. A
    frame where ``update`` returns False costs next to nothing to draw.

    Nodes are ints, found once with ``query``. They are stale (ValueError) after
    ``load_html``. Use a view on the thread that made it (ValueError elsewhere)."""

    _free = _lib.compushady_html_free

    def __init__(self, width, height, scale=1.0, atlas_size=0, device=None):
        from compushady import get_current_device

        self.device = device if device else get_current_device()
        handle = _vp()
        desc = _HtmlDesc(width, height, scale, atlas_size)
        _check(_lib.compushady_html_create(self.device, ctypes.byref(desc), ctypes.byref(handle)))
        _Handle.__init__(self, handle)
        self._start = time.perf_counter()

    def load_html(self, html):
        """Replace the document with this text."""
        _check(_lib.compushady_html_load(self, _text(html)))

    def resize(self, width, height, scale=1.0):
        """Change the size in pixels and the scale; the document is kept."""
        _check(_lib.compushady_html_resize(self, width, height, scale))

    def add_resource(self, name, data):
        """Serve these bytes for the URL ``name``, as the HTML writes it. Before ``load_html``."""
        data = bytes(data)
        _check(_lib.compushady_html_add_resource(self, _text(name), data, len(data)))

    def add_font(self, data):
        """Make a font file (the bytes of a TTF, OTF, WOFF or WOFF2) available by its family
        name, next to the system's fonts. Before ``load_html``."""
        data = bytes(data)
        _check(_lib.compushady_html_add_font(self, data, len(data)))

    def set_base_dir(self, path):
        """Resolve relative URLs against this directory and allow reading files inside it.
        Before ``load_html``."""
        _check(_lib.compushady_html_set_base_dir(self, _text(os.fspath(path))))

    def query(self, selector):
        """The first element matching a CSS selector, or None."""
        node, found = _Node(), _u32()
        _check(_lib.compushady_html_query(self, _text(selector), ctypes.byref(node), ctypes.byref(found)))
        return _int(node) if found.value else None

    def query_all(self, selector):
        """Every element matching a CSS selector, in document order."""
        selector, capacity, count = _text(selector), 16, _usize()
        while True:
            nodes = (_Node * capacity)()
            _check(_lib.compushady_html_query_all(self, selector, nodes, capacity, ctypes.byref(count)))
            if count.value <= capacity:
                return [_int(nodes[i]) for i in range(count.value)]
            capacity = count.value

    def text(self, node):
        """The text inside a node."""
        text = _vp()
        _check(_lib.compushady_html_text(self, _handle(node), ctypes.byref(text)))
        return _take_string(text)

    def attribute(self, node, name):
        """An attribute's value, or None."""
        value = _vp()
        _check(_lib.compushady_html_attribute(self, _handle(node), _text(name), ctypes.byref(value)))
        return _take_string(value) if value.value else None

    def bounds(self, node):
        """(x, y, width, height) in pixels as of the last ``update``; None for a node without a box."""
        bounds, found = (_f32 * 4)(), _u32()
        _check(_lib.compushady_html_bounds(self, _handle(node), bounds, ctypes.byref(found)))
        return tuple(bounds) if found.value else None

    def set_text(self, node, text):
        """Replace what is inside an element with this text."""
        _check(_lib.compushady_html_set_text(self, _handle(node), _text(text)))

    def set_attribute(self, node, name, value):
        _check(_lib.compushady_html_set_attribute(self, _handle(node), _text(name), _text(value)))

    def remove_attribute(self, node, name):
        _check(_lib.compushady_html_set_attribute(self, _handle(node), _text(name), None))

    def set_style(self, node, property, value):
        """Set one property of the element's inline style: ``set_style(bar, "width", "40%")``."""
        _check(_lib.compushady_html_set_style(self, _handle(node), _text(property), _text(value)))

    def set_inner_html(self, node, html):
        """Replace what is inside an element with parsed HTML."""
        _check(_lib.compushady_html_set_inner_html(self, _handle(node), _text(html)))

    def update(self, now=None):
        """Style and layout for time ``now``, in seconds since the view was made (None: the real
        time; it never goes back). True when the page may look different."""
        if now is None:
            now = time.perf_counter() - self._start
        changed = _u32()
        _check(_lib.compushady_html_update(self, max(0, int(now * 1e9)), ctypes.byref(changed)))
        return bool(changed.value)

    @staticmethod
    def _draw_desc(x, y, clear, white_scale):
        color = (_f32 * 4)(*(clear if clear is not None else (0, 0, 0, 0)))
        return ctypes.byref(_DrawDesc(x, y, 0 if clear is None else 1, color, white_scale))

    def draw(self, command_list, target, x=0, y=0, clear=None, white_scale=1.0):
        """Record the page into a ``CommandList``, over what the texture ``target`` holds.

        ``target`` is a ``Texture2D`` in R8G8B8A8_UNORM, B8G8R8A8_UNORM (or their sRGB variants)
        or R16G16B16A16_FLOAT. ``x``, ``y``: where the page's corner goes; ``clear``: an (r, g,
        b, a) to clear the target to first; ``white_scale`` multiplies the colours on sRGB and
        float targets (the paper white of an HDR target).

        Submit the lists in the order they were drawn, with at most three that followed a True
        ``update`` still running on the GPU. When this raises, drop the list. When a drawn list
        is dropped or its submission fails, call ``invalidate``."""
        _check(_lib.compushady_html_draw(self, command_list.handle, target.handle, self._draw_desc(x, y, clear, white_scale)))

    def render_to(self, target, x=0, y=0, clear=None, white_scale=1.0):
        """As ``draw``, in a command list of its own that is submitted and waited for."""
        _check(_lib.compushady_html_render_to(self, target.handle, self._draw_desc(x, y, clear, white_scale)))

    def invalidate(self):
        """Paint everything again at the next draw: for when a drawn list never ran."""
        _check(_lib.compushady_html_invalidate(self))

    def pointer_move(self, x, y):
        _check(_lib.compushady_html_pointer_move(self, x, y))

    def pointer_down(self, x, y, button=0):
        """``button`` as ``compushady.utils.MouseButton``: 0 left, 1 right, 2 middle, 3 back, 4 forward."""
        _check(_lib.compushady_html_pointer_button(self, x, y, button, 1))

    def pointer_up(self, x, y, button=0):
        _check(_lib.compushady_html_pointer_button(self, x, y, button, 0))

    def wheel(self, x, y, dx, dy):
        """Scroll what is at ``x``, ``y`` by ``dx``, ``dy`` pixels; a positive ``dy`` scrolls
        toward the top (as ``EventKind.WHEEL``)."""
        _check(_lib.compushady_html_wheel(self, x, y, dx, dy))

    def key(self, key, pressed=True, code=None, shift=False, control=False, alt=False, meta=False):
        """A key for the focused element, by its web name (``KeyboardEvent.key``): "Tab",
        "Enter", "Backspace", "ArrowLeft", or a character for a shortcut. Typed text goes
        through ``text_input``."""
        modifiers = (1 if shift else 0) | (2 if control else 0) | (4 if alt else 0) | (8 if meta else 0)
        _check(_lib.compushady_html_key(self, _text(key), None if code is None else _text(code), 1 if pressed else 0, modifiers))

    def text_input(self, text):
        """Typed text for the focused element."""
        _check(_lib.compushady_html_text_input(self, _text(text)))

    def poll_events(self):
        """What happened since the last call, oldest first: ``Click``, ``Input``, ``Navigate``
        and ``Cursor``."""
        owner, events, count = _vp(), ctypes.POINTER(_Event)(), _usize()
        _check(_lib.compushady_html_poll_events(self, ctypes.byref(owner), ctypes.byref(events), ctypes.byref(count)))
        try:
            out = []
            for i in range(count.value):
                e = events[i]
                if e.kind == 1:
                    out.append(Click(_int(e.node), _decode(e.id)))
                elif e.kind == 2:
                    out.append(Input(_int(e.node), _decode(e.id), _decode(e.value)))
                elif e.kind == 3:
                    out.append(Navigate(_decode(e.value), _decode(e.method)))
                elif e.kind == 4:
                    out.append(Cursor(_decode(e.value)))
            return out
        finally:
            _lib.compushady_html_events_free(owner)
````

- [ ] **Step 4: Run it again.** Expected: 9 tests, OK (warnings with id 820 about clear values are known). With the library built without `html` the module's tests are skipped with "has no HTML pages".

- [ ] **Step 5: On the GPUs.** The same on Linux (`COMPUSHADY_BACKEND` `vulkan` and `wgpu`, under the lock) and the Mac (`metal`, `vulkan`, `wgpu`). Expected: 9 tests, OK, five times, with no validation message.

- [ ] **Step 6: Commit** both files: `Python: compushady.html`

---

### Task 3: The compushady-html package

**Files:**
- Modify: `python/compushady/_native.py`, `setup.py`
- Create: `python-html/compushady_html/__init__.py`, `python-html/compushady_html/LICENSES.txt`, `test/test_html_package.py`

**Interfaces:**
- Produces: `COMPUSHADY_PACKAGE=html` makes `setup.py` build `compushady_html-<version>-py3-none-<platform>.whl` from `COMPUSHADY_NATIVE_LIB`; `lib/VERSION` in both wheels; `_native._version_in(directory)`, `_native._html_library(name)`; the extra `compushady[html]`.

- [ ] **Step 1: `test/test_html_package.py`**

````python
"""Which native library `import compushady` picks when compushady-html is installed."""
import os
import shutil
import sys
import tempfile
import types
import unittest
import warnings

from compushady import _native


class HtmlPackageTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, _native, "lib_dir", _native.lib_dir)
        self.addCleanup(self.package, sys.modules.get("compushady_html"))
        self.package(None)

    def package(self, module):
        if module is None:
            sys.modules.pop("compushady_html", None)
        else:
            sys.modules["compushady_html"] = module

    def lib(self, name, version):
        path = os.path.join(self.dir, name)
        os.mkdir(path)
        if version is not None:
            with open(os.path.join(path, "VERSION"), "w") as f:
                f.write(version + "\n")
        return path

    def install(self, version):
        module = types.ModuleType("compushady_html")
        module.lib_dir = self.lib("html", version)
        self.package(module)
        return module.lib_dir

    def test_the_same_version_is_used(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        html = self.install("1.0.0a4")
        self.assertEqual(_native._html_library("x.so"), os.path.join(html, "x.so"))

    def test_another_version_is_refused_with_a_warning(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        self.install("1.0.0a3")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(_native._html_library("x.so"))
        self.assertEqual(len(caught), 1)
        self.assertIn("1.0.0a3", str(caught[0].message))

    def test_a_source_checkout_ignores_the_package(self):
        _native.lib_dir = self.lib("base", None)
        self.install("1.0.0a4")
        self.assertIsNone(_native._html_library("x.so"))

    def test_not_installed(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        sys.modules["compushady_html"] = None  # makes the import fail, installed or not
        self.assertIsNone(_native._html_library("x.so"))


if __name__ == "__main__":
    unittest.main()
````

- [ ] **Step 2: Run it** as in Task 2, with `test_html_package`. Expected: errors, `_native` has no `_html_library`.

- [ ] **Step 3: `_native.py` and `setup.py`**

````diff
diff --git a/python/compushady/_native.py b/python/compushady/_native.py
--- a/python/compushady/_native.py
+++ b/python/compushady/_native.py
@@ -14,6 +14,7 @@ import types
 import platform
 import struct as _struct
 import sys
+import warnings
 
 __all__ = [
     "Backend",
@@ -47,11 +48,39 @@ def _library_name():
     return "libcompushady_native.so"
 
 
+def _version_in(directory):
+    """What setup.py wrote next to a packaged library; None in a source checkout."""
+    try:
+        with open(os.path.join(directory, "VERSION")) as f:
+            return f.read().strip()
+    except (IOError, OSError):
+        return None
+
+
+def _html_library(name):
+    """The library of the compushady-html package (this one, with HTML pages added), or None."""
+    version = _version_in(lib_dir)
+    if version is None:
+        return None
+    try:
+        import compushady_html
+    except ImportError:
+        return None
+    other = _version_in(compushady_html.lib_dir)
+    if other != version:
+        warnings.warn("compushady-html {0} is not for compushady {1} and is not used: pip install compushady[html]".format(other, version))
+        return None
+    return os.path.join(compushady_html.lib_dir, name)
+
+
 def _load():
     name = _library_name()
     candidates = []
     if os.environ.get("COMPUSHADY_NATIVE_LIB"):
         candidates.append(os.environ["COMPUSHADY_NATIVE_LIB"])
+    html = _html_library(name)
+    if html:
+        candidates.append(html)
     candidates.append(os.path.join(lib_dir, name))
     # source checkouts: the cargo build output
     root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
diff --git a/setup.py b/setup.py
--- a/setup.py
+++ b/setup.py
@@ -7,6 +7,8 @@ Environment variables:
   COMPUSHADY_NATIVE_LIB  use this prebuilt library instead of running cargo
   COMPUSHADY_DXC_DIR     directory with dxcompiler/dxil shared libraries (and licenses) to bundle
   COMPUSHADY_WHEEL_PLAT  force the wheel platform tag (scripts/release.py uses it on macOS)
+  COMPUSHADY_PACKAGE     "html" packages compushady-html instead: the native library built with the
+                         html feature (COMPUSHADY_NATIVE_LIB is then that one) and no DXC
   CARGO                  cargo executable (default: "cargo")
 """
 import os
@@ -39,6 +41,10 @@ else:
     DXC_LIBS = ["libdxcompiler.so", "libdxil.so"]
 
 
+HTML = os.environ.get("COMPUSHADY_PACKAGE") == "html"
+PACKAGE = "compushady_html" if HTML else "compushady"
+
+
 def version():
     with open(os.path.join(HERE, "Cargo.toml")) as f:
         cargo_version = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M).group(1)
@@ -51,7 +57,8 @@ def native_library():
     if prebuilt:
         return prebuilt
     cargo = os.environ.get("CARGO", "cargo")
-    subprocess.check_call([cargo, "build", "--release", "-p", "compushady-capi"], cwd=HERE)
+    command = [cargo, "build", "--release", "-p", "compushady-capi"]
+    subprocess.check_call(command + (["--features", "html"] if HTML else []), cwd=HERE)
     return os.path.join(HERE, "target", "release", NATIVE)
 
 
@@ -67,10 +74,15 @@ def default_dxc_dir():
 class BuildPyWithNative(build_py):
     def run(self):
         build_py.run(self)
-        lib_dir = os.path.join(self.build_lib, "compushady", "lib")
+        lib_dir = os.path.join(self.build_lib, PACKAGE, "lib")
         if not os.path.isdir(lib_dir):
             os.makedirs(lib_dir)
         shutil.copy(native_library(), os.path.join(lib_dir, NATIVE))
+        # compushady loads the library of compushady-html only when the two say the same.
+        with open(os.path.join(lib_dir, "VERSION"), "w") as f:
+            f.write(version() + "\n")
+        if HTML:
+            return  # DXC is compushady's
         dxc_dir = os.environ.get("COMPUSHADY_DXC_DIR") or default_dxc_dir()
         if dxc_dir:
             for name in DXC_LIBS:
@@ -124,21 +136,38 @@ if bdist_wheel is not None:
     cmdclass["bdist_wheel"] = PlatformWheel
 
 
-with open(os.path.join(HERE, "README.md"), encoding="utf8") as f:
-    long_description = f.read()
+if HTML:
+    package = dict(
+        name="compushady-html",
+        description="HTML and CSS pages drawn into compushady textures (the library of compushady.html)",
+        long_description="The native library of `compushady.html`, for `pip install compushady[html]`.\n"
+        "See [compushady](https://github.com/rdeioris/compushady).\n",
+        package_dir={"": "python-html"},
+        packages=["compushady_html"],
+        package_data={"compushady_html": ["LICENSES.txt"]},
+        install_requires=["compushady==" + version()],
+        # Its own build directory: a wheel takes everything in it.
+        options={"build": {"build_base": os.path.join("build", "html")}},
+    )
+else:
+    with open(os.path.join(HERE, "README.md"), encoding="utf8") as f:
+        long_description = f.read()
+    package = dict(
+        name="compushady",
+        description="Run GPU compute shaders from Python on D3D12, Vulkan, Metal and WebGPU",
+        long_description=long_description,
+        package_dir={"": "python"},
+        packages=["compushady", "compushady.backends", "compushady.shaders"],
+        extras_require={"html": ["compushady-html==" + version()]},
+    )
 
 setup(
-    name="compushady",
     version=version(),
-    description="Run GPU compute shaders from Python on D3D12, Vulkan, Metal and WebGPU",
-    long_description=long_description,
     long_description_content_type="text/markdown",
     author="Roberto De Ioris",
     url="https://github.com/rdeioris/compushady",
     license="MIT",
     python_requires=">=3.6",
-    package_dir={"": "python"},
-    packages=["compushady", "compushady.backends", "compushady.shaders"],
     cmdclass=cmdclass,
     distclass=BinaryDistribution,
     zip_safe=False,
@@ -149,4 +178,5 @@ setup(
         "Topic :: Multimedia :: Graphics",
         "Topic :: Scientific/Engineering",
     ],
+    **package
 )
````

- [ ] **Step 4: `python-html/compushady_html/__init__.py`**

````python
"""The library of ``compushady.html``: ``pip install compushady[html]`` installs it.

``lib`` holds compushady's native library built with HTML pages. ``import compushady`` loads it
in place of its own when both packages have the same version; there is nothing to use here."""
import os

lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
````

- [ ] **Step 5: `python-html/compushady_html/LICENSES.txt`.** Check the list against `cargo tree --offline -p compushady-capi --features html -e normal --target all --prefix none -f '{p}|{l}'` (the lines with only `MPL-2.0`).

````text
The native library in lib/ is compushady (MIT, see LICENSE) with HTML pages. These are drawn
through Blitz (https://github.com/DioxusLabs/blitz, MIT or Apache-2.0) and the crates it uses,
which are under MIT, Apache-2.0, BSD-3-Clause, Zlib, Unicode-3.0 or Unlicense, except:

Mozilla Public License 2.0 (https://mozilla.org/MPL/2.0/). Unmodified; the source code of each
version is at https://crates.io/crates/<name>/<version>.

    app_units 0.7.8
    cssparser 0.38.0
    cssparser-macros 0.7.1
    dtoa-short 0.3.5
    selectors 0.43.0
    stylo 0.25.0
    stylo_atoms 0.25.0
    stylo_derive 0.25.0
    stylo_dom 0.25.0
    stylo_static_prefs 0.25.0
    stylo_traits 0.25.0
    to_shmem 0.8.0
    to_shmem_derive 0.3.0
    uluru 3.1.0

The exact versions of every crate are in Cargo.lock of the compushady release of the same
version: https://github.com/rdeioris/compushady
````

- [ ] **Step 6: Run the test again.** Expected: 4 tests, OK.

- [ ] **Step 7: Both wheels in a fresh environment** (Windows; `W` an empty folder outside the repository, `COMPUSHADY_DXC_DIR` at `third_party/dxc/windows-x64`). Build the library without `html`, copy it aside, then with it, and:

  ```sh
  COMPUSHADY_NATIVE_LIB=<without html> py -3.6 setup.py -q bdist_wheel -d W
  COMPUSHADY_PACKAGE=html COMPUSHADY_NATIVE_LIB=<with html> py -3.6 setup.py -q bdist_wheel -d W
  py -3.14 -m venv W/venv
  W/venv/Scripts/python -m pip install --no-index --find-links W "compushady[html]"
  ```

  Expected: `python -m zipfile -l` shows no DXC and no `compushady/` folder in the html wheel, and no `compushady_html/` in the other. From a folder outside the repository, with the software adapter, `compushady._native._lib._name` is the library in `compushady_html/lib` and `test_html` passes; after `pip uninstall -y compushady-html` it is the one in `compushady/lib` and `import compushady.html` raises `ImportError`. Remove `build/` afterwards.

- [ ] **Step 8: Commit** the five files: `Python: the compushady-html package`

---

### Task 4: Releases

**Files:**
- Modify: `scripts/release.py`, `scripts/release_smoke.py`

**Interfaces:**
- Consumes: `COMPUSHADY_PACKAGE` (Task 3).
- Produces: `release.py build --packages compushady,compushady_html` (both by default); `test` installs both wheels; `publish` uploads both and reports what is missing.

- [ ] **Step 1: The changes**

````diff
diff --git a/scripts/release.py b/scripts/release.py
--- a/scripts/release.py
+++ b/scripts/release.py
@@ -8,10 +8,13 @@ Wheels are built from a git commit (not the working tree):
 
     python scripts/release.py dxc     [--only linux,linux-arm64,macos]   (once per DXC version)
     python scripts/release.py build   [--ref HEAD] [--only windows,linux,linux-arm64,macos] [--allow-dirty]
+                                      [--packages compushady,compushady_html]
     python scripts/release.py test    [--only ...]
     python scripts/release.py publish --pypi testpypi|pypi
     python scripts/release.py publish --crate [--dry-run]
 
+Two wheels per platform: compushady, and compushady_html (the native library built with HTML
+pages, what `pip install compushady[html]` adds; it needs Rust 1.96 on the build host).
 Wheels land in dist/release/<version>/. The hosts come from scripts/release.local.json
 (gitignored; see DEFAULT_CONFIG for the keys). Publishing uses your own credentials:
 ~/.pypirc or TWINE_* variables for twine, `cargo login` for crates.io.
@@ -32,6 +35,8 @@ ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 CONFIG_PATH = os.path.join(ROOT, "scripts", "release.local.json")
 BUILD = os.path.join(ROOT, "build", "release")
 PLATFORMS = ("windows", "linux", "linux-arm64", "macos")
+# Wheel name: (cargo arguments of its native library, COMPUSHADY_PACKAGE of its setup.py).
+PACKAGES = {"compushady": ("", ""), "compushady_html": ("--features html", "html")}
 
 DEFAULT_CONFIG = {
     # Windows (this machine)
@@ -165,7 +170,7 @@ def send_source(host, remote_dir, source, extra_dirs):
 # ---- build ---------------------------------------------------------------------------------
 
 
-def build_windows(config, source, out):
+def build_windows(config, source, out, packages):
     if sys.platform != "win32":
         sys.exit("the windows wheel is built on this machine, which must be Windows")
     src = os.path.join(BUILD, "windows", "src")
@@ -177,12 +182,16 @@ def build_windows(config, source, out):
     if not os.path.isfile(os.path.join(dxc, "dxcompiler.dll")):
         sys.exit("no DXC in {0}: run python scripts/fetch_dxc.py windows-x64".format(dxc))
     env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(BUILD, "windows", "target"))
-    run(["cargo", "build", "--release", "--locked", "-p", "compushady-capi"], cwd=src, env=env)
     native = os.path.join(env["CARGO_TARGET_DIR"], "release", "compushady_native.dll")
     env.update(COMPUSHADY_NATIVE_LIB=native, COMPUSHADY_DXC_DIR=dxc)
     wheels = os.path.join(BUILD, "windows", "wheels")
     shutil.rmtree(wheels, ignore_errors=True)
-    run(config["windows_build_python"] + ["setup.py", "-q", "bdist_wheel", "-d", wheels], cwd=src, env=env)
+    # Both builds write the same file: each is packaged before the next.
+    for package in packages:
+        features, variant = PACKAGES[package]
+        run(["cargo", "build", "--release", "--locked", "-p", "compushady-capi"] + features.split(), cwd=src, env=env)
+        run(config["windows_build_python"] + ["setup.py", "-q", "bdist_wheel", "-d", wheels], cwd=src,
+            env=dict(env, COMPUSHADY_PACKAGE=variant))
     for wheel in glob.glob(os.path.join(wheels, "*.whl")):
         shutil.copy(wheel, out)
         log("built", os.path.basename(wheel))
@@ -217,7 +226,7 @@ def linux_dxc(config, name):
     return dxc, config["linux_plat"] or "manylinux_2_38_x86_64"
 
 
-def build_linux(config, source, out, name="linux"):
+def build_linux(config, source, out, packages, name="linux"):
     host, remote = require(config, LINUX[name]["key"] + "_host"), linux_conf(config, name, "dir")
     dxc, plat = linux_dxc(config, name)
     send_source(host, remote, source, [(dxc, "third_party/dxc/linux")])
@@ -228,30 +237,39 @@ def build_linux(config, source, out, name="linux"):
     -v {remote}:/work -v "$HOME/.rustup:/rustup" -v "$HOME/.cargo:/cargo" \
     -e RUSTUP_HOME=/rustup -e CARGO_HOME=/cargo -e CARGO_TARGET_DIR=/work/target -w /work/src \
     {image}""".format(remote=remote, image=linux_conf(config, name, "image"))
-    ssh(host, """
+    # Both builds write the same file: each is packaged before the next.
+    for package in packages:
+        features, variant = PACKAGES[package]
+        ssh(host, """
 set -e
-{docker} bash -ec 'PATH=/cargo/bin:$PATH cargo build --release --locked -p compushady-capi'
+{docker} bash -ec 'PATH=/cargo/bin:$PATH cargo build --release --locked -p compushady-capi {features}'
 cd {remote}/src
 rm -rf {remote}/raw {remote}/wheels
 COMPUSHADY_NATIVE_LIB={remote}/target/release/libcompushady_native.so \
-COMPUSHADY_DXC_DIR={remote}/src/third_party/dxc/linux \
+COMPUSHADY_DXC_DIR={remote}/src/third_party/dxc/linux COMPUSHADY_PACKAGE={variant} \
     {python} setup.py -q bdist_wheel -d {remote}/raw
 {docker} bash -ec 'auditwheel show /work/raw/*.whl && auditwheel repair --plat {plat} -w /work/wheels /work/raw/*.whl'
-""".format(docker=docker, remote=remote, python=linux_conf(config, name, "build_python"), plat=plat))
-    fetch(host, remote + "/wheels/*.whl", out)
+""".format(docker=docker, remote=remote, python=linux_conf(config, name, "build_python"), plat=plat,
+           features=features, variant=variant))
+        fetch(host, remote + "/wheels/*.whl", out)
 
 
-def build_macos(config, source, out):
+def build_macos(config, source, out, packages):
     host, remote = require(config, "mac_host"), config["mac_dir"]
     dxc = config["mac_dxc_dir"] or mac_dxc_out(config)
     send_source(host, remote, source, [])
+    for package in packages:
+        build_macos_package(config, out, host, remote, dxc, *PACKAGES[package])
+
+
+def build_macos_package(config, out, host, remote, dxc, features, variant):
     ssh(host, """
 set -e
 export PATH="$HOME/.cargo/bin:$PATH" MACOSX_DEPLOYMENT_TARGET={target}
 export CARGO_TARGET_DIR="$HOME/{remote}/target"
 cd "$HOME/{remote}/src"
 for arch in aarch64 x86_64; do
-    cargo build --release --locked -p compushady-capi --target $arch-apple-darwin
+    cargo build --release --locked -p compushady-capi {features} --target $arch-apple-darwin
 done
 lipo -create -output "$HOME/{remote}/libcompushady_native.dylib" \\
     "$CARGO_TARGET_DIR"/aarch64-apple-darwin/release/libcompushady_native.dylib \\
@@ -266,10 +284,11 @@ rm -rf "$HOME/{remote}/wheels"
 PY={python}
 case "$PY" in /*) ;; */*) PY="$HOME/$PY" ;; esac  # a relative path is relative to the home
 COMPUSHADY_NATIVE_LIB="$HOME/{remote}/libcompushady_native.dylib" COMPUSHADY_DXC_DIR="$DXC" \\
-COMPUSHADY_WHEEL_PLAT=macosx_{plat_target}_universal2 \\
+COMPUSHADY_WHEEL_PLAT=macosx_{plat_target}_universal2 COMPUSHADY_PACKAGE={variant} \\
     "$PY" setup.py -q bdist_wheel -d "$HOME/{remote}/wheels"
 """.format(target=config["mac_deployment_target"], plat_target=config["mac_deployment_target"].replace(".", "_"),
-           remote=remote, dxc=shlex.quote(dxc), python=shlex.quote(config["mac_build_python"])))
+           remote=remote, dxc=shlex.quote(dxc), python=shlex.quote(config["mac_build_python"]),
+           features=features, variant=variant))
     fetch(host, remote + "/wheels/*.whl", out)
 
 
@@ -279,9 +298,10 @@ def command_build(args, config):
     os.makedirs(out, exist_ok=True)
     for name in args.only:
         log("building", name)
-        for old in glob.glob(os.path.join(out, "*" + WHEEL_SUFFIX[name])):
-            os.remove(old)
-        BUILDERS[name](config, source, out)
+        for package in args.packages:
+            for old in wheels_of(out, package, name):
+                os.remove(old)
+        BUILDERS[name](config, source, out, args.packages)
     log("wheels in", out)
     for wheel in sorted(os.listdir(out)):
         print("  ", wheel)
@@ -386,14 +406,21 @@ def command_dxc(args, config):
 # ---- test ----------------------------------------------------------------------------------
 
 
-def wheel_for(name, pep440):
-    found = glob.glob(os.path.join(dist_dir(pep440), "*" + WHEEL_SUFFIX[name]))
-    if not found:
-        sys.exit("no {0} wheel in {1}: run build first".format(name, dist_dir(pep440)))
-    return found[0]
+def wheels_of(directory, package, name):
+    return glob.glob(os.path.join(directory, package + "-*" + WHEEL_SUFFIX[name]))
+
+
+def wheels_for(name, pep440):
+    """The compushady wheel, then the compushady_html one if it was built."""
+    out = dist_dir(pep440)
+    if not wheels_of(out, "compushady", name):
+        sys.exit("no {0} wheel in {1}: run build first".format(name, out))
+    if not wheels_of(out, "compushady_html", name):
+        log("no compushady_html wheel for", name + ": HTML pages are not tested")
+    return [w for package in PACKAGES for w in wheels_of(out, package, name)[:1]]
 
 
-def test_windows(config, wheel):
+def test_windows(config, wheels):
     smoke = os.path.join(ROOT, "scripts", "release_smoke.py")
     for python in config["windows_test_pythons"]:
         tag = "".join(c for c in "-".join(python) if c.isalnum() or c == ".")
@@ -401,34 +428,34 @@ def test_windows(config, wheel):
         shutil.rmtree(venv, ignore_errors=True)
         run(python + ["-m", "venv", venv])
         exe = os.path.join(venv, "Scripts", "python.exe")
-        run([exe, "-m", "pip", "install", "-q", "--no-index", wheel])
+        run([exe, "-m", "pip", "install", "-q", "--no-index"] + wheels)
         # run from the venv, away from the sources in python/
         run([exe, smoke] + config["windows_backends"], cwd=venv)
 
 
-def remote_test(host, remote, python, backends, wheel):
+def remote_test(host, remote, python, backends, wheels):
     smoke = os.path.join(ROOT, "scripts", "release_smoke.py")
     ssh(host, "set -e; rm -rf {0}/test; mkdir -p {0}/test".format(remote))
-    run(["scp", wheel, smoke, "{0}:{1}/test/".format(host, remote)])
+    run(["scp"] + wheels + [smoke, "{0}:{1}/test/".format(host, remote)])
     ssh(host, """
 set -e
 PY={python}
 case "$PY" in /*) ;; */*) PY="$HOME/$PY" ;; esac
 cd {remote}/test
 "$PY" -m venv venv
-venv/bin/python -m pip install -q --no-index {wheel}
+venv/bin/python -m pip install -q --no-index {wheels}
 venv/bin/python release_smoke.py {backends}
-""".format(remote=remote, python=shlex.quote(python), wheel=shlex.quote(os.path.basename(wheel)), backends=" ".join(backends)))
+""".format(remote=remote, python=shlex.quote(python), wheels=" ".join(shlex.quote(os.path.basename(w)) for w in wheels), backends=" ".join(backends)))
 
 
-def test_linux(config, wheel, name="linux"):
+def test_linux(config, wheels, name="linux"):
     remote_test(require(config, LINUX[name]["key"] + "_host"), linux_conf(config, name, "dir"),
-                linux_conf(config, name, "test_python"), linux_conf(config, name, "backends"), wheel)
+                linux_conf(config, name, "test_python"), linux_conf(config, name, "backends"), wheels)
 
 
-def test_macos(config, wheel):
+def test_macos(config, wheels):
     remote_test(require(config, "mac_host"), config["mac_dir"], config["mac_test_python"],
-                config["mac_backends"], wheel)
+                config["mac_backends"], wheels)
 
 
 def command_test(args, config):
@@ -437,7 +464,7 @@ def command_test(args, config):
     for name in args.only:
         log("testing", name)
         try:
-            TESTERS[name](config, wheel_for(name, pep440))
+            TESTERS[name](config, wheels_for(name, pep440))
         except subprocess.CalledProcessError as e:
             print(e)
             failed.append(name)
@@ -462,7 +489,8 @@ def command_publish(args, config):
         sys.exit("pass --pypi testpypi|pypi and/or --crate")
     if args.pypi:
         wheels = sorted(glob.glob(os.path.join(dist_dir(pep440), "*.whl")))
-        missing = [name for name in PLATFORMS if not any(w.endswith(WHEEL_SUFFIX[name]) for w in wheels)]
+        missing = [package + " " + name for package in PACKAGES for name in PLATFORMS
+                   if not wheels_of(dist_dir(pep440), package, name)]
         if missing and not args.allow_missing:
             sys.exit("no wheel for {0} (build it, or pass --allow-missing)".format(", ".join(missing)))
         run([sys.executable, "-m", "twine", "check"] + wheels)
@@ -488,9 +516,9 @@ DXC_LIBS = ["libdxcompiler.so"]
 WHEEL_SUFFIX = {"windows": "-win_amd64.whl", "linux": "_x86_64.whl", "linux-arm64": "_aarch64.whl",
                 "macos": "_universal2.whl"}
 BUILDERS = {"windows": build_windows, "linux": build_linux, "macos": build_macos,
-            "linux-arm64": lambda config, source, out: build_linux(config, source, out, "linux-arm64")}
+            "linux-arm64": lambda config, source, out, packages: build_linux(config, source, out, packages, "linux-arm64")}
 TESTERS = {"windows": test_windows, "linux": test_linux, "macos": test_macos,
-           "linux-arm64": lambda config, wheel: test_linux(config, wheel, "linux-arm64")}
+           "linux-arm64": lambda config, wheels: test_linux(config, wheels, "linux-arm64")}
 
 
 def main():
@@ -502,6 +530,7 @@ def main():
     p.add_argument("--ref", default="HEAD", help="git commit/tag to build (default HEAD)")
     p.add_argument("--only", **only)
     p.add_argument("--allow-dirty", action="store_true", help="with --ref HEAD, include uncommitted tracked changes")
+    p.add_argument("--packages", type=only["type"], default=list(PACKAGES), help="comma separated subset of " + ",".join(PACKAGES))
     p = sub.add_parser("dxc", help="build DXC from source (Linux: in the manylinux image; macOS: universal)")
     p.add_argument("--only", type=only["type"], default=["linux", "linux-arm64", "macos"], help="linux,linux-arm64,macos")
     p = sub.add_parser("test", help="install each wheel in a fresh venv and smoke test it")
@@ -519,6 +548,9 @@ def main():
     for name in getattr(args, "only", []):
         if name not in PLATFORMS:
             sys.exit("unknown platform {0!r}".format(name))
+    for package in getattr(args, "packages", []):
+        if package not in PACKAGES:
+            sys.exit("unknown package {0!r}".format(package))
     {"build": command_build, "dxc": command_dxc, "test": command_test,
      "publish": command_publish}[args.command](args, config)
 
diff --git a/scripts/release_smoke.py b/scripts/release_smoke.py
--- a/scripts/release_smoke.py
+++ b/scripts/release_smoke.py
@@ -2,7 +2,8 @@
 
 Runs outside the source tree, against whatever `import compushady` finds. Checks that the
 native library and the bundled DXC load, then runs a compute dispatch on every backend given
-on the command line (default: the platform default). Python 3.6 compatible, no numpy.
+on the command line (default: the platform default). With compushady-html installed, also
+draws a page on each. Python 3.6 compatible, no numpy.
 
     python release_smoke.py [backend ...]
 """
@@ -37,7 +38,36 @@ def run_backend():
     expected = tuple(i * 3 + 1 for i in range(16))
     if values != expected:
         sys.exit("wrong results: {0}".format(values))
-    print("  {0}: {1} OK".format(compushady.get_backend().name, device.name))
+    html = run_html() if has_html() else "no compushady-html"
+    print("  {0}: {1} OK, {2}".format(compushady.get_backend().name, device.name, html))
+
+
+def has_html():
+    try:
+        import compushady_html  # noqa: F401
+    except ImportError:
+        return False
+    return True
+
+
+def run_html():
+    """A page with a red box on a blue texture; an ImportError here is a failure."""
+    from compushady import Buffer, Texture2D, HEAP_READBACK
+    from compushady.formats import R8G8B8A8_UNORM
+    from compushady.html import HtmlView
+
+    view = HtmlView(32, 16)
+    view.load_html("<body style='margin:0'><div style='width:8px;height:8px;background:#f00'></div>")
+    view.update()
+    target = Texture2D(32, 16, R8G8B8A8_UNORM)
+    view.render_to(target, clear=(0, 0, 1, 1))
+    readback = Buffer(target.size, HEAP_READBACK)
+    target.copy_to(readback)
+    data = readback.readback()
+    inside, outside = data[4 * 4:5 * 4], data[20 * 4:21 * 4]
+    if inside != b"\xff\x00\x00\xff" or outside != b"\x00\x00\xff\xff":
+        sys.exit("wrong HTML pixels: {0!r} {1!r}".format(inside, outside))
+    return "HTML OK"
 
 
 def installed_version():
````

- [ ] **Step 2: The Windows build.** `CARGO_BUILD_JOBS=3 python scripts/release.py build --only windows`, with `third_party/dxc/windows-x64` present (copied from another checkout, not downloaded). Expected: two wheels in `dist/release/<version>/`, the second about 13 MB. Run it again with `--packages compushady_html`: the `compushady` wheel keeps its time, the other is replaced.

- [ ] **Step 3: The smoke test** on those wheels, in environments of Python 3.6 and 3.14 outside the repository, with `COMPUSHADY_D3D12_WARP=1`: `python release_smoke.py d3d12`. Expected: `Microsoft Basic Render Driver OK, HTML OK`. With the `compushady` wheel alone: `OK, no compushady-html`.

- [ ] **Step 4: The manylinux and Mac wheels. The controller asks the user first:** `release.py build --only linux,macos` runs Docker and writes outside the html work directories on the user's machines. With the go-ahead, run it, then `release.py test --only linux,macos`. Expected: `auditwheel` accepts the html wheel for the same platform tag as the other, and `HTML OK` on every backend. Without it, leave the step open and say so in the final report.

- [ ] **Step 5: Commit** both files: `release.py: the compushady-html wheels`

---

### Task 5: Example and documentation

**Files:**
- Create: `examples/html_hud.py`
- Modify: `README.md`, `docs/superpowers/specs/2026-12-15-compushady-html-design.md`

- [ ] **Step 1: `examples/html_hud.py`**

````python
"""An HTML and CSS HUD over a moving scene, in a window: pip install compushady[html].

The scene (a horizon) is drawn by a compute shader and the HUD over it in the same command
list. Click the warning line to acknowledge it; Escape closes the window.

    python html_hud.py [frames]
"""
import math
import struct
import sys
import time
from collections import deque

from compushady import CommandList, Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM
from compushady.html import Click, Cursor, HtmlView
from compushady.shaders import hlsl
from compushady.utils import App, EventKind, Key

PAGE = """<style>
html, body { margin: 0; color: #d8ffe0; font-family: sans-serif }
.panel { position: absolute; top: 24px; padding: 12px 16px; border-radius: 12px;
         background: rgba(10, 30, 20, 0.55); border: 2px solid rgba(120, 255, 160, 0.8) }
.value { font-size: 56px; line-height: 1 }
.bar { width: 300px; height: 14px; margin-top: 8px; border-radius: 7px; overflow: hidden;
       background: rgba(255, 255, 255, 0.12) }
#throttle { height: 100%; background: linear-gradient(90deg, #2fd36b, #e8d44a, #e2533a) }
#warning { color: #ffb347; cursor: pointer }
</style>
<div class=panel style="left: 24px">AIRSPEED<div class=value id=speed>000</div></div>
<div class=panel style="right: 24px">THROTTLE<div class=bar><div id=throttle></div></div>
<div id=warning>CLICK TO ACKNOWLEDGE</div></div>"""

HORIZON = """
RWTexture2D<float4> target : register(u0);
struct Push { float pitch; float roll; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    float2 size;
    target.GetDimensions(size.x, size.y);
    float2 p = (tid.xy + 0.5 - size * 0.5) / size.y;
    float up = p.x * sin(push.roll) - p.y * cos(push.roll) + push.pitch;
    target[tid.xy] = float4(up > 0 ? lerp(float3(0.55, 0.70, 0.85), float3(0.10, 0.25, 0.50), saturate(up * 2))
                                   : lerp(float3(0.35, 0.38, 0.25), float3(0.12, 0.16, 0.10), saturate(-up * 2)), 1);
}
"""

# The keys a page uses that are not typed text, by their web names.
KEYS = {
    Key.TAB: "Tab", Key.ENTER: "Enter", Key.BACKSPACE: "Backspace", Key.DELETE: "Delete",
    Key.LEFT: "ArrowLeft", Key.RIGHT: "ArrowRight", Key.UP: "ArrowUp", Key.DOWN: "ArrowDown",
}


def forward(view, event, mouse):
    """Hand a window event to the page, which covers the window."""
    pressed = bool(event.flags & 1)
    if event.kind == EventKind.MOUSE_MOVE:
        view.pointer_move(event.x, event.y)
    elif event.kind == EventKind.MOUSE_BUTTON:
        (view.pointer_down if pressed else view.pointer_up)(event.x, event.y, event.code)
    elif event.kind == EventKind.WHEEL:
        view.wheel(mouse[0], mouse[1], event.x, event.y)
    elif event.kind == EventKind.KEY and event.code in KEYS:
        view.key(KEYS[event.code], pressed)
    elif event.kind == EventKind.TEXT and event.code >= 32 and event.code != 127:
        view.text_input(chr(event.code))


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else None
    app = App()
    window = app.create_window(title="compushady HTML HUD", width=1280, height=720, format=R8G8B8A8_UNORM)
    view = HtmlView(1280, 720)
    view.load_html(PAGE)
    speed, throttle, warning = view.query("#speed"), view.query("#throttle"), view.query("#warning")
    shader = hlsl.compile(HORIZON)
    target = horizon = None
    pending, start, shown, count = deque(), time.perf_counter(), None, 0
    while app.poll() and window.is_open and not window.input.key_pressed(Key.ESCAPE):
        width, height = window.size
        if not width or not height:
            time.sleep(0.01)
            continue
        if target is None or (target.width, target.height) != (width, height):
            target = Texture2D(width, height, R8G8B8A8_UNORM)
            horizon = Compute(shader, uav=[target], push_size=8)
            view.resize(width, height, height / 720.0)

        # Input and values first, then update, then draw.
        for event in app.events:
            forward(view, event, window.input.mouse_position or (0, 0))
        for event in view.poll_events():
            if isinstance(event, Click) and event.id == "warning":
                view.set_text(warning, "ACKNOWLEDGED")
            elif isinstance(event, Cursor):
                window.set_cursor_visible(event.name is not None)
                window.set_cursor(event.name or "default")
        now = time.perf_counter() - start
        tick = int(now * 30)
        if tick != shown:  # the values change 30 times a second, whatever the display's rate
            shown = tick
            view.set_text(speed, "{0:03}".format(300 + int(40 * math.sin(now))))
            view.set_style(throttle, "width", "{0}%".format(int(50 + 45 * math.sin(now * 0.7))))
        view.update()

        while len(pending) >= 2:
            pending.popleft().wait()
        commands = CommandList()
        commands.dispatch(horizon, (width + 7) // 8, (height + 7) // 8, 1, push=struct.pack("<2f", 0.15 * math.sin(now * 0.5), 0.4 * math.sin(now * 0.3)))
        view.draw(commands, target)
        pending.append(commands.submit())
        window.present(target)
        count += 1
        if count == frames:
            break
    print("{0} frames in {1:.1f} s".format(count, time.perf_counter() - start))


if __name__ == "__main__":
    main()
````

- [ ] **Step 2: Run it** on the Mac for 120 frames on Metal and Vulkan (`python3 examples/html_hud.py 120`). Expected: `120 frames in ...`, no error. Read the last target back to a PNG once (a temporary change, with `compushady.utils.save_texture`) and look at it: both panels over the horizon.

- [ ] **Step 3: README and spec.** Put the sizes of the wheels that Task 4 built in place of the Windows one if more were built.

````diff
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -58,6 +58,8 @@ Consider sponsoring the project by becoming a patron: https://www.patreon.com/rd
 * **Python 3.6+**, through ctypes: one wheel per platform serves every Python version. No
   compiler and no numpy needed; with numpy, or any DLPack library such as PyTorch, mapped
   buffers are arrays with no copy.
+* **HTML and CSS pages** drawn into textures by the GPU, for HUDs and panels
+  ([compushady.html](#compushadyhtml), an optional package).
 * **GPU memory sharing:** shared buffers and textures export their memory as an OS handle, for
   another device or API; [CUDA frameworks](#sharing-gpu-memory-cuda-and-other-devices)
   (CuPy, PyTorch, Numba) see a shared buffer as a CUDA array, with no copy and no CUDA toolkit,
@@ -2303,6 +2305,51 @@ In Rust this is `SwapchainDesc::color_space`, `Device::surface_formats`,
 with patches from 80 to 4000 nits in the best colour space the display lists; the same in Rust is
 `cargo run -p compushady --features utils-window --example hdr`.
 
+### compushady.html
+
+HTML and CSS drawn by the GPU into a texture you already have, over what it holds: HUDs, panels,
+menus. It is an optional package, 13 MB on Windows (compushady's native library, built with the
+[Blitz](https://github.com/DioxusLabs/blitz) engine):
+
+```sh
+pip install compushady[html]
+```
+
+```python
+from compushady import Texture2D
+from compushady.formats import R8G8B8A8_UNORM
+from compushady.html import Click, HtmlView
+
+target = Texture2D(1280, 720, R8G8B8A8_UNORM)   # with your frame in it
+hud = HtmlView(1280, 720)
+hud.load_html("<style>#speed { color: #fff; font: 48px sans-serif }</style><div id=speed></div>")
+speed = hud.query("#speed")                     # a node, found once
+
+while running:
+    hud.set_text(speed, "{0:.0f} km/h".format(kmh))
+    hud.update()                                # style and layout; True if anything changed
+    hud.render_to(target)                       # or hud.draw(command_list, target)
+    for event in hud.poll_events():             # Click, Input, Navigate, Cursor
+        if isinstance(event, Click) and event.id == "ok":
+            ...
+```
+
+* Change the page and send input (`pointer_move`, `pointer_down`, `pointer_up`, `wheel`, `key`,
+  `text_input`) first, then `update`, then draw. A frame where nothing changed costs next to nothing.
+* Targets are `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, their sRGB variants and `R16G16B16A16_FLOAT`
+  (`white_scale` sets the paper white of an HDR target).
+* `add_resource(name, data)`, `add_font(data)` and `set_base_dir(path)`, before `load_html`, give the
+  page its images, stylesheets and fonts. Nothing is fetched from the network and no JavaScript runs.
+* A view is used on the thread that made it.
+* No filters, blend modes, `mask` or `background-clip: text`: the docs of the Rust module
+  `compushady::html` (Cargo feature `html`) list what is drawn instead.
+* [examples/html_hud.py](https://github.com/rdeioris/compushady/blob/main/examples/html_hud.py) is a
+  HUD over a moving scene in a window. From C: `compushady_html_*` in
+  [html.rs](https://github.com/rdeioris/compushady/blob/main/crates/compushady-capi/src/html.rs).
+
+In a source checkout, `cargo build --release -p compushady-capi --features html` (Rust 1.96) builds
+the library with it.
+
 ## Rust
 
 The Python module is a thin ctypes layer over the `compushady` crate, which you can use directly:
@@ -2585,7 +2632,7 @@ the buffer otherwise (vertices, indices, indirect arguments, copies) stays allow
 | `COMPUSHADY_PIPELINE_CACHE` | `1` keeps the driver pipeline caches (Vulkan, D3D12) on disk for every device |
 | `COMPUSHADY_D3D12_SDK` | folder with the [Agility SDK](#shader-execution-reordering-on-d3d12)'s `D3D12Core.dll` (and optionally WARP's `d3d10warp.dll`): every D3D12 device is created on that runtime (Shader Model 6.9) |
 | `COMPUSHADY_D3D12_WARP` | `1` makes D3D12 list only WARP, the software adapter (no GPU is probed or opened) |
-| `COMPUSHADY_HTML_FLAT` | (Rust, `html` feature) `1` makes the HTML page shader take its instances as flat varyings, `0` makes it load them from the buffer, on any device (by default flat on Adreno only); for measuring and testing either shader |
+| `COMPUSHADY_HTML_FLAT` | (Rust `html` feature, `compushady.html`) `1` makes the HTML page shader take its instances as flat varyings, `0` makes it load them from the buffer, on any device (by default flat on Adreno only); for measuring and testing either shader |
 | `COMPUSHADY_TEST_DEBUG` | (Rust tests) `1` runs the tests on debug devices, with the validation layers (on Vulkan, synchronization validation included) |
 
 ## Building from source
diff --git a/docs/superpowers/specs/2026-12-15-compushady-html-design.md b/docs/superpowers/specs/2026-12-15-compushady-html-design.md
--- a/docs/superpowers/specs/2026-12-15-compushady-html-design.md
+++ b/docs/superpowers/specs/2026-12-15-compushady-html-design.md
@@ -1,6 +1,6 @@
 # compushady::html: HTML/CSS drawn into compushady textures
 
-Date: 2026-12-15. Status: stages 1 to 4 implemented (headless page; GPU painter for rectangles, borders, clips, text, paths, gradients, box shadows, images and opacity groups; HUD examples and their cost on desktop and on the Quest 2). Blend modes are blended normally; filters, `mask` and `background-clip: text` are not applied, stroked text is filled and synthetic bold is drawn regular. D3D12 has run on the software adapter (WARP) only, never on a GPU. The Quest 2 is measured, with the headset asleep (low GPU clocks).
+Date: 2026-12-15. Status: stages 1 to 5 implemented (headless page; GPU painter for rectangles, borders, clips, text, paths, gradients, box shadows, images and opacity groups; HUD examples and their cost on desktop and on the Quest 2; C ABI and `compushady.html` in Python). Blend modes are blended normally; filters, `mask` and `background-clip: text` are not applied, stroked text is filled and synthetic bold is drawn regular. D3D12 has run on the software adapter (WARP) only, never on a GPU. The Quest 2 is measured, with the headset asleep (low GPU clocks).
 
 ## Goal
 
@@ -348,13 +348,32 @@ are all at depth 1, has one layer pass.
   directory. Anything else fails the request (logged), never the document.
 - System fonts through Blitz's default, plus `add_font(bytes)`.
 
-## C ABI and Python (after the Rust module works)
-
-Blitz is large (the spike executable was 24 MB), so it does not go into `compushady_native`.
-A separate cdylib and optional Python package share the caller's device through the native
-adoption mechanism (`crates/compushady-adopt-test` exercises it). API: the same calls as above,
-with node handles as integers and events as a polled array. The Python module is
-`compushady.html` (a thin module in the main package that loads an optional native wheel).
+## C ABI and Python
+
+Blitz is large: `compushady_native` is 17.1 MB on Windows without it and 35.3 MB with it. So the
+Cargo feature `html` of `crates/compushady-capi` is off by default, and the `compushady-html` wheel
+(13.2 MB on Windows) carries `compushady_native` built with it: the whole library, not an addition.
+`import compushady` loads that one in place of its own when a `VERSION` file says both are of the
+same version; another version is ignored with a warning. `compushady.html` is a module of the main
+package that raises `ImportError` when the loaded library has no `compushady_html_*`.
+
+- **Why not a second library next to the first** (the first design: a cdylib that adopts the
+  caller's device). Two copies of compushady cannot record into one command list, so `draw` would be
+  lost and every HUD would be a submission of its own; every target would have to be exported and
+  adopted, and would then rest in the common state between submissions; wgpu devices cannot be
+  adopted at all. The price of one library is 17 MB of it twice on disk.
+- **API**: the calls of `HtmlView`, `compushady_html_*` in `crates/compushady-capi/src/html.rs`. Text
+  and event lists given out are owned by the caller.
+- **Nodes**: Blitz's 64-bit id and the number of the document, as a struct in C and as one int in
+  Python (`document << 64 | id`).
+- **Threads**: Blitz's document is not `Send`, so a view is refused on any thread but its own. Freeing
+  is allowed anywhere, since Python's garbage collector runs on any thread: the view is then dropped
+  at its own thread's next create, update or free (never, if that thread has ended).
+- **Keys** are the web's names (`"Enter"`, `"ArrowLeft"`); modifiers are Shift, Control, Alt and Meta.
+- **fontconfig** (Linux) is loaded at run time, not linked, so the wheel needs neither it nor its
+  headers. Without it there are no system fonts, only `add_font`.
+- **Licences**: Stylo and its helpers are MPL-2.0; `LICENSES.txt` in the wheel lists them with where
+  their source is.
 
 ## Testing
 
@@ -586,7 +605,7 @@ with node handles as integers and events as a polled array. The Python module is
    masks. Fidelity tests for those.
 4. Gradients, opacity layers, box shadows, images, arbitrary path masks. Done (stage 3).
 5. Command-list `draw`, HUD example, measurements on desktop and Quest. Done (stage 4).
-6. C ABI library and Python package.
+6. C ABI and Python package. Done (stage 5).
 
 ## Risks
 
````

- [ ] **Step 4: The README's code** runs as written with `kmh = 1` and the loop's body once (software adapter).

- [ ] **Step 5: Commit** the three files: `Python: html HUD example; docs and spec for stage 5`

---

## After the last task

On the finished branch: the Windows headless html tests (`--lib html::`, `html_events`, `html_dom`, `html_resources`, `html_reference`), `cargo check` with and without `html`, `test_html` and `test_html_package` on every machine and backend of Task 2, and the existing Python suite's `test_capi`, `test_command_list` and `test_native` on Linux with the html library loaded (it replaces the normal one for everybody who installs the package). Then the final review.

Not in this stage: publishing (the name `compushady-html` on PyPI is registered by the first upload, which is the user's), Python on Android, feeding a `compushady.utils` window to a page with one call.
