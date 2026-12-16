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

/// A node of the document that was loaded when it was found. Compare both fields. A node is only
/// for the view that gave it: another view may take it for one of its own.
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
    /// Multiplier of the linear colour on sRGB and float targets. 1.0 is the normal value: a zeroed
    /// struct has 0, a black page on sRGB and float targets.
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
    /// Click and input: the target. Zeroes otherwise, which is no mark of "none": check `kind` first.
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
/// keep what they use: the view may go first. A view freed after its thread ended is never
/// released: drop a view on its thread. Freeing while another call uses the view is undefined.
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
