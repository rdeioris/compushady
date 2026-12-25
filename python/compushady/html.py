"""HTML and CSS pages drawn into textures by the GPU: ``HtmlView``.

Part of compushady's native library (the ``html`` feature of ``compushady-capi``, on by default). No
JavaScript runs and nothing is fetched from the network. What CSS is not drawn is listed in the
documentation of the Rust module ``compushady::html``; the first time a page uses any of it nothing
is raised.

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

from compushady._native import _check, _command_list_arg, _cstr, _Handle, _lib, _out, _resource_arg, _sig, _take_string, _u32, _u64, _usize, _vp

if not hasattr(_lib, "compushady_html_create"):
    raise ImportError("this compushady library was built without HTML pages (the html feature of compushady-capi)")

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
    ``load_html``. A node is only for the view that gave it: another view may take it for one of
    its own. Use a view on the thread that made it (ValueError elsewhere), and drop it there: a
    view freed after its thread ended is never released."""

    _free = _lib.compushady_html_free

    def __init__(self, width, height, scale=1.0, atlas_size=0, device=None):
        from compushady import _device_or_current

        self.device = _device_or_current(device)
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
        _check(_lib.compushady_html_draw(self, _command_list_arg(command_list.handle), _resource_arg(target.handle), self._draw_desc(x, y, clear, white_scale)))

    def render_to(self, target, x=0, y=0, clear=None, white_scale=1.0):
        """As ``draw``, in a command list of its own that is submitted and waited for."""
        _check(_lib.compushady_html_render_to(self, _resource_arg(target.handle), self._draw_desc(x, y, clear, white_scale)))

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
