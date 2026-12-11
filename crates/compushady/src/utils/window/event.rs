use super::keys::{Key, MouseButton};

/// A window of an `App`; 0 is "no window" (app-level events). Never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct WindowId(pub u64);

/// What happened; the constants below say how an `Event`'s fields are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct EventKind(pub u32);

impl EventKind {
    /// x, y = new width, height (physical pixels).
    pub const RESIZED: EventKind = EventKind(1);
    pub const CLOSE_REQUESTED: EventKind = EventKind(2);
    /// flags 1 = gained.
    pub const FOCUSED: EventKind = EventKind(3);
    /// code = `Key`, extra = scancode, flags 1 = pressed, 2 = repeat.
    pub const KEY: EventKind = EventKind(4);
    /// code = Unicode scalar value.
    pub const TEXT: EventKind = EventKind(5);
    /// x, y = cursor position.
    pub const MOUSE_MOVE: EventKind = EventKind(6);
    /// code = `MouseButton`, flags 1 = pressed, x, y = cursor position.
    pub const MOUSE_BUTTON: EventKind = EventKind(7);
    /// x, y = scroll in pixels (1 line = 20 px).
    pub const WHEEL: EventKind = EventKind(8);
    /// x, y = raw device motion (focused window only).
    pub const MOUSE_DELTA: EventKind = EventKind(9);
    /// code = touch id (low 32 bits), extra = `TouchPhase`, x, y = position.
    pub const TOUCH: EventKind = EventKind(10);
    /// x = new scale factor.
    pub const SCALE_FACTOR: EventKind = EventKind(11);
    /// App level (window 0): Android paused the app; swapchains are gone.
    pub const SUSPENDED: EventKind = EventKind(12);
    /// App level (window 0).
    pub const RESUMED: EventKind = EventKind(13);
    /// The cursor left the window.
    pub const MOUSE_LEFT: EventKind = EventKind(14);
    /// App level (window 0): a [`Waker`](super::Waker) woke the loop (one per frame however
    /// many wakes came).
    pub const WAKE: EventKind = EventKind(15);
}

/// The stage of a touch (the `extra` of a TOUCH event, `Touch::phase`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct TouchPhase(pub u32);

impl TouchPhase {
    pub const STARTED: TouchPhase = TouchPhase(0);
    pub const MOVED: TouchPhase = TouchPhase(1);
    pub const ENDED: TouchPhase = TouchPhase(2);
    pub const CANCELLED: TouchPhase = TouchPhase(3);
}

/// One input or window event; the same 32-byte layout in Rust, C and Python.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Event {
    pub kind: EventKind,
    pub flags: u32,
    pub window: WindowId,
    pub code: u32,
    pub extra: u32,
    pub x: f32,
    pub y: f32,
}

const _: () = assert!(std::mem::size_of::<Event>() == 32);
const _: () = assert!(std::mem::size_of::<Touch>() == 16);

impl Event {
    pub(crate) fn new(kind: EventKind, window: WindowId) -> Self {
        Self { kind, window, ..Default::default() }
    }
    pub(crate) fn flags(mut self, flags: u32) -> Self {
        self.flags = flags;
        self
    }
    pub(crate) fn code(mut self, code: u32, extra: u32) -> Self {
        self.code = code;
        self.extra = extra;
        self
    }
    pub(crate) fn at(mut self, x: f32, y: f32) -> Self {
        self.x = x;
        self.y = y;
        self
    }

    /// KEY and MOUSE_BUTTON: pressed; FOCUSED: gained.
    pub fn pressed(&self) -> bool {
        self.flags & 1 != 0
    }
    /// KEY: this press is an auto-repeat.
    pub fn repeat(&self) -> bool {
        self.flags & 2 != 0
    }
    /// The key of a KEY event.
    pub fn key(&self) -> Option<Key> {
        (self.kind == EventKind::KEY).then_some(Key(self.code))
    }
    /// The button of a MOUSE_BUTTON event.
    pub fn button(&self) -> Option<MouseButton> {
        (self.kind == EventKind::MOUSE_BUTTON).then_some(MouseButton(self.code))
    }
    /// The character of a TEXT event.
    pub fn text(&self) -> Option<char> {
        if self.kind == EventKind::TEXT { char::from_u32(self.code) } else { None }
    }
    /// The phase of a TOUCH event.
    pub fn touch_phase(&self) -> Option<TouchPhase> {
        (self.kind == EventKind::TOUCH).then_some(TouchPhase(self.extra))
    }
    /// The `x`, `y` fields.
    pub fn position(&self) -> (f32, f32) {
        (self.x, self.y)
    }
}

/// An active touch ([`Input::touches`](super::Input::touches)).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Touch {
    pub id: u32,
    pub phase: TouchPhase,
    pub x: f32,
    pub y: f32,
}
