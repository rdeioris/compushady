//! Physical keys (USB HID usage IDs, keyboard page) and mouse buttons.

/// A physical key, named after the US layout. Values are USB HID usage IDs; 0 = unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Key(pub u32);

impl Key {
    pub const UNKNOWN: Key = Key(0);
}

macro_rules! keys {
    ($($name:ident = $value:expr, $winit:ident;)*) => {
        impl Key {
            $(pub const $name: Key = Key($value);)*
            /// Every named key, in value order.
            pub const ALL: &'static [Key] = &[$(Key::$name),*];
            /// The constant's name ("A", "ESCAPE", ...).
            pub fn name(self) -> Option<&'static str> {
                match self.0 {
                    $($value => Some(stringify!($name)),)*
                    _ => None,
                }
            }
        }

        // used by Task 7 (App)
        #[allow(dead_code)]
        pub(crate) fn from_winit(code: winit::keyboard::KeyCode) -> Key {
            use winit::keyboard::KeyCode as K;
            match code {
                $(K::$winit => Key::$name,)*
                _ => Key::UNKNOWN,
            }
        }
    };
}

keys! {
    A = 0x04, KeyA; B = 0x05, KeyB; C = 0x06, KeyC; D = 0x07, KeyD; E = 0x08, KeyE; F = 0x09, KeyF;
    G = 0x0A, KeyG; H = 0x0B, KeyH; I = 0x0C, KeyI; J = 0x0D, KeyJ; K = 0x0E, KeyK; L = 0x0F, KeyL;
    M = 0x10, KeyM; N = 0x11, KeyN; O = 0x12, KeyO; P = 0x13, KeyP; Q = 0x14, KeyQ; R = 0x15, KeyR;
    S = 0x16, KeyS; T = 0x17, KeyT; U = 0x18, KeyU; V = 0x19, KeyV; W = 0x1A, KeyW; X = 0x1B, KeyX;
    Y = 0x1C, KeyY; Z = 0x1D, KeyZ;
    DIGIT1 = 0x1E, Digit1; DIGIT2 = 0x1F, Digit2; DIGIT3 = 0x20, Digit3; DIGIT4 = 0x21, Digit4;
    DIGIT5 = 0x22, Digit5; DIGIT6 = 0x23, Digit6; DIGIT7 = 0x24, Digit7; DIGIT8 = 0x25, Digit8;
    DIGIT9 = 0x26, Digit9; DIGIT0 = 0x27, Digit0;
    ENTER = 0x28, Enter; ESCAPE = 0x29, Escape; BACKSPACE = 0x2A, Backspace; TAB = 0x2B, Tab;
    SPACE = 0x2C, Space; MINUS = 0x2D, Minus; EQUAL = 0x2E, Equal; BRACKET_LEFT = 0x2F, BracketLeft;
    BRACKET_RIGHT = 0x30, BracketRight; BACKSLASH = 0x31, Backslash; SEMICOLON = 0x33, Semicolon;
    QUOTE = 0x34, Quote; BACKQUOTE = 0x35, Backquote; COMMA = 0x36, Comma; PERIOD = 0x37, Period;
    SLASH = 0x38, Slash; CAPS_LOCK = 0x39, CapsLock;
    F1 = 0x3A, F1; F2 = 0x3B, F2; F3 = 0x3C, F3; F4 = 0x3D, F4; F5 = 0x3E, F5; F6 = 0x3F, F6;
    F7 = 0x40, F7; F8 = 0x41, F8; F9 = 0x42, F9; F10 = 0x43, F10; F11 = 0x44, F11; F12 = 0x45, F12;
    PRINT_SCREEN = 0x46, PrintScreen; SCROLL_LOCK = 0x47, ScrollLock; PAUSE = 0x48, Pause;
    INSERT = 0x49, Insert; HOME = 0x4A, Home; PAGE_UP = 0x4B, PageUp; DELETE = 0x4C, Delete;
    END = 0x4D, End; PAGE_DOWN = 0x4E, PageDown;
    RIGHT = 0x4F, ArrowRight; LEFT = 0x50, ArrowLeft; DOWN = 0x51, ArrowDown; UP = 0x52, ArrowUp;
    NUM_LOCK = 0x53, NumLock; NUMPAD_DIVIDE = 0x54, NumpadDivide; NUMPAD_MULTIPLY = 0x55, NumpadMultiply;
    NUMPAD_SUBTRACT = 0x56, NumpadSubtract; NUMPAD_ADD = 0x57, NumpadAdd; NUMPAD_ENTER = 0x58, NumpadEnter;
    NUMPAD1 = 0x59, Numpad1; NUMPAD2 = 0x5A, Numpad2; NUMPAD3 = 0x5B, Numpad3; NUMPAD4 = 0x5C, Numpad4;
    NUMPAD5 = 0x5D, Numpad5; NUMPAD6 = 0x5E, Numpad6; NUMPAD7 = 0x5F, Numpad7; NUMPAD8 = 0x60, Numpad8;
    NUMPAD9 = 0x61, Numpad9; NUMPAD0 = 0x62, Numpad0; NUMPAD_DECIMAL = 0x63, NumpadDecimal;
    INTL_BACKSLASH = 0x64, IntlBackslash; CONTEXT_MENU = 0x65, ContextMenu; NUMPAD_EQUAL = 0x67, NumpadEqual;
    F13 = 0x68, F13; F14 = 0x69, F14; F15 = 0x6A, F15; F16 = 0x6B, F16; F17 = 0x6C, F17; F18 = 0x6D, F18;
    F19 = 0x6E, F19; F20 = 0x6F, F20; F21 = 0x70, F21; F22 = 0x71, F22; F23 = 0x72, F23; F24 = 0x73, F24;
    CONTROL_LEFT = 0xE0, ControlLeft; SHIFT_LEFT = 0xE1, ShiftLeft; ALT_LEFT = 0xE2, AltLeft;
    SUPER_LEFT = 0xE3, SuperLeft; CONTROL_RIGHT = 0xE4, ControlRight; SHIFT_RIGHT = 0xE5, ShiftRight;
    ALT_RIGHT = 0xE6, AltRight; SUPER_RIGHT = 0xE7, SuperRight;
}

/// A mouse button: LEFT 0, RIGHT 1, MIDDLE 2, BACK 3, FORWARD 4, others from 5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct MouseButton(pub u32);

impl MouseButton {
    pub const LEFT: MouseButton = MouseButton(0);
    pub const RIGHT: MouseButton = MouseButton(1);
    pub const MIDDLE: MouseButton = MouseButton(2);
    pub const BACK: MouseButton = MouseButton(3);
    pub const FORWARD: MouseButton = MouseButton(4);
    /// The n-th other button.
    pub const fn other(n: u16) -> MouseButton {
        MouseButton(5 + n as u32)
    }
}

// used by Task 7 (App)
#[allow(dead_code)]
pub(crate) fn button_from_winit(b: winit::event::MouseButton) -> MouseButton {
    use winit::event::MouseButton as B;
    match b {
        B::Left => MouseButton::LEFT,
        B::Right => MouseButton::RIGHT,
        B::Middle => MouseButton::MIDDLE,
        B::Back => MouseButton::BACK,
        B::Forward => MouseButton::FORWARD,
        B::Other(n) => MouseButton::other(n),
    }
}
