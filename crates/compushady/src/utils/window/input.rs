use super::event::{Event, EventKind, Touch, TouchPhase};
use super::keys::{Key, MouseButton};

/// A window's input, folded from its events. "Pressed" and "released" mean during the
/// current frame (since the previous poll, wait or run frame).
#[derive(Debug, Clone, Default)]
pub struct Input {
    down: [u64; 4],
    pressed: [u64; 4],
    released: [u64; 4],
    buttons_down: u32,
    buttons_pressed: u32,
    buttons_released: u32,
    mouse: Option<(f32, f32)>,
    delta: (f32, f32),
    wheel: (f32, f32),
    text: String,
    touches: Vec<Touch>,
    focused: bool,
}

/// `Input` as plain data for C and Python: key bitsets (bit k of word k / 64 = `Key(k)`),
/// button bitsets (bit b = `MouseButton(b)`, b < 32).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct InputState {
    pub down: [u64; 4],
    pub pressed: [u64; 4],
    pub released: [u64; 4],
    pub buttons_down: u32,
    pub buttons_pressed: u32,
    pub buttons_released: u32,
    pub has_mouse: u32,
    pub mouse_x: f32,
    pub mouse_y: f32,
    pub delta_x: f32,
    pub delta_y: f32,
    pub wheel_x: f32,
    pub wheel_y: f32,
    pub focused: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<InputState>() == 144);

fn bit(set: &[u64; 4], k: u32) -> bool {
    k < 256 && set[(k / 64) as usize] >> (k % 64) & 1 != 0
}

fn set(set: &mut [u64; 4], k: u32, on: bool) {
    if k < 256 {
        let m = 1u64 << (k % 64);
        if on { set[(k / 64) as usize] |= m } else { set[(k / 64) as usize] &= !m }
    }
}

fn button(set: u32, b: MouseButton) -> bool {
    b.0 < 32 && set >> b.0 & 1 != 0
}

impl Input {
    /// The key is held.
    pub fn key_down(&self, key: Key) -> bool {
        bit(&self.down, key.0)
    }
    /// Went down this frame (auto-repeat does not count).
    pub fn key_pressed(&self, key: Key) -> bool {
        bit(&self.pressed, key.0)
    }
    /// Went up this frame.
    pub fn key_released(&self, key: Key) -> bool {
        bit(&self.released, key.0)
    }
    /// The mouse button is held.
    pub fn button_down(&self, b: MouseButton) -> bool {
        button(self.buttons_down, b)
    }
    /// Went down this frame.
    pub fn button_pressed(&self, b: MouseButton) -> bool {
        button(self.buttons_pressed, b)
    }
    /// Went up this frame.
    pub fn button_released(&self, b: MouseButton) -> bool {
        button(self.buttons_released, b)
    }
    /// Physical pixels from the top-left corner; `None` while the cursor is outside.
    pub fn mouse_position(&self) -> Option<(f32, f32)> {
        self.mouse
    }
    /// Raw device motion this frame (focused window only).
    pub fn mouse_delta(&self) -> (f32, f32) {
        self.delta
    }
    /// Scroll this frame, in pixels (1 line = 20 px).
    pub fn wheel(&self) -> (f32, f32) {
        self.wheel
    }
    /// Text typed this frame.
    pub fn text(&self) -> &str {
        &self.text
    }
    /// The touches that are down.
    pub fn touches(&self) -> &[Touch] {
        &self.touches
    }
    /// The window has the keyboard focus.
    pub fn focused(&self) -> bool {
        self.focused
    }

    /// The state as plain data (`InputState`).
    pub fn state(&self) -> InputState {
        InputState {
            down: self.down,
            pressed: self.pressed,
            released: self.released,
            buttons_down: self.buttons_down,
            buttons_pressed: self.buttons_pressed,
            buttons_released: self.buttons_released,
            has_mouse: self.mouse.is_some() as u32,
            mouse_x: self.mouse.map_or(0.0, |m| m.0),
            mouse_y: self.mouse.map_or(0.0, |m| m.1),
            delta_x: self.delta.0,
            delta_y: self.delta.1,
            wheel_x: self.wheel.0,
            wheel_y: self.wheel.1,
            focused: self.focused as u32,
            _pad: 0,
        }
    }

    /// Start a new frame: forget this frame's edges, motion and text, and touches that ended.
    pub(crate) fn begin_frame(&mut self) {
        self.pressed = [0; 4];
        self.released = [0; 4];
        self.buttons_pressed = 0;
        self.buttons_released = 0;
        self.delta = (0.0, 0.0);
        self.wheel = (0.0, 0.0);
        self.text.clear();
        self.touches.retain(|t| t.phase != TouchPhase::ENDED && t.phase != TouchPhase::CANCELLED);
    }

    pub(crate) fn apply(&mut self, e: &Event) {
        match e.kind {
            EventKind::KEY if e.code != Key::UNKNOWN.0 => {
                if e.pressed() {
                    if !e.repeat() {
                        set(&mut self.pressed, e.code, true);
                    }
                    set(&mut self.down, e.code, true);
                } else {
                    if bit(&self.down, e.code) {
                        set(&mut self.released, e.code, true);
                    }
                    set(&mut self.down, e.code, false);
                }
            }
            // Control characters (Enter, Backspace, Tab) are not text (D6).
            EventKind::TEXT => self.text.extend(e.text().filter(|c| !c.is_control())),
            EventKind::MOUSE_MOVE => self.mouse = Some((e.x, e.y)),
            EventKind::MOUSE_LEFT => self.mouse = None,
            EventKind::MOUSE_BUTTON if e.code < 32 => {
                let m = 1u32 << e.code;
                if e.pressed() {
                    self.buttons_down |= m;
                    self.buttons_pressed |= m;
                } else if self.buttons_down & m != 0 {
                    self.buttons_down &= !m;
                    self.buttons_released |= m;
                }
            }
            EventKind::WHEEL => self.wheel = (self.wheel.0 + e.x, self.wheel.1 + e.y),
            EventKind::MOUSE_DELTA => self.delta = (self.delta.0 + e.x, self.delta.1 + e.y),
            EventKind::TOUCH => {
                let t = Touch { id: e.code, phase: TouchPhase(e.extra), x: e.x, y: e.y };
                match self.touches.iter_mut().find(|o| o.id == t.id) {
                    Some(o) => *o = t,
                    None => self.touches.push(t),
                }
            }
            EventKind::FOCUSED => {
                self.focused = e.pressed();
                if !self.focused {
                    // winit sends no releases for keys held while focus moves away.
                    for w in 0..4 {
                        self.released[w] |= self.down[w];
                    }
                    self.down = [0; 4];
                    self.buttons_released |= self.buttons_down;
                    self.buttons_down = 0;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::window::event::{Event, EventKind, TouchPhase, WindowId};
    use crate::utils::window::keys::{Key, MouseButton};

    const W: WindowId = WindowId(1);

    fn key(k: Key, pressed: bool, repeat: bool) -> Event {
        Event::new(EventKind::KEY, W).flags(pressed as u32 | (repeat as u32) << 1).code(k.0, 0)
    }

    #[test]
    fn pressed_and_released_in_one_frame() {
        let mut i = Input::default();
        i.apply(&key(Key::A, true, false));
        i.apply(&key(Key::A, false, false));
        assert!(i.key_pressed(Key::A) && i.key_released(Key::A) && !i.key_down(Key::A));
        i.begin_frame();
        assert!(!i.key_pressed(Key::A) && !i.key_released(Key::A));
    }

    #[test]
    fn repeat_is_not_a_press() {
        let mut i = Input::default();
        i.apply(&key(Key::SPACE, true, false));
        i.begin_frame();
        i.apply(&key(Key::SPACE, true, true));
        assert!(i.key_down(Key::SPACE) && !i.key_pressed(Key::SPACE));
        i.apply(&key(Key::UNKNOWN, true, false));
        assert!(!i.key_down(Key::UNKNOWN));
    }

    #[test]
    fn focus_loss_releases_everything() {
        let mut i = Input::default();
        i.apply(&Event::new(EventKind::FOCUSED, W).flags(1));
        i.apply(&key(Key::W, true, false));
        i.apply(&Event::new(EventKind::MOUSE_BUTTON, W).flags(1).code(MouseButton::LEFT.0, 0));
        i.begin_frame();
        i.apply(&Event::new(EventKind::FOCUSED, W).flags(0));
        assert!(!i.focused() && !i.key_down(Key::W) && i.key_released(Key::W));
        assert!(!i.button_down(MouseButton::LEFT) && i.button_released(MouseButton::LEFT));
    }

    #[test]
    fn mouse_delta_wheel_and_text_accumulate() {
        let mut i = Input::default();
        assert_eq!(i.mouse_position(), None);
        i.apply(&Event::new(EventKind::MOUSE_MOVE, W).at(3.0, 4.0));
        i.apply(&Event::new(EventKind::MOUSE_DELTA, W).at(1.0, 2.0));
        i.apply(&Event::new(EventKind::MOUSE_DELTA, W).at(0.5, -1.0));
        i.apply(&Event::new(EventKind::WHEEL, W).at(0.0, 20.0));
        i.apply(&Event::new(EventKind::TEXT, W).code('h' as u32, 0));
        i.apply(&Event::new(EventKind::TEXT, W).code('é' as u32, 0));
        assert_eq!(i.mouse_position(), Some((3.0, 4.0)));
        assert_eq!(i.mouse_delta(), (1.5, 1.0));
        assert_eq!(i.wheel(), (0.0, 20.0));
        assert_eq!(i.text(), "hé");
        i.apply(&Event::new(EventKind::MOUSE_LEFT, W));
        assert_eq!(i.mouse_position(), None);
        i.begin_frame();
        assert_eq!((i.mouse_delta(), i.wheel(), i.text()), ((0.0, 0.0), (0.0, 0.0), ""));
    }

    #[test]
    fn touches_live_until_the_frame_after_they_end() {
        let mut i = Input::default();
        let t = |phase: TouchPhase, x| Event::new(EventKind::TOUCH, W).code(7, phase.0).at(x, 1.0);
        i.apply(&t(TouchPhase::STARTED, 1.0));
        i.apply(&t(TouchPhase::MOVED, 2.0));
        assert_eq!(i.touches().len(), 1);
        assert_eq!((i.touches()[0].phase, i.touches()[0].x), (TouchPhase::MOVED, 2.0));
        i.begin_frame();
        i.apply(&t(TouchPhase::ENDED, 3.0));
        assert_eq!(i.touches()[0].phase, TouchPhase::ENDED);
        i.begin_frame();
        assert!(i.touches().is_empty());
    }

    #[test]
    fn layouts_and_state() {
        assert_eq!(std::mem::size_of::<Event>(), 32);
        assert_eq!(std::mem::size_of::<InputState>(), 144);
        assert_eq!(Key::A.0, 0x04);
        assert_eq!(Key::ESCAPE.name(), Some("ESCAPE"));
        assert!(Key::ALL.len() > 100);
        let mut i = Input::default();
        i.apply(&key(Key::SUPER_RIGHT, true, false));
        let s = i.state();
        assert_eq!(s.down[3] >> (0xE7 - 192) & 1, 1);
    }
}
