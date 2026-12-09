//! Pads as plain state: buttons, axes and the events of a frame. Knows nothing of gilrs.

/// A pad; it keeps its id when it is unplugged and comes back (Windows and Linux; on macOS a
/// replugged pad gets a new id).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(transparent)]
pub struct GamepadId(pub u32);

/// A button, named by position (`SOUTH` is A on an Xbox pad, the cross on a PlayStation one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(transparent)]
pub struct GamepadButton(pub u32);

impl GamepadButton {
    pub const SOUTH: GamepadButton = GamepadButton(0);
    pub const EAST: GamepadButton = GamepadButton(1);
    pub const WEST: GamepadButton = GamepadButton(2);
    pub const NORTH: GamepadButton = GamepadButton(3);
    pub const LEFT_BUMPER: GamepadButton = GamepadButton(4);
    pub const RIGHT_BUMPER: GamepadButton = GamepadButton(5);
    pub const LEFT_TRIGGER: GamepadButton = GamepadButton(6);
    pub const RIGHT_TRIGGER: GamepadButton = GamepadButton(7);
    pub const SELECT: GamepadButton = GamepadButton(8);
    pub const START: GamepadButton = GamepadButton(9);
    pub const MODE: GamepadButton = GamepadButton(10);
    pub const LEFT_STICK: GamepadButton = GamepadButton(11);
    pub const RIGHT_STICK: GamepadButton = GamepadButton(12);
    pub const DPAD_UP: GamepadButton = GamepadButton(13);
    pub const DPAD_DOWN: GamepadButton = GamepadButton(14);
    pub const DPAD_LEFT: GamepadButton = GamepadButton(15);
    pub const DPAD_RIGHT: GamepadButton = GamepadButton(16);
}

/// Sticks go from -1 to 1, up and right positive; triggers from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(transparent)]
pub struct GamepadAxis(pub u32);

impl GamepadAxis {
    pub const LEFT_X: GamepadAxis = GamepadAxis(0);
    pub const LEFT_Y: GamepadAxis = GamepadAxis(1);
    pub const RIGHT_X: GamepadAxis = GamepadAxis(2);
    pub const RIGHT_Y: GamepadAxis = GamepadAxis(3);
    pub const LEFT_TRIGGER: GamepadAxis = GamepadAxis(4);
    pub const RIGHT_TRIGGER: GamepadAxis = GamepadAxis(5);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Stick(pub u32);

impl Stick {
    pub const LEFT: Stick = Stick(0);
    pub const RIGHT: Stick = Stick(1);
}

/// What happened; the constants say how a `GamepadEvent`'s fields are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct GamepadEventKind(pub u32);

impl GamepadEventKind {
    pub const CONNECTED: GamepadEventKind = GamepadEventKind(1);
    pub const DISCONNECTED: GamepadEventKind = GamepadEventKind(2);
    /// code = `GamepadButton`, flags 1 = pressed.
    pub const BUTTON: GamepadEventKind = GamepadEventKind(3);
    /// code = `GamepadAxis`, value = its new position.
    pub const AXIS: GamepadEventKind = GamepadEventKind(4);
}

/// The same 24-byte layout in Rust, C and Python.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct GamepadEvent {
    pub kind: GamepadEventKind,
    pub pad: GamepadId,
    pub code: u32,
    pub flags: u32,
    pub value: f32,
    pub _pad: u32,
}

/// A pad as plain data for C and Python: bit b of a set = `GamepadButton(b)`, `axes[a]` =
/// `GamepadAxis(a)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct GamepadState {
    pub connected: u32,
    pub down: u32,
    pub pressed: u32,
    pub released: u32,
    pub axes: [f32; 6],
}

const _: () = assert!(std::mem::size_of::<GamepadEvent>() == 24);
const _: () = assert!(std::mem::size_of::<GamepadState>() == 40);

/// What the system says about a pad when it connects.
#[derive(Debug, Clone, Default)]
pub(crate) struct PadInfo {
    pub name: String,
    pub vendor_id: Option<u16>,
    pub product_id: Option<u16>,
    pub rumble: bool,
}

/// A pad. "Pressed" and "released" mean during the last `Gamepads::update`.
#[derive(Debug, Clone)]
pub struct Gamepad {
    id: GamepadId,
    info: PadInfo,
    state: GamepadState,
}

fn bit(set: u32, b: GamepadButton) -> bool {
    b.0 < 32 && set >> b.0 & 1 != 0
}

impl Gamepad {
    pub fn id(&self) -> GamepadId {
        self.id
    }

    pub fn name(&self) -> &str {
        &self.info.name
    }

    /// The USB vendor id, when the system tells (the same one `utils::hid` lists).
    pub fn vendor_id(&self) -> Option<u16> {
        self.info.vendor_id
    }

    pub fn product_id(&self) -> Option<u16> {
        self.info.product_id
    }

    pub fn connected(&self) -> bool {
        self.state.connected != 0
    }

    pub fn rumble_supported(&self) -> bool {
        self.info.rumble
    }

    pub fn button_down(&self, b: GamepadButton) -> bool {
        bit(self.state.down, b)
    }

    pub fn pressed(&self, b: GamepadButton) -> bool {
        bit(self.state.pressed, b)
    }

    pub fn released(&self, b: GamepadButton) -> bool {
        bit(self.state.released, b)
    }

    /// The raw position, no deadzone; 0 for an unknown axis.
    pub fn axis(&self, a: GamepadAxis) -> f32 {
        self.state.axes.get(a.0 as usize).copied().unwrap_or(0.0)
    }

    /// A stick's (x, y) with a round deadzone of 0.15.
    pub fn stick(&self, s: Stick) -> (f32, f32) {
        self.stick_with(s, 0.15)
    }

    /// A stick's (x, y): 0 inside `deadzone`, growing from 0 at its edge, at most 1 long.
    pub fn stick_with(&self, s: Stick, deadzone: f32) -> (f32, f32) {
        let (x, y) = match s {
            Stick::LEFT => (self.axis(GamepadAxis::LEFT_X), self.axis(GamepadAxis::LEFT_Y)),
            Stick::RIGHT => (self.axis(GamepadAxis::RIGHT_X), self.axis(GamepadAxis::RIGHT_Y)),
            _ => (0.0, 0.0),
        };
        let deadzone = deadzone.clamp(0.0, 0.99);
        let length = x.hypot(y);
        if length <= deadzone || length == 0.0 {
            return (0.0, 0.0);
        }
        let k = ((length - deadzone) / (1.0 - deadzone)).min(1.0) / length;
        (x * k, y * k)
    }

    pub fn state(&self) -> GamepadState {
        self.state
    }
}

/// Every pad seen so far and the events of the current frame.
#[derive(Debug, Default)]
pub(crate) struct Pads {
    pads: Vec<Gamepad>,
    events: Vec<GamepadEvent>,
}

impl Pads {
    pub fn begin_frame(&mut self) {
        self.events.clear();
        for p in &mut self.pads {
            p.state.pressed = 0;
            p.state.released = 0;
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Gamepad> {
        self.pads.iter().filter(|p| p.connected())
    }

    pub fn get(&self, id: GamepadId) -> Option<&Gamepad> {
        self.pads.iter().find(|p| p.id == id)
    }

    pub fn events(&self) -> &[GamepadEvent] {
        &self.events
    }

    fn event(&mut self, kind: GamepadEventKind, pad: GamepadId, code: u32, flags: u32, value: f32) {
        self.events.push(GamepadEvent { kind, pad, code, flags, value, _pad: 0 });
    }

    fn connected_mut(&mut self, id: GamepadId) -> Option<&mut Gamepad> {
        self.pads.iter_mut().find(|p| p.id == id && p.state.connected != 0)
    }

    /// A pad appeared or came back; nothing happens if it is already connected.
    pub fn connect(&mut self, id: GamepadId, info: PadInfo) {
        match self.pads.iter_mut().find(|p| p.id == id) {
            Some(p) if p.state.connected != 0 => return,
            Some(p) => {
                p.info = info;
                p.state.connected = 1;
            }
            None => self.pads.push(Gamepad { id, info, state: GamepadState { connected: 1, ..Default::default() } }),
        }
        self.event(GamepadEventKind::CONNECTED, id, 0, 0, 0.0);
    }

    /// A pad went away: release what it held, center its axes.
    pub fn disconnect(&mut self, id: GamepadId) {
        let Some(p) = self.connected_mut(id) else { return };
        let (down, axes) = (p.state.down, p.state.axes);
        for b in (0..32).filter(|b| down >> b & 1 != 0) {
            self.button(id, GamepadButton(b), false);
        }
        for a in (0..axes.len()).filter(|&a| axes[a] != 0.0) {
            self.axis(id, GamepadAxis(a as u32), 0.0);
        }
        if let Some(p) = self.connected_mut(id) {
            p.state.connected = 0;
        }
        self.event(GamepadEventKind::DISCONNECTED, id, 0, 0, 0.0);
    }

    pub fn button(&mut self, id: GamepadId, b: GamepadButton, down: bool) {
        let Some(p) = self.connected_mut(id) else { return };
        if b.0 >= 32 || bit(p.state.down, b) == down {
            return;
        }
        let m = 1u32 << b.0;
        if down {
            p.state.down |= m;
            p.state.pressed |= m;
        } else {
            p.state.down &= !m;
            p.state.released |= m;
        }
        self.event(GamepadEventKind::BUTTON, id, b.0, down as u32, 0.0);
    }

    pub fn axis(&mut self, id: GamepadId, a: GamepadAxis, value: f32) {
        let Some(p) = self.connected_mut(id) else { return };
        match p.state.axes.get_mut(a.0 as usize) {
            Some(v) if *v != value => *v = value,
            _ => return,
        }
        self.event(GamepadEventKind::AXIS, id, a.0, 0, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: GamepadId = GamepadId(3);
    const A: GamepadButton = GamepadButton::SOUTH;

    fn pads() -> Pads {
        let mut p = Pads::default();
        p.connect(ID, PadInfo { name: "test pad".into(), vendor_id: Some(0x045e), product_id: None, rumble: true });
        p.begin_frame();
        p
    }

    fn pad(p: &Pads) -> &Gamepad {
        p.get(ID).unwrap()
    }

    #[test]
    fn edges_last_one_frame() {
        let mut p = pads();
        p.button(ID, A, true);
        assert!(pad(&p).button_down(A) && pad(&p).pressed(A) && !pad(&p).released(A));
        p.begin_frame();
        assert!(pad(&p).button_down(A) && !pad(&p).pressed(A));
        p.button(ID, A, true); // already down
        assert!(!pad(&p).pressed(A) && p.events().is_empty());
        p.button(ID, A, false);
        assert!(!pad(&p).button_down(A) && pad(&p).released(A));
        p.begin_frame();
        assert!(!pad(&p).released(A));
    }

    #[test]
    fn down_and_up_in_one_frame() {
        let mut p = pads();
        p.button(ID, A, true);
        p.button(ID, A, false);
        assert!(pad(&p).pressed(A) && pad(&p).released(A) && !pad(&p).button_down(A));
        let flags: Vec<u32> = p.events().iter().map(|e| e.flags).collect();
        assert_eq!(flags, [1, 0]);
    }

    #[test]
    fn disconnect_releases_everything() {
        let mut p = pads();
        p.button(ID, A, true);
        p.axis(ID, GamepadAxis::LEFT_X, 0.5);
        p.begin_frame();
        p.disconnect(ID);
        let s = pad(&p).state();
        assert_eq!((s.connected, s.down, s.released, s.axes), (0, 0, 1, [0.0; 6]));
        let kinds: Vec<u32> = p.events().iter().map(|e| e.kind.0).collect();
        assert_eq!(kinds, [3, 4, 2]);
        assert_eq!(p.iter().count(), 0);
        p.button(ID, A, true); // late events of a gone pad
        assert!(!pad(&p).button_down(A));
    }

    #[test]
    fn reconnecting_keeps_the_id() {
        let mut p = pads();
        p.disconnect(ID);
        p.begin_frame();
        p.connect(ID, PadInfo { name: "again".into(), ..Default::default() });
        p.connect(ID, PadInfo::default()); // twice: ignored
        assert_eq!(p.iter().map(|g| (g.id(), g.name())).collect::<Vec<_>>(), [(ID, "again")]);
        assert_eq!(p.events().len(), 1);
    }

    #[test]
    fn axes_report_changes_only() {
        let mut p = pads();
        p.axis(ID, GamepadAxis::LEFT_TRIGGER, 0.25);
        p.axis(ID, GamepadAxis::LEFT_TRIGGER, 0.25);
        p.axis(ID, GamepadAxis(99), 1.0);
        assert_eq!(p.events().len(), 1);
        assert_eq!((p.events()[0].code, p.events()[0].value), (4, 0.25));
        assert_eq!(pad(&p).axis(GamepadAxis::LEFT_TRIGGER), 0.25);
        assert_eq!(pad(&p).axis(GamepadAxis(99)), 0.0);
    }

    #[test]
    fn unknown_pads_are_ignored() {
        let mut p = pads();
        p.button(GamepadId(9), A, true);
        p.disconnect(GamepadId(9));
        assert!(p.events().is_empty() && p.get(GamepadId(9)).is_none());
    }

    fn stick(x: f32, y: f32, deadzone: f32) -> (f32, f32) {
        let mut p = pads();
        p.axis(ID, GamepadAxis::RIGHT_X, x);
        p.axis(ID, GamepadAxis::RIGHT_Y, y);
        pad(&p).stick_with(Stick::RIGHT, deadzone)
    }

    #[test]
    fn deadzone() {
        assert_eq!(stick(0.1, 0.1, 0.15), (0.0, 0.0)); // 0.141 long: inside
        assert_eq!(stick(0.15, 0.0, 0.15), (0.0, 0.0)); // the edge
        let (x, _) = stick(0.16, 0.0, 0.15);
        assert!(x > 0.0 && x < 0.02, "{x}"); // starts from 0, no jump
        assert_eq!(stick(-1.0, 0.0, 0.15), (-1.0, 0.0));
        let (x, y) = stick(1.0, 1.0, 0.15); // a square pad's corner
        assert!((x.hypot(y) - 1.0).abs() < 1e-6 && x == y, "{x} {y}");
        assert_eq!(stick(0.0, 0.0, 0.0), (0.0, 0.0));
        assert_eq!(stick(0.5, 0.0, 0.0), (0.5, 0.0));
    }
}
