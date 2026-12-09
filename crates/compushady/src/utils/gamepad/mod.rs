//! Gamepads: buttons, sticks, triggers and rumble of any pad, through gilrs.
//!
//! Call `Gamepads::update` once per frame, then read each pad's state or the frame's events.
//!
//! On Windows input arrives only while a window of the process has focus (pads are listed
//! anyway): a console-only program may see no input. Pads already plugged in are there at
//! once on Linux; on Windows and macOS they show up a moment after `Gamepads::new`, as
//! `GamepadEventKind::CONNECTED` events.

mod state;

pub use state::*;

use crate::{Error, Result};
use gilrs::ev::filter::{Filter, axis_dpad_to_button};
use gilrs::ff::{BaseEffect, BaseEffectType, Effect, EffectBuilder, Repeat, Replay, Ticks};
use gilrs::{Axis, Button, EventType, Gilrs, GilrsBuilder};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

/// The gilrs context of a dropped `Gamepads`, for the next one. gilrs never stops its rumble
/// thread: a second context would fight with the leftover thread over the motors.
static PARKED: Mutex<Option<Gilrs>> = Mutex::new(None);

/// The gamepads of this machine. Keep one for the program's life, use it from one thread and
/// call `update` every frame: changes queue up until then.
pub struct Gamepads {
    /// None only while being dropped.
    gilrs: Option<Gilrs>,
    pads: Pads,
    rumbles: HashMap<u32, Effect>,
    /// `new` reported the pads already there; the first `update` keeps those events.
    fresh: bool,
}

fn button(b: Button) -> Option<GamepadButton> {
    Some(match b {
        Button::South => GamepadButton::SOUTH,
        Button::East => GamepadButton::EAST,
        Button::West => GamepadButton::WEST,
        Button::North => GamepadButton::NORTH,
        Button::LeftTrigger => GamepadButton::LEFT_BUMPER,
        Button::RightTrigger => GamepadButton::RIGHT_BUMPER,
        Button::LeftTrigger2 => GamepadButton::LEFT_TRIGGER,
        Button::RightTrigger2 => GamepadButton::RIGHT_TRIGGER,
        Button::Select => GamepadButton::SELECT,
        Button::Start => GamepadButton::START,
        Button::Mode => GamepadButton::MODE,
        Button::LeftThumb => GamepadButton::LEFT_STICK,
        Button::RightThumb => GamepadButton::RIGHT_STICK,
        Button::DPadUp => GamepadButton::DPAD_UP,
        Button::DPadDown => GamepadButton::DPAD_DOWN,
        Button::DPadLeft => GamepadButton::DPAD_LEFT,
        Button::DPadRight => GamepadButton::DPAD_RIGHT,
        _ => return None,
    })
}

fn axis(a: Axis) -> Option<GamepadAxis> {
    Some(match a {
        Axis::LeftStickX => GamepadAxis::LEFT_X,
        Axis::LeftStickY => GamepadAxis::LEFT_Y,
        Axis::RightStickX => GamepadAxis::RIGHT_X,
        Axis::RightStickY => GamepadAxis::RIGHT_Y,
        _ => return None,
    })
}

/// gilrs treats the triggers as buttons with a value.
fn trigger(b: Button) -> Option<GamepadAxis> {
    match b {
        Button::LeftTrigger2 => Some(GamepadAxis::LEFT_TRIGGER),
        Button::RightTrigger2 => Some(GamepadAxis::RIGHT_TRIGGER),
        _ => None,
    }
}

fn pad_id(id: gilrs::GamepadId) -> GamepadId {
    GamepadId(usize::from(id) as u32)
}

fn info(pad: &gilrs::Gamepad) -> PadInfo {
    PadInfo { name: pad.name().to_string(), vendor_id: pad.vendor_id(), product_id: pad.product_id(), rumble: pad.is_ff_supported() }
}

/// The next event, with hat-switch d-pads turned into buttons. Without gilrs's other filters
/// (jitter, deadzone) its state has to be updated here, or the d-pad filter never releases.
fn next_event(gilrs: &mut Gilrs) -> Option<gilrs::Event> {
    let event = gilrs.next_event().filter_ev(&axis_dpad_to_button, gilrs)?;
    gilrs.update(&event);
    Some(event)
}

impl Gamepads {
    /// `Error::Unsupported` where gilrs has no backend (Android).
    pub fn new() -> Result<Gamepads> {
        let parked = PARKED.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut gilrs = match parked {
            Some(g) => g,
            None => GilrsBuilder::new().with_default_filters(false).set_update_state(false).build().map_err(|e| match e {
                gilrs::Error::NotImplemented(_) => Error::Unsupported("gamepads on this platform".into()),
                e => Error::Backend(format!("gamepads: {e}")),
            })?,
        };
        // What happened before is not news, but it does bring gilrs's own state up to date.
        while next_event(&mut gilrs).is_some() {}
        let mut pads = Pads::default();
        for (id, pad) in gilrs.gamepads() {
            let id = pad_id(id);
            pads.connect(id, info(&pad));
            for (code, _) in pad.state().buttons().filter(|(_, b)| b.is_pressed()) {
                if let Some(gilrs::ev::AxisOrBtn::Btn(b)) = pad.axis_or_btn_name(code) {
                    button(b).into_iter().for_each(|b| pads.button(id, b, true));
                }
            }
            for (code, data) in pad.state().axes() {
                if let Some(gilrs::ev::AxisOrBtn::Axis(a)) = pad.axis_or_btn_name(code) {
                    axis(a).into_iter().for_each(|a| pads.axis(id, a, data.value()));
                }
            }
        }
        Ok(Gamepads { gilrs: Some(gilrs), pads, rumbles: HashMap::new(), fresh: true })
    }

    /// Read what happened since the last update; once per frame.
    pub fn update(&mut self) {
        if !std::mem::take(&mut self.fresh) {
            self.pads.begin_frame();
        }
        let Some(gilrs) = self.gilrs.as_mut() else { return };
        while let Some(e) = next_event(gilrs) {
            let id = pad_id(e.id);
            match e.event {
                EventType::Connected => self.pads.connect(id, info(&gilrs.gamepad(e.id))),
                EventType::Disconnected => {
                    self.pads.disconnect(id);
                    self.rumbles.remove(&id.0);
                }
                EventType::ButtonPressed(b, _) => button(b).into_iter().for_each(|b| self.pads.button(id, b, true)),
                EventType::ButtonReleased(b, _) => button(b).into_iter().for_each(|b| self.pads.button(id, b, false)),
                EventType::ButtonChanged(b, v, _) => trigger(b).into_iter().for_each(|a| self.pads.axis(id, a, v)),
                EventType::AxisChanged(a, v, _) => axis(a).into_iter().for_each(|a| self.pads.axis(id, a, v)),
                _ => {}
            }
        }
    }

    /// The connected pads.
    pub fn iter(&self) -> impl Iterator<Item = &Gamepad> {
        self.pads.iter()
    }

    /// A pad, even if it has been disconnected; None for an id never seen.
    pub fn get(&self, id: GamepadId) -> Option<&Gamepad> {
        self.pads.get(id)
    }

    /// What happened in the last update.
    pub fn events(&self) -> &[GamepadEvent] {
        self.pads.events()
    }

    /// Run the pad's motors (0 to 1: `strong` is the low rumble, `weak` the buzz) for
    /// `duration`, in steps of 50 ms. Replaces the rumble in course; two zeros stop it. Call it
    /// when the strength changes or the rumble is about to run out, not every frame: each call
    /// makes a new effect in gilrs.
    pub fn rumble(&mut self, id: GamepadId, strong: f32, weak: f32, duration: Duration) -> Result<()> {
        let pad = self.pads.get(id).filter(|p| p.connected()).ok_or_else(|| Error::Value(format!("no connected gamepad {}", id.0)))?;
        if !pad.rumble_supported() {
            return Err(Error::Unsupported(format!("rumble on gamepad {} ({})", id.0, pad.name())));
        }
        self.rumbles.remove(&id.0);
        let magnitude = |v: f32| (v.clamp(0.0, 1.0) * u16::MAX as f32) as u16;
        let (strong, weak) = (magnitude(strong), magnitude(weak));
        if strong == 0 && weak == 0 {
            return Ok(());
        }
        let Some(gilrs) = self.gilrs.as_mut() else { return Ok(()) };
        let Some((native, _)) = gilrs.gamepads().find(|(g, _)| pad_id(*g) == id) else {
            return Err(Error::Value(format!("no connected gamepad {}", id.0)));
        };
        let play_for = Ticks::from_ms(duration.as_millis().clamp(1, 86_400_000) as u32);
        // Once: the long pause keeps the effect from starting over before `Repeat::For` ends it.
        let scheduling = Replay { play_for, with_delay: Ticks::from_ms(1000), ..Default::default() };
        let effect = EffectBuilder::new()
            .add_effect(BaseEffect { kind: BaseEffectType::Strong { magnitude: strong }, scheduling, ..Default::default() })
            .add_effect(BaseEffect { kind: BaseEffectType::Weak { magnitude: weak }, scheduling, ..Default::default() })
            .gamepads(&[native])
            .repeat(Repeat::For(play_for))
            .finish(gilrs)
            .and_then(|e| e.play().map(|_| e))
            .map_err(|e| Error::Backend(format!("rumble: {e}")))?;
        self.rumbles.insert(id.0, effect);
        Ok(())
    }
}

impl Drop for Gamepads {
    fn drop(&mut self) {
        self.rumbles.clear(); // stops them
        *PARKED.lock().unwrap_or_else(|e| e.into_inner()) = self.gilrs.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With whatever is plugged in, nothing included. One test: gilrs is one per process.
    #[test]
    fn create_update_drop() {
        for _ in 0..2 {
            let mut g = match Gamepads::new() {
                Ok(g) => g,
                Err(Error::Unsupported(_)) => return,
                Err(e) => panic!("{e}"),
            };
            for _ in 0..20 {
                g.update();
                std::thread::sleep(Duration::from_millis(10));
            }
            let ids: Vec<GamepadId> = g.iter().map(|p| p.id()).collect();
            for id in ids {
                let pad = g.get(id).unwrap();
                assert!(pad.connected());
                eprintln!("{:?} {} {:04x?}:{:04x?} rumble {}", id, pad.name(), pad.vendor_id(), pad.product_id(), pad.rumble_supported());
            }
            match g.rumble(GamepadId(1000), 1.0, 1.0, Duration::from_millis(50)) {
                Err(Error::Value(_)) => {}
                other => panic!("{other:?}"),
            }
        }
    }
}
