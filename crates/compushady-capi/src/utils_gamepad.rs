//! compushady::utils::gamepad over the C ABI.

use super::*;
use cs::utils::gamepad::{GamepadEvent, GamepadId, GamepadState, Gamepads};
use std::collections::HashMap;
use std::time::Duration;

/// Use it from one thread.
pub struct CompushadyGamepads {
    gamepads: Gamepads,
    /// The names handed out since the last update.
    names: HashMap<u32, CString>,
}

#[repr(C)]
pub struct CompushadyGamepadInfo {
    pub id: u32,
    /// 1 if the pad can rumble.
    pub rumble: u32,
    /// USB ids, -1 when unknown.
    pub vendor_id: i32,
    pub product_id: i32,
    /// UTF-8, valid until the next update.
    pub name: *const c_char,
}

/// The gamepads of this machine: make one per program. The `compushady_utils_gamepad*`
/// functions are absent from libraries built without gamepad support.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepads_create(gamepads: *mut *mut CompushadyGamepads) -> i32 {
    guard(|| {
        if gamepads.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let g = Gamepads::new().check()?;
        unsafe { out(gamepads, CompushadyGamepads { gamepads: g, names: HashMap::new() }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepads_destroy(gamepads: *mut CompushadyGamepads) {
    unsafe { free(gamepads) }
}

/// Read what happened since the last update; once per frame. On Windows input arrives only
/// while a window of the process has focus.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepads_update(gamepads: *mut CompushadyGamepads) -> i32 {
    guard(|| {
        let g = unsafe { obj_mut(gamepads)? };
        g.names.clear();
        g.gamepads.update();
        Ok(())
    })
}

/// How many pads are connected.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepads_count(gamepads: *const CompushadyGamepads, count: *mut u32) -> i32 {
    guard(|| {
        let n = unsafe { obj(gamepads)? }.gamepads.iter().count();
        unsafe { put(count, n as u32) }
    })
}

/// The `index`-th connected pad.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepad_info(gamepads: *mut CompushadyGamepads, index: u32, info: *mut CompushadyGamepadInfo) -> i32 {
    guard(|| {
        let CompushadyGamepads { gamepads, names } = unsafe { obj_mut(gamepads)? };
        let pad = gamepads.iter().nth(index as usize).ok_or_else(|| value_error(format!("gamepad index {index} out of range")))?;
        let usb = |id: Option<u16>| id.map_or(-1, |v| v as i32);
        let name = names.entry(pad.id().0).or_insert_with(|| c_string(pad.name()));
        let i = CompushadyGamepadInfo { id: pad.id().0, rumble: pad.rumble_supported() as u32, vendor_id: usb(pad.vendor_id()), product_id: usb(pad.product_id()), name: name.as_ptr() };
        unsafe { put(info, i) }
    })
}

/// The state (40 bytes) of a pad by id, even if it has been disconnected.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepad_state(gamepads: *const CompushadyGamepads, id: u32, state: *mut GamepadState) -> i32 {
    guard(|| {
        let s = unsafe { obj(gamepads)? }.gamepads.get(GamepadId(id)).ok_or_else(|| value_error(format!("no gamepad {id}")))?.state();
        unsafe { put(state, s) }
    })
}

/// What happened in the last update (24-byte records), valid until the next one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepads_events(gamepads: *const CompushadyGamepads, events: *mut *const GamepadEvent, count: *mut usize) -> i32 {
    guard(|| {
        let e = unsafe { obj(gamepads)? }.gamepads.events();
        if events.is_null() || count.is_null() {
            return Err(value_error("NULL output pointer".into()));
        }
        unsafe {
            put(events, e.as_ptr())?;
            put(count, e.len())
        }
    })
}

/// Run the pad's motors (0 to 1) for `milliseconds`, in steps of 50. Replaces the rumble in
/// course; two zeros stop it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_gamepad_rumble(gamepads: *mut CompushadyGamepads, id: u32, strong: f32, weak: f32, milliseconds: u32) -> i32 {
    guard(|| unsafe { obj_mut(gamepads)? }.gamepads.rumble(GamepadId(id), strong, weak, Duration::from_millis(milliseconds as u64)).check())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With whatever is plugged in, nothing included.
    #[test]
    fn gamepads() {
        let mut g = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_gamepads_create(&mut g) }, COMPUSHADY_OK);
        for _ in 0..20 {
            assert_eq!(unsafe { compushady_utils_gamepads_update(g) }, COMPUSHADY_OK);
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut count = u32::MAX;
        assert_eq!(unsafe { compushady_utils_gamepads_count(g, &mut count) }, COMPUSHADY_OK);
        let mut info: CompushadyGamepadInfo = unsafe { std::mem::zeroed() };
        let mut state = GamepadState::default();
        for i in 0..count {
            assert_eq!(unsafe { compushady_utils_gamepad_info(g, i, &mut info) }, COMPUSHADY_OK);
            assert!(!info.name.is_null());
            assert_eq!(unsafe { compushady_utils_gamepad_state(g, info.id, &mut state) }, COMPUSHADY_OK);
            assert_eq!(state.connected, 1);
        }
        assert_eq!(unsafe { compushady_utils_gamepad_info(g, count, &mut info) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_state(g, 1000, &mut state) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_rumble(g, 1000, 1.0, 1.0, 50) }, COMPUSHADY_ERROR_VALUE);
        let (mut events, mut n) = (ptr::null(), usize::MAX);
        assert_eq!(unsafe { compushady_utils_gamepads_events(g, &mut events, &mut n) }, COMPUSHADY_OK);
        assert_ne!(n, usize::MAX);
        // NULL outputs
        assert_eq!(unsafe { compushady_utils_gamepads_count(g, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_info(g, 0, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepads_events(g, ptr::null_mut(), &mut n) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepads_events(g, &mut events, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_state(g, 0, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_gamepads_destroy(g) };
    }

    #[test]
    fn null_gamepads() {
        let g = ptr::null_mut();
        let mut state = GamepadState::default();
        assert_eq!(unsafe { compushady_utils_gamepads_create(ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepads_update(g) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_state(g, 0, &mut state) }, COMPUSHADY_ERROR_VALUE);
        let (mut count, mut info) = (0u32, unsafe { std::mem::zeroed::<CompushadyGamepadInfo>() });
        assert_eq!(unsafe { compushady_utils_gamepads_count(g, &mut count) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_info(g, 0, &mut info) }, COMPUSHADY_ERROR_VALUE);
        let (mut events, mut n) = (ptr::null(), 0usize);
        assert_eq!(unsafe { compushady_utils_gamepads_events(g, &mut events, &mut n) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_gamepad_rumble(g, 0, 1.0, 1.0, 50) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_gamepads_destroy(g) };
    }
}
