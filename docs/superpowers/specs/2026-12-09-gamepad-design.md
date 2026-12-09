# compushady::utils: gamepads and raw HID

## Goal

Read joypads from compushady programs on every desktop platform, in Rust, C and Python, with
two independent modules:

1. **`utils::gamepad`**: connected pads with standard button names, sticks, triggers and rumble,
   whatever the brand, on top of gilrs.
2. **`utils::hid`**: raw access to any HID device (list, open, read and write reports) on top of
   hidapi, for what gilrs does not reach (gyro, touchpad, lights, unusual joysticks).

This lifts "gamepads" from the non-goals of `2026-12-09-utils-design.md`.

## Non-goals

- Drivers for specific pads, and a parser of HID report descriptors: `utils::hid` moves bytes.
- Linking a gamepad to its HID device. A pad reports its USB vendor and product id; callers
  match on those. Two identical pads cannot be told apart that way.
- Android, wasm.
- Pad events in `app.events()`, or any dependency on `utils::window`.
- Remapping UI, batteries, pad LEDs.

## Features and dependencies

| cargo feature (crate `compushady`) | brings | dependency |
|---|---|---|
| `utils-gamepad` | `utils::gamepad` | gilrs 0.11, default features (Windows.Gaming.Input) |
| `utils-hid` | `utils::hid` | hidapi 2.6, no default features; `linux-native-basic-udev` on Linux, `windows-native` on Windows, `macos-shared-device` on macOS |

Neither is part of `utils`, so crates that enable `utils` are unaffected. gilrs needs libudev on
Linux (headers to build, `libudev.so.1` to run); hidapi as configured needs neither.

`compushady-capi` (and so the Python package):

| target | gamepad | hid |
|---|---|---|
| Windows, macOS | always | always |
| Linux | only with the new capi feature `gamepad` | always |
| Android | never | never |

The capi feature `gamepad` has no effect off Linux. The release script does not set it, so
**published Linux wheels have no gamepad support**: building it in would make `import compushady`
fail on machines without `libudev.so.1`. Linux users who want pads build the library themselves.

## Rust API: `utils::gamepad`

```rust
pub struct Gamepads;                    // used from the thread that created it
impl Gamepads {
    pub fn new() -> Result<Gamepads>;   // Error::Unsupported where gilrs has no backend
    pub fn update(&mut self);           // once per frame
    pub fn iter(&self) -> impl Iterator<Item = &Gamepad>;   // connected pads
    pub fn get(&self, id: GamepadId) -> Option<&Gamepad>;   // also disconnected ones
    pub fn events(&self) -> &[GamepadEvent];                // of the last update
    pub fn rumble(&mut self, id: GamepadId, strong: f32, weak: f32, duration: Duration) -> Result<()>;
}

pub struct Gamepad;
impl Gamepad {
    pub fn id(&self) -> GamepadId;
    pub fn name(&self) -> &str;
    pub fn vendor_id(&self) -> Option<u16>;
    pub fn product_id(&self) -> Option<u16>;
    pub fn connected(&self) -> bool;
    pub fn rumble_supported(&self) -> bool;
    pub fn button_down(&self, b: GamepadButton) -> bool;
    pub fn pressed(&self, b: GamepadButton) -> bool;
    pub fn released(&self, b: GamepadButton) -> bool;
    pub fn axis(&self, a: GamepadAxis) -> f32;
    pub fn stick(&self, s: Stick) -> (f32, f32);            // deadzone 0.15
    pub fn stick_with(&self, s: Stick, deadzone: f32) -> (f32, f32);
    pub fn state(&self) -> GamepadState;                    // plain data
}
```

- `GamepadId`, `GamepadButton`, `GamepadAxis`, `GamepadEventKind` and `Stick` (`LEFT` 0,
  `RIGHT` 1) are transparent `u32`s with associated constants, like `Key`.
- Buttons: `SOUTH` 0, `EAST` 1, `WEST` 2, `NORTH` 3, `LEFT_BUMPER` 4, `RIGHT_BUMPER` 5,
  `LEFT_TRIGGER` 6, `RIGHT_TRIGGER` 7, `SELECT` 8, `START` 9, `MODE` 10, `LEFT_STICK` 11,
  `RIGHT_STICK` 12, `DPAD_UP` 13, `DPAD_DOWN` 14, `DPAD_LEFT` 15, `DPAD_RIGHT` 16.
- Axes: `LEFT_X` 0, `LEFT_Y` 1, `RIGHT_X` 2, `RIGHT_Y` 3 (-1..1, up and right positive),
  `LEFT_TRIGGER` 4, `RIGHT_TRIGGER` 5 (0..1).
- Controls gilrs cannot name are ignored.
- `pressed` and `released` hold from one `update` to the next. A button that went down and up
  between two updates is both, and not down.
- On disconnect every held button is released and every axis returns to 0. A pad that comes back
  keeps its id on Windows and Linux; gilrs's macOS backend gives it a new one.
- `axis` is unfiltered: gilrs's own jitter and deadzone filters are off. Its
  d-pad-axis-to-button filter stays on. `stick` applies a round deadzone, rescaled so that
  movement starts from 0 at its edge, and never exceeds length 1.
- `rumble` takes strengths in 0..1 (clamped). A new call replaces the pad's current rumble; two
  zeros stop it. gilrs times effects in 50 ms steps, so the duration is rounded up to one.
  Pads or platforms without rumble (macOS): `Error::Unsupported`. Unknown or disconnected id:
  `Error::Value`.

```rust
#[repr(C)] pub struct GamepadState {   // 40 bytes
    pub connected: u32, pub down: u32, pub pressed: u32, pub released: u32,   // bit b = GamepadButton(b)
    pub axes: [f32; 6],
}
#[repr(C)] pub struct GamepadEvent {   // 24 bytes
    pub kind: GamepadEventKind,        // 1 connected, 2 disconnected, 3 button, 4 axis
    pub pad: GamepadId,
    pub code: u32,                     // the button or the axis
    pub flags: u32,                    // button: 1 = pressed
    pub value: f32,                    // axis
    pub _pad: u32,
}
```

Both sizes are checked by const asserts.

**Windows focus.** Windows.Gaming.Input reports input only while a window of the process has
focus, so a console-only program sees pads but may get no input. This is documented on
`Gamepads`. XInput would work in the background but sees only Xbox pads.

## Rust API: `utils::hid`

```rust
pub fn devices() -> Result<Vec<HidInfo>>;
pub struct HidInfo {
    pub path: String, pub vendor_id: u16, pub product_id: u16,
    pub usage_page: u16, pub usage: u16,
    pub name: String, pub serial: String,          // empty when unknown
}
pub struct HidDevice;
impl HidDevice {
    pub fn open(info: &HidInfo) -> Result<HidDevice>;
    pub fn open_path(path: &str) -> Result<HidDevice>;
    pub fn read(&self, buf: &mut [u8]) -> Result<usize>;          // one input report; 0 = none waiting
    pub fn write(&self, report: &[u8]) -> Result<usize>;          // output report
    pub fn get_feature(&self, buf: &mut [u8]) -> Result<usize>;   // buf[0] = report id on entry
    pub fn send_feature(&self, report: &[u8]) -> Result<()>;
}
```

- The first byte of written and feature reports is the report id (0 when the device has none).
  Reads start with the report id only when the device uses them.
- `read` never blocks.
- Failures (missing permission, unplugged device) are `Error::Io` naming the device path. An
  empty buffer or report is `Error::Value`.
- On Linux `/dev/hidraw*` usually needs a udev rule; the error says which node was refused.
- On Windows the system keeps keyboards and mice to itself: they open, but reading them fails.

## Files

```
crates/compushady/src/utils/gamepad/mod.rs     Gamepads: gilrs, rumble
crates/compushady/src/utils/gamepad/state.rs   buttons, axes, Gamepad, events; no gilrs
crates/compushady/src/utils/hid.rs
crates/compushady-capi/src/utils_gamepad.rs
crates/compushady-capi/src/utils_hid.rs
python/compushady/{_utils_native.py, utils.py}
examples/utils_joypad_fractal.py
```

`state.rs` knows nothing of gilrs: `mod.rs` translates gilrs events into its calls, and the unit
tests make those calls themselves.

## C API

Prefix `compushady_utils_`. Errors as everywhere else: codes, arguments checked before acting.

| function | |
|---|---|
| `gamepads_create(out)`, `gamepads_destroy(g)` | |
| `gamepads_update(g)` | |
| `gamepads_count(g, out)` | connected pads |
| `gamepad_info(g, index, out)` | the index-th connected pad: id, name, vendor and product id (-1 unknown), rumble support; the name is valid until the next update |
| `gamepad_state(g, id, out)` | `GamepadState` |
| `gamepads_events(g, out, count)` | valid until the next update |
| `gamepad_rumble(g, id, strong, weak, milliseconds)` | |
| `hid_enumerate(out)`, `hid_list_count(l, out)`, `hid_list_get(l, index, out)`, `hid_list_destroy(l)` | strings live as long as the list |
| `hid_open(path, out)`, `hid_close(d)` | |
| `hid_read(d, buf, size, out)`, `hid_write(d, data, size, out)` | |
| `hid_get_feature(d, buf, size, out)`, `hid_send_feature(d, data, size)` | |

Functions of a part that is not built in are absent from the library.

## Python

In `compushady.utils`, Python 3.6 syntax:

- `Gamepads()`: `update()`, iteration over connected `Gamepad`s, `get(id)`, `events`
  (`GamepadEvent` namedtuples).
- `Gamepad`: `id`, `name`, `vendor_id`, `product_id`, `connected`, `rumble_supported`,
  `button_down`, `pressed`, `released`, `axis`, `stick("left" | "right", deadzone=0.15)`,
  `rumble(strong, weak, seconds)`.
- `GamepadButton`, `GamepadAxis`, `GamepadEventKind`: constants.
- `hid_devices()` → `HidInfo` namedtuples; `HidDevice(info_or_path)`: `read(size=64)` → `bytes`
  (empty when none is waiting), `write`, `get_feature(report_id, size)`, `send_feature`,
  `close()`, `with`.

The module imports on libraries built without either part; using the missing part raises
`NotImplementedError`.

## Example

`examples/utils_joypad_fractal.py` (today reading XInput through ctypes) moves to `Gamepads` and
runs on Windows, Linux and macOS. The keyboard controls stay, and are all there is when the
library has no gamepad support or no pad is plugged in. Rumble is skipped where unsupported.

## Testing

- Unit tests of `state.rs`: edges across updates, down and up within one update, disconnect
  releasing everything, reconnect keeping the id, deadzone (inside, at the edge, diagonal).
- Struct size asserts; C tests of bad arguments, and of create/update/destroy and enumerate with
  whatever is plugged in, nothing included.
- Python tests: the same, plus the module importing without either part.
- Builds: Windows, Linux (with and without `gamepad`), macOS, Android; and on the Vulkan box,
  which has no libudev, the capi with its default features.
- By hand, on Windows: sticks, buttons, triggers, rumble, unplug and replug. Linux and macOS
  input needs a pad on those machines.
