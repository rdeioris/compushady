# compushady::utils: windows, input, image files and MP4

## Goal

Programs built on compushady keep writing the same glue: open a window and its swapchain, read
the keyboard and mouse, dump a texture to disk, wrap encoded video into a playable file. Today
that glue is glfw/pyglet/PIL in Python and winit by hand in Rust examples.

`compushady::utils` ships it once, in Rust, and exposes it to Python through the C ABI:

1. **Windows and input**: any number of windows, each with its own swapchain and input state,
   driven by polling (desktop, Rust and Python) or by a per-frame callback (every platform
   winit supports, Android included).
2. **Image and binary files**: save buffers and textures as raw binary, PNG, JPEG or TIFF (TIFF
   with any number of channels), and load PNG/JPEG/TIFF back into memory or into textures.
3. **Video muxing**: wrap the H.264 access units `VideoEncoder::encode` returns into an MP4.

## Non-goals

- Browsers (wasm/JS). They have their own canvas, input and Blob APIs.
- Encoding video. `VideoEncoder` already does it, and RGBA → NV12 conversion stays with the
  caller.
- Image formats other than PNG, JPEG and TIFF (EXR, HDR, DDS/KTX), image processing (resize,
  mip generation), and audio.
- Dropped files, clipboard, gamepads, IME composition text (committed text is in), custom
  cursors, multiple monitors beyond fullscreen on the current one.
- Replacing the existing Python helpers: `create_swapchain_from_glfw`, `create_swapchain_kms`
  and the PIL `load_image(filename) -> (bytes, width, height)` stay unchanged.

## Placement and features

A module of the `compushady` crate, so it is `compushady::utils`. A separate crate could not
be re-exported under that path, because it would depend on `compushady`.

Cargo features, all off by default and unavailable on wasm32:

| feature | brings | dependencies |
|---|---|---|
| `utils-window` | `utils::window` | winit 0.30 |
| `utils-image` | `utils::image` | png, zune-jpeg (decode), jpeg-encoder, tiff (decode) |
| `utils-video` | `utils::video` | none |
| `utils` | all three | |

Image and video work on headless machines without pulling in winit. `compushady-capi` enables
`utils`, so the Python wheel always has it.

Files:

```
crates/compushady/src/utils/mod.rs
crates/compushady/src/utils/window/{mod.rs, app.rs, input.rs, event.rs, keys.rs}
crates/compushady/src/utils/image/{mod.rs, convert.rs, tiff_writer.rs}
crates/compushady/src/utils/video/{mod.rs, annexb.rs, mp4.rs}
crates/compushady-capi/src/utils.rs
python/compushady/utils.py          (new names added next to the existing helpers)
```

Errors use the existing `compushady::Error`. A new `Error::Io(String)` variant carries file
errors (path and OS message). Malformed input (bad sizes, unsupported channel/sample
combinations, bad bitstreams) is `Error::Value`, and an encoding the platform or format cannot
do is `Error::Unsupported`.

## 1. Windows and input: `utils::window`

### Model

winit allows one event loop per process, and on macOS it must run on the main thread. So one
`App` owns the loop and creates every window. Each `Window` owns its `Swapchain` and its
`Input` state. Every event carries the id of the window it came from.

Between two frames, winit's events are collected in Rust into:

- a packed `#[repr(C)]` array of `Event`, every window mixed, in arrival order;
- per window, an `Input` that folds them into state (keys down, pressed and released this
  frame, mouse position and delta, wheel, text, touches).

The caller crosses into the library once per frame: most code only reads `Input`, and code
that needs every event takes the whole array as one slice (Python: one buffer, viewable with
numpy without copying). No user code runs per event, in Rust or in Python.

Two ways to drive the loop share the same `App`, `Window`, `Input` and `Event`:

- **Polling** (`poll`/`wait`): the caller owns the loop. Built on winit's `pump_events`, so
  Windows, macOS and Linux (X11 and Wayland) only. This is what Python uses.
- **Callback** (`run`): the library owns the thread and calls the frame closure once per frame
  with `&mut App`. Works on every winit platform. This is the only mode on Android.

### API

```rust
pub struct App { /* !Send, !Sync */ }

impl App {
    /// Fails with Error::Unsupported if an App already exists in this process, and on macOS
    /// if not called on the main thread (winit would panic).
    pub fn new() -> Result<App>;
    /// Android: the AndroidApp from the android-activity entry point.
    #[cfg(target_os = "android")]
    pub fn new_android(app: android_activity::AndroidApp) -> Result<App>;

    /// Creates the window and its swapchain on `device` before returning (pumps the loop
    /// internally until winit hands out the window).
    pub fn create_window(&mut self, device: &Device, desc: &WindowDesc) -> Result<WindowId>;
    pub fn window(&self, id: WindowId) -> Option<&Window>;
    pub fn window_mut(&mut self, id: WindowId) -> Option<&mut Window>;
    /// Open windows, in creation order.
    pub fn windows(&self) -> impl Iterator<Item = &Window>;

    /// Desktop only. Clears the previous frame's events and per-frame input state, then pumps
    /// everything pending without blocking. Returns false once no window is open or exit()
    /// was called.
    pub fn poll(&mut self) -> Result<bool>;
    /// As poll, but sleeps until at least one event arrives or `timeout` passes (tools that
    /// redraw only on input).
    pub fn wait(&mut self, timeout: Option<Duration>) -> Result<bool>;
    /// Every event since the last poll/wait (or, in run, since the previous frame).
    pub fn events(&self) -> &[Event];
    pub fn exit(&mut self);

    /// Every platform. Calls `frame` once per frame, after the frame's events are collected,
    /// until no window is open or exit() is called. Returns when the loop ends (on platforms
    /// where winit never returns, it does not return).
    pub fn run(self, frame: impl FnMut(&mut App) -> Result<()> + 'static) -> Result<()>;
}

pub struct WindowDesc {
    pub title: String,               // "compushady"
    pub width: u32,                  // 1024, physical pixels
    pub height: u32,                 // 768
    pub resizable: bool,             // true
    pub visible: bool,               // true
    pub format: Format,              // B8G8R8A8_UNORM
    pub num_buffers: u32,            // 3
    /// Close the window when the user asks (title bar button, Alt+F4). When false, the
    /// CloseRequested event is still reported and the caller decides.
    pub close_on_request: bool,      // true
}
impl Default for WindowDesc { /* values above */ }

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct WindowId(pub u64);        // our own counter from 1, never reused; 0 = no window

pub enum CursorGrab { None, Confined, Locked }

impl Window {
    pub fn id(&self) -> WindowId;
    pub fn size(&self) -> (u32, u32);            // physical pixels, current
    pub fn scale_factor(&self) -> f64;
    pub fn is_open(&self) -> bool;
    /// Destroys the swapchain and the window at the next poll/frame; the id stays valid for
    /// lookups until then, and is_open() is false at once.
    pub fn close(&mut self);
    pub fn set_title(&self, title: &str);
    pub fn set_fullscreen(&self, on: bool);      // borderless, on the window's monitor
    pub fn set_cursor_visible(&self, on: bool);
    /// Locked falls back to Confined where the platform has no lock (and vice versa).
    pub fn set_cursor_grab(&self, grab: CursorGrab) -> Result<()>;
    pub fn input(&self) -> &Input;
    /// The core swapchain; it rebuilds itself on resize already.
    pub fn swapchain(&self) -> &Swapchain;
    /// Swapchain::present. Ok(()) and nothing presented while the window is minimised
    /// (zero size) or, on Android, suspended.
    pub fn present(&self, texture: &Texture, x: u32, y: u32) -> Result<()>;
}
impl HasWindowHandle for Window {}
impl HasDisplayHandle for Window {}
```

On Android the native window exists only between `Resumed` and `Suspended`. The window's
swapchain is dropped on `Suspended` and rebuilt on `Resumed`. Both events are reported with
`window` 0.

### Input

Per window. "Pressed" and "released" mean during the current frame (since the previous
poll/wait/frame). A key pressed and released within one frame reads as pressed and released,
and not down.

```rust
impl Input {
    pub fn key_down(&self, key: Key) -> bool;
    pub fn key_pressed(&self, key: Key) -> bool;     // went down this frame (no auto-repeat)
    pub fn key_released(&self, key: Key) -> bool;
    pub fn button_down(&self, b: MouseButton) -> bool;
    pub fn button_pressed(&self, b: MouseButton) -> bool;
    pub fn button_released(&self, b: MouseButton) -> bool;
    /// Physical pixels from the top-left corner; None while the cursor is outside.
    pub fn mouse_position(&self) -> Option<(f32, f32)>;
    /// Raw device motion summed over the frame, unaffected by grab, acceleration or window
    /// edges (mouselook). Only reported to the focused window.
    pub fn mouse_delta(&self) -> (f32, f32);
    /// Summed this frame; lines are converted to pixels (1 line = 20 px).
    pub fn wheel(&self) -> (f32, f32);
    /// Text typed this frame (committed IME text included), for text fields.
    pub fn text(&self) -> &str;
    /// Active touches, with phases updated this frame.
    pub fn touches(&self) -> &[Touch];
    pub fn focused(&self) -> bool;
}

pub struct Touch { pub id: u64, pub phase: TouchPhase, pub x: f32, pub y: f32 }
pub enum TouchPhase { Started = 0, Moved = 1, Ended = 2, Cancelled = 3 }
```

When a window loses focus, its keys and buttons read as released (winit sends no release
events then), so no key sticks.

### Keys

`Key` and `MouseButton` are compushady's own `#[repr(u32)]` enums, mapped from winit's
physical `KeyCode` and `MouseButton`. winit types never appear in the API: a new winit major
does not break users, and the values are the same in Rust, C and Python.

`Key` covers the US layout physical keys: letters A–Z, digits 0–9, F1–F24, the numpad,
arrows, the editing block (Insert, Delete, Home, End, PageUp, PageDown), Escape, Tab,
CapsLock, Enter, Space, Backspace, both Shift/Control/Alt/Super, punctuation, PrintScreen,
ScrollLock, Pause, Menu. `Key::Unknown` = 0 for anything else; the raw scancode is still in
the event. `MouseButton`: Left, Right, Middle, Back, Forward, Other(n) as 5 + n.

### Event

A fixed 32-byte `#[repr(C)]` struct, the same layout in Rust, C and Python:

```rust
#[repr(C)]
pub struct Event {
    pub kind: EventKind,   // u32
    pub flags: u32,
    pub window: WindowId,  // u64; 0 for app-level events
    pub code: u32,
    pub extra: u32,
    pub x: f32,
    pub y: f32,
}
```

| kind | flags | code | extra | x, y |
|---|---|---|---|---|
| `Resized` = 1 | | | | width, height |
| `CloseRequested` = 2 | | | | |
| `Focused` = 3 | 1 = gained | | | |
| `Key` = 4 | 1 = pressed, 2 = repeat | `Key` | scancode | |
| `Text` = 5 | | Unicode scalar | | |
| `MouseMove` = 6 | | | | position |
| `MouseButton` = 7 | 1 = pressed | `MouseButton` | | position |
| `Wheel` = 8 | | | | dx, dy (pixels) |
| `MouseDelta` = 9 | | | | dx, dy (raw) |
| `Touch` = 10 | | touch id (low 32 bits) | `TouchPhase` | position |
| `ScaleFactor` = 11 | | | | factor, 0 |
| `Suspended` = 12 | | | | |
| `Resumed` = 13 | | | | |

Rust gets accessor helpers (`event.key()`, `event.pressed()`, ...) over the raw fields.

## 2. Image and binary files: `utils::image`

### Types

```rust
pub enum Sample { U8, U16, U32, F16, F32 }

pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub sample: Sample,
    /// Bytes from one row to the next; None = tightly packed.
    pub row_pitch: Option<u32>,
}

pub enum TiffCompression { None, Deflate, Lzw }
pub enum Encoding {
    Png,
    Jpeg { quality: u8 },                        // 1..=100
    Tiff { compression: TiffCompression },
}
```

Wherever an `Option<Encoding>` is taken, `None` picks it from the extension: `.png` → Png,
`.jpg`/`.jpeg` → Jpeg { quality: 90 }, `.tif`/`.tiff` → Tiff { Deflate }. Any other extension
is `Error::Value`.

### Supported combinations

| encoding | channels | samples |
|---|---|---|
| PNG | 1 gray, 2 gray+alpha, 3 RGB, 4 RGBA | U8, U16 |
| JPEG | 1, 3 | U8 |
| TIFF | any N ≥ 1 | U8, U16, U32, F16, F32 |

Anything else is `Error::Value` naming the combination. A 4th channel is never dropped
silently for JPEG.

TIFF layout: interleaved (PlanarConfiguration 1), one strip per 64 KB of rows, SampleFormat 1
(uint) or 3 (IEEE float). Photometric is MinIsBlack for 1–2 channels and RGB for 3 or more.
Channels beyond the colour ones are ExtraSamples: 2 = unassociated alpha for the 2nd of 2 or
the 4th of 4, 0 = unspecified for every other channel. Multi-byte samples are written
little-endian ("II"). Compression is LZW, Deflate (Adobe, 8) or none, with no predictor. The
`tiff` crate's encoder fixes channel layouts at compile time, so `tiff_writer.rs` is our own
writer of about 300 lines (flate2 for Deflate, already in the dependency tree through png).
Decoding uses the `tiff` crate, which reads arbitrary sample counts.

PNG gets an sRGB chunk when it comes from an `_SRGB` texture. JPEG writes no ICC profile.

### Functions

```rust
pub fn save_image(path: impl AsRef<Path>, data: &[u8], desc: &ImageDesc,
                  enc: Option<Encoding>) -> Result<()>;
pub fn encode_image(out: impl Write + Seek, data: &[u8], desc: &ImageDesc,
                    enc: Encoding) -> Result<()>;

/// Mip 0 / slice 0 of a 2D texture: copied to a readback buffer, read back, row padding
/// stripped and the format converted to an ImageDesc (table below).
pub fn save_texture(path: impl AsRef<Path>, texture: &Texture, enc: Option<Encoding>) -> Result<()>;
/// An image stored in a buffer (a compute shader's output) at `offset`.
pub fn save_buffer_image(path: impl AsRef<Path>, buffer: &Buffer, offset: u64,
                         desc: &ImageDesc, enc: Option<Encoding>) -> Result<()>;
/// Raw bytes: a buffer whole, a texture's mip 0 / slice 0 tightly packed (no row padding),
/// any format (compressed, NV12, depth included).
pub fn save_binary(path: impl AsRef<Path>, resource: &Resource) -> Result<()>;

pub fn load_image(path: impl AsRef<Path>) -> Result<(ImageDesc, Vec<u8>)>;  // tightly packed
pub fn decode_image(data: &[u8]) -> Result<(ImageDesc, Vec<u8>)>;          // by magic bytes
/// Load into a new 2D texture (mip 0 only) on `device`. `format` None picks it from the
/// image (table below); a given format must match the image's channels/sample after the
/// conversions listed.
pub fn load_texture(device: &Device, path: impl AsRef<Path>, format: Option<Format>) -> Result<Texture>;
```

Readback/upload reuse the core paths: a readback buffer of `row_pitch × height`, `copy_to`,
`readback`; upload via `upload2d`. `save_texture` and `load_texture` therefore wait for the
GPU.

### Texture format ↔ image

| texture format | image (save) | loaded as (default format) |
|---|---|---|
| R8_UNORM / _UINT | 1 × U8 | 1 × U8 → R8_UNORM |
| R8G8_UNORM / _UINT | 2 × U8 | 2 × U8 → R8G8_UNORM |
| R8G8B8A8_UNORM / _SRGB / _UINT | 4 × U8 | 4 × U8 → R8G8B8A8_UNORM; 3 × U8 → same, alpha 255 |
| B8G8R8A8_UNORM / _SRGB | 4 × U8, swizzled to RGBA | (only if asked: swizzled back) |
| R16_*, R16G16_*, R16G16B16A16_* UNORM / UINT | N × U16 | N × U16 → *_UNORM; 3 × U16 → RGBA16, alpha max |
| R16* FLOAT | N × F16 | N × F16 → *_FLOAT (3 → RGBA) |
| R32*, R32G32B32*, R32G32B32A32* FLOAT | N × F32 | N × F32 → *_FLOAT |
| R32* UINT | N × U32 | N × U32 → *_UINT |

Everything else (signed formats, packed 10/11-bit, compressed, depth, NV12) is refused by
`save_texture`/`load_texture` with `Error::Value` pointing at `save_binary`. Images with more
than 4 channels load through `load_image` only. Channels-to-encoding limits still apply: an
R32_FLOAT texture saves to TIFF, and asking for PNG is `Error::Value`.

## 3. Video muxing: `utils::video`

```rust
pub struct Mp4Writer<W: Write + Seek> { .. }

impl Mp4Writer<BufWriter<File>> {
    pub fn create(path: impl AsRef<Path>, desc: &VideoEncoderDesc) -> Result<Self>;
}
impl<W: Write + Seek> Mp4Writer<W> {
    /// Uses desc.width, desc.height and desc.fps.
    pub fn new(out: W, desc: &VideoEncoderDesc) -> Result<Self>;
    /// One access unit, exactly as VideoEncoder::encode returns it (Annex B).
    pub fn write_frame(&mut self, access_unit: &[u8]) -> Result<()>;
    pub fn frames(&self) -> u64;
    /// Writes the index (moov). The file is playable only after this.
    pub fn finish(self) -> Result<W>;
}
impl<W: Write + Seek> Drop for Mp4Writer<W> { /* finish if not finished, errors ignored */ }
```

- `write_frame` splits the access unit on start codes. It keeps the first SPS and PPS for the
  `avc1`/`avcC` sample entry, drops SPS/PPS/AUD NAL units from the sample, and writes the rest
  length-prefixed (4 bytes) into `mdat`. A frame with an IDR slice (NAL type 5) becomes a sync
  sample (`stss`), so players can seek.
- The first frame must contain an SPS, a PPS and an IDR slice, else `Error::Value`. A later
  SPS/PPS that differs from the first is `Error::Value` (one sample entry per file). Frames
  are written as they come, without buffering.
- Timing: timescale = fps, each sample lasts 1, so frame n is at n / fps. No B-frames (the
  encoder makes I and P only), so no `ctts`.
- Layout: `ftyp` (isom, avc1), `mdat` with a 64-bit size patched at `finish`, then `moov`
  (`mvhd`, one `trak` with `tkhd`/`mdia`/`hdlr` vide/`minf`/`stbl`: `stsd`, `stts`, `stss`,
  `stsc`, `stsz`, `stco` or `co64` when an offset passes 4 GB). Sample sizes and offsets are
  kept in memory (12 bytes a frame).
- About 400 lines, no dependency.

A raw `.h264` file is the access units concatenated, so it needs no API.

## Python

The C ABI (`crates/compushady-capi/src/utils.rs`, `cs_utils_*` functions over opaque
pointers, the same conventions as the rest of the capi) is wrapped in `compushady/utils.py`.
It keeps Python 3.6 syntax and ctypes only, and numpy stays optional.

```python
from compushady.utils import (App, Key, MouseButton, EventKind, save_texture, save_buffer_image,
                              save_binary, save_image, load_image_data, load_texture, Mp4Writer)

app = App()
left = app.create_window(device, title="left", width=800, height=600)
right = app.create_window(device, title="right")

while app.poll():                      # or app.wait(timeout=None)
    if left.input.key_pressed(Key.ESCAPE):
        left.close()
    dx, dy = right.input.mouse_delta
    for event in app.events:           # namedtuples; built lazily, for convenience
        if event.kind == EventKind.RESIZED: ...
    raw = app.events_buffer            # memoryview of the packed array, valid until next poll
    # numpy.frombuffer(raw, dtype=compushady.utils.EVENT_DTYPE) when numpy is installed
    if left.is_open:
        left.present(texture_a)
    right.present(texture_b)

save_texture("shot.tiff", texture_a)
save_buffer_image("out.tiff", buffer, width=512, height=512, channels=5, sample="f32")
desc, data = load_image_data("in.png")  # (ImageDesc namedtuple, bytes)
texture = load_texture(device, "in.png")

with Mp4Writer("out.mp4", encoder.desc) as mp4:   # finish() on exit
    for frame in frames:
        mp4.write_frame(encoder.encode(frame))
```

- `App`, `Window` and `Input` mirror the Rust API, with properties for the no-argument getters
  (`window.size`, `input.mouse_position`, ...). `run()` is not exposed: Python is desktop only.
- `Window.present` and the save/load functions accept the Python `Texture2D`/`Buffer` objects.
  The capi resolves them to the same native resources the rest of the module uses.
- `load_image_data` is new because `load_image(filename)` already exists with a PIL-based
  `(bytes, width, height)` result, and changing it would break existing scripts.
- `sample` is passed as `"u8" "u16" "u32" "f16" "f32"`, `encoding` as `"png"`, `"jpeg"`,
  `"tiff"`, with `quality=` and `compression=` keywords.

## Testing

- **image**: round trips (save → load → byte-equal) for every supported encoding × channels ×
  sample. JPEG is checked against a tolerance instead. TIFF with 1, 2, 3, 4, 5 and 7 channels
  in every sample type, each compression. Files written are also opened with an external
  reader when one is installed (PIL in the Python tests). Refused combinations return
  `Error::Value`. `save_texture`/`load_texture` round trips on every texture format in the
  table, on each test backend, including a width whose row pitch has padding.
- **video**: unit tests of the Annex B splitter and IDR detection on captured bitstreams; an
  MP4 built from a fixed bitstream compared box by box with a golden file; on the Vulkan
  machine, encode 120 frames, mux, and check with `ffprobe -count_frames` (frame count,
  duration, keyframes at the GOP) when ffprobe is installed.
- **window**: input folding is unit-tested by feeding synthetic winit events into the
  collector, without a display: pressed+released in one frame, focus loss releasing keys,
  delta accumulation, text. A `examples/utils_windows.rs` example opens two windows (one
  using cursor lock and mouselook) and closes them with Escape, run by hand on Windows, macOS
  and Linux. The Android example gets a `run`-mode variant.
- **Python**: `test/test_utils.py` for images and MP4 (headless). Window tests are skipped
  when no display is available.
