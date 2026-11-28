# Swapchains: rendering into the window, present modes and HDR output

Status: approved by the user 2026-11-28. This is step 7 of the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1 (command lists), step 2 (render passes) and step 3 (formats and views).

## 1. Problem

`Device::create_swapchain(display, window, SwapchainDesc { format, num_buffers, width, height })` makes a swapchain, and `Swapchain::present(texture, x, y)` copies or converts a texture into the next image and presents it, in one synchronous submission. Beyond that:

- **Present mode is fixed.** Vulkan uses `FIFO` (`backend/vulkan/swapchain.rs:174`) and D3D12 uses `FLIP_DISCARD`, so there is no way to turn vsync off and no frame-latency control.
- **Resizing is implicit.** Vulkan recreates the swapchain on `OUT_OF_DATE`, and a program can't resize explicitly.
- **No direct rendering.** A program can't render into the image, so every frame pays an extra full-screen copy.
- **No color spaces.** There are no sRGB swapchain formats on D3D12, and no HDR.
- **No surface errors.** A lost surface, an occluded window and a minimized window can't be told apart from other failures.
- **No tests.** No Rust test covers swapchains.

Sandtable (`render/mod.rs` `render_window`) does these things:

- sets the surface size explicitly on resize;
- switches between `AutoVsync` and `AutoNoVsync` from a setting;
- renders straight into the acquired image through an sRGB view;
- handles `Suboptimal` by drawing and then reconfiguring;
- handles `Timeout`, `Occluded` and `Outdated` by skipping the window's draw while the frame's other work still runs;
- handles `Lost` by making a new surface;
- caps the size at the device's largest texture.

The user also asked for HDR output.

## 2. Goal

- **Acquire, render, present.** `acquire()` returns an image or a reason to skip the frame. A command list renders into the image's texture. `Device::submit_present` submits the list and presents the image, with the synchronization done internally.
- **Present modes** `Fifo`, `Mailbox`, `Immediate`, `AutoVsync` and `AutoNoVsync`, with fallback, and a report of the mode actually used.
- **Explicit `configure`** for size and present mode, plus `max_frame_latency`.
- **sRGB swapchain formats** on every backend.
- **HDR output:**
  - extended linear sRGB (scRGB, `R16G16B16A16_FLOAT`) and HDR10 PQ (`R10G10B10A2_UNORM`);
  - display capability and luminance queries;
  - HDR metadata.
- **`Error::SurfaceLost`.**
- **Compatibility.** `present(texture, x, y)` keeps working and behaves as today.

## 3. API

### 3.1 Creating and configuring

```rust
pub struct SwapchainDesc {
    pub format: Format,             // existing; also accepts B8G8R8A8_UNORM_SRGB, R8G8B8A8_UNORM_SRGB,
                                    // R10G10B10A2_UNORM, R16G16B16A16_FLOAT
    pub num_buffers: u32,           // existing
    pub width: u32,                 // existing: used when the window system does not dictate the size
    pub height: u32,                // existing
    pub present_mode: PresentMode,  // new, default Fifo (today's behaviour)
    pub max_frame_latency: u32,     // new, default 2; 1..=3
    pub color_space: ColorSpace,    // new, default Srgb
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PresentMode { #[default] Fifo, Mailbox, Immediate, AutoVsync, AutoNoVsync }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpace { #[default] Srgb, ScRgbLinear, Hdr10Pq }

impl Device {
    /// Formats and color spaces the window's surface accepts, as (format, color space) pairs.
    pub unsafe fn surface_formats(&self, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>>;
}

impl Swapchain {
    pub fn width(&self) -> u32;                   // existing
    pub fn height(&self) -> u32;                  // existing
    pub fn format(&self) -> Format;
    pub fn color_space(&self) -> ColorSpace;
    pub fn present_mode(&self) -> PresentMode;    // the mode in use (after fallback); never an Auto* value
    /// Change size and present mode; takes effect at the next acquire. (0, 0) means minimized.
    pub fn configure(&self, width: u32, height: u32, present_mode: PresentMode) -> Result<()>;
}
```

**Present mode fallback:**

| Requested | Used |
|---|---|
| `Fifo`, `AutoVsync` | FIFO, which every surface has |
| `AutoNoVsync`, `Mailbox` | Mailbox, else Immediate, else FIFO |
| `Immediate` | Immediate, else Mailbox, else FIFO |

**Backend mapping:**

| | Fifo | Mailbox | Immediate |
|---|---|---|---|
| Vulkan | `FIFO` | `MAILBOX` | `IMMEDIATE` |
| D3D12 | `Present(1, 0)` | `Present(0, 0)` with three or more buffers, which acts as mailbox on the flip model | `Present(0, DXGI_PRESENT_ALLOW_TEARING)` when `DXGI_FEATURE_PRESENT_ALLOW_TEARING` is supported (the swapchain is then created with `ALLOW_TEARING`) |
| Metal | `displaySyncEnabled = YES` | `displaySyncEnabled = NO` with `maximumDrawableCount = 3` | `displaySyncEnabled = NO` |
| wgpu | `PresentMode::Fifo` | `Mailbox` | `Immediate` |

**Frame latency.** `acquire` blocks while `max_frame_latency` frames are in flight.

- D3D12: `IDXGISwapChain2::SetMaximumFrameLatency` and the frame-latency waitable object (`FRAME_LATENCY_WAITABLE_OBJECT`).
- Vulkan: one fence per frame slot.
- Metal: `maximumDrawableCount = max(2, latency + 1)`, which is 2 or 3.
- wgpu: `desired_maximum_frame_latency`.

**Validation:**

- A `format` the surface doesn't accept, or a format and color space pair that isn't in `surface_formats`, is an `Error::Unsupported`. One exception: an `_SRGB` format whose UNORM twin is accepted is always allowed (§3.4).
- `configure` with a size above the device's largest 2D texture is an `Error::Value`. Sandtable already clamps the size before calling.

### 3.2 Acquiring and presenting

```rust
pub enum Acquired {
    Image(SwapchainImage),
    Skipped(SkipReason),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason { Minimized, Occluded, Outdated, Timeout }

impl Swapchain {
    /// Wait for a free frame slot and the next image. Errors: SurfaceLost, DeviceLost (step 6).
    pub fn acquire(&self) -> Result<Acquired>;
    /// As acquire, giving up after `timeout` with Skipped(Timeout).
    pub fn acquire_timeout(&self, timeout: Duration) -> Result<Acquired>;
}

pub struct SwapchainImage { /* the swapchain, image index, sync objects */ }
impl SwapchainImage {
    /// The image as a 2D texture: a color target (step 2), a copy destination, or sampled. Not storage.
    pub fn texture(&self) -> &Texture;
    /// The image was acquired from a suboptimal swapchain; it is presented normally and the
    /// swapchain is recreated after this present.
    pub fn suboptimal(&self) -> bool;
}

impl Device {
    /// Submit `list` so that it waits for `image` to be available, then present `image` when the
    /// list's work completes. Returns the list's fence.
    pub fn submit_present(&self, list: CommandList, image: SwapchainImage) -> Result<Fence>;
}

impl Swapchain {
    /// Unchanged: copy `texture` at (x, y) into the next image and present it (acquire + copy list +
    /// submit_present + wait). A skipped acquire is a no-op returning Ok, as minimized windows were before.
    pub fn present(&self, texture: &Resource, x: u32, y: u32) -> Result<()>;
}

pub enum Error { /* ... */ #[error("surface lost: {0}")] SurfaceLost(String) }
```

**Rules:**

- An image must go to `submit_present` exactly once, with a list of the same device.
  - Dropping a `SwapchainImage` without presenting it presents an empty list, so the swapchain never stalls. A clear isn't promised; the contents are undefined.
  - `submit` of a list that uses the image's texture, without `submit_present`, is an `Error::Value`.
- **Skip reasons:**
  - `Minimized`: the configured or window size is 0×0.
  - `Occluded`: Metal `nextDrawable` returns nil with the window hidden, or D3D12 returns `DXGI_STATUS_OCCLUDED` from the last present.
  - `Outdated`: Vulkan `ERROR_OUT_OF_DATE_KHR`. compushady recreates the swapchain at the window's current size before the next acquire.
  - `Timeout`: only from `acquire_timeout`.
- **`Error::SurfaceLost`** covers Vulkan `ERROR_SURFACE_LOST_KHR`, D3D12 `DXGI_ERROR_INVALID_CALL` from a destroyed window, and a Metal layer without a view. The swapchain can't be used again; create a new one for the window. Its images and the device are unaffected.
- **Tracking.** The image's texture is a tracked resource. Its first use in the list waits on the acquire, and `submit_present` adds a final transition to the present state:
  - Vulkan: `PRESENT_SRC_KHR`;
  - D3D12: `D3D12_RESOURCE_STATE_PRESENT`;
  - Metal: nothing, since the drawable is presented by the command buffer.

### 3.3 Synchronization per backend

| | Acquire | Submit and present |
|---|---|---|
| Vulkan | Wait the frame slot's fence, then `vkAcquireNextImageKHR` signalling the slot's acquire semaphore | `vkQueueSubmit2` waits the acquire semaphore at `COLOR_ATTACHMENT_OUTPUT` and `TRANSFER`, signals the image's render-done semaphore, the slot fence and the timeline; then `vkQueuePresentKHR` waits render-done |
| D3D12 | Wait on the frame-latency waitable object; the image index is `GetCurrentBackBufferIndex` | `ExecuteCommandLists`, signal the fence, `Present` |
| Metal | `[layer nextDrawable]` (blocks per `maximumDrawableCount`) | `[commandBuffer presentDrawable:]` before `commit` |
| wgpu | `surface.get_current_texture()` | `queue.submit`, then `SurfaceTexture::present` |

Render-done semaphores are per image, not per frame slot. That avoids reusing a semaphore still waited by an earlier present, which `VK_EXT_swapchain_maintenance1` would otherwise be needed for.

### 3.4 sRGB

An `_SRGB` format renders with sRGB encoding on every backend:

- **Vulkan:** the swapchain uses the `_SRGB` format directly when the surface lists it. Otherwise it uses the UNORM twin with `VK_KHR_swapchain_mutable_format` and an sRGB view list. Without either, the result is an `Error::Unsupported`.
- **D3D12:** flip-model swapchains forbid sRGB formats, so the swapchain is UNORM and the image's render-target view is the `_SRGB` format. Copies into the image copy raw bytes, as for any `mutable_format` texture in step 3.
- **Metal:** `CAMetalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm_sRGB`.
- **wgpu:** surface format `Bgra8UnormSrgb`, or the UNORM format with an sRGB `view_formats` entry.

`SwapchainImage::texture().format()` reports the `_SRGB` format in every case.

## 4. HDR output

### 4.1 Color spaces

| `ColorSpace` | Format | Meaning |
|---|---|---|
| `Srgb` | any 8-bit or `_SRGB` format, `R10G10B10A2_UNORM` | today's SDR output |
| `ScRgbLinear` | `R16G16B16A16_FLOAT` | linear BT.709 primaries; 1.0 = 80 nits; values above 1.0 are brighter than SDR white |
| `Hdr10Pq` | `R10G10B10A2_UNORM` (Metal also `R16G16B16A16_FLOAT`) | BT.2020 primaries, SMPTE ST 2084 (PQ) encoding, which the shader applies |

**Backend mapping:**

| | Srgb | ScRgbLinear | Hdr10Pq |
|---|---|---|---|
| D3D12 | `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709` | `RGB_FULL_G10_NONE_P709` | `RGB_FULL_G2084_NONE_P2020` |
| Vulkan | `SRGB_NONLINEAR_KHR` | `EXTENDED_SRGB_LINEAR_EXT` | `HDR10_ST2084_EXT` |
| Metal | layer colorspace sRGB | `kCGColorSpaceExtendedLinearSRGB` + `wantsExtendedDynamicRangeContent = YES` | `kCGColorSpaceITUR_2100_PQ` + `wantsExtendedDynamicRangeContent = YES` |
| wgpu | yes | — | — |

- D3D12 sets the color space with `IDXGISwapChain3::SetColorSpace1`, after checking `CheckColorSpaceSupport` for present support.
- Vulkan needs `VK_EXT_swapchain_colorspace` on the instance, enabled when present. Then `vkGetPhysicalDeviceSurfaceFormatsKHR` lists the pairs.
- On Linux, HDR depends on the compositor and driver exposing those color spaces. `surface_formats` reports what is there, and nothing more is promised.
- wgpu has no HDR swapchains, so it lists `Srgb` only.

### 4.2 Display information and metadata

```rust
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DisplayInfo {
    pub hdr: bool,                            // the display is currently in an HDR mode
    pub max_luminance: Option<f32>,           // nits, peak
    pub max_full_frame_luminance: Option<f32>,// nits
    pub min_luminance: Option<f32>,           // nits
    pub sdr_white: Option<f32>,               // nits of SDR white (Windows "SDR content brightness")
    pub edr_headroom: Option<f32>,            // Metal: current maximumExtendedDynamicRangeColorComponentValue
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrMetadata {
    pub red: [f32; 2], pub green: [f32; 2], pub blue: [f32; 2], pub white: [f32; 2], // CIE xy
    pub max_mastering_luminance: f32, pub min_mastering_luminance: f32,             // nits
    pub max_content_light_level: f32, pub max_frame_average_light_level: f32,       // nits
}

impl Swapchain {
    /// The display the window is on now (it can change when the window moves).
    pub fn display_info(&self) -> DisplayInfo;
    /// Describe the content to the display; meaningful with ScRgbLinear/Hdr10Pq.
    pub fn set_hdr_metadata(&self, metadata: &HdrMetadata) -> Result<()>;
}
```

| | `display_info` | `set_hdr_metadata` |
|---|---|---|
| D3D12 | `IDXGISwapChain::GetContainingOutput` → `IDXGIOutput6::GetDesc1`: `ColorSpace` (HDR when G2084), `MaxLuminance`, `MaxFullFrameLuminance`, `MinLuminance`. `sdr_white` comes from `DisplayConfigGetDeviceInfo(DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL)`. | `IDXGISwapChain4::SetHDRMetaData(HDR10)` |
| Vulkan on Windows | the same DXGI query, matching the window's monitor through `MonitorFromWindow` | `vkSetHdrMetadataEXT` (`VK_EXT_hdr_metadata`, when present) |
| Vulkan on Linux and Mac | `hdr` is true when the swapchain uses an HDR color space; luminances are `None`. Linux has no portable query. | `vkSetHdrMetadataEXT` when present |
| Metal | `NSScreen` of the view's window: `maximumExtendedDynamicRangeColorComponentValue` (headroom), `maximumPotentialExtendedDynamicRangeColorComponentValue` (HDR when > 1). Luminances are `None`, because macOS reports headroom, not nits. | `CAEDRMetadata hdr10MetadataWithDisplayInfo:contentInfo:opticalOutputScale:` for `Hdr10Pq`; ignored for `ScRgbLinear` |
| wgpu | `DisplayInfo::default()` | `Error::Unsupported` |

**What compushady doesn't do:**

- Tone mapping: shaders map scene values into the chosen color space. Sandtable's tone mapper gets HDR variants as part of the Sandtable port, not here.
- HDR without a swapchain (offscreen HDR encode), which is step 8's concern.

## 5. Front ends

- **Python.**
  - `Swapchain(window, format, num_buffers=3, present_mode="fifo", max_frame_latency=2, color_space="srgb")`, keeping the existing positional arguments.
  - Methods: `acquire()` (returns an image or `None` with `.skip_reason` set), `configure`, `display_info()` and `set_hdr_metadata()`.
  - `Device.submit_present(list, image)`.
  - `compushady.SurfaceLost`.
- **C.**
  - `CompushadySwapchainDesc` gains `present_mode`, `max_frame_latency` and `color_space`.
  - New functions: `compushady_swapchain_acquire(sc, timeout_ns, &image, &skip_reason)`, `compushady_device_submit_present`, `compushady_swapchain_configure`, `..._display_info`, `..._set_hdr_metadata` and `compushady_device_surface_formats`.
  - New error code `COMPUSHADY_ERROR_SURFACE_LOST = 14`.
- **JS.** Mirrors Python.

## 6. Testing

Swapchain tests need a real window, so they live in `crates/compushady/tests/swapchain.rs` with `harness = false`. The binary has its own `main`, which runs on the main thread, as Mac windowing requires. It uses `winit` as a dev-dependency to open a 256×256 window. Each case prints `ok` or `skipped: <reason>`, and the binary fails on the first failure. It runs on Windows (D3D12, Vulkan), Linux (Vulkan, under the desktop session on 192.168.173.111) and Mac (Metal, MoltenVK).

1. **Render into the image.**
   - Acquire; begin a render pass that clears the image to (0.25, 0.5, 0.75, 1); `submit_present`.
   - Verify by copying the image's texture to a readback buffer in the same list before presenting. The readback holds the clear color: exact for UNORM, sRGB-encoded for `_SRGB`.
   - 120 frames run without errors or validation messages.
2. **Present modes.** For each mode, `present_mode()` returns a supported concrete mode that follows the fallback table, and 60 frames present.
   - `AutoNoVsync` frames take less time than `Fifo` ones on a 60 Hz display when Mailbox or Immediate exists. This is reported, not asserted, since it depends on the display.
3. **Frame latency.** With `max_frame_latency = 1`, a CPU timestamp per `acquire` shows that `acquire` blocked until the previous frame's fence signalled (the fence is signalled at the time `acquire` returns).
4. **Resize and minimize.**
   - `configure(128, 96, ..)` makes the next image 128×96.
   - `configure(0, 0, ..)` makes `acquire` return `Skipped(Minimized)`.
   - Resizing the window from winit while presenting causes no errors; a `Skipped(Outdated)` at most, then images of the new size.
5. **Image rules.**
   - Dropping an acquired image without presenting lets the next `acquire` succeed.
   - `submit` (not `submit_present`) of a list using the image is an error.
6. **Surface lost.** Destroying the window and then calling `acquire` gives `Error::SurfaceLost` on Vulkan and D3D12. On Metal the result is whatever the layer reports, and it is checked not to crash.
7. **Legacy present.** `present(texture, x, y)` of a gradient texture shows the gradient, checked by reading the image back through the internal copy path's debug hook. It also works after a resize.
8. **HDR.** Where `surface_formats` lists `ScRgbLinear` or `Hdr10Pq`:
   - the swapchain is created and presents 60 frames of a value above 1.0 (scRGB) or a PQ code for 1000 nits;
   - `set_hdr_metadata` succeeds;
   - `display_info().hdr` is true while the display is in HDR mode.

   Elsewhere, creating it gives `Error::Unsupported` and the case reports `skipped`. Manual check: on a Windows HDR monitor and a Mac with an XDR display, the 1000-nit square looks brighter than SDR white.
9. **Front ends.** Python runs test 1 through its own window (tkinter on Windows and Linux, a PyObjC window on Mac) when a display is available, and skips otherwise.

## 7. Compatibility

- `create_swapchain` and `present(texture, x, y)` behave as before: FIFO, the same formats, and conversion when the surface lacks the requested format.
- **`SwapchainDesc` gains three fields.** Its struct literals must add them, or use `..Default::default()`. `SwapchainDesc` gains a `Default` implementation (B8G8R8A8_UNORM, 3 buffers, size 0, FIFO, latency 2, sRGB).
- **Errors.** A lost surface during `present` used to be an `Error::Backend`. It is now `Error::SurfaceLost`.

## 8. Out of scope

- Storage (UAV) access to swapchain images.
- Multiple swapchains presented in one call.
- Present timing and frame-pacing statistics (`VK_GOOGLE_display_timing`, `presentedHandler`).
- Exclusive fullscreen.
- Variable refresh rate settings beyond what `Immediate` and `Mailbox` imply.
- Android and iOS surfaces beyond the existing `UiKit` handle.
- HDR tone mapping (Sandtable port).
