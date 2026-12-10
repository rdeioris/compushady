# HDR swapchains: the HDR part of the swapchain spec, on today's present

Status: approved by the user 2026-12-10.

## 1. Where this stands

HDR output is already designed: `2026-11-28-swapchain-design.md` §4 (approved 2026-11-28, step
7 of the Sandtable work). None of step 7 is implemented yet: no `acquire`, no present modes, no
colour spaces. Today:

- `SwapchainDesc` is `{ format, num_buffers, width, height }`; `present(texture, x, y)` copies
  or converts.
- D3D12 (`backend/d3d12/swapchain.rs`) accepts `R10G10B10A2_UNORM` and `R16G16B16A16_FLOAT`
  and, for `R10G10B10A2_UNORM` only, calls `SetColorSpace1(G2084_P2020)` unconditionally: HDR10
  whether or not the display is in HDR mode, with no check. `R16G16B16A16_FLOAT` gets no colour
  space, so Windows treats it as scRGB by default.
- Vulkan picks the first surface format whose `vk::Format` matches and uses whatever colour
  space that entry has. `VK_EXT_swapchain_colorspace` is already enabled on the instance when
  present, so an HDR pair may be picked by accident or missed.
- Metal accepts `R16G16B16A16_FLOAT` and `R10G10B10A2_UNORM` layers but never sets a layer
  colour space or `wantsExtendedDynamicRangeContent`: values above 1.0 are clipped.

This spec takes §4 of the swapchain spec and the pieces of §3.1 it needs, and puts them on the
existing `present(texture, x, y)` path. `acquire`/`submit_present`, present modes, `configure`
and `SurfaceLost` stay in step 7 and are not started here. Everything below matches the step-7
API, so step 7 later adds to it without renaming anything.

## 2. API (from the swapchain spec §3.1 and §4, unchanged)

```rust
pub struct SwapchainDesc {
    pub format: Format,
    pub num_buffers: u32,
    pub width: u32,
    pub height: u32,
    pub color_space: Option<ColorSpace>,   // new; see §3 for None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpace { #[default] Srgb, ScRgbLinear, Hdr10Pq }

impl Device {
    /// (format, colour space) pairs the window's surface accepts now.
    pub unsafe fn surface_formats(&self, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>>;
}

impl Swapchain {
    pub fn format(&self) -> Format;             // the swapchain images' format
    pub fn color_space(&self) -> ColorSpace;    // the colour space in use
    pub fn display_info(&self) -> DisplayInfo;
    pub fn set_hdr_metadata(&self, metadata: &HdrMetadata) -> Result<()>;
}
```

`DisplayInfo`, `HdrMetadata`, the format/colour-space table, the backend mapping and the
`display_info`/`set_hdr_metadata` table are exactly those of the swapchain spec §4.1 and §4.2.
wgpu lists `Srgb` only, returns `DisplayInfo::default()` and refuses metadata. The KMS
swapchain (`backend/vulkan/kms.rs`) is `Srgb` only too.

## 3. One difference from step 7: `color_space: Option<ColorSpace>`

Step 7 wrote `color_space: ColorSpace`, default `Srgb`. That would silently change D3D12
programs that pass `R10G10B10A2_UNORM` today and get HDR10 (the legacy backend did the same, so
Python scripts rely on it). So the field is an `Option`:

- `Some(cs)`: that colour space. A (format, colour space) pair the surface does not list is
  `Error::Unsupported`, naming the pair. No fallback: a program asking for HDR must learn that
  it did not get it.
- `None` (the default, and what the legacy Python signature passes): today's behaviour, made
  explicit. D3D12 with `R10G10B10A2_UNORM` → `Hdr10Pq` when `CheckColorSpaceSupport` allows it,
  else `Srgb` (today the unchecked call can fail swapchain creation on some drivers); D3D12
  with `R16G16B16A16_FLOAT` → `ScRgbLinear` (what Windows does by default). Every other case →
  `Srgb`, with the existing format fallback and conversion in `present`. On Vulkan, `None` now
  always picks the `SRGB_NONLINEAR` entry of the wanted format, never an HDR entry by accident.

`Swapchain::color_space()` reports what was chosen. If step 7 prefers a plain `ColorSpace`, it
can keep `None`'s meaning as a fourth variant; that is step 7's call.

## 4. Present with HDR swapchains

`present(texture, x, y)` copies when formats match and converts (blits or draws) when they do
not. With an HDR colour space:

- The texture must have the swapchain's format (`R16G16B16A16_FLOAT` for `ScRgbLinear`,
  `R10G10B10A2_UNORM` for `Hdr10Pq`; on Metal `Hdr10Pq` also takes `R16G16B16A16_FLOAT`). Any
  other format is an `Error::Value`: a converting present would reinterpret SDR values as PQ
  codes or the reverse, and compushady does no tone mapping (swapchain spec §4.2, "what
  compushady doesn't do").
- With `Srgb` nothing changes.

`compushady::utils` windows: `App::create_window` gains `color_space` next to `format`, passed
through; `Window::present` is unchanged.

## 5. Backends

As in the swapchain spec §4, plus what the current code needs:

- **D3D12.** `surface_formats`: the four buffer formats with `Srgb`; `ScRgbLinear` and
  `Hdr10Pq` are added when a temporary check says so. The check needs a swapchain
  (`CheckColorSpaceSupport` is a swapchain method), so `surface_formats` reads the containing
  output's `IDXGIOutput6::GetDesc1` instead: HDR pairs are listed when the output's colour
  space is `G2084_P2020` (the display is in HDR mode). `create_swapchain` then verifies with
  `CheckColorSpaceSupport` before `SetColorSpace1`. `display_info` re-queries the containing
  output on every call (the window can move); the factory is recreated when
  `IsCurrent()` is false.
- **Vulkan.** `recreate` matches on both `format` and `color_space`. `VK_EXT_hdr_metadata` is
  added to the device extensions when present. `display_info` on Windows uses the DXGI output
  query for the window's monitor; elsewhere `hdr` reflects the swapchain's colour space only.
- **Metal.** `layer.setColorspace` with `kCGColorSpaceSRGB`, `kCGColorSpaceExtendedLinearSRGB`
  or `kCGColorSpaceITUR_2100_PQ`, and `setWantsExtendedDynamicRangeContent(true)` for the two
  HDR spaces (macOS; on iOS the EDR property differs and HDR is reported unsupported for now).
  `surface_formats` lists the HDR pairs when the view's screen reports
  `maximumPotentialExtendedDynamicRangeColorComponentValue > 1`. Needs CoreGraphics colour
  space calls: `objc2-core-graphics` is a new dependency (approved with this spec,
  2026-12-10).

## 6. Front ends

- **C.** `CompushadySwapchainDesc` gains `color_space` (0 = unspecified, 1 = sRGB, 2 = scRGB
  linear, 3 = HDR10 PQ; 0 keeps old callers working). New: `compushady_device_surface_formats`,
  `compushady_swapchain_format`, `..._color_space`, `..._display_info`, `..._set_hdr_metadata`.
- **Python.** `Swapchain(window_handle, format, num_buffers=3, device=None, width=0, height=0,
  color_space=None)` with `color_space` one of `None`, `"srgb"`, `"scrgb"`, `"hdr10"`;
  properties `format`, `color_space`; `display_info()` (a small object with the six fields,
  `None` for unknown values); `set_hdr_metadata(...)` with keyword arguments defaulting to
  BT.2020 primaries and D65; `Device.surface_formats(window_handle)`. The same on
  `compushady.utils` windows.
- **JS.** `colorSpace` accepted, `"srgb"` only.

## 7. Testing

Swapchains need a window; there is no swapchain test binary yet (the swapchain spec §6 plans
`tests/swapchain.rs` with `harness = false`). This work creates that binary with the cases it
can cover, for step 7 to extend:

1. `surface_formats` lists at least one `Srgb` pair on every backend; every listed pair
   creates a swapchain whose `format()` and `color_space()` match, and presents 30 frames.
2. An unlisted pair is `Error::Unsupported`.
3. `color_space: None`: `B8G8R8A8_UNORM` reports `Srgb` everywhere; on D3D12
   `R10G10B10A2_UNORM` reports `Hdr10Pq` or `Srgb` according to the display, without failing.
4. Where an HDR pair is listed: present a texture holding 4.0 (scRGB) or the PQ code for
   1000 nits; `set_hdr_metadata` succeeds; `display_info().hdr` is true. Presenting a
   `B8G8R8A8_UNORM` texture to that swapchain is `Error::Value`. Elsewhere the case prints
   `skipped`.
5. `display_info()` never fails, and on wgpu equals the default.

Manual, recorded in the plan: on a Windows HDR monitor and on a Mac with an XDR display, the
1000-nit square is visibly brighter than SDR white, in both colour spaces. Linux HDR depends on
the compositor; whatever `surface_formats` reports there is recorded, nothing is promised.

Python: the construction and query paths through a `compushady.utils` window where a display
exists.

## 8. Compatibility

- `SwapchainDesc` gains a field: struct literals need it or `..Default::default()`.
- D3D12 `R10G10B10A2_UNORM` without a colour space keeps HDR10 when the display supports it;
  where the unchecked `SetColorSpace1` used to fail swapchain creation, it now succeeds as SDR.
- Vulkan without a colour space can no longer land on an HDR colour space by accident. A
  program that relied on that must now ask for it.
- Metal float swapchains are unchanged unless a colour space is requested.

## 9. Out of scope

Everything else in step 7 (acquire and direct rendering, present modes, `configure`, frame
latency, `SurfaceLost`), tone mapping, HDR video encode, iOS EDR, HDR on wgpu and KMS.

## 10. Added later (2026-12-10): KMS, Vulkan on Linux, wgpu

Three of the gaps above were closed after the first implementation; where this section and an
earlier one disagree, this one holds.

- **KMS.** `Hdr10Pq` with `R10G10B10A2_UNORM` is listed when the display's EDID declares the PQ
  transfer function (CTA-861 HDR static metadata block), the connector has `HDR_OUTPUT_METADATA`
  and `Colorspace` (with `BT2020_RGB`) and the primary plane takes XBGR2101010 or XRGB2101010.
  The first present sets both properties in one atomic commit, then the mode as before; drop
  restores them. `display_info` carries the EDID's luminances, `hdr` once the swapchain has
  switched the display; `set_hdr_metadata` rewrites the blob. `COMPUSHADY_KMS_HDR10=1` skips
  the EDID condition. scRGB is never scanned out.
- **Vulkan on Linux.** `hdr` is still the swapchain's colour space (no window system call says
  more without new dependencies: Wayland colour management needs protocol bindings the crate
  does not have). The luminances come from the EDID in `/sys/class/drm` when exactly one
  display is connected; with several, nothing says which one the window is on.
- **wgpu.** wgpu 30 has `SurfaceConfiguration::color_space` and `Surface::display_hdr_info`:
  scRGB (`Rgba16Float`) and HDR10 (`Rgb10a2Unorm`) are listed where wgpu lists them, whatever
  the display's mode, and `display_info` is what wgpu reports. It sets no HDR metadata
  (`set_hdr_metadata` stays `Unsupported`). `color_space: None` with `R16G16B16A16_FLOAT` on
  wgpu over D3D12 is `ScRgbLinear` (wgpu has no SDR half floats there), and now says so.
  Browsers stay SDR: a canvas' extended range is sRGB-encoded, which is neither colour space.
- **Tests.** Case 5's "on wgpu equals the default" no longer holds. `COMPUSHADY_TEST_KMS=1`
  runs the cases on the display itself.
