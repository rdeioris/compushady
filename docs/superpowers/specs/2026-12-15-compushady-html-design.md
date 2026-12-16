# compushady::html: HTML/CSS drawn into compushady textures

Date: 2026-12-15. Status: stages 1 to 3 implemented (headless page; GPU painter for rectangles, borders, clips, text, paths, gradients, box shadows, images and opacity groups). Blend modes are blended normally; filters, `mask` and `background-clip: text` are not applied, stroked text is filled and synthetic bold is drawn regular. The page shader compiles to DXIL, but D3D12 has not been run.

## Goal

Draw HTML/CSS into a compushady texture as efficiently as possible, mainly for HUDs in
simulators (desktop and standalone headsets). The page is authored by the application, values
change every frame, and the result is composited over a frame the application already rendered.

Requirements from the user:

- a new crate in the workspace (it became a feature-gated module of compushady: see Decisions);
- all pixel work goes through compushady (no CPU rasterizer at run time, no upload of frames);
- it draws directly on textures that already exist.

Non-goals: JavaScript, arbitrary web pages, network loading, a browser. `<select>` is not
supported by the engine and is out of scope.

## Decisions and why

- **Engine: Blitz** (`blitz-dom`, `blitz-html`, `blitz-paint`, `blitz-traits`, pinned to
  `=0.3.0-beta.7`). In-process, pure Rust, Stylo CSS, Taffy layout, Parley text, DOM mutation
  API, event dispatch with default actions. CEF was rejected: out of process, a frame or two of
  latency, hundreds of MB, cannot render with our device.
- **Painter: purpose-built UI painter on compushady**, implementing `anyrender::PaintScene`.
  Rejected: sparse strips (keeps per-frame path flattening on the CPU, tied to `vello_common`)
  and Vello's compute pipeline (compute-heavy on mobile GPUs, tied to Vello internals).
- **Masks on the GPU**: glyphs and arbitrary paths are rasterized by compushady into a mask
  atlas, so shapes that change every frame (needles, horizons, arcs) cost no CPU raster and no
  texture upload.
- 2026-12-15: lives in the compushady crate as the feature-gated module `compushady::html`, like
  `compushady::utils` (was planned as a separate crate `compushady-html`).

## Measurements behind the design (throwaway spike, Blitz + `vello_cpu`)

HUD page: 5 translucent panels, 24 telemetry rows, gradient bars, about 150 nodes, 33 values
changing per frame, one thread.

| Machine | Resolution | Style + layout | Paint commands | CPU raster | Total |
|---|---|---|---|---|---|
| Threadripper 3960X | 1080p | 1.1 ms | 2.4 ms | 2.1 ms | 5.7 ms |
| Threadripper 3960X | 4K | 1.0 ms | 2.7 ms | 6.2 ms | 9.9 ms |
| Quest 2 | 1080p | 1.3 ms | 3.6 ms | 3.9 ms | 8.8 ms |
| Quest 2 | 4K | 1.3 ms | 4.7 ms | 14.3 ms | 20.3 ms |

- Style and layout are incremental: 0.08 ms when nothing changes, 0.33 ms for 3 values.
- Blitz repaints the whole scene on every paint and has no dirty-rectangle API.
- "Paint commands" includes `vello_cpu`'s per-path work; glyph caching cut it from 3.6 to 1.6 ms
  on the Quest. It is an upper bound for our painter's CPU cost.
- One HUD frame is 135 paint commands: 65 glyph runs (439 glyphs), 28 rectangle fills (3 with
  gradients), 8 rounded-rectangle fills, 6 rounded-rectangle strokes, 6 rounded clips,
  8 opacity groups. No arbitrary paths, shadows, images or filters.

## Module

`compushady::html` (`crates/compushady/src/html/`), declared next to `compushady::utils` and
built only with the `html` feature, never on wasm32. `html` is not a default feature: it turns on
the optional Blitz dependencies (the four Blitz crates, `anyrender`, `peniko`, `kurbo`, `skrifa`,
`parley` and their helpers) plus `naga`, `dxc` and `spirv-cross`, since the painter's WGSL needs
naga everywhere, DXC on D3D12 and SPIRV-Cross on Metal. Blitz needs Rust 1.96, so the feature
does too; compushady's `rust-version` stays the workspace's 1.88 and nothing from Blitz is built
without the feature. `html-reference` adds `vello_cpu` (through `anyrender_vello_cpu`) as the
reference renderer for the tests; it is not for run time. The tests are
`crates/compushady/tests/html_*.rs`, each built only with its feature.

Modules, each with one job:

| Module | Job |
|---|---|
| `page` | `Page`: the headless core (document, style, layout); no GPU, so it is testable anywhere |
| `view` | `HtmlView`: a `Page` plus the painter; derefs to `Page` for the DOM and event API |
| `dom` | node handles, queries, mutation (text, attributes, style, classes) |
| `events` | input in, `HtmlEvent` out (Blitz `EventDriver`, `EventHandler`, `NavigationProvider`) |
| `resources` | local loading of images, fonts and stylesheets (Blitz `NetProvider`) |
| `painter::scene` | `PaintScene` implementation: turns paint commands into instances, records and opacity groups |
| `painter::masks` | mask atlas: allocation, cache, segment generation for glyphs and paths |
| `painter::paints` | gradient and image records from Blitz brushes |
| `painter::shadows` | the record of a CSS box shadow |
| `painter::images` | CPU side of the image atlas: places, cache, pixels to upload |
| `painter::layers` | CPU side of a layer atlas: where the opacity groups of a repaint are drawn |
| `painter::gpu` | pipelines, buffers, shaders, textures, recording the passes into a command list |

## Public API

```rust
let mut view = HtmlView::new(&device, HtmlDesc { width, height, scale, ..Default::default() })?;
view.load_html(html);                       // replaces the document
view.add_font(bytes);                       // optional; system fonts are on by default
view.set_base_dir(path);                    // where relative image/css/font URLs resolve

let speed = view.query("#speed")?;          // Option<NodeHandle>, looked up once
view.set_text(speed, "312");
view.set_attribute(node, "class", "warn");
view.set_style(node, "width", "40%");
view.set_inner_html(node, "<b>x</b>");

let changed = view.update(now);             // style + layout if anything is dirty

view.draw(&mut command_list, &target, DrawDesc { x, y, clear: None, white_scale: 1.0 })?;
view.render_to(&target, DrawDesc::default())?; // own command list, submit, wait
view.invalidate();                          // a list from `draw` was dropped or not submitted

view.pointer_move(x, y); view.pointer_down(x, y, button); view.pointer_up(x, y, button);
view.wheel(x, y, dx, dy); view.key(key, code, pressed, modifiers); view.text_input("a");
for event in view.poll_events() { /* Click, Input, Navigate, Cursor */ }
view.resize(width, height, scale);
```

- **Target**: a 2D render-target texture owned by the caller. `draw` loads its contents and
  blends the page over them (premultiplied alpha, source over). `clear: Some(color)` clears
  first, for a standalone HUD texture.
- **Formats**: `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, their sRGB variants, and
  `R16G16B16A16_FLOAT`. `DrawDesc::white_scale` (default 1.0; not finite or negative is taken
  as 1.0) multiplies the linear colour on sRGB and float targets: the paper white of an HDR
  target, which changes at run time and may differ between the targets one view draws to, so
  it is per draw (a push constant), not per view. CSS colours are sRGB; the shader writes
  linear values to sRGB and float targets (blended in linear space, so translucency and
  anti-aliased edges differ from a browser) and encoded values to plain UNORM targets (blended
  in sRGB-encoded space, like a browser). One pipeline per target format, created on first use.
- **`update` and `draw` are separate** so the HUD can be updated at a lower rate than the scene.
  A `draw` after an `update` that returned true repaints; a `draw` with nothing changed since
  the last `update` re-records the same draws: no CPU paint, no buffer writes. A page changed
  since its last `update` (`load_html`, `resize`, a mutation, input: `Page` is dirty or Blitz
  asked for a redraw) is never painted, since its layout is out of date: the draw records what
  was last painted, as if `update` had returned false.
- **Submission**: lists recorded by `draw` are submitted in the order they were drawn. A repaint
  writes one of three staging buffers that its list copies from, so at most three repainting
  lists may be pending on the GPU; draws without a change do not count. `render_to` waits.
- **Failures**: when `draw` returns an error the caller discards that list (it may hold part of
  the frame); the next draw records the whole frame again. When a list from `draw` is dropped
  or its submission fails, the caller calls `invalidate()`: every mask and image is forgotten
  and the page is painted again at the next draw that may paint it (`render_to` does this
  itself); until then nothing is drawn.
- **Errors**: `compushady::html::Error`; compushady's errors (`compushady::Error`) arrive as `Error::Gpu`.

## Painter

### Instances

Blitz paints through `PaintScene`. The scene implementation appends one fixed-size instance per
primitive to a CPU vector, in paint order, and uploads the vector to a GPU buffer when the frame
changed. An instance is 32 floats (eight `vec4`): rectangle (in its own space; page pixels for
masks), corner radii, 2x3 transform to page pixels, stroke width, kind (fill, stroke, mask,
shadow, layer), premultiplied sRGB colour, clip rectangle, the mask's atlas position with its
fill rule, and three indices into the records: the paint (what colours the instance; the colour
then multiplies it), the innermost clip and what the kind needs (a shadow's parameters).
Records are runs of `vec4` that follow the instances in the same buffer. A gradient record
holds its geometry and its stops (scanned per pixel: CSS gradients have few), an image record
its place in the image atlas, a shadow record its box, radii, blur and colours, and a clip
record its shape and the index of the next clip of the chain. The instance buffer starts at 256
instances and the segment buffer at 4096 segments; each doubles to the next power of two that
holds a repaint, and the new buffers (and the pipelines that bind them) replace the old ones
only once all of them were made.

The vertex shader reads instances from the buffer by instance index and emits a quad (no vertex
buffers, so no dependence on `Capabilities::vertex_buffers`). Every draw starts at instance 0,
because `SV_InstanceID` differs between D3D12 and the other backends; push constants carry the
target size, the page origin and the output encoding.

### What the pixel shader evaluates

| Primitive | How |
|---|---|
| Plain rectangle | the area of each pixel inside it (exact, also for rectangles thinner than a pixel) |
| Rounded rectangle (per-corner radii), rectangle under a rotation or skew | signed distance, one-pixel anti-aliasing |
| Border (stroke of a rounded rectangle) | difference of outer and inner distance |
| Linear, radial and sweep gradient | parameter computed per pixel; the stops are in the gradient's record and scanned per pixel (no ramp texture); the repeat modes are applied to the parameter |
| Box shadow | closed-form blurred rounded rectangle, as vello computes it (drop shadows, spread and inset); an elliptical corner is drawn as a circle of the mean radius |
| Glyph, arbitrary path | coverage from the mask atlas |
| Image | the image atlas, sampled nearest or bilinear by the brush's quality (`ImageQuality::High` is drawn bilinear; Blitz does not produce it for CSS) |
| Opacity group | its part of a layer atlas, composited as one instance |

Shapes are recognised from the `impl Shape` Blitz passes (`as_rect`, `as_rounded_rect`); among
paths only plain axis-aligned rectangles are recognised (not rounded ones). Everything else is
an arbitrary path and goes to the mask atlas. A plain rectangle under an axis-aligned
transform (a scale, flips included, with or without a translation) is written in page pixels
with the identity transform, and the shader covers each pixel by the area inside it, so its
edges are exact whatever the scale; images stretched by their box are such rectangles. One
of no width or no height (a box of width 0, `scaleX(0)`) is not drawn.

Gradient stops that lie outside 0 to 1, or that go down, are drawn as CSS says: offsets are
made non-decreasing (a stop before the previous one is moved to it), offsets beyond 0..1 are
kept, and `pad` holds the end stops' colours. The reference (`vello_cpu`) paints the first stop
flat for such a gradient, so they differ from it. A negative first stop (`red -50%`) comes from
Blitz as two stops, red at 0 and red at -0.5; the second is moved up to 0, so the ramp starts
at 0, not at -50%.

A `radial-gradient` of radius 0 draws nothing, where CSS paints the last colour. The stops are
scanned per pixel, so a gradient with a very long stop list costs time in every pixel it
covers.

Image atlas. One `R8G8B8A8_UNORM` texture of premultiplied pixels with a shelf allocator, up to
the device's 2D texture limit, at most 8192. An image is uploaded once and found again by the
id of its pixels. An image wider or taller than the largest atlas is refused up front and not
drawn (logged). When a repaint needs more room, the atlas is emptied if it holds images not
used so far in this repaint, otherwise it grows (doubling, up to the maximum); at the maximum
with every image in use, what does not fit is not drawn (logged) and the atlas is not emptied,
so the images are not uploaded again at every repaint. A raster image inside an SVG is decoded again
at every paint, with new pixels (a new id) each time, so it is uploaded at every repaint.

### Mask atlas (GPU)

- An `R16_FLOAT` render target (`R32_FLOAT` where that does not blend), with a shelf allocator
  and a cache keyed by content: for glyphs (font id and index, glyph id, size, hash of the
  variation coordinates, the linear part of the transform and the glyph transform, sub-pixel
  bin, hinting; no embolden: synthetic bold is drawn regular and logged), for paths (hash of the
  flattened polygon geometry relative to the mask's integer origin, fill rule, mask size).
  Strokes that are not drawn by signed distance are expanded to fills before.
- CPU: extract the outline, flatten curves to line segments at the device scale (`kurbo`),
  expand strokes to fills, append the segments to a segment buffer.
- Flattening follows the CPU reference: masks (glyphs, path fills, and strokes that fall back to
  path expansion) are flattened at 0.25 px with the reference's rule that a shallow curve is one
  line, so they match it, which puts mask edges up to 0.25 px inside true curves. Rounded
  rectangles, borders and clips drawn by signed distance are exact circles and differ from the
  reference at arc edges.
- GPU: a second pipeline draws one quad per segment into the entry's rectangle with additive
  blending; each pixel accumulates the signed area the segment covers (the font-rs / Pathfinder
  accumulation method). The instance that uses the mask reads `abs` (non-zero) or the even-odd
  fold of the accumulated value.
- A cache hit costs nothing. A miss costs segment generation and its quads. A path that changes
  every frame gets a new slot every frame (its old ones stay) until the atlas overflows and is
  reset.
- The atlas only fills up: when a repaint does not fit, every mask is forgotten and the page is
  painted again into the empty atlas; if it still does not fit, the atlas doubles (up to the
  device's 2D texture limit, at most 8192, then an error (`Error::Gpu`)). Per-entry eviction and a separate area for paths that change every frame are
  later work.
- Masks are generated in a render pass before the page's pass, in the same command list.

### Clips and layers

- Rectangular clips are intersected on the CPU and carried per instance, as the instance's
  clip rectangle. Every other clip is a record: the clips of one instance form a chain (each
  record names the next), and the shader multiplies the coverage of all of them. A rounded
  rectangle is evaluated by signed distance; any other path (a `clip-path`, a rotated
  `overflow: hidden` box, the corner trapezoid of a dashed border) reads a mask from the mask
  atlas. No extra pass and no layer is needed for clips, however deeply they nest. A clip path
  wider or taller than 4096 pixels clips by its bounding box (logged once).
- An opacity group (`opacity` below 1) is drawn into a layer atlas: a texture of the view, one
  for the odd and one for the even nesting depths, that all the groups of those depths of one
  repaint share (depths 1 and 3 share one). The groups are drawn in one pass per depth (the
  deepest first), one draw call per group (each has its own origin in the push constants), and
  each group is composited as one instance of its parent's surface, with the group's alpha and
  its clip. An atlas is square, 1 x 1 until a group needs it, then 256 x 256, doubled until a
  repaint's groups fit, up to the device's texture limit (at most 8192); two full-page groups
  at 1920 x 1080 need 4096 x 4096 (64 MiB). A group that does not fit the largest atlas is not
  isolated: its parts are faded one by one, so where they overlap they show through each other
  (logged once). Atlases are `R8G8B8A8_UNORM`, never shrink, and are cleared at every repaint
  that draws a group in them.
- Opacity groups are blended in sRGB-encoded space on every target and made linear when they
  are composited onto an sRGB or float target, so that one group texture serves targets of
  different formats. On those targets the translucency inside a group blends as in a browser,
  and outside it linearly.
- Draws that overlap under an anti-aliased clip edge are each multiplied by the clip, where the
  reference clips them once as a group. This shows only on edge pixels (it is already so for a
  single rounded clip).
- Not drawn: CSS filters and backdrop filters (the content is drawn unfiltered), mask layers
  (`mask`, and the `DestIn` layer of `background-clip: text`: the content is drawn unmasked and
  the mask's own content is not drawn), blend and compositing modes (blended normally,
  `plus-lighter` included), paths and glyphs wider or taller than 4096 pixels (not drawn),
  stroked text (filled), synthetic bold (regular). Each kind is logged once per view.
- SVG (Blitz draws inline and image SVG through the painter): radial gradients with a focal
  point are drawn in their first colour (logged), gradients are interpolated premultiplied
  where SVG asks for unpremultiplied, a `clipPath` of several shapes does not clip (it comes as
  a mask layer), patterns are not drawn (logged).

### Passes per frame

1. Mask pass (only when there are cache misses), and the copies of new images into the image
   atlas.
2. One pass per nesting depth of opacity groups, the deepest first, into that depth's layer
   atlas, with one draw call per group.
3. The page pass on the caller's target (`Load::Load` unless `clear` is set): one draw call for
   all the page's instances, group composites included.

A page without opacity groups has passes 1 (when needed) and 3 only. The HUD, whose groups
are all at depth 1, has one layer pass.

## Events

- Input methods build Blitz `UiEvent`s (`PointerMove`, `PointerDown`, `PointerUp`, `Wheel`,
  `KeyDown`, `KeyUp`, text) in view pixels and run them through an `EventDriver` with the
  module's handler. Blitz does hit testing, hover, focus, `:hover`/`:active`, text editing,
  checkbox/radio/label behaviour and scrolling.
- The handler walks the ancestor chain of each DOM event and queues `HtmlEvent`s:
  `Click { node, id }` (nearest ancestor with an `id`), `Input { node, id, value }` (text
  fields, and `"true"`/`"false"` for checkboxes), `Cursor(icon)`.
- The `NavigationProvider` queues `Navigate { url, method }` for links and form submissions;
  the view never loads a URL by itself. Blitz `0.3.0-beta.7` has no separate submit or change
  event (its git main does), so a submission is seen as a `Navigate`, with a GET form's fields
  in the URL. POST bodies are not reported in the first version.
- Typed text goes in through `text_input` (`text` reads a node's text).
- `poll_events()` drains the queue. No callbacks, so the same model works over the C ABI.
- For a HUD on a quad in VR the caller converts the controller ray hit to view pixels.

## Resources

- A `NetProvider` that serves `data:` URLs, bytes registered by name, and files under the base
  directory. Anything else fails the request (logged), never the document.
- System fonts through Blitz's default, plus `add_font(bytes)`.

## C ABI and Python (after the Rust module works)

Blitz is large (the spike executable was 24 MB), so it does not go into `compushady_native`.
A separate cdylib and optional Python package share the caller's device through the native
adoption mechanism (`crates/compushady-adopt-test` exercises it). API: the same calls as above,
with node handles as integers and events as a polled array. The Python module is
`compushady.html` (a thin module in the main package that loads an optional native wheel).

## Testing

- **Fidelity**: render the same documents with the GPU painter and with `vello_cpu`, read back,
  compare within a per-pixel and a mean tolerance. One document per primitive (rectangles,
  radii, borders, gradients, shadows, text sizes, clips, opacity, images, arbitrary and animated
  paths) plus the HUD page.
- **Coverage**: the HUD page produces no arbitrary-path masks other than glyphs, and no layers
  beyond its opacity groups. Measured (headless `the_hud_paints`, the fixture with 24 telemetry
  rows at 1920 x 1080): 462 instances, 8 of them composites of opacity groups (the `opacity`
  of `.label` and `.unit`, all at depth 1, so one layer pass) and 413 glyph mask instances, no
  path mask; 91 glyph masks on Windows, 78 on Linux, 75 on macOS (the machines' fonts). The
  bars' gradients and their nested rounded clips (a gradient background under its own rounded
  clip, inside the bar's rounded `overflow: hidden`) are drawn. Nothing is reported as not
  drawn, except synthetic bold where the system font has no bold face.
- **Linear output** (`tests/html_view.rs`): a box of `rgba(255,128,0,0.5)` over a target
  cleared to linear `(0, 0, 0.25, 1)`. Expected from first principles (the CSS colour made
  linear, times the white scale, composited with alpha 0.5 in linear space) and by the shader's
  own steps (premultiplied sRGB, divided by alpha, made linear, times white scale and alpha,
  blended `One, OneMinusSrcAlpha`): the two agree. Measured identically on Linux (Vulkan,
  wgpu) and macOS (Metal, Vulkan, wgpu), every format renderable and blendable on all five:

  | format | white scale | expected | measured |
  |---|---|---|---|
  | `R8G8B8A8_UNORM_SRGB` | 1.0 | 188, 92, 99, 255 | 188, 92, 99, 255 |
  | `R8G8B8A8_UNORM_SRGB` | 2.0 | 255, 128, 99, 255 | 255, 128, 99, 255 |
  | `R16G16B16A16_FLOAT` | 1.0 | 0.5, 0.10793, 0.125, 1.0 | 0.5, 0.10791, 0.125, 1.0 |
  | `R16G16B16A16_FLOAT` | 2.0 | 1.0, 0.21586, 0.125, 1.0 | 1.0, 0.21582, 0.125, 1.0 |
  | `B8G8R8A8_UNORM` (bytes in memory) | ignored | 32, 64, 128, 255 | 32, 64, 128, 255 |

  The float differences are half-float rounding.
- **Repaints and growth** (`tests/html_fidelity.rs`): four frames drawn into the caller's own
  command lists, each submitted and waited for: 205 instances, then 355 after the third
  frame's mutation (the instance buffer grows from 256 while the staging ring is in use), the
  text changed every frame (the ring wraps). Every frame against the reference: max 1 or 2,
  mean 0.003 to 0.004, nothing more than 32 away, on all five backend/machine pairs. A draw of
  the mutated page before its `update` draws the previous frame exactly.
- **Fidelity of stage 3** (`tests/html_fidelity.rs`): one document per primitive, each against
  `vello_cpu` on Vulkan and wgpu (Linux) and Metal, Vulkan and wgpu (Mac); the backends of a
  machine agree. Max is the largest channel difference of any pixel, far the number of pixels
  more than 32 away. The rectangles document has bars thinner than a pixel and boxes of no
  width; the images document tiles a 41 x 41 image across its seams:

  | document | max | mean (Linux / Mac) | far |
  |---|---|---|---|
  | rectangles | 1 | 0.005 | 0 |
  | rounded rectangles | 39 | 0.269 | 20 |
  | borders | 49 | 0.091 | 64 |
  | clips | 52 | 0.056 | 40 |
  | nested and path clips | 47 | 0.059 / 0.057 | 16 |
  | paths | 11 | 0.025 / 0.024 | 0 |
  | text | 2 | 0.060 / 0.048 | 0 |
  | scale 2 | 54 | 0.072 / 0.071 | 20 |
  | gradients | 42 | 0.371 / 0.344 | 16 |
  | shadows | 49 | 0.339 / 0.340 | 72 |
  | images | 12 | 0.140 / 0.139 | 0 |
  | opacity | 2 | 0.255 / 0.249 | 0 |
  | HUD (1920 x 1080) | 54 | 0.257 / 0.036 | 372 / 332 |

  Every pixel that is far off lies on an arc (a corner, a bar end, a ring). The reference
  flattens arcs to chords with a tolerance of 0.25 px, so its edge pixels are up to about a
  quarter of a pixel of coverage inside the exact circle that the shader evaluates (35 to 55
  levels; 0.24 at the HUD's worst pixel); the worst HUD pixel is on the crosshair's ring: the
  exact coverage there is 0.57 (130 of 230, as drawn) and the reference has 0.33 (76). The
  images document's worst pixel is also a corner arc. Opacity: the reference rounds a group
  composite up by one level, so the difference is 1 or 2 over the groups, which lifts the
  mean. HUD: the mean on Linux (0.257, against 0.036 on the Mac) is the panels. Their
  premultiplied colour, `rgba(10,30,20,0.55)`, is exactly 5.5, 16.5, 11, 140.25; the Linux GPU
  resolves the .5 ties down (5, 16, 11, 140 at a bare panel pixel), the Mac and the reference
  up (6, 17, 11, 140), so the panels' pixels are one level lower on Linux. The test bounds the
  mean at 0.05 on macOS and 0.27 elsewhere. The text of the HUD has no pixel more than 32
  away.
- **Redraw cost** (HUD, 1920 x 1080, 24 rows, mean of 20 frames; `update` is CPU time,
  *draw and wait* is `render_to`, which includes recording, submission and the wait for the GPU,
  so it is not CPU time alone). *Changed* sets a new speed before each frame, which repaints
  (new masks for new digits are possible; instances, records and masks are uploaded):

  | machine, backend | no change: update | no change: draw and wait | changed: update | changed: draw and wait |
  |---|---|---|---|---|
  | Linux, Vulkan | 21 us | 0.20 ms | 145 us | 3.13 ms |
  | Linux, wgpu | 22 us | 0.51 ms | 78 us | 3.30 ms |
  | Mac, Metal | 8.5 us | 0.61 ms | 22 us | 2.29 ms |
  | Mac, Vulkan | 8 us | 0.63 ms | 23 us | 2.25 ms |
  | Mac, wgpu | 8 us | 0.65 ms | 30 us | 2.42 ms |

  Release build (`cargo test --release`, validation off). The debug build, with validation on,
  takes 0.1 to 1.1 ms of `update` and 30 to 36 ms of draw and wait when the page changed.
- **Mask accumulation**: known shapes (rectangle, triangle, circle, self-intersecting path)
  against analytic coverage.
- **DOM and events**: headless (no GPU): mutation dirties only what it should, click on a
  button yields `Click` with its id, link yields `Navigate`, checkbox yields `Change`.
- **Performance**: the HUD page as an example that prints style+layout, paint and GPU time per
  frame (timestamp queries), for 3 and 33 changing values. Stage 3 prints the times above
  (`update`, and `render_to` with its wait) for no change and for one changed value.
- GPU tests run on the Linux and macOS test machines and on Android; not on the Windows
  development machine's GPU. D3D12 has not been run: the page shader compiles to DXIL (checked
  with DXC), and nothing more is known of it there.

## Order of work

1. Crate skeleton: `HtmlView`, DOM mutation, events, resources, with `vello_cpu` + upload as a
   test-only reference painter. Headless tests.
2. Verify on every backend (Quest included) that an `R16_FLOAT` target blends additively; if
   one does not, the mask pass there falls back to `R32_FLOAT` or to two 8-bit channels.

   | backend | format | result |
   |---|---|---|
   | Vulkan (Linux RADV) | R16_FLOAT | ok |
   | Vulkan (Linux RADV) | R32_FLOAT | ok |
   | Wgpu (Linux) | R16_FLOAT | ok |
   | Wgpu (Linux) | R32_FLOAT | ok |
   | Metal (macOS) | R16_FLOAT | ok |
   | Metal (macOS) | R32_FLOAT | ok |
   | Vulkan (macOS, likely MoltenVK) | R16_FLOAT | ok |
   | Vulkan (macOS, likely MoltenVK) | R32_FLOAT | ok |
   | Wgpu (macOS) | R16_FLOAT | ok |
   | Wgpu (macOS) | R32_FLOAT | ok |
   | D3D12 | both | not verified |
   | Android/Quest | both | not verified |
3. GPU painter: solid and rounded rectangles, borders, rectangular and rounded clips, glyph
   masks. Fidelity tests for those.
4. Gradients, opacity layers, box shadows, images, arbitrary path masks. Done (stage 3).
5. Command-list `draw`, HUD example, measurements on desktop and Quest.
6. C ABI library and Python package.

## Risks

- **Blitz is beta** and its internal API moves: the exact version is pinned, and everything
  Blitz-specific stays behind `view`, `dom`, `events`, `resources` and `painter::scene`.
- **Anti-aliasing fidelity** of the shader shapes and of mask accumulation is ours to get right;
  the reference comparison is the guard.
- **CPU floor**: style, layout and the paint walk remain on the CPU (about 5 ms on a Quest 2
  for 33 changed values with `vello_cpu`'s overhead included). `update` at a lower rate than
  the scene is the mitigation. On the Linux and Mac machines, one changed value takes 22 to
  145 us of `update` in a release build (see Testing); the Quest is not measured yet (step 5).
- **wasm**: not verified that Blitz builds for `wasm32`; out of scope for the first version.
