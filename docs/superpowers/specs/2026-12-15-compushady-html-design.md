# compushady::html: HTML/CSS drawn into compushady textures

Date: 2026-12-15. Status: stages 1 to 5 implemented (headless page; GPU painter for rectangles, borders, clips, text, paths, gradients, box shadows, images and opacity groups; HUD examples and their cost on desktop and on the Quest 2; C ABI and `compushady.html` in Python, part of every compushady wheel). Blend modes are blended normally; filters, `mask` and `background-clip: text` are not applied, stroked text is filled and synthetic bold is drawn regular. D3D12 has run on the software adapter (WARP) only, never on a GPU. The Quest 2 is measured, with the headset asleep (low GPU clocks).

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
view.wheel(x, y, dx, dy); view.text_input("a");
view.key(Key::Named(NamedKey::Tab), Code::Tab, true, Modifiers::empty());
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
- **Keys**: `Key`, `NamedKey`, `Code` and `Modifiers` are re-exported from `keyboard_types`.
  `key` is for Tab, Enter, Backspace, arrows and shortcuts; printable characters go through
  `text_input`.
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

How the pixel shader gets its instance depends on the GPU, chosen once when the painter is
made. On Adreno (vendor id 0x5143) the vertex shader passes the instance on as eight flat
`vec4` varyings; on every other GPU the pixel shader loads it from the buffer by instance index.
`COMPUSHADY_HTML_FLAT=1` or `0` forces one or the other, to test or measure either shader on
any device. Both come from one WGSL source that differs in three places. Why: the page pass
(the `gpu` column of `html_hud_bench`, median ms, 0 values; both shaders on the same machine
and day):

| GPU, backend | pacing | size | storage loads | flat varyings |
|---|---|---|---|---|
| Quest 2 (Adreno 650), Vulkan | 72 Hz | 1920 x 1080 | 4.24 / 4.26 | 2.52 / 2.53 |
| Quest 2 (Adreno 650), Vulkan | 72 Hz | 3840 x 2160 | 10.47 / 10.47 | 6.22 / 6.23 |
| Quest 2 (Adreno 650), Vulkan | unpaced | 1920 x 1080 | 2.59 / 2.80 | 2.56 / 2.55 |
| Quest 2 (Adreno 650), Vulkan | unpaced | 3840 x 2160 | 6.37 / 6.39 | 2.95 / 3.44 |
| M2 Pro, Metal | unpaced | 1920 x 1080 | 0.29 | 0.42 |
| M2 Pro, Metal | unpaced | 3840 x 2160 | 0.30 | 0.45 |
| M2 Pro, Metal | 72 Hz | 1920 x 1080 | 0.29 | 0.43 |
| M2 Pro, Metal | 72 Hz | 3840 x 2160 | 0.95 | 1.41 |
| RX 6650 XT, Vulkan and wgpu | both | 1920 x 1080 | 0.08-0.10 | 0.10-0.12 |
| RX 6650 XT, Vulkan and wgpu | both | 3840 x 2160 | 0.34 | 0.40 |

(Two runs each where two figures are given; one Vulkan run of the flat shader at 4K gave 0.15,
every other 0.40.) The Mac's 1920 x 1080 row at 0 values (0.29 with the storage loads) is slower
than the same size with 3 values (0.13 to 0.14) and as slow as 3840 x 2160: it does not measure
the page pass alone. Every pair on the Mac was slower with the flat varyings all the same.
On the Quest at 72 Hz the flat varyings make the page pass 40 % faster at both sizes with
nothing changed, and 36 % (1920 x 1080) and 23 % (3840 x 2160) with 3 and 33 values; unpaced
at 1920 x 1080 only 1.2 to 9 %. Metal is 45-50 % slower with them, Vulkan and wgpu on the
RX 6650 XT about 18-20 %, so neither shader is right for all. The two draw the same pixels:
the fidelity and view tests give the same numbers with both on the Quest, Linux, the Mac and
WARP. Nine inter-stage locations fit every backend (wgpu allows 16 by default, Vulkan at least
64 components, D3D12 32 `vec4`). Only the Adreno 650 was measured; the vendor id matches every
Adreno, and other mobile GPUs keep the storage loads.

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
- Glyphs without an outline (a space) and glyphs too large for a mask are remembered as having
  no mask, so a repaint does not extract their outline again; they are forgotten with the
  masks. Hinting instances (which run the font's own programs) are kept per font, size and
  variation coordinates, at most 64 (past that all are dropped), also when the atlas is
  emptied. On the HUD with one changed value, draw and wait (`render_to` in the `the_hud`
  test, release) went from 2.25 to 3.30 ms down to 0.69 to 1.22 ms on Linux (Vulkan, wgpu) and
  the Mac (Metal, Vulkan, wgpu). `update` with one changed value took 145 us before and 75 to
  80 us after on Linux Vulkan (not explained), 22 to 78 us before and 24 to 78 us after on the
  other backends. Without a change, `update` took 8 to 30 us and draw and wait 0.19 to 0.66 ms
  (0.20 to 0.65 before), except the Mac's second run, where draw and wait took about 0.8 ms
  (0.78 to 0.81) on all three backends.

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

## C ABI and Python

Blitz is large: `compushady_native` is 17.1 MB on Windows without it and 35.3 MB with it. It is in
the library anyway: the Cargo feature `html` of `crates/compushady-capi` is on by default, so the
compushady wheels (Windows, Linux x86-64 and aarch64, macOS) and the Android C library have HTML
pages; only the browser package (WebGPU, `crates/compushady-wasm`, which does not use
`compushady-capi`) has none, and the Rust crate keeps `html` opt-in, like `utils`. `compushady.html`
is a module of the package that raises `ImportError` when the loaded library has no
`compushady_html_*` (a library built with `--no-default-features`). Stage 5 first made it a separate
wheel, `compushady-html`, whose library `import compushady` loaded in place of its own; it was dropped
before any upload (December 2026): a second package to keep in step with the first, and a way for
pip to mix versions, to spare 18 MB.

- **Why not a second library next to the first** (the first design: a cdylib that adopts the
  caller's device). Two copies of compushady cannot record into one command list, so `draw` would be
  lost and every HUD would be a submission of its own; every target would have to be exported and
  adopted, and would then rest in the common state between submissions; wgpu devices cannot be
  adopted at all. The price of one library is Blitz (about 18 MB) in every wheel.
- **API**: the calls of `HtmlView`, `compushady_html_*` in `crates/compushady-capi/src/html.rs`. Text
  and event lists given out are owned by the caller.
- **Nodes**: Blitz's 64-bit id and the number of the document, as a struct in C and as one int in
  Python (`document << 64 | id`).
- **Threads**: Blitz's document is not `Send`, so a view is refused on any thread but its own. Freeing
  is allowed anywhere, since Python's garbage collector runs on any thread: the view is then dropped
  at its own thread's next create, update or free (never, if that thread has ended).
- **Keys** are the web's names (`"Enter"`, `"ArrowLeft"`); modifiers are Shift, Control, Alt and Meta.
- **fontconfig** (Linux) is loaded at run time, not linked, so the wheel needs neither it nor its
  headers. Without it there are no system fonts, only `add_font`.
- **Licences**: Stylo and its helpers are MPL-2.0; `LICENSES.txt` in the wheel lists them with where
  their source is.
- **Wheels built** (one per platform, December 2026): Windows x64 23.0 MB, Linux x86-64
  (`manylinux_2_28`) 25.3 MB, Linux aarch64 (`manylinux_2_28`, built on a Raspberry Pi 5) 25.0 MB,
  macOS universal2 44.1 MB. Smoke tested with a page on Vulkan and wgpu (AMD RX 6650 XT, Linux
  x86-64), Metal, wgpu and Vulkan (Apple M2 Pro, macOS), Vulkan and wgpu (V3D 7.1.7.0, Raspberry Pi
  5), and D3D12's software adapter (Windows, Python 3.6 and 3.14); `test_html` on the Pi (Debian 13
  without a desktop: no fontconfig and no fonts at all): 8 of 9 pass on Vulkan and on wgpu;
  `test_events` fails (Backspace leaves `aé` in a text field, which likely has no font to lay out
  its text there; not confirmed). Android: the C library builds with HTML pages, and the Rust GPU
  tests pass on the tablet's Mali GPU (`html_view` 11, `html_fidelity` 14).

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
  width; the images document tiles a 41 x 41 image across its seams. Stage 4 added the Quest 2
  (Vulkan, Adreno 650) and D3D12 on WARP (the software adapter), given as max / mean / far:

  | document | max | mean (Linux / Mac) | far | Quest 2 | D3D12 (WARP) |
  |---|---|---|---|---|---|
  | rectangles | 1 | 0.005 | 0 | 1 / 0.057 / 0 | 1 / 0.057 / 0 |
  | rounded rectangles | 39 | 0.269 | 20 | 38 / 0.270 / 20 | 38 / 0.360 / 20 |
  | borders | 49 | 0.091 | 64 | 48 / 0.091 / 64 | 48 / 0.091 / 64 |
  | clips | 52 | 0.056 | 40 | 52 / 0.056 / 40 | 52 / 0.056 / 40 |
  | nested and path clips | 47 | 0.059 / 0.057 | 16 | 47 / 0.059 / 16 | 47 / 0.059 / 16 |
  | paths | 11 | 0.025 / 0.024 | 0 | 11 / 0.026 / 0 | 11 / 0.026 / 0 |
  | text | 2 | 0.060 / 0.048 | 0 | 2 / 0.068 / 0 | 3 / 0.054 / 0 |
  | scale 2 | 54 | 0.072 / 0.071 | 20 | 53 / 0.073 / 12 | 53 / 0.072 / 12 |
  | gradients | 42 | 0.371 / 0.344 | 16 | 42 / 0.353 / 16 | 42 / 0.354 / 16 |
  | shadows | 49 | 0.339 / 0.340 | 72 | 49 / 0.329 / 72 | 49 / 0.329 / 72 |
  | images | 12 | 0.140 / 0.139 | 0 | 12 / 0.146 / 0 | 12 / 0.146 / 0 |
  | opacity | 2 | 0.255 / 0.249 | 0 | 2 / 0.183 / 0 | 2 / 0.179 / 0 |
  | HUD (1920 x 1080) | 54 | 0.257 / 0.036 | 372 / 332 | 54 / 0.037 / 332 | 54 / 0.228 / 372 |

  The repaint frames: Quest max 2, 2, 2, 1 and mean 0.005 to 0.004, WARP max 2, 1, 2, 2 and
  mean 0.004 to 0.003, far 0 on both.

  WARP and the Adreno 650 round the shader's premultiplied output to 8 bits before blending,
  where the other GPUs blend the float and round once. Proven by pixels on `rectangles`: the
  references are byte-identical, the Quest's image is WARP's byte for byte, and all 2910 pixels
  that differ from Vulkan on Linux take the value of that rule (60 % blue over the background:
  38.4 -> 38, + 6.4 = 44.4 -> 44, where the float blend gives 44.8 -> 45). Every one is one
  level off (max 1, far 0), but the mean is 0.057; the test allows 0.06 instead of 0.01 for
  devices that round first (WARP, and vendor id 0x5143). On `rounded rectangles` both round
  first, but the 70 % white's tie (0.7 x 255 = 178.49999) goes down on WARP, two levels from
  the reference on about 4900 pixels (mean 0.360, allowed 0.37 on WARP only), and up on the
  Quest, one level from it (0.270, under the usual 0.3). Max and far are bounded as everywhere.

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
- **What a HUD frame costs** (`cargo run --release -p compushady --features html --example
  html_hud_bench -- --backend <name> [--hz N]`): the HUD page (24 rows) over a target that
  keeps its contents, 0, 3 and 33 values changed per frame, 300 frames after 60 of warm-up.
  Milliseconds, median / p95. *update*: setting the values, style and layout. *draw*: making
  the command list and `HtmlView::draw` (paint and upload when the page changed, then the
  recording; with timestamps, writing and resolving them). *gpu*: between two timestamps
  around the draw. *wait*: from the submission to the end of the GPU's work, as the CPU sees
  it. Unpaced (the next frame starts when the GPU is done), first of two runs; the second is
  within 0.05 ms in almost every median (the largest: Linux Vulkan 3840 x 2160 / 0 values,
  `update` and `draw` 0.06 against 0.09, `wait` 0.73 against 0.78; Linux Vulkan 3840 x 2160 /
  3, `wait` 0.71 against 0.77; Linux wgpu 1920 x 1080 / 3, `draw` 0.49 against 0.40; Linux wgpu
  3840 x 2160 / 3, `draw` 0.48 against 0.55). `-`: no timestamps (MoltenVK has them turned off
  by compushady, wgpu on Metal lacks the feature).

  | machine | backend | size | values | update | draw | gpu | wait |
  |---|---|---|---|---|---|---|---|
  | Linux (RX 6650 XT) | Vulkan | 1920 x 1080 | 0 | 0.02 / 0.02 | 0.01 / 0.02 | 0.08 / 0.09 | 0.13 / 0.15 |
  | Linux (RX 6650 XT) | Vulkan | 1920 x 1080 | 3 | 0.12 / 0.12 | 0.26 / 0.27 | 0.13 / 0.13 | 0.46 / 0.47 |
  | Linux (RX 6650 XT) | Vulkan | 1920 x 1080 | 33 | 0.54 / 0.58 | 0.26 / 0.29 | 0.13 / 0.14 | 0.47 / 0.49 |
  | Linux (RX 6650 XT) | Vulkan | 3840 x 2160 | 0 | 0.06 / 0.12 | 0.06 / 0.12 | 0.34 / 0.34 | 0.73 / 0.78 |
  | Linux (RX 6650 XT) | Vulkan | 3840 x 2160 | 3 | 0.11 / 0.12 | 0.25 / 0.27 | 0.44 / 0.44 | 0.71 / 0.76 |
  | Linux (RX 6650 XT) | Vulkan | 3840 x 2160 | 33 | 0.59 / 0.60 | 0.28 / 0.29 | 0.44 / 0.45 | 0.78 / 0.79 |
  | Linux (RX 6650 XT) | wgpu | 1920 x 1080 | 0 | 0.02 / 0.03 | 0.01 / 0.01 | 0.10 / 0.10 | 0.21 / 0.21 |
  | Linux (RX 6650 XT) | wgpu | 1920 x 1080 | 3 | 0.10 / 0.14 | 0.49 / 0.61 | 0.13 / 0.13 | 0.25 / 0.28 |
  | Linux (RX 6650 XT) | wgpu | 1920 x 1080 | 33 | 0.47 / 0.55 | 0.55 / 0.60 | 0.13 / 0.13 | 0.26 / 0.28 |
  | Linux (RX 6650 XT) | wgpu | 3840 x 2160 | 0 | 0.05 / 0.06 | 0.03 / 0.03 | 0.34 / 0.34 | 0.73 / 0.78 |
  | Linux (RX 6650 XT) | wgpu | 3840 x 2160 | 3 | 0.12 / 0.23 | 0.48 / 0.88 | 0.36 / 0.37 | 0.63 / 0.71 |
  | Linux (RX 6650 XT) | wgpu | 3840 x 2160 | 33 | 0.55 / 0.56 | 0.63 / 0.65 | 0.37 / 0.37 | 0.66 / 0.69 |
  | Mac (M2 Pro) | Metal | 1920 x 1080 | 0 | 0.01 / 0.03 | 0.01 / 0.02 | 0.12 / 0.14 | 0.51 / 7.03 |
  | Mac (M2 Pro) | Metal | 1920 x 1080 | 3 | 0.03 / 0.03 | 0.15 / 0.16 | 0.20 / 0.22 | 0.52 / 0.55 |
  | Mac (M2 Pro) | Metal | 1920 x 1080 | 33 | 0.16 / 0.16 | 0.14 / 0.15 | 0.20 / 0.23 | 0.53 / 0.56 |
  | Mac (M2 Pro) | Metal | 3840 x 2160 | 0 | 0.01 / 0.01 | 0.01 / 0.01 | 0.38 / 0.41 | 0.77 / 0.81 |
  | Mac (M2 Pro) | Metal | 3840 x 2160 | 3 | 0.03 / 0.03 | 0.14 / 0.14 | 0.51 / 0.54 | 0.88 / 0.91 |
  | Mac (M2 Pro) | Metal | 3840 x 2160 | 33 | 0.15 / 0.16 | 0.14 / 0.15 | 0.51 / 0.54 | 0.84 / 0.87 |
  | Mac (M2 Pro) | Vulkan | 1920 x 1080 | 0 | 0.01 / 0.01 | 0.00 / 0.00 | - | 0.40 / 0.43 |
  | Mac (M2 Pro) | Vulkan | 1920 x 1080 | 3 | 0.03 / 0.04 | 0.12 / 0.19 | - | 0.44 / 0.49 |
  | Mac (M2 Pro) | Vulkan | 1920 x 1080 | 33 | 0.15 / 0.16 | 0.12 / 0.12 | - | 0.44 / 0.47 |
  | Mac (M2 Pro) | Vulkan | 3840 x 2160 | 0 | 0.01 / 0.01 | 0.00 / 0.00 | - | 0.65 / 0.68 |
  | Mac (M2 Pro) | Vulkan | 3840 x 2160 | 3 | 0.03 / 0.04 | 0.13 / 0.15 | - | 0.77 / 0.82 |
  | Mac (M2 Pro) | Vulkan | 3840 x 2160 | 33 | 0.15 / 0.16 | 0.12 / 0.12 | - | 0.75 / 0.79 |
  | Mac (M2 Pro) | wgpu | 1920 x 1080 | 0 | 0.01 / 0.01 | 0.00 / 0.00 | - | 0.42 / 0.45 |
  | Mac (M2 Pro) | wgpu | 1920 x 1080 | 3 | 0.03 / 0.03 | 0.27 / 0.29 | - | 0.48 / 0.51 |
  | Mac (M2 Pro) | wgpu | 1920 x 1080 | 33 | 0.15 / 0.16 | 0.28 / 0.29 | - | 0.48 / 0.51 |
  | Mac (M2 Pro) | wgpu | 3840 x 2160 | 0 | 0.01 / 0.01 | 0.00 / 0.00 | - | 0.68 / 0.72 |
  | Mac (M2 Pro) | wgpu | 3840 x 2160 | 3 | 0.03 / 0.03 | 0.27 / 0.29 | - | 0.78 / 0.81 |
  | Mac (M2 Pro) | wgpu | 3840 x 2160 | 33 | 0.15 / 0.16 | 0.27 / 0.29 | - | 0.79 / 0.83 |

  With nothing changed the GPU still composites the page (0.08 to 0.38 ms here), a cost of the
  target's size. `update` grows with the number of values; `draw` and the GPU do not (Linux wgpu
  `draw` a little). On Linux Vulkan at 1920 x 1080, `wait` rises 0.32 ms from 0 to 3 values
  while `gpu` rises 0.04 ms: about half of that is a delay of the first work after the queue
  was idle (measured), the rest is not explained. At 3840 x 2160 with 0 values `wait` is open
  too (0.73 against `gpu` 0.34). Metal's GPU times moved between sessions for a reason not
  found: unpaced at 0 values, 1920 x 1080 gave 0.12 ms in one session, and 0.29 and 0.09 ms in
  two runs of another, with another job on the machine during the first of these. The check
  that repeated exactly (two builds run in turn, the same figures in all four runs) was paced.

  Paced at 90 Hz (`--hz 90`, a frame started at that rate, as by an application that waits for
  the display), the CPU times on the desktops were about 3 to 8 times higher when the page
  changed: from 3.3 to 3.7 times (Linux wgpu `draw`, 33 values, 0.55 -> 2.06 and 0.63 -> 2.05
  ms) to 7.8 to 8.0 times (Mac Vulkan and wgpu `update`, 33 values, 0.15 -> 1.17 to 1.20 ms);
  Linux Vulkan, 33 values, `update` 0.54 -> 2.94 ms and `draw` 0.26 -> 1.34 ms; Mac Vulkan
  `draw` 0.12 -> 0.87, Mac wgpu 0.27 -> 1.27. In one session some Metal rows did not rise
  (1920 x 1080 with 33 values in both runs, 3840 x 2160 with 3 values in one: `update` and
  `draw` 0.03 to 0.17 ms, as unpaced). That is what such an application may see; the cause was
  not measured. The GPU times did not change on Linux; on Metal, paced, they were 0.13 to 0.39
  ms at 1920 x 1080 and 0.37 to 1.23 ms at 3840 x 2160, depending on the session.

  Quest 2 (Adreno 650, Vulkan; `--backend vulkan`, `--hz 72` for paced). The headset was
  asleep, nobody wearing it, so its GPU clocks were low (305 MHz when idle). A running VR
  application has other clocks and shares the GPU with its scene and the compositor: not
  measured. With the default shader (flat varyings, see Instances), `gpu` median:

  | size | pacing | 0 values | 3 values | 33 values |
  |---|---|---|---|---|
  | 1920 x 1080 | 72 Hz | 2.49 | 3.00 | 3.00 |
  | 1920 x 1080 | unpaced | 1.92 | 3.03 | 3.05 |
  | 3840 x 2160 | 72 Hz | 6.22 | 7.94 | 7.98 |
  | 3840 x 2160 | unpaced | 3.46 | 5.26 | 6.01 |

  The full table, measured before with the storage-buffer shader: its `gpu` and `wait` columns
  are that shader's; `update` and `draw` hold for both (the CPU columns did not change by more
  than 0.03 ms between the shaders). First of three unpaced and of two paced runs:

  | size | pacing | values | update | draw | gpu (storage) | wait (storage) |
  |---|---|---|---|---|---|---|
  | 1920 x 1080 | unpaced | 0 | 0.08 / 0.30 | 0.09 / 0.32 | 2.83 / 3.59 | 3.05 / 3.84 |
  | 1920 x 1080 | unpaced | 3 | 0.24 / 0.81 | 0.75 / 1.91 | 4.01 / 4.06 | 4.22 / 4.48 |
  | 1920 x 1080 | unpaced | 33 | 1.13 / 3.42 | 0.77 / 1.49 | 4.72 / 4.77 | 4.96 / 5.17 |
  | 3840 x 2160 | unpaced | 0 | 0.04 / 0.30 | 0.05 / 0.16 | 6.38 / 6.38 | 6.60 / 6.96 |
  | 3840 x 2160 | unpaced | 3 | 0.25 / 1.03 | 0.75 / 1.90 | 7.68 / 8.58 | 7.91 / 8.91 |
  | 3840 x 2160 | unpaced | 33 | 1.12 / 2.46 | 0.75 / 0.90 | 10.11 / 10.39 | 10.42 / 10.74 |
  | 1920 x 1080 | 72 Hz | 0 | 0.05 / 0.33 | 0.05 / 0.32 | 4.24 / 4.25 | 4.52 / 4.78 |
  | 1920 x 1080 | 72 Hz | 3 | 0.27 / 1.32 | 0.79 / 2.16 | 4.71 / 4.74 | 5.08 / 5.34 |
  | 1920 x 1080 | 72 Hz | 33 | 1.15 / 3.79 | 0.80 / 2.03 | 4.72 / 4.76 | 5.08 / 5.30 |
  | 3840 x 2160 | 72 Hz | 0 | 0.05 / 0.29 | 0.05 / 0.30 | 10.48 / 10.50 | 10.79 / 11.09 |
  | 3840 x 2160 | 72 Hz | 3 | 0.25 / 0.96 | 0.78 / 2.21 | 10.89 / 12.08 | 11.19 / 12.44 |
  | 3840 x 2160 | 72 Hz | 33 | 1.13 / 3.69 | 0.78 / 1.94 | 10.41 / 12.14 | 10.77 / 12.46 |

  On the Quest pacing does not change the CPU times; it makes the GPU slower, since the Adreno
  clocks down between frames. A 72 Hz frame is 13.9 ms: with the default shader the HUD takes
  2.49 to 3.00 ms of it at 1920 x 1080 and 6.22 to 7.98 ms at 3840 x 2160.
- **Mask accumulation**: known shapes (rectangle, triangle, circle, self-intersecting path)
  against analytic coverage.
- **DOM and events**: headless (no GPU): mutation dirties only what it should, click on a
  button yields `Click` with its id, link yields `Navigate`, checkbox yields `Change`.
- **The window example** (`html_hud`, features `html` and `utils-window`): the HUD over a
  moving horizon, values changed 30 times a second, input forwarded to the page. Run on the Mac
  (Metal, Vulkan, wgpu, 300 frames each, no validation message) at 31 to 37 frames per second
  on a 60 Hz display; an existing two-window example without html (`utils_windows`) made 24 to
  27 there, so html is not shown to be the cause. Its picture was checked by eye for Metal only.
  Built only on Linux. Resizing and input were read in the code, not exercised.
- GPU tests run on the Linux and macOS test machines and on the Quest 2 (Android, Vulkan); not
  on the Windows development machine's GPU. D3D12 ran on the software adapter (WARP) only:
  `html_view` and `html_fidelity` pass, and the debug layer reports 68 warnings that a render
  target was cleared without an optimised clear value (compushady passes none when it creates a
  texture), no error. It has not run on a D3D12 GPU.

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
   | D3D12 (software adapter, WARP) | the one chosen | masks correct (fidelity tests pass); which format was chosen was not recorded |
   | D3D12 (GPU) | both | not run |
   | Vulkan (Android, Quest 2) | the one chosen | masks correct (fidelity tests pass); which format was chosen was not recorded |
3. GPU painter: solid and rounded rectangles, borders, rectangular and rounded clips, glyph
   masks. Fidelity tests for those.
4. Gradients, opacity layers, box shadows, images, arbitrary path masks. Done (stage 3).
5. Command-list `draw`, HUD example, measurements on desktop and Quest. Done (stage 4).
6. C ABI and Python package. Done (stage 5).

## Risks

- **Blitz is beta** and its internal API moves: the exact version is pinned, and everything
  Blitz-specific stays behind `view`, `dom`, `events`, `resources` and `painter::scene`.
- **Anti-aliasing fidelity** of the shader shapes and of mask accumulation is ours to get right;
  the reference comparison is the guard.
- **CPU floor**: style, layout and the paint walk remain on the CPU (about 5 ms on a Quest 2
  for 33 changed values with `vello_cpu`'s overhead included). `update` at a lower rate than
  the scene is the mitigation. Measured with `html_hud_bench` (see Testing), 3 and 33 changed
  values: on the Linux and Mac machines `update` takes 0.02 to 0.62 ms and `draw` 0.12 to
  0.65 ms, unpaced; on the Quest 2 (asleep) `update` takes 0.23 to 1.15 ms and `draw` 0.74 to
  0.84 ms (p95 up to 3.79 and 2.59 ms).
- **wasm**: not verified that Blitz builds for `wasm32`; out of scope for the first version.
