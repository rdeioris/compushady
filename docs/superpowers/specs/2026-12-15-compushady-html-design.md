# compushady::html: HTML/CSS drawn into compushady textures

Date: 2026-12-15. Status: stages 1 and 2 implemented (headless page; GPU painter for rectangles, borders, clips, text and paths). Layers, gradients, shadows and images are not drawn yet.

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
| `painter::scene` | `PaintScene` implementation: turns paint commands into instances and layers |
| `painter::masks` | mask atlas: allocation, cache, segment generation for glyphs and paths |
| `painter::gradients` | gradient ramp texture |
| `painter::images` | image atlas and standalone image textures |
| `painter::gpu` | pipelines, buffers, shaders, recording draws into a command list |

## Public API

```rust
let mut view = HtmlView::new(&device, HtmlDesc { width, height, scale, ..Default::default() })?;
view.load_html(html)?;                      // replaces the document
view.add_font(bytes);                       // optional; system fonts are on by default
view.set_base_dir(path);                    // where relative image/css/font URLs resolve

let speed = view.query("#speed")?;          // Option<NodeHandle>, looked up once
view.set_text(speed, "312");
view.set_attribute(node, "class", "warn");
view.set_style(node, "width", "40%");
view.set_inner_html(node, "<b>x</b>");

let changed = view.update(now);             // style + layout if anything is dirty

view.draw(&mut command_list, &target, DrawDesc { x, y, clear: None })?;
view.render_to(&target)?;                   // own command list, submit, wait

view.pointer_move(x, y); view.pointer_down(x, y, button); view.pointer_up(x, y, button);
view.wheel(x, y, dx, dy); view.key(key, code, pressed, modifiers); view.text_input("a");
for event in view.poll_events() { /* Click, Input, Navigate, Cursor */ }
view.resize(width, height, scale);
```

- **Target**: a 2D render-target texture owned by the caller. `draw` loads its contents and
  blends the page over them (premultiplied alpha, source over). `clear: Some(color)` clears
  first, for a standalone HUD texture.
- **Formats**: `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, their sRGB variants, and
  `R16G16B16A16_FLOAT` with `HtmlDesc::white_scale` (linear multiplier, for HDR targets).
  CSS colours are sRGB; the shader writes linear values to sRGB and float targets and encoded
  values to plain UNORM targets. One pipeline per target format, created on first use.
- **`update` and `draw` are separate** so the HUD can be updated at a lower rate than the scene.
  `draw` with nothing changed since the last `update` re-records the same draws: no CPU paint,
  no buffer writes.
- **Errors**: `compushady::html::Error`; compushady's errors (`compushady::Error`) arrive as `Error::Gpu`.

## Painter

### Instances

Blitz paints through `PaintScene`. The scene implementation appends one fixed-size instance per
primitive to a CPU vector, in paint order, and uploads the vector to a GPU buffer when the frame
changed. An instance holds: bounding rectangle, corner radii, border widths, 2x3 transform,
colour, kind, paint reference (solid, gradient row, image rectangle), mask atlas rectangle, clip
rectangle and rounded clip.

The vertex shader reads instances from the buffer by instance index and emits a quad (no vertex
buffers, so no dependence on `Capabilities::vertex_buffers`). Every draw starts at instance 0,
because `SV_InstanceID` differs between D3D12 and the other backends; push constants carry the
target size, the page origin and the output encoding.

### What the pixel shader evaluates

| Primitive | How |
|---|---|
| Rectangle, rounded rectangle (per-corner radii) | signed distance, one-pixel anti-aliasing |
| Border (stroke of a rounded rectangle) | difference of outer and inner distance |
| Linear, radial and sweep gradient | parameter computed per pixel, colour from a ramp texture row |
| Box shadow | closed-form blurred rounded rectangle |
| Glyph, arbitrary path | coverage from the mask atlas |
| Image | image atlas or the image's own texture |

Shapes are recognised from the `impl Shape` Blitz passes (`as_rect`, `as_rounded_rect`, or a
path matching a rounded rectangle); everything else is an arbitrary path and goes to the mask
atlas.

### Mask atlas (GPU)

- An `R16_FLOAT` render target, with a shelf allocator and a cache keyed by content: for glyphs
  (font id, glyph id, size, subpixel bin, variation coordinates, embolden), for paths (hash of
  the elements, scale and rotation part of the transform, fill rule, stroke style).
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
  every frame is redrawn into its slot every frame.
- The atlas only fills up: when a repaint does not fit, every mask is forgotten and the page is
  painted again into the empty atlas; if it still does not fit, the atlas doubles (up to the
  device's 2D texture limit, at most 8192, then an error (`Error::Gpu`)). Per-entry eviction and a separate area for paths that change every frame are
  later work.
- Masks are generated in a render pass before the page's pass, in the same command list.

### Clips and layers

- Rectangular clips are intersected on the CPU and carried per instance; one rounded clip is
  carried per instance and evaluated in the shader.
- An opacity group, a second nested rounded clip, or a clip by an arbitrary path opens a layer:
  an intermediate texture from a pool owned by the view, drawn in its own pass and composited as
  one instance. This is the only case where drawing to the target is not direct.
- Stage 2 has no layers: a clip by a path that is not a rectangle is not drawn, its bounding box
  is used instead (logged once). This is visible on dashed borders whose box has borders on the
  adjacent sides (each dashed side is clipped to its corner trapezoid), and on nested rounded
  clips, where only the outer rounded clip applies.
- Not in the first version: CSS filters, backdrop filters, mask layers, blend modes other than
  normal. They are drawn without the effect and logged once per kind.

### Passes per frame

1. Mask pass (only when there are cache misses).
2. One pass per layer, innermost first.
3. The page pass on the caller's target (`Load::Load` unless `clear` is set): one draw call per
   run of instances between layer composites and standalone image textures.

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
  beyond its opacity groups.
- **Mask accumulation**: known shapes (rectangle, triangle, circle, self-intersecting path)
  against analytic coverage.
- **DOM and events**: headless (no GPU): mutation dirties only what it should, click on a
  button yields `Click` with its id, link yields `Navigate`, checkbox yields `Change`.
- **Performance**: the HUD page as an example that prints style+layout, paint and GPU time per
  frame (timestamp queries), for 3 and 33 changing values.
- GPU tests run on the Linux and macOS test machines and on Android; not on the Windows
  development machine's GPU.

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
4. Gradients, opacity layers, box shadows, images, arbitrary path masks.
5. Command-list `draw`, HUD example, measurements on desktop and Quest.
6. C ABI library and Python package.

## Risks

- **Blitz is beta** and its internal API moves: the exact version is pinned, and everything
  Blitz-specific stays behind `view`, `dom`, `events`, `resources` and `painter::scene`.
- **Anti-aliasing fidelity** of the shader shapes and of mask accumulation is ours to get right;
  the reference comparison is the guard.
- **CPU floor**: style, layout and the paint walk remain on the CPU (about 5 ms on a Quest 2
  for 33 changed values with `vello_cpu`'s overhead included). `update` at a lower rate than
  the scene is the mitigation; the real number is measured in step 5.
- **wasm**: not verified that Blitz builds for `wasm32`; out of scope for the first version.
