# compushady-html stage 2: GPU painter and HtmlView — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Draw a `Page` into a compushady texture on the GPU: rectangles, rounded rectangles, borders, rectangular and rounded clips, text and arbitrary filled or stroked paths, through a new `HtmlView` with `draw` (into the caller's command list) and `render_to`.

**Architecture:** A `SceneBuilder` implements `anyrender::PaintScene` and turns Blitz's paint commands into fixed-size instances (pure CPU, testable headless). Glyphs and paths become line segments accumulated by the GPU into an `R16_FLOAT` mask atlas (signed-area accumulation, additive blending). One instanced WGSL pipeline per target format draws all instances in one pass over the caller's target, loading its contents.

**Tech Stack:** Rust 1.96, compushady (workspace, WGSL through naga), Blitz `=0.3.0-beta.7`, anyrender 0.16, peniko 0.6, kurbo 0.13, skrifa 0.50, bytemuck.

**Spec:** `docs/superpowers/specs/2026-12-15-compushady-html-design.md` (this plan covers "Order of work" steps 2 and 3, plus the `draw` call of step 5).

## Global Constraints

- Blitz crates stay pinned exactly at `=0.3.0-beta.7`; do not use APIs from Blitz's git main.
- The crate keeps `rust-version = "1.96"` and stays out of the workspace `default-members`.
- **No GPU work on the Windows development machine.** Every test that creates a `compushady::Device` returns immediately unless the environment variable `COMPUSHADY_HTML_GPU=1` is set. Never set it on the Windows machine. GPU tests run on Linux (`ssh roberto@192.168.173.111`, Vulkan/RADV, work dir `/var/tmp/roberto-compushady-html`, GPU runs under `flock ~/refcheck/.measure.lock`) and macOS (`ssh roberta@192.168.173.5`, Metal, work dir `~/compushady-work/html`, no `timeout` command: use `perl -e "alarm shift; exec @ARGV" <secs> cmd`).
- On Windows build with `CARGO_TARGET_DIR=F:/cs-html-target`.
- Never run `cargo fmt` on `crates/compushady` (hand-formatted). `cargo fmt -p compushady-html` is allowed and expected before each commit.
- Coordinates in the public API are view pixels (physical). Blitz's paint commands already arrive in physical pixels.
- Colours: CSS colours are sRGB. Instances carry premultiplied, sRGB-encoded colour. On `R8G8B8A8_UNORM` and `B8G8R8A8_UNORM` targets the shader writes them as they are (blending in encoded space, like the CPU reference). On `*_SRGB` and `R16G16B16A16_FLOAT` targets it writes linear values.
- Every draw uses `first_vertex = 0` and `first_instance = 0` (instance IDs differ between D3D12 and the other backends otherwise).
- Push constants are required (`Capabilities::push_constants`); without them `HtmlView::new` returns `Error::Gpu(Unsupported)`.
- Not in this stage, drawn without the effect and logged once per kind with `log::warn!`: opacity groups and blend modes (content is drawn opaque), gradients (first stop colour), images, box shadows, filters, mask layers, a second nested rounded clip, clips under a rotated transform, clip paths (the bounding box is used). Colour glyphs (emoji) are drawn from their outline.
- The code in this plan was written from the sources and API reports, but not compiled. If something does not compile or a test fails because the real API or behaviour differs, adapt the implementation while keeping the public signatures and the tests' intent, and say exactly what and why in the task report.
- Commits: short human subjects starting with `compushady-html: ` (Task 1: `Float target additive blend test`), no `Co-Authored-By` or AI lines, no amend, no push.

## File Structure

| File | Job |
|---|---|
| `crates/compushady/tests/float_blend.rs` | new: additive blending on `R16_FLOAT` and `R32_FLOAT` targets, per backend |
| `crates/compushady-html/Cargo.toml` | modify: compushady, blitz-paint, anyrender, peniko, kurbo, skrifa, bytemuck, log |
| `crates/compushady-html/src/lib.rs` | modify: `painter`, `view` modules, `Error::Gpu`, re-exports |
| `crates/compushady-html/src/page.rs` | modify: `revision()`, `paint()` |
| `crates/compushady-html/src/painter/mod.rs` | new: `Instance`, `Warned`, module list |
| `crates/compushady-html/src/painter/atlas.rs` | new: `Shelves` shelf allocator |
| `crates/compushady-html/src/painter/masks.rs` | new: polygons from paths, glyph outlines, `MaskCache`, CPU mirror of the accumulation |
| `crates/compushady-html/src/painter/scene.rs` | new: `SceneBuilder: PaintScene`, `build()` |
| `crates/compushady-html/src/painter/gpu.rs` | new: shaders, pipelines, buffers, recording passes |
| `crates/compushady-html/src/view.rs` | new: `HtmlView`, `HtmlDesc`, `DrawDesc` |
| `crates/compushady-html/tests/gpu_common/mod.rs` | new: device list, GPU gate, readback |
| `crates/compushady-html/tests/view.rs` | new: GPU smoke tests |
| `crates/compushady-html/tests/fidelity.rs` | new: GPU painter against the CPU reference |

---

### Task 1: Additive blending on float targets, per backend

The mask atlas accumulates signed areas with additive blending. This task proves which float format does that on each backend, before anything is built on it.

**Files:**
- Create: `crates/compushady/tests/float_blend.rs`

**Interfaces:**
- Produces: the fact, per backend, of whether `R16_FLOAT` (and `R32_FLOAT`) blend additively with negative values. Task 5 chooses the mask format from `Device::format_caps`, `R16_FLOAT` first, then `R32_FLOAT`.

- [ ] **Step 1: Write the test**

```rust
//! Additive blending on single-channel float targets: what the compushady-html mask atlas needs.
use compushady::shaders;
use compushady::{
    BackendKind, BlendComponent, BlendFactor, BlendOp, BlendState, BufferDesc, ColorTarget,
    CopyRegion, CullMode, Device, Format, HeapType, Load, RasterizerDesc, RenderPassDesc,
    TextureDesc,
};

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

const WGSL: &str = r#"
@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[id], 0.0, 1.0);
}

@fragment
fn ps_pos() -> @location(0) vec4<f32> {
    return vec4<f32>(0.75, 0.0, 0.0, 0.0);
}

@fragment
fn ps_neg() -> @location(0) vec4<f32> {
    return vec4<f32>(-0.5, 0.0, 0.0, 0.0);
}
"#;

fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let mantissa = (bits & 1023) as f32;
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        31 => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

#[test]
fn float_targets_blend_additively() {
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().rasterizer {
            continue;
        }
        if backend == BackendKind::D3D12 && !shaders::dxc::available() {
            continue;
        }
        for (name, format, bytes) in [("R16_FLOAT", Format::R16_FLOAT, 2u32), ("R32_FLOAT", Format::R32_FLOAT, 4u32)] {
            let caps = device.format_caps(format);
            if !(caps.render && caps.blend) {
                println!("float_blend: {backend:?} {name}: not blendable (render {} blend {})", caps.render, caps.blend);
                continue;
            }
            let target = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let add = BlendComponent { src: BlendFactor::One, dst: BlendFactor::One, op: BlendOp::Add };
            let blend = [BlendState { color: add, alpha: add, ..Default::default() }];
            let vs = shaders::wgsl(WGSL, "vs");
            let desc = RasterizerDesc { rtv_formats: &[format], blend: &blend, cull: CullMode::None, ..Default::default() };
            let pos = device.create_rasterizer(&vs, &shaders::wgsl(WGSL, "ps_pos"), desc).unwrap_or_else(|e| panic!("{backend:?} {name}: {e}"));
            let neg = device.create_rasterizer(&vs, &shaders::wgsl(WGSL, "ps_neg"), desc).unwrap_or_else(|e| panic!("{backend:?} {name}: {e}"));

            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc {
                color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }],
                depth: None,
            })
            .unwrap();
            for _ in 0..3 {
                list.draw(&pos, 3, 1, 0, 0, &[]).unwrap();
            }
            list.draw(&neg, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();

            let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            target.copy_to(&readback, &CopyRegion::default()).unwrap();
            let data = readback.readback2d(target.row_pitch(), 4, 4, bytes).unwrap();
            let value = if bytes == 2 { half(u16::from_le_bytes([data[0], data[1]])) } else { f32::from_le_bytes([data[0], data[1], data[2], data[3]]) };
            // 3 * 0.75 - 0.5: above 1 (no clamping) and with a negative term (signed accumulation).
            assert!((value - 1.75).abs() < 1e-3, "{backend:?} {name}: accumulated {value}, expected 1.75");
            println!("float_blend: {backend:?} {name}: ok");
        }
    }
}
```

- [ ] **Step 2: Check it compiles on Windows without running it**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady --test float_blend --no-run`
Expected: builds. Do NOT run the test here (it would use the local GPU).

- [ ] **Step 3: Commit**

```bash
git add crates/compushady/tests/float_blend.rs
git commit -m "Float target additive blend test"
```

- [ ] **Step 4: Run it on Linux (Vulkan)**

```bash
git bundle create F:/cs-html-stage2.bundle HEAD
scp F:/cs-html-stage2.bundle roberto@192.168.173.111:/var/tmp/
ssh roberto@192.168.173.111 'set -e; mkdir -p /var/tmp/roberto-compushady-html && cd /var/tmp/roberto-compushady-html && (test -d src || git clone /var/tmp/cs-html-stage2.bundle src) && cd src && git fetch /var/tmp/cs-html-stage2.bundle HEAD && git checkout -q FETCH_HEAD && rustc --version && flock ~/refcheck/.measure.lock cargo test -p compushady --test float_blend -- --nocapture'
```
Expected: lines `float_blend: Vulkan R16_FLOAT: ok` and `float_blend: Vulkan R32_FLOAT: ok`, test passes. Copy the `float_blend:` lines into the report.

- [ ] **Step 5: Run it on macOS (Metal)**

```bash
scp F:/cs-html-stage2.bundle roberta@192.168.173.5:/tmp/
ssh roberta@192.168.173.5 'set -e; mkdir -p ~/compushady-work/html && cd ~/compushady-work/html && (test -d src || git clone /tmp/cs-html-stage2.bundle src) && cd src && git fetch /tmp/cs-html-stage2.bundle HEAD && git checkout -q FETCH_HEAD && . ~/.cargo/env 2>/dev/null; rustc --version && perl -e "alarm shift; exec @ARGV" 1800 cargo test -p compushady --test float_blend -- --nocapture'
```
Expected: `float_blend: Metal R16_FLOAT: ok`. `R32_FLOAT` may print "not blendable" on older GPUs; that is a result, not a failure.

- [ ] **Step 6: Report**

Write the per-backend table (backend, format, result) into the task report. If `R16_FLOAT` fails or is not blendable on a backend while `R32_FLOAT` works, say so plainly: Task 5 already falls back to `R32_FLOAT`. If neither works on a backend, report BLOCKED. D3D12 and Android/Quest are not run in this task: write "not verified" for them (D3D12 needs the Windows GPU, which is off limits; the Quest needs a device build).

---

### Task 2: Dependencies, `Page::revision`, `Page::paint`, instances and the shelf allocator

**Files:**
- Modify: `crates/compushady-html/Cargo.toml`
- Modify: `crates/compushady-html/src/lib.rs`
- Modify: `crates/compushady-html/src/page.rs`
- Create: `crates/compushady-html/src/painter/mod.rs`
- Create: `crates/compushady-html/src/painter/atlas.rs`
- Test: unit tests in `painter/atlas.rs`, `tests/dom.rs`

**Interfaces:**
- Consumes: `Page` (`doc`, `desc` fields, `update`).
- Produces:
  - `Page::revision(&self) -> u64`: starts at 0, plus one every time `update` returns true.
  - `pub(crate) fn Page::paint(&mut self, scene: &mut impl anyrender::PaintScene)`.
  - `crate::Error::Gpu(compushady::Error)` with `From<compushady::Error>`.
  - `painter::Instance` and `painter::INSTANCE_FLOATS = 36`, `painter::KIND_FILL = 0.0`, `KIND_STROKE = 1.0`, `KIND_MASK = 2.0`.
  - `painter::Warned` with `fn once(&mut self, kind: Unsupported)`.
  - `painter::atlas::Shelves::new(size: u32)`, `alloc(&mut self, width: u32, height: u32) -> Option<(u32, u32)>`, `reset(&mut self, size: u32)`, `size(&self) -> u32`.

- [ ] **Step 1: Dependencies**

In `crates/compushady-html/Cargo.toml`, replace the `[features]` and `[dependencies]` sections with:

```toml
[features]
# The CPU renderer (vello_cpu) that tests compare the GPU painter against. Not for run time.
reference = ["dep:anyrender_vello_cpu"]

[dependencies]
compushady = { workspace = true, features = ["vulkan", "d3d12", "metal", "wgpu", "naga", "dxc", "dxc-download"] }
blitz-dom = "=0.3.0-beta.7"
blitz-html = "=0.3.0-beta.7"
blitz-traits = "=0.3.0-beta.7"
blitz-paint = "=0.3.0-beta.7"
anyrender = "0.16.0"
anyrender_vello_cpu = { version = "0.20.0", optional = true }
peniko = "0.6"
kurbo = "0.13"
skrifa = "0.50"
bytemuck = "1"
parley = "0.14"
keyboard-types = "0.8"
cursor-icon = "1"
url = "2"
bytes = "1"
data-url = "0.3"
thiserror.workspace = true
log.workspace = true
```

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo check -p compushady-html`
Then check that no previously locked package changed version:

```bash
git show HEAD:Cargo.lock | awk '/^name = /{n=$3} /^version = /{print n, $3}' | sort -u > /tmp/lock_old.txt
awk '/^name = /{n=$3} /^version = /{print n, $3}' Cargo.lock | sort -u > /tmp/lock_new.txt
comm -23 /tmp/lock_old.txt /tmp/lock_new.txt
```
Expected: `comm` prints nothing. If it prints a package, stop and report.

- [ ] **Step 2: Failing tests**

Append to `crates/compushady-html/tests/dom.rs`:

```rust
#[test]
fn revision_counts_the_updates_that_changed_something() {
    let mut page = Page::new(PageDesc { width: 200, height: 100, scale: 1.0 });
    assert_eq!(page.revision(), 0);
    page.load_html("<p id=a>one</p>");
    assert!(page.update(Duration::ZERO));
    assert_eq!(page.revision(), 1);
    assert!(!page.update(Duration::from_millis(16)));
    assert_eq!(page.revision(), 1);
    let a = page.query("#a").unwrap().unwrap();
    page.set_text(a, "two").unwrap();
    assert!(page.update(Duration::from_millis(32)));
    assert_eq!(page.revision(), 2);
}
```

Create `crates/compushady-html/src/painter/atlas.rs`:

```rust
//! Shelf allocator for the mask atlas: rows of rectangles, never freed one by one.

struct Shelf {
    y: u32,
    height: u32,
    x: u32,
}

/// Rectangles packed in rows inside a `size` x `size` square.
pub(crate) struct Shelves {
    size: u32,
    shelves: Vec<Shelf>,
    next_y: u32,
}

impl Shelves {
    pub(crate) fn new(size: u32) -> Self {
        Self { size, shelves: Vec::new(), next_y: 0 }
    }

    pub(crate) fn size(&self) -> u32 {
        self.size
    }

    /// Forgets every rectangle and takes a new size.
    pub(crate) fn reset(&mut self, size: u32) {
        self.size = size;
        self.shelves.clear();
        self.next_y = 0;
    }

    /// The top left corner of a free `width` x `height` rectangle, or `None` when it does not fit.
    pub(crate) fn alloc(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        if width == 0 || height == 0 || width > self.size || height > self.size {
            return None;
        }
        // A shelf at most a quarter taller than needed, so small glyphs do not waste tall rows.
        for shelf in &mut self.shelves {
            if shelf.height >= height && shelf.height <= height + height / 4 && shelf.x + width <= self.size {
                let x = shelf.x;
                shelf.x += width;
                return Some((x, shelf.y));
            }
        }
        if self.next_y + height > self.size {
            return None;
        }
        let y = self.next_y;
        self.next_y += height;
        self.shelves.push(Shelf { y, height, x: width });
        Some((0, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangles_do_not_overlap_and_stay_inside() {
        let mut shelves = Shelves::new(64);
        let mut taken: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (w, h) in [(10, 10), (20, 10), (30, 11), (10, 30), (40, 12), (64, 5), (5, 5)] {
            let (x, y) = shelves.alloc(w, h).unwrap();
            assert!(x + w <= 64 && y + h <= 64);
            for (ox, oy, ow, oh) in &taken {
                assert!(x + w <= *ox || ox + ow <= x || y + h <= *oy || oy + oh <= y, "overlap");
            }
            taken.push((x, y, w, h));
        }
    }

    #[test]
    fn a_full_atlas_says_no_and_reset_empties_it() {
        let mut shelves = Shelves::new(32);
        assert!(shelves.alloc(32, 20).is_some());
        assert!(shelves.alloc(32, 20).is_none());
        assert!(shelves.alloc(33, 1).is_none());
        assert!(shelves.alloc(0, 4).is_none());
        shelves.reset(64);
        assert_eq!(shelves.size(), 64);
        assert!(shelves.alloc(32, 20).is_some());
        assert!(shelves.alloc(32, 20).is_some());
    }
}
```

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html`
Expected: FAIL to compile (`revision` not found; `painter` module not declared, so the atlas tests are not built yet).

- [ ] **Step 3: Implement**

Create `crates/compushady-html/src/painter/mod.rs`:

```rust
//! The GPU painter: Blitz paint commands turned into instances and masks, drawn by compushady.

pub(crate) mod atlas;

/// Floats per instance in the instance buffer (nine `vec4<f32>` in the shader).
pub(crate) const INSTANCE_FLOATS: usize = 36;

/// A filled rounded rectangle.
pub(crate) const KIND_FILL: f32 = 0.0;
/// The stroke of a rounded rectangle, centred on its edge.
pub(crate) const KIND_STROKE: f32 = 1.0;
/// Coverage read from the mask atlas.
pub(crate) const KIND_MASK: f32 = 2.0;

/// One drawn primitive. The layout is the `Instance` struct of the page shader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Instance {
    /// `x0, y0, x1, y1` in the instance's own space (page pixels for masks).
    pub rect: [f32; 4],
    /// Corner radii: top left, top right, bottom right, bottom left.
    pub radii: [f32; 4],
    /// `a, b, c, d, e, f` of the transform to page pixels: `x' = a x + c y + e`, `y' = b x + d y + f`.
    pub transform: [f32; 6],
    /// Stroke width, for `KIND_STROKE`.
    pub stroke: f32,
    pub kind: f32,
    /// Premultiplied, sRGB encoded.
    pub color: [f32; 4],
    /// `x0, y0, x1, y1` in page pixels.
    pub clip: [f32; 4],
    /// A rounded clip in page pixels; off when `x1 < x0`.
    pub rounded_clip: [f32; 4],
    pub rounded_clip_radii: [f32; 4],
    /// Top left of the mask in the atlas, and 1.0 for the even-odd rule.
    pub mask: [f32; 3],
}

impl Instance {
    pub(crate) fn write(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.rect);
        out.extend_from_slice(&self.radii);
        out.extend_from_slice(&self.transform[..4]);
        out.extend_from_slice(&[self.transform[4], self.transform[5], self.stroke, self.kind]);
        out.extend_from_slice(&self.color);
        out.extend_from_slice(&self.clip);
        out.extend_from_slice(&self.rounded_clip);
        out.extend_from_slice(&self.rounded_clip_radii);
        out.extend_from_slice(&[self.mask[0], self.mask[1], self.mask[2], 0.0]);
    }

    /// The instance stored at `index` of a buffer written by `write` (tests).
    #[cfg(test)]
    pub(crate) fn read(floats: &[f32], index: usize) -> Instance {
        let f = &floats[index * INSTANCE_FLOATS..(index + 1) * INSTANCE_FLOATS];
        let four = |i: usize| [f[i], f[i + 1], f[i + 2], f[i + 3]];
        Instance {
            rect: four(0),
            radii: four(4),
            transform: [f[8], f[9], f[10], f[11], f[12], f[13]],
            stroke: f[14],
            kind: f[15],
            color: four(16),
            clip: four(20),
            rounded_clip: four(24),
            rounded_clip_radii: four(28),
            mask: [f[32], f[33], f[34]],
        }
    }
}

/// What this version draws without its effect.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Unsupported {
    Layer,
    Gradient,
    Image,
    Shadow,
    Filter,
    MaskLayer,
    NestedRoundedClip,
    TransformedClip,
    PathClip,
    GlyphStroke,
    HugeMask,
}

/// Remembers which unsupported kinds were already logged.
#[derive(Default)]
pub(crate) struct Warned(u32);

impl Warned {
    pub(crate) fn once(&mut self, kind: Unsupported) {
        let bit = 1u32 << kind as u32;
        if self.0 & bit == 0 {
            self.0 |= bit;
            log::warn!("compushady-html: {kind:?} is not drawn by this version (drawn without the effect)");
        }
    }
}
```

In `crates/compushady-html/src/lib.rs` add `mod painter;` next to the other modules, and add the variant to `Error` (keep the existing variants and attributes):

```rust
    /// A compushady error (device, pipeline, target format).
    #[error(transparent)]
    Gpu(#[from] compushady::Error),
```

`#![allow(dead_code)]` is NOT acceptable. Until Task 5 uses them, mark `painter/mod.rs` items that are unused with `#[allow(dead_code)] // used from Task 5` on the item, and remove those attributes in the task that starts using them.

In `crates/compushady-html/src/page.rs`: add the field `pub(crate) revision: u64,` to `Page` (initialised to 0 in `new`), bump it in `update` just before returning, and add the two methods:

```rust
    // in update(), replacing the final `changed` expression:
        if changed {
            self.revision += 1;
        }
        changed
```

```rust
    /// How many times `update` reported a change. A painter repaints when this moves.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Paints the page as of the last `update` into `scene`, in view pixels.
    pub(crate) fn paint(&mut self, scene: &mut impl anyrender::PaintScene) {
        let (width, height, scale) = (self.desc.width, self.desc.height, self.desc.scale as f64);
        blitz_paint::paint_scene(scene, &mut *self.doc, scale, width, height, 0, 0);
    }
```

Change `src/reference.rs` to use it: inside `render_reference`, replace the closure body with `|scene| self.paint(scene)` (drop the local `doc`, `scale` bindings that become unused).

- [ ] **Step 4: Run**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html` and the same with `--features reference`.
Expected: all pass, including `revision_counts_the_updates_that_changed_something` and the two atlas tests; no warnings from the crate.

- [ ] **Step 5: Commit**

```bash
cargo fmt -p compushady-html
git add Cargo.lock crates/compushady-html
git commit -m "compushady-html: page revision, paint hook, instances and the mask shelf allocator"
```

---

### Task 3: Masks on the CPU side: polygons, glyph outlines, the cache, and the accumulation formula

**Files:**
- Create: `crates/compushady-html/src/painter/masks.rs`
- Modify: `crates/compushady-html/src/painter/mod.rs` (add `pub(crate) mod masks;`)
- Test: unit tests in `masks.rs`

**Interfaces:**
- Consumes: `atlas::Shelves`.
- Produces:
  - `masks::polygons(path: &kurbo::BezPath) -> Vec<Vec<[f32; 2]>>`: flattened (tolerance 0.1), each sub-path closed, sub-paths with no area dropped.
  - `masks::as_rect(polygons: &[Vec<[f32; 2]>]) -> Option<[f32; 4]>`: `Some` when the polygons are one axis-aligned rectangle.
  - `masks::bounds(polygons) -> Option<[i32; 4]>`: integer bounds with one pixel of padding, `x0, y0, x1, y1`.
  - `masks::glyph_path(font: &peniko::FontData, glyph: u32, size: f32, coords: &[i16], hint: bool) -> Option<kurbo::BezPath>`: outline in pixels, y down, origin at the pen.
  - `masks::contribution(px: f32, py: f32, p0: [f32; 2], p1: [f32; 2]) -> f32` and `masks::accumulate(lines: &[[f32; 4]], width: u32, height: u32) -> Vec<f32>`: the CPU mirror of the mask shader.
  - `masks::coverage(acc: f32, even_odd: bool) -> f32`.
  - `masks::Key` (`Glyph { .. }`, `Path { hash: u64, width: u32, height: u32, even_odd: bool }`), `masks::Entry { x: u32, y: u32, width: u32, height: u32, off_x: i32, off_y: i32 }`.
  - `masks::MaskCache::new(size: u32)`, `get(&self, key: &Key) -> Option<Entry>`, `insert(&mut self, key: Key, polygons: &[Vec<[f32; 2]>], bounds: [i32; 4], off: [i32; 2]) -> Option<Entry>`, `begin_frame(&mut self)`, `reset(&mut self, size: u32)`, public-in-crate fields `segments: Vec<f32>` (8 floats per segment: `p0.x, p0.y, p1.x, p1.y, right, 0, 0, 0`, atlas pixels), `overflow: bool`, `fresh: bool`, and `size(&self) -> u32`.
  - `masks::SEGMENT_FLOATS = 8`.

- [ ] **Step 1: Write the file with its tests**

Create `crates/compushady-html/src/painter/masks.rs`:

```rust
//! Glyph and path masks. The CPU turns outlines into line segments; the GPU accumulates, per
//! pixel, the signed area each segment covers (see `contribution`, mirrored by the mask shader).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use kurbo::{BezPath, PathEl};
use skrifa::instance::{LocationRef, NormalizedCoord, Size};
use skrifa::outline::{DrawSettings, Engine, HintingInstance, HintingOptions, OutlinePen, SmoothMode, Target};
use skrifa::{FontRef, GlyphId, MetadataProvider};

use super::atlas::Shelves;

/// Floats per segment in the segment buffer (two `vec4<f32>` in the shader).
pub(crate) const SEGMENT_FLOATS: usize = 8;

/// Curves are flattened to within this many pixels, like the CPU reference.
const TOLERANCE: f64 = 0.1;

/// The closed, flattened sub-paths of `path`. Sub-paths without area are dropped.
pub(crate) fn polygons(path: &BezPath) -> Vec<Vec<[f32; 2]>> {
    let mut all: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut current: Vec<[f32; 2]> = Vec::new();
    kurbo::flatten(path.elements().iter().copied(), TOLERANCE, |el| match el {
        PathEl::MoveTo(p) => {
            if current.len() > 2 {
                all.push(std::mem::take(&mut current));
            }
            current.clear();
            current.push([p.x as f32, p.y as f32]);
        }
        PathEl::LineTo(p) => current.push([p.x as f32, p.y as f32]),
        PathEl::ClosePath => {
            if current.len() > 2 {
                all.push(std::mem::take(&mut current));
            }
            current.clear();
        }
        // `flatten` only produces the three above.
        _ => {}
    });
    if current.len() > 2 {
        all.push(current);
    }
    all.retain(|polygon| area(polygon).abs() > 1e-4);
    all
}

/// The signed area of a closed polygon.
fn area(polygon: &[[f32; 2]]) -> f32 {
    let mut sum = 0.0;
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum * 0.5
}

/// `x0, y0, x1, y1` when the polygons are exactly one axis-aligned rectangle.
pub(crate) fn as_rect(polygons: &[Vec<[f32; 2]>]) -> Option<[f32; 4]> {
    let [polygon] = polygons else { return None };
    let mut points = polygon.clone();
    if points.len() == 5 && points[0] == points[4] {
        points.pop();
    }
    if points.len() != 4 {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in &points {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let on_corner = |p: &[f32; 2]| (p[0] == x0 || p[0] == x1) && (p[1] == y0 || p[1] == y1);
    let sides_axis_aligned = (0..4).all(|i| {
        let (a, b) = (points[i], points[(i + 1) % 4]);
        (a[0] == b[0]) != (a[1] == b[1])
    });
    (points.iter().all(on_corner) && sides_axis_aligned).then_some([x0, y0, x1, y1])
}

/// Integer bounds of the polygons, one pixel wider on every side.
pub(crate) fn bounds(polygons: &[Vec<[f32; 2]>]) -> Option<[i32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in polygons.iter().flatten() {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    (x0 <= x1).then(|| [x0.floor() as i32 - 1, y0.floor() as i32 - 1, x1.ceil() as i32 + 1, y1.ceil() as i32 + 1])
}

struct PathPen(BezPath);

impl OutlinePen for PathPen {
    // Fonts are y up; the page is y down.
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to((x as f64, -y as f64));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to((x as f64, -y as f64));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.quad_to((cx0 as f64, -cy0 as f64), (x as f64, -y as f64));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.curve_to((cx0 as f64, -cy0 as f64), (cx1 as f64, -cy1 as f64), (x as f64, -y as f64));
    }
    fn close(&mut self) {
        self.0.close_path();
    }
}

/// The hinting the CPU reference (glifo) uses, so glyph shapes match it.
const HINTING: HintingOptions = HintingOptions {
    engine: Engine::AutoFallback,
    target: Target::Smooth { mode: SmoothMode::Lcd, symmetric_rendering: false, preserve_linear_metrics: true },
};

/// A glyph's outline at `size` pixels per em: y down, origin at the pen position.
pub(crate) fn glyph_path(font: &peniko::FontData, glyph: u32, size: f32, coords: &[i16], hint: bool) -> Option<BezPath> {
    let font_ref = FontRef::from_index(font.data.data(), font.index).ok()?;
    let outlines = font_ref.outline_glyphs();
    let outline = outlines.get(GlyphId::new(glyph))?;
    let coords: Vec<NormalizedCoord> = coords.iter().map(|c| NormalizedCoord::from_bits(*c)).collect();
    let location = LocationRef::new(&coords);
    let mut pen = PathPen(BezPath::new());
    let hinted = hint.then(|| HintingInstance::new(&outlines, Size::new(size), location, HINTING).ok()).flatten();
    match &hinted {
        Some(instance) => outline.draw(DrawSettings::hinted(instance, false), &mut pen).ok()?,
        None => outline.draw(DrawSettings::unhinted(Size::new(size), location), &mut pen).ok()?,
    };
    Some(pen.0)
}

/// What the segment `p0 -> p1` adds to the pixel whose top left corner is `(px, py)`: the height
/// of the part of the segment inside the pixel's row, times the share of the pixel to the right
/// of it, signed by the segment's direction. Summed over a closed outline this is the winding
/// number weighted by coverage. The mask shader computes exactly this.
pub(crate) fn contribution(px: f32, py: f32, p0: [f32; 2], p1: [f32; 2]) -> f32 {
    let (y0, y1) = (p0[1], p1[1]);
    if y0 == y1 {
        return 0.0;
    }
    let ya = y0.min(y1).max(py);
    let yb = y0.max(y1).min(py + 1.0);
    if yb <= ya {
        return 0.0;
    }
    let slope = (p1[0] - p0[0]) / (y1 - y0);
    let ta = p0[0] + (ya - y0) * slope - px;
    let tb = p0[0] + (yb - y0) * slope - px;
    // The integral of clamp(1 - t, 0, 1).
    let g = |t: f32| if t <= 0.0 { t } else if t >= 1.0 { 0.5 } else { t - 0.5 * t * t };
    let share = if (tb - ta).abs() < 1e-4 { (1.0 - ta).clamp(0.0, 1.0) } else { (g(tb) - g(ta)) / (tb - ta) };
    (yb - ya) * share * (y1 - y0).signum()
}

/// The accumulation buffer the GPU produces for `lines` (`x0, y0, x1, y1` each), row by row.
pub(crate) fn accumulate(lines: &[[f32; 4]], width: u32, height: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; (width * height) as usize];
    for line in lines {
        for y in 0..height {
            for x in 0..width {
                out[(y * width + x) as usize] += contribution(x as f32, y as f32, [line[0], line[1]], [line[2], line[3]]);
            }
        }
    }
    out
}

/// Coverage from an accumulated value.
pub(crate) fn coverage(acc: f32, even_odd: bool) -> f32 {
    if even_odd { (acc - 2.0 * (acc * 0.5).round()).abs() } else { acc.abs().min(1.0) }
}

/// The lines of closed polygons, moved by `(dx, dy)`.
pub(crate) fn lines(polygons: &[Vec<[f32; 2]>], dx: f32, dy: f32) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for polygon in polygons {
        for i in 0..polygon.len() {
            let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
            if a[1] != b[1] {
                out.push([a[0] + dx, a[1] + dy, b[0] + dx, b[1] + dy]);
            }
        }
    }
    out
}

/// What a cached mask was made from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Glyph {
        font: u64,
        index: u32,
        glyph: u32,
        /// Bits of the font size.
        size: u32,
        /// Hash of the variation coordinates.
        coords: u64,
        /// Bits of the transform's `a, b, c, d` and of the glyph transform's six coefficients.
        shape: [u32; 10],
        /// Sub-pixel position in quarters of a pixel.
        bin: [u8; 2],
        hint: bool,
    },
    Path {
        hash: u64,
        width: u32,
        height: u32,
        even_odd: bool,
    },
}

/// The hash of polygons placed relative to `origin`, for `Key::Path`.
pub(crate) fn path_hash(polygons: &[Vec<[f32; 2]>], origin: [i32; 2]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for polygon in polygons {
        polygon.len().hash(&mut hasher);
        for p in polygon {
            (p[0] - origin[0] as f32).to_bits().hash(&mut hasher);
            (p[1] - origin[1] as f32).to_bits().hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// Where a mask is in the atlas, and where its top left corner is relative to what it was made
/// for (the pen position of a glyph; unused for paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub off_x: i32,
    pub off_y: i32,
}

/// The CPU side of the mask atlas: which masks exist, and the segments of the new ones.
pub(crate) struct MaskCache {
    shelves: Shelves,
    map: HashMap<Key, Entry>,
    /// Segments of the masks added since `begin_frame`, in atlas pixels.
    pub(crate) segments: Vec<f32>,
    /// A mask did not fit since `begin_frame`.
    pub(crate) overflow: bool,
    /// The atlas texture must be cleared before the next mask pass.
    pub(crate) fresh: bool,
}

impl MaskCache {
    pub(crate) fn new(size: u32) -> Self {
        Self { shelves: Shelves::new(size), map: HashMap::new(), segments: Vec::new(), overflow: false, fresh: true }
    }

    pub(crate) fn size(&self) -> u32 {
        self.shelves.size()
    }

    /// Starts collecting the segments of one repaint.
    pub(crate) fn begin_frame(&mut self) {
        self.segments.clear();
        self.overflow = false;
    }

    /// Forgets every mask; the atlas is cleared at the next mask pass.
    pub(crate) fn reset(&mut self, size: u32) {
        self.shelves.reset(size);
        self.map.clear();
        self.segments.clear();
        self.overflow = false;
        self.fresh = true;
    }

    pub(crate) fn get(&self, key: &Key) -> Option<Entry> {
        self.map.get(key).copied()
    }

    /// Adds the mask of `polygons`, whose integer `bounds` (from `bounds()`) become the mask's
    /// rectangle. `off` is stored in the entry. `None` (and `overflow`) when it does not fit.
    pub(crate) fn insert(&mut self, key: Key, polygons: &[Vec<[f32; 2]>], bounds: [i32; 4], off: [i32; 2]) -> Option<Entry> {
        let (width, height) = ((bounds[2] - bounds[0]) as u32, (bounds[3] - bounds[1]) as u32);
        let Some((x, y)) = self.shelves.alloc(width, height) else {
            self.overflow = true;
            return None;
        };
        let right = (x + width) as f32;
        for line in lines(polygons, (x as i32 - bounds[0]) as f32, (y as i32 - bounds[1]) as f32) {
            self.segments.extend_from_slice(&[line[0], line[1], line[2], line[3], right, 0.0, 0.0, 0.0]);
        }
        let entry = Entry { x, y, width, height, off_x: off[0], off_y: off[1] };
        self.map.insert(key, entry);
        Some(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::Shape;

    fn total(acc: &[f32]) -> f32 {
        acc.iter().map(|a| coverage(*a, false)).sum()
    }

    #[test]
    fn a_rectangle_covers_its_pixels_exactly() {
        let path = kurbo::Rect::new(2.5, 1.0, 6.0, 4.0).to_path(0.1);
        let polygons = polygons(&path);
        let acc = accumulate(&lines(&polygons, 0.0, 0.0), 8, 6);
        let at = |x: usize, y: usize| coverage(acc[y * 8 + x], false);
        assert!((at(2, 1) - 0.5).abs() < 1e-5, "left edge half covered: {}", at(2, 1));
        assert!((at(3, 2) - 1.0).abs() < 1e-5);
        assert!(at(6, 2).abs() < 1e-5);
        assert!(at(0, 0).abs() < 1e-5);
        assert!(at(3, 4).abs() < 1e-5);
        assert!((total(&acc) - 3.5 * 3.0).abs() < 1e-3);
    }

    #[test]
    fn the_direction_of_the_outline_does_not_matter() {
        let mut path = BezPath::new();
        path.move_to((1.0, 1.0));
        path.line_to((1.0, 5.0));
        path.line_to((5.0, 5.0));
        path.line_to((5.0, 1.0));
        path.close_path();
        let acc = accumulate(&lines(&polygons(&path), 0.0, 0.0), 8, 8);
        assert!((total(&acc) - 16.0).abs() < 1e-3);
    }

    #[test]
    fn a_triangle_and_a_circle_have_their_area() {
        let mut triangle = BezPath::new();
        triangle.move_to((1.3, 1.2));
        triangle.line_to((14.6, 3.9));
        triangle.line_to((6.1, 13.4));
        triangle.close_path();
        let expected = ((14.6 - 1.3) * (13.4 - 1.2) - (6.1 - 1.3) * (3.9 - 1.2)) * 0.5;
        let acc = accumulate(&lines(&polygons(&triangle), 0.0, 0.0), 16, 16);
        assert!((total(&acc) - expected as f32).abs() < 0.01, "{} vs {expected}", total(&acc));
        assert!(acc.iter().all(|a| coverage(*a, false) <= 1.0 + 1e-4));

        let circle = kurbo::Circle::new((16.0, 16.0), 10.0).to_path(0.01);
        let acc = accumulate(&lines(&polygons(&circle), 0.0, 0.0), 32, 32);
        let expected = std::f32::consts::PI * 100.0;
        assert!((total(&acc) - expected).abs() / expected < 0.01, "{} vs {expected}", total(&acc));
    }

    #[test]
    fn even_odd_leaves_the_overlap_empty() {
        let mut path = kurbo::Rect::new(1.0, 1.0, 7.0, 7.0).to_path(0.1);
        path.extend(kurbo::Rect::new(3.0, 3.0, 5.0, 5.0).to_path(0.1));
        let acc = accumulate(&lines(&polygons(&path), 0.0, 0.0), 8, 8);
        assert!(coverage(acc[4 * 8 + 4], true).abs() < 1e-5);
        assert!((coverage(acc[4 * 8 + 4], false) - 1.0).abs() < 1e-5);
        assert!((coverage(acc[2 * 8 + 2], true) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rectangles_are_recognised_and_empty_sub_paths_dropped() {
        let mut path = kurbo::Rect::new(2.0, 3.0, 10.0, 4.0).to_path(0.1);
        // A degenerate sub-path, as Blitz emits for a border edge of zero width.
        path.move_to((0.0, 0.0));
        path.line_to((50.0, 0.0));
        path.line_to((0.0, 0.0));
        path.close_path();
        let polygons = polygons(&path);
        assert_eq!(polygons.len(), 1);
        assert_eq!(as_rect(&polygons), Some([2.0, 3.0, 10.0, 4.0]));
        assert_eq!(bounds(&polygons), Some([1, 2, 11, 5]));

        let mut triangle = BezPath::new();
        triangle.move_to((0.0, 0.0));
        triangle.line_to((4.0, 0.0));
        triangle.line_to((0.0, 4.0));
        triangle.close_path();
        assert_eq!(as_rect(&super::polygons(&triangle)), None);
    }

    #[test]
    fn the_cache_places_masks_and_reports_overflow() {
        let mut cache = MaskCache::new(32);
        let polygons = polygons(&kurbo::Rect::new(0.0, 0.0, 10.0, 10.0).to_path(0.1));
        let b = bounds(&polygons).unwrap();
        let key = Key::Path { hash: path_hash(&polygons, [b[0], b[1]]), width: 12, height: 12, even_odd: false };
        cache.begin_frame();
        let entry = cache.insert(key.clone(), &polygons, b, [0, 0]).unwrap();
        assert_eq!((entry.width, entry.height), (12, 12));
        // Two vertical sides: horizontal ones add nothing and are left out.
        assert_eq!(cache.segments.len(), 2 * SEGMENT_FLOATS);
        assert_eq!(cache.segments[4], (entry.x + entry.width) as f32);
        assert_eq!(cache.get(&key), Some(entry));

        let big = super::polygons(&kurbo::Rect::new(0.0, 0.0, 40.0, 40.0).to_path(0.1));
        let bb = bounds(&big).unwrap();
        assert!(cache.insert(Key::Path { hash: 1, width: 42, height: 42, even_odd: false }, &big, bb, [0, 0]).is_none());
        assert!(cache.overflow);
        cache.reset(64);
        assert!(cache.fresh && cache.get(&key).is_none() && cache.size() == 64);
    }
}
```

Add `pub(crate) mod masks;` to `painter/mod.rs`.

- [ ] **Step 2: Run**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html --lib`
Expected: the six `masks` tests and the two `atlas` tests pass. If a test of the accumulation fails, the formula in `contribution` is what must be fixed (the shader in Task 5 copies it): do not loosen the assertions.

`glyph_path` has no test in this task (it needs a font; Task 4 exercises it through real text). Items unused until Task 4 get `#[allow(dead_code)] // used from Task 4`.

- [ ] **Step 3: Commit**

```bash
cargo fmt -p compushady-html
git add crates/compushady-html
git commit -m "compushady-html: mask segments, glyph outlines and the accumulation formula"
```

---

### Task 4: The scene builder (`PaintScene`)

**Files:**
- Create: `crates/compushady-html/src/painter/scene.rs`
- Modify: `crates/compushady-html/src/painter/mod.rs` (add `pub(crate) mod scene;`)
- Test: unit tests in `scene.rs`

**Interfaces:**
- Consumes: `Instance`, `KIND_*`, `Warned`, `Unsupported`, `masks::*`, `Page::paint`, `Page::desc`.
- Produces: `scene::build(page: &mut Page, masks: &mut MaskCache, warned: &mut Warned, out: &mut Vec<f32>) -> u32`: clears nothing itself; appends the page's instances to `out` and returns how many. The caller calls `masks.begin_frame()` and `out.clear()` first.

- [ ] **Step 1: Write the builder**

Create `crates/compushady-html/src/painter/scene.rs`:

```rust
//! Blitz's paint commands turned into instances. No GPU here.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyrender::{AntiAliasing, BoxShadowKind, Filter, Glyph, GlyphPixelSnap, MaskMode, NonUniformRoundedRect, NormalizedCoord, PaintRef, PaintScene, RenderContext};
use kurbo::{Affine, BezPath, Join, Rect, Shape, Stroke, StrokeOpts, Vec2};
use peniko::color::Srgb;
use peniko::{BlendMode, Color, Fill, FontData, StyleRef};

use super::masks::{self, Entry, Key, MaskCache};
use super::{Instance, KIND_FILL, KIND_MASK, KIND_STROKE, Unsupported, Warned};
use crate::Page;

/// Masks wider or taller than this are not made (they would not fit any atlas).
const MAX_MASK: i32 = 4096;

#[derive(Clone, Copy)]
struct Clip {
    rect: [f32; 4],
    rounded: Option<([f32; 4], [f32; 4])>,
}

struct SceneBuilder<'a> {
    masks: &'a mut MaskCache,
    warned: &'a mut Warned,
    out: &'a mut Vec<f32>,
    count: u32,
    clips: Vec<Clip>,
}

/// Paints `page` into `out`; returns the number of instances.
pub(crate) fn build(page: &mut Page, masks: &mut MaskCache, warned: &mut Warned, out: &mut Vec<f32>) -> u32 {
    let desc = page.desc();
    let whole = Clip { rect: [0.0, 0.0, desc.width as f32, desc.height as f32], rounded: None };
    let mut builder = SceneBuilder { masks, warned, out, count: 0, clips: vec![whole] };
    page.paint(&mut builder);
    builder.count
}

fn coeffs(transform: Affine) -> [f32; 6] {
    transform.as_coeffs().map(|c| c as f32)
}

/// Translation and positive scale only: rectangles stay axis-aligned rectangles.
fn axis_aligned(t: &[f32; 6]) -> bool {
    t[1] == 0.0 && t[2] == 0.0 && t[0] > 0.0 && t[3] > 0.0
}

fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

fn radii_of(rounded: &kurbo::RoundedRect) -> [f32; 4] {
    let r = rounded.radii();
    [r.top_left as f32, r.top_right as f32, r.bottom_right as f32, r.bottom_left as f32]
}

fn rect_of(rect: Rect) -> [f32; 4] {
    let r = rect.abs();
    [r.x0 as f32, r.y0 as f32, r.x1 as f32, r.y1 as f32]
}

impl SceneBuilder<'_> {
    fn clip(&self) -> Clip {
        *self.clips.last().expect("the page clip is never popped")
    }

    /// Premultiplied, sRGB encoded colour of a paint; `None` for what is not drawn.
    fn color(&mut self, paint: PaintRef<'_>, alpha: f32) -> Option<[f32; 4]> {
        let color: Color = match paint {
            PaintRef::Solid(color) => color,
            PaintRef::Gradient(gradient) => {
                self.warned.once(Unsupported::Gradient);
                gradient.stops.first()?.color.to_alpha_color::<Srgb>()
            }
            _ => {
                self.warned.once(Unsupported::Image);
                return None;
            }
        };
        let [r, g, b, a] = color.components;
        let a = a * alpha;
        (a > 0.0).then_some([r * a, g * a, b * a, a])
    }

    fn push(&mut self, mut instance: Instance) {
        let clip = self.clip();
        if clip.rect[0] >= clip.rect[2] || clip.rect[1] >= clip.rect[3] {
            return;
        }
        instance.clip = clip.rect;
        match clip.rounded {
            Some((rect, radii)) => {
                instance.rounded_clip = rect;
                instance.rounded_clip_radii = radii;
            }
            None => instance.rounded_clip = [0.0, 0.0, -1.0, -1.0],
        }
        instance.write(self.out);
        self.count += 1;
    }

    fn rounded_rect(&mut self, rect: [f32; 4], radii: [f32; 4], transform: [f32; 6], color: [f32; 4], stroke: Option<f32>) {
        self.push(Instance {
            rect,
            radii,
            transform,
            stroke: stroke.unwrap_or(0.0),
            kind: if stroke.is_some() { KIND_STROKE } else { KIND_FILL },
            color,
            clip: [0.0; 4],
            rounded_clip: [0.0; 4],
            rounded_clip_radii: [0.0; 4],
            mask: [0.0; 3],
        });
    }

    fn mask(&mut self, entry: Entry, x: i32, y: i32, even_odd: bool, color: [f32; 4]) {
        if entry.width == 0 || entry.height == 0 {
            return;
        }
        let (x, y) = (x as f32, y as f32);
        self.push(Instance {
            rect: [x, y, x + entry.width as f32, y + entry.height as f32],
            radii: [0.0; 4],
            transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            stroke: 0.0,
            kind: KIND_MASK,
            color,
            clip: [0.0; 4],
            rounded_clip: [0.0; 4],
            rounded_clip_radii: [0.0; 4],
            mask: [entry.x as f32, entry.y as f32, if even_odd { 1.0 } else { 0.0 }],
        });
    }

    /// Fills a path given in page pixels.
    fn path(&mut self, path: &BezPath, fill: Fill, color: [f32; 4]) {
        let polygons = masks::polygons(path);
        if let Some(rect) = masks::as_rect(&polygons) {
            self.rounded_rect(rect, [0.0; 4], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], color, None);
            return;
        }
        let Some(bounds) = masks::bounds(&polygons) else { return };
        let clip = self.clip().rect;
        if bounds[0] as f32 >= clip[2] || bounds[2] as f32 <= clip[0] || bounds[1] as f32 >= clip[3] || bounds[3] as f32 <= clip[1] {
            return;
        }
        let (width, height) = (bounds[2] - bounds[0], bounds[3] - bounds[1]);
        if width > MAX_MASK || height > MAX_MASK {
            self.warned.once(Unsupported::HugeMask);
            return;
        }
        let even_odd = fill == Fill::EvenOdd;
        let key = Key::Path { hash: masks::path_hash(&polygons, [bounds[0], bounds[1]]), width: width as u32, height: height as u32, even_odd };
        let entry = match self.masks.get(&key) {
            Some(entry) => entry,
            None => match self.masks.insert(key, &polygons, bounds, [0, 0]) {
                Some(entry) => entry,
                None => return,
            },
        };
        self.mask(entry, bounds[0], bounds[1], even_odd, color);
    }

    /// Narrows the clip by `shape` under `transform`.
    fn push_clip(&mut self, transform: Affine, shape: &impl Shape) {
        let mut clip = self.clip();
        let t = coeffs(transform);
        let to_page = |r: [f32; 4]| [r[0] * t[0] + t[4], r[1] * t[3] + t[5], r[2] * t[0] + t[4], r[3] * t[3] + t[5]];
        if !axis_aligned(&t) {
            self.warned.once(Unsupported::TransformedClip);
            let b = transform.transform_rect_bbox(shape.bounding_box());
            clip.rect = intersect(clip.rect, rect_of(b));
        } else if let Some(rect) = shape.as_rect() {
            clip.rect = intersect(clip.rect, to_page(rect_of(rect)));
        } else if let Some(rounded) = shape.as_rounded_rect() {
            let rect = to_page(rect_of(rounded.rect()));
            let radii = radii_of(&rounded).map(|r| r * t[0]);
            clip.rect = intersect(clip.rect, rect);
            if radii.iter().any(|r| *r > 0.0) {
                if clip.rounded.is_some() {
                    self.warned.once(Unsupported::NestedRoundedClip);
                } else {
                    clip.rounded = Some((rect, radii));
                }
            }
        } else {
            self.warned.once(Unsupported::PathClip);
            clip.rect = intersect(clip.rect, to_page(rect_of(shape.bounding_box())));
        }
        self.clips.push(clip);
    }
}

impl RenderContext for SceneBuilder<'_> {}

impl PaintScene for SceneBuilder<'_> {
    fn reset(&mut self) {
        self.out.clear();
        self.count = 0;
        self.clips.truncate(1);
    }

    fn push_layer(&mut self, _fill: Fill, blend: impl Into<BlendMode>, alpha: f32, transform: Affine, clip: &impl Shape, filter: Option<Arc<Filter>>, backdrop_filter: Option<Arc<Filter>>) {
        if alpha < 1.0 - f32::EPSILON || blend.into() != BlendMode::default() {
            self.warned.once(Unsupported::Layer);
        }
        if filter.is_some() || backdrop_filter.is_some() {
            self.warned.once(Unsupported::Filter);
        }
        self.push_clip(transform, clip);
    }

    fn push_clip_layer(&mut self, _fill: Fill, transform: Affine, clip: &impl Shape) {
        self.push_clip(transform, clip);
    }

    fn push_mask_layer(&mut self, _fill: Fill, _mode: MaskMode, _transform: Affine, _clip: &impl Shape) {
        self.warned.once(Unsupported::MaskLayer);
        let clip = self.clip();
        self.clips.push(clip);
    }

    fn pop_layer(&mut self) {
        if self.clips.len() > 1 {
            self.clips.pop();
        }
    }

    fn stroke<'a>(&mut self, style: &Stroke, transform: Affine, brush: impl Into<PaintRef<'a>>, _brush_transform: Option<Affine>, shape: &impl Shape, _anti_aliasing: AntiAliasing) {
        let Some(color) = self.color(brush.into(), 1.0) else { return };
        let width = style.width as f32;
        let rounded = shape.as_rect().map(|r| (rect_of(r), [0.0; 4])).or_else(|| shape.as_rounded_rect().map(|r| (rect_of(r.rect()), radii_of(&r))));
        if let Some((rect, radii)) = rounded {
            // Sharp corners need a miter join; round corners (radius at least half the width) any join.
            let sharp_ok = style.join == Join::Miter && radii.iter().all(|r| *r == 0.0);
            let round_ok = radii.iter().all(|r| *r >= width * 0.5);
            if style.dash_pattern.is_empty() && (sharp_ok || round_ok) {
                self.rounded_rect(rect, radii, coeffs(transform), color, Some(width));
                return;
            }
        }
        let outline = kurbo::stroke(shape.path_elements(0.1), style, &StrokeOpts::default(), 0.1);
        self.path(&(transform * outline), Fill::NonZero, color);
    }

    fn fill<'a>(&mut self, style: Fill, transform: Affine, brush: impl Into<PaintRef<'a>>, _brush_transform: Option<Affine>, shape: &impl Shape, _anti_aliasing: AntiAliasing) {
        let Some(color) = self.color(brush.into(), 1.0) else { return };
        if let Some(rect) = shape.as_rect() {
            self.rounded_rect(rect_of(rect), [0.0; 4], coeffs(transform), color, None);
        } else if let Some(rounded) = shape.as_rounded_rect() {
            self.rounded_rect(rect_of(rounded.rect()), radii_of(&rounded), coeffs(transform), color, None);
        } else {
            self.path(&(transform * shape.to_path(0.1)), style, color);
        }
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'s mut self,
        font: &'a FontData,
        font_size: f32,
        pixel_snap: GlyphPixelSnap,
        normalized_coords: &'a [NormalizedCoord],
        _embolden: Vec2,
        style: impl Into<StyleRef<'a>>,
        brush: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = Glyph> + Clone,
        _anti_aliasing: AntiAliasing,
    ) {
        if matches!(style.into(), StyleRef::Stroke(_)) {
            self.warned.once(Unsupported::GlyphStroke);
        }
        let Some(color) = self.color(brush.into(), brush_alpha) else { return };
        let t = coeffs(transform);
        let upright = axis_aligned(&t);
        // The CPU reference hints only under a uniform positive scale, and then at the scaled size.
        let hint = pixel_snap.hints() && upright && t[0] == t[3];
        let snap_y = upright && pixel_snap.snaps_baseline();
        let glyph_coeffs = glyph_transform.map(coeffs).unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut shape = [0u32; 10];
        for i in 0..4 {
            shape[i] = t[i].to_bits();
        }
        for i in 0..6 {
            shape[4 + i] = glyph_coeffs[i].to_bits();
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        normalized_coords.hash(&mut hasher);
        let coords = hasher.finish();
        let linear = Affine::new([t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, 0.0, 0.0]);

        for glyph in glyphs {
            // The pen position in page pixels, snapped like the CPU reference: quarters of a
            // pixel along the line, whole pixels across it.
            let x = t[0] * glyph.x + t[2] * glyph.y + t[4];
            let y = t[1] * glyph.x + t[3] * glyph.y + t[5];
            let x = if upright { (x * 4.0 + 0.5).floor() / 4.0 } else { x };
            let y = if snap_y { (y + 0.5).floor() } else { y };
            let (pen_x, pen_y) = (x.floor(), y.floor());
            let bin = [((x - pen_x) * 4.0) as u8, ((y - pen_y) * 4.0) as u8];
            let key = Key::Glyph { font: font.data.id(), index: font.index, glyph: glyph.id, size: font_size.to_bits(), coords, shape, bin, hint };
            let entry = match self.masks.get(&key) {
                Some(entry) => Some(entry),
                None => {
                    let (size, outline_transform) = if hint { (font_size * t[0], Affine::IDENTITY) } else { (font_size, linear) };
                    let fraction = Affine::translate((bin[0] as f64 * 0.25, bin[1] as f64 * 0.25));
                    let path = masks::glyph_path(font, glyph.id, size, normalized_coords, hint).map(|p| fraction * outline_transform * glyph_transform.unwrap_or_default() * p);
                    let polygons = path.as_ref().map(masks::polygons).unwrap_or_default();
                    match masks::bounds(&polygons) {
                        Some(bounds) => self.masks.insert(key, &polygons, bounds, [bounds[0], bounds[1]]),
                        // A glyph without an outline (a space): nothing to draw, nothing to cache.
                        None => None,
                    }
                }
            };
            if let Some(entry) = entry {
                self.mask(entry, pen_x as i32 + entry.off_x, pen_y as i32 + entry.off_y, false, color);
            }
        }
    }

    fn draw_box_shadow(&mut self, _transform: Affine, _box_shape: &NonUniformRoundedRect, _offset: Vec2, _spread: f64, _std_dev: f64, _color: Color, _kind: BoxShadowKind) {
        self.warned.once(Unsupported::Shadow);
    }
}
```

Add `pub(crate) mod scene;` to `painter/mod.rs`.

Known points where the real API may differ (adapt, keep behaviour): the exact module paths of `Filter`, `MaskMode`, `BoxShadowKind`, `NonUniformRoundedRect` inside `anyrender`; `Affine * BezPath`; `transform_rect_bbox`; `DynamicColor::to_alpha_color`; whether `PaintRef::Solid` holds the colour by value. The trait's method signatures must match `anyrender` 0.16 exactly (`$CARGO_HOME/registry/src/*/anyrender-0.16.0/src/lib.rs`).

- [ ] **Step 2: Tests**

Append to `scene.rs`:

```rust
#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::PageDesc;
    use crate::painter::INSTANCE_FLOATS;

    fn paint(html: &str) -> (Vec<Instance>, MaskCache) {
        let mut page = Page::new(PageDesc { width: 400, height: 300, scale: 1.0 });
        page.load_html(html);
        page.update(Duration::ZERO);
        let mut masks = MaskCache::new(1024);
        let (mut warned, mut out) = (Warned::default(), Vec::new());
        masks.begin_frame();
        let count = build(&mut page, &mut masks, &mut warned, &mut out);
        assert_eq!(out.len(), count as usize * INSTANCE_FLOATS);
        ((0..count as usize).map(|i| Instance::read(&out, i)).collect(), masks)
    }

    /// The instance's rectangle in page pixels (axis-aligned transforms only).
    fn page_rect(i: &Instance) -> [f32; 4] {
        let t = i.transform;
        [i.rect[0] * t[0] + t[4], i.rect[1] * t[3] + t[5], i.rect[2] * t[0] + t[4], i.rect[3] * t[3] + t[5]]
    }

    const BASE: &str = "<style>html,body{margin:0}div{position:absolute}</style>";

    #[test]
    fn a_coloured_box_is_one_fill_instance() {
        let (instances, _) = paint(&format!("{BASE}<div style='left:10px;top:20px;width:100px;height:50px;background:#f00'></div>"));
        let red: Vec<_> = instances.iter().filter(|i| i.color == [1.0, 0.0, 0.0, 1.0]).collect();
        assert_eq!(red.len(), 1);
        assert_eq!(red[0].kind, KIND_FILL);
        assert_eq!(page_rect(red[0]), [10.0, 20.0, 110.0, 70.0]);
        assert_eq!(red[0].radii, [0.0; 4]);
        assert_eq!(red[0].clip, [0.0, 0.0, 400.0, 300.0]);
        assert!(red[0].rounded_clip[2] < red[0].rounded_clip[0], "no rounded clip");
    }

    #[test]
    fn colours_are_premultiplied() {
        let (instances, _) = paint(&format!("{BASE}<div style='width:10px;height:10px;background:rgba(0,0,255,0.5)'></div>"));
        assert!(instances.iter().any(|i| i.color == [0.0, 0.0, 0.5, 0.5]));
    }

    #[test]
    fn border_radius_reaches_the_instance() {
        let (instances, _) = paint(&format!("{BASE}<div style='width:100px;height:50px;background:#0f0;border-radius:8px 0 16px 0'></div>"));
        let green = instances.iter().find(|i| i.color == [0.0, 1.0, 0.0, 1.0]).unwrap();
        assert_eq!(green.radii, [8.0, 0.0, 16.0, 0.0]);
    }

    #[test]
    fn a_uniform_border_is_one_stroke_instance() {
        let (instances, _) = paint(&format!("{BASE}<div style='left:10px;top:10px;width:100px;height:50px;border:4px solid #00f'></div>"));
        let blue: Vec<_> = instances.iter().filter(|i| i.color == [0.0, 0.0, 1.0, 1.0]).collect();
        assert_eq!(blue.len(), 1);
        assert_eq!(blue[0].kind, KIND_STROKE);
        assert_eq!(blue[0].stroke, 4.0);
        // The stroke is centred on the middle of the border: 2px inside the 108x58 border box.
        assert_eq!(page_rect(blue[0]), [12.0, 12.0, 116.0, 66.0]);
    }

    #[test]
    fn a_single_side_border_is_a_plain_rectangle() {
        let (instances, masks) = paint(&format!("{BASE}<div style='left:0;top:0;width:100px;height:50px;border-bottom:3px solid #f00'></div>"));
        let red: Vec<_> = instances.iter().filter(|i| i.color == [1.0, 0.0, 0.0, 1.0]).collect();
        assert_eq!(red.len(), 1);
        assert_eq!(red[0].kind, KIND_FILL);
        assert_eq!(page_rect(red[0]), [0.0, 50.0, 100.0, 53.0]);
        assert!(masks.segments.is_empty(), "no mask for a rectangle");
    }

    #[test]
    fn overflow_hidden_clips_the_children() {
        let (instances, _) = paint(&format!(
            "{BASE}<div style='left:20px;top:20px;width:100px;height:100px;overflow:hidden;border-radius:10px'>\
             <div style='left:0;top:0;width:300px;height:300px;background:#f00'></div></div>"
        ));
        let red = instances.iter().find(|i| i.color == [1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(red.clip, [20.0, 20.0, 120.0, 120.0]);
        assert_eq!(red.rounded_clip, [20.0, 20.0, 120.0, 120.0]);
        assert_eq!(red.rounded_clip_radii, [10.0; 4]);
    }

    #[test]
    fn what_is_outside_the_clip_is_not_emitted() {
        let (instances, _) = paint(&format!(
            "{BASE}<div style='left:0;top:0;width:50px;height:50px;overflow:hidden'>\
             <div style='left:0;top:0;width:10px;height:10px;background:#0f0'></div></div>"
        ));
        assert!(instances.iter().any(|i| i.color == [0.0, 1.0, 0.0, 1.0]));
        assert!(instances.iter().all(|i| i.clip[0] < i.clip[2] && i.clip[1] < i.clip[3]));
    }

    #[test]
    fn text_becomes_mask_instances_and_is_cached() {
        let html = format!("{BASE}<div style='left:10px;top:10px;color:#fff;font-size:20px'>Hi Hi</div>");
        let mut page = Page::new(PageDesc { width: 400, height: 300, scale: 1.0 });
        page.load_html(&html);
        page.update(Duration::ZERO);
        let mut masks = MaskCache::new(1024);
        let (mut warned, mut out) = (Warned::default(), Vec::new());

        masks.begin_frame();
        let count = build(&mut page, &mut masks, &mut warned, &mut out);
        let glyphs: Vec<_> = (0..count as usize).map(|i| Instance::read(&out, i)).filter(|i| i.kind == KIND_MASK).collect();
        // Four letters; the space has no outline.
        assert_eq!(glyphs.len(), 4);
        assert!(glyphs.iter().all(|g| g.color == [1.0, 1.0, 1.0, 1.0]));
        assert!(!masks.segments.is_empty());
        // "H" twice and "i" twice share their masks unless they sit at different sub-pixel positions.
        assert!(glyphs.iter().all(|g| g.rect[2] > g.rect[0] && g.rect[3] > g.rect[1]));
        assert!(glyphs.iter().all(|g| g.rect.iter().all(|v| v.fract() == 0.0)), "masks sit on whole pixels");

        // A second paint of the same page makes no new mask.
        masks.begin_frame();
        out.clear();
        let again = build(&mut page, &mut masks, &mut warned, &mut out);
        assert_eq!(again, count);
        assert!(masks.segments.is_empty());
    }

    #[test]
    fn scale_two_doubles_everything() {
        let mut page = Page::new(PageDesc { width: 400, height: 300, scale: 2.0 });
        page.load_html(&format!("{BASE}<div style='left:10px;top:20px;width:100px;height:50px;background:#f00'></div>"));
        page.update(Duration::ZERO);
        let mut masks = MaskCache::new(1024);
        let (mut warned, mut out) = (Warned::default(), Vec::new());
        masks.begin_frame();
        let count = build(&mut page, &mut masks, &mut warned, &mut out);
        let red = (0..count as usize).map(|i| Instance::read(&out, i)).find(|i| i.color == [1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(page_rect(&red), [20.0, 40.0, 220.0, 140.0]);
    }
}
```

- [ ] **Step 3: Run**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html --lib`
Expected: all pass. These tests state what Blitz emits (a stroke for a uniform border, a rectangle path for a one-side border, a clip layer for `overflow: hidden`). If Blitz emits something else for one of them, keep the test's intent (what ends up on screen: rectangle, colour, clip) and change only the expected instance form, quoting the Blitz source in the report. A test may be changed that way; it may not be deleted.

- [ ] **Step 4: Commit**

```bash
cargo fmt -p compushady-html
git add crates/compushady-html
git commit -m "compushady-html: paint commands become instances and masks"
```

---

### Task 5: The GPU side and `HtmlView`

**Files:**
- Create: `crates/compushady-html/src/painter/gpu.rs`
- Create: `crates/compushady-html/src/view.rs`
- Modify: `crates/compushady-html/src/painter/mod.rs` (add `pub(crate) mod gpu;`, remove the `#[allow(dead_code)]` attributes)
- Modify: `crates/compushady-html/src/lib.rs` (`mod view; pub use view::{DrawDesc, HtmlDesc, HtmlView};`)
- Create: `crates/compushady-html/tests/gpu_common/mod.rs`
- Create: `crates/compushady-html/tests/view.rs`

**Interfaces:**
- Consumes: `scene::build`, `MaskCache`, `INSTANCE_FLOATS`, `SEGMENT_FLOATS`, `Page`, `Page::revision`.
- Produces:
  - `HtmlDesc { width: u32, height: u32, scale: f32, white_scale: f32, atlas_size: u32 }` (`Default`: 1280, 720, 1.0, 1.0, 1024).
  - `DrawDesc { x: i32, y: i32, clear: Option<[f32; 4]> }` (`Default`).
  - `HtmlView::new(device: &compushady::Device, desc: HtmlDesc) -> crate::Result<HtmlView>`.
  - `HtmlView::draw(&mut self, list: &mut compushady::CommandList, target: &compushady::Texture, desc: DrawDesc) -> crate::Result<()>`: the list must not be inside a render pass; records buffer copies, the mask pass if there are new masks, and the page pass.
  - `HtmlView::render_to(&mut self, target: &compushady::Texture, desc: DrawDesc) -> crate::Result<()>`: own command list, submit, wait.
  - `impl Deref<Target = Page> for HtmlView` and `DerefMut`.

- [ ] **Step 1: Shaders, pipelines and buffers**

Create `crates/compushady-html/src/painter/gpu.rs`:

```rust
//! The GPU side: the mask atlas, the two pipelines, the buffers, and recording the passes.

use std::collections::HashMap;

use compushady::shaders;
use compushady::{
    BlendComponent, BlendFactor, BlendOp, BlendState, Buffer, BufferDesc, ColorTarget, ColorWrites,
    CommandList, CopyRegion, CullMode, Device, Format, HeapType, Load, Rasterizer, RasterizerDesc,
    RenderPassDesc, Texture, TextureDesc,
};

use super::masks::SEGMENT_FLOATS;
use super::INSTANCE_FLOATS;

/// The CPU writes a staging buffer that an earlier, still running frame may be copying from:
/// the staging buffers rotate, so that takes more frames in flight than there are buffers.
const RING: usize = 3;

const MASK_WGSL: &str = r#"
struct Push { atlas: vec2<f32>, pad: vec2<f32> }
var<immediate> push: Push;

struct Segment { points: vec4<f32>, extra: vec4<f32> }
@group(0) @binding(0) var<storage, read> segments: array<Segment>;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) index: u32,
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Varyings {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0));
    let s = segments[instance];
    // Everything to the right of the segment, up to the right edge of its mask.
    let low = vec2<f32>(floor(min(s.points.x, s.points.z)), floor(min(s.points.y, s.points.w)));
    let high = vec2<f32>(s.extra.x, ceil(max(s.points.y, s.points.w)));
    let p = mix(low, high, corners[vertex]);
    var out: Varyings;
    out.position = vec4<f32>(2.0 * p.x / push.atlas.x - 1.0, 1.0 - 2.0 * p.y / push.atlas.y, 0.0, 1.0);
    out.index = instance;
    return out;
}

fn g(t: f32) -> f32 {
    if (t <= 0.0) { return t; }
    if (t >= 1.0) { return 0.5; }
    return t - 0.5 * t * t;
}

// The same as `masks::contribution` on the CPU.
@fragment
fn ps(in: Varyings) -> @location(0) vec4<f32> {
    let s = segments[in.index];
    let pixel = floor(in.position.xy);
    let y0 = s.points.y;
    let y1 = s.points.w;
    let ya = max(min(y0, y1), pixel.y);
    let yb = min(max(y0, y1), pixel.y + 1.0);
    if (yb <= ya) { return vec4<f32>(0.0); }
    let slope = (s.points.z - s.points.x) / (y1 - y0);
    let ta = s.points.x + (ya - y0) * slope - pixel.x;
    let tb = s.points.x + (yb - y0) * slope - pixel.x;
    var share = clamp(1.0 - ta, 0.0, 1.0);
    if (abs(tb - ta) >= 0.0001) { share = (g(tb) - g(ta)) / (tb - ta); }
    return vec4<f32>((yb - ya) * share * sign(y1 - y0), 0.0, 0.0, 0.0);
}
"#;

const PAGE_WGSL: &str = r#"
struct Push {
    target_size: vec2<f32>,
    origin: vec2<f32>,
    // 1.0 when the target wants linear values (sRGB and float formats).
    linear: f32,
    white: f32,
    pad: vec2<f32>,
}
var<immediate> push: Push;

struct Instance {
    rect: vec4<f32>,
    radii: vec4<f32>,
    // a, b, c, d of the transform to page pixels.
    lin: vec4<f32>,
    // e, f, stroke width, kind.
    misc: vec4<f32>,
    color: vec4<f32>,
    clip: vec4<f32>,
    rclip: vec4<f32>,
    rclip_radii: vec4<f32>,
    // Atlas x, y, even-odd.
    mask: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> instances: array<Instance>;
@group(0) @binding(1) var atlas: texture_2d<f32>;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) index: u32,
}

// Pixels per unit of the instance's own space.
fn scale_of(i: Instance) -> f32 {
    return sqrt(abs(i.lin.x * i.lin.w - i.lin.y * i.lin.z));
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Varyings {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0));
    let i = instances[instance];
    // Room for the stroke and for one pixel of anti-aliasing; masks are exact.
    var grow = i.misc.z * 0.5 + 1.0 / max(scale_of(i), 0.000001);
    if (i.misc.w > 1.5) { grow = 0.0; }
    let local = mix(i.rect.xy - vec2<f32>(grow), i.rect.zw + vec2<f32>(grow), corners[vertex]);
    let page = vec2<f32>(i.lin.x * local.x + i.lin.z * local.y + i.misc.x, i.lin.y * local.x + i.lin.w * local.y + i.misc.y);
    let p = page + push.origin;
    var out: Varyings;
    out.position = vec4<f32>(2.0 * p.x / push.target_size.x - 1.0, 1.0 - 2.0 * p.y / push.target_size.y, 0.0, 1.0);
    out.local = local;
    out.index = instance;
    return out;
}

// Signed distance to a rounded rectangle centred on the origin; radii: top left, top right,
// bottom right, bottom left; y points down.
fn rounded(p: vec2<f32>, half_size: vec2<f32>, radii: vec4<f32>) -> f32 {
    let right = select(radii.x, radii.y, p.x > 0.0);
    let right_low = select(radii.w, radii.z, p.x > 0.0);
    let r = select(right, right_low, p.y > 0.0);
    let q = abs(p) - half_size + vec2<f32>(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - r;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

@fragment
fn ps(in: Varyings) -> @location(0) vec4<f32> {
    let i = instances[in.index];
    let page = in.position.xy - push.origin;
    var coverage = 1.0;
    if (i.misc.w > 1.5) {
        let texel = vec2<i32>(floor(page - i.rect.xy) + i.mask.xy);
        let acc = textureLoad(atlas, texel, 0).r;
        coverage = min(abs(acc), 1.0);
        if (i.mask.z > 0.5) { coverage = abs(acc - 2.0 * round(acc * 0.5)); }
    } else {
        let s = scale_of(i);
        let centre = (i.rect.xy + i.rect.zw) * 0.5;
        let half_size = (i.rect.zw - i.rect.xy) * 0.5;
        let p = in.local - centre;
        if (i.misc.w > 0.5) {
            let w = i.misc.z * 0.5;
            // A sharp corner stays sharp on the outside (miter join).
            let outer_radii = select(vec4<f32>(0.0), i.radii + vec4<f32>(w), i.radii > vec4<f32>(0.0));
            let outer = clamp(0.5 - rounded(p, half_size + vec2<f32>(w), outer_radii) * s, 0.0, 1.0);
            let inner = clamp(0.5 - rounded(p, half_size - vec2<f32>(w), max(i.radii - vec4<f32>(w), vec4<f32>(0.0))) * s, 0.0, 1.0);
            coverage = outer * (1.0 - inner);
        } else {
            coverage = clamp(0.5 - rounded(p, half_size, i.radii) * s, 0.0, 1.0);
        }
    }
    // The clip rectangle, by the area of the pixel inside it.
    let inside = clamp(min(page + vec2<f32>(0.5), i.clip.zw) - max(page - vec2<f32>(0.5), i.clip.xy), vec2<f32>(0.0), vec2<f32>(1.0));
    coverage = coverage * inside.x * inside.y;
    if (i.rclip.z > i.rclip.x) {
        let centre = (i.rclip.xy + i.rclip.zw) * 0.5;
        let half_size = (i.rclip.zw - i.rclip.xy) * 0.5;
        coverage = coverage * clamp(0.5 - rounded(page - centre, half_size, i.rclip_radii), 0.0, 1.0);
    }
    var color = i.color * coverage;
    if (push.linear > 0.5 && color.a > 0.0) {
        color = vec4<f32>(to_linear(color.rgb / color.a) * push.white * color.a, color.a);
    }
    return color;
}
"#;

pub(crate) struct Gpu {
    device: Device,
    mask_format: Format,
    atlas: Texture,
    atlas_size: u32,
    mask_pipeline: Rasterizer,
    page_pipelines: HashMap<Format, Rasterizer>,
    instances: Buffer,
    instance_staging: Vec<Buffer>,
    instance_capacity: usize,
    segments: Buffer,
    segment_staging: Vec<Buffer>,
    segment_capacity: usize,
    ring: usize,
    white_scale: f32,
}

fn buffers(device: &Device, floats: usize, count: usize) -> compushady::Result<(Buffer, Vec<Buffer>)> {
    let size = (floats * count * 4) as u64;
    let gpu = device.create_buffer(BufferDesc { size, stride: (floats * 4) as u32, ..Default::default() })?;
    let mut staging = Vec::new();
    for _ in 0..RING {
        staging.push(device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() })?);
    }
    Ok((gpu, staging))
}

fn mask_pipeline(device: &Device, format: Format, segments: &Buffer) -> compushady::Result<Rasterizer> {
    let add = BlendComponent { src: BlendFactor::One, dst: BlendFactor::One, op: BlendOp::Add };
    device.create_rasterizer(
        &shaders::wgsl(MASK_WGSL, "vs"),
        &shaders::wgsl(MASK_WGSL, "ps"),
        RasterizerDesc {
            rtv_formats: &[format],
            srv: &[segments],
            push_size: 16,
            blend: &[BlendState { color: add, alpha: add, write_mask: ColorWrites::ALL }],
            cull: CullMode::None,
            ..Default::default()
        },
    )
}

/// Whether the shader writes linear values to targets of this format; `None` when the format
/// is not one the painter draws to.
fn wants_linear(format: Format) -> Option<bool> {
    if format == Format::R8G8B8A8_UNORM || format == Format::B8G8R8A8_UNORM {
        Some(false)
    } else if format == Format::R8G8B8A8_UNORM_SRGB || format == Format::B8G8R8A8_UNORM_SRGB || format == Format::R16G16B16A16_FLOAT {
        Some(true)
    } else {
        None
    }
}

impl Gpu {
    pub(crate) fn new(device: &Device, atlas_size: u32, white_scale: f32) -> compushady::Result<Self> {
        let capabilities = device.capabilities();
        if !capabilities.rasterizer || !capabilities.push_constants {
            return Err(compushady::Error::Unsupported("compushady-html needs a rasterizer with push constants".into()));
        }
        let blendable = |format| {
            let caps = device.format_caps(format);
            caps.render && caps.blend
        };
        let mask_format = if blendable(Format::R16_FLOAT) {
            Format::R16_FLOAT
        } else if blendable(Format::R32_FLOAT) {
            Format::R32_FLOAT
        } else {
            return Err(compushady::Error::Unsupported("no float render target that blends, for the mask atlas".into()));
        };
        let atlas = device.create_texture(TextureDesc::d2(atlas_size, atlas_size, mask_format))?;
        let (instances, instance_staging) = buffers(device, INSTANCE_FLOATS, 256)?;
        let (segments, segment_staging) = buffers(device, SEGMENT_FLOATS, 4096)?;
        let mask_pipeline = mask_pipeline(device, mask_format, &segments)?;
        Ok(Self {
            device: device.clone(),
            mask_format,
            atlas,
            atlas_size,
            mask_pipeline,
            page_pipelines: HashMap::new(),
            instances,
            instance_staging,
            instance_capacity: 256,
            segments,
            segment_staging,
            segment_capacity: 4096,
            ring: 0,
            white_scale,
        })
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// The largest atlas side this device takes.
    pub(crate) fn max_atlas_size(&self) -> u32 {
        4096
    }

    /// A new, empty atlas of another size.
    pub(crate) fn resize_atlas(&mut self, size: u32) -> compushady::Result<()> {
        self.atlas = self.device.create_texture(TextureDesc::d2(size, size, self.mask_format))?;
        self.atlas_size = size;
        self.page_pipelines.clear();
        Ok(())
    }

    /// Stages the instances and the new segments of a repaint.
    pub(crate) fn upload(&mut self, instances: &[f32], segments: &[f32]) -> compushady::Result<()> {
        self.ring = (self.ring + 1) % RING;
        let needed = instances.len() / INSTANCE_FLOATS;
        if needed > self.instance_capacity {
            self.instance_capacity = needed.next_power_of_two();
            (self.instances, self.instance_staging) = buffers(&self.device, INSTANCE_FLOATS, self.instance_capacity)?;
            self.page_pipelines.clear();
        }
        let needed = segments.len() / SEGMENT_FLOATS;
        if needed > self.segment_capacity {
            self.segment_capacity = needed.next_power_of_two();
            (self.segments, self.segment_staging) = buffers(&self.device, SEGMENT_FLOATS, self.segment_capacity)?;
            self.mask_pipeline = mask_pipeline(&self.device, self.mask_format, &self.segments)?;
        }
        if !instances.is_empty() {
            self.instance_staging[self.ring].upload(bytemuck::cast_slice(instances), 0)?;
        }
        if !segments.is_empty() {
            self.segment_staging[self.ring].upload(bytemuck::cast_slice(segments), 0)?;
        }
        Ok(())
    }

    /// Makes the page pipeline for targets of `format`, once.
    fn ensure_page_pipeline(&mut self, format: Format) -> compushady::Result<()> {
        if !self.page_pipelines.contains_key(&format) {
            let over = BlendComponent { src: BlendFactor::One, dst: BlendFactor::OneMinusSrcAlpha, op: BlendOp::Add };
            let pipeline = self.device.create_rasterizer(
                &shaders::wgsl(PAGE_WGSL, "vs"),
                &shaders::wgsl(PAGE_WGSL, "ps"),
                RasterizerDesc {
                    rtv_formats: &[format],
                    srv: &[&self.instances, &self.atlas],
                    push_size: 32,
                    blend: &[BlendState { color: over, alpha: over, write_mask: ColorWrites::ALL }],
                    cull: CullMode::None,
                    ..Default::default()
                },
            )?;
            self.page_pipelines.insert(format, pipeline);
        }
        Ok(())
    }

    /// Records one frame. `staged` is what `upload` staged and has not been copied yet:
    /// `(instance floats, segment floats)`; `clear_atlas` empties the atlas before its pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList,
        target: &Texture,
        origin: [i32; 2],
        clear: Option<[f32; 4]>,
        instance_count: u32,
        staged: Option<(usize, usize)>,
        clear_atlas: bool,
    ) -> compushady::Result<()> {
        let info = target.info();
        let format = info.texture.as_ref().map(|t| t.format).ok_or_else(|| compushady::Error::Value("the target is not a texture".into()))?;
        let linear = wants_linear(format).ok_or_else(|| compushady::Error::Value(format!("compushady-html does not draw to {format:?}")))?;
        let (width, height) = (info.width() as f32, info.height() as f32);

        let mut segment_count = 0u32;
        if let Some((instance_floats, segment_floats)) = staged {
            if instance_floats > 0 {
                list.copy(&self.instance_staging[self.ring], &self.instances, &CopyRegion { size: (instance_floats * 4) as u64, ..Default::default() })?;
            }
            if segment_floats > 0 {
                list.copy(&self.segment_staging[self.ring], &self.segments, &CopyRegion { size: (segment_floats * 4) as u64, ..Default::default() })?;
            }
            segment_count = (segment_floats / SEGMENT_FLOATS) as u32;
        }

        if segment_count > 0 || clear_atlas {
            let load = if clear_atlas { Load::Clear([0.0; 4]) } else { Load::Load };
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &self.atlas, load, store: true, resolve: None }], depth: None })?;
            if segment_count > 0 {
                let size = self.atlas_size as f32;
                let push: [f32; 4] = [size, size, 0.0, 0.0];
                list.draw(&self.mask_pipeline, 6, segment_count, 0, 0, bytemuck::cast_slice(&push))?;
            }
            list.end_render()?;
        }

        let white = self.white_scale;
        self.ensure_page_pipeline(format)?;
        let pipeline = &self.page_pipelines[&format];
        let load = match clear {
            Some(color) => Load::Clear(color),
            None => Load::Load,
        };
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: target, load, store: true, resolve: None }], depth: None })?;
        if instance_count > 0 {
            let push: [f32; 8] = [width, height, origin[0] as f32, origin[1] as f32, if linear { 1.0 } else { 0.0 }, white, 0.0, 0.0];
            list.draw(pipeline, 6, instance_count, 0, 0, bytemuck::cast_slice(&push))?;
        }
        list.end_render()?;
        Ok(())
    }
}
```

Notes for the implementer, to settle against the real API before writing tests:
- Do not add or change anything in `crates/compushady` for this task.
- WGSL names: if `target_size` or `linear` clash with naga keywords, rename them in the shader only.
- The order of `srv` follows the order of the WGSL bindings per class: `instances` (binding 0) then `atlas` (binding 1).
- `max_atlas_size` returns 4096; if `Device::limits()` exposes a 2D texture limit, use `min(limit, 8192)` instead.

- [ ] **Step 2: `HtmlView`**

Create `crates/compushady-html/src/view.rs`:

```rust
//! `HtmlView`: a `Page` and the GPU painter that draws it into compushady textures.

use std::ops::{Deref, DerefMut};

use compushady::{CommandList, Device, Texture};

use crate::painter::gpu::Gpu;
use crate::painter::masks::MaskCache;
use crate::painter::{Warned, scene};
use crate::{Page, PageDesc, Result};

/// What an `HtmlView` is made with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtmlDesc {
    /// Size of the page in view pixels.
    pub width: u32,
    pub height: u32,
    /// View pixels per CSS pixel.
    pub scale: f32,
    /// Multiplier of the linear colour on `R16G16B16A16_FLOAT` and sRGB targets (HDR white).
    pub white_scale: f32,
    /// First side of the square mask atlas, in pixels. It grows when one frame needs more.
    pub atlas_size: u32,
}

impl Default for HtmlDesc {
    fn default() -> Self {
        Self { width: 1280, height: 720, scale: 1.0, white_scale: 1.0, atlas_size: 1024 }
    }
}

/// Where and how one `draw` puts the page on its target.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawDesc {
    /// Where the page's top left corner goes on the target, in pixels.
    pub x: i32,
    pub y: i32,
    /// Clear the target to this colour first; `None` draws over what is there.
    pub clear: Option<[f32; 4]>,
}

/// A page drawn by the GPU. It derefs to [`Page`] for the document, input and events.
pub struct HtmlView {
    page: Page,
    gpu: Gpu,
    masks: MaskCache,
    warned: Warned,
    instances: Vec<f32>,
    count: u32,
    /// The page revision the instances were built from.
    painted: Option<u64>,
    /// Instance and segment floats staged by the last repaint and not copied to the GPU yet.
    staged: Option<(usize, usize)>,
}

impl HtmlView {
    /// A view with an empty page. Fails when the device cannot run the painter.
    pub fn new(device: &Device, desc: HtmlDesc) -> Result<Self> {
        let page = Page::new(PageDesc { width: desc.width, height: desc.height, scale: desc.scale });
        let gpu = Gpu::new(device, desc.atlas_size, desc.white_scale)?;
        Ok(Self { page, gpu, masks: MaskCache::new(desc.atlas_size), warned: Warned::default(), instances: Vec::new(), count: 0, painted: None, staged: None })
    }

    /// Paints the page again; makes the atlas empty or larger when the masks do not fit.
    fn repaint(&mut self) -> Result<()> {
        let mut just_reset = false;
        loop {
            self.masks.begin_frame();
            self.instances.clear();
            self.count = scene::build(&mut self.page, &mut self.masks, &mut self.warned, &mut self.instances);
            if !self.masks.overflow {
                break;
            }
            // First make room by forgetting old masks; if an empty atlas is still too small, grow it.
            let mut size = self.masks.size();
            if just_reset {
                size *= 2;
                if size > self.gpu.max_atlas_size() {
                    return Err(compushady::Error::Value("the page needs more glyph and path masks than the largest atlas holds".into()).into());
                }
                self.gpu.resize_atlas(size)?;
            }
            self.masks.reset(size);
            just_reset = true;
        }
        self.gpu.upload(&self.instances, &self.masks.segments)?;
        self.staged = Some((self.instances.len(), self.masks.segments.len()));
        self.painted = Some(self.page.revision());
        Ok(())
    }

    /// Records the page into `list`, over `target`. Call `update` before; `list` must not be
    /// inside a render pass. With nothing changed since the last call this records the same
    /// draws again: no painting on the CPU, no buffer writes.
    ///
    /// `target` is a 2D render target in `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, one of their sRGB
    /// variants, or `R16G16B16A16_FLOAT`. The page is blended over it with premultiplied alpha.
    pub fn draw(&mut self, list: &mut CommandList, target: &Texture, desc: DrawDesc) -> Result<()> {
        // Nothing is laid out before the first update that reported a change.
        if self.page.revision() != 0 && self.painted != Some(self.page.revision()) {
            self.repaint()?;
        }
        let clear_atlas = self.masks.fresh;
        self.gpu.record(list, target, [desc.x, desc.y], desc.clear, self.count, self.staged.take(), clear_atlas)?;
        self.masks.fresh = false;
        Ok(())
    }

    /// Draws into `target` now: its own command list, submitted and waited for.
    pub fn render_to(&mut self, target: &Texture, desc: DrawDesc) -> Result<()> {
        let device = self.gpu.device().clone();
        let mut list = device.create_command_list()?;
        self.draw(&mut list, target, desc)?;
        device.submit(list)?.wait()?;
        Ok(())
    }
}

impl Deref for HtmlView {
    type Target = Page;

    fn deref(&self) -> &Page {
        &self.page
    }
}

impl DerefMut for HtmlView {
    fn deref_mut(&mut self) -> &mut Page {
        &mut self.page
    }
}
```

In `lib.rs`: `mod view;` and `pub use view::{DrawDesc, HtmlDesc, HtmlView};`. Add to the crate documentation at the top of `lib.rs` one paragraph: `HtmlView` draws a `Page` with the GPU; a command list that `draw` recorded into must be submitted, in order, since it carries the buffer copies and mask draws of that repaint.

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html` (and with `--features reference`).
Expected: everything still passes; no warnings; no `#[allow(dead_code)]` left in `painter/`.

- [ ] **Step 3: GPU test support and smoke tests**

Create `crates/compushady-html/tests/gpu_common/mod.rs`:

```rust
//! Shared by the GPU tests. They only run with COMPUSHADY_HTML_GPU=1 (never on the Windows
//! development machine: its GPU is in use).
#![allow(dead_code)]

use compushady::{BackendKind, BufferDesc, CopyRegion, Device, Format, HeapType, Texture, TextureDesc};

pub fn devices() -> Vec<Device> {
    if std::env::var("COMPUSHADY_HTML_GPU").as_deref() != Ok("1") {
        eprintln!("GPU tests skipped: set COMPUSHADY_HTML_GPU=1 to run them");
        return Vec::new();
    }
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let devices: Vec<Device> = BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::best(b).ok())
        .filter(|d| d.capabilities().rasterizer && d.capabilities().push_constants)
        .collect();
    assert!(!devices.is_empty(), "COMPUSHADY_HTML_GPU=1 but no usable device");
    devices
}

pub fn target(device: &Device, width: u32, height: u32) -> Texture {
    device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM)).unwrap()
}

/// The texture as tight RGBA8 rows, top to bottom.
pub fn read(device: &Device, texture: &Texture) -> Vec<u8> {
    let readback = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    texture.copy_to(&readback, &CopyRegion::default()).unwrap();
    readback.readback2d(texture.row_pitch(), texture.info().width(), texture.info().height(), 4).unwrap()
}

pub fn pixel(data: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

pub fn near(a: [u8; 4], b: [u8; 4], tolerance: u8) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= tolerance)
}
```

Create `crates/compushady-html/tests/view.rs`:

```rust
mod gpu_common;

use std::time::Duration;

use compushady::{ColorTarget, Load, RenderPassDesc};
use compushady_html::{DrawDesc, HtmlDesc, HtmlView};
use gpu_common::{devices, near, pixel, read, target};

const BASE: &str = "<style>html,body{margin:0}div{position:absolute}</style>";

fn view(device: &compushady::Device, width: u32, height: u32, html: &str) -> HtmlView {
    let mut view = HtmlView::new(device, HtmlDesc { width, height, ..Default::default() }).unwrap();
    view.load_html(html);
    assert!(view.update(Duration::ZERO));
    view
}

#[test]
fn a_box_is_drawn_where_css_puts_it() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(&device, 64, 64, &format!("{BASE}<div style='left:8px;top:16px;width:32px;height:24px;background:#f00'></div>"));
        let texture = target(&device, 64, 64);
        view.render_to(&texture, DrawDesc { clear: Some([0.0; 4]), ..Default::default() }).unwrap();
        let data = read(&device, &texture);
        assert_eq!(pixel(&data, 64, 20, 28), [255, 0, 0, 255], "{backend:?} inside");
        assert_eq!(pixel(&data, 64, 8, 16), [255, 0, 0, 255], "{backend:?} first pixel");
        assert_eq!(pixel(&data, 64, 39, 39), [255, 0, 0, 255], "{backend:?} last pixel");
        assert_eq!(pixel(&data, 64, 7, 16), [0, 0, 0, 0], "{backend:?} left of it");
        assert_eq!(pixel(&data, 64, 40, 39), [0, 0, 0, 0], "{backend:?} right of it");
        assert_eq!(pixel(&data, 64, 20, 40), [0, 0, 0, 0], "{backend:?} below it");
    }
}

#[test]
fn the_page_is_blended_over_what_the_target_holds() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(&device, 32, 32, &format!("{BASE}<div style='left:0;top:0;width:16px;height:32px;background:rgba(255,0,0,0.5)'></div>"));
        let texture = target(&device, 32, 32);
        // The application's own frame: opaque blue.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &texture, load: Load::Clear([0.0, 0.0, 1.0, 1.0]), store: true, resolve: None }], depth: None }).unwrap();
        list.end_render().unwrap();
        view.draw(&mut list, &texture, DrawDesc::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let data = read(&device, &texture);
        assert!(near(pixel(&data, 32, 8, 16), [128, 0, 128, 255], 2), "{backend:?} blended: {:?}", pixel(&data, 32, 8, 16));
        assert_eq!(pixel(&data, 32, 24, 16), [0, 0, 255, 255], "{backend:?} untouched");
    }
}

#[test]
fn the_offset_moves_the_page_on_the_target() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(&device, 16, 16, &format!("{BASE}<div style='left:0;top:0;width:16px;height:16px;background:#0f0'></div>"));
        let texture = target(&device, 64, 64);
        view.render_to(&texture, DrawDesc { x: 40, y: 8, clear: Some([0.0; 4]) }).unwrap();
        let data = read(&device, &texture);
        assert_eq!(pixel(&data, 64, 48, 16), [0, 255, 0, 255], "{backend:?}");
        assert_eq!(pixel(&data, 64, 39, 16), [0, 0, 0, 0], "{backend:?}");
        assert_eq!(pixel(&data, 64, 56, 16), [0, 0, 0, 0], "{backend:?}");
        assert_eq!(pixel(&data, 64, 48, 24), [0, 0, 0, 0], "{backend:?} clipped to the page");
    }
}

#[test]
fn text_is_drawn_and_a_change_repaints() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(&device, 128, 48, &format!("{BASE}<div id=v style='left:4px;top:4px;color:#fff;font-size:32px'>88</div>"));
        let texture = target(&device, 128, 48);
        let lit = |data: &[u8]| data.chunks(4).filter(|p| p[3] > 128).count();
        view.render_to(&texture, DrawDesc { clear: Some([0.0; 4]), ..Default::default() }).unwrap();
        let first = lit(&read(&device, &texture));
        assert!(first > 150, "{backend:?}: text covers pixels ({first})");

        // The same frame again: nothing staged, the same picture.
        view.render_to(&texture, DrawDesc { clear: Some([0.0; 4]), ..Default::default() }).unwrap();
        assert_eq!(lit(&read(&device, &texture)), first, "{backend:?}: redraw without change");

        let node = view.query("#v").unwrap().unwrap();
        view.set_text(node, "1").unwrap();
        assert!(view.update(Duration::from_millis(16)));
        view.render_to(&texture, DrawDesc { clear: Some([0.0; 4]), ..Default::default() }).unwrap();
        let second = lit(&read(&device, &texture));
        assert!(second > 20 && second < first, "{backend:?}: \"1\" covers less than \"88\" ({second} vs {first})");
    }
}

#[test]
fn many_glyphs_grow_the_atlas() {
    for device in devices() {
        let backend = device.backend();
        let mut view = HtmlView::new(&device, HtmlDesc { width: 512, height: 256, atlas_size: 64, ..Default::default() }).unwrap();
        view.load_html(&format!("{BASE}<div style='left:0;top:0;width:512px;color:#fff;font-size:40px'>ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz</div>"));
        assert!(view.update(Duration::ZERO));
        let texture = target(&device, 512, 256);
        view.render_to(&texture, DrawDesc { clear: Some([0.0; 4]), ..Default::default() }).unwrap();
        let lit = read(&device, &texture).chunks(4).filter(|p| p[3] > 128).count();
        assert!(lit > 3000, "{backend:?}: all the text is there after the atlas grew ({lit})");
    }
}
```

Run on Windows (compiles, and skips): `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html --test view`
Expected: 5 tests pass, each printing "GPU tests skipped".

- [ ] **Step 4: Commit, then run on Linux**

```bash
cargo fmt -p compushady-html
git add crates/compushady-html
git commit -m "compushady-html: HtmlView draws pages with the GPU"
git bundle create F:/cs-html-stage2.bundle HEAD
scp F:/cs-html-stage2.bundle roberto@192.168.173.111:/var/tmp/
ssh roberto@192.168.173.111 'set -e; cd /var/tmp/roberto-compushady-html/src && git fetch /var/tmp/cs-html-stage2.bundle HEAD && git checkout -q FETCH_HEAD && rustc --version && COMPUSHADY_HTML_GPU=1 flock ~/refcheck/.measure.lock cargo test -p compushady-html --test view -- --test-threads=1 --nocapture'
```

If `rustc --version` there is older than 1.96: stop and report NEEDS_CONTEXT (installing a toolchain on that machine is the user's call).

Expected: the 5 tests pass on Vulkan. Failures here are the first time the shaders run: fix the cause (shader, binding order, push layout, y direction), commit the fix as `compushady-html: <what was wrong>`, bundle and run again. Put every failure and its cause in the report.

- [ ] **Step 5: Run on macOS**

```bash
scp F:/cs-html-stage2.bundle roberta@192.168.173.5:/tmp/
ssh roberta@192.168.173.5 'set -e; cd ~/compushady-work/html/src && git fetch /tmp/cs-html-stage2.bundle HEAD && git checkout -q FETCH_HEAD && . ~/.cargo/env 2>/dev/null; rustc --version && COMPUSHADY_HTML_GPU=1 perl -e "alarm shift; exec @ARGV" 3000 cargo test -p compushady-html --test view -- --test-threads=1 --nocapture'
```
Expected: the 5 tests pass on Metal (and on wgpu, if it has push constants there).

---

### Task 6: Fidelity against the CPU reference

**Files:**
- Create: `crates/compushady-html/tests/fidelity.rs`
- Modify: `docs/superpowers/specs/2026-12-15-compushady-html-design.md` (status and what stage 2 settled)

**Interfaces:**
- Consumes: `HtmlView`, `Page::render_reference` (feature `reference`), `tests/gpu_common`.
- Produces: per-document comparison of the GPU painter with `vello_cpu`, within a per-pixel and a mean tolerance.

- [ ] **Step 1: Write the comparison**

Create `crates/compushady-html/tests/fidelity.rs`:

```rust
//! The GPU painter against the CPU reference renderer, document by document.
#![cfg(feature = "reference")]

mod gpu_common;

use std::time::Duration;

use compushady_html::{DrawDesc, HtmlDesc, HtmlView};
use gpu_common::{devices, read, target};

const BASE: &str = "<style>html,body{margin:0;background:#101820}div{position:absolute}</style>";
const SIZE: (u32, u32) = (256, 192);

struct Difference {
    max: u8,
    mean: f64,
    /// Pixels where a channel differs by more than 32.
    far: usize,
    worst: (u32, u32),
}

fn difference(a: &[u8], b: &[u8], width: u32) -> Difference {
    let (mut max, mut sum, mut far, mut worst) = (0u8, 0u64, 0usize, (0, 0));
    for (i, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        let d = pa.iter().zip(pb).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        sum += d as u64;
        if d > 32 {
            far += 1;
        }
        if d > max {
            max = d;
            worst = (i as u32 % width, i as u32 / width);
        }
    }
    Difference { max, mean: sum as f64 / (a.len() / 4) as f64, far, worst }
}

/// Draws `body` with both painters. `max` bounds any channel of any pixel, `mean` the average
/// difference, `far` the number of pixels allowed to be more than 32 away (edge pixels).
fn compare(name: &str, body: &str, scale: f32, max: u8, mean: f64, far: usize) {
    for device in devices() {
        let backend = device.backend();
        let mut view = HtmlView::new(&device, HtmlDesc { width: SIZE.0, height: SIZE.1, scale, ..Default::default() }).unwrap();
        view.load_html(&format!("{BASE}{body}"));
        assert!(view.update(Duration::ZERO));
        let reference = view.render_reference();
        let texture = target(&device, SIZE.0, SIZE.1);
        view.render_to(&texture, DrawDesc { clear: Some([0.0; 4]), ..Default::default() }).unwrap();
        let gpu = read(&device, &texture);
        let d = difference(&gpu, &reference, SIZE.0);
        println!("fidelity: {backend:?} {name}: max {} mean {:.3} far {} worst at {:?}", d.max, d.mean, d.far, d.worst);
        assert!(d.max <= max && d.mean <= mean && d.far <= far, "{backend:?} {name}: max {} (allowed {max}), mean {:.3} (allowed {mean}), far {} (allowed {far}), worst at {:?}", d.max, d.mean, d.far, d.worst);
    }
}

#[test]
fn rectangles() {
    compare(
        "rectangles",
        "<div style='left:10px;top:10px;width:100px;height:60px;background:#e04040'></div>\
         <div style='left:60.5px;top:40.25px;width:80.5px;height:50.5px;background:rgba(64,160,255,0.6)'></div>\
         <div style='left:150px;top:100px;width:90.75px;height:70.75px;background:#40c060'></div>",
        1.0, 3, 0.05, 0,
    );
}

#[test]
fn rounded_rectangles() {
    compare(
        "rounded",
        "<div style='left:10px;top:10px;width:100px;height:60px;background:#e04040;border-radius:12px'></div>\
         <div style='left:130px;top:10px;width:100px;height:60px;background:#40c060;border-radius:30px 4px 20px 0'></div>\
         <div style='left:10px;top:90px;width:80px;height:80px;background:rgba(255,255,255,0.7);border-radius:40px'></div>",
        1.0, 40, 0.15, 0,
    );
}

#[test]
fn borders() {
    compare(
        "borders",
        "<div style='left:10px;top:10px;width:100px;height:60px;border:4px solid #ffd040'></div>\
         <div style='left:130px;top:10px;width:90px;height:60px;border:3px solid #40c0ff;border-radius:14px'></div>\
         <div style='left:10px;top:100px;width:100px;height:50px;border-bottom:2px solid #fff;border-left:6px solid #e04040'></div>\
         <div style='left:130px;top:100px;width:90px;height:50px;border:5px solid;border-color:#e04040 #40c060 #40c0ff #ffd040'></div>",
        1.0, 48, 0.25, 0,
    );
}

#[test]
fn clips() {
    compare(
        "clips",
        "<div style='left:10px;top:10px;width:100px;height:80px;overflow:hidden'>\
           <div style='left:-20px;top:-20px;width:90px;height:90px;background:#e04040'></div>\
           <div style='left:50px;top:40px;width:120px;height:120px;background:#40c060'></div></div>\
         <div style='left:130px;top:10px;width:100px;height:100px;overflow:hidden;border-radius:24px;background:#203040'>\
           <div style='left:-10px;top:-10px;width:70px;height:70px;background:#40c0ff'></div>\
           <div style='left:50px;top:50px;width:80px;height:80px;background:#ffd040'></div></div>",
        1.0, 40, 0.15, 0,
    );
}

#[test]
fn paths() {
    // The CSS triangle, and an ellipse: neither is a rectangle or a round-cornered box.
    compare(
        "paths",
        "<div style='left:20px;top:20px;width:0;height:0;border-left:50px solid transparent;border-right:50px solid transparent;border-bottom:80px solid #e04040'></div>\
         <div style='left:140px;top:30px;width:100px;height:50px;background:#40c0ff;border-radius:50%'></div>\
         <div style='left:20px;top:120px;width:200px;height:40px;border:3px dashed #ffd040'></div>",
        1.0, 48, 0.3, 0,
    );
}

#[test]
fn text() {
    compare(
        "text",
        "<div style='left:8px;top:8px;color:#fff;font-size:32px'>Speed 312 km/h</div>\
         <div style='left:8px;top:60px;color:#40c0ff;font-size:14px'>The quick brown fox jumps over the lazy dog 0123456789</div>\
         <div style='left:8px;top:90px;color:#ffd040;font-size:11px;font-weight:bold'>ALT 10400 ft / HDG 271 / FUEL 62%</div>\
         <div style='left:8px;top:120px;color:#e04040;font-size:48px;font-style:italic'>Agy</div>",
        1.0, 96, 1.0, 60,
    );
}

#[test]
fn scale_two() {
    compare(
        "scale2",
        "<div style='left:5px;top:5px;width:50px;height:30px;background:#e04040;border-radius:6px;border:2px solid #fff'></div>\
         <div style='left:5px;top:45px;color:#fff;font-size:16px'>Scale 2.0</div>",
        2.0, 96, 0.6, 30,
    );
}
```

The tolerances are a first statement of "the same picture": `max` allows anti-aliased edge pixels to differ (shapes: the signed-distance edge against exact area coverage; text: hinting and sub-pixel placement), `mean` keeps the whole picture close, `far` bounds pixels that are plainly different.

- [ ] **Step 2: Compile on Windows, run on Linux**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html --features reference --test fidelity`
Expected: 7 tests pass, skipped.

```bash
cargo fmt -p compushady-html
git add crates/compushady-html
git commit -m "compushady-html: fidelity tests against the CPU reference"
git bundle create F:/cs-html-stage2.bundle HEAD
scp F:/cs-html-stage2.bundle roberto@192.168.173.111:/var/tmp/
ssh roberto@192.168.173.111 'set -e; cd /var/tmp/roberto-compushady-html/src && git fetch /var/tmp/cs-html-stage2.bundle HEAD && git checkout -q FETCH_HEAD && COMPUSHADY_HTML_GPU=1 flock ~/refcheck/.measure.lock cargo test -p compushady-html --features reference -- --test-threads=1 --nocapture --no-fail-fast 2>&1 | grep -E "^fidelity:|^test |panicked|test result"'
```

- [ ] **Step 3: Close the gaps**

For every failing document, find the cause from the `worst at` pixel and fix the painter, not the tolerance:
- a whole shape missing or displaced: scene builder (which `PaintScene` call Blitz made for it; see `blitz-paint-0.3.0-beta.7/src/render/`);
- edges off by one pixel or mirrored: clip-space conversion, `floor` against pixel centres in the shaders, mask origin;
- wrong colours: premultiplication, target format (`R8G8B8A8_UNORM` writes encoded values);
- glyphs displaced by a fraction of a pixel or of different weight: pen snapping and hinting in `draw_glyphs` against `anyrender_vello_cpu-0.20.0/src/scene.rs` (`GlyphOriginSnap`) and `glifo-0.6.0/src/glyph.rs`.

A tolerance may be raised only for anti-aliasing differences that remain after the geometry is right, and each change goes into the report with the measured `max`, `mean`, `far` before and after and one sentence of cause. A tolerance may not be raised to hide a displaced or missing shape. Commit each fix as `compushady-html: <what was wrong>`.

- [ ] **Step 4: macOS**

```bash
scp F:/cs-html-stage2.bundle roberta@192.168.173.5:/tmp/
ssh roberta@192.168.173.5 'set -e; cd ~/compushady-work/html/src && git fetch /tmp/cs-html-stage2.bundle HEAD && git checkout -q FETCH_HEAD && . ~/.cargo/env 2>/dev/null; COMPUSHADY_HTML_GPU=1 perl -e "alarm shift; exec @ARGV" 3000 cargo test -p compushady-html --features reference -- --test-threads=1 --nocapture --no-fail-fast 2>&1 | grep -E "^fidelity:|^test |panicked|test result"'
```
The reference uses the machine's system fonts, so both painters use the same fonts on each machine; the numbers differ between machines but the bounds hold on each.

- [ ] **Step 5: Record what stage 2 settled in the spec**

In `docs/superpowers/specs/2026-12-15-compushady-html-design.md`:
- change the status line to `Status: stages 1 and 2 implemented (headless page; GPU painter for rectangles, borders, clips, text and paths). Layers, gradients, shadows and images are not drawn yet.`;
- under "Mask atlas (GPU)", replace the eviction bullet with what was built: `The atlas only fills up: when a repaint does not fit, every mask is forgotten and the page is painted again into the empty atlas; if it still does not fit, the atlas doubles (up to 4096, then an error). Per-entry eviction and a separate area for paths that change every frame are later work.`;
- under "Public API", change the errors bullet to `Errors: compushady_html::Error; compushady's errors arrive as Error::Gpu.`;
- under "Instances", replace the sentence about push constants with `Every draw starts at instance 0, because SV_InstanceID differs between D3D12 and the other backends; push constants carry the target size, the page origin and the output encoding.`;
- under "Order of work", append to step 2 the table from Task 1's report (backend, format, result), with D3D12 and Quest marked "not verified".

```bash
git add docs/superpowers/specs/2026-12-15-compushady-html-design.md
git commit -m "compushady-html: spec updated with what the GPU painter settled"
```

- [ ] **Step 6: Final check on Windows**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -p compushady-html` and `... --features reference`
Expected: every headless test passes, GPU tests skip, no warnings from the crate. `git status --short` is clean.

---

## Not in this plan (next stages)

- Opacity layers and blend modes (intermediate textures), gradients (ramp texture), box shadows, images.
- Large masks: a border made of several colours on a large panel is one mask the size of the panel. Tiling or banding large paths, per-entry eviction, and a transient area for paths that change every frame.
- D3D12 and Quest verification of the painter and of float blending; the HUD example and its measurements (spec step 5).
- The C ABI library and the Python package (spec step 6).
