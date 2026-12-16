# compushady::html Stage 3 (clips, gradients, shadows, images, opacity) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `compushady::html` draws nested, path and rotated clips, CSS gradients, box shadows, images and opacity groups, so the HUD fixture is drawn complete.

**Architecture:** The instance buffer becomes a plain array of `vec4`: instances first, then variable-size *records* (clips, gradients, images, shadows) that instances point to. Clips are a linked chain of records multiplied into the coverage, so no clip needs a layer. Only opacity groups are layers: they live in two shared atlas textures (odd and even nesting depth), drawn in one pass per depth, and only when the page is repainted.

**Tech Stack:** Rust 1.96, compushady (WGSL through naga, DXC, SPIRV-Cross), Blitz `=0.3.0-beta.7`, anyrender 0.16, peniko 0.6, kurbo 0.13; `anyrender_vello_cpu` 0.20 as the test reference.

**Spec:** `docs/superpowers/specs/2026-12-15-compushady-html-design.md` (item 4 of its "Order of work"). Where this plan departs from the spec, see "Departures"; Task 6 updates the spec.

## Global Constraints

- Branch `html-stage3`, from `main` at `76f1ce2`. Paths below are relative to `crates/compushady/` unless they start with `docs/` or `crates/`.
- Change only `src/html/`, `tests/html_*.rs`, `tests/fixtures/html/`, the README's `html` row and the spec. Nothing else in compushady.
- NEVER run `cargo fmt`. Write new code by hand in the style of the file.
- NEVER create a GPU device on the Windows machine: its GPU is in use. Never set `COMPUSHADY_HTML_GPU` there. Tests there use `CARGO_TARGET_DIR=F:/cs-html-target` and `-j 3`.
- GPU tests run on Linux `roberto@192.168.173.111`, `/var/tmp/roberto-compushady-html/src`, under `flock ~/refcheck/.measure.lock`, and on the Mac `roberta@192.168.173.5`, `~/compushady-work/html/src`, with `perl -e "alarm shift; exec @ARGV" <secs> cmd` in place of `timeout`. No installs, no sudo, only those directories. Transfer with `git bundle create F:/cs-html-stage3.bundle HEAD`, scp, then `git fetch <bundle> HEAD && git checkout -q FETCH_HEAD`.
- Commits: short human subjects, no `Co-Authored-By`, no `Generated with`, no AI line. Never push.
- `html` stays off by default and off wasm32. No new dependency. The public API does not change in this stage.
- Every draw uses `first_vertex` 0 and `first_instance` 0 (`SV_InstanceID` differs between backends): ranges are chosen with a push constant. Push constants stay 32 bytes.
- A hand-computed expectation is not loosened without proof that it is wrong. Fidelity bounds in this plan are ceilings: measure, then tighten to a little above the worst of the five backend/machine pairs, and write the measured numbers in a comment.

**Commands used by every task**

Headless (Windows), called HEADLESS below:
`CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html-reference --lib html::`

GPU (Linux and Mac), called GPU below:
`COMPUSHADY_HTML_GPU=1 COMPUSHADY_TEST_DEBUG=1 cargo test -p compushady --features html-reference --test html_view --test html_fidelity -- --test-threads=1 --nocapture`
It must pass on Vulkan and wgpu (Linux) and on Metal, Vulkan and wgpu (Mac) without a validation message.

## Departures from the spec

| Spec | This plan | Why |
|---|---|---|
| Gradient colour from a ramp texture row | Stops are in the gradient's record, scanned per pixel | Exact, no texture, no cache, and an animated gradient uploads nothing extra. CSS gradients have few stops |
| A second rounded clip, or a path clip, opens a layer | Clips are a chain of records; path clips read a mask from the mask atlas | No extra pass. The spec's own coverage rule (no layers beyond the HUD's opacity groups) then holds, although the HUD's bars nest rounded clips |
| One texture and one pass per layer | All groups of one nesting depth share an atlas texture and a pass | The HUD's groups cost one pass, not one each, which matters on tile GPUs |
| Image atlas, or the image's own texture | Atlas only, up to `min(device limit, 8192)` | One set of bindings, so no draw is split. A larger image is not drawn, and logged |

Opacity groups are blended in sRGB-encoded space on every target and made linear when composited: one group texture serves targets of different formats. On sRGB and float targets, translucency *inside* a group therefore blends like a browser, outside it linearly.

Draws that overlap under an anti-aliased clip edge are each multiplied by the clip, where the reference clips them once as a group. This is already so for stage 2's single rounded clip, and shows only on edge pixels.

Still not drawn after this stage: blend modes, `mask`, `background-clip: text`, filters, backdrop filters, stroked text, synthetic bold.

## File structure

| File | Responsibility |
|---|---|
| `src/html/painter/mod.rs` (modify) | `Instance` (8 vec4), `Scene` (instances, records, surfaces), `Caches`, kinds, `Unsupported` |
| `src/html/painter/scene.rs` (modify) | Paint commands to instances; clip chain; layer stack |
| `src/html/painter/paints.rs` (create) | Gradient and image records from peniko brushes |
| `src/html/painter/shadows.rs` (create) | Shadow record from a CSS shadow |
| `src/html/painter/images.rs` (create) | CPU side of the image atlas |
| `src/html/painter/layers.rs` (create) | CPU side of one layer atlas |
| `src/html/painter/gpu.rs` (modify) | Shader, buffers, textures, passes |
| `src/html/view.rs` (modify) | Repaint loop over all atlases |
| `tests/html_fidelity.rs`, `tests/html_view.rs` (modify) | GPU tests |
| `tests/fixtures/html/checker.png` (create) | Test image |

---

### Task 1: Records buffer and the clip chain

**Files:**
- Modify: `src/html/painter/mod.rs`, `src/html/painter/scene.rs`, `src/html/painter/gpu.rs`, `src/html/view.rs`
- Test: unit tests in `scene.rs`; `tests/html_fidelity.rs`

**Interfaces:**
- Consumes: `MaskCache::{get, insert}`, `masks::{polygons, bounds, path_hash, as_rect}`.
- Produces:
  - `Scene { instances: Vec<f32>, records: Vec<f32> }`, `Scene::clear(&mut self)`, `Scene::count(&self) -> u32`, `Scene::record(&mut self, floats: &[f32]) -> f32` (where the record starts, in vec4s from the first record; 0 means none).
  - `scene::build(page: &mut Page, masks: &mut MaskCache, warned: &mut Warned, scene: &mut Scene)`.
  - `Instance { rect, radii, transform, stroke, kind, color, clip, mask: [f32; 4], paint: f32, clips: f32, extra: f32 }`, `INSTANCE_FLOATS = 32`.
  - `Gpu::upload(&mut self, scene: &Scene, segments: &[f32])`.
  - Shader: `data: array<vec4<f32>>`, `fn record(i: u32) -> vec4<f32>`, `fn mask_coverage(texel: vec2<i32>, even_odd: f32) -> f32`, `fn clip_chain(first: u32, page: vec2<f32>) -> f32`.

**Clip record** (three vec4s): `[type, next record or 0, atlas x, atlas y]`, the rectangle in page pixels, then the radii (type 0, rounded rectangle) or `[even-odd, 0, 0, 0]` (type 1, mask).

- [ ] **Step 1: Failing headless tests** (in `scene.rs` `tests`). The helper `paint` now returns `(Vec<Instance>, MaskCache, Scene)`; existing callers ignore the third.

```rust
    /// The clip records an instance points to: `(type, rect)` from the innermost outwards.
    fn chain(scene: &Scene, i: &Instance) -> Vec<(f32, [f32; 4])> {
        let mut out = Vec::new();
        let mut at = i.clips as usize;
        while at != 0 {
            let r = &scene.records[at * 4..at * 4 + 12];
            out.push((r[0], [r[4], r[5], r[6], r[7]]));
            at = r[1] as usize;
        }
        out
    }

    #[test]
    fn nested_rounded_clips_are_both_kept() {
        let (i, _, scene) = paint(&format!(
            "{BASE}<div style='left:10px;top:10px;width:100px;height:100px;overflow:hidden;border-radius:20px'>\
             <div style='left:20px;top:20px;width:60px;height:60px;overflow:hidden;border-radius:10px'>\
             <div style='left:0;top:0;width:60px;height:60px;background:#f00'></div></div></div>"
        ));
        let red = i.iter().find(|i| i.color == [1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(
            chain(&scene, red),
            [
                (0.0, [30.0, 30.0, 90.0, 90.0]),
                (0.0, [10.0, 10.0, 110.0, 110.0])
            ]
        );
    }

    #[test]
    fn a_path_clip_becomes_a_mask_record() {
        let (i, masks, scene) = paint(&format!(
            "{BASE}<div style='left:10px;top:10px;width:100px;height:80px;background:#f00;clip-path:polygon(50% 0, 100% 100%, 0 100%)'></div>"
        ));
        let red = i.iter().find(|i| i.color == [1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(chain(&scene, red), [(1.0, [10.0, 10.0, 110.0, 90.0])]);
        assert_eq!(masks.counts().1, 1, "the clip path is one path mask");
    }

    #[test]
    fn a_rotated_clip_is_a_mask_not_its_bounding_box() {
        let (i, _, scene) = paint(&format!(
            "{BASE}<div style='left:100px;top:100px;width:80px;height:80px;overflow:hidden;transform:rotate(45deg)'>\
             <div style='left:-50px;top:-50px;width:200px;height:200px;background:#f00'></div></div>"
        ));
        let red = i.iter().find(|i| i.color == [1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(chain(&scene, red)[0].0, 1.0);
    }

    #[test]
    fn what_a_mask_is_made_of_is_not_drawn() {
        for style in [
            "background:#f00;mask-image:linear-gradient(#000,#000)",
            "background:#f00;background-clip:text;color:#0f0;font-size:30px",
        ] {
            let (i, _, _) = paint(&format!(
                "{BASE}<div style='left:10px;top:10px;width:100px;height:80px;{style}'>A</div>"
            ));
            let fills = i.iter().filter(|i| i.kind == KIND_FILL);
            assert!(fills.clone().count() == 1, "{style}");
            assert!(
                fills.into_iter().all(|i| i.color == [1.0, 0.0, 0.0, 1.0]),
                "{style}: the box, unmasked"
            );
            let glyphs = i.iter().filter(|i| i.kind == KIND_MASK).count();
            assert_eq!(glyphs, 1, "{style}: the text once, not again as a mask");
        }
    }
```

- [ ] **Step 2: Run HEADLESS.** Expected: it does not compile (`Scene` and `clips` do not exist).

- [ ] **Step 3: `painter/mod.rs`: the new instance and `Scene`**

```rust
/// Floats per instance (eight `vec4<f32>` in the shader).
pub(crate) const INSTANCE_FLOATS: usize = 32;
```

In `Instance`, drop `rounded_clip` and `rounded_clip_radii`, and end the struct with:

```rust
    /// Top left of the mask in the atlas, 1.0 for the even-odd rule, and unused.
    pub mask: [f32; 4],
    /// Records (see `Scene::record`), 0 for none: what colours the instance (`color` then
    /// multiplies it), its innermost clip, and what its kind needs.
    pub paint: f32,
    pub clips: f32,
    pub extra: f32,
}
```

`write` ends with:

```rust
        out.extend_from_slice(&self.clip);
        out.extend_from_slice(&self.mask);
        out.extend_from_slice(&[self.paint, self.clips, self.extra, 0.0]);
```

`read` takes `clip: four(20)`, `mask: four(24)`, `paint: f[28]`, `clips: f[29]`, `extra: f[30]`.

```rust
/// A painted page: what goes to the GPU buffer, the instances first and then the records
/// they point to.
#[derive(Default)]
pub(crate) struct Scene {
    pub instances: Vec<f32>,
    pub records: Vec<f32>,
}

impl Scene {
    pub(crate) fn clear(&mut self) {
        self.instances.clear();
        self.records.clear();
    }

    pub(crate) fn count(&self) -> u32 {
        (self.instances.len() / INSTANCE_FLOATS) as u32
    }

    /// Appends a record of whole `vec4`s; returns where it starts, in `vec4`s. Never 0: that
    /// means "none".
    pub(crate) fn record(&mut self, floats: &[f32]) -> f32 {
        debug_assert!(!floats.is_empty() && floats.len() % 4 == 0);
        if self.records.is_empty() {
            self.records.extend_from_slice(&[0.0; 4]);
        }
        let at = self.records.len() / 4;
        self.records.extend_from_slice(floats);
        at as f32
    }
}
```

Remove `NestedRoundedClip`, `TransformedClip` and `PathClip` from `Unsupported` and from `ALL`.

- [ ] **Step 4: `scene.rs`: clips as a chain**

`Clip` becomes `{ rect: [f32; 4], chain: f32 }` (the page's has `chain: 0.0`). `SceneBuilder` holds `scene: &'a mut Scene` in place of `out` and `count`. `build` returns nothing. `push` ends with:

```rust
        instance.clip = clip.rect;
        instance.clips = clip.chain;
        instance.write(&mut self.scene.instances);
```

Split the mask lookup out of `path`, so clips use it too:

```rust
    /// The mask of `polygons`: where it is in the atlas, and its rectangle in page pixels.
    /// `None` when there is nothing to cover, it is too large, or the atlas is full.
    fn path_mask(
        &mut self,
        polygons: &[Vec<[f32; 2]>],
        even_odd: bool,
    ) -> Option<(Entry, [i32; 4])> {
        let bounds = masks::bounds(polygons)?;
        let (width, height) = (bounds[2] - bounds[0], bounds[3] - bounds[1]);
        if width > MAX_MASK || height > MAX_MASK {
            self.warned.once(Unsupported::HugeMask);
            return None;
        }
        let key = Key::Path {
            hash: masks::path_hash(polygons, [bounds[0], bounds[1]]),
            width: width as u32,
            height: height as u32,
            even_odd,
        };
        let entry = match self.masks.get(&key) {
            Some(entry) => entry,
            None => self.masks.insert(key, polygons, bounds, [0, 0])?,
        };
        Some((entry, bounds))
    }
```

`path` keeps its `as_rect` shortcut and its early return outside the clip, then calls `path_mask`.

```rust
    /// Narrows the clip by `shape` under `transform`.
    fn push_clip(&mut self, fill: Fill, transform: Affine, shape: &impl Shape) {
        let mut clip = self.clip();
        let t = coeffs(transform);
        let to_page = |r: [f32; 4]| {
            [
                r[0] * t[0] + t[4],
                r[1] * t[3] + t[5],
                r[2] * t[0] + t[4],
                r[3] * t[3] + t[5],
            ]
        };
        if axis_aligned(&t) {
            if let Some(rect) = shape.as_rect() {
                clip.rect = intersect(clip.rect, to_page(rect_of(rect)));
                self.clips.push(clip);
                return;
            }
            // Round corners stay circles only under a uniform scale.
            if let Some(rounded) = shape.as_rounded_rect().filter(|_| t[0] == t[3]) {
                let rect = to_page(rect_of(rounded.rect()));
                let radii = radii_of(&rounded).map(|r| r * t[0]);
                clip.rect = intersect(clip.rect, rect);
                let mut record = vec![0.0, clip.chain, 0.0, 0.0];
                record.extend_from_slice(&rect);
                record.extend_from_slice(&radii);
                clip.chain = self.scene.record(&record);
                self.clips.push(clip);
                return;
            }
        }
        let polygons = masks::polygons(&(transform * shape.to_path(tolerance(transform))));
        let even_odd = fill == Fill::EvenOdd;
        if let Some(rect) = masks::as_rect(&polygons) {
            clip.rect = intersect(clip.rect, rect);
        } else if let Some(b) = masks::bounds(&polygons) {
            let rect = b.map(|v| v as f32);
            clip.rect = intersect(clip.rect, rect);
            // Too large for a mask: its bounding box clips (logged by `path_mask`).
            if let Some((entry, _)) = self.path_mask(&polygons, even_odd) {
                let mut record = vec![1.0, clip.chain, entry.x as f32, entry.y as f32];
                record.extend_from_slice(&rect);
                record.extend_from_slice(&[if even_odd { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]);
                clip.chain = self.scene.record(&record);
            }
        } else {
            // No area: nothing shows.
            clip.rect = [0.0; 4];
        }
        self.clips.push(clip);
    }
```

`axis_aligned` only accepts positive scales, so `to_page` keeps the corners in order. `push_layer` and `push_clip_layer` pass their `fill`. 

Blitz draws a CSS mask after the content it masks, and the text of `background-clip: text` after the background, in a layer composed with `DestIn`. Neither may be painted over the page: the content then stays, unmasked. `push_mask_layer`, after its warning, calls `self.hide()`; `push_layer`, after its warnings, does so in place of `push_clip` when `blend.compose != Compose::SrcOver` (take `let blend: BlendMode = blend.into();` first):

```rust
    /// Starts a layer whose contents are not drawn.
    fn hide(&mut self) {
        self.clips.push(Clip {
            rect: [0.0; 4],
            chain: 0.0,
        });
    }
```

- [ ] **Step 5: `gpu.rs`: shader.** Replace the `Push` and `Instance` declarations and the first binding:

```wgsl
struct Push {
    target_size: vec2<f32>,
    origin: vec2<f32>,
    // 1.0 when the target wants linear values (sRGB and float formats).
    linear: f32,
    white: f32,
    // The first instance of this draw, and where the records start, in vec4s.
    base: u32,
    records: u32,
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
    // Atlas x, y, even-odd.
    mask: vec4<f32>,
    // Records: paint, innermost clip, extra.
    refs: vec4<f32>,
}
// Instances of eight vec4s, then the records.
@group(0) @binding(0) var<storage, read> data: array<vec4<f32>>;
@group(0) @binding(1) var atlas: texture_2d<f32>;

fn instance_at(index: u32) -> Instance {
    let at = index * 8u;
    return Instance(data[at], data[at + 1u], data[at + 2u], data[at + 3u],
        data[at + 4u], data[at + 5u], data[at + 6u], data[at + 7u]);
}

fn record(i: u32) -> vec4<f32> {
    return data[push.records + i];
}

fn mask_coverage(texel: vec2<i32>, even_odd: f32) -> f32 {
    let acc = textureLoad(atlas, texel, 0).r;
    if (even_odd > 0.5) { return abs(acc - 2.0 * round(acc * 0.5)); }
    return min(abs(acc), 1.0);
}

// The product of every clip of the chain: rounded rectangles and masks.
fn clip_chain(first: u32, page: vec2<f32>) -> f32 {
    var coverage = 1.0;
    var at = first;
    while (at != 0u) {
        let head = record(at);
        let rect = record(at + 1u);
        let more = record(at + 2u);
        if (head.x < 0.5) {
            let centre = (rect.xy + rect.zw) * 0.5;
            let half_size = (rect.zw - rect.xy) * 0.5;
            coverage = coverage * clamp(0.5 - rounded(page - centre, half_size, more), 0.0, 1.0);
        } else if (page.x < rect.x || page.y < rect.y || page.x >= rect.z || page.y >= rect.w) {
            coverage = 0.0;
        } else {
            coverage = coverage * mask_coverage(vec2<i32>(floor(page - rect.xy) + head.zw), more.x);
        }
        at = u32(head.y);
    }
    return coverage;
}
```

In `vs`: `let index = push.base + instance; let i = instance_at(index);` and `out.index = index;`. In `ps`: `let i = instance_at(in.index);`; the mask branch is `coverage = mask_coverage(texel, i.mask.z);`; the whole `rclip` block is replaced by:

```wgsl
    if (coverage > 0.0) { coverage = coverage * clip_chain(u32(i.refs.y), page); }
```

- [ ] **Step 6: `gpu.rs`: one buffer of `vec4`s.** Rename `instances`, `instance_staging`, `instance_capacity` to `data`, `data_staging`, `data_capacity`; the capacity counts `vec4`s, starts at `256 * INSTANCE_FLOATS / 4` (so the growth test still crosses it) and the buffers are made with `buffers(device, 4, capacity)`. `upload` starts with:

```rust
    pub(crate) fn upload(&mut self, scene: &Scene, segments: &[f32]) -> crate::Result<()> {
        let needed = (scene.instances.len() + scene.records.len()) / 4;
```

keeps the growth code as it is, and, after the ring advances, replaces the instance upload by:

```rust
        let staging = &self.data_staging[self.ring];
        if !scene.instances.is_empty() {
            staging.upload(bytemuck::cast_slice(&scene.instances), 0)?;
        }
        if !scene.records.is_empty() {
            let offset = (scene.instances.len() * 4) as u64;
            staging.upload(bytemuck::cast_slice(&scene.records), offset)?;
        }
        self.records = (scene.instances.len() / 4) as u32;
```

`records: u32` is a new field of `Gpu`, 0 at first. The last two push constants of the page draw become `f32::from_bits(0)` and `f32::from_bits(self.records)`.

- [ ] **Step 7: `view.rs`.** The field `instances: Vec<f32>` becomes `scene: Scene`; the failure path of `repaint` and `invalidate` call `self.scene.clear()`. In `paint_and_upload`, `masks.begin_frame()` moves *before* the loop and `self.scene.clear()` stays inside it: Task 4 repeats the loop for other atlases, and the segments of masks already in the cache must survive that (`masks.reset` clears them when the masks start over). `staged` is `(instances.len() + records.len(), segments.len())` and the count is `self.scene.count()`.

- [ ] **Step 8: Run HEADLESS.** First adapt the existing tests to the new types: in `composite` the rounded-clip assertion becomes `assert_eq!(i.clips, 0.0, "clips are not composited here")`; in `the_hud_paints` remove `NestedRoundedClip` from `skipped`. Expected: all pass, `the_shaders_compile` included.

- [ ] **Step 9: GPU test** (`tests/html_fidelity.rs`; also correct the comment in `paths`, whose dashes no longer have to avoid path clips)

```rust
#[test]
fn nested_and_path_clips() {
    compare(
        "nested clips",
        "<div style='left:10px;top:10px;width:100px;height:100px;overflow:hidden;border-radius:24px;background:#203040'>\
           <div style='left:10px;top:30px;width:120px;height:60px;overflow:hidden;border-radius:16px'>\
             <div style='left:0;top:0;width:120px;height:60px;background:#40c0ff'></div></div></div>\
         <div style='left:130px;top:10px;width:100px;height:80px;background:#e04040;clip-path:polygon(50% 0, 100% 100%, 0 100%)'></div>\
         <div style='left:150px;top:110px;width:60px;height:60px;overflow:hidden;transform:rotate(30deg)'>\
           <div style='left:-20px;top:-20px;width:120px;height:120px;background:#40c060'></div></div>\
         <div style='left:10px;top:125px;width:110px;height:50px;border:4px dashed #ffd040'></div>",
        1.0,
        56,
        0.2,
        60,
    );
}
```

Run GPU. Expected: all pass; the stage 2 documents stay within a level of their earlier maxima (rectangles 1, rounded 39, borders 49, clips 52, paths 11, text 2, scale2 54). Tighten the new bounds.

- [ ] **Step 10: Commit**

```bash
git add -A src/html tests && git commit -m "html: records buffer, clips as a chain (nested, path and rotated clips)"
```

---

### Task 2: Gradients

**Files:**
- Create: `src/html/painter/paints.rs`
- Modify: `src/html/painter/mod.rs`, `src/html/painter/scene.rs`, `src/html/painter/gpu.rs`
- Test: unit tests in `paints.rs` and `scene.rs`; `tests/html_fidelity.rs`

**Interfaces:**
- Consumes: `Scene::record`, shader `record()`, `Instance::paint`.
- Produces:
  - `paints::gradient(gradient: &Gradient, to_page: Affine) -> Option<GradientPaint>`, `enum GradientPaint { Solid(Color), Record(Vec<f32>) }`, `paints::inverse(to_page: Affine) -> Option<Affine>`, `paints::extend(extend: Extend) -> f32`.
  - `SceneBuilder::paint(&mut self, paint: PaintRef<'_>, alpha: f32, to_page: Affine) -> Option<Painted>` in place of `color`, with `struct Painted { color: [f32; 4], paint: f32 }` (Clone, Copy).
  - `rounded_rect`, `mask` and `path` take `Painted` in place of `color: [f32; 4]`.
  - Shader: `fn paint_at(at: u32, page: vec2<f32>) -> vec4<f32>` (premultiplied sRGB).

**Gradient record** (vec4s): `[a, b, c, d]`, `[e, f, type, extend]` (page pixels to gradient space; type 1 linear, 2 radial, 3 sweep; extend 0 pad, 1 repeat, 2 reflect), `[stop count, bias, scale, 0]`, then per stop `[offset, 0, 0, 0]` and its premultiplied sRGB colour. The parameter is `t = raw * scale + bias`, where `raw` is x (linear), the distance from the origin (radial) or the angle in turns (sweep).

- [ ] **Step 1: Failing tests** (`paints.rs`; `sample` mirrors the shader)

```rust
#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The shader's `gradient_at`, for tests.
    pub(crate) fn sample(r: &[f32], page: [f32; 2]) -> [f32; 4] {
        let x = r[0] * page[0] + r[2] * page[1] + r[4];
        let y = r[1] * page[0] + r[3] * page[1] + r[5];
        let raw = match r[6] as u32 {
            1 => x,
            2 => x.hypot(y),
            _ => (y.atan2(x) / std::f32::consts::TAU).rem_euclid(1.0),
        };
        let mut t = raw * r[10] + r[9];
        match r[7] as u32 {
            1 => t -= t.floor(),
            2 => t = 1.0 - (t.rem_euclid(2.0) - 1.0).abs(),
            _ => {}
        }
        let stop = |k: usize| (r[12 + k * 8], [0, 1, 2, 3].map(|c| r[16 + k * 8 + c]));
        let mut last = stop(0);
        if t < last.0 {
            return last.1;
        }
        for k in 1..r[8] as usize {
            let next = stop(k);
            if t < next.0 {
                let f = (t - last.0) / (next.0 - last.0).max(1e-7);
                return [0, 1, 2, 3].map(|c| last.1[c] + (next.1[c] - last.1[c]) * f);
            }
            last = next;
        }
        last.1
    }

    fn record(g: &Gradient, to_page: Affine) -> Vec<f32> {
        match gradient(g, to_page) {
            Some(GradientPaint::Record(r)) => r,
            _ => panic!("a gradient record"),
        }
    }

    fn near(a: [f32; 4], b: [f32; 4]) {
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3), "{a:?} {b:?}");
    }

    const RED: Color = Color::from_rgb8(255, 0, 0);
    const BLUE: Color = Color::from_rgb8(0, 0, 255);

    #[test]
    fn linear_is_interpolated_along_its_line_in_page_pixels() {
        let g = Gradient::new_linear((0.0, 0.0), (100.0, 0.0)).with_stops([RED, BLUE]);
        let r = record(&g, Affine::translate((10.0, 5.0)));
        near(sample(&r, [10.0, 50.0]), [1.0, 0.0, 0.0, 1.0]);
        near(sample(&r, [60.0, 0.0]), [0.5, 0.0, 0.5, 1.0]);
        near(sample(&r, [500.0, 0.0]), [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn colours_are_interpolated_premultiplied() {
        let g = Gradient::new_linear((0.0, 0.0), (1.0, 0.0))
            .with_stops([RED, Color::from_rgba8(0, 0, 255, 0)]);
        near(
            sample(&record(&g, Affine::IDENTITY), [0.5, 0.0]),
            [0.5, 0.0, 0.0, 0.5],
        );
    }

    #[test]
    fn repeat_and_reflect() {
        let g = Gradient::new_linear((0.0, 0.0), (10.0, 0.0)).with_stops([RED, BLUE]);
        let r = record(&g.clone().with_extend(Extend::Repeat), Affine::IDENTITY);
        near(sample(&r, [12.0, 0.0]), sample(&r, [2.0, 0.0]));
        let r = record(&g.with_extend(Extend::Reflect), Affine::IDENTITY);
        near(sample(&r, [12.0, 0.0]), sample(&r, [8.0, 0.0]));
    }

    #[test]
    fn radial_and_sweep() {
        // As Blitz makes them: unit gradients placed by the brush transform.
        let g = Gradient::new_radial((0.0, 0.0), 1.0).with_stops([RED, BLUE]);
        let to_page = Affine::translate((50.0, 50.0)) * Affine::scale_non_uniform(20.0, 10.0);
        let r = record(&g, to_page);
        near(sample(&r, [60.0, 50.0]), [0.5, 0.0, 0.5, 1.0]);
        near(sample(&r, [50.0, 55.0]), [0.5, 0.0, 0.5, 1.0]);
        let g = Gradient::new_sweep((0.0, 0.0), 0.0, std::f32::consts::TAU).with_stops([RED, BLUE]);
        let r = record(&g, Affine::IDENTITY);
        near(sample(&r, [0.0, 1.0]), [0.75, 0.0, 0.25, 1.0]);
        near(sample(&r, [-1.0, 0.0]), [0.5, 0.0, 0.5, 1.0]);
    }

    #[test]
    fn degenerate_gradients_are_their_first_stop_or_nothing() {
        let same = Gradient::new_linear((5.0, 5.0), (5.0, 5.0)).with_stops([RED, BLUE]);
        assert!(
            matches!(gradient(&same, Affine::IDENTITY), Some(GradientPaint::Solid(c)) if c == RED)
        );
        let empty = Gradient::new_linear((0.0, 0.0), (1.0, 0.0));
        assert!(gradient(&empty, Affine::IDENTITY).is_none());
        let flat = Gradient::new_linear((0.0, 0.0), (1.0, 0.0)).with_stops([RED, BLUE]);
        assert!(gradient(&flat, Affine::scale(0.0)).is_none());
    }
}
```

Run HEADLESS. Expected: it does not compile.

- [ ] **Step 2: `paints.rs`** (and `pub(crate) mod paints;` in `painter/mod.rs`)

```rust
//! Brushes turned into the records the page shader colours pixels from.

use kurbo::{Affine, Point};
use peniko::color::Srgb;
use peniko::{Color, Extend, Gradient, GradientKind};

pub(crate) enum GradientPaint {
    /// A gradient without a length: its first stop.
    Solid(Color),
    Record(Vec<f32>),
}

/// Page pixels to the brush's own space; `None` when the brush is squashed flat.
pub(crate) fn inverse(to_page: Affine) -> Option<Affine> {
    if to_page.determinant().abs() <= 1e-12 {
        return None;
    }
    let inverse = to_page.inverse();
    inverse.is_finite().then_some(inverse)
}

pub(crate) fn extend(extend: Extend) -> f32 {
    match extend {
        Extend::Pad => 0.0,
        Extend::Repeat => 1.0,
        Extend::Reflect => 2.0,
    }
}

/// `to_page` takes the gradient's space to page pixels. Blitz makes only sRGB gradients with
/// premultiplied interpolation, and radial ones with a single centre.
pub(crate) fn gradient(gradient: &Gradient, to_page: Affine) -> Option<GradientPaint> {
    let colour = |i: usize| gradient.stops[i].color.to_alpha_color::<Srgb>();
    if gradient.stops.is_empty() {
        return None;
    }
    let from_page = inverse(to_page)?;
    if gradient.stops.len() == 1 {
        return Some(GradientPaint::Solid(colour(0)));
    }
    let centred = |c: Point| Affine::translate((-c.x, -c.y));
    // To the space where the raw parameter is x, the distance or the angle; then
    // t = raw * scale + bias.
    let (kind, unit, bias, scale) = match gradient.kind {
        GradientKind::Linear(p) => {
            let d = p.end - p.start;
            let length = d.hypot2();
            if length < 1e-12 {
                return Some(GradientPaint::Solid(colour(0)));
            }
            let offset = -(p.start.x * d.x + p.start.y * d.y) / length;
            let unit = Affine::new([d.x / length, 0.0, d.y / length, 0.0, offset, 0.0]);
            (1.0, unit, 0.0, 1.0)
        }
        GradientKind::Radial(p) => {
            let length = p.end_radius - p.start_radius;
            if length.abs() < 1e-6 || (p.end_center - p.start_center).hypot() > 1e-6 {
                return Some(GradientPaint::Solid(colour(0)));
            }
            (
                2.0,
                centred(p.end_center),
                -p.start_radius / length,
                1.0 / length,
            )
        }
        GradientKind::Sweep(p) => {
            let angle = p.end_angle - p.start_angle;
            if angle < 1e-6 {
                return Some(GradientPaint::Solid(colour(0)));
            }
            (
                3.0,
                centred(p.center),
                -p.start_angle / angle,
                std::f32::consts::TAU / angle,
            )
        }
    };
    let m = (unit * from_page).as_coeffs().map(|c| c as f32);
    let mut record = vec![
        m[0],
        m[1],
        m[2],
        m[3],
        m[4],
        m[5],
        kind,
        extend(gradient.extend),
        gradient.stops.len() as f32,
        bias,
        scale,
        0.0,
    ];
    let mut last = f32::NEG_INFINITY;
    for (i, stop) in gradient.stops.iter().enumerate() {
        // CSS: a stop before the previous one is moved to it.
        last = last.max(stop.offset);
        let [r, g, b, a] = colour(i).components;
        record.extend_from_slice(&[last, 0.0, 0.0, 0.0, r * a, g * a, b * a, a]);
    }
    Some(GradientPaint::Record(record))
}
```

- [ ] **Step 3: `scene.rs`: `paint` in place of `color`**

```rust
/// What colours an instance: a premultiplied colour, times a record's when there is one.
#[derive(Clone, Copy)]
struct Painted {
    color: [f32; 4],
    paint: f32,
}
```

```rust
    /// `to_page` takes the brush's space to page pixels. `None` for what is not drawn.
    fn paint(&mut self, paint: PaintRef<'_>, alpha: f32, to_page: Affine) -> Option<Painted> {
        if alpha <= 0.0 {
            return None;
        }
        let color: Color = match paint {
            PaintRef::Solid(color) => color,
            PaintRef::Gradient(gradient) => match paints::gradient(gradient, to_page)? {
                GradientPaint::Solid(color) => color,
                GradientPaint::Record(record) => {
                    return Some(Painted {
                        color: [alpha; 4],
                        paint: self.scene.record(&record),
                    });
                }
            },
            _ => {
                self.warned.once(Unsupported::Image);
                return None;
            }
        };
        let [r, g, b, a] = color.components;
        let a = a * alpha;
        (a > 0.0).then_some(Painted {
            color: [r * a, g * a, b * a, a],
            paint: 0.0,
        })
    }
```

`fill` and `stroke` pass `transform * brush_transform.unwrap_or_default()`; `draw_glyphs` passes `transform`. `rounded_rect`, `mask` and `path` take `Painted` and set `color` and `paint` from it. Remove `Unsupported::Gradient`, also from `ALL`.

- [ ] **Step 4: Shader**

```wgsl
fn gradient_at(at: u32, kind: f32, extend: f32, p: vec2<f32>) -> vec4<f32> {
    let head = record(at + 2u);
    var raw = p.x;
    if (kind > 2.5) {
        raw = 0.0;
        if (p.x != 0.0 || p.y != 0.0) { raw = atan2(p.y, p.x) / 6.283185307; }
        if (raw < 0.0) { raw = raw + 1.0; }
    } else if (kind > 1.5) {
        raw = length(p);
    }
    var t = raw * head.z + head.y;
    if (extend > 1.5) {
        t = 1.0 - abs(t - 2.0 * floor(t * 0.5) - 1.0);
    } else if (extend > 0.5) {
        t = t - floor(t);
    }
    var last = record(at + 3u).x;
    var last_color = record(at + 4u);
    if (t < last) { return last_color; }
    let count = u32(head.x);
    for (var k = 1u; k < count; k = k + 1u) {
        let offset = record(at + 3u + k * 2u).x;
        let color = record(at + 4u + k * 2u);
        if (t < offset) { return mix(last_color, color, (t - last) / max(offset - last, 0.0000001)); }
        last = offset;
        last_color = color;
    }
    return last_color;
}

// The premultiplied colour a paint record gives a pixel of the page.
fn paint_at(at: u32, page: vec2<f32>) -> vec4<f32> {
    let m = record(at);
    let more = record(at + 1u);
    let p = vec2<f32>(m.x * page.x + m.z * page.y + more.x, m.y * page.x + m.w * page.y + more.y);
    return gradient_at(at, more.z, more.w, p);
}
```

In `ps`, `var color = i.color * coverage;` becomes:

```wgsl
    var source = i.color;
    let paint = u32(i.refs.x);
    if (paint != 0u) { source = source * paint_at(paint, page); }
    var color = source * coverage;
```

- [ ] **Step 5: Scene test, then HEADLESS**

```rust
    #[test]
    fn a_gradient_background_is_one_fill_with_a_paint() {
        let (i, _, scene) = paint(&format!(
            "{BASE}<div style='left:10px;top:20px;width:100px;height:40px;background:linear-gradient(90deg,#f00,#00f)'></div>"
        ));
        let bar = i.iter().find(|i| i.paint != 0.0).unwrap();
        assert_eq!(bar.kind, KIND_FILL);
        assert_eq!(page_rect(bar), [10.0, 20.0, 110.0, 60.0]);
        let r = &scene.records[bar.paint as usize * 4..];
        let middle = crate::html::painter::paints::tests::sample(r, [60.0, 30.0]);
        assert!(
            (middle[0] - 0.5).abs() < 0.01 && (middle[2] - 0.5).abs() < 0.01,
            "{middle:?}"
        );
    }
```

In `the_hud_paints` remove `Gradient` from `skipped` and from the last assertion. Expected: all pass.

- [ ] **Step 6: GPU test**

```rust
#[test]
fn gradients() {
    compare(
        "gradients",
        "<div style='left:10px;top:10px;width:110px;height:40px;background:linear-gradient(90deg,#2fd36b,#e8d44a,#e2533a)'></div>\
         <div style='left:130px;top:10px;width:110px;height:40px;background:linear-gradient(30deg,rgba(255,0,0,0.8),transparent 70%,#40c0ff)'></div>\
         <div style='left:10px;top:60px;width:110px;height:60px;background:radial-gradient(circle at 30% 40%,#fff,#e04040 50%,#203040)'></div>\
         <div style='left:130px;top:60px;width:110px;height:60px;background:conic-gradient(from 45deg,#e04040,#40c060,#40c0ff,#e04040)'></div>\
         <div style='left:10px;top:130px;width:110px;height:50px;background:repeating-linear-gradient(90deg,#ffd040 0,#ffd040 10px,#203040 20px)'></div>\
         <div style='left:130px;top:130px;width:110px;height:50px;border-radius:20px;background:linear-gradient(180deg,#fff,#203040)'></div>",
        1.0,
        56,
        0.6,
        80,
    );
}
```

Run GPU. The reference quantises gradients through a table, and the edges of the repeats are hard: pixels far off may lie only there and on the round corners. Print the worst pixels, confirm that, then tighten.

- [ ] **Step 7: Commit**

```bash
git add -A src/html tests && git commit -m "html: linear, radial and conic gradients"
```

---

### Task 3: Box shadows

**Files:**
- Create: `src/html/painter/shadows.rs`
- Modify: `src/html/painter/mod.rs`, `src/html/painter/scene.rs`, `src/html/painter/gpu.rs`
- Test: unit tests in `shadows.rs`; `tests/html_fidelity.rs`

**Interfaces:**
- Consumes: `Scene::record`, `SceneBuilder::paint`, `Instance::extra`.
- Produces: `KIND_SHADOW: f32 = 3.0`; `shadows::shadow(box_shape: &NonUniformRoundedRect, offset: Vec2, spread: f64, std_dev: f64, kind: BoxShadowKind) -> Option<Shadow>`, `struct Shadow { quad: [f32; 4], mode: f32, record: [f32; 24] }`. Modes: 0 outside the box only, 1 everywhere, 2 inside the box only. The mode goes in `Instance::mask[0]`, the record in `Instance::extra`.

**Shadow record** (vec4s, in the box's own space): shadow rect; shadow radii; `[w, h, exponent, r1]`; `[scale, 1 / sigma, shorter side, sigma]`; box rect; box radii. Sigma 0 means not blurred.

The blur is the closed form the reference uses (vello's blurred rounded rectangle), with the average radius of the corners, as the reference does. Without blur each corner keeps its radius.

- [ ] **Step 1: Failing tests** (`shadows.rs`; `coverage` mirrors the shader)

```rust
#[cfg(test)]
mod tests {
    use kurbo::{Rect, RoundedRect};

    use super::*;

    fn rounded(p: [f32; 2], half: [f32; 2], radii: [f32; 4]) -> f32 {
        let r = match (p[0] > 0.0, p[1] > 0.0) {
            (false, false) => radii[0],
            (true, false) => radii[1],
            (true, true) => radii[2],
            (false, true) => radii[3],
        };
        let q = [p[0].abs() - half[0] + r, p[1].abs() - half[1] + r];
        q[0].max(q[1]).min(0.0) + q[0].max(0.0).hypot(q[1].max(0.0)) - r
    }

    fn shape(p: [f32; 2], rect: &[f32], radii: &[f32]) -> f32 {
        let half = [(rect[2] - rect[0]) / 2.0, (rect[3] - rect[1]) / 2.0];
        let c = [p[0] - rect[0] - half[0], p[1] - rect[1] - half[1]];
        (0.5 - rounded(c, half, radii.try_into().unwrap())).clamp(0.0, 1.0)
    }

    /// The shader's shadow coverage at scale 1, for tests.
    fn coverage(s: &Shadow, p: [f32; 2]) -> f32 {
        let r = &s.record;
        let shadow = if r[15] > 0.0 {
            let (w, h, exponent, r1) = (r[8], r[9], r[10], r[11]);
            let x = (p[0] - (r[0] + r[2]) / 2.0).abs() - w / 2.0 + r1;
            let y = (p[1] - (r[1] + r[3]) / 2.0).abs() - h / 2.0 + r1;
            let (x1, y1) = (x.max(0.0), y.max(0.0));
            let d = (x1.powf(exponent) + y1.powf(exponent)).powf(1.0 / exponent)
                + x.max(y).min(0.0)
                - r1;
            r[12] * (erf(r[13] * (r[14] + d)) - erf(r[13] * d))
        } else {
            shape(p, &r[0..4], &r[4..8])
        };
        let inside = shape(p, &r[16..20], &r[20..24]);
        match s.mode as u32 {
            0 => shadow * (1.0 - inside),
            1 => shadow,
            _ => (1.0 - shadow) * inside,
        }
    }

    fn box_shape() -> NonUniformRoundedRect {
        RoundedRect::from_rect(Rect::new(20.0, 20.0, 80.0, 60.0), 8.0).into()
    }

    #[test]
    fn an_outer_shadow_fades_from_the_edge_and_is_not_under_the_box() {
        let s = shadow(&box_shape(), Vec2::ZERO, 0.0, 4.0, BoxShadowKind::Outset).unwrap();
        // One unit outside the edge of a Gaussian of 4: 0.40.
        assert!((coverage(&s, [50.0, 19.0]) - 0.4).abs() < 0.1);
        assert_eq!(coverage(&s, [50.0, 40.0]), 0.0);
        assert!(coverage(&s, [50.0, 7.5]) < 0.01);
        assert_eq!(s.quad, [8.0, 8.0, 92.0, 72.0]);
        let s = shadow(&box_shape(), Vec2::ZERO, 0.0, 4.0, BoxShadowKind::OutsetUnclipped).unwrap();
        assert!(coverage(&s, [50.0, 40.0]) > 0.97);
    }

    #[test]
    fn an_unblurred_shadow_is_the_spread_box() {
        let offset = Vec2::new(10.0, 0.0);
        let s = shadow(&box_shape(), offset, 2.0, 0.0, BoxShadowKind::Outset).unwrap();
        assert_eq!(coverage(&s, [85.0, 40.0]), 1.0);
        assert_eq!(coverage(&s, [95.0, 40.0]), 0.0);
        assert_eq!(coverage(&s, [50.0, 40.0]), 0.0);
    }

    #[test]
    fn an_inset_shadow_darkens_the_edges_only() {
        let s = shadow(&box_shape(), Vec2::ZERO, 0.0, 3.0, BoxShadowKind::Inset).unwrap();
        assert!(coverage(&s, [50.0, 21.0]) > 0.3);
        assert!(coverage(&s, [50.0, 40.0]) < 0.01);
        assert_eq!(coverage(&s, [50.0, 10.0]), 0.0);
        // A spread that closes the hole fills the box.
        let s = shadow(&box_shape(), Vec2::ZERO, 50.0, 3.0, BoxShadowKind::Inset).unwrap();
        assert_eq!(coverage(&s, [50.0, 40.0]), 1.0);
    }

    #[test]
    fn a_shadow_shrunk_to_nothing_is_not_drawn() {
        assert!(shadow(&box_shape(), Vec2::ZERO, -50.0, 3.0, BoxShadowKind::Outset).is_none());
    }
}
```

Run HEADLESS. Expected: it does not compile.

- [ ] **Step 2: `shadows.rs`** (and `pub(crate) mod shadows;` and `KIND_SHADOW` in `painter/mod.rs`)

```rust
//! CSS box shadows as the record the page shader evaluates: a blurred rounded rectangle in
//! closed form, as vello computes it.

use anyrender::{BoxShadowKind, NonUniformRoundedRect};
use kurbo::{Rect, Vec2};

pub(crate) struct Shadow {
    /// What to cover, in the box's space.
    pub quad: [f32; 4],
    /// 0: outside the box only, 1: everywhere, 2: inside the box only.
    pub mode: f32,
    pub record: [f32; 24],
}

/// vello's approximation of the error function.
fn erf(x: f32) -> f32 {
    let x = x.clamp(-10.0, 10.0) * std::f32::consts::FRAC_2_SQRT_PI;
    let xx = x * x;
    let x = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    x / (1.0 + x * x).sqrt()
}

fn floats(r: Rect) -> [f32; 4] {
    [r.x0 as f32, r.y0 as f32, r.x1 as f32, r.y1 as f32]
}

/// One radius per corner (an elliptical corner takes the mean of its two), at most half the
/// shorter side.
fn corners(shape: &NonUniformRoundedRect) -> [f32; 4] {
    let most = (shape.rect.width().min(shape.rect.height()) / 2.0).max(0.0);
    let r = &shape.radii;
    [r.top_left, r.top_right, r.bottom_right, r.bottom_left].map(|r| {
        if r.x <= 0.0 || r.y <= 0.0 {
            0.0
        } else {
            ((r.x + r.y) / 2.0).min(most) as f32
        }
    })
}

pub(crate) fn shadow(
    box_shape: &NonUniformRoundedRect,
    offset: Vec2,
    spread: f64,
    std_dev: f64,
    kind: BoxShadowKind,
) -> Option<Shadow> {
    let inset = kind == BoxShadowKind::Inset;
    let sigma = std_dev.max(0.0);
    let mut shape = box_shape.spread(if inset { -spread } else { spread });
    shape.rect = shape.rect + offset;
    let quad = if inset {
        box_shape.rect
    } else {
        // Beyond three standard deviations nothing is left to see.
        shape.rect.inflate(3.0 * sigma, 3.0 * sigma)
    };
    let mut record = [0.0f32; 24];
    record[0..4].copy_from_slice(&floats(shape.rect));
    record[4..8].copy_from_slice(&corners(&shape));
    record[16..20].copy_from_slice(&floats(box_shape.rect));
    record[20..24].copy_from_slice(&corners(box_shape));
    let (width, height) = (shape.rect.width() as f32, shape.rect.height() as f32);
    if width <= 0.0 || height <= 0.0 {
        if !inset {
            return None;
        }
        // No hole is left: an unblurred one of no size, far away.
        record[0..8].copy_from_slice(&[-1e6, -1e6, -1e6, -1e6, 0.0, 0.0, 0.0, 0.0]);
    } else if sigma > 0.0 {
        let sigma = sigma as f32;
        let short = width.min(height);
        let radius = (shape.average_radius() as f32).min(0.5 * short);
        let r0 = radius.hypot(sigma * 1.15).min(0.5 * short);
        let r1 = radius.hypot(sigma * 2.0).min(0.5 * short);
        let gauss = |side: f32| (-(0.5 * side / sigma).powi(2)).exp();
        // Pulls the long side in.
        let delta = 1.25 * sigma * (gauss(width) - gauss(height));
        let (w, h) = (width + delta.min(0.0), height - delta.max(0.0));
        let scale = 0.5 * erf(0.5 * (w.max(h) - 0.5 * radius) / sigma);
        record[8..16].copy_from_slice(&[
            w,
            h,
            2.0 * r1 / r0,
            r1,
            scale,
            1.0 / sigma,
            short,
            sigma,
        ]);
    }
    Some(Shadow {
        quad: floats(quad),
        mode: match kind {
            BoxShadowKind::Outset => 0.0,
            BoxShadowKind::OutsetUnclipped => 1.0,
            BoxShadowKind::Inset => 2.0,
        },
        record,
    })
}
```

- [ ] **Step 3: `scene.rs`** (keep the parameter order of the trait)

```rust
    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        box_shape: &NonUniformRoundedRect,
        offset: Vec2,
        spread: f64,
        std_dev: f64,
        color: Color,
        kind: BoxShadowKind,
    ) {
        let Some(shadow) = shadows::shadow(box_shape, offset, spread, std_dev, kind) else {
            return;
        };
        let Some(painted) = self.paint(PaintRef::Solid(color), 1.0, transform) else {
            return;
        };
        let extra = self.scene.record(&shadow.record);
        self.push(Instance {
            rect: shadow.quad,
            radii: [0.0; 4],
            transform: coeffs(transform),
            stroke: 0.0,
            kind: KIND_SHADOW,
            color: painted.color,
            clip: [0.0; 4],
            mask: [shadow.mode, 0.0, 0.0, 0.0],
            paint: 0.0,
            clips: 0.0,
            extra,
        });
    }
```

Remove `Unsupported::Shadow`, also from `ALL`.

- [ ] **Step 4: Shader**

```wgsl
fn erf7(v: f32) -> f32 {
    let x = clamp(v, -10.0, 10.0) * 1.1283791671;
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return y / sqrt(1.0 + y * y);
}

fn shape_coverage(p: vec2<f32>, rect: vec4<f32>, radii: vec4<f32>, scale: f32) -> f32 {
    let centre = (rect.xy + rect.zw) * 0.5;
    return clamp(0.5 - rounded(p - centre, (rect.zw - rect.xy) * 0.5, radii) * scale, 0.0, 1.0);
}

fn shadow_coverage(at: u32, mode: f32, p: vec2<f32>, scale: f32) -> f32 {
    let rect = record(at);
    let a = record(at + 2u);
    let b = record(at + 3u);
    var shadow = 0.0;
    if (b.w > 0.0) {
        let q = abs(p - (rect.xy + rect.zw) * 0.5) - a.xy * 0.5 + vec2<f32>(a.w);
        let o = max(q, vec2<f32>(0.0));
        // The p-norm, by its larger part: `pow` of a small base underflows.
        let big = max(o.x, o.y);
        var d = min(max(q.x, q.y), 0.0) - a.w;
        if (big > 0.0) { d = d + big * pow(1.0 + pow(min(o.x, o.y) / big, a.z), 1.0 / a.z); }
        shadow = b.x * (erf7(b.y * (b.z + d)) - erf7(b.y * d));
    } else {
        shadow = shape_coverage(p, rect, record(at + 1u), scale);
    }
    let inside = shape_coverage(p, record(at + 4u), record(at + 5u), scale);
    if (mode > 1.5) { return (1.0 - shadow) * inside; }
    if (mode > 0.5) { return shadow; }
    return shadow * (1.0 - inside);
}
```

In `ps` the kinds become:

```wgsl
    if (i.misc.w > 2.5) {
        coverage = shadow_coverage(u32(i.refs.z), i.mask.x, in.local, scale_of(i));
    } else if (i.misc.w > 1.5) {
```

and in `vs` only masks are exact: `if (i.misc.w > 1.5 && i.misc.w < 2.5) { grow = 0.0; }`.

- [ ] **Step 5: Run HEADLESS.** Expected: all pass.

- [ ] **Step 6: GPU test**

```rust
#[test]
fn shadows() {
    compare(
        "shadows",
        "<div style='left:20px;top:20px;width:80px;height:50px;background:#e8e8e8;border-radius:8px;box-shadow:0 4px 12px rgba(0,0,0,0.8)'></div>\
         <div style='left:140px;top:20px;width:80px;height:50px;background:rgba(64,192,255,0.4);box-shadow:6px 6px 10px 2px #ffd040'></div>\
         <div style='left:20px;top:110px;width:80px;height:50px;background:#40c060;border-radius:12px;box-shadow:inset 0 0 14px #000'></div>\
         <div style='left:140px;top:110px;width:80px;height:50px;background:#203040;border-radius:10px;box-shadow:0 0 0 4px #e04040, inset 3px 3px 0 #fff'></div>",
        1.0,
        56,
        0.4,
        80,
    );
}
```

Run GPU. Blurred parts must agree to about 2 levels: check that any pixel more than 8 off lies on a round corner or on the edge of an unblurred shadow, then tighten.

- [ ] **Step 7: Commit**

```bash
git add -A src/html tests && git commit -m "html: box shadows"
```

---

### Task 4: Images

**Files:**
- Create: `src/html/painter/images.rs`, `tests/fixtures/html/checker.png`
- Modify: `src/html/painter/mod.rs`, `paints.rs`, `scene.rs`, `gpu.rs` (same directory), `src/html/view.rs`
- Test: unit tests in `images.rs`, `scene.rs`, `view.rs`; `tests/html_fidelity.rs`, `tests/html_view.rs`

**Interfaces:**
- Consumes: `Shelves`, `Scene::record`, `paints::{inverse, extend}`, shader `paint_at`.
- Produces:
  - `ImageCache::new()` (size 1: nothing is allocated until an image is used), `size() -> u32`, `begin_frame()`, `reset(size: u32)`, `get_or_insert(&mut self, image: &ImageData) -> Option<ImageEntry>`, fields `overflow: bool`, `full: bool`, `uploads: Vec<ImageUpload>`.
  - `struct ImageEntry { x: u32, y: u32, width: u32, height: u32 }`, `struct ImageUpload { entry: ImageEntry, pixels: Vec<u8> }` (premultiplied RGBA8, tight rows).
  - `paints::image(entry: ImageEntry, sampler: &ImageSampler, to_page: Affine) -> Option<Vec<f32>>`.
  - `struct Caches { masks: MaskCache, images: ImageCache }` in `painter/mod.rs` with `Caches::new(atlas_size: u32)`; `scene::build(page, caches: &mut Caches, warned, scene)`; `SceneBuilder` and `Pending` hold `caches` in place of `masks`.
  - `Gpu::resize_images(&mut self, size: u32)`, `Gpu::max_texture_size(&self) -> u32` (renamed from `max_atlas_size`), `Gpu::upload(&mut self, scene: &Scene, segments: &[f32], images: &[ImageUpload])`.
  - `view::next_size(size: u32, max: u32, was_reset: bool) -> Option<u32>`.

**Image record** (vec4s): `[a, b, c, d]`, `[e, f, 4, 0]` (page pixels to image pixels), `[atlas x, atlas y, width, height]`, `[x extend, y extend, 1 for bilinear, 0]`.

- [ ] **Step 1: The fixture** (8 x 8, 2-pixel checks, one colour translucent). Run from `crates/compushady`:

```bash
python - <<'PY'
import struct, zlib
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
rows = b""
for y in range(8):
    rows += b"\0"
    for x in range(8):
        rows += bytes([255, 64, 32, 255] if (x // 2 + y // 2) % 2 else [32, 128, 255, 128])
open("tests/fixtures/html/checker.png", "wb").write(
    b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 6, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(rows))
    + chunk(b"IEND", b""))
PY
```

- [ ] **Step 2: Failing tests** (`images.rs`)

```rust
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use peniko::Blob;

    use super::*;

    fn image(width: u32, height: u32, pixel: [u8; 4]) -> ImageData {
        ImageData {
            data: Blob::new(Arc::new(pixel.repeat((width * height) as usize))),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::Alpha,
            width,
            height,
        }
    }

    #[test]
    fn an_image_is_uploaded_once_premultiplied() {
        let mut cache = ImageCache::new();
        cache.reset(64);
        let i = image(2, 2, [100, 150, 200, 128]);
        let entry = cache.get_or_insert(&i).unwrap();
        assert_eq!(cache.get_or_insert(&i), Some(entry));
        assert_eq!(cache.uploads.len(), 1);
        assert_eq!(&cache.uploads[0].pixels[..4], &[50, 75, 100, 128]);
        cache.begin_frame();
        assert_eq!(cache.get_or_insert(&i), Some(entry));
        assert!(cache.uploads.is_empty(), "it is in the atlas already");
    }

    #[test]
    fn an_image_that_does_not_fit_overflows_until_the_atlas_is_full_size() {
        let mut cache = ImageCache::new();
        let i = image(40, 40, [255; 4]);
        assert!(cache.get_or_insert(&i).is_none() && cache.overflow);
        cache.reset(32);
        cache.full = true;
        assert!(cache.get_or_insert(&i).is_none());
        assert!(!cache.overflow, "growing will not help");
    }

    #[test]
    fn short_data_is_refused() {
        let mut cache = ImageCache::new();
        cache.reset(64);
        let mut i = image(4, 4, [255; 4]);
        i.height = 5;
        assert!(cache.get_or_insert(&i).is_none() && !cache.overflow);
    }
}
```

and in `view.rs`:

```rust
    #[test]
    fn atlases_start_over_before_they_grow() {
        assert_eq!(next_size(1024, 8192, false), Some(1024));
        assert_eq!(next_size(1024, 8192, true), Some(2048));
        assert_eq!(next_size(1, 8192, false), Some(256), "nothing to start over");
        assert_eq!(next_size(8192, 8192, true), None);
    }
```

Run HEADLESS. Expected: it does not compile.

- [ ] **Step 3: `images.rs`**

```rust
//! The CPU side of the image atlas: which images are in it, and the pixels of the new ones.

use std::collections::HashMap;

use peniko::{ImageAlphaType, ImageData, ImageFormat};

use super::atlas::Shelves;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageEntry {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

pub(crate) struct ImageUpload {
    pub entry: ImageEntry,
    /// Premultiplied RGBA8, tight rows.
    pub pixels: Vec<u8>,
}

pub(crate) struct ImageCache {
    shelves: Shelves,
    /// By the id of the pixels (unique in the process) and the size.
    map: HashMap<(u64, u32, u32), ImageEntry>,
    /// Images added since `begin_frame`.
    pub(crate) uploads: Vec<ImageUpload>,
    /// An image did not fit and a larger atlas may take it.
    pub(crate) overflow: bool,
    /// The atlas is as large as the device takes and was just emptied: what does not fit is
    /// not drawn.
    pub(crate) full: bool,
}

impl ImageCache {
    pub(crate) fn new() -> Self {
        Self {
            shelves: Shelves::new(1),
            map: HashMap::new(),
            uploads: Vec::new(),
            overflow: false,
            full: false,
        }
    }

    pub(crate) fn size(&self) -> u32 {
        self.shelves.size()
    }

    pub(crate) fn begin_frame(&mut self) {
        self.uploads.clear();
        self.overflow = false;
        self.full = false;
    }

    /// Forgets every image: those still used are uploaded again.
    pub(crate) fn reset(&mut self, size: u32) {
        self.shelves.reset(size);
        self.map.clear();
        self.uploads.clear();
        self.overflow = false;
    }

    pub(crate) fn get_or_insert(&mut self, image: &ImageData) -> Option<ImageEntry> {
        let key = (image.data.id(), image.width, image.height);
        if let Some(entry) = self.map.get(&key) {
            return Some(*entry);
        }
        let bytes = image.format.size_in_bytes(image.width, image.height)?;
        let source = image.data.data().get(..bytes)?;
        if source.is_empty() {
            return None;
        }
        let Some((x, y)) = self.shelves.alloc(image.width, image.height) else {
            self.overflow = !self.full;
            return None;
        };
        let mut pixels = source.to_vec();
        for p in pixels.chunks_exact_mut(4) {
            if image.format == ImageFormat::Bgra8 {
                p.swap(0, 2);
            }
            if image.alpha_type == ImageAlphaType::Alpha {
                let a = p[3] as u32;
                for c in &mut p[..3] {
                    *c = ((*c as u32 * a + 127) / 255) as u8;
                }
            }
        }
        let entry = ImageEntry {
            x,
            y,
            width: image.width,
            height: image.height,
        };
        self.map.insert(key, entry);
        self.uploads.push(ImageUpload { entry, pixels });
        Some(entry)
    }
}
```

- [ ] **Step 4: `paints.rs`, `mod.rs` and `scene.rs`**

```rust
/// An image brush: `to_page` takes image pixels to page pixels.
pub(crate) fn image(
    entry: ImageEntry,
    sampler: &ImageSampler,
    to_page: Affine,
) -> Option<Vec<f32>> {
    let mut record = inverse(to_page)?.as_coeffs().map(|c| c as f32).to_vec();
    record.extend_from_slice(&[4.0, 0.0]);
    record.extend_from_slice(&[
        entry.x as f32,
        entry.y as f32,
        entry.width as f32,
        entry.height as f32,
    ]);
    let bilinear = sampler.quality != ImageQuality::Low;
    record.extend_from_slice(&[
        extend(sampler.x_extend),
        extend(sampler.y_extend),
        if bilinear { 1.0 } else { 0.0 },
        0.0,
    ]);
    Some(record)
}
```

```rust
/// What is in the atlases.
pub(crate) struct Caches {
    pub masks: MaskCache,
    pub images: ImageCache,
}

impl Caches {
    pub(crate) fn new(atlas_size: u32) -> Self {
        Self {
            masks: MaskCache::new(atlas_size),
            images: ImageCache::new(),
        }
    }
}
```

In `SceneBuilder::paint`, before the catch-all:

```rust
            PaintRef::Image(brush) => {
                let Some(entry) = self.caches.images.get_or_insert(brush.image) else {
                    if self.caches.images.full {
                        self.warned.once(Unsupported::HugeImage);
                    }
                    return None;
                };
                let record = paints::image(entry, &brush.sampler, to_page)?;
                return Some(Painted {
                    color: [alpha * brush.sampler.alpha; 4],
                    paint: self.scene.record(&record),
                });
            }
```

Rename `Unsupported::Image` to `CustomPaint` (what is left: resources, custom paints, patterns) and add `HugeImage`, both in `ALL`. Scene test:

```rust
    #[test]
    fn an_image_is_one_fill_with_a_paint() {
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 1.0,
        });
        let png = include_bytes!("../../../tests/fixtures/html/checker.png");
        page.add_resource("checker.png", png.to_vec());
        page.load_html(&format!(
            "{BASE}<img src='checker.png' style='position:absolute;left:10px;top:20px;width:64px;height:32px'>"
        ));
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024);
        caches.images.reset(64);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        build(&mut page, &mut caches, &mut warned, &mut scene);
        let i = (0..scene.count() as usize)
            .map(|i| Instance::read(&scene.instances, i))
            .find(|i| i.paint != 0.0)
            .unwrap();
        assert_eq!(page_rect(&i), [10.0, 20.0, 74.0, 52.0]);
        let r = &scene.records[i.paint as usize * 4..][..16];
        // Page pixel (74, 52) is image pixel (8, 8).
        assert_eq!([r[0] * 74.0 + r[4], r[3] * 52.0 + r[5]], [8.0, 8.0]);
        assert_eq!(&r[6..12], &[4.0, 0.0, 0.0, 0.0, 8.0, 8.0]);
        assert!(warned.kinds().is_empty());
    }
```

- [ ] **Step 5: Shader** (`@group(0) @binding(2) var images: texture_2d<f32>;`)

```wgsl
fn wrap(v: f32, size: f32, extend: f32) -> f32 {
    var x = v;
    if (extend > 1.5) {
        x = v - 2.0 * size * floor(v / (2.0 * size));
        if (x >= size) { x = 2.0 * size - 1.0 - x; }
    } else if (extend > 0.5) {
        x = v - size * floor(v / size);
    }
    return clamp(x, 0.0, size - 1.0);
}

fn image_texel(p: vec2<f32>, rect: vec4<f32>, how: vec4<f32>) -> vec4<f32> {
    let q = vec2<f32>(wrap(p.x, rect.z, how.x), wrap(p.y, rect.w, how.y));
    return textureLoad(images, vec2<i32>(rect.xy + q), 0);
}

// Filtered by hand: a sampler cannot wrap inside an atlas.
fn image_at(at: u32, p: vec2<f32>) -> vec4<f32> {
    let rect = record(at + 2u);
    let how = record(at + 3u);
    if (how.z < 0.5) { return image_texel(floor(p), rect, how); }
    let low = floor(p - vec2<f32>(0.5));
    let f = p - vec2<f32>(0.5) - low;
    let top = mix(image_texel(low, rect, how), image_texel(low + vec2<f32>(1.0, 0.0), rect, how), f.x);
    let bottom = mix(image_texel(low + vec2<f32>(0.0, 1.0), rect, how), image_texel(low + vec2<f32>(1.0, 1.0), rect, how), f.x);
    return mix(top, bottom, f.y);
}
```

In `paint_at`, before the gradient's return: `if (more.z > 3.5) { return image_at(at, p); }`.

- [ ] **Step 6: `gpu.rs`: the image atlas.** New fields: `images: Texture` (1 x 1 `R8G8B8A8_UNORM` at first) and `image_uploads: Vec<(Buffer, Texture, ImageEntry)>`. `resize_images` does for `images` what `resize_atlas` does for `atlas`, and also clears `page_pipelines`. The page pipeline's `srv` is `&[&self.data, &self.atlas, &self.images]`.

A buffer can only be copied to a whole texture, so each new image goes through a texture of its own size, then to its place. In `upload`, with the other fallible work before anything is replaced:

```rust
        let mut image_uploads = Vec::new();
        for image in images {
            let (width, height) = (image.entry.width, image.entry.height);
            let texture = self
                .device
                .create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
            let staging = self.device.create_buffer(BufferDesc {
                size: texture.size(),
                heap_type: HeapType::Upload,
                ..Default::default()
            })?;
            staging.upload2d(&image.pixels, texture.row_pitch(), width, height, 4)?;
            image_uploads.push((staging, texture, image.entry));
        }
```

assigned to `self.image_uploads` with the other replacements. In `record`, inside `if let Some(..) = staged`:

```rust
            for (staging, texture, entry) in &self.image_uploads {
                list.copy(staging, texture, &CopyRegion::default())?;
                list.copy(
                    texture,
                    &self.images,
                    &CopyRegion {
                        width: entry.width,
                        height: entry.height,
                        dst_x: entry.x,
                        dst_y: entry.y,
                        ..Default::default()
                    },
                )?;
            }
```

and, just before `record` returns `Ok`: `if staged.is_some() { self.image_uploads.clear(); }` (the list keeps them alive).

- [ ] **Step 7: `view.rs`: the repaint loop**

```rust
/// The size an atlas is emptied to when something did not fit: the same once (what is in it
/// may be stale), then twice as large; `None` when it is as large as it gets.
fn next_size(size: u32, max: u32, was_reset: bool) -> Option<u32> {
    if !was_reset && size > 1 {
        Some(size)
    } else if size >= max {
        None
    } else {
        Some(size.saturating_mul(2).max(256).min(max))
    }
}
```

```rust
        let max = self.gpu.max_texture_size();
        let caches = &mut self.pending.caches;
        caches.masks.begin_frame();
        caches.images.begin_frame();
        let (mut masks_reset, mut images_reset) = (false, false);
        loop {
            self.scene.clear();
            scene::build(&mut self.page, caches, &mut self.warned, &mut self.scene);
            if !caches.masks.overflow && !caches.images.overflow {
                break;
            }
            if caches.masks.overflow {
                let old = caches.masks.size();
                let Some(size) = next_size(old, max, masks_reset) else {
                    return Err(crate::Error::Value(
                        "the page needs more glyph and path masks than the largest atlas holds"
                            .into(),
                    )
                    .into());
                };
                if size != old {
                    self.gpu.resize_atlas(size)?;
                }
                caches.masks.reset(size);
                masks_reset = true;
            }
            if caches.images.overflow {
                let old = caches.images.size();
                match next_size(old, max, images_reset) {
                    Some(size) => {
                        if size != old {
                            self.gpu.resize_images(size)?;
                        }
                        caches.images.reset(size);
                    }
                    None => {
                        caches.images.reset(old);
                        caches.images.full = true;
                    }
                }
                images_reset = true;
            }
        }
        self.gpu
            .upload(&self.scene, &caches.masks.segments, &caches.images.uploads)?;
```

`Pending::forget_masks` becomes `forget_atlases` and also does `let size = self.caches.images.size(); self.caches.images.reset(size);`, so a lost list uploads its images again. Extend `a_lost_list_forgets_its_masks` to images:

```rust
        let pixels = peniko::ImageData {
            data: peniko::Blob::new(std::sync::Arc::new(vec![255u8; 16])),
            format: peniko::ImageFormat::Rgba8,
            alpha_type: peniko::ImageAlphaType::Alpha,
            width: 2,
            height: 2,
        };
        pending.caches.images.reset(64);
        pending.caches.images.get_or_insert(&pixels).unwrap();
        pending.caches.images.begin_frame();
        pending.recorded();
        pending.list_lost();
        pending.caches.images.get_or_insert(&pixels).unwrap();
        assert_eq!(pending.caches.images.uploads.len(), 1, "uploaded again");
```

- [ ] **Step 8: Run HEADLESS.** Expected: all pass.

- [ ] **Step 9: GPU tests.** In `html_fidelity.rs`, `compare` calls a new `compare_with(name, body, scale, max, mean, far, resources: &[(&str, &[u8])])` with `&[]`; `compare_with` is the old body, plus `view.add_resource(name, bytes.to_vec())` for each resource before `load_html`.

```rust
const CHECKER: &[u8] = include_bytes!("fixtures/html/checker.png");

#[test]
fn images() {
    compare_with(
        "images",
        "<img src='checker.png' style='position:absolute;left:10px;top:10px;width:8px;height:8px'>\
         <img src='checker.png' style='position:absolute;left:30px;top:10px;width:80px;height:60px'>\
         <img src='checker.png' style='position:absolute;left:130px;top:10px;width:80px;height:60px;image-rendering:pixelated'>\
         <div style='left:10px;top:90px;width:100px;height:60px;background:#203040 url(checker.png)'></div>\
         <div style='left:130px;top:90px;width:100px;height:60px;border-radius:16px;background:url(checker.png) center/contain no-repeat #405060'></div>",
        1.0,
        56,
        0.6,
        40,
        &[("checker.png", CHECKER)],
    );
}
```

In `html_view.rs`:

```rust
#[test]
fn images_stay_in_the_atlas_and_survive_invalidate() {
    for device in devices() {
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: 64,
                height: 64,
                ..Default::default()
            },
        )
        .unwrap();
        view.add_resource(
            "checker.png",
            include_bytes!("fixtures/html/checker.png").to_vec(),
        );
        view.load_html(
            "<body style='margin:0'><img src='checker.png' style='position:absolute;left:8px;top:8px;width:48px;height:48px;image-rendering:pixelated'></body>",
        );
        view.update(Duration::ZERO);
        let mut shots = Vec::new();
        for round in 0..3 {
            if round == 2 {
                view.invalidate();
            }
            let texture = target(&device, 64, 64);
            let desc = DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            };
            view.render_to(&texture, desc).unwrap();
            shots.push(read(&device, &texture));
        }
        // Image pixel (2, 0) is opaque [255, 64, 32]; it covers page pixels 20..26, 8..14.
        assert!(near(pixel(&shots[0], 64, 22, 10), [255, 64, 32, 255], 1));
        assert_eq!(shots[0], shots[1], "a redraw");
        assert_eq!(shots[0], shots[2], "painted again");
        clean(&device);
    }
}
```

Run GPU, then tighten the fidelity bounds.

- [ ] **Step 10: Commit**

```bash
git add -A src/html tests && git commit -m "html: images, in an atlas"
```

---

### Task 5: Opacity groups

**Files:**
- Create: `src/html/painter/layers.rs`
- Modify: `src/html/painter/mod.rs`, `src/html/painter/scene.rs`, `src/html/painter/gpu.rs`, `src/html/view.rs`
- Test: unit tests in `scene.rs`; `tests/html_fidelity.rs`, `tests/html_view.rs`

**Interfaces:**
- Consumes: `Shelves`, `next_size`, `Caches`, push constant `base`.
- Produces:
  - `KIND_LAYER: f32 = 4.0`: `rect` is in whole page pixels, `mask[0..2]` is its place in the layer atlas, `color` is `[alpha; 4]`.
  - `LayerAtlas::new()`, `size() -> u32`, `begin_build()` (forgets every place: groups are drawn again at every repaint), `reset(size: u32)`, `alloc(width: u32, height: u32) -> Option<(u32, u32)>`, fields `overflow: bool`, `full: bool`.
  - `Caches.layers: [LayerAtlas; 2]`, indexed by `depth % 2`.
  - `struct Surface { first: u32, count: u32, depth: u32, origin: [i32; 2] }`; `Scene.surfaces: Vec<Surface>`, deepest first, the page (depth 0, origin 0) last.
  - `Gpu::resize_layers(&mut self, index: usize, size: u32)`; `Gpu::record` takes `surfaces: &[Surface]` in place of `instance_count`.

A pass cannot read the texture it draws to. Groups at depth `d` are drawn into atlas `d % 2` and read the groups of depth `d + 1` from the other one. The page (depth 0) reads atlas 1; atlas 0 stays 1 x 1 unless groups are nested.

- [ ] **Step 1: Failing tests** (`scene.rs`)

```rust
    const GROUP: &str = "<div style='left:10px;top:10px;width:100px;height:50px;opacity:0.5'>\
        <div style='left:0;top:0;width:60px;height:50px;background:#f00'></div>\
        <div style='left:40px;top:0;width:60px;height:50px;background:#00f'></div></div>";

    /// As `paint`, with layer atlases of `size`.
    fn paint_layers(html: &str, size: u32, full: bool) -> (Scene, Warned) {
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 1.0,
        });
        page.load_html(html);
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024);
        for layers in &mut caches.layers {
            layers.reset(size);
            layers.full = full;
        }
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        build(&mut page, &mut caches, &mut warned, &mut scene);
        (scene, warned)
    }

    fn surface(scene: &Scene, s: &Surface) -> Vec<Instance> {
        (s.first..s.first + s.count)
            .map(|i| Instance::read(&scene.instances, i as usize))
            .collect()
    }

    fn depths(scene: &Scene) -> Vec<u32> {
        scene.surfaces.iter().map(|s| s.depth).collect()
    }

    #[test]
    fn an_opacity_group_is_a_surface_composited_once() {
        let (scene, _) = paint_layers(&format!("{BASE}{GROUP}"), 256, false);
        assert_eq!(depths(&scene), [1, 0]);
        let group = surface(&scene, &scene.surfaces[0]);
        assert_eq!(group.len(), 2);
        assert!(
            group.iter().all(|i| i.color[3] == 1.0),
            "opaque inside the group"
        );
        let page = surface(&scene, &scene.surfaces[1]);
        let composite = page.iter().find(|i| i.kind == KIND_LAYER).unwrap();
        assert_eq!(composite.rect, [10.0, 10.0, 110.0, 60.0]);
        assert_eq!(composite.color, [0.5; 4]);
        let origin = scene.surfaces[0].origin;
        assert_eq!(
            [origin[0] as f32 + 10.0, origin[1] as f32 + 10.0],
            [composite.mask[0], composite.mask[1]]
        );
    }

    #[test]
    fn nested_groups_come_deepest_first() {
        let (scene, _) = paint_layers(
            &format!(
                "{BASE}<div style='left:0;top:0;width:200px;height:200px;opacity:0.5'>{GROUP}</div>"
            ),
            256,
            false,
        );
        assert_eq!(depths(&scene), [2, 1, 0]);
    }

    #[test]
    fn an_empty_group_costs_nothing() {
        let (scene, _) = paint_layers(
            &format!("{BASE}<div style='left:0;top:0;width:100px;height:100px;opacity:0.5'></div>"),
            256,
            false,
        );
        assert_eq!(depths(&scene), [0]);
    }

    #[test]
    fn a_group_too_large_for_any_atlas_fades_its_contents() {
        let (scene, warned) = paint_layers(&format!("{BASE}{GROUP}"), 64, true);
        assert_eq!(depths(&scene), [0]);
        let page = surface(&scene, &scene.surfaces[0]);
        assert_eq!(page.iter().filter(|i| i.color[3] == 0.5).count(), 2);
        assert_eq!(warned.kinds(), [Unsupported::HugeLayer]);
    }
```

Run HEADLESS. Expected: it does not compile.

- [ ] **Step 2: `layers.rs`** (and in `painter/mod.rs` the module, `KIND_LAYER`, `Surface`, `Scene.surfaces` cleared by `Scene::clear`, and `layers: [LayerAtlas::new(), LayerAtlas::new()]` in `Caches::new`)

```rust
//! The CPU side of one layer atlas: where the opacity groups of a repaint are drawn.

use super::atlas::Shelves;

pub(crate) struct LayerAtlas {
    shelves: Shelves,
    /// A group did not fit and a larger atlas may take it.
    pub(crate) overflow: bool,
    /// The atlas is as large as the device takes: a group that does not fit is not isolated.
    pub(crate) full: bool,
}

impl LayerAtlas {
    pub(crate) fn new() -> Self {
        Self {
            shelves: Shelves::new(1),
            overflow: false,
            full: false,
        }
    }

    pub(crate) fn size(&self) -> u32 {
        self.shelves.size()
    }

    pub(crate) fn begin_build(&mut self) {
        self.reset(self.size());
    }

    pub(crate) fn reset(&mut self, size: u32) {
        self.shelves.reset(size);
        self.overflow = false;
    }

    pub(crate) fn alloc(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        let place = self.shelves.alloc(width, height);
        if place.is_none() {
            self.overflow |= !self.full;
        }
        place
    }
}
```

- [ ] **Step 3: `scene.rs`: the layer stack.** `Clip` gets `alpha: f32` (1.0 for the page and in `hide`); `paint` starts with `let alpha = alpha * self.clip().alpha;`. `SceneBuilder` gets three fields, and `push` writes to the innermost open surface (`self.open.last_mut().expect("the page").instances`) in place of `self.scene.instances`:

```rust
    /// The surfaces being painted: the page, then the groups open inside it.
    open: Vec<Open>,
    /// Finished groups: depth, origin, instances.
    done: Vec<(u32, [i32; 2], Vec<f32>)>,
    /// For each pushed layer, whether it is a group.
    stack: Vec<bool>,
```

```rust
/// A surface being painted: the page, or an opacity group inside it.
#[derive(Default)]
struct Open {
    instances: Vec<f32>,
    /// The whole page pixels the group covers.
    bounds: [i32; 4],
    /// Its place in the layer atlas.
    place: [i32; 2],
    alpha: f32,
}
```

`push_layer` keeps its warnings (a blend mode other than the default is now `Unsupported::Blend`, the new name of `Layer`; opacity alone no longer warns), then:

```rust
        // After the early return for what is hidden, which pushes `false` on `stack`.
        self.push_clip(fill, transform, clip);
        // `isolation: isolate` comes as an opacity one step below 1.
        let group = alpha < 1.0 - f32::EPSILON && self.push_group(alpha.max(0.0));
        self.stack.push(group);
```

`push_clip_layer` and `push_mask_layer` push `false` on `stack`. And:

```rust
    /// Starts a group in the current clip. False when it cannot be isolated: its contents are
    /// then faded one by one.
    fn push_group(&mut self, alpha: f32) -> bool {
        let r = self.clip().rect;
        let bounds = [r[0].floor(), r[1].floor(), r[2].ceil(), r[3].ceil()].map(|v| v as i32);
        let (width, height) = (bounds[2] - bounds[0], bounds[3] - bounds[1]);
        let atlas = &mut self.caches.layers[self.open.len() % 2];
        let visible = width > 0 && height > 0;
        let place = if visible {
            atlas.alloc(width as u32, height as u32)
        } else {
            None
        };
        let Some((x, y)) = place else {
            if visible && atlas.full {
                self.warned.once(Unsupported::HugeLayer);
            }
            self.clips.last_mut().expect("just pushed").alpha *= alpha;
            return false;
        };
        self.open.push(Open {
            instances: Vec::new(),
            bounds,
            place: [x as i32, y as i32],
            alpha,
        });
        // The group is clipped when it is composited; its contents only stay in its place.
        self.clips.push(Clip {
            rect: bounds.map(|v| v as f32),
            chain: 0.0,
            alpha: 1.0,
        });
        true
    }

    /// Ends the innermost group and composites it as one instance.
    fn pop_group(&mut self) {
        self.clips.pop();
        let depth = (self.open.len() - 1) as u32;
        let group = self.open.pop().expect("a group is open");
        if group.instances.is_empty() {
            return;
        }
        let origin = [
            group.place[0] - group.bounds[0],
            group.place[1] - group.bounds[1],
        ];
        self.done.push((depth, origin, group.instances));
        let alpha = group.alpha * self.clip().alpha;
        self.push(Instance {
            rect: group.bounds.map(|v| v as f32),
            radii: [0.0; 4],
            transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            stroke: 0.0,
            kind: KIND_LAYER,
            color: [alpha; 4],
            clip: [0.0; 4],
            mask: [group.place[0] as f32, group.place[1] as f32, 0.0, 0.0],
            paint: 0.0,
            clips: 0.0,
            extra: 0.0,
        });
    }
```

The trait's `pop_layer`:

```rust
    fn pop_layer(&mut self) {
        let Some(group) = self.stack.pop() else {
            return;
        };
        if group {
            self.pop_group();
        }
        self.clips.pop();
    }
```

`build` calls `begin_build` on both layer atlases first, starts `open` with `vec![Open::default()]`, and after `page.paint(&mut builder)` takes `open` and `done` out of the builder and lays the surfaces out:

```rust
    let SceneBuilder {
        mut open,
        mut done,
        scene,
        ..
    } = builder;
    done.sort_by_key(|(depth, ..)| std::cmp::Reverse(*depth));
    let page = open.drain(..).next().expect("the page");
    done.push((0, [0, 0], page.instances));
    for (depth, origin, instances) in done {
        scene.surfaces.push(Surface {
            first: scene.count(),
            count: (instances.len() / INSTANCE_FLOATS) as u32,
            depth,
            origin,
        });
        scene.instances.extend_from_slice(&instances);
    }
```

Add `HugeLayer` to `Unsupported` and `ALL`.

- [ ] **Step 4: Shader** (`@group(0) @binding(3) var layers: texture_2d<f32>;`). In `vs`:

```wgsl
    if (i.misc.w > 3.5 || (i.misc.w > 1.5 && i.misc.w < 2.5)) { grow = 0.0; }
```

In `ps`, before the shadow branch, `if (i.misc.w > 3.5) { coverage = 1.0; } else if (i.misc.w > 2.5) {`, and the source becomes:

```wgsl
    var source = i.color;
    let paint = u32(i.refs.x);
    if (i.misc.w > 3.5) {
        source = source * textureLoad(layers, vec2<i32>(floor(page - i.rect.xy) + i.mask.xy), 0);
    } else if (paint != 0u) {
        source = source * paint_at(paint, page);
    }
    var color = source * coverage;
```

- [ ] **Step 5: `gpu.rs`: passes.** `layers: [Texture; 2]` (1 x 1 `R8G8B8A8_UNORM` at first); `resize_layers` replaces one and clears `page_pipelines`. `page_pipelines: HashMap<(Format, usize), Rasterizer>` is keyed by the target's format and by which layer texture is bound: `ensure_page_pipeline(format, source)` binds `&[&self.data, &self.atlas, &self.images, &self.layers[source]]`.

```rust
/// Opacity groups are blended as they are encoded.
const LAYER_FORMAT: Format = Format::R8G8B8A8_UNORM;
```

```rust
    fn push(&self, size: [f32; 2], origin: [i32; 2], linear: bool, white: f32, base: u32) -> [f32; 8] {
        [
            size[0],
            size[1],
            origin[0] as f32,
            origin[1] as f32,
            if linear { 1.0 } else { 0.0 },
            white,
            f32::from_bits(base),
            f32::from_bits(self.records),
        ]
    }
```

In `record`, after the mask pass:

```rust
        // One pass per depth, the deepest first; the atlases keep the groups until the next
        // repaint. The page pass makes them linear when the target wants it.
        if staged.is_some() {
            let mut cleared = [false; 2];
            let mut rest = &surfaces[..surfaces.len().saturating_sub(1)];
            while let Some(first) = rest.first() {
                let depth = first.depth;
                let same = rest.iter().take_while(|s| s.depth == depth).count();
                let (now, later) = rest.split_at(same);
                rest = later;
                let into = depth as usize % 2;
                self.ensure_page_pipeline(LAYER_FORMAT, 1 - into)?;
                let pipeline = &self.page_pipelines[&(LAYER_FORMAT, 1 - into)];
                let size = self.layers[into].info().width() as f32;
                let load = if cleared[into] {
                    Load::Load
                } else {
                    Load::Clear([0.0; 4])
                };
                cleared[into] = true;
                list.begin_render(&RenderPassDesc {
                    color: &[ColorTarget::new(&self.layers[into], load, true)],
                    depth: None,
                })?;
                for s in now {
                    let push = self.push([size, size], s.origin, false, 1.0, s.first);
                    list.draw(pipeline, 6, s.count, 0, 0, bytemuck::cast_slice(&push))?;
                }
                list.end_render()?;
            }
        }
```

The page pass draws `surfaces.last()` when its `count > 0`, with `self.push([width, height], origin, linear, white_scale, page.first)` and the pipeline `(format, 1)`.

- [ ] **Step 6: `view.rs`.** Set `full = false` on both layer atlases before the loop; leave the loop only when neither overflows either; and handle them in it. Emptying one does not help, since `build` already does, so it always grows:

```rust
            for k in 0..2 {
                if caches.layers[k].overflow {
                    match next_size(caches.layers[k].size(), max, true) {
                        Some(size) => {
                            self.gpu.resize_layers(k, size)?;
                            caches.layers[k].reset(size);
                        }
                        None => caches.layers[k].full = true,
                    }
                }
            }
```

`draw` passes `&self.scene.surfaces` when `self.pending.count > 0`, else `&[]`.

- [ ] **Step 7: Run HEADLESS.** In `the_hud_paints` assert that `warned.kinds()` is empty or only `Embolden`, that `depths(&scene)` holds only 1 and 0, and that `path_masks == 0`; drop the assertions about `Layer`. Expected: all pass.

- [ ] **Step 8: GPU tests** (`html_fidelity.rs`)

```rust
#[test]
fn opacity() {
    compare(
        "opacity",
        "<div style='left:10px;top:10px;width:110px;height:70px;opacity:0.5'>\
           <div style='left:0;top:0;width:70px;height:70px;background:#e04040'></div>\
           <div style='left:40px;top:20px;width:70px;height:50px;background:#40c0ff'></div></div>\
         <div style='left:130px;top:10px;width:110px;height:70px;opacity:0.7;background:#203040'>\
           <div style='left:10px;top:10px;width:90px;height:50px;opacity:0.5;background:#ffd040;color:#fff'>Nested</div></div>\
         <div style='left:10px;top:100px;width:230px;height:40px;opacity:0.8;color:#fff;font-size:24px'>Altitude 10400</div>",
        1.0,
        8,
        0.2,
        0,
    );
}
```

and `html_view.rs`. One repaint, three targets: the second and third draws reuse the groups. White at 0.5 over black is 128 encoded; blended linearly it is 0.5, which sRGB stores as 188; on the float target it is 0.5 x 2.

```rust
#[test]
fn groups_are_kept_between_repaints_on_every_kind_of_target() {
    for device in devices() {
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: 64,
                height: 32,
                ..Default::default()
            },
        )
        .unwrap();
        view.load_html(
            "<style>body{margin:0}div{position:absolute}</style>\
             <div style='left:0;top:0;width:64px;height:32px;opacity:0.5'>\
             <div style='left:0;top:0;width:40px;height:32px;background:#fff'></div>\
             <div style='left:24px;top:0;width:40px;height:32px;background:#fff'></div></div>",
        );
        view.update(Duration::ZERO);
        let clear = Some([0.0, 0.0, 0.0, 1.0]);
        for (format, expected) in [
            (Format::R8G8B8A8_UNORM, 128u8),
            (Format::R8G8B8A8_UNORM_SRGB, 188),
        ] {
            let Some(texture) = target_format(&device, 64, 32, format) else {
                continue;
            };
            let desc = DrawDesc {
                clear,
                ..Default::default()
            };
            view.render_to(&texture, desc).unwrap();
            let image = read(&device, &texture);
            for x in [10, 32, 54] {
                let p = pixel(&image, 64, x, 16);
                assert!(
                    near(p, [expected, expected, expected, 255], 1),
                    "{:?} {format:?}: {p:?}",
                    device.backend()
                );
            }
        }
        let Some(texture) = target_format(&device, 64, 32, Format::R16G16B16A16_FLOAT) else {
            continue;
        };
        let desc = DrawDesc {
            clear,
            white_scale: 2.0,
            ..Default::default()
        };
        view.render_to(&texture, desc).unwrap();
        let bytes = read_bytes(&device, &texture, 8);
        for x in [10usize, 32, 54] {
            let at = (16 * 64 + x) * 8;
            let red = half([bytes[at], bytes[at + 1]]);
            assert!((red - 1.0).abs() < 0.01, "{red}");
        }
        clean(&device);
    }
}
```

Run GPU, then tighten the fidelity bounds.

- [ ] **Step 9: Commit**

```bash
git add -A src/html tests && git commit -m "html: opacity groups, in shared layer atlases"
```

---

### Task 6: The whole HUD, docs and spec

**Files:**
- Modify: `tests/html_fidelity.rs`, `src/html/mod.rs`, `src/html/view.rs` (docs), `README.md` if its `html` row names what is missing, `docs/superpowers/specs/2026-12-15-compushady-html-design.md`

**Interfaces:** consumes everything above; produces no new API.

- [ ] **Step 1: HUD fidelity test.** Move the part of `compare_with` after the layout (reference, draw, read back, difference, assertion) into `fn check(device: &Device, view: &mut HtmlView, name: &str, size: (u32, u32), max: u8, mean: f64, far: usize)` and use it in both. The `painted` check compares against `BACKGROUND` there; for the HUD, whose page is transparent, every pixel with a non-zero alpha counts: pass the background as `[u8; 4]` too.

```rust
/// The HUD fixture as the other tests fill it: 24 telemetry rows and a speed.
fn hud(device: &Device) -> HtmlView {
    let mut view = HtmlView::new(
        device,
        HtmlDesc {
            width: 1920,
            height: 1080,
            ..Default::default()
        },
    )
    .unwrap();
    view.load_html(include_str!("fixtures/html/hud.html"));
    view.update(Duration::ZERO);
    let rows = view.query("#rows").unwrap().unwrap();
    let html: String = (0..24)
        .map(|i| format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>"))
        .collect();
    view.set_inner_html(rows, &html).unwrap();
    let speed = view.query("#speed").unwrap().unwrap();
    view.set_text(speed, "312").unwrap();
    assert!(view.update(Duration::from_millis(16)));
    view
}

#[test]
fn the_hud() {
    for device in devices() {
        let mut view = hud(&device);
        check(&device, &mut view, "hud", (1920, 1080), [0; 4], 64, 0.1, 400);
        timings(&device, &mut view);
    }
}
```

Every pixel more than 32 off must be on an arc (a panel corner, a bar end, the crosshair's ring) or in synthetic bold text: print the bounding boxes of those pixels, check them against those shapes, then tighten.

- [ ] **Step 2: Redraw cost** (no assertion: the numbers go in the report and the spec)

```rust
/// CPU time of a redraw without a change, and of one with a new speed.
fn timings(device: &Device, view: &mut HtmlView) {
    let texture = target(device, 1920, 1080);
    let speed = view.query("#speed").unwrap().unwrap();
    let mut now = Duration::from_millis(16);
    for changed in [false, true] {
        let (mut update, mut draw) = (Duration::ZERO, Duration::ZERO);
        for i in 0..20 {
            if changed {
                view.set_text(speed, &format!("{}", 300 + i)).unwrap();
            }
            now += Duration::from_millis(16);
            let start = std::time::Instant::now();
            view.update(now);
            update += start.elapsed();
            let start = std::time::Instant::now();
            view.render_to(&texture, DrawDesc::default()).unwrap();
            draw += start.elapsed();
        }
        println!(
            "hud {:?}: changed {changed}: update {:?}, draw and wait {:?}",
            device.backend(),
            update / 20,
            draw / 20
        );
    }
}
```

Run it with `--release` as well on both machines.

- [ ] **Step 3: Module docs** ("Not drawn in this version" in `mod.rs`, and the same list in `HtmlView`'s doc):

```rust
//! - blend modes (`mix-blend-mode`): blended normally;
//! - `mask` and `background-clip: text`: the content is drawn unmasked;
//! - CSS filters and backdrop filters: not applied;
//! - an image that does not fit the largest image atlas (the device's texture limit, at most
//!   8192): not drawn; an opacity group that large fades its parts one by one;
//! - paths wider or taller than 4096 pixels: not drawn, and a clip that large clips by its
//!   bounding box;
//! - stroked text: filled;
//! - synthetic bold (a bold weight the font does not have): drawn regular.
```

Under "Colour" add: "Opacity groups are blended in sRGB-encoded space on every target, and made linear when they are put on an sRGB or float target." Under "Repaints" add: "Change the page and send input before `update`: a loop that does so after it in every frame never repaints."

- [ ] **Step 4: Spec.** Status line: stages 1 to 3. Apply the "Departures" table to "What the pixel shader evaluates", "Clips and layers", "Passes per frame" and the module table (`paints`, `shadows`, `images`, `layers`); the instance layout (32 floats, records after the instances); the HUD's coverage; the fidelity and timing numbers measured in Steps 1 and 2; "Order of work" item 4 done.

- [ ] **Step 5: Full verification**

Windows: `cargo check -p compushady` without features; HEADLESS with `--features html` in place of `html-reference`; HEADLESS; then `cargo test -j 3 -p compushady --features html-reference --test html_dom --test html_events --test html_resources --test html_reference --test html_view --test html_fidelity`. No warnings.
Linux and Mac: `--lib html::` and GPU.

- [ ] **Step 6: Commit** (from the repository root)

```bash
git add -A crates/compushady/src/html crates/compushady/tests README.md docs && git commit -m "html: the HUD against the reference; docs and spec for stage 3"
```
