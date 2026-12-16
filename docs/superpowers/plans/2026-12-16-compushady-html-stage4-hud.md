# compushady::html Stage 4 (HUD example, measurements, D3D12 and Quest) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A changed HUD value costs well under a millisecond of CPU, a runnable example shows a HUD over a moving scene, and the painter is measured on desktop and Quest 2 and run for the first time on D3D12.

**Architecture:** First the repaint's one large waste is removed (glyphs without an outline are hinted again at every repaint). Then one HUD driver, shared by two examples: `html_hud` (a window) and `html_hud_bench` (no window, CPU and GPU times), the second also built as a plain executable for the Quest. The GPU tests gain a D3D12 software device and an Android build. The shader's per-pixel instance loads are changed only if the Quest numbers say so.

**Tech Stack:** Rust 1.96, compushady (WGSL through naga, DXC, SPIRV-Cross), Blitz `=0.3.0-beta.7`, skrifa 0.50, winit 0.30 (through `utils-window`), Android NDK 27, adb.

**Spec:** `docs/superpowers/specs/2026-12-15-compushady-html-design.md` (item 5 of its "Order of work"; the command-list `draw` it names was done in stage 2). Task 7 updates the spec.

## Global Constraints

- Branch `html-stage4`, from `main` at `97c7315`. Paths below are relative to `crates/compushady/` unless they start with `docs/`, `crates/` or `README.md`.
- Change only `src/html/`, `examples/html_hud/`, `examples/html_hud_bench.rs`, `tests/html_*.rs`, `tests/html_common/`, `Cargo.toml` (the example and dev-dependency entries of this plan), `README.md` (one paragraph) and the spec. Nothing else in compushady.
- NEVER run `cargo fmt`. Write new code by hand in the style of the file.
- NEVER run anything on the Windows machine's GPU: it is in use. Never set `COMPUSHADY_HTML_GPU` there, and never run the two examples there. The one exception is Task 4's D3D12 software adapter, opened by index so that the GPU is not opened.
- The Quest 2 (adb serial `<quest-serial>`) is the user's test headset. Nothing is pushed to it or run on it before the controller has the user's go-ahead for Task 5. Only `/data/local/tmp/cs-html` is used there, and it is removed afterwards. No APK is installed, no setting is changed.
- Windows builds use `-j 3`, `CARGO_TARGET_DIR=F:/cs-html-target` (Android: `F:/cs-html-android-target`). No DXC download may be triggered.
- GPU runs go to Linux `<linux-box>`, `<linux-checkout>`, under `flock ~/refcheck/.measure.lock`, and to the Mac `<mac>`, `<mac-checkout>`, with `perl -e "alarm shift; exec @ARGV" <secs> cmd` in place of `timeout`. No installs, no sudo, only those directories. Transfer with `git bundle create F:/cs-html-stage4.bundle HEAD`, scp, then `git fetch <bundle> HEAD && git checkout -q FETCH_HEAD`.
- Commits: short human subjects, no `Co-Authored-By`, no `Generated with`, no AI line. Never push. No machine addresses, user names or device serials in committed files, this plan included.
- `html` stays off by default and off wasm32. No new crate in `Cargo.lock`. The public API gains only `html::NamedKey`.
- A hand-computed expectation is not loosened without proof that it is wrong. A fidelity bound that has to rise needs its cause shown by pixel values.
- Timings are reported as measured, with the machine, backend, build and settings. They are printed, never asserted.

**Commands used by every task**

Headless (Windows), called HEADLESS below:
`CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html-reference --lib html::`

GPU (Linux and Mac), called GPU below:
`COMPUSHADY_HTML_GPU=1 COMPUSHADY_TEST_DEBUG=1 cargo test -p compushady --features html-reference --test html_view --test html_fidelity -- --test-threads=1 --nocapture`
It must pass on Vulkan and wgpu (Linux) and on Metal, Vulkan and wgpu (Mac) without a validation message.

## What was measured for this plan

Headless, release, Linux machine, the HUD fixture at 1920 x 1080, medians of 400 repaints (a throwaway test, not committed):

| | 1 value changed | 25 values changed |
|---|---|---|
| `Page::update` | 0.19 ms | 0.78 ms |
| Blitz's paint walk alone (into `anyrender::NullScenePainter`) | 0.19 ms | 0.19 ms |
| `scene::build` (the same walk into our scene) | 4.39 ms | 4.37 ms |
| of which: glyphs missing from the mask cache, 26 per repaint, every one without an outline | 3.95 ms | 3.95 ms |

A space has no outline, so `draw_glyphs` caches nothing for it and at the next repaint parses the font and builds a `HintingInstance` (which runs the font's own programs, about 150 us) to find that out again. Without this, `build` is about 0.4 ms. The same hinting instance is also rebuilt for every new glyph of a font and size, which is most of the first paint's cost.

The two GPU test executables build for `aarch64-linux-android` with one change: the dev-dependency `winit` needs an activity feature there (Task 5).

The code of tasks 1 to 4 was compiled on Windows before this plan was committed, and its tests that need no GPU pass (77 painter tests, 21 event tests, 2 of the benchmark). Nothing of it has run on a GPU, and the shader of Task 6 has not been compiled.

## Departures from the spec

| Spec | This plan | Why |
|---|---|---|
| "The HUD page as an example that prints style+layout, paint and GPU time" | Two examples: a window, and a benchmark without one | The benchmark has to run over adb and on machines without a display |
| Paint time printed on its own | `update`, `draw` (paint, upload and recording together) and GPU time, for 0, 3 and 33 changed values | The 0-value row is recording alone, so the difference is the paint. No timing hooks in the painter |
| "D3D12 has not been run" | Run on Windows' software adapter (WARP) | It executes the real D3D12 backend, DXC's DXIL and the debug layer on the CPU, so the user's GPU stays free. It says nothing about speed or about a vendor's driver |

Not in this stage: the C ABI and Python (stage 5), a VR (OpenXR) example, per-entry eviction of masks, blend modes, filters.

## File structure

| File | Responsibility |
|---|---|
| `src/html/painter/masks.rs` (modify) | The cache also remembers glyphs without a mask, and keeps hinting instances |
| `src/html/painter/scene.rs` (modify) | Uses both |
| `examples/html_hud/hud.rs` (create) | The HUD page and its 33 values; shared by both examples |
| `examples/html_hud_bench.rs` (create) | Times per frame, no window |
| `examples/html_hud/main.rs` (create) | The HUD over a moving horizon, in a window, with input |
| `tests/html_common/mod.rs` (modify) | The D3D12 software device |
| `src/html/painter/gpu.rs` (maybe modify) | Task 6: instances as flat varyings |
| `src/html/mod.rs` (modify) | `NamedKey`, docs |

---

### Task 1: Glyphs without an outline are cached, hinting instances are kept

**Files:**
- Modify: `src/html/painter/masks.rs`, `src/html/painter/scene.rs`
- Test: unit tests in both; existing ones in `view.rs` keep passing unchanged

**Interfaces:**
- Consumes: `MaskCache::{get, insert, reset}`, `Key::Glyph`, `masks::glyph_path`.
- Produces:
  - `MaskCache::get(&self, key: &Key) -> Option<Entry>`: unchanged.
  - `MaskCache::is_empty_glyph(&self, key: &Key) -> bool` and `MaskCache::insert_empty(&mut self, key: Key)`.
  - `MaskCache::glyph_path(&mut self, font: &peniko::FontData, glyph: u32, size: f32, coords: &[i16], coords_hash: u64, hint: bool) -> Option<BezPath>` replaces the free function `glyph_path`.
  - `#[cfg(test)] MaskCache::made: (usize, usize)`: outlines extracted, hinting instances built.

- [ ] **Step 1: Write the failing tests**

In `scene.rs`, module `tests`, after `text_becomes_mask_instances_and_is_cached`:

```rust
    /// A space has no outline: that too is remembered, so a repaint of the same text extracts
    /// nothing. Hinting instances are made once for a font and size.
    #[test]
    fn a_repaint_of_the_same_text_extracts_no_outline() {
        let html = format!(
            "{BASE}<div style='left:10px;top:10px;color:#fff;font-size:20px'>A B C D A</div>\
             <div style='left:10px;top:60px;color:#fff;font-size:30px'>A B</div>"
        );
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 1.0,
        });
        page.load_html(&html);
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024, 8192);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        caches.masks.begin_frame();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        let (outlines, hinters) = caches.masks.made;
        assert!(outlines > 0);
        assert!(hinters <= 2, "one per font and size, not per glyph: {hinters}");
        let first = scene.instances.clone();

        caches.masks.begin_frame();
        scene.clear();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        assert_eq!(caches.masks.made, (outlines, hinters), "all from the cache");
        assert_eq!(scene.instances, first);

        // An emptied atlas needs the masks again, but not the hinting instances.
        caches.masks.reset(1024);
        scene.clear();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        assert!(caches.masks.made.0 > outlines);
        assert_eq!(caches.masks.made.1, hinters);
    }
```

In `the_hud_paints`, after the last assertion:

```rust
        // A repaint with nothing new takes every glyph from the cache, the spaces included.
        let made = caches.masks.made;
        caches.masks.begin_frame();
        scene.clear();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        assert_eq!(caches.masks.made, made);
```

In `masks.rs`, module `tests`:

```rust
    #[test]
    fn the_cache_remembers_glyphs_without_a_mask() {
        let mut cache = MaskCache::new(32);
        let key = Key::Glyph {
            font: 1,
            index: 0,
            glyph: 3,
            size: 20f32.to_bits(),
            coords: 0,
            shape: [0; 10],
            bin: [0, 0],
            hint: true,
        };
        assert!(!cache.is_empty_glyph(&key));
        cache.insert_empty(key.clone());
        assert!(cache.is_empty_glyph(&key));
        assert_eq!(cache.get(&key), None);
        assert!(cache.segments.is_empty() && !cache.overflow);
        cache.reset(32);
        assert!(!cache.is_empty_glyph(&key), "a reset forgets everything");
    }
```

- [ ] **Step 2: Run HEADLESS and see them fail**

Expected: compile errors, `no field made`, `no method is_empty_glyph`.

- [ ] **Step 3: Implement**

In `masks.rs`, add to the imports `use std::collections::HashSet;` (join it with `HashMap`). Above `pub(crate) struct MaskCache`:

```rust
/// What a hinting instance was made for: the font (its blob's id and its index), the bits of
/// the size and the hash of the variation coordinates.
type HinterKey = (u64, u32, u32, u64);

/// Hinting instances kept at most; a page has a few fonts and sizes. Past it all are dropped
/// (a page that animates its font size makes a new one at every step).
const MAX_HINTERS: usize = 64;
```

New fields of `MaskCache`, after `map`:

```rust
    /// Glyphs looked up before that have no mask: no outline (a space), or one that is too large.
    empty: HashSet<Key>,
    /// `None` where the font cannot be hinted. Kept when the atlas is emptied.
    hinters: HashMap<HinterKey, Option<HintingInstance>>,
    /// Outlines extracted and hinting instances made so far.
    #[cfg(test)]
    pub(crate) made: (usize, usize),
```

initialised in `new` with `empty: HashSet::new(), hinters: HashMap::new(), #[cfg(test)] made: (0, 0),`. `reset` gains `self.empty.clear();` after `self.map.clear();`. Replace the free function `glyph_path` by these methods in `impl MaskCache`, after `get`:

```rust
    /// Whether the glyph was found to have no mask.
    pub(crate) fn is_empty_glyph(&self, key: &Key) -> bool {
        self.empty.contains(key)
    }

    /// Remembers that the glyph has no mask.
    pub(crate) fn insert_empty(&mut self, key: Key) {
        self.empty.insert(key);
    }

    /// A glyph's outline at `size` pixels per em: y down, origin at the pen position.
    /// `coords_hash` is the hash of `coords` that the glyph's key has.
    pub(crate) fn glyph_path(
        &mut self,
        font: &peniko::FontData,
        glyph: u32,
        size: f32,
        coords: &[i16],
        coords_hash: u64,
        hint: bool,
    ) -> Option<BezPath> {
        #[cfg(test)]
        {
            self.made.0 += 1;
        }
        let font_ref = FontRef::from_index(font.data.data(), font.index).ok()?;
        let outlines = font_ref.outline_glyphs();
        let outline = outlines.get(GlyphId::new(glyph))?;
        let coords: Vec<NormalizedCoord> = coords
            .iter()
            .map(|c| NormalizedCoord::from_bits(*c))
            .collect();
        let location = LocationRef::new(&coords);
        let mut pen = PathPen(BezPath::new());
        let hinted = if hint {
            let key = (font.data.id(), font.index, size.to_bits(), coords_hash);
            if !self.hinters.contains_key(&key) {
                if self.hinters.len() >= MAX_HINTERS {
                    self.hinters.clear();
                }
                #[cfg(test)]
                {
                    self.made.1 += 1;
                }
                // It runs the font's own programs: far dearer than one glyph's outline.
                let made = HintingInstance::new(&outlines, Size::new(size), location, HINTING);
                self.hinters.insert(key, made.ok());
            }
            self.hinters[&key].as_ref()
        } else {
            None
        };
        match hinted {
            Some(instance) => outline
                .draw(DrawSettings::hinted(instance, false), &mut pen)
                .ok()?,
            None => outline
                .draw(DrawSettings::unhinted(Size::new(size), location), &mut pen)
                .ok()?,
        };
        Some(pen.0)
    }
```

In `scene.rs`, `draw_glyphs`, after `let key = Key::Glyph { .. };`:

```rust
            if self.caches.masks.is_empty_glyph(&key) {
                continue;
            }
```

Call `self.caches.masks.glyph_path(font, glyph.id, size, normalized_coords, coords, hint)` in place of `masks::glyph_path(font, glyph.id, size, normalized_coords, hint)`. The two arms that yield no mask become:

```rust
                            self.warned.once(Unsupported::HugeMask);
                            self.caches.masks.insert_empty(key);
                            None
```
```rust
                        // A glyph without an outline (a space): nothing to draw.
                        None => {
                            self.caches.masks.insert_empty(key);
                            None
                        }
```

The `insert` arm stays: a mask that does not fit is an overflow, not an empty glyph.

- [ ] **Step 4: Run HEADLESS**

Expected: all pass (the 75 earlier tests and 2 new ones).

- [ ] **Step 5: Commit, then run GPU on both machines**

```bash
git add crates/compushady/src/html/painter/masks.rs crates/compushady/src/html/painter/scene.rs
git commit -m "html: spaces and hinting instances are cached between repaints"
```

Run GPU on both machines. Every fidelity number must equal the spec's table ("Fidelity of stage 3"): this task changes no pixel. Then run on both `COMPUSHADY_HTML_GPU=1 cargo test --release -p compushady --features html-reference --test html_fidelity the_hud -- --test-threads=1 --nocapture` and report the `hud ...` timing lines next to the spec's "Redraw cost" table (there: changed, 2.25 to 3.30 ms).

---

### Task 2: The HUD driver and the benchmark example

**Files:**
- Create: `examples/html_hud/hud.rs`, `examples/html_hud_bench.rs`
- Modify: `Cargo.toml`

**Interfaces:**
- Consumes: `HtmlView::{new, draw, update}`, `Page::{load_html, query, set_text, set_style, set_inner_html, bounds, text}`, `CommandList::{write_timestamp, resolve_timestamps}`, `Device::{create_timestamps, timestamp_period_ns, submit}`.
- Produces, for Task 3: `hud::Hud { .. }`, `Hud::VALUES: usize` (33), `Hud::load(page: &mut Page) -> html::Result<Hud>`, `Hud::set(&self, page: &mut Page, values: usize, frame: u64) -> html::Result<()>`.

- [ ] **Step 1: Declare the example**

In `Cargo.toml`, after the `hdr` example:

```toml
[[example]]
name = "html_hud_bench"
required-features = ["html"]
```

- [ ] **Step 2: Write `examples/html_hud/hud.rs`**

```rust
//! The HUD page of the html tests and the 33 values that drive it; shared by the `html_hud`
//! and `html_hud_bench` examples.
#![allow(dead_code)]

use std::time::Duration;

use compushady::html::{NodeHandle, Page, Result};

const PAGE: &str = include_str!("../../tests/fixtures/html/hud.html");
const ROWS: usize = 24;

/// The nodes whose content changes, looked up once.
pub struct Hud {
    /// Speed, altitude, heading, clock, load factor, warning line.
    texts: Vec<NodeHandle>,
    /// Heading, throttle and fuel bars.
    bars: Vec<NodeHandle>,
    /// The telemetry values.
    rows: Vec<NodeHandle>,
}

impl Hud {
    /// How many values the HUD has.
    pub const VALUES: usize = 6 + 3 + ROWS;

    /// Loads the page and fills in the telemetry rows. Call `update` before drawing.
    pub fn load(page: &mut Page) -> Result<Hud> {
        page.load_html(PAGE);
        page.update(Duration::ZERO);
        let node = |page: &Page, selector: &str| -> Result<NodeHandle> {
            Ok(page.query(selector)?.expect("the HUD page has this node"))
        };
        let html: String = (0..ROWS)
            .map(|i| {
                format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>")
            })
            .collect();
        let rows = node(page, "#rows")?;
        page.set_inner_html(rows, &html)?;
        Ok(Hud {
            texts: ["#speed", "#alt", "#hdg", "#clock", "#g", "#warn"]
                .iter()
                .map(|s| node(page, s))
                .collect::<Result<_>>()?,
            bars: ["#hdgbar", "#thr", "#fuel"]
                .iter()
                .map(|s| node(page, s))
                .collect::<Result<_>>()?,
            rows: (0..ROWS)
                .map(|i| node(page, &format!("#t{i}")))
                .collect::<Result<_>>()?,
        })
    }

    /// Changes the first `values` values (texts, then bars, then rows) to those of `frame`:
    /// each one differs from the frame before.
    pub fn set(&self, page: &mut Page, values: usize, frame: u64) -> Result<()> {
        let texts = [
            format!("{:03}", 100 + frame % 800),
            format!("{:05}", 10000 + frame * 7 % 80000),
            format!("{:03}", frame % 360),
            format!("{:02}:{:02}.{}", frame / 600 % 60, frame / 10 % 60, frame % 10),
            format!("{:.1}", 1.0 + (frame % 60) as f32 / 10.0),
            if frame % 2 == 0 { "SYSTEMS NOMINAL" } else { "CHECK SENSOR 07" }.to_string(),
        ];
        for (node, text) in self.texts.iter().zip(&texts).take(values) {
            page.set_text(*node, text)?;
        }
        let left = values.saturating_sub(self.texts.len());
        for (i, node) in self.bars.iter().enumerate().take(left) {
            let percent = (frame + 30 * i as u64) % 101;
            page.set_style(*node, "width", &format!("{percent}%"))?;
        }
        let left = left.saturating_sub(self.bars.len());
        for (i, node) in self.rows.iter().enumerate().take(left) {
            let value = (frame * 7 + i as u64 * 13) % 1000;
            page.set_text(*node, &format!("0.{value:03}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compushady::html::PageDesc;

    /// What the values look like: the texts, and the widths of the bars.
    fn state(hud: &Hud, page: &Page) -> Vec<String> {
        let mut out: Vec<String> = hud.texts.iter().map(|n| page.text(*n).unwrap()).collect();
        for bar in &hud.bars {
            out.push(format!("{:?}", page.bounds(*bar).unwrap().unwrap()[2]));
        }
        out.extend(hud.rows.iter().map(|n| page.text(*n).unwrap()));
        out
    }

    #[test]
    fn as_many_values_change_as_asked() {
        let mut page = Page::new(PageDesc { width: 1920, height: 1080, ..Default::default() });
        let hud = Hud::load(&mut page).unwrap();
        for values in [0, 3, 7, Hud::VALUES] {
            hud.set(&mut page, Hud::VALUES, 10).unwrap();
            page.update(Duration::ZERO);
            let before = state(&hud, &page);
            assert_eq!(before.len(), Hud::VALUES);
            hud.set(&mut page, values, 11).unwrap();
            assert_eq!(page.update(Duration::ZERO), values > 0);
            let after = state(&hud, &page);
            let changed = before.iter().zip(&after).filter(|(a, b)| a != b).count();
            assert_eq!(changed, values);
        }
    }
}
```

- [ ] **Step 3: Write `examples/html_hud_bench.rs`**

```rust
//! What a HUD drawn with `compushady::html` costs, without a window: the HUD page over a
//! target that keeps its contents, at 1920 x 1080 and 3840 x 2160, with 0, 3 and 33 values
//! changed per frame.
//!
//! `cargo run --release -p compushady --features html --example html_hud_bench -- [--backend
//! vulkan|d3d12|metal|wgpu] [--frames N] [--hz N]`. `--hz` starts a frame at that rate, as a
//! display would (phones and headsets clock down between frames); without it the next frame
//! starts when the GPU has finished the last one.
//!
//! Times are milliseconds per frame, median and 95th percentile. *update*: setting the values,
//! style and layout. *draw*: `HtmlView::draw`, which paints and uploads when the page changed
//! and records the command list; with 0 values it only records. *gpu*: between two timestamps
//! around the draw. *wait*: from the submission to the end of the GPU's work, as the CPU sees it.

#[path = "html_hud/hud.rs"]
mod hud;

use std::error::Error;
use std::time::{Duration, Instant};

use compushady::html::{DrawDesc, HtmlDesc, HtmlView};
use compushady::*;
use hud::Hud;

/// Frames run before measuring: they make the masks and grow the atlases.
const WARM_UP: u64 = 60;

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

/// Median and 95th percentile.
fn summary(samples: &mut [f64]) -> Option<(f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    Some((at(0.5), at(0.95)))
}

fn cell(samples: &mut [f64]) -> String {
    summary(samples).map_or("-".into(), |(median, high)| format!("{median:.2} / {high:.2}"))
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let frames: u64 = arg("--frames").map_or(Ok(300), |n| n.parse())?;
    let hz: f64 = arg("--hz").map_or(Ok(0.0), |n| n.parse())?;
    let period = (hz > 0.0).then(|| Duration::from_secs_f64(1.0 / hz));
    let device = Device::best(backend)?;
    println!("{} on {}, {} frames, {}", backend.name(), device.info().name, frames, if hz > 0.0 { format!("{hz} Hz") } else { "unpaced".into() });

    let queries = match device.capabilities().timestamps {
        true => Some(device.create_timestamps(2)?),
        false => None,
    };
    let ticks = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() })?;

    println!("| size | values | update | draw | gpu | wait |");
    println!("|---|---|---|---|---|---|");
    for (width, height, scale) in [(1920, 1080, 1.0), (3840, 2160, 2.0)] {
        let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
        let mut view = HtmlView::new(&device, HtmlDesc { width, height, scale, ..Default::default() })?;
        let hud = Hud::load(&mut view)?;
        let mut frame = 0u64;
        for values in [0, 3, Hud::VALUES] {
            let (mut update, mut draw, mut gpu, mut wait) = (vec![], vec![], vec![], vec![]);
            let mut next = Instant::now();
            for i in 0..WARM_UP + frames {
                if let Some(period) = period {
                    std::thread::sleep(next.saturating_duration_since(Instant::now()));
                    next += period;
                }
                frame += 1;
                let start = Instant::now();
                hud.set(&mut view, values, frame)?;
                view.update(Duration::from_millis(16 * frame));
                let update_ms = ms(start);

                let start = Instant::now();
                let mut list = device.create_command_list()?;
                if let Some(queries) = &queries {
                    list.write_timestamp(queries, 0)?;
                }
                view.draw(&mut list, &target, DrawDesc::default())?;
                if let Some(queries) = &queries {
                    list.write_timestamp(queries, 1)?;
                    list.resolve_timestamps(queries, 0..2, &ticks, 0)?;
                }
                let draw_ms = ms(start);

                let start = Instant::now();
                device.submit(list)?.wait()?;
                let wait_ms = ms(start);
                if i < WARM_UP {
                    continue;
                }
                update.push(update_ms);
                draw.push(draw_ms);
                wait.push(wait_ms);
                if queries.is_some() {
                    let bytes = ticks.readback(16, 0)?;
                    let tick = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                    gpu.push(tick(8).saturating_sub(tick(0)) as f64 * device.timestamp_period_ns() / 1e6);
                }
            }
            println!("| {width} x {height} | {values} | {} | {} | {} | {} |", cell(&mut update), cell(&mut draw), cell(&mut gpu), cell(&mut wait));
        }
    }
    for message in device.debug_messages() {
        eprintln!("{message}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_and_the_95th_percentile() {
        let mut samples: Vec<f64> = (0..=100).rev().map(f64::from).collect();
        assert_eq!(summary(&mut samples), Some((50.0, 95.0)));
        assert_eq!(summary(&mut []), None);
    }
}
```

- [ ] **Step 4: Run its tests on Windows (no device is made)**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html --example html_hud_bench`
Expected: 2 passed. Never run the example itself there.

- [ ] **Step 5: Commit, then measure on Linux and the Mac**

```bash
git add crates/compushady/Cargo.toml crates/compushady/examples/html_hud crates/compushady/examples/html_hud_bench.rs
git commit -m "html: HUD benchmark example"
```

On each machine, for every backend (Linux: vulkan, wgpu; Mac: metal, vulkan, wgpu), the Linux runs under the lock:

```
cargo run --release -p compushady --features html --example html_hud_bench -- --backend <b>
cargo run --release -p compushady --features html --example html_hud_bench -- --backend <b> --hz 90
```

Put every table in the report. A `gpu` column of `-` or of zeros is a finding: say which backend and why.

---

### Task 3: The windowed example

**Files:**
- Create: `examples/html_hud/main.rs`
- Modify: `Cargo.toml`, `src/html/mod.rs`
- Test: `tests/html_events.rs`

**Interfaces:**
- Consumes: Task 2's `hud::Hud`; `utils::window::{App, Event, EventKind, Key, MouseButton, WindowDesc}`.
- Produces: `compushady::html::NamedKey` (public re-export).

- [ ] **Step 1: Write the failing test**

`html::Key` is `keyboard_types::Key`, whose `Named` variant takes a `NamedKey` that `compushady::html` does not export, so an application cannot name Tab or Enter without another dependency. In `tests/html_events.rs` (add `Code, Key, Modifiers, NamedKey` to the `compushady::html` imports):

```rust
#[test]
fn tab_moves_the_focus_and_backspace_edits() {
    let mut page = Page::new(PageDesc::default());
    page.load_html("<input id=a value='one'><input id=b value='two'>");
    page.update(Duration::ZERO);
    let press = |page: &mut Page, key: NamedKey, code: Code| {
        page.key(Key::Named(key), code, true, Modifiers::empty());
        page.key(Key::Named(key), code, false, Modifiers::empty());
    };
    press(&mut page, NamedKey::Tab, Code::Tab);
    page.text_input("x");
    let ids: Vec<_> = page
        .poll_events()
        .into_iter()
        .filter_map(|e| match e {
            HtmlEvent::Input { id, .. } => id,
            _ => None,
        })
        .collect();
    assert_eq!(ids, ["a"]);
    press(&mut page, NamedKey::Tab, Code::Tab);
    press(&mut page, NamedKey::Backspace, Code::Backspace);
    assert!(
        page.poll_events()
            .iter()
            .any(|e| matches!(e, HtmlEvent::Input { id: Some(id), .. } if id == "b"))
    );
}
```

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html --test html_events`
Expected: `unresolved import NamedKey`.

- [ ] **Step 2: Export it**

In `src/html/mod.rs`: `pub use keyboard_types::{Code, Key, Modifiers, NamedKey};`. Run the test again: it passes. If Blitz does something else with Tab or Backspace, report what it does instead of changing the assertion.

- [ ] **Step 3: Declare and write the example**

`Cargo.toml`, next to the benchmark:

```toml
[[example]]
name = "html_hud"
required-features = ["html", "utils-window"]
```

`examples/html_hud/main.rs`:

```rust
//! A HUD in HTML and CSS over a moving scene, in a window.
//!
//! The scene (a horizon) is drawn into a texture every frame and the HUD is drawn over it in
//! the same command list. The HUD's values change 30 times a second whatever the display's
//! rate: the frames in between only record the same draws again. Click the warning line to
//! acknowledge it. Escape closes the window.
//!
//! `cargo run --release -p compushady --features html,utils-window --example html_hud --
//! [--backend vulkan|d3d12|metal|wgpu] [--frames N]` (`--frames` exits after N frames).

mod hud;

use std::collections::VecDeque;
use std::error::Error;
use std::time::{Duration, Instant};

use compushady::html::{Code, DrawDesc, HtmlDesc, HtmlEvent, HtmlView, Key as HtmlKey, Modifiers, NamedKey, PointerButton};
use compushady::utils::window::{App, Event, EventKind, Key, MouseButton, WindowDesc};
use compushady::*;
use hud::Hud;

const FORMAT: Format = Format::B8G8R8A8_UNORM;

/// The HUD page is laid out for this many CSS pixels across.
const PAGE_WIDTH: f32 = 1920.0;

/// At most this many frames on the GPU: `HtmlView::draw` asks for three repaints or fewer.
const IN_FLIGHT: usize = 2;

const HORIZON: &str = r#"
struct Push { size: vec2<f32>, pitch: f32, roll: f32 }
var<immediate> push: Push;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i >> 1u) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn ps(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = (at.xy - push.size * 0.5) / push.size.y;
    let up = p.x * sin(push.roll) - p.y * cos(push.roll) + push.pitch;
    let sky = mix(vec3<f32>(0.55, 0.70, 0.85), vec3<f32>(0.10, 0.25, 0.50), clamp(up * 2.0, 0.0, 1.0));
    let ground = mix(vec3<f32>(0.35, 0.38, 0.25), vec3<f32>(0.12, 0.16, 0.10), clamp(-up * 2.0, 0.0, 1.0));
    return vec4<f32>(select(ground, sky, up > 0.0), 1.0);
}
"#;

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

/// The keys a page uses that are not typed text.
fn named(key: Key) -> Option<(NamedKey, Code)> {
    Some(match key {
        Key::TAB => (NamedKey::Tab, Code::Tab),
        Key::ENTER => (NamedKey::Enter, Code::Enter),
        Key::BACKSPACE => (NamedKey::Backspace, Code::Backspace),
        Key::DELETE => (NamedKey::Delete, Code::Delete),
        Key::LEFT => (NamedKey::ArrowLeft, Code::ArrowLeft),
        Key::RIGHT => (NamedKey::ArrowRight, Code::ArrowRight),
        Key::UP => (NamedKey::ArrowUp, Code::ArrowUp),
        Key::DOWN => (NamedKey::ArrowDown, Code::ArrowDown),
        _ => return None,
    })
}

/// Hands a window event to the page. The page covers the window, so positions are the same.
fn forward(view: &mut HtmlView, e: &Event, mouse: (f32, f32)) {
    match e.kind {
        EventKind::MOUSE_MOVE => view.pointer_move(e.x, e.y),
        EventKind::MOUSE_BUTTON => {
            let button = match e.button() {
                Some(MouseButton::LEFT) => PointerButton::Main,
                Some(MouseButton::RIGHT) => PointerButton::Secondary,
                _ => return,
            };
            if e.pressed() {
                view.pointer_down(e.x, e.y, button);
            } else {
                view.pointer_up(e.x, e.y, button);
            }
        }
        EventKind::WHEEL => view.wheel(mouse.0, mouse.1, e.x, e.y),
        EventKind::KEY => {
            if let Some((key, code)) = e.key().and_then(named) {
                view.key(HtmlKey::Named(key), code, e.pressed(), Modifiers::empty());
            }
        }
        EventKind::TEXT => {
            if let Some(c) = e.text().filter(|c| !c.is_control()) {
                view.text_input(&c.to_string());
            }
        }
        _ => {}
    }
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let backend = arg("--backend").and_then(|b| BackendKind::from_name(&b)).unwrap_or_else(BackendKind::platform_default);
    let max_frames: Option<u64> = arg("--frames").map(|n| n.parse()).transpose()?;
    let device = Device::best(backend)?;
    println!("{} on {}", backend.name(), device.info().name);
    let mut app = App::new()?;
    let id = app.create_window(&device, &WindowDesc { title: "compushady HTML HUD".into(), width: 1280, height: 720, format: FORMAT, ..Default::default() })?;

    let horizon = device.create_rasterizer(
        &shaders::wgsl(HORIZON, "vs"),
        &shaders::wgsl(HORIZON, "ps"),
        RasterizerDesc { rtv_formats: &[FORMAT], push_size: 16, cull: CullMode::None, ..Default::default() },
    )?;
    let mut view = HtmlView::new(&device, HtmlDesc { width: 1280, height: 720, scale: 1280.0 / PAGE_WIDTH, ..Default::default() })?;
    let hud = Hud::load(&mut view)?;
    let warning = view.query("#warn")?.expect("the HUD page has this node");
    let mut acknowledged = false;

    let start = Instant::now();
    let mut target: Option<Texture> = None;
    let mut pending: VecDeque<Fence> = VecDeque::new();
    let (mut frames, mut shown) = (0u64, u64::MAX);
    while app.poll()? {
        let events: Vec<Event> = app.events().iter().filter(|e| e.window == id).copied().collect();
        let Some(window) = app.window(id).filter(|w| w.is_open()) else { break };
        if window.input().key_pressed(Key::ESCAPE) {
            break;
        }
        let (width, height) = window.size();
        if width == 0 || height == 0 || window.swapchain().is_none() {
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        if target.as_ref().is_none_or(|t| (t.info().width(), t.info().height()) != (width, height)) {
            target = Some(device.create_texture(TextureDesc::d2(width, height, FORMAT))?);
            view.resize(width, height, width as f32 / PAGE_WIDTH);
        }
        let target = target.as_ref().expect("made above");

        // Input and values first, then `update`, then `draw`.
        let mouse = window.input().mouse_position().unwrap_or_default();
        for e in &events {
            forward(&mut view, e, mouse);
        }
        for event in view.poll_events() {
            match event {
                HtmlEvent::Click { id: Some(id), .. } if id == "warn" => acknowledged = !acknowledged,
                HtmlEvent::Cursor(icon) => {
                    window.set_cursor_visible(icon.is_some());
                    window.set_cursor(icon.unwrap_or_default());
                }
                _ => {}
            }
        }
        let now = start.elapsed();
        let tick = now.as_millis() as u64 * 30 / 1000;
        if tick != shown {
            shown = tick;
            hud.set(&mut view, Hud::VALUES, tick)?;
            view.set_text(warning, if acknowledged { "ACKNOWLEDGED" } else { "CLICK TO ACKNOWLEDGE" })?;
        }
        view.update(now);

        while pending.len() >= IN_FLIGHT {
            pending.pop_front().expect("not empty").wait()?;
        }
        let mut list = device.create_command_list()?;
        let t = now.as_secs_f32();
        let push: Vec<u8> = [width as f32, height as f32, (t * 0.5).sin() * 0.15, (t * 0.3).sin() * 0.4].iter().flat_map(|f| f.to_le_bytes()).collect();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(target, Load::Clear([0.0, 0.0, 0.0, 1.0]), true)], depth: None })?;
        list.draw(&horizon, 3, 1, 0, 0, &push)?;
        list.end_render()?;
        view.draw(&mut list, target, DrawDesc::default())?;
        pending.push_back(device.submit(list)?);
        window.present(target, 0, 0)?;

        frames += 1;
        if max_frames.is_some_and(|m| frames >= m) {
            break;
        }
    }
    println!("{frames} frames in {:.1} s", start.elapsed().as_secs_f32());
    Ok(())
}
```

- [ ] **Step 4: Build on Windows, do not run**

Run: `CARGO_TARGET_DIR=F:/cs-html-target cargo check -j 3 -p compushady --features html,utils-window --example html_hud`
Expected: no error and no warning from the two new files.

- [ ] **Step 5: Commit and run on the Mac**

```bash
git add crates/compushady/Cargo.toml crates/compushady/src/html/mod.rs crates/compushady/tests/html_events.rs crates/compushady/examples/html_hud/main.rs
git commit -m "html: HUD example in a window; NamedKey exported"
```

On the Mac (windows opened over ssh do appear there; the screen cannot be captured, the last presented frame can):

```
COMPUSHADY_METAL_SHOT=../hud.ppm COMPUSHADY_DEBUG=1 cargo run --release -p compushady --features html,utils-window --example html_hud -- --backend metal --frames 300
```

Copy `hud.ppm` back, convert it to PNG in the scratchpad and look at it: the horizon behind, the HUD's panels, text, bars and crosshair over it, upright and complete. Report the frame rate printed. Keep the image out of git and give its path in the report: the controller shows it to the user.

The Linux machine has no display: only build the example there.

---

### Task 4: D3D12 on the software adapter

**Files:**
- Modify: `tests/html_common/mod.rs`
- Modify if D3D12 shows a defect: `src/html/painter/gpu.rs`

**Interfaces:**
- Consumes: `AdapterSelector::Index`, `BackendOptions { adapter, debug, .. }`, `DeviceInfo::is_hardware`.
- Produces: `COMPUSHADY_HTML_WARP=1` runs the html GPU tests on D3D12's software adapter only.

Windows lists its software adapter ("Microsoft Basic Render Driver") after the hardware ones, and with `BackendOptions::adapter` compushady opens only the adapter asked for. Going from high indexes down finds it without opening the GPU.

- [ ] **Step 1: Add the device to `html_common`**

Add `AdapterSelector` to the `compushady` imports, and to the module comment: `COMPUSHADY_HTML_WARP=1 runs them on D3D12's software adapter instead, which leaves the GPU alone.` Before `devices`:

```rust
/// D3D12's software adapter (WARP). The adapters are asked for one by one from the last: the
/// software one is listed last, so no GPU is opened. `None` when the last one is a GPU.
fn software(debug: bool) -> Option<Device> {
    for index in (0..16).rev() {
        let options = BackendOptions {
            debug,
            adapter: Some(AdapterSelector::Index(index)),
            ..Default::default()
        };
        let devices = Device::discover_with(BackendKind::D3D12, options).ok()?;
        if let Some(device) = devices.into_iter().next() {
            return (!device.info().is_hardware).then_some(device);
        }
    }
    None
}
```

At the top of `devices()`:

```rust
    if std::env::var("COMPUSHADY_HTML_WARP").as_deref() == Ok("1") {
        let debug = std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() == Ok("1");
        let device = software(debug).expect("COMPUSHADY_HTML_WARP=1 but no D3D12 software adapter");
        eprintln!("GPU tests: running on D3D12, {}", device.info().name);
        return vec![device];
    }
```

- [ ] **Step 2: Run one small test first**

Run on Windows: `CARGO_TARGET_DIR=F:/cs-html-target COMPUSHADY_HTML_WARP=1 COMPUSHADY_TEST_DEBUG=1 cargo test -j 3 -p compushady --features html-reference --test html_fidelity rectangles -- --test-threads=1 --nocapture`
Expected: the line names "Microsoft Basic Render Driver". If it names anything else, or the test panics with "no D3D12 software adapter", stop and report: do not try another adapter.

- [ ] **Step 3: Run all of them**

Same command with `--test html_view --test html_fidelity` and no filter. WARP is slow: allow 20 minutes.

A failure here is a first contact between this painter and D3D12. Find the cause with superpowers:systematic-debugging before changing anything: reduce it to the smallest document, read the pixel values and the debug layer's messages, and name the HLSL or the state that is wrong. A fix stays inside `src/html/`; if the defect is in compushady's D3D12 backend, report it as a concern with the reduced case and leave the backend alone. After a fix, HEADLESS and GPU on both machines must still pass.

Fidelity bounds are shared by all devices. If WARP exceeds one, show the cause by pixel values; raise the bound only for D3D12 (`device.backend() == BackendKind::D3D12`) and only for a proven rounding difference.

- [ ] **Step 4: Commit**

```bash
git add crates/compushady/tests/html_common/mod.rs
git commit -m "html tests: D3D12 on the software adapter"
```

A painter fix is its own commit, `html: <what was wrong> on D3D12`. The report has every fidelity line, the two "result ok" lines and the count of debug layer messages (expected 0).

---

### Task 5: The Quest 2

**Files:**
- Modify: `Cargo.toml` (a dev-dependency)

**Interfaces:**
- Consumes: Task 2's benchmark, the GPU tests.
- Produces: the numbers Task 6 decides on and Task 7 documents.

**Gate:** the controller asks the user before dispatching the steps that touch the headset (3 and 4): "The Quest 2 is attached. May I run the HUD tests and benchmark on it now (about 10 minutes, nothing installed)?" Without a yes, do steps 1 and 2, record in the ledger that the Quest is not measured, and go on with Task 7; Task 6 is then skipped.

- [ ] **Step 1: Let the dev-dependencies build for Android**

In `Cargo.toml`, after the `[dev-dependencies]` section:

```toml
# winit does not build for Android without one of its activity features.
[target.'cfg(target_os = "android")'.dev-dependencies]
winit = { version = "0.30", features = ["android-native-activity"] }
```

- [ ] **Step 2: Build (Windows, Git Bash)**

```bash
N="$ANDROID_HOME/ndk/27.2.12479018/toolchains/llvm/prebuilt/windows-x86_64/bin"
export CARGO_TARGET_DIR=F:/cs-html-android-target
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$N/aarch64-linux-android30-clang.cmd"
export CC_aarch64_linux_android="$N/aarch64-linux-android30-clang.cmd"
export CXX_aarch64_linux_android="$N/aarch64-linux-android30-clang++.cmd"
export AR_aarch64_linux_android="$N/llvm-ar.exe"
cargo build -j 3 --locked --release --target aarch64-linux-android -p compushady --no-default-features --features vulkan,html --example html_hud_bench
cargo test -j 3 --locked --release --no-run --target aarch64-linux-android -p compushady --no-default-features --features vulkan,html-reference --test html_view --test html_fidelity
```

Commit: `git add crates/compushady/Cargo.toml && git commit -m "Dev-dependencies build for Android"`.

The executables need `libc++_shared.so` (SPIRV-Cross is C++): it is pushed next to them from `<ndk>/toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/lib/aarch64-linux-android/` and found through `LD_LIBRARY_PATH=.`.

- [ ] **Step 3: Run the tests on the headset (after the user's yes)**

```bash
export MSYS_NO_PATHCONV=1
S=<quest-serial>; D=/data/local/tmp/cs-html
adb -s $S shell "dumpsys power | grep -m1 mWakefulness=; mkdir -p $D"
adb -s $S push <html_view> $D/view; adb -s $S push <html_fidelity> $D/fidelity; adb -s $S push <html_hud_bench> $D/bench
adb -s $S push <libc++_shared.so> $D/
adb -s $S shell "cd $D && chmod 755 view fidelity bench && LD_LIBRARY_PATH=. COMPUSHADY_HTML_GPU=1 ./view --test-threads=1 --nocapture 2>&1 | tail -40"
adb -s $S shell "cd $D && LD_LIBRARY_PATH=. COMPUSHADY_HTML_GPU=1 ./fidelity --test-threads=1 --nocapture 2>&1 | grep -E 'fidelity|hud|test result|panicked'"
```

There are no validation layers on the headset. The machine's fonts differ, so text may measure a little differently; arcs and gradients should not. A failure is handled as in Task 4.

- [ ] **Step 4: Run the benchmark, then clean up**

```bash
adb -s $S shell "cd $D && export LD_LIBRARY_PATH=. && ./bench --frames 300; ./bench --frames 300 --hz 72; cat /sys/class/kgsl/kgsl-3d0/gpuclk 2>/dev/null"
adb -s $S shell "rm -rf $D; ls /data/local/tmp"
```

Run each twice and report all tables; if the two runs differ by more than 15%, say so and run a third. Report whether the headset was asleep (its clocks are then lower than in an app, so the numbers are an upper bound).

---

### Task 6: Instances as flat varyings, if the Quest says so

**Files:**
- Modify: `src/html/painter/gpu.rs` (only if adopted)

**Interfaces:**
- Consumes: Task 5's build and run commands, Task 2's benchmark.
- Produces: nothing other tasks use.

The page shader loads the instance's eight `vec4` from a storage buffer in every fragment. A tile GPU may be faster when the vertex shader reads them once and passes them on. This task measures it and keeps the faster shader.

- [ ] **Step 1: Write the variant**

In `PAGE_WGSL`, the varyings become:

```wgsl
// The instance is read once per vertex and handed to its pixels unchanged.
struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) rect: vec4<f32>,
    @location(2) @interpolate(flat) radii: vec4<f32>,
    @location(3) @interpolate(flat) lin: vec4<f32>,
    @location(4) @interpolate(flat) misc: vec4<f32>,
    @location(5) @interpolate(flat) color: vec4<f32>,
    @location(6) @interpolate(flat) clip: vec4<f32>,
    @location(7) @interpolate(flat) mask: vec4<f32>,
    @location(8) @interpolate(flat) refs: vec4<f32>,
}
```

In `vs`, in place of `out.index = index;`:

```wgsl
    out.rect = i.rect;
    out.radii = i.radii;
    out.lin = i.lin;
    out.misc = i.misc;
    out.color = i.color;
    out.clip = i.clip;
    out.mask = i.mask;
    out.refs = i.refs;
```

In `ps`, in place of `let i = instance_at(in.index);`:

```wgsl
    let i = Instance(in.rect, in.radii, in.lin, in.misc, in.color, in.clip, in.mask, in.refs);
```

Run HEADLESS: `the_shaders_compile` covers SPIR-V and DXIL.

- [ ] **Step 2: Measure both, alternating**

Build the benchmark from the commit before and from the variant, name them `bench-a` and `bench-b`, and run a, b, a, b on the Quest (`--frames 300 --hz 72`; under Task 5's yes), on Linux (vulkan, wgpu) and on the Mac (metal), 1920 x 1080 and 3840 x 2160. Compare the medians of the `gpu` column.

- [ ] **Step 3: Decide by this rule**

Adopt the variant when both its Quest runs beat both runs of the current shader by 5% or more of GPU time at 0 changed values (the page pass alone), and no desktop backend is more than 5% slower. Otherwise restore `gpu.rs` and keep the numbers for Task 7.

- [ ] **Step 4: If adopted, verify and commit**

HEADLESS, GPU on both machines, Task 4's WARP run and Task 5's fidelity run must all pass with unchanged numbers.

```bash
git add crates/compushady/src/html/painter/gpu.rs
git commit -m "html: instances reach the pixels as flat varyings"
```

---

### Task 7: Docs, spec and full verification

**Files:**
- Modify: `src/html/mod.rs` (module docs), `README.md`, `docs/superpowers/specs/2026-12-15-compushady-html-design.md`

**Interfaces:**
- Consumes: the reports of tasks 1 to 6.

- [ ] **Step 1: Module docs**

After the "Repaints" section of `src/html/mod.rs`, a section `# Cost` of at most 12 lines: what a frame costs without a change and with 3 and 33 changed values (the measured ranges, desktop and Quest), that `update` may be called at a lower rate than `draw`, and the command line of `html_hud_bench`. Name the two examples in the second paragraph of the module docs.

- [ ] **Step 2: README**

After the sentence that ends with `cargo run -p compushady --example mandelbrot`, add: `` `html_hud` (with `--features html,utils-window`) draws an HTML and CSS HUD over a moving scene. ``

- [ ] **Step 3: Spec**

- Status line: stage 4 implemented; D3D12 run on the software adapter only (or what Task 4 found); Quest measured, or not.
- "Mask atlas": glyphs without an outline are remembered and hinting instances are kept per font and size (at most 64), with the cost before and after.
- "Testing": the benchmark's tables (machine, backend, size, values, update, draw, gpu, wait), replacing "Redraw cost"; the Quest's and D3D12's fidelity lines; the numbers of Task 6 with the decision.
- The table of step 2 in "Order of work": the D3D12 (software) and Android/Quest rows, from what ran. Step 5 marked done.
- "Risks", CPU floor: the new Quest numbers in place of "the Quest is not measured yet".
- "Public API": `NamedKey`.

Every number is copied from a report; a row that was not run says "not run".

- [ ] **Step 4: Full verification (Windows)**

```
CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html-reference --lib html::
CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html-reference --test html_dom --test html_events --test html_resources --test html_reference --test html_view --test html_fidelity
CARGO_TARGET_DIR=F:/cs-html-target cargo test -j 3 -p compushady --features html --example html_hud_bench
CARGO_TARGET_DIR=F:/cs-html-target cargo check -j 3 -p compushady --features html,utils-window --examples
CARGO_TARGET_DIR=F:/cs-html-target cargo check -j 3 -p compushady
CARGO_TARGET_DIR=F:/cs-html-target cargo doc -j 3 -p compushady --features html --no-deps
```

Expected: all pass, no new warning. Then GPU on Linux and the Mac on the final code commit.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady/src/html/mod.rs README.md docs/superpowers/specs/2026-12-15-compushady-html-design.md
git commit -m "html: what a HUD costs; spec for stage 4"
```

## After this stage

- Stage 5: the C ABI library and the Python package `compushady.html` (spec, item 6).
- D3D12 on a real GPU, when the Windows machine's is free.
- An OpenXR quad layer example for the headset, if wanted.
