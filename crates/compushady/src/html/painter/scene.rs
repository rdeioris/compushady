//! Blitz's paint commands turned into instances. No GPU here.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyrender::{
    AntiAliasing, BoxShadowKind, Filter, Glyph, GlyphPixelSnap, MaskMode, NonUniformRoundedRect,
    NormalizedCoord, PaintRef, PaintScene, RenderContext,
};
use kurbo::{Affine, BezPath, Join, Rect, Shape, Stroke, StrokeOpts, Vec2};
use peniko::{BlendMode, Color, Compose, Fill, FontData, StyleRef};

use super::masks::{self, Entry, Key};
use super::paints::{self, GradientPaint};
use super::{
    Caches, INSTANCE_FLOATS, Instance, KIND_FILL, KIND_LAYER, KIND_MASK, KIND_SHADOW, KIND_STROKE,
    Scene, Surface, Unsupported, Warned, shadows,
};
use crate::html::Page;

/// Masks wider or taller than this are not made (they would not fit any atlas).
const MAX_MASK: i32 = 4096;

#[derive(Clone, Copy)]
struct Clip {
    /// The bounding rectangle of the clip, in page pixels.
    rect: [f32; 4],
    /// The innermost of its clip records (see `Scene::record`), 0 for none.
    chain: f32,
    /// What the groups that could not be isolated fade their contents by.
    alpha: f32,
}

/// What colours an instance: a premultiplied colour, times a record's when there is one.
#[derive(Clone, Copy)]
struct Painted {
    color: [f32; 4],
    paint: f32,
}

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

struct SceneBuilder<'a> {
    caches: &'a mut Caches,
    warned: &'a mut Warned,
    scene: &'a mut Scene,
    clips: Vec<Clip>,
    /// The surfaces being painted: the page, then the groups open inside it.
    open: Vec<Open>,
    /// Finished groups: depth, origin, instances.
    done: Vec<(u32, [i32; 2], Vec<f32>)>,
    /// For each pushed layer, whether it is a group.
    stack: Vec<bool>,
}

/// Paints `page` into `scene`.
pub(crate) fn build(
    page: &mut Page,
    caches: &mut Caches,
    warned: &mut Warned,
    scene: &mut Scene,
) {
    let desc = page.desc();
    let whole = Clip {
        rect: [0.0, 0.0, desc.width as f32, desc.height as f32],
        chain: 0.0,
        alpha: 1.0,
    };
    for layers in &mut caches.layers {
        layers.begin_build();
    }
    let mut builder = SceneBuilder {
        caches,
        warned,
        scene,
        clips: vec![whole],
        open: vec![Open::default()],
        done: Vec::new(),
        stack: Vec::new(),
    };
    page.paint(&mut builder);
    let SceneBuilder {
        mut open,
        mut done,
        scene,
        ..
    } = builder;
    debug_assert_eq!(open.len(), 1, "a group was left open");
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
}

fn coeffs(transform: Affine) -> [f32; 6] {
    transform.as_coeffs().map(|c| c as f32)
}

/// Translation and positive scale only: rectangles stay axis-aligned rectangles.
fn axis_aligned(t: &[f32; 6]) -> bool {
    t[1] == 0.0 && t[2] == 0.0 && t[0] > 0.0 && t[3] > 0.0
}

fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

fn radii_of(rounded: &kurbo::RoundedRect) -> [f32; 4] {
    let r = rounded.radii();
    [
        r.top_left as f32,
        r.top_right as f32,
        r.bottom_right as f32,
        r.bottom_left as f32,
    ]
}

fn rect_of(rect: Rect) -> [f32; 4] {
    let r = rect.abs();
    [r.x0 as f32, r.y0 as f32, r.x1 as f32, r.y1 as f32]
}

/// Where a glyph's origin lands: its whole pixel, its sub-pixel position as a bin (`bin / n`
/// of a pixel, `n` positions along x and four along y) and that position as a fraction.
/// `x` and `y` are the origin in page pixels; `upright` is the reference's condition for
/// snapping (no rotation or skew, positive x scale); `snap_baseline` is `GlyphPixelSnap`'s.
type Placed = (f32, f32, [u8; 2], [f32; 2]);

fn place(x: f32, y: f32, positions_x: f32) -> Placed {
    let (pen_x, pen_y) = (x.floor(), y.floor());
    // The small bias keeps a position that sits exactly on the grid from falling to the bin below.
    let bin = |fraction: f32, n: f32| (fraction * n + 0.01).floor().clamp(0.0, n - 1.0);
    let (bx, by) = (bin(x - pen_x, positions_x), bin(y - pen_y, 4.0));
    (
        pen_x,
        pen_y,
        [bx as u8, by as u8],
        [bx / positions_x, by / 4.0],
    )
}

/// Skia style, as `GlyphOriginSnap::skia` of `anyrender_vello_cpu`: x to the nearest quarter of
/// a pixel, the baseline to the nearest pixel.
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn snap(x: f32, y: f32, _ppem: f32, upright: bool, snap_baseline: bool) -> Placed {
    let x = if upright {
        (x * 4.0 + 0.5).floor() / 4.0
    } else {
        x
    };
    let y = if upright && snap_baseline {
        (y + 0.5).floor()
    } else {
        y
    };
    place(x, y, 4.0)
}

/// CoreGraphics style, as `GlyphOriginSnap::core_graphics`: x floored to a grid of
/// `ceil(100 / (3 ppem))` (at most 5) positions per pixel, the baseline moved down to the next
/// pixel (with a tolerance of 1/1024). The reference also raises emboldened glyphs; embolden is
/// not drawn here, so nothing is lifted.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn snap(x: f32, y: f32, ppem: f32, upright: bool, snap_baseline: bool) -> Placed {
    if !(upright && ppem.is_finite() && ppem > 0.0) {
        return place(x, y, 4.0);
    }
    let n = (100.0 / (3.0 * ppem)).ceil().min(5.0);
    let x = (x * n).floor() / n;
    let y = if snap_baseline {
        (y - 1.0 / 1024.0).ceil()
    } else {
        y
    };
    place(x, y, n)
}

/// Accuracy, in the shape's own space, of turning a shape into Bézier segments (`to_path`,
/// `path_elements`) for `transform`: 0.1 device pixels, as the reference's 0.1. Flattening the
/// segments into lines is `masks::TOLERANCE`, in page pixels.
fn tolerance(transform: Affine) -> f64 {
    let scale = transform.determinant().abs().sqrt();
    if scale.is_finite() && scale > 1e-6 {
        0.1 / scale
    } else {
        0.1
    }
}

/// Tolerance of the stroke expansion in the shape's own space, as the CPU reference has it
/// (vello_cpu's `flatten::stroke`): 0.25 over the larger axis scale, never more than 0.25.
fn stroke_tolerance(transform: Affine) -> f64 {
    let c = transform.as_coeffs();
    let scale = c[0].abs().max(c[3].abs()).max(1.0);
    if scale.is_finite() {
        0.25 / scale
    } else {
        0.25
    }
}

impl SceneBuilder<'_> {
    fn clip(&self) -> Clip {
        *self.clips.last().expect("the page clip is never popped")
    }

    /// `to_page` takes the brush's space to page pixels. `None` for what is not drawn.
    fn paint(&mut self, paint: PaintRef<'_>, alpha: f32, to_page: Affine) -> Option<Painted> {
        let alpha = alpha * self.clip().alpha;
        if alpha <= 0.0 {
            return None;
        }
        let color: Color = match paint {
            PaintRef::Solid(color) => color,
            PaintRef::Gradient(gradient) => match paints::gradient(gradient, to_page)? {
                GradientPaint::Solid(color) if paints::two_centred(gradient) => {
                    self.warned.once(Unsupported::FocalGradient);
                    color
                }
                GradientPaint::Solid(color) => color,
                GradientPaint::Record(record) => {
                    return Some(Painted {
                        color: [alpha; 4],
                        paint: self.scene.record(&record),
                    });
                }
            },
            PaintRef::Image(brush) => {
                let Some(entry) = self.caches.images.get_or_insert(brush.image) else {
                    if self.caches.images.full || self.caches.images.huge {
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
            _ => {
                self.warned.once(Unsupported::CustomPaint);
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

    fn push(&mut self, mut instance: Instance) {
        let clip = self.clip();
        if clip.rect[0] >= clip.rect[2] || clip.rect[1] >= clip.rect[3] {
            return;
        }
        // Nothing of it can show inside the clip: leave it out.
        let t = instance.transform;
        let reach = instance.stroke * t.iter().take(4).fold(0.0f32, |m, c| m.max(c.abs()));
        let corners = [
            [instance.rect[0], instance.rect[1]],
            [instance.rect[2], instance.rect[1]],
            [instance.rect[0], instance.rect[3]],
            [instance.rect[2], instance.rect[3]],
        ];
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for c in corners {
            let x = c[0] * t[0] + c[1] * t[2] + t[4];
            let y = c[0] * t[1] + c[1] * t[3] + t[5];
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        if x1 + reach <= clip.rect[0]
            || x0 - reach >= clip.rect[2]
            || y1 + reach <= clip.rect[1]
            || y0 - reach >= clip.rect[3]
        {
            return;
        }
        instance.clip = clip.rect;
        instance.clips = clip.chain;
        instance.write(&mut self.open.last_mut().expect("the page").instances);
    }

    fn rounded_rect(
        &mut self,
        rect: [f32; 4],
        radii: [f32; 4],
        transform: [f32; 6],
        painted: Painted,
        stroke: Option<f32>,
    ) {
        // A plain rectangle without rotation or skew goes in page pixels with the identity
        // transform: the shader then covers each pixel by its area inside the rectangle.
        let (rect, transform) = if stroke.is_none()
            && radii == [0.0; 4]
            && transform[1] == 0.0
            && transform[2] == 0.0
        {
            let (x0, x1) = (
                rect[0] * transform[0] + transform[4],
                rect[2] * transform[0] + transform[4],
            );
            let (y0, y1) = (
                rect[1] * transform[3] + transform[5],
                rect[3] * transform[3] + transform[5],
            );
            // No area, nothing to cover (a box of width 0, or `scaleX(0)`).
            if x0 == x1 || y0 == y1 {
                return;
            }
            (
                [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)],
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            )
        } else {
            (rect, transform)
        };
        self.push(Instance {
            rect,
            radii,
            transform,
            stroke: stroke.unwrap_or(0.0),
            kind: if stroke.is_some() {
                KIND_STROKE
            } else {
                KIND_FILL
            },
            color: painted.color,
            clip: [0.0; 4],
            mask: [0.0; 4],
            paint: painted.paint,
            clips: 0.0,
            extra: 0.0,
        });
    }

    fn mask(&mut self, entry: Entry, x: i32, y: i32, even_odd: bool, painted: Painted) {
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
            color: painted.color,
            clip: [0.0; 4],
            mask: [
                entry.x as f32,
                entry.y as f32,
                if even_odd { 1.0 } else { 0.0 },
                0.0,
            ],
            paint: painted.paint,
            clips: 0.0,
            extra: 0.0,
        });
    }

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
        let entry = match self.caches.masks.get(&key) {
            Some(entry) => entry,
            None => self.caches.masks.insert(key, polygons, bounds, [0, 0])?,
        };
        Some((entry, bounds))
    }

    /// Fills a path given in page pixels.
    fn path(&mut self, path: &BezPath, fill: Fill, painted: Painted) {
        let polygons = masks::polygons(path);
        if let Some(rect) = masks::as_rect(&polygons) {
            self.rounded_rect(rect, [0.0; 4], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], painted, None);
            return;
        }
        let Some(bounds) = masks::bounds(&polygons) else {
            return;
        };
        let clip = self.clip().rect;
        if bounds[0] as f32 >= clip[2]
            || bounds[2] as f32 <= clip[0]
            || bounds[1] as f32 >= clip[3]
            || bounds[3] as f32 <= clip[1]
        {
            return;
        }
        let even_odd = fill == Fill::EvenOdd;
        let Some((entry, bounds)) = self.path_mask(&polygons, even_odd) else {
            return;
        };
        self.mask(entry, bounds[0], bounds[1], even_odd, painted);
    }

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

    /// Starts a layer whose contents are not drawn.
    fn hide(&mut self) {
        self.clips.push(Clip {
            rect: [0.0; 4],
            chain: 0.0,
            alpha: 1.0,
        });
        self.stack.push(false);
    }

    /// Starts a group in the current clip. False when it cannot be isolated: its contents are
    /// then faded one by one.
    fn push_group(&mut self, alpha: f32) -> bool {
        let r = self.clip().rect;
        let bounds = [r[0].floor(), r[1].floor(), r[2].ceil(), r[3].ceil()].map(|v| v as i32);
        let (width, height) = (bounds[2] - bounds[0], bounds[3] - bounds[1]);
        let atlas = &mut self.caches.layers[self.open.len() % 2];
        // A group of alpha 0 shows nothing: it takes no place.
        let visible = width > 0 && height > 0 && alpha > 0.0;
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
}

impl RenderContext for SceneBuilder<'_> {}

impl PaintScene for SceneBuilder<'_> {
    fn reset(&mut self) {
        self.scene.clear();
        self.clips.truncate(1);
        self.open.truncate(1);
        self.open[0].instances.clear();
        self.done.clear();
        self.stack.clear();
        for layers in &mut self.caches.layers {
            layers.begin_build();
        }
    }

    fn push_layer(
        &mut self,
        fill: Fill,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    ) {
        let blend: BlendMode = blend.into();
        if filter.is_some() || backdrop_filter.is_some() {
            self.warned.once(Unsupported::Filter);
        }
        // `background-clip: text` draws its text in such a layer to mask what is under it.
        if blend.compose == Compose::DestIn {
            self.warned.once(Unsupported::MaskLayer);
            self.hide();
            return;
        }
        // Every other mode (`plus-lighter` included) is drawn as source over.
        if blend != BlendMode::default() {
            self.warned.once(Unsupported::Blend);
        }
        self.push_clip(fill, transform, clip);
        // `isolation: isolate` comes as an opacity one step below 1.
        let group = alpha < 1.0 - f32::EPSILON && self.push_group(alpha.max(0.0));
        self.stack.push(group);
    }

    fn push_clip_layer(&mut self, fill: Fill, transform: Affine, clip: &impl Shape) {
        self.push_clip(fill, transform, clip);
        self.stack.push(false);
    }

    fn push_mask_layer(
        &mut self,
        _fill: Fill,
        _mode: MaskMode,
        _transform: Affine,
        _clip: &impl Shape,
    ) {
        self.warned.once(Unsupported::MaskLayer);
        self.hide();
    }

    fn pop_layer(&mut self) {
        let Some(group) = self.stack.pop() else {
            return;
        };
        if group {
            self.pop_group();
        }
        self.clips.pop();
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        _anti_aliasing: AntiAliasing,
    ) {
        let to_page = transform * brush_transform.unwrap_or_default();
        let Some(painted) = self.paint(brush.into(), 1.0, to_page) else {
            return;
        };
        let width = style.width as f32;
        let rounded = shape.as_rect().map(|r| (rect_of(r), [0.0; 4])).or_else(|| {
            shape
                .as_rounded_rect()
                .map(|r| (rect_of(r.rect()), radii_of(&r)))
        });
        if let Some((rect, radii)) = rounded {
            // Sharp corners need a miter join; round corners (radius at least half the width) any join.
            let sharp_ok = style.join == Join::Miter && radii.iter().all(|r| *r == 0.0);
            let round_ok = radii.iter().all(|r| *r >= width * 0.5);
            if style.dash_pattern.is_empty() && (sharp_ok || round_ok) {
                self.rounded_rect(rect, radii, coeffs(transform), painted, Some(width));
                return;
            }
        }
        let outline = kurbo::stroke(
            shape.path_elements(tolerance(transform)),
            style,
            &StrokeOpts::default(),
            stroke_tolerance(transform),
        );
        self.path(&(transform * outline), Fill::NonZero, painted);
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        _anti_aliasing: AntiAliasing,
    ) {
        let to_page = transform * brush_transform.unwrap_or_default();
        let Some(painted) = self.paint(brush.into(), 1.0, to_page) else {
            return;
        };
        if let Some(rect) = shape.as_rect() {
            self.rounded_rect(rect_of(rect), [0.0; 4], coeffs(transform), painted, None);
        } else if let Some(rounded) = shape.as_rounded_rect() {
            self.rounded_rect(
                rect_of(rounded.rect()),
                radii_of(&rounded),
                coeffs(transform),
                painted,
                None,
            );
        } else {
            self.path(
                &(transform * shape.to_path(tolerance(transform))),
                style,
                painted,
            );
        }
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'s mut self,
        font: &'a FontData,
        font_size: f32,
        pixel_snap: GlyphPixelSnap,
        normalized_coords: &'a [NormalizedCoord],
        embolden: Vec2,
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
        if embolden != Vec2::ZERO {
            self.warned.once(Unsupported::Embolden);
        }
        let Some(painted) = self.paint(brush.into(), brush_alpha, transform) else {
            return;
        };
        let t = coeffs(transform);
        let upright = t[1] == 0.0 && t[2] == 0.0 && t[0] > 0.0 && t[3] != 0.0 && t[3].is_finite();
        // The CPU reference hints only under a uniform positive scale, and then at the scaled size.
        let hint = pixel_snap.hints() && upright && t[0] == t[3];
        let snap_baseline = pixel_snap.snaps_baseline();
        let ppem = font_size * t[3].abs();
        let glyph_coeffs = glyph_transform
            .map(coeffs)
            .unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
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
            // The pen position in page pixels, snapped like the CPU reference.
            let x = t[0] * glyph.x + t[2] * glyph.y + t[4];
            let y = t[1] * glyph.x + t[3] * glyph.y + t[5];
            let (pen_x, pen_y, bin, offset) = snap(x, y, ppem, upright, snap_baseline);
            let key = Key::Glyph {
                font: font.data.id(),
                index: font.index,
                glyph: glyph.id,
                size: font_size.to_bits(),
                coords,
                shape,
                bin,
                hint,
            };
            if self.caches.masks.is_empty_glyph(&key) {
                continue;
            }
            let entry = match self.caches.masks.get(&key) {
                Some(entry) => Some(entry),
                None => {
                    let (size, outline_transform) = if hint {
                        (font_size * t[0], Affine::IDENTITY)
                    } else {
                        (font_size, linear)
                    };
                    let fraction = Affine::translate((offset[0] as f64, offset[1] as f64));
                    let path = self
                        .caches
                        .masks
                        .glyph_path(font, glyph.id, size, normalized_coords, coords, hint)
                        .map(|p| {
                            fraction * outline_transform * glyph_transform.unwrap_or_default() * p
                        });
                    let polygons = path.as_ref().map(masks::polygons).unwrap_or_default();
                    match masks::bounds(&polygons) {
                        Some(bounds)
                            if bounds[2] - bounds[0] > MAX_MASK
                                || bounds[3] - bounds[1] > MAX_MASK =>
                        {
                            self.warned.once(Unsupported::HugeMask);
                            self.caches.masks.insert_empty(key);
                            None
                        }
                        Some(bounds) => {
                            self.caches
                                .masks
                                .insert(key, &polygons, bounds, [bounds[0], bounds[1]])
                        }
                        // A glyph without an outline (a space): nothing to draw.
                        None => {
                            self.caches.masks.insert_empty(key);
                            None
                        }
                    }
                }
            };
            if let Some(entry) = entry {
                self.mask(
                    entry,
                    pen_x as i32 + entry.off_x,
                    pen_y as i32 + entry.off_y,
                    false,
                    painted,
                );
            }
        }
    }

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
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::html::PageDesc;
    use crate::html::painter::masks::MaskCache;
    use crate::html::painter::INSTANCE_FLOATS;

    fn paint(html: &str) -> (Vec<Instance>, MaskCache, Scene) {
        paint_scaled(html, 1.0)
    }

    fn paint_scaled(html: &str, scale: f32) -> (Vec<Instance>, MaskCache, Scene) {
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale,
        });
        page.load_html(html);
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024, 8192);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        caches.masks.begin_frame();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        assert_eq!(
            scene.instances.len(),
            scene.count() as usize * INSTANCE_FLOATS
        );
        (
            (0..scene.count() as usize)
                .map(|i| Instance::read(&scene.instances, i))
                .collect(),
            caches.masks,
            scene,
        )
    }

    /// The instance's rectangle in page pixels (axis-aligned transforms only).
    fn page_rect(i: &Instance) -> [f32; 4] {
        let t = i.transform;
        [
            i.rect[0] * t[0] + t[4],
            i.rect[1] * t[3] + t[5],
            i.rect[2] * t[0] + t[4],
            i.rect[3] * t[3] + t[5],
        ]
    }

    const BASE: &str = "<style>html,body{margin:0}div{position:absolute}</style>";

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
        let mut caches = Caches::new(1024, 8192);
        for layers in &mut caches.layers {
            layers.reset(size);
            layers.full = full;
        }
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        caches.masks.begin_frame();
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
    fn a_group_of_alpha_zero_draws_nothing() {
        let group = GROUP.replace("opacity:0.5", "opacity:0");
        let (scene, warned) = paint_layers(&format!("{BASE}{group}"), 256, false);
        assert_eq!(depths(&scene), [0]);
        assert_eq!(scene.count(), 0);
        assert!(warned.kinds().is_empty());
    }

    #[test]
    fn a_group_too_large_for_any_atlas_fades_its_contents() {
        let (scene, warned) = paint_layers(&format!("{BASE}{GROUP}"), 64, true);
        assert_eq!(depths(&scene), [0]);
        let page = surface(&scene, &scene.surfaces[0]);
        assert_eq!(page.iter().filter(|i| i.color[3] == 0.5).count(), 2);
        assert_eq!(warned.kinds(), [Unsupported::HugeLayer]);
    }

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
            "{BASE}<img src='checker.png' \
             style='position:absolute;left:10px;top:20px;width:64px;height:32px'>"
        ));
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024, 8192);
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

    #[test]
    fn a_stretched_image_is_a_rectangle_in_page_pixels() {
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 1.0,
        });
        let png = include_bytes!("../../../tests/fixtures/html/checker.png");
        page.add_resource("checker.png", png.to_vec());
        page.load_html(&format!(
            "{BASE}<img src='checker.png' \
             style='position:absolute;left:130px;top:10px;width:80px;height:60px'>"
        ));
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024, 8192);
        caches.images.reset(64);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        build(&mut page, &mut caches, &mut warned, &mut scene);
        let i = (0..scene.count() as usize)
            .map(|i| Instance::read(&scene.instances, i))
            .find(|i| i.paint != 0.0)
            .unwrap();
        assert_eq!(i.transform, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(i.rect, [130.0, 10.0, 210.0, 70.0]);
    }

    #[test]
    fn a_scaled_rectangle_is_written_in_page_pixels() {
        let (instances, _, _) = paint(&format!(
            "{BASE}<div style='left:10px;top:20px;width:40px;height:20px;background:#e04040;\
             transform-origin:0 0;transform:scale(3, 0.5)'></div>"
        ));
        let i = instances.iter().find(|i| i.kind == KIND_FILL).unwrap();
        assert_eq!(i.transform, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(i.rect, [10.0, 20.0, 130.0, 30.0]);
    }

    #[test]
    fn a_rectangle_without_width_is_not_emitted() {
        // At scale 1.5 the zero-width box is at x = 16.5, and scaleX(0) folds the box to
        // x = 24: both would be a line of half coverage.
        for style in [
            "left:11px;top:10px;width:0;height:10px",
            "left:11px;top:10px;width:10px;height:10px;transform:scaleX(0)",
        ] {
            let (instances, _, _) = paint_scaled(
                &format!("{BASE}<div style='{style};background:#f00'></div>"),
                1.5,
            );
            assert!(instances.is_empty(), "{style}: {instances:?}");
        }
    }

    /// A builder over an empty page of 400 x 300, as `build` makes it.
    fn with_builder(f: impl FnOnce(&mut SceneBuilder)) -> (Vec<Instance>, Warned) {
        let mut caches = Caches::new(1024, 8192);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        let mut builder = SceneBuilder {
            caches: &mut caches,
            warned: &mut warned,
            scene: &mut scene,
            clips: vec![Clip {
                rect: [0.0, 0.0, 400.0, 300.0],
                chain: 0.0,
                alpha: 1.0,
            }],
            open: vec![Open::default()],
            done: Vec::new(),
            stack: Vec::new(),
        };
        f(&mut builder);
        let floats = std::mem::take(&mut builder.open[0].instances);
        let instances = (0..floats.len() / INSTANCE_FLOATS)
            .map(|i| Instance::read(&floats, i))
            .collect();
        (instances, warned)
    }

    /// A red 10 x 10 box inside a layer of `compose`.
    fn box_in_layer(compose: Compose) -> (Vec<Instance>, Warned) {
        with_builder(|b| {
            b.push_layer(
                Fill::NonZero,
                BlendMode::new(peniko::Mix::Normal, compose),
                1.0,
                Affine::IDENTITY,
                &Rect::new(0.0, 0.0, 100.0, 100.0),
                None,
                None,
            );
            b.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::from_rgb8(255, 0, 0),
                None,
                &Rect::new(10.0, 10.0, 20.0, 20.0),
                AntiAliasing::default(),
            );
            b.pop_layer();
        })
    }

    #[test]
    fn plus_lighter_content_is_drawn_normally() {
        let (instances, warned) = box_in_layer(Compose::PlusLighter);
        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].rect, [10.0, 10.0, 20.0, 20.0]);
        assert_eq!(warned.kinds(), [Unsupported::Blend]);
    }

    #[test]
    fn a_radial_gradient_with_a_focal_point_is_its_first_colour() {
        let gradient = peniko::Gradient::new_two_point_radial((30.0, 30.0), 0.0, (50.0, 50.0), 40.0)
            .with_stops([Color::from_rgb8(255, 0, 0), Color::from_rgb8(0, 0, 255)]);
        let (instances, warned) = with_builder(|b| {
            b.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                &gradient,
                None,
                &Rect::new(10.0, 10.0, 90.0, 90.0),
                AntiAliasing::default(),
            );
        });
        assert_eq!(instances.len(), 1);
        assert_eq!((instances[0].color, instances[0].paint), ([1.0, 0.0, 0.0, 1.0], 0.0));
        assert_eq!(warned.kinds(), [Unsupported::FocalGradient]);
    }

    #[test]
    fn the_content_of_a_dest_in_layer_is_not_drawn() {
        // `background-clip: text` draws its text mask in such a layer.
        let (instances, warned) = box_in_layer(Compose::DestIn);
        assert!(instances.is_empty(), "{instances:?}");
        assert_eq!(warned.kinds(), [Unsupported::MaskLayer]);
    }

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

    #[test]
    fn a_coloured_box_is_one_fill_instance() {
        let (instances, _, _) = paint(&format!(
            "{BASE}<div style='left:10px;top:20px;width:100px;height:50px;background:#f00'></div>"
        ));
        let red: Vec<_> = instances
            .iter()
            .filter(|i| i.color == [1.0, 0.0, 0.0, 1.0])
            .collect();
        assert_eq!(red.len(), 1);
        assert_eq!(red[0].kind, KIND_FILL);
        assert_eq!(page_rect(red[0]), [10.0, 20.0, 110.0, 70.0]);
        assert_eq!(red[0].radii, [0.0; 4]);
        assert_eq!(red[0].clip, [0.0, 0.0, 400.0, 300.0]);
        assert_eq!(red[0].clips, 0.0, "no clip records");
    }

    #[test]
    fn colours_are_premultiplied() {
        let (instances, _, _) = paint(&format!(
            "{BASE}<div style='width:10px;height:10px;background:rgba(0,0,255,0.5)'></div>"
        ));
        assert!(instances.iter().any(|i| i.color == [0.0, 0.0, 0.5, 0.5]));
    }

    #[test]
    fn border_radius_reaches_the_instance() {
        let (instances, _, _) = paint(&format!(
            "{BASE}<div style='width:100px;height:50px;background:#0f0;border-radius:8px 0 16px 0'></div>"
        ));
        let green = instances
            .iter()
            .find(|i| i.color == [0.0, 1.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(green.radii, [8.0, 0.0, 16.0, 0.0]);
    }

    #[test]
    fn a_uniform_border_is_one_stroke_instance() {
        let (instances, _, _) = paint(&format!(
            "{BASE}<div style='left:10px;top:10px;width:100px;height:50px;border:4px solid #00f'></div>"
        ));
        let blue: Vec<_> = instances
            .iter()
            .filter(|i| i.color == [0.0, 0.0, 1.0, 1.0])
            .collect();
        assert_eq!(blue.len(), 1);
        assert_eq!(blue[0].kind, KIND_STROKE);
        assert_eq!(blue[0].stroke, 4.0);
        // The stroke is centred on the middle of the border: 2px inside the 108x58 border box.
        assert_eq!(page_rect(blue[0]), [12.0, 12.0, 116.0, 66.0]);
    }

    #[test]
    fn a_single_side_border_is_a_plain_rectangle() {
        let (instances, masks, _) = paint(&format!(
            "{BASE}<div style='left:0;top:0;width:100px;height:50px;border-bottom:3px solid #f00'></div>"
        ));
        let red: Vec<_> = instances
            .iter()
            .filter(|i| i.color == [1.0, 0.0, 0.0, 1.0])
            .collect();
        assert_eq!(red.len(), 1);
        assert_eq!(red[0].kind, KIND_FILL);
        assert_eq!(page_rect(red[0]), [0.0, 50.0, 100.0, 53.0]);
        assert!(masks.segments.is_empty(), "no mask for a rectangle");
    }

    #[test]
    fn overflow_hidden_clips_the_children() {
        let (instances, _, scene) = paint(&format!(
            "{BASE}<div style='left:20px;top:20px;width:100px;height:100px;overflow:hidden;border-radius:10px'>\
             <div style='left:0;top:0;width:300px;height:300px;background:#f00'></div></div>"
        ));
        let red = instances
            .iter()
            .find(|i| i.color == [1.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(red.clip, [20.0, 20.0, 120.0, 120.0]);
        let at = red.clips as usize;
        assert_eq!(scene.records[at * 4], 0.0, "a rounded rectangle");
        assert_eq!(
            scene.records[at * 4 + 4..at * 4 + 12],
            [20.0, 20.0, 120.0, 120.0, 10.0, 10.0, 10.0, 10.0]
        );
    }

    #[test]
    fn what_is_outside_the_clip_is_not_emitted() {
        let (instances, masks, _) = paint(&format!(
            "{BASE}<div style='left:0;top:0;width:50px;height:50px;overflow:hidden'>\
             <div style='left:10px;top:10px;width:10px;height:10px;background:#0f0'></div>\
             <div style='left:100px;top:100px;width:30px;height:30px;background:#f00'></div>\
             <div style='left:100px;top:0;width:60px;height:40px;background:#00f;border-radius:50% / 30%'></div>\
             </div>"
        ));
        assert!(instances.iter().any(|i| i.color == [0.0, 1.0, 0.0, 1.0]));
        let outside = |color: [f32; 4]| instances.iter().filter(|i| i.color == color).count();
        assert_eq!(outside([1.0, 0.0, 0.0, 1.0]), 0, "the rectangle is culled");
        assert_eq!(outside([0.0, 0.0, 1.0, 1.0]), 0, "the ellipse is culled");
        assert!(masks.segments.is_empty(), "no mask for the culled ellipse");
        assert!(
            instances
                .iter()
                .all(|i| i.clip[0] < i.clip[2] && i.clip[1] < i.clip[3])
        );
    }

    /// Blitz leaves out what is outside an `overflow` box itself, so the builder's own culling
    /// is tested with commands sent straight to it.
    #[test]
    fn the_builder_culls_what_is_entirely_outside_the_clip() {
        let mut caches = Caches::new(1024, 8192);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        caches.masks.begin_frame();
        let mut builder = SceneBuilder {
            caches: &mut caches,
            warned: &mut warned,
            scene: &mut scene,
            clips: vec![Clip {
                rect: [0.0, 0.0, 400.0, 300.0],
                chain: 0.0,
                alpha: 1.0,
            }],
            open: vec![Open::default()],
            done: Vec::new(),
            stack: Vec::new(),
        };
        // What the page surface holds so far.
        let count = |b: &SceneBuilder| b.open[0].instances.len() / INSTANCE_FLOATS;
        builder.push_clip_layer(
            Fill::NonZero,
            Affine::IDENTITY,
            &Rect::new(0.0, 0.0, 50.0, 50.0),
        );
        let red = Color::new([1.0, 0.0, 0.0, 1.0]);
        let ellipse = kurbo::Ellipse::new((130.0, 20.0), (30.0, 12.0), 0.0);
        let aa = AntiAliasing::Enabled;
        builder.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            red,
            None,
            &Rect::new(100.0, 100.0, 130.0, 130.0),
            aa,
        );
        builder.stroke(
            &Stroke::new(4.0).with_join(Join::Miter),
            Affine::IDENTITY,
            red,
            None,
            &Rect::new(100.0, 100.0, 130.0, 130.0),
            aa,
        );
        builder.fill(Fill::NonZero, Affine::IDENTITY, red, None, &ellipse, aa);
        assert_eq!(count(&builder), 0);
        // Inside it, and a stroke whose outer half reaches in, are kept.
        builder.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            red,
            None,
            &Rect::new(10.0, 10.0, 20.0, 20.0),
            aa,
        );
        builder.stroke(
            &Stroke::new(4.0).with_join(Join::Miter),
            Affine::IDENTITY,
            red,
            None,
            &Rect::new(51.0, 10.0, 80.0, 20.0),
            aa,
        );
        assert_eq!(count(&builder), 2);
        assert!(caches.masks.segments.is_empty(), "the ellipse made no mask");
    }

    #[test]
    fn a_path_clip_that_is_a_rectangle_needs_no_record() {
        let clipped = |html: &str| {
            let (instances, _, scene) = paint(html);
            assert_eq!(
                scene.records.is_empty(),
                instances.iter().all(|i| i.clips == 0.0)
            );
            !scene.records.is_empty()
        };
        // Each dashed side is clipped to its trapezoid: a rectangle when the sides next to it
        // have no width, a true trapezoid (a mask) when they have.
        assert!(!clipped(&format!(
            "{BASE}<div style='left:10px;top:10px;width:100px;height:40px;border-top:3px dashed #fff'></div>"
        )));
        assert!(clipped(&format!(
            "{BASE}<div style='left:10px;top:10px;width:100px;height:40px;border:3px dashed #fff'></div>"
        )));
    }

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
        // The mask is one pixel wider than the path on every side (`masks::bounds`).
        assert_eq!(chain(&scene, red), [(1.0, [9.0, 9.0, 111.0, 91.0])]);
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

    #[test]
    fn a_glyph_that_can_never_fit_is_dropped_without_overflow() {
        let (instances, masks, _) = paint(&format!(
            "{BASE}<div style='left:0;top:0;color:#fff;font-size:7000px'>H</div>"
        ));
        assert!(instances.iter().all(|i| i.kind != KIND_MASK));
        assert!(!masks.overflow);
    }

    #[test]
    fn text_at_scale_two_is_twice_as_far_and_as_tall() {
        let glyphs_at = |scale: f32| {
            let mut page = Page::new(PageDesc {
                width: 400,
                height: 300,
                scale,
            });
            page.load_html(&format!(
                "{BASE}<div style='left:10px;top:10px;color:#fff;font-size:20px'>Hi Hi</div>"
            ));
            page.update(Duration::ZERO);
            let mut caches = Caches::new(1024, 8192);
            let (mut warned, mut scene) = (Warned::default(), Scene::default());
            caches.masks.begin_frame();
            build(&mut page, &mut caches, &mut warned, &mut scene);
            let count = scene.count();
            (0..count as usize)
                .map(|i| Instance::read(&scene.instances, i))
                .filter(|i| i.kind == KIND_MASK)
                .collect::<Vec<_>>()
        };
        let (one, two) = (glyphs_at(1.0), glyphs_at(2.0));
        assert_eq!(one.len(), two.len());
        for (a, b) in one.iter().zip(&two) {
            // The one-pixel padding does not scale, so allow a few pixels.
            assert!(
                (b.rect[0] - 2.0 * a.rect[0]).abs() <= 3.0,
                "{:?} {:?}",
                a.rect,
                b.rect
            );
            assert!(
                (b.rect[1] - 2.0 * a.rect[1]).abs() <= 4.0,
                "{:?} {:?}",
                a.rect,
                b.rect
            );
            let (ha, hb) = (a.rect[3] - a.rect[1], b.rect[3] - b.rect[1]);
            assert!((hb - 2.0 * ha).abs() <= 3.0, "{ha} {hb}");
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn skia_style_snapping_rounds_to_quarters_and_whole_baselines() {
        // x to the nearest quarter, y to the nearest pixel, bins in 0..4.
        assert_eq!(
            snap(10.0, 20.4, 20.0, true, true),
            (10.0, 20.0, [0, 0], [0.0, 0.0])
        );
        assert_eq!(
            snap(10.13, 20.6, 20.0, true, true),
            (10.0, 21.0, [1, 0], [0.25, 0.0])
        );
        assert_eq!(
            snap(10.9, 20.0, 20.0, true, true),
            (11.0, 20.0, [0, 0], [0.0, 0.0])
        );
        assert_eq!(
            snap(10.62, 20.0, 20.0, true, true),
            (10.0, 20.0, [2, 0], [0.5, 0.0])
        );
        assert_eq!(
            snap(10.7, 20.0, 20.0, true, true),
            (10.0, 20.0, [3, 0], [0.75, 0.0])
        );
        // Without baseline snapping y keeps its quarter (truncated); not upright: nothing snapped.
        assert_eq!(
            snap(10.0, 20.6, 20.0, true, false),
            (10.0, 20.0, [0, 2], [0.0, 0.5])
        );
        assert_eq!(
            snap(10.4, 20.4, 20.0, false, true),
            (10.0, 20.0, [1, 1], [0.25, 0.25])
        );
        for i in 0..400 {
            let x = 5.0 + i as f32 * 0.0371;
            let (_, _, bin, _) = snap(x, x * 1.3, 20.0, i % 2 == 0, i % 3 == 0);
            assert!(bin[0] < 4 && bin[1] < 4);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn core_graphics_style_snapping_floors_to_a_grid_that_depends_on_ppem() {
        // ppem 20: ceil(100 / 60) = 2 positions per pixel; the baseline moves down.
        assert_eq!(
            snap(10.7, 20.2, 20.0, true, true),
            (10.0, 21.0, [1, 0], [0.5, 0.0])
        );
        assert_eq!(
            snap(10.4, 20.0, 20.0, true, true),
            (10.0, 20.0, [0, 0], [0.0, 0.0])
        );
        // ppem 8: ceil(4.17) = 5 positions.
        assert_eq!(snap(10.45, 20.0, 8.0, true, true).2, [2, 0]);
        // ppem 40: one position: whole pixels.
        assert_eq!(snap(10.9, 20.0, 40.0, true, true).2, [0, 0]);
    }

    #[test]
    fn text_becomes_mask_instances_and_is_cached() {
        let html = format!(
            "{BASE}<div id=t style='left:10px;top:10px;color:#fff;font-size:20px'>Hi Hi</div>"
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
        let count = scene.count();
        let glyphs: Vec<_> = (0..count as usize)
            .map(|i| Instance::read(&scene.instances, i))
            .filter(|i| i.kind == KIND_MASK)
            .collect();
        // Four letters; the space has no outline.
        assert_eq!(glyphs.len(), 4);
        assert!(glyphs.iter().all(|g| g.color == [1.0, 1.0, 1.0, 1.0]));
        assert!(!caches.masks.segments.is_empty());
        // "H" twice and "i" twice share their masks unless they sit at different sub-pixel positions.
        assert!(
            glyphs
                .iter()
                .all(|g| g.rect[2] > g.rect[0] && g.rect[3] > g.rect[1])
        );
        assert!(
            glyphs
                .iter()
                .all(|g| g.rect.iter().all(|v| v.fract() == 0.0)),
            "masks sit on whole pixels"
        );
        // The text sits in its box, as layout made it with this machine's fonts (the box shrinks
        // to the text). A mask is one pixel larger on every side than the outline's whole
        // pixels, and the pen is snapped by less than a pixel: two pixels of slack.
        let [x, y, w, h] = page
            .bounds(page.query("#t").unwrap().unwrap())
            .unwrap()
            .unwrap();
        let text_box = [x - 2.0, y - 2.0, (x + w).ceil() + 2.0, (y + h).ceil() + 2.0];
        assert!(w > 20.0 && h > 15.0, "the box holds the text: {w} x {h}");
        for g in &glyphs {
            assert!(
                g.rect[0] >= text_box[0]
                    && g.rect[1] >= text_box[1]
                    && g.rect[2] <= text_box[2]
                    && g.rect[3] <= text_box[3],
                "glyph {:?} outside the text box {text_box:?}",
                g.rect
            );
        }
        // Left to right; neighbours overlap by the two padding pixels at most.
        for pair in glyphs.windows(2) {
            assert!(pair[1].rect[0] > pair[0].rect[0], "{:?}", pair);
            assert!(
                pair[0].rect[2] - pair[1].rect[0] <= 2.0,
                "glyphs overlap: {:?}",
                pair
            );
        }
        // The two "H" and the two "i": with the same mask in the atlas they have the same size
        // and sit a whole number of pixels apart (the pen advance was a whole number of
        // pixels). At different sub-pixel positions the ink may reach one more pixel column.
        for (a, b) in [(&glyphs[0], &glyphs[2]), (&glyphs[1], &glyphs[3])] {
            let (wa, wb) = (a.rect[2] - a.rect[0], b.rect[2] - b.rect[0]);
            assert_eq!(a.rect[3] - a.rect[1], b.rect[3] - b.rect[1]);
            if a.mask == b.mask {
                assert_eq!(wa, wb);
                assert_eq!(b.rect[1], a.rect[1]);
            } else {
                assert!((wa - wb).abs() <= 1.0, "{a:?} {b:?}");
            }
        }
        assert!(
            glyphs[0].rect[3] - glyphs[0].rect[1] >= 10.0,
            "an H of 20px is tall"
        );

        // A second paint of the same page makes no new mask.
        caches.masks.begin_frame();
        scene.clear();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        let again = scene.count();
        assert_eq!(again, count);
        assert!(caches.masks.segments.is_empty());
    }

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

    #[test]
    fn scale_two_doubles_everything() {
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 2.0,
        });
        page.load_html(&format!(
            "{BASE}<div style='left:10px;top:20px;width:100px;height:50px;background:#f00'></div>"
        ));
        page.update(Duration::ZERO);
        let mut caches = Caches::new(1024, 8192);
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        caches.masks.begin_frame();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        let count = scene.count();
        let red = (0..count as usize)
            .map(|i| Instance::read(&scene.instances, i))
            .find(|i| i.color == [1.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(page_rect(&red), [20.0, 40.0, 220.0, 140.0]);
    }

    /// The HUD fixture, filled as `tests/html_reference.rs` fills it (24 telemetry rows, a
    /// speed), painted at 1920 x 1080: the document this painter exists for.
    #[test]
    fn the_hud_paints() {
        let mut page = Page::new(PageDesc {
            width: 1920,
            height: 1080,
            scale: 1.0,
        });
        page.load_html(include_str!("../../../tests/fixtures/html/hud.html"));
        page.update(Duration::ZERO);
        let rows = page.query("#rows").unwrap().unwrap();
        let html: String = (0..24)
            .map(|i| {
                format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>")
            })
            .collect();
        page.set_inner_html(rows, &html).unwrap();
        let speed = page.query("#speed").unwrap().unwrap();
        page.set_text(speed, "312").unwrap();
        assert!(page.update(Duration::from_millis(16)));
        assert!(!page.has_pending_changes());

        let mut caches = Caches::new(2048, 8192);
        // As large as a view grows them for this page.
        for layers in &mut caches.layers {
            layers.reset(2048);
        }
        let (mut warned, mut scene) = (Warned::default(), Scene::default());
        caches.masks.begin_frame();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        let count = scene.count();
        assert!(!caches.masks.overflow);
        assert!(caches.layers.iter().all(|layers| !layers.overflow));
        let instances: Vec<_> = (0..count as usize)
            .map(|i| Instance::read(&scene.instances, i))
            .collect();
        let mask_instances = instances.iter().filter(|i| i.kind == KIND_MASK).count();
        let (glyph_masks, path_masks) = caches.masks.counts();
        println!(
            "hud: {count} instances, {mask_instances} mask instances, {glyph_masks} glyph masks, \
             {path_masks} path masks, surfaces {:?}, unsupported {:?}",
            depths(&scene),
            warned.kinds()
        );
        // Measured: 462 instances (8 of them composite opacity groups), 413 of them glyph mask
        // instances, no path mask; 91 glyph masks on Windows, 78 on Linux, 75 on macOS (the
        // machines' fonts).
        assert!(count > 300 && mask_instances > 250, "the HUD is mostly text");
        assert_eq!(scene.instances.len(), count as usize * INSTANCE_FLOATS);
        assert_eq!(path_masks, 0, "no path masks other than glyphs");
        // Synthetic bold depends on the machine's fonts: `.big` and `.warn` are bold.
        let kinds = warned.kinds();
        assert!(
            kinds.is_empty() || kinds == [Unsupported::Embolden],
            "unexpected: {kinds:?}"
        );
        // `.label` and `.unit` are opacity groups, none inside another.
        let depths = depths(&scene);
        assert!(
            depths.contains(&1) && depths.iter().all(|d| *d <= 1),
            "{depths:?}"
        );

        // A repaint with nothing new takes every glyph from the cache, the spaces included.
        let made = caches.masks.made;
        caches.masks.begin_frame();
        scene.clear();
        build(&mut page, &mut caches, &mut warned, &mut scene);
        assert_eq!(caches.masks.made, made);
    }

    /// The document of `repaints_into_caller_lists_and_growth` (tests/html_fidelity.rs), with
    /// its `boxes` mirrored here: 200 boxes and four glyphs, then 150 boxes more.
    #[test]
    fn the_growth_document_crosses_256_instances() {
        let boxes = |first: usize, count: usize| -> String {
            (first..first + count)
                .map(|i| {
                    let (x, y) = (4 + (i % 25) * 10, 4 + (i / 25) * 10);
                    let (r, g, b) = ((i * 37) % 256, (i * 91) % 256, (i * 53 + 64) % 256);
                    format!(
                        "<div style='left:{x}px;top:{y}px;width:8px;height:8px;background:rgb({r},{g},{b})'></div>"
                    )
                })
                .collect()
        };
        let mut page = Page::new(PageDesc {
            width: 256,
            height: 192,
            scale: 1.0,
        });
        page.load_html(&format!(
            "<style>html,body{{margin:0;background:#101820}}div{{position:absolute}}</style>\
             <div style='left:0;top:0;width:256px;height:150px'>{}</div>\
             <div id=more style='left:0;top:0;width:256px;height:150px'></div>\
             <div id=v style='left:8px;top:150px;color:#fff;font-size:24px'>0000</div>",
            boxes(0, 200)
        ));
        page.update(Duration::ZERO);
        fn count(page: &mut Page) -> u32 {
            let mut caches = Caches::new(1024, 8192);
            let (mut warned, mut scene) = (Warned::default(), Scene::default());
            caches.masks.begin_frame();
            build(page, &mut caches, &mut warned, &mut scene);
            let count = scene.count();
            assert!(warned.kinds().is_empty(), "{:?}", warned.kinds());
            count
        }
        let before = count(&mut page);
        let more = page.query("#more").unwrap().unwrap();
        page.set_inner_html(more, &boxes(200, 150)).unwrap();
        assert!(page.update(Duration::from_millis(16)));
        let after = count(&mut page);
        println!("growth document: {before} instances, then {after}");
        assert!(before < 256 && after > 256, "{before} {after}");
    }

    #[cfg(feature = "html-reference")]
    mod against_the_reference {
        use super::*;
        use crate::html::painter::masks::{accumulate_segments, coverage};

        const W: usize = 256;
        const H: usize = 96;

        /// Overlap of the pixel `(x, y)` with the rectangle, 0 to 1.
        fn overlap(x: usize, y: usize, r: [f32; 4]) -> f32 {
            let w = (r[2].min(x as f32 + 1.0) - r[0].max(x as f32)).clamp(0.0, 1.0);
            let h = (r[3].min(y as f32 + 1.0) - r[1].max(y as f32)).clamp(0.0, 1.0);
            w * h
        }

        /// Premultiplied source-over of `color` with `coverage` at a pixel.
        fn over(px: &mut [f32; 4], color: [f32; 4], coverage: f32) {
            let a = color[3] * coverage;
            for c in 0..3 {
                px[c] = color[c] * coverage + px[c] * (1.0 - a);
            }
            px[3] = a + px[3] * (1.0 - a);
        }

        /// The instances drawn on the CPU the way the page shader will.
        fn composite(instances: &[Instance], atlas: &[f32], size: usize) -> Vec<u8> {
            let mut buffer = vec![[0.0f32; 4]; W * H];
            for i in instances {
                assert_eq!(i.clips, 0.0, "clips are not composited here");
                let upright = i.transform[1] == 0.0 && i.transform[2] == 0.0;
                match i.kind {
                    KIND_FILL => {
                        assert!(
                            i.radii == [0.0; 4] && upright,
                            "only plain rectangles are composited here"
                        );
                        let r = page_rect(i);
                        for y in 0..H {
                            for x in 0..W {
                                let c = overlap(x, y, r) * overlap_clip(x, y, i.clip);
                                if c > 0.0 {
                                    over(&mut buffer[y * W + x], i.color, c);
                                }
                            }
                        }
                    }
                    KIND_MASK => {
                        let even_odd = i.mask[2] == 1.0;
                        for y in (i.rect[1] as usize)..(i.rect[3] as usize).min(H) {
                            for x in (i.rect[0] as usize)..(i.rect[2] as usize).min(W) {
                                let ax = (x as f32 - i.rect[0]) as usize + i.mask[0] as usize;
                                let ay = (y as f32 - i.rect[1]) as usize + i.mask[1] as usize;
                                assert!(ax < size && ay < size);
                                let c = coverage(atlas[ay * size + ax], even_odd)
                                    * overlap_clip(x, y, i.clip);
                                if c > 0.0 {
                                    over(&mut buffer[y * W + x], i.color, c);
                                }
                            }
                        }
                    }
                    other => panic!("instance kind {other} is not composited here"),
                }
            }
            buffer
                .iter()
                .flat_map(|p| p.map(|c| (c * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8))
                .collect()
        }

        fn overlap_clip(x: usize, y: usize, clip: [f32; 4]) -> f32 {
            overlap(x, y, clip)
        }

        /// (largest, mean, pixels off by more than 64) channel differences.
        fn compare(a: &[u8], b: &[u8]) -> (u8, f64, usize) {
            assert_eq!(a.len(), b.len());
            let mut worst = 0u8;
            let mut sum = 0u64;
            let mut far = 0usize;
            for (pa, pb) in a.chunks(4).zip(b.chunks(4)) {
                let mut off = false;
                for c in 0..4 {
                    let d = pa[c].abs_diff(pb[c]);
                    worst = worst.max(d);
                    sum += d as u64;
                    off |= d > 64;
                }
                far += off as usize;
            }
            (worst, sum as f64 / a.len() as f64, far)
        }

        #[test]
        fn text_matches_the_cpu_reference() {
            let mut page = Page::new(PageDesc {
                width: W as u32,
                height: H as u32,
                scale: 1.0,
            });
            page.load_html(
                "<style>html,body{margin:0;background:#000}div{position:absolute;left:6px;color:#fff}</style>\
                 <div style='top:2px;font-size:32px'>Speed 312</div>\
                 <div style='top:42px;font-size:14px'>The quick brown fox 0123</div>\
                 <div style='top:66px;font-size:11px;font-weight:bold'>ALT 10400 ft</div>",
            );
            page.update(Duration::ZERO);
            let mut caches = Caches::new(1024, 8192);
            let (mut warned, mut scene) = (Warned::default(), Scene::default());
            caches.masks.begin_frame();
            build(&mut page, &mut caches, &mut warned, &mut scene);
            let count = scene.count();
            let instances: Vec<_> = (0..count as usize)
                .map(|i| Instance::read(&scene.instances, i))
                .collect();
            assert!(instances.iter().filter(|i| i.kind == KIND_MASK).count() > 30);
            let atlas = accumulate_segments(&caches.masks.segments, 1024);
            let ours = composite(&instances, &atlas, 1024);
            let theirs = page.render_reference();
            let (worst, mean, far) = compare(&ours, &theirs);
            println!("text vs reference: max {worst}, mean {mean:.4}, pixels over 64: {far}");
            assert!(mean <= MEAN_BOUND, "mean {mean}");
            assert!(worst <= WORST_BOUND, "max {worst}");
            assert!(far <= FAR_BOUND, "far {far}");
        }

        // The fonts are the machine's, so the numbers depend on them. While masks were
        // flattened more finely than the reference flattens, the mean was 0.268 (Windows),
        // 0.318 (macOS) and 0.405 (Linux, Noto), with a max up to 76. Flattened as the
        // reference does, all three measure max 1, mean below 0.0002, nothing over 64: what is
        // left is rounding. The bounds leave room for other fonts and hinting, not for curves
        // flattened differently.
        const MEAN_BOUND: f64 = 0.02;
        const WORST_BOUND: u8 = 8;
        const FAR_BOUND: usize = 0;
    }
}
