//! Blitz's paint commands turned into instances. No GPU here.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyrender::{
    AntiAliasing, BoxShadowKind, Filter, Glyph, GlyphPixelSnap, MaskMode, NonUniformRoundedRect,
    NormalizedCoord, PaintRef, PaintScene, RenderContext,
};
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
#[allow(dead_code)] // used from Task 5
pub(crate) fn build(
    page: &mut Page,
    masks: &mut MaskCache,
    warned: &mut Warned,
    out: &mut Vec<f32>,
) -> u32 {
    let desc = page.desc();
    let whole = Clip {
        rect: [0.0, 0.0, desc.width as f32, desc.height as f32],
        rounded: None,
    };
    let mut builder = SceneBuilder {
        masks,
        warned,
        out,
        count: 0,
        clips: vec![whole],
    };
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

    fn rounded_rect(
        &mut self,
        rect: [f32; 4],
        radii: [f32; 4],
        transform: [f32; 6],
        color: [f32; 4],
        stroke: Option<f32>,
    ) {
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
            mask: [
                entry.x as f32,
                entry.y as f32,
                if even_odd { 1.0 } else { 0.0 },
            ],
        });
    }

    /// Fills a path given in page pixels.
    fn path(&mut self, path: &BezPath, fill: Fill, color: [f32; 4]) {
        let polygons = masks::polygons(path);
        if let Some(rect) = masks::as_rect(&polygons) {
            self.rounded_rect(rect, [0.0; 4], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], color, None);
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
        let (width, height) = (bounds[2] - bounds[0], bounds[3] - bounds[1]);
        if width > MAX_MASK || height > MAX_MASK {
            self.warned.once(Unsupported::HugeMask);
            return;
        }
        let even_odd = fill == Fill::EvenOdd;
        let key = Key::Path {
            hash: masks::path_hash(&polygons, [bounds[0], bounds[1]]),
            width: width as u32,
            height: height as u32,
            even_odd,
        };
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
        let to_page = |r: [f32; 4]| {
            [
                r[0] * t[0] + t[4],
                r[1] * t[3] + t[5],
                r[2] * t[0] + t[4],
                r[3] * t[3] + t[5],
            ]
        };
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

    fn push_layer(
        &mut self,
        _fill: Fill,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    ) {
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

    fn push_mask_layer(
        &mut self,
        _fill: Fill,
        _mode: MaskMode,
        _transform: Affine,
        _clip: &impl Shape,
    ) {
        self.warned.once(Unsupported::MaskLayer);
        let clip = self.clip();
        self.clips.push(clip);
    }

    fn pop_layer(&mut self) {
        if self.clips.len() > 1 {
            self.clips.pop();
        }
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        _brush_transform: Option<Affine>,
        shape: &impl Shape,
        _anti_aliasing: AntiAliasing,
    ) {
        let Some(color) = self.color(brush.into(), 1.0) else {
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
                self.rounded_rect(rect, radii, coeffs(transform), color, Some(width));
                return;
            }
        }
        let outline = kurbo::stroke(shape.path_elements(0.1), style, &StrokeOpts::default(), 0.1);
        self.path(&(transform * outline), Fill::NonZero, color);
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        _brush_transform: Option<Affine>,
        shape: &impl Shape,
        _anti_aliasing: AntiAliasing,
    ) {
        let Some(color) = self.color(brush.into(), 1.0) else {
            return;
        };
        if let Some(rect) = shape.as_rect() {
            self.rounded_rect(rect_of(rect), [0.0; 4], coeffs(transform), color, None);
        } else if let Some(rounded) = shape.as_rounded_rect() {
            self.rounded_rect(
                rect_of(rounded.rect()),
                radii_of(&rounded),
                coeffs(transform),
                color,
                None,
            );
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
        let Some(color) = self.color(brush.into(), brush_alpha) else {
            return;
        };
        let t = coeffs(transform);
        let upright = axis_aligned(&t);
        // The CPU reference hints only under a uniform positive scale, and then at the scaled size.
        let hint = pixel_snap.hints() && upright && t[0] == t[3];
        let snap_y = upright && pixel_snap.snaps_baseline();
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
            // The pen position in page pixels, snapped like the CPU reference: quarters of a
            // pixel along the line, whole pixels across it.
            let x = t[0] * glyph.x + t[2] * glyph.y + t[4];
            let y = t[1] * glyph.x + t[3] * glyph.y + t[5];
            let x = if upright {
                (x * 4.0 + 0.5).floor() / 4.0
            } else {
                x
            };
            let y = if snap_y { (y + 0.5).floor() } else { y };
            let (pen_x, pen_y) = (x.floor(), y.floor());
            let bin = [((x - pen_x) * 4.0) as u8, ((y - pen_y) * 4.0) as u8];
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
            let entry = match self.masks.get(&key) {
                Some(entry) => Some(entry),
                None => {
                    let (size, outline_transform) = if hint {
                        (font_size * t[0], Affine::IDENTITY)
                    } else {
                        (font_size, linear)
                    };
                    let fraction = Affine::translate((bin[0] as f64 * 0.25, bin[1] as f64 * 0.25));
                    let path = masks::glyph_path(font, glyph.id, size, normalized_coords, hint)
                        .map(|p| {
                            fraction * outline_transform * glyph_transform.unwrap_or_default() * p
                        });
                    let polygons = path.as_ref().map(masks::polygons).unwrap_or_default();
                    match masks::bounds(&polygons) {
                        Some(bounds) => {
                            self.masks
                                .insert(key, &polygons, bounds, [bounds[0], bounds[1]])
                        }
                        // A glyph without an outline (a space): nothing to draw, nothing to cache.
                        None => None,
                    }
                }
            };
            if let Some(entry) = entry {
                self.mask(
                    entry,
                    pen_x as i32 + entry.off_x,
                    pen_y as i32 + entry.off_y,
                    false,
                    color,
                );
            }
        }
    }

    fn draw_box_shadow(
        &mut self,
        _transform: Affine,
        _box_shape: &NonUniformRoundedRect,
        _offset: Vec2,
        _spread: f64,
        _std_dev: f64,
        _color: Color,
        _kind: BoxShadowKind,
    ) {
        self.warned.once(Unsupported::Shadow);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::PageDesc;
    use crate::painter::INSTANCE_FLOATS;

    fn paint(html: &str) -> (Vec<Instance>, MaskCache) {
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 1.0,
        });
        page.load_html(html);
        page.update(Duration::ZERO);
        let mut masks = MaskCache::new(1024);
        let (mut warned, mut out) = (Warned::default(), Vec::new());
        masks.begin_frame();
        let count = build(&mut page, &mut masks, &mut warned, &mut out);
        assert_eq!(out.len(), count as usize * INSTANCE_FLOATS);
        (
            (0..count as usize)
                .map(|i| Instance::read(&out, i))
                .collect(),
            masks,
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

    #[test]
    fn a_coloured_box_is_one_fill_instance() {
        let (instances, _) = paint(&format!(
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
        assert!(
            red[0].rounded_clip[2] < red[0].rounded_clip[0],
            "no rounded clip"
        );
    }

    #[test]
    fn colours_are_premultiplied() {
        let (instances, _) = paint(&format!(
            "{BASE}<div style='width:10px;height:10px;background:rgba(0,0,255,0.5)'></div>"
        ));
        assert!(instances.iter().any(|i| i.color == [0.0, 0.0, 0.5, 0.5]));
    }

    #[test]
    fn border_radius_reaches_the_instance() {
        let (instances, _) = paint(&format!(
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
        let (instances, _) = paint(&format!(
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
        let (instances, masks) = paint(&format!(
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
        let (instances, _) = paint(&format!(
            "{BASE}<div style='left:20px;top:20px;width:100px;height:100px;overflow:hidden;border-radius:10px'>\
             <div style='left:0;top:0;width:300px;height:300px;background:#f00'></div></div>"
        ));
        let red = instances
            .iter()
            .find(|i| i.color == [1.0, 0.0, 0.0, 1.0])
            .unwrap();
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
        assert!(
            instances
                .iter()
                .all(|i| i.clip[0] < i.clip[2] && i.clip[1] < i.clip[3])
        );
    }

    #[test]
    fn text_becomes_mask_instances_and_is_cached() {
        let html =
            format!("{BASE}<div style='left:10px;top:10px;color:#fff;font-size:20px'>Hi Hi</div>");
        let mut page = Page::new(PageDesc {
            width: 400,
            height: 300,
            scale: 1.0,
        });
        page.load_html(&html);
        page.update(Duration::ZERO);
        let mut masks = MaskCache::new(1024);
        let (mut warned, mut out) = (Warned::default(), Vec::new());

        masks.begin_frame();
        let count = build(&mut page, &mut masks, &mut warned, &mut out);
        let glyphs: Vec<_> = (0..count as usize)
            .map(|i| Instance::read(&out, i))
            .filter(|i| i.kind == KIND_MASK)
            .collect();
        // Four letters; the space has no outline.
        assert_eq!(glyphs.len(), 4);
        assert!(glyphs.iter().all(|g| g.color == [1.0, 1.0, 1.0, 1.0]));
        assert!(!masks.segments.is_empty());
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

        // A second paint of the same page makes no new mask.
        masks.begin_frame();
        out.clear();
        let again = build(&mut page, &mut masks, &mut warned, &mut out);
        assert_eq!(again, count);
        assert!(masks.segments.is_empty());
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
        let mut masks = MaskCache::new(1024);
        let (mut warned, mut out) = (Warned::default(), Vec::new());
        masks.begin_frame();
        let count = build(&mut page, &mut masks, &mut warned, &mut out);
        let red = (0..count as usize)
            .map(|i| Instance::read(&out, i))
            .find(|i| i.color == [1.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(page_rect(&red), [20.0, 40.0, 220.0, 140.0]);
    }
}
