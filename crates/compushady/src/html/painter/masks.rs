//! Glyph and path masks. The CPU turns outlines into line segments; the GPU accumulates, per
//! pixel, the signed area each segment covers (see `contribution`, mirrored by the mask shader).

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use kurbo::{BezPath, PathEl};
use skrifa::instance::{LocationRef, NormalizedCoord, Size};
use skrifa::outline::{
    DrawSettings, Engine, HintingInstance, HintingOptions, OutlinePen, SmoothMode, Target,
};
use skrifa::{FontRef, GlyphId, MetadataProvider};

use super::atlas::Shelves;

/// Floats per segment in the segment buffer (two `vec4<f32>` in the shader).
pub(crate) const SEGMENT_FLOATS: usize = 8;

/// Curves are flattened to within this many pixels, like the CPU reference (vello_cpu's
/// `flatten::TOL`): the polygon's corners are on the curve, so a convex edge lies up to this
/// far inside it, and both painters agree on where.
const TOLERANCE: f64 = 0.25;

/// `path` with its shallow curves made straight, as the reference's flattener does before it
/// subdivides anything (`vello_common::flatten_simd`): a quadratic whose control point is
/// within twice the tolerance of its chord, or a cubic whose control points are within 4/3 of
/// it, is one line. Such a curve is within the tolerance of its chord; subdividing it anyway
/// would put the edge elsewhere than the reference does by up to the tolerance.
fn straighten_shallow_curves(path: &BezPath) -> Vec<PathEl> {
    use kurbo::{Line, ParamCurveNearest, Point};
    let near = |chord: Line, p: Point, limit: f64| chord.nearest(p, 0.0).distance_sq <= limit;
    let (mut start, mut last) = (Point::ZERO, Point::ZERO);
    path.elements()
        .iter()
        .map(|&el| {
            let out = match el {
                PathEl::QuadTo(p1, p2)
                    if near(Line::new(last, p2), p1, 4.0 * TOLERANCE * TOLERANCE) =>
                {
                    PathEl::LineTo(p2)
                }
                PathEl::CurveTo(p1, p2, p3)
                    if near(Line::new(last, p3), p1, 16.0 / 9.0 * TOLERANCE * TOLERANCE)
                        && near(Line::new(last, p3), p2, 16.0 / 9.0 * TOLERANCE * TOLERANCE) =>
                {
                    PathEl::LineTo(p3)
                }
                other => other,
            };
            match el {
                PathEl::MoveTo(p) => (start, last) = (p, p),
                PathEl::LineTo(p) | PathEl::QuadTo(_, p) | PathEl::CurveTo(_, _, p) => last = p,
                PathEl::ClosePath => last = start,
            }
            out
        })
        .collect()
}

/// The closed, flattened sub-paths of `path`. Sub-paths without area are dropped.
pub(crate) fn polygons(path: &BezPath) -> Vec<Vec<[f32; 2]>> {
    let mut all: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut current: Vec<[f32; 2]> = Vec::new();
    kurbo::flatten(straighten_shallow_curves(path), TOLERANCE, |el| match el {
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

/// The signed area of a closed polygon. Measured from the first point: with absolute
/// coordinates far from the origin, rounding would leave a sliver of area on a flat polygon.
fn area(polygon: &[[f32; 2]]) -> f32 {
    let origin = polygon[0];
    let mut sum = 0.0;
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
        let (ax, ay) = (a[0] - origin[0], a[1] - origin[1]);
        let (bx, by) = (b[0] - origin[0], b[1] - origin[1]);
        sum += ax * by - bx * ay;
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

/// Coordinates beyond this (in magnitude) are not drawn: they cannot be on a page, and would
/// overflow the integer bounds.
const MAX_COORDINATE: f32 = 1e7;

/// Integer bounds of the polygons, one pixel wider on every side. `None` when there are no
/// points, or one is not finite or beyond `MAX_COORDINATE`.
pub(crate) fn bounds(polygons: &[Vec<[f32; 2]>]) -> Option<[i32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in polygons.iter().flatten() {
        if !(p[0].abs() <= MAX_COORDINATE && p[1].abs() <= MAX_COORDINATE) {
            return None;
        }
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    (x0 <= x1).then(|| {
        [
            x0.floor() as i32 - 1,
            y0.floor() as i32 - 1,
            x1.ceil() as i32 + 1,
            y1.ceil() as i32 + 1,
        ]
    })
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
        self.0
            .quad_to((cx0 as f64, -cy0 as f64), (x as f64, -y as f64));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.curve_to(
            (cx0 as f64, -cy0 as f64),
            (cx1 as f64, -cy1 as f64),
            (x as f64, -y as f64),
        );
    }
    fn close(&mut self) {
        self.0.close_path();
    }
}

/// The hinting the CPU reference (glifo) uses, so glyph shapes match it.
const HINTING: HintingOptions = HintingOptions {
    engine: Engine::AutoFallback,
    target: Target::Smooth {
        mode: SmoothMode::Lcd,
        symmetric_rendering: false,
        preserve_linear_metrics: true,
    },
};

/// What the segment `p0 -> p1` adds to the pixel whose top left corner is `(px, py)`: the height
/// of the part of the segment inside the pixel's row, times the share of the pixel to the right
/// of it, signed by the segment's direction. Summed over a closed outline this is the winding
/// number weighted by coverage. The mask shader computes exactly this.
#[cfg(test)]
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
    let g = |t: f32| {
        if t <= 0.0 {
            t
        } else if t >= 1.0 {
            0.5
        } else {
            t - 0.5 * t * t
        }
    };
    let share = if (tb - ta).abs() < 1e-4 {
        (1.0 - ta).clamp(0.0, 1.0)
    } else {
        (g(tb) - g(ta)) / (tb - ta)
    };
    (yb - ya) * share * (y1 - y0).signum()
}

/// The atlas the GPU produces from segments (`SEGMENT_FLOATS` each: `x0, y0, x1, y1`, the right
/// edge of the mask, padding): each segment adds its `contribution` to the pixels of its rows
/// from its left end to the right edge. `size * size` values, row by row.
#[cfg(all(test, feature = "html-reference"))]
pub(crate) fn accumulate_segments(segments: &[f32], size: u32) -> Vec<f32> {
    let n = size as i32;
    let mut out = vec![0.0f32; (size * size) as usize];
    for s in segments.chunks_exact(SEGMENT_FLOATS) {
        let (p0, p1, right) = ([s[0], s[1]], [s[2], s[3]], s[4]);
        let y_lo = (p0[1].min(p1[1]).floor() as i32).max(0);
        let y_hi = (p0[1].max(p1[1]).ceil() as i32).min(n);
        let x_lo = (p0[0].min(p1[0]).floor() as i32).max(0);
        let x_hi = (right.ceil() as i32).min(n);
        for y in y_lo..y_hi {
            for x in x_lo..x_hi {
                out[(y * n + x) as usize] += contribution(x as f32, y as f32, p0, p1);
            }
        }
    }
    out
}

/// The accumulation buffer the GPU produces for `lines` (`x0, y0, x1, y1` each) in a mask of
/// `width x height` pixels, row by row.
#[cfg(test)]
pub(crate) fn accumulate(lines: &[[f32; 4]], width: u32, height: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; (width * height) as usize];
    for line in lines {
        for y in 0..height {
            for x in 0..width {
                out[(y * width + x) as usize] +=
                    contribution(x as f32, y as f32, [line[0], line[1]], [line[2], line[3]]);
            }
        }
    }
    out
}

/// Coverage from an accumulated value.
#[cfg(test)]
pub(crate) fn coverage(acc: f32, even_odd: bool) -> f32 {
    if even_odd {
        (acc - 2.0 * (acc * 0.5).round()).abs()
    } else {
        acc.abs().min(1.0)
    }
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

/// What a hinting instance was made for: the font (its blob's id and its index), the bits of
/// the size and the hash of the variation coordinates.
type HinterKey = (u64, u32, u32, u64);

/// Hinting instances kept at most; a page has a few fonts and sizes. Past it all are dropped
/// (a page that animates its font size makes a new one at every step).
const MAX_HINTERS: usize = 64;

/// Glyphs without a mask kept at most; past it all are forgotten. An animated size on text
/// with spaces makes new keys at every step and may never overflow the atlas.
const MAX_EMPTY: usize = 4096;

/// The CPU side of the mask atlas: which masks exist, and the segments of the new ones.
pub(crate) struct MaskCache {
    shelves: Shelves,
    map: HashMap<Key, Entry>,
    /// Glyphs looked up before that have no mask: no outline (a space), or one that is too large.
    empty: HashSet<Key>,
    /// `None` where the font cannot be hinted. Kept when the atlas is emptied.
    hinters: HashMap<HinterKey, Option<HintingInstance>>,
    /// Outlines extracted and hinting instances made so far.
    #[cfg(test)]
    pub(crate) made: (usize, usize),
    /// Segments of the masks added since `begin_frame`, in atlas pixels.
    pub(crate) segments: Vec<f32>,
    /// A mask did not fit since `begin_frame`.
    pub(crate) overflow: bool,
    /// The atlas texture must be cleared before the next mask pass.
    pub(crate) fresh: bool,
}

impl MaskCache {
    pub(crate) fn new(size: u32) -> Self {
        Self {
            shelves: Shelves::new(size),
            map: HashMap::new(),
            empty: HashSet::new(),
            hinters: HashMap::new(),
            #[cfg(test)]
            made: (0, 0),
            segments: Vec::new(),
            overflow: false,
            fresh: true,
        }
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
        self.empty.clear();
        self.segments.clear();
        self.overflow = false;
        self.fresh = true;
    }

    pub(crate) fn get(&self, key: &Key) -> Option<Entry> {
        self.map.get(key).copied()
    }

    /// Whether the glyph was found to have no mask.
    pub(crate) fn is_empty_glyph(&self, key: &Key) -> bool {
        self.empty.contains(key)
    }

    /// Remembers that the glyph has no mask.
    pub(crate) fn insert_empty(&mut self, key: Key) {
        if self.empty.len() >= MAX_EMPTY {
            self.empty.clear();
        }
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

    /// How many glyph masks and path masks the cache holds (tests).
    #[cfg(test)]
    pub(crate) fn counts(&self) -> (usize, usize) {
        let glyphs = self
            .map
            .keys()
            .filter(|key| matches!(key, Key::Glyph { .. }))
            .count();
        (glyphs, self.map.len() - glyphs)
    }

    /// Adds the mask of `polygons`, whose integer `bounds` (from `bounds()`) become the mask's
    /// rectangle. `off` is stored in the entry. `None` (and `overflow`) when it does not fit.
    pub(crate) fn insert(
        &mut self,
        key: Key,
        polygons: &[Vec<[f32; 2]>],
        bounds: [i32; 4],
        off: [i32; 2],
    ) -> Option<Entry> {
        let (width, height) = (
            (bounds[2] - bounds[0]) as u32,
            (bounds[3] - bounds[1]) as u32,
        );
        let Some((x, y)) = self.shelves.alloc(width, height) else {
            self.overflow = true;
            return None;
        };
        let right = (x + width) as f32;
        for line in lines(
            polygons,
            (x as i32 - bounds[0]) as f32,
            (y as i32 - bounds[1]) as f32,
        ) {
            self.segments
                .extend_from_slice(&[line[0], line[1], line[2], line[3], right, 0.0, 0.0, 0.0]);
        }
        let entry = Entry {
            x,
            y,
            width,
            height,
            off_x: off[0],
            off_y: off[1],
        };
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
        assert!(
            (at(2, 1) - 0.5).abs() < 1e-5,
            "left edge half covered: {}",
            at(2, 1)
        );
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
        assert!(
            (total(&acc) - expected as f32).abs() < 0.01,
            "{} vs {expected}",
            total(&acc)
        );
        assert!(acc.iter().all(|a| coverage(*a, false) <= 1.0 + 1e-4));

        let circle = kurbo::Circle::new((32.0, 32.0), 20.0).to_path(0.01);
        let acc = accumulate(&lines(&polygons(&circle), 0.0, 0.0), 64, 64);
        // The polygon is inside the circle, by at most the flattening tolerance.
        let (outer, inner) = (
            std::f32::consts::PI * 400.0,
            std::f32::consts::PI * (20.0 - TOLERANCE as f32).powi(2),
        );
        assert!(
            total(&acc) <= outer + 0.01 && total(&acc) >= inner,
            "{} not between {inner} and {outer}",
            total(&acc)
        );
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
    fn shallow_curves_are_one_line_like_the_reference() {
        let triangle_with = |bulge: f64, cubic: bool| {
            let mut path = BezPath::new();
            path.move_to((0.0, 0.0));
            if cubic {
                path.curve_to((3.0, -bulge), (7.0, -bulge), (10.0, 0.0));
            } else {
                path.quad_to((5.0, -bulge), (10.0, 0.0));
            }
            path.line_to((5.0, 8.0));
            path.close_path();
            polygons(&path)[0].len()
        };
        // The three corners only: the curve stayed one segment.
        assert_eq!(triangle_with(0.49, false), 3);
        assert_eq!(triangle_with(0.33, true), 3);
        // Beyond the limit the curve is subdivided.
        assert!(triangle_with(0.6, false) > 3);
        assert!(triangle_with(0.4, true) > 3);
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
    fn a_degenerate_sub_path_far_from_the_origin_is_still_dropped() {
        let mut path = kurbo::Rect::new(3000.0, 2000.0, 3010.0, 2005.0).to_path(0.1);
        // Three points on a line. Measured from the origin, f32 rounding leaves an area of
        // -0.25 here (past the 1e-4 filter); measured from the first point it is -6e-5.
        path.move_to((3000.432861328125, 2000.7623291015625));
        path.line_to((3001.432861328125, 2029.7623291015625));
        path.line_to((3002.432861328125, 2058.76220703125));
        path.close_path();
        let polygons = polygons(&path);
        assert_eq!(polygons.len(), 1);
        assert_eq!(as_rect(&polygons), Some([3000.0, 2000.0, 3010.0, 2005.0]));
    }

    #[test]
    fn bounds_refuse_what_is_not_finite_or_absurd() {
        let square = |x: f32| vec![vec![[0.0, 0.0], [x, 0.0], [x, 1.0]]];
        assert!(bounds(&square(5.0)).is_some());
        assert!(bounds(&square(1e7)).is_some());
        assert_eq!(bounds(&square(f32::NAN)), None);
        assert_eq!(bounds(&square(f32::INFINITY)), None);
        assert_eq!(bounds(&square(f32::NEG_INFINITY)), None);
        assert_eq!(bounds(&square(1e8)), None);
        assert_eq!(bounds(&square(-3e38)), None);
    }

    #[test]
    fn the_cache_places_masks_and_reports_overflow() {
        let mut cache = MaskCache::new(32);
        let polygons = polygons(&kurbo::Rect::new(0.0, 0.0, 10.0, 10.0).to_path(0.1));
        let b = bounds(&polygons).unwrap();
        let key = Key::Path {
            hash: path_hash(&polygons, [b[0], b[1]]),
            width: 12,
            height: 12,
            even_odd: false,
        };
        cache.begin_frame();
        let entry = cache.insert(key.clone(), &polygons, b, [0, 0]).unwrap();
        assert_eq!((entry.width, entry.height), (12, 12));
        // Two vertical sides: horizontal ones add nothing and are left out.
        assert_eq!(cache.segments.len(), 2 * SEGMENT_FLOATS);
        assert_eq!(cache.segments[4], (entry.x + entry.width) as f32);
        assert_eq!(cache.get(&key), Some(entry));

        let big = super::polygons(&kurbo::Rect::new(0.0, 0.0, 40.0, 40.0).to_path(0.1));
        let bb = bounds(&big).unwrap();
        assert!(
            cache
                .insert(
                    Key::Path {
                        hash: 1,
                        width: 42,
                        height: 42,
                        even_odd: false
                    },
                    &big,
                    bb,
                    [0, 0]
                )
                .is_none()
        );
        assert!(cache.overflow);
        cache.reset(64);
        assert!(cache.fresh && cache.get(&key).is_none() && cache.size() == 64);
    }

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

    #[test]
    fn the_glyphs_without_a_mask_are_bounded() {
        let glyph = |size: u32| Key::Glyph {
            font: 1,
            index: 0,
            glyph: 3,
            size,
            coords: 0,
            shape: [0; 10],
            bin: [0, 0],
            hint: true,
        };
        let mut cache = MaskCache::new(32);
        for size in 0..MAX_EMPTY as u32 * 2 + 7 {
            cache.insert_empty(glyph(size));
            assert!(cache.empty.len() <= MAX_EMPTY);
        }
        let mut cache = MaskCache::new(32);
        for size in 0..MAX_EMPTY as u32 {
            cache.insert_empty(glyph(size));
        }
        assert_eq!(cache.empty.len(), MAX_EMPTY);
        let key = glyph(u32::MAX);
        cache.insert_empty(key.clone());
        assert!(cache.is_empty_glyph(&key), "a key inserted after the clearing is kept");
        assert_eq!(cache.empty.len(), 1);
    }
}
