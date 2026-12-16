//! The GPU painter: Blitz paint commands turned into instances and masks, drawn by compushady.

pub(crate) mod atlas;
pub(crate) mod gpu;
pub(crate) mod images;
pub(crate) mod layers;
pub(crate) mod masks;
pub(crate) mod paints;
pub(crate) mod scene;
pub(crate) mod shadows;

use images::ImageCache;
use layers::LayerAtlas;
use masks::MaskCache;

/// Floats per instance (eight `vec4<f32>` in the shader).
pub(crate) const INSTANCE_FLOATS: usize = 32;

/// A filled rounded rectangle.
pub(crate) const KIND_FILL: f32 = 0.0;
/// The stroke of a rounded rectangle, centred on its edge.
pub(crate) const KIND_STROKE: f32 = 1.0;
/// Coverage read from the mask atlas.
pub(crate) const KIND_MASK: f32 = 2.0;
/// A CSS box shadow: a blurred rounded rectangle in closed form.
pub(crate) const KIND_SHADOW: f32 = 3.0;
/// An opacity group: `rect` in whole page pixels, `mask[0..2]` its place in the layer atlas,
/// `color` its alpha four times.
pub(crate) const KIND_LAYER: f32 = 4.0;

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
    /// Top left of the mask in the atlas, 1.0 for the even-odd rule, and unused.
    pub mask: [f32; 4],
    /// Records (see `Scene::record`), 0 for none: what colours the instance (`color` then
    /// multiplies it), its innermost clip, and what its kind needs.
    pub paint: f32,
    pub clips: f32,
    pub extra: f32,
}

impl Instance {
    pub(crate) fn write(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.rect);
        out.extend_from_slice(&self.radii);
        out.extend_from_slice(&self.transform[..4]);
        out.extend_from_slice(&[self.transform[4], self.transform[5], self.stroke, self.kind]);
        out.extend_from_slice(&self.color);
        out.extend_from_slice(&self.clip);
        out.extend_from_slice(&self.mask);
        out.extend_from_slice(&[self.paint, self.clips, self.extra, 0.0]);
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
            mask: four(24),
            paint: f[28],
            clips: f[29],
            extra: f[30],
        }
    }
}

/// The instances drawn in one pass: the page, or an opacity group drawn into the layer atlas
/// of its depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Surface {
    pub first: u32,
    pub count: u32,
    /// 0 for the page; a group inside a group of depth `d` has depth `d + 1`.
    pub depth: u32,
    /// Added to page pixels to land in the target (whole pixels).
    pub origin: [i32; 2],
}

/// A painted page: what goes to the GPU buffer, the instances first and then the records
/// they point to.
#[derive(Default)]
pub(crate) struct Scene {
    pub instances: Vec<f32>,
    pub records: Vec<f32>,
    /// Deepest first; the page (depth 0, origin 0) last.
    pub surfaces: Vec<Surface>,
}

impl Scene {
    pub(crate) fn clear(&mut self) {
        self.instances.clear();
        self.records.clear();
        self.surfaces.clear();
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

/// What is in the atlases.
pub(crate) struct Caches {
    pub masks: MaskCache,
    pub images: ImageCache,
    /// Indexed by the depth of the groups modulo 2.
    pub layers: [LayerAtlas; 2],
}

impl Caches {
    /// `max_size`: the largest side of an atlas the device takes.
    pub(crate) fn new(atlas_size: u32, max_size: u32) -> Self {
        Self {
            masks: MaskCache::new(atlas_size),
            images: ImageCache::new(max_size),
            layers: [LayerAtlas::new(), LayerAtlas::new()],
        }
    }
}

/// What this version leaves out; `instead` says what is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unsupported {
    /// Blend and compositing modes other than the default (`plus-lighter` included).
    Blend,
    /// Resources, custom paints and patterns as brushes.
    CustomPaint,
    Filter,
    /// Mask layers, and the `DestIn` layer of `background-clip: text`.
    MaskLayer,
    GlyphStroke,
    /// A path, glyph or clip path wider or taller than 4096 pixels.
    HugeMask,
    /// An image that does not fit in the largest image atlas.
    HugeImage,
    /// An opacity group that does not fit in the largest layer atlas.
    HugeLayer,
    /// Synthetic bold.
    Embolden,
    /// A radial gradient with two centres (SVG's focal point).
    FocalGradient,
}

impl Unsupported {
    #[cfg(test)]
    pub(crate) const ALL: [Unsupported; 10] = [
        Unsupported::Blend,
        Unsupported::CustomPaint,
        Unsupported::Filter,
        Unsupported::MaskLayer,
        Unsupported::GlyphStroke,
        Unsupported::HugeMask,
        Unsupported::HugeImage,
        Unsupported::HugeLayer,
        Unsupported::Embolden,
        Unsupported::FocalGradient,
    ];

    /// What is drawn in its place.
    fn instead(self) -> &'static str {
        match self {
            Unsupported::Blend => "blended as normal source over",
            Unsupported::CustomPaint => "not drawn",
            Unsupported::Filter => "drawn unfiltered",
            Unsupported::MaskLayer => "the content is drawn unmasked, the mask is not drawn",
            Unsupported::GlyphStroke => "the text is filled",
            Unsupported::HugeMask => "not drawn; a clip clips by its bounding box",
            Unsupported::HugeImage => "not drawn",
            Unsupported::HugeLayer => "its parts are faded one by one",
            Unsupported::Embolden => "drawn regular",
            Unsupported::FocalGradient => "drawn in its first colour",
        }
    }
}

/// Remembers which unsupported kinds were already logged.
#[derive(Default)]
pub(crate) struct Warned(u32);

impl Warned {
    pub(crate) fn once(&mut self, kind: Unsupported) {
        let bit = 1u32 << kind as u32;
        if self.0 & bit == 0 {
            self.0 |= bit;
            log::warn!(
                "compushady::html: {kind:?} is not supported by this version: {}",
                kind.instead()
            );
        }
    }

    /// The kinds logged so far, in declaration order (tests).
    #[cfg(test)]
    pub(crate) fn kinds(&self) -> Vec<Unsupported> {
        Unsupported::ALL
            .into_iter()
            .filter(|kind| self.0 & (1u32 << *kind as u32) != 0)
            .collect()
    }
}
