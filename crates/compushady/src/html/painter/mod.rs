//! The GPU painter: Blitz paint commands turned into instances and masks, drawn by compushady.

pub(crate) mod atlas;
pub(crate) mod gpu;
pub(crate) mod masks;
pub(crate) mod scene;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Synthetic bold: the glyphs are drawn regular.
    Embolden,
}

impl Unsupported {
    #[cfg(test)]
    pub(crate) const ALL: [Unsupported; 12] = [
        Unsupported::Layer,
        Unsupported::Gradient,
        Unsupported::Image,
        Unsupported::Shadow,
        Unsupported::Filter,
        Unsupported::MaskLayer,
        Unsupported::NestedRoundedClip,
        Unsupported::TransformedClip,
        Unsupported::PathClip,
        Unsupported::GlyphStroke,
        Unsupported::HugeMask,
        Unsupported::Embolden,
    ];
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
                "compushady::html: {kind:?} is not drawn by this version (drawn without the effect)"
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
