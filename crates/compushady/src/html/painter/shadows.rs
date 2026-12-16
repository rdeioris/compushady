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
