//! Brushes turned into the records the page shader colours pixels from.

use kurbo::{Affine, Point};
use peniko::color::Srgb;
use peniko::{Color, Extend, Gradient, GradientKind, ImageQuality, ImageSampler};

use super::images::ImageEntry;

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

/// A radial gradient whose two circles have different centres: SVG's focal point (CSS
/// gradients have one centre). `gradient` draws it in its first colour.
pub(crate) fn two_centred(gradient: &Gradient) -> bool {
    matches!(gradient.kind, GradientKind::Radial(p)
        if (p.end_center - p.start_center).hypot() > 1e-6)
}

/// `to_page` takes the gradient's space to page pixels. The colours are interpolated in sRGB,
/// premultiplied, as Blitz makes CSS gradients (SVG asks for unpremultiplied interpolation).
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
            if length.abs() < 1e-6 || two_centred(gradient) {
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
        // CSS: a stop before the previous one is moved to it. Offsets outside 0..1 and offsets
        // going down are drawn as CSS says; the CPU reference paints the first stop flat.
        last = last.max(stop.offset);
        let [r, g, b, a] = colour(i).components;
        record.extend_from_slice(&[last, 0.0, 0.0, 0.0, r * a, g * a, b * a, a]);
    }
    Some(GradientPaint::Record(record))
}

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
    fn stops_outside_zero_to_one_or_going_down_follow_css() {
        let line = |stops: [(f32, Color); 2]| {
            Gradient::new_linear((0.0, 0.0), (100.0, 0.0)).with_stops(stops)
        };
        // [red@0, blue@1.5]: at x = 50, t = 0.5 is a third of the way; at x = 100, two thirds.
        let r = record(&line([(0.0, RED), (1.5, BLUE)]), Affine::IDENTITY);
        near(sample(&r, [50.0, 0.0]), [2.0 / 3.0, 0.0, 1.0 / 3.0, 1.0]);
        near(sample(&r, [100.0, 0.0]), [1.0 / 3.0, 0.0, 2.0 / 3.0, 1.0]);
        // [red@0, green@0.6, blue@0.4]: blue is moved to 0.6, so it starts there.
        let green = Color::from_rgb8(0, 255, 0);
        let g = Gradient::new_linear((0.0, 0.0), (100.0, 0.0)).with_stops([
            (0.0, RED),
            (0.6, green),
            (0.4, BLUE),
        ]);
        let r = record(&g, Affine::IDENTITY);
        near(sample(&r, [30.0, 0.0]), [0.5, 0.5, 0.0, 1.0]);
        // Just before 0.6 the ramp is still green, from 0.6 on it is blue (x = 60 itself is
        // the float edge of two stops at one offset).
        near(sample(&r, [59.0, 0.0]), [0.0166667, 0.983333, 0.0, 1.0]);
        near(sample(&r, [61.0, 0.0]), [0.0, 0.0, 1.0, 1.0]);
        near(sample(&r, [90.0, 0.0]), [0.0, 0.0, 1.0, 1.0]);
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
