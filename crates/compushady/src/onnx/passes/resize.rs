//! Resize as lookup tables: where each row and column of the output reads the input.

use crate::onnx::graph::{Coordinates, Interpolation, Taps};

/// `scale` is the one the file gives, or `output / input` where it gives sizes. `input` and
/// `output` are at least 1 and below 2^24, so an f32 holds every position. The positions are
/// computed here as onnxruntime does, in f32, so that no GPU rounds a coordinate its own way.
pub(crate) fn taps(
    input: usize,
    output: usize,
    scale: f32,
    interpolation: Interpolation,
    coordinates: Coordinates,
) -> Taps {
    let last = (input - 1) as f32;
    let mut taps = Taps {
        low: Vec::with_capacity(output),
        high: Vec::with_capacity(output),
        weight: Vec::with_capacity(output),
    };
    for position in 0..output {
        let x = position as f32;
        let half_pixel = (x + 0.5) / scale - 0.5;
        let at = match coordinates {
            Coordinates::HalfPixel => half_pixel,
            Coordinates::PytorchHalfPixel if output == 1 => 0.0,
            Coordinates::PytorchHalfPixel => half_pixel,
            Coordinates::HalfPixelSymmetric => {
                // What a size that was cut leaves over goes to both edges alike.
                let adjustment = output as f32 / (scale * input as f32);
                // Added from the left, as onnxruntime does: with the half pixel position
                // computed first, a whole number can come out just below itself.
                input as f32 / 2.0 * (1.0 - adjustment) + (x + 0.5) / scale - 0.5
            }
            Coordinates::AlignCorners if output == 1 => 0.0,
            Coordinates::AlignCorners => x * last / (output - 1) as f32,
            Coordinates::Asymmetric => x / scale,
        };
        let nearest = match interpolation {
            Interpolation::Linear => {
                let at = at.clamp(0.0, last);
                let low = at.floor() as usize;
                taps.low.push(low);
                taps.high.push((low + 1).min(input - 1));
                taps.weight.push(at - low as f32);
                continue;
            }
            Interpolation::Floor => at.floor(),
            Interpolation::Ceil => at.ceil(),
            Interpolation::RoundPreferFloor => (at - 0.5).ceil(),
            Interpolation::RoundPreferCeil => (at + 0.5).floor(),
        };
        let index = nearest.clamp(0.0, last) as usize;
        taps.low.push(index);
        taps.high.push(index);
        taps.weight.push(0.0);
    }
    taps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::graph::{Coordinates as C, Interpolation as I};

    #[test]
    fn nearest_doubling_repeats_every_position() {
        let t = taps(2, 4, 2.0, I::Floor, C::Asymmetric);
        assert_eq!(t.low, [0, 0, 1, 1]);
        assert_eq!(t.high, t.low);
        assert_eq!(t.weight, [0.0; 4]);
    }

    #[test]
    fn linear_half_pixel_weights() {
        let t = taps(2, 4, 2.0, I::Linear, C::HalfPixel);
        assert_eq!(t.low, [0, 0, 0, 1]);
        assert_eq!(t.high, [1, 1, 1, 1]);
        assert_eq!(t.weight, [0.0, 0.25, 0.75, 0.0]);
    }

    #[test]
    fn align_corners_ends_on_the_last_position() {
        let t = taps(4, 8, 2.0, I::Linear, C::AlignCorners);
        assert_eq!((t.low[0], t.weight[0]), (0, 0.0));
        assert_eq!((t.low[7], t.high[7], t.weight[7]), (3, 3, 0.0));
    }

    #[test]
    fn a_coordinate_between_two_positions_goes_where_the_rule_says() {
        // Output 5 of a doubling, asymmetric, is 2.5; output 4 is 2.
        let at = |rule| {
            let t = taps(4, 8, 2.0, rule, C::Asymmetric);
            (t.low[4], t.low[5])
        };
        assert_eq!(at(I::RoundPreferFloor), (2, 2));
        assert_eq!(at(I::RoundPreferCeil), (2, 3));
        assert_eq!(at(I::Floor), (2, 2));
        assert_eq!(at(I::Ceil), (2, 3));
    }

    #[test]
    fn the_symmetric_rule_adds_in_the_order_of_onnxruntime() {
        // The last position is 2 exactly. Its offset added to a half pixel position already
        // computed rounds to 1.9999998, which Floor takes to 1.
        let t = taps(3, 4, 1.5, I::Floor, C::HalfPixelSymmetric);
        assert_eq!(t.low, [0, 0, 1, 2]);
    }

    #[test]
    fn the_nearest_rules_on_either_side_of_a_half() {
        // Thirds: 1/3 and 2/3 past each position. The last ones are past the input.
        let low = |rule| taps(4, 12, 3.0, rule, C::Asymmetric).low;
        assert_eq!(low(I::Floor), [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
        assert_eq!(low(I::Ceil), [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3]);
        let nearest = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        assert_eq!(low(I::RoundPreferFloor), nearest);
        assert_eq!(low(I::RoundPreferCeil), nearest);
    }

    #[test]
    fn each_coordinate_rule_has_its_own_positions() {
        // 4 to 2: the weights of the first output position.
        let first = |rule| {
            let t = taps(4, 2, 0.5, I::Linear, rule);
            (t.low[0], t.weight[0], t.low[1], t.weight[1])
        };
        assert_eq!(first(C::HalfPixel), (0, 0.5, 2, 0.5));
        assert_eq!(first(C::PytorchHalfPixel), (0, 0.5, 2, 0.5));
        assert_eq!(first(C::HalfPixelSymmetric), (0, 0.5, 2, 0.5));
        assert_eq!(first(C::AlignCorners), (0, 0.0, 3, 0.0));
        assert_eq!(first(C::Asymmetric), (0, 0.0, 2, 0.0));
        // A scale of 1.5 on 3 is 4.5, cut to 4: the symmetric rule centres what is left.
        let t = taps(3, 4, 1.5, I::Linear, C::HalfPixelSymmetric);
        let plain = taps(3, 4, 1.5, I::Linear, C::HalfPixel);
        assert_ne!(t, plain);
        assert_eq!(t.low[0], 0);
        assert!((t.weight[0] - 0.0).abs() < 1e-6, "{t:?}");
        assert!((t.weight[1] - 2.0 / 3.0).abs() < 1e-6, "{t:?}");
        // One output position: pytorch and align_corners take the first.
        for rule in [C::PytorchHalfPixel, C::AlignCorners] {
            let t = taps(5, 1, 0.2, I::Linear, rule);
            assert_eq!((t.low[0], t.weight[0]), (0, 0.0), "{rule:?}");
        }
        assert_eq!(taps(5, 1, 0.2, I::Linear, C::HalfPixel).low, [2]);
    }

    #[test]
    fn every_position_read_is_one_of_the_input() {
        let rules = [
            C::HalfPixel,
            C::HalfPixelSymmetric,
            C::PytorchHalfPixel,
            C::AlignCorners,
            C::Asymmetric,
        ];
        let interpolations = [
            I::Linear,
            I::Floor,
            I::Ceil,
            I::RoundPreferFloor,
            I::RoundPreferCeil,
        ];
        for input in [1usize, 2, 3, 7, 20] {
            for scale in [0.3f32, 0.6, 1.0, 1.7, 3.0] {
                let output = ((input as f32 * scale).floor() as usize).max(1);
                for rule in rules {
                    for interpolation in interpolations {
                        let t = taps(input, output, scale, interpolation, rule);
                        let what = format!("{input} by {scale} {rule:?} {interpolation:?}");
                        assert_eq!(t.low.len(), output, "{what}");
                        assert_eq!(t.high.len(), output, "{what}");
                        assert_eq!(t.weight.len(), output, "{what}");
                        assert!(t.low.iter().chain(&t.high).all(|i| *i < input), "{what}");
                        assert!(t.weight.iter().all(|w| (0.0..1.0).contains(w)), "{what}");
                    }
                }
            }
        }
    }
}
