//! What a model is trained with: how far its scores are from the right classes.

use super::super::ElementType;
use super::super::value::{Array, Numbers, Value};
use super::Call;
use crate::Result;

enum Reduction {
    None,
    Sum,
    Mean,
}

/// NegativeLogLikelihoodLoss, and SoftmaxCrossEntropyLoss, which is the same of a LogSoftmax.
pub(super) fn loss(call: &Call) -> Result<Vec<Value>> {
    let scores = call.array(0)?;
    let labels = call.array(1)?;
    let shape = scores.shape();
    let [batch, classes, ref rest @ ..] = *shape else {
        return Err(call.invalid(format!("scores of {shape:?}")));
    };
    let places: Vec<usize> = [&[batch], rest].concat();
    if labels.shape() != places {
        let labels = labels.shape();
        return Err(call.invalid(format!("labels of {labels:?} for scores of {shape:?}")));
    }
    call.same_type(scores, &[call.optional(2)?])?;
    let reduction = match call.text("reduction", "mean")? {
        "none" => Reduction::None,
        "sum" => Reduction::Sum,
        "mean" => Reduction::Mean,
        other => return Err(call.invalid(format!("reduction {other:?}"))),
    };
    let ignored = call.attribute("ignore_index", super::proto::AttributeType::Int)?;
    let ignored = ignored.map(|a| a.int);
    call.elements(shape)?;
    let count = call.elements(&places)?;
    let mut values = call.floats(0)?;
    // How far apart two classes of a place are.
    let after: usize = if count == 0 { 0 } else { rest.iter().product() };
    let is_softmax = call.node.op == "SoftmaxCrossEntropyLoss";
    if is_softmax && !values.is_empty() {
        for block in values.chunks_mut(classes * after) {
            super::matrix::log_softmax(block, after);
        }
    }
    let weights = match call.optional(2)? {
        Some(weights) if weights.shape() != [classes] => {
            let weights = weights.shape();
            return Err(call.invalid(format!("weights of {weights:?} for {classes} classes")));
        }
        Some(_) => Some(call.floats(2)?),
        None => None,
    };
    let labels = call.ints(1)?.expect("read above");
    let mut losses = Vec::with_capacity(count);
    let (mut sum, mut total) = (0.0, 0.0);
    for (at, label) in labels.into_iter().enumerate() {
        if Some(label) == ignored {
            losses.push(0.0);
            continue;
        }
        let class = usize::try_from(label).ok().filter(|class| *class < classes);
        let class = class.ok_or_else(|| call.invalid(format!("class {label} of {classes}")))?;
        let weight = weights.as_ref().map_or(1.0, |w| w[class]);
        let value = values[(at / after * classes + class) * after + at % after];
        let loss = -value * weight;
        losses.push(loss);
        sum += loss;
        total += weight;
    }
    let mut made = match reduction {
        Reduction::None => call.result(scores, places, losses)?,
        Reduction::Sum => call.result(scores, vec![], vec![sum])?,
        Reduction::Mean => call.result(scores, vec![], vec![sum / total])?,
    };
    if is_softmax && call.node.outputs.len() > 1 {
        made.extend(call.result(scores, shape.to_vec(), values)?);
    }
    Ok(made)
}

/// HannWindow, HammingWindow and BlackmanWindow.
pub(super) fn window(call: &Call) -> Result<Vec<Value>> {
    let given = call.array(0)?.element_type();
    if !matches!(given, ElementType::Int32 | ElementType::Int64) {
        return Err(call.invalid(format!("a size of {given}")));
    }
    let size = call.single(0)?.expect("read above");
    // Hamming's is given by attributes since operator set 29.
    let own = call.node.op == "HammingWindow" && call.node.opset >= 29;
    let [a, b, c] = match call.node.op.as_str() {
        "HannWindow" => [0.5, 0.5, 0.0],
        "HammingWindow" if own => [call.float("alpha", 0.54)?, call.float("beta", 0.46)?, 0.0],
        "HammingWindow" => [25.0 / 46.0, 21.0 / 46.0, 0.0],
        _ => [0.42, 0.5, 0.08],
    };
    // A whole number, and none that an f64 rounds has room.
    if size < 0.0 {
        return Err(call.invalid(format!("a window of {size}")));
    }
    let length = call.elements(&[size as usize])?;
    let periodic = call.flag("periodic", true)?;
    let period = if periodic {
        length
    } else {
        length.saturating_sub(1)
    };
    let value = |n: usize| {
        // 0 by 0 for a symmetric window of one element: a NaN, as ONNX's own form of it has.
        let turn = std::f64::consts::TAU * n as f64 / period as f64;
        a - b * turn.cos() + c * (2.0 * turn).cos()
    };
    let to = call.int("output_datatype", 1)?;
    let kind = ElementType::from_onnx(i32::try_from(to).unwrap_or(0));
    if matches!(
        kind,
        ElementType::Bool | ElementType::String | ElementType::Other(_)
    ) {
        return Err(call.invalid(format!("output_datatype {to}")));
    }
    // An integer is cut from a 32-bit float, as in ONNX's own form: in 64 bits the 1 in the middle
    // of a window may be a little less.
    let floats = (0..length).map(value);
    let floats = Numbers::Floats(match kind.is_float() {
        true => floats.collect(),
        false => floats.map(|v| f64::from(v as f32)).collect(),
    });
    Ok(vec![Array::of_numbers(kind, vec![length], &floats)?.into()])
}

/// The places in the input that a GridSample reads for each place of its output.
pub(super) fn affine_grid(call: &Call) -> Result<Vec<Value>> {
    let theta = call.array(0)?;
    let size = call.dimensions(1)?;
    let size = size.ok_or_else(|| call.invalid("no size"))?;
    let sizes: Option<Vec<usize>> = size.iter().map(|d| usize::try_from(*d).ok()).collect();
    let sizes = sizes.filter(|s| matches!(s.len(), 4 | 5));
    let sizes = sizes.ok_or_else(|| call.invalid(format!("a size of {size:?}")))?;
    let (batch, plane) = (sizes[0], &sizes[2..]);
    let rank = plane.len();
    if theta.shape() != [batch, rank, rank + 1] {
        let theta = theta.shape();
        return Err(call.invalid(format!("theta of {theta:?} for a size of {size:?}")));
    }
    let corners = call.flag("align_corners", false)?;
    let shape = [&[batch], plane, &[rank]].concat();
    let count = call.elements(&shape)?;
    let theta_values = call.floats(0)?;
    let mut out = Vec::with_capacity(count);
    if count > 0 {
        let steps = super::strides(plane);
        let place = |at: usize, size: usize| match corners {
            // The start, where there is one place alone: as the depth in ONNX's own form.
            true if size == 1 => -1.0,
            true => 2.0 * at as f64 / (size - 1) as f64 - 1.0,
            false => (2.0 * at as f64 + 1.0) / size as f64 - 1.0,
        };
        for matrix in theta_values.chunks(rank * (rank + 1)) {
            for at in 0..plane.iter().product() {
                // x first, which is the last dimension.
                let from: Vec<f64> = (0..rank)
                    .rev()
                    .map(|axis| place(at / steps[axis] % plane[axis], plane[axis]))
                    .collect();
                for row in matrix.chunks(rank + 1) {
                    let turned: f64 = row.iter().zip(&from).map(|(m, x)| m * x).sum();
                    out.push(turned + row[rank]);
                }
            }
        }
    }
    call.result(theta, shape, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::cpu::tests::{HUGE, empty, line, made, needs_room, refused, run, run_in};
    use crate::onnx::cpu::tests::{strings, value, wrong, wrong_for};
    use crate::onnx::testing::Attr;

    const LOSSES: [&str; 2] = ["NegativeLogLikelihoodLoss", "SoftmaxCrossEntropyLoss"];
    const WINDOWS: [&str; 3] = ["HannWindow", "HammingWindow", "BlackmanWindow"];

    fn scores() -> Value {
        value(&[2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
    }

    fn likelihood(labels: Value, attributes: &[Attr]) -> (Vec<usize>, Vec<f32>) {
        made(13, LOSSES[0], &[scores(), labels], attributes)
    }

    #[test]
    fn a_class_that_is_not_there_is_an_error() {
        for op in LOSSES {
            for class in [3, -1, i64::MIN, i64::MAX] {
                let given = [scores(), line(&[0, class])];
                let error = wrong(13, op, &given, &[]);
                assert!(error.contains(&format!("class {class} of 3")), "{error}");
                // Another one is ignored.
                wrong_for(
                    &format!("class {class} of 3"),
                    13,
                    op,
                    &given,
                    &[Attr::Int("ignore_index", 1)],
                );
                let ignored = [
                    Attr::Int("ignore_index", class),
                    Attr::Str("reduction", "sum"),
                ];
                run(13, op, &given, &ignored).unwrap();
            }
            wrong_for(
                "class 0 of 0",
                13,
                op,
                &[empty(&[1, 0]), line(&[0i64])],
                &[],
            );
        }
    }

    #[test]
    fn labels_are_of_int32_or_int64() {
        let none = [Attr::Str("reduction", "none")];
        let expected = (vec![2], vec![-3.0, -4.0]);
        assert_eq!(likelihood(line(&[2i32, 0]), &none), expected);
        assert_eq!(likelihood(line(&[2i64, 0]), &none), expected);
        let ignored = [
            Attr::Str("reduction", "none"),
            Attr::Int("ignore_index", -7),
        ];
        assert_eq!(likelihood(line(&[-7i32, 0]), &ignored).1, [0.0, -4.0]);
        for op in LOSSES {
            wrong_for(
                "input 1 is of float",
                13,
                op,
                &[scores(), line(&[2.0f32, 0.0])],
                &[],
            );
            wrong_for(
                "input 1 is of bool",
                13,
                op,
                &[scores(), line(&[true, false])],
                &[],
            );
            wrong_for(
                "input 1 is of uint8",
                13,
                op,
                &[scores(), line(&[2u8, 0])],
                &[],
            );
            // One for each place, not for each number.
            wrong_for("labels of [1] for", 13, op, &[scores(), line(&[0i64])], &[]);
            wrong_for(
                "labels of [2, 1] for",
                13,
                op,
                &[scores(), value(&[2, 1], &[0i64, 0])],
                &[],
            );
            wrong_for(
                "scores of [2]",
                13,
                op,
                &[line(&[1.0f32, 2.0]), line(&[0i64, 0])],
                &[],
            );
        }
    }

    #[test]
    fn a_mean_is_of_what_is_not_ignored() {
        // Also a class that is there.
        for ignored in [-1, 0, 9] {
            let ignore = [Attr::Int("ignore_index", ignored)];
            let some = likelihood(line(&[2, ignored]), &ignore);
            assert_eq!(some, (vec![], vec![-3.0]));
            for op in LOSSES {
                let given = [scores(), line(&[ignored, ignored])];
                assert!(made::<f32>(13, op, &given, &ignore).1[0].is_nan(), "{op}");
                let sum = [
                    Attr::Int("ignore_index", ignored),
                    Attr::Str("reduction", "sum"),
                ];
                assert_eq!(made::<f32>(13, op, &given, &sum).1, [0.0]);
            }
        }
    }

    #[test]
    fn a_loss_of_no_places() {
        // Dimensions that do not multiply.
        let given = [
            empty(&[0, HUGE, HUGE, HUGE]),
            value::<i64>(&[0, HUGE, HUGE], &[]),
        ];
        for op in LOSSES {
            assert!(made::<f32>(13, op, &given, &[]).1[0].is_nan(), "{op}");
            let sum = made::<f32>(13, op, &given, &[Attr::Str("reduction", "sum")]).1;
            assert_eq!(sum[0].to_bits(), 0, "{op}");
        }
    }

    #[test]
    fn weights_are_one_for_each_class() {
        let labels = || line(&[2i64, 0]);
        let weighted = [scores(), labels(), line(&[0.5f32, 9.0, 1.5])];
        // (3 * 1.5 + 4 * 0.5) / (1.5 + 0.5)
        assert_eq!(made::<f32>(13, LOSSES[0], &weighted, &[]).1, [-3.25]);
        for op in LOSSES {
            for odd in [
                line(&[1.0f32; 2]),
                line(&[1.0f32; 4]),
                value(&[3, 1], &[1.0f32; 3]),
            ] {
                wrong_for(
                    &format!(
                        "weights of {:?} for 3 classes",
                        odd.array().unwrap().shape()
                    ),
                    13,
                    op,
                    &[scores(), labels(), odd],
                    &[],
                );
            }
            wrong_for(
                "inputs of float and double",
                13,
                op,
                &[scores(), labels(), line(&[1.0f64; 3])],
                &[],
            );
            wrong_for(
                "reduction \"most\"",
                13,
                op,
                &[scores(), labels()],
                &[Attr::Str("reduction", "most")],
            );
        }
    }

    #[test]
    fn a_softmax_loss_gives_the_logarithms_too() {
        // Two classes, one e times as likely as the other.
        let given = [
            value(&[1, 2, 2], &[0.0f32, 1.0, 1.0, 1.0]),
            value(&[1, 2], &[1i64, 0]),
        ];
        let near = |found: &Value, shape: &[usize], expected: &[f32]| {
            let found = found.array().unwrap();
            assert_eq!(found.shape(), shape);
            for (a, b) in found.to_vec::<f32>().unwrap().iter().zip(expected) {
                assert!((a - b).abs() < 1e-6, "{a} {b}");
            }
        };
        let (likely, not, even) = (-0.31326166, -1.3132616, -std::f32::consts::LN_2);
        for reduction in ["none", "sum", "mean"] {
            let attributes = [Attr::Str("reduction", reduction)];
            let made = run_in(1 << 20, 13, LOSSES[1], &given, &attributes, 2).unwrap();
            near(&made[1], &[1, 2, 2], &[not, even, likely, even]);
            match reduction {
                "none" => near(&made[0], &[1, 2], &[-likely, -even]),
                "sum" => near(&made[0], &[], &[-likely - even]),
                _ => near(&made[0], &[], &[(-likely - even) / 2.0]),
            }
        }
    }

    #[test]
    fn a_window_of_every_type() {
        let kinds = [
            ElementType::Float32,
            ElementType::Float64,
            ElementType::Float16,
            ElementType::BFloat16,
            ElementType::Int8,
            ElementType::Int16,
            ElementType::Int32,
            ElementType::Int64,
            ElementType::Uint8,
            ElementType::Uint16,
            ElementType::Uint32,
            ElementType::Uint64,
        ];
        for op in WINDOWS {
            for kind in kinds {
                let to = [Attr::Int("output_datatype", kind.to_onnx().into())];
                let made = run(17, op, &[value(&[], &[4i64])], &to).unwrap();
                assert_eq!((made.element_type(), made.shape()), (kind, &[4][..]));
                let side = match op {
                    "HannWindow" => 0.5,
                    "HammingWindow" => 25.0 / 46.0,
                    _ => 0.34,
                };
                match made.numbers().unwrap() {
                    Numbers::Floats(v) => {
                        assert!(
                            (v[1] - side).abs() < 2e-3 && (v[2] - 1.0).abs() < 1e-12,
                            "{op} {kind}: {v:?}"
                        );
                    }
                    // Cut, as a Cast does.
                    Numbers::Integers(v) => assert_eq!(v, [0, 0, 1, 0], "{op} {kind}"),
                }
            }
            // Strings, booleans, complex numbers, a float of 8 bits, and what is no type.
            for to in [8, 9, 14, 15, 17, 0, -1, 1000, (1 << 32) + 1, i64::MIN] {
                let reason = format!("output_datatype {to}");
                let to = [Attr::Int("output_datatype", to)];
                let error = wrong(17, op, &[value(&[], &[4i64])], &to);
                assert!(error.ends_with(&reason), "{error}");
            }
        }
    }

    #[test]
    fn the_size_of_a_window() {
        for op in WINDOWS {
            for size in [-1, i64::MIN] {
                let error = wrong(17, op, &[value(&[], &[size])], &[]);
                assert!(error.contains("a window of -"), "{error}");
            }
            for size in [1 << 62, i64::MAX, 1 << 40] {
                let error = refused(17, op, &[value(&[], &[size])], &[]);
                assert!(error.contains("this run may take"), "{error}");
            }
            for periodic in [0, 1] {
                let periodic = [Attr::Int("periodic", periodic)];
                let none = made::<f32>(17, op, &[value(&[], &[0i32])], &periodic);
                assert_eq!(none, (vec![0], vec![]));
            }
            wrong_for("a size of float", 17, op, &[value(&[], &[4.0f32])], &[]);
            wrong_for("a size of string", 17, op, &[strings(&["4"])], &[]);
            wrong_for(
                "input 0 is [2], needs one value",
                17,
                op,
                &[line(&[4i64, 4])],
                &[],
            );
            wrong_for(
                "periodic 2",
                17,
                op,
                &[value(&[], &[4i64])],
                &[Attr::Int("periodic", 2)],
            );
        }
    }

    #[test]
    fn a_window_of_one_element() {
        let one = || [value(&[], &[1i64])];
        for (op, start) in WINDOWS.into_iter().zip([0.0, 4.0 / 46.0, 0.0f32]) {
            let symmetric = [Attr::Int("periodic", 0)];
            assert!(
                made::<f32>(17, op, &one(), &symmetric).1[0].is_nan(),
                "{op}"
            );
            let periodic = made::<f32>(17, op, &one(), &[]).1;
            assert!((periodic[0] - start).abs() < 1e-7, "{op}: {periodic:?}");
        }
        let own = [Attr::Float("alpha", 0.75), Attr::Float("beta", 0.5)];
        assert_eq!(made::<f32>(29, "HammingWindow", &one(), &own).1, [0.25]);
    }

    #[test]
    fn the_numbers_of_a_hamming_window() {
        let size = [value(&[], &[4i64])];
        let side = |opset| made::<f32>(opset, "HammingWindow", &size, &[]).1[1];
        assert_eq!(side(28), 25.0 / 46.0);
        assert_eq!(side(29), 0.54);
        for name in ["alpha", "beta"] {
            let own = [Attr::Float(name, 0.5)];
            let error = wrong(28, "HammingWindow", &size, &own);
            assert!(
                error.contains(&format!("operator set 28 has no attribute {name}")),
                "{error}"
            );
            run(29, "HammingWindow", &size, &own).unwrap();
        }
    }

    #[test]
    fn grids_of_two_and_three_dimensions() {
        // x and y change places, and x is moved.
        let theta = value(&[1, 2, 3], &[0.0f32, 1.0, 10.0, 1.0, 0.0, 0.0]);
        let grid = made::<f32>(20, "AffineGrid", &[theta, line(&[1i64, 9, 2, 4])], &[]);
        assert_eq!(grid.0, [1, 2, 4, 2]);
        let x = [-0.75, -0.25, 0.25, 0.75];
        let expected = [-0.5, 0.5].map(|y| x.map(|x| [10.0 + y, x]));
        assert_eq!(grid.1, expected.as_flattened().as_flattened());
        let mut same = [0.0f32; 12];
        [0, 5, 10].iter().for_each(|i| same[*i] = 1.0);
        let given = [value(&[1, 3, 4], &same), line(&[1i64, 9, 2, 2, 2])];
        let corners = [Attr::Int("align_corners", 1)];
        for (attributes, end) in [(&[][..], 0.5), (&corners[..], 1.0)] {
            let grid = made::<f32>(20, "AffineGrid", &given, attributes);
            assert_eq!(grid.0, [1, 2, 2, 2, 3]);
            let side = |at: usize, bit: usize| if at & bit == 0 { -end } else { end };
            let expected: Vec<f32> = (0..8)
                .flat_map(|at| [side(at, 1), side(at, 2), side(at, 4)])
                .collect();
            assert_eq!(grid.1, expected);
        }
    }

    #[test]
    fn a_grid_of_one_place_with_corners() {
        // Its start, as ONNX's function has it for a depth of 1.
        let corners = [Attr::Int("align_corners", 1)];
        let mut same = [0.0f32; 12];
        [0, 5, 10].iter().for_each(|i| same[*i] = 1.0);
        let space = [value(&[1, 3, 4], &same), line(&[1i64, 1, 1, 1, 1])];
        assert_eq!(made::<f32>(20, "AffineGrid", &space, &corners).1, [-1.0; 3]);
        let same = value(&[1, 2, 3], &[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let plane = [same, line(&[1i64, 1, 1, 2])];
        let grid = made::<f32>(20, "AffineGrid", &plane, &corners);
        assert_eq!(grid.1, [-1.0, -1.0, 1.0, -1.0]);
    }

    #[test]
    fn a_size_that_does_not_fit_its_grid() {
        let grid = "AffineGrid";
        let plane = || value(&[1, 2, 3], &[1.0f32; 6]);
        let space = || value(&[1, 3, 4], &[1.0f32; 12]);
        for (size, reason) in [
            (&[1i64, 1, 2, 2, 2][..], "theta of [1, 2, 3] for"),
            (&[2, 1, 2, 2], "theta of [1, 2, 3] for"),
            (&[1, 1, 2], ": a size of"),
            (&[1; 6], ": a size of"),
            (&[], ": a size of"),
            (&[1, 1, -2, 2], ": a size of"),
        ] {
            wrong_for(reason, 20, grid, &[plane(), line(size)], &[]);
        }
        wrong_for(
            "theta of [1, 3, 4] for",
            20,
            grid,
            &[space(), line(&[1i64, 1, 2, 2])],
            &[],
        );
        wrong_for(
            "theta of [1, 6] for",
            20,
            grid,
            &[value(&[1, 6], &[1.0f32; 6]), line(&[1i64, 1, 2, 2])],
            &[],
        );
        wrong_for(
            "input 0 is of int64",
            20,
            grid,
            &[value(&[1, 2, 3], &[1i64; 6]), line(&[1i64, 1, 2, 2])],
            &[],
        );
        for large in [1i64 << 31, 1 << 62] {
            let error = refused(20, grid, &[plane(), line(&[1, 1, large, large])], &[]);
            assert!(error.contains("this run may take"), "{error}");
        }
        let none = [empty(&[0, 2, 3]), line(&[0, 1, HUGE as i64, HUGE as i64])];
        assert_eq!(
            run(20, grid, &none, &[]).unwrap().shape(),
            [0, HUGE, HUGE, 2]
        );
    }

    #[test]
    fn they_need_room() {
        let given = [value(&[100, 1], &[1.0f32; 100]), line(&[0i64; 100])];
        for op in LOSSES {
            needs_room(900, 13, op, &given, &[]);
        }
        for op in WINDOWS {
            needs_room(900, 17, op, &[value(&[], &[100i64])], &[]);
        }
        let theta = value(&[1, 2, 3], &[1.0f32; 6]);
        needs_room(
            900,
            20,
            "AffineGrid",
            &[theta, line(&[1i64, 1, 10, 5])],
            &[],
        );
    }
}
