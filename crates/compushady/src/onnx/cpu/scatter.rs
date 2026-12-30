//! Operators that write elements into a copy of a tensor, by index.

use super::index::{elements_at, slices_at};
use super::{Call, strides};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, count};

/// `data` with the updates in the places of `targets`, one for each. Of several for one place the
/// last stays; ONNX has none.
fn replaced(call: &Call, data: &Array, updates: &Array, targets: &[usize]) -> Result<Array> {
    call.elements(data.shape())?;
    let mut offsets: Vec<usize> = (0..data.len()).collect();
    for (i, target) in targets.iter().enumerate() {
        offsets[*target] = data.len() + i;
    }
    let both = [data, updates];
    let strings = both.iter().filter_map(|a| a.strings()).flatten();
    call.strings_fit(strings)?;
    let bytes = both
        .iter()
        .filter_map(|a| a.bytes())
        .map(|b| b.len() as u64);
    call.bytes_fit(bytes.sum(), data.shape())?;
    let joined = super::data::joined(&both);
    call.take(&joined, data.shape().to_vec(), &offsets, None)
}

/// The mean of a group of floats, given its sum and that of 2^-64 of each: ONNX wants the mean
/// also where the sum does not fit.
fn mean(sum: f64, small: f64, parts: f64) -> f64 {
    match sum.is_finite() {
        true => sum / parts,
        false => small / parts * 2f64.powi(64),
    }
}

/// `data` with each update joined to what is in its place, by `reduction`.
fn reduced(
    call: &Call,
    reduction: &str,
    data: &Array,
    updates: &Array,
    targets: &[usize],
) -> Result<Array> {
    let kind = data.element_type();
    if kind == ElementType::String || (kind == ElementType::Bool && reduction == "mean") {
        return Err(call.invalid(format!("reduction {reduction} of {kind}")));
    }
    let averages = reduction == "mean";
    let total = call.elements(data.shape())?;
    // How many are in each place: the data and its updates.
    let mut parts = vec![1u64; if averages { total } else { 0 }];
    if averages {
        targets.iter().for_each(|target| parts[*target] += 1);
    }
    let made = match (call.numbers(data)?, call.numbers(updates)?) {
        (Numbers::Floats(mut v), Numbers::Floats(updates)) => {
            let nan = |a: f64, b: f64, picked: f64| match a.is_nan() || b.is_nan() {
                true => f64::NAN,
                false => picked,
            };
            let scale = 2f64.powi(-64);
            // For the mean, the sums of 2^-64 of each.
            let mut small: Vec<f64> = match averages {
                true => v.iter().map(|v| v * scale).collect(),
                false => Vec::new(),
            };
            for (target, u) in targets.iter().zip(updates) {
                let a = &mut v[*target];
                *a = match reduction {
                    "add" | "mean" => *a + u,
                    "mul" => *a * u,
                    "max" => nan(*a, u, a.max(u)),
                    _ => nan(*a, u, a.min(u)),
                };
                if averages {
                    small[*target] += u * scale;
                }
            }
            for ((v, small), parts) in v.iter_mut().zip(small).zip(parts) {
                *v = mean(*v, small, parts as f64);
            }
            Numbers::Floats(v)
        }
        (Numbers::Integers(mut v), Numbers::Integers(updates)) => {
            for (target, u) in targets.iter().zip(updates) {
                let a = &mut v[*target];
                *a = match reduction {
                    "add" | "mean" => a.wrapping_add(u),
                    "mul" => a.wrapping_mul(u),
                    "max" => (*a).max(u),
                    _ => (*a).min(u),
                };
            }
            for (v, parts) in v.iter_mut().zip(parts) {
                // Rounded down, also below 0.
                *v = v.div_euclid(parts.into());
            }
            Numbers::Integers(v)
        }
        _ => unreachable!("they are of one type"),
    };
    let made = Array::of_numbers(kind, data.shape().to_vec(), &made)?;
    // Only what was updated: a computation does not keep every bit of a NaN.
    let updated = made.take(vec![targets.len()], targets, None);
    replaced(call, data, &updated, targets)
}

/// The reduction of this node. Operator set 18 added max and min, and 29 the mean.
fn reduction<'a>(call: &Call<'a>) -> Result<&'a str> {
    let reduction = call.text("reduction", "none")?;
    let since = match reduction {
        "none" | "add" | "mul" => 16,
        "max" | "min" => 18,
        "mean" => 29,
        other => return Err(call.invalid(format!("unknown reduction {other:?}"))),
    };
    if reduction != "none" && call.node.opset < since {
        return Err(call.invalid(format!("reduction {reduction} is of operator set {since}")));
    }
    Ok(reduction)
}

fn scattered(call: &Call, targets: &[usize]) -> Result<Vec<Value>> {
    let (data, updates) = (call.array(0)?, call.array(2)?);
    if data.element_type() != updates.element_type() {
        return Err(call.invalid(format!(
            "updates of {} for data of {}",
            updates.element_type(),
            data.element_type()
        )));
    }
    let made = match reduction(call)? {
        "none" => replaced(call, data, updates, targets)?,
        reduction => reduced(call, reduction, data, updates, targets)?,
    };
    Ok(vec![made.into()])
}

/// ScatterElements, and Scatter as it was called before operator set 11.
pub(super) fn scatter_elements(call: &Call) -> Result<Vec<Value>> {
    if call.node.op == "Scatter" && call.node.opset >= 11 {
        return Err(call.invalid("Scatter is ScatterElements from operator set 11 on"));
    }
    let (data, updates) = (call.array(0)?, call.array(2)?);
    let axis = call.axis(call.int("axis", 0)?, data.shape().len())?;
    if call.array(1)?.shape() != updates.shape() {
        return Err(call.invalid(format!(
            "indices of {:?} for updates of {:?}",
            call.array(1)?.shape(),
            updates.shape()
        )));
    }
    let targets = elements_at(call, data, axis)?;
    scattered(call, &targets)
}

pub(super) fn scatter_nd(call: &Call) -> Result<Vec<Value>> {
    let (data, indices, updates) = (call.array(0)?, call.array(1)?, call.array(2)?);
    let (shape, at) = (data.shape(), indices.shape());
    let wrong = || {
        call.invalid(format!(
            "indices of {at:?} and updates of {:?} for data of {shape:?}",
            updates.shape()
        ))
    };
    let k = *at.last().ok_or_else(wrong)?;
    if shape.is_empty() || k > shape.len() {
        return Err(wrong());
    }
    if updates.shape() != [&at[..at.len() - 1], &shape[k..]].concat() {
        return Err(wrong());
    }
    let mut starts = slices_at(call, shape, 0, k)?;
    let total = call.elements(updates.shape())?;
    let mut targets = Vec::with_capacity(total);
    if total > 0 {
        let after: usize = shape[k..].iter().product();
        if k == 0 {
            // Each tuple of nothing is the whole tensor.
            starts = vec![0; total / after];
        }
        for start in starts {
            targets.extend(start..start + after);
        }
    }
    scattered(call, &targets)
}

/// Writes a part of a cache, for each batch from its own place on.
pub(super) fn tensor_scatter(call: &Call) -> Result<Vec<Value>> {
    let (data, updates) = (call.array(0)?, call.array(1)?);
    let shape = data.shape();
    let axis = call.axis(call.int("axis", -2)?, shape.len())?;
    if axis == 0 {
        return Err(call.invalid("axis 0 is that of the batches"));
    }
    let circular = match call.text("mode", "linear")? {
        "linear" => false,
        "circular" => true,
        other => return Err(call.invalid(format!("unknown mode {other:?}"))),
    };
    let fits = updates.shape().len() == shape.len()
        && (0..shape.len()).all(|a| match a == axis {
            true => updates.shape()[a] <= shape[a],
            false => updates.shape()[a] == shape[a],
        });
    if !fits || updates.element_type() != data.element_type() {
        return Err(call.invalid(format!(
            "an update of {} {:?} for {} {shape:?}",
            updates.element_type(),
            updates.shape(),
            data.element_type()
        )));
    }
    let (size, part) = (shape[axis], updates.shape()[axis]);
    let starts = match call.optional(2)? {
        Some(starts) if starts.shape() != [shape[0]] => {
            return Err(call.invalid(format!("write_indices of {:?}", starts.shape())));
        }
        _ => call.ints(2)?,
    };
    if let Some(starts) = &starts
        && !circular
        && let Some(at) = starts
            .iter()
            .find(|at| !(0..=(size - part) as i64).contains(*at))
    {
        return Err(call.invalid(format!("{part} elements from {at} on, of {size}")));
    }
    let total = call.elements(updates.shape())?;
    let mut targets = Vec::with_capacity(total);
    if total > 0 {
        let after = strides(shape)[axis];
        let before = count(&shape[..axis]).expect("the data has elements");
        let each = before / shape[0];
        for row in 0..before {
            let start = starts.as_ref().map_or(0, |starts| starts[row / each]);
            // Once around for a start anywhere.
            let start = start.rem_euclid(size as i64) as usize;
            for i in 0..part {
                let at = (row * size + (start + i) % size) * after;
                targets.extend(at..at + after);
            }
        }
    }
    Ok(vec![replaced(call, data, updates, &targets)?.into()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::cpu::tests::{made, refused, run, run_in, wrong};
    use crate::onnx::testing::Attr;
    use crate::onnx::value::Scalar;

    /// Too large to multiply by another such size: 2^40 where a size has 64 bits.
    const HUGE: usize = 1 << (usize::BITS * 5 / 8);

    const REDUCTIONS: [&str; 6] = ["none", "add", "mul", "max", "min", "mean"];

    fn value<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
        Array::new(shape, elements).unwrap().into()
    }

    fn line<T: Scalar>(elements: &[T]) -> Value {
        value(&[elements.len()], elements)
    }

    fn strings(values: &[&str]) -> Value {
        let values: Vec<String> = values.iter().map(|s| s.to_string()).collect();
        Array::from_strings(&[values.len()], values).unwrap().into()
    }

    /// Elements of a type that Rust does not have, from their bits.
    fn bits(kind: ElementType, bytes: &[u8]) -> Value {
        let size = crate::onnx::value::element_size(kind).unwrap();
        let made = Array::from_bytes(kind, &[bytes.len() / size], bytes.to_vec());
        made.unwrap().into()
    }

    fn halves(values: &[u16]) -> Value {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        bits(ElementType::Float16, &bytes)
    }

    fn by(reduction: &str) -> [Attr<'_>; 1] {
        [Attr::Str("reduction", reduction)]
    }

    /// A line of data with updates at these places, which ScatterElements and ScatterND agree on.
    fn scatter(reduction: &str, data: &Value, at: &[i64], updates: &Value) -> Value {
        let given = |shape: &[usize]| [data.clone(), value(shape, at), updates.clone()];
        let elements = run(29, "ScatterElements", &given(&[at.len()]), &by(reduction));
        let slices = run(29, "ScatterND", &given(&[at.len(), 1]), &by(reduction));
        let elements = elements.unwrap();
        assert_eq!(elements, slices.unwrap(), "{reduction}");
        elements.into()
    }

    /// The node does not find room in this much memory, and does in 1 MB.
    fn needs_room(memory: u64, op: &str, inputs: &[Value], attributes: &[Attr]) {
        let error = run_in(memory, 29, op, inputs, attributes, 1).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("memory this run may take"),
            "{op}: {message}"
        );
        run_in(1 << 20, 29, op, inputs, attributes, 1).unwrap();
    }

    #[test]
    fn scatter_elements_along_an_axis() {
        let data = || value(&[2, 3], &[0i32; 6]);
        let at = value(&[1, 2], &[1i64, -2]);
        let updates = value(&[1, 2], &[1i32, 2]);
        let given = [data(), at, updates];
        let found = made::<i32>(18, "ScatterElements", &given, &[]);
        assert_eq!(found, (vec![2, 3], vec![0, 2, 0, 1, 0, 0]));
        let last = [Attr::Int("axis", -1)];
        let found = made::<i32>(18, "ScatterElements", &given, &last);
        // Both are the element in the middle, and the last one stays.
        assert_eq!(found, (vec![2, 3], vec![0, 2, 0, 0, 0, 0]));
        for axis in [2, -3, i64::MIN, i64::MAX] {
            wrong(18, "ScatterElements", &given, &[Attr::Int("axis", axis)]);
        }
        let one = value(&[], &[1f32]);
        wrong(
            18,
            "ScatterElements",
            &[one, line(&[0i64]), line(&[1f32])],
            &[],
        );
    }

    #[test]
    fn scatter_was_the_name_before_operator_set_11() {
        let given = [line(&[1f32, 2.0]), line(&[1i64]), line(&[5f32])];
        assert_eq!(made(9, "Scatter", &given, &[]), (vec![2], vec![1f32, 5.0]));
        wrong(11, "Scatter", &given, &[]);
        let message = wrong(9, "Scatter", &given, &by("add"));
        assert!(message.contains("no attribute reduction"), "{message}");
    }

    #[test]
    fn indices_are_checked() {
        let data = line(&[1f32, 2.0]);
        assert_eq!(
            scatter("none", &data, &[-2], &line(&[5f32])),
            line(&[5f32, 2.0])
        );
        for at in [2, -3, i64::MIN, i64::MAX] {
            let wanted = format!("index {at} of 2");
            for (op, shape) in [("ScatterElements", &[1][..]), ("ScatterND", &[1, 1])] {
                let given = [data.clone(), value(shape, &[at]), line(&[5f32])];
                let message = wrong(18, op, &given, &[]);
                assert!(message.contains(&wanted), "{message}");
            }
            // Also where there is nothing to write.
            let none = value::<f32>(&[2, 0], &[]);
            let updates = value::<f32>(&[1, 0], &[]);
            let given = [none, value(&[1, 1], &[at]), updates];
            let message = wrong(18, "ScatterND", &given, &[]);
            assert!(message.contains(&wanted), "{message}");
        }
    }

    #[test]
    fn updates_must_fit() {
        let data = || value(&[2, 3], &[0f32; 6]);
        let zeros = |shape: &[usize]| value(shape, &vec![0i64; shape.iter().product()]);
        let floats = |shape: &[usize]| value(shape, &vec![1f32; shape.iter().product()]);
        for (op, at) in [
            ("ScatterElements", zeros(&[1, 3])),
            ("ScatterND", zeros(&[1, 1])),
            ("TensorScatter", zeros(&[2])),
        ] {
            let given = |updates| match op {
                "TensorScatter" => [data(), updates, at.clone()],
                _ => [data(), at.clone(), updates],
            };
            let last = [Attr::Int("axis", 1)];
            let attributes = match op {
                "TensorScatter" => &last[..],
                _ => &[],
            };
            let fits: &[usize] = match op {
                "TensorScatter" => &[2, 1],
                _ => &[1, 3],
            };
            run(29, op, &given(floats(fits)), attributes).unwrap();
            let n = fits.iter().product();
            wrong(29, op, &given(value(fits, &vec![1f64; n])), attributes);
            wrong(29, op, &given(value(fits, &vec![1i32; n])), attributes);
            for shape in [&[][..], &[3], &[1, 1], &[1, 4], &[2, 4], &[1, 1, 3]] {
                wrong(29, op, &given(floats(shape)), attributes);
            }
            wrong(29, op, &given(floats(fits))[..2], &[Attr::Int("axis", 0)]);
        }
        // Indices beyond the data next to the axis, and tuples longer than its rank.
        let given = [data(), zeros(&[1, 4]), floats(&[1, 4])];
        wrong(29, "ScatterElements", &given, &[]);
        wrong(
            29,
            "ScatterND",
            &[data(), zeros(&[1, 3]), floats(&[1])],
            &[],
        );
        wrong(29, "ScatterND", &[data(), zeros(&[]), floats(&[])], &[]);
        let one = [floats(&[]), zeros(&[1, 0]), floats(&[1])];
        wrong(29, "ScatterND", &one, &[]);
        // The types differ also where there are no updates.
        let given = [line(&[1f32]), zeros(&[0]), line::<f64>(&[])];
        wrong(29, "ScatterElements", &given, &[]);
    }

    /// Bits that do not come back from a computation: NaNs with a sign, a message, or signalling.
    fn odd_values() -> [Value; 3] {
        let floats = [0x7f800001u32, 0xffc12345, 0x80000000, 1].map(u32::to_le_bytes);
        [
            bits(ElementType::Float32, &floats.concat()),
            halves(&[0x7c01, 0xfe07, 0x8000, 1]),
            line(&[i64::MIN, i64::MAX, (1 << 53) + 1, -1]),
        ]
    }

    #[test]
    fn without_updates_the_data_comes_back() {
        for data in odd_values() {
            let kind = data.array().unwrap().element_type();
            let none = bits(kind, &[]);
            for reduction in REDUCTIONS {
                assert_eq!(scatter(reduction, &data, &[], &none), data, "{reduction}");
            }
            let none = Array::from_bytes(kind, &[2, 0], Vec::new()).unwrap().into();
            let data = data.array().unwrap().reshaped(vec![2, 2]);
            let given = [data.clone().into(), none];
            let last = [Attr::Int("axis", 1)];
            assert_eq!(run(24, "TensorScatter", &given, &last).unwrap(), data);
        }
        let data = strings(&["a", "b"]);
        assert_eq!(scatter("none", &data, &[], &strings(&[])), data);
    }

    #[test]
    fn elements_without_an_update_keep_their_bits() {
        for data in odd_values() {
            // The last one is written to itself.
            let last = data.array().unwrap().take(vec![1], &[3], None).into();
            for reduction in ["none", "max", "min", "mean"] {
                assert_eq!(scatter(reduction, &data, &[3], &last), data, "{reduction}");
            }
        }
    }

    #[test]
    fn a_reduction_is_of_its_operator_set() {
        for (op, shape) in [("ScatterElements", &[1][..]), ("ScatterND", &[1, 1])] {
            let given = [line(&[6i32]), value(shape, &[0i64]), line(&[2i32])];
            for (reduction, since, wanted) in [
                ("add", 16, 8),
                ("mul", 16, 12),
                ("max", 18, 6),
                ("min", 18, 2),
                ("mean", 29, 4),
            ] {
                let found = made(since, op, &given, &by(reduction));
                assert_eq!(found, (vec![1], vec![wanted]), "{reduction}");
                wrong(since - 1, op, &given, &by(reduction));
            }
            for unknown in ["sum", "Add", ""] {
                let message = wrong(29, op, &given, &by(unknown));
                assert!(message.contains("unknown reduction"), "{message}");
            }
            assert_eq!(made(11, op, &given, &[]), (vec![1], vec![2i32]));
        }
    }

    #[test]
    fn elements_of_any_type_move() {
        let complex = |kind, size: u8| {
            let data: Vec<u8> = (0..3 * size).collect();
            let updates: Vec<u8> = (100..100 + size).collect();
            let wanted = [&data[..size as usize], &updates, &data[2 * size as usize..]].concat();
            (bits(kind, &data), bits(kind, &updates), bits(kind, &wanted))
        };
        for (data, updates, wanted) in [
            (
                strings(&["a", "", "c"]),
                strings(&["new"]),
                strings(&["a", "new", "c"]),
            ),
            (
                line(&[true, true, false]),
                line(&[false]),
                line(&[true, false, false]),
            ),
            // float8, complex64 and complex128.
            complex(ElementType::Other(17), 1),
            complex(ElementType::Other(14), 8),
            complex(ElementType::Other(15), 16),
        ] {
            assert_eq!(scatter("none", &data, &[1], &updates), wanted);
            // The same as a cache of one batch.
            let cache = |v: &Value| {
                let array = v.array().unwrap();
                Value::from(array.reshaped(vec![1, array.len()]))
            };
            let given = [cache(&data), cache(&updates), line(&[1i64])];
            let found = run(24, "TensorScatter", &given, &[Attr::Int("axis", 1)]);
            assert_eq!(Value::from(found.unwrap()), cache(&wanted));
        }
    }

    #[test]
    fn reductions_of_what_is_no_number() {
        for (reduction, wanted) in [
            // As numpy has them.
            ("add", [false, true, true, true]),
            ("mul", [false, false, false, true]),
            ("max", [false, true, true, true]),
            ("min", [false, false, false, true]),
        ] {
            let data = line(&[false, false, true, true]);
            let updates = line(&[false, true, false, true]);
            let found = scatter(reduction, &data, &[0, 1, 2, 3], &updates);
            assert_eq!(found, line(&wanted), "{reduction}");
        }
        let given = [line(&[true]), line(&[0i64]), line(&[true])];
        wrong(29, "ScatterElements", &given, &by("mean"));
        let texts = [strings(&["a"]), line(&[0i64]), strings(&["b"])];
        let small = || bits(ElementType::Other(17), &[1]);
        let small = [small(), line(&[0i64]), small()];
        for reduction in &REDUCTIONS[1..] {
            wrong(29, "ScatterElements", &texts, &by(reduction));
            refused(29, "ScatterElements", &small, &by(reduction));
        }
    }

    #[test]
    fn integers_wrap_at_the_size_of_their_type() {
        let data = line(&[200u8, 200]);
        let updates = line(&[100u8, 2]);
        assert_eq!(scatter("add", &data, &[0, 1], &updates), line(&[44u8, 202]));
        assert_eq!(scatter("mul", &data, &[0, 1], &updates), line(&[32u8, 144]));
        let found = scatter("add", &line(&[i64::MAX]), &[0], &line(&[1i64]));
        assert_eq!(found, line(&[i64::MIN]));
        let found = scatter("mul", &line(&[i32::MIN]), &[0], &line(&[-1i32]));
        assert_eq!(found, line(&[i32::MIN]));
        // Far beyond an i128: -1 to the 10th, and 3 to the 201st.
        let found = scatter("mul", &line(&[1u64]), &[0; 10], &line(&[u64::MAX; 10]));
        assert_eq!(found, line(&[1u64]));
        let found = scatter("mul", &line(&[3u64]), &[0; 200], &line(&[3u64; 200]));
        assert_eq!(found, line(&[3u64.wrapping_pow(201)]));
    }

    #[test]
    fn an_int64_beyond_2_53_is_exact() {
        let odd = (1i64 << 53) + 1;
        for (reduction, update, wanted) in [
            ("none", odd, odd),
            ("add", 2, odd + 2),
            ("mul", 3, odd * 3),
            ("max", odd - 1, odd),
            ("min", odd + 1, odd),
            ("mean", odd + 2, odd + 1),
        ] {
            let found = scatter(reduction, &line(&[odd]), &[0], &line(&[update]));
            assert_eq!(found, line(&[wanted]), "{reduction}");
        }
        // The sum is beyond the type, the mean is not.
        for end in [i64::MIN, i64::MAX] {
            let found = scatter("mean", &line(&[end]), &[0, 0], &line(&[end; 2]));
            assert_eq!(found, line(&[end]));
        }
        let found = scatter("mean", &line(&[u64::MAX]), &[0, 0], &line(&[u64::MAX; 2]));
        assert_eq!(found, line(&[u64::MAX]));
    }

    #[test]
    fn max_and_min_keep_a_nan() {
        for reduction in ["max", "min"] {
            let data = line(&[f32::NAN, 1.0, 1.0]);
            // The NaN is in the data, comes last, or is followed by a number.
            let updates = line(&[2f32, f32::NAN, f32::NAN, 2.0]);
            let found = scatter(reduction, &data, &[0, 1, 2, 2], &updates);
            let found = found.array().unwrap().to_vec::<f32>().unwrap();
            assert!(found.iter().all(|v| v.is_nan()), "{reduction}: {found:?}");
        }
        let updates = line(&[f32::INFINITY, f32::NEG_INFINITY]);
        let found = scatter("max", &line(&[1f32]), &[0, 0], &updates);
        assert_eq!(found, line(&[f32::INFINITY]));
        let found = scatter("min", &line(&[1f32]), &[0, 0], &updates);
        assert_eq!(found, line(&[f32::NEG_INFINITY]));
    }

    #[test]
    fn a_mean_counts_the_data_once() {
        let found = scatter("mean", &line(&[1f32, 7.0]), &[0, 0], &line(&[2f32, 6.0]));
        assert_eq!(found, line(&[3f32, 7.0]));
        let found = scatter("mean", &line(&[1i32, 7]), &[0, 0], &line(&[2i32, 6]));
        assert_eq!(found, line(&[3i32, 7]));
    }

    #[test]
    fn a_mean_of_integers_is_rounded_down() {
        let found = scatter("mean", &line(&[-1i32, 1]), &[0, 1], &line(&[-2i32, 2]));
        assert_eq!(found, line(&[-2i32, 1]));
    }

    #[test]
    fn a_mean_of_floats_whose_sum_does_not_fit() {
        const MAX: f64 = f64::MAX;
        const INF: f64 = f64::INFINITY;
        let mean = |data: f64, updates: &[f64]| {
            let at = vec![0; updates.len()];
            let found = scatter("mean", &line(&[data]), &at, &line(updates));
            found.array().unwrap().to_vec::<f64>().unwrap()[0]
        };
        assert_eq!(mean(MAX, &[MAX]), MAX);
        assert_eq!(mean(-MAX, &[-MAX]), -MAX);
        // Only on the way.
        assert_eq!(mean(MAX, &[MAX, -MAX, -MAX]), 0.0);
        assert_eq!(mean(MAX, &[MAX, -INF]), -INF);
        assert_eq!(mean(1.0, &[INF]), INF);
        assert!(mean(INF, &[-INF]).is_nan());
        assert!(mean(1.0, &[f64::NAN]).is_nan());
        let found = scatter("mean", &line(&[f32::MAX]), &[0], &line(&[f32::MAX]));
        assert_eq!(found, line(&[f32::MAX]));
    }

    #[test]
    fn scatter_nd_writes_elements_or_slices() {
        let data = || value(&[2, 2, 2], &[0i32; 8]);
        let nd =
            |at: Value, updates: Value| made::<i32>(18, "ScatterND", &[data(), at, updates], &[]).1;
        let at = value(&[2, 3], &[0i64, 0, 1, -1, -2, -1]);
        assert_eq!(nd(at, line(&[1, 2])), [0, 1, 0, 0, 0, 2, 0, 0]);
        let at = value(&[2, 2], &[0i64, 1, 1, 0]);
        let updates = value(&[2, 2], &[1, 2, 3, 4]);
        assert_eq!(nd(at, updates), [0, 0, 1, 2, 3, 4, 0, 0]);
        // One tuple, without a dimension that counts them.
        let updates = value(&[2, 2], &[1, 2, 3, 4]);
        assert_eq!(nd(line(&[-1i64]), updates), [0, 0, 0, 0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_tuple_of_nothing_is_the_whole_tensor() {
        let none = |shape: &[usize]| value::<i64>(shape, &[]);
        let data = line(&[1i32, 2]);
        let two = value(&[2, 2], &[10, 20, 30, 40]);
        let given = [data.clone(), none(&[2, 0]), two];
        for (reduction, wanted) in [("none", [30, 40]), ("add", [41, 62]), ("mean", [13, 20])] {
            let found = made(29, "ScatterND", &given, &by(reduction));
            assert_eq!(found, (vec![2], wanted.to_vec()), "{reduction}");
        }
        let given = [data.clone(), none(&[0]), line(&[3i32, 4])];
        assert_eq!(made(29, "ScatterND", &given, &[]), (vec![2], vec![3i32, 4]));
        let given = [data, none(&[0, 0]), value::<i32>(&[0, 2], &[])];
        assert_eq!(made(29, "ScatterND", &given, &[]), (vec![2], vec![1i32, 2]));
    }

    #[test]
    fn huge_empty_tensors() {
        let floats = |shape: &[usize]| value::<f32>(shape, &[]);
        let none = |shape: &[usize]| value::<i64>(shape, &[]);
        let shape = [2, 0, HUGE, HUGE];
        for reduction in REDUCTIONS {
            let given = [floats(&shape), none(&shape), floats(&shape)];
            let found = run(29, "ScatterElements", &given, &by(reduction)).unwrap();
            assert_eq!(found.shape(), shape);
            for (at, updates) in [
                (value(&[1, 1], &[1i64]), &[1, 0, HUGE, HUGE][..]),
                (none(&[HUGE, 0]), &[HUGE, 2, 0, HUGE, HUGE]),
            ] {
                let given = [floats(&shape), at, floats(updates)];
                let found = run(29, "ScatterND", &given, &by(reduction)).unwrap();
                assert_eq!(found.shape(), shape);
            }
        }
        for mode in ["linear", "circular"] {
            let given = [floats(&shape), floats(&shape), line(&[0i64, 0])];
            for axis in 1..4 {
                let attributes = [Attr::Int("axis", axis), Attr::Str("mode", mode)];
                let found = run(24, "TensorScatter", &given, &attributes).unwrap();
                assert_eq!(found.shape(), shape);
            }
        }
    }

    /// Two batches of 4 elements, with 2 written from `starts` on.
    fn cache(starts: Option<[i64; 2]>, mode: &str) -> Result<Array> {
        let data = value(&[2, 4], &[0i32; 8]);
        let mut given = vec![data, value(&[2, 2], &[1i32, 2, 3, 4])];
        given.extend(starts.map(|starts| line(&starts)));
        let attributes = [Attr::Int("axis", -1), Attr::Str("mode", mode)];
        run(24, "TensorScatter", &given, &attributes)
    }

    #[test]
    fn tensor_scatter_writes_each_batch_from_its_place() {
        let cache = |starts, mode| cache(starts, mode).unwrap().to_vec::<i32>().unwrap();
        for mode in ["linear", "circular"] {
            assert_eq!(cache(None, mode), [1, 2, 0, 0, 3, 4, 0, 0]);
            assert_eq!(cache(Some([2, 1]), mode), [0, 0, 1, 2, 0, 3, 4, 0]);
        }
        assert_eq!(cache(Some([3, 6]), "circular"), [2, 0, 0, 1, 0, 0, 3, 4]);
        // -1 is the last place, and 2^63 - 1 is 3 more than a multiple of 4.
        let far = Some([-1, i64::MAX]);
        assert_eq!(cache(far, "circular"), [2, 0, 0, 1, 4, 0, 0, 3]);
        let far = Some([i64::MIN, i64::MIN + 1]);
        assert_eq!(cache(far, "circular"), [1, 2, 0, 0, 0, 3, 4, 0]);
    }

    #[test]
    fn a_linear_write_stays_inside() {
        for at in [3, 4, -1, i64::MIN, i64::MAX] {
            for starts in [[at, 0], [0, at]] {
                let message = cache(Some(starts), "linear").unwrap_err().to_string();
                assert!(
                    message.contains(&format!("from {at} on, of 4")),
                    "{message}"
                );
            }
        }
        // Also of nothing.
        let given = |at| {
            let none = value::<f32>(&[1, 0], &[]);
            [value(&[1, 2], &[1f32, 2.0]), none, line(&[at])]
        };
        let last = [Attr::Int("axis", 1)];
        run(24, "TensorScatter", &given(2), &last).unwrap();
        wrong(24, "TensorScatter", &given(3), &last);
        assert!(matches!(cache(None, "round"), Err(crate::Error::Value(_))));
    }

    #[test]
    fn tensor_scatter_along_an_axis() {
        // Batch, 2 heads, 3 places, 2 numbers.
        let data = || value(&[1, 2, 3, 2], &[0i32; 12]);
        let given = || {
            let updates = value(&[1, 2, 1, 2], &[1i32, 2, 3, 4]);
            [data(), updates, line(&[1i64])]
        };
        let wanted = vec![0, 0, 1, 2, 0, 0, 0, 0, 3, 4, 0, 0];
        for attributes in [&[][..], &[Attr::Int("axis", 2)], &[Attr::Int("axis", -2)]] {
            let found = made::<i32>(24, "TensorScatter", &given(), attributes);
            assert_eq!(found, (vec![1, 2, 3, 2], wanted.clone()));
        }
        for axis in [0, -4] {
            let same = [data(), data()];
            let message = wrong(24, "TensorScatter", &same, &[Attr::Int("axis", axis)]);
            assert!(message.contains("that of the batches"), "{message}");
        }
        for axis in [4, -5, i64::MIN, i64::MAX] {
            wrong(24, "TensorScatter", &given(), &[Attr::Int("axis", axis)]);
        }
        // The default is the batches of a matrix, and nothing in a line.
        wrong(
            24,
            "TensorScatter",
            &[value(&[1, 1], &[1f32]), value(&[1, 1], &[1f32])],
            &[],
        );
        wrong(24, "TensorScatter", &[line(&[1f32]), line(&[1f32])], &[]);
        for starts in [
            line(&[0i64, 0]),
            value(&[], &[0i64]),
            value(&[1, 1], &[0i64]),
        ] {
            let [data, updates, _] = given();
            wrong(24, "TensorScatter", &[data, updates, starts], &[]);
        }
    }

    #[test]
    fn data_and_updates_need_room() {
        let line_of = |n: usize| value(&[1, n], &vec![1f32; n]);
        let zeros = |shape: &[usize]| value(shape, &vec![0i64; shape.iter().product()]);
        let last = [Attr::Int("axis", 1)];
        for reduction in REDUCTIONS {
            // Room for the numbers of the data, not for those of the result too.
            let given = [line_of(1000), zeros(&[1, 1]), line_of(1)];
            needs_room(10_000, "ScatterElements", &given, &by(reduction));
            let given = [line_of(1000), zeros(&[1, 2]), line(&[1f32])];
            needs_room(10_000, "ScatterND", &given, &by(reduction));
            // Many updates for one element.
            let attributes = [Attr::Int("axis", 1), Attr::Str("reduction", reduction)];
            let given = [line_of(1), zeros(&[1, 1000]), line_of(1000)];
            needs_room(10_000, "ScatterElements", &given, &attributes);
            let given = [
                line_of(1),
                value::<i64>(&[1000, 0], &[]),
                value(&[1000, 1, 1], &[1f32; 1000]),
            ];
            needs_room(10_000, "ScatterND", &given, &by(reduction));
        }
        needs_room(10_000, "TensorScatter", &[line_of(1000), line_of(1)], &last);
        let whole = [line_of(1000), line_of(1000)];
        needs_room(10_000, "TensorScatter", &whole, &last);
        // The elements of each fit, but not those of both joined: complex128, 16 bytes each.
        let wide = bits(ElementType::Other(15), &[0; 1600]);
        let given = [wide.clone(), zeros(&[100]), wide];
        needs_room(2_000, "ScatterElements", &given, &[]);
    }

    #[test]
    fn copies_of_a_string_need_room() {
        let text = |n: usize| {
            let strings = vec!["x".repeat(1000); n];
            Value::from(Array::from_strings(&[1, n], strings).unwrap())
        };
        let zeros = |shape: &[usize]| value(shape, &vec![0i64; shape.iter().product()]);
        let last = [Attr::Int("axis", 1)];
        // Room for the text of the result, not for the data and the updates joined.
        for (data, updates) in [(5, 1), (1, 5)] {
            let given = [text(data), zeros(&[1, updates]), text(updates)];
            needs_room(5_500, "ScatterElements", &given, &last);
            if updates == 1 {
                let given = [text(data), text(updates)];
                needs_room(5_500, "TensorScatter", &given, &last);
            }
        }
        let updates = text(1).array().unwrap().reshaped(vec![1]).into();
        needs_room(5_500, "ScatterND", &[text(5), zeros(&[1, 2]), updates], &[]);
    }
}
