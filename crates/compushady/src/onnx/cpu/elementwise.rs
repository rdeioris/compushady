//! Operators that compute each element from those at the same place.

use super::{Call, spread};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value};

/// The numbers of a tensor of shape `from`, broadcast to `to`.
fn spread_numbers(numbers: Numbers, from: &[usize], to: &[usize]) -> Numbers {
    if from == to {
        return numbers;
    }
    let at = spread(from, to);
    match numbers {
        Numbers::Floats(v) => Numbers::Floats(at.into_iter().map(|i| v[i]).collect()),
        Numbers::Integers(v) => Numbers::Integers(at.into_iter().map(|i| v[i]).collect()),
    }
}

/// `a` to the power `b`, wrapped to 64 bits: enough for every type we store it in.
fn power(a: i128, b: i128) -> i128 {
    match b {
        0 => 1,
        ..0 => match a {
            1 => 1,
            -1 => {
                if b % 2 == 0 {
                    1
                } else {
                    -1
                }
            }
            _ => 0,
        },
        _ => {
            let (mut base, mut left, mut result) = (a as i64, b, 1i64);
            while left > 0 {
                if left & 1 == 1 {
                    result = result.wrapping_mul(base);
                }
                base = base.wrapping_mul(base);
                left >>= 1;
            }
            i128::from(result)
        }
    }
}

/// The result of an operator of `arithmetic` on two floats. `fmod` is Mod's attribute.
fn float_result(op: &str, fmod: bool, a: f64, b: f64) -> f64 {
    match op {
        "Add" | "Sum" | "Mean" => a + b,
        "Sub" => a - b,
        "Mul" => a * b,
        "Div" => a / b,
        "Pow" => a.powf(b),
        "Mod" if fmod => a % b,
        // The sign of the divisor, as Python's.
        "Mod" => {
            let rest = a % b;
            if rest == 0.0 {
                0f64.copysign(b)
            } else if (rest < 0.0) != (b < 0.0) {
                rest + b
            } else {
                rest
            }
        }
        // A NaN stays one.
        _ if a.is_nan() || b.is_nan() => f64::NAN,
        "Max" => a.max(b),
        _ => a.min(b),
    }
}

/// [`float_result`] on two integers, none of them a divisor of 0.
fn integer_result(op: &str, fmod: bool, a: i128, b: i128) -> i128 {
    match op {
        "Add" => a + b,
        "Sub" => a - b,
        // Two uint64 do not fit; the low bits are right.
        "Mul" => a.wrapping_mul(b),
        "Div" => a / b,
        "Pow" => power(a, b),
        "Mod" if fmod => a % b,
        "Mod" => {
            let rest = a % b;
            if rest != 0 && (rest < 0) != (b < 0) {
                rest + b
            } else {
                rest
            }
        }
        "Max" => a.max(b),
        _ => a.min(b),
    }
}

/// Element by element, two tensors of one shape.
fn combine(call: &Call, fmod: bool, a: Numbers, b: Numbers) -> Result<Numbers> {
    let op = call.node.op.as_str();
    let by_zero = || call.invalid("an integer divided by 0");
    Ok(match (a, b) {
        (Numbers::Floats(a), b) => {
            let b = match b {
                Numbers::Floats(b) => b,
                Numbers::Integers(b) => b.into_iter().map(|b| b as f64).collect(),
            };
            let pairs = a.into_iter().zip(b);
            Numbers::Floats(pairs.map(|(a, b)| float_result(op, fmod, a, b)).collect())
        }
        // Of an integer to a power that is a float.
        (Numbers::Integers(a), Numbers::Floats(b)) => {
            // A negative power of 0 is a division by it.
            if a.iter().zip(&b).any(|(a, b)| *a == 0 && *b < 0.0) {
                return Err(by_zero());
            }
            let pairs = a.into_iter().zip(b);
            Numbers::Floats(pairs.map(|(a, b)| (a as f64).powf(b)).collect())
        }
        (Numbers::Integers(a), Numbers::Integers(b)) => {
            let zero = match op {
                "Div" | "Mod" => b.contains(&0),
                "Pow" => a.iter().zip(&b).any(|(a, b)| *a == 0 && *b < 0),
                _ => false,
            };
            if zero {
                return Err(by_zero());
            }
            let pairs = a.into_iter().zip(b);
            Numbers::Integers(pairs.map(|(a, b)| integer_result(op, fmod, a, b)).collect())
        }
    })
}

pub(super) fn arithmetic(call: &Call) -> Result<Vec<Value>> {
    let arrays = call.arrays()?;
    let op = call.node.op.as_str();
    if !matches!(op, "Max" | "Min" | "Sum" | "Mean") && arrays.len() != 2 {
        return Err(call.invalid(format!("{} inputs, takes 2", arrays.len())));
    }
    call.numeric(&arrays)?;
    let element_type = arrays[0].element_type();
    // Only a Pow may have an exponent of another type.
    if op != "Pow" && arrays.iter().any(|a| a.element_type() != element_type) {
        let types: Vec<_> = arrays
            .iter()
            .map(|a| a.element_type().to_string())
            .collect();
        return Err(call.invalid(format!("inputs of {types:?}")));
    }
    if matches!(op, "Sum" | "Mean") && !element_type.is_float() {
        return Err(call.invalid(format!("inputs of {element_type}, needs floats")));
    }
    let fmod = op == "Mod" && call.flag("fmod", false)?;
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let shape = call.broadcast(&shapes)?;
    call.elements(&shape)?;
    let spread_to = |array: &Array| -> Result<Numbers> {
        let numbers = call.numbers(array)?;
        Ok(spread_numbers(numbers, array.shape(), &shape))
    };
    let mut total = spread_to(arrays[0])?;
    for array in &arrays[1..] {
        total = combine(call, fmod, total, spread_to(array)?)?;
    }
    if let ("Mean", Numbers::Floats(v)) = (op, &mut total) {
        v.iter_mut().for_each(|v| *v /= arrays.len() as f64);
    }
    Ok(vec![Array::of_numbers(element_type, shape, &total)?.into()])
}

pub(super) fn choose(call: &Call) -> Result<Vec<Value>> {
    let (condition, a, b) = (call.array(0)?, call.array(1)?, call.array(2)?);
    if a.element_type() != b.element_type() {
        return Err(call.invalid(format!(
            "inputs of {} and {}",
            a.element_type(),
            b.element_type()
        )));
    }
    let shape = call.broadcast(&[condition.shape(), a.shape(), b.shape()])?;
    let total = call.elements(&shape)?;
    let condition_at = spread(condition.shape(), &shape);
    call.copies_fit(condition, 1)?;
    let condition = condition.to_vec::<bool>()?;
    // Both in one tensor: the second comes after the first. That copies them once.
    let text = [a, b].into_iter().filter_map(Array::strings).flatten();
    call.strings_fit(text)?;
    let bytes = [a, b].into_iter().filter_map(Array::bytes);
    let bytes = bytes.map(|b| b.len() as u64).sum();
    call.bytes_fit(bytes, [a.shape(), b.shape()])?;
    let both = super::data::joined(&[a, b]);
    let (at_a, at_b) = (spread(a.shape(), &shape), spread(b.shape(), &shape));
    let offsets: Vec<usize> = (0..total)
        .map(|i| {
            if condition[condition_at[i]] {
                at_a[i]
            } else {
                a.len() + at_b[i]
            }
        })
        .collect();
    Ok(vec![call.take(&both, shape, &offsets, None)?.into()])
}

pub(super) fn clip(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.numeric(&[array])?;
    call.elements(array.shape())?;
    let numbers = call.numbers(array)?;
    // Integers came with operator set 12: before 11, the bounds of attributes would pass them by.
    if call.node.opset < 11 && matches!(numbers, Numbers::Integers(_)) {
        return Err(call.invalid(format!("an input of {}", array.element_type())));
    }
    let bound = |index: usize| -> Result<Option<Numbers>> {
        let Some(bound) = call.optional(index)? else {
            return Ok(None);
        };
        if bound.len() != 1 || bound.element_type() != array.element_type() {
            return Err(call.invalid(format!(
                "a bound of {} {:?}",
                bound.element_type(),
                bound.shape()
            )));
        }
        Ok(Some(call.numbers(bound)?))
    };
    let (low, high) = if call.node.opset < 11 {
        let given = |name, default| Ok(Some(Numbers::Floats(vec![call.float(name, default)?])));
        (given("min", f32::MIN)?, given("max", f32::MAX)?)
    } else {
        (bound(1)?, bound(2)?)
    };
    let clipped = match numbers {
        Numbers::Floats(mut v) => {
            for value in &mut v {
                // ONNX defines it as min(max(x, low), high): the upper bound wins over the
                // lower one. Our Max and Min keep a NaN, so a bound that is one gives NaN
                // here too, though other runtimes may ignore it.
                if let Some(Numbers::Floats(low)) = &low
                    && (*value < low[0] || low[0].is_nan())
                {
                    *value = low[0];
                }
                if let Some(Numbers::Floats(high)) = &high
                    && (*value > high[0] || high[0].is_nan())
                {
                    *value = high[0];
                }
            }
            Numbers::Floats(v)
        }
        Numbers::Integers(mut v) => {
            for value in &mut v {
                if let Some(Numbers::Integers(low)) = &low {
                    *value = (*value).max(low[0]);
                }
                if let Some(Numbers::Integers(high)) = &high {
                    *value = (*value).min(high[0]);
                }
            }
            Numbers::Integers(v)
        }
    };
    Ok(vec![
        Array::of_numbers(array.element_type(), array.shape().to_vec(), &clipped)?.into(),
    ])
}

pub(super) fn cast(call: &Call) -> Result<Vec<Value>> {
    let to = call.int("to", 0)?;
    // TensorProto.DataType defines 1 to 28.
    if !(1..=28).contains(&to) {
        return Err(call.invalid(format!("a cast to type {to}, or no attribute to")));
    }
    cast_to(call, ElementType::from_onnx(to as i32))
}

/// A Cast to the type of the second input, of which nothing else is read.
pub(super) fn cast_like(call: &Call) -> Result<Vec<Value>> {
    cast_to(call, call.array(1)?.element_type())
}

fn cast_to(call: &Call, to: ElementType) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    if to == array.element_type() {
        return Ok(vec![array.clone().into()]);
    }
    call.elements(array.shape())?;
    Ok(vec![
        Array::of_numbers(to, array.shape().to_vec(), &call.numbers(array)?)?.into(),
    ])
}

/// The error function, right to 1e-13.
fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        return a;
    }
    let value = if a < 2.0 {
        // Its Taylor series, whose terms shrink fast enough here.
        let (mut term, mut sum, mut n) = (a, a, 0.0);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -a * a / n;
            sum += term / (2.0 * n + 1.0);
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else if a > 6.0 {
        1.0
    } else {
        // The continued fraction of its complement, from the inside out.
        let mut fraction = a;
        for n in (1..=60).rev() {
            fraction = a + f64::from(n) / 2.0 / fraction;
        }
        1.0 - (-a * a).exp() / fraction * std::f64::consts::FRAC_2_SQRT_PI / 2.0
    };
    value.copysign(x)
}

/// An integer plus a fraction that is no integer, without what is behind the point then: as a cast
/// of the sum, which an f64 need not hold.
fn moved(x: i128, by: f64) -> i128 {
    let sum = x + by.trunc() as i128;
    match by.fract() {
        rest if rest < 0.0 && sum > 0 => sum - 1,
        rest if rest > 0.0 && sum < 0 => sum + 1,
        _ => sum,
    }
}

/// What the operators of `unary` that take integers make of them; `None` for the others.
fn unary_integers(call: &Call, array: &Array, v: Vec<i128>) -> Result<Option<Vec<i128>>> {
    let unsigned = matches!(
        array.element_type(),
        ElementType::Uint8 | ElementType::Uint16 | ElementType::Uint32 | ElementType::Uint64
    );
    let v = v.into_iter();
    Ok(Some(match call.node.op.as_str() {
        // Since operator set 14.
        "Relu" => v.map(|v| v.max(0)).collect(),
        "Abs" => v.map(i128::abs).collect(),
        "Neg" if !unsigned => v.map(|v| -v).collect(),
        "Sign" => v.map(i128::signum).collect(),
        "Shrink" => {
            let (bias, bound) = (call.float("bias", 0.0)?, call.float("lambd", 0.5)?);
            if !bias.is_finite() || !bound.is_finite() {
                return Err(call.unsupported("integers with a bias or lambd that is not finite"));
            }
            let (low, high) = ((-bound).ceil() as i128, bound.floor() as i128);
            v.map(|v| match v {
                v if v < low => moved(v, bias),
                v if v > high => moved(v, -bias),
                _ => 0,
            })
            .collect()
        }
        _ => return Ok(None),
    }))
}

pub(super) fn unary(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let op = call.node.op.as_str();
    call.numeric(&[array])?;
    call.elements(array.shape())?;
    if !array.element_type().is_float()
        && let Numbers::Integers(v) = call.numbers(array)?
        && let Some(v) = unary_integers(call, array, v)?
    {
        let (shape, v) = (array.shape().to_vec(), Numbers::Integers(v));
        return Ok(vec![
            Array::of_numbers(array.element_type(), shape, &v)?.into(),
        ]);
    }
    let floats = call.floats(0)?;
    let alpha = match op {
        "HardSigmoid" => 0.2,
        "LeakyRelu" => 0.01,
        "Selu" => 1.673_263_2,
        _ => 1.0,
    };
    let alpha = call.float("alpha", alpha)?;
    let beta = call.float("beta", 0.5)?;
    let gamma = call.float("gamma", 1.050_701)?;
    let (bias, bound) = (call.float("bias", 0.0)?, call.float("lambd", 0.5)?);
    let by_tanh = op == "Gelu"
        && match call.text("approximate", "none")? {
            "none" => false,
            "tanh" => true,
            other => return Err(call.invalid(format!("approximate {other:?}"))),
        };
    let softplus = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let f = |x: f64| match op {
        "Relu" => {
            if x < 0.0 {
                0.0
            } else {
                x
            }
        }
        "Sigmoid" => 1.0 / (1.0 + (-x).exp()),
        "HardSigmoid" => (alpha * x + beta).clamp(0.0, 1.0),
        "HardSwish" => x * (x / 6.0 + 0.5).clamp(0.0, 1.0),
        "LeakyRelu" => {
            if x < 0.0 {
                alpha * x
            } else {
                x
            }
        }
        "Elu" => {
            if x > 0.0 {
                x
            } else {
                alpha * x.exp_m1()
            }
        }
        "Selu" => gamma * if x > 0.0 { x } else { alpha * x.exp_m1() },
        "Celu" => {
            // Not `min`, which drops a NaN.
            let low = alpha * (x / alpha).exp_m1();
            x.max(0.0) + if low > 0.0 { 0.0 } else { low }
        }
        "Gelu" if by_tanh => {
            let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }
        "Gelu" => 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2)),
        "Mish" => x * softplus(x).tanh(),
        "Swish" => x / (1.0 + (-alpha * x).exp()),
        "Softsign" => x / (1.0 + x.abs()),
        "ThresholdedRelu" => {
            if x > alpha {
                x
            } else {
                0.0
            }
        }
        "Shrink" => {
            if x < -bound {
                x + bias
            } else if x > bound {
                x - bias
            } else {
                0.0
            }
        }
        "Abs" => x.abs(),
        "Neg" => -x,
        "Sign" => {
            if x == 0.0 || x.is_nan() {
                x
            } else {
                x.signum()
            }
        }
        "Ceil" => x.ceil(),
        "Floor" => x.floor(),
        "Round" => x.round_ties_even(),
        "Sin" => x.sin(),
        "Cos" => x.cos(),
        "Tan" => x.tan(),
        "Asin" => x.asin(),
        "Acos" => x.acos(),
        "Atan" => x.atan(),
        "Sinh" => x.sinh(),
        "Cosh" => x.cosh(),
        "Asinh" => x.asinh(),
        "Acosh" => x.acosh(),
        "Atanh" => x.atanh(),
        "Tanh" => x.tanh(),
        "Sqrt" => x.sqrt(),
        "Exp" => x.exp(),
        "Expm1" => x.exp_m1(),
        "Log" => x.ln(),
        "Log1p" => x.ln_1p(),
        "Erf" => erf(x),
        "Reciprocal" => 1.0 / x,
        // Softplus, without an overflow of the exponential.
        _ => softplus(x),
    };
    call.result(
        array,
        array.shape().to_vec(),
        floats.into_iter().map(f).collect(),
    )
}

pub(super) fn p_relu(call: &Call) -> Result<Vec<Value>> {
    let (array, slope) = (call.array(0)?, call.array(1)?);
    call.numeric(&[array, slope])?;
    let shape = array.shape();
    let spreads = call.broadcast(&[shape, slope.shape()])? == shape;
    if array.element_type() != slope.element_type() || !spreads {
        return Err(call.invalid(format!(
            "a slope of {} {:?} for {} {shape:?}",
            slope.element_type(),
            slope.shape(),
            array.element_type()
        )));
    }
    call.elements(shape)?;
    let slopes = spread_numbers(call.numbers(slope)?, slope.shape(), shape);
    let made = match (call.numbers(array)?, slopes) {
        (Numbers::Floats(x), Numbers::Floats(slopes)) => {
            let pairs = x.into_iter().zip(slopes);
            let made = pairs.map(|(x, slope)| if x > 0.0 { x } else { x * slope });
            Numbers::Floats(made.collect())
        }
        (Numbers::Integers(x), Numbers::Integers(slopes)) => {
            let pairs = x.into_iter().zip(slopes);
            let made = pairs.map(|(x, slope)| if x > 0 { x } else { x * slope });
            Numbers::Integers(made.collect())
        }
        _ => unreachable!("they are of one type"),
    };
    Ok(vec![
        Array::of_numbers(array.element_type(), shape.to_vec(), &made)?.into(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::cpu::tests::{run, run_in};
    use crate::onnx::testing::Attr;
    use crate::onnx::value::Scalar;

    #[test]
    fn erf_to_the_last_digits() {
        // From Python's math.erf, on both sides of where the way it is computed changes.
        for (x, expected) in [
            (0.0, 0.0),
            (0.5, 0.5204998778130465),
            (-1.0, -0.8427007929497149),
            (1.9999, 0.9953201979070294),
            (2.0001, 0.9953243313041966),
            (3.5, 0.9999992569016276),
            (7.0, 1.0),
        ] {
            assert!(
                (erf(x) - expected).abs() < 1e-13,
                "{x}: {} {expected}",
                erf(x)
            );
        }
        assert!(erf(f64::NAN).is_nan());
    }

    #[test]
    fn integer_powers() {
        assert_eq!(
            [power(-3, 3), power(2, 0), power(-1, -3), power(5, -1)],
            [-27, 1, -1, 0]
        );
        // Wraps instead of failing.
        assert_eq!(power(2, 64), 0);
    }

    fn value<T: Scalar>(elements: &[T]) -> Value {
        Array::new(&[elements.len()], elements).unwrap().into()
    }

    fn texts(elements: &[&str]) -> Value {
        let strings = elements.iter().map(|s| s.to_string()).collect();
        Array::from_strings(&[elements.len()], strings)
            .unwrap()
            .into()
    }

    /// The only output of a node of operator set 13, as the elements of `T`.
    fn made<T: Scalar>(op: &str, inputs: &[Value]) -> Vec<T> {
        run(13, op, inputs, &[]).unwrap().to_vec().unwrap()
    }

    /// The error of a node that the model or the inputs are to blame for.
    fn wrong(opset: i64, op: &str, inputs: &[Value], attributes: &[Attr]) -> String {
        match run(opset, op, inputs, attributes) {
            Err(Error::Value(what)) => what,
            other => panic!("{op}: {other:?}"),
        }
    }

    #[test]
    fn integers_wrap_at_their_size() {
        let a = value(&[127i8, -128]);
        let b = value(&[1i8, -1]);
        assert_eq!(made::<i8>("Add", &[a.clone(), b.clone()]), [-128, 127]);
        assert_eq!(made::<i8>("Sub", &[b, a]), [-126, 127]);
        let big = value(&[u64::MAX]);
        assert_eq!(made::<u64>("Mul", &[big.clone(), big]), [1]);
        let (three, forty) = (value(&[3i32]), value(&[40i32]));
        assert_eq!(made::<i32>("Pow", &[three, forty]), [3i32.wrapping_pow(40)]);
    }

    #[test]
    fn the_smallest_integer_by_minus_one() {
        let inputs = [value(&[i64::MIN]), value(&[-1i64])];
        assert_eq!(made::<i64>("Div", &inputs), [i64::MIN]);
        assert_eq!(made::<i64>("Mod", &inputs), [0]);
        let fmod = [Attr::Int("fmod", 1)];
        let rest = run(13, "Mod", &inputs, &fmod).unwrap();
        assert_eq!(rest.to_vec::<i64>().unwrap(), [0]);
        let inputs = [value(&[i8::MIN]), value(&[-1i8])];
        assert_eq!(made::<i8>("Div", &inputs), [-128]);
    }

    #[test]
    fn an_integer_divided_by_zero_is_an_error() {
        let inputs = [value(&[1u8, 2]), value(&[1u8, 0])];
        for op in ["Div", "Mod"] {
            assert!(wrong(13, op, &inputs, &[]).contains("by 0"));
        }
        // And so is what a negative power makes of it.
        let inputs = [value(&[0i32]), value(&[-1i32])];
        assert!(wrong(13, "Pow", &inputs, &[]).contains("by 0"));
        for exponent in [-1.0, -0.5, f32::NEG_INFINITY] {
            let inputs = [value(&[0i32]), value(&[exponent])];
            assert!(wrong(13, "Pow", &inputs, &[]).contains("by 0"));
        }
        let inputs = [value(&[0i32, 0]), value(&[0.0f32, 0.5])];
        assert_eq!(made::<i32>("Pow", &inputs), [1, 0]);
        let floats = [value(&[1.0f32, -1.0]), value(&[0.0f32, 0.0])];
        let infinite = [f32::INFINITY, f32::NEG_INFINITY];
        assert_eq!(made::<f32>("Div", &floats), infinite);
    }

    #[test]
    fn mod_has_a_sign() {
        let a = [7, -7, 7, -7, 6];
        let b = [3, 3, -3, -3, -3];
        let ints = [value(&a), value(&b)];
        assert_eq!(made::<i32>("Mod", &ints), [1, 2, -2, -1, 0]);
        let fmod = [Attr::Int("fmod", 1)];
        let rest = run(13, "Mod", &ints, &fmod).unwrap();
        assert_eq!(rest.to_vec::<i32>().unwrap(), [1, -1, 1, -1, 0]);
        let floats = [value(&a.map(|v| v as f32)), value(&b.map(|v| v as f32))];
        let rest = made::<f32>("Mod", &floats);
        assert_eq!(rest, [1.0, 2.0, -2.0, -1.0, 0.0]);
        // A zero has the divisor's too.
        assert!(rest[4].is_sign_negative());
        let rest = run(13, "Mod", &floats, &fmod).unwrap();
        assert!(rest.to_vec::<f32>().unwrap()[4].is_sign_positive());
    }

    #[test]
    fn fmod_is_0_or_1() {
        let ints = [value(&[7i32]), value(&[-3i32])];
        for fmod in [-1, 2, i64::MIN] {
            let what = wrong(13, "Mod", &ints, &[Attr::Int("fmod", fmod)]);
            assert!(what.contains("fmod"), "{what}");
        }
    }

    /// A tensor of `n` in one column: with one of [1, 0] it broadcasts to no elements.
    fn column<T: Scalar + Default>(n: usize) -> Value {
        Array::new(&[n, 1], &vec![T::default(); n]).unwrap().into()
    }

    fn row_of_none<T: Scalar>() -> Value {
        Array::new::<T>(&[1, 0], &[]).unwrap().into()
    }

    /// The node has no elements to make, but `inputs` of 1000 to convert or copy.
    fn needs_room_for_its_inputs(op: &str, inputs: &[Value]) {
        let error = run_in(900, 13, op, inputs, &[], 1).unwrap_err();
        assert!(error.to_string().contains("memory"), "{op}: {error}");
        let made = run_in(16_000, 13, op, inputs, &[], 1).unwrap();
        assert_eq!(made[0].array().unwrap().shape(), [1000, 0], "{op}");
    }

    fn long_column() -> Value {
        column::<f32>(1000)
    }

    #[test]
    fn inputs_of_an_empty_output_need_room() {
        let floats = [column::<f32>(1000), row_of_none::<f32>()];
        let ints = [column::<i64>(1000), row_of_none::<i64>()];
        for inputs in [&floats, &ints] {
            needs_room_for_its_inputs("Add", inputs);
            needs_room_for_its_inputs("Equal", inputs);
        }
        let (long, none) = (column::<f32>(1000), row_of_none::<f32>());
        let yes = value(&[true]);
        needs_room_for_its_inputs("Where", &[yes.clone(), long.clone(), none.clone()]);
        needs_room_for_its_inputs("Where", &[yes, none.clone(), long]);
        // The two are copied into one buffer: room for each of them is not enough.
        let inputs = [row_of_none::<bool>(), long_column(), long_column()];
        let error = run_in(6000, 13, "Where", &inputs, &[], 1).unwrap_err();
        assert!(error.to_string().contains("memory"), "{error}");
        let condition = column::<bool>(1000);
        needs_room_for_its_inputs("Where", &[condition, none.clone(), none]);
    }

    #[test]
    fn max_and_min_keep_a_nan() {
        let a = value(&[f32::NAN, 1.0, 2.0]);
        let b = value(&[0.0, f32::NAN, 3.0]);
        let c = value(&[0.0f32, 0.0, 1.0]);
        for (op, last) in [("Max", 3.0), ("Min", 1.0)] {
            let found = made::<f32>(op, &[a.clone(), b.clone(), c.clone()]);
            assert!(found[0].is_nan() && found[1].is_nan(), "{found:?}");
            assert_eq!(found[2], last);
        }
    }

    #[test]
    fn only_pow_takes_two_types() {
        let (floats, ints) = (value(&[4.0f32]), value(&[2i64]));
        for op in ["Add", "Sub", "Mul", "Div", "Mod", "Max", "Min", "Equal"] {
            wrong(13, op, &[floats.clone(), ints.clone()], &[]);
        }
        let inputs = [floats.clone(), ints.clone()];
        assert_eq!(made::<f32>("Pow", &inputs), [16.0]);
        let root = [ints, value(&[0.5f32])];
        assert_eq!(made::<i64>("Pow", &root), [1]);
        // Neither of them is a bool or a string.
        for odd in [value(&[true]), texts(&["2"])] {
            wrong(13, "Pow", &[floats.clone(), odd.clone()], &[]);
            wrong(13, "Pow", &[odd, floats.clone()], &[]);
        }
    }

    #[test]
    fn operators_refuse_bools_and_strings() {
        for odd in [value(&[true]), texts(&["1"])] {
            let two = [odd.clone(), odd.clone()];
            for op in ["Add", "Sub", "Mul", "Div", "Mod", "Pow", "Max", "Min"] {
                wrong(13, op, &two, &[]);
            }
            for op in [
                "Clip",
                "Relu",
                "Sigmoid",
                "HardSigmoid",
                "HardSwish",
                "LeakyRelu",
                "Tanh",
                "Sqrt",
                "Exp",
                "Log",
                "Erf",
                "Reciprocal",
                "Softplus",
            ] {
                wrong(14, op, std::slice::from_ref(&odd), &[]);
            }
        }
        // Relu alone takes integers.
        let ints = [value(&[-2i32, 2])];
        assert_eq!(made::<i32>("Relu", &ints), [0, 2]);
        wrong(13, "Sigmoid", &ints, &[]);
    }

    #[test]
    fn equal_and_where_of_strings() {
        let (a, b) = (texts(&["a", "b"]), texts(&["a", "c"]));
        assert_eq!(
            made::<bool>("Equal", &[a.clone(), b.clone()]),
            [true, false]
        );
        let condition = value(&[false, true]);
        let inputs = [condition.clone(), a.clone(), b];
        let chosen = run(13, "Where", &inputs, &[]).unwrap();
        assert_eq!(chosen.strings().unwrap(), ["a", "b"]);
        wrong(13, "Where", &[condition, a, value(&[1i32])], &[]);
        let ints = [value(&[1i32]), value(&[1i32]), value(&[2i32])];
        wrong(13, "Where", &ints, &[]);
    }

    #[test]
    fn copies_of_strings_need_room() {
        let long = "x".repeat(1000);
        let condition = Array::new(&[100], &[true; 100]).unwrap().into();
        let inputs = [condition, texts(&[&long]), texts(&[""])];
        let error = run_in(10_000, 13, "Where", &inputs, &[], 1).unwrap_err();
        // Asked by the kernel, not found out afterwards.
        assert!(error.to_string().contains("a tensor of"), "{error}");
    }

    #[test]
    fn clip_between_bounds() {
        let x = value(&[0.0f32, 5.0, f32::NAN]);
        // The upper one wins.
        let crossed = [x.clone(), value(&[3.0f32]), value(&[2.0f32])];
        let found = made::<f32>("Clip", &crossed);
        assert_eq!(found[..2], [2.0, 2.0]);
        assert!(found[2].is_nan());
        let ints = [value(&[0i32, 5]), value(&[3i32]), value(&[2i32])];
        assert_eq!(made::<i32>("Clip", &ints), [2, 2]);
        // A bound that is a NaN is kept, as by Max and Min.
        let nan = [x.clone(), value(&[f32::NAN]), value(&[2.0f32])];
        assert!(made::<f32>("Clip", &nan).iter().all(|v| v.is_nan()));
        // Before operator set 11 they are attributes.
        let bounds = [Attr::Float("min", 3.0), Attr::Float("max", 2.0)];
        let found = run(10, "Clip", std::slice::from_ref(&x), &bounds).unwrap();
        assert_eq!(found.to_vec::<f32>().unwrap()[..2], [2.0, 2.0]);
        wrong(11, "Clip", std::slice::from_ref(&x), &bounds);
        wrong(10, "Clip", &crossed, &[]);
        // And the operator takes floats only.
        wrong(10, "Clip", &[value(&[5i32])], &bounds);
    }

    #[test]
    fn cast_drops_the_fraction() {
        let cast = |x: Value, to: i64| run(13, "Cast", &[x], &[Attr::Int("to", to)]);
        let x = value(&[-1.9f32, -0.5, 0.0, 1.9, f32::NAN]);
        let ints = cast(x.clone(), 6).unwrap();
        assert_eq!(ints.to_vec::<i32>().unwrap(), [-1, 0, 0, 1, 0]);
        // Anything but 0 is true.
        let bools = cast(x.clone(), 9).unwrap();
        assert_eq!(
            bools.to_vec::<bool>().unwrap(),
            [true, true, false, true, true]
        );
        // Not the low 32 bits of it, which say float.
        for to in [-1, 0, 29, 999, (1 << 32) + 1] {
            let made = cast(x.clone(), to);
            assert!(matches!(made, Err(Error::Value(_))), "{to}: {made:?}");
        }
        // Strings, complex numbers, float8, int2 and the floats of 6 bits are ONNX's.
        for to in [8, 14, 17, 26, 27, 28] {
            let made = cast(x.clone(), to);
            assert!(matches!(made, Err(Error::Unsupported(_))), "{to}: {made:?}");
        }
        assert!(matches!(cast(texts(&["1"]), 1), Err(Error::Unsupported(_))));
    }

    #[test]
    fn softplus_of_large_numbers() {
        let x = [value(&[1000.0f64, -1000.0, f64::INFINITY, 0.0])];
        let found = made::<f64>("Softplus", &x);
        assert_eq!(found, [1000.0, 0.0, f64::INFINITY, 2f64.ln()]);
        assert!(made::<f64>("Softplus", &[value(&[f64::NAN])])[0].is_nan());
    }
}
